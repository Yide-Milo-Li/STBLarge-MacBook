"""Run serve.Engine against just the symbols the Metal engine exports."""
import copy
import ctypes
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from test_suite_entry import API, CLibrary, Library, Tok, ZeroDraft, exported, no_proc, run_module
import backends
import serve
import serve_conc


class ServerLibrary(Library):
    def __init__(self, names):
        super().__init__(names)
        self.capacity = 8
        self.keys = [5, (2 << 32) | 7]

    def forward(self, tokens, n, logits, rows, nxt):
        # The suite passes a c_void_p, the server passes the NumPy address.
        return super().forward(tokens, n, ctypes.c_void_p(logits) if logits else None, rows, nxt)

    def do_reset(self, m):
        self.fed.clear()
        self.last = 0

    def do_pos(self, m):
        return len(self.fed)

    def do_state_size(self, m):
        return 1 + len(self.fed)

    def do_state_save(self, m, dst, size):
        data = bytes([len(self.fed), *self.fed])
        assert size == len(data)
        ctypes.memmove(dst, data, size)
        return size

    def do_state_load(self, m, src, length):
        data = ctypes.string_at(src, length)
        assert data[0] == length - 1
        self.fed, self.last = list(data[1:]), 0
        return 0

    def do_cache_keys(self, m, keys, cap):
        if keys is not None:
            keys[:cap] = self.keys[:cap]
        return len(self.keys)

    def do_cache_free_slots(self, m):
        return self.capacity - len(self.keys)

    def do_cache_warm(self, m, keys, n):
        n = min(n, self.do_cache_free_slots(m))
        self.keys.extend(keys[:n])
        return n


def zero_drafts(root):
    fmt = SimpleNamespace(encode_ids=lambda *args: [10, 11, 12])
    # Select the stand-in before run.py checks for an installed backend on this host.
    with patch.object(run_module.backends, "choose", return_value=API), \
            patch.object(run_module, "Tok", Tok), patch.object(run_module, "raise_memlock"), \
            patch.object(run_module.model_registry, "Format", return_value=fmt):
        results = []
        for options in ([], ["--spec"]):
            lib = ZeroDraft(exported())
            path = os.path.join(root, "sample.npz")
            argv = ["run.py", path, "--prompt", "test", "--tokens", "5", "--model", root, *options]
            with patch.object(sys, "argv", argv), patch.object(ctypes, "CDLL", lambda p: lib if p else CLibrary()):
                run_module.main()
            with np.load(path) as data:
                results.append((data["ids"], data["logits"]))
            assert lib.closed and lib.ctx == 4096
        assert len(results[0][0]) == 5 and all(np.array_equal(x, y) for x, y in zip(*results))


def exercise(a):
    names = exported()
    lib = ServerLibrary(names)
    with patch.object(ctypes, "CDLL", lambda path: lib if path else CLibrary()):
        eng = serve.Engine(a)
        assert not eng.screen and not eng.draft and not eng.lazy and eng.sgpu is None
        assert eng.stats()["rss_gib"] == 0
        sess = serve.Session("a")
        events = []
        out, stats = eng.turn(sess, [10, 11, 12], 5, emit=lambda ids: events.append(ids.copy()), stream=True)
        assert events == [out[:i] for i in range(1, 6)] and stats["passes"] == 4
        saved, pos = eng.save_state(), eng.pos()
        assert pos == 7
        lib.stbl_reset(eng.m)
        with patch.object(eng, "lazy", True), patch.object(eng, "draft", True), \
                patch.object(lib.stbl_draft_auto, "call", lambda *args: 0):
            assert eng.turn(serve.Session("zero"), [10, 11, 12], 5)[0] == out
        other = serve.Session("b")
        lib.stbl_reset(eng.m)
        eng.turn(other, [15, 16], 3)
        assert eng.pos() == 4

        def resume():
            eng.load_state(saved)
            assert eng.pos() == pos
            ch = serve.Choice(sampler=serve.Sampler(0.8, top_k=2, seed=173))
            ids, stats = eng.turn(copy.deepcopy(sess), [14, 13], 5, ch=ch)
            assert stats["cached_tokens"] == pos and ch.gpu[0] == 0
            return ids, eng.save_state()

        first, data = resume()
        again, data2 = resume()
        assert first == again and np.array_equal(data, data2)
        assert eng.save_manifest() == 2
        keys = json.loads(Path(eng.manifest_path()).read_text())["keys"]
        lib.keys.clear()
        eng.warm(threading.Event())
        assert lib.keys == keys and eng.stats()["warmed"] == 2
        # A smaller restart budget can leave room for just one key in the second batch.
        lib.capacity = 40
        lib.keys = list(range(lib.capacity))
        assert eng.save_manifest() == 40
        lib.keys.clear()
        lib.capacity = 33
        eng.warm(threading.Event())
        stats = eng.stats()
        assert lib.keys == list(range(33)) and stats["warmed"] == 33 and stats["free_cache_slots"] == 0
        try:
            eng.images_of([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}])
        except ValueError as exc:
            assert "images" in str(exc) and "stbl_qv_open" in str(exc), str(exc)
        else:
            raise AssertionError("an image reached a text-only engine")
        lib.stbl_close(eng.m)
        assert lib.closed
        try:
            serve_conc.conc_engine(serve)(SimpleNamespace(**{**vars(a), "parallel": 2}))
        except SystemExit as exc:
            assert "--parallel 2" in str(exc) and "stbl_conc_open" in str(exc)
        else:
            raise AssertionError("a second slot opened")

    # backends.ENGINE_SYMBOLS is the server's list: each of them is needed, and no other.
    need = set(backends.ENGINE_SYMBOLS)
    assert not backends.missing_symbols(lib)
    with patch.object(ctypes, "CDLL", lambda path: ServerLibrary(need) if path else CLibrary()):
        serve.Engine(a)
    for name in (*backends.ENGINE_SYMBOLS, "stbl_rollback_path"):
        broken = ServerLibrary(names - {name})
        assert backends.missing_symbols(broken) == [name]
        with patch.object(ctypes, "CDLL", return_value=broken):
            try:
                serve.Engine(a)
            except AttributeError as exc:
                assert name in str(exc) and broken.ctx is None
            else:
                raise AssertionError(f"the server started without {name}")


if __name__ == "__main__":
    # The minimum-library case must run without any optional KV requests from the shell.
    with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, STBL_DSPARK="0", STBL_NOSWAP="0",
                                                          STBL_METAL_KV_POLICY="", STBL_METAL_KV_HOT="", STBL_METAL_KV_TRACE=""):
        Path(root, "config.json").write_text('{"model_type":"qwen4_moe","vision_config":{},"image_token_id":1}')
        Path(root, "preprocessor_config.json").write_text("{}")
        Path(root, "tokenizer-compat").mkdir()
        Path(root, "tokenizer-compat", "tokenizer.json").write_text("{}")
        args = SimpleNamespace(lib=API, ctx=128, state_dir=root, session_budget_gib=1, max_prefixes=1, prefix_min=1)
        zero_drafts(root)
        fmt = SimpleNamespace(encode=lambda msgs, mode: " ".join(m["content"] for m in msgs))
        with patch.multiple(serve, CKPT=root, Tok=Tok, open=no_proc, create=True), \
                patch.object(serve.model_registry, "Format", return_value=fmt):
            exercise(args)
    print("PASS server bindings, streaming, state switch, sampling, manifest and refusals")
