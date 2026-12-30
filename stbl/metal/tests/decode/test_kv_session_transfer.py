"""Switch real decoder states through a zero-RAM server cache, bypassing tokenization."""

import argparse
from array import array
import ctypes as ct
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from test_tiered_kv import require, same

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import serve  # noqa: E402
import session_files  # noqa: E402
from test_serve import Http  # noqa: E402


def check(engine, tokens, named):
    require(engine.tiered_kv and not engine.budget and engine.store.spill, "expected a disk-only session cache")
    stats = engine.lib.stbl_metal_kv_stats
    stats.argtypes, stats.restype = [ct.c_void_p, ct.c_void_p, ct.c_size_t], ct.c_int
    counters = (ct.c_uint64 * 6)()

    def feed(session, ids):
        prediction = engine.prefill(ids, logits=True)
        session.hist.extend(ids)
        session.turns += 1
        same(engine.pos(), len(session.hist), "prefix length")
        return prediction, engine.logits.tobytes()

    a = engine.store.put(serve.Session("a"))
    engine.switch_to(a)
    feed(a, tokens[:17])
    engine.checkpoint(a, array("i", a.hist), [])
    require(a.ckpt_disk and a.ckpt is None, "missing mapped prompt checkpoint")
    expected = feed(a, tokens[17:23])
    b = engine.store.put(serve.Session("b"))
    engine.switch_to(b)
    require(a.disk and a.state is None, "missing mapped session")
    feed(b, tokens[5:21])
    engine.switch_to(a, at_checkpoint=True)
    same(engine.pos(), 17, "restored checkpoint")
    same(feed(a, tokens[17:23]), expected, "continuation from checkpoint")
    engine.switch_to(b)
    same(engine.pos(), 16, "second conversation")
    engine.switch_to(a)
    same(engine.pos(), 23, "first conversation")
    session_files.save(engine, a, named, {})
    continued = feed(a, tokens[23:27])
    same(engine.stored_bytes(), 0, "anonymous state bytes")
    require(engine.store.spill.counts["spill_loads"] == 3, "expected three actual loads")
    same(stats(engine.m, counters, len(counters)), 0, "KV counters")
    require(counters[1] and counters[2] and counters[3], "session test never used cold KV")
    for sid in list(engine.sessions):
        engine.drop(sid)
    same(engine.store.spill.used, 0, "remaining session disk charge")
    fresh = engine.store.put(serve.Session("replay"))
    engine.switch_to(fresh)
    same(feed(fresh, tokens[:27]), continued, "fresh continuation")
    engine.drop(fresh.sid)
    _, restored, why = session_files.load(engine, named, serve.Session, "restored")
    require(restored and restored.disk and restored.state is None, f"named save not restored: {why}")
    engine.switch_to(restored)
    same(engine.pos(), 23, "restored save")
    same(feed(restored, tokens[23:27]), continued, "continuation from a named save")
    engine.drop(restored.sid)
    same((engine.stored_bytes(), engine.store.spill.used), (0, 0), "state bytes left")
    print("PASS file-backed checkpoint, session switches and named save, exact logits on continuation")


def http_roundtrip(engine, tokens, directory):
    # The raw endpoint sends only new IDs. A lost prefix cannot be hidden by
    # re-tokenizing a conversation from the request.
    def post(path, **body):
        code, reply = client.post(path, body)
        require(code == 200, f"{path} returned {code}: {reply}")
        return reply

    def turn(sid, ids, *, new=False):
        return post("/v1/stbl/turn", conversation_id=sid, ids=ids, max_tokens=3, new=new)

    with patch.object(serve.Handler, "slot_dir", directory), patch.object(serve.Handler, "dev_mode", True), \
            patch.object(serve.Handler, "eng", engine, create=True):
        client = Http(engine)
        try:
            start, extra = tokens[:13], tokens[13:17]
            first = turn("a", start, new=True)["ids"]
            # The server closes a capped turn with a pending EOS. It belongs
            # to both the saved history and the prompt for a fresh replay.
            history = start + first + ([] if first[-1] in engine.eos_ids else [engine.eos])
            turn("b", tokens[5:16], new=True)
            require(engine.sessions["a"].disk, "expected an idle session on disk")
            saved = post("/slots/a?action=save", filename="idle")
            same(saved["n_saved"], len(history), "HTTP save length")
            continued = turn("a", extra)
            require(continued["stats"]["cached_tokens"] > 0, "HTTP turn lost the cached prefix")
            post("/slots/a?action=erase")
            loaded = post("/slots/c?action=restore", filename="idle")
            same(loaded["n_restored"], saved["n_saved"], "HTTP restore length")
            restored = turn("c", extra)
            require(restored["stats"]["cached_tokens"] > 0, "restored turn lost the cached prefix")
            expected = turn("fresh", history + extra, new=True)["ids"]
            same(continued["ids"], expected, "switched HTTP continuation")
            same(restored["ids"], expected, "restored HTTP continuation")
            for sid in ("b", "c", "fresh"):
                post("/v1/stbl/drop", conversation_id=sid)
            same((engine.stored_bytes(), engine.store.spill.used), (0, 0), "HTTP state bytes left")
        finally:
            client.close()
            client.httpd.server_close()
    print("PASS HTTP idle save, session switch, restore and fresh replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("lib", "ckpt", "ids"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--drafts", action="store_true")
    a = parser.parse_args()
    ids = [int(word) for word in a.ids.read_text().split()[:27]]
    require(len(ids) == 27, "need 27 token IDs")
    with tempfile.TemporaryDirectory() as root:
        options = SimpleNamespace(lib=str(a.lib.resolve()), backend="metal-qwen4", ctx=128, state_dir=root,
                                  session_budget_gib=0, session_disk_gib=1, max_prefixes=0, prefix_min=128)
        env = dict(STBL_DSPARK=str(int(a.drafts)), STBL_METAL_ANY_SHAPE=str(int(a.fixture)),
                   STBL_METAL_KV_HOT="4", STBL_METAL_KV_DIR=root, STBL_STATE_DIR=root)
        tok = SimpleNamespace(eos_token_id=1, eos_ids={1})
        with patch.dict(os.environ, env), patch.object(serve, "CKPT", str(a.ckpt.resolve())), \
                patch.object(serve, "Tok", return_value=tok), patch.object(serve.backends, "SYSTEM", "Darwin"):
            os.environ.pop("STBL_METAL_KV_POLICY", None)
            engine = serve.Engine(options)
            try:
                check(engine, ids, str(Path(root) / "named"))
                http_roundtrip(engine, ids, str(Path(root) / "slots"))
            finally:
                for sid in list(engine.sessions):
                    engine.drop(sid)
                engine.lib.stbl_close(engine.m)


if __name__ == "__main__":
    main()
