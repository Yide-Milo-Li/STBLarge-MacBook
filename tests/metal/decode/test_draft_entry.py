"""Drive the compiled CPU decoder through the three Python clients, including real rejections."""
import copy
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from run_suite_session import check_arrays, read_run
from test_suite_entry import Tok, bench_suite, run_module
import serve


# Price the verifier cheaply per extra position so the tiny, randomly
# initialized fixture always exercises nonempty blocks, even under load.
PRICES = dict(STBL_CONF_DYN_VER="0", STBL_VPRIOR_AS="0.1,0.00001", STBL_VCOST_CARRY="0")
PROMPT = [10, 11, 12]


def check_rounds(root, build, sim):
    ids, routes = root / "ids", root / "routes"
    ids.write_text("10 11 12")
    log = subprocess.check_output([build / "host_decode", "--any-shape", "--threads", "1", "--ckpt", root,
                                   "--ids", ids, "--out", root / "stages", "--forward", "3", "--draft", "2",
                                   "--routes", routes], text=True)
    rounds = [s for s in log.splitlines() if s.startswith("round ")]
    assert len(rounds) == 2 and all(s.count(" margin ") == 7 and " accepted " in s for s in rounds)
    r = json.loads(subprocess.check_output([sim, "drafts", "--trace", routes, "--capacity", "32"]))
    assert r["draft_hits"] + r["draft_misses"] == 2 * 7 * 4
    assert r["main_misses"] and r["draft_misses"]


def run_cli(root, lib, options, env, *, checkpoint=None, vocab=96):
    path = root / "sample.npz"
    argv = ["run.py", str(path), "--prompt", "test", "--tokens", "6", "--model", str(checkpoint or root), *options]
    fmt = SimpleNamespace(encode_ids=lambda *args: PROMPT)
    native = ctypes.CDLL

    def load(name, *args, **kwargs):
        return native(lib if name and Path(name).name == "libstbl.so" else name, *args, **kwargs)

    with patch.dict(os.environ, env), patch.object(ctypes, "CDLL", load), patch.object(sys, "argv", argv), \
            patch.object(run_module.model_registry, "Format", return_value=fmt), patch.object(run_module, "raise_memlock"):
        run_module.main()
    assert check_arrays(path, 6)["logits"]["shape"] == [6, vocab]
    with np.load(path) as data:
        passes = json.loads(str(data["passes"]))
        if options:
            assert any(p[1] > p[2] for p in passes), passes
            if "--conf" in options:
                assert all(p[1] == 7 for p in passes)
            if "STBL_DRAFT_ALT" in env:
                assert all(len(p[3]) == 3 and all(0 <= t < vocab for t in p[3]) for p in passes)
        return data["ids"], data["logits"]


def suite(root, lib, name, turns, spec):
    out = root / ("spec" if spec else "baseline")
    out.mkdir(exist_ok=True)
    payload = dict(name=name, cat="orig", tokens=5, turns=[dict(ids=ids, text="") for ids in turns])
    (root / "inputs" / (name + ".json")).write_text(json.dumps(payload))
    with patch.dict(os.environ, PRICES, SUITE_NOSPEC=str(int(not spec))), patch.object(bench_suite, "CKPT", str(root)):
        bench_suite.run(str(out), name, str(root), str(lib), 0)
    hist = json.loads((out / (name + ".json")).read_text())["verify_n_hist"]
    assert bool(sum(hist[1:])) == spec
    record = read_run(out, name, paired=True)
    assert record["nospec"] != spec and bool(record["verified_drafts"]) == spec
    return (out / (name + ".ids.json")).read_bytes()


def server(root, lib, mode):
    state = root / mode
    state.mkdir()
    args = SimpleNamespace(lib=str(lib), ctx=128, state_dir=str(state), session_budget_gib=1, max_prefixes=1, prefix_min=1)
    fmt = SimpleNamespace(encode=lambda msgs, mode: " ".join(m["content"] for m in msgs))
    env = {"off": {"STBL_DSPARK": "0"}, "default": {}, "priced": PRICES}[mode]
    with patch.dict(os.environ, env), patch.multiple(serve, CKPT=str(root), Tok=Tok), \
            patch.object(serve.model_registry, "Format", return_value=fmt):
        eng = serve.Engine(args)
        try:
            widths = []
            forward = eng.lib.stbl_step_n

            def record(m, ids, count, logits, next_ids):
                widths.append(count)
                return forward(m, ids, count, logits, next_ids)

            eng.lib.stbl_step_n = record
            assert eng.draft == eng.lazy == (mode != "off")
            if mode == "default":
                assert all(x > 0 for x in run_module.prior_given())
                for key in ("STBL_VPRIOR_SCALE", "STBL_VCOST_CARRY", "STBL_DRAFT_CAL"):
                    assert run_module.c_env(key) == b"1"
            if mode == "priced":
                assert run_module.c_env("STBL_VPRIOR_AS") == PRICES["STBL_VPRIOR_AS"].encode()
            sess, events = serve.Session("one"), []
            first, _ = eng.turn(sess, PROMPT, 5, emit=lambda ids: events.append(ids.copy()), stream=True)
            assert events[-1] == first and all(first[:len(e)] == e for e in events)
            save, pos = eng.save_state(), eng.pos()
            eng.lib.stbl_reset(eng.m)
            eng.turn(serve.Session("two"), [15, 16], 3)

            def resume():
                eng.load_state(save)
                assert eng.pos() == pos
                choice = serve.Choice(sampler=serve.Sampler(0.8, top_k=4, seed=173))
                out, stats = eng.turn(copy.deepcopy(sess), [14, 13], 6, ch=choice)
                assert stats["cached_tokens"] == pos and not choice.gpu[0]
                return out

            second = resume()
            assert second == resume()
            if mode == "priced":
                assert max(widths) > 1, widths
            return first, second
        finally:
            eng.lib.stbl_close(eng.m)


def main(build, sim):
    lib = str(build / "host_draft.so")
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), patch.object(run_module, "Tok", Tok):
        for key in list(os.environ):
            if key.startswith(("STBL_", "SUITE_")):
                del os.environ[key]
        root = Path(tmp)
        subprocess.run([build / "test_host_decode", "--draft", root], check=True)
        (root / "tokenizer-compat").mkdir()
        (root / "tokenizer-compat" / "tokenizer.json").write_text("{}")
        (root / "inputs").mkdir()
        check_rounds(root, build, sim)
        prompt = root / "forward-ids"
        prompt.write_text(" ".join(map(str, range(10, 34))))
        verify = [sys.executable, "-B", Path(__file__).with_name("check_forward.py"), "--lib", lib,
                  "--ckpt", root, "--ids", prompt]
        for width in range(1, 9):
            subprocess.run([*verify, "--forward", str(width), "--rollback", "random"], check=True)
        subprocess.run([*verify, "--draft", "1", "--tokens", "40"], check=True)
        for flags in (["--forward", "9"], ["--rollback", "silent"], ["--draft", "1", "--forward", "4"]):
            assert subprocess.run([*verify, *flags], capture_output=True).returncode == 2
        baseline = run_cli(root, lib, [], {})
        for options, env in ((["--spec"], PRICES), (["--spec", "--conf", "0"], PRICES),
                             (["--spec"], dict(PRICES, STBL_MTP_DRAFTS="3", STBL_DRAFT_ALT="1")),
                             (["--spec"], dict(PRICES, STBL_CONF_MARGIN="0", STBL_QW_MTP_HNORM="1"))):
            actual = run_cli(root, lib, options, env)
            assert len(actual[0]) > 1 and all(np.array_equal(a, b) for a, b in zip(actual, baseline))
        for name, turns in (("one", [PROMPT]), ("two", [list(range(16)), [13, 14]])):
            assert suite(root, lib, name, turns, False) == suite(root, lib, name, turns, True)
        expected = server(root, lib, "off")
        for mode in ("default", "priced"):
            assert server(root, lib, mode) == expected
            assert run_module.c_env("STBL_VPRIOR_AS") is None
    print("PASS host draft CLI logits, two suite samples, default server, session switch and seeded sampling")


if __name__ == "__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:]))
