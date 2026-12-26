"""Drive the compiled CPU decoder through the three Python clients, including real rejections."""
import contextlib
import copy
import ctypes
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from check_forward import bind
from test_suite_entry import Tok as SuiteTok, bench_suite, run_module
import serve


class Tok(SuiteTok):
    # A draft from the random fixture can contain the suite's EOS and shorten a fixed-width check.
    # The stop cases set their own EOS for both the host and device runs.
    eos_ids = frozenset()


# Price the verifier cheaply per extra position so the tiny, randomly
# initialized fixture always exercises nonempty blocks, even under load.
PRICES = dict(STBL_CONF_DYN_VER="0", STBL_VPRIOR_AS="0.1,0.00001", STBL_VCOST_CARRY="0")
PROMPT = [10, 11, 12]
FIXED, CAP3 = ["--spec", "--conf", "0"], dict(PRICES, STBL_MTP_DRAFTS="3")
# A draft never pays at a chance of 1 in 8,000. A retry comes after at most 50 rounds, whatever they take.
SHUT = dict(STBL_VPRIOR_AS="0.09,0.011", STBL_VCOST_CARRY="0", STBL_QW_CAL_PRIOR="-9,0", STBL_DRAFT_CAL="0")


def check_rounds(root, build):
    ids, routes = root / "ids", root / "routes"
    ids.write_text("10 11 12")
    log = subprocess.check_output([build / "host_decode", "--any-shape", "--threads", "1", "--ckpt", root,
                                   "--ids", ids, "--out", root / "stages", "--forward", "3", "--draft", "2",
                                   "--routes", routes], text=True)
    rounds = [s for s in log.splitlines() if s.startswith("round ")]
    assert len(rounds) == 2 and all(s.count(" margin ") == 7 and " accepted " in s for s in rounds)
    rows = [line.split() for line in routes.read_text().splitlines()[1:]]
    assert rows.pop() == ["end", str(len(rows))]
    drafts = [row[2:] for row in rows if row[0] == "mtp"]
    assert len(drafts) == 2 * 7 and all(len(set(ids)) == 4 for ids in drafts)
    assert {row[1] for row in rows if row[0] == "main"} > {"0"}


def cli(root, lib, options, env, *, checkpoint=None, vocab=96, tokens=6, ctx=4096):
    """One run of run.py: its token IDs, logits and passes."""
    path = root / "sample.npz"
    argv = ["run.py", str(path), "--prompt", "test", "--tokens", str(tokens), "--ctx", str(ctx),
            "--model", str(checkpoint or root), *options]
    fmt = SimpleNamespace(encode_ids=lambda *args: PROMPT)
    with patch.dict(os.environ, env), patch.object(run_module.backends, "choose", return_value=lib), patch.object(sys, "argv", argv), \
            patch.object(run_module.model_registry, "Format", return_value=fmt), patch.object(run_module, "raise_memlock"):
        run_module.main()
    with np.load(path) as data:
        ids, logits, passes = data["ids"], data["logits"], json.loads(str(data["passes"]))
        assert list(data["prompt_ids"]) == PROMPT and np.isfinite(logits).all()
    assert ids.ndim == 1 and logits.shape == (len(ids), vocab)
    return ids, logits, passes


def run_cli(root, lib, options, env, **kwargs):
    ids, logits, passes = cli(root, lib, options, env, **kwargs)
    assert len(ids) == 6
    if options:
        assert any(p[1] > p[2] for p in passes), passes
        if "--conf" in options:
            assert all(p[1] == 7 for p in passes)
        if "STBL_DRAFT_ALT" in env:
            vocab = logits.shape[1]
            assert all(len(p[3]) == 3 and all(0 <= t < vocab for t in p[3]) for p in passes)
    return ids, logits


def same(actual, serial):
    return all(a.shape == b.shape and a.tobytes() == b.tobytes() for a, b in zip(actual[:2], serial[:2]))


def check_bounds(run, contexts=(3, 8, 10, 11, 14)):
    """Replies that exactly fill their context: drafts change neither the output nor where it stops.

    run(options, env, tokens, ctx) is cli() on one checkpoint. With the three prompt tokens the contexts leave no
    position, five, one too few for the widest forward, exactly enough, and enough for several rounds of drafts.
    """
    modes = [(["--spec"], PRICES), (FIXED, PRICES), (["--spec"], CAP3), (FIXED, CAP3),
             (["--spec"], dict(CAP3, STBL_DRAFT_ALT="1"))]

    for ctx in contexts:
        tokens = ctx - len(PROMPT) + 1  # the last token is never fed
        serial = run([], {}, tokens, ctx)
        assert len(serial[0]) == tokens
        for options, env in modes:
            actual, cap = run(options, env, tokens, ctx), int(env.get("STBL_MTP_DRAFTS", 7))
            passes, room = actual[2], ctx - len(PROMPT)
            assert same(actual, serial), (ctx, options, env)
            assert bool(passes) == (tokens > 1)
            assert any(p[1] for p in passes) == (room >= 8), (ctx, options, passes)
            for conf, drafts, kept, *alt in passes:
                drafted = room >= 8  # the widest forward: no draft head runs with less
                assert drafts <= (cap if drafted else 0) and drafts < room, (ctx, options, passes)
                if options == FIXED:
                    assert drafts == cap * drafted
                if alt:
                    assert len(alt[0]) == cap * drafted
                room -= kept + 1

    # The last serial run is the longest. End it at the token whose first occurrence comes last.
    ids = serial[0].tolist()
    stop = max(map(ids.index, ids))
    with patch.object(Tok, "eos_ids", {ids[stop]}):
        for options, env in [([], {}), *modes]:
            ended = run(options, env, tokens, ctx)
            assert same(ended, [a[:stop + 1] for a in serial[:2]]), (options, env, ended[0])

    # One token more than the context holds is an error with drafts as without.
    for options, env in [([], {}), *modes]:
        try:
            run(options, env, 7, 8)
        except SystemExit as e:
            assert str(e).startswith("stbl: ")
        else:
            raise AssertionError(f"{options} ran past its context")


def burst(root, lib, text, options, tokens, ctx, depth):
    """run.py on the host decoder with the next tokens of text as drafts, so that their verification accepts them all.

    With depth, draft depth - 1 is wrong and the right token there is the leaf, the forward's last column. The host has
    no leaf, so the leaf's path runs as a forward of its own from the same state, and again when the leaf is kept.
    Returns cli()'s results, the printed (step, token) pairs, the stbl_rollback_path calls (keep, leaf, k) and the
    positions the engine held at the close.
    """
    host = bind(Path(lib))
    step_n, rollback, close = host.stbl_step_n, host.stbl_rollback, host.stbl_close
    rollbacks, positions, drafted, path, state = [], [], [], [], []

    def draft(m, token, out, conf, *price):
        p = host.stbl_pos(m)
        assert text[p] == token
        out[:7] = text[p + 1:p + 8]
        drafted.append(p)
        if depth:
            out[depth - 1] = (out[depth - 1] + 1) % host.stbl_vocab(m)
        return 6 if depth else 7  # the leaf takes the eighth column

    def draft_leaf(m, at, token):
        assert drafted and drafted[-1] == host.stbl_pos(m), "a leaf asked for without a draft"
        at._obj.value, token._obj.value = depth, text[drafted[-1] + depth]
        return int(depth > 0)

    def leaf_path(m, logits=None, choices=None):
        n = len(path)
        assert step_n(m, (ctypes.c_int * n)(*path), n, logits, choices) == 0

    def verify(m, ids, n, logits, choices):
        path.clear()
        # The leaf occupies column eight. before_stop drops it when it cuts the block.
        if not (depth and n == 8 and drafted[-1] == host.stbl_pos(m)):
            return step_n(m, ids, n, logits, choices)
        path.extend([*ids[:depth], ids[n - 1]])
        size, row = host.stbl_state_size(m), 4 * host.stbl_vocab(m)
        state[:] = [ctypes.create_string_buffer(size), size]
        assert host.stbl_state_save(m, *state) == size
        rows, picks = ctypes.create_string_buffer(len(path) * row), (ctypes.c_int * len(path))()
        leaf_path(m, rows, picks)
        assert host.stbl_state_load(m, *state) == 0
        ctypes.memmove(logits.value + (n - 1) * row, rows.raw[-row:], row)
        choices[n - 1] = picks[-1]
        return step_n(m, ids, n - 1, logits, choices)

    def rollback_path(m, keep, leaf, k, miss):
        rollbacks.append((keep, leaf, k))
        if leaf:
            assert host.stbl_state_load(m, *state) == 0
            leaf_path(m)
        return rollback(m, keep)

    def closing(m):
        positions.append(host.stbl_pos(m))
        close(m)

    host.stbl_draft = host.stbl_draft_auto = draft
    host.stbl_draft_leaf, host.stbl_step_n, host.stbl_rollback_path, host.stbl_close = draft_leaf, verify, rollback_path, closing
    load, log = ctypes.CDLL, io.StringIO()
    with patch.object(ctypes, "CDLL", lambda name: host if name == lib else load(name)), contextlib.redirect_stdout(log):
        result = cli(root, lib, options, PRICES, tokens=tokens, ctx=ctx)
    steps = [line.split() for line in log.getvalue().splitlines() if line.startswith("stbl: step ")]
    return result, [(int(s[2]), int(s[4])) for s in steps], rollbacks, positions


def check_bursts(root, lib):
    """A round accepted past the end of the reply prints and keeps only the reply, but reports all its matches."""
    serial = cli(root, lib, [], {}, tokens=24)
    ids = serial[0].tolist()
    # (--tokens, --ctx, the end token's index in the reply, the leaf's depth) -> the rollbacks (keep, leaf, k)
    cases = [((4, 4096, None, 0), [(3, 0, 7)]),
             ((12, 4096, None, 0), [(8, 0, 7), (3, 0, 7)]),
             ((14, 4096, 4, 0), [(4, 0, 3)]),              # only drafts before EOS are fed
             ((10, 12, None, 0), [(8, 0, 7), (1, 0, 0)]),  # one position left: no draft, and no leaf to ask for
             ((3, 4096, None, 2), [(2, 0, 1)]),            # the leaf's token is the last one: output, not kept
             ((4, 4096, None, 2), [(3, 1, 1)]),
             ((6, 4096, None, 2), [(3, 1, 1), (2, 0, 1)]),
             ((14, 4096, 2, 2), [(2, 0, 1)]),              # the leaf is the end token
             ((14, 4096, 3, 2), [(2, 0, 1), (1, 0, 0)])]   # EOS cuts the block, so the leaf's token goes in the next round
    for (tokens, ctx, end, depth), expected in cases:
        assert end is None or ids.index(ids[end]) == end
        n = tokens if end is None else end + 1
        # Only lazy drafts hang a leaf.
        for options in (["--spec"],) if depth else (["--spec"], FIXED):
            with patch.object(Tok, "eos_ids", {ids[end]} if end is not None else Tok.eos_ids):
                actual, steps, rollbacks, positions = burst(root, lib, PROMPT + ids, options, tokens, ctx, depth)
            case = options, tokens, ctx, end, depth
            assert same(actual, [a[:n] for a in serial[:2]]), case
            assert steps == list(enumerate(ids[:n]))[1:], (case, steps)
            assert rollbacks == expected and [p[2] for p in actual[2]] == [r[2] for r in expected], (case, rollbacks)
            assert positions == [len(PROMPT) + n - 1], (case, positions)  # the last token is never fed


def suite(root, lib, name, turns, spec):
    out = root / ("spec" if spec else "baseline")
    out.mkdir(exist_ok=True)
    payload = dict(name=name, cat="orig", tokens=5, turns=[dict(ids=ids, text="") for ids in turns])
    (root / "inputs" / (name + ".json")).write_text(json.dumps(payload))
    with patch.dict(os.environ, PRICES, SUITE_NOSPEC=str(int(not spec))), patch.object(bench_suite, "CKPT", str(root)):
        bench_suite.run(str(out), name, str(root), str(lib), 0)
    stats = json.loads((out / (name + ".json")).read_text())
    ids = json.loads((out / (name + ".ids.json")).read_text())["gen_ids"]
    hist = stats["verify_n_hist"]
    assert bool(sum(hist[1:])) == spec and stats.get("nospec", False) != spec
    assert stats["gen_tokens"] == sum(map(len, ids)) and sum(hist) == sum(t["passes"] for t in stats["turns"])
    return (out / (name + ".ids.json")).read_bytes()


def server(root, lib, mode):
    state = root / mode
    state.mkdir()
    args = SimpleNamespace(lib=str(lib), ctx=128, state_dir=str(state), session_budget_gib=1, max_prefixes=1, prefix_min=1)
    fmt = SimpleNamespace(encode=lambda msgs, mode: " ".join(m["content"] for m in msgs))
    env = {"off": {"STBL_DSPARK": "0"}, "default": {}, "priced": PRICES, "retry": dict(SHUT, STBL_DRAFT_RETRY="1")}[mode]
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
            widths.clear()
            eng.lib.stbl_reset(eng.m)
            eng.eos_ids = frozenset()  # all 100 tokens, because a slow step can put the retry off to round 50
            choice = serve.Choice(sampler=serve.Sampler(0.8, top_k=4, seed=29))
            third, _ = eng.turn(serve.Session("three"), PROMPT, 100, ch=choice)
            if mode == "retry":
                assert max(widths) == 2, widths
            return first, second, third
        finally:
            eng.lib.stbl_close(eng.m)


def main(build):
    lib = str(build / "host_draft.so")
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), patch.object(run_module, "Tok", Tok):
        for key in list(os.environ):
            if key.startswith(("STBL_", "SUITE_")):
                del os.environ[key]
        os.environ["STBL_NOSWAP"] = "0"  # Keep the in-process tokenizer across run.py calls.
        root = Path(tmp)
        subprocess.run([build / "test_host_decode", "--draft", root], check=True)
        (root / "tokenizer-compat").mkdir()
        (root / "tokenizer-compat" / "tokenizer.json").write_text("{}")
        (root / "inputs").mkdir()
        check_rounds(root, build)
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
        check_bounds(lambda options, env, tokens, ctx: cli(root, lib, options, env, tokens=tokens, ctx=ctx))
        check_bursts(root, lib)
        serial = cli(root, lib, [], {}, tokens=64)
        for retry in "01":
            actual = cli(root, lib, ["--spec"], dict(SHUT, STBL_DRAFT_RETRY=retry), tokens=64)
            assert same(actual, serial) and any(p[1] for p in actual[2]) == (retry == "1"), actual[2]
        for name, turns in (("one", [PROMPT]), ("two", [list(range(16)), [13, 14]])):
            assert suite(root, lib, name, turns, False) == suite(root, lib, name, turns, True)
        expected = server(root, lib, "off")
        for mode in ("default", "priced", "retry"):
            assert server(root, lib, mode) == expected
            assert run_module.c_env("STBL_VPRIOR_AS") is None
    print("PASS host draft CLI logits, context bounds, accepted bursts, two suite samples, default server, retries, session switch and seeded sampling")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
