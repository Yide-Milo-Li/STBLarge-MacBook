"""Host test of scripts/bench_suite.py against the entry points the Metal engine library has.

The suite binds its library through ctypes, some entry points always and some only beside
another one (stbl_leaf_stats beside stbl_draft_leaf). A library that lacks one of them fails
before the engine opens, which no test of the library itself shows. Here `bench_suite.run` runs
whole, as on macOS (no /proc, no /dev/shm), over a stand-in that has exactly the entry points
stbl/metal/engine/stbl_api.cpp defines and a small deterministic model behind them.

Usage: test_suite_entry.py --tmp DIR        (Python and NumPy only, on any host)
"""
import argparse
import ctypes
import json
import os
import re
import shutil
import sys
from unittest.mock import patch

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
API = os.path.join(REPO, "stbl", "metal", "engine", "stbl_api.cpp")
sys.path[:0] = [os.path.join(REPO, "scripts"), os.path.join(REPO, "stbl")]
import bench_suite  # noqa: E402
import run as run_module  # noqa: E402

VOCAB, EOS = 97, 3
NO_DRAFT = "no draft head: open with STBL_DSPARK=1"
failures = 0
checks = 0


def expect(ok, what):
    global failures, checks
    checks += 1
    if not ok:
        failures += 1
        print(f"FAIL: {what}", file=sys.stderr)


def exported():
    """The entry points stbl_api.cpp defines."""
    with open(API, encoding="utf-8") as f:
        text = f.read()
    return set(re.findall(r"^[A-Za-z][^\n(]*?\b(stbl_\w+)\(", text[text.index('extern "C" {'):], re.M))


def model(token, position):
    """The stand-in's greedy token after `token` at `position`: never the end token."""
    return 4 + (token * 31 + position * 17) % (VOCAB - 4)


class Entry:
    """One entry point: callable, and takes the argtypes and restype the suite sets."""

    def __init__(self, call):
        self.call = call

    def __call__(self, *args):
        return self.call(*args)


class Library:
    """What ctypes.CDLL returns, with the given entry points and no others."""

    def __init__(self, names, eos_at=()):
        self.names, self.eos_at, self.entries = set(names), set(eos_at), {}
        self.fed, self.ctx, self.last, self.err, self.closed = [], None, 0, "", False
        self.limited = False

    def __getattr__(self, name):
        if not name.startswith("stbl_") or name not in self.names:
            raise AttributeError(name)
        if name not in self.entries:
            call = getattr(self, "do_" + name[len("stbl_"):], None)
            if call is None:
                raise AssertionError(f"bench_suite.py uses {name}, which this test has no stand-in for")
            self.entries[name] = Entry(call)
        return self.entries[name]

    def feed(self, token):
        position = len(self.fed)
        self.fed.append(int(token))
        return EOS if position in self.eos_at else model(int(token), position)

    def forward(self, tokens, n, logits, rows, nxt):
        if len(self.fed) + n > self.ctx:
            self.err = "context full"
            return -1
        for i in range(n):
            nxt[i] = self.feed(tokens[i])
        if logits is not None:  # the last `rows` positions, as the engine writes them
            for r, i in enumerate(range(n - rows, n)):
                row = np.ctypeslib.as_array((ctypes.c_float * VOCAB).from_address(logits.value + 4 * VOCAB * r))
                row[:] = 0.0
                row[nxt[i]], row[(nxt[i] + 1) % VOCAB] = 5.0, 2.5
        self.last = n
        return 0

    def do_open(self, path, ctx, slots, err, errlen):
        self.ctx = ctx
        return 1

    def do_metal_open_with_limits(self, path, ctx, slots, err, errlen):
        self.limited = True
        return self.do_open(path, ctx, slots, err, errlen)

    def do_metal_kv_stats(self, m, out, count):
        raise AssertionError("the suite only needs to check whether the library supports tiered KV")

    def do_metal_kv_policy(self, *args):
        raise AssertionError("the suite only needs to check whether the library supports an explicit KV policy")

    def do_close(self, m):
        self.closed = True

    def do_vocab(self, m):
        return VOCAB

    def do_error(self, m):
        return self.err.encode()

    def do_stats(self, m, hits, misses):
        hits._obj.value, misses._obj.value = 300 * len(self.fed), 20 * len(self.fed)

    def do_step_n(self, m, tokens, n, logits, nxt):
        return self.forward(tokens, n, logits, n, nxt)

    def do_prefill(self, m, tokens, n, logits):
        nxt = [0] * n
        return self.forward(tokens, n, logits, 1, nxt) or nxt[-1]

    def do_rollback(self, m, keep):
        return 0 if keep == self.last else -1

    def do_rollback_path(self, m, keep, leaf, k, miss):
        return 0 if keep == self.last and not leaf else -1

    def do_draft(self, m, token, ids, conf):
        self.err = NO_DRAFT
        return -1

    def do_draft_auto(self, m, token, ids, conf, a, s, draft_s):
        self.err = NO_DRAFT
        return -1

    def do_draft_lazy(self, m):
        return 0

    def do_head_screen_mode(self, m):
        return 0

    def do_draft_leaf(self, m, depth, token):
        return 0

    def do_draft_stats(self, m, hits, misses):
        hits._obj.value = misses._obj.value = 0

    def do_leaf_stats(self, m, out, n):
        return 0

    def do_prefetch(self, m, out):
        for i in range(4):
            out[i] = 0


class ZeroDraft(Library):
    """An auto round that prices even the first draft above its expected saving."""

    def do_draft_lazy(self, m):
        return 1

    def do_draft_auto(self, *args):
        return 0

    def do_step(self, m, token, logits):
        nxt = [0]
        return self.forward([token], 1, logits, 1, nxt) or nxt[0]

    def do_draft_alt(self, m, alt):
        pass

    def do_lookahead(self, m, out):
        pass

    def do_timing(self, m, out, n):
        return 9


class CLibrary:
    """ctypes.CDLL(None) as stbl/run.py uses it: the C library's getenv."""

    def __init__(self):
        self.getenv = Entry(lambda name: os.environ[name.decode()].encode() if name.decode() in os.environ else None)


class Tok:
    ckpt = None
    eos_token_id, eos_ids = EOS, {EOS}

    def __init__(self, ckpt):
        pass

    def decode(self, ids):
        return " ".join(map(str, ids))


def no_proc(path, *args, **kwargs):
    """`open` on a host without /proc and /dev/shm."""
    if str(path).startswith(("/proc/", "/dev/shm/")):
        raise FileNotFoundError(path)
    return open(path, *args, **kwargs)


def suite(tmp, name, turns, cap, names, env, eos_at=(), tokens=0, library=Library):
    """One `bench_suite.py run` over the stand-in. Returns the library, the two JSON files the
    run wrote, its logits file, and the exception that ended it, if one did."""
    bench, out = os.path.join(tmp, "bench"), os.path.join(tmp, "out-" + name)
    os.makedirs(os.path.join(bench, "inputs"), exist_ok=True)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(bench, "inputs", name + ".json"), "w") as f:
        json.dump({"name": name, "cat": "orig", "tokens": cap, "turns": [{"text": "", "ids": ids} for ids in turns]}, f)
    lib = library(names, eos_at)
    saved = (dict(os.environ), ctypes.CDLL, run_module.Tok, list(sys.path))
    ctypes.CDLL, run_module.Tok, bench_suite.open = (lambda path: CLibrary() if path is None else lib), Tok, no_proc
    for key in [k for k in os.environ if k.startswith(("STBL_", "SUITE_"))]:
        del os.environ[key]
    os.environ.update(env, STBL_NOSWAP="0")  # A re-exec would discard the in-process library.
    error = None
    try:
        bench_suite.run(out, name, bench, os.path.join(REPO, "stbl", "libstbl.so"), tokens)
    except (SystemExit, AttributeError) as e:
        error = e
    finally:
        os.environ.clear()
        os.environ.update(saved[0])
        ctypes.CDLL, run_module.Tok, sys.path[:] = saved[1], saved[2], saved[3]
        del bench_suite.open
    if error is not None:
        return lib, None, None, None, error
    with open(os.path.join(out, name + ".json")) as f:
        stats = json.load(f)
    with open(os.path.join(out, name + ".ids.json")) as f:
        ids = json.load(f)
    return lib, stats, ids, np.load(os.path.join(out, name + ".top.npz")), None


def greedy(turns, cap, eos_at=()):
    """What the suite has to feed and generate: every turn's prompt after the tokens left over
    from the turn before, then one token a forward until the cap or the end token."""
    fed, gens, pending, position = [], [], [], 0
    for ids in turns:
        feed = pending + ids
        fed.append(feed)
        for token in feed:
            nxt = EOS if position in eos_at else model(token, position)
            position += 1
        out = [nxt]
        while len(out) < cap and out[-1] != EOS:
            out.append(EOS if position in eos_at else model(out[-1], position))
            position += 1
        gens.append(out)
        pending = [out[-1]] + ([] if out[-1] == EOS else [EOS])
    return fed, gens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tmp", required=True)
    a = p.parse_args()
    shutil.rmtree(a.tmp, ignore_errors=True)
    os.makedirs(a.tmp)
    names = exported()
    expect({"stbl_open", "stbl_step_n", "stbl_prefill", "stbl_close"} <= names, f"the entry points of {API} were not read: {sorted(names)}")
    with open(API, encoding="utf-8") as f:
        expect(f'"{NO_DRAFT}"' in f.read(), "the stand-in does not refuse a draft in the library's words")
    nospec = {"SUITE_NOSPEC": "1"}

    # One turn, cut at the cap.
    prompt = [11, 12, 13, 14, 15]
    lib, stats, ids, top, error = suite(a.tmp, "one", [prompt], 6, names, nospec)
    expect(error is None, f"a run without drafts ended with {error!r}")
    if error is None:
        fed, gens = greedy([prompt], 6)
        expect(ids["fed_ids"] == fed and ids["gen_ids"] == gens, f"one turn: fed {ids['fed_ids']} and generated {ids['gen_ids']}")
        expect(lib.fed == fed[0] + gens[0][:-1], "one turn: the engine was not fed the prompt and then each token once")
        expect(lib.closed and lib.ctx >= len(prompt) + 6, "one turn: the engine was not opened for the sample and closed")
        turn = stats["turns"][0]
        expect(stats.get("nospec") is True and stats["gen_tokens"] == 6 and turn["passes"] == 5 and stats["tokens_per_pass"] == 1.0,
               f"one turn: {stats.get('nospec')}, {stats['gen_tokens']} tokens in {turn['passes']} passes")
        expect(turn["eos"] is False and turn["leaf_stats"] is None and turn["drafts_verified_per_pass"] == 0.0, "one turn: the turn's record")
        expect(stats["misses_per_token"] == 20.0, f"one turn: {stats['misses_per_token']} misses a token from stbl_stats")
        expect(stats["machine"]["uptime_h"] is None and stats["machine"]["bench_runs_since_boot"] is None, "no /proc, yet an uptime")
        expect(ids["top"] == "top2" and top["arr_0"].shape == (6, 2) and top["arr_0"].tolist() == [[5.0, 2.5]] * 6, "one turn: the two top logits")

    # Two turns: the first ends at the end token, the second at the cap, which the option lowers.
    turns = [[21, 22, 23], [31, 32]]
    lib, stats, ids, top, error = suite(a.tmp, "two", turns, 9, names, nospec, eos_at={5}, tokens=4)
    expect(error is None, f"a run of two turns ended with {error!r}")
    if error is None:
        fed, gens = greedy(turns, 4, eos_at={5})
        expect(gens[0][-1] == EOS and len(gens[0]) == 4 and len(gens[1]) == 4, f"the test's own turns: {gens}")
        expect(ids["fed_ids"] == fed and ids["gen_ids"] == gens, f"two turns: fed {ids['fed_ids']} and generated {ids['gen_ids']}")
        expect([t["eos"] for t in stats["turns"]] == [True, False], "two turns: which turn ended at the end token")
        expect(len(lib.fed) == stats["turns"][-1]["context_end"], "two turns: the positions the engine took against context_end")

    lib, stats, ids, top, error = suite(a.tmp, "zero", [prompt], 6, names, {}, library=ZeroDraft)
    expect(error is None and ids["gen_ids"] == greedy([prompt], 6)[1] and stats["turns"][0]["passes"] == 5,
           f"a zero-draft auto round must still advance one token: {error!r}")

    # A library whose draft call fails, as the engine's does without a draft head: the suite ends with its words.
    lib, stats, ids, top, error = suite(a.tmp, "spec", [prompt], 6, names, {})
    expect(isinstance(error, SystemExit) and "no draft head" in str(error.code), f"a run with drafts ended with {error!r}")

    # An older Metal build can be missing any of the optional entry points.
    with patch.object(bench_suite.backends, "SYSTEM", "Darwin"):
        for setting, value in (("STBL_METAL_KV_HOT", "4"), ("STBL_METAL_KV_TRACE", "trace.jsonl")):
            lib, _, _, _, error = suite(a.tmp, setting, [prompt], 6, names - {"stbl_metal_kv_stats"}, {**nospec, setting: value})
            expect(isinstance(error, SystemExit) and "lacks tiered KV" in str(error) and lib.ctx is None,
                   f"old library opened with {setting}: {error!r}")
        env = {**nospec, "STBL_METAL_KV_HOT": "4", "STBL_CACHE_RESERVE_GIB": "2"}
        limited = "stbl_metal_open_with_limits"
        lib, _, _, _, error = suite(a.tmp, "kv-only", [prompt], 6, names - {limited}, env)
        expect(isinstance(error, SystemExit) and limited in str(error) and lib.ctx is None, f"cache limit ignored: {error!r}")
        lib, _, ids, _, error = suite(a.tmp, "kv-limits", [prompt], 6, names, env)
        expect(error is None and lib.limited and lib.closed and ids["gen_ids"] == greedy([prompt], 6)[1],
               f"tiered KV with cache limits: {error!r}")
        for ctx in (32768, 32769):
            env = {**nospec, "STBL_METAL_KV_POLICY": "auto", "SUITE_CTX": str(ctx)}
            lib, _, ids, _, error = suite(a.tmp, f"auto-{ctx}", [prompt], 6, names, env)
            expect(error is None and lib.ctx == ctx and lib.limited == (ctx > 32768) and lib.closed,
                   f"automatic KV at context {ctx}: {error!r}")

    # The test sees a library that lacks an entry point the suite binds beside another one.
    lib, stats, ids, top, error = suite(a.tmp, "lacks", [prompt], 6, names - {"stbl_leaf_stats"}, nospec)
    expect(isinstance(error, AttributeError) and "stbl_leaf_stats" in str(error), f"without stbl_leaf_stats the run ended with {error!r}")
    lib, stats, ids, top, error = suite(a.tmp, "lacks2", [prompt], 6, names - {"stbl_prefetch"}, nospec)
    expect(isinstance(error, AttributeError) and "stbl_prefetch" in str(error), f"without stbl_prefetch the run ended with {error!r}")

    # A library with neither leaf entry point is taken too (the suite asks for one first).
    lib, stats, ids, top, error = suite(a.tmp, "noleaf", [prompt], 6, names - {"stbl_leaf_stats", "stbl_draft_leaf"}, nospec)
    expect(error is None and "leaf_stats" not in stats["turns"][0], f"without the leaf entry points the run ended with {error!r}")

    if failures:
        print(f"test_suite_entry: {failures} of {checks} checks failed", file=sys.stderr)
        return 1
    print(f"PASS test_suite_entry: {checks} checks, {len(names)} entry points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
