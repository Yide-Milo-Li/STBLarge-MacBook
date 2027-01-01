"""serve.py's request handling on a stand-in library (no GPU, no weights): the real chat encoding of the checkpoint's model
(models/<model_type>/chat.py, tools.py) and serve.py's own code, with libstbl replaced by FakeLib, which keeps the sequence the
way the engine does (prefill, step_n with a leaf column, rollback_path, state save / load / reset) and whose "model" is a
function of the whole sequence: a position's logits are drawn from a hash of every token before it, so any token fed out of
place changes what follows. The tokenizer is one id per character (the special tokens one id each).

usage: test_serve.py [--only GROUP,...] [CHECKPOINT_DIR]   (config.json and chat_template.jinja; default STBL_QWEN or
  testdata/Qwen3.8-Flash-Next; --list: the groups)
Each check prints PASS / FAIL; a counter-example (the old code or a broken variant) must make its check fail ("caught").
Exit status 0 only when every check passes and every counter-example is caught.
"""

import argparse
import contextlib
import copy
import ctypes
import functools
import json
import os
import re
import sys
import socket
import struct
import tempfile
import threading
import time
import types
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SPECIAL = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
           "<tool_response>", "</tool_response>"]
EOS = 1  # <|im_end|>
BASE = 1000  # a character c is id BASE + ord(c)
VOCAB = BASE + 128  # ASCII; the model only draws from it


class FakeTok:
    """One id per character, the chat format's special strings one id each (as the real tokenizer's added tokens)."""
    eos_token_id = EOS
    eos_ids = frozenset([1, 2])

    def encode(self, text, add_special_tokens=True):
        ids, i = [], 0
        while i < len(text):
            for k, s in enumerate(SPECIAL):
                if text.startswith(s, i):
                    ids.append(k)
                    i += len(s)
                    break
            else:
                ids.append(BASE + ord(text[i]))
                i += 1
        return ids

    def encode_plain(self, text):
        return [BASE + ord(c) for c in text]

    def decode(self, ids):
        return "".join(SPECIAL[t] if t < BASE else chr(t - BASE) for t in ids)

    def token_bytes(self, t):
        return None if t < BASE else chr(t - BASE).encode("utf-8", "surrogatepass")  # (a model's whole vocabulary: surrogates in it)


@functools.lru_cache(1 << 15)  # (a draft's position and its verify forward ask for the same)
def drawn(h, n):
    return np.random.default_rng(h).normal(0.0, 2.0, n).astype(np.float32)


class Model:
    """The stand-in model: logits of the next token after a context. Random mode: drawn from a hash of the whole context
    over printable ASCII and the end token. Script mode (script set): the script's next token (counted from the end of the
    last prefill) is 40 above the rest, so the greedy output is the script."""

    def __init__(self):
        self.script, self.base, self.calls = None, 0, 0
        self.allowed = np.array([EOS] + [BASE + c for c in range(32, 127)] + [BASE + 10])
        self.bias = np.zeros(len(self.allowed), np.float32)
        self.bias[0] = -1.5  # the end token less often

    def logits(self, ctx):
        self.calls += 1
        h = zlib.crc32(np.asarray(ctx, np.int64).tobytes())
        z = np.full(VOCAB, -30.0, np.float32)
        z[self.allowed] = drawn(h, len(self.allowed)) + self.bias
        if self.script is not None:
            i = len(ctx) - self.base
            if 0 <= i < len(self.script):
                z[self.script[i]] = 40.0
        return z


def ranked(z):
    """The tokens the model draws from, best first, the lower id first of equals (the rest, all at the lowest logit, left out)."""
    i = np.flatnonzero(z > z.min())
    return i[np.argsort(-z[i], kind="stable")]


class FakeLib:
    """libstbl's calls serve.py makes, with the engine's sequence semantics (stbl.h, core/leaf_api.cu): step_n verifies
    [token, drafts, leaf] (the leaf at its depth's position), rollback_path keeps a prefix of the drafts' path or the leaf's
    path and refuses the misuses the engine refuses; a saved state is the sequence (another format is refused)."""

    def __init__(self, model):
        self.M, self.seq, self.batch, self.leaf, self.err = model, [], None, None, b""
        self.max_drafts, self.leaf_every, self.prefills, self.screen = 5, 0, [], 1
        self.miss_rank, self.leaf_rank = 1, 0  # a missed draft: the token of this rank; the leaf: of this rank (else the next)
        self.rounds, self.kept = 0, [0, 0, 0]  # rounds; rollbacks that kept the leaf, one position, more
        self.full = 0  # forwards asked for the full logits
        self.prefill_delay, self.step_delay = 0.0, 0.0  # seconds a prefill / a verify forward takes
        self.last_rows, self.logit_at_calls, self.logit_at_shift = None, 0, 0  # logit_at_shift: a counter-example's wrong row
        # stbl_sample_gpu (make_engine(sgpu=True)): calls; counter-examples: the noise at the position + sg_shift, the winner left out
        self.batch_rows, self.sg_calls, self.sg_shift, self.sg_drop = None, 0, 0, False

    # helpers
    def _fail(self, msg):
        self.err = msg.encode()
        return -1

    def _write(self, addr, rows):
        self.full += bool(addr)
        if addr:
            a = np.ctypeslib.as_array((ctypes.c_float * (len(rows) * VOCAB)).from_address(addr))
            a[:] = np.concatenate(rows)

    def greedy(self, ctx):
        return int(np.argmax(self.M.logits(ctx)))

    # the C API
    def stbl_open(self, path, ctx, x, err, n):
        return 1

    def stbl_vocab(self, m):
        return VOCAB

    def stbl_error(self, m):
        return self.err

    def stbl_stats(self, m, h, mi):
        h._obj.value, mi._obj.value = 0, 0

    def stbl_head_screen_mode(self, m):
        return self.screen

    def stbl_draft_lazy(self, m):
        return 1

    def stbl_pos(self, m):
        return len(self.seq) + (self.batch[1] if self.batch else 0)

    def stbl_reset(self, m):
        self.seq, self.batch, self.leaf = [], None, None

    def stbl_close(self, m):
        pass

    def stbl_prefill(self, m, arr, n, logits):
        if self.batch:
            return self._fail("prefill after an unresolved step_n")
        if n < 1:
            return self._fail("bad position count")
        ids = [arr[k] for k in range(n)]
        if self.prefill_delay:
            time.sleep(self.prefill_delay)
        self.prefills.append(ids)
        self.seq += ids
        self.M.base = len(self.seq)
        z = self.M.logits(self.seq)
        self._write(logits, [z])
        return int(np.argmax(z))

    def stbl_draft_auto(self, m, token, d, conf, a, s, draft_s):
        """Drafts: the greedy continuation after `token`, every fourth position's draft the runner-up (a miss); a count that
        varies with the position. Hangs a leaf (the first draft's runner-up at depth 1) every leaf_every rounds."""
        self.rounds += 1
        pos = len(self.seq)
        nd = min(self.max_drafts, 1 + pos % 5)
        ctx, out = self.seq + [token], []
        for j in range(nd):
            z = self.M.logits(ctx)
            top = ranked(z)
            t = int(top[self.miss_rank] if (pos + j) % 4 == 3 else top[0])
            out.append(t)
            ctx = ctx + [t]
        for j in range(8):
            d[j] = out[j] if j < nd else -1
            conf[j] = 2.0 if j < nd else float("nan")
        self.leaf = None
        if self.leaf_every and nd >= 1 and self.rounds % self.leaf_every == 0:
            z = self.M.logits(self.seq + [token])
            top = ranked(z)
            r = self.leaf_rank
            alt = int(top[r + 1]) if int(top[r]) == out[0] else int(top[r])
            self.leaf = (pos, 1, alt, nd + 1)  # p0, depth, token, column
        return nd

    def stbl_draft_leaf(self, m, ld, lt):
        if not self.leaf or self.leaf[0] != len(self.seq):
            return 0
        ld._obj.value, lt._obj.value = self.leaf[1], self.leaf[2]
        return 1

    def stbl_step_n(self, m, arr, n, logits, nx):
        if self.batch or n > 8 or n < 1:
            return self._fail("step_n: bad batch")
        toks, p0 = [arr[k] for k in range(n)], len(self.seq)
        if self.step_delay:  # (a sleep of 0 s takes longer than the forward)
            time.sleep(self.step_delay)
        leaf = self.leaf if self.leaf and self.leaf[0] == p0 and self.leaf[3] == n - 1 else None
        rows = []
        for j in range(n):
            ctx = self.seq + (toks[:leaf[1]] + [toks[j]] if leaf and j == leaf[3] else toks[:j + 1])
            z = self.M.logits(ctx)
            rows.append(z)
            nx[j] = int(np.argmax(z))
        self._write(logits, rows)
        self.batch = (p0, n, toks, leaf)
        self.last_rows = None if logits else rows  # stbl_top1 / stbl_logit_at: after a screened forward only
        self.batch_rows = rows
        return 0

    SG_CAP = 256

    def sample_gpu(self, m, n, pos, seed, choice, T, topk, cnt, tok, y, u, info):
        """stbl_sample_gpu's contract (stbl.h): each row's candidates (a superset of what Sampler's pick can give: the winners and a
        few more), their exact logits and uniforms; the GPU's way of finding them is core/sample.cu's (its CPU emulation)."""
        if n == 0:
            return self.SG_CAP
        self.sg_calls += 1
        if not self.batch or self.batch[1] != n:
            return self._fail("stbl_sample_gpu: not right after a verify forward of n positions")
        P = np.ctypeslib.as_array((ctypes.c_int64 * n).from_address(pos))
        C = np.ctypeslib.as_array((ctypes.c_int * n).from_address(cnt))
        TK, Y, U = (np.ctypeslib.as_array((ct * (n * self.SG_CAP)).from_address(a)) for ct, a in
                    ((ctypes.c_int, tok), (ctypes.c_float, y), (ctypes.c_double, u)))
        tot = 0
        for j, z in enumerate(self.batch_rows):
            uu = np.random.Generator(np.random.Philox(key=np.array([seed, choice], np.uint64),
                                                      counter=np.array([0, int(P[j]) + self.sg_shift, 0, 0], np.uint64))).random(VOCAB)
            if topk:
                need = np.nonzero(z >= np.partition(z, VOCAB - topk)[VOCAB - topk])[0]
            else:
                with np.errstate(divide="ignore"):
                    s = z.astype(np.float64) / T - np.log(-np.log(uu))
                need = np.nonzero(s >= s.max() - 1e-9 * (1 + abs(s.max())))[0]
                if self.sg_drop:
                    need = need[need != int(np.argmax(s))]
            extra = np.argsort(-z, kind="stable")[:5].tolist() + [(37 * j + int(P[j])) % VOCAB, 1000 + int(P[j]) % 100]
            c = np.array(sorted(set(need.tolist()) | set(extra)), np.int64)[::-1]  # in no order
            C[j] = len(c)
            TK[j * self.SG_CAP:j * self.SG_CAP + len(c)] = c
            Y[j * self.SG_CAP:j * self.SG_CAP + len(c)] = z[c]
            U[j * self.SG_CAP:j * self.SG_CAP + len(c)] = uu[c]
            tot += len(c)
        if info:
            np.ctypeslib.as_array((ctypes.c_int * 4).from_address(info))[:] = [0, tot, tot, int(C.max())]
        return 0

    def stbl_top1(self, m, out):
        if not self.last_rows:
            return -1
        for j, z in enumerate(self.last_rows):
            out[j] = float(z.max())
        return len(self.last_rows)

    def stbl_logit_at(self, m, count, rows, toks, out):
        self.logit_at_calls += 1
        if not self.last_rows:
            return self._fail("stbl_logit_at: the last forward was not screened")
        per = {}
        for i in range(count):
            r, t = rows[i], toks[i]
            per[r] = per.get(r, 0) + 1
            if not 0 <= r < len(self.last_rows) or not 0 <= t < VOCAB or per[r] > 2:
                return self._fail("stbl_logit_at: bad pair")
            out[i] = float(self.last_rows[r + self.logit_at_shift if r + self.logit_at_shift < len(self.last_rows) else r][t])
        return 0

    def stbl_rollback_path(self, m, keep, leaf, k, miss):
        if not self.batch:
            return self._fail("rollback_path without a forward")
        p0, n, toks, lf = self.batch
        if leaf and (not lf or keep != lf[1] + 1 or k != lf[1] - 1 or miss != lf[2]):
            return self._fail("stbl_rollback_path: no leaf in the last forward to keep")
        if lf and not leaf and keep > lf[3]:
            return self._fail("stbl_rollback_path: kept past the drafts")
        if keep < 1 or keep > n:
            return self._fail("rollback: bad keep")
        self.seq += toks[:lf[1]] + [lf[2]] if leaf else toks[:keep]
        self.kept[0 if leaf else min(keep, 2)] += 1
        self.batch, self.leaf = None, None
        return 0

    def stbl_rollback(self, m, keep):
        return self.stbl_rollback_path(m, keep, 0, 0, -1)

    def stbl_draft(self, m, token, d, conf):  # serve uses stbl_draft_auto (stbl_draft_lazy is 1)
        return self._fail("stbl_draft: not with lazy drafts")

    def stbl_state_size(self, m):
        return 16 + 4 * len(self.seq)

    def stbl_state_save(self, m, p, cap):
        b = b"FAKESES1" + len(self.seq).to_bytes(8, "little") + np.asarray(self.seq, np.int32).tobytes()
        if cap < len(b):
            return self._fail("small")
        ctypes.memmove(p, b, len(b))
        return len(b)

    def stbl_state_load(self, m, p, n):
        b = ctypes.string_at(p, n)
        if b[:8] != b"FAKESES1":
            return self._fail("state of another model or format")
        k = int.from_bytes(b[8:16], "little")
        self.seq, self.batch, self.leaf = np.frombuffer(b[16:16 + 4 * k], np.int32).tolist(), None, None
        return 0

    def stbl_cache_keys(self, m, k, n):
        return 0

    def stbl_cache_warm(self, m, k, n):
        return 0

    def stbl_cache_free_slots(self, m):
        return 0


class _Fn:
    """A FakeLib method as ctypes hands out a library function: argtypes / restype can be set on it."""

    def __init__(self, f):
        self.f = f

    def __call__(self, *a):
        return self.f(*a)


class LibProxy:
    def __init__(self, lib):
        self._lib = lib

    def __getattr__(self, name):
        fn = _Fn(getattr(self._lib, name))
        setattr(self, name, fn)
        return fn


class NoLeafProxy(LibProxy):
    """A library without the leaf's entry points (stbl_draft_leaf, stbl_rollback_path: core/leaf_api.cu)."""

    def __getattr__(self, name):
        if name in ("stbl_draft_leaf", "stbl_rollback_path"):
            raise AttributeError(name)
        return super().__getattr__(name)


def make_engine(ckpt, model=None, ctx=4096, prefix_min=8, budget_gib=0.5, sgpu=False, leaf=True, marks=False, draft=True):
    """serve.Engine on FakeLib (patched in through ctypes.CDLL) with the real chat format of ckpt. sgpu: the library has
    stbl_sample_gpu (else, as a library before it, sampling picks from the full logits on the host). leaf False: the library
    has no leaf entry points (NoLeafProxy). marks: --message-checkpoints. draft False: opened with STBL_DSPARK=0 (no draft
    head: the draft calls refused as core/spec.cu refuses them)."""
    import serve
    model = model or Model()
    lib = FakeLib(model)
    if sgpu:
        lib.stbl_sample_gpu = lib.sample_gpu
    if not draft:
        lib.stbl_draft_lazy = lambda m: 0
        lib.stbl_draft_auto = lib.stbl_draft = lambda *x: lib._fail("no draft head loaded (STBL_DSPARK)")
    dsp = os.environ.get("STBL_DSPARK")
    if not draft:
        os.environ["STBL_DSPARK"] = "0"
    work =tempfile.mkdtemp(prefix="stbl-test-serve-")
    so = os.path.join(work, "fake.so")
    with open(so, "wb") as f:
        f.write(b"fake")
    real = ctypes.CDLL
    proxy = LibProxy if leaf else NoLeafProxy
    ctypes.CDLL = lambda name, *a, **k: proxy(lib) if name == so else real(name, *a, **k)
    serve.Tok = lambda ck: FakeTok()
    serve.CKPT = ckpt
    try:
        eng = serve.Engine(argparse.Namespace(lib=so, ctx=ctx, state_dir=os.path.join(work, "state"), session_budget_gib=budget_gib,
                                              max_prefixes=8, prefix_min=prefix_min, message_checkpoints=marks))
    finally:
        ctypes.CDLL = real
        if not draft:  # the process's own setting again
            os.environ.pop("STBL_DSPARK")
            if dsp is not None:
                os.environ["STBL_DSPARK"] = dsp
    eng.t_start = 0
    eng.fake, eng.model = lib, model
    return eng


RESULTS = {"fail": 0, "uncaught": 0}


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    RESULTS["fail"] += not ok


def caught(name, ok, detail=""):
    """A counter-example: ok is whether its check failed, as it must."""
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}: {detail}", flush=True)
    RESULTS["uncaught"] += not ok


def run(fn):
    """fn's result, or the exception it raised (as a string)."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


SYS = {"role": "system", "content": "You are the assistant of the serve tests. Keep every answer short and exact."}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "the weather of a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                                           "days": {"type": "integer"}}}}}]


def chat(eng, req, sid=None):
    """One chat request through Engine (no HTTP): (out ids, stats)."""
    return eng.chat(req, sid or f"t-{os.urandom(4).hex()}", None)


# ---- P1: a system message or tools
def check_p1(ckpt):
    eng = make_engine(ckpt)
    msgs = [SYS, {"role": "user", "content": "hi"}]
    r = run(lambda: chat(eng, {"messages": msgs, "max_tokens": 6}))
    ok1 = isinstance(r, tuple) and r[1]["how"] == "fresh, prefix new"
    say("p1.system", ok1, r[1]["how"] if ok1 else r)
    r2 = run(lambda: chat(eng, {"messages": [SYS, {"role": "user", "content": "another question"}], "max_tokens": 6}))
    ok2 = isinstance(r2, tuple) and r2[1]["how"] == "fresh, prefix hit"
    # the prefix snapshot's output is the plain prefill's: the same request on an engine without snapshots
    plain = make_engine(ckpt, prefix_min=10 ** 6)
    r3 = run(lambda: chat(plain, {"messages": [SYS, {"role": "user", "content": "another question"}], "max_tokens": 6}))
    ok3 = ok2 and isinstance(r3, tuple) and r3[0] == r2[0] and r3[1]["how"] == "fresh"
    say("p1.prefix_hit_same_output", ok3, f"hit {r2[1]['how'] if ok2 else r2}, fed {r2[1]['prefill_tokens'] if ok2 else '?'} of "
        f"{r3[1]['prefill_tokens'] if ok3 else '?'}; ids equal {ok3}")
    r4 = run(lambda: chat(eng, {"messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS, "max_tokens": 6}))
    ok4 = isinstance(r4, tuple) and r4[1]["how"] == "fresh, prefix new"
    say("p1.tools_no_system", ok4, r4[1]["how"] if ok4 else r4)
    short = make_engine(ckpt, prefix_min=10 ** 6)
    r5 = run(lambda: chat(short, {"messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}], "max_tokens": 4}))
    say("p1.short_system", isinstance(r5, tuple) and r5[1]["how"] == "fresh", r5[1]["how"] if isinstance(r5, tuple) else r5)
    r6 = run(lambda: chat(eng, {"messages": [{"role": "user", "content": "only a user"}], "max_tokens": 4}))
    say("p1.user_only", isinstance(r6, tuple) and r6[1]["how"] == "fresh", r6[1]["how"] if isinstance(r6, tuple) else r6)
    # the cut: the system turn ends where the first user turn begins
    pt = eng.E.prefix(eng.with_tools(msgs, TOOLS)[0], "chat")
    full = eng.enc(eng.with_tools(msgs, TOOLS)[0], "chat")
    say("p1.cut", pt is not None and full.startswith(pt) and full[len(pt):].startswith("<|im_start|>user\n") and "<tools>" in pt,
        f"prefix {len(pt or '')} chars, then {full[len(pt or ''):][:18]!r}")
    # counter-example: the encoding of the system message alone (the code before) raises "No user query found"
    import model_registry
    keep = model_registry.Format.prefix
    model_registry.Format.prefix = lambda self, m, t: self.chat.encode(m[:1], t) if m and m[0].get("role") == "system" else None
    try:
        e = make_engine(ckpt)
        r = run(lambda: chat(e, {"messages": msgs, "max_tokens": 4}))
        caught("p1.system_alone", not isinstance(r, tuple), str(r)[:80])
    finally:
        model_registry.Format.prefix = keep


def answer(eng, out):
    """The assistant message a client sends back for a completion (serve's parse, as the response gives it)."""
    msg = eng.parse(out, "chat")
    m = {"role": "assistant", "content": msg.get("content") or (None if msg.get("tool_calls") else "")}
    if msg.get("tool_calls"):
        m["tool_calls"] = msg["tool_calls"]
    return m


def script(eng, text):
    eng.model.script = FakeTok().encode(text) + [EOS] if text is not None else None


def fresh_ids(ckpt, req):
    """The ids of req on a new engine without snapshots: the whole prompt prefilled."""
    e = make_engine(ckpt, prefix_min=10 ** 6)
    e.fake.leaf_every = 2
    return chat(e, req)[0]


# ---- P2: requests without a conversation id go on with the session their prompt starts with
def check_p2(ckpt):
    eng = make_engine(ckpt)
    eng.fake.leaf_every = 2

    def no_id(req):
        return eng.chat(req, f"conv-{os.urandom(4).hex()}", None, given=False)
    script(eng, "Sunny, 20 C.")
    m1 = [SYS, {"role": "user", "content": "weather in Irvine?"}]
    o1, s1 = no_id({"messages": m1, "max_tokens": 64})
    script(eng, None)
    m2 = m1 + [answer(eng, o1), {"role": "user", "content": "and tomorrow, in three words?"}]
    o2, s2 = no_id({"messages": m2, "max_tokens": 40})
    fed = len(eng.fake.prefills[-1])
    want = fresh_ids(ckpt, {"messages": m2, "max_tokens": 40})
    say("p2.resume", s2["how"] == "resumed by tokens" and s2["conversation_id"] == s1["conversation_id"] and o2 == want,
        f"how {s2['how']!r}, same session {s2['conversation_id'] == s1['conversation_id']}, fed {fed} of "
        f"{len(FakeTok().encode(eng.enc(m2, 'chat')))} prompt tokens, ids equal to the whole prefill {o2 == want} ({len(o2)} ids; "
        f"rounds so far: leaf kept {eng.fake.kept[0]}, one kept {eng.fake.kept[1]}, more {eng.fake.kept[2]})")
    # tool call round trip: the call parsed, the tool result sent back
    script(eng, "Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nIrvine\n</parameter>\n"
                "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")
    t1 = [SYS, {"role": "user", "content": "weather for 3 days?"}]
    o, st = no_id({"messages": t1, "tools": TOOLS, "max_tokens": 200})
    a = answer(eng, o)
    script(eng, None)
    t2 = t1 + [a, {"role": "tool", "tool_call_id": a["tool_calls"][0]["id"], "content": "{\"temp\": [20, 21, 19]}"}]
    o2, s2 = no_id({"messages": t2, "tools": TOOLS, "max_tokens": 40})
    want = fresh_ids(ckpt, {"messages": t2, "tools": TOOLS, "max_tokens": 40})
    say("p2.tool_round_trip", s2["how"] == "resumed by tokens" and o2 == want,
        f"call {a['tool_calls'][0]['function']}, how {s2['how']!r}, ids equal {o2 == want}")
    # a cut answer (max_tokens): its session ends with the end token, as the template closes the answer
    script(eng, "abcdefghijklmnop")
    c1 = [SYS, {"role": "user", "content": "the alphabet"}]
    o, _ = no_id({"messages": c1, "max_tokens": 5})
    script(eng, None)
    c2 = c1 + [answer(eng, o), {"role": "user", "content": "go on"}]
    o2, s2 = no_id({"messages": c2, "max_tokens": 30})
    want = fresh_ids(ckpt, {"messages": c2, "max_tokens": 30})
    say("p2.cut_answer", s2["how"] == "resumed by tokens" and o2 == want, f"answer {answer(eng, o)['content']!r}, how {s2['how']!r}, ids equal {o2 == want}")
    # two conversations interleaved: each goes on from its own saved state
    script(eng, "A one.")
    a1 = [SYS, {"role": "user", "content": "conversation A"}]
    oa, sa = no_id({"messages": a1, "max_tokens": 20})
    script(eng, "B one.")
    b1 = [SYS, {"role": "user", "content": "conversation B"}]
    ob, sb = no_id({"messages": b1, "max_tokens": 20})
    script(eng, None)
    a2 = a1 + [answer(eng, oa), {"role": "user", "content": "A again"}]
    b2 = b1 + [answer(eng, ob), {"role": "user", "content": "B again"}]
    ra, rb = no_id({"messages": a2, "max_tokens": 25}), no_id({"messages": b2, "max_tokens": 25})
    wa, wb = fresh_ids(ckpt, {"messages": a2, "max_tokens": 25}), fresh_ids(ckpt, {"messages": b2, "max_tokens": 25})
    say("p2.interleaved", ra[1]["how"] == rb[1]["how"] == "resumed by tokens" and ra[1]["conversation_id"] == sa["conversation_id"]
        and rb[1]["conversation_id"] == sb["conversation_id"] and ra[0] == wa and rb[0] == wb,
        f"A {ra[1]['how']!r} equal {ra[0] == wa}, B {rb[1]['how']!r} equal {rb[0] == wb}, loads {eng.counters['loads']}")
    # a history that does not match (the answer sent back changed): from the checkpoint; without checkpoints, from the prefix
    alt = a1 + [{"role": "assistant", "content": "A one, changed."}, {"role": "user", "content": "A again"}]
    alt2 = a2 + [{"role": "assistant", "content": "A two, changed."}, {"role": "user", "content": "A third time"}]
    r = no_id({"messages": alt2, "max_tokens": 25})
    want2 = fresh_ids(ckpt, {"messages": alt2, "max_tokens": 25})
    say("p2.mismatch_at_checkpoint", r[1]["how"] == "resumed at checkpoint" and r[0] == want2, f"how {r[1]['how']!r}, ids equal {r[0] == want2}")
    want = fresh_ids(ckpt, {"messages": alt, "max_tokens": 25})
    e = make_engine(ckpt)
    e.prompt_ckpt = False
    script(e, "A one.")
    e.chat({"messages": a1, "max_tokens": 20}, "z1", None, given=False)
    script(e, None)
    r = e.chat({"messages": alt, "max_tokens": 25}, "z2", None, given=False)
    say("p2.mismatch_starts_over", r[1]["how"] == "fresh, prefix hit" and r[0] == want, f"no checkpoints: how {r[1]['how']!r}, ids equal {r[0] == want}")
    # a named conversation keeps its own rule (conversation_id: the session of that id only)
    o, s = eng.chat({"messages": a2, "max_tokens": 5}, "named-1", None, given=True)
    say("p2.named_not_by_tokens", s["how"].startswith("fresh") and s["conversation_id"] == "named-1", f"how {s['how']!r}")
    # counter-examples: feeding one token too few; matching a session without comparing its tokens
    import serve
    keep = serve.Engine.resume_feed
    serve.Engine.resume_feed = lambda self, sess, ids: ids[len(sess.hist) + 1:]
    try:
        e = make_engine(ckpt)
        script(e, "Sunny, 20 C.")
        o1, _ = e.chat({"messages": m1, "max_tokens": 64}, "x1", None, given=False)
        script(e, None)
        m2b = m1 + [answer(e, o1), {"role": "user", "content": "and tomorrow, in three words?"}]
        o2b, s2b = e.chat({"messages": m2b, "max_tokens": 40}, "x2", None, given=False)
        caught("p2.feed_off_by_one", o2b != fresh_ids(ckpt, {"messages": m2b, "max_tokens": 40}), f"how {s2b['how']!r}")
    finally:
        serve.Engine.resume_feed = keep
    keep = serve.Sessions.by_tokens
    serve.Sessions.by_tokens = lambda self, ids: (max((s for s in self.items.values() if s.pending and len(s.hist) <= len(ids)),
                                                     key=lambda s: len(s.hist), default=None), False)
    try:
        e = make_engine(ckpt)
        script(e, "A one.")
        o, _ = e.chat({"messages": a1, "max_tokens": 20}, "y1", None, given=False)
        script(e, None)
        r = e.chat({"messages": alt, "max_tokens": 25}, "y2", None, given=False)
        caught("p2.match_without_compare", r[0] != fresh_ids(ckpt, {"messages": alt, "max_tokens": 25}), f"how {r[1]['how']!r}")
    finally:
        serve.Sessions.by_tokens = keep


# ---- P2 checkpoints: the answer comes back other than the model's tokens
def check_ckpt(ckpt):
    import serve
    cases = [  # name, thinking mode, script of the first answer, max_tokens, how the client sends the answer back
        ("reasoning_dropped", "thinking", "hmm, let me think\n</think>\n\nAnswer one.", 64, "content only"),
        ("tool_call_rewritten", "chat", "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nIrvine\n</parameter>\n"
                                        "</function>\n</tool_call>", 200, "parsed call"),
        ("cut_answer_stripped", "chat", "abc def ghi", 4, "content stripped"),
    ]

    def first_turn(e, think, text, cap):
        script(e, text)
        m1 = [SYS, {"role": "user", "content": "question one"}]
        o, st = e.chat({"messages": m1, "max_tokens": cap, "thinking_mode": think, "tools": TOOLS}, "c1", None, given=False)
        msg = e.parse(o, think)
        a = {"role": "assistant", "content": msg.get("content") or None}
        if msg.get("tool_calls"):
            a["tool_calls"] = msg["tool_calls"]
        nxt = [{"role": "tool", "tool_call_id": a["tool_calls"][0]["id"], "content": "20 C"}] if msg.get("tool_calls") else []
        script(e, None)
        return m1 + [a] + nxt + [{"role": "user", "content": "question two"}], st

    for name, think, text, cap, how_back in cases:
        e = make_engine(ckpt)
        e.fake.leaf_every = 2
        m2, st1 = first_turn(e, think, text, cap)
        req = {"messages": m2, "max_tokens": 30, "thinking_mode": think, "tools": TOOLS}
        o2, st2 = e.chat(req, "c2", None, given=False)
        want = fresh_ids(ckpt, req)
        n_prompt = len(FakeTok().encode(e.enc(e.with_tools(m2, TOOLS)[0], think)))
        say(f"ckpt.{name}", st2["how"] == "resumed at checkpoint" and o2 == want,
            f"{how_back}: how {st2['how']!r}, fed {st2['prefill_tokens']} of {n_prompt}, cached {st2['cached_tokens']}, "
            f"ids equal to the whole prefill {o2 == want}; checkpoint {st1['checkpoint_s']} s")
    # the checkpoints count in the session budget: a budget for about one conversation keeps the newest only
    e = make_engine(ckpt, budget_gib=1500 / 2**30)
    for i in range(3):
        script(e, f"answer {i}")
        e.chat({"messages": [SYS, {"role": "user", "content": f"conversation {i}"}], "max_tokens": 20}, f"b{i}", None, given=False)
    say("ckpt.budget", e.stored_bytes() <= e.budget and e.counters["dropped"] >= 1,
        f"{len(e.sessions)} sessions, {e.stored_bytes()} of {e.budget} bytes, dropped {e.counters['dropped']}")
    # counter-examples: no checkpoint; a checkpoint resumed without loading its state
    e = make_engine(ckpt)
    e.prompt_ckpt = False
    m2, _ = first_turn(e, *cases[0][1:4])
    o2, st2 = e.chat({"messages": m2, "max_tokens": 30, "thinking_mode": "thinking", "tools": TOOLS}, "c2", None, given=False)
    caught("ckpt.none", st2["how"] != "resumed at checkpoint", f"how {st2['how']!r}")
    keep = serve.Engine.switch_to

    def no_load(self, sess, at_checkpoint=False):
        if not at_checkpoint:
            return keep(self, sess)
        self.cur, sess.state, sess.hist, sess.pending = sess, None, array_i(sess.ckpt_ids), []
    serve.Engine.switch_to = no_load
    try:
        e = make_engine(ckpt)
        m2, _ = first_turn(e, *cases[0][1:4])
        req = {"messages": m2, "max_tokens": 30, "thinking_mode": "thinking", "tools": TOOLS}
        o2, st2 = e.chat(req, "c2", None, given=False)
        caught("ckpt.state_not_loaded", o2 != fresh_ids(ckpt, req), f"how {st2['how']!r}")
    finally:
        serve.Engine.switch_to = keep


def array_i(x):
    from array import array
    return array("i", x)


# ---- sampling
def trunc_probs(z, T, k=None, p=1.0):
    """{token: probability} of softmax(z / T) after top_k then top_p (written apart from serve's Sampler)."""
    x = z.astype(np.float64) / T
    order = np.argsort(-x, kind="stable")
    if k:
        order = order[:k]
    pr = np.exp(x[order] - x[order[0]])
    pr /= pr.sum()
    n = len(order) if p >= 1 else min(int(np.searchsorted(np.cumsum(pr), p, "left")) + 1, len(order))
    pr = pr[:n] / pr[:n].sum()
    return {int(t): float(q) for t, q in zip(order[:n], pr)}


def chi2_fit(counts, probs, n):
    """(statistic, degrees of freedom, critical value at p = 0.001): cells expected >= 5, the rest pooled."""
    cells, rest_e, rest_o = [], 0.0, 0
    for key, q in probs.items():
        if q * n >= 5:
            cells.append((counts.get(key, 0), q * n))
        else:
            rest_e, rest_o = rest_e + q * n, rest_o + counts.get(key, 0)
    rest_o += sum(c for key, c in counts.items() if key not in probs)  # outcomes the target gives no mass: all in the pool
    if rest_e > 0 or rest_o:
        cells.append((rest_o, max(rest_e, 1e-9)))
    stat = sum((o - e) ** 2 / e for o, e in cells)
    df = len(cells) - 1
    crit = df * (1 - 2 / (9 * df) + 3.09 * (2 / (9 * df)) ** 0.5) ** 3  # Wilson-Hilferty
    return stat, df, crit


def check_sampling(ckpt):
    import serve
    m = [{"role": "user", "content": "sample something"}]
    e = make_engine(ckpt)
    e.fake.leaf_every = 2
    g0, _ = chat(e, {"messages": m, "max_tokens": 40})
    g1, _ = chat(e, {"messages": m, "max_tokens": 40, "temperature": 0})
    say("sample.greedy_path", g0 == g1 and e.fake.full == 0, f"no temperature and temperature 0 equal {g0 == g1}; forwards with full logits {e.fake.full}")
    lo, st = chat(e, {"messages": m, "max_tokens": 40, "temperature": 1e-4, "seed": 3})
    say("sample.t_to_0", lo == g0 and e.fake.full > 0, f"temperature 1e-4 equal to greedy {lo == g0} ({len(lo)} ids, full-logit forwards {e.fake.full})")
    req = {"messages": m, "max_tokens": 60, "temperature": 1.0, "top_p": 0.9, "seed": 7}
    a1, sa = chat(e, req)
    a2, _ = chat(e, req)
    b, _ = chat(e, {**req, "seed": 8})
    say("sample.seed", a1 == a2 and a1 != b and sa["seed"] == 7, f"seed 7 twice equal {a1 == a2}, seed 8 differs {a1 != b}")
    n0 = make_engine(ckpt)
    n0.fake.max_drafts, n0.fake.leaf_every = 0, 0
    c, _ = chat(n0, req)
    say("sample.drafts_do_not_change_it", a1 == c, f"drafts and leaves (kept {e.fake.kept}) vs one token a forward: equal {a1 == c}")
    _, s_none = chat(e, {**req, "seed": None})
    say("sample.seed_reported", isinstance(s_none.get("seed"), int), f"no seed given: seed {s_none.get('seed')}")
    bad = [run(lambda: Sampler_of({"temperature": -1})), run(lambda: Sampler_of({"temperature": 1, "top_p": 0})),
           run(lambda: Sampler_of({"temperature": 1, "top_k": -2})), run(lambda: Sampler_of({"temperature": "hot"}))]
    say("sample.bad_values", all(isinstance(x, str) and x.startswith("ValueError") for x in bad), "; ".join(str(x)[:60] for x in bad))

    def fit(T, k, p, L, n):
        """Chi-square of the first L sampled tokens against the model's distribution, token by token (the target's joint)."""
        ee = make_engine(ckpt, budget_gib=2 ** -16)  # (room for some of the n conversations: each request looks through all that are kept)
        ee.fake.leaf_every = 2
        P = FakeTok().encode(ee.enc(m, "chat"))
        joint = {(): 1.0}
        for _ in range(L):
            joint = {seq + (y,): q * qy for seq, q in joint.items() for y, qy in trunc_probs(ee.model.logits(P + list(seq)), T, k, p).items()}
        counts = {}
        for i in range(n):
            o, _ = chat(ee, {"messages": m, "max_tokens": L, "temperature": T, "top_k": k, "top_p": p, "seed": 1000 + i})
            counts[tuple(o[:L])] = counts.get(tuple(o[:L]), 0) + 1
        stat, df, crit = chi2_fit(counts, joint, n)
        return stat < crit, (f"{n} samples of the first {L} tokens, chi2 {stat:.1f} on {df} df (critical {crit:.1f} at p 0.001); "
                             f"rounds keeping the leaf / one / more: {ee.fake.kept}")
    ok, d = fit(0.8, 4, 0.9, 3, 3000)
    say("sample.fit_top_k_top_p", ok, d)
    ok, d = fit(1.3, None, 1.0, 2, 3000)
    say("sample.fit_plain", ok, d)
    # counter-examples: noise keyed by the row of the forward instead of the position; the temperature applied wrong
    keep = serve.Choice.round
    def by_row(self, buf, toks, n_d, leaf, depth, p, nx):
        self.buf, self.g = buf, ([self.pick(buf[q], q + 1, nx[q]) for q in range(n_d + 1)]
                                 + ([self.pick(buf[n_d + 1], depth + 1, nx[n_d + 1])] if leaf else []))
        return self.g
    serve.Choice.round = by_row
    try:
        x = chat(make_engine(ckpt), req)[0]
        caught("sample.noise_by_row", x != c, "drafts change the output")
    finally:
        serve.Choice.round = keep
    keep = serve.Sampler.pick
    serve.Sampler.pick = lambda self, z, t: keep(serve.Sampler(self.T * 1.5, self.k or None, self.p, self.seed, self.choice), z, t)
    try:
        ok, d = fit(0.8, 4, 0.9, 3, 3000)
        caught("sample.wrong_temperature", not ok, d)
    finally:
        serve.Sampler.pick = keep


def check_sample_gpu(ckpt):
    """Engine.step_gpu (stbl_sample_gpu's candidates, Sampler.pick_from) against the host path (the full logits, Sampler.pick)."""
    import serve
    m = [{"role": "user", "content": "sample something"}]
    cfgs = [{"temperature": 0.7, "top_k": 20, "top_p": 0.95, "seed": 7}, {"temperature": 1.0, "seed": 3}, {"temperature": 0.3, "top_k": 5, "seed": 11},
            {"temperature": 1.3, "top_k": 1, "seed": 5}, {"temperature": 1.5, "top_k": 40, "top_p": 0.6, "seed": 2}]
    prompts = ["sample something", "a second prompt, longer, to vary the rounds"]

    def both(req, setup=None):
        out = []
        for sg in (True, False):
            e = make_engine(ckpt, sgpu=sg)
            e.fake.leaf_every = 2
            if setup:
                setup(e)
            o, st = chat(e, req)
            out.append((o, st, e.fake.full, e.fake.sg_calls))
        return out
    res = [both({"messages": [{"role": "user", "content": pr}], "max_tokens": 80, **c}) for c in cfgs for pr in prompts]
    same = all(g[0] == h[0] for g, h in res)
    say("sample_gpu.same_as_host", same and all(g[2] == 1 and g[3] > 0 and h[3] == 0 and h[2] > 1 for g, h in res),
        f"{len(res)} runs (5 settings x 2 prompts, drafts and leaves): ids equal {same}; GPU path: full-logit forwards "
        f"{[g[2] for g, _ in res]} (the prefill's), stbl_sample_gpu calls {sum(g[3] for g, _ in res)}; host path full-logit forwards "
        f"{sum(h[2] for _, h in res)}; usage.sample_gpu {res[0][0][1].get('sample_gpu')}")
    e = make_engine(ckpt, sgpu=True)
    e.fake.leaf_every = 2
    req = {"messages": m, "max_tokens": 60, "temperature": 1.0, "top_p": 1.0, "top_k": 30, "seed": 7}
    a1, _ = chat(e, req)
    a2, _ = chat(e, req)
    b, _ = chat(e, {**req, "seed": 8})
    n0 = make_engine(ckpt, sgpu=True)
    n0.fake.max_drafts, n0.fake.leaf_every = 0, 0
    c, _ = chat(n0, req)
    say("sample_gpu.seed_and_drafts", a1 == a2 and a1 != b and a1 == c, f"seed 7 twice equal {a1 == a2}, seed 8 differs {a1 != b}, "
        f"drafts and leaves vs one token a forward equal {a1 == c}")
    g0, _ = chat(e, {"messages": m, "max_tokens": 40})
    lo, _ = chat(e, {"messages": m, "max_tokens": 40, "temperature": 1e-4, "seed": 3})
    say("sample_gpu.t_to_0", lo == g0, f"temperature 1e-4 on the GPU path equal to greedy {lo == g0} ({len(lo)} ids)")
    calls = []
    for extra in ({"logprobs": True}, {"response_format": {"type": "json_object"}}, {"draft_accept_ratio": 0.5}, {"top_p": 0.9},
                  {"top_k": 200}):
        ee = make_engine(ckpt, sgpu=True)
        chat(ee, {"messages": m, "max_tokens": 30, "temperature": 0.8, "seed": 1, **extra})
        calls.append(ee.fake.sg_calls)
    say("sample_gpu.host_cases", calls == [0, 0, 0, 0, 0], f"logprobs, json_object, draft_accept_ratio, top_p alone, top_k 200: stbl_sample_gpu calls {calls}")

    def fit(T, k, p, L, n):
        ee = make_engine(ckpt, sgpu=True, budget_gib=2 ** -16)  # (as check_sampling's)
        ee.fake.leaf_every = 2
        P = FakeTok().encode(ee.enc(m, "chat"))
        joint = {(): 1.0}
        for _ in range(L):
            joint = {seq + (y,): q * qy for seq, q in joint.items() for y, qy in trunc_probs(ee.model.logits(P + list(seq)), T, k, p).items()}
        counts = {}
        for i in range(n):
            o, _ = chat(ee, {"messages": m, "max_tokens": L, "temperature": T, "top_k": k, "top_p": p, "seed": 1000 + i})
            counts[tuple(o[:L])] = counts.get(tuple(o[:L]), 0) + 1
        stat, df, crit = chi2_fit(counts, joint, n)
        return stat < crit and ee.fake.sg_calls > 0, (f"{n} samples of the first {L} tokens, chi2 {stat:.1f} on {df} df (critical {crit:.1f} at "
                                                      f"p 0.001); stbl_sample_gpu calls {ee.fake.sg_calls}")
    ok, d = fit(0.8, 4, 0.9, 3, 3000)
    say("sample_gpu.fit_top_k_top_p", ok, d)
    ok, d = fit(1.3, None, 1.0, 2, 3000)
    say("sample_gpu.fit_plain", ok, d)
    # counter-examples: the noise of the next position; the winner left out of the candidates; pick_from without top_p
    r = [both({"messages": m, "max_tokens": 80, **cfgs[1]}, lambda e: setattr(e.fake, "sg_shift", 1))]
    caught("sample_gpu.wrong_position", r[0][0][0] != r[0][1][0], "the noise drawn at the next position")
    r = both({"messages": m, "max_tokens": 80, **cfgs[1]}, lambda e: setattr(e.fake, "sg_drop", True))
    caught("sample_gpu.winner_left_out", r[0][0] != r[1][0], "the winner not among the candidates")
    keep = serve.Sampler.pick_from
    serve.Sampler.pick_from = lambda self, t, y, u: keep(serve.Sampler(self.T, self.k or None, 1.0, self.seed, self.choice), t, y, u)
    try:
        r = both({"messages": m, "max_tokens": 80, **cfgs[4]})
        caught("sample_gpu.no_top_p", r[0][0] != r[1][0], "pick_from ignoring top_p")
    finally:
        serve.Sampler.pick_from = keep


def check_noleaf(ckpt):
    """A library without the leaf (no stbl_draft_leaf / stbl_rollback_path): serve verifies [token, drafts] and keeps a round with
    stbl_rollback; greedy and sampled outputs (host and GPU paths) are those of a library with the leaf and of one token a forward."""
    m = [{"role": "user", "content": "sample something"}]
    reqs = [{"messages": m, "max_tokens": 80}, {"messages": m, "max_tokens": 80, "temperature": 0.7, "top_k": 20, "top_p": 0.95, "seed": 7},
            {"messages": m, "max_tokens": 80, "temperature": 1.0, "seed": 3}, {"messages": m, "max_tokens": 80, "temperature": 0.8, "top_p": 0.9, "seed": 5}]

    def out(req, leaf, sgpu, drafts=True, setup=None):
        e = make_engine(ckpt, sgpu=sgpu, leaf=leaf)
        e.fake.leaf_every = 2 if leaf else 0
        if not drafts:
            e.fake.max_drafts = 0
        if setup:
            setup(e)
        o, _ = chat(e, req)
        return o, e.fake
    res = []
    for req in reqs:
        for sg in (False, True):
            a, fa = out(req, True, sg)
            b, fb = out(req, False, sg)
            c, _ = out(req, False, sg, drafts=False)
            res.append((a == b == c, fa.kept[0], fb.kept[0], fb.rounds, sum(fb.kept)))
    say("noleaf.same_tokens", all(r[0] for r in res) and all(r[2] == 0 and r[3] > 0 and r[4] > 0 for r in res) and any(r[1] for r in res),
        f"{len(res)} runs (greedy, 3 samplings; host and GPU paths): with leaf = without = one token a forward {[r[0] for r in res]}; "
        f"leaves kept with / without {[r[1] for r in res]} / {[r[2] for r in res]}; rounds without {[r[3] for r in res]}")
    # counter-example: a fallback that keeps only the first position of each round
    bad = lambda e: setattr(e.lib, "stbl_rollback_path", lambda mm, keep, leaf, k, miss: e.lib.stbl_rollback(mm, 1))  # noqa: E731
    x = run(lambda: out(reqs[0], False, False, setup=bad)[0])
    caught("noleaf.rollback_first_only", x != out(reqs[0], True, False)[0], "a round kept at one position whatever was accepted")


def check_nodraft(ckpt):
    """No draft head (STBL_DSPARK=0): serve decodes one token a forward, no draft call; greedy and sampled outputs (host and GPU
    paths) are those with the draft head."""
    m = [{"role": "user", "content": "sample something"}]
    reqs = [{"messages": m, "max_tokens": 80}, {"messages": m, "max_tokens": 80, "temperature": 0.7, "top_k": 20, "top_p": 0.95, "seed": 7}]
    res = []
    for req in reqs:
        for sg in (False, True):
            a = run(lambda: chat(make_engine(ckpt, sgpu=sg), req)[0])
            e = make_engine(ckpt, sgpu=sg, draft=False)
            b = run(lambda: chat(e, req)[0])
            res.append((isinstance(b, list) and a == b, e.fake.kept[1], e.fake.kept[2], str(b)[:80]))
    say("nodraft.one_token_a_forward", all(r[0] and r[1] > 0 and r[2] == 0 for r in res),
        f"{len(res)} runs (greedy, sampled; host and GPU paths): same as with the draft head {[r[0] for r in res]}; forwards keeping "
        f"1 / more tokens {[(r[1], r[2]) for r in res]}; {res[0][3] if not res[0][0] else ''}")
    # counter-example: the rounds as before (a draft call each round, which the engine refuses without the draft head)
    e = make_engine(ckpt, draft=False)
    e.draft = True
    x = run(lambda: chat(e, reqs[0]))
    caught("nodraft.draft_called", isinstance(x, str) and "no draft head" in x, x[:80] if isinstance(x, str) else "no error")


DRAFT_HEADS = {  # model_type -> (the draft head's part of the official config, tensor names its draft.py asks for)
    "deepseek_v41": ({"text_config": {"num_hidden_layers": 40, "num_nextn_predict_layers": 3, "dspark_block_size": 5, "dspark_noise_token_id": 128799,
                      "dspark_target_layer_ids": [37, 38, 39], "dspark_markov_rank": 256, "dspark_n_routed_experts": 128,
                      "dspark_num_experts_per_tok": 3}}, [f"mtp.{s}.attn_norm.weight" for s in range(3)]),
    "glm5_next": ({"text_config": {"num_hidden_layers": 45, "num_nextn_predict_layers": 1}}, ["model.language_model.layers.45.enorm.weight"]),
    "hy_v4_flash": ({"text_config": {"num_hidden_layers": 42, "layer_types": ["deepseek_sparse_attention"] * 2 + (["sliding_attention"] * 3 + ["indexed"]) * 10,
                                     "compressed_indexer_group_topk": 512, "compressed_indexer_compress_ratio": 4},
                     "speculative_config": {"num_speculative_tokens": 5}, "dfly_mtp_fusion": "slot0", "dfly_target_index_topk": 2048,
                     "dfly_enable_hidden_correction": True, "dfly_num_hidden_layers": 5, "dfly_mask_token_id": 120009,
                     "dfly_target_index_layer": [25, 29, 33, 37, 41], "dfly_target_kv_layers": [25, 29, 33, 37, 41]},
                    [f"model.dfly_layers.{t}.weight" for t in [f"{i}.{x}" for i in range(5) for x in (
                        "self_attn.q_b_proj", "self_attn.linear_gate", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")] + [
                        "mtp_fusion.eh_proj", "hidden_correction.gate_proj", "hidden_correction.up_proj", "hidden_correction.down_proj"]]),
    "inkling2": ({"text_config": {"num_hidden_layers": 48, "hidden_size": 4608}, "mtp_config": {
        "hidden_size": 4608, "num_attention_heads": 48, "num_key_value_heads": 8, "head_dim": 128, "q_bias": False, "o_bias": False,
        "sliding_window_size": 1024, "block_size": 8, "markov_rank": 256, "markov_head_type": "rnn_hidden",
        "target_layer_ids": [5, 11, 17, 23, 29, 35, 41, 48]}}, []),
    "mistral_large5": ({"hybrid_layer_pattern": [], "gdp": {}, "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-06},
                        "mtp": {"n_layers": 1, "norm_strategy": "megatron", "is_moe": True, "nope": "nope", "shortcut_moe": True,
                                "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-06}}},
                       ["mtp_layers.0.attention_norm.weight", "mtp_norm.weight"]),
    "qwen4_exp": ({"text_config": {"mtp_num_hidden_layers": 1}}, ["mtp.pre_fc_norm_embedding.weight"]),
    "qwen4_moe": ({"text_config": {"mtp_num_hidden_layers": 1}}, ["mtp.pre_fc_norm_embedding.weight"])}


def check_draft_head(ckpt):
    """run.use_draft (run.py, serve, chat, bench_suite.py: before stbl_open): the draft head is asked for on every model that has the
    one its draft.py describes; without it, with another one, or on a model without draft.py, STBL_DSPARK is 0 with a line; a
    checkpoint whose config or tensor list cannot be read, and STBL_DSPARK=0, are left as they are."""
    import copy
    import io

    from unittest import mock

    import model_registry as M
    import run as R
    had = os.environ.get("STBL_DSPARK")

    def ask(d, given=None):  # -> (use_draft, STBL_DSPARK after it, its line)
        os.environ.pop("STBL_DSPARK", None) if given is None else os.environ.update(STBL_DSPARK=given)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            r = R.use_draft(d)
        return r, os.environ.get("STBL_DSPARK"), err.getvalue()

    def write(d, t, cfg, names, mtp=True):
        os.makedirs(d, exist_ok=True)
        native = t == "mistral_large5"
        with open(os.path.join(d, "params.json" if native else "config.json"), "w") as f:
            json.dump(cfg if native else {"model_type": t, **cfg}, f)
        with open(os.path.join(d, ("consolidated" if native else "model") + ".safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {n: "a.safetensors" for n in ["model.embed_tokens.weight", *names]}}, f)
        if t == "inkling2" and mtp:
            open(os.path.join(d, "mtp.safetensors"), "w").close()
        return d

    def holders(o, path=()):  # every key of the draft head's part of the config, as a path
        for k, v in o.items():
            yield path + (k,)
            if isinstance(v, dict):
                yield from holders(v, path + (k,))

    off = lambda r: r[:2] == (False, "0") and r[2].startswith("stbl: no draft head: ") and r[2].count("\n") == 1
    try:
        with tempfile.TemporaryDirectory(prefix="stbl-test-draft-head-") as tmp:
            bad = [] if set(DRAFT_HEADS) == set(M.MODELS) else [f"models without a case here: {sorted(set(M.MODELS) ^ set(DRAFT_HEADS))}"]
            n = 0
            for t, (cfg, names) in DRAFT_HEADS.items():
                r = ask(write(os.path.join(tmp, t), t, cfg, names))
                if r != (True, "1", ""):
                    bad.append(f"{t}: {r}")
                cases = [("no tensors", cfg, [], False)] + [(f"no {x}", cfg, [y for y in names if y != x], True) for x in names]
                for path in holders(cfg):
                    if path[-1] in ("text_config", "hybrid_layer_pattern", "gdp"):
                        continue
                    c = copy.deepcopy(cfg)
                    o = c
                    for k in path[:-1]:
                        o = o[k]
                    del o[path[-1]]
                    cases.append((f"no {'.'.join(path)}", c, names, True))
                for i, (what, c, ns, mtp) in enumerate(cases):
                    r, n = ask(write(os.path.join(tmp, f"{t}-{i}"), t, c, ns, mtp)), n + 1
                    if not off(r):
                        bad.append(f"{t}, {what}: {r}")
            flat = {}  # a text-only checkpoint's config: the same keys without "text_config"
            for t in ("deepseek_v41", "qwen4_exp", "qwen4_moe", "hy_v4_flash"):
                cfg, names = DRAFT_HEADS[t]
                top = {**{k: v for k, v in cfg.items() if k != "text_config"}, **cfg["text_config"]}
                flat[t] = ask(write(os.path.join(tmp, f"{t}-flat"), t, top, names)), ask(write(os.path.join(tmp, f"{t}-flat-none"), t, top, []))
            say("draft_head.text_only_config", all(a == (True, "1", "") and off(b) for a, b in flat.values()), f"{flat}")
            say("draft_head.known_or_off", not bad, f"{len(DRAFT_HEADS)} models draft; {n} without a part of the draft head decode without it {bad[:3]}")
            cfg, names = DRAFT_HEADS["hy_v4_flash"]
            other = [write(os.path.join(tmp, f"other-{i}"), "hy_v4_flash", {**cfg, **c}, names) for i, c in enumerate((
                {"dfly_mtp_fusion": "slot1"}, {"speculative_config": {"num_speculative_tokens": 7}}, {"dfly_target_kv_layers": [24, 29, 33, 37, 41]},
                {"dfly_target_index_layer": [24, 29, 33, 37, 41], "dfly_target_kv_layers": [24, 29, 33, 37, 41]}, {"dfly_enable_hidden_correction": False}))]
            say("draft_head.another_kind", all(off(ask(d)) for d in other), f"{[ask(d)[2][:90] for d in other]}")
            plain = write(os.path.join(tmp, "plain"), "qwen4_exp", *DRAFT_HEADS["qwen4_exp"])
            M.MODELS["no_draft_here"] = {"architecture": "X"}
            try:
                new = ask(write(os.path.join(tmp, "new"), "no_draft_here", {}, []))
            finally:
                del M.MODELS["no_draft_here"]
            none = os.path.join(tmp, "none")
            os.makedirs(none)
            broken = write(os.path.join(tmp, "broken"), "qwen4_exp", {"text_config": {}}, [])
            with open(os.path.join(broken, "model.safetensors.index.json"), "w") as f:
                f.write("{")
            left = [ask(none), ask(broken), ask(ckpt), ask(plain, "2")]
            say("draft_head.left_alone", off(new) and [r[0] for r in left] == [True] * 4 and [r[1] for r in left] == ["1"] * 3 + ["2"]
                and ask(plain, "0") == ask(other[0], "0") == (False, "0", ""), f"a model without draft.py: {new}; unreadable, no tensor list: {left}")
            seen = []
            keep = FakeLib.stbl_open
            FakeLib.stbl_open = lambda self, *a: seen.append(os.environ.get("STBL_DSPARK")) or keep(self, *a)
            try:
                import serve
                real, serve.run.use_draft = serve.run.use_draft, lambda c: real(other[0])
                try:
                    os.environ.pop("STBL_DSPARK", None)
                    e = make_engine(ckpt)
                finally:
                    serve.run.use_draft = real
            finally:
                FakeLib.stbl_open = keep
            with mock.patch.object(M, "no_draft", lambda c: "none here"):  # run.py --spec: the plain loop, no draft call
                os.environ.pop("STBL_DSPARK", None)
                a = run_py(ckpt, "abcdefghijklmnopqrstuvwxyz", 20, 60, "--spec")
            os.environ.pop("STBL_DSPARK", None)
            b = run_py(ckpt, "abcdefghijklmnopqrstuvwxyz", 20, 60)
            say("draft_head.run_py", not isinstance(a, str) and a[:3] == b[:3] and not a[3].kept_rows, f"{a if isinstance(a, str) else a[0][:4]}")
            say("draft_head.off_before_open", seen == ["0"] and e.draft is False, f"STBL_DSPARK at stbl_open {seen}, the server drafts: {e.draft}")
    finally:
        os.environ.pop("STBL_DSPARK", None) if had is None else os.environ.update(STBL_DSPARK=had)


def bench_run(ckpt, why):
    """bench_suite.run on the stand-in library, no_draft giving why: (its text, its json, the draft calls made, STBL_DSPARK at the end)."""
    import io
    from unittest import mock

    import bench_suite as B
    import run as R
    calls = []

    class Lib(FakeLib):
        """FakeLib for bench_suite: it passes pointers as ctypes objects and arrays of 7 drafts, reads a few counters more, and does not
        roll back a forward of one position."""
        def _write(self, addr, rows):
            super()._write(addr.value if isinstance(addr, ctypes.c_void_p) else addr, rows)

        def stbl_head_screen_mode(self, m):
            return 0

        def stbl_draft_auto(self, m, token, d, conf, *x):
            calls.append(1)
            if os.environ.get("STBL_DSPARK") == "0":
                return self._fail("no draft head loaded (STBL_DSPARK)")
            D, K = [0] * 8, [0.0] * 8
            r = super().stbl_draft_auto(m, token, D, K, *x)
            d[:], conf[:] = D[:len(d)], K[:len(conf)]
            return r

        def stbl_step_n(self, m, arr, n, logits, nx):
            if self.batch and self.batch[1] == 1:
                self.seq, self.batch = self.seq + self.batch[2], None
            return super().stbl_step_n(m, arr, n, logits, nx)

        def __getattr__(self, name):  # its counters and statistics: nothing counted
            if not name.startswith("stbl_") or name == "stbl_bw_state":
                raise AttributeError(name)
            return lambda *a: 0
    lib, real, work = Lib(Model()), ctypes.CDLL, tempfile.mkdtemp(prefix="stbl-test-bench-")
    os.makedirs(os.path.join(work, "inputs"))
    os.makedirs(os.path.join(work, "out"))
    with open(os.path.join(work, "inputs", "a.json"), "w") as f:
        json.dump({"turns": [{"ids": FakeTok().encode("sample something")}], "tokens": 60, "cat": "x"}, f)
    so = os.path.join(work, "fake.so")
    tok = type("Tok", (FakeTok,), {"__init__": lambda self, ck: None, "ckpt": None})
    P = mock.patch.object
    with P(ctypes, "CDLL", lambda n, *a, **k: LibProxy(lib) if n == so else real(n, *a, **k)), P(B, "CKPT", ckpt), P(B, "machine_state", dict), \
            P(R, "Tok", tok), P(R, "noswap", lambda: None), P(R.model_registry, "no_draft", lambda c: why), P(sys, "path", list(sys.path)), \
            mock.patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
        for k in ("STBL_DSPARK", "SUITE_NOSPEC"):
            os.environ.pop(k, None)
        B.run(os.path.join(work, "out"), "a", work, so)
        dsp = os.environ.get("STBL_DSPARK")
    with open(os.path.join(work, "out", "a.ids.json")) as f, open(os.path.join(work, "out", "a.json")) as g:
        return json.load(f)["text"], json.load(g), len(calls), dsp


def check_bench_draft(ckpt):
    """scripts/bench_suite.py drafts on a checkpoint whose draft head the engine takes, and decodes one token a forward, with no draft
    call and the same text, on one without."""
    scripts = os.path.join(os.path.dirname(HERE), "scripts")
    if not os.path.isfile(os.path.join(scripts, "bench_suite.py")):
        return print("SKIP bench_draft: no scripts/bench_suite.py beside stbl/", flush=True)
    sys.path.append(scripts)
    a, b = (run(lambda: bench_run(ckpt, why)) for why in (None, "none here"))
    if isinstance(a, str) or isinstance(b, str):
        return say("bench_draft.runs", False, f"{a if isinstance(a, str) else b}")
    drafted = [r[1]["turns"][0]["drafts_verified_per_pass"] for r in (a, b)]
    say("bench_draft.drafts", a[2] > 0 and a[3] == "1" and "nospec" not in a[1] and drafted[0] > 0, f"{a[2]} draft calls, {drafted[0]} drafts a pass")
    say("bench_draft.no_draft_head", b[2] == 0 and b[3] == "0" and b[1].get("nospec") is True and drafted[1] == 0 and a[0] == b[0] and len(a[0][0]) > 10,
        f"{b[2]} draft calls, STBL_DSPARK {b[3]}, the same text {a[0] == b[0]}")


def check_first_run(ckpt):
    """A start that measures the verify table: open, measure, close, open; everything after it on the model opened last, whose cache the
    manifest is read into and written from, and the snapshots as at any start. A start that measures none opens once."""
    import model_registry as M
    import serve
    v, keep = M.MODELS[M.model_type(ckpt)], {k: getattr(FakeLib, k) for k in ("stbl_open", "stbl_close", "stbl_cache_keys", "stbl_cache_warm", "stbl_cache_free_slots", "stbl_state_size")}
    had, log, cache = v.get("verify_table"), [], {}  # cache: the experts in each model opened

    def opened(self, path, ctx, x, err, n):
        if refuse and len(cache) == 1:
            err.value = b"no room"
            return None
        m = 101 + len(cache)
        cache[m] = []
        log.append(f"open {m}")
        os.unsetenv("STBL_VERIFY_SLOPE") if not kept else os.putenv("STBL_VERIFY_SLOPE", "0.02")
        return m

    def table(self, m, ids, n):
        log.append(f"measure {m}")
        cache[m] = [7, 7, 7]  # the text's experts
        os.putenv("STBL_VERIFY_SLOPE", "0.02")
        kept.append(1)
        return 1

    def warm(self, m, keys, n):
        cache[m] += [keys[i] for i in range(n)]
        return n

    def keys(self, m, out, n):
        for i in range(min(n, len(cache[m]))):
            out[i] = cache[m][i]
        return len(cache[m])
    new = {"stbl_open": opened, "stbl_close": lambda self, m: log.append(f"close {m}"), "stbl_cache_keys": keys, "stbl_cache_warm": warm,
           "stbl_cache_free_slots": lambda self, m: 50 - len(cache[m]), "stbl_state_size": lambda self, m: log.append(f"state {m}") or keep["stbl_state_size"](self, m), "stbl_verify_table": table}
    got = {}
    try:
        for k, f in new.items():
            setattr(FakeLib, k, f)
        for name, mark, kept, refuse in (("first", True, [], False), ("next", True, [1], False), ("other model", None, [], False), ("no second load", True, [], True)):
            v["verify_table"] = mark
            log.clear(), cache.clear()
            try:
                e = make_engine(ckpt)
            except SystemExit as x:
                got[name] = (list(log), str(x))
                continue
            os.makedirs(e.state_dir, exist_ok=True)
            with open(e.manifest_path(), "w") as f:
                json.dump({"keys": [1, 2, 3, 4]}, f)
            e.warm(threading.Event())
            out = chat(e, {"messages": [{"role": "user", "content": "say it"}], "max_tokens": 20})[0]
            e.save_state()
            e.save_manifest()
            with open(e.manifest_path()) as f:
                got[name] = (list(dict.fromkeys(log)), json.load(f)["keys"], e.counters["warmed"], out)
    finally:
        for k, f in keep.items():
            setattr(FakeLib, k, f)
        del FakeLib.stbl_verify_table
        os.unsetenv("STBL_VERIFY_SLOPE")
        v.pop("verify_table") if had is None else v.update(verify_table=had)
    one = got["next"]
    say("first_run.order", got["first"][0] == ["open 101", "measure 101", "close 101", "open 102", "state 102"] and one[0] == got["other model"][0] == ["open 101", "state 101"], {k: x[0] for k, x in got.items()})
    say("first_run.manifest_as_at_any_start", got["first"][1:3] == one[1:3] == ([1, 2, 3, 4], 4), [x[1:3] for x in got.values()])
    say("first_run.same_tokens", got["first"][3] == one[3] == got["other model"][3], len(one[3]))
    say("first_run.second_load_refused", got["no second load"] == (["open 101", "measure 101", "close 101"], "stbl: no room"), got["no second load"])


def check_verify_price(ckpt):
    """What a turn's draft rule is priced with: on a model whose model.json sets "verify_table" the turn's own fit with a slope not
    below the table's, measured once, when the engine starts; on another the fit alone, bit for bit, no table asked for. Same tokens."""
    import model_registry as M
    import run
    v = M.MODELS[M.model_type(ckpt)]
    had, keep_add, slope = v.get("verify_table"), run.VerifyCost.add, 0.02

    def table(self, m, ids, n):
        calls.append(n)
        os.putenv("STBL_VERIFY_SLOPE", repr(slope))  # as the engine does
        return 1

    def turns(mark):
        v["verify_table"] = mark
        seen, fits = [], []

        def add(self, n, t):  # the same seconds in both runs: one width slow, the others alike, which fits a slope of 0
            keep_add(self, n, 0.4 if n == 1 else 0.05)
            fits.append((self.fit(), run.VerifyCost.fit(type("Own", (), {"shape": False, "sums": self.sums, "prior": self.prior, "floor": 0.0}))))
        run.VerifyCost.add = add
        try:
            e = make_engine(ckpt)
            draft0 = e.lib.stbl_draft_auto

            def draft(mm, token, d, conf, a, s, ds):
                seen.append((a, s))
                return draft0(mm, token, d, conf, a, s, ds)
            e.lib.stbl_draft_auto = draft
            outs = [chat(e, {"messages": [{"role": "user", "content": c}], "max_tokens": 60})[0] for c in ("say it", "and again")]
            return outs, seen, fits
        finally:
            run.VerifyCost.add = keep_add
            os.unsetenv("STBL_VERIFY_SLOPE")
            v.pop("verify_table") if had is None else v.update(verify_table=had)
    FakeLib.stbl_verify_table, calls = table, []
    try:
        t_out, t_seen, t_fits = turns(True)
        t_calls = len(calls)
        f_out, f_seen, f_fits = turns(False)
    finally:
        del FakeLib.stbl_verify_table
    say("price.floor", t_calls == 1 and min(s for _, s in t_seen) == slope and all(f == g for f, g in t_fits if g[1] > slope),
        f"{len(t_seen)} rounds of 2 turns, the least slope {min(s for _, s in t_seen) * 1e3:.1f} ms; tables measured {t_calls}")
    caught("price.fit_alone", len(calls) == 1 and all(f == g for f, g in f_fits) and min(s for _, s in f_seen) < slope,
           f"without the mark: the least slope {min(s for _, s in f_seen) * 1e3:.1f} ms in {len(f_seen)} rounds; tables measured {len(calls) - t_calls}")
    say("price.same_tokens", t_out == f_out and min(map(len, t_out)) > 0, f"{[len(o) for o in t_out]} tokens")


def check_stop_drafts(ckpt):
    """No verify forward feeds a draft from an end token on (an eos id or a request's stop_token_ids; the scripted answers' drafts
    run into the end token and past it, and every third round a draft is turned into the end token, which the model rejects), nor
    a leaf then or one that is an end token; greedy and sampled outputs are those of verifying every draft and of one token a
    forward."""
    import serve
    m = [{"role": "user", "content": "say it"}]
    texts = ["ok", "alpha beta", "one two three four five", "x! y! z", "a b c d e f g h i j"]
    cases = [({"messages": m, "max_tokens": 60}, t) for t in texts] + [
        ({"messages": m, "max_tokens": 60, "stop_token_ids": [BASE + ord("!")]}, "x y! z"),
        ({"messages": m, "max_tokens": 9}, "a b c d e f g h i j"),
        ({"messages": m, "max_tokens": 60, "temperature": 0.7, "top_k": 20, "seed": 7}, None),
        ({"messages": m, "max_tokens": 60, "temperature": 1.0, "seed": 3}, None),
        ({"messages": m, "max_tokens": 60, "draft_accept_ratio": 0.3, "stop_token_ids": [BASE + ord("!")]}, None)]  # (lenient: its stop ids verified)

    def run_case(req, text, leaf_every, drafts=True):
        e = make_engine(ckpt)
        e.fake.leaf_every = leaf_every
        if not drafts:
            e.fake.max_drafts = 0
        script(e, text)
        ends = FakeTok.eos_ids | (set() if req.get("draft_accept_ratio") else set(req.get("stop_token_ids", [])))
        fed, n, dropped = [], [0], [0]  # dropped: forwards without the leaf the round hung
        draft0, step0 = e.lib.stbl_draft_auto, e.lib.stbl_step_n

        def draft(mm, token, d, conf, a, s, ds):  # every third round: draft 1 the end token, and a leaf's token the end token
            nd = draft0(mm, token, d, conf, a, s, ds)
            n[0] += 1
            if n[0] % 3 == 0 and nd >= 3:
                d[1] = EOS
            if n[0] % 3 == 1 and e.fake.leaf:
                e.fake.leaf = e.fake.leaf[:2] + (EOS,) + e.fake.leaf[3:]
            return nd

        def step(mm, arr, k, logits, nx):
            fed.append([arr[j] for j in range(k)])
            lf = e.fake.leaf
            dropped[0] += bool(lf and lf[0] == len(e.fake.seq) and lf[3] != k - 1)
            return step0(mm, arr, k, logits, nx)
        e.lib.stbl_draft_auto, e.lib.stbl_step_n = draft, step
        o, _ = chat(e, req)
        return o, sum(any(t in ends for t in f[1:]) for f in fed), len(fed), dropped[0]

    res = []
    for req, text in cases:
        for lf in (0, 2):
            a = run_case(req, text, lf)
            one = run_case(req, text, lf, drafts=False)
            keep = serve.before_stop
            serve.before_stop = lambda d, n_d, stop: n_d  # counter-example: every draft the rule gives verified
            try:
                b = run_case(req, text, lf)
            finally:
                serve.before_stop = keep
            res.append((a[0] == b[0] and (a[0] == one[0] or "draft_accept_ratio" in req), a[1], b[1], a[2], b[2], a[3]))
    say("stop_drafts.none_fed", all(r[1] == 0 for r in res) and sum(r[5] for r in res) > 0,
        f"{len(res)} runs (without / with leaves): forwards feeding an end token or past it {[r[1] for r in res]}; leaves not fed {[r[5] for r in res]}")
    say("stop_drafts.same_tokens", all(r[0] for r in res), f"= every draft verified = one token a forward (lenient: the first) {[r[0] for r in res]}; "
        f"forwards {[r[3] for r in res]} (every draft verified {[r[4] for r in res]})")
    caught("stop_drafts.all_verified", sum(r[2] for r in res) > 0, f"every draft verified: forwards feeding an end token or past it {[r[2] for r in res]}")


def Sampler_of(req):
    import serve
    return serve.Sampler.of(req)


class Http:
    """serve's real HTTP handler on eng, on a free local port."""

    def __init__(self, eng):
        import threading
        import serve
        serve.Handler.eng = eng
        self.ended = ended = {}

        class Handler(serve.Handler):
            def finish(self):
                try:
                    super().finish()
                finally:
                    if (n := getattr(self, "headers", None) and self.headers.get("X-Request")) in ended:
                        ended[n].set()
        self.httpd = serve.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True).start()  # (close() waits for one poll)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def ask(self, path, body=None, headers=None, method=None):
        """(code, the reply's text), once the server is through with the request. It lets go of the engine after the reply's last byte: a
        stream asked for before that has to wait, so it starts with a keep-alive line, and with a 200 even if it is then refused."""
        import threading
        import urllib.error
        import urllib.request
        n, done = os.urandom(8).hex(), threading.Event()
        self.ended[n] = done
        req = urllib.request.Request(self.url + path, body, {**(headers or {}), "X-Request": n}, method=method)
        try:
            r = urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            r = e
        with r:
            code, text = r.status, r.read().decode()
        done.wait(10)
        del self.ended[n]
        return code, text

    def post(self, path, body, raw=False, headers=None):
        c, t = self.ask(path, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})})
        return c, (t if raw and c < 300 else json.loads(t))

    def get(self, path, method="GET"):
        c, t = self.ask(path, method=method)
        return c, json.loads(t)

    def delete(self, path):
        return self.get(path, "DELETE")

    def stream(self, body):
        """(code, the data objects of the event stream, the raw text)."""
        c, raw = self.post("/v1/chat/completions", {**body, "stream": True}, raw=True)
        if c != 200:
            return c, raw, ""
        data = [ln[6:] for ln in raw.split("\n") if ln.startswith("data: ")]
        return c, [json.loads(x) for x in data if x != "[DONE]"] + (["[DONE]"] if data and data[-1] == "[DONE]" else []), raw

    def close(self):
        self.httpd.shutdown()


def raw_post(url, body, close_after=None):
    """POSTs body on a plain socket: (seconds until the reply was read, the raw reply) or, with close_after, closes the
    connection that many seconds after sending (a client that gives up) and returns (None, b"")."""
    host, port = url.split("//")[1].split(":")
    data = json.dumps(body).encode()
    s = socket.create_connection((host, int(port)), timeout=60)
    t0 = time.time()
    s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n"
              f"Connection: close\r\n\r\n".encode() + data)
    if close_after is not None:
        time.sleep(close_after)
        s.close()
        return None, b""
    raw = b""
    while True:
        b = s.recv(65536)
        if not b:
            break
        raw += b
    s.close()
    return time.time() - t0, raw


# ---- streams: heartbeat while waiting / prefilling; generation stops when the client leaves
def check_stream_io(ckpt):
    import serve
    eng = make_engine(ckpt)
    h = Http(eng)
    keep_hb = serve.Handler.heartbeat_s
    serve.Handler.heartbeat_s = 0.3
    try:
        m = [{"role": "user", "content": "slow prefill"}]
        eng.fake.prefill_delay = 2.0
        _, raw = raw_post(h.url, {"messages": m, "max_tokens": 5, "stream": True})
        eng.fake.prefill_delay = 0.0
        text = raw.decode(errors="replace")
        body = text.split("\r\n\r\n", 1)[-1]
        beats = body.count(": keep-alive")
        first_data = body.find("data: ")
        say("io.heartbeat_prefill", text.split(" ", 2)[1] == "200" and beats >= 3
            and 0 <= body.find(": keep-alive") < first_data and "[DONE]" in body,
            f"{beats} comment lines before the first chunk during a 2 s prefill (every 0.3 s)")
        # a stream queued behind another request gets them too
        eng.fake.step_delay = 0.02
        script(eng, "x" * 400)
        t = threading.Thread(target=lambda: h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "long"}], "max_tokens": 300}))
        r0 = eng.fake.rounds
        t.start()
        t0 = time.monotonic()
        while eng.fake.rounds == r0 and time.monotonic() - t0 < 10:  # the long one has the engine (decoding), however fast the machine
            time.sleep(0.01)
        _, raw = raw_post(h.url, {"messages": m, "max_tokens": 3, "stream": True})
        t.join()
        body = raw.decode(errors="replace").split("\r\n\r\n", 1)[-1]
        say("io.heartbeat_queued", body.count(": keep-alive") >= 2 and body.find(": keep-alive") < body.find("data: "),
            f"{body.count(': keep-alive')} comment lines while waiting for the engine")
        # an error found before the stream starts is still an HTTP error
        c, r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "y" * 5000}], "stream": True, "max_tokens": 10})
        say("io.early_error_http", c == 400, f"code {c} {(r.get('error') or {}).get('message', '')[:70]!r}")

        # a client that leaves: the generation stops at the next verify forward and frees the engine
        def leave_then_next(stream):
            rounds0 = eng.fake.rounds
            raw_post(h.url, {"messages": [{"role": "user", "content": "leave"}], "max_tokens": 300, "stream": stream}, close_after=0.3)
            t0 = time.time()
            c, _ = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "next"}], "max_tokens": 2})
            return time.time() - t0, eng.fake.rounds - rounds0, c
        for stream in (False, True):
            wait, rounds, c = leave_then_next(stream)
            say(f"io.abort_{'stream' if stream else 'plain'}", c == 200 and wait < 1.0,
                f"the next request answered after {wait:.2f} s; rounds run in all {rounds} (the whole generation is about 150)")
        keep = serve.Handler.alive
        serve.Handler.alive = lambda self: True
        try:
            wait, rounds, _ = leave_then_next(False)
            caught("io.no_abort", wait >= 1.0, f"without the check the next request waited {wait:.2f} s ({rounds} rounds)")
        finally:
            serve.Handler.alive = keep
        eng.fake.step_delay = 0.0
        serve.Handler.heartbeat_s = 1000.0
        eng.fake.prefill_delay = 1.0
        _, raw = raw_post(h.url, {"messages": m, "max_tokens": 3, "stream": True})
        eng.fake.prefill_delay = 0.0
        caught("io.no_heartbeat", ": keep-alive" not in raw.decode(errors="replace"), "no comment line without the heartbeat")
    finally:
        serve.Handler.heartbeat_s = keep_hb
        script(eng, None)
        h.close()


def leave_reset(url, path, body, close_after):
    """POSTs body and, close_after seconds later, resets the connection: the server's first write to it fails."""
    host, port = url.split("//")[1].split(":")
    data = json.dumps(body).encode()
    s = socket.create_connection((host, int(port)), timeout=60)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    s.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
    time.sleep(close_after)
    s.close()


def check_hangup(ckpt):
    """A reply that is not streamed and cannot be written (its client left, or stopped reading): the conversation is kept as a
    streamed one is, so the same request sent again goes on from its checkpoint. A request the engine failed in is still dropped."""
    from unittest import mock

    import serve
    eng = make_engine(ckpt)
    eng.model.bias[0] = -50.0  # no end token
    h = Http(eng)
    text = "a long question " * 20
    u = [{"role": "user", "content": text}]
    body = {"/v1/chat/completions": {"messages": u, "max_tokens": 40}, "/v1/messages": {"messages": u, "max_tokens": 40},
            "/v1/responses": {"input": text, "max_output_tokens": 40}}
    want = {p: h.post(p, {**b, "stbl_ids": True, "conversation_id": "want"})[1] for p, b in body.items()}
    said = {p: [r.get(k) for k in ("choices", "content")] + [[x.get("content") for x in r.get("output") or []]] for p, r in want.items()}
    n_calls = [0]

    def again(path, leave, named=True):
        """leave() during the request, then the request again: (conversation kept, how, tokens prefilled, same answer)"""
        n_calls[0] += 1
        eng.drop("want")
        for s in list(eng.sessions):
            eng.drop(s)
        b = {**body[path], **({"conversation_id": f"c{n_calls[0]}"} if named else {})}
        leave(path, b)
        with eng.exclusive():
            kept = len(eng.sessions)
        eng.fake.prefill_delay = eng.fake.step_delay = 0.0
        c, r = h.post(path, {**b, "stbl_ids": True})
        if c != 200:
            return kept, c, r
        return kept, r["stbl"]["how"], r["stbl"]["prefill_tokens"], said[path] == [r.get(k) for k in ("choices", "content")] + [
            [x.get("content") for x in r.get("output") or []]]

    def in_prefill(path, b):
        eng.fake.prefill_delay = 0.3
        leave_reset(h.url, path, b, 0.1)

    def in_decode(path, b):
        eng.fake.step_delay = 0.02
        leave_reset(h.url, path, b, 0.15)

    def at_reply(path, b):  # the whole answer generated, its first write fails
        with mock.patch.object(serve.Handler, "alive", lambda self: True):
            in_decode(path, b)
            with eng.exclusive():
                pass

    def stuck(path, b):  # --socket-timeout-s: a client that does not read
        def late(self):
            raise TimeoutError("timed out")
        with mock.patch.object(serve.Handler, "end_headers", late):
            run(lambda: h.post(path, b))

    def failing(fn):  # the engine's call fn raises OSError in the first request (as a full disk would), its client still there
        def leave(path, b):
            with mock.patch.object(eng, fn, mock.Mock(side_effect=OSError("no space left"))):
                h.post(path, b)
        return leave
    chat_ = "/v1/chat/completions"
    good = lambda r: r[0] == 1 and r[1].startswith("resumed at checkpoint") and r[2] < 30 and r[3]  # noqa: E731
    try:
        got = {**{(p.rsplit("/", 1)[1], w.__name__): again(p, w) for p in body for w in (in_decode, at_reply)},
               ("completions", "in_prefill"): again(chat_, in_prefill), ("completions", "stuck"): again(chat_, stuck),
               ("completions", "in_decode, not named"): again(chat_, in_decode, named=False)}
        say("hangup.kept", all(good(r) for r in got.values()), f"(kept, how, prefilled, same answer) {got}")
        lost = {fn: again(chat_, failing(fn)) for fn in ("step_n", "prefill_call")}
        say("hangup.engine_fault_dropped", all(r[0] == 0 and r[1] == "fresh" and r[3] for r in lost.values()), f"{lost}")

        def raising(self, code, obj, ctype="application/json"):  # counter-example: the failed write taken for an engine fault
            self.send_response(code)
            self.end_headers()
            self.wfile.write(b"{}")
        with mock.patch.object(serve.Handler, "reply", raising):
            r = {}
            for w in (in_decode, at_reply):
                eng.drop("lost")
                w(chat_, {**body[chat_], "conversation_id": "lost"})
                with eng.exclusive():
                    r[w.__name__] = eng.store.get("lost") is not None
                eng.fake.step_delay = 0.0
        caught("hangup.dropped", not any(r.values()), f"kept: {r}")
    finally:
        h.close()


# ---- tool calls: arguments typed by the tool's schema (as vLLM's qwen3_coder parser); streamed piece by piece
TYPED = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "ratio": {"type": "number"}, "flag": {"type": "boolean"},
    "tags": {"type": "array", "items": {"type": "string"}}, "meta": {"type": "object"}, "note": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "g", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]


def call_text(name, params):
    return ("<tool_call>\n<function=" + name + ">\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params)
            + "</function>\n</tool_call>")


def check_tools(ckpt):
    import serve
    eng = make_engine(ckpt)
    h = Http(eng)
    try:
        p = [("city", "123"), ("days", "3"), ("ratio", "2.0"), ("flag", "True"), ("tags", '["a", "b"]'), ("meta", '{"k": 1}'),
             ("note", "null"), ("extra", "5")]
        want = {"city": "123", "days": 3, "ratio": 2, "flag": True, "tags": ["a", "b"], "meta": {"k": 1}, "note": None, "extra": "5"}
        text = "Calling.\n\n" + call_text("f", p) + "\n" + call_text("g", [("q", "true")])
        body = {"messages": [{"role": "user", "content": "call"}], "tools": TYPED, "max_tokens": 400}
        script(eng, text)
        c, r = h.post("/v1/chat/completions", body)
        tc = r["choices"][0]["message"].get("tool_calls") or []
        args = [json.loads(x["function"]["arguments"]) for x in tc]
        say("tools.typed_by_schema", c == 200 and len(args) == 2 and args[0] == want and args[1] == {"q": "true"}
            and r["choices"][0]["finish_reason"] == "tool_calls", f"{args}")
        script(eng, text)
        c, objs, _ = h.stream(body)
        deltas = [d for o in objs if isinstance(o, dict) and o.get("choices") for d in o["choices"][0]["delta"].get("tool_calls", [])]
        last_content = max((k for k, o in enumerate(objs) if isinstance(o, dict) and o.get("choices") and o["choices"][0]["delta"].get("content")), default=-1)
        heads = [d for d in deltas if "id" in d]
        joined = ["".join(d["function"].get("arguments", "") for d in deltas if d["index"] == i) for i in range(2)]
        say("tools.stream_whole", len(heads) == len(deltas) == 2 and all(set(hd) == {"index", "id", "type", "function"} and hd["type"] == "function" for hd in heads)
            and heads[0]["id"] != heads[1]["id"] and joined == [x["function"]["arguments"] for x in tc] and last_content >= 0,
            f"{len(deltas)} tool call deltas, {[(hd['index'], hd['function']['name']) for hd in heads]}, each with all its arguments, equal to the "
            f"non-stream ones {joined == [x['function']['arguments'] for x in tc]}")
        script(eng, text)
        c, r = h.post("/v1/chat/completions", {**body, "tool_choice": "none"})
        m = r["choices"][0]["message"]
        say("tools.choice_none", c == 200 and not m.get("tool_calls") and "<tool_call>" in (m.get("content") or "")
            and r["choices"][0]["finish_reason"] == "stop", f"content {str(m.get('content'))[:40]!r}, finish {r['choices'][0]['finish_reason']}")
        c, r = h.post("/v1/chat/completions", {**body, "tool_choice": {"type": "function", "function": {"name": "nope"}}})
        say("tools.choice_unknown_refused", c == 400, f"code {c} {(r.get('error') or {}).get('message', '')[:80]!r}")
        # counter-example: the old typing (JSON when it parses)
        g = eng.E.tools.parse.__globals__
        keep = g["convert"]
        g["convert"] = lambda v, name, props: g["_value"](v)
        try:
            script(eng, text)
            _, r = h.post("/v1/chat/completions", body)
            a0 = json.loads(r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            caught("tools.json_when_it_parses", a0 != want, f"city {a0.get('city')!r}, note {a0.get('note')!r}")
        finally:
            g["convert"] = keep
    finally:
        script(eng, None)
        h.close()


# ---- thinking from the request (vLLM's keys) or the server's defaults; sampling defaults
def check_defaults(ckpt):
    import serve
    eng = make_engine(ckpt)
    h = Http(eng)
    m = [{"role": "user", "content": "think?"}]
    THINK, NOTHINK = "<|im_start|>assistant\n<think>\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def tail(body):
        script(eng, "hm\n</think>\n\nYes.")
        c, r = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 30, **body})
        p = FakeTok().decode(eng.fake.prefills[-1])
        return c, r, ("think" if p.endswith(THINK) else "chat" if p.endswith(NOTHINK) else "?"), run(lambda: eng.enc(m, eng.think_of(body)))
    try:
        cases = [("none given", {}, "chat"), ("enable_thinking true", {"chat_template_kwargs": {"enable_thinking": True}}, "think"),
                 ("reasoning_effort alone", {"reasoning_effort": "medium"}, "think"),
                 ("enable_thinking false wins", {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"}, "chat"),
                 ("thinking_mode", {"thinking_mode": "thinking:low"}, "think")]
        res = [(name, tail(b), want) for name, b, want in cases]
        say("defaults.request_thinking", all(r[0] == 200 and r[2] == want for _, r, want in res),
            "; ".join(f"{name}: {r[2]}" for name, r, _ in res))
        c, r, mode, prompt = tail({"chat_template_kwargs": {"enable_thinking": True}})
        msg = r["choices"][0]["message"]
        say("defaults.reasoning_both_names", msg.get("reasoning_content") == "hm" and msg.get("reasoning") == "hm" and msg["content"] == "Yes."
            and "Reasoning effort is set to xhigh" in prompt, f"{ {k: msg.get(k) for k in ('reasoning_content', 'reasoning', 'content')} }")
        c, r, _, _ = tail({"reasoning_effort": "high"})
        say("defaults.unknown_effort_400", c == 400, f"code {c} {(r.get('error') or {}).get('message', '')[:80]!r}")
        eng.default_kwargs = {"enable_thinking": True, "reasoning_effort": "medium"}
        r1, r2 = tail({}), tail({"chat_template_kwargs": {"enable_thinking": False}})
        say("defaults.server_thinking", r1[2] == "think" and r2[2] == "chat" and "Reasoning effort" not in r1[3],
            f"server default thinking medium: none given {r1[2]}, request false {r2[2]}")
        eng.default_kwargs = {}
        eng.default_gen = {"temperature": 0.9, "top_p": 0.95}
        script(eng, None)
        _, a = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 20})
        _, b = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 20, "temperature": 0})
        g = chat(make_engine(ckpt), {"messages": m, "max_tokens": 20})[0]
        say("defaults.server_sampling", "seed" in a["stbl"] and "seed" not in b["stbl"] and b["usage"]["completion_tokens"] == len(g),
            f"server temperature 0.9: sampled with seed {a['stbl'].get('seed')}; request temperature 0: greedy")
        eng.default_gen = {}
        bad = run(lambda: serve.defaults_arg(serve.TEMPLATE_KEYS)('{"enable_thinking": true, "max_tokens": 9}'))
        say("defaults.unknown_key_refused", isinstance(bad, str) and "unknown keys" in bad, bad[:90])
        # counter-example: the request's chat_template_kwargs not read (the code before)
        keep = serve.think_mode
        serve.think_mode = lambda req, d: req.get("thinking_mode") or "chat"
        try:
            caught("defaults.kwargs_ignored", tail({"chat_template_kwargs": {"enable_thinking": True}})[2] != "think", "enable_thinking true gave chat")
        finally:
            serve.think_mode = keep
    finally:
        script(eng, None)
        h.close()


# ---- the context: max_tokens by default what it leaves; vLLM's 400 when a request does not fit; a looping generation stops
def check_limits(ckpt):
    import serve
    eng = make_engine(ckpt, ctx=400)
    eng.repeat = None
    h = Http(eng)
    try:
        m = [{"role": "user", "content": "long answer please"}]
        n = prompt_len(eng, m)
        script(eng, "z" * 1000)
        c, r = h.post("/v1/chat/completions", {"messages": m})
        u = r.get("usage") or {}
        say("limits.default_max_tokens", c == 200 and u.get("completion_tokens") == 392 - n and r["choices"][0]["finish_reason"] == "length",
            f"no max_tokens: {u.get('completion_tokens')} tokens = max_model_len 392 - prompt {n}, finish {r['choices'][0]['finish_reason'] if c == 200 else r}")
        with urllib_open(h.url + "/v1/models") as f:
            mm = json.loads(f.read().decode())
        say("limits.models_max_len", mm["data"][0]["max_model_len"] == 392, f"{mm['data'][0]['max_model_len']}")
        c1, r1 = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "y" * 500}]})
        c2, r2 = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 1000})
        c3, r3 = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 0})
        e1, e2 = (r1.get("error") or {}).get("message", ""), (r2.get("error") or {}).get("message", "")
        cn, rn = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 2, "n": serve.Handler.max_n + 1})
        cs, rs = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 2, "stop": ["q"] * (serve.LIST_MAX + 1)})
        cb, rb = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 2, "bad_words": ["q"] * (serve.LIST_MAX + 1)})
        say("limits.per_request_bounds_400", cn == cs == cb == 400 and "--max-n" in rn["error"]["message"]
            and "at most" in rs["error"]["message"] and "at most" in rb["error"]["message"],
            f"n {cn}, stop {cs}, bad_words {cb}: {rn.get('error', {}).get('message', '')[:50]!r}")
        say("limits.overflow_400", c1 == c2 == c3 == 400 and "maximum context length" in e1 and "input tokens" in e1
            and e2.startswith("'max_tokens' or 'max_completion_tokens' is too large: 1000."),
            f"long prompt {c1} {e1[:70]!r}; max_tokens 1000: {c2} {e2[:60]!r}; max_tokens 0: {c3}")
        # a loop stops once its last SPAN tokens repeat; text that does not loop runs on
        eng2 = make_engine(ckpt)
        eng2.repeat = (8, 64)
        script(eng2, "intro: " + "ab cd " * 200)
        o, st = chat(eng2, {"messages": m, "max_tokens": 1000})
        say("limits.repetition_stop", st["stopped"] == "repetition" and 64 <= len(o) < 120 and not st["eos"],
            f"stopped {st['stopped']!r} after {len(o)} tokens (the loop runs 1200)")
        script(eng2, "".join(chr(97 + (i * 7) % 26) for i in range(300)))  # period 26 > 8: not caught at (8, 64)
        o, st = chat(eng2, {"messages": [{"role": "user", "content": "no loop"}], "max_tokens": 200})
        say("limits.no_false_stop", st["stopped"] is None and len(o) == 200, f"{len(o)} tokens, stopped {st['stopped']!r}")
        eng2.repeat = None
        script(eng2, "intro: " + "ab cd " * 200)
        o, st = chat(eng2, {"messages": [{"role": "user", "content": "off"}], "max_tokens": 400})
        caught("limits.repetition_off", st["stopped"] is None and len(o) == 400, f"off: {len(o)} tokens")
        # counter-example: the old default (4096 tokens): the same request no longer fits the context
        keep = serve.Engine.__dict__["cap_of"]
        serve.Engine.cap_of = staticmethod(lambda req, default=None: req.get("max_tokens") or 4096)
        try:
            script(eng, "z" * 1000)
            c, r = h.post("/v1/chat/completions", {"messages": m})
            caught("limits.old_default_4096", c != 200, f"code {c}")
        finally:
            serve.Engine.cap_of = keep
    finally:
        script(eng, None)
        h.close()


# ---- stop strings and stop tokens
def check_stop(ckpt):
    import serve
    eng = make_engine(ckpt)
    eng.fake.leaf_every = 2
    h = Http(eng)
    try:
        m = [{"role": "user", "content": "say it"}]
        text = "alpha beta END gamma delta"
        script(eng, text)
        c, r = h.post("/v1/chat/completions", {"messages": m, "stop": ["END", "zzz"], "max_tokens": 100, "stbl_ids": True})
        if c != 200:
            return say("stop.string", False, f"code {c} {r}")
        ch = r["choices"][0]
        ids = r["stbl"]["ids"]
        say("stop.string", ch["message"]["content"] == "alpha beta " and ch["finish_reason"] == "stop" and ch["stop_reason"] == "END"
            and FakeTok().decode(ids) == "alpha beta END", f"content {ch['message']['content']!r}, finish {ch['finish_reason']}, "
            f"stop_reason {ch['stop_reason']!r}, the tokens kept {FakeTok().decode(ids)!r} (the engine stops with the D)")
        script(eng, text)
        c, objs, raw = h.stream({"messages": [{"role": "user", "content": "say it, streamed"}], "stop": "END", "max_tokens": 100})
        content = "".join(o["choices"][0]["delta"].get("content", "") for o in objs if isinstance(o, dict) and o.get("choices"))
        fin = [o["choices"][0] for o in objs if isinstance(o, dict) and o.get("choices") and o["choices"][0].get("finish_reason")]
        say("stop.stream_never_shows", content == "alpha beta " and "EN" not in raw.replace('"END"', "") and fin[0]["finish_reason"] == "stop",
            f"streamed {content!r}, finish {fin[0]['finish_reason']}, stop_reason {fin[0].get('stop_reason')!r}")
        script(eng, "one! two")
        c, r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "ids"}], "stop_token_ids": [BASE + ord("!")], "max_tokens": 50})
        ch = r["choices"][0]
        say("stop.token_id", ch["message"]["content"] == "one" and ch["stop_reason"] == BASE + ord("!"), f"content {ch['message']['content']!r}, "
            f"stop_reason {ch['stop_reason']}")
        script(eng, "Xyz")
        c, r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "first"}], "stop": "X", "max_tokens": 50, "stbl_ids": True})
        say("stop.first_token", r["choices"][0]["message"]["content"] == "" and len(r["stbl"]["ids"]) == 1, f"{r['choices'][0]['message']!r}")
        script(eng, text)
        c, r = h.post("/v1/completions", {"prompt": "abc", "stop": ["END"], "max_tokens": 100})
        say("stop.completions", r["choices"][0]["text"] == "alpha beta " and r["choices"][0]["finish_reason"] == "stop", f"{r['choices'][0]['text']!r}")
        c, r = h.post("/v1/chat/completions", {"messages": m, "stop": [1, 2]})
        say("stop.bad_value", c == 400, f"code {c} {(r.get('error') or {}).get('message')!r}")
        # the next turn of the stopped conversation (its answer comes back cut) goes on as a whole prefill would
        script(eng, text)
        m1 = [SYS, {"role": "user", "content": "until END"}]
        o1, _ = eng.chat({"messages": m1, "stop": "END", "max_tokens": 100}, "s1", None, given=False)
        script(eng, None)
        m2 = m1 + [{"role": "assistant", "content": eng.parse(o1, "chat", stop="END")["content"]}, {"role": "user", "content": "more"}]
        o2, s2 = eng.chat({"messages": m2, "max_tokens": 30}, "s2", None, given=False)
        want = fresh_ids(ckpt, {"messages": m2, "max_tokens": 30})
        say("stop.next_turn", s2["how"].startswith("resumed") and o2 == want, f"how {s2['how']!r}, ids equal {o2 == want}")
        keep = serve.Stopper.__dict__["of"]
        serve.Stopper.of = staticmethod(lambda *a: None)
        try:
            script(eng, text)
            _, r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "ignored"}], "stop": ["END"], "max_tokens": 100})
            caught("stop.ignored", "END" in (r["choices"][0]["message"]["content"] or ""), f"{r['choices'][0]['message']['content']!r}")
        finally:
            serve.Stopper.of = keep
    finally:
        script(eng, None)
        h.close()


# ---- n choices, logprobs, model names, images
def check_misc(ckpt):
    import serve
    eng = make_engine(ckpt)
    eng.fake.leaf_every = 2
    h = Http(eng)
    try:
        m = [{"role": "user", "content": "choices"}]
        c, r = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 12, "n": 3})
        cs = r["choices"]
        say("misc.n_greedy", c == 200 and [x["index"] for x in cs] == [0, 1, 2] and len({x["message"]["content"] for x in cs}) == 1
            and r["usage"]["completion_tokens"] == 3 * r["stbl"]["choices"][0]["gen_tokens"],
            f"3 choices, the same text {len({x['message']['content'] for x in cs}) == 1}, usage {r['usage']}, "
            f"later choices {[s['how'] for s in r['stbl']['choices'][1:]]}")
        body = {"messages": [{"role": "user", "content": "sampled choices"}], "max_tokens": 12, "temperature": 1.0, "seed": 5}
        _, r = h.post("/v1/chat/completions", {**body, "n": 3})
        _, one = h.post("/v1/chat/completions", body)
        texts = [x["message"]["content"] for x in r["choices"]]
        say("misc.n_sampled", len(set(texts)) == 3 and texts[0] == one["choices"][0]["message"]["content"],
            f"{texts}; choice 0 = the n 1 request with the same seed {texts[0] == one['choices'][0]['message']['content']}")
        c, objs, _ = h.stream({"messages": m, "max_tokens": 6, "n": 2})
        idx = sorted({o["choices"][0]["index"] for o in objs if isinstance(o, dict) and o.get("choices")})
        fins = [o["choices"][0]["index"] for o in objs if isinstance(o, dict) and o.get("choices") and o["choices"][0]["finish_reason"]]
        say("misc.n_stream", idx == [0, 1] and fins == [0, 1], f"indexes {idx}, finishes {fins}")
        # logprobs: the model's own log probabilities of the tokens kept, the top ones sorted
        _, r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "lp"}], "max_tokens": 20, "logprobs": True,
                                               "top_logprobs": 3, "stbl_ids": True})
        ids, lc = r["stbl"]["ids"], r["choices"][0]["logprobs"]["content"]
        P = FakeTok().encode(eng.enc([{"role": "user", "content": "lp"}], "chat"))
        ok, worst = len(lc) == len(ids), 0.0
        for j, (t, e) in enumerate(zip(ids, lc)):
            z = eng.model.logits(P + ids[:j]).astype(np.float64)
            ls = z - (z.max() + np.log(np.exp(z - z.max()).sum()))
            worst = max(worst, abs(ls[t] - e["logprob"]))
            ok &= e["token"] == FakeTok().decode([t]) and e["top_logprobs"][0]["token"] == e["token"] and len(e["top_logprobs"]) == 3 \
                and e["top_logprobs"][0]["logprob"] >= e["top_logprobs"][1]["logprob"] >= e["top_logprobs"][2]["logprob"]
        say("misc.logprobs", ok and worst < 1e-9, f"{len(lc)} entries for {len(ids)} tokens, largest error {worst:.2e} "
            f"(leaf kept so far {eng.fake.kept[0]})")
        _, objs, _ = h.stream({"messages": [{"role": "user", "content": "lp"}], "max_tokens": 20, "logprobs": True, "top_logprobs": 3})
        sl = [e for o in objs if isinstance(o, dict) and o.get("choices") and o["choices"][0].get("logprobs")
              for e in o["choices"][0]["logprobs"]["content"]]
        say("misc.logprobs_stream", [e["logprob"] for e in sl] == [e["logprob"] for e in lc], f"{len(sl)} streamed entries equal the non-stream ones")
        c, r = h.post("/v1/chat/completions", {"messages": m, "top_logprobs": 2})
        c2, r2 = h.post("/v1/chat/completions", {"messages": m, "model": "nope"})
        c3, r3 = h.post("/v1/chat/completions", {"messages": m, "model": serve.names()[0], "max_tokens": 3})
        c4, r4 = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]})
        say("misc.errors", c == 400 and c2 == 404 and r2["error"]["message"] == "The model `nope` does not exist." and c3 == 200
            and r3["model"] == serve.names()[0] and c4 == 400,
            f"top_logprobs alone {c}; unknown model {c2} {r2['error']['message']!r}; served name {c3}; image {c4}")
        keep = serve.Choice.took
        serve.Choice.took = lambda self, rows: [self.record(self.buf[0], self.g[r]) for r in rows] if self.k is not None else None
        try:
            _, r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "lp"}], "max_tokens": 20, "logprobs": True})
            bad = [e["logprob"] for e in r["choices"][0]["logprobs"]["content"]]
            caught("misc.logprobs_wrong_row", bad != [e["logprob"] for e in lc], "logprobs from the first row of each forward differ")
        finally:
            serve.Choice.took = keep
    finally:
        h.close()


# ---- response_format: json_schema (every keyword json_constraint.py takes, in schemas of everyday shapes)
SCHEMAS = {
    "flag": {"title": "a", "type": "object", "properties": {"flag": {"type": "boolean"}, "q": {"type": "string"}}, "required": ["flag", "q"]},
    "list": {"title": "b", "type": "object", "required": ["items"], "properties": {"items": {"type": "array", "minItems": 1, "maxItems": 3, "items": {
        "type": "object", "properties": {"q": {"type": "string"}, "goal": {"type": "string"}, "lang": {"type": "string"}}, "required": ["q", "goal"]}}}},
    "step": {"title": "c", "type": "object", "properties": {
        "reason": {"type": "string", "description": "why"}, "current": {"type": "integer", "minimum": 1, "maximum": 2},
        "qs": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "object", "properties": {
            "status": {"type": "string", "enum": ["open", "answered"]}, "answer": {"type": ["string", "null"]}}, "required": ["status", "answer"]}},
        "action": {"type": "string", "enum": ["tool", "finish"]}, "tool": {"type": "string"}, "args": {"type": "object"}},
        "required": ["reason", "current", "qs", "action"]},
    "rows": {"title": "d", "type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "score": {"type": "integer", "minimum": 0, "maximum": 3}, "ok": {"type": "boolean"}}, "required": ["id", "score", "ok"]}},
    "page": {"title": "e", "type": "object", "properties": {"text": {"type": "string"}, "tables": {"type": "array", "items": {"type": "object",
        "properties": {"rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}}, "required": ["rows"]}}},
        "required": ["text", "tables"]},
}


def conforms(s, v):
    """v against schema s, for the keywords above (written apart from json_constraint.py)."""
    if "enum" in s:
        return v in s["enum"]
    t = s.get("type")
    if isinstance(t, list):
        return any(conforms({**s, "type": x}, v) for x in t)
    if t == "object":
        if not isinstance(v, dict):
            return False
        props = s.get("properties")
        if props is None:
            return True
        order = [k for k in props if k in v]
        return (all(k in props for k in v) and list(v) == order and all(r in v for r in s.get("required", []))
                and all(conforms(props[k], x) for k, x in v.items()))
    if t == "array":
        return (isinstance(v, list) and s.get("minItems", 0) <= len(v) <= s.get("maxItems", 10 ** 9)
                and all(conforms(s.get("items", {}), x) for x in v))
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool) and s.get("minimum", -10 ** 18) <= v <= s.get("maximum", 10 ** 18)
    return {"string": isinstance(v, str), "boolean": isinstance(v, bool), "null": v is None, None: True}[t]


def check_p4(ckpt):
    import json_constraint as jc
    import serve
    # the automaton on whole values: what conforms passes (compact, spaced, indented), what does not is refused
    good = {"flag": [{"flag": True, "q": "x \"y\" \\ 中文"}], "list": [{"items": [{"q": "a", "goal": "b"}, {"q": "c", "goal": "d", "lang": "en"}]}],
            "step": [{"reason": "r", "current": 2, "qs": [{"status": "open", "answer": None}, {"status": "answered", "answer": "4"}], "action": "tool",
                      "tool": "fetch", "args": {"url": "u", "n": [1, 2.5e3, {"k": None}]}}],
            "rows": [[], [{"id": "i", "score": 3, "ok": False}]], "page": [{"text": "t\nu", "tables": [{"rows": [["a", "b"], []]}]}]}
    bad = {"flag": [{"flag": "yes", "q": "x"}, {"q": "x", "flag": True}, {"flag": True}, {"flag": True, "q": "x", "z": 1}],
           "list": [{"items": []}, {"items": [{"q": "a", "goal": "b"}] * 4}, {"items": [{"goal": "b"}]}],
           "step": [{"reason": "r", "current": 3, "qs": [{"status": "open", "answer": None}] * 2, "action": "tool"},
                    {"reason": "r", "current": 1, "qs": [{"status": "open", "answer": None}], "action": "tool"},
                    {"reason": "r", "current": 1, "qs": [{"status": "closed", "answer": None}] * 2, "action": "tool"},
                    {"reason": "r", "current": 1, "qs": [{"status": "open", "answer": 5}] * 2, "action": "tool"}],
           "rows": [[{"id": "i", "score": 4, "ok": False}], {"id": "i"}], "page": [{"text": "t", "tables": [{"rows": [[1]]}]}]}
    res, wrong = 0, []
    for name, s in SCHEMAS.items():
        g = jc.Grammar(jc.compile_schema(s))
        for v in good[name]:
            for text in (json.dumps(v, ensure_ascii=False), json.dumps(v, ensure_ascii=False, separators=(",", ":")), json.dumps(v, indent=2)):
                st = g.advance(g.start, text.encode())
                res += 1
                if not (st and g.done(st)) or not conforms(s, v):
                    wrong.append(f"{name} good {text[:40]!r}")
        for v in bad[name]:
            st = g.advance(g.start, json.dumps(v, ensure_ascii=False).encode())
            res += 1
            if (st and g.done(st)) or conforms(s, v):
                wrong.append(f"{name} bad {json.dumps(v)[:40]!r}")
        for junk in (b" ", b"{", b"x", b"[1] 2"):
            st = g.advance(g.start, json.dumps(good[name][0]).encode() + junk) if junk != b" " else g.advance(g.start, json.dumps(good[name][0]).encode() + junk)
            res += 1
            if st and g.done(st):
                wrong.append(f"{name} trailing {junk!r}")
    say("p4.automaton", not wrong, f"{res} values, wrong: {wrong[:4]}")
    refused = []
    for s in ({"type": "string", "pattern": "a"}, {"type": "object", "properties": {}, "additionalProperties": True}, {"type": "string", "format": "uri"},
              {"anyOf": [{"type": "string"}], "type": "string"}, {"$ref": "#/x"}, {"type": "number", "minimum": 0}, {"type": "integer", "minimum": 0},
              {"type": "string", "maxLength": 3}, {"enum": [{"a": 1}]}):
        r = run(lambda: jc.compile_schema(s))
        refused.append(isinstance(r, str) and r.startswith("SchemaError"))
    say("p4.refuses_unknown", all(refused), f"{sum(refused)} of {len(refused)} schemas with other keywords refused")

    # decoding: a script that leaves the schema comes out conforming and complete; one that keeps to it comes out as it is
    eng = make_engine(ckpt)
    eng.fake.leaf_every = 2
    h = Http(eng)
    try:
        def ask(name, text, **more):
            script(eng, text)
            body = {"messages": [{"role": "user", "content": f"json {name} {os.urandom(2).hex()}"}], "max_tokens": 3000, "stbl_ids": True,
                    "response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": SCHEMAS[name]}}, **more}
            return h.post("/v1/chat/completions", body)
        outs = []
        for name, text in (("flag", '{"flag": "yes", "q": "x", "extra": 1}'), ("list", '{"items": [{"q": "a"}]}'),
                           ("step", '{"reason": "r", "current": 7, "qs": [], "action": "go"}'), ("rows", '{"id": "i"}'),
                           ("page", '{"text": "t", "tables": [{"rows": [[1, 2]]}]}')):
            c, r = ask(name, text)
            content = r["choices"][0]["message"]["content"] if c == 200 else ""
            v = run(lambda: json.loads(content))
            outs.append((name, not isinstance(v, str) and conforms(SCHEMAS[name], v) and r["choices"][0]["finish_reason"] == "stop", len(content)))
        say("p4.leaves_schema_fixed", all(o[1] for o in outs), f"{outs}")
        same = []
        for name, v in good.items():
            text = json.dumps(v[0], ensure_ascii=False) if name != "flag" else '{"flag": true, "q": "x"}'
            c, r = ask(name, text)
            same.append(r["choices"][0]["message"]["content"] == text)
        say("p4.keeps_conforming_as_is", all(same), f"{same}")
        # thinking: the reasoning is free, the content conforms
        c, r = ask("flag", 'not json at all { \n</think>\n\n{"flag": false, "q": "z"}', chat_template_kwargs={"enable_thinking": True})
        msg = r["choices"][0]["message"]
        say("p4.thinking", msg.get("reasoning_content", "").startswith("not json") and json.loads(msg["content"]) == {"flag": False, "q": "z"},
            f"reasoning {msg.get('reasoning_content', '')[:20]!r}, content {msg['content']!r}")
        # sampling: conforming for every seed; the drafts do not change a constrained output (greedy or one seed)
        ok = [conforms(SCHEMAS["step"], json.loads(ask("step", "", temperature=0.8, seed=s)[1]["choices"][0]["message"]["content"])) for s in range(4)]
        say("p4.sampled", all(ok), f"4 seeds: {ok}")
        n0 = make_engine(ckpt)
        n0.fake.max_drafts, n0.fake.leaf_every = 0, 0
        h0 = Http(n0)
        try:
            pair = []
            for more in ({}, {"temperature": 0.9, "seed": 11}):
                script(eng, '{"reason": "r", "current": 7, "qs": [], "action": "go"}')
                script(n0, '{"reason": "r", "current": 7, "qs": [], "action": "go"}')
                body = {"messages": [{"role": "user", "content": "same"}], "max_tokens": 3000, "response_format": {"type": "json_schema",
                        "json_schema": {"name": "c", "schema": SCHEMAS["step"]}}, **more}
                pair.append(h.post("/v1/chat/completions", body)[1]["choices"][0]["message"]["content"]
                            == h0.post("/v1/chat/completions", body)[1]["choices"][0]["message"]["content"])
        finally:
            h0.close()
            serve.Handler.eng = eng
        say("p4.drafts_do_not_change_it", all(pair), f"greedy, sampled: {pair} (rounds keeping the leaf / one / more {eng.fake.kept})")
        script(eng, '{"flag": "yes", "q": "x", "extra": 1}')
        _, objs, _ = h.stream({"messages": [{"role": "user", "content": "stream json"}], "max_tokens": 3000,
                               "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMAS["flag"]}}})
        sc = "".join(o["choices"][0]["delta"].get("content", "") for o in objs if isinstance(o, dict) and o.get("choices"))
        say("p4.stream", conforms(SCHEMAS["flag"], json.loads(sc)), f"{sc[:60]!r}")
        script(eng, 'text [1, 2] {"a": [true, null]} more')
        c, r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "obj"}], "max_tokens": 3000, "response_format": {"type": "json_object"}})
        v = run(lambda: json.loads(r["choices"][0]["message"]["content"]))
        say("p4.json_object", isinstance(v, dict), f"{r['choices'][0]['message']['content'][:60]!r}")
        codes = [h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "response_format": rf})
                 for rf in ({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "string", "pattern": "a+"}}}, {"type": "xml"},
                            {"type": "json_schema", "json_schema": {"name": "x"}})]
        say("p4.refused_400", all(c == 400 for c, _ in codes), "; ".join(f"{c} {(r.get('error') or {}).get('message', '')[:60]!r}" for c, r in codes))
        # counter-examples: response_format not applied (before); every verify row judged from the state before the round
        keep = jc.response_format
        jc.response_format = lambda rf: None
        try:
            c, r = ask("flag", '{"flag": "yes", "q": "x", "extra": 1}')
            v = run(lambda: json.loads(r["choices"][0]["message"]["content"]))
            caught("p4.not_applied", isinstance(v, str) or not conforms(SCHEMAS["flag"], v), f"{r['choices'][0]['message']['content'][:50]!r}")
        finally:
            jc.response_format = keep
        keep = serve.Choice.round

        def stale(self, buf, toks, n_d, leaf, depth, p, nx):
            g = [self.pick(buf[q], p + q + 1, nx[q], self.cons.state) for q in range(n_d + 1)]
            self.buf, self.g = buf, g + ([self.pick(buf[n_d + 1], p + depth + 1, nx[n_d + 1], self.cons.state)] if leaf else [])
            return self.g
        serve.Choice.round = stale
        try:
            bads = []
            for name, text in (("step", '{"reason": "r", "current": 7, "qs": [], "action": "go"}'), ("list", '{"items": [{"q": "a"}]}')):
                c, r = ask(name, text)
                v = run(lambda: json.loads(r["choices"][0]["message"]["content"]))
                bads.append(isinstance(v, str) or not conforms(SCHEMAS[name], v))
            caught("p4.stale_row_state", any(bads), f"{bads}")
        finally:
            serve.Choice.round = keep
    finally:
        script(eng, None)
        h.close()


# ---- context shift (off by default): a conversation that does not fit drops its earliest turns
def check_shift(ckpt):
    import serve
    eng = make_engine(ckpt, ctx=700)
    h = Http(eng)
    try:
        conv = [SYS] + [m for i in range(8) for m in ({"role": "user", "content": f"question {i} " + "w" * 40},
                                                      {"role": "assistant", "content": f"answer {i} " + "v" * 40})]
        conv.append({"role": "user", "content": "the last question"})
        small = [SYS, {"role": "user", "content": "fits"}]
        c0, r0 = h.post("/v1/chat/completions", {"messages": conv, "max_tokens": 50})
        eng.shift_on = True
        c1, r1 = h.post("/v1/chat/completions", {"messages": small, "max_tokens": 20, "stbl_ids": True})
        eng.shift_on = False
        _, r1b = h.post("/v1/chat/completions", {"messages": small, "max_tokens": 20, "stbl_ids": True})
        say("shift.off_unchanged", c0 == 400 and "maximum context length" in r0["error"]["message"], f"off: {c0} {r0['error']['message'][:50]!r}")
        say("shift.on_fits_unchanged", r1["stbl"]["ids"] == r1b["stbl"]["ids"] and "context_shift" not in r1["usage"],
            f"a request that fits: ids equal {r1['stbl']['ids'] == r1b['stbl']['ids']}, no marker {'context_shift' not in r1['usage']}")
        c2, r2 = h.post("/v1/chat/completions", {"messages": conv, "max_tokens": 50, "context_shift": True, "stbl_ids": True})
        cs = (r2.get("usage") or {}).get("context_shift") or {}
        kept = [SYS] + conv[1 + cs.get("dropped_messages", 0):]
        want = fresh_ids(ckpt, {"messages": kept, "max_tokens": 50})
        n_kept = prompt_len(eng, kept)
        say("shift.on_overflow", c2 == 200 and cs.get("dropped_messages", 0) % 2 == 0 and cs["dropped_messages"] > 0 and kept[1]["role"] == "user"
            and n_kept <= 0.75 * eng.max_len() and r2["stbl"]["ids"] == want and r2["usage"]["prompt_tokens"] == n_kept,
            f"code {c2}, marker {cs}, prompt {n_kept} of max {eng.max_len()} (target 75%), ids equal the shorter conversation's {r2['stbl']['ids'] == want}, "
            f"re-read {r2['stbl']['prefill_tokens']} tokens ({r2['stbl']['how']})")
        c3, r3 = h.post("/v1/chat/completions", {"messages": [SYS, {"role": "user", "content": "z" * 2000}], "context_shift": True})
        say("shift.cannot_fit_400", c3 == 400, f"one turn too long: {c3}")
        # the turns kept are found by halving: the same as the first candidate that fits (one per turn, the earlier way),
        # in log2(turns) encodings
        def linear(e, msgs, tools, think, cap, n0):
            head = 1 if msgs and msgs[0].get("role") == "system" else 0
            target, n = e.max_len() * (1 - e.shift_ratio), e.max_len()
            for j in [i for i in range(head, len(msgs)) if msgs[i].get("role") == "user"][1:]:
                k = len(e.tok.encode(e.enc(e.with_tools(msgs[:head] + msgs[j:], tools)[0], think)))
                if k <= target and (cap is None or k + cap <= n):
                    return msgs[:head] + msgs[j:], {"dropped_messages": j - head, "dropped_tokens": n0 - k}
            return msgs, None
        import random
        rng, same, calls, encode = random.Random(3), [], [0], eng.tok.encode
        eng.tok.encode = lambda *a, **k: (calls.__setitem__(0, calls[0] + 1), encode(*a, **k))[1]
        try:
            for t in range(40):
                turns = rng.randint(1, 60)
                c = ([SYS] if t % 3 else []) + [m for i in range(turns) for m in (
                    {"role": "user", "content": f"q{i} " + "w" * rng.randint(0, 120)}, {"role": "assistant", "content": f"a{i} " + "v" * rng.randint(0, 120)})]
                c.append({"role": "user", "content": "last " + "z" * rng.randint(0, 200)})
                cap = rng.choice([None, 10, 50, 200])
                calls[0] = 0
                got = eng.shift_turns(c, None, "chat", cap, 10 ** 6)
                n_new = calls[0]
                same.append((got == linear(eng, c, None, "chat", cap, 10 ** 6), n_new, turns))
        finally:
            eng.tok.encode = encode
        say("shift.halving_same_turns", all(s_ for s_, _, _ in same) and all(k <= (t).bit_length() + 1 for _, k, t in same),
            f"{sum(s_ for s_, _, _ in same)} of {len(same)} conversations the same; encodings {max(k for _, k, _ in same)} at most "
            f"(up to {max(t for _, _, t in same)} turns)")
        keep = serve.Engine.shift_turns
        serve.Engine.shift_turns = lambda self, msgs, tools, think, cap, n0, whole=None: (msgs, None)
        try:
            c, _ = h.post("/v1/chat/completions", {"messages": conv, "max_tokens": 50, "context_shift": True})
            caught("shift.not_done", c == 400, f"code {c}")
        finally:
            serve.Engine.shift_turns = keep
    finally:
        h.close()


# ---- the lenient knob without the full head: the top logit and the drafts' (stbl_top1, stbl_logit_at) decide the same
def check_light(ckpt):
    prompts = ["lenient drafts", "a second prompt, longer, to vary the rounds", "x"]

    def run_all(light, shift=0):
        out = []
        for r in (0.7, 0.5, 0.3):
            for pr in prompts:
                e = make_engine(ckpt)
                e.fake.leaf_every, e.fake.logit_at_shift = 2, shift
                if not light:
                    e.logit_at = None  # a library without stbl_logit_at: the full logits
                o, st = chat(e, {"messages": [{"role": "user", "content": pr}], "max_tokens": 120, "draft_accept_ratio": r})
                out.append((o, st["lenient_tokens"], e.fake.full, e.fake.logit_at_calls))
        return out
    lt, fu = run_all(True), run_all(False)
    same = all(a[0] == b[0] and a[1] == b[1] for a, b in zip(lt, fu))
    say("light.same_as_full", same and all(a[2] == 0 and a[3] > 0 for a in lt) and all(b[2] > 0 and b[3] == 0 for b in fu),
        f"9 runs (0.7 / 0.5 / 0.3 x 3 prompts): ids and lenient_tokens equal {same}; lenient tokens {[a[1] for a in lt]}; "
        f"light: full-logit forwards {sum(a[2] for a in lt)}, stbl_logit_at calls {sum(a[3] for a in lt)}; full path: full-logit forwards "
        f"{sum(b[2] for b in fu)}")
    bad = run_all(True, shift=1)
    caught("light.wrong_row", any(a[0] != b[0] or a[1] != b[1] for a, b in zip(bad, fu)), "stbl_logit_at answering for the next row")


# ---- a constrained reply cut by max_tokens: a valid start of the JSON, finish_reason length (never stop)
def check_json_cut(ckpt):
    import json_constraint as jc
    import serve
    eng = make_engine(ckpt)
    eng.fake.leaf_every = 2
    h = Http(eng)
    s = SCHEMAS["step"]
    rf = {"type": "json_schema", "json_schema": {"name": "c", "schema": s}}
    long_text = '{"reason": "' + "long reasoning " * 60 + '", "current": 1, "qs": [{"status": "open", "answer": null}, ' \
                '{"status": "open", "answer": null}], "action": "finish"}'
    try:
        res = []
        for stream in (False, True):
            script(eng, long_text)
            body = {"messages": [{"role": "user", "content": f"cut {stream}"}], "max_tokens": 120, "response_format": rf}
            if stream:
                c, objs, _ = h.stream(body)
                content = "".join(o["choices"][0]["delta"].get("content", "") for o in objs if isinstance(o, dict) and o.get("choices"))
                finish = next(o["choices"][0]["finish_reason"] for o in objs if isinstance(o, dict) and o.get("choices") and o["choices"][0]["finish_reason"])
            else:
                c, r = h.post("/v1/chat/completions", body)
                content, finish = r["choices"][0]["message"]["content"], r["choices"][0]["finish_reason"]
            g = jc.Grammar(jc.compile_schema(s))
            st = g.advance(g.start, content.encode())
            res.append((finish, bool(st), g.done(st) if st else False, len(content)))
        say("json_cut.length", all(f == "length" and pre and not done for f, pre, done, _ in res),
            f"(finish, a valid start, complete, chars) not stream / stream: {res}")
        script(eng, long_text)
        c, r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "whole"}], "max_tokens": 3000, "response_format": rf})
        v = run(lambda: json.loads(r["choices"][0]["message"]["content"]))
        say("json_cut.room_enough", r["choices"][0]["finish_reason"] == "stop" and not isinstance(v, str) and conforms(s, v),
            f"max_tokens 3000: finish {r['choices'][0]['finish_reason']}")
        # counter-example: a cut reported as stop (what a caller would take for a finished reply)
        keep = serve.Handler.chat_choice

        def cut_as_stop(self, *a, **k):
            ch, st = keep(self, *a, **k)
            if ch is not None and ch["finish_reason"] == "length":
                ch["finish_reason"] = "stop"
            return ch, st
        serve.Handler.chat_choice = cut_as_stop
        try:
            script(eng, long_text)
            _, r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "cut again"}], "max_tokens": 120, "response_format": rf})
            caught("json_cut.reported_stop", r["choices"][0]["finish_reason"] != "length", f"finish {r['choices'][0]['finish_reason']}")
        finally:
            serve.Handler.chat_choice = keep
    finally:
        script(eng, None)
        h.close()


# ---- Sampler.pick (the tokens that can win) against pick_all (every token scored): the same token, faster
def check_fastpick(ckpt, V=248320, seeds=12):
    import serve
    rng = np.random.default_rng(7)
    shapes = {"llm": lambda: np.concatenate([rng.normal(0, 2.5, V - 20), rng.uniform(15, 25, 20)]),
              "flat": lambda: rng.normal(0, 0.5, V), "peaked": lambda: np.where(np.arange(V) == 3, 40.0, rng.normal(0, 2, V)),
              "ties": lambda: np.where(np.arange(V) % 50000 == 1, 9.0, rng.normal(0, 3, V))}
    cfgs = [(None, None), (20, None), (20, 0.95), (1, None), (50, 0.5), (None, 0.9)]
    n, bad, t_fast, t_all = 0, [], 0.0, 0.0
    for name, mk in shapes.items():
        z = mk().astype(np.float32)
        for T in (0.3, 0.7, 1.0, 1.5):
            for k, p in cfgs:
                for s in range(seeds):
                    smp = serve.Sampler(T, k, p, seed=1000 + s)
                    t0 = time.perf_counter()
                    a = smp.pick(z, 500 + s)
                    t1 = time.perf_counter()
                    b = smp.pick_all(z, 500 + s)
                    t2 = time.perf_counter()
                    n += 1
                    if (k, p) == (None, None):
                        t_fast, t_all = t_fast + t1 - t0, t_all + t2 - t1
                    if a != b:
                        bad.append((name, T, k, p, s, a, b))
    m = len(shapes) * 4 * seeds
    say("fastpick.same_token", not bad, f"{n} picks over {V} tokens (4 shapes x 4 temperatures x 6 truncations x {seeds} seeds): "
        f"{len(bad)} differ {bad[:3]}; temperature alone: {t_fast / m * 1e3:.2f} ms a pick against {t_all / m * 1e3:.2f} ms scoring every token")
    # counter-example: far tokens never looked at (a near window of 1 and no far check): other tokens come out
    keep = serve.Sampler.D, serve.Sampler.U_FAR
    serve.Sampler.D, serve.Sampler.U_FAR = 1.0, 2.0
    try:
        z = shapes["flat"]().astype(np.float32)
        diff = sum(serve.Sampler(1.5, None, None, seed=s).pick(z, 9) != serve.Sampler(1.5, None, None, seed=s).pick_all(z, 9) for s in range(30))
        caught("fastpick.no_far_check", diff > 0, f"{diff} of 30 picks differ")
    finally:
        serve.Sampler.D, serve.Sampler.U_FAR = keep


# ---- tool_choice "required" / a named function: the reply is JSON held to the tools' schemas, read as the calls
def check_forced(ckpt):
    import gen_opts
    eng = make_engine(ckpt)
    eng.fake.leaf_every = 2
    h = Http(eng)
    two = TOOLS + [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {
        "zone": {"type": "string", "enum": ["UTC", "PST"]}}, "required": ["zone"]}}}]
    m = [{"role": "user", "content": "weather?"}]
    named = {"type": "function", "function": {"name": "get_weather"}}

    def ask(text, **body):
        script(eng, text)
        return h.post("/v1/chat/completions", {"messages": m, "max_tokens": 400, "tools": two, **body})
    try:
        res = []
        for text in ('{"city": "Irvine", "days": 3}', "Sure, let me look that up for you."):
            c, r = ask(text, tool_choice=named)
            ch = r["choices"][0]
            tc = ch["message"].get("tool_calls") or []
            a = json.loads(tc[0]["function"]["arguments"]) if tc else None
            res.append(c == 200 and ch["finish_reason"] == "tool_calls" and len(tc) == 1 and tc[0]["function"]["name"] == "get_weather"
                       and isinstance(a, dict) and set(a) <= {"city", "days"} and ch["message"]["content"] is None)
        say("forced.named", all(res), f"well formed and prose scripts: {res}")
        res = []
        for text in ('[{"name": "get_time", "parameters": {"zone": "PST"}}, {"name": "get_weather", "parameters": {"city": "x"}}]', "I think so."):
            c, r = ask(text, tool_choice="required")
            tc = r["choices"][0]["message"].get("tool_calls") or []
            res.append((len(tc), [t["function"]["name"] for t in tc], r["choices"][0]["finish_reason"]))
        say("forced.required", res[0] == (2, ["get_time", "get_weather"], "tool_calls") and res[1][0] >= 1 and res[1][2] == "tool_calls", f"{res}")
        script(eng, '{"city": "Irvine", "days": 3}')
        c, objs, _ = h.stream({"messages": m, "max_tokens": 400, "tools": two, "tool_choice": named})
        content = "".join(o["choices"][0]["delta"].get("content", "") for o in objs if isinstance(o, dict) and o.get("choices"))
        d = [x for o in objs if isinstance(o, dict) and o.get("choices") for x in o["choices"][0]["delta"].get("tool_calls", [])]
        say("forced.stream", content == "" and d and json.loads("".join(x["function"].get("arguments", "") for x in d)) == {"city": "Irvine", "days": 3},
            f"content {content!r}, {len(d)} tool call deltas")
        codes = [h.post("/v1/chat/completions", b)[0] for b in (
            {"messages": m, "tool_choice": "required"},
            {"messages": m, "tools": two, "tool_choice": named, "response_format": {"type": "json_object"}},
            {"messages": m, "tools": [{"type": "function", "function": {"name": "f", "strict": True, "parameters": {"type": "object", "properties": {
                "s": {"type": "string", "pattern": "x"}}}}}]})]
        say("forced.refused_400", codes == [400, 400, 400], f"required without tools, with response_format, strict with pattern: {codes}")
        script(eng, "plain words")
        c, r = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 40, "tools": [{"type": "function", "function": {
            "name": "f", "strict": True, "parameters": {"type": "object", "properties": {"s": {"type": "string"}}}}}]})
        say("forced.strict_auto_free", c == 200 and r["choices"][0]["message"]["content"] == "plain words", f"code {c}")
        keep = gen_opts.forced_tools
        gen_opts.forced_tools = lambda tools, tc, *a: None
        try:
            c, r = ask("Sure, let me look that up for you.", tool_choice=named)
            caught("forced.not_enforced", not r["choices"][0]["message"].get("tool_calls"), f"code {c}")
        finally:
            gen_opts.forced_tools = keep
    finally:
        script(eng, None)
        h.close()


# ---- logit processors: penalties, logit_bias, min_tokens, bad_words, min_p
def ref_proc(z, out, prompt, q):
    """The processors of request q on logits z after `out` (written apart from gen_opts.LogitProc)."""
    z = np.array(z, np.float32)
    for t, b in (q.get("logit_bias") or {}).items():
        z[int(t)] += np.float32(b)
    if len(out) < q.get("min_tokens", 0):
        z[list(FakeTok.eos_ids)] = -np.inf
    for w in q.get("bad_words") or []:
        b = FakeTok().encode(w)
        if out[len(out) - len(b) + 1:] == b[:-1] or len(b) == 1:
            z[b[-1]] = -np.inf
    r = q.get("repetition_penalty", 1.0)
    for t in set(prompt) | set(out):
        if r != 1.0:
            z[t] = z[t] / np.float32(r) if z[t] > 0 else z[t] * np.float32(r)
    for t in set(out):
        z[t] -= np.float32(q.get("frequency_penalty", 0.0)) * np.float32(out.count(t)) + np.float32(q.get("presence_penalty", 0.0))
    return z


def check_procs(ckpt):
    import gen_opts
    import serve
    m = [{"role": "user", "content": "processors"}]
    cases = {"logit_bias": {"logit_bias": {str(BASE + ord("Q")): 6}}, "min_tokens": {"min_tokens": 25},
             "bad_words": {"bad_words": ["e", "th"]}, "repetition": {"repetition_penalty": 1.6},
             "freq_pres": {"frequency_penalty": 1.2, "presence_penalty": 0.7},
             "all": {"logit_bias": {str(BASE + ord("z")): 3}, "min_tokens": 10, "repetition_penalty": 1.3, "presence_penalty": 0.5}}
    res, bad = [], []
    for name, q in cases.items():
        e = make_engine(ckpt)
        e.fake.leaf_every = 2
        if name == "min_tokens":
            e.model.bias[0] = 8.0  # the end token first almost everywhere
        o, _ = chat(e, {"messages": m, "max_tokens": 60, **q})
        P = FakeTok().encode(e.enc(m, "chat"))
        want = []
        while len(want) < 60:
            t = int(np.argmax(ref_proc(e.model.logits(P + want), want, P, q)))
            want.append(t)
            if t in FakeTok.eos_ids:
                break
        res.append((name, o == want, len(o)))
        if o != want:
            bad.append(name)
    say("procs.greedy_as_one_by_one", not bad, f"{res} (with drafts and leaves, against processing one token at a time)")
    q = {"temperature": 0.8, "seed": 4, "presence_penalty": 1.0, "min_p": 0.05, "logit_bias": {str(BASE + ord("x")): 2}}
    a = chat((lambda e: (setattr(e.fake, "leaf_every", 2), e)[1])(make_engine(ckpt)), {"messages": m, "max_tokens": 60, **q})[0]
    n0 = make_engine(ckpt)
    n0.fake.max_drafts, n0.fake.leaf_every = 0, 0
    b = chat(n0, {"messages": m, "max_tokens": 60, **q})[0]
    say("procs.sampled_drafts_do_not_change_it", a == b, f"sampled with presence_penalty, min_p, logit_bias: drafts vs one token a forward equal {a == b}")
    e = make_engine(ckpt)
    e.fake.leaf_every = 2
    plain = chat(e, {"messages": m, "max_tokens": 40})[0]
    neutral = chat(e, {"messages": m, "max_tokens": 40, "repetition_penalty": 1.0, "frequency_penalty": 0, "presence_penalty": 0,
                       "min_tokens": 0, "logit_bias": {}, "bad_words": []})
    say("procs.neutral_is_plain", neutral[0] == plain and e.last_choice is None and e.fake.full == 0, "neutral values: no Choice, no full logits")

    # a repeated text whose next token leads the runner-up by `margin`: presence 1.5 turns it (greedy) only when the margin is below 1.5;
    # frequency 1.0 when the count of it so far passes the margin (a margin of about 15 turns at the 16th repeat)
    class Margin(Model):
        def __init__(self, margin):
            super().__init__()
            self.margin = margin

        def logits(self, ctx):
            z = super().logits(ctx)
            i = len(ctx) - self.base
            if self.script is not None and 0 <= i < len(self.script):
                t = self.script[i]
                z[t] = -30.0
                z[t] = z.max() + self.margin
            return z

    def margin_run(margin, q, n=60):
        e = make_engine(ckpt, model=Margin(margin))
        e.fake.leaf_every = 2
        script(e, "banana " * 12)
        return chat(e, {"messages": m, "max_tokens": n, **q})[0]
    res = {mg: (margin_run(mg, {}), margin_run(mg, {"presence_penalty": 1.5}), margin_run(mg, {"frequency_penalty": 1.0})) for mg in (1.0, 3.0, 40.0)}
    say("procs.penalty_turns_by_margin", res[1.0][1] != res[1.0][0] and res[3.0][1] == res[3.0][0] and res[3.0][2] != res[3.0][0]
        and res[40.0][1] == res[40.0][0] == res[40.0][2],
        "presence 1.5: turns at margin 1, not at 3 or 40; frequency 1.0: turns at margin 3 once a token is out more than 3 times, not at 40 in 60 tokens")
    keep_apply = gen_opts.LogitProc.apply
    gen_opts.LogitProc.apply = lambda self, logits, out: logits.astype(np.float32, copy=True)  # a processor that does nothing
    try:
        caught("procs.penalty_not_applied", margin_run(1.0, {"presence_penalty": 1.5}) == res[1.0][0], "presence at margin 1 leaves the output as without")
    finally:
        gen_opts.LogitProc.apply = keep_apply
    codes = []
    h = Http(e)
    try:
        for q in ({"logit_bias": {"x": 1}}, {"logit_bias": {"5": 500}}, {"min_tokens": -1}, {"bad_words": "e"}, {"repetition_penalty": 0},
                  {"presence_penalty": 3}, {"temperature": 1, "min_p": 2}):
            codes.append(h.post("/v1/chat/completions", {"messages": m, **q})[0])
    finally:
        h.close()
    say("procs.bad_values_400", codes == [400] * 7, f"{codes}")
    keep = serve.Choice.processed
    serve.Choice.processed = lambda self, buf, pres, nx: keep(self, buf, [list(self.out)] * len(pres), nx)
    try:
        e = make_engine(ckpt)
        e.fake.leaf_every = 2
        o, _ = chat(e, {"messages": m, "max_tokens": 60, **cases["freq_pres"]})
        P = FakeTok().encode(e.enc(m, "chat"))
        want = []
        while len(want) < 60:
            want.append(int(np.argmax(ref_proc(e.model.logits(P + want), want, P, cases["freq_pres"]))))
            if want[-1] in FakeTok.eos_ids:
                break
        caught("procs.drafts_not_in_context", o != want, "each row processed with the output before the round only")
    finally:
        serve.Choice.processed = keep


# ---- thinking budget: after N reasoning tokens the thinking is closed and the answer generated
def check_budget(ckpt):
    import gen_opts
    import serve
    m = [{"role": "user", "content": "think briefly"}]
    TK = {"chat_template_kwargs": {"enable_thinking": True}}

    def run(script_text, **q):
        e = make_engine(ckpt)
        e.fake.leaf_every = 2
        script(e, script_text)
        return e, chat(e, {"messages": m, "max_tokens": 300, **TK, **q})
    long_r = "r" * 300
    e, (o, st) = run(long_r, thinking_budget=20)
    close = FakeTok().encode(gen_opts.think_close("</think>"))
    P = FakeTok().encode(e.enc(m, "thinking"))
    e.model.base = len(P) + 20 + len(close)  # the stand-in's script counts from the last prefill: the closing's end
    want = []
    while len(o[:20]) + len(close) + len(want) < 300:  # the answer after the closing, one token at a time
        t = int(np.argmax(e.model.logits(P + o[:20] + close + want)))
        want.append(t)
        if t in FakeTok.eos_ids:
            break
    msg = e.parse(o, "thinking")
    say("budget.closes", o[:20] == FakeTok().encode("r" * 20) and o[20:20 + len(close)] == close and o[20 + len(close):] == want
        and msg["reasoning_content"].startswith("r" * 20) and "</think>" not in msg["content"] and st["think_budget"]["closed"],
        f"20 reasoning tokens, the closing ({len(close)} tokens), an answer of {len(want)} tokens equal to one token at a time "
        f"{o[20 + len(close):] == want}; gen_tokens {st['gen_tokens']} = {len(o)}")
    _, (a, sa) = run("rr\n</think>\n\nShort.", thinking_budget=50)
    _, (b, _) = run("rr\n</think>\n\nShort.")
    _, (c, _) = (lambda e: (e, chat(e, {"messages": m, "max_tokens": 60, "thinking_budget": 5})))(make_engine(ckpt))
    _, (d, _) = (lambda e: (e, chat(e, {"messages": m, "max_tokens": 60})))(make_engine(ckpt))
    say("budget.unused_unchanged", a == b and "think_budget" not in sa and c == d,
        f"budget above the reasoning: equal {a == b}; budget in chat mode (no thinking): equal {c == d}")
    _, (o2, st2) = run(long_r, thinking_budget=20, max_tokens=22)
    say("budget.no_room", len(o2) == 20 and st2["think_budget"]["closed"] is False and not st2["eos"],
        f"max_tokens 22: {len(o2)} tokens, closed {st2['think_budget']['closed']}")
    codes = []
    h = Http(make_engine(ckpt))
    try:
        codes = [h.post("/v1/chat/completions", {"messages": m, "thinking_budget": v, **TK})[0] for v in (-1, "5", 1.5)]
    finally:
        h.close()
    say("budget.bad_values_400", codes == [400] * 3, f"{codes}")
    keep = serve.Engine.close_thinking
    serve.Engine.close_thinking = lambda self, sess, out, st, *a: (out, st)
    try:
        _, (o3, _) = run(long_r, thinking_budget=20)
        caught("budget.not_closed", o3 != o, f"the turn stopped at the budget and nothing after it ({len(o3)} tokens)")
    finally:
        serve.Engine.close_thinking = keep


# ---- a reply cut inside its thinking: the same split streamed or not; each model's format
DS_STANDIN = '''"""A stand-in for DeepSeek-V4.1's encoding/encoding.py (the checkpoint's own; not on this machine): its names, a prompt that
opens (thinking) or closes (chat) the thinking block, and a parse that splits at the end of thinking."""
eos_token, thinking_end_token, dsml_token, tool_calls_block_name = "<|end_of_sentence|>", "</think>", "|DSML|", "function_calls"
REASONING_EFFORT_MAPPINGS = {"low": 50, "high": 75, "max": 100}


def encode_messages(msgs, thinking_mode="chat", reasoning_effort=None):
    return "".join(f"<|User|>{m['content']}" for m in msgs) + "<|Assistant|>" + ("<think>" if thinking_mode.startswith("thinking") else "</think>")


def parse_message_from_completion_text(text, thinking_mode):
    text = text.removesuffix(eos_token)
    r, sep, c = text.partition(thinking_end_token)
    return {"role": "assistant", "content": c if sep else text, "reasoning_content": r if sep else "", "tool_calls": []}
'''


def check_think_cut(ckpt):
    m = [{"role": "user", "content": "think briefly"}]
    TK = {"chat_template_kwargs": {"enable_thinking": True}}
    thought = "hmm, let me work this out step by step"

    def both(req, text):
        """(message, the stream's reasoning and content joined) of one request on a new engine scripted to say text."""
        e = make_engine(ckpt)
        h = Http(e)
        try:
            script(e, text)
            c1, r1 = h.post("/v1/chat/completions", req)
            script(e, text)
            c2, ev, _ = h.stream(req)
        finally:
            h.close()
        deltas = [x["choices"][0]["delta"] for x in ev if isinstance(x, dict) and x.get("choices")]
        joined = {k: "".join(d.get(k) or "" for d in deltas) for k in ("reasoning_content", "content")}
        return c1, c2, r1["choices"][0]["message"], joined

    c1, c2, msg, st = both({"messages": m, "max_tokens": 12, **TK}, thought + "\n</think>\n\nThe answer.")
    say("think_cut.split_as_stream", c1 == c2 == 200 and msg["content"] == "" == st["content"] and msg["reasoning_content"] == thought[:12]
        and st["reasoning_content"] == msg["reasoning_content"],
        f"max_tokens 12 inside the thinking: non-stream reasoning {msg['reasoning_content']!r}, content {msg['content']!r}; "
        f"stream reasoning {st['reasoning_content']!r}, content {st['content']!r}")
    c1, c2, msg, st = both({"messages": m, "max_tokens": 300, **TK}, thought + "\n</think>\n\nThe answer.")
    say("think_cut.closed_unchanged", msg["reasoning_content"] == thought and msg["content"] == "The answer." and st["content"].strip() == "The answer."
        and st["reasoning_content"].strip() == thought, f"closed thinking: {msg['reasoning_content']!r} / {msg['content']!r}")
    c1, c2, msg, st = both({"messages": m, "max_tokens": 12}, "Plain answer, no thinking at all.")
    say("think_cut.chat_unchanged", msg["content"] == "Plain answer" and msg.get("reasoning_content") in (None, "") and st["content"] == "Plain answer"
        and not st["reasoning_content"], f"chat mode cut: {msg['content']!r}, stream {st['content']!r}")
    # each model's format: a reply cut inside the thinking is all reasoning; a closed one splits; chat mode is all content
    work = tempfile.mkdtemp(prefix="stbl-test-think-")
    fmts = {"qwen4_exp": ckpt}
    for t in ("glm5_next", "hy_v4_flash", "deepseek_v41"):
        d = os.path.join(work, t)
        os.makedirs(os.path.join(d, "encoding"))
        json.dump({"model_type": t}, open(os.path.join(d, "config.json"), "w"))
        if t == "deepseek_v41":
            open(os.path.join(d, "encoding", "encoding.py"), "w").write(DS_STANDIN)
        fmts[t] = d
    tok = FakeTok()
    for t, d in fmts.items():
        e = make_engine(d)
        end = e.E.thinking_end
        cut = e.parse(tok.encode(thought), "thinking")
        whole = e.parse(tok.encode(thought + end + "The answer."), "thinking")
        chat_m = e.parse(tok.encode("The answer."), "chat")
        say(f"think_cut.parse_{t}", cut["reasoning_content"] == thought and cut["content"] == "" and whole["reasoning_content"] == thought
            and whole["content"] == "The answer." and chat_m["content"] == "The answer." and not chat_m["reasoning_content"],
            f"cut {cut['reasoning_content'][:20]!r} / {cut['content']!r}; closed {whole['content']!r}; chat {chat_m['content']!r}")
    e = make_engine(ckpt)
    cut = e.E.parse(thought + e.E.eos_token, "thinking")  # counter-example: the model's parse alone, as serve took it before the rule
    caught("think_cut.not_moved", cut["reasoning_content"] != thought, f"the model's parse alone: content {cut['content'][:20]!r}")


# ---- stop strings count in the answer alone: not in the reasoning, the line breaks before the answer, or a tool call
class Pieces:
    """A tokenizer whose tokens are given strings (ids: their numbers)."""

    eos_ids = frozenset()

    def __init__(self, pieces):
        self.pieces, self.read = pieces, 0  # read: the tokens decoded in all

    def decode(self, ids):
        self.read += len(ids)
        return "".join(self.pieces[t] for t in ids)


class BytePieces(Pieces):
    """Pieces whose tokens are bytes: a character may take several."""

    def decode(self, ids):
        self.read += len(ids)
        return b"".join(self.pieces[t] for t in ids).decode("utf-8", "replace")


class PartTok(FakeTok):
    """FakeTok with a character written in two tokens (\\x01, \\x02) and a token of several characters (\\x03)."""

    def decode(self, ids):
        return super().decode(ids).replace("\x01\x02", "\U0001f600").replace("\x01", "\ufffd").replace("\x03", "One.\n\nTwo")


def stop_cut(pieces, stops, after):
    """The definition, token by token and in it character by character: how many tokens are kept (through the first one that
    completes a stop string in what follows the thinking, as far as it is written), that stop string (of two complete at one
    character, the first in the list) and the text before it; or None."""
    t = (BytePieces if isinstance(pieces[0], bytes) else Pieces)(pieces)
    for k in range(1, len(pieces) + 1):
        text = t.decode(range(k)).rstrip("\ufffd")
        if after:
            m = re.search(after if isinstance(after, re.Pattern) else re.escape(after), text)
            if not m:
                continue
            text = text[m.end():]
        at = 0
        while after is not None and text[at:at + 1] == "\n":
            at += 1
        for c in range(at + 1, len(text) + 1):
            for s in stops:
                if text.endswith(s, at, c):
                    return k, s, text[:c - len(s)]
    return None


def check_stop_think(ckpt):
    import serve
    TK = {"chat_template_kwargs": {"enable_thinking": True}}
    m = [{"role": "user", "content": "think, then answer"}]

    def ask(api, req, text, stream):
        """(reasoning, content, finish, what stopped it) of one request on a new engine scripted to say text."""
        e = make_engine(ckpt)
        e.fake.leaf_every, e.tok = 2, PartTok()
        h = Http(e)
        req = dict(req)
        think = TK if req.pop("think", True) else {}
        try:
            script(e, text)
            if api == "chat":
                req = {"messages": m, **think, **req}
                if not stream:
                    c = h.post("/v1/chat/completions", req)[1]["choices"][0]
                    return c["message"].get("reasoning_content") or "", c["message"]["content"], c["finish_reason"], c["stop_reason"]
                ch = [x["choices"][0] for x in h.stream(req)[1] if isinstance(x, dict) and x.get("choices")]
                return (*("".join(c["delta"].get(k) or "" for c in ch) for k in ("reasoning_content", "content")), ch[-1]["finish_reason"], ch[-1]["stop_reason"])
            if api == "messages":
                req = {"messages": m, "thinking": {"type": "enabled", "budget_tokens": 4000} if think else {"type": "disabled"}, "stop_sequences": req["stop"], "max_tokens": req["max_tokens"]}
                r = h.post("/v1/messages", {**req, "stream": stream}, raw=stream)[1]
                if stream:
                    ev = [d for _, d in sse_events(r)]
                    ds = [d["delta"] for d in ev if d["type"] == "content_block_delta"]
                    parts, r = ["".join(d.get(k, "") for d in ds) for k in ("thinking", "text")], next(d["delta"] for d in ev if d["type"] == "message_delta")
                else:
                    parts = ["".join(b.get(k, "") for b in r["content"]) for k in ("thinking", "text")]
                return (*parts, {"stop_sequence": "stop", "end_turn": "stop", "max_tokens": "length"}[r["stop_reason"]], r["stop_sequence"])
            req = {"input": "think, then answer", "stop": req["stop"], "max_output_tokens": req["max_tokens"], **think, "stream": stream}
            r = h.post("/v1/responses", req, raw=stream)[1]
            ev = [d for _, d in sse_events(r)] if stream else None
            r = ev[-1]["response"] if stream else r
            parts = ["".join(c["text"] for it in r["output"] if it["type"] == t for c in it["content"]) for t in ("reasoning", "message")]
            if stream and parts != ["".join(d["delta"] for d in ev if d["type"] == f"response.{t}.delta") for t in ("reasoning_text", "output_text")]:
                return ("the deltas are not the items",)
            return (*parts, "stop" if r["status"] == "completed" else "length", None)
        finally:
            h.close()

    def differ(cases, apis=("chat", "messages", "responses")):
        bad = []
        for name, (req, text, want) in cases.items():
            for api in apis:
                for stream in (False, True):
                    got = run(lambda: ask(api, req, text, stream))
                    if (got[:3] if api == "responses" else got) != (want[:3] if api == "responses" else want):
                        bad.append((name, api, stream, got))
        return bad
    NN, L = "\n\n", 200
    cases = {
        "blank_line": ({"stop": [NN], "max_tokens": L}, "plan a\n\nplan b\n</think>\n\nOne.\n\nTwo.", ("plan a\n\nplan b", "One.", "stop", NN)),
        "word_in_both": ({"stop": ["END"], "max_tokens": L}, "to the END then\n</think>\n\nOne END two", ("to the END then", "One ", "stop", "END")),
        "in_the_reasoning_only": ({"stop": ["END"], "max_tokens": L}, "to the END then\n</think>\n\nOne two", ("to the END then", "One two", "stop", None)),
        "across_the_border": ({"stop": ["\n\nOne", "\n</think>"], "max_tokens": L}, "plan\n</think>\n\nOne two", ("plan", "One two", "stop", None)),
        "a_space_counts": ({"stop": [" "], "max_tokens": L}, "plan it\n</think>\n\n One two", ("plan it", "", "stop", " ")),
        "more_line_breaks": ({"stop": [NN], "max_tokens": L}, "plan\n</think>\n\n\n\n One\n\ntwo", ("plan", "\n\n One", "stop", NN)),
        "at_the_first_character": ({"stop": ["One"], "max_tokens": L}, "plan\n</think>\n\nOne two", ("plan", "", "stop", "One")),
        "cut_in_the_reasoning": ({"stop": ["END"], "max_tokens": 12}, "to the END then\n</think>\n\nOne", ("to the END t", "", "length", None)),
    }
    # an answer that starts with a line break, two, a space; a stop string of one and of two; with thinking and without
    for start in ("\n", NN, " "):
        for s in ("\n", NN):
            kept = (start + "One\nTwo\n\nThree").partition("One")
            kept = kept[0] + "One" + kept[2][:kept[2].index(s)]
            cases[f"starts_{start!r}_stop_{s!r}"] = ({"stop": [s], "max_tokens": L}, "plan\n</think>" + start + "One\nTwo\n\nThree", ("plan", kept.removeprefix(NN), "stop", s))
            cases[f"starts_{start!r}_stop_{s!r}_no_thinking"] = ({"stop": [s], "max_tokens": L, "think": False}, start + "One\nTwo\n\nThree", ("", kept, "stop", s))
    bad = differ(cases)
    say("stop_think.three_apis", not bad, f"{len(cases)} cases, chat, messages, responses, streamed or not; differ: {bad[:2]}")
    # the end token's own characters: a stop string that is they, or a part, or reaches into them, changes nothing
    # an end token given as a stop token changes nothing in a reply, streamed or not, on each API
    def replies(ids):
        got, e = {}, make_engine(ckpt)
        e.fake.leaf_every = 2
        h = Http(e)
        try:
            for think, tail in [(a, b) for a in (True, False) for b in (".", "<", "\n", NN)]:
                for path, body in (("/v1/chat/completions", {"messages": m, **(TK if think else {})}),
                                   ("/v1/messages", {"messages": m, "thinking": {"type": "enabled", "budget_tokens": 4000} if think else {"type": "disabled"}}),
                                   ("/v1/responses", {"input": "think, then answer", **(TK if think else {})}), ("/v1/completions", {"prompt": "abc"})):
                    for stream in (False, True):
                        script(e, ("plan\n</think>\n\n" if think else "") + "One" + tail)
                        raw = h.post(path, {**body, "max_output_tokens" if "responses" in path else "max_tokens": L, "stream": stream,
                                            **({"stop_token_ids": ids} if ids else {})}, raw=True)[1]
                        # without the times, the ids and the request itself
                        raw = re.sub(r'"(stbl|usage)": \{[^{}]*(\{[^{}]*\}[^{}]*)*\}|"(id|item_id|response_id|conversation_id)": "[^"]*"|"(created|created_at|completed_at)": [0-9.]+|"stop_token_ids": \[[^]]*\]', "", raw)
                        got[think, tail, path, stream] = raw
        finally:
            h.close()
        return got
    plain = replies(None)
    bad = [k for ids in ([EOS], [2, EOS]) for k, v in replies(ids).items() if v != plain[k]]
    say("stop_think.end_token_as_a_stop_token_apis", not bad and all("One" in v for (*_, stream), v in plain.items() if not stream), f"{len(plain)} replies, four paths, streamed or not; differ: {bad[:3]}")
    ends = {}
    for s in ("<|im_end|>", "end", "<", "two<|"):
        ends[f"thinking_{s}"] = ({"stop": [s], "max_tokens": L}, "plan\n</think>\n\nOne two", ("plan", "One two", "stop", None))
        ends[f"no_thinking_{s}"] = ({"stop": [s], "max_tokens": L, "think": False}, "One two", ("", "One two", "stop", None))
    bad = differ(ends)

    def completed(**stop):
        e = make_engine(ckpt)
        h = Http(e)
        try:
            script(e, "One two")
            return h.post("/v1/completions", {"prompt": "abc", "max_tokens": L, **stop})[1]["choices"][0]["text"]
        finally:
            h.close()
    texts = [completed(), *(completed(stop=[s]) for s in ("<|im_end|>", "end", "<"))]
    say("stop_think.end_token", not bad and texts == ["One two"] * 4, f"{len(ends)} cases, the three APIs, streamed or not; differ: {bad[:2]}; /v1/completions {texts}")
    of = serve.Stopper.__dict__["of"]

    def counted(*a):
        s = of.__func__(*a)
        s.ends = frozenset()
        return s
    serve.Stopper.of = staticmethod(counted)
    try:
        bad = differ(ends, ("chat",))
        caught("stop_think.counted_in_the_end_token", len(bad) >= 6, f"{len(bad)} differ: {bad[:1]}")
    finally:
        serve.Stopper.of = of
    # a character of two tokens; the start of a stop string that ends in line breaks (a tool call begins with some); two stop strings
    # complete in one token: the one complete first, of two complete at the same character the first in the list
    E_, P = "\U0001f600", "plan\n</think>\n\n"
    rest = {
        "split": ({"stop": [E_], "max_tokens": L}, P + "It is \x01\x02 here", ("plan", "It is ", "stop", E_)),
        "split_first": ({"stop": [E_], "max_tokens": L}, P + "\x01\x02 here", ("plan", "", "stop", E_)),
        "split_after_a_letter": ({"stop": ["e" + E_], "max_tokens": L}, P + "One\x01\x02 two", ("plan", "On", "stop", "e" + E_)),
        "split_many": ({"stop": [E_ * 40], "max_tokens": L}, P + "One" + "\x01\x02" * 41, ("plan", "One", "stop", E_ * 40)),
        "split_not_asked": ({"stop": ["zz"], "max_tokens": L}, P + "It is \x01\x02 here", ("plan", f"It is {E_} here", "stop", None)),
        "split_cut": ({"stop": [E_], "max_tokens": len("plan") + 4 + 3}, P + "It\x01\x02", ("plan", "It\ufffd", "length", None)),
        "line_breaks_at_its_end": ({"stop": ["END" + NN], "max_tokens": L}, P + "It is END\n\nmore", ("plan", "It is ", "stop", "END" + NN)),
        "as_far_as_a_line_break": ({"stop": ["END" + NN], "max_tokens": L}, P + "It is END\nmore", ("plan", "It is END\nmore", "stop", None)),
        "one_token_the_later_listed_first": ({"stop": [NN, "."], "max_tokens": L}, P + "a \x03", ("plan", "a One", "stop", ".")),
        "one_token_one_in_the_other": ({"stop": ["One.", "ne"], "max_tokens": L}, P + "a \x03", ("plan", "a O", "stop", "ne")),
        "one_token_same_end": ({"stop": [".", "One."], "max_tokens": L}, P + "a \x03", ("plan", "a One", "stop", ".")),
        "one_token_same_end_turned": ({"stop": ["One.", "."], "max_tokens": L}, P + "a \x03", ("plan", "a ", "stop", "One.")),
    }
    rest.update({k + "_no_thinking": ({**q, "think": False, **({"max_tokens": 3} if k == "split_cut" else {})}, t[len(P):], ("", *w[1:])) for k, (q, t, w) in rest.items()})
    bad = differ(rest)
    say("stop_think.first_complete", not bad, f"{len(rest)} cases, the three APIs, streamed or not; differ: {bad[:2]}")

    def completions():
        bad, e = [], make_engine(ckpt)
        e.fake.leaf_every, e.tok = 2, PartTok()
        h = Http(e)
        try:
            for k, (q, t, w) in rest.items():
                for stream in (False, True) if "think" in q else ():
                    script(e, t)
                    c, x = h.post("/v1/completions", {"prompt": "abc", "max_tokens": q["max_tokens"], "stop": q["stop"], "stream": stream}, raw=stream)
                    xs = [json.loads(b[6:])["choices"][0] for b in x.split("\n\n") if b.startswith("data: {")] if stream else x["choices"]
                    got = "".join(c["text"] for c in xs), xs[-1]["finish_reason"]
                    if got != w[1:3]:
                        bad.append((k, stream, got))
        finally:
            h.close()
        return bad
    bad = completions()
    say("stop_think.first_complete_completions", not bad, f"/v1/completions, streamed or not; differ: {bad[:2]}")
    real, back = serve.first_stop, serve.held_back

    def turned(name, attr, put, want, fn=None):
        fn = fn or (lambda: differ({k: rest[k] for k in want}, ("chat",)))
        keep_ = getattr(serve, attr)
        setattr(serve, attr, put)
        try:
            got = fn()
            caught("stop_think." + name, want <= {b[0] for b in got}, f"{len(got)} differ: {got[:1]}")
        finally:
            setattr(serve, attr, keep_)
    turned("first_in_the_list", "first_stop", lambda text, strings, at, end=None, done=0: next((x for s in strings if (x := real(text, [s], at, end, done))), None),
           {"one_token_the_later_listed_first", "one_token_one_in_the_other"})
    turned("the_earliest_start", "first_stop", lambda *a: min((x for s in a[1] if (x := real(a[0], [s], *a[2:]))), default=None),
           {"one_token_same_end"})
    turned("an_unfinished_character_counts", "first_stop", lambda text, strings, at, end=None, done=0: real(text, strings, at, end, done + 1), {"split", "split_first"})
    turned("the_first_start_held", "held_back", lambda text, strings, at=0: text.rstrip("\ufffd"), {"line_breaks_at_its_end"})
    turned("the_first_start_held_completions", "held_back", lambda text, strings, at=0: text.rstrip("\ufffd"), {"line_breaks_at_its_end_no_thinking"}, completions)
    turned("held_to_an_unfinished_character", "held_back", lambda text, strings, at=0: text.rstrip("\ufffd") if text.endswith("\ufffd") else back(text, strings, at), {"split_many"})
    real_init = serve.Stopper.__init__

    def by_characters(self, *a, **k):
        real_init(self, *a, **k)
        self.window = max(map(len, self.strings), default=0) + 8
    serve.Stopper.__init__ = by_characters
    try:
        bad = differ({"split_many": rest["split_many"]}, ("chat",))
        caught("stop_think.window_in_characters", bool(bad), f"{bad[:1]}")
    finally:
        serve.Stopper.__init__ = real_init
    first = {"blank_line": cases["blank_line"]}
    keep = {k: serve.Engine.__dict__[k] for k in ("stops_after", "parse")} | {"answer_at": serve.answer_at, "init": serve.Streamer.__init__}

    def broken(name, put, which=first):
        put()
        try:
            got = differ(which, ("chat",))
            caught("stop_think." + name, bool(got), f"{got[:1]}")
        finally:
            serve.Engine.stops_after, serve.Engine.parse, serve.answer_at, serve.Streamer.__init__ = (keep[k] for k in ("stops_after", "parse", "answer_at", "init"))

    def held_in_both(self, *a, **k):
        keep["init"](self, *a, **k)
        self.after = None
    broken("counted_in_the_reasoning", lambda: setattr(serve.Engine, "stops_after", lambda self, req, think: None))
    broken("text_cut_at_the_first", lambda: setattr(serve.Engine, "parse", lambda self, out, think, tools=None, calls=True, stop=None, after=None: keep["parse"](self, out, think, tools, calls, stop)))
    broken("stream_held_in_the_reasoning", lambda: setattr(serve.Streamer, "__init__", held_in_both))
    broken("line_breaks_not_skipped", lambda: setattr(serve, "answer_at", lambda text, after: 0 if not after else text.find(after) + len(after) if after in text else len(text)))
    # a tool call: a stop string counts in it as in the answer, with thinking or without, called by the model or forced
    call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>"
    named = {"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}
    plan = "plan\n</think>\n\n"
    tools_cases = {
        "in_the_arguments": (dict(stop=["Rome"], **TK), plan + call, "Rome"), "no_thinking": (dict(stop=["Rome"]), call, "Rome"),
        "a_line_break": (dict(stop=["Rome", "\n"], **TK), plan + call, "\n"), "its_tag": (dict(stop=["Rome", "<func"], **TK), plan + "Look.\n\n" + call, "<func"),
        "named": (dict(stop=["Rome"], **named), '{"city": "Rome"}', "Rome"),
        "required": (dict(stop=["Rome"], tool_choice="required"), '[{"name": "get_weather", "parameters": {"city": "Rome"}}]', "Rome"),
        "named_thinking": (dict(stop=["Rome", "plan"], **named, **TK), plan + '{"city": "Rome"}', "Rome"),
        "none": (dict(stop=["Rome"], tool_choice="none", **TK), plan + call, "Rome"),
        "before_the_call": (dict(stop=[NN], **TK), plan + "Look.\n\n" + call, NN),
        "after_the_call": (dict(stop=["END"], **TK), plan + call + "\nEND it", "END"),
        "not_there": (dict(stop=["Oslo"], **TK), plan + call, None)}

    def called(req, text, stream):
        e = make_engine(ckpt)
        e.fake.leaf_every = 2
        h = Http(e)
        try:
            script(e, text)
            req = {"messages": m, "tools": TOOLS, "max_tokens": L, **req}
            if stream:
                ch = [x["choices"][0] for x in h.stream(req)[1] if isinstance(x, dict) and x.get("choices")]
                calls = {}
                for c in ch:
                    for d in c["delta"].get("tool_calls") or []:
                        f = calls.setdefault(d["index"], ["", ""])
                        f[0] += d["function"].get("name") or ""
                        f[1] += d["function"].get("arguments") or ""
                return "".join(c["delta"].get("content") or "" for c in ch) or None, [(n, json.loads(a)) for n, a in calls.values()], ch[-1]["finish_reason"], ch[-1]["stop_reason"]
            c = h.post("/v1/chat/completions", req)[1]["choices"][0]
            calls = [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in c["message"].get("tool_calls") or []]
            return c["message"]["content"] or None, calls, c["finish_reason"], c["stop_reason"]
        finally:
            h.close()

    def tools_bad():
        got = {(k, s): run(lambda: called(req, text, s)) for k, (req, text, _) in tools_cases.items() for s in (False, True)}
        return [(k, g) for k, g in got.items() if g[3:] != tools_cases[k[0]][2:]]
    bad = tools_bad()
    say("stop_think.tool_calls", not bad, f"{len(tools_cases)} cases, streamed or not; differ: {bad[:2]}")
    real = serve.Stopper.cut

    def not_in_a_call(self, out, new):  # counter-example: no stop string counts from the opening of a call on
        seen = self.tok.decode(out + new).partition("</think>")[2] or self.tok.decode(out + new)
        return None if "<tool_call>" in seen or '"' in seen else real(self, out, new)
    serve.Stopper.cut = not_in_a_call
    try:
        bad = tools_bad()
        caught("stop_think.not_counted_in_a_call", {k for (k, _), _ in bad} >= {"in_the_arguments", "no_thinking", "its_tag", "named", "required"}, f"{len(bad)} differ: {bad[:1]}")
    finally:
        serve.Stopper.cut = real
    # what does not change: a stop token counts everywhere; the output without a stop string is the one with a stop string that
    # does not come
    e = make_engine(ckpt)
    e.fake.leaf_every = 2

    def ids(text, **req):
        script(e, text)
        out, st = chat(e, {"messages": m, "max_tokens": L, **req})
        return FakeTok().decode(out), st["stop_reason"]
    rows = {"stop_token": (ids("a! b</think>c", stop_token_ids=[BASE + ord("!")], stop="b", **TK), ("a!", BASE + ord("!"))),
            "stop_token_in_a_call": (ids(plan + call, stop_token_ids=[BASE + ord("R")], tools=TOOLS, **TK), ((plan + call)[:len(plan) + call.index("R") + 1], BASE + ord("R"))),
            "no_stop": (ids(cases["blank_line"][1], **TK), ids(cases["blank_line"][1], stop="zzz", **TK))}
    say("stop_think.others_unchanged", all(a == b for a, b in rows.values()), f"{[(k, a) for k, (a, b) in rows.items() if a != b] or list(rows)}")
    # the thinking ended for the model (thinking_budget): the second turn's output is the answer
    said = NN + "ab" + NN + "cd"  # (the script starts over after the closing)

    def budget():
        script(e, said)
        out, st = chat(e, {"messages": m, "max_tokens": L, "thinking_budget": 5, "stop": NN, **TK})
        msg = e.parse(out, "thinking", stop=st["stop_reason"], after="</think>")
        return msg["reasoning_content"][:5], msg["content"].strip(), st["stop_reason"], out[-6:] == FakeTok().encode(NN + "ab" + NN)
    got = budget()
    say("stop_think.after_the_budget", got == (said[:5], "ab", NN, True), f"{got}")
    real = serve.Stopper.answer
    serve.Stopper.answer = lambda self: None
    try:
        got = budget()
        caught("stop_think.budget_waits_for_the_end", got[1:3] != ("ab", NN), f"{got}")
    finally:
        serve.Stopper.answer = real
    # the reply that goes on with the last message: its thinking is closed in the prompt, a stop string counts at once
    go = m + [{"role": "assistant", "content": "One", "reasoning_content": "plan"}]
    script(e, NN + "Two")
    out, st = chat(e, {"messages": go, "max_tokens": L, "continue_final_message": True, "stop": NN, **TK})
    say("stop_think.continued_message", FakeTok().decode(out) == NN and st["stop_reason"] == NN, f"{FakeTok().decode(out)!r}, stopped by {st['stop_reason']!r}")
    # the next turn of a conversation stopped in its answer goes on as a new engine's would
    e2 = held_engine(ckpt)
    script(e2, cases["blank_line"][1])
    r1 = {"messages": [SYS, *m], "max_tokens": L, "stop": NN, **TK}
    out, st = e2.chat(r1, "conv", None)
    msg = e2.parse(out, "thinking", stop=st["stop_reason"], after="</think>")
    script(e2, None)
    r2 = {"messages": r1["messages"] + [{"role": "assistant", "content": msg["content"], "reasoning_content": msg["reasoning_content"]}, {"role": "user", "content": "more"}],
          "max_tokens": 20, **TK}
    out, st, held, _ = held_turn(e2, r2, "conv")
    f = held_engine(ckpt, prefix_min=10 ** 6)
    fo, _, fheld, _ = held_turn(f, r2, "new")
    say("stop_think.next_turn", msg["content"] == "One." and st["how"].startswith("resumed") and out == fo and held == fheld, f"{st['how']}, as a new engine {out == fo and held == fheld}")
    # each model's format: the text cut and streamed in the same place (one character a token: the end of the thinking is many)
    work, fmts = tempfile.mkdtemp(prefix="stbl-test-stop-"), {"qwen4_exp": ckpt}
    for t in ("qwen4_moe", "glm5_next", "hy_v4_flash", "deepseek_v41"):
        fmts[t] = os.path.join(work, t)
        os.makedirs(os.path.join(fmts[t], "encoding"))
        json.dump({"model_type": t}, open(os.path.join(fmts[t], "config.json"), "w"))
        if t == "deepseek_v41":
            open(os.path.join(fmts[t], "encoding", "encoding.py"), "w").write(DS_STANDIN)
    tok, engs = FakeTok(), {t: make_engine(d) for t, d in fmts.items()}

    own = ()  # the modes in which text's special strings are one token each

    def said(e, text, stops, mode="thinking", whole=False):
        """(the output kept, the message, the stream's parts) of text, three tokens a round; whole: with what the stream held back."""
        out, end = tok.encode(text) if mode in own else [BASE + ord(c) for c in text], e.stops_after({}, mode)
        s, sm = (serve.Stopper(tok, stops, [], end) for _ in range(2))
        sm, got, kept = serve.Streamer(e, mode, None, True, sm, edges=True), {"reasoning_content": "", "content": ""}, 0
        while kept < len(out) and s.hit is None:
            q = s.cut(out[:kept], out[kept:kept + 3])
            kept += q or 3
            for k, v in sm.deltas(out[:kept]):
                if k in got:
                    got[k] += v
        kept = min(kept, len(out))
        for k, v in sm.deltas(out[:kept], final=True) if whole else ():
            if k in got:
                got[k] += v
        return tok.decode(out[:kept]), e.parse(out[:kept], mode, stop=s.hit, after=end), got

    def formats():
        rows = {}
        for t, e in engs.items():
            text = "a\n\nb\n" + e.E.thinking_end + "\n\nOne.\n\nTwo."
            kept, msg, got = said(e, text, [NN])
            _, m0, g0 = said(e, text, [])
            alone = e.E.parse(text + e.E.eos_token, "thinking")  # the model's own parse: its line breaks stay as they are
            rows[t] = kept.endswith("One." + NN) and [x[k].strip() for x in (msg, got) for k in got] == ["a\n\nb", "One."] * 2 \
                and m0["content"] == alone["content"] and g0["content"].strip() == alone["content"].strip() and alone["content"].startswith(msg["content"])
        return rows
    rows = formats()
    say("stop_think.each_format", all(rows.values()), f"{rows}")
    keep_parse = serve.Engine.parse
    serve.Engine.parse = lambda self, *a, **k: (lambda x: {**x, "content": x["content"].lstrip("\n")})(keep_parse(self, *a, **k))
    try:
        rows = formats()
        caught("stop_think.line_breaks_taken_off_the_text", not all(rows.values()), f"{rows}")
    finally:
        serve.Engine.parse = keep_parse
    # a model that opens its answer with a marker of its own (Inkling 2 Small): from that on, also where it answers without thinking
    import model_registry
    d = os.path.join(work, "inkling2")
    os.makedirs(d)
    json.dump({"model_type": "inkling2"}, open(os.path.join(d, "config.json"), "w"))
    ik, module = model_registry._module("inkling2", "chat"), model_registry._module
    ik.encoder_of = lambda path: None  # (its prompts are not used here)
    model_registry._module = lambda t, name: ik if (t, name) == ("inkling2", "chat") else module(t, name)
    try:
        e = make_engine(d)
    finally:
        model_registry._module = module
    M, X, K, Z = ik.MESSAGE_MODEL, ik.CONTENT_TEXT, ik.CONTENT_THINKING, ik.END_MESSAGE
    texts = {("thinks", "thinking"): (M + K + "a\n\nb" + Z + M + X + "\n\nOne\n\nTwo" + Z, "a\n\nb"),
             ("answers_at_once", "thinking"): (M + X + "One\n\nTwo" + Z, ""), ("no_thinking", "chat"): (M + X + "\nOne\n\nTwo" + Z, "")}
    J = ik.CONTENT_INVOKE_TOOL_JSON
    call = M + "f" + J + '{"name": "f", "args": {"city": "Rome"}}' + Z
    rows, own = {}, ("thinking", "chat")
    with special_tokens([M, ik.END_SAMPLING, "<|endoftext|>", X, K, Z, J], (1, 2)):
        for (name, mode), (text, plan_) in texts.items():
            kept, msg, got = said(e, text, [NN], mode)
            rows[name] = kept.endswith("One" + NN) and [x[k].strip() for x in (msg, got) for k in got] == [plan_, "One"] * 2
        say("stop_think.own_marker", all(rows.values()), f"{rows}")
        # its stream has the text without the markers: an answer that ends as a stop string begins, or as a marker does before the stop
        # string, is whole; a stop string counts after a tool call and in one the model writes at once
        def ends():
            rows = {}
            for name, text, want in (("ended", M + X + "The E" + Z + ik.END_SAMPLING, "The E"), ("cut", M + X + "The E", "The E"),
                                     ("stopped", M + X + "The<END" + Z, "The<"), ("after_a_call", M + X + "One" + Z + call + M + X + "Two<END 3" + Z, "OneTwo<")):
                _, msg, got = said(e, text, ["END"], "chat", whole=True)
                rows[name] = msg["content"] == got["content"] == want
            return rows
        rows = ends()
        say("stop_think.own_marker_ends", all(rows.values()), f"{rows}")
        real_deltas = serve.Streamer.deltas

        serve.Streamer.deltas = lambda self, out, final=False: real_deltas(self, out)  # counter-example: what waits is never sent
        try:
            rows = ends()
            caught("stop_think.own_marker_end_not_seen", not rows["cut"], f"{rows}")
        finally:
            serve.Streamer.deltas = real_deltas
        at = [said(e, (M + K + "Rome" + Z if think else "") + call, ["Rome"], "thinking" if think else "chat")[0].endswith('"city": "Rome') for think in (True, False)]
        say("stop_think.own_marker_of_a_call", at == [True, True], f"{at}")
        opens, e.E.answer_open = e.E.answer_open, None  # counter-example: the end of the thinking alone
        kept, _, _ = said(e, texts["answers_at_once", "thinking"][0], [NN])
        caught("stop_think.own_marker_not_known", kept.endswith("Two" + Z), f"{kept[-30:]!r}")
    # Stopper against the definition: random texts, tokens and rounds (the end of the thinking within a token, across tokens, in one
    # round with the stop string)
    rng, bad, hits, one_round = np.random.default_rng(3), [], 0, 0
    faces = [b"\xf0\x9f", b"\x98\x80", b"\xf0\x9f\x98", b"\x80", b"\x80\n", "\U0001f600".encode()]
    for i in range(6000):
        pieces = [str(x) for x in rng.choice(["\n", "\n\n", " ", "a", "b", "ab", "a\n", "</think>", "</th", "ink>", ">\n\na", "b</think>\n", "\n b", "<t>", "\n\n<", "t>", "<"], 24)]
        if i >= 4000:  # characters over several tokens
            pieces = [faces[rng.integers(6)] if rng.random() < .4 else x.encode() for x in pieces]
        after = [None, "", "</think>", "</think>"][rng.integers(4)]
        stops = [str(x) for x in rng.choice(["\n\n", "ab", "a\nb", "\n", " ", "b\n\na", "<", *(["\U0001f600", "a\U0001f600", "\U0001f600\n"] if i >= 4000 else [])], 2)]
        t, s, kept, ended = (BytePieces if i >= 4000 else Pieces)(pieces), None, 0, None
        s = serve.Stopper(t, stops, [], after)
        while kept < len(pieces) and s.hit is None:
            new = list(range(kept, min(len(pieces), kept + int(rng.integers(1, 9)))))
            q = s.cut(list(range(kept)), new)
            before, kept = kept, kept + (q or len(new))
            ended = before if ended is None and after and after in t.decode(range(min(kept, len(pieces)))) else ended
            one_round += s.hit is not None and ended == before
        want = stop_cut(pieces, stops, after)
        hits += want is not None
        if (s.hit is None) != (want is None) or want is not None and (kept, s.hit) != want[:2]:
            bad.append((pieces, stops, after, kept, want))
    say("stop_think.as_defined", not bad and hits > 500 and one_round > 100, f"6000 random outputs, {hits} stopped, {one_round} in the round that ends the thinking; differ: {bad[:1]}")
    # the message and the stream of each format against the definition: random answers in random tokens, characters over several
    W = [x.encode() for x in ("\n", "\n\n", " ", "a", "END", "END\n", "One", ".", ".\n\n", "<", "\n<")] + faces
    faces_ = "\U0001f600"
    engs["inkling2"] = e
    e.E.answer_open = opens

    def play(e, pieces, mode, stops, ids=()):
        """(what stopped it, the tokens kept, the message, the stream's parts, its pieces) of an output given as pieces, the last the end token."""
        t = BytePieces(pieces)
        t.eos_ids = frozenset([len(pieces) - 1])
        keep_, after = (e.tok, e.eos, e.eos_ids), e.stops_after({}, mode)
        e.tok, e.eos, e.eos_ids = t, len(pieces) - 1, t.eos_ids
        try:
            s, sm = (serve.Stopper(t, stops, ids, after) for _ in range(2))
            sm, got, kept, ds = serve.Streamer(e, mode, None, True, sm, edges=True), {"reasoning_content": "", "content": ""}, 0, []
            while kept < len(pieces) and s.hit is None:
                new = list(range(kept, min(len(pieces), kept + (int(rng.integers(1, 6)) if stops else 2))))
                kept += s.cut(list(range(kept)), new) or len(new)
                ds.append(sm.deltas(list(range(kept))))
            out = list(range(kept))
            ds.append(sm.deltas(out, final=True))
            for k, v in sum(ds, []):
                got[k] += v
            return s.hit, kept, e.parse(out, mode, stop=s.hit, after=after), got, ds
        finally:
            e.tok, e.eos, e.eos_ids = keep_

    def written(name, mode, body):
        """body (pieces) as name's model writes it: what comes before it, what after."""
        e = engs[name]
        head = [M, X] if name == "inkling2" else [e.E.thinking_end, "\n\n"] if mode == "thinking" else []
        if head and mode == "thinking":
            head = ([M, K, "plan", Z] if name == "inkling2" else ["plan\n"]) + head
        return [x.encode() for x in head], ([Z.encode()] if name == "inkling2" else []) + [e.E.eos_token.encode()]
    # the end token given as a stop token changes nothing
    def end_ids():
        bad = []
        for name, e in engs.items():
            for mode in ("thinking", "chat"):
                for body in ([b"One", b"."], [b"One", b"<"], [b"One", b"\n"], [b"One", b"\n\n"], [b"One", b"\xf0\x9f"]):
                    head, end = written(name, mode, body)
                    pieces = head + body + end
                    plain, given = (play(e, pieces, mode, [], ids) for ids in ((), (len(pieces) - 1,)))
                    if plain != given:
                        bad.append((name, mode, body, plain[:4], given[:4]))
        return bad
    bad = end_ids()
    say("stop_think.end_token_as_a_stop_token", not bad, f"{len(engs)} formats, with thinking and without, 5 ends; differ: {len(bad)} {bad[:1]}")
    init = serve.Stopper.__init__

    def with_the_end(self, tok, strings, ids, *a):
        init(self, tok, strings, ids, *a)
        self.ids = frozenset(ids)
    serve.Stopper.__init__ = with_the_end
    try:
        bad = end_ids()
        caught("stop_think.end_token_counted_as_one", {b[0] for b in bad} == set(engs), f"{len(bad)} differ: {bad[:1]}")
    finally:
        serve.Stopper.__init__ = init
    bad, hits = [], 0
    for i in range(3000):
        name = list(engs)[i % len(engs)]
        e = engs[name]
        mode = ("thinking", "chat")[int(rng.integers(2))]
        stops = [str(x) for x in rng.choice(["END\n\n", "END", faces_, "\n" + faces_, "\n\n", ".", "\n", "<", "a" + faces_ + "\n"], int(rng.integers(1, 4)), replace=False)]
        if name == "inkling2" and "<" in stops:  # (a marker of its own begins with it)
            stops = [x for x in stops if x != "<"] or ["END"]
        body = [W[int(x)] for x in rng.integers(0, len(W), int(rng.integers(1, 16)))]
        head, end = written(name, mode, body)
        pieces = head + body + end
        hit, kept, msg, got, _ = play(e, pieces, mode, stops)
        want = stop_cut(head + body, stops, e.stops_after({}, mode))
        text = want[2] if want else b"".join(body).decode("utf-8", "replace")
        hits += want is not None
        if (hit, kept) != ((want[1], want[0]) if want else (None, len(pieces))) or not msg["content"].strip() == got["content"].strip() == text.strip() \
                or msg["reasoning_content"].strip() != got["reasoning_content"].strip():
            bad.append((name, mode, pieces, stops, hit, msg["content"], got, want))
    say("stop_think.each_format_as_defined", not bad and hits > 1000, f"3000 random answers, {len(engs)} formats, {hits} stopped; differ: {len(bad)} {bad[:1]}")
    t = Pieces(["word "] * 3000 + ["</think>"] + ["more "] * 1000)
    s = serve.Stopper(t, ["zz"], [], "</think>")
    for i in range(0, 4001, 4):
        s.cut(list(range(i)), list(range(i, min(4001, i + 4))))
    say("stop_think.cost", t.read < 4001 * 60, f"4,001 tokens of output, 4 a round: {t.read} tokens decoded")


# ---- the reasoning is text, whatever it says: a tool call, a tag or an end token written in it is none
DS_STRICT = DS_STANDIN[:DS_STANDIN.index("def parse_message")].replace("{m['content']}", "{m.get('tools') or ''}{m.get('content')}{m.get('tool_calls') or ''}") + """tool_call_tag_name, tool_parameter_tag_name, thinking_start_token = "invoke", "parameter", "<think>"


def _split_tool_name(name):
    return None, name


def parse_message_from_completion_text(text, thinking_mode):  # as strict as the checkpoint's: a marker out of its place raises
    import json, re
    assert text.endswith(eos_token)
    text, r, block = text[:-len(eos_token)], "", f"\\n\\n<{dsml_token}{tool_calls_block_name}"
    if thinking_mode == "thinking":
        r, sep, text = text.partition(thinking_end_token)
        assert sep and block not in r
    c, sep, calls = text.partition(block)
    assert not any(x in c or x in r for x in (eos_token, thinking_start_token, thinking_end_token, dsml_token))
    assert not sep or calls.endswith(f"</{dsml_token}{tool_calls_block_name}>")
    res = []
    for name, body in re.findall(r'<\\|DSML\\|invoke name="(.*?)">\\n((?:<\\|DSML\\|parameter .*?</\\|DSML\\|parameter>\\n)*)</\\|DSML\\|invoke>', calls, re.S):
        ps = re.findall(r'<\\|DSML\\|parameter name="(.*?)" string="(true|false)">(.*?)</\\|DSML\\|parameter>', body, re.S)
        res.append({"type": "function", "function": {"name": name, "arguments": json.dumps({k: v if s == "true" else json.loads(v) for k, s, v in ps})}})
    return {"role": "assistant", "content": c, "reasoning_content": r, "tool_calls": res}
"""
GLM_SPECIALS = ["<|system|>", "<|endoftext|>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
                "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"]


def written_calls(e, calls, quoted=False):
    """The text of calls [(name, arguments)] as e's model writes them after an answer; quoted: as its reasoning may (Inkling's: without
    the two markers that open and end a message, which are never text)."""
    t, js = e.E.model_type, lambda v: v if isinstance(v, str) else json.dumps(v)
    if t.startswith("qwen4"):
        return e.E.edges[2] + ("\n" * (t == "qwen4_exp")).join(f"<tool_call>\n<function={n}>\n" + "".join(f"<parameter={k}>\n{js(v)}\n</parameter>\n" for k, v in a.items()) + "</function>\n</tool_call>" for n, a in calls)
    if t == "deepseek_v41":
        E = e.E.tools.E
        d, block, inv, par = E.dsml_token, E.tool_calls_block_name, E.tool_call_tag_name, E.tool_parameter_tag_name
        return f"\n\n<{d}{block}>\n" + "\n".join(f'<{d}{inv} name="{n}">\n' + "".join(f'<{d}{par} name="{k}" string="{str(isinstance(v, str)).lower()}">{js(v)}</{d}{par}>\n' for k, v in a.items())
                                                 + f"</{d}{inv}>" for n, a in calls) + f"\n</{d}{block}>"
    C = e.E.tools.C
    if t == "inkling2":
        a, b = ("", "") if quoted else (C.MESSAGE_MODEL, C.END_MESSAGE)
        return "".join(a + n + C.CONTENT_INVOKE_TOOL_JSON + json.dumps({"name": n, "args": x}) + b for n, x in calls)
    one = "".join(C.TOOLCALL_BEGIN + n + "".join(C.ARGKEY_BEGIN + k + C.ARGKEY_END + C.ARGVALUE_BEGIN + js(v) + C.ARGVALUE_END for k, v in a.items()) + C.TOOLCALL_END for n, a in calls)
    return C.TOOLCALLS_BEGIN + one + C.TOOLCALLS_END if t == "hy_v4_flash" else one


def written_reply(e, reasoning, content="", calls=(), cut=False):
    """The tokens of a reply that thinks; cut: it ends within the reasoning, without its end token. The reasoning is one token a character
    (a marker in it is never the token), but the start of a tool call, which is one."""
    E, tok = e.E, e.tok
    op = E.tool_stops[0].strip()
    said = [t for x in reasoning.split(op) for t in tok.encode(op) + [BASE + ord(c) for c in x]][len(tok.encode(op)):]
    if E.model_type == "inkling2":
        C = E.tools.C
        return tok.encode(C.MESSAGE_MODEL + C.CONTENT_THINKING) + said + ([] if cut else tok.encode(C.END_MESSAGE + (C.MESSAGE_MODEL + C.CONTENT_TEXT + content + C.END_MESSAGE if content else "") + written_calls(e, calls)) + [e.eos])
    return said + ([] if cut else tok.encode(E.edges[0] + E.thinking_end + E.edges[1] + content + (written_calls(e, calls) if calls else "")) + [e.eos])


def quoting_cases(e):
    """{name: (reasoning, content, calls, cut)} of replies that write the format's own markers in their reasoning."""
    rome, oslo, city = ("get_weather", {"city": "Rome", "days": 3}), ("get_weather", {"city": "Oslo", "days": 1}), ("get_weather", {"city": "Rome"})
    w = lambda *c: written_calls(e, c, True)  # noqa: E731
    one, op = w(rome), e.E.tool_stops[0]
    begin = "<|content_thinking|>" if e.E.model_type == "inkling2" else e.E.thinking_end.replace("/", "")
    return {"tag": (f"The {op} tag wraps a call.", "Done.", (), False), "tag_last": (f"It is {op}", "Done.", (), False),
            "example": ("For example:" + one + "\nThat is the form.", "Done.", (), False), "example_cut": ("For example:" + one + "\n", "", (), True),
            "other_call": ("Draft:" + one + "\nNo, Oslo.", "Look.", (oslo,), False), "same_call": ("Draft:" + one + "\nYes.", "Look.", (rome,), False),
            "less": ("Draft:" + w(city) + "\nAnd days.", "Look.", (rome,), False), "other_tool": ("Never:" + w(("delete_all", {"city": "Rome"})) + "\nRight.", "Look.", (oslo,), False),
            "two": ("Draft:" + w(rome, oslo) + "\nOne is enough.", "Look.", (oslo,), False), "half": ("Draft:" + one[:one.index("Rome") + 4] + " ... no.", "Done.", (), False),
            "half_then_call": ("Draft:" + one[:one.index("days")] + " ... no.", "Look.", (rome,), False), "no_answer": ("Draft:" + one, "", (oslo,), False),
            "think_tag": (f"The {begin} tag.", "Look.", (oslo,), False), "end_token": (f"It writes {e.E.eos_token} at the end.", "Look.", (oslo,), False),
            "marker_name": (f"The {getattr(e.E.tools, 'E', None) and e.E.tools.E.dsml_token} word.", "Look.", (oslo,), False),
            **{f"ends_in_{x!r}": ("So a " + x, "Look.", (oslo,), False) for x in ("<", "</", op[:-1], e.E.eos_token[:4], "\n\n")}}


def reply_parts(e, out, tools=True, steps=(1,), calls_on=True):
    """((reasoning, content, calls) of the message of tokens out, the same of its stream, whether the stream's reasoning ended before its
    first other part): the stream reads steps tokens a round, in turn."""
    import serve
    tl = TOOLS if tools else None
    sm, got, args, order, k, j = serve.Streamer(e, "thinking", tl, calls_on, edges=True), {"reasoning_content": "", "content": ""}, [], [], 0, 0

    def take(ds):
        for a, b in ds:
            order.append(a)
            if a == "tool_calls":
                args.append((b["function"]["name"], b["function"]["arguments"]))
            else:
                got[a] += b
    while k < len(out):
        k, j = min(len(out), k + steps[j % len(steps)]), j + 1
        take(sm.deltas(out[:k]))
    take(sm.deltas(out, final=True))
    msg = e.parse(out, "thinking", tl, calls_on)
    first = next((i for i, x in enumerate(order) if x != "reasoning_content"), len(order))
    calls = lambda rows: [(n, json.loads(a)) for n, a in rows]  # noqa: E731
    return ((msg["reasoning_content"], msg["content"], calls((c["function"]["name"], c["function"]["arguments"]) for c in msg["tool_calls"])),
            (got["reasoning_content"], got["content"], calls(args)), "reasoning_content" not in order[first:])


def quoting_differ(e, cases, steps=(1,)):
    """[what differs] of quoting_cases (or some): the message and the stream against what the reply was written from."""
    bad = []
    for name, (r, c, calls, cut) in cases.items():
        out = written_reply(e, r, c, calls, cut)
        got = run(lambda: reply_parts(e, out, steps=steps))
        if isinstance(got, str):
            bad.append((name, got))
            continue
        want, own = (r, c, [(n, a) for n, a in calls]), e.E.model_type in ("inkling2", "qwen4_moe")
        whole = [x.strip() if own and isinstance(x, str) else x for x in got[0]]
        if tuple(whole) != tuple(x.strip() if own and isinstance(x, str) else x for x in want) or got[1] != want or not got[2]:
            bad.append((name, got, want))
    return bad


def quoting_random(e, n, seed):
    """n random replies whose reasoning mixes markers, halves of them, tag names, a call and words, some cut in it: quoting_differ's."""
    rng, bad, E = np.random.default_rng(seed), [], e.E
    call = [written_calls(e, [("get_weather", a)], True) for a in ({"city": "Rome", "days": 3}, {"city": "Oslo"}, {})]
    marks = [*E.tool_stops, E.eos_token, *re.findall(r"<[^<>\n]*>", call[0] + E.thinking_end.replace("/", "") * (E.model_type != "inkling2"))]
    for i in range(n):
        bits = []
        for _ in range(int(rng.integers(1, 9))):
            m = str(rng.choice(marks))
            bits.append([m, m[:int(rng.integers(1, len(m)))], m[int(rng.integers(1, len(m))):], str(rng.choice(call)), str(rng.choice(["word", " a < b", "\n", "\n\n", "\u4e2d\u6587", " tool_call"]))][rng.integers(5)])
        r = "R" + "".join(bits)  # (what opens the reasoning is not looked at here)
        while E.thinking_end in r:
            r = r.replace(E.thinking_end, "")
        kind = int(rng.integers(4))
        args = [("get_weather", {"city": str(rng.choice(["Rome", "Oslo", "Kyiv"])), "days": int(rng.integers(9))}) for _ in range(int(rng.integers(1, 3)))]
        case = {f"random {i}": (r, "" if kind == 0 else "Look.", args if kind == 1 or kind == 2 else (), kind == 0)}
        bad += quoting_differ(e, case, [int(x) for x in rng.integers(1, 6, 7)])
    return bad


@contextlib.contextmanager
def put(obj, **kw):
    """obj's attributes replaced for a while (a counter-example)."""
    keep = {k: obj.__dict__[k] for k in kw}
    for k, v in kw.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in keep.items():
            setattr(obj, k, v)


def refused_whole(real):
    """serve.Engine.parse (real) as when the model's own parser read the whole reply: one it refuses is all content."""
    def parse(self, out, think, *a, **k):
        text = self.tok.decode(out) + ("" if out[-1] in self.eos_ids else self.E.eos_token)
        try:
            self.E.parse(text, think)
        except Exception:  # noqa: BLE001
            return {"role": "assistant", "content": text.removesuffix(self.E.eos_token), "reasoning_content": "", "tool_calls": []}
        return real(self, out, think, *a, **k)
    return parse


def on_each_format(checks, ckpt):
    """checks(engs), engs {model_type: (an engine of its format, its special strings, its end tokens)}, on stand-in checkpoints."""
    global VOCAB
    keep, VOCAB = VOCAB, BASE + 0x10000  # (Hy4's end token has characters past ASCII)
    encoding = sys.modules.pop("encoding", None)  # (another check's stand-in for DeepSeek's)
    try:
        checks(format_engines(ckpt))
    finally:
        VOCAB = keep
        sys.modules.pop("encoding", None)
        if encoding is not None:
            sys.modules["encoding"] = encoding


def check_reasoning(ckpt, part):
    on_each_format(lambda engs: reasoning_checks(engs, part), ckpt)


def format_engines(ckpt):
    import model_registry
    work, ik, module = tempfile.mkdtemp(prefix="stbl-test-reasoning-"), model_registry._module("inkling2", "chat"), model_registry._module
    ik.encoder_of = lambda path: ik.encode_885d78b
    ink = [ik.MESSAGE_MODEL, ik.END_SAMPLING, ik.CONTENT_TEXT, ik.CONTENT_THINKING, ik.END_MESSAGE, ik.CONTENT_INVOKE_TOOL_JSON]
    ds = ["<system>", "<|end_of_sentence|>", "<|User|>", "<|Assistant|>", "<think>", "</think>", "|DSML|"]
    engs = {"qwen4_exp": (make_engine(ckpt), list(SPECIAL), (1, 2))}
    model_registry._module = lambda t, name: ik if (t, name) == ("inkling2", "chat") else module(t, name)
    try:
        for t, sp, ends in (("qwen4_moe", list(SPECIAL), (1, 2)), ("hy_v4_flash", HY_SPECIALS, (1,)), ("deepseek_v41", ds, (1,)), ("glm5_next", GLM_SPECIALS, (1, 2, 4)), ("inkling2", ink, (1,))):
            d = os.path.join(work, t)
            os.makedirs(os.path.join(d, "encoding"))
            json.dump({"model_type": t}, open(os.path.join(d, "config.json"), "w"))
            open(os.path.join(d, "encoding", "encoding.py"), "w").write(DS_STRICT)
            with special_tokens(sp, ends):
                engs[t] = make_engine(d), sp, ends
            if t == "qwen4_moe":
                engs[t][0].E.chat._tok = FakeSegments()
    finally:
        model_registry._module = module
    return engs


def reasoning_checks(engs, part):
    """A tool call, a tag, an end token or the start of one written in the reasoning is the reasoning's text: the reply and its stream have
    the whole reasoning, the answer and the calls after it, on each model's format and on the three APIs; the tokens do not change."""
    import serve

    def differ(fn):
        rows = {}
        for t, (e, sp, ends) in engs.items():
            with special_tokens(sp, ends):
                rows[t] = fn(e)
        return rows
    n = {t: len(x) for t, x in differ(quoting_cases).items()}
    each = lambda: differ(lambda e: quoting_differ(e, quoting_cases(e)) + quoting_differ(e, quoting_cases(e), (3, 7, 2)))  # noqa: E731
    if part == "replies":
        rows = each()
        say("reasoning.each_format", not any(rows.values()), f"{n} replies; differ: {[(t, len(x), x[0]) for t, x in rows.items() if x][:2]}")
        rows = differ(lambda e: quoting_random(e, 300, 11))
        say("reasoning.random", not any(rows.values()), f"300 replies each; differ: {[(t, len(x), x[0]) for t, x in rows.items() if x][:2]}")
    four = [t for t in engs if t not in ("inkling2", "glm5_next")]

    def apis():
        """[what differs] of quoting_cases on the three APIs, streamed or not, and a call that is asked for; how many replies."""
        bad, n = [], 0
        for t in four:
            e, sp, ends = engs[t]
            with special_tokens(sp, ends):
                e.fake.leaf_every = 2
                h = Http(e)
                try:
                    for name, (r, c, calls, cut) in quoting_cases(e).items():
                        out, w = written_reply(e, r, c, calls, cut), lambda x: x.strip() if t == "qwen4_moe" else x  # noqa: E731, B023
                        end = "length" if cut else "calls" if calls else "stop"
                        for api in ("chat", "messages", "responses"):
                            for stream in (False, True):
                                e.model.script, n = out, n + 1
                                got = run(lambda: api_reply(h, api, stream, len(out) if cut else 900))  # noqa: B023
                                if isinstance(got, str) or (w(got[0]), w(got[1]), *got[2:]) != (w(r), c, [(a, b) for a, b in calls], end):
                                    bad.append((t, name, api, stream, got))
                    r, js = quoting_cases(e)["example"][0], json.dumps([{"name": "get_weather", "parameters": {"city": "Rome"}}])
                    for kw, text, want in (({"tool_choice": "required"}, js, ("", [("get_weather", {"city": "Rome"})], "calls")), ({"tool_choice": "none"}, "Done.", ("Done.", [], "stop")), ({"tools": None}, "Done.", ("Done.", [], "stop"))):
                        for stream in (False, True):
                            e.model.script, n = written_reply(e, r, text), n + 1
                            got = run(lambda: api_reply(h, "chat", stream, 900, **kw))  # noqa: B023
                            if isinstance(got, str) or (got[0].strip(), *got[1:]) != (r.strip(), *want):
                                bad.append((t, str(kw), "chat", stream, got))
                finally:
                    script(e, None)
                    h.close()
        return bad, n
    if part == "replies":
        bad, n = apis()
        say("reasoning.three_apis", not bad, f"{n} replies, {len(four)} formats; differ: {len(bad)} {bad[:2]}")
        return
    # counter-examples: calls looked for in the reasoning, the reasoning ended by a tag or an end token, a reply refused for its reasoning
    real = serve.sections

    def looked_for(E, text, how, *a, **k):
        r, over, parts = real(E, text, how, *a, **k)
        if E.stream_parts(text, "thinking") is None and E.thinking_end not in text:
            parts = [x for x in E.read(text, how, TOOLS) if x[0] == "tool_calls"]
        return r, over, parts

    def ended_by(E, text, how, *a, **k):
        r, over, parts = real(E, text, how, *a, **k)
        return r[:min((k for x in (*E.tool_stops, E.eos_token) if (k := r.find(x)) >= 0), default=None)], over, parts
    for name, fn, hit in (x for x in (("calls_in_the_reasoning", looked_for, set(engs) - {"inkling2"}), ("ended_by_a_tag", ended_by, set(engs))) if x[0] == part):
        with put(serve, sections=fn):
            rows = each()
            more = {x[2] for x in apis()[0]}
            caught(f"reasoning.{name}", {t for t, x in rows.items() if x} == hit and more >= {"chat", "responses"}, f"{({t: len(x) for t, x in rows.items()})}; APIs {sorted(more)}")
    if part == "calls_in_the_reasoning":
        return
    with put(serve.Engine, parse=refused_whole(serve.Engine.parse)):
        rows = each()
        caught("reasoning.refused_whole", [t for t, x in rows.items() if x] == ["deepseek_v41"], f"{({t: len(x) for t, x in rows.items()})}")


def api_reply(h, api, stream, limit, **kw):
    """(reasoning, content, [(name, arguments)], "calls" / "stop" / "length") of one thinking request with TOOLS, as a client reads it."""
    TK, m = {"chat_template_kwargs": {"enable_thinking": True}}, [{"role": "user", "content": "think, then answer"}]
    if api == "chat":
        req = {k: v for k, v in {"messages": m, "tools": TOOLS, "max_tokens": limit, **TK, **kw}.items() if v is not None}
        if stream:
            ch, calls = [x["choices"][0] for x in h.stream(req)[1] if isinstance(x, dict) and x.get("choices")], {}
            for c in (c for x in ch for c in x["delta"].get("tool_calls") or []):
                q = calls.setdefault(c["index"], ["", ""])
                q[0], q[1] = q[0] + c["function"].get("name", ""), q[1] + c["function"].get("arguments", "")
            r, c = ("".join(x["delta"].get(k) or "" for x in ch) for k in ("reasoning_content", "content"))
            calls, end = [calls[i] for i in sorted(calls)], ch[-1]["finish_reason"]
        else:
            x = h.post("/v1/chat/completions", req)[1]["choices"][0]
            r, c, end = x["message"].get("reasoning_content") or "", x["message"]["content"] or "", x["finish_reason"]
            calls = [(q["function"]["name"], q["function"]["arguments"]) for q in x["message"].get("tool_calls") or []]
        return r, c, [(a, json.loads(b)) for a, b in calls], {"tool_calls": "calls"}.get(end, end)
    if api == "messages":
        req = {"messages": m, "tools": [{"name": "get_weather", "input_schema": TOOLS[0]["function"]["parameters"]}], "max_tokens": limit, "thinking": {"type": "adaptive" if {**TK, **kw}["chat_template_kwargs"]["enable_thinking"] else "disabled"}, "stream": stream}
        tc = kw.get("tool_choice")
        req.update({"stop_sequences": kw["stop"]} if "stop" in kw else {}, **({"tool_choice": {"type": {"required": "any"}.get(tc, tc)} if isinstance(tc, str) else {"type": "tool", "name": tc["function"]["name"]}} if tc else {}))
        x = h.post("/v1/messages", req, raw=stream)[1]
        if stream:
            ev = [d for _, d in sse_events(x)]
            blocks = {d["index"]: dict(d["content_block"], json="") for d in ev if d["type"] == "content_block_start"}
            for d in (d for d in ev if d["type"] == "content_block_delta"):
                for a, b in (("thinking", "thinking"), ("text", "text"), ("partial_json", "json")):
                    if a in d["delta"]:
                        blocks[d["index"]][b] += d["delta"][a]
            x = {"content": [{**b, **({"input": json.loads(b["json"])} if b["type"] == "tool_use" else {})} for b in blocks.values()],
                 "stop_reason": next(d["delta"]["stop_reason"] for d in ev if d["type"] == "message_delta")}
        return (*("".join(b.get(k, "") for b in x["content"]) for k in ("thinking", "text")), [(b["name"], b["input"]) for b in x["content"] if b["type"] == "tool_use"],
                {"tool_use": "calls", "end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}[x["stop_reason"]])
    if isinstance(kw.get("tool_choice"), dict):
        kw["tool_choice"] = {"type": "function", "name": kw["tool_choice"]["function"]["name"]}
    x = h.post("/v1/responses", {"input": "think, then answer", "tools": RTOOLS, "max_output_tokens": limit, **TK, "stream": stream, **kw}, raw=stream)[1]
    if stream:
        ev = [d for _, d in sse_events(x)]
        x = ev[-1]["response"]
        said = ["".join(d["delta"] for d in ev if d["type"] == f"response.{k}.delta") for k in ("reasoning_text", "output_text", "function_call_arguments")]
        if said != ["".join(p["text"] for i in x["output"] if i["type"] == k for p in i["content"]) for k in ("reasoning", "message")] + ["".join(i["arguments"] for i in x["output"] if i["type"] == "function_call")]:
            return "the deltas are not the items"
    calls = [(i["name"], json.loads(i["arguments"])) for i in x["output"] if i["type"] == "function_call"]
    r, c = ("".join(p["text"] for i in x["output"] if i["type"] == k for p in i["content"]) for k in ("reasoning", "message"))
    return r, c, calls, "length" if x["status"] == "incomplete" else "calls" if calls else "stop"


# ---- a tool call is given when it is whole, and only then: not one cut by max_tokens, a stop string or a stop token, not a tag
# that the answer only mentions, not one that cannot be read
FIVE = ("qwen4_exp", "qwen4_moe", "hy_v4_flash", "deepseek_v41", "inkling2")
ROME, OSLO, NOW = ("get_weather", {"city": "Rome", "days": 3}), ("get_weather", {"city": "Oslo\nnorth", "days": 1}), ("now", {})
CALL_ENDS = {"qwen4_exp": "</function>", "qwen4_moe": "</function>", "hy_v4_flash": "</tool_call:opensource>", "deepseek_v41": "</|DSML|invoke>", "inkling2": "<|end_message|>"}


def played(e, out, think, on=True, req=(), steps=(1,), been=None):
    """(what stopped it, the tokens kept, the message and the stream as (reasoning, content, calls)) of an output, as a request gives it.
    been: a dict that the cuts of one output share, so that a cut's stream goes on from where the one before it was (without a stop string)."""
    import serve
    req, mode = dict(req), "thinking" if think else "chat"
    after = e.stops_after(req, mode)
    s, s2 = (serve.Stopper.of(req, e.tok, after) for _ in range(2))
    sm, k, j, ds = serve.Streamer(e, mode, TOOLS, on, s2, edges=True), 0, 0, []
    share = been is not None and not s
    if share and steps in been and been[steps][0] == out[:len(been[steps][0])] != out:
        read, sm, ds, j = been[steps]
        k = len(read)
    while k < len(out) and not (s and s.hit is not None) and not (k and out[k - 1] in e.eos_ids):
        if share:
            been[steps] = out[:k], copy.deepcopy(sm, {id(e): e}), ds[:], j
        new = out[k:k + steps[j % len(steps)]]
        new = new[:next((i + 1 for i, t in enumerate(new) if t in e.eos_ids), len(new))]
        k, j = k + ((s.cut(out[:k], new) if s else None) or len(new)), j + 1
        ds += sm.deltas(out[:k])
    ds += sm.deltas(out[:k], final=True)
    m, trim = e.parse(out[:k], mode, TOOLS, on, s.hit if s else None, after), (lambda x: x.strip()) if e.E.trims else lambda x: x
    calls = lambda cs: [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in cs]  # noqa: E731
    return s and s.hit, k, (trim(m["reasoning_content"]), trim(m["content"]), calls(m["tool_calls"])), \
        (*(trim("".join(v for a, v in ds if a == b)) for b in ("reasoning_content", "content")), calls(v for a, v in ds if a == "tool_calls"))


def answer_text(e, content, calls=(), think=False):
    """The text of a reply as e's model writes it (think: with a short reasoning)."""
    E, C = e.E, getattr(e.E.tools, "C", None)
    if E.model_type == "inkling2":
        return (C.MESSAGE_MODEL + C.CONTENT_THINKING + "plan" + C.END_MESSAGE if think else "") + (C.MESSAGE_MODEL + C.CONTENT_TEXT + content + C.END_MESSAGE if content else "") + written_calls(e, calls)
    return ("plan" + E.edges[0] + E.thinking_end + E.edges[1] if think else "") + content + (written_calls(e, calls) if calls else "")


def calls_cut(e):
    """([what is wrong], how many outputs): replies with calls, cut at each token, and by a stop string at each character of the calls."""
    bad, n, t = [], 0, e.E.model_type
    for think in (True, False):
        for content, calls in (("Look.", [ROME]), ("", [ROME, OSLO]), ("Look at it.\n\nNow", [ROME, NOW, OSLO])):
            text, w = answer_text(e, content, calls, think), written_calls(e, calls)
            ids, start, marks = e.tok.encode(text), len(text) - len(w), set(re.findall(r"<[^<>\n]*>", w))
            opens = start + w.index("{") if t == "inkling2" else start  # (Inkling's: a stop string counts from the call's arguments on)
            begin = text.rindex(content, 0, start) if content else opens
            stops = [next((text[k:q] for q in range(k + 1, len(text) + 1) if text.find(text[k:q], begin) == k), None) for k in range(opens, len(text))]
            been = {}
            for req, out in [((), ids[:k]) for k in range(1, len(ids) + 1)] + [({"stop": [z]}, ids + [e.eos]) for z in stops if z and not z.startswith("\n")]:
                hit, kept, m, s = played(e, out, think, True, req, been=been)
                n += 1
                seen = text[:text.index(hit, begin)] if hit else e.tok.decode(out[:kept])
                whole = calls[:seen[start:].count(CALL_ENDS[t])]
                if m != s or m[2] != whole or any(x in m[1] for x in marks) or not content.startswith(m[1].strip()) or req and hit != req["stop"][0]:
                    bad.append((t, think, req or len(out), m, s, whole))
    return bad, n


def calls_mentioned(e):
    """{name: (text, content, calls)} of answers that mention the tag that opens a call, or a call that is broken off or has no name."""
    E, t = e.E, e.E.model_type
    op = E.tool_stops[0].strip() + (">" if t == "deepseek_v41" else "")
    say_ = lambda c, *calls: answer_text(e, c) + (written_calls(e, calls) if calls else "")  # noqa: E731
    res = {"alone": (say_(f"The {op} tag"), f"The {op} tag", []), "last": (say_(f"It is {op}"), f"It is {op}", []),
           "after_a_line": (say_(f"It is\n\n{op} here.\n\nMore."), f"It is\n\n{op} here.\n\nMore.", []),
           "then_a_call": (say_(f"The\n\n{op} tag. Now:", OSLO), f"The\n\n{op} tag. Now:", [OSLO]),
           "in_a_code_block": (say_(f"```\n{op}\nNAME\n```\nThat."), f"```\n{op}\nNAME\n```\nThat.", [])}
    w = written_calls(e, [ROME])
    if t == "inkling2":
        res["text_after_a_call"] = (say_("Look.", ROME) + say_("Done."), "Look.Done.", [ROME])
        broken = w.replace("}}", "}")
    else:
        res["text_after_a_call"] = (say_("Look.", ROME) + "\nDone.", "Look.\nDone.", [ROME])
        broken = w[:w.index("Rome") + 2]
        res["no_name"] = (say_("Look.") + w.replace("get_weather", ""), "Look." + w.replace("get_weather", ""), [])
    res["broken_off"] = (say_("Look.") + broken, "Look." + broken, [])
    return res


def calls_said(e):
    """[what differs] of calls_mentioned, with calls and with tool_choice "none" (all of it text), with thinking and without."""
    import tool_calls
    bad = []
    for name, (text, content, calls) in calls_mentioned(e).items():
        for think in (True, False):
            out = e.tok.encode(answer_text(e, "", (), True) * think + text) + [e.eos]
            for steps in ((1,), (3, 2)):
                _, _, m, s = played(e, out, think, True, (), steps)
                if m != s or m[1:] != (content.strip() if e.E.trims else content, calls):
                    bad.append((e.E.model_type, name, think, m, s))
                _, _, m, s = played(e, out, think, False, (), steps)
                if m != s or m[2] or m[1] != (tool_calls.read(e.E.tools, text, "ended", None, False)[0][1] if e.E.model_type == "inkling2" and not calls else m[1] if e.E.model_type == "inkling2" else text.strip() if e.E.trims else text):
                    bad.append((e.E.model_type, name, "none", think, m, s))
    return bad


def calls_random(e, n, seed):
    """[what differs between the message and the stream, or raises] of n random mixtures of the format's markers, calls and text, ended,
    cut, or with a stop string."""
    rng, bad, E = np.random.default_rng(seed), [], e.E
    w = [written_calls(e, x) for x in ([ROME], [ROME, OSLO], [OSLO])]
    bits = sorted(set(re.findall(r"<[^<>\n]*>", w[1]))) * 3 + [*w, w[0][:len(w[0]) // 2], w[0][len(w[0]) // 2:], "\n", "\n\n", "word", " a < b", "<", "{", '"x"', "get_weather", "\nRome\n", ">", 'name="x"', "</", E.thinking_end]
    if E.model_type == "inkling2":
        bits += [answer_text(e, "One"), E.tools.C.CONTENT_TEXT, E.tools.C.CONTENT_THINKING]
    for _ in range(n):
        think, text = bool(rng.integers(2)), "".join(str(x) for x in rng.choice(bits, int(rng.integers(1, 9))))
        if not think and E.model_type != "inkling2":
            text = text.replace(E.thinking_end, "")
        out, kind = e.tok.encode(answer_text(e, "", (), True) * think + text), int(rng.integers(3))
        if not out or any(t in e.eos_ids for t in out):
            continue
        req = {"stop": [str(rng.choice(["Rome", "\n\n", "<", "word", "get", "name", ">", "DSML", "tool"]))]} if kind == 2 else ()
        got = run(lambda: played(e, out + [e.eos] * (kind > 0), think, bool(rng.integers(6)), req, [int(x) for x in rng.integers(1, 5, 4)]))  # noqa: B023
        if isinstance(got, str) or got[2] != got[3] or any(not name for name, _ in got[2][2]):
            bad.append((E.model_type, think, text, req or ("cut", "ended")[kind > 0], got))
    return bad


def calls_quoted(e):
    """([what is wrong], how many outputs): replies with a call that has the format's own markers written in an argument, ended, cut at each
    token and by stop strings. A call is given as it was written or not at all, one from the example never; ended, all of it is there."""
    t, bad, n = e.E.model_type, [], 0
    w, close = lambda *c: written_calls(e, c), CALL_ENDS[t]  # noqa: E731
    begin = re.search(r"(<[^<>]*parameter[^<>]*>|<arg_key.*<arg_value[^<>]*>)\n?x", w(("add", {"a": "x"})))[1]  # what an argument starts with (alone in one, Qwen3.8's is read as one more)
    for name, value in (("an_end", f"Close it with {close}, then go on."), *([("a_beginning", f"It is {begin}, then go on.")] if t != "qwen4_exp" else []), *([("both_ends", f"They are\n{close}\n</tool_call>\nthen")] if t == "qwen4_moe" else []), ("an_example", f"Example:{w(('add', {'a': 'x'}))}\nEnd."), ("no_arguments", f"Example:{w(NOW)}\nEnd."),
                        ("two", f"Example:{w(('add', {'a': 'x', 'b': 'y'}), ('delete_all', {'a': 'x'}))}\nEnd."), ("part_of_one", f"It is{w(('add', {'a': 'x'}), NOW).split('x')[0]}")):
        calls = [ROME, ("write_file", {"path": "a.md", "text": value}), OSLO]
        text, ids = answer_text(e, "Look.", calls), e.tok.encode(answer_text(e, "Look.", calls))
        stops = [next((text[k:q] for q in range(k + 1, len(text) + 1) if text.find(text[k:q]) == k), None) for k in range(5, len(text), 4)]
        been = {}
        for req, out in [((), ids + [e.eos])] + [((), ids[:k]) for k in range(1, len(ids) + 1)] + [((), ids[:k] + [e.eos]) for k in range(1, len(ids), 5)] + [({"stop": [z]}, ids + [e.eos]) for z in stops if z and not z.startswith("\n")]:
            _, _, m, s = played(e, out, False, True, req, (1,) if len(out) % 2 else (3, 2), been)
            n += 1
            flat = lambda x: "".join(x.split())  # noqa: E731
            if m != s or any(c not in calls for c in m[2]) or len(m[2]) > len(calls) or not req and out == ids + [e.eos] and (
                    m[2][:1] != [ROME] or name in ("an_end", "a_beginning") and m[2] != calls or name in ("an_example", "both_ends") and m[2] != [ROME, OSLO] or calls[1] not in m[2] and flat(value) not in flat(m[1])):
                bad.append((t, name, req or len(out), m, s))
    return bad, n


def check_calls(ckpt, part):
    on_each_format(lambda engs: calls_checks(engs, part), ckpt)


def calls_checks(engs, part):
    from unittest import mock
    import serve
    import tool_calls

    def differ(fn, which=FIVE):
        res = []
        for t in which:
            e, sp, ends = engs[t]
            with special_tokens(sp, ends):
                res += fn(e)
        return res
    count = [0]

    def cut(e):
        bad, n = calls_cut(e)
        count[0] += n
        return bad
    if part == "cut_anywhere":
        bad = differ(cut)
        say("calls.cut_anywhere", not bad and count[0] > 5000, f"{count[0]} outputs, {len(FIVE)} formats; differ: {len(bad)} {bad[:1]}")
    four = [t for t in FIVE if t != "inkling2"]
    count[0] = 0

    def quoted(e):
        bad, n = calls_quoted(e)
        count[0] += n
        return bad
    if part == "markers":
        bad = differ(quoted, four)
        say("calls.markers_in_an_argument", not bad and count[0] > 3000, f"{count[0]} outputs, {len(four)} formats; differ: {len(bad)} {bad[:1]}")
    if part == "markers_counter":
        # counter-examples: an argument ends at the first closing marker; Qwen4-35B-A3B's calls taken without a look at their arguments
        first = lambda text, at, mark, deep=1: next((m.end() for m in mark.finditer(text, at) if not m[1]), None)  # noqa: E731
        with put(tool_calls, closing=first, example=lambda *a: None):
            bad = differ(quoted, four)
            caught("calls.argument_ended_by_an_example", {b[0] for b in bad} == set(four), f"{len(bad)} differ: {bad[:1]}")
        with mock.patch.dict(type(engs["qwen4_moe"][0].E.tools).call_at.__globals__, VALUE_END=re.compile("")):
            bad = differ(quoted, ["qwen4_moe"])
            caught("calls.argument_not_finished", {b[1] for b in bad} >= {"an_end", "an_example"}, f"{len(bad)} differ: {bad[:1]}")
    if part != "apis":
        return
    bad = differ(calls_said)
    say("calls.mentioned", not bad, f"{len(calls_mentioned(engs['qwen4_exp'][0]))} answers each; differ: {len(bad)} {bad[:1]}")
    bad = differ(lambda e: calls_random(e, 1200, 5))
    say("calls.random", not bad, f"1200 each; differ: {len(bad)} {bad[:1]}")
    # the APIs: (tool_choice and other keys, the reply's text, its tokens less those at its end that max_tokens cuts, a stop string) and
    # what comes back: content, calls, how it ended ("calls", "stop", "length") and by what

    def cases(e):
        w, fj = written_calls(e, [ROME, OSLO]), json.dumps([{"name": n, "parameters": a} for n, a in (ROME, OSLO)])
        one, named = json.dumps(ROME[1]), {"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}
        part = len(e.tok.encode(w[w.index("north"):]))
        op = e.E.tool_stops[0].strip() + (">" if e.E.model_type == "deepseek_v41" else "")
        return {"whole": ({}, "Look." + w, 0, None, ("Look.", [ROME, OSLO], "calls")), "cut_in_the_second": ({}, "Look." + w, part, None, ("Look.", [ROME], "length")),
                "cut_in_the_first": ({}, "Look." + written_calls(e, [OSLO]), part, None, ("Look.", [], "length")), "cut_after_the_last": ({}, w, 0.5, None, ("", [ROME, OSLO], "length")),
                "stopped_in_the_second": ({}, "Look." + w, 0, "north", ("Look.", [ROME], "calls")), "stopped_in_the_first": ({}, "Look." + w, 0, "Rome", ("Look.", [], "stop")),
                "stopped_after": ({}, w + "\nEND", 0, "END", ("", [ROME, OSLO], "calls")), "mentioned": ({}, f"The {op} tag.", 0, None, (f"The {op} tag.", [], "stop")),
                "mentioned_then_called": ({}, f"The {op} tag." + written_calls(e, [ROME]), 0, None, (f"The {op} tag.", [ROME], "calls")),
                "required": ({"tool_choice": "required"}, fj, 0, None, ("", [ROME, OSLO], "calls")), "required_cut": ({"tool_choice": "required"}, fj, 12, None, ("", [ROME], "length")),
                "required_stopped": ({"tool_choice": "required"}, fj, 0, "north", ("", [ROME], "calls")), "required_cut_in_the_first": ({"tool_choice": "required"}, fj, len(fj) - 30, None, ("", [], "length")),
                "named": (named, one, 0, None, ("", [ROME], "calls")), "named_cut": (named, one, 3, None, ("", [], "length")), "named_stopped": (named, one, 0, "Rome", ("", [], "stop"))}

    def apis(e):
        bad, h = [], Http(e)
        e.fake.leaf_every = 2
        try:
            for name, (kw, text, less, stop, want) in cases(e).items():
                ids = e.tok.encode(answer_text(e, "", (), True) + text)
                for api in ("chat", "messages", "responses"):
                    for stream in (False, True):
                        e.model.script = ids + [e.eos]
                        got = run(lambda: api_reply(h, api, stream, len(ids) - int(less) if less else 900, **kw, **({"stop": [stop]} if stop else {})))  # noqa: B023
                        if isinstance(got, str) or (got[0].strip(), *got[1:]) != ("plan", *want):
                            bad.append((e.E.model_type, name, api, stream, got))
        finally:
            script(e, None)
            h.close()
        return bad
    bad = differ(apis, four)
    say("calls.three_apis", not bad, f"{len(cases(engs['qwen4_exp'][0]))} replies, {len(four)} formats, streamed or not; differ: {len(bad)} {bad[:2]}")
    # thinking off, </think> written in the answer or in an argument: text, on the three APIs, streamed or not, and the next turn goes on
    OFF, tag = {"chat_template_kwargs": {"enable_thinking": False}}, ("get_weather", {"city": "the </think> tag", "days": 3})
    tags = {"argument": ("Look.", [tag, OSLO]), "answer": ("A </think> tag.", []), "answer_then_call": ("Look.\n</think>\n\nNow.", [ROME]), "both": ("A </think> tag.", [tag])}

    def tag_apis(e):
        bad, h = [], Http(e)
        e.fake.leaf_every = 2
        try:
            for name, (content, calls) in tags.items():
                ids = e.tok.encode(answer_text(e, content, calls)) + [e.eos]
                for api in ("chat", "messages", "responses"):
                    for stream in (False, True):
                        e.model.script = ids
                        got = run(lambda: api_reply(h, api, stream, 900, **OFF))  # noqa: B023
                        if got != ("", content, calls, "calls" if calls else "stop"):
                            bad.append((e.E.model_type, name, api, stream, got))
                e.model.script, sid = ids, f"tag-{name}"
                req = {"tools": TOOLS, "max_tokens": 900, "conversation_id": sid}
                a = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}], **req})[1]["choices"][0]["message"]
                script(e, "Fine.")
                then = [{"role": "tool", "tool_call_id": c["id"], "content": "sunny"} for c in a.get("tool_calls") or []] or [{"role": "user", "content": "and?"}]
                r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}, a, *then], **req})[1]
                if r["stbl"]["how"] != ("resumed" if e.E.model_type == "qwen4_exp" else "resumed at checkpoint"):  # (Qwen4-35B-A3B's encoder writes a tag in an answer as characters, not as the token)
                    bad.append((e.E.model_type, name, "next turn", r["stbl"]["how"]))
        finally:
            script(e, None)
            h.close()
        return bad
    bad = differ(tag_apis, ["qwen4_exp", "qwen4_moe"])
    say("calls.think_tag_with_thinking_off", not bad, f"{len(tags)} replies, 2 formats; differ: {len(bad)} {bad[:2]}")
    # /v1/messages with one tool at most, a reply that goes on with the last message, and the next turn of a conversation: after a whole call
    # it goes on from the reply, after one that was dropped from the checkpoint before it
    def others(e):
        res, h, t = {}, Http(e), e.E.model_type
        e.fake.leaf_every = 2
        two, u = written_calls(e, [ROME, OSLO]), {"role": "user", "content": "weather?"}
        one = {"messages": [u], "tools": [{"name": "get_weather", "input_schema": TOOLS[0]["function"]["parameters"]}], "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}
        try:
            for less, want in ((0, ("tool_use", [ROME[1]])), (len(e.tok.encode(two[two.index("north"):])), ("max_tokens", [ROME[1]])), (len(e.tok.encode(two[two.index("Rome"):])), ("max_tokens", []))):
                ids = e.tok.encode("Look." + two)
                e.model.script = ids + [e.eos]
                r = h.post("/v1/messages", {**one, "max_tokens": len(ids) - less if less else 900})[1]
                res["one_tool", less] = (r["stop_reason"], [b["input"] for b in r["content"] if b["type"] == "tool_use"]) == want
            for less, want in ((0, [ROME, OSLO]), (len(e.tok.encode(two[two.index("north"):])), [ROME])) if t != "deepseek_v41" else ():  # (its stand-in encoder ends no turn)
                ids = e.tok.encode(" it is." + two)
                e.model.script = ids + [e.eos]
                m = h.post("/v1/chat/completions", {"messages": [u, {"role": "assistant", "content": "Look"}], "tools": TOOLS, "continue_final_message": True, "max_tokens": len(ids) - less if less else 900})[1]["choices"][0]
                res["continued", less] = (m["message"]["content"].strip(), [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m["message"]["tool_calls"]], m["finish_reason"]) == ("it is.", want, "length" if less else "tool_calls")
            for less, how in ((0, "resumed"), (len(e.tok.encode(two[two.index("north"):])), "resumed at checkpoint")):
                ids, sid = e.tok.encode("Look." + two), f"{t}-{less}"
                e.model.script = ids + [e.eos]
                a = h.post("/v1/chat/completions", {"messages": [u], "tools": TOOLS, "max_tokens": len(ids) - less if less else 900, "conversation_id": sid})[1]["choices"][0]["message"]
                script(e, "Fine.")
                r = h.post("/v1/chat/completions", {"messages": [u, a, *({"role": "tool", "tool_call_id": c["id"], "content": "sunny"} for c in a["tool_calls"])], "tools": TOOLS, "max_tokens": 9, "conversation_id": sid})[1]
                res["next_turn", less] = r["stbl"]["how"] if r["stbl"]["how"] != how and t != "deepseek_v41" else True  # (DeepSeek's stand-in encoder writes no calls)
        finally:
            script(e, None)
            h.close()
        return [(t, k, v) for k, v in res.items() if v is not True]
    bad = differ(others, four)
    say("calls.one_tool_continued_next_turn", not bad, f"{len(four)} formats; differ: {bad[:3]}")
    # counter-examples
    real, two = tool_calls.read, ("qwen4_exp", "hy_v4_flash")

    def with_the_half(fmt, text, how, *a, **k):  # what is left of a cut call is given as text
        return real(fmt, text, "ended" if how == "cut" else how, *a, **k)

    def tag_alone(fmt, text, how, *a, **k):  # the tag alone is a call, without a name
        call_at = fmt.call_at
        fmt.call_at = lambda t, i, *b: ([(i, len(t), tool_calls.call("", {}))], len(t), False) if (got := call_at(t, i, *b)) is False else got
        try:
            return real(fmt, text, how, *a, **k)
        finally:
            del fmt.call_at
    for name, fn, test, hit in (("half_of_a_call_kept", with_the_half, lambda e: calls_cut(e)[0], two), ("tag_alone_is_a_call", tag_alone, calls_said, two)):
        with put(tool_calls, read=fn):
            bad = differ(test, two)
            caught(f"calls.{name}", {b[0] for b in bad} == set(hit), f"{len(bad)} differ: {bad[:1]}")
    with put(serve, finish_of=lambda st, calls: "tool_calls" if calls else "stop" if st["eos"] or st["stop_reason"] is not None else "length"):
        bad = differ(apis, four[:1])
        caught("calls.length_not_told", {b[1] for b in bad} == {"cut_in_the_second", "cut_after_the_last", "required_cut"}, f"{sorted({b[1] for b in bad})}")



def check_no_tools(ckpt):
    on_each_format(no_tools_checks, ckpt)


def no_tools_checks(engs):
    """tool_choice "none": the prompt is the one of the same request without tools, token by token, earlier calls and results in it, on the
    three APIs; /v1/messages/count_tokens and /tokenize count that one."""
    import serve
    fn, args = {"name": "get_weather", "arguments": '{"city": "Rome"}'}, TOOLS[0]["function"]["parameters"]
    paths = {"/v1/chat/completions": ({"messages": [SYS, {"role": "user", "content": "weather?"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": fn}]},
                                                    {"role": "tool", "tool_call_id": "c1", "content": "sunny"}, {"role": "user", "content": "thanks"}], "max_tokens": 9}, TOOLS, "none"),
             "/v1/messages": ({"system": SYS["content"], "messages": [{"role": "user", "content": "weather?"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"city": "Rome"}}]},
                                                                       {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "sunny"}, {"type": "text", "text": "thanks"}]}], "max_tokens": 9},
                              [{"name": "get_weather", "input_schema": args}], {"type": "none"}),
             "/v1/responses": ({"instructions": SYS["content"], "input": [{"role": "user", "content": "weather?"}, {"type": "function_call", "call_id": "c1", **fn}, {"type": "function_call_output", "call_id": "c1", "output": "sunny"},
                                                                            {"role": "user", "content": "thanks"}], "max_output_tokens": 9}, RTOOLS, "none")}

    def rows():
        res = {}
        for t in FIVE:
            e, sp, ends = engs[t]
            with special_tokens(sp, ends):
                h = Http(e)
                try:
                    for path, (body, tools, none) in paths.items():
                        got = []
                        for k, more in enumerate(({}, {"tools": tools, "tool_choice": none}, {"tools": tools})):
                            script(e, "Fine.")
                            sid = f"{t}-{path}-{k}"
                            c, r = h.post(path, {**body, **more, "conversation_id": sid})
                            got.append(list(e.store.get(sid).hist) if c == 200 else (c, str(r)[:200]))
                        res[t, path] = got[0] == got[1] != got[2] and isinstance(got[0], list)
                    body, tools, none = paths["/v1/messages"]
                    got = [h.post("/v1/messages/count_tokens", {**{k: v for k, v in body.items() if k != "max_tokens"}, **more})[1].get("input_tokens") for more in ({}, {"tools": tools, "tool_choice": none}, {"tools": tools})]
                    res[t, "count_tokens"] = got[0] == got[1] != got[2] and got[0] is not None
                    body, tools, none = paths["/v1/chat/completions"]
                    got = [h.post("/tokenize", {"messages": body["messages"], **more})[1].get("tokens") for more in ({}, {"tools": tools, "tool_choice": none}, {"tools": tools})]
                    res[t, "tokenize"] = got[0] == got[1] != got[2] and got[0] is not None
                finally:
                    script(e, None)
                    h.close()
        return res
    got = rows()
    say("no_tools.prompt", all(got.values()), f"{len(got)} cases; differ: {[k for k, ok in got.items() if not ok]}")
    with put(serve, prompt_tools=lambda req: req.get("tools") or None):
        got = rows()
        caught("no_tools.listed_all_the_same", not any(got.values()), f"{sum(not x for x in got.values())} of {len(got)} differ")


# ---- end tokens other than the format's own
def format_strings(e):
    """(the special strings the chat format's module names, its end tokens: the format's own first)"""
    names = e.E.chat.encode.__func__.__globals__
    strs = [x for v in names.values() for x in (v if isinstance(v, tuple) else (v,)) if isinstance(x, str) and re.fullmatch(r"<[^ <>\n]+>|\[/?[A-Z_]+\]", x)]
    own = e.E.eos_token
    return {*strs, own, e.E.thinking_end, *e.E.tool_stops}, [own, *(x for x in names.get("END_TOKENS", ()) if x != own)]


def end_tokens(e, name, ends, texts):
    """(how many, [what differs]) of outputs that end with each of the format's end tokens (ends, its own first): texts {what: (thinking,
    text)}. The reply is the one of the format's own end token, streamed or not, that token in stop_token_ids or not, with tool calls
    or tool_choice "none"; it has none of the end tokens in it, and the stream's text is the reply's."""
    import serve
    bad, n, marks = [], 0, sorted(format_strings(e)[0], key=len, reverse=True)
    for what, (think, text) in texts.items():
        body = [y for x in re.split(f"({'|'.join(map(re.escape, marks))})", text) for y in ([x] if x in marks else x)]
        e.tok = Pieces([*body, *ends])
        e.eos, e.eos_ids, mode = len(body), frozenset(range(len(body), len(body) + len(ends))), "thinking" if think else "chat"
        for calls in (True, False):
            own = None
            for i, end in enumerate(ends):
                for given in (False, True):
                    out, q = [*range(len(body)), len(body) + i], {"stop_token_ids": [len(body) + i]} if given else {}
                    after = e.stops_after(q, mode)
                    s, s2 = (serve.Stopper.of(q, e.tok, after) for _ in range(2))
                    if s:
                        s.cut([], out)
                    m = e.parse(out, mode, TOOLS, calls, s.hit if s else None, after)
                    sm, got = serve.Streamer(e, mode, TOOLS, calls, s2, edges=True), {"reasoning_content": "", "content": ""}
                    for k in [*range(1, len(out), 3), len(out)]:
                        for a, b in sm.deltas(out[:k]):
                            if a in got:
                                got[a] += b
                    reply = {a: m.get(a) or "" for a in got}, [c["function"] for c in m.get("tool_calls") or []]
                    own, n = own or (reply, got), n + 1
                    if (reply, got) != own or any(x in y for x in ends for y in (*reply[0].values(), *got.values())) \
                            or any(reply[0][a].strip() != got[a].strip() for a in got):
                        bad.append((name, what, calls, end, given, reply, got))
    return n, bad


def check_end_tokens(ckpt):
    on_each_format(lambda engs: end_token_checks(engs, ckpt), ckpt)


def end_token_checks(engs, ckpt):
    """A reply that ends with an end token other than the chat format's own (Qwen's <|endoftext|>, GLM's <|user|>): end_tokens on each
    format, then the APIs with the thinking not finished."""
    import serve

    def differ():
        rows = {}
        for t, (e, _, _) in engs.items():
            texts = {"thinking_cut": (True, answer_text(e, "", (), True).split("plan")[0] + "plan it"), "answer": (True, answer_text(e, "One line.", (), True)), "no_thinking": (False, answer_text(e, "One line.")),
                     "empty": (True, ""), "empty_no_thinking": (False, ""), "call": (True, answer_text(e, "One line.", [ROME], True)), "call_no_thinking": (False, answer_text(e, "One line.", [ROME]))}
            rows[t] = end_tokens(e, t, [*format_strings(e)[1], "<|another_end|>"], texts)
        return rows
    rows = differ()
    say("end_tokens.each_format", not any(b for _, b in rows.values()), f"{({t: n for t, (n, _) in rows.items()})}; differ: {[b[0] for _, b in rows.values() if b][:2]}")
    # counter-example: only the format's own end token (the first of them) is one
    with put(serve, said=lambda tok, eos_ids, out, stop_ids=(): (tok.decode(out[:-1] if out[-1] == min(eos_ids) else out), True) if out else ("", False)):
        rows = differ()
        caught("end_tokens.read_as_text", all(any(x[1] == "thinking_cut" for x in b) for _, b in rows.values()), f"{[b[0] for _, b in rows.values() if b][:1]}")
    e = make_engine(ckpt)
    e.fake.leaf_every = 2
    h, rows, m = Http(e), {}, [{"role": "user", "content": "think, then answer"}]
    try:
        for path, body, think in (("/v1/chat/completions", {"messages": m}, {"chat_template_kwargs": {"enable_thinking": True}}), ("/v1/messages", {"messages": m}, {"thinking": {"type": "enabled", "budget_tokens": 4000}}),
                                  ("/v1/responses", {"input": "think, then answer"}, {"chat_template_kwargs": {"enable_thinking": True}})):
            for what, text, on in (("cut", "plan it", True), ("answer", "plan it\n</think>\n\nOne.", True), ("no_thinking", "One.", False)):
                got = []
                for end in (EOS, 2):
                    for ids in ([], [end]):
                        for stream in (False, True):
                            e.model.script = FakeTok().encode(text) + [end]
                            raw = h.post(path, {**body, **(think if on else {}), "max_output_tokens" if "responses" in path else "max_tokens": 200, "stream": stream, **({"stop_token_ids": ids} if ids else {})}, raw=True)[1]
                            # without the times, the ids and the request itself
                            raw = re.sub(r'"(stbl|usage)": \{[^{}]*(\{[^{}]*\}[^{}]*)*\}|"(id|item_id|response_id|conversation_id)": "[^"]*"|"(created|created_at|completed_at)": [0-9.]+|"stop_token_ids": \[[^]]*\]', "", raw)
                            got.append((stream, raw))
                rows[path, what] = len({r for s, r in got if s}) == len({r for s, r in got if not s}) == 1 and not any(x in r for x in ("<|endoftext|>", "<|im_end|>") for _, r in got)
    finally:
        script(e, None)
        h.close()
    say("end_tokens.three_apis", all(rows.values()), f"{[k for k, ok in rows.items() if not ok] or len(rows)}")


# ---- /v1/completions logprobs (an integer: the top alternatives per token)
def check_cmpl_lp(ckpt):
    import serve
    e = make_engine(ckpt)
    e.fake.leaf_every = 2
    h = Http(e)
    try:
        def lp_ok(r, prompt):
            lp = r["choices"][0]["logprobs"]
            P, worst, ok, ids = FakeTok().encode(prompt), 0.0, True, FakeTok().encode("".join(lp["tokens"]))
            for j, (t, v, top) in enumerate(zip(ids, lp["token_logprobs"], lp["top_logprobs"])):
                z = e.model.logits(P + ids[:j]).astype(np.float64)
                worst = max(worst, abs(z[t] - (z.max() + np.log(np.exp(z - z.max()).sum())) - v))
                ok &= len(top) <= 3 and FakeTok().decode([t]) in top
            ok &= lp["text_offset"] == list(np.cumsum([0] + [len(s) for s in lp["tokens"][:-1]]))
            return ok and len(ids) == r["usage"]["completion_tokens"], worst
        c, r = h.post("/v1/completions", {"prompt": "count with me", "max_tokens": 24, "logprobs": 3})
        ok, worst = lp_ok(r, "count with me")
        say("cmpl_lp.values", c == 200 and ok and worst < 1e-9, f"{len(r['choices'][0]['logprobs']['tokens'])} tokens, largest error {worst:.1e}")
        full0 = e.fake.full
        c, r = h.post("/v1/completions", {"prompt": "count with me", "max_tokens": 24})
        say("cmpl_lp.absent_plain", r["choices"][0]["logprobs"] is None and e.fake.full == full0, "no logprobs: no full logits")
        codes = [h.post("/v1/completions", {"prompt": "x", "logprobs": 3, "stream": True}, raw=True)[0],
                 h.post("/v1/completions", {"prompt": "x", "logprobs": 50})[0]]
        say("cmpl_lp.refused", codes == [400, 400], f"stream with logprobs, logprobs 50: {codes}")
        keep = serve.Choice.took
        serve.Choice.took = lambda self, rows: keep(self, [rows[0]] * len(rows)) if rows else None
        try:
            _, r = h.post("/v1/completions", {"prompt": "count with me", "max_tokens": 24, "logprobs": 3})
            caught("cmpl_lp.wrong_rows", not lp_ok(r, "count with me")[0] or lp_ok(r, "count with me")[1] > 1e-9, "each round's first row repeated")
        finally:
            serve.Choice.took = keep
    finally:
        h.close()


# ---- continue_final_message: the last assistant message is continued
def check_prefill(ckpt):
    import serve
    e = make_engine(ckpt)
    e.fake.leaf_every = 2
    m = [{"role": "user", "content": "the capital?"}, {"role": "assistant", "content": "The capital of France is"}]
    o, st = chat(e, {"messages": m, "max_tokens": 30, "continue_final_message": True})
    P = FakeTok().encode(e.enc(m, "chat"))
    P = P[:len(P) - 2]  # less the "<|im_end|>" and the newline after it
    want = []
    while len(want) < 30:
        want.append(int(np.argmax(e.model.logits(P + want))))
        if want[-1] in FakeTok.eos_ids:
            break
    say("prefill.continues", FakeTok().decode(P).endswith("The capital of France is") and o == want and st["prompt_tokens"] == len(P),
        f"prompt ends with the assistant's text, continuation equal to one token at a time {o == want}")
    o2, _ = chat(make_engine(ckpt), {"messages": m, "max_tokens": 30})
    o3, _ = chat(make_engine(ckpt), {"messages": m, "max_tokens": 30, "continue_final_message": False})
    say("prefill.not_given", o2 == o != o3, "not given = true; false: not continued")
    r = run(lambda: chat(make_engine(ckpt), {"messages": m[:1], "continue_final_message": True}))
    say("prefill.needs_assistant", isinstance(r, str) and r.startswith("ValueError"), str(r)[:70])
    keep = serve.Engine.enc
    serve.Engine.enc = lambda self, msgs, think: keep(self, msgs, think) + "<|im_end|>\n" if msgs and msgs[-1].get("role") == "assistant" else keep(self, msgs, think)
    try:
        o4, _ = chat(make_engine(ckpt), {"messages": m, "max_tokens": 30, "continue_final_message": True})
        caught("prefill.end_left_in", o4 != want, "the assistant turn closed before the reply")
    finally:
        serve.Engine.enc = keep


# ---- a choice: the reply is one of the given strings
def check_choice(ckpt):
    e = make_engine(ckpt)
    e.fake.leaf_every = 2
    m = [{"role": "user", "content": "pick"}]
    opts = ["yes", "no", "maybe later"]
    outs = []
    for text in ("nope, never", "maybe later", "yes"):
        script(e, text)
        o, _ = chat(e, {"messages": m, "max_tokens": 40, "guided_choice": opts})
        outs.append(e.parse(o, "chat")["content"])
    script(e, "no")
    o, _ = chat(e, {"messages": m, "max_tokens": 40, "structured_outputs": {"choice": opts}})
    outs.append(e.parse(o, "chat")["content"])
    say("choice.one_of", all(x in opts for x in outs) and outs[1:] == ["maybe later", "yes", "no"], f"{outs}")
    errs = [run(lambda q=q: chat(e, {"messages": m, **q})) for q in (
        {"guided_regex": "(?=a)"}, {"guided_grammar": "root ::= x"}, {"structured_outputs": {"structural_tag": "a"}}, {"guided_choice": []},
        {"guided_choice": ["a"], "response_format": {"type": "json_object"}}, {"guided_choice": ["a"], "guided_regex": "a"})]
    say("choice.refused", all(isinstance(x, str) and x.startswith(("ValueError", "RegexError", "GrammarError")) for x in errs),
        "; ".join(str(x)[:50] for x in errs))
    import grammar_constraint
    keep = grammar_constraint.of_request
    grammar_constraint.of_request = lambda req: None
    try:
        script(e, "nope, never")
        o, _ = chat(e, {"messages": m, "max_tokens": 40, "guided_choice": opts})
        caught("choice.ignored", e.parse(o, "chat")["content"] not in opts, f"{e.parse(o, 'chat')['content']!r}")
    finally:
        grammar_constraint.of_request = keep
        script(e, None)


# ---- objects: without properties any keys (a research step's args), with properties no other keys; a run of keys ends at max_tokens
def check_strict_obj(ckpt):
    import json_constraint as jc
    e = make_engine(ckpt)
    e.fake.leaf_every = 2
    h = Http(e)
    step = {"title": "research_step", "type": "object", "properties": {  # the research loop's step schema (default options)
        "report_append": {"type": "string"}, "report_revise": {"type": "array", "maxItems": 3, "items": {
            "type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}}, "required": ["old", "new"]}},
        "action": {"type": "string", "enum": ["tool", "finish"]}, "tool": {"type": "string"}, "args": {"type": "object"},
        "extract_goal": {"type": "string"}, "reason": {"type": "string"}}, "required": ["report_append", "action", "reason"]}
    try:
        def ask(schema, text, max_tokens=600):
            script(e, text)
            return h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": f"step {os.urandom(2).hex()}"}], "max_tokens": max_tokens,
                                                   "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}}})[1]
        good = {"report_append": "", "action": "tool", "tool": "search", "args": {"query": "CATL 2025 revenue", "max_results": 5}, "reason": "find the figure"}
        r = ask(step, json.dumps(good))
        v = run(lambda: json.loads(r["choices"][0]["message"]["content"]))
        say("strict_obj.args_keys", r["choices"][0]["finish_reason"] == "stop" and v == good and conforms(step, v),
            f"finish {r['choices'][0]['finish_reason']}, args {v.get('args') if isinstance(v, dict) else v}")
        closed = {**step, "properties": {**step["properties"], "args": {"type": "object", "properties": {"query": {"type": "string"}}}}}
        r = ask(closed, json.dumps({**good, "args": {"query": "q", "site": "x"}}))
        v = run(lambda: json.loads(r["choices"][0]["message"]["content"]))
        g = jc.Grammar(jc.compile_schema(closed["properties"]["args"]))
        say("strict_obj.props_closed", isinstance(v, dict) and v.get("args") == {"query": "q"} and not g.advance(g.start, b'{"query": "q", "s')
            and not g.advance(g.start, b'{"s'), f"finish {r['choices'][0]['finish_reason']}, args {v.get('args') if isinstance(v, dict) else v}")
        runaway = '{"report_append": "", "action": "tool", "tool": "search", "args": {' + ", ".join(f'"include_{i}": false' for i in range(400)) + '}, "reason": "r"}'
        r = ask(step, runaway)
        c = r["choices"][0]
        say("strict_obj.runaway_length", c["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 600
            and runaway.startswith(c["message"]["content"]) and isinstance(run(lambda: json.loads(c["message"]["content"])), str),
            f"finish {c['finish_reason']} after {r['usage']['completion_tokens']} tokens, the cut text returned as is")
        g = jc.Grammar(jc.compile_schema({"type": "object", "additionalProperties": False}))
        say("strict_obj.closed_bare_object", g.done(g.advance(g.start, b"{}")) and not g.advance(g.start, b'{"a"'),
            "additionalProperties false on an object without properties: {} only")
    finally:
        script(e, None)
        h.close()


def urllib_open(url):
    import urllib.request
    return urllib.request.urlopen(url, timeout=30)


def prompt_len(eng, msgs, tools=None):
    return len(FakeTok().encode(eng.enc(eng.with_tools(msgs, tools)[0], "chat")))


# ---- P3: usage reports the whole prompt and the reused part
def check_p3(ckpt):
    eng = make_engine(ckpt)
    h = Http(eng)
    try:
        def usage_ok(name, r, msgs, cached, tools=None):
            u, n = r.get("usage") or {}, prompt_len(eng, msgs, tools)
            ok = (u.get("prompt_tokens") == n and u.get("prompt_tokens_details", {}).get("cached_tokens") == cached
                  and u.get("completion_tokens") == len(r["stbl"]["ids"]) and u.get("total_tokens") == n + u.get("completion_tokens", -1))
            say(name, ok, f"usage {u}; prompt {n}, cached want {cached}, how {r['stbl']['how']!r}")
            return ok
        script(eng, "Fine.")
        m = [{"role": "user", "content": "plain"}]
        _, r = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 10, "stbl_ids": True})
        usage_ok("p3.fresh", r, m, 0)
        m = [SYS, {"role": "user", "content": "first"}]
        _, r = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 10, "stbl_ids": True})
        usage_ok("p3.prefix_new", r, m, 0)
        pre = len(FakeTok().encode(eng.E.prefix(m, "chat")))
        m = [SYS, {"role": "user", "content": "second"}]
        _, r = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 10, "stbl_ids": True})
        usage_ok("p3.prefix_hit", r, m, pre)
        o = r["stbl"]["ids"]
        m2 = m + [{"role": "assistant", "content": r["choices"][0]["message"]["content"]}, {"role": "user", "content": "third"}]
        _, r2 = h.post("/v1/chat/completions", {"messages": m2, "max_tokens": 10, "stbl_ids": True})
        usage_ok("p3.resumed", r2, m2, prompt_len(eng, m) + len(o) - 1)  # the session's tokens less the pending last one
        c, objs, _ = h.stream({"messages": m2 + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}], "max_tokens": 5,
                               "stream_options": {"include_usage": True}})
        u = next((x["usage"] for x in objs if isinstance(x, dict) and "usage" in x and not x.get("choices")), {})
        say("p3.stream_usage", "prompt_tokens_details" in u and u.get("total_tokens") == u.get("prompt_tokens", 0) + u.get("completion_tokens", 0),
            f"{u}")
        # counter-example: the old usage (the tokens fed this turn) on the resumed request
        import serve
        keep = serve.usage_of
        serve.usage_of = lambda st, n, *_: {"prompt_tokens": st["prefill_tokens"], "completion_tokens": n, "total_tokens": st["prefill_tokens"] + n}
        try:
            _, r3 = h.post("/v1/chat/completions", {"messages": m2 + [{"role": "assistant", "content": r2["choices"][0]["message"]["content"]},
                                                                     {"role": "user", "content": "fourth"}], "max_tokens": 5, "stbl_ids": True})
            caught("p3.fed_only", r3["usage"]["prompt_tokens"] != r3["stbl"]["prompt_tokens"], f"usage {r3['usage']}")
        finally:
            serve.usage_of = keep
    finally:
        h.close()


# ---- draft_accept_ratio: lenient acceptance of drafts
class EosNear(Model):
    """The stand-in model with the end token always second, 0.2 below the top (so a missed draft is often the end token)."""

    def logits(self, ctx):
        z = super().logits(ctx)
        z[EOS] = -30.0
        z[EOS] = z.max() - 0.2
        return z


def rows_of(eng, buf):
    """A round's full logit rows: buf itself, or (the light path's rows hold a few logits) the stand-in's rows of that forward."""
    return buf.copy() if isinstance(buf, np.ndarray) else np.array(eng.fake.last_rows)


def ratio_rule(z, t, r):
    """The ratio rule, written apart from serve's Choice: t's logit at least the top one + ln r, and not an end token."""
    z = np.asarray(z, np.float64)
    return t not in FakeTok.eos_ids and z[t] >= z.max() + np.log(r)


def replay_out(eng, out, r, sampler=None):
    """Along the turn just run on eng: (tokens other than the model's own pick in their true context, of them meeting the
    ratio rule and kept by the sampler's top_k / top_p)."""
    full = list(eng.fake.seq) + [out[-1]]
    P, off, ok = len(full) - len(out), 0, 0
    for i, t in enumerate(out):
        z = eng.model.logits(full[:P + i])
        own = sampler.pick(z, P + i) if sampler else int(np.argmax(z))
        if t != own:
            kept = sampler.kept(z.astype(np.float64) / sampler.T) if sampler else None
            off += 1
            ok += bool(ratio_rule(z, t, r) and (kept is None or t in kept))
    return off, ok


def rounds_ok(rec, r):
    """Each greedy round's decision against the rule: the drafts kept are the model's tokens or meet it; at the first one
    not kept, the model's token when it is the draft or the leaf there, else the draft meets the rule only if kept, the leaf
    (tried next) likewise, and both fail when the model's token comes out. (rounds checked, lenient leaves, first wrong)"""
    n, leaves = 0, 0
    for buf, toks, n_d, leaf, depth, g in rec:
        k = next((q for q in range(n_d) if toks[q + 1] != g[q]), n_d)
        for q in range(k):
            own = int(np.argmax(buf[q]))
            if toks[q + 1] != own and (not ratio_rule(buf[q], toks[q + 1], r) or (leaf and q == depth - 1 and toks[n_d + 1] == own)):
                return n, leaves, f"draft {q} kept against the rule (or over the model's own leaf)"
        if k == n_d:
            n += 1
            continue
        own, d = int(np.argmax(buf[k])), toks[k + 1]
        lt = toks[n_d + 1] if leaf and k == depth - 1 else None
        if own == lt:
            ok = g[k] == lt
        elif ratio_rule(buf[k], d, r):
            ok = False  # the draft meets it: it had to be kept
        elif lt is not None and ratio_rule(buf[k], lt, r):
            ok, leaves = g[k] == lt, leaves + 1
        else:
            ok = g[k] == own
        if not ok:
            return n, leaves, f"round at depth {k}: out {g[k]}, model {own}, draft {d}, leaf {lt}"
        n += 1
    return n, leaves, None


def check_lenient(ckpt):
    import json_constraint
    import serve
    msgs = [{"role": "user", "content": "lenient drafts"}]
    # ratio 1 (and not given): the plain greedy path, no full logits, the same ids as one token a forward
    e = make_engine(ckpt)
    e.fake.leaf_every = 2
    a, sa = chat(e, {"messages": msgs, "max_tokens": 80})
    full0, ch0 = e.fake.full, e.last_choice
    b, sb = chat(e, {"messages": msgs, "max_tokens": 80, "draft_accept_ratio": 1})
    n0 = make_engine(ckpt)
    n0.fake.max_drafts = 0
    c, _ = chat(n0, {"messages": msgs, "max_tokens": 80})
    say("lenient.ratio_1_plain_path", a == b == c and e.fake.full == 0 and e.fake.logit_at_calls == 0 and ch0 is None
        and e.last_choice is None and "lenient_tokens" not in sa and "lenient_tokens" not in sb,
        f"not given / 1 / one token a forward equal {a == b == c} ({len(a)} ids); full-logit forwards {full0}, {e.fake.full}; "
        f"stbl_logit_at calls {e.fake.logit_at_calls}")
    req_s = {"messages": msgs, "max_tokens": 60, "temperature": 0.9, "top_k": 8, "seed": 5}
    s1, _ = chat(e, req_s)
    s2, _ = chat(e, {**req_s, "draft_accept_ratio": 1.0})
    s3, _ = chat(n0, req_s)
    say("lenient.ratio_1_sampling", s1 == s2 == s3 and e.last_choice.r is None, f"sampled, ratio not given / 1 / one token a forward equal {s1 == s2 == s3}")
    # below 1: every token taken off the model's own pick meets the rule, their count is lenient_tokens; each round's decision
    prompts = ["lenient drafts", "a second prompt here", "and a third, longer prompt for more rounds"]
    tpp = {}
    for knobs in ({}, {"miss_rank": 2, "leaf_rank": 1}):
        for r in (1.0, 0.7, 0.5, 0.3):
            toks, passes, len_n, info, all_ok = 0, 0, 0, [], True
            for pr in prompts:
                ee = make_engine(ckpt)
                ee.fake.leaf_every = 2
                for kk, v in knobs.items():
                    setattr(ee.fake, kk, v)
                rec, keep = [], serve.Choice.round

                def rec_round(self, buf, tk, n_d, leaf, depth, p, nx):
                    g = keep(self, buf, tk, n_d, leaf, depth, p, nx)
                    rec.append((rows_of(ee, buf), list(tk), n_d, leaf, depth, list(g)))
                    return g
                serve.Choice.round = rec_round
                try:
                    out, st = chat(ee, {"messages": [{"role": "user", "content": pr}], "max_tokens": 150, "draft_accept_ratio": r})
                finally:
                    serve.Choice.round = keep
                toks, passes = toks + len(out) - 1, passes + st["passes"]
                if r < 1:
                    off, ok = replay_out(ee, out, r)
                    n, leaves, bad = rounds_ok(rec, r)
                    len_n += st["lenient_tokens"]
                    good = off == ok == st["lenient_tokens"] and bad is None and n == len(rec)
                    all_ok &= good
                    info.append(f"{st['lenient_tokens']}/{off}/{ok} lenient leaves {leaves}" + (f" {bad}" if bad else ""))
            tpp[(bool(knobs), r)] = toks / passes
            if r < 1:
                say(f"lenient.rule_{'leaf' if knobs else 'chain'}_{r}", all_ok and len_n > 0,
                    f"lenient / off the model's pick / meeting the rule: {'; '.join(info)}; tokens a forward {toks / passes:.2f} ({len_n} lenient)")
    say("lenient.more_per_forward", tpp[(False, 0.3)] > tpp[(False, 1.0)] and tpp[(True, 0.3)] > tpp[(True, 1.0)],
        "tokens a verify forward: " + ", ".join(f"{'leaf' if kn else 'chain'} {r}: {v:.2f}" for (kn, r), v in tpp.items()))
    # sampling below 1: tokens off the sample meet the rule and top_k
    es = make_engine(ckpt)
    es.fake.leaf_every = 2
    out, st = chat(es, {**req_s, "max_tokens": 150, "draft_accept_ratio": 0.5})
    off, ok = replay_out(es, out, 0.5, serve.Sampler(0.9, 8, 1.0, 5, 0))
    say("lenient.sampling", off == ok == st["lenient_tokens"] and off > 0, f"{len(out)} ids, lenient {st['lenient_tokens']}, off the sample {off}, meeting the rule {ok}")
    # response_format: lenient tokens stay in the grammar
    ej = make_engine(ckpt)
    ej.fake.leaf_every = 2
    rf = {"type": "json_object"}
    out, st = chat(ej, {"messages": msgs, "max_tokens": 120, "draft_accept_ratio": 0.3, "response_format": rf})
    cons = serve.Constraint(json_constraint.response_format(rf), FakeTok(), FakeTok.eos_ids)
    stt, allowed = cons.state, True
    for t in out:
        if not cons.allowed(stt, t):
            allowed = False
            break
        stt = cons.next(stt, t)
    say("lenient.response_format", allowed, f"{len(out)} ids all allowed {allowed}, lenient {st['lenient_tokens']}")
    # the server's default, HTTP usage, bad values
    ed = make_engine(ckpt)
    ed.fake.leaf_every = 2
    ed.accept_ratio = 0.5
    d1, sd1 = chat(ed, {"messages": msgs, "max_tokens": 80})
    d2, sd2 = chat(ed, {"messages": msgs, "max_tokens": 80, "draft_accept_ratio": 1})
    say("lenient.server_default", sd1.get("draft_accept_ratio") == 0.5 and d2 == a and "lenient_tokens" not in sd2,
        f"--draft-accept-ratio 0.5: request without it lenient {sd1.get('lenient_tokens')}; request 1 equal to plain {d2 == a}")
    h = Http(make_engine(ckpt))
    try:
        h_eng = serve.Handler.eng
        h_eng.fake.leaf_every = 2
        body = {"messages": msgs, "max_tokens": 80, "draft_accept_ratio": 0.4, "stbl_ids": True}
        _, r1 = h.post("/v1/chat/completions", body)
        u, s = r1.get("usage", {}), r1.get("stbl", {})
        _, r0 = h.post("/v1/chat/completions", {**body, "draft_accept_ratio": None})
        c2, objs, _ = h.stream({**body, "stream_options": {"include_usage": True}})
        us = next((x["usage"] for x in objs if isinstance(x, dict) and "usage" in x and not x.get("choices")), {})
        ss = next((x["stbl"] for x in objs if isinstance(x, dict) and "stbl" in x), {})
        _, rn = h.post("/v1/chat/completions", {**body, "n": 2})
        _, ra = h.post("/v1/messages", {"messages": msgs, "max_tokens": 80, "draft_accept_ratio": 0.4})
        _, rc = h.post("/v1/completions", {"prompt": "abc", "max_tokens": 40, "draft_accept_ratio": 0.4})
        ok = (u.get("lenient_tokens") == s.get("lenient_tokens") and isinstance(u.get("lenient_tokens"), int)
              and "lenient_tokens" not in r0.get("usage", {}) and "lenient_tokens" not in r0.get("stbl", {})
              and us.get("lenient_tokens") == ss.get("lenient_tokens") is not None
              and rn["usage"].get("lenient_tokens") == sum(x["lenient_tokens"] for x in rn["stbl"]["choices"])
              and "lenient_tokens" in ra.get("usage", {}) and "lenient_tokens" in rc.get("usage", {}))
        say("lenient.usage", ok, f"chat {u.get('lenient_tokens')} (stbl {s.get('lenient_tokens')}), stream {us.get('lenient_tokens')} "
            f"(stbl {ss.get('lenient_tokens')}), "
            f"n 2 {rn['usage'].get('lenient_tokens')}, messages {ra.get('usage', {}).get('lenient_tokens')}, "
            f"completions {rc.get('usage', {}).get('lenient_tokens')}, not given: {r0.get('usage')}")
        codes = [h.post("/v1/chat/completions", {**body, "draft_accept_ratio": v})[0] for v in (0, 1.5, -0.2, "0.5", True)]
        say("lenient.bad_values", codes == [400] * 5, f"0, 1.5, -0.2, \"0.5\", true: {codes}")
    finally:
        h.close()
    args = [run(lambda v=v: serve.ratio_arg(v)) for v in ("0.5", "1", "0", "2", "x", "nan")]
    say("lenient.server_arg", args[:2] == [0.5, 1.0] and all(isinstance(x, str) and "ArgumentTypeError" in x for x in args[2:]), f"{args}")

    # counter-examples
    def lenient_run(r=0.3, knobs=None, model=None, n_prompts=3):
        res = []
        for pr in prompts[:n_prompts]:
            ee = make_engine(ckpt, model() if model else None)
            ee.fake.leaf_every = 2
            for kk, v in (knobs or {}).items():
                setattr(ee.fake, kk, v)
            rec, keep = [], serve.Choice.round

            def rec_round(self, buf, tk, n_d, leaf, depth, p, nx):
                g = keep(self, buf, tk, n_d, leaf, depth, p, nx)
                rec.append((rows_of(ee, buf), list(tk), n_d, leaf, depth, list(g)))
                return g
            serve.Choice.round = rec_round
            try:
                out, st = chat(ee, {"messages": [{"role": "user", "content": pr}], "max_tokens": 150, "draft_accept_ratio": r})
            finally:
                serve.Choice.round = keep
            off, ok = replay_out(ee, out, r)
            res.append((off == ok == st["lenient_tokens"], rounds_ok(rec, r)[2] is None, st["lenient_tokens"]))
        return all(x[0] for x in res), all(x[1] for x in res), [x[2] for x in res]

    def swap(name, fn, check):
        keep = serve.Choice.__dict__[name]
        setattr(serve.Choice, name, fn)
        try:
            return check()
        finally:
            setattr(serve.Choice, name, keep)
    tok_ok, _, n = swap("loose", lambda self, row, t, state: t not in self.eos, lenient_run)
    caught("lenient.no_ratio", not tok_ok, f"any draft taken: lenient {n}")
    orig_took = serve.Choice.__dict__["took"]

    def took_uncounted(self, rows):
        before = self.lenient
        orig_took(self, rows)
        self.lenient = before
    tok_ok, _, n = swap("took", took_uncounted, lenient_run)
    caught("lenient.not_counted", not tok_ok, f"lenient_tokens {n}")
    keep_ro = serve.Engine.ratio_of
    serve.Engine.ratio_of = lambda self, req: 1.0 if keep_ro(self, req) is None else keep_ro(self, req)
    try:
        ex = make_engine(ckpt)
        ex.fake.leaf_every = 2
        chat(ex, {"messages": msgs, "max_tokens": 80})
        caught("lenient.choice_at_1", ex.fake.full > 0 or ex.fake.logit_at_calls > 0,
               f"full-logit forwards {ex.fake.full}, stbl_logit_at calls {ex.fake.logit_at_calls}")
    finally:
        serve.Engine.ratio_of = keep_ro

    def draft_only(self, buf, g, toks, q, n_d, leaf, depth, state=None):
        lt = toks[n_d + 1] if leaf and q == depth - 1 else None
        if g[q] in (toks[q + 1], lt) or not self.loose(buf[q], toks[q + 1], state):
            return False
        g[q] = toks[q + 1]
        self.loose_rows.add(q)
        return True
    _, rounds_good, n = swap("loosen", draft_only, lambda: lenient_run(0.3, {"miss_rank": 2, "leaf_rank": 1}))
    caught("lenient.leaf_never", not rounds_good, f"lenient {n}")

    def before_exact(self, buf, g, toks, q, n_d, leaf, depth, state=None):
        if self.loose(buf[q], toks[q + 1], state):
            g[q] = toks[q + 1]
            self.loose_rows.add(q)
            return True
        return False
    _, rounds_good, n = swap("loosen", before_exact, lambda: lenient_run(0.3))
    caught("lenient.before_exact_leaf", not rounds_good, f"lenient {n}")
    tok_ok, rounds_good, n = lenient_run(0.3, None, EosNear)
    say("lenient.end_token_refused", tok_ok and rounds_good, f"the end token always second, 0.2 below the top: lenient {n}")
    keep_bs = serve.before_stop
    serve.before_stop = lambda d, n_d, stop: n_d  # (an end-token draft is otherwise not verified at all: the check needs it verified)
    try:
        tok_ok, _, n = swap("loose", lambda self, row, t, state: float(row[t]) >= float(row.max()) + self.ln_r, lambda: lenient_run(0.3, None, EosNear))
    finally:
        serve.before_stop = keep_bs
    caught("lenient.end_token", not tok_ok, f"end tokens not refused: lenient {n}")


# ---- /v1/responses (OpenAI Responses API) on the chat path
RTOOLS = [{"type": "function", "name": "get_weather", "description": "the weather of a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}]


def sse_events(raw):
    """(event name, data object) of a raw event stream (comment lines skipped)."""
    res = []
    for block in raw.split("\n\n"):
        lines = [ln for ln in block.split("\n") if ln and not ln.startswith(":")]
        name = next((ln[7:] for ln in lines if ln.startswith("event: ")), None)
        data = next((ln[6:] for ln in lines if ln.startswith("data: ")), None)
        if data is not None:
            res.append((name, json.loads(data) if data != "[DONE]" else data))
    return res


def chat_ref(ckpt, req, script_text=None):
    """(message, out, stats) of a chat request on a new engine: what a Responses request must give."""
    e = make_engine(ckpt, prefix_min=10 ** 6)
    if script_text is not None:
        script(e, script_text)
    think = e.think_of(req)
    out, st = chat(e, req)
    return e.parse(out, think, req.get("tools")), out, st


def stream_ok(evs, final):
    """The Responses stream rules: created, in_progress first, completed / incomplete last; sequence numbers 0, 1, ...; each
    output item added then done, in order; deltas joined = the done texts = the items' texts; the done items = final output."""
    types = [d.get("type") for _, d in evs]
    seq_ok = [d.get("sequence_number") for _, d in evs] == list(range(len(evs))) and all(n == d.get("type") for n, d in evs)
    ends = types[:2] == ["response.created", "response.in_progress"] and types[-1] in ("response.completed", "response.incomplete")
    added = [d["output_index"] for _, d in evs if d["type"] == "response.output_item.added"]
    done = [d for _, d in evs if d["type"] == "response.output_item.done"]
    items_ok = added == list(range(len(final["output"]))) and [d["output_index"] for d in done] == added and [d["item"] for d in done] == final["output"]
    text_ok = True
    for it in final["output"]:
        if it["type"] == "custom_tool_call":
            j = "".join(d["delta"] for _, d in evs if d["type"] == "response.custom_tool_call_input.delta" and d["item_id"] == it["id"])
            fin = [d["input"] for _, d in evs if d["type"] == "response.custom_tool_call_input.done" and d["item_id"] == it["id"]]
            text_ok &= fin == [j] == [it["input"]]
        elif it["type"] == "function_call":
            j = "".join(d["delta"] for _, d in evs if d["type"] == "response.function_call_arguments.delta" and d["item_id"] == it["id"])
            fin = [d["arguments"] for _, d in evs if d["type"] == "response.function_call_arguments.done" and d["item_id"] == it["id"]]
            text_ok &= fin == [j] == [it["arguments"]]
        else:
            kind = "output_text" if it["type"] == "message" else "reasoning_text"
            j = "".join(d["delta"] for _, d in evs if d["type"] == f"response.{kind}.delta" and d["item_id"] == it["id"])
            fin = [d["text"] for _, d in evs if d["type"] == f"response.{kind}.done" and d["item_id"] == it["id"]]
            text_ok &= fin == [j] == [it["content"][0]["text"]]
    return seq_ok and ends and items_ok and text_ok, f"{len(evs)} events, sequence {seq_ok}, ends {ends}, items {items_ok}, texts {text_ok}"


def check_responses(ckpt):
    import responses_api
    import serve
    eng = make_engine(ckpt)
    eng.fake.leaf_every = 2
    h = Http(eng)
    serve.Handler.resp_store = responses_api.Store(64)

    def post(body):
        return h.post("/v1/responses", body)

    def out_text(r):
        return "".join(p["text"] for it in r["output"] if it["type"] == "message" for p in it["content"])
    try:
        # plain: instructions + a string input = chat with a system message
        c, r = post({"instructions": "Be brief.", "input": "hello there", "max_output_tokens": 24})
        m, out, st = chat_ref(ckpt, {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hello there"}], "max_tokens": 24})
        u, rid1 = r.get("usage") or {}, r.get("id")
        say("responses.plain", c == 200 and r["object"] == "response" and out_text(r) == m["content"] and u.get("input_tokens") == st["prompt_tokens"]
            and u.get("output_tokens") == len(out) and u.get("total_tokens") == st["prompt_tokens"] + len(out)
            and r["status"] == ("completed" if st["eos"] else "incomplete"),
            f"code {c}, status {r.get('status')}, text equal {out_text(r) == m['content']}, usage {u}")
        # developer and system items after the instructions: one system message
        c, r2 = post({"instructions": "A.", "input": [{"role": "developer", "content": "B."},
                                                     {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}], "max_output_tokens": 20})
        m2, _, _ = chat_ref(ckpt, {"messages": [{"role": "system", "content": "A.\n\nB."}, {"role": "user", "content": "hi"}], "max_tokens": 20})
        say("responses.system_merged", c == 200 and out_text(r2) == m2["content"], f"code {c}")
        # previous_response_id: the stored conversation goes first (its instructions do not), only the new part is prefilled
        c, r3 = post({"previous_response_id": r["id"], "input": "and then?", "max_output_tokens": 20})
        conv = [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": out_text(r)}, {"role": "user", "content": "and then?"}]
        m3, _, st3 = chat_ref(ckpt, {"messages": conv, "max_tokens": 20})
        say("responses.previous", c == 200 and out_text(r3) == m3["content"] and r3["previous_response_id"] == r["id"],
            f"code {c}, how {r3.get('stbl', {}).get('how')!r}, text equal {out_text(r3) == m3['content']}")
        c, r4 = post({"previous_response_id": r3["id"], "input": "more", "max_output_tokens": 20})
        s4 = r4.get("stbl") or {}
        say("responses.previous_resumed", c == 200 and s4.get("how", "").startswith("resumed") and s4["prefill_tokens"] < r4["usage"]["input_tokens"],
            f"how {s4.get('how')!r}, prefilled {s4.get('prefill_tokens')} of {r4['usage']['input_tokens']}, cached {r4['usage']['input_tokens_details']}")
        # stored: GET, DELETE; store false: not kept
        c1, g = h.get(f"/v1/responses/{r3['id']}")
        c, r5 = post({"input": "not kept", "store": False, "max_output_tokens": 4})
        c2, _ = h.get(f"/v1/responses/{r5['id']}")
        c3, e3 = post({"previous_response_id": r5["id"], "input": "x"})
        c4, d = h.delete(f"/v1/responses/{r3['id']}")
        c5, _ = h.get(f"/v1/responses/{r3['id']}")
        say("responses.store", c1 == 200 and g["id"] == r3["id"] and g["output"] == r3["output"] and c2 == 404 and c3 == 400
            and "not found" in e3["error"]["message"] and c4 == 200 and d.get("deleted") is True and c5 == 404,
            f"GET {c1}, store false GET {c2}, previous {c3} {e3['error']['message']!r}, DELETE {c4}, GET after {c5}")
        # tools: a call, then its output (by previous_response_id, and as the whole history)
        text = "Let me check.\n\n" + call_text("get_weather", [("city", "Irvine"), ("days", "3")])
        script(eng, text)
        c, r6 = post({"input": "weather?", "tools": RTOOLS, "max_output_tokens": 200})
        script(eng, None)
        fc = [it for it in r6["output"] if it["type"] == "function_call"]
        say("responses.function_call", c == 200 and len(fc) == 1 and fc[0]["name"] == "get_weather" and json.loads(fc[0]["arguments"]) == {"city": "Irvine", "days": 3}
            and fc[0]["call_id"].startswith("call_") and out_text(r6) == "Let me check." and r6["status"] == "completed",
            f"items {[it['type'] for it in r6['output']]}, {fc[0]['arguments'] if fc else None}")
        ctools = [{"type": "function", "function": {k: v for k, v in t.items() if k != "type"}} for t in RTOOLS]
        cid = fc[0]["call_id"]
        hist = [{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "Let me check.", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "get_weather", "arguments": fc[0]["arguments"]}}]},
                {"role": "tool", "tool_call_id": cid, "content": "20 C"}]
        m7, _, _ = chat_ref(ckpt, {"messages": hist, "tools": ctools, "max_tokens": 30})
        c, r7 = post({"previous_response_id": r6["id"], "input": [{"type": "function_call_output", "call_id": cid, "output": "20 C"}], "tools": RTOOLS, "max_output_tokens": 30})
        items = [{"role": "user", "content": "weather?"}, {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Let me check."}]},
                 {"type": "function_call", "call_id": cid, "name": "get_weather", "arguments": fc[0]["arguments"]},
                 {"type": "function_call_output", "call_id": cid, "output": "20 C"}]
        c8, r8 = post({"input": items, "tools": RTOOLS, "max_output_tokens": 30, "store": False})
        say("responses.tool_output", c == 200 and c8 == 200 and out_text(r7) == m7["content"] == out_text(r8)
            and (r7.get("stbl") or {}).get("how", "").startswith("resumed"),
            f"by previous id: how {(r7.get('stbl') or {}).get('how')!r}; as items: equal {out_text(r8) == m7['content']}")
        # reasoning: effort -> thinking, the reasoning as a reasoning item; "none" -> no thinking
        script(eng, "think a while\n</think>\n\nThe answer.")
        c, r9 = post({"input": "q?", "reasoning": {"effort": "medium", "summary": "auto"}, "max_output_tokens": 80})
        script(eng, None)
        rs = [it for it in r9["output"] if it["type"] == "reasoning"]
        n_think = len(FakeTok().encode("think a while\n"))
        say("responses.reasoning", c == 200 and len(rs) == 1 and rs[0]["content"][0]["text"] == "think a while" and out_text(r9) == "The answer."
            and r9["usage"]["output_tokens_details"]["reasoning_tokens"] == n_think,
            f"items {[it['type'] for it in r9['output']]}, reasoning tokens {r9['usage']['output_tokens_details']}")
        c, r10 = post({"input": "q?", "reasoning": {"effort": "none"}, "max_output_tokens": 20})
        m10, _, _ = chat_ref(ckpt, {"messages": [{"role": "user", "content": "q?"}], "max_tokens": 20, "chat_template_kwargs": {"enable_thinking": False}})
        say("responses.effort_none", c == 200 and out_text(r10) == m10["content"] and not any(it["type"] == "reasoning" for it in r10["output"]), f"code {c}")
        # text.format json_schema; max_output_tokens cut
        sch = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
        script(eng, "nope, no JSON")
        c, r11 = post({"input": "json", "text": {"format": {"type": "json_schema", "name": "x", "schema": sch, "strict": True}}, "max_output_tokens": 40})
        script(eng, None)
        v = run(lambda: json.loads(out_text(r11)))
        say("responses.json_schema", c == 200 and isinstance(v, dict) and conforms(sch, v), f"{out_text(r11)!r}")
        script(eng, "a long answer that goes on")
        c, r12 = post({"input": "x", "max_output_tokens": 3})
        script(eng, None)
        say("responses.incomplete", c == 200 and r12["status"] == "incomplete" and r12["incomplete_details"] == {"reason": "max_output_tokens"}
            and r12["output"][-1]["status"] == "incomplete", f"{r12['status']} {r12['incomplete_details']}")
        # forced calls: required with parallel_tool_calls false is one call; a named function
        two = '[{"name": "get_weather", "parameters": {"city": "a"}}, {"name": "get_weather", "parameters": {"city": "b"}}]'
        script(eng, two)
        c, r13 = post({"input": "w", "tools": RTOOLS, "tool_choice": "required", "parallel_tool_calls": False, "max_output_tokens": 200})
        script(eng, two)
        c2, r13b = post({"input": "w", "tools": RTOOLS, "tool_choice": "required", "max_output_tokens": 200})
        script(eng, "Sure.")
        c3, r14 = post({"input": "w", "tools": RTOOLS, "tool_choice": {"type": "function", "name": "get_weather"}, "max_output_tokens": 200})
        script(eng, None)
        n = [sum(it["type"] == "function_call" for it in x["output"]) for x in (r13, r13b, r14)]
        say("responses.forced", [c, c2, c3] == [200] * 3 and n == [1, 2, 1], f"calls: one at a time {n[0]}, parallel {n[1]}, named {n[2]}")
        # streams: the event rules, and the same output as without a stream
        for name, body, txt in (("text", {"input": "hello there", "instructions": "Be brief.", "max_output_tokens": 24}, None),
                                ("tool", {"input": "weather?", "tools": RTOOLS, "max_output_tokens": 200}, text),
                                ("reasoning", {"input": "q?", "reasoning": {"effort": "medium"}, "max_output_tokens": 80}, "think a while\n</think>\n\nThe answer."),
                                ("cut", {"input": "x", "max_output_tokens": 3}, "a long answer")):
            script(eng, txt)
            c, ns = post({**body, "store": False})
            script(eng, txt)
            c2, raw = h.post("/v1/responses", {**body, "stream": True, "store": False}, raw=True)
            script(eng, None)
            evs = sse_events(raw)
            fin = evs[-1][1]["response"] if evs and isinstance(evs[-1][1], dict) and "response" in evs[-1][1] else {"output": []}
            ok, detail = stream_ok(evs, fin)
            strip = lambda o: [{k: v for k, v in it.items() if k not in ("id", "call_id")} for it in o]  # noqa: E731
            same = strip(fin["output"]) == strip(ns["output"]) and fin.get("usage", {}).get("output_tokens") == ns["usage"]["output_tokens"]
            say(f"responses.stream_{name}", c2 == 200 and ok and same, f"{detail}; same output as not streamed {same}")
        # tools the API's own servers run: skipped (not echoed, listed in stbl), the answer the one without them; strict: 400
        body = {"input": "weather?", "tools": [{"type": "web_search"}] + RTOOLS + [{"type": "mcp", "server_label": "x"}], "max_output_tokens": 30, "store": False}
        c, rs1 = post(body)
        c2, rs2 = post({**body, "tools": RTOOLS})
        serve.Handler.strict_tools = True
        c3, rs3 = post(body)
        serve.Handler.strict_tools = False
        say("responses.builtin_skipped", c == c2 == 200 and out_text(rs1) == out_text(rs2) and rs1["tools"] == RTOOLS
            and rs1["stbl"].get("skipped_tools") == ["web_search", "mcp"] and c3 == 400 and "web_search" in rs3["error"]["message"],
            f"codes {c}, {c2}; echoed {[t['type'] for t in rs1.get('tools', [])]}, skipped {rs1.get('stbl', {}).get('skipped_tools')}; "
            f"strict {c3} {rs3.get('error', {}).get('message', '')[:60]!r}")
        # custom (freeform) tools: a function of one string "input"; the call comes back as custom_tool_call
        ctool = [{"type": "custom", "name": "apply_patch", "description": "edit files"}]
        patch = "*** Begin Patch\n*** Update File: a.py\n-x\n+y\n*** End Patch"
        script(eng, call_text("apply_patch", [("input", patch)]))
        c, rc = post({"input": "fix a.py", "tools": ctool, "max_output_tokens": 300})
        script(eng, None)
        cc = [it for it in rc["output"] if it["type"] == "custom_tool_call"]
        say("responses.custom_call", c == 200 and len(cc) == 1 and cc[0]["name"] == "apply_patch" and cc[0]["input"] == patch, f"{cc}")
        shim = [{"type": "function", "function": {"name": "apply_patch", "description": "edit files", "parameters": responses_api.CUSTOM_PARAMS}}]
        hc = [{"role": "user", "content": "fix a.py"}, {"role": "assistant", "content": "", "tool_calls": [{"id": cc[0]["call_id"], "type": "function",
              "function": {"name": "apply_patch", "arguments": json.dumps({"input": patch})}}]}, {"role": "tool", "tool_call_id": cc[0]["call_id"], "content": "done"}]
        mc, _, _ = chat_ref(ckpt, {"messages": hc, "tools": shim, "max_tokens": 20})
        c, rc2 = post({"previous_response_id": rc["id"], "input": [{"type": "custom_tool_call_output", "call_id": cc[0]["call_id"], "output": "done"}],
                       "tools": ctool, "max_output_tokens": 20})
        c3, rc3 = post({"input": [{"role": "user", "content": "fix a.py"}, {"type": "custom_tool_call", "call_id": cc[0]["call_id"], "name": "apply_patch", "input": patch},
                                  {"type": "web_search_call", "id": "ws_1", "status": "completed"},
                                  {"type": "custom_tool_call_output", "call_id": cc[0]["call_id"], "output": "done"}], "tools": ctool, "max_output_tokens": 20, "store": False})
        say("responses.custom_output", c == c3 == 200 and out_text(rc2) == mc["content"] == out_text(rc3)
            and (rc2.get("stbl") or {}).get("how", "").startswith("resumed"), f"how {(rc2.get('stbl') or {}).get('how')!r}, as items equal {out_text(rc3) == mc['content']}")
        script(eng, call_text("apply_patch", [("input", patch)]))
        c, raw = h.post("/v1/responses", {"input": "fix a.py", "tools": ctool, "max_output_tokens": 300, "stream": True, "store": False}, raw=True)
        script(eng, None)
        evs = sse_events(raw)
        ok, detail = stream_ok(evs, evs[-1][1]["response"])
        say("responses.custom_stream", ok and [it["input"] for it in evs[-1][1]["response"]["output"] if it["type"] == "custom_tool_call"] == [patch], detail)
        # namespace: its functions as <namespace>__<name>; the call comes back with name and namespace
        ntool = [{"type": "namespace", "name": "fs", "description": "files", "tools": [{"type": "function", "name": "read", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}}}, {"type": "web_search"}]}]
        script(eng, call_text("fs__read", [("path", "a.py")]))
        c, rn = post({"input": "read a.py", "tools": ntool, "max_output_tokens": 200})
        script(eng, None)
        fn = [it for it in rn["output"] if it["type"] == "function_call"]
        hn = {"input": [{"role": "user", "content": "read a.py"}, {"type": "function_call", "call_id": fn[0]["call_id"] if fn else "c", "name": "read",
                                                                  "namespace": "fs", "arguments": '{"path": "a.py"}'},
                        {"type": "function_call_output", "call_id": fn[0]["call_id"] if fn else "c", "output": "x = 1"}], "tools": ntool, "max_output_tokens": 20, "store": False}
        c2, rn2 = post(hn)
        c3, rn3 = post({"previous_response_id": rn["id"], "input": hn["input"][2:], "tools": ntool, "max_output_tokens": 20})
        say("responses.namespace", c == c2 == c3 == 200 and len(fn) == 1 and fn[0]["name"] == "read" and fn[0].get("namespace") == "fs"
            and out_text(rn2) == out_text(rn3), f"{fn}, history as items = by previous id {out_text(rn2) == out_text(rn3)}")
        # what is not taken: a 400 in OpenAI's error format
        bad = [{"input": "x", "tools": [{"type": "function"}]}, {"input": "x", "background": True}, {"input": "x", "previous_response_id": "resp_nope"},
               {"input": "x", "tools": RTOOLS, "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": []}},
               {"input": [{"type": "local_shell_call", "call_id": "c", "action": {}}]}, {"input": "x", "text": {"format": {"type": "grammar"}}},
               {"input": "x", "model": "no-such-model"}, {"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]}]
        codes = [post(b) for b in bad]
        say("responses.refused", [c for c, _ in codes] == [400] * 6 + [404, 400] and all("message" in (r.get("error") or {}) for _, r in codes),
            f"{[(c, (r.get('error') or {}).get('message', '')[:40]) for c, r in codes]}")
        # counter-examples
        keep = responses_api.to_messages

        def unmerged(items, dev="system"):  # every function_call its own assistant message
            msgs = []
            for it in items:
                if it.get("type") == "function_call":
                    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": it["call_id"], "type": "function",
                                                                                   "function": {"name": it["name"], "arguments": it["arguments"]}}]})
                else:
                    msgs += keep([it], dev)
            return msgs
        responses_api.to_messages = unmerged
        try:
            c, r = post({"input": items, "tools": RTOOLS, "max_output_tokens": 30, "store": False})
            caught("responses.calls_not_merged", out_text(r) != m7["content"], f"code {c}")
        finally:
            responses_api.to_messages = keep
        keep = responses_api.to_chat

        def carried(req, store, tm, dev="system"):  # the previous response's instructions carried over
            ch, conv = keep(req, store, tm, dev)
            if req.get("previous_response_id"):
                ch["messages"] = [{"role": "system", "content": "Be brief."}] + ch["messages"]
            return ch, conv
        responses_api.to_chat = carried
        try:
            c, r = post({"previous_response_id": rid1, "input": "and then?", "max_output_tokens": 20})
            caught("responses.instructions_carried", c != 200 or out_text(r) != m3["content"], f"code {c}")
        finally:
            responses_api.to_chat = keep
        keep = responses_api.Events.send

        def no_seq(self, typ, **f):
            self.h.event(typ, {"type": typ, "sequence_number": 0, **f})
        responses_api.Events.send = no_seq
        try:
            c, raw = h.post("/v1/responses", {"input": "hi", "stream": True, "store": False, "max_output_tokens": 8}, raw=True)
            evs = sse_events(raw)
            caught("responses.stream_sequence", not stream_ok(evs, evs[-1][1]["response"])[0], f"{len(evs)} events")
        finally:
            responses_api.Events.send = keep
        serve.Handler.resp_store = responses_api.Store(0)
        c, r0 = post({"input": "kept?", "max_output_tokens": 4})
        c2, _ = post({"previous_response_id": r0["id"], "input": "x"})
        caught("responses.not_stored", c2 == 400, f"previous of a response not kept: {c2}")
        serve.Handler.resp_store = responses_api.Store(64)
        keep = responses_api.ToolMap.__init__

        def refuse(self, tools, strict=False):  # every tool type but function a 400 (the first version)
            keep(self, tools, True)
        responses_api.ToolMap.__init__ = refuse
        try:
            c, _ = post({"input": "weather?", "tools": [{"type": "web_search"}] + RTOOLS, "max_output_tokens": 8})
            caught("responses.builtin_refused", c != 200, f"code {c}")
        finally:
            responses_api.ToolMap.__init__ = keep
    finally:
        script(eng, None)
        serve.Handler.resp_store = responses_api.Store(256)
        h.close()


# ---- /v1/messages (Anthropic): tool_choice, thinking budget, stop_sequences, sampling, stream usage
ATOOLS = [{"name": "get_weather", "description": "the weather of a city",
           "input_schema": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}]


def check_anthropic(ckpt):
    import serve
    eng = make_engine(ckpt)
    eng.fake.leaf_every = 2
    h = Http(eng)
    m = [{"role": "user", "content": "weather?"}]

    def ask(text, **body):
        script(eng, text)
        try:
            return h.post("/v1/messages", {"messages": m, "max_tokens": 300, "tools": ATOOLS, **body})
        finally:
            script(eng, None)

    def uses(r):
        return [b for b in r.get("content", []) if b["type"] == "tool_use"]

    def text(r):
        return "".join(b["text"] for b in r.get("content", []) if b["type"] == "text")
    two = '[{"name": "get_weather", "parameters": {"city": "a"}}, {"name": "get_weather", "parameters": {"city": "b"}}]'
    try:
        c1, r1 = ask("Sure, let me look.", tool_choice={"type": "any"})
        c2, r2 = ask("Sure, let me look.", tool_choice={"type": "tool", "name": "get_weather"})
        c3, r3 = ask(call_text("get_weather", [("city", "Irvine")]), tool_choice={"type": "none"})
        c4, r4 = ask(two, tool_choice={"type": "any", "disable_parallel_tool_use": True})
        c5, r5 = ask(two, tool_choice={"type": "any"})
        c6, r6 = ask(call_text("get_weather", [("city", "a")]) + "\n" + call_text("get_weather", [("city", "b")]),
                     tool_choice={"type": "auto", "disable_parallel_tool_use": True})
        say("anthropic.tool_choice", [c1, c2, c3, c4, c5, c6] == [200] * 6 and len(uses(r1)) >= 1 and r1["stop_reason"] == "tool_use"
            and len(uses(r2)) == 1 and uses(r2)[0]["name"] == "get_weather" and not uses(r3) and "<tool_call>" in text(r3)
            and [len(uses(r)) for r in (r4, r5, r6)] == [1, 2, 1],
            f"any {len(uses(r1))} {r1.get('stop_reason')}, tool {len(uses(r2))}, none: text keeps the call {'<tool_call>' in text(r3)}, "
            f"any one / any / auto one: {[len(uses(r)) for r in (r4, r5, r6)]}")
        # thinking budget: the same as the chat path's thinking_budget
        think = "a long line of thought that goes on and on and on\n</think>\n\nDone."
        script(eng, think)
        c, ra = h.post("/v1/messages", {"messages": m, "max_tokens": 200, "thinking": {"type": "enabled", "budget_tokens": 12}})
        mref, oref, sref = chat_ref(ckpt, {"messages": m, "max_tokens": 200, "thinking_mode": "thinking", "thinking_budget": 12}, think)
        th = [b["thinking"] for b in ra.get("content", []) if b["type"] == "thinking"]
        say("anthropic.thinking_budget", c == 200 and ra["stbl"].get("think_budget", {}).get("budget") == 12 and th == [mref["reasoning_content"]]
            and text(ra) == mref["content"], f"budget {ra['stbl'].get('think_budget')}, thinking equal {th == [mref['reasoning_content']]}")
        script(eng, think)
        c, rb = h.post("/v1/messages", {"messages": m, "max_tokens": 200, "thinking": {"type": "adaptive"}})
        script(eng, None)
        say("anthropic.thinking_adaptive", c == 200 and any(b["type"] == "thinking" for b in rb["content"]), f"{[b['type'] for b in rb['content']]}")
        # a budget the reasoning does not reach: no think_budget in stbl, and the reply is the one without a budget
        script(eng, think)
        c, rc_ = h.post("/v1/messages", {"messages": m, "max_tokens": 200, "thinking": {"type": "enabled", "budget_tokens": 128}})
        script(eng, think)
        c2, rd = h.post("/v1/messages", {"messages": m, "max_tokens": 200, "thinking": {"type": "enabled"}})
        script(eng, None)
        n_think = len(FakeTok().encode(think.split("</think>")[0]))
        say("anthropic.thinking_budget_not_reached", c == c2 == 200 and "think_budget" not in rc_["stbl"] and rc_["content"] == rd["content"],
            f"reasoning {n_think} tokens < budget 128: stbl has no think_budget, reply = no budget {rc_['content'] == rd['content']}")
        # stop_sequences: stop_reason stop_sequence, the text before it, not streamed
        script(eng, "abc END def")
        c, rs = h.post("/v1/messages", {"messages": m, "max_tokens": 100, "stop_sequences": ["END"]})
        script(eng, "abc END def")
        c2, raw = h.post("/v1/messages", {"messages": m, "max_tokens": 100, "stop_sequences": ["END"], "stream": True}, raw=True)
        script(eng, None)
        evs = sse_events(raw)
        streamed = "".join(d["delta"].get("text", "") for n, d in evs if n == "content_block_delta")
        md = [d for n, d in evs if n == "message_delta"]
        say("anthropic.stop_sequences", c == c2 == 200 and rs["stop_reason"] == "stop_sequence" and rs["stop_sequence"] == "END"
            and text(rs).strip() == "abc" and "END" not in streamed and md and md[0]["delta"] == {"stop_reason": "stop_sequence", "stop_sequence": "END"},
            f"{rs.get('stop_reason')} {rs.get('stop_sequence')!r} {text(rs)!r}; streamed {streamed!r}")
        # a stop token (stop_token_ids, serve's own key here): the request's own stop too, with no string to name; the end token: end_turn
        def by_token(ids):
            script(eng, "abc! def")
            c, rs = h.post("/v1/messages", {"messages": m, "max_tokens": 100, "stop_token_ids": ids})
            script(eng, "abc! def")
            _, raw = h.post("/v1/messages", {"messages": m, "max_tokens": 100, "stop_token_ids": ids, "stream": True}, raw=True)
            return c, text(rs).strip(), rs["stop_reason"], rs["stop_sequence"], next(d["delta"] for _, d in sse_events(raw) if d["type"] == "message_delta")
        got = [by_token([BASE + ord("!")]), by_token([EOS]), by_token([BASE + ord("?")])]
        want = [(200, t_, w, None, {"stop_reason": w, "stop_sequence": None}) for t_, w in (("abc", "stop_sequence"), ("abc! def", "end_turn"), ("abc! def", "end_turn"))]
        say("anthropic.stop_token", got == want, f"{got}")
        # sampling: temperature samples (a seed in stbl), top_k / top_p taken; temperature 0 is greedy
        c, rt = h.post("/v1/messages", {"messages": m, "max_tokens": 20, "temperature": 0.8, "top_k": 5, "top_p": 0.9})
        c2, rg = h.post("/v1/messages", {"messages": m, "max_tokens": 20, "temperature": 0})
        c3, rn = h.post("/v1/messages", {"messages": m, "max_tokens": 20})
        say("anthropic.sampling", c == c2 == c3 == 200 and "seed" in rt["stbl"] and "seed" not in rg["stbl"] and text(rg) == text(rn),
            f"sampled seed {rt['stbl'].get('seed')}, temperature 0 = greedy {text(rg) == text(rn)}")
        # stream: message_start carries the prompt's tokens (uncached and cache reads) as the final usage does
        c, raw = h.post("/v1/messages", {"messages": m, "max_tokens": 20, "stream": True}, raw=True)
        evs = sse_events(raw)
        ms = [d for n, d in evs if n == "message_start"][0]["message"]["usage"]
        fin = [d for n, d in evs if n == "message_delta"][0]["usage"]
        say("anthropic.stream_usage", ms["input_tokens"] == fin["input_tokens"] and ms["cache_read_input_tokens"] == fin["cache_read_input_tokens"]
            and ms["input_tokens"] + ms["cache_read_input_tokens"] > 0, f"start {ms}, end {fin}")
        c, bad = h.post("/v1/messages", {"messages": m, "max_tokens": 20, "tool_choice": {"type": "sometimes"}})
        c2, bad2 = h.post("/v1/messages", {"messages": m, "max_tokens": 20, "thinking": {"type": "maybe"}})
        say("anthropic.refused", c == c2 == 400 and bad["type"] == "error", f"{c} {bad.get('error', {}).get('message', '')[:50]!r}; {c2}")
        # counter-examples: the options dropped (the first version); message_start without the prompt's tokens
        keep = serve.anthropic_options
        serve.anthropic_options = lambda req, d: ({}, keep(req, d)[1])
        try:
            c, r = ask("Sure, let me look.", tool_choice={"type": "any"})
            caught("anthropic.options_dropped", not uses(r), f"tool_use blocks {len(uses(r))}")
        finally:
            serve.anthropic_options = keep
        serve.Engine.turn_prompt = property(lambda self: (0, 0), lambda self, v: None)  # the turn's mark never seen
        try:
            c, raw = h.post("/v1/messages", {"messages": m, "max_tokens": 20, "stream": True}, raw=True)
            evs = sse_events(raw)
            ms = [d for n, d in evs if n == "message_start"][0]["message"]["usage"]
            fin = [d for n, d in evs if n == "message_delta"][0]["usage"]
            caught("anthropic.start_usage_zero", ms["input_tokens"] != fin["input_tokens"], f"start {ms}")
        finally:
            del serve.Engine.turn_prompt
    finally:
        script(eng, None)
        h.close()


# ---- message checkpoints (--message-checkpoints): a history changed in its middle goes on from the boundary before the change
def mark_engine(ckpt, budget_gib=0.5, on=True, ctx=4096):
    e = make_engine(ckpt, budget_gib=budget_gib, ctx=ctx)
    e.fake.leaf_every = 2
    if on:  # as --message-checkpoints sets them at load (the engine is empty)
        e.mark_on, e.mark_s = True, [float(e.fake.stbl_state_size(e.m)), None]
    return e


def converse(e, turns, cap=12):
    """turns user messages, each request resending the whole history (no conversation id): the final messages."""
    msgs = [SYS]
    for i in range(turns):
        msgs = msgs + [{"role": "user", "content": f"question number {i}, please answer"}]
        o, _ = e.chat({"messages": msgs, "max_tokens": cap}, f"cv-{os.urandom(3).hex()}", None, given=False)
        msgs = msgs + [answer(e, o)]
    return msgs


def check_marks(ckpt):
    import serve
    e = mark_engine(ckpt)
    msgs = converse(e, 5)
    k = 5  # the third user message (index 5: SYS, u0, a0, u1, a1, u2)
    alt = msgs[:k] + [{"role": "user", "content": "a different third question"}] + msgs[k + 1:] + [{"role": "user", "content": "and now?"}]
    req = {"messages": alt, "max_tokens": 20}
    o, st = e.chat(req, "cv-alt", None, given=False)
    want = fresh_ids(ckpt, req)
    full = FakeTok().encode(e.enc(alt, "chat"))
    before = len(FakeTok().encode(e.E.history(alt[:k], "chat")))
    say("marks.mid_change", st["how"] == "resumed at message checkpoint" and o == want and st["prefill_tokens"] == len(full) - before,
        f"how {st['how']!r}, prefilled {st['prefill_tokens']} of {len(full)} (the change starts at {before}), ids equal to the whole prefill {o == want}")
    off = mark_engine(ckpt, on=False)
    converse(off, 5)
    o2, st2 = off.chat(req, "cv-alt", None, given=False)
    say("marks.off_unchanged", o2 == want and st2["how"] != "resumed at message checkpoint" and st2["prefill_tokens"] > st["prefill_tokens"],
        f"without: how {st2['how']!r}, prefilled {st2['prefill_tokens']}")
    # every request's output is the whole prefill's, with checkpoints on or off
    e3, e4 = mark_engine(ckpt), mark_engine(ckpt, on=False)
    same = True
    for i in range(3):
        m = converse(e3, 3 + i, cap=8)
        same &= m == converse(e4, 3 + i, cap=8)
    say("marks.outputs_same", same, "three conversations, checkpoints on and off: the same answers")
    # the gap: the smallest whose checkpoints over a whole context fit what the budget leaves; the budget kept
    small = mark_engine(ckpt, budget_gib=16000 / 2**30, ctx=1024)
    converse(small, 8, cap=6)
    G = small.mark_gap()
    s0, s1 = small.mark_s

    def cost(g):
        m = small.ctx // g
        return m * s0 + s1 * g * m * (m + 1) / 2
    room = small.budget - 2 * (s0 + s1 * small.ctx)
    marks = [len(mk[0]) for s in small.sessions.values() for mk in s.marks]
    spaced = all(b - a >= G for a, b in zip(marks[1:], marks[2:]))  # the first one was saved before the gap was known
    say("marks.gap", G > 1 and cost(G) <= room < cost(G - 1) and len(marks) >= 2 and spaced and small.stored_bytes() <= small.budget,
        f"gap {G} tokens (s0 {s0:.0f} B, s1 {s1:.1f} B per position, room {room:.0f} B), checkpoints at {marks}, "
        f"stored {small.stored_bytes()} of {small.budget} B")
    # a budget with no room for them: the log says so, once, with the size that keeps one
    lines, keep_log = [], serve.log
    serve.log = lines.append
    try:
        tiny = mark_engine(ckpt, budget_gib=4000 / 2**30, ctx=1024)
        converse(tiny, 6, cap=6)
    finally:
        serve.log = keep_log
    said = [x for x in lines if x.startswith("message checkpoints: none more")]
    say("marks.no_room_said", tiny.mark_gap() == 0 and len(said) == 1 and "GiB keeps one" in said[0], f"gap {tiny.mark_gap()}; {said}")
    # eviction: past the budget, another conversation's message checkpoints go before any session
    ev = mark_engine(ckpt, ctx=1024)
    converse(ev, 6, cap=6)
    first = next(iter(ev.sessions.values()))
    had = len(first.marks)
    ev.budget = ev.store.budget = ev.stored_bytes() + 600
    for i in range(1):
        script(ev, "x" * 40)
        ev.chat({"messages": [{"role": "user", "content": f"another conversation {i} " + "y" * 200}], "max_tokens": 40}, f"o{i}", None, given=False)
    script(ev, None)
    say("marks.evicted_first", had > 0 and first.marks == [] and first.sid in ev.sessions and ev.stored_bytes() <= ev.budget,
        f"the first conversation had {had} message checkpoints, now {len(first.marks)}, kept {first.sid in ev.sessions}; "
        f"stored {ev.stored_bytes()} of {ev.budget} B")
    # counter-example: a message checkpoint resumed without loading its state
    keep = serve.Engine.switch_to

    def no_load(self, sess, at_checkpoint=False):
        if not isinstance(at_checkpoint, tuple):
            return keep(self, sess, at_checkpoint)
        self.cur, sess.state, sess.hist, sess.pending = sess, None, array_i(at_checkpoint[0]), []
    serve.Engine.switch_to = no_load
    try:
        e5 = mark_engine(ckpt)
        converse(e5, 5)
        o5, st5 = e5.chat(req, "cv-alt", None, given=False)
        caught("marks.state_not_loaded", o5 != want, f"how {st5['how']!r}")
    finally:
        serve.Engine.switch_to = keep


# ---- /metrics: histograms (time to first token, queue, prefill / decode speed, tokens per verify) and draft acceptance
def prom(text):
    """{(name, frozenset of label pairs): value} of a Prometheus text exposition; ValueError on a malformed line."""
    import re
    rx = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{([^}]*)\})? (-?[0-9.e+-]+|\+Inf|NaN)$')
    res, seen = {}, set()
    for ln in text.splitlines():
        if ln.startswith("# TYPE "):
            n = ln.split()[2]
            if n in seen:
                raise ValueError(f"TYPE twice: {n}")
            seen.add(n)
            continue
        if not ln or ln.startswith("#"):
            continue
        m = rx.match(ln)
        if not m:
            raise ValueError(f"bad line {ln!r}")
        labels = frozenset(tuple(x.split("=", 1)) for x in m.group(3).split(",")) if m.group(3) else frozenset()
        res[(m.group(1), labels)] = float(m.group(4))
    return res


def check_metrics(ckpt):
    import serve
    eng = make_engine(ckpt)
    eng.fake.leaf_every = 2
    h = Http(eng)
    keep_rss = serve.rss
    serve.rss = lambda: 0  # /proc/self/status: Linux only
    try:
        sts, posts = [], 0
        for body in ({"messages": [{"role": "user", "content": "one"}], "max_tokens": 40},
                     {"messages": [SYS, {"role": "user", "content": "two"}], "max_tokens": 30},
                     {"messages": [{"role": "user", "content": "three"}], "max_tokens": 20, "temperature": 0.7, "seed": 3}):
            c, r = h.post("/v1/chat/completions", body)
            posts += 1
            sts.append(r["stbl"])
        c, objs, _ = h.stream({"messages": [{"role": "user", "content": "four"}], "max_tokens": 25})
        posts += 1
        sts.append(objs[-2]["stbl"])
        c, r = h.post("/v1/messages", {"messages": [{"role": "user", "content": "five"}], "max_tokens": 25})
        posts += 1
        sts.append(r["stbl"])
        import urllib.request
        with urllib.request.urlopen(h.url + "/metrics", timeout=30) as resp:
            text = resp.read().decode()
        m = run(lambda: prom(text))
        say("metrics.format", isinstance(m, dict) and ("stblarge_requests_total", frozenset({("model", f'"{serve.MODEL}"')})) in m,
            f"{len(m) if isinstance(m, dict) else m} samples")
        L = ("model_name", f'"{serve.MODEL}"')

        def hist(name):
            b = sorted(((float(dict(k)["le"].strip('"')), v) for (n, k), v in m.items() if n == f"stblarge:{name}_bucket"), key=lambda x: x[0])
            return b, m[(f"stblarge:{name}_count", frozenset({L}))], m[(f"stblarge:{name}_sum", frozenset({L}))]
        ok, detail = True, []
        for name, want in (("time_to_first_token_seconds", posts), ("request_queue_time_seconds", posts), ("e2e_request_latency_seconds", posts),
                           ("request_prefill_time_seconds", posts), ("request_generation_tokens", posts),
                           ("spec_decode_tokens_per_verify", sum(s["passes"] for s in sts))):
            b, n, total = hist(name)
            cum = [v for _, v in b]
            ok &= n == want and cum == sorted(cum) and b[-1] == (float("inf"), n)
            detail.append(f"{name} {n:g}/{want}")
        b, n, total = hist("spec_decode_tokens_per_verify")
        kept = sum(s["gen_tokens"] - 1 for s in sts)
        b2, n2, gen = hist("request_generation_tokens")
        say("metrics.histograms", ok and total == kept and gen == sum(s["gen_tokens"] for s in sts), "; ".join(detail) + f"; tokens kept by verify forwards {total:g} = {kept}")
        pos = sorted(int(dict(k)["position"].strip('"')) for (n, k) in m if n == "stblarge:spec_decode_num_draft_tokens_per_pos_total")
        dr = [m[("stblarge:spec_decode_num_draft_tokens_per_pos_total", frozenset({L, ("position", f'"{p}"')}))] for p in pos]
        ac = [m[("stblarge:spec_decode_num_accepted_tokens_per_pos_total", frozenset({L, ("position", f'"{p}"')}))] for p in pos]
        rate = [m.get(("stblarge:spec_decode_draft_acceptance_rate", frozenset({L, ("position", f'"{p}"')}))) for p in pos]
        say("metrics.acceptance", pos == list(range(len(pos))) and sum(dr) == m[("stblarge:spec_decode_num_draft_tokens_total", frozenset({L}))]
            and sum(ac) == m[("stblarge:spec_decode_num_accepted_tokens_total", frozenset({L}))] and all(a <= d for a, d in zip(ac, dr))
            and dr == sorted(dr, reverse=True) and all(abs(r - a / d) < 1e-5 for r, a, d in zip(rate, ac, dr)),
            f"drafted per position {dr}, accepted {ac}")
        # counter-example: each verify forward counted as its drafts + 1 (not what it kept)
        keep = eng.mets.verify
        eng.mets = serve.metrics_hist.Metrics()
        eng.mets.verify = lambda n_d, k, kept: keep.__func__(eng.mets, n_d, k, n_d + 1)
        h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "one"}], "max_tokens": 40})
        with urllib.request.urlopen(h.url + "/metrics", timeout=30) as resp:
            m = prom(resp.read().decode())
        b, n, total = hist("spec_decode_tokens_per_verify")
        c, r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "one"}], "max_tokens": 40})
        caught("metrics.kept_not_drafts", total != 39, f"sum {total:g} for 39 tokens after the first")
    finally:
        serve.rss = keep_rss
        h.close()


# ---- POST /slots/{id}?action=save | restore | erase (llama.cpp's slot actions on conversations)
def check_slots(ckpt):
    import serve
    import session_files
    eng = make_engine(ckpt)
    eng.fake.leaf_every = 2
    h = Http(eng)
    d = tempfile.mkdtemp(prefix="stbl-test-slots-")
    keep_dir = serve.Handler.slot_dir
    try:
        c0, e0 = h.post("/slots/c1?action=save", {"filename": "s1"})
        serve.Handler.slot_dir = os.path.join(d, "slots")
        m1 = [SYS, {"role": "user", "content": "first question"}]
        c, r1 = h.post("/v1/chat/completions", {"messages": m1, "max_tokens": 20, "conversation_id": "c1"})
        m2 = m1 + [r1["choices"][0]["message"], {"role": "user", "content": "second question"}]
        c, r2 = h.post("/v1/chat/completions", {"messages": m2, "max_tokens": 20, "conversation_id": "c1"})
        hist = len(eng.store.get("c1").hist)
        c1, s1 = h.post("/slots/c1?action=save", {"filename": "s1"})
        files = sorted(os.listdir(serve.Handler.slot_dir))
        c2, er = h.post("/slots/c1?action=erase", {})
        c3, rs = h.post("/slots/c2?action=restore", {"filename": "s1"})
        m3 = m2 + [r2["choices"][0]["message"], {"role": "user", "content": "third question"}]
        c4, r3 = h.post("/v1/chat/completions", {"messages": m3, "max_tokens": 20, "conversation_id": "c2", "stbl_ids": True})
        ref = make_engine(ckpt)  # the same conversation, never saved: what the restored one must go on with
        ref.fake.leaf_every = 2
        for m in (m1, m2):
            ref.chat({"messages": m, "max_tokens": 20}, "r1", None)
        want = ref.chat({"messages": m3, "max_tokens": 20}, "r1", None)[0]
        say("slots.save_restore", c0 == 501 and c1 == 200 and s1["n_saved"] == hist and s1["n_written"] > 0 and files == ["s1.json", "s1.state"]
            and c2 == 200 and er["n_erased"] == hist and "c1" not in eng.sessions and c3 == 200 and rs["n_restored"] == hist
            and c4 == 200 and r3["stbl"]["how"] == "resumed" and r3["stbl"]["ids"] == want,
            f"no dir {c0}; save {c1} {s1}; files {files}; erase {er}; restore {rs}; then {r3['stbl']['how']!r}, "
            f"prefilled {r3['stbl']['prefill_tokens']} of {r3['usage']['prompt_tokens']}, ids equal to the conversation never saved {r3['stbl']['ids'] == want}")
        bad = [h.post("/slots/c2?action=save", {"filename": f}) for f in ("../x", "a/b", ".hidden", "", None)]
        outside = os.path.exists(os.path.join(d, "x.json"))
        c5, _ = h.post("/slots/c2?action=restore", {"filename": "nope"})
        c6, _ = h.post("/slots/c2?action=jump", {"filename": "s1"})
        c7, _ = h.post("/slots/nobody?action=save", {"filename": "s2"})
        p = os.path.join(serve.Handler.slot_dir, "s1.json")
        data = json.load(open(p))
        data["lib_md5"] = "0" * 32
        json.dump(data, open(p, "w"))
        c8, e8 = h.post("/slots/c3?action=restore", {"filename": "s1"})
        say("slots.refused", [c for c, _ in bad] == [400] * 5 and not outside and [c5, c6, c7, c8] == [404, 400, 404, 400]
            and "another engine build" in e8["error"]["message"],
            f"names {[c for c, _ in bad]}, nothing outside {not outside}; missing {c5}, bad action {c6}, no conversation {c7}, other build {c8}")
        # a restore that cannot be done leaves the conversation of that id as it was, says what to do, and names the model only
        before = len(eng.store.get("c2").hist)
        c9, e9 = h.post("/slots/c2?action=restore", {"filename": "s1"})  # s1: another build now
        data["lib_md5"], data["model"] = eng.lib_md5, "/srv/models/Other-Model"
        json.dump(data, open(p, "w"))
        c10, e10 = h.post("/slots/c2?action=restore", {"filename": "s1"})
        kept = eng.store.get("c2") is not None and len(eng.store.get("c2").hist) == before
        say("slots.failed_restore_keeps", c9 == 400 and c10 == 400 and kept and "save it again" in e9["error"]["message"]
            and "Other-Model" in e10["error"]["message"] and "/srv/models" not in e10["error"]["message"],
            f"kept {kept}; {e9['error']['message'][:110]} | {e10['error']['message'][:110]}")
        real_load = session_files.load

        def load_dropping(e, base, S, sid):  # counter-example: the conversation dropped before knowing the restore can be done
            got = real_load(e, base, S, sid)
            if got[1] is None:
                e.drop(sid)
            return got
        data["model"] = os.path.abspath(serve.CKPT)
        data["lib_md5"] = "0" * 32
        json.dump(data, open(p, "w"))
        h.post("/v1/chat/completions", {"messages": m1, "max_tokens": 20, "conversation_id": "c7"})
        session_files.load = load_dropping
        try:
            h.post("/slots/c7?action=restore", {"filename": "s1"})
        finally:
            session_files.load = real_load
        caught("slots.failed_restore_drops", eng.store.get("c7") is None, "the conversation c7 gone after a restore that failed")
        # counter-examples: a restore that keeps the record but not the state; the name joined as it is (a path out of the directory)
        keep = session_files.load

        def no_state(e, base, S, sid):
            data, sess, why = keep(e, base, S, sid)
            e.drop(sid)
            return data, None, "dropped"
        h.post("/slots/c4?action=erase", {})
        serve.Handler.slot_dir = os.path.join(d, "slots2")
        for m in (m1, m2):
            h.post("/v1/chat/completions", {"messages": m, "max_tokens": 20, "conversation_id": "c5"})
        h.post("/slots/c5?action=save", {"filename": "s5"})
        session_files.load = no_state
        try:
            c, _ = h.post("/slots/c6?action=restore", {"filename": "s5"})
            c2, r = h.post("/v1/chat/completions", {"messages": m3, "max_tokens": 20, "conversation_id": "c6", "stbl_ids": True})
            caught("slots.state_not_restored", c != 200 or r["stbl"]["ids"] != want, f"restore {c}, then {r['stbl']['how']!r}")
        finally:
            session_files.load = keep
        keep = session_files.path_of
        session_files.path_of = lambda dd, name: os.path.join(dd, name or "")
        try:
            c, _ = h.post("/slots/c2?action=save", {"filename": "../x"})
            caught("slots.traversal", c == 200 and os.path.exists(os.path.join(d, "x.json")), f"code {c}, written outside")
        finally:
            session_files.path_of = keep
    finally:
        serve.Handler.slot_dir = keep_dir
        h.close()


def wrong_types(js):
    """[(the place, the record js with the value there of another type)] of a save's .json, its places in turn."""
    out = []

    def walk(x, path):
        for k in (x if isinstance(x, dict) else range(min(len(x), 1))):  # (of a list its first)
            for v in (None, True, 7, 2.5, "x", [], {}, [None], ["x"], {"a": 1}):
                if type(v) is not type(x[k]) or v in ([None], ["x"]):
                    new = json.loads(json.dumps(js))
                    at = new
                    for q in path:
                        at = at[q]
                    at[k] = v
                    out.append((".".join(map(str, [*path, k])), v, new))
            if isinstance(x[k], (dict, list)):
                walk(x[k], [*path, k])
    walk(js, [])
    return out + [("(the record)", v, v) for v in (None, 7, "x", [], [1], {})]


def check_slot_types(ckpt):
    """A save whose .json has a value of another type, at every place: restore answers (400, or 200 where the value is not used), the
    conversation of that id and the others go on as they were, and one that was restored goes on as the one saved. erase counts what
    restore read."""
    import serve
    import session_files
    from unittest import mock
    d, keep_dir, eng = tempfile.mkdtemp(prefix="stbl-test-types-"), serve.Handler.slot_dir, make_engine(ckpt)
    eng.fake.leaf_every = 2
    h, p = Http(eng), os.path.join(d, "s.json")
    serve.Handler.slot_dir = d
    talk = lambda sid, msgs, n=8: h.post("/v1/chat/completions", {"messages": msgs, "max_tokens": n, "conversation_id": sid, "stbl_ids": True})[1]  # noqa: E731
    m1, HELD = [SYS, {"role": "user", "content": "first question"}], "the engine not given back in 10 s"
    try:
        m2 = m1 + [talk("a", m1)["choices"][0]["message"], {"role": "user", "content": "second question"}]
        h.post("/slots/a?action=save", {"filename": "s"})
        js = json.load(open(p))
        want = talk("a", m2)["stbl"]["ids"]

        def sweep():
            bad, codes, places = [], {}, set()
            for where, v, new in wrong_types(js):
                json.dump(new, open(p, "w"))
                for sid in ("c", "o"):
                    talk(sid, m1)
                had = {sid: list(eng.store.get(sid).hist) for sid in ("c", "o")}
                got = run(lambda: h.post("/slots/c?action=restore", {"filename": "s"}))
                code = got[0] if isinstance(got, tuple) else type(got).__name__
                codes[code] = codes.get(code, 0) + 1
                if code == 200:
                    places.add(where)
                with eng.adm:  # (the engine is given back just after the reply is sent)
                    free = eng.adm.wait_for(lambda: not eng.running, 10)
                other = [sid for sid in ("c", "o") if (sid == "o" or code != 200) and list(eng.store.get(sid).hist) != had[sid]]
                wrong = ([] if code in (200, 400) else ["not a 200 or a 400"]) + ([f"changed: {other}"] if other else []) + ([] if free else [HELD])
                if free and talk("c", m2).get("stbl", {}).get("ids") != want:
                    wrong.append("the next answer differs")
                if wrong:
                    bad.append((where, v, code, wrong))
                if not free:  # (the next request would wait for good)
                    break
            return bad, codes, sorted(places)
        bad, codes, places = sweep()
        say("slot_types.answered", not bad and codes[400] > 100, f"{codes}; restored with another value at {places}; {len(bad)} {bad[:3]}")
        if bad and HELD in bad[-1][3]:
            return
        json.dump(js, open(p, "w"))
        c, r = h.post("/slots/n?action=restore", {"filename": "s"})
        say("slot_types.whole_one_restored", c == 200 and talk("n", m2)["stbl"]["ids"] == want, f"{c} {r}")
        with mock.patch.object(serve, "SHAPE_ERRORS", (KeyError,)):
            bad = sweep()[0]
        caught("slot_types.connection_closed", any(x[2] not in (200, 400) for x in bad), f"{len(bad)} {bad[:1]}")
        json.dump(js, open(p, "w"))
        with mock.patch.object(eng, "mem_left", lambda: 1):  # its checkpoint alone
            c, r = h.post("/slots/part?action=restore", {"filename": "s"})
        n = h.post("/slots/part?action=erase", {})[1]["n_erased"]
        say("slot_types.erase_counts_a_part", c == 200 and 0 < r["n_restored"] == n < len(js["session"]["hist"]), f"restored {r.get('n_restored')} of {len(js['session']['hist'])}, erased {n}")
    finally:
        serve.Handler.slot_dir = keep_dir
        h.close()


# ---- a state the engine cannot save: the sequence it holds is lost, no other conversation is, and the next request goes on
SAVE_ERROR = "MTP acquire: the expert read failed"


def break_saves(eng):
    """Makes eng's library fail in its saves. The next save after st["fail"] is set fails, and from then on every
    call, until a reset or a load starts the engine over; while st["stuck"] (a submission never reported its completion) those
    fail too, and only opening the model again would help. stbl_reset returns nothing and stbl_state_size 0 then."""
    st = {"fail": False, "failed": False, "stuck": False}

    def wrap(name, error, starts_over=False):
        fn = getattr(eng.lib, name)
        real = fn.f

        def call(*a):
            if name == "stbl_state_save" and st["fail"]:
                st.update(fail=False, failed=True)
                return eng.fake._fail(SAVE_ERROR)
            if st["failed"] and (st["stuck"] or not starts_over):
                eng.fake._fail("cannot start over: open the model again" if starts_over else "the decoder failed on an earlier token")
                return error
            st["failed"] = False
            return real(*a)
        fn.f = call
    for name in ("stbl_prefill", "stbl_step_n", "stbl_draft_auto", "stbl_state_save"):
        wrap(name, -1)
    wrap("stbl_state_size", 0)
    wrap("stbl_reset", None, starts_over=True)
    wrap("stbl_state_load", -1, starts_over=True)
    return st


def check_save_fail(ckpt):
    import serve
    import session_files
    first = {s: [SYS, {"role": "user", "content": f"{s}: the first question"}] for s in ("a", "b", "c", "d", "e")}
    d = tempfile.mkdtemp(prefix="stbl-test-save-fail-")
    keep_dir, keep_eng = serve.Handler.slot_dir, serve.Handler.eng
    serve.Handler.slot_dir = os.path.join(d, "slots")

    def ask(h, sid, msgs, given=True):
        body = {"messages": msgs, "max_tokens": 12, "stbl_ids": True, **({"conversation_id": sid} if given else {})}
        code, r = h.post("/v1/chat/completions", body)
        return code, (r["stbl"]["how"], r["stbl"]["ids"], r["choices"][0]["message"]) if code == 200 else r["error"]["message"]

    def second(sid, answer):
        return first[sid] + [answer[2], {"role": "user", "content": "and the second question"}]

    def start(**kw):
        eng = make_engine(ckpt, **kw)
        return eng, break_saves(eng), Http(eng)

    ref = make_engine(ckpt)
    h = Http(ref)
    want1 = {s: ask(h, s, first[s])[1] for s in first}
    want2 = {s: ask(h, s, second(s, want1[s]))[1][1] for s in first}
    h.close()
    servers = []
    try:
        # b's state in memory, a's in the engine: the switch to b cannot save a
        for given in (True, False):
            eng, st, h = start()
            servers.append(h)
            for s in ("b", "a"):
                ask(h, s, first[s])
            names = {s.ckpt_ids.tobytes(): s.sid for s in eng.sessions.values()}
            st["fail"] = True
            c1, e1 = ask(h, "b", second("b", want1["b"]), given)
            left = {names.get(s.ckpt_ids.tobytes()): (s.state is not None, len(s.hist) > 0) for s in eng.sessions.values()}
            c2, r2 = ask(h, "c", first["c"], given)
            c3, r3 = ask(h, "b", second("b", want1["b"]), given)
            c4, r4 = ask(h, "a", second("a", want1["a"]), given)
            say(f"save_fail.switch.{'named' if given else 'by_tokens'}", c1 == 500 and e1 == f"stbl: {SAVE_ERROR}"
                and left == {"b": (True, True), "a": (False, False)}
                and c2 == 200 and r2[1] == want1["c"][1] and c3 == 200 and r3[0].startswith("resumed") and r3[1] == want2["b"]
                and c4 == 200 and r4[0] == "resumed at checkpoint" and r4[1] == want2["a"],
                f"b {c1} {e1!r}; left (state, tokens) {left}; then c {c2}, b {c3} {r3[0]!r}, a {c4} {r4[0]!r}, "
                f"ids equal {[r2[1] == want1['c'][1], r3[1] == want2['b'], r4[1] == want2['a']]}")
        # a request that starts b anew, or a conversation never seen, fails before it replaces or adds anything
        eng, st, h = start()
        servers.append(h)
        for s in ("b", "a"):
            ask(h, s, first[s])
        old = eng.store.get("b")
        st["fail"] = True
        c1, _ = ask(h, "b", first["d"])
        ask(h, "a", first["a"])
        st["fail"] = True
        c2, _ = ask(h, "new", first["e"])
        say("save_fail.fresh", c1 == c2 == 500 and eng.store.get("b") is old and "new" not in eng.sessions,
            f"{c1}, {c2}; b the same session {eng.store.get('b') is old}, sessions {sorted(eng.sessions)}")
        # b's state on disk: its file is neither read nor removed by the request that failed
        eng, st, h = start(budget_gib=1500 / 2**30)
        servers.append(h)
        eng.store.spill = session_files.Spill(os.path.join(d, "sessions"), 1 << 20)
        for s in ("b", "a"):
            ask(h, s, first[s])
        path = eng.store.get("b").disk[0]
        data = open(path, "rb").read()
        st["fail"] = True
        c1, _ = ask(h, "b", second("b", want1["b"]))
        same = os.path.exists(path) and open(path, "rb").read() == data
        c2, r2 = ask(h, "b", second("b", want1["b"]))
        say("save_fail.disk", c1 == 500 and same and c2 == 200 and r2[0] == "resumed" and r2[1] == want2["b"],
            f"b {c1}, its file as it was {same}; then {c2} {r2[0]!r}")
        # an engine that must be opened again: every request says so, and what is saved is still there to be saved to files
        eng, st, h = start(budget_gib=1500 / 2**30)
        servers.append(h)
        eng.store.spill = session_files.Spill(os.path.join(d, "stuck"), 1 << 20)
        for s in ("b", "a"):
            ask(h, s, first[s])
        st.update(fail=True, stuck=True)
        c1, e1 = ask(h, "d", first["d"])
        got = [ask(h, s, m, g) for s, m, g in (("c", first["c"], True), ("b", second("b", want1["b"]), True), ("e", first["e"], False),
                                               ("b", second("b", want1["b"]), False))]
        c2, s2 = h.post("/slots/b?action=save", {"filename": "b"})
        kept = sorted(eng.sessions)
        st["stuck"] = False
        c3, r3 = ask(h, "b", second("b", want1["b"]))
        say("save_fail.stuck", c1 == 500 and SAVE_ERROR in e1 and all(c == 500 and "open the model again" in e for c, e in got)
            and "b" in kept and not {"c", "d", "e"} & set(kept) and len(kept) <= 2 and c2 == 200 and s2["n_saved"] > 0
            and c3 == 200 and r3[0] == "resumed" and r3[1] == want2["b"],
            f"{c1} {e1!r}, then {got}; sessions {kept}, b saved to files {c2}; had it recovered: {c3} {r3[0]!r}")

        # /slots: the engine's error loses the live sequence, a file error nothing; both are answered, with the save before kept
        eng, st, h = start()
        servers.append(h)
        for s in ("b", "a"):
            ask(h, s, first[s])
        h.post("/slots/a?action=save", {"filename": "a"})
        files = {f: open(os.path.join(serve.Handler.slot_dir, f), "rb").read() for f in ("a.json", "a.state")}
        good, serve.Handler.slot_dir = serve.Handler.slot_dir, os.path.join(d, "file", "slots")
        open(os.path.join(d, "file"), "w").close()  # a file where the directory's parent should be
        c1, e1 = h.post("/slots/a?action=save", {"filename": "a"})
        serve.Handler.slot_dir = good
        live = eng.cur is eng.store.get("a") is not None
        st["fail"] = True
        c2, e2 = h.post("/slots/a?action=save", {"filename": "a"})
        now = {f: open(os.path.join(good, f), "rb").read() for f in files}
        c3, _ = h.post("/slots/a?action=save", {"filename": "a"})
        c4, r4 = ask(h, "c", first["c"])
        c5, r5 = ask(h, "b", second("b", want1["b"]))
        c6, _ = h.post("/slots/a?action=restore", {"filename": "a"})
        c7, r7 = ask(h, "a", second("a", want1["a"]))
        say("save_fail.slots", c1 == c2 == 500 and d not in e1["error"]["message"] and live and SAVE_ERROR in e2["error"]["message"]
            and e1["error"]["type"] == e2["error"]["type"] == "server_error" and now == files and c3 == 404
            and [c4, c5, c6, c7] == [200] * 4 and r4[1] == want1["c"][1] and r5[1] == want2["b"] and r7[0] == "resumed" and r7[1] == want2["a"],
            f"files {c1} {e1['error']}, still live {live}; engine {c2} {e2['error']}, the save before as it was {now == files}, "
            f"again {c3}; then c {c4}, b {c5} {r5[0]!r}, restored {c6}, a {c7} {r7[0]!r}")

        def park(self):  # counter-example: the sequence that cannot be saved stays the engine's
            if self.cur is not None and self.sessions.get(self.cur.sid) is self.cur:
                self.cur.state = self.save_state()
            self.cur = None
        keep, serve.Engine.park = serve.Engine.park, park
        try:
            eng, st, h = start()
            servers.append(h)
            ask(h, "a", first["a"])
            st["fail"] = True
            codes = [ask(h, s, first[s])[0] for s in ("b", "c", "d")]
        finally:
            serve.Engine.park = keep
        caught("save_fail.kept_current", codes == [500] * 3, f"b, c, d: {codes}")
    finally:
        serve.Handler.slot_dir, serve.Handler.eng = keep_dir, keep_eng
        for h in servers:
            h.close()


# ---- DRY, XTC, mirostat (only when given)
def ref_dry(z, ctx, m, b, a, brk):
    """DRY after ctx (written apart from gen_opts.LogitProc.apply_dry: plain loops)."""
    z = np.array(z, np.float32)
    L, pen = len(ctx) - 1, {}
    if L < 1 or ctx[L] in brk:
        return z
    for j in range(L):
        n = 0
        while j - n >= 0 and ctx[j - n] == ctx[L - n] and ctx[L - n] not in brk:
            n += 1
        t = ctx[j + 1]
        if n >= a and t not in brk:
            pen[t] = max(pen.get(t, 0.0), m * b ** (n - a))
    for t, v in pen.items():
        z[t] -= np.float32(v)
    return z


def ref_xtc_keep(x, p_draw, prob, thr):
    """XTC's kept tokens of scores x (all kept before it) for one position whose draw is p_draw (written apart)."""
    if p_draw >= prob:
        return list(range(len(x)))
    pr = np.exp(x - x.max())
    pr = pr / pr.sum()
    above = [i for i in range(len(x)) if pr[i] >= thr]
    if len(above) < 2:
        return list(range(len(x)))
    least = min(above, key=lambda i: (pr[i], -i))
    return [i for i in range(len(x)) if i not in above or i == least]


# ---- a long prefill in pieces (Engine.prefill): the same tokens as one call; a stop between pieces keeps the session, the rest of
# the prompt pending, and the next turn goes on from there as a fresh engine fed the whole conversation would
def check_pfchunk(ckpt):
    import serve
    probe = serve.Engine.PF_PROBE
    text = " ".join(f"line {i}: the keeper logs the weather at dawn." for i in range(100))  # about 4,800 tokens (FakeTok: one per character)
    msgs1 = [{"role": "user", "content": text}]
    msgs2 = msgs1 + [{"role": "assistant", "content": ""}, {"role": "user", "content": "Now name the keeper."}]

    def req(msgs):
        return {"messages": msgs, "max_tokens": 40, "temperature": 0}

    def engine(chunk_s):
        e = make_engine(ckpt, ctx=16384)
        if chunk_s is not None:
            e.chunk_s = chunk_s
        rec, real = [], e.lib.stbl_prefill
        e.lib.stbl_prefill = lambda m, arr, n, lg: (rec.append((n, bool(lg))), real(m, arr, n, lg))[1]
        e.rec = rec
        return e
    a, b = engine(0), engine(1e-9)  # one call; pieces of PF_PROBE tokens (no rate makes a piece bigger)
    oa, sa = a.chat(req(msgs1), "s", None, True, lambda: True)
    ob, sb = b.chat(req(msgs1), "s", None, True, lambda: True)
    ns = [n for n, _ in b.rec]
    na = [n for n, _ in a.rec]  # two segments (the history, then the generation prompt: the prompt checkpoint between)
    say("pfchunk.same_tokens", oa == ob and len(ns) > len(na) + 2 and sum(ns) == sum(na) and ns.count(probe) >= 4
        and sum(a.fake.prefills, []) == sum(b.fake.prefills, []) and [lg for _, lg in a.rec][-1:] == [lg for _, lg in b.rec][-1:]
        and not any(lg for _, lg in b.rec[:-1]),
        f"calls {na}; pieces {ns}; logits asked on {[i for i, (_, lg) in enumerate(b.rec) if lg]}; outputs equal {oa == ob}")
    d = engine(None)  # an Engine made without the parameter: --prefill-chunk-s's default
    od, _ = d.chat(req(msgs1), "s", None, True, lambda: True)
    say("pfchunk.one_call_by_default", [n for n, _ in d.rec] == na and od == oa, f"calls {[n for n, _ in d.rec]}")
    g, g2 = engine(1e-9), engine(1e-9)  # the server's rule: only a stream's prefill in pieces
    g.chunk_streams_only = g2.chunk_streams_only = True
    og, _ = g.chat(req(msgs1), "s", None, True, lambda: True)
    og2, _ = g2.chat({**req(msgs1), "stream": True}, "s", None, True, lambda: True)
    say("pfchunk.streams_only", [n for n, _ in g.rec] == na and len(g2.rec) == len(b.rec) and og == og2 == oa,
        f"not a stream: calls {[n for n, _ in g.rec]}; a stream: {len(g2.rec)} pieces; outputs equal {og == og2 == oa}")
    # the server's rule on its four endpoints: a streamed request's long prefill in pieces, any other in one call, whatever the
    # request before it was (the flag is each turn's own)
    def endpoints(tag):
        e = engine(1e-9)
        e.chunk_streams_only = True
        h = Http(e)
        long = lambda k: f"{tag} {k}: " + text  # noqa: E731  (each its own text: no request goes on from another's tokens)
        seq = [("chat", True), ("completions", False), ("completions", True), ("chat", False), ("responses", True), ("responses", False),
               ("messages", True), ("messages", False)]
        got = []
        try:
            for i, (ep, stream) in enumerate(seq):
                n0 = len(e.rec)
                body = {"chat": {"messages": [{"role": "user", "content": long(i)}], "max_tokens": 8, "temperature": 0},
                        "completions": {"prompt": long(i), "max_tokens": 8, "temperature": 0},
                        "responses": {"input": long(i), "max_output_tokens": 8, "temperature": 0},
                        "messages": {"model": "m", "messages": [{"role": "user", "content": long(i)}], "max_tokens": 8}}[ep]
                path = {"chat": "/v1/chat/completions", "completions": "/v1/completions", "responses": "/v1/responses", "messages": "/v1/messages"}[ep]
                code, _ = h.post(path, {**body, **({"stream": True} if stream else {})}, raw=stream)
                sizes = [n for n, _ in e.rec[n0:]]
                got.append((ep, stream, code, bool(sizes) and max(sizes) < 3 * probe // 2 and len(sizes) > 2, sizes))
        finally:
            h.close()
        return got
    got = endpoints("A")
    say("pfchunk.endpoints_each_own", all(c == 200 and pieced == stream for _, stream, c, pieced, _ in got),
        "; ".join(f"{ep} {'stream' if st else 'not'}: {'pieces' if pc else 'one call'} ({c})" for ep, st, c, pc, _ in got))
    real_turn, real_chat = serve.Engine.turn, serve.Engine.chat
    try:  # counter-example: the flag left on the engine by the last chat request (completions, Responses and Anthropic follow it)
        def chat_sticky(self, req, *a, **k):
            self.sticky = bool(req.get("stream")) and "thinking_mode" not in req  # Anthropic's chat requests carried no flag
            return real_chat(self, req, *a, **k)

        def turn_sticky(self, *a, **k):
            k["stream"] = getattr(self, "sticky", False)
            return real_turn(self, *a[:11], **k)  # the request's own (the 12th argument) dropped
        serve.Engine.chat, serve.Engine.turn = chat_sticky, turn_sticky
        bad = endpoints("B")
    finally:
        serve.Engine.chat, serve.Engine.turn = real_chat, real_turn
    caught("pfchunk.flag_left_by_the_last_chat", not all(pieced == stream for _, stream, _, pieced, _ in bad),
           "; ".join(f"{ep} {'stream' if st else 'not'}: {'pieces' if pc else 'one call'}" for ep, st, _, pc, _ in bad))
    f, now = engine(0.05), [float(int(time.time()))]  # on a clock of its own each call takes 1/64 s: the first piece's rate sizes the next for 50 ms
    real_prefill = f.lib.stbl_prefill

    def prefill(*a):
        now[0] += 1 / 64
        return real_prefill(*a)
    f.lib.stbl_prefill = prefill
    with put(serve, time=types.SimpleNamespace(**{**vars(time), "time": lambda: now[0]})):
        f.chat(req(msgs1), "s", None, True, lambda: True)
    nf = [n for n, _ in f.rec]
    say("pfchunk.piece_from_rate", len(nf) >= 3 and nf[0] == probe and nf[1] == int(probe * 64 * 0.05) // 8 * 8,
        f"pieces {nf} (the rate after the first: {f.pf_rate and round(f.pf_rate)} tokens/s)")
    k = [0]

    def gone_after_two():
        k[0] += 1
        return k[0] <= 2
    c = engine(1e-9)
    oc, sc = c.chat(req(msgs1), "s", None, True, gone_after_two)
    sess = c.store.get("s")
    say("pfchunk.stop_between_pieces", oc == [c.eos] and sc.get("prefill_stopped") == 2 * probe and sc.get("gen_tokens") == 0
        and sum(n for n, _ in c.rec) == 2 * probe and sess is not None and sess.pending[:-1] == list(sess.hist[2 * probe:-1])
        and sess.pending[-1] == c.eos,
        f"out {oc}, prefill_stopped {sc.get('prefill_stopped')}, fed {sum(n for n, _ in c.rec)}, pending {len(sess.pending) if sess else None}")
    oc2, sc2 = c.chat(req(msgs2), "s", None, True, lambda: True)
    seq = list(c.store.get("s").hist)
    prompt2 = seq[:len(seq) - len(oc2) - (len(c.store.get("s").pending) - 1)]  # what the engine held before turn 2 generated
    d = engine(0)
    od2, _ = d.turn(serve.Session("r"), prompt2, 40)  # the same tokens fed to a fresh engine in one go
    say("pfchunk.goes_on_after_the_stop", oc2 == od2 and str(sc2.get("how", "")).startswith("resumed") and prompt2[2 * probe - 1] != c.eos
        and c.eos in prompt2, f"how {sc2.get('how')}; prefilled {sc2.get('prefill_tokens')} of {len(prompt2)}; the same as one prefill of them "
        f"{oc2 == od2}")
    serve.Engine.pf_alive = property(lambda self: None, lambda self, v: None)  # counter-example: no stop check between the pieces
    try:
        k[0] = 0
        e = engine(1e-9)
        oe, se = e.chat(req(msgs1), "s", None, True, gone_after_two)
    finally:
        del serve.Engine.pf_alive
    caught("pfchunk.no_check_between_pieces", se.get("prefill_stopped") is None and se.get("gen_tokens", 0) >= 1,
           f"prefill_stopped {se.get('prefill_stopped')}, gen_tokens {se.get('gen_tokens')}: the whole prompt prefilled first")


# ---- /v1/completions refuses structured outputs (taken on chat and Responses only) instead of leaving them without effect
def check_cmpl_struct(ckpt):
    e = make_engine(ckpt)
    h = Http(e)
    try:
        bad = {k: h.post("/v1/completions", {"prompt": "count with me", "max_tokens": 8, k: v})
               for k, v in (("guided_regex", "[0-9]+"), ("structured_outputs", {"choice": ["a"]}), ("response_format", {"type": "json_object"}),
                            ("json_schema", {"type": "object"}), ("grammar", 'root ::= "a"'))}
        ok = h.post("/v1/completions", {"prompt": "count with me", "max_tokens": 8})
        text = h.post("/v1/completions", {"prompt": "count with me", "max_tokens": 8, "response_format": {"type": "text"}})
    finally:
        h.close()
    say("cmpl_struct.refused", all(c == 400 and all(w in r["error"]["message"] for w in ("/v1/chat/completions", "/v1/messages", "/v1/responses",
                                                                                       "guided_choice", "text.format"))
                                   for c, r in bad.values()) and ok[0] == 200,
        f"{ {k: c for k, (c, _) in bad.items()} }; without them {ok[0]}; {list(bad.values())[0][1]['error']['message'][:120]}")
    say("cmpl_struct.text_format_taken", text[0] == 200 and text[1]["choices"][0]["text"] == ok[1]["choices"][0]["text"],
        f"response_format text: {text[0]}, the same text as without it {text[0] == 200 and text[1]['choices'][0]['text'] == ok[1]['choices'][0]['text']}")
    h = Http(e)
    try:  # as the 400 says: structured_outputs on /v1/messages and /v1/responses
        cm, rm = h.post("/v1/messages", {"model": "m", "messages": [{"role": "user", "content": "pick"}], "max_tokens": 8,
                                          "structured_outputs": {"choice": ["red", "blue"]}})
        cr, rr = h.post("/v1/responses", {"input": "pick", "max_output_tokens": 8, "structured_outputs": {"choice": ["red", "blue"]}})
    finally:
        h.close()
    tm = "".join(x["text"] for x in rm.get("content", []) if x["type"] == "text")
    tr = "".join(x["text"] for it in rr.get("output", []) if it["type"] == "message" for x in it["content"])
    say("cmpl_struct.where_taken", cm == 200 and tm in ("red", "blue") and cr == 200 and tr in ("red", "blue"), f"messages {cm} {tm!r}; responses {cr} {tr!r}")
    import serve
    keep = serve.Handler.completion

    def text_refused(self, req, sid, stream):  # counter-example: {"type": "text"} counted as a structured output
        if req.get("response_format") is not None:
            raise ValueError("response_format: structured outputs are not taken on /v1/completions")
        return keep(self, req, sid, stream)
    serve.Handler.completion = text_refused
    h = Http(e)
    try:
        c, _ = h.post("/v1/completions", {"prompt": "count with me", "max_tokens": 8, "response_format": {"type": "text"}})
    finally:
        h.close()
        serve.Handler.completion = keep
    caught("cmpl_struct.text_refused", c != 200, f"response_format text: {c}")


# ---- /v1/responses and /v1/messages: each key of responses_api's tables (CHAT_KEYS, MAPPED, REFUSED) acts, or is a 400 that
# names what to send; its values that change nothing are let through
def check_endpoint_keys(ckpt):
    import re
    import responses_api
    import serve
    e = make_engine(ckpt)
    m = [{"role": "user", "content": "count with me"}]

    def text_of(ep, r):
        if ep == "responses":
            return "".join(x["text"] for it in r["output"] if it["type"] == "message" for x in it["content"])
        if ep == "messages":
            return "".join(x["text"] for x in r["content"] if x["type"] == "text")
        return r["choices"][0]["message"]["content"]

    def post(h, ep, extra):  # 60 tokens: room for the JSON answers to close
        body = {"chat": {"messages": m, "max_tokens": 60}, "responses": {"input": m[0]["content"], "max_output_tokens": 60},
                "messages": {"model": "m", "messages": m, "max_tokens": 60}}[ep]
        c, r = h.post({"chat": "/v1/chat/completions", "responses": "/v1/responses", "messages": "/v1/messages"}[ep], {**body, **extra})
        return c, (text_of(ep, r) if c == 200 else r["error"]["message"])
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}

    def obj_a(t):
        try:
            v = json.loads(t)
        except ValueError:
            return False
        return isinstance(v, dict) and isinstance(v.get("a"), int)
    taken = (("guided_regex", "[0-9]{3}", lambda t: re.fullmatch("[0-9]{3}", t) is not None),
             ("guided_grammar", 'root ::= "yes" | "no"', lambda t: t in ("yes", "no")),
             ("grammar", 'root ::= "yes" | "no"', lambda t: t in ("yes", "no")),
             ("guided_json", schema, obj_a), ("json_schema", schema, obj_a))
    # a value that changes something for each REFUSED key, and a word of the field its 400 must name
    BAD = {("responses", "response_format"): ({"type": "json_object"}, "text.format"), ("responses", "logprobs"): (True, "include"),
           ("responses", "n"): (2, "n requests"), ("responses", "max_tokens"): (8, "max_output_tokens"),
           ("responses", "reasoning_effort"): ("low", "reasoning"),
           ("responses", "stop_sequences"): (["3"], "stop"),
           ("messages", "stop"): (["3"], "stop_sequences"), ("messages", "chat_template_kwargs"): ({"enable_thinking": True}, "thinking"),
           ("messages", "thinking_budget"): (8, "budget_tokens"), ("messages", "logprobs"): (True, "/v1/chat/completions"),
           ("messages", "top_logprobs"): (2, "/v1/chat/completions"), ("messages", "n"): (2, "n requests"),
           ("messages", "parallel_tool_calls"): (False, "disable_parallel_tool_use")}
    table = [(ep, k) for ep, keys in responses_api.REFUSED.items() for k in keys]
    say("endpoint_keys.table_covered", sorted(BAD) == sorted(table) and responses_api.MAPPED["messages"] == (
        "response_format", "reasoning_effort", "output_format", "output_config") and not responses_api.MAPPED["responses"],
        f"REFUSED {len(table)} keys, each with a request here; MAPPED {responses_api.MAPPED}")

    def constrained(h):
        out = {}
        for k, v, ok in taken:
            for ep in ("responses", "messages"):
                c, t = post(h, ep, {k: v})
                out[f"{ep} {k}"] = c == 200 and ok(t)
        c, t = post(h, "messages", {"response_format": {"type": "json_object"}})
        out["messages response_format"] = c == 200 and t.strip().startswith("{")
        for k, v in (("output_format", {"type": "json_schema", "schema": schema}), ("output_config", {"format": {"type": "json_schema", "schema": schema}})):
            c, t = post(h, "messages", {k: v})
            out[f"messages {k}"] = c == 200 and obj_a(t)
        return out
    seen, real_chat = [], serve.Engine.chat

    def chat_seen(self, req, *a, **k):
        seen.append(req.get("thinking_mode"))
        return real_chat(self, req, *a, **k)
    h = Http(e)
    try:
        plain = {ep: post(h, ep, {}) for ep in ("chat", "responses", "messages")}
        got = constrained(h)
        refused = {f"{ep} {k}": (post(h, ep, {k: BAD[(ep, k)][0]}), BAD[(ep, k)][1]) for ep, k in table}
        same = {f"{ep} {k} {json.dumps(v)}": post(h, ep, {k: v}) for ep, k in table for v in responses_api.REFUSED[ep][k][0]}
        serve.Engine.chat = chat_seen
        try:
            for extra in ({"reasoning_effort": "low"}, {"reasoning_effort": "low", "thinking": {"type": "enabled", "budget_tokens": 50}},
                          {"thinking": {"type": "adaptive"}}):
                post(h, "messages", extra)
        finally:
            serve.Engine.chat = real_chat
        more = {k: post(h, "messages", v) for k, v in (
            ("effort, thinking disabled", {"reasoning_effort": "low", "thinking": {"type": "disabled"}}),
            ("another output_config key", {"output_config": {"task_budget": 5}}),
            ("chat-shaped tools", {"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]}),
            ("output_format text", {"output_format": {"type": "text"}}),
            ("two formats", {"output_format": {"type": "json_schema", "schema": schema}, "output_config": {"format": {"type": "json_schema", "schema": schema}}}),
            ("output_format and response_format", {"output_format": {"type": "json_schema", "schema": schema}, "response_format": {"type": "json_object"}}))}
    finally:
        h.close()
    say("endpoint_keys.taken", all(got.values()), f"{got}")
    say("endpoint_keys.refused_with_the_field", all(c == 400 and word in t for (c, t), word in refused.values()),
        "; ".join(f"{k}: {c} {t[:60]!r}" for k, ((c, t), _) in refused.items()))
    say("endpoint_keys.neutral_values_plain", all(c == 200 and t == plain[k.split()[0]][1] for k, (c, t) in same.items()),
        f"{ {k: c for k, (c, _) in same.items()} }")
    say("endpoint_keys.messages_effort", seen == ["thinking:low", "thinking:low", "thinking"], f"thinking_mode {seen}")
    say("endpoint_keys.messages_refusals", all(c == 400 for c, _ in more.values()), "; ".join(f"{k}: {c} {t[:60]!r}" for k, (c, t) in more.items()))
    # counter-examples: the structured keys left out of CHAT_KEYS, the refusals and Anthropic's formats left out (each dropped)
    keep_keys, keep_ref, keep_fmt = responses_api.CHAT_KEYS, responses_api.REFUSED, serve.anthropic_format
    responses_api.CHAT_KEYS = tuple(k for k in keep_keys if k not in ("guided_regex", "guided_grammar", "guided_json", "grammar", "json_schema"))
    responses_api.REFUSED = {"responses": {}, "messages": {}}
    serve.anthropic_format = lambda req: None
    h = Http(e)
    try:
        bad = constrained(h)
        c1, _ = post(h, "messages", {"stop": ["3"]})
        c2, _ = post(h, "responses", {"max_tokens": 8})
    finally:
        h.close()
        responses_api.CHAT_KEYS, responses_api.REFUSED, serve.anthropic_format = keep_keys, keep_ref, keep_fmt
    caught("endpoint_keys.structured_dropped", not all(v for k, v in bad.items() if "output" not in k), f"{bad}")
    caught("endpoint_keys.anthropic_format_dropped", not bad["messages output_format"] and not bad["messages output_config"], f"{bad}")
    caught("endpoint_keys.refusals_dropped", c1 == 200 and c2 == 200, f"messages stop: {c1}; responses max_tokens: {c2}")


# ---- /v1/messages: thinking and its effort (output_config.effort per the template's levels, reasoning_effort, the server's
# default); count_tokens renders the same prompt as the request does
def check_anthropic_effort(ckpt):
    import importlib.util
    import responses_api  # noqa: F401
    import serve
    e = make_engine(ckpt)
    m = [{"role": "user", "content": "count with me"}]
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    seen, texts, real_chat, real_enc = [], [], serve.Engine.chat, serve.Engine.enc

    def chat_seen(self, req, *a, **k):
        seen.append(req.get("thinking_mode"))
        return real_chat(self, req, *a, **k)

    def enc_seen(self, msgs, think):
        t = real_enc(self, msgs, think)
        texts.append(t)
        return t

    def ask(extra, path="/v1/messages"):  # 300 tokens: room for an answer after the thinking
        seen.clear()
        c, r = h.post(path, {"model": "m", "messages": m, "max_tokens": 300, **extra})
        return c, r, (seen[0] if seen else None)
    h = Http(e)
    serve.Engine.chat = chat_seen
    try:
        levels = [ask({"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": x}})[2] for x in serve.ANTHROPIC_EFFORTS]
        forms = {k: ask(v) for k, v in (
            ("adaptive", {"thinking": {"type": "adaptive"}}), ("adaptive, display", {"thinking": {"type": "adaptive", "display": "omitted"}}),
            ("enabled 50", {"thinking": {"type": "enabled", "budget_tokens": 50}}), ("disabled", {"thinking": {"type": "disabled"}}),
            ("effort alone", {"output_config": {"effort": "high"}}), ("effort, disabled", {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}),
            ("effort, enabled 50", {"thinking": {"type": "enabled", "budget_tokens": 50}, "output_config": {"effort": "low"}}))}
        c, r, fmt_mode = ask({"thinking": {"type": "enabled", "budget_tokens": 20},  # (the stand-in's thinking ends only at a budget)
                              "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema}}})
        fmt_text = "".join(x["text"] for x in r.get("content", []) if x["type"] == "text")
        bad = {k: ask(v)[:2] for k, v in (("effort huge", {"output_config": {"effort": "huge"}}),
                                         ("two efforts", {"reasoning_effort": "low", "output_config": {"effort": "low"}}))}
        e.default_kwargs = {"reasoning_effort": "medium"}
        default_mode = ask({"thinking": {"type": "adaptive"}})[2]
        e.default_kwargs = {}
        # count_tokens: the same rendered prompt as the request
        serve.Engine.enc = enc_seen
        same = {}
        for k, v in (("plain", {}), ("adaptive, reasoning_effort", {"thinking": {"type": "adaptive"}, "reasoning_effort": "low"}),
                     ("enabled, reasoning_effort", {"thinking": {"type": "enabled", "budget_tokens": 50}, "reasoning_effort": "low"}),
                     ("adaptive, output_config.effort", {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}})):
            texts.clear()
            c1, r1 = h.post("/v1/messages/count_tokens", {"model": "m", "messages": m, **v})
            counted = texts[-1] if texts else None
            texts.clear()
            c2, r2, _ = ask(v)
            u = r2.get("usage", {})  # Anthropic's usage: input_tokens past the cached ones
            same[k] = (c1, c2, r1.get("input_tokens"), u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0),
                       counted is not None and counted in texts)
    finally:
        h.close()
        serve.Engine.chat, serve.Engine.enc = real_chat, real_enc
    say("anthropic_effort.levels", levels == ["thinking:low", "thinking:medium", "thinking:xhigh", "thinking:xhigh", "thinking:xhigh"], f"{levels}")
    want = {"adaptive": "thinking", "adaptive, display": "thinking", "enabled 50": "thinking", "disabled": "chat", "effort alone": "chat",
            "effort, disabled": "chat", "effort, enabled 50": "thinking:low"}
    say("anthropic_effort.thinking_forms", all(forms[k][0] == 200 and forms[k][2] == v for k, v in want.items()),
        "; ".join(f"{k}: {c} {t}" for k, (c, _, t) in forms.items()))
    try:
        fmt_ok = isinstance(json.loads(fmt_text).get("a"), int)
    except (ValueError, AttributeError):
        fmt_ok = False
    say("anthropic_effort.with_format", c == 200 and fmt_mode == "thinking:low" and fmt_ok, f"{c} {fmt_mode} {fmt_text!r}")
    say("anthropic_effort.bad_values_400", all(c == 400 for c, _ in bad.values()), f"{ {k: (c, r['error']['message'][:60]) for k, (c, r) in bad.items()} }")
    say("anthropic_effort.server_default", default_mode == "thinking:medium", f"{default_mode}")
    say("anthropic_effort.count_tokens_same", all(c1 == c2 == 200 and a == b and seen_ok for c1, c2, a, b, seen_ok in same.values()), f"{same}")
    # the template levels of the table, against each model's chat module
    here = os.path.dirname(os.path.abspath(__file__))

    def module(t):
        spec = importlib.util.spec_from_file_location(f"chat_{t}", os.path.join(here, "models", t, "chat.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    q, g, hy, ik = module("qwen4_exp"), module("glm5_next"), module("hy_v4_flash"), module("inkling2")
    glm_ok = all(f"Reasoning Effort: {lv.capitalize()}" in g.encode([{"role": "user", "content": "x"}], effort=lv) for lv in ("low", "high", "max"))
    LV = {t: tuple(v.get("efforts", ())) for t, v in serve.model_registry.MODELS.items()}
    say("anthropic_effort.table_matches_templates", LV["qwen4_exp"] == tuple(sorted(q.EFFORT_TEXT, key=serve.ANTHROPIC_EFFORTS.index))
        and LV["hy_v4_flash"] == tuple(x for x in reversed(hy.EFFORTS) if x != "no_think") and glm_ok
        and LV["glm5_next"] == ("low", "high", "max")
        and LV["inkling2"] == tuple(x for x in serve.ANTHROPIC_EFFORTS if x in ik.EFFORT_MAP)
        and all(ik.effort_of(serve.template_effort("inkling2", x)) == x for x in serve.ANTHROPIC_EFFORTS), f"{LV}")
    # counter-example: serve's count_tokens with the earlier rule (the thinking of the request without its effort)
    keep = serve.Handler.count_tokens

    def count_old(self, req):
        msgs, tools = serve.from_anthropic(req)
        think = serve.anthropic_options(req, self.eng.think_of(req))[1] if req.get("thinking") else self.eng.think_of(req)
        return self.reply(200, {"input_tokens": len(self.eng.tok.encode(self.eng.enc(self.eng.with_tools(msgs, tools)[0], think)))})
    serve.Handler.count_tokens = count_old
    h = Http(e)
    try:
        v = {"thinking": {"type": "adaptive"}, "reasoning_effort": "low"}
        _, r1 = h.post("/v1/messages/count_tokens", {"model": "m", "messages": m, **v})
        _, r2 = h.post("/v1/messages", {"model": "m", "messages": m, "max_tokens": 8, **v})
    finally:
        h.close()
        serve.Handler.count_tokens = keep
    u = r2.get("usage", {})
    caught("anthropic_effort.count_without_effort", r1.get("input_tokens") != u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0),
           f"count_tokens {r1.get('input_tokens')}, the request's prompt {u.get('input_tokens', 0) + u.get('cache_read_input_tokens', 0)}")
    # count_tokens answers what /v1/messages refuses with the same 400, not a closed connection
    import http.client
    import responses_api
    bad = {"stop": ["3"], "chat_template_kwargs": {"enable_thinking": True}, "thinking_budget": 8, "logprobs": True, "top_logprobs": 2,
           "n": 2, "parallel_tool_calls": False}
    cases = {k: {k: v} for k, v in bad.items()}
    cases.update({"effort huge": {"output_config": {"effort": "huge"}}, "output_format text": {"output_format": {"type": "text"}},
                  "format and response_format": {"output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}},
                                                 "response_format": {"type": "json_object"}},
                  "thinking odd": {"thinking": {"type": "odd"}},
                  "chat-shaped tools": {"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]}})

    def both():
        out = {}
        h = Http(e)
        try:
            for k, v in cases.items():
                try:
                    c1, r1 = h.post("/v1/messages/count_tokens", {"model": "m", "messages": m, **v})
                except (http.client.HTTPException, ConnectionError) as x:
                    c1, r1 = 0, {"error": {"message": type(x).__name__}}
                c2, r2 = h.post("/v1/messages", {"model": "m", "messages": m, "max_tokens": 8, **v})
                out[k] = (c1, c2, r1["error"]["message"] == r2["error"]["message"] if c1 == c2 == 400 else False)
        finally:
            h.close()
        return out
    got = both()
    say("anthropic_effort.count_tokens_400", sorted(bad) == sorted(responses_api.REFUSED["messages"]) and all(ok for _, _, ok in got.values()),
        f"{got}")
    keep = serve.Handler.answered
    serve.Handler.answered = lambda self, fn, *a: fn(*a)
    try:
        with contextlib.redirect_stderr(open(os.devnull, "w")):
            got = both()
    finally:
        serve.Handler.answered = keep
    caught("anthropic_effort.count_tokens_closes", not all(ok for _, _, ok in got.values()), f"{ {k: c1 for k, (c1, _, _) in got.items()} }")


# ---- whether a turn thinks is each model's chat.py's to say (Format.thinks): every route to a thinking_mode (Anthropic's
# effort, reasoning_effort, thinking), streamed or not, the thinking closed or cut, gives the reasoning apart from the answer
DS_ENCODING = """eos_token, thinking_end_token = "<eos>", "</think>"
dsml_token, tool_calls_block_name = "|DSML|", "function_calls"
REASONING_EFFORT_MAPPINGS = {"low": 50, "high": 75, "max": 100}


def encode_messages(msgs, thinking_mode="chat", reasoning_effort=None):  # a stand-in of DeepSeek-V4.1's encoding (chat and thinking modes)
    return "".join(f"<{m['role']}>{m.get('content') or ''}" for m in msgs) + "<assistant>" + ("<think>" if thinking_mode == "thinking" else "")


def parse_message_from_completion_text(text, thinking_mode):
    r, c = ("", text)
    if thinking_mode == "thinking" and thinking_end_token in text:
        r, _, c = text.partition(thinking_end_token)
    return {"role": "assistant", "content": c.removesuffix(eos_token), "reasoning_content": r, "tool_calls": []}
"""


def check_thinks(ckpt):
    import serve
    root = tempfile.mkdtemp(prefix="stbl-test-thinks-")
    for t in ("glm5_next", "hy_v4_flash", "deepseek_v41"):  # stand-in checkpoints: the model's config.json (DeepSeek: its encoding)
        d = os.path.join(root, t)
        os.makedirs(os.path.join(d, "encoding"))
        json.dump({"model_type": t}, open(os.path.join(d, "config.json"), "w"))
        open(os.path.join(d, "encoding", "encoding.py"), "w").write(DS_ENCODING)
    m = [{"role": "user", "content": "count with me"}]
    rows, bad, fake_eos = 0, [], FakeTok().decode([EOS])
    for t, d in [("qwen4_exp", ckpt)] + [(t, os.path.join(root, t)) for t in ("glm5_next", "hy_v4_flash", "deepseek_v41")]:
        e = make_engine(d)
        end = e.E.thinking_end
        levels = serve.model_registry.MODELS[t].get("efforts", ())
        routes = [("messages", f"effort {x}", {"thinking": {"type": "adaptive"}, "output_config": {"effort": x}}) for x in serve.ANTHROPIC_EFFORTS]
        routes += [("messages", "adaptive", {"thinking": {"type": "adaptive"}})]
        try:  # a budget needs the end of thinking as one token: on the stand-in tokenizer Hunyuan's is several (no budget route)
            e.think_end_id()
            routes += [("messages", "enabled", {"thinking": {"type": "enabled", "budget_tokens": 500}})]
        except ValueError:
            pass
        routes += [("messages", f"reasoning_effort {x}", {"thinking": {"type": "adaptive"}, "reasoning_effort": x}) for x in levels]
        routes += [("chat", f"reasoning_effort {x}", {"reasoning_effort": x}) for x in levels]
        routes += [("chat", "enable_thinking", {"chat_template_kwargs": {"enable_thinking": True}})]
        h = Http(e)
        try:
            for ep, name, extra in routes:
                for stream in (False, True):
                    for cut in (False, True):
                        script(e, "Plan it." if cut else "Plan it." + end + "Done.")
                        if ep == "chat":
                            c, r = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 60, "stream": stream, **extra}, raw=stream)
                        else:
                            c, r = h.post("/v1/messages", {"model": "m", "messages": m, "max_tokens": 60, "stream": stream, **extra}, raw=stream)
                        think, text = "", ""
                        if c == 200 and stream:
                            for name_, ev in sse_events(r):
                                if ep == "chat" and isinstance(ev, dict) and ev.get("choices"):
                                    dl = ev["choices"][0].get("delta") or {}
                                    think, text = think + (dl.get("reasoning_content") or ""), text + (dl.get("content") or "")
                                elif ep == "messages" and name_ == "content_block_delta":
                                    think += ev["delta"].get("thinking", "")
                                    text += ev["delta"].get("text", "")
                        elif c == 200 and ep == "chat":
                            msg = r["choices"][0]["message"]
                            think, text = msg.get("reasoning_content") or "", msg.get("content") or ""
                        elif c == 200:
                            think = "".join(b.get("thinking", "") for b in r["content"] if b["type"] == "thinking")
                            text = "".join(b.get("text", "") for b in r["content"] if b["type"] == "text")
                        if t != "qwen4_exp":  # the stand-in's end token is Qwen's: on another model's format it shows as text
                            think, text = think.replace(fake_eos, ""), text.replace(fake_eos, "")
                        ok = c == 200 and think.strip() == "Plan it." and text.strip() == ("" if cut else "Done.")
                        rows += 1
                        if not ok:
                            bad.append(f"{t} {ep} {name} {'stream' if stream else 'not'} {'cut' if cut else 'closed'}: {c} think {think!r} text {text!r}")
            script(e, None)
        finally:
            h.close()
    say("thinks.every_route", not bad, f"{rows} requests; " + ("; ".join(bad[:4]) if bad else "the reasoning apart from the answer in each"))
    # counter-example: the earlier rule (a thinking_mode thinks when it starts with "thinking"; Hunyuan's levels bare)
    keep, keep_eff = model_registry_thinks(), serve.template_effort
    import model_registry
    model_registry.Format.thinks = lambda self, mode: (mode or "chat").startswith("thinking")
    serve.template_effort = lambda t, x: keep_eff(t, x).removeprefix("thinking:")
    try:
        e = make_engine(os.path.join(root, "hy_v4_flash"))
        h = Http(e)
        try:
            script(e, "Plan it." + e.E.thinking_end + "Done.")
            c, raw = h.post("/v1/messages", {"model": "m", "messages": m, "max_tokens": 60, "stream": True,
                                             "thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}, raw=True)
            script(e, None)
        finally:
            h.close()
    finally:
        model_registry.Format.thinks, serve.template_effort = keep, keep_eff
    text = "".join(ev["delta"].get("text", "") for n_, ev in sse_events(raw) if n_ == "content_block_delta")
    caught("thinks.prefix_rule", "Plan it." in text, f"the streamed answer {text!r}")


def model_registry_thinks():
    import model_registry
    return model_registry.Format.thinks


# ---- /v1/messages: tool_use blocks, then tool_result blocks in the next user message, as chat's tool calls and tool messages
def check_anthropic_tools(ckpt):
    import serve
    e = make_engine(ckpt)
    seen, real_chat = [], serve.Engine.chat

    def chat_seen(self, req, *a, **k):
        seen.append(req["messages"])
        return real_chat(self, req, *a, **k)
    u0 = {"role": "user", "content": "weather in a and b?"}

    def use(i, city):
        return {"type": "tool_use", "id": f"toolu_{i}", "name": "get_weather", "input": {"city": city}}

    def res(i, content, **k):
        return {"type": "tool_result", "tool_use_id": f"toolu_{i}", "content": content, **k}
    conv = {
        "one": [u0, {"role": "assistant", "content": [{"type": "text", "text": "Let me look."}, use(1, "a")]},
                {"role": "user", "content": [res(1, "sunny")]}],
        "two, out of order, text after": [u0, {"role": "assistant", "content": [use(1, "a"), use(2, "b")]},
                                          {"role": "user", "content": [res(2, "rain"), res(1, "sunny"), {"type": "text", "text": "and tomorrow?"}]}],
        "error": [u0, {"role": "assistant", "content": [use(1, "a")]}, {"role": "user", "content": [res(1, "no such city", is_error=True)]}],
        "blocks": [u0, {"role": "assistant", "content": [use(1, "a")]},
                   {"role": "user", "content": [res(1, [{"type": "text", "text": "sunny"}, {"type": "text", "text": "22 C"}])]}]}
    want = {"one": [("tool", "toolu_1", "sunny")], "two, out of order, text after": [("tool", "toolu_1", "sunny"), ("tool", "toolu_2", "rain"), ("user", None, None)],
            "error": [("tool", "toolu_1", "Error: no such city")], "blocks": [("tool", "toolu_1", "sunny\n22 C")]}
    refused = {
        "image in a result": [u0, {"role": "assistant", "content": [use(1, "a")]},
                              {"role": "user", "content": [res(1, [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}])]}],
        "no such tool_use": [u0, {"role": "assistant", "content": [use(1, "a")]}, {"role": "user", "content": [res(9, "x")]}],
        "a call without its result": [u0, {"role": "assistant", "content": [use(1, "a"), use(2, "b")]}, {"role": "user", "content": [res(1, "x")]}],
        "text before the results": [u0, {"role": "assistant", "content": [use(1, "a")]},
                                    {"role": "user", "content": [{"type": "text", "text": "here"}, res(1, "x")]}]}
    h = Http(e)
    serve.Engine.chat = chat_seen
    try:
        got = {}
        for k, msgs in conv.items():
            seen.clear()
            c, r = h.post("/v1/messages", {"model": "m", "messages": msgs, "max_tokens": 20, "tools": ATOOLS})
            tail = seen[0][len(seen[0]) - len(want[k]):] if seen else []
            got[k] = (c, [(x["role"], x.get("tool_call_id"), x.get("content") if x["role"] == "tool" else None) for x in tail],
                      seen[0][-len(want[k]) - 1].get("tool_calls") if seen else None)
        bad = {k: h.post("/v1/messages", {"model": "m", "messages": msgs, "max_tokens": 20, "tools": ATOOLS}) for k, msgs in refused.items()}
        # streamed tool_use: the event order of Anthropic's API
        script(e, call_text("get_weather", [("city", "Irvine")]))
        c, raw = h.post("/v1/messages", {"model": "m", "messages": [u0], "max_tokens": 200, "tools": ATOOLS, "stream": True}, raw=True)
        script(e, None)
        evs = sse_events(raw)
        # a conversation as Claude Code sends it: question, tool call, tool result, answer (system blocks, metadata, stream)
        cc = {"model": "m", "max_tokens": 200, "stream": True, "tools": ATOOLS, "metadata": {"user_id": "u"},
              "system": [{"type": "text", "text": "You are a coding agent.", "cache_control": {"type": "ephemeral"}}]}
        script(e, call_text("get_weather", [("city", "Irvine")]))
        c1, raw1 = h.post("/v1/messages", {**cc, "messages": [{"role": "user", "content": [{"type": "text", "text": "weather in Irvine?"}]}]}, raw=True)
        ev1 = sse_events(raw1)
        tu = next((ev["content_block"] for n_, ev in ev1 if n_ == "content_block_start" and ev["content_block"]["type"] == "tool_use"), None)
        args = "".join(ev["delta"].get("partial_json", "") for n_, ev in ev1 if n_ == "content_block_delta")
        script(e, "It is sunny in Irvine.")
        turn2 = [{"role": "user", "content": [{"type": "text", "text": "weather in Irvine?"}]},
                 {"role": "assistant", "content": [{**tu, "input": json.loads(args)}] if tu else []},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu["id"] if tu else "x", "content": "sunny, 22 C"}]}]
        c2, raw2 = h.post("/v1/messages", {**cc, "messages": turn2}, raw=True)
        script(e, None)
        ev2 = sse_events(raw2)
    finally:
        h.close()
        serve.Engine.chat = real_chat
    say("anthropic_tools.results_as_tool_messages", all(c == 200 and tail == want[k] and calls for k, (c, tail, calls) in got.items()),
        "; ".join(f"{k}: {c} {tail}" for k, (c, tail, _) in got.items()))
    say("anthropic_tools.refused", all(c == 400 for c, _ in bad.values()), "; ".join(f"{k}: {c} {r['error']['message'][:70]!r}" for k, (c, r) in bad.items()))
    names = [n_ for n_, _ in evs]
    starts = [ev["content_block"]["type"] for n_, ev in evs if n_ == "content_block_start"]
    deltas = [ev["delta"]["type"] for n_, ev in evs if n_ == "content_block_delta"]
    stop = next((ev["delta"]["stop_reason"] for n_, ev in evs if n_ == "message_delta"), None)
    say("anthropic_tools.stream_events", c == 200 and names[0] == "message_start" and names[-1] == "message_stop" and starts == ["tool_use"]
        and deltas and set(deltas) == {"input_json_delta"} and names.count("content_block_stop") == 1 and stop == "tool_use",
        f"{names}; blocks {starts}; deltas {sorted(set(deltas))}; stop_reason {stop}")
    answer = "".join(ev["delta"].get("text", "") for n_, ev in ev2 if n_ == "content_block_delta")
    say("anthropic_tools.claude_code_turns", c1 == 200 and tu is not None and json.loads(args) == {"city": "Irvine"} and c2 == 200
        and answer == "It is sunny in Irvine.", f"turn 1 {c1} {tu and tu['name']} {args}; turn 2 {c2} {answer!r}")
    # counter-example: tool_result blocks passed to the encoding as they are (the earlier rule)
    keep = serve.tool_results
    serve.tool_results = lambda blocks, calls: [{"role": "user", "content": blocks}]
    h = Http(e)
    try:
        c, _ = h.post("/v1/messages", {"model": "m", "messages": conv["one"], "max_tokens": 20, "tools": ATOOLS})
    finally:
        h.close()
        serve.tool_results = keep
    caught("anthropic_tools.blocks_as_they_are", c != 200, f"{c}")


def check_more_samplers(ckpt):
    import gen_opts
    import responses_api
    import serve
    m = [{"role": "user", "content": "samplers"}]

    def run_both(q, n=60, mdl=None):
        a = make_engine(ckpt, model=mdl)
        a.fake.leaf_every = 2
        o1 = chat(a, {"messages": m, "max_tokens": n, **q})[0]
        b = make_engine(ckpt, model=mdl)
        b.fake.max_drafts, b.fake.leaf_every = 0, 0
        o2 = chat(b, {"messages": m, "max_tokens": n, **q})[0]
        return o1, o2
    # with drafts and leaves = one token a forward (sampled: the same seed)
    res = {}
    for name, q in (("xtc", {"temperature": 0.9, "seed": 5, "xtc_probability": 0.5, "xtc_threshold": 0.05}),
                    ("mirostat2", {"temperature": 1.0, "seed": 6, "mirostat": 2, "mirostat_tau": 2.0, "mirostat_eta": 1.0}),
                    ("mirostat1", {"temperature": 1.0, "seed": 7, "mirostat": 1, "mirostat_tau": 3.0}),
                    ("dry_sampled", {"temperature": 0.8, "seed": 8, "dry_multiplier": 0.8})):
        o1, o2 = run_both(q)
        res[name] = o1 == o2
    say("samplers.drafts_do_not_change_it", all(res.values()), f"{res}")
    # XTC against its definition: which tokens stay, and how often it fires
    S = serve.Sampler(1.0, seed=3, xtc=(0.5, 0.1))
    x = np.log(np.array([0.5, 0.25, 0.12, 0.08, 0.05], np.float64))
    fired, same = 0, True
    for t in range(400):
        got = S.kept(x.copy(), t)
        want = ref_xtc_keep(x, S.xtc_draw(t), 0.5, 0.1)
        same &= (list(range(5)) if got is None else sorted(got.tolist())) == want
        fired += got is not None and len(got) < 5
    say("samplers.xtc_definition", same and 160 <= fired <= 240 and sorted(S.kept(x.copy(), next(t for t in range(400) if S.xtc_draw(t) < 0.5)).tolist()) == [2, 3, 4],
        f"kept sets as written apart {same}; fired at {fired} of 400 positions (probability 0.5); when it fires only the 0.12 one of those >= 0.1 stays")
    # mirostat: a lower target surprise gives tokens of lower surprise; the bound follows the tokens
    sur = {}
    for tau in (1.0, 6.0):
        e = make_engine(ckpt)
        e.fake.leaf_every = 2
        o, _ = chat(e, {"messages": m, "max_tokens": 120, "temperature": 1.0, "seed": 9, "mirostat": 2, "mirostat_tau": tau})
        P = FakeTok().encode(e.enc(m, "chat"))
        s = []
        for i, t in enumerate(o):
            z = e.model.logits(P + o[:i]).astype(np.float64)
            lp = z - (z.max() + np.log(np.exp(z - z.max()).sum()))
            s.append(-lp[t] / np.log(2))
        sur[tau] = float(np.mean(s))
    say("samplers.mirostat_target", sur[1.0] < sur[6.0], f"mean surprise (bits) at tau 1: {sur[1.0]:.2f}, at tau 6: {sur[6.0]:.2f}")
    # a target above the text's own surprise: the bound only grows (mu -= eta (s - tau) with s < tau) and never cuts, so the output is plain
    # sampling at the same seed (the same noise), whatever the target
    outs = {}
    for name, q in (("plain", {}), ("tau30", {"mirostat": 2, "mirostat_tau": 30.0}), ("tau60", {"mirostat": 2, "mirostat_tau": 60.0})):
        e = make_engine(ckpt)
        e.fake.leaf_every = 2
        outs[name] = chat(e, {"messages": m, "max_tokens": 80, "temperature": 1.0, "seed": 9, **q})[0]
    say("samplers.mirostat_above_target_is_plain", outs["plain"] == outs["tau30"] == outs["tau60"] and outs["plain"] != chat(
        (lambda e: (setattr(e.fake, "leaf_every", 2), e)[1])(make_engine(ckpt)), {"messages": m, "max_tokens": 80, "temperature": 1.0, "seed": 9, "mirostat": 2,
                                                                              "mirostat_tau": 1.0})[0],
        "targets 30 and 60 bits (above the stand-in's own surprise) give plain sampling's tokens; target 1 does not")
    # DRY (greedy) against one token at a time with DRY written apart, on a script that repeats the prompt
    rep = "the cat sat on the mat. " * 4
    mm = [{"role": "user", "content": rep}]
    e = make_engine(ckpt)
    e.fake.leaf_every = 2
    script(e, rep * 3)
    q = {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2}
    o, _ = chat(e, {"messages": mm, "max_tokens": 80, **q})
    P = FakeTok().encode(e.enc(mm, "chat"))
    brk = {BASE + ord(c) for c in "\n:\"*"}
    want = []
    while len(want) < 80:
        want.append(int(np.argmax(ref_dry(e.model.logits(P + want), P + want, 0.8, 1.75, 2, brk))))
        if want[-1] in FakeTok.eos_ids:
            break
    plain = FakeTok().encode(rep * 3)[:80]
    script(e, None)

    # the same keys on /v1/responses and /v1/messages: the same text as on chat (DRY greedy on the repeating script; XTC and
    # mirostat with a seed), and not the text without them
    def three():
        h = Http(e)
        try:
            out = {}
            for name, q2, msgs in (("dry", q, mm), ("xtc", {"temperature": 0.9, "seed": 5, "xtc_probability": 0.5, "xtc_threshold": 0.05}, m),
                                   ("mirostat", {"temperature": 1.0, "seed": 6, "mirostat": 2, "mirostat_tau": 2.0}, m)):
                script(e, rep * 3 if name == "dry" else None)
                bare = {k: v for k, v in q2.items() if k in ("temperature", "seed")}
                t = [h.post("/v1/chat/completions", {"messages": msgs, "max_tokens": 40, **w})[1]["choices"][0]["message"]["content"] for w in (q2, bare)]
                _, r = h.post("/v1/responses", {"input": msgs[-1]["content"], "max_output_tokens": 40, **q2})
                _, c = h.post("/v1/messages", {"messages": msgs, "max_tokens": 40, **q2})
                got = ["".join(x["text"] for it in r["output"] if it["type"] == "message" for x in it["content"]),
                       "".join(x["text"] for x in c["content"] if x["type"] == "text")]
                out[name] = t[0] != t[1] and got == [t[0], t[0]]
            script(e, None)
            return out
        finally:
            h.close()
    res = three()
    say("samplers.on_every_endpoint", all(res.values()), f"chat = responses = messages, and not the text without them: {res}")
    keep_keys = responses_api.CHAT_KEYS
    responses_api.CHAT_KEYS = tuple(k for k in keep_keys if not k.startswith(("dry_", "xtc_", "mirostat")))
    try:  # counter-example: the keys dropped on the way (the endpoints answer as without them)
        res = three()
    finally:
        responses_api.CHAT_KEYS = keep_keys
    caught("samplers.dropped_on_the_way", not all(res.values()), f"{res}")
    say("samplers.dry_greedy", o == want and o != plain, f"equal to one at a time {o == want}; left the script's loop at token "
        f"{next((i for i in range(min(len(o), len(plain))) if o[i] != plain[i]), None)}")
    # neutral values: the plain path; bad values and combinations: 400
    e = make_engine(ckpt)
    e.fake.leaf_every = 2
    plain = chat(e, {"messages": m, "max_tokens": 40})[0]
    neutral = chat(e, {"messages": m, "max_tokens": 40, "dry_multiplier": 0, "xtc_probability": 0, "mirostat": 0})
    say("samplers.neutral_is_plain", neutral[0] == plain and e.last_choice is None and e.fake.full == 0, "no Choice, no full logits")
    h = Http(e)
    try:
        codes = [h.post("/v1/chat/completions", {"messages": m, "max_tokens": 5, **q})[0] for q in (
            {"temperature": 1, "mirostat": 3}, {"temperature": 1, "mirostat": 2, "top_k": 5}, {"temperature": 1, "xtc_probability": 2},
            {"dry_multiplier": 1, "dry_base": 1}, {"dry_multiplier": 1, "dry_sequence_breakers": "x"}, {"temperature": 1, "mirostat": 2, "draft_accept_ratio": 0.5},
            {"temperature": 1, "mirostat": 2, "response_format": {"type": "json_object"}}, {"temperature": 1, "mirostat_tau": -1})]
    finally:
        h.close()
    say("samplers.bad_values_400", codes == [400] * 8, f"{codes}")
    # a server default top_k with a request's mirostat: the 400 says where it comes from; the request's top_k 0 lifts it
    e.default_gen = {"top_k": 5}
    h = Http(e)
    try:
        c1, r1 = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 5, "temperature": 1, "mirostat": 2})
        c2, _ = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 5, "temperature": 1, "mirostat": 2, "top_k": 0})
    finally:
        h.close()
        e.default_gen = {}
    say("samplers.default_named", c1 == 400 and "--override-generation-config" in r1["error"]["message"] and c2 == 200, f"{c1} {c2}")
    # counter-examples: mirostat's bound of the round's start for every row; XTC drawn by the row, not the position; DRY without breakers
    keep_r = serve.Choice.round

    def round_start_mu(self, buf, toks, n_d, leaf, depth, p, nx):
        if not (self.s is not None and self.s.miro):
            return keep_r(self, buf, toks, n_d, leaf, depth, p, nx)
        g = [self.s.miro_pick(buf[q], p + q + 1, self.s.mu) for q in range(n_d + 1)]
        g += [self.s.miro_pick(buf[n_d + 1], p + depth + 1, self.s.mu)] if leaf else []
        self.buf, self.g = buf, g
        return g
    serve.Choice.round = round_start_mu
    try:
        o1, o2 = run_both({"temperature": 1.0, "seed": 6, "mirostat": 2, "mirostat_tau": 2.0, "mirostat_eta": 1.0})
        caught("samplers.mirostat_round_start", o1 != o2, "every row at the round's first bound")
    finally:
        serve.Choice.round = keep_r
    keep = serve.Sampler.xtc_draw

    def by_call(self, t):  # a draw per call (a running generator): rows verified and dropped use draws up
        self.n_draw = getattr(self, "n_draw", 0) + 1
        return keep(self, self.n_draw)
    serve.Sampler.xtc_draw = by_call
    try:
        o1, o2 = run_both({"temperature": 0.9, "seed": 5, "xtc_probability": 0.5, "xtc_threshold": 0.05})
        caught("samplers.xtc_not_by_position", o1 != o2, "a draw per call, not per position")
    finally:
        serve.Sampler.xtc_draw = keep
    keep = gen_opts.LogitProc.breaker
    gen_opts.LogitProc.breaker = lambda self, t: False
    try:
        e = make_engine(ckpt)
        e.fake.leaf_every = 2
        script(e, rep * 3)
        o, _ = chat(e, {"messages": mm, "max_tokens": 80, **q})
        script(e, None)
        caught("samplers.dry_no_breakers", o != want, "matches run through the breakers")
    finally:
        gen_opts.LogitProc.breaker = keep


def check_end_token(ckpt):
    """The model answering with an end token that is not the chat format's own (Qwen's <|endoftext|>, then <|im_end|>): no
    reply carries it as text, streamed or not (chat, Anthropic, an Anthropic assistant prefill)."""
    import inspect
    import serve

    def texts():
        eng = make_engine(ckpt)
        end, out = SPECIAL.index("<|endoftext|>"), {}
        h = Http(eng)
        try:
            for name, path, msgs in (("messages", "/v1/messages", [{"role": "user", "content": "hi"}]),
                                     ("prefill", "/v1/messages", [{"role": "user", "content": "Finish: it is"}, {"role": "assistant", "content": "It is"}]),
                                     ("chat", "/v1/chat/completions", [{"role": "user", "content": "hi"}])):
                for stream in (False, True):
                    eng.model.script = [end, EOS]
                    c, r = h.post(path, {"max_tokens": 16, "messages": msgs, "stream": stream}, raw=stream)
                    if stream:
                        ev = [json.loads(x[6:]) for x in r.split("\n") if x.startswith("data: ") and x != "data: [DONE]"]
                        t = "".join((e.get("delta") or {}).get("text", "") for e in ev) + "".join(
                            (ch.get("delta") or {}).get("content") or "" for e in ev for ch in e.get("choices", []))
                    else:
                        t = "".join(b.get("text", "") for b in r.get("content", [])) if path == "/v1/messages" else r["choices"][0]["message"].get("content") or ""
                    out[f"{name} {'streamed' if stream else 'whole'}"] = (c, t)
        finally:
            h.close()
        return out
    r = texts()
    say("end_token.not_text", all(c == 200 and t == "" for c, t in r.values()), f"{r}")
    with put(serve, said=lambda tok, eos_ids, out, stop_ids=(): (tok.decode([t for t in out if t not in stop_ids]), False)):  # counter-example: only the request's stop ids left out
        r2 = texts()
    caught("end_token.streamed_as_text", any("<|endoftext|>" in t for _, t in r2.values()), f"{r2}")


def check_shapes(ckpt):
    """A request body is read as UTF-8 (a leading byte order mark ignored): other encodings and broken sequences are a 400 that
    says so; a value a template or a converter cannot read (a tool call's id, type or name not a string; a message of the
    wrong type) is a 400 with its reason, not a server error; so is a /v1/completions prompt that is missing, not a string or
    of no tokens, a body that is no JSON object, an empty messages list, and tools that are no list of objects."""
    import http.client
    import serve
    eng = make_engine(ckpt)
    h = Http(eng)

    def send(body):
        c = http.client.HTTPConnection(*h.httpd.server_address[:2], timeout=60)
        try:
            c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read().decode(errors="replace")
        finally:
            c.close()

    def encodings():
        r = {"messages": [{"role": "user", "content": "hi ∀"}], "max_tokens": 4}
        t = json.dumps(r, ensure_ascii=False)
        bodies = {"utf-16-le": t.encode("utf-16-le"), "utf-16": t.encode("utf-16"), "utf-32": t.encode("utf-32"),
                  "bad utf-8": t.encode()[:-10] + b"\xff\xfe" + t.encode()[-10:], "lone surrogate": t.replace("∀", "\ud800").encode("utf-8", "surrogatepass"),
                  "utf-8 bom": b"\xef\xbb\xbf" + t.encode(), "utf-8": json.dumps({**r, "messages": [{"role": "user", "content": "你好 \U0001F600"}]},
                                                                                       ensure_ascii=False).encode(),
                  "escaped pair": json.dumps({**r, "messages": [{"role": "user", "content": "\U0001F600"}]}).encode()}
        return {k: (lambda cr: (cr[0], "not UTF-8" in cr[1]))(send(b)) for k, b in bodies.items()}
    bad = ("utf-16-le", "utf-16", "utf-32", "bad utf-8", "lone surrogate")
    try:
        enc = encodings()
        say("shapes.utf8_only", all(enc[k][0] == 400 for k in bad) and all(enc[k][1] for k in ("utf-16", "utf-32", "bad utf-8", "lone surrogate"))
            and all(enc[k][0] == 200 for k in ("utf-8 bom", "utf-8", "escaped pair")), f"(code, said not UTF-8): {enc}")
        keep = serve.parse_body
        serve.parse_body = lambda b: json.loads(b or b"{}")  # counter-example: json.loads guesses the encoding of the bytes
        try:
            enc2 = encodings()
        finally:
            serve.parse_body = keep
        caught("shapes.encoding_guessed", any(enc2[k][0] == 200 for k in bad), f"{enc2}")
        bad_v = {"id": [{"": {}}] * 3, "type": 1, "name": {"a": 1}}
        r = {k: run(lambda: chat(eng, {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [
            {"id": bad_v["id"] if k == "id" else "c1", "type": bad_v["type"] if k == "type" else "function",
             "function": {"name": bad_v["name"] if k == "function.name" else "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "r"}], "max_tokens": 2})) for k in ("id", "type", "function.name")}
        say("shapes.call_types", all(isinstance(v, str) and v.startswith("ValueError") and f"tool_calls[0].{k}: expected a string" in v
                                     for k, v in r.items()), f"{ {k: str(v)[:70] for k, v in r.items()} }")
        odd = {"/v1/chat/completions": {"messages": [{"role": "user", "content": [{"type": "text", "text": 5}]}], "max_tokens": 2},
               "/v1/messages": {"messages": [{"role": "user", "content": [5]}], "max_tokens": 2},
               "/v1/responses": {"input": [{"type": "message", "role": "user", "content": 5}], "max_output_tokens": 2},
               "/v1/messages/count_tokens": {"messages": [{"role": "user", "content": [5]}]},
               "/v1/chat/completions ": {"messages": [{"role": "user", "content": "q"}], "max_tokens": 2, "temperature": 10 ** 400}}
        got = {p: h.post(p.strip(), b) for p, b in odd.items()}
        say("shapes.odd_values_400", all(c == 400 for c, _ in got.values()), f"{ {p: (c, str(b)[:80]) for p, (c, b) in got.items()} }")
        keep = serve.SHAPE_ERRORS
        serve.SHAPE_ERRORS = ()  # counter-example: such values reach the server's own error path
        try:
            got2 = {p: run(lambda: h.post(p.strip(), b)) for p, b in odd.items()}
        finally:
            serve.SHAPE_ERRORS = keep
        caught("shapes.odd_values_unread", any(not isinstance(g, tuple) or g[0] != 400 for g in got2.values()),
               f"{ {p: (g[0] if isinstance(g, tuple) else str(g)[:60]) for p, g in got2.items()} }")
        prompts = {"none": {}, "null": {"prompt": None}, "[]": {"prompt": []}, "[1, 2]": {"prompt": [1, 2]}, "5": {"prompt": 5},
                   "empty": {"prompt": ""}, "empty, streamed": {"prompt": "", "stream": True}}

        def codes():
            r = {k: h.post("/v1/completions", {**b, "max_tokens": 2}) for k, b in prompts.items()}
            return {k: (c, b["error"]["type"], b["error"]["message"][:50]) for k, (c, b) in r.items()}
        c0, _ = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}], "max_tokens": 2, "conversation_id": "kept"})
        cur, got = eng.cur, codes()
        stayed = cur is not None and cur.sid == "kept" and eng.cur is cur
        c1, _ = h.post("/v1/completions", {"prompt": "a", "max_tokens": 2})
        say("shapes.prompt_400", c0 == c1 == 200 and all(g[:2] == (400, "invalid_request_error") for g in got.values()), f"{got}; then one token: {c1}")
        say("shapes.prompt_400_engine_untouched", stayed, "the conversation in the engine before them is in it after them")
        encode = eng.tok.encode
        eng.tok.encode = lambda t, **k: encode(t, **k) or type("Ids", (list,), {"__bool__": lambda s: True})()  # counter-example: not looked at
        try:
            got = codes()
        finally:
            eng.tok.encode = encode
        caught("shapes.empty_prompt_fed", got["empty"][0] == 500, f"{got['empty']}")
        q = [{"role": "user", "content": "q"}]
        refused = {"a list": ("/v1/chat/completions", [1], "JSON object"), "a string": ("/v1/messages", "x", "JSON object"),
                   "a list, /tokenize": ("/tokenize", [], "JSON object"),
                   "chat, no message": ("/v1/chat/completions", {"messages": [], "max_tokens": 2}, "messages is empty"),
                   "messages, no message": ("/v1/messages", {"messages": [], "max_tokens": 2}, "messages is empty"),
                   "messages, a system text alone": ("/v1/messages", {"system": "s", "messages": [], "max_tokens": 2}, "messages is empty"),
                   "chat, tools a string": ("/v1/chat/completions", {"messages": q, "tools": "x", "max_tokens": 2}, "tools must be"),
                   "chat, tools an object": ("/v1/chat/completions", {"messages": q, "tools": TOOLS[0], "max_tokens": 2}, "tools must be"),
                   "chat, tools of a string": ("/v1/chat/completions", {"messages": q, "tools": ["x"], "max_tokens": 2}, "tools must be"),
                   "messages, tools a string": ("/v1/messages", {"messages": q, "tools": "x", "max_tokens": 2}, "tools must be"),
                   "responses, tools a string": ("/v1/responses", {"input": "q", "tools": "x", "max_output_tokens": 2}, "tools must be")}
        cur = eng.cur
        got = {k: run(lambda: h.post(p, b)) for k, (p, b, _) in refused.items()}
        say("shapes.requests_400", all(isinstance(g, tuple) and g[0] == 400 and refused[k][2] in g[1]["error"]["message"] for k, g in got.items()) and eng.cur is cur,
            f"{ {k: (g[0], str(g[1])[:90]) if isinstance(g, tuple) else str(g)[:90] for k, g in got.items()} }")
        got = {k: h.post("/v1/chat/completions", {"messages": q, "tools": t, "max_tokens": 2})[0] for k, t in (("null", None), ("[]", []), ("one", TOOLS))}
        say("shapes.tools_taken", set(got.values()) == {200}, f"{got}")
    finally:
        h.close()


# ---- the next turn after a turn that ended anywhere (its prefill stopped before a piece, the client gone before a verify
# forward, max_tokens, a stop string, the end token, in a tool call or the reasoning): when the answer starts, the engine holds
# the tokens a new request of the same messages holds, in a named conversation (conversation_id, the terminal) and not
def check_resume_seq(ckpt):
    import serve
    long = " ".join(f"row {i}: the keeper logs the tide." for i in range(60))  # 2,039 tokens: pieces 512, 512, 512, the rest

    def engine(chunk_s):
        e = make_engine(ckpt, ctx=16384)
        e.fake.leaf_every = 2
        e.chunk_s = chunk_s  # 1e-9: pieces of PF_PROBE tokens (alive() asked before each); 0: one call
        e.held, real = [], e.lib.stbl_prefill  # the sequence after each prefill call
        e.lib.stbl_prefill = lambda m, arr, n, lg: (real(m, arr, n, lg), e.held.append(list(e.fake.seq)))[0]
        return e

    def stop_at(n):  # alive() that says no from its (n + 1)-th call
        k = [n]

        def alive():
            k[0] -= 1
            return k[0] >= 0
        return alive

    def turn(e, msgs, sid, given, extra, alive=None):
        """(out, st, the tokens the engine holds when the answer starts, the assistant message a client sends back)"""
        n0, req = len(e.held), {"messages": msgs, "max_tokens": 40, **extra}
        out, st = e.chat(req, sid, None, given, alive or (lambda: True))
        think = e.think_of(req)
        msg = e.parse(out, think, req.get("tools"), True, st["stop_reason"])
        back = {"role": "assistant", "content": msg.get("content") or ("" if not msg.get("tool_calls") else None),
                **{k: msg[k] for k in ("reasoning_content", "tool_calls") if msg.get(k)}}
        return out, st, (e.held[-1] if len(e.held) > n0 else None), back

    think_script = "the keeper counts rows\n</think>\n\nSixty rows."
    tool_script = "Let me check.\n\n" + call_text("get_weather", [("city", "Irvine"), ("days", "3")])
    # a case: turns (user text, request keys, script or None, alive's calls before it says no or None, the engine's chunk_s);
    # every turn after the first is compared with a new request of the same messages
    P = 1e-9
    cases = {
        "prefill_stop_before_any": [(long, {}, None, 0, P), ("now name the keeper", {}, None, None, P)],
        "prefill_stop_in_a_message": [(long, {}, None, 2, P), ("now name the keeper", {}, None, None, P)],
        "prefill_stop_at_history_end": [(long, {}, None, 4, P), ("now name the keeper", {}, None, None, P)],
        "prefill_stop_in_a_resumed_turn": [("hello", {}, None, None, P), (long, {}, None, 1, P), ("go on", {}, None, None, P)],
        "decode_stop_before_the_first_forward": [("hello there", {}, "Fine, thanks.", 0, 0), ("say more", {}, None, None, 0)],
        "decode_stop_midway": [("hello there", {}, "Fine, thanks.", 3, 0), ("say more", {}, None, None, 0)],
        "max_tokens": [("hello there", {"max_tokens": 5}, "abcdefghijklmnop", None, 0), ("say more", {}, None, None, 0)],
        "end_token_at_the_cap": [("hello there", {"max_tokens": 6}, "Fine.", None, 0), ("say more", {}, None, None, 0)],
        "stop_string": [("count", {"stop": ["two"]}, "one two three", None, 0), ("say more", {}, None, None, 0)],
        "in_a_tool_call": [("weather for 3 days?", {"tools": TOOLS, "max_tokens": 30}, tool_script, None, 0),
                           ("go on", {"tools": TOOLS}, None, None, 0)],
        "whole_tool_call": [("weather for 3 days?", {"tools": TOOLS, "max_tokens": 200}, tool_script, None, 0),
                            ("go on", {"tools": TOOLS}, None, None, 0)],
        "in_the_reasoning": [("how many rows?", {"thinking_mode": "thinking", "max_tokens": 8}, think_script, None, 0),
                             ("and the keeper?", {"thinking_mode": "thinking"}, None, None, 0)],
        "whole_reasoning": [("how many rows?", {"thinking_mode": "thinking"}, think_script, None, 0),
                            ("and the keeper?", {"thinking_mode": "thinking"}, None, None, 0)],
        "stopped_again_and_again": [(long, {}, None, 1, P), ("more " + long, {}, None, 2, P),
                                    ("hello there", {}, "Fine, thanks.", 4, 0), ("say more", {}, None, None, 0)],
        "after_three_turns": [("one", {}, None, None, 0), ("two", {}, None, None, 0), ("three", {}, None, None, 0),
                              ("four", {}, "abcdefghijklmnop", 3, 0), ("five", {}, None, None, 0)],
    }

    def run_case(turns, given, system):
        """[(turn, how it began, how the turn before ended, held equal, answer equal)] for the turns after the first (a turn
        whose prefill stopped: the tokens it fed begin the new request's; a turn the client left: its answer not compared);
        the conversation is then cleared (a new one under another id gives a new request's tokens too)."""
        e, msgs, res, ended = engine(turns[0][4]), [SYS] if system else [], [], None
        for j, (text, extra, scr, n_alive, chunk) in enumerate(turns):
            e.chunk_s = chunk
            msgs = msgs + [{"role": "user", "content": text}]
            script(e, scr)
            out, st, held, back = turn(e, msgs, "conv", given, extra, None if n_alive is None else stop_at(n_alive))
            script(e, None)
            if j:
                f = engine(0)
                script(f, scr)
                fo, _, fheld, _ = turn(f, msgs, "new", True, extra)
                cut = "prefill_stopped" in st
                res.append((j, st["how"], ended, fheld[:len(held)] == held and len(held) < len(fheld) if cut else held == fheld,
                            n_alive is not None or out == fo))
            ended = (f"prefill stopped, {st['prefill_stopped']} tokens fed" if "prefill_stopped" in st else
                     f"{st['gen_tokens']} tokens, {st['stopped'] or ('end token' if st['eos'] else 'max_tokens')}")
            msgs = msgs + [back]
        e.drop("conv")
        msgs = ([SYS] if system else []) + [{"role": "user", "content": "a new conversation"}]
        out, st, held, _ = turn(e, msgs, "conv-2", given, {})
        f = engine(0)
        fo, _, fheld, _ = turn(f, msgs, "new", True, {})
        return res + [("cleared", st["how"], ended, held == fheld, out == fo)]

    def show(res):
        return "; ".join(f"{j} after ({ended}): {how}, held {'=' if h else '!='}, answer {'=' if a else '!='}" for j, how, ended, h, a in res)

    def resumes(res):  # a turn after one that fed the engine goes on from the conversation (its tokens or a checkpoint)
        return all(how.startswith("resumed") for j, how, ended, _, _ in res if j != "cleared" and ended != "prefill stopped, 0 tokens fed")
    for name, turns in cases.items():
        for given in (True, False):
            for system in (False, True):
                res = run_case(turns, given, system)
                say(f"resume_seq.{name}.{'named' if given else 'unnamed'}{'.system' if system else ''}",
                    all(h and a for _, _, _, h, a in res) and resumes(res), show(res))
    # counter-example: a named conversation that always starts over (its output is still a new request's; it is not resumed)
    real = serve.Sessions.by_tokens
    serve.Sessions.by_tokens = lambda self, ids, among=None: (None, False) if among is not None else real(self, ids)
    try:
        missed = [name for name, turns in cases.items() if resumes(run_case(turns, True, False)) and name != "prefill_stop_before_any"]
    finally:
        serve.Sessions.by_tokens = real
    caught("resume_seq.named_always_fresh", not missed, f"named cases still resumed: {missed}")  # (that case has no turn to resume)
    # the endpoints: chat completions, Responses and Anthropic messages with a conversation id, the first answer cut by its limit
    for ep in ("chat", "responses", "messages"):
        e = engine(0)
        h = Http(e)
        try:
            msgs = [{"role": "user", "content": "hello there"}]
            script(e, "abcdefghijklmnop")
            if ep == "chat":
                c, r = h.post("/v1/chat/completions", {"messages": msgs, "max_tokens": 5, "conversation_id": "ep"})
                back = {"role": "assistant", "content": r["choices"][0]["message"]["content"]}
            elif ep == "responses":
                c, r = h.post("/v1/responses", {"input": msgs, "max_output_tokens": 5}, headers={"X-Conversation-Id": "ep"})
                back = {"role": "assistant", "content": "".join(p["text"] for it in r["output"] if it["type"] == "message" for p in it["content"])}
            else:
                c, r = h.post("/v1/messages", {"model": "m", "messages": msgs, "max_tokens": 5}, headers={"X-Conversation-Id": "ep"})
                back = {"role": "assistant", "content": "".join(b.get("text", "") for b in r["content"] if b["type"] == "text")}
            script(e, None)
            msgs = msgs + [back, {"role": "user", "content": "say more"}]
            n0 = len(e.held)
            if ep == "chat":
                c2, r2 = h.post("/v1/chat/completions", {"messages": msgs, "max_tokens": 12, "conversation_id": "ep", "stbl_ids": True})
                how, out = r2["stbl"]["how"], r2["stbl"]["ids"]
            elif ep == "responses":
                c2, r2 = h.post("/v1/responses", {"input": msgs, "max_output_tokens": 12}, headers={"X-Conversation-Id": "ep"})
                how, out = (r2.get("stbl") or {}).get("how"), None
            else:
                c2, r2 = h.post("/v1/messages", {"model": "m", "messages": msgs, "max_tokens": 12}, headers={"X-Conversation-Id": "ep"})
                how, out = (r2.get("stbl") or {}).get("how"), None
            held = e.held[-1] if len(e.held) > n0 else None
        finally:
            h.close()
        f = engine(0)
        fo, _, fheld, _ = turn(f, msgs, "new", True, {"max_tokens": 12})
        say(f"resume_seq.endpoint_{ep}", c == c2 == 200 and how == "resumed" and held == fheld and (out is None or out == fo),
            f"codes {c} {c2}, how {how!r}, held equal {held == fheld}, answer equal {out == fo if out is not None else '-'}")
    # counter-example: a named conversation fed the text the template puts after its rendered history, with the model's own
    # tokens before it (the end token closing the turn, no newline after it, a cut turn not re-read): every named case fails
    real = serve.Engine.chat
    serve.Engine.chat = text_after_history(real)
    try:
        missed = [name for name, turns in cases.items() if all(h and a for _, _, _, h, a in run_case(turns, True, False))]
    finally:
        serve.Engine.chat = real
    caught("resume_seq.text_after_history", not missed, f"named cases that still pass: {missed}")


def text_after_history(real):
    """Engine.chat (real) with a named conversation going on as it did before: the text after the history the template renders
    up to its last answer, fed after the model's own tokens (a counter-example)."""
    import serve

    def chat(self, req, sid, emit, given=True, alive=None):
        old, msgs, tools, think = self.store.get(sid) if given else None, req["messages"], req.get("tools") or None, self.think_of(req)
        k = len(old.msgs) if old and old.msgs is not None else -1
        if (k > 0 and old.think == think and old.tools == tools and old.pending and len(msgs) > k + 1 and msgs[:k] == old.msgs
                and msgs[k].get("role") == "assistant"):
            M, off = self.with_tools(msgs, tools)
            text, head = self.enc(M, think), self.enc(M[:k + 1 + off], think)
            if text.startswith(head):
                sess = self.session(sid, False)
                self.switch_to(sess)
                ids = self.tok.encode(text[len(head):], add_special_tokens=False)
                out, st = self.turn(sess, ids, self.cap_of(req), emit, 0, 0, None, alive, serve.Stopper.of(req, self.tok))
                sess.msgs, sess.tools, sess.think = [dict(m) for m in msgs], tools, think
                st["how"], st["conversation_id"] = "resumed", sess.sid
                return out, st
        return real(self, req, sid, emit, given, alive)
    return chat


def held_engine(ckpt, **kw):
    """make_engine with e.held: the sequence after each prefill call (the last one: what the engine holds when an answer starts)."""
    e = make_engine(ckpt, **kw)
    e.fake.leaf_every = 2
    e.held, real = [], e.lib.stbl_prefill
    e.lib.stbl_prefill = lambda m, arr, n, lg: (real(m, arr, n, lg), e.held.append(list(e.fake.seq)))[0]
    return e


def held_turn(e, req, sid, given=True):
    """(out, st, the tokens held when the answer started, the assistant message a client sends back)"""
    n0 = len(e.held)
    out, st = e.chat(req, sid, None, given)
    think = e.think_of(req)
    msg = e.parse(out, think, req.get("tools"), True, st["stop_reason"])
    back = {"role": "assistant", "content": msg.get("content") or "", **({"reasoning_content": msg["reasoning_content"]}
                                                                       if msg.get("reasoning_content") else {})}
    return out, st, (e.held[-1] if len(e.held) > n0 else None), back


@contextlib.contextmanager
def special_tokens(specials, eos_ids):
    """The stand-in tokenizer with another chat format's special strings (index 1: the end token serve closes a cut turn with)."""
    keep, keep_eos = list(SPECIAL), FakeTok.eos_ids
    SPECIAL[:] = specials
    FakeTok.eos_ids = frozenset(eos_ids)
    try:
        yield
    finally:
        SPECIAL[:], FakeTok.eos_ids = keep, keep_eos


def serve_checks(t, specials, eos_ids, end):
    """[(what, ok, detail)] of serve on a stand-in checkpoint of model_type t (its real chat.py; specials and eos_ids as
    special_tokens takes them, end: the id the scripted answers end with), each request's held tokens and output compared with
    a new engine's (no snapshots): a thinking client that sends each answer back without its reasoning goes on from the
    history checkpoint; a second conversation with the same system message starts at its prefix snapshot; with
    --message-checkpoints, a history changed in its middle goes on from the message checkpoint before the change.
    (test_glm_chat.py and test_hy4_chat.py run it.)"""
    d = os.path.join(tempfile.mkdtemp(prefix="stbl-test-serve-checks-"), t)
    os.makedirs(d)
    json.dump({"model_type": t}, open(os.path.join(d, "config.json"), "w"))
    res = []
    with special_tokens(specials, eos_ids):
        tok = FakeTok()

        def both(e, req, sid, scr):  # (how, e's held and output equal to a new engine's)
            e.model.script = scr
            out, st, held, back = held_turn(e, req, sid, False)
            f = held_engine(d, ctx=16384, prefix_min=10 ** 6)
            f.model.script = scr
            fo, _, fheld, _ = held_turn(f, req, "new", False)
            return st["how"], held == fheld and out == fo, back
        e, msgs, rows = held_engine(d, ctx=16384), [SYS], []
        for j in range(3):
            msgs = msgs + [{"role": "user", "content": f"question {j}"}]
            how, same, back = both(e, {"messages": msgs, "max_tokens": 30, "thinking_mode": "thinking"}, f"h{j}",
                                   tok.encode(f"plan {j}" + e.E.thinking_end + f"Done {j}.") + [end])
            rows.append((how, same))
            msgs = msgs + [{"role": "assistant", "content": back["content"]}]
        res.append(("history_checkpoint", all(s for _, s in rows) and [h for h, _ in rows[1:]] == ["resumed at checkpoint"] * 2,
                    f"answers sent back without their reasoning: {rows}"))
        e, long_sys = held_engine(d, ctx=16384), {"role": "system", "content": "You are the assistant of the serve tests. " * 3}
        rows = [both(e, {"messages": [long_sys, {"role": "user", "content": q}], "max_tokens": 8}, q, None)[:2] for q in ("one", "two")]
        res.append(("prefix_snapshot", rows[0] == ("fresh, prefix new", True) and rows[1] == ("fresh, prefix hit", True), f"{rows}"))
        e = mark_engine(d)
        msgs = converse(e, 5)
        alt = msgs[:5] + [{"role": "user", "content": "a different third question"}] + msgs[6:] + [{"role": "user", "content": "and now?"}]
        o, st = e.chat({"messages": alt, "max_tokens": 20}, "cv-alt", None, given=False)
        res.append(("message_checkpoint", st["how"] == "resumed at message checkpoint" and o == fresh_ids(d, {"messages": alt, "max_tokens": 20}),
                    f"the third user message changed: {st['how']!r}, {sum(len(s.marks) for s in e.sessions.values())} message checkpoints"))
    return res


# ---- the other models' chat formats (stand-in checkpoints; DeepSeek: the stand-in encoding of check_thinks, not the real one):
# a named conversation of five turns (a whole answer that ends with the model's own end token, one cut by a stop string, one by
# max_tokens, one in its reasoning, then a whole one) holds at each answer's start the tokens of a new request of the same messages
HY_SPECIALS = ["<｜hy_start:opensource｜>", "<｜hy_end:opensource｜>", "<｜hy_middle:opensource｜>", "<think:opensource>", "</think:opensource>",
               "<tool_calls:opensource>", "</tool_calls:opensource>", "<tool_call:opensource>", "</tool_call:opensource>",
               "<arg_key:opensource>", "</arg_key:opensource>", "<arg_value:opensource>", "</arg_value:opensource>",
               "<tool_response:opensource>", "</tool_response:opensource>", "<｜reasoning_mode:opensource｜>"]


def check_resume_models(ckpt):
    import serve
    root = tempfile.mkdtemp(prefix="stbl-test-resume-models-")
    hy = HY_SPECIALS
    glm = ["<|system|>", "<|endoftext|>", "<|user|>", "<|assistant|>", "<|observation|>", "[gMASK]", "<sop>", "<think>", "</think>",
           "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<tool_response>", "</tool_response>"]
    ds = ["<system>", "<eos>", "<user>", "<assistant>", "<think>", "</think>", "|DSML|"]
    models = [("qwen4_exp", ckpt, list(SPECIAL), (1, 2), EOS), ("hy_v4_flash", None, hy, (1,), 1),
              ("glm5_next", None, glm, (1, 2, 4), 2), ("deepseek_v41", None, ds, (1,), 1)]
    rows, bad, missed = [], [], []
    for t, d, specials, eos_ids, end in models:
        if d is None:
            d = os.path.join(root, t)
            os.makedirs(os.path.join(d, "encoding"))
            json.dump({"model_type": t}, open(os.path.join(d, "config.json"), "w"))
            open(os.path.join(d, "encoding", "encoding.py"), "w").write(DS_ENCODING)
        with special_tokens(specials, eos_ids):
            for old in (False, True):  # old: the counter-example (text_after_history)
                real = serve.Engine.chat
                if old:
                    serve.Engine.chat = text_after_history(real)
                try:
                    e = held_engine(d, ctx=16384)
                    tok = FakeTok()
                    reasoning = "plan the count" + e.E.thinking_end + "Done."
                    turns = [("hello there", {}, tok.encode("Fine, thanks.") + [end]),
                             ("count", {"stop": ["two"]}, tok.encode("one two three") + [end]), ("count to ten", {"max_tokens": 4}, None),
                             ("how many rows?", {"thinking_mode": "thinking", "max_tokens": 5}, tok.encode(reasoning)),
                             ("and the keeper?", {"thinking_mode": "thinking"}, None)]
                    msgs, res = [], []
                    for j, (text, extra, scr) in enumerate(turns):
                        msgs = msgs + [{"role": "user", "content": text}]
                        req = {"messages": msgs, "max_tokens": 30, **extra}
                        e.model.script = scr
                        out, st, held, back = held_turn(e, req, "conv")
                        e.model.script = None
                        if j:
                            f = held_engine(d, ctx=16384)
                            f.model.script = scr
                            fo, _, fheld, _ = held_turn(f, req, "new")
                            res.append((j, st["how"], held == fheld and out == fo))
                        msgs = msgs + [back]
                finally:
                    serve.Engine.chat = real
                if not old:
                    rows.append(f"{t}: " + ", ".join(f"{j} {how} {'=' if ok else '!='}" for j, how, ok in res))
                    bad += [t for _, _, ok in res if not ok][:1]
                elif all(ok for _, _, ok in res) and t != "deepseek_v41":  # the stand-in encoding renders no history the old path cut
                    missed.append(t)
    say("resume_models.named_five_turns", not bad, "; ".join(rows))
    caught("resume_models.text_after_history", not missed, f"models whose turns all still match: {missed}")


# ---- DeepSeek-V4.1-Flash-1214's encoder makes its own ids and writes a user message or tool result after another into the same
# block, after a blank line, whose newlines the last token before them takes in: the history checkpoint ends before that token
DS_MERGE = """import re
eos_token, thinking_start_token, thinking_end_token = "<eos>", "<think>", "</think>"
USER_SP_TOKEN, ASSISTANT_SP_TOKEN, IMAGE = "<user>", "<assistant>", "<image>"
dsml_token, tool_calls_block_name = "|DSML|", "function_calls"
REASONING_EFFORT_MAPPINGS = {"low": 50, "high": 75, "max": 100}
SPECIAL = ["<system>", eos_token, USER_SP_TOKEN, ASSISTANT_SP_TOKEN, thinking_start_token, thinking_end_token, dsml_token, IMAGE]


class Prompt(str):  # the text, special_spans: the template's own markers in it
    special_spans = ()


def encode_messages(msgs, thinking_mode="chat", reasoning_effort=None):
    parts, block = [], False  # (text, a marker)
    for m in msgs:
        r, c = m["role"], m.get("content") or ""
        if r in ("user", "tool"):
            parts.append(("\\n\\n", False) if block else (USER_SP_TOKEN, True))
            for x in [{"text": c}] if isinstance(c, str) else c:
                parts.append((x["text"], False) if "text" in x else (IMAGE, True))
            if r == "tool":
                parts[-1:] = [("<tool_result>" + parts[-1][0] + "</tool_result>", False)]
        elif r == "assistant":
            parts += [(ASSISTANT_SP_TOKEN, True), (thinking_end_token, True), (c, False), (eos_token, True)]
        else:
            parts += [("<system>", True), (c, False)]
        block = r in ("user", "tool")
    if block:
        parts += [(ASSISTANT_SP_TOKEN, True), (thinking_start_token if thinking_mode == "thinking" else thinking_end_token, True)]
    p, n, spans = Prompt("".join(t for t, _ in parts)), 0, []
    for t, marker in parts:
        spans += [(n, n + len(t))] if marker else []
        n += len(t)
    p.special_spans = tuple(spans)
    return p


def tokenize_prompt(p, tokenizer):  # one id per character; punctuation and the blank line after it are one
    ids, at = [], 0
    for a, b in p.special_spans + ((len(p), len(p)),):
        ids += [1000 + ord(x[0]) + (0x4000 if len(x) > 1 else 0) for x in re.findall(r"[^\\w\\s]\\n\\n|.", p[at:a], re.S)]
        ids += [SPECIAL.index(p[a:b])] if b > a else []
        at = b
    return ids


def parse_message_from_completion_text(text, thinking_mode):
    r, sep, c = text.partition(thinking_end_token)
    return {"role": "assistant", "content": (c if sep else text).removesuffix(eos_token), "reasoning_content": r if sep else "", "tool_calls": []}
"""


def merge_rows(new, earlier, user, tool, answer):
    """[(name, ok, detail)], a counter-example's name after "!": new() is an engine of a DeepSeek encoding that makes its own ids,
    earlier() one whose checkpoint is the prompt without its two last markers; user(text), tool(text): messages; answer(k): a
    scripted answer's tokens that calls a tool."""
    SYS_, T_ = {"role": "system", "content": "You are an agent."}, {"thinking_mode": "chat", "max_tokens": 400}
    long = "a line of the output\n" * 40

    def ask(e, msgs, scr=None):  # (how, the tokens fed, as a new engine: the tokens held and the answer), the message sent back
        e.model.script = scr
        out, st, held, back = held_turn(e, {"messages": msgs, **T_}, "conv")
        f = new()
        f.model.script = scr
        fo, _, fheld, _ = held_turn(f, {"messages": msgs, **T_}, "new")
        return (st["how"], st["prefill_tokens"], held == fheld and out == fo), back

    def loop(e, turns=3):  # an agent's turns, each answer sent back as it came
        msgs, rows = [SYS_, user("list the files.")], []
        for k in range(turns):
            r, back = ask(e, msgs, answer(k))
            rows.append(r + (len(e.store.get("conv").ckpt_ids),))
            msgs = msgs + [back, tool(long + str(k))]
        return msgs, rows

    def then(e, first, *more):  # first asked, then each of more added to the messages without an answer between
        rows = [ask(e, first)[0]]
        for m in more:
            first = first + [m]
            rows.append(ask(e, first)[0])
        return rows
    near = lambda r: r[0] == "resumed at checkpoint" and r[1] < 40 and r[2]  # noqa: E731
    res = []
    for name, mk in (("one_more_message", new), ("!earlier_reads_it_all_again", earlier)):
        e = mk()
        msgs, _ = loop(e)
        a, b = then(e, msgs, user("go on, please"))
        res.append((name, near(b) if mk is new else b[0] == "fresh" and b[1] > 500 and b[2],
                    f"after a tool result: {b[0]}, {b[1]} tokens read, as a new engine {b[2]}"))
    ends = {"empty": "", "newline": "three files\n", "chinese": "\u5171\u4e09\u4e2a\u6587\u4ef6", "period": "done.", "blank lines": "x\n\n"}
    rows = {k: then(new(), [SYS_, user(long), tool(t)], user("go on"), tool("late")) for k, t in ends.items()}
    res.append(("result_ends", all(near(r) for x in rows.values() for r in x[1:]), f"{ {k: [r[:2] for r in x[1:]] for k, x in rows.items()} }"))
    rows = {k: then(new(), [SYS_, user(long + t)], user("more")) for k, t in {"letter": "end", "period": "end.", "chinese": "\u5b8c"}.items()}
    res.append(("two_user_messages", all(near(x[1]) for x in rows.values()), f"{ {k: x[1][:2] for k, x in rows.items()} }"))
    # nothing new before the generation prompt but the token left out: the checkpoint in place stays, and serves the next one
    rows = then(new(), [SYS_, user(long), tool("ok")], user(""), user("go on"))
    res.append(("checkpoint_at_feed_start", all(near(r) for r in rows[1:]), f"an empty message, then another: {[r[:2] for r in rows[1:]]}"))
    e = new()
    rows = then(e, [SYS_, user("a")], user("b"))
    res.append(("one_token_message", all(r[2] for r in rows) and near(rows[1]), f"{[r[:2] for r in rows]}"))
    chat = e.E.chat  # how many of the prompt's tokens come after the checkpoint
    img = {"role": "user", "content": [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": "a.png"}}]}
    left = {k: len(chat.encode_ids(m, "chat")) - len(chat.history_ids(m, "chat")) for k, m in
            {"text": [SYS_, user("hi")], "tool": [SYS_, user("hi"), tool("ok")], "image": [SYS_, img], "empty": [SYS_, user("")]}.items()}
    res.append(("place", left == {"text": 3, "tool": 3, "image": 2, "empty": 2}, f"tokens after the checkpoint: {left}"))
    a, b = loop(new())[1], loop(earlier())[1]
    res.append(("tool_loop_unchanged", [r[:3] for r in a] == [r[:3] for r in b] and all(r[0] == "resumed" and r[2] for r in a[1:])
                and all(x[3] == y[3] - 1 for x, y in zip(a, b)), f"(how, read) {[r[:2] for r in a]}, as before; its checkpoint one token earlier"))
    # --message-checkpoints: the boundaries come from the same ids, each of them once, before the checkpoint and the start of the prompt
    e = new(marks=True)
    msgs, _ = loop(e)
    msgs = msgs + [tool(long + "late")]  # two results in a row
    rows = then(e, msgs, user("go on, please"))
    s, full = e.store.get("conv"), chat.encode_ids(msgs + [user("go on, please")], "chat")
    at = [len(mk[0]) for mk in s.marks]
    ends = [len(chat.history_ids(msgs[:j], "chat")) for j in range(2, len(msgs))]
    places = len(set(at)) == len(at) and set(at) <= set(ends) and max(at) < len(s.ckpt_ids) and all(list(mk[0]) == full[:len(mk[0])] for mk in s.marks)
    res.append(("message_checkpoints", near(rows[1]) and len(at) > 1 and places, f"{rows[1][:2]}; saved at {at}, the checkpoint at {len(s.ckpt_ids)}"))
    r = ask(e, msgs[:-1] + [tool("another result"), user("go on")])[0]  # the last result anew: from the boundary before it
    res.append(("message_checkpoint_between_results", r[0] == "resumed at message checkpoint" and r[1] < 60 and r[2], f"{r[:2]}, as a new engine {r[2]}"))
    return res


def earlier_history(e):
    """Engine e with DeepSeek's history ids as they were: the prompt's without its two last markers (a counter-example)."""
    chat, real = e.E.chat, e.E.chat.history_ids
    chat.history_ids = lambda M, think="chat": (real(M, think) if M[-1].get("role") == "assistant" else chat.encode_ids(M, think)[:-2])
    return e


def check_ckpt_merge(ckpt):
    d = os.path.join(tempfile.mkdtemp(prefix="stbl-test-ckpt-merge-"), "deepseek_v41")
    os.makedirs(os.path.join(d, "encoding"))
    json.dump({"model_type": "deepseek_v41"}, open(os.path.join(d, "config.json"), "w"))
    open(os.path.join(d, "encoding", "encoding.py"), "w").write(DS_MERGE)
    open(os.path.join(d, "tokenizer.json"), "w").write("{}")  # (the stand-in encoder reads none)
    keep = sys.modules.pop("encoding", None)

    def new(**kw):
        e = held_engine(d, ctx=16384, prefix_min=10 ** 6, **kw)
        e.E.chat._fast = True
        return e
    try:
        with special_tokens(["<system>", "<eos>", "<user>", "<assistant>", "<think>", "</think>", "|DSML|", "<image>"], (1,)):
            for name, ok, detail in merge_rows(new, lambda: earlier_history(new()), lambda t: {"role": "user", "content": t},
                                               lambda t: {"role": "tool", "content": t}, lambda k: FakeTok().encode(f"look {k}") + [1]):
                (caught if name[0] == "!" else say)("ckpt_merge." + name.lstrip("!"), ok, detail)
    finally:
        sys.modules.pop("encoding", None)
        if keep is not None:
            sys.modules["encoding"] = keep
    e = held_engine(ckpt, ctx=16384)  # another model: the checkpoint is the whole history
    m = [{"role": "user", "content": "one. "}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "two."}]
    held_turn(e, {"messages": m, "max_tokens": 4}, "conv")
    want = FakeTok().encode(e.E.history(m, "chat"))
    say("ckpt_merge.qwen_place_unchanged", list(e.store.get("conv").ckpt_ids) == want, f"the checkpoint is the history's {len(want)} tokens")


# ---- a saved conversation (/slots, the terminal's /save) restored whole, or not at all when its state file is cut or the
# record is of another version or build: then the next request under that id starts over, as a new request of the same messages
def check_session_files(ckpt):
    import serve
    e = held_engine(ckpt)
    h = Http(e)
    d = tempfile.mkdtemp(prefix="stbl-test-session-files-")
    keep_dir = serve.Handler.slot_dir
    serve.Handler.slot_dir = d
    m1 = [{"role": "user", "content": "first question"}]
    rows, bad = [], []

    def spoil(name, how):
        p = os.path.join(d, name)
        st, js = open(p + ".state", "rb").read(), json.load(open(p + ".json"))
        if how == "cut":
            open(p + ".state", "wb").write(st[:js["session"]["state_bytes"] - 8])
        elif how == "format":
            js["format"] = "stblarge-chat 0"
        elif how == "build":
            js["lib_md5"] = "0" * 32
        if how in ("format", "build"):
            json.dump(js, open(p + ".json", "w"))

    def case(how):
        c, r1 = h.post("/v1/chat/completions", {"messages": m1, "max_tokens": 20, "conversation_id": "src"})
        m2 = m1 + [r1["choices"][0]["message"], {"role": "user", "content": "second question"}]
        h.post("/slots/src?action=save", {"filename": how})
        spoil(how, how)
        cr, rr = h.post(f"/slots/dst-{how}?action=restore", {"filename": how})
        n0 = len(e.held)
        c2, r2 = h.post("/v1/chat/completions", {"messages": m2, "max_tokens": 20, "conversation_id": f"dst-{how}", "stbl_ids": True})
        held = e.held[-1] if len(e.held) > n0 else None
        h.post("/slots/src?action=erase", {})
        f = held_engine(ckpt)
        fo, _, fheld, _ = held_turn(f, {"messages": m2, "max_tokens": 20}, "new")
        return cr, (rr.get("error") or {}).get("message", ""), r2["stbl"]["how"], held == fheld and r2["stbl"]["ids"] == fo
    try:
        for how, want in (("whole", 200), ("cut", 400), ("format", 400), ("build", 400)):
            cr, why, how2, same = case(how)
            ok = cr == want and same and (how2 == "resumed") == (how == "whole")
            rows.append(f"{how}: restore {cr}, then {how2!r}, equal {same}")
            if not ok:
                bad.append(f"{how}: {why[:80]}")
        say("session_files.restored_or_start_over", not bad, "; ".join(rows) + ("; bad: " + "; ".join(bad) if bad else ""))
        real = serve.Engine.chat
        serve.Engine.chat = text_after_history(real)  # counter-example: the restored conversation goes on as before
        try:
            cr, _, how2, same = case("whole")
        finally:
            serve.Engine.chat = real
        caught("session_files.text_after_history", cr == 200 and not same, f"restore {cr}, then {how2!r}, equal to a new request {same}")
    finally:
        serve.Handler.slot_dir = keep_dir
        h.close()


def check_slot_disk(ckpt):
    """POST /slots/{id}?action=save of a conversation whose state is on disk (--session-disk-gib): its file is copied and stays; the
    save restores to the ids of a server with room for it, and the conversation goes on. A file gone or cut short, or a save that
    cannot be written: an error, the earlier save of that name and the conversation as they were."""
    from unittest import mock

    import serve
    import session_files
    m1, m3 = [SYS, {"role": "user", "content": "first question about the weather"}], [SYS, {"role": "user", "content": "something else entirely"}]
    keep_dir, ask = serve.Handler.slot_dir, {"max_tokens": 24, "stbl_ids": True}

    def spilled(budget_gib=1500 / 2**30):
        """(server, c1's next request, c1's session on a server whose memory holds one conversation, the saves' directory)"""
        e = make_engine(ckpt, budget_gib=budget_gib, prefix_min=10**6)
        d = tempfile.mkdtemp(prefix="stbl-test-slot-disk-")
        e.store.spill, serve.Handler.slot_dir = session_files.Spill(os.path.join(d, "sessions"), 1 << 20), os.path.join(d, "saves")
        h = Http(e)
        r = h.post("/v1/chat/completions", {"messages": m1, "conversation_id": "c1", **ask})[1]
        m2 = m1 + [r["choices"][0]["message"], {"role": "user", "content": "and the second question"}]
        h.post("/v1/chat/completions", {"messages": m3, "conversation_id": "c2", **ask})
        return h, m2, e.store.get("c1"), serve.Handler.slot_dir

    def go_on(h, m2, sid="c1"):
        r = h.post("/v1/chat/completions", {"messages": m2, "conversation_id": sid, **ask})[1]
        return r["stbl"]["cached_tokens"], r["stbl"]["ids"]
    save = lambda h: h.post("/slots/c1?action=save", {"filename": "a"})  # noqa: E731
    files = lambda d: {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d))} if os.path.isdir(d) else {}  # noqa: E731
    try:
        h, m2, _, _ = spilled(0.5)
        want = go_on(h, m2)
        h.close()
        h, m2, s, d = spilled()
        on, state = s.disk, s.state
        src = b"".join(open(x[0], "rb").read() for x in (on, s.ckpt_disk) if x)  # (its checkpoint after it)
        c, r = save(h)
        got = files(d)
        say("slot_disk.saved", bool(on) and state is None and c == 200 and r["n_written"] == len(src) > on[1] and got.get("a.state") == src
            and sorted(got) == ["a.json", "a.state"] and s.disk == on and os.path.isfile(on[0]), f"on disk {bool(on)}: {c}, {sorted(got)}, its own file kept {s.disk == on}")
        back = h.post("/slots/c9?action=restore", {"filename": "a"})[0], go_on(h, m2, "c9")
        say("slot_disk.restored", back == (200, want) and want[0] > 0, f"restore {back[0]}, then {back[1][0]} tokens cached, ids as with room for it {back[1][1] == want[1]}")
        h.close()
        h, m2, s, d = spilled()
        c = save(h)[0]
        n, ids = go_on(h, m2)
        say("slot_disk.goes_on", c == 200 and (n, ids) == want, f"save {c}, then {n} tokens cached, ids equal {ids == want[1]}")
        h.close()

        def cut(p):
            with open(p, "r+b") as f:
                f.truncate(20)
        real = open

        def full(p, mode="r", *a, what=".state.part", **k):  # half of the file written, then the disk is full
            f = real(p, mode, *a, **k)
            if "w" in mode and p.endswith(what):
                write = f.write
                f = mock.MagicMock(wraps=f)
                f.__enter__.return_value = f
                f.write.side_effect = lambda b: (write(b[:len(b) // 2]), exec("raise OSError(28, 'No space left on device')"))
            return f
        for name, spoil, patch, word in (("gone", os.remove, None, "send another request"), ("short", cut, None, "send another request"), ("full", None, full, "No space left")):
            h, m2, s, d = spilled()
            os.makedirs(d)
            for f in ("a.json", "a.state"):  # an earlier save
                open(os.path.join(d, f), "w").write("earlier")
            old = files(d)
            if spoil and s.disk:
                spoil(s.disk[0])
            with mock.patch.object(session_files, "open", patch or real, create=True):
                c, r = save(h)
            same = files(d) == old
            n, ids = go_on(h, m2)
            again = save(h)[0]
            say(f"slot_disk.{name}", c == 500 and word in r["error"]["message"] and same and ids == want[1] and n == (want[0] if name == "full" else 0) and again == 200,
                f"{c} {(r.get('error') or {}).get('message', '')[:150]!r}, the earlier save kept, nothing left beside it {same}; then {n} tokens cached, ids equal {ids == want[1]}, save {again}")
            h.close()
        h, m2, s, d = spilled()  # an earlier save, the conversation going on, then a save whose state is written and its record is not
        c0, old = save(h)[0], files(d)
        go_on(h, m2)
        with mock.patch.object(session_files, "open", lambda *a, **k: full(*a, what=".json.part", **k), create=True):
            c, r = save(h)
        now = files(d)
        back = h.post("/slots/c9?action=restore", {"filename": "a"})[0]
        say("slot_disk.record_fails", c0 == 200 and c == 500 and back == 200 and go_on(h, m2, "c9") == want,
            f"saves {c0}, {c} {(r.get('error') or {}).get('message', '')[:60]!r}; the earlier one: restore {back}, goes on as it did")
        say("slot_disk.record_fails_files", now == old and sorted(now) == ["a.json", "a.state"], f"both files as they were {now == old}, {sorted(now)}")
        h.close()
        h, m2, s, d = spilled()  # a record that is no text: half of a surrogate pair in a message's field the model does not see
        c0, old = save(h)[0], files(d)
        ch = h.post("/v1/chat/completions", {"messages": [*m2[:-1], {**m2[-1], "x_note": "\ud800"}], "conversation_id": "c1", **ask})[0]
        c, r = save(h)
        now, back = files(d), h.post("/slots/c9?action=restore", {"filename": "a"})[0]
        say("slot_disk.record_no_text", (c0, ch, c, back) == (200, 200, 500, 200) and now == old and go_on(h, m2, "c9") == want,
            f"answered {ch}, save {c} {(r.get('error') or {}).get('message', '')[:60]!r}; {sorted(now)}, as they were {now == old}, restore {back}")
        h.close()
        h, m2, s, d = spilled()
        s.disk, on = None, s.disk  # counter-example: only the engine's state and those in memory looked at
        c, r = save(h)
        s.disk = on
        caught("slot_disk.memory_only", c == 404, f"{c} {(r.get('error') or {}).get('message', '')[:60]!r}")
        h.close()
    finally:
        serve.Handler.slot_dir = keep_dir
    p, most = os.path.join(tempfile.mkdtemp(prefix="stbl-test-blocks-"), "f"), []
    blocks = [b"x" * 100, b"y" * 50, b""]
    dg = run(lambda: session_files.durable_write(p, mock.Mock(read=lambda n: (most.append(n), blocks.pop(0))[1])))
    say("slot_disk.in_blocks", bool(most) and open(p, "rb").read() == b"x" * 100 + b"y" * 50 and dg == session_files.sha256_of(b"x" * 100 + b"y" * 50) and max(most) <= 1 << 24, f"read at most {max(most, default=0)} bytes at a time")


def check_slot_ckpt(ckpt):
    """A /slots save holds the conversation's checkpoint (the end of its last prompt's history) beside its whole state: restored into
    a new engine, the next question goes on from as many tokens as in the engine that saved it, with the ids of a conversation never
    saved, also when it does not start with all the tokens held (the client sends the answer back without its reasoning). Without a
    checkpoint the files are as before; a save of before is read as before; what is damaged or does not fit is left out."""
    from unittest import mock

    import serve
    import session_files
    keep_dir, keep_log, logs = serve.Handler.slot_dir, serve.log, []
    d = serve.Handler.slot_dir = tempfile.mkdtemp(prefix="stbl-test-slot-ckpt-")
    p = lambda f: os.path.join(d, f)  # noqa: E731
    read = lambda f: open(p(f), "rb").read()  # noqa: E731
    record = lambda name: json.loads(read(name + ".json"))  # noqa: E731
    opts = {"max_tokens": 24, "chat_template_kwargs": {"enable_thinking": True}, "stbl_ids": True}
    q1 = [SYS, {"role": "user", "content": "why is the sky blue?"}]
    q2 = q1 + [{"role": "assistant", "content": "It scatters."}, {"role": "user", "content": "and at sunset?"}]  # without its reasoning
    long_way = lambda text: "plan a while\n</think>\n\n" + text  # noqa: E731
    servers = []

    def server(**kw):
        e = make_engine(ckpt, prefix_min=10 ** 6, **kw)
        e.fake.leaf_every = 2
        h = Http(e)
        servers.append(h)
        h.eng, post = e, h.post
        h.post = lambda *a, **k: (setattr(serve.Handler, "eng", e), post(*a, **k))[1]  # (one Handler for all of them)
        return h

    def ask(h, msgs, sid="c1", said=None, plain=False, **kw):
        """(tokens gone on from, the ids, how) of one request; plain: without thinking (the next question starts with all the tokens)"""
        script(h.eng, said)
        kw = {**kw, "chat_template_kwargs": {}} if plain else kw
        r = h.post("/v1/chat/completions", {"messages": msgs, "conversation_id": sid, **opts, **kw})[1]
        return r["stbl"]["cached_tokens"], r["stbl"]["ids"], r["stbl"]["how"]

    def begun(plain=False, **kw):
        h = server(**kw)
        ask(h, q1, said="It scatters." if plain else long_way("It scatters."), plain=plain)
        return h
    save = lambda h, name, sid="c1": h.post(f"/slots/{sid}?action=save", {"filename": name})  # noqa: E731
    restore = lambda h, name, sid="c1": h.post(f"/slots/{sid}?action=restore", {"filename": name})  # noqa: E731

    def back(name, plain=False, msgs=q2, **kw):
        """(code, the reply, ask's of the next question, the log's lines) of save `name` restored into a new engine"""
        h = server()
        with mock.patch.object(h.eng, "mem_left", lambda: kw.get("left")):
            logs.clear()
            c, r = restore(h, name)
        return c, r, ask(h, msgs, plain=plain) if c == 200 else None, [x for x in logs if "slot restore" in x]
    try:
        serve.log = logs.append
        want = ask(server(), q2)[1]  # never saved, the whole prompt fed
        h = begun()
        s = h.eng.store.get("c1")
        n_ck, held = len(s.ckpt_ids), len(s.hist)
        c, r = save(h, "a")
        js, st = record("a")["session"], read("a.state")
        live = ask(h, q2)
        say("slot_ckpt.two_states", c == 200 and sorted(os.listdir(d)) == ["a.json", "a.state"] and len(st) == js["state_bytes"] + js["ckpt"]["state_bytes"] == r["n_written"]
            and r["n_saved"] == held and js["ckpt"]["hist"] == js["hist"][:n_ck] and js["ckpt"]["state_sha256"] == session_files.sha256_of(st[js["state_bytes"]:]),
            f"{c} {r}; {js['state_bytes']} and {js.get('ckpt', {}).get('state_bytes')} bytes")
        c, r, got, said = back("a")
        say("slot_ckpt.goes_on", live[0] == n_ck and got == live and got[1] == want and got[2] == "resumed at checkpoint" and r["n_restored"] == held and r["n_read"] == len(st) and not said,
            f"{r}; in the engine that saved it {live[0]} tokens, restored {got[0]} ({got[2]}), ids as never saved {got[1] == want}")
        # restored and saved again at once, and after the next question: the same files, and the conversation goes on
        h = server()
        restore(h, "a")
        save(h, "b")
        ask(h, q2, said=long_way("It is a longer way."))
        save(h, "c")
        q3 = q2 + [{"role": "assistant", "content": "It is a longer way."}, {"role": "user", "content": "thanks"}]
        same, live3 = read("a.state") == read("b.state") and js == record("b")["session"], ask(h, q3)
        c, r, got, _ = back("c", msgs=q3)
        say("slot_ckpt.saved_again", same and got == live3 and got[1] == ask(server(), q3)[1] and got[0] > n_ck, f"the same files {same}; then {got[0]} tokens, {got[2]}")
        # none without a checkpoint: the files as before
        rows = {}
        for name, first in (("off", {"no": True}), ("completion", {})):
            h = server()
            if first:
                h.eng.prompt_ckpt = False
                ask(h, q1, said=long_way("It scatters."))
            else:
                h.post("/v1/completions", {"prompt": "abc", "max_tokens": 8, "conversation_id": "c1"})
            sid = next(iter(h.eng.sessions))
            c, r = save(h, name, sid)
            j = record(name)["session"]
            rows[name] = c == 200 and r["n_written"] == j["state_bytes"] == len(read(name + ".state")) and list(j) == ["msgs", "tools", "think", "pending", "hist", "state_bytes", "state_sha256"]
        say("slot_ckpt.without_one", all(rows.values()), f"{rows}")
        # a save of before (no checkpoint in it) is read as it was; the longer file is another size to a server of before
        h = begun(True)
        save(h, "w")
        whole, jw, sw = ask(h, q2, plain=True), record("w")["session"], read("w.state")
        for f, of, j, data in (("old", "a", js, st[:js["state_bytes"]]), ("oldw", "w", jw, sw[:jw["state_bytes"]]), ("longer", "a", js, st)):
            old = record(of)
            del old["session"]["ckpt"]
            json.dump(old, open(p(f + ".json"), "w"))
            open(p(f + ".state"), "wb").write(data)
        a, b = back("old"), back("oldw", True)
        say("slot_ckpt.save_of_before", a[0] == b[0] == 200 and a[1]["n_read"] == js["state_bytes"] and a[2][1:] == (want, "fresh") and b[2] == whole and whole[2] == "resumed" and back("longer")[0] == 400,
            f"with thinking {a[2][2]!r}, without {b[2][2]!r} at {b[2][0]} tokens")
        # what is damaged: the checkpoint is left out, the whole state read; a damaged whole state is a 400
        flip = lambda b, i: b[:i] + bytes([b[i] ^ 1]) + b[i + 1:]  # noqa: E731
        n, m, rows = js["state_bytes"], jw["state_bytes"], {}
        for name, data, code in (("ckpt_flipped", flip(sw, len(sw) - 1), 200), ("ckpt_cut", sw[:-4], 200), ("ckpt_gone", sw[:m], 200), ("longer", sw + b"0", 200),
                                 ("whole_flipped", flip(sw, m - 1), 400), ("whole_cut", sw[:m - 4], 400)):
            open(p("x.state"), "wb").write(data)
            open(p("x.json"), "wb").write(read("w.json"))
            for left in (None, 1):  # (with no memory for both: the same)
                c, r, got, said = back("x", True, left=left)
                rows[name, left] = c == code and (code == 400 or got == whole and r["n_restored"] == len(jw["hist"]) and r["n_read"] == m and len(said) == 1 and "its checkpoint" in said[0])
        say("slot_ckpt.damaged", all(rows.values()), f"{[k for k, ok in rows.items() if not ok] or len(rows)}")
        # memory for one of the two: the checkpoint alone
        both = len(st)
        c, r, got, said = back("a", left=both - 1)
        c2, r2, got2, _ = back("w", True, left=len(sw) - 1)
        enough = back("a", left=both)
        say("slot_ckpt.memory_for_one", c == c2 == 200 and r["n_restored"] == n_ck and r["n_read"] == both - n and got == live and got2[0] == len(jw["ckpt"]["hist"]) and got2[1] == whole[1]
            and len(said) == 1 and "--reserve" in said[0] and enough[1]["n_read"] == both and not enough[3], f"{r}; then {got[2]!r}, {got2[2]!r}; {said}")
        # both on disk (--session-disk-gib); the checkpoint's file gone; the disk full in the second state, or when the record is written
        rows = {}

        def spilled():
            h = begun(budget_gib=900 / 2**30)
            h.eng.store.spill = session_files.Spill(tempfile.mkdtemp(prefix="stbl-test-slot-spill-"), 1 << 20)
            ask(h, [SYS, {"role": "user", "content": "something else " * 20}], "c2")
            s = h.eng.store.get("c1")
            return h, s, s is not None and s.state is None and s.ckpt is None and s.disk and s.ckpt_disk
        h, s, on = spilled()
        c, r = save(h, "d")
        rows["both"] = bool(on) and c == 200 and read("d.state") == st and record("d")["session"] == js and s.disk and os.path.isfile(s.ckpt_disk[0])
        rows["both_go_on"] = back("d")[2] == live and ask(h, q2)[:2] == live[:2]
        h, s, on = spilled()
        os.remove(s.ckpt_disk[0])
        c, r = save(h, "e")
        rows["file_gone"] = bool(on) and c == 200 and read("e.state") == st[:n] and "ckpt" not in record("e")["session"]
        earlier, real_open, seen = {f: read(f) for f in sorted(os.listdir(d))}, open, []

        def full_disk(f, mode="r", *a, **k):
            g = real_open(f, mode, *a, **k)
            if "w" in mode and str(f).endswith(".state.part"):
                write, g = g.write, mock.MagicMock(wraps=g)
                g.__enter__.return_value = g
                g.write.side_effect = lambda b: (seen.append(len(b)), write(b), exec("raise OSError(28, 'No space left on device')") if len(seen) == 2 else None)
            return g
        h = begun()
        with mock.patch.object(session_files, "open", full_disk, create=True):
            c, r = save(h, "a")
        rows["disk_full"] = c == 500 and seen == [n, both - n] and {f: read(f) for f in sorted(os.listdir(d))} == earlier and ask(h, q2) == live
        say("slot_ckpt.on_disk", all(rows.values()), f"{[k for k, ok in rows.items() if not ok] or list(rows)}")
        # Qwen's closing request (the answer sent back without its reasoning, continued, one token) before the save, and the earliest
        # turns dropped (context_shift)
        h = begun()
        ask(h, q2[:-1], said="", continue_final_message=True, max_tokens=1)
        save(h, "f")
        live_, got = ask(h, q2), back("f")[2]
        h = server(ctx=700)
        talk = [SYS] + [{"role": r, "content": f"{r} {i} " + "w" * 40} for i in range(8) for r in ("user", "assistant")] + [{"role": "user", "content": "the last question"}]
        ask(h, talk, context_shift=True, max_tokens=50)
        sh = h.eng.store.get("c1")
        save(h, "g")
        h2 = server(ctx=700)
        restore(h2, "g")
        s2 = h2.eng.store.get("c1")
        nxt = sh.msgs + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}]
        shifted = len(sh.msgs) < len(talk) and s2.ckpt_ids == sh.ckpt_ids and ask(h, nxt) == ask(h2, nxt)
        say("slot_ckpt.closed_or_shifted", got == live_ and live_[0] > n_ck and got[1] == want and shifted, f"closed {got[2]!r} at {got[0]} tokens; shifted {shifted}")
        # counter-examples
        real_save, real_load = session_files.save, session_files.load

        def no_ckpt(eng, sess, base, rec):
            with mock.patch.object(sess, "ckpt", None):
                return real_save(eng, sess, base, rec)

        def one_off(eng, sess, base, rec):
            with mock.patch.object(sess, "ckpt_ids", sess.ckpt_ids[:-1]):
                return real_save(eng, sess, base, rec)

        def turned(eng, sess, base, rec):
            whole = eng.save_state()
            with mock.patch.object(eng, "save_state", lambda: sess.ckpt), mock.patch.object(sess, "ckpt", whole):
                return real_save(eng, sess, base, rec)

        def whole_only(eng, base, S, sid):
            data, sess, why = real_load(eng, base, S, sid)
            if sess is not None:
                sess.ckpt = None
            return data, sess, why
        for name, attr, put in (("ckpt_not_written", "save", no_ckpt), ("ckpt_tokens_one_off", "save", one_off), ("states_turned", "save", turned), ("only_the_whole_read", "load", whole_only)):
            with mock.patch.object(session_files, attr, put):
                c0 = save(begun(), "m")[0]
                c, _, got, _ = back("m")
            caught("slot_ckpt." + name, c0 == c == 200 and got != live, f"{got[2]!r} at {got[0]} tokens, ids {got[1] == want}")
    finally:
        serve.Handler.slot_dir, serve.log = keep_dir, keep_log
        for h in servers:
            h.close()


# ---- system messages after the conversation has started (--mid-system): inline (where they stand; a user message
# <system-reminder>...</system-reminder> when the template refuses a system turn there), merge, reject; the same on /v1/messages
# (Claude Code's shape), /v1/chat/completions and /v1/responses and their token counts; a resent history's cache; the other
# models' templates; the answer's white space the same streamed or not
def ms_u(t):
    return {"role": "user", "content": t}


def ms_s(t):
    return {"role": "system", "content": t}


def ms_r(t):
    return ms_u("<system-reminder>\n" + t + "\n</system-reminder>")


MS_CALLS = {"role": "assistant", "content": "", "tool_calls": [
    {"id": f"c{i}", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": c})}} for i, c in ((1, "a"), (2, "b"))]}
MS_T1, MS_T2 = ({"role": "tool", "tool_call_id": f"c{i}", "content": f"sunny {i}"} for i in (1, 2))
MS_CASES = {  # name: (messages, the legal messages they are placed as on a template that refuses a later system turn)
    "between_users": ([SYS, ms_u("a"), ms_s("note"), ms_u("b")], [SYS, ms_u("a"), ms_r("note"), ms_u("b")]),
    "after_assistant": ([ms_u("a"), {"role": "assistant", "content": "x"}, ms_s("note"), ms_u("b")],
                        [ms_u("a"), {"role": "assistant", "content": "x"}, ms_r("note"), ms_u("b")]),
    "after_calls": ([ms_u("a"), MS_CALLS, ms_s("note"), MS_T1, MS_T2], [ms_u("a"), MS_CALLS, MS_T1, MS_T2, ms_r("note")]),
    "among_results": ([ms_u("a"), MS_CALLS, MS_T1, ms_s("note"), MS_T2], [ms_u("a"), MS_CALLS, MS_T1, MS_T2, ms_r("note")]),
    "after_results": ([ms_u("a"), MS_CALLS, MS_T1, MS_T2, ms_s("note"), ms_u("b")], [ms_u("a"), MS_CALLS, MS_T1, MS_T2, ms_r("note"), ms_u("b")]),
    "two_in_a_row": ([ms_u("a"), ms_s("one"), ms_s("two")], [ms_u("a"), ms_r("one"), ms_r("two")]),
    "last": ([SYS, ms_u("a"), ms_s("note")], [SYS, ms_u("a"), ms_r("note")]),
    "leading_two": ([ms_s("p1"), ms_s("p2"), ms_u("a")], [ms_s("p1\n\np2"), ms_u("a")]),
    "empty": ([ms_u("a"), ms_s(""), ms_u("b")], [ms_u("a"), ms_u("b")]),
    "text_parts": ([ms_u("a"), {"role": "system", "content": [{"type": "text", "text": "no", "cache_control": {"type": "ephemeral"}},
                                                              {"type": "text", "text": "te"}]}], [ms_u("a"), ms_r("note")]),
}


DS_ROLES = DS_ENCODING.replace("    return \"\".join(f\"<{m['role']}>", "    for m in msgs:  # the official render_message's answer to another role\n"
                               "        if m['role'] not in ('system', 'user', 'assistant', 'tool'):\n"
                               "            raise NotImplementedError('Unknown role')\n    return \"\".join(f\"<{m['role']}>", 1)


def standin_ckpt(root, t, encoding):
    """A stand-in checkpoint of model_type t under root: its config.json and encoding as its encoding/encoding.py (DeepSeek-V4.1's
    chat.py imports it as "encoding": another check's stand-in imported before is dropped so that this one is read)."""
    d = os.path.join(root, t)
    os.makedirs(os.path.join(d, "encoding"), exist_ok=True)
    json.dump({"model_type": t}, open(os.path.join(d, "config.json"), "w"))
    open(os.path.join(d, "encoding", "encoding.py"), "w").write(encoding)
    sys.modules.pop("encoding", None)
    return d


def ms_merged(msgs):
    import serve
    t = "\n\n".join(x for x in (serve.system_text(m) for m in msgs if m["role"] == "system") if x)
    return [ms_s(t)] + [m for m in msgs if m["role"] != "system"]


def check_mid_system(ckpt):
    import serve
    e = make_engine(ckpt)
    # placement on this template (Qwen's refuses a later system turn), each case: the legal messages above, the same text as
    # theirs, placed again unchanged; merge: one leading system message; reject: a 400 for a later one
    rows, bad = [], []
    for name, (msgs, want) in MS_CASES.items():
        got = run(lambda: serve.place_system(msgs, "inline", e.mid_keeps))
        txt, ref = run(lambda: e.enc(got, "chat")), run(lambda: e.enc(want, "chat"))
        again = run(lambda: serve.place_system(got, "inline", e.mid_keeps))
        mg = run(lambda: e.enc(serve.place_system(msgs, "merge", e.mid_keeps), "chat"))
        rj = run(lambda: serve.place_system(msgs, "reject", e.mid_keeps))
        later = name != "leading_two"
        ok = got == want and txt == ref and not txt.startswith(("ValueError", "NotImplementedError")) and again == got \
            and mg == e.enc(ms_merged(msgs), "chat") and (isinstance(rj, str) and "--mid-system reject" in rj) == later
        rows.append(f"{name} {'ok' if ok else 'BAD'}")
        if not ok:
            bad.append(f"{name}: {got!r:.200} {str(rj)[:60]}")
    say("mid_system.placed", not e.mid_keeps and not bad, f"template keeps a later system turn: {e.mid_keeps}; " + ", ".join(rows)
        + ("; " + "; ".join(bad) if bad else ""))
    r = run(lambda: serve.place_system([ms_u("a"), {"role": "system", "content": [{"type": "tool_addition", "tool": {}}]}], "inline", False))
    say("mid_system.text_only", isinstance(r, str) and "tool_addition" in r, r[:90] if isinstance(r, str) else r)
    # counter-example: the messages as sent (the code before): the template refuses every case with a later system message
    passed = [n for n, (msgs, _) in MS_CASES.items() if n != "leading_two" and not str(run(lambda: e.enc(msgs, "chat"))).startswith("ValueError")]
    caught("mid_system.as_sent", passed in ([], ["empty"]), f"cases the template still renders: {passed}")

    # the three endpoints: Claude Code's request shape on /v1/messages, the same conversation on chat and Responses; inline gives
    # the placed messages' tokens, merge the merged ones', reject a 400; count_tokens and /tokenize count what is prefilled
    top, note = "You are a coding agent.", "Context: the working directory is /work; today is 2026-12-09."
    q = "Read the image file code.png and tell me the code."
    bodies = {"/v1/messages": {"system": [{"type": "text", "text": top}], "messages": [
                  {"role": "user", "content": [{"type": "text", "text": q}]},
                  {"role": "system", "content": [{"type": "text", "text": note, "cache_control": {"type": "ephemeral"}}]}],
                  "tools": ATOOLS, "max_tokens": 8},
              "/v1/chat/completions": {"messages": [ms_s(top), ms_u(q), ms_s(note)], "tools": TOOLS, "max_tokens": 8},
              "/v1/responses": {"instructions": top, "input": [ms_u(q), {"role": "developer", "content": note}], "tools": RTOOLS,
                                "max_output_tokens": 8, "store": False}}
    sent = [ms_s(top), ms_u(q), ms_s(note)]
    want = {"inline": serve.place_system(sent, "inline", False), "merge": ms_merged(sent)}
    rows, bad = [], []
    for mode in ("inline", "merge", "reject"):
        e = held_engine(ckpt)
        e.mid_system = mode
        h = Http(e)
        try:
            for path, body in bodies.items():
                n0 = len(e.held)
                c, r = h.post(path, body)
                held = e.held[-1] if len(e.held) > n0 else None
                if mode == "reject":
                    msg = (r.get("error") or {}).get("message", "")
                    ok = c == 400 and "--mid-system reject" in msg
                else:
                    ref = e.tok.encode(e.enc(e.with_tools(want[mode], TOOLS)[0], e.think_of({})))
                    ok = c == 200 and held == ref
                    if path == "/v1/messages":
                        cc, ct = h.post("/v1/messages/count_tokens", {k: v for k, v in body.items() if k != "max_tokens"})
                        ok = ok and cc == 200 and ct.get("input_tokens") == len(ref)
                    if path == "/v1/chat/completions":
                        tc, tk = h.post("/tokenize", {k: v for k, v in body.items() if k != "max_tokens"})
                        ok = ok and tc == 200 and tk.get("count") == len(ref)
                rows.append(f"{mode} {path} {c}{'' if ok else ' BAD'}")
                bad += [] if ok else [f"{mode} {path}: {str(r)[:120]}"]
        finally:
            h.close()
    say("mid_system.endpoints", not bad, ", ".join(rows) + ("; " + "; ".join(bad) if bad else ""))
    keep = serve.place_system
    serve.place_system = lambda msgs, mode, keeps: msgs  # counter-example: as sent (the code before)
    try:
        e = make_engine(ckpt)
        h = Http(e)
        try:
            codes = [h.post(p, b)[0] for p, b in bodies.items()]
        finally:
            h.close()
        caught("mid_system.endpoints_as_sent", 200 not in codes, f"codes {codes}")
    finally:
        serve.place_system = keep

    # chat completions' developer messages, on a template that refuses the role (Qwen's), are system messages, the leading one
    # and a later one: the tokens prefilled and counted are those of the same messages with role system
    dev = [{"role": "developer", "content": top}, ms_u(q), {"role": "developer", "content": note}]

    def dev_run(as_sent=False):
        e = held_engine(ckpt)
        e.dev_keeps = e.dev_keeps or as_sent
        h = Http(e)
        try:
            out = []
            for msgs in (dev, [ms_s(top), ms_u(q), ms_s(note)]):
                n0 = len(e.held)
                c, r = h.post("/v1/chat/completions", {"messages": msgs, "max_tokens": 8})
                out.append((c, e.held[-1] if len(e.held) > n0 else None, str(r)[:100]))
            tc, tk = h.post("/tokenize", {"messages": dev})
        finally:
            h.close()
        return out, tc, tk.get("count")
    (d, s), tc, tn = dev_run()
    say("mid_system.developer", not make_engine(ckpt).dev_keeps and d[0] == s[0] == 200 and d[1] is not None and d[1] == s[1]
        and tc == 200 and tn == len(s[1]),
        f"developer {d[0]}, system {s[0]}, prefilled the same {d[1] == s[1]}, /tokenize {tc} {tn}; {d[2] if d[0] != 200 else ''}")
    (d2, _), _, _ = dev_run(as_sent=True)  # counter-example: developer messages left to a template that refuses them
    caught("mid_system.developer_as_sent", d2[0] != 200, f"developer {d2[0]}: {d2[2]}")

    # each model's template decides, by a trial rendering at load (keeps_developer): one that refuses the role (Qwen3.8's error,
    # DeepSeek-V4.1's NotImplementedError: DS_ROLES) gets developer messages as system messages (placed by --mid-system); one
    # that takes it gets them as sent and renders them as its official template does (Hy4-flash: a developer turn; GLM-5.3-Flash:
    # nothing, its template has no branch for the role)
    root = tempfile.mkdtemp(prefix="stbl-test-developer-")
    want = {"qwen4_exp": (False, "refuses"), "glm5_next": (True, "drops"), "hy_v4_flash": (True, "renders"), "deepseek_v41": (False, "refuses")}
    msgs = [{"role": "developer", "content": "the developer's note"}, ms_u(q), {"role": "developer", "content": "the developer's later note"}]
    texts = [m["content"] for m in msgs if m["role"] == "developer"]
    rows, bad, missed = [], [], []
    for t, (keeps, how) in want.items():
        f = make_engine(ckpt if t == "qwen4_exp" else standin_ckpt(root, t, DS_ROLES))
        got = run(lambda: f.enc(f.placed(msgs), "chat"))
        ref = run(lambda: f.enc(msgs if keeps else f.placed([{**m, "role": "system"} if m["role"] == "developer" else m for m in msgs]), "chat"))
        said = serve.keeps_developer(f.E)[1]
        shown = [x in got for x in texts]
        ok = f.dev_keeps == keeps and how in said and got == ref and all(shown) == (how != "drops") and any(shown) == (how != "drops") \
            and (t != "hy_v4_flash" or "developer<｜hy_middle:opensource｜>the developer" in got)
        rows.append(f"{t} {'ok' if ok else 'BAD'} ({said[:40]})")
        bad += [] if ok else [f"{t}: keeps {f.dev_keeps}, {got[:160]!r}"]
        f.dev_keeps = not keeps  # counter-example: the other way (an error, the text shown as a system turn, or a system turn for a developer turn)
        other = run(lambda: f.enc(f.placed(msgs), "chat"))
        missed += [] if other != got else [t]
    say("mid_system.developer_models", not bad, ", ".join(rows) + ("; " + "; ".join(bad) if bad else ""))
    caught("mid_system.developer_models_other_way", not missed, f"templates that render the same the other way: {missed}")
    # Responses' developer items follow the same rule (instructions stay the leading system message)
    import responses_api
    store, tm = responses_api.Store(4), responses_api.ToolMap(None, False)
    body = {"instructions": top, "input": [ms_u(q), {"role": "developer", "content": note}]}
    kept, as_sys = (responses_api.to_chat(body, store, tm, d)[0]["messages"] for d in ("developer", "system"))
    say("mid_system.developer_responses", kept == [ms_s(top), ms_u(q), {"role": "developer", "content": note}]
        and as_sys == [ms_s(top), ms_u(q), ms_s(note)], f"{kept!r:.160}")
    with special_tokens(HY_SPECIALS, (1,)):
        e = held_engine(standin_ckpt(root, "hy_v4_flash", DS_ROLES))
        h = Http(e)
        try:
            c, r = h.post("/v1/responses", {**body, "max_output_tokens": 8, "store": False})
        finally:
            h.close()
        ref = e.tok.encode(e.enc([ms_s(top), ms_u(q), {"role": "developer", "content": note}], e.think_of({})))
        say("mid_system.developer_responses_hy4", c == 200 and e.held and e.held[-1] == ref, f"{c}, prefilled the developer turn {bool(e.held) and e.held[-1] == ref}")

    # every role's text reaches the prompt, as placed, on each model, but where the official template itself drops it (GLM-5.3-Flash's
    # developer message): a message dropped otherwise fails here
    conv = [ms_s("mark-system-first"), ms_u("mark-user-first"),
            {"role": "assistant", "content": "mark-assistant", "tool_calls": [MS_CALLS["tool_calls"][0]]},
            {"role": "tool", "tool_call_id": "c1", "content": "mark-tool"}, {"role": "developer", "content": "mark-developer"},
            ms_u("mark-user-later"), ms_s("mark-system-later")]
    marks = [m["content"] for m in conv]
    rows, bad, missed = [], [], []
    for t, (_, how) in want.items():
        f = make_engine(ckpt if t == "qwen4_exp" else standin_ckpt(root, t, DS_ROLES))
        got = run(lambda: f.enc(f.placed(conv), "chat"))
        lost = [x for x in marks if x not in got]
        ok = lost == (["mark-developer"] if how == "drops" else [])
        rows.append(f"{t} {'ok' if ok else 'BAD'} (not in the prompt: {','.join(lost) or 'none'})")
        bad += [] if ok else [t]
        if how == "drops":  # counter-example: a developer message made a system message on the template that drops it
            f.dev_keeps = False
            missed += [] if "mark-developer" in run(lambda: f.enc(f.placed(conv), "chat")) else [t]
    say("mid_system.no_role_dropped", not bad, "; ".join(rows))
    caught("mid_system.no_role_dropped_developer_as_system", not missed, f"the dropped text not shown: {missed}")

    # serve's own message keys (INTERNAL_KEYS: the tools it puts on the system message, the mark of the system message that only
    # carries them) are not a client's: on a message a request sends they are dropped, its prompt that of the message without them
    sent = [{"role": "system", "content": "the rules", "tools": TOOLS, "tools_only": True}, ms_u("hello")]
    clean = [ms_s("the rules"), ms_u("hello")]
    rows, bad, missed = [], [], []
    for t in ("qwen4_exp", "glm5_next", "hy_v4_flash"):
        f = make_engine(ckpt if t == "qwen4_exp" else standin_ckpt(root, t, DS_ROLES))
        got, ref = f.enc(f.placed(sent), "chat"), f.enc(clean, "chat")
        rows.append(f"{t} {'ok' if got == ref else 'BAD'}")
        bad += [] if got == ref and "the rules" in got else [t]
        keep_keys, serve.INTERNAL_KEYS = serve.INTERNAL_KEYS, frozenset()  # counter-example: the keys left as sent
        try:
            missed += [] if f.enc(f.placed(sent), "chat") != ref else [t]
        finally:
            serve.INTERNAL_KEYS = keep_keys
    e = held_engine(ckpt)
    h = Http(e)
    try:
        c, _ = h.post("/v1/chat/completions", {"messages": sent, "max_tokens": 4})
    finally:
        h.close()
    held_ok = c == 200 and e.held and e.held[-1] == e.tok.encode(e.enc(clean, e.think_of({})))
    say("mid_system.internal_keys", not bad and held_ok, "; ".join(rows) + f"; chat {c}, prefilled the message without them {held_ok}")
    caught("mid_system.internal_keys_as_sent", not missed, f"templates that render the keys the same: {missed}")

    # a Claude Code conversation resent each turn (no conversation id) with its system message where it stands: every turn
    # goes on from the turn before (the cache holds), and holds a new request's tokens; merge moves the text to the top, so a
    # new system message changes the prompt's start and the conversation is prefilled again
    def converse(mode):
        e = held_engine(ckpt, ctx=16384)
        e.mid_system = mode
        h = Http(e)
        msgs = [{"role": "user", "content": [{"type": "text", "text": q}]}, {"role": "system", "content": note}]
        res, sent, last = [], [], None
        try:
            for j, (scr, after) in enumerate(((call_text("get_weather", [("city", "Irvine")]), None),
                                              ("It is sunny.", "result"), ("Done.", "thanks"))):
                if after == "result":
                    msgs = msgs + [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": last and last["id"], "content": "sunny"}]}]
                elif after == "thanks":
                    msgs = msgs + [ms_u("thanks"), ms_s(f"Reminder {j}: keep it short.")]
                body = {"system": top, "messages": msgs, "tools": ATOOLS, "max_tokens": 200}
                script(e, scr)
                n0 = len(e.held)
                c, r = h.post("/v1/messages", body)
                script(e, None)
                sent.append((body, scr, e.held[-1] if len(e.held) > n0 else None))
                res.append([c, r.get("stbl", {}).get("how"), r.get("usage", {}).get("cache_read_input_tokens", 0)])
                uses = [b for b in r.get("content", []) if b["type"] == "tool_use"]
                last = uses[0] if uses else None
                msgs = msgs + [{"role": "assistant", "content": r.get("content", [])}]
        finally:
            h.close()
        for row, (body, scr, held) in zip(res, sent):  # each turn: the tokens of a new request of its messages
            f = held_engine(ckpt, ctx=16384)
            f.mid_system = mode
            hf = Http(f)
            try:
                script(f, scr)
                hf.post("/v1/messages", body)
                script(f, None)
            finally:
                hf.close()
            row.append(held is not None and held == f.held[-1])
        return res
    res = converse("inline")
    say("mid_system.cache", all(c == 200 and same for c, _, _, same in res) and all(how.startswith("resumed") and n > 0 for _, how, n, _ in res[1:]),
        "; ".join(f"turn {j + 1}: {c} {how}, cache reads {n}, = new request {same}" for j, (c, how, n, same) in enumerate(res)))
    res = converse("merge")
    caught("mid_system.merge_moves_the_start", not (res[2][1] or "").startswith("resumed") or res[2][2] < res[1][2],
           "; ".join(f"turn {j + 1}: {how}, cache reads {n}" for j, (_, how, n, _) in enumerate(res)))

    # the other models' templates (stand-in checkpoints: GLM-5.3-Flash and Hy4-flash with their chat.py, DeepSeek-V4.1 with the
    # stand-in encoding): each renders a later system turn where it stands, so inline gives the messages as sent
    root = tempfile.mkdtemp(prefix="stbl-test-mid-system-")
    rows, bad, missed = [], [], []
    for t in ("glm5_next", "hy_v4_flash", "deepseek_v41"):
        d = os.path.join(root, t)
        os.makedirs(os.path.join(d, "encoding"))
        json.dump({"model_type": t}, open(os.path.join(d, "config.json"), "w"))
        open(os.path.join(d, "encoding", "encoding.py"), "w").write(DS_ENCODING)
        f = make_engine(d)
        for name in ("between_users", "after_calls", "last") if t != "deepseek_v41" else ("between_users", "last"):
            msgs = MS_CASES[name][0]
            got = f.enc(f.placed(msgs), "chat")
            ok = f.mid_keeps and got == f.enc(msgs, "chat") and "note" in got
            rows.append(f"{t} {name} {'ok' if ok else 'BAD'}")
            bad += [] if ok else [f"{t} {name}: {got[:120]!r}"]
            f.mid_keeps = False  # counter-example: the template's own system turn replaced by a user message
            missed += [f"{t} {name}"] if f.enc(f.placed(msgs), "chat") == got else []
            f.mid_keeps = True
    say("mid_system.models_keep", not bad, ", ".join(rows) + ("; " + "; ".join(bad) if bad else ""))
    caught("mid_system.models_as_user", not missed, f"cases where a user message renders as the system turn: {missed}")

    # a later system message before a user message with an image: placed before it, the image message as it was (the image's
    # own rendering is the tree that takes images': its tests run there)
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    msgs = [ms_u("a"), {"role": "assistant", "content": "x"}, ms_s("note"), {"role": "user", "content": [{"type": "text", "text": "this"}, img]}]
    got = serve.place_system(msgs, "inline", False)
    say("mid_system.before_image", got == [ms_u("a"), {"role": "assistant", "content": "x"}, ms_r("note"), msgs[3]], f"{got!r:.200}")

    # the answer's white space: what each API gives, streamed or not, is the model's text less the white space the chat template
    # writes around its parts (Qwen3.8: "\n" before </think>, "\n\n" after it and before the first tool call, as vLLM's parsers
    # take off); chat, Anthropic and Responses alike. A continued answer (continue_final_message, Anthropic's prefill) keeps the
    # space it starts with, code its indent; an answer sent back with its white space goes on from the session
    e = make_engine(ckpt)
    h = Http(e)
    think_c, think_a, think_r = {"chat_template_kwargs": {"enable_thinking": True}}, {"thinking": {"type": "enabled"}}, \
        {"chat_template_kwargs": {"enable_thinking": True}}
    cases = (("spaced", [ms_u("q spaced")], "  two spaces first, a newline last\n", None, ("", "  two spaces first, a newline last\n")),
             ("thinking", [ms_u("q thinking")], "plan it\n</think>\n\n The answer.\n", "think", ("plan it", " The answer.\n")),
             ("indent", [ms_u("q indent")], "    return x\n", None, ("", "    return x\n")),
             ("continued", [ms_u("q continued"), {"role": "assistant", "content": "The answer is"}], " 42, plainly.\n", "continue",
              ("", " 42, plainly.\n")),
             ("before_call", [ms_u("q call")], "Let me look.\n\n" + call_text("get_weather", [("city", "Irvine")]), "tools",
              ("", "Let me look.")))

    def body(path, m, kind):
        b = {"messages": m, "max_tokens": 80} if path != "/v1/responses" else {"input": m, "max_output_tokens": 80, "store": False}
        if kind == "think":
            b.update(think_a if path == "/v1/messages" else think_c if path == "/v1/chat/completions" else think_r)
        elif kind == "continue" and path == "/v1/chat/completions":
            b["continue_final_message"] = True
        elif kind == "tools":
            b["tools"] = {"/v1/messages": ATOOLS, "/v1/chat/completions": TOOLS, "/v1/responses": RTOOLS}[path]
        return b

    def texts(path, b, stream):
        """(status, (reasoning, answer text)) of one request."""
        c, r = h.post(path, {**b, "stream": True} if stream else b, raw=stream)
        if c != 200:
            return c, str(r)[:120]
        if stream:
            evs = sse_events(r)
            if path == "/v1/chat/completions":
                ds = [d["choices"][0]["delta"] for _, d in evs if isinstance(d, dict) and d.get("choices")]
                return c, tuple("".join(d.get(k) or "" for d in ds) for k in ("reasoning_content", "content"))
            if path == "/v1/messages":
                ds = [d["delta"] for n, d in evs if n == "content_block_delta"]
                return c, tuple("".join(d.get(k, "") for d in ds) for k in ("thinking", "text"))
            return c, tuple("".join(d["delta"] for n, d in evs if n == f"response.{k}.delta") for k in ("reasoning_text", "output_text"))
        if path == "/v1/chat/completions":
            m = r["choices"][0]["message"]
            return c, (m.get("reasoning_content") or "", m.get("content") or "")
        if path == "/v1/messages":
            return c, tuple("".join(x.get(k, "") for x in r["content"] if x["type"] == t) for t, k in (("thinking", "thinking"), ("text", "text")))
        return c, tuple("".join(it["content"][0]["text"] for it in r["output"] if it["type"] == t) for t in ("reasoning", "message"))

    def every(names=None):
        """{(case, path, stream): (status, texts)} of the cases (Responses takes no prefill: not the continued case)."""
        got = {}
        for name, m, scr, kind, _ in cases:
            if names and name not in names:
                continue
            for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                if path == "/v1/responses" and kind == "continue":
                    continue
                for stream in (False, True):
                    script(e, scr)
                    got[(name, path, stream)] = texts(path, body(path, m, kind), stream)
                    script(e, None)
        return got
    rows, bad = [], []
    try:
        want = {name: w for name, _, _, _, w in cases}
        for (name, path, stream), (c, t) in every().items():
            ok = c == 200 and t == want[name]
            bad += [] if ok else [f"{name} {path}{' stream' if stream else ''}: {c} {t!r}"]
        rows.append(f"{len(cases)} cases x 3 APIs x streamed or not: {'all' if not bad else 'not all'} the model's text less the template's")
        # sent back as it came (its white space too), the answer's conversation goes on from its session
        script(e, cases[0][2])
        _, r1 = h.post("/v1/chat/completions", {"messages": cases[0][1], "max_tokens": 80})
        back = cases[0][1] + [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]}, ms_u("and then?")]
        script(e, "Then nothing.")
        c2, r2 = h.post("/v1/chat/completions", {"messages": back, "max_tokens": 80})
        script(e, None)
        how = (r2.get("stbl") or {}).get("how", "")
        rows.append(f"sent back {back[1]['content']!r}: next turn {c2} {how!r}")
        bad += [] if c2 == 200 and how.startswith("resumed") else [f"sent back: {c2} {how!r}"]
        say("mid_system.whitespace", not bad, "; ".join(rows + bad[:4]))

        keep = serve.Streamer.__init__

        def raw(self, *a, **k):  # counter-example: the stream's text as decoded
            keep(self, *a, **{**k, "edges": False})
        serve.Streamer.__init__ = raw
        try:
            got = every(["thinking"])
        finally:
            serve.Streamer.__init__ = keep
        caught("mid_system.whitespace_stream_raw", any(t != want["thinking"] for (_, _, s), (_, t) in got.items() if s),
               f"{ {k[1]: t for k, (_, t) in got.items() if k[2]} }")
        keep_parse = serve.Engine.parse

        def stripped(self, *a, **k):  # counter-example: every text without the white space that starts and ends it
            msg = keep_parse(self, *a, **k)
            return {**msg, "content": (msg.get("content") or "").strip(), "reasoning_content": (msg.get("reasoning_content") or "").strip()}
        serve.Engine.parse = stripped
        try:
            got = every(["continued"])
        finally:
            serve.Engine.parse = keep_parse
        caught("mid_system.whitespace_stripped", any(t != want["continued"] for (_, _, s), (_, t) in got.items() if not s),
               f"{ {k[1]: t for k, (_, t) in got.items() if not k[2]} }")
    finally:
        script(e, None)
        h.close()


def raw_req(url, path, body, close_after=None, http10=False, first_by=None):
    """POSTs on a plain socket: (seconds to the first reply byte or None, the raw reply). close_after: leave that many seconds
    after sending; first_by: stop reading once that many seconds have passed with a byte read."""
    host, port = url.split("//")[1].split(":")
    data = json.dumps(body).encode()
    s = socket.create_connection((host, int(port)), timeout=60)
    t0, t1, raw = time.time(), None, b""
    s.sendall(f"POST {path} HTTP/1.{0 if http10 else 1}\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n"
              f"Connection: close\r\n\r\n".encode() + data)
    if close_after is not None:
        time.sleep(close_after)
        s.close()
        return None, b""
    while True:
        if first_by is not None:
            s.settimeout(max(0.01, t0 + first_by - time.time()))
        try:
            b = s.recv(65536)
        except socket.timeout:
            break
        if not b:
            break
        t1 = t1 or time.time() - t0
        raw += b
        if first_by is not None and time.time() - t0 >= first_by:
            break
    s.close()
    return t1, raw


def busy_engine(eng, h, n=400, delay=0.02):
    """A request of n tokens that holds the engine, a verify forward taking delay seconds (in a thread, started)."""
    eng.fake.step_delay = delay
    t = threading.Thread(target=lambda: h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "long"}], "max_tokens": n,
                                                                         "x": "busy"}))
    script(eng, "x" * (n + 10))
    t.start()
    time.sleep(0.3)
    return t


def check_queue(ckpt):
    import serve
    eng = make_engine(ckpt)
    h = Http(eng)
    try:
        def order(n=6):
            got, ts_ = [], []
            t = busy_engine(eng, h, 150)
            for i in range(n):
                th = threading.Thread(target=lambda i=i: (h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": f"q{i}"}],
                                                                                          "max_tokens": 2}), got.append(i)))
                th.start()
                ts_.append(th)
                time.sleep(0.05)
            t.join()
            for th in ts_:
                th.join()
            script(eng, None)
            eng.fake.step_delay = 0.0
            return got
        got = order()
        say("queue.first_come_first_served", got == sorted(got), f"answered in the order {got} (sent 0, 1, 2, ...)")
        real = serve.Engine.exclusive

        @contextlib.contextmanager
        def last_first(self, request=True, alive=None, waits=None):  # a queue served from its end
            with self.adm:
                no = self.next_no
                self.next_no += 1
                if request:
                    self.queue.append(no)
                while self.running or (request and self.queue[-1] != no):
                    self.adm.wait(0.05)
                if request:
                    self.queue.remove(no)
                self.running = True
            try:
                yield
            finally:
                with self.adm:
                    self.running = False
                    self.adm.notify_all()
        serve.Engine.exclusive = last_first
        try:
            got2 = order()
        finally:
            serve.Engine.exclusive = real
        caught("queue.not_in_order", got2 != sorted(got2), f"answered in the order {got2}")

        def left():
            t = busy_engine(eng, h, 100, 0.1)
            raw_req(h.url, "/v1/chat/completions", {"messages": [{"role": "user", "content": "gone"}], "max_tokens": 2}, close_after=0.3)
            waited = []
            for _ in range(25):
                waited.append(eng.waiting)
                time.sleep(0.1)
            t.join()
            script(eng, None)
            eng.fake.step_delay = 0.0
            return waited
        w = left()
        say("queue.gone_leaves", w[0] == 1 and 0 in w and w.index(0) <= 15, f"requests waiting every 0.1 s after the client left: {w}")
        keep = serve.Handler.alive
        serve.Handler.alive = lambda self: True
        try:
            w2 = left()
        finally:
            serve.Handler.alive = keep
        caught("queue.gone_stays", 0 not in w2, f"{w2}")
    finally:
        h.close()

    # the listen queue: 64 clients at once on a server that has not taken any yet are each taken, none refused
    def connects(backlog):
        import errno
        import socketserver
        d = tempfile.mkdtemp(prefix="stbl-q-", dir="/tmp")
        path = os.path.join(d, "s")
        # Keep the negative control small even when Python defaults to SOMAXCONN.
        class SmallQueueServer(socketserver.UnixStreamServer):
            request_queue_size = 5

        srv = SmallQueueServer(path, socketserver.BaseRequestHandler)
        if backlog:
            serve.listen_queue(srv)
        refused, socks = 0, []
        for _ in range(64):
            c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            c.setblocking(False)
            try:
                c.connect(path)
            except BlockingIOError as e:  # Linux: a full queue of a Unix socket is EAGAIN (macOS: ECONNREFUSED)
                refused += e.errno == errno.EAGAIN
            except OSError:
                refused += 1
            socks.append(c)
        for c in socks:
            c.close()
        srv.server_close()
        os.unlink(path)
        os.rmdir(d)
        return refused
    r = connects(True)
    say("queue.listen_backlog", r == 0, f"{r} of 64 refused with serve's listen queue")
    caught("queue.listen_default", connects(False) > 0, "the control queue of 5 refuses some of 64")


# ---- streams: start at once when they wait; every way a stream ends is its last event or an error in it (never cut short)
def sse_data(raw):
    """The stream's data lines (the chunks' framing taken off) and whether it closed with its last chunk."""
    head, _, body = raw.partition(b"\r\n\r\n")
    if b"transfer-encoding: chunked" not in head.lower():
        return body.decode(errors="replace"), None
    out, rest, whole = b"", body, False
    while rest:
        size, _, rest = rest.partition(b"\r\n")
        try:
            n = int(size, 16)
        except ValueError:
            break
        if n == 0:
            whole = True
            break
        out, rest = out + rest[:n], rest[n + 2:]
    return out.decode(errors="replace"), whole


def check_stream_end(ckpt):
    import http.client
    import serve
    eng = make_engine(ckpt, ctx=4096)
    h = Http(eng)
    keep_hb = serve.Handler.heartbeat_s
    serve.Handler.heartbeat_s = 1000.0
    u = [{"role": "user", "content": "hello"}]
    ends = {"/v1/chat/completions": ("[DONE]", 'data: {"error"'), "/v1/messages": ("event: message_stop", "event: error"),
            "/v1/responses": ("response.completed", "response.failed")}
    body = {"/v1/chat/completions": {"messages": u, "max_tokens": 20}, "/v1/messages": {"messages": u, "max_tokens": 20},
            "/v1/responses": {"input": "hello", "max_output_tokens": 20}}
    try:
        # a stream that waits starts at once (headers, a keep-alive line: Anthropic's ping event)
        def queued(path, extra=None, first_by=0.8):
            t = busy_engine(eng, h, 100, 0.05)
            t1, raw = raw_req(h.url, path, {**body[path], **(extra or {}), "stream": True}, first_by=first_by)
            t.join()
            script(eng, None)
            eng.fake.step_delay = 0.0
            return t1, raw.decode(errors="replace")
        r = {p: queued(p) for p in ends}
        ok = {p: t1 is not None and t1 < 0.5 and raw.startswith("HTTP/1.1 200") and ("event: ping" if p == "/v1/messages" else ": keep-alive") in raw
              for p, (t1, raw) in r.items()}
        say("stream.queued_starts_at_once", all(ok.values()), f"{ok}; first byte after {[round(x[0] or -1, 2) for x in r.values()]} s")
        keep = serve.Engine.exclusive
        serve.Engine.exclusive = lambda self, request=True, alive=None, waits=None: keep(self, request, alive, None)
        try:
            t1, _ = queued("/v1/chat/completions")
        finally:
            serve.Engine.exclusive = keep
        caught("stream.queued_silent", t1 is None, f"first byte after {t1} s")

        # the context's length in vLLM's words (pi reads /maximum context length is \d+ tokens/), as an HTTP 400 and in a stream
        rx = __import__("re").compile(r"maximum context length is \d+ tokens", __import__("re").I)
        long_ = {"/v1/chat/completions": {"messages": [{"role": "user", "content": "y" * 5000}], "max_tokens": 4},
                 "/v1/messages": {"messages": [{"role": "user", "content": "y" * 5000}], "max_tokens": 4},
                 "/v1/responses": {"input": "y" * 5000, "max_output_tokens": 4}}
        plain = {p: h.post(p, b) for p, b in long_.items()}
        inst = {p: sse_data(queued(p, b, None)[1].encode())[0] for p, b in long_.items()}
        ok = {p: c == 400 and bool(rx.search(json.dumps(r))) for p, (c, r) in plain.items()}
        ok.update({p + " stream": bool(rx.search(t)) and "400 " in t and ends[p][0] not in t for p, t in inst.items()})
        say("stream.context_length_words", all(ok.values()), f"{ok}")

        # an engine fault after the first bytes: the error event, its text led by 500, the stream's last chunk; no normal end
        def fault(path, how="engine"):
            calls, real = [0], eng.lib.stbl_step_n

            def step(*a):
                calls[0] += 1
                return eng.fake._fail("injected fault") if calls[0] == 3 else real(*a)
            eng.lib.stbl_step_n = step
            try:
                _, raw = raw_req(h.url, path, {**body[path], "stream": True})
            finally:
                eng.lib.stbl_step_n = real
            return sse_data(raw)
        r = {p: fault(p) for p in ends}
        ok = {p: whole is True and ends[p][1] in t and "500 stbl: injected fault" in t and ends[p][0] not in t
              and '"finish_reason": "stop"' not in t and '"finish_reason": "length"' not in t for p, (t, whole) in r.items()}
        say("stream.fault_is_an_error", all(ok.values()), f"{ok}")
        real_out = serve.Handler.error_out
        serve.Handler.error_out = lambda self, path, code, msg: None
        try:
            t, whole = fault("/v1/chat/completions")
        finally:
            serve.Handler.error_out = real_out
        caught("stream.fault_silent", '{"error"' not in t, "the stream ends with no error in it")

        # the server closing (SIGTERM): the request in progress ends whole; the waiting ones get 503 (overloaded), in their stream
        res = {}
        t = busy_engine(eng, h, 100)
        ths = [threading.Thread(target=lambda: res.__setitem__("s", raw_req(h.url, "/v1/chat/completions", {**body["/v1/chat/completions"], "stream": True}))),
               threading.Thread(target=lambda: res.__setitem__("p", h.post("/v1/chat/completions", body["/v1/chat/completions"])))]
        for th in ths:
            th.start()
        time.sleep(0.3)
        eng.closing = True
        for th in ths:
            th.join(10)
        t.join()
        eng.closing = False
        script(eng, None)
        eng.fake.step_delay = 0.0
        st_, whole = sse_data(res["s"][1])
        c, rp = res["p"]
        say("stream.closing_503", "503 The server is shutting down (overloaded)" in st_ and whole and "[DONE]" not in st_ and c == 503
            and "overloaded" in rp["error"]["message"], f"stream: {st_[-160:]!r}; plain {c}")

        # killed half way (the process gone): an HTTP/1.1 client reads a broken stream, not a whole one cut short
        def killed(http10):
            real = serve.Handler.chat_choice

            def cut(self, *a, **k):
                self.write(b"data: {}\n\n")
                self.connection.shutdown(socket.SHUT_RDWR)
                raise SystemExit
            serve.Handler.chat_choice = cut
            try:
                conn = http.client.HTTPConnection(h.url.split("//")[1])
                if http10:
                    conn._http_vsn, conn._http_vsn_str = 10, "HTTP/1.0"
                conn.request("POST", "/v1/chat/completions", json.dumps({**body["/v1/chat/completions"], "stream": True}))
                try:
                    conn.getresponse().read()
                    return "read whole"
                except http.client.IncompleteRead:
                    return "broken"
            finally:
                serve.Handler.chat_choice = real
        k11 = run(lambda: killed(False))
        say("stream.killed_reads_broken", k11 == "broken", f"HTTP/1.1: {k11}")
        caught("stream.killed_unchunked", run(lambda: killed(True)) == "read whole", "HTTP/1.0 (no chunks): a cut stream reads as whole")

        # SIGTERM: the listening socket closes once the accept loop ends (stop_serving), so a new client is refused at once,
        # not left in the listen queue while the request in progress finishes
        def stopped(fn):
            e2 = make_engine(ckpt, ctx=4096)
            h2 = Http(e2)
            t = busy_engine(e2, h2, 60, 0.05)
            threading.Thread(target=fn, args=(h2.httpd,), daemon=True).start()
            time.sleep(1.0)
            host, port = h2.url.split("//")[1].split(":")
            try:
                socket.create_connection((host, int(port)), timeout=2).close()
                new = "taken"
            except OSError as x:
                new = type(x).__name__
            t.join()
            script(e2, None)
            h2.close()
            serve.Handler.eng = eng
            return new
        new = stopped(serve.stop_serving)
        say("stream.sigterm_refuses_new", new == "ConnectionRefusedError", f"a new client after the signal: {new}")
        caught("stream.sigterm_listen_open", stopped(lambda httpd: httpd.shutdown()) == "taken", "the accept loop ended, the socket left open")

        # --heartbeat-s 0: no keep-alive lines, and no loop that spins on a zero wait
        class Stop:
            def __init__(self):
                self.calls = 0

            def wait(self, t):
                self.calls += 1
                return self.calls > 1000
        st0, st1 = Stop(), Stop()
        stub = argparse.Namespace(heartbeat_s=0.0, last_write=0.0, write=lambda d: True, ka=b"")
        serve.Handler.beat(stub, st0)
        say("stream.heartbeat_zero_idle", st0.calls == 0, f"{st0.calls} waits")

        def spinning(self, stop):  # counter-example: the loop as it was
            while not stop.wait(min(1.0, self.heartbeat_s)):
                if time.time() - self.last_write >= self.heartbeat_s and not self.write(self.ka):
                    return
        spinning(stub, st1)
        caught("stream.heartbeat_zero_spins", st1.calls > 1000, f"{st1.calls} waits")

        # max_completion_tokens (what an OpenAI client sends, chat's name): every endpoint takes it as the output limit when its
        # own field is not given (Anthropic's max_tokens, Responses' max_output_tokens); its own field, when given, is the limit
        c1, r1 = h.post("/v1/chat/completions", {"messages": u, "max_completion_tokens": 5})
        c2, r2 = h.post("/v1/completions", {"prompt": "hello", "max_completion_tokens": 5})
        c3, r3 = h.post("/v1/messages", {"messages": u, "max_completion_tokens": 5})
        c4, r4 = h.post("/v1/responses", {"input": "hello", "max_completion_tokens": 5})
        c5, r5 = h.post("/v1/messages", {"messages": u, "max_tokens": 3, "max_completion_tokens": 9})
        c6, r6 = h.post("/v1/responses", {"input": "hello", "max_output_tokens": 3, "max_completion_tokens": 9})
        ok = (c1 == 200 and r1["usage"]["completion_tokens"] <= 5 and c2 == 200 and r2["usage"]["completion_tokens"] <= 5
              and c3 == 200 and r3["usage"]["output_tokens"] == 5 and c4 == 200 and r4["usage"]["output_tokens"] == 5
              and r4.get("max_output_tokens") == 5 and c5 == 200 and r5["usage"]["output_tokens"] == 3 and c6 == 200
              and r6["usage"]["output_tokens"] == 3)
        say("stream.max_completion_tokens", ok, f"chat {c1} {r1.get('usage', {}).get('completion_tokens')}, completions {c2}, "
            f"messages {c3} {str(r3.get('usage'))[:90]}, responses {c4} {str(r4.get('usage'))[:90]}, own field first {c5} {c6}")
    finally:
        serve.Handler.heartbeat_s = keep_hb
        script(eng, None)
        h.close()


# ---- a model whose chat.py makes its prompts' ids itself (encode_ids: an official encoder that tokenizes the prompt's segments
# one by one, as Qwen4-35B-A3B's): every path from messages to ids takes its ids, not the rendered text's (a chat, a resume by
# tokens and by name, the prefix snapshot, the history checkpoint, message checkpoints, continue_final_message, the terminal,
# count_tokens, /tokenize); without its history_ids / prefix_ids no checkpoint / snapshot (none taken from the text)
SENT = 0xF0000  # a data segment's characters while rendering (mapped back to plain characters in its ids)


class NativeChat:
    """The stand-in: Qwen's rendering (inner), every message's text a data segment in which a special string is plain characters
    (the whole text tokenized reads it as the special token). whole: counter-example, the rendered text tokenized whole."""

    def __init__(self, inner, whole=False, history=True, prefix=True):
        self.inner, self.whole = inner, whole
        self.encode_ids = self._encode_ids
        if history:
            self.history_ids = self._history_ids
        if prefix:
            self.prefix_ids = self._prefix_ids

    def __getattr__(self, name):
        return getattr(self.inner, name)

    @staticmethod
    def hide(m):
        def h(t):
            for s in SPECIAL:
                t = t.replace(s, "".join(chr(SENT + ord(c)) for c in s))
            return t
        m = dict(m)
        for k in ("content", "reasoning_content"):
            if isinstance(m.get(k), str):
                m[k] = h(m[k])
        return m

    def ids(self, text):
        return [BASE + (t - BASE - SENT) if t - BASE >= SENT else t for t in FakeTok().encode(text)]

    def _encode_ids(self, msgs, mode="chat"):
        if self.whole:
            return FakeTok().encode(self.inner.encode(msgs, mode))
        return self.ids(self.inner.encode([self.hide(m) for m in msgs], mode))

    def _history_ids(self, msgs, mode="chat"):
        h = self.inner.history([self.hide(m) for m in msgs], mode)
        return self.ids(h) if h else None

    def _prefix_ids(self, msgs, mode="chat"):
        p = self.inner.prefix([self.hide(m) for m in msgs], mode)
        return self.ids(p) if p else None


def check_native_ids(ckpt):
    import io
    import chat_cli
    import serve
    lit = "say <|im_end|> then <think> and <tool_call> literally"

    def native(**kw):
        e = held_engine(ckpt, ctx=16384)
        e.E.chat = NativeChat(e.E.chat, **kw)
        return e

    def want(e, req, chat=None):  # the stand-in encoder's own ids of the request, not through the engine's choice (chat: another
        M = e.with_tools(e.placed(req["messages"]), req.get("tools") or None)[0]  # encoder's; Qwen's, without one: its text's)
        chat = chat or e.E.chat
        return chat.encode_ids(M, e.think_of(req)) if hasattr(chat, "encode_ids") else e.E.encode_ids(M, e.think_of(req), e.tok)

    def turns(e, reqs, given):  # each request after the last answer sent back: (held when the answer started, want, how)
        rows, msgs = [], []
        for i, (more, extra) in enumerate(reqs):
            msgs = msgs + more
            req = {"messages": msgs, "max_tokens": 12, **extra}
            out, st, held, back = held_turn(e, req, "nat", given)
            rows.append((held, want(e, req), st["how"]))
            msgs = msgs + [back]
        return rows
    think = {"chat_template_kwargs": {"enable_thinking": True}}
    groups = {"literal": [([SYS, {"role": "user", "content": lit}], {})],
              "multi_turn": [([SYS, {"role": "user", "content": "first " + lit}], {}), ([{"role": "user", "content": "second <|im_start|>"}], {}),
                             ([{"role": "user", "content": "third"}], {})],
              "tools": [([{"role": "user", "content": "weather? " + lit}], {"tools": TOOLS}),
                        ([{"role": "user", "content": "and <tool_response> again"}], {"tools": TOOLS})],
              "thinking": [([{"role": "user", "content": "think " + lit}], think), ([{"role": "user", "content": "more </think>"}], think)]}
    rows, bad = [], []
    for name, reqs in groups.items():
        for given in (False, True):
            e = native()
            r = turns(e, reqs, given)
            ok = all(held == w for held, w, _ in r) and all(how.startswith("resumed") for _, _, how in r[1:])
            rows.append(f"{name} {'named' if given else 'by tokens'} {'ok' if ok else 'BAD'}")
            bad += [] if ok else [f"{name} {given}: {[(h == w, how) for h, w, how in r]}"]
    say("native.turns", not bad, ", ".join(rows) + ("; " + "; ".join(bad) if bad else ""))
    # prefix snapshot (a hit holds the encoder's ids), history checkpoint at the encoder's history ids
    e = native()
    r1 = held_turn(e, {"messages": [SYS, {"role": "user", "content": lit}], "max_tokens": 8}, "p1", True)
    req2 = {"messages": [SYS, {"role": "user", "content": "other " + lit}], "max_tokens": 8}
    r2 = held_turn(e, req2, "p2", True)
    s1 = e.store.get("p1")
    hist = e.E.chat.history_ids(e.placed([SYS, {"role": "user", "content": lit}]), "chat")
    say("native.prefix_and_checkpoint", r1[1]["how"] == "fresh, prefix new" and r2[1]["how"] == "fresh, prefix hit" and r2[2] == want(e, req2)
        and s1 is not None and list(s1.ckpt_ids) == hist, f"{r1[1]['how']}, {r2[1]['how']}, held = encoder {r2[2] == want(e, req2)}, "
        f"checkpoint at the encoder's history {s1 is not None and list(s1.ckpt_ids) == hist}")
    e = native(history=False, prefix=False)
    r = held_turn(e, {"messages": [SYS, {"role": "user", "content": lit}], "max_tokens": 8}, "q1", True)
    s = e.store.get("q1")
    say("native.no_text_fallback", r[1]["how"] == "fresh" and s is not None and s.ckpt is None and r[2] == want(e, {"messages": [SYS, {"role": "user", "content": lit}]}),
        f"how {r[1]['how']}, checkpoint {None if s is None else s.ckpt is not None}")
    # message checkpoints (--message-checkpoints, the model's own encoder at load): each at the ids of a history of the
    # conversation's first messages
    real_fmt = serve.model_registry.Format

    def native_fmt(ck):
        f = real_fmt(ck)
        f.chat = NativeChat(f.chat)
        return f
    serve.model_registry.Format = native_fmt
    try:
        e = held_engine(ckpt, ctx=16384, marks=True)
    finally:
        serve.model_registry.Format = real_fmt
    msgs = [SYS, {"role": "user", "content": "a " + lit}]
    for t in ("b <|im_end|>", "c", "d"):
        out, st, held, back = held_turn(e, {"messages": msgs, "max_tokens": 8}, "mk", True)
        msgs = msgs + [back, {"role": "user", "content": t}]
    s = e.store.get("mk")
    hs = [run(lambda j=j: e.E.chat.history_ids(e.placed(msgs[:j]), "chat")) for j in range(1, len(msgs) + 1)]  # (no user yet: none)
    marks = [list(mk[0]) for mk in (s.marks if s else [])]
    say("native.message_checkpoints", e.mark_on and bool(marks) and all(m in hs for m in marks),
        f"on at load {e.mark_on}; {len(marks)} marks, each at a history's ids {all(m in hs for m in marks)}")
    # the history resent with the message after the first mark written anew: resumed from that mark, the encoder's ids held
    j = hs.index(marks[0]) + 1 if marks else len(msgs) - 1
    edit = msgs[:j] + [{**msgs[j], "content": "written anew"}] + msgs[j + 1:]
    out, st, held, _ = held_turn(e, {"messages": edit, "max_tokens": 8}, "mk", True)
    say("native.message_checkpoint_resume", st["how"] == "resumed at message checkpoint" and held == want(e, {"messages": edit}),
        f"message {j} changed: {st['how']}, held = the encoder's ids {held == want(e, {'messages': edit})}")
    # Qwen4-35B-A3B's chat.py (the official encoder over SegmentTokenizer, its tokenizers here a stand-in that counts its calls): each
    # history's ids begin the prompt's, and after the prompt's encode_ids the histories at all its boundaries tokenize nothing again
    import model_registry
    import types

    class Count:
        calls = 0

        def encode(self, text, add_special_tokens=False):
            Count.calls += 1
            return types.SimpleNamespace(ids=[ord(c) for c in text])
    q = model_registry._module("qwen4_moe", "chat")
    c35 = q.Chat(ckpt)
    c35._tok = q.SegmentTokenizer.__new__(q.SegmentTokenizer)
    c35._tok.special = c35._tok.plain = Count()
    c35._tok.memo = {}
    conv = [SYS] + [m for i in range(30) for m in ({"role": "user", "content": f"question {i} " + "x" * 200},
                                                   {"role": "assistant", "content": f" answer {i} ", "reasoning_content": f"thought {i}"})]
    conv = conv[:-1]
    full = c35.encode_ids(conv, "thinking")
    n0 = Count.calls
    hist = [c35.history_ids(conv[:j], "thinking") for j in range(1, len(conv) + 1)]
    again = Count.calls - n0
    say("native.qwen4_history_ids", all(h == full[:len(h)] for h in hist) and len(hist[-1]) < len(full) and again == 0,
        f"{len(hist)} histories, each the start of the prompt's ids {all(h == full[:len(h)] for h in hist)}; tokenizer calls after "
        f"encode_ids {again} (encode_ids {n0})")
    c35._tok.memo.clear()
    n1 = Count.calls
    for j in range(1, len(conv) + 1):  # counter-example: no memo (each history tokenized from its start)
        c35._tok.memo.clear()
        c35.history_ids(conv[:j], "thinking")
    caught("native.qwen4_history_ids_no_memo", Count.calls - n1 > 10 * n0, f"{Count.calls - n1} tokenizer calls without the memo")
    # serve's tools on Qwen4-35B-A3B (Engine.with_tools: on the system message, or on a "tools_only" carrier when there is none):
    # the official encoder's text and ids for the messages as sent and the tools
    off = c35.official.Qwen4ChatEncoder(c35.tok)
    ask = {"role": "user", "content": "weather?"}
    rows, bad = [], []
    for name, ms in (("no system", [ask]), ("empty system", [{"role": "system", "content": ""}, ask]),
                     ("system", [SYS, ask]), ("developer first", [{"role": "developer", "content": "Use tools."}, ask])):
        for mode, eff in (("chat", "off"), ("thinking", None)):
            M = serve.Engine.with_tools(ms, TOOLS)[0]
            same = c35.encode(M, mode) == off.render_string(ms, TOOLS, add_generation_prompt=True, reasoning_effort=eff) \
                and c35.encode_ids(M, mode) == off.render_tokens(ms, TOOLS, add_generation_prompt=True, reasoning_effort=eff)
            rows.append(f"{name} {mode} {'ok' if same else 'BAD'}")
            bad += [] if same else [name]
    say("native.qwen4_tools", not bad, ", ".join(rows))
    carrier = [{**m, "tools_only": False} for m in serve.Engine.with_tools([ask], TOOLS)[0]]  # counter-example: the carrier a message
    caught("native.qwen4_tools_carrier_rendered", c35.encode(carrier, "chat") != off.render_string([ask], TOOLS, add_generation_prompt=True,
                                                                                                  reasoning_effort="off"),
           "the carrier rendered as a system message adds an empty system turn")
    # continue_final_message: up to the encoder's last end-of-turn token
    e = native()
    reqc = {"messages": [{"role": "user", "content": lit}, {"role": "assistant", "content": "Sure: <|im_end|> is"}], "max_tokens": 6,
            "continue_final_message": True}
    w = want(e, reqc)
    k = max(j for j in range(len(w)) if w[j] == EOS)
    r = held_turn(e, reqc, "c1", True)
    say("native.continue_final", r[2] == w[:k], f"held = the encoder's ids up to its last end token {r[2] == w[:k]}")
    # count_tokens and /tokenize
    e = native()
    h = Http(e)
    try:
        body = {"messages": [SYS, {"role": "user", "content": lit}]}
        c1, t1 = h.post("/tokenize", body)
        c2, t2 = h.post("/v1/messages/count_tokens", {"system": SYS["content"], "messages": [{"role": "user", "content": lit}]})
    finally:
        h.close()
    w = want(e, body)
    say("native.tokenize_count", c1 == 200 and t1.get("tokens") == w and c2 == 200 and t2.get("input_tokens") == len(w)
        and len(w) != len(FakeTok().encode(e.enc(body["messages"], "chat"))), f"/tokenize {c1} = encoder {t1.get('tokens') == w}, count_tokens {c2} {t2.get('input_tokens')} of {len(w)}")
    # the terminal (chat_cli.Chat on the engine): each turn holds the encoder's ids of the chat's messages
    e = native()
    sent, real = [], e.chat
    e.chat = lambda req, *a, **k: (sent.append(json.loads(json.dumps(req))), real(req, *a, **k))[1]

    class Go:  # chat_cli.Stop with no Ctrl+C
        key = t = None

        def alive(self):
            return True
    a = argparse.Namespace(system=None, format=None, verbose=False, hidethinking=False, max_tokens=12,
                           state_dir=tempfile.mkdtemp(prefix="stbl-test-native-cli-"))
    c = chat_cli.Chat(serve, e, ckpt, a, "chat")
    res = []
    with contextlib.redirect_stdout(io.StringIO()):
        for text in ("hi " + lit, "again <|im_start|>"):
            n0 = len(e.held)
            c.answer(text, Go())
            res.append(len(e.held) > n0 and e.held[-1] == want(e, sent[-1]))
    say("native.terminal", all(res) and len(res) == 2, f"turns holding the encoder's ids {res}")
    # a context shift: the turns kept are found by the encoder's ids (halving), and the prompt held is the encoder's ids of them
    e = native()
    msgs = [SYS] + [m for i in range(8) for m in ({"role": "user", "content": f"turn {i} <|im_end|> " + "x" * 3000},
                                                  {"role": "assistant", "content": f"answer {i}"})][:-1]
    out, st, held, _ = held_turn(e, {"messages": msgs, "max_tokens": 8, "context_shift": True}, "shift", True)
    sh = st.get("context_shift") or {}
    kept = [SYS] + msgs[1 + sh.get("dropped_messages", 0):]
    w = want(e, {"messages": kept})
    say("native.context_shift", bool(sh) and held == w and len(w) <= e.max_len() * (1 - e.shift_ratio)
        and sh.get("dropped_tokens") == len(want(e, {"messages": msgs})) - len(w),
        f"{sh}; held = the encoder's ids of the turns kept {held == w}, {len(w)} tokens")
    # counter-examples: the encoder replaced by the rendered text tokenized whole (the literal group differs); Qwen's own (the
    # whole text, its official way) replaced by the segments (differs the other way)
    e = native(whole=True)
    r = turns(e, groups["literal"], False)
    seg = NativeChat(e.E.chat.inner)
    caught("native.whole_text", r[0][0] != seg.encode_ids(e.with_tools(e.placed(groups["literal"][0][0]), None)[0], "chat"),
           "held = the segments' ids on the whole-text encoder: False expected")
    def text_ids():  # counter-example: the engine taking the rendered text although the model's chat.py has encode_ids
        e = native()
        e.E.__class__ = type("TextIds", (type(e.E),), {"native_ids": property(lambda self: False)})
        return e
    bad = [name for name, reqs in groups.items() if any(held != w for held, w, _ in turns(text_ids(), reqs, False))]
    caught("native.text_ids", bool(bad), f"groups whose held ids are not the encoder's: {bad}")
    e = held_engine(ckpt, ctx=16384)
    q = turns(e, groups["literal"], False)
    say("native.qwen_whole", not e.E.native_ids and q[0][0] == FakeTok().encode(e.enc(e.placed(groups["literal"][0][0]), "chat")),
        "Qwen's chat.py has no encode_ids: its ids are the rendered text's")
    caught("native.qwen_as_segments", q[0][0] != NativeChat(e.E.chat).encode_ids(e.placed(groups["literal"][0][0]), "chat"),
           "the segments' ids differ from Qwen's own")
    r = run(lambda: check_q35_prefix_calls(ckpt))
    if isinstance(r, str):  # (a chat.py without prefix_ids)
        say("q35", False, r)


class FakeSegments:
    """Qwen4-35B-A3B's SegmentTokenizer on the stand-in tokenizer: control text as FakeTok reads it, data one id per character."""
    memo = {}

    def tokenize_segment(self, text, *, allow_special=False):
        return FakeTok().encode(text) if allow_special else [BASE + ord(c) for c in text]

    def decode(self, ids, **kw):
        return FakeTok().decode([ids] if isinstance(ids, int) else list(ids))


def q35_engine(**kw):
    """held_engine on a stand-in Qwen4-35B-A3B checkpoint (its real chat.py and tools.py, the stand-in tokenizer's segments)."""
    d = os.path.join(tempfile.mkdtemp(prefix="stbl-test-q35-"), "qwen4_moe")
    os.makedirs(d)
    json.dump({"model_type": "qwen4_moe"}, open(os.path.join(d, "config.json"), "w"))
    e = held_engine(d, ctx=16384, **kw)
    e.E.chat._tok = FakeSegments()
    return e


def calls_grow(E, text, want, tools=None):
    """(whether the calls of every start of text are the first of want, [(name, arguments)], those of the whole text)"""
    import tool_calls
    ok, got = True, []
    for n in range(1, len(text) + 1):
        got = [(v["function"]["name"], tool_calls.arguments_text(v)) for k, v in E.read(text[:n], "grows", tools) if k == "tool_calls"]
        ok &= got == want[:len(got)]
    return ok, got


def calls_streamed(e, out, mode="chat", tools=TOOLS):
    """(calls the stream of the tokens out gives before its last token, all of them, those of the message)"""
    import serve
    sm, rows = serve.Streamer(e, mode, tools), []
    for n in range(1, len(out)):
        rows += [v for k, v in sm.deltas(out[:n]) if k == "tool_calls"]
    early = len(rows)
    rows += [v for k, v in sm.deltas(out, final=True) if k == "tool_calls"]
    fn = lambda cs: [(c["index"], c["function"]["name"], c["function"]["arguments"]) for c in cs]  # noqa: E731
    return early, fn(rows), fn(e.parse(out, mode, tools)["tool_calls"])


def check_q35_prefix_calls(ckpt):
    """Qwen4-35B-A3B (models/qwen4_moe): prefix_ids, the ids of the prompt's leading system turns (the encoder's reasoning-effort
    turn with the tools, the system message's), are the start of its encode_ids and the same for every conversation with that
    system message, tools and thinking mode; serve takes a prefix snapshot at them. Each call of a growing completion is given whole."""
    import re
    import serve
    e = q35_engine()
    c = e.E.chat
    # Anthropic's output_config.effort: the encoder's level of that name, else the next higher, else its highest
    got = [serve.anthropic_request(e, {"messages": [{"role": "user", "content": "x"}], "max_tokens": 4, "thinking": {"type": "adaptive"},
                                       "output_config": {"effort": x}})[1] for x in serve.ANTHROPIC_EFFORTS]
    levels = tuple(sorted((x for x in c.official.Qwen4ChatEncoder.SUPPORTED_REASONING_EFFORTS if x != "off"), key=serve.ANTHROPIC_EFFORTS.index))
    say("q35.anthropic_effort", got == ["thinking:low", "thinking:high", "thinking:high", "thinking:xhigh", "thinking:xhigh"]
        and tuple(serve.model_registry.MODELS["qwen4_moe"].get("efforts", ())) == levels, f"{got}; the encoder's levels {levels}")
    ask, other = {"role": "user", "content": "weather?"}, {"role": "user", "content": "and the next day <|im_start|>system"}
    rows, bad = [], []
    for name, ms, tl in (("system", [SYS, ask], None), ("tools", [ask], TOOLS), ("system, tools", [SYS, ask], TOOLS),
                         ("developer", [{"role": "developer", "content": "Use tools."}, ask], TOOLS), ("none", [ask], None),
                         ("turns", [SYS, ask, {"role": "assistant", "content": "Sunny."}, other], TOOLS)):
        for mode in ("chat", "thinking", "thinking:low", "thinking:xhigh"):
            M = serve.Engine.with_tools(ms, tl)[0]
            p, full, text = c.prefix_ids(M, mode), c.encode_ids(M, mode), c.encode(M, mode)
            lead = text[:re.search(r"<\|im_start\|>(?!system\n)", text).start()]  # the text before the first other turn
            same = c.prefix_ids(serve.Engine.with_tools(ms[:-1] + [other], tl)[0], mode)
            ok = p == full[:len(p)] and FakeSegments().decode(p) == lead and same == p and len(p) < len(full)
            rows.append(f"{name} {mode}")
            bad += [] if ok else [f"{name} {mode}"]
    say("q35.prefix_ids", not bad, f"{len(rows)} cases (the start of the ids, the leading system turns' text, shared); bad: {bad}")
    # serve: a second conversation with the system message starts from the snapshot, holding the encoder's ids, as without it
    long_sys = {"role": "system", "content": "You are the assistant of the serve tests. " * 4}
    reqs = [{"messages": [long_sys, {"role": "user", "content": t}], "max_tokens": 8, "thinking_mode": "thinking"} for t in ("one", "two")]
    got = [held_turn(e, r, f"s{i}") for i, r in enumerate(reqs)]
    f = q35_engine()
    f.E.chat.prefix_ids = lambda *a: None  # counter-example: no prefix_ids (as before)
    old = [held_turn(f, r, f"s{i}") for i, r in enumerate(reqs)]
    w = [c.encode_ids(serve.Engine.with_tools(r["messages"], None)[0], "thinking") for r in reqs]
    say("q35.prefix_snapshot", [g[1]["how"] for g in got] == ["fresh, prefix new", "fresh, prefix hit"] and [g[2] for g in got] == w
        and [g[0] for g in got] == [o[0] for o in old], f"{[g[1]['how'] for g in got]}; held = the encoder's ids {[g[2] for g in got] == w}; "
        f"answers as without the snapshot {[g[0] for g in got] == [o[0] for o in old]}")
    caught("q35.no_prefix_ids", [o[1]["how"] for o in old] != ["fresh, prefix new", "fresh, prefix hit"], f"{[o[1]['how'] for o in old]}")
    # the calls of the encoder's own rendering of answers with tool calls, at every length of the text: each is whole
    off = c.official.Qwen4ChatEncoder(None)
    calls = [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris\nnorth", "days": 3, "deep": {"k": [1, 2]}}}},
             {"type": "function", "function": {"name": "search", "arguments": {"q": "x <b>", "n": None, "ok": True}}},
             {"type": "function", "function": {"name": "noop", "arguments": {}}}]
    rows, bad = [], []
    for name, msg in (("one", {"role": "assistant", "content": "Let me check.", "reasoning_content": "need it", "tool_calls": calls[:1]}),
                      ("three", {"role": "assistant", "content": "", "tool_calls": calls}),
                      ("none", {"role": "assistant", "content": "Just text.", "reasoning_content": "r"})):
        text = off.render_string([ask, msg], None)
        text = text[text.rindex("<|im_start|>assistant\n") + len("<|im_start|>assistant\n"):].removesuffix("\n")
        final = e.E.tools.parse(text, "thinking")["tool_calls"]
        want = [(x["function"]["name"], json.dumps(x["function"]["arguments"], ensure_ascii=False)) for x in final]
        ok, last = calls_grow(e.E, text, want, TOOLS)
        rows.append(f"{name}: {len(want)} calls")
        bad += [] if ok and last == want else [name]
    say("q35.calls_grow", not bad, "; ".join(rows) + (f"; bad {bad}" if bad else ""))
    # serve's stream of a scripted answer: each call as soon as it is whole, as the message has it
    msg = {"role": "assistant", "content": "Checking.", "tool_calls": calls[:2]}
    text = off.render_string([ask, msg], None)
    text = text[text.rindex("<|im_start|>assistant\n") + len("<|im_start|>assistant\n"):].removesuffix("<|im_end|>\n")

    n, got, want = calls_streamed(e, FakeTok().encode(text) + [EOS])
    say("q35.stream_deltas", n == 2 and got == want and len(want) == 2, f"{n} calls before the end; the message's {got == want}")
    real, e.E.tools = e.E.tools, type("Whole", (), {"parse": staticmethod(e.E.tools.parse), "stops": e.E.tools.stops})()  # counter-example: read at the end alone
    try:
        n, got, want = calls_streamed(e, FakeTok().encode(text) + [EOS])
    finally:
        e.E.tools = real
    caught("q35.calls_at_the_end", not n, f"{n} calls before the end")


def check_prefix_disk(ckpt):
    """A prefix snapshot kept in the state directory (saved at exit, read at start) serves the same checkpoint again, and not
    another checkpoint of the same model (the same chat format and state layout: two NVFP4 checkpoints of Qwen3.8-Flash-Next)."""
    state = tempfile.mkdtemp(prefix="stbl-test-prefix-disk-")
    other = os.path.join(tempfile.mkdtemp(prefix="stbl-test-prefix-other-"), "other-checkpoint")
    os.symlink(os.path.abspath(ckpt), other)  # the same files at another path: another checkpoint directory
    req = {"messages": [SYS, {"role": "user", "content": "hi"}], "max_tokens": 4}

    def second(path, as_path=None):
        e = make_engine(path)
        e.state_dir = state
        if as_path:
            e.ckpt_path = as_path
        e.prefixes.clear()
        e.load_prefixes()
        r = run(lambda: chat(e, dict(req)))
        return r[1]["how"] if isinstance(r, tuple) else r
    first = make_engine(ckpt)
    first.state_dir = state
    r = run(lambda: chat(first, dict(req)))
    first.save_prefixes()
    saved = sorted(f for f in os.listdir(first.prefix_dir()) if f.endswith(".bin"))
    same, another = second(ckpt), second(other)
    say("prefix_disk.same_checkpoint", isinstance(r, tuple) and r[1]["how"] == "fresh, prefix new" and len(saved) == 1
        and same == "fresh, prefix hit", f"saved {saved}; again: {same!r}")
    say("prefix_disk.other_checkpoint", another == "fresh, prefix new", f"another checkpoint directory: {another!r}")
    caught("prefix_disk.other_as_same", second(other, as_path=first.ckpt_path) == "fresh, prefix hit",
           "the other directory's engine told it is the first checkpoint: the snapshot is taken")


def check_prefix_fp(ckpt):
    """A prefix snapshot belongs to the checkpoint's weights and the engine switches it was made with (session_files.fingerprint):
    another STBL_* switch, or a checkpoint file changed in place, makes a new one; the same again finds it, the engine library at
    another path too."""
    import shutil
    state = tempfile.mkdtemp(prefix="stbl-test-prefix-fp-")
    copy = os.path.join(tempfile.mkdtemp(prefix="stbl-test-prefix-fp-ckpt-"), "ckpt")
    shutil.copytree(ckpt, copy)
    req = {"messages": [SYS, {"role": "user", "content": "hi"}], "max_tokens": 4}

    def once(path, env=None, fp=None):
        old = {k: os.environ.get(k) for k in (env or {})}
        os.environ.update(env or {})
        try:
            e = make_engine(path)
        finally:
            for k, v in old.items():
                os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
        e.state_dir = state
        if fp:
            e.fp = fp
        e.prefixes.clear()
        e.load_prefixes()
        r = run(lambda: chat(e, dict(req)))
        e.save_prefixes()
        return (r[1]["how"] if isinstance(r, tuple) else r), e
    h1, e1 = once(copy)
    h2, e2 = once(copy)
    h3, e3 = once(copy, {"STBL_TEST_SWITCH": "1"})
    h4, _ = once(copy, {"STBL_STATE_DIR": state})  # a variable that does not change a state: the same snapshot
    st = os.stat(os.path.join(copy, "config.json"))
    os.utime(os.path.join(copy, "config.json"), ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # the config written again
    h5, e5 = once(copy)
    own = json.load(open(os.path.join(e1.prefix_dir(), "owner.json")))
    say("prefix_fp.same_again", h1 == "fresh, prefix new" and h2 == "fresh, prefix hit" and h4 == "fresh, prefix hit", f"{h1!r}, {h2!r}, {h4!r}")
    say("prefix_fp.switch", h3 == "fresh, prefix new" and e3.prefix_dir() != e1.prefix_dir(), f"another STBL_* switch: {h3!r}")
    say("prefix_fp.weights", h5 == "fresh, prefix new" and e5.fp != e1.fp, f"config.json rewritten: {h5!r}")
    say("prefix_fp.owner", own.get("model") == os.path.abspath(copy) and own.get("fp") == e1.fp and "config.json" in own.get("weights", {}),
        f"owner.json keys {sorted(own)}")
    h6, _ = once(copy, {"STBL_TEST_SWITCH": "1"}, fp=e5.fp)
    caught("prefix_fp.switch_as_same", h6 == "fresh, prefix hit", "the switch left out of the fingerprint: the other switch's snapshot is taken")
    lib_env = os.environ.pop("STBL_IMG_LIB", None)  # each engine as a new process opens it: the library at a path of its own, no
    try:                                            # STBL_IMG_LIB set (make_engine writes each library in a new directory)
        h7, e7 = once(copy)
        os.environ.pop("STBL_IMG_LIB", None)
        h8, e8 = once(copy)
    finally:
        os.environ.pop("STBL_IMG_LIB", None)
        if lib_env is not None:
            os.environ["STBL_IMG_LIB"] = lib_env
    say("prefix_fp.library_path", h8 == "fresh, prefix hit" and e7.fp == e8.fp,
        f"the engine library at another path: {h7!r}, then {h8!r}; switches {sorted(e8.fp_detail['switches'])}")


def check_prune(ckpt):
    """At start the prefix snapshots another engine build of this model and fingerprint saved are removed, with one line; another
    model's, another fingerprint's and the layout before owner.json are kept; with --keep-old-prefixes all are kept, with one line."""
    import session_files
    from unittest import mock

    import serve
    state = tempfile.mkdtemp(prefix="stbl-test-prune-")
    other = os.path.join(tempfile.mkdtemp(prefix="stbl-test-prune-other-"), "other-checkpoint")
    os.symlink(os.path.abspath(ckpt), other)
    req = {"messages": [SYS, {"role": "user", "content": "hi"}], "max_tokens": 4}

    def saved(path, lib=None, fp=None):
        e = make_engine(path)
        e.state_dir = state
        if lib:
            e.lib_md5 = lib
        if fp:
            e.fp = fp
        run(lambda: chat(e, dict(req)))
        e.save_prefixes()
        return e, os.path.basename(e.prefix_dir())
    cur, d_cur = saved(ckpt)
    _, d_old = saved(ckpt, lib="1" * 32)
    _, d_other = saved(other, lib="1" * 32)
    _, d_fp = saved(ckpt, lib="1" * 32, fp="2" * 64)
    legacy = os.path.join(state, "prefixes", "3" * 12)
    os.makedirs(legacy)
    open(os.path.join(legacy, "x.bin"), "wb").write(b"x")
    root = os.path.join(state, "prefixes")
    keep = make_engine(ckpt)
    keep.state_dir, keep.keep_old_prefixes = state, True
    lines = []
    with mock.patch.object(serve, "log", lambda msg: lines.append(msg)):
        keep.load_prefixes()
    kept_all = sorted(os.listdir(root))
    said = [x for x in lines if "--keep-old-prefixes" in x]
    say("prune.keep_flag", d_old in kept_all and len(kept_all) == 5 and len(said) == 1 and said[0].startswith("kept 1 prefix snapshot that another")
        and root in said[0], f"--keep-old-prefixes: {kept_all}; {said}")
    new = make_engine(ckpt)
    new.state_dir = state
    new.prefixes.clear()
    lines = []
    with mock.patch.object(serve, "log", lambda msg: lines.append(msg)):
        new.load_prefixes()
    left = sorted(os.listdir(root))
    said = [x for x in lines if "--keep-old-prefixes" in x]
    say("prune.default_line", len(said) == 1 and said[0].startswith("removed 1 prefix snapshot that another engine build of this model saved")
        and root in said[0], f"{said}")
    say("prune.old_build", d_old not in left and sorted([d_cur, d_other, d_fp, "3" * 12]) == left and len(new.prefixes) == 1,
        f"left {left}, {len(new.prefixes)} snapshot read")
    own = os.path.join(root, d_other, "owner.json")
    j = json.load(open(own))
    j["model"] = os.path.abspath(ckpt)
    json.dump(j, open(own, "w"))
    gone = session_files.prune_prefixes(root, os.path.abspath(ckpt), cur.fp, cur.lib_md5)
    caught("prune.owner_decides", gone == [d_other], f"a directory whose owner.json names this model: removed {gone}")


def check_spill(ckpt):
    """--session-disk-gib: a session past the memory budget goes to disk and the conversation goes on from it as if it had stayed
    (the same ids as a server with room for both); past the disk budget, or with its file gone, it is fed again, the output the same."""
    import session_files
    from unittest import mock

    import serve
    m1 = [SYS, {"role": "user", "content": "first conversation, first question about the weather"}]
    o1 = [SYS, {"role": "user", "content": "second conversation, a different question entirely"}]

    def go(budget_gib, disk=None, lose=False):
        e = make_engine(ckpt, budget_gib=budget_gib)
        if disk is not None:
            e.store.spill = session_files.Spill(os.path.join(tempfile.mkdtemp(prefix="stbl-test-spill-"), "sessions"), disk)
        r1 = e.chat({"messages": m1, "max_tokens": 24}, "c1", None)
        m2 = m1 + [{"role": "assistant", "content": e.tok.decode(r1[0])}, {"role": "user", "content": "and the second question"}]
        e.chat({"messages": o1, "max_tokens": 24}, "c2", None)
        s = e.store.get("c1")
        spilled = bool(s and s.disk)
        if lose and spilled:
            os.remove(s.disk[0])
        r2 = e.chat({"messages": m2, "max_tokens": 24}, "c1", None)
        return r2[0], r2[1]["how"], spilled, e
    want, how_ref, _, _ = go(0.5)
    tiny = 1500 / 2**30  # room for one conversation's state
    got, how, spilled, e = go(tiny, disk=1 << 20)
    files, c2 = sorted(os.listdir(e.store.spill.dir)), e.store.get("c2")  # c1's removed, its state read back; c2's two written before
    say("spill.resumed", spilled and how == "resumed" and got == want and e.store.spill.counts["spill_loads"] == 1 and len(files) == 2
        and c2.disk and c2.ckpt_disk and e.store.spill.used == c2.disk[1] + c2.ckpt_disk[1],
        f"spilled {spilled}, then {how!r} (with room: {how_ref!r}), ids equal {got == want}, counts {e.store.spill.counts}, files {files}")
    got2, how2, sp2, e2 = go(tiny, disk=16)
    say("spill.past_disk_budget", sp2 is False and how2 != "resumed" and got2 == want and e2.store.spill.used == 0,
        f"disk budget 16 B: {how2!r}, ids equal {got2 == want}, on disk {e2.store.spill.used} B")
    got3, how3, sp3, e3 = go(tiny, disk=1 << 20, lose=True)
    say("spill.file_gone", sp3 and got3 == want and e3.store.spill.counts["spill_lost"] == 1, f"{how3!r}, ids equal {got3 == want}, {e3.store.spill.counts}")
    got4, how4, _, _ = go(tiny)
    caught("spill.without", how4 != "resumed", f"without --session-disk-gib the conversation was dropped: {how4!r}")
    root = os.path.join(tempfile.mkdtemp(prefix="stbl-test-spill-gone-"), "sessions")
    os.makedirs(os.path.join(root, "999999999"))  # (a process id no process has)
    open(os.path.join(root, "999999999", "1.state"), "wb").write(b"x" * 3000)
    sp = session_files.Spill(root, 1 << 20)
    say("spill.cleared", sp.cleared == [1, 3000] and not os.path.exists(os.path.join(root, "999999999")) and serve.size_text(3000) == "3 KiB",
        f"a gone process's states removed at start: {sp.cleared}, said as {serve.size_text(3000)}")
    lines = []
    with mock.patch.object(serve, "log", lambda msg: lines.append(msg)):
        dflt = [serve.session_disk(None, 1), serve.session_disk(None, 4), serve.session_disk(0.0, 1), serve.session_disk(2.0, 4)]
    say("spill.default", dflt[0] == (16.0, None) and dflt[1] == (0.0, None) and dflt[2] == (0.0, None) and dflt[3][1] is not None
        and len(lines) == 1 and "--parallel N" in lines[0], f"unset: {dflt[0]}, unset with --parallel 4: {dflt[1]} ({lines}), 0: {dflt[2]}, 2 with --parallel 4: {dflt[3]}")


def check_no_fast_prefill(ckpt):
    """STBL_PF_FAST (--prefill fast) on a model whose model.json does not set "fast_prefill": off, with one line, before stbl_open, from
    serve and from run.py, and its STBL_PF_PARTS with it; on the models here, and without it, the environment is left as it is."""
    import io
    from unittest import mock

    import run as R
    import serve
    M = serve.model_registry.MODELS
    K = ("STBL_PF_FAST", "STBL_PF_PARTS", "STBL_PF_FAST_GIB")
    root = tempfile.mkdtemp(prefix="stbl-test-no-fast-")

    def after(fn, **env):  # -> (STBL_PF_FAST, STBL_PF_PARTS, STBL_PF_FAST_GIB) after fn, its lines on it
        with mock.patch.dict(os.environ, env), contextlib.redirect_stderr(io.StringIO()) as err:
            for k in set(K) - set(env):
                os.environ.pop(k, None)
            r = fn()
            return tuple(os.environ.get(k) for k in K) if r is None else r, [x for x in err.getvalue().splitlines() if "fast prefill" in x]
    same = []
    for t in M:
        os.makedirs(os.path.join(root, t))
        with open(os.path.join(root, t, "config.json"), "w") as f:
            json.dump({"model_type": t}, f)
        for env in ({}, {"STBL_PF_FAST": "0"}, {"STBL_PF_FAST": "12", "STBL_PF_PARTS": "al", "STBL_PF_FAST_GIB": "1"}):
            r = after(lambda: R.use_fast_prefill(os.path.join(root, t)), **env)
            if r != (tuple(env.get(k) for k in K), []):
                same.append((t, env, r))
    say("no_fast_prefill.the_models_here", not same, f"{len(M)} models, STBL_PF_FAST not set, 0 and 12: left as they are {same[:2]}")
    seen, keep = [], {c: c.stbl_open for c in (FakeLib, RunLib)}  # (RunLib: run.py's)
    for c, real in keep.items():
        c.stbl_open = lambda self, *a, real=real: seen.append(tuple(os.environ.get(k) for k in K[:2])) or real(self, *a)
    v = M["qwen4_exp"]
    had = v.pop("fast_prefill")
    try:
        def opened(fn):
            def go():
                seen.clear()
                fn()
                return seen[0]
            return go

        def server():
            serve.set_prefill("fast", ckpt)
            make_engine(ckpt)

        def by_run():  # (run_py clears the STBL_* it finds: set once its main has started)
            with mock.patch.object(R, "use_model", lambda p, real=R.use_model: (os.environ.update(on), real(p))[1]):
                run_py(ckpt, "abc", 2, 9)
        on = {"STBL_PF_FAST": "3", "STBL_PF_PARTS": "al"}
        got = {"serve --prefill fast": after(opened(server)), "serve, STBL_PF_FAST=3": after(opened(lambda: make_engine(ckpt)), **on),
               "run.py": after(opened(by_run))}
        quiet = after(opened(lambda: make_engine(ckpt)))
        exact = after(opened(lambda: make_engine(ckpt)), STBL_PF_FAST="0")
    finally:
        v["fast_prefill"] = had
        for c, real in keep.items():
            c.stbl_open = real
    say("no_fast_prefill.off_before_open", all(e == ("0", None) and len(x) == 1 for e, x in got.values()), f"{got}")
    say("no_fast_prefill.not_asked_for", quiet == ((None, None), []) and exact == (("0", None), []), f"{quiet} {exact}")


def check_prefill_mode(ckpt):
    """--prefill's STBL_PF_FAST by model: fast is 12 on DeepSeek-V4.1 and 2 on every other model and with a second machine, exact is 0,
    and without --prefill the environment's stays. STBL_PF_FAST_GIB is 0.05 with that 12, unless it is set, and left alone otherwise."""
    from unittest import mock

    import model_registry
    import serve
    root = tempfile.mkdtemp(prefix="stbl-test-prefill-")

    def got(choice, t, fn=serve.set_prefill, key="STBL_PF_FAST", **env):
        d = os.path.join(root, t)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"model_type": t}, f)
        with mock.patch.dict(os.environ, env):
            for k in {"STBL_PF_FAST", "STBL_PF_FAST_GIB", "STBL_CLUSTER_WORKER"} - set(env):
                os.environ.pop(k, None)
            fn(choice, d)
            return os.environ.get(key)
    ds, others = "deepseek_v41", sorted(set(model_registry.MODELS) - {"deepseek_v41"})
    fast = {t: got("fast", t) for t in [ds, *others]}
    say("prefill_mode.fast", fast == {ds: "12", **{t: "2" for t in others}} and len(others) > 1, f"{fast}")
    two = got("fast", ds, STBL_CLUSTER_WORKER="worker:18700")
    say("prefill_mode.two_machines", two == "2", f"{two}")
    ex = {t: got("exact", t, STBL_PF_FAST="10") for t in [ds, *others]}
    say("prefill_mode.exact", set(ex.values()) == {"0"}, f"{ex}")
    env = [got(None, ds), got(None, ds, STBL_PF_FAST="10"), got("fast", ds, STBL_PF_FAST="3")]
    say("prefill_mode.environment", env == [None, "10", "12"], f"not set, 10, and 3 with --prefill fast: {env}")

    def one_for_all(choice, d):
        os.environ["STBL_PF_FAST"] = "12" if choice == "fast" else "0"
    caught("prefill_mode.one_for_all", got("fast", others[0], one_for_all) != "2" and got("fast", ds, one_for_all, STBL_CLUSTER_WORKER="h:1") != "2")

    def arena(choice, t, fn=serve.set_prefill, **env):
        return got(choice, t, fn, "STBL_PF_FAST_GIB", **env)

    def alone(fn=serve.set_prefill):  # where it is not --prefill fast on DeepSeek-V4.1 on one machine
        return {"another model": {arena("fast", t, fn) for t in others}, "two machines": {arena("fast", ds, fn, STBL_CLUSTER_WORKER="h:1")},
                "exact": {arena("exact", t, fn) for t in [ds, *others]}, "no --prefill": {arena(None, ds, fn), arena(None, ds, fn, STBL_PF_FAST="12")}}

    def without(choice, d):
        with mock.patch.dict(os.environ, {"STBL_PF_FAST_GIB": "x"}):
            serve.set_prefill(choice, d)

    def over(choice, d):
        serve.set_prefill(choice, d)
        os.environ["STBL_PF_FAST_GIB"] = "0.05"
    small = arena("fast", ds)
    say("prefill_mode.arena", small == "0.05", f"{small}")
    caught("prefill_mode.arena_left", arena("fast", ds, without) is None, "not set: the engine's 2 GiB")
    given = [arena("fast", ds, STBL_PF_FAST_GIB=x) for x in ("2", "0.65", "")]
    say("prefill_mode.arena_given", given == ["2", "0.65", ""], f"set to 2, 0.65 and nothing: {given}")
    caught("prefill_mode.arena_given_lost", arena("fast", ds, over, STBL_PF_FAST_GIB="2") == "0.05")
    left = alone()
    say("prefill_mode.arena_alone", all(v == {None} for v in left.values()), f"{left}")
    left = alone(over)
    caught("prefill_mode.arena_for_all", all(v == {"0.05"} for v in left.values()), f"{left}")


def check_prefill_start(ckpt):
    """serve.main() has --prefill's STBL_PF_FAST in the process's environment, where the engine reads it, when it opens the engine: by
    the model given with --model, and by the one a prepare() finds in the loading thread. Each start is a process of its own, its
    engine a stand-in that prints what it finds and exits."""
    import subprocess

    import model_registry
    root = tempfile.mkdtemp(prefix="stbl-test-start-")
    dirs = {t: os.path.join(root, t) for t in ("deepseek_v41", "qwen4_moe")}
    for t, d in dirs.items():
        for name in model_registry.MODELS[t].get("files", []):  # (that they are there is all that is looked at)
            os.makedirs(os.path.dirname(os.path.join(d, name)), exist_ok=True)
            open(os.path.join(d, name), "w").close()
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"model_type": t}, f)
    code = """if True:
        import os, sys
        here, found, unset = sys.argv[1:4]
        sys.path.insert(0, here)
        import backends, run, serve
        backends.choose = lambda *a: "lib"
        backends.SYSTEM = "Linux"  # the stand-in is a CUDA library: on macOS it would count as Metal's, which refuses --prefill fast
        run.check_lib = run.noswap = run.raise_memlock = lambda *a: None
        serve.tokenizer_bounds = lambda d: (0, 1.0, True)
        if unset:
            serve.set_prefill = lambda *a: None
        class Engine:
            def __init__(self, a):
                v = run.c_env("STBL_PF_FAST")
                print("opened with", v and v.decode(), flush=True)
                os._exit(0)
        serve.Engine = Engine
        sys.argv = ["serve", "--port", "0", *sys.argv[4:]]
        serve.main((lambda: found) if found else None)
    """

    def start(t, *args, prepare=False, unset="", **env):
        e = {k: v for k, v in os.environ.items() if k not in ("STBL_PF_FAST", "STBL_CLUSTER_WORKER")}
        r = subprocess.run([sys.executable, "-c", code, os.path.dirname(os.path.abspath(__file__)), dirs[t] if prepare else "", unset,
                            *([] if prepare else ["--model", dirs[t]]), "--state-dir", root, *args], capture_output=True, text=True, timeout=120, env={**e, **env})
        return r.stdout.strip().removeprefix("opened with ") if r.returncode == 0 else r.stderr[-300:]
    ds, moe = dirs
    got = {"fast": start(ds, "--prefill", "fast"), "fast, another model": start(moe, "--prefill", "fast"), "fast, found by prepare": start(ds, "--prefill", "fast", prepare=True),
           "exact": start(ds, "--prefill", "exact", STBL_PF_FAST="10"), "not given": start(ds), "not given, 10 in the environment": start(ds, STBL_PF_FAST="10")}
    say("prefill_start.engine_sees", list(got.values()) == ["12", "2", "12", "0", "None", "10"], f"STBL_PF_FAST when the engine opens: {got}")
    v = start(ds, "--prefill", "fast", unset="1")
    caught("prefill_start.not_set", v == "None", f"main() without set_prefill: {v}")


def check_spill_switch(ckpt):
    """Conversations longer than the memory budget, switched between (serve --session-disk-gib): the one left is on disk, its
    checkpoint and its state one after the other, before the other one is read back: never two saved states in memory at once;
    the one that comes back goes on from its state or from its checkpoint, the ids those of the whole prompt fed."""
    import weakref
    from unittest import mock

    import serve
    import session_files
    user = lambda t: {"role": "user", "content": t}  # noqa: E731

    class Talk:
        """An engine with the budgets given (bytes), and the most saved states alive at once."""

        def __init__(self, budget=64, disk=1 << 20):
            e = self.e = make_engine(ckpt, budget_gib=budget / 2**30, prefix_min=10**6)
            self.spill = e.store.spill = session_files.Spill(os.path.join(tempfile.mkdtemp(prefix="stbl-test-switch-"), "sessions"), disk)
            self.live, self.most, self.msgs = [], 0, {}
            save, read = e.save_state, np.fromfile
            e.save_state = lambda *a: self.seen(save(*a))
            self.read = lambda *a, **k: self.seen(read(*a, **k))

        def seen(self, buf):
            self.live = [r for r in self.live if r() is not None] + [weakref.ref(buf)]
            self.most = max(self.most, len(self.live))
            return buf

        def say(self, sid, msg, text=None, back=("content",)):
            """One turn of sid in thinking mode, answered text (None: the model's own answer); back: what the client sends back of the
            answer. (stats, whether the ids are those of the whole prompt fed to a new engine)"""
            m = self.msgs.get(sid, [SYS]) + [msg]
            req = {"messages": m, "max_tokens": 200 if text else 24, "thinking_mode": "thinking", "tools": TOOLS}
            script(self.e, text)
            with mock.patch.object(np, "fromfile", self.read):
                o, st = self.e.chat(dict(req), sid, None)
            script(self.e, None)
            a = self.e.parse(o, "thinking", TOOLS)
            self.msgs[sid] = m + [{"role": "assistant", **{k: a[k] for k in back if a.get(k)}}]
            return st, text is not None or o == fresh_ids(ckpt, req)

        def files(self):
            return sorted(os.listdir(self.spill.dir))

    def there_and_back(t, rounds=2):
        hows = []
        for sid in "ab":
            t.say(sid, user(f"a long question of {sid} " * 8), "hmm\n</think>\n\nAn answer.")
        for i in range(rounds):
            for sid in "ab":
                st, same = t.say(sid, user(f"question {i}"))
                n = len(t.e.tok.encode(t.e.enc(t.e.with_tools(t.msgs[sid][:-1], TOOLS)[0], "thinking")))
                hows.append((st["how"], same, st["prefill_tokens"] < 120 < n and st["cached_tokens"] + st["prefill_tokens"] == n))
        return hows
    t = Talk()
    hows = there_and_back(t)
    say("switch.one_copy", t.most == 1 and all(h == ("resumed at checkpoint", True, True) for h in hows) and len(t.files()) == 2,
        f"two conversations past the budget, there and back twice: at most {t.most} saved states in memory, {hows[0]}, on disk {len(t.files())} files")
    t = Talk(budget=9000)  # room for one of a conversation's two, not for both: neither stays
    there_and_back(t, 1)
    size = t.e.store.get("a").disk[1]
    say("switch.one_of_two_fits", size < 9000 < 2 * size and t.most == 1 and len(t.files()) == 2 and t.e.store.get("a").ckpt_disk, f"a state of {size} bytes, budget 9000: at most {t.most} in memory, {len(t.files())} files")
    t = Talk(budget=9000)
    left, park = [None], t.e.park  # (the one being left)
    t.e.park = lambda *to: (left.__setitem__(0, t.e.cur), park(*to), left.__setitem__(0, None))
    t.e.store.to_disk = lambda old, keep, room, real=t.e.store.to_disk: 0 if old.state is not None and old is left[0] else real(old, keep, room)
    there_and_back(t, 1)
    caught("switch.state_stays", t.most == 2, f"the state that fits kept in memory: {t.most} at once")
    t = Talk()
    real = t.e.store.trim
    t.e.store.trim = lambda keep, room=None: 0 if room is not None else real(keep)  # only after the other one is loaded
    there_and_back(t)
    caught("switch.trim_after_load", t.most == 3, f"the one left let go of after the other is loaded: {t.most} saved states at once")

    def new_one(t):  # a new conversation, and one started anew under its id
        for sid, text in (("a", "a long question "), ("b", "something else "), ("a", "a long question ")):
            t.msgs.pop(sid, None)
            t.say(sid, user(text * 20))
        return t.most
    n = new_one(Talk())
    say("switch.new_one_copy", n == 1, f"left for a new conversation: at most {n} saved states in memory")
    t = Talk()
    park = t.e.park

    def late(to=None, at_checkpoint=False):  # counter-example: room is made only when the new one is there
        spill, t.e.store.spill = t.e.store.spill, None if to is None else t.e.store.spill
        try:
            park(to, at_checkpoint)
        finally:
            t.e.store.spill = spill
    t.e.park = late
    n = new_one(t)
    caught("switch.new_one_late", n == 2, f"{n} saved states at once")

    call = "hmm\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nIrvine\n</parameter>\n</function>\n</tool_call>"
    def tool_back(t):
        t.say("a", user("the weather? " * 20), call, ("reasoning_content", "content", "tool_calls"))
        t.say("b", user("something else"))
        n = len(t.files())
        return n, *t.say("a", {"role": "tool", "tool_call_id": t.msgs["a"][-1]["tool_calls"][0]["id"], "content": "20 C"})
    t = Talk()
    n, st, same = tool_back(t)
    say("switch.tool_result", n == 2 and st["how"] == "resumed" and same and st["prefill_tokens"] < 80 and t.e.store.get("a").disk is None
        and t.e.store.get("a").ckpt_disk is None and len(t.files()) == 2 and t.spill.used == sum(os.path.getsize(os.path.join(t.spill.dir, f)) for f in t.files()),
        f"{n} files, a tool result: {st['how']!r}, fed {st['prefill_tokens']}, then {len(t.files())} files (the other conversation's)")

    def plain_back(t, lose=lambda t: None):
        t.say("a", user("a long question " * 20))
        t.say("b", user("something else"))
        lose(t)
        return t.say("a", user("and then?"))
    t = Talk()
    st, same = plain_back(t, lambda t: t.spill.forget(t.e.store.get("a"), ("ckpt_disk",)))
    caught("switch.without_checkpoint", st["how"].startswith("fresh") and same, f"no checkpoint on disk, a plain question: {st['how']!r}")

    t = Talk()
    for i in range(10):
        t.say("a", user(f"question {i} " * 9))
    say("switch.same_conversation", t.spill.counts["spilled"] == 0 and not t.files() and t.most == 1, f"ten turns of one conversation: {t.spill.counts}, {t.files()}")
    t.say("b", user("something else"))
    caught("switch.leaving_writes", t.spill.counts["spilled"] == 2, f"then another one: {t.spill.counts}")
    t = Talk(budget=1 << 20)
    hows = there_and_back(t)
    say("switch.within_budget", t.spill.counts["spilled"] == 0 and all(h[:2] == ("resumed at checkpoint", True) for h in hows), f"room for both: {t.spill.counts}, {hows[0]}")
    t = Talk(budget=1 << 20)
    t.e.store.budget = 64
    there_and_back(t)
    caught("switch.past_budget", t.spill.counts["spilled"] > 0, f"no room: {t.spill.counts}")

    t = Talk()  # the disk's room: checkpoints go first, then the least recently used conversation
    t.say("a", user("a long question " * 20))
    t.say("b", user("another long question " * 20))
    a = t.e.store.get("a")
    t.spill.budget = t.spill.used + t.e.lib.stbl_state_size(t.e.m) // 2  # a's two, and not one more
    t.say("c", user("a third"))
    b = t.e.store.get("b")
    first = (a.ckpt_disk, bool(a.disk), b.ckpt_disk, bool(b.disk), t.spill.used <= t.spill.budget)
    t.spill.budget = t.spill.used
    t.say("d", user("a fourth"))
    say("switch.disk_full", first == (None, True, None, True, True) and t.e.store.get("a") is None and t.e.store.get("b") is b and t.e.store.get("c").disk
        and t.spill.used <= t.spill.budget and len(t.files()) == 2, f"a's checkpoint, a's state, b's checkpoint, b's state, within the room: {first}; then a dropped, {len(t.files())} files")
    t = Talk(disk=1 << 20)
    plain_back(t)
    caught("switch.disk_not_full", len(t.files()) == 2 and t.e.store.get("b").ckpt_disk is not None, f"with room the checkpoint is kept: {t.files()}")

    def full(*a):
        raise OSError(28, "No space left on device")
    t = Talk()
    with mock.patch.object(os, "fsync", full):
        st, same = plain_back(t)
    say("switch.write_fails", st["how"].startswith("fresh") and same and not t.files() and t.spill.used == 0, f"{st['how']!r}, ids equal {same}, files {t.files()}, counted {t.spill.used}")
    t = Talk()
    with mock.patch.object(os, "fsync", full), mock.patch.object(session_files.Spill, "put", lambda self, buf: full()):
        caught("switch.write_raises", "No space" in str(run(lambda: plain_back(t))), "an error of the drive not caught reaches the request")
    gone = lambda t: os.remove(t.e.store.get("a").ckpt_disk[0])  # noqa: E731
    t = Talk()
    st, same = plain_back(t, gone)
    say("switch.checkpoint_gone", same and st["cached_tokens"] == 0 and t.spill.counts["spill_lost"] == 1 and t.e.store.get("a").disk is None and len(t.files()) == 2,
        f"its file removed: cached {st['cached_tokens']}, ids equal {same}, {t.spill.counts}")
    t = Talk()
    with mock.patch.object(session_files.Spill, "take", lambda self, sess, at=False: np.fromfile(sess.ckpt_disk[0], np.uint8)):
        caught("switch.gone_not_looked_at", "No such file" in str(run(lambda: plain_back(t, gone))), "read without a look whether it is there: an error")

    def failed_save(t):
        """Saving a's state fails once, its checkpoint written already; a goes on from its checkpoint, is left again and comes back:
        (the error, files after it, files at the end, whether they are a's two, whether a came back both times)"""
        t.say("a", user("the weather? " * 20), call, ("reasoning_content", "content", "tool_calls"))
        save = t.e.save_state

        def once():
            t.e.save_state = save
            raise RuntimeError("stbl: state not saved")
        t.e.save_state = once
        err = str(run(lambda: t.say("b", user("something else"))))
        after = len(t.files())
        st, same = t.say("a", {"role": "tool", "tool_call_id": t.msgs["a"][-1]["tool_calls"][0]["id"], "content": "20 C"})
        first = st["how"] == "resumed at checkpoint" and same
        t.say("b", user("something else"))
        n, a = t.files(), t.e.store.get("a")
        kept = len(n) == 2 and t.spill.used == sum(os.path.getsize(os.path.join(t.spill.dir, f)) for f in n) == a.disk[1] + a.ckpt_disk[1]
        at = len(a.ckpt_ids)
        st, same = t.say("a", user("and now?"))
        return err, after, n, kept, first and st["how"] == "resumed at checkpoint" and st["cached_tokens"] == at and same
    t = Talk()
    err, after, n, kept, back = failed_save(t)
    say("switch.save_fails", "not saved" in err and after == 1 and kept and back, f"{err!r}, {after} file; left again: {n}, counted {kept}; back from its checkpoint {back}")
    t = Talk()
    t.e.lose = lambda sess: t.e.drop(sess.sid)  # counter-example: its checkpoint's file goes with it
    _, after, _, _, back = failed_save(t)
    caught("switch.save_fails_file_lost", after == 0 and not back, f"{after} files; back from its checkpoint {back}")

    for both in (True, False):
        t = Talk()
        t.say("a", user("a long question " * 20))
        t.say("b", user("something else"))
        n, real = len(t.files()), t.spill.forget
        if not both:
            t.spill.forget = lambda sess: real(sess, ("disk",))
        t.e.drop("a")
        ok = n == 2 and not t.files() and t.spill.used == 0
        (say if both else caught)("switch.dropped" if both else "switch.dropped_state_only", ok is both, f"{n} files, dropped: {t.files()}, counted {t.spill.used}")
    root = os.path.join(tempfile.mkdtemp(prefix="stbl-test-switch-gone-"), "sessions")
    t = Talk()
    t.say("a", user("a long question " * 20))
    t.say("b", user("something else"))
    os.makedirs(root)
    os.rename(t.spill.dir, os.path.join(root, "999999999"))  # (a process id no process has)
    n = len(os.listdir(os.path.join(root, "999999999")))
    sp = session_files.Spill(root, 1 << 20)
    say("switch.restart", n == 2 and sp.cleared[0] == 2 and os.listdir(root) == [str(os.getpid())] and not os.listdir(sp.dir), f"{n} files of a gone process, at start {sp.cleared} removed")
    os.makedirs(os.path.join(root, str(os.getppid())))
    open(os.path.join(root, str(os.getppid()), "1.state"), "wb").write(b"x")
    session_files.Spill(root, 1 << 20)
    caught("switch.restart_running", os.path.exists(os.path.join(root, str(os.getppid()), "1.state")), "a running process's files stay")


def check_ckpt_room(ckpt):
    """A conversation's next checkpoint goes into the memory of its last one (Engine.save_state's sess): the same bytes as in new
    memory, whatever the length before; the memory is given back with the checkpoint, never written while another holds it, and what
    was read from a file is not written over. Counter-examples: save_state with one thing changed."""
    import inspect
    import textwrap
    import weakref
    from unittest import mock

    import serve
    import session_files

    def changed(*pairs, of="save_state"):
        src = inspect.getsource(getattr(serve.Engine, of))
        for a, b in pairs:
            assert src.count(a) == 1, a
            src = src.replace(a, b)
        names = dict(vars(serve))
        exec(textwrap.dedent(src), names)
        return mock.patch.object(serve.Engine, of, names[of])

    def at(e, n):
        """The engine at a sequence of n tokens."""
        e.lib.stbl_reset(e.m)
        e.prefill([BASE + 32 + (7 * i + n) % 90 for i in range(n)])
    head = 16  # FakeLib's state: 16 bytes and 4 a token
    size = lambda n: head + 4 * n  # noqa: E731
    lens = (100, 101, 204, 205, 300, 398, 320, 200, 398, 100)

    def walk(lens=lens):
        """One conversation's checkpoints at these lengths: (each the bytes of a state in new memory, its nbytes the state's), which
        went into the last one's block, the most bytes held past a checkpoint's own."""
        e, s, last, same, reused, held = make_engine(ckpt), serve.Session("a"), None, True, [], 0
        for n in lens:
            at(e, n)
            want = e.save_state()
            s.ckpt = e.save_state(s)
            same = same and s.ckpt.nbytes == size(n) and s.ckpt.tobytes() == want.tobytes() and want.base is None
            b = weakref.ref(s.ckpt if s.ckpt.base is None else s.ckpt.base)
            reused.append(last is not None and last() is b())
            wrote = max(size(n), wrote) if reused[-1] else size(n)
            last, held = b, max(held, wrote / size(n))
        return same, reused, held
    want, block = [], 0  # a block takes the states of half its size to its size
    for n in lens:
        want.append(size(n) <= block <= 2 * size(n))
        block = block if want[-1] else 2 * size(n)
    same, reused, held = walk()
    say("ckpt_room.same_bytes", same and reused == want and held <= 2, f"lengths {lens}: each the bytes of one in new memory {same}, in the last one's block {reused}, at most {held:.2f} times its size held")
    say("ckpt_room.longer_shorter_double", want == [False, True, True, False, True, True, True, False, True, False], want)
    for name, a, b in (("whole_block", "else room[:n]", "else room"), ("longer_than_the_block", "not n <= room.nbytes <= 2 * n", "not room.nbytes <= 2 * n"),
                       ("no_look_at_shorter", "not n <= room.nbytes <= 2 * n", "not n <= room.nbytes"), ("always_new", "None if sess.ckpt_shared else getattr(sess.ckpt, \"base\", None)", "None")):
        with changed((a, b), ("buf.ctypes.data, n))", "buf.ctypes.data, buf.nbytes))")):  # (the library refuses a block too small for it)
            r = run(walk)
        caught("ckpt_room." + name, isinstance(r, str) or not (r[0] and r[1] == want and r[2] <= 2), r if isinstance(r, str) else f"bytes {r[0]}, reused {r[1]}, held {r[2]:.2f}")

    def two(n1, n2, shared=None):
        """A checkpoint at n1 tokens, then one at n2: the engine, the session, a weak reference to the first's block."""
        e, s = make_engine(ckpt), serve.Session("a")
        e.store.put(s)
        at(e, n1)
        s.ckpt, s.ckpt_ids = e.save_state(s), array_i(range(n1))
        first = weakref.ref(s.ckpt.base)
        if shared:
            shared(e, s)
        at(e, n2)
        return e, s, first

    # the last one's memory: gone before a longer one's is taken
    def grown():
        e, s, first = two(100, 400)
        real, seen = np.empty, []
        with mock.patch.object(np, "empty", lambda *a, **k: (seen.append(first() is not None), real(*a, **k))[1]):
            s.ckpt = e.save_state(s)
        return seen
    r = grown()
    say("ckpt_room.never_both", r == [False], f"the last one's block still there as the next is taken: {r}")
    with changed(("            room = None  # gone before the new one is taken\n", "")):
        r = grown()
    caught("ckpt_room.both_at_once", r == [True], r)

    # no room for twice the size: one of its size, not written over
    def tight(n2):
        real = np.empty

        def small(n, *a, **k):
            if n > size(100):
                raise MemoryError()
            return real(n, *a, **k)
        e, s, _ = two(100, 100)
        with mock.patch.object(np, "empty", small):
            s.ckpt = None
            s.ckpt = e.save_state(s)
        held = s.ckpt
        before = held.tobytes()
        at(e, n2)
        want = e.save_state()
        s.ckpt = e.save_state(s)
        return held.nbytes == size(100) and held.base is None and held.tobytes() == before and s.ckpt.tobytes() == want.tobytes()
    r = run(lambda: tight(90))
    say("ckpt_room.not_twice", r is True, f"no memory for twice its size: just its size {r}")
    with changed(("            except MemoryError:\n                pass\n", "            finally:\n                pass\n")):
        r = run(lambda: tight(90))
    caught("ckpt_room.not_twice_fails", r is not True, r)

    # a checkpoint read from a file (from disk, from /slots) is not written over
    def from_file():
        e, s, _ = two(100, 90)
        path = os.path.join(e.state_dir, "x.state")
        os.makedirs(e.state_dir, exist_ok=True)
        s.ckpt.tofile(path)
        s.ckpt = held = np.fromfile(path, np.uint8)
        before = held.tobytes()
        s.ckpt = e.save_state(s)
        return held.tobytes() == before
    r = from_file()
    say("ckpt_room.from_file", r is True, r)
    with changed(('getattr(sess.ckpt, "base", None), None, False', '(sess.ckpt if getattr(sess.ckpt, "base", None) is None else sess.ckpt.base), None, False')):
        r = from_file()
    caught("ckpt_room.from_file_written", r is False, r)

    # lose(): the old Session and the one kept under its id hold one checkpoint: neither writes over the other's
    def lost(writer):
        e, s, _ = two(100, 120, lambda e, s: e.lose(s))
        kept = e.store.get("a")
        assert kept is not s and kept.ckpt is s.ckpt
        w, other = (s, kept) if writer == "old" else (kept, s)
        before = other.ckpt.tobytes()
        w.ckpt = e.save_state(w)
        ok = other.ckpt.tobytes() == before
        b = weakref.ref(w.ckpt.base)
        at(e, 121)
        w.ckpt = e.save_state(w)
        return ok, w.ckpt.base is b()  # (and from then on its own is its own)
    r = [lost("old"), lost("kept")]
    say("ckpt_room.lost", r == [(True, True)] * 2, f"written by the old one, by the one kept: the other's bytes unchanged, then its own block: {r}")
    with changed(("None if sess.ckpt_shared else ", "")):
        r = [lost("old"), lost("kept")]
    caught("ckpt_room.lost_written", r == [(False, True)] * 2, r)

    # a save that fails: no checkpoint, its block given back, the next save as any
    def fails():
        e, s, first = two(100, 120)
        with mock.patch.object(e.lib, "stbl_state_save", lambda *a: (ctypes.memset(a[1], 0, 50), e.fake._fail("copy failed"))[1]):
            err = run(lambda: e.save_state(s))
        none, gone = s.ckpt is None, first() is None
        s.ckpt = e.save_state(s)
        return err, none, gone, s.ckpt.tobytes() == e.save_state().tobytes()
    r = fails()
    say("ckpt_room.save_fails", r == ("RuntimeError: stbl: copy failed", True, True, True), r)
    with changed(("room, sess.ckpt, sess.ckpt_shared = ", "room, _, sess.ckpt_shared = ")):
        r = fails()
    caught("ckpt_room.save_fails_kept", r[1:3] == (False, False), f"the one written over in part still there: {r}")

    # conversations: turns that grow past twice the length, a history cut back, another one and back (in memory, from disk, and with
    # the state's save failing between them): the ids of the whole prompt fed; what is let go of is free
    def talk(disk, fail=False, ends=None):
        e = make_engine(ckpt, budget_gib=(64 if disk else 1 << 20) / 2**30, prefix_min=10**6)
        if disk:
            e.store.spill = session_files.Spill(os.path.join(tempfile.mkdtemp(prefix="stbl-test-room-"), "sessions"), 1 << 20)
        blocks, reused, equal, hows, real = [], 0, True, [], e.save_state

        def save(sess=None):
            nonlocal reused
            old = id(sess.ckpt.base) if sess is not None and sess.ckpt is not None and sess.ckpt.base is not None else None
            buf = real(*(() if sess is None else (sess,)))
            if sess is not None:
                reused += old == id(buf.base)
                blocks.append(weakref.ref(buf if buf.base is None else buf.base))
            return buf
        e.save_state = save
        user = lambda t: {"role": "user", "content": t}  # noqa: E731
        msgs = {s: [SYS, user(f"{s}: a question " * 4)] for s in "ab"}

        def ask(sid):
            req = {"messages": msgs[sid], "max_tokens": 16, "thinking_mode": "thinking", "tools": TOOLS}
            o, st = e.chat(dict(req), sid, None)
            hows.append(st["how"])
            return o == fresh_ids(ckpt, req)
        for sid, more in (("a", 0), ("a", 30), ("a", 30), ("a", 900), ("a", 30), ("b", 0), ("a", 30), ("b", 30), ("a", None), ("a", 30)):
            if more is None:  # the history cut back to its first question
                msgs[sid] = msgs[sid][:2] + [{"role": "assistant", "content": "Short."}, user("again")]
            elif more:
                msgs[sid] += [{"role": "assistant", "content": "An answer."}, user("w" * more)]
            if fail and sid == "b" and not more:
                with mock.patch.object(e.lib, "stbl_state_save", lambda *a: e.fake._fail("copy failed")):
                    run(lambda: ask("b"))
            equal = ask(sid) and equal
        live = {id(b()) for b in blocks if b() is not None}
        held = {id(s.ckpt if s.ckpt.base is None else s.ckpt.base) for s in e.store.items.values() if s.ckpt is not None}
        for sid in "ab":
            e.drop(sid)
        return equal, reused, live == held, all(b() is None for b in blocks), hows
    for name, kw in (("memory", dict(disk=False)), ("disk", dict(disk=True)), ("disk_save_fails", dict(disk=True, fail=True))):
        r = talk(**kw)
        say(f"ckpt_room.talk_{name}", r[0] and r[1] >= 2 and r[2] and r[3] and "resumed at checkpoint" in r[4],
            f"ids equal {r[0]}, {r[1]} written into the last one's block; blocks held are the checkpoints' alone {r[2]}, none after a drop {r[3]}; {r[4]}")
    with changed(("        buf = np.empty(n, np.uint8) if room is None else room[:n]\n", "        buf = np.empty(n, np.uint8) if room is None else room[:n]\n        self.held = getattr(self, 'held', []) + [room]\n")):
        r = talk(disk=True)
    caught("ckpt_room.block_held_elsewhere", not r[2] and not r[3], f"blocks held are the checkpoints' alone {r[2]}, none after a drop {r[3]}")
    with changed(("        self.check(self.lib.stbl_state_save(self.m, buf.ctypes.data, n))\n",
                  "        if room is None or room.nbytes == 2 * n:\n            self.check(self.lib.stbl_state_save(self.m, buf.ctypes.data, n))\n")):
        r = run(lambda: talk(disk=False))
    caught("ckpt_room.last_bytes_left", isinstance(r, str) or not r[0], f"a block taken again and not written: {r if isinstance(r, str) else r[0]}")


def without_line(switch_to, names, *lines):
    """Counter-example: switch_to (a function) without the last of each of `lines` of its source, a (line, other) with the other in
    its place; names: what the source refers to."""
    import inspect
    import textwrap
    src = textwrap.dedent(inspect.getsource(switch_to))
    for x in lines:
        line, instead = x if isinstance(x, tuple) else (x, "")
        head, found, tail = src.rpartition("\n" + line)
        assert found
        src = head + "\n" + instead + tail
    exec(src, names)
    return names["switch_to"]


def switch_fails(ckpt, make, fails, again=False, named=False):
    """Requests without conversation ids (named: with them). a's turn (fails "save", "read": then b's, a and its checkpoint on disk), then
    one that goes back to a's checkpoint and gets an error of the engine's: b's state not saved, a's checkpoint not loaded, or ("read")
    the one read from disk not loaded by an engine that takes no state; again: the same request once more. Then the prompt that goes
    on from a's last token, whose state is gone. (the error's code, the repeated request's ids and the last one's equal to those of
    the whole prompt fed to a new engine, how that one went on, its tokens fed here and there, how the repeated one did)"""
    import serve
    import session_files
    user = lambda t: {"role": "user", "content": t}  # noqa: E731
    opts = {"max_tokens": 24, "thinking_mode": "thinking", "tools": TOOLS, "stbl_ids": True}
    call = "hmm\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nIrvine\n</parameter>\n</function>\n</tool_call>"
    e = make()
    if fails != "load":
        e.store.budget = 64
        e.store.spill = session_files.Spill(os.path.join(tempfile.mkdtemp(prefix="stbl-test-fails-"), "sessions"), 1 << 20)
    keep, h = serve.Handler.eng, Http(e)
    try:
        def ask(msgs, sid="a", **kw):
            c, r = h.post("/v1/chat/completions", {"messages": msgs, **opts, **({"conversation_id": sid} if named else {}), **kw})
            ids, st = chat(make_engine(ckpt, prefix_min=10**6), {"messages": msgs, **opts})
            return c, r, c == 200 and r["stbl"]["ids"] == ids, st["prefill_tokens"]
        a = [SYS, user("the weather? " * 20)]
        script(e, call)
        m = ask(a, max_tokens=200)[1]["choices"][0]["message"]
        script(e, None)
        if fails != "load":
            ask([SYS, user("something else")], "b")
        name = "save_state" if fails == "save" else "load_state"
        real = getattr(e, name)

        def once(*args):
            setattr(e, name, real)
            if fails == "load":  # (what the engine held is overwritten by then)
                e.lib.stbl_reset(e.m)
            raise (serve.SwitchFailed if fails == "read" else RuntimeError)(f"stbl: {name} failed")
        setattr(e, name, once)
        back = a + [{"role": "assistant", "content": "An answer."}, user("and then?")]
        code = ask(back)[0]
        _, r2, same, _ = ask(back) if again else (0, None, True, 0)
        _, r, last, whole = ask(a + [m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "20 C"}])
        return code, same, last, r["stbl"]["how"], r["stbl"]["prefill_tokens"], whole, r2 and r2["stbl"]["how"]
    finally:
        serve.Handler.eng = keep
        h.close()


def check_switch_fails(ckpt):
    from unittest import mock

    import serve

    def without(*lines):
        return mock.patch.object(serve.Engine, "switch_to", without_line(serve.Engine.switch_to, dict(vars(serve)), *lines))
    go = '        sess.hist, sess.pending, sess.imgs = array("i"), [], []\n'
    kept = {"save": (go,), "load": (go, ('        self.cur, sess.hist, sess.pending, sess.imgs = None, array("i"), [], []\n', "        self.cur = None\n"))}
    # (the checkpoint's tokens: read back from disk, from memory)
    at = {"save": '                sess.hist, sess.pending, sess.imgs = array("i", sess.ckpt_ids), [], list(sess.ckpt_imgs)\n',
          "load": '        sess.state, sess.hist, sess.pending = None, array("i", sess.ckpt_ids), []\n'}
    for fails in ("save", "load"):
        r = switch_fails(ckpt, lambda: make_engine(ckpt, prefix_min=10**6), fails)
        say(f"switch_fails.{fails}", r[0] == 500 and r[2] and (r[4] == r[5] if fails == "save" else r[3] == "resumed at checkpoint"), r)
        with without(*kept[fails]):
            r = switch_fails(ckpt, lambda: make_engine(ckpt, prefix_min=10**6), fails)
        caught(f"switch_fails.{fails}_tokens_kept", r[0] == 500 and not r[2] and r[4] < r[5], r)
        r = switch_fails(ckpt, lambda: make_engine(ckpt, prefix_min=10**6), fails, True)
        say(f"switch_fails.{fails}_sent_again", r[0] == 500 and r[1] and r[2], r)
        with without((at[fails], " " * 16 + "pass\n" if fails == "save" else "")):
            r = switch_fails(ckpt, lambda: make_engine(ckpt, prefix_min=10**6), fails, True)
        caught(f"switch_fails.{fails}_sent_again_other_tokens", not r[1], r)
    make = lambda: make_engine(ckpt, prefix_min=10**6)  # noqa: E731
    r = switch_fails(ckpt, make, "save", True, True)
    say("switch_fails.save_named", r[0] == 500 and r[1] and r[2] and r[6] == "resumed at checkpoint", r)
    with mock.patch.object(serve.Session, "saved", lambda self: self.state is not None or self.disk is not None or self.ckpt is not None):
        r = switch_fails(ckpt, make, "save", True, True)
    caught("switch_fails.save_named_dropped", r[0] == 500 and r[6].startswith("fresh"), f"its checkpoint on disk not counted: {r}")
    r = switch_fails(ckpt, make, "read")
    say("switch_fails.read", r[0] == 500 and r[2], r)
    with without(('            setattr(sess, "ckpt" if at_checkpoint else "state", buf)\n', "            sess.state = buf\n")):
        r = switch_fails(ckpt, make, "read")
    caught("switch_fails.read_checkpoint_as_state", r[0] == 500 and not r[2], r)


PI_OVERFLOW = re.compile(r"maximum context length is \d+ tokens", re.I)  # how pi's agent knows a prompt too long (it compacts, sends again)


def bad_requests(eng, post):
    """A named conversation, then requests on it that are a 400: {what: (code, whether the conversation is kept)}, how it goes on."""
    u = [{"role": "user", "content": "a question " * 20}]
    ok = {"messages": u, "max_tokens": 4, "conversation_id": "named"}
    msgs = u + [post(ok)[1]["choices"][0]["message"], {"role": "user", "content": "go on"}]
    got = {}
    for k, b in {"temperature": {"temperature": "hot"}, "max_tokens": {"max_tokens": 0}, "too long": {"messages": [{"role": "user", "content": "y" * 5000}]},
                 "image": {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]}}.items():
        got[k] = post({**ok, **b})[0], eng.store.get("named") is not None
    c, r = post({**ok, "messages": msgs})
    return got, r["stbl"]["how"] if c == 200 else r


def bad_completions(eng, h):
    """A named conversation, then /v1/completions requests with its id that are a 400: as bad_requests."""
    u = [{"role": "user", "content": "a question " * 20}]
    chat_ = lambda m: h.post("/v1/chat/completions", {"messages": m, "max_tokens": 4, "conversation_id": "text"})[1]  # noqa: E731
    msgs, got = u + [chat_(u)["choices"][0]["message"], {"role": "user", "content": "go on"}], {}
    for k, b in {"temperature": {"temperature": "hot"}, "ratio": {"draft_accept_ratio": 2}, "logprobs": {"logprobs": 50}, "logit_bias": {"logit_bias": 3},
                 "max_tokens": {"max_tokens": 0}, "too long": {"prompt": "y" * 5000}, "too many": {"max_tokens": 5000}}.items():
        c, _ = h.post("/v1/completions", {"prompt": "count with me", "max_tokens": 4, "conversation_id": "text", **b})
        got[k] = c, eng.store.get("text") is not None
    return got, chat_(msgs)["stbl"]["how"]


def late_requests(eng, post):
    """Requests refused right after switch_to, one back to its checkpoint, one on from what the engine holds: {which: (code, kept)}."""
    from unittest import mock
    hi, late = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 40}, {}
    for name in ("400 switched", "400 current"):
        script(eng, "an answer")
        m = post({**hi, "conversation_id": name})[1]["choices"][0]["message"]
        script(eng, None)
        on = [m, {"role": "user", "content": "go on"}] if name == "400 current" else []
        with mock.patch.object(eng, "resume_feed", mock.Mock(side_effect=ValueError("late"))):
            c, _ = post({**hi, "messages": hi["messages"] + on, "conversation_id": name})
        late[name] = c, eng.store.get(name) is not None
    return late


def check_bad_request(ckpt):
    """A request refused (400) before the engine took up its sequence leaves the conversation it names as it was; one refused, or
    failed, after that drops it."""
    from unittest import mock

    import serve
    eng = make_engine(ckpt)
    h = Http(eng)
    post = lambda b: h.post("/v1/chat/completions", b)  # noqa: E731
    try:
        got, how = bad_requests(eng, post)
        say("bad_request.kept", all(g == (400, True) for g in got.values()) and how.startswith("resumed"), f"(code, kept) {got}, then {how!r}")
        got, how = bad_completions(eng, h)
        say("bad_request.completions_kept", all(g == (400, True) for g in got.values()) and how.startswith("resumed"), f"(code, kept) {got}, then {how!r}")
        completion = serve.Handler.completion

        def taken_first(self, req, sid, stream):  # counter-example: the new sequence is started before the request is checked
            self.eng.switch_to(self.eng.session(sid, True))
            return completion(self, req, sid, stream)
        with mock.patch.object(serve.Handler, "completion", taken_first):
            got, how = bad_completions(eng, h)
        caught("bad_request.completions_dropped", not any(g[1] for g in got.values()) and how == "fresh", f"(code, kept) {got}, then {how!r}")
        late = {}
        for name, err in (("400", ValueError("late")), ("500", RuntimeError("engine"))):
            post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "conversation_id": name})
            with mock.patch.object(eng, "turn", mock.Mock(side_effect=err)):
                c, _ = post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "conversation_id": name})
            late[name] = c, eng.store.get(name) is not None
        late |= late_requests(eng, post)
        with mock.patch.object(eng, "check_text", mock.Mock(side_effect=RuntimeError("engine"))):  # a fault, not a bad request
            c, _ = post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "conversation_id": "named"})
        late["500 early"] = c, eng.store.get("named") is not None
        say("bad_request.later_dropped", late == {k: (int(k[:3]), False) for k in ("400", "500", "400 switched", "400 current", "500 early")}, f"(code, kept) {late}")
        chat_ = serve.Engine.chat

        def as_taken(self, req, sid, *a, **k):  # counter-example: every bad request counted as one that changed the sequence
            self.last_sid = sid
            return chat_(self, req, sid, *a, **k)
        with mock.patch.object(serve.Engine, "chat", as_taken):
            got, how = bad_requests(eng, post)
        caught("bad_request.all_dropped", not any(g[1] for g in got.values()) and how == "fresh", f"(code, kept) {got}, then {how!r}")
    finally:
        h.close()


def check_body(ckpt):
    """What a request may take of the memory: the body limit without --max-body-mib (from --ctx, the free memory, --max-body-mib
    over both), JSON of many elements, a prompt's text before it is tokenized (longer than --ctx tokens cover; more memory than is
    free), and tokenizer_bounds' measurement."""
    import tracemalloc
    from unittest import mock

    import serve
    import vision_mem
    MiB = 1 << 20

    def free(n):  # MemAvailable n bytes above the line kept
        return mock.patch.object(vision_mem, "AVAILABLE", lambda: vision_mem.GUARD + n)
    eng = make_engine(ckpt)
    eng.repeat = None
    hd = serve.Handler.__new__(serve.Handler)  # body_limit alone, no connection
    hd.eng, hd.max_body = eng, None
    with mock.patch.object(vision_mem, "AVAILABLE", lambda: None):
        a = hd.body_limit()[0]
        eng.tok_chars = 128
        b = hd.body_limit()[0]
        eng.ctx, ctx = 1 << 20, eng.ctx
        c = hd.body_limit()[0]
        with free(3000 * MiB), mock.patch.object(serve, "BODY_LEAST", 1):
            d = hd.body_limit()[0]
        eng.ctx = ctx
    say("body.from_ctx", a == b == 256 * MiB and c == 6 * ((1 << 20) - 8) * 128 and d == c, f"ctx 4096: {b}, ctx 2^20: {c} bytes")
    with free(600 * MiB):
        d, why = hd.body_limit()
    with free(-(1 << 30)):
        low = hd.body_limit()[0]
    hd.max_body = 7
    say("body.from_memory", d == 200 * MiB and "free now" in why and low == serve.MEM_ALWAYS // 3 and hd.body_limit() == (7, "--max-body-mib"),
        f"600 MiB free: {d}; none free: {low}; --max-body-mib: {hd.body_limit()[0]}")

    # what json.loads takes an element, as json_over counts them, on this interpreter
    n, per = 20000, {}
    for name, one in {"lists": "[]", "dicts": "{}", "nested": "[[0]]", "keys": '{"k%d":"v%d"}', "strings": '"%d"', "floats": "%d.5", "deep": '{"a":{"b":[]}}'}.items():
        t = "[" + ",".join(one.replace("%d", str(i)) for i in range(n)) + "]"
        tracemalloc.start()
        x = json.loads(t)
        per[name] = tracemalloc.get_traced_memory()[1] / sum(map(t.count, "[{,:"))
        tracemalloc.stop()
        del x
    say("body.element_bytes", max(per.values()) <= serve.ELEM_BYTES, f"at most {serve.ELEM_BYTES}: " + ", ".join(f"{k} {v:.0f}" for k, v in per.items()))

    h = Http(eng)
    m = [{"role": "user", "content": "hello"}]
    small = mock.patch.object(serve, "MEM_ALWAYS", 4 * MiB)
    try:
        lists = {"messages": m, "max_tokens": 4, "x": [[]] * 100000}  # 0.4 MB of JSON, 12.8 MB or more counted
        prose = {"messages": m, "max_tokens": 4, "x": "a" * 400000}
        with small, free(0):
            c1, r1 = h.post("/v1/chat/completions", lists)
            c2, _ = h.post("/v1/chat/completions", prose)
            with mock.patch.object(serve, "json_over", lambda texts: 0):
                c3, _ = h.post("/v1/chat/completions", lists)
        c4, _ = h.post("/v1/chat/completions", lists)
        say("body.elements", c1 == 413 and "parsed" in r1["error"]["message"] and c2 == 200 and c4 == 200, f"many lists {c1}, as many bytes of text {c2}, memory enough {c4}")
        caught("body.elements_not_counted", c3 == 200, f"without the count: {c3}")

        # the prompt's text, before the tokenizer has it (the stand-in's tokens are a character each: tok_chars 1)
        eng.tok_chars = 1
        seen, enc = [], eng.tok.encode
        eng.tok.encode = lambda t, *x, **k: (seen.append(len(t)), enc(t, *x, **k))[1]
        n = eng.max_len()
        long = {"messages": [{"role": "user", "content": "y" * n}], "max_tokens": 4}
        got = {}
        for name, path, req in (("chat", "/v1/chat/completions", long), ("completions", "/v1/completions", {"prompt": "y" * (n + 1), "max_tokens": 4}),
                                ("messages", "/v1/messages", long)):
            seen.clear()
            c, r = h.post(path, req)
            msg = (r.get("error") or {}).get("message", "")
            got[name] = (c, bool(PI_OVERFLOW.search(msg)) and "at least" in msg, max(seen, default=0) < n)
        say("body.text_over_ctx", all(v == (400, True, True) for v in got.values()), f"(status, words, not tokenized): {got}")
        seen.clear()
        c, r = h.post("/v1/completions", {"prompt": "y" * n, "max_tokens": 4})  # as long as the tokens cover: counted exactly
        c5, r5 = h.post("/tokenize", {"content": "y" * (n + 1)})
        c6, r6 = h.post("/v1/chat/completions", {**long, "context_shift": True, "messages": [m[0], {"role": "assistant", "content": "a"}] * 2 + [
            long["messages"][0], {"role": "assistant", "content": "b"}, m[0]]})
        say("body.text_at_ctx", c == 400 and "at least" not in r["error"]["message"] and n in seen and c5 == 200 and r5["count"] == n + 1
            and c6 == 200 and r6["usage"].get("context_shift"), f"at the limit {r['error']['message'][:90]!r}; /tokenize {c5}; context_shift {c6}")
        e = make_engine(ckpt, ctx=1 << 20)  # as the terminal's, which measures no tokenizer
        with free(-(1 << 30)):
            r = run(lambda: chat(e, {"messages": [{"role": "user", "content": "y" * (1 << 20)}], "max_tokens": 4, "context_shift": True}))
        say("body.no_bound_in_the_terminal", serve.MEM_ALWAYS < serve.TOKENIZE_BYTES * (1 << 20) and "to tokenize" not in str(r)[:300], str(r)[:120])
        eng.tok_chars, eng.tok_bytes = 0, 3000.0
        with small, free(0):
            seen.clear()
            c1, r1 = h.post("/v1/completions", {"prompt": "y" * 2000, "max_tokens": 4})
            c2, _ = h.post("/tokenize", {"content": "y" * 2000})
            c3, _ = h.post("/v1/completions", {"prompt": "y" * 1000, "max_tokens": 4})
            none = max(seen, default=0) < 2000
            eng.tok_bytes = 0.0
            c4, _ = h.post("/v1/completions", {"prompt": "y" * 2000, "max_tokens": 4})
        say("body.text_memory", c1 == c2 == 400 and "to tokenize" in r1["error"]["message"] and none and c3 == 200, f"2000 characters {c1}, /tokenize {c2}, 1000 {c3}")
        caught("body.text_memory_zero", c4 == 200, f"a cost measured as 0 bounds nothing: {c4}")
    finally:
        h.close()

    # tool calls' arguments, JSON the chat format parses again: judged before it does, however the body wrote them
    inner = '{"a":[' + ",".join(["[]"] * 100000) + "]}"
    req = {"messages": m + [{"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": inner}}]},
                            {"role": "tool", "tool_call_id": "c", "content": "ok"}] + m, "max_tokens": 4}
    eng = make_engine(ckpt, ctx=1 << 20)
    eng.tok_bytes = 0.0  # (the text's own check aside)

    def outcomes():
        r = [run(lambda: chat(eng, req)), run(lambda: eng.placed(req["messages"]))]
        return ["refused" if isinstance(x, str) and x.startswith("ValueError: the tool calls' arguments") else "taken" if not isinstance(x, str) else x[:80] for x in r]
    with small, free(0):
        a = outcomes()
        with mock.patch.object(serve, "json_over", lambda texts: 0):
            b = outcomes()
        esc = json.dumps(req).replace("[]", "\\u005b\\u005d").encode()  # (the body's own count misses these)
        c = (serve.json_over([esc]) < serve.json_over([inner]), outcomes())
    d = outcomes()
    say("body.arguments", a == ["refused"] * 2 and c == (True, a) and d == ["taken"] * 2, f"100,000 lists in the arguments: {a}, memory enough: {d}")
    caught("body.arguments_not_counted", b == ["taken"] * 2, f"without the count: {b}")

    # tokenizer_bounds on a tokenizer of single bytes
    try:
        from tokenizers import Tokenizer, models, pre_tokenizers
    except ImportError:
        return print("SKIP body.tokenizer_bounds: no tokenizers package")
    d = tempfile.mkdtemp(prefix="stbl-test-tok-")
    t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}, merges=[]))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.add_special_tokens(["<|endoftext|>"])
    t.save(os.path.join(d, "tokenizer.json"))
    with open(os.path.join(d, "tokenizer_config.json"), "w") as f:
        json.dump({"eos_token": "<|endoftext|>"}, f)
    held = np.ones(1 << 30, np.uint8)  # more than the child takes: what ru_maxrss would start at
    chars, cost, known = serve.tokenizer_bounds(d)
    say("body.tokenizer_bounds", known and chars == len("<|endoftext|>") and 50 < cost < 5000 and serve.tokenizer_bounds(d + "-none") == (0, serve.TOKENIZE_BYTES, False),
        f"{chars} characters, {cost:.0f} bytes a byte with {held.nbytes >> 20} MiB held here; no tokenizer: the constant, said so")
    if os.path.exists("/proc/self/status"):
        with mock.patch.object(serve, "TOKENIZE_PROBE", serve.TOKENIZE_PROBE.replace('os.path.exists("/proc/self/status")', "False")):
            r = serve.tokenizer_bounds(d)
        caught("body.parents_peak", not r[2], f"by ru_maxrss, which starts at this process's peak: {r}")
    else:
        print("SKIP body.parents_peak: ru_maxrss starts at the parent's peak on Linux only")


def flip_token_byte(path):
    """One byte of a saved stand-in state changed, in the middle of its token ids (its header and length unchanged)."""
    b = bytearray(open(path, "rb").read())
    k = int.from_bytes(b[8:16], "little")
    i = 16 + 4 * (k // 2)
    b[i] ^= 1
    open(path, "wb").write(bytes(b))


def check_checksums(ckpt):
    """The files kept across restarts carry their sha256: a prefix snapshot whose bytes changed (its header and length as they were)
    is not used and the prefix is prefilled again, the output as with no snapshot; a /slots save likewise is refused (400, save it
    again); each says so in a line. A snapshot saved before the checksum is not used (prefilled again, then saved with one); a
    /slots save from before it is restored as it is, with a line."""
    import hashlib
    from unittest import mock

    import serve
    import session_files
    req = {"messages": [SYS, {"role": "user", "content": "hi there"}], "max_tokens": 8}
    want = chat(make_engine(ckpt), dict(req))[0]  # no snapshot anywhere: the output a snapshot must not change
    state = tempfile.mkdtemp(prefix="stbl-test-sums-")

    def engine(lines):
        e = make_engine(ckpt)
        e.state_dir = state
        e.prefixes.clear()
        with mock.patch.object(serve, "log", lambda msg: lines.append(msg)):
            e.load_prefixes()
        return e
    first = make_engine(ckpt)
    first.state_dir = state
    chat(first, dict(req))
    first.save_prefixes()
    d = first.prefix_dir()
    own = json.load(open(os.path.join(d, "owner.json")))
    bins = sorted(f for f in os.listdir(d) if f.endswith(".bin"))
    ok_saved = len(bins) == 1 and own.get("sha256", {}).get(bins[0][:-4]) == session_files.sha256_of(np.fromfile(os.path.join(d, bins[0]), np.uint8))
    flip_token_byte(os.path.join(d, bins[0]))
    sums = own["sha256"]
    with mock.patch.object(session_files, "sha256_of", lambda buf: sums[bins[0][:-4]]):  # counter-example: the check skipped
        e2 = engine([])
        out2, st2 = chat(e2, dict(req))
    caught("sums.prefix_unchecked", st2["how"] == "fresh, prefix hit" and out2 != want,
           f"without the check the changed snapshot is used: {st2['how']!r}, ids equal {out2 == want}")
    lines = []
    e = engine(lines)
    n_read = len(e.prefixes)
    out, st = chat(e, dict(req))
    said = [x for x in lines if "does not match its checksum" in x and bins[0] in x]
    gone = not os.path.exists(os.path.join(d, bins[0]))
    say("sums.prefix_changed", ok_saved and n_read == 0 and len(said) == 1 and "removed" in said[0] and gone and st["how"] == "fresh, prefix new"
        and out == want, f"saved with its sha256 {ok_saved}; after one byte changed: {n_read} read, file removed {gone}, {said}, {st['how']!r}, "
        f"ids equal {out == want}")
    first.save_prefixes()  # (the snapshot written again as it was saved)
    own = json.load(open(os.path.join(d, "owner.json")))
    own.pop("sha256")  # a snapshot saved before the checksum
    json.dump(own, open(os.path.join(d, "owner.json"), "w"))
    lines = []
    e3 = engine(lines)
    out3, st3 = chat(e3, dict(req))
    e3.save_prefixes()
    e4 = engine([])
    out4, st4 = chat(e4, dict(req))
    said3 = [x for x in lines if "has no checksum" in x and bins[0] in x]
    say("sums.prefix_old_file", len(said3) == 1 and st3["how"] == "fresh, prefix new" and out3 == want and st4["how"] == "fresh, prefix hit"
        and out4 == want, f"{said3}; then {st3['how']!r}, saved with its checksum: next start {st4['how']!r}, ids equal {out3 == want and out4 == want}")
    # /slots saves
    eng = make_engine(ckpt)
    h = Http(eng)
    keep_dir = serve.Handler.slot_dir
    serve.Handler.slot_dir = os.path.join(tempfile.mkdtemp(prefix="stbl-test-sums-slots-"), "slots")
    try:
        m1 = [SYS, {"role": "user", "content": "first question"}]
        c, r1 = h.post("/v1/chat/completions", {"messages": m1, "max_tokens": 12, "conversation_id": "c1"})
        m2 = m1 + [r1["choices"][0]["message"], {"role": "user", "content": "second question"}]
        ref = make_engine(ckpt)
        ref.chat({"messages": m1, "max_tokens": 12}, "r1", None)
        want2 = ref.chat({"messages": m2, "max_tokens": 12}, "r1", None)[0]
        c1, _ = h.post("/slots/c1?action=save", {"filename": "s1"})
        base = os.path.join(serve.Handler.slot_dir, "s1")
        rec = json.load(open(base + ".json"))
        good = open(base + ".state", "rb").read()
        flip_token_byte(base + ".state")
        lines = []
        with mock.patch.object(serve, "log", lambda msg: lines.append(msg)):
            c2, e2r = h.post("/slots/c2?action=restore", {"filename": "s1"})
        said = [x for x in lines if "does not match its checksum" in x and base in x]
        say("sums.slot_changed", c1 == 200 and rec["session"].get("state_sha256") == hashlib.sha256(good[:rec["session"]["state_bytes"]]).hexdigest() and c2 == 400
            and "does not match its checksum: save it again" in e2r["error"]["message"] and len(said) == 1 and eng.store.get("c2") is None,
            f"save {c1}, sha256 recorded {rec['session'].get('state_sha256', '')[:12]}; after one byte changed: restore {c2} "
            f"{e2r.get('error', {}).get('message', '')[:90]!r}, {said}")
        with mock.patch.object(session_files, "sha256_of", lambda buf: rec["session"]["state_sha256"]):  # counter-example: unchecked
            c3, _ = h.post("/slots/c3?action=restore", {"filename": "s1"})
            c, r3 = h.post("/v1/chat/completions", {"messages": m2, "max_tokens": 12, "conversation_id": "c3", "stbl_ids": True})
        caught("sums.slot_unchecked", c3 == 200 and r3["stbl"]["ids"] != want2, f"without the check: restore {c3}, ids equal {r3['stbl']['ids'] == want2}")
        open(base + ".state", "wb").write(good)
        rec["session"].pop("state_sha256")  # a save from before the checksum
        json.dump(rec, open(base + ".json", "w"))
        lines = []
        with mock.patch.object(serve, "log", lambda msg: lines.append(msg)):
            c4, _ = h.post("/slots/c4?action=restore", {"filename": "s1"})
        c, r4 = h.post("/v1/chat/completions", {"messages": m2, "max_tokens": 12, "conversation_id": "c4", "stbl_ids": True})
        said4 = [x for x in lines if "has no checksum" in x and base in x]
        say("sums.slot_old_file", c4 == 200 and len(said4) == 1 and r4["stbl"]["how"] == "resumed" and r4["stbl"]["ids"] == want2,
            f"restore {c4}, {said4}, then {r4['stbl']['how']!r}, ids equal {r4['stbl']['ids'] == want2}")
    finally:
        serve.Handler.slot_dir = keep_dir
        h.close()


# ---- run.py --spec: the reply of a run without drafts, up to the context's last position and to the reply's last token
class RunLib(FakeLib):
    """What run.py calls besides: single steps, a whole block of drafts, counters. A forward past the context is refused, as
    core/engine_api.cu does. close: drafts asked for with fewer positions left than the widest forward takes."""

    def __init__(self, model, lazy):
        super().__init__(model)
        self.lazy, self.ctx, self.close, self.kept_rows, self.at_close = lazy, 0, 0, [], None

    def _write(self, addr, rows):
        super()._write(getattr(addr, "value", addr), rows)

    def _drafting(self):
        self.close += self.ctx - len(self.seq) < 8

    def stbl_open(self, path, ctx, x, err, n):
        self.ctx = ctx
        return 1

    def stbl_prefill(self, m, arr, n, logits):
        return self._fail("context full") if len(self.seq) + n > self.ctx else super().stbl_prefill(m, arr, n, logits)

    def stbl_step(self, m, token, logits):
        if len(self.seq) + 1 > self.ctx:
            return self._fail("context full")
        self.seq.append(token)
        z = self.M.logits(self.seq)
        self._write(logits, [z])
        return int(np.argmax(z))

    def stbl_step_n(self, m, arr, n, logits, nx):
        return self._fail("context full") if len(self.seq) + n > self.ctx else super().stbl_step_n(m, arr, n, logits, nx)

    def stbl_draft_lazy(self, m):
        return int(self.lazy)

    def stbl_draft_auto(self, m, token, d, conf, a, s, draft_s):
        self._drafting()
        d8, conf8 = (ctypes.c_int * 8)(), (ctypes.c_float * 8)()  # FakeLib fills serve.py's 8, run.py passes 7
        nd = super().stbl_draft_auto(m, token, d8, conf8, a, s, draft_s)
        d[:], conf[:] = d8[:7], conf8[:7]
        return nd

    def stbl_draft(self, m, token, d, conf):
        """A block of 7: the greedy continuation, every fourth position's draft the token of rank miss_rank."""
        self._drafting()
        ctx = self.seq + [token]
        for j in range(7):
            top = np.argsort(-self.M.logits(ctx), kind="stable")
            d[j], conf[j] = int(top[self.miss_rank if (len(self.seq) + j) % 4 == 3 else 0]), 2.0
            ctx = ctx + [d[j]]
        return 7

    def stbl_rollback_path(self, m, keep, leaf, k, miss):
        self.kept_rows.append((keep, leaf))
        return super().stbl_rollback_path(m, keep, leaf, k, miss)

    def stbl_close(self, m):
        self.at_close = len(self.seq)

    def stbl_draft_stats(self, m, h, mi):
        h._obj.value, mi._obj.value = 0, 0

    def stbl_timing(self, m, sec, n):
        return 0

    def stbl_prefetch(self, m, out):
        return 0

    stbl_lookahead = stbl_draft_alt = stbl_prefetch


def run_py(ckpt, text, tokens, ctx, *options, lazy=True, miss_rank=1, leaf_every=0):
    """run.py's main on RunLib, whose model answers with text and an end token: (ids, the logits' bytes, the (step, token) lines,
    the library), or the message it stopped with. ctx: positions beyond the prompt's."""
    import io
    import run as gen
    lib = RunLib(Model(), lazy)
    lib.M.script = FakeTok().encode(text) + [EOS]
    lib.miss_rank, lib.leaf_every = miss_rank, leaf_every
    prompt = FakeTok().encode(gen.model_registry.Format(ckpt).encode([{"role": "user", "content": "q"}], "chat"))
    work = tempfile.mkdtemp(prefix="stbl-test-run-")
    so, out = os.path.join(work, "fake.so"), os.path.join(work, "out.npz")
    real, log = ctypes.CDLL, io.StringIO()
    keep = gen.Tok, gen.CKPT, gen.backends.choose, gen.noswap, sys.argv, dict(os.environ)
    ctypes.CDLL = lambda name, *a, **k: LibProxy(lib) if name == so else real(name, *a, **k)
    gen.Tok, gen.backends.choose = lambda ck: FakeTok(), lambda *a, **k: so
    gen.Tok.ckpt = None  # as the class has it: VerifyCost reads it
    gen.noswap = lambda: None  # main's first call: with STBL_* removed below, it would run this whole file again under systemd-run
    sys.argv = ["run.py", out, "--model", ckpt, "--prompt", "q", "--tokens", str(tokens), "--ctx", str(len(prompt) + ctx), *options]
    try:
        for name in [x for x in os.environ if x.startswith("STBL_") and x != "STBL_OFFICIAL"]:
            del os.environ[name]
        with contextlib.redirect_stdout(log):
            gen.main()
    except SystemExit as e:
        return str(e)
    finally:
        ctypes.CDLL = real
        gen.Tok, gen.CKPT, gen.backends.choose, gen.noswap, sys.argv = keep[:5]
        os.environ.clear()
        os.environ.update(keep[5])
    with np.load(out) as z:
        ids, logits = z["ids"].tolist(), z["logits"].tobytes()
    steps = [ln.split() for ln in log.getvalue().splitlines() if ln.startswith("stbl: step ")]
    lib.at_close -= len(prompt)
    return ids, logits, [(int(x[2]), int(x[4])) for x in steps], lib


def check_run_spec(ckpt):
    import run as gen
    text = "abcdefghijklmnopqrstuvwxyz0123456789"
    modes = {"auto": (("--spec",), {}), "auto, a leaf": (("--spec",), {"leaf_every": 1}), "auto, whole blocks": (("--spec",), {"lazy": False}),
             "fixed": (("--spec", "--conf", "0"), {"lazy": False})}

    def differs(got, serial):
        """What a run with drafts changed of the serial one, or None. The first token is the prefill's: no step prints it."""
        if isinstance(got, str) or isinstance(serial, str):
            return None if got == serial else f"{got if isinstance(got, str) else 'ran'}"
        n = len(serial[0])
        if got[:2] != serial[:2]:
            return f"{len(got[0])} ids for {n}, or other logits"
        if got[2] != serial[2][1:]:
            return f"{len(got[2])} steps printed for {n - 1}"
        return None if got[3].at_close == n - 1 else f"{got[3].at_close} reply tokens kept in the engine for {n - 1}"

    # replies that fill the context exactly (the last token is never fed): from no position left to several rounds of drafts
    bad, close, drafted = [], 0, 0
    for ctx in (0, 1, 5, 7, 8, 9, 15, 24):
        serial = run_py(ckpt, text, ctx + 1, ctx)
        for name, (options, kw) in modes.items():
            for rank in (0, 1):
                got = run_py(ckpt, text, ctx + 1, ctx, *options, miss_rank=rank, **kw)
                why = differs(got, serial)
                if why or len(serial[0]) != ctx + 1:
                    bad.append(f"{name}, {ctx} positions: {why}")
                else:
                    close, drafted = close + got[3].close, drafted + (max((k for k, _ in got[3].kept_rows), default=0) > 1)
    say("run_spec.context_filled", not bad and close == 0 and drafted > 0,
        f"{drafted} runs kept drafts; drafts asked for with under 8 positions left: {close}; bad: {bad[:3]}")
    r = [run_py(ckpt, text, 10, 8, *options, **kw) for options, kw in [((), {}), *modes.values()]]
    say("run_spec.past_context", all(x == "stbl: context full" for x in r), f"one token too many: {[x if isinstance(x, str) else 'ran' for x in r]}")
    # replies cut by --tokens or an end token inside a round whose drafts are all accepted
    bad = []
    for n in range(1, 18):
        for name, (options, kw) in modes.items():
            for what, reply, tokens in (("--tokens", text, n), ("an end token", text[:n - 1], 30)):
                why = differs(run_py(ckpt, reply, tokens, 60, *options, miss_rank=0, **kw), run_py(ckpt, reply, tokens, 60))
                if why:
                    bad.append(f"{name}, {what} at {n}: {why}")
    say("run_spec.reply_end", not bad, f"17 lengths, cut by --tokens and by an end token; bad: {len(bad)} {bad[:3]}")
    # a leaf is the right token where the draft missed: kept with its own next token, or only output as the reply's last one
    leaf = [run_py(ckpt, text, n, 60, "--spec", miss_rank=1, leaf_every=1) for n in range(1, 18)]
    kept = [k for x in leaf for k in x[3].kept_rows]
    same = all(differs(x, run_py(ckpt, text, n, 60)) is None for n, x in enumerate(leaf, 1))
    say("run_spec.leaf", same and any(lf for _, lf in kept), f"17 lengths the same {same}; rounds that kept a leaf {sum(lf for _, lf in kept)}")
    keep, gen.MAX_POS = gen.MAX_POS, 0
    try:
        r = run_py(ckpt, text, 10, 9, "--spec", "--conf", "0", lazy=False)
        caught("run_spec.no_room_check", differs(r, run_py(ckpt, text, 10, 9)) is not None, r if isinstance(r, str) else "ran")
    finally:
        gen.MAX_POS = keep


def check_no_efforts(ckpt):
    """A model whose model.json lists no "efforts": an effort, from any endpoint or the server's defaults, turns thinking on where it
    does on another model, without a level; one line says so, and nothing is refused. What a request thinks when it gives neither thinking nor an effort: the server's defaults, else no
    thinking."""
    import io
    import serve
    M = serve.model_registry.MODELS["qwen4_exp"]
    m = [{"role": "user", "content": "count with me"}]
    ad = {"thinking": {"type": "adaptive"}}
    asks = [("/v1/chat/completions", {"messages": m, "reasoning_effort": "high"}, "thinking"),
            ("/v1/chat/completions", {"messages": m, "chat_template_kwargs": {"reasoning_effort": "nonsense"}}, "thinking"),
            ("/v1/responses", {"input": m, "reasoning": {"effort": "high"}}, "thinking"),
            ("/v1/messages", {"messages": m, "reasoning_effort": "high"}, "thinking"),
            ("/v1/messages", {"messages": m, **ad, "output_config": {"effort": "max"}}, "thinking"),
            ("/v1/messages", {"messages": m, "output_config": {"effort": "max"}}, "chat")]
    plain = [("/v1/chat/completions", {"messages": m}), ("/v1/responses", {"input": m}), ("/v1/messages", {"messages": m})]
    seen, real = [], serve.Engine.chat

    def chat_seen(self, req, *a, **k):
        seen.append(self.think_of(req))
        return real(self, req, *a, **k)

    def ask(e, path, body):
        h = Http(e)
        try:
            seen.clear()
            c, _ = h.post(path, {**({"model": "m"} if path == "/v1/messages" else {}), "max_output_tokens" if path == "/v1/responses" else "max_tokens": 8, **body})
            return c, seen[0] if seen else None
        finally:
            h.close()
    serve.Engine.chat, had = chat_seen, M.pop("efforts")
    try:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            e = make_engine(ckpt)
            got = [ask(e, p, b) for p, b, _ in asks]
            e.default_kwargs = {"reasoning_effort": "medium"}
            got_default = [ask(e, p, b) for p, b in plain]
        lines = [x for x in err.getvalue().splitlines() if "no reasoning efforts" in x]
    finally:
        M["efforts"] = had
    try:
        e = make_engine(ckpt)
        neither = {}
        for name, d in (("none", {}), ("on", {"enable_thinking": True}), ("medium", {"reasoning_effort": "medium"}), ("off", {"enable_thinking": False})):
            e.default_kwargs = d
            neither[name] = [ask(e, p, b) for p, b in plain]
        e.default_kwargs = {}
        refused = ask(e, "/v1/chat/completions", {"messages": m, "reasoning_effort": "high"})  # this model's template has no "high": as before
    finally:
        serve.Engine.chat = real
    say("no_efforts.thinks_without_a_level", got == [(200, w) for *_, w in asks] and got_default == [(200, "thinking")] * 3, f"{got} {got_default}")
    say("no_efforts.said_once", len(lines) == 1 and "'high' is read as thinking on, without a level" in lines[0], f"{lines}")
    say("no_efforts.neither_given", neither == {"none": [(200, "chat")] * 3, "on": [(200, "thinking")] * 3, "medium": [(200, "thinking:medium")] * 3,
                                                "off": [(200, "chat")] * 3}, f"{neither}")
    say("no_efforts.levels_still_checked", refused[0] == 400, f"{refused}")


# ---- --server-dev-mode: the test endpoints /v1/stbl/stats and /v1/stbl/turn, off unless it is given
def check_dev_mode(ckpt):
    import http.client
    import serve
    from unittest import mock
    P, H = mock.patch.object, serve.Handler
    m = [SYS, {"role": "user", "content": "hello"}]

    def ask(h, method, path, body=None, headers=None):
        """(status, headers but the date, body) of one request."""
        c = http.client.HTTPConnection("127.0.0.1", h.httpd.server_address[1], timeout=30)
        c.request(method, path, body if isinstance(body, bytes) or body is None else json.dumps(body), headers or {})
        r = c.getresponse()
        got = r.status, sorted((k, v) for k, v in r.getheaders() if k != "Date"), r.read()
        c.close()
        return got

    def rows(h, headers=None):
        """What each of the two answers to every body, and what a path that is not there answers to it; what they did to the engine."""
        e = h.eng_
        before = list(e.fake.seq), dict(e.counters), sorted(e.sessions), e.cur and e.cur.sid
        turn = [{"ids": [BASE + 97], "conversation_id": "c1"}, {"ids": [BASE + 97], "conversation_id": "c1", "new": True, "max_tokens": 4}, {"ids": "x"}, {}, [], b"{"]
        got = [(ask(h, "GET", p, None, headers), ask(h, "GET", "/v1/nothing", None, headers)) for p in ("/v1/stbl/stats", "/v1/stbl/stats?a=1")]
        got += [(ask(h, "POST", "/v1/stbl/turn", b, headers), ask(h, "POST", "/v1/nothing", b, headers)) for b in turn]
        return got, before == (list(e.fake.seq), dict(e.counters), sorted(e.sessions), e.cur and e.cur.sid)

    def server():
        e = make_engine(ckpt)
        h = Http(e)
        h.eng_ = e
        ask(h, "POST", "/v1/chat/completions", {"messages": m, "max_tokens": 6, "conversation_id": "c1"})
        return e, h
    with P(serve, "rss", lambda: 0):  # (rss reads /proc: Linux)
        e, h = server()
        try:
            got, same = rows(h)
            say("dev_mode.off_not_there", same and all(a == b for a, b in got) and [a[0] for a, _ in got] == [404] * 6 + [400] * 2,
                f"{[a[0] for a, _ in got]}, as /v1/nothing {[a == b for a, b in got]}; the engine and the conversation as they were {same}")
            with P(H, "api_key", "k"):
                no, _ = rows(h)
                key, same = rows(h, {"Authorization": "Bearer k"})
            say("dev_mode.off_with_a_key", same and all(a == b for a, b in no + key) and {a[0] for a, _ in no} == {401} and key[0][0][0] == key[2][0][0] == 404,
                f"without the key {sorted({a[0] for a, _ in no})}, with it {[a[0] for a, _ in key]}")
            ans = json.loads(ask(h, "POST", "/v1/chat/completions", {"messages": m + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "more"}],
                                                                      "max_tokens": 6, "conversation_id": "c1"})[2])
            drop = [json.loads(ask(h, "POST", "/v1/stbl/drop", {"conversation_id": "c1"})[2]) for _ in range(2)]
            say("dev_mode.off_others", ans["stbl"]["how"].startswith("resumed") and drop == [{"dropped": True}, {"dropped": False}],
                f"the conversation goes on: {ans['stbl']['how']}; /v1/stbl/drop twice: {drop}")
        finally:
            h.close()
        e, h = server()
        try:
            with P(H, "dev_mode", True):
                caught("dev_mode.always_there", not all(a == b for a, b in rows(h)[0]), "with the switch, not as a path that is not there")
                ask(h, "POST", "/v1/chat/completions", {"messages": m, "max_tokens": 6, "conversation_id": "a-secret-id"})
                c, _, stats = ask(h, "GET", "/v1/stbl/stats")
                t = json.loads(ask(h, "POST", "/v1/stbl/turn", {"ids": [BASE + 97], "max_tokens": 4, "conversation_id": "a-secret-id", "new": True})[2])
                empty = (e.drop("a-secret-id"), json.loads(ask(h, "GET", "/v1/stbl/stats")[2])["current"])[1]
            say("dev_mode.on", c == 200 and json.loads(stats)["current"] is True and b"a-secret-id" not in stats and empty is False and t["conversation_id"] == "a-secret-id" and t["ids"],
                f"stats {c}, current {json.loads(stats)['current']}, none held {empty}, its id in them {b'a-secret-id' in stats}; turn {len(t['ids'])} tokens")
        finally:
            h.close()
    # the command line: main() up to the port
    seen, keep = {}, {k: H.__dict__[k] for k in ("api_key", "heartbeat_s", "loopback", "allow_hosts", "max_body", "max_n", "timeout", "resp_store", "strict_tools",
                                                 "slot_dir", "dev_mode", "trim")}
    for flag in ([], ["--server-dev-mode"]):
        lines = []

        def port(addr, handler):
            seen[bool(flag)] = handler.dev_mode, [x for x in lines if "dev-mode" in x]
            raise OSError(1, "stop here")
        with P(serve, "ThreadingHTTPServer", port), P(serve, "log", lines.append), P(serve.run, "noswap", lambda: None), P(serve.run, "check_lib", lambda *a: None), \
                P(serve.run, "raise_memlock", lambda: None), P(serve.backends, "choose", lambda *a: "x.so"), P(serve, "give_back", lambda: None), \
                P(sys, "argv", ["serve.py", "--model", ckpt, *flag]), mock.patch.dict(os.environ), P(serve, "NAMES", None), P(serve, "MODEL", None), P(serve, "CKPT", ckpt):
            env = {k for k in os.environ if k.startswith("STBL_")}
            try:
                serve.main()
            except SystemExit:
                pass
            seen["env", bool(flag)] = {k for k in os.environ if k.startswith("STBL_")} - env
    for k, v in keep.items():
        setattr(H, k, v)
    say("dev_mode.option", seen[False] == (False, []) and seen[True][0] is True and len(seen[True][1]) == 1 and seen["env", False] == seen["env", True],
        f"default {seen[False]}; given {seen[True]}; no STBL_ variable of its own {seen['env', False] == seen['env', True]}")


def check_many_connections(ckpt):
    """Handler.alive on a connection whose descriptor is past 1,023 (a server with that many open): true while the client is there,
    with nothing sent and with a request's bytes waiting (which stay), false once it has closed."""
    import resource
    import select
    import serve
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 1200), hard))

    def states(alive):
        a, b = socket.socketpair()
        with a, b, socket.socket(fileno=os.dup2(b.fileno(), 1100)) as c:
            b.close()
            h = types.SimpleNamespace(connection=c, dead=False)
            got = [alive(h)]
            a.sendall(b"x")
            got += [alive(h), c.recv(1) == b"x"]
            a.close()
            return got + [alive(h), h.dead]

    def with_select(h):  # counter-example
        try:
            if select.select([h.connection], [], [], 0)[0] and h.connection.recv(1, socket.MSG_PEEK) == b"":
                h.dead = True
        except (OSError, ValueError):
            h.dead = True
        return not h.dead
    try:
        got, old = states(serve.Handler.alive), states(with_select)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    say("many_connections.alive", got == [True, True, True, False, True], f"descriptor 1100: {got}")
    caught("many_connections.select", old != got, f"{old}")


def check_turn_gone(ckpt):
    """/v1/stbl/turn on a conversation whose engine state is gone (dropped, its file on disk removed or cut, taken back to its checkpoint by another
    request that could not load it): 404, nothing fed, no empty conversation left; the others and one that is there go on."""
    import serve
    import session_files
    from unittest import mock
    ids, more, keep = [BASE + 97 + i % 20 for i in range(60)], [BASE + 70, BASE + 71], serve.Handler.dev_mode
    user = lambda t: {"role": "user", "content": t}  # noqa: E731

    def turn(h, sid, x, **kw):
        c, r = h.post("/v1/stbl/turn", {"ids": x, "max_tokens": 5, **({"conversation_id": sid} if sid else {}), **kw})
        return c, r.get("ids"), (r.get("stats") or {}).get("prompt_tokens"), (r.get("error") or {}).get("message", "")

    def two(budget=0.5):
        e = make_engine(ckpt, budget_gib=budget, prefix_min=10 ** 6)
        if budget < 0.1:
            e.store.spill = session_files.Spill(os.path.join(tempfile.mkdtemp(prefix="stbl-test-turn-"), "sessions"), 1 << 20)
        h = Http(e)
        return e, h, [turn(h, "a", ids, new=True), turn(h, "b", ids[:30], new=True)]

    def there():
        """The reference: a and b gone on with, both states there; and without an id."""
        e, h, first = two()
        got = turn(h, "a", more), turn(h, "b", more), turn(h, None, more), turn(h, None, more, new=True)
        h.close()
        return first, got

    def case(how):
        e, h, _ = two(64 / 2 ** 30 if how.startswith("file") else 0.5)
        try:
            if how == "dropped":
                h.post("/v1/stbl/drop", {"conversation_id": "a"})
            elif how == "never there":
                e.drop("a")
            elif how.startswith("file"):
                path = e.store.get("a").disk[0]
                os.remove(path) if how == "file gone" else os.truncate(path, 8)
            else:  # a conversation of messages, its checkpoint not loaded for a request without an id
                m = [SYS, user("the weather? " * 20)]
                h.post("/v1/chat/completions", {"messages": m, "max_tokens": 24, "conversation_id": "a"})
                real = e.load_state

                def once(*_):
                    e.load_state = real
                    e.lib.stbl_reset(e.m)
                    raise RuntimeError("stbl: load_state failed")
                e.load_state = once
                code = h.post("/v1/chat/completions", {"messages": [*m, {"role": "assistant", "content": "An answer."}, user("and then?")], "max_tokens": 4})[0]
                assert code == 500 and e.load_state == real
            before = {s: len(x.hist) for s, x in e.sessions.items()}
            n = len(e.fake.seq)
            got = turn(h, "a", more)
            left = {s: len(x.hist) for s, x in e.sessions.items()}
            fed = e.cur is not None and e.cur.sid == "a" and len(e.fake.seq) > n
            again = turn(h, "a", ids, new=True), turn(h, "b", more)
            return got, not fed and "a" not in {s for s, k in left.items() if s not in before or not k and before[s]}, again
        finally:
            h.close()
    serve.Handler.dev_mode = True
    try:
        first, (a, b, none, none_new) = there()
        say("turn_gone.there", {x[0] for x in (*first, a, b, none, none_new)} == {200} and a[2] == len(ids) + 5 + 1 + 2 and b[2] == 30 + 5 + 1 + 2 and none[2] == none_new[2] == 2, f"prompt tokens {a[2]}, {b[2]}, without an id {none[2]}")
        hows = ("dropped", "never there", "file gone", "file cut", "checkpoint not loaded")
        got = {how: case(how) for how in hows}
        bad = [(k, x) for k, x in got.items() if not (x[0][0] == 404 and '"new": true' in x[0][3] and x[1] and x[2][0][:3] == first[0][:3] and (k == "checkpoint not loaded" or x[2][1][:3] == b[:3]))]
        say("turn_gone.refused", not bad, f"{len(hows)} ways; {bad[:2]}; {got['dropped'][0][3]}")
    finally:
        serve.Handler.dev_mode = keep


# ---- freed memory handed back (Handler.trim): once by each POST that worked on the engine, not at all by the others
def give_back_rows(ckpt, eng, httpd, tag):
    """Every kind of POST on eng's server, one at a time: how often each called Handler.trim, counted in its own thread."""
    import http.client
    import shutil
    from unittest import mock

    import serve
    import session_files
    H, ends, mine, held, lines = httpd.RequestHandlerClass, [], threading.local(), [], []
    do_post = serve.Handler.do_POST
    port = httpd.server_address[1]

    def trim(pad):
        mine.n += 1
        held.append(bool(getattr(eng, "active", 0) or eng.running))

    def counted(real):
        def do_POST(self):
            mine.n = 0
            try:
                real(self)
            finally:
                ends.append(mine.n)
        return do_POST

    def wait(n):
        t0 = time.monotonic()
        while len(ends) < n and time.monotonic() - t0 < 30:
            time.sleep(0.005)
        got, ends[:] = list(ends), []
        return got

    def post(path, body, leave=None, length=None, reset=False):
        """The status (None: no reply) of one POST on its own connection; leave: the client goes that many seconds after sending
        (reset: its connection is reset, so a reply cannot be written)."""
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        with socket.create_connection(("127.0.0.1", port), timeout=30) as c:
            if reset:
                c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            c.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(data) if length is None else length}\r\nConnection: close\r\n\r\n".encode() + data)
            if leave is not None:
                time.sleep(leave)
                return None
            raw = b""
            while b := c.recv(65536):
                raw += b
        return int(raw.split(b" ", 2)[1]) if raw else None

    def row(name, want, code, *a, patch=(), **k):
        with contextlib.ExitStack() as st:
            for p in patch:
                st.enter_context(p)
            c = post(*a, **k)
            got = wait(1)
        say(f"give_back.{tag}.{name}", got == [want] and c == code, f"status {c}, handed back {got}")

    def P(name, value):
        return mock.patch.object(H, name, value)
    u = [SYS, {"role": "user", "content": "hello"}]
    q = {"messages": u, "max_tokens": 6}
    CHAT, slots = "/v1/chat/completions", os.path.join(tempfile.mkdtemp(prefix="stbl-test-give-"), "slots")
    short = [mock.patch.object(serve, "mem_left", lambda: 100 << 20), mock.patch.object(eng, "tok_bytes", 1e9)]  # any text is too much
    img = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]
    with contextlib.ExitStack() as st:
        for p in (P("dev_mode", True), P("trim", staticmethod(trim)), P("do_POST", counted(do_post)), P("slot_dir", slots), mock.patch.object(serve, "log", lines.append),
                  mock.patch.object(serve, "rss", lambda: 0)):  # (rss reads /proc: Linux)
            st.enter_context(p)
        # answered
        row("chat", 1, 200, CHAT, {**q, "conversation_id": "g1"})
        row("chat_stream", 1, 200, CHAT, {**q, "stream": True})
        row("chat_tools", 1, 200, CHAT, {**q, "tools": TOOLS})
        row("completions", 1, 200, "/v1/completions", {"prompt": "hello", "max_tokens": 6})
        row("messages", 1, 200, "/v1/messages", {"messages": u[1:], "max_tokens": 6})
        row("messages_stream", 1, 200, "/v1/messages", {"messages": u[1:], "max_tokens": 6, "stream": True})
        row("responses", 1, 200, "/v1/responses", {"input": "hello", "max_output_tokens": 6})
        row("turn", 1, 200, "/v1/stbl/turn", {"ids": [BASE + 97, BASE + 98], "max_tokens": 6, "conversation_id": "g2", "new": True})
        row("turn_not_there", 0, 404, "/v1/stbl/turn", {"ids": [BASE + 97, BASE + 98], "max_tokens": 6, "conversation_id": "g-none"})
        # the client leaves while its prompt is prefilled, or in the middle of its answer
        eng.model.bias[0] = -50.0  # (no end token)
        for name, delay in (("left_in_prefill", ("prefill_delay", 0.6)), ("left_in_answer", ("step_delay", 0.02))):
            lines.clear()
            with mock.patch.object(eng.fake, *delay):
                post(CHAT, {**q, "max_tokens": 1500, "stream": True}, leave=0.3)
                got = wait(1)
            say(f"give_back.{tag}.{name}", got == [1] and any('"stopped": "client left"' in x for x in lines), f"handed back {got}; {str(lines)[-160:]}")
        # the same, not streamed, its connection reset; or all of its answer made before the reply cannot be written
        for name, delay, n, patch in (("reset_in_prefill", ("prefill_delay", 0.6), 1500, ()), ("reset_in_answer", ("step_delay", 0.02), 1500, ()),
                                      ("reply_unwritten", ("step_delay", 0.02), 40, [P("alive", lambda self: True)])):
            lines.clear()
            with contextlib.ExitStack() as s2:
                for p in (mock.patch.object(eng.fake, *delay), *patch):
                    s2.enter_context(p)
                post(CHAT, {**q, "max_tokens": n, "conversation_id": "g5"}, leave=0.3, reset=True)
                got = wait(1)
            say(f"give_back.{tag}.{name}", got == [1] and any('"stopped": "client left"' in x for x in lines) == (not patch) and eng.store.get("g5") is not None,
                f"handed back {got}; {str(lines)[-160:]}")
        eng.model.bias[0] = -1.5
        # an error once it has the engine
        row("error_400", 1, 400, CHAT, {**q, "max_tokens": 10 ** 6})
        row("error_400_image", 1, 400, CHAT, {"messages": img, "max_tokens": 6})
        row("error_400_temperature", 1, 400, CHAT, {**q, "temperature": "hot"})
        row("error_400_completions", 1, 400, "/v1/completions", {"prompt": "hello", "logprobs": 50})
        row("error_400_empty_prompt", 1, 400, "/v1/completions", {"prompt": ""})
        row("error_400_text_over_ctx", 1, 400, CHAT, {"messages": [{"role": "user", "content": "y" * 5000}]}, patch=[mock.patch.object(eng, "tok_chars", 1)])
        row("error_400_text_memory", 1, 400, CHAT, q, patch=short)
        row("error_400_images", 1, 400, CHAT, {"messages": img, "max_tokens": 6}, patch=[mock.patch.object(eng, "max_images", 0)])
        row("error_500", 1, 500, CHAT, q, patch=[mock.patch.object(eng, "chat", mock.Mock(side_effect=RuntimeError("engine fault")))])
        # conversations saved, restored, dropped
        os.makedirs(slots)
        row("save", 1, 200, "/slots/g1?action=save", {"filename": "s1"})
        row("save_fails", 1, 500, "/slots/g1?action=save", {"filename": "s4"}, patch=[mock.patch.object(session_files, "save", mock.Mock(side_effect=OSError(28, "no space")))])
        row("save_fails_engine", 1, 500, "/slots/g1?action=save", {"filename": "s4"}, patch=[mock.patch.object(session_files, "save", mock.Mock(side_effect=RuntimeError("stbl: save_state failed")))])
        row("save_unknown", 0, 404, "/slots/nobody?action=save", {"filename": "s4"})
        for f in ("s2", "s3"):
            for ext in (".json", ".state"):
                shutil.copyfile(f"{slots}/s1{ext}", f"{slots}/{f}{ext}")
        data = json.load(open(f"{slots}/s2.json"))
        with open(f"{slots}/s2.json", "w") as f:
            json.dump({**data, "lib_md5": "0" * 32}, f)
        flip_token_byte(f"{slots}/s3.state")
        row("restore", 1, 200, "/slots/g3?action=restore", {"filename": "s1"})
        row("restore_other_build", 1, 400, "/slots/g4?action=restore", {"filename": "s2"})
        row("restore_checksum", 1, 400, "/slots/g4?action=restore", {"filename": "s3"})
        row("restore_too_long", 1, 400, "/slots/g4?action=restore", {"filename": "s1"}, patch=[mock.patch.object(eng, "max_len", lambda: 1)])
        row("restore_no_file", 0, 404, "/slots/g4?action=restore", {"filename": "none"})
        row("slots_action", 0, 400, "/slots/g1?action=jump", {})
        row("slots_filename", 0, 400, "/slots/g1?action=save", {"filename": "../x"})
        row("slots_no_dir", 0, 501, "/slots/g1?action=save", {"filename": "s1"}, patch=[P("slot_dir", None)])
        row("erase", 1, 200, "/slots/g3?action=erase", {})
        row("erase_unknown", 0, 200, "/slots/g3?action=erase", {})
        row("drop", 1, 200, "/v1/stbl/drop", {"conversation_id": "g1"})
        row("drop_unknown", 0, 200, "/v1/stbl/drop", {"conversation_id": "g1"})
        # the tokenizer alone
        row("tokenize", 0, 200, "/tokenize", {"content": "hello"})
        row("tokenize_memory", 0, 400, "/tokenize", {"content": "hello"}, patch=short)
        row("detokenize", 0, 200, "/detokenize", {"tokens": [BASE + 97]})
        row("count_tokens", 0, 200, "/v1/messages/count_tokens", {"messages": u[1:], "max_tokens": 6})
        # never its turn
        with eng.exclusive(request=False):
            post(CHAT, q, leave=0.3)
            got = wait(1)
        say(f"give_back.{tag}.left_in_queue", got == [0], f"handed back {got}")
        row("gone_at_its_turn", 0, None, CHAT, q, patch=[P("alive", lambda self: False)])
        if hasattr(eng, "max_queue"):  # (--parallel N's)
            row("queue_full", 0, 503, CHAT, q, patch=[mock.patch.object(eng, "busy", lambda: True)])
        row("loading", 0, 503, CHAT, q, patch=[P("eng", None)])
        row("closing", 0, 503, CHAT, q, patch=[mock.patch.object(eng, "closing", True)])
        # refused at the door
        row("no_key", 0, 401, CHAT, q, patch=[P("api_key", "k")])
        row("too_big", 0, 413, CHAT, q, patch=[P("max_body", 8)])
        row("too_big_for_memory", 0, 413, CHAT, q, patch=[mock.patch.object(serve, "mem_left", lambda: 30)])
        row("too_many_elements", 0, 413, CHAT, {**q, "stop": ["x"] * 1000}, patch=[mock.patch.object(serve, "mem_left", lambda: 50000)])
        row("not_json", 0, 400, CHAT, b"{")
        row("not_object", 0, 400, CHAT, [])
        row("path", 0, 404, "/v1/nothing", q)
        row("no_messages", 0, 400, CHAT, {"max_tokens": 6})
        row("empty_messages", 0, 400, CHAT, {"messages": []})
        row("tools", 0, 400, CHAT, {**q, "tools": ["x"]})
        post(CHAT, q, leave=0.05, length=10 ** 4)
        got = wait(1)
        say(f"give_back.{tag}.body_cut", got == [0], f"handed back {got}")
        # GET and DELETE
        n = len(held)
        for method, path in (("GET", "/health"), ("GET", "/v1/models"), ("GET", "/metrics"), ("GET", "/v1/stbl/stats"), ("DELETE", "/v1/responses/none")):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            c.request(method, path)
            c.getresponse().read()
            c.close()
        say(f"give_back.{tag}.get_delete", len(held) == n and not ends, f"handed back {len(held) - n}")

        def one_connection():
            """A question, then five /tokenize, on one connection (one Handler serves them all)."""
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            socks = set()
            for path, body in [(CHAT, q)] + [("/tokenize", {"content": "hello"})] * 5:
                c.request("POST", path, json.dumps(body))
                socks.add(c.sock.getsockname())
                c.getresponse().read()
            got = wait(6)
            c.close()
            return got, len(socks)
        keep_open = P("protocol_version", "HTTP/1.1")  # (serve's own HTTP/1.0 replies end the connection)
        with keep_open:
            got = one_connection()
        say(f"give_back.{tag}.one_connection", got == ([1, 0, 0, 0, 0, 0], 1), f"handed back {got[0]} on {got[1]} connection(s)")

        def not_cleared(self):  # counter-example: the last request's mark kept
            try:
                self.take_post()
            finally:
                if self.trim and self.worked:
                    self.trim(0)
        with keep_open, P("do_POST", counted(not_cleared)):
            got = one_connection()
        caught(f"give_back.{tag}.mark_kept", got == ([1] * 6, 1), f"handed back {got[0]}")

        def two_connections():
            """A question, and five /tokenize on another connection from the middle of its answer on: {path: how often each handed back}."""
            by = {CHAT: [], "/tokenize": []}

            def told(self):
                mine.n = 0
                try:
                    do_post(self)
                finally:
                    by[self.path].append(mine.n)
            with P("do_POST", told), P("trim", staticmethod(lambda pad: setattr(mine, "n", mine.n + 1))), keep_open, mock.patch.object(eng.fake, "step_delay", 0.02):
                a = threading.Thread(target=post, args=(CHAT, {**q, "max_tokens": 60, "min_tokens": 60}))
                a.start()
                t0 = time.monotonic()
                while not (getattr(eng, "active", 0) or eng.running) and time.monotonic() - t0 < 30:
                    time.sleep(0.002)
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                for _ in range(5):
                    c.request("POST", "/tokenize", json.dumps({"content": "hello"}))
                    c.getresponse().read()
                a.join()
                while sum(map(len, by.values())) < 6 and time.monotonic() - t0 < 30:
                    time.sleep(0.005)
                c.close()
            return by
        got = two_connections()
        say(f"give_back.{tag}.two_connections", got == {CHAT: [1], "/tokenize": [0] * 5}, f"handed back {got}")
        mark = [False]  # counter-example: one mark for all connections
        with P("worked", property(lambda self: mark[0], lambda self, v: mark.__setitem__(0, v))):
            got = two_connections()
        caught(f"give_back.{tag}.one_mark", got[CHAT] == [0], f"handed back {got}")
        say(f"give_back.{tag}.engine_free", held and not any(held), f"{len(held)} in all, {sum(held)} of them while a request had the engine")


def check_give_back(ckpt):
    eng = make_engine(ckpt)
    h = Http(eng)
    try:
        give_back_rows(ckpt, eng, h.httpd, "one")
    finally:
        h.close()


def check_time_parts(ckpt):
    """st["setup_s"] + st["prefill_s"] is the time to the first token, each what the calls made before it took: serve's clock moves
    only in the template (0.25 s a call), the tokenizer (0.5 s), a state saved (3 s) or loaded (5 s) and a prefill (7 s and 10 ms a token)."""
    import serve
    from unittest import mock

    def engine(**kw):
        e = make_engine(ckpt, **kw)
        e.now, e.calls = [1000.0], []

        def timed(obj, name, kind, secs):
            real = getattr(obj, name)

            def call(*a, **k):
                s = secs(*a)
                e.now[0] += s
                e.calls.append((kind, s, a[2] if kind == "fed" else 0))
                return real(*a, **k)
            setattr(obj, name, call)
        timed(e, "enc", "setup", lambda *a: 0.25)
        timed(e.tok, "encode", "setup", lambda *a: 0.5)
        timed(e.lib, "stbl_state_save", "setup", lambda *a: 3.0)
        timed(e.lib, "stbl_state_load", "setup", lambda *a: 5.0)
        timed(e.lib, "stbl_prefill", "fed", lambda m, arr, n, lg: 7.0 + 0.01 * n)
        return e

    saves = lambda calls: sum(s == 3.0 for _, s, _ in calls)  # noqa: E731

    def ask(e, msgs, sid, alive=None, patch=contextlib.nullcontext(), wait=0.0, **kw):
        """(whether the parts are those of the calls, how the turn went on, what was seen, the message to send back); wait: of
        each state saved, the seconds that went by waiting for other requests"""
        first, n0, t0 = [], len(e.calls), e.now[0]
        clock = argparse.Namespace(**{**{k: getattr(time, k) for k in dir(time) if k[0] != "_"}, "time": lambda: e.now[0]})
        req = {"messages": msgs, "max_tokens": 12, **kw}
        with mock.patch.object(serve, "time", clock), patch:
            out, st = e.chat(req, sid, lambda o: first or first.append((e.now[0], len(e.calls))), True, alive)
        t1, n1 = first[0] if first else (e.now[0], len(e.calls))  # (a turn stopped in its prefill gives no token)
        did = e.calls[n0:n1]
        want = [sum(s for k, s, _ in did if k == kind) for kind in ("setup", "fed")]
        want[0] -= wait * saves(did)
        got = [st.get("setup_s", -1), st["prefill_s"]]
        ok = (all(abs(g - w) < 0.002 for g, w in zip(got, want)) and abs(sum(got) + wait * saves(did) - (t1 - t0)) < 0.003
              and st["prefill_tokens"] == sum(n for _, _, n in did))
        msg = e.parse(out, e.think_of(req))
        return (ok, st["how"], f"{st['how']}: setup, fed {got} s of {want}, in all {t1 - t0:.2f} s, {st['prefill_tokens']} tokens fed "
                f"(checkpoint_s {st['checkpoint_s']})",
                {"role": "assistant", "content": msg.get("content") or ""}, st)
    u = lambda t: {"role": "user", "content": t}  # noqa: E731

    def turns(e, think="thinking"):
        """[(name, how expected, ask's)]: a new conversation, its next message, another conversation, back to the first."""
        script(e, "hmm\n</think>\n\nAnswer one.")
        m = [SYS, u("question one")]
        a = ask(e, m, "a", thinking_mode=think, max_tokens=40)
        script(e, None)
        m = m + [a[3], u("question two")]  # (without its reasoning: the history goes on from the checkpoint)
        b = ask(e, m, "a", thinking_mode=think)
        c = ask(e, [SYS, u("another conversation")], "b", thinking_mode=think)
        d = ask(e, m + [b[3], u("question three")], "a", thinking_mode=think)
        return [("new", "fresh, prefix new", a), ("checkpoint", "resumed at checkpoint", b), ("prefix_hit", "fresh, prefix hit", c),
                ("back_to_the_first", "resumed", d)]
    e = engine()
    for name, how, r in turns(e):
        say(f"time_parts.{name}", r[0] and r[1].startswith(how), r[2])
    e = engine()  # the client leaves once the checkpoint is saved (the second state: the system prompt's is the first), before the last piece
    e.chunk_s = 1.0
    r = ask(e, [SYS, u("a long message " * 200)], "s", lambda: saves(e.calls) < 2)
    say("time_parts.stopped_in_the_prefill", r[0] and r[4]["checkpoint_s"] == 3 and 0 < r[4].get("prefill_stopped", 0) < r[4]["prefill_tokens"], r[2])
    r = ask(e, [SYS, u("a long message " * 200), {"role": "assistant", "content": ""}, u("go on")], "s")
    say("time_parts.after_the_stop", r[0], r[2])
    e = engine()
    script(e, "a long thought " * 8)
    r = ask(e, [SYS, u("think")], "t", thinking_mode="thinking", thinking_budget=6, max_tokens=300)
    say("time_parts.thinking_budget", r[0] and r[4]["think_budget"]["closed"], r[2])
    e = engine(marks=True)  # several checkpoints in one prefill (the first conversation measures how far apart)
    for sid, text in (("m", "first"), ("n", "second")):
        n0 = len(e.calls)
        r = ask(e, [u(f"{text} {i}") if i % 2 == 0 else {"role": "assistant", "content": f"answer {i}"} for i in range(7)], sid, wait=1.0,
                patch=mock.patch.object(serve.Engine, "waited", lambda self: 1.0 * saves(e.calls), create=True))
    say("time_parts.several_checkpoints", r[0] and saves(e.calls[n0:]) >= 4, f"{saves(e.calls[n0:])} states saved; {r[2]}")
    # counter-examples: the system prompt's feeding left out; the checkpoint among the tokens' seconds; a part twice, a part missing
    zero = mock.patch.object(serve.Session, "prefix_s", property(lambda self: 0.0, lambda self, v: None), create=True)
    r = ask(engine(), [SYS, u("question one")], "a", patch=zero)
    caught("time_parts.system_prompt_left_out", not r[0], r[2])
    real = serve.Engine.prefilled
    counted = mock.patch.object(serve.Engine, "prefilled", lambda self, sess, n, pre_s, ck_s, before: real(self, sess, n, pre_s + ck_s, ck_s, before))
    r = ask(engine(), [SYS, u("question one")], "a", patch=counted)
    caught("time_parts.checkpoint_as_prefill", not r[0], r[2])
    for name, by in (("a_part_twice", -3.0), ("a_part_missing", 3.0)):
        at = iter((0.0, by, by, by))
        r = ask(engine(), [SYS, u("question one")], "a", patch=mock.patch.object(serve.Engine, "waited", lambda self: next(at), create=True))
        caught(f"time_parts.{name}", not r[0], r[2])


def check_one_prefill(ckpt):
    """The tokens and seconds a request prefilled are one pair of numbers: over requests of every kind, the prefill_tokens and
    prefill_s of the log lines add up to /metrics' totals, and those are what the library was given and took."""
    import serve
    import urllib.request
    from unittest import mock
    P, u = mock.patch.object, lambda t: {"role": "user", "content": t}

    def totals(patch=contextlib.nullcontext()):
        eng, logs, did = make_engine(ckpt), [], []
        real, save, asked = eng.lib.stbl_prefill, eng.lib.stbl_state_save, []

        def prefill(m, arr, n, lg):
            t0 = time.time()
            time.sleep(0.01)
            r = real(m, arr, n, lg)
            did.append((n, time.time() - t0))
            return r
        eng.lib.stbl_prefill = prefill
        eng.lib.stbl_state_save = lambda *a: (time.sleep(0.1), save(*a))[1]
        h = Http(eng)
        try:
            with P(serve.Handler, "dev_mode", True), P(serve, "log", logs.append), P(serve, "rss", lambda: 0), patch:
                m = [SYS, u("one")]
                for path, body in (("/v1/chat/completions", {"messages": m, "conversation_id": "a"}),  # a new system prompt snapshot
                                   ("/v1/chat/completions", {"messages": m + [{"role": "assistant", "content": "x"}, u("two")], "conversation_id": "a"}),
                                   ("/v1/chat/completions", {"messages": [SYS, u("three")]}), ("/v1/messages", {"messages": [u("four")]}),
                                   ("/v1/responses", {"input": "five", "max_output_tokens": 8}), ("/v1/completions", {"prompt": "six"}),
                                   ("/v1/stbl/turn", {"ids": FakeTok().encode("seven"), "conversation_id": "t", "new": True})):
                    c, r = h.post(path, {**({} if "input" in body else {"max_tokens": 8}), **body})
                    assert c == 200, (path, c, r)
                n0 = len(did)
                script(eng, "a long thought " * 8)
                c, r = h.post("/v1/chat/completions", {"messages": [u("think")], "thinking_mode": "thinking", "thinking_budget": 6, "max_tokens": 300})
                assert c == 200 and r["stbl"]["think_budget"]["closed"], r
                script(eng, None)
                closing = did.pop()  # the end of the thinking, fed as if written: no prompt
                eng.chunk_s = 1.0
                with P(serve.Handler, "alive", lambda self: asked.append(1) or len(asked) < 4):  # the client leaves in the prefill
                    h.post("/v1/chat/completions", {"messages": [{"role": "system", "content": "another system prompt " * 9}, u("a long message " * 200)], "max_tokens": 8})
                with urllib.request.urlopen(h.url + "/metrics", timeout=30) as r:
                    got = prom(r.read().decode())
        finally:
            h.close()
        val = lambda n: next((v for (k, _), v in got.items() if k == n), -1)  # noqa: E731
        sts = [json.loads(x[x.index("{"):]) for x in logs if '"prefill_tokens"' in x]
        whole = [s for s in sts if "prefill_stopped" not in s]
        n, s, tol = sum(x["prefill_tokens"] for x in sts), sum(x["prefill_s"] for x in sts), 0.001 * len(sts)
        N, S, hn, hs = (val(k) for k in ("stblarge_prompt_tokens_total", "stblarge_prefill_seconds_total", "stblarge:request_prefill_time_seconds_count",
                                         "stblarge:request_prefill_time_seconds_sum"))
        ok = {"requests": len(sts) == 9 and len(whole) == 8 and n0 < len(did) and closing[0] < 200, "log and totals": n == N and abs(s - S) <= tol,
              "histogram": hn == len(whole) == val("stblarge:prefill_tokens_per_second_count") and abs(hs - sum(x["prefill_s"] for x in whole)) <= tol,
              "tokens fed": N == sum(k for k, _ in did), "their seconds": abs(S - sum(t for _, t in did)) < 0.1, "names": not any(k.startswith("fed_") for x in sts for k in x)}
        return [k for k, v in ok.items() if not v], (f"{len(sts)} requests: log {n} tokens, {s:.3f} s; /metrics {N:g}, {S:.3f}; the library {sum(k for k, _ in did)}, "
                                                      f"{sum(t for _, t in did):.3f}; histogram {hn:g}, {hs:.3f}")
    bad, detail = totals()
    say("one_prefill.log_and_metrics", not bad, f"{detail}{'; wrong: ' + ', '.join(bad) if bad else ''}")
    real, chat0 = serve.Engine.prefilled, serve.Engine.chat

    def two_ways(self, sess, n, pre_s, ck_s, before):
        self.counters["prefill_s"] += ck_s
        return real(self, sess, n, pre_s, ck_s, before)

    def old_names(self, *a, **k):
        out, st = chat0(self, *a, **k)
        return out, {**st, "fed_tokens": st["prefill_tokens"]}
    for name, patch, want in (("checkpoint_counted", P(serve.Engine, "prefilled", lambda self, sess, n, pre_s, ck_s, b: real(self, sess, n, pre_s + ck_s, ck_s, b)), "their seconds"),
                              ("system_prompt_left_out", P(serve.Engine, "prefilled", lambda self, sess, n, pre_s, ck_s, b: real(self, sess, n, pre_s, ck_s, b and 0)), "tokens fed"),
                              ("closing_counted", P(serve.Engine, "prefilled", lambda self, sess, n, pre_s, ck_s, b: real(self, sess, n, pre_s, ck_s, b or 0)), "tokens fed"),
                              ("totals_of_their_own", P(serve.Engine, "prefilled", two_ways), "log and totals"), ("a_second_name", P(serve.Engine, "chat", old_names), "names")):
        bad, detail = totals(patch)
        caught(f"one_prefill.{name}", want in bad, f"wrong: {', '.join(bad)}; {detail}")


# ---- the fields of a chat request, on the formats of the three models
def on_three(checks, ckpt):
    """on_each_format with DeepSeek-V4.1, Qwen3.8 and Qwen4-35B-A3B alone."""
    on_each_format(lambda engs: checks({t: engs[t] for t in ("deepseek_v41", "qwen4_exp", "qwen4_moe")}), ckpt)


def prompt_of(h, m, **kw):
    """The text of the prompt of a chat request with the messages m (/tokenize's)."""
    c, r = h.post("/tokenize", {"messages": m, **kw})
    return FakeTok().decode(r["tokens"]) if c == 200 else f"{c}: {r}"


def check_reasoning_name(ckpt):
    on_three(reasoning_name_checks, ckpt)


def reasoning_name_checks(engs):
    import serve
    E = engs["deepseek_v41"][0].E.chat.E
    real = E.encode_messages  # the stand-in with the reasoning in the prompt, as the checkpoint's has it (tools given, thinking on)
    E.encode_messages = lambda msgs, *a, **k: real([{**m, "content": (m.get("reasoning_content") or "") + "</think>" + m["content"]} if m["role"] == "assistant" else m for m in msgs], *a, **k)
    turn = lambda **r: [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two", **r}, {"role": "user", "content": "three"}]  # noqa: E731

    def rows():
        bad = []
        for t, (e, sp, ends) in engs.items():
            with special_tokens(sp, ends):
                h = Http(e)
                try:
                    p = lambda **r: prompt_of(h, turn(**r), tools=TOOLS, chat_template_kwargs={"enable_thinking": True})  # noqa: E731,B023
                    want, none = p(reasoning_content="my plan"), p()
                    if "my plan" not in want or "my plan" in none:
                        bad.append((t, "reasoning_content", want[-120:]))
                    for name, r, w in (("reasoning", {"reasoning": "my plan"}, want), ("reasoning_content null", {"reasoning": "my plan", "reasoning_content": None}, want),
                                       ("both", {"reasoning": "other", "reasoning_content": "my plan"}, want), ("the same", {"reasoning": "my plan", "reasoning_content": "my plan"}, want),
                                       ("empty reasoning_content", {"reasoning": "my plan", "reasoning_content": ""}, p(reasoning_content="")), ("null", {"reasoning": None}, none)):
                        if p(**r) != w:
                            bad.append((t, name))
                    c, _ = h.post("/v1/chat/completions", {"messages": turn(reasoning="my plan"), "max_tokens": 4, "conversation_id": "r"})
                    if c != 200:
                        bad.append((t, "chat", c))
                finally:
                    h.close()
        return bad
    try:
        bad = rows()
        say("reasoning_name.read", not bad, f"3 formats, 6 ways each; {bad}")
        with put(serve, one_reasoning=lambda m: m):
            bad = rows()
        caught("reasoning_name.not_read", {t for t, n in (x[:2] for x in bad) if n == "reasoning"} == {"deepseek_v41", "qwen4_exp"}, f"{bad}")
    finally:
        E.encode_messages = real


class ByteTok(PartTok):
    """PartTok with the bytes of its two tokens of one character."""

    def token_bytes(self, t):
        return {BASE + 1: b"\xf0\x9f", BASE + 2: b"\x98\x80"}.get(t) or super().token_bytes(t)


def check_lp_bytes(ckpt):
    import json_constraint
    import serve
    from tokenizers import Tokenizer, decoders, models
    chars = json_constraint._bytes_of_unicode()
    t = Tokenizer(models.BPE({c: b for c, b in chars.items()}, []))  # a token a byte, as a byte-level vocabulary writes them
    t.decoder = decoders.ByteLevel()
    t.add_special_tokens(["<|im_end|>"])
    byte = types.SimpleNamespace(t=t, decode=lambda ids: t.decode(list(ids), skip_special_tokens=False))
    e = make_engine(ckpt)
    e.tok = ByteTok()
    text = "a\x01\x02b"

    def got():
        bad = []
        for s in ("\u4f60\u597d", "\U0001f600!", "\U00020bb7 a"):
            ids = list(s.encode()) + [256]
            lp = serve.logprob_entries(byte, [(i, -0.5, [(i, -0.5), (0xE4, -2.0)]) for i in ids])
            if b"".join(bytes(x["bytes"]) for x in lp[:-1]).decode("utf-8", "replace") != s or bytes(lp[-1]["bytes"]) != b"<|im_end|>" or \
                    any(x["top_logprobs"][0]["bytes"] != x["bytes"] or x["top_logprobs"][1]["bytes"] != [0xE4] for x in lp):
                bad.append((s, [x["bytes"] for x in lp]))
        h = Http(e)
        try:
            script(e, text)
            req = {"messages": [{"role": "user", "content": "smile"}], "max_tokens": 20, "logprobs": True, "top_logprobs": 2}
            c = h.post("/v1/chat/completions", req)[1]["choices"][0]
            chunks = [x["choices"][0] for x in h.stream(req)[1] if isinstance(x, dict) and x.get("choices")]
            r = h.post("/v1/responses", {"input": "smile", "max_output_tokens": 20, "top_logprobs": 2})[1]["output"][-1]["content"][0]
        finally:
            script(e, None)
            h.close()
        for name, said, lp in (("chat", c["message"]["content"], c["logprobs"]["content"]),
                               ("stream", "".join(x["delta"].get("content") or "" for x in chunks), [y for x in chunks if x.get("logprobs") for y in x["logprobs"]["content"]]),
                               ("responses", r["text"], r["logprobs"])):
            lp = [x for x in lp if x["token"] != SPECIAL[EOS]]
            if said != "a\U0001f600b" or any(b"".join(bytes(b) for b in bs) != said.encode() for bs in ([x["bytes"] for x in lp], [x["top_logprobs"][0]["bytes"] for x in lp])):
                bad.append((name, said, [x["bytes"] for x in lp]))
        return bad
    bad = got()
    say("lp_bytes.the_text", not bad, f"3 texts of a byte-level vocabulary, 3 replies; {bad}")

    def earlier(tok, lp):
        one = lambda t, v: {"token": tok.decode([t]), "logprob": max(v, -9999.0), "bytes": list(tok.decode([t]).encode("utf-8", "replace"))}  # noqa: E731
        return [{**one(t, v), "top_logprobs": [one(i, w) for i, w in top]} for t, v, top in lp]
    with put(serve, logprob_entries=earlier):
        bad = got()
    caught("lp_bytes.of_the_decoded_token", len(bad) == 6, f"{len(bad)} of 6; {bad[:1]}")


def check_regex_names(ckpt):
    on_three(regex_names_checks, ckpt)


def regex_names_checks(engs):
    import re
    import grammar_constraint
    import responses_api
    import serve
    both = (("regex", "[0-9]{3}", lambda t: re.fullmatch("[0-9]{3}", t)), ("ebnf", 'root ::= "yes" | "no"', lambda t: t in ("yes", "no")))

    def rows():
        bad = []
        for t, (e, sp, ends) in engs.items():
            with special_tokens(sp, ends):
                h = Http(e)
                try:
                    for k, v, ok in both:
                        for api in ("chat", "messages", "responses"):
                            script(e, "nope, never")
                            m = [{"role": "user", "content": "pick"}]
                            if api == "responses":
                                c, r = h.post("/v1/responses", {"input": "pick", "max_output_tokens": 20, k: v})
                                said = "".join(x["text"] for i in r.get("output", []) if i["type"] == "message" for x in i["content"])
                            elif api == "messages":
                                c, r = h.post("/v1/messages", {"messages": m, "max_tokens": 20, k: v})
                                said = "".join(x.get("text", "") for x in r.get("content", []))
                            else:
                                c, r = h.post("/v1/chat/completions", {"messages": m, "max_tokens": 20, k: v})
                                said = r["choices"][0]["message"]["content"] if c == 200 else ""
                            if c != 200 or not ok(said):
                                bad.append((t, k, api, c, said or str(r)[:160]))
                finally:
                    script(e, None)
                    h.close()
        return bad
    bad = rows()
    say("regex_names.taken", not bad, f"3 formats, 3 APIs, 2 names; {bad[:3]}")
    e, sp, ends = engs["qwen4_exp"]
    h = Http(e)
    try:
        two = [h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 4, **q}) for q in
               ({"regex": "a", "guided_regex": "a"}, {"ebnf": 'root ::= "a"', "guided_grammar": 'root ::= "a"'}, {"regex": "a", "ebnf": 'root ::= "a"'}, {"regex": "(?=a)"},
                {"regex": "a", "response_format": {"type": "json_object"}})]
        cmpl = [h.post("/v1/completions", {"prompt": "x", "max_tokens": 4, k: v}) for k, v, _ in both]
    finally:
        h.close()
    say("regex_names.refused", all(c == 400 for c, _ in two) and all("multiple are specified" in r["error"]["message"] for _, r in two[:3]) and
        all(c == 400 and r["error"]["message"].startswith(k) and "regex, ebnf" in r["error"]["message"] for (c, r), (k, _, _) in zip(cmpl, both)), f"{[r['error']['message'][:90] for _, r in two + cmpl]}")
    with put(grammar_constraint, KINDS={k: v for k, v in grammar_constraint.KINDS.items() if k not in ("regex", "ebnf")}), \
            put(responses_api, CHAT_KEYS=tuple(k for k in responses_api.CHAT_KEYS if k not in ("regex", "ebnf"))):
        bad = rows()
    caught("regex_names.ignored", len(bad) == 18, f"{len(bad)} of 18 not held to it; {bad[:1]}")


def check_server_tools(ckpt):
    on_three(server_tools_checks, ckpt)


def server_tools_checks(engs):
    import serve
    web = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}, {"type": "web_fetch_20250910", "name": "web_fetch"}]
    own = {"name": "get_weather", "input_schema": TOOLS[0]["function"]["parameters"]}

    def rows():
        bad = []
        for t, (e, sp, ends) in engs.items():
            with special_tokens(sp, ends):
                h = Http(e)
                try:
                    q = {"messages": [{"role": "user", "content": "what is new?"}]}
                    alone = [h.post(p, {**q, **x, "tools": w}) for w in (web[:1], web[1:], web) for p, x in
                             (("/v1/messages", {"max_tokens": 4}), ("/v1/messages/count_tokens", {}))]
                    n = lambda ts: h.post("/v1/messages/count_tokens", {**q, "tools": ts})[1]  # noqa: E731,B023
                    beside = h.post("/v1/messages", {**q, "max_tokens": 4, "tools": [web[0], own]})[0], n([web[0], own]) == n([own]) != n([])
                    if any(c != 400 or "not supported" not in r["error"]["message"] or "web_" not in r["error"]["message"] for c, r in alone):
                        bad.append((t, "alone", [c for c, _ in alone]))
                    if beside != (200, True) or h.post("/v1/messages", {**q, "max_tokens": 4, "tools": []})[0] != 200:
                        bad.append((t, "beside another", beside))
                finally:
                    h.close()
        return bad
    bad = rows()
    say("server_tools.refused_alone", not bad, f"3 formats; {bad}")
    real = serve.anthropic_messages

    def earlier(req, images=False):
        return real({**req, "tools": [t for t in req.get("tools") or [] if "input_schema" in t]}, images)
    with put(serve, anthropic_messages=earlier):
        bad = rows()
    caught("server_tools.dropped", bool(bad), f"{bad[:1]}")


def check_file_parts(ckpt):
    on_three(file_parts_checks, ckpt)


FILE_PARTS = ({"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "the file"}}, {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERg=="}},
              {"type": "file", "file": {"filename": "a.txt", "file_data": "the file"}}, {"type": "input_file", "file_data": "the file"}, {"type": "made_up", "x": 1})


def file_parts_checks(engs):
    import serve
    ask = {"type": "text", "text": "what does it say?"}
    said = "The PDF specified was not valid"  # the words of Anthropic's API that Claude Code knows: it then leaves the PDF out

    def rows():
        bad = []
        for t, (e, sp, ends) in engs.items():
            with special_tokens(sp, ends):
                h = Http(e)
                try:
                    texts = [{"type": "input_text", "text": "the text"}] if t != "qwen4_exp" else []  # (Qwen3.8's template reads any part with a text)
                    for p in (*FILE_PARTS, *texts):
                        for path in ("/v1/chat/completions", "/v1/messages"):
                            for stream in (False, True):
                                c, r = h.post(path, {"messages": [{"role": "user", "content": [ask, p]}], "max_tokens": 4, "stream": stream}, raw=stream)
                                if c != 400 or t == "deepseek_v41" and f"{p['type']} parts: the server takes text and images" not in r["error"]["message"]:
                                    bad.append((t, p["type"], path, stream, c))
                                if (said in str(r)) != (p is FILE_PARTS[1] and path == "/v1/messages"):
                                    bad.append((t, "the PDF's words", p["type"], path, stream))
                    inside = [{"role": "user", "content": "read it"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "c0", "name": "get_weather", "input": {}}]},
                              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c0", "content": [ask, FILE_PARTS[0]]}]}]
                    if (c := h.post("/v1/messages", {"messages": inside, "max_tokens": 4})[0]) != 400:
                        bad.append((t, "in a tool_result", "/v1/messages", c))
                    c, r = h.post("/v1/messages", {"messages": [*inside[:2], {"role": "user", "content": [{**inside[2]["content"][0], "content": [ask, FILE_PARTS[1]]}]}], "max_tokens": 4})
                    if c != 400 or said not in r["error"]["message"]:
                        bad.append((t, "the PDF's words", "in a tool_result", c))
                    if t == "deepseek_v41" and (c := h.post("/v1/chat/completions", {"messages": [inside[2]], "max_tokens": 4})[0]) != 400:
                        bad.append((t, "in a tool_result", "/v1/chat/completions", c))
                    for name, path, q in (("text", "/v1/chat/completions", {"messages": [{"role": "user", "content": [ask]}], "max_tokens": 4}),
                                          ("input_text", "/v1/responses", {"input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}], "max_output_tokens": 4}),
                                          *([("input_text", "/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}], "max_tokens": 4})] if not texts else [])):
                        if (c := h.post(path, q)[0]) != 200:
                            bad.append((t, "taken: " + name, path, c))
                finally:
                    h.close()
        return bad
    bad = rows()
    say("file_parts.refused", not bad, f"3 formats; {bad}")
    with put(serve, has_pdf=lambda c: False):
        bad = rows()
    caught("file_parts.a_pdf_as_any_file", {x[1] for x in bad} == {"the PDF's words"} and {x[0] for x in bad} == set(engs), f"{len(bad)}; {bad[:2]}")
    fmt = type(engs["deepseek_v41"][0].E.chat).encode.__globals__
    real = fmt["_normalize_blocks"]
    fmt["_normalize_blocks"] = lambda blocks, results: blocks
    try:
        bad = rows()
    finally:
        fmt["_normalize_blocks"] = real
    caught("file_parts.taken_without_a_word", {x[1] for x in bad} >= {"document", "file", "input_file", "input_text", "made_up"} and {x[0] for x in bad} == {"deepseek_v41"}, f"{len(bad)}; {bad[:2]}")


def earlier_think_mode(req, default_kwargs):
    """serve.think_mode as it was: chat_template_kwargs.enable_thinking and reasoning_effort alone."""
    if req.get("thinking_mode"):
        return req["thinking_mode"]
    kw = {**default_kwargs, **({"reasoning_effort": req["reasoning_effort"]} if req.get("reasoning_effort") else {}), **(req.get("chat_template_kwargs") or {})}
    et, effort = kw.get("enable_thinking"), kw.get("reasoning_effort")
    return "chat" if et is False or et is None and effort is None else "thinking" + (f":{effort}" if effort else "")


def check_switches(ckpt):
    def checks(engs):
        import serve
        rows, _ = switches_checks(engs)
        with put(serve, think_mode=earlier_think_mode):
            bad, _ = rows()
        caught("switches.not_read", len({x[1] for x in bad}) > 15 and {x[0] for x in bad} == set(engs), f"{len(bad)} differ; {bad[:2]}")
        e, sp, ends = engs["deepseek_v41"]
        with special_tokens(sp, ends):
            h = Http(e)
            try:
                got = [h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 3, **q}) for q in
                       ({"thinking": {"type": "on"}}, {"thinking": True}, {"reasoning": "high"}, {"reasoning": {"enabled": "yes"}}, {"reasoning": {"effort": 3}}, {"thinking": {"type": "enabled", "effort": "nonsense"}},
                        {"chat_template_kwargs": {"thinking": "yes"}}, {"reasoning_effort": "none"})]
            finally:
                h.close()
        off = lambda hi: [(what, q, {"enable_thinking": False, **d}, want) for d in ({}, {"reasoning_effort": "low"}) for what, q, want in  # noqa: E731
                          (("reasoning_effort", {"reasoning_effort": hi}, f"thinking:{hi}"), ("reasoning's", {"reasoning": {"effort": hi}}, f"thinking:{hi}"),
                           ("kwargs'", {"chat_template_kwargs": {"reasoning_effort": hi}}, f"thinking:{hi}"), ("nothing", {}, "chat"),
                           ("off in the request", {"reasoning_effort": hi, "chat_template_kwargs": {"enable_thinking": False}}, "chat"),
                           ("disabled in the request", {"reasoning_effort": hi, "thinking": {"type": "disabled"}}, "chat"))]
        rows, n = switches_checks(engs, off, "switches.server_off")
        with put(serve, think_mode=earlier_think_mode):
            bad, _ = rows()
        caught("switches.server_off.over_the_request", {x[1] for x in bad} == {"reasoning_effort", "reasoning's", "kwargs'"} and len(bad) == n // 2, f"{len(bad)} of {n}; {bad[:1]}")
        say("switches.refused", all(c == 400 for c, _ in got), f"{[(c, r['error']['message'][:70] if c != 200 else '') for c, r in got]}")
    on_three(checks, ckpt)


def switch_cases(hi):
    """[(name, a chat request's fields, the server's defaults, the thinking_mode wanted)]; hi: a level of the model besides low."""
    K, T, R, low, high = "chat_template_kwargs", "thinking", "reasoning", "thinking:low", f"thinking:{hi}"
    ON, OFF = {"enable_thinking": True}, {"enable_thinking": False}
    return [
        ("nothing", {}, {}, "chat"), ("nothing, on at the server", {}, {**ON, "reasoning_effort": "low"}, low),
        # each way alone
        ("thinking enabled", {T: {"type": "enabled"}}, {}, "thinking"), ("thinking adaptive", {T: {"type": "adaptive"}}, {}, "thinking"),
        ("thinking disabled", {T: {"type": "disabled"}}, ON, "chat"), ("thinking's effort", {T: {"type": "enabled", "effort": hi}}, {}, high),
        ("thinking's effort alone", {T: {"effort": hi}}, {}, high), ("reasoning's effort", {R: {"effort": hi}}, {}, high),
        ("reasoning's effort none", {R: {"effort": "none"}}, ON, "chat"), ("reasoning enabled", {R: {"enabled": True}}, {}, "thinking"),
        ("reasoning not enabled", {R: {"enabled": False}}, ON, "chat"), ("kwargs thinking", {K: {"thinking": True}}, {}, "thinking"),
        ("kwargs not thinking", {K: {"thinking": False}}, ON, "chat"), ("null", {T: None, R: None, K: None}, ON, "thinking"), ("empty", {T: {}, R: {}}, ON, "thinking"),
        # whether it thinks: each over the next
        ("enable_thinking over thinking", {K: {"enable_thinking": True, "thinking": False}}, {}, "thinking"), ("the same, off", {K: {"enable_thinking": False, "thinking": True}}, ON, "chat"),
        ("kwargs over thinking.type", {K: {"thinking": False}, T: {"type": "enabled"}}, {}, "chat"), ("the same, on", {K: ON, T: {"type": "disabled"}}, {}, "thinking"),
        ("thinking.type over reasoning.enabled", {T: {"type": "disabled"}, R: {"enabled": True}}, {}, "chat"), ("the same, on", {T: {"type": "enabled"}, R: {"enabled": False}}, {}, "thinking"),
        ("reasoning.enabled over effort none", {R: {"enabled": True, "effort": "none"}}, {}, "thinking"), ("reasoning.enabled false over an effort", {R: {"enabled": False, "effort": hi}}, {}, "chat"),
        ("effort none over an effort", {R: {"effort": "none"}, "reasoning_effort": hi}, {}, "chat"), ("an effort, nothing at the server", {"reasoning_effort": hi}, {}, high),
        # the effort: each over the next
        ("kwargs' effort over thinking's", {K: {"reasoning_effort": "low"}, T: {"type": "enabled", "effort": hi}}, {}, low),
        ("thinking's effort over reasoning's", {T: {"effort": "low"}, R: {"effort": hi}}, {}, low), ("reasoning's effort over reasoning_effort", {R: {"effort": "low"}, "reasoning_effort": hi}, {}, low),
        ("reasoning_effort over the server's", {"reasoning_effort": "low"}, {**ON, "reasoning_effort": hi}, low), ("the server's effort", {T: {"type": "enabled"}}, {"enable_thinking": False, "reasoning_effort": hi}, high),
        ("off, with an effort", {T: {"type": "disabled", "effort": "nonsense"}}, {}, "chat"), ("thinking_mode over all", {"thinking_mode": "chat", K: ON, T: {"type": "enabled"}, R: {"enabled": True}}, ON, "chat")]


def switches_checks(engs, cases=switch_cases, name="switches"):
    import serve

    def rows():
        bad, n = [], 0
        for t, (e, sp, ends) in engs.items():
            modes, real = [], e.enc
            e.enc = lambda M, think: modes.append(think) or real(M, think)  # noqa: B023
            with special_tokens(sp, ends):
                h = Http(e)
                try:
                    for what, q, d, want in cases({"qwen4_exp": "medium", "qwen4_moe": "high", "deepseek_v41": "max"}[t]):
                        e.default_kwargs, n = d, n + 1
                        modes.clear()
                        c, r = h.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 3, **q})
                        if c != 200 or set(modes) != {want}:
                            bad.append((t, what, c, modes[:1] if c == 200 else r["error"]["message"][:80], want))
                finally:
                    e.default_kwargs, e.enc = {}, real
                    h.close()
        return bad, n
    bad, n = rows()
    say(name + ".read", not bad, f"{n} requests on 3 formats; {bad[:3]}")
    return rows, n


def check_goes_on(ckpt):
    on_three(goes_on_checks, ckpt)


def ds_turns(msgs, thinking_mode="chat", reasoning_effort=None):
    """encode_messages of the DeepSeek stand-in with its turns as the checkpoint's encoder writes them."""
    out, on = "", thinking_mode == "thinking"
    for m in msgs:
        c = m.get("content") or ""
        out += "<|User|>" + c if m["role"] == "user" else "<system>" + c if m["role"] != "assistant" else \
            "<|Assistant|>" + ("<think>" + (m.get("reasoning_content") or "") if on else "") + "</think>" + c + str(m.get("tool_calls") or "") + "<|end_of_sentence|>"
    return out + ("" if msgs[-1]["role"] == "assistant" else "<|Assistant|>" + ("<think>" if on else "</think>"))


def goes_on_checks(engs):
    """A last message of the assistant's is gone on with, on the three APIs, streamed or not: what the model read, and what the reply shows;
    with continue_final_message false, and after a call without its result, the reply is a new turn, opened as after a user's message."""
    import model_registry
    import responses_api
    import serve
    E = engs["deepseek_v41"][0].E.chat.E
    keep_enc, E.encode_messages, E.ASSISTANT_SP_TOKEN = E.encode_messages, ds_turns, "<|Assistant|>"
    U, A = lambda c: {"role": "user", "content": c}, lambda c, **k: {"role": "assistant", "content": c, **k}  # noqa: E731
    CHAT, MSG, RESP = "/v1/chat/completions", "/v1/messages", "/v1/responses"
    CALL = {CHAT: [U("the capital?"), A("Look", tool_calls=[{"id": "c", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}])],
            MSG: [U("the capital?"), A([{"type": "text", "text": "Look"}, {"type": "tool_use", "id": "c", "name": "get_weather", "input": {}}])],
            RESP: [U("the capital?"), A("Look"), {"type": "function_call", "call_id": "c", "name": "get_weather", "arguments": "{}"}]}
    ON = {CHAT: {"chat_template_kwargs": {"enable_thinking": True}}, MSG: {"thinking": {"type": "enabled", "budget_tokens": 5}}, RESP: {"chat_template_kwargs": {"enable_thinking": True}, "thinking_budget": 5}}

    def ask(e, h, path, msgs, said, stream=False, **kw):
        """(the text the model read, the reasoning and the answer shown, the prompt's tokens as counted, the reply)"""
        script(e, said)
        read, real = [], e.turn
        e.turn = lambda sess, ids, *a, **k: read.append(e.tok.decode(list(sess.hist) + list(ids))) or real(sess, ids, *a, **k)
        try:
            c, r = h.post(path, {**({"input": msgs, "max_output_tokens": 60} if path == RESP else {"messages": msgs, "max_tokens": 60}), "stream": stream, **kw}, raw=stream)
        finally:
            del e.turn
            script(e, None)
        if c != 200:
            return str(r), "", "", 0, r
        if stream:
            evs = sse_events(r)
            if path == CHAT:
                ds = [d["choices"][0]["delta"] for _, d in evs if isinstance(d, dict) and d.get("choices")]
                rs, t = ("".join(d.get(k) or "" for d in ds) for k in ("reasoning_content", "content"))
            elif path == MSG:
                rs, t = ("".join(d["delta"].get(k, "") for n, d in evs if n == "content_block_delta") for k in ("thinking", "text"))
            else:
                rs, t = ("".join(d["delta"] for n, d in evs if n == f"response.{k}.delta") for k in ("reasoning_text", "output_text"))
            return read[0], rs, t, 0, r
        if path == CHAT:
            m, n = r["choices"][0]["message"], r["usage"]["prompt_tokens"]
            return read[0], m.get("reasoning_content") or "", m["content"] or "", n, r
        if path == MSG:
            return read[0], "".join(x.get("thinking", "") for x in r["content"]), "".join(x.get("text", "") for x in r["content"]), r["usage"]["input_tokens"] + r["usage"]["cache_read_input_tokens"], r
        return read[0], *("".join(x["text"] for i in r["output"] if i["type"] == k for x in i["content"]) for k in ("reasoning", "message")), r["usage"]["input_tokens"], r

    def rows():
        bad = []
        for t, (e, sp, ends) in engs.items():
            end, mark = (sp[1], "<|Assistant|>") if t == "deepseek_v41" else ("<|im_end|>", "<|im_start|>assistant")
            with special_tokens(sp, ends):
                h = Http(e)
                try:
                    half, tail = [U("the capital?"), A("The capital is")], " Irvine, stop here"
                    for path in (CHAT, MSG, RESP):
                        for on in ({}, ON[path]):
                            for stream in (False, True):
                                got = ask(e, h, path, half, tail, stream, **on)
                                if not got[0].endswith("The capital is") or got[1:3] != ("", tail):
                                    bad.append((t, path, bool(on), stream, got[0][-60:], got[1:3]))
                        n = ask(e, h, path, half, tail)[3]
                        if path != RESP:
                            counted = h.post("/tokenize", {"messages": half})[1].get("count") if path == CHAT else h.post(MSG + "/count_tokens", {"messages": half})[1].get("input_tokens")
                            if counted != n:
                                bad.append((t, path, "counted", counted, n))
                        new = ask(e, h, path, half[:1], tail)[0]
                        for on in ({}, ON[path]):
                            opens = ask(e, h, path, half[:1], tail, **on)[0]
                            opens = end + ("" if t == "deepseek_v41" else "\n") + opens[opens.rindex(mark):]
                            said, shown = ("hm</think>so", ("hm", "so")) if on else ("Irvine", ("", "Irvine"))
                            false = {**on, "continue_final_message": False}
                            for stream in (False, True):
                                got = ask(e, h, path, half, said, stream, **false)
                                if got[0] != ask(e, h, path, half, tail, **on)[0] + opens or got[1:3] != shown:
                                    bad.append((t, path, "false", bool(on), stream, got[0][-90:], got[1:3]))
                                got = ask(e, h, path, CALL[path], said, stream, **on)
                                if "get_weather" not in got[0] or not got[0].endswith(opens) or got[0].count(mark) != 2 or got[1:3] != shown:
                                    bad.append((t, path, "a call last", bool(on), stream, got[0][-90:], got[1:3]))
                            if path != RESP:
                                for m, kw in ((half, false), (CALL[path], on)):
                                    n = ask(e, h, path, m, said, **kw)[3]
                                    c = h.post("/tokenize" if path == CHAT else MSG + "/count_tokens", {"messages": m, **kw})[1]
                                    if c.get("count", c.get("input_tokens")) != n:
                                        bad.append((t, path, "false" if m is half else "a call last", "counted", c.get("count", c.get("input_tokens")), n))
                        if ask(e, h, path, [*half, U("AI: The capital is")], tail)[0].endswith("The capital is"):
                            bad.append((t, path, "a user's text"))
                        if ask(e, h, path, [half[0], A("")], tail)[0] != new:
                            bad.append((t, path, "empty"))
                        stop = {"stop_sequences" if path == MSG else "stop": ["capital", "stop"]}
                        for stream in (False, True):
                            if (got := ask(e, h, path, half, tail, stream, **stop)[2]) != " Irvine, " or ask(e, h, path, half, "stop", stream, **stop)[2] != "":
                                bad.append((t, path, "stop", got))
                        if path != RESP and not ask(e, h, path, [half[0], A("The capital is \n")], tail)[0].rstrip().endswith("The capital is"):
                            bad.append((t, path, "white space"))
                    think = {"chat_template_kwargs": {"enable_thinking": True}}
                    got = ask(e, h, CHAT, [half[0], A("", reasoning_content="my plan")], tail, **think)
                    if "my plan" not in got[0] or not got[0].rstrip().endswith("</think>") or got[1:3] != ("", tail):
                        bad.append((t, "reasoning alone", got[0][-60:], got[1:3]))
                    if ask(e, h, CHAT, [half[0], A(" ")], tail, **think)[0] != ask(e, h, CHAT, half[:1], tail, **think)[0]:
                        bad.append((t, "empty, thinking"))
                    pre = ask(e, h, CHAT, [half[0], {**half[1], "prefix": True}], tail)[0], ask(e, h, CHAT, [{**half[0], "prefix": True}, {**half[1], "prefix": True}, U("so?")], tail)[0]
                    if not pre[0].endswith("The capital is") or pre[1] != ask(e, h, CHAT, [*half, U("so?")], tail)[0]:
                        bad.append((t, "prefix", pre))
                    call = CALL[CHAT]
                    if (got := ask(e, h, CHAT, call, tail, continue_final_message=True)[0]).rstrip().endswith(("assistant", "</think>", end)):
                        bad.append((t, "a call, true", got[-60:]))
                    if ask(e, h, CHAT, call, tail)[0] != ask(e, h, CHAT, call, tail, continue_final_message=False)[0]:
                        bad.append((t, "a call without its result"))
                    for on in ({}, think):  # a call that is asked for is held to from the first new token
                        ask(e, h, CHAT, half, "no call", tools=TOOLS[:1], tool_choice="required", **on)
                        if e.last_choice.cons.state is None:
                            bad.append((t, "a forced call", bool(on)))
                    if [h.post(CHAT, {"messages": [{**half[0], **p}], "max_tokens": 2, **q})[0] for p, q in (({}, {"continue_final_message": True}), ({"prefix": True}, {}))] != [400, 400]:
                        bad.append((t, "not the assistant's"))
                    r1 = ask(e, h, RESP, half, tail)[4]
                    got = ask(e, h, RESP, "and then?", tail, previous_response_id=r1["id"])[0]
                    if ("The capital is" + tail + end) not in got:
                        bad.append((t, "stored", got[-120:]))
                finally:
                    h.close()
        return bad
    try:
        bad = rows()
        say("goes_on.every_api", not bad, f"3 formats, 3 APIs; {bad[:4]}")
        with put(serve, continued=lambda req: {**req, "continue_final_message": bool(req.get("continue_final_message"))}):
            bad = rows()
        caught("goes_on.only_when_asked", {x[1] for x in bad} >= {CHAT, MSG, RESP, "reasoning alone", "prefix", "stored"} and {x[0] for x in bad} == set(engs), f"{len(bad)}; {bad[:1]}")
        with put(serve.Engine, reply_think=staticmethod(lambda req, think: think)):
            bad = rows()
        caught("goes_on.read_as_reasoning", len(bad) >= 12 and all(x[2] is True or x[1] in ("reasoning alone", "/v1/chat/completions") for x in bad), f"{len(bad)}; {bad[:1]}")
        with put(responses_api, CHAT_KEYS=tuple(k for k in responses_api.CHAT_KEYS if k != "continue_final_message")):
            bad = rows()
        caught("goes_on.false_not_passed", {(x[1], str(x[2])) for x in bad} == {(MSG, "false"), (RESP, "false")}, f"{bad[:2]}")
        F, twice = model_registry.Format, lambda real: lambda self, m, think="chat", *a: (lambda x: x + x[len(real(self, m, think)):] if a[-1:] == (True,) else x)(real(self, m, think, *a))
        flip = lambda real: lambda self, m, think="chat", *a: real(self, m, ("chat" if self.thinks(think) else "thinking") if a[-1:] == (True,) else think, *a)  # noqa: E731
        for name, patch in (("not_opened", put(serve.Engine, new_turn=staticmethod(lambda M, cont: ()))), ("opened_twice", put(F, encode=twice(F.encode), encode_ids=twice(F.encode_ids))),
                            ("thinking_the_other_way", put(F, encode=flip(F.encode), encode_ids=flip(F.encode_ids)))):
            with patch:
                bad = rows()
            caught(f"goes_on.{name}", {x[:3] for x in bad} >= {(t, p, k) for t in engs for p in (CHAT, MSG, RESP) for k in ("false", "a call last")} and not any(x[2] is True for x in bad), f"{len(bad)}; {bad[:1]}")
        with put(serve.Engine, new_turn=staticmethod(lambda M, cont: (True,) if M[-1]["role"] == "assistant" else ())):
            bad = rows()
        caught("goes_on.opened_when_true", {x[0] for x in bad if x[1] == "a call, true"} == {"deepseek_v41", "qwen4_exp"}, f"{len(bad)}; {bad[:1]}")  # (the third's ids are cut at the last end token)
    finally:
        E.encode_messages = keep_enc


def check_json_goes_on(ckpt):
    on_three(json_goes_on_checks, ckpt)


def json_goes_on_checks(engs):
    """A format asked for with thinking on, where the reply goes on with a last assistant message: held to from the first new token.
    Where the reply is a new one: from the end of its thinking on."""
    import serve
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
    is_json = lambda t: isinstance(json.loads(t)["a"], int)  # noqa: E731
    kinds = {"response_format": ({"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}, is_json), "json_schema": (schema, is_json),
             "structured_outputs": ({"json": schema}, is_json), "guided_json": (schema, is_json), "guided_regex": ("[0-9]{3}", lambda t: len(t) == 3 and t.isdigit()),
             "guided_choice": (["yes", "no"], lambda t: t in ("yes", "no")), "guided_grammar": ('root ::= "abc" [0-9]', lambda t: t[:3] == "abc" and len(t) == 4)}
    U = [{"role": "user", "content": "the weather"}]
    half, on = [*U, {"role": "assistant", "content": "Here it is: "}], {"chat_template_kwargs": {"enable_thinking": True}}

    def ask(h, msgs, stream=False, **kw):
        """(the reasoning, the answer, the calls' names)"""
        c, r = h.post("/v1/chat/completions", {"messages": msgs, "max_tokens": 300, "stream": stream, **on, **kw}, raw=stream)
        if c != 200:
            return "", f"{c} {r}", []
        ds = [d["choices"][0]["delta"] for _, d in sse_events(r) if isinstance(d, dict) and d.get("choices")] if stream else [r["choices"][0]["message"]]
        return (*("".join(d.get(k) or "" for d in ds) for k in ("reasoning_content", "content")), [x["function"]["name"] for d in ds for x in d.get("tool_calls") or []])

    def held(ok, got):
        try:
            return not got[0] and not got[2] and ok(got[1])
        except (ValueError, KeyError, TypeError):
            return False

    def rows():
        bad, new = [], []
        for t, (e, sp, ends) in engs.items():
            with special_tokens(sp, ends):
                h = Http(e)
                try:
                    for k, (v, ok) in kinds.items():
                        for stream in (False, True):
                            script(e, "It is warm there.")
                            if not held(ok, got := ask(h, half, stream, **{k: v})):
                                bad.append((t, k, stream, got))
                        script(e, "my plan" + e.E.thinking_end + "It is warm there.")
                        got = ask(h, U, **{k: v})
                        new.append(got)
                        if got[0].strip() != "my plan" or not held(ok, ("", *got[1:])):
                            bad.append((t, "a new reply", k, got))
                    script(e, "It is warm there.")
                    if not held(is_json, got := ask(h, half, tools=TOOLS, guided_json=schema)):
                        bad.append((t, "tools", got))
                    script(e, written_calls(e, [("get_weather", {"city": "Rome", "days": 2})]))
                    if (got := ask(h, half, tools=TOOLS, guided_json=schema))[2] != ["get_weather"]:
                        bad.append((t, "a call", got))
                finally:
                    script(e, None)
                    h.close()
        return bad, new
    bad, new = rows()
    say("json_goes_on.from_the_first_token", not bad, f"3 formats, {len(kinds)} names, streamed or not; {bad[:3]}")
    # the earlier line: the mode asked for, not the one the reply is read in (its end of thinking is waited for)
    with put(serve.Engine, reply_think=staticmethod(lambda req, think: "chat" if req.get("continue_final_message") and sys._getframe(1).f_code.co_name != "chat" else think)):
        bad, was = rows()
    say("json_goes_on.a_new_reply_the_same", new == was, f"{len(new)} replies")
    caught("json_goes_on.waits_for_the_thinking", {(x[0], x[1]) for x in bad} >= {(t, k) for t in engs for k in (*kinds, "tools")} and not any(x[1] == "a new reply" for x in bad), f"{len(bad)}; {bad[:1]}")


def check_json_or_call(ckpt):
    on_three(json_or_call_checks, ckpt)


def json_or_call_checks(engs):
    """JSON asked for beside tools: the reply is a tool call when it opens with one, JSON when it does not."""
    import serve
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
    kinds = {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}, "json_schema": schema, "guided_json": schema, "structured_outputs": {"json": schema}}
    m = [{"role": "user", "content": "the weather, as JSON"}]
    want = [("get_weather", {"city": "Rome", "days": 2})]

    def ask(h, stream=False, **kw):
        """(the content, the calls, the reasoning) of a chat reply, or its status"""
        c, r = h.post("/v1/chat/completions", {"messages": m, "tools": TOOLS, "max_tokens": 300, "stream": stream, **kw}, raw=stream)
        if c != 200:
            return c
        if not stream:
            r = r["choices"][0]
            calls, texts = r["message"].get("tool_calls") or [], [r["message"].get(k) or "" for k in ("content", "reasoning_content")]
        else:
            ds = [d["choices"][0]["delta"] for _, d in sse_events(r) if isinstance(d, dict) and d.get("choices")]
            calls, texts = [x for d in ds for x in d.get("tool_calls") or []], ["".join(d.get(k) or "" for d in ds) for k in ("content", "reasoning_content")]
        return texts[0], [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls], texts[1]

    def is_json(t):
        try:
            return isinstance(json.loads(t)["a"], int)
        except (ValueError, KeyError, TypeError):
            return False

    def rows():
        bad = []
        for t, (e, sp, ends) in engs.items():
            keep = e.fake.leaf_every
            with special_tokens(sp, ends):
                h = Http(e)
                try:
                    call = written_calls(e, want)
                    end = e.E.thinking_end
                    for leaf in (keep, 2):  # (with a leaf in the rounds: rows of drafts and of leaves)
                        e.fake.leaf_every = leaf
                        for k, v in kinds.items():
                            for stream in (False, True):
                                script(e, call)
                                if ask(h, stream, **{k: v}) != ("", want, ""):
                                    bad.append((t, "a call", k, stream, ask(h, stream, **{k: v})))
                                script(e, '{"a": 12}')
                                if ask(h, stream, **{k: v}) != ('{"a": 12}', [], ""):
                                    bad.append((t, "JSON", k, stream))
                        script(e, "plan" + end + call)
                        if ask(h, chat_template_kwargs={"enable_thinking": True}, response_format=kinds["response_format"]) != ("", want, "plan"):
                            bad.append((t, "a call after the thinking"))
                        script(e, call)
                        if ask(h, temperature=0.8, top_p=0.9, seed=5, guided_json=schema) != ("", want, ""):
                            bad.append((t, "a call", "sampled"))
                        script(e, '{"a": 12}' + call)
                        if (got := ask(h, guided_json=schema))[0].strip() != '{"a": 12}' or got[1]:
                            bad.append((t, "JSON, then a call", got))
                        for text, kw in (("Hello, it is warm there.", {}), ("<b>Rome</b> is warm.", {}), ("<table><tr>", {"stream": True}), (call, {"tool_choice": "none"}), (call, {"tools": None})):
                            script(e, text)
                            if not is_json((got := ask(h, guided_json=schema, **kw))[0]) or got[1]:
                                bad.append((t, "a tag" if text[0] == "<" and text != call else "held to JSON", kw and list(kw), got))
                        script(e, call)
                        if (got := ask(h, regex="[0-9]{3}"))[1] or len(got[0]) != 3:
                            bad.append((t, "a regex", got))
                    script(e, call)
                    if ask(h, guided_json=schema, tool_choice="required") != 400:
                        bad.append((t, "a call that is asked for"))
                    atools = [{"name": x["function"]["name"], "input_schema": x["function"]["parameters"]} for x in TOOLS]
                    r = h.post("/v1/messages", {"messages": m, "tools": atools, "max_tokens": 300, "guided_json": schema})[1]
                    if [(x["name"], x["input"]) for x in r["content"] if x["type"] == "tool_use"] != want:
                        bad.append((t, "/v1/messages", r["content"]))
                    r = h.post("/v1/responses", {"input": m[0]["content"], "tools": [{"type": "function", **x["function"]} for x in TOOLS], "max_output_tokens": 300, "guided_json": schema})[1]
                    if [(x["name"], json.loads(x["arguments"])) for x in r["output"] if x["type"] == "function_call"] != want:
                        bad.append((t, "/v1/responses", r["output"]))
                finally:
                    e.fake.leaf_every = keep
                    script(e, None)
                    h.close()
        return bad

    def plain_ids():
        """The replies to requests with JSON and no tools, greedy and sampled."""
        out = []
        for t, (e, sp, ends) in engs.items():
            with special_tokens(sp, ends):
                out += [chat(e, {"messages": m, "max_tokens": 40, "guided_json": schema, "tools": None, "conversation_id": f"p{i}", **q})[0]
                        for i, q in enumerate(({}, {"temperature": 1.0, "seed": 3}, {"chat_template_kwargs": {"enable_thinking": True}}))]
        return out
    bad, ids = rows(), plain_ids()
    say("json_or_call.either", not bad, f"3 formats, 4 names, streamed or not, with leaves or without; {bad[:3]}")
    real = serve.Constraint.__init__
    with put(serve.Constraint, __init__=lambda self, g, tok, eos, end=None, opens=None: real(self, g, tok, eos, end)):
        bad, was = rows(), plain_ids()
    say("json_or_call.no_tools_the_same", ids == was, f"{len(ids)} replies")
    def by_pieces(self, *a):
        real(self, *a)
        self.whole = False
    with put(serve.Constraint, __init__=by_pieces):
        tags = rows()
    caught("json_or_call.a_tag_taken_for_a_call", {x[1] for x in tags} == {"a tag"} and {x[0] for x in tags} == set(engs) - {"deepseek_v41"}, f"{len(tags)}; {tags[:1]}")
    caught("json_or_call.never_a_call", {x[1] for x in bad} == {"a call", "a call after the thinking", "/v1/messages", "/v1/responses"} and {x[0] for x in bad} == set(engs), f"{len(bad)}; {bad[:1]}")


def check_echo(ckpt):
    on_three(echo_checks, ckpt)


def echo_checks(engs):
    import serve
    P = "count with me, one two"

    def rows():
        bad = []
        for t, (e, sp, ends) in engs.items():
            keep, e.fake.leaf_every = e.fake.leaf_every, 2
            with special_tokens(sp, ends):
                h = Http(e)
                try:
                    ask = lambda **q: h.post("/v1/completions", {"prompt": P, "max_tokens": 12, **q}, raw=q.get("stream", False))  # noqa: E731,B023
                    plain, echoed, off = ask()[1], ask(echo=True)[1], ask(echo=False)[1]
                    if echoed["choices"][0]["text"] != P + plain["choices"][0]["text"] or echoed["usage"] != plain["usage"] or off["choices"] != plain["choices"]:
                        bad.append((t, "echo", echoed["choices"][0]["text"]))
                    chunks = [d["choices"][0]["text"] for _, d in sse_events(ask(echo=True, stream=True)[1]) if isinstance(d, dict) and d.get("choices")]
                    if not chunks[0].startswith(P) or "".join(chunks) != P + plain["choices"][0]["text"]:
                        bad.append((t, "stream", chunks[:2]))
                    n0 = len(e.fake.prefills)
                    c, alone = ask(echo=True, max_tokens=0)
                    if c != 200 or alone["choices"][0]["text"] != P or alone["usage"]["completion_tokens"] or len(e.fake.prefills) != n0:
                        bad.append((t, "the prompt alone", alone))
                    s = [d["choices"][0]["text"] for _, d in sse_events(ask(echo=True, max_tokens=0, stream=True)[1]) if isinstance(d, dict) and d.get("choices")]
                    if "".join(s) != P:
                        bad.append((t, "the prompt alone, streamed", s))
                    if (c := ask(echo=True, stop=["one"])[1]["choices"][0]["text"]) != P + ask(stop=["one"])[1]["choices"][0]["text"]:
                        bad.append((t, "a stop string in the prompt", c))
                    for m in (12, 0):
                        c, r = ask(echo=True, logprobs=2, max_tokens=m)
                        lp, ids = r["choices"][0]["logprobs"], FakeTok().encode(P)
                        ids += FakeTok().encode("".join(lp["tokens"][len(ids):]))
                        ok = "".join(lp["tokens"][:len(P)]) == P and lp["token_logprobs"][0] is None and lp["top_logprobs"][0] is None and lp["text_offset"] == list(range(len(ids)))
                        for i in range(1, len(ids)):
                            z = e.model.logits(ids[:i]).astype(np.float64)
                            z -= z.max() + np.log(np.exp(z - z.max()).sum())
                            ok &= abs(z[ids[i]] - lp["token_logprobs"][i]) < 1e-9 and max(lp["top_logprobs"][i].values()) == max(z)
                        if not ok or r["choices"][0]["text"] != (echoed["choices"][0]["text"] if m else P) or r["usage"]["total_tokens"] != len(P) + r["usage"]["completion_tokens"]:
                            bad.append((t, "logprobs", m, r["choices"][0]["text"], lp["token_logprobs"][:4]))
                    codes = [ask(echo="yes")[0], ask(max_tokens=0)[0], ask(echo=True, max_tokens=-1)[0], ask(echo=True, logprobs=2, stream=True)[0]]
                    if codes != [400] * 4:
                        bad.append((t, "refused", codes))
                finally:
                    e.fake.leaf_every = keep
                    h.close()
        return bad
    bad = rows()
    say("echo.as_asked", not bad, f"3 formats; {bad[:3]}")
    real = serve.Engine.prefill_rows
    with put(serve.Engine, prefill_rows=lambda self, ids, k, alive: (lambda x: x[1:] + x[:1])(real(self, ids, k, alive))):
        bad = rows()
    caught("echo.a_row_off", {x[1] for x in bad} == {"logprobs"} and len(bad) == 6, f"{len(bad)}")
    real_c = serve.Handler.completion
    with put(serve.Handler, completion=lambda self, req, *a: real_c(self, {k: v for k, v in req.items() if k != "echo"}, *a)):
        bad = []
        try:
            bad = rows()
        except (KeyError, IndexError, TypeError, AttributeError) as x:  # (max_tokens 0 is then a 400)
            bad = [repr(x)]
    caught("echo.ignored", bool(bad), f"{bad[:1]}")


def check_suffix(ckpt):
    on_three(suffix_checks, ckpt)


def suffix_checks(engs):
    import serve
    e, sp, ends = engs["deepseek_v41"]
    sp = [*sp, "<\uff5cbegin\u2581of\u2581sentence\uff5c>", "<\uff5cfim\u2581begin\uff5c>", "<\uff5cfim\u2581hole\uff5c>", "<\uff5cfim\u2581end\uff5c>"]

    def rows():
        bad = []
        with special_tokens(sp, ends):
            S, B, H, E = (sp.index(x) for x in sp[-4:])
            tok, h, fed, real = FakeTok(), Http(e), [], e.turn
            e.turn = lambda sess, ids, *a, **k: fed.append(list(sess.hist) + list(ids)) or real(sess, ids, *a, **k)
            try:
                ask = lambda **q: h.post("/v1/completions", {"prompt": "def f(a):", "max_tokens": 40, **q}, raw=q.get("stream", False))  # noqa: E731
                for stream in (False, True):
                    for mark in ("", *sp[-3:]):
                        fed.clear()
                        script(e, " return a" + mark + (" no more" if mark else ""))
                        c, r = ask(suffix="\\nprint(f(1))", stream=stream)
                        said = "".join(d["choices"][0]["text"] for _, d in sse_events(r) if isinstance(d, dict) and d.get("choices")) if stream else r["choices"][0]["text"]
                        if c != 200 or fed != [[S, B, *tok.encode("def f(a):"), H, *tok.encode("\\nprint(f(1))"), E]] or said != " return a":
                            bad.append((stream, mark, said))
                script(e, None)
                fed.clear()
                plain = [ask(**q)[1]["choices"] for q in ({}, {"suffix": None}, {"suffix": ""})]
                if plain[1:] != plain[:1] * 2 or fed != [tok.encode("def f(a):")] * 3:
                    bad.append(("not given", plain))
                fed.clear()
                named = "# " + "".join(sp[-3:])  # the markers' names in the caller's own text
                text = [BASE + ord(x) for x in named]
                c, _ = ask(prompt=named, suffix=named)
                if c != 200 or fed != [[S, B, *text, H, *text, E]]:
                    bad.append(("a marker's name", c, fed))
                codes = [ask(suffix="x", echo=True)[0], ask(suffix=3)[0], ask(suffix="x", stop_token_ids=5)[0]]
                if codes != [400, 400, 400]:
                    bad.append(("refused", codes))
            finally:
                del e.turn
                script(e, None)
                h.close()
        return bad
    bad = rows()
    say("suffix.between", not bad, f"{bad[:3]}")
    codes = {}
    for t in ("qwen4_exp", "qwen4_moe"):
        x, sq, en = engs[t]
        with special_tokens(sq, en):
            h = Http(x)
            try:
                c, r = h.post("/v1/completions", {"prompt": "def f(a):", "suffix": "x", "max_tokens": 4})
                codes[t] = c, r["error"]["message"][:40] if c != 200 else ""
            finally:
                h.close()
    say("suffix.refused_without_a_prompt_for_it", all(c == 400 and m.startswith("suffix is not supported") for c, m in codes.values()), f"{codes}")
    real = serve.Handler.completion
    with put(serve.Handler, completion=lambda self, req, *a: real(self, {k: v for k, v in req.items() if k != "suffix"}, *a)):
        bad = rows()
    caught("suffix.ignored", len(bad) >= 8, f"{len(bad)}")
    with put(FakeTok, encode_plain=FakeTok.encode):
        bad = rows()
    caught("suffix.a_name_taken_for_a_marker", [b[0] for b in bad] == ["a marker's name"], f"{[b[0] for b in bad]}")
    real_of = serve.Stopper.of
    with put(serve.Stopper, of=staticmethod(lambda req, tok, after=None: real_of({**req, "stop_token_ids": [*(req.get("stop_token_ids") or [])]}, tok, after))):
        bad = rows()
    caught("suffix.stop_ids_not_a_list", [b[0] for b in bad] == ["refused"], f"{bad}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.expanduser(os.environ.get("STBL_QWEN", os.path.join(HERE, "testdata", "Qwen3.8-Flash-Next"))))
    ap.add_argument("--only", help="comma-separated check groups (calls: every calls.*; default: all)")
    ap.add_argument("--list", action="store_true", help="print the names of the groups")
    a = ap.parse_args()
    os.environ["STBL_OFFICIAL"] = a.ckpt
    groups = {"p1": check_p1, "p2": check_p2, "ckpt": check_ckpt, "p3": check_p3, "sample": check_sampling, "io": check_stream_io, "hangup": check_hangup,
              "tools": check_tools, "defaults": check_defaults, "limits": check_limits, "stop": check_stop, "stop_think": check_stop_think, "reasoning": check_reasoning, "calls": check_calls, "no_tools": check_no_tools, "end_tokens": check_end_tokens, "misc": check_misc, "p4": check_p4, "shift": check_shift,
              "lenient": check_lenient, "light": check_light, "json_cut": check_json_cut,
              "fastpick": check_fastpick, "sample_gpu": check_sample_gpu, "noleaf": check_noleaf, "nodraft": check_nodraft, "draft_head": check_draft_head, "bench_draft": check_bench_draft, "first_run": check_first_run, "price": check_verify_price, "stop_drafts": check_stop_drafts, "forced": check_forced,
              "procs": check_procs, "budget": check_budget, "think_cut": check_think_cut, "cmpl_lp": check_cmpl_lp,
              "prefill": check_prefill, "choice": check_choice, "strict_obj": check_strict_obj,
              "responses": check_responses, "anthropic": check_anthropic, "marks": check_marks, "metrics": check_metrics, "slots": check_slots,
              "save_fail": check_save_fail,
              "samplers": check_more_samplers, "pfchunk": check_pfchunk, "cmpl_struct": check_cmpl_struct,
              "endpoint_keys": check_endpoint_keys, "anthropic_effort": check_anthropic_effort,
              "thinks": check_thinks, "no_efforts": check_no_efforts, "anthropic_tools": check_anthropic_tools, "shapes": check_shapes, "end_token": check_end_token,
              "resume_seq": check_resume_seq,
              "resume_models": check_resume_models, "ckpt_merge": check_ckpt_merge, "session_files": check_session_files,
              "slot_disk": check_slot_disk, "slot_ckpt": check_slot_ckpt, "slot_types": check_slot_types,
              "mid_system": check_mid_system,
              "queue": check_queue, "stream_end": check_stream_end, "native_ids": check_native_ids,
              "prefix_disk": check_prefix_disk, "prefix_fp": check_prefix_fp, "prune": check_prune, "spill": check_spill, "spill_switch": check_spill_switch,
              "switch_fails": check_switch_fails, "ckpt_room": check_ckpt_room,
              "prefill_mode": check_prefill_mode, "no_fast_prefill": check_no_fast_prefill, "prefill_start": check_prefill_start,
              "sums": check_checksums, "run_spec": check_run_spec, "body": check_body, "bad_request": check_bad_request,
              "reasoning_name": check_reasoning_name, "lp_bytes": check_lp_bytes, "regex_names": check_regex_names, "server_tools": check_server_tools, "file_parts": check_file_parts, "switches": check_switches, "goes_on": check_goes_on, "json_goes_on": check_json_goes_on, "json_or_call": check_json_or_call, "echo": check_echo, "suffix": check_suffix, "dev_mode": check_dev_mode, "turn_gone": check_turn_gone, "many_connections": check_many_connections, "give_back": check_give_back, "time_parts": check_time_parts, "one_prefill": check_one_prefill}
    parts = {"reasoning": ("replies", "calls_in_the_reasoning", "ended_by_a_tag"), "calls": ("cut_anywhere", "markers", "markers_counter", "apis")}  # a long group's, each run on its own
    groups = {f"{name}.{p}" if p else name: functools.partial(fn, part=p) if p else fn for name, fn in groups.items() for p in parts.get(name, ("",))}
    if a.list:
        return print(*groups, sep="\n")
    only = {n: [g for g in groups if f"{g}.".startswith(f"{n}.")] for n in a.only.split(",")} if a.only else {"": groups}
    if unknown := [n for n, runs in only.items() if not runs]:
        ap.error(f"--only: no group {', '.join(map(repr, unknown))} (--list names them)")
    with contextlib.redirect_stderr(open(os.devnull, "w")):  # serve's log lines
        for name, fn in groups.items():
            if any(name in runs for runs in only.values()):
                fn(a.ckpt)
    print(f"test_serve: {RESULTS['fail']} failed, {RESULTS['uncaught']} counter-examples not caught")
    sys.exit(1 if RESULTS["fail"] or RESULTS["uncaught"] else 0)


if __name__ == "__main__":
    main()
