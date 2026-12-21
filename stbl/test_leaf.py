"""The leaf (core/leaf.h; the recipe's switch: Qwen3.8-Flash-Next's STBL_QW_LEAF, GLM-5.3-Flash's STBL_GLM_LEAF) on the real model, bit for bit. From a saved state S0 at the end of a few
rule rounds, with the main model's own greedy tokens g (one position a forward) as the drafts but draft d - 1 replaced by another token,
and the leaf x = g[d - 1] at depth d:
  1. the drafts' columns of [t, drafts, x] = those of [t, drafts] (every logit);
  2. the leaf's column = column d of [t, g[0 .. d - 2], x] (the leaf on the drafts' path);
  3. kept (stbl_rollback_path), then 20 single positions and a draft round = the same after [t, g[0 .. d - 2], x] kept whole: every
     logit, the drafts, the saved state (all but the rule's learning);
  3b. the same against feeding t, g[0 .. d - 2], x one position a forward (the engine's n positions = n single positions);
  4. a wrong leaf, not kept (d positions kept), then the same = [t, drafts] with d positions kept;
  5. a leaf whose position completes an indexer group past the dense range is not hung (the long prompt).
Then rule rounds with leaves (stbl_draft_auto, as bench_suite.py runs them), their tokens against one position a forward, and the leaf's
counts. Short prompt (en-story) and long prompt (a LongBench v2 prompt's first --long-len tokens). Writes <out>/leaf_check.json;
exits 0 when it ran (its "ok": every check passed).
Checks 1-4 run with nv = 4 drafts at a few depths; with --sweep at every nv 1 .. 6 and depth 1 .. nv.
usage: python test_leaf.py --ckpt DIR --bench DIR --out DIR [--lib PATH] [--switch NAME] [--sweep]"""
import argparse
import ctypes
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--bench", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--lib", default=os.path.join(HERE, "libstbl.so"))
ap.add_argument("--switch", default="STBL_QW_LEAF", help="the recipe's leaf switch, set to 1")
ap.add_argument("--short", default="en-story")
ap.add_argument("--long", default="lbv2-66f39aa7")
ap.add_argument("--long-len", type=int, default=2300)
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--rounds", type=int, default=40)
ap.add_argument("--sweep", action="store_true", help="checks 1-4 at every drafts count nv 1 .. 6 and depth 1 .. nv (the widths a rule round "
                "hangs a leaf at), not only nv 4")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
os.environ.update({a.switch: "1", "STBL_DSPARK": "1", "STBL_STATE_DIR": os.path.join(a.out, "state"), "STBL_CALIB": "0"})
os.makedirs(os.environ["STBL_STATE_DIR"], exist_ok=True)

V_, I_, P_ = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER
lib = ctypes.CDLL(a.lib)
sig = {"stbl_open": ([ctypes.c_char_p, I_, I_, ctypes.c_char_p, I_], V_), "stbl_vocab": ([V_], I_), "stbl_error": ([V_], ctypes.c_char_p),
       "stbl_step_n": ([V_, V_, I_, V_, V_], I_), "stbl_prefill": ([V_, V_, I_, V_], I_), "stbl_rollback": ([V_, I_], I_),
       "stbl_rollback_path": ([V_, I_, I_, I_, I_], I_), "stbl_leaf_test": ([V_, I_, I_, I_], I_), "stbl_leaf_stats": ([V_, V_, I_], I_),
       "stbl_draft_leaf": ([V_, P_(I_), P_(I_)], I_), "stbl_draft": ([V_, I_, V_, V_], I_),
       "stbl_draft_auto": ([V_, I_, V_, V_, V_, ctypes.c_double], I_), "stbl_reset": ([V_], None),
       "stbl_pos": ([V_], I_), "stbl_state_size": ([V_], ctypes.c_size_t), "stbl_state_save": ([V_, V_, ctypes.c_size_t], ctypes.c_int64),
       "stbl_state_load": ([V_, V_, ctypes.c_size_t], I_), "stbl_close": ([V_], None)}
for k, (args, res) in sig.items():
    f = getattr(lib, k)
    f.argtypes, f.restype = args, res
err = ctypes.create_string_buffer(512)
t_open = time.time()
m = lib.stbl_open(a.ckpt.encode(), 4096, 0, err, 512)
if not m:
    sys.exit(f"stbl: {err.value.decode()}")
V = lib.stbl_vocab(m)
gc = os.path.join(a.ckpt, "generation_config.json")  # the ids that end a generation (run.py's Tok reads the same list)
eos = json.load(open(gc)).get("eos_token_id") if os.path.isfile(gc) else None
eos_ids = set(eos if isinstance(eos, list) else [] if eos is None else [eos])
R = {"load_s": round(time.time() - t_open, 1), "checks": {}, "cases": {}}


def ck(r):
    if r < 0:
        sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
    return r


def fwd(toks):
    arr, nx = (ctypes.c_int * len(toks))(*toks), (ctypes.c_int * len(toks))()
    buf = np.empty((len(toks), V), np.float32)
    ck(lib.stbl_step_n(m, arr, len(toks), ctypes.c_void_p(buf.ctypes.data), nx))
    return buf, list(nx)


SBUF = [None]


def save_view():
    n = lib.stbl_state_size(m)
    if SBUF[0] is None or len(SBUF[0]) < n:
        SBUF[0] = None
        SBUF[0] = (ctypes.c_uint8 * (n + (64 << 20)))()
    got = ck(lib.stbl_state_save(m, SBUF[0], len(SBUF[0])))
    return memoryview(SBUF[0]).cast("B")[:got]


def save():
    return bytes(save_view())


def load(b):
    ck(lib.stbl_state_load(m, b, len(b)))


def state_hash():
    """sha256 of the saved state but its rule words (the leaf's labels differ by design), and the word count found there."""
    b = save_view()
    for nw in range(1, 4096):
        at = len(b) - 8 * (nw + 1)
        if at < 64:
            break
        if int.from_bytes(bytes(b[at:at + 8]), "little", signed=True) == nw:
            return hashlib.sha256(b[:at]).hexdigest(), nw
    return hashlib.sha256(b).hexdigest(), None  # (b: a view of the reused buffer, no copy)


def cont(tok, steps):
    """steps single positions from tok (greedy), then a draft round's ids; the logits' bytes hashed per step."""
    hs, toks = [], []
    for _ in range(steps):
        lg, nx = fwd([tok])
        hs.append(hashlib.sha256(lg.tobytes()).hexdigest()), toks.append(nx[0])
        tok = nx[0]
    ids, conf = (ctypes.c_int * 8)(), (ctypes.c_float * 8)()
    nb = ck(lib.stbl_draft(m, tok, ids, conf))
    return {"logits": hs, "tokens": toks, "drafts": list(ids)[:nb]}


def bits(x):
    return np.ascontiguousarray(x).view(np.uint32)


PRICE = (ctypes.c_double * 8)(*[0.032 + 0.004 * w for w in range(1, 9)])  # a fixed verify table: 32 ms + 4 ms a position


def rule_rounds(first, n_rounds):
    """n_rounds rounds as bench_suite.py runs them (stbl_draft_auto with a fixed price, the leaf, stbl_rollback_path): their tokens."""
    out, leaves, kept = [first], 0, 0
    for _ in range(n_rounds):
        if out[-1] in eos_ids:
            break
        d, conf = (ctypes.c_int * 8)(), (ctypes.c_float * 8)()
        n_d = ck(lib.stbl_draft_auto(m, out[-1], d, conf, PRICE, 0.003))
        ld, lt = ctypes.c_int(0), ctypes.c_int(-1)
        leaf = lib.stbl_draft_leaf(m, ctypes.byref(ld), ctypes.byref(lt)) == 1
        _, g = fwd([out[-1]] + list(d)[:n_d] + ([lt.value] if leaf else []))
        k = 0
        while k < n_d and d[k] == g[k]:
            k += 1
        kp = leaf and k == ld.value - 1 and g[k] == lt.value
        gk = g[:ld.value] + [g[n_d + 1]] if kp else g[:k + 1]
        ck(lib.stbl_rollback_path(m, len(gk), int(kp), k, g[k] if k < n_d else -1))
        out += gk
        leaves, kept = leaves + leaf, kept + kp
    return out, leaves, kept


def case(name, prompt, pick):  # pick(pos) -> ([(nv, depth)], [(nv, depth) to refuse])
    C = R["cases"][name] = {"prompt_tokens": len(prompt), "depths": {}}
    lib.stbl_reset(m)
    lg = np.empty(V, np.float32)
    t0 = ck(lib.stbl_prefill(m, (ctypes.c_int * len(prompt))(*prompt), len(prompt), ctypes.c_void_p(lg.ctypes.data)))
    # rule rounds with leaves, against one position a forward from the same start
    S_pre = save()
    toks, leaves, kept = rule_rounds(t0, a.rounds)
    load(S_pre)
    ref, tok = [t0], t0
    for _ in range(len(toks) - 1):
        _, nx = fwd([tok])
        ref.append(nx[0])
        tok = nx[0]
    C["rule_rounds"] = {"rounds": a.rounds, "tokens": len(toks), "leaves_hung": leaves, "leaves_kept": kept, "same_as_single": toks == ref}
    R["checks"][f"{name}: rule rounds' tokens = one position a forward"] = toks == ref
    # S0: after the rounds (as the one-position path left it: the same sequence); the main model's next 8 tokens one at a time
    S0, t = save(), ref[-1]
    C["pos"] = lib.stbl_pos(m)
    pairs, refuse = pick(C["pos"])
    g, tok = [], t
    for _ in range(8):
        _, nx = fwd([tok])
        g.append(nx[0])
        tok = nx[0]
    for nv, dep in pairs:
        lab = f"n{nv}d{dep}" if a.sweep else f"d{dep}"
        D = C["depths"][lab if a.sweep else dep] = {}
        pos = C["pos"]
        wrong = (g[dep - 1] + 1) % V
        drafts = g[:dep - 1] + [wrong] + g[dep:nv]
        load(S0)
        LA, gA = fwd([t] + drafts)
        load(S0)
        hung = lib.stbl_leaf_test(m, nv, dep, g[dep - 1])
        D["hung"] = hung
        if hung != 1:
            R["checks"][f"{name} {lab}: the test's leaf hung"] = False
            continue
        LB, gB = fwd([t] + drafts + [g[dep - 1]])
        c1 = bool(np.array_equal(bits(LB[:nv + 1]), bits(LA)))
        ck(lib.stbl_rollback_path(m, dep + 1, 1, dep - 1, g[dep - 1]))
        cb = cont(gB[nv + 1], a.steps)
        hB = state_hash()
        load(S0)
        LC, gC = fwd([t] + g[:dep - 1] + [g[dep - 1]])
        c2 = bool(np.array_equal(bits(LB[nv + 1]), bits(LC[dep])))
        ck(lib.stbl_rollback(m, dep + 1))
        cc = cont(gC[dep], a.steps)
        hC = state_hash()
        load(S0)
        LT, tok = [], t
        for x in [t] + g[:dep]:
            lt, nx = fwd([x])
            LT.append(lt[0])
        ct = cont(nx[0], a.steps)
        hT = state_hash()
        c3b_col = bool(np.array_equal(bits(LT[dep]), bits(LC[dep])))
        # 4: a wrong leaf, not kept
        load(S0)
        lib.stbl_leaf_test(m, nv, dep, (g[dep - 1] + 2) % V)
        LB4, gB4 = fwd([t] + drafts + [(g[dep - 1] + 2) % V])
        ck(lib.stbl_rollback_path(m, dep, 0, dep - 1, gB4[dep - 1]))
        c4b = cont(gB4[dep - 1], a.steps)
        h4b = state_hash()
        load(S0)
        _, gA4 = fwd([t] + drafts)
        ck(lib.stbl_rollback(m, dep))
        c4a = cont(gA4[dep - 1], a.steps)
        h4a = state_hash()
        D.update({"leaf_pos": pos + dep, "tokens_same": gA[:dep] == g[:dep] and gB[:dep] == g[:dep], "c1": c1, "c2": c2,
                  "c3_logits": cb["logits"] == cc["logits"], "c3_drafts": cb["drafts"] == cc["drafts"], "c3_state": hB == hC,
                  "c3b_col": c3b_col, "c3b_logits": ct["logits"] == cc["logits"], "c3b_state": hT == hC,
                  "c4_logits": c4b["logits"] == c4a["logits"], "c4_drafts": c4b["drafts"] == c4a["drafts"], "c4_state": h4b == h4a,
                  "rule_words": [hB[1], hC[1]]})
        for k in ("c1", "c2", "c3_logits", "c3_drafts", "c3_state", "c3b_col", "c3b_logits", "c3b_state", "c4_logits", "c4_drafts", "c4_state"):
            R["checks"][f"{name} {lab}: {k}"] = D[k]
    for nv, rd in refuse:
        load(S0)
        r = lib.stbl_leaf_test(m, nv, rd, g[rd - 1])
        C.setdefault("refuse", []).append({"nv": nv, "depth": rd, "leaf_pos": C["pos"] + rd, "returned": r})
        R["checks"][f"{name}{f' n{nv}d{rd}' if a.sweep else ''}: a leaf completing a group past the dense range not hung"] = r == 0


inp = lambda s: json.load(open(f"{a.bench}/inputs/{s}.json"))["turns"][0]["ids"]
SW = [(nv, d) for nv in range(1, 7) for d in range(1, nv + 1)]
grp = lambda pos, d: (pos + d + 1) % 4 == 0  # noqa: E731  the leaf's position completes an indexer group
case("short", inp(a.short), lambda pos: (SW if a.sweep else [(4, 1), (4, 2), (4, 3)], []))
# the long prompt: two depths whose position does not complete a group and one that does (refused), at the position it reached;
# --sweep: every (nv, depth), the ones completing a group refused
case("long", inp(a.long)[:a.long_len],
     lambda pos: ([x for x in SW if not grp(pos, x[1])], [x for x in SW if grp(pos, x[1])]) if a.sweep else
     ([(4, d) for d in (1, 2, 3, 4) if not grp(pos, d)][:2], [(4, next(d for d in (1, 2, 3, 4) if grp(pos, d)))]))
st = (ctypes.c_double * 11)()
n = lib.stbl_leaf_stats(m, st, 11)
R["leaf_stats"] = dict(zip(["rounds", "hung", "test", "kept", "ref_group", "ref_width", "notfound", "labels", "right", "T", "T0"], list(st)[:n]))
R["ok"] = all(R["checks"].values()) and bool(R["checks"])
R["failed"] = [k for k, v in R["checks"].items() if not v]
json.dump(R, open(os.path.join(a.out, "leaf_check.json"), "w"), indent=1, default=str)
print(f"leaf check: {'ok' if R['ok'] else 'FAILED ' + str(R['failed'])}", flush=True)
lib.stbl_close(m)
