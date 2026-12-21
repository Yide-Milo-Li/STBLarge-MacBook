"""Concurrency on the real checkpoint (a load with sequence slots, every expert resident; run alone on the machine): a batched forward
gives each sequence what its own forward gives, whoever shares the batch.

usage: test_conc.py --ckpt DIR --bench DIR --out DIR [--calib FILE] [--anchor DIR] [--checks cols,cache,ids] [--speed]
                    [--samples a,b,c,d] [--cap N] [--rounds R]
Writes OUT/conc_check.json ({"ok": every check passed, per check its counts}) or with --speed OUT/conc_speed.json. Checks:
  cols   four slots prefilled with four prompts (the fourth a prefix of the first: the same text at other positions); each sequence's
         logits one position at a time (stbl_step, the full head) as the reference; then the same tokens fed in batched forwards of random
         make-up (2 .. 4 slots, 1 .. 7 positions each, at most 8 in all, the slots in random order), each slot keeping a random prefix of its
         positions (a rollback) and going on from there: every column's logits bit for bit its sequence's reference.
  cache  a sequence restored from a saved state of its prompt's first half (made in another slot, then loaded into a third) and the rest
         prefilled, then fed in batched forwards as above: its logits bit for bit the reference of the same sequence prefilled whole.
  rows   (check_rows) a member's reads of a batched forward afterwards (top logits, chosen tokens' logits, GPU sampling) against the same
         slot's reads after its own forward of the same positions.
  ids    each prompt decoded alone (the single-sequence path), then two and four at a time, batched and interleaved (stbl/conc.py's
         scheduler), each to --cap tokens: every request's ids those of its run alone, and those a prefix of its anchor (--anchor DIR:
         <sample>.ids.json, gen_ids[0]); per sample the distinct outputs over all runs ("unique": 1).
  --speed: the same runs to the anchors' length (natural; --cap caps), each run's prompts prefilled first, then decoded together;
         --rounds times in the order 1, batch 2, interleave 2, batch 4, interleave 4 and back: per run the decode seconds, tokens,
         aggregate tok/s (all tokens over the window from the first decode to the last end, and over the window while every request
         decodes), each request's tok/s, the rounds' verify / draft milliseconds by width and batch size, the routed experts a verify forward
         looked up; the GPU clocks each second and the machine's memory before and after. The ids against the runs alone and the anchors.
"""

import argparse
import ctypes
import json
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import conc  # noqa: E402

def mem():
    try:
        d = dict(l.split(":", 1) for l in open("/proc/meminfo").read().splitlines() if ":" in l)
        return {k: d[k].strip() for k in ("MemAvailable", "SwapFree")}
    except OSError:
        return {}


def same(a, b):
    return np.array_equal(np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32))


class Engine:
    def __init__(self, a):
        os.environ.setdefault("STBL_DSPARK", "1")
        st = os.path.join(a.out, "state")
        os.makedirs(st, exist_ok=True)
        self.calib = a.calib if a.calib and os.path.isfile(a.calib) else None  # (the json says which; without one the load measures its own)
        if self.calib:
            shutil.copy(a.calib, os.path.join(st, "calib.json"))
        os.environ["STBL_STATE_DIR"] = st
        os.environ.setdefault("STBL_CACHE_HEADROOM_GIB", str(a.headroom))
        self.lib = conc.bind_lib(ctypes.CDLL(a.lib or os.path.join(HERE, "libstbl.so")))
        V, I, P = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER
        for name, (args, res) in {"stbl_open": ([ctypes.c_char_p, I, I, ctypes.c_char_p, I], V), "stbl_step": ([V, I, V], I),
                                  "stbl_state_size": ([V], ctypes.c_size_t), "stbl_state_save": ([V, V, ctypes.c_size_t], ctypes.c_int64),
                                  "stbl_state_load": ([V, V, ctypes.c_size_t], I), "stbl_pos": ([V], I), "stbl_close": ([V], None)}.items():
            f = getattr(self.lib, name)
            f.argtypes, f.restype = args, res
        err = ctypes.create_string_buffer(1024)
        t0 = time.time()
        self.m = self.lib.stbl_open(a.ckpt.encode(), a.ctx, 0, err, len(err))
        if not self.m:
            sys.exit(f"stbl_open: {err.value.decode()}")
        self.load_s = time.time() - t0
        self.V = self.lib.stbl_vocab(self.m)
        self.sched = None

    def ok(self, r, what):
        if r < 0:
            raise RuntimeError(f"{what}: {self.lib.stbl_error(self.m).decode()}")
        return r


def run_cols(e, s, prompts, steps, rnd, R):
    """The cols / cache checks: returns (columns compared, mismatches, rounds)."""
    lib, m, c = e.lib, e.m, s.c
    V = e.V
    ref, toks = {}, {}
    for k, p in enumerate(prompts):  # each slot: its prompt, then `steps` positions one at a time (the reference)
        s.bind(k)
        lib.stbl_reset(m)
        lg = np.empty(V, np.float32)
        nxt = e.ok(lib.stbl_prefill(m, (ctypes.c_int * len(p))(*p), len(p), lg.ctypes.data), "stbl_prefill")
        t, rows = [nxt], []
        for _ in range(steps):
            buf = np.empty(V, np.float32)
            nxt = e.ok(lib.stbl_step(m, t[-1], buf.ctypes.data), "stbl_step")
            rows.append(buf)
            t.append(nxt)
        ref[k], toks[k] = rows, t
    return ref, toks


def feed_batched(e, s, slots, ref, toks, steps, rnd, R, stats):
    """The tokens of each slot in `slots` fed again (its slot at the prompt's end) in batched forwards; each column against ref."""
    lib, c, V = e.lib, s.c, e.V
    cur = {k: 0 for k in slots}
    while any(cur[k] < steps for k in slots):
        live = [k for k in slots if cur[k] < steps]
        rnd.shuffle(live)
        live = live[:rnd.randint(1, min(R, len(live)))] if len(live) > 1 else live
        room, ns = 8, []
        for i, k in enumerate(live):
            n = rnd.randint(1, max(1, min(steps - cur[k], room - (len(live) - i - 1), 7)))
            ns.append(n)
            room -= n
        flat = [t for k, n in zip(live, ns) for t in toks[k][cur[k]:cur[k] + n]]
        N = len(flat)
        buf = np.empty((N, V), np.float32)
        nx = (ctypes.c_int * N)()
        e.ok(lib.stbl_conc_step(c, len(live), (ctypes.c_int * len(live))(*live), (ctypes.c_int * len(live))(*ns), (ctypes.c_int * N)(*flat),
                                buf.ctypes.data, nx), "stbl_conc_step")
        col = 0
        for k, n in zip(live, ns):
            for j in range(n):
                stats["cols"] += 1
                if not same(buf[col + j], ref[k][cur[k] + j]):
                    stats["bad"] += 1
                    if len(stats["first_bad"]) < 5:
                        stats["first_bad"].append({"slot": k, "pos_index": cur[k] + j, "batch": list(zip(live, ns)),
                                                   "max_abs": float(np.max(np.abs(buf[col + j] - ref[k][cur[k] + j])))})
                if nx[col + j] != toks[k][cur[k] + j + 1]:
                    stats["bad_next"] += 1
            keep = n if rnd.random() < 0.6 else rnd.randint(1, n)
            e.ok(lib.stbl_conc_rollback(c, k, keep), "stbl_conc_rollback")
            stats["rollbacks"] += keep < n
            cur[k] += keep
            col += n
        stats["forwards"] += 1
        stats["widths"][str(N)] = stats["widths"].get(str(N), 0) + 1
        stats["R"][str(len(live))] = stats["R"].get(str(len(live)), 0) + 1


def prefill_slot(e, s, k, p, reset=True):
    s.bind(k)
    if reset:
        e.lib.stbl_reset(e.m)
    lg = np.empty(e.V, np.float32)
    return e.ok(e.lib.stbl_prefill(e.m, (ctypes.c_int * len(p))(*p), len(p), lg.ctypes.data), "stbl_prefill")


def check_cols(e, s, prompts, a):
    rnd = random.Random(1207)
    steps = a.steps
    ref, toks = run_cols(e, s, prompts, steps, rnd, 4)
    st = {"cols": 0, "bad": 0, "bad_next": 0, "rollbacks": 0, "forwards": 0, "widths": {}, "R": {}, "first_bad": []}
    for k, p in enumerate(prompts):
        prefill_slot(e, s, k, p)
    feed_batched(e, s, list(range(len(prompts))), ref, toks, steps, rnd, 4, st)
    st["ok"] = st["cols"] > 0 and st["bad"] == 0 and st["bad_next"] == 0 and st["rollbacks"] > 0 and len(st["R"]) >= 3
    # cache: slot 0's sequence from a state of its prompt's first half, saved in slot 1, loaded into slot 2; the rest prefilled there
    p0 = prompts[0]
    h = len(p0) // 2
    prefill_slot(e, s, 1, p0[:h])
    lib, m = e.lib, e.m
    buf = np.empty(lib.stbl_state_size(m), np.uint8)
    n = e.ok(lib.stbl_state_save(m, buf.ctypes.data, buf.size), "stbl_state_save")
    prefill_slot(e, s, 1, prompts[1])  # slot 1 goes on with something else
    s.bind(2)
    e.ok(lib.stbl_state_load(m, buf.ctypes.data, n), "stbl_state_load")
    nxt = prefill_slot(e, s, 2, p0[h:], reset=False)
    for k in (1, 3):
        prefill_slot(e, s, k, prompts[k])
    cache = {"cols": 0, "bad": 0, "bad_next": 0, "rollbacks": 0, "forwards": 0, "widths": {}, "R": {}, "first_bad": [], "first_token_same": nxt == toks[0][0]}
    ref2 = {2: ref[0], 1: ref[1], 3: ref[3]}
    tk2 = {2: toks[0], 1: toks[1], 3: toks[3]}
    feed_batched(e, s, [2, 1, 3], ref2, tk2, steps, rnd, 3, cache)
    cache["ok"] = cache["cols"] > 0 and cache["bad"] == 0 and cache["bad_next"] == 0 and cache["first_token_same"]
    return st, cache


def check_rows(e, s, prompts, a):
    """rows: what a member reads of a batched forward afterwards (stbl_conc_top1 / _logit_at / _sample_gpu) against what the same slot
    reads after its own forward of the same positions (stbl_top1 / stbl_logit_at / stbl_sample_gpu), from the same saved state: top
    logits and chosen tokens' logits bit for bit; each row's sampled token (serve.Sampler.pick_from on the candidates) the same, and the
    candidates themselves (as sets) when both took the same path. A model whose members cannot sample on the GPU after a batched
    forward (stbl_conc_sample_gpu -2: an output head read from the drive; stbl_conc_logit_at refuses there too, and serve takes such
    requests in rotation) counted in sample_batched_cannot, its rows' top logits still compared. Random make-ups (2 .. 4 slots in random order, 1 .. 4 positions
    each), three sampling settings."""
    import serve
    lib, m, c, V = e.lib, e.m, s.c, e.V
    P, I, D, U = ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_uint64
    for name, args in {"stbl_top1": [P, P], "stbl_logit_at": [P, I, P, P, P], "stbl_sample_gpu": [P, I, P, U, U, D, I, P, P, P, P, P],
                       "stbl_conc_top1": [P, I, P], "stbl_conc_logit_at": [P, I, I, P, P, P],
                       "stbl_conc_sample_gpu": [P, I, I, P, U, U, D, I, P, P, P, P, P]}.items():
        f = getattr(lib, name)
        f.argtypes, f.restype = args, I
    cap = lib.stbl_sample_gpu(m, 0, None, 0, 0, 1.0, 0, None, None, None, None, None)
    if cap <= 0:
        return {"ok": False, "why": f"stbl_sample_gpu cannot ({cap})"}
    rnd = random.Random(1208)
    saved, first = {}, {}
    for k, p in enumerate(prompts):
        first[k] = prefill_slot(e, s, k, p)
        buf = np.empty(lib.stbl_state_size(m), np.uint8)
        saved[k] = (buf, e.ok(lib.stbl_state_save(m, buf.ctypes.data, buf.size), "stbl_state_save"))
    st = {"trials": 0, "rows": 0, "bad_top1": 0, "bad_logit_at": 0, "bad_pick": 0, "same_path": 0, "bad_cands": 0, "errors": 0, "modes": {},
          "first_bad": []}

    def restore(k):
        s.bind(k)
        e.ok(lib.stbl_state_load(m, saved[k][0].ctypes.data, saved[k][1]), "stbl_state_load")

    def reads(k, n, toks, T, topk, seed, conc_seq=None):
        top = np.empty(n, np.float32)
        if conc_seq is None:
            r = lib.stbl_top1(m, top.ctypes.data)
        else:
            r = lib.stbl_conc_top1(c, conc_seq, top.ctypes.data)
        e.ok(r if r == n else -1, f"top1 ({r} rows)")
        pos = np.array([lib.stbl_conc_seq_pos(c, k) - n + j + 1 for j in range(n)], np.int64)
        cnt, tok, y, u, info = (np.zeros(8, np.int32), np.zeros(8 * cap, np.int32), np.zeros(8 * cap, np.float32), np.zeros(8 * cap, np.float64),
                                np.zeros(4, np.int32))
        args = (n, pos.ctypes.data, seed, 0, T, topk, cnt.ctypes.data, tok.ctypes.data, y.ctypes.data, u.ctypes.data, info.ctypes.data)
        r = lib.stbl_sample_gpu(m, *args) if conc_seq is None else lib.stbl_conc_sample_gpu(c, conc_seq, *args)
        if conc_seq is not None and r == -2:  # an output head read from the drive: a member reads only its top logits (serve rotates the rest)
            return top, None, None, None, -2
        else:
            e.ok(r, "sample_gpu")
            sm = serve.Sampler(T, topk or None, None, seed, 0)
            picks = [sm.pick_from(tok[j * cap:j * cap + cnt[j]], y[j * cap:j * cap + cnt[j]], u[j * cap:j * cap + cnt[j]]) for j in range(n)]
            cands = [sorted(zip(tok[j * cap:j * cap + cnt[j]].tolist(), y[j * cap:j * cap + cnt[j]].view(np.uint32).tolist(),
                                u[j * cap:j * cap + cnt[j]].tolist())) for j in range(n)]
        pairs = [(j, toks[j + 1] if j + 1 < n else toks[0]) for j in range(n)] + [(j, (toks[0] * 7 + j) % V) for j in range(n)]
        vals = np.empty(len(pairs), np.float32)
        rows_, tk = (ctypes.c_int * len(pairs))(*[q for q, _ in pairs]), (ctypes.c_int * len(pairs))(*[t for _, t in pairs])
        e.ok(lib.stbl_logit_at(m, len(pairs), rows_, tk, vals.ctypes.data) if conc_seq is None else
             lib.stbl_conc_logit_at(c, conc_seq, len(pairs), rows_, tk, vals.ctypes.data), "logit_at")
        return top, picks, cands, vals, int(info[0])

    for trial in range(a.rows_trials):
        live = rnd.sample(range(len(prompts)), rnd.randint(2, len(prompts)))
        room, ns = 8, []
        for i, _ in enumerate(live):
            n = rnd.randint(1, max(1, min(4, room - (len(live) - i - 1))))
            ns.append(n)
            room -= n
        T, topk, seed = rnd.choice([(0.7, 20, 7), (1.0, 0, 3), (0.3, 0, 5)])
        toks = {k: [first[k]] + [prompts[k][(3 * j + trial) % len(prompts[k])] for j in range(1, n)] for k, n in zip(live, ns)}
        alone = {}
        for k, n in zip(live, ns):  # each slot alone: its own forward of these positions, its reads
            restore(k)
            nx = (ctypes.c_int * n)()
            e.ok(lib.stbl_step_n(m, (ctypes.c_int * n)(*toks[k]), n, None, nx), "stbl_step_n")
            alone[k] = reads(k, n, toks[k], T, topk, seed)
        for k in live:
            restore(k)
        flat = [t for k in live for t in toks[k]]
        nx = (ctypes.c_int * len(flat))()
        e.ok(lib.stbl_conc_step(c, len(live), (ctypes.c_int * len(live))(*live), (ctypes.c_int * len(live))(*ns), (ctypes.c_int * len(flat))(*flat),
                                None, nx), "stbl_conc_step")
        for k, n in zip(live, ns):  # each member's reads of the batched forward, member after member (as the scheduler serves them)
            st["rows"] += n
            try:
                b = reads(k, n, toks[k], T, topk, seed, conc_seq=k)
            except RuntimeError as x:
                st["errors"] += 1
                if len(st["first_bad"]) < 5:
                    st["first_bad"].append({"trial": trial, "slot": k, "batch": list(zip(live, ns)), "error": str(x)})
                continue
            al = alone[k]
            bad = {"top1": not same(al[0], b[0])}
            if b[1] is None:
                st["sample_batched_cannot"] = st.get("sample_batched_cannot", 0) + 1
            else:
                bad["logit_at"], bad["pick"] = not same(al[3], b[3]), al[1] != b[1]
            st["modes"][f"{al[4]}/{b[4]}"] = st["modes"].get(f"{al[4]}/{b[4]}", 0) + 1
            if al[4] == b[4] and b[1] is not None:
                st["same_path"] += 1
                bad["cands"] = al[2] != b[2]
            for x, v in bad.items():
                st["bad_" + x] += bool(v)
            if any(bad.values()) and len(st["first_bad"]) < 5:
                st["first_bad"].append({"trial": trial, "slot": k, "batch": list(zip(live, ns)), "bad": [x for x, v in bad.items() if v]})
        for k, n in zip(live, ns):
            e.ok(lib.stbl_conc_rollback(c, k, n), "stbl_conc_rollback")
        st["trials"] += 1
    st["ok"] = st["rows"] > 0 and not any(st[x] for x in ("bad_top1", "bad_logit_at", "bad_pick", "bad_cands", "errors"))
    return st


def run_set(e, s, feeds, caps, mode, prefill_first=False, record=None):
    s.mode, s.prefill_first, s.record = mode, prefill_first, record
    reqs = [s.submit(conc.Req(f, cap, e.eos, tag=i)) for i, (f, cap) in enumerate(zip(feeds, caps))]
    t0 = time.time()
    s.run()
    return reqs, time.time() - t0


def summarize(reqs, recs):
    t0 = min(r.t_decode0 for r in reqs)
    t1 = max(r.t_done for r in reqs)
    first_end = min(r.t_done for r in reqs)
    toks = sum(len(r.out) - 1 for r in reqs)
    in_all = sum(sum(rc["keeps"]) for rc in recs if rc["t"] <= first_end) if len(reqs) > 1 else toks  # the rounds while every request decodes
    by = {}
    for rc in recs:
        k = f"{rc['kind']} R{rc['R']} N{rc['N']}"
        d = by.setdefault(k, {"rounds": 0, "verify_ms": 0.0, "draft_ms": 0.0, "experts": 0, "kept": 0})
        d["rounds"] += 1
        d["verify_ms"] += rc["verify_s"] * 1e3
        d["draft_ms"] += rc["draft_s"] * 1e3
        d["experts"] += rc["experts"]
        d["kept"] += sum(rc["keeps"])
    for d in by.values():
        n = d["rounds"]
        d["verify_ms"], d["draft_ms"], d["experts"], d["kept"] = round(d["verify_ms"] / n, 3), round(d["draft_ms"] / n, 3), round(d["experts"] / n, 1), round(d["kept"] / n, 3)
    return {"tokens": toks, "decode_s": round(t1 - t0, 3), "agg_tok_s": round(toks / (t1 - t0), 3),
            "all_active_s": round(first_end - t0, 3), "all_active_tokens": in_all,
            "agg_all_active_tok_s": round(in_all / (first_end - t0), 3) if first_end > t0 else None,
            "per_request_tok_s": [round((len(r.out) - 1) / (r.t_done - r.t_decode0), 3) for r in reqs],
            "rounds": len(recs), "by_kind_width": by}


def anchors(a, names):
    out = {}
    for n in names:
        try:
            out[n] = json.load(open(os.path.join(a.anchor, n + ".ids.json")))["gen_ids"][0]
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            out[n] = None
    return out


def ids_runs(e, s, names, feeds, caps, a, speed=False, rounds=1):
    """The single runs, then 2 and 4 at a time batched and interleaved; returns (results, ok)."""
    anc = anchors(a, names) if a.anchor else {n: None for n in names}
    order = [("alone", 1), ("batch", 2), ("interleave", 2), ("batch", 4), ("interleave", 4)]
    seq = []
    for r in range(rounds):
        seq += order if r % 2 == 0 else order[::-1]
    runs, outs = [], {n: [] for n in names}
    alone = {}
    for mode, R in seq:
        groups = [[i] for i in range(len(names))] if R == 1 else [list(range(g, min(g + R, len(names)))) for g in range(0, len(names), R)]
        for g in groups:
            recs = []
            m0, ck = mem(), clocks_start(a.out, f"{mode}{R}-{len(runs)}") if speed else None
            reqs, wall = run_set(e, s, [feeds[i] for i in g], [caps[i] for i in g], "batch" if mode == "alone" else mode, prefill_first=True,
                                 record=recs.append)
            sm = summarize(reqs, recs)
            sm.update({"mode": mode, "R": R, "samples": [names[i] for i in g], "wall_s": round(wall, 3), "mem": [m0, mem()],
                       "clock": clocks_stop(ck), "start": time.strftime("%H:%M:%S", time.localtime(min(q.t_submit for q in reqs)))})
            for i, q in zip(g, reqs):
                outs[names[i]].append(q.out)
                if mode == "alone" and names[i] not in alone:
                    alone[names[i]] = q.out
            sm["ids"] = {}
            for i, q in zip(g, reqs):
                n = names[i]
                an = anc.get(n)
                sm["ids"][n] = {"len": len(q.out), "same_as_alone": q.out == alone.get(n),
                                "anchor_prefix": None if an is None else list(an[:len(q.out)]) == q.out, "stopped": q.stopped}
            runs.append(sm)
            print(f"{mode} R{R} {sm['samples']}: {sm['tokens']} tokens, {sm['agg_tok_s']} tok/s in all, per request {sm['per_request_tok_s']}", flush=True)
    uniq = {n: len({tuple(o) for o in outs[n]}) for n in names}
    ok = all(v["same_as_alone"] and v["anchor_prefix"] is not False for r in runs for v in r["ids"].values()) and all(v == 1 for v in uniq.values())
    return {"runs": runs, "unique": uniq, "ok": ok}, ok


def clocks_start(out, tag):
    nv = shutil.which("nvidia-smi") or "/usr/bin/nvidia-smi"
    path = os.path.join(out, f"clock-{tag}.csv")
    try:
        fh = open(path, "w")
        p = subprocess.Popen([nv, "--query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active",
                              "--format=csv,noheader,nounits", "-lms", "1000"], stdout=fh, stderr=subprocess.STDOUT)
        return (p, fh, path)
    except OSError:
        return None


def clocks_stop(ck):
    if not ck:
        return None
    p, fh, path = ck
    p.terminate()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(timeout=10)
    fh.close()
    sm, thr = [], 0
    for ln in open(path, errors="replace"):
        f = [x.strip() for x in ln.split(",")]
        if len(f) >= 6:
            try:
                sm.append(float(f[1]))
            except ValueError:
                continue
            thr += f[5] not in ("0x0000000000000000", "0", "[N/A]", "N/A")
    sm.sort()
    return {"samples": len(sm), "sm_mhz_median": sm[len(sm) // 2] if sm else None, "sm_mhz_min": sm[0] if sm else None, "throttled": thr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib")
    ap.add_argument("--anchor")
    ap.add_argument("--lib")
    ap.add_argument("--checks", default="cols,cache,ids")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--samples", default="en-story,c-hashtable,py-lru,zh-essay")
    ap.add_argument("--cap", type=int, default=0, help="tokens a request generates at most (0: its anchor's length, else 2048)")
    ap.add_argument("--steps", type=int, default=24, help="cols / cache: positions fed per sequence")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--rows-trials", type=int, default=16, help="rows: batched forwards whose members' reads are checked")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--slot-ctx", type=int, default=8192)
    ap.add_argument("--headroom", type=float, default=10.0, help="GiB the expert cache leaves free (the slots' buffers come out of it)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = a.samples.split(",")
    feeds = [json.load(open(os.path.join(a.bench, "inputs", n + ".json")))["turns"][0]["ids"] for n in names]
    e = Engine(a)
    gc = json.load(open(os.path.join(a.ckpt, "generation_config.json"))).get("eos_token_id")
    e.eos = gc if isinstance(gc, list) else [gc]
    m_load = mem()
    import run  # (the draft rule's verify table, before the slots: its measurement starts the load's sequence over)
    s = conc.Scheduler(e.lib, e.m, 4, a.slot_ctx, chunk=512, verify_s=run.verify_table(e.lib, e.m, run.Tok(a.ckpt)))
    res = {"load_s": round(e.load_s, 1), "mem_after_load": m_load, "mem_after_slots": mem(), "samples": names, "calib_used": e.calib}
    anc = anchors(a, names) if a.anchor else {}
    res["anchors_found"] = sum(v is not None for v in anc.values())
    caps = [a.cap or (len(anc[n]) if anc.get(n) else 2048) for n in names]
    if a.cap and anc:
        caps = [min(a.cap, len(anc[n])) if anc.get(n) else a.cap for n in names]
    res["caps"] = caps
    t0 = time.time()
    try:
        if a.speed:
            r, ok = ids_runs(e, s, names, feeds, caps, a, speed=True, rounds=a.rounds)
            res["speed"], res["ids_ok"] = r, ok
            res["ok"] = True  # data: the judgement reads the numbers
            name = "conc_speed.json"
        else:
            checks = a.checks.split(",")
            ok = True
            if "cols" in checks or "cache" in checks:
                prompts = [feeds[0], feeds[1], feeds[2], feeds[0][:max(9, len(feeds[0]) * 2 // 3)]]  # the fourth: a prefix of the first
                st, cache = check_cols(e, s, prompts, a)
                res["cols"], res["cache"] = st, cache
                ok = ok and st["ok"] and cache["ok"]
                print(f"cols: {st['cols']} columns in {st['forwards']} forwards, {st['bad']} differ; cache: {cache['cols']} columns, {cache['bad']} differ",
                      flush=True)
            if "rows" in checks:
                rs = check_rows(e, s, [feeds[0], feeds[1], feeds[2], feeds[3]], a)
                res["rows"] = rs
                ok = ok and rs["ok"]
                print(f"rows: {rs.get('rows')} rows in {rs.get('trials')} batched forwards; top1 {rs.get('bad_top1')}, logit_at {rs.get('bad_logit_at')}, "
                      f"picks {rs.get('bad_pick')}, candidates {rs.get('bad_cands')} differ; paths {rs.get('modes')}", flush=True)
            if "ids" in checks:
                r, iok = ids_runs(e, s, names, feeds, caps, a)
                res["ids"] = r
                ok = ok and iok
            res["ok"] = ok
            name = "conc_check.json"
    except Exception as x:  # noqa: BLE001  (the json says what stopped it)
        res["ok"], res["error"] = False, repr(x)
        name = "conc_speed.json" if a.speed else "conc_check.json"
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(a.out, name), "w"), indent=1, default=str)
    print("ok" if res["ok"] else "FAIL", res.get("error", ""), flush=True)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
