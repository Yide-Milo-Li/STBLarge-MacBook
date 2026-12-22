"""Several requests at once on one loaded model: the engine's sequence slots (stbl.h stbl_conc_*) and a scheduler over them: test_conc.py's
reference scheduler (its ids and --speed checks). serve --parallel has its own (serve_conc.py); nothing else imports this file.

Scheduler(..., slots=R, ctx_each=CTX): R slots, slot 0 the load's own sequence (the load's context), the others CTX positions each (default
32768, at most the load's).

A request (Req) holds a slot from its first prefill chunk to its end: its prompt is prefilled in chunks (`chunk` tokens, default 512)
between rounds, then it decodes in rounds. Each scheduler step does one unit of work and returns:
  - a prefill chunk of the request whose turn it is (requests with prompt left take turns with the decode rounds);
  - a decode round over the requests that are decoding:
      one request, or mode "interleave": a single-sequence round of one of them (its slot bound; the leaf and the early n-gram reads as
      on the single path), the next one the next step;
      several and mode "batch": a batched round: each request's draft (stbl_conc_draft: at most its share of the 8 columns, the share
      handed out in turn, a share a request leaves unused going to the ones after it; no leaf), one verify forward of every request's
      positions (stbl_conc_step), then each request's accepted tokens and rollback (stbl_conc_rollback).
Every request's tokens are those it would get alone (greedy: bit for bit; a Choice's picks come from the same logits): a batched forward
gives each sequence the logits of its own forward. The draft counts follow each request's own rule; the verify cost line it prices
them with is fitted per batch size R (seconds ~ a_R + s_R x columns over the batched forwards of R requests) and each request pays
a_R / R and s_R (R = 1: the single path's own line, as serve.py's).

Req.phase is "queued" (no slot yet; queue_pos its place), "prefill" (prefilled / len(feed) tokens fed), "decode" or "done"; the
scheduler calls on_progress(req) after each unit of work that touched it (a server sends its heartbeat bytes from there).
"""

import ctypes
import time
from collections import deque

import numpy as np

from run import VerifyCost, before_stop


def bind_lib(lib):
    """The concurrency entry points' signatures on a ctypes handle of libstbl.so."""
    V, I, D, P = ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.POINTER
    sig = {"stbl_conc_open": ([V, I, I], V), "stbl_conc_bind": ([V, I], I), "stbl_conc_bound": ([V], I), "stbl_conc_slots": ([V], I),
           "stbl_conc_seq_ctx": ([V, I], I), "stbl_conc_seq_pos": ([V, I], I),
           "stbl_conc_draft": ([V, I, I, I, V, V, D, D, D], I), "stbl_conc_step": ([V, I, V, V, V, V, V], I),
           "stbl_conc_rollback": ([V, I, I], I),
           # the single-sequence entry points the scheduler calls on a bound slot
           "stbl_vocab": ([V], I), "stbl_error": ([V], ctypes.c_char_p), "stbl_draft_lazy": ([V], I), "stbl_reset": ([V], None),
           "stbl_prefill": ([V, V, I, V], I), "stbl_step_n": ([V, V, I, V, V], I),
           "stbl_draft_auto": ([V, I, V, V, D, D, D], I), "stbl_draft_leaf": ([V, P(I), P(I)], I),
           "stbl_rollback_path": ([V, I, I, I, I], I), "stbl_stats": ([V, P(ctypes.c_uint64), P(ctypes.c_uint64)], None)}
    for name, (args, res) in sig.items():
        f = getattr(lib, name)
        f.argtypes, f.restype = args, res
    return lib


class Req:
    """One request: feed (the token ids to prefill: its prompt, after what its slot already holds), cap (most tokens to generate),
    eos_ids; optional choice (serve.py's Choice: picks from the full logits) and stopper (Stopper.cut); emit(out) after its tokens
    grow; alive() False ends it (the client left). After it is done: out (the generated tokens; out[0] from the prefill), stopped,
    stats."""

    def __init__(self, feed, cap, eos_ids, choice=None, stopper=None, emit=None, alive=None, slot=None, tag=None):
        self.feed, self.cap, self.eos_ids = list(feed), cap, frozenset(eos_ids)
        self.choice, self.stopper, self.emit, self.alive, self.tag = choice, stopper, emit, alive, tag
        self.want_slot, self.slot = slot, None  # want_slot: a given slot (its sequence goes on), else any free one
        self.phase, self.prefilled, self.queue_pos, self.out, self.stopped = "queued", 0, 0, [], None
        self.cost, self.draft_avg = VerifyCost(), 0.022  # the single-path rounds' line (serve.py's)
        self.t_submit, self.t_first, self.t_done, self.t_decode0 = time.time(), None, None, None
        self.rounds, self.batched_rounds = 0, 0

    def status(self):
        return {"phase": self.phase, "queue_pos": self.queue_pos, "prefilled": self.prefilled, "prompt": len(self.feed),
                "generated": len(self.out), "slot": self.slot}


class Scheduler:
    def __init__(self, lib, m, slots, ctx_each=32768, mode="batch", chunk=512, on_progress=None, record=None):
        self.lib, self.m = bind_lib(lib), m
        self.c = lib.stbl_conc_open(m, slots, ctx_each)
        if not self.c:
            raise RuntimeError(f"stbl_conc_open: {lib.stbl_error(m).decode()}")
        self.nslots, self.mode, self.chunk, self.on_progress, self.record = slots, mode, chunk, on_progress, record
        self.vocab = lib.stbl_vocab(m)
        self.lazy = bool(lib.stbl_draft_lazy(m))
        self.queue, self.active, self.free = deque(), [], list(range(slots))
        self.turn = 0            # whose turn: the decode rounds and the prefill chunks take turns; the batch's start rotates
        self.cost = {}           # R -> VerifyCost of the batched forwards of R requests
        self.logits = np.empty(self.vocab, np.float32)
        self.prefill_first = False  # True: every prompt prefilled before any decode round (measurements: the requests decode together)

    # ---- engine calls
    def check(self, r):
        if r < 0:
            raise RuntimeError(f"stbl: {self.lib.stbl_error(self.m).decode()}")
        return r

    def bind(self, slot):
        self.check(self.lib.stbl_conc_bind(self.c, slot))

    def pos(self, slot):
        return self.lib.stbl_conc_seq_pos(self.c, slot)

    # ---- requests
    def submit(self, req):
        self.queue.append(req)
        self.admit()
        return req

    def admit(self):
        for i, r in enumerate(list(self.queue)):
            s = r.want_slot if r.want_slot is not None and r.want_slot in self.free else None
            if s is None and r.want_slot is None:  # a new sequence: a free slot long enough (8: a verify's columns past its last token)
                s = next((k for k in self.free if self.lib.stbl_conc_seq_ctx(self.c, k) >= len(r.feed) + r.cap + 8), None)
            if s is None:
                continue
            self.queue.remove(r)
            self.free.remove(s)
            r.slot, r.phase = s, "prefill"
            self.active.append(r)
            self.notify(r)
        for i, r in enumerate(self.queue):
            r.queue_pos = i + 1

    def finish(self, r, why=None):
        r.phase, r.t_done = "done", time.time()
        r.stopped = r.stopped or why
        self.active.remove(r)
        self.free.append(r.slot)
        self.notify(r)
        self.admit()

    def notify(self, r):
        if self.on_progress:
            self.on_progress(r)

    def idle(self):
        return not self.active and not self.queue

    # ---- one unit of work
    def step(self):
        pre = [r for r in self.active if r.phase == "prefill"]
        dec = [r for r in self.active if r.phase == "decode"]
        if not pre and not dec:
            return False
        self.turn += 1
        if pre and (self.prefill_first or not dec or self.turn % 2):
            self.prefill_chunk(pre[0])
        elif len(dec) == 1 or self.mode == "interleave":
            self.single_round(dec[self.turn // 2 % len(dec)] if self.mode == "interleave" else dec[0])
        else:
            self.batched_round(dec)
        return True

    def run(self):
        while self.step():
            pass

    def prefill_chunk(self, r):
        self.bind(r.slot)
        if r.prefilled == 0 and r.want_slot is None:
            self.lib.stbl_reset(self.m)  # a new sequence in a slot another request left
        part = r.feed[r.prefilled:r.prefilled + self.chunk]
        arr = (ctypes.c_int * len(part))(*part)
        tok = self.check(self.lib.stbl_prefill(self.m, arr, len(part), self.logits.ctypes.data))
        r.prefilled += len(part)
        if r.prefilled == len(r.feed):
            r.out = [r.choice.first(self.logits, self.pos(r.slot), tok) if r.choice else tok]
            r.phase, r.t_first, r.t_decode0 = "decode", time.time(), time.time()
            if r.emit:
                r.emit(r.out)
            if self.ended(r):
                return
        self.notify(r)

    def ended(self, r, keep_going=True):
        """Ends r when its last token closes it (an eos id, the cap, a stop); True when it did."""
        why = None
        if r.out[-1] in r.eos_ids:
            why = "eos"
        elif len(r.out) >= r.cap:
            why = "length"
        elif r.stopped:
            why = r.stopped
        elif r.alive is not None and not r.alive():
            why = "client left"
        if why:
            self.finish(r, why)
        return why is not None

    @staticmethod
    def ends(r):
        """The tokens that end r's generation, as serve.py's turn takes them: its eos ids, and its stop_token_ids unless its Choice is
        lenient (stop strings are text: not here)."""
        return r.eos_ids | (r.stopper.ids if r.stopper and not (r.choice is not None and r.choice.r) else frozenset())

    def accept(self, r, toks, n_d, leaf, depth, g, k_rows):
        """r's kept tokens of a verify forward (g: its columns' picks), its rollback; returns (keep, leaf kept)."""
        d = toks[1:1 + n_d]
        k = 0
        while k < n_d and d[k] == g[k]:
            k += 1
        kept = leaf and k == depth - 1 and g[k] == toks[n_d + 1]
        gk = g[:depth] + [g[n_d + 1]] if kept else g[:k + 1]
        keep = min(next((q + 1 for q in range(len(gk)) if gk[q] in r.eos_ids), len(gk)), r.cap - len(r.out))
        if r.stopper:
            q = r.stopper.cut(r.out, gk[:keep])
            if q:
                keep, r.stopped = q, "stop"
        if r.choice is not None:
            r.choice.took((list(range(depth)) + [n_d + 1] if kept else list(range(k + 1)))[:keep])
        return gk, k, keep, kept

    def single_round(self, r):
        """serve.py's decode round for r alone, on its slot (the leaf and the early reads as there)."""
        lib, m = self.lib, self.m
        self.bind(r.slot)
        d, conf = (ctypes.c_int * 8)(), (ctypes.c_float * 8)()
        t1 = time.time()
        n_d = self.check(lib.stbl_draft_auto(m, r.out[-1], d, conf, *r.cost.fit(), r.draft_avg))
        t2 = time.time()
        r.draft_avg = 0.9 * r.draft_avg + 0.1 * (t2 - t1)
        ld, lt = ctypes.c_int(0), ctypes.c_int(-1)
        leaf = self.lazy and lib.stbl_draft_leaf(m, ctypes.byref(ld), ctypes.byref(lt)) == 1
        if (n_s := before_stop(d, n_d, self.ends(r))) < n_d or leaf and lt.value in self.ends(r):  # as serve.py
            n_d, leaf = n_s, False
        toks = [r.out[-1]] + list(d)[:n_d] + ([lt.value] if leaf else [])
        p = self.pos(r.slot)
        arr, nx = (ctypes.c_int * len(toks))(*toks), (ctypes.c_int * len(toks))()
        buf = np.empty((len(toks), self.vocab), np.float32) if r.choice is not None else None
        h0 = self.hits()
        self.check(lib.stbl_step_n(m, arr, len(toks), None if buf is None else buf.ctypes.data, nx))
        t3 = time.time()
        g = r.choice.round(buf, toks, n_d, leaf, ld.value, p, list(nx)) if r.choice is not None else list(nx)
        r.cost.add(len(toks), t3 - t2)
        gk, k, keep, kept = self.accept(r, toks, n_d, leaf, ld.value, g, None)
        self.check(lib.stbl_rollback_path(m, keep, int(kept and keep == len(gk)), k, g[k] if k < n_d else -1))
        self.rec("single", [r], [len(toks)], t2 - t1, t3 - t2, self.hits() - h0, [keep])
        self.took(r, gk[:keep])

    def batched_round(self, dec):
        lib, m = self.lib, self.m
        R = min(len(dec), 8)
        start = self.turn // 2 % len(dec)
        reqs = (dec[start:] + dec[:start])[:R]
        cost = self.cost.setdefault(R, VerifyCost())
        a, s = cost.fit()
        rem, cols = 8 - R, []
        t1 = time.time()
        for i, r in enumerate(reqs):
            cap = -(-rem // (R - i))
            d, conf = (ctypes.c_int * 8)(), (ctypes.c_float * 8)()
            t0 = time.time()
            n_d = self.check(lib.stbl_conc_draft(self.c, r.slot, r.out[-1], cap, d, conf, a / R, s, r.draft_avg))
            n_d = before_stop(d, n_d, self.ends(r))  # the columns from an end token on go to the requests after it
            r.draft_avg = 0.9 * r.draft_avg + 0.1 * (time.time() - t0)
            rem -= n_d
            cols.append([r.out[-1]] + list(d)[:n_d])
        t2 = time.time()
        ns = [len(x) for x in cols]
        flat = [t for x in cols for t in x]
        N = len(flat)
        want = any(r.choice is not None for r in reqs)
        buf = np.empty((N, self.vocab), np.float32) if want else None
        seqs = (ctypes.c_int * R)(*[r.slot for r in reqs])
        nsa = (ctypes.c_int * R)(*ns)
        arr, nx = (ctypes.c_int * N)(*flat), (ctypes.c_int * N)()
        p0 = [self.pos(r.slot) for r in reqs]
        h0 = self.hits()
        self.check(lib.stbl_conc_step(self.c, R, seqs, nsa, arr, None if buf is None else buf.ctypes.data, nx))
        t3 = time.time()
        cost.add(N, t3 - t2)
        nx, col, keeps = list(nx), 0, []
        for i, r in enumerate(reqs):
            n = ns[i]
            g = nx[col:col + n]
            if r.choice is not None:
                g = r.choice.round(buf[col:col + n], cols[i], n - 1, False, 0, p0[i], g)
            gk, k, keep, kept = self.accept(r, cols[i], n - 1, False, 0, g, None)
            self.check(lib.stbl_conc_rollback(self.c, r.slot, keep))
            keeps.append(keep)
            r.batched_rounds += 1
            self.took(r, gk[:keep])
            col += n
        self.rec("batch", reqs, ns, t2 - t1, t3 - t2, self.hits() - h0, keeps)

    def took(self, r, new):
        r.out += new
        r.rounds += 1
        if r.emit:
            r.emit(r.out)
        if not self.ended(r):
            self.notify(r)

    def hits(self):
        h, mi = ctypes.c_uint64(), ctypes.c_uint64()
        self.lib.stbl_stats(self.m, ctypes.byref(h), ctypes.byref(mi))
        return h.value + mi.value

    def rec(self, kind, reqs, ns, draft_s, verify_s, experts, keeps):
        """A round's record (record: a callable, e.g. list.append): kind, the requests' tags, columns, draft / verify seconds, the routed
        experts the verify forward looked up (its layers' unions summed), tokens kept."""
        if self.record is not None:
            self.record({"kind": kind, "R": len(reqs), "tags": [r.tag for r in reqs], "ns": ns, "N": sum(ns), "draft_s": round(draft_s, 6),
                         "verify_s": round(verify_s, 6), "experts": experts, "keeps": keeps, "t": time.time()})
