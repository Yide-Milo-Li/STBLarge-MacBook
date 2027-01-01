"""serve.py --parallel N (serve_conc.py) on a stand-in library with sequence slots (no GPU, no weights).

FakeConcLib is test_serve.py's FakeLib with slots: each slot its own sequence (bound with stbl_conc_bind; stbl_conc_draft /
stbl_conc_step / stbl_conc_rollback as stbl.h has them), while the leaf's one-round state and the last forward's rows stay the
engine's (one of each, as core/leaf.h and the output head have them: a round that is not atomic, or a GPU pick after a batched
forward, reads someone else's). Its model is test_serve.py's: a position's logits are a hash of every token before it, so a token
of another request in the context changes all that follows.

Each scenario serves a set of requests from 4 client threads (different lengths, stream or not, greedy / sampled with seeds /
json_schema / tools / logprobs / stop / n 2 / completions, one client that leaves, one prompt too long for a 400, two requests on
one conversation id, then follow-ups that resume their conversations and checkpoints) and compares each request's output ids with
the same request alone on serve.Engine (one request at a time). Counter-examples (broken variants) must make it fail.

usage: test_serve_conc.py [--only GROUP,...] [CHECKPOINT_DIR]   (config.json and chat_template.jinja, as test_serve.py; --list: the groups)
Exit status 0 only when every check passes and every counter-example is caught.
"""

import argparse
import contextlib
import ctypes
import itertools
import json
import os
import socket
import sys
import tempfile
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_serve as ts  # noqa: E402

TIMEOUT = 30.0


class FakeConcLib(ts.FakeLib):
    def __init__(self, model, rows=True):
        self.slots, self.cur, self.nslot = {0: {"seq": [], "batch": None}}, 0, 1
        super().__init__(model)
        self.conc_ok, self.conc_err = True, b""
        # a batched forward's rows of each slot (stbl_conc_top1 / _logit_at / _sample_gpu); a rollback after it overwrites the head's buffers
        # (as the engine may: what reads them must come first); rows False: a library before those entry points
        self.batch_no, self.windows, self.clobbered, self.conc_reads = 0, {}, False, {"top1": 0, "logit_at": 0, "sample_gpu": 0}
        if rows:
            self.stbl_conc_top1, self.stbl_conc_logit_at, self.stbl_conc_sample_gpu = self._conc_top1, self._conc_logit_at, self._conc_sample_gpu
        self.head_rows = rows == "head_rows"  # an output head read from the drive by rows (GLM-5.3-Flash): logit_at refused, sample_gpu -2

    seq = property(lambda self: self.slots[self.cur]["seq"], lambda self, v: self.slots[self.cur].__setitem__("seq", v))
    batch = property(lambda self: self.slots[self.cur]["batch"], lambda self, v: self.slots[self.cur].__setitem__("batch", v))

    def stbl_conc_open(self, m, seqs, ctx_each):
        if not self.conc_ok:
            self.err = self.conc_err
            return None
        self.nslot = seqs
        for k in range(1, seqs):
            self.slots[k] = {"seq": [], "batch": None}
        print(f"stbl: STBL_CONC: {seqs} sequence slots (stand-in)", file=sys.stderr, flush=True)  # the line core/conc.cu prints
        return 7

    def stbl_conc_bind(self, c, k):
        if not 0 <= k < self.nslot:
            return self._fail(f"stbl_conc: no slot {k}")
        if k != self.cur:
            self.last_rows = None  # conc_load: top1_n = -1
        self.cur = k
        return 0

    def stbl_conc_seq_pos(self, c, k):
        b = self.slots[k]["batch"]
        return len(self.slots[k]["seq"]) + (b[1] if b else 0)

    def stbl_conc_seq_ctx(self, c, k):
        return 4096

    def stbl_conc_draft(self, c, seq, token, cap, d, conf, a, s, ds):
        """stbl_draft_auto's drafts for slot seq, at most cap, no leaf (the engine's leaf left as it was)."""
        self.stbl_conc_bind(c, seq)
        leaf, rounds, mx = self.leaf, self.rounds, self.max_drafts
        self.max_drafts = max(0, min(mx, cap))
        n = self.stbl_draft_auto(None, token, d, conf, a, s, ds) if cap > 0 else 0
        self.max_drafts, self.leaf, self.rounds = mx, leaf, rounds + 1
        if cap <= 0:
            for j in range(8):
                d[j], conf[j] = -1, float("nan")
        return min(n, cap)

    def stbl_conc_step(self, c, R, seqs, ns, tokens, logits, nx):
        S, n = [seqs[i] for i in range(R)], [ns[i] for i in range(R)]
        if len(set(S)) != R or sum(n) > 8 or min(n) < 1:
            return self._fail("stbl_conc_step: bad batch")
        bound, rows, col = self.cur, [], 0
        time.sleep(self.step_delay)
        for i, k in enumerate(S):
            self.cur = k
            if self.batch or not self.seq:
                self.cur = bound
                return self._fail(f"stbl_conc_step: slot {k} not ready")
            toks = [tokens[col + j] for j in range(n[i])]
            for j in range(n[i]):
                z = self.M.logits(self.seq + toks[:j + 1])
                rows.append(z)
                nx[col + j] = int(np.argmax(z))
            self.batch = (len(self.seq), n[i], toks, None)
            col += n[i]
        self.cur = bound
        self._write(logits, rows)
        self.last_rows, self.batch_rows = None, rows  # the head's rows: the whole batch's (a GPU pick reads its first n)
        self.batch_no, self.clobbered, col = self.batch_no + 1, False, 0
        for i, k in enumerate(S):
            self.windows[k] = (self.batch_no, rows[col:col + n[i]])
            col += n[i]
        return 0

    def stbl_conc_rollback(self, c, seq, keep):
        self.stbl_conc_bind(c, seq)
        leaf = self.leaf
        r = self.stbl_rollback_path(None, keep, 0, 0, -1)
        self.leaf = leaf
        self.clobbered = True
        return r

    def _rows(self, seq):
        w = self.windows.get(seq)
        if not w or w[0] != self.batch_no or self.clobbered or not self.slots[seq]["batch"]:
            self._fail(f"stbl_conc: slot {seq} is not right after a batched forward it was in")
            return None
        return w[1]

    def _conc_top1(self, c, seq, out):
        rows = self._rows(seq)
        if rows is None:
            return -1
        self.conc_reads["top1"] += 1
        for j, z in enumerate(rows):
            out[j] = float(z.max())
        return len(rows)

    def _conc_logit_at(self, c, seq, count, rows_, toks, out):
        rows = self._rows(seq)
        if rows is None:
            return -1
        if self.head_rows:
            return self._fail("stbl_conc_logit_at: the head is not screened (STBL_HEAD_SCREEN=1)")
        self.conc_reads["logit_at"] += 1
        for i in range(count):
            r, t = rows_[i], toks[i]
            if not 0 <= r < len(rows) or not 0 <= t < ts.VOCAB:
                return self._fail("stbl_conc_logit_at: bad pair")
            out[i] = float(rows[r][t])
        return 0

    def _conc_sample_gpu(self, c, seq, n, pos, seed, choice, T, topk, cnt, tok, y, u, info):
        if self.head_rows:
            return -2
        if n == 0:
            return self.SG_CAP
        rows = self._rows(seq)
        if rows is None:
            return -1
        if n != len(rows):
            return self._fail("stbl_conc_sample_gpu: wrong row count")
        self.conc_reads["sample_gpu"] += 1
        bound, keep = self.cur, self.batch_rows
        self.cur, self.batch_rows = seq, rows
        try:
            return ts.FakeLib.sample_gpu(self, None, n, pos, seed, choice, T, topk, cnt, tok, y, u, info)
        finally:
            self.cur, self.batch_rows = bound, keep

    def sample_gpu(self, m, n, pos, seed, choice, T, topk, cnt, tok, y, u, info):
        keep = self.batch_rows
        if n and keep is not None:
            self.batch_rows = keep[:n]  # stbl_sample_gpu reads the last forward's first n rows
        try:
            return super().sample_gpu(m, n, pos, seed, choice, T, topk, cnt, tok, y, u, info)
        finally:
            self.batch_rows = keep


def make_conc(ckpt, slots, sgpu=False, max_queue=0, model=None, lib=None, ctx=4096):
    import serve
    import serve_conc
    model = model or ts.Model()
    lib = lib or FakeConcLib(model)
    if sgpu:
        lib.stbl_sample_gpu = lib.sample_gpu
    work = tempfile.mkdtemp(prefix="stbl-test-conc-")
    so = os.path.join(work, "fake.so")
    with open(so, "wb") as f:
        f.write(b"fake")
    real = ctypes.CDLL
    ctypes.CDLL = lambda name, *a, **k: ts.LibProxy(lib) if name == so else real(name, *a, **k)
    serve.Tok = lambda ck: ts.FakeTok()
    serve.CKPT = ckpt
    events = []
    try:
        eng = serve_conc.conc_engine(serve)(argparse.Namespace(
            lib=so, ctx=ctx, state_dir=os.path.join(work, "state"), session_budget_gib=0.5, max_prefixes=8, prefix_min=8,
            parallel=slots, max_queue=max_queue, conc_events=events))
    finally:
        ctypes.CDLL = real
    eng.t_start, eng.fake, eng.model, eng.events = 0, lib, model, events
    return eng


class Server:
    """serve's HTTP handler on eng (a Handler class of its own, so servers of earlier scenarios keep theirs)."""

    def __init__(self, eng, dev=False):  # dev: --server-dev-mode
        import serve
        H = type("H", (serve.Handler,), {"eng": eng, "dev_mode": dev})
        self.httpd = serve.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True).start()  # (close() waits for one poll)
        self.port = self.httpd.server_address[1]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def http(port, path, body, close_after=None):
    """(status, reply bytes) of one POST on a plain socket (Connection: close); close_after: leave that many seconds after the
    first bytes of the reply arrive (None, b"")."""
    data = json.dumps(body).encode()
    s = socket.create_connection(("127.0.0.1", port), timeout=TIMEOUT)
    deadline = time.time() + TIMEOUT  # in all (a stream that only gets heartbeats would never time out by itself)
    try:
        s.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n"
                  f"Connection: close\r\n\r\n".encode() + data)
        raw = b""
        t_end = None
        while True:
            left = deadline - time.time()
            if left <= 0:
                return -1, b""
            s.settimeout(left)
            try:
                b = s.recv(65536)
            except socket.timeout:
                return -1, b""
            if not b:
                break
            raw += b
            if close_after is not None:
                t_end = t_end or time.time() + close_after
                if time.time() >= t_end:
                    return None, b""
    finally:
        s.close()
    head, _, rest = raw.partition(b"\r\n\r\n")
    return int(head.split(b" ", 2)[1]), rest


def result(code, body, stream):
    """What a reply says of the request's output: ids per choice (stbl_ids), or the text (completions), or the error."""
    if code is None:
        return ("left",)
    text = body.decode(errors="replace")
    if code != 200:
        return ("http", code)
    if not stream:
        r = json.loads(text)
        if "choices" in r and "text" in r["choices"][0]:
            lp = r["choices"][0].get("logprobs")
            return ("text", r["choices"][0]["text"]) + ((lp["token_logprobs"],) if lp else ())
        st = r.get("stbl") or {}
        return ("ids", [c.get("ids") for c in st["choices"]] if "choices" in st else [st.get("ids")])
    data = [json.loads(x[6:]) for x in text.split("\n") if x.startswith("data: ") and x != "data: [DONE]"]
    if any("error" in d for d in data):
        return ("stream-error", [d["error"]["message"] for d in data if "error" in d])
    if data and data[0].get("object") == "text_completion":
        return ("text", "".join(c["text"] for d in data for c in d.get("choices", [])))
    ids = [d["stbl"].get("ids") for d in data if "stbl" in d]
    return ("ids", ids)


SYS = ts.SYS
LONG = "Summarize the following carefully. " + " ".join(f"item {i} is {'abc'[i % 3]}" for i in range(140))  # > 1500 tokens
SCHEMA = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}}


def requests_set():
    """(name, path, body, stream, close_after) of the first wave."""
    u = lambda t: [{"role": "user", "content": t}]  # noqa: E731
    R = [("greedy_short", "/v1/chat/completions", {"messages": u("hello there"), "max_tokens": 40}, False, None),
         ("greedy_long_prompt", "/v1/chat/completions", {"messages": u(LONG), "max_tokens": 60}, True, None),
         ("sample_topk", "/v1/chat/completions", {"messages": u("tell a story"), "max_tokens": 70, "temperature": 0.8, "top_k": 6,
                                                  "seed": 11}, True, None),
         ("sample_topp_long", "/v1/chat/completions", {"messages": u(LONG[:900]), "max_tokens": 50, "temperature": 0.7, "top_p": 0.9,
                                                       "seed": 5}, False, None),
         ("sample_T", "/v1/chat/completions", {"messages": u("a poem"), "max_tokens": 60, "temperature": 1.0, "seed": 3}, False, None),
         ("json_schema", "/v1/chat/completions", {"messages": u("weather as json"), "max_tokens": 80, "response_format": SCHEMA}, False, None),
         ("json_goes_on", "/v1/chat/completions", {"messages": u("weather as json") + [{"role": "assistant", "content": "Here: "}], "max_tokens": 80,
                                                   "response_format": SCHEMA, "chat_template_kwargs": {"enable_thinking": True}}, False, None),
         ("tools_required", "/v1/chat/completions", {"messages": [SYS] + u("weather in Irvine?"), "tools": ts.TOOLS,
                                                     "tool_choice": "required", "max_tokens": 60}, False, None),
         ("tools_auto_stream", "/v1/chat/completions", {"messages": u("weather?"), "tools": ts.TOOLS, "max_tokens": 50}, True, None),
         ("logprobs", "/v1/chat/completions", {"messages": u("count"), "max_tokens": 30, "logprobs": True, "top_logprobs": 3}, False, None),
         ("stop", "/v1/chat/completions", {"messages": u("say e"), "max_tokens": 60, "stop": ["e"]}, True, None),
         ("stop_thinking", "/v1/chat/completions", {"messages": u("think of e"), "max_tokens": 160, "stop": ["e"], "thinking_budget": 12,
                                                    "chat_template_kwargs": {"enable_thinking": True}}, True, None),
         ("system_prefix", "/v1/chat/completions", {"messages": [SYS] + u("short one"), "max_tokens": 45}, False, None),
         ("too_long_400", "/v1/chat/completions", {"messages": u("y" * 5000), "max_tokens": 10}, False, None),
         ("leaves", "/v1/chat/completions", {"messages": u("a long answer please"), "max_tokens": 400}, True, 0.15),
         ("n2_sampled", "/v1/chat/completions", {"messages": u("two ways"), "max_tokens": 30, "n": 2, "temperature": 0.9,
                                                 "seed": 21}, False, None),
         ("completion", "/v1/completions", {"prompt": "abc def", "max_tokens": 40}, False, None),
         ("echo_logprobs", "/v1/completions", {"prompt": "abc def, and what comes after it", "max_tokens": 40, "echo": True, "logprobs": 2}, False, None),
         # the lenient knob (stbl_top1 / stbl_logit_at after the forward): its output depends on the drafts by its definition, so it is
         # only run, not compared
         ("lenient", "/v1/chat/completions", {"messages": u("lenient please"), "max_tokens": 50, "draft_accept_ratio": 0.5}, False, None),
         ("conv_a1", "/v1/chat/completions", {"messages": u("first on conv"), "max_tokens": 35, "conversation_id": "same-conv"}, False, None),
         ("conv_a2", "/v1/chat/completions", {"messages": u("second on conv"), "max_tokens": 35, "conversation_id": "same-conv"}, True, None)]
    return [(n, p, {**b, "stbl_ids": True} if p == "/v1/chat/completions" else b, s, c) for n, p, b, s, c in R]


def one(port, r):
    name, path, body, stream, close_after = r
    try:
        code, raw = http(port, path, {**body, "stream": stream} if stream else body, close_after)
    except OSError as e:
        return ("oserror", str(e))
    return result(code, raw, stream)


def reference(ckpt, reqs, sgpu, before=None):
    """Each request alone, on a new serve.Engine (one request at a time); a follow-up by conversation id ("<name>+id") after its
    conversation's first request (before[name]) on the same engine: it goes on from the model's own tokens, as it does there."""
    res = {}
    for r in reqs:
        e = ts.make_engine(ckpt, sgpu=sgpu)
        e.fake.leaf_every = 2
        srv = Server(e)
        try:
            if r[0].endswith("+id") and before:
                one(srv.port, before[r[0][:-3]])
            res[r[0]] = one(srv.port, r[:4] + (None,)) if r[4] is None else ("left",)
        finally:
            srv.close()
    return res


def second_wave(first_res, reqs, eng_for_parse):
    """Follow-ups: with the conversation id (resumed: the session, from its slot or host memory) or, for every other
    conversation, without it and the answer changed (resumed at the checkpoint where the history ends). (Not both on one
    conversation: which one finds the session then depends on which comes first, as with one request at a time.)"""
    out = []
    for name, path, body, stream, close_after in reqs:
        if path != "/v1/chat/completions" or name in ("too_long_400", "leaves", "n2_sampled", "tools_required", "conv_a1", "conv_a2",
                                                      "json_schema", "logprobs", "stop", "stop_thinking", "lenient"):
            continue
        r = first_res.get(name)
        if not r or r[0] != "ids" or not r[1] or r[1][0] is None:
            continue
        ans = ts.answer(eng_for_parse, r[1][0])
        base = {k: v for k, v in body.items() if k != "conversation_id"}
        nxt = {"role": "user", "content": "and then?"}
        if len(out) % 2 == 0:
            out.append((name + "+id", path, {**base, "messages": body["messages"] + [ans, nxt], "conversation_id": "c-" + name},
                        stream, None))
        else:
            changed = {**ans, "content": (ans.get("content") or "") + " (edited)"}
            out.append((name + "+ckpt", path, {**base, "messages": body["messages"] + [changed, nxt]}, not stream, None))
    return out


def with_ids(reqs):
    """The first wave with conversation ids for the requests a follow-up resumes by id."""
    return [(n, p, {**b, "conversation_id": "c-" + n} if p == "/v1/chat/completions" and "conversation_id" not in b else b, s, c)
            for n, p, b, s, c in reqs]


LOGS = []


def scenario(ckpt, slots, sgpu, refs=None, patch=None, rows=True):
    """Both waves on a ConcEngine of `slots` slots (rows False: a library without the reads of a member's own columns): (results,
    references, events, logs, engine)."""
    import serve
    reqs = with_ids(requests_set())
    if refs is None:
        refs = {}
    keep_log = serve.log
    logs = []
    serve.log = lambda m: logs.append(m)
    eng = make_conc(ckpt, slots, sgpu, lib=FakeConcLib(ts.Model(), rows=rows))
    eng.fake.leaf_every, eng.fake.step_delay, eng.fake.prefill_delay = 2, 0.004, 0.01
    stack = contextlib.ExitStack()
    if patch:
        patch(stack, eng)
    srv = Server(eng)
    try:
        res = run_reqs(srv.port, reqs, broken=patch)
        key1 = ("first", sgpu)
        if key1 not in refs:
            refs[key1] = reference(ckpt, reqs, sgpu)
        if patch and compare(res, refs[key1]):  # a counter-example already caught: the second wave is not needed
            return res, refs[key1], eng.events, logs, eng
        ref_eng = ts.make_engine(ckpt)
        wave2 = second_wave(refs[key1], reqs, ref_eng)
        res.update(run_reqs(srv.port, wave2))
        key2 = ("second", sgpu)
        if key2 not in refs:
            refs[key2] = reference(ckpt, wave2, sgpu, {r[0]: r for r in reqs})
        ref = {**refs[key1], **refs[key2]}
    finally:
        stack.close()
        srv.close()
        serve.log = keep_log
    return res, ref, eng.events, logs, eng


def run_reqs(port, reqs, broken=None):
    """Each request's result. broken (a counter-example): none is sent after one that is compared has hung, which catches it already."""
    hung = threading.Event()

    def go(r):
        if hung.is_set():
            return ("not sent",)
        res = one(port, r)
        if broken and res == ("http", -1) and r[0] not in UNCOMPARED:
            hung.set()
        return res
    with ThreadPoolExecutor(4) as ex:  # 4 clients at once
        futs = [(r[0], ex.submit(go, r)) for r in reqs]
        out = {}
        for n, f in futs:
            try:
                out[n] = f.result(timeout=TIMEOUT * 3)
            except Exception as e:  # noqa: BLE001
                out[n] = ("timeout", repr(e))
        return out


UNCOMPARED = ("leaves", "lenient")  # the client that leaves; the lenient knob (its output depends on the drafts by definition)


def compare(res, ref):
    bad = [n for n in ref if n not in UNCOMPARED and res.get(n) != ref[n]]
    return bad


RESULTS = {"fail": 0, "uncaught": 0}


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    RESULTS["fail"] += not ok


def caught(name, ok, detail=""):
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}: {detail}", flush=True)
    RESULTS["uncaught"] += not ok


def check_same_as_alone(ckpt, refs):
    for sgpu, rows in ((False, True), (True, True), (True, False), (True, "head_rows")):
        tag = ("gpu_pick" if sgpu else "host_pick") + {True: "", False: "_old_lib", "head_rows": "_head_rows"}[rows]
        res, ref, ev, logs, eng = scenario(ckpt, 3, sgpu, refs, rows=rows)
        bad = compare(res, ref)
        batches = [e for e in ev if e[0] == "batch"]
        chunks = [e for e in ev if e[0] == "prefill" and e[2] == eng.sched.chunk]
        sts = [json.loads(m.split(": ", 1)[1]) for m in logs if ": {" in m and '"conc"' in m]
        queued = sum(1 for s in sts if s["conc"]["queue_s"] > 0.05)
        hows = {}
        for s in sts:
            hows[s.get("how")] = hows.get(s.get("how"), 0) + 1
        left = [s for s in sts if s.get("stopped") == "client left"]
        n_ok = sum(1 for n in ref if n not in UNCOMPARED and res.get(n) == ref[n])
        say(f"conc.{tag}.same_as_alone", not bad, f"{n_ok} of {len(ref) - len(UNCOMPARED)} requests equal to alone; differ: {bad[:6]}")
        say(f"conc.{tag}.lenient_ran", res.get("lenient", ("",))[0] == "ids", f"the lenient request: {str(res.get('lenient'))[:60]}")
        if bad:
            for n in bad[:3]:
                print(f"   {n}: got {str(res.get(n))[:160]} | alone {str(ref.get(n))[:160]}")
        say(f"conc.{tag}.batched", len(batches) >= (3 if not sgpu else 1) and max(len(b[1]) for b in batches) >= 2 if batches else False,
            f"{len(batches)} batched rounds (sizes {sorted(set(len(b[1]) for b in batches))}), {sum(1 for e in ev if e[0] == 'single')} single")
        say(f"conc.{tag}.prefill_chunked", len(chunks) >= 1, f"{len(chunks)} prefill chunks of {eng.sched.chunk} tokens while others decoded")
        say(f"conc.{tag}.queued", queued >= 1, f"{queued} requests waited for a slot (3 slots, 4 clients)")
        # (a follow-up without its id finds the checkpoint unless its conversation's own follow-up holds that session meanwhile)
        say(f"conc.{tag}.paths", hows.get("resumed", 0) >= 3 and hows.get("resumed at checkpoint", 0) >= 1,
            f"turns by how: {hows}")
        say(f"conc.{tag}.left_alone", res.get("leaves") == ("left",) and len(left) == 1 and len(left[0].get("ids", [])) < 400
            if left else False, f"the client that left: {len(left)} turn stopped 'client left'")
        say(f"conc.{tag}.too_long_400", res.get("too_long_400") == ("http", 400), str(res.get("too_long_400")))
        say(f"conc.{tag}.idle_after", eng.active == 0 and not eng.queue and eng.sched.round is None and not eng.sched.jobs,
            f"running {eng.active}, waiting {len(eng.queue)}")
        reads = eng.fake.conc_reads
        if sgpu:
            gpu_rounds = sum(s.get("sample_gpu", {}).get("rounds", 0) for s in sts)
            say(f"conc.{tag}.gpu_used", gpu_rounds > 0 and (reads["sample_gpu"] > 0) == (rows is True),
                f"{gpu_rounds} rounds picked on the (stand-in) GPU, {reads['sample_gpu']} of them reading a member's own columns of a batched forward"
                + ("" if rows is True else " (no member reads of a batched forward: GPU-picking rounds single)"))
        else:
            say(f"conc.{tag}.light_batched", reads["top1"] > 0 and reads["logit_at"] > 0,
                f"the lenient request's reads of its own columns of a batched forward: top1 {reads['top1']}, logit_at {reads['logit_at']}")


MUTANTS = {}


def mutant(name, sgpu=False):
    def reg(f):
        MUTANTS[name] = (f, sgpu)
        return f
    return reg


def setattr_ctx(stack, obj, name, val):
    old = obj.__dict__.get(name, None) if isinstance(obj, type) else getattr(obj, name)
    setattr(obj, name, val)
    stack.callback(lambda: setattr(obj, name, old) if old is not None else delattr(obj, name))


@mutant("session_state_mixed: jobs run on whatever slot is bound (no bind)")
def m_nobind(stack, eng):
    setattr_ctx(stack, eng.sched, "bind", lambda job: None)


@mutant("one slot for two requests: a slot is claimed whoever holds it")
def m_claim(stack, eng):
    def claim(lane, sess):
        k = min(range(eng.nslots), key=lambda j: eng.slot_used[j])
        eng.slot_claim[k], lane.slot = lane, k
        return k
    setattr_ctx(stack, eng, "claim", claim)


@mutant("sampling counter of another request: stbl_pos answered on the bound slot")
def m_pos(stack, eng):
    real = eng.sched.bind
    setattr_ctx(stack, eng.sched, "bind", lambda job: None if job.name == "stbl_pos" else real(job))


@mutant("sampler shared: the first request's sampler (seed) for the others")
def m_sampler(stack, eng):
    real, cache = eng.sampler_of, []

    def shared(req, choice=0):
        s = real(req, choice)
        if s is not None and not cache:
            cache.append(s)
        return cache[0] if s is not None else None
    setattr_ctx(stack, eng, "sampler_of", shared)


@mutant("GPU picks in batched rounds read the forward's first rows (stbl_sample_gpu, not the member's own columns)", sgpu=True)
def m_gpu_batch(stack, eng):
    # every request batchable, the reads after the forward not mapped to the member's columns
    base_turn = type(eng).__mro__[1].turn

    def turn(sess, ids, cap, emit=None, fed_before=0, ckpt_at=0, ch=None, alive=None, stopper=None, budget=None, marks=(), stream=False):
        eng.lane().batchable = eng.lazy
        return base_turn(eng, sess, ids, cap, emit, fed_before, ckpt_at, ch, alive, stopper, budget, marks, stream)
    setattr_ctx(stack, eng, "turn", turn)
    setattr_ctx(stack, eng.sched, "rows", {})


@mutant("a member reads another member's columns (the batch's first slot)", sgpu=True)
def m_rows_slot(stack, eng):
    s = eng.sched
    real = dict(s.rows)

    def wrap(f):
        return lambda c, seq, *a: f(c, s.round.lanes[0].slot if s.round and s.round.lanes else seq, *a)
    setattr_ctx(stack, s, "rows", {k: wrap(f) for k, f in real.items()})


@mutant("a member's rollback before every member has read the forward", sgpu=True)
def m_rollback_early(stack, eng):
    def ready(rd, mine, want):
        return next((j for j in mine if j.name == "stbl_rollback_path"), None)
    setattr_ctx(stack, eng.sched, "rollback_ready", ready)


@mutant("state saved onto another session: a slot's session leaves it, its state kept by the one coming in")
def m_tohost(stack, eng):
    def to_host(live, k):
        sess = eng.slot_sess[k]
        st = eng.save_state()
        for s in list(eng.sessions.values()):
            if s is not live and getattr(s, "lane", None) is eng.lane():
                s.state = st
                break
        live.slot = None
    setattr_ctx(stack, eng, "to_host", to_host)


@mutant("chunked prefill gives the logits to the first chunk, not the last")
def m_chunk_logits(stack, eng):
    s = eng.sched

    def run_prefill(job):
        m, arr, n, logits = job.args
        with s.cv:
            queued = job in s.jobs
            left = n - job.off
            c = min(s.chunk, left) if queued and s.others_running(job.lane) else left
        part = (ctypes.c_int * c).from_address(ctypes.addressof(arr) + 4 * job.off)
        last = job.off + c == n
        s.events.append(("prefill", job.lane.slot if job.lane else None, c))
        r = s.call_raw(job, args=(m, part, c, logits if job.off == 0 else None))
        job.off += c
        if r < 0 or last:
            with s.cv:
                if queued:
                    s.jobs.remove(job)
            s.finish(job, r)
    setattr_ctx(stack, s, "run_prefill", run_prefill)


@mutant("single rounds not atomic: another request's calls between a draft and its rollback")
def m_atomic(stack, eng):
    s = eng.sched
    real = s.run_single

    def run_single(job):
        real(job)
        with s.cv:
            s.round = None
    setattr_ctx(stack, s, "run_single", run_single)


def hold_reads(stack, eng):
    """What a request reads after its forward (its picks) held until another request's forward has run, or 20 ms: a round that is not
    atomic is broken into every time, one that is waits the 20 ms."""
    s, real, cv = eng.sched, eng.sched.call, threading.Condition()
    done, mine = [None], {}  # the lanes of the forwards so far; a lane -> their number at its own last one

    def call(lane, name, fn, args):
        if name in ("stbl_sample_gpu", "stbl_top1", "stbl_logit_at") and lane in mine:
            with cv:
                n = mine.pop(lane)
                cv.wait_for(lambda: any(x is not lane for x in done[n:]), 0.02)
        r = real(lane, name, fn, args)
        if name == "stbl_step_n":
            with cv:
                done.append(lane)
                mine[lane] = len(done)
                cv.notify_all()
        return r
    setattr_ctx(stack, s, "call", call)


def nodraft(ckpt, patch=None):
    """The first wave (GPU picks on) on 3 slots of a library opened without the draft head (STBL_DSPARK=0; its draft calls
    refused): (requests that differ from alone, the scheduler's events)."""
    reqs = with_ids(requests_set())
    lib = FakeConcLib(ts.Model())
    no = lambda *x: lib._fail("no draft head loaded (STBL_DSPARK)")  # noqa: E731
    lib.stbl_draft_lazy, lib.stbl_draft_auto, lib.stbl_draft, lib.stbl_conc_draft = (lambda m: 0), no, no, no
    dsp = os.environ.get("STBL_DSPARK")
    os.environ["STBL_DSPARK"] = "0"
    try:
        eng = make_conc(ckpt, 3, True, lib=lib)
    finally:
        os.environ.pop("STBL_DSPARK")
        if dsp is not None:
            os.environ["STBL_DSPARK"] = dsp
    eng.fake.step_delay, eng.fake.prefill_delay = 0.004, 0.01
    stack = contextlib.ExitStack()
    if patch:
        patch(stack, eng)
    srv = Server(eng)
    try:
        res = run_reqs(srv.port, reqs)
    finally:
        stack.close()
        srv.close()
    return compare(res, reference(ckpt, reqs, True)), eng.events


def m_no_round(stack, eng):
    """A round without a draft head that opens no round (another request's forward between its step and its reads)."""
    hold_reads(stack, eng)
    setattr_ctx(stack, eng, "round_start", lambda: 0)


def check_nodraft(ckpt):
    bad, ev = nodraft(ckpt)
    singles, batches = sum(1 for e in ev if e[0] == "single"), sum(1 for e in ev if e[0] == "batch")
    say("conc.nodraft.same_as_alone", not bad and singles > 0 and not batches,
        f"no draft head: requests that differ from alone {bad[:6]}; single rounds {singles}, batched {batches}")
    bad, _ = nodraft(ckpt, hold_reads)
    say("conc.nodraft.reads_held", not bad, f"each request's reads held after its forward: requests that differ from alone {bad[:6]}")
    bad, _ = nodraft(ckpt, m_no_round)
    caught("conc.nodraft.no_round", bool(bad), f"{len(bad)} requests differ from alone, e.g. {bad[:4]}")


def part(items, k, n):
    """The k-th (from 1) of n stretches of items, which are all of them in their order."""
    items = list(items)
    return items[(k - 1) * len(items) // n:k * len(items) // n]


def check_mutants(ckpt, refs, mutants):
    global TIMEOUT
    TIMEOUT = 20.0  # a broken variant may hang a request: it counts as failed after this long
    for name, (patch, sgpu) in mutants:
        try:
            if name in PAIR_MUTANTS:  # its own scenario (the scenario of both waves may or may not run into it)
                same, seen, detail = PAIR_MUTANTS[name](ckpt, patch)
                caught(f"conc.mutant: {name}", not (same and seen), detail)
                continue
            res, ref, ev, logs, eng = scenario(ckpt, 3, sgpu, refs, patch)
            bad = compare(res, ref)
            ok = bool(bad)
            detail = f"{len(bad)} requests differ from alone or failed, e.g. {bad[:4]}"
        except Exception as e:  # noqa: BLE001
            ok, detail = True, f"raised {e!r}"[:200]
        caught(f"conc.mutant: {name}", ok, detail)


def disconnect(ckpt, patch=None):
    """Two long requests decode; a third (a stream) starts after them and its client leaves: (the two outputs equal to alone,
    the third stopped early, detail)."""
    import serve
    keep_log, logs = serve.log, []
    serve.log = lambda m: logs.append(m)
    model = ts.Model()
    model.bias[0] = -50.0  # no end token: the two run their 300 tokens
    u = lambda t: [{"role": "user", "content": t}]  # noqa: E731
    reqs = [(f"long{i}", "/v1/chat/completions", {"messages": u(f"long answer {i}"), "max_tokens": 300, "stbl_ids": True}, i == 1, None)
            for i in range(2)]
    try:
        ref = {}
        for r in reqs:
            e = ts.make_engine(ckpt, model=model)
            srv = Server(e)
            try:
                ref[r[0]] = one(srv.port, r)
            finally:
                srv.close()
        eng = make_conc(ckpt, 3, model=model)
        eng.fake.step_delay = 0.01
        stack = contextlib.ExitStack()
        if patch:
            patch(stack, eng)
        srv = Server(eng)
        try:
            with ThreadPoolExecutor(3) as ex:
                fs = [ex.submit(one, srv.port, r) for r in reqs]
                time.sleep(0.3)
                left = ex.submit(one, srv.port, ("leaves", "/v1/chat/completions", {"messages": u("leave"), "max_tokens": 300}, True, 0.2))
                got = {r[0]: f.result(timeout=TIMEOUT * 2) for r, f in zip(reqs, fs)}
                left.result(timeout=TIMEOUT)
        finally:
            stack.close()
            srv.close()
    finally:
        serve.log = keep_log
    sts = [json.loads(m.split(": ", 1)[1]) for m in logs if ": {" in m]
    stopped = [s.get("stopped") for s in sts]
    same = all(got[n] == ref[n] for n in ref)
    return same, stopped.count("client left") == 1, f"two long outputs equal to alone {same}; turns stopped {stopped}"


@mutant("a client that leaves stops the others: one alive check kept for all requests")
def m_alive(stack, eng):
    base_turn = type(eng).turn

    def turn(sess, ids, cap, emit=None, fed_before=0, ckpt_at=0, ch=None, alive=None, stopper=None, budget=None, marks=(), stream=False):
        eng.alive_cb = alive
        return base_turn(eng, sess, ids, cap, emit, fed_before, ckpt_at, ch, lambda: eng.alive_cb() if eng.alive_cb else True, stopper,
                         budget, marks, stream)
    setattr_ctx(stack, eng, "turn", turn)


def chunked_sampled(ckpt, patch=None):
    """A sampled request with a long prompt arrives while another decodes: its prompt is prefilled in chunks between the other's
    rounds; its first token is picked from the last chunk's logits. (both outputs equal to alone, chunks seen, detail)."""
    import serve
    keep_log = serve.log
    serve.log = lambda m: None
    model = ts.Model()
    model.bias[0] = -50.0
    u = lambda t: [{"role": "user", "content": t}]  # noqa: E731
    reqs = [("long", "/v1/chat/completions", {"messages": u("a long answer"), "max_tokens": 250, "stbl_ids": True}, False, None),
            # /v1/completions: the whole prompt in the call that gives the first token (a chat turn prefills its history
            # first, to its checkpoint, and then only the short generation prompt with the logits); logprobs: every token's
            # value from its row, so a row from the wrong position shows even when it picks the same token
            ("sampled_long_prompt", "/v1/completions", {"prompt": LONG, "max_tokens": 20, "temperature": 0.9, "top_p": 0.8, "seed": 9,
                                                        "logprobs": 2}, False, None)]
    try:
        ref = {}
        for r in reqs:
            e = ts.make_engine(ckpt, model=model)
            srv = Server(e)
            try:
                ref[r[0]] = one(srv.port, r)
            finally:
                srv.close()
        eng = make_conc(ckpt, 2, model=model)
        eng.fake.step_delay = 0.01
        stack = contextlib.ExitStack()
        if patch:
            patch(stack, eng)
        srv = Server(eng)
        try:
            with ThreadPoolExecutor(2) as ex:
                f0 = ex.submit(one, srv.port, reqs[0])
                time.sleep(0.3)
                f1 = ex.submit(one, srv.port, reqs[1])
                got = {reqs[0][0]: f0.result(timeout=TIMEOUT * 2), reqs[1][0]: f1.result(timeout=TIMEOUT * 2)}
        finally:
            stack.close()
            srv.close()
    finally:
        serve.log = keep_log
    chunks = [e for e in eng.events if e[0] == "prefill" and e[2] == eng.sched.chunk]
    same = all(got[n] == ref[n] for n in ref)
    return same, len(chunks) >= 2, f"outputs equal to alone {same} ({[n for n in ref if got[n] != ref[n]]}); {len(chunks)} chunks of {eng.sched.chunk}"


PAIR_MUTANTS = {"chunked prefill gives the logits to the first chunk, not the last": chunked_sampled,
                "a client that leaves stops the others: one alive check kept for all requests": disconnect}


def race(ckpt, unclaim=False):
    """A request without a conversation id finds a session by its tokens (U) while a request on that session's id (V) comes:
    U stops right after the lookup until V has had 2 s. U's and V's outputs against each alone after the same first turn.
    unclaim (counter-example): the session U found is let go again at once, as before the lookup took it (V moves it on meanwhile,
    and U then feeds what its prompt adds to V's tokens)."""
    u = lambda t: {"role": "user", "content": t}  # noqa: E731
    first = {"messages": [u("first turn")], "max_tokens": 12, "stbl_ids": True, "conversation_id": "r1"}

    def first_turn(port):
        code, raw = http(port, "/v1/chat/completions", first)
        a1 = json.loads(raw.decode())["choices"][0]["message"]["content"]
        hist = [u("first turn"), {"role": "assistant", "content": a1}]
        return ({"messages": hist + [u("U goes on")], "max_tokens": 12, "stbl_ids": True},
                {"messages": hist + [u("V goes on")], "max_tokens": 12, "stbl_ids": True, "conversation_id": "r1"})
    ref = {}
    for k in ("U", "V"):  # each alone on a --parallel engine of its own, after the same first turn
        e = make_conc(ckpt, 2)
        s = Server(e)
        try:
            U, V = first_turn(s.port)
            ref[k] = result(*http(s.port, "/v1/chat/completions", U if k == "U" else V), False)
        finally:
            s.close()
    eng = make_conc(ckpt, 2)
    srv = Server(eng)
    out, hit, go = {}, threading.Event(), threading.Event()
    try:
        U, V = first_turn(srv.port)
        real = eng.store.by_tokens

        def by_tokens(ids, among=None):
            r = real(ids, among)
            if among is None and r[0] is not None and r[0].sid == "r1" and not hit.is_set():
                if unclaim:
                    with eng.slk:
                        r[0].lane = None
                        eng.lane().sessions.discard(r[0])
                hit.set()
                go.wait(3.0)
            return r
        eng.store.by_tokens = by_tokens
        tu = threading.Thread(target=lambda: out.__setitem__("U", result(*http(srv.port, "/v1/chat/completions", U), False)))
        tu.start()
        hit.wait(TIMEOUT)
        tv = threading.Thread(target=lambda: out.__setitem__("V", result(*http(srv.port, "/v1/chat/completions", V), False)))
        tv.start()
        tv.join(2.0)
        v_waited = tv.is_alive()  # V waits for U while U holds the session
        go.set()
        tu.join(TIMEOUT)
        tv.join(TIMEOUT)
    finally:
        srv.close()
    return out.get("U") == ref["U"] and out.get("V") == ref["V"], v_waited, f"U {out.get('U') == ref['U']}, V {out.get('V') == ref['V']}, V waited {v_waited}"


def check_race(ckpt):
    same, waited, detail = race(ckpt)
    say("conc.found_session_taken", same and waited, detail)
    same, waited, detail = race(ckpt, unclaim=True)
    caught("conc.found_session_taken_unclaimed", not same, detail)


def hangup(ckpt):
    """A request that is not streamed, its client gone before the reply, then the same one again: (how it starts, tokens prefilled)."""
    model = ts.Model()
    model.bias[0] = -50.0
    eng = make_conc(ckpt, 2, model=model)
    srv = Server(eng)
    body = {"messages": [{"role": "user", "content": "a long question " * 20}], "max_tokens": 40, "conversation_id": "c"}
    try:
        eng.fake.step_delay = 0.02
        ts.leave_reset(f"http://127.0.0.1:{srv.port}", "/v1/chat/completions", body, 0.15)
        with eng.exclusive(request=False):  # it has ended
            eng.fake.step_delay = 0.0
        st = json.loads(http(srv.port, "/v1/chat/completions", body)[1])["stbl"]
        return st["how"], st["prefill_tokens"]
    finally:
        srv.close()


def check_disconnect(ckpt):
    import serve
    same, one_left, detail = disconnect(ckpt)
    say("conc.disconnect_one", same and one_left, detail)
    how, n = hangup(ckpt)
    say("conc.hangup_kept", how == "resumed at checkpoint" and n < 30, f"{how!r}, {n} tokens prefilled")

    def raising(self, code, obj, ctype="application/json"):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    keep, serve.Handler.reply = serve.Handler.reply, raising
    try:
        how, n = hangup(ckpt)
    finally:
        serve.Handler.reply = keep
    caught("conc.hangup_dropped", how == "fresh" and n > 300, f"{how!r}, {n} tokens prefilled")
    same, chunked, detail = chunked_sampled(ckpt)
    say("conc.chunked_prefill_sampled", same and chunked, detail)


def check_queue_and_errors(ckpt):
    import serve
    keep_log = serve.log
    serve.log = lambda m: None
    try:
        queue_and_errors(ckpt)
        eng = make_conc(ckpt, 2)
        srv = Server(eng)

        def post(b):
            c, raw = http(srv.port, "/v1/chat/completions", b)
            return c, json.loads(raw)
        try:
            got, how = ts.bad_requests(eng, post)
            late = ts.late_requests(eng, post)
        finally:
            srv.close()
        say("conc.bad_request_kept", all(g == (400, True) for g in got.values()) and how.startswith("resumed"), f"(code, kept) {got}, then {how!r}")
        say("conc.bad_request_later_dropped", set(late.values()) == {(400, False)}, f"(code, kept) {late}")
    finally:
        serve.log = keep_log


def queue_and_errors(ckpt):
    import serve
    # --max-queue: a request that finds that many waiting gets a 503; a queued stream gets the heartbeat
    eng = make_conc(ckpt, 2, max_queue=1)
    eng.fake.step_delay = 0.02
    keep = serve.Handler.heartbeat_s
    serve.Handler.heartbeat_s = 0.2
    srv = Server(eng)
    try:
        u = lambda t: [{"role": "user", "content": t}]  # noqa: E731
        # each answer runs its 120 tokens (min_tokens: no early end token), and the fourth is sent once two run and one waits
        # (the engine's own counts, not the clock: a short answer could end before it arrives on a fast machine)
        reqs = [(f"q{i}", "/v1/chat/completions", {"messages": u(f"q{i}"), "max_tokens": 120, "min_tokens": 120, "stbl_ids": True}, i == 3, None)
                for i in range(4)]
        raws = {}

        def go(r):
            c, b = http(srv.port, r[1], {**r[2], "stream": r[3]})
            raws[r[0]] = (c, b)
            return c
        with ThreadPoolExecutor(4) as ex:
            fs = []
            for r in reqs:
                if r[0] == "q3":
                    t_end = time.monotonic() + 30
                    while not (eng.active == 2 and len(eng.queue) == 1) and time.monotonic() < t_end:
                        time.sleep(0.01)
                fs.append(ex.submit(go, r))
                time.sleep(0.05)
            codes = [f.result(timeout=TIMEOUT) for f in fs]
        n503 = codes.count(503)
        say("conc.max_queue_503", n503 >= 1 and codes.count(200) >= 2, f"codes {codes} (2 slots, --max-queue 1, 4 at once)")
        busy = [json.loads(b) for c, b in raws.values() if c == 503]
        say("conc.503_body", busy and "busy" in busy[0]["error"]["message"], str(busy[0] if busy else None)[:120])
    finally:
        serve.Handler.heartbeat_s = keep
        srv.close()
    model = ts.Model()
    model.bias[0] = -50.0  # no end token: the two requests ahead take their 200 tokens (the heartbeat thread looks once a second)
    eng = make_conc(ckpt, 2, model=model)
    eng.fake.step_delay = 0.05
    serve.Handler.heartbeat_s = 0.2
    srv = Server(eng)
    try:
        u = lambda t: [{"role": "user", "content": t}]  # noqa: E731
        with ThreadPoolExecutor(3) as ex:
            a = [ex.submit(http, srv.port, "/v1/chat/completions", {"messages": u(f"busy {i}"), "max_tokens": 200}) for i in range(2)]
            time.sleep(0.15)
            b = ex.submit(http, srv.port, "/v1/chat/completions", {"messages": u("queued stream"), "max_tokens": 3, "stream": True})
            c, body = b.result(timeout=TIMEOUT)
            [f.result(timeout=TIMEOUT) for f in a]
        t = body.decode(errors="replace")
        say("conc.queued_heartbeat", c == 200 and t.count(": keep-alive") >= 2 and t.find(": keep-alive") < t.find("data: "),
            f"{t.count(': keep-alive')} comment lines while waiting for a slot")
        code, m = http(srv.port, "/v1/stbl/stats", {})
    finally:
        serve.Handler.heartbeat_s = keep
        srv.close()
    # a model without slots: the engine's reason, as it says it
    def exit_of(lib):
        try:
            make_conc(ckpt, 2, lib=lib)
        except SystemExit as e:
            return str(e)
        return "no exit"
    lib = FakeConcLib(ts.Model())
    lib.conc_ok, lib.conc_err = False, b"qwen4_exp: batched forwards do not go with the look-ahead lens (STBL_LENS)"
    r = exit_of(lib)
    say("conc.refused_model", "unset STBL_LENS" in r and "--parallel 2" in r, r[:160])
    r = exit_of(ts.FakeLib(ts.Model()))  # a library before sequence slots
    say("conc.old_library", "no stbl_conc_open" in r and "build the engine again" in r, r[:160])
    lib = FakeConcLib(ts.Model())  # each refusal of the engine with its way out
    lib.conc_ok, lib.conc_err = False, b"stbl_conc: 1 slots of 4096 positions need 9000 MiB and 1 GiB to spare; MemAvailable is 100 MiB"
    r = exit_of(lib)
    say("conc.refused_memory_next_step", "lower N, or --ctx" in r and "--parallel 1 serves" in r, r[:200])
    lib = FakeConcLib(ts.Model())
    lib.conc_ok, lib.conc_err = False, b"stbl_conc: not with STBL_TIMING, the dumps, STBL_HEAD_DUMP, STBL_COSTLOG, STBL_SPEC_LOG / _CHECK or STBL_TRACE"
    r = exit_of(lib)
    say("conc.refused_debug_next_step", "unset those variables" in r, r[:200])
    other = tempfile.mkdtemp(prefix="stbl-test-conc-ds-")  # another model type: refused before the load (the library never opened)
    json.dump({"model_type": "deepseek_v41"}, open(os.path.join(other, "config.json"), "w"))
    lib = FakeConcLib(ts.Model())
    opened = []
    lib.stbl_open = lambda *x: opened.append(1)
    try:
        make_conc(other, 2, lib=lib)
        r = "no exit"
    except SystemExit as e:
        r = str(e)
    say("conc.refused_model_before_load", "deepseek_v41 has no sequence slots" in r and "--parallel 1 serves" in r and not opened, r[:200])
    q35 = tempfile.mkdtemp(prefix="stbl-test-conc-q35-")  # Qwen4-35B-A3B's type: past the check, to the load (the engine decides there)
    json.dump({"model_type": "qwen4_moe"}, open(os.path.join(q35, "config.json"), "w"))
    lib = FakeConcLib(ts.Model())
    opened, real_open = [], lib.stbl_open
    lib.stbl_open = lambda *x: (opened.append(1), real_open(*x))[1]
    try:
        make_conc(q35, 2, lib=lib)
        r = "opened"
    except (SystemExit, Exception) as e:  # noqa: BLE001  (past the check, anything the load itself says is not this test's)
        r = f"{type(e).__name__}: {e}"
    say("conc.qwen4_moe_to_the_load", "has no sequence slots" not in r and bool(opened), r[:200])
    glm = tempfile.mkdtemp(prefix="stbl-test-conc-glm-")  # GLM-5.3-Flash's type: past the check, to the load
    json.dump({"model_type": "glm5_next"}, open(os.path.join(glm, "config.json"), "w"))
    lib = FakeConcLib(ts.Model())
    opened, real_open = [], lib.stbl_open
    lib.stbl_open = lambda *x: (opened.append(1), real_open(*x))[1]
    try:
        make_conc(glm, 2, lib=lib)
        r = "opened"
    except (SystemExit, Exception) as e:  # noqa: BLE001  (past the check, anything the load itself says is not this test's)
        r = f"{type(e).__name__}: {e}"
    say("conc.glm5_next_to_the_load", "has no sequence slots" not in r and bool(opened), r[:200])
    hy4 = tempfile.mkdtemp(prefix="stbl-test-conc-hy4-")  # Hy4-flash's type: past the check, to the load
    json.dump({"model_type": "hy_v4_flash"}, open(os.path.join(hy4, "config.json"), "w"))
    lib = FakeConcLib(ts.Model())
    opened, real_open = [], lib.stbl_open
    lib.stbl_open = lambda *x: (opened.append(1), real_open(*x))[1]
    try:
        make_conc(hy4, 2, lib=lib)
        r = "opened"
    except (SystemExit, Exception) as e:  # noqa: BLE001  (past the check, anything the load itself says is not this test's)
        r = f"{type(e).__name__}: {e}"
    say("conc.hy_v4_flash_to_the_load", "has no sequence slots" not in r and bool(opened), r[:200])


# ---- the server's other endpoints and options with --parallel: each request equal to alone, and the paths they take
def outcome(path, code, body, stream):
    """What a reply of any endpoint says of the request's output (the ids, the text; Anthropic's prompt tokens: input_tokens +
    cache_read_input_tokens, which does not depend on what another request left cached)."""
    if code is None or code != 200 or path in ("/v1/chat/completions", "/v1/completions"):
        return result(code, body, stream)
    text = body.decode(errors="replace")
    if path == "/v1/messages" and stream:
        ev = [json.loads(x[6:]) for x in text.split("\n") if x.startswith("data: ")]
        u = next((e["message"]["usage"] for e in ev if e.get("type") == "message_start"), {})
        return ("text", "".join(e["delta"].get("text", "") for e in ev if e.get("type") == "content_block_delta"),
                (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0))
    if stream:  # /v1/responses
        ev = [json.loads(x[6:]) for x in text.split("\n") if x.startswith("data: ")]
        return ("text", "".join(e.get("delta", "") for e in ev if e.get("type") == "response.output_text.delta"))
    r = json.loads(text)
    if path == "/v1/stbl/turn":
        return ("ids", r["ids"])
    if path == "/v1/messages":  # text and thinking blocks, tool calls (their ids aside)
        return ("text", "".join(c.get("text", "") + c.get("thinking", "") for c in r["content"]),
                r["usage"]["input_tokens"] + (r["usage"].get("cache_read_input_tokens") or 0),
                [(c["name"], c["input"]) for c in r["content"] if c.get("type") == "tool_use"])
    return ("text", "".join(c.get("text", "") for o in r["output"] if o.get("type") == "message" for c in o["content"]))  # /v1/responses


def one_any(port, r):
    name, path, body, stream, close_after = r
    try:
        code, raw = http(port, path, {**body, "stream": stream} if stream else body, close_after)
    except OSError as e:
        return ("oserror", str(e))
    return outcome(path, code, raw, stream)


SHIFT_CONV = [SYS] + [m for i in range(24) for m in ({"role": "user", "content": f"question {i} " + "w" * 120},
                                                     {"role": "assistant", "content": f"answer {i} " + "v" * 120})] + \
    [{"role": "user", "content": "the last question"}]  # longer than the 4,096 positions: the earliest turns are dropped


def feature_requests():
    u = lambda t: [{"role": "user", "content": t}]  # noqa: E731
    R = [("responses", "/v1/responses", {"input": "a short answer", "max_output_tokens": 40, "temperature": 0.8, "seed": 4, "store": False}, False),
         ("responses_stream", "/v1/responses", {"input": LONG[:700], "max_output_tokens": 30, "store": False}, True),
         ("anthropic", "/v1/messages", {"messages": u("hi anthropic"), "max_tokens": 40, "stop_sequences": ["zq"]}, False),
         ("anthropic_stream", "/v1/messages", {"messages": u(LONG[:1200]), "max_tokens": 40}, True),
         ("xtc", "/v1/chat/completions", {"messages": u("xtc please"), "max_tokens": 40, "temperature": 0.9, "seed": 5,
                                          "xtc_probability": 0.5, "xtc_threshold": 0.05}, False),
         ("mirostat2", "/v1/chat/completions", {"messages": u("mirostat please"), "max_tokens": 40, "temperature": 1.0, "seed": 6,
                                                "mirostat": 2, "mirostat_tau": 2.0, "mirostat_eta": 1.0}, True),
         ("dry", "/v1/chat/completions", {"messages": u("dry please"), "max_tokens": 40, "temperature": 0.8, "seed": 8, "dry_multiplier": 0.8}, False),
         ("regex", "/v1/chat/completions", {"messages": u("letters"), "max_tokens": 30, "structured_outputs": {"regex": "[a-c]{2,12}"}}, False),
         ("choice", "/v1/chat/completions", {"messages": u("pick one"), "max_tokens": 30, "structured_outputs": {"choice": ["alpha", "beta", "gamma"]}}, True),
         ("long_stream", "/v1/chat/completions", {"messages": u(LONG), "max_tokens": 30, "temperature": 0.6, "seed": 2}, True),
         ("grammar", "/v1/chat/completions", {"messages": u("yes or no"), "max_tokens": 20,
                                              "structured_outputs": {"grammar": 'root ::= "yes" | "no" | "maybe"'}}, False),
         ("think_budget", "/v1/chat/completions", {"messages": u("think it over"), "max_tokens": 60, "thinking_mode": "thinking",
                                                   "thinking_budget": 8}, True),
         ("anthropic_tools", "/v1/messages", {"messages": u("weather in Irvine?"), "max_tokens": 60, "tools": ts.ATOOLS,
                                              "tool_choice": {"type": "any"}}, False),
         ("anthropic_thinking", "/v1/messages", {"messages": u("think, then answer"), "max_tokens": 80,
                                                 "thinking": {"type": "enabled", "budget_tokens": 12}}, False),
         ("context_shift", "/v1/chat/completions", {"messages": SHIFT_CONV, "max_tokens": 30, "context_shift": True}, False),
         ("stbl_turn", "/v1/stbl/turn", {"ids": list(range(1000, 1040)), "max_tokens": 20, "new": True}, False)]
    return [(n, p, {**b, "stbl_ids": True} if p == "/v1/chat/completions" else b, s, None) for n, p, b, s in R]


def metric(text, name):
    """The value of metric `name` (its first sample line) in a /metrics page."""
    return next((float(x.rsplit(" ", 1)[1]) for x in text.splitlines() if x.startswith(name + "{") or x.startswith(name + " ")), None)


def get(port, path):
    s = socket.create_connection(("127.0.0.1", port), timeout=TIMEOUT)
    try:
        s.sendall(f"GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".encode())
        raw = b""
        while True:
            b = s.recv(65536)
            if not b:
                break
            raw += b
    finally:
        s.close()
    return raw.partition(b"\r\n\r\n")[2].decode()


def mark_conc(ckpt, slots, model=None):
    """A ConcEngine with --message-checkpoints (as the load sets them: the engine empty)."""
    eng = make_conc(ckpt, slots, model=model)
    eng.fake.leaf_every, eng.fake.step_delay, eng.fake.prefill_delay = 2, 0.004, 0.01
    eng.mark_on, eng.mark_s = True, [float(eng.fake.stbl_state_size(eng.m)), None]
    return eng


def features(ckpt, patch=None):
    """The endpoints and samplers (feature_requests) from 4 clients at once on 3 slots with --message-checkpoints and a slot save
    path, then /metrics and /v1/stbl/stats; two conversations at once that change a middle message (message checkpoints); a
    conversation saved, erased and restored (/slots) while another request decodes, and a save that waits for the turn on its
    conversation. (dict of checks: (ok, detail))."""
    import serve
    out, keep_log, logs, keep_rss = {}, serve.log, [], serve.rss
    serve.log = lambda m: logs.append(m)
    serve.rss = lambda: 0  # /proc/self/status: Linux only
    eng = mark_conc(ckpt, 3)
    stack = contextlib.ExitStack()
    if patch:
        patch(stack, eng)
    srv = Server(eng, dev=True)
    H = srv.httpd.RequestHandlerClass
    H.slot_dir = tempfile.mkdtemp(prefix="stbl-test-conc-slots-")
    H.resp_store = serve.responses_api.Store(16)
    try:
        reqs = feature_requests()
        with ThreadPoolExecutor(4) as ex:
            futs = [(r[0], ex.submit(one_any, srv.port, r)) for r in reqs]
            res = {n: f.result(timeout=TIMEOUT * 3) for n, f in futs}
        ref = {}
        for r in reqs:
            e = ts.make_engine(ckpt)
            e.fake.leaf_every = 2
            s1 = Server(e, dev=True)
            try:
                ref[r[0]] = one_any(s1.port, r)
            finally:
                s1.close()
        bad = [n for n in ref if res.get(n) != ref[n]]
        ok200 = [n for n in ref if ref[n][0] in ("ids", "text")]
        nb = sum(1 for e in eng.events if e[0] == "batch")
        out["features.same_as_alone"] = (not bad and len(ok200) == len(ref) and nb > 0,
                                         f"{len(ref) - len(bad)} of {len(ref)} equal to alone ({', '.join(r[0] for r in reqs)}); differ: {bad}; "
                                         f"{nb} batched rounds"
                                         + "".join(f"\n   {n}: got {str(res.get(n))[:140]} | alone {str(ref[n])[:140]}" for n in bad[:3]))
        m = get(srv.port, "/metrics")
        n_req = eng.counters["requests"]
        e2e, qt, ttft = (metric(m, f"stblarge:{k}_count") for k in ("e2e_request_latency_seconds", "request_queue_time_seconds",
                                                                         "time_to_first_token_seconds"))
        running = metric(m, "stblarge_requests_running")
        out["features.metrics"] = (e2e == n_req == len(reqs) and qt == n_req and ttft == len(reqs) and running == 0
                                   and (metric(m, "stblarge:spec_decode_num_drafts_total") or 0) > 0,
                                   f"requests {n_req}; e2e count {e2e}, queue time count {qt}, first token count {ttft}; running {running}")
        st = json.loads(get(srv.port, "/v1/stbl/stats"))
        out["features.stats"] = (st.get("parallel") == 3 and len(st.get("slots", [])) == 3 and "pos" not in st and "message_checkpoints" in st
                                 and "rss_gib" in st, f"parallel {st.get('parallel')}, slots {len(st.get('slots', []))}, "
                                 f"message checkpoints {st.get('message_checkpoints')}, saved {st.get('message_checkpoints_saved')}")
        ids, held = [s.sid for s in eng.slot_sess if s], [x["session"] for x in st["slots"]]
        out["features.stats_names_none"] = (bool(ids) and held == [s is not None for s in eng.slot_sess] and not any(i in json.dumps(st) for i in ids),
                                            f"{len(ids)} conversations in the slots; the stats say {held}")
        out.update(marks_two(ckpt, srv.port, logs))
        out.update(slots_conc(ckpt, eng, srv.port, H.slot_dir))
        out.update(responses_chains(ckpt, srv.port))
        out.update(marks_trim(eng))
        out.update(stored_let_go(eng))
    finally:
        stack.close()
        srv.close()
        serve.log, serve.rss = keep_log, keep_rss
    return out


def marks_two(ckpt, port, logs):
    """Two conversations at once, each 4 turns resending its history; then each changes its third user message: both go on from the
    message checkpoint before the change, their outputs equal to the whole prompt alone."""
    def converse(tag):
        msgs = [SYS]
        for i in range(4):
            msgs = msgs + [{"role": "user", "content": f"{tag} question number {i}, please answer"}]
            c, b = http(port, "/v1/chat/completions", {"messages": msgs, "max_tokens": 12, "stbl_ids": True})
            r = json.loads(b)
            msgs = msgs + [r["choices"][0]["message"]]
        return msgs

    def alt_of(msgs, tag):
        return msgs[:5] + [{"role": "user", "content": f"{tag}: a different third question"}] + msgs[6:] + [{"role": "user", "content": "and now?"}]
    with ThreadPoolExecutor(2) as ex:
        hist = dict(zip("ab", ex.map(converse, "ab")))
    alts = {t: {"messages": alt_of(hist[t], t), "max_tokens": 20, "stbl_ids": True} for t in "ab"}
    n0 = len(logs)
    with ThreadPoolExecutor(2) as ex:
        got = dict(zip("ab", ex.map(lambda t: result(*http(port, "/v1/chat/completions", alts[t]), False), "ab")))
    hows = [json.loads(x.split(": ", 1)[1]).get("how") for x in logs[n0:] if ": {" in x]
    want = {}
    for t in "ab":
        e = ts.make_engine(ckpt, prefix_min=10 ** 6)
        e.fake.leaf_every = 2
        s1 = Server(e)
        try:
            want[t] = result(*http(s1.port, "/v1/chat/completions", alts[t]), False)
        finally:
            s1.close()
    return {"features.marks_mid_change": (got == want and hows.count("resumed at message checkpoint") == 2,
                                          f"turns by how {hows}; outputs equal to the whole prompt alone {got == want}")}


def slots_conc(ckpt, eng, port, slot_dir):
    """/slots on a server with 3 slots while other requests run: c1 (two turns) saved from the slot it is idle in, erased, restored as
    c2, which goes on as the never-saved conversation does; a save of c3 sent while c3's turn runs waits for it (the whole turn saved)."""
    u = lambda t: {"role": "user", "content": t}  # noqa: E731
    m1 = [SYS, u("first question")]
    c, b = http(port, "/v1/chat/completions", {"messages": m1, "max_tokens": 20, "conversation_id": "c1"})
    m2 = m1 + [json.loads(b)["choices"][0]["message"], u("second question")]
    c, b = http(port, "/v1/chat/completions", {"messages": m2, "max_tokens": 20, "conversation_id": "c1"})
    m3 = m2 + [json.loads(b)["choices"][0]["message"], u("third question")]
    hist = len(eng.store.get("c1").hist)
    in_slot = getattr(eng.store.get("c1"), "slot", None) is not None
    with ThreadPoolExecutor(3) as ex:
        busy = [ex.submit(http, port, "/v1/chat/completions", {"messages": [u(f"busy {i}")], "max_tokens": 150}) for i in range(2)]
        time.sleep(0.1)
        cs, s1 = http(port, "/slots/c1?action=save", {"filename": "s1"})
        ce, er = http(port, "/slots/c1?action=erase", {})
        cr, rs = http(port, "/slots/c2?action=restore", {"filename": "s1"})
        c4, r3 = http(port, "/v1/chat/completions", {"messages": m3, "max_tokens": 20, "conversation_id": "c2", "stbl_ids": True})
        [f.result(timeout=TIMEOUT) for f in busy]
    s1, er, rs, r3 = (json.loads(x) for x in (s1, er, rs, r3))
    ref = ts.make_engine(ckpt)
    ref.fake.leaf_every = 2
    for m in (m1, m2):
        ref.chat({"messages": m, "max_tokens": 20}, "r1", None)
    want = ref.chat({"messages": m3, "max_tokens": 20}, "r1", None)[0]
    ok = (in_slot and cs == 200 and s1.get("n_saved") == hist and ce == 200 and er.get("n_erased") == hist and cr == 200
          and rs.get("n_restored") == hist and c4 == 200 and r3["stbl"]["how"] == "resumed" and r3["stbl"]["ids"] == want)
    res = {"features.slots_save_restore": (ok, f"c1 idle in a slot {in_slot}; save {cs} {s1}; erase {ce} {er}; restore {cr} {rs}; then "
                                               f"{r3.get('stbl', {}).get('how')!r}, ids equal to the never-saved conversation "
                                               f"{r3.get('stbl', {}).get('ids') == want}")}
    # a save sent while the conversation's turn runs: after the turn, all of it
    with ThreadPoolExecutor(2) as ex:
        t = ex.submit(http, port, "/v1/chat/completions", {"messages": [u("long turn")], "max_tokens": 120, "conversation_id": "c3"})
        time.sleep(0.15)
        cs3, s3 = http(port, "/slots/c3?action=save", {"filename": "s3"})
        t.result(timeout=TIMEOUT)
    s3 = json.loads(s3)
    h3 = len(eng.store.get("c3").hist)
    # its checkpoint too: a next question without the answer's reasoning, on a new engine and a conversation never saved
    think = {"max_tokens": 20, "thinking_mode": "thinking", "stbl_ids": True}
    k1 = [SYS, u("think first")]
    k2 = k1 + [{"role": "assistant", "content": "an answer"}, u("and then?")]
    http(port, "/v1/chat/completions", {"messages": k1, "conversation_id": "k1", **think})
    n_ck, both = len(eng.store.get("k1").ckpt_ids), json.loads(http(port, "/slots/k1?action=save", {"filename": "k"})[1])
    e2, never = make_conc(ckpt, 2), ts.make_engine(ckpt)
    s2 = Server(e2)
    s2.httpd.RequestHandlerClass.slot_dir = slot_dir
    try:
        ck, _ = http(s2.port, "/slots/k2?action=restore", {"filename": "k"})
        r2 = json.loads(http(s2.port, "/v1/chat/completions", {"messages": k2, "conversation_id": "k2", **think})[1])["stbl"]
    finally:
        s2.close()
    want2 = never.chat({"messages": k2, **think}, "n", None)[0]
    res["features.slots_checkpoint"] = (ck == 200 and r2["how"] == "resumed at checkpoint" and r2["cached_tokens"] == n_ck > 0 and r2["ids"] == want2,
                                        f"save {both}, restore {ck}, then {r2['how']!r} at {r2['cached_tokens']} of {n_ck}, ids as never saved {r2['ids'] == want2}")
    res["features.slots_save_waits"] = (cs3 == 200 and s3.get("n_saved") == h3, f"save during the turn: {cs3} {s3}; the turn's tokens {h3}")
    return res


def check_switch_fails(ckpt):
    """test_serve.py's switch_fails with --parallel 2: a checkpoint that is not loaded."""
    import types

    import serve
    import serve_conc

    def make(line=None):
        eng = make_conc(ckpt, 2)
        if line:
            eng.switch_to = types.MethodType(ts.without_line(type(eng).switch_to, {**vars(serve_conc), "srv": serve}, line), eng)
        return eng
    r = ts.switch_fails(ckpt, make, "load")
    say("switch_fails.load", r[0] == 500 and r[2] and r[4] == r[5], r)
    for line, name in (('            sess.hist, sess.pending = array("i"), []\n', "the tokens kept without their state"),
                       ("        elif at_checkpoint:  # its sequence in slot k goes, also when the checkpoint is not loaded\n            sess.slot = None\n",
                        "a conversation whose checkpoint is not loaded still in its slot")):
        r = ts.switch_fails(ckpt, lambda: make(line), "load")
        caught(f"conc.mutant: {name}", r[0] == 500 and not r[2] and r[4] < r[5], r)


def state_fails(ckpt, what, patch=None):
    """One engine error with --parallel 2, then the conversations' next turns, whose ids are those of the whole prompt fed. "save": the
    state of the idle conversation a, which leaves its slot for c (its state in host memory), is not saved: c keeps its state, a goes
    on from its checkpoint, b from its slot. "anew": the same as c is started anew: c is still there as it was."""
    u = lambda t: {"role": "user", "content": t}  # noqa: E731
    call = "hmm\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nIrvine\n</parameter>\n</function>\n</tool_call>"
    eng = make_conc(ckpt, 2)
    eng.fake.leaf_every = 2
    srv = Server(eng)
    try:
        with contextlib.ExitStack() as stack:
            if patch:
                patch(stack, eng)
            opts = {"max_tokens": 24, "thinking_mode": "thinking", "tools": ts.TOOLS, "stbl_ids": True}

            def ask(sid, msgs, **kw):
                c, b = http(srv.port, "/v1/chat/completions", {"messages": msgs, **opts, "conversation_id": sid, **kw})
                return c, json.loads(b)
            first, then = {s: [SYS, u(f"{s}: the weather? " * 9)] for s in "cab"}, {}
            ts.script(eng, call)
            for s, m in first.items():
                a = ask(s, m, max_tokens=200)[1]["choices"][0]["message"]
                then[s] = m + [a, {"role": "tool", "tool_call_id": a["tool_calls"][0]["id"], "content": "20 C"}]
            ts.script(eng, None)
            real, old = eng.save_state, eng.store.get("c")

            def once():
                eng.save_state = real
                raise RuntimeError("stbl: save_state failed")
            eng.save_state = once
            c, _ = ask("c", then["c"] if what == "save" else [SYS, u("anew")])
            here = eng.store.get("c") is old and old.state is not None
            hows, same = {}, []
            for s in "cab":
                _, r = ask(s, then[s])
                hows[s] = r["stbl"]["how"]
                same.append(r["stbl"]["ids"] == ts.fresh_ids(ckpt, {"messages": then[s], **opts}))
            free = all(x is None for x in eng.slot_claim)
        want = {"c": "resumed", "a": "resumed at checkpoint", "b": "resumed"}
        return c == 500 and here and hows == want and all(same) and free, f"{c}, c still there {here}; then {hows}, ids equal {same}, slots free {free}"
    finally:
        srv.close()


class Scripted(ts.Model):
    """The stand-in model with one answer for every sequence, counted from the end of its prompt's thinking block."""
    said = []

    def logits(self, ctx):
        z = super().logits(ctx)
        ctx = [int(t) for t in ctx]
        if ts.SPECIAL.index("</think>") not in ctx:  # (a prompt fed in pieces)
            return z
        n = len(ctx) - (len(ctx) - 1 - ctx[::-1].index(ts.SPECIAL.index("</think>"))) - 3  # ("</think>\n\n")
        if 0 <= n < len(self.said):
            z[self.said[n]] = z.max() + 40
        return z


def check_calls(ckpt):
    """Tool calls with --parallel 3: six replies at once, whole, cut by max_tokens or by a stop string, streamed or not, as alone."""
    w = ["<tool_call>\n<function=get_weather>\n<parameter=city>\n" + c + "\n</parameter>\n</function>\n</tool_call>" for c in ("Rome", "Oslo")]
    text, model = "Look.\n\n" + "\n".join(w), Scripted()
    model.said = ts.FakeTok().encode(text) + [ts.EOS]
    eng = make_conc(ckpt, 3, model=model)
    eng.fake.leaf_every = 2
    srv, got = Server(eng), {}
    cases = {"whole": ({"max_tokens": 400}, (["Rome", "Oslo"], "tool_calls")), "cut": ({"max_tokens": text.index("Oslo") + 2 - 11 * 2}, (["Rome"], "length")), "stopped": ({"max_tokens": 400, "stop": ["Oslo"]}, (["Rome"], "tool_calls"))}

    def ask(name, stream):
        c, b = http(srv.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": f"{name} {stream}"}], "tools": ts.TOOLS, "stream": stream, **cases[name][0]})
        if stream:
            ch = [json.loads(x[6:])["choices"][0] for x in b.decode().split("\n") if x.startswith("data: {")]
            calls, text_, end = [q for x in ch for q in x["delta"].get("tool_calls") or []], "".join(x["delta"].get("content") or "" for x in ch), ch[-1]["finish_reason"]
        else:
            x = json.loads(b)["choices"][0]
            calls, text_, end = x["message"].get("tool_calls") or [], x["message"]["content"], x["finish_reason"]
        got[name, stream] = text_, [json.loads(q["function"]["arguments"])["city"] for q in calls], end
    try:
        ts_ = [threading.Thread(target=ask, args=(n, s)) for n in cases for s in (False, True)]
        for t in ts_:
            t.start()
        for t in ts_:
            t.join(TIMEOUT)
    finally:
        srv.close()
    bad = {k: v for k, v in got.items() if v != ("Look.", *cases[k[0]][1])}
    say("calls.at_once", len(got) == 6 and not bad, f"{len(got)} replies on 3 slots; differ: {bad}")


def check_state_fails(ckpt):
    import serve
    from unittest import mock

    def late(eng):  # vacate left to switch_to
        real = eng.vacate
        return lambda sess: real(sess) if sys._getframe(1).f_code.co_name == "switch_to" else None
    for what in ("save", "anew"):
        ok, detail = state_fails(ckpt, what)
        say(f"state_fails.{what}", ok, detail)
    for name, patch in (
            ("the request's own conversation dropped", lambda eng: mock.patch.object(serve.Session, "saved", lambda self: False)),
            ("the one that cannot be saved dropped whole", lambda eng: mock.patch.object(serve.Engine, "lose", lambda self, s: self.drop(s.sid))),
            ("room for a new conversation made after the old one is gone", lambda eng: mock.patch.object(eng, "vacate", late(eng)))):
        ok, detail = state_fails(ckpt, "anew" if "new" in name else "save", lambda stack, eng: stack.enter_context(patch(eng)))
        caught(f"conc.mutant: {name}", not ok, detail)


def responses_chains(ckpt, port):
    """Three /v1/responses conversations at once, each two requests (the second with the first's previous_response_id): the second
    answers equal to the same chain alone."""
    def chain(port, k):
        c, b = http(port, "/v1/responses", {"input": f"first message {k}", "max_output_tokens": 20})
        rid = json.loads(b)["id"] if c == 200 else None
        c, b = http(port, "/v1/responses", {"input": "and then?", "previous_response_id": rid, "max_output_tokens": 20, "store": False})
        return outcome("/v1/responses", c, b, False)
    with ThreadPoolExecutor(3) as ex:
        got = list(ex.map(lambda k: chain(port, k), range(3)))
    want = []
    for k in range(3):
        e = ts.make_engine(ckpt)
        e.fake.leaf_every = 2
        s1 = Server(e)
        try:
            want.append(chain(s1.port, k))
        finally:
            s1.close()
    return {"features.responses_previous_id": (got == want and all(g[0] == "text" for g in got),
                                               f"three chains at once equal to alone {[g == w for g, w in zip(got, want)]}")}


def stored_let_go(eng):
    """The bytes of the saved states counted while another request lets go of one: its state or its checkpoint is there at the first
    look and None from then on."""
    import serve

    def going(k):
        def look(s):
            b, s.__dict__[k] = s.__dict__[k], None
            return b
        return property(look, lambda s, v: s.__dict__.__setitem__(k, v))
    got = {}
    for k in ("state", "ckpt"):
        s = type("Going", (serve.Session,), {k: going(k)})("t-going")
        base = eng.store.stored_bytes()
        setattr(s, k, np.zeros(1 << 20, np.uint8))
        try:
            eng.store.put(s)
            got[k] = eng.store.stored_bytes() - base
        except AttributeError as e:
            got[k] = str(e)
        finally:
            eng.store.pop(s.sid)
    return {"features.stored_let_go": (all(v in (0, 1 << 20) for v in got.values()), f"bytes counted: {got}")}


def marks_trim(eng):
    """ConcSessions.trim past the budget: message checkpoints of a session no request holds go first, then sessions no request holds;
    a session another request holds keeps its checkpoints and stays."""
    import serve
    other = object()  # stands for another request's lane
    mk = lambda n: (array("i", range(n)), np.zeros(1 << 20, np.uint8))  # noqa: E731
    store, keep, keep_pre = eng.store, dict(eng.store.items), dict(eng.store.prefixes)
    s1, s2, s3 = serve.Session("t-free"), serve.Session("t-held"), serve.Session("t-plain")
    s1.marks, s2.marks, s2.lane, s3.state = [mk(10), mk(20)], [mk(10), mk(20)], other, np.zeros(1 << 20, np.uint8)
    budget = store.budget
    try:
        store.items.clear()
        store.prefixes.clear()
        for x in (s1, s2, s3):
            store.put(x)
        base = store.stored_bytes()
        store.budget = base - 1
        eng.trim()
        first = (s1.marks == [] and len(s2.marks) == 2 and set(store.items) == {"t-free", "t-held", "t-plain"})
        store.budget = 1
        eng.trim()
        second = len(s2.marks) == 2 and set(store.items) == {"t-held"}
    finally:
        store.budget = budget
        store.items.clear()
        store.items.update(keep)
        store.prefixes.clear()
        store.prefixes.update(keep_pre)
    return {"features.marks_trim": (first and second, f"past the budget by a byte: the free session's checkpoints dropped {first}; past it by all: "
                                                      f"only the held session left, its checkpoints kept {second}")}


def pieces(ckpt, patch=None):
    """The server's rule for a long prefill under --parallel: a streamed request's goes in pieces, a request without stream in one call,
    each request by its own flag (two streamed and two not, at once, on /v1/completions: no history checkpoint splits the feed).
    (pieces by request, outputs equal to alone, detail)."""
    import serve
    keep_log = serve.log
    serve.log = lambda m: None
    reqs = [(f"pc{i}", "/v1/completions", {"prompt": f"{i} " + LONG, "max_tokens": 6, "conversation_id": f"pc{i}"}, i % 2 == 0, None)
            for i in range(4)]
    try:
        ref = {}
        for r in reqs:
            e = ts.make_engine(ckpt)
            e.fake.leaf_every = 2
            s1 = Server(e)
            try:
                ref[r[0]] = one(s1.port, r)
            finally:
                s1.close()
        eng = make_conc(ckpt, 4)
        eng.fake.leaf_every, eng.fake.step_delay, eng.fake.prefill_delay = 2, 0.004, 0.01
        eng.chunk_streams_only, eng.chunk_s, eng.pf_rate = True, 1e-6, None  # the server's rule; every piece the first one's size
        calls, real = {}, eng.prefill_call

        def prefill_call(ids, logits):
            calls.setdefault(eng.last_sid, []).append(len(ids))
            return real(ids, logits)
        eng.prefill_call = prefill_call
        stack = contextlib.ExitStack()
        if patch:
            patch(stack, eng)
        srv = Server(eng)
        try:
            got = run_reqs(srv.port, reqs)
        finally:
            stack.close()
            srv.close()
    finally:
        serve.log = keep_log
    same = all(got[n] == ref[n] for n in ref)
    return calls, same, f"pieces by request {[(r[0], 'stream' if r[3] else 'not', calls.get(r[0])) for r in reqs]}; outputs equal to alone {same}"


def check_pieces(ckpt, patch=None):
    calls, same, detail = pieces(ckpt, patch)
    ok = same and all((len(calls.get(f"pc{i}") or []) > 1) == (i % 2 == 0) for i in range(4))
    return ok, detail


def prefill_stop(ckpt, patch=None):
    """A long streamed request whose client leaves in its prefill (in pieces of PF_PROBE tokens: its alive() says no at the third piece)
    while two other requests run: it stops at the piece boundary (serve.py's prefill_stopped: 2 pieces fed, nothing generated), its slot
    is released, the other two give what they give alone, and the same conversation's next request goes on from what was fed (as the
    same tokens prefilled at once). The others start once the long one is in its prefill (its first alive() starts them and waits for
    the first of them to generate), so their turns begin between its pieces. (ok, detail)."""
    import serve
    probe = serve.Engine.PF_PROBE
    text = " ".join(f"line {i}: the keeper logs the weather at dawn." for i in range(100))  # about 4,800 tokens (one per character)
    msgs1 = [{"role": "user", "content": text}]
    msgs2 = msgs1 + [{"role": "assistant", "content": ""}, {"role": "user", "content": "Now name the keeper."}]
    others = [{"messages": [{"role": "user", "content": f"another question {i}"}], "max_tokens": 60, "temperature": 0} for i in range(2)]
    keep_log = serve.log
    serve.log = lambda m: None
    try:
        ref = []
        for r in others:
            e = ts.make_engine(ckpt, ctx=16384)
            e.fake.leaf_every = 2
            ref.append(e.chat(r, f"ref{len(ref)}", None, True, lambda: True)[0])
        eng = make_conc(ckpt, 3, ctx=16384)
        eng.fake.leaf_every, eng.fake.step_delay, eng.fake.prefill_delay = 2, 0.004, 0.01
        eng.chunk_s, eng.chunk_streams_only = 1e-9, True  # the server's rule; every piece PF_PROBE tokens
        stack = contextlib.ExitStack()
        if patch:
            patch(stack, eng)
        got, started, th, k = {}, threading.Event(), [], [0]

        def other(i):
            with eng.exclusive():
                got[i] = eng.chat({**others[i], "stream": True}, f"o{i}", lambda out: started.set(), True, lambda: True)[0]

        def alive():
            k[0] += 1
            if k[0] == 1:
                for i in range(2):
                    t = threading.Thread(target=other, args=(i,))
                    th.append(t)
                    t.start()
                started.wait(10)
            return k[0] <= 2
        try:
            with eng.exclusive():
                o1, s1 = eng.chat({"messages": msgs1, "max_tokens": 40, "temperature": 0, "stream": True}, "s", None, True, alive)
            for t in th:
                t.join(TIMEOUT)
            free = eng.active == 0 and all(c is None for c in eng.slot_claim) and eng.sched.round is None
            sess = eng.store.get("s")
            stopped = (o1 == [eng.eos] and s1.get("prefill_stopped") == 2 * probe and s1.get("gen_tokens") == 0 and sess is not None
                       and sess.pending[-1] == eng.eos and sess.pending[:-1] == list(sess.hist[2 * probe:-1]))
            with eng.exclusive():
                o2, s2 = eng.chat({"messages": msgs2, "max_tokens": 40, "temperature": 0}, "s", None, True, lambda: True)
            seq = list(eng.store.get("s").hist)
            prompt2 = seq[:len(seq) - len(o2) - (len(eng.store.get("s").pending) - 1)]
        finally:
            stack.close()
        d = ts.make_engine(ckpt, ctx=16384)
        d.fake.leaf_every = 2
        od2, _ = d.turn(serve.Session("r"), prompt2, 40)
    except Exception as e:  # noqa: BLE001
        return False, f"raised {e!r}"[:300]
    finally:
        serve.log = keep_log
    same = [got.get(i) == ref[i] for i in range(2)]
    goes_on = o2 == od2 and str(s2.get("how", "")).startswith("resumed")
    ok = stopped and free and all(same) and goes_on
    return ok, (f"stopped at the boundary {stopped} (prefill_stopped {s1.get('prefill_stopped')}, gen {s1.get('gen_tokens')}); slots free {free}; "
                f"the others equal to alone {same}; the next request {s2.get('how')!r}, equal to one prefill of its tokens {o2 == od2}")


FEATURE_MUTANTS = {}


def fmutant(name, check):
    def reg(f):
        FEATURE_MUTANTS[name] = (f, check)
        return f
    return reg


@fmutant("the stats name the conversations in the slots", "features.stats_names_none")
def m_stats_names(stack, eng):
    real = eng.stats

    def stats():
        st = real()
        return {**st, "slots": [{**x, "session": s.sid if s else None} for x, s in zip(st["slots"], eng.slot_sess)]}
    setattr_ctx(stack, eng, "stats", stats)


@fmutant("message checkpoints not looked up with --parallel", "features.marks_mid_change")
def m_marks_lookup(stack, eng):
    real = eng.store.by_tokens

    def by_tokens(ids):
        s, at = real(ids)
        return (s, at) if not isinstance(at, tuple) else (None, False)
    setattr_ctx(stack, eng.store, "by_tokens", by_tokens)


@fmutant("a message checkpoint loaded as the history-end checkpoint", "features.marks_mid_change")
def m_marks_load(stack, eng):
    real = eng.switch_to

    def switch_to(sess, at_checkpoint=False):
        if isinstance(at_checkpoint, tuple):  # the state of the mark, the tokens of the history end
            sess.ckpt, sess.ckpt_ids = at_checkpoint[1], sess.ckpt_ids
            return real(sess, True)
        return real(sess, at_checkpoint)
    setattr_ctx(stack, eng, "switch_to", switch_to)


@fmutant("the budget's trim drops what another request holds (serve.py's Sessions.trim)", "features.marks_trim")
def m_trim(stack, eng):
    import serve
    setattr_ctx(stack, eng.store, "trim", lambda keep: serve.Sessions.trim(eng.store, keep))


@fmutant("a saved state looked at twice when its bytes are counted", "features.stored_let_go")
def m_stored_twice(stack, eng):
    def stored_bytes():
        s = eng.store
        return sum(x.nbytes for x in s.prefixes.values()) + sum(
            (x.state.nbytes if x.state is not None else 0) + (x.ckpt.nbytes if x.ckpt is not None else 0) + sum(mk[1].nbytes for mk in x.marks)
            for x in s.items.values())
    setattr_ctx(stack, eng.store, "stored_bytes", stored_bytes)


@fmutant("/slots without holding the conversation (no wait for its turn, no slot of its own)", "features.slots_save_waits")
def m_slots_hold(stack, eng):
    setattr_ctx(stack, eng, "hold", lambda sid: None)


@fmutant("the first token's arrival time kept once for all requests", "features.metrics")
def m_req_t0(stack, eng):
    box = [None]
    setattr_ctx(stack, type(eng), "req_t0", property(lambda self: box[0], lambda self, v: box.__setitem__(0, v)))


def check_features(ckpt):
    for name, (ok, detail) in features(ckpt).items():
        say(name, ok, detail)
    ok, detail = check_pieces(ckpt)
    say("features.stream_pieces", ok, detail)
    ok, detail = prefill_stop(ckpt)
    say("features.prefill_stop", ok, detail)


def check_feature_mutants(ckpt):
    def shared_alive(stack, eng):  # one stop check for every request's prefill (whoever set it last)
        box = [None]
        setattr_ctx(stack, type(eng), "pf_alive", property(lambda self: box[0], lambda self, v: box.__setitem__(0, v)))
    ok, detail = prefill_stop(ckpt, shared_alive)
    caught("conc.mutant: one prefill stop check for all requests", not ok, detail)
    box = [False]

    def put(v):  # (a stream's turn reads it 0.3 s after setting it; the others' writes land 0.1 s after their turns start: in between)
        if v:
            box[0] = v
            time.sleep(0.3)
        else:
            time.sleep(0.1)
            box[0] = v

    def shared(stack, eng):  # one stream flag for every request (the flag of whoever set it last)
        setattr_ctx(stack, type(eng), "pf_stream", property(lambda self: box[0], lambda self, v: put(v)))
    ok, detail = check_pieces(ckpt, shared)
    caught("conc.mutant: one prefill stream flag for all requests", not ok, detail)
    for name, (patch, check) in FEATURE_MUTANTS.items():
        try:
            ok, detail = features(ckpt, patch).get(check, (False, "no check"))
            hit, detail = not ok, detail
        except Exception as e:  # noqa: BLE001
            hit, detail = True, f"raised {e!r}"[:200]
        caught(f"conc.mutant: {name}", hit, detail.splitlines()[0][:200])


def time_parts(ckpt, patch=None):
    """B comes while A's prompt is one prefill call of 0.8 s, C while both slots are taken: st["setup_s"] of B and of C, how long B
    waited for the engine and C for a slot."""
    eng = make_conc(ckpt, 2)
    st, real = {}, eng.chat

    def chat(req, sid, *a, **k):
        r = real(req, sid, *a, **k)
        st[sid] = r[1]
        return r
    eng.chat = chat
    srv = Server(eng)
    ask = lambda sid, text, n: http(srv.port, "/v1/chat/completions", {"messages": [SYS][:sid == "A"] + [{"role": "user", "content": text}],  # noqa: E731
                                                                       "max_tokens": n, "min_tokens": n, "conversation_id": sid})
    with contextlib.ExitStack() as stack:
        if patch:
            patch(stack, eng)
        stack.callback(srv.close)
        T = [threading.Thread(target=ask, args=x) for x in (("A", "a long message " * 60, 40), ("B", "hi", 40), ("C", "hello", 4))]
        eng.fake.prefill_delay, eng.fake.step_delay = 0.8, 0.03
        for t in T:
            t.start()
            time.sleep(0.2)
        for t in T:
            t.join(TIMEOUT)
    return st["B"].get("setup_s", 9), st["C"].get("setup_s", 9), st["C"]["conc"]["queue_s"], st, eng


def check_time_parts(ckpt):
    b, c, q, st, eng = time_parts(ckpt)
    say("conc.time_parts", b < 0.3 and c < 0.3 < q and st["A"]["how"] == "fresh, prefix new" and all(x["prefill_tokens"] == x["prompt_tokens"] for x in st.values())
        and eng.counters["prompt_tokens"] == sum(x["prefill_tokens"] for x in st.values()) and abs(eng.counters["prefill_s"] - sum(x["prefill_s"] for x in st.values())) < 0.01,
        f"setup {b} s behind another request's prefill of 0.8 s, {c} s after {q} s in the queue")
    b, *_ = time_parts(ckpt, lambda stack, eng: setattr_ctx(stack, type(eng), "waited", lambda self: 0.0))
    caught("conc.time_parts_with_the_wait", b >= 0.3, f"setup {b} s")


def short_first(ckpt, patch=None):
    """One request decodes, a long prompt is being read (its third chunk), then two short ones arrive: the short ones have their
    first tokens before the long one, and each of the four gives what it gives alone. (ok, detail)."""
    import serve
    text = " ".join(f"line {i}: the keeper logs the weather at dawn." for i in range(200))  # about 9,600 tokens (one per character)
    ask = lambda t, n: {"messages": [{"role": "user", "content": t}], "max_tokens": n, "temperature": 0, "stream": True}  # noqa: E731
    reqs = {"decoding": ask("a long answer", 400), "long": ask(text, 8), "short0": ask("a question", 8), "short1": ask("another one", 8)}
    model = ts.Model()
    model.bias[0] = -50.0  # no end token
    keep_log, serve.log = serve.log, lambda m: None
    stack = contextlib.ExitStack()
    try:
        ref = {k: ts.make_engine(ckpt, model=model, ctx=16384).chat(r, k, None, True, lambda: True)[0] for k, r in reqs.items()}
        eng = make_conc(ckpt, 4, model=model, ctx=16384)
        eng.fake.step_delay, eng.fake.prefill_delay = 0.004, 0.01
        if patch:
            patch(stack, eng)
        first, got = [], {}

        def go(k):
            with eng.exclusive():
                got[k] = eng.chat(reqs[k], k, lambda out: k in first or first.append(k), True, lambda: True)[0]

        def until(f):
            end = time.time() + 10
            while not f() and time.time() < end:
                time.sleep(0.001)
        chunks = lambda: sum(1 for e in list(eng.events) if e[0] == "prefill" and e[2] == eng.sched.chunk)  # noqa: E731
        th = {k: threading.Thread(target=go, args=(k,), daemon=True) for k in reqs}
        th["decoding"].start()
        until(lambda: first)
        th["long"].start()
        until(lambda: chunks() >= 3)
        at = chunks()
        th["short0"].start()
        th["short1"].start()
        for t in th.values():
            t.join(TIMEOUT)
    except Exception as e:  # noqa: BLE001
        return False, f"raised {e!r}"[:300]
    finally:
        stack.close()
        serve.log = keep_log
    same = [k for k in reqs if got.get(k) != ref[k]]
    ok = not same and at < 10 and first[0] == "decoding" and first[-1:] == ["long"] and len(first) == 4
    return ok, f"first tokens in the order {first} (the short ones came at the long prompt's chunk {at}); differ from alone: {same}"


def long_goes_on(ckpt, patch=None):
    """A long prompt while short ones never stop coming (two always waiting): it is read to its end, no more than PASSES chunks of
    theirs before each of its own; their tokens and its own reach the engine whole. (ok, detail)."""
    import serve_conc
    eng = make_conc(ckpt, 4, ctx=16384)
    eng.fake.prefill_delay = 0.002
    stack, s, n, passes = contextlib.ExitStack(), eng.sched, 5000, serve_conc.PASSES
    if patch:
        patch(stack, eng)
    lanes, done = [serve_conc.Lane(k, time.time()) for k in range(4)], threading.Event()
    for k, x in enumerate(lanes):
        x.slot = k
        s.join(x)

    def feed(lane, ids):
        arr = (ctypes.c_int * len(ids))(*ids)
        return s.call(lane, "stbl_prefill", eng._raw.stbl_prefill, (eng.m, arr, len(ids), None))

    def shorts(lane):
        end = time.time() + 3
        while not done.is_set() and time.time() < end:
            feed(lane, [1, 2, 3])
    ids = [5 + i % 50 for i in range(n)]
    try:
        th = [threading.Thread(target=shorts, args=(x,), daemon=True) for x in lanes[1:]]
        for t in th:
            t.start()
        t0 = time.time()
        feed(lanes[0], ids)
        took = time.time() - t0
        done.set()
        for t in th:
            t.join(TIMEOUT)
    finally:
        stack.close()
    ev = [e for e in eng.events if e[0] == "prefill"]
    at = [i for i, e in enumerate(ev) if e[1] == 0]
    most = max((b - a - 1 for a, b in zip(at, at[1:])), default=0)
    whole = eng.fake.slots[0]["seq"] == ids and all(eng.fake.slots[k]["seq"] == [1, 2, 3] * (len(eng.fake.slots[k]["seq"]) // 3) for k in (1, 2, 3))
    ok = took < 2 and whole and len(at) == -(-n // s.chunk) and 1 <= most <= passes
    return ok, f"{n} tokens in {len(at)} chunks, at most {most} chunks of others between two of them ({len(ev) - len(at)} in all); sequences whole {whole}"


def until(f, most=10):
    """Whether f() came true within `most` seconds."""
    end = time.monotonic() + most
    while not f():
        if time.monotonic() > end:
            return False
        time.sleep(0.001)
    return True


def chunk_rule(ckpt, patch=None):
    """2,000 tokens by the only request: one call. With another request reading its prompt that has no call waiting (its next one is
    about to come): in chunks, so that its call is not behind all of them. (ok, detail)."""
    import serve_conc
    eng = make_conc(ckpt, 2, ctx=16384)
    stack, s, sizes = contextlib.ExitStack(), eng.sched, []
    if patch:
        patch(stack, eng)
    try:
        lanes = [serve_conc.Lane(k, time.time()) for k in range(2)]
        for k, x in enumerate(lanes):
            x.slot = k
            s.join(x)
            del eng.events[:]
            arr = (ctypes.c_int * 2000)(*[5 + i % 50 for i in range(2000)])
            s.call(x, "stbl_prefill", eng._raw.stbl_prefill, (eng.m, arr, 2000, None))
            sizes.append([e[2] for e in eng.events if e[0] == "prefill"])
    finally:
        stack.close()
    return sizes == [[2000], [512, 512, 512, 464]], f"alone {sizes[0]}, beside another request {sizes[1]}"


def between_calls(ckpt, patch=None):
    """A long prompt is being read; another request makes four calls a moment apart, as one that reads its prompt does: no chunk of the
    long prompt runs between them. (ok, detail)."""
    import serve_conc
    eng = make_conc(ckpt, 2, ctx=16384)
    eng.fake.prefill_delay = 0.01
    stack, s = contextlib.ExitStack(), eng.sched
    setattr_ctx(stack, serve_conc, "GAP_S", 1.0)  # (long enough for any machine)
    if patch:
        patch(stack, eng)
    lanes = [serve_conc.Lane(k, time.time()) for k in range(2)]
    try:
        for k, x in enumerate(lanes):
            x.slot = k
            s.join(x)
        lanes[0].t_called = lanes[1].t_called = 0.0
        arr = (ctypes.c_int * 8000)(*[5 + i % 50 for i in range(8000)])
        t = threading.Thread(target=s.call, args=(lanes[0], "stbl_prefill", eng._raw.stbl_prefill, (eng.m, arr, 8000, None)), daemon=True)
        t.start()
        until(lambda: len(eng.events) >= 3)
        for _ in range(4):
            s.call(lanes[1], "stbl_state_size", eng._raw.stbl_state_size, (eng.m,))
            time.sleep(0.003)
        s.release(lanes[1])
        t.join(TIMEOUT)
    finally:
        stack.close()
    ev = [e[1] if e[0] == "call" else e[0] for e in eng.events if e[0] == "prefill" or e[1] == "stbl_state_size"]
    at = [i for i, e in enumerate(ev) if e == "stbl_state_size"]
    ok = len(at) == 4 and at[-1] - at[0] == 3 and eng.fake.slots[0]["seq"] == list(arr)
    return ok, f"{at[-1] - at[0] - 3 if at else None} chunks between the four calls"


def ends_unread(ckpt, patch=None, answered=False):
    """A long prompt is being read; six clients send request after request that makes one call (a state saved) and ends, so that one
    always waits: a chunk of the long prompt goes every PASSES of them. answered: they have written an answer too, their prompts all in
    the cache. (ok, detail)."""
    import serve_conc
    eng = make_conc(ckpt, 2, ctx=16384)
    stack, s, at, over, no = contextlib.ExitStack(), eng.sched, [], threading.Event(), itertools.count(1)
    if patch:
        patch(stack, eng)
    arr = (ctypes.c_int * 3000)(*[5 + i % 50 for i in range(3000)])

    def save(m):
        time.sleep(0.005)
        return 0

    def saves():
        while not over.is_set():
            x = serve_conc.Lane(next(no), time.time())
            x.reading = not answered
            s.join(x)
            s.call(x, "stbl_state_save", save, (eng.m,))
            s.release(x)
    long = serve_conc.Lane(0, time.time())
    long.slot = 0
    s.join(long)
    th = [threading.Thread(target=saves, daemon=True) for _ in range(6)]
    lt = threading.Thread(target=s.call, daemon=True, args=(long, "stbl_prefill", eng._raw.stbl_prefill, (eng.m, arr, 3000, None)))
    try:
        for t in th:
            t.start()
        ok = until(lambda: len(eng.events) > 6)
        n0 = len(eng.events)
        lt.start()
        lt.join(3)
        at = ["L" if e[0] == "prefill" else "s" for e in list(eng.events)[n0:] if e[0] == "prefill" or e[1] == "stbl_state_save"]
        over.set()
        for t in [*th, lt]:
            t.join(TIMEOUT)
    finally:
        over.set()
        stack.close()
    seq = "".join(at)
    most = max(len(x) for x in seq[:seq.rfind("L") + 1].split("L")) if "L" in seq else len(seq)
    return ok and seq.count("L") == 6 and most <= serve_conc.PASSES + 3, f"{seq.count('L')} of 6 chunks, at most {most} calls before one"


def ends_answered(ckpt, patch=None):
    return ends_unread(ckpt, patch, answered=True)


def calls_together(ckpt, patch=None):
    """One request decodes, a prompt is being read, and three others, one after the other, make ten calls each, a moment apart, as
    one that reads its prompt does: no round runs between the calls of one. (ok, detail)."""
    import serve_conc
    model = ts.Model()
    model.bias[0] = -50.0  # no end token
    eng = make_conc(ckpt, 3, model=model, ctx=16384)
    eng.fake.step_delay, eng.fake.prefill_delay = 0.004, 0.06
    stack, at, n, arr = contextlib.ExitStack(), [], [], (ctypes.c_int * 12000)(*[5 + i % 50 for i in range(12000)])
    setattr_ctx(stack, serve_conc, "GAP_S", 0.2)  # (long enough for any machine, and past it between two of the three)
    setattr_ctx(stack, serve_conc, "BRIEF_S", 0.1)
    if patch:
        patch(stack, eng)

    def write():
        with eng.exclusive():
            eng.chat({"messages": [{"role": "user", "content": "write"}], "max_tokens": 4000, "temperature": 0}, "writer", at.append, True, lambda: not n or n[-1] != "end")

    def read():
        with eng.exclusive():
            eng.switch_to(eng.session("long", True))
            eng.lib.stbl_prefill(eng.m, arr, 12000, None)
    th = [threading.Thread(target=write, daemon=True), threading.Thread(target=read, daemon=True)]
    try:
        th[0].start()
        ok = until(lambda: len(at) > 5)
        th[1].start()
        for k in range(3):
            i = len(eng.events)
            ok = ok and until(lambda: any(e[0] == "prefill" for e in list(eng.events)[i:]))
            with eng.exclusive():
                eng.switch_to(eng.session(f"s{k}", True))
                for _ in range(10):
                    eng.lib.stbl_state_size(eng.m)
            ev = [e[1] if e[0] == "call" else e[0] for e in list(eng.events)[i:]]
            a = [j for j, e in enumerate(ev) if e == "stbl_state_size"][-10:]
            n.append(sum(e in ("stbl_draft_auto", "batch") for e in ev[a[0]:a[-1]]))
            time.sleep(0.25)
        ok = ok and th[1].is_alive()
        got = n[:]
        n.append("end")
        for t in th:
            t.join(TIMEOUT)
    finally:
        stack.close()
    return ok and max(got) <= 1, f"rounds between the ten calls of each: {got}; the prompt still being read {ok}"


def writes_on(ckpt, patch=None):
    """One request decodes, a long prompt is being read, and a third reads its prompt 8 tokens a call (echo with logprobs): the
    first goes on round after round, and no more than PASSES of the third's forwards go before a chunk of the long one. (ok, detail)."""
    import serve_conc
    model = ts.Model()
    model.bias[0] = -50.0  # no end token
    eng = make_conc(ckpt, 3, model=model, ctx=16384)
    eng.fake.step_delay, eng.fake.prefill_delay = 0.004, 0.008
    stack, at, passes = contextlib.ExitStack(), [], serve_conc.PASSES
    if patch:
        patch(stack, eng)
    ask = lambda t, n: {"messages": [{"role": "user", "content": t}], "max_tokens": n, "temperature": 0, "stream": True}  # noqa: E731

    def go(k, req, emit):
        with eng.exclusive():
            eng.chat(req, k, emit, True, lambda: not at or at[-1] != "end")

    def echo():
        with eng.exclusive():
            eng.switch_to(eng.session("echo", True))
            eng.prefill_rows([5 + i % 50 for i in range(801)], 1, lambda: True)
    th = [threading.Thread(target=go, args=("writer", ask("write", 4000), lambda out: at.append(time.monotonic())), daemon=True),
          threading.Thread(target=go, args=("long", ask("line of text, " * 1000, 4), None), daemon=True), threading.Thread(target=echo, daemon=True)]
    try:
        th[0].start()
        ok = until(lambda: len(at) > 5)
        th[1].start()
        ok = ok and until(lambda: any(e[0] == "prefill" and e[2] == eng.sched.chunk for e in list(eng.events)))
        n0, t0 = len(eng.events), time.monotonic()
        th[2].start()
        th[2].join(TIMEOUT)
        t1, ev = time.monotonic(), list(eng.events)[n0:]
        ok = ok and not th[2].is_alive()
        rounds = [x for x in list(at) if t0 <= x <= t1]
        at.append("end")
        for t in th[:2]:
            t.join(TIMEOUT)
    finally:
        stack.close()
    kinds = ["e" if e[:3] == ("call", "stbl_step_n", 2) else "L" if e[0] == "prefill" else "" for e in ev]
    seq = "".join(kinds)
    left = seq[:seq.rindex("L") + 1] if "L" in seq else seq
    most = max((len(x) for x in left.split("L")), default=0)
    stop = max((b - a for a, b in zip([t0] + rounds, rounds + [t1])), default=9)
    return ok and seq.count("e") == 100 and len(rounds) >= 100 and stop < 0.25 and "L" in seq and most <= passes, \
        f"{seq.count('e')} forwards of the echo: {len(rounds)} rounds of the writer meanwhile, {stop:.2f} s its longest stop; at most {most} before a chunk of the long prompt"


def whole_beside(ckpt, patch=None):
    """A long prompt goes in one call beside a request that waits for its conversation, and beside one whose answer is written and
    whose client reads slowly. (ok, detail)."""
    eng = make_conc(ckpt, 2, ctx=16384)
    stack, got, arr = contextlib.ExitStack(), {}, (ctypes.c_int * 2000)(*[5 + i % 50 for i in range(2000)])
    if patch:
        patch(stack, eng)
    leave, there = threading.Event(), threading.Event()

    def read(tag, sid, ready):
        with eng.exclusive():
            eng.switch_to(eng.session(sid, True))
            th.start()
            ok = until(ready)
            time.sleep(0.05)
            del eng.events[:]
            eng.lib.stbl_prefill(eng.m, arr, 2000, None)
            got[tag] = [e[2] for e in eng.events if e[0] == "prefill"] if ok else "the other request did not come"

    def same():
        with eng.exclusive():
            eng.session("one", False)

    def written():
        with eng.exclusive():
            eng.chat({"messages": [{"role": "user", "content": "a question"}], "max_tokens": 8, "temperature": 0}, "two", None, True, lambda: True)
            there.set()
            leave.wait(TIMEOUT)
    try:
        th = threading.Thread(target=same, daemon=True)
        read("same conversation", "one", lambda: eng.active == 2)
        th.join(TIMEOUT)
        th = threading.Thread(target=written, daemon=True)
        read("written", "three", there.is_set)
        leave.set()
        th.join(TIMEOUT)
    finally:
        leave.set()
        stack.close()
    return got == {"same conversation": [2000], "written": [2000]}, f"the chunks beside each: {got}"


def slow_start(ckpt, patch=None):
    """A short request that takes 0.2 s to prepare its prompt before its first call: the long prompt read meanwhile is in chunks, and
    the short one's goes before its last ones. (ok, detail)."""
    import serve_conc
    eng = make_conc(ckpt, 2, ctx=32768)
    eng.fake.prefill_delay = 0.02
    stack, s = contextlib.ExitStack(), eng.sched
    if patch:
        patch(stack, eng)
    lanes = [serve_conc.Lane(k, time.time()) for k in range(2)]
    arr, few = (ctypes.c_int * 15000)(*[5 + i % 50 for i in range(15000)]), (ctypes.c_int * 30)(*range(5, 35))
    try:
        for k, x in enumerate(lanes):
            x.slot = k
            s.join(x)
        t = threading.Thread(target=s.call, args=(lanes[0], "stbl_prefill", eng._raw.stbl_prefill, (eng.m, arr, 15000, None)), daemon=True)
        time.sleep(0.05)
        t.start()
        time.sleep(0.2)
        s.call(lanes[1], "stbl_prefill", eng._raw.stbl_prefill, (eng.m, few, 30, None))
        s.release(lanes[1])
        t.join(TIMEOUT)
    finally:
        stack.close()
    ev = [e[1] for e in eng.events if e[0] == "prefill"]
    return 1 in ev and 3 <= ev.index(1) < len(ev) - 1, f"the short prompt after {ev.index(1) if 1 in ev else None} of the long one's {len(ev) - 1} chunks"


def picked(ckpt, patch=None):
    """The scheduler's choice, asked directly: an earlier request's chunk is no pass of a later one; of several passed over PASSES
    times, the earliest goes first. (ok, detail)."""
    import serve_conc
    eng = make_conc(ckpt, 3, ctx=16384)
    stack, s, passes = contextlib.ExitStack(), serve_conc.Sched.__new__(serve_conc.Sched), serve_conc.PASSES
    s.cv, s.busy, s.round, s.last_kind, s.jobs, s.t_held = threading.Condition(), False, None, "prefill", [], None
    if patch:
        patch(stack, types.SimpleNamespace(sched=s))
    try:
        lanes = [serve_conc.Lane(k, 0.0) for k in range(3)]
        s.lanes = set(lanes)
        s.jobs = [serve_conc.Job(x, "stbl_prefill", None, (None, None, n, None)) for x, n in zip(lanes, (900, 800, 100))]
        with s.cv:
            lanes[2].passed = 0
            first = s.pick()[1].lane.no  # the shortest, the last to come: the two before it are passed over
            a = [x.passed for x in lanes]
            s.jobs = s.jobs[:2]
            s.jobs[0].off = 800  # now the earliest is the shortest
            second = s.pick()[1].lane.no
            b = [x.passed for x in lanes[:2]]
            lanes[0].passed = lanes[1].passed = passes
            s.jobs[0].off = 0
            late = s.pick()[1].lane.no
    finally:
        stack.close()
    return (first, a, second, b, late) == (2, [1, 1, 0], 0, [0, 1], 0), f"picked {first}, {second}, {late}; passed over {a}, {b}"


def before_late(ckpt, patch=None):
    """The scheduler's choice beside a chunk passed over PASSES times: the calls of the requests that have read some of their prompts go
    before it, and one of no request (/v1/stbl/stats); a new request's and the next forward of a few tokens after it. (ok, detail)."""
    import serve_conc
    stack, s = contextlib.ExitStack(), serve_conc.Sched.__new__(serve_conc.Sched)
    s.cv, s.busy, s.round, s.last_kind, s.t_held = threading.Condition(), False, None, "prefill", None
    if patch:
        patch(stack, types.SimpleNamespace(sched=s))
    try:
        lanes = [serve_conc.Lane(k, 0.0) for k in range(5)]
        s.lanes, lanes[0].passed = set(lanes), serve_conc.PASSES
        for x in (lanes[0], *lanes[2:]):
            x.read = True
        names = ("stbl_prefill", "stbl_state_save", "stbl_step_n", "stbl_pos", "stbl_rollback")
        s.jobs = [serve_conc.Job(x, n, None, (None, None, 900, None)) for x, n in zip((*lanes, None), (*names, "stbl_cache_free_slots"))]
        got = []
        with s.cv:
            while s.jobs:
                kind, job = s.pick()
                got.append(job.name[5:])
                if kind == "prefill":
                    s.jobs.remove(job)
    finally:
        stack.close()
    return got == ["pos", "rollback", "cache_free_slots", "prefill", "state_save", "step_n"], f"in the order {got}"


def counted(ckpt, patch=None):
    """Requests make their calls and end, one after the other, while two long prompts wait (the scheduler's choices taken by hand): how
    often each long one was passed over after each. A later request counts once for both, whether it read its prompt in one call, a few
    tokens a call or not at all; an earlier one does not. (ok, detail)."""
    import serve_conc
    stack, s = contextlib.ExitStack(), serve_conc.Sched.__new__(serve_conc.Sched)
    s.cv, s.busy, s.running, s.round, s.last_kind, s.t_held = threading.Condition(), False, False, None, "prefill", None
    s.thread, s.lanes, s.jobs, got = None, set(), [], []
    if patch:
        patch(stack, types.SimpleNamespace(sched=s))
    try:
        longs = [serve_conc.Lane(k, 0.0) for k in (1, 2)]
        s.lanes.update(longs)
        s.jobs += [serve_conc.Job(x, "stbl_prefill", None, (None, None, 900, None)) for x in longs]
        for no, names in ((0, ["stbl_state_save"]), (3, ["stbl_state_save"]), (4, ["stbl_pos", "stbl_prefill", "stbl_pos"]), (5, ["stbl_step_n", "stbl_rollback"])):
            x = serve_conc.Lane(no, 0.0)
            s.join(x)
            for name in names:
                t = threading.Thread(target=s.call, args=(x, name, None, (None, None, 8, None)), daemon=True)
                t.start()
                with s.cv:
                    if not s.cv.wait_for(lambda: len(s.jobs) == 3, TIMEOUT):
                        return False, f"{name} was not queued"
                    job = s.pick()[1]
                    if job in s.jobs:
                        s.jobs.remove(job)
                    s.finish(job, 0)
                if job.lane is not x:
                    return False, f"a long prompt's chunk before {name} of request {no}"
                t.join(TIMEOUT)
            s.release(x)
            got.append([y.passed for y in longs])
    finally:
        stack.close()
    return got == [[0, 0], [1, 1], [2, 2], [3, 3]], f"passed over {got}"


def m_never_read(stack, eng):
    import serve_conc
    setattr_ctx(stack, serve_conc.Lane, "read", property(lambda lane: False, lambda lane, v: None))


def m_few_unread(stack, eng):
    """A prompt read a few tokens a call is not taken for one read."""
    def call(lane, name, fn, args, real=eng.sched.call):
        was = lane.read
        r = real(lane, name, fn, args)
        lane.read = was if name == "stbl_step_n" else lane.read
        return r
    setattr_ctx(stack, eng.sched, "call", call)


def m_earlier_too(stack, eng):
    def release(lane, real=eng.sched.release):
        lane.no = 10 ** 6
        real(lane)
    setattr_ctx(stack, eng.sched, "release", release)


def m_first_only(stack, eng):
    def release(lane, real=eng.sched.release):
        rest = [(j.lane, j.lane.passed) for j in eng.sched.jobs if j.name == "stbl_prefill"][1:]
        real(lane)
        for x, n in rest:
            x.passed = n
    setattr_ctx(stack, eng.sched, "release", release)


def m_none_last(stack, eng):
    setattr_ctx(stack, eng.sched, "before_late", lambda job, real=eng.sched.before_late: job.lane is not None and real(job))


def m_all_count(stack, eng):
    s = eng.sched
    real = s.pick

    def pick():
        kind, job = real()
        for j in s.jobs:
            if j.lane.no > job.lane.no:
                j.lane.passed += 1
        return kind, job
    setattr_ctx(stack, s, "pick", pick)


def m_last_late(stack, eng):
    import serve_conc
    P = serve_conc.PASSES
    setattr_ctx(stack, eng.sched, "next_prefill", lambda pre: max([j for j in pre if j.lane.passed >= P], key=lambda j: j.lane.no, default=None)
                or min(pre, key=lambda j: (j.args[2] - j.off, j.lane.no)))


def m_round_each(stack, eng):
    import serve_conc
    setattr_ctx(stack, serve_conc, "BRIEF_S", 0.0)


def m_ends_free(stack, eng):
    def release(lane, real=eng.sched.release):
        lane.read = True
        real(lane)
    setattr_ctx(stack, eng.sched, "release", release)


def m_ends_reading(stack, eng):
    def release(lane, real=eng.sched.release):
        lane.read = not lane.reading
        real(lane)
    setattr_ctx(stack, eng.sched, "release", release)


def m_calls_first(stack, eng):
    setattr_ctx(stack, eng.sched, "before_late", lambda job: True)


def m_calls_last(stack, eng):
    setattr_ctx(stack, eng.sched, "before_late", lambda job: job.name == "stbl_rollback")


def m_held_stays(stack, eng):
    """The time since when a round has waited is never taken anew."""
    s = eng.sched

    class Stays(type(s)):
        t_held = property(lambda self: self.__dict__.get("held"), lambda self, v: self.__dict__.setdefault("held", v) if v else None)
    old = type(s)
    s.__class__ = Stays
    stack.callback(lambda: setattr(s, "__class__", old))


def m_frozen(stack, eng):
    """The gap waited for with a round of another request's waiting too."""
    s = eng.sched
    left_of, real = s.next_call_in, s.pick

    class Again(Exception):
        pass

    def wait(job):
        left = left_of(job)
        if left > 0:
            s.cv.wait(left)
            raise Again
        return left

    def pick():
        while True:
            with contextlib.suppress(Again):
                return real()
    setattr_ctx(stack, s, "next_call_in", wait)
    setattr_ctx(stack, s, "pick", pick)


def m_free_forwards(stack, eng):
    """A prompt read a few tokens a call: its forwards are not counted."""
    s = eng.sched
    real = s.take

    def take(kind, jobs):
        if kind == "raw" and jobs.name == "stbl_rollback":
            for j in s.jobs:
                j.lane.passed -= j.name == "stbl_prefill"
        return real(kind, jobs)
    setattr_ctx(stack, s, "take", take)


def m_any_other(stack, eng):
    s = eng.sched
    setattr_ctx(stack, s, "others_running", lambda lane: any(x is not lane for x in s.lanes))


def m_just_called(stack, eng):
    """Only a request that called the engine within GAP_S counts as reading."""
    import serve_conc
    s = eng.sched
    setattr_ctx(stack, s, "others_running", lambda lane: any(x is not lane and (x.phase in ("round", "between") or any(j.lane is x for j in s.jobs)
                                                             or x.reading and time.monotonic() - x.t_called < serve_conc.GAP_S) for x in s.lanes))


def m_first_come(stack, eng):
    setattr_ctx(stack, eng.sched, "next_prefill", lambda pre: pre[0])


def m_no_limit(stack, eng):
    import serve_conc
    setattr_ctx(stack, serve_conc, "PASSES", 10 ** 9)


def m_no_gap(stack, eng):
    import serve_conc
    setattr_ctx(stack, serve_conc, "GAP_S", 0.0)


def m_whole_between(stack, eng):
    s = eng.sched
    setattr_ctx(stack, s, "others_running", lambda lane: any(x is not lane and (x.phase in ("round", "between") or any(j.lane is x for j in s.jobs))
                                                             for x in s.lanes))


def check_prefill_order(ckpt):
    for name, f in (("short_first", short_first), ("long_goes_on", long_goes_on), ("chunk_rule", chunk_rule),
                    ("between_calls", between_calls), ("calls_together", calls_together), ("ends_unread", ends_unread), ("ends_answered", ends_answered), ("writes_on", writes_on), ("whole_beside", whole_beside), ("slow_start", slow_start),
                    ("picked", picked), ("before_late", before_late), ("counted", counted)):
        say(f"conc.prefill_order.{name}", *f(ckpt))


def check_prefill_order_mutants(ckpt):
    for name, f, patch in (("the prefill that came first goes first", short_first, m_first_come),
                           ("no limit on the chunks that go before an earlier request's", long_goes_on, m_no_limit),
                           ("a long prompt goes on in one call while another request is between two calls", chunk_rule, m_whole_between),
                           ("a long prompt's chunk runs between two calls of another request's prompt", between_calls, m_no_gap),
                           ("a round between every two calls of another request's prompt", calls_together, m_round_each),
                           ("a round's wait counted from an earlier one", calls_together, m_held_stays),
                           ("a request that ends without a prompt read counts for nothing", ends_unread, m_ends_free),
                           ("of those that end, the ones that wrote an answer count for nothing", ends_answered, m_ends_reading),
                           ("others' calls before a chunk passed over PASSES times", ends_unread, m_calls_first),
                           ("the requests that decode wait for the next call of another's prompt", writes_on, m_frozen),
                           ("the forwards of a prompt read a few tokens a call go before a long one without limit", writes_on, m_free_forwards),
                           ("a long prompt in chunks beside a request that needs no engine", whole_beside, m_any_other),
                           ("a long prompt in one call beside a request that prepares its own", slow_start, m_just_called),
                           ("the calls of a request that decodes after a chunk passed over PASSES times", before_late, m_calls_last),
                           ("a new request's calls before it", before_late, m_calls_first),
                           ("a call of no request after it", before_late, m_none_last),
                           ("no request is taken to have read its prompt", counted, m_never_read),
                           ("one that read it a few tokens a call is not", counted, m_few_unread),
                           ("an earlier request that ends without a prompt read counts", counted, m_earlier_too),
                           ("one that ends counts for the first of the long prompts alone", counted, m_first_only),
                           ("an earlier request's chunk counts as a pass", picked, m_all_count),
                           ("of those passed over, the last to come first", picked, m_last_late)):
        ok, detail = f(ckpt, patch)
        caught(f"conc.prefill_order.mutant: {name}", not ok, detail)


def check_give_back(ckpt):
    """test_serve.py's rows of POSTs that hand freed memory back and those that do not, with two slots."""
    eng = make_conc(ckpt, 2)
    srv = Server(eng)
    try:
        ts.give_back_rows(ckpt, eng, srv.httpd, "parallel")
    finally:
        srv.close()
    for k, v in ts.RESULTS.items():
        RESULTS[k] += v


def holders(eng):
    """The conversations with saved memory: a checkpoint, or a state outside the slots."""
    with eng.slk:
        return {sid for sid, s in eng.store.items.items() if s.ckpt is not None or s.state is not None or s.marks}


def budget_after(ckpt, patch=None):
    """Four conversations at once on four slots, each holding its checkpoint until it ends, with a budget of two checkpoints; no request
    after them. Then a budget of one byte: a short request ends while a long one runs; at the end of each its own checkpoint stays."""
    import serve
    keep_log, logs = serve.log, []
    serve.log = lambda m: logs.append(m)
    eng = make_conc(ckpt, 4)
    eng.fake.step_delay = 0.01
    srv = Server(eng)
    ask = lambda sid, n: http(srv.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": f"question {sid}"}],  # noqa: E731
                                                                 "max_tokens": n, "min_tokens": n, "conversation_id": sid})[0]

    def until(f):
        end = time.monotonic() + TIMEOUT
        while not f() and time.monotonic() < end:
            time.sleep(0.005)
        return f()
    try:
        ask("one", 4)
        until(lambda: not eng.active)
        size = eng.store.stored_bytes()
        eng.store.budget = 2 * size
        with contextlib.ExitStack() as stack:
            if patch:
                patch(stack, eng)
            most, codes = [0], []
            T = [threading.Thread(target=lambda k=k: codes.append(ask(f"c{k}", 60))) for k in range(4)]
            for t in T:
                t.start()
            until(lambda: most.append(eng.store.stored_bytes()) or eng.active == 4)
            for t in T:
                while t.is_alive():
                    most.append(eng.store.stored_bytes())
                    t.join(0.005)
            idle = until(lambda: not eng.active)
            left = eng.store.stored_bytes()
            codes.append(ask("next", 4))
            idle = idle and until(lambda: not eng.active)
            eng.store.budget = 1
            t = threading.Thread(target=lambda: codes.append(ask("long", 150)))
            t.start()
            until(lambda: getattr(eng.store.items.get("long"), "ckpt", None) is not None)
            codes.append(ask("short", 4))
            until(lambda: eng.active == 1)
            held = t.is_alive() and holders(eng) == {"long", "short"}
            t.join(TIMEOUT)
            held = held and until(lambda: not eng.active) and holders(eng) == {"long"}
    finally:
        srv.close()
        serve.log = keep_log
    return {"codes": codes, "size": size, "most": max(most), "left": left, "idle": idle, "held": held, "said": [x for x in logs if "past the budget" in x]}


def budget_small(ckpt, sids, patch=None):
    """A budget below one checkpoint: the conversations of sids asked in that order, one request at a time, each on from its last answer.
    alone: after each answer no other conversation has a checkpoint or a saved state; whole: that one has its checkpoint."""
    eng = make_conc(ckpt, 2)
    eng.store.budget = 1
    srv, said = Server(eng), {}
    r = {"codes": [], "hows": [], "alone": [], "whole": []}
    try:
        with contextlib.ExitStack() as stack:
            if patch:
                patch(stack, eng)
            for sid in sids:
                msgs = said.setdefault(sid, [])
                msgs.append({"role": "user", "content": "and then?" if msgs else f"question {sid}: " + "a long story " * 8})
                code, b = http(srv.port, "/v1/chat/completions", {"messages": msgs, "max_tokens": 8, "min_tokens": 8, "conversation_id": sid})
                j = json.loads(b)
                msgs.append(j["choices"][0]["message"])
                end = time.monotonic() + TIMEOUT
                while eng.active and time.monotonic() < end:
                    time.sleep(0.002)
                r["codes"].append(code)
                r["hows"].append((j["stbl"]["how"], j["usage"]["prompt_tokens"] - j["stbl"]["cached_tokens"]))
                r["alone"].append(holders(eng) <= {sid})
                r["whole"].append(getattr(eng.store.items.get(sid), "ckpt", None) is not None)
    finally:
        srv.close()
    return r


def budget_idle(ckpt, event):
    """A budget below one checkpoint, conversation a answered and idle; then event(post), post(path, body) -> the status. The words read
    of a's next prompt, and all of them."""
    eng = make_conc(ckpt, 2)
    eng.store.budget = 1
    srv = Server(eng)

    def post(path, body):
        code, b = http(srv.port, path, body)
        end = time.monotonic() + TIMEOUT
        while eng.active and time.monotonic() < end:
            time.sleep(0.002)
        return code, json.loads(b)
    msgs = [{"role": "user", "content": "question a: " + "a long story " * 30}]
    ask = lambda: post("/v1/chat/completions", {"messages": msgs, "max_tokens": 8, "min_tokens": 8, "conversation_id": "a"})[1]  # noqa: E731
    try:
        msgs += [ask()["choices"][0]["message"], {"role": "user", "content": "and then?"}]
        code = event(lambda path, body: post(path, body)[0])
        j = ask()
        return code, j["usage"]["prompt_tokens"] - j["stbl"]["cached_tokens"], j["usage"]["prompt_tokens"]
    finally:
        srv.close()


def budget_memory(ckpt):
    """Five conversations in turn on four slots, a budget of one and a half checkpoints: (the budget, the saved bytes reported, the bytes
    of the saved states still alive)."""
    import gc
    import weakref
    eng, live = make_conc(ckpt, 4), []
    real = eng.save_state

    def save(sess=None):
        b = real(sess)
        live.append((weakref.ref(b), b.nbytes))
        return b
    eng.save_state = save
    srv = Server(eng)
    try:
        for sid in "abcde":
            http(srv.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": f"question {sid}"}], "max_tokens": 8, "conversation_id": sid})
            end = time.monotonic() + TIMEOUT
            while eng.active and time.monotonic() < end:
                time.sleep(0.002)
            if sid == "a":
                eng.store.budget = int(eng.store.stored_bytes() * 1.5)
        gc.collect()
        return eng.store.budget, eng.store.stored_bytes(), sum(n for b, n in live if b() is not None)
    finally:
        srv.close()


def budget_new(ckpt):
    """A trim of everything no request holds, from another thread, between a new conversation's start and its slot: whether the store has
    the conversation once it is answered."""
    eng = make_conc(ckpt, 2)
    eng.store.budget = -1
    real = eng.switch_to

    def switch_to(sess, at_checkpoint=False):
        t = threading.Thread(target=eng.trim)
        t.start()
        t.join(TIMEOUT)
        return real(sess, at_checkpoint)
    eng.switch_to = switch_to
    srv = Server(eng)
    try:
        code, _ = http(srv.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "conversation_id": "n"})
        return code, "n" in eng.store.items
    finally:
        srv.close()


def budget_pair(ckpt, rounds=4):
    """A budget below one checkpoint, two conversations asked at the same time, round after round: [(words read, words of the prompt)]
    from the second round on."""
    eng = make_conc(ckpt, 2)
    eng.store.budget = 1
    eng.fake.step_delay = 0.005
    srv, said, rows = Server(eng), {"a": [], "b": []}, []
    try:
        for k in range(rounds):
            gate = threading.Barrier(2)

            def one(sid, n):
                m = said[sid]
                m.append({"role": "user", "content": "and then?" if m else f"question {sid}: " + "a long story " * 30})
                gate.wait()
                j = json.loads(http(srv.port, "/v1/chat/completions", {"messages": m, "max_tokens": n, "min_tokens": n, "conversation_id": sid})[1])
                m.append(j["choices"][0]["message"])
                if k:
                    rows.append((j["usage"]["prompt_tokens"] - j["stbl"]["cached_tokens"], j["usage"]["prompt_tokens"]))
            T = [threading.Thread(target=one, args=x) for x in (("a", 40), ("b", 50))]
            for t in T:
                t.start()
            for t in T:
                t.join(TIMEOUT)
            end = time.monotonic() + TIMEOUT
            while eng.active and time.monotonic() < end:
                time.sleep(0.002)
    finally:
        srv.close()
    return rows


def budget_from_checkpoint(ckpt, patch=None, rounds=4):
    """A budget below one checkpoint and a history without the thoughts, so that a next prompt goes on from the checkpoint alone: two long
    conversations a and b, b asked while a runs and answered last, round after round. The prompts read again from their start, the first
    round apart: one of the two each round (the budget holds no two checkpoints)."""
    eng = make_conc(ckpt, 2)
    eng.store.budget = 1
    eng.fake.step_delay = 0.005
    srv, said, again = Server(eng), {"a": [], "b": []}, []

    def one(sid, n, k):
        m = said[sid]
        m.append({"role": "user", "content": "and then?" if m else f"question {sid}: " + "a long story " * 30})
        j = json.loads(http(srv.port, "/v1/chat/completions", {"messages": m, "max_tokens": n, "min_tokens": n, "conversation_id": sid,
                                                               "thinking_mode": "thinking"})[1])
        m.append({"role": "assistant", "content": "an answer"})
        if k and j["usage"]["prompt_tokens"] - j["stbl"]["cached_tokens"] > j["usage"]["prompt_tokens"] / 2:
            again.append(f"{sid}{k}")
    stack = contextlib.ExitStack()
    if patch:
        patch(stack, eng)
    try:
        for k in range(rounds):
            T = [threading.Thread(target=one, args=(sid, n, k)) for sid, n in (("a", 60), ("b", 120))]  # b: answered last
            T[0].start()
            end = time.monotonic() + TIMEOUT
            while not (eng.active and getattr(eng.store.items.get("a"), "lane", None) is not None) and time.monotonic() < end:
                time.sleep(0.001)
            time.sleep(0.05)  # (a decodes)
            T[1].start()
            for t in T:
                t.join(TIMEOUT)
            while eng.active and time.monotonic() < end:
                time.sleep(0.002)
    finally:
        stack.close()
        srv.close()
    return again


def budget_cut_in(ckpt, leaves=False, patch=None):
    """A budget of one byte, an idle conversation; a long prompt is being read when a short one cuts in and ends: the idle one's checkpoint
    goes, the short one's own stays, the long one reads on. Then the long one ends (leaves: its client goes while it is read): no saved
    memory but its own; every conversation is still there, the short one in its slot. (ok, detail)."""
    import serve
    import serve_conc
    model = ts.Model()
    model.bias[0] = -50.0  # no end token
    ask = lambda t: {"messages": [{"role": "user", "content": t}], "max_tokens": 8, "temperature": 0, "stream": True}  # noqa: E731
    long = ask(" ".join(f"line {i}: the keeper logs the weather at dawn." for i in range(200)))
    keep_log, serve.log, stack = serve.log, lambda m: None, contextlib.ExitStack()
    try:
        alone = ts.make_engine(ckpt, model=model, ctx=16384).chat(long, "long", None, True, lambda: True)[0]
        eng = make_conc(ckpt, 3, model=model, ctx=16384)
        if patch:
            patch(stack, eng)
        eng.store.budget, eng.fake.prefill_delay = 1, 0.03
        if leaves:  # the long prompt in pieces: its client is asked for between them
            eng.fake.leaf_every, eng.chunk_s = 2, 1e-9
        gone, got, st = threading.Event(), {}, {}

        def go(k, req):
            try:
                with eng.exclusive():
                    got[k], st[k] = eng.chat(req, k, None, True, lambda: k != "long" or not gone.is_set())
            except Exception as e:  # noqa: BLE001
                got[k] = repr(e)
        go("idle", ask("the first question"))
        before, other = holders(eng), serve_conc.Lane(99, time.time())
        other.reading, other.phase = False, "between"
        eng.sched.join(other)  # another request decodes: the long prompt goes in chunks
        t = threading.Thread(target=go, args=("long", long), daemon=True)
        t.start()
        end = time.time() + 10
        while sum(e[0] == "prefill" and e[2] == eng.sched.chunk for e in list(eng.events)) < 3 and time.time() < end:
            time.sleep(0.001)
        go("short", ask("a question"))
        reading, middle = "long" not in got and eng.lane() is None and eng.active == 1, holders(eng)
        if leaves:
            gone.set()
        t.join(TIMEOUT)
        after, there, dropped = holders(eng), set(eng.store.items), eng.counters["dropped"]
        left = [s.sid for s in eng.store.items.values() if getattr(s, "lane", None) is not None] + list(eng.sid_owner)
        slot = getattr(eng.store.items.get("short"), "slot", None)
    finally:
        stack.close()
        serve.log = keep_log
    own = set() if leaves else {"long"}  # (one that leaves while it is read has no checkpoint yet)
    whole = "prefill_stopped" in st.get("long", {}) if leaves else got.get("long") == alone
    ok = (before == {"idle"} and reading and middle == {"short"} and after == own and there == {"idle", "long", "short"} and dropped == 0
          and not left and slot is not None and whole)
    return ok, (f"saved memory of {before}, after the short one {middle} (the long one still read: {reading}), at the end {after}; conversations "
                f"{sorted(there)}, dropped {dropped}, still held {left}; {'stopped while read' if leaves else 'the long answer as alone'}: {whole}")


def budget_kept(ckpt, in_slot):
    """What a trim leaves of the conversation answered last, three message checkpoints and a checkpoint of 100 bytes each, the least recently
    used of two: (its message checkpoints, whether it has its checkpoint) with a budget of 450 bytes, then of one."""
    import serve
    eng, r = make_conc(ckpt, 2), []
    for sid in "ab":
        s = eng.store.put(serve.Session(sid))
        s.slot, s.ckpt, s.ckpt_ids = None, np.zeros(100, np.uint8), array("i", [1])
    a = eng.store.items["a"]
    a.marks = [(array("i", [k]), np.zeros(100, np.uint8), []) for k in range(3)]
    a.slot, eng.answered_sid = 0 if in_slot else None, "a"
    for eng.store.budget in (450, 1):
        eng.trim()
        r.append((len(a.marks), eng.store.items.get("a") is a and a.ckpt is not None))
    return r


def check_budget_after(ckpt):
    ok = lambda r: r["codes"] == [200] * 7 and r["idle"] and r["most"] > 2 * r["size"] and 0 < r["left"] <= 2 * r["size"] and r["held"]  # noqa: E731
    r = budget_after(ckpt)
    say("conc.budget_after_the_last_request", ok(r) and not r["said"], str(r))

    def off(fn):  # eng.trim replaced where no request is asking: at a request's end
        def patch(stack, eng):
            real = eng.trim
            setattr_ctx(stack, eng, "trim", lambda keep=None: real(keep) if eng.lane() is not None else fn())
        return patch

    def broken():
        raise RuntimeError("the trim failed")
    r = budget_after(ckpt, off(broken))
    say("conc.budget_trim_fails", r["codes"] == [200] * 7 and r["idle"] and len(r["said"]) >= 7, f"every slot given back, said {len(r['said'])} times")
    r = budget_after(ckpt, off(lambda: None))
    caught("conc.mutant: nothing dropped at a request's end", not ok(r), str(r))

    def none_kept(stack, eng):
        real = eng.store.trim
        setattr_ctx(stack, eng.store, "trim", lambda keep: real(None))
    for name, sids in (("one_long_conversation", "aaa"), ("two_long_conversations", "abab")):
        fine = lambda r: r["codes"] == [200] * len(sids) and all(r["alone"]) and all(r["whole"])  # noqa: E731
        r = budget_small(ckpt, sids)
        say(f"conc.budget_{name}", fine(r) and (sids != "aaa" or all(h == "resumed" and n < 60 for h, n in r["hows"][1:])), str(r))
        r = budget_small(ckpt, sids, none_kept)
        caught(f"conc.mutant: {name}: the conversation just answered is dropped", not fine(r), str(r))

    user = lambda text: [{"role": "user", "content": text}]  # noqa: E731
    image = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]
    chat = "/v1/chat/completions"
    for name, want, path, body in (("bad_parameter", 400, chat, {"messages": user("x"), "temperature": -1}),
                                   ("prompt_too_long", 400, chat, {"messages": user("word " * 9000)}),
                                   ("its_own_bad_request", 400, chat, {"messages": image, "conversation_id": "a"}),
                                   ("drop_of_no_conversation", None, "/v1/stbl/drop", {"conversation_id": "zz"})):
        code, read, n = budget_idle(ckpt, lambda post: post(path, body))  # noqa: B023
        say(f"conc.budget_idle_conversation_after_{name}", (code == want or want is None and code < 500) and read < n / 2, f"{code}; read {read} of {n}")
    budget, told, real = budget_memory(ckpt)
    say("conc.budget_is_of_the_memory_held", 0 < told <= budget and real == told, f"budget {budget}, reported {told}, held {real}")
    r = budget_kept(ckpt, True)
    say("conc.budget_answered_last_loses_the_earliest_first", r == [(2, True), (0, True)], str(r))
    r = budget_kept(ckpt, False)
    say("conc.budget_answered_last_out_of_its_slot", r[1] == (0, False), str(r))
    r = budget_new(ckpt)
    say("conc.budget_new_conversation_not_dropped", r == (200, True), str(r))
    rows = budget_pair(ckpt)
    say("conc.budget_two_long_conversations_at_once", len(rows) == 6 and all(a < b / 2 for a, b in rows), str(rows))
    again = budget_from_checkpoint(ckpt)
    say("conc.budget_two_conversations_from_their_checkpoints", len(again) <= 3, f"read again from the start: {again}")

    def own_only(stack, eng):  # a trim that names no session keeps none
        setattr_ctx(stack, eng, "trim", lambda keep=None: eng.store.trim(keep))
    again = budget_from_checkpoint(ckpt, own_only)
    caught("conc.mutant: a new request drops the checkpoint of the conversation answered last", len(again) > 3, f"read again from the start: {again}")
    say("conc.budget_short_prompt_cuts_in", *budget_cut_in(ckpt))
    say("conc.budget_long_prompt_left", *budget_cut_in(ckpt, leaves=True))
    ok, detail = budget_cut_in(ckpt, patch=off(lambda: None))
    caught("conc.mutant: nothing dropped when a short prompt that cut in ends", not ok, detail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.expanduser(os.environ.get("STBL_QWEN", os.path.join(HERE, "testdata", "Qwen3.8-Flash-Next"))))
    ap.add_argument("--only", default="", help="the groups to run, as in a,b (a also runs every a.*)")
    ap.add_argument("--list", action="store_true", help="print the names of the groups")
    a = ap.parse_args()
    c, refs = a.ckpt, {}
    groups = {"same": lambda: check_same_as_alone(c, refs), "queue": lambda: (check_queue_and_errors(c), check_disconnect(c)),
              "give_back": lambda: check_give_back(c), "prefill_order.checks": lambda: check_prefill_order(c),
              "prefill_order.mutants": lambda: check_prefill_order_mutants(c), "time_parts": lambda: check_time_parts(c),
              "budget": lambda: check_budget_after(c), "race": lambda: check_race(c), "nodraft": lambda: check_nodraft(c),
              "calls": lambda: check_calls(c), "state_fails": lambda: check_state_fails(c), "switch_fails": lambda: check_switch_fails(c),
              "features.checks": lambda: check_features(c), "features.mutants": lambda: check_feature_mutants(c),
              **{f"mutants.{k}": lambda k=k: check_mutants(c, refs, part(MUTANTS.items(), k, 4)) for k in range(1, 5)}}
    if a.list:
        return print("\n".join(groups))
    only = {n: [g for g in groups if f"{g}.".startswith(f"{n}.")] for n in a.only.split(",")} if a.only else {"": groups}
    if unknown := [n for n, runs in only.items() if not runs]:
        ap.error(f"--only: no group {', '.join(map(repr, unknown))} (--list names them)")
    os.environ["STBL_OFFICIAL"] = a.ckpt
    t0 = time.time()
    for g, check in groups.items():
        if any(g in runs for runs in only.values()):
            check()
    print(f"{RESULTS['fail']} failed, {RESULTS['uncaught']} counter-examples not caught ({time.time() - t0:.0f} s)")
    sys.exit(1 if RESULTS["fail"] or RESULTS["uncaught"] else 0)


if __name__ == "__main__":
    main()
