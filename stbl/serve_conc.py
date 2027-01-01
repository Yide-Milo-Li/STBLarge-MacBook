"""serve.py --parallel N (N > 1): several requests at once on one loaded model, over the engine's sequence slots (stbl.h stbl_conc_*).

Each request runs serve.py's own code in its HTTP thread (the chat encoding, its session, checkpoint, Choice and sampler, stop strings,
repetition stop, context shift, response_format, thinking budget, lenient knob, logprobs: all the request's own objects, as with one
request at a time). Its calls into the library go to one scheduler thread, which owns the engine: it binds the request's slot, then
makes the call. Every slot's logits are bit for bit those of its own forward (core/conc.cu), a prefill split in chunks is bit for bit
the whole one, so a request's tokens are those it gets alone (greedy; sampled with a seed alike: the noise is keyed by the position).

The scheduler:
  - a request is admitted when a slot is free (first come, first served; --max-queue N: a 503 past N waiting, by default none);
    its session takes the idle slot it lives in, else an empty one, else the least recently used one (whose session is saved to
    host memory first, as serve.py saves an idle session);
  - a decode round is atomic: from a request's draft to its rollback no other request's call runs (the leaf's one-round state and
    the early n-gram reads are the engine's, not a slot's);
  - several requests at a round's start: a batched round (stbl_conc_draft for each, at most its share of the 8 columns; one
    stbl_conc_step; stbl_conc_rollback for each) or one request's single round, the one that has waited longest. Which: the measured
    tokens per second of batched rounds of R requests against single rounds (each a moving mean, a choice not measured yet tried
    first, the losing one measured again after 4, 8, 16 ... rounds). A batched round has no leaf. What a member reads after the forward
    (stbl_sample_gpu, stbl_top1, stbl_logit_at: sampling on the GPU, the lenient knob) is read from its own columns (stbl_conc_sample_gpu
    / _top1 / _logit_at), and no member's rollback runs before every member has read; with a library before those, or on a model whose
    output head is read from the drive by rows (GLM-5.3-Flash), such rounds run single;
  - prefills go in chunks of `chunk` tokens while another request needs the engine: one that decodes, has a call waiting, or is
    reading its prompt (not one that waits for a conversation another request holds, nor one whose answer is written). They take
    turns with the rounds of those that decode. Else in one call (a request that arrives during that call waits for its end);
  - of the prefills waiting, the one with the fewest tokens left goes first (SGLang's shortest-prefill-first), so a short prompt
    does not wait for the rest of a long one. A later request's chunks go before an earlier one's at most PASSES times in a row:
    then the earliest request passed over so often has its chunk, before a new request's calls too. A request that ends
    without a prompt read (a state saved or erased, a prompt all in the cache) counts as such a chunk. A request reads its prompt in
    several calls (the session's state, the history, the generation prompt), a moment apart: another's chunk waits up to GAP_S for
    the next of them. The rounds of
    those that decode go on meanwhile, but not between every two of the calls, which would hold up every prompt still to be read: a
    round starts when BRIEF_S has gone by without the next one, or GAP_S in all. A prompt read a few tokens a call (echo with
    logprobs): each such forward counts as a chunk before every prefill waiting, and a round follows it at once;
  - a request whose call finds the engine free and no other request decoding (or that is in its own single round) makes the call
    from its own thread, under the scheduler's lock: no hand-over to the scheduler thread. A prefill: only when no other needs the engine.
Statistics: the response's stbl.conc and the log line (slot, seconds queued, first token, rounds single / batched and their tokens).
"""

import ctypes
import hashlib
import threading
import time
from array import array
from collections import deque
from contextlib import contextmanager, nullcontext

import numpy as np

import model_registry
from run import VerifyCost

PASSES = 4  # the chunks of later requests (and those that end without one) that go before an earlier request's next one, at most
GAP_S = 0.02  # the time a request has between two calls of its prompt before another's chunk runs, seconds
BRIEF_S = 0.002  # the part of it in which no round starts either
ROUND_START = ("stbl_draft_auto", "stbl_draft")
# the model types whose recipe has sequence slots: Qwen3.8-Flash-Next (both checkpoints; the BF16 one's experts read from the drive),
# Qwen4-35B-A3B, GLM-5.3-Flash and Hy4-flash (their experts read from the drive)
SLOTS_MODELS = ("qwen4_exp", "qwen4_moe", "glm5_next", "hy_v4_flash")
# the next step for each of the engine's refusals of sequence slots (stbl_conc_open), by a piece of its text
REFUSAL_NEXT = (("MiB and 1 GiB to spare", "lower N, or --ctx (each slot holds --ctx positions)"),
                ("not with STBL_TIMING", "unset those variables"),
                ("every expert in the cache", "the expert cache must hold every expert: lower --reserve or --ctx"),
                ("(STBL_SPEC_PF)", "unset STBL_SPEC_PF"),
                ("(STBL_LENS)", "unset STBL_LENS"))
NO_ERR = ("stbl_error", "stbl_pos", "stbl_vocab", "stbl_draft_leaf", "stbl_conc_seq_pos", "stbl_conc_seq_ctx", "stbl_conc_bound",
          "stbl_conc_slots", "stbl_cache_free_slots", "stbl_state_size", "stbl_stats", "stbl_cache_keys")


class Lane:
    """An admitted request: its slot, the sessions and conversation ids it holds, its rounds."""

    def __init__(self, no, t_arrive):
        self.no, self.t_arrive, self.queue_s = no, t_arrive, 0.0
        self.wait_s = 0.0  # seconds waited for other requests: at its calls outside rounds and prefills (a state saved, ...), for scv
        self.slot, self.sessions, self.sids = None, set(), set()
        self.batchable, self.phase, self.t_between, self.gap, self.last_round = False, "other", 0.0, None, 0.0
        self.passed = 0  # the prefill chunks of later requests since its own last one, its prefill waiting
        self.reading, self.t_called = True, time.monotonic()  # a turn's prompt, until its first round; the end of its last call
        self.read = False  # whether it has read a prompt, or some of one
        self.forward = False  # its last call was one of a few tokens' forward
        self.waits = False  # for a conversation another request holds
        self.err, self.gone, self.stopped = b"", False, None
        self.st = {"single_rounds": 0, "single_tokens": 0, "batch_rounds": 0, "batch_tokens": 0, "batch_sizes": {}}


class Job:
    __slots__ = ("lane", "name", "fn", "args", "done", "res", "exc", "t", "off")

    def __init__(self, lane, name, fn, args):
        self.lane, self.name, self.fn, self.args, self.done = lane, name, fn, args, threading.Event()
        self.res, self.exc, self.t, self.off = None, None, time.time(), 0


class Round:
    def __init__(self, kind, lanes):
        self.kind, self.lanes, self.t0 = kind, list(lanes), time.time()
        self.stepped, self.rolled, self.keep = set(), set(), 0


class Rate:
    """A moving mean of tokens kept and seconds per round (their ratio: tokens per second)."""

    def __init__(self):
        self.tok, self.sec, self.n = 0.0, 0.0, 0

    def add(self, tok, sec, w=0.1):
        self.n += 1
        a = 1.0 if self.n == 1 else w
        self.tok, self.sec = self.tok + a * (tok - self.tok), self.sec + a * (sec - self.sec)

    def rate(self):
        return self.tok / self.sec if self.sec > 0 else 0.0


class Sched:
    """The scheduler thread (module docstring). call() is what a request's thread does in place of a library call."""

    def __init__(self, raw, m, c, slots, chunk=512, max_r=4, cols=8, log=None):
        self.raw, self.m, self.c, self.nslots, self.chunk, self.max_r, self.cols = raw, m, c, slots, chunk, max_r, cols
        self.cv = threading.Condition()
        self.jobs, self.lanes, self.round, self.last_kind = [], set(), None, "prefill"
        self.t_held = None  # since when a round has waited for the next call of another request's prompt
        self.cost = {}                  # R -> VerifyCost of the batched forwards of R requests
        self.rates = {1: Rate()}        # 1: single rounds; R: batched rounds of R requests
        self.probe = {}                 # R -> [rounds since the losing choice was measured, the rounds before measuring it again]
        self.events = log               # tests: a list the scheduler appends its rounds, chunks and calls to
        self.vocab = raw.stbl_vocab(m)
        # a member's reads after a batched forward, from its own columns (a library before them: such rounds run single)
        self.rows = {}
        for name, conc in (("stbl_top1", "stbl_conc_top1"), ("stbl_logit_at", "stbl_conc_logit_at"), ("stbl_sample_gpu", "stbl_conc_sample_gpu")):
            try:
                self.rows[name] = getattr(raw, conc)
            except AttributeError:
                self.rows = {}
                break
        # a model whose output head is read from the drive by rows (GLM-5.3-Flash: stbl_conc_sample_gpu's -2): its members cannot read
        # their own columns either, such rounds run single (in turn with the batched ones)
        if self.rows and self.rows["stbl_sample_gpu"](c, 0, 0, None, 0, 0, 1.0, 0, None, None, None, None, None) == -2:
            self.rows = {}
        self.busy = self.running = False  # a request's thread making its call itself / the scheduler thread making one
        self.thread = threading.Thread(target=self.loop, name="stbl-scheduler", daemon=True)
        self.thread.start()

    # ---- a request's side
    def call(self, lane, name, fn, args):
        if threading.current_thread() is self.thread:
            return fn(*args)
        if name == "stbl_error" and lane is not None and lane.err:
            return lane.err
        job = Job(lane, name, fn, args)
        with self.cv:
            if lane is not None and name in ROUND_START and lane.phase == "between":
                g = job.t - lane.t_between
                lane.gap = g if lane.gap is None else lane.gap + 0.2 * (g - lane.gap)
            if lane is not None and name in ROUND_START:
                lane.reading = False
            if lane is not None and name not in ROUND_START and not (self.round and lane in self.round.lanes and lane not in self.round.rolled):
                lane.phase = "other"
                lane.read = lane.read or name in ("stbl_prefill", "stbl_step_n")
            kind = self.direct(lane, name)
            if kind:
                self.busy = True
            else:
                self.jobs.append(job)
                self.cv.notify_all()
        if kind:  # the engine is this thread's for the call: made here, as the scheduler thread would make it
            try:
                self.run(kind, job)
            except BaseException as e:  # noqa: BLE001
                if not job.done.is_set():
                    self.finish(job, exc=RuntimeError(f"stbl: scheduler: {e!r}"))
            finally:
                with self.cv:
                    self.busy = False
                    self.cv.notify_all()
        job.done.wait()
        if job.exc is not None:
            raise job.exc
        return job.res

    def direct(self, lane, name):
        """(under cv) The kind of unit the call is when the request's thread may make it itself, else None: nothing queued or running,
        and either the request is in its own single round, or no round is open and no other request is between or in rounds (a round
        it starts could not be batched) and, for a prefill, no other request needs the engine (it goes in one call)."""
        if lane is None or self.busy or self.running or self.jobs:
            return None
        rd = self.round
        if rd is not None:
            return "raw" if rd.kind == "single" and lane in rd.lanes else None
        if any(x is not lane and x.phase in ("between", "round") for x in self.lanes):
            return None
        if name == "stbl_prefill":
            return None if self.others_running(lane) else "prefill"
        return "single" if name in ROUND_START else "raw"

    def join(self, lane):
        with self.cv:
            self.lanes.add(lane)

    def release(self, lane):
        """The request is over: its jobs (none, unless it failed half way) dropped, it leaves the round it is in."""
        with self.cv:
            lane.gone = True
            self.lanes.discard(lane)
            for j in [j for j in self.jobs if j.lane is lane]:
                self.jobs.remove(j)
                self.finish(j, exc=RuntimeError("stbl: the request ended"))
            for j in [] if lane.read else self.jobs:
                if j.name == "stbl_prefill" and j.lane.no < lane.no:
                    j.lane.passed += 1
            rd = self.round
            if rd is not None and lane in rd.lanes:
                rd.lanes.remove(lane)
                if not rd.lanes or (rd.kind == "single"):
                    self.round = None
                elif rd.kind == "batch" and all(x in rd.rolled for x in rd.lanes):
                    self.end_round()
            self.cv.notify_all()

    # ---- the scheduler's side
    def finish(self, job, res=None, exc=None):
        job.res, job.exc = res, exc
        if job.lane is not None:
            job.lane.t_called, job.lane.forward = time.monotonic(), job.name in ("stbl_step_n", "stbl_rollback")
        job.done.set()

    def loop(self):
        while True:
            with self.cv:
                work = self.pick()
                self.running = True
            try:
                self.run(*work)
            except BaseException as e:  # noqa: BLE001  (a fault here fails the jobs in hand, it does not hang them)
                for j in work[1] if isinstance(work[1], list) else [work[1]]:
                    if not j.done.is_set():
                        if j in self.jobs:
                            with self.cv:
                                self.jobs.remove(j)
                        self.finish(j, exc=RuntimeError(f"stbl: scheduler: {e!r}"))
            finally:
                with self.cv:
                    self.running = False
                    self.cv.notify_all()

    def take(self, kind, jobs):
        for j in jobs if isinstance(jobs, list) else [jobs]:
            self.jobs.remove(j)
        return kind, jobs

    def pick(self):
        """The next unit of work (under cv): ("raw", job), ("member", job), ("bstep", jobs), ("single", job), ("batch", jobs),
        ("prefill", job)."""
        while True:
            if self.busy:  # a request's thread has the engine for a call
                self.cv.wait()
                continue
            rd = self.round
            if rd is not None:  # (a member that has rolled back waits for the round's end with its next call)
                mine = [j for j in self.jobs if j.lane in rd.lanes and j.lane not in rd.rolled]
                if rd.kind == "single":
                    if mine:
                        return self.take("raw", mine[0])
                else:
                    other = [j for j in mine if j.name not in ("stbl_step_n", "stbl_rollback_path")]
                    if other:
                        return self.take("member", other[0])
                    want = [x for x in rd.lanes if x not in rd.stepped]
                    steps = [next((j for j in mine if j.lane is x), None) for x in want]
                    if want and all(steps):
                        return self.take("bstep", steps)
                    rb = self.rollback_ready(rd, mine, want)
                    if rb is not None:
                        return self.take("member", rb)
                self.cv.wait()
                continue
            misc = [j for j in self.jobs if j.name not in ROUND_START and j.name != "stbl_prefill"]
            pre = [j for j in self.jobs if j.name == "stbl_prefill"]
            if any(j.lane.passed >= PASSES for j in pre):
                misc = [j for j in misc if self.before_late(j)]
            if misc:
                if misc[0].name == "stbl_rollback":  # (the end of such a forward)
                    for j in pre:
                        j.lane.passed += 1
                return self.take("raw", misc[0])
            starts = [j for j in self.jobs if j.name in ROUND_START]
            if pre and (not starts or self.last_kind == "round"):
                job = self.next_prefill(pre)
                left = self.next_call_in(job)
                if left <= 0:
                    self.last_kind, self.t_held = "prefill", None
                    for j in pre:
                        if j is job:
                            j.lane.passed = 0
                        elif j.lane.no < job.lane.no:
                            j.lane.passed += 1
                    return "prefill", job  # stays queued until its last chunk
                if not starts:
                    self.t_held = None
                    self.cv.wait(left)
                    continue
                now = time.monotonic()
                brief = self.last_call(job, small=True) + BRIEF_S - now
                self.t_held = self.t_held or now
                if brief > 0 and now - self.t_held < GAP_S:
                    self.cv.wait(brief)
                    continue
            if not starts:
                self.cv.wait()
                continue
            d = self.decide(starts)
            if d[0] == "wait":
                self.cv.wait(d[1])
                continue
            self.last_kind, self.t_held = "round", None
            return self.take(*d)

    @staticmethod
    def before_late(job):
        """Whether the call goes before a chunk passed over PASSES times: those of the requests that have read some of their prompts do
        (few, up to their next chunk or round), but not a next forward of a few tokens."""
        return job.lane is None or job.lane.read and job.name != "stbl_step_n"

    @staticmethod
    def next_prefill(pre):
        """The prefill whose chunk goes next (module docstring): the fewest tokens left, the earlier request between equals; the
        earliest of those passed over PASSES times before it."""
        late = [j for j in pre if j.lane.passed >= PASSES]
        return min(late, key=lambda j: j.lane.no) if late else min(pre, key=lambda j: (j.args[2] - j.off, j.lane.no))

    def next_call_in(self, job):
        """(under cv) The seconds the chunk of `job` waits for another request's next call of its prompt (GAP_S); a request passed over
        PASSES times does not wait."""
        if job.lane.passed >= PASSES:
            return 0
        return self.last_call(job) + GAP_S - time.monotonic()

    def last_call(self, job, small=False):
        """(under cv) When the last call ended of the other requests that read their prompts and have none waiting; small: of those whose
        last one was not a forward of a few tokens."""
        return max((x.t_called for x in self.lanes if x is not job.lane and x.reading and not (small and x.forward)
                    and all(j.lane is not x for j in self.jobs)), default=0)

    @staticmethod
    def rollback_ready(rd, mine, want):
        """A batched round's next rollback: only once every member has stepped and has its rollback waiting (each member's rollback
        comes after its reads of the forward, which another member's rollback could overwrite)."""
        left = [x for x in rd.lanes if x not in rd.rolled]
        rbs = [next((j for j in mine if j.lane is x and j.name == "stbl_rollback_path"), None) for x in left]
        return rbs[0] if not want and left and all(rbs) else None

    def prefer_batch(self, R, count=False):
        """Batched rounds of R requests over single rounds: the measured tokens per second; a choice not measured yet first; the
        losing choice measured again after 4, 8, 16, ... decisions (count: this decision is taken)."""
        b, s = self.rates.get(R), self.rates[1]
        if b is None or b.n == 0:
            return True
        if s.n == 0:
            return False
        win = b.rate() >= s.rate()
        p = self.probe.setdefault(R, [0, 4, win])
        if win != p[2]:  # the other one won its probe: from the start again
            p[:] = [0, 4, win]
        probe = p[0] + 1 >= p[1]
        if count:
            p[0] = 0 if probe else p[0] + 1
            p[1] = p[1] * 2 if probe else p[1]
        return win != probe

    def decide(self, starts):
        ready = [j for j in starts if j.lane.batchable and j.name == "stbl_draft_auto"]
        late = [x for x in self.lanes if x.batchable and x.phase == "between" and not x.gone and all(j.lane is not x for j in starts)]
        n = min(len(ready) + len(late), self.max_r)
        if n >= 2 and self.prefer_batch(n):
            if late and len(ready) < self.max_r:  # the others between their rounds: wait for them as long as their gaps have been
                limit = max(2 * (x.gap if x.gap is not None else 0.002) for x in late)
                left = min(x.t_between for x in late) + limit - time.time()
                if left > 0:
                    return "wait", left
            n = min(len(ready), self.max_r)
            if n >= 2 and self.prefer_batch(n, count=True):
                members = sorted(ready, key=lambda j: j.lane.last_round)[:self.max_r]
                key = min(j.lane.last_round for j in members)
                single = [j for j in starts if j not in members and j.lane.last_round < key]
                if not single:
                    return "batch", members
                return "single", min(single, key=lambda j: j.lane.last_round)
        elif n >= 2:
            self.prefer_batch(n, count=True)
        return "single", min(starts, key=lambda j: j.lane.last_round)

    def bind(self, job):
        lane = job.lane
        if lane is not None and lane.slot is not None:
            if self.raw.stbl_conc_bind(self.c, lane.slot) < 0:
                raise RuntimeError(f"stbl: {self.raw.stbl_error(self.m).decode()}")

    def call_raw(self, job, fn=None, args=None):
        self.bind(job)
        r = (fn or job.fn)(*(job.args if args is None else args))
        if self.events is not None:
            self.events.append(("call", job.name, job.lane.no if job.lane else None, job.lane.slot if job.lane else None, r))
        if isinstance(r, int) and not isinstance(r, bool) and r < 0 and job.name not in NO_ERR and job.lane is not None:
            job.lane.err = self.raw.stbl_error(self.m)
        return r

    def run(self, kind, work):
        getattr(self, "run_" + kind)(work)

    def run_raw(self, job):
        if job.lane is not None:
            job.lane.wait_s += time.time() - job.t
        r = self.call_raw(job)
        rd = self.round
        if rd is not None and rd.kind == "single" and job.lane in rd.lanes and job.name == "stbl_rollback_path":
            rd.keep += job.args[1] if r == 0 else 0
            with self.cv:
                self.end_round()
        self.finish(job, r)

    def run_single(self, job):
        lane = job.lane
        with self.cv:
            self.round = Round("single", [lane])
            lane.phase = "round"
        if self.events is not None:
            self.events.append(("single", lane.slot))
        self.finish(job, self.call_raw(job))

    def run_batch(self, jobs):
        R = len(jobs)
        lanes = [j.lane for j in jobs]
        with self.cv:
            self.round = rd = Round("batch", lanes)
            for x in lanes:
                x.phase = "round"
        a, s = self.cost.setdefault(R, VerifyCost()).fit()
        rem = self.cols - R
        for i, job in enumerate(jobs):
            _, token, d, conf, _, _, draft_s = job.args
            cap = -(-rem // (R - i))
            n_d = self.raw.stbl_conc_draft(self.c, job.lane.slot, token, cap, d, conf, a / R, s, draft_s)
            if n_d < 0:
                job.lane.err = self.raw.stbl_error(self.m)
                with self.cv:
                    rd.lanes.remove(job.lane)
                    job.lane.phase = "other"
            else:
                rem -= n_d
            self.finish(job, n_d)
        with self.cv:
            if not rd.lanes:
                self.round = None

    def run_member(self, job):
        rd, lane = self.round, job.lane
        if job.name == "stbl_draft_leaf":  # no leaf in a batched round
            return self.finish(job, 0)
        if job.name == "stbl_rollback_path":
            r = self.raw.stbl_conc_rollback(self.c, lane.slot, job.args[1])
            if r < 0:
                lane.err = self.raw.stbl_error(self.m)
            with self.cv:
                rd.rolled.add(lane)
                lane.phase, lane.t_between, lane.last_round = "between", time.time(), time.time()
                rd.keep += job.args[1] if r == 0 else 0
                lane.st["batch_tokens"] += job.args[1] if r == 0 else 0
                if all(x in rd.rolled for x in rd.lanes):
                    self.end_round()
            return self.finish(job, r)
        conc = self.rows.get(job.name)
        if conc is not None:  # a read after the forward: from the member's own columns (its args less the model, the slot first)
            return self.finish(job, self.call_raw(job, conc, (self.c, lane.slot) + tuple(job.args[1:])))
        self.finish(job, self.call_raw(job))

    def run_bstep(self, jobs):
        rd = self.round
        R = len(jobs)
        seqs = (ctypes.c_int * R)(*[j.lane.slot for j in jobs])
        ns = [j.args[2] for j in jobs]
        flat = [j.args[1][k] for j in jobs for k in range(j.args[2])]
        N = len(flat)
        want = any(j.args[3] for j in jobs)
        big = np.empty((N, self.vocab), np.float32) if want else None
        nx = (ctypes.c_int * N)()
        t0 = time.time()
        r = self.raw.stbl_conc_step(self.c, R, seqs, (ctypes.c_int * R)(*ns), (ctypes.c_int * N)(*flat),
                                    None if big is None else big.ctypes.data, nx)
        self.cost.setdefault(R, VerifyCost()).add(N, time.time() - t0)
        err = self.raw.stbl_error(self.m) if r < 0 else b""
        if self.events is not None:
            self.events.append(("batch", [j.lane.slot for j in jobs], ns))
        col = 0
        for j, n in zip(jobs, ns):
            if r == 0:
                for k in range(n):
                    j.args[4][k] = nx[col + k]
                if j.args[3]:
                    ctypes.memmove(j.args[3], big[col:col + n].ctypes.data, n * self.vocab * 4)
            else:
                j.lane.err = err
            rd.stepped.add(j.lane)
            st = j.lane.st
            st["batch_rounds"] += 1
            st["batch_sizes"][str(R)] = st["batch_sizes"].get(str(R), 0) + 1
            col += n
            self.finish(j, r)

    def end_round(self):
        """(under cv) The round is over: its rate measured, its requests between rounds."""
        rd, now = self.round, time.time()
        self.round = None
        if rd is None:
            return
        R = len(rd.rolled) if rd.kind == "batch" else 1
        if rd.kind == "single":
            for x in rd.lanes:
                x.st["single_rounds"] += 1
                x.st["single_tokens"] += rd.keep
        if rd.kind == "single" or R >= 2:
            self.rates.setdefault(R, Rate()).add(rd.keep, now - rd.t0)
        for x in rd.lanes:
            if x.phase == "round":
                x.phase, x.t_between, x.last_round = "between", now, now
        self.cv.notify_all()

    def others_running(self, lane):
        """Whether another request needs the engine soon (module docstring): a prefill of this one's goes in chunks."""
        return any(x is not lane and (x.phase in ("between", "round") or x.reading and not x.waits or any(j.lane is x for j in self.jobs))
                   for x in self.lanes)

    def turn_over(self, lane):
        """The lane's answer is written: what is left of the request (its reply) needs no engine."""
        with self.cv:
            lane.phase, lane.reading = "other", False
            self.cv.notify_all()

    def run_prefill(self, job):
        m, arr, n, logits = job.args
        with self.cv:
            queued = job in self.jobs  # (not: the request's thread makes the call itself, in one piece)
            left = n - job.off
            c = min(self.chunk, left) if queued and self.others_running(job.lane) else left
        part = (ctypes.c_int * c).from_address(ctypes.addressof(arr) + 4 * job.off)
        last = job.off + c == n
        if self.events is not None:
            self.events.append(("prefill", job.lane.slot if job.lane else None, c))
        r = self.call_raw(job, args=(m, part, c, logits if last else None))
        job.off += c
        if r < 0 or last:
            with self.cv:
                if queued:
                    self.jobs.remove(job)
            self.finish(job, r)


class Proxy:
    """The library as a request's thread calls it: each call a job of the scheduler (Sched.call) for the thread's request."""

    def __init__(self, sched, raw, lane_of):
        self._s, self._raw, self._lane = sched, raw, lane_of

    def __getattr__(self, name):
        fn = getattr(self._raw, name)

        def call(*args):
            return self._s.call(self._lane(), name, fn, args)
        setattr(self, name, call)
        return call


class LockedTok:
    """The tokenizer behind a lock (serve.py uses it from one request at a time)."""

    def __init__(self, tok):
        self._t, self._lk = tok, threading.Lock()

    def encode(self, *a, **k):
        with self._lk:
            return self._t.encode(*a, **k)

    def decode(self, *a, **k):
        with self._lk:
            return self._t.decode(*a, **k)

    def __getattr__(self, name):
        return getattr(self._t, name)


def conc_engine(srv):
    """The Engine of serve module srv for --parallel N > 1 (a subclass of srv.Engine)."""

    class ConcSessions(srv.Sessions):
        """srv.Sessions behind the engine's lock; a session another request holds is neither found nor dropped."""
        eng = None

        def mine(self, s):
            return getattr(s, "lane", None) in (None, self.eng.lane())

        def get(self, sid):
            with self.eng.slk:
                return super().get(sid)

        def put(self, sess):
            with self.eng.slk:
                return super().put(sess)

        def pop(self, sid):
            with self.eng.slk:
                return super().pop(sid)

        def stored_bytes(self):
            with self.eng.slk:
                return super().stored_bytes()

        def by_tokens(self, ids, among=None, imgs=()):
            """(imgs: none here, ConcEngine.images_of refuses them)"""
            with self.eng.slk:
                ids, best, n_best, at = array("i", ids), None, -1, False
                for s in self.items.values() if among is None else among:
                    if not self.mine(s):
                        continue
                    n = len(s.hist)
                    if s.pending and n_best < n <= len(ids) and ids[:n] == s.hist:
                        best, n_best, at = s, n, False
                    n = len(s.ckpt_ids)
                    if s.ckpt is not None and n_best < n < len(ids) and ids[:n] == s.ckpt_ids:
                        best, n_best, at = s, n, True
                    for mk in s.marks:
                        n = len(mk[0])
                        if n_best < n < len(ids) and ids[:n] == mk[0]:
                            best, n_best, at = s, n, mk
                lane = self.eng.lane()
                if best is not None and lane is not None:  # this request's from here, under the lock it was found under: no
                    best.lane = lane                       # other request moves it on before this one feeds what its prompt adds
                    lane.sessions.add(best)
                return best, at

        def trim(self, keep):
            with self.eng.slk:
                dropped = 0
                while len(self.prefixes) > self.max_prefixes:
                    self.prefixes.popitem(last=False)
                while self.stored_bytes() > self.budget:
                    # message checkpoints first: all of the least recently used session's that no other request holds, then this
                    # request's own (keep's too), earliest first (as serve.Sessions.trim)
                    mk = next((s for s in self.items.values() if s.marks and s is not keep and getattr(s, "lane", None) is None), None)
                    if mk is not None:
                        mk.marks = []
                        continue
                    mk = next((s for s in self.items.values() if s.marks and self.mine(s)), None)
                    if mk is not None:
                        mk.marks.pop(0)
                        continue
                    # then the least recently used session: one in no slot goes whole; one in an idle slot loses its checkpoint, all
                    # it holds here, and goes on from the slot (dropped whole, the slot would still hold the checkpoint)
                    old = next((s for s in self.items.values() if s is not keep and getattr(s, "lane", None) is None
                                and (getattr(s, "slot", None) is None or s.ckpt is not None)), None)
                    if old is not None and getattr(old, "slot", None) is not None:
                        old.ckpt, old.ckpt_ids, old.ckpt_imgs = None, array("i"), []
                    elif old is not None:
                        del self.items[old.sid]
                        dropped += 1
                    elif self.prefixes:
                        self.prefixes.popitem(last=False)
                    else:
                        break
                return dropped

    class ConcEngine(srv.Engine):
        def __init__(self, a):
            self._proxy, self.tl = None, threading.local()
            try:  # a model without sequence slots: said before the load (what the engine refuses of a load: by the engine after it)
                mt = model_registry.model_type(srv.CKPT)
            except (OSError, ValueError):
                mt = None
            if mt is not None and mt not in SLOTS_MODELS:
                raise SystemExit(f"stblarge serve: --parallel {a.parallel}: {mt} has no sequence slots (only Qwen3.8-Flash-Next, "
                                 "Qwen4-35B-A3B, GLM-5.3-Flash and Hy4-flash have them); --parallel 1 serves one request at a time on any model")
            super().__init__(a)
            raw, n = self._raw, a.parallel
            V, I = ctypes.c_void_p, ctypes.c_int
            for name, (args, res) in {"stbl_conc_open": ([V, I, I], V), "stbl_conc_bind": ([V, I], I), "stbl_conc_seq_pos": ([V, I], I),
                                      "stbl_conc_seq_ctx": ([V, I], I), "stbl_conc_rollback": ([V, I, I], I),
                                      "stbl_conc_draft": ([V, I, I, I, V, V, ctypes.c_double, ctypes.c_double, ctypes.c_double], I),
                                      "stbl_conc_step": ([V, I, V, V, V, V, V], I)}.items():
                try:
                    f = getattr(raw, name)
                except AttributeError:
                    raise SystemExit(f"stblarge serve: --parallel {n}: this library has no {name} (a build before sequence slots); "
                                     "build the engine again (make in stbl/), or leave out --parallel")
                f.argtypes, f.restype = args, res
            for name, args in {"stbl_conc_top1": [V, I, V], "stbl_conc_logit_at": [V, I, I, V, V, V],
                               "stbl_conc_sample_gpu": [V, I, I, V, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_double, I, V, V, V, V, V]}.items():
                try:  # a library before them: a member's reads after a batched forward are not there (Sched.rows), such rounds run single
                    f = getattr(raw, name)
                except AttributeError:
                    continue
                f.argtypes, f.restype = args, I
            self.c = raw.stbl_conc_open(self.m, n, 0)
            if not self.c:
                why = raw.stbl_error(self.m).decode()
                nxt = next((h for k, h in REFUSAL_NEXT if k in why), None)
                raise SystemExit(f"stblarge serve: --parallel {n}: {why} ({nxt + ', or ' if nxt else ''}--parallel 1 serves one request "
                                 "at a time on any model)")
            self.nslots, self.max_queue = n, getattr(a, "max_queue", 0) or 0
            self.slk = threading.RLock()
            self.scv = threading.Condition(self.slk)
            self.slot_sess, self.slot_claim, self.slot_used = [None] * n, [None] * n, [0.0] * n
            self.answered_sid = None  # the conversation answered last: trim keeps its checkpoint while it is in its slot
            self.sid_owner = {}
            self.store.__class__ = ConcSessions
            self.store.eng = self
            self.adm = threading.Condition()
            self.queue, self.active, self.held, self.next_no = deque(), 0, False, 0
            self.sched = Sched(raw, self.m, self.c, n, log=getattr(a, "conc_events", None))
            self._proxy = Proxy(self.sched, raw, self.lane)
            for name, fn in (("logit_at", "stbl_logit_at"), ("top1", "stbl_top1"), ("sgpu", "stbl_sample_gpu")):
                if getattr(self, name) is not None:
                    setattr(self, name, getattr(self._proxy, fn))
            self.tok = LockedTok(self.tok)
            self.ids_lock = self.tok._lk  # the model's own id encoder (native()) under the same lock: one text tokenized at a time
            mlk = threading.Lock()  # the histograms are observed from every request's thread
            for name in ("observe", "verify"):
                setattr(self.mets, name, (lambda f: lambda *x: self._locked(mlk, f, x))(getattr(self.mets, name)))
            srv.log(f"--parallel {n}: {n} sequence slots of {a.ctx} positions; queue {'without bound' if not self.max_queue else self.max_queue}")

        # the library: the scheduler's, through the proxy, once it exists
        @property
        def lib(self):
            return self._proxy if self._proxy is not None else self._raw

        @lib.setter
        def lib(self, v):
            self._raw = v

        @staticmethod
        def _locked(lk, f, x):
            with lk:
                return f(*x)

        # what serve.py keeps once for its one request: one per request's thread
        def _tl(name, make=None):  # noqa: N805
            def get(self):
                if not hasattr(self.tl, name) and make is not None:
                    setattr(self.tl, name, make(self))
                return getattr(self.tl, name, None)

            def put(self, v):
                setattr(self.tl, name, v)
            return property(get, put)
        logits = _tl("logits", lambda self: np.empty(self.vocab, np.float32))
        sg_buf = _tl("sg_buf", lambda self: (np.empty(8, np.int32), np.empty(8 * self.sg_cap, np.int32), np.empty(8 * self.sg_cap, np.float32),
                                             np.empty(8 * self.sg_cap, np.float64), np.empty(4, np.int32)))
        last_sid = _tl("last_sid")
        last_choice = _tl("last_choice")
        req_t0 = _tl("req_t0")                                # the arrival time, until the first token
        turn_prompt = _tl("turn_prompt", lambda self: (0, 0))  # (prompt tokens, cached) of the last turn, for a stream's first event
        pf_alive = _tl("pf_alive")                            # the prefill in pieces: its turn's alive(), whether it streams
        pf_stream = _tl("pf_stream", lambda self: False)
        cur = _tl("cur")                                      # the session hold() put in this request's slot (session_files.save)
        del _tl

        @property
        def waiting(self):
            return len(self.queue) if hasattr(self, "queue") else 0

        @waiting.setter
        def waiting(self, v):
            pass

        def lane(self):
            return getattr(self.tl, "lane", None)

        def waited(self):
            return self.lane().wait_s

        def round_start(self):
            """A round without a draft head opens as a single round (no other request's call until its rollback)."""
            return self.sched.call(self.lane(), "stbl_draft", lambda *x: 0, ())

        # ---- admission
        def busy(self):
            return bool(self.max_queue) and len(self.queue) >= self.max_queue

        @contextmanager
        def exclusive(self, request=True, alive=None, waits=None):
            """request: admitted when a slot is free (first come, first served), the request's lane for its thread meanwhile;
            alive / waits / closing as srv.Engine.exclusive's. Not a request (the cache warm-up, the exit): when no request runs or
            waits; admissions held meanwhile."""
            if not request:
                with self.adm:
                    while self.active or self.queue or self.held:
                        self.adm.wait()
                    self.held = True
                try:
                    yield
                finally:
                    with self.adm:
                        self.held = False
                        self.adm.notify_all()
                return
            t0 = time.time()
            with self.adm:
                no = self.next_no
                self.next_no += 1
                self.queue.append(no)
                must = self.held or self.queue[0] != no or self.active >= self.nslots
            try:
                if must and waits is not None:
                    waits()
                with self.adm:
                    while self.held or self.queue[0] != no or self.active >= self.nslots:
                        if self.closing:
                            raise srv.QueueLeft(False)
                        self.adm.wait(self.WAIT_POLL_S)
                        if alive is not None and not alive():
                            raise srv.QueueLeft(True)
                    if self.closing:
                        raise srv.QueueLeft(False)
                    self.queue.popleft()
                    self.active += 1
                    self.adm.notify_all()
            except srv.QueueLeft:
                with self.adm:
                    self.queue.remove(no)
                    self.adm.notify_all()
                raise
            lane = Lane(no, t0)
            lane.queue_s = time.time() - t0
            self.tl.lane = lane
            self.sched.join(lane)
            try:
                yield
            finally:
                self.tl.lane = self.tl.cur = None
                self.release(lane)
                with self.adm:
                    self.active -= 1
                    self.adm.notify_all()

        def shared(self):
            """/tokenize and the stats: no slot needed (the tokenizer has its own lock)."""
            return nullcontext()

        def release(self, lane):
            self.sched.release(lane)
            with self.scv:
                for s in lane.sessions:
                    if getattr(s, "lane", None) is lane:
                        s.lane = None
                for sid in lane.sids:
                    if self.sid_owner.get(sid) is lane:
                        del self.sid_owner[sid]
                if lane.slot is not None:
                    self.slot_claim[lane.slot], self.slot_used[lane.slot] = None, time.time()
                self.scv.notify_all()
                # What the requests held past the budget goes now, not when a next request comes: all but the session this one
                # leaves in its slot, as with one request at a time. A request that left none there (refused, a drop) changes
                # nothing. (Under scv still: no other request takes the session in between.)
                last = self.slot_sess[lane.slot] if lane.slot is not None else None
                try:
                    if last is not None and last in lane.sessions:
                        self.answered_sid = last.sid
                        self.trim(last)
                except Exception as e:  # (its slot is given back whatever happens here)
                    srv.log(f"the saved sessions past the budget could not be dropped: {type(e).__name__}: {e}")

        # ---- sessions and slots
        @contextmanager
        def conversations(self):
            """scv held; the time until another request lets go of it is not this request's own (waited)."""
            t0 = time.time()
            with self.scv:
                self.lane().wait_s += time.time() - t0
                yield

        def wait_conversation(self):
            """(under scv) Until another request lets go of what it holds."""
            lane = self.lane()
            lane.waits = True
            try:
                self.scv.wait()
            finally:
                lane.waits = False

        def hold_sid(self, sid):
            """(under scv) Conversation sid for this request alone: another request on it is waited for."""
            lane = self.lane()
            while self.sid_owner.get(sid) not in (None, lane):
                self.wait_conversation()
            self.sid_owner[sid] = lane
            lane.sids.add(sid)

        def hold(self, sid):
            lane = self.lane()
            with self.scv:
                self.hold_sid(sid)
                s = self.store.get(sid)
                while s is not None and getattr(s, "lane", None) not in (None, lane):
                    self.wait_conversation()
                    s = self.store.get(sid)
                if s is None:
                    return
                s.lane = lane
                lane.sessions.add(s)
                if getattr(s, "slot", None) is not None and lane.slot is None:
                    self.claim(lane, s)  # the idle slot it lives in (no other request has claimed it: they would have moved it out)
                    if lane.slot == s.slot:
                        self.cur = s

        def claim(self, lane, sess):
            """(under scv) A slot for the lane: the idle one sess lives in, else an empty one, else the least recently used."""
            free = [k for k in range(self.nslots) if self.slot_claim[k] is None]
            k = getattr(sess, "slot", None)
            if k not in free:
                k = next((j for j in free if self.slot_sess[j] is None), None)
            if k is None:
                k = min(free, key=lambda j: self.slot_used[j])
            self.slot_claim[k], lane.slot = lane, k
            return k

        def on_slot(self, k, fn):
            lane = self.lane()
            keep, lane.slot = lane.slot, k
            try:
                return fn()
            finally:
                lane.slot = keep

        def to_host(self, live, k):
            """(under scv) The session living in slot k (this request's, or an idle one) leaves it: its state to host memory. One the
            engine cannot save is lost there and then (as in srv.Engine.park)."""
            if self.sessions.get(live.sid) is live and live.state is None:
                try:
                    live.state = self.on_slot(k, self.save_state)
                except Exception as e:
                    self.lose(live)
                    self.slot_sess[k], live.slot = None, None
                    srv.log(f"{live.sid}: its engine state could not be saved and is dropped: {e}")
                    raise srv.SwitchFailed(str(e)) from e
            self.slot_sess[k], live.slot = None, None

        def vacate(self, sess):
            """(under scv) This request's slot (claimed now when it has none yet), without another session than sess in it."""
            lane = self.lane()
            k = lane.slot if lane.slot is not None else self.claim(lane, sess)
            if self.slot_sess[k] is not None and self.slot_sess[k] is not sess:
                self.to_host(self.slot_sess[k], k)
            return k

        def switch_to(self, sess, at_checkpoint=False):
            if sess.imgs or sess.ckpt_imgs:  # restored from files a server without --parallel saved (images_of refuses any other way in)
                raise ValueError(f"conversation {sess.sid} holds images, which are not taken with --parallel {self.nslots}: restore it "
                                 "on a server with --parallel 1")
            lane = self.lane()
            with self.conversations():
                while getattr(sess, "lane", None) not in (None, lane):
                    self.wait_conversation()
                sess.lane = lane
                lane.sessions.add(sess)
                k = self.vacate(sess)
                if self.slot_sess[k] is sess and getattr(sess, "slot", None) == k and not at_checkpoint:
                    self.last_sid = sess.sid
                    self.trim()
                    return
                self.slot_sess[k] = None
                j = getattr(sess, "slot", None)
                if j is not None and j != k and not at_checkpoint:  # its state is in another idle slot: through host memory
                    self.to_host(sess, j)
                elif j is not None and j != k:
                    self.slot_sess[j], sess.slot = None, None
                elif at_checkpoint:  # its sequence in slot k goes, also when the checkpoint is not loaded
                    sess.slot = None
                if isinstance(at_checkpoint, tuple):  # a message checkpoint (tokens, state)
                    self.load_state(at_checkpoint[1])
                    sess.state, sess.hist, sess.pending = None, array("i", at_checkpoint[0]), []
                elif at_checkpoint:
                    self.load_state(sess.ckpt)
                    sess.state, sess.hist, sess.pending = None, array("i", sess.ckpt_ids), []
                elif getattr(sess, "slot", None) == k:
                    pass
                elif sess.state is not None:
                    self.load_state(sess.state)
                    sess.state = None
                else:  # no state of it anywhere (a new one, or an earlier switch failed): nor any tokens to go on from
                    self.reset()
                    sess.hist, sess.pending = array("i"), []
                self.slot_sess[k], sess.slot, self.last_sid = sess, k, sess.sid
                self.trim()

        def session(self, sid, fresh):
            with self.conversations():
                self.hold_sid(sid)
                old = self.store.get(sid)
                while old is not None and getattr(old, "lane", None) not in (None, self.lane()):
                    self.wait_conversation()
                    old = self.store.get(sid)
                if fresh or old is None:
                    self.vacate(old)  # before old goes: if this fails, so does the request, and old is still there
                    old = srv.Session(sid)
                old.lane = self.lane()  # this request's from here: until switch_to another one's trim could drop it from the store
                old.lane.sessions.add(old)
                return self.store.put(old)

        def drop(self, sid):
            with self.scv:
                s = self.store.pop(sid)
                k = getattr(s, "slot", None) if s is not None else None
                if k is not None and self.slot_claim[k] in (None, self.lane()):
                    self.slot_sess[k], s.slot = None, None
                return s is not None

        def trim(self, keep=None):
            """keep: the session whose checkpoint stays; by default the one answered last, while it is in its slot (its next prompt may go
            on from the checkpoint alone)."""
            with self.slk:
                if keep is None:
                    s = self.store.items.get(self.answered_sid)
                    keep = s if getattr(s, "slot", None) is not None else None
                self.counters["dropped"] += self.store.trim(keep)

        def start(self, sess, ids, prefix):
            self.switch_to(sess)
            if not prefix or len(prefix) < self.prefix_min or len(ids) <= len(prefix) or ids[:len(prefix)] != prefix:
                return ids, None
            key = hashlib.sha256(np.asarray(prefix, np.int64).tobytes() + self.lib_md5.encode()).hexdigest()[:32]
            sess.hist = array("i", prefix)
            with self.slk:
                buf = self.prefixes.get(key)
                if buf is not None:
                    self.prefixes.move_to_end(key)
            if buf is not None:
                try:
                    self.load_state(buf)
                    self.counters["prefix_hits"] += 1
                    return ids[len(prefix):], "hit"
                except RuntimeError as e:
                    srv.log(f"prefix snapshot {key} dropped: {e}")
                    with self.slk:
                        self.prefixes.pop(key, None)
                    self.lib.stbl_reset(self.m)
            t0 = time.time()
            self.prefill(prefix)
            sess.prefix_s = time.time() - t0
            snap = self.save_state()
            with self.slk:
                self.prefixes[key] = snap
                self.counters["prefix_new"] += 1
                self.trim()
            return ids[len(prefix):], "new"

        def images_of(self, msgs):
            """A request with images is a 400 here, before anything is decoded or a slot is touched: the engine keeps the image
            positions of one sequence (vision_mm.cpp, one set a model), not one set a slot."""
            mod = model_registry.vision_module(srv.CKPT) if any(isinstance(m.get("content"), (list, tuple)) for m in msgs) else None
            if mod is None and srv.media_parts(msgs):
                raise ValueError(f"{srv.media_parts(msgs)[0]} parts: the server takes text only on this model")
            if mod is not None and mod.sources(msgs):
                raise ValueError(f"images are not taken with --parallel {self.nslots}: the engine keeps the image positions of one "
                                 "sequence, not one for each slot; serve with --parallel 1 to send images")
            return []

        def chat(self, req, sid, emit, given=True, alive=None):
            """A named conversation is this request's before serve.py reads it (another request on it, or one that found its
            session by its tokens, is waited for); while it is, no other request finds it by its tokens."""
            if given:
                lane = self.lane()
                with self.scv:
                    self.hold_sid(sid)
                    s = self.store.get(sid)
                    while s is not None and getattr(s, "lane", None) not in (None, lane):
                        self.wait_conversation()
                        s = self.store.get(sid)
                    if s is not None:
                        s.lane = lane
                        lane.sessions.add(s)
            return super().chat(req, sid, emit, given, alive)

        def turn(self, sess, ids, cap, emit=None, fed_before=0, ckpt_at=0, ch=None, alive=None, stopper=None, budget=None, marks=(),
                 stream=False, spans=(), imgs=()):
            lane = self.lane()
            # a round that reads the forward afterwards (GPU sampling, the lenient knob's screened rows) is batched when the library reads a
            # member's own columns (Sched.rows)
            lane.batchable = self.lazy and (bool(self.sched.rows) or ch is None or not (self.light(ch) or self.on_gpu(ch)))
            s0 = {k: (dict(v) if isinstance(v, dict) else v) for k, v in lane.st.items()}
            first = [None]

            def em(out):
                if first[0] is None:
                    first[0] = time.time()
                if emit:
                    emit(out)
            lane.reading = True  # (another answer of the request: its prompt again)
            try:
                out, st = super().turn(sess, ids, cap, em, fed_before, ckpt_at, ch, alive, stopper, budget, marks, stream, spans, imgs)
            finally:
                self.sched.turn_over(lane)
            lane.stopped = st.get("stopped")
            d ={k: (lane.st[k] - s0[k]) for k in ("single_rounds", "single_tokens", "batch_rounds", "batch_tokens")}
            d["batch_sizes"] = {r: c - s0["batch_sizes"].get(r, 0) for r, c in lane.st["batch_sizes"].items() if c - s0["batch_sizes"].get(r, 0)}
            st["conc"] = {"slot": lane.slot, "queue_s": round(lane.queue_s, 3),
                          "first_token_s": round(first[0] - lane.t_arrive, 3) if first[0] else None, "batchable": lane.batchable, **d}
            return out, st

        def close_thinking(self, sess, out, st, *args, **kw):
            """serve.py's; the statistics of both turns (the reasoning, then the answer after the closed thinking) in st["conc"]."""
            c1 = st.get("conc")
            out2, st2 = super().close_thinking(sess, out, st, *args, **kw)
            c2 = st2.get("conc")
            if c1 and c2 and c2 is not c1:
                for k in ("single_rounds", "single_tokens", "batch_rounds", "batch_tokens"):
                    c2[k] = c1[k] + c2[k]
                c2["batch_sizes"] = {r: c1["batch_sizes"].get(r, 0) + c2["batch_sizes"].get(r, 0)
                                     for r in set(c1["batch_sizes"]) | set(c2["batch_sizes"])}
                c2["first_token_s"], c2["batchable"] = c1["first_token_s"], c1["batchable"] and c2["batchable"]
            return out2, st2

        # ---- endpoints
        def stats(self):
            """serve.py's, less the one sequence's position and session, with the slots, the queue and the rounds."""
            with self.slk:
                st = super().stats()
                slots = [{"slot": k, "pos": self.lib.stbl_conc_seq_pos(self.c, k), "session": s is not None,
                          "busy": self.slot_claim[k] is not None} for k, s in enumerate(self.slot_sess)]
            st.pop("pos", None)
            st.pop("current", None)
            st.update(parallel=self.nslots, slots=slots, running=self.active, waiting=len(self.queue),
                      rounds={str(r): {"rounds": v.n, "tok_per_round": round(v.tok, 3), "ms_per_round": round(v.sec * 1e3, 2),
                                       "tok_per_s": round(v.rate(), 2)} for r, v in self.sched.rates.items()})
            return st

        def extra_metrics(self):
            return [("requests_running", "gauge", "requests holding a sequence slot", self.active)]

    return ConcEngine
