"""Observe the checkout's CLI in a fresh process. All hooks die with this process."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
from time import monotonic, sleep
from unittest.mock import patch

from capacity_probe import backend, follow, prefill_stats, validate_prefill
from prefill_arms import observed_settings
import prefill_bf16 as bf16
from test_server_http import STBL

sys.path.insert(0, str(STBL))
import cli
import serve


def mock_library(cancel=False):
    import server_http_mock

    class LongPromptLibrary(server_http_mock.Library):
        # The HTTP fixture uses a one-byte length. Keep its predictions and
        # draft/rollback behavior, but let the saved history exceed 255 tokens.
        def do_state_size(self, m):
            return 4 + len(self.fed)

        def do_state_save(self, m, dst, size):
            data = len(self.fed).to_bytes(4, "little") + bytes(self.fed)
            assert len(data) == size
            ctypes.memmove(dst, data, size)
            return size

        def do_state_load(self, m, src, length):
            data = ctypes.string_at(src, length)
            assert int.from_bytes(data[:4], "little") == length - 4
            self.fed, self.last = list(data[4:]), 0
            return 0

        def do_prefill(self, m, tokens, n, logits):
            if n >= 512 or (cancel and not self.fed):
                sleep(0.1)  # allow a heartbeat and an in-flight cancellation
            return super().do_prefill(m, tokens, n, logits)

    lib, load = LongPromptLibrary(), ctypes.CDLL
    cli.metal_copies = lambda *args: None  # no stores in the tokenizer fixture
    return patch.object(ctypes, "CDLL", lambda p, *a, **kw: lib if p == server_http_mock.API else load(p, *a, **kw))


class ObservedEngine(serve.Engine):
    def __init__(self, args):
        config = Path(args.state_dir) / "observer.json"
        options = json.loads(config.read_text()) if config.exists() else {}
        request = bf16.observe(options)
        super().__init__(args)
        self.state = Path(args.state_dir)
        self.trace = Path(options.get("trace", self.state / "trace.jsonl"))
        self.finished_calls = options.get("calls")
        self.cancel = (self.state / "cancel").exists()
        self.mock = (self.state / "mock").exists()
        self.policy = options.get("piece_policy")
        self.check_history = bool(self.policy or getattr(args, "slot_save_path", None))
        if not self.mock:
            assert backend(self.lib) == "metal", "expected a native Metal library"
            self.slots = self.lib.stbl_cache_free_slots(self.m) + self.lib.stbl_cache_keys(self.m, None, 0)
        # Engine.draft only repeats STBL_DSPARK. With the other draft settings
        # removed, lazy is the library's own answer: whether it loaded MTP.
        opened = dict(open_s=self.load_s, chunk_s=self.chunk_s, streams_only=self.chunk_streams_only,
                      fingerprint=self.fp, draft=self.lazy, prefill_settings=observed_settings(os.environ), **request)
        if self.policy:
            opened["piece_policy"] = self.policy
        self.record(opened)
        # Keep the original ctypes objects (including their signatures). Count
        # actual ABI calls, even for a prefix created outside Engine.turn.
        self.feed = self.lib.stbl_prefill
        self.verify = self.lib.stbl_step_n
        self.lib.stbl_prefill = self.observed_prefill
        self.lib.stbl_step_n = self.observed_step

    def record(self, row, path=None):
        with open(path or self.trace, "a") as f:
            print(json.dumps(row, allow_nan=False), file=f)

    def prefill(self, ids, logits=None):
        # A new Engine.prefill starts at each structural cut (prefix or
        # history checkpoint). A single such segment can contain many calls.
        if self.policy:
            self.segment_end = self.pos() + len(ids)
            self.requested = None
        return super().prefill(ids, logits)

    def pf_piece(self):
        # The production loop still decides eligibility, merges short tails,
        # polls the real client and updates its adaptive rate.
        if not self.policy:
            return super().pf_piece()
        self.requested = self.policy["tokens"] or super().pf_piece()
        return self.requested

    def observed_prefill(self, model, ids, n, logits):
        start = self.pos()
        if self.policy and not self.mock:
            hits, misses = self.misses()
        if self.cancel and not self.calls:
            self.cancel = False
            (self.state / "in-flight").touch()
        before = monotonic()
        token = self.feed(model, ids, n, logits)
        after = monotonic()
        self.check(token)
        assert self.pos() == start + n
        self.fed.extend(ids)
        stats = None
        if not self.mock:
            stats = prefill_stats(self.lib, model)
            assert stats is not None
            budget = int(os.environ.get("STBL_METAL_LAYER_PREFILL_BYTES", "0"))
            validate_prefill(stats, n, self.slots, budget if n > 8 else 0, os.environ)
        self.calls.append(dict(offset=start, length=n, start=before, end=after, metal=stats,
                               prefill_settings=observed_settings(os.environ)))
        if self.policy:
            self.calls[-1].update(segment_end=self.segment_end, requested_tokens=self.requested,
                                  rate_before=self.pf_rate)
            if not self.mock:
                h, m = self.misses()
                assert h >= hits and m >= misses
                self.calls[-1].update(expert_hits=h - hits, expert_misses=m - misses)
            self.requested = None
        if self.finished_calls:
            # The turn is recorded only when it returns. A child killed before that still leaves these.
            self.record(self.calls[-1], self.finished_calls)
        self.last_logits = bool(logits)
        return token

    def observed_step(self, model, tokens, n, logits, choices):
        pos = self.pos()
        result = self.verify(model, tokens, n, logits, choices)
        if result >= 0:
            self.verified_drafts += n - 1
            # The next verification overwrites hashes for rejected drafts.
            # Hash now, while Engine.step_n still owns its logits buffer.
            assert logits
            row = ctypes.c_float * self.vocab
            for i in range(n):
                buf = row.from_address(logits + i * ctypes.sizeof(row))
                self.rows[pos + i] = hashlib.sha256(buf).hexdigest()
        return result

    def chat(self, req, sid, emit, given=True, alive=None):
        self.calls, self.fed, self.rows = [], [], {}
        self.verified_drafts = 0
        first = None
        polls = []

        def poll():
            ok = alive()
            polls.append(dict(at=monotonic(), position=self.pos(), alive=ok,
                              phase="prefill" if self.pf_alive is not None else "decode"))
            return ok

        def observe(out):
            nonlocal first
            if first is None:
                first = monotonic()
            if emit:
                emit(out)

        started = monotonic()
        try:
            out, st = super().chat(req, sid, observe, given, poll if self.policy and alive else alive)
        except BaseException:
            self.record(dict(incomplete=True, calls=self.calls))
            raise
        ended = monotonic()
        # A stopped prefill returns a synthetic EOS. It is pending input
        # for recovery, never a generated token or a first-token timestamp.
        count = st["gen_tokens"]
        assert bool(count) == (first is not None)
        assert self.pos() + len(self.cur.pending) == len(self.cur.hist) == st["pos"]
        assert list(self.cur.hist[self.pos():]) == self.cur.pending
        cached, total = st["cached_tokens"], st["prompt_tokens"]
        prompt = list(self.cur.hist[:total])
        assert prompt[cached:cached + len(self.fed)] == self.fed
        assert self.last_logits or not count
        if not count:
            assert self.cur.pending == prompt[self.pos():] + [self.eos]
        # Use the server's existing history checkpoint. Taking a new save
        # during generation would itself flush the MTP layer. A cancelled turn
        # may have no checkpoint, and hashing one would add to its latency.
        history = hashlib.sha256(self.cur.ckpt).hexdigest() if self.check_history and st["stopped"] is None else None
        self.record(dict(start=started, first=first, end=ended, calls=self.calls, prompt=prompt,
                         how=st["how"], cached_tokens=cached, reported_prefill=st["prefill_tokens"],
                         pending=len(self.cur.pending), position=self.pos(), stopped=st["stopped"],
                         **({"pending_ids": self.cur.pending, "history_end": len(self.cur.ckpt_ids), "polls": polls}
                            if self.policy else {}),
                         ids=out if count else [], verified_drafts=self.verified_drafts,
                         content=self.parse(out, "chat").get("content") or "",
                         history_state_sha256=history,
                         logits_sha256=hashlib.sha256(self.logits).hexdigest() if count else None,
                         continuation_logits_sha256=[self.rows[i] for i in range(total, self.pos())]))
        return out, st


def main():
    # A killed runner cannot stop a server that holds the model and the benchmark lock.
    threading.Thread(target=follow, args=(int(sys.argv.pop(1)),), daemon=True).start()
    state = Path(sys.argv.pop(1))
    sys.argv[0] = "stblarge"
    serve.Engine = ObservedEngine
    listen = serve.listen_queue

    def announce(server):
        listen(server)
        print(f"bound port {server.server_port}", file=sys.stderr, flush=True)

    serve.listen_queue = announce
    if (state / "mock").exists():
        with mock_library((state / "cancel").exists()):
            cli.main()
    else:
        cli.main()


if __name__ == "__main__":
    main()
