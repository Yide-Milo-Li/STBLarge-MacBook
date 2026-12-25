"""One open for parity or one fresh model for a single cache observation."""
from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
import resource
import sys
import threading
from time import perf_counter, time_ns

import capacity_probe
import prefill_bf16 as bf16
from check_prefill_profile import counter_delta, require
from prefill_cases import ROOT, fingerprint
from prefill_hybrid import settings, validate
from prefill_worker import Probe, bind, delta, sha
import run_suite_session as suite


@contextmanager
def selected(env):
    # The C library also publishes MTP defaults through libc. Touch only our own keys.
    previous = {key: os.environ.get(key) for key in env}
    try:
        os.environ.update(env)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def activity(row, previous, draft=False):
    """Account for all work since open. A jump between two calls would belong to no reported interval."""
    counter_delta(row, cold=previous is None, draft=draft)
    require(previous is None or row["before"] == previous, "expert counters or timing changed between calls")
    row["lookups"] = sum(row["delta"]["main"])
    row["draft_lookups"] = sum(row["delta"]["draft"])
    return row["after"]


class Hybrid(Probe):
    seen = None  # The last snapshot of an observation. Its first call must start from zero counters.

    def position(self, expected):
        require(self.lib.stbl_pos(self.model) == expected, f"expected position {expected}")

    def call(self, offset, piece, observe):
        n = piece["positions"]
        env = settings(self.case, self.case["mtp"], piece["path"], piece.get("target", 0))
        self.position(offset)
        require(0 < n <= len(self.ids) - offset, "invalid prefill slice")
        start_ptr = ct.byref(self.ids, offset * ct.sizeof(ct.c_int))
        with selected(env):
            if observe:
                before = self.snapshot()
            prefill, model, logits = self.lib.stbl_prefill, self.model, self.logits
            start = perf_counter()
            token = prefill(model, start_ptr, n, logits)
            end = perf_counter()
            self.ok(token)
            if observe:
                after = self.snapshot()
        self.position(offset + n)
        stats = capacity_probe.prefill_stats(self.lib, model)
        require(stats and stats["parallel_crc"] == self.opened["parallel_crc"] and token < self.vocab,
                "missing span statistics, changed CRC or invalid token")
        layer = piece["path"] == "layer"
        capacity_probe.validate_prefill(stats, n, self.free, self.case["budget"] if layer else 0, env)
        # The ABI reports a uniform capacity and a pass count. Only the last span may be short.
        width = stats["span_capacity"] or capacity_probe.WIDTH
        spans = [min(width, n - i) for i in range(0, n, width)]
        row = dict(**piece, offset=offset, pos=offset + n, settings=env, stats=stats, spans=spans,
                   token=token, logits=sha(logits))
        if "target" in piece:
            row["target_met"] = spans[-1] <= piece["target"]
        if observe:
            row.update(before=before, after=after, delta=delta(before, after), seconds=end - start)
            if self.case["mode"] == "abba":
                row.update(start=start, end=end)
            self.seen = activity(row, self.seen)
        else:
            require(self.lib.stbl_rollback(model, n - 1) < 0 and b"cannot drop committed" in self.lib.stbl_error(model),
                    "prefill allowed rollback of committed positions")
            self.position(offset + n)
        return row, start, end

    def setup(self, observe):
        prefix, pending = self.case["prefix"], self.case["pending"]
        n = prefix - (3 if pending else 0)
        self.position(0)
        rows = []
        if n:
            row, _, _ = self.call(0, dict(path="chunked", positions=n), observe)
            rows.append(row)
        if pending:
            # Keep three verified positions unflushed. Even a state save here would commit them.
            block = (ct.c_int * 5)(*self.ids[n:n + 5])
            if observe:
                before = self.snapshot()
                start = perf_counter()
            self.ok(self.lib.stbl_step_n(self.model, block, 5, None, (ct.c_int * 5)()))
            self.position(n + 5)
            self.ok(self.lib.stbl_rollback(self.model, 3))
            if observe:
                seconds = perf_counter() - start
                after = self.snapshot()
                row = dict(path="verify", offset=n, positions=5, kept=3, pos=prefix, seconds=seconds,
                           before=before, after=after, delta=delta(before, after))
                self.seen = activity(row, self.seen)
                rows.append(row)
        self.position(prefix)
        return rows

    def feed(self, pieces, observe=False):
        setup = self.setup(observe)
        offset = self.case["prefix"]
        rows, gap, previous = [], 0, None
        for piece in pieces:
            row, start, end = self.call(offset, piece, observe)
            if previous is not None:
                gap += start - previous
            previous = end
            rows.append(row)
            offset = row["pos"]
        self.position(len(self.ids))
        return setup, rows, gap

    def refuse(self, ids, reason, pos):
        result = self.lib.stbl_prefill(self.model, ids, len(ids), self.logits)
        require(result < 0 and reason in self.lib.stbl_error(self.model), "expected a prefill refusal")
        self.position(pos)
        require(capacity_probe.prefill_stats(self.lib, self.model) == self.opened, "stale spans after refusal")

    def fault(self, pieces):
        # Fault injection only. A real input is validated in full before setup.
        self.setup(False)
        row, _, _ = self.call(self.case["prefix"], pieces[0], False)
        suffix = (ct.c_int * pieces[1]["positions"])(*self.ids[row["pos"]:])
        suffix[-1] = self.vocab
        self.refuse(suffix, b"token out of range", row["pos"])
        require(self.lib.stbl_rollback(self.model, row["positions"] - 1) < 0, "failed suffix undid the first call")
        return dict(refused="token out of range", committed=row["pos"])

    def advance(self, token):
        drafts = self.drafts(token)
        confidence = bytes(self.conf) if drafts else b""
        steps = []
        for _ in range(2):
            token = self.ok(self.lib.stbl_step(self.model, token, self.logits))
            require(token < self.vocab, "invalid continuation token")
            steps.append((token, bytes(self.logits)))
        self.position(len(self.ids) + 2)
        return drafts, confidence, steps, self.save().raw

    def same_open(self, arms):
        initial = self.save()
        calls, fault = {}, None
        passes = []
        expected = prompt = None
        for arm, pieces in arms.items():
            if arm.startswith("hybrid:") and fault is None:
                self.restore(initial)
                fault = self.fault(pieces)
            # Rebuild the prefix after every restore, including recovery from the injected fault.
            for reload in (False, True):
                self.restore(initial)
                _, rows, _ = self.feed(pieces)
                require(calls.setdefault(arm, rows) == rows, f"{arm}: prefill changed between live and reload runs")
                token = rows[-1]["token"]
                logits = bytes(self.logits)
                if reload:
                    image = self.save()
                    if prompt is None:
                        prompt = image.raw
                    require(image.raw == prompt, f"{arm}: serialized prompt differs")
                    self.restore(image)
                    self.position(len(self.ids))
                    require(self.save().raw == prompt, f"{arm}: prompt changed after reload")
                    del image
                result = token, logits, self.advance(token)
                if self.case["mode"] == "abba":
                    # The measured MTP price belongs to this open. Compare state bytes only within it.
                    drafts, confidence, steps, continued = result[2]
                    passes.append(dict(arm=arm, restored=reload, calls=rows, state=sha(prompt) if reload else None,
                                       drafts=drafts, confidence=sha(confidence),
                                       steps=[[t, sha(bits)] for t, bits in steps], continued=sha(continued)))
                if expected is None:
                    expected = result
                require(result == expected, f"{arm}: token, logit bits, drafts or continuation differ (reload={reload})")
        token, logits, (drafts, confidence, steps, continued) = expected
        output = dict(pos=len(self.ids), token=token, logits=sha(logits), state=sha(prompt), drafts=drafts,
                      confidence=sha(confidence), steps=[[t, sha(bits)] for t, bits in steps], continued=sha(continued))
        parity = dict(output=output, calls=calls, fault=fault)
        if passes:
            parity["passes"] = passes
        return parity

    def observe(self, pieces):
        setup, calls, gap = self.feed(pieces, observe=True)
        token = calls[-1]["token"]
        if not self.case["mtp"]:
            self.drafts(token)
        windows = {}
        for i, name in enumerate(("first", "steady"), 1):
            start = perf_counter()
            window = self.decode(token, self.case["window"])
            if self.case["mode"] == "abba":
                # This outer interval includes the counter snapshots around the retained-token loop.
                window.update(start=start, end=perf_counter())
            self.seen = activity(window, self.seen, self.case["mtp"])
            require(window["pos"] == len(self.ids) + i * self.case["window"] and
                    all(0 <= t < self.vocab for t in [*window["tokens"], window["next"]]),
                    "invalid decode tokens or position")
            windows[name] = window
            token = window["next"]
        full = window["pos"] == self.case["context"]
        if full:
            self.refuse((ct.c_int * 1)(token), b"context full", window["pos"])
        return dict(setup=setup, calls=calls, prefill_seconds=sum(row["seconds"] for row in calls),
                    between_calls_seconds=gap, context_refusal=full, **windows)


def worker(ckpt, library, out, index):
    launched = dict(started_ns=time_ns(), start=perf_counter())
    manifest = suite.load(out / "manifest.json")
    job = suite.load(out / "attempts.json")[index]
    assignment = job.get("job", job)
    mtp, arm = assignment["mtp"], assignment["arm"]
    ids = suite.load(out / "ids.json")
    fixture = manifest["input"]["source"] == "fixture"
    require(suite.digest(ids) == manifest["input"]["sha256"] and
            fingerprint(ckpt, library, fixture) == manifest["build"], "input, checkpoint or build changed")
    config = dict(manifest["config"], mtp=mtp)
    strict = config["mode"] == "abba"
    request = bf16.observe(config)
    if strict:
        from prefill_hybrid_abba import expected_launch, launch_settings, plan
        launch = launch_settings(os.environ)
        require(launch == expected_launch(config, mtp, fixture), "unexpected worker environment")
        require(index == job["seq"] and manifest["jobs"][index] == job["job"] and
                job["manifest"] == suite.digest(manifest), "changed worker assignment")
    require(os.environ["STBL_METAL_ROOT"] == str(ROOT / "stbl") and
            all(os.environ.get(k) == v for k, v in settings(config, mtp).items()), "wrong worker settings")
    lib = bind(library)
    require(capacity_probe.backend(lib) == ("simulated" if fixture else "metal"),
            "fixture IDs require the CPU simulator and training IDs require Metal")
    error = ct.create_string_buffer(2048)
    start = perf_counter()
    model = lib.stbl_open(os.fsencode(ckpt), config["context"], config["capacity"], error, len(error))
    opened = perf_counter()
    if not model:
        raise ValueError(error.value.decode(errors="replace"))
    try:
        probe = Hybrid(lib, model, ids, config, manifest["model"]["vocab"])
        if strict:
            arms = plan(ids, manifest["model"], manifest["config"], fixture)["arms"]
        else:
            arms, _ = validate(ids, probe.vocab, config)
        require(arms == manifest["arms"], "changed experiment plan")
        require(not config["capacity"] or probe.free == config["capacity"], "unexpected cache capacity")
        row = dict(pid=os.getpid(), manifest=suite.digest(manifest), input=suite.digest(ids), arm=arm, mtp=mtp,
                   backend=capacity_probe.backend(lib), opened=probe.opened, free=probe.free, ready=probe.ready,
                   open_seconds=opened - start, **request)
        if arm == "parity":
            row.update(probe.same_open(arms))
        else:
            require(not any(any(v) for v in probe.snapshot().values()), "nonempty counters at open")
            row.update(probe.observe(arms[arm]))
            if strict:
                first, last = row["calls"][0]["start"], row["calls"][-1]["end"]
                row.update(prefill_wall_seconds=last - first, open_to_token_seconds=last - start,
                           through_decode_seconds=row["steady"]["end"] - first)
        if strict:
            row.update(seq=index, job=job["job"], launch=launch, slots_argument=config["capacity"],
                       open_start=start, open_end=opened, **launched)
            if not fixture:
                # Native timing also needs evidence that the disabled fill path issued no speculative reads.
                counts = (ct.c_uint64 * 4)()
                lib.stbl_prefetch(model, counts)
                row["prefetch"] = dict(zip(("reads", "early_hits", "late_hits", "cancelled"), counts))
    finally:
        lib.stbl_close(model)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row["peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
    if strict:
        row.update(finished_ns=time_ns(), end=perf_counter())
    suite.write(out / f"{index:03}.json", row)


if __name__ == "__main__":
    checkpoint, lib_path, directory, seq, parent = sys.argv[1:]
    threading.Thread(target=capacity_probe.follow, args=(int(parent),), daemon=True).start()
    worker(Path(checkpoint), Path(lib_path), Path(directory), int(seq))
