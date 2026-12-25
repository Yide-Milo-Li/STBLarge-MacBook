"""Private worker. One stbl_open per process, including the separate same-open parity check."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import resource
import sys
import threading
from time import perf_counter

import capacity_probe
import prefill_bf16 as bf16
import run_suite_session as suite
from prefill_cases import ROOT, TIMING, fingerprint, labels, read_ids, selection, settings


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bind(path):
    lib = capacity_probe.bind(path)
    p, size = ct.c_void_p, ct.c_size_t
    for name, result, args in [
        ("timing", ct.c_int, [p, p, ct.c_int]), ("state_size", size, [p]),
        ("state_save", ct.c_int64, [p, p, size]), ("state_load", ct.c_int, [p, p, size]),
    ]:
        fn = getattr(lib, "stbl_" + name)
        fn.argtypes, fn.restype = args, result
    return lib


class Probe:
    def __init__(self, lib, model, ids, case, vocab):
        self.lib, self.model, self.case = lib, model, case
        self.vocab = lib.stbl_vocab(model)
        if self.vocab != vocab or lib.stbl_pos(model):
            raise ValueError("unexpected vocabulary or starting position")
        self.ids = (ct.c_int * len(ids))(*ids)
        self.logits = (ct.c_float * vocab)()
        self.proposals = (ct.c_int * 7)()
        self.conf = (ct.c_float * 7)()
        self.free = lib.stbl_cache_free_slots(model)
        self.ready = lib.stbl_cache_keys(model, None, 0)
        self.opened = capacity_probe.prefill_stats(lib, model)
        if not self.opened or self.ready or self.free <= 0:
            raise ValueError("need an empty cache and Metal prefill counters at open")
        capacity_probe.validate_prefill(self.opened, len(ids), self.free, 0)

    def ok(self, value):
        if value < 0:
            raise ValueError(self.lib.stbl_error(self.model).decode(errors="replace"))
        return value

    def snapshot(self):
        def stats(fn):
            hits, misses = ct.c_uint64(), ct.c_uint64()
            fn(self.model, ct.byref(hits), ct.byref(misses))
            return [hits.value, misses.value]

        times = (ct.c_double * len(TIMING))()
        if self.lib.stbl_timing(self.model, times, len(times)) != len(times):
            raise ValueError("missing timing slots")
        return dict(main=stats(self.lib.stbl_stats), draft=stats(self.lib.stbl_draft_stats), seconds=list(times))

    def prefill(self, env):
        if any(os.environ.get(k) != v for k, v in env.items()):
            raise ValueError("worker settings changed")
        if self.lib.stbl_pos(self.model) or capacity_probe.prefill_stats(self.lib, self.model) != self.opened:
            raise ValueError("stale state before prefill")
        before = self.snapshot()
        call, model, ids, n, logits = self.lib.stbl_prefill, self.model, self.ids, len(self.ids), self.logits
        start = perf_counter()
        token = call(model, ids, n, logits)
        end = perf_counter()
        self.ok(token)
        after = self.snapshot()
        stats = capacity_probe.prefill_stats(self.lib, model)
        if not stats:
            raise ValueError("missing prefill evidence")
        capacity_probe.validate_prefill(stats, n, self.free, int(env["STBL_METAL_LAYER_PREFILL_BYTES"]))
        if self.lib.stbl_pos(model) != n or token >= self.vocab:
            raise ValueError("wrong prefill position or next token")
        return dict(settings=env, pos=n, seconds=end - start, token=token, logits=sha(logits), stats=stats,
                    before=before, after=after, delta=delta(before, after)), end

    def drafts(self, token):
        n = self.lib.stbl_draft(self.model, token, self.proposals, self.conf)
        if not self.case["mtp"]:
            if n >= 0 or b"no draft head" not in self.lib.stbl_error(self.model):
                raise ValueError("drafts unexpectedly enabled")
            return []
        if self.ok(n) != 7 or not all(0 <= x < self.vocab for x in self.proposals):
            raise ValueError("missing fixed proposals")
        return list(self.proposals)

    def decode(self, token, count):
        before = self.snapshot()
        out = []
        start = perf_counter()
        while len(out) < count:
            if not self.case["mtp"]:
                out.append(token)
                token = self.ok(self.lib.stbl_step(self.model, token, None))
            else:
                proposals = self.drafts(token)
                width = min(8, count - len(out))
                block = (ct.c_int * width)(token, *proposals[:width - 1])
                choices = (ct.c_int * width)()
                self.ok(self.lib.stbl_step_n(self.model, block, width, None, choices))
                keep = 1
                while keep < width and choices[keep - 1] == block[keep]:
                    keep += 1
                self.ok(self.lib.stbl_rollback(self.model, keep))
                out.extend(block[:keep])
                token = choices[keep - 1]
        elapsed = perf_counter() - start
        after = self.snapshot()
        return dict(tokens=out, next=token, seconds=elapsed, pos=self.lib.stbl_pos(self.model),
                    before=before, after=after, delta=delta(before, after))

    def save(self):
        size = self.lib.stbl_state_size(self.model)
        buf = ct.create_string_buffer(size)
        if not size or self.ok(self.lib.stbl_state_save(self.model, buf, size)) != size:
            raise ValueError("incomplete session image")
        return buf

    def restore(self, state):
        self.ok(self.lib.stbl_state_load(self.model, state, len(state)))
        if capacity_probe.prefill_stats(self.lib, self.model) != self.opened:
            raise ValueError("restore retained prefill statistics")

    def continuation(self, token):
        drafts = self.drafts(token)
        steps = []
        for _ in range(2):
            token = self.ok(self.lib.stbl_step(self.model, token, self.logits))
            steps.append([token, sha(self.logits)])
        return dict(drafts=drafts, steps=steps, state=sha(self.save()), pos=self.lib.stbl_pos(self.model))

    def parity(self, switch, job):
        # Saving folds GDN and flushes MTP. Exercise a live continuation first,
        # then replay the prompt from the same initial image for the restore test.
        initial = self.save()
        records = []
        for arm in ("control", "A", "B") if labels(switch)["A"] != "chunked" else ("A", "B"):
            env = settings(self.case, arm, switch, job)
            os.environ.update(env)
            for restore in (False, True):
                self.restore(initial)
                pf, _ = self.prefill(env)
                if self.lib.stbl_rollback(self.model, pf["pos"] - 1) >= 0:
                    raise ValueError("prefill permitted rollback")
                record = dict(arm=arm, restored=restore, prefill=pf)
                if restore:
                    state = self.save()
                    record["state"] = sha(state)
                    self.restore(state)
                    del state
                    if self.lib.stbl_pos(self.model) != pf["pos"] or sha(self.save()) != record["state"]:
                        raise ValueError("prompt state changed after restore")
                record["continuation"] = self.continuation(pf["token"])
                records.append(record)
        return records


def delta(before, after):
    return {k: [b - a for a, b in zip(before[k], after[k], strict=True)] for k in before}


def worker(ckpt, lib_path, out, seq):
    manifest = suite.load(out / "manifest.json")
    plan = manifest["plan"]
    job = manifest["jobs"][seq]
    case, arm = job["case"], job["arm"]
    mock = plan["matrix"] == "smoke"
    if fingerprint(ckpt, lib_path, mock) != manifest["build"]:
        raise ValueError("worker found different build or checkpoint")
    if Path(os.environ["STBL_METAL_ROOT"]).resolve() != ROOT / "stbl":
        raise ValueError("unexpected shader root")
    ids = read_ids(out, case, manifest["source"], manifest["model"]["vocab"])
    lib = bind(lib_path)
    error = ct.create_string_buffer(2048)
    slots = 80 if mock else 0
    path = os.fsencode(ckpt)
    bf16.match(plan, job)
    request = bf16.observe(plan)
    start = perf_counter()
    model = lib.stbl_open(path, case["context"], slots, error, len(error))
    opened = perf_counter()
    if not model:
        raise ValueError(error.value.decode(errors="replace"))
    try:
        probe = Probe(lib, model, ids, case, manifest["model"]["vocab"])
        result = dict(pid=os.getpid(), job=job, seq=seq, manifest=suite.digest(manifest),
                      backend=capacity_probe.backend(lib), slots_argument=slots, free=probe.free,
                      ready=probe.ready, opened=probe.opened, open_seconds=opened - start, **request)
        if arm == "P":
            result["parity"] = probe.parity(selection(plan), job)
        else:
            pf, end = probe.prefill(settings(case, arm, selection(plan), job))
            result.update(prefill=pf, open_to_token_seconds=end - start)
            if not case["mtp"]:
                probe.drafts(pf["token"])
            width = 2 if mock else 128
            first = probe.decode(pf["token"], width)
            result.update(first=first, steady=probe.decode(first["next"], width))
    finally:
        lib.stbl_close(model)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
    suite.write(out / f"{seq:03}.json", result)


if __name__ == "__main__":
    checkpoint, library, directory, index, parent = sys.argv[1:]
    threading.Thread(target=capacity_probe.follow, args=(int(parent),), daemon=True).start()
    worker(Path(checkpoint), Path(library), Path(directory), int(index))
