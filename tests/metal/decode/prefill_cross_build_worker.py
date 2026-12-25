"""Load one assigned library against its own shader tree in a fresh process."""
import ctypes as ct
import os
from pathlib import Path
import resource
import sys
import threading
from time import perf_counter, time_ns

import capacity_probe
from check_prefill_profile import require
import prefill_bf16 as bf16
from prefill_cross_build import fingerprint, launch
from prefill_evidence import read
from prefill_hybrid_abba import launch_settings
from prefill_hybrid_worker import Hybrid
from prefill_worker import bind
import run_suite_session as suite


def worker(root, lib_path, ckpt, out, seq):
    started = dict(started_ns=time_ns(), start=perf_counter())
    m = read(out / "manifest.json")
    attempt = read(out / "attempts.json")[seq]
    job = m["jobs"][seq]
    require(seq == attempt["seq"] and suite.digest(job) == suite.digest(attempt["job"])
            and attempt["manifest"] == suite.digest(m), "changed worker assignment")
    ids = read(out / "ids.json")
    side, mtp, arm = job["side"], job["mtp"], job["arm"]
    fixture = m["input"]["source"] == "fixture"
    cfg = dict(m["config"], mtp=mtp)
    settings = launch_settings(os.environ)
    require(settings == launch(cfg, mtp, fixture) and os.environ["STBL_METAL_ROOT"] == str(root / "stbl"),
            "wrong worker settings or shader root")
    require(suite.digest(ids) == m["input"]["sha256"] and
            suite.sha256_file(out / "input.ids") == m["input"]["file_sha256"], "changed input")
    build = fingerprint(root, lib_path, ckpt, fixture)
    require(suite.digest(build) == job["build"] == suite.digest(m["build"][side]), "changed build or checkpoint")
    lib = bind(lib_path)
    backend = capacity_probe.backend(lib)
    require(backend == ("simulated" if fixture else "metal"), "unexpected backend")
    error = ct.create_string_buffer(2048)
    request = bf16.observe(cfg)
    start = perf_counter()
    model = lib.stbl_open(os.fsencode(ckpt), cfg["context"], cfg["capacity"], error, len(error))
    opened = perf_counter()
    if not model:
        raise ValueError(error.value.decode(errors="replace"))
    try:
        probe = Hybrid(lib, model, ids, cfg, m["model"]["vocab"])
        row = dict(seq=seq, job=job, pid=os.getpid(), manifest=suite.digest(m), input=suite.digest(ids),
                   arm=arm, mtp=mtp, backend=backend, launch=settings, build=suite.digest(build), **request,
                   shader_root=suite.digest(os.environ["STBL_METAL_ROOT"]), slots_argument=cfg["capacity"],
                   opened=probe.opened, free=probe.free, ready=probe.ready,
                   open_start=start, open_end=opened, open_seconds=opened - start, **started)
        pieces = [dict(path="chunked", positions=len(ids))]
        if arm == "parity":
            row.update(probe.same_open({side: pieces}))
        else:
            row.update(probe.observe(pieces))
            call = row["calls"][0]
            row.update(prefill_wall_seconds=call["seconds"], open_to_token_seconds=call["end"] - start,
                       through_decode_seconds=row["steady"]["end"] - call["start"])
        if not fixture:
            counts = (ct.c_uint64 * 4)()
            lib.stbl_prefetch(model, counts)
            row["prefetch"] = dict(zip(("reads", "early_hits", "late_hits", "cancelled"), counts))
    finally:
        lib.stbl_close(model)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row.update(peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024, finished_ns=time_ns(), end=perf_counter())
    suite.write(out / f"{seq:03}.json", row)


if __name__ == "__main__":
    checkout, library, checkpoint, directory, index, parent = sys.argv[1:]
    threading.Thread(target=capacity_probe.follow, args=(int(parent),), daemon=True).start()
    worker(Path(checkout), Path(library), Path(checkpoint), Path(directory), int(index))
