"""Collect one fresh-process prefill session. Use check_prefill_profile.py to read it offline."""
import argparse
import contextlib
import os
from pathlib import Path
import stat
import sys
import uuid

import capacity_model
import run_suite_session as suite
from prefill_cases import (BUDGETS, MATRICES, ROOT, SCHEMA, SWITCHES, fingerprint, inputs, schedule,
                           settings)


@contextlib.contextmanager
def benchmark_lock():
    """Share the lock inode, ownership checks and nonblocking policy of BenchmarkLock."""
    import fcntl
    path = f"/tmp/stbl-metal-benchmark-{os.getuid()}.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise ValueError("unsafe benchmark lock")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise suite.Refused("another Metal benchmark or checkpoint test holds the lock") from exc
        yield lock


def environment(job, switch, mock, trace):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("STBL_", "P5_", "MOCK_", "DYLD_", "METAL_", "MTL_", "SUITE_"))}
    env.update(settings(job["case"], job["arm"], switch))
    env.update(STBL_METAL_ROOT=str(ROOT / "stbl"), OPENBLAS_NUM_THREADS="1")
    if mock:
        env.update(STBL_METAL_ANY_SHAPE="1", MOCK_KERNEL_SHA="1")
    if trace:
        env["STBL_METAL_PREFILL_TRACE_FILE"] = str(trace)
    return env


def capture(a, lock):
    from check_prefill_profile import check, validate_attempt
    out, ckpt, lib = a.out, a.ckpt, a.lib
    mock = a.matrix == "smoke"
    plan = dict(matrix=a.matrix, mib=a.mib, switch=a.switch, mode=a.mode)
    jobs = schedule(plan)
    if a.switch and SWITCHES[a.switch].encode() not in lib.read_bytes():
        raise ValueError("library does not recognize the requested switch")
    host = suite.host(a)
    if not mock and (host["power"] != "AC" or host["thermal_warning"] is not False or not host["processes_listed"]):
        raise ValueError("need AC, thermal status and a visible process list")
    model, _ = capacity_model.read_model(ckpt)
    manifest = dict(schema=SCHEMA, session=uuid.uuid4().hex, plan=plan, jobs=jobs, host=host, model=model,
                    source=inputs(ckpt, out, plan), build=fingerprint(ckpt, lib, mock), readers=8,
                    compiler=a.compiler, os_file_cache="uncontrolled")
    suite.write(out / "manifest.json", manifest)
    attempts = []
    for seq, job in enumerate(jobs):
        print(f"{seq + 1}/{len(jobs)} {job}", flush=True)
        log, raw = out / f"{seq:03}.log", out / f"{seq:03}.json"
        trace = out / f"{seq:03}.jsonl" if a.mode == "trace" else None
        env = environment(job, a.switch, mock, trace)
        command = [sys.executable, "-B", str(Path(__file__).with_name("prefill_worker.py")),
                   str(ckpt), str(lib), str(out), str(seq), str(os.getpid())]
        row = dict(seq=seq, job=job, manifest=suite.digest(manifest))
        attempts.append(row)
        # Preserve interrupted, refused and failed attempts. A new session always
        # needs a new directory, even if the previous failure preceded launch.
        suite.write(out / "attempts.json", attempts)
        try:
            record, _ = suite.measured(a, command, env, log, lock=lock)
            row["health"] = record
        except (suite.Refused, ValueError) as exc:
            row["refused"] = str(exc)
            raise
        finally:
            for path in (log, raw, trace):
                if path and path.exists():
                    row[path.suffix[1:]] = suite.sha256_file(path)
            suite.write(out / "attempts.json", attempts)
        if fingerprint(ckpt, lib, mock) != manifest["build"] or (not mock and
                (suite.revision(ROOT) != host["revision"] or suite.local_changes(ROOT) is not False)):
            raise ValueError("build, checkout or checkpoint changed during capture")
        row["verified_build"] = suite.digest(manifest["build"])
        suite.write(out / "attempts.json", attempts)
        validate_attempt(out, manifest, seq, row)
    report = check(out)
    suite.write(out / "summary.json", report)
    print(f"Verified {len(attempts)} workers, {report['label']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--lib", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--matrix", choices=MATRICES, default="screen")
    p.add_argument("--mode", choices=("time", "parity", "trace"), default="time")
    p.add_argument("--mib", type=int, choices=BUDGETS, default=64)
    p.add_argument("--switch", choices=SWITCHES, help="compare one layer optimization against its layer parent")
    p.add_argument("--compiler", help="compiler version and build flags used for this library, without local paths")
    a = p.parse_args()
    mock = a.matrix == "smoke"
    if not mock and (sys.platform != "darwin" or not a.compiler):
        p.error("production capture needs macOS and --compiler")
    if mock:
        a.compiler = a.compiler or "mock"
    a.ckpt, a.lib, a.out = a.ckpt.resolve(), a.lib.resolve(), a.out.resolve()
    a.root, a.busy = str(ROOT), suite.BUSY
    a.allow_changes = a.allow_busy = a.allow_battery = mock
    a.quiet_seconds = 0 if mock else 600
    a.vm_quiet_seconds = 0 if mock else 60
    # A simulated smoke test must not block an independent device measurement. Take the
    # shared lock before creating the directory, so that a busy machine leaves none behind.
    with (contextlib.nullcontext() if mock else benchmark_lock()) as shared:
        a.out.mkdir(parents=True, exist_ok=False)
        with suite.session_lock(a.out) as own:
            capture(a, shared or own)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, suite.Refused) as e:
        sys.exit(str(e))
