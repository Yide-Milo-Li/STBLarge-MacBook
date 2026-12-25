"""Capture one strict Qwen4 hybrid prefill session with same-open parity and fresh ABBA workers."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from time import perf_counter, time_ns
import uuid

import capacity_model
import prefill_bf16 as bf16
from check_prefill_profile import require
from draft_experiment_analysis import count
from prefill_arms import Once, add_arm, check_library
import prefill_cases as cases
import prefill_hybrid as hybrid
from prefill_profile import benchmark_lock, environment
import run_suite_session as suite


SCHEMA = "stbl-metal-prefill-hybrid-abba-2"
TAILS = (8, 16, 32, 64, 128)
MODES = {"off": [False], "on": [True], "both": [False, True]}
CONTROLS = ("STBL_", "P5_", "MOCK_", "DYLD_", "METAL_", "MTL_", "SUITE_")


def plan(ids, model, config, fixture):
    """No warm history, short-tail targets or adjustable native decode windows in this experiment."""
    for key in ("context", "window", "capacity", "span_cap", "budget", "prefix"):
        count(config[key], 0, 2**64 - 1)
    tails = config["tails"]
    require(config["mode"] == "abba" and not config["prefix"] and config["pending"] is False and
            config["window"] == (2 if fixture else 128) and config["capacity"] == (80 if fixture else 0) and
            isinstance(tails, list) and all(type(t) is int and (fixture or t in TAILS) for t in tails),
            "invalid ABBA settings, tails, capacity or decode width")
    arms, skipped = hybrid.validate(ids, model["vocab"], config)
    hybrid.settings(config, False)  # Also verify canonical switch names before scheduling a worker.
    groups = []
    for tail in tails:
        candidate, split = f"hybrid:{tail}", f"split-layer:{tail}"
        if candidate not in arms:
            continue
        groups.append(dict(tail=tail, A="chunked", B=candidate))
        if split in arms:
            groups.extend([dict(tail=tail, A="layer", B=split), dict(tail=tail, A=split, B=candidate)])
        else:
            # With no same-cut layer control this comparison includes the cost of the split.
            groups.append(dict(tail=tail, A="layer", B=candidate))
    require(groups, "no eligible hybrid suffix")
    jobs = []
    for mtp in MODES[config["mtp"]]:
        jobs.append(dict(mtp=mtp, arm="parity"))
        for group in groups:
            jobs.extend(dict(mtp=mtp, **group, index=i, side=s, arm=group[s]) for i, s in enumerate("ABBA"))
    return dict(arms={k: v for k, v in arms.items() if not k.startswith("short-tail:")},
                skipped={k: v for k, v in skipped.items() if not k.startswith("short-tail:")}, jobs=jobs)


def launch_settings(env):
    # Check the absolute shader root in the worker. Never put its local path into the archive.
    return {k: v for k, v in env.items() if k != "STBL_METAL_ROOT" and
            (k.startswith(CONTROLS) or k == "OPENBLAS_NUM_THREADS")}


def expected_launch(config, mtp, fixture):
    flags = dict(hybrid.settings(config, mtp), OPENBLAS_NUM_THREADS="1")
    if fixture:
        flags.update(STBL_METAL_ANY_SHAPE="1", MOCK_KERNEL_SHA="1")
    return flags


def manifest(a, fixture):
    model, _ = capacity_model.read_model(a.ckpt)
    ids, source = hybrid.read_input(a.ckpt, a.ids, a.source)
    config = dict(mode="abba", window=2 if fixture else 128, capacity=80 if fixture else 0, prefix=0,
                  pending=False, context=a.context, budget=a.budget, tails=a.tails, mtp=a.mtp,
                  arm=a.arm or "layer", span_cap=a.span_cap, **bf16.fields(vars(a)))
    schedule = plan(ids, model, config, fixture)
    check_library(a.lib, config["arm"])
    bf16.check_library(config, a.lib)
    check_library(a.lib, "short-tail=1+span-cap=16")
    require(b"STBL_METAL_PREFILL_TRACE_FILE" not in a.lib.read_bytes(), "use the ordinary library without tracing")
    build = cases.fingerprint(a.ckpt, a.lib, fixture)
    m = dict(schema=SCHEMA, session=uuid.uuid4().hex, config=config, input=source, model=model,
             build=build, host=suite.host(a), compiler=a.compiler, readers=8, os_file_cache="uncontrolled",
             timing_fields=list(cases.TIMING), **schedule)
    (a.out / "input.ids").write_bytes(a.ids.read_bytes())
    suite.write(a.out / "ids.json", ids)
    suite.write(a.out / "manifest.json", m)
    return m


def capture(a, lock):
    from check_prefill_hybrid import Session, check, explain, seal
    fixture = a.source == "fixture"
    attempts = []
    a.out.mkdir(parents=True, exist_ok=False)
    journal = a.out / "attempts.json"
    suite.write(journal, attempts)
    try:
        m = manifest(a, fixture)
        session = Session(a.out)
        require(suite.digest(m) == session.identity, "changed manifest")
    except (OSError, ValueError, KeyError, suite.Refused) as exc:
        suite.write(a.out / "refused.json", dict(refused=explain(exc)))
        raise

    for arm, reason in m["skipped"].items():
        print(f"SKIP {arm}: {reason}")
    for i, job in enumerate(m["jobs"]):
        print(f"{i + 1}/{len(m['jobs'])} {job}", flush=True)
        row = dict(seq=i, job=job, manifest=session.identity, started_ns=time_ns(), start=perf_counter())
        attempts.append(row)
        suite.write(journal, attempts)
        env = environment(dict(case=dict(m["config"], mtp=job["mtp"]), arm="P"), None, fixture, None)
        env.update(expected_launch(m["config"], job["mtp"], fixture))
        cmd = [sys.executable, "-B", str(Path(__file__).with_name("prefill_hybrid_worker.py")),
               str(a.ckpt), str(a.lib), str(a.out), str(i), str(os.getpid())]
        log, raw = (a.out / f"{i:03}.{ext}" for ext in ("log", "json"))

        def ready():
            if not fixture:
                row["host_before"] = suite.host(a)
                session.match_host(row["host_before"])

        try:
            row["health"], _ = suite.measured(a, cmd, env, log, ready=ready, lock=lock)
            if not fixture:
                # The next worker would wait for a competitor that started during this one and leave no trace of it.
                # Count the processes. Their command lines can hold private paths.
                row["busy_after"] = len(suite.busy(a.busy))
                row["host_after"] = suite.host(a)
            require(cases.fingerprint(a.ckpt, a.lib, fixture) == m["build"] and
                    suite.sha256_file(a.ids) == m["input"]["file_sha256"], "build, checkpoint or input changed")
            row["verified_build"] = suite.digest(m["build"])
        except (OSError, ValueError, suite.Refused) as exc:
            row["refused"] = explain(exc)
            raise
        finally:
            row.update(finished_ns=time_ns(), end=perf_counter())
            for path in (log, raw):
                if path.is_file():
                    row[path.suffix[1:]] = suite.sha256_file(path)
            suite.write(journal, attempts)
        # Stop on the first invalid observation. Even the last worker needs exit and host evidence.
        session.accept(i, row)

    suite.write(a.out / "complete.json", seal(a.out))
    result = check(a.out)
    print(f"{result['status']}: {len(attempts)} workers, {len(result['groups'])} groups. No qualification.")
    return result["status"] != "regression"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ckpt", "lib", "ids", "out"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True, action=Once)
    p.add_argument("--source", choices=("fixture", *cases.MIXES), required=True, action=Once)
    p.add_argument("--context", type=hybrid.decimal, required=True, action=Once)
    p.add_argument("--tails", type=hybrid.decimal, nargs="+", action=Once)
    p.add_argument("--mtp", choices=MODES, action=Once)
    p.add_argument("--budget", type=hybrid.decimal, action=Once)
    p.add_argument("--span-cap", type=hybrid.decimal, action=Once)
    p.add_argument("--compiler", action=Once, help="compiler version and build flags without local paths")
    add_arm(p)
    a = bf16.parse_args(p)
    fixture = a.source == "fixture"
    if sys.platform == "win32":
        p.error("capture needs Linux or macOS. Use WSL for the fixture")
    if not fixture and (sys.platform != "darwin" or not (a.compiler or "").strip()):
        p.error("production capture needs macOS and --compiler")
    a.tails = a.tails or list(TAILS)
    a.mtp = a.mtp or "both"
    a.budget = 64 << 20 if a.budget is None else a.budget
    a.span_cap = a.span_cap or 0
    a.compiler = a.compiler or "mock"
    a.root, a.busy = str(cases.ROOT), suite.BUSY
    a.allow_battery = a.allow_changes = a.allow_busy = fixture
    a.quiet_seconds, a.vm_quiet_seconds = (0, 0) if fixture else (600, 60)
    with (nullcontext() if fixture else benchmark_lock()) as lock:
        if not capture(a, lock):
            sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, suite.Refused) as exc:
        sys.exit(str(exc))
