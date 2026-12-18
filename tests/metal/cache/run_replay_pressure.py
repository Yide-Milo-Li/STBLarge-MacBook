#!/usr/bin/env python3
"""Replays a trace with and without another process holding memory, and records the effect.

  run_replay_pressure.py --replay BIN --hog BIN --build DIR --kernels FILE --trace FILE [--gib 8]
                         [--pair selected|scalar|gd] [--seed N] [--prefetch MODE] [--readers N]
                         [--capacity N] [--tokens N] [--warmup N] [--check-every N]
                         --ckpt DIR --f11 DIR [--f11res DIR] [--spec production|registry]

Five runs in a fresh directory under --build/pressure: a correctness and a timing run alone, the
same two while mem_hog holds --gib GiB of memory it keeps writing, and a timing run after it is
gone. Every run must pass check_replay_report.py, and the outputs of the two correctness runs must
be the same bytes. The token times are recorded, not judged: summary.json holds each timing run's
quantiles, their ratios to the run without the hog, and the system's paging counters around every
run (macOS: vm_stat and sysctl; elsewhere they are null). The reports already in --build must be
byte-identical afterwards.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import check_replay_report

RUNS = (("correct-alone", "correct", False), ("time-alone", "time", False), ("correct-pressure", "correct", True),
        ("time-pressure", "time", True), ("time-after", "time", False))
COUNTERS = ("pageins", "pageouts", "swapins", "swapouts", "compressions", "decompressions")
METRICS = ("wall_us", "gpu_us", "batch_us", "read_wait_us", "host_us")


def command_output(command):
    try:
        return subprocess.run(command, check=False, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def vm_snapshot():
    """The system's memory counters now, or None where vm_stat does not exist."""
    if platform.system() != "Darwin":
        return None
    text = command_output(["vm_stat"])
    size = re.search(r"page size of (\d+) bytes", text)
    names = {"free": "Pages free", "active": "Pages active", "inactive": "Pages inactive", "wired": "Pages wired down",
             "compressor": "Pages occupied by compressor", "stored_in_compressor": "Pages stored in compressor",
             "pageins": "Pageins", "pageouts": "Pageouts", "swapins": "Swapins", "swapouts": "Swapouts",
             "compressions": "Compressions", "decompressions": "Decompressions"}
    snapshot = {"page_bytes": int(size.group(1)) if size else None}
    for key, label in names.items():
        found = re.search(rf"^{re.escape(label)}:\s+(\d+)\.", text, re.MULTILINE)
        snapshot[key] = int(found.group(1)) if found else None
    swap = re.search(r"used = ([0-9.]+)M", command_output(["sysctl", "-n", "vm.swapusage"]))
    snapshot["swap_used_mb"] = float(swap.group(1)) if swap else None
    level = command_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip()
    snapshot["pressure_level"] = int(level) if level.isdigit() else None
    return snapshot


def counter_delta(before, after):
    if before is None or after is None:
        return None
    return {k: (after[k] - before[k] if before[k] is not None and after[k] is not None else None) for k in COUNTERS}


def protected_reports(build):
    return {p: p.read_bytes() for p in sorted(Path(build).glob("*.json"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--hog", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--gib", type=float, default=8.0)
    parser.add_argument("--pair", default="selected", choices=("selected", "scalar", "gd"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--prefetch", default="none")
    parser.add_argument("--readers", type=int, default=8)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--check-every", type=int)
    args, store = parser.parse_known_args()

    root = args.build / "pressure"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=root, prefix="run-"))
    print(f"Pressure reports in {directory}", flush=True)
    before = protected_reports(args.build)
    memsize = command_output(["sysctl", "-n", "hw.memsize"]).strip() if platform.system() == "Darwin" else ""

    shared = [*store, "--kernels", args.kernels, "--trace", args.trace, "--seed", args.seed, "--pair", args.pair,
              "--prefetch", args.prefetch, "--readers", args.readers]
    for option, value in (("--capacity", args.capacity), ("--tokens", args.tokens)):
        if value is not None:
            shared += [option, value]
    hog, hog_info, runs, problems = None, None, [], []
    try:
        for name, mode, pressed in RUNS:
            if pressed and hog is None:
                ready = directory / "hog-ready.json"
                hog = subprocess.Popen([str(args.hog), "--gib", str(args.gib), "--ready", str(ready)])
                deadline = time.monotonic() + 600
                while not ready.exists() and hog.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.2)
                if not ready.exists():
                    problems.append("mem_hog did not fill its memory")
                    break
                hog_info = json.loads(ready.read_text(encoding="utf-8"))
                print(f"mem_hog holds {hog_info['bytes']} bytes", flush=True)
            if not pressed and hog is not None:
                hog.terminate()
                hog.wait(timeout=60)
                hog = None
            if pressed and hog.poll() is not None:
                problems.append(f"{name}: mem_hog ended before the run")
                break
            report = directory / f"{name}.json"
            command = [args.replay, *shared, "--mode", mode, "--run-label", name, "--json", report]
            if mode == "time" and args.warmup is not None:
                command += ["--warmup", args.warmup]
            if mode == "correct" and args.check_every is not None:
                command += ["--check-every", args.check_every]
            vm_before = vm_snapshot()
            started = time.monotonic()
            status = subprocess.run([str(c) for c in command], check=False).returncode
            seconds = time.monotonic() - started
            vm_after = vm_snapshot()
            hog_alive = hog is not None and hog.poll() is None
            entry = {"name": name, "mode": mode, "pressure": pressed, "exit_status": status, "seconds": round(seconds, 3),
                     "report": report.name, "report_sha256": None, "vm_before": vm_before, "vm_after": vm_after,
                     "vm_delta": counter_delta(vm_before, vm_after)}
            found = [] if status == 0 else [f"exit status {status}"]
            if pressed and not hog_alive:
                found.append("mem_hog ended during the run")
            try:
                data = report.read_bytes()
                text = data.decode("utf-8")
                entry["report_sha256"] = hashlib.sha256(data).hexdigest()
                found += check_replay_report.check_text(text, mode, args.pair)[0]
                parsed = json.loads(text)
                entry["cache"] = {k: parsed["cache"][k] for k in ("lookups", "hits", "demand_misses", "loads", "failed_loads",
                                                                 "read_bytes", "read_us_per_load", "crc_us_per_load")}
                if mode == "correct":
                    entry["last_output_sha256"] = parsed["correctness"]["last_output_sha256"]
                    entry["layers_compared"] = parsed["correctness"]["layers_compared"]
                else:
                    summary = parsed["timing"]["summary"]
                    entry["timed_tokens"] = parsed["timing"]["timed_tokens"]
                    entry["summary"] = {m: {q: summary[m][q] for q in ("p50", "p95", "max")} for m in METRICS}
                    entry["rates"] = parsed["timing"]["rates"]
                    entry["power_source"] = parsed["environment"].get("power_source")
                    entry["thermal_state_end"] = parsed["environment"].get("thermal_state_end")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                found.append(f"unreadable report: {exc!r}")
            runs.append(entry)
            problems += [f"{name}: {e}" for e in found]
            print(f"{name}: {'FAIL' if found else 'PASS'} ({seconds:.1f} s)", flush=True)
    finally:
        if hog is not None:
            hog.terminate()
            try:
                hog.wait(timeout=60)
            except subprocess.TimeoutExpired:
                hog.kill()
    by_name = {r["name"]: r for r in runs}
    outputs_equal = None
    if "correct-alone" in by_name and "correct-pressure" in by_name:
        a, b = by_name["correct-alone"].get("last_output_sha256"), by_name["correct-pressure"].get("last_output_sha256")
        outputs_equal = a is not None and a == b
        if not outputs_equal:
            problems.append("the outputs under pressure are not the outputs without it")
    if len(runs) != len(RUNS):
        problems.append(f"{len(runs)} of {len(RUNS)} runs were made")

    def ratio(run, metric, q):
        base, other = by_name.get("time-alone", {}).get("summary"), by_name.get(run, {}).get("summary")
        if not base or not other or base[metric][q] <= 0:
            return None
        return round(other[metric][q] / base[metric][q], 4)

    effect = {f"{run}_{metric}_{q}_ratio": ratio(run, metric, q) for run in ("time-pressure", "time-after")
              for metric in ("wall_us", "gpu_us", "read_wait_us") for q in ("p50", "p95")}
    unchanged = protected_reports(args.build) == before
    if not unchanged:
        problems.append("an earlier report in the build directory changed")
    summary = {
        "schema_version": 1,
        "kind": "phase3_replay_pressure",
        "passed": not problems,
        "written_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "memory_bytes": int(memsize) if memsize.isdigit() else None,
        "hog": {"gib": args.gib, "bytes": hog_info["bytes"] if hog_info else None,
                "fill_seconds": hog_info["fill_seconds"] if hog_info else None},
        "parameters": {"pair": args.pair, "seed": args.seed, "prefetch": args.prefetch, "readers": args.readers,
                       "capacity": args.capacity, "tokens": args.tokens, "warmup": args.warmup, "check_every": args.check_every},
        "outputs_equal": outputs_equal,
        "effect": effect,
        "protected_reports_unchanged": unchanged,
        "problems": problems,
        "runs": runs,
    }
    temporary = directory / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, directory / "summary.json")
    for problem in problems:
        print(f"FAIL {problem}", file=sys.stderr)
    if problems:
        sys.exit(f"test-pressure: FAIL ({len(problems)} problems)")
    alone, pressed = by_name["time-alone"]["summary"]["wall_us"], by_name["time-pressure"]["summary"]["wall_us"]
    print(f"test-pressure: PASS (outputs unchanged; wall p50 {alone['p50']:.0f} -> {pressed['p50']:.0f} us, "
          f"p95 {alone['p95']:.0f} -> {pressed['p95']:.0f} us with {args.gib:g} GiB held)")


if __name__ == "__main__":
    main()
