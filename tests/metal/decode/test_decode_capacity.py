"""Host tests of the standalone decode and paired ABI capacity scans.

Usage: test_decode_capacity.py --tmp DIR
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "run_decode_capacity.py")
failures = 0
checks = 0

# The stand-in: a model of 100 experts. It logs its arguments, and misses after the warm-up what
# FAKE_MISSES gives for its capacity (default: none where it was told to preload, 7 elsewhere).
FAKE = r'''
import json, os, sys
argv = sys.argv[1:]
value = lambda name: argv[argv.index(name) + 1]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps(argv) + "\n")
if os.environ.get("FAKE_SLEEP"):
    import time
    time.sleep(float(os.environ["FAKE_SLEEP"]))
capacity, preload = int(value("--capacity")), "--preload" in argv
if preload and capacity < 100:
    sys.stderr.write("FAILED loading every expert: a cache of %d slots does not hold the store's 100 experts\n" % capacity)
    sys.exit(1)
if preload and os.environ.get("FAKE_OMIT_PRELOAD") != "1":
    print("decode preload slots 100 read_bytes 437452800 seconds 0.25")
misses = json.loads(os.environ.get("FAKE_MISSES", "{}")).get(str(capacity), 0 if preload else 7)
print(f"decode cache lookups 640 hits {640 - misses} prefetch_hits 0 misses {misses} stalled_layers 3 read_bytes 1 evictions 0 peak_pinned 4 quarantined 0")
for i, x in enumerate(argv):
    if x == "--window":
        name, lo, hi = argv[i + 1].split(":")
        if name == "warm" and os.environ.get("FAKE_OMIT_WARM") == "1":
            continue
        print(f"decode window {name} positions {lo} 40 wall us median 45000 mean 46000 p95 54000 p99 75000 gpu us median 29000 mean 29500 "
              f"read_wait us median 4200 mean 6100 p95 16000 p99 41000 lookups 320 hits {320 - misses} prefetch_hits 0 misses {misses} "
              f"late_hits 0 stalled_layers 3 read_bytes 1 prefetch_reads 0 wasted_prefetches 0 cancelled_reads 0")
print("PASS decode: 40 positions timed")
'''


def expect(ok, what):
    global failures, checks
    checks += 1
    if not ok:
        failures += 1
        print(f"FAIL: {what}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tmp", required=True)
    tmp = p.parse_args().tmp
    os.makedirs(tmp, exist_ok=True)
    fake, log, out = os.path.join(tmp, "fake_decode.py"), os.path.join(tmp, "calls.log"), os.path.join(tmp, "runs.json")
    with open(fake, "w", encoding="utf-8") as f:
        f.write(FAKE)
    # The script runs the tool directly, so the stand-in is started through a launcher of its own.
    launcher = os.path.join(tmp, "decode.cmd" if os.name == "nt" else "decode")
    with open(launcher, "w", encoding="utf-8") as f:
        f.write(f'@"{sys.executable}" "{fake}" %*\n' if os.name == "nt" else f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n')
    os.chmod(launcher, 0o755)

    def run(*options, misses=None, extra_env=None):
        for path in (log, out):
            if os.path.exists(path):
                os.remove(path)
        env = {**os.environ, "FAKE_LOG": log}
        if misses is not None:
            env["FAKE_MISSES"] = json.dumps(misses)
        if extra_env:
            env.update(extra_env)
        done = subprocess.run([sys.executable, "-B", SCRIPT, "--decode", launcher, "--kernels", "k", "d", "q", "--ckpt", "ckpt", "--ids", "ids",
                               "--tokens", "40", "--json", out, "--warm-seconds", "0", *options], capture_output=True, text=True, env=env)
        calls = [json.loads(line) for line in open(log, encoding="utf-8")] if os.path.exists(log) else []
        runs = json.load(open(out, encoding="utf-8"))["runs"] if os.path.exists(out) else []
        return done, calls, runs

    # The shares of 100 experts, the whole first: only that run preloads, and every run reports
    # the misses after its warm-up.
    done, calls, runs = run("--experts", "100", "--fractions", "1", "0.67", "0.4", "0.2", "--warm-positions", "8")
    expect(done.returncode == 0, f"the session failed: {done.stdout} {done.stderr}")
    expect([c[c.index("--capacity") + 1] for c in calls] == ["100", "67", "40", "20"], "the shares, rounded up")
    expect(["--preload" in c for c in calls] == [True, False, False, False], "only the capacity that holds every expert preloads")
    expect(all(c[c.index("--window") + 1] == "warm:8:0" for c in calls), "the window after the warm-up")
    expect([r["resident"] for r in runs] == [True, False, False, False] and runs[0]["preload"] == {"slots": 100, "read_bytes": 437452800, "seconds": 0.25}
           and "preload" not in runs[1], "what a run with every expert resident reports")
    expect([r["misses_after_warm"] for r in runs] == [0, 7, 7, 7], "the misses after the warm-up")
    expect("misses_after_warm 0" in done.stdout and "preload {" in done.stdout, "the run's line names them")

    # A machine that holds 40 slots: the two larger capacities are listed and not run, the one of 40 runs.
    done, calls, runs = run("--experts", "100", "--fractions", "1", "0.67", "0.4", "0.2", "--warm-positions", "8", "--most-slots", "40")
    expect(done.returncode == 0 and [c[c.index("--capacity") + 1] for c in calls] == ["40", "20"], "the capacities above the limit are not run")
    expect([("skipped" in r, r["capacity"]) for r in runs] == [(True, 100), (True, 67), (False, 40), (False, 20)] and
           "above the 40 slots" in runs[0]["skipped"] and "capacity 100 skipped" in done.stdout, "and are listed as skipped")

    # A machine that holds none of them measured nothing, which is no session.
    done, calls, runs = run("--experts", "100", "--fractions", "1", "0.67", "--most-slots", "10")
    expect(done.returncode == 1 and not calls and len(runs) == 2 and "no capacity was measured" in done.stderr, "a session that skipped everything")

    # A demand read where every expert is resident fails the session; elsewhere it is expected.
    done, _, runs = run("--experts", "100", "--fractions", "1", "0.4", "--warm-positions", "8", misses={"100": 2})
    expect(done.returncode == 1 and runs[0]["misses_after_warm"] == 2 and runs[0]["exit"] == 0, "a miss with every expert resident")
    done, _, runs = run("--experts", "100", "--fractions", "0.4", "--warm-positions", "8", misses={"40": 900})
    expect(done.returncode == 0 and runs[0]["misses_after_warm"] == 900, "misses of a cache that holds a share")

    # A share that is not a whole number of experts takes the next one: 33.5 of 100 is 34 slots.
    done, calls, _ = run("--experts", "100", "--fractions", "0.335", "0.33")
    expect(done.returncode == 0 and [c[c.index("--capacity") + 1] for c in calls] == ["34", "33"], "a share is rounded up")

    # Capacities as before: no preload without --experts, and none below it with.
    done, calls, runs = run("--capacities", "100", "30")
    expect(done.returncode == 0 and not any("--preload" in c or "--window" in c for c in calls) and
           [r["resident"] for r in runs] == [False, False] and "misses_after_warm" not in runs[0], "capacities without an expert count")
    done, calls, runs = run("--capacities", "120", "99", "--experts", "100")
    expect(done.returncode == 0 and ["--preload" in c for c in calls] == [True, False], "a capacity above the expert count preloads too")

    # Usage that is refused.
    for options, what in ((("--fractions", "1"), "shares without an expert count"),
                          (("--capacities", "10", "--fractions", "1", "--experts", "100"), "capacities and shares"),
                          ((), "neither"),
                          (("--experts", "100", "--fractions", "0"), "a share of nothing"),
                          (("--experts", "100", "--fractions", "1.5"), "a share above the whole")):
        done, calls, _ = run(*options)
        expect(done.returncode == 2 and not calls, f"{what}: status {done.returncode}")

    # Regression: --args=--any-shape passes a flag-like value cleanly through argparse.
    done, calls, _ = run("--experts", "100", "--fractions", "1", "--args=--any-shape")
    expect(done.returncode == 0 and "--any-shape" in calls[0], f"--args=--any-shape forwarded: {calls}")

    # Regression: missing warm window or preload output must not falsely prove residency.
    done, _, runs = run("--experts", "100", "--fractions", "1", "--warm-positions", "8", extra_env={"FAKE_OMIT_WARM": "1"})
    expect(done.returncode == 1 and "misses_after_warm" not in runs[0], "missing warm window fails residency proof")
    done, _, runs = run("--experts", "100", "--fractions", "1", "--warm-positions", "8", extra_env={"FAKE_OMIT_PRELOAD": "1"})
    expect(done.returncode == 1 and "preload" not in runs[0], "missing preload line fails residency proof")

    # A tool that does not start and Ctrl-C both end the script. A sampling thread left running
    # would keep the interpreter alive.
    base = ["--kernels", "k", "d", "q", "--ckpt", "ckpt", "--ids", "ids", "--tokens", "40", "--capacities", "30", "--json", out]
    try:
        done = subprocess.run([sys.executable, "-B", SCRIPT, "--decode", os.path.join(tmp, "no-such-tool"), *base], capture_output=True, text=True, timeout=30)
        expect(done.returncode != 0 and "FileNotFoundError" in done.stderr, "a tool that does not exist")
    except subprocess.TimeoutExpired:
        expect(False, "the script outlives a tool that does not start")
    if os.name != "nt":
        if os.path.exists(log):
            os.remove(log)
        # A background runner can leave SIGINT ignored in its children; a terminal does not.
        interruptible = ("import runpy, signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); "
                         "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")
        script = subprocess.Popen([sys.executable, "-B", "-c", interruptible, SCRIPT, "--decode", launcher, *base],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "FAKE_LOG": log, "FAKE_SLEEP": "60"})
        try:
            deadline = time.monotonic() + 30
            while not os.path.exists(log) and time.monotonic() < deadline:
                time.sleep(0.05)
            script.send_signal(signal.SIGINT)
            expect(script.wait(30) != 0, "an interrupted session")
        except subprocess.TimeoutExpired:
            expect(False, "the script outlives Ctrl-C")
        finally:
            script.kill()
            script.wait()

    # Regression: a run that ends before --warm-seconds must not report fits=True.
    sys.path.insert(0, HERE)
    import run_decode_capacity as cap
    real_sample = cap.sample
    seq = iter([
        {"pageouts": 0, "swapouts": 0, "compressions": 0, "decompressions": 0, "swapins": 0},
        {"pageouts": 1, "swapouts": 2, "compressions": 5, "decompressions": 0, "swapins": 0},
    ])
    cap.sample = lambda: next(seq)
    old_log = os.environ.get("FAKE_LOG")
    os.environ["FAKE_LOG"] = log
    try:
        cap_args = argparse.Namespace(decode=launcher, kernels=["k", "d", "q"], ckpt="ckpt", ids="ids", tokens=40, context=64,
                                      forced=0, experts=100, warm_positions=8, warm_seconds=60.0, max_seconds=30.0, args="")
        report = cap.run_capacity(cap_args, 100)
        expect(report["warm_reached"] is False and report["warm"] is None and report["growth_after_warm"] == {} and report["fits"] is None,
               f"unreached warm-up leaves fits unknown: {report}")

        # Regression: a sample can lack one counter. What is unknown is no fit, and what was read still counts.
        # The run is over before the watcher's first sample, so the first sample is also the warm-up's.
        cap_args.warm_seconds = 0.0
        full = {"compressions": 1, "swapouts": 0}
        for what, first, last, fits in (
                ("both counters still", full, full, True),
                ("both counters grown", full, {"compressions": 5, "swapouts": 2}, False),
                ("no counters", {}, {}, None),
                ("the last sample without swapouts", full, {"compressions": 1}, None),
                ("the last sample without compressions", full, {"swapouts": 0}, None),
                ("the warm-up sample without swapouts", {"compressions": 1}, full, None),
                ("the warm-up sample without compressions", {"swapouts": 0}, full, None),
                ("the last sample with the swap in use only", full, {"swap_used_mb": 0.0}, None),
                ("compressed, swapouts not read", full, {"compressions": 5}, False),
                ("swapped out, compressions not read", full, {"swapouts": 2}, False)):
            with patch.object(cap, "sample", side_effect=[first, last]):
                report = cap.run_capacity(cap_args, 100)
            expect(report["exit"] == 0 and report["warm_reached"] and report["fits"] is fits, f"{what}: {report}")
        # The stand-in fails when told to preload fewer than its 100 experts.
        cap_args.experts = 50
        for what, last, fits in (("both counters", full, False), ("no swapouts", {"compressions": 1}, False), ("no counters", {}, None)):
            with patch.object(cap, "sample", side_effect=[full, last]):
                report = cap.run_capacity(cap_args, 60)
            expect(report["exit"] == 1 and report["fits"] is fits, f"a failed run with {what}: {report}")
    finally:
        cap.sample = real_sample
        if old_log is None:
            os.environ.pop("FAKE_LOG", None)
        else:
            os.environ["FAKE_LOG"] = old_log

    if failures:
        print(f"{failures} of {checks} checks failed", file=sys.stderr)
        return 1
    print(f"decode capacity script tests passed ({checks} checks)")
    return subprocess.run([sys.executable, "-B", os.path.join(HERE, "test_capacity_scan.py")]).returncode


if __name__ == "__main__":
    sys.exit(main())
