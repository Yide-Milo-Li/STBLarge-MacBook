"""Decodes the same tokens at several capacities of the expert cache and records what the system's
memory did meanwhile, to find the largest capacity the machine holds with the whole model loaded.

  run_decode_capacity.py --decode BIN --kernels K D Q --ckpt DIR --ids FILE --tokens N --context N
                         --capacities 6857 6144 ... --json OUT [--warm-seconds 120] [--max-seconds 1800]
                         [--hog BIN --hog-gib 8] [--forced N] [--args "further options of decode"]

Each capacity is one run of tests/metal/decode/decode.cpp in its time mode. vm_stat and
vm.swapusage are sampled every five seconds (macOS; elsewhere the samples are empty). A run's
counters are reported from its start and from --warm-seconds in, when the cache has filled: a
capacity fits when nothing was compressed or swapped out after that point. With --hog, mem_hog
holds --hog-gib GiB beside every run.
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

COUNTERS = {"pageins": "Pageins", "pageouts": "Pageouts", "swapins": "Swapins", "swapouts": "Swapouts",
            "compressions": "Compressions", "decompressions": "Decompressions",
            "free_pages": "Pages free", "compressor_pages": "Pages occupied by compressor"}


def output(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def sample():
    """The system's memory counters now. Empty where vm_stat does not exist."""
    text = output(["vm_stat"])
    out = {}
    for key, label in COUNTERS.items():
        m = re.search(re.escape(label) + r":\s+(\d+)", text)
        if m:
            out[key] = int(m.group(1))
    swap = re.search(r"used = ([0-9.]+)M", output(["sysctl", "-n", "vm.swapusage"]))
    if swap:
        out["swap_used_mb"] = float(swap.group(1))
    return out


def growth(a, b):
    return {k: b[k] - a[k] for k in ("pageouts", "swapouts", "compressions", "decompressions", "swapins") if k in a and k in b}


def run_capacity(args, capacity):
    cmd = [args.decode, *args.kernels, "--ckpt", args.ckpt, "--ids", args.ids, "--mode", "time", "--tokens", str(args.tokens),
           "--context", str(args.context), "--capacity", str(capacity)]
    if args.forced:
        cmd += ["--forced", str(args.forced)]
    cmd += shlex.split(args.args)
    samples, stop = [], threading.Event()

    def watch():
        while not stop.is_set():
            samples.append((time.monotonic(), sample()))
            stop.wait(5.0)

    start = time.monotonic()
    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=args.max_seconds)
    except subprocess.TimeoutExpired as late:
        # A capacity the machine cannot hold thrashes: end the run and report it as one that failed.
        done = subprocess.CompletedProcess(cmd, -9, late.stdout or "", f"stopped after {args.max_seconds} s")
        if isinstance(done.stdout, bytes):
            done.stdout = done.stdout.decode(errors="replace")
    stop.set()
    watcher.join()
    samples.append((time.monotonic(), sample()))
    seconds = time.monotonic() - start
    lines = [line for line in done.stdout.splitlines() if line.startswith(("decode ", "PASS"))]
    warm = next((s for t, s in samples if t - start >= args.warm_seconds), samples[-1][1])
    first, last = samples[0][1], samples[-1][1]
    report = {
        "capacity": capacity, "exit": done.returncode, "seconds": round(seconds, 1), "samples": len(samples),
        "start": first, "warm": warm, "end": last,
        "growth_whole_run": growth(first, last), "growth_after_warm": growth(warm, last),
        "least_free_pages": min((s.get("free_pages", 0) for _, s in samples), default=0),
        "most_compressor_pages": max((s.get("compressor_pages", 0) for _, s in samples), default=0),
        "most_swap_used_mb": max((s.get("swap_used_mb", 0.0) for _, s in samples), default=0.0),
        "decode": [line for line in lines if not line.startswith("decode token ")],
        "stderr": done.stderr[-600:],
    }
    after = report["growth_after_warm"]
    # Without counters (not macOS) the question has no answer.
    report["fits"] = (done.returncode == 0 and after["compressions"] == 0 and after["swapouts"] == 0) if "compressions" in after else None
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--decode", required=True)
    p.add_argument("--kernels", nargs=3, required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--forced", type=int, default=0)
    p.add_argument("--capacities", type=int, nargs="+", required=True)
    p.add_argument("--warm-seconds", type=float, default=120.0)
    p.add_argument("--max-seconds", type=float, default=1800.0)
    p.add_argument("--args", default="")
    p.add_argument("--hog")
    p.add_argument("--hog-gib", type=float, default=0.0)
    p.add_argument("--json", type=Path, required=True)
    args = p.parse_args()

    hog = None
    ready = Path(tempfile.mkdtemp()) / "hog.ready"
    reports = []
    try:
        if args.hog and args.hog_gib > 0:
            hog = subprocess.Popen([args.hog, "--gib", str(args.hog_gib), "--ready", str(ready)])
            deadline = time.monotonic() + 300
            while not ready.exists():
                if hog.poll() is not None or time.monotonic() > deadline:
                    sys.exit("mem_hog did not come up")
                time.sleep(0.5)
        for capacity in args.capacities:
            report = run_capacity(args, capacity)
            report["held_elsewhere_gib"] = args.hog_gib if hog else 0.0
            reports.append(report)
            print(f"capacity {capacity} exit {report['exit']} seconds {report['seconds']} fits {report['fits']} "
                  f"after_warm {report['growth_after_warm']} swap_mb {report['most_swap_used_mb']}", flush=True)
            args.json.write_text(json.dumps({"runs": reports}, indent=1) + "\n")
    finally:
        if hog:
            hog.terminate()
            hog.wait()
    return 0 if all(r["exit"] == 0 for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
