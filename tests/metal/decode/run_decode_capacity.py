"""Decodes the same tokens at several capacities of the expert cache and records what the system's
memory did meanwhile, to find the largest capacity the machine holds with the whole model loaded.

  run_decode_capacity.py --decode BIN --kernels K D Q --ckpt DIR --ids FILE --tokens N --context N
                         --capacities 6857 6144 ... --json OUT [--warm-seconds 120] [--max-seconds 1800]
                         [--hog BIN --hog-gib 8] [--forced N] [--args "further options of decode"]
  run_decode_capacity.py ... --experts 10240 --fractions 1 0.67 0.4 0.2 [--most-slots N] [--warm-positions N]
  run_decode_capacity.py --lib LIB --ckpt DIR --ids FILE --capacities N ... --json OUT
                         [--contexts 4096 8192 16384 32768] [--prefetch-fill] [--plan-only]

With --lib, scan the Metal ABI with MTP off and on in separate processes. Each run fills its
context unless --tokens limits the probe. See docs/metal/phase5-capacity.md for the fit criteria.

With --decode each capacity is one run of tests/metal/decode/decode.cpp in its time mode. vm_stat and
vm.swapusage are sampled every five seconds (macOS; elsewhere the samples are empty). A run's
counters are reported from its start and from --warm-seconds in, when the cache has filled: a
capacity fits when nothing was compressed or swapped out after that point. With --hog, mem_hog
holds --hog-gib GiB beside every run.

With --experts, the model's count of main experts, the capacities may be given as --fractions of
it (rounded up), and a capacity that holds them all runs with decode's --preload: every expert is
loaded before the first token and the run fails if it reads one on demand. --warm-positions N
reports the demand misses of the positions from N on, which must be none where every expert is
resident. --most-slots N leaves out the capacities above N and lists them as skipped, so the
command of a larger machine can be tried on one that holds only some of them.
"""
import argparse
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from prefill_arms import add_arm, arm_settings
import prefill_bf16 as bf16

COUNTERS = {"pageins": "Pageins", "pageouts": "Pageouts", "swapins": "Swapins", "swapouts": "Swapouts",
            "compressions": "Compressions", "decompressions": "Decompressions",
            "free_pages": "Pages free", "compressor_pages": "Pages occupied by compressor"}


def output(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def sample(pressure=False):
    """The system's memory counters now. Empty where vm_stat does not exist."""
    text = output(["vm_stat"])
    out = {}
    for key, label in COUNTERS.items():
        m = re.search(re.escape(label) + r":\s+(\d+)", text)
        if m:
            out[key] = int(m.group(1))
    swap = re.search(r"used\s*=\s*(\d+(?:[.,]\d+)?)M", output(["sysctl", "-n", "vm.swapusage"]))
    if swap:
        out["swap_used_mb"] = float(swap.group(1).replace(",", "."))  # sysctl uses the locale's decimal sign
    if pressure:
        page = re.search(r"page size of (\d+) bytes", text)
        if page:
            out["page_bytes"] = int(page.group(1))
        level = output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip()
        if level.isdigit():
            out["pressure_level"] = int(level)
    return out


def growth(a, b):
    return {k: b[k] - a[k] for k in ("pageouts", "swapouts", "compressions", "decompressions", "swapins") if k in a and k in b}


def run_capacity(args, capacity):
    cmd = [args.decode, *args.kernels, "--ckpt", args.ckpt, "--ids", args.ids, "--mode", "time", "--tokens", str(args.tokens),
           "--context", str(args.context), "--capacity", str(capacity)]
    if args.forced:
        cmd += ["--forced", str(args.forced)]
    resident = bool(args.experts) and capacity >= args.experts
    if resident:
        cmd.append("--preload")
    if args.warm_positions:
        cmd += ["--window", f"warm:{args.warm_positions}:0"]
    cmd += shlex.split(args.args)
    start = time.monotonic()
    # Capture an initial baseline before launching decode so fast runs still have start/end samples.
    samples = [(start, sample())]
    stop = threading.Event()

    def watch():
        while not stop.wait(5.0):
            samples.append((time.monotonic(), sample()))

    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=args.max_seconds)
    except subprocess.TimeoutExpired as late:
        # A capacity the machine cannot hold thrashes: end the run and report it as one that failed.
        done = subprocess.CompletedProcess(cmd, -9, late.stdout or "", f"stopped after {args.max_seconds} s")
        if isinstance(done.stdout, bytes):
            done.stdout = done.stdout.decode(errors="replace")
    finally:  # also after Ctrl-C or a tool that does not start: the interpreter waits for the thread
        stop.set()
        watcher.join()
    samples.append((time.monotonic(), sample()))
    seconds = time.monotonic() - start
    lines = [line for line in done.stdout.splitlines() if line.startswith(("decode ", "PASS"))]
    # Require a pre-end sample at or after warm_seconds so short runs cannot compare end to end.
    warm = next((s for t, s in samples[:-1] if t - start >= args.warm_seconds), None)
    first, last = samples[0][1], samples[-1][1]
    after_warm = growth(warm, last) if warm is not None else {}
    report = {
        "capacity": capacity, "exit": done.returncode, "seconds": round(seconds, 1), "samples": len(samples),
        "start": first, "warm_reached": warm is not None, "warm": warm, "end": last,
        "growth_whole_run": growth(first, last), "growth_after_warm": after_warm,
        "least_free_pages": min((s.get("free_pages", 0) for _, s in samples), default=0),
        "most_compressor_pages": max((s.get("compressor_pages", 0) for _, s in samples), default=0),
        "most_swap_used_mb": max((s.get("swap_used_mb", 0.0) for _, s in samples), default=0.0),
        "decode": [line for line in lines if not line.startswith("decode token ")],
        "stderr": done.stderr[-600:],
    }
    # vm_stat can fail or leave out a line, so either counter may be missing. One that grew, or a failed
    # run, is an answer. That the capacity fits takes both. Without either (not macOS) there is none.
    grown = [after_warm[k] for k in ("compressions", "swapouts") if k in after_warm]
    if grown and (done.returncode != 0 or any(grown)):
        report["fits"] = False
    else:
        report["fits"] = True if len(grown) == 2 else None
    report["resident"] = resident
    preload = next((line.split() for line in lines if line.startswith("decode preload ")), None)
    if preload:
        report["preload"] = {"slots": int(preload[3]), "read_bytes": int(preload[5]), "seconds": float(preload[7])}
    warm_line = next((line.split() for line in lines if line.startswith("decode window warm ")), None)
    if warm_line:
        report["misses_after_warm"] = int(warm_line[warm_line.index("misses") + 1])
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--decode")
    mode.add_argument("--lib", type=Path, help="Metal C API library for a paired MTP scan")
    p.add_argument("--kernels", nargs=3)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--tokens", type=int)
    p.add_argument("--context", type=int)
    p.add_argument("--contexts", type=int, nargs="+", help="ABI contexts up to 65536, default 4096 8192 16384 32768")
    p.add_argument("--prefetch-fill", action="store_true", help="reserve and enable one shared ABI prefetch round")
    p.add_argument("--layer-prefill-bytes", type=int, help="require layer-wise ABI prefill with this span budget")
    add_arm(p)
    p.add_argument("--plan-only", action="store_true", help="write ABI estimates without opening the library")
    p.add_argument("--forced", type=int, default=0)
    p.add_argument("--capacities", type=int, nargs="+")
    p.add_argument("--expect-default", action="store_true",
                   help="pass zero slots to stbl_open and verify it selects the single requested capacity")
    p.add_argument("--experts", type=int, default=0, help="the model's main experts: a capacity that holds them all preloads")
    p.add_argument("--fractions", type=float, nargs="+", help="capacities as shares of --experts")
    p.add_argument("--most-slots", type=int, default=0, help="skip the capacities above this")
    p.add_argument("--warm-positions", type=int, default=0, help="count the demand misses from this position on")
    p.add_argument("--warm-seconds", type=float, help="default 120 for --decode, 0 for --lib")
    p.add_argument("--vm-quiet-seconds", type=int, default=0,
                   help="wait for stable VM counters before each ABI probe (0 disables)")
    p.add_argument("--max-seconds", type=float, default=1800.0)
    p.add_argument("--args", default="")
    p.add_argument("--hog")
    p.add_argument("--hog-gib", type=float, default=0.0)
    p.add_argument("--json", type=Path, required=True)
    bf16.add_option(p)
    args = p.parse_args(argv)
    if args.lib:
        bf16.resolve(p, args)
    elif args.bf16_tiles is not None:
        p.error("--bf16-tiles requires --lib")
    if args.arm:
        if not args.lib:
            p.error("--arm requires --lib")
        try:
            arm_settings(args.arm, args.layer_prefill_bytes or 0)
        except ValueError as exc:
            p.error(str(exc))
    if not 0 <= args.vm_quiet_seconds <= 600 or (args.vm_quiet_seconds and (not args.lib or args.plan_only)):
        p.error("--vm-quiet-seconds needs a live --lib scan and accepts 0 to 600 seconds")
    if args.layer_prefill_bytes is not None and (not args.lib or not 0 < args.layer_prefill_bytes < 2**64):
        p.error("--layer-prefill-bytes requires --lib and a positive uint64 byte count")
    if args.expect_default and (not args.lib or len(args.capacities or []) != 1):
        p.error("--expect-default needs --lib and one expected value in --capacities")
    if args.lib:
        if not args.capacities or args.fractions or args.experts or args.kernels or args.context is not None or (
                args.forced or args.warm_positions or args.args or args.hog or args.hog_gib):
            p.error("--lib needs --capacities and does not accept standalone decode options")
        from capacity_scan import scan
        try:
            return scan(args, sample, output, growth)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            p.error(str(exc))
    if not args.kernels or args.tokens is None or args.contexts or args.prefetch_fill or args.plan_only:
        p.error("--decode needs --kernels and --tokens and does not accept ABI scan options")
    if args.context is None:
        args.context = 8192
    if args.warm_seconds is None:
        args.warm_seconds = 120.0
    if bool(args.capacities) == bool(args.fractions) or (args.fractions and not args.experts):
        p.error("give --capacities, or --fractions with --experts")
    if args.fractions:
        if not all(0 < f <= 1 for f in args.fractions):
            p.error("--fractions takes shares above 0 and up to 1")
        args.capacities = [math.ceil(f * args.experts - 1e-9) for f in args.fractions]

    hog = None
    hog_dir = None
    reports = []
    try:
        if args.hog and args.hog_gib > 0:
            hog_dir = tempfile.mkdtemp()
            ready = Path(hog_dir) / "hog.ready"
            hog = subprocess.Popen([args.hog, "--gib", str(args.hog_gib), "--ready", str(ready)])
            deadline = time.monotonic() + 300
            while not ready.exists():
                if hog.poll() is not None or time.monotonic() > deadline:
                    sys.exit("mem_hog did not come up")
                time.sleep(0.5)
        for capacity in args.capacities:
            if args.most_slots and capacity > args.most_slots:
                reports.append({"capacity": capacity, "skipped": f"above the {args.most_slots} slots this machine was given"})
                print(f"capacity {capacity} skipped: above {args.most_slots} slots", flush=True)
                args.json.write_text(json.dumps({"runs": reports}, indent=1) + "\n")
                continue
            report = run_capacity(args, capacity)
            report["held_elsewhere_gib"] = args.hog_gib if hog else 0.0
            reports.append(report)
            print(f"capacity {capacity} exit {report['exit']} seconds {report['seconds']} fits {report['fits']} "
                  f"after_warm {report['growth_after_warm']} swap_mb {report['most_swap_used_mb']}"
                  + (f" preload {report['preload']}" if "preload" in report else "")
                  + (f" misses_after_warm {report['misses_after_warm']}" if "misses_after_warm" in report else ""), flush=True)
            args.json.write_text(json.dumps({"runs": reports}, indent=1) + "\n")
    finally:
        if hog:
            hog.terminate()
            hog.wait()
        if hog_dir:
            shutil.rmtree(hog_dir, ignore_errors=True)
    ran = [r for r in reports if "skipped" not in r]
    # Where every expert is resident, preload must have been reported and any requested warm window
    # must explicitly report zero demand misses.
    proved = all(
        "preload" in r and (not args.warm_positions or ("misses_after_warm" in r and r["misses_after_warm"] == 0))
        for r in ran if r["resident"]
    )
    if not ran:
        print("no capacity was measured", file=sys.stderr)
    return 0 if ran and all(r["exit"] == 0 for r in ran) and proved else 1


if __name__ == "__main__":
    sys.exit(main())
