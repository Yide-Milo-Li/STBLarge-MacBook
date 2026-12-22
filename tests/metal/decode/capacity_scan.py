"""Plan and supervise paired Metal capacity probes without loading the model in the parent."""
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from capacity_model import budget, estimate, read_model
from capacity_probe import WIDTH

CONTEXTS = (4096, 8192, 16384, 32768)
REQUIRED = {"swapins", "swapouts", "swap_used_mb", "compressions", "pressure_level"}


def plan(args, model, config):
    contexts = sorted(set(args.contexts or CONTEXTS))
    if not 2 * WIDTH <= contexts[0] <= contexts[-1] <= CONTEXTS[-1]:
        raise ValueError("--contexts must be between 16 and 32768")
    if args.tokens is not None and not 2 * WIDTH <= args.tokens <= contexts[0]:
        raise ValueError("--tokens must be between 16 and the smallest context")
    if min(args.capacities) <= 0 or max(args.capacities) >= 2**31 or args.most_slots < 0:
        raise ValueError("expected positive C int capacities and a nonnegative --most-slots")
    if not 0 <= args.warm_seconds < args.max_seconds or not math.isfinite(args.max_seconds):
        raise ValueError("expected finite 0 <= --warm-seconds < --max-seconds")
    for slots in sorted(set(args.capacities)):
        for context in contexts:
            for mtp in (False, True):
                cache = budget(model, mtp, args.prefetch_fill)
                status = "planned" if args.plan_only else "pending"
                if args.most_slots and slots > args.most_slots:
                    status = "above_limit"
                elif slots < cache["minimum_slots"]:
                    status = "below_minimum"
                elif slots > cache["total_slots"]:
                    # stbl_open would clamp this to the number of experts.
                    status = "above_store"
                yield dict(context=context, positions=args.tokens or context, mtp=mtp, capacity=slots, cache=cache,
                           estimated_bytes=estimate(model, config, context, slots, mtp, args.prefetch_fill),
                           status=status, fits=False if status == "below_minimum" else None)


def alarm(previous, now, warm):
    if REQUIRED - now.keys():
        return "missing_counters"
    if now["pressure_level"] != 1:
        return "pressure"
    if previous:
        if any(now[k] < previous[k] for k in ("swapins", "swapouts", "compressions")):
            return "counter_reset"
        if any(now[k] > previous[k] for k in ("swapins", "swapouts", "swap_used_mb")):
            return "swap"
    if warm and now["compressions"] > warm["compressions"]:
        return "compression"
    return None


def check_result(row, data):
    """Only count completed work with matching cache, position and draft evidence."""
    mtp, slots = row["mtp"], row["capacity"]
    fields = [data[k] for k in ("positions", "ready_main", "ready_mtp", "verified_proposals", "draft_rounds")]
    for group in ("main", "mtp"):
        fields.extend([data[group]["hits"], data[group]["misses"]])
    if not all(type(n) is int and n >= 0 for n in fields):
        return False
    if (data["positions"] != row["positions"] or data["ready_main"] + data["ready_mtp"] != slots or
            data["ready_main"] > row["cache"]["main_slots"] or data["ready_mtp"] > row["cache"]["mtp_slots"] or
            not re.fullmatch("[0-9a-f]{64}", data["continuation_sha256"])):
        return False
    if slots == row["cache"]["total_slots"] and (data["main"]["misses"] or data["mtp"]["misses"]):
        return False
    return (bool(data["main"]["hits"] + data["main"]["misses"]) and
            bool(data["mtp"]["hits"] + data["mtp"]["misses"]) == mtp and
            bool(data["draft_rounds"]) == mtp and bool(data["verified_proposals"]) == mtp)


def run_probe(args, report, row, sample, growth):
    case = {key: row[key] for key in ("context", "positions", "capacity", "mtp")}
    case.update(total_slots=row["cache"]["total_slots"], prefetch_fill=args.prefetch_fill, ids_sha256=report["ids_sha256"],
                **{key: report["model"][key] for key in ("vocab", "layers", "experts")})
    cmd = [sys.executable, "-B", str(Path(__file__).with_name("capacity_probe.py")), str(args.lib),
           str(Path(args.ckpt)), args.ids, json.dumps(case)]
    row["vm"] = vm = {"samples": 0}

    def observe():
        now = sample(pressure=True)
        vm["samples"] += 1
        for metric, key, select in (("peak_swap_used_mb", "swap_used_mb", max),
                                    ("peak_pressure_level", "pressure_level", max),
                                    ("least_free_pages", "free_pages", min),
                                    ("most_compressor_pages", "compressor_pages", max)):
            if key in now:
                vm[metric] = select(vm.get(metric, now[key]), now[key])
        return now

    first = vm["start"] = observe()
    reason = alarm(None, first, None)
    if reason:
        return reason
    warm = first if not args.warm_seconds else None
    previous = first
    start = time.monotonic()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    except OSError as exc:
        row["error"] = exc.strerror
        return "launch_error"
    try:
        while True:
            remaining = args.max_seconds - (time.monotonic() - start)
            if remaining <= 0:
                reason = "timeout"
                break
            try:
                stdout, stderr = proc.communicate(timeout=min(remaining, 1.0))
                break
            except subprocess.TimeoutExpired:
                if remaining <= 1:
                    reason = "timeout"
                    break
                now = observe()
                reason = alarm(previous, now, warm)
                if reason:
                    vm["alarm"] = now
                    break
                previous = now
                # A sample taken after process exit cannot start a warm window.
                if warm is None and time.monotonic() - start >= args.warm_seconds and proc.poll() is None:
                    warm = now
    finally:
        if proc.poll() is None:
            proc.kill()
        if reason or proc.returncode is None:
            stdout, stderr = proc.communicate()

    row.update(exit=proc.returncode, seconds=round(time.monotonic() - start, 3))
    end = observe()
    vm.update(end=end, warm=warm,
              growth_whole_run=growth(first, end), growth_after_warm=growth(warm, end) if warm else None)
    reason = reason or alarm(previous, end, warm)
    if proc.returncode:
        for path in (args.ckpt, args.ids, args.lib, Path.home()):
            stderr = stderr.replace(str(Path(path).absolute()), "<path>")
        row["error"] = stderr.strip()[-1000:] or f"probe exit {proc.returncode}"
        if re.search(r"capacity \d+ is below|no slot can be taken|cache buffer of|out of memory|alloc_shared|"
                     r"allocation failed|bad_alloc|context full|maxBufferLength|cannot allocate", stderr, re.I):
            return reason or "capacity_error"
        return reason or "probe_error"
    try:
        measured = json.loads(stdout)
        if not check_result(row, measured):
            return reason or "invalid_result"
    except (ValueError, KeyError, TypeError):
        return reason or "invalid_result"
    row["measured"] = measured
    if reason:
        return reason
    if warm is None:
        return "warmup_incomplete"
    return "fit" if row["positions"] == row["context"] else "short_probe"


def save(path, report):
    # Preserve the last complete JSON if a long run is interrupted.
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(report, out, indent=1, allow_nan=False)
        out.write("\n")
    Path(out.name).replace(path)


def scan(args, sample, output, growth):
    model, config = read_model(args.ckpt)
    args.warm_seconds = args.warm_seconds or 0.0
    runs = list(plan(args, model, config))
    source = Path(args.ids).read_bytes()
    ids = [int(x) for x in source.split()]
    if not ids or not all(0 <= token < model["vocab"] for token in ids):
        raise ValueError("expected nonempty in-vocabulary --ids")
    if not args.plan_only and not args.lib.is_file():
        raise ValueError("missing Metal --lib")
    physical = "" if args.plan_only else output(["sysctl", "-n", "hw.memsize"]).strip()
    memory = int(physical) if physical.isdigit() else None
    report = dict(schema_version=1, mode="plan" if args.plan_only else "metal_abi", model=model, physical_bytes=memory,
                  platform=sys.platform, ids_sha256=hashlib.sha256(source).hexdigest(),
                  prefetch_fill=args.prefetch_fill, warm_seconds=args.warm_seconds, max_seconds=args.max_seconds,
                  most_slots=args.most_slots, runs=runs, largest_fit={})
    args.json.touch(exist_ok=False)
    save(args.json, report)
    stop = None
    digests = {}
    for row in runs:
        context, mtp, slots = row["context"], row["mtp"], row["capacity"]
        if row["status"] == "pending":
            if stop:
                row.update(status="aborted", reason=stop)
            elif not memory:
                row["status"] = "missing_memory_size"
            elif row["estimated_bytes"]["subtotal"] >= memory:
                row["status"] = "capacity_error"
                row["error"] = "estimated buffers alone reach physical memory"
            else:
                print(f"starting context {context} mtp {int(mtp)} capacity {slots}", flush=True)
                row["status"] = run_probe(args, report, row, sample, growth)
            if row["status"] in ("fit", "short_probe"):
                digest = row["measured"]["continuation_sha256"]
                if digests.setdefault(context, digest) != digest:
                    row["status"] = "continuation_mismatch"
            if row["status"] == "fit":
                row["fits"] = True
                report["largest_fit"].setdefault(str(context), {})["mtp_on" if mtp else "mtp_off"] = slots
            elif row["status"] != "short_probe" and not stop:
                stop = row["status"]
                if stop in ("swap", "compression", "pressure", "capacity_error"):
                    row["fits"] = False
            save(args.json, report)
        print(f"context {context} mtp {int(mtp)} capacity {slots} minimum {row['cache']['minimum_slots']} "
              f"estimated subtotal {row['estimated_bytes']['subtotal']} bytes {row['status']}", flush=True)
    completed = any(r["status"] in ("fit", "short_probe", "planned") for r in runs)
    return 0 if completed and not stop and not any(r["status"] == "below_minimum" for r in runs) else 1
