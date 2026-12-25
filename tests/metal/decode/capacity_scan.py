"""Plan and supervise paired Metal capacity probes without loading the model in the parent."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from capacity_model import budget, estimate, read_model
from capacity_probe import SAMPLE_SECONDS, WIDTH, validate_prefill
from cache_policy import OTHER_SLOTS, m5_defaults, m5_pro_48g
from prefill_arms import arm_settings, check_library
import prefill_bf16 as bf16
from vm_quiet import wait_for_vm_quiet

CONTEXTS = (4096, 8192, 16384, 32768)
MAX_CONTEXT = 65536  # Opt in to the server context. Keep the default sweep unchanged.
SCAN_SCHEMA = 4
ARM_SCHEMA = 5
REQUIRED = {"swapins", "swapouts", "swap_used_mb", "compressions", "pressure_level"}
COMPLETE = ("fit", "short_probe", "simulated", "observed")


def plan(args, model, config):
    contexts = sorted(set(args.contexts or CONTEXTS))
    if not 2 * WIDTH <= contexts[0] <= contexts[-1] <= MAX_CONTEXT:
        raise ValueError(f"--contexts must be between {2 * WIDTH} and {MAX_CONTEXT}")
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
                sizes = estimate(model, config, context, slots, mtp, args.prefetch_fill)
                if args.layer_prefill_bytes:
                    if (args.tokens or context) <= 2 * WIDTH:
                        raise ValueError("a layer-wise probe needs more than 16 total positions")
                    sizes["span_budget"] = args.layer_prefill_bytes
                    sizes["subtotal"] += args.layer_prefill_bytes
                yield dict(context=context, positions=args.tokens or context, mtp=mtp, capacity=slots, cache=cache,
                           estimated_bytes=sizes,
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


def check_cache(row, data, default, legacy=False):
    """Match the slots argument and the observed inventories with the requested capacity and selection mode."""
    slots = row["capacity"]
    # stbl_open preloads only a cache that holds every expert.
    preloaded = slots if slots == row["cache"]["total_slots"] else 0
    counts = [(data["at_open"]["ready_slots"], preloaded)]
    if not legacy:
        counts += [(data["slots_argument"], 0 if default else slots),
                   (data["at_open"]["free_slots"], slots - preloaded),
                   (data["at_end"]["ready_slots"], slots), (data["at_end"]["free_slots"], 0)]
    return all(type(seen) is int and seen == expected for seen, expected in counts)


def check_drafts(rounds, verified):
    """Whether this many draft rounds over the last WIDTH positions can verify this many proposals."""
    # A round verifies one proposal fewer than the positions left. The first
    # always verifies WIDTH - 1. Every round keeps at least its anchor, so the
    # later ones verify distinct smaller counts, from WIDTH - 2 down to 0.
    later = rounds - 1
    return (0 <= later < WIDTH and
            sum(range(later)) <= verified - (WIDTH - 1) <= sum(range(WIDTH - 1 - later, WIDTH - 1)))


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
            data["backend"] not in ("metal", "simulated") or
            not re.fullmatch("[0-9a-f]{64}", data["continuation_sha256"])):
        return False
    if slots == row["cache"]["total_slots"] and (data["main"]["misses"] or data["mtp"]["misses"]):
        return False
    return (bool(data["main"]["hits"] + data["main"]["misses"]) and
            bool(data["mtp"]["hits"] + data["mtp"]["misses"]) == mtp and
            (check_drafts(data["draft_rounds"], data["verified_proposals"]) if mtp else
             not data["draft_rounds"] and not data["verified_proposals"]))


def verify_plan(report):
    """A missing pair must not shorten the recorded sweep, even if both workers disappeared."""
    if report["schema_version"] in (1, 2, 3):
        if any(k in report for k in ("chip", "contexts", "capacities")):
            raise ValueError("legacy capacity scan with unexpected current settings")
        return
    contexts, capacities = report["contexts"], report["capacities"]
    if (not isinstance(report["chip"], str) or not report["chip"].strip() or
            type(report["physical_bytes"]) is not int or report["physical_bytes"] <= 0 or
            not contexts or not capacities or contexts != sorted(set(contexts)) or capacities != sorted(set(capacities)) or
            any(type(c) is not int or not 2 * WIDTH <= c <= MAX_CONTEXT for c in contexts) or
            any(type(n) is not int or not 0 < n < 2**31 for n in capacities) or
            (report["expect_default"] and len(capacities) != 1) or
            len(report["runs"]) != 2 * len(contexts) * len(capacities)):
        raise ValueError("missing or invalid off/on pair in capacity scan plan")
    order = ((n, c, m) for n in capacities for c in contexts for m in (False, True))
    for row, (slots, context, mtp) in zip(report["runs"], order, strict=True):
        if (type(row["capacity"]) is not int or row["capacity"] != slots or type(row["context"]) is not int
                or row["context"] != context or row["mtp"] is not mtp):
            raise ValueError("capacity scan differs from its recorded off/on pairs")


def verify_default(report, row, stats):
    if not report.get("expect_default"):
        return
    total, memory = row["cache"]["total_slots"], report["physical_bytes"]
    other = row["capacity"] == min(total, OTHER_SLOTS)
    if report["schema_version"] in (2, 3):
        # No chip field. Allow the generic default and both historical M5 Pro
        # policies here. A matched suite or profile supplies the host identity.
        historical = [m5_defaults(row["context"], p) for p in (1, 2)] if memory == 48 << 30 else []
        if not other and not any(row["capacity"] == min(total, n) and (not stats or stats["parallel_crc"] == crc)
                                 for n, crc in historical):
            raise ValueError("unexpected historical automatic capacity or CRC policy")
    elif m5_pro_48g(dict(chip=report["chip"], memory_bytes=memory)):
        slots, crc = m5_defaults(row["context"])
        if row["capacity"] != min(slots, total) or not stats or stats["parallel_crc"] != crc:
            raise ValueError("wrong or unverified M5 Pro automatic capacity or CRC policy")
    elif not other:
        raise ValueError(f"unexpected automatic capacity for {report['chip']}, which opens {OTHER_SLOTS} slots")


def verify_pair(report, context, capacity, growth, *, arm=None):
    """Recheck one full-context pair offline, using the samples retained by the supervisor."""
    versions = (3, ARM_SCHEMA) if arm else (1, 2, SCAN_SCHEMA)
    if (type(report["schema_version"]) is not int or report["schema_version"] not in versions or report.get("arm") != arm or
            report["mode"] != "metal_abi" or report["platform"] != "darwin" or
            not re.fullmatch("[0-9a-f]{64}", report["ids_sha256"]) or type(report["prefetch_fill"]) is not bool):
        raise ValueError("expected a recorded macOS ABI capacity scan")
    verify_plan(report)
    default = report.get("expect_default", False)
    if type(default) is not bool:
        raise ValueError("invalid capacity selection mode")
    # Schema 1 has neither the stbl_open argument nor the free and final slot
    # counts. Its explicit scans keep the checks that their fields allow.
    legacy = report["schema_version"] == 1
    if legacy and default:
        raise ValueError("a schema 1 scan does not record the stbl_open slots argument, "
                         "so its automatic capacity is unverified: run the scan again")
    if not legacy and not all(re.fullmatch("[0-9a-f]{64}", str(report.get(key)))
                              for key in ("library_sha256", "config_sha256")):
        raise ValueError("missing or invalid library or config hash")
    rows = [r for r in report["runs"] if r["context"] == context and r["capacity"] == capacity]
    if len(rows) != 2 or rows[0]["mtp"] is not False or rows[1]["mtp"] is not True:
        raise ValueError(f"expected one MTP off/on pair at context {context}, capacity {capacity}")
    for row in rows:
        mode = "mtp_on" if row["mtp"] else "mtp_off"
        status, fit = ("observed", None) if arm else ("fit", True)
        if (row["status"] != status or row["fits"] is not fit or row["positions"] != context or row["exit"] != 0):
            raise ValueError(f"{mode}: no full-context fit ({row['status']})")
        cache = budget(report["model"], row["mtp"], report["prefetch_fill"])
        if (row["cache"] != cache or not cache["minimum_slots"] <= capacity <= cache["total_slots"] or
                row["estimated_bytes"]["subtotal"] >= report["physical_bytes"]):
            raise ValueError(f"{mode}: invalid slot or memory budget")
        data = row["measured"]
        budget_bytes = report.get("layer_prefill_bytes", 0)
        sizes = row["estimated_bytes"]
        if (type(budget_bytes) is not int or not 0 <= budget_bytes < 2**64 or
                sizes.get("span_budget", 0) != budget_bytes or
                (budget_bytes and sizes["subtotal"] != sum(v for k, v in sizes.items() if k != "subtotal"))):
            raise ValueError(f"{mode}: inconsistent span budget")
        bf16.match(report, data)
        settings = arm_settings(arm, budget_bytes) | bf16.settings(report) if arm else None
        validate_prefill(data.get("prefill"), context - WIDTH, capacity, budget_bytes, settings)
        if arm:
            if not data.get("prefill") or data["prefill_settings"] != settings:
                raise ValueError("missing or changed explicit prefill settings")
        elif "prefill_settings" in data:
            raise ValueError("unexpected experimental prefill settings")
        if not check_cache(row, data, default, legacy):
            raise ValueError(f"{mode}: the slots argument or cache inventory does not match "
                             f"{'an automatic' if default else 'an explicit'} capacity of {capacity}")
        verify_default(report, row, data.get("prefill"))
        if data["backend"] != "metal" or not check_result(row, data):
            raise ValueError(f"{mode}: invalid Metal measurements")
        vm = row["vm"]
        start, warm, end = vm["start"], vm["warm"], vm["end"]
        if (not warm or vm.get("alarm") or vm["samples"] < 2 + int(report["warm_seconds"] > 0) or
                not 0 <= report["warm_seconds"] <= row["seconds"] <= report["max_seconds"] or
                (not report["warm_seconds"] and warm != start) or
                alarm(None, start, None) or alarm(start, warm, None) or alarm(warm, end, warm) or
                vm["peak_pressure_level"] != 1 or vm["peak_swap_used_mb"] != start["swap_used_mb"] or
                vm["growth_whole_run"] != growth(start, end) or vm["growth_after_warm"] != growth(warm, end)):
            raise ValueError(f"{mode}: invalid memory evidence")
        if arm:
            if report["largest_fit"]:
                raise ValueError("unverified activation cannot establish a fit")
            continue
        largest = max(r["capacity"] for r in report["runs"] if r["context"] == context and
                      r["mtp"] == row["mtp"] and r["status"] == "fit")
        if report["largest_fit"][str(context)][mode] != largest:
            raise ValueError(f"{mode}: inconsistent largest_fit")
    if rows[0]["measured"]["continuation_sha256"] != rows[1]["measured"]["continuation_sha256"]:
        raise ValueError("the capacity probes disagree on the continuation")
    if rows[0]["measured"].get("prefill") != rows[1]["measured"].get("prefill"):
        raise ValueError("the capacity probes used different span or CRC settings")
    return rows[0]["measured"]


def verify_comparison(control, layer, context, capacity, growth):
    """Compare two complete off/on pairs with only the prefill path changed."""
    if control.get("layer_prefill_bytes") or not layer.get("layer_prefill_bytes"):
        raise ValueError("expected a chunked control and a layer-wise scan")
    a = verify_pair(control, context, capacity, growth)
    b = verify_pair(layer, context, capacity, growth)
    if control["schema_version"] != layer["schema_version"] or control.get("chip") != layer.get("chip"):
        raise ValueError("mismatched capacity schema or chip across prefill scans")
    bf16.match(control, layer)
    for key in ("library_sha256", "config_sha256", "ids_sha256", "model", "physical_bytes",
                "expect_default", "prefetch_fill", "warm_seconds", "max_seconds"):
        if (key.endswith("_sha256") and not re.fullmatch("[0-9a-f]{64}", control.get(key, ""))) or control[key] != layer[key]:
            raise ValueError(f"missing or mismatched {key} across prefill scans")
    if not a.get("prefill") or a["prefill"]["parallel_crc"] != b["prefill"]["parallel_crc"]:
        raise ValueError("missing or mismatched CRC policy across prefill scans")
    if a["continuation_sha256"] != b["continuation_sha256"]:
        raise ValueError("chunked and layer-wise continuations differ")
    return b["prefill"]


def run_probe(args, report, row, sample, growth):
    case = {key: row[key] for key in ("context", "positions", "capacity", "mtp")}
    case["expect_default"] = args.expect_default
    case["layer_prefill_bytes"] = args.layer_prefill_bytes or 0
    case.update(bf16.fields(report))
    env = os.environ.copy()
    if "arm" in report:
        case["arm"] = report["arm"]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("STBL_", "MTL_", "METAL_", "DYLD_", "MOCK_"))}
    env.pop(bf16.VARIABLE, None)
    env.update(bf16.settings(report))
    case.update(supervisor=os.getpid(), total_slots=row["cache"]["total_slots"], prefetch_fill=args.prefetch_fill,
                ids_sha256=report["ids_sha256"], **{key: report["model"][key] for key in ("vocab", "layers", "experts")})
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
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", env=env)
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
                stdout, stderr = proc.communicate(timeout=min(remaining, SAMPLE_SECONDS))
                break
            except subprocess.TimeoutExpired:
                if remaining <= SAMPLE_SECONDS:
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
    late = alarm(previous, end, warm)
    if proc.returncode:
        # The M5 Pro library logs its settings at open. That line explains no exit.
        stderr = re.sub(r"(?m)^stbl: uncached weight staging, .*$", "", stderr)
        for path in (args.ckpt, args.ids, args.lib, Path.home()):
            stderr = stderr.replace(str(Path(path).absolute()), "<path>")
        row["error"] = stderr.strip()[-1000:] or f"probe exit {proc.returncode}"
        if reason:
            return reason
        # The worker's own error explains its exit better than a sample taken
        # afterwards. Only a worker killed by a signal needs that sample.
        if re.search(r"capacity \d+ is below|no slot can be taken|cache buffer of|out of memory|OutOfMemory|"
                     r"insufficient memory|alloc_shared|allocation failed|bad_alloc|maxBufferLength|cannot allocate",
                     stderr, re.I):
            return "capacity_error"
        return (late if proc.returncode < 0 else None) or "probe_error"
    if reason:
        return reason
    try:
        measured = json.loads(stdout)
        bf16.match(report, measured)
        budget_bytes = case["layer_prefill_bytes"]
        settings = arm_settings(case["arm"], budget_bytes) | bf16.settings(case) if "arm" in case else None
        validate_prefill(measured.get("prefill"), row["positions"] - WIDTH, row["capacity"], budget_bytes, settings)
        verify_default(report, row, measured.get("prefill"))
        if "arm" in case and (not measured.get("prefill") or measured["prefill_settings"] != settings):
            return "invalid_result"
        if not check_cache(row, measured, args.expect_default) or not check_result(row, measured):
            return "invalid_result"
    except (ValueError, KeyError, TypeError):
        return "invalid_result"
    row["measured"] = measured
    if late:
        return late
    if warm is None:
        return "warmup_incomplete"
    if measured["backend"] != "metal":
        return "simulated"
    if row["positions"] != row["context"]:
        return "short_probe"
    # The capacity ABI exposes spans, but cannot prove which kernels or leases ran.
    return "observed" if "arm" in report else "fit"


def input_files(args):
    """The files whose hashes tie a report to one build and model config."""
    return {"library_sha256": args.lib, "config_sha256": Path(args.ckpt) / "config.json"}


def file_hash(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def changed_inputs(args, report):
    """Give the current hash of each file that differs from the report, or None for one that cannot be read."""
    changed = {}
    if "arm" in report:
        from prefill_cases import engine_identity
        try:
            if engine_identity(Path(args.ckpt), args.lib) != report["build"]:
                changed["build"] = "changed"
        except OSError:
            changed["build"] = None
    for key, path in input_files(args).items():
        try:
            now = file_hash(path)
        except OSError:
            now = None
        if now != report[key]:
            changed[key] = now
    return changed


def guard_probe(args, report, row, sample, growth):
    """Run one case, but only accept its verdict if it ran on the files the report identifies."""
    if args.vm_quiet_seconds:
        try:
            row["vm_preflight"] = wait_for_vm_quiet(sample, args.vm_quiet_seconds)
        except ValueError as exc:
            row["error"] = str(exc)
            return "vm_not_quiet"
    changed = changed_inputs(args, report)
    if not changed:
        print(f"starting context {row['context']} mtp {int(row['mtp'])} capacity {row['capacity']}", flush=True)
        status = run_probe(args, report, row, sample, growth)
        # The worker opens both files by path at some point after its launch.
        # Unless they still match, nothing shows which versions it opened.
        changed = changed_inputs(args, report)
        if not changed:
            return status
        row["probe_status"] = status
    row["changed_inputs"] = changed
    return "inputs_changed"


def save(path, report):
    # Preserve the last complete JSON if a long run is interrupted.
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(report, out, indent=1, allow_nan=False)
        out.write("\n")
    Path(out.name).replace(path)


def scan(args, sample, output, growth):
    hashes = {}
    if not args.plan_only:
        if not args.lib.is_file():
            raise ValueError("missing Metal --lib")
        bf16.check_library(vars(args), args.lib)
        # Hash before planning, so that a config replaced since then cannot
        # leave budgets that belong to another model than the recorded one.
        hashes = {key: file_hash(path) for key, path in input_files(args).items()}
        if args.arm:
            from prefill_cases import engine_identity
            check_library(args.lib, args.arm)
            hashes["build"] = engine_identity(Path(args.ckpt), args.lib)
    model, config = read_model(args.ckpt)
    args.warm_seconds = args.warm_seconds or 0.0
    runs = list(plan(args, model, config))
    source = Path(args.ids).read_bytes()
    ids = [int(x) for x in source.split()]
    if not ids or not all(0 <= token < model["vocab"] for token in ids):
        raise ValueError("expected nonempty in-vocabulary --ids")
    physical = "" if args.plan_only else output(["sysctl", "-n", "hw.memsize"]).strip()
    memory = int(physical) if physical.isdigit() else None
    chip = None if args.plan_only else output(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    if memory and not chip:
        raise ValueError("missing chip identity for the capacity scan")
    report = dict(schema_version=SCAN_SCHEMA, mode="plan" if args.plan_only else "metal_abi", model=model,
                  physical_bytes=memory, chip=chip, contexts=sorted(set(args.contexts or CONTEXTS)),
                  capacities=sorted(set(args.capacities)),
                  platform=sys.platform, ids_sha256=hashlib.sha256(source).hexdigest(),
                  layer_prefill_bytes=args.layer_prefill_bytes or 0,
                  prefetch_fill=args.prefetch_fill, warm_seconds=args.warm_seconds, max_seconds=args.max_seconds,
                  most_slots=args.most_slots, expect_default=args.expect_default, runs=runs, largest_fit={},
                  **hashes, **bf16.fields(vars(args)))
    if args.arm:
        report.update(schema_version=ARM_SCHEMA, arm=args.arm, activation="unverified", vm_quiet_seconds=args.vm_quiet_seconds)
    args.json.touch(exist_ok=False)
    save(args.json, report)
    stop = None
    digests = {}
    policies = {}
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
                row["status"] = guard_probe(args, report, row, sample, growth)
            if row["status"] in COMPLETE:
                digest = row["measured"]["continuation_sha256"]
                policy = row["measured"].get("prefill")
                if digests.setdefault(context, digest) != digest:
                    row["status"] = "continuation_mismatch"
                elif policies.setdefault((context, slots), policy) != policy:
                    row["status"] = "prefill_mismatch"
            if row["status"] == "fit":
                row["fits"] = True
                report["largest_fit"].setdefault(str(context), {})["mtp_on" if mtp else "mtp_off"] = slots
            elif row["status"] not in COMPLETE and not stop:
                stop = row["status"]
                # Pressure before the launch says nothing about this capacity.
                if stop == "capacity_error" or (stop in ("swap", "compression", "pressure") and "exit" in row):
                    row["fits"] = False
            save(args.json, report)
        print(f"context {context} mtp {int(mtp)} capacity {slots} minimum {row['cache']['minimum_slots']} "
              f"estimated subtotal {row['estimated_bytes']['subtotal']} bytes {row['status']}", flush=True)
    completed = any(r["status"] in (*COMPLETE, "planned") for r in runs)
    return 0 if completed and not stop and not any(r["status"] == "below_minimum" for r in runs) else 1
