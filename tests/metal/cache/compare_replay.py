"""Measure or recheck Phase 3 replay on identical work, in both timing orders.

Pass --candidate, --ckpt, --trace and a fresh directory to measure. The load
suite also needs --baseline. Recheck with just the directory and suite name.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import check_replay_report as replay

# Each entry gives the trace window, maximum complete layers per submission
# (one means the original staggered schedule), and projection backend.
SUITES = {
    "load": {"baseline": (1, 1, "selected"), "demand": (1, 1, "selected"), "offline": (6, 1, "selected")},
    "hit": {"baseline": (40, 1, "selected"), "single": (40, 40, "selected"), "batched": (40, 40, "batched")},
    "miss": {
        "offline": (6, 1, "selected"),
        "baseline": (40, 1, "selected"),
        "grouped": (40, 17, "selected"),
        "batched": (40, 17, "batched"),
        "single": (40, 40, "batched"),
    },
    "demand": {"baseline": (1, 1, "selected"), "batched": (1, 1, "batched")},
}
ROOT = Path(__file__).resolve().parents[3]
COMPUTE = ROOT / "stbl/metal/compute"
KERNELS = {"selected": COMPUTE / "kernels.metal", "batched": COMPUTE / "throughput.metal"}


def archived_cell(run, hit):
    """Use the archive for workload and output identity only. Never compare timings across sessions."""
    path = ROOT / f"docs/metal/phase3-m5pro-replay-{run}.json"
    name = "all-hit" if hit else "none"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    (report,) = [cell["report"] for cell in cells if cell["name"] == name]
    return report


def runs(suite):
    cells = list(SUITES[suite])
    for phase, order in (("forward", cells), ("reverse", cells[::-1]), ("correct", cells)):
        for cell in order:
            yield phase, cell, f"{phase}-{cell}"


def measure(args):
    args.directory.mkdir(parents=True, exist_ok=False)
    for phase, cell, name in runs(args.suite):
        window, width, pair = SUITES[args.suite][cell]
        binary = args.baseline if args.suite == "load" and cell == "baseline" else args.candidate
        options = (
            ["--mode", "correct", "--check-every", "50"]
            if phase == "correct"
            else ["--mode", "time", "--warmup", "80" if args.suite == "hit" else "200"]
        )
        if window > 1:
            options += ["--trace-window", str(window)]
        if width > 1:
            options += ["--layers-per-batch", str(width)]
        print(name, flush=True)
        store = ["--ckpt", args.ckpt, "--f11", f"{args.ckpt}.f11", "--f11res", f"{args.ckpt}.f11res"]
        inputs = ["--kernels", KERNELS[pair], "--trace", args.trace, "--pair", pair]
        cache = ["--readers", "8", "--capacity", "6857", "--prefetch", "none", "--block-check", "records"]
        output = ["--run-label", name, "--json", args.directory / f"{name}.json"]
        subprocess.run([binary.resolve(), *store, *inputs, *cache, *options, *output], check=True)


def check(directory, suite="load"):
    reports = {}
    hit = suite == "hit"
    archived = archived_cell("run1", hit) if suite != "load" else None
    expected = archived_cell("correct", hit)["correctness"] if archived else None
    for phase, cell, name in runs(suite):
        window, width, pair = SUITES[suite][cell]
        mode = "correct" if phase == "correct" else "time"
        text = (directory / f"{name}.json").read_text(encoding="utf-8")
        errors, line = replay.check_text(text, mode, pair)
        if errors:
            raise ValueError(f"{name}: {errors}")
        r = json.loads(text)
        cfg = r["config"]
        if r["run_label"] != name or cfg.get("trace_window", 1) != window or cfg.get("layers_per_batch", 1) != width:
            raise ValueError(f"{name}: wrong run, trace window or submission schedule")
        if r["kernel_sha256"] != hashlib.sha256(KERNELS[pair].read_bytes()).hexdigest():
            raise ValueError(f"{name}: unexpected Metal source")
        if cfg["prefetch"] != "none" or cfg["block_check"] != "records":
            raise ValueError(f"{name}: expected demand reads with records validation")
        if cfg["capacity"] != 6857 or cfg["readers"] != 8 or cfg["tokens"] != r["trace"]["decode_records"]:
            raise ValueError(f"{name}: expected a complete replay with 6857 slots and 8 readers")
        if window > 1 and r["cache"]["peak_pinned_slots"] <= r["shape"]["top_k"]:
            raise ValueError(f"{name}: no concurrent route sets observed")
        if archived:
            for field in ("checkpoint_revision", "shape", "trace", "spec", "resident_bytes", "simulator"):
                if r[field] != archived[field]:
                    raise ValueError(f"{name}: {field} differs from the archive")
            for key in ("input_seed", "input_scale", "slot_bytes", "tokens"):
                if cfg[key] != archived["config"][key]:
                    raise ValueError(f"{name}: {key} differs from the archive")
        reports[phase, cell] = r
        print(name, line)

    base = reports["forward", "baseline"]
    varying = {
        "trace_window",
        "layers_per_batch",
        "check_every",
        "warmup_tokens",
        "pair_asked",
        "down",
        "policy_qualified",
    }
    for (phase, cell), r in reports.items():
        for field in ("device", "checkpoint_revision", "trace", "shape", "simulator", "resident_bytes", "spec"):
            if r[field] != base[field]:
                raise ValueError(f"{phase} {cell}: {field} changed")
        for key, value in base["config"].items():
            if key not in varying and r["config"][key] != value:
                raise ValueError(f"{phase} {cell}: {key} changed")
        build = "demand" if suite == "load" and cell != "baseline" else "baseline"
        if r["repo_revision"] != reports["forward", build]["repo_revision"]:
            raise ValueError(f"{phase} {cell}: revision changed")
        if phase == "correct":
            if r["config"]["check_every"] != 50 or r["correctness"] != reports["correct", "baseline"]["correctness"]:
                raise ValueError(f"{cell}: correctness evidence differs")
            if archived and r["correctness"] != expected:
                raise ValueError(f"{cell}: correctness evidence differs from the archive")
            continue
        if r["config"]["warmup_tokens"] != (80 if hit else 200):
            raise ValueError(f"{phase} {cell}: wrong warm-up")
        if r["environment"] != base["environment"]:
            raise ValueError(f"{phase} {cell}: device environment changed")
        samples = r["timing"]["samples"]
        misses = sum(samples["demand_misses"])
        if (misses == 0) != hit or samples["read_bytes"] != [
            n * r["config"]["slot_bytes"] for n in samples["demand_misses"]
        ]:
            raise ValueError(f"{phase} {cell}: wrong miss workload or bytes read")
        for count in replay.COUNTS:
            if samples[count] != base["timing"]["samples"][count]:
                raise ValueError(f"{phase} {cell}: per-token {count} changed")
            if archived and samples[count] != archived["timing"]["samples"][count]:
                raise ValueError(f"{phase} {cell}: per-token {count} differs from the archive")
        if r["timing"]["totals"] != base["timing"]["totals"]:
            raise ValueError(f"{phase} {cell}: timed totals changed")

    summarize(reports, suite)


def summarize(reports, suite):
    print("Per-token ms, forward / reverse. Ratios use pooled means relative to baseline.")
    print("Submission overhead = commit through completion minus GPU time, computed per token.")
    stable = True
    for cell, (window, width, backend) in SUITES[suite].items():
        pair = [reports[phase, cell] for phase in ("forward", "reverse")]
        a, b = (r["timing"]["summary"]["wall_us"]["p50"] for r in pair)
        spread = abs(a - b) / min(a, b)
        stable &= spread <= 0.05
        print(f"{cell} window {window}, width {width}, {backend}, wall p50 spread {spread:.2%}")
        if suite == "load":
            for metric in ("read_us_per_load", "crc_us_per_load", "bind_us_per_load"):
                loads = [r["cache"][metric] for r in pair]
                print(f"  {metric} including warm-up {loads[0]:.2f}/{loads[1]:.2f}")
        for metric in ("wall_us", "gpu_us", "submission_us", "read_wait_us", "host_us"):
            values = [metric_stats(r, metric) for r in pair]
            ref = sum(metric_stats(reports[p, "baseline"], metric)["mean"] for p in ("forward", "reverse"))
            total = sum(v["mean"] for v in values)
            speedup = f"{ref / total:.2f}x" if total else "n/a"
            row = " ".join(f"{k} " + "/".join(f"{v[k] / 1000:.3f}" for v in values) for k in ("mean", "p50", "p95"))
            print(f"  {metric[:-3]} {row}  {speedup}")
    if not stable:
        raise ValueError("wall p50 spread exceeds 5%, timings are exploratory")


def metric_stats(report, metric):
    if metric != "submission_us":
        return report["timing"]["summary"][metric]
    s = report["timing"]["samples"]
    v = [batch - gpu for batch, gpu in zip(s["batch_us"], s["gpu_us"])]
    return {"mean": sum(v) / len(v), "p50": replay.quantile(v, 0.5), "p95": replay.quantile(v, 0.95)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--suite", choices=SUITES, default="load")
    for option in ("baseline", "candidate", "ckpt", "trace"):
        parser.add_argument(f"--{option}", type=Path)
    args = parser.parse_args()
    if args.baseline and args.suite != "load":
        parser.error("only the load suite uses a separate --baseline binary")
    inputs = (args.candidate, args.ckpt, args.trace)
    try:
        if args.baseline or any(inputs):
            if not all(inputs) or (args.suite == "load" and not args.baseline):
                parser.error("measurement requires --candidate, --ckpt, --trace and (for load) --baseline")
            measure(args)
        check(args.directory, args.suite)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"compare_replay: FAIL ({error})\n")


if __name__ == "__main__":
    main()
