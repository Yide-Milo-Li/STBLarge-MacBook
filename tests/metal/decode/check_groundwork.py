"""Check the original P4.0 evidence against its Git tree and reproduce the timing tables."""
import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs/metal"
ARCHIVE = DOCS / "phase4-m5pro-groundwork.json"
REPORT = DOCS / "phase4-groundwork.md"
RECHECK = DOCS / "phase4-m5pro-recheck.json"
RECHECK_COMMIT = "6e6f172bc77c99ba54d39efe7e4c467c3a267845"
RECHECK_SHA256 = "13f04213395e85e77fa5ea49f3337f5e1e5c92642d5aa0d565fb853195d89eae"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        # The archive's commits are on the history before the branch was rebased
        # (docs/metal/revisions.md), which only the tag keeps.
        raise ValueError(f"git {' '.join(args)} failed: {error.stderr.decode().strip()}; "
                         "git fetch origin tag metal-before-rebase-2026-12-19") from None


def check_sources(data):
    warm = data["warmed"]
    commit, base = warm["matching_commit"], data["base_commit"]
    for rev in (commit, base):
        require(len(rev) == 40 and all(c in "0123456789abcdef" for c in rev), "invalid revision")
    require(git("rev-parse", commit + "^{tree}").decode().strip() == warm["tree"], "wrong measured tree")
    git("merge-base", "--is-ancestor", base, commit)
    changed = git("diff", "--name-only", base, commit, "--", "ref", "stbl", "tests").decode().splitlines()
    sources = data["warmed_changed_source_sha256_lf"]
    require(set(changed) == set(sources), "changed source list differs from archive")
    for name, digest in {**sources, "stbl/metal/compute/kernels.metal": data["kernel_sha256"]}.items():
        blob = git("cat-file", "blob", f"{commit}:{name}")
        require(sha(blob.replace(b"\r\n", b"\n")) == digest, f"source mismatch for {name}")
    require(data["probe_sha256"] == sources["tests/metal/decode/probe.metal"], "probe hash mismatch")


def check_samples(session, count):
    samples = session["samples"]
    require(session["exit_code"] == 0, "failed timing session")
    require(samples["sublayer_loaded"] == [0, 1, 1, 0], "wrong sublayer order")
    floor = samples["floor_us"]
    require(set(floor) == {"1", "16", "64"}, "wrong dispatch counts")
    runs = samples["sublayer_gpu_us"]
    require(len(runs) == 4 and all(len(run) == count for run in runs), "wrong sublayer sample count")
    for rows in floor.values():
        require(len(rows) == 20 and all(len(row) == 3 for row in rows), "wrong dispatch sample count")
    for row in [*runs, *(r for rows in floor.values() for r in rows)]:
        require(all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in row), "invalid timing")
    payload = json.dumps(samples, separators=(",", ":")).encode()
    require(sha(payload) == session["samples_sha256_excluding_lf"], "timing checksum mismatch")


def timing_report(samples):
    median, mean = statistics.median, statistics.mean
    lines = ["| Dependent dispatches per batch | CPU encoding | GPU | Commit to wait |",
             "|---:|---:|---:|---:|"]
    gpu = {}
    for n in (1, 16, 64):
        # Preserve exact half-way cases in the decimal microsecond samples.
        cols = zip(*samples["floor_us"][str(n)], strict=True)
        cpu, gpu[n], wall = (median(Decimal(str(x)) for x in col) for col in cols)
        lines.append(f"| {n} | {cpu:.3f} | {gpu[n]:.3f} | {wall:.3f} |")
    slope = (gpu[64] - gpu[16]) / 48
    lines.extend(["", f"Each row covers 20 batches. From 16 to 64 dispatches, the GPU median rose by "
                  f"{slope:.2f} µs per additional dispatch, including memory traffic and barriers.", "",
                  "| Run | Auxiliary library | GPU median (µs) | Mean (µs) | Maximum (µs) | Above twice the median |",
                  "|---:|---|---:|---:|---:|---:|"])
    runs = [[Decimal(str(x)) for x in run] for run in samples["sublayer_gpu_us"]]
    gaps, spikes = [], 0
    for i, (mode, run) in enumerate(zip(samples["sublayer_loaded"], runs, strict=True)):
        mid = median(run)
        high = [j for j, x in enumerate(run) if x > 2 * mid]
        spikes += len(high)
        gaps.extend(b - a for a, b in zip(high, high[1:]))
        label = "Loaded" if mode else "Unloaded"
        lines.append(f"| {i} | {label} | {mid:.3f} | {mean(run):.3f} | {max(run):,.2f} | {len(high)} |")
    unloaded, loaded = runs[::3], runs[1:3]
    a, b = (mean(map(median, pair)) for pair in (unloaded, loaded))
    x, y = (mean(map(mean, pair)) for pair in (unloaded, loaded))
    lines.extend(["", f"The run medians averaged {a:.3f} µs unloaded and {b:.3f} µs loaded "
                  f"({abs(a - b) / a:.2%} apart). Including all 800 samples, the corresponding means were "
                  f"{x:.3f} and {y:.3f} µs. The {spikes} spikes had a median spacing of "
                  f"{median(gaps):g} submissions within runs."])
    return "\n".join(lines)


def check_reference(ref, npz):
    require(ref["status"] == "PASS" and len(ref["ids"]) == len(ref["margins"]) == 8, "incomplete predictions")
    require(len(ref["prompt_ids"]) == 43 and ref["shapes"] == {
        "ids": [8], "prompt_ids": [43], "streams": [50, 40, 4, 2048], "routes": [50, 40, 8],
        "logits": [8, 248320]}, "unexpected CPU reference geometry")
    require(ref["route_sets_checked"] == 2000 and ref["unique_per_set"] == 8, "missing route checks")
    require(set(ref["array_sha256_c_order"]) == set(ref["shapes"]), "missing CPU array digest")
    for key, dtype in ref["dtypes"].items():
        require(dtype == {"ids": "int64", "prompt_ids": "int64", "routes": "int32"}.get(key, "float32"),
                f"wrong dtype for {key}")
    require(set(ref["dtypes"]) == set(ref["shapes"]), "missing CPU dtype")
    require(all(math.isfinite(m) and m >= 0 for m in ref["margins"]), "invalid prediction margins")
    if npz is None:
        return
    import numpy as np
    require(sha(npz.read_bytes()) == ref["npz_sha256"], "wrong original NPZ")
    with np.load(npz, allow_pickle=False) as arrays:
        for key, shape in ref["shapes"].items():
            arr = arrays[key]
            require(list(arr.shape) == shape and str(arr.dtype) == ref["dtypes"][key], f"wrong {key} layout")
            require(sha(arr.tobytes()) == ref["array_sha256_c_order"][key], f"wrong {key} content")
            require(np.isfinite(arr).all(), f"nonfinite {key}")
        for key in ("ids", "prompt_ids"):
            require(arrays[key].tolist() == ref[key], f"wrong {key}")
        routes = np.sort(arrays["routes"], axis=-1)
        require(routes.min() >= 0 and routes.max() < 256 and (np.diff(routes) > 0).all(), "invalid routes")
        logits = arrays["logits"]
        top = np.partition(logits, -2, axis=-1)[:, -2:]
        require(logits.argmax(axis=-1).tolist() == ref["ids"], "argmax mismatch")
        require((top[:, 1] - top[:, 0]).tolist() == ref["margins"], "wrong logit margins")


def check_recheck(original, data):
    tree = git("rev-parse", RECHECK_COMMIT + "^{tree}").decode().strip()
    require(tree == data["tree"] and data["base"] == original["base_commit"], "wrong recheck revision")
    runner = git("cat-file", "blob", RECHECK_COMMIT + ":ref/run_ref_qwen4_moe_cpu.py")
    require(sha(runner) == data["sha256"]["run_ref_qwen4_moe_cpu.py"], "wrong CPU runner")
    for name, field in (("kernels.metal", "kernel_sha256"), ("probe.metal", "probe_sha256")):
        require(data["sha256"][name] == original[field], f"changed {name}")
    require(set(data["runs"]) == {"run1", "run2"}, "missing rerun")
    report = REPORT.read_text(encoding="utf-8")
    for number in (1, 2):
        run = data["runs"][f"run{number}"]
        require("PASS Metal GD" in run["checks"] and "PASS auxiliary guards" in run["checks"], "failed device test")
        require(run["stage"].split()[:4] == ["staged", "890", "128", "4633585920"], "wrong staging totals")
        require([r[:2] for r in run["floor"]] == [[n, i] for n in (1, 16, 64) for i in range(20)],
                "missing floor samples")
        require(len(run["sublayer"]) == 800, "missing sublayer samples")
        for i, loaded in enumerate([0, 1, 1, 0]):
            rows = run["sublayer"][200 * i:200 * (i + 1)]
            require(all(row[:3] == [loaded, i, j] for j, row in enumerate(rows)), "wrong sample order")
            summary = run[str(i)]
            for col, values in enumerate(zip(*(row[3:] for row in rows), strict=True)):
                mid = statistics.median(values)
                require(math.isclose(mid, summary["median"][col]) and
                        math.isclose(statistics.mean(values), summary["mean"][col]), "wrong timing summary")
                require(sum(x > 2 * mid for x in values) == summary["spikes"][col], "wrong spike count")
            events = [r[2:] for r in rows if r[3] > 2 * summary["median"][0]]
            require(events == summary["gpuEvents"], "wrong GPU events")
        _, _, _, size, seconds = run["stage"].split()
        groups = [run[str(i)] for i in range(4)]
        medians = ", ".join(f"{group['median'][0]:.2f}" for group in groups)
        spikes = sum(len(group["gpuEvents"]) for group in groups)
        row = f"| {number} | {seconds} | {int(size):,} | {medians} | {spikes} of 800 |"
        require(row in report, "recheck report differs from measured samples")
    prior = original["cpu_reference"]
    cpu = data["cpu"]
    require(data["prior_npz"] == prior["npz_sha256"], "wrong CPU baseline")
    for key, digest in prior["array_sha256_c_order"].items():
        require(cpu["batch"]["hashes"][key] == digest, f"batch changed {key}")
    require(cpu["serial"]["hashes"]["prompt_ids"] == cpu["batch"]["hashes"]["prompt_ids"],
            "different prompt IDs")
    require(cpu["serial"]["ids"][:3] == cpu["batch"]["ids"][:3] and
            cpu["serial"]["ids"][3] != cpu["batch"]["ids"][3], "unexpected prediction divergence")
    for mode, positions in (("batch", 50), ("serial", 50), ("boundary", 5)):
        shapes = cpu[mode]["shapes"]
        require(shapes["router_logits"] == ["float32", positions, 40, 256] and
                shapes["selected_indices"] == ["int32", positions, 10, 2051], "missing routing records")
    require(cpu["boundary"]["counts"] == [2048, 2049, 2050, 2051, 2048], "wrong indexer boundary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--npz", type=Path, help="Optional original five-array CPU capture")
    parser.add_argument("--print-tables", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.archive.read_text(encoding="utf-8"))
    require(data["format"] == "stbl-metal-phase4-groundwork-v1", "unknown archive format")
    require(data["gd"]["selected_before_and_after"] is True and data["sublayer"]["outputs_equal"] is True,
            "failed GD or sublayer parity check")
    check_sources(data)
    check_samples(data["pilot"], 40)
    check_samples(data["warmed"], 200)
    check_reference(data["cpu_reference"], args.npz)
    raw = RECHECK.read_bytes()
    require(sha(raw) == RECHECK_SHA256, "recheck archive checksum mismatch")
    check_recheck(data, json.loads(raw))
    if args.inventory:
        inventory = args.inventory.read_bytes().replace(b"\r\n", b"\n")
        require(sha(inventory) == data["checkpoint"]["inventory_sha256"], "wrong inventory")
    tables = timing_report(data["warmed"]["samples"])
    if args.print_tables:
        sys.stdout.buffer.write((tables + "\n").encode("utf-8"))
        return
    require(tables in REPORT.read_text(encoding="utf-8"), "report differs from timing samples")
    print("PASS measured trees, source hashes, timing samples, report tables and reference metadata")


if __name__ == "__main__":
    main()
