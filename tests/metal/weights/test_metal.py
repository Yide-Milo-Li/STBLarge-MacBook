"""Run the disk-to-Metal consumer and check full coverage independently."""

import argparse
import csv
import json
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import fixture


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def metadata(args, tmp):
    report = tmp / "metadata.json"
    subprocess.run(
        [
            args.build_dir / "verify",
            "--mode",
            "metadata",
            "--spec",
            "production",
            "--ckpt",
            args.ckpt,
            "--f11",
            args.f11,
            "--f11res",
            args.f11res,
            "--json",
            report,
        ],
        check=True,
    )
    info = json.loads(report.read_text())
    require(
        info["source_revision"] == info["expected_revision"],
        "unconfirmed production revision",
    )
    require(info["all_shards_sha256_verified"], "missing shard identity evidence")
    require(
        info["total_resident_skips"] == 0, "production requires all resident matrices"
    )
    return info


def scan(args, suite, ckpt, f11, f11res, info=None):
    start = time.monotonic()
    run = subprocess.run(
        [args.build_dir / "test_metal", suite, ckpt, f11, f11res, args.kernels],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    device, slack, *lines = run.stdout.splitlines()
    shapes = {}
    totals = Counter()
    counts = Counter()
    peak_stage = peak_gpu = peak_window = 0
    for row in csv.DictReader(lines, delimiter=" "):
        path, group, layout = row["path"], row["group"], row["layout"]
        projection, rows, k = (int(row[key]) for key in ("projection", "rows", "k"))
        packed, base, n = (int(row[key]) for key in ("packed", "base", "exceptions"))
        size = rows * k * 2
        gpu = path == "metal"
        resident = group == "resident"
        require(gpu == (layout == "K" and k % 512 == 0), f"wrong decode path: {row}")
        label = "resident" if resident else ("gate_up_proj", "down_proj")[projection]
        key = (path, group, layout, label, rows, k)
        if key not in shapes:
            shapes[key] = {
                "path": path,
                "group": group,
                "layout": layout,
                "projection": label,
                "rows": rows,
                "k": k,
                "blocks": 0,
                "bf16_bytes": 0,
            }
        shapes[key]["blocks"] += 1
        shapes[key]["bf16_bytes"] += size
        counts[group, label if not resident else layout] += 1
        totals[path + "_blocks"] += 1
        totals[path + "_bf16_bytes"] += size
        if not resident:
            totals["slot_bytes"] += packed
            totals["exception_bytes"] += n
            totals["slots"] += projection == 0
        if gpu:
            peak_window = max(peak_window, n + int(slack))
            peak_gpu = max(peak_gpu, packed + n + int(slack) + size)
            totals["metal_nonzero_base_blocks"] += base > 0
            totals["metal_empty_windows"] += n == 0
            totals["metal_final_exception_blocks"] += int(row["last"])
        else:
            peak_stage = max(peak_stage, size)

    main, mtp, res_k, res_w = {
        "small": (4, 2, 4, 5),
        "qwen-shapes": (2, 2, 2, 2),
        "production": (10240, 256, 81, 483),
    }[suite]
    expected = {("resident", "K"): res_k, ("resident", "W"): res_w}
    for group, slots in (("main", main), ("mtp", mtp)):
        for projection in ("gate_up_proj", "down_proj"):
            expected[group, projection] = slots
    require(counts == expected, f"incomplete coverage: {counts}")
    require(totals["metal_nonzero_base_blocks"] > 0, "no global exception offsets")
    if suite == "small":
        require(totals["metal_empty_windows"] > 0, "missing zero-exception Metal block")
        require(
            totals["metal_blocks"] == 6 and totals["cpu_stage_blocks"] == 15,
            "missing K tail",
        )
    else:
        require(totals["metal_blocks"] == 2 * (main + mtp), "missing Metal projection")
        require(totals["metal_final_exception_blocks"] == 1, "missing final exception")
        require(
            totals["slot_bytes"] == 4374528 * (main + mtp), "unexpected Qwen slot size"
        )
    if info:
        groups = info["expert_blocks_by_group"].values()
        layouts = info["resident_matrices_by_layout"].values()
        require(
            totals["metal_bf16_bytes"] == sum(g["raw_bytes"] for g in groups),
            "expert size",
        )
        require(
            totals["exception_bytes"] == sum(g["exception_count"] for g in groups),
            "exc.bin size",
        )
        require(
            totals["cpu_stage_bf16_bytes"] == sum(g["raw_bytes"] for g in layouts),
            "resident size",
        )
    return {
        "suite": suite,
        "device": device,
        "passed": True,
        "mismatches": 0,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "totals": dict(totals),
        "coverage": list(shapes.values()),
        "peak_cpu_bf16_stage_bytes": peak_stage,
        "peak_metal_exception_buffer_bytes": peak_window,
        "peak_metal_decode_buffer_bytes": peak_gpu,
        "exception_slack_bytes": int(slack),
        "scope": "Metal K decode compared with CPU and source. K tails and W staged on CPU only.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--f11", type=Path)
    parser.add_argument("--f11res", type=Path)
    args = parser.parse_args()
    if any((args.ckpt, args.f11, args.f11res)) and not all(
        (args.ckpt, args.f11, args.f11res)
    ):
        parser.error("production requires --ckpt, --f11 and --f11res")
    for suite in ["production"] if args.ckpt else ["small", "qwen-shapes"]:
        with tempfile.TemporaryDirectory(prefix="f11-metal-") as temp:
            tmp = Path(temp)
            if args.ckpt:
                info = metadata(args, tmp)
                result = scan(args, suite, args.ckpt, args.f11, args.f11res, info)
                for key in (
                    "source_revision",
                    "source_revision_evidence",
                    "expert_tag",
                    "resident_tag",
                ):
                    result[key] = info[key]
            else:
                ckpt = tmp / "model"
                fixture.build_fixture(ckpt, suite)
                for proc in fixture.run_converters(args.build_dir, ckpt):
                    require(proc.returncode == 0, proc.stdout + proc.stderr)
                before = fixture.hash_dir(tmp)
                result = scan(
                    args, suite, ckpt, tmp / "model.f11", tmp / "model.f11res"
                )
                require(
                    before == fixture.hash_dir(tmp),
                    "consumer modified checkpoint or store",
                )
                result["fixture_hashes_unchanged"] = True
            result["kernel_sha256"] = fixture.sha256_file(args.kernels)
            report = args.build_dir / f"phase1-7-{suite}.json"
            report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(f"PASS {suite} {result['totals']} -> {report}")


if __name__ == "__main__":
    main()
