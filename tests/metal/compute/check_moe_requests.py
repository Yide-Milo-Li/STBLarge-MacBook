"""Check P0 versus dynamically grouped requests on equal input streams."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from check_throughput import quantile, require

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
WIDTHS = (1, 512, 1024)


def check(doc, kernels, layer):
    require(
        doc["kind"] == "resident_moe_requests"
        and doc["passed"] is True
        and doc["status"] == "passed",
        "run",
    )
    require(
        doc["source_revision"] == doc["expected_revision"] == REVISION, "checkpoint"
    )
    require(
        doc["kernel_sha256"] == hashlib.sha256(kernels.read_bytes()).hexdigest(),
        "shader",
    )
    require(
        0 <= layer < 40
        and doc["layer"] == layer
        and doc["seed"] == 0x82130000 + 65536 * layer,
        "inputs",
    )
    host = doc["host"]
    require(
        host["power_source"] == "ac_power" and host["low_power_mode"] is False, "power"
    )
    require(
        host["thermal_state_start"] == host["thermal_state_end"] == "nominal",
        "temperature",
    )
    samples = doc["memory"]
    require(len(samples) == 4, "memory coverage")
    for s in samples:
        for key in (
            "swapins",
            "swapouts",
            "pressure",
            "device_bytes",
            "recommended_bytes",
        ):
            require(type(s[key]) is int and s[key] >= 0, key)
        require(
            s["pressure"] == 1
            and s["device_bytes"] <= s["recommended_bytes"]
            and s["recommended_bytes"] > 0,
            "budget",
        )
        require(
            s["swapins"] == samples[0]["swapins"]
            and s["swapouts"] == samples[0]["swapouts"],
            "swap",
        )
    rows = doc["rows"]
    require(
        len(rows) == 48 and doc["verified_inputs_per_path"] == 12 * 1024, "coverage"
    )
    expected = []
    for i in range(12):
        for j in range(3):
            k = (j + i // 2) % 3
            width = WIDTHS[2 - k if i % 2 else k]
            n = 1024 if width == 1 else width
            for start in range(0, 1024, n):
                expected.append((i, width, (i // 6) * 1024 + start, n))
    for row, key in zip(rows, expected, strict=True):
        require(
            tuple(row[k] for k in ("round", "width", "offset", "inputs")) == key,
            "unpaired workload",
        )
        gpu, wall = row["gpu_us"], row["wall_us"]
        require(
            all(type(t) in (float, int) and math.isfinite(t) for t in (gpu, wall))
            and 0 < gpu <= wall,
            "timing",
        )
        if row["width"] > 1:
            active, tiles, padded = row["active"], row["tiles"], row["padded_rows"]
            require(
                8 < active <= 256
                and active <= tiles <= active + row["width"] * 8 // 32,
                "dynamic experts",
            )
            require(
                row["width"] * 8
                <= padded
                <= min(tiles * 32, row["width"] * 8 + active * 15),
                "padding",
            )
            require(row["submissions"] == 2 and row["dispatches"] > 0, "execution")
    result = {}
    for width in WIDTHS:
        group = [r for r in rows if r["width"] == width]
        n = sum(r["inputs"] for r in group)
        require(n == doc["verified_inputs_per_path"], "input count")
        result[width] = {
            m: sum(r[m + "_us"] for r in group) / n for m in ("wall", "gpu")
        }
        if width > 1:
            result[width]["batch_p95_ms"] = (
                quantile(sorted(r["wall_us"] for r in group), 0.95) / 1000
            )
            result[width]["assignments_per_tile"] = (
                n * 8 / sum(r["tiles"] for r in group)
            )
            result[width]["batch_mean_ms"] = fmean(r["wall_us"] for r in group) / 1000
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--require-wall-10x", type=int, choices=WIDTHS[1:])
    args = parser.parse_args()
    try:
        results = check(json.loads(args.report.read_text()), args.kernels, args.layer)
        p0 = results[1]
        for width, stats in results.items():
            print(
                f"L{args.layer} B={width} mean wall {stats['wall']:.2f} us/input, GPU {stats['gpu']:.2f} us/input"
                + (
                    f", wall {p0['wall'] / stats['wall']:.3f}x, GPU {p0['gpu'] / stats['gpu']:.3f}x, batch p95 {stats['batch_p95_ms']:.2f} ms"
                    if width > 1
                    else ""
                )
            )
        if args.require_wall_10x:
            require(
                p0["wall"] >= 10 * results[args.require_wall_10x]["wall"],
                "10x wall throughput missed",
            )
    except (KeyError, OSError, TypeError, ValueError, ArithmeticError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")


if __name__ == "__main__":
    main()
