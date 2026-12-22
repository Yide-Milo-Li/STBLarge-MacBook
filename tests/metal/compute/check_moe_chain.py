#!/usr/bin/env python3
"""Validate each dependent single-input run and recompute same-process ratios."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from check_throughput import close, quantile, require

# Submissions, dispatches and reusable projection tables per four-layer window.
COST = {
    "bf16": (8, 100, 0),
    "gd": (8, 100, 0),
    "host": (4, 96, 0),
    "bf16_chain": (1, 44, 8),
    "layer_wait": (4, 44, 8),
    "uncached_chain": (1, 44, 0),
    "pairs": (2, 44, 8),
    "chain": (1, 44, 8),
}
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
SHADER = "stbl/metal/compute/throughput.metal"


def check(doc, shader_sha256, strict=False):
    require(doc["kind"] == "resident_moe_chain" and doc["passed"] is True, "run")
    require(
        doc["status"] == "passed" and doc["batch"] == 1 and doc["layers"] == 4, "shape"
    )
    require(
        doc["expected_revision"] == doc["source_revision"] == REVISION, "checkpoint"
    )
    require(doc["kernel_sha256"] == shader_sha256, "shader")
    n = doc["samples"]
    require(
        type(n) is int and 8 <= n <= 4096 and n % 8 == 0 and doc["warmup"] == 16,
        "samples",
    )
    require(doc["order"] in ("forward", "reverse"), "order")
    start = doc["first"]
    require(
        type(start) is int
        and 0 <= start <= 36
        and doc["seed"] == 0x62A00000 + start * 65536,
        "inputs",
    )
    require(doc["verified_layer_outputs"] == 4 * n * len(COST), "BF16 comparisons")
    require(
        len(doc["route_counts"]) == 4 and all(2 <= c <= n for c in doc["route_counts"]),
        "routing",
    )
    shared = 2 * 2048 * (256 + 1024 + 512 + 4)
    require(doc["bf16_bytes"] == 4 * (shared + 256 * 6291456), "BF16 footprint")
    require(
        4 * (shared + 256 * 4374528 + 8) <= doc["packed_bytes"] < doc["bf16_bytes"],
        "packed footprint",
    )
    require(
        4 * n * (shared + 8 * 4374528)
        <= doc["selected_bytes"]
        <= n * doc["packed_bytes"],
        "payload",
    )
    env = doc["host"]
    require(
        env["power_source"] == "ac_power" and env["low_power_mode"] is False, "power"
    )
    require(
        env["thermal_state_start"] == env["thermal_state_end"] == "nominal", "thermal"
    )
    excluded = doc["excluded_swap_rounds"]
    require(len(excluded) < 12, "retry count")
    for pair in excluded:
        require(
            len(pair) == 2
            and all(type(x) is int and x >= 0 for x in pair)
            and sum(pair) > 0,
            "exclusion",
        )
    mem = doc["memory"]
    for i, kind in enumerate(("swapins", "swapouts")):
        require(
            mem[f"before_timing_{kind}_delta"] >= sum(pair[i] for pair in excluded),
            "excluded totals",
        )
    require(mem["pressure_start"] == mem["pressure_end"] == 1, "pressure")
    require(mem["swapins_delta"] == mem["swapouts_delta"] == 0, "swap")
    require(0 < mem["device_bytes"] <= mem["recommended_bytes"], "residency")

    rows = {r["name"]: r for r in doc["rows"]}
    require(len(doc["rows"]) == len(COST) and rows.keys() == COST.keys(), "paths")
    for name, row in rows.items():
        submits, dispatches, hits = COST[name]
        replay = row["replayed_layers"]
        require(
            type(replay) is int and 0 <= replay <= (4 * n if dispatches == 44 else 0),
            name + " replay",
        )
        require(row["submissions"] == submits * n + 2 * replay, name + " submits")
        require(row["dispatches"] == dispatches * n + 25 * replay, name + " dispatches")
        require(row["hits"] == hits * n, name + " table hits")
        for key in ("wall", "gpu"):
            values = row[key + "_us"]
            require(
                len(values) == n and all(math.isfinite(v) and v > 0 for v in values),
                name + " " + key,
            )
            ordered = sorted(values)
            for p in (50, 95):
                field = f"{key}_p{p}_us"
                close(row[field], quantile(ordered, p / 100), name + " " + field)
        require(
            all(g <= w for g, w in zip(row["gpu_us"], row["wall_us"], strict=True)),
            name + " GPU > wall",
        )
    ratios = {
        key: {name: row[key] / rows["chain"][key] for name, row in rows.items()}
        for key in ("wall_p50_us", "wall_p95_us", "gpu_p50_us", "gpu_p95_us")
    }
    if strict:
        require(n >= 256, "need at least 256 inputs")
        require(
            all(ratios[key]["gd"] >= 10 for key in ("wall_p50_us", "gpu_p50_us")),
            "10x target missed",
        )
    return ratios


def check_archive(archive, strict=False):
    require(archive["kind"] == "resident_moe_chain_archive", "archive kind")
    reports = archive["reports"]
    require(len(reports) == 6 and len({r["run_id"] for r in reports}) == 6, "run IDs")
    require(len({r["repo_revision"] for r in reports}) == 1, "mixed builds")
    expected = {(i, order) for i in (0, 16, 36) for order in ("forward", "reverse")}
    require({(r["first"], r["order"]) for r in reports} == expected, "window coverage")
    require(
        all(r["samples"] == 256 and r["device"] == "Apple M5 Pro" for r in reports),
        "archive configuration",
    )
    for i in (0, 16, 36):
        a, b = (r for r in reports if r["first"] == i)
        for key in (
            "route_counts",
            "packed_bytes",
            "bf16_bytes",
            "selected_bytes",
            "seed",
        ):
            require(a[key] == b[key], "window mismatch " + key)
    # The runs were measured on the shader of their time, which the archive records beside them.
    shader_sha256 = archive["sha256"][SHADER]
    ratios = {f"L{r['first']}-{r['order']}": check(r, shader_sha256) for r in reports}
    if strict:
        require(
            all(
                row[key]["gd"] >= 10
                for row in ratios.values()
                for key in ("wall_p50_us", "gpu_p50_us")
            ),
            "10x target missed",
        )
    return ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--kernels",
        type=Path,
        default=Path(SHADER),
        help="shader of a single report; an archive names its own",
    )
    parser.add_argument("--require-10x", action="store_true")
    args = parser.parse_args()
    try:
        doc = json.loads(args.report.read_text())
        if doc["kind"] == "resident_moe_chain_archive":
            ratios = check_archive(doc, args.require_10x)
        else:
            shader_sha256 = hashlib.sha256(args.kernels.read_bytes()).hexdigest()
            ratios = check(doc, shader_sha256, args.require_10x)
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(ratios, sort_keys=True))


if __name__ == "__main__":
    main()
