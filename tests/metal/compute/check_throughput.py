#!/usr/bin/env python3
"""Recompute the resident MoE benchmark from raw per-column timings."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

RESIDENT_LAYERS = (0, 19, 39)


def require(condition, field):
    if not condition:
        raise ValueError(field)


def close(value, expected, field):
    require(math.isclose(value, expected, rel_tol=1e-10), field)


def quantile(ordered, q):
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    return ordered[lo] + (ordered[math.ceil(pos)] - ordered[lo]) * (pos - lo)


def resident_b1_speedups(rows, path):
    """Compare single submissions to CPU-routed GD on the same per-layer inputs."""
    speedups = {}
    for layer in RESIDENT_LAYERS:
        gd = rows[f"B1_dynamic_gd_L{layer}"]
        candidate = rows[f"B1_dynamic_{path}_L{layer}"]
        for row, dispatches in ((gd, 24), (candidate, 10 if path == "fused" else 23)):
            require(
                row["dispatches_per_layer"] == dispatches, row["name"] + " dispatches"
            )
            require(
                all(g <= w for g, w in zip(row["gpu_us"], row["wall_us"], strict=True)),
                row["name"] + " GPU exceeds wall",
            )
        speedups[layer] = {
            metric: median(gd[metric + "_us"]) / median(candidate[metric + "_us"])
            for metric in ("gpu", "wall")
        }
    return speedups


def check_memory(mem, *, require_phases=False):
    require(
        mem["swapins_delta"] == mem["swapouts_delta"] == 0 and mem["pressure_end"] == 1,
        "memory",
    )
    if "phases" not in mem and not require_phases:
        return  # Historical reports only sampled the endpoints.
    phases = mem.get("phases")
    require(isinstance(phases, list), "missing memory phases")
    expected = [
        "start",
        "setup",
        "preload",
        "verification",
        "buffers",
        "warmup",
        "fixed_timing",
        "release_pool",
    ]
    for layer in RESIDENT_LAYERS:
        expected.extend(
            f"{stage}_L{layer}"
            for stage in (
                "preload",
                "bf16_timing",
                "paired_timing",
                "fused_timing",
                "grouped_warmup",
                "grouped_timing",
                "release",
            )
        )
    expected.append("finalize")
    require([p["phase"] for p in phases] == expected, "memory phase order")
    prev = phases[0]
    for p in phases:
        name = p["phase"]
        for key in (
            "swapins",
            "swapouts",
            "swapins_delta",
            "swapouts_delta",
            "pageins",
            "pageouts",
            "pressure",
            "device_bytes",
            "recommended_bytes",
            "footprint_bytes",
            "peak_rss_bytes",
        ):
            require(type(p[key]) is int and p[key] >= 0, f"{name} {key}")
        ms = p["elapsed_ms"]
        require(
            type(ms) in (float, int) and math.isfinite(ms) and ms >= 0,
            f"{name} duration",
        )
        require(
            p["pressure"] == 1
            and p["device_bytes"] <= p["recommended_bytes"]
            and p["recommended_bytes"] > 0,
            f"{name} memory budget",
        )
        for key in ("swapins", "swapouts"):
            require(p[key] - prev[key] == p[key + "_delta"] == 0, f"{name} {key}")
        require(p["peak_rss_bytes"] >= prev["peak_rss_bytes"], f"{name} peak RSS")
        prev = p


def check(report, kernels, *, require_resident_b1_10x=False, require_phases=False):
    require(report["kind"] == "resident_moe_throughput", "kind")
    require(
        report["kernel_sha256"] == hashlib.sha256(kernels.read_bytes()).hexdigest(),
        "kernel hash",
    )
    require(report["measurement_valid"] is True, "invalid measurement")
    host = report["host"]
    require(
        host["power_source"] == "ac_power" and host["low_power_mode"] is False, "power"
    )
    require(
        host["thermal_state_start"] == host["thermal_state_end"] == "nominal",
        "thermal state",
    )
    check_memory(report["memory"], require_phases=require_phases)
    gates = report["exactness_gates"]
    require(
        gates["gate1_f11w_matrices"] == 120
        and gates["gate3_mc_columns_verified"] == 2976,
        "coverage",
    )
    require(0 <= gates["gate2_max_route_weight_ulp"] <= 3, "GPU route weights")
    for key in (
        "gate1_f32_diffs",
        "gate1_bf16_diffs",
        "gate2_route_id_diffs",
        "gate2_batch_fused_bf16_diffs",
        "gate2_bf16sh_vs_f11wsh_diffs",
        "gate2_fused_vs_ctrl_bf16_diffs",
        "gate2_fused_vs_ctrl_max_bf16_ulp",
        "gate3_f32_diffs",
        "gate3_bf16_diffs",
    ):
        require(gates[key] == 0, key)

    expected = {}
    for op in ("gate_up", "down"):
        for fmt in ("bf16", "f11"):
            expected[f"refactored_B1_eight_{op}_{fmt}"] = (1, 1, 96)
    for op in ("fixed_routes", "complete_sublayer"):
        expected[f"refactored_B1_{op}_gd"] = (1, 1, 96)
    for fmt in ("bf16sh", "f11wsh"):
        expected[f"B1_fused_single_cb_{fmt}"] = (1, 1, 96)
        expected[f"B1_fused_independent40_{fmt}"] = (1, 40, 24)
    expected["B1_fixed_sublayer"] = (1, 1, 1536)
    for width in (2, 4, 8, 16, 32):
        expected[f"MC{width}_fixed_sublayer"] = (width, 1, 96)
        expected[f"MC{width}_fixed_sublayer_independent40"] = (width, 40, 24)
    # Older reports predate the host projection. Never qualify them for its gate.
    has_host = any("host_logits_checked" in item for item in report["dynamic_batches"])
    paired_host = any("host_partitions" in item for item in report["dynamic_batches"])
    for layer in RESIDENT_LAYERS:
        if paired_host:
            expected[f"B1_dynamic_host_serial_L{layer}"] = (1, 1, 2048)
        if has_host:
            expected[f"B1_dynamic_host_L{layer}"] = (1, 1, 2048)
        for fmt in ("gd", "bf16", "fused"):
            expected[f"B1_dynamic_{fmt}_L{layer}"] = (1, 1, 2048)
        for fmt in ("", "_bf16"):
            expected[f"grouped_dynamic{fmt}_L{layer}"] = (2048, 1, 16)
    rows = {row["name"]: row for row in report["workloads"]}
    require(
        len(rows) == len(report["workloads"]) and rows.keys() == expected.keys(),
        "workload coverage",
    )
    for name, row in rows.items():
        require(
            (row["nc"], row["sublayers_per_sample"], row["samples"]) == expected[name],
            name,
        )
        for metric in ("gpu", "wall"):
            vals = sorted(row[metric + "_us"])
            require(
                len(vals) == row["samples"]
                and all(
                    type(v) in (int, float) and math.isfinite(v) and v > 0 for v in vals
                ),
                name + " samples",
            )
            for label, q in (("min", 0), ("p50", 0.5), ("p95", 0.95)):
                close(
                    row[f"{metric}_{label}_us"],
                    quantile(vals, q),
                    f"{name} {metric} {label}",
                )

    fused = rows["B1_fused_single_cb_bf16sh"]
    b1_met = True
    for metric, ref in (("gpu", 291.44), ("wall", 628.94)):
        require(
            report["baseline_p276_gd"][metric + "_p50_us"] == ref, "historical baseline"
        )
        ratio = ref / fused[metric + "_p50_us"]
        close(report[f"b1_dynamic_{metric}_speedup"], ratio, metric + " B=1 speedup")
        b1_met &= ratio >= 10
    require(report["b1_dynamic_10x_met"] is b1_met, "B=1 verdict")
    require(
        tuple(item["layer"] for item in report["dynamic_batches"]) == RESIDENT_LAYERS,
        "dynamic layers",
    )
    grouped_met = True
    for item in report["dynamic_batches"]:
        layer = item["layer"]
        active = item["active_experts"]
        require(
            item["input_columns"] == 2048 and 8 <= active <= 256, "dynamic input count"
        )
        if paired_host:
            require(
                has_host
                and item["host_partitions"] == 4
                and item["host_serial_logits_checked"] == 2048 * 256,
                "paired host projection coverage",
            )
        if has_host:
            require(
                item["host_logits_checked"] == 2048 * 256
                and item["host_logit_diffs"]
                == item["host_route_id_diffs"]
                == item["host_weight_bit_diffs"]
                == item["host_bf16_diffs"]
                == 0,
                "host router parity",
            )
        require(
            8 * 2048 <= item["grouped_rows_with_padding"] <= 8 * 2048 + active * 15,
            "padding",
        )
        require(
            item["route_id_diffs"]
            == item["weight_bit_diffs"]
            == item["bf16_diffs"]
            == 0,
            "dynamic parity",
        )
        require(
            item["fused_route_id_diffs"]
            == item["fused_bf16_weight_diffs"]
            == item["fused_bf16_diffs"]
            == 0,
            "all-resident fused parity",
        )
        require(
            type(item["fused_max_weight_ulp"]) is int
            and item["fused_max_weight_ulp"] >= 0,
            "FP32 drift",
        )
        fused_wall = fmean(rows[f"B1_dynamic_fused_L{layer}"]["wall_us"])
        close(item["fused_wall_mean_us"], fused_wall, "all-resident fused mean")
        close(
            item["wall_throughput_vs_fused"],
            fused_wall / item["grouped_wall_mean_us"],
            "throughput vs fused",
        )
        for metric in ("gpu", "wall"):
            serial = fmean(rows[f"B1_dynamic_gd_L{layer}"][metric + "_us"])
            grouped = fmean(rows[f"grouped_dynamic_L{layer}"][metric + "_us"])
            close(item[f"serial_{metric}_mean_us"], serial, "serial mean")
            close(item[f"grouped_{metric}_mean_us"], grouped, "grouped mean")
            close(item[metric + "_throughput_ratio"], serial / grouped, "throughput")
            if metric == "wall":
                grouped_met &= serial / grouped >= 10
    require(report["grouped_dynamic_wall_10x_met"] is grouped_met, "grouped verdict")
    host_speedups = resident_b1_speedups(rows, "host") if has_host else {}
    if paired_host:
        serial = resident_b1_speedups(rows, "host_serial")
        for layer in RESIDENT_LAYERS:
            ratio = host_speedups[layer]["wall"] / serial[layer]["wall"]
            print(
                f"L{layer} resident B=1 four-way vs serial host wall p50 {ratio:.3f}x"
            )
    for label, speedups in (
        ("host logits", host_speedups),
        ("experimental GPU router", resident_b1_speedups(rows, "fused")),
    ):
        for layer, ratios in speedups.items():
            print(
                f"L{layer} resident B=1 {label} p50 vs same-build GD "
                f"wall {ratios['wall']:.3f}x, GPU {ratios['gpu']:.3f}x"
            )
    print(
        f"Verified {len(rows)} workloads and {sum(r['samples'] for r in rows.values())} samples. "
        f"Archived B=1 vs P2.7.6 GD 10x = {b1_met}. Grouped wall 10x on every tested layer = {grouped_met}."
    )
    if require_resident_b1_10x:
        require(has_host, "missing host router measurements")
        for layer, ratios in host_speedups.items():
            for metric, speedup in ratios.items():
                require(speedup >= 10, f"L{layer} resident B=1 {metric} target missed")
    return b1_met, grouped_met


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--require-b1-10x", action="store_true")
    parser.add_argument(
        "--require-resident-b1-10x",
        action="store_true",
        help="Require 10x GPU and wall p50 with host logits vs same-build GD on every resident layer",
    )
    parser.add_argument("--require-grouped-wall-10x", action="store_true")
    parser.add_argument(
        "--require-phases",
        action="store_true",
        help="Require complete per-phase memory evidence",
    )
    args = parser.parse_args()
    try:
        b1, grouped = check(
            json.loads(args.report.read_text()),
            args.kernels,
            require_resident_b1_10x=args.require_resident_b1_10x,
            require_phases=args.require_phases,
        )
        require(not args.require_b1_10x or b1, "B=1 latency target missed")
        require(
            not args.require_grouped_wall_10x or grouped,
            "grouped wall throughput target missed",
        )
    except (KeyError, OSError, TypeError, ValueError, ArithmeticError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")


if __name__ == "__main__":
    main()
