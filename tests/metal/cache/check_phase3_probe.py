#!/usr/bin/env python3
"""Validate docs/metal/phase3-m5pro-probe.json schema and decision consistency."""

import argparse
import json
import math
import pathlib
import sys


EXPECTED_KERNEL_SHA256 = "eef3a22e7a4c9853c7e58dd68903f1ba3729a41a4c49de5c99744e0eb0503d90"
EXPECTED_MAX_BUFFER_LEN = 30150672384
EXPECTED_M6_BYTES = 6857 * 4374528


def check_stats(obj: dict, label: str, allow_zero_n: bool = False) -> None:
    for k in ("n", "min", "mean", "p50", "p95", "p99", "max"):
        if k not in obj:
            raise AssertionError(f"{label}: missing key '{k}'")
    n = obj["n"]
    if not allow_zero_n and n <= 0:
        raise AssertionError(f"{label}: expected n > 0, got {n}")
    if n > 0:
        vals = [obj["min"], obj["mean"], obj["p50"], obj["p95"], obj["p99"], obj["max"]]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
            raise AssertionError(f"{label}: non-finite stat value")
        if not (obj["min"] <= obj["p50"] <= obj["p95"] <= obj["p99"] <= obj["max"] + 1e-9):
            raise AssertionError(f"{label}: quantiles out of order: {vals}")


def approx_eq(a: float, b: float, tol: float = 1e-2) -> bool:
    return abs(a - b) <= tol


def check_env(env: dict, label: str) -> None:
    for k in ("started_utc", "finished_utc", "power_source_start", "power_source_end", "host"):
        if k not in env:
            raise AssertionError(f"environment.{label}: missing '{k}'")
    if env["power_source_start"] != "ac_power" or env["power_source_end"] != "ac_power":
        raise AssertionError(
            f"environment.{label}: expected ac_power at start/end, got {env['power_source_start']} / {env['power_source_end']}"
        )
    host = env["host"]
    for k in ("thermal_state_start", "thermal_state_end", "power_source"):
        if not host.get(k):
            raise AssertionError(f"environment.{label}.host: missing '{k}'")


def check_probe(path: pathlib.Path) -> None:
    raw_bytes = path.read_bytes()
    if b"\r\n" in raw_bytes:
        raise AssertionError("report must use LF line endings (found CRLF)")
    raw_text = raw_bytes.decode("utf-8")
    if ("/Us" + "ers/") in raw_text:
        raise AssertionError("report must not contain user home paths")

    data = json.loads(raw_text)
    if data.get("schema_version") != 1:
        raise AssertionError(f"unexpected schema_version: {data.get('schema_version')}")
    if data.get("kind") != "phase3_m5pro_probe":
        raise AssertionError(f"unexpected kind: {data.get('kind')}")
    if data.get("effective_pair") != "GD":
        raise AssertionError(f"expected effective_pair GD, got {data.get('effective_pair')}")
    if data.get("gate_up_variant") != "dec4w_s0" or data.get("down_variant") != "dec4b_s0":
        raise AssertionError("unexpected variants for GD")
    if data.get("kernel_sha256") != EXPECTED_KERNEL_SHA256:
        raise AssertionError(f"unexpected kernel_sha256: {data.get('kernel_sha256')}")

    dev = data.get("device", {})
    if dev.get("name") != "Apple M5 Pro" or not dev.get("has_unified_memory"):
        raise AssertionError(f"unexpected device: {dev}")
    if dev.get("max_buffer_length_bytes") != EXPECTED_MAX_BUFFER_LEN:
        raise AssertionError(f"unexpected max_buffer_length_bytes: {dev.get('max_buffer_length_bytes')}")

    cs = data.get("compiler_settings", {})
    if (
        cs.get("language_version") != "MTLLanguageVersion3_2"
        or cs.get("math_mode") != "MTLMathModeSafe"
        or cs.get("math_floating_point_functions") != "MTLMathFloatingPointFunctionsPrecise"
        or cs.get("fast_math_enabled") is not False
    ):
        raise AssertionError(f"unexpected compiler_settings: {cs}")

    envs = data.get("environments", {})
    for ek in ("m5", "m1", "m2_m3_m4_forward", "m2_m3_m4_reverse", "m6"):
        if ek not in envs:
            raise AssertionError(f"missing environment '{ek}'")
        check_env(envs[ek], ek)

    meas = data.get("measurements", {})

    # M1
    m1 = meas["m1_bind_cost"]
    assert m1["passed"] is True
    assert m1["binder_slots"] >= 64
    solo_gpu_sps = m1["solo_gpu"]["slots_per_s"]
    assert solo_gpu_sps > 0
    m1_cells = m1["cells"]
    assert len(m1_cells) == 16
    seen_m1 = set()
    for c in m1_cells:
        key = (c["method"], c["threads"], c["gpu_contended"])
        assert key not in seen_m1, f"duplicate m1 cell {key}"
        seen_m1.add(key)
        assert c["slots_processed"] > 0
        check_stats(c["slot_ms"], f"m1.{key}.slot_ms")
        if c["gpu_contended"]:
            expected_ret = c["gpu_slots_per_s"] / solo_gpu_sps
            assert approx_eq(c["gpu_retention"], expected_ret, 1e-3), (
                f"m1.{key} retention {c['gpu_retention']} != {expected_ret}"
            )

    # M2
    m2 = meas["m2_one_batch_per_layer"]
    m2_cells = {}
    for order in ("forward", "reverse"):
        run = m2[order]
        assert run["order"] == order
        assert run["passed"] is True
        assert run["correctness_passed"] is True
        assert run["layers_checked"] == 40
        assert run["bit_mismatches"] == 0
        assert run["nonfinite_words"] == 0
        assert len(run["cells"]) == 2
        expected_names = ["two_batch", "one_batch_per_layer"] if order == "forward" else ["one_batch_per_layer", "two_batch"]
        assert [c["name"] for c in run["cells"]] == expected_names
        for c in run["cells"]:
            assert c["sample_count"] >= 300
            assert c["warmup_wall_ms"] >= 50.0
            for sk in ("token_wall_us", "token_gpu_us", "layer_wall_us", "layer_gpu_us"):
                check_stats(c[sk], f"m2.{order}.{c['name']}.{sk}")
            m2_cells[(order, c["name"])] = c

    # M3
    m3 = meas["m3_host_round_trip"]
    m3_cells = {}
    for order in ("forward", "reverse"):
        run = m3[order]
        assert run["order"] == order
        assert run["passed"] is True
        assert len(run["cells"]) == 10
        for c in run["cells"]:
            if c["available"]:
                assert c["sample_count"] >= 1000
                assert c["warmup_wall_ms"] >= 50.0
                check_stats(c["round_trip_us"], f"m3.{order}.{c['mechanism']}.{c['condition']}")
            m3_cells[(order, c["mechanism"], c["condition"])] = c

    # M4
    m4 = meas["m4_order_check"]
    for order in ("forward", "reverse"):
        run = m4[order]
        assert run["order"] == order
        assert run["passed"] is True
        assert len(run["cells"]) == 2
        expected_names = ["independent", "chained"] if order == "forward" else ["chained", "independent"]
        assert [c["name"] for c in run["cells"]] == expected_names
        by_name = {c["name"]: c for c in run["cells"]}
        for c in run["cells"]:
            assert c["sample_count"] >= 300
            assert c["warmup_wall_ms"] >= 50.0
            check_stats(c["token_gpu_us"], f"m4.{order}.{c['name']}.token_gpu_us")
            check_stats(c["token_wall_us"], f"m4.{order}.{c['name']}.token_wall_us")
        r50 = by_name["chained"]["token_gpu_us"]["p50"] / by_name["independent"]["token_gpu_us"]["p50"]
        r95 = by_name["chained"]["token_gpu_us"]["p95"] / by_name["independent"]["token_gpu_us"]["p95"]
        assert approx_eq(run["gpu_p50_ratio_chained_over_independent"], r50, 1e-3)
        assert approx_eq(run["gpu_p95_ratio_chained_over_independent"], r95, 1e-3)

    # M5
    m5 = meas["m5_real_slot_reads"]
    assert m5["passed"] is True
    assert m5["contiguous_slot_read"] is True
    assert m5["checked_slots"] == 10240
    m5_by_qd = {}
    for c in m5["cells"]:
        qd = c["qd"]
        m5_by_qd[qd] = c
        assert c["first_touch"]["samples"] > 0
        assert c["already_touched"]["samples"] > 0
        check_stats(c["first_touch"]["latency_ms"], f"m5.qd{qd}.first_touch")
        check_stats(c["already_touched"]["latency_ms"], f"m5.qd{qd}.already_touched")
    for req_qd in (1, 4, 8, 12, 16):
        assert req_qd in m5_by_qd, f"missing M5 QD={req_qd}"

    # M6
    m6 = meas["m6_residency"]
    assert m6["slots"] == 6857
    if m6["allocated"]:
        assert m6["allocated_bytes"] == EXPECTED_M6_BYTES
        assert "vm_deltas" in m6
        for k in ("compressions", "decompressions", "pageouts", "swapins", "swapouts"):
            assert k in m6["vm_deltas"]
        assert len(m6["windows"]) >= 1
        check_stats(m6["read_us"], "m6.read_us")
        check_stats(m6["gemv_batch_wall_us"], "m6.gemv_batch_wall_us")
        check_stats(m6["gemv_batch_gpu_us"], "m6.gemv_batch_gpu_us")
        total_outliers = m6["read_outlier_count"] + m6["gemv_wall_outlier_count"] + m6["gemv_gpu_outlier_count"]
        assert total_outliers == len(m6["outliers"])
        med_map = {
            "read": m6["read_us"]["p50"],
            "gemv_batch_wall": m6["gemv_batch_wall_us"]["p50"],
            "gemv_batch_gpu": m6["gemv_batch_gpu_us"]["p50"],
        }
        for o in m6["outliers"]:
            assert o["ratio_to_median"] >= 5.0
            assert o["value_us"] > 5.0 * med_map[o["kind"]] - 0.05

    # Decisions checks
    dec = data["decisions"]

    # Decision (a)
    da = dec["a_load_validation"]
    contended_bind = [c for c in m1_cells if c["gpu_contended"] and c["method"] == "bind_f11_k_block"]
    contended_crc = [c for c in m1_cells if c["gpu_contended"] and c["method"] == "crc32c"]
    best_bind = max(contended_bind, key=lambda c: c["slots_per_s"])
    best_crc = max(contended_crc, key=lambda c: c["slots_per_s"])
    assert approx_eq(da["bind_best_contended_slots_per_s"], best_bind["slots_per_s"], 0.1)
    assert approx_eq(da["bind_best_gpu_retention"], best_bind["gpu_retention"], 1e-3)
    assert approx_eq(da["crc_best_contended_slots_per_s"], best_crc["slots_per_s"], 0.1)
    assert approx_eq(da["crc_best_gpu_retention"], best_crc["gpu_retention"], 1e-3)
    keeps_pace = any(
        c["slots_per_s"] >= 3177.0 and c["gpu_retention"] >= 0.95 for c in contended_bind
    )
    expected_dec_a = "full_scan_keeps_pace" if keeps_pace else "crc_check_needed"
    assert da["decision"] == expected_dec_a, f"decision a {da['decision']} != {expected_dec_a}"

    # Decision (b)
    db = dec["b_read_queue_depth"]
    qd_chosen = db["chosen_qd"]
    assert qd_chosen in (8, 12, 16), f"chosen_qd {qd_chosen} not in 8..16"
    for q in (8, 12, 16):
        assert approx_eq(db["touched_gbps_by_qd"][str(q)], m5_by_qd[q]["already_touched"]["throughput_gbps"], 1e-2)
    best_gbps = max(m5_by_qd[q]["already_touched"]["throughput_gbps"] for q in (8, 12, 16))
    chosen_gbps = m5_by_qd[qd_chosen]["already_touched"]["throughput_gbps"]
    assert chosen_gbps >= 0.98 * best_gbps, f"chosen QD={qd_chosen} ({chosen_gbps} GB/s) below 98% of best ({best_gbps} GB/s)"

    # Decision (c)
    dc = dec["c_round_trip_mechanism"]
    spin_mismatches = sum(
        m3_cells[(o, "cpu_spin_poll", cond)]["poll_mismatch_count"]
        for o in ("forward", "reverse")
        for cond in ("idle", "queued")
    )
    assert dc["spin_poll_mismatch_total"] == spin_mismatches
    for o in ("forward", "reverse"):
        assert approx_eq(
            dc["idle_wait_until_completed_p50_us"][o],
            m3_cells[(o, "wait_until_completed", "idle")]["round_trip_us"]["p50"],
            0.05,
        )
        assert approx_eq(
            dc["queued_wait_until_completed_p50_us"][o],
            m3_cells[(o, "wait_until_completed", "queued")]["round_trip_us"]["p50"],
            0.05,
        )
    # The choice again, as probe.mk makes it: the fastest mechanism of each condition over both
    # orders, a spin poll only if it never read a stale word. A change of the dispatcher is
    # justified when the best queued one beats waitUntilCompleted by 15% in every order and condition.
    mechanisms = [
        m
        for m in (
            "wait_until_completed",
            "completion_handler_semaphore",
            "shared_event_listener",
            "shared_event_sync",
            "cpu_spin_poll",
        )
        if m3_cells[("forward", m, "idle")]["available"] and (m != "cpu_spin_poll" or spin_mismatches == 0)
    ]

    def trip(order: str, mechanism: str, condition: str) -> float:
        return m3_cells[(order, mechanism, condition)]["round_trip_us"]["p50"]

    best = {}
    for cond in ("idle", "queued"):
        best[cond] = min(mechanisms, key=lambda m: 0.5 * (trip("forward", m, cond) + trip("reverse", m, cond)))
        assert dc[f"{cond}_best_mechanism"] == best[cond], f"decision c: {cond} best is not {best[cond]}"
        for o in ("forward", "reverse"):
            wait, fastest = trip(o, "wait_until_completed", cond), trip(o, best[cond], cond)
            assert approx_eq(dc[f"{cond}_best_p50_us"][o], fastest, 0.05), f"decision c: {cond} {o} best p50"
            assert approx_eq(dc[f"{cond}_speedup_p50"][o], wait / fastest, 1e-3), f"decision c: {cond} {o} speedup"
    justified = best["queued"] != "wait_until_completed" and all(
        trip(o, best["queued"], cond) < 0.85 * trip(o, "wait_until_completed", cond)
        for o in ("forward", "reverse")
        for cond in ("idle", "queued")
    )
    assert dc["dispatcher_change_justified"] is justified, f"decision c: justified is not {justified}"
    recommended = best["queued"] if justified else "wait_until_completed"
    assert dc["recommended_mechanism"] == recommended, f"decision c: recommended is not {recommended}"

    # Decision (d)
    dd = dec["d_moe_time_per_token"]
    for o in ("forward", "reverse"):
        one = m2_cells[(o, "one_batch_per_layer")]
        two = m2_cells[(o, "two_batch")]
        assert approx_eq(dd["one_batch_token_wall_p50_us"][o], one["token_wall_us"]["p50"], 0.05)
        assert approx_eq(dd["one_batch_token_wall_p95_us"][o], one["token_wall_us"]["p95"], 0.05)
        assert approx_eq(dd["one_batch_token_gpu_p50_us"][o], one["token_gpu_us"]["p50"], 0.05)
        assert approx_eq(dd["one_batch_token_gpu_p95_us"][o], one["token_gpu_us"]["p95"], 0.05)
        assert approx_eq(dd["two_batch_token_wall_p50_us"][o], two["token_wall_us"]["p50"], 0.05)
        assert approx_eq(dd["two_batch_token_wall_p95_us"][o], two["token_wall_us"]["p95"], 0.05)
        assert approx_eq(dd["two_batch_token_gpu_p50_us"][o], two["token_gpu_us"]["p50"], 0.05)
        assert approx_eq(dd["two_batch_token_gpu_p95_us"][o], two["token_gpu_us"]["p95"], 0.05)
        ratio = one["token_wall_us"]["p50"] / two["token_wall_us"]["p50"]
        saved = two["token_wall_us"]["p50"] - one["token_wall_us"]["p50"]
        assert approx_eq(dd["wall_p50_ratio_one_over_two"][o], ratio, 1e-3)
        assert approx_eq(dd["wall_p50_saved_us_per_token"][o], saved, 0.1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Check Phase 3.1 M5 Pro probe JSON report")
    ap.add_argument(
        "report",
        nargs="?",
        default="docs/metal/phase3-m5pro-probe.json",
        help="Path to phase3-m5pro-probe.json",
    )
    args = ap.parse_args()
    check_probe(pathlib.Path(args.report))
    print(f"PASS: {args.report} schema and all four decisions verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
