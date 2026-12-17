"""Check a Phase 2.7 schema-4 selection, decision or ready-slot replay report."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

SCHEMA_VERSION = 4
PAYLOAD_VERSION = 1


def reject_constant(name):
    raise ValueError(f"non-JSON constant {name}")


def reject_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def parse_report(data):
    report = json.loads(
        data.decode("utf-8"),
        parse_constant=reject_constant,
        object_pairs_hook=reject_duplicate_keys,
    )
    sv = report.get("schema_version")
    pv = report.get("payload_version")
    if type(sv) is not int or sv != SCHEMA_VERSION:
        raise ValueError(f"schema_version={sv!r}, want {SCHEMA_VERSION}")
    if type(pv) is not int or pv != PAYLOAD_VERSION:
        raise ValueError(f"payload_version={pv!r}, want {PAYLOAD_VERSION}")
    return report


def check_run_id(report):
    run_id = report.get("run_id")
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError(f"missing or invalid run_id={run_id!r}")
    return run_id


def read_report(path, runs_dir):
    data = Path(path).read_bytes()
    report = parse_report(data)
    run_id = check_run_id(report)
    copies = list(Path(runs_dir, run_id).glob("*.json"))
    if len(copies) != 1 or copies[0].read_bytes() != data:
        raise ValueError("expected one byte-identical archived report")
    return report


def read_archived_report(runs_dir):
    copies = list(Path(runs_dir).glob("*/*.json"))
    if len(copies) != 1:
        raise ValueError(f"expected one archived report, found {len(copies)}")
    report = parse_report(copies[0].read_bytes())
    if check_run_id(report) != copies[0].parent.name:
        raise ValueError("archived report is not in its run's directory")
    return report, copies[0]


def read_latest_report(path):
    report = parse_report(Path(path).read_bytes())
    check_run_id(report)
    return report


def check_preflight(report, timed=False):
    names = ["real_main", "phase0_synthetic", "high_exceptions", "forced_fallback"]
    if report["run_order"] == "reverse":
        names.reverse()
    if (not timed and report["mode"] != "preflight") or [p["name"] for p in report["pools"]] != names:
        raise ValueError("unexpected distribution order or missing preflight pool")
    configs = {(w, c) for w in ("fixed_routes", "complete_sublayer") for c in ("bf16", "SS", "GS", "SD", "GD")}
    residents, inputs = set(), set()
    for pool in report["pools"]:
        name, pf = pool["name"], pool["preflight"]
        if ((not timed and pool["workloads"] is not None) or pf["qualified"] is not True or pf["first_failure"] is not None
                or pf["slots"] != 384 or pf["bindings"] != 768 or pf["groups"] != 48 or pf["resident_layers"] != 40
                or pf["resident_bytes"] != 40 * 7356416 or pf["exception_slack_bytes"] != 8):
            raise ValueError(f"{name} has incomplete coverage or timing data in a preflight")
        residents.add(pf["resident_crc32c"])
        inputs.add(pf["down_inputs_sha256"])
        mem = pf["memory"]
        payload = 384 * (4374528 + 6291456) + pf["resident_bytes"] + pf["exception_list_bytes"] + 8
        if (mem["pressure_level"] != 1 or mem["swapins"] or mem["swapouts"] or mem["samples"] < 2
                or not payload <= mem["peak_device_bytes"] <= mem["recommended_bytes"]):
            raise ValueError(f"{name} has memory pressure or missing allocation evidence")
        rows = pf["compositions"]
        if (len(rows) != len(configs) or {(row["workload"], row["config"]) for row in rows} != configs
                or any(row["traced"] != 48 or row["untraced"] != 48 for row in rows)):
            raise ValueError(f"{name} missing composition checks")
        if len(pf["projections"]) != 2:
            raise ValueError(f"{name} missing projection")
        total = 0
        for shape, (key, rows, k, kernel) in zip(pf["projections"], [
                ("gate_up", 1024, 2048, "dec4w_s0"), ("down", 2048, 512, "dec4b_s0")]):
            n = shape["exception_bytes"]
            total += n
            if (shape["name"] != key or shape["verified_slots"] != 384 or not 0 <= n <= 384 * rows * k
                    or shape["exception_density"] != n / (384 * rows * k)):
                raise ValueError(f"{name} {key} invalid density or slot count")
            scalar, candidate = shape["paths"]
            groups = 384 * rows // 4
            if (scalar["variant"] != "scalar_s256" or scalar["staged"] + scalar["overflow_fallback"] != groups
                    or scalar["direct_by_design"] or candidate["variant"] != kernel or candidate["staged"]
                    or candidate["overflow_fallback"] or candidate["direct_by_design"] != groups
                    or candidate["mixed_threadgroups"] or scalar["max_words"] != candidate["max_words"]
                    or (scalar["max_words"] > 256) != bool(scalar["overflow_fallback"])):
                raise ValueError(f"{name} {key} invalid path counts")
            # The generators draw outliers with these probabilities and each outlier costs one exception
            # byte. Over a whole pool the standard deviation of the density is below 0.00002.
            want = {"phase0_synthetic": 0.015, "high_exceptions": 0.10}.get(name)
            if want is not None and abs(shape["exception_density"] - want) > 0.0005:
                raise ValueError(f"{name} {key} exception density is not the generator's")
            if name == "forced_fallback" and (n != 384 * rows * 509 // 2 or scalar["staged"] != groups // 2
                    or scalar["max_words"] != 257 or scalar["mixed_threadgroups"] != groups // 4):
                raise ValueError(f"{name} {key} missing mixed fallback")
        if pf["exception_list_bytes"] != (935252630 if name == "real_main" else total):
            raise ValueError(f"{name} unexpected global exception extent")
    if len(residents) != 1 or len(inputs) != 4 or any(len(digest) != 64 for digest in inputs):
        raise ValueError("resident mismatch or reused down inputs")


def quantile(values, q):
    values = sorted(values)
    pos = q * (len(values) - 1)
    i = int(pos)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (pos - i)


def duration(value, *, allow_zero=False):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise ValueError("invalid timing interval")
    return value


def check_series(cell, dispatches, payload):
    samples = cell["samples"]
    summary = cell["summary"]
    if summary["sample_count"] != len(samples):
        raise ValueError("incorrect sample count")
    metrics = {}
    for sample in samples:
        cmds = sample["submissions"]
        if ([cmd["dispatches"] for cmd in cmds] != dispatches or sample["dispatches"] != sum(dispatches)
                or sample["output_verified"] is not True):
            raise ValueError("incorrect command split or unverified output")
        gpu = sum(duration(cmd["gpu_us"]) for cmd in cmds)
        commits = sum(duration(cmd["commit_wall_us"]) for cmd in cmds)
        encode = sum(duration(cmd["encode_us"]) for cmd in cmds)
        host = {k: duration(sample[k], allow_zero=True)
                for k in ("prepare_us", "slot_lookup_us", "select_routes_us", "set_routes_us")}
        wall = duration(sample["wall_us"])
        rate = payload / (gpu * 1000)
        if (gpu != sample["gpu_us"] or commits + encode + sum(host.values()) > wall + 1e-6
                or rate != sample["bf16_equivalent_gbps"]):
            raise ValueError("incorrect GPU sum, overlapping intervals or invalid logical throughput")
        values = {"gpu_us": gpu, "wall_us": wall, "bf16_equivalent_gbps": rate, "encode_us": encode,
                  "commit_wall_us": commits, "prepare_us": host["prepare_us"], "slot_lookup_us": host["slot_lookup_us"]}
        if len(cmds) == 2:
            values.update(router_commit_wall_us=cmds[0]["commit_wall_us"], select_routes_us=host["select_routes_us"],
                          set_routes_us=host["set_routes_us"])
        elif host["select_routes_us"] or (dispatches != [18] and host["set_routes_us"]):
            raise ValueError("unexpected host routing")
        for key, value in values.items():
            metrics.setdefault(key, []).append(value)
    for name, values in metrics.items():
        for p in (50, 95):
            if not math.isclose(summary[name][f"p{p}"], quantile(values, p / 100), rel_tol=1e-12):
                raise ValueError(f"invalid {name} p{p}")


def check_timing(report):
    reverse = report["run_order"] == "reverse"
    if (report["run_order"] not in ("forward", "reverse") or reverse != (report["run"] % 2 == 0)
            or report["mode"] != f'run{report["run"]}'):
        raise ValueError("invalid run order")
    workloads = [
        ("single_gate_up", 384, [1], 0, [0]), ("single_down", 384, [1], 0, [1]),
        ("eight_gate_up", 48, [8], 0, [0]), ("eight_down", 48, [8], 0, [1]),
        ("fixed_routes", 48, [18], 57344, [0, 1]), ("complete_sublayer", 48, [1, 23], 69136, [0, 1]),
    ]
    if reverse:
        workloads.reverse()
    total = warm = 0
    digest = hashlib.sha256()
    for pool in report["pools"]:
        if pool["timing_failure"] is not None or [w["name"] for w in pool["workloads"]] != [w[0] for w in workloads]:
            raise ValueError("missing or misordered timed workload")
        projections = pool["preflight"]["projections"]
        for work, (name, n, dispatches, scratch, shapes) in zip(pool["workloads"], workloads):
            cells = work["configs"]
            keys = ["bf16", "SS", "GS", "SD", "GD"] if len(shapes) == 2 else ["bf16", "S", "GD"[shapes[0]]]
            if ([cell["name"] for cell in cells] != keys or work["scratch_high_water_bytes"] != scratch
                    or work["unique_items"] != n):
                raise ValueError(f"invalid {name} configs, scratch or item count")
            m = len(keys) - 1
            order = []
            for step in range(n * m):
                order.append((step % n, 1 + (step % n + step // n) % m))
                if (step + 1) % m == 0:
                    order.append((step // m, 0))
            if reverse:
                order.reverse()
            visits = work["warmup_events"]
            if not visits or len(visits) % len(order):
                raise ValueError("partial warmup cycle")
            budgets = [0.0] * len(keys)
            for index, (cycle, item, c, us) in enumerate(visits):
                if (cycle != index // len(order) or order[index % len(order)] != (item, c)
                        or (index % len(order) == 0 and min(budgets) >= 50000)):
                    raise ValueError("incorrect warmup rotation")
                budgets[c] += duration(us)
            warm += len(visits)
            events = [None] * (2 * len(order))
            ranks = 384 // n
            routed = ranks * sum([4194304, 2097152][p] for p in shapes)
            resident, padding = (7344128, 12288) if len(dispatches) == 2 else (0, 0)
            item_exceptions = {}
            for c, cell in enumerate(cells):
                if (cell["warmup_count"] != len(visits) // len(keys) or cell["warmup_count"] < 4
                        or cell["warmup_wall_us"] != budgets[c] or budgets[c] < 50000 or len(cell["samples"]) != 2 * n):
                    raise ValueError("incomplete per-configuration warmup or measurement")
                exact = cell["exactness"]
                if exact["qualified"] is not True or any(exact[k] != 0 for k in (
                        "f32_diffs", "bf16_diffs", "nonfinite", "route_mismatches", "binding_errors", "path_mismatches")):
                    raise ValueError("failed exactness")
                paths = []
                for p, key in enumerate(("gate_up", "down")):
                    variant = None
                    if c and p in shapes:
                        v = int("GD"[p] in keys[c])
                        variant = projections[p]["paths"][v]["variant"]
                        paths.append(f"preflight.projections[{p}].paths[{v}]")
                    if cell[key + "_variant"] != variant:
                        raise ValueError("wrong kernel")
                packed = ranks * sum([2899968, 1474560][p] for p in shapes) if c else 0
                if (cell["preflight_paths"] != paths or cell["packed_bytes"] != packed
                        or cell["routed_bf16_bytes"] != routed or cell["resident_bf16_bytes"] != resident
                        or cell["gate_padding_bytes"] != padding):
                    raise ValueError("unexpected payload or path reference")
                check_series(cell, dispatches, routed + resident + padding)
                esc = [0, 0]
                for s in cell["samples"]:
                    ix = s["event_index"]
                    if not 0 <= ix < len(events) or events[ix] is not None or s["exception_bytes"] < 0:
                        raise ValueError("duplicate event or invalid exception length")
                    events[ix] = (s["cycle"], s["item"], c)
                    esc[s["cycle"]] += s["exception_bytes"]
                    if c and item_exceptions.setdefault(s["item"], s["exception_bytes"]) != s["exception_bytes"]:
                        raise ValueError("exception length differs between paired visits")
                expected = sum(projections[p]["exception_bytes"] for p in shapes) if c else 0
                if esc != [expected, expected]:
                    raise ValueError("exception totals differ from preflight")
            for ix, (cycle, item, c) in enumerate(events):
                expected_cycle = 1 - ix // len(order) if reverse else ix // len(order)
                if cycle != expected_cycle or (item, c) != order[ix % len(order)]:
                    raise ValueError("incorrect measured rotation")
                digest.update(f'{pool["name"]}/{name}/{cycle}/{item}/{keys[c]}\n'.encode())
            total += len(events)
    audit = [o for o in report["observations"] if o["kind"] == "completed_schedule"]
    if (total != 24576 or len(audit) != 1 or audit[0]["measured_events"] != total
            or audit[0]["warmup_events"] != warm or audit[0]["order_sha256"] != digest.hexdigest()
            or report["workload_manifest"]["observed_min_reuse_distance_bytes"] !=
            {"gate_up": 376 * 2899968, "down": 376 * 1474560}):
        raise ValueError("invalid completed event log")


def check_host_costs(report):
    rows = report.get("host_costs")
    if report.get("passed") is not True:
        if rows != []:
            raise ValueError("failed decision published host costs")
        return
    selected = report.get("selected_pair")
    if (selected not in ("SS", "GS", "SD", "GD") or not isinstance(rows, list)
            or not all(isinstance(row, dict) for row in rows)):
        raise ValueError("missing selected pair or host costs")
    expected = {(run, config) for run in (1, 2) for config in {"SS", selected}}
    for row in rows:
        key = (row.get("run"), row.get("config"))
        if type(key[0]) is not int or not isinstance(key[1], str) or key not in expected:
            raise ValueError("unexpected or duplicate host cost entry")
        expected.remove(key)
        if (row.get("pool") != "real_main" or row.get("workload") != "complete_sublayer"
                or row.get("method") != "per_sample_wall_minus_gpu"
                or row.get("p50_host_us", False) is not None or row.get("p95_host_us", False) is not None):
            raise ValueError("wall minus GPU time must be labeled separately from unmeasured host time")
        n, negative = row.get("sample_count"), row.get("negative_count")
        if type(n) is not int or n <= 0 or type(negative) is not int or not 0 <= negative <= n:
            raise ValueError("invalid wall minus GPU sample counts")
        quantiles = [row.get(f"p{p}_wall_minus_gpu_us") for p in (50, 95)]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in quantiles) or quantiles[0] > quantiles[1]:
            raise ValueError("invalid wall minus GPU quantiles")
    if expected:
        raise ValueError("missing host cost entry")


def check_replay(report, requested=None):
    def digest(value):
        return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)

    rev = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    if (report["mode"] != "replay" or report["seed"] != 1 or report["expected_revision"] != rev
            or report["source_revision"] != rev or report["source_revision_evidence"] not in ("shard_metadata", "snapshot_path")
            or not report["device"] or not report["repo_revision"] or not digest(report["kernel_sha256"])
            or not all(digest(report["qualification_identity"][name + "_sha256"])
                       for name in ("build", "expert_manifest", "expert_index", "resident_manifest"))):
        raise ValueError("wrong replay provenance")
    pairs = ["SS", "GS", "SD", "GD"]
    pair = report["requested_pair"]
    if pair not in ["all", "selected", "scalar", *pairs] or (requested is not None and pair != requested):
        raise ValueError("unexpected pair request")
    if pair == "selected" and (
        report["device"] != "Apple M5 Pro"
        or report["kernel_sha256"] != "eef3a22e7a4c9853c7e58dd68903f1ba3729a41a4c49de5c99744e0eb0503d90"
    ):
        raise ValueError("unqualified selected replay")
    pair = {"selected": "GD", "scalar": "SS"}.get(pair, pair)
    placements = ["contiguous", "shuffled_holes", "split_buffers"]
    expected = [(layout, code) for layout in placements for code in pairs if pair in ("all", code)]
    if [(r["placement"], r["pair"]) for r in report["replays"]] != expected:
        raise ValueError("incomplete or repeated replay")
    c = report["controls"]
    if ((c["group"], c["layer"], c["input"], c["input_seed"]) != ("main", 0, 0, "0xf2f68ff2fbdd6ee6")
            or (c["routed_scratch_bytes"], c["sublayer_scratch_bytes"], c["output_bytes"]) != (57344, 69136, 4096)
            or c["guard_bytes"] != 64 or c["exception_buffer_bytes"] != 935252630 + 8
            or any(type(c[key]) is not int or not 0 <= c[key] < 2**32 for key in ("exception_crc32c", "resident_crc32c"))):
        raise ValueError("unexpected replay input or layout")
    ids = [29, 30, 226, 132, 245, 85, 10, 41]
    primary, peer = c["inputs"]
    # Rank weights from the pinned P2.6 full sweep and the half-scale host router.
    for lane, scale, crc, weights in [
        (primary, 1, 32227773, "3e3996ef 3e265c86 3e1ebe41 3e018ffa 3dd0366f 3dccfc0f 3dbd946b 3da4b5b3"),
        (peer, 0.5, 479817111, "3e1b9f10 3e1356de 3e0fed1c 3e0206c8 3de91c28 3de74bc0 3dde6f63 3dcf5512"),
    ]:
        if (lane["scale"] != scale or lane["input_crc32c"] != crc or lane["expert_ids"] != ids
                or lane["weight_f32_bits"] != ["0x" + w for w in weights.split()]
                or not digest(lane["bf16_output_sha256"]) or not digest(lane["bf16_routed_sha256"])):
            raise ValueError("wrong BF16 reference or route bits")
    y, z, routed = primary["bf16_output_sha256"], peer["bf16_output_sha256"], primary["bf16_routed_sha256"]
    if y == z:
        raise ValueError("concurrent outputs are indistinguishable")
    checks = {
        "stale_layer", "wrong_expert", "missing_slot", "duplicate_id", "duplicate_slot", "nonfinite_weight",
        "short_scratch", "overlap", "resident_overlap", "wrong_encode", "wrong_commit", "cancel", "unbound_offset",
        "partial_commit", "rebind_before_commit", "invalidated_commit", "unchanged_canaries", "scratch_conflict",
        "output_conflict", "two_in_flight", "wrong_wait", "in_flight_rebind", "last_reader", "partial_binding",
        "stale_generation", "rebound_both", "quarantine", "guard_bytes",
    }
    # Global base and both lengths in rank order, independently read by test-selection-manifest.
    ranges = [(2651990, 73194, 28832), (2754016, 70761, 28169), (20737809, 63897, 27992), (12161465, 65421, 28337),
              (22455636, 63955, 28215), (7821220, 64331, 27756), (913874, 61734, 28192), (3791716, 64595, 28082)]
    for r in report["replays"]:
        layout, code = r["placement"], r["pair"]
        if (r["gate_up_variant"] != ("dec4w_s0" if code[0] == "G" else "scalar_s256")
                or r["down_variant"] != ("dec4b_s0" if code[1] == "D" else "scalar_s256")
                or set(r["checks"]) != checks or len(r["checks"]) != len(checks)):
            raise ValueError("missing lifetime evidence or incorrect variant")
        if r["output_sha256"] != {
            "serial": y, "concurrent": y, "sublayer_trace": y, "reuse": y, "peer_serial": z,
            "peer_concurrent": z, "routed": routed, "routed_trace": routed,
        }:
            raise ValueError("replay output differs from BF16")
        order = list(range(8)) if layout == "contiguous" else [5, 2, 7, 0, 6, 4, 1, 3]
        if [slot["rank"] for slot in r["slots"]] != order:
            raise ValueError("wrong slot permutation")
        offsets = [64, 64]
        for i, slot in enumerate(r["slots"]):
            b = i % 2 if layout == "split_buffers" else 0
            if layout == "shuffled_holes":
                offsets[b] += (1 + i % 3) * 4096
            rank = order[i]
            if (slot["slot_index"], slot["expert_id"], slot["physical_slot"], slot["generation"], slot["buffer"]) != (
                    i, ids[rank], 100 + i, 1, b):
                raise ValueError("incorrect slot key or backing buffer")
            base, gate, down = ranges[rank]
            for name, rows, k, size, length in [
                ("gate_up", 1024, 2048, 2899968, gate), ("down", 2048, 512, 1474560, down),
            ]:
                if slot[name] != {
                    "rows": rows, "k": k, "offset": offsets[b], "bytes": size,
                    "exception_base": base, "exception_length": length,
                }:
                    raise ValueError(f"{layout} rank {rank} incorrect {name} binding")
                offsets[b] += size
                base += length
        if any(s["buffer_bytes"] != offsets[s["buffer"]] + 64 for s in r["slots"]):
            raise ValueError("wrong packed allocation size")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--runs-dir")
    ap.add_argument("--kind", required=True)
    ap.add_argument("--pair")
    ap.add_argument("--expect-passed", action="store_true")
    ap.add_argument("--stage")
    ap.add_argument("--field")
    ap.add_argument("--outcome")
    ap.add_argument("--forbid", action="append", default=[])
    ap.add_argument("--write-failed", choices=("json", "runs_copy"))
    args = ap.parse_args()
    if args.json is None and args.runs_dir is None:
        ap.error("give --json, --runs-dir or both")

    path = args.json
    try:
        if args.json is None:
            report, path = read_archived_report(args.runs_dir)
        elif args.runs_dir is None:
            report = read_latest_report(args.json)
        else:
            report = read_report(args.json, args.runs_dir)
    except (OSError, ValueError) as exc:
        sys.exit(f"FAIL: {path or args.runs_dir}: {exc}")

    problems = []
    if report.get("kind") != args.kind:
        problems.append(f"kind={report.get('kind')!r}, want {args.kind!r}")
    if not report.get("started_utc") or not report.get("finished_utc"):
        problems.append("missing started_utc or finished_utc")

    want_passed = bool(args.expect_passed)
    want_status = "passed" if want_passed else "failed"
    if report.get("status") != want_status or report.get("passed") is not want_passed:
        problems.append(f"status={report.get('status')!r} passed={report.get('passed')!r}, want {want_status}/{want_passed}")

    error = report.get("error")
    if not want_passed:
        if not isinstance(error, dict):
            problems.append("missing error object on failed report")
        else:
            if args.stage is not None and error.get("stage") != args.stage:
                problems.append(f"error.stage={error.get('stage')!r}, want {args.stage!r}")
            if args.field is not None and error.get("field") != args.field:
                problems.append(f"error.field={error.get('field')!r}, want {args.field!r}")
            if not error.get("message"):
                problems.append("error.message is empty")
    elif error is not None:
        problems.append(f"expected null error on passing report, got {error!r}")

    if args.outcome is not None and report.get("outcome") != args.outcome:
        problems.append(f"outcome={report.get('outcome')!r}, want {args.outcome!r}")

    if args.kind == "ready_slot_replay" and want_passed:
        try:
            check_replay(report, args.pair)
        except (IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
            problems.append(f"invalid replay evidence: {exc}")
    if args.kind in ("f11_kernel_selection_preflight", "f11_kernel_selection_run") and want_passed:
        try:
            timed = args.kind == "f11_kernel_selection_run"
            check_preflight(report, timed)
            if timed:
                check_timing(report)
        except (IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
            problems.append(f"invalid selection evidence: {exc}")
    if args.kind == "f11_kernel_selection_decision":
        try:
            check_host_costs(report)
        except (ValueError, OverflowError) as exc:
            problems.append(str(exc))
    if args.kind == "f11_kernel_selection_decision" and not want_passed:
        if report.get("outcome") not in ("open", "invalidated") or report.get("decision_open") is not True:
            problems.append("failed decision must remain open")
        for key in ("selected_pair", "selected_variants", "gates"):
            if report.get(key) is not None:
                problems.append(f"failed decision published {key}")
        if report.get("bf16_speedups"):
            problems.append("failed decision published speedup claims")
        if report.get("decision_kind") == "report_write_failed" and not report.get("recomputed_pools"):
            problems.append("write failure lost completed observations")

    written = {
        "json": True if args.json is not None or args.write_failed == "json" else None,
        "runs_copy": True if args.runs_dir is not None or args.write_failed == "runs_copy" else None,
    }
    if args.write_failed:
        written[args.write_failed] = False
    if report.get("report_write") != written:
        problems.append(f"report_write={report.get('report_write')!r}, want {written!r}")

    raw_text = Path(path).read_text(encoding="utf-8")
    for needle in args.forbid:
        if needle and needle in raw_text:
            problems.append(f"report contains local path {needle!r}")

    if problems:
        sys.exit("FAIL: " + str(path) + ": " + "; ".join(problems))


if __name__ == "__main__":
    main()
