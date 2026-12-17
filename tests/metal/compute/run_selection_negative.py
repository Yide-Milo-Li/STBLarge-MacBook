"""Negative and persistence tests for selection tools and ready-slot replay.

Runs without Metal GPU or a checkpoint on disk. Verifies strict argument parsing,
missing/unusable inputs, rejection of stale pre-1eb645b full reports, fresh run IDs,
stale latest report cleanup, failed report persistence, failure of either output
destination, concurrent race safety, and path redaction.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from check_selection_report import check_host_costs, parse_report, read_report

PINNED_REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
PLANTED = '{"status": "passed", "passed": true}\n'


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plant(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PLANTED, encoding="utf-8")


def cleanup_planted_if_untouched(path: Path):
    if path.exists() and path.read_text(encoding="utf-8") == PLANTED:
        path.unlink()


def run_checked(cmd, expected_rc, cwd=None):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, check=False, timeout=60)
    if res.returncode != expected_rc:
        raise AssertionError(
            f"command {cmd!r} exited {res.returncode}, expected {expected_rc}\nstderr:\n{res.stderr.decode('utf-8', 'replace')}"
        )
    return res


def check_report(checker, json_path, runs_dir, kind, stage=None, field=None, outcome=None,
                 write_failed=None, expect_passed=False, forbid=()):
    cmd = [sys.executable, str(checker), "--kind", kind]
    if json_path is not None:
        cmd.extend(["--json", str(json_path)])
    if runs_dir is not None:
        cmd.extend(["--runs-dir", str(runs_dir)])
    if expect_passed:
        cmd.append("--expect-passed")
    if stage is not None:
        cmd.extend(["--stage", stage])
    if field is not None:
        cmd.extend(["--field", field])
    if outcome is not None:
        cmd.extend(["--outcome", outcome])
    if write_failed is not None:
        cmd.extend(["--write-failed", write_failed])
    for f in forbid:
        if f:
            cmd.extend(["--forbid", str(f)])
    run_checked(cmd, 0)


IDENTITY = {
    "build_sha256": "c" * 64,
    "expert_manifest_sha256": "d" * 64,
    "expert_index_sha256": "e" * 64,
    "resident_manifest_sha256": "f" * 64,
}


def make_full_gate(archive):
    # Borrow the production ledger shape for synthetic tests only. Never edit the archive.
    gate = json.loads(archive.read_bytes())
    gate.update(
        run_id="20261217T060000Z-1001",
        started_utc="2026-12-17T06:00:00Z",
        finished_utc="2026-12-17T06:04:30Z",
        repo_revision="1eb645b4c88ddbdbfc3a5c501407fca3cc4bc039",
        source_revision=PINNED_REV,
        source_revision_evidence="snapshot_path",
        kernel_sha256="a" * 64,
        qualification_identity=IDENTITY.copy(),
    )
    return gate


POOLS = ("real_main", "phase0_synthetic", "high_exceptions", "forced_fallback")
WORKLOADS = [
    ("single_gate_up", 1, True, ["bf16", "S", "G"]),
    ("single_down", 1, True, ["bf16", "S", "D"]),
    ("eight_gate_up", 8, False, ["bf16", "S", "G"]),
    ("eight_down", 8, False, ["bf16", "S", "D"]),
    ("fixed_routes", 18, False, ["bf16", "SS", "GS", "SD", "GD"]),
    ("complete_sublayer", 24, False, ["bf16", "SS", "GS", "SD", "GD"]),
]
# kRouteArchiveSha256 in selection_manifest.h.
ROUTE_ARCHIVE_SHA256 = "d77e2b340f822fa7cfe92d713c68a1d786491524b02c12dad11227712bee69ad"
EMBEDDED_MANIFEST_KEYS = ("forward_schedule_sha256", "route_archive_sha256", "groups")


def make_workload_manifest():
    """The manifest a production run embeds, written without the C++ producer.

    select_kernels recomputes both digests, so these are the bytes of schedule_sha256 and
    groups_json. The offsets and checksums are placeholders that it does not interpret.
    """
    lines = []
    for pool in POOLS:
        for wname, _, per_slot, cfgs in WORKLOADS:
            items, m = (384 if per_slot else 48), len(cfgs) - 1
            for cycle in range(2):
                for rotation in range(m):
                    for item in range(items):
                        lines.append(f"{pool}/{wname}/{cycle}/{item}/{cfgs[1 + (item + rotation) % m]}\n")
                        if (item + 1) % m == 0:
                            lines.append(f"{pool}/{wname}/{cycle}/{(rotation * items + item) // m}/bf16\n")
    forward = hashlib.sha256("".join(lines).encode()).hexdigest()
    groups = []
    for index in range(48):
        slots = []
        for rank in range(8):
            physical = (101 * (index * 8 + rank) + 17) % 384
            slot = {"rank": rank, "expert_id": rank + 8 * (index // 40), "weight_f32_bits": "0x3e000000",
                    "physical_slot": physical, "down_input_crc32c": 0}
            for name, offset, size in (("gate_up", 0, 2899968), ("down", 2899968, 1474560)):
                slot[name] = {"packed_offset": physical * 4374528 + offset, "bf16_offset": 0, "store_offset": offset,
                              "packed_bytes": size, "exception_offset": 0, "exception_bytes": 0, "crc_block": 0,
                              "crc_orig": 0}
            slots.append(slot)
        groups.append({"group": "main", "layer": index % 40, "input": index // 40,
                       "input_seed": f"0x{index:016x}", "input_crc32c": 0, "slots": slots})
    data = json.dumps(groups, separators=(",", ":"))
    return {
        "manifest_version": 1,
        "manifest_sha256": hashlib.sha256((forward + "\n" + data).encode()).hexdigest(),
        "forward_schedule_sha256": forward,
        "route_archive_sha256": ROUTE_ARCHIVE_SHA256,
        "seed": 1,
        "slot_count": 384,
        "group_count": 48,
        "cycles": 2,
        "min_reuse_distance_bytes": 536870912,
        "observed_min_reuse_distance_bytes": {"gate_up": 1090387968, "down": 554434560},
        "groups": groups,
    }


def make_prod_run(run_num, run_id, order):
    workloads = WORKLOADS
    var_map = {
        ("single_gate_up", "bf16"): (None, None),
        ("single_gate_up", "S"): ("scalar_s256", None),
        ("single_gate_up", "G"): ("dec4w_s0", None),
        ("single_down", "bf16"): (None, None),
        ("single_down", "S"): (None, "scalar_s256"),
        ("single_down", "D"): (None, "dec4b_s0"),
        ("eight_gate_up", "bf16"): (None, None),
        ("eight_gate_up", "S"): ("scalar_s256", None),
        ("eight_gate_up", "G"): ("dec4w_s0", None),
        ("eight_down", "bf16"): (None, None),
        ("eight_down", "S"): (None, "scalar_s256"),
        ("eight_down", "D"): (None, "dec4b_s0"),
        ("fixed_routes", "bf16"): (None, None),
        ("fixed_routes", "SS"): ("scalar_s256", "scalar_s256"),
        ("fixed_routes", "GS"): ("dec4w_s0", "scalar_s256"),
        ("fixed_routes", "SD"): ("scalar_s256", "dec4b_s0"),
        ("fixed_routes", "GD"): ("dec4w_s0", "dec4b_s0"),
        ("complete_sublayer", "bf16"): (None, None),
        ("complete_sublayer", "SS"): ("scalar_s256", "scalar_s256"),
        ("complete_sublayer", "GS"): ("dec4w_s0", "scalar_s256"),
        ("complete_sublayer", "SD"): ("scalar_s256", "dec4b_s0"),
        ("complete_sublayer", "GD"): ("dec4w_s0", "dec4b_s0"),
    }

    pools = []
    for pname in POOLS:
        wlist = []
        for wname, dispatches, per_slot, cfgs in workloads:
            items = 384 if per_slot else 48
            clist = []
            for index, cname in enumerate(cfgs):
                gu_v, dn_v = var_map[(wname, cname)]
                gpu_v = 130.0 if cname == "bf16" else (120.0 if cname in ("S", "SS") else 100.0)
                wall_v = 230.0 if cname == "bf16" else (220.0 if cname in ("S", "SS") else 190.0)
                samples = []
                for cyc in range(2):
                    for itm in range(items):
                        m = len(cfgs) - 1
                        if index:
                            event = ((index - 1 - itm) % m) * items + itm
                            event += event // m
                        else:
                            event = itm * (m + 1) + m
                        event += cyc * items * (m + 1)
                        ev = event if order == "forward" else 2 * items * (m + 1) - 1 - event
                        samples.append({
                            "cycle": cyc,
                            "item": itm,
                            "event_index": ev,
                            "dispatches": dispatches,
                            "output_verified": True,
                            "gpu_us": gpu_v,
                            "wall_us": wall_v,
                        })
                clist.append({
                    "name": cname,
                    "gate_up_variant": gu_v,
                    "down_variant": dn_v,
                    "exactness": {
                        "qualified": True,
                        "f32_diffs": 0,
                        "bf16_diffs": 0,
                        "nonfinite": 0,
                        "route_mismatches": 0,
                        "binding_errors": 0,
                        "path_mismatches": 0,
                    },
                    "samples": samples,
                    "summary": {
                        "sample_count": len(samples),
                        "gpu_us": {"p50": gpu_v, "p95": gpu_v, "min": gpu_v, "mean": gpu_v},
                        "wall_us": {"p50": wall_v, "p95": wall_v, "min": wall_v, "mean": wall_v},
                    },
                })
            wlist.append({"name": wname, "configs": clist})
        pools.append({"name": pname, "workloads": wlist})

    return {
        "schema_version": 4,
        "payload_version": 1,
        "kind": "f11_kernel_selection_run",
        "run_id": run_id,
        "started_utc": f"2026-12-17T06:{run_num}0:00Z",
        "finished_utc": f"2026-12-17T06:{run_num}2:00Z",
        "status": "passed",
        "passed": True,
        "mode": f"run{run_num}",
        "seed": 1,
        "repo_revision": "1eb645b4c88ddbdbfc3a5c501407fca3cc4bc039",
        "expected_revision": PINNED_REV,
        "source_revision": PINNED_REV,
        "source_revision_evidence": "snapshot_path",
        "error": None,
        "report_write": {"json": True, "runs_copy": True},
        "run": run_num,
        "run_order": order,
        "interrupted": False,
        "qualification_identity": IDENTITY.copy(),
        "build": {
            "toolchain": {
                "compiler": "Apple LLVM 21.0.0",
                "cxx_standard": "c++17",
                "flags_fingerprint": IDENTITY["build_sha256"],
            }
        },
        "host": {
            "os_name": "macOS",
            "os_version": "27.3",
            "os_build": "26C62",
            "kernel_release": "27.3.0",
            "architecture": "arm64",
            "power_source": "ac_power",
            "power_mode": "high_power",
            "low_power_mode": False,
            "thermal_state_start": "nominal",
            "thermal_state_end": "nominal",
        },
        "stores": {
            "expert_store_open": True,
            "resident_store_open": True,
            "expert_tag": "c9d2c9b50764e3779cc9f33a2477a711e23ab329",
            "resident_tag": "c9d2c9b50764e3779cc9f33a2477a711e23ab329",
        },
        "kernel_sha256": "a" * 64,
        "device": {
            "name": "Apple M5 Pro",
            "thread_execution_width": 32,
            "max_total_threads_per_threadgroup": 1024,
            "max_threadgroup_memory_bytes": 32768,
            "max_buffer_length_bytes": 30150672384,
            "has_unified_memory": True,
        },
        "compiler_settings": {
            "language_version": "MTLLanguageVersion3_2",
            "math_mode": "MTLMathModeSafe",
            "math_floating_point_functions": "MTLMathFloatingPointFunctionsPrecise",
            "fast_math_enabled": False,
        },
        "workload_manifest": make_workload_manifest(),
        "pools": pools,
    }


def exercise_evidence(binary, fixtures, scratch, runs):
    count = 0
    paths = [fixtures / f"{key}.json" for key in ("full", "run1", "run2")]
    original = [p.read_bytes() for p in paths]
    latest = scratch / "evidence.json"

    def reject(label, changed, outcome="open", *, blocked=False, quarantined=()):
        nonlocal count
        cmd = [str(binary)]
        for i, option in enumerate(("--full-report", "--run1", "--run2")):
            path = paths[i]
            if i in changed:
                path = fixtures / f"mutation-{i}.json"
                obj = changed[i]
                path.write_bytes(obj if isinstance(obj, bytes) else json.dumps(obj).encode())
            cmd.extend([option, str(path)])
        run_checked(cmd + ["--json", str(latest), "--runs-dir", str(runs)], 1)
        doc = read_report(latest, runs)
        if (doc["outcome"] != outcome or doc["passed"] or doc["selected_pair"] is not None
                or not doc["decision_open"] or doc["signoff_blocked"] != blocked
                or set(doc["quarantined_candidates"]) != set(quarantined)
                or (blocked and "bf16" not in doc["invalid_controls"])
                or "/Volumes/PRIVATE" in latest.read_text()):
            raise AssertionError(f"{label}: wrong outcome or leaked path: {doc['error']}")
        count += 1

    for n in (0, 1, 2):
        docs = {}
        for i in (1, 2):
            doc = docs[i] = json.loads(original[i])
            doc["workload_manifest"]["cycles"] = (1 << 32) + n
            for pool in doc["pools"]:
                for wl in pool["workloads"]:
                    for cfg in wl["configs"]:
                        cfg.pop("summary")
                        cfg["samples"] = [s for s in cfg["samples"] if s["cycle"] < n]
        reject(f"wrapped cycles {n}", docs)
    for field, value in (("failure_count", 1), ("failures", [{}]), ("layers", []), ("sublayers", []),
                         ("finished_utc", "2026-12-17T06:10:01Z")):
        gate = json.loads(original[0])
        gate[field] = value
        reject(field, {0: gate})
    for field in ("dispatches", "output_comparisons", "packed_bytes", "exception_bytes"):
        gate = json.loads(original[0])
        gate["coverage"][field] = 0
        reject(field, {0: gate})
    for key in ("layers", "sublayers"):
        gate = json.loads(original[0])
        gate[key][1] = gate[key][0]
        reject("duplicate " + key, {0: gate})
    for mutate in (
        lambda g: g["coverage"]["path_words"].append(g["coverage"]["path_words"][0]),
        lambda g: g["layers"][0]["path_words"][0].update(gpu_direct=1),
        lambda g: g["layers"][0].update(projections=511),
        lambda g: g["sublayers"][0].update(passed=False),
        lambda g: g["sublayers"][0]["comparisons_ran"].update(bf16_vs_host=False),
        lambda g: g["sublayers"][0]["runs"][2].update(gate_up_kernel="scalar_s256"),
        lambda g: g.pop("qualification_identity"),
    ):
        gate = json.loads(original[0])
        mutate(gate)
        reject("incomplete gate", {0: gate})
    for field in ("gpu_direct", "predicted_direct", "groups"):
        gate = json.loads(original[0])
        gate["coverage"]["path_words"][2][field] = 0
        reject(field, {0: gate})
    for key in IDENTITY:
        r = json.loads(original[1])
        r["qualification_identity"][key] = "a" * 64
        if key == "build_sha256":
            r["build"]["toolchain"]["flags_fingerprint"] = "a" * 64
        reject(key, {1: r})
    for rev in ("unknown-dirty", "b" * 40 + "-dirty"):
        reject("dirty", {i: dict(json.loads(data), repo_revision=rev) for i, data in enumerate(original)})
    for mutate in (
        lambda r: r["device"].update(max_total_threads_per_threadgroup=2**32 + 1024),
        lambda r: r.update(run_id="/Volumes/PRIVATE/report"),
        lambda r: r.update(started_utc="2026-02-30T06:10:00Z"),
        lambda r: r.update(finished_utc="2026-12-17T06:09:59Z"),
        lambda r: r.update(finished_utc="2026-12-17T06:20:01Z"),
        lambda r: r["host"].update(power_source="battery_power"),
        lambda r: r["host"].update(power_mode="automatic"),
        lambda r: r["host"].update(low_power_mode=True),
        lambda r: r["stores"].update(expert_tag="unknown"),
        lambda r: r["workload_manifest"].update(min_reuse_distance_bytes=2**31),
        lambda r: r["workload_manifest"].update(cycles=3),
        lambda r: r["workload_manifest"].update(groups=[]),
        lambda r: r["workload_manifest"].update(route_archive_sha256="0" * 64),
        lambda r: r["pools"][0]["workloads"][0]["configs"][0].update(gate_up_variant="/Volumes/PRIVATE/a"),
        lambda r: r.pop("passed"),
        lambda r: r.update(mode="run2"),
        lambda r: r["build"]["toolchain"].update(flags_fingerprint="0" * 64),
        lambda r: r["pools"][0]["workloads"][0].update(name="/Volumes/PRIVATE/workload"),
        lambda r: r["pools"][0]["workloads"][0]["configs"][0].update(name="/Volumes/PRIVATE/config"),
    ):
        r = json.loads(original[1])
        mutate(r)
        reject("invalid evidence", {1: r})
    reject("bad order", {1: dict(json.loads(original[1]), run_order="reverse"),
                         2: dict(json.loads(original[2]), run_order="forward")})
    reject("UTF-8", {1: original[1].replace(b"20261217T061000Z", b"bad\xff")})
    reject("private duplicate key", {1: b'{"/Volumes/PRIVATE/x":1,"/Volumes/PRIVATE/x":2}'})
    r = json.loads(original[1])
    r["pools"][0]["workloads"][0]["configs"][0]["samples"][0]["event_index"] = 2**64 - 1
    reject("event out of bounds", {1: r}, "invalidated")
    r = json.loads(original[1])
    a, b = r["pools"][0]["workloads"][0]["configs"][0]["samples"][:2]
    a["event_index"], b["event_index"] = b["event_index"], a["event_index"]
    reject("swapped visits", {1: r}, "invalidated")
    for field in ("gate_up", "down"):
        mutated = {i: json.loads(original[i]) for i in (1, 2)}
        for run in mutated.values():
            run["workload_manifest"]["observed_min_reuse_distance_bytes"][field] += 1
        reject("impossible reuse", mutated)
    # Both runs agree on the digest, and neither carries the groups it should cover.
    mutated = {i: json.loads(original[i]) for i in (1, 2)}
    for run in mutated.values():
        for key in EMBEDDED_MANIFEST_KEYS:
            del run["workload_manifest"][key]
    reject("digest without groups", mutated)
    r = json.loads(original[1])
    r["workload_manifest"]["groups"][47]["slots"][7]["down"]["crc_orig"] += 1
    reject("altered group", {1: r})
    r = json.loads(original[1])
    cfg = r["pools"][0]["workloads"][2]["configs"][2]
    for sample in cfg["samples"]:
        sample["gpu_us"] = math.nextafter(114.0, math.inf)
    cfg["summary"]["gpu_us"] = {k: 114.0 for k in ("min", "mean", "p50", "p95")}
    reject("one ULP forged summary", {1: r}, "invalidated")
    r = json.loads(original[1])
    r.update(status="failed", passed=False, error={"stage": "report", "field": "json", "message": "failed"})
    r["report_write"]["json"] = False
    reject("failed copy", {1: r})
    r["error"]["stage"] = "exactness"
    r["pools"][0]["workloads"][2]["configs"][0]["exactness"]["f32_diffs"] = 1
    reject("BF16 on failed run", {1: r}, "invalidated", blocked=True)
    r["pools"][0]["workloads"][2]["configs"][2]["exactness"]["binding_errors"] = 1
    reject("multiple faults", {1: r}, "invalidated", blocked=True, quarantined=["G"])
    run_checked([str(binary), "--full-report", str(fixtures / "unavailable.json"),
                 "--run1", str(fixtures / "mutation-1.json"), "--run2", str(paths[2]),
                 "--json", str(latest), "--runs-dir", str(runs)], 1)
    doc = read_report(latest, runs)
    if (doc["error"]["stage"] != "read_input" or not doc["signoff_blocked"]
            or doc["outcome"] != "invalidated" or doc["quarantined_candidates"] != ["G"]):
        raise AssertionError("a missing input masked evidence of an invalid trial")
    count += 1
    r = json.loads(original[1])
    r["pools"][0]["workloads"][0]["configs"][0]["samples"].pop()
    r["pools"][0]["workloads"][2]["configs"][2]["exactness"]["path_mismatches"] = 1
    reject("missing sample before fault", {1: r}, "invalidated", quarantined=["G"])
    r = json.loads(original[1])
    r.update(status="failed", passed=False, error={"stage": "exactness", "field": "real_main", "message": "failed"})
    failure = {"operation": "projection", "config": "D"}
    r["pools"] = [{"name": "real_main", "workloads": None,
                   "preflight": {"qualified": False, "first_failure": failure}}]
    reject("failed projection before timing", {1: r}, "invalidated", quarantined=["D"])
    failure.update(operation="complete_sublayer", config="GD")
    reject("failed pair before timing", {1: r}, "invalidated", quarantined=["G", "D"])
    failure.update(config="bf16")
    reject("failed control before timing", {1: r}, "invalidated", blocked=True)
    failure.update(operation="memory", config=None)
    r["error"]["stage"] = "allocation"
    reject("insufficient working set", {1: r})
    return count


MISSING = object()


def load_checker(checker):
    spec = importlib.util.spec_from_file_location("selection_report_checker", checker)
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    return check


def reject_altered(run, reason, edits):
    """Require `run` to raise an error naming `reason` while the edits are in place.

    Each edit is (container, key, value), with MISSING for a key that is not there. Undo them
    all afterwards, so one parsed report serves every case.
    """
    saved = [(box, key, box[key] if not isinstance(box, dict) or key in box else MISSING) for box, key, _ in edits]

    def put(box, key, value):
        if value is MISSING:
            del box[key]
        else:
            box[key] = value

    for edit in edits:
        put(*edit)
    try:
        run()
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        if reason not in f"{type(exc).__name__}: {exc}":
            raise AssertionError(f"wanted {reason!r}, the checker said {exc!r}")
    else:
        raise AssertionError(f"the report checker accepted a report with {reason!r} altered")
    finally:
        for edit in reversed(saved):
            put(*edit)


def exercise_report_checker(schedule, checker, scratch):
    """Hand the report checker a timed run and reject every altered copy of it.

    test_selection_schedule writes the run through the runner's own report code with made-up
    durations. The runner and the checker otherwise meet only on a device.
    """
    check = load_checker(checker)
    count = 0
    paths = {run: scratch / f"timed-run{run}.json" for run in (1, 2)}
    for run, path in paths.items():
        run_checked([str(schedule), "--timed-report", str(path), "--run", str(run)], 0)
        check_report(checker, path, None, "f11_kernel_selection_run", expect_passed=True)
        count += 1
    # The cases below index into the forward order of run 1.
    doc = check.parse_report(paths[1].read_bytes())

    missing = MISSING

    def rejected(reason, *edits, timed=True):
        nonlocal count

        def run():
            check.check_preflight(doc, timed)
            check.check_timing(doc)

        reject_altered(run, reason, edits)
        count += 1

    real, phase0, high, forced = doc["pools"]
    pf = real["preflight"]
    rejected("timing data in a preflight", (doc, "mode", "preflight"), timed=False)
    rejected("distribution order", (doc, "run_order", "reverse"))
    rejected("distribution order", (doc, "pools", doc["pools"][:3]))
    for key, value in (("qualified", False), ("first_failure", {}), ("slots", 383), ("bindings", 767),
                       ("groups", 47), ("resident_layers", 39), ("resident_bytes", 7356416),
                       ("exception_slack_bytes", 0)):
        rejected("incomplete coverage", (pf, key, value))
    for key, value in (("pressure_level", 2), ("swapins", 1), ("swapouts", 1), ("samples", 1),
                       ("peak_device_bytes", pf["memory"]["recommended_bytes"] + 1), ("peak_device_bytes", 1)):
        rejected("memory pressure", (pf["memory"], key, value))
    rejected("missing composition checks", (pf["compositions"][3], "untraced", 47))
    rejected("missing composition checks", (pf["compositions"][3], "traced", 47))
    rejected("missing composition checks", (pf, "compositions", pf["compositions"] + pf["compositions"][:1]))
    rejected("missing composition checks", (pf, "compositions", pf["compositions"][1:]))
    rejected("missing composition checks", (pf["compositions"][0], "config", "SS"))
    gate, down = pf["projections"]
    rejected("missing projection", (pf, "projections", [gate]))
    rejected("invalid density or slot count", (gate, "verified_slots", 383))
    rejected("invalid density or slot count", (down, "exception_density", 0.5))
    scalar, candidate = gate["paths"]
    for box, key, value in ((scalar, "staged", scalar["staged"] - 1), (scalar, "direct_by_design", 1),
                            (scalar, "variant", "dec4w_s0"), (candidate, "variant", "dec4b_s0"),
                            (candidate, "staged", 1), (candidate, "overflow_fallback", 1),
                            (candidate, "direct_by_design", 0), (candidate, "mixed_threadgroups", 1),
                            (candidate, "max_words", 201), (scalar, "max_words", 257)):
        rejected("invalid path counts", (box, key, value))
    # Both kernels agree on a group longer than the stage, yet no group left it.
    rejected("invalid path counts", (scalar, "max_words", 257), (candidate, "max_words", 257))
    # A generated pool whose bytes agree with each other but not with its generator.
    for pool, share in ((phase0, 0.02), (high, 0.09), (high, 0.015)):
        shape = pool["preflight"]["projections"][1]
        n = int(share * 384 * 2048 * 512)
        rejected("exception density is not the generator's", (shape, "exception_bytes", n),
                 (shape, "exception_density", n / (384 * 2048 * 512)))
    shape = forced["preflight"]["projections"][0]
    scalar, candidate = shape["paths"]
    n = shape["exception_bytes"] - 2
    rejected("missing mixed fallback", (scalar, "mixed_threadgroups", 0))
    rejected("missing mixed fallback", (scalar, "staged", scalar["staged"] + 4),
             (scalar, "overflow_fallback", scalar["overflow_fallback"] - 4))
    rejected("missing mixed fallback", (scalar, "max_words", 258), (candidate, "max_words", 258))
    rejected("missing mixed fallback", (shape, "exception_bytes", n),
             (shape, "exception_density", n / (384 * 1024 * 2048)),
             (forced["preflight"], "exception_list_bytes", forced["preflight"]["exception_list_bytes"] - 2))
    rejected("unexpected global exception extent", (pf, "exception_list_bytes", 935252631))
    rejected("unexpected global exception extent",
             (high["preflight"], "exception_list_bytes", high["preflight"]["exception_list_bytes"] + 1))
    rejected("resident mismatch or reused down inputs", (pf, "resident_crc32c", 2))
    rejected("resident mismatch or reused down inputs",
             (pf, "down_inputs_sha256", high["preflight"]["down_inputs_sha256"]))
    rejected("resident mismatch or reused down inputs", (pf, "down_inputs_sha256", "ab"))

    work = real["workloads"][5]
    cell = work["configs"][4]
    sample = cell["samples"][0]
    first, last = sample["submissions"]
    summary = cell["summary"]
    rejected("invalid run order", (doc, "mode", "run3"))
    rejected("invalid run order", (doc, "run", 3))
    rejected("invalid run order", (doc, "run", 2), (doc, "mode", "run2"))
    rejected("misordered timed workload", (real, "timing_failure", {"warmup": False}))
    rejected("misordered timed workload", (real, "workloads", real["workloads"][::-1]))
    rejected("misordered timed workload", (real, "workloads", real["workloads"][:5]))
    rejected("configs, scratch or item count", (work, "scratch_high_water_bytes", 57344))
    rejected("configs, scratch or item count", (work, "unique_items", 384))
    rejected("configs, scratch or item count", (work, "configs", work["configs"][:4]))
    visits = work["warmup_events"]
    rejected("partial warmup cycle", (work, "warmup_events", visits[:-1]))
    rejected("partial warmup cycle", (work, "warmup_events", []))
    rejected("incorrect warmup rotation", (visits[1], 1, visits[1][1] ^ 1))
    rejected("incorrect warmup rotation", (visits[1], 0, 1))
    # One whole cycle after every budget was met.
    rejected("incorrect warmup rotation", (work, "warmup_events", visits + [[7, *v[1:]] for v in visits[:240]]))
    rejected("invalid timing interval", (visits[0], 3, 0.0))
    rejected("incomplete per-configuration warmup", (work, "warmup_events", visits[:240]))
    rejected("incomplete per-configuration warmup", (cell, "warmup_count", cell["warmup_count"] - 1))
    # Whole cycles that sum correctly and still end below 50 ms for every configuration.
    brief = [[*v[:3], v[3] / 10] for v in visits]
    budgets = [0.0] * len(work["configs"])
    for _, _, c, us in brief:
        budgets[c] += us
    rejected("incomplete per-configuration warmup", (work, "warmup_events", brief),
             *((c, "warmup_wall_us", us) for c, us in zip(work["configs"], budgets)))
    rejected("incomplete per-configuration warmup", (cell, "warmup_wall_us", cell["warmup_wall_us"] + 1))
    rejected("incomplete per-configuration warmup", (cell, "samples", cell["samples"][:-1]))
    for key in ("qualified", "f32_diffs", "bf16_diffs", "nonfinite", "route_mismatches", "binding_errors",
                "path_mismatches"):
        rejected("failed exactness", (cell["exactness"], key, key != "qualified"))
    rejected("wrong kernel", (cell, "down_variant", "scalar_s256"))
    rejected("wrong kernel", (work["configs"][0], "gate_up_variant", "scalar_s256"))
    rejected("wrong kernel", (real["workloads"][0]["configs"][1], "down_variant", "scalar_s256"))
    for key, value in (("preflight_paths", cell["preflight_paths"][::-1]), ("packed_bytes", 0),
                       ("routed_bf16_bytes", 0), ("resident_bf16_bytes", 0), ("gate_padding_bytes", 0)):
        rejected("unexpected payload or path reference", (cell, key, value))
    rejected("incorrect sample count", (summary, "sample_count", 95))
    rejected("TypeError", (cell, "summary", None))
    rejected("command split or unverified output", (sample, "output_verified", False))
    rejected("command split or unverified output", (last, "dispatches", 22))
    rejected("command split or unverified output", (sample, "dispatches", 23))
    rejected("command split or unverified output", (sample, "submissions", [last]))
    rejected("invalid timing interval", (first, "gpu_us", 0.0))
    rejected("invalid timing interval", (last, "commit_wall_us", -1.0))
    rejected("invalid timing interval", (last, "encode_us", math.inf))
    rejected("invalid timing interval", (sample, "prepare_us", -1.0))
    rejected("invalid timing interval", (sample, "wall_us", "60"))
    rejected("overlapping intervals", (sample, "gpu_us", sample["gpu_us"] + 1))
    rejected("overlapping intervals", (sample, "wall_us", 1.0))
    rejected("overlapping intervals", (sample, "bf16_equivalent_gbps", 1.0))
    single = real["workloads"][0]["configs"][1]["samples"][0]
    rejected("unexpected host routing", (single, "select_routes_us", 1.0))
    rejected("unexpected host routing", (single, "set_routes_us", 1.0))
    rejected("unexpected host routing", (real["workloads"][4]["configs"][1]["samples"][0], "select_routes_us", 1.0))
    for name in ("gpu_us", "wall_us", "bf16_equivalent_gbps", "prepare_us", "slot_lookup_us", "encode_us",
                 "commit_wall_us", "router_commit_wall_us", "select_routes_us", "set_routes_us"):
        for p in ("p50", "p95"):
            rejected(f"invalid {name} {p}", (summary[name], p, summary[name][p] * 1.001))
    rejected("KeyError", (summary, "router_commit_wall_us", missing))
    other = cell["samples"][1]
    rejected("duplicate event", (sample, "event_index", other["event_index"]))
    rejected("duplicate event", (sample, "event_index", 480))
    rejected("duplicate event", (sample, "exception_bytes", -1))
    rejected("exception length differs", (sample, "exception_bytes", sample["exception_bytes"] + 1),
             (other, "exception_bytes", other["exception_bytes"] - 1))
    rejected("exception totals differ", (work["configs"][0]["samples"][0], "exception_bytes", 1))
    rejected("incorrect measured rotation", (sample, "item", other["item"]), (other, "item", sample["item"]))
    again = next(s for s in cell["samples"] if s["item"] == sample["item"] and s["cycle"] != sample["cycle"])
    rejected("incorrect measured rotation", (sample, "cycle", again["cycle"]), (again, "cycle", sample["cycle"]))
    rejected("incorrect measured rotation", (sample, "event_index", other["event_index"]),
             (other, "event_index", sample["event_index"]))
    audit = doc["observations"][0]
    reuse = doc["workload_manifest"]["observed_min_reuse_distance_bytes"]
    for box, key, value in ((audit, "measured_events", 24575), (audit, "warmup_events", audit["warmup_events"] + 1),
                            (audit, "order_sha256", "0" * 64), (doc, "observations", []),
                            (doc, "observations", [audit, audit]), (reuse, "gate_up", reuse["gate_up"] - 1),
                            (reuse, "down", reuse["down"] + 1)):
        rejected("invalid completed event log", (box, key, value))
    # Nothing above may have left the report altered.
    check.check_preflight(doc, True)
    check.check_timing(doc)
    return count


def exercise_replay_checker(checker, scratch):
    """Hand the report checker the archived ready-slot replays and reject every altered copy.

    The replay needs a device and the checkpoint, so the two M5 Pro reports in docs/metal stand in
    for it: the selected pair and the scalar rollback. A replay of another pair differs from them
    only in the kernels it names, which gives a report of all four pairs as well.
    """
    check = load_checker(checker)
    docs = Path(__file__).resolve().parents[3] / "docs/metal"
    raw = {name: (docs / f"phase2.7-m5pro-{name}.json").read_bytes() for name in ("selected", "scalar")}
    selected, scalar = (check.parse_report(raw[name]) for name in ("selected", "scalar"))
    kernels = {"S": "scalar_s256", "G": "dec4w_s0", "D": "dec4b_s0"}
    pairs = ("SS", "GS", "SD", "GD")

    def as_pair(replay, code):
        return dict(copy.deepcopy(replay), pair=code, gate_up_variant=kernels[code[0]], down_variant=kernels[code[1]])

    if [as_pair(r, "SS") for r in selected["replays"]] != scalar["replays"]:
        raise AssertionError("the archived replays differ in more than their kernels")
    every = dict(copy.deepcopy(selected), requested_pair="all",
                 replays=[as_pair(r, code) for r in selected["replays"] for code in pairs])
    four = every["replays"]

    count = 0
    accepted = [(selected, "selected"), (selected, None), (scalar, "scalar"), (every, "all")]
    accepted += [(dict(every, requested_pair=code, replays=[r for r in four if r["pair"] == code]), code)
                 for code in pairs]
    zero = "0" * 64
    for key, value in (("device", "Apple M4 Pro"), ("kernel_sha256", zero)):
        # Only the selected pair is tied to the qualified device and shader.
        accepted += [(dict(scalar, **{key: value}), "scalar"), (dict(every, **{key: value}), "all")]
    for doc, request in accepted:
        check.check_replay(doc, request)
        count += 1

    def rejected(reason, *edits, doc=selected, request=None):
        nonlocal count
        reject_altered(lambda: check.check_replay(doc, request), reason, edits)
        count += 1

    identity = selected["qualification_identity"]
    for edit in ((selected, "mode", "preflight"), (selected, "seed", 2), (selected, "expected_revision", "0" * 40),
                 (selected, "source_revision", "0" * 40), (selected, "source_revision_evidence", "config"),
                 (selected, "device", ""), (selected, "repo_revision", ""),
                 (selected, "kernel_sha256", "F" * 64), (selected, "kernel_sha256", zero[1:]),
                 (selected, "kernel_sha256", zero + "0"),
                 *((identity, name + "_sha256", zero[1:])
                   for name in ("build", "expert_manifest", "expert_index", "resident_manifest"))):
        rejected("wrong replay provenance", edit)
    rejected("unexpected pair request", (selected, "requested_pair", "SG"))
    rejected("unexpected pair request", request="scalar")
    rejected("unexpected pair request", doc=scalar, request="selected")
    for key, value in (("device", "Apple M4 Pro"), ("kernel_sha256", zero)):
        rejected("unqualified selected replay", (selected, key, value))

    replays = selected["replays"]
    for value in (replays[:2], replays[::-1], replays + replays[:1], []):
        rejected("incomplete or repeated replay", (selected, "replays", value))
    rejected("incomplete or repeated replay", (replays[0], "pair", "SS"))
    rejected("incomplete or repeated replay", (replays[0], "placement", "split_buffers"))
    for request in ("all", "GS"):
        rejected("incomplete or repeated replay", (selected, "requested_pair", request))
    rejected("incomplete or repeated replay", (every, "replays", four[:1] + four[2:]), doc=every)
    rejected("incomplete or repeated replay", (every, "replays", [four[1], four[0], *four[2:]]), doc=every)

    c = selected["controls"]
    for key, value in (("group", "mtp"), ("layer", 1), ("input", 1), ("input_seed", "0x0000000000000001"),
                       ("routed_scratch_bytes", 57343), ("sublayer_scratch_bytes", 69137), ("output_bytes", 4095),
                       ("guard_bytes", 0), ("exception_buffer_bytes", 935252630),
                       ("exception_crc32c", str(c["exception_crc32c"])), ("exception_crc32c", True),
                       ("exception_crc32c", -1), ("exception_crc32c", 2**32),
                       ("resident_crc32c", 0.5), ("resident_crc32c", 2**32)):
        rejected("unexpected replay input or layout", (c, key, value))
    primary, peer = c["inputs"]
    for lane, other in ((primary, peer), (peer, primary)):
        ids, bits = lane["expert_ids"], lane["weight_f32_bits"]
        for key, value in (("scale", other["scale"]), ("input_crc32c", other["input_crc32c"]),
                           ("expert_ids", [ids[1], ids[0], *ids[2:]]), ("expert_ids", ids[:7]),
                           ("weight_f32_bits", other["weight_f32_bits"]), ("weight_f32_bits", [b[2:] for b in bits]),
                           ("bf16_output_sha256", zero[1:]), ("bf16_routed_sha256", "F" * 64)):
            rejected("wrong BF16 reference or route bits", (lane, key, value))
    rejected("too many values", (c, "inputs", [primary, peer, peer]))
    rejected("not enough values", (c, "inputs", [primary]))
    rejected("concurrent outputs are indistinguishable", (peer, "bf16_output_sha256", primary["bf16_output_sha256"]))

    evidence = "missing lifetime evidence or incorrect variant"
    rejected(evidence, (scalar["replays"][0], "gate_up_variant", "dec4w_s0"), doc=scalar)
    rejected(evidence, (scalar["replays"][0], "down_variant", "dec4b_s0"), doc=scalar)
    rejected(evidence, (four[1], "down_variant", "dec4b_s0"), doc=every)
    rejected(evidence, (four[2], "gate_up_variant", "dec4w_s0"), doc=every)
    for r in replays:
        rejected(evidence, (r, "gate_up_variant", "scalar_s256"))
        rejected(evidence, (r, "down_variant", "scalar_s256"))
        names = r["checks"]
        for i in range(len(names)):
            rejected(evidence, (r, "checks", names[:i] + names[i + 1:]))
        rejected(evidence, (r, "checks", names + names[:1]))
        rejected(evidence, (r, "checks", names[:-1] + names[:1]))
        rejected(evidence, (r, "checks", names[:-1] + ["unknown"]))

        out = r["output_sha256"]
        for key in list(out):
            rejected("replay output differs from BF16", (out, key, zero))
            rejected("replay output differs from BF16", (out, key, MISSING))
        for key in ("routed", "peer_serial", "extra"):
            rejected("replay output differs from BF16", (out, key, out["serial"]))

        slots = r["slots"]
        rejected("wrong slot permutation", (slots[0], "rank", slots[1]["rank"]), (slots[1], "rank", slots[0]["rank"]))
        rejected("wrong slot permutation", (r, "slots", slots[:7]))
        for i, slot in enumerate(slots):
            for key, value in (("slot_index", (i + 1) % 8), ("expert_id", slot["expert_id"] + 1),
                               ("physical_slot", i), ("generation", 2), ("buffer", 1 - slot["buffer"])):
                rejected("incorrect slot key or backing buffer", (slot, key, value))
            for name in ("gate_up", "down"):
                block = slot[name]
                for key in list(block):
                    rejected(f"incorrect {name} binding", (block, key, block[key] + 1))
                rejected(f"incorrect {name} binding", (block, "extra", 0))
            rejected("wrong packed allocation size", (slot, "buffer_bytes", slot["buffer_bytes"] + 64))
    for key in ("controls", "replays", "requested_pair", "qualification_identity", "kernel_sha256"):
        rejected("KeyError", (selected, key, MISSING))
    # Nothing above may have left a report altered.
    if selected != check.parse_report(raw["selected"]) or scalar != check.parse_report(raw["scalar"]):
        raise AssertionError("a replay case did not undo its edits")

    # The command line must hand the report and the requested pair to the same check.
    def cli(data, pair, complaint):
        nonlocal count
        latest, runs = scratch / "replay-checker.json", scratch / "replay-checker-runs"
        if runs.exists():
            shutil.rmtree(runs)
        copy_dir = runs / check.check_run_id(selected)
        copy_dir.mkdir(parents=True)
        for path in (latest, copy_dir / "phase2-ready-slots.json"):
            path.write_bytes(data)
        res = run_checked([sys.executable, str(checker), "--kind", "ready_slot_replay", "--expect-passed",
                           "--json", str(latest), "--runs-dir", str(runs), "--pair", pair], 1 if complaint else 0)
        if complaint and complaint.encode() not in res.stderr:
            raise AssertionError(f"wanted {complaint!r}, the checker said {res.stderr!r}")
        count += 1

    cli(raw["selected"], "selected", None)
    cli(raw["selected"], "scalar", "invalid replay evidence: unexpected pair request")
    short = copy.deepcopy(selected)
    short["replays"][0]["checks"].pop()
    cli(json.dumps(short).encode(), "selected", "invalid replay evidence: missing lifetime evidence")
    return count


def exercise_replay_paths(replay, checker, scratch, runs):
    """The replay's report may replace none of its inputs, nor a path it cannot claim."""
    protected = scratch / "replay-protected"
    protected.mkdir()
    source = protected / "input.json"
    data = b'{"original":true}'
    source.write_bytes(data)
    (protected / "symlink").symlink_to(source)
    os.link(source, protected / "hardlink")
    count = 0

    def refused(*args):
        nonlocal count
        res = run_checked([str(replay), *args], 2)
        if b"FAIL [usage]" not in res.stderr or source.read_bytes() != data:
            raise AssertionError(f"the replay did not protect its input from {args}: {res.stderr!r}")
        count += 1

    for option in ("--kernels", "--route-archive"):
        for name in ("input.json", "symlink", "hardlink", "../replay-protected/input.json"):
            refused(option, str(source), "--json", str(protected / name), "--runs-dir", str(runs))
        # A repeated option is refused, and both of its values stay protected.
        refused(option, str(scratch / "other"), option, str(source), "--json", str(source), "--runs-dir", str(runs))
    for option in ("--ckpt", "--f11", "--f11res"):
        refused(option, str(protected), "--json", str(source), "--runs-dir", str(runs))
    refused("--route-archive", str(source), "--json", str(scratch / "replay-alias.json"), "--runs-dir", str(source))

    # A directory where the latest report belongs: stop before opening anything, and say so in the archive.
    taken, archive = scratch / "replay-taken.json", scratch / "replay-unclaimed"
    taken.mkdir()
    (taken / "keep").write_text("kept")
    run_checked([str(replay), "--ckpt", str(scratch / "absent"), "--f11", str(scratch / "absent.f11"),
                 "--f11res", str(scratch / "absent.f11res"), "--json", str(taken), "--runs-dir", str(archive)], 1)
    if (taken / "keep").read_text() != "kept":
        raise AssertionError("the replay replaced a directory it could not claim")
    check_report(checker, None, archive, "ready_slot_replay", stage="report", field="json", write_failed="json")
    return count + 1


def exercise_paths(binary, bench, scratch, runs):
    protected = scratch / "protected"
    protected.mkdir()
    source = protected / "input.json"
    data = b'{"original":true}'
    source.write_bytes(data)
    (protected / "symlink").symlink_to(source)
    os.link(source, protected / "hardlink")
    count = 0
    for option in ("--full-report", "--run1", "--run2", "--session-manifest", "--kernels", "--route-archive"):
        for name in ("input.json", "symlink", "hardlink", "../protected/input.json"):
            tool = bench if option in ("--kernels", "--route-archive") else binary
            target = protected / name
            run_checked([str(tool), option, str(source), "--json", str(target), "--runs-dir", str(runs)], 2)
            if target.read_bytes() != data or source.read_bytes() != data:
                raise AssertionError(f"{option} replaced input via {name}")
            count += 1
        run_checked([str(tool), option, str(scratch / "other"), option, str(source),
                     "--json", str(source), "--runs-dir", str(runs)], 2)
        if source.read_bytes() != data:
            raise AssertionError(f"duplicate {option} destroyed its second input")
        count += 1
    for option in ("--ckpt", "--f11", "--f11res"):
        run_checked([str(bench), option, str(protected), "--json", str(source), "--runs-dir", str(runs)], 2)
        if source.read_bytes() != data:
            raise AssertionError(f"{option} allowed output inside a protected store")
        count += 1
    for tool in (binary, bench):
        dest = scratch / "redaction.json"
        run_checked([str(tool), "--ckpt=/Volumes/PRIVATE/data", "--json", str(dest)], 2)
        if "/Volumes/PRIVATE" in dest.read_text():
            raise AssertionError("option value leaked")
        count += 1
    # Make splits target names on whitespace. Keep BUILD_DIR relative just as
    # in the outer build, even when a parent of the checkout contains spaces.
    build_arg = f"BUILD_DIR={os.path.relpath(binary.parent)}"
    for target, key in (("select-kernels", "FULL_REPORT"), ("bench-select", "COMPUTE_KERNELS"),
                        ("test-selection-pools", "ROUTE_ARCHIVE"), ("test-ready-slots", "ROUTE_ARCHIVE")):
        res = subprocess.run(["make", target, build_arg, f"JSON={source}", f"{key}={source}"],
                             check=False, capture_output=True, timeout=60)
        if not res.returncode or b"FAIL [usage]" not in res.stderr or source.read_bytes() != data:
            raise AssertionError(f"{target} did not safely reject the aliased output: {res.stderr!r}")
        count += 1
    manifest = binary.parent / "test_selection_schedule"
    for name in ("input.json", "symlink", "hardlink", "../protected/input.json"):
        dest = protected / name
        result = run_checked([str(manifest), "--route-archive", str(source), "--json", str(dest)], 1)
        if b"conflicts with an input" not in result.stderr or dest.read_bytes() != data or source.read_bytes() != data:
            raise AssertionError(f"host manifest did not protect its route archive via {name}")
        count += 1
    stale = scratch / "stale-manifest.json"
    plant(stale)
    run_checked([str(manifest), "--route-archive", str(source), "--json", str(stale), "--seed", "2"], 1)
    if stale.exists():
        raise AssertionError("host manifest failure left stale output")
    count += 1
    for arity in ("", "1", "1 2 3"):
        latest = scratch / "arity.json"
        plant(latest)
        res = subprocess.run(["make", "select-kernels", build_arg,
                              f"JSON={latest}", f"RUNS={arity}"], check=False, capture_output=True, timeout=60)
        if not res.returncode or b"FAIL [usage]" not in res.stderr or parse_report(latest.read_bytes()).get("passed") is not False:
            raise AssertionError("bad RUNS count left a stale decision")
        count += 1
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--kernels", type=Path, required=True)
    ap.add_argument("--full-archive", type=Path, required=True)
    args = ap.parse_args()

    build = args.build.absolute()
    kernels = args.kernels.resolve()
    full_archive = args.full_archive.resolve()
    bench_bin = build / "phase2_bench_select"
    select_bin = build / "select_kernels"
    checker = Path(__file__).resolve().parent / "check_selection_report.py"

    neg_dir = build / "selection-negative"
    if neg_dir.exists():
        shutil.rmtree(neg_dir)
    neg_dir.mkdir(parents=True)

    forbid = [str(neg_dir), str(build), str(build.resolve()), str(Path.home())]
    runs_dir = neg_dir / "runs"
    empty_metal = neg_dir / "empty.metal"
    empty_metal.write_bytes(b"")

    bench_base = [
        str(bench_bin),
        "--ckpt", str(neg_dir / "no-ckpt"),
        "--f11", str(neg_dir / "no-ckpt.f11"),
        "--f11res", str(neg_dir / "no-ckpt.f11res"),
        "--runs-dir", str(runs_dir),
    ]

    cases = 0

    # ---- phase2_bench_select negative tests (no Metal GPU or checkpoint used) ----
    bench_usage = [
        ("bench-bad-opt", ["--bogus", "x"], "usage", "arguments"),
        ("bench-missing-ckpt", [str(bench_bin), "--f11", "a", "--f11res", "b", "--runs-dir", str(runs_dir)], "usage", ""),
        ("bench-no-val", ["--order"], "usage", "order"),
        ("bench-val-is-opt", ["--seed", "--json"], None, "seed"),
        ("bench-bad-run", ["--run", "0"], "usage", "run"),
        ("bench-bad-mode", ["--mode", "partial"], "usage", "mode"),
        ("bench-bad-order", ["--order", "sideways"], "usage", "order"),
        ("bench-forward-run2", ["--run", "2", "--order", "forward"], "usage", "order"),
        ("bench-reverse-run1", ["--run", "1", "--order", "reverse"], "usage", "order"),
        ("bench-bad-seed", ["--seed", "abc"], "usage", "seed"),
        ("bench-other-seed", ["--seed", "2"], "usage", "seed"),
        ("bench-empty-archive", ["--route-archive", ""], "usage", "route-archive"),
        ("bench-rep-seed", ["--seed", "-1", "--seed", "1"], "usage", "seed"),
        ("bench-empty-kernels", ["--kernels", ""], "usage", "kernels"),
    ]
    for name, extra, stage, field in bench_usage:
        jpath = neg_dir / f"{name}.json"
        plant(jpath)
        if name == "bench-missing-ckpt":
            cmd = extra + ["--json", str(jpath)]
        elif name == "bench-val-is-opt":
            cmd = bench_base + ["--seed", "--json", str(jpath)]
        else:
            cmd = bench_base + extra + ["--json", str(jpath)]
        try:
            run_checked(cmd, 2)
            check_report(checker, jpath, runs_dir, "f11_kernel_selection_run",
                         stage=stage or "usage", field=field, forbid=forbid)
        finally:
            cleanup_planted_if_untouched(jpath)
        cases += 1

    # A failed preflight must retire the previous success and stay separate from timing evidence.
    preflight = neg_dir / "preflight.json"
    plant(preflight)
    try:
        run_checked(bench_base + ["--kernels", str(kernels), "--mode", "preflight", "--json", str(preflight)], 1)
        check_report(checker, preflight, runs_dir, "f11_kernel_selection_preflight",
                     stage="weight_store_open", forbid=forbid)
    finally:
        cleanup_planted_if_untouched(preflight)
    cases += 1

    # --json "" and --runs-dir "" empty values on phase2_bench_select
    ej_runs = neg_dir / "bench-empty-json-runs"
    run_checked(bench_base[:-2] + ["--runs-dir", str(ej_runs), "--json", ""], 2)
    check_report(checker, None, ej_runs, "f11_kernel_selection_run", stage="usage", field="json", forbid=forbid)
    cases += 1

    er_json = neg_dir / "bench-empty-runs-dir.json"
    plant(er_json)
    run_checked([str(bench_bin), "--ckpt", str(neg_dir / "no-ckpt"), "--f11", str(neg_dir / "no.f11"),
                 "--f11res", str(neg_dir / "no.f11res"), "--runs-dir", "", "--json", str(er_json)], 2)
    check_report(checker, er_json, None, "f11_kernel_selection_run", stage="usage", field="runs-dir", forbid=forbid)
    cases += 1

    # --json taking next option as value in isolated cwd
    jopt_dir = neg_dir / "bench-json-takes-opt"
    jopt_dir.mkdir()
    run_checked([str(bench_bin), "--ckpt", "no-ckpt", "--f11", "no.f11", "--f11res", "no.f11res",
                 "--json", "--runs-dir", "runs"], 2, cwd=jopt_dir)
    if (jopt_dir / "--runs-dir").exists():
        raise AssertionError("--json consumed --runs-dir as filename")
    check_report(checker, None, jopt_dir / "runs", "f11_kernel_selection_run",
                 stage="usage", field="json", forbid=forbid)
    cases += 1

    # Missing/empty kernels & missing checkpoint (stops before Dispatcher::create)
    for name, kfile, stage, field in [
        ("bench-missing-kernels", neg_dir / "missing.metal", "dispatcher_create", "kernels_path"),
        ("bench-empty-kernels-file", empty_metal, "dispatcher_create", "kernels_path"),
        ("bench-no-checkpoint", kernels, "weight_store_open", None),
    ]:
        jpath = neg_dir / f"{name}.json"
        plant(jpath)
        try:
            run_checked(bench_base + ["--kernels", str(kfile), "--json", str(jpath)], 1)
            check_report(checker, jpath, runs_dir, "f11_kernel_selection_run",
                         stage=stage, field=field, forbid=forbid)
            if name == "bench-no-checkpoint":
                rep = parse_report(jpath.read_bytes())
                if rep.get("expected_revision") != PINNED_REV or rep.get("source_revision") != "unknown":
                    raise AssertionError(f"unexpected checkpoint provenance in {rep}")
                if not rep.get("kernel_sha256") or not rep.get("host", {}).get("os_name"):
                    raise AssertionError("missing kernel_sha256 or host env in weight_store_open failure")
        finally:
            cleanup_planted_if_untouched(jpath)
        cases += 1

    # Write failure tests on phase2_bench_select (both destinations)
    runs_blocker = neg_dir / "runs-blocker"
    runs_blocker.write_bytes(b"")
    j_runs_fail = neg_dir / "bench-runs-fail.json"
    plant(j_runs_fail)
    run_checked([str(bench_bin), "--ckpt", str(neg_dir / "no-ckpt"), "--f11", str(neg_dir / "no.f11"),
                 "--f11res", str(neg_dir / "no.f11res"), "--kernels", str(kernels),
                 "--runs-dir", str(runs_blocker), "--json", str(j_runs_fail)], 1)
    check_report(checker, j_runs_fail, None, "f11_kernel_selection_run",
                 stage="weight_store_open", write_failed="runs_copy", forbid=forbid)
    cases += 1

    j_unwritable = neg_dir / "bench-json-unwritable.json"
    j_unwritable_runs = neg_dir / "bench-json-unwritable-runs"
    plant(j_unwritable)
    sh_cmd = [
        "sh", "-c", 'mkdir "$0.tmp.$$" && exec "$@"',
        str(j_unwritable),
        str(bench_bin), "--ckpt", str(neg_dir / "no-ckpt"), "--f11", str(neg_dir / "no.f11"),
        "--f11res", str(neg_dir / "no.f11res"), "--kernels", str(kernels),
        "--runs-dir", str(j_unwritable_runs), "--json", str(j_unwritable),
    ]
    run_checked(sh_cmd, 1)
    if j_unwritable.exists():
        raise AssertionError("stale --json survived unwritable --json failure")
    check_report(checker, None, j_unwritable_runs, "f11_kernel_selection_run",
                 stage="weight_store_open", write_failed="json", forbid=forbid)
    cases += 1

    # Replay rejects malformed requests before opening Metal. Either surviving copy
    # must describe this failure, even if the latest report previously passed.
    replay = [str(build / "test_ready_slots"), "--ckpt", str(neg_dir / "absent"),
              "--f11", str(neg_dir / "absent.f11"), "--f11res", str(neg_dir / "absent.f11res")]
    for name, extra, field in [
        ("bad-pair", ["--pair", "SG"], "pair"),
        ("duplicate-pair", ["--pair", "SS", "--pair", "GD"], "pair"),
        ("bad-seed", ["--seed", "2"], "seed"),
        ("unknown", ["--bogus"], "arguments"),
        ("no-checkpoint", [], None),
    ]:
        latest = neg_dir / f"replay-{name}.json"
        plant(latest)
        run_checked([*replay, *extra, "--json", str(latest), "--runs-dir", str(runs_dir)], 2 if field else 1)
        check_report(checker, latest, runs_dir, "ready_slot_replay",
                     stage="usage" if field else "weight_store_open", field=field, forbid=forbid)
        cases += 1
    latest = neg_dir / "replay-write.json"
    plant(latest)
    run_checked([*replay, "--json", str(latest), "--runs-dir", str(runs_blocker)], 1)
    check_report(checker, latest, None, "ready_slot_replay", stage="weight_store_open",
                 write_failed="runs_copy", forbid=forbid)
    archive = neg_dir / "replay-only"
    plant(latest)
    run_checked(["sh", "-c", 'mkdir "$0.tmp.$$" && exec "$@"', str(latest), *replay,
                 "--json", str(latest), "--runs-dir", str(archive)], 1)
    if latest.exists():
        raise AssertionError("unwritable replay retained its stale latest report")
    check_report(checker, None, archive, "ready_slot_replay", stage="weight_store_open",
                 write_failed="json", forbid=forbid)
    cases += 2
    cases += exercise_replay_paths(build / "test_ready_slots", checker, neg_dir, runs_dir)

    # ---- select_kernels tests (100% pure host) ----
    fx_dir = neg_dir / "fixtures"
    fx_dir.mkdir()
    fg_path = fx_dir / "full.json"
    r1_path = fx_dir / "run1.json"
    r2_path = fx_dir / "run2.json"
    fg_path.write_text(json.dumps(make_full_gate(full_archive)), encoding="utf-8")
    r1_doc = make_prod_run(1, "20261217T061000Z-2001-1-000001", "forward")
    r2_doc = make_prod_run(2, "20261217T062000Z-2002-1-000002", "reverse")
    r1_path.write_text(json.dumps(r1_doc), encoding="utf-8")
    r2_path.write_text(json.dumps(r2_doc), encoding="utf-8")

    # Select usage errors
    for name, cmd_args, field in [
        ("sel-bad-opt", ["--full-report", str(fg_path), "--run1", str(r1_path), "--run2", str(r2_path), "--bogus", "x"], "arguments"),
        ("sel-missing-args", ["--full-report", str(fg_path)], ""),
        ("sel-dup-run1", ["--full-report", str(fg_path), "--run1", str(r1_path), "--run1", str(r1_path), "--run2", str(r2_path)], "run1"),
        ("sel-empty-run2", ["--full-report", str(fg_path), "--run1", str(r1_path), "--run2", ""], "run2"),
    ]:
        jpath = neg_dir / f"{name}.json"
        plant(jpath)
        run_checked([str(select_bin)] + cmd_args + ["--runs-dir", str(runs_dir), "--json", str(jpath)], 2)
        check_report(checker, jpath, runs_dir, "f11_kernel_selection_decision",
                     stage="usage", field=field, outcome="open", forbid=forbid)
        cases += 1

    # Missing/corrupt input files + historical pre-1eb645b archive rejection
    nan_json = fx_dir / "nan.json"
    nan_json.write_text('{"schema_version": 4, "x": NaN}', encoding="utf-8")
    dup_json = fx_dir / "dup.json"
    dup_json.write_text('{"a": 1, "a": 2}', encoding="utf-8")

    for name, fg_f, r1_f, r2_f, exp_stage, exp_outcome in [
        ("sel-missing-input", fx_dir / "no-full.json", r1_path, r2_path, "read_input", "open"),
        ("sel-nan-json", fg_path, nan_json, r2_path, "selection_run", "open"),
        ("sel-dup-key-json", fg_path, dup_json, r2_path, "selection_run", "open"),
        ("sel-pre-1eb645b-archive", full_archive, r1_path, r2_path, "full_gate", "open"),
    ]:
        jpath = neg_dir / f"{name}.json"
        plant(jpath)
        run_checked([str(select_bin), "--full-report", str(fg_f), "--run1", str(r1_f), "--run2", str(r2_f),
                     "--runs-dir", str(runs_dir), "--json", str(jpath)], 1)
        check_report(checker, jpath, runs_dir, "f11_kernel_selection_decision",
                     stage=exp_stage, outcome=exp_outcome, forbid=forbid)
        cases += 1

    # Write failure of either destination on an otherwise-passing select_kernels run
    sel_runs_fail_json = neg_dir / "sel-runs-fail.json"
    plant(sel_runs_fail_json)
    run_checked([str(select_bin), "--full-report", str(fg_path), "--run1", str(r1_path), "--run2", str(r2_path),
                 "--runs-dir", str(runs_blocker), "--json", str(sel_runs_fail_json)], 1)
    check_report(checker, sel_runs_fail_json, None, "f11_kernel_selection_decision",
                 stage="report", field="runs_dir", write_failed="runs_copy", forbid=forbid)
    cases += 1

    sel_json_unwritable = neg_dir / "sel-json-unwritable.json"
    sel_json_unwritable_runs = neg_dir / "sel-json-unwritable-runs"
    plant(sel_json_unwritable)
    run_checked([
        "sh", "-c", 'mkdir "$0.tmp.$$" && exec "$@"',
        str(sel_json_unwritable),
        str(select_bin), "--full-report", str(fg_path), "--run1", str(r1_path), "--run2", str(r2_path),
        "--runs-dir", str(sel_json_unwritable_runs), "--json", str(sel_json_unwritable),
    ], 1)
    if sel_json_unwritable.exists():
        raise AssertionError("stale --json survived unwritable select_kernels write")
    check_report(checker, None, sel_json_unwritable_runs, "f11_kernel_selection_decision",
                 stage="report", field="json", write_failed="json", forbid=forbid)
    cases += 1

    # Claiming a directory as latest must fail before deleting or publishing anything there.
    bad_latest = neg_dir / "not-a-report"
    bad_latest.mkdir()
    archive = neg_dir / "claim-failure"
    run_checked([str(select_bin), "--full-report", str(fg_path), "--run1", str(r1_path),
                 "--run2", str(r2_path), "--json", str(bad_latest), "--runs-dir", str(archive)], 1)
    check_report(checker, None, archive, "f11_kernel_selection_decision",
                 stage="report", field="json", outcome="open", write_failed="json", forbid=forbid)
    if not bad_latest.is_dir() or any(bad_latest.iterdir()):
        raise AssertionError("latest report damaged a directory")
    cases += 1

    # A waits on input, B publishes, then A must lose both normal and fallback publication.
    for bad_archive in (False, True):
        race_dir = neg_dir / ("race-archive" if bad_archive else "race")
        race_dir.mkdir()
        with tempfile.TemporaryDirectory() as fifo_dir:
            fifo_path = Path(fifo_dir) / "run2.fifo"
            os.mkfifo(fifo_path)
            race_json = race_dir / "report.json"
            plant(race_json)
            proc_a = subprocess.Popen([
                str(select_bin), "--full-report", str(fg_path), "--run1", str(r1_path),
                "--run2", str(fifo_path), "--runs-dir", str(runs_blocker if bad_archive else race_dir / "runs-a"), "--json", str(race_json),
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            deadline = time.monotonic() + 10.0
            while race_json.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            if race_json.exists():
                proc_a.kill()
                raise AssertionError("Run A did not remove stale --json before blocking on input")
            run_checked([str(select_bin), "--full-report", str(fg_path), "--run1", str(r1_path),
                         "--run2", str(r2_path), "--runs-dir", str(race_dir / "runs-b"), "--json", str(race_json)], 0)
            b_bytes = race_json.read_bytes()
            with open(fifo_path, "wb") as wf:
                wf.write(r2_path.read_bytes())
            rc_a = proc_a.wait(timeout=15)
            if rc_a != 1:
                raise AssertionError(f"Run A exited {rc_a}, expected 1")
            if not race_json.exists() or race_json.read_bytes() != b_bytes:
                raise AssertionError("Run A altered or removed Run B's --json report")
        check_report(checker, race_json, race_dir / "runs-b", "f11_kernel_selection_decision",
                     expect_passed=True, forbid=forbid)
        if not bad_archive:
            check_report(checker, None, race_dir / "runs-a", "f11_kernel_selection_decision",
                         stage="report", field="json", write_failed="json", forbid=forbid)
        cases += 1

    # End-to-end CLI negative checks on production-scale malformed runs + session manifest mismatch
    bad_sess = fx_dir / "bad_session_manifest.json"
    bad_sess.write_text(json.dumps({
        "manifest_version": 1,
        "full_report": {"run_id": "20261217T060000Z-1001", "sha256": "0" * 64},
        "runs": [],
    }), encoding="utf-8")
    j_sess = neg_dir / "sel-cli-bad-session.json"
    plant(j_sess)
    run_checked([str(select_bin), "--full-report", str(fg_path), "--run1", str(r1_path), "--run2", str(r2_path),
                 "--session-manifest", str(bad_sess), "--runs-dir", str(runs_dir), "--json", str(j_sess)], 1)
    check_report(checker, j_sess, runs_dir, "f11_kernel_selection_decision",
                 stage="session_manifest", outcome="open", forbid=forbid)
    cases += 1

    # 1. Duplicate run
    dup_r2 = fx_dir / "dup_run2.json"
    dup_r2_doc = json.loads(json.dumps(r2_doc))
    dup_r2_doc["run_id"] = r1_doc["run_id"]
    dup_r2.write_text(json.dumps(dup_r2_doc), encoding="utf-8")
    # 2. Forged summary
    forged_r1 = fx_dir / "forged_run1.json"
    forged_r1_doc = json.loads(json.dumps(r1_doc))
    forged_r1_doc["pools"][0]["workloads"][4]["configs"][4]["summary"]["gpu_us"]["p50"] = 10.0
    forged_r1.write_text(json.dumps(forged_r1_doc), encoding="utf-8")
    # 3. Zero timing
    zero_r1 = fx_dir / "zero_run1.json"
    zero_r1_doc = json.loads(json.dumps(r1_doc))
    zero_r1_doc["pools"][0]["workloads"][0]["configs"][2]["samples"][0]["gpu_us"] = 0.0
    zero_r1.write_text(json.dumps(zero_r1_doc), encoding="utf-8")
    # 4. Quarantined candidate
    quar_r1 = fx_dir / "quar_run1.json"
    quar_r1_doc = json.loads(json.dumps(r1_doc))
    quar_r1_doc["pools"][0]["workloads"][2]["configs"][2]["exactness"]["f32_diffs"] = 1
    quar_r1.write_text(json.dumps(quar_r1_doc), encoding="utf-8")

    for name, r1f, r2f, exp_outcome, exp_stage in [
        ("sel-cli-dup-run", r1_path, dup_r2, "open", "comparability"),
        ("sel-cli-forged-summary", forged_r1, r2_path, "invalidated", "selection_run"),
        ("sel-cli-zero-timing", zero_r1, r2_path, "invalidated", "selection_run"),
        ("sel-cli-quarantine", quar_r1, r2_path, "invalidated", "selection_run"),
    ]:
        jpath = neg_dir / f"{name}.json"
        plant(jpath)
        run_checked([str(select_bin), "--full-report", str(fg_path), "--run1", str(r1f), "--run2", str(r2f),
                     "--runs-dir", str(runs_dir), "--json", str(jpath)], 1)
        check_report(checker, jpath, runs_dir, "f11_kernel_selection_decision",
                     stage=exp_stage, outcome=exp_outcome, forbid=forbid)
        cases += 1

    cases += exercise_evidence(select_bin, fx_dir, neg_dir, runs_dir)
    cases += exercise_paths(select_bin, bench_bin, neg_dir, runs_dir)

    # Fresh unique run_ids across invocations & passing production CLI run
    pass_json = neg_dir / "sel-prod-pass.json"
    run_checked([str(select_bin), "--full-report", str(fg_path), "--run1", str(r1_path), "--run2", str(r2_path),
                 "--runs-dir", str(runs_dir), "--json", str(pass_json)], 0)
    rep_pass = read_report(pass_json, runs_dir)
    if rep_pass.get("selected_pair") != "GD" or rep_pass.get("outcome") != "decided":
        raise AssertionError(f"unexpected passing CLI decision: {rep_pass}")
    check_report(checker, pass_json, runs_dir, "f11_kernel_selection_decision",
                 expect_passed=True, outcome="decided", forbid=forbid)
    cases += 1

    # The paired residuals are -10, 10, 100. Subtracting marginal quantiles would
    # incorrectly give 100 at p50 and 10 at p95. Only run 1's real GD samples change.
    sublayer = next(w for w in r1_doc["pools"][0]["workloads"] if w["name"] == "complete_sublayer")
    gd = next(c for c in sublayer["configs"] if c["name"] == "GD")
    gd.pop("summary")
    for i, sample in enumerate(gd["samples"]):
        sample["gpu_us"], sample["wall_us"] = ((100, 90), (200, 210), (110, 210))[i % 3]
    paired = fx_dir / "paired.json"
    paired.write_text(json.dumps(r1_doc), encoding="utf-8")
    paired_json = neg_dir / "sel-paired.json"
    run_checked([str(select_bin), "--full-report", str(fg_path), "--run1", str(paired), "--run2", str(r2_path),
                 "--runs-dir", str(runs_dir), "--json", str(paired_json)], 0)
    decision = read_report(paired_json, runs_dir)
    check_host_costs(decision)
    observed = {(r["run"], r["config"]): (r["sample_count"], r["negative_count"],
                                         r["p50_wall_minus_gpu_us"], r["p95_wall_minus_gpu_us"])
                for r in decision["host_costs"]}
    if observed != {(1, "SS"): (96, 0, 100, 100), (1, "GD"): (96, 32, 10, 100),
                    (2, "SS"): (96, 0, 100, 100), (2, "GD"): (96, 0, 90, 90)}:
        raise AssertionError(f"incorrect per-sample residuals: {observed}")
    cases += 1

    for field, value in (("p50_host_us", 10), ("p95_host_us", 100), ("method", "cpu_time")):
        row = decision["host_costs"][0]
        original = row[field]
        row[field] = value
        try:
            check_host_costs(decision)
        except ValueError:
            cases += 1
        else:
            raise AssertionError(f"accepted mislabeled host time: {field}")
        row[field] = original

    cases += exercise_report_checker(build / "test_selection_schedule", checker, neg_dir)
    cases += exercise_replay_checker(checker, neg_dir)

    print(f"test-selection-negative: PASS ({cases} host/negative/persistence cases passed)")


if __name__ == "__main__":
    main()
