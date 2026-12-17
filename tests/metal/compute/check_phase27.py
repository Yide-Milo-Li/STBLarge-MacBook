"""Recompute the M5 Pro selection from the published real-main samples."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import check_selection_report as checks

DOCS = Path(__file__).resolve().parents[3] / "docs/metal"
# One revision measured and integrated the selection: the concurrent dispatcher with the qualified kernels.
MEASURED = INTEGRATED = "98916b9836667f36846ef2588abe3b8451e89b2c"
VARIANTS = {"gate_up": "dec4w_s0", "down": "dec4b_s0"}


def read(name, digest=None):
    data = (DOCS / f"phase2.7-m5pro-{name}.json").read_bytes()
    if digest is not None:
        assert hashlib.sha256(data).hexdigest() == digest, name
    return json.loads(
        data, object_pairs_hook=checks.reject_duplicate_keys, parse_constant=checks.reject_constant
    )


def summarize(run, sha256):
    """Preserve each decision input in event order. Leave generated-pool samples in the raw archive."""
    keys = (
        "run_id",
        "run",
        "run_order",
        "started_utc",
        "finished_utc",
        "repo_revision",
        "source_revision",
        "seed",
        "build",
        "device",
        "host",
        "kernel_sha256",
        "compiler_settings",
        "qualification_identity",
    )
    result = {k: run[k] for k in keys}
    manifest = run["workload_manifest"]
    result.update(
        kind="real_main_summary",
        raw_sha256=sha256,
        workload_manifest={k: v for k, v in manifest.items() if k != "groups"},
        schedule=next(o for o in run["observations"] if o["kind"] == "completed_schedule"),
        pools=[{"name": p["name"], "preflight": p["preflight"]} for p in run["pools"]],
        columns=["cycle", "item", "config", "gpu_us", "wall_us"],
        workloads={},
    )
    pool = next(p for p in run["pools"] if p["name"] == "real_main")
    for w in pool["workloads"]:
        events = [
            (s["event_index"], [s["cycle"], s["item"], c["name"], s["gpu_us"], s["wall_us"]])
            for c in w["configs"]
            for s in c["samples"]
        ]
        result["workloads"][w["name"]] = [row for _, row in sorted(events)]
        if w["name"] == "complete_sublayer":
            result["gd_stages"] = next(c["summary"] for c in w["configs"] if c["name"] == "GD")
    return result


def check_run(i, run, full, decision, runs_dir):
    key = f"run{i}"
    source = decision["inputs"][key]
    assert run["run"] == i and run["run_order"] == ("forward" if i == 1 else "reverse")
    assert source == {"run_id": checks.check_run_id(run), "sha256": run["raw_sha256"]}
    for field in (
        "repo_revision",
        "source_revision",
        "seed",
        "qualification_identity",
        "kernel_sha256",
        "device",
        "compiler_settings",
    ):
        assert run[field] == full[field], field
    checks.check_preflight(run, timed=True)
    if runs_dir:
        (path,) = (runs_dir / run["run_id"]).glob("*.json")
        data = path.read_bytes()
        raw = checks.parse_report(data)
        checks.check_timing(raw)
        assert run == summarize(raw, hashlib.sha256(data).hexdigest())

    stats = decision["recomputed_pools"][key]["real_main"]
    assert run["columns"] == ["cycle", "item", "config", "gpu_us", "wall_us"]
    assert set(run["workloads"]) == set(stats)
    order = []
    for name, events in run["workloads"].items():
        n = 384 if name.startswith("single_") else 48
        expected = {(cycle, item, code) for cycle in range(2) for item in range(n) for code in stats[name]}
        for cycle, item, code, gpu, wall in events:
            expected.remove((cycle, item, code))
            order.append((name, cycle, item, code))
            checks.duration(gpu)
            checks.duration(wall)
        assert not expected
        for code, cell in stats[name].items():
            assert cell["sample_count"] == 2 * n
            for column, metric in ((3, "gpu_us"), (4, "wall_us")):
                values = [row[column] for row in events if row[2] == code]
                for p in (50, 95):
                    q = checks.quantile(values, p / 100)
                    assert math.isclose(q, cell[metric][f"p{p}"], rel_tol=1e-12), (name, code, metric, p)
    assert len(order) == 6144
    for name, code in (("eight_gate_up", "G"), ("eight_down", "D")):
        for pct, limit in (("p50", 0.95), ("p95", 1.05)):
            assert stats[name][code]["gpu_us"][pct] <= limit * stats[name]["S"]["gpu_us"][pct]
    chain = stats["fixed_routes"]
    assert chain["GD"]["gpu_us"]["p50"] <= 1.02 * chain["SS"]["gpu_us"]["p50"]
    for row in decision["bf16_speedups"]:
        work, metric = stats[row["workload"]], row["metric"]
        ratio = work["bf16"][metric]["p50"] / work[row["selected_config"]][metric]["p50"]
        assert math.isclose(ratio, row[key + "_ratio"], rel_tol=1e-12)
    return order


def main():
    if not __debug__:
        raise RuntimeError("Run this check with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir", type=Path, help="also check archived timing samples and explicit replay"
    )
    args = parser.parse_args()
    manifest = read("manifest")
    assert manifest["manifest_version"] == 1 and manifest["measured_revision"] == MEASURED
    assert manifest["integration_revision"] == INTEGRATED
    reports = {}
    for name in ("full", "decision", "run1", "run2", "selected", "scalar"):
        entry = manifest["files"][name]
        reports[name] = read(name, entry["sha256"])
        assert checks.check_run_id(reports[name]) == entry["run_id"]
    decision = reports["decision"]
    checks.check_host_costs(decision)
    assert decision["selected_pair"] == "GD" and decision["selected_variants"] == VARIANTS
    assert decision["passed"] and not decision["decision_open"] and not decision["missed_thresholds"]
    assert len(decision["bf16_speedups"]) == 12
    for row in decision["bf16_speedups"]:
        # A speedup over BF16 is claimed only when both runs exceed 1.
        assert row["claimed"] is (min(row["run1_ratio"], row["run2_ratio"]) > 1)
        assert not row["stretch_1_35x"]
    source = decision["inputs"]["full_report"]
    assert source == manifest["files"]["full"]
    full = reports["full"]
    assert (
        full["repo_revision"] == decision["repo_revision"] == MEASURED and full["run_id"] == source["run_id"]
    )
    assert full["passed"] and full["gate_closed"] and full["coverage"]["closed"] and full["part"] == "all"
    assert len(full["sublayers"]) == 80
    for s in full["sublayers"]:
        assert s["passed"] and s["dispatches_as_planned"] and s["slot_layouts_as_planned"]
        assert all(s["comparisons_ran"].values()) and not any(s["first_difference"].values())
        for r, traced in zip(s["runs"][2:], (True, False), strict=True):
            assert r["traced"] is traced and all(r[k + "_kernel"] == v for k, v in VARIANTS.items())
    forward, reverse = (check_run(i, reports[f"run{i}"], full, decision, args.runs_dir) for i in (1, 2))
    assert forward == reverse[::-1]
    selected, scalar = reports["selected"], reports["scalar"]
    for req, replay in (("selected", selected), ("scalar", scalar)):
        assert replay["passed"] and replay["repo_revision"] == INTEGRATED
        assert replay["qualification_identity"] == full["qualification_identity"]
        assert replay["kernel_sha256"] == full["kernel_sha256"] and replay["device"] == full["device"]["name"]
        checks.check_replay(replay, req)
    if args.runs_dir:
        entry = manifest["explicit_replay"]
        data = (args.runs_dir / checks.check_run_id(entry) / "phase2-ready-slots.json").read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        explicit = checks.parse_report(data)
        checks.check_replay(explicit, "all")
        assert explicit["repo_revision"] == MEASURED and explicit["passed"]
        assert explicit["controls"] == selected["controls"]
        for code, replay in (("GD", selected), ("SS", scalar)):
            assert replay["replays"] == [r for r in explicit["replays"] if r["pair"] == code]
    assert selected["controls"] == scalar["controls"]
    for gd, ss in zip(selected["replays"], scalar["replays"], strict=True):
        assert gd["slots"] == ss["slots"] and gd["output_sha256"] == ss["output_sha256"]
    print("PASS: 80 sublayers, two orders of 6144 real-main samples, GD gates, BF16 ratios and GD/SS replays")


if __name__ == "__main__":
    main()
