"""Generate prefill comparisons or recheck matched raw reports without loading a library."""
import argparse
import json
from pathlib import Path
import sys

from cache_policy import CURRENT_POLICY, PROFILE_POLICIES, m5_defaults, m5_pro_48g
from capacity_scan import ARM_SCHEMA, SCAN_SCHEMA, verify_pair
import check_prefill_profile as profile
import prefill_bf16 as bf16
from check_prefill_profile import require, validate_build
from draft_experiment_analysis import count, number
from prefill_arms import HOST_COUNTERS, add_arm, matrix, pair
from prefill_cases import BUDGETS
import prefill_latency_evidence as latency
import run_suite_session as suite


def diagnostic(trace):
    # GPU execution can overlap CPU work and the host wait. Keep each clock separate.
    return dict(exposed_us={k: trace[k] for k in ("row_wait_us", "slot_wait_us", "wait_us")},
                host_us={k: trace[k] for k in ("encode_us", "commit_us", "lookup_us", "route_us",
                                                "qsa_select_us", "head_scan_us", "mtp_flush_us")},
                gpu_us=trace["gpu_us"], gpu_us_by_kind=trace["gpu_us_by_kind"], stages=trace["stages"],
                submissions_by_kind=trace["submissions_by_kind"],
                counts={k: trace.get(k) for k in ("submissions", "dispatches", "spans", "tiles", "copies_bytes",
                                                  "routed_batches", "ahead_leases", "deferred_leases",
                                                  "direct_span_tiles", *HOST_COUNTERS, "retries")})


def compare_profile(first, repeat, parity, trace):
    reference = suite.load(first / "manifest.json")
    require("arms" in reference["plan"], "use explicit --arm sessions for this comparison")
    mock = reference["plan"]["matrix"] == "smoke"
    result = profile.confirm(first, repeat, parity, mock=mock)
    breakdown = profile.check(trace)
    require(breakdown["label"] == ("mock trace" if mock else "trace") and
            breakdown["session"] not in result["sessions"], "need a separate matching trace session")
    traced = suite.load(trace / "manifest.json")
    # Trace and ordinary libraries necessarily differ. Bind the companion hash at
    # capture and require all other build, checkout and experiment fields to match.
    profile.match_session(reference, dict(traced, build=dict(traced["build"], library=traced["timing_library"])))
    result.update(activation="diagnostic build only", trace_session=traced["session"],
                  library=reference["build"]["library"], trace_library=traced["build"]["library"],
                  limitations=["Host, GPU, wait and MTP intervals overlap.",
                               "The companion hash identifies the ordinary build. Its calls have no activation counters.",
                               "Mock timings have no performance meaning. No default or capacity verdict."])
    for i, (row, detail) in enumerate(zip(result["results"], breakdown["results"], strict=True)):
        row["diagnostics"] = {}
        for j, arm in enumerate("AB"):
            time = suite.load(first / f"{4*i+j:03}.json")
            observed = suite.load(trace / f"{2*i+j:03}.json")
            require(all(observed["prefill"][k] == time["prefill"][k] for k in ("settings", "stats", "logits", "token"))
                    and sum(observed["prefill"]["delta"]["main"]) == sum(time["prefill"]["delta"]["main"])
                    and all(observed[k][v] == time[k][v] for k in ("first", "steady") for v in ("tokens", "next")),
                    "trace outputs, spans or lookups differ from the ordinary build")
            row["diagnostics"][arm] = diagnostic(detail["runs"][j]["trace"])
        if not mock:
            a, b = (r["trace"] for r in detail["runs"])
            row["change_B_minus_A_us"] = {k: b[k] - a[k] for k in
                                          ("row_wait_us", "slot_wait_us", "wait_us", "gpu_us", "encode_us", "commit_us")}
    return result


def compare_capacity(a, b, context, capacity):
    arms = pair(a["arm"], b["arm"])
    require(a["schema_version"] == b["schema_version"] and a.get("chip") == b.get("chip"),
            "capacity schemas or chips differ")
    bf16.match(a, b)
    for key in ("build", "library_sha256", "config_sha256", "ids_sha256", "model", "physical_bytes",
                "prefetch_fill", "expect_default", "warm_seconds", "max_seconds", "vm_quiet_seconds"):
        require(a[key] == b[key], f"capacity reports differ in {key}")
    validate_build(a["build"], arms["B"])
    require(a["build"]["library"] == a["library_sha256"] and
            a["build"]["checkpoint"]["config_sha256"] == a["config_sha256"], "inconsistent capacity build")
    require(not a["layer_prefill_bytes"] or a["layer_prefill_bytes"] == b["layer_prefill_bytes"],
            "capacity layer budgets differ")
    runs = {}
    for key, report in zip("AB", (a, b)):
        require(report["activation"] == "unverified" and all(r["status"] == "observed" for r in report["runs"]),
                "need complete explicit capacity observations")
        verify_pair(report, context, capacity, suite.growth, arm=arms[key])
        rows = [r for r in report["runs"] if r["context"] == context and r["capacity"] == capacity]
        runs[key] = []
        for row in rows:
            quiet = count(report["vm_quiet_seconds"], 0, 600)
            if quiet:
                pre = row["vm_preflight"]
                require(pre["requested_seconds"] == quiet and number(pre["stable_seconds"]) >= quiet and
                        number(pre["waited_seconds"]) >= pre["stable_seconds"] and count(pre["samples"], 2) and
                        pre["end"]["pressure_level"] == 1, "invalid capacity preflight")
            data = row["measured"]
            runs[key].append(dict(mtp=row["mtp"], prefill=data["prefill"], continuation=data["continuation_sha256"],
                                  peak_rss_bytes=count(data["process_peak_rss_bytes"], 1, 2**63 - 1),
                                  vm_growth=row["vm"]["growth_whole_run"], main=data["main"], draft=data["mtp"]))
    require(runs["A"][0]["continuation"] == runs["B"][0]["continuation"] and
            runs["A"][0]["prefill"]["parallel_crc"] == runs["B"][0]["prefill"]["parallel_crc"],
            "capacity continuations or CRC differ")
    return dict(arms=arms, context=context, capacity=capacity, runs=runs, activation="unverified", **bf16.fields(a),
                expect_default=a["expect_default"], schema_version=a["schema_version"],
                vm_quiet_seconds=a["vm_quiet_seconds"], library=a["library_sha256"],
                limitation="Full-context memory observations only. The ABI cannot verify switch activation.")


def match_capacity_policy(manifest, scan):
    host = manifest["host"]
    require(scan.get("chip", host["chip"]) == host["chip"], "capacity chip differs")
    if m5_pro_48g(host):
        current = PROFILE_POLICIES[manifest["schema"]] == CURRENT_POLICY
        require(current == (scan["schema_version"] in (SCAN_SCHEMA, ARM_SCHEMA)), "capacity policy versions differ")


def match_application_cache(manifest, results, cache, context):
    """The app opens zero slots. A profile can cover other contexts, but its M5 Pro policy covers them all."""
    runs = [r["runs"][0] for r in results if r["case"]["context"] == context]
    expected = [(r["slots"], r["parallel_crc"]) for r in runs]
    if m5_pro_48g(manifest["host"]):
        expected.append(m5_defaults(context, PROFILE_POLICIES[manifest["schema"]]))
    require(all((cache["slots"], cache["parallel_crc"]) == e for e in expected),
            "application slots or CRC differ from the profile policy")


def match_profile(directory, result, candidate, budget):
    """Join identities only. Application prompts and full-context probes have different call boundaries."""
    timing = profile.check(directory)
    manifest = suite.load(directory / "manifest.json")
    bf16.match(manifest["plan"], candidate)
    build = {k: v for k, v in manifest["build"].items() if k != "tokenizer"}
    require(timing["label"] == "time" and timing["arms"] == result["arms"] and
            build == candidate["build"] and budget == manifest["plan"]["mib"] << 20,
            "ordinary profile build, arms or budget differ")
    if "capacity" not in result:
        host = manifest["host"]
        require(host["revision"] == candidate["revision"], "application revision differs")
        require(all((h["machine"], h["os"]) == (host["machine"], host["os"]) for run in candidate["runs"]
                    for h in (run["host"], run["host_end"])), "application host differs from the profile")
        match_application_cache(manifest, timing["results"], result["cache"], candidate["ctx"])
    else:
        require(manifest["model"] == candidate["model"] and manifest["host"]["memory_bytes"] == candidate["physical_bytes"],
                "capacity model or physical memory differs")
        match_capacity_policy(manifest, candidate)
        samples = [r["runs"][0] for r in timing["results"] if r["case"]["context"] == result["context"]]
        stats = result["runs"]["A"][0]["prefill"]
        require(samples and all(samples[0][key] == stats[key] for key in ("slots", "parallel_crc")),
                "capacity context, slots or CRC differ from the profile")
    result["profile_session"] = timing["session"]
    result["profile_schema"] = manifest["schema"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("matrix", help="compare pipeline with chunked and layer, or select switches with --arm")
    add_arm(generate)
    bf16.add_option(generate)
    generate.add_argument("--mib", choices=BUDGETS, type=int, default=64)
    prof = sub.add_parser("profile", help="compare explicit ABBA runs, same-open parity and diagnostic trace")
    for key in ("first", "repeat", "parity", "trace"):
        prof.add_argument(key, type=Path)
    scan = sub.add_parser("capacity", help="compare two explicit capacity scans")
    scan.add_argument("reports", nargs=2, metavar="JSON", type=Path)
    scan.add_argument("--context", type=int, required=True)
    scan.add_argument("--capacity", type=int, required=True)
    app = sub.add_parser("latency", help="compare four application reports in ABBA order")
    app.add_argument("reports", nargs=4, metavar="JSON", type=Path)
    for command in (scan, app):
        command.add_argument("--profile", type=Path, help="also match this ordinary native timing directory")
    args = parser.parse_args()
    if args.command == "matrix":
        bf16.resolve(parser, args)
        result = matrix(args.arm or "pipeline", args.mib, args.bf16_tiles_requested)
    elif args.command == "profile":
        result = compare_profile(args.first, args.repeat, args.parity, args.trace)
    else:
        reports = list(map(suite.load, args.reports))
        if args.command == "capacity":
            result = compare_capacity(*reports, args.context, args.capacity)
            budget = reports[1]["layer_prefill_bytes"]
        else:
            result = latency.compare(reports)
            budget = reports[1]["layer_bytes"]
        if args.profile:
            match_profile(args.profile, result, reports[1], budget)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, IndexError, OverflowError, suite.Refused) as exc:
        sys.exit(str(exc))
