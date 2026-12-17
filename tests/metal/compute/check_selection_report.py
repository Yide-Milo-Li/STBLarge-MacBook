"""Check a Phase 2.7 schema-4 selection or decision report."""

import argparse
import json
import math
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--runs-dir")
    ap.add_argument("--kind", required=True)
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
