#!/usr/bin/env python3
"""Check the report a failed test_real run left behind.

A run that stops early must still replace the report at --json with one that parses as strict
JSON, says "failed", names the stage it stopped at, and has a copy under the run's own directory.
Used by `make test-real-negative`.
"""

import argparse
import json
import sys
from pathlib import Path


def reject_constant(name):
    # json.loads accepts NaN and Infinity by default; a strict JSON reader does not.
    raise ValueError(f"non-JSON constant {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="the latest-report path the run was given")
    ap.add_argument("--runs-dir", required=True, help="directory holding one subdirectory per run")
    ap.add_argument("--stage", required=True, help="expected error.stage")
    ap.add_argument("--field", help="expected error.field")
    ap.add_argument("--part", help="expected part of a full run")
    ap.add_argument("--forbid", action="append", default=[], help="text that must not appear in the report")
    args = ap.parse_args()

    text = Path(args.json).read_text(encoding="utf-8")
    try:
        report = json.loads(text, parse_constant=reject_constant)
    except ValueError as e:
        sys.exit(f"FAIL: {args.json} is not valid JSON: {e}")

    problems = []
    if args.part is not None and (
        report.get("kind") != "real_checkpoint_full" or report.get("mode") != "full"
        or report.get("part") != args.part or report.get("gate_closed") is not False
    ):
        problems.append(f"expected full/{args.part} with gate_closed=false")
    if report.get("status") != "failed" or report.get("passed") is not False:
        problems.append(f"status={report.get('status')!r} passed={report.get('passed')!r}, want failed/false")
    error = report.get("error") or {}
    if error.get("stage") != args.stage:
        problems.append(f"error.stage={error.get('stage')!r}, want {args.stage!r}")
    if args.field is not None and error.get("field") != args.field:
        problems.append(f"error.field={error.get('field')!r}, want {args.field!r}")
    if not error.get("message"):
        problems.append("error.message is empty")
    for needle in args.forbid:
        if needle and needle in text:
            problems.append(f"report contains the local path {needle!r}")

    run_id = report.get("run_id")
    copies = sorted(Path(args.runs_dir, str(run_id)).glob("*.json")) if run_id else []
    if len(copies) != 1:
        problems.append(f"want exactly one report under the run directory of {run_id!r}, found {len(copies)}")
    elif copies[0].read_text(encoding="utf-8") != text:
        problems.append("the per-run copy differs from the latest report")

    if problems:
        sys.exit("FAIL: " + args.json + ": " + "; ".join(problems))


if __name__ == "__main__":
    main()
