"""Check the report a failed test_real run left behind.

A run that stops early must still replace the report at --json with one that parses as strict
JSON, says "failed", names the stage it stopped at, and has a copy under the run's own directory.
A run given no --json, or no --runs-dir, is checked on the copy it has. The fault suite also
checks the clean control and each injected difference.
"""

import argparse
import json
import re
import sys
from pathlib import Path

# The schema test_real writes: kSchemaVersion in report.h.
SCHEMA_VERSION = 3


def reject_constant(name):
    # json.loads accepts NaN and Infinity by default; a strict JSON reader does not.
    raise ValueError(f"non-JSON constant {name}")


def parse_report(data):
    report = json.loads(data.decode("utf-8"), parse_constant=reject_constant)
    # A report of another schema, or of none, can parse and still mean something else. bool is
    # an int in Python, so true is refused by type.
    version = report.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"schema_version={version!r}, want {SCHEMA_VERSION}")
    return report


def read_report(path, runs_dir):
    data = Path(path).read_bytes()
    report = parse_report(data)
    run_id = report.get("run_id")
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id == "..":
        raise ValueError("missing or invalid run_id")
    copies = list(Path(runs_dir, run_id).glob("*.json"))
    if len(copies) != 1 or copies[0].read_bytes() != data:
        raise ValueError("expected one byte-identical archived report")
    return report


def read_archived_report(runs_dir):
    # The one report of the one run under runs_dir: what a run given no --json left.
    copies = list(Path(runs_dir).glob("*/*.json"))
    if len(copies) != 1:
        raise ValueError(f"expected one archived report, found {len(copies)}")
    report = parse_report(copies[0].read_bytes())
    if report.get("run_id") != copies[0].parent.name:
        raise ValueError("archived report is not in its run's directory")
    return report, copies[0]


def read_latest_report(path):
    # The report at --json of a run given no --runs-dir.
    report = parse_report(Path(path).read_bytes())
    run_id = report.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("missing or invalid run_id")
    return report


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_difference(diff, stage, element=None, expert=None):
    require(diff and diff["stage"] == stage, f"expected first difference at {stage}, got {diff}")
    rank = None if expert is None else 0
    require(diff["rank"] == rank and diff["expert"] == expert, f"wrong route in {diff}")
    limit = 2048 if stage == "out" else 1024
    require(type(diff["element"]) is int and 0 <= diff["element"] < limit, f"invalid element in {diff}")
    if element is not None:
        require(diff["element"] == element, f"expected element {element}, got {diff}")
    bits = (diff["expected_bits"], diff["actual_bits"])
    require(all(re.fullmatch(r"0x[0-9a-f]{8}", b) for b in bits) and bits[0] != bits[1],
            f"missing or identical bit patterns in {diff}")
    if stage == "out":
        require(all(int(b, 16) <= 0xffff for b in bits), "expected BF16 output words")
    return int(bits[0], 16) ^ int(bits[1], 16)


def check_fault(report, fault, seed, baseline):
    clean = fault == "none"
    require(
        re.fullmatch(r"[0-9a-f]{40}", report["expected_revision"])
        and report["source_revision"] == report["expected_revision"]
        and report["source_revision_evidence"] in ("snapshot_path", "shard_metadata"),
        "unconfirmed checkpoint revision",
    )
    require(
        report["kind"] == "real_checkpoint_faults"
        and report["mode"] == "faults"
        and report["fault"] == fault
        and report["seed"] == seed
        and report["group"] == "main"
        and report["layer"] == 0,
        "wrong fault or target",
    )
    require(report["passed"] is clean and report["status"] == ("passed" if clean else "failed"),
            "unexpected fault verdict")
    error = report["error"]
    unbound = fault == "swapped-offset-unbound"
    refused = not clean and error["stage"] == "dispatch"
    if clean:
        require(error is None, "clean control reported an error")
    elif unbound:
        require(refused and error["field"] == "f11_binding", "expected a binding refusal")
    elif refused:
        require(fault == "altered-exception" and error["field"] in ("exceptions", "f11_binding"),
                "unexpected dispatch refusal")
    else:
        require(error["stage"] == "comparison" and error["field"] == "candidate", "wrong failure stage")
    if not clean:
        for key in (
            "repo_revision",
            "device",
            "kernel_sha256",
            "control_kernel_sha256",
            "expected_revision",
            "source_revision_evidence",
        ):
            require(report[key] == baseline[key], f"{key} differs from clean control")

    if fault in ("none", "output-bit", "altered-exception"):
        slot = report["slot"]
        require(slot["expert"] == 0 and slot["dispatches"] == (2 if refused else 6) and slot["nonfinite"] == 0,
                "wrong slot, dispatch count or nonfinite result")
        row = 7
        if fault == "altered-exception":
            exc = slot["exception"]
            row = exc["row"]
            require(0 < row < 1024 and exc["index"] >= 0 and 64 <= exc["before"] <= 120 and
                    exc["before"] ^ exc["after"] == 128, "expected a single changed exception bit")
        if clean or refused:
            require(slot["first_difference"] is None and slot["failure_count"] == 0 and
                    slot["f32_diffs"] == slot["bf16_diffs"] == 0, "unexpected projection difference")
        else:
            require(slot["projection"] == 0 and slot["comparison"] == "candidate" and slot["f32_diffs"] == 1 and
                    slot["bf16_diffs"] in (0, 1) and slot["failure_count"] == 1 + slot["bf16_diffs"],
                    "expected only the candidate gate/up row to differ")
            mask = check_difference(slot["first_difference"], "output_f32", row)
            if fault == "output-bit":
                require(mask == 1 and slot["bf16_diffs"] == 0, "expected one changed FP32 bit")
    if fault == "altered-exception":
        return

    ids = report["expert_ids"]
    require(len(ids) == len(set(ids)) == 8 and all(type(i) is int and 0 <= i < 256 for i in ids),
            "invalid layer 0 routes")
    if not clean:
        require(ids == baseline["expert_ids"], "routes differ from clean control")
    partners = [0] if clean or fault == "output-bit" else [1]
    if fault == "rank-permutation":
        partners.append(4)
    require([s["partner_rank"] for s in report["sublayers"]] == partners, "wrong rank pairs")
    for sub in report["sublayers"]:
        diff = sub["first_difference"]
        require(sub["dispatches"] == (0 if unbound else 23), "unexpected sublayer dispatch count")
        if unbound:
            require(diff is None and sub["output_untouched"] is True, "refusal changed the output")
        elif clean:
            require(diff is None and sub["output_equal"] is True, "clean sublayer differs")
        elif fault == "output-bit":
            require(check_difference(diff, "out", 7) == 1 and sub["output_equal"] is False,
                    "expected one changed BF16 bit")
        else:
            check_difference(diff, "routed_gate_up_f32", expert=ids[0])
            if sub["partner_rank"] == 4:
                require(sub["output_equal"] is True, "rank 0/4 exchange changed the final output")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="the latest-report path the run was given; without it, the one "
                    "report under --runs-dir is checked")
    ap.add_argument("--runs-dir", help="directory holding one subdirectory per run; without it, no "
                    "copy is expected")
    ap.add_argument("--stage", required=True, help="expected error.stage")
    ap.add_argument("--field", help="expected error.field")
    ap.add_argument("--part", help="expected part of a full run")
    ap.add_argument("--forbid", action="append", default=[], help="text that must not appear in the report")
    ap.add_argument("--write-failed", choices=("json", "runs_copy"),
                    help="the copy that could not be written; the report checked is the other one")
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
    except (OSError, ValueError) as e:
        sys.exit(f"FAIL: {path or args.runs_dir}: {e}")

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
    # Which copies the run wrote: every copy it was given a path for, but the one that failed.
    written = {"json": True if args.json is not None or args.write_failed == "json" else None,
               "runs_copy": True if args.runs_dir is not None or args.write_failed == "runs_copy" else None}
    if args.write_failed:
        written[args.write_failed] = False
    if report.get("report_write") != written:
        problems.append(f"report_write={report.get('report_write')!r}, want {written!r}")
    for needle in args.forbid:
        if needle and needle in Path(path).read_text(encoding="utf-8"):
            problems.append(f"report contains the local path {needle!r}")

    if problems:
        sys.exit("FAIL: " + str(path) + ": " + "; ".join(problems))


if __name__ == "__main__":
    main()
