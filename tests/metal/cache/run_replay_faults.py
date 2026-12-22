#!/usr/bin/env python3
"""Runs the fault suite of the streaming MoE replay in a fresh directory beside the normal reports.

  run_replay_faults.py --replay BIN --trace-tool BIN --build DIR --kernels FILE --shape L,E,K
                       [--layer N] [--capacity N] [--pinned-capacity N] [--revive-capacity N] [--revive-ms N]
                       [--seed N] [--pair selected|scalar|gd] [--protect DIR]... [--cases NAME,...]
                       --ckpt DIR --f11 DIR [--f11res DIR] [--spec production|registry]

The options it does not know (the store's) go to every replay as given. It writes two synthetic
traces and a copy of the kernel file with one comment added, runs every case of
check_fault_report.py, checks each report, and writes summary.json. The reports already in --build
and in every --protect directory must be byte-identical afterwards. --cases runs only the named
cases, for work on one of them; such a run is not a suite and its summary says so.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from check_fault_report import REVIVE_MS, check_case, check_refusal, check_suite, refusal_cases, sha256_hex, suite_cases


def protected_reports(directories):
    return {p: p.read_bytes() for d in directories for p in sorted(Path(d).glob("*.json"))}


def run(command):
    return subprocess.run([str(c) for c in command], check=False).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--trace-tool", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--shape", required=True, help="layers,experts,top_k of the store")
    parser.add_argument("--layer", type=int, help="the layer the read faults act in (default: the middle one)")
    parser.add_argument("--capacity", type=int, default=64)
    parser.add_argument("--pinned-capacity", type=int, default=16)
    parser.add_argument("--revive-capacity", type=int, default=64)
    parser.add_argument("--revive-ms", type=int, default=REVIVE_MS, help="the stall of the revived read: longer than one token")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--pair", default="selected", choices=("selected", "scalar", "gd"))
    parser.add_argument("--protect", type=Path, action="append", default=[])
    parser.add_argument("--cases", help="only these cases and refusals, by name")
    args, store = parser.parse_known_args()
    layers = int(args.shape.split(",")[0])
    layer = args.layer if args.layer is not None else layers // 2
    if not 1 <= layer < layers:
        sys.exit("FAIL: --layer must be from 1 to the last layer (a revived read needs the layer before it)")

    cases = suite_cases(layer, args.capacity, args.pinned_capacity, args.revive_capacity, args.revive_ms, prefetch_fault=True)
    refusals = refusal_cases(layer, args.capacity)
    complete = args.cases is None
    if not complete:
        wanted = set(args.cases.split(","))
        unknown = wanted - {c["name"] for c in cases + refusals}
        if unknown:
            sys.exit(f"FAIL: no such case: {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c["name"] in wanted]
        refusals = [c for c in refusals if c["name"] in wanted]

    root = args.build / "faults"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=root, prefix="suite-"))
    print(f"Fault reports in {directory}", flush=True)
    before = protected_reports([args.build, *args.protect])
    entries, refused, failed = [], [], []
    ctx = {"pair": args.pair, "pinned_sha256": None, "altered_sha256": None}
    unchanged = False
    try:
        traces = {"plain": directory / "plain.rtrc", "lookahead": directory / "lookahead.rtrc"}
        for name, path in traces.items():
            command = [args.trace_tool, "synth", "--out", path, "--shape", args.shape, "--decode", "16", "--seed", args.seed]
            if name == "lookahead":
                command += ["--lookahead", "0.6"]
            if run(command) != 0:
                sys.exit(f"FAIL: could not write the {name} trace")
        pinned = args.kernels.read_bytes()
        altered = directory / "altered-kernels.metal"
        altered.write_bytes(pinned + b"\n// altered by the fault suite\n")
        kernels = {"pinned": args.kernels, "altered": altered}
        ctx.update(pinned_sha256=sha256_hex(pinned), altered_sha256=sha256_hex(altered.read_bytes()))

        for case in cases:
            report = directory / f"{case['name']}.json"
            command = [args.replay, *store, "--kernels", kernels[case["kernels"]], "--trace", traces[case["trace"]],
                       "--seed", args.seed, "--pair", case.get("pair", args.pair), "--run-label", case["name"], *case["args"]]
            if case["fault"] is not None:
                command += ["--fault", case["fault"]]
            status = run([*command, "--json", report])
            problems = [] if status == case["exit"] else [f"exit status {status}, expected {case['exit']}"]
            entry = {"name": case["name"], "fault": case["fault"], "args": case["args"], "exit_status": status,
                     "report": report.name, "report_sha256": None, "status": None, "failure": None, "fault_report": None}
            try:
                data = report.read_bytes()
                text = data.decode("utf-8")
                problems += check_case(case, text, ctx)
                parsed = json.loads(text)
                entry.update(report_sha256=sha256_hex(data), status=parsed.get("status"),
                             failure=(parsed.get("failures") or [None])[0], fault_report=parsed.get("fault"))
                if case["name"] == "control" and not problems:
                    ctx["control"] = parsed
            except (OSError, ValueError) as exc:
                problems.append(f"unreadable report: {exc!r}")
            entries.append(entry)
            for problem in problems:
                print(f"FAIL {case['name']}: {problem}", file=sys.stderr, flush=True)
            if problems:
                failed.append(case["name"])
            print(f"{case['name']}: {'FAIL' if problems else 'PASS'} (exit {status})", flush=True)

        for case in refusals:
            report = directory / f"{case['name']}.json"
            status = subprocess.run([str(c) for c in [args.replay, *store, "--kernels", args.kernels, "--trace", traces[case["trace"]],
                                                      "--seed", args.seed, "--pair", args.pair, *case["args"], "--json", report]],
                                    check=False, stderr=subprocess.DEVNULL).returncode
            data = report.read_bytes() if report.exists() else None
            problems = check_refusal(case, status, None if data is None else data.decode("utf-8"))
            refused.append({"name": case["name"], "args": case["args"], "exit_status": status,
                            "report": report.name if data is not None else None,
                            "report_sha256": sha256_hex(data) if data is not None else None})
            for problem in problems:
                print(f"FAIL {case['name']}: {problem}", file=sys.stderr, flush=True)
            if problems:
                failed.append(case["name"])
            print(f"{case['name']}: {'FAIL' if problems else 'PASS'} (exit {status})", flush=True)
    finally:
        unchanged = protected_reports([args.build, *args.protect]) == before
        control = ctx.get("control") or {}
        summary = {
            "schema_version": 1,
            "kind": "phase3_replay_faults",
            "passed": complete and not failed and unchanged and len(entries) == len(cases) and len(refused) == len(refusals),
            "complete": complete,
            "written_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "repo_revision": control.get("repo_revision"),
            "checkpoint_revision": control.get("checkpoint_revision"),
            "device": control.get("device"),
            "kernel_sha256": ctx["pinned_sha256"],
            "altered_kernel_sha256": ctx["altered_sha256"],
            "parameters": {"layer": layer, "capacity": args.capacity, "pinned_capacity": args.pinned_capacity,
                           "revive_capacity": args.revive_capacity, "revive_ms": args.revive_ms, "prefetch_fault": True,
                           "shape": args.shape, "seed": args.seed, "pair": args.pair},
            "protected_reports": len(before),
            "protected_reports_unchanged": unchanged,
            "cases": entries,
            "refusals": refused,
        }
        temporary = directory / "summary.json.tmp"
        temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
        os.replace(temporary, directory / "summary.json")
    if not unchanged:
        sys.exit("FAIL: the fault suite changed an earlier report")
    if failed:
        sys.exit(f"FAIL: {len(failed)} of {len(cases) + len(refusals)} cases: {', '.join(failed)}")
    if not complete:
        print(f"test-faults: {len(cases)} cases and {len(refusals)} refusals behaved as they must (a partial run, not a suite)")
        return
    # The directory as written must pass on its own, as an archived copy will have to.
    problems, _ = check_suite(directory)
    if problems:
        sys.exit("FAIL: the suite directory does not check on its own: " + "; ".join(problems))
    print(f"test-faults: PASS ({len(cases)} cases, {len(refusals)} refusals, {len(before)} earlier reports unchanged)")


if __name__ == "__main__":
    main()
