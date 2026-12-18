#!/usr/bin/env python3
"""Makes the Phase 3 archive in one session: correctness runs, two timing runs in opposite orders,
and the fault suite.

  run_phase3_archive.py --replay BIN --trace-tool BIN --build DIR --kernels FILE --shape L,E,K
                        [--pair selected|scalar|gd] [--seed N] [--readers N] [--capacity N]
                        [--decode N] [--warmup N] [--hit-decode N] [--hit-warmup N] [--check-every N]
                        [--fault-args "..."] [--protect DIR]... [--install DIR] [--prefix NAME]
                        [--off-device] --ckpt DIR --f11 DIR [--f11res DIR] [--spec production|registry]

It writes two synthetic traces (one that misses, with look-ahead scores, and one that only hits),
replays every cell of check_phase3.py once in correctness mode, then twice in timing mode, the
second time in reverse order, and runs run_replay_faults.py. Everything lands in a fresh directory
under --build/archive: the raw reports in raw/, and the six archive files that check_phase3.py
reads. The archive is checked against the raw reports before the script ends, and --install copies
the six files (to docs/metal) only if that check passed. The options it does not know (the store's)
go to every replay as given. The timing runs need the machine to itself.
"""
import argparse
import datetime
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import check_phase3
import check_replay_report


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def run(command, **more):
    return subprocess.run([str(c) for c in command], check=False, **more).returncode


def protected_reports(directories):
    return {p: p.read_bytes() for d in directories for p in sorted(Path(d).glob("*.json"))}


def load_average():
    try:
        return round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--trace-tool", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--shape", required=True, help="layers,experts,top_k of the store")
    parser.add_argument("--pair", default="selected", choices=("selected", "scalar", "gd"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--readers", type=int, default=8)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--decode", type=int, default=600, help="tokens of the trace that misses")
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--hit-decode", type=int, default=400, help="tokens of the trace that only hits")
    parser.add_argument("--hit-warmup", type=int, default=80)
    parser.add_argument("--check-every", type=int, default=50)
    parser.add_argument("--fault-args", default="", help="more options for run_replay_faults.py")
    parser.add_argument("--protect", type=Path, action="append", default=[])
    parser.add_argument("--install", type=Path, help="copy the archive here once it has passed its check")
    parser.add_argument("--prefix", default="phase3-m5pro")
    parser.add_argument("--off-device", action="store_true", help="a mock build: no revision, timing not judged")
    args, store = parser.parse_known_args()

    root = args.build / "archive"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=root, prefix="session-"))
    raw = directory / "raw"
    started = utc_now()
    session = f"{started.strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"
    print(f"Archive session {session} in {directory}", flush=True)
    before = protected_reports([args.build, *args.protect])
    problems = []

    generators = {
        "miss": ["--decode", args.decode, "--zipf", "1.0", "--reuse", "0.5", "--lookahead", "0.6"],
        "hit": ["--decode", args.hit_decode, "--zipf", "1.0", "--reuse", "1.0"],
    }
    traces = {name: directory / f"{name}.rtrc" for name in generators}
    for name, options in generators.items():
        if run([args.trace_tool, "synth", "--out", traces[name], "--shape", args.shape, "--seed", args.seed, *options]) != 0:
            sys.exit(f"FAIL: could not write the {name} trace")
    warmup = {"miss": args.warmup, "hit": args.hit_warmup}

    def replay(part, cell, mode):
        """One replay of a cell. Returns its entry for the archive, or None if it left no report."""
        name, trace, _, prefetch = cell
        pair = check_phase3.cell_pair(cell, args.pair)
        report = raw / part / f"{name}.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        command = [args.replay, *store, "--kernels", args.kernels, "--trace", traces[trace], "--seed", args.seed, "--pair", pair,
                   "--prefetch", prefetch, "--readers", args.readers, "--mode", mode, "--run-label", f"{part}-{name}", "--json", report]
        if args.capacity is not None:
            command += ["--capacity", args.capacity]
        command += ["--warmup", warmup[trace]] if mode == "time" else ["--check-every", args.check_every]
        if cell == check_phase3.RACING:
            command.append("--no-settle")
        load = load_average()
        status = run(command)
        found = [] if status == 0 else [f"exit status {status}"]
        entry = None
        try:
            data = report.read_bytes()
            text = data.decode("utf-8")
            errors, line = check_replay_report.check_text(text, mode, pair)
            found += errors
            entry = {"name": name, "trace": trace, "raw_sha256": check_phase3.sha256_hex(data), "loadavg_1m": load,
                     "report": check_phase3.parse(text)}
            print(f"{part} {name}: {'FAIL' if found else 'PASS'} ({line})", flush=True)
        except (OSError, ValueError) as exc:
            found.append(f"unreadable report: {exc!r}")
            print(f"{part} {name}: FAIL", flush=True)
        problems.extend(f"{part} {name}: {e}" for e in found)
        return entry

    def part_file(part, kind, cells, mode, **more):
        entries = [replay(part, cell, mode) for cell in cells]
        return {"schema_version": 1, "kind": kind, "run_id": f"{session}-{part}", "session_id": session, "pair": args.pair, **more,
                "cells": [e for e in entries if e is not None]}

    docs = {"replay-correct": part_file("correct", "phase3_archive_correct", check_phase3.CORRECT_CELLS, "correct")}
    docs["replay-run1"] = part_file("run1", "phase3_archive_run", check_phase3.CELLS, "time", run=1, order="forward")
    docs["replay-run2"] = part_file("run2", "phase3_archive_run", check_phase3.CELLS[::-1], "time", run=2, order="reverse")

    # The fault suite makes its own directory under --build/faults; its reports are copied beside the others.
    suites = args.build / "faults"
    known = set(suites.glob("suite-*")) if suites.exists() else set()
    here = Path(__file__).resolve().parent
    command = [sys.executable, "-B", here / "run_replay_faults.py", "--replay", args.replay, "--trace-tool", args.trace_tool,
               "--build", args.build, "--kernels", args.kernels, "--shape", args.shape, "--seed", args.seed, "--pair", args.pair]
    for protect in args.protect:
        command += ["--protect", protect]
    status = run([*command, *shlex.split(args.fault_args), *store])
    if status != 0:
        problems.append(f"the fault suite: exit status {status}")
    new = sorted(set(suites.glob("suite-*")) - known) if suites.exists() else []
    suite, suite_sha256 = None, None
    if len(new) == 1:
        (raw / "faults").mkdir(parents=True, exist_ok=True)
        for report in sorted(new[0].glob("*.json")):
            shutil.copyfile(report, raw / "faults" / report.name)
        try:
            data = (raw / "faults" / "summary.json").read_bytes()
            suite, suite_sha256 = check_phase3.parse(data.decode("utf-8")), check_phase3.sha256_hex(data)
        except (OSError, ValueError) as exc:
            problems.append(f"the fault suite: unreadable summary: {exc!r}")
    else:
        problems.append(f"the fault suite left {len(new)} new directories")
    docs["faults"] = {"schema_version": 1, "kind": "phase3_archive_faults", "run_id": f"{session}-faults", "session_id": session,
                      "suite_sha256": suite_sha256, "suite": suite}

    reports = [c["report"] for part in ("replay-correct", "replay-run1", "replay-run2") for c in docs[part]["cells"]]
    memory = None
    if platform.system() == "Darwin":
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], check=False, capture_output=True, text=True).stdout.strip()
        memory = int(out) if out.isdigit() else None
    manifest = {
        "manifest_version": 1,
        "kind": "phase3_archive_manifest",
        "session_id": session,
        "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "measured_revision": reports[0]["repo_revision"] if reports else None,
        "pair": args.pair,
        "memory_bytes": memory,
        "trace_generator": {"shape": args.shape, "seed": args.seed,
                            **{name: [str(o) for o in options] for name, options in generators.items()}},
        "files": {},
    }
    complete = suite is not None and all(len(docs[p]["cells"]) == n for p, n in (
        ("replay-correct", len(check_phase3.CORRECT_CELLS)), ("replay-run1", len(check_phase3.CELLS)),
        ("replay-run2", len(check_phase3.CELLS))))
    if complete:
        try:
            docs["summary"] = check_phase3.build_summary(manifest, docs["replay-correct"], docs["replay-run1"],
                                                         docs["replay-run2"], docs["faults"])
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            problems.append(f"no summary: {exc!r}")
    names = []
    for part, doc in docs.items():
        data = check_phase3.dump(doc).encode("utf-8")
        (directory / f"{args.prefix}-{part}.json").write_bytes(data)
        manifest["files"][part] = {"run_id": doc["run_id"], "sha256": check_phase3.sha256_hex(data)}
        names.append(f"{args.prefix}-{part}.json")
    (directory / f"{args.prefix}-manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    names.append(f"{args.prefix}-manifest.json")

    if protected_reports([args.build, *args.protect]) != before:
        problems.append("an earlier report changed")
    if "summary" in docs:
        found, line = check_phase3.check_archive(directory, args.prefix, args.pair, args.off_device, raw)
        problems += found
    else:
        problems.append("the archive is incomplete")
    for problem in problems:
        print(f"FAIL {problem}", file=sys.stderr)
    if problems:
        sys.exit(f"archive: FAIL ({len(problems)} problems); the files are in {directory}")
    if args.install is not None:
        for name in names:
            shutil.copyfile(directory / name, args.install / name)
        print(f"Installed {len(names)} files in {args.install}")
    print(f"archive: PASS ({line})")


if __name__ == "__main__":
    main()
