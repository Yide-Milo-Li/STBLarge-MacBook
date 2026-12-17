"""Run the clean control and fault cases in a fresh directory beside the normal reports."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from check_failure_report import check_fault, parse_report, read_report, require


FAULTS = ("none", "output-bit", "swapped-offset", "swapped-offset-unbound", "altered-exception", "rank-permutation")


def protected_reports(build):
    return {p: p.read_bytes() for prefix in ("", "runs/*/") for mode in ("smoke", "full")
            for p in build.glob(f"{prefix}phase2-real-{mode}*.json")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args, paths = parser.parse_known_args()
    root = args.build / "faults"
    root.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=root, prefix="suite-"))
    print(f"Fault reports in {directory}", flush=True)
    runs = directory / "runs"
    before = protected_reports(args.build)
    baseline = None
    try:
        for fault in FAULTS:
            path = directory / f"{fault}.json"
            command = [args.build / "test_real", *paths, "--mode", "faults", "--fault", fault,
                       "--seed", str(args.seed), "--json", path, "--runs-dir", runs]
            status = subprocess.run(command, check=False).returncode
            try:
                require(status == (0 if fault == "none" else 1), f"unexpected exit status {status}")
                report = read_report(path, runs)
                check_fault(report, fault, args.seed, baseline)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                sys.exit(f"FAIL: {fault}: {exc}")
            if fault == "none":
                baseline = report
            print(f"{fault}: PASS (exit {status})", flush=True)
        # The clean control again, with a regular file in place of its runs directory: its
        # comparisons pass, but the copy at --json must say the run failed, and why.
        path = directory / "none-runs-copy-unwritable.json"
        blocker = directory / "runs-file"
        blocker.write_bytes(b"")
        command = [args.build / "test_real", *paths, "--mode", "faults", "--fault", "none",
                   "--seed", str(args.seed), "--json", path, "--runs-dir", blocker]
        status = subprocess.run(command, check=False).returncode
        try:
            require(status == 1, f"unexpected exit status {status}")
            report = parse_report(path.read_bytes())
            require(report["passed"] is False and report["status"] == "failed", "a report without its copy passed")
            require(report["error"]["stage"] == "report" and report["error"]["field"] == "runs_dir",
                    f"wrong error {report['error']}")
            require(report["report_write"] == {"json": True, "runs_copy": False}, "wrong report_write")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            sys.exit(f"FAIL: none with an unwritable runs directory: {exc}")
        print(f"none with an unwritable runs directory: PASS (exit {status})", flush=True)
    finally:
        if protected_reports(args.build) != before:
            sys.exit("FAIL: fault suite changed the smoke or full reports")
    print(f"test-real-faults: PASS ({len(FAULTS) + 1} runs, {len(before)} existing reports unchanged)")


if __name__ == "__main__":
    main()
