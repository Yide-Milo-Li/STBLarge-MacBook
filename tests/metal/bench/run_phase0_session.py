#!/usr/bin/env python3
"""One Phase 0 session: every configuration three times, with what the runs were made of.

    make -C metal session

A session is what one machine contributes to a comparison between machines. It runs the benchmark
in several configurations, each as separate processes, and writes into a new directory:

    manifest.json   revision, machine, OS, build, the configurations and the order of the runs
    raw/            the result file of every run, untouched
    logs/           what every run printed, without the paths of the home directory and the checkpoint
    summary.json    per configuration, the median and the range of every number
    summary.md      the same for the numbers people look at

Every run stays in the session, also a slow one and a failed one. A configuration with fewer than
three runs that passed makes the session incomplete, and the command then ends with status 1.

The session needs the machine to itself and a checkout without local changes, whose revision it
records. Needs Python 3.8 and nothing else.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase0_report  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))


def configurations(io_file_gb):
    """Name, what it is for, and the benchmark's arguments. `baseline` is the first baseline's run."""
    return [
        ("baseline", "every suite, as the first baseline ran them", ["--io-file-gb", str(io_file_gb)]),
        ("gemv", "the GEMV suite alone, BF16 before F11 in every case", ["--only", "gemv"]),
        ("gemv-f11-first", "the GEMV suite alone, F11 before BF16", ["--only", "gemv", "--gemv-order", "f11-first"]),
        ("gemv-warm", "the GEMV suite alone after 250 ms of GPU warm-up per kernel",
         ["--only", "gemv", "--gemv-warmup-ms", "250"]),
        ("gemv-safe", "the GEMV suite alone, kernels compiled with MTLMathModeSafe",
         ["--only", "gemv", "--math-mode", "safe"]),
        ("probe", "warm-up, threadgroup size and exception density, one at a time", ["--only", "gemv_probe"]),
    ]


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def stamp(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def public_path(path):
    """A path as the manifest may hold it: the home directory, which names the user, becomes `~`."""
    if not path:
        return path
    home = os.path.expanduser("~")
    full = os.path.abspath(path)
    if home and (full == home or full.startswith(home + os.sep)):
        return "~" + full[len(home):].replace(os.sep, "/")
    return path.replace(os.sep, "/")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tool(argv, cwd=None):
    """The output of a command, or None when the command is missing or fails."""
    try:
        done = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    return done.stdout.decode("utf-8", "replace").strip()


def revision():
    commit = tool(["git", "rev-parse", "--verify", "HEAD"], cwd=REPO)
    changes = tool(["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=no"], cwd=REPO)
    return {"commit": commit, "dirty": None if changes is None else bool(changes)}


def host_record():
    """OS and power state. No host name: it names the owner."""
    record = {
        "os_name": tool(["sw_vers", "-productName"]) or platform.system(),
        "os_version": tool(["sw_vers", "-productVersion"]) or platform.release(),
        "os_build": tool(["sw_vers", "-buildVersion"]),
        "kernel": "%s %s" % (platform.system(), platform.release()),
        "architecture": platform.machine(),
        "model": tool(["sysctl", "-n", "hw.model"]),
        "power_source": None,
        "power_mode": None,
        "python": platform.python_version(),
    }
    record["power_source"] = power_source(tool(["pmset", "-g", "batt"]) or "")
    record["power_mode"] = power_mode(tool(["pmset", "-g"]) or "")
    return record


def power_source(pmset_batt_output):
    """What the machine draws from, in the first line `pmset -g batt` prints, or None."""
    first = pmset_batt_output.splitlines()[0] if pmset_batt_output.strip() else ""
    if "AC Power" in first:
        return "ac_power"
    if "Battery Power" in first:
        return "battery_power"
    return None


def power_mode(pmset_output):
    """The energy mode in the settings `pmset -g` prints, or None when it names none."""
    for line in pmset_output.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] == "powermode":
            return {"0": "automatic", "1": "low_power", "2": "high_power"}.get(fields[1])
    return None


def load_average():
    try:
        return [round(v, 2) for v in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def bench_command(bench):
    """A benchmark that is a Python script (the stand-in of the host test) runs under this Python."""
    return [sys.executable, bench] if bench.endswith(".py") else [bench]


class Session:
    def __init__(self, args):
        self.args = args
        self.started = utc_now()
        self.dir = None
        self.runs = []
        self.problems = []
        self.child = None
        self.interrupted = False
        # What a log must not keep: it names the user. The checkpoint first, it may be under the home directory.
        self.private = []
        if args.ckpt:
            # As make is given it and as a tool may print it. A relative path names nobody and stays.
            given = [args.ckpt.rstrip(os.sep)] if os.path.isabs(args.ckpt) else []
            self.private += [(path, "<checkpoint>") for path in dict.fromkeys([os.path.abspath(args.ckpt)] + given)]
        home = os.path.expanduser("~")
        if home and home != os.path.abspath(os.sep) and home != "~":
            self.private.append((home, "~"))

    def pause(self, seconds):
        """The pause between two runs. It ends at once when the session is interrupted."""
        deadline = time.monotonic() + seconds
        while not self.interrupted:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(left, 0.2))

    def scrub_log(self, log):
        """Writes a finished run's log again without the paths in `self.private`."""
        path = os.path.join(self.dir, log)
        with open(path, "rb") as handle:
            text = handle.read()
        clean = text
        for private, public in self.private:
            clean = clean.replace(os.fsencode(private), public.encode())
        if clean != text:
            with open(path, "wb") as handle:
                handle.write(clean)

    def make_directory(self):
        os.makedirs(self.args.out_dir, exist_ok=True)
        base = "phase0-session-" + self.started.strftime("%Y%m%dT%H%M%SZ")
        for suffix in [""] + ["-%d" % n for n in range(2, 100)]:
            path = os.path.join(self.args.out_dir, base + suffix)
            try:
                os.mkdir(path)  # fails when it exists: a session never writes into another one
            except FileExistsError:
                continue
            self.dir = path
            os.mkdir(os.path.join(path, "raw"))
            os.mkdir(os.path.join(path, "logs"))
            return
        raise SystemExit("error: no free session directory under %s" % self.args.out_dir)

    def run_one(self, sequence, round_no, name, arguments):
        raw = "raw/%s-run%d.json" % (name, round_no)
        log = "logs/%s-run%d.log" % (name, round_no)
        argv = bench_command(self.args.bench) + arguments + ["--io-dir", self.args.io_dir,
                                                             "--json", os.path.join(self.dir, raw)]
        record = {
            "sequence": sequence,
            "round": round_no,
            "configuration": name,
            "file": raw,
            "log": log,
            "started_utc": stamp(utc_now()),
            "load_average_before": load_average(),
            "power_source": power_source(tool(["pmset", "-g", "batt"]) or ""),
        }
        print("[%2d] %-15s run %d ..." % (sequence, name, round_no), end=" ", flush=True)
        t0 = time.time()
        with open(os.path.join(self.dir, log), "wb") as out:
            try:
                self.child = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT)
                record["exit_code"] = self.child.wait(timeout=self.args.timeout_s)
            except subprocess.TimeoutExpired:
                # SIGINT first: the benchmark then removes its scratch files.
                self.child.send_signal(signal.SIGINT)
                try:
                    self.child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.child.kill()
                    self.child.wait()
                record["exit_code"] = None
                record["timed_out"] = True
            except OSError as err:
                record["exit_code"] = None
                record["error"] = "cannot start the benchmark: %s" % (err.strerror or err)
            finally:
                self.child = None
        record["duration_s"] = round(time.time() - t0, 1)
        self.scrub_log(log)

        path = os.path.join(self.dir, raw)
        record["status"] = "no result"
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            record["sha256"] = sha256_file(path)
            try:
                result = phase0_report.load(path)
                record["status"] = result.status
                record["thermal_state_start"] = result.get("run.thermal_state_start")
                record["thermal_state_end"] = result.get("run.thermal_state_end")
            except phase0_report.ReportError as err:
                record["status"] = "unreadable"
                record["error"] = str(err)
        if record["status"] == "ok" and record.get("exit_code") != 0:
            record["status"] = "exit status %s" % record.get("exit_code")
        print("%s (%.0f s)" % (record["status"], record["duration_s"]))
        self.runs.append(record)

    def run_dispatcher(self, run_no):
        """One run of the dispatcher's variant benchmark; its report is copied into the session."""
        report = os.path.join(REPO, "stbl", "build", "metal", "compute", "phase2-bench-run%d.json" % run_no)
        raw = "raw/dispatcher-run%d.json" % run_no
        log = "logs/dispatcher-run%d.log" % run_no
        record = {"run": run_no, "file": raw, "log": log, "started_utc": stamp(utc_now()),
                  "load_average_before": load_average(),
                  "power_source": power_source(tool(["pmset", "-g", "batt"]) or "")}
        print("[ d] %-15s run %d ..." % ("dispatcher", run_no), end=" ", flush=True)
        t0 = time.time()
        argv = ["make", "-C", os.path.join(REPO, "stbl", "metal", "compute"), "bench",
                "CKPT=" + self.args.ckpt, "RUN=%d" % run_no]
        if os.path.isfile(report):
            os.remove(report)  # the report of an earlier session must not pass for this run's
        with open(os.path.join(self.dir, log), "wb") as out:
            try:
                self.child = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT)
                record["exit_code"] = self.child.wait(timeout=self.args.timeout_s)
            except subprocess.TimeoutExpired:
                # SIGTERM first: make passes it on to the benchmark it started, which SIGKILL would leave running.
                self.child.terminate()
                try:
                    self.child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.child.kill()
                    self.child.wait()
                record["exit_code"] = None
                record["timed_out"] = True
            except OSError as err:
                record["exit_code"] = None
                record["error"] = "cannot start make: %s" % (err.strerror or err)
            finally:
                self.child = None
        record["duration_s"] = round(time.time() - t0, 1)
        self.scrub_log(log)
        record["status"] = "no result"
        if record.get("exit_code") == 0 and os.path.isfile(report):
            shutil.copyfile(report, os.path.join(self.dir, raw))
            record["sha256"] = sha256_file(os.path.join(self.dir, raw))
            record["status"] = "ok"
        print("%s (%.0f s)" % (record["status"], record["duration_s"]))
        return record


def write_json(path, data):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run one Phase 0 session and summarize it.")
    ap.add_argument("--bench", required=True, help="the built phase0_bench")
    ap.add_argument("--out-dir", default="runs", help="the session's directory is made here (default runs)")
    ap.add_argument("--runs", type=int, default=3, help="runs per configuration (default 3, the least a session needs)")
    ap.add_argument("--configs", help="comma-separated configurations to run (default: all)")
    ap.add_argument("--io-dir", default="/tmp", help="where the benchmark puts its scratch files (default /tmp)")
    ap.add_argument("--io-file-gb", type=int, default=8, help="size of the pread file of `baseline` (default 8)")
    ap.add_argument("--cooldown-s", type=float, default=15.0, help="pause between two runs (default 15)")
    ap.add_argument("--timeout-s", type=float, default=1800.0, help="a run that takes longer is stopped (default 1800)")
    ap.add_argument("--compare", nargs="+", action="append", metavar="NAME FILE", default=[],
                    help="a name and earlier result files to put beside the session's in the summary; repeat for more")
    ap.add_argument("--ckpt", help="a checkpoint: also runs the dispatcher's scalar and selected kernels, "
                                   "through `make -C stbl/metal/compute bench`")
    ap.add_argument("--allow-dirty", action="store_true", help="run from a checkout with local changes; the manifest says so")
    ap.add_argument("--smoke", action="store_true", help="a trial of the tooling: fewer than 3 runs are accepted, "
                                                         "and the session is marked as not a measurement")
    ap.add_argument("--cxx", help="recorded in the manifest: the compiler the benchmark was built with")
    ap.add_argument("--cxxflags", help="recorded in the manifest")
    ap.add_argument("--ldflags", help="recorded in the manifest")
    args = ap.parse_args(argv)

    if args.runs < 1 or (args.runs < phase0_report.MIN_RUNS and not args.smoke):
        ap.error("--runs below %d needs --smoke: a configuration needs %d runs" % (phase0_report.MIN_RUNS, phase0_report.MIN_RUNS))
    if not os.path.isfile(args.bench):
        ap.error("--bench %s is not a file; build it with `make -C metal`" % args.bench)
    all_configs = configurations(args.io_file_gb)
    wanted = args.configs.split(",") if args.configs else [name for name, _, _ in all_configs]
    unknown = [name for name in wanted if name not in [n for n, _, _ in all_configs]]
    if unknown:
        ap.error("unknown configuration %s; there are %s" % (", ".join(unknown), ", ".join(n for n, _, _ in all_configs)))
    configs = [c for c in all_configs if c[0] in wanted]
    # Read now: a file that cannot be read must not cost the session's runs first.
    compare_groups = []
    for spec in args.compare:
        if len(spec) < 2:
            ap.error("--compare takes a name and at least one file")
        if spec[0] in [name for name, _, _ in configs]:
            ap.error("--compare %s: the name is a configuration's" % spec[0])
        if spec[0] in [name for name, _ in compare_groups]:
            ap.error("--compare %s: the name is given twice" % spec[0])
        try:
            compare_groups.append((spec[0], phase0_report.summarize([phase0_report.load(p) for p in spec[1:]])))
        except phase0_report.ReportError as err:
            ap.error("--compare %s: %s" % (spec[0], err))
    if args.ckpt and not os.path.exists(args.ckpt):
        ap.error("--ckpt %s does not exist" % args.ckpt)

    rev = revision()
    if rev["dirty"] is not False and not args.allow_dirty:
        print("error: the checkout has local changes or is not a git checkout, so the session would have no "
              "revision to name. Commit or stash them, or pass --allow-dirty.", file=sys.stderr)
        return 2

    session = Session(args)
    session.make_directory()
    print("Session directory: %s" % session.dir)

    def on_signal(signum, _frame):
        session.interrupted = True
        if session.child is not None:
            session.child.send_signal(signal.SIGINT)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    kernel_dir = os.path.join(REPO, "metal", "bench")
    cxx_version = tool([args.cxx, "--version"]) if args.cxx else None
    manifest = {
        "schema_version": 1,
        "kind": "phase0_session",
        "session": os.path.basename(session.dir),
        "started_utc": stamp(session.started),
        "smoke": args.smoke,
        "revision": rev,
        "host": host_record(),
        "build": {
            "cxx": args.cxx,
            "cxx_version": cxx_version.splitlines()[0] if cxx_version else None,
            "cxxflags": args.cxxflags,
            "ldflags": args.ldflags,
            "bench": public_path(args.bench),
            "bench_sha256": sha256_file(args.bench),
            "kernel_files": {name: sha256_file(os.path.join(kernel_dir, name))
                             for name in ("phase0_kernels.metal", "phase0_probe_kernels.metal")
                             if os.path.isfile(os.path.join(kernel_dir, name))},
        },
        "workload": {
            "runs_per_configuration": args.runs,
            "checkpoint_given": bool(args.ckpt),
            "cooldown_s": args.cooldown_s,
            "io_dir": public_path(args.io_dir),
            "configurations": [{"name": name, "purpose": purpose, "arguments": arguments}
                               for name, purpose, arguments in configs],
            "order": "one run of every configuration a round; odd rounds go through them forwards, even rounds backwards",
            "warm_up": "recorded per GEMV case in each result (warm-up dispatches and GPU milliseconds)",
        },
    }

    sequence = 0
    for round_no in range(1, args.runs + 1):
        ordered = configs if round_no % 2 == 1 else list(reversed(configs))
        for name, _, arguments in ordered:
            if sequence > 0:
                session.pause(args.cooldown_s)
            if session.interrupted:  # checked after the pause: no run starts once the session is told to stop
                break
            sequence += 1
            session.run_one(sequence, round_no, name, arguments)

    dispatcher_runs = []
    if args.ckpt and not session.interrupted:
        for run_no in range(1, args.runs + 1):
            session.pause(args.cooldown_s)
            if session.interrupted:
                break
            dispatcher_runs.append(session.run_dispatcher(run_no))

    # The device the results name, taken from the first result that has one.
    device = None
    for record in session.runs:
        if "sha256" not in record:
            continue
        try:
            result = phase0_report.load(os.path.join(session.dir, record["file"]))
        except phase0_report.ReportError:
            continue
        device = {key: result.get("device." + key) for key in ("cpu_brand", "gpu_name", "ram_bytes", "logical_cpus")}
        break
    manifest["device"] = device

    groups = []
    problems = []
    for name, _, _ in configs:
        results = []
        lost = 0
        for record in session.runs:
            if record["configuration"] != name:
                continue
            try:
                results.append(phase0_report.load(os.path.join(session.dir, record["file"])))
            except phase0_report.ReportError:
                lost += 1
        summary = phase0_report.summarize(results, phase0_report.MIN_RUNS)
        if lost:
            summary["complete"] = False
            summary["problems"].append("%d runs left no result that can be read" % lost)
        for record in session.runs:
            if record["configuration"] == name and record["status"] != "ok" and "sha256" in record \
                    and record["status"].startswith("exit status"):
                summary["complete"] = False
                summary["problems"].append("run %d wrote a result and ended with %s" % (record["round"], record["status"]))
        groups.append((name, summary))
        problems += ["%s: %s" % (name, problem) for problem in summary["problems"]]

    dispatcher = None
    if args.ckpt:
        files = [os.path.join(session.dir, r["file"]) for r in dispatcher_runs if r["status"] == "ok"]
        try:
            dispatcher = phase0_report.summarize_dispatcher(files)
        except phase0_report.ReportError as err:
            dispatcher = {"complete": False, "problems": [str(err)], "runs": len(files), "runs_passed": 0, "shapes": {}}
        failed = len(dispatcher_runs) - len(files)
        if failed or len(dispatcher_runs) < args.runs:
            dispatcher["complete"] = False
            dispatcher["problems"].append("%d of %d dispatcher runs left no report" % (args.runs - len(files), args.runs))
        problems += ["dispatcher: %s" % problem for problem in dispatcher["problems"]]
        manifest["dispatcher"] = {
            "command": "make -C stbl/metal/compute bench CKPT=<checkpoint> RUN=<n>",
            "note": "the dispatcher's kernels on real expert weights; a separate measurement from Phase 0",
            "runs": dispatcher_runs,
        }

    # What does not make a session incomplete but belongs beside its numbers.
    warnings = []
    hot = sorted({"%s run %d" % (r["configuration"], r["round"]) for r in session.runs
                  if any(r.get(key) not in (None, "nominal") for key in ("thermal_state_start", "thermal_state_end"))})
    if hot:
        warnings.append("the thermal state was not nominal in: %s" % ", ".join(hot))
    # The power source was read before every run and is read once more now, so a machine that was
    # unplugged on the way does not pass for one on AC power.
    manifest["host"]["power_source_end"] = power_source(tool(["pmset", "-g", "batt"]) or "")
    read = [("%s run %d" % (r["configuration"], r["round"]), r.get("power_source")) for r in session.runs]
    read += [("dispatcher run %d" % r["run"], r.get("power_source")) for r in dispatcher_runs]
    read.append(("the end of the session", manifest["host"]["power_source_end"]))
    on_battery = [name for name, source in read if source == "battery_power"]
    if on_battery and len(on_battery) < len(read):
        warnings.append("the machine was on battery power before: %s" % ", ".join(on_battery))
    elif on_battery:
        warnings.append("the machine ran on battery power")
    if manifest["host"]["power_mode"] == "low_power":
        warnings.append("the machine was in Low Power Mode")
    manifest["warnings"] = warnings

    if session.interrupted:
        problems.insert(0, "the session was interrupted")
    if rev["dirty"] is not False:
        problems.append("the checkout had local changes, so the revision does not name what ran")
    if args.smoke:
        status = "smoke"
    else:
        status = "complete" if not problems else "incomplete"
    manifest["status"] = status
    manifest["problems"] = problems
    manifest["finished_utc"] = stamp(utc_now())
    manifest["runs"] = session.runs
    manifest["files"] = {"summary": "summary.json", "report": "summary.md"}

    write_json(os.path.join(session.dir, "summary.json"), {
        "session": manifest["session"],
        "status": status,
        "configurations": {name: summary for name, summary in groups},
        "compared": {name: summary for name, summary in compare_groups},
        "dispatcher": dispatcher,
    })

    lines = ["# Phase 0 session %s" % manifest["session"], ""]
    lines.append("- Status: **%s**%s" % (status, "" if not problems else " (" + "; ".join(problems) + ")"))
    lines.append("- Revision: `%s`%s" % (rev["commit"], "" if rev["dirty"] is False else ", with local changes"))
    if device:
        lines.append("- Device: %s, %.0f GiB" % (device.get("gpu_name"), (device.get("ram_bytes") or 0) / float(1 << 30)))
    host = manifest["host"]
    lines.append("- OS: %s %s (%s), power source: %s, energy mode: %s"
                 % (host["os_name"], host["os_version"], host["os_build"], host["power_source"], host["power_mode"]))
    lines.append("- %d runs per configuration, %.0f s between runs, %s to %s"
                 % (args.runs, args.cooldown_s, manifest["started_utc"], manifest["finished_utc"]))
    for warning in warnings:
        lines.append("- Warning: %s" % warning)
    if args.ckpt:
        lines.append("- A checkpoint was given, so the dispatcher's kernels ran too.")
    if args.smoke:
        lines.append("- This is a trial of the tooling, not a measurement.")
    lines += ["", "## Configurations", ""]
    lines += phase0_report._table(["Name", "Arguments", "Purpose"],
                                  [["`%s`" % name, "`%s`" % " ".join(arguments), purpose] for name, purpose, arguments in configs])
    lines += ["", "## Runs, in the order they ran", ""]
    lines += phase0_report._table(
        ["#", "Configuration", "Status", "Seconds", "Thermal state, start to end"],
        [[str(r["sequence"]), "`%s` run %d" % (r["configuration"], r["round"]), r["status"], "%.0f" % r["duration_s"],
          "%s to %s" % (r.get("thermal_state_start"), r.get("thermal_state_end"))] for r in session.runs])
    lines += ["", "## Results", ""]
    lines.append(phase0_report.render_markdown(groups + compare_groups))
    if dispatcher is not None:
        lines += ["## Dispatcher kernels", "",
                  "A separate measurement: `make -C stbl/metal/compute bench` on real expert weights. "
                  "It does not qualify a kernel; that is the selection's job.", ""]
        lines.append(phase0_report.render_dispatcher_markdown(dispatcher))
    with open(os.path.join(session.dir, "summary.md"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines).rstrip("\n") + "\n")

    write_json(os.path.join(session.dir, "manifest.json"), manifest)
    print("Session %s: %s" % (manifest["session"], status))
    for problem in problems:
        print("  - %s" % problem)
    print("Summary: %s" % os.path.join(session.dir, "summary.md"))
    if args.smoke:
        return 0 if all(r["status"] == "ok" for r in session.runs) and not session.interrupted else 1
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
