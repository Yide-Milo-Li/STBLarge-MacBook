"""Host test of run_decode_session.py against a stand-in for the decode tool: a script that
prints what decode prints in its time mode, with the times a plan gives it for each call.

Usage: test_decode_session.py --tmp DIR
"""
import argparse
import copy
import glob
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SCRIPT = os.path.join(HERE, "run_decode_session.py")
sys.path.insert(0, HERE)
import run_decode_session as session  # noqa: E402

failures = 0
checks = 0

# The stand-in. Its plan maps the value of --readers to one entry a call: the medians of the
# windows in ms, and optionally a 99th percentile, a digest, an exit status and windows to leave out.
FAKE = r'''
import json, os, sys
argv = sys.argv[1:]
value = lambda name: argv[argv.index(name) + 1]
plan = json.load(open(os.environ["FAKE_PLAN"]))
state_path = os.environ["FAKE_PLAN"] + ".calls"
calls = json.load(open(state_path)) if os.path.exists(state_path) else []
readers = value("--readers")
step = plan[readers][sum(1 for c in calls if c == readers)]
calls.append(readers)
json.dump(calls, open(state_path, "w"))
if step.get("exit"):
    sys.stderr.write("FAILED the stand-in was told to fail\n")
    sys.exit(step["exit"])
open(value("--digest"), "w").write(step.get("digest", "0 1 2 abc\n"))
assert value("--mode") == "time"
print(f"decode open pair gd layers 4 capacity 24 readers {readers} context 64 weights_bytes 1 work_bytes 2 state_bytes 3 open_s 0.5 slot_crc parallel mock")
print("decode tokens 40 forced 8 prompt 8 compared 32 agreed 30 first_difference 21 last_prediction 5")
print("decode cache lookups 640 hits 88 prefetch_hits 0 misses 552 stalled_layers 160 read_bytes 2414739456 evictions 528 peak_pinned 4 quarantined 0")
windows = [argv[i + 1] for i, x in enumerate(argv) if x == "--window"]
for w, median in zip(windows, step["medians"]):
    name, lo, hi = w.split(":")
    if name in step.get("leave_out", []):
        continue
    us = median * 1000
    p99 = step.get("p99", median + 30) * 1000
    print(f"decode window {name} positions {lo} {hi} wall us median {us} mean {us + 900} p95 {us + 9000} p99 {p99} gpu us median 29000 "
          f"mean 29500.5 read_wait us median 4200 mean 6100 p95 16000 p99 41000 lookups 320 hits 300 prefetch_hits 0 misses 20 late_hits 0 "
          f"stalled_layers 9 read_bytes 87490560 prefetch_reads 0 wasted_prefetches 0 cancelled_reads 0")
print("PASS decode: 40 positions timed")
'''


def expect(ok, what):
    global failures, checks
    checks += 1
    if not ok:
        failures += 1
        print(f"FAIL: {what}", file=sys.stderr)


def makefile_programs():
    """The program of every command the Metal Makefiles would run, from a dry run of each of their
    targets. None where there is no make."""
    if not shutil.which("make"):
        return None
    found = set()
    for path in sorted(glob.glob(os.path.join(REPO, "stbl", "metal", "*", "Makefile")) + glob.glob(os.path.join(REPO, "stbl", "metal", "*", "*.mk")) +
                       [os.path.join(REPO, "metal", "Makefile")]):
        with open(path, encoding="utf-8") as f:
            targets = sorted({t for line in re.findall(r"^\.PHONY:(.*)$", f.read().replace("\\\n", " "), re.M) for t in line.split()})
        for target in targets:
            text = subprocess.run(["make", "-n", "-C", os.path.dirname(path), "-f", os.path.basename(path), target, "CKPT=/ckpt", "IDS=/ids",
                                   "TRACE=/trace", "TRACES=a=/trace", "BENCH=/bench"], capture_output=True, text=True).stdout
            for command in re.split(r"[\n;|&]+|\b(?:do|then|exec|caffeinate(?: -\w+)*)\b", text.replace("\\\n", " ")):
                program = re.match(r'\s*(?:[A-Z_][A-Z_0-9]*=\S* +)*"?([^\s"]*/build/[^\s"]*\w)"?(?:\s|$)', command)
                if program:
                    found.add(program[1])
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tmp", required=True)
    tmp = p.parse_args().tmp
    os.makedirs(tmp, exist_ok=True)
    fake = os.path.join(tmp, "decode")  # named as the tool, in a directory the report must not name
    with open(fake, "w", encoding="utf-8") as f:
        f.write(FAKE)
    plan_path = os.path.join(tmp, "plan.json")

    def run(plan, modes, extra=(), name="report"):
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(plan, f)
        if os.path.exists(plan_path + ".calls"):
            os.remove(plan_path + ".calls")
        out = os.path.join(tmp, name + ".json")
        if os.path.exists(out):
            os.remove(out)
        cmd = [sys.executable, "-B", SCRIPT, "run", "--command", f'"{sys.executable}" "{fake}" k d q --ckpt "{tmp}/ckpt" --ids ids.txt',
               *[x for m in modes for x in ("--mode", m)], "--window", "cold:0:20", "--window", "steady:8:0", "--work", os.path.join(tmp, "work"),
               "--json", out, "--pause", "0", "--quiet-seconds", "0", "--warm-seconds", "0", "--busy", "(?!)", *extra]
        done = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "FAKE_PLAN": plan_path})
        report = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else None
        calls = json.load(open(plan_path + ".calls")) if os.path.exists(plan_path + ".calls") else []
        return done, report, calls

    def refused(done, fragment, what):
        expect(done.returncode == 1 and fragment in done.stderr, f"{what}: expected a refusal naming '{fragment}', got status "
               f"{done.returncode}: {done.stderr.strip()}")

    # Five modes, two rounds. Medians of the cold and the steady window, in ms.
    plan = {
        "8": [{"medians": [50.0, 45.0]}, {"medians": [50.6, 45.4]}],    # the baseline: 0.6 and 0.4 apart
        "4": [{"medians": [47.0, 42.0]}, {"medians": [47.2, 42.3]}],    # 3.2 and 3.05 faster, repeatably
        "12": [{"medians": [52.0, 47.0]}, {"medians": [52.5, 47.6]}],   # slower in both
        "6": [{"medians": [49.9, 44.9]}, {"medians": [50.3, 44.95]}],   # faster in the steady window by 0.275, below the spread
        "2": [{"medians": [46.0, 41.0], "p99": 200}, {"medians": [46.1, 41.1], "p99": 220}],  # faster, with a worse tail
    }
    modes = ["base=--readers 8", "fast=--readers 4", "slow=--readers 12", "edge=--readers 6", "tail=--readers 2"]
    with patch.dict(os.environ, STBL_METAL_F11_COLUMNS="1", STBL_METAL_BF16_TILES="0"):
        done, report, calls = run(plan, modes)
    expect(done.returncode == 0, f"the session failed: {done.stderr.strip()}")
    if done.returncode != 0:
        return 1
    expect(report["environment"]["f11_columns_requested"] is True, "record the requested F11 column path")
    expect(report["environment"]["bf16_tiles_requested"] is False, "record that the BF16 tiles were turned off")
    expect(calls == ["8", "4", "12", "6", "2", "2", "6", "12", "4", "8"], f"the rounds alternate their order: {calls}")
    expect([(r["mode"], r["round"], r["order"]) for r in report["runs"]][:6] ==
           [("base", 0, 0), ("fast", 0, 1), ("slow", 0, 2), ("edge", 0, 3), ("tail", 0, 4), ("tail", 1, 5)], "the runs are recorded in order")
    text = json.dumps(report)
    expect(tmp not in text and report["command"][1] == "decode" and report["command"][6] == "ckpt", "the report names no directory")
    with open(sys.executable, "rb") as f:  # the program of this command is the stand-in's interpreter
        expect(report["program_sha256"] == hashlib.sha256(f.read()).hexdigest() and "local_changes" in report["environment"], "what ran")
    first = report["runs"][0]
    expect(first["open"] == {"pair": "gd", "capacity": 24, "readers": 8, "slot_crc": "parallel"} and
           first["ids"] == {"compared": 32, "agreed": 30, "first_difference": 21} and first["cache"]["misses"] == 552 and
           first["windows"]["cold"]["from"] == 0 and first["windows"]["cold"]["to"] == 20 and first["windows"]["steady"]["to"] == 0, "a run's settings")
    w = first["windows"]["steady"]
    expect(w["wall_ms"] == {"median": 45.0, "mean": 45.9, "p95": 54.0, "p99": 75.0} and w["gpu_ms"] == {"median": 29.0, "mean": 29.5005} and
           w["read_wait_ms"] == {"median": 4.2, "mean": 6.1, "p95": 16.0, "p99": 41.0} and w["misses"] == 20 and w["read_bytes"] == 87490560 and
           w["cancelled_reads"] == 0, f"a window's figures: {w}")
    expect(report["same_tokens"] and abs(report["spread_ms"]["cold"] - 0.6) < 1e-9 and abs(report["spread_ms"]["steady"] - 0.6) < 1e-9,
           f"the spread is the largest of any mode's: {report['spread_ms']}")  # slow's steady runs are 0.6 apart
    v = {x["mode"]: x for x in report["verdicts"]}
    expect(list(v) == ["fast", "slow", "edge", "tail"], "a verdict for every mode but the baseline")
    expect(v["fast"]["verdict"] == "adopt" and not v["fast"]["reasons"] and abs(v["fast"]["windows"]["cold"]["gain_ms"] - 3.2) < 1e-9 and
           abs(v["fast"]["windows"]["steady"]["gain_ms"] - 3.05) < 1e-9 and v["fast"]["windows"]["steady"]["passes"], "the faster mode is adopted")
    # Slower by more than the spread and, with tails that follow the medians, worse in both tails, in both windows.
    expect(v["slow"]["verdict"] == "keep baseline" and len(v["slow"]["reasons"]) == 5 and
           "slower than the baseline by more than the spread in the cold window" in v["slow"]["reasons"] and
           "no window with a repeatable gain above the spread" in v["slow"]["reasons"], f"the slower mode: {v['slow']['reasons']}")
    expect(v["edge"]["verdict"] == "keep baseline" and v["edge"]["reasons"] == ["no window with a repeatable gain above the spread"] and
           v["edge"]["windows"]["steady"]["repeatable"] and not v["edge"]["windows"]["cold"]["repeatable"] and
           not v["edge"]["windows"]["steady"]["passes"], f"a gain below the spread: {v['edge']}")
    expect(v["tail"]["verdict"] == "keep baseline" and "a worse tail in the steady window" in v["tail"]["reasons"] and
           v["tail"]["windows"]["cold"]["repeatable"] and not v["tail"]["windows"]["cold"]["tails_no_worse"] and
           not v["tail"]["windows"]["cold"]["passes"] and not v["tail"]["windows"]["steady"]["passes"], f"a worse tail: {v['tail']['reasons']}")
    expect("fast: adopt" in done.stdout and "slow: keep baseline" in done.stdout, "the verdicts are printed")

    def check(value, name="tampered"):
        path = os.path.join(tmp, name + ".json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(value, f)
        return subprocess.run([sys.executable, "-B", SCRIPT, "check", path], capture_output=True, text=True)

    expect(check(report).returncode == 0, "the check of the session's own report")
    for field, flag, value in (("capacity", "--capacity", 25), ("readers", "--readers", 9),
                               ("slot_crc", "--slot-crc", "serial")):
        bad = copy.deepcopy(report)
        bad["modes"][0]["options"] += f" {flag} {value}"
        refused(check(bad), f"{flag} requested", f"a report with a mislabeled {field}")
    bad = copy.deepcopy(report)
    bad["command"] += ["--slot-crc", "serial"]
    for mode in bad["modes"]:
        mode["options"] += " --slot-crc parallel"
    expect(check(bad).returncode == 0, "per-mode CRC overrides the common option")
    bad = copy.deepcopy(report)
    bad["command"] += ["--slot-crc", "measured", "--capacity", "024"]
    expect(check(bad).returncode == 0, "measured CRC resolved to a concrete policy")
    bad["runs"][0]["open"]["slot_crc"] = "measured"
    refused(check(bad), "--slot-crc requested", "unresolved measured CRC policy")
    bad = copy.deepcopy(report)
    del bad["modes"][0]["options"]
    refused(check(bad), "mode options", "a mode without its options")
    refused(run(plan, ["base=--readers 8 --slot-crc serial", "other=--readers 4"], name="wrong-crc")[0],
            "--slot-crc requested", "a decoder that ignores the CRC setting")
    older = copy.deepcopy(report)
    del older["program_sha256"], older["environment"]["local_changes"], older["environment"]["processes_listed"]
    expect(check(older).returncode == 0, "the check of a report from before it named the program and the checkout's state")
    bad = copy.deepcopy(report)
    bad["runs"][1]["windows"]["steady"]["wall_ms"]["median"] = 46.0
    refused(check(bad), "are not what the runs give", "a median changed")
    bad = copy.deepcopy(report)
    bad["verdicts"][1]["verdict"] = "adopt"
    refused(check(bad), "verdicts are not what the runs give", "a verdict changed")
    bad = copy.deepcopy(report)
    bad["runs"][5], bad["runs"][6] = bad["runs"][6], bad["runs"][5]
    refused(check(bad), "alternating order", "two runs swapped")
    bad = copy.deepcopy(report)
    bad["runs"].pop()
    refused(check(bad), "alternating order", "a run dropped")
    bad = copy.deepcopy(report)
    del bad["runs"][3]["windows"]["cold"]
    refused(check(bad), "is incomplete", "a window dropped")
    bad = copy.deepcopy(report)
    bad["schema"] = "other"
    refused(check(bad), "not a decode session report", "another schema")
    bad = copy.deepcopy(report)
    bad.update(rounds=1, runs=bad["runs"][:5])
    bad.update(session.judge(bad))
    expect(bad["verdicts"][0]["verdict"] == "adopt", "one round has no spread, so its rule alone would adopt")
    refused(check(bad), "two rounds", "a report of one round")

    # A session under the name of a finished report is refused, and one that ran nothing leaves no report.
    kept = os.path.join(tmp, "kept.json")
    shutil.copyfile(os.path.join(tmp, "report.json"), kept)
    command = [sys.executable, "-B", SCRIPT, "run", "--command", f'"{sys.executable}" -c pass', "--mode", "a=", "--mode", "b=", "--window", "cold:0:20",
               "--work", os.path.join(tmp, "work"), "--pause", "0", "--busy", "(?!)", "--json"]
    refused(subprocess.run([*command, kept], capture_output=True, text=True), "already holds a report", "a report's name used again")
    with open(kept, encoding="utf-8") as f:
        expect(json.load(f) == report, "the finished report is as it was")
    never = os.path.join(tmp, "never.json")
    if os.path.exists(never):
        os.remove(never)
    expect(subprocess.run([*command, never], capture_output=True, text=True).returncode == 1 and not os.path.exists(never),
           "a session whose first run failed left a report")

    # One run with another digest: the tokens differ, and nothing is adopted.
    other = copy.deepcopy(plan)
    other["4"][1]["digest"] = "0 1 3 abd\n"
    with patch.dict(os.environ):
        os.environ.pop("STBL_METAL_F11_COLUMNS", None)
        os.environ.pop("STBL_METAL_BF16_TILES", None)
        done, report2, _ = run(other, modes[:2], name="digest")
    expect(report2["environment"]["f11_columns_requested"] is None, "an unset F11 option is not a request")
    expect(report2["environment"]["bf16_tiles_requested"] is None, "an unset tile option is not a request")
    expect(done.returncode == 0 and not report2["same_tokens"] and report2["verdicts"][0]["verdict"] == "keep baseline" and
           report2["verdicts"][0]["reasons"] == ["the session's runs did not all give the same tokens"] and
           report2["verdicts"][0]["windows"]["steady"]["passes"], "runs of different tokens")

    # A run that fails, and one that leaves a window out, end the session; what ran is kept.
    failing = copy.deepcopy(plan)
    failing["4"][0]["exit"] = 3
    done, partial, calls = run(failing, modes[:2], name="failing")
    refused(done, "the fast run of round 0 failed", "a failing run")
    expect(calls == ["8", "4"] and partial is not None and len(partial["runs"]) == 1 and "verdicts" not in partial, "the runs before a failure are kept")
    short = copy.deepcopy(plan)
    short["8"][1]["leave_out"] = ["steady"]
    done, _, calls = run(short, modes[:2], name="short")
    refused(done, "the base run of round 1 did not report its windows", "a run without a window")
    expect(len(calls) == 4, "the session ran up to the short run")

    # Three rounds: forward, reversed, forward.
    three = {"8": [{"medians": [50, 45]}] * 3, "4": [{"medians": [47, 42]}] * 3}
    done, report3, calls = run(three, modes[:2], extra=["--rounds", "3"], name="three")
    expect(done.returncode == 0 and calls == ["8", "4", "4", "8", "8", "4"], f"three rounds: {calls}")
    expect(report3["spread_ms"] == {"cold": 0.0, "steady": 0.0} and report3["verdicts"][0]["verdict"] == "adopt",
           "runs that repeat exactly have no spread, and any gain exceeds it")

    # Usage that is refused.
    refused(run(plan, modes[:1], name="usage")[0], "at least two modes", "one mode")
    refused(run(plan, modes[:2], extra=["--rounds", "1"], name="usage")[0], "at least two modes, two rounds", "one round")
    refused(run(plan, ["a=--readers 8", "a=--readers 4"], name="usage")[0], "--mode takes NAME=OPTIONS", "a name twice")
    refused(run(plan, ["a=--readers 8", "b c=--readers 4"], name="usage")[0], "--mode takes NAME=OPTIONS", "a name with a space")

    # A long directory can push the program beyond the report limit, and names this machine.
    early = "/bin/decode " + "a" * 180
    late = "/bin/" + "b" * 180 + "/decode --tokens 4"
    processes = f"0 {early}\n0 {late}\n{os.getpid()} /bin/decode\n0 /bin/replayd\n"
    with patch.object(session, "output", return_value=processes):
        matches = session.busy(session.BUSY)
        expect(matches == ["/decode " + "a" * 152, "/decode --tokens 4"], f"bounded process descriptions start at the program: {matches}")

    # Another measurement on the machine: the session waits, then ends, unless told to go on.
    # A host without ps (Windows) cannot see other processes, and the session then never waits.
    marker = "decode-session-test-sleeper-5d2e"
    sleeper = subprocess.Popen([sys.executable, "-c", "import sys, time; time.sleep(120)", marker])
    try:
        if session.busy(marker):
            done, _, calls = run(plan, modes[:2], extra=["--busy", marker], name="busy")
            refused(done, "the machine is not quiet after 0.0 s", "a busy machine")
            expect(calls == [], "nothing ran on a busy machine")
            done, report4, _ = run(plan, modes[:2], extra=["--busy", marker, "--allow-busy"], name="busy")
            expect(done.returncode == 0 and all(marker in " ".join(r["busy"]) for r in report4["runs"]), "a busy machine, allowed and recorded")
        else:
            print("no ps on this host: the busy-machine cases are skipped")
    finally:
        sleeper.kill()
        sleeper.wait()
    # The default pattern takes what a process of this repository runs, wherever its directories lie.
    for command in ("/Users/x/stbl/build/metal/decode/decode k d q --ckpt m", "/Users/x/My Projects/stbl/build/metal/decode/decode k d q",
                    "/tmp/x/decode_fixture k d q", "/tmp/c/stbl/build/metal/cache/replay", "./build/phase0_bench --out-dir runs",
                    "../../build/metal/compute/san/test_host", "python3 stbl/run.py out.npz", "python3 -B stbl/cli.py run m",
                    "/opt/a b/Python.app/Contents/MacOS/Python -X dev /Users/x/My Projects/r/stbl/serve.py m", "/x/bin/python3.15 /x/bin/stblarge run m",
                    "python3 -B scripts/bench_suite.py run out chat", "python3 -B ../../../tests/metal/decode/check_forward.py --lib l"):
        expect(re.search(session.BUSY, command), f"not seen as a measurement: {command}")
    # Not what an argument names, nor the processes that lead to this session or to one that waits as it does.
    for command in ("/usr/libexec/replayd", "/usr/bin/decoder --x", "vim stbl/run.py", "/usr/bin/vim /Users/x/r/stbl/run.py",
                    "emacs /Users/x/r/tests/metal/decode/decode.cpp", "/Applications/Some Editor.app/Contents/MacOS/Editor -n /Users/x/r/stbl/serve.py",
                    "/usr/libexec/clangd --compile-commands-dir=/x/stbl/build/metal/decode", "/bin/sh -c cd /x; python3 -B stbl/run.py a.npz",
                    "/bin/zsh /tmp/round.sh", "make -C stbl/metal/engine check2 SESSION=/x/stbl/build/metal/decode/s1",
                    "make check2 SESSION=/x/stbl/build/metal/decode/s1 CKPT=/m",
                    "python3 -B ../../../tests/metal/decode/run_suite_session.py run --out /x/stbl/build/metal/decode/s1",
                    "python3 -B tests/metal/decode/run_decode_session.py run --command /x/decode k d q"):
        expect(not re.search(session.BUSY, command), f"taken for a measurement: {command}")
    # What it shows of a process still matches, and names none of the machine's directories.
    shown = "0 /Users/x/r/stbl/build/metal/decode/decode k d q\n0 /x/bin/python3 -B /Users/x/r/stbl/run.py out.npz\n"
    with patch.object(session, "output", return_value=shown):
        found = session.busy(session.BUSY)
    expect(found == ["build/metal/decode/decode k d q", "stbl/run.py out.npz"] and all(re.search(session.BUSY, x) for x in found), f"what is shown: {found}")
    programs = makefile_programs()
    if programs is None:
        print("no make on this host: the Makefiles' programs are not compared with the busy pattern")
    else:
        names = {os.path.basename(x) for x in programs}
        expect(len(programs) > 40 and {"decode", "replay", "phase0_bench", "phase2_bench_throughput", "phase3_bench", "test_sublayer"} <= names,
               f"the Makefiles' programs were not read: {sorted(programs)}")
        unseen = sorted(x for x in programs if not re.search(session.BUSY, x + " --option"))
        expect(not unseen, f"add to BUSY what the Makefiles run: {unseen}")
    for path in glob.glob(os.path.join(REPO, "tests", "metal", "*", "*.py")):
        name = "/".join(path.split(os.sep)[-4:])
        expect(bool(re.search(session.BUSY, "python3 -B " + name)) != bool(re.search(r"/run_\w+_session\.py$", name)), f"the busy pattern and {name}")

    # COLUMNS does not cut a process's line, and a list that cannot be read is unknown and not quiet.
    if session.processes():
        with patch.dict(os.environ, COLUMNS="40"):
            sleeper = subprocess.Popen([sys.executable, "-c", "import sys, time; time.sleep(120)", "x" * 80, marker])
            try:
                expect(session.busy(marker), "a narrow COLUMNS hid a process")
            finally:
                sleeper.kill()
                sleeper.wait()
    with patch.object(session, "output", return_value=""):
        expect(session.environment()["processes_listed"] is False, "a process list that cannot be read")
    with patch.object(session, "output", side_effect=" ".join):  # what was asked, as the answer
        expect(session.environment()["revision"] == f"git -C {HERE} rev-parse HEAD", "the revision is this script's checkout's, wherever it is started")

    # Regression: check() tolerates tiny float drift while still catching tampered figures.
    tiny = copy.deepcopy(report)
    tiny["verdicts"][0]["windows"]["cold"]["gain_ms"] += 1e-12
    expect(check(tiny).returncode == 0, "tiny float drift in derived gain_ms passes check()")

    # The verdict's rules on their own: memory that was compressed, and a mode slower in one window only.
    def synthetic(base, mode, fits=True, extra_mode=None, extra_all=None):
        def runs(name, medians):
            out = []
            for i, pair in enumerate(medians):
                r = {"mode": name, "round": i, "digest_sha256": "d", "fits": fits if name == "m" else True,
                     "windows": {w: {"wall_ms": {"median": x, "p95": 60, "p99": 80}} for w, x in zip(("cold", "steady"), pair)}}
                if extra_mode and name == "m":
                    r.update(extra_mode)
                if extra_all:
                    r.update(extra_all)
                out.append(r)
            return out
        return {"modes": [{"name": "b"}, {"name": "m"}], "runs": runs("b", base) + runs("m", mode)}

    j = session.judge(synthetic([(50, 45), (50.5, 45.5)], [(47, 42), (47.2, 42.2)], fits=False))["verdicts"][0]
    expect(j["verdict"] == "keep baseline" and "a run compressed or swapped out memory after its warm-up" in j["reasons"] and
           not j["windows"]["steady"]["passes"], f"a mode that does not fit: {j['reasons']}")
    j = session.judge(synthetic([(50, 45), (50.5, 45.5)], [(47, 42), (47.2, 42.2)], fits=None,
                                extra_mode={"warm_reached": False, "growth_whole_run": {"compressions": 5, "swapouts": 1}}))["verdicts"][0]
    expect(j["verdict"] == "keep baseline" and not j["windows"]["steady"]["passes"] and
           "a run ended before --warm-seconds, so memory pressure after warm-up was not measured" in j["reasons"],
           f"unreached warm-up with macOS counters blocks adopt: {j['reasons']}")
    faster = ([(50, 45), (50.5, 45.5)], [(47, 42), (47.2, 42.2)])
    j = session.judge(synthetic(*faster, extra_mode={"growth_after_warm": {"compressions": 0, "swapouts": 0, "swapins": 186}}))["verdicts"][0]
    expect(j["verdict"] == "keep baseline" and j["reasons"][0] == "a run swapped memory in after its warm-up" and
           not j["windows"]["steady"]["passes"], f"a mode that was swapped in: {j['reasons']}")
    base_pressed = synthetic(*faster)
    base_pressed["runs"][1]["fits"] = False
    j = session.judge(base_pressed)["verdicts"][0]
    expect(j["verdict"] == "keep baseline" and j["reasons"][0] == "a run of the baseline compressed or swapped out memory after its warm-up" and
           not j["windows"]["steady"]["passes"], f"a baseline that does not fit makes no mode faster: {j['reasons']}")
    j = session.judge(synthetic(*faster, fits=None, extra_mode={"warm_reached": True, "growth_after_warm": {},
                                                                "growth_whole_run": {"compressions": 9000, "swapouts": 100}}))["verdicts"][0]
    expect(j["verdict"] == "keep baseline" and j["reasons"][0] == "a run has no memory counters after its warm-up", f"a missing sample: {j['reasons']}")
    j = session.judge(synthetic([(50, 45), (50.5, 45.5)], [(47, 42), (47.2, 42.2)], extra_all={"thermal_warning": True}))["verdicts"][0]
    expect(j["verdict"] == "keep baseline" and "a run recorded a thermal warning" in j["reasons"],
           f"thermal warning blocks adopt: {j['reasons']}")
    # What a run on a host without the counters records. A report from before counters_seen tells a failed
    # last reading from such a host by its other figures.
    none = {"fits": None, "warm_reached": True, "growth_whole_run": {}, "growth_after_warm": {}, "least_free_pages": None, "most_swap_used_mb": 0.0}
    for what, read, verdict in (("a host without memory counters decides on the times", {}, "adopt"),
                                ("an older report whose free pages were read", {"least_free_pages": 9000}, "keep baseline"),
                                ("an older report whose swap was read", {"most_swap_used_mb": 868.81}, "keep baseline")):
        j = session.judge(synthetic(*faster, extra_all={**none, **read}))["verdicts"][0]
        expect(j["verdict"] == verdict, f"{what}: {j['reasons']}")
    unread = synthetic(*faster, extra_all=none)
    unread["environment"] = {"os": "27.3"}
    expect(session.judge(unread)["verdicts"][0]["verdict"] == "keep baseline", "macOS has the counters even if no run could read one")
    j = session.judge(synthetic([(50, 45), (50.5, 45.5)], [(53, 42), (53.2, 42.2)]))["verdicts"][0]
    expect(j["verdict"] == "keep baseline" and j["windows"]["steady"]["passes"] and
           j["reasons"] == ["slower than the baseline by more than the spread in the cold window"], f"faster warm, slower cold: {j['reasons']}")
    j = session.judge(synthetic([(50, 45), (50.5, 45.5)], [(50.3, 42), (50.4, 42.2)]))["verdicts"][0]
    expect(j["verdict"] == "adopt" and not j["windows"]["cold"]["passes"], "a gain in one window and no loss in the other is adopted")
    j = session.judge(synthetic([(50, 45), (50.5, 45.5)], [(50, 44.4), (50.2, 45.1)]))["verdicts"][0]
    expect(j["verdict"] == "keep baseline" and not j["windows"]["steady"]["repeatable"], "a gain that one run does not show")
    # Three rounds: the means are 2.67 apart and no mode's runs more than 2, yet one run of the mode
    # is no faster than the baseline's best. (With two rounds a gain above the spread is always repeatable.)
    j = session.judge(synthetic([(50, 10), (50, 12), (50, 12)], [(50, 8), (50, 8), (50, 10)]))["verdicts"][0]
    w = j["windows"]["steady"]
    expect(abs(w["gain_ms"] - 8 / 3) < 1e-9 and w["spread_ms"] == 2 and not w["repeatable"] and not w["passes"] and
           j["verdict"] == "keep baseline", f"a gain above the spread that one run does not show: {w}")

    # Battery power: refused before anything runs, unless allowed; then the report says so.
    def battery():
        return {"power": "battery", "thermal_warning": False, "load_average": None, "machine": None, "os": None, "revision": None}

    real_environment, real_run_once = session.environment, session.run_once
    session.environment = battery
    args = argparse.Namespace(mode=["a=--readers 8", "b=--readers 4"], rounds=2, window=["cold:0:20"], allow_battery=False, work=tmp,
                              command="decode k d q", json=os.path.join(tmp, "battery.json"), pause=0.0, warm_seconds=60.0)
    if os.path.exists(args.json):
        os.remove(args.json)
    try:
        try:
            session.run(args)
            expect(False, "a session on battery power ran")
        except session.Refused as e:
            expect("battery" in str(e) and not os.path.exists(args.json), "a session on battery power")
        ran = []

        def stub(a, command, mode, options, round_index, order_index):
            ran.append(mode)
            return {"mode": mode, "round": round_index, "order": order_index, "exit": 0, "seconds": 1.0, "fits": None, "digest_sha256": "d",
                    "windows": {"cold": {"wall_ms": {"median": 45.0 if mode == "a" else 42.0, "p95": 60, "p99": 80}}}}

        session.run_once = stub
        args.allow_battery = True
        session.run(args)
        with open(args.json, encoding="utf-8") as f:
            allowed = json.load(f)
        expect(ran == ["a", "b", "b", "a"] and allowed["environment"]["power"] == "battery" and allowed["verdicts"][0]["verdict"] == "adopt",
               "a session on battery power, allowed and recorded")

        # Regression: mid-session switch to battery refuses unless allowed; fast runs leave fits=None.
        real_sample, real_busy = session.sample, session.busy
        session.run_once = real_run_once
        session.busy = lambda pattern: []
        env_seq = iter([
            {"power": "AC", "thermal_warning": False, "load_average": None, "machine": None, "os": None, "revision": None},
            {"power": "battery", "thermal_warning": False, "load_average": None, "machine": None, "os": None, "revision": None},
        ])
        session.environment = lambda: next(env_seq)
        sample_seq = iter([
            {"pageouts": 0, "swapouts": 0, "compressions": 0, "decompressions": 0, "swapins": 0},
            {"pageouts": 0, "swapouts": 1, "compressions": 4, "decompressions": 0, "swapins": 0},
        ])
        session.sample = lambda: next(sample_seq)
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump({"8": [{"medians": [50.0, 45.0]}]}, f)
        if os.path.exists(plan_path + ".calls"):
            os.remove(plan_path + ".calls")
        once_args = argparse.Namespace(work=os.path.join(tmp, "work"), window=["cold:0:20", "steady:8:0"], busy="none",
                                       quiet_seconds=0.0, allow_busy=True, allow_battery=False, warm_seconds=60.0)
        old_plan = os.environ.get("FAKE_PLAN")
        os.environ["FAKE_PLAN"] = plan_path
        try:
            try:
                session.run_once(once_args, [sys.executable, fake, "k", "d", "q"], "base", "--readers 8", 0, 0)
                expect(False, "mid-session battery switch was not refused")
            except session.Refused as e:
                expect("switched to battery power during" in str(e), f"mid-session battery refusal: {e}")

            env_seq = iter([
                {"power": "AC", "thermal_warning": False, "load_average": None, "machine": None, "os": None, "revision": None},
                {"power": "AC", "thermal_warning": True, "load_average": None, "machine": None, "os": None, "revision": None},
            ])
            sample_seq = iter([
                {"pageouts": 0, "swapouts": 0, "compressions": 0, "decompressions": 0, "swapins": 0},
                {"pageouts": 0, "swapouts": 1, "compressions": 4, "decompressions": 0, "swapins": 0},
            ])
            if os.path.exists(plan_path + ".calls"):
                os.remove(plan_path + ".calls")
            once_report = session.run_once(once_args, [sys.executable, fake, "k", "d", "q"], "base", "--readers 8", 0, 0)
            expect(once_report["warm_reached"] is False and once_report["fits"] is None and once_report["thermal_warning"] is True,
                   f"run_once warm_reached/thermal tracking: {once_report}")
            expect(once_report["busy"] == [], "a quiet machine")

            # vm_stat fails, on a machine whose processes cannot be listed. The watcher samples at once here.
            class Prompt(threading.Event):
                left = 0

                def wait(self, timeout=None):
                    if not self.left:
                        return super().wait(timeout)
                    self.left -= 1
                    return False

            def sampled(taken, warm_seconds=0):
                """The report of a run with these samples, one a second. The first is taken at 0 s."""
                env = {"power": "AC", "thermal_warning": False, "load_average": None, "processes_listed": False}
                Prompt.left = len(taken) - 2  # all but the first and the last are the watcher's
                once_args.warm_seconds = warm_seconds
                if os.path.exists(plan_path + ".calls"):
                    os.remove(plan_path + ".calls")
                with patch.object(session, "threading", SimpleNamespace(Event=Prompt, Thread=threading.Thread)), \
                        patch.object(session, "time", SimpleNamespace(monotonic=itertools.count().__next__)), \
                        patch.object(session, "environment", return_value=env), patch.object(session, "sample", side_effect=taken):
                    return session.run_once(once_args, [sys.executable, fake, "k", "d", "q"], "base", "--readers 8", 0, 0)

            zero = {"pageouts": 0, "swapouts": 0, "compressions": 0, "decompressions": 0, "swapins": 0, "swap_used_mb": 0.0}
            some, more = {**zero, "compressions": 5000}, {**zero, "compressions": 9000}
            # sysctl answers where vm_stat fails: a sample that is not empty and has no counter of the memory rule.
            swap_only = {"swap_used_mb": 0.0}
            def without(name):
                return {k: v for k, v in zero.items() if k != name}

            for what, taken, warm_seconds, fits, compressed in (
                    ("complete", [zero] * 3, 0, True, 0),
                    ("empty first", [{}, some, more], 0, False, 4000),
                    ("empty last", [zero, more, {}], 0, None, 9000),
                    ("swap-only first", [swap_only, some, more], 0, False, 4000),
                    ("swap-only first, unknown before the next", [swap_only, some, some], 0, None, 0),
                    ("swap-only before the warm-up", [swap_only, some, some], 1, True, 0),
                    ("swap-only last", [zero, more, swap_only], 0, None, 9000),
                    ("last without swapins", [zero, zero, without("swapins")], 0, None, 0),
                    ("last without swapouts", [zero, zero, without("swapouts")], 0, None, 0),
                    ("last without compressions", [zero, zero, without("compressions")], 0, None, 0),
                    # The warm-up's sample is the second. Compression between the readings around it can lie on either side.
                    ("swap-only warm-up, still around it", [some, swap_only, some, some], 1, True, 0),
                    ("swap-only warm-up, grown around it", [zero, swap_only, some, some], 1, None, 5000),
                    ("empty warm-up, grown around it", [zero, {}, some, some], 1, None, 5000),
                    ("swap-only warm-up, grown later", [zero, swap_only, some, more], 1, False, 9000),
                    # A partial warm-up sample gives the counters it has, here compressions, and leaves swapins open.
                    ("warm-up without swapins, grown later", [zero, without("swapins"), some, some], 1, False, 5000),
                    ("warm-up without swapins, swapped in around it", [zero, without("swapins"), *[{**zero, "swapins": 3}] * 2], 1, None, 0)):
                once_report = sampled(taken, warm_seconds)
                expect(once_report["warm_reached"] and once_report.get("counters_seen") is True and once_report["fits"] is fits and
                       once_report["growth_whole_run"].get("compressions") == compressed, f"{what} samples: {once_report}")
            expect(once_report["busy"] is None, "processes that cannot be listed are unknown, not quiet")

            # The verdict on such runs, with times that alone would adopt the mode.
            quiet, failed_end, blind, absent = [zero] * 3, [zero, more, swap_only], [swap_only] * 3, [{}] * 3
            lacks = "has no memory counters after its warm-up"
            for what, base, mode, reasons in (
                    ("complete counters", quiet, quiet, []),
                    ("a host without counters", absent, absent, []),
                    ("the mode's last sample", quiet, failed_end, ["a run " + lacks]),
                    ("the baseline's last sample", failed_end, quiet, ["a run of the baseline " + lacks]),
                    ("the mode's last swapins", quiet, [zero, zero, without("swapins")], ["a run " + lacks]),
                    ("the mode's first sample, compressed by the next", quiet, [swap_only, some, some], ["a run " + lacks]),
                    ("every sample of the mode", quiet, blind, ["a run " + lacks]),
                    ("every sample of the session", blind, blind, ["a run " + lacks, "a run of the baseline " + lacks]),
                    ("the mode without any counter", quiet, absent, ["a run " + lacks]),
                    ("the baseline without any counter", absent, quiet, ["a run of the baseline " + lacks])):
                measured = synthetic(*faster)
                memory = {"b": sampled(base), "m": sampled(mode)}
                for r in measured["runs"]:
                    r.update({k: v for k, v in memory[r["mode"]].items() if k not in ("mode", "round", "digest_sha256", "windows")})
                j = session.judge(measured)["verdicts"][0]
                expect(j["reasons"] == (reasons + ["no window with a repeatable gain above the spread"] if reasons else []) and
                       j["verdict"] == ("keep baseline" if reasons else "adopt"), f"counters missing in {what}: {j['verdict']}, {j['reasons']}")
        finally:
            if old_plan is None:
                os.environ.pop("FAKE_PLAN", None)
            else:
                os.environ["FAKE_PLAN"] = old_plan
        session.sample, session.busy = real_sample, real_busy
    finally:
        session.environment, session.run_once = real_environment, real_run_once

    # A line as the decoder's stand-in for the dispatcher printed it.
    parsed = session.parse_decode(
        "decode window cold positions 0 20 wall us median 1.73082e+06 mean 1.84286e+06 p95 3.14278e+06 p99 3.14278e+06 gpu us median 163 "
        "mean 162.95 read_wait us median 66843.3 mean 67096.4 p95 86141.3 p99 86141.3 lookups 320 hits 41 prefetch_hits 0 misses 279 "
        "late_hits 0 stalled_layers 80 read_bytes 1220493312 prefetch_reads 0 wasted_prefetches 0 cancelled_reads 0\nPASS decode: 40 positions timed\n")
    c = parsed["windows"]["cold"]
    expect(parsed["passed"] and abs(c["wall_ms"]["median"] - 1730.82) < 1e-9 and abs(c["read_wait_ms"]["p99"] - 86.1413) < 1e-9 and
           list(c["gpu_ms"]) == ["median", "mean"] and abs(c["gpu_ms"]["mean"] - 0.16295) < 1e-12 and c["lookups"] == 320 and
           c["stalled_layers"] == 80 and
           c["read_bytes"] == 1220493312, f"a real window line: {c}")
    try:
        session.parse_decode("decode window cold positions 0 20 wall us median 1 gpu us median 1 read_wait us median 1 lookups 3 hits 3\n")
        expect(False, "a window line without its counts was taken")
    except session.Refused as e:
        expect("without" in str(e), "a window line without its counts")

    if failures:
        print(f"{failures} of {checks} checks failed", file=sys.stderr)
        return 1
    print(f"decode session tests passed ({checks} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
