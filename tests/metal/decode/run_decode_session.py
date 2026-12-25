"""Phase 4.2.2: compares decoder settings in one session of whole decodes, and says which of them
may replace the baseline.

  run_decode_session.py run --command "DECODE K D Q --ckpt DIR --ids FILE --forced N --tokens N ..."
                            --mode NAME="OPTIONS" [--mode NAME="OPTIONS" ...] --window NAME:FROM:TO [...]
                            --work DIR --json OUT [--rounds 2] [--pause 20] [--quiet-seconds 600]
                            [--warm-seconds 60] [--busy REGEX] [--allow-busy] [--allow-battery]
  run_decode_session.py check OUT

--command is a run of tests/metal/decode/decode.cpp without the options this script adds
(--mode time, --digest, --window). Every mode is that command with its OPTIONS appended, for
example r4="--readers 4"; the first mode is the baseline. Every window is one of decode's
(--window NAME:FROM:TO): the positions a comparison is made over, such as the prompt and the
first 512 tokens from an empty cache, and the tokens after a warm-up.

Each round runs every mode once, each in its own process and so from an empty cache. The rounds
alternate their order (forward, reversed, forward, ...), so a drift of the machine falls on
every mode alike. Before a run the script waits until no other benchmark or test of this
repository runs (--busy, at most --quiet-seconds; then the session ends unless --allow-busy), and
it refuses to start on battery power. Where the processes cannot be listed it does not wait, and
the report gives them as unknown (null). While a run lasts, the system's memory counters are
sampled as run_decode_capacity.py samples them.

The verdict follows the Phase 4 plan: a setting replaces the baseline only for a repeatable gain
in the median token time that is larger than the session's run-to-run spread, with tails that
are no worse and the same tokens. In numbers, for one window:
  spread      the largest difference between two runs of one mode, over all modes
  repeatable  every run of the mode is faster at the median than every run of the baseline
  gain        mean of the baseline's medians minus mean of the mode's; it must exceed the spread
  tails       the mode's mean 95th and 99th percentile are not above the baseline's largest
  memory      after --warm-seconds no run of the mode or of the baseline compressed anything or
              swapped it out or in, and all three counters were read (on a host that has any)
A mode is "adopt" when it passes in at least one window and in no window is slower than the
baseline by more than the spread or worse in a tail; and when every run of the session wrote
the same digest, that is the same tokens and logits. Otherwise it is "keep baseline", with the
reasons. One session supports one comparison; its times do not compare with another session's.

`check` recomputes the verdicts of a report from its runs and compares. `run` never writes over
an existing report.

Exit status: 0 done, 1 a run failed, the machine was not quiet, or a check failed, 2 bad usage.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_decode_capacity import growth, output, sample  # noqa: E402

SCHEMA = "stbl-decode-session"
# Other work of this repository that uses the GPU, the memory or the SSD: every program below
# build/metal, the named ones wherever they lie, and the Python entry points and tests. Only what a
# process runs counts and not what its arguments name: an editor has stbl/run.py open, a shell or
# make starts this session, and two sessions that counted each other would both wait. A directory
# may hold a space, so a path ends only at an option or an assignment. The groups leave out the
# directories of this machine; busy() shows a process from there on.
_PATH = r"(?:(?! -)[^=])*?"
BUSY = "|".join((
    rf"^(?:{_PATH}/)?(build/metal/(?:[^\s/]+/)*\w+)(?: |$)",
    r"^\S*(/(?:decode|decode_mock|decode_fixture|replay|test_metal|test_dense|test_api|bench_moe_chain|phase0_bench|test_phase0_host|mem_hog))(?: |$)",
    rf"^(?:{_PATH}[Pp]ython[\d.]*(?: -\S+(?: \w+)?)* (?:{_PATH}/)?|\S*/)?"
    r"(stbl/(?:run|serve|cli)\.py|(?:scripts/)?bench_suite\.py|stblarge|tests/metal/\w+/(?!run_\w+_session)\w+\.py)(?: |$)"))
MEMORY_RULE = ("compressions", "swapouts", "swapins")  # the counters the verdict's memory rule needs
WINDOW_TIMES = ("wall", "gpu", "read_wait")
WINDOW_COUNTS = ("lookups", "hits", "prefetch_hits", "misses", "late_hits", "stalled_layers", "read_bytes", "prefetch_reads",
                 "wasted_prefetches", "cancelled_reads")


class Refused(Exception):
    pass


def parse_decode(text):
    """What a time-mode run of decode printed: its settings, its windows and its cache totals."""
    out = {"windows": {}, "passed": False}
    for line in text.splitlines():
        words = line.split()
        if line.startswith("decode open "):
            fields = dict(zip(words[2::2], words[3::2]))
            out["open"] = {"pair": fields["pair"], "capacity": int(fields["capacity"]), "readers": int(fields["readers"]),
                           "slot_crc": fields.get("slot_crc")}
        elif line.startswith("decode tokens "):
            # The predictions compared with the IDs after the prompt, and the first position that differs (-1: none).
            fields = dict(zip(words[1::2], words[2::2]))
            out["ids"] = {k: int(fields[k]) for k in ("compared", "agreed", "first_difference")}
        elif line.startswith("decode cache "):
            out["cache"] = {k: int(v) for k, v in zip(words[2::2], words[3::2])}
        elif line.startswith("decode window "):
            w = {"from": int(words[4]), "to": int(words[5])}
            for name in WINDOW_TIMES:
                at = words.index(name, 6)
                stats = {}
                for k, v in zip(words[at + 2::2], words[at + 3::2]):
                    if k not in ("median", "mean", "p95", "p99"):
                        break
                    stats[k] = float(v) / 1e3  # ms
                w[name + "_ms"] = stats
            at = words.index("lookups", 6)
            w.update({k: int(v) for k, v in zip(words[at::2], words[at + 1::2])})
            if set(WINDOW_COUNTS) - set(w):
                raise Refused("a window line without " + ", ".join(sorted(set(WINDOW_COUNTS) - set(w))))
            out["windows"][words[2]] = w
        elif line.startswith("PASS decode"):
            out["passed"] = True
    return out


def check_settings(command, options, actual):
    """A mode label cannot establish which CRC or cache the decoder used."""
    if not isinstance(command, list) or not all(isinstance(x, str) for x in command) or not isinstance(options, str):
        raise Refused("missing or invalid decoder command or mode options")
    try:
        args = [*command, *shlex.split(options)]
    except ValueError as exc:
        raise Refused(f"invalid mode options: {exc}") from exc
    for flag, field in (("--slot-crc", "slot_crc"), ("--capacity", "capacity"), ("--readers", "readers")):
        # decode parses options in order, so a per-mode setting overrides the common one.
        if flag not in args:
            continue
        pos = len(args) - args[::-1].index(flag)
        if pos == len(args):
            raise Refused(f"missing value for {flag}")
        expected = args[pos]
        observed = actual.get(field) if isinstance(actual, dict) else None
        if flag == "--slot-crc":
            matches = observed in ("parallel", "serial") and expected in ("measured", observed)
        else:
            matches = type(observed) is int and expected.isdecimal() and observed == int(expected)
        if not matches:
            raise Refused(f"{flag} requested {expected}, decoder reported {observed}")


def processes():
    """Every process as "PID COMMAND". Empty where they cannot be listed: a host without ps
    (Windows) or a sandbox that refuses it. -ww: COLUMNS would otherwise cut the lines."""
    return output(["ps", "-axwwo", "pid=,command="]).splitlines()


def busy(pattern):
    """The other measurements running now: the command line of each from the match, or the group
    in it, on."""
    own = os.getpid()
    found = []
    for line in processes():
        pid, _, command = line.strip().partition(" ")
        if not pid.isdigit() or int(pid) == own or "run_decode_session" in command:
            continue
        command = command.strip()
        match = re.search(pattern, command)
        if match:
            found.append(command[match.start(match.lastindex or 0):][:160])
    return found


def environment():
    battery = output(["pmset", "-g", "batt"])
    power = "AC" if "AC Power" in battery else "battery" if "Battery Power" in battery else "unknown"
    thermal = output(["pmset", "-g", "therm"])
    warning = None if not thermal else "No thermal warning level has been recorded" not in thermal
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except (AttributeError, OSError):
        load = None
    return {"power": power, "thermal_warning": warning, "load_average": load,
            "machine": output(["sysctl", "-n", "hw.model"]).strip() or None,
            "os": output(["sw_vers", "-productVersion"]).strip() or None,
            "revision": output(["git", "-C", HERE, "rev-parse", "HEAD"]).strip() or None,
            "processes_listed": bool(processes())}


def first_readings(samples):
    """Each counter from the first sample that has it. vm_stat can fail under pressure while sysctl
    still gives the swap in use, so a sample that is not empty may lack the counters of the rule."""
    out = {}
    for s in samples:
        out = {**s, **out}
    return out


def run_once(a, command, mode, options, round_index, order_index):
    digest = os.path.join(a.work, f"{mode}-{round_index}.digest")
    cmd = [*command, "--mode", "time", "--digest", digest, *[x for w in a.window for x in ("--window", w)], *shlex.split(options)]
    waited = time.monotonic()
    others = busy(a.busy)
    while others and time.monotonic() - waited < a.quiet_seconds:
        time.sleep(5.0)
        others = busy(a.busy)
    if others and not a.allow_busy:
        raise Refused(f"the machine is not quiet after {a.quiet_seconds} s: {others[0]}")
    before = environment()
    if before["power"] == "battery" and not a.allow_battery:
        raise Refused(f"the machine switched to battery power before round {round_index} ({mode})")
    start = time.monotonic()
    # Capture an initial sample before launching decode so fast runs still record start and end.
    samples = [(start, sample())]
    stop = threading.Event()

    def watch():
        while not stop.wait(5.0):
            samples.append((time.monotonic(), sample()))

    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        stop.set()
        watcher.join()
    samples.append((time.monotonic(), sample()))
    after_env = environment()
    power = "battery" if "battery" in (before["power"], after_env["power"]) else before["power"]
    if before["thermal_warning"] is True or after_env["thermal_warning"] is True:
        thermal_warning = True
    elif before["thermal_warning"] is False and after_env["thermal_warning"] is False:
        thermal_warning = False
    else:
        thermal_warning = before["thermal_warning"]
    # Require a pre-end sample at or after warm_seconds so short runs cannot compare end to end.
    early = [s for t, s in samples[:-1] if t - start < a.warm_seconds]
    reached = [s for t, s in samples[:-1] if t - start >= a.warm_seconds]
    # Where the warm-up's own sample lacks a counter, the next one that has it gives the least growth since.
    # The last sample has no substitute: an earlier one would leave the end of the run unmeasured.
    warm = first_readings(reached)
    after = growth(warm, samples[-1][1])
    # That growth is all of it only if the counter stood still since the last reading up to the warm-up.
    latest = first_readings(reached[:1] + early[::-1])
    measured = {k for k in after if latest.get(k) == warm[k]}
    # One counter that grew is an answer. That nothing grew takes every counter of the rule: without
    # them (not macOS, a failed reading, no pre-end warm-up sample) the question has none.
    if after.get("compressions") or after.get("swapouts"):
        fits = False
    else:
        fits = True if measured.issuperset(MEMORY_RULE) else None
    taken = [s for _, s in samples]
    report = {"mode": mode, "round": round_index, "order": order_index, "exit": done.returncode, "seconds": round(time.monotonic() - start, 1),
              "waited_for_quiet_seconds": round(start - waited, 1),
              "busy": others if others or before.get("processes_listed", True) else None, "load_average": before["load_average"],
              "thermal_warning": thermal_warning, "power": power, "warm_reached": bool(reached),
              "counters_seen": any(taken),
              "growth_whole_run": growth(first_readings(taken), first_readings(taken[::-1])), "growth_after_warm": after,
              "least_free_pages": min((s["free_pages"] for s in taken if "free_pages" in s), default=None),
              "most_swap_used_mb": max((s.get("swap_used_mb", 0.0) for s in taken), default=0.0), "fits": fits}
    if power == "battery" and not a.allow_battery:
        raise Refused(f"the machine switched to battery power during round {round_index} ({mode})")
    if done.returncode != 0:
        raise Refused(f"the {mode} run of round {round_index} failed: {(done.stderr or done.stdout).strip()[-400:]}")
    parsed = parse_decode(done.stdout)
    check_settings(command, options, parsed.get("open"))
    if not parsed["passed"] or set(parsed["windows"]) != {w.split(":")[0] for w in a.window}:
        raise Refused(f"the {mode} run of round {round_index} did not report its windows")
    with open(digest, "rb") as f:
        report["digest_sha256"] = hashlib.sha256(f.read()).hexdigest()
    report.update(open=parsed.get("open"), ids=parsed.get("ids"), cache=parsed.get("cache"), windows=parsed["windows"])
    return report


# ---- the verdict ----

def judge(report):
    """Per mode other than the baseline: its figures against the baseline's in every window, and
    whether it may replace it."""
    modes = [m["name"] for m in report["modes"]]
    runs = {name: [r for r in report["runs"] if r["mode"] == name] for name in modes}
    windows = list(report["runs"][0]["windows"])
    digests = {r["digest_sha256"] for r in report["runs"]}
    same_tokens = len(digests) == 1
    def p(name, window, stat):
        return [r["windows"][window]["wall_ms"][stat] for r in runs[name]]
    def counted(r):
        """Whether a run read any memory counter. A report without counters_seen shows it in its figures."""
        return r.get("counters_seen") or r.get("growth_whole_run") or r.get("least_free_pages") is not None or r.get("most_swap_used_mb")
    # The times alone decide only on a host without the counters. A run that read none of them is no
    # sign of one: macOS (the only system with a version from sw_vers) has them, as has a host where
    # another run of the session read one.
    has_counters = report.get("environment", {}).get("os") is not None or any(counted(r) for r in report["runs"])
    def pressure(name):
        """What the memory counters hold against the runs of a mode. Its times are then no
        measure of the setting, neither the mode's nor the baseline's."""
        unread = [r for r in runs[name] if r["fits"] is None and has_counters]
        return [what for what, found in (
            ("compressed or swapped out memory after its warm-up", any(r["fits"] is False for r in runs[name])),
            ("swapped memory in after its warm-up", any(r.get("growth_after_warm", {}).get("swapins") for r in runs[name])),
            ("ended before --warm-seconds, so memory pressure after warm-up was not measured", any(r.get("warm_reached") is False for r in unread)),
            ("has no memory counters after its warm-up", any(r.get("warm_reached") is not False for r in unread))) if found]

    thermal_warned = any(r.get("thermal_warning") is True for r in report["runs"])
    spread = {w: max(max(p(name, w, "median")) - min(p(name, w, "median")) for name in modes) for w in windows}
    base = modes[0]
    base_pressure = pressure(base)
    verdicts = []
    for name in modes[1:]:
        v = {"mode": name, "windows": {}, "reasons": []}
        mode_pressure = pressure(name)
        fits = not mode_pressure and not base_pressure
        passes = 0
        for w in windows:
            b, m = p(base, w, "median"), p(name, w, "median")
            gain = statistics.fmean(b) - statistics.fmean(m)
            tails = all(statistics.fmean(p(name, w, t)) <= max(p(base, w, t)) for t in ("p95", "p99"))
            ok = max(m) < min(b) and gain > spread[w] and tails and fits
            passes += ok
            v["windows"][w] = {"baseline_median_ms": b, "median_ms": m, "gain_ms": gain, "spread_ms": spread[w], "repeatable": max(m) < min(b),
                               "tails_no_worse": tails, "fits": fits, "passes": ok}
            if gain < -spread[w]:
                v["reasons"].append(f"slower than the baseline by more than the spread in the {w} window")
            if not tails:
                v["reasons"].append(f"a worse tail in the {w} window")
        v["reasons"] += [f"a run {what}" for what in mode_pressure] + [f"a run of the baseline {what}" for what in base_pressure]
        if thermal_warned:
            v["reasons"].append("a run recorded a thermal warning")
        if not passes:
            v["reasons"].append("no window with a repeatable gain above the spread")
        if not same_tokens:
            v["reasons"].append("the session's runs did not all give the same tokens")
        v["verdict"] = "keep baseline" if v["reasons"] else "adopt"
        verdicts.append(v)
    return {"same_tokens": same_tokens, "spread_ms": spread, "verdicts": verdicts}


def enough(modes, rounds, windows):
    if len(modes) < 2 or rounds < 2 or not windows:
        raise Refused("a session needs at least two modes, two rounds and one window")


def run(a):
    modes = []
    for spec in a.mode:
        name, eq, options = spec.partition("=")
        if not eq or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in [m["name"] for m in modes]:
            raise Refused(f"--mode takes NAME=OPTIONS with a name of its own, not {spec}")
        modes.append({"name": name, "options": options})
    enough(modes, a.rounds, a.window)
    if os.path.exists(a.json):
        raise Refused(f"{a.json} already holds a report")
    env = environment()
    # A request does not guarantee a grouped dispatch: singleton experts still use GEMV.
    # Null leaves the choice to the decoder, which groups by default on the M5 Pro.
    option = os.environ.get("STBL_METAL_F11_COLUMNS")
    env["f11_columns_requested"] = option == "1" if option else None
    option = os.environ.get("STBL_METAL_BF16_TILES")
    env["bf16_tiles_requested"] = option == "1" if option else None
    if env["power"] == "battery" and not a.allow_battery:
        raise Refused("the machine is on battery power")
    os.makedirs(a.work, exist_ok=True)
    if not env.get("processes_listed", True):
        print("the processes of this machine cannot be listed: another measurement would go unseen", flush=True)
    env["local_changes"] = (bool(output(["git", "-C", HERE, "--no-optional-locks", "status", "--porcelain", "--untracked-files=no"]).strip())
                            if env["revision"] else None)
    command = shlex.split(a.command)
    program, program_sha256 = shutil.which(command[0]), None
    if program:
        with open(program, "rb") as f:
            program_sha256 = hashlib.sha256(f.read()).hexdigest()
    # The command as given, without the directories of its files.
    report = {"schema": SCHEMA, "schema_version": 1, "environment": env,
              "command": [os.path.basename(x) if os.sep in x or "/" in x else x for x in command],
              "program_sha256": program_sha256,
              "modes": modes, "windows": a.window, "rounds": a.rounds, "warm_seconds": a.warm_seconds, "runs": []}
    order = 0
    try:
        for r in range(a.rounds):
            for m in (modes if r % 2 == 0 else modes[::-1]):
                if order:
                    time.sleep(a.pause)
                result = run_once(a, command, m["name"], m["options"], r, order)
                report["runs"].append(result)
                order += 1
                first = next(iter(result["windows"].values()))
                print(f"round {r} {m['name']}: {result['seconds']} s, first window median {first['wall_ms']['median']:.2f} ms", flush=True)
        report.update(judge(report))
    finally:
        if report["runs"]:  # a session that never started leaves its report's name free
            with open(a.json, "w", encoding="utf-8", newline="\n") as f:
                json.dump(report, f, indent=1)
                f.write("\n")
    for v in report["verdicts"]:
        gains = ", ".join(f"{w} {x['gain_ms']:+.2f} ms (spread {x['spread_ms']:.2f})" for w, x in v["windows"].items())
        print(f"{v['mode']}: {v['verdict']}; {gains}" + ("; " + "; ".join(v["reasons"]) if v["reasons"] else ""))


def close_enough(a, b, tol=1e-9):
    if type(a) is bool or type(b) is bool:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close_enough(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close_enough(x, y, tol) for x, y in zip(a, b))
    return a == b


def check(a):
    with open(a.report, encoding="utf-8") as f:
        report = json.load(f)
    if report.get("schema") != SCHEMA or report.get("schema_version") != 1:
        raise Refused("not a decode session report")
    modes = [m["name"] for m in report["modes"]]
    options = {m["name"]: m.get("options") for m in report["modes"]}
    enough(modes, report["rounds"], report["windows"])
    want = [(r, m) for r in range(report["rounds"]) for m in (modes if r % 2 == 0 else modes[::-1])]
    if [(r["round"], r["mode"]) for r in report["runs"]] != want or [r["order"] for r in report["runs"]] != list(range(len(want))):
        raise Refused("the runs are not every mode once a round in alternating order")
    for r in report["runs"]:
        if r["exit"] != 0 or set(r["windows"]) != {w.split(":")[0] for w in report["windows"]}:
            raise Refused(f"the {r['mode']} run of round {r['round']} is incomplete")
        check_settings(report.get("command"), options[r["mode"]], r.get("open"))
    derived = judge(report)
    for part, value in derived.items():
        if not close_enough(value, report.get(part)):
            raise Refused(f"the {part} are not what the runs give")
    print(f"{a.report}: {len(report['runs'])} runs, " + ", ".join(f"{v['mode']} {v['verdict']}" for v in report["verdicts"]))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("--command", required=True)
    r.add_argument("--mode", action="append", default=[])
    r.add_argument("--window", action="append", default=[])
    r.add_argument("--work", required=True)
    r.add_argument("--json", required=True)
    r.add_argument("--rounds", type=int, default=2)
    r.add_argument("--pause", type=float, default=20.0, help="seconds between two runs")
    r.add_argument("--quiet-seconds", type=float, default=600.0)
    r.add_argument("--warm-seconds", type=float, default=60.0)
    r.add_argument("--busy", default=BUSY)
    r.add_argument("--allow-busy", action="store_true")
    r.add_argument("--allow-battery", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("report")
    a = p.parse_args()
    try:
        (run if a.action == "run" else check)(a)
    except Refused as e:
        print(f"run_decode_session {a.action}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
