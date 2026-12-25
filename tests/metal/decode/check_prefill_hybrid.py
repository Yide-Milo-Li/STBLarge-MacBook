"""Check a hybrid ABBA archive and an optional independent repeat without loading a model."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import capacity_model
import capacity_probe
import prefill_bf16 as bf16
from cache_policy import HYBRID_POLICIES, OTHER_SLOTS, m5_defaults, m5_pro_48g
import check_prefill_profile as profile
from check_prefill_profile import WINDOWS, require
from draft_experiment_analysis import count, digest, number
from prefill_arms import Once
import prefill_cases as cases
from prefill_evidence import Contaminated, Incomplete, clean, read
import prefill_hybrid as hybrid
from prefill_hybrid_abba import expected_launch, plan
from prefill_qualification import decode
import run_suite_session as suite


FILES = ("manifest.json", "attempts.json", "ids.json", "input.ids")
HOST = ("revision", "chip", "machine", "os", "memory_bytes", "python", "kernel", "page_size")
BOUNDARIES = ("prefill_seconds", "prefill_wall_seconds", "open_to_token_seconds", "through_decode_seconds")
MAX_NS = 2**63 - 1
# suite.measured rounds elapsed and quiet times to tenths, VM preflight to milliseconds.
CLOCK_TOLERANCE = .051
# Only host and build checks run outside the recorded waits and workers. They take seconds, not a minute.
IDLE_SECONDS = 60
# Clock synchronization can move the wall clock against the monotonic one. Allow this plus 0.1% of the interval.
WALL_SECONDS = 2
SYNTHETIC = ("synthetic", "simulated", "mock", "fixture", "fake")


def seal(out):
    return {name: suite.sha256_file(out / name) for name in FILES}


def same(left, right, reason):
    # Equality in Python alone would accept true for 1, including in recorded counters and job indices.
    require(suite.digest(left) == suite.digest(right), reason)


def reject_synthetic(value):
    """Refuse a simulation marker anywhere in native evidence, including fields that no other check reads."""
    if isinstance(value, dict):
        for key, item in value.items():
            require(not item or not any(word in key.lower() for word in SYNTHETIC),
                    f"synthetic marker {key} in native evidence")
            reject_synthetic(item)
    elif isinstance(value, list):
        for item in value:
            reject_synthetic(item)
    else:
        require(not isinstance(value, str) or value.strip().lower() not in SYNTHETIC,
                "synthetic label in native evidence")


def explain(exc):
    """Name the file or field without the local directory."""
    if isinstance(exc, OSError) and exc.strerror:
        return f"{exc.strerror}: {Path(exc.filename).name}" if isinstance(exc.filename, (str, Path)) else exc.strerror
    return f"missing field {exc}" if isinstance(exc, KeyError) else str(exc)


def manifest(out):
    if (out / "refused.json").exists():
        raise Contaminated("supervisor refused the session before launch")
    m = read(out / "manifest.json")
    clean(m, "manifest")
    source, model, config = m["input"], m["model"], m["config"]
    fixture = source["source"] == "fixture"
    require(set(config) == {"mode", "window", "capacity", "prefix", "pending", "context", "budget", "tails",
                            "mtp", "arm", "span_cap"} | bf16.fields(config).keys()
            and "trace" not in m, "unexpected capture settings")
    require(m["schema"] in HYBRID_POLICIES and re.fullmatch("[a-f0-9]{32}", m["session"]) and
            m["compiler"].strip() and count(m["readers"]) == 8 and m["timing_fields"] == list(cases.TIMING)
            and m["os_file_cache"] == "uncontrolled", "invalid ABBA manifest or build settings")
    profile.validate_build(m["build"], config["arm"])
    digest(m["build"]["tokenizer"])
    for name in ("vocab", "layers", "experts", "top_k", "slot_bytes", "main_weights", "mtp_weights"):
        count(model[name], 1, MAX_NS)
    require(model["top_k"] <= model["experts"] and model["slot_bytes"] % 4096 == 0, "invalid model")
    count(model["qsa_layers"], 0, model["layers"])
    count(model["exception_bytes"], 0, MAX_NS)
    if not fixture:
        reject_synthetic(m)
        # Match the production shape accepted by Qwen4's Metal loader without STBL_METAL_ANY_SHAPE.
        require((model["layers"], model["experts"], model["top_k"], model["vocab"]) == (40, 256, 8, 248320)
                and m["compiler"].strip() != "mock", "expected the production Qwen4 build")
        require(source["keys"] == cases.MIXES[source["source"]] and
                source["training_sha256"] == suite.sha256_lf(cases.TRAIN) and source["tokenizer_version"].strip()
                and source["revision"] == suite.load(cases.MODEL / "model.json")["revision"],
                "changed training mix or tokenizer revision")
    ids = read(out / "ids.json")
    raw = (out / "input.ids").read_bytes()
    words = raw.split()
    cycle = count(source["cycle"], 1)
    require(isinstance(ids, list) and count(source["count"], 1) == len(ids) and suite.digest(ids) == source["sha256"]
            and hashlib.sha256(raw).hexdigest() == source["file_sha256"] and all(w.isdigit() for w in words)
            and [int(w) for w in words] == ids and ids[cycle:] == ids[:max(0, len(ids) - cycle)],
            "invalid, changed or inconsistent input")
    expected = plan(ids, model, config, fixture)
    require(list(m["arms"]) == list(expected["arms"]), "changed parity arm order")
    same({k: m[k] for k in expected}, expected, "wrong arms, tails or job order")
    return m


def native_health(record, row):
    clean(record, "worker health")
    pre = record["vm_preflight"]
    clean(pre, "preflight")
    if (record["busy"] != [] or record["thermal_warning"] is not False or
            record["thermal_warning_at_end"] is not False or
            number(record["waited_for_quiet_seconds"]) + CLOCK_TOLERANCE < number(pre["waited_seconds"])):
        raise Contaminated("busy, thermal warning or missing preflight wait")
    for sample in [pre["end"], *record["memory"]]:
        clean(sample, "VM sample")
        if count(sample.get("pressure_level", 1)) != 1:
            raise Contaminated("VM pressure")
    try:
        sample = dict(parity=True) if row["arm"] == "parity" else dict(
            prefill=dict(pos=row["calls"][-1]["pos"], seconds=row["prefill_wall_seconds"]), first=row["first"])
        profile.health(record, sample)
    except (ValueError, suite.Refused) as exc:
        raise Contaminated(str(exc)) from exc


def counters(row, previous, draft=False):
    for key in ("before", "after", "delta"):
        require(set(row[key]) == {"main", "draft", "seconds"}, "unexpected counter fields")
    profile.counter_delta(row, cold=previous is None, draft=draft)
    if previous is not None:
        same(row["before"], previous, "gap between consecutive counter snapshots")
    # Prefill and decode both need this bound. Native decode also checks the combined host intervals.
    require(max(row["delta"]["seconds"]) <= row["seconds"] * (1 + 1e-6),
            "an engine clock exceeds its measured interval")
    for field, key in (("lookups", "main"), ("draft_lookups", "draft")):
        require(count(row[field], 0, MAX_NS) == sum(row["delta"][key]), "lookup total differs from counters")
    return row["after"]


def check_clock(row):
    calls = row["calls"]
    first, last = calls[0]["start"], calls[-1]["end"]
    previous = row["open_end"]
    for part in [*calls, row["first"], row["steady"]]:
        require(previous <= number(part["start"]) < number(part["end"]), "overlapping or reversed intervals")
        elapsed = part["end"] - part["start"]
        if "path" in part:
            require(part["seconds"] == elapsed, "wrong synchronous call time")
        else:
            # Only the two counter snapshots separate the loop from its outer interval.
            require(0 <= elapsed - part["seconds"] <= max(CLOCK_TOLERANCE, part["seconds"] / 100),
                    "decode time disagrees with its outer interval")
        previous = part["end"]
    gap = sum(b["start"] - a["end"] for a, b in zip(calls, calls[1:]))
    require(number(row["between_calls_seconds"]) == gap and (len(calls) == 1 or gap > 0) and
            number(row["prefill_seconds"]) == sum(c["seconds"] for c in calls) and
            number(row["prefill_wall_seconds"]) == last - first and
            number(row["open_to_token_seconds"]) == last - row["open_start"] and
            number(row["through_decode_seconds"]) == previous - first, "incorrect end-to-end or inter-call time")


class Session:
    """Validate each launch immediately during capture and repeat the same checks from disk offline."""

    def __init__(self, out):
        self.out = out
        self.m = m = manifest(out)
        self.identity = suite.digest(m)
        self.fixture = m["input"]["source"] == "fixture"
        self.n, self.model, self.config = m["input"]["count"], m["model"], m["config"]
        self.pids, self.measurements = set(), set()
        self.decode_windows = set()
        self.parity, self.routes, self.rows = {}, {}, []
        self.last = None
        self.opened = None
        if not self.fixture:
            self.match_host(m["host"])

    def match_host(self, host):
        clean(host, "host")
        if (host["power"] != "AC" or host["processes_listed"] is not True or host["thermal_warning"] is not False
                or host["local_changes"] is not False):
            raise Contaminated("need clean checkout, AC, visible processes and no thermal warning")
        count(host["memory_bytes"], 1, MAX_NS)
        count(host["page_size"], 1)
        require(re.fullmatch("[a-f0-9]{40}", host["revision"]) and all(
            host[k].strip() for k in ("chip", "machine", "os", "python", "kernel")), "missing host identity")
        same([host[k] for k in HOST], [self.m["host"][k] for k in HOST], "changed host or revision")

    def check_lifetime(self, attempt, row):
        """Place each worker inside its supervisor's interval on the monotonic clock that both processes read."""
        points = [(number(r[k]), count(r[ns], 1, MAX_NS)) for r, k, ns in (
            (attempt, "start", "started_ns"), (row, "start", "started_ns"),
            (row, "end", "finished_ns"), (attempt, "end", "finished_ns"))]
        begin, start, end, done = (clock for clock, _ in points)
        steps = [self.last, *points] if self.last else points
        idle = begin - steps[0][0]
        for (a, wall), (b, later) in zip(steps, steps[1:]):
            require(a < b, "out-of-order worker clocks")
            if self.fixture:
                continue  # A virtual machine can set its wall clock back during a fixture run.
            require(wall < later, "out-of-order wall clocks")
            # The monotonic clock can stop while the host sleeps.
            if abs((later - wall) / 1e9 - (b - a)) > WALL_SECONDS + (b - a) / 1000:
                raise Contaminated("the wall clock stepped or the host slept")
        self.last = points[-1]
        waited, ran = (number(attempt["health"][k]) for k in ("waited_for_quiet_seconds", "seconds"))
        last = row["open_end"] if row["arm"] == "parity" else row["steady"]["end"]
        require(start <= number(row["open_start"]) and number(last) <= end, "model clocks outside the worker")
        require(start - begin + CLOCK_TOLERANCE >= waited, "worker started before the recorded wait ended")
        require(end - start <= ran + CLOCK_TOLERANCE, "worker clocks exceed process lifetime")
        rest = done - begin - waited - ran
        require(rest + 2 * CLOCK_TOLERANCE >= 0, "attempt is shorter than its wait and process lifetime")
        if not self.fixture and max(idle, rest) > IDLE_SECONDS:
            raise Contaminated("unexplained pause in the ABBA sequence")

    def stable(self, key, value):
        same(self.routes.setdefault(key, value), value, f"changed spans, predictions or lookups for {key}")

    def check_open(self, row):
        bf16.match(self.config, row)
        mtp = row["mtp"]
        require(row["backend"] == ("simulated" if self.fixture else "metal") and
                count(row["slots_argument"]) == self.config["capacity"] and count(row["ready"]) == 0 and
                row["launch"] == expected_launch(self.config, mtp, self.fixture), "wrong backend or launch settings")
        slots = count(row["free"], 1)
        bounds = capacity_model.budget(self.model, mtp, False)
        require(bounds["minimum_slots"] <= slots < bounds["total_slots"], "unexpected initial cache")
        opened = row["opened"]
        require(opened, "no effective settings")
        capacity_probe.validate_prefill(opened, self.n, slots, 0)
        host = self.m["host"]
        if self.fixture:
            require(slots == 80, "wrong fixture capacity")
        elif m5_pro_48g(host):
            expected = m5_defaults(self.config["context"], HYBRID_POLICIES[self.m["schema"]])
            require((slots, opened["parallel_crc"]) == expected, "wrong M5 Pro slots or CRC")
        else:
            require(slots == OTHER_SLOTS, "wrong default slots for this device")
        self.opened = self.opened or opened
        same(self.opened, opened, "different cache settings")
        require(number(row["open_seconds"], positive=True) == number(row["open_end"]) - number(row["open_start"]),
                "wrong open interval")
        count(row["peak_rss_bytes"], 1, MAX_NS)

    def check_parity(self, row):
        mtp, output = row["mtp"], row["output"]
        arms = self.m["arms"]
        require(set(row["calls"]) == set(arms) and len(output["drafts"]) == 7 * mtp and len(output["steps"]) == 2
                and output["pos"] == self.n, "incomplete parity or continuation")
        for key in ("state", "confidence", "continued", "logits"):
            digest(output[key])
        require((output["confidence"] == hashlib.sha256(b"").hexdigest()) == (not mtp), "invalid draft confidence")
        for token in [output["token"], *output["drafts"]]:
            count(token, 0, self.model["vocab"] - 1)
        for token, logits in output["steps"]:
            count(token, 0, self.model["vocab"] - 1)
            digest(logits)
        first = next(k for k in arms if k.startswith("hybrid:"))
        same(row["fault"], dict(refused="token out of range", committed=arms[first][0]["positions"]),
             "missing failed-suffix recovery")
        passes = []
        for arm, pieces in arms.items():
            offset = 0
            calls = row["calls"][arm]
            for call, piece in zip(calls, pieces, strict=True):
                path, n = piece["path"], piece["positions"]
                env = hybrid.settings(self.config, mtp, path)
                stats = call["stats"]
                require(stats and stats["parallel_crc"] == self.opened["parallel_crc"], "missing spans or changed CRC")
                budget = self.config["budget"] if path == "layer" else 0
                capacity_probe.validate_prefill(stats, n, row["free"], budget, env)
                width = stats["span_capacity"] or capacity_probe.WIDTH
                spans = [min(width, n - i) for i in range(0, n, width)]
                token = count(call["token"], 0, self.model["vocab"] - 1)
                same(call, dict(**piece, pos=offset + n, offset=offset, settings=env, stats=stats, spans=spans,
                                token=token, logits=digest(call["logits"])), "wrong call slice, spans or flags")
                self.stable((mtp, path, offset, n), call)
                offset += n
            require(all(calls[-1][k] == output[k] for k in ("logits", "pos", "token")), "parity result changed")
            for restored in (False, True):
                passes.append(dict(arm=arm, restored=restored, calls=calls, state=output["state"] if restored else None,
                                   **{k: output[k] for k in ("drafts", "confidence", "steps", "continued")}))
        same(row["passes"], passes, "same-open live or restored evidence differs")
        self.parity[mtp] = row

    def check_cold(self, row):
        mtp, arm = row["mtp"], row["arm"]
        parity = self.parity[mtp]
        full = self.n + 2 * self.config["window"] == self.config["context"]
        require(row["setup"] == [] and row["context_refusal"] is full, "warm history or missing context check")
        previous = None
        for call, reference in zip(row["calls"], parity["calls"][arm], strict=True):
            same({k: call[k] for k in reference}, reference, "cold calls differ from same-open parity")
            previous = counters(call, previous)
            hybrid.check_lookups(call, self.model)
            self.stable((mtp, call["path"], call["offset"], call["positions"], "lookups"), call["lookups"])
        token = parity["output"]["token"]
        width, k = self.config["window"], self.model["layers"] * self.model["top_k"]
        for i, name in enumerate(WINDOWS, 1):
            window = row[name]
            previous = counters(window, previous, mtp)
            if not self.fixture:
                profile.validate_decode_clock(window)
            require(len(window["tokens"]) == width and window["tokens"][0] == token and
                    count(window["pos"]) == self.n + width * i, "discontinuous decode window")
            for t in [*window["tokens"], window["next"]]:
                count(t, 0, self.model["vocab"] - 1)
            if not mtp:
                require(window["lookups"] == width * k, "wrong single-step demand")
            else:
                # Each fixed proposal scores one top-k route. Each round retains 1..8 tokens,
                # so the last rounds can verify fewer than eight positions.
                rounds, remainder = divmod(window["draft_lookups"], 7 * self.model["top_k"])
                require(not remainder and (width + 7) // 8 <= rounds <= width, "invalid fixed draft count")
                maximum = sum(min(8, width - j) for j in range(rounds)) * k
                require(rounds * k <= window["lookups"] <= maximum, "invalid MTP verification lookups")
            token = window["next"]
            self.stable((mtp, name), [window[k] for k in ("tokens", "next", "lookups", "draft_lookups")])
        sequence = row["first"]["tokens"] + row["steady"]["tokens"]
        require(sequence[1:3] == [t for t, _ in parity["output"]["steps"]], "cold continuation differs from parity")
        check_clock(row)
        # Strip labels, absolute clocks, PID and RSS so a copied sample cannot become an independent repeat.
        samples = [*row["calls"], row["first"], row["steady"]]
        key = suite.digest([{k: part[k] for k in ("before", "after", "seconds")} for part in samples])
        require(key not in self.measurements, "duplicate timing worker")
        self.measurements.add(key)
        if not self.fixture:
            profile.record_decode_windows(row, self.decode_windows, f"worker {row['seq']}")
        self.rows.append(row)

    def accept(self, i, attempt):
        job = self.m["jobs"][i]
        if "refused" in attempt:
            raise Contaminated(f"worker {i} refused")
        if "health" not in attempt:
            raise Incomplete(f"missing worker {i} exit")
        health = attempt["health"]
        require(type(health["exit"]) is int and health["exit"] == 0, f"worker {i} failed, inspect its log")
        for ext in ("json", "log"):
            require(suite.sha256_file(self.out / f"{i:03}.{ext}") == attempt[ext], f"changed worker {i} {ext}")
        row = read(self.out / f"{i:03}.json")
        for data in (attempt, row):
            clean(data, f"worker {i}")
            if not self.fixture:
                reject_synthetic(data)
            same(data["job"], job, "wrong job or order")
            require(count(data["seq"]) == i and data["manifest"] == self.identity and "trace" not in data,
                    "wrong index, manifest or trace evidence")
        require(row["input"] == self.m["input"]["sha256"] and row["mtp"] is job["mtp"] and
                row["arm"] == job["arm"] and attempt["verified_build"] == suite.digest(self.m["build"]),
                "wrong worker input, arm, MTP mode or build")
        self.check_lifetime(attempt, row)
        require(count(row["pid"], 1) not in self.pids, "reused worker")
        self.pids.add(row["pid"])
        if not self.fixture:
            if count(attempt["busy_after"]):
                raise Contaminated("a competing process started during the worker")
            for side in ("host_before", "host_after"):
                self.match_host(attempt[side])
            native_health(health, row)
            same(row["prefetch"], dict(reads=0, early_hits=0, late_hits=0, cancelled=0), "unexpected prefetch")
        self.check_open(row)
        if row["arm"] == "parity":
            require(not set(WINDOWS).intersection(row), "mixed parity and timing")
            self.check_parity(row)
        else:
            require("passes" not in row and "output" not in row, "mixed timing and parity")
            self.check_cold(row)

    def verify(self):
        attempts = read(self.out / "attempts.json")
        require(len(attempts) <= len(self.m["jobs"]), "extra attempts")
        for i, attempt in enumerate(attempts):
            self.accept(i, attempt)
        if len(attempts) != len(self.m["jobs"]):
            raise Incomplete("partial ABBA sequence")
        self.start = attempts[0]["started_ns"]
        same(read(self.out / "complete.json"), seal(self.out), "changed session files")
        expected = {f"{i:03}.{ext}" for i in range(len(attempts)) for ext in ("log", "json")}
        # Finder writes .DS_Store into a directory it shows.
        require({p.name for p in self.out.iterdir()} - {".DS_Store"} == expected | set(FILES) | {"complete.json"},
                "missing or unexpected session artifacts")
        return self


def match(first, repeat):
    require(first.m["session"] != repeat.m["session"], "reused session")
    require(not first.measurements.intersection(repeat.measurements), "duplicate timing worker across sessions")
    require(first.decode_windows.isdisjoint(repeat.decode_windows), "duplicate decode window across sessions")
    require(first.last[1] < repeat.start, "overlapping or reversed sessions")
    for key in ("schema", "config", "input", "build", "compiler", "model", "jobs"):
        same(first.m[key], repeat.m[key], f"changed {key} between sessions")
    same([first.m["host"][k] for k in HOST], [repeat.m["host"][k] for k in HOST], "different repeat host")
    same(first.opened, repeat.opened, "changed effective settings")
    require(first.routes == repeat.routes, "different calls, lookups or decode between sessions")
    # The session images include the price measured at open. Only compare their digests within one open.
    for mtp, reference in first.parity.items():
        for key in ("steps", "drafts", "confidence"):
            same(reference["output"][key], repeat.parity[mtp]["output"][key], "changed continuation")


def sample(row):
    result = dict(seq=row["seq"], arm=row["job"]["side"], open_seconds=row["open_seconds"],
                  between_calls_seconds=row["between_calls_seconds"], peak_rss_bytes=row["peak_rss_bytes"],
                  **{key: row[key] for key in BOUNDARIES})

    def interval(part):
        return dict(seconds=part["seconds"], misses=part["delta"]["main"][1],
                    draft_misses=part["delta"]["draft"][1], lookups=part["lookups"],
                    draft_lookups=part["draft_lookups"])

    result["calls"] = [dict(interval(c), offset=c["offset"], positions=c["positions"], stats=c["stats"])
                       for c in row["calls"]]
    return dict(result, **{k: interval(row[k]) for k in WINDOWS})


def assess(rows, n, group):
    runs = list(map(sample, rows))
    comparisons, regressions = {}, []
    for label, batch in profile.timing_groups(runs):
        times = {k: [r[k] for r in batch] for k in BOUNDARIES}
        metrics = {k: profile.comparison(times[k], n, group["A"]) for k in BOUNDARIES[:2]}
        # Open and decode are outside the prefill throughput denominator.
        for key in BOUNDARIES[2:]:
            metrics[key] = profile.slowdown(times[key])
        for window in WINDOWS:
            metrics[window] = decode(batch, window)
            if metrics[window]["regression"]:
                regressions.append(f"{label} {window}")
        comparisons[label] = metrics
    return dict(group, runs=runs, comparisons=comparisons, decode_regressions=regressions)


def check(out, repeat=None, revision=None, library=None, input_sha256=None, require_timing=False):
    first = Session(out).verify()
    m = first.m
    require(not require_timing or not first.fixture, "simulated evidence cannot supply native timing")
    require(revision is None or revision == m["host"]["revision"], "wrong revision")
    require(library is None or library == m["build"]["library"], "wrong library")
    require(input_sha256 is None or input_sha256 == m["input"]["file_sha256"], "wrong input file")
    sessions = [first]
    if repeat is not None:
        other = Session(repeat).verify()
        match(first, other)
        sessions.append(other)
    groups = []
    for i in range(0, len(first.rows), 4):
        job = first.rows[i]["job"]
        group = {k: job[k] for k in ("mtp", "tail", "A", "B")}
        if not first.fixture:
            batch = [row for session in sessions for row in session.rows[i:i + 4]]
            group = assess(batch, first.n, group)
        groups.append(group)
    failed = any(g.get("decode_regressions") for g in groups)
    status = ("diagnostic" if first.fixture else "regression" if failed else
              "single" if repeat is None else "no_decode_regression_detected")
    return dict(status=status, profile_schema=m["schema"], groups=groups, skipped=m["skipped"],
                config=m["config"], input=m["input"],
                revision=m["host"]["revision"], library=m["build"]["library"], opened=first.opened,
                activation="unverified", os_file_cache=m["os_file_cache"], default_qualified=False,
                sessions=[dict(id=s.m["session"], manifest=s.identity, attempts=seal(s.out)["attempts.json"],
                               same_open=[dict(mtp=mtp, seq=row["seq"]) for mtp, row in s.parity.items()])
                          for s in sessions])


def report(out, **options):
    try:
        result = check(out, **options)
        suite.digest(result)
        return result
    except Contaminated as exc:
        status, reason = "contaminated", explain(exc)
    except (FileNotFoundError, Incomplete) as exc:
        status, reason = "incomplete", explain(exc)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError, RecursionError,
            suite.Refused) as exc:
        status, reason = "failed", explain(exc)
    return dict(status=status, reason=reason, groups=[], default_qualified=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--repeat", type=Path, action=Once)
    p.add_argument("--revision", action=Once)
    p.add_argument("--library", action=Once, help="expected ordinary library SHA-256")
    p.add_argument("--input-sha256", action=Once, help="expected SHA-256 of the exact original ID file")
    p.add_argument("--require-timing", action="store_true")
    result = report(**vars(p.parse_args()))
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["status"] not in ("diagnostic", "no_decode_regression_detected"):
        sys.exit(1)


if __name__ == "__main__":
    main()
