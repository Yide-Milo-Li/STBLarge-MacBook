"""Inspect the first and steady 128 retained decode tokens in raw Qwen4 prefill profiles."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

from capacity_probe import WIDTH
import check_prefill_profile as profile
from check_prefill_profile import WINDOWS, require
from draft_experiment_analysis import count, number
from prefill_arms import Once, switches
import prefill_cases as cases
import prefill_evidence as evidence
import run_suite_session as suite


SCHEMA = "stbl-metal-prefill-decode-diagnostics-1"
RETAINED = 128
SLOTS = ("expert_read", "router", "row_wait", "compute", "head")
LIMITS = [
    "Observations only. Reads and GPU work can overlap these host intervals. Do not add them or infer a cause.",
    "Expert read is exposed wait. Router includes lookup. Compute includes encoding and batch wall time.",
    "No isolated GPU or draft times and no bandwidth measurement. OS file cache state was uncontrolled.",
    "Chunked prefill leaves its last tile to fold, and flush with MTP on, in the first window. "
    "Against chunked, that can understate a first-window slowdown.",
    "Capture hashes check consistency. They cannot authenticate the source or time between sessions.",
]


def check_origin(record):
    require(not any(record.get(k) for k in ("synthetic", "mock", "simulated", "fixture")) and
            record.get("backend", "metal") == "metal", "synthetic or mixed evidence")


def measurement(window):
    """Identify the counters of a window without its wall time or cumulative snapshots."""
    delta = window["delta"]
    # The slots sum nanosecond clock readings. Rounding absorbs the last bits lost when a copy is rebased.
    return suite.digest([delta["main"], delta["draft"], [round(t, 9) for t in delta["seconds"]]])


def workers(directory, identity, role, seen):
    """Bind the raw counters omitted from check_prefill_profile.summarize to the verified attempts."""
    manifest = evidence.read(directory / "manifest.json")
    attempts = evidence.read(directory / "attempts.json")
    require(suite.digest(manifest) == identity["manifest_sha256"] and
            suite.digest(attempts) == identity["attempts_sha256"], "session changed during analysis")
    check_origin(manifest)
    for field in ("host", "plan", "source", "build", "model"):
        check_origin(manifest[field])
    for version in (manifest["compiler"], manifest["source"]["tokenizer_version"]):
        require(version.strip().lower() not in ("", "test", "mock", "synthetic", "simulated", "fixture"),
                "synthetic build or tokenizer")
    for i, attempt in enumerate(attempts):
        raw = (directory / f"{i:03}.json").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == attempt["json"], f"worker {i} changed during analysis")
        row = json.loads(raw, object_pairs_hook=evidence.unique_fields)
        health = attempt["health"]
        for record in (attempt, health, row):
            check_origin(record)
        job = manifest["jobs"][i]
        for record in (attempt, row):
            require(count(record["seq"]) == i and suite.digest(record["job"]) == suite.digest(job),
                    f"worker {i} has inconsistent job labels")
        if role == "parity":
            continue
        check_origin(row["prefill"])
        # The supervisor rounds process time to tenths. These three wall intervals run in sequence.
        wall = row["open_to_token_seconds"] + sum(row[w]["seconds"] for w in WINDOWS)
        require(wall <= number(health["seconds"]) + .05, "open and decode exceed recorded worker time")
        values = {w: window_values(row[w], manifest["model"], job["case"]["mtp"]) for w in WINDOWS}
        if role == "trace":
            continue
        # Replaying even one window can shrink its noise or hide a slowdown, even with a changed
        # wall time and snapshots shifted to follow another prefill.
        for w in WINDOWS:
            key = measurement(row[w])
            require(key not in seen, f"duplicate decode window in {role} worker {i} ({w})")
            seen.add(key)
        yield dict(session=role, seq=i, arm=job["arm"], **values)


def window_values(window, model, mtp):
    # The shared checker verifies continuity and every after - before delta, including unused slots.
    require(window.keys() == {"before", "after", "delta", "seconds", "pos", "tokens", "next"} and
            type(window["pos"]) is int and len(window["tokens"]) == RETAINED, "unexpected decode window")
    for snap in ("before", "after", "delta"):
        require(window[snap].keys() == {"main", "draft", "seconds"}, "unexpected counter fields")
    delta = window["delta"]
    values = dict(wall_s=window["seconds"])
    for group in ("main", "draft"):
        hits, misses = delta[group]
        values[group + "_hits"] = hits
        values[group + "_misses"] = misses
        values[group + "_lookups"] = hits + misses
    if mtp:
        # Probe.decode asks for seven drafts even when the final verification block is shorter.
        # The main cache looks up the union of the routes in each block before rollback.
        k = count(model["top_k"], 1, count(model["experts"], 1))
        layers = count(model["layers"], 1)
        rounds, extra = divmod(values["draft_lookups"], (WIDTH - 1) * k)
        require(not extra and rounds <= RETAINED <= rounds * WIDTH, "impossible draft lookup count")
        upper = sum(min(model["experts"], min(WIDTH, RETAINED - i) * k) for i in range(rounds))
        require(rounds * layers * k <= values["main_lookups"] <= layers * upper,
                "impossible verification lookup count")
    times = dict(zip(cases.TIMING, delta["seconds"], strict=True))
    # Every forward scans its logits. A decode forward times its slots one after another on the calling
    # thread, so together they must fit in the window.
    require(times["head"] > 0, "stale head timing")
    require(sum(times.values()) <= values["wall_s"] * (1 + 1e-6), "stbl_timing slots exceed the decode window")
    values.update({name + "_s": times[name] for name in SLOTS})
    return values


def compare(runs, window):
    samples = [r[window] for r in runs]
    result = profile.slowdown([s["wall_s"] for s in samples])
    # Filtering ABBA by arm pairs the second B with the following A, still in B - A order.
    arms = {arm: [r[window] for r in runs if r["arm"] == arm] for arm in "AB"}
    metrics = {}
    for name in samples[0]:
        a = [r[name] for r in arms["A"]]
        b = [r[name] for r in arms["B"]]
        changes = [y - x for x, y in zip(a, b, strict=True)]
        metrics[name] = dict(A=median(a), B=median(b), paired_B_minus_A=changes, median_B_minus_A=median(changes))
    return dict(**result, retained_tokens=RETAINED, metrics=metrics)


def case_report(result, index, base, timed):
    case = result["case"]
    runs = [run for rows in timed for run in rows[4 * index:4 * index + 4]]
    groups = {label: {w: compare(group, w) for w in WINDOWS} for label, group in profile.timing_groups(runs)}
    regressions = [f"{label} {w}" for label, group in groups.items() for w in WINDOWS if group[w]["regression"]]
    opened = result["runs"][0]
    source = base["source"]["files"][cases.input_name(case)]
    return dict(case=case, input_sha256=source["sha256"], slots=opened["slots"], parallel_crc=opened["parallel_crc"],
                runs=runs, groups=groups, regressions=regressions)


def diagnose(first, *, repeat=None, parity=None, trace=None, revision=None, library=None):
    base, sessions, results = evidence.sessions(first, repeat, parity, trace, revision, library)
    plan = base["plan"]
    arms = cases.labels(cases.selection(plan))
    if plan["matrix"] == "smoke":
        raise evidence.Incomplete("Simulated smoke replay has no 128-token timing evidence.")
    timed, seen = [], set()
    for role, directory in dict(first=first, repeat=repeat, parity=parity, trace=trace).items():
        if directory is not None:
            rows = list(workers(directory, sessions[role], role, seen))
            if rows:
                timed.append(rows)
    reports = [case_report(result, i, base, timed) for i, result in enumerate(results)]
    regression = any(r["regressions"] for r in reports)
    direct = arms["A"] == "chunked"
    missing = []
    if not direct:
        missing.append("Parent comparison only. Missing a direct comparison against chunked.")
    if repeat is None:
        missing.append("Missing independent ABBA repeat. No pooled result.")
    if plan["matrix"] != "confirm":
        missing.append("Missing the full 12-case confirmation matrix.")
    if parity is None:
        missing.append("Missing same-open parity and restore evidence.")
    if switches(arms["B"]) and trace is None:
        missing.append("Missing matched diagnostic trace for switch activation.")
    status = "regression" if regression else "incomplete" if missing else "observed"
    # One regression settles the question. Its absence needs the complete evidence.
    settled = direct and status != "incomplete"
    return dict(status=status, reasons=missing, arms=arms, matrix=plan["matrix"], profile_schema=base["schema"],
                revision=base["host"]["revision"], library=base["build"]["library"], sessions=sessions,
                activation="diagnostic build only" if trace else "unverified", cases=reports,
                regression=regression, direct_chunked_regression=regression if settled else None)


def report(first, **options):
    header = dict(schema=SCHEMA, default_qualified=False, limitations=LIMITS)
    try:
        result = dict(**header, **diagnose(first, **options))
        json.dumps(result, allow_nan=False)
        return result
    except evidence.Contaminated as exc:
        status, reason = "contaminated", str(exc)
    except FileNotFoundError as exc:
        # Every session uses the same file names. Name the session without its local path.
        path = Path(exc.filename)
        roles = dict(first=first, **{k: options.get(k) for k in ("repeat", "parity", "trace")})
        where = next((f" in the {role} session" for role, d in roles.items() if d == path.parent), "")
        status, reason = "incomplete", f"Missing {path.name}{where}"
    except evidence.Incomplete as exc:
        status, reason = "incomplete", str(exc)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError, RecursionError,
            suite.Refused) as exc:
        status = "failed"
        reason = (exc.strerror if isinstance(exc, OSError) else
                  f"missing field {exc}" if isinstance(exc, KeyError) else str(exc))
    return dict(**header, status=status, reasons=[reason], cases=[], regression=None, direct_chunked_regression=None)


def readable(result):
    yield f"{result['status'].upper()} | Decode diagnostics only. Default unqualified."
    for reason in result["reasons"]:
        yield f"- {reason}"
    if not result["cases"]:
        return
    arms = result["arms"]
    yield f"{result['revision']} | {result['profile_schema']} | A {arms['A']} vs B {arms['B']}"
    yield f"Switch activation {result['activation']} | Changes are median paired B - A per 128 retained tokens."
    for row in result["cases"]:
        c = row["case"]
        yield (f"{c['mix']} {c['n']}/{c['context']} MTP {'on' if c['mtp'] else 'off'} "
               f"{c['budget'] >> 20} MiB | slots {row['slots']} parallel CRC {row['parallel_crc']}")
        for label, group in row["groups"].items():
            for w, check in group.items():
                metrics = check["metrics"]
                wall = metrics["wall_s"]
                flag = "REGRESSION" if check["regression"] else "within noise or faster"
                yield (f"  {label} | {w} 128 | {wall['A']:.4f} -> {wall['B']:.4f} s | "
                       f"slowdown {check['median_slowdown']:.2%}, noise {check['noise']:.2%} | {flag}")
                yield "    ms " + ", ".join(f"{name} {metrics[name + '_s']['median_B_minus_A'] * 1000:+.3f}"
                                             for name in ("wall", *SLOTS))
                for cache in ("main", "draft"):
                    yield f"    {cache} " + ", ".join(
                        f"{k} {metrics[cache + '_' + k]['median_B_minus_A']:+g}" for k in ("hits", "lookups", "misses"))
    yield from result["limitations"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="ordinary time directory in ABBA order")
    for role in ("repeat", "parity", "trace"):
        parser.add_argument("--" + role, action=Once, type=Path, metavar="DIR")
    parser.add_argument("--revision", action=Once, help="require this full capture commit")
    parser.add_argument("--library", action=Once, help="require this ordinary library SHA-256")
    parser.add_argument("--json", action="store_true", help="emit JSON with raw observations and paired changes")
    options = vars(parser.parse_args())
    machine = options.pop("json")
    result = report(**options)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) if machine else "\n".join(readable(result)))
    return 0 if result["status"] == "observed" else 1


if __name__ == "__main__":
    sys.exit(main())
