"""Screen raw Qwen4 prefill profiles for regressions. No engine, checkpoint or device required."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import sys

import check_prefill_profile as profile
from prefill_arms import Once, switches
import prefill_cases as cases
import prefill_evidence as evidence
import run_suite_session as suite


SCHEMA = "stbl-metal-prefill-qualification-1"
WINDOWS = ("first", "steady")
APPLICATION = ("ttft_s", "engine_ttft_s", "first_text_s", "cancel_engine_s", "cancel_ready_s")
EXTERNAL = [
    "Frozen policy, held-out output and state parity, and unmodified Checks 1-3 on both builds.",
    "Fault recovery, boundary cases, budget overrides and opt-out checks.",
    "Automatic selection and full 32K capacity qualification with MTP off and on.",
    "Fresh, short, resumed and cancelled application turns under the proposed policy.",
]


def by_arm(rows, field):
    return {key: [r[field] for r in rows if r["arm"] == key] for key in "AB"}


def distribution(values):
    return dict(median=median(values), range=[min(values), max(values)])


def paired_changes(seconds):
    """Return B/A - 1 for each adjacent pair and the repeat noise."""
    # Exact decimal ratios keep a change that equals the noise or the 15% gate
    # on the right side of it, e.g. 1.1 - 1 rounds above 0.1 in binary floating point.
    values = [Fraction(str(t)) for t in seconds]
    a = [t for i, t in enumerate(values) if i % 4 in (0, 3)]
    b = [t for i, t in enumerate(values) if i % 4 in (1, 2)]
    changes = [y / x - 1 for x, y in zip(a, b, strict=True)]
    return changes, max((max(t) - min(t)) / median(t) for t in (a, b))


def slowdown(seconds):
    changes, noise = paired_changes(seconds)
    return dict(paired_slowdowns=list(map(float, changes)), median_slowdown=float(median(changes)),
                noise=float(noise), regression=median(changes) > noise)


def decode(rows, window):
    stats = slowdown([r[window]["seconds"] for r in rows])
    for key in "AB":
        samples = [r[window] for r in rows if r["arm"] == key]
        times = [s["seconds"] for s in samples]
        stats[key] = dict(median_s=median(times), range_s=[min(times), max(times)], tokens_s=128 / median(times),
                          misses=distribution([r["misses"] for r in samples]),
                          draft_misses=distribution([r["draft_misses"] for r in samples]))
    return dict(**stats, retained_tokens=128)


def comparison(rows, n, control):
    seconds = [r["seconds"] for r in rows]
    prefill = profile.comparison(seconds, n, control)
    changes, noise = paired_changes(seconds)
    faster, gain = max(changes) < 0, -median(changes)
    prefill.update(regression=-gain > noise, clears_noise=faster and gain > noise)
    if prefill["meets_15_percent"] is not None:
        prefill["meets_15_percent"] = faster and gain >= Fraction(15, 100)
    for field in ("lookups", "misses", "peak_rss_bytes", "open_s", "open_to_token_s"):
        for key, values in by_arm(rows, field).items():
            prefill[key][field] = distribution(values)
    return dict(prefill=prefill, **{window: decode(rows, window) for window in WINDOWS})


def assess(result, base, arms, repeated):
    case, rows = result["case"], result["runs"]
    sessions = [comparison(rows[i:i+4], case["n"], arms["A"]) for i in range(0, len(rows), 4)]
    pooled = comparison(rows, case["n"], arms["A"]) if len(sessions) == 2 else sessions[0]
    checks = [*sessions, pooled] if len(sessions) == 2 else sessions
    # Between-session drift can inflate pooled noise and hide a clean regression.
    regressions = [f"{label} {key}" for label, check in zip(("first ABBA", "repeat ABBA", "pooled"), checks)
                   for key in ("prefill", *WINDOWS) if check[key]["regression"]]
    clears = all(check["prefill"]["clears_noise"] for check in checks)
    status = "failed" if regressions else "promising" if clears and repeated else "incomplete"
    return dict(case=case, input=dict(result["input"], sha256=base["source"]["files"][cases.input_name(case)]["sha256"]),
                status=status, regressions=regressions, clears_prefill_noise=clears,
                meets_50_tokens_s=all(c["prefill"]["meets_50_tokens_s"] for c in checks),
                meets_15_percent=pooled["prefill"]["meets_15_percent"],
                health="clean", runs=rows, sessions=sessions, pooled=pooled)


def coverage(results, base, repeated):
    # Each budget is a distinct candidate. A sweep cannot supply missing mixes
    # or lengths for another budget, even if every row reaches the target rate.
    groups = []
    for budget in sorted({r["case"]["budget"] for r in results}):
        expected = cases.cases("confirm", budget >> 20)
        found = [r for r in results if r["case"] in expected]
        missing = [c for c in expected if c not in [r["case"] for r in found]]
        primary = [r for r in found if r["case"]["context"] != 32768]
        complete = base["plan"]["matrix"] == "confirm" and not missing and repeated
        milestone = None
        if complete:
            milestone = all(r["meets_50_tokens_s"] for r in primary)
        groups.append(dict(budget=budget, covered=len(found), required=len(expected), missing=missing,
                           repeated_with_parity=repeated, primary_50_tokens_s=milestone,
                           misses_50_tokens_s=[r["case"] for r in found if not r["meets_50_tokens_s"]],
                           misses_15_percent=[r["case"] for r in found if r["meets_15_percent"] is False]))
    return groups


def qualify(first, *, repeat=None, parity=None, trace=None, revision=None, library=None, capacity=None, latency=()):
    base, sessions, raw = evidence.sessions(first, repeat, parity, trace, revision, library)
    plan = base["plan"]
    arms = cases.labels(cases.selection(plan))
    if plan["matrix"] == "smoke":
        profile.require(not capacity and not latency, "mock profiles cannot bind device evidence")
        return dict(status="incomplete", sessions=sessions, arms=arms, cases=[],
                    reasons=["Mock replay only. No performance, milestone or capacity evidence."])
    scan = evidence.capacity(capacity, base, raw) if capacity else None
    used = {entry["session"] for entry in sessions.values()}
    apps = [evidence.application(paths, base, raw, used) for paths in latency]
    for app in apps:
        for turn in app["results"]:
            for key in APPLICATION:
                if key in turn and turn[key]["noise"] is not None:
                    turn[key].update(slowdown(turn[key]["seconds"]))
    repeated = repeat is not None and parity is not None
    results = [assess(result, base, arms, repeated) for result in raw]
    groups = coverage(results, base, repeated)
    reasons = []
    failed = any(r["regressions"] for r in results)
    if failed:
        reasons.append("A slowdown exceeds repeat noise. See the affected cases and windows.")
    if not all(r["clears_prefill_noise"] for r in results):
        reasons.append("At least one prefill comparison lost a run order or its median gain did not exceed noise.")
    if repeat is None:
        reasons.append("Missing independent ABBA repeat.")
    if parity is None:
        reasons.append("Missing same-open parity and restore comparison.")
    # The verdict applies to these timing cases. Coverage and the remaining
    # qualification gates below can still be open even for a promising pair.
    status = "failed" if failed else "incomplete" if reasons else "promising"
    if any(g["missing"] for g in groups):
        reasons.append("Incomplete confirmation matrix. The 50 tokens/s milestone remains open.")
    if any(g["primary_50_tokens_s"] is False for g in groups):
        reasons.append("At least one primary input missed 50 tokens/s.")
    if arms["A"] != "chunked":
        reasons.append("Missing comparison against chunked. The 15% gate does not apply to this control.")
    elif any(g["misses_15_percent"] for g in groups):
        reasons.append("At least one confirmation case missed the chunked 15% gate or lost a run order.")
    added = set(switches(arms["B"])) - set(switches(arms["A"]))
    if added and (arms["A"] == "chunked" or len(added) > 1):
        reasons.append("Missing an immediate layer parent to isolate one switch.")
    if not trace:
        reasons.append("No matched diagnostic trace. Switch activation is unverified.")
    if not scan or scan["context"] != 32768:
        reasons.append("Missing matched full 32K memory observations.")
    scenarios = {app["scenario"] for app in apps}
    missing = [name for name in ("fresh", "sessions", "cancel") if not scenarios & {name, "all"}]
    if missing:
        reasons.append(f"Missing matched application ABBA diagnostics for {', '.join(missing)}.")
    slower = [key for key in APPLICATION
              if any(turn.get(key, {}).get("regression") for app in apps for turn in app["results"])]
    if slower:
        reasons.append(f"Instrumented application latency regressed beyond noise in {', '.join(slower)}. "
                       "Investigate before qualification.")
    return dict(status=status, reasons=reasons, arms=arms, plan=plan, profile_schema=base["schema"],
                revision=base["host"]["revision"], library=base["build"]["library"],
                build_sha256=suite.digest(base["build"]), host_sha256=suite.digest(base["host"]),
                sessions=sessions, cases=results, coverage=groups, capacity=scan, latency=apps,
                activation="diagnostic build only" if trace else "unverified", os_file_cache="uncontrolled")


def report(first, **options):
    result = dict(schema=SCHEMA, default_qualified=False, external_gates=EXTERNAL)
    try:
        result.update(qualify(first, **options))
        json.dumps(result, allow_nan=False)
        return result
    except evidence.Contaminated as exc:
        status, reason = "contaminated", str(exc)
    except (FileNotFoundError, evidence.Incomplete) as exc:
        status = "incomplete"
        reason = f"Missing {Path(exc.filename).name}" if isinstance(exc, FileNotFoundError) else str(exc)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError, RecursionError,
            suite.Refused) as exc:
        status = "failed"
        reason = (exc.strerror if isinstance(exc, OSError) else
                  f"missing field {exc}" if isinstance(exc, KeyError) else str(exc))
    return dict(schema=SCHEMA, default_qualified=False, status=status, cases=[], reasons=[reason], external_gates=EXTERNAL)


def readable(result):
    yield f"{result['status'].upper()} | Timing screen only. Default unqualified."
    if "revision" in result:
        yield f"{result['revision']} | {result['arms']['B']} vs {result['arms']['A']} | {result['activation']}"
    for row in result["cases"]:
        c, run = row["case"], row["runs"][0]
        yield (f"{c['mix']} {c['n']}/{c['context']} MTP {int(c['mtp'])} {c['budget'] >> 20} MiB "
               f"slots {run['slots']} CRC {run['parallel_crc']} | {row['status']} | health {row['health']}")
        pooled = row["pooled"]
        for name, metric in pooled.items():
            a, b = metric["A"], metric["B"]
            change = (f"gain {metric['median_gain']:.2%}" if name == "prefill"
                      else f"slowdown {metric['median_slowdown']:.2%}")
            yield (f"  {name:7} {a['median_s']:.4f} -> {b['median_s']:.4f} s ({b['tokens_s']:.2f} tok/s), "
                   f"{change}, noise {metric['noise']:.2%}, misses {a['misses']['median']} -> {b['misses']['median']}")
        peak = pooled["prefill"]
        rate = "met" if row["meets_50_tokens_s"] else "missed"
        threshold = {True: "met", False: "missed", None: "inapplicable"}[row["meets_15_percent"]]
        yield f"  Case only | 50 tok/s {rate} | 15% vs chunked {threshold}"
        yield (f"  Median peak RSS {peak['A']['peak_rss_bytes']['median']} -> "
               f"{peak['B']['peak_rss_bytes']['median']} bytes. No VM flags.")
        for regression in row["regressions"]:
            yield f"  Regression in {regression}"
    for g in result.get("coverage", []):
        milestone = {None: "unconfirmed", True: "met", False: "missed"}[g["primary_50_tokens_s"]]
        yield (f"{g['budget'] >> 20} MiB | {g['covered']}/{g['required']} confirmation cases | "
               f"primary 50 tok/s {milestone}")
    if result.get("capacity"):
        scan = result["capacity"]
        yield f"Capacity {scan['context']} observed only. No qualified fit. {scan['limitation']} {scan['host_limit']}"
        for arm, rows in scan["runs"].items():
            for row in rows:
                yield (f"  {arm} MTP {int(row['mtp'])}, peak RSS {row.get('peak_rss_bytes', 'unknown')} bytes, "
                       f"VM growth {row['vm_growth']}")
    for app in result.get("latency", []):
        c = app["case"]
        yield (f"Application {app['scenario']} {c['mix']} {c['n']}/{c['context']} MTP {int(c['mtp'])} "
               "| instrumented diagnostics only")
        for turn in app["results"]:
            yield (f"  {turn['name']} {turn['case']}, {turn['new_tokens']} new, {turn['cached_tokens']} cached")
            for key in APPLICATION:
                t = turn.get(key, {})
                if t and (key in ("ttft_s", "cancel_ready_s") or t.get("regression")):
                    change = f", slowdown {t['median_slowdown']:.2%}, noise {t['noise']:.2%}" if "regression" in t else ""
                    mark = " (regression)" if t.get("regression") else ""
                    yield f"    {key} {t['median_A']:.4f} -> {t['median_B']:.4f}{change}{mark}"
    for reason in result["reasons"]:
        yield f"- {reason}"
    yield "Separate default checks still required"
    for gate in result["external_gates"]:
        yield f"- {gate}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="ordinary time directory")
    for role in ("repeat", "parity", "trace"):
        parser.add_argument("--" + role, type=Path, action=Once, metavar="DIR")
    parser.add_argument("--revision", action=Once, help="require this full capture commit")
    parser.add_argument("--library", action=Once, help="require this ordinary library SHA-256")
    parser.add_argument("--capacity", type=Path, nargs=2, action=Once, metavar=("A", "B"))
    parser.add_argument("--latency", type=Path, nargs=4, action="append", default=[], metavar=("A1", "B1", "B2", "A2"))
    parser.add_argument("--json", action="store_true", help="emit a reproducible JSON report instead of text")
    args = vars(parser.parse_args())
    machine = args.pop("json")
    result = report(**args)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) if machine else "\n".join(readable(result)))
    return 0 if result["status"] == "promising" else 1


if __name__ == "__main__":
    sys.exit(main())
