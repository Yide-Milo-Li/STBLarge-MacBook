"""Bind optional prefill evidence to one ordinary ABBA capture, without loading a library."""
import json
from pathlib import Path

import capacity_scan
import check_prefill_profile as profile
import prefill_bf16 as bf16
from check_prefill_profile import require
from draft_experiment_analysis import count
import prefill_cases as cases
import prefill_compare as compare
import prefill_latency_evidence as latency
import run_suite_session as suite


# Every reason that capacity_scan.alarm can give.
ALARMS = ("missing_counters", "pressure", "counter_reset", "swap", "compression")


class Contaminated(ValueError):
    """A failed host or VM check invalidates the whole sequence."""


class Incomplete(ValueError):
    """A required part of a supplied capture is absent."""


def unique_fields(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def read(path):
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    # Reject nonfinite values even in fields that the original schema did not use.
    suite.digest(value)
    return value


def clean(record, where):
    if record.get("flags") or record.get("busy") or record.get("flagged"):
        raise Contaminated(f"{where} was flagged or busy")


def missing_file(exc, first, options):
    # Session directories reuse the same names. Keep the local path out of the report.
    path = Path(exc.filename)
    sessions = dict(first=first, **{k: options.get(k) for k in ("repeat", "parity", "trace")})
    where = next((f" in the {role} session" for role, directory in sessions.items() if directory == path.parent), "")
    return f"Missing {path.name}{where}"


def workers(directory, manifest, role, observed):
    """Retain the worker rows for cross-session checks, including partial sets of sessions."""
    mode = "time" if role in ("first", "repeat") else role
    mock = manifest["plan"]["matrix"] == "smoke"
    attempts = read(directory / "attempts.json")
    expected = cases.schedule(manifest["plan"])
    require(manifest["plan"]["mode"] == mode, f"expected a {mode} session")
    require(suite.digest(manifest["jobs"]) == suite.digest(expected), "unexpected jobs or MTP setting")
    if not mock:
        host = manifest["host"]
        clean(host, "profile host")
        if host["power"] != "AC" or host["thermal_warning"] is not False or host["processes_listed"] is not True:
            raise Contaminated(f"{mode} needs AC, thermal and process checks")
        require(host["kernel"] and host["python"] and count(host["page_size"], 1) and
                count(host["memory_bytes"], 1, 2**63 - 1), "missing host identity")
    require(len(attempts) <= len(expected), f"duplicate or extra {mode} attempts")
    rows = []
    for i, attempt in enumerate(attempts):
        where = f"{role} worker {i}"
        require(attempt["seq"] == i and attempt["job"] == expected[i], f"{where} out of order")
        if "refused" in attempt:
            raise Contaminated(f"{where} refused launch")
        if "health" not in attempt:
            raise Incomplete(f"{where} has no exit evidence")
        health = attempt["health"]
        require(type(health["exit"]) is int and health["exit"] == 0, f"{where} failed")
        row = read(directory / f"{i:03}.json")
        if not mock:
            for record in (attempt, health, row):
                clean(record, where)
            if health["busy"] != [] or any(health[k] is not False for k in ("thermal_warning", "thermal_warning_at_end")):
                raise Contaminated(f"{where} needs a quiet host with no thermal warnings")
            # Legacy parity and trace sessions did not require a health check in check().
            try:
                profile.health(health, row)
            except (ValueError, suite.Refused) as exc:
                raise Contaminated(f"{where}: {exc}") from exc
            if any(s.get("pressure_level", 1) != 1 for s in health["memory"]):
                raise Contaminated(f"{where} recorded memory pressure")
        if mode == "trace":
            with (directory / f"{i:03}.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    suite.digest(json.loads(line, object_pairs_hook=unique_fields))
        rows.append(row)
    if len(rows) < len(expected):
        raise Incomplete(f"{role} has {len(rows)} of {len(expected)} required workers")
    if (directory / "summary.json").exists():
        read(directory / "summary.json")
    # This verifies hashes, the complete schedule, counters, cache policy, inputs,
    # outputs, saved summary and (for traces) dispatch and activation evidence.
    report = profile.check(directory, role=role, seen=observed)
    if not mock and mode == "time":
        samples = (r for result in report["results"] for r in result["runs"])
        for run, attempt in zip(samples, attempts, strict=True):
            health = attempt["health"]
            run.update(vm_samples=len(health["memory"]), peak_swap_mb=health["most_swap_used_mb"],
                       quiet_s=health["vm_preflight"]["stable_seconds"],
                       preflight_pressure=health["vm_preflight"]["end"]["pressure_level"])
    return rows, attempts, report["results"]


def match_calls(reference, rows, role):
    """The same input and path must agree across fresh opens, restore and instrumentation."""
    width = {"repeat": 4, "trace": 2, "parity": 1}[role]
    for row in rows:
        job = row["job"]
        start = 4 * (row["seq"] // width)
        a, b = reference[start:start+2]
        require(row["opened"] == a["opened"], f"{role} cache slots or CRC differ")
        if role == "parity":
            for call in row["parity"]:
                pf = call["prefill"]
                require(all(pf[k] == a["prefill"][k] for k in ("token", "logits")), "parity output differs")
                if call["arm"] != "control":
                    expected = a if call["arm"] == "A" else b
                    require(pf["stats"] == expected["prefill"]["stats"], "parity spans differ")
            continue
        expected = a if job["arm"] == "A" else b
        pf, other = row["prefill"], expected["prefill"]
        require(all(pf[k] == other[k] for k in ("settings", "stats", "token", "logits")) and
                sum(pf["delta"]["main"]) == sum(other["delta"]["main"]) and
                all(row[w][k] == expected[w][k] for w in ("first", "steady") for k in ("tokens", "next")),
                f"{role} outputs, settings, spans or lookups differ")


def sessions(first, repeat=None, parity=None, trace=None, revision=None, library=None):
    directories = dict(first=first, repeat=repeat, parity=parity, trace=trace)
    evidence, observed = {}, set()
    for role, directory in directories.items():
        if directory is None:
            continue
        manifest = read(directory / "manifest.json")
        if role == "first":
            base = manifest
            if revision is not None:
                require(base["host"]["revision"] == revision, "stale profile revision")
            if library is not None:
                require(base["build"]["library"] == library, "stale ordinary library")
        else:
            other = manifest
            if role == "trace":
                require("arms" in base["plan"] and "timing_library" in manifest,
                        "only explicit traces pin an ordinary companion library")
                other = dict(manifest, build=dict(manifest["build"], library=manifest["timing_library"]))
            profile.match_session(base, other)
        require(manifest["session"] not in [r["session"] for r in evidence.values()], "reused session")
        clean(manifest, role)
        rows, attempts, results = workers(directory, manifest, role, observed)
        if role == "first":
            first_rows = rows
        else:
            match_calls(first_rows, rows, role)
        evidence[role] = dict(session=manifest["session"], manifest_sha256=suite.digest(manifest),
                              attempts_sha256=suite.digest(attempts), library=manifest["build"]["library"])
        if role == "first":
            combined = results
        elif role == "repeat":
            for case, more in zip(combined, results, strict=True):
                case["runs"].extend(more["runs"])
    return base, evidence, combined


def match_cache(stats, row):
    require((stats["slots"], stats["parallel_crc"]) == (row["slots"], row["parallel_crc"]),
            "effective slots or CRC differ from the timing profile")


def match_build(base, report, budget):
    build = {k: v for k, v in base["build"].items() if k != "tokenizer"}
    require(report["build"] == build, "different ordinary build, checkpoint or stores")
    require(base["plan"]["matrix"] != "budgets" and budget == base["plan"]["mib"] << 20,
            "expected a single matching byte budget")


def match_host(host, observed):
    # Older probes record only the hardware model, OS and revision.
    for key in ("machine", "os", "revision", "chip", "memory_bytes", "kernel", "python", "page_size"):
        if key in observed:
            require(observed[key] == host[key], f"host {key} differs from the timing profile")


def capacity(paths, base, results):
    a, b = map(read, paths)
    arms = cases.labels(cases.selection(base["plan"]))
    context, slots = a["runs"][0]["context"], a["runs"][0]["capacity"]
    matches = [r for r in results if r["case"]["context"] == context]
    require(matches, "capacity context absent from the profile")
    for report in (a, b):
        bf16.match(base["plan"], report)
        clean(report, "capacity")
        require(len(report["runs"]) == 2, "supply one full capacity pair per arm")
        for row in report["runs"]:
            clean(row, "capacity probe")
            if row["status"] in ("vm_not_quiet", *ALARMS) or row.get("vm", {}).get("alarm"):
                raise Contaminated("capacity pressure or VM alarm")
        require(report["model"] == base["model"] and report["physical_bytes"] == base["host"]["memory_bytes"]
                and report["prefetch_fill"] is False, "capacity model, memory or prefetch differs")
        compare.match_capacity_policy(base, report)
        if "revision" in report:
            require(report["revision"] == base["host"]["revision"], "capacity revision differs")
        if "host" in report:
            match_host(base["host"], report["host"])
    require(a["schema_version"] == b["schema_version"], "capacity schemas differ")
    if a["schema_version"] in (3, capacity_scan.ARM_SCHEMA):
        result = compare.compare_capacity(a, b, context, slots)
        require(result["arms"] == arms, "capacity arms differ")
        match_build(base, b, b["layer_prefill_bytes"])
        if result["vm_quiet_seconds"] < 60:
            raise Contaminated("capacity needs a 60 s VM preflight")
    else:
        # Ordinary scans identify chunked vs layer, without switch or store identity.
        require(arms == dict(A="chunked", B="layer") and base["plan"]["matrix"] != "budgets" and
                b["layer_prefill_bytes"] == base["plan"]["mib"] << 20 and
                b["library_sha256"] == base["build"]["library"] and
                b["config_sha256"] == base["build"]["checkpoint"]["config_sha256"], "unmatched legacy scan")
        capacity_scan.verify_comparison(a, b, context, slots, suite.growth)
        label = "Ordinary" if a["schema_version"] == capacity_scan.SCAN_SCHEMA else "Legacy"
        result = dict(arms=arms, context=context, capacity=slots, activation="unverified",
                      limitation=f"{label} library and config match only. Store and preflight identity unavailable.",
                      runs={key: [dict(mtp=r["mtp"], prefill=r["measured"]["prefill"],
                                      vm_growth=r["vm"]["growth_whole_run"]) for r in report["runs"]]
                            for key, report in zip("AB", (a, b))})
    match_cache(result["runs"]["B"][0]["prefill"], matches[0]["runs"][0])
    result.update(status="observed", fits=None, expect_default=a.get("expect_default", False),
                  schema_version=a["schema_version"], ids_sha256=a["ids_sha256"],
                  reports_sha256=list(map(suite.digest, (a, b))),
                  host_limit="The scan does not identify the physical Mac or pin the revision.")
    return result


def application(paths, base, results, used):
    reports = list(map(read, paths))
    a, b = reports[:2]
    for report in reports:
        bf16.match(base["plan"], report)
        clean(report, "application")
        require(report["backend"] == "metal", "mock application timing")
        for run in report["runs"]:
            clean(run, "application process")
            if latency.host_flags(run):
                raise Contaminated("application VM, thermal, power or revision flag")
    result = latency.compare(reports)
    require(not used.intersection(result["sessions"]), "reused application session")
    used.update(result["sessions"])
    require(result["arms"] == cases.labels(cases.selection(base["plan"])), "application arms differ")
    match_build(base, b, b["layer_bytes"])
    host = base["host"]
    require(a["revision"] == host["revision"] and a["tokenizer_sha256"] == base["build"]["tokenizer"] and
            a["tokenizer_pin"] == base["source"]["registry_revision"], "application revision or tokenizer differs")
    # The app renders chat messages from a subset of the training keys. Its
    # prompt hash must agree within ABBA, never with a bare ABI input file.
    keys = a["mix"]
    require(isinstance(keys, list) and keys and len(set(keys)) == len(keys), "invalid application mix")
    mixes = [name for name, allowed in cases.MIXES.items() if set(keys) <= set(allowed)]
    require(len(mixes) == 1, "unknown or mixed application training keys")
    target = dict(mix=mixes[0], n=count(a["tokens"], 1), context=count(a["ctx"], 1),
                  mtp=bool(count(a["mtp"], 0, 1)), budget=b["layer_bytes"])
    matches = [r for r in results if r["case"] == target]
    require(len(matches) == 1, "application mix, length, context or MTP absent from the profile")
    for report in reports:
        for run in report["runs"]:
            for observed in (run["host"], run["host_end"]):
                match_host(host, observed)
            for turn in run["turns"]:
                for call in turn["calls"]:
                    match_cache(call["metal"], matches[0]["runs"][0])
    result.update(case=target, scenario=a["scenario"], keys=keys, reports_sha256=list(map(suite.digest, reports)))
    return result
