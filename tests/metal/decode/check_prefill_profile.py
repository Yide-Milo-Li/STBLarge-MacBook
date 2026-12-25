"""Verify prefill artifacts and recompute comparisons without loading the engine or checkpoint."""
import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

import capacity_probe
import prefill_bf16 as bf16
from cache_policy import OTHER_SLOTS, PROFILE_POLICIES, m5_defaults, m5_pro_48g
import run_suite_session as suite
from draft_experiment_analysis import count, digest, number
from prefill_arms import COALESCE, HOST_COUNTERS, HOST_PATHS, switches
from prefill_attribution import CALL_TIMES, analyze
from prefill_cases import (MIXES, RESERVED, SCHEMA, TIMING, TRAIN, input_name, labels, read_ids, schedule,
                           selection, settings)

LEGACY_SCHEMA = "stbl-metal-prefill-1"
WINDOWS = ("first", "steady")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def counter_delta(row, *, cold=False, draft=False):
    before, after = row["before"], row["after"]
    for key, width in (("main", 2), ("draft", 2), ("seconds", len(TIMING))):
        for snap in (before, after, row["delta"]):
            require(len(snap[key]) == width, "missing counters")
            for v in snap[key]:
                number(v) if key == "seconds" else count(v, 0, 2**64 - 1)
        diff = [end - start for start, end in zip(before[key], after[key])]
        require(diff == row["delta"][key], "wrong counter delta")
        require(not cold or not any(before[key]), "stale counters at open")
    stats = row["delta"]
    require(sum(stats["main"]) and (not cold or stats["main"][1]), "missing main demand counters")
    require(bool(sum(stats["draft"])) == draft, "unexpected draft counters")
    times = stats["seconds"]
    require(all(times[i] > 0 for i in (3, 5)) and not any(times[i] for i in (0, 2, 6, 8)), "stale timing")
    number(row["seconds"], positive=True)


def validate_prefill(pf, case, opened, env, model, cold):
    require(pf["settings"] == env and pf["pos"] == case["n"], "wrong settings or prefill length")
    count(pf["token"], 0, model["vocab"] - 1)
    digest(pf["logits"])
    span = pf["stats"]
    require(span and span["parallel_crc"] == opened["parallel_crc"], "missing statistics or CRC changed")
    capacity_probe.validate_prefill(span, case["n"], opened["slots"], int(env["STBL_METAL_LAYER_PREFILL_BYTES"]), env)
    counter_delta(pf, cold=cold)
    tiles = span["spans"] or (case["n"] + 7) // 8
    k = model["layers"] * model["top_k"]
    count(sum(pf["delta"]["main"]), tiles * k, min(case["n"] * k, tiles * model["layers"] * model["experts"]))
    require(not cold or pf["delta"]["main"][1] >= k, "too few misses for a cold prefill")


def parity(records, case, switch, opened, model, job=None):
    arms = ("control", "A", "B") if labels(switch)["A"] != "chunked" else ("A", "B")
    expected = [(a, r) for a in arms for r in (False, True)]
    require([(r["arm"], r["restored"]) for r in records] == expected, "incomplete same-open comparison")
    for i, record in enumerate(records):
        pf = record["prefill"]
        validate_prefill(pf, case, opened, settings(case, record["arm"], switch, job), model, not i)
        if record["restored"]:
            require(digest(record["state"]) == records[1]["state"], "serialized prompt differs")
        more = record["continuation"]
        require(more["pos"] == case["n"] + 2 and len(more["steps"]) == 2, "incomplete continuation")
        require(len(more["drafts"]) == 7 * case["mtp"], "wrong number of fixed proposals")
        for token in more["drafts"]:
            count(token, 0, model["vocab"] - 1)
        for token, logits in more["steps"]:
            count(token, 0, model["vocab"] - 1)
            digest(logits)
        digest(more["state"])
        require(more == records[0]["continuation"] and all(pf[k] == records[0]["prefill"][k]
                for k in ("token", "logits")), "logits, fixed drafts or continuation differ")


def activation_trace(stages, packed, batches, jobs):
    expected, other = ("batch_swiglu", "rank_swiglu") if packed else ("rank_swiglu", "batch_swiglu")
    require(expected in stages and other not in stages and
            stages[expected]["dispatches"] == (batches if packed else jobs), "wrong routed SwiGLU path or count")


def pipeline_trace(summary, enabled, batches):
    ahead = count(summary["ahead_leases"])
    deferred = count(summary["deferred_leases"])
    # At least the first lease is acquired synchronously. A lease can feed several batches.
    require(ahead + deferred < batches and (ahead > 0 if enabled else ahead + deferred == 0),
            "no evidence for the requested lease schedule")


def fused_submissions(spans, layers, coalesce, observed):
    if coalesce:
        require(max(spans) > 64, "need a span longer than 64 positions to measure coalescing")
    width = 512 if coalesce else 64
    expected = [(min(width, rows - start) + 63) // 64
                for rows in spans for _ in range(layers) for start in range(0, rows, width)]
    require(observed == expected, "wrong fused reduction submission boundaries")


def path_trace(summary, env, capacity, n, model, submissions, direct_counter, fused_batches=None):
    """Match the counts with the requested switches. The capacity is the positions per span, or 0 for chunked prefill."""
    stages, layer = summary["stages"], bool(capacity)
    if layer:
        batches = count(summary["routed_batches"], 1, submissions)
        pipeline_trace(summary, env["STBL_METAL_PREFILL_PIPELINE"] == "1", batches)
        activation_trace(stages, env["STBL_METAL_PREFILL_BATCH_SWIGLU"] == "1",
                         batches, n * model["layers"] * model["top_k"])
    else:
        require(not ({"batch_swiglu", "rank_swiglu"} & stages.keys()) and
                not any(count(summary.get(k, 0)) for k in ("routed_batches", "ahead_leases", "deferred_leases")),
                "layer work in chunked trace")
    fused = env.get("STBL_METAL_PREFILL_FUSED_REDUCE") == "1"
    require(("reduce" in stages) == (layer and not fused) and ("fused_reduce" in stages) == (layer and fused),
            "wrong reduction stage")
    if layer:
        # The split path sums and combines each row. The fused path takes up to 64 rows, all from one span.
        spans = [min(capacity, n - first) for first in range(0, n, capacity)]
        each = sum((rows + 63) // 64 for rows in spans) if fused else 2 * n
        require(count(stages["fused_reduce" if fused else "reduce"]["dispatches"]) == each * model["layers"],
                "wrong number of reduction dispatches")
        if fused and fused_batches is not None:
            fused_submissions(spans, model["layers"], env.get(COALESCE) == "1", fused_batches)
    direct = env.get("STBL_METAL_PREFILL_DIRECT_SPAN") == "1"
    # A diagnostic build predating direct span can only describe the older paths.
    if direct_counter or direct or "direct_span_tiles" in summary:
        tiles = model["layers"] * ((n + 7) // 8) if layer and direct else 0
        require("direct_span_tiles" in summary and count(summary["direct_span_tiles"]) == tiles,
                "wrong or missing direct span tile count")
    for key, variable in HOST_COUNTERS.items():
        expected = len(spans) * model["layers"] if layer and env.get(variable) == "1" else 0
        require(count(summary.get(key, 0)) == expected, f"wrong or missing {key}")


def trace_summary(path, case, model, pf, readers, direct_counter=False, check_groups=False):
    totals, kinds, gpu = Counter(), Counter(), Counter()
    fused_batches = [] if check_groups else None
    summary = None
    call_id = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            require(summary is None, "trailing trace records")
            if "positions" in row:
                summary = row
                continue
            if "call_id" in row or call_id is not None:
                if not totals["submissions"]:
                    call_id = row["call_id"]
                require(isinstance(call_id, str) and call_id and row.get("call_id") == call_id and
                        count(row["seq"]) == totals["submissions"], "mixed or reordered prefill submissions")
            kinds[row["kind"]] += 1
            totals["submissions"] += 1
            totals["dispatches"] += count(row["dispatches"], 1)
            if fused_batches is not None and row["kind"] == "fused_reduce":
                fused_batches.append(row["dispatches"])
            for key in ("gpu_us", "encode_us", "commit_us", "wait_us"):
                totals[key] += number(row[key])
            gpu[row["kind"]] += row["gpu_us"]
    n = case["n"]
    layer = bool(pf["stats"]["spans"])
    require(summary and summary["positions"] == n and summary["readers"] == readers and
            summary["spans"] == pf["stats"]["spans"] and summary["tiles"] == (n + 7) // 8,
            "incomplete prefill trace")
    if "attribution" in summary or call_id is not None:
        # Correct totals can hide a wrong owner, range or stage. Replay each submission before matching the case.
        replay = analyze(path)
        a = replay["attribution"]
        width = 0 if not layer else 512 if pf.get("settings", {}).get(COALESCE) == "1" else 64
        require(a["start"] == 0 and a["context"] == case["context"]
                and a["mtp"] == case["mtp"] and a["span_capacity"] == pf["stats"]["span_capacity"]
                and a["reduce_rows"] == width
                and len(a["layer_types"]) == model["layers"] and a["layer_types"].count("Q") == model["qsa_layers"]
                and a["top_k"] == model["top_k"] and a["experts"] == model["experts"],
                "trace attribution disagrees with the cold prefill")
        # The calling thread runs these one after another. A flush replaces the MTP submissions inside it.
        # Every submission is waited for before the next one, so their GPU times cannot overlap either.
        host = (sum(row[k] for row in replay["by_span"] if row["phase"] != "mtp"
                    for k in ("encode_us", "commit_us", "wait_us")) +
                sum(number(summary[k]) for k in (*CALL_TIMES, "qsa_select_us", "mtp_flush_us")))
        require(max(host, totals["gpu_us"]) <= pf["seconds"] * 1e6 * (1 + 1e-6), "trace clocks exceed the prefill call")
    count(summary["copies_bytes"], 1, 2**64 - 1)
    count(summary["retries"])
    groups = summary["jobs_per_expert"]
    experts = model["experts"]
    jobs = summary["jobs_by_layer_expert"]
    require(len(jobs) == model["layers"] * experts and
            all(sum(count(v, 0, n) for v in jobs[i:i + experts]) == n * model["top_k"]
                for i in range(0, len(jobs), experts)), "wrong jobs per layer")
    require(sum(count(int(k), 1, pf["stats"]["span_capacity"] or 8) * count(v, 1) for k, v in groups.items())
            == n * model["layers"] * model["top_k"] and sum(groups.values()) == sum(pf["delta"]["main"]),
            "wrong count of expert jobs")
    stages = summary["stages"]
    path_trace(summary, pf.get("settings", {}), pf["stats"]["span_capacity"], n, model, totals["submissions"],
               direct_counter, fused_batches)
    require({"routed", "head", "vocabulary", "router_shared", "gdn", "qsa", "ple"} <= stages.keys() and
            ("mtp" in stages) == case["mtp"], "missing trace stages")
    require("mixed" in kinds and not (kinds.keys() - stages.keys() - {"mixed"}), "invalid submission labels")
    require(sum(count(s["dispatches"], 1) for s in stages.values()) == totals["dispatches"], "dispatch mismatch")
    # Opening the batches and encoding a dropped attempt have no stage, so the stages can only add up to less.
    require(sum(number(s["encode_us"]) for s in stages.values()) <= totals["encode_us"] * (1 + 1e-6),
            "stages exceed the encoding time")
    for key in ("row_wait_us", "slot_wait_us", "lookup_us", "route_us", "qsa_select_us", "head_scan_us", "mtp_flush_us"):
        number(summary[key])
    elapsed = pf["delta"]["seconds"]
    for i, value in [(1, summary["row_wait_us"]), (3, summary["lookup_us"] + summary["route_us"] + summary["qsa_select_us"]),
                     (4, summary["slot_wait_us"]), (7, summary["head_scan_us"])]:
        require(math.isclose(value, elapsed[i] * 1e6, rel_tol=1e-7, abs_tol=1e-5), "trace disagrees with stbl_timing")
    flushed = n if layer else (n - 1) // 8 * 8
    require(summary["mtp_positions"] == flushed * case["mtp"] and bool(summary["mtp_flush_us"]) == case["mtp"],
            "wrong MTP flush coverage")
    return dict(summary, submissions_by_kind=dict(kinds), gpu_us_by_kind=dict(gpu), **totals)


def health(record, data):
    pre = record["vm_preflight"]
    require(pre["requested_seconds"] == 60 and number(pre["stable_seconds"]) >= 60 and
            number(pre["waited_seconds"]) >= pre["stable_seconds"] and count(pre["samples"], 2) and
            pre["end"]["pressure_level"] == 1, "missing VM preflight")
    for snap in [pre["end"], *record["memory"]]:
        for k in ("compressions", "pageouts", "swapins", "swapouts", "swap_used_mb"):
            require(number(snap[k]) == pre["end"][k], "VM activity during capture")
    if "parity" in data:
        flags = [f for f in suite.timing_flags(record) if f not in ("no decode rate", "no prefill rate")]
    else:
        pf = data["prefill"]
        flags = suite.timing_flags(dict(record, prefill_tok_s=pf["pos"] / pf["seconds"],
                                        decode_tok_s=len(data["first"]["tokens"]) / data["first"]["seconds"]))
    require(not flags, f"flagged timing: {flags}")


def validate_decode_clock(window):
    # Decode accounts for the main forward in successive host intervals, including the logit scan.
    times = window["delta"]["seconds"]
    require(times[TIMING.index("head")] > 0, "stale head timing")
    require(sum(times) <= window["seconds"] * (1 + 1e-6), "stbl_timing slots exceed the decode window")


def validate_attempt(out, manifest, seq, row):
    plan, model = manifest["plan"], manifest["model"]
    mock = plan["matrix"] == "smoke"
    job = manifest["jobs"][seq]
    case, arm = job["case"], job["arm"]
    require("refused" not in row and row.get("health", {}).get("exit") == 0,
            f"worker {seq} refused or failed, inspect attempts.json and its log")
    require(row.get("verified_build") == suite.digest(manifest["build"]), "missing final build verification")
    trace = plan["mode"] == "trace"
    for ext in ("log", "json", "jsonl"):
        path = out / f"{seq:03}.{ext}"
        if ext == "jsonl" and not trace:
            require(ext not in row and not path.exists(), "unexpected prefill trace")
        else:
            require(suite.sha256_file(path) == row[ext], f"worker {seq} changed {ext}")
    data = suite.load(out / f"{seq:03}.json")
    require("trace" not in data and ("parity" in data) == (arm == "P") and ("prefill" in data) == (arm != "P"),
            "mixed worker evidence")
    for evidence in (row, data):
        bf16.match(plan, evidence["job"])
        require(evidence["seq"] == seq and evidence["job"] == job and evidence["manifest"] == suite.digest(manifest),
                "wrong run order or changed manifest")
    bf16.match(plan, data)
    count(data["pid"], 1)
    count(data["peak_rss_bytes"], 1, 2**63 - 1)
    number(data["open_seconds"], positive=True)
    opened = data["opened"]
    slots = count(data["free"], 1)
    require(data["backend"] == ("simulated" if mock else "metal") and count(data["slots_argument"]) == (80 if mock else 0)
            and count(data["ready"]) == 0 and slots < model["experts"] * (model["layers"] + case["mtp"]),
            "wrong backend, slots argument or initial cache")
    require(opened, "missing effective settings")
    capacity_probe.validate_prefill(opened, case["n"], slots, 0)
    if mock:
        require(slots == 80, "wrong fixture capacity")
    elif m5_pro_48g(manifest["host"]):
        expected, crc = m5_defaults(case["context"], PROFILE_POLICIES[manifest["schema"]])
        require(slots == expected, "unexpected M5 Pro default capacity")
        require(opened["parallel_crc"] == crc, "unexpected M5 Pro default CRC")
    else:
        require(slots == OTHER_SLOTS, "unexpected default capacity for this device")
    if arm == "P":
        parity(data["parity"], case, selection(plan), opened, model, job)
        if not mock and "arms" in plan:
            health(row["health"], data)
        return data
    pf = data["prefill"]
    validate_prefill(pf, case, opened, settings(case, arm, selection(plan), job), model, True)
    require(number(data["open_to_token_seconds"]) >= data["open_seconds"] + pf["seconds"], "invalid TTFT")
    prev, token, pos = pf, pf["token"], case["n"]
    width = 2 if mock else 128
    for key in WINDOWS:
        window = data[key]
        counter_delta(window, draft=case["mtp"])
        if not mock:
            validate_decode_clock(window)
        if not case["mtp"]:
            require(sum(window["delta"]["main"]) == width * model["layers"] * model["top_k"],
                    "wrong number of single-step lookups")
        pos += width
        require(window["before"] == prev["after"] and len(window["tokens"]) == width and
                window["tokens"][0] == token and window["pos"] == pos, "discontinuous decode")
        for t in window["tokens"] + [window["next"]]:
            count(t, 0, model["vocab"] - 1)
        prev, token = window, window["next"]
    if not mock:
        # The supervisor rounds process time to tenths. All three intervals run in sequence.
        wall = data["open_to_token_seconds"] + sum(data[w]["seconds"] for w in WINDOWS)
        require(wall <= number(row["health"]["seconds"]) + .05, "open and decode exceed recorded worker time")
    if trace:
        candidate = switches(labels(selection(plan))["B"])
        data["trace"] = trace_summary(out / f"{seq:03}.jsonl", case, model, pf, manifest["readers"],
                                      manifest.get("direct_span_counter", False), "coalesce-reduce" in candidate)
        # A new comparison needs explicit zeros on its control, even for chunked prefill.
        if HOST_PATHS.keys() & set(candidate):
            require(HOST_COUNTERS.keys() <= data["trace"].keys(), "missing host planner counters")
    if not mock and (not trace or "arms" in plan):
        health(row["health"], data)
    return data


def baseline(plan):
    return labels(selection(plan))["A"]


def paired_changes(seconds):
    """Compare decimal ABBA times exactly at the noise and gain thresholds."""
    values = [Fraction(str(t)) for t in seconds]
    a = [t for i, t in enumerate(values) if i % 4 in (0, 3)]
    b = [t for i, t in enumerate(values) if i % 4 in (1, 2)]
    changes = [y / x - 1 for x, y in zip(a, b, strict=True)]
    return changes, max((max(t) - min(t)) / median(t) for t in (a, b))


def slowdown(seconds):
    changes, noise = paired_changes(seconds)
    return dict(paired_slowdowns=list(map(float, changes)), median_slowdown=float(median(changes)),
                noise=float(noise), regression=median(changes) > noise)


def timing_groups(runs):
    # Between-session drift can inflate pooled noise and hide a regression in either session.
    require(len(runs) in (4, 8), "expected one or two ABBA sequences")
    yield "first ABBA", runs[:4]
    if len(runs) == 8:
        yield "repeat ABBA", runs[4:]
        yield "pooled", runs


def comparison(seconds, n, control="chunked"):
    require(len(seconds) in (4, 8), "expected one or two ABBA sequences")
    a = [s for i, s in enumerate(seconds) if i % 4 in (0, 3)]
    b = [s for i, s in enumerate(seconds) if i % 4 in (1, 2)]
    changes, spread = paired_changes(seconds)
    faster, gain = max(changes) < 0, -median(changes)
    # Preserve the numeric fields of archived summaries. Use exact ratios for decisions.
    gains = [1 - y / x for x, y in zip(a, b)]
    noise = max((max(t) - min(t)) / median(t) for t in (a, b))

    def stats(t):
        m = median(t)
        return dict(median_s=m, range_s=[min(t), max(t)], tokens_s=n / m,
                    saving_needed_s={str(r): m - n / r for r in (50, 100, 200)})

    return dict(A=stats(a), B=stats(b), gains=gains, median_gain=median(gains), noise=noise,
                faster_both=faster, clears_noise=faster and gain > spread,
                # The rule for a new default needs chunked prefill as its control.
                meets_15_percent=faster and gain >= Fraction(15, 100) if control == "chunked" else None,
                meets_50_tokens_s=n / median(b) >= 50)


def _pick_budget(results):
    if not results:
        return None
    best = min(results, key=lambda r: r["comparison"]["B"]["median_s"])["comparison"]
    return next((r["case"]["budget"] for r in results
                 if r["comparison"]["faster_both"] and r["comparison"]["B"]["median_s"] <=
                 best["B"]["median_s"] * (1 + best["noise"])), None)


def screen_timing(report, plan):
    eligible = []
    for result in report["results"]:
        groups = list(timing_groups(result["runs"]))
        result["decode_regressions"] = [
            f"{label} {window}" for label, rows in groups for window in WINDOWS
            if slowdown([r[window]["seconds"] for r in rows])["regression"]
        ]
        if plan["matrix"] != "budgets" or result["decode_regressions"]:
            continue
        if all(comparison([r["seconds"] for r in rows], result["case"]["n"])["clears_noise"]
               for _, rows in groups):
            eligible.append(result)
    if plan["matrix"] == "budgets":
        report["screen_budget_bytes"] = _pick_budget(eligible)


def summarize(data, row):
    pf = data["prefill"]
    sample = dict(arm=row["job"]["arm"], seconds=pf["seconds"], tokens_s=pf["pos"] / pf["seconds"],
                  open_s=data["open_seconds"], open_to_token_s=data["open_to_token_seconds"],
                  peak_rss_bytes=data["peak_rss_bytes"], vm_growth=row["health"]["memory_growth"],
                  lookups=sum(pf["delta"]["main"]), misses=pf["delta"]["main"][1], **pf["stats"])
    for key in WINDOWS:
        w = data[key]
        sample[key] = dict(seconds=w["seconds"], tokens_s=len(w["tokens"]) / w["seconds"],
                           misses=w["delta"]["main"][1], draft_misses=w["delta"]["draft"][1])
    if "trace" in data:
        sample["trace"] = data["trace"]
    return sample


def validate_build(build, candidate):
    for key in ("library", "f11", "f11res", "makefile", "dispatcher"):
        digest(build[key])
    for key in ("config_sha256", "model_metadata_sha256"):
        digest(build["checkpoint"][key])
    require({"kernels.metal", "kernels_dense.metal", "kernels_columns.metal", "kernels_f11_columns.metal",
             "kernels_qwen4.metal", "kernels_qwen4_columns.metal", "kernels_qwen4_gdn_columns.metal",
             "kernels_qwen4_mtp.metal"} <= build["shaders"].keys(), "incomplete shader identity")
    # Every switch in the control must also be present in the candidate.
    if "fused-reduce" in switches(candidate):
        require("kernels_qwen4_prefill_reduce.metal" in build["shaders"], "missing fused reduction shader identity")
    for value in build["shaders"].values():
        digest(value)


def record_timing(data, seen, role):
    """Reject reused measurements before screening a budget or qualifying a candidate."""
    job = {k: v for k, v in data["job"].items() if k != "index"}
    worker = suite.digest(dict(data, job=job, manifest=None, pid=None, seq=None))
    require(worker not in seen, f"duplicate timing worker in {role} worker {data['seq']}")
    seen.add(worker)
    record_decode_windows(data, seen, f"{role} worker {data['seq']}")


def record_decode_windows(data, seen, where):
    for name in WINDOWS:
        delta = data[name]["delta"]
        # Rebasing cumulative snapshots changes their low bits. Compare the measured
        # counters at nanosecond precision, independently of labels and wall time.
        key = suite.digest([delta["main"], delta["draft"], [round(float(t), 9) for t in delta["seconds"]]])
        require(key not in seen, f"duplicate decode window in {where} ({name})")
        seen.add(key)


def check(out, *, role="first", seen=None):
    if seen is None:
        seen = set()
    m = suite.load(out / "manifest.json")
    plan, source = m["plan"], m["source"]
    require((bf16.FIELD in plan) == (m["schema"] == SCHEMA), "wrong BF16 tile evidence for profile schema")
    mock = plan["matrix"] == "smoke"
    timed = plan["mode"] == "time" and not mock
    require(m["schema"] in PROFILE_POLICIES and suite.digest(m["jobs"]) == suite.digest(schedule(plan)) and
            count(m["readers"]) == 8 and
            m["compiler"].strip() and m["os_file_cache"] == "uncontrolled", "invalid plan or settings")
    require(re.fullmatch("[0-9a-f]{32}", m["session"]), "invalid session ID")
    build = m["build"]
    if "arms" in plan and plan["mode"] == "trace":
        require(digest(m["timing_library"]) != build["library"] and type(m["direct_span_counter"]) is bool and
                (m["direct_span_counter"] or "direct-span" not in plan["arms"]["B"].split("+")),
                "missing separate trace build or capabilities")
    validate_build(build, labels(selection(plan))["B"])
    digest(build["tokenizer"])
    if not mock:
        h = m["host"]
        require(h["power"] == "AC" and h["processes_listed"] is True and h["thermal_warning"] is False and
                h["local_changes"] is False and isinstance(h["chip"], str) and h["chip"].strip() and h["machine"] and h["os"] and
                count(h["memory_bytes"], 1, 2**63 - 1) and
                re.fullmatch("[0-9a-f]{40}", h["revision"]), "missing clean host identity")
        require(re.fullmatch("[0-9a-f]{40}", source["registry_revision"]) and source["tokenizer_version"],
                "missing tokenizer revision")
    require(source["keys"] == MIXES and source["reserved"] == RESERVED and source["training_sha256"] == suite.sha256_lf(TRAIN),
            "changed training mixes")
    attempts = suite.load(out / "attempts.json")
    require(len(attempts) == len(m["jobs"]), "incomplete sequence")
    results, pids, policies, predictions, spans, held = [], set(), {}, {}, {}, {}
    expected = {f"{i:03}.{ext}" for i in range(len(attempts)) for ext in
                (("json", "jsonl", "log") if plan["mode"] == "trace" else ("json", "log"))}
    require({p.name for p in out.iterdir() if re.fullmatch(r"\d+\.(jsonl?|log)", p.name)} == expected,
            "missing or unexpected run artifacts")
    for seq, row in enumerate(attempts):
        data = validate_attempt(out, m, seq, row)
        if timed:
            record_timing(data, seen, role)
        case = data["job"]["case"]
        require(data["pid"] not in pids, "reused worker")
        pids.add(data["pid"])
        read_ids(out, case, source, m["model"]["vocab"])
        require(policies.setdefault(case["context"], data["opened"]) == data["opened"], "cache settings changed")
        if data["job"]["index"] == 0:
            cycle = source["files"][input_name(case)]["cycle"]
            results.append(dict(case=case, input=dict(cycle=cycle, repeats=round(case["n"] / cycle, 1)), runs=[]))
        result = results[-1]
        pf = data["parity"][-1]["prefill"] if plan["mode"] == "parity" else data["prefill"]
        if pf["stats"]["spans"]:
            held[case["budget"]] = pf["stats"]["span_capacity"]
        if plan["mode"] == "parity":
            result["runs"].append(dict(same_open=True, calls=len(data["parity"])))
            continue
        output = [pf["token"], pf["logits"]] + [(data[k]["tokens"], data[k]["next"]) for k in ("first", "steady")]
        if "trace" in data:
            output.append(data["trace"]["jobs_by_layer_expert"])
        key = (input_name(case), case["context"], case["mtp"])
        require(predictions.setdefault(key, output) == output, "different greedy token, logits or decode")
        path = (input_name(case), case["context"], suite.digest(pf["settings"]))
        # Routes and spans fix the lookups of a path. Its misses can also depend on when the reads land.
        ran = (pf["stats"], sum(pf["delta"]["main"]))
        require(spans.setdefault(path, ran) == ran, "inconsistent layer spans or expert lookups")
        if mock:
            result["runs"].append(dict(arm=data["job"]["arm"], stats=pf["stats"],
                                       **({"trace": data["trace"]} if "trace" in data else {})))
        else:
            result["runs"].append(summarize(data, row))
        if timed and len(result["runs"]) == 4:
            result["comparison"] = comparison([r["seconds"] for r in result["runs"]], case["n"], baseline(plan))
    if plan["matrix"] == "budgets":
        # A library that ignored the byte count would time one span size under four labels.
        sizes = [held[b] for b in sorted(held)]
        require(all(a < b or a == b == case["n"] for a, b in zip(sizes, sizes[1:])), "spans do not follow the budget")
    report = dict(session=m["session"], label="mock " + plan["mode"] if mock else plan["mode"],
                  baseline=baseline(plan), switch=plan["switch"], results=results, **bf16.fields(plan))
    report["profile_schema"] = m["schema"]
    if "arms" in plan:
        report.update(arms=plan["arms"], activation="trace only" if plan["mode"] == "trace" else "unverified")
    summary = out / "summary.json"
    has_summary = summary.exists()
    saved = suite.load(summary) if has_summary else None
    if has_summary and isinstance(saved, dict):
        require(bf16.fields(plan) == bf16.fields(saved), "summary changed the BF16 tile request")
        if m["schema"] != SCHEMA:
            saved.setdefault("profile_schema", m["schema"])
    # Verify pre-screen archives exactly, but never carry their prefill-only winner forward.
    if timed and has_summary and plan["matrix"] == "budgets":
        report["screen_budget_bytes"] = _pick_budget(results)
    archived = saved == report
    if timed:
        screen_timing(report, plan)
    if has_summary:
        require(archived or saved == report, "saved summary differs from raw evidence")
    return report


def match_session(reference, other):
    bf16.match(reference["plan"], other["plan"])
    require(all(other[k] == reference[k] for k in ("schema", "build", "model", "source", "compiler", "readers")) and
            dict(other["plan"], mode="time") == reference["plan"], "experiment changed between sessions")
    require(all(other["host"][k] == reference["host"][k] for k in
                ("revision", "os", "machine", "memory_bytes", "chip", "python", "kernel", "page_size")),
            "host changed between sessions")


def confirm(out, repeat, parity_dir, *, mock=False):
    """Join two independent timing sessions and the matching same-open comparison."""
    dirs = [out, repeat, parity_dir]
    manifests = [suite.load(path / "manifest.json") for path in dirs]
    require(len({m["session"] for m in manifests}) == 3, "reused session")
    seen = set()
    reports = [check(path, role=role, seen=seen) for path, role in zip(dirs, ("first", "repeat", "parity"))]
    labels_needed = ["time", "time", "parity"]
    if mock:
        labels_needed = ["mock " + k for k in labels_needed]
    require([r["label"] for r in reports] == labels_needed, "need matching timing, repeat and parity sessions")
    require([r["session"] for r in reports] == [m["session"] for m in manifests], "session changed during confirmation")
    reference = manifests[0]
    for m in manifests[1:]:
        match_session(reference, m)
    results = []
    for i, (first, second) in enumerate(zip(reports[0]["results"], reports[1]["results"], strict=True)):
        ref = suite.load(parity_dir / f"{i:03}.json")
        expected = ref["parity"][0]["prefill"]
        spans = {r["arm"]: r["prefill"]["stats"] for r in ref["parity"]}
        require("arms" not in reference["plan"] or all(r["prefill"]["stats"] == spans[r["arm"]] for r in ref["parity"]),
                "the live and restored parity calls used different spans")
        runs = first["runs"] + second["runs"]
        for j in range(4):
            left, right = [suite.load(d / f"{4*i+j:03}.json") for d in dirs[:2]]
            for row in (left, right):
                require(row["opened"] == ref["opened"] and all(row["prefill"][k] == expected[k]
                        for k in ("token", "logits")), "cold run differs from same-open comparison")
                if "arms" in reference["plan"]:
                    require(row["prefill"]["stats"] == spans[row["job"]["arm"]], "parity spans differ from timing")
            require(left["prefill"]["stats"] == right["prefill"]["stats"] and
                    sum(left["prefill"]["delta"]["main"]) == sum(right["prefill"]["delta"]["main"]) and
                    all(left[k]["tokens"] == right[k]["tokens"] and left[k]["next"] == right[k]["next"]
                        for k in ("first", "steady")), "spans, lookups or continuation changed between sessions")
        case = first["case"]
        result = dict(case=case, input=first["input"], runs=runs)
        if not mock:
            result["comparison"] = comparison([r["seconds"] for r in runs], case["n"], baseline(reference["plan"]))
        results.append(result)
    report = dict(label="mock replay with parity" if mock else "repeated native timing with parity",
                  profile_schema=reference["schema"],
                  plan=reference["plan"], baseline=baseline(reference["plan"]),
                  sessions=[r["session"] for r in reports], results=results, **bf16.fields(reference["plan"]))
    if "arms" in reference["plan"]:
        report["activation"] = "unverified"
    if not mock:
        screen_timing(report, reference["plan"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--require-timing", action="store_true")
    parser.add_argument("--confirm", nargs=2, metavar=("REPEAT", "PARITY"), type=Path)
    args = parser.parse_args()
    try:
        result = confirm(args.directory, *args.confirm) if args.confirm else check(args.directory)
        require(not args.require_timing or args.confirm or result["label"] == "time", "needs untraced native timing")
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, IndexError, OverflowError, suite.Refused) as exc:
        sys.exit(str(exc))
