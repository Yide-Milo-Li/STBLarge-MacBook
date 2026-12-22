#!/usr/bin/env python3
"""The cases of the replay's fault suite and the check of each case's report.

  check_fault_report.py SUITE_DIR

run_replay_faults.py runs the cases and writes SUITE_DIR/summary.json beside their reports; this
checks such a directory again from its files alone: every report is the one the summary names (by
SHA-256), ended as its case must, and says so in the terms the case fixes.

The replay must also refuse a fault it cannot stage, and a fault where none belongs.

A case that must fail has one failure, which names the token, the layer, the stage and the expert,
and a "fault" object that shows the cache afterwards: no slot left pinned, awaited or quarantined,
and the same expert loading again with the store's bytes. A case that must pass (a stall inside the
deadline, a cancelled read asked for again) passes every check of check_replay_report.py too.
Needs only Python.
"""
import hashlib
import json
import os
import re
import sys

import check_replay_report

TOKENS = 8
FAULT_TOKEN = 3
STALL_MS = 300
DEADLINE_MS = 200
LATE_STALL_MS = 1500
PINNED_TOKEN = 2
REVIVE_TOKEN = 2
REVIVE_MS = 1000
REVIVE_GUESSES = 8


def suite_cases(layer, capacity, pinned_capacity, revive_capacity, revive_ms=REVIVE_MS, prefetch_fault=False):
    """Every case: its name, its fault, its trace and kernel file, its options and its exit status.
    revive_ms is how long the revived read is stalled: longer than one token of the replay.
    prefetch_fault adds the failure with guesses outstanding, which suites archived before it do not hold."""
    def correct(cap, *more):
        return ["--mode", "correct", "--tokens", str(TOKENS), "--check-every", "1", "--capacity", str(cap), *more]

    def one(name, fault, status, *more):
        return {"name": name, "fault": fault, "trace": "plain", "kernels": "pinned", "exit": status,
                "args": correct(capacity, *more)}

    cases = [
        one("control", None, 0),
        one("read-error", f"read_error:{FAULT_TOKEN}:{layer}", 1),
        one("short-read", f"short_read:{FAULT_TOKEN}:{layer}", 1),
        one("flip-gate-up", f"flip:{FAULT_TOKEN}:{layer}:0", 1),
        one("flip-down", f"flip:{FAULT_TOKEN}:{layer}:1", 1),
        one("stall", f"stall:{FAULT_TOKEN}:{layer}:{STALL_MS}", 0),
        one("stall-past-deadline", f"stall:{FAULT_TOKEN}:{layer}:{LATE_STALL_MS}", 1, "--slot-wait-ms", str(DEADLINE_MS)),
        {"name": "all-pinned", "fault": f"pinned:{PINNED_TOKEN}", "trace": "plain", "kernels": "pinned", "exit": 1,
         "args": correct(pinned_capacity)},
        # Token T is left uncompared (its comparison would outlast the stalled read) and T + 1 is the last.
        {"name": "revived-read", "fault": f"revive:{REVIVE_TOKEN}:{layer}:{revive_ms}", "trace": "lookahead", "kernels": "pinned", "exit": 0,
         "args": ["--mode", "correct", "--tokens", str(REVIVE_TOKEN + 2), "--check-every", str(REVIVE_TOKEN + 2),
                  "--capacity", str(revive_capacity), "--prefetch", f"lookahead:{REVIVE_GUESSES}", "--no-settle"]},
        {"name": "kernel-file-time", "fault": None, "trace": "plain", "kernels": "altered", "exit": 1, "pair": "selected",
         "args": ["--mode", "time", "--tokens", str(TOKENS), "--warmup", "2", "--capacity", str(capacity)]},
        {"name": "kernel-file-correct", "fault": None, "trace": "plain", "kernels": "altered", "exit": 1, "pair": "selected",
         "args": correct(capacity)},
    ]
    if prefetch_fault:
        cases.append(one("read-error-with-prefetch", f"read_error:{FAULT_TOKEN}:0", 1, "--prefetch", "oracle"))
    return cases


def refusal_cases(layer, capacity):
    """Runs the replay must refuse: bad usage (exit 2, no report), and faults it cannot stage (exit 1,
    with a report whose one failure says why)."""
    base = ["--mode", "correct", "--tokens", str(TOKENS), "--check-every", "1", "--capacity", str(capacity)]
    read_error = ["--fault", f"read_error:{FAULT_TOKEN}:{layer}"]
    revive = ["--fault", f"revive:{REVIVE_TOKEN}:{layer}"]

    def refusal(name, status, args, failure=None, trace="plain"):
        return {"name": name, "exit": status, "trace": trace, "args": args, "failure": failure}

    return [
        refusal("refuse-unknown-fault", 2, base + ["--fault", f"melt:{FAULT_TOKEN}:{layer}"]),
        refusal("refuse-fault-without-layer", 2, base + ["--fault", f"read_error:{FAULT_TOKEN}"]),
        refusal("refuse-fault-in-time-mode", 2, ["--mode", "time", "--tokens", str(TOKENS), "--warmup", "2", "--capacity",
                                                 str(capacity)] + read_error),
        refusal("refuse-read-fault-with-prefetch", 2, base + ["--prefetch", "oracle"] + read_error),
        refusal("refuse-revive-without-lookahead", 2, base + revive),
        refusal("refuse-fault-past-the-run", 1, base + ["--fault", f"read_error:{TOKENS}:{layer}"],
                r"fault_setup: --fault names a token or a layer the run does not have"),
        refusal("refuse-flip-of-a-third-block", 1, base + ["--fault", f"flip:{FAULT_TOKEN}:{layer}:2"],
                r"fault_setup: a slot has no block 2"),
        refusal("refuse-revive-on-a-compared-token", 1, base + ["--prefetch", f"lookahead:{REVIVE_GUESSES}", "--no-settle"] + revive,
                rf"fault_setup: a revive fault needs token {REVIVE_TOKEN} left uncompared and token {REVIVE_TOKEN + 1} compared, as .*",
                "lookahead"),
        refusal("refuse-pins-in-a-cold-cache", 1, base + ["--fault", "pinned:0"],
                r"fault_setup: the cache still has \d+ free slots at token 0: a miss would take one\. Lower --capacity"),
    ]


def check_refusal(case, status, text):
    """The problems of one refused run: its exit status and, where it wrote a report, the report."""
    errors = [] if status == case["exit"] else [f"exit status {status}, expected {case['exit']}"]
    if case["exit"] == 2:
        if text is not None:
            errors.append("a run refused for its usage wrote a report")
        return errors
    try:
        r = json.loads(text)
        if r["status"] != "failed" or r["passed"] is not False or len(r["failures"]) != 1:
            errors.append("the run did not fail with one failure")
        elif re.fullmatch(case["failure"], r["failures"][0]) is None:
            errors.append(f"wrong failure: {r['failures'][0]}")
        if r["fault"] is None or r["fault"]["armed"] is not False or r["fault"]["fired"] != 0 or r["cache"]["failed_loads"] != 0:
            errors.append("the refused fault found a target, fired or failed a load")
    except (KeyError, TypeError, ValueError, IndexError) as e:
        errors.append(f"a field is missing or of the wrong type: {e!r}")
    return errors


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def check_case(case, text, ctx):
    """The problems of one case's report. ctx: pair, capacities, the kernel files' hashes, and the
    control's report once it passed."""
    errors = []

    def need(ok, what):
        if not ok:
            errors.append(what)

    name, asked = case["name"], case["fault"]
    try:
        r = json.loads(text)
        need(r.get("schema_version") == 1 and r.get("kind") == "phase3_moe_replay", "not a phase3_moe_replay report of schema 1")
        need(re.search(r"/Users/|/home/|[A-Za-z]:\\\\", text) is None, "the report holds a local path")
        cfg, cache, fault = r["config"], r["cache"], r["fault"]
        pair = case.get("pair", ctx["pair"])
        need(cfg["pair_asked"] == pair, f"pair asked is {cfg['pair_asked']}, expected {pair}")
        need(r["mode"] == case["args"][1], "the mode is not the case's")
        need((fault is None) == (asked is None), "the report's fault is not the case's")

        if case["kernels"] == "altered":
            # The policy takes the qualified pair only from the pinned kernel file.
            need(r["status"] == "failed" and r["passed"] is False and len(r["failures"]) == 1, "the run did not fail with one failure")
            need(r["kernel_sha256"] == ctx["altered_sha256"] and r["kernel_sha256"] != ctx["pinned_sha256"],
                 "the run did not compile the altered kernel file")
            need(re.fullmatch(r"setup: the device policy fell back to \S+ / \S+ for this device and shape; a run asked for the "
                              r"selected pair is refused", r["failures"][0]) is not None, f"wrong failure: {r['failures'][:1]}")
            need(r["replayed_tokens"] == 0 and cache["lookups"] == 0, "tokens were replayed on the altered kernels")
            return errors

        want_capacity = int(case["args"][case["args"].index("--capacity") + 1])
        need(cfg["capacity"] == want_capacity, f"capacity {cfg['capacity']}, expected {want_capacity}")
        if case["exit"] == 0:
            found, _ = check_replay_report.check_text(text, "correct", pair, 0, asked is not None)
            errors.extend(found)
        if asked is None:
            return errors

        kind = asked.split(":")[0]
        need(fault["asked"] == asked and fault["kind"] == kind, f"the fault is {fault['asked']}, expected {asked}")
        need(fault["expect"] == ("pass" if case["exit"] == 0 else "fail"), "the report expects another end than the case")
        need(fault["armed"] is True, "the fault found no target")
        layer, expert, token = fault["layer"], fault["expert"], fault["token"]
        want_token = int(asked.split(":")[1])
        # A read fault waits for the first token from the one asked for in which its layer needs a read.
        need(token == want_token or (token > want_token and kind not in ("pinned", "revive")),
             f"the fault acted in token {token}, asked for {want_token}")
        if kind != "pinned":
            need(layer == int(asked.split(":")[2]), "the fault acted in another layer than asked")
        need(re.fullmatch(r"[^/\\]+", fault["file"]) is not None, "the fault's file is not a bare name")
        after, seen = fault["after"], fault["observed"]

        if case["exit"] == 0:
            need(r["status"] == "passed" and fault["replay_failed"] is False and after is None, "the run did not go on to its end")
            need(fault["fired"] == 1 and fault["token_checked"] is True, "the faulted read did not begin once, or its token was not compared")
            if kind == "stall":
                need(seen["read_wait_ms"] >= 0.9 * fault["arg"] and fault["arg"] == STALL_MS, "the token did not wait for the stalled read")
                control = ctx.get("control")
                need(control is not None, "no control run to compare the outputs with")
                if control is not None:
                    need(r["correctness"]["last_output_sha256"] == control["correctness"]["last_output_sha256"],
                         "the outputs are not the control's")
                    need(all(cache[k] == control["cache"][k] for k in ("lookups", "hits", "demand_misses", "evictions", "loads", "read_bytes")),
                         "the cache's counts are not the control's")
            if kind == "revive":
                need(seen["read_started_before_lookup"] is True, "the guess's read was not under way before its layer's lookup")
                need(seen["revived_reads"] >= 1 and cache["revived_reads"] == seen["revived_reads"], "no cancelled read was asked for again")
                need(seen["late_hits"] >= 1, "the token after the guess found no slot still loading")
                need(cfg["prefetch"] == "lookahead" and cfg["settle_prefetch"] is False, "not a look-ahead run that lets reads race")
                need(cache["failed_loads"] == 0, "a load failed")
            return errors

        need(r["status"] == "failed" and r["passed"] is False, "the run did not fail")
        need(len(r["failures"]) == 1, f"{len(r['failures'])} failures, expected the fault's alone: {r['failures']}")
        need(fault["replay_failed"] is True and fault["failed_token"] == token and r["replayed_tokens"] == token,
             "the run did not stop in the fault's token")
        need(fault["fired"] == (0 if kind == "pinned" else 1), f"{fault['fired']} faulted reads began")
        record = r["trace"]["prefill_records"] + token
        where = rf"replay: token at position {r['trace']['first_position'] + record} \(record {record}\), layer {layer}, stage "
        key = rf"layer {layer} expert {expert}"
        slot = r"slot \d+ generation \d+"
        at = rf"file {re.escape(fault['file'])} offset "
        offset, slot_bytes = fault["file_offset"], cfg["slot_bytes"]
        if kind == "read_error":
            message = where + rf"load: {key}: read failed for {slot}, {at}{offset}: injected read error"
        elif kind == "short_read":
            need(0 < fault["arg"] < slot_bytes, "the cut is not inside the slot")
            message = where + rf"load: {key}: read failed for {slot}, {at}{offset + fault['arg']}: short read: {fault['arg']} of {slot_bytes} bytes"
        elif kind == "flip":
            block = int(asked.split(":")[3])
            need(fault["block_offset"] <= fault["arg"] < slot_bytes, "the flipped byte is not in the block")
            message = (where + rf"load: {key}: crc failed for {slot}, {at}{offset + fault['block_offset']}: "
                       rf"block {block} has CRC32C \d+, the store records \d+")
        elif kind == "stall":
            need(fault["arg"] == LATE_STALL_MS and cfg["slot_wait_ms"] == DEADLINE_MS, "not the stall and the deadline of the case")
            message = where + rf"load: timed out: {key}: still loading into slot \d+ after {cfg['slot_wait_ms']} ms"
        else:
            message = (where + rf"acquire: no slot can be taken for the demand read of {key}: all {cfg['capacity']} are pinned, "
                       r"awaited, held, loading or quarantined")
        need(re.fullmatch(message, r["failures"][0]) is not None, f"wrong failure: {r['failures'][:1]}")

        need(after is not None, "the cache was not inspected after the failure")
        if after is None:
            return errors
        need(after["busy_slots"] == 0 and after["quarantined_slots"] == 0, "a slot stayed pinned, awaited, held or quarantined")
        need(after["recovered"] is True and after["recovered_bytes_equal"] is True and after["recovery_error"] == "",
             "the expert did not load again with the store's bytes")
        need(cache["failed_loads"] == after["failed_loads"] and cache["quarantined_slots"] == 0, "the cache's counts moved after the inspection")
        if kind in ("read_error", "short_read", "flip"):
            need(after["failed_loads"] == 1 and after["key_cached"] is False and after["late_read_ready"] is False,
                 "the failed load was not counted once, or its slot kept the expert")
        elif kind == "stall":
            need(after["failed_loads"] == 0 and after["key_cached"] is True and after["late_read_ready"] is True,
                 "the late read did not land as a ready slot")
        else:
            need(after["failed_loads"] == 0 and after["key_cached"] is False, "a load failed, or the expert got a slot")
            need(seen["pinned_slots"] == cfg["capacity"] and seen["evictions_while_pinned"] == 0,
                 "not every slot was pinned, or one was evicted while pinned")
    except (KeyError, TypeError, ValueError, IndexError) as e:
        errors.append(f"a field is missing or of the wrong type: {e!r}")
    return errors


def check_suite(directory):
    """Checks a suite directory against its summary. Returns (problems, cases checked)."""
    problems = []
    with open(os.path.join(directory, "summary.json"), encoding="utf-8") as f:
        text = f.read()
    summary = json.loads(text)
    if summary.get("schema_version") != 1 or summary.get("kind") != "phase3_replay_faults":
        return ["summary.json is not a phase3_replay_faults summary of schema 1"], 0
    if re.search(r"/Users/|/home/|[A-Za-z]:\\\\", text) is not None:
        problems.append("the summary holds a local path")
    p = summary["parameters"]
    cases = suite_cases(p["layer"], p["capacity"], p["pinned_capacity"], p["revive_capacity"], p["revive_ms"],
                        p.get("prefetch_fault", False))
    ctx = {"pair": p["pair"], "pinned_sha256": summary["kernel_sha256"], "altered_sha256": summary["altered_kernel_sha256"]}
    listed = {c["name"]: c for c in summary["cases"]}
    if sorted(listed) != sorted(c["name"] for c in cases):
        problems.append("the summary's cases are not the suite's")
    for case in cases:
        entry = listed.get(case["name"])
        if entry is None:
            continue
        with open(os.path.join(directory, entry["report"]), "rb") as f:
            data = f.read()
        found = []
        if sha256_hex(data) != entry["report_sha256"]:
            found.append("the report is not the one the summary names")
        if entry["exit_status"] != case["exit"] or entry["fault"] != case["fault"] or entry["args"] != case["args"]:
            found.append("the summary's exit status, fault or options are not the case's")
        report_text = data.decode("utf-8")
        found += check_case(case, report_text, ctx)
        if case["name"] == "control" and not found:
            ctx["control"] = json.loads(report_text)
        problems += [f"{case['name']}: {e}" for e in found]
    refusals = refusal_cases(p["layer"], p["capacity"])
    refused = {c["name"]: c for c in summary["refusals"]}
    if sorted(refused) != sorted(c["name"] for c in refusals):
        problems.append("the summary's refusals are not the suite's")
    for case in refusals:
        entry = refused.get(case["name"])
        if entry is None:
            continue
        found = [] if entry["args"] == case["args"] else ["the summary's options are not the case's"]
        report_text = None
        if entry["report"] is not None:
            with open(os.path.join(directory, entry["report"]), "rb") as f:
                data = f.read()
            if sha256_hex(data) != entry["report_sha256"]:
                found.append("the report is not the one the summary names")
            report_text = data.decode("utf-8")
        found += check_refusal(case, entry["exit_status"], report_text)
        problems += [f"{case['name']}: {e}" for e in found]
    if summary.get("passed") is not True or summary.get("protected_reports_unchanged") is not True:
        problems.append("the summary does not say the suite passed with the earlier reports unchanged")
    return problems, len(cases) + len(refusals)


def main():
    if len(sys.argv) != 2:
        print("usage: check_fault_report.py SUITE_DIR", file=sys.stderr)
        return 2
    try:
        problems, count = check_suite(sys.argv[1])
    except (OSError, ValueError, KeyError, TypeError) as e:
        problems, count = [f"unreadable suite: {e!r}"], 0
    for e in problems:
        print(f"FAIL {e}", file=sys.stderr)
    if problems:
        print(f"check_fault_report: FAIL ({len(problems)} problems)")
        return 1
    print(f"check_fault_report: PASS ({count} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
