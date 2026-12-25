"""Read instrumented application runs offline, including on hosts without a pseudo-terminal."""
import re
from statistics import median

from capacity_probe import validate_prefill
from check_prefill_profile import require, validate_build
from draft_experiment_analysis import count, digest, number
from prefill_arms import arm_settings, pair
import prefill_bf16 as bf16


def host_flags(result):
    before, after = result["preflight"]["end"], result["vm_end"]
    flags = []
    for k in ("compressions", "pageouts", "swapins", "swapouts", "swap_used_mb"):
        if after.get(k) != before[k]:
            flags.append(k)
    if after.get("pressure_level") != 1:
        flags.append("pressure")
    if result["host_end"]["power"] != "AC":
        flags.append("power")
    if any(result[k]["thermal_warning"] is not False for k in ("host", "host_end")):
        flags.append("thermal")
    if result["host_end"]["revision"] != result["host"]["revision"]:
        flags.append("revision")
    return flags


def layout(scenario):
    require(scenario in ("all", "fresh", "sessions", "cancel"), "unknown application scenario")
    if scenario in ("all", "fresh"):
        for name in ("run", "chat", "chat-zero", "http-json", "http-json-three", "http-stream", "http-stream-three"):
            yield name, ["fresh"], 3 if name in ("run", "chat") or name.endswith("-three") else 0
    if scenario in ("all", "sessions"):
        yield "http-sessions", ["start", "live", "restored", "clean", "prefix-new", "prefix-hit",
                                "prefix-changed", "prefix-original"], 0
    if scenario in ("all", "cancel"):
        for policy in ("pieces", "whole"):
            for frontend in ("chat", "http"):
                yield f"{frontend}-cancel-{policy}", ["cancel", "recover"] + (["clean"] if frontend == "http" else []), (
                    3 if policy == "pieces" else 0)


def checked_turn(turn, settings, mock, policies):
    require("pending_sha256" not in turn and "history_end" not in turn, "experimental application turn")
    cursor = count(turn["cached_tokens"])
    total = count(turn["prompt_tokens"], 1)
    require(turn["calls"], "missing application prefill calls")
    for call in turn["calls"]:
        require("requested_tokens" not in call and "segment_end" not in call, "experimental application call")
        n = count(call["length"], 1)
        require(call["offset"] == cursor and call["prefill_settings"] == settings, "wrong call offset or settings")
        cursor += n
        number(call["seconds"])
        stats = call["metal"]
        if mock:
            require(stats is None, "mock cannot provide Metal counters")
        else:
            slots = count(stats["slots"], 1)
            validate_prefill(stats, n, slots, int(settings["STBL_METAL_LAYER_PREFILL_BYTES"]) if n > 8 else 0, settings)
            policies.add((slots, stats["parallel_crc"]))
    require(cursor - turn["cached_tokens"] == count(turn["new_tokens"]) and
            total - cursor == count(turn["unfed_tokens"]), "wrong cached or new token count")
    digest(turn["prompt_sha256"])
    digest(turn["text_sha256"])
    if turn["ids"]:
        digest(turn["logits_sha256"])
        require(cursor == total and turn["position"] == total + len(turn["ids"]) - 1 and
                len(turn["continuation_logits_sha256"]) == len(turn["ids"]) - 1, "incomplete continuation")
        for value in turn["continuation_logits_sha256"]:
            digest(value)
        require(number(turn["engine_ttft_s"]) <= number(turn["ttft_s"], positive=True) <= number(turn["elapsed_s"]),
                "invalid application TTFT")
    else:
        require(turn["case"] == "cancel" and turn["ttft_s"] is None and turn["position"] == cursor < total and
                turn["pending"] == total - cursor + 1, "wrong incomplete cancellation")
    if turn["first_text_s"] is not None:
        require(turn["ttft_s"] <= number(turn["first_text_s"]) <= turn["elapsed_s"], "invalid first text time")
    if turn["case"] == "cancel":
        require(number(turn["cancel_engine_s"]) <= number(turn["cancel_ready_s"]) <= turn["elapsed_s"],
                "invalid cancellation time")


def official(report):
    # Keep legacy reports without local captures readable. Renaming the
    # scenario on an experimental file must never make it ABBA evidence.
    require("piece_experiment" not in report and "comparison" not in report and
            report.get("qualification") is not False and report.get("scenario") != "piece-experiment",
            "experimental piece policies cannot qualify an application run")
    require(report.get("completed") is True and report.get("activation") == "unverified", "incomplete application run")
    if "capture" in report:
        require(report["capture"] is True, "invalid application capture marker")
    for run in report["runs"]:
        require("piece_policy" not in run, "experimental application process")
        require(("capture" in run) == ("capture" in report), "missing application capture")
        if "capture" in run:
            entry = run["capture"]
            require(isinstance(entry, dict) and entry.get("complete") is True and
                    count(entry.get("records"), 2) == len(run["turns"]) + 1, "incomplete application capture")
            digest(entry.get("stderr_sha256"))
            digest(entry.get("trace_sha256"))
            digest(entry.get("calls_sha256"))


def checked_runs(report, mock, policies, hosts):
    official(report)
    settings = arm_settings(report["arm"], report["layer_bytes"]) | bf16.settings(report)
    rows = {}
    for run, (name, turns, chunk) in zip(report["runs"], layout(report["scenario"]), strict=True):
        bf16.match(report, run)
        require(run["name"] == name and run["exit"] == 0 and run["draft"] is bool(report["mtp"]) and
                run["chunk_s"] == chunk and run["streams_only"] is name.startswith("http") and
                run["prefill_settings"] == settings and [t["case"] for t in run["turns"]] == turns,
                "wrong application process, turns or settings")
        if not mock:
            pre = run["preflight"]
            require(pre["requested_seconds"] == 60 and number(pre["stable_seconds"]) >= 60 and
                    number(pre["waited_seconds"]) >= pre["stable_seconds"] and count(pre["samples"], 2) and
                    pre["end"]["pressure_level"] == 1 and run["flags"] == host_flags(run) == [],
                    "missing preflight or flagged application run")
            for k in ("compressions", "pageouts", "swapins", "swapouts", "swap_used_mb"):
                number(pre["end"][k])
                number(run["vm_end"][k])
            for host in (run["host"], run["host_end"]):
                require(host["power"] == "AC" and host["processes_listed"] is True and host["machine"] and
                        host["os"] and host["revision"] == report["revision"], "invalid application host")
                hosts.add((host["machine"], host["os"]))
        for turn in run["turns"]:
            checked_turn(turn, settings, mock, policies)
            streaming = "stream" in name or (name.startswith("http-cancel") and turn["case"] != "clean")
            require(turn["stream"] is streaming, "wrong streaming setting")
            if turn["case"] == "fresh":
                require(turn["new_tokens"] == report["tokens"] and not turn["cached_tokens"], "wrong fresh length")
            rows[name, turn["case"]] = turn
    return rows


def times(values):
    a, b = [values[0], values[3]], values[1:3]
    return dict(seconds=values, median_A=median(a), median_B=median(b),
                gains=[1 - y / x if x else None for x, y in zip(a, b)],
                noise=max((max(t) - min(t)) / median(t) for t in (a, b)) if min(values) > 0 else None)


def compare(reports):
    first, second, _, _ = reports
    arms = pair(first["arm"], second["arm"])
    require([r["arm"] for r in reports] == [arms[k] for k in "ABBA"], "expected application ABBA order")
    require(len({r["session"] for r in reports}) == 4 and all(re.fullmatch("[0-9a-f]{32}", r["session"])
            for r in reports), "missing or reused application session")
    # ABBA is an acquisition order. Sorting saved reports by arm cannot create a second run order.
    end = 0
    for report in reports:
        bf16.match(first, report)
        start = count(report["started_ns"], 1, 2**63 - 1)
        require(start >= end, "overlapping or reordered application sessions")
        end = count(report["finished_ns"], start + 1, 2**63 - 1)
    mock = first["backend"] == "mock"
    fields = ["backend", "scenario", "mix", "tokens", "ctx", "mtp", "tokenizer_sha256", "tokenizer_pin",
              "revision", "local_changes"]
    digest(first["tokenizer_sha256"])
    if not mock:
        validate_build(first["build"], arms["B"])
        fields.extend(["library_sha256", "stores", "shaders", "build"])
        require(first["backend"] == "metal" and first["local_changes"] is False and
                re.fullmatch("[0-9a-f]{40}", first["revision"]) and re.fullmatch("[0-9a-f]{40}", first["tokenizer_pin"]),
                "need a clean Metal build and tokenizer pin")
        require(digest(first["library_sha256"]) == first["build"]["library"] and
                first["stores"] == {k: first["build"][k] for k in ("f11", "f11res")} and
                {k.split("/")[-1]: v for k, v in first["shaders"].items()} == first["build"]["shaders"],
                "mismatched application build")
    require(all(r[k] == first[k] for r in reports for k in fields) and
            len({r["layer_bytes"] for r in reports if r["arm"] != "chunked"}) == 1,
            "application builds, budgets or inputs differ")
    policies, hosts = set(), set()
    runs = [checked_runs(r, mock, policies, hosts) for r in reports]
    # Writing calls.jsonl falls outside the prefill timer but inside time to first token.
    require(all(("capture" in r) == ("capture" in first) for r in reports), "application capture settings differ")
    require(len(policies) <= 1 and len(hosts) <= 1, "application cache settings or hosts differ")
    cache = dict(zip(("slots", "parallel_crc"), *policies)) if policies else None
    # Without MTP the saved state depends only on the tokens. With it the image also
    # holds draft costs that each process measures for itself.
    stable = () if first["mtp"] else ("history_state_sha256",)
    if stable:
        for processes in zip(*(r["runs"] for r in reports), strict=True):
            require(len({p.get("continued_state_sha256") for p in processes}) == 1, "continued application state differs")
    results = []
    for name, case in runs[0]:
        rows = [r[name, case] for r in runs]
        keys = ("stream", "how", "prompt_sha256", "prompt_tokens", "cached_tokens", "new_tokens", "unfed_tokens",
                "position", "pending", "ids", "logits_sha256", "continuation_logits_sha256", "text_sha256", *stable)
        require(all(row[k] == rows[0][k] for row in rows for k in keys), "application prompt or outputs differ")
        result = dict(name=name, case=case, new_tokens=rows[0]["new_tokens"], cached_tokens=rows[0]["cached_tokens"],
                      calls=[[c["length"] for c in row["calls"]] for row in rows])
        if not mock:
            for key in ("ttft_s", "engine_ttft_s", "first_text_s", "cancel_engine_s", "cancel_ready_s"):
                values = [r.get(key) for r in rows]
                require(all(v is None for v in values) or all(v is not None for v in values),
                        "inconsistent application timing coverage")
                if all(v is not None for v in values):
                    result[key] = times(values)
        results.append(result)
    return dict(arms=arms, backend=first["backend"], order="ABBA", results=results, activation="unverified", **bf16.fields(first),
                cache=cache, library=first.get("library_sha256"), sessions=[r["session"] for r in reports],
                limitation="Instrumented application diagnostics only. Mock timings have no performance meaning.")
