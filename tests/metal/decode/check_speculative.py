"""Reconstruct committed greedy outputs and compare matched Metal runs."""

import argparse
import hashlib
import json
import math
from pathlib import Path

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
BASE = "5fd75a05c4690fee6a98439e8b0acc18a08f31f5"
PROMPTS = {"story": 43, "code": 43, "science": 38}
EOS = {248044, 248046}
VOCAB = 248320


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def duration(value, positive=True):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def check_path(path, mode, budget):
    require(path["mode"] == mode, "path order")
    require(duration(path["setup_us"]) and duration(path["prefill_us"]), "startup")
    steps = path["rounds"]
    require(0 < len(steps) <= budget, "round count")
    tokens = [steps[0]["anchor"]]
    proposals = hits = 0
    for r in steps:
        for k in ("anchor", "proposal", "first", "next"):
            require(type(r[k]) is int and -(k == "proposal") <= r[k] < VOCAB, k)
        require(tokens[-1] == r["anchor"] and tokens[-1] not in EOS, "anchor")
        pair = mode == "mtp" and len(tokens) < budget
        require((r["proposal"] >= 0) == pair, "causal proposal or serial tail")
        accept = pair and r["first"] == r["proposal"] and r["first"] not in EOS
        require(accept is r["accepted"], "acceptance")
        tokens.append(r["first"])
        if accept:
            tokens.append(r["next"])
        else:
            require(r["first"] == r["next"], "incorrect rejection")
        proposals += pair
        hits += accept
        require(r["batches"] == 41, "submissions")
        require(duration(r["wall_us"]) and duration(r["gpu_us"]), "round time")
        require(duration(r["wait_us"], False), "storage wait")
        require(duration(r["draft_us"], pair), "draft time")
        require(pair or r["draft_us"] == 0, "charged serial draft")
        require(r["wall_us"] > r["draft_us"] + r["wait_us"], "time accounting")
    n = len(tokens) - 1
    require(n == budget or (n < budget and tokens[-1] in EOS), "output count")
    require(path["lookups"] == (len(steps) + proposals) * 40 * 8, "route count")
    require(0 <= path["misses"] <= path["lookups"], "miss count")
    require(path["read_bytes"] == path["misses"] * 4374528, "read bytes")
    totals = {
        k: sum(r[k] for r in steps)
        for k in ("wall_us", "draft_us", "gpu_us", "wait_us")
    }
    return tokens, dict(
        totals,
        prompt_us=path["prefill_us"],
        setup_us=path["setup_us"],
        rounds=len(steps),
        proposals=proposals,
        hits=hits,
        tokens=n,
        misses=path["misses"],
    )


def check(doc, shaders):
    require(
        doc["kind"] == "greedy_mtp_pair"
        and doc["status"] == "passed"
        and doc["passed"] is True,
        "failed run",
    )
    require(doc["source_revision"] == doc["expected_revision"] == REVISION, "weights")
    require(
        doc["decoder_revision"] == BASE and doc["device"] == "Apple M5 Pro", "decoder"
    )
    require(doc["shaders"] == shaders and len(shaders) == 4, "shader source")
    host = doc["host"]
    require(
        host["thermal_state_start"] == host["thermal_state_end"] == "nominal"
        and host["power_source"] == "ac_power"
        and host["low_power_mode"] is False,
        "power or temperature",
    )
    memory = doc["memory"]
    require(len(memory) == 8, "memory sample count")
    for s in memory:
        require(all(type(v) is int and v >= 0 for v in s.values()), "memory sample")
        require(
            s["pressure"] == 1 and s["device_bytes"] <= s["recommended_bytes"] > 0,
            "pressure",
        )
        for k in ("swapins", "swapouts"):
            require(s[k] == memory[0][k], "swap")
    require(doc["case"] in PROMPTS and doc["prompt"] == PROMPTS[doc["case"]], "prompt")
    require(doc["capacity"] == 2048 and doc["budget"] == 96, "configuration")
    require(doc["order"] in ("ab", "ba") and len(doc["paths"]) == 2, "order")
    entries = {}
    for k, path in zip(doc["order"], doc["paths"], strict=True):
        mode = "serial" if k == "a" else "mtp"
        entries[mode] = check_path(path, mode, doc["budget"])
    tokens, base = entries["serial"]
    generated, candidate = entries["mtp"]
    require(tokens == generated, "greedy continuation differs")
    require(
        doc["compared_words"] == (doc["prompt"] + base["tokens"]) * VOCAB,
        "logit coverage",
    )
    return tokens, base, candidate


def summary(rows):
    a, b = [{k: sum(row[i][k] for row in rows) for k in rows[0][i]} for i in (1, 2)]
    print(
        f"{a['tokens']} tokens, accepted {b['hits']}/{b['proposals']}, {b['rounds']} rounds"
    )
    for label, path in (("serial", a), ("mtp", b)):
        print(f"{label} {1e6 * path['tokens'] / path['wall_us']:.3f} tokens/s")
    for label, fields in (
        ("decode", ("wall_us",)),
        ("with prompt", ("wall_us", "prompt_us")),
        ("with setup", ("wall_us", "prompt_us", "setup_us")),
    ):
        print(f"{label} {sum(a[k] for k in fields) / sum(b[k] for k in fields):.4f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--shaders", nargs=4, required=True, type=Path)
    args = parser.parse_args()
    shaders = [hashlib.sha256(f.read_bytes()).hexdigest() for f in args.shaders]
    results, by_case = {}, {}
    for report in args.reports:
        doc = json.loads(report.read_text())
        row = check(doc, shaders)
        case = doc["case"]
        key = case, doc["order"]
        require(key not in results, "duplicate run")
        require(by_case.setdefault(case, row[0]) == row[0], "order changed output")
        results[key] = row
        print(*key)
        summary([row])
    if len(results) > 1:
        require(
            set(results) == {(c, o) for c in PROMPTS for o in ("ab", "ba")},
            "incomplete sweep",
        )
        print("All matched pairs")
        summary(list(results.values()))


if __name__ == "__main__":
    main()
