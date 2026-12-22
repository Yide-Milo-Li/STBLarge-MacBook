#!/usr/bin/env python3
"""Checks one report of the streaming MoE replay (tests/metal/cache/replay.cpp) on its own.

  check_replay_report.py REPORT --mode correct|time --pair selected|scalar|gd|batched [--rebuilt N] [--fault]

The report must have passed, describe the run that was asked for, and agree with itself: the
counters add up, the cache's counts are the simulator's wherever the two are comparable, a
correctness run compared every layer of every token it had to and found no differing byte, and a
timing run's summaries are the quantiles of the samples it holds. A run that carried a test's
fault is refused unless --fault says one was meant; check_fault_report.py judges the fault itself.
Needs only Python.
"""
import argparse
import json
import math
import re
import sys

PAIRS = {
    "selected": ("dec4w_s0", "dec4b_s0"),
    "gd": ("dec4w_s0", "dec4b_s0"),
    "batched": ("dec4w_s0", "dec4w_s0"),
    "scalar": ("scalar_s256", "scalar_s256"),
}
STAGES = ("logits", "shared_gate_up", "shared_mid", "shared_down", "shared_gate", "routed_gate_up", "routed_mid",
          "routed_down", "routed_sum", "output", "other")
METRICS = ("wall_us", "gpu_us", "batch_us", "read_wait_us", "host_us", "select_us", "lookup_us", "encode_us")
COUNTS = ("read_bytes", "hits", "prefetch_hits", "demand_misses", "late_prefetch_hits", "stalled_layers")
SIM_KEYS = ("hits", "prefetch_hits", "demand_misses", "prefetch_reads", "wasted_prefetches", "evictions")

errors = []


def need(ok, text):
    if not ok:
        errors.append(text)


def quantile(values, q):
    """Interpolated at q x (n - 1), as the replay and the Phase 2.7 reports take theirs."""
    v = sorted(values)
    pos = q * (len(v) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def close(a, b):
    # Samples and summaries are printed to three decimals.
    return abs(a - b) <= 0.0015


def check_common(r, args):
    need(r.get("schema_version") == 1 and r.get("kind") == "phase3_moe_replay", "not a phase3_moe_replay report of schema 1")
    need(r.get("status") == "passed" and r.get("passed") is True and r.get("failures") == [], "the run did not pass")
    need(r.get("mode") == args.mode, f"mode is {r.get('mode')}, expected {args.mode}")
    cfg, shape, trace, cache = r["config"], r["shape"], r["trace"], r["cache"]
    need(cfg["pair_asked"] == args.pair, f"pair asked is {cfg['pair_asked']}, expected {args.pair}")
    need((cfg["gate_up"], cfg["down"]) == PAIRS[args.pair], f"the {args.pair} pair ran {cfg['gate_up']} / {cfg['down']}")
    if args.pair == "selected":
        need(cfg["policy_qualified"] is True, "the selected pair ran on a device the policy does not qualify")
    layers, top_k = shape["layers"], shape["top_k"]
    need(layers > 0 and 0 < top_k <= 8, "the shape has no layer or no route")
    need((trace["layers"], trace["experts"], trace["top_k"]) == (layers, shape["num_experts"], top_k),
         "the trace's shape is not the run's")
    need(re.fullmatch(r"[0-9a-f]{64}", trace["sha256"]) is not None, "the trace has no SHA-256")
    batched = args.pair == "batched"
    if batched:
        need(cfg["policy_qualified"] is False, "batched ranks are experimental")
    need(r["dispatches_per_token"] == layers * (10 if batched else 2 * top_k + 8), "unexpected dispatch count")
    rounds = {"none": 0, "oracle": top_k, "previous": top_k, "lookahead": cfg["prefetch_n"]}
    need(cfg["prefetch"] in rounds and cfg["prefetch_round"] == rounds.get(cfg["prefetch"]), "the prefetch round is not the mode's")
    need(cfg["policy"] == "lru", "the policy is not lru")
    window = cfg.get("trace_window", 1)  # Original schema 1 reports always leased one layer.
    need(type(window) is int and 1 <= window <= layers, "trace window outside the layer count")
    width = cfg.get("layers_per_batch", 1)
    if type(width) is not int or not 1 <= width <= window:
        raise ValueError("layers per batch must fit the trace window")
    batches = layers + 1 if width == 1 else (layers + width - 1) // width
    need(r["batches_per_token"] == batches, "unexpected number of batches per token")
    need(window == 1 or cfg["prefetch"] == "none", "an offline window cannot also speculate")
    need(cfg["capacity"] >= top_k * window + cfg["prefetch_round"], "capacity below the trace window and prefetch round")
    need(cfg["cache_bytes"] == cfg["capacity"] * cfg["slot_bytes"], "cache_bytes is not capacity x slot_bytes")
    need(cfg["block_check"] in ("records", "full_scan"), "unknown block check")
    need(cfg["slot_wait_ms"] >= 1, "no deadline for a layer's slots")
    need((r["fault"] is not None) == bool(args.fault), "the run carried a fault that was not asked for, or none where one was")
    need(0 < cfg["tokens"] <= trace["decode_records"] and r["replayed_tokens"] == cfg["tokens"], "not every token was replayed")
    need(r["sample_expert_blocks"] >= 2 * layers, "the store's sample verification did not cover every layer")

    accesses = r["replayed_tokens"] * layers * top_k
    need(cache["lookups"] == accesses, f"{cache['lookups']} lookups, expected {accesses}")
    need(cache["hits"] + cache["prefetch_hits"] + cache["demand_misses"] == cache["lookups"], "the lookups' outcomes do not add up")
    need(cache["failed_loads"] == 0 and cache["quarantined_slots"] == 0, "a load failed or a slot was quarantined")
    need(0 < cache["peak_pinned_slots"] <= top_k * window, "pinned slots outside the trace window")
    need(cache["loads"] == cache["demand_misses"] + cache["prefetch_reads"] - cache["cancelled_reads"],
         "loads are not the demand misses and the prefetch reads that were not cancelled")
    slot = cfg["slot_bytes"]
    need(cache["loads"] * slot <= cache["read_bytes"] <= (cache["demand_misses"] + cache["prefetch_reads"]) * slot,
         "the bytes read are not between the loads' and the issued reads'")
    # Every hinted read settles at its layer's lookup, as a prefetch hit or as wasted.
    need(cache["prefetch_hits"] + cache["wasted_prefetches"] == cache["prefetch_reads"], "the prefetch reads did not all settle")
    # Only a wasted guess is cancelled, and only a cancelled read can be asked for again.
    need(cache["revived_reads"] + cache["cancelled_reads"] <= cache["wasted_prefetches"],
         "more reads were cancelled or revived than guesses were wasted")

    sim = r["simulator"]
    need(sim is not None and sim["accesses"] == accesses, "the simulator did not run the same lookups")
    comparable = cache["cancelled_reads"] == 0 and cache["revived_reads"] == 0 and cache["prefetch_skipped"] == 0
    need(r["simulator_comparable"] is comparable, "simulator_comparable disagrees with the counters")
    same = sim is not None and all(cache[k] == sim[k] for k in SIM_KEYS)
    need(r["matches_simulator"] is same, "matches_simulator disagrees with the counters")
    if comparable:
        need(same, "the cache's counts are not the simulator's")
    if cfg["prefetch"] == "none" or cfg["settle_prefetch"]:
        need(comparable, "a run that lets every read land cancelled a read or skipped a guess")
    need(cfg["settle_prefetch"] is False or (args.mode == "correct" and cfg["prefetch"] != "none"), "settle_prefetch in the wrong run")
    return layers, top_k


def check_correct(r, args, layers):
    c, cfg = r["correctness"], r["config"]
    tokens, every = cfg["tokens"], cfg["check_every"]
    need(every >= 1 and cfg["warmup_tokens"] == 0, "a correctness run has a check interval and no warm-up")
    want = sum(1 for t in range(tokens) if t % max(every, 1) == 0 or t + 1 == tokens)
    need(c["checked_tokens"] == want, f"{c['checked_tokens']} tokens checked, expected {want}")
    need(c["layers_compared"] == want * layers, "not every layer of every checked token was compared")
    need(set(c["diff_bytes"]) == set(STAGES), "the stages compared are not the expected ones")
    need(all(v == 0 for v in c["diff_bytes"].values()), f"differing bytes: {c['diff_bytes']}")
    need(c["nonfinite_output_words"] == 0, "nonfinite output words")
    need(re.fullmatch(r"[0-9a-f]{64}", c["last_output_sha256"]) is not None, "no SHA-256 of the last outputs")
    need(c["rebuilt_batches"] == args.rebuilt, f"{c['rebuilt_batches']} batches encoded again, expected {args.rebuilt}")
    need((c["stale_binding_injections"] > 0) == (args.rebuilt > 0), "stale bindings injected without the test asking, or not at all")
    need("timing" not in r, "a correctness run reports timing")
    return f"{want} tokens and {c['layers_compared']} layers compared, 0 differing bytes"


def check_time(r, args, layers, top_k):
    t, cfg = r["timing"], r["config"]
    n = cfg["tokens"] - cfg["warmup_tokens"]
    need(n > 0 and t["timed_tokens"] == n, f"{t['timed_tokens']} timed tokens, expected {n}")
    need(args.rebuilt == 0, "--rebuilt belongs to a correctness run")
    need("correctness" not in r, "a timing run reports comparisons")
    samples, summary, totals = t["samples"], t["summary"], t["totals"]
    need(set(samples) == set(METRICS) | set(COUNTS) and set(summary) == set(METRICS), "the metrics are not the expected ones")
    for name in METRICS + COUNTS:
        need(len(samples.get(name, [])) == n, f"{name} has {len(samples.get(name, []))} samples, expected {n}")
    if errors:
        return ""
    for name in METRICS:
        v, s = samples[name], summary[name]
        need(all(isinstance(x, (int, float)) and math.isfinite(x) for x in v), f"{name} has a sample that is not a finite number")
        need(close(s["p50"], quantile(v, 0.50)) and close(s["p95"], quantile(v, 0.95)), f"{name}: the quantiles are not the samples'")
        need(close(s["mean"], sum(v) / n) and close(s["min"], min(v)) and close(s["max"], max(v)), f"{name}: mean, min or max is not the samples'")
    for name in ("wall_us", "gpu_us", "batch_us", "read_wait_us", "select_us", "lookup_us", "encode_us"):
        need(min(samples[name]) >= 0, f"{name} has a negative sample")
    for i in range(n):
        wall, batch, read = samples["wall_us"][i], samples["batch_us"][i], samples["read_wait_us"][i]
        need(close(samples["host_us"][i], wall - batch - read) or abs(samples["host_us"][i] - (wall - batch - read)) <= 0.003,
             f"token {i}: host_us is not wall - batch - read wait")
        need(batch <= wall + 0.002 and read <= wall + 0.002, f"token {i}: a part is longer than the token")
        need(samples["hits"][i] + samples["prefetch_hits"][i] + samples["demand_misses"][i] == layers * top_k,
             f"token {i}: the lookups' outcomes do not add up")
        need(samples["late_prefetch_hits"][i] <= samples["prefetch_hits"][i] and samples["stalled_layers"][i] <= layers,
             f"token {i}: more late guesses than guesses, or more stalled layers than layers")
        need(samples["stalled_layers"][i] >= 1 or samples["demand_misses"][i] + samples["late_prefetch_hits"][i] == 0,
             f"token {i}: a lookup waited for a read and no layer is counted as stalled")
        # Every batch runs on the GPU inside its commit-to-completion interval, and every layer's
        # routes are selected on the host even though the trace supplies them.
        need(0 < samples["gpu_us"][i] <= batch + 0.002 and samples["select_us"][i] > 0,
             f"token {i}: no GPU time, GPU time above the batches' wall time, or no route selection")
    need(totals["accesses"] == n * layers * top_k, "the timed lookups are not tokens x layers x top_k")
    for name in ("hits", "prefetch_hits", "demand_misses", "late_prefetch_hits", "stalled_layers"):
        need(sum(samples[name]) == totals[name], f"the samples of {name} do not sum to the total")
    # The reads still under way after the last token are waited for and counted in the total.
    need(sum(samples["read_bytes"]) <= totals["read_bytes"] <= r["cache"]["read_bytes"], "the bytes read do not add up")
    need(totals["wasted_prefetch_bytes"] == totals["wasted_prefetches"] * cfg["slot_bytes"], "wasted bytes are not wasted reads x slot")
    need(totals["prefetch_reads"] <= totals["prefetch_guesses"], "more prefetch reads than guesses")
    rates, reads = t["rates"], totals["prefetch_reads"]
    want = {
        "hit_rate": totals["hits"] / totals["accesses"],
        "covered_rate": (totals["hits"] + totals["prefetch_hits"]) / totals["accesses"],
        "prefetch_accuracy": (reads - min(reads, totals["wasted_prefetches"])) / reads if reads else 0.0,
    }
    for name, value in want.items():
        need(abs(rates[name] - value) <= 1e-6, f"{name} is not the totals'")
    need(abs(rates["read_bytes_per_token"] - totals["read_bytes"] / n) <= 0.06, "read_bytes_per_token is not the totals'")
    env = r["environment"]
    need(env.get("power_source") in ("ac_power", "battery_power"), "the power source was not recorded")
    need(all(env.get(k) in ("nominal", "fair", "serious", "critical") for k in ("thermal_state_start", "thermal_state_end")),
         "the thermal state was not recorded at both ends")
    covered = (totals["hits"] + totals["prefetch_hits"]) / totals["accesses"]
    return (f"{n} tokens timed, wall p50 {summary['wall_us']['p50']:.1f} us, p95 {summary['wall_us']['p95']:.1f} us, "
            f"{covered:.1%} of lookups without a demand read")


def check_text(text, mode, pair, rebuilt=0, fault=False):
    """Checks a report's text. Returns the problems found and a one-line summary of the run."""
    args = argparse.Namespace(mode=mode, pair=pair, rebuilt=rebuilt, fault=fault)
    del errors[:]
    line = ""
    # A report names no place on the machine that made it.
    need(re.search(r"/Users/|/home/|[A-Za-z]:\\\\", text) is None, "the report holds a local path")
    try:
        r = json.loads(text)
        layers, top_k = check_common(r, args)
        line = check_correct(r, args, layers) if mode == "correct" else check_time(r, args, layers, top_k)
    except (KeyError, TypeError, ValueError) as e:
        errors.append(f"a field is missing or of the wrong type: {e!r}")
    return list(errors), line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--mode", required=True, choices=("correct", "time"))
    ap.add_argument("--pair", required=True, choices=sorted(PAIRS))
    ap.add_argument("--rebuilt", type=int, default=0, help="batches a test's stale-binding injection had encoded again")
    ap.add_argument("--fault", action="store_true", help="the run carried a test's fault and had to pass all the same")
    args = ap.parse_args()
    with open(args.report, encoding="utf-8") as f:
        text = f.read()
    _, line = check_text(text, args.mode, args.pair, args.rebuilt, args.fault)
    if errors:
        for e in errors:
            print(f"FAIL {e}", file=sys.stderr)
        print(f"check_replay_report: FAIL ({len(errors)} problems)")
        return 1
    print(f"check_replay_report: PASS ({args.mode}, {args.pair}: {line})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
