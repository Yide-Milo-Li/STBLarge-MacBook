"""Check a report of tests/metal/cache/test_stream.cpp without trusting its "passed" field.

Usage: check_stream_report.py REPORT [--pairs selected,scalar] [--checks records,full_scan]

The report must hold one run per block check asked for, each with every pair asked for, and in
every run: the stream opened, every route set was compared, slots were reused, no slot differed
from the store's bytes and no byte of a routed result differed from the directly loaded slots.
The pair named "selected" must be the qualified kernels, not a fallback.
"""

from __future__ import annotations

import argparse
import json
import sys

# The kernel pair Phase 2.7 qualified (GD) and the rollback pair (SS), as test_stream names them.
PAIR_KERNELS = {
    "selected": ("dec4w_s0", "dec4b_s0"),
    "gd": ("dec4w_s0", "dec4b_s0"),
    "scalar": ("scalar_s256", "scalar_s256"),
}
BLOCK_CHECKS = ("records", "full_scan")


def refuse_constant(name: str) -> None:
    raise ValueError(f"the report holds the JSON constant {name}")


def count(obj: dict, key: str) -> int:
    value = obj.get(key)
    # bool is an int in Python: a true where a count belongs is refused.
    if type(value) is not int or value < 0:
        raise ValueError(f"{key} is {value!r}, not a count")
    return value


def check_run(run: dict, pairs: list[str], route_sets: int, passes: int, top_k: int, capacity: int) -> None:
    name = run.get("block_check")
    if run.get("opened") is not True:
        raise ValueError(f"{name}: the stream did not open")
    compared = count(run, "route_sets_compared")
    if compared != route_sets * passes or compared == 0:
        raise ValueError(f"{name}: {compared} route sets compared, want {route_sets} x {passes}")
    leased = count(run, "leased_slots")
    if leased != compared * top_k:
        raise ValueError(f"{name}: {leased} leased slots for {compared} route sets of {top_k}")
    if count(run, "slot_byte_mismatches") != 0:
        raise ValueError(f"{name}: a streamed slot differs from the store's bytes")
    if count(run, "reused_slots") == 0:
        raise ValueError(f"{name}: no slot was reused")

    cache = run.get("cache")
    if not isinstance(cache, dict):
        raise ValueError(f"{name}: no cache counters")
    lookups, hits, misses = count(cache, "lookups"), count(cache, "hits"), count(cache, "demand_misses")
    loads, evictions = count(cache, "loads"), count(cache, "evictions")
    if lookups != leased or hits + misses != lookups or loads != misses:
        raise ValueError(f"{name}: counters do not add up: {cache}")
    if count(cache, "failed_loads") != 0 or count(cache, "quarantined_slots") != 0:
        raise ValueError(f"{name}: a load failed or a slot was quarantined")
    # Every load beyond the cache's capacity took another key's slot.
    if hits == 0 or evictions == 0 or evictions < loads - capacity:
        raise ValueError(f"{name}: {hits} hits and {evictions} evictions for {loads} loads into {capacity} slots")
    if count(cache, "read_bytes") == 0:
        raise ValueError(f"{name}: nothing was read")

    seen = {}
    for entry in run.get("pairs", []):
        seen[entry.get("pair")] = entry
    for pair in pairs:
        entry = seen.get(pair)
        if entry is None:
            raise ValueError(f"{name}: no result for pair {pair}")
        kernels = (entry.get("gate_up"), entry.get("down"))
        if kernels != PAIR_KERNELS[pair]:
            raise ValueError(f"{name}: pair {pair} ran {kernels}, want {PAIR_KERNELS[pair]}")
        if count(entry, "comparisons") != compared:
            raise ValueError(f"{name}: pair {pair} compared {entry.get('comparisons')} of {compared} route sets")
        for stage in ("gate_up", "mid", "down", "sum"):
            if count(entry, f"{stage}_diff_bytes") != 0:
                raise ValueError(f"{name}: pair {pair} differs in {stage}")


def check_report(report: dict, pairs: list[str], checks: list[str]) -> None:
    if report.get("schema_version") != 1 or report.get("kind") != "phase3_stream_parity":
        raise ValueError("not a phase3_stream_parity report of schema 1")
    if report.get("status") != "passed" or report.get("passed") is not True:
        raise ValueError(f"status {report.get('status')!r}")
    if report.get("failures") != []:
        raise ValueError("the report lists failures")
    shape = report.get("shape")
    if not isinstance(shape, dict):
        raise ValueError("no shape")
    top_k = count(shape, "top_k")
    route_sets, passes = count(report, "route_sets"), count(report, "passes")
    capacity = count(report, "capacity")
    if top_k == 0 or route_sets < 4 or passes == 0 or capacity < 2 * top_k:
        raise ValueError(f"top_k {top_k}, {route_sets} route sets, {passes} passes, capacity {capacity}")
    contract = report.get("contract")
    if not isinstance(contract, dict) or contract.get("ran") is not True or count(contract, "checks") < 20:
        raise ValueError(f"the slot contract checks did not run: {contract!r}")

    runs = report.get("runs")
    if not isinstance(runs, list):
        raise ValueError("no runs")
    by_check = {}
    for run in runs:
        if not isinstance(run, dict) or run.get("block_check") in by_check:
            raise ValueError("a run is malformed or repeats a block check")
        by_check[run.get("block_check")] = run
    if sorted(by_check) != sorted(checks):
        raise ValueError(f"runs for {sorted(by_check)}, want {sorted(checks)}")
    for name in checks:
        check_run(by_check[name], pairs, route_sets, passes, top_k, capacity)
    # The store was sampled by the first stream that opened.
    first = runs[0]
    if first.get("sampled_store") is not True or count(first, "sample_expert_blocks") == 0:
        raise ValueError("the store was not sampled at open")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("report")
    ap.add_argument("--pairs", default="selected,scalar")
    ap.add_argument("--checks", default="records,full_scan")
    args = ap.parse_args(argv)
    pairs = [p for p in args.pairs.split(",") if p]
    checks = [c for c in args.checks.split(",") if c]
    if not pairs or not checks or any(p not in PAIR_KERNELS for p in pairs) or any(c not in BLOCK_CHECKS for c in checks):
        print(f"check_stream_report: unknown pair or block check in {args.pairs!r} / {args.checks!r}", file=sys.stderr)
        return 2
    try:
        with open(args.report, "r", encoding="utf-8") as f:
            report = json.load(f, parse_constant=refuse_constant)
        if not isinstance(report, dict):
            raise ValueError("the report is not a JSON object")
        check_report(report, pairs, checks)
    except (OSError, ValueError) as exc:
        print(f"check_stream_report: FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"check_stream_report: PASS ({', '.join(checks)}; {', '.join(pairs)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
