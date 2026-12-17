"""Checks a cache_sim JSON report: its schema, the run count, and that every run's figures add up.

Usage: check_sim_report.py REPORT RUNS
"""

import json
import sys


def close(a, b):
    return abs(a - b) <= 1e-6 * max(1.0, abs(b))


def main():
    path, runs = sys.argv[1], int(sys.argv[2])
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    assert r["schema"] == "stbl-cache-sim" and r["schema_version"] == 1, r["schema"]
    t = r["trace"]
    assert len(r["runs"]) == runs, (len(r["runs"]), runs)
    for run in r["runs"]:
        name = f'{run["policy"]} {run["prefetch"]}:{run["prefetch_n"]} at {run["capacity"]}'
        assert run["policy"] in ("lru", "tail", "belady"), name
        assert ("tail" in run) == (run["policy"] == "tail"), name
        assert run["tokens"] == t["decode_records"] - run["warmup_tokens"], name
        assert run["accesses"] == run["tokens"] * t["layers"] * t["top_k"], name
        assert run["hits"] + run["prefetch_hits"] + run["demand_misses"] == run["accesses"], name
        layers = run["layers"]
        assert [x["layer"] for x in layers] == list(range(t["layers"])), name
        for field in ("hits", "prefetch_hits", "demand_misses", "prefetch_reads", "wasted_prefetches"):
            assert sum(x[field] for x in layers) == run[field], (name, field)
        for x in layers:
            assert x["prefetch_reads"] == x["prefetch_hits"] + x["wasted_prefetches"], (name, x)
        if run["prefetch"] == "none":
            assert run["prefetch_reads"] == 0, name
        if run["prefetch"] == "oracle":
            assert run["wasted_prefetches"] == 0, name
            assert not run["hold_guesses"] or all(x["demand_misses"] == 0 for x in layers[1:]), name
        slot, tokens = run["slot_bytes"], run["tokens"]
        assert close(run["hit_rate"], run["hits"] / run["accesses"]), name
        assert close(run["covered_rate"], (run["hits"] + run["prefetch_hits"]) / run["accesses"]), name
        assert close(run["ssd_bytes_per_token"], (run["demand_misses"] + run["prefetch_reads"]) * slot / tokens), name
        assert close(run["demand_bytes_per_token"], run["demand_misses"] * slot / tokens), name
        assert close(run["wasted_bytes_per_token"], run["wasted_prefetches"] * slot / tokens), name
        assert close(run["stalled_layers_per_token"], run["stalled_layers"] / tokens), name
        assert run["stalled_layers"] <= run["demand_misses"], name
    print(f"{path}: {runs} runs add up")


if __name__ == "__main__":
    main()
