"""Cross-check the Qwen4 replay CLI against a small, exhaustive victim scan."""

import json
import random
import struct
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


REPLAY, TRACE_TOOL = sys.argv[1:]
SLOT_BYTES = 4374528


def crc32c(data):
    crc = 0xffffffff
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82f63b78 if crc & 1 else 0)
    return crc ^ 0xffffffff


def write_trace(path, routes, experts, prompt, *, start=0, tokens=False, bad_chain=None, bad_kind=False):
    """Write small ordered fixtures independently of the C++ reader and generator."""
    layers, k = len(routes[0]), len(routes[0][0])
    data = bytearray(struct.pack("<8s6I2Q", b"STBLRTRC", 2 if tokens else 1, 1, layers, experts, k,
                                 start, prompt, len(routes) - prompt))
    data += bytes(4 * (5 + tokens + layers * experts))
    ids = bytearray()
    for i, row in enumerate(routes):
        data += struct.pack("<II", start + i, (i >= prompt) ^ (bad_kind and i == prompt))
        if tokens:
            data += struct.pack("<ii", i + int(i == bad_chain), i + 1)
        flat = [expert for route in row for expert in route]
        record = struct.pack(f"<{layers * k}H", *flat)
        ids += record
        data += record + bytes(-len(record) % 4)
    path.write_bytes(data + struct.pack("<I", crc32c(data)))
    return crc32c(ids)


def invoke(path, *args, status=0, reason=""):
    cmd = [REPLAY, "--trace", str(path), *map(str, args)]
    result = subprocess.run(cmd, text=True, capture_output=True)
    assert result.returncode == status, (cmd, result.returncode, result.stderr)
    if status:
        assert reason in result.stderr and not result.stdout, (cmd, result)
    elif result.stdout:
        return json.loads(result.stdout)


def oracle(routes, experts, prompt, first, steady, capacity, span, policy, pool, pinned, requested, slot_bytes):
    """Keep resident keys in a dict. Scan all unprotected keys on every replacement."""
    layers, k = len(routes[0]), len(routes[0][0])
    limit = min(8 * k, experts)
    pipeline = requested and pinned >= 2 and pool >= 2
    width = min(limit, pool // 2 if pipeline else pool) if span > 8 else limit
    cache, weights = {}, Counter()
    clock = 0

    def window(start, length, step, retention, overlap):
        nonlocal clock
        stats = dict(start=start, tokens=length, pairs=length * layers * k, spans=0, leases=0, ahead_leases=0,
                     peak_union=0, peak_pinned=0, evictions=0, layers=[dict(lookups=0, misses=0) for _ in range(layers)])
        for left in range(start, start + length, step):
            stats["spans"] += 1
            for layer, counts in enumerate(stats["layers"]):
                uses = defaultdict(list)
                for i in range(left, min(left + step, start + length)):
                    for rank, expert in enumerate(routes[i][layer]):
                        uses[layer * experts + expert].append((i, layer, rank))
                order = list(uses)
                if step > 8:
                    order.sort(key=lambda key: (key not in cache, -len(uses[key]), key))
                stats["peak_union"] = max(stats["peak_union"], len(order))
                counts["lookups"] += len(order)
                previous = set()
                batch_size = width if step > 8 else len(order)
                for index in range(0, len(order), batch_size):
                    batch = order[index:index + batch_size]
                    protected = previous.union(batch)
                    stats["leases"] += 1
                    stats["ahead_leases"] += bool(previous)
                    stats["peak_pinned"] = max(stats["peak_pinned"], len(protected))
                    for key in batch:
                        if key not in cache:
                            counts["misses"] += 1
                            if len(cache) == capacity:
                                victim = min(cache.keys() - protected, key=cache.get)
                                del cache[victim]
                                stats["evictions"] += 1
                        clock += 1
                        if retention == "lru":
                            cache[key] = clock
                        else:
                            if retention == "frequency":
                                weights[key] += len(uses[key])
                            elif retention == "tail":
                                weights[key] += sum(i + 1 for i, _, _ in uses[key])
                            cache[key] = (weights[key], max(uses[key]))
                    if overlap:
                        previous = set(batch)
        stats["lookups"] = sum(c["lookups"] for c in stats["layers"])
        stats["misses"] = sum(c["misses"] for c in stats["layers"])
        stats["hits"] = stats["lookups"] - stats["misses"]
        stats["read_bytes"] = stats["misses"] * slot_bytes
        return stats

    prefill = window(0, prompt if span else 0, span or 1, policy, pipeline)
    stack = sorted(cache, key=cache.get)
    resident = Counter(key // experts for key in cache)
    cache = {key: i for i, key in enumerate(stack)}
    return dict(mode={0: "cold", 1: "token", 8: "chunked"}.get(span, "layer"), capacity=capacity,
                span_cap=span, span_capacity=min(span, prompt), retention=policy, pipeline_requested=requested,
                pipeline=pipeline, lease_width=width, prefill=prefill, resident_lru=stack,
                resident_by_layer=[resident[i] for i in range(layers)],
                first_decode=window(prompt, first, 1, "lru", False),
                steady_decode=window(prompt + first, steady, 1, "lru", False))


def hand_examples(path):
    # Layer 0 acquires 2,0,1 and layer 1 acquires 3,1,2. The first
    # decode step needs (0,0) and (1,2), then repeats both.
    routes = [[[a], [b]] for a, b in zip([2] * 6 + [1, 0, 0], [3] * 6 + [2, 1, 1])]
    routes += [[[0], [2]], [[0], [2]], [[0], [1]]]
    write_trace(path, routes, 4, 9, tokens=True)
    args = ["--capacities", 4, "--spans", 9, "--pool", 2, "--pinned-routes", 1, "--first", 1, "--steady", 2]
    report = invoke(path, *args)
    assert report["trace"]["version"] == 2
    cold, _, chunked, lru, recent, frequency, _, *fallback = report["runs"]
    assert cold["first_decode"]["misses"] == 2
    assert chunked["prefill"]["lookups"] == 8
    assert lru["resident_lru"] == [1, 7, 5, 6] and lru["resident_by_layer"] == [1, 3]
    assert lru["prefill"]["lookups"] == lru["prefill"]["misses"] == 6
    assert lru["first_decode"]["misses"] == 1 and lru["steady_decode"]["misses"] == 0
    assert recent["resident_lru"] == [1, 6, 0, 5] and recent["first_decode"]["misses"] == 0
    assert frequency["resident_lru"] != recent["resident_lru"]
    assert all(run["pipeline_requested"] and not run["pipeline"] for run in fallback)

    # Changing the decode suffix cannot change any prompt decision.
    write_trace(path, routes[:9] + [[[1], [0]]] * 3, 4, 9, tokens=True)
    changed = invoke(path, *args)["runs"]
    for before, after in zip(report["runs"], changed, strict=True):
        for key in ("prefill", "resident_lru", "resident_by_layer"):
            assert before[key] == after[key]
    assert changed[3]["first_decode"] != lru["first_decode"]

    # The first miss must skip the oldest key, a later hit in that lease.
    routes = [[[i, i + 1]] for i in range(0, 16, 2)] + [[[0, 1]], [[16, 0]], [[1, 2]]]
    write_trace(path, routes, 20, 9)
    report = invoke(path, "--capacities", 16, "--spans", 16, "--pinned-routes", 1, "--first", 1, "--steady", 1)
    lru = report["runs"][3]
    assert lru["resident_lru"] == list(range(16))
    assert lru["first_decode"]["misses"] == lru["steady_decode"]["misses"] == 1

    # In the short last span, residents 3 and 6 precede the more frequent
    # miss 8. The tie goes to 3 even though the trace visits 6 first.
    prompt = list(range(8)) * 2 + [8, 8, 8, 8, 6, 3, 8]
    write_trace(path, [[[e]] for e in prompt + [3, 8]], 12, len(prompt))
    report = invoke(path, "--capacities", 8, "--spans", 16, "--pinned-routes", 1, "--first", 1, "--steady", 1)
    assert report["runs"][3]["resident_lru"] == [1, 2, 4, 5, 7, 3, 6, 8]

    # Same four-key batches, different lease lifetimes. With overlap the
    # last four misses cannot take the oldest four keys (12..15).
    prompt = list(range(12, 16)) + list(range(12)) + list(range(16, 20))
    write_trace(path, [[[e]] for e in prompt + [12, 0]], 20, 20)
    args = ["--capacities", 16, "--spans", 20, "--first", 1, "--steady", 1]
    serial = invoke(path, *args, "--pipeline", "off", "--pool", 4)["runs"][4]
    overlap = invoke(path, *args, "--pipeline", "on", "--pool", 8)["runs"][4]
    assert serial["lease_width"] == overlap["lease_width"] == 4
    assert serial["resident_lru"] == prompt[4:]
    assert overlap["resident_lru"] == prompt[:4] + prompt[8:]
    assert serial["first_decode"]["misses"] == 1 and overlap["first_decode"]["misses"] == 0


def seeded_comparisons(path):
    rng = random.Random(60941)
    comparisons = 0
    for case in range(72):
        prompt = [9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65][case % 16]
        first, steady = rng.randint(1, 7), rng.randint(1, 9)
        layers, experts, k = rng.randint(2, 5), rng.randint(8, 40), rng.randint(1, 4)
        pinned = 1 if case % 5 == 0 else 2
        low = pinned * min(experts, k * 8)
        capacity = [low, rng.randint(low, layers * experts), layers * experts][case % 3]
        pool = [1, 2, 5, 9, experts, experts + 1][case % 6]
        spans = [16, 24] if case % 2 else [16, 32]
        routes = [[rng.sample(range(experts), k) for _ in range(layers)] for _ in range(prompt + first + steady + 2)]
        crc = write_trace(path, routes, experts, prompt, tokens=case % 3 == 0)
        report = invoke(path, "--capacities", capacity, "--spans", ",".join(map(str, spans)), "--pool", pool,
                        "--pinned-routes", pinned, "--first", first, "--steady", steady, "--slot-bytes", 17)
        assert report["trace"]["ids_crc32c"] == crc
        assert report["unused_decode_records"] == 2 and report["pool"] == min(pool, experts)
        expected = [(0, False, "lru"), (1, False, "lru"), (8, False, "lru")]
        expected += [(span, overlap, policy) for span in spans for overlap in (False, True)
                     for policy in ("lru", "recency", "frequency", "tail")]
        for run, (span, overlap, policy) in zip(report["runs"], expected, strict=True):
            want = oracle(routes, experts, prompt, first, steady, capacity, span, policy, min(pool, experts),
                          pinned, overlap, 17)
            assert run == want, (case, run, want)
            comparisons += 1
    print(f"matched {comparisons} runs against an independent victim scan")


def refusals(path):
    routes = [[[i % 9]] for i in range(19)]
    args = ["--capacities", 8, "--spans", 16, "--first", 1, "--steady", 1, "--pinned-routes", 1]
    write_trace(path, routes, 9, 17)
    for option, value in (("--capacities", "8,"), ("--spans", "16,16"), ("--first", 0), ("--steady", -1),
                          ("--pipeline", "yes"), ("--pool", "0"), ("--pinned-routes", 2**32), ("--slot-bytes", "1.5"),
                          ("--mtp", "on"), ("--prefetch", "oracle"), ("--json", path), ("--trace", path)):
        invoke(path, option, value, status=2)
    for name, value, reason in (("--spans", 8, "span"), ("--spans", 15, "span"), ("--capacities", 7, "capacity"),
                                ("--capacities", 10, "capacity"), ("--pinned-routes", 2, "capacity"),
                                ("--first", 2**32 - 1, "insufficient"), ("--steady", 2, "insufficient")):
        bad = args.copy()
        bad[bad.index(name) + 1] = value
        invoke(path, *bad, status=1, reason=reason)
    invoke(path, status=1, reason="insufficient decode")
    invoke(path, *args, "--json", path.parent, status=1, reason="cannot write")
    path.write_bytes(path.read_bytes()[:-1] + b"\x00\x00")
    invoke(path, *args, status=1, reason="bytes")
    write_trace(path, routes, 9, 17, bad_kind=True)
    invoke(path, *args, status=1, reason="kind")
    # The first decode input follows the prompt. The second follows a decode step.
    for record in (17, 18):
        write_trace(path, routes, 9, 17, tokens=True, bad_chain=record)
        invoke(path, *args, status=1, reason=f"chain at record {record}")
    write_trace(path, routes, 9, 17, start=1)
    invoke(path, *args, status=1, reason="position zero")
    for length in (0, 8):
        write_trace(path, routes, 9, length)
        invoke(path, *args, status=1, reason="complete prompt")
    for row, reason in (([0, 0], "twice"), ([9], "id"), (list(range(9)), "router limits")):
        write_trace(path, [[row]] * 19, 9, 17)
        invoke(path, *args, status=1, reason=reason)
    bad = bytearray(path.read_bytes())
    bad[-1] ^= 1
    path.write_bytes(bad)
    invoke(path, *args, status=1, reason="CRC")


def smoke(path):
    def synth(*args):
        subprocess.run([TRACE_TOOL, "synth", "--out", path, "--seed", "49", *args], check=True)

    synth("--shape", "3,16,2", "--prefill", "17", "--decode", "256", "--lookahead", "0.5")
    options = ["--capacities", 32, "--spans", 16, "--pool", 1, "--pipeline", "on"]
    scored = invoke(path, *options)
    assert scored["trace"]["lookahead1"] and scored["assumptions"]["lookahead"] == "ignored"
    assert all(not run["pipeline"] for run in scored["runs"])
    synth("--shape", "3,16,2", "--prefill", "17", "--decode", "256")
    assert invoke(path, *options)["runs"] == scored["runs"]

    synth("--shape", "40,256,8", "--prefill", "4096", "--decode", "256")
    output = path.with_suffix(".json")
    invoke(path, "--json", output)
    report = json.loads(output.read_text())
    assert report["schema"] == "qwen4-cache-replay" and report["version"] == 1 and report["trace"]["synthetic"]
    assert report["acquire_limit"] == 64 and report["pinned_routes"] == 2 and report["slot_bytes"] == SLOT_BYTES
    assert len(report["runs"]) == 57
    assert {r["capacity"] for r in report["runs"]} == {4096, 4608, 5120}
    for r in report["runs"]:
        p = r["prefill"]
        assert sum(r["resident_by_layer"]) == len(set(r["resident_lru"])) == p["misses"] - p["evictions"]
        if r["mode"] == "layer":
            assert p["spans"] == {776: 6, 1080: 4}[r["span_cap"]]
            assert p["peak_pinned"] == (128 if r["pipeline"] else 64)
            assert p["ahead_leases"] == (p["leases"] - 40 * p["spans"] if r["pipeline"] else 0)
        for start, d in ((4096, r["first_decode"]), (4224, r["steady_decode"])):
            assert d["start"] == start and d["tokens"] == 128
            assert d["lookups"] == d["hits"] + d["misses"] == 128 * 40 * 8
            assert d["read_bytes"] == d["misses"] * SLOT_BYTES
    print("checked 57 production-shape synthetic runs")


with tempfile.TemporaryDirectory() as directory:
    trace = Path(directory) / "ordered.trace"
    hand_examples(trace)
    seeded_comparisons(trace)
    refusals(trace)
    smoke(trace)
