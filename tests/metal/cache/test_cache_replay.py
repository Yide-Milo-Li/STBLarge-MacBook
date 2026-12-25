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
POLICIES = ("lru", "recency", "frequency", "tail")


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


def layer_capacity(length, limit, cap, tail):
    """Enumerate aligned alternatives for a single call, independently of the C++ planner."""
    maximum = min(length, limit, cap or length)
    if maximum < length:
        maximum -= maximum % 8
    if maximum <= 8:
        return 0
    spans = list(range(0, length, maximum))
    if tail and length - spans[-1] > tail:
        for width in range(maximum - maximum % 8, 8, -8):
            if 0 < length - len(spans) * width <= tail:
                return width
    return maximum


def aggregate(pieces):
    windows = [p["prefill"] for p in pieces]
    total = dict(start=0)
    for field in ("tokens", "spans", "pairs", "leases", "ahead_leases", "lookups", "hits", "misses",
                  "evictions", "read_bytes"):
        total[field] = sum(w[field] for w in windows)
    for field in ("peak_union", "peak_pinned"):
        total[field] = max(w[field] for w in windows)
    total["layers"] = [{key: sum(c[key] for c in counts) for key in ("lookups", "misses")}
                       for counts in zip(*(w["layers"] for w in windows), strict=True)]
    return total


def oracle(routes, experts, prompt, first, steady, capacity, span, policy, pool, pinned, requested, slot_bytes,
           *, calls=None, cap=0, tail=0, boundary=None):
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
        if boundary is not None:
            stats["victims"] = []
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
                                if boundary is not None:
                                    stats["victims"].append(victim)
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

    def snapshot():
        resident = Counter(key // experts for key in cache)
        return dict(resident_lru=sorted(cache, key=cache.get), resident_by_layer=[resident[i] for i in range(layers)])

    run = dict(capacity=capacity, retention=policy, pipeline_requested=requested)
    if calls is None:
        run.update(mode={0: "cold", 1: "token", 8: "chunked"}.get(span, "layer"),
                   span_cap=span, span_capacity=min(span, prompt), pipeline=pipeline, lease_width=width,
                   prefill=window(0, prompt if span else 0, span or 1, policy, pipeline))
    else:
        pieces, start = [], 0
        for mode, length in calls:
            actual = layer_capacity(length, span, cap, tail) if mode == "layer" else 0
            step, overlap = actual or 8, bool(actual and pipeline)
            stats = window(start, length, step, policy, overlap)
            pieces.append(dict(requested_mode=mode, mode="layer" if actual else "chunked",
                               span_capacity=actual, lease_width=width if actual else limit, pipeline=overlap,
                               span_lengths=[min(step, length - i) for i in range(0, length, step)],
                               prefill=stats, **snapshot()))
            start += length
        assert start == prompt
        run.update(mode="schedule", production_retention=policy == "lru", span_limit=span, span_cap=cap,
                   short_tail=tail, pieces=pieces, prefill=aggregate(pieces))
    run.update(snapshot())
    if boundary:
        # Sort only the final residents. Python's stable sort leaves all
        # keys absent from the suffix in the scheduler's original order.
        last = {layer * experts + expert: (i, layer, rank)
                for i in range(prompt - boundary, prompt)
                for layer, row in enumerate(routes[i]) for rank, expert in enumerate(row)}
        run["resident_lru"].sort(key=lambda key: last.get(key, ()))
    cache = {key: i for i, key in enumerate(run["resident_lru"])}
    run["first_decode"] = window(prompt, first, 1, "lru", False)
    run["steady_decode"] = window(prompt + first, steady, 1, "lru", False)
    return run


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


def scheduled_examples(path):
    write_trace(path, [[[3]]] * 10, 8, 8)
    args = ["--capacities", 8, "--pinned-routes", 1, "--spans", 16, "--first", 1, "--steady", 1]
    repeated = invoke(path, *args, "--schedule", "chunked:4,chunked:4")
    for run in repeated["runs"]:
        assert run["prefill"]["lookups"] == 2 and run["prefill"]["misses"] == 1
        assert [p["prefill"]["start"] for p in run["pieces"]] == [0, 4]
        assert run["first_decode"]["misses"] == 0

    # The same last eight tokens still use layer ordering in an unsplit
    # call, but form a chunked forward when they are a separate call.
    prompt = list(range(8)) * 2 + [8, 8, 8, 8, 6, 3, 8, 8]
    write_trace(path, [[[e]] for e in prompt + [3, 8]], 12, len(prompt))
    args = ["--capacities", 8, "--spans", 16, "--first", 1, "--steady", 1, "--pinned-routes", 1,
            "--pipeline", "off"]
    whole = invoke(path, *args, "--schedule", "layer:24")["runs"][0]
    split = invoke(path, *args, "--schedule", "layer:16,layer:8")["runs"][0]
    forced = invoke(path, *args, "--schedule", "layer:16,chunked:8")["runs"][0]
    assert whole["pieces"][0]["span_lengths"] == [16, 8]
    assert whole["resident_lru"] == [1, 2, 4, 5, 7, 3, 6, 8]
    assert split["resident_lru"] == forced["resident_lru"] == [1, 2, 4, 5, 7, 8, 6, 3]
    assert split["pieces"][1] == dict(forced["pieces"][1], requested_mode="layer")
    assert split["pieces"][1]["prefill"]["misses"] == 1

    # Only the current span or tile can contribute scores. Changing the
    # rest of the prompt or future decode routes must leave earlier results intact.
    rng = random.Random(7192)
    routes = [[rng.sample(range(12), 2) for _ in range(3)] for _ in range(66)]
    args = ["--capacities", 24, "--spans", 25, "--schedule", "layer:33,chunked:9,layer:17,chunked:1",
            "--first", 3, "--steady", 3, "--span-cap", 24, "--short-tail", 1]
    write_trace(path, routes, 12, 60, tokens=True)
    before = invoke(path, *args)
    output = path.with_suffix(".json")
    invoke(path, *args, "--json", output)
    assert json.loads(output.read_text()) == before
    assert set(before) == {"schema", "version", "trace", "assumptions", "slot_bytes", "pinned_routes",
                           "pool", "acquire_limit", "unused_decode_records", "runs"}
    assert before["runs"][0]["pieces"][0]["span_lengths"] == [16, 16, 1]
    assert before["runs"][0]["pieces"][1]["span_lengths"] == [8, 1]
    for cut in (33, 60, 63):
        write_trace(path, routes[:cut] + [[[0, 1]] * 3] * (66 - cut), 12, 60, tokens=True)
        after = invoke(path, *args)
        for old, new in zip(before["runs"], after["runs"], strict=True):
            assert old["pieces"][0] == new["pieces"][0]
            if cut >= 60:
                for key in ("pieces", "prefill", "resident_lru", "resident_by_layer"):
                    assert old[key] == new[key]
            if cut == 63:
                assert old["first_decode"] == new["first_decode"]
        assert before["runs"] != after["runs"]

    # Compare the v1 control and layer runs directly with a single call.
    write_trace(path, routes, 12, 60, tokens=True)
    args = ["--capacities", 24, "--spans", 16, "--first", 3, "--steady", 3]
    old = invoke(path, *args)
    for mode, legacy in (("chunked", old["runs"][2:3]), ("layer", old["runs"][3:])):
        new = invoke(path, *args, "--schedule", f"{mode}:60")
        assert old["version"] == 1 and new["version"] == 2
        assert old["trace"] == new["trace"] and old["assumptions"] == new["assumptions"]
        for prior, current in zip(legacy, new["runs"][:len(legacy)], strict=True):
            for key in ("capacity", "retention", "prefill", "resident_lru", "resident_by_layer",
                        "first_decode", "steady_decode"):
                assert prior[key] == current[key]


def scheduled_comparisons(path):
    rng = random.Random(40961)
    lengths = [1, 7, 8, 9, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 2051, 2052, 2053]
    comparisons = 0
    for case in range(48):
        # Repeated lengths and non-aligned offsets exercise both directions
        # of the mode switch and the restart of grouping at a call boundary.
        sizes = [lengths[case % len(lengths)]]
        if case >= 4:
            sizes.extend(rng.choices([1, 7, 8, 9, 16, 17, 23, 32, 47], k=case % 6 + 1))
        calls = [("chunked" if (case + i) % 4 == 1 else "layer", n) for i, n in enumerate(sizes)]
        prompt, first, steady = sum(sizes), rng.randint(1, 5), rng.randint(1, 7)
        layers, experts, k = rng.randint(2, 4), rng.randint(8, 32), rng.randint(1, 3)
        pinned, pool = (1 if case % 5 == 0 else 2), rng.choice([1, 2, 7, 13, experts, experts + 1])
        capacity = pinned * min(8 * k, experts)
        cap = [0, 1, 15, 23, 24, 63, 2**32 - 1][case % 7]
        tail = [0, 1, 8, 16, 32, 64, 128, 2**32 - 1][case % 8]
        spans = [rng.choice([8, 9, 16, 31, 48]), 257]
        routes = [[rng.sample(range(experts), k) for _ in range(layers)] for _ in range(prompt + first + steady + 1)]
        crc = write_trace(path, routes, experts, prompt, tokens=case % 2 == 0)
        result = invoke(path, "--schedule", ",".join(f"{mode}:{n}" for mode, n in calls),
                        "--capacities", capacity, "--spans", ",".join(map(str, spans)), "--span-cap", cap,
                        "--short-tail", tail, "--pool", pool, "--pinned-routes", pinned,
                        "--first", first, "--steady", steady, "--slot-bytes", 29)
        assert result["schema"] == "qwen4-cache-replay" and result["version"] == 2
        assert result["trace"]["ids_crc32c"] == crc and result["unused_decode_records"] == 1
        expected = [(s, p, r) for s in spans for p in (False, True) for r in POLICIES]
        for run, (span, requested, policy) in zip(result["runs"], expected, strict=True):
            want = oracle(routes, experts, prompt, first, steady, capacity, span, policy, min(pool, experts),
                          pinned, requested, 29, calls=calls, cap=cap, tail=tail)
            assert run == want, (case, calls, run, want)
            comparisons += 1
    print(f"matched {comparisons} scheduled runs against an independent victim scan")


def boundary_examples(path):
    # Layer 0's key 0 was used at the very last position, but layer 1
    # displaced it. Reordering may evict 7 sooner and must never restore 0.
    routes = [[[a], [b]] for a, b in zip([2] * 6 + [1, 0, 0], [3] * 6 + [2, 1, 1])]
    routes += [[[0], [3]], [[1], [2]], [[0], [3]]]
    write_trace(path, routes, 4, 9, tokens=True)
    args = ["--capacities", 4, "--spans", 9, "--pool", 2, "--pinned-routes", 1, "--first", 1, "--steady", 2,
            "--schedule", "layer:9", "--pipeline", "off"]
    report = invoke(path, *args, "--boundary-tails", "3,1,9")
    control, group = report["runs"]
    assert control["pieces"][0]["prefill"]["victims"] == [2, 1]
    assert group["pieces"][0]["prefill"]["victims"] == [2, 0]
    lru, three, one, whole = group["policies"]
    assert lru["resident_lru"] == [1, 7, 5, 6] and one["resident_lru"] == [1, 7, 6, 5]
    assert whole["resident_lru"] == three["resident_lru"] == [7, 1, 6, 5]
    assert three["vs_chunked"] == dict(common=3, run_only=1, control_only=1, common_positions_changed=0)
    assert lru["first_decode"]["victims"] == one["first_decode"]["victims"] == [1]
    assert three["first_decode"]["victims"] == [7, 1]
    assert lru["steady_decode"]["victims"] == [5] and one["steady_decode"]["victims"] == [6, 5]
    legacy, recent = invoke(path, *args)["runs"][:2]
    assert set(recent["resident_lru"]) != set(whole["resident_lru"])
    assert legacy["prefill"] == group["prefill"]
    assert invoke(path, *args, "--boundary-tails", 1)["runs"][1]["policies"][1] == one

    # Reverse the ranks of a repeated pair. The next miss must skip a
    # protected hit even when it is the oldest key in the original order.
    routes = [[[i, i + 1]] for i in range(0, 16, 2)] + [[[1, 0]], [[16, 0]], [[1, 2]]]
    write_trace(path, routes, 20, 9)
    result = invoke(path, "--capacities", 16, "--spans", 9, "--pinned-routes", 1, "--first", 1, "--steady", 1,
                    "--schedule", "layer:9", "--boundary-tails", 1)
    lru, one = result["runs"][1]["policies"]
    assert one["resident_lru"] == [*range(2, 16), 1, 0]
    assert lru["first_decode"]["victims"] == [1] and one["first_decode"]["victims"] == [2]

    # Changing a later call, the continuation, or only its second window
    # must leave everything computed before that cut identical.
    rng = random.Random(4831)
    routes = [[rng.sample(range(16), 2) for _ in range(3)] for _ in range(66)]
    args = ["--capacities", 32, "--spans", 25, "--schedule", "layer:33,chunked:9,layer:17,chunked:1",
            "--first", 3, "--steady", 3, "--span-cap", 24, "--short-tail", 1, "--boundary-tails", "1,8,32,60"]
    write_trace(path, routes, 16, 60, tokens=True)
    before = invoke(path, *args)
    output = path.with_suffix(".json")
    invoke(path, *args, "--json", output)
    assert json.loads(output.read_text()) == before
    # Compare the actual v2 LRU runs too, including each piece before the
    # boundary. The last call is shorter than most of the requested tails.
    legacy = invoke(path, *args[:-2])
    for group, old in zip(before["runs"][1:], legacy["runs"][::len(POLICIES)], strict=True):
        assert group["prefill"] == old["prefill"]
        for piece, original in zip(group["pieces"], old["pieces"], strict=True):
            assert piece == dict(original, prefill=dict(original["prefill"], victims=piece["prefill"]["victims"]))
        lru = group["policies"][0]
        for key in ("first_decode", "steady_decode"):
            assert lru[key] == dict(old[key], victims=lru[key]["victims"])
    for cut in (33, 60, 63):
        write_trace(path, routes[:cut] + [[[0, 1]] * 3] * (66 - cut), 16, 60, tokens=True)
        after = invoke(path, *args)
        assert before["runs"] != after["runs"]
        for old, new in zip(before["runs"], after["runs"], strict=True):
            assert old["pieces"][0] == new["pieces"][0]
            if cut >= 60:
                assert old["pieces"] == new["pieces"] and old["prefill"] == new["prefill"]
                for a, b in zip(old["policies"], new["policies"], strict=True):
                    for key in ("resident_lru", "resident_by_layer", "vs_lru", "vs_chunked"):
                        assert a[key] == b[key]
                    if cut == 63:
                        assert a["first_decode"] == b["first_decode"]


def difference(order, baseline):
    common = set(order).intersection(baseline)
    a, b = ([key for key in keys if key in common] for keys in (order, baseline))
    return dict(common=len(common), run_only=len(order) - len(common), control_only=len(baseline) - len(common),
                common_positions_changed=sum(x != y for x, y in zip(a, b, strict=True)))


def boundary_comparisons(path):
    rng = random.Random(9046)
    comparisons = 0
    for case in range(48):
        lengths = [1, 7, 8, 9, 16, 17, 33, 65]
        sizes = [lengths[case]] if case < 4 else rng.choices(lengths, k=case % 5 + 1)
        calls = [("layer" if (case + i) % 3 else "chunked", n) for i, n in enumerate(sizes)]
        prompt, first, steady = sum(sizes), rng.randint(1, 7), rng.randint(1, 7)
        tails = list(dict.fromkeys([prompt, 1, rng.randint(1, prompt), min(8, prompt)]))
        layers, experts, k = rng.randint(2, 4), rng.randint(8, 32), rng.randint(1, 3)
        pinned, pool = rng.choice([1, 2]), rng.choice([1, 2, 7, 13, experts])
        minimum = pinned * min(8 * k, experts)
        capacity = [minimum, rng.randint(minimum, layers * experts), layers * experts][case % 3]
        cap, short = rng.choice([0, 15, 24, 2**32 - 1]), rng.choice([0, 1, 8, 16])
        slot_bytes = rng.choice([1, 29, 2**32 - 1])
        routes = [[rng.sample(range(experts), k) for _ in range(layers)] for _ in range(prompt + first + steady + 1)]
        crc = write_trace(path, routes, experts, prompt, tokens=case % 2 == 0)
        result = invoke(path, "--schedule", ",".join(f"{mode}:{n}" for mode, n in calls),
                        "--capacities", capacity, "--spans", "16,65", "--span-cap", cap, "--short-tail", short,
                        "--pool", pool, "--pinned-routes", pinned, "--first", first, "--steady", steady,
                        "--slot-bytes", slot_bytes, "--boundary-tails", ",".join(map(str, tails)))
        assert result["schema"] == "qwen4-cache-replay" and result["version"] == 3
        assert result["trace"]["ids_crc32c"] == crc and result["unused_decode_records"] == 1
        assert result["assumptions"]["mtp"] is False and result["slot_bytes"] == slot_bytes
        settings = [(0, False)] + [(span, pipeline) for span in (16, 65) for pipeline in (False, True)]
        for group, (span, requested) in zip(result["runs"], settings, strict=True):
            schedule = calls if span else [("chunked", n) for n in sizes]
            policies = group.pop("policies")
            for policy, tail in zip(policies, [0, *tails] if span else [0], strict=True):
                want = oracle(routes, experts, prompt, first, steady, capacity, span, "lru", min(pool, experts),
                              pinned, requested, slot_bytes, calls=schedule, cap=cap, tail=short, boundary=tail)
                if not span:
                    want["mode"] = "chunked_control"
                    chunked = want["resident_lru"]
                lru = want["pieces"][-1]["resident_lru"]
                order = want["resident_lru"]
                expected = {key: want.pop(key) for key in ("resident_lru", "resident_by_layer", "first_decode",
                                                            "steady_decode")}
                expected.update(retention="boundary_recency" if tail else "lru", tail_positions=tail,
                                production_retention=not tail, vs_lru=difference(order, lru),
                                vs_chunked=difference(order, chunked))
                assert group == want, (case, calls, group, want)
                assert policy == expected, (case, calls, policy, expected)
                assert sorted(policy["resident_lru"]) == sorted(lru)
                comparisons += 1
    print(f"matched {comparisons} boundary runs including every victim against a stable-sort oracle")


def refusals(path):
    routes = [[[i % 9]] for i in range(19)]
    args = ["--capacities", 8, "--spans", 16, "--first", 1, "--steady", 1, "--pinned-routes", 1]
    write_trace(path, routes, 9, 17)
    for bad in ("", ",layer:17", "layer:17,", "layer:1,,chunked:16", "layer:0,chunked:17", "chunked:-1",
                "layer:4294967296", "layer:+17", "layer: 17", "layer:17 ", "layer:17:2", "chunked:",
                "layer", "token:17", "Layer:17", "17:layer", "layer:16.0", "layer:16, chunked:1"):
        invoke(path, *args, "--schedule", bad, status=2)
    for name in ("--span-cap", "--short-tail"):
        invoke(path, *args, name, 0, status=2, reason="require --schedule")
        for value in ("+1", "-1", "1 ", "1,2", "4294967296"):
            invoke(path, *args, "--schedule", "layer:17", name, value, status=2)
    invoke(path, *args, "--schedule", "layer:17", "--schedule", "chunked:17", status=2, reason="repeated")
    invoke(path, *args, "--schedule", "chunked:17", "--json", path.parent, status=1, reason="cannot write")
    # A scheduled report is streamed, so a missed check here would truncate the trace.
    captured = path.read_bytes()
    invoke(path, *args, "--schedule", "layer:17", "--json", path, status=2, reason="overwrite")
    assert path.read_bytes() == captured
    # These reports can fit in the output buffer, where only the final flush can fail.
    full = Path("/dev/full")
    if full.exists():
        for extra in ([], ["--schedule", "layer:17", "--pipeline", "off"],
                      ["--schedule", "layer:17", "--boundary-tails", "1,17"]):
            invoke(path, *args, *extra, "--json", full, status=1, reason="cannot write /dev/full")
            with full.open("w") as stdout:
                result = subprocess.run([REPLAY, "--trace", str(path), *map(str, args + extra)], text=True,
                                        stdout=stdout, stderr=subprocess.PIPE)
            assert (result.returncode, result.stderr) == (1, "cache_replay: cannot write stdout\n"), result
    output = path.with_suffix(".json")
    output.write_text("untouched")
    boundary = [*args, "--schedule", "layer:17", "--json", output, "--boundary-tails"]
    invoke(path, *args, "--boundary-tails", 1, status=2, reason="requires --schedule")
    for bad in ("", "0", "1,0", "2,02", "1,", ",1", "1,,2", "-1", "+1", "1.5", " 2", "2 ", "4294967296"):
        invoke(path, *boundary, bad, status=2)
    invoke(path, *boundary, 1, "--boundary-tails", 2, status=2, reason="repeated")
    for bad in ("18", "1,17,18", "4294967295"):
        invoke(path, *boundary, bad, status=1, reason="cannot exceed")
    invoke(path, *args, "--schedule", "layer:17", "--boundary-tails", 1, "--json", path, status=2, reason="overwrite")
    invoke(path, *args, "--schedule", "layer:16", "--boundary-tails", 1, "--json", output, status=1, reason="cover exactly")
    assert path.read_bytes() == captured and output.read_text() == "untouched"
    for bad in ("layer:16", "chunked:18", "layer:17,chunked:1", "layer:4294967295,chunked:18"):
        invoke(path, *args, "--schedule", bad, "--json", output, status=1, reason="cover exactly")
        assert output.read_text() == "untouched"
    for option, value in (("--capacities", "8,"), ("--spans", "16,16"), ("--first", 0), ("--steady", -1),
                          ("--pipeline", "yes"), ("--pool", "0"), ("--pinned-routes", 2**32), ("--slot-bytes", "1.5"),
                          ("--mtp", "on"), ("--prefetch", "oracle"), ("--json", path), ("--trace", path)):
        invoke(path, option, value, status=2)
    # Only the span limits accept zero. Every other count says it must be positive.
    for option in ("--capacities", "--spans", "--first", "--steady", "--pool", "--pinned-routes", "--slot-bytes"):
        for value in ("0", "x"):
            invoke(path, option, value, status=2, reason=f"expected a positive uint32, got '{value}'")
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
        if not length:
            invoke(path, *args, "--schedule", "chunked:1", status=1, reason="complete prompt")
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
    schedule = ["--schedule", "layer:9,chunked:8"]
    scored_calls = invoke(path, *options, *schedule)
    boundary = [*schedule, "--boundary-tails", "1,8,17"]
    scored_boundary = invoke(path, *options, *boundary)
    assert scored["trace"]["lookahead1"] and scored["assumptions"]["lookahead"] == "ignored"
    assert all(not run["pipeline"] for run in scored["runs"])
    synth("--shape", "3,16,2", "--prefill", "17", "--decode", "256")
    assert invoke(path, *options)["runs"] == scored["runs"]
    assert invoke(path, *options, *schedule)["runs"] == scored_calls["runs"]
    assert invoke(path, *options, *boundary)["runs"] == scored_boundary["runs"]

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

    # Match the unchanged v1 controls, down to every layer and lease.
    # Every tail starts from the same LRU prompt before branching to decode.
    tails = [1, 8, 16, 32, 64, 128]
    result = invoke(path, "--schedule", "layer:4096", "--spans", 776, "--pipeline", "off",
                    "--boundary-tails", ",".join(map(str, tails)))
    assert result["trace"] == report["trace"] and result["assumptions"] == report["assumptions"]
    controls = [r for r in report["runs"] if r["mode"] == "chunked" or
                (r["mode"] == "layer" and r["span_cap"] == 776 and not r["pipeline"] and r["retention"] == "lru")]
    for group, old in zip(result["runs"], controls, strict=True):
        assert group["capacity"] == old["capacity"] and group["prefill"] == old["prefill"]
        assert len(group["pieces"][0]["prefill"]["victims"]) == old["prefill"]["evictions"]
        if old["mode"] == "chunked":
            chunked = old["resident_lru"]
        expected = [0] if old["mode"] == "chunked" else [0, *tails]
        for policy, tail in zip(group["policies"], expected, strict=True):
            # Each capacity compares with its own chunked control, taken here from v1.
            assert policy["vs_lru"] == difference(policy["resident_lru"], old["resident_lru"])
            assert policy["vs_chunked"] == difference(policy["resident_lru"], chunked)
            assert policy["tail_positions"] == tail and policy["resident_by_layer"] == old["resident_by_layer"]
            assert sorted(policy["resident_lru"]) == sorted(old["resident_lru"])
            if not tail:
                assert policy["resident_lru"] == old["resident_lru"]
            for key in ("first_decode", "steady_decode"):
                window = policy[key]
                assert len(window["victims"]) == window["evictions"]
                assert window["read_bytes"] == window["misses"] * SLOT_BYTES
                if not tail:
                    assert window == dict(old[key], victims=window["victims"])
    print("checked boundary tails against both v1 controls at 4096/4608/5120 slots")

    # Keep the prefix, slot count, policy and route IDs fixed across
    # each split control and forced suffix. Only the last call may differ.
    options = ["--spans", 1080, "--pipeline", "off"]
    expected = [(c, p) for c in (4096, 4608, 5120) for p in POLICIES]

    def sweep(calls, *limits):
        result = invoke(path, *options, "--schedule", calls, *limits)
        assert result["trace"] == report["trace"]
        assert [(r["capacity"], r["retention"]) for r in result["runs"]] == expected
        for run in result["runs"]:
            assert run["prefill"] == aggregate(run["pieces"])
            assert run["resident_lru"] == run["pieces"][-1]["resident_lru"]
            assert len(set(run["resident_lru"])) == run["capacity"]
            assert run["production_retention"] is (run["retention"] == "lru")
            for key, start in (("first_decode", 4096), ("steady_decode", 4224)):
                window = run[key]
                assert window["start"] == start and window["tokens"] == 128
                assert window["lookups"] == 128 * 40 * 8 and window["read_bytes"] == window["misses"] * SLOT_BYTES
        return result["runs"]

    layer = sweep("layer:4096")
    legacy = [r for r in report["runs"] if r["span_cap"] == 1080 and not r["pipeline"]]
    for run, old in zip(layer, legacy, strict=True):
        for field in ("prefill", "first_decode", "steady_decode", "resident_lru"):
            assert run[field] == old[field]
    for n in (8, 16, 32, 64, 128):
        prefix = f"layer:{4096 - n}"
        split = sweep(f"{prefix},layer:{n}")
        hybrid = sweep(f"{prefix},chunked:{n}")
        short = sweep("layer:4096", "--short-tail", n)
        for a, b, c in zip(split, hybrid, short, strict=True):
            assert a["pieces"][0] == b["pieces"][0]
            assert a["pieces"][1]["span_lengths"] == [n]
            assert b["pieces"][1]["span_lengths"] == [8] * (n // 8)
            assert c["pieces"][0]["span_lengths"] == ([1080] * 3 + [856] if n < 32 else [1016] * 4 + [32])
            if n == 8:
                assert a["pieces"][1]["mode"] == "chunked"
                assert a["first_decode"] == b["first_decode"]
            else:
                assert a["pieces"][1]["mode"] == "layer"
    print("checked matched 8/16/32/64/128 tails at 4096/4608/5120 slots")


with tempfile.TemporaryDirectory() as directory:
    trace = Path(directory) / "ordered.trace"
    hand_examples(trace)
    seeded_comparisons(trace)
    scheduled_examples(trace)
    scheduled_comparisons(trace)
    boundary_examples(trace)
    boundary_comparisons(trace)
    refusals(trace)
    smoke(trace)
