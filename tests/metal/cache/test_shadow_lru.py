"""Check real-cache transitions against stock replay v3 and a Python victim scan."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decode"))
from prefill_cache_replay import Cache, crc32c


SLOT_BYTES = 4374528
COUNTS = ("lookups", "hits", "misses", "read_bytes", "evictions", "leases")
WINDOWS = ("first_decode", "steady_decode")
SYNTHETIC = (b"synthetic", b"synthetic", b"", b"", b"", b"")


def call(*args, refusal=None):
    result = subprocess.run(list(map(str, args)), text=True, capture_output=True, timeout=180)
    if refusal is not None:
        assert result.returncode == 1 and not result.stdout and refusal in result.stderr, result
    else:
        assert result.returncode == 0, (args, result.stderr)
    return result.stdout


def check_alignment(report):
    """Reissue the two ordered sweeps. Taking out hits first protects later ranks."""
    capacity, experts, width = (report[k] for k in ("capacity", "experts", "acquire_limit"))
    before, target = (report[m]["prefill"]["resident_lru"] for m in ("layer", "chunked"))
    candidate = report["aligned"]
    gap = len(set(target) - set(before))
    assert candidate["missing_keys"] == gap
    current = OrderedDict.fromkeys(before, True)
    protect = [k for k in target if k in current] if gap else []
    assert candidate["protect"] == protect
    leases = peak = lookups = misses = 0
    victims = []
    for sweep in (protect, target if target != before else []):
        i = 0
        while i < len(sweep):
            start = i
            while i < min(len(sweep), start + width) and sweep[i] // experts == sweep[start] // experts:
                i += 1
            batch = sweep[start:i]
            leases += 1
            peak = max(peak, len(batch))
            lookups += len(batch)
            for key in batch:
                misses += current.pop(key, None) is None
            while len(current) + len(batch) > capacity:
                victims.append(current.popitem(last=False)[0])
            current.update(dict.fromkeys(batch, True))
    assert list(current) == target and misses == gap
    assert victims == [k for k in before if k not in current]
    extra = candidate["alignment"]
    assert extra == dict(lookups=lookups, hits=lookups - misses, misses=misses, leases=leases, peak_pinned=peak,
                         read_bytes=misses * SLOT_BYTES, evictions=len(victims), victims=victims, resident_lru=target)
    layer = report["layer"]["prefill"]
    totals = {k: layer[k] + extra[k] for k in COUNTS}
    totals["peak_pinned"] = max(layer["peak_pinned"], peak)
    totals["more_misses_than_chunked"] = totals["misses"] > report["chunked"]["prefill"]["misses"]
    assert candidate["prefill"] == totals


def compare(args, path, capacity, span=776, window=128):
    assert path.stat().st_size <= 32 << 20
    data = path.read_bytes()
    version, _, layers, experts, k, _, n, decode = struct.unpack_from("<6I2Q", data, 8)
    assert decode == 2 * window
    report = json.loads(call(args.shadow, "--trace", path, "--capacity", capacity,
                             "--span-limit", span, "--window", window))
    stock = json.loads(call(args.replay, "--trace", path, "--schedule", f"layer:{n}", "--capacities", capacity,
                            "--spans", span, "--pipeline", "off", "--boundary-tails", 1,
                            "--first", window, "--steady", window))
    assert report["schema"] == "qwen4-shadow-lru" and report["version"] == 1
    assert stock["schema"] == "qwen4-cache-replay" and stock["version"] == 3
    assert report["trace_version"] == version and report["ids_crc32c"] == stock["trace"]["ids_crc32c"]
    assert report["capacity"] == capacity and report["window"] == window and report["span_limit"] == span
    assert report["pinned_routes"] == stock["pinned_routes"] == 2 and report["pool"] == stock["pool"] == experts
    for field in ("layers", "experts", "top_k", "prefill_records"):
        assert report[field] == stock["trace"][field]
    assert report["acquire_limit"] == stock["acquire_limit"] and report["slot_bytes"] == SLOT_BYTES
    assert report["shadow_touches"] == report["chunked"]["prefill"]["lookups"]
    assert report["cold_start"] and not any(report[k] for k in ("mtp", "pipeline", "prefetch", "capture_settings_verified"))

    # v3 reports ordered victims but no post-decode manifest. Reconstruct
    # both snapshots independently from the actual ranked suffix.
    payload = 2 * layers * k
    size = 8 * version + payload + (-payload % 4)
    routes = [struct.unpack_from(f"<{layers * k}H", data, len(data) - 4 - i * size + 8 * version)
              for i in range(decode, 0, -1)]
    model = dict(layers=layers, experts=experts, top_k=k, slot_bytes=SLOT_BYTES)
    for name, run in zip(("chunked", "layer"), stock["runs"], strict=True):
        piece, = run["pieces"]
        baseline = run["policies"][0]
        assert baseline["production_retention"] and baseline["retention"] == "lru"
        assert piece["span_capacity"] == (0 if name == "chunked" else report["span_capacity"])
        assert run["mode"] == ("chunked_control" if name == "chunked" else "schedule")
        cache = Cache(dict(capacity=capacity, model=model), routes)
        cache.keys.update(dict.fromkeys(baseline["resident_lru"], True))
        for stage in ("prefill", *WINDOWS):
            actual = report[name][stage]
            expected = piece["prefill"] if stage == "prefill" else baseline[stage]
            if stage != "prefill":
                decoded = cache.window(WINDOWS.index(stage) * window, [1] * window)
                decoded["start"] += n
                assert decoded == expected
            for key in (*COUNTS, "victims", "peak_pinned"):
                assert actual[key] == expected[key], (name, stage, key)
            assert actual["resident_lru"] == list(cache.keys), (name, stage, "LRU")
    check_alignment(report)
    for stage in WINDOWS:
        assert report["aligned"][stage] == report["chunked"][stage]
    return report


def fixture(path, routes, experts, n, *, offset=0, chain=True, synthetic=True, labels=SYNTHETIC):
    layers, k = len(routes[0]), len(routes[0][0])
    data = bytearray(struct.pack("<8s6I2Q", b"STBLRTRC", 2, synthetic, layers, experts, k,
                                 offset, n, len(routes) - n))
    for value in labels:
        data += struct.pack("<I", len(value)) + value
    data += bytes(4 * layers * experts)
    for i, row in enumerate(routes):
        data += struct.pack("<IIii", i + offset, i >= n, i + int(not chain and i == n), i + 1)
        ids = struct.pack(f"<{layers * k}H", *(x for group in row for x in group))
        data += ids + bytes(-len(ids) % 4)
    path.write_bytes(data + struct.pack("<I", crc32c(data)))


def small(args, path):
    call(args.shadow, "--self-test")
    rng = random.Random(73051)
    for n in (1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 65, 127, 128, 129):
        routes = [[rng.sample(range(19), 2) for _ in range(4)] for _ in range(n + 10)]
        fixture(path, routes, 19, n)
        compare(args, path, rng.choice((32, 39, 64)), span=rng.choice((16, 23, 24, 32)), window=5)

    # Equal membership, different order. Expert 1 repeats at another rank
    # inside the last tile. Its first appearance determines its position.
    routes = [[[0, 1]] * 3] * 8 + [[[1, 2]] * 3, [[3, 1]] * 3] + [[[1, 0]] * 3] * 4
    fixture(path, routes, 16, 10)
    result = compare(args, path, 32, window=2)
    assert result["aligned"]["missing_keys"] == 0
    assert result["aligned"]["alignment"]["lookups"] == 12
    assert result["chunked"]["prefill"]["resident_lru"][-3:] == [33, 34, 35]

    # In a saturated cache, a rank-zero miss must skip a later hit.
    prompt = [[[2 * i, 2 * i + 1]] for i in range(16)]
    fixture(path, prompt + [[[32, 0]], [[0, 1]]], 40, 16)
    result = compare(args, path, 32, window=1)
    assert result["chunked"]["first_decode"]["victims"] == [1]
    assert result["aligned"]["alignment"]["leases"] == 0

    # A one-read layer advantage cannot pay even the minimum two reloads.
    prompt = [[[7 - i], [i], [i % 2]] for i in range(8)] + [[[7], [7], [1]], [[5], [6], [0]]]
    fixture(path, prompt + [[[0], [0], [0]]] * 256, 8, 10)
    result = compare(args, path, 16)
    assert [result[m]["prefill"]["misses"] for m in ("layer", "chunked", "aligned")] == [18, 19, 20]
    assert result["aligned"]["alignment"]["victims"] == [4, 6]

    # Matching chunked can also make decode worse. This continuation asks
    # for the two keys that alignment has just evicted.
    fixture(path, prompt + [[[4], [0], [0]], [[6], [0], [0]]] * 128, 8, 10)
    result = compare(args, path, 16)
    assert [result[m]["first_decode"]["misses"] for m in ("layer", "aligned")] == [0, 2]
    assert net_reads(result) == 4

    # Alter only the future, first the second window and then both.
    n = 41
    routes = [[rng.sample(range(19), 2) for _ in range(4)] for _ in range(n + 256)]
    results = []
    for change in (0, 128, 256):
        fixture(path, routes[:n + 256 - change] + [routes[n - 1]] * change, 19, n)
        results.append(compare(args, path, 32, span=16))
    original = results[0]["aligned"]
    assert original["first_decode"] == results[1]["aligned"]["first_decode"]
    assert original["steady_decode"] != results[1]["aligned"]["steady_decode"]
    assert original["first_decode"] != results[2]["aligned"]["first_decode"]
    for result in results[1:]:
        for key in ("prefill", "alignment", "protect", "missing_keys"):
            assert original[key] == result["aligned"][key]
        for mode in ("chunked", "layer"):
            assert results[0][mode]["prefill"] == result[mode]["prefill"]

    def reject(reason, *options, capacity=32, **changes):
        fixture(path, routes, 19, n, **changes)
        call(args.shadow, "--trace", path, "--capacity", capacity, *options, refusal=reason)

    reject("token chain", chain=False)
    reject("cold prompt", offset=1)
    reject("two decode windows", "--window", 127)
    reject("synthetic", synthetic=False)
    reject("1..128", "--window", 129)
    reject("1..32768", "--span-limit", 32769)
    dump = [b"revision", b"fixture", b"STBL_DUMP_ROUTES:0", b"library", b"plan", b"ids"]
    fixture(path, routes, 19, n, labels=dump)
    assert compare(args, path, 32, span=16)["workload"] == "fixture"
    dump[2] = b"other"
    reject("synthetic or fixture", labels=dump)
    reject("two route sets", capacity=31)
    reject("preload", capacity=76)
    reject("unsupported option", "--mtp", 1)
    reject("unsupported option", "--prefetch", 1)
    reject("bad option", "--capacity", 40)
    reject("positive", "--span-limit", 0)
    routes[0][0] = [1, 1]
    reject("appears twice")
    corrupt = bytearray(path.read_bytes())
    corrupt[-1] ^= 1
    path.write_bytes(corrupt)
    call(args.shadow, "--trace", path, refusal="CRC32C mismatch")
    call(args.generator, "synth", "--shape", "4,19,2", "--prefill", n, "--decode", 256,
         "--lookahead", 0.5, "--seed", 12, "--out", path)
    call(args.shadow, "--trace", path, refusal="lookahead")

    # The largest prompt runs. One more position or byte is refused.
    for n in (32768, 32769):
        fixture(path, [[[i % 2]] * 3 for i in range(n + 2)], 2, n)
        if n == 32768:
            compare(args, path, 4, window=1)
        else:
            call(args.shadow, "--trace", path, "--capacity", 4, "--window", 1, refusal="cold prompt")
    with path.open("wb") as f:
        f.truncate((32 << 20) + 1)
    call(args.shadow, "--trace", path, refusal="32 MiB")
    print("checked boundaries, duplicate ranks, causal suffix changes, lease faults and refusals")


def net_reads(r):
    """Misses alignment adds to the layer arm, counting both decode windows."""
    return sum(r["aligned"][w]["misses"] - r["layer"][w]["misses"] for w in ("prefill", *WINDOWS))


def summary(r):
    aligned = r["aligned"]
    print(r["ids_crc32c"], r["capacity"], *(r[m]["prefill"]["misses"] for m in ("chunked", "layer", "aligned")),
          *(aligned["alignment"][k] for k in ("misses", "lookups", "leases", "read_bytes")),
          *(r[m][w]["misses"] for m in ("chunked", "layer") for w in WINDOWS), net_reads(r),
          "more" if aligned["prefill"]["more_misses_than_chunked"] else "")


def matrix(args, path):
    for n, seed, zipf, reuse in ((4096, 49, 1, 0.5), (4096, 49, 1, 0.95), (8193, 917, 0.7, 0.8)):
        call(args.generator, "synth", "--out", path, "--shape", "40,256,8", "--prefill", n,
             "--decode", 256, "--seed", seed, "--zipf", zipf, "--reuse", reuse)
        for capacity in (3840, 4096, 4608):
            r = compare(args, path, capacity)
            summary(r)
            assert net_reads(r) > 0
            if capacity == 4608 and seed == 49:
                expected = (140155, 57403, 1768) if reuse == 0.5 else (16029, 22337, 589)
                assert (r["chunked"]["prefill"]["misses"], r["layer"]["prefill"]["misses"],
                        r["aligned"]["missing_keys"]) == expected


def main():
    if not __debug__:
        raise RuntimeError("shadow LRU tests require Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shadow", "replay", "generator"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--check", type=Path)
    parser.add_argument("--capacity", type=int, default=4608)
    parser.add_argument("--span-limit", type=int, default=776)
    parser.add_argument("--window", type=int, default=128)
    args = parser.parse_args()
    if args.check or not args.small:
        print("ids_crc32c slots chunked layer aligned reloads extra_lookups extra_leases extra_bytes",
              "chunked_first chunked_steady layer_first layer_steady net_reads more_than_chunked")
    if args.check:
        summary(compare(args, args.check, args.capacity, args.span_limit, args.window))
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.trace"
        small(args, path)
        if not args.small:
            matrix(args, path)


if __name__ == "__main__":
    main()
