"""Reconstruct expert reuse, padding, dispatch counts and ratios from grouped replay."""

import argparse
import hashlib
import json
import math
import re
import struct
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
KERNELS = ROOT / "stbl/metal/compute/throughput.metal"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def decode_routes(data, skip, tokens):
    magic, version, flags, layers, experts, k, first, prefill, decode = struct.unpack_from("<8s6I2Q", data)
    require((magic, layers, experts, k) == (b"STBLRTRC", 40, 256, 8) and version in (1, 2), "trace header")
    require(not flags & ~7 and 0 <= skip < decode and tokens == decode - skip, "trace window")
    # route_trace.h v2 adds a sample name and two signed token IDs before each route.
    offset = 48
    for _ in range(6 if version == 2 else 5):
        length = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        require(length <= 4096 and offset + length <= len(data), "trace string length")
        require(b"\0" not in data[offset : offset + length], "trace string")
        offset += length
    offset += layers * experts * 4
    prefix = 16 if version == 2 else 8
    stride = prefix + 2 * layers * k + (flags & 6).bit_count() * layers * experts * 4
    require(len(data) == offset + (prefill + decode) * stride + 4, "trace size")
    routes = []
    for i in range(prefill + skip, prefill + decode):
        at = offset + i * stride
        require(struct.unpack_from("<II", data, at) == (first + i, 1), "decode record")
        if version == 2:
            fed, chosen = struct.unpack_from("<ii", data, at + 8)
            require(fed >= 0 and chosen >= -1, "trace token")
        ids = struct.unpack_from("<320H", data, at + prefix)
        require(max(ids) < experts, "expert ID")
        require(all(len(set(ids[j : j + k])) == k for j in range(0, len(ids), k)), "duplicate expert")
        routes.append(ids)
    return routes


def counts(routes, layer, width, limit, intermediate=False, panels=False, wide=False):
    n = len(routes)
    if width == 1:
        return (math.ceil(n / 40), 10 * n, 8 * n, 8 * n, 8 * n)
    unique = tiles = rows = dispatches = 0
    for i in range(0, n, width):
        block = routes[i : i + width]
        hits = Counter(e for row in block for e in row[layer * 8 : layer * 8 + 8])
        unique += len(hits)
        by_width = Counter()
        runs = reused_tiles = 0
        for count in hits.values():
            full, tail = divmod(count, limit)
            by_width[limit] += full
            rounded = 0
            if tail:
                rounded = 1 << (tail - 1).bit_length()
                if intermediate and rounded >= 8 and tail <= 3 * rounded // 4:
                    rounded = 3 * rounded // 4
                by_width[rounded] += 1
            if panels and limit == 32:
                chunks, rest = divmod(full + (rounded == 32), 16)
                runs += chunks + (rest >= 3)
                reused_tiles += chunks * 16 + (rest if rest >= 3 else 0)
        tiles += sum(by_width.values())
        rows += sum(w * t for w, t in by_width.items())
        # A run uses a separate pack and product for each of gate/up and down.
        by_width[32] -= reused_tiles
        dispatches += 4 * runs
        # Four dense projections, two nonlinearities and one gather.
        # Dense panel pairs replace two eight-tile batches, preserving the count.
        dispatches += 4 * math.ceil(len(block) / 256) + 3
        dispatches += 2 * sum(math.ceil(t / (32 if wide and w > 1 else 8)) for w, t in by_width.items())
    return (math.ceil(n / width), dispatches, unique, tiles, rows)


def check(report, trace, kernels):
    require(report["kind"] in {f"phase3_grouped_v{i}" for i in range(1, 5)}, "report kind")
    intermediate = report["kind"] != "phase3_grouped_v1"
    wide = report["kind"] == "phase3_grouped_v4"
    panels = wide or report["kind"] == "phase3_grouped_v3"
    require(wide == (b"kernel void bf16_pack_panels(" in kernels), "batch version does not match shader")
    require(re.fullmatch(r"[0-9a-f]{40}(-dirty)?", report["revision"]) and report["device"], "build")
    require(report["kernel"] == hashlib.sha256(kernels).hexdigest(), "shader hash")
    require(report["trace"] == hashlib.sha256(trace).hexdigest(), "trace hash")
    require(report["checkpoint"] == "c93e56b88723044caa5fb44d752795e41f7a0cc8", "checkpoint revision")
    n, layers, passes = (report[key] for key in ("tokens", "layers", "passes"))
    require(0 < layers <= 40 and 0 < passes <= 100 and 0 < n <= 4096, "shape")
    routes = decode_routes(trace, report["skip"], n)
    samples = report["samples"]
    cells = [(s["width"], s["limit"]) for s in samples if s["layer"] == 0 and s["pass"] == 0]
    require(len(cells) > 1 and cells[0] == (1, 1) and len(cells) == len(set(cells)), "missing or repeated cell")
    require(all(1 < w <= n and t in (1, 2, 4, 8, 16, 32) for w, t in cells[1:]), "tile or width")
    require(len(samples) == layers * passes * len(cells), "sample count")
    totals = {cell: [[0, 0] for _ in range(passes)] for cell in cells}
    reuse = Counter()
    tiles = Counter()
    padded = Counter()
    swapped_in = swapped_out = 0
    quiet_pairs = []
    it = iter(samples)
    for layer in range(layers):
        expected = {
            cell: counts(routes, layer, *cell, intermediate=intermediate, panels=panels, wide=wide) for cell in cells
        }
        digest = None
        pairs = {cell: [] for cell in cells}
        for run in range(passes):
            for cell in cells if run % 2 == 0 else reversed(cells):
                s = next(it)
                require((s["layer"], s["pass"], s["width"], s["limit"]) == (layer, run, *cell), "order")
                require(s["verified_rows"] == (0 if cell[0] == 1 else n), "comparison count")
                digest = digest or s["output"]
                require(re.fullmatch("[0-9a-f]{64}", digest) and digest == s["output"], "output mismatch")
                fields = ("submissions", "dispatches", "unique", "tiles", "rows")
                require(tuple(s[k] for k in fields) == expected[cell], f"layer {layer}, {cell} counters")
                wall, gpu = s["wall_us"], s["gpu_us"]
                require(math.isfinite(wall) and 0 < gpu <= wall, "invalid duration")
                require(all(type(s[k]) is int and s[k] >= 0 for k in ("swapins", "swapouts")), "swap counters")
                swapped_in += s["swapins"]
                swapped_out += s["swapouts"]
                if s["swapins"] == s["swapouts"] == 0 and s["pressure"] == 1:
                    pairs[cell].append((wall, gpu))
                totals[cell][run][0] += wall / (n * 1000)
                totals[cell][run][1] += gpu / (n * 1000)
                reuse[cell] += s["unique"]
                tiles[cell] += s["tiles"]
                padded[cell] += s["rows"]
        if all(len(v) == passes for v in pairs.values()):
            quiet_pairs.append(pairs)
    require(swapped_in <= report["swapins"] and swapped_out <= report["swapouts"], "session swap counters")
    assignments = n * layers * passes * 8
    baseline = totals[1, 1]
    print(f"{report['device']}, {layers} layers, {n} inputs, {passes} passes. Times in ms per input across layers.")
    print("batch/tile   reuse  per tile  padding      wall       GPU   wall x    GPU x    wall/GPU spread")
    steady = True
    for cell, pairs in totals.items():
        wall, gpu = zip(*pairs, strict=True)
        spread = [max(series) / min(series) - 1 for series in (wall, gpu)]
        steady &= max(spread) <= 0.05
        print(
            f"{cell[0]:5}/{cell[1]:<3} {assignments / reuse[cell]:7.2f} {assignments / tiles[cell]:9.2f}"
            f" {padded[cell] / assignments - 1:8.1%} {mean(wall):9.4f} {mean(gpu):9.4f}"
            f" {mean(p[0] for p in baseline) / mean(wall):8.2f} {mean(p[1] for p in baseline) / mean(gpu):8.2f}"
            f" {spread[0]:8.2%} / {spread[1]:.2%}"
        )
    print(f"All schedules and passes free of observed paging on {len(quiet_pairs)}/{layers} layers.")
    if quiet_pairs and len(quiet_pairs) < layers:
        # Report the intersection for sensitivity only. The gate uses every layer.
        def time_sum(key, metric):
            return sum(t[metric] for pair in quiet_pairs for t in pair[key])

        for cell in cells[1:]:
            ratios = [time_sum((1, 1), i) / time_sum(cell, i) for i in range(2)]
            print(f"  {cell[0]}/{cell[1]} on that subset only: wall {ratios[0]:.2f}x, GPU {ratios[1]:.2f}x")
    env = report["environment"]
    quiet = len(quiet_pairs) == layers and report["swapins"] == report["swapouts"] == 0 and report["pressure"] == 1
    nominal = env["thermal_state_start"] == env["thermal_state_end"] == "nominal"
    clean = quiet and nominal and env["power_source"] == "ac_power" and env["low_power_mode"] is False
    print(
        f"Checked counts and hashes. Swap in/out {report['swapins']}/{report['swapouts']}, clean={clean}, steady={steady}"
    )
    # One candidate must pass both metrics in every order.
    return (
        clean
        and steady
        and layers == 40
        and passes >= 2
        and any(
            all(10 * v <= ref for a, b in zip(totals[cell], baseline, strict=True) for v, ref in zip(a, b, strict=True))
            for cell in cells[1:]
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--kernels", type=Path, default=KERNELS)
    parser.add_argument("--require-10x", action="store_true")
    args = parser.parse_args()
    try:
        passed = check(json.loads(args.report.read_text()), args.trace.read_bytes(), args.kernels.read_bytes())
    except (OSError, KeyError, ValueError, TypeError, OverflowError, struct.error) as e:
        parser.error(str(e))
    if args.require_10x and not passed:
        raise SystemExit("10x gate failed")


if __name__ == "__main__":
    main()
