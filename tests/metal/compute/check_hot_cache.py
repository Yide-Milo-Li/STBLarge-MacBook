"""Recompute the resident hot expert experiment, including cold starts and refresh costs."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from check_moe_requests import REVISION
from check_throughput import quantile, require

SIZES = (0, 16, 64, 128, 256)
BATCHES = (512, 1024)
ROUNDS = 20
EXPERT_BYTES = 6 * 1024 * 1024


def check_environment(report, kernels, layer):
    require(
        report["kind"] == "resident_moe_hot_cache"
        and report["passed"] is True
        and report["status"] == "passed",
        "invalid run",
    )
    require(
        report["source_revision"] == report["expected_revision"] == REVISION,
        "checkpoint",
    )
    require(
        report["kernel_sha256"] == hashlib.sha256(kernels.read_bytes()).hexdigest(),
        "shader",
    )
    require(
        0 <= layer < 40
        and report["layer"] == layer
        and report["seed"] == 0x82130000 + 65536 * layer
        and report["verified_inputs_per_path"] == 1024 * ROUNDS,
        "input stream",
    )
    host = report["host"]
    require(
        host["power_source"] == "ac_power"
        and host["low_power_mode"] is False
        and host["thermal_state_start"] == host["thermal_state_end"] == "nominal",
        "power or temperature",
    )
    samples = report["memory"]
    require(len(samples) == 12, "memory coverage")
    for s in samples:
        for k in (
            "pressure",
            "device_bytes",
            "recommended_bytes",
            "swapins",
            "swapouts",
        ):
            require(type(s[k]) is int and s[k] >= 0, k)
        require(
            s["pressure"] == 1
            and 0 < s["device_bytes"] <= s["recommended_bytes"]
            and s["swapins"] == samples[0]["swapins"]
            and s["swapouts"] == samples[0]["swapouts"],
            "swap, pressure or allocation budget",
        )


def ordered_batches():
    for width in BATCHES:
        for r in range(ROUNDS):
            for j in range(len(SIZES)):
                pos = (j + r // 2) % len(SIZES)
                cap = SIZES[-1 - pos if r % 2 else pos]
                for part in range(0, 1024, width):
                    yield width, r, cap, r * 1024 + part


def check_policy(rows, hist, cap):
    # Reconstruct the cache from earlier BF16 reference histograms. A miss
    # never supplies a weight until the next explicit refresh.
    hot = set()
    previous = [0] * 256
    promotions = evictions = 0
    for row in rows:
        refresh = row["round"] in (1, ROUNDS // 2) and row["offset"] % 1024 == 0
        if refresh:
            ranked = sorted(range(256), key=lambda i: (-previous[i], i not in hot, i))
            nxt = {i for i in ranked[:cap] if previous[i] or i in hot}
            promotions += len(nxt - hot)
            evictions += len(hot - nxt)
            hot = nxt
            previous = [0] * 256
        counts = hist[row["width"], row["offset"]]
        hits = sum(counts[i] for i in hot)
        require(
            row["hits"] == hits
            and row["promotions"] == promotions
            and row["evictions"] == evictions
            and row["bytes"] == cap * EXPERT_BYTES,
            "hot set, hits or eviction accounting",
        )
        require(
            (row["setup_us"] > 0) == (refresh or row["offset"] == 0),
            "missing or unexpected cache setup",
        )
        previous = [a + b for a, b in zip(previous, counts, strict=True)]


def check(report, kernels, layer):
    check_environment(report, kernels, layer)
    groups = {(w, c): [] for w in BATCHES for c in SIZES}
    hist = {}
    for row, expected in zip(report["rows"], ordered_batches(), strict=True):
        key = tuple(row[k] for k in ("width", "round", "capacity", "offset"))
        require(
            all(type(x) is int for x in key) and key == expected,
            "unpaired workload or order",
        )
        w, _, cap, offset = key
        for field in ("wall_us", "gpu_us", "setup_us"):
            x = row[field]
            require(type(x) in (int, float) and math.isfinite(x) and x >= 0, field)
        for field in (
            "dispatches",
            "promotions",
            "evictions",
            "hits",
            "active",
            "bytes",
        ):
            require(type(row[field]) is int and row[field] >= 0, field)
        require(row["dispatches"] and 0 < row["gpu_us"] <= row["wall_us"], "execution")
        if cap in (0, 256):
            require(
                row["promotions"]
                == row["evictions"]
                == row["hits"]
                == row["bytes"]
                == row["setup_us"]
                == 0,
                "control charged for cache",
            )
        if cap == 0:
            counts = row["hist"]
            require(
                len(counts) == 256
                and all(type(v) is int and 0 <= v <= w for v in counts)
                and sum(counts) == 8 * w,
                "route histogram",
            )
            hist[w, offset] = counts
        groups[w, cap].append(row)
    for offset in range(0, 1024 * ROUNDS, 1024):
        total = [
            a + b
            for a, b in zip(hist[512, offset], hist[512, offset + 512], strict=True)
        ]
        require(total == hist[1024, offset], "route differences across batch sizes")
    for (w, cap), rows in groups.items():
        for row in rows:
            active = sum(v > 0 for v in hist[w, row["offset"]])
            require(row["active"] == active > 8, "expert coverage")
        if cap not in (0, 256):
            check_policy(rows, hist, cap)
    return groups


def summarize(groups, width, cap):
    rows = groups[width, cap]
    base = groups[width, 0]
    total = sum(r["wall_us"] for r in rows)
    setup = sum(r["setup_us"] for r in rows)
    baseline = sum(r["wall_us"] for r in base)
    warm = [r for r in rows if r["round"]]
    gpu = sum(r["gpu_us"] for r in rows)
    return {
        "wall_us": total / (width * len(rows)),
        "net_us": (total + setup) / (width * len(rows)),
        "net_ratio": baseline / (total + setup),
        "warm_ratio": sum(r["wall_us"] for r in base if r["round"])
        / sum(r["wall_us"] for r in warm),
        "gpu_ratio": sum(r["gpu_us"] for r in base) / gpu,
        "setup_ms": setup / 1000,
        "p95_ms": quantile(sorted(r["wall_us"] + r["setup_us"] for r in rows), 0.95)
        / 1000,
        "hits": sum(r["hits"] for r in warm) / (width * 8 * len(warm)),
        "evictions": rows[-1]["evictions"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--layer", required=True, type=int)
    parser.add_argument("--kernels", type=Path, required=True)
    args = parser.parse_args()
    try:
        groups = check(json.loads(args.report.read_text()), args.kernels, args.layer)
        for w, cap in groups:
            a = summarize(groups, w, cap)
            print(
                f"L{args.layer} B={w} experts={cap} net {a['net_us']:.3f} us/input "
                f"{a['net_ratio']:.4f}x, warm {a['warm_ratio']:.4f}x, GPU {a['gpu_ratio']:.4f}x, "
                f"setup {a['setup_ms']:.2f} ms, warm hits {a['hits']:.2%}, evictions {a['evictions']}"
            )
    except (ValueError, ArithmeticError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")


if __name__ == "__main__":
    main()
