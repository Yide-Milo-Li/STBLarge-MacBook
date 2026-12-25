"""Check the production-order pool against both route bytes and stock cache_replay."""

from argparse import Namespace
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from prefill_cache_replay import crc32c
from test_wide_f11_pool import check, fails, native_tests, prices, refused, sections
import wide_f11_order
import wide_f11_pool as replay


def fields(text, name):
    line, = [row for row in text.splitlines() if row.startswith(name + "=")]
    return dict(item.split("=") for item in line.split())


def fixture(path, *, origin=0, broken=False, swap=False, duplicate=False):
    # The first pass fills more than 18 slots. In the second pass the
    # frequent miss at ID 0 must follow a less frequent resident.
    raw = bytearray(struct.pack("<8s6I2Q", b"STBLRTRC", 2, 1, 3, 9, 2, origin, 33, 2))
    raw.extend(bytes(6 * 4 + 3 * 9 * 4))
    for p in range(35):
        ids = [p % 7, (p + 1) % 7] if p < 16 else [0, 1 + p % 8]
        if p == 15 and swap:
            ids.reverse()
        if p == 34 and duplicate:
            ids[1] = ids[0]
        fed = p + int(broken and p == 34)
        raw.extend(struct.pack("<IIii6H", p + origin, p >= 33, fed, p + 1, *ids * 3))
    raw.extend(struct.pack("<I", crc32c(raw)))
    path.write_bytes(raw)
    return raw


def order_tests(root, tool, cli, runner):
    trace, costs = root / "routes", root / "costs"
    prices(costs)
    raw = fixture(trace)
    args = [*cli, "--routes", trace, "--pool", "9", "--span", "16", "--order", "production"]
    cache = [*args, "--capacity", "18", "--pipeline", "on"]
    packed = [*cache, "--lease-pool", "5", "--layout", "batch"]
    text = subprocess.check_output([*packed, "--costs", costs], text=True)
    order = fields(text, "order")
    check(order["lease_width"] == "2" and order["peak_pinned"] == "4" and int(order["ahead_leases"]) and
          int(order["hits"]) and int(order["evictions"]), "missing mixed residency or pipeline")
    sections(text, int(order["schedule_crc32c"]))
    check("jobs=16 " in text and "plan=16/16" in text, "missing wide batch")
    schedule = subprocess.check_output([*packed, "--schedule-only"], text=True)
    check(order == fields(schedule, "order") and "verified=" not in schedule, "schedule disagrees with replay")
    for more, pipeline, width in (([], 1, 4), (["--pinned-routes", "1"], 0, 9), (["--lease-pool", "1"], 0, 1)):
        other = fields(subprocess.check_output([*cache, *more, "--schedule-only"], text=True), "order")
        check(int(other["pipeline"]) == pipeline and int(other["lease_width"]) == width and
              other["schedule_crc32c"] != order["schedule_crc32c"], "wrong lease width or fallback")

    options = Namespace(pool=9, seed=1, span=16, lease_pool=5, capacity=18, pipeline="on", pinned_routes=2, layout="batch")
    digest = hashlib.sha256(raw).hexdigest()
    expected = wide_f11_order.model(trace, digest, options)
    spool = io.StringIO()
    replay.read_costs(costs, spool)
    rows = [list(map(int, line.split())) for line in spool.getvalue().splitlines()]
    replay.check_output(text, False, expected, rows)
    native_tests(root, text, trace, options, rows)
    for tag in ("peak_pinned", "hits", "victims_crc32c", "resident_crc32c", "leases_crc32c", "schedule_crc32c",
                "lease_width", "route_crc32c", "seed", "packed", "skipped_decode", "spans", "version",
                "observed_crc32c", "verified_tiles", "plan",
                "costs_1_to_8_16_32_64", "exceptions_by_slot"):
        refused(replay.check_output, text.replace(tag + "=", tag + "=99", 1), False, expected, rows)
    # Either binding of either projection may report a different matrix.
    counts = text.split("exceptions_by_slot=")
    for index in range(1, 5):
        count, rest = counts[index].split(",", 1)
        changed = [*counts[:index], f"{int(count) + 1},{rest}", *counts[index + 1:]]
        refused(replay.check_output, "exceptions_by_slot=".join(changed), False, expected, rows)
    refused(replay.check_output, text.replace("verified=A", "stale\nverified=A", 1), False, expected, rows)
    refused(replay.check_output, text.replace("16/16", "16/control"), False, expected, rows)
    # Matching totals cannot hide a B arm that skipped its priced tiles.
    skipped = re.sub(r"^(jobs=(\d+) .*plan=).*$", r"\1\2/control", text, flags=re.M)
    skipped = re.sub(r"verified=A (.*)\nverified=B .*", r"verified=A \1\nverified=B \1", skipped)
    replay.check_output(re.sub(r"^order=.*\n", "", skipped, flags=re.M), False)
    refused(replay.check_output, skipped, False, expected, rows)
    refused(replay.check_output, text.replace("projection=gate_up", "wide unavailable: missing\nprojection=gate_up", 1),
            False, expected, rows)
    refused(replay.check_output, schedule.replace("complete pool", "gpu_us=1\ncomplete pool"), False, expected, rows, True)
    cfg = root / "config"
    cfg.write_text(f"production-v1 18 5 2 1 1 {order['route_crc32c']}\n9 1 16\n" + spool.getvalue())
    fails([*runner, "--schedule-only", cfg, trace], "takes no prices")
    swapped = fixture(trace, swap=True)
    refused(wide_f11_order.model, trace, digest, options)
    fails([*runner, "--schedule-only", cfg, trace], "changed route identity")
    # Recomputed file CRC, same expert counts and positions, different ranks.
    stale = wide_f11_order.model(trace, hashlib.sha256(swapped).hexdigest(), options)
    check(stale[1]["schedule_crc32c"] != expected[1]["schedule_crc32c"] and stale[2] == expected[2],
          "rank change lost")
    refused(replay.check_output, text, False, stale, rows)
    fails(args, "needs --capacity")
    fails([*cli, "--routes", trace, "--pool", "9", "--capacity", "18"], "require --order")
    fails([*cli, "--trace", trace, "--pool", "9", "--order", "production"], "fixes submission boundaries")
    for bad in (["--capacity", "17"], ["--capacity", "28"], ["--capacity", "18", "--lease-pool", "10"],
                ["--capacity", "18", "--pinned-routes", "3"]):
        fails([*args, *bad, "--schedule-only"], "invalid lease pool")
    fails([*cache, "--schedule-only", "--costs", costs], "takes no prices")
    fails([*cache, "--schedule-only", "--bench", root], "not allowed")
    fails([*cache, "--pinned-routes", "0"], "out of range")
    for option, message in ((dict(origin=1), "from zero"), (dict(broken=True), "decode token chain"),
                            (dict(duplicate=True), "rank")):
        fixture(trace, **option)
        fails([*cache, "--schedule-only"], message)
    trace.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    fails([*cache, "--schedule-only"], "CRC")
    subprocess.run([tool, "synth", "--out", trace, "--shape", "3,9,2", "--prefill", "17", "--decode", "2",
                    "--lookahead", "0.5"], check=True, stdout=subprocess.DEVNULL)
    fails([*cache, "--schedule-only"], "lookahead histories")

    # At 64 MiB the packed layout holds more than the 1,024 rows of a layer trace.
    subprocess.run([tool, "synth", "--out", trace, "--shape", "2,9,2", "--prefill", "2049", "--decode", "1"],
                   check=True, stdout=subprocess.DEVNULL)
    for more, limit, spans in (([], "776", "3"), (["--layout", "batch"], "1080", "2"), (["--span", "2048"], "2048", "2")):
        text = subprocess.check_output([*cli, "--routes", trace, "--pool", "9", "--order", "production", "--capacity",
                                        "18", "--schedule-only", *more], text=True)
        check(fields(text, "source")["max_span"] == limit and fields(text, "order")["spans"] == spans, "wrong default span")
    for span, message in (("2049", "out of range"), ("8", "whole tiles")):
        fails([*cache, "--span", span, "--schedule-only"], message)
    subprocess.run([tool, "synth", "--out", trace, "--shape", "2,9,2", "--prefill", "8", "--decode", "1"],
                   check=True, stdout=subprocess.DEVNULL)
    fails([*cache, "--schedule-only"], "one layer prompt")

    # A one-lease rank layout cuts expert 1 after seven jobs and expert 2
    # again in the following submission. Keep the slot and rank on both sides.
    subprocess.run([tool, "synth", "--out", trace, "--shape", "1,5,5", "--prefill", "33", "--decode", "2",
                    "--seed", "8"], check=True, stdout=subprocess.DEVNULL)
    args = [*cli, "--routes", trace, "--order", "production", "--pool", "5", "--capacity", "5",
            "--pinned-routes", "1", "--pipeline", "on", "--seed", str(2**32 - 1)]
    fails([*args, "--span", "9", "--schedule-only"], "whole tiles")
    text = subprocess.check_output([*args, "--costs", costs], text=True)
    check("packed=0" in text and "jobs=7 runs=1" in text and "jobs=26 runs=1" in text, "wrong rank layout split")
    for section, plan in zip(sections(text, int(fields(text, "order")["schedule_crc32c"])),
                             ("33/64", "16/16+16/16+1/control", "32/32+1/control", "33/control")):
        check(f"jobs=33 runs=1 plan={plan}\n" in section, "wrong tile or scalar fallback")


def stock_tests(root, tool, cli, stock):
    trace = root / "production.trace"
    subprocess.run([tool, "synth", "--out", trace, "--shape", "40,256,8", "--prefill", "4096", "--decode", "256",
                    "--seed", "49"], check=True, stdout=subprocess.DEVNULL)
    # The short span leaves room for hits. The ordinary span exercises the
    # production lease limit and the final partial span.
    report = json.loads(subprocess.check_output([stock, "--trace", trace, "--capacities", "4608",
                        "--schedule", "layer:4096", "--spans", "32,776", "--pipeline", "both", "--boundary-tails", "1"]))
    runs = [r for r in report["runs"] if r["mode"] == "schedule"]
    check(len(runs) == 4 and any(r["prefill"]["hits"] for r in runs), "missing LRU coverage")
    for run in runs:
        piece, = run["pieces"]
        stats = piece["prefill"]
        pipeline = "on" if piece["pipeline"] else "off"
        text = subprocess.check_output([*cli, "--order", "production", "--schedule-only", "--routes", trace,
                                       "--pool", "256", "--capacity", "4608", "--span", str(run["span_limit"]),
                                       "--pipeline", pipeline], text=True)
        order = fields(text, "order")
        check(int(fields(text, "source")["jobs"]) == stats["pairs"] and
              int(order["lease_width"]) == piece["lease_width"], "wrong production dimensions")
        for key in ("lookups", "hits", "misses", "evictions", "leases", "ahead_leases", "peak_pinned", "peak_union"):
            check(int(order[key]) == stats[key], f"cache_replay mismatch: {key}")
        for key, values in (("resident", piece["resident_lru"]), ("victims", stats["victims"])):
            check(int(order[key + "_crc32c"]) == crc32c(struct.pack(f"<{len(values)}I", *values)),
                  f"cache_replay mismatch: {key} sequence")
        print(f"PASS stock LRU span={run['span_limit']} pipeline={pipeline} hits={stats['hits']} misses={stats['misses']}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        command = [sys.executable, "-B", replay.__file__, *sys.argv[2:6]]
        if sys.argv[6:7] == ["--stock"]:
            stock_tests(Path(directory), sys.argv[1], command, sys.argv[7])
        else:
            order_tests(Path(directory), sys.argv[1], command, sys.argv[2:6])
            print("PASS production leases, pinned LRU, projection bindings, split ranks, plans and refusals")
