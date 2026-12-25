"""Exercise the real pool runner and compare the bound jobs to independently scheduled route bytes."""

from argparse import Namespace
from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch

from test_prefill_attribution import capture as attribution_capture
from test_wide_f11_calibration import health, host
import wide_f11_calibration as cal
import wide_f11_pool as replay


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def refused(fn, *args):
    try:
        fn(*args)
    except (ValueError, KeyError):
        return
    raise RuntimeError("unexpected acceptance")


def fails(command, message):
    result = subprocess.run(command, capture_output=True, text=True)
    check(result.returncode in (1, 2) and message in result.stderr and "complete pool replay" not in result.stdout,
          f"expected refusal {message!r}, got {result.returncode}: {result.stderr[-500:]}")


def checksum(records):
    crc = 0xffffffff
    for record in records:
        for byte in struct.pack("<4I", *record):
            crc ^= byte
            for _ in range(8):
                crc = (crc >> 1) ^ (0x82f63b78 if crc & 1 else 0)
    return crc ^ 0xffffffff


def reuse(slots, pool):
    recent, histogram = [], [0] * pool
    for slot in slots:
        if slot in recent:
            histogram[recent.index(slot)] += 1
            recent.remove(slot)
        recent.insert(0, slot)
    return histogram


def labeled(batches, pool, seed, k, *, attributed=True):
    """Checksum and reuse of trace batches, given as (start, rows, layer, [(expert, columns), ...])."""
    records, visits, seen = [], [], defaultdict(int)
    for start, rows, layer, runs in batches:
        if not attributed:
            seen.clear()  # Positions are local to each batch.
        records.append((start, rows, layer, sum(len(columns) for _, columns in runs)))
        for expert, columns in runs:
            visits.append((seed + layer + expert) % pool)
            for column in columns:
                rank = (seen[start, layer, column] + column + seed) % k
                seen[start, layer, column] += 1
                records.append((start + column, rank, expert, visits[-1]))
    return checksum(records), reuse(visits, pool)


def schedule(raw, span, pool, seed):
    # The test producer writes v1 with no lookahead. Read IDs directly to
    # catch a replay that keeps the right histogram but changes job order.
    magic, version, flags, layers, experts, k, origin, n, decode = struct.unpack_from("<8s6I2Q", raw)
    check((magic, version, flags) == (b"STBLRTRC", 1, 1) and decode, "unexpected synth trace")
    offset = 48
    for _ in range(5):
        offset += 4 + struct.unpack_from("<I", raw, offset)[0]
    offset += layers * experts * 4
    stride = 8 + ((layers * k * 2 + 3) // 4 * 4)
    records, visits = [], []
    batches = 0
    for base in range(0, n, span):
        rows = min(span, n - base)
        for layer in range(layers):
            groups = defaultdict(list)
            for p in range(base, base + rows):
                at = offset + p * stride + 8 + layer * k * 2
                for rank, expert in enumerate(struct.unpack_from(f"<{k}H", raw, at)):
                    groups[expert].append((origin + p, rank, expert, (seed + layer + expert) % pool))
            order = sorted(groups, key=lambda e: (-len(groups[e]), e))
            for start in range(0, len(order), k):
                lease = [job for e in order[start:start + k] for job in groups[e]]
                for first in range(0, len(lease), 8 * k):
                    batch = lease[first:first + 8 * k]
                    records.append((origin + base, rows, layer, len(batch)))
                    records.extend(batch)
                    batches += 1
                    last = None
                    for _, _, expert, slot in batch:
                        if expert != last:
                            visits.append(slot)
                        last = expert
    return checksum(records), batches, len(visits), n * layers * k, reuse(visits, pool)


def prices(path):
    control = [2] * 8
    path.write_text(json.dumps({"gate_up": {"global": {"control": control, "64": 3},
                                            "window": {"control": control, "16": 3}},
                                 "down": {"global": {"control": control, "32": 3}}}))


def sections(text, crc):
    parts = text.split("projection=")
    check("host simulation" in parts[0] and "_us=" not in text and len(parts) == 5, "unexpected measurement")
    check(text.count(f"workload_crc32c={crc} ") == 4 and text.count(f"observed_crc32c={crc}\n") == 8,
          "runner did not reproduce the ordered workload")
    return parts[1:]


def route_tests(root, tool, cli):
    trace, costs = root / "sample.trace", root / "costs.json"
    prices(costs)
    args = [*cli, "--routes", trace, "--pool", "7", "--costs", costs, "--seed", "0"]
    for shape, n, span in (("2,4,2", 13, 11), ("1,5,5", 33, 33)):
        subprocess.run([tool, "synth", "--out", trace, "--shape", shape, "--prefill", str(n), "--decode", "3",
                        "--seed", "8", "--reuse", "0.5"], check=True, stdout=subprocess.DEVNULL)
        raw = trace.read_bytes()
        crc, batches, runs, jobs, reuse = schedule(raw, span, 7, 0)
        text = subprocess.check_output([*args, "--span", str(span)], text=True)
        check("source=synthetic_routes" in text and f"routes_sha256={hashlib.sha256(raw).hexdigest()}" in text and
              f"submissions={batches} runs={runs} jobs={jobs} batches=modeled" in text, "wrong route provenance")
        counts = []
        for part in sections(text, crc):
            check("reuse_distance=" + ",".join(map(str, reuse)) + " " in part, "wrong weight reuse")
            counts.append(part.split("exceptions_by_slot=")[1].split()[0])
        check(counts[0] == counts[1] and counts[2] == counts[3] and counts[0] != counts[2], "binding changed weights")
    # A 40-job boundary cuts the second expert after seven columns.
    check("jobs=7 runs=1" in text and "jobs=26 runs=1" in text, "wrong split")
    for part, plan in zip(sections(text, crc), ("33/64", "16/16+16/16+1/control", "32/32+1/control", "33/control")):
        check(f"jobs=33 runs=1 plan={plan}\n" in part, "wrong price selection")
    values = [int(n) for n in counts[0].split(",") if n != "-"]
    check(len(set(values)) == 5 and min(values) == 0 and max(values) > 100000, "uniform exceptions")
    replay.check_output(text, False)
    refused(replay.check_output, text, True)
    for before, after in (("verified=A", "verified=B"), ("observed_crc32c=", "observed_crc32c=7"),
                          ("reuse_distance=", "reuse_distance=1,"), ("cold_slots=5", "cold_slots=4"),
                          ("verified=A", "verified=B verified=A"), ("submissions=5", "submissions=99"),
                          ("verified_tiles=", "verified_tiles=3"), ("dispatches=", "dispatches=9"),
                          ("16/16+16/16+1/control", "16/16+16/16"), ("complete pool replay", "gpu_us=1"),
                          ("host simulation", "host simulation gpu_us=1")):
        refused(replay.check_output, text.replace(before, after, 1), False)
    fails([*cli, "--routes", trace, "--pool", "4"], "pool smaller")
    fails([*cli, "--routes", trace, "--pool", "257"], "out of range")
    fails([*args, "--span", "1025"], "out of range")
    if sys.platform != "darwin":
        fails([*args, "--bench", root / "bad"], "native Apple Silicon")
    trace.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    fails(args, "CRC")
    trace.write_bytes(raw[:-1])
    fails(args, "header describes")
    with trace.open("wb") as f:
        f.truncate((64 << 20) + 1)
    fails(args, "exceeds 64 MiB")
    subprocess.run([tool, "synth", "--out", trace, "--shape", "1,2,2", "--decode", "1"], check=True,
                   stdout=subprocess.DEVNULL)
    fails(args, "invalid prefill shape")
    return text


def native_tests(root, text, trace=None, options=None, prices=None):
    """Walk the measurement wrapper with a stand-in capture. Only the format of a native run is real."""
    shaders = [hashlib.sha256(p.read_bytes()).hexdigest() for p in cal.SHADERS]
    device = "device=Apple Synthetic Test math=safe kernels={} grouped={} wide={} revision={}\n"
    timing = " encode_us=1 gpu_us=2 wall_us=4\n"
    runner = "source=" + text.split("source=", 1)[1]
    runner = re.sub(r"(verified=A .*)\n(verified=B .*)\n", rf"\1{timing}\2{timing}\2{timing}\1{timing}", runner)
    first = runner.index("projection=")

    def native(identity, body=runner, note=""):
        return body[:first] + note + "native Metal projection replay\n" + identity + body[first:]

    good = native(device.format(*shaders, "a" * 40))
    config = root / "native.cfg"
    config.write_text("workload")
    digest = hashlib.sha256(trace.read_bytes()).hexdigest() if trace else "0"

    def measure(name, capture, record):
        def measured(args, command, env, raw):
            raw.write_text(capture)
            return record, capture

        args = Namespace(bench=root / name, routes=trace, order="production" if trace else None,
                         schedule_only=False, prices=prices, runner=[config, *cal.SHADERS],
                         **(vars(options) if trace else dict(pool=7, seed=0)))
        command = [*args.runner, "--bench", config]
        if trace:
            command.append(trace)
        with (patch.object(replay.sys, "platform", "darwin"), patch.object(replay.platform, "machine", lambda: "arm64"),
              patch.object(cal.suite, "host", host), patch.object(cal.suite, "measured", measured),
              redirect_stdout(io.StringIO())):
            replay.measure(args, command, config, digest)

    measure("good", good, health())
    attempt = json.loads((root / "good/attempt.json").read_text())
    check("refused" not in attempt and attempt["raw_sha256"] == hashlib.sha256(good.encode()).hexdigest() and
          attempt["revision"] == "a" * 40, "wrong native evidence")
    missing = native(device.format(*shaders[:2], "", "a" * 40), note="wide unavailable: no pipeline\n")
    refused(measure, "missing", missing, health())
    if trace:
        check(attempt["production_order"]["prices"] == prices and attempt["sha256"] == digest, "wrong order evidence")
        refused(measure, "stale", good.replace("leases_crc32c=", "leases_crc32c=3", 1), health())
    # A missing library must drop all reachable widths and run A on both arms.
    fallback = []
    longest = max(map(int, re.findall(r"^jobs=(\d+)", missing, re.M)))
    for line in missing.splitlines():
        if line.startswith("costs_"):
            for width, cost in zip((16, 32, 64), line.split(",")[-3:]):
                if int(cost) and longest > width // 2:
                    line += f" unsupported={width}"
        if line.startswith("jobs="):
            line = line.split(" plan=")[0] + " plan=" + line.split()[0][5:] + "/control"
        if line.startswith("verified=A"):
            control = line.replace("verified=A", "verified=B")
        if line.startswith("verified=B"):
            line = control
        fallback.append(line)
    measure("control", "\n".join(fallback) + "\n", health())
    bad = dict(mock=good.replace("device=Apple Synthetic Test", "device=Mock"), simulation=text,
               revision=good.replace("a" * 40, "unknown"), shader=good.replace(shaders[1], shaders[0]),
               silent=native(device.format(*shaders[:2], "", "a" * 40)), nan=good.replace("gpu_us=2", "gpu_us=nan", 1),
               zero=good.replace("wall_us=4", "wall_us=0", 1), partial=good.replace("complete pool replay\n", ""))
    for name, capture in bad.items():
        check(capture != good, f"unchanged {name} capture")
        refused(measure, name, capture, health())
        check("refused" in json.loads((root / name / "attempt.json").read_text()), f"unmarked {name} capture")
    for name, change in (("failed", dict(exit=1)), ("busy", dict(busy=["other"])), ("hot", dict(thermal_warning=True))):
        refused(measure, name, good, dict(health(), **change))
    try:
        measure("good", good, health())
    except FileExistsError:
        return
    raise RuntimeError("overwrote native evidence")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def layer_tests(root, cli):
    path = root / "layer.jsonl"
    args = [*cli, "--trace", path, "--pool", "4", "--seed", "0"]
    rows = attribution_capture()
    write_rows(path, rows)
    text = subprocess.check_output(args, text=True)
    records = []
    for i, row in enumerate(r for r in rows if "expert_jobs" in r):
        layer = row["layer"]
        records.append((row["span_start"], row["span_rows"], layer, row["expert_jobs"]))
        records.extend((p, 0, i, (i + layer) % 4) for p in row["job_positions"])
    sections(text, checksum(records))
    check("source=trace_positions" in text and "batches=trace ids_and_ranks=synthetic\n" in text, "invented IDs")
    for field, value in (("call_id", "5"), ("layer", 1), ("seq", 0), ("job_positions", [2042] * 8),
                         ("job_positions", [2042.0] * 8)):
        bad = deepcopy(rows)
        next(r for r in bad if "expert_jobs" in r)[field] = value
        write_rows(path, bad)
        refused(replay.layer_trace, path, io.StringIO())

    # The same run index now consumes different experts. Rank-strided
    # scratch and shared gate inputs must also work without attribution.
    rows = [dict(kind="mixed", expert_jobs=9, expert_runs=[9], dispatches=13)] * 2
    rows.append(dict(positions=9, spans=1, expert_layers=1, expert_top_k=2, expert_run_count=2, routed_batches=2,
                     stages={"routed": {"dispatches": 8}, "rank_swiglu": {"dispatches": 18}},
                     expert_run_jobs=18, jobs_per_expert={"9": 2}, jobs_by_layer_expert=[9, 9]))
    write_rows(path, rows)
    text = subprocess.check_output(args, text=True)
    records = []
    for expert in (0, 1):
        records.append((0, 9, 0, 9))
        records.extend((p, p % 2, expert, expert) for p in range(9))
    sections(text, checksum(records))
    check("source=trace_counts" in text and "batches=trace ids_and_ranks=synthetic positions=synthetic\n" in text and
          "packed=0" in text and "cold_slots=2" in text and
          text.count("dispatches=4 verified_tiles=0") == 8, "wrong unpriced control")
    check(text == subprocess.check_output(args, text=True), "nondeterministic layer replay")
    costs = root / "rank.json"
    costs.write_text(json.dumps({p: {b: {"control": [2] * 8, "16": 1} for b in ("global", "window")}
                                 for p in ("gate_up", "down")}))
    priced = subprocess.check_output([*args, "--costs", costs], text=True)
    check(priced.count("verified=B dispatches=2 verified_tiles=2") == 4, "rank-strided tile selection")
    fails([*args, "--routes", path], "not allowed")
    fails([*args, "--span", "9"], "fixes submission boundaries")
    rows[-1]["expert_run_jobs"] -= 1
    write_rows(path, rows)
    fails(args, "wrong run totals")

    # Three experts share each submission. The next one moves on to three
    # others, so a weight returns only after the rest of the pool.
    rows = [dict(kind="mixed", expert_jobs=16, expert_runs=[9, 5, 2], dispatches=9)] * 3
    rows.append(dict(positions=24, spans=1, expert_layers=1, expert_top_k=2, expert_run_count=9, routed_batches=3,
                     stages={"routed": {"dispatches": 24}, "batch_swiglu": {"dispatches": 3}}, expert_run_jobs=48,
                     jobs_per_expert={"9": 3, "5": 3, "2": 3}, jobs_by_layer_expert=[24, 24]))
    write_rows(path, rows)
    batches = []
    for i in range(3):
        columns = [(16 * i + j) % 9 for j in range(16)]
        parts = (columns[:9], columns[9:14], columns[14:])
        batches.append((0, 9, 0, [((3 * i + j) % 6, sorted(part)) for j, part in enumerate(parts)]))
    text = subprocess.check_output([*cli, "--trace", path, "--pool", "6", "--seed", "0"], text=True)
    for part in sections(text, labeled(batches, 6, 0, 2, attributed=False)[0]):
        check("reuse_distance=0,0,0,0,0,3 " in part, "weights stayed in use across submissions")
    fails([*cli, "--trace", path, "--pool", "2"], "increase pool")


def spool_tests(root, runner):
    path = root / "spool"
    costs = ("0 " * 11 + "\n") * 4
    head = "4 0 0\n" + costs + "9 1 2 0 0 0\n"
    body = "9 1 9\n9 1 9\n0 2 2 18\n"
    for raw in ("", "-1", "257", "4 4294967296", head + body[:-3], head + body + "1",
                head + "9 1 8", head + "9 5", head + "17 1 17", head + body.replace("0 2 2", "0 2 3"),
                head.replace("9 1 2", "8388608 1 2"), head + "9 1 0",
                head.replace("0 0 0 ", "1 0 0 ", 1) + body, "4 0 1\n" + costs):
        path.write_text(raw)
        fails([*runner, "--verify", path], "FAIL wide F11 pool")
    fails([*runner, "--bench", path], "requires native Metal")

    def attributed(pool, seed, shape, batches):
        lines = [f"{pool} {seed} 0", costs, shape]
        for start, rows, layer, runs in batches:
            columns = [column for _, run in runs for column in run]
            lines += [f"{len(columns)} {len(runs)} " + " ".join(str(len(run)) for _, run in runs),
                      f"{layer} {start} {rows} " + " ".join(str(start + column) for column in columns)]
        jobs = sum(len(run) for batch in batches for _, run in batch[3])
        lines.append(f"0 {len(batches)} {sum(len(batch[3]) for batch in batches)} {jobs}")
        path.write_text("\n".join(lines))
        return [*runner, "--verify", path]

    # Two layers and a one-position tail. Each position holds two experts and
    # both ranks, and the experts keep rotating across layers and spans.
    whole, front, back, one = range(16), range(9), range(9, 16), range(1)
    batches = [(5, 16, 0, [(3, whole)]), (5, 16, 0, [(4, front), (0, back)]),
               (5, 16, 1, [(1, front), (2, back)]), (5, 16, 1, [(3, whole)]),
               (21, 1, 0, [(4, one), (0, one)]), (21, 1, 1, [(1, one), (2, one)])]
    crc, distances = labeled(batches, 5, 3, 2)
    text = subprocess.check_output(attributed(5, 3, "17 2 2 1 5 16", batches), text=True)
    for part in sections(text, crc):
        check("reuse_distance=" + ",".join(map(str, distances)) + " " in part, "wrong attributed reuse")
    # The last run skips expert 0, already at its positions. Two experts
    # cannot cover a run that meets both of them.
    batches = [(0, 9, 0, [(0, front)]), (0, 9, 0, [(1, range(5))]), (0, 9, 0, [(1, range(5, 9))])]
    sections(subprocess.check_output(attributed(2, 0, "9 1 2 1 0 9", batches), text=True), labeled(batches, 2, 0, 2)[0])
    fails(attributed(2, 0, "9 1 2 1 0 9", [(0, 9, 0, [(0, range(5)), (1, range(5, 9))]), (0, 9, 0, [(0, front)])]),
          "increase pool")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        command = [sys.executable, "-B", replay.__file__, *sys.argv[2:]]
        spool_tests(root, sys.argv[2:])
        native_tests(root, route_tests(root, sys.argv[1], command))
        layer_tests(root, command)
    print("PASS ordered F11 pool replay, position and count traces, selection, parity, native evidence and refusals")
