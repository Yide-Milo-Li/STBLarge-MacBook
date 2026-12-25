"""Rebuild the ordered trace and check the LRU runs of cache_replay v3."""
from collections import Counter, OrderedDict
import hashlib
import json
from pathlib import Path
import struct
import subprocess

from capacity_probe import WIDTH
from check_prefill_profile import require
from draft_experiment_analysis import count
from prefill_arms import LIMITS, SWITCHES
from prefill_evidence import unique_fields
import run_suite_session as suite


def same(where, actual, expected):
    """Keep bool distinct from int and stop at the first differing field or key."""
    if type(actual) is type(expected):
        if isinstance(expected, dict):
            require(actual.keys() == expected.keys(), f"{where}: different fields {actual.keys() ^ expected.keys()}")
            for key, value in expected.items():
                same(f"{where}.{key}", actual[key], value)
            return
        if isinstance(expected, list):
            for i, (a, b) in enumerate(zip(actual, expected)):
                same(f"{where}[{i}]", a, b)
            require(len(actual) == len(expected), f"{where}: expected {len(expected)} entries, got {len(actual)}")
            return
        if actual == expected:
            return
    raise ValueError(f"{where}: expected {str(expected)[:100]}, got {str(actual)[:100]}")


def crc32c(data):
    def entry(x):
        for _ in range(8):
            x = (x >> 1) ^ (0x82F63B78 if x & 1 else 0)
        return x

    table = [entry(i) for i in range(256)]
    crc = 0xFFFFFFFF
    for b in data:
        crc = table[(crc ^ b) & 255] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def ordered_trace(plan, control, raw):
    """Only the fresh, forced chunked open can dump every rank through the ABI."""
    m = plan["model"]
    layers, experts, k = m["layers"], m["experts"], m["top_k"]
    prompt, decode = len(plan["ids"]), plan["first"] + plan["steady"]
    stride = layers * k
    require(len(raw) == (prompt + decode) * stride * 4, "incomplete or trailing STBL_DUMP_ROUTES records")
    synthetic = plan["input"]["source"] == "fixture"
    data = bytearray(struct.pack("<8s6I2Q", b"STBLRTRC", 2, synthetic, layers, experts, k, 0, prompt, decode))
    # Training screens match the model registry revision. The plan digest still binds the local checkpoint.
    revision = suite.digest(plan["build"]["checkpoint"]) if synthetic else plan["input"]["revision"]
    for value in (revision, plan["input"]["source"],
                  "STBL_DUMP_ROUTES:" + hashlib.sha256(raw).hexdigest(), plan["build"]["library"],
                  suite.digest(plan), plan["input"]["sha256"]):
        data.extend(struct.pack("<I", len(value)) + value.encode("ascii"))
    data.extend(bytes(4 * layers * experts))
    inputs = list(plan["ids"])
    chosen = [-1] * prompt
    offset = 0
    for row in control["calls"]:
        same("control call offset", row["offset"], offset)
        offset += count(row["positions"], 1, prompt - offset)
        chosen[offset - 1] = count(row["token"], 0, m["vocab"] - 1)
    same("control prompt length", offset, prompt)
    for name in ("first", "steady"):
        window = control[name]
        require(len(window["tokens"]) == plan[name], f"control.{name}: incomplete continuation")
        inputs.extend(window["tokens"])
        chosen.extend(count(t, 0, m["vocab"] - 1) for t in window["tokens"][1:] + [window["next"]])
    routes, packed = [], bytearray()
    for i, row in enumerate(struct.iter_unpack(f"<{stride}i", raw)):
        if i >= prompt:
            same(f"decode input at position {i}", inputs[i], chosen[i - 1])
        for j in range(0, stride, k):
            group = row[j:j + k]
            if len(set(group)) != k or min(group) < 0 or max(group) >= experts:
                raise ValueError(f"invalid ranked experts at position {i}, layer {j // k}: {group}")
        routes.append(row)
        ids = struct.pack(f"<{stride}H", *row)
        packed.extend(ids)
        data.extend(struct.pack("<IIii", i, i >= prompt, inputs[i], chosen[i]) + ids + bytes(-len(ids) % 4))
    data.extend(struct.pack("<I", crc32c(data)))
    return data, routes, crc32c(packed)


def verify_trace(actual, expected, model, records):
    """Compare even padding and provenance, including changes with a recomputed CRC."""
    require(len(actual) == len(expected), "ordered.trace: incomplete or trailing bytes")
    if actual == expected:
        return
    step = 16 + (2 * model["layers"] * model["top_k"] + 3) // 4 * 4
    start = len(expected) - 4 - step * records
    byte = next(i for i, (x, y) in enumerate(zip(actual, expected)) if x != y)
    if byte < start:
        raise ValueError(f"ordered.trace header or provenance differs at byte {byte}")
    if byte >= len(expected) - 4:
        raise ValueError("ordered.trace CRC32C differs")
    pos, index = divmod(byte - start, step)
    if index < 16:
        field = ("position", "kind", "input", "prediction")[index // 4]
    else:
        layer, rank = divmod((index - 16) // 2, model["top_k"])
        field = f"layer {layer}, rank {rank}" if layer < model["layers"] else "padding"
    raise ValueError(f"ordered.trace record {pos}: {field} differs")


def replay(binary, trace, plan, settings, ids_crc):
    m = plan["model"]
    pipeline = settings[SWITCHES["pipeline"]] == "1"
    cap, tail = (int(settings[LIMITS[key]]) for key in ("span-cap", "short-tail"))
    # Version 3 provides ordered victims and a control with the same call
    # boundaries. Only its unchanged LRU policies correspond to ABI calls.
    cmd = [Path(binary).resolve(), "--trace", trace, "--capacities", str(plan["capacity"]),
           "--schedule", plan["schedule"], "--spans", str(plan["span_limit"]),
           "--pipeline", "on" if pipeline else "off", "--span-cap", str(cap), "--short-tail", str(tail),
           "--first", str(plan["first"]), "--steady", str(plan["steady"]),
           "--slot-bytes", str(m["slot_bytes"]), "--boundary-tails", "1"]
    done = subprocess.run(cmd, capture_output=True, text=True)
    require(done.returncode == 0, f"cache_replay exited {done.returncode}: {done.stderr.strip()}")
    report = json.loads(done.stdout, object_pairs_hook=unique_fields)
    runs = report.pop("runs")
    header = dict(version=2, synthetic=plan["input"]["source"] == "fixture", layers=m["layers"],
                  experts=m["experts"], top_k=m["top_k"], prefill_records=len(plan["ids"]),
                  decode_records=plan["first"] + plan["steady"], lookahead1=False, lookahead2=False, ids_crc32c=ids_crc)
    assumptions = dict(cold_start=True, mtp=False, prefetch="none", lookahead="ignored",
                       capture_settings_verified=False, decode="single_step_lru")
    same("replay", report, dict(schema="qwen4-cache-replay", version=3, trace=header, assumptions=assumptions,
                                slot_bytes=m["slot_bytes"], pool=m["experts"], pinned_routes=2,
                                acquire_limit=min(m["experts"], WIDTH * m["top_k"]), unused_decode_records=0))
    require(type(runs) is list and len(runs) == 2, "expected chunked_control and schedule runs")
    for i, run in enumerate(runs):
        expected = dict(mode="schedule" if i else "chunked_control", retention="lru", production_retention=True,
                        capacity=plan["capacity"], span_limit=plan["span_limit"] if i else 0,
                        span_cap=cap, short_tail=tail, pipeline_requested=bool(i and pipeline))
        same(f"run {i}", {key: run[key] for key in expected}, expected)
        same(f"run {i} policies", [[p["retention"], p["production_retention"], p["tail_positions"]]
                                  for p in run["policies"]],
             [["lru", True, 0]] + ([["boundary_recency", False, 1]] if i else []))
    return runs


class Cache:
    """Independent victim scan in acquisition order, across all calls and both decode windows."""

    def __init__(self, plan, routes):
        self.capacity, self.model, self.routes = plan["capacity"], plan["model"], routes
        self.keys = OrderedDict()

    def window(self, start, spans, layer=False, pipeline=False):
        m = self.model
        k, experts = m["top_k"], m["experts"]
        width = min(WIDTH * k, experts // 2 if pipeline else experts)
        counts = [dict(lookups=0, misses=0) for _ in range(m["layers"])]
        w = dict(start=start, tokens=sum(spans), spans=len(spans), pairs=sum(spans) * len(counts) * k,
                 leases=0, ahead_leases=0, peak_union=0, peak_pinned=0, victims=[], layers=counts)
        for n in spans:
            rows = self.routes[start:start + n]
            for i, stats in enumerate(counts):
                uses = Counter(i * experts + e for row in rows for e in row[i * k:(i + 1) * k])
                # Chunked and decode acquire in first-use order. Layer prefill
                # schedules hits first even on a one-position final span.
                order = list(uses)
                if layer:
                    order.sort(key=lambda key: (key not in self.keys, -uses[key], key))
                stats["lookups"] += len(order)
                w["peak_union"] = max(w["peak_union"], len(order))
                for j in range(0, len(order), width):
                    batch = order[j:j + width]
                    held = width if pipeline and j else 0
                    w["leases"] += 1
                    w["ahead_leases"] += int(bool(held))
                    w["peak_pinned"] = max(w["peak_pinned"], held + len(batch))
                    # Pull every hit out before choosing victims. A preceding
                    # pinned lease is newest and capacity covers both leases.
                    for key in batch:
                        if self.keys.pop(key, None) is None:
                            stats["misses"] += 1
                    while len(self.keys) + len(batch) > self.capacity:
                        w["victims"].append(self.keys.popitem(last=False)[0])
                    self.keys.update(dict.fromkeys(batch, True))
            start += n
        lookups = sum(c["lookups"] for c in counts)
        misses = sum(c["misses"] for c in counts)
        w.update(lookups=lookups, hits=lookups - misses, misses=misses, evictions=len(w["victims"]),
                 read_bytes=misses * m["slot_bytes"])
        return w

    def residents(self, stage, piece):
        by_layer = Counter(key // self.model["experts"] for key in self.keys)
        same(stage + ".resident_lru", piece["resident_lru"], list(self.keys))
        same(stage + ".resident_by_layer", piece["resident_by_layer"],
             [by_layer[i] for i in range(self.model["layers"])])


def aggregate(windows):
    total = dict(start=0)
    for field in ("tokens", "spans", "pairs", "leases", "ahead_leases", "lookups", "hits", "misses",
                  "evictions", "read_bytes", "peak_union", "peak_pinned"):
        combine = max if field.startswith("peak_") else sum
        total[field] = combine(w[field] for w in windows)
    total["layers"] = [{key: sum(row[key] for row in rows) for key in ("lookups", "misses")}
                       for rows in zip(*(w["layers"] for w in windows), strict=True)]
    return total
