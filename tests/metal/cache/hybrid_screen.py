"""Screen Qwen4 prefill schedules with cache_replay v2. No device timings."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decode"))
import prefill_cases as cases
from check_prefill_hybrid import SYNTHETIC
from prefill_hybrid import schedule


SLOTS = (3840, 4096, 4608)
PROMPTS = (4096, 8192, 16384, 32768)
TAILS = (8, 16, 32, 64, 128)
SOURCES = ("synthetic", *cases.MIXES)
LAYERS, EXPERTS, K, WIDTH = 40, 256, 8, 8
SLOT_BYTES = 4374528
WINDOW = 128
WINDOWS = ("prefill", "first_decode", "steady_decode")
METRICS = ("misses", "lookups", "read_bytes")
ASSUMPTIONS = dict(cold_start=True, mtp=False, prefetch="none", lookahead="ignored",
                   capture_settings_verified=False, decode="single_step_lru")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def crc_entry(i):
    for _ in range(8):
        i = (i >> 1) ^ (0x82F63B78 if i & 1 else 0)
    return i


CRC32C = tuple(map(crc_entry, range(256)))


def crc32c(crc, data):
    crc ^= 0xffffffff
    for byte in data:
        crc = CRC32C[(crc ^ byte) & 255] ^ (crc >> 8)
    return crc ^ 0xffffffff


def training(ckpt, source):
    import tokenizers
    path = cases.tokenizer_path(ckpt)
    try:
        tokenizer = tokenizers.Tokenizer.from_file(str(path))
        cycle = cases.training_cycle(lambda s: tokenizer.encode(s, add_special_tokens=False).ids, source)
    except Exception as error:
        raise ValueError(f"cannot encode the {source} training mix: {error}") from error
    require(cycle, "empty training cycle")
    return cycle, dict(tokenizer_sha256=sha256(path), tokenizer_version=tokenizers.__version__,
                       revision=cases.suite.load(cases.MODEL / "model.json")["revision"],
                       training_sha256=cases.suite.sha256_lf(cases.TRAIN), keys=cases.MIXES[source])


def prepare(path, source, ckpt, staged):
    """Take one private snapshot, binding each replay to its ordered IDs independently of replay JSON."""
    require(path.is_file(), "trace must be a regular file")
    digest = hashlib.sha256()
    consumed = hashlib.sha256()
    with path.open("rb") as f, staged.open("xb") as out:
        def read(size):
            data = f.read(size)
            require(len(data) == size, "truncated trace")
            digest.update(data)
            return data

        raw = bytearray(read(48))
        magic, version, flags, layers, experts, k, start, n, d = struct.unpack("<8s6I2Q", raw)
        require(magic == b"STBLRTRC" and version in (1, 2) and not flags & ~7, "invalid RouteTrace header")
        require((layers, experts, k) == (LAYERS, EXPERTS, K), "expected Qwen4 shape 40,256,8")
        require(start == 0 and WIDTH < n <= max(PROMPTS), "need a complete prompt of 9..32768 positions")
        require(2 * WINDOW <= d <= max(PROMPTS), "need 256..32768 consecutive decode records")
        synthetic = source == "synthetic"
        require(synthetic == bool(flags & 1), "source and synthetic flag disagree")
        strings = []
        for _ in range(6 if version == 2 else 5):
            block = read(4)
            length, = struct.unpack("<I", block)
            require(length <= 4096, "invalid trace string length")
            strings.append(read(length))
            raw += block + strings[-1]
        extra = {}
        if synthetic:
            require(strings[:2] == [b"synthetic", b"synthetic"] and
                    (version == 1 or strings[-1] in (b"", b"synthetic")), "expected synthetic workload")
        else:
            require(version == 2 and ckpt is not None, "training requires RouteTrace v2 and --ckpt")
            # A cleared flag alone cannot turn a trace that names a generator or mock into a capture.
            require(not any(word.encode() in s.lower() for s in strings for word in SYNTHETIC),
                    "synthetic label in a training trace")
            cycle, extra = training(ckpt, source)
            require(strings[0] == extra["revision"].encode(), "wrong training model revision")

        # A score-bearing 32K capture can carry over 1 GiB of unused floats.
        # Verify those arrays and the original CRC once, then replay only the compact records.
        scores = struct.Struct(f"<{layers * experts}f")
        raw += read(scores.size)
        distances = [j for j in (1, 2) if flags & (1 << j)]
        if distances:
            original_crc = crc32c(0, raw)
            struct.pack_into("<I", raw, 12, flags & 1)
            compact_crc = crc32c(0, raw)
        out.write(raw)
        prefix = 16 if version == 2 else 8
        end = prefix + layers * k * 2
        stride = end + len(distances) * scores.size
        require(f.tell() + (n + d) * stride + 4 == path.stat().st_size, "wrong trace size")
        crc = 0
        for i in range(n + d):
            row = read(end)
            if not synthetic and i < n:
                require(struct.unpack_from("<i", row, 8)[0] == cycle[i % len(cycle)],
                        f"prompt differs from the ordered {source} training mix at {i}")
            out.write(row)
            if i < n + 2 * WINDOW:
                consumed.update(row[prefix:])
            crc = crc32c(crc, row[prefix:])
            if distances:
                original_crc = crc32c(original_crc, row)
                compact_crc = crc32c(compact_crc, row)
                for distance in distances:
                    block = read(scores.size)
                    original_crc = crc32c(original_crc, block)
                    values = scores.unpack(block)
                    require(all(map(math.isfinite, values)) and not any(values[-distance * experts:]),
                            f"invalid lookahead {distance} at record {i}")
        trailer = read(4)
        require(not f.read(1), "trailing trace data")
        if distances:
            require(trailer == struct.pack("<I", original_crc), "original trace CRC32C mismatch")
            trailer = struct.pack("<I", compact_crc)
        out.write(trailer)
    header = dict(version=version, synthetic=synthetic, layers=layers, experts=experts, top_k=k,
                  prefill_records=n, decode_records=d, lookahead1=bool(flags & 2),
                  lookahead2=bool(flags & 4), ids_crc32c=crc)
    return dict(trace=header, source=source, sha256=digest.hexdigest(), consumed_ids_sha256=consumed.hexdigest(),
                unused_decode_records=d - 2 * WINDOW, **extra)


def span_capacity(n, limit, cap, target):
    width = min(n, limit, cap or n)
    if width < n:
        width -= width % WIDTH
    require(width > WIDTH, "layer call would fall back to chunked")
    passes = (n - 1) // width + 1
    if target and n - (passes - 1) * width > target:
        shorter = (n - 1) // passes // WIDTH * WIDTH
        if shorter > WIDTH and n - passes * shorter <= target:
            return shorter
    return width


def match(row, **expected):
    # Python considers True == 1. JSON booleans and counters have distinct contracts.
    for field, value in expected.items():
        require(type(row[field]) is type(value) and row[field] == value, f"wrong replay {field}")


def window(w, start, tokens, spans, layer=False, pipeline=False):
    match(w, start=start, tokens=tokens, spans=spans, pairs=tokens * LAYERS * K)
    fields = (*METRICS, "hits", "leases", "ahead_leases", "evictions", "spans")
    require(all(type(w[k]) is int and 0 <= w[k] < 2**64 for k in fields), "invalid replay count")
    require(len(w["layers"]) == LAYERS, "wrong layer count")
    for row in w["layers"]:
        require(type(row["misses"]) is type(row["lookups"]) is int and
                0 <= row["misses"] <= row["lookups"] <= min(tokens * K, spans * EXPERTS)
                and row["lookups"] >= spans * K, "invalid layer counts")
    require(all(w[k] == sum(row[k] for row in w["layers"]) for k in ("lookups", "misses")),
            "inconsistent layer totals")
    require(w["lookups"] == w["hits"] + w["misses"] and w["read_bytes"] == w["misses"] * SLOT_BYTES
            and w["evictions"] <= w["misses"], "inconsistent replay costs")
    # Each layer of a span or forward ends with one lease. Only a layer span can fill others before it.
    extra = w["leases"] - spans * LAYERS
    require(0 <= extra * WIDTH * K < w["lookups"] <= w["leases"] * WIDTH * K and (layer or not extra) and
            w["ahead_leases"] == (extra if pipeline else 0), "inconsistent leases")
    return {k: w[k] for k in fields}


def reduce_run(run, calls, limit, cap, pipeline, n):
    pieces = []
    start = resident = 0
    for raw, call in zip(run["pieces"], calls, strict=True):
        mode, size = call["path"], call["positions"]
        layer = mode == "layer"
        width = span_capacity(size, limit, cap, call.get("target", 0)) if layer else 0
        step = width or WIDTH
        passes = (size - 1) // step + 1
        last = size - (passes - 1) * step
        match(raw, requested_mode=mode, mode=mode, pipeline=layer and pipeline, span_capacity=width,
              lease_width=WIDTH * K, span_lengths=[step] * (passes - 1) + [last])
        require(all(type(length) is int for length in raw["span_lengths"]), "noninteger span length")
        costs = window(raw["prefill"], start, size, passes, layer, layer and pipeline)
        require(costs["evictions"] == max(0, resident + costs["misses"] - run["capacity"]),
                "inconsistent prefill evictions")
        resident += costs["misses"] - costs["evictions"]
        order = raw["resident_lru"]
        require(len(order) == resident == len(set(order)) and resident <= run["capacity"]
                and all(type(key) is int and 0 <= key < LAYERS * EXPERTS for key in order),
                "invalid resident order")
        # Compare split controls at the cut without retaining thousands of resident IDs.
        pieces.append(dict(mode=mode, tokens=size, span_capacity=width, last_span=last, pipeline=layer and pipeline,
                           lease_width=raw["lease_width"], prefill=costs,
                           lru_sha256=hashlib.sha256(struct.pack(f"<{resident}I", *order)).hexdigest()))
        start += size
    require(start == n and run["resident_lru"] == order, "incomplete replay schedule")
    prefill = {key: sum(p["prefill"][key] for p in pieces) for key in pieces[0]["prefill"]}
    match(run["prefill"], start=0, tokens=n, pairs=n * LAYERS * K, **prefill)
    row = dict(pieces=pieces, prefill=prefill)
    for i, name in enumerate(WINDOWS[1:]):
        costs = window(run[name], n + i * WINDOW, WINDOW, WINDOW)
        require(costs["evictions"] == max(0, resident + costs["misses"] - run["capacity"]),
                "inconsistent decode evictions")
        resident += costs["misses"] - costs["evictions"]
        row[name] = costs
    return row


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def invalid_number(value):
    raise ValueError(f"expected integer replay counts, got {value}")


def replay(args, path, header, calls, cap, pipelines):
    target = calls[0].get("target", 0)
    plan = ",".join(f"{c['path']}:{c['positions']}" for c in calls)
    cmd = [args.replay, "--trace", path, "--schedule", plan, "--spans", str(args.span_limit),
           "--span-cap", str(cap), "--short-tail", str(target), "--pipeline",
           "both" if len(pipelines) == 2 else "on" if pipelines[0] else "off",
           "--capacities", ",".join(map(str, args.capacities)), "--first", str(WINDOW), "--steady", str(WINDOW)]
    # v2 has four retention rules. Release each report before invoking the next schedule.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.run(cmd, stdout=out, stderr=err, timeout=300)
        err.seek(0)
        require(proc.returncode == 0, f"cache_replay failed for {plan}: {err.read(2048).decode(errors='replace')}")
        require(out.tell() <= 8 << 20, "oversized replay output")
        out.seek(0)
        data = json.load(out, object_pairs_hook=unique_object, parse_float=invalid_number, parse_constant=invalid_number)
    match(data, schema="qwen4-cache-replay", version=2, slot_bytes=SLOT_BYTES, pinned_routes=2, pool=EXPERTS,
          acquire_limit=WIDTH * K, unused_decode_records=header["decode_records"] - 2 * WINDOW)
    match(data["trace"], **dict(header, lookahead1=False, lookahead2=False))
    match(data["assumptions"], **ASSUMPTIONS)
    expected = [(slots, p, r) for slots in args.capacities for p in pipelines
                for r in ("lru", "recency", "frequency", "tail")]
    reduced = {}
    for run, (slots, pipeline, rule) in zip(data["runs"], expected, strict=True):
        require(not {"policies", "tail_positions", "boundary_tails"} & run.keys(), "unexpected retention experiment")
        match(run, mode="schedule", capacity=slots, pipeline_requested=pipeline, retention=rule,
              span_limit=args.span_limit, span_cap=cap, short_tail=target, production_retention=rule == "lru")
        if rule == "lru":
            reduced[slots, pipeline] = reduce_run(run, calls, args.span_limit, cap, pipeline, header["prefill_records"])
    return reduced


def delta(run, control):
    return {w: {k: run[w][k] - control[w][k] for k in METRICS} for w in WINDOWS}


def compare(arms):
    """A veto always uses the unsplit, forced chunked call, including for an unaligned suffix."""
    for name, run in arms.items():
        if name == "chunked":
            continue
        diff = delta(run, arms["chunked"])
        run["vs_chunked"] = diff
        run["regressions"] = [w for w in WINDOWS[1:] if diff[w]["misses"] > 0]
        kind, _, tail = name.partition(":")
        if kind in ("short-tail", "split-layer", "hybrid"):
            run["vs_layer"] = delta(run, arms["layer"])
        if kind == "short-tail":
            run["target_met"] = run["pieces"][0]["last_span"] <= int(tail)
            run["plan_changed"] = run["pieces"][0]["span_capacity"] != arms["layer"]["pieces"][0]["span_capacity"]
        if kind == "hybrid":
            split = arms.get(f"split-layer:{tail}")
            if split:
                require(split["pieces"][0] == run["pieces"][0], "different layer prefixes at the same split")
                run["vs_split_layer"] = delta(run, split)
            # At a forward boundary, restarting the chunked tile stream changes no acquisition.
            split_name = f"split-chunked:{tail}"
            run["chunked_split_control"] = split_name if split_name in arms else "aligned"
            run["vs_split_chunked"] = delta(run, arms.get(split_name, arms["chunked"]))


def screen(args, path, header):
    n = header["prefill_records"]
    calls, skipped = schedule(n, args.tails)
    require(any(key.startswith("hybrid:") for key in calls), "no eligible hybrid split")
    for t in args.tails:
        if f"hybrid:{t}" in calls and (n - t) % WIDTH:
            calls[f"split-chunked:{t}"] = [dict(path="chunked", positions=x) for x in (n - t, t)]

    pipelines = {"both": [False, True], "off": [False], "on": [True]}[args.pipeline]
    scenarios = []
    # Pure chunked controls have no layer settings. Run each only once for all configurations.
    controls = {name: replay(args, path, header, arm, 0, [False]) for name, arm in calls.items()
                if all(c["path"] == "chunked" for c in arm)}
    for cap in args.span_caps:
        runs = {(slots, p): {name: dict(rows[slots, False]) for name, rows in controls.items()}
                for slots in args.capacities for p in pipelines}
        for name, arm in calls.items():
            if name not in controls:
                for key, row in replay(args, path, header, arm, cap, pipelines).items():
                    runs[key][name] = row
        for (slots, pipeline), arms in runs.items():
            compare(arms)
            scenarios.append(dict(capacity=slots, span_cap=cap, pipeline=pipeline, arms=arms))
    return dict(skipped=skipped, scenarios=scenarios)


def verdict(traces, tails):
    """Require every supplied trace and capacity for a given layer setting. Never pool misses."""
    results = {}
    for i, trace in enumerate(traces):
        for scenario in trace["scenarios"]:
            for t in tails:
                for kind in ("hybrid", "short-tail"):
                    name = f"{kind}:{t}"
                    key = scenario["span_cap"], scenario["pipeline"], name
                    failures = results.setdefault(key, [])
                    arm = scenario["arms"].get(name)
                    if not arm:
                        reasons = ["ineligible"]
                    else:
                        reasons = list(arm["regressions"])
                        if kind == "short-tail":
                            if not arm["target_met"]:
                                reasons.append("target_missed")
                            if not arm["plan_changed"]:
                                reasons.append("unchanged_span")
                    if reasons:
                        failures.append(dict(trace=i, capacity=scenario["capacity"], reasons=reasons))
    return [dict(span_cap=cap, pipeline=p, arm=name, survives=not failures, failures=failures)
            for (cap, p, name), failures in results.items()]


def run(args):
    require(args.replay.is_file(), "expected a cache_replay executable")
    args.replay = args.replay.resolve()
    binary = sha256(args.replay)
    traces = []
    inputs = [spec.partition("=") for spec in args.trace]
    for source, _, file in inputs:
        require(source in SOURCES and file, "use --trace synthetic=FILE, prose=FILE or code=FILE")
    for source, _, file in inputs:
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "input.trace"
            evidence = prepare(Path(file), source, args.ckpt, path)
            require(all(evidence["consumed_ids_sha256"] != t["consumed_ids_sha256"] for t in traces),
                    "duplicate consumed routes")
            evidence.update(screen(args, path, evidence["trace"]))
        traces.append(evidence)
    require(binary == sha256(args.replay), "cache_replay changed during screen")
    results = verdict(traces, args.tails)
    # One workload's prompt lengths say nothing about another's.
    missing = {source: sorted(set(PROMPTS) - {t["trace"]["prefill_records"] for t in traces if t["source"] == source})
               for source in SOURCES}
    slots = sorted(set(SLOTS) - set(args.capacities))
    return dict(schema="qwen4-prefill-hybrid-screen", version=1, simulation=True, replay_sha256=binary,
                replay_version=2, assumptions=ASSUMPTIONS, retention="lru", slot_bytes=SLOT_BYTES,
                pool=EXPERTS, pinned_routes=2, acquire_limit=WIDTH * K,
                window_tokens=WINDOW, span_limit=args.span_limit, span_caps=args.span_caps, pipeline=args.pipeline,
                capacities=args.capacities, tails=args.tails, traces=traces, candidates=results,
                missing_prompt_lengths=missing, missing_capacities=slots,
                missing_tails=sorted(set(TAILS) - set(args.tails)),
                partial_matrix=bool(slots) or any(missing[t["source"]] for t in traces),
                recommendation=None, default_qualified=False)


def uint(text):
    require(text.isascii() and text.isdecimal() and int(text) < 2**32, "expected an unsigned decimal uint32")
    return int(text)


def numbers(text):
    values = [uint(s) for s in text.split(",")]
    require(len(values) == len(set(values)), "duplicate number")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--trace", action="append", required=True, metavar="SOURCE=FILE")
    parser.add_argument("--ckpt", type=Path, help="Qwen4 checkpoint tokenizer for prose/code traces")
    parser.add_argument("--capacities", type=numbers, default=SLOTS)
    parser.add_argument("--tails", type=numbers, default=TAILS)
    parser.add_argument("--span-limit", type=uint, default=776, help="layout limit in positions before applying caps")
    parser.add_argument("--span-caps", type=numbers, default=[0], help="comma-separated position caps, 0 disables")
    parser.add_argument("--pipeline", choices=("off", "on", "both"), default="both")
    parser.add_argument("--json", type=Path, required=True, help="new output path")
    args = parser.parse_args()
    options = [s.partition("=")[0] for s in sys.argv[1:] if s.startswith("--") and s.partition("=")[0] != "--trace"]
    require(len(options) == len(set(options)), "only --trace may be repeated")
    require(set(args.capacities) <= set(SLOTS), "use capacities from 3840,4096,4608")
    require(0 not in args.tails and len(args.tails) <= 16 and len(args.trace) <= 16 and len(args.span_caps) <= 8,
            "use up to 16 positive tails, 16 traces and 8 caps")
    require(args.span_limit >= 16 and all(c == 0 or c >= 16 for c in args.span_caps),
            "a split layer span must fit at least two tiles")
    require(not args.json.exists() and args.json.parent.is_dir(), "choose a new --json path in an existing directory")
    report = run(args)
    with args.json.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    survivors = sum(c["survives"] for c in report["candidates"])
    print(f"{survivors}/{len(report['candidates'])} candidates survived the supplied simulations. "
          f"{'Partial matrix. ' if report['partial_matrix'] else ''}No recommendation.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError,
            ImportError, subprocess.SubprocessError) as error:
        sys.exit(f"hybrid_screen: {error}")
