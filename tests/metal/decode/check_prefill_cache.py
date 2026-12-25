"""Compare a cold ABI capture with a fresh offline replay of its ordered routes."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import capacity_model
from capacity_probe import WIDTH, validate_prefill
from check_prefill_profile import WINDOWS, require, validate_build
from draft_experiment_analysis import count, digest
from prefill_arms import OPTIONS, SWITCHES, arm_settings
import prefill_bf16 as bf16
from prefill_cache_replay import Cache, aggregate, ordered_trace, replay, same, verify_trace
import prefill_cases as cases
from prefill_evidence import read
import run_suite_session as suite


SCHEMA = "stbl-prefill-cache-1"
ROLES = ("control", "observed")
HISTORY = dict(start="cold", mtp=False, prefetch=False, preload=False, prefix=0, resets=0, decode="single_step")


def fields(stage, row, expected, extra=()):
    require(isinstance(row, dict) and set(row) == set(expected.split()).union(extra),
            f"{stage}: missing or unexpected fields")


def settings(plan, mode):
    env = arm_settings(plan["arm"], plan["budget"])
    env.update(bf16.settings(plan))
    for key in OPTIONS.values():
        env.setdefault(key, "0")
    return dict(env, STBL_DSPARK="0", STBL_METAL_PREFETCH_FILL="0",
                STBL_METAL_LAYER_PREFILL=str(int(mode == "layer")))


def calls(plan, control=False):
    for piece in plan["schedule"].split(","):
        require(re.fullmatch(r"(layer|chunked):[1-9][0-9]*", piece), f"invalid schedule piece {piece!r}")
        mode, n = piece.split(":")
        require(mode == "chunked" or int(n) > WIDTH, "layer calls need more than eight positions")
        yield "chunked" if control else mode, int(n)


def validate_plan(plan, raw_ids):
    fields("plan", plan, "schema model build input ids schedule arm budget span_limit first steady context capacity",
           bf16.fields(plan))
    same("schema", plan["schema"], SCHEMA)
    m, ids, source = plan["model"], plan["ids"], plan["input"]
    fields("model", m, "layers experts top_k vocab qsa_layers slot_bytes main_weights mtp_weights exception_bytes")
    require(plan["arm"] != "chunked", "use --schedule for chunked calls and --arm for layer settings")
    validate_build(plan["build"], plan["arm"])
    digest(plan["build"]["tokenizer"])
    count(m["layers"], 1, 1024)
    count(m["experts"], 2, 1024)
    count(m["top_k"], 1, min(8, m["experts"]))
    count(m["vocab"], 1)
    count(m["qsa_layers"], 0, m["layers"])
    for name in ("main_weights", "mtp_weights", "exception_bytes"):
        count(m[name], int(name != "exception_bytes"), 2**63 - 1)
    require(count(m["slot_bytes"], 1, 2**32 - 1) % 4096 == 0, "invalid F11 slot size")
    bounds = capacity_model.budget(m, False, False)
    require(bounds["minimum_slots"] <= count(plan["capacity"]) < bounds["main_slots"],
            "capacity must cover both leases and avoid automatic preload")
    count(plan["span_limit"], 1, 2**32 - 1)
    settings(plan, "layer")
    words = raw_ids.split()
    require(words and all(w.isdigit() for w in words), "need decimal input IDs")
    same("input IDs", ids, list(map(int, words)))
    n = len(ids)
    require(n <= 1 << 30 and max(ids) < m["vocab"] and sum(t for _, t in calls(plan)) == n,
            "schedule must cover exactly the in-vocabulary prompt IDs")
    require(n + sum(count(plan[key], 1) for key in WINDOWS) <= count(plan["context"], 1),
            "context must cover the prompt and both decode windows")
    cycle = count(source["cycle"], 1)
    require(ids[cycle:] == ids[:max(0, n - cycle)], "inconsistent source cycle")
    info = dict(source=source["source"], count=n, cycle=cycle, sha256=suite.digest(ids),
                file_sha256=hashlib.sha256(raw_ids).hexdigest())
    if source["source"] != "fixture":
        require(source["source"] in cases.MIXES and source["tokenizer_version"].strip(), "invalid training source")
        info.update(keys=cases.MIXES[source["source"]], training_sha256=suite.sha256_lf(cases.TRAIN),
                    revision=suite.load(cases.MODEL / "model.json")["revision"], tokenizer_version=source["tokenizer_version"])
        same("production shape", [m[k] for k in ("layers", "experts", "top_k", "vocab")], [40, 256, 8, 248320])
    same("input", source, info)


def snapshot(stage, snap, pos, main, cache):
    # Name unsupported activity before the cache changes that it causes.
    idle = dict(pos=pos, draft=[0, 0], prefetch=[0] * 4)
    same(stage, {key: snap[key] for key in idle}, idle)
    keys = snap["ready_mru"]
    experts = cache.model["experts"]
    require(type(keys) is list and len(keys) <= cache.capacity, f"{stage}: invalid READY count")
    # The ABI packs (layer, expert) as two uint32s, newest first. Check
    # each half before flattening so an out-of-range ID cannot alias a layer.
    lru = []
    for packed in reversed(keys):
        layer, expert = divmod(count(packed, 0, 2**64 - 1), 1 << 32)
        require(layer < cache.model["layers"] and expert < experts, f"{stage}: invalid READY key {layer}/{expert}")
        lru.append(layer * experts + expert)
    same(stage + ".resident_lru", lru, list(cache.keys))
    same(stage, snap, dict(idle, main=main, ready_mru=keys, free=cache.capacity - len(lru)))


def crosscheck(plan, role, run, reference, routes, replay_run):
    """Compare both independent opens against the same ranked stream from position zero."""
    control = role == "control"
    spec = list(calls(plan, control))
    cache = Cache(plan, routes)
    fields(role, run, "plan history backend dump_routes opened calls first steady continued_state", bf16.fields(plan))
    bf16.match(plan, run)
    same(role + ".plan", run["plan"], suite.digest(plan))
    same(role + ".history", run["history"], HISTORY)
    same(role + ".backend", run["backend"], "simulated" if plan["input"]["source"] == "fixture" else "metal")
    same(role + ".dump_routes", run["dump_routes"], control)
    same(role + ".opened", run["opened"], reference["opened"])
    fields(role + ".opened", run["opened"], "spans span_capacity span_bytes slots parallel_crc")
    validate_prefill(run["opened"], 0, plan["capacity"], 0)
    require(len(run["calls"]) == len(spec) == len(replay_run["pieces"]), f"{role}: incomplete call schedule")
    windows, pos, main = [], 0, [0, 0]
    allocations = {}

    def compare(row, expected, actual):
        nonlocal pos, main
        delta = [expected["hits"], expected["misses"]]
        main = [a + b for a, b in zip(main, delta)]
        pos += expected["tokens"]
        # Counters cannot identify a key, so compare the resident order first.
        snapshot(stage + ".after", row["after"], pos, main, cache)
        same(stage + ".hits_misses", row["delta"], delta)
        same(stage + ".replay", actual, expected)

    for i, (mode, n) in enumerate(spec):
        stage = f"{role}.prefill[{i}]@{pos}"
        row, ref, piece = run["calls"][i], reference["calls"][i], replay_run["pieces"][i]
        fields(stage, row, "mode offset positions settings stats spans token logits before after delta")
        snapshot(stage + ".before", row["before"], pos, main, cache)
        env = settings(plan, mode)
        layer = mode == "layer"
        same(stage + ".settings", row["settings"], env)
        same(stage + ".call", [row["mode"], row["offset"], row["positions"]], [mode, pos, n])
        stats = row["stats"]
        fields(stage + ".stats", stats, "spans span_capacity span_bytes slots parallel_crc")
        try:
            validate_prefill(stats, n, cache.capacity, plan["budget"] if layer else 0, env)
        except ValueError as exc:
            raise ValueError(f"{stage}: {exc}") from exc
        same(stage + ".parallel_crc", stats["parallel_crc"], run["opened"]["parallel_crc"])
        # The arm fixes the layout across calls. The span buffer consists
        # of 16-byte aligned slices and depends only on the capacity.
        size = stats["span_bytes"]
        require(size % 16 == 0 and allocations.setdefault(stats["span_capacity"], size) == size,
                f"{stage}: inconsistent span bytes")
        width = stats["span_capacity"] or WIDTH
        lengths = [min(width, n - j) for j in range(0, n, width)]
        same(stage + ".spans", row["spans"], lengths)
        require(piece["span_capacity"] == stats["span_capacity"],
                f"{stage}: --span-limit {plan['span_limit']} gives a span capacity of {piece['span_capacity']}, "
                f"but the engine used {stats['span_capacity']}")
        pipeline = layer and env[SWITCHES["pipeline"]] == "1"
        m = cache.model
        lease = min(WIDTH * m["top_k"], m["experts"] // 2 if pipeline else m["experts"])
        schedule = dict(mode=mode, requested_mode=mode, span_capacity=stats["span_capacity"],
                        span_lengths=lengths, pipeline=pipeline, lease_width=lease)
        same(stage + ".replay", {key: piece[key] for key in schedule}, schedule)
        count(row["token"], 0, m["vocab"] - 1)
        digest(row["logits"])
        same(stage + ".prediction", [row["token"], row["logits"]], [ref["token"], ref["logits"]])
        windows.append(cache.window(pos, lengths, layer, pipeline))
        compare(row, windows[-1], piece["prefill"])
        cache.residents(stage + ".replay", piece)
    same(role + ".prefill_total", replay_run["prefill"], aggregate(windows))
    policy = replay_run["policies"][0]
    cache.residents(role + ".decode_entry", policy)
    token = run["calls"][-1]["token"]
    for name in WINDOWS:
        stage = f"{role}.{name}@{pos}"
        row, ref = run[name], reference[name]
        fields(stage, row, "before after delta tokens next logits")
        snapshot(stage + ".before", row["before"], pos, main, cache)
        require(len(row["tokens"]) == len(row["logits"]) == plan[name], f"{stage}: incomplete continuation")
        same(stage + ".input", row["tokens"][0], token)
        for t in row["tokens"] + [row["next"]]:
            count(t, 0, cache.model["vocab"] - 1)
        for value in row["logits"]:
            digest(value)
        for field in ("tokens", "next", "logits"):
            same(stage + "." + field, row[field], ref[field])
        token = row["next"]
        compare(row, cache.window(pos, [1] * plan[name]), policy[name + "_decode"])
    same(role + ".continued_state", digest(run["continued_state"]), reference["continued_state"])


def check(directory, binary):
    complete = read(directory / "complete.json")
    plan = read(directory / "plan.json")
    validate_plan(plan, (directory / "input.ids").read_bytes())
    control, observed = (read(directory / f"{name}.json") for name in ROLES)
    raw = (directory / "routes.bin").read_bytes()
    data, routes, crc = ordered_trace(plan, control, raw)
    path = directory / "ordered.trace"
    verify_trace(path.read_bytes(), data, plan["model"], len(routes))
    runs = replay(binary, path, plan, settings(plan, "layer"), crc)
    for role, record, result in zip(ROLES, (control, observed), runs):
        crosscheck(plan, role, record, control, routes, result)
    same("capture digests", complete,
         dict(control=suite.digest(control), observed=suite.digest(observed), trace=hashlib.sha256(data).hexdigest()))
    return dict(result="cache_agreement", backend=observed["backend"], capacity=plan["capacity"],
                parallel_crc=observed["opened"]["parallel_crc"], schedule=plan["schedule"], arm=plan["arm"],
                fields=["hits", "misses"], prefill=[r["delta"] for r in observed["calls"]],
                first=observed["first"]["delta"], steady=observed["steady"]["delta"],
                library_sha256=plan["build"]["library"], trace_sha256=complete["trace"],
                replay_sha256=suite.sha256_file(binary), **bf16.fields(plan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.directory, args.replay), indent=2))
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        sys.exit(f"Cache cross-check refused: {exc}")
