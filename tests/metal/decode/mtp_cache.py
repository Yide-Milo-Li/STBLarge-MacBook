"""Capture one cold Qwen4 CPU fixture run with the link-time MTP cache observer."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import sys

from capacity_probe import backend, prefill_stats
from check_mtp_cache import (HISTORY, MODEL, SCHEMA, SETTINGS, WINDOWS, calls, replay,
                             require, settings, validate_plan)
from prefill_cases import ROOT
from prefill_worker import Probe, bind, sha
from run_suite_session import digest, sha256_file


def plan_for(args):
    ckpt = args.ckpt
    config = json.loads((ckpt / "config.json").read_bytes())
    require(config["model_type"] == "qwen4_moe", "expected Qwen4 MoE")
    shape = {key: config["text_config"][key] for key in MODEL}
    build = dict(library=sha256_file(args.lib), config=sha256_file(ckpt / "config.json"),
                 f11=sha256_file(Path(str(ckpt) + ".f11") / "f11.manifest"),
                 f11res=sha256_file(Path(str(ckpt) + ".f11res") / "res.manifest"))
    raw = (ckpt / "ids.txt").read_bytes()
    plan = dict(schema=SCHEMA, history=HISTORY, model=shape, build=build, settings=SETTINGS,
                fixture=raw.decode("ascii"), ids_sha256=sha(raw), schedule=args.schedule,
                capacity=args.capacity, first=args.first, steady=args.steady)
    plan["context"] = sum(n for _, n in calls(plan)) + args.first + args.steady
    validate_plan(plan)
    return plan


def drain(lib):
    data = lib.mtp_cache_events()
    require(data is not None, "failed to drain native MTP cache events")
    return [json.loads(line) for line in data.splitlines()]


def observe(lib, model, plan):
    ids = [int(x) for x in plan["fixture"].split()]
    probe = Probe(lib, model, ids, dict(mtp=True), MODEL["vocab_size"])
    keys = (ct.c_uint64 * plan["capacity"])()
    records = []

    def record(op, phase, index, **fields):
        size = lib.stbl_cache_keys(model, keys, len(keys))
        free = lib.stbl_cache_free_slots(model)
        require(0 <= size <= len(keys) and size + free == len(keys), "incomplete ABI READY manifest")
        prefetch = (ct.c_uint64 * 4)()
        lib.stbl_prefetch(model, prefetch)
        counts = probe.snapshot()
        after = dict(pos=lib.stbl_pos(model), main=counts["main"], draft=counts["draft"],
                     prefetch=list(prefetch), ready_mru=keys[:size], free=free)
        records.append(dict(op=op, phase=phase, index=index, after=after, events=drain(lib), **fields))

    record("open", "open", 0, stats=probe.opened)
    offset = 0
    for index, (mode, n) in enumerate(calls(plan)):
        env = settings(mode)
        os.environ.update(env)
        block = ids[offset:offset + n]
        token = probe.ok(lib.stbl_prefill(model, (ct.c_int * n)(*block), n, probe.logits))
        logits = struct.pack(f"<{probe.vocab}f", *probe.logits).hex()
        record("prefill", "prefill", index, inputs=block, token=token, logits=logits, settings=env,
               stats=prefill_stats(lib, model))
        offset += n

    # Match the measured worker's fixed-depth loop, including seven scores
    # even when only the anchor fits at the end of a retained-token window.
    for phase in WINDOWS:
        left = plan[phase]
        index = 0
        while left:
            proposals = probe.drafts(token)
            record("draft", phase, index, anchor=token, proposals=proposals)
            width = min(8, left)
            block = [token, *proposals[:width - 1]]
            choices = (ct.c_int * width)()
            rc = probe.ok(lib.stbl_step_n(model, (ct.c_int * width)(*block), width, None, choices))
            require(rc == 0, "unexpected verification status")
            record("verify", phase, index, inputs=block, choices=list(choices))
            keep = 1
            while keep < width and choices[keep - 1] == block[keep]:
                keep += 1
            require(probe.ok(lib.stbl_rollback(model, keep)) == 0, "unexpected rollback status")
            record("rollback", phase, index, keep=keep)
            token = choices[keep - 1]
            left -= keep
            index += 1

    # Commit the last retained prefix outside both windows. No restore or
    # extra draft can obscure the cache state at the steady boundary.
    probe.save()
    record("save", "save", 0)
    return dict(plan=plan, records=records)


def capture(args):
    require(sys.platform == "linux", "capture requires the Linux CPU fixture")
    require(not os.path.lexists(args.out), "output already exists")
    require(not any(k.startswith(("STBL_", "P5_", "MOCK_")) for k in os.environ),
            "unexpected inherited engine settings")
    plan = plan_for(args)
    os.environ.update(SETTINGS, **settings("chunked"), STBL_METAL_ROOT=str(ROOT / "stbl"))
    lib = bind(args.lib)
    require(backend(lib) == "simulated" and hasattr(lib, "mtp_cache_events"), "need the CPU MTP cache probe")
    lib.mtp_cache_events.argtypes, lib.mtp_cache_events.restype = [], ct.c_char_p
    error = ct.create_string_buffer(4096)
    model = lib.stbl_open(os.fsencode(args.ckpt), plan["context"], plan["capacity"], error, len(error))
    require(model, error.value.decode(errors="replace"))
    try:
        trace = observe(lib, model, plan)
    finally:
        lib.stbl_close(model)
    require(not drain(lib), "unexpected events at close")
    require(plan_for(args) == plan, "fixture or probe changed during capture")
    replay(trace)
    checksum = digest(trace)
    with args.out.open("x", encoding="ascii") as out:
        json.dump(dict(sha256=checksum, trace=trace), out, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    print(json.dumps(dict(status="captured", sha256=checksum)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("ckpt", "lib", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--schedule", default="chunked:6")
    parser.add_argument("--capacity", type=int, default=80)
    parser.add_argument("--first", type=int, default=8)
    parser.add_argument("--steady", type=int, default=2)
    args = parser.parse_args()
    try:
        capture(args)
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        sys.exit(f"MTP cache capture refused: {exc}")


if __name__ == "__main__":
    main()
