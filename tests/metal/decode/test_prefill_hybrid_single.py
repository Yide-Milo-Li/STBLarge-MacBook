"""Same-open CPU fixture checks for the single-call hybrid diagnostic library."""
import argparse
import ctypes as ct
from itertools import cycle, islice
import os
from pathlib import Path
import struct

from capacity_probe import backend, prefill_stats, validate_prefill
from check_prefill_profile import require
from prefill_hybrid import settings
from prefill_hybrid_worker import Hybrid, selected
from prefill_worker import bind


TAIL = "STBL_METAL_PREFILL_HYBRID_TAIL"
ROOT = Path(__file__).resolve().parents[3]
# Prefix length, span cap, short-tail target, expected prefix capacity.
CASES = {1: (9, 0, 0, 9), 8: (16, 16, 0, 16), 9: (33, 24, 1, 16), 128: (17, 16, 0, 16)}


def counts(probe):
    snap = probe.snapshot()
    return tuple(sum(snap[k]) for k in ("main", "draft"))


def check(probe, tail):
    prefix, _, target, capacity = CASES[tail]
    history = probe.case["prefix"]
    lib, model, ids = probe.lib, probe.model, probe.ids
    initial = probe.save()

    def call(start, n, layer=False, suffix=0):
        probe.position(start)
        env = settings(probe.case, probe.case["mtp"], "layer" if layer else "chunked", target)
        env[TAIL] = str(suffix)
        with selected(env):
            token = probe.ok(lib.stbl_prefill(model, ct.byref(ids, start * ct.sizeof(ct.c_int)), n, probe.logits))
        probe.position(start + n)
        require(token == max(range(probe.vocab), key=probe.logits.__getitem__), "wrong first maximum")
        require(lib.stbl_rollback(model, n - 1) < 0 and lib.stbl_rollback(model, n) == 0,
                "wrong committed block length")
        stats = prefill_stats(lib, model)
        validate_prefill(stats, n - suffix, probe.free, probe.case["budget"] if layer else 0, env)
        require(stats["span_capacity"] == (capacity if layer else 0), f"unexpected spans {stats}")
        return token, stats

    expected = prompt = split_stats = lookups = None
    for arm in ("chunked", "split", "single"):
        for reload in (False, True):
            probe.restore(initial)
            probe.setup(False)
            before = counts(probe)
            if arm == "split":
                _, split_stats = call(history, prefix, True)
                token, _ = call(history + prefix, tail)
            else:
                single = arm == "single"
                token, stats = call(history, prefix + tail, single, tail if single else 0)
                if single:
                    require(stats == split_stats, "single call did not expose the split prefix's exact spans")
            # Cache warmth changes the hit/miss split. Matching total requests
            # catches a missing prefix, a replay or an extra suffix tile.
            delta = tuple(b - a for a, b in zip(before, counts(probe), strict=True))
            require(delta[0] > 0, "missing main lookup accounting")
            if arm == "split":
                lookups = delta
            if arm == "single":
                require(delta == lookups, f"single vs split lookup count {delta} != {lookups}")
            logits = bytes(probe.logits)
            if reload:
                image = probe.save()
                require(struct.unpack_from(f"<{len(ids)}q", image.raw, 32) == tuple(ids), "wrong token history")
                if prompt is None:
                    prompt = image.raw
                require(image.raw == prompt, f"{arm} prompt image differs")
                probe.restore(image)
                require(probe.save().raw == prompt, "restore changed the prompt")
            # The live pass drafts and continues before any save can flush MTP.
            result = token, logits, probe.advance(token)
            if expected is None:
                expected = result
            require(result == expected, f"{arm} token, logit bits, drafts, confidence or continuation differ")
            probe.refuse((ct.c_int * 1)(token), b"context full", len(ids) + 2)
        print(f"PASS mtp={probe.case['mtp']} tail={tail} {arm}", flush=True)


def run(lib, ckpt, tail, mtp):
    prefix, cap, _, _ = CASES[tail]
    history = 0 if tail == 1 else 4
    ids = list(islice(cycle(map(int, (ckpt / "ids.txt").read_text().split())), history + prefix + tail))
    case = dict(prefix=history, pending=bool(history), arm="layer", budget=64 << 20, span_cap=cap, mtp=mtp)
    env = settings(case, mtp)
    env.update(STBL_METAL_ROOT=str(ROOT / "stbl"), STBL_METAL_ANY_SHAPE="1", MOCK_KERNEL_SHA="1")
    env[TAIL] = "0"
    with selected(env):
        err = ct.create_string_buffer(2048)
        model = lib.stbl_open(os.fsencode(ckpt), len(ids) + 2, 80, err, len(err))
        require(model, err.value.decode())
        try:
            check(Hybrid(lib, model, ids, case, 128), tail)
        finally:
            lib.stbl_close(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tail", type=int, choices=CASES)
    parser.add_argument("--mtp", choices=("off", "on"))
    args = parser.parse_args()
    binary = args.lib.read_bytes()
    require(TAIL.encode() in binary and b"STBL_METAL_ANY_SHAPE" in binary, "expected hybrid fixture build")
    lib = bind(args.lib)
    require(backend(lib) == "simulated", "CPU fixture only")
    for key in list(os.environ):
        if key.startswith(("STBL_", "MOCK_")):
            del os.environ[key]
    for tail in ([args.tail] if args.tail else CASES):
        for mode in ([args.mtp] if args.mtp else ("off", "on")):
            run(lib, args.ckpt, tail, mode == "on")
