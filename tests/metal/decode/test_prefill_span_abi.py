"""Compare span schedules at one open, including a partially kept verification block."""

import argparse
import ctypes as ct
import os
from pathlib import Path
from unittest.mock import patch

from capacity_probe import prefill_stats, validate_prefill
from check_forward import bind


CAP = "STBL_METAL_PREFILL_SPAN_CAP"
TAIL = "STBL_METAL_PREFILL_SHORT_TAIL"
BUDGET = "STBL_METAL_LAYER_PREFILL_BYTES"


def check(lib, model, ids, draft):
    def ok(result):
        if result < 0:
            raise ValueError(lib.stbl_error(model).decode(errors="replace"))
        return result

    def save():
        size = lib.stbl_state_size(model)
        image = ct.create_string_buffer(size)
        if not size or ok(lib.stbl_state_save(model, image, size)) != size:
            raise ValueError("incomplete state image")
        return image.raw

    def restore(image):
        ok(lib.stbl_state_load(model, image, len(image)))
        if prefill_stats(lib, model) != opened:
            raise ValueError("stale span counters after restore")

    def advance(token):
        proposals = ()
        if draft:
            choices, confidence = (ct.c_int * 7)(), (ct.c_float * 7)()
            depth = ok(lib.stbl_draft(model, token, choices, confidence))
            if not 1 <= depth <= 7:
                raise ValueError("missing fixed drafts")
            proposals = (choices[:depth], bytes(confidence))
        choice = ok(lib.stbl_step(model, token, logits))
        return proposals, choice, bytes(logits), save()

    opened = prefill_stats(lib, model)
    initial = save()
    tokens = (ct.c_int * 33)(*(ids[i % len(ids)] for i in range(33)))
    logits = (ct.c_float * lib.stbl_vocab(model))()

    def pending():
        ok(lib.stbl_step_n(model, tokens, 5, None, (ct.c_int * 5)()))

    # A save commits pending work. Check rollback before comparing any images.
    pending()
    for key in (CAP, TAIL, BUDGET):
        overflow = "18446744073709551616" if key == BUDGET else "4294967296"
        for value in ["-1", "+1", " 16", "1 ", "0x10", "17x", overflow] + ([] if key == BUDGET else [""]):
            with patch.dict(os.environ, {key: value}):
                if lib.stbl_prefill(model, tokens, 33, None) >= 0 or key.encode() not in lib.stbl_error(model):
                    raise ValueError(f"missing refusal for {key}={value!r}")
                if lib.stbl_pos(model) != 5 or prefill_stats(lib, model) != opened:
                    raise ValueError("refusal changed position or span counters")
    ok(lib.stbl_rollback(model, 3))
    kept = save()
    restore(initial)
    pending()
    ok(lib.stbl_rollback(model, 3))
    if save() != kept:
        raise ValueError("refusal changed the kept prefix")
    print("PASS malformed settings preserved rollback and session", flush=True)

    def run(enabled, cap, tail, packed, expected):
        restore(initial)
        pending()
        ok(lib.stbl_rollback(model, 3))
        with patch.dict(os.environ, {CAP: cap, TAIL: tail, "STBL_METAL_LAYER_PREFILL": enabled,
                                     "STBL_METAL_PREFILL_BATCH_SWIGLU": packed}):
            next_id = ok(lib.stbl_prefill(model, tokens, 33, logits))
        last = bytes(logits)
        stats = prefill_stats(lib, model)
        validate_prefill(stats, 33, opened["slots"], (64 << 20) if expected else 0)
        if stats["span_capacity"] != expected or stats["parallel_crc"] != opened["parallel_crc"]:
            raise ValueError(f"unexpected schedule or cache settings {stats}")
        if lib.stbl_pos(model) != 36 or lib.stbl_rollback(model, 32) >= 0:
            raise ValueError("wrong committed prefix")
        image = save()
        live = advance(next_id)
        restore(image)
        if save() != image or live != advance(next_id):
            raise ValueError("restore changed the continuation")
        print(f"PASS draft={draft} packed={packed} cap={cap} tail={tail} {stats}", flush=True)
        return (next_id, last, image, live), stats["span_bytes"]

    control, _ = run("0", "bad", "bad", "0", 0)
    split, split_bytes = run("1", "024", "0", "0", 24)
    packed, packed_bytes = run("1", "24", "0", "1", 24)
    shorter, short_bytes = run("1", "24", "1", "1", 16)
    if not control == split == packed == shorter or not 0 < short_bytes < packed_bytes < split_bytes:
        raise ValueError("span schedule changed token, logits, session, drafts, continuation or allocation order")

    # The final nine positions exactly fill the context. Rejection of the
    # tenth must also clear the previous successful pass's counters.
    restore(control[2])
    with patch.dict(os.environ, {CAP: "4294967295", TAIL: "0"}):
        choice = ok(lib.stbl_prefill(model, tokens, 9, logits))
        if prefill_stats(lib, model)["span_capacity"] != 9 or lib.stbl_pos(model) != 45:
            raise ValueError("failed to use an odd final span at the context limit")
        full = choice, bytes(logits), save()
        if lib.stbl_prefill(model, tokens, 1, None) >= 0 or save() != full[2] or prefill_stats(lib, model) != opened:
            raise ValueError("context refusal changed the session or retained stale counters")
    for limits in ({CAP: "8"}, {CAP: "16", BUDGET: "1"}, {CAP: "bad", BUDGET: "0"}):
        restore(control[2])
        with patch.dict(os.environ, limits):
            choice = ok(lib.stbl_prefill(model, tokens, 9, logits))
        if prefill_stats(lib, model) != opened or (choice, bytes(logits), save()) != full:
            raise ValueError(f"wrong fallback for {limits}")
    print("PASS matched caps, one-position tail, continuation, context and fallback", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=80)
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    ids = [int(i) for i in (args.ckpt / "ids.txt").read_text().split()]
    lib = bind(args.lib)
    error = ct.create_string_buffer(2048)
    with patch.dict(os.environ, {CAP: "0", TAIL: "0", BUDGET: "", "STBL_METAL_LAYER_PREFILL": "1",
                                 "STBL_DSPARK": str(int(args.draft)), "STBL_DUMP": "", "STBL_DUMP_ROUTES": ""}):
        model = lib.stbl_open(os.fsencode(args.ckpt), 45, args.capacity, error, len(error))
        if not model:
            parser.error(error.value.decode(errors="replace"))
        try:
            check(lib, model, ids, args.draft)
        finally:
            lib.stbl_close(model)


if __name__ == "__main__":
    main()
