"""Capture paired greedy Qwen4 runs through the Metal ABI or its CPU test adapter."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from capacity_probe import backend
from check_forward import bind
from draft_experiment_analysis import MODES, TIMINGS, check_state, report, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stbl"))
from run import VerifyCost, prior_given  # noqa: E402


def library(path):
    lib = bind(path)
    p, i, d = ct.c_void_p, ct.c_int, ct.c_double
    for name, ret, args in [
        ("draft_lazy", i, [p]), ("draft_auto", i, [p, i, p, p, d, d, d]),
        ("stats", None, [p, p, p]), ("draft_stats", None, [p, p, p]),
        ("timing", i, [p, p, i]),
    ]:
        fn = getattr(lib, "stbl_" + name)
        fn.argtypes, fn.restype = args, ret
    return lib


def counters(lib, model):
    result = {}
    for group, read in (("main", lib.stbl_stats), ("draft", lib.stbl_draft_stats)):
        hits, misses = ct.c_uint64(), ct.c_uint64()
        read(model, ct.byref(hits), ct.byref(misses))
        result[group + "_hits"] = hits.value
        result[group + "_misses"] = misses.value
    timings = (ct.c_double * 9)()
    count = lib.stbl_timing(model, timings, len(timings))
    if count not in (0, len(timings)):
        raise ValueError("unexpected stbl_timing layout")
    for key, index in TIMINGS.items():
        result[key] = 1000 * timings[index] if count else None
    return result


def snapshot(lib, model, checked, position, layout, main_size, adaptive):
    """Compare STBLMTL1 live blocks despite different layout headers and online prices."""
    size = lib.stbl_state_size(model)
    data = ct.create_string_buffer(size)

    def save():
        if not size or checked(lib.stbl_state_save(model, data, size)) != size:
            raise ValueError("invalid saved state size")
        return sha256(data).hexdigest()

    digest = save()
    checked(lib.stbl_state_load(model, data, size))
    if lib.stbl_pos(model) != position or save() != digest:
        raise ValueError("state changed on reload")
    magic, actual, _, identity, rows = struct.unpack_from("<8sIIQQ", data)
    if (magic, actual, rows) != (b"STBLMTL1", layout, position):
        raise ValueError("unexpected session layout or position")

    # SessionState writes the same history and main blocks before any MTP data.
    # DraftRule::Saved ends the MTP payload with five price words and DraftCal.
    view = memoryview(data).cast("B")
    end = size - 4  # CRC32C was checked by load.
    start = 32
    main_end = end if main_size is None else start + main_size
    mtp, flush, labels = None, None, None
    if main_size is not None:
        rule = end - (5 + 3 * 32 + 3) * 8
        if rule <= main_end:
            raise ValueError("missing MTP state")
        mtp = sha256(view[main_end:rule]).hexdigest()
        labels = struct.unpack_from("<d", view, end - 8)[0]
        if adaptive:
            # The rule updates fixed_ with the last flush at each auto call.
            flush = 1000 * struct.unpack_from("<d", view, rule)[0]
    main = sha256(struct.pack("<Q", identity))
    main.update(view[start:main_end])
    state = dict(layout=layout, main_bytes=main_end - start, main=main.hexdigest(),
                 mtp=mtp, roundtrip=digest)
    return state, flush, labels


def decode(lib, model, ids, steps, mode, layout, main_size):
    def checked(value):
        if value < 0:
            raise ValueError(lib.stbl_error(model).decode(errors="replace"))
        return value

    def timed(fn, *args):
        start = perf_counter_ns()
        result = fn(model, *args)
        elapsed = perf_counter_ns() - start
        return checked(result), elapsed / 1e6

    vocab = lib.stbl_vocab(model)
    if not 0 <= min(ids) <= max(ids) < vocab:
        raise ValueError("prompt ID outside the vocabulary")
    logits = np.empty((8, vocab), np.float32)
    choices, drafts, conf = (ct.c_int * 8)(), (ct.c_int * 7)(), (ct.c_float * 7)()
    auto = mode in ("auto", "zero")
    if auto and lib.stbl_draft_lazy(model) != 1:
        raise ValueError("automatic drafts require the lazy ABI")
    if mode == "auto" and prior_given() is None:
        raise ValueError("missing or invalid STBL_VPRIOR_AS after open")
    cost = VerifyCost(carry=False) if mode == "auto" else None
    pos = len(ids)
    anchor, prefill = timed(lib.stbl_prefill, (ct.c_int * pos)(*ids), pos, logits.ctypes.data)
    before = counters(lib, model)
    tokens, bits = sha256(), sha256()

    def record(token, row, position):
        if not 0 <= token < vocab or not np.isfinite(logits[row]).all():
            raise ValueError(f"invalid token or logits at position {position}")
        tokens.update(struct.pack("<i", token))
        bits.update(logits[row])

    record(anchor, 0, pos - 1)
    if lib.stbl_pos(model) != pos:
        raise ValueError("wrong position after prefill")
    rounds = []
    while pos < len(ids) + steps:
        remaining = len(ids) + steps - pos
        count, keep, draft_ms, rollback_ms = 0, 1, None, None
        if mode == "serial":
            anchor, verify_ms = timed(lib.stbl_step, anchor, logits.ctypes.data)
            record(anchor, 0, pos)
        else:
            if auto:
                # Dynamic mode 1 uses its internal draft cost. The zero control
                # uses mode 0 with only a marginal verification price.
                a, slope = cost.fit() if cost else (0.0, 1.0)
                count, draft_ms = timed(lib.stbl_draft_auto, anchor, drafts, conf, a, slope, 0.0)
            else:
                count, draft_ms = timed(lib.stbl_draft, anchor, drafts, conf)
            if count > 7 or (mode == "fixed" and count != 7) or (mode == "zero" and count):
                raise ValueError(f"unexpected {mode} draft count {count}")
            if any(not 0 <= t < vocab for t in drafts[:count]):
                raise ValueError("draft outside the vocabulary")
            # Clip before verification. A shorter block cannot teach the rule a
            # false rejection for a proposal that exceeded the output budget.
            width = min(1 + count, remaining)
            block = (ct.c_int * width)(anchor, *drafts[:width - 1])
            _, verify_ms = timed(lib.stbl_step_n, block, width, logits.ctypes.data, choices)
            while keep < width and choices[keep - 1] == block[keep]:
                keep += 1
            _, rollback_ms = timed(lib.stbl_rollback, keep)
            if cost:
                cost.add(width, verify_ms / 1000)
            for row in range(keep):
                record(choices[row], row, pos + row)
            anchor = choices[keep - 1]
        rounds.append(dict(position=pos, proposed=count, kept=keep, draft_ms=draft_ms,
                           verify_ms=verify_ms, rollback_ms=rollback_ms))
        pos += keep
        if lib.stbl_pos(model) != pos:
            raise ValueError(f"wrong committed position, expected {pos}")
    after = counters(lib, model)
    delta = {k: None if v is None else v - before[k] for k, v in after.items()}
    state, flush, labels = snapshot(lib, model, checked, pos, layout, main_size, auto)
    return dict(mode=mode, prefill_ms=prefill, rounds=rounds, counters=delta,
                verify_prior_s=[cost.a0, cost.s0] if cost else None,
                flush_ema_ms=flush, flush_ms=None, calibration_labels=labels, state=state,
                token_sha256=tokens.hexdigest(), logit_sha256=bits.hexdigest())


def capture(lib, args, ids):
    runs = []
    error = ct.create_string_buffer(1024)
    base_layout = 2 if args.backend == "host" else 1
    for norm, mode in MODES:
        settings = dict(STBL_DSPARK=str(int(norm is not None)), STBL_MTP_DRAFTS="7",
                        STBL_QW_MTP_HNORM=str(norm or 0), STBL_CONF_DYN_VER="0" if mode == "zero" else "1",
                        STBL_CONF_MARGIN="1", STBL_DRAFT_CAL="1", STBL_DRAFT_LAZY="1", STBL_DRAFT_ALT="0")
        with patch.dict(os.environ, settings):
            model = lib.stbl_open(os.fsencode(args.ckpt), len(ids) + args.steps + 8,
                                  args.capacity, error, len(error))
            if not model:
                raise ValueError(error.value.decode(errors="replace"))
            try:
                layout = base_layout if norm is None else base_layout + 1 + norm
                main_size = runs[0]["state"]["main_bytes"] if runs else None
                row = dict(norm=norm, **decode(lib, model, ids, args.steps, mode, layout, main_size))
                if mode == "serial":
                    same_norm = row
                runs.append(row)
                check_state(row, runs[0], same_norm, layout)
            except ValueError as exc:
                raise ValueError(f"{len(ids)} prompt tokens, norm {norm}, {mode}: {exc}") from exc
            finally:
                lib.stbl_close(model)
    return dict(prompt_tokens=len(ids), prompt_sha256=sha256(np.asarray(ids, "<i4")).hexdigest(), runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("host", "mock", "metal"))
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--ids", required=True, type=Path, action="append", help="one file per prompt, repeatable")
    parser.add_argument("--steps", type=int, default=32, help="positions consumed after prefill")
    parser.add_argument("--capacity", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.capacity < 2**31 or args.steps < 1:
        parser.error("need a nonnegative int32 capacity and positive steps")
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("use a fresh output path in an existing directory")
    for key in ("STBL_DUMP", "STBL_DUMP_ROUTES", "STBL_DRAFT_TOPK"):
        if os.environ.get(key):
            parser.error(f"unset {key} before collecting drafts")
    try:
        prompts = [[int(s) for s in p.read_text().split()] for p in args.ids]
        if any(not ids or len(ids) + args.steps > 2**31 - 9 for ids in prompts):
            raise ValueError("need nonempty prompts and room for eight positions beyond the requested steps")
        config = (args.ckpt / "config.json").read_bytes()
        shape = json.loads(config)
        shape = shape.get("text_config", shape)
        ratio, budget = shape["indexer_compress_ratio"], shape["indexer_budget"]
        if type(ratio) is not int or type(budget) is not int or min(ratio, budget) < 1:
            raise ValueError("invalid indexer budget or compression ratio")
        boundary = (budget // ratio + 1) * ratio
        # Reject a bad later prompt before spending nine opens on each earlier one.
        if any(min(ids) < 0 or max(ids) >= shape["vocab_size"] for ids in prompts):
            raise ValueError("prompt ID outside the vocabulary")
        lib = library(args.lib)
        if (args.backend == "metal") != (backend(lib) == "metal"):
            raise ValueError("--backend metal requires a Metal-linked library on macOS and vice versa")
        options = {k: os.environ.get(k) for k in ("STBL_DRAFT_RETRY", "STBL_QW_DRAFT_ROWS", "STBL_QW_CAL_PRIOR", "STBL_VPRIOR_AS",
                                                    "STBL_VPRIOR_SCALE", "STBL_VPRIOR_HOLD", "STBL_METAL_PREFETCH_FILL")}
        result = dict(format="draft-experiment-v1", backend=args.backend, steps=args.steps, options=options,
                      capacity=args.capacity, first_selection_rows=boundary,
                      config_sha256=sha256(config).hexdigest(), library_sha256=sha256(args.lib.read_bytes()).hexdigest(),
                      cases=[capture(lib, args, prompt) for prompt in prompts])
        report(result)
        write_json(args.out, result)
    except (AttributeError, KeyError, OSError, TypeError, ValueError, struct.error) as exc:
        sys.exit(f"draft_experiment: {exc}")
    print(f"PASS {len(prompts)} prompts, both norms, equal tokens, logit bits and live state")


if __name__ == "__main__":
    main()
