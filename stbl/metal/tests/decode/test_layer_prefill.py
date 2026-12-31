"""Compare opt-in layer prefill with the same library's chunked path, including saved MTP state."""

import argparse
import ctypes as ct
import os
from pathlib import Path
from unittest.mock import patch

from check_forward import bind

WIDTH = 8  # positions of one forward


def prefill_stats(lib, model):
    """Read the last completed prefill, including which cache policy actually ran."""
    get = getattr(lib, "stbl_metal_prefill_stats", None)
    if get is None:
        return None
    get.argtypes, get.restype = [ct.c_void_p, ct.c_void_p, ct.c_int], ct.c_int
    fields = ("spans", "span_capacity", "span_bytes", "slots", "parallel_crc")
    values = (ct.c_uint64 * len(fields))()
    if get(model, values, len(fields)) != len(fields):
        raise ValueError("incomplete Metal prefill statistics")
    return dict(zip(fields, values))


def validate_prefill(stats, positions, slots, budget):
    """Do not count a chunked fallback as a successful layer-wise measurement."""
    if stats is None:
        raise ValueError("missing Metal prefill statistics")
    if (any(type(stats[k]) is not int or stats[k] < 0 for k in
            ("spans", "span_capacity", "span_bytes", "slots", "parallel_crc")) or
            stats["parallel_crc"] > 1 or stats["slots"] != slots):
        raise ValueError("invalid effective cache settings")
    n = stats["span_capacity"]
    if not budget:
        if n or stats["spans"] or stats["span_bytes"]:
            raise ValueError("unexpected layer-wise prefill")
    elif (not WIDTH < n <= positions or (n < positions and n % WIDTH) or
          stats["spans"] != (positions + n - 1) // n or not 0 < stats["span_bytes"] <= budget):
        raise ValueError("missing or inconsistent layer-wise spans")


def check(lib, model, prompt, draft, budget, guards, batch_swiglu=False, retain=False):
    lib.stbl_stats.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
    lib.stbl_stats.restype = None
    n = len(prompt)
    tokens = (ct.c_int * n)(*prompt)
    vocab = lib.stbl_vocab(model)
    logits = (ct.c_float * vocab)()

    def ok(result):
        if result < 0:
            raise ValueError(lib.stbl_error(model).decode(errors="replace"))
        return result

    def save():
        size = lib.stbl_state_size(model)
        buf = ct.create_string_buffer(size)
        if not size or ok(lib.stbl_state_save(model, buf, size)) != size:
            raise ValueError("incomplete state image")
        return buf.raw

    def lookups():
        hits, misses = ct.c_uint64(), ct.c_uint64()
        lib.stbl_stats(model, ct.byref(hits), ct.byref(misses))
        return hits.value + misses.value

    initial = save()
    opened = prefill_stats(lib, model)
    if (batch_swiglu or retain) and opened is None:
        raise ValueError("comparison requires Metal prefill statistics")
    protection = getattr(lib, "stbl_metal_decode_protection_limit", None)
    # Unset, the option follows the drafts.
    requested_slru = os.getenv("STBL_METAL_DECODE_SLRU")
    slru = requested_slru == "1" if requested_slru else draft and os.getenv("STBL_METAL_PREFETCH_FILL") != "1"
    if requested_slru == "1" and protection is None:
        raise ValueError("segmented LRU requires the Metal decode protection query")
    if protection is not None:
        protection.argtypes, protection.restype = [ct.c_void_p], ct.c_uint32
    if retain:
        get_io = lib.stbl_metal_expert_io
        get_io.argtypes, get_io.restype = [ct.c_void_p, ct.c_void_p, ct.c_int], ct.c_int
    slots = 0
    if opened is not None:
        lib.stbl_cache_free_slots.argtypes = [ct.c_void_p]
        lib.stbl_cache_keys.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
        slots = lib.stbl_cache_free_slots(model) + lib.stbl_cache_keys(model, None, 0)
        validate_prefill(opened, n, slots, 0)

    def restore():
        ok(lib.stbl_state_load(model, initial, len(initial)))
        if protection is not None and protection(model):
            raise ValueError("session load retained decode protection")
        if prefill_stats(lib, model) != opened:
            raise ValueError("state restore retained stale span statistics")

    def continuation(choice):
        result = {}
        full = slots and not lib.stbl_cache_free_slots(model)
        if draft:
            proposals = (ct.c_int * 7)()
            depth = ok(lib.stbl_draft(model, choice, proposals, (ct.c_float * 7)()))
            if not 1 <= depth <= 7:
                raise ValueError("missing fixed drafts")
            result["draft"] = proposals[:depth]
        for i in range(2):
            choice = ok(lib.stbl_step(model, choice, logits))
            result[f"continuation {i}"] = (choice, bytes(logits))
        if draft and protection is not None:
            # MTP starts protection at the first decode forward with a full cache.
            if requested_slru == "1" and lib.stbl_cache_free_slots(model):
                raise ValueError("decode protection needs a full cache, lower --capacity")
            limit = protection(model)
            if limit not in (0, slots * 3 // 4) or limit and not slru or full and slru and not limit:
                raise ValueError(f"decode protection of {limit} slots, "
                                 f"{'full' if full else 'unfilled'} cache of {slots}, option {requested_slru!r}")
        result["continued state"] = save()
        return result

    def run(enabled, limit):
        restore()
        if not retain:
            # The ordinary test enters with a partial verification block.
            # Retention requires the prompt to start at position zero.
            block = (ct.c_int * 5)(*prompt[:5])
            ok(lib.stbl_step_n(model, block, 5, None, (ct.c_int * 5)()))
            ok(lib.stbl_rollback(model, 3))
        before = lookups()
        with patch.dict(os.environ, STBL_METAL_LAYER_PREFILL=enabled, STBL_METAL_LAYER_PREFILL_BYTES=limit):
            choice = ok(lib.stbl_prefill(model, tokens, n, logits))
        total = lookups() - before
        stats = prefill_stats(lib, model)
        requested = int(limit or (64 << 20)) if enabled == "1" and limit != "1" else 0
        if stats is not None:
            validate_prefill(stats, n, slots, requested)
        if retain:
            io = (ct.c_uint64 * 6)()
            if get_io(model, io, len(io)) != len(io) or io[3] or bool(io[4]) != bool(requested):
                raise ValueError(f"unexpected retention or failed loads: {tuple(io)}")
            expected_limit = slots * 3 // 4 if requested and slru and not draft else 0
            if protection is not None and protection(model) != expected_limit:
                raise ValueError(f"unexpected decode protection limit, expected {expected_limit}")
            if requested and stats["spans"] < 2:
                raise ValueError("retention check needs multiple spans, lower --budget or raise --positions")
            if requested:
                print(f"Retention target {io[4]} slots, {io[5]} missing at handoff", flush=True)
        if lib.stbl_pos(model) != n + (0 if retain else 3) or lib.stbl_rollback(model, n - 1) >= 0:
            raise ValueError("wrong committed prompt length")
        ok(lib.stbl_rollback(model, n))
        result = {"token": choice, "logits": bytes(logits), "state": save()}
        result.update(continuation(choice))
        if prefill_stats(lib, model) != stats:
            raise ValueError("continuation changed the last prefill statistics")
        return total, result, stats

    baseline, expected, control = run("0", "")
    if batch_swiglu:
        # First hold the span fixed, then let the two layouts split at the same byte limit.
        for limit in [""] + ([budget] if budget else []):
            spans = []
            for packed in ("0", "1"):
                with patch.dict(os.environ, STBL_METAL_PREFILL_BATCH_SWIGLU=packed):
                    _, actual, observed = run("1", limit)
                if any(observed[k] != control[k] for k in ("slots", "parallel_crc")):
                    raise ValueError("batch SwiGLU changed cache settings")
                for field in expected:
                    if actual[field] != expected[field]:
                        raise ValueError(f"{field} differs for batch SwiGLU {packed}, budget {limit or 'default'}")
                image = actual["state"]
                ok(lib.stbl_state_load(model, image, len(image)))
                if save() != image or any(actual[k] != v for k, v in continuation(actual["token"]).items()):
                    raise ValueError("prefill state or continuation changed after restore")
                spans.append((observed["span_capacity"], observed["span_bytes"]))
            if not limit and (spans[0][0] != n or spans[1][0] != n or spans[1][1] >= spans[0][1]):
                raise ValueError(f"expected a smaller allocation at the same span length, got {spans}")
            if limit and spans[1][0] <= spans[0][0]:
                raise ValueError(f"choose a budget that fits a longer packed span, got {spans}")
            print(f"PASS batch SwiGLU, draft={draft}, budget={limit or 'default'}, "
                  f"(capacity, bytes) {spans}, equal token, logits, session and restored continuation", flush=True)
        if not guards:
            restore()
            return
    for flag, limit in [("1", budget)] + ([("1", "1"), ("01", "")] if guards else []):
        with patch.dict(os.environ, {"STBL_METAL_PREFILL_BATCH_SWIGLU": "1"} if batch_swiglu else {}):
            accessed, actual, observed = run(flag, limit)
        for field in expected:
            if expected[field] != actual[field]:
                raise ValueError(f"{field} differs for flag {flag}, budget {limit or 'default'}")
        # Equal outputs alone would pass if the switch were ignored.
        fallback = flag != "1" or limit == "1"
        if (accessed != baseline if fallback else accessed >= baseline):
            raise ValueError(f"unexpected expert lookups {accessed} vs {baseline} for flag {flag}, budget {limit}")
        if control and any(observed[k] != control[k] for k in ("slots", "parallel_crc")):
            raise ValueError("cache settings changed during comparison")
        if observed:
            print(f"Metal prefill: {observed}", flush=True)
        print(f"PASS {n} prompt positions, draft={draft}, flag={flag}, budget={limit or 'default'}, "
              f"{accessed}/{baseline} lookups, equal token, logits, session and continuation", flush=True)

        # Check the failure while there is still a successful layer pass to clear.
        if guards and not fallback:
            with patch.dict(os.environ, STBL_METAL_LAYER_PREFILL="1", STBL_METAL_LAYER_PREFILL_BYTES="18446744073709551616"):
                before = save()
                if lib.stbl_prefill(model, tokens, n, None) >= 0 or save() != before:
                    raise ValueError("overflowing scratch limit did not preserve the session")
                if prefill_stats(lib, model) != opened:
                    raise ValueError("failed prefill retained stale span statistics")
    restore()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--ids", required=True, type=Path)
    parser.add_argument("--positions", type=int, default=17)
    parser.add_argument("--capacity", type=int, default=0)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--guards", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--batch-swiglu", action="store_true",
                       help="compare both layer layouts in one span, then with a budget that splits them differently")
    modes.add_argument("--retain", action="store_true",
                       help="require a retained multi-span pass starting at position zero")
    parser.add_argument("--budget", default="", help="byte limit for the enabled pass, large enough for multiple tiles")
    a = parser.parse_args()
    if a.retain and a.budget and (not a.budget.isdecimal() or int(a.budget) <= 1):
        parser.error("--retain needs a budget large enough for at least two tiles")
    ids = [int(word) for word in a.ids.read_text().split()]
    if not ids or a.positions <= 8:
        parser.error("need token IDs and a prompt longer than one tile")
    prompt = [ids[i % len(ids)] for i in range(a.positions)]
    lib = bind(a.lib)
    error = ct.create_string_buffer(1024)
    settings = {"STBL_METAL_PREFILL_RETAIN": "1", "STBL_METAL_PREFETCH_FILL": "0"} if a.retain else {}
    with patch.dict(os.environ, settings, STBL_DSPARK=str(int(a.draft)), STBL_DUMP="", STBL_DUMP_ROUTES=""):
        model = lib.stbl_open(os.fsencode(a.ckpt), 2 * a.positions + 16, a.capacity, error, len(error))
        if not model:
            parser.error(error.value.decode(errors="replace"))
        try:
            check(lib, model, prompt, a.draft, a.budget, a.guards, a.batch_swiglu, a.retain)
        finally:
            lib.stbl_close(model)


if __name__ == "__main__":
    main()
