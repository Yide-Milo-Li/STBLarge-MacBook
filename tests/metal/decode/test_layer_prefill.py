"""Compare opt-in layer prefill with the same library's chunked path, including saved MTP state."""

import argparse
import ctypes as ct
import os
from pathlib import Path
from unittest.mock import patch

from check_forward import bind


def check(lib, model, prompt, draft, budget, guards):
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

    def run(enabled, limit):
        ok(lib.stbl_state_load(model, initial, len(initial)))
        # Enter with a partial verification block. Its kept suffix has not
        # reached the GDN matrices, rings or MTP successor cache yet.
        block = (ct.c_int * 5)(*prompt[:5])
        ok(lib.stbl_step_n(model, block, 5, None, (ct.c_int * 5)()))
        ok(lib.stbl_rollback(model, 3))
        before = lookups()
        with patch.dict(os.environ, STBL_METAL_LAYER_PREFILL=enabled, STBL_METAL_LAYER_PREFILL_BYTES=limit):
            choice = ok(lib.stbl_prefill(model, tokens, n, logits))
        total = lookups() - before
        if lib.stbl_pos(model) != n + 3 or lib.stbl_rollback(model, n - 1) >= 0:
            raise ValueError("wrong committed prompt length")
        ok(lib.stbl_rollback(model, n))
        result = {"token": choice, "logits": bytes(logits), "state": save()}
        if draft:
            proposals = (ct.c_int * 7)()
            depth = ok(lib.stbl_draft(model, choice, proposals, (ct.c_float * 7)()))
            if not 1 <= depth <= 7:
                raise ValueError("missing fixed drafts")
            result["draft"] = proposals[:depth]
        for i in range(2):
            choice = ok(lib.stbl_step(model, choice, logits))
            result[f"continuation {i}"] = (choice, bytes(logits))
        result["continued state"] = save()
        return total, result

    baseline, expected = run("0", "")
    for flag, limit in [("1", budget)] + ([("1", "1"), ("01", "")] if guards else []):
        accessed, actual = run(flag, limit)
        for field in expected:
            if expected[field] != actual[field]:
                raise ValueError(f"{field} differs for flag {flag}, budget {limit or 'default'}")
        # Equal outputs alone would pass if the switch were ignored.
        fallback = flag != "1" or limit == "1"
        if (accessed != baseline if fallback else accessed >= baseline):
            raise ValueError(f"unexpected expert lookups {accessed} vs {baseline} for flag {flag}, budget {limit}")
        print(f"PASS {n} prompt positions, draft={draft}, flag={flag}, budget={limit or 'default'}, "
              f"{accessed}/{baseline} lookups, equal token, logits, session and continuation", flush=True)

    if guards:
        with patch.dict(os.environ, STBL_METAL_LAYER_PREFILL="1", STBL_METAL_LAYER_PREFILL_BYTES="18446744073709551616"):
            before = save()
            if lib.stbl_prefill(model, tokens, n, None) >= 0 or save() != before:
                raise ValueError("overflowing scratch limit did not preserve the session")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--ids", required=True, type=Path)
    parser.add_argument("--positions", type=int, default=17)
    parser.add_argument("--capacity", type=int, default=0)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--guards", action="store_true")
    parser.add_argument("--budget", default="", help="byte limit for the enabled pass, large enough for multiple tiles")
    a = parser.parse_args()
    ids = [int(word) for word in a.ids.read_text().split()]
    if not ids or a.positions <= 8:
        parser.error("need token IDs and a prompt longer than one tile")
    prompt = [ids[i % len(ids)] for i in range(a.positions)]
    lib = bind(a.lib)
    error = ct.create_string_buffer(1024)
    with patch.dict(os.environ, STBL_DSPARK=str(int(a.draft)), STBL_DUMP="", STBL_DUMP_ROUTES=""):
        model = lib.stbl_open(os.fsencode(a.ckpt), 2 * a.positions + 16, a.capacity, error, len(error))
        if not model:
            parser.error(error.value.decode(errors="replace"))
        try:
            check(lib, model, prompt, a.draft, a.budget, a.guards)
        finally:
            lib.stbl_close(model)


if __name__ == "__main__":
    main()
