"""Check a library's forwards, suffix rollback and fixed drafts against its single steps.

This checks the C API's outputs and serialized state. It cannot establish how many
GPU submissions the library used or time the forward in isolation.
"""
import argparse
import ctypes as ct
import hashlib
import os
from pathlib import Path
import random
import sys

import numpy as np


def bind(path):
    lib = ct.CDLL(str(path.resolve()))
    ptr, num, size = ct.c_void_p, ct.c_int, ct.c_size_t
    for name, result, args in [
        ("open", ptr, [ct.c_char_p, num, num, ptr, num]),
        ("close", None, [ptr]), ("reset", None, [ptr]), ("error", ct.c_char_p, [ptr]),
        ("pos", num, [ptr]), ("vocab", num, [ptr]), ("step", num, [ptr, num, ptr]),
        ("step_n", num, [ptr, ptr, num, ptr, ptr]), ("prefill", num, [ptr, ptr, num, ptr]),
        ("rollback", num, [ptr, num]), ("draft", num, [ptr, num, ptr, ptr]),
        ("state_size", size, [ptr]), ("state_save", ct.c_int64, [ptr, ptr, size]),
        ("state_load", num, [ptr, ptr, size]),
    ]:
        fn = getattr(lib, "stbl_" + name)
        fn.argtypes, fn.restype = args, result
    return lib


def verify(lib, reopen, ids, total, width, rollback, draft):
    model = reopen()
    def checked(result):
        if result < 0:
            raise ValueError(lib.stbl_error(model).decode(errors="replace"))
        return result

    def state():
        size = lib.stbl_state_size(model)
        data = ct.create_string_buffer(size)
        if not size or checked(lib.stbl_state_save(model, data, size)) != size:
            raise ValueError("invalid saved state size")
        return data

    vocab = lib.stbl_vocab(model)
    logits = np.empty((8, vocab), np.float32)
    choices = np.empty(8, np.int32)
    reference = []
    prompt = len(ids)
    initial = state()
    for pos in range(total):
        if pos == len(ids):
            ids.append(reference[-1][0])
        token = checked(lib.stbl_step(model, ids[pos], logits.ctypes.data))
        reference.append((token, hashlib.sha256(logits[0]).digest()))
    expected = hashlib.sha256(state()).digest()

    def compare(pos, row, token):
        if (token, hashlib.sha256(logits[row]).digest()) != reference[pos]:
            raise ValueError(f"prediction or logit bits differ at position {pos}")

    def forward(block):
        n = len(block)
        checked(lib.stbl_step_n(model, (ct.c_int * n)(*block), n, logits.ctypes.data, choices.ctypes.data))

    # Reset deliberately keeps old K/V storage. A fresh allocation exposes
    # missing writes. Restore the empty session to reuse the same timing prior.
    model = reopen()
    checked(lib.stbl_state_load(model, initial, len(initial)))
    pos, dropped, rounds = 0, 0, 0
    successes, attempts = [0] * 7, [0] * 7
    rng = random.Random(1234)
    if draft:
        token = checked(lib.stbl_prefill(model, (ct.c_int * prompt)(*ids[:prompt]), prompt, logits.ctypes.data))
        compare(prompt - 1, 0, token)
        pos = prompt
    while pos < total:
        if draft:
            proposal, confidence = (ct.c_int * 8)(), (ct.c_float * 8)()
            count = checked(lib.stbl_draft(model, ids[pos], proposal, confidence))
            if not 1 <= count <= 7:
                raise ValueError("expected a nonempty fixed draft of at most seven positions")
            block = [ids[pos], *proposal[:count]]
            forward(block)
            keep = 1
            while keep < len(block) and pos + keep < total:
                attempts[keep - 1] += 1
                if choices[keep - 1] != block[keep]:
                    break
                successes[keep - 1] += 1
                keep += 1
            rounds += 1
        else:
            block = ids[pos:pos + width]
            keep = len(block)
            if rollback == "random":
                # Include a full rejection, then guarantee progress. Make every
                # rejected token different from the continuation it would poison.
                # A block of one runs as a single step, which cannot be dropped.
                keep = 0 if pos == 0 and len(block) > 1 else rng.randint(1, len(block))
                for i in range(keep, len(block)):
                    block[i] = (block[i] + 1) % vocab
            forward(block)
        for i in range(keep):
            compare(pos + i, i, choices[i])
        checked(lib.stbl_rollback(model, keep))
        dropped += len(block) - keep
        pos += keep
        if lib.stbl_pos(model) != pos:
            raise ValueError(f"wrong position after keeping {keep} rows")
        if not keep:
            compare(pos, 0, checked(lib.stbl_step(model, ids[pos], logits.ctypes.data)))
            pos += 1
    if lib.stbl_pos(model) != total or hashlib.sha256(state()).digest() != expected:
        raise ValueError("final state differs from serial decoding")
    if draft:
        print(f"fixed draft rounds {rounds}, accepted/attempted by depth {list(zip(successes, attempts))}")
    print(f"PASS C API {total} positions, {dropped} dropped, equal predictions, logits and state")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", required=True, type=Path)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ids", required=True, type=Path)
    p.add_argument("--forward", type=int, choices=range(1, 9), default=8)
    p.add_argument("--rollback", choices=("none", "random"), default="none")
    p.add_argument("--draft", type=int, choices=(0, 1), default=0)
    p.add_argument("--tokens", type=int, help="total positions including the supplied prompt")
    p.add_argument("--capacity", type=int, default=0)
    a = p.parse_args()
    ids = [int(s) for s in a.ids.read_text().split()]
    total = a.tokens if a.tokens is not None else len(ids) + (32 if a.draft else 0)
    if not ids or not len(ids) + 2 * a.draft <= total <= 2**31 - 9 or not all(0 <= i < 2**31 for i in ids):
        p.error("need valid prompt IDs and enough positions for the prompt and any draft verdict")
    if a.draft and (a.forward != 8 or a.rollback != "none"):
        p.error("draft rounds choose their own rollback depth and need width 8")
    if not a.draft and total < a.forward:
        p.error("supply at least one full forward")
    os.environ["STBL_DSPARK"] = str(a.draft)
    lib = bind(a.lib)
    error = ct.create_string_buffer(1024)
    model = None

    def reopen():
        nonlocal model
        if model:
            lib.stbl_close(model)
            model = None
        model = lib.stbl_open(os.fsencode(a.ckpt), total + 8, a.capacity, error, len(error))
        if not model:
            p.error(error.value.decode(errors="replace"))
        return model

    try:
        verify(lib, reopen, ids, total, a.forward, a.rollback, a.draft)
    except ValueError as exc:
        # Status 2 stays reserved for arguments the check cannot run with.
        sys.exit(f"check_forward: {exc}")
    finally:
        if model:
            lib.stbl_close(model)


if __name__ == "__main__":
    main()
