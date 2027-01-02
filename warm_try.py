"""First message after a start: with an empty expert cache, and with one that was warmed from the keys of another conversation.

warm_try.py keys LIB CKPT IDS OUT            reads 1,024 tokens, takes 64 steps, writes the cache keys to OUT, most recent first as the engine has them
warm_try.py run LIB CKPT IDS COUNT [KEYS]    the time of the first prompt of COUNT tokens and of 32 steps, default slots, drafts on
"""
import ctypes as ct
import json
import os
import sys
import time


def bind(path):
    lib = ct.CDLL(path)
    V, I = ct.c_void_p, ct.c_int
    lib.stbl_open.argtypes, lib.stbl_open.restype = [ct.c_char_p, I, I, ct.c_char_p, I], V
    lib.stbl_prefill.argtypes, lib.stbl_step.argtypes, lib.stbl_close.argtypes, lib.stbl_close.restype = [V, V, I, V], [V, I, V], [V], None
    lib.stbl_cache_keys.argtypes, lib.stbl_cache_warm.argtypes = [V, V, I], [V, V, I]
    lib.stbl_error.argtypes, lib.stbl_error.restype = [V], ct.c_char_p
    return lib


def main(what, path, ckpt, ids, *rest):
    os.environ["STBL_DSPARK"] = "1"
    lib, why = bind(path), ct.create_string_buffer(2048)
    words = list(map(int, open(ids).read().split()))
    count = 1024 if what == "keys" else int(rest[0])
    start = time.monotonic()
    model = lib.stbl_open(os.fsencode(ckpt), 16384, 0, why, len(why))
    if not model:
        raise SystemExit(why.value.decode())
    opened, warmed, n = time.monotonic() - start, 0.0, 0
    if what == "run" and len(rest) > 1:
        keys = json.load(open(rest[1]))
        start = time.monotonic()
        for i in range(0, len(keys), 32):
            part = keys[i:i + 32]
            got = lib.stbl_cache_warm(model, (ct.c_uint64 * len(part))(*part), len(part))
            if got < 0:
                raise SystemExit(lib.stbl_error(model).decode())
            n += got
        warmed = time.monotonic() - start
    start = time.monotonic()
    token = lib.stbl_prefill(model, (ct.c_int * count)(*words[:count]), count, None)
    first = time.monotonic() - start
    tokens = [token]
    for _ in range(64 if what == "keys" else 32):
        if token < 0:
            raise SystemExit(lib.stbl_error(model).decode())
        token = lib.stbl_step(model, token, None)
        tokens.append(token)
    steps = time.monotonic() - start - first
    if what == "keys":
        size = lib.stbl_cache_keys(model, None, 0)
        keys = (ct.c_uint64 * size)()
        json.dump(list(keys[:lib.stbl_cache_keys(model, keys, size)]), open(rest[0], "w"))
    lib.stbl_close(model)
    print("WARM", what, "tokens", count, "open", round(opened, 2), "warmed", n, "in", round(warmed, 2), "first", round(first, 3),
          "steps", round(steps, 3), "ids", hash(tuple(tokens)) & 0xffffffff, flush=True)


main(*sys.argv[1:])
