"""kv_probe.py with a saved session in place of the prefill: long_probe.py SEED PROBE_DIR [kv_probe options, --layer-prefill 0]

SEED holds `state` (a saved session), `keys` (the cache's manifest at that point, uint64) and `greedy` (int32: the
prediction after the prompt, then the expected tokens). Everything after the prefill is kv_probe's own code.
"""
import ctypes as ct
import os
import sys
from pathlib import Path

seed = Path(sys.argv[1])
sys.path[:0] = [sys.argv[2], str(Path(sys.argv[2]).resolve().parents[2])]
sys.argv = ["kv_probe.py", *sys.argv[3:]]
import kv_probe

greedy = [int.from_bytes(b, "little", signed=True) for b in zip(*[iter((seed / "greedy").read_bytes())] * 4)]
keys = (seed / "keys").read_bytes()
original = kv_probe.bind


def mapped(path):
    """A read-only mapping that a run on macOS can drop from the file cache again."""
    libc = ct.CDLL(None, use_errno=True)
    libc.mmap.restype = ct.c_void_p
    libc.mmap.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int, ct.c_longlong]
    libc.msync.argtypes, libc.munmap.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int], [ct.c_void_p, ct.c_size_t]
    fd, size = os.open(path, os.O_RDONLY), path.stat().st_size
    address = libc.mmap(None, size, 1, 1 if sys.platform == "darwin" else 2, fd, 0)
    os.close(fd)
    if address in (None, ct.c_void_p(-1).value):
        raise SystemExit("cannot map the saved session")

    def close():
        if sys.platform == "darwin" and libc.msync(address, size, 0x12):
            raise SystemExit("cannot drop the saved session from the cache")
        libc.munmap(address, size)
    return address, size, close


def bind(path):
    lib = original(path)
    lib.stbl_cache_warm.argtypes, lib.stbl_cache_warm.restype = [ct.c_void_p, ct.c_void_p, ct.c_int], ct.c_int
    lib.stbl_cache_free_slots.argtypes, lib.stbl_cache_free_slots.restype = [ct.c_void_p], ct.c_int

    def restore(model, tokens, n, logits):
        address, size, close = mapped(seed / "state")
        loaded = lib.stbl_state_load(model, address, size)
        close()
        if loaded < 0:
            return loaded
        free = lib.stbl_cache_free_slots(model)
        warmed = lib.stbl_cache_warm(model, keys, min(free, len(keys) // 8))
        print("RESTORED position", lib.stbl_pos(model), "warmed", warmed, "free", lib.stbl_cache_free_slots(model), flush=True)
        return greedy[0] if warmed >= 0 else warmed

    lib.stbl_prefill = restore
    return lib


kv_probe.bind = bind
decode = kv_probe.decode


def checked(*args):
    out, report = decode(*args)
    if out != greedy[:len(out)]:
        raise SystemExit("LONG the output differs from the saved one")
    return out, report


kv_probe.decode = checked
kv_probe.main()
