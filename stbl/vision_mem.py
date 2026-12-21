"""Images' host memory, one pool with the engine (serve.py and the terminal run the preprocessing in the engine's process, in the same
unified memory): nothing of it is kept out of the expert cache at the load (but the tower with STBL_VISION=1); each use is judged against the memory free at that
moment. The models' vision_serve.py Images call it:
  room(need)      a with-block for one image's decode, resize and patches (peak_bytes) or the vision tower's opening: free memory
                  = MemAvailable - margin(); short of need, the pool's caches give back their least recently used entries first,
                  then the expert cache is asked to lend the rest (borrow; its lease given back when the block ends, whatever
                  happens in it); none to lend: NoRoom (a ValueError: a 400 saying what the image needs, what is free, and that a
                  larger --reserve makes room)
  admit(cache, n) before a cache keeps an entry of n bytes: room for it from free memory and the other entries only (a cache
                  never borrows: an entry given up costs a re-encode, an expert given up costs reads on every later forward);
                  False: the entry is not kept
  the caches      register with add(); their bytes counted as they are kept; bounded by a context's worth (bound_bytes)
  margin()        kept free whatever an image needs: memguard's "about to run out" line (core/memguard.h, 1.5 GiB: an image never
                  pushes the machine into it) and the host memory the engine itself takes as its sequence grows (core/engine_types.h
                  kHostPerPos, 4 KiB a position, for the positions of the context still unused)
  borrow(n)       the expert cache's lending (设计-KV按需增长-2026-12-12.md §3e): stbl_mem_lendable(m) the bytes it can lend now,
                  stbl_mem_borrow(m, n) a lease (>= 1) or -1 (stbl_error: "can lend X of N bytes: <why>"), stbl_mem_return(m,
                  lease) 0 / 1 (part of it taken back later by the engine) / -1; called on the thread that runs the engine (serve
                  holds the engine's lock while it prepares a request's images). A library without these entries lends nothing:
                  a request short of free memory is refused
MemAvailable is read from /proc/meminfo; where there is none (the Mac's tests), free memory is unlimited unless a test sets
AVAILABLE."""
import contextlib
import json
import os

GIB = 1 << 30
GUARD = int(1.5 * GIB)  # core/memguard.h MgCfg::oom: MemAvailable + SwapFree below this is "about to run out"
HOST_PER_POS = 4096  # core/engine_types.h kHostPerPos
# One image's decode, resize and patches, peak host bytes per image backend: the largest of its stages, each a x input pixels + c x
# output pixels (the resized image) + d, times 1.15 (the margin).
#   torchvision  (Pillow, NumPy and img_resize.cpp; 2026-12-14 on a Mac, Pillow 13.0, 15 runs: inputs 2048 x 2048 to 8192 x 8192,
#                output bounds 1,048,576 to 16,777,216, PNG and JPEG; scripts/vision/np-1213/mem_default.py, one process a run):
#                4.7 x in + 21 x out + 10 MB, at or above every run (4.6 to 5.1 B an input pixel when the output is small: the
#                RGBX pixels Pillow decodes into, 4 B; up to 20 B an output pixel: the width pass's image, the resized one, the
#                BF16 patches 12 B)
#   pil          (measured on a DGX Spark, 2026-12-13: torch 2.14.0+cu130, the vision site's Pillow; 4 inputs from 4,194,304 to
#                178,944,129 pixels x output bounds 4,194,304 and 16,777,216; mac/pre_mem.py, one process a run)
#                the decode: 11.04 x in (PIL's RGB image 4 B a pixel, convert("RGB")'s copy, numpy's 3 B, measured 11.03-11.04 at
#                89 and 179 megapixels); the output side: 3.02 x in + 48.0 x out + 2.5 MB (the float64 rescale); the larger one
#                is the peak (residuals within 13.1 MB, the smallest input's)
PEAK = {"torchvision": ((4.7 * 1.15, 21.0 * 1.15, 10e6 * 1.15),),
        "pil": ((11.04 * 1.15, 0.0, 0.0), (3.02 * 1.15, 48.0 * 1.15, 2.5e6 * 1.15))}


def peak_bytes(backend, in_px, out_px):
    return int(max(a * in_px + c * out_px + d for a, c, d in PEAK[backend]))


def _meminfo():
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) * 1024
    except OSError:
        pass
    return None


AVAILABLE = _meminfo  # the bytes free now; None: unknown (no /proc), taken as unlimited


def tower_bytes(ckpt):
    """The bytes of the checkpoint's vision tensors, from its .safetensors headers (each starts with its length in 8 bytes)."""
    n = 0
    for f in sorted(os.listdir(ckpt)):
        if f.endswith(".safetensors"):
            with open(os.path.join(ckpt, f), "rb") as h:
                head = json.loads(h.read(int.from_bytes(h.read(8), "little")))
            n += sum(t["data_offsets"][1] - t["data_offsets"][0] for k, t in head.items() if "visual" in k or "vision" in k)
    return n


def load_env(ckpt):
    """A vision_serve.py's load_env on a model whose engine keeps no room for the tower itself: with STBL_VISION=1 the tower's
    weights more in the memory the load leaves for later (STBL_CACHE_RESERVE_GIB); else nothing."""
    if os.environ.get("STBL_VISION") != "1":
        return {}
    return {"STBL_CACHE_RESERVE_GIB": repr(float(os.environ.get("STBL_CACHE_RESERVE_GIB") or 0) + tower_bytes(ckpt) / GIB)}


class Lender:
    """the expert cache's lending through the engine library's entries (none in the library: lends nothing)"""

    def __init__(self, lib=None, m=None):
        self.lib, self.m, self.why = lib, m, None
        self.ok = lib is not None and all(hasattr(lib, f) for f in ("stbl_mem_lendable", "stbl_mem_borrow", "stbl_mem_return"))
        if self.ok:
            import ctypes
            V, L = ctypes.c_void_p, ctypes.c_int64
            for f, args, res in (("stbl_mem_lendable", [V], L), ("stbl_mem_borrow", [V, L], L), ("stbl_mem_return", [V, L], ctypes.c_int)):
                fn = getattr(lib, f)
                fn.argtypes, fn.restype = args, res

    def lendable(self):
        return int(self.lib.stbl_mem_lendable(self.m)) if self.ok else 0

    def borrow(self, nbytes):
        """a lease, or None (self.why: the library's words)"""
        if not self.ok:
            self.why = "this engine lends no memory from its expert cache"
            return None
        r = int(self.lib.stbl_mem_borrow(self.m, int(nbytes)))
        if r >= 1:
            return r
        err = getattr(self.lib, "stbl_error", None)
        self.why = err(self.m).decode(errors="replace") if err else f"can lend {self.lendable()} of {nbytes} bytes"
        return None

    def give_back(self, lease):
        if self.ok:
            self.lib.stbl_mem_return(self.m, int(lease))


class NoRoom(ValueError):
    def __init__(self, what, need, free, lent=0, why=None):
        self.need, self.free = need, free
        super().__init__(f"image: {what} takes about {need / GIB:.2f} GiB of host memory; {max(free, 0) / GIB:.2f} GiB is free now "
                         f"(after {margin_text()} kept for the engine) and the expert cache can lend {lent / GIB:.2f} GiB"
                         + (f" ({why})" if why else "") + ": start the server with a larger --reserve to take it")


def margin_text():
    return f"{GUARD / GIB:.1f} GiB and 4 KiB a position of the context still unused"


class Pool:
    """the image caches of one model handle and the room for one image at a time (--parallel 1: one request's images one by one)"""

    def __init__(self, ctx=None, pos=lambda: 0, lender=None):
        self.ctx, self.pos, self.caches, self.lender = ctx, pos, [], lender or Lender()

    def add(self, cache):
        """cache: an OrderedDict-like store with nbytes(entry) and its oldest entry first (Cache below)"""
        self.caches.append(cache)
        return cache

    def margin(self):
        left = max(0, (self.ctx or 0) - self.pos())
        return GUARD + left * HOST_PER_POS

    def free(self):
        a = AVAILABLE()
        return None if a is None else a - self.margin()

    def kept(self):
        return sum(c.bytes for c in self.caches)

    def evict(self, nbytes, keep=()):
        """the caches' least recently used entries given up (not those in keep) until nbytes are freed or none is left: the bytes
        freed (counted by the entries' sizes, MemAvailable reads them back only later)"""
        freed = 0
        while freed < nbytes:
            c = min((c for c in self.caches if c.oldest(keep) is not None), key=lambda c: c.age(c.oldest(keep)), default=None)
            if c is None:
                break
            freed += c.drop(c.oldest(keep))
        return freed

    def admit(self, cache, nbytes, keep=()):
        f = self.free()
        if f is None:
            return cache.bytes + nbytes <= cache.bound
        if cache.bytes + nbytes > cache.bound:
            cache_freed = cache.drop_to(cache.bound - nbytes, keep)
            f += cache_freed
        if f >= nbytes:
            return True
        return f + self.evict(nbytes - f, keep) >= nbytes

    @contextlib.contextmanager
    def room(self, what, need, keep=()):
        f = self.free()
        lease = None
        if f is not None and need > f:
            f += self.evict(need - f, keep)
            if need > f:
                lease = self.lender.borrow(need - f)
                if lease is None:
                    raise NoRoom(what, need, f, self.lender.lendable(), self.lender.why)
        try:
            yield
        finally:
            if lease is not None:
                self.lender.give_back(lease)


class Cache:
    """an LRU store of entries (key -> value with .nbytes or an object whose nbytes() is given), its bytes counted, its bound a
    context's worth (bound_bytes)"""

    def __init__(self, bound, size=lambda v: v.nbytes):
        from collections import OrderedDict
        self.d, self.bound, self.size, self.bytes, self.clock, self.t = OrderedDict(), bound, size, 0, 0, {}

    def __contains__(self, k):
        return k in self.d

    def __len__(self):
        return len(self.d)

    def get(self, k):
        if k not in self.d:
            return None
        self.d.move_to_end(k)
        self.clock += 1
        self.t[k] = self.clock
        return self.d[k]

    def put(self, k, v):
        if k in self.d:
            self.bytes -= self.size(self.d[k])
        self.d[k] = v
        self.d.move_to_end(k)
        self.bytes += self.size(v)
        self.clock += 1
        self.t[k] = self.clock

    def oldest(self, keep=()):
        return next((k for k in self.d if k not in keep), None)

    def age(self, k):
        return self.t.get(k, 0)

    def drop(self, k):
        v = self.d.pop(k)
        self.t.pop(k, None)
        n = self.size(v)
        self.bytes -= n
        return n

    def drop_to(self, nbytes, keep=()):
        freed = 0
        while self.bytes > max(nbytes, 0):
            k = self.oldest(keep)
            if k is None:
                break
            freed += self.drop(k)
        return freed


def bound_bytes(ctx, per_token):
    """a context's worth: a conversation's images cannot hold more than ctx positions of image rows (features: hidden size x 2 B a
    position; patches: merge^2 patches of patch_dim x 2 B a position)"""
    return int((ctx or 65536) * per_token)
