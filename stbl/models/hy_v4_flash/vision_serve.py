"""Hy4-flash's images in serve.py: the same interface as models/qwen4_exp/vision_serve.py (serve.py calls these): the image parts
of a request's messages, their pixels (vision_pre.py: the official processor's steps), the placeholder runs of the token ids, the
vision tower's features (the engine library's stbl_hv_* entries, the tower opened on the first image) and the sequence's image set
in the engine (stbl_qv_mm_*: 3-D positions, features).

An image is known by its key: sha256 of its BF16 pixel values and its grid. A span is one image in a sequence: (slot, n, key,
grid), slot its first placeholder's position, n = (h / merge)(w / merge + 1) placeholders (one more a merged row: the tower's
row-end feature), grid (t, h, w) in patches. Registered with stbl_qv_mm_add as t, h / merge rows, w / merge + 1 columns, rot =
qk_rope_head_dim, lh / lw = 3 x mrope_section[1] / [2]: the official 3-D positions (compared with the official ones at every slot).

The order of the images is the chat template's (chat.py render_content). The image parts and their sources are the common
parser's (stbl/vision_parts.py). The images' host memory is one pool with the engine's (stbl/vision_mem.py): each image's
decode and resize judged against the memory free at that moment, the caches counted in the same pool. The vision tower opens on
the first image when the memory free then holds it and its largest encode (stbl_hv_need_bytes at the processor's largest image),
else that request is a 400 saying what it needs; STBL_VISION=1 set by the user at the load keeps them out of the expert cache
there instead. load_env(ckpt): nothing (no load-time reservation unless the user asks for it: a text-only server keeps every
expert slot)."""
import ctypes
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("stbl_models_hy_v4_flash_vision_pre", os.path.join(HERE, "vision_pre.py"))
VP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(VP)
_spec = importlib.util.spec_from_file_location("stbl_vision_parts", os.path.join(HERE, "..", "..", "vision_parts.py"))
_VPARTS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_VPARTS)
is_image, source_of, sources = _VPARTS.is_image, _VPARTS.source_of, _VPARTS.sources  # the image parts (stbl/vision_parts.py)
_spec = importlib.util.spec_from_file_location("stbl_vision_mem", os.path.join(HERE, "..", "..", "vision_mem.py"))
VM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(VM)  # the images' host memory, one pool with the engine (stbl/vision_mem.py)


def load_env(ckpt):
    """the variables serve.py sets before the load when it takes images on ckpt: none (the tower opens on the first image; the
    user's STBL_VISION=1 asks for the load-time reservation)"""
    return {}


def missing(ckpt):
    """What the checkpoint lacks for images (config.json's vision_config and image_token_id, processor_config.json), or None"""
    try:
        cfg = json.load(open(os.path.join(ckpt, "config.json")))
    except (OSError, ValueError):
        return "config.json"
    need = [k for k in ("vision_config", "image_token_id") if k not in cfg]
    if not os.path.isfile(os.path.join(ckpt, "processor_config.json")):
        need.append("processor_config.json")
    return ", ".join(need) or None


def image_config(ckpt):
    """the image processor's settings (processor_config.json) and the image token id, as Images and the terminal read them"""
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    return VP.Config(json.load(open(os.path.join(ckpt, "processor_config.json"))), cfg["image_token_id"])


class Image:
    def __init__(self, key, grid, patches):
        self.key, self.grid, self.patches = key, tuple(int(v) for v in grid), patches


class Images:
    """the serve's images: preparation, the tower, the features' cache and the decoded images' (least recently used first, their
    bytes counted in one pool with the engine's free memory: vision_mem.py; each bounded by a context's worth), the engine set.
    lib, m: the engine library (CDLL) and model handle; set_ctx(ctx): the server's context (the bounds and the margin)."""

    def __init__(self, ckpt, lib, m, max_bytes=2 << 30):
        cfg = json.load(open(os.path.join(ckpt, "config.json")))
        tc, vc = cfg["text_config"], cfg["vision_config"]
        self.cfg = image_config(ckpt)
        self.dim, self.hc, self.rot = int(tc["hidden_size"]), int(tc["hc_mult"]), int(tc["qk_rope_head_dim"])
        if int(vc["out_hidden_size"]) != self.dim:
            raise RuntimeError(f"vision tower output {vc['out_hidden_size']} wide, the language model {self.dim}")
        sec = next(iter(tc["rope_parameters"].values()))["mrope_section"]
        self.lh, self.lw = 3 * int(sec[1]), 3 * int(sec[2])
        self.ckpt, self.lib, self.m = ckpt, lib, m
        self.tower = None
        self.pool = VM.Pool(pos=lambda: int(self.lib.stbl_pos(self.m)), lender=VM.Lender(lib, m))
        self.cache = self.pool.add(VM.Cache(0))  # an image's key -> its features
        self.prepared = self.pool.add(VM.Cache(0, size=lambda img: img.patches.nbytes))  # a source's sha256 -> its Image
        self.set_ctx(None)
        self.used = False  # an image set registered in the engine (text-only serving never calls stbl_qv_mm_*)
        self.sig = False   # the library's vision entries typed (on their first use)

    def set_ctx(self, ctx):
        """the server's context: the margin's positions and the caches' bounds (a context's worth of image rows: the features
        hidden size x 2 B a position, the decoded images merge^2 patches of C T P P BF16 values a position)"""
        self.pool.ctx = ctx
        self.cache.bound = VM.bound_bytes(ctx, self.dim * 2)
        self.prepared.bound = VM.bound_bytes(ctx, self.cfg.merge ** 2 * 3 * self.cfg.tpatch * self.cfg.patch ** 2 * 2)

    def typed(self):
        """the library, its vision entries typed for ctypes (on the first use: a request refused before needs none)"""
        if self.sig:
            return self.lib
        V, I, P = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p
        sig = {"stbl_hv_open": ([P, P, I], V), "stbl_hv_encode": ([V, V, V, I, V, V, P, I], I), "stbl_hv_need_bytes": ([P, ctypes.c_long, V, P, I], I),
               "stbl_hv_close": ([V], None),
               "stbl_qv_mm_add": ([V, I, I, I, I, I, I, I, I, I, V, P, I], I), "stbl_qv_mm_cut": ([V, I], None),
               "stbl_qv_mm_done": ([V, I], None), "stbl_qv_mm_drop": ([V], None), "stbl_qv_mm_count": ([V], I),
               "stbl_qv_mm_pos": ([V, I, V], I)}
        for name, (args, res) in sig.items():
            f = getattr(self.lib, name)
            f.argtypes, f.restype = args, res
        self.sig = True
        return self.lib

    def prepare(self, srcs, keep_bytes=None):
        """sources -> Images (decoded, resized and patched as the official processor does; ValueError: a 400); a source seen before
        (the same string, on the same image backend) is not decoded again. Each one's decode, resize and patches in room for its
        peak (vision_mem.Pool.room), one image at a time; kept for later turns when the pool admits it. keep_bytes: not used"""
        out, mine = [], set()
        for s in srcs:
            sk = hashlib.sha256((VP.backend() + "\n" + s).encode()).hexdigest()
            img = self.prepared.get(sk)
            if img is None:
                raw = VP.raw_of(s)
                w, h = VP.structure(raw)[:2]
                del raw
                oh, ow = VP.smart_resize(h, w, self.cfg.patch * self.cfg.merge, self.cfg.min_px, self.cfg.max_px)
                with self.pool.room(f"decoding and resizing this {w} x {h} image", VM.peak_bytes(VP.backend(), w * h, oh * ow), keep=mine):
                    p, grid = VP.patches(VP.load(s), self.cfg)
                p = np.ascontiguousarray(p)
                key = hashlib.sha256(p.tobytes() + np.asarray(grid, np.int64).tobytes()).hexdigest()
                img = Image(key, grid, p)
                if self.pool.admit(self.prepared, p.nbytes, keep=mine):
                    self.prepared.put(sk, img)
            mine.add(sk)
            out.append(img)
        return out

    def tokens(self, img):
        return VP.image_tokens(img.grid, self.cfg)

    def merged(self, grid):
        """(t, rows, columns) as stbl_qv_mm_add takes them: w / merge + 1 columns, the last the row-end feature"""
        t, h, w = grid
        return t, h // self.cfg.merge, w // self.cfg.merge + 1

    def expand(self, ids, imgs):
        """ids with one image pad per image (imgs in order) -> ids with each expanded to its placeholders"""
        return VP.expand(list(ids), [i.grid for i in imgs], self.cfg)[0]

    def runs(self, ids):
        """the placeholder runs of ids: [(start, length)]"""
        out, i, tid = [], 0, self.cfg.image_token_id
        while i < len(ids):
            if ids[i] == tid:
                j = i
                while j < len(ids) and ids[j] == tid:
                    j += 1
                out.append((i, j - i))
                i = j
            else:
                i += 1
        return out

    def spans(self, ids, imgs, base=0):
        """the spans of the placeholder runs of ids (one run an image, imgs in order), slots from base"""
        r = self.runs(ids)
        if len(r) != len(imgs):
            raise ValueError(f"image: {len(r)} placeholder runs for {len(imgs)} images")
        out = []
        for (s, n), img in zip(r, imgs):
            if n != self.tokens(img):
                raise ValueError(f"image: a run of {n} placeholders for an image of {self.tokens(img)}")
            out.append((base + s, n, img.key, img.grid))
        return out

    # ---- the tower
    def open_tower(self):
        """the vision tower, opened on the first image: with the user's STBL_VISION=1 its memory was kept out of the expert cache
        at the load; else the memory free now must hold the tower and the largest encode (stbl_hv_need_bytes at the processor's
        largest image; the caches' oldest entries given up first), or the request is a 400 saying so"""
        err = ctypes.create_string_buffer(512)
        reserved = os.environ.get("STBL_HY_IMAGES", "") not in ("", "0")
        if not reserved:
            need = (ctypes.c_longlong * 2)()
            patches = self.cfg.max_px // (self.cfg.patch * self.cfg.patch)
            if self.typed().stbl_hv_need_bytes(self.ckpt.encode(), patches, need, err, 512):
                raise RuntimeError(f"vision tower: {err.value.decode()}")
            n = int(need[0]) + int(need[1])
            f = self.pool.free()
            if f is not None and n > f:
                f += self.pool.evict(n - f)
            if f is not None and n > f:
                raise ValueError(f"image: opening the vision tower takes about {n / VM.GIB:.2f} GiB (its weights and the largest encode); "
                                 f"{max(f, 0) / VM.GIB:.2f} GiB is free now (after {VM.margin_text()} kept for the engine): start the "
                                 "server with a larger --reserve, or with STBL_VISION=1 to keep it out of the expert cache at the load")
        t0 = time.time()
        self.tower = self.typed().stbl_hv_open(self.ckpt.encode(), err, 512)
        if not self.tower:
            raise RuntimeError(f"vision tower: {err.value.decode()}")
        print(f"stbl: hy_v4_flash: the vision tower opened on the first image in {time.time() - t0:.2f} s", file=sys.stderr, flush=True)

    def features(self, imgs):
        """BF16 features [n][dim] (numpy uint16) per image, from the cache or an encode of each one not in it (one image an encode:
        the load's reservation, when the user asks for it, is the largest single image's workspace); kept for later turns when the
        pool admits them (the request's own images are not given up for that)"""
        keep = {i.key for i in imgs}
        todo = list(OrderedDict((i.key, i) for i in imgs if i.key not in self.cache).values())
        if todo and self.tower is None:
            self.open_tower()
        got = {}
        for i in todo:
            out = np.empty((self.tokens(i), self.dim), np.uint16)
            grid = np.asarray([i.grid], np.int32)
            err = ctypes.create_string_buffer(512)
            if self.lib.stbl_hv_encode(self.tower, i.patches.ctypes.data, grid.ctypes.data, 1, out.ctypes.data, None, err, 512) != 0:
                raise RuntimeError(f"vision tower: {err.value.decode()}")
            got[i.key] = out
            if self.pool.admit(self.cache, out.nbytes, keep=keep):
                self.cache.put(i.key, out)
        return [got[i.key] if i.key in got else self.cache.get(i.key) for i in imgs]

    # ---- the engine's set
    def add(self, span, feats=None):
        slot, n, key, grid = span
        t, h, w = self.merged(grid)
        err = ctypes.create_string_buffer(512)
        f = None if feats is None else np.ascontiguousarray(feats, np.uint16)
        if f is not None and f.shape != (n, self.dim):
            raise RuntimeError(f"image features {f.shape}, expected {(n, self.dim)}")
        r = self.typed().stbl_qv_mm_add(self.m, self.dim, self.hc, self.rot, self.lh, self.lw, slot, t, h, w,
                                        None if f is None else f.ctypes.data, err, 512)
        if r < 0:
            raise RuntimeError(err.value.decode())
        self.used = True

    def sync(self, spans):
        """the engine's set = spans (positions only: their slots are in the engine's state already); nothing when no image was ever
        registered and there is none"""
        if not self.used and not spans:
            return
        self.typed().stbl_qv_mm_cut(self.m, 0)
        for s in spans:
            self.add(s)

    def feed(self, spans, imgs):
        """the spans about to be fed, in slot order: their features into the engine's set, after the spans before them (in place
        of those it holds by position only: a stopped prefill's, not wholly fed); ValueError for a span whose image is not in imgs"""
        by = {i.key: i for i in imgs}
        miss = [s for s in spans if s[2] not in by]
        if miss:
            raise ValueError(f"the conversation's prefill stopped inside its image at position {miss[0][0]}: send the conversation "
                             "again with its images")
        if self.used:
            self.typed().stbl_qv_mm_cut(self.m, spans[0][0])
        for s, f in zip(spans, self.features([by[s[2]] for s in spans])):
            self.add(s, f)

    def done(self, pos):
        if self.used:
            self.typed().stbl_qv_mm_done(self.m, pos)

    def drop(self):
        if self.used:
            self.typed().stbl_qv_mm_drop(self.m)

    def close(self):
        """before the model's stbl_close (serve.py's exit, the terminal's end): the image set dropped and the vision tower closed (its
        device and host memory back, its ledger to zero); a later image opens the tower again"""
        self.drop()
        if self.tower is not None:
            self.typed().stbl_hv_close(self.tower)
            self.tower = None
