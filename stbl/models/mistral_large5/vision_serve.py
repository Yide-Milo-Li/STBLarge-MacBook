# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""NemoChonk-Nano-95B-A7B-Preview's images in serve.py: models/qwen4_exp/vision_serve.py's Images (the engine set, the caches) on
this model's parts and token layout, with this model's vision tower in the engine library (stbl_mv_*: no PyTorch), as
models/inkling2/vision_serve.py does for Inkling 2.
  parts      chat.py image_parts: a part of type image_url or image in a user's or a tool's message, in the order of its [IMG]
             (the normalizer's: tool results in the order of their calls); one in a system or an assistant message is a 400, as
             mistral_common refuses it; sources: data:image/... URLs or base64 (stbl/vision_parts.py source_of: no network)
  pixels     vision_pre.py: vLLM's Pillow loader, mistral_common's ImageEncoder (OpenCV INTER_AREA resize to whole 28-pixel
             cells, at most 1540 a side), BF16 bits [3][H][W]
  limits     before decoding: each image vision_pre.check's (a PNG, JPEG, GIF or WebP, one frame, base64 within MAX_B64, at most
             PIL_MAX_PX pixels); a request's images at most PIL_MAX_PX pixels together (vLLM's per-request decode budget,
             VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES = 4 bytes a pixel x the same count)
  tokens     chat.py writes one [IMG] an image; expand makes it ([IMG] x w_tok + [IMG_BREAK]) x h_tok, the last [IMG_END]. A span
             is one image: (slot of its first [IMG], its ids h_tok (w_tok + 1), key, (h_tok, w_tok))
  tower      stbl_mv_open on the first image to encode (the checkpoint's vision_encoder.*, pre_mm_projector_norm, patch_merger,
             vision_language_adapter: about 3.3 GB), one image an encode (stbl_mv_encode); features [h_tok w_tok][3072]
  set        stbl_qv_mm_* one entry an image row (its w_tok [IMG] slots and their features: the [IMG_BREAK] and [IMG_END] between
             keep their token embeddings, as vLLM's select_token_id gives the features to the [IMG] positions only); rot 2,
             lh = lw = 0 (the set adds no position: the language model's RoPE is 1-D over the tokens); hc 3 (the three
             residual streams the embedding fills)
  memory     one pool with the engine (stbl/vision_mem.py): each image's decode and pixels, the tower's weights and each encode's
             workspace (stbl_mv_need_bytes) judged against the memory free at that moment; short of it the caches give up their
             oldest entries, then the expert cache lends the rest (as Inkling 2's)
  load_env   nothing: a text-only load keeps every expert slot and never reads the tower
  close      Images.close (serve.close_images, before the model's close): the set dropped, the tower closed (every byte back)"""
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


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VP = _load("stbl_models_mistral_large5_vision_pre", os.path.join(HERE, "vision_pre.py"))
CHAT = _load("stbl_models_mistral_large5_chat_images", os.path.join(HERE, "chat.py"))
_Q = _load("stbl_models_mistral_large5_qwen_images", os.path.join(HERE, os.pardir, "qwen4_exp", "vision_serve.py"))
_Q.VP = VP
source_of, VM = _Q.source_of, _Q.VM  # VM: stbl/vision_mem.py

GIB = 1 << 30
PREFIXES = ("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.")  # the tower's tensors
OPEN_EXTRA = 64 << 20  # beyond the weights at the open: each upload's rounding, the stream


def is_image(item):
    """chat.py's test: a mapping of type image_url or image"""
    return isinstance(item, dict) and item.get("type") in CHAT.IMAGE_TYPES


def sources(msgs):
    """the request's image sources in the order of their [IMG]s (ValueError, a 400: an image where the model takes none)"""
    return [source_of(p) for p in CHAT.Chat.image_parts(msgs)]


def missing(ckpt):
    """What the checkpoint lacks for images (params.json's vision_encoder, tekken.json's image settings and image tokens, the
    tower's tensors in the index), or None when it has them; reads JSON only"""
    try:
        params = json.load(open(os.path.join(ckpt, "params.json")))
    except (OSError, ValueError):
        return "params.json"
    need = [] if isinstance(params.get("vision_encoder"), dict) else ["params.json vision_encoder"]
    try:
        VP.config(ckpt)
    except (OSError, ValueError, KeyError, TypeError) as e:
        need.append(str(e.args[0]) if isinstance(e, KeyError) and e.args else f"tekken.json image settings ({type(e).__name__})")
    try:
        idx = json.load(open(os.path.join(ckpt, "consolidated.safetensors.index.json")))["weight_map"]
        need += [f"{p}* tensors" for p in PREFIXES if not any(k.startswith(p) for k in idx)]
    except (OSError, ValueError, KeyError):
        need.append("consolidated.safetensors.index.json")
    return ", ".join(need) or None


def image_config(ckpt):
    """tekken.json's image settings and the image token ids, as Images and the terminal read them"""
    return VP.config(ckpt)


def load_env(ckpt):
    return {}


class Images(_Q.Images):
    def __init__(self, ckpt, lib, m, max_bytes=2 << 30):
        self.cfg = image_config(ckpt)
        self.dim, self.hc = int(json.load(open(os.path.join(ckpt, "params.json")))["dim"]), 3
        self.rot, self.lh, self.lw = 2, 0, 0
        self.ckpt, self.lib, self.m = ckpt, lib, m
        self.tower, self.info = None, {}
        self.pool = VM.Pool(pos=lambda: int(self.lib.stbl_pos(self.m)), lender=VM.Lender(lib, m))
        self.cache = self.pool.add(VM.Cache(0))  # an image's key -> its features
        self.prepared = self.pool.add(VM.Cache(0, size=lambda img: img.patches.nbytes))  # a source's sha256 -> its Image
        self.set_ctx(None)
        self.used = False
        self.sig = False
        self.mv = False

    def set_ctx(self, ctx):
        """the caches' bounds: a context's worth of features (dim x 2 B a position) and of pixels (an [IMG]'s 28 x 28 x 3 BF16)"""
        self.pool.ctx = ctx
        self.cache.bound = VM.bound_bytes(ctx, self.dim * 2)
        self.prepared.bound = VM.bound_bytes(ctx, self.cfg.cell * self.cfg.cell * 3 * 2)

    def typed(self):
        """the library, its image set's entries typed for ctypes (on the first use; this model's tower is typed_mv's)"""
        if not self.sig:
            V, I, P = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p
            for name, (args, res) in {"stbl_qv_mm_add": ([V, I, I, I, I, I, I, I, I, I, V, P, I], I), "stbl_qv_mm_cut": ([V, I], None),
                                      "stbl_qv_mm_done": ([V, I], None), "stbl_qv_mm_drop": ([V], None)}.items():
                f = getattr(self.lib, name)
                f.argtypes, f.restype = args, res
            self.sig = True
        return self.lib

    def typed_mv(self):
        """the library's stbl_mv_* entries typed for ctypes (on their first use)"""
        if not self.mv:
            V, I, P, L = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_long
            for name, (args, res) in {"stbl_mv_open": ([P, P, I], V), "stbl_mv_encode": ([V, V, I, I, V, V, P, I], I),
                                      "stbl_mv_need_bytes": ([P, L, V, P, I], I), "stbl_mv_close": ([V], None)}.items():
                f = getattr(self.lib, name)
                f.argtypes, f.restype = args, res
            self.mv = True
        return self.lib

    def need(self, tokens):
        """(the tower's weights, one encode's device workspace, its host tables) in bytes for an image of `tokens` [IMG]s"""
        out, err = (ctypes.c_longlong * 4)(), ctypes.create_string_buffer(512)
        if self.typed_mv().stbl_mv_need_bytes(self.ckpt.encode(), tokens, out, err, 512):
            raise RuntimeError(f"vision tower: {err.value.decode()}")
        return int(out[0]), int(out[1]), int(out[2])

    def prepare(self, srcs, keep_bytes=None):
        """sources -> Images (decoded and resized as the official processor does; ValueError: a 400); a source seen before is not
        decoded again. Every image checked before any is decoded (vision_pre.check, and the request's pixels together within
        PIL_MAX_PX); each one's decode and pixels in room for its peak (vision_mem.Pool.room), one image at a time; kept for later
        turns when the pool admits it"""
        out, mine, px, total = [], set(), {}, 0
        for s in srcs:  # each image counted as often as it is sent, a decoded one too (the official budget is the request's)
            sk = hashlib.sha256((VP.backend() + "\n" + s).encode()).hexdigest()
            if sk not in px:
                img = self.prepared.get(sk)
                if img is not None:
                    px[sk] = img.px
                else:
                    raw = VP.raw_of(s)
                    w, h = VP.structure(raw)[:2]
                    px[sk] = w * h
                    del raw
            total += px[sk]
        if total > VP.PIL_MAX_PX:
            raise ValueError(f"image: this request's images have {total} pixels together, over the {VP.PIL_MAX_PX} taken in one "
                             "request (the official server's decode budget)")
        for s in srcs:
            sk = hashlib.sha256((VP.backend() + "\n" + s).encode()).hexdigest()
            img = self.prepared.get(sk)
            if img is None:
                raw = VP.raw_of(s)
                w, h = VP.structure(raw)[:2]
                g = VP.grid_of(h, w, self.cfg)
                with self.pool.room(f"decoding this {w} x {h} image", VP.prep_peak(w * h, VP.features(g) * self.cfg.cell ** 2),
                                    keep=mine | {x.key for x in out}):
                    p, grid = VP.pixels(VP.decode(raw), self.cfg)
                del raw
                key = hashlib.sha256(p.tobytes() + np.asarray(grid, np.int64).tobytes()).hexdigest()
                img = _Q.Image(key, grid, p)
                img.px = w * h  # the pixels decoded (the request's bound)
                if self.pool.admit(self.prepared, p.nbytes, keep=mine):
                    self.prepared.put(sk, img)
            mine.add(sk)
            out.append(img)
        return out

    def tokens(self, img):
        """the ids an image takes in the prompt (its [IMG]s, [IMG_BREAK]s and [IMG_END])"""
        return VP.image_tokens(img.grid)

    def expand(self, ids, imgs):
        return VP.expand(list(ids), [i.grid for i in imgs], self.cfg)[0]

    def runs(self, ids):
        """the image extents of ids: [(start, length)], an extent from an [IMG] to the next [IMG_END]"""
        out, i, c = [], 0, self.cfg
        while i < len(ids):
            if ids[i] == c.image_token_id:
                j = i
                while j < len(ids) and ids[j] in (c.image_token_id, c.break_id):
                    j += 1
                if j == len(ids) or ids[j] != c.end_id:
                    raise ValueError(f"image: the image at {i} has no [IMG_END]")
                out.append((i, j + 1 - i))
                i = j + 1
            else:
                i += 1
        return out

    def spans(self, ids, imgs, base=0):
        """the spans of the image extents of ids (one an image, imgs in order, each its layout exactly), slots from base"""
        r = self.runs(ids)
        if len(r) != len(imgs):
            raise ValueError(f"image: {len(r)} images in the prompt for {len(imgs)} sent")
        out = []
        for (s, n), img in zip(r, imgs):
            if list(ids[s:s + n]) != VP.layout(img.grid, self.cfg):
                raise ValueError(f"image: the ids at {s} are not the layout of a {img.grid[0]} x {img.grid[1]} image")
            out.append((base + s, n, img.key, img.grid))
        return out

    # ---- the tower
    def open_tower(self, keep=()):
        """the tower, opened in room for its weights (stbl_mv_need_bytes + OPEN_EXTRA); the lease when the expert cache lent part of
        it (the caller closes the tower and gives it back after the request's encodes), else None"""
        need = self.need(1)[0] + OPEN_EXTRA
        f, lease = self.pool.free(), None
        if f is not None and need > f:
            f += self.pool.evict(need - f, keep)
            if need > f:
                lease = self.pool.lender.borrow(need - f)
                if lease is None:
                    raise VM.NoRoom("opening the vision tower", need, f, self.pool.lender.lendable(), self.pool.lender.why)
        t0 = time.time()
        err = ctypes.create_string_buffer(512)
        self.tower = self.typed_mv().stbl_mv_open(self.ckpt.encode(), err, 512)
        if not self.tower:
            if lease is not None:
                self.pool.lender.give_back(lease)
            raise RuntimeError(f"vision tower: {err.value.decode()}")
        self.info = {"open_s": round(time.time() - t0, 3), "weights": need - OPEN_EXTRA, "lent": lease is not None}
        print(f"stbl: mistral_large5: the vision tower opened ({(need - OPEN_EXTRA) / GIB:.2f} GiB of weights"
              f"{', on memory the expert cache lent until these images are encoded' if lease is not None else ''}) in "
              f"{self.info['open_s']:.2f} s", file=sys.stderr, flush=True)
        return lease

    def close_tower(self):
        if self.tower is not None:
            t, self.tower = self.tower, None
            self.typed_mv().stbl_mv_close(t)

    def encode_need(self, n):
        """bytes of one encode of an image of n [IMG]s: its device workspace and host tables, the features out"""
        _, dev, host = self.need(n)
        return dev + host + n * self.dim * 2

    def features(self, imgs):
        """BF16 features [h_tok w_tok][dim] (numpy uint16) per image, from the cache or an encode of each one not in it (one image
        an encode, each in room for its workspace); kept for later turns when the pool admits them"""
        keep = {i.key for i in imgs}
        todo = list(OrderedDict((i.key, i) for i in imgs if i.key not in self.cache).values())
        got, lease = {}, None
        if todo and self.tower is None:
            lease = self.open_tower(keep)
        try:
            for i in todo:
                n = VP.features(i.grid)
                H, W = i.patches.shape[1:]
                out = np.empty((n, self.dim), np.uint16)
                err = ctypes.create_string_buffer(512)
                with self.pool.room(f"encoding this image ({n} image tokens)", self.encode_need(n), keep=keep):
                    if self.lib.stbl_mv_encode(self.tower, i.patches.ctypes.data, H, W, out.ctypes.data, None, err, 512):
                        raise RuntimeError(f"vision tower: {err.value.decode()}")
                got[i.key] = out
                if self.pool.admit(self.cache, out.nbytes, keep=keep):
                    self.cache.put(i.key, out)
        finally:
            if lease is not None:
                self.close_tower()
                self.pool.lender.give_back(lease)
        return [got[i.key] if i.key in got else self.cache.get(i.key) for i in imgs]

    # ---- the engine's set: one entry an image row
    def add(self, span, feats=None):
        slot, n, key, grid = span
        h, w = grid
        f = None if feats is None else np.ascontiguousarray(feats, np.uint16)
        if f is not None and f.shape != (h * w, self.dim):
            raise RuntimeError(f"image features {f.shape}, expected {(h * w, self.dim)}")
        lib = self.typed()
        for r in range(h):
            err = ctypes.create_string_buffer(512)
            if lib.stbl_qv_mm_add(self.m, self.dim, self.hc, self.rot, self.lh, self.lw, slot + r * (w + 1), 1, 1, w,
                                  None if f is None else f[r * w:(r + 1) * w].ctypes.data, err, 512) < 0:
                raise RuntimeError(err.value.decode())
            self.used = True

    def close(self):
        """before the model's close (serve.close_images): the image set dropped, the tower closed (every byte it held given back);
        a later image opens it again"""
        self.drop()
        self.close_tower()
