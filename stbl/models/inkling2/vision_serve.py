"""Inkling 2 Small's images in serve.py: models/qwen4_exp/vision_serve.py's Images (the spans, the engine set, the caches) on this
model's parts, with this model's vision tower in the engine library (vision_tower.cpp, stbl_iv_*: no PyTorch). A copy of that
module of its own, so every method it inherits counts and expands as this model does.
  parts      the template's (models/inkling2/chat.py image_parts): a part of type image, input_image or image_url in a user's or a
             tool's message, in order; sources: data:image/... URLs or base64 (stbl/vision_parts.py source_of: no network)
  pixels     vision_pre.py: Pillow's decode, Inkling2ImageProcessor's steps in numpy (no resize: padded to whole cells, one cell
             an image token), BF16 bits
  tower      stbl_iv_open on the first image to encode (the checkpoint's model.visual.*, about 0.66 GB), one image an encode
             (stbl_iv_encode); features [rows cols][hidden size]
  set        stbl_qv_mm_* with no positions of its own: the language model's positions are one per token (a relative bias, no
             rotary) and its forwards read only the features (recipe.cu IkRecipe::begin and prefill.cu pf_begin,
             stbl_qv_mm_embed after the embedding's norm: Inkling2Model.forward's masked_scatter); rot 2, lh = lw = 0 fill the
             set's sizes
  memory     one pool with the engine (stbl/vision_mem.py): each image's decode and pixels, the tower's weights and each encode's
             workspace (stbl_iv_need_bytes) judged against the memory free at that moment; short of it the caches give up their
             oldest entries, then the expert cache lends the rest: an encode's lease goes back when the encode ends, a tower opened
             on a lease is closed and its lease given back when the request's encodes end (else it stays open for later images).
             No image size is refused by a bound: one the memory cannot hold is a 400 saying what it needs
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


VP = _load("stbl_models_inkling2_vision_pre", os.path.join(HERE, "vision_pre.py"))
CHAT = _load("stbl_models_inkling2_chat_images", os.path.join(HERE, "chat.py"))
_Q = _load("stbl_models_inkling2_qwen_images", os.path.join(HERE, os.pardir, "qwen4_exp", "vision_serve.py"))
_Q.VP = VP
source_of, VM = _Q.source_of, _Q.VM  # VM: stbl/vision_mem.py

GIB = 1 << 30
PREFIX = "model.visual."  # the tower's tensors in the checkpoint
OPEN_EXTRA = 64 << 20  # beyond the weights at the open: each upload's rounding, the stream (the first contact reports the measured)


def prep_peak(in_px, out_px):
    """host bytes of one image's decode and pixels (in_px decoded, out_px padded): Pillow's image, its EXIF-turned copy and the uint8
    array (9 B a pixel); the padded fp32 image, its cells, three uint32 temporaries of the BF16 rounding and the BF16 cells (66 B a
    padded pixel, 3 channels); + 15 %"""
    return int(1.15 * (9 * in_px + 66 * out_px) + 16e6)


def is_image(item):
    """the template's test: a mapping of type image, input_image or image_url"""
    return isinstance(item, dict) and item.get("type") in CHAT.IMAGE_TYPES


def sources(msgs):
    """the request's image sources in the order the template renders them"""
    return [source_of(p) for p in CHAT.image_parts(msgs)]


def missing(ckpt):
    """What the checkpoint lacks for images (config.json's vision_config, the image token in tokenizer.json, model.visual.* tensors
    in the index), or None when it has them; reads JSON only"""
    try:
        cfg = json.load(open(os.path.join(ckpt, "config.json")))
    except (OSError, ValueError):
        return "config.json"
    need = [] if "vision_config" in cfg else ["vision_config"]
    try:
        VP.token_id(ckpt)
    except (OSError, ValueError, KeyError):
        need.append(f"tokenizer.json {VP.IMAGE_TOKEN}")
    try:
        idx = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
        if not any(k.startswith(PREFIX) for k in idx):
            need.append(f"{PREFIX}* tensors")
    except (OSError, ValueError, KeyError):
        need.append("model.safetensors.index.json")
    return ", ".join(need) or None


def image_config(ckpt):
    """the image processor's cell size and the image token id, as Images and the terminal read them"""
    return VP.Config(VP.settings(ckpt)[1], VP.token_id(ckpt))


load_env = VM.load_env


class Images(_Q.Images):
    def __init__(self, ckpt, lib, m, max_bytes=2 << 30):
        tc = json.load(open(os.path.join(ckpt, "config.json")))["text_config"]
        self.cfg = image_config(ckpt)
        self.dim, self.hc = int(tc["hidden_size"]), 1
        self.rot, self.lh, self.lw = 2, 0, 0
        self.ckpt, self.lib, self.m = ckpt, lib, m
        self.tower, self.info = None, {}
        self.pool = VM.Pool(pos=lambda: int(self.lib.stbl_pos(self.m)), lender=VM.Lender(lib, m))
        self.cache = self.pool.add(VM.Cache(0))  # an image's key -> its features
        self.prepared = self.pool.add(VM.Cache(0, size=lambda img: img.patches.nbytes))  # a source's sha256 -> its Image
        self.set_ctx(None)
        self.used = False
        self.sig = False
        self.iv = False

    def set_ctx(self, ctx):
        self.pool.ctx = ctx
        self.cache.bound = VM.bound_bytes(ctx, self.dim * 2)
        self.prepared.bound = VM.bound_bytes(ctx, self.cfg.cell * 2)

    def typed_iv(self):
        """the library's stbl_iv_* entries typed for ctypes (on their first use)"""
        if not self.iv:
            V, I, P, L = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_long
            for name, (args, res) in {"stbl_iv_open": ([P, P, I], V), "stbl_iv_encode": ([V, V, V, I, V, V, P, I], I),
                                      "stbl_iv_need_bytes": ([P, L, V, P, I], I), "stbl_iv_close": ([V], None)}.items():
                f = getattr(self.lib, name)
                f.argtypes, f.restype = args, res
            self.iv = True
        return self.lib

    def need(self, tokens):
        """(the tower's weights, one encode's device workspace, its host tables) in bytes for an image of `tokens` image tokens"""
        out, err = (ctypes.c_longlong * 4)(), ctypes.create_string_buffer(512)
        if self.typed_iv().stbl_iv_need_bytes(self.ckpt.encode(), tokens, out, err, 512):
            raise RuntimeError(f"vision tower: {err.value.decode()}")
        return int(out[0]), int(out[1]), int(out[2])

    def prepare(self, srcs, keep_bytes=None):
        """sources -> Images (decoded and cut as the official processor does; ValueError: a 400); a source seen before is not
        decoded again. Each one's decode and pixels in room for its peak (vision_mem.Pool.room), one image at a time; kept for later
        turns when the pool admits it"""
        out, mine = [], set()
        for s in srcs:
            sk = hashlib.sha256((VP.backend() + "\n" + s).encode()).hexdigest()
            img = self.prepared.get(sk)
            if img is None:
                raw = VP.raw_of(s)
                w, h = VP.structure(raw)[:2]
                g = VP.grid_of(h, w, self.cfg)
                with self.pool.room(f"decoding this {w} x {h} image", prep_peak(w * h, g[1] * g[2] * self.cfg.h * self.cfg.w),
                                    keep=mine | {x.key for x in out}):
                    p, grid = VP.patches(VP.decode(raw), self.cfg)
                del raw
                key = hashlib.sha256(p.tobytes() + np.asarray(grid, np.int64).tobytes()).hexdigest()
                img = _Q.Image(key, grid, p)
                if self.pool.admit(self.prepared, p.nbytes, keep=mine):
                    self.prepared.put(sk, img)
            mine.add(sk)
            out.append(img)
        return out

    def tokens(self, img):
        return VP.image_tokens(img.grid)

    def merged(self, grid):
        return tuple(int(v) for v in grid)  # the grid is in image tokens already (Inkling2ImageProcessor's image_grid_thw)

    def expand(self, ids, imgs):
        return VP.expand(list(ids), [i.grid for i in imgs], self.cfg)[0]

    # ---- the tower
    def open_tower(self, keep=()):
        """the tower, opened in room for its weights (stbl_iv_need_bytes + OPEN_EXTRA); the lease when the expert cache lent part of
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
        self.tower = self.typed_iv().stbl_iv_open(self.ckpt.encode(), err, 512)
        if not self.tower:
            if lease is not None:
                self.pool.lender.give_back(lease)
            raise RuntimeError(f"vision tower: {err.value.decode()}")
        self.info = {"open_s": round(time.time() - t0, 3), "weights": need - OPEN_EXTRA, "lent": lease is not None}
        print(f"stbl: inkling2: the vision tower opened ({(need - OPEN_EXTRA) / GIB:.2f} GiB of weights"
              f"{', on memory the expert cache lent until these images are encoded' if lease is not None else ''}) in "
              f"{self.info['open_s']:.2f} s", file=sys.stderr, flush=True)
        return lease

    def close_tower(self):
        if self.tower is not None:
            t, self.tower = self.tower, None
            self.typed_iv().stbl_iv_close(t)

    def encode_need(self, n):
        """bytes of one encode of an image of n image tokens: its device workspace and host tables, the features out"""
        _, dev, host = self.need(n)
        return dev + host + n * self.dim * 2

    def features(self, imgs):
        """BF16 features [n][dim] (numpy uint16) per image, from the cache or an encode of each one not in it (one image an
        encode, each in room for its workspace); kept for later turns when the pool admits them"""
        keep = {i.key for i in imgs}
        todo = list(OrderedDict((i.key, i) for i in imgs if i.key not in self.cache).values())
        got, lease = {}, None
        if todo and self.tower is None:
            lease = self.open_tower(keep)
        try:
            for i in todo:
                n = self.tokens(i)
                out = np.empty((n, self.dim), np.uint16)
                grid = np.asarray([i.grid], np.int32)
                err = ctypes.create_string_buffer(512)
                with self.pool.room(f"encoding this image ({n} image tokens)", self.encode_need(n), keep=keep):
                    if self.lib.stbl_iv_encode(self.tower, i.patches.ctypes.data, grid.ctypes.data, 1, out.ctypes.data, None, err, 512):
                        raise RuntimeError(f"vision tower: {err.value.decode()}")
                got[i.key] = out
                if self.pool.admit(self.cache, out.nbytes, keep=keep):
                    self.cache.put(i.key, out)
        finally:
            if lease is not None:
                self.close_tower()
                self.pool.lender.give_back(lease)
        return [got[i.key] if i.key in got else self.cache.get(i.key) for i in imgs]

    def close(self):
        """before the model's close (serve.close_images): the image set dropped, the tower closed (every byte it held given back);
        a later image opens it again"""
        self.drop()
        self.close_tower()
