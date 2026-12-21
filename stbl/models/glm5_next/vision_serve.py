"""GLM-5.3-Flash's images in serve.py: models/qwen4_exp/vision_serve.py's Images (preparation, the features' cache, the engine
set) on this model's parts. A copy of that module of its own, with its VP this model's vision_pre.py (the official
Glm5NextImageProcessor's steps), so every method it inherits prepares, counts and expands as this model does.
  parts      the template's (models/glm5_next/chat.py): a part of type image or image_url, in every message and tool response, in
             the order chat.encode renders them (tool responses in their calls' order); sources: data:image/... URLs or base64
             (stbl/vision_parts.py source_of: no network)
  tower      stbl_gv_open / stbl_gv_encode (vision.h: the same arguments as the Qwen tower's stbl_qv_open / stbl_qv_encode),
             features [t h w / merge^2][hidden_size]
  set        stbl_qv_mm_* with no positions of its own: the language model's positions are one per token (Glm5NextTextModel:
             position_ids = arange) and its forwards read only the features (prefill.cu, recipe.cu stbl_qv_mm_embed); rot 2,
             lh = lw = 0 fill the set's sizes
  memory     one pool with the engine (stbl/vision_mem.py): each image's decode, resize and patches judged against the memory
             free at that moment, the two caches counted in the same pool. The tower opens on the first image when the memory
             free then holds its weights and the largest encode (stbl_gv_need_bytes at max_image_tokens), else that request is a
             400 saying what it needs; STBL_VISION=1 set by the user at the load keeps them out of the expert cache there
             instead (load.cu GlmRecipe::load_reserve_gib). One image an encode: the largest single image's workspace bounds it.
  load_env   nothing (serve.image_load_env): a text-only load keeps every expert slot
  close      Qwen's Images.close (serve.close_images, before the model's close): the set dropped, the tower closed (stbl_gv_close)
The draft head (mtp.cu) reads the token embedding at every position, an image's placeholders too, as vLLM's GLM MTP does (its
drafter takes no image features: Glm5NextMTP has no supports_multimodal_embeddings); drafts are verified, so this changes the
acceptance only."""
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


VP = _load("stbl_models_glm5_next_vision_pre", os.path.join(HERE, "vision_pre.py"))
CHAT = _load("stbl_models_glm5_next_chat_images", os.path.join(HERE, "chat.py"))
_Q = _load("stbl_models_glm5_next_qwen_images", os.path.join(HERE, os.pardir, "qwen4_exp", "vision_serve.py"))
_Q.VP = VP  # the copy's methods prepare, count and expand with this model's vision_pre
source_of, VM = _Q.source_of, _Q.VM  # VM: stbl/vision_mem.py


def is_image(item):
    """the template's test (visible_text): a mapping of type image or image_url"""
    return isinstance(item, dict) and item.get("type") in ("image", "image_url")


def sources(msgs):
    """the request's image sources in the order the template renders them"""
    seen = []
    CHAT.encode(msgs, seen=seen)
    return [source_of(it) for it in seen]


def missing(ckpt):
    """What the checkpoint lacks for images (config.json's vision_config and image_token_id, processor_config.json's
    image_processor), or None when it has them"""
    try:
        cfg = json.load(open(os.path.join(ckpt, "config.json")))
    except (OSError, ValueError):
        return "config.json"
    need = [k for k in ("vision_config", "image_token_id") if k not in cfg]
    try:
        if "image_processor" not in json.load(open(os.path.join(ckpt, "processor_config.json"))):
            need.append("processor_config.json image_processor")
    except (OSError, ValueError):
        need.append("processor_config.json")
    return ", ".join(need) or None


def image_config(ckpt):
    """the image processor's settings (processor_config.json) and the image token id, as Images and the terminal read them"""
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    return VP.Config(json.load(open(os.path.join(ckpt, "processor_config.json"))), cfg["image_token_id"])


def load_env(ckpt):
    """the variables serve.py sets before the load when it takes images on ckpt: none (the tower opens on the first image; the
    user's STBL_VISION=1 asks for the load-time reservation)"""
    return {}


class _Lib:
    """the engine library with the GLM tower's entries under the names the Qwen Images calls"""
    NAMES = {"stbl_qv_open": "stbl_gv_open", "stbl_qv_encode": "stbl_gv_encode", "stbl_qv_close": "stbl_gv_close"}

    def __init__(self, lib):
        self._lib = lib

    def __getattr__(self, name):
        return getattr(self._lib, self.NAMES.get(name, name))


class Images(_Q.Images):
    def __init__(self, ckpt, lib, m, max_bytes=2 << 30):
        tc = json.load(open(os.path.join(ckpt, "config.json")))["text_config"]
        self.cfg = image_config(ckpt)
        self.dim, self.hc = int(tc["hidden_size"]), int(tc["hc_mult"])
        self.rot, self.lh, self.lw = 2, 0, 0
        self.ckpt, self.lib, self.m = ckpt, _Lib(lib), m
        self.tower = None
        self.pool = VM.Pool(pos=lambda: int(self.lib.stbl_pos(self.m)), lender=VM.Lender(lib, m))
        self.cache = self.pool.add(VM.Cache(0))  # an image's key -> its features
        self.prepared = self.pool.add(VM.Cache(0, size=lambda img: img.patches.nbytes))  # a source's sha256 -> its Image
        self.set_ctx(None)
        self.used = False
        self.sig = False

    def prepare(self, srcs, keep_bytes=None):
        """sources -> Images (decoded, resized and patched as the official processor does; ValueError: a 400); a source seen before
        is not decoded again. Each one's decode, resize and patches in room for its peak (vision_mem.Pool.room; the output: the
        canvas, vision_pre.layout), one image at a time; kept for later turns when the pool admits it. keep_bytes: not used"""
        out, mine = [], set()
        for s in srcs:
            sk = hashlib.sha256((VP.backend() + "\n" + s).encode()).hexdigest()
            img = self.prepared.get(sk)
            if img is None:
                raw = VP.raw_of(s)
                w, h = VP.structure(raw)[:2]
                del raw
                (th, tw), _ = VP.layout(h, w, self.cfg)
                with self.pool.room(f"decoding and resizing this {w} x {h} image", VM.peak_bytes("torchvision", w * h, th * tw), keep=mine):
                    p, grid = VP.patches(VP.load(s), self.cfg)
                p = np.ascontiguousarray(p)
                key = hashlib.sha256(p.tobytes() + np.asarray(grid, np.int64).tobytes()).hexdigest()
                img = _Q.Image(key, grid, p)
                if self.pool.admit(self.prepared, p.nbytes, keep=mine):
                    self.prepared.put(sk, img)
            mine.add(sk)
            out.append(img)
        return out

    def open_tower(self):
        """the vision tower, opened on the first image: with the user's STBL_VISION=1 its memory was kept out of the expert
        cache at the load; else the memory free now must hold the tower and the largest encode (stbl_gv_need_bytes at
        max_image_tokens merged tokens; the caches' oldest entries given up first), or the request is a 400 saying so"""
        err = ctypes.create_string_buffer(512)
        if os.environ.get("STBL_GLM_IMAGES", "") in ("", "0"):
            f = self.lib.stbl_gv_need_bytes
            f.argtypes, f.restype = [ctypes.c_char_p, ctypes.c_long, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int], ctypes.c_int
            need = (ctypes.c_longlong * 2)()
            if f(self.ckpt.encode(), self.cfg.max_tokens * self.cfg.merge ** 2, need, err, 512):
                raise RuntimeError(f"vision tower: {err.value.decode()}")
            n = int(need[0]) + int(need[1])
            free = self.pool.free()
            if free is not None and n > free:
                free += self.pool.evict(n - free)
            if free is not None and n > free:
                raise ValueError(f"image: opening the vision tower takes about {n / VM.GIB:.2f} GiB (its weights and the largest encode); "
                                 f"{max(free, 0) / VM.GIB:.2f} GiB is free now (after {VM.margin_text()} kept for the engine): start the "
                                 "server with a larger --reserve, or with STBL_VISION=1 to keep it out of the expert cache at the load")
        t0 = time.time()
        self.tower = self.typed().stbl_qv_open(self.ckpt.encode(), err, 512)
        if not self.tower:
            raise RuntimeError(f"vision tower: {err.value.decode()}")
        print(f"stbl: glm5_next: the vision tower opened on the first image in {time.time() - t0:.2f} s", file=sys.stderr, flush=True)

    def features(self, imgs):
        """BF16 features [n][dim] (numpy uint16) per image, from the cache or an encode of each one not in it (one image an
        encode: open_tower's room is the largest single image's workspace); kept for later turns when the pool admits them (the
        request's own images are not given up for that)"""
        keep = {i.key for i in imgs}
        todo = list(OrderedDict((i.key, i) for i in imgs if i.key not in self.cache).values())
        if todo and self.tower is None:
            self.open_tower()
        got = {}
        for i in todo:
            out = np.empty((self.tokens(i), self.dim), np.uint16)
            grid = np.asarray([i.grid], np.int32)
            err = ctypes.create_string_buffer(512)
            if self.lib.stbl_qv_encode(self.tower, i.patches.ctypes.data, grid.ctypes.data, 1, out.ctypes.data, None, err, 512) < 0:
                raise RuntimeError(f"vision tower: {err.value.decode()}")
            got[i.key] = out
            if self.pool.admit(self.cache, out.nbytes, keep=keep):
                self.cache.put(i.key, out)
        return [got[i.key] if i.key in got else self.cache.get(i.key) for i in imgs]
