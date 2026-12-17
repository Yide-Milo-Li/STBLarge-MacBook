"""DeepSeek-V4.1's images in serve.py: extracts image parts in official encoding.py's order, prepares patches via
vision_pre.py, caches BF16 vision features (encoded lazily via stbl_dsv_encode), and injects overlapping spans during
prefill via stbl_dsv_prefill (pure-text chunks stay on stbl_prefill).

  parts      DeepSeek-V4.1 encoding.py's image blocks (image_url, image with image/url/data/source, nested tool_result),
             ordered directly by official encoding.encode_messages(..., return_multi_modal_data=True); sources must be
             inline data:image/... URLs or base64 (no network fetch; video/audio parts are a 400).
  tower      stbl_dsv_has_vision / stbl_dsv_encode (models/deepseek_v41/vision_api.cu): pure-CUDA ViT + Aligner loaded
             lazily on the first encode, returning [n_span, dim] BF16.
  prefill    stbl_dsv_prefill injects staged image embeddings overlapping each prefill chunk (supports chunked prefill
             and stopped-prefill resume); DeepSeek-V4.1 uses standard 1D RoPE after prefill, so already-fed spans need
             no extra engine state.
  memory     one pool with the engine (stbl/vision_mem.py): each image's decode, resize and patches are checked against
             free memory at that moment (borrowing from the expert cache via stbl_mem_borrow when available), and both
             the prepared-patch and feature caches are bounded by a context's worth. Opening the vision tower on the
             first image checks free memory against tower_need_bytes (~2.45 GiB measured on DGX Spark).
  load_env   empty dict (serve.image_load_env): a text-only server keeps every expert cache slot.
"""

from collections import OrderedDict
import ctypes
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VP = _load("stbl_models_deepseek_v41_vision_pre", os.path.join(HERE, "vision_pre.py"))
CHAT = _load("stbl_models_deepseek_v41_chat_images", os.path.join(HERE, "chat.py"))
VM = _load("stbl_vision_mem", os.path.join(HERE, "..", "..", "vision_mem.py"))

IMAGE_TYPES = ("image", "image_url")
OTHER_MEDIA = ("video", "video_url", "audio", "audio_url", "input_audio")
_REQ_VIS_KEYS = (
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "intermediate_size",
    "patch_size",
    "rope_theta",
    "downsample_ratio",
)
# Measured on DGX Spark (DeepSeek-V4.1-Flash-1214): free memory drops by 2.45 GiB across the first image request
# (~0.95 GiB BF16 weights + ~0.40 GiB max single-image workspace + ~1.10 GiB cuBLAS/CUDA runtime overhead).
_CUBLAS_OVERHEAD_BYTES = 1140 << 20
_ENC_CACHE = {}


def is_image(item):
    """Matches DeepSeek-V4.1 encoding.py _is_image_block plus bare {'image': ...} / {'image_url': ...} parts."""
    if not isinstance(item, dict):
        return False
    t = item.get("type")
    if t in IMAGE_TYPES:
        return True
    return t is None and ("image" in item or "image_url" in item)


def source_of(item):
    """Extract an inline data URL / base64 source string from an image part (no network fetch)."""
    if item.get("type") == "image_url" or "image_url" in item:
        u = item.get("image_url")
        u = u.get("url") if isinstance(u, dict) else u
    elif isinstance(item.get("source"), dict):
        s = item["source"]
        stype = s.get("type")
        if stype != "base64":
            raise ValueError(
                f"image: source type {stype!r} is not taken (base64 only: the server fetches no URL, send the image inline)"
            )
        u = f"data:{s.get('media_type') or 'image/png'};base64,{s.get('data') or ''}"
    elif isinstance(item.get("image"), str):
        u = item["image"]
    elif isinstance(item.get("url"), str):
        u = item["url"]
    elif isinstance(item.get("data"), str):
        u = f"data:image/png;base64,{item['data']}"
    else:
        raise ValueError("image: no url, image, data, or base64 source in the part")
    if not isinstance(u, str) or not u.strip():
        raise ValueError("image: empty source")
    return u


def _validate_blocks(blocks):
    """Reject video/audio parts and invalid image sources; return True if any image block is present."""
    found = False
    for b in blocks:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t in OTHER_MEDIA:
            raise ValueError(f"{t} parts: the server takes text and images on this model")
        if is_image(b):
            source_of(b)
            found = True
        elif t == "tool_result" and isinstance(b.get("content"), (list, tuple)):
            if _validate_blocks(b["content"]):
                found = True
    return found


def _official_encoding(ckpt=None):
    """Return the checkpoint's official encoding.py module (matching chat.py and run.py --image)."""
    if ckpt:
        enc_path = os.path.realpath(os.path.join(ckpt, "encoding", "encoding.py"))
        if os.path.isfile(enc_path):
            mod = _ENC_CACHE.get(enc_path)
            if mod is None:
                mod = _load("stbl_ds_encoding_" + hashlib.sha1(enc_path.encode()).hexdigest()[:12], enc_path)
                _ENC_CACHE[enc_path] = mod
            return mod
    mod = sys.modules.get("encoding")
    if mod is not None and hasattr(mod, "encode_messages"):
        return mod
    srv = sys.modules.get("serve")
    s_ckpt = getattr(srv, "CKPT", None) if srv is not None else None
    if s_ckpt:
        return _official_encoding(s_ckpt)
    raise RuntimeError("deepseek_v41: official encoding/encoding.py is not loaded")


def sources(msgs, ckpt=None):
    """Extract image sources in official encoding.py's exact prompt order; reject video/audio parts with ValueError."""
    has_image = False
    for m in msgs:
        if not isinstance(m, dict):
            continue
        blocks = m.get("content_blocks") if isinstance(m.get("content_blocks"), (list, tuple)) else m.get("content")
        if isinstance(blocks, (list, tuple)) and _validate_blocks(blocks):
            has_image = True
    if not has_image:
        return []
    norm = CHAT._normalize_media(msgs)
    enc = _official_encoding(ckpt)
    _, media = enc.encode_messages(norm, thinking_mode="chat", return_multi_modal_data=True)
    return [source_of(rec) for rec in media["images"]]


def missing(ckpt):
    """Return what ckpt lacks for DeepSeek-V4.1 vision, or None when config.json has a valid vision_config."""
    try:
        with open(os.path.join(ckpt, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return "config.json"
    vc = cfg.get("vision_config")
    if not isinstance(vc, dict):
        return "vision_config"
    lack = [k for k in _REQ_VIS_KEYS if vc.get(k) is None]
    if "image_token_id" not in cfg:
        lack.append("image_token_id")
    return ", ".join(lack) or None


def image_config(ckpt):
    """Return DeepSeek-V4.1's VisionConfig from config.json (used by Images and chat_cli.Pictures)."""
    cfg = VP.VisionConfig.from_ckpt(ckpt)
    if cfg is None:
        raise ValueError("images: checkpoint config.json has no valid vision_config")
    return cfg


def load_env(ckpt):
    """Environment variables serve.py sets before loading ckpt: none (text-only loads keep every expert slot)."""
    return {}


def tower_need_bytes(ckpt):
    """Estimate (weights_and_blas_bytes, max_encode_workspace_bytes) for DeepSeek-V4.1's pure-CUDA vision tower."""
    with open(os.path.join(ckpt, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    vc = cfg["vision_config"]
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    L = int(vc["num_hidden_layers"])
    D = int(vc["hidden_size"])
    I = int(vc["intermediate_size"])
    P = int(vc["patch_size"])
    r = int(vc["downsample_ratio"])
    O = int(tc.get("hidden_size", 5120))
    max_tok = int(vc.get("max_image_tokens", 1024))

    patch_in = 3 * P * P
    weights = (
        (D * patch_in + D) * 2
        + L * (2 * D * 4 + (3 * D * D + 3 * D + D * D + D + 2 * I * D + D * I) * 2)
        + D * 4
        + (O * D * r * r + O + O * O + O) * 2
        + 3 * O * 2
    )
    # Match vision_cuda.cu ds_vision_encode_span simultaneous ViT workspace at max_image_tokens
    n_max = max(1, max_tok - 2) * r * r
    vit_ws = n_max * (patch_in * 6 + 8 * D * 2 + 3 * D * 4 + 3 * I * 2)
    align_ws = max_tok * (D * r * r * 2 + O * 10)
    return int(weights + _CUBLAS_OVERHEAD_BYTES), int(max(vit_ws, align_ws))


class Image:
    def __init__(self, prep):
        self.prep = prep
        self.key = prep.sha256
        self.grid = (int(prep.n_llm_h), int(prep.n_llm_w))


class Images:
    """DeepSeek-V4.1 server-side vision state: preparation, vision_mem-backed LRU caches, and chunk-safe prefill."""

    def __init__(self, ckpt, lib, m, max_bytes=2 << 30):
        self.cfg = image_config(ckpt)
        self.ckpt, self.lib, self.m = ckpt, lib, m
        self.dim = int(self.cfg.out_dim)
        self.pool = VM.Pool(pos=lambda: int(self.lib.stbl_pos(self.m)), lender=VM.Lender(lib, m))
        self.cache = self.pool.add(VM.Cache(0))  # sha256 -> uint16 [n_span, dim]
        self.prepared = self.pool.add(
            VM.Cache(0, size=lambda img: img.prep.patches.nbytes + img.prep.types.nbytes)
        )  # sha256(backend + source) -> Image
        self.set_ctx(None)
        self._pending = []  # [(slot, n, feats_uint16), ...] sorted by slot
        self.sig = False
        self._has_vis = None
        self._tower_open = False

    def set_ctx(self, ctx):
        """Set the server's context length for vision_mem margin and cache bounds."""
        self.pool.ctx = ctx
        self.cache.bound = VM.bound_bytes(ctx, self.dim * 2)
        per_tok_patches = (self.cfg.downsample_ratio ** 2) * 3 * (self.cfg.patch_size ** 2) * 4
        self.prepared.bound = VM.bound_bytes(ctx, per_tok_patches)

    def typed(self):
        """Bind DeepSeek-V4.1 vision C API signatures lazily on first use."""
        if self.sig:
            return self.lib
        V, I = ctypes.c_void_p, ctypes.c_int
        for name, (args, res) in {
            "stbl_dim": ([V], I),
            "stbl_dsv_has_vision": ([V], I),
            "stbl_dsv_encode": ([V, V, I, I, V, I, V], I),
            "stbl_dsv_prefill": ([V, V, I, V, V, I, V], I),
            "stbl_prefill": ([V, V, I, V], I),
        }.items():
            fn = getattr(self.lib, name, None)
            if fn is not None and hasattr(fn, "argtypes"):
                fn.argtypes, fn.restype = args, res
        if getattr(self.lib, "stbl_dim", None) is not None:
            d = int(self.lib.stbl_dim(self.m))
            if d > 0:
                self.dim = d
        self.sig = True
        return self.lib

    def _ensure_enabled(self):
        lib = self.typed()
        if self._has_vis is None:
            fn = getattr(lib, "stbl_dsv_has_vision", None)
            self._has_vis = bool(fn and fn(self.m))
        if not self._has_vis:
            raise ValueError(
                "image: DeepSeek-V4.1 vision is unavailable (STBL_VISION=0, missing vision weights, or built without cuBLAS)"
            )
        return lib

    def _check_tower_room(self, keep=()):
        """On the first vision encode, verify free memory holds the tower and largest encode workspace."""
        if self._tower_open:
            return
        w_bytes, enc_bytes = tower_need_bytes(self.ckpt)
        need = w_bytes + enc_bytes
        free = self.pool.free()
        if free is not None and need > free:
            free += self.pool.evict(need - free, keep=keep)
        if free is not None and need > free:
            raise ValueError(
                f"image: opening the vision tower takes about {need / VM.GIB:.2f} GiB (its weights and the largest encode); "
                f"{max(free, 0) / VM.GIB:.2f} GiB is free now (after {VM.margin_text()} kept for the engine): "
                "pass a larger --reserve"
            )

    def prepare(self, srcs, keep_bytes=None):
        """Decode and patch inline image sources in vision_mem.Pool.room, caching across turns when admitted."""
        out, mine = [], set()
        b = VP.backend()
        for s in srcs:
            sk = hashlib.sha256((b + "\n" + s).encode("utf-8", "surrogatepass")).hexdigest()
            img = self.prepared.get(sk)
            if img is None:
                raw = VP.raw_of(s)
                w, h = VP.check_input(raw, b)
                del raw
                _, _, bh, bw = VP.plan_image_grid(w, h, self.cfg)
                with self.pool.room(f"decoding and resizing this {w} x {h} image", VM.peak_bytes(b, w * h, bh * bw), keep=mine):
                    prep = VP.patches(VP.load(s), self.cfg)
                img = Image(prep)
                if self.pool.admit(self.prepared, prep.patches.nbytes + prep.types.nbytes, keep=mine):
                    self.prepared.put(sk, img)
            mine.add(sk)
            out.append(img)
        return out

    def tokens(self, img):
        return int(len(img.prep.types))

    def expand(self, ids, imgs):
        """Expand each <|deepseek_image|> placeholder into len(img.prep.types) placeholders."""
        tid = self.cfg.image_token_id
        out = []
        idx = 0
        for tok in ids:
            if tok == tid:
                if idx >= len(imgs):
                    raise ValueError(f"image: more placeholders than images ({len(imgs)})")
                out.extend([tid] * len(imgs[idx].prep.types))
                idx += 1
            else:
                out.append(tok)
        if idx != len(imgs):
            raise ValueError(f"image: {idx} placeholders for {len(imgs)} images")
        return out

    def runs(self, ids):
        """Return contiguous placeholder runs [(start, length)] in ids."""
        out, i, tid = [], 0, self.cfg.image_token_id
        n_ids = len(ids)
        while i < n_ids:
            if ids[i] == tid:
                j = i
                while j < n_ids and ids[j] == tid:
                    j += 1
                out.append((i, j - i))
                i = j
            else:
                i += 1
        return out

    def spans(self, ids, imgs, base=0):
        """Map placeholder runs in ids to absolute spans (slot, n, key, grid)."""
        r = self.runs(ids)
        if len(r) != len(imgs):
            raise ValueError(f"image: {len(r)} placeholder runs for {len(imgs)} images")
        out = []
        for (s, n), img in zip(r, imgs):
            want = self.tokens(img)
            if n != want:
                raise ValueError(f"image: a run of {n} placeholders for an image of {want}")
            out.append((base + s, n, img.key, img.grid))
        return out

    def features(self, imgs):
        """Return BF16 [n_span, dim] uint16 features per image, encoding cache misses via stbl_dsv_encode."""
        keep = {i.key for i in imgs}
        todo = list(OrderedDict((i.key, i) for i in imgs if i.key not in self.cache).values())
        got = {}
        if todo:
            lib = self._ensure_enabled()
            self._check_tower_room(keep=keep)
            first_open = not self._tower_open
            t0 = time.time()
            for img in todo:
                p = img.prep
                n_span = len(p.types)
                patches = np.ascontiguousarray(p.patches, dtype=np.float32)
                types = np.ascontiguousarray(p.types, dtype=np.int32)
                out = np.empty((n_span, self.dim), dtype=np.uint16)
                rc = lib.stbl_dsv_encode(
                    self.m,
                    patches.ctypes.data,
                    int(p.n_vit_h),
                    int(p.n_vit_w),
                    types.ctypes.data,
                    int(n_span),
                    out.ctypes.data,
                )
                if rc < 0:
                    err = lib.stbl_error(self.m)
                    msg = err.decode(errors="replace") if err else "stbl_dsv_encode failed"
                    raise RuntimeError(f"vision tower: {msg}")
                if first_open:
                    self._tower_open = True
                    first_open = False
                    print(
                        f"stbl: deepseek_v41: the vision tower opened on the first image in {time.time() - t0:.2f} s",
                        file=sys.stderr,
                        flush=True,
                    )
                got[img.key] = out
                if self.pool.admit(self.cache, out.nbytes, keep=keep):
                    self.cache.put(img.key, out)
        return [got[i.key] if i.key in got else self.cache.get(i.key) for i in imgs]

    def sync(self, spans):
        """DeepSeek-V4.1 uses standard 1D RoPE after prefill, so already-fed spans need no engine state."""
        self._pending = []

    def feed(self, spans, imgs):
        """Stage features for spans about to be prefilled (supports chunked prefill and interrupted resume)."""
        by = {i.key: i for i in imgs}
        miss = [s for s in spans if s[2] not in by]
        if miss:
            raise ValueError(
                f"the conversation's prefill stopped inside its image at position {miss[0][0]}: "
                "send the conversation again with its images"
            )
        feats = self.features([by[s[2]] for s in spans])
        self._pending = sorted(
            [(int(s[0]), int(s[1]), f) for s, f in zip(spans, feats)],
            key=lambda x: x[0],
        )

    def prefill(self, ids, logits_ptr, pos):
        """Prefill one token chunk starting at engine position pos, injecting any overlapping staged image spans."""
        lib = self.typed()
        n = len(ids)
        arr = (ctypes.c_int * n)(*ids)
        if not self._pending:
            return lib.stbl_prefill(self.m, arr, n, logits_ptr)
        end = pos + n
        emb_parts = []
        pos_parts = []
        for slot, span_n, feats in self._pending:
            lo = max(slot, pos)
            hi = min(slot + span_n, end)
            if lo < hi:
                emb_parts.append(feats[lo - slot:hi - slot])
                pos_parts.append(np.arange(lo - pos, hi - pos, dtype=np.int32))
        if not emb_parts:
            return lib.stbl_prefill(self.m, arr, n, logits_ptr)
        self._ensure_enabled()
        emb_all = np.ascontiguousarray(
            emb_parts[0] if len(emb_parts) == 1 else np.concatenate(emb_parts, axis=0),
            dtype=np.uint16,
        )
        pos_all = np.ascontiguousarray(
            pos_parts[0] if len(pos_parts) == 1 else np.concatenate(pos_parts, axis=0),
            dtype=np.int32,
        )
        return lib.stbl_dsv_prefill(
            self.m, arr, n, emb_all.ctypes.data, pos_all.ctypes.data, int(len(pos_all)), logits_ptr
        )

    def done(self, pos):
        """Release staged features for spans wholly consumed up to pos."""
        if self._pending:
            self._pending = [x for x in self._pending if x[0] + x[1] > pos]

    def drop(self):
        self._pending = []

    def close(self):
        """Release staged features and host image caches before stbl_close (matches serve.close_images)."""
        self._pending = []
        self.cache.drop_to(0)
        self.prepared.drop_to(0)
