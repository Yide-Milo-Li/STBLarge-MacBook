#!/usr/bin/env python3
"""Independent NumPy reference parity check against real DeepSeek-V4.1-Flash-1214 safetensors shards.

Implements DeepSeek-V4.1's official inference/model.py equations directly in NumPy
(mHC Sinkhorn, RMSNorm, FP8 E4M3/E8M0 32x32 linear, grouped wo_a, plain + YaRN RoPE + InvRoPE,
DSA ratio=2 Compressor + Indexer + FP4/FP8 activation quantization + sparse_attn with sinks,
sqrt(softplus) + bias top-6 Gate, MXFP4 I8/E8M0 routed experts, FP8 shared experts + clamped SwiGLU)
and compares against the Vulkan DsEngine on real checkpoint shards:
  - model-00002-of-00048.safetensors (embed.weight)
  - model-00003-of-00048.safetensors (layers.0.*, ratio=0)
  - model-00004-of-00048.safetensors (layers.1.*, ratio=0, without Engram)
  - model-00005-of-00048.safetensors (layers.2.*, ratio=2 DSA kv_source + index_source)
"""
import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import numpy as np


# ---- Exact IEEE / BF16 / E4M3 / E8M0 / E2M1 math helpers (NumPy) ----

def mm_safe(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Float64 matrix multiply to avoid ARM64 OpenBLAS SGEMM precision bugs (DGEMM is exact)."""
    return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def bf16r(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    is_nan = (u & 0x7FFFFFFF) > 0x7F800000
    lsb = (u >> 16) & 1
    rounded = (u + 0x7FFF + lsb) & 0xFFFF0000
    out = np.where(is_nan, u | 0x00400000, rounded).astype(np.uint32)
    return out.view(np.float32)


def build_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            v = math.ldexp(man / 8.0, -6)
        elif exp == 15 and man == 7:
            v = float("nan")
        else:
            v = math.ldexp(1.0 + man / 8.0, exp - 7)
        lut[b] = sign * v
    return lut


E4M3_LUT = build_e4m3_lut()
E8M0_LUT = (np.arange(256, dtype=np.uint32) << 23).view(np.float32)
FP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def quant_e4m3_val(v: np.ndarray) -> np.ndarray:
    """Round float32 values to nearest-even finite E4M3 (max 448.0)."""
    sign = np.signbit(v)
    a = np.minimum(np.abs(v), 448.0).astype(np.float32)
    # Vectorized exact E4M3 quantization via LUT search on positive magnitudes (127 values)
    pos_vals = E4M3_LUT[:127]  # 0..126 are sorted non-negative finite E4M3 values
    idx = np.searchsorted(pos_vals, a)
    idx_hi = np.minimum(idx, 126)
    idx_lo = np.maximum(idx - 1, 0)
    d_lo = a - pos_vals[idx_lo]
    d_hi = pos_vals[idx_hi] - a
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    best = np.where(choose_hi, pos_vals[idx_hi], pos_vals[idx_lo])
    return np.where(sign, -best, best).astype(np.float32)


def act_quant_fp8(x: np.ndarray) -> np.ndarray:
    """Block-32 dynamic E8M0-scaled E4M3 activation quantization (matches stbl/ops/act_quant.cu)."""
    orig_shape = x.shape
    v = x.astype(np.float32).reshape(-1, 32)
    amax = np.maximum(np.max(np.abs(v), axis=-1, keepdims=True), np.float32(1e-4))
    raw_s = amax * np.float32(1.0 / 448.0)
    u = raw_s.view(np.uint32)
    exp = ((u + np.uint32(0x007FFFFF)) >> np.uint32(23)) & np.uint32(0xFF)
    scale = (exp.astype(np.uint32) << np.uint32(23)).view(np.float32)
    q = bf16r(quant_e4m3_val(np.clip(v / scale, -448.0, 448.0)) * scale)
    return q.reshape(orig_shape).astype(np.float32)


def quant_fp4_e2m1(v: np.ndarray) -> np.ndarray:
    pos = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    sign = np.signbit(v)
    a = np.minimum(np.abs(v), 6.0).astype(np.float32)
    idx = np.searchsorted(pos, a)
    hi = np.minimum(idx, 7)
    lo = np.maximum(idx - 1, 0)
    d_lo = a - pos[lo]
    d_hi = pos[hi] - a
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
    best = np.where(pick_hi, pos[hi], pos[lo])
    return np.where(sign, -best, best).astype(np.float32)


def act_quant_fp4(x: np.ndarray, blk: int, use_e4m3_scale: bool) -> np.ndarray:
    orig_shape = x.shape
    v = x.astype(np.float32).reshape(-1, blk)
    amax = np.max(np.abs(v), axis=-1, keepdims=True)
    if use_e4m3_scale:
        amax = np.maximum(amax, np.float32(6.0 * (2.0 ** -9)))
        scale = quant_e4m3_val(amax / np.float32(6.0))
        q = bf16r(quant_fp4_e2m1(np.clip(v / scale, -6.0, 6.0)) * scale)
    else:
        amax = np.maximum(amax, np.float32(6.0 * (2.0 ** -126)))
        raw_s = amax * np.float32(1.0 / 6.0)
        u = raw_s.view(np.uint32)
        exp = ((u + np.uint32(0x007FFFFF)) >> np.uint32(23)) & np.uint32(0xFF)
        scale = (exp.astype(np.uint32) << np.uint32(23)).view(np.float32)
        q = bf16r(quant_fp4_e2m1(np.clip(v / scale, -6.0, 6.0)) * scale)
    return q.reshape(orig_shape).astype(np.float32)


# ---- Safetensors reader ----

class ShardReader:
    def __init__(self, paths):
        self.files = {}
        self.meta = {}
        for p in paths:
            f = open(p, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            base = 8 + hlen
            self.files[p] = (f, base)
            for k, v in hdr.items():
                if k != "__metadata__":
                    self.meta[k] = (p, v["dtype"], v["shape"], v["data_offsets"])

    def close(self):
        for f, _ in self.files.values():
            f.close()

    def raw(self, name):
        p, dt, sh, (o0, o1) = self.meta[name]
        f, base = self.files[p]
        f.seek(base + o0)
        return f.read(o1 - o0), dt, sh

    def f32(self, name) -> np.ndarray:
        buf, dt, sh = self.raw(name)
        if dt == "F32":
            return np.frombuffer(buf, dtype=np.float32).reshape(sh).copy()
        if dt == "BF16":
            return bf16_to_f32(np.frombuffer(buf, dtype=np.uint16).reshape(sh))
        raise ValueError(f"Unsupported f32 dtype {dt} for {name}")

    def embed_row(self, token_id: int, dim: int) -> np.ndarray:
        p, dt, sh, (o0, o1) = self.meta["embed.weight"]
        f, base = self.files[p]
        f.seek(base + o0 + token_id * dim * 2)
        buf = f.read(dim * 2)
        return bf16_to_f32(np.frombuffer(buf, dtype=np.uint16))

    def linear_fp8_or_bf16(self, prefix: str, x: np.ndarray, round_out: bool = True) -> np.ndarray:
        buf, dt, sh = self.raw(prefix + ".weight")
        if dt == "BF16":
            w = bf16_to_f32(np.frombuffer(buf, dtype=np.uint16).reshape(sh))
            y = mm_safe(x, w.T)
            return bf16r(y) if round_out else y
        if dt == "F8_E4M3":
            xq = act_quant_fp8(x)
            w_u8 = np.frombuffer(buf, dtype=np.uint8).reshape(sh)
            s_buf, _, s_sh = self.raw(prefix + ".scale")
            s_u8 = np.frombuffer(s_buf, dtype=np.uint8).reshape(s_sh)
            # Dequantize 32x32 blocks: w_f32 = E4M3[r, c] * E8M0[r//32, c//32]
            w_f32 = E4M3_LUT[w_u8] * np.repeat(np.repeat(E8M0_LUT[s_u8], 32, axis=0), 32, axis=1)
            y = mm_safe(xq, w_f32.T)
            return bf16r(y) if round_out else y
        raise ValueError(f"Unsupported linear dtype {dt}")

    def linear_mxfp4(self, prefix: str, xq: np.ndarray) -> np.ndarray:
        w_buf, _, w_sh = self.raw(prefix + ".weight")
        s_buf, _, s_sh = self.raw(prefix + ".scale")
        rows, k_half = w_sh
        k = k_half * 2
        raw_b = np.frombuffer(w_buf, dtype=np.uint8).reshape(rows, k_half)
        lo = FP4_LUT[raw_b & 0x0F]
        hi = FP4_LUT[(raw_b >> 4) & 0x0F]
        w_vals = np.empty((rows, k), dtype=np.float32)
        w_vals[:, 0::2] = lo
        w_vals[:, 1::2] = hi
        s_u8 = np.frombuffer(s_buf, dtype=np.uint8).reshape(s_sh)
        w_f32 = w_vals * np.repeat(E8M0_LUT[s_u8], 32, axis=1)
        return bf16r(mm_safe(xq, w_f32.T))


# ---- Official DeepSeek-V4.1 model.py operations ----

def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
    r = 1.0 / np.sqrt(ms + eps)
    return bf16r(w * (x * r))


def precompute_rope(dim: int, seqlen: int, orig: float, base: float, factor: float, fast: float, slow: float):
    freqs = np.array([1.0 / (base ** (2.0 * i / dim)) for i in range(dim // 2)], dtype=np.float32)
    if orig > 0:
        corr = lambda rot: dim * math.log(orig / (rot * 2.0 * math.pi)) / (2.0 * math.log(base))
        low = max(int(math.floor(corr(fast))), 0)
        high = min(int(math.ceil(corr(slow))), dim - 1)
        span = max(float(high - low), 1e-3)
        for i in range(dim // 2):
            ramp = min(max((i - low) / span, 0.0), 1.0)
            smooth = 1.0 - ramp
            freqs[i] = freqs[i] / factor * (1.0 - smooth) + freqs[i] * smooth
    pos = np.arange(seqlen, dtype=np.float32)[:, None]
    ang = pos * freqs[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, rope_dim: int, inverse: bool = False) -> np.ndarray:
    out = x.copy()
    tail = out[..., -rope_dim:]
    re = tail[..., 0::2].copy()
    im = tail[..., 1::2].copy()
    if inverse:
        tail[..., 0::2] = bf16r(re * cos + im * sin)
        tail[..., 1::2] = bf16r(im * cos - re * sin)
    else:
        tail[..., 0::2] = bf16r(re * cos - im * sin)
        tail[..., 1::2] = bf16r(re * sin + im * cos)
    return out


def hc_mixes(h: np.ndarray, fn: np.ndarray, scale: np.ndarray, base: np.ndarray,
             hc: int, iters: int, neps: float, heps: float):
    flat = h.reshape(-1).astype(np.float32)
    rsq = 1.0 / math.sqrt(float(np.mean(flat.astype(np.float64) ** 2)) + neps)
    mix = mm_safe(fn, flat) * rsq
    pre = 1.0 / (1.0 + np.exp(-(mix[:hc] * scale[0] + base[:hc]))) + heps
    post = 2.0 / (1.0 + np.exp(-(mix[hc:2 * hc] * scale[1] + base[hc:2 * hc])))
    c = (mix[2 * hc:] * scale[2] + base[2 * hc:]).reshape(hc, hc)
    c = np.exp(c - np.max(c, axis=1, keepdims=True))
    c = c / np.sum(c, axis=1, keepdims=True) + heps
    for it in range(iters):
        if it > 0:
            c = c / (np.sum(c, axis=1, keepdims=True) + heps)
        c = c / (np.sum(c, axis=0, keepdims=True) + heps)
    return pre.astype(np.float32), post.astype(np.float32), c.astype(np.float32)


def swiglu(g: np.ndarray, u: np.ndarray, w: float, limit: float) -> np.ndarray:
    g = np.minimum(g, limit)
    u = np.clip(u, -limit, limit)
    silu = g / (1.0 + np.exp(-g))
    return bf16r(silu * u * w)


def run_numpy_ref(sr: ShardReader, cfg: dict, tokens: list[int], n_layers: int):
    tc = cfg["text_config"]
    D, INTER, HEADS, HD, ROPE = tc["hidden_size"], tc["moe_intermediate_size"], tc["num_attention_heads"], tc["head_dim"], tc["qk_rope_head_dim"]
    O_GROUPS, O_RANK = tc["o_groups"], tc["o_lora_rank"]
    E, K, HC = tc["n_routed_experts"], tc["num_experts_per_tok"], tc["hc_mult"]
    EPS, HC_EPS, SINK_IT = tc["rms_norm_eps"], tc["hc_eps"], tc["hc_sinkhorn_iters"]
    LIMIT, RSCALE = tc["swiglu_limit"], tc["routed_scaling_factor"]
    WIN = tc["sliding_window"]
    IH, IDIM, ITOP = tc["index_n_heads"], tc["index_head_dim"], tc["index_topk"]
    RATIOS = tc["compress_ratios"][:n_layers]
    KV_SRC = set(tc["kv_source_layer_ids"])
    IDX_SRC = set(tc["index_source_layer_ids"])

    rs = tc["rope_scaling"]
    cos_p, sin_p = precompute_rope(ROPE, 64, 0.0, tc["rope_theta"], 1.0, 0.0, 0.0)
    cos_c, sin_c = precompute_rope(ROPE, 64, rs["original_max_position_embeddings"],
                                   tc["compress_rope_theta"], rs["factor"], rs["beta_fast"], rs["beta_slow"])

    win_kv = [np.zeros((WIN, HD), dtype=np.float32) for _ in range(n_layers)]
    comp_state_kv = {il: np.zeros((RATIOS[il], HD), dtype=np.float32) for il in range(n_layers) if RATIOS[il] > 1 and il in KV_SRC}
    comp_state_sc = {il: np.full((RATIOS[il], HD), -np.inf, dtype=np.float32) for il in range(n_layers) if RATIOS[il] > 1 and il in KV_SRC}
    comp_kv = {il: np.zeros((64, HD), dtype=np.float32) for il in range(n_layers) if il in KV_SRC}
    idx_k = {il: np.zeros((64, IDIM), dtype=np.float32) for il in range(n_layers) if il in KV_SRC}

    all_h = []
    all_pre = []
    for pos, tok in enumerate(tokens):
        e_row = sr.embed_row(tok, D)
        h = np.tile(e_row[None, :], (HC, 1)).astype(np.float32)
        pre_mix = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        for il in range(n_layers):
            b = f"layers.{il}."
            ratio = RATIOS[il]
            cos_t, sin_t = (cos_c, sin_c) if ratio > 0 else (cos_p, sin_p)

            # Attention mHC + norm
            pre_attn, post_a, comb_a = hc_mixes(
                h, sr.f32(b + "hc_attn_fn"), sr.f32(b + "hc_attn_scale"), sr.f32(b + "hc_attn_base"),
                HC, SINK_IT, EPS, HC_EPS,
            )
            x_a = bf16r(np.sum(pre_mix[:, None] * h, axis=0))
            xn = rms_norm(x_a, sr.f32(b + "attn_norm.weight"), EPS)

            # Q, KV
            qr = rms_norm(sr.linear_fp8_or_bf16(b + "attn.wq_a", xn), sr.f32(b + "attn.q_norm.weight"), EPS)
            q = sr.linear_fp8_or_bf16(b + "attn.wq_b", qr).reshape(HEADS, HD)
            q = apply_rope(q, cos_t[pos], sin_t[pos], ROPE, inverse=False)

            kv = rms_norm(sr.linear_fp8_or_bf16(b + "attn.wkv", xn), sr.f32(b + "attn.kv_norm.weight"), EPS)
            kv = apply_rope(kv, cos_t[pos], sin_t[pos], ROPE, inverse=False)
            kv = act_quant_fp8(kv)
            win_kv[il][pos % WIN] = kv

            nwin = min(WIN, pos + 1)
            kv_list = [win_kv[il][:nwin]]

            if ratio > 0:
                comp_len = (pos + 1) // ratio
                lat_row = pos // ratio
                have_lat = False
                if il in KV_SRC:
                    ck = sr.linear_fp8_or_bf16(b + "attn.compressor.wkv", xn, round_out=(ratio == 1))
                    if ratio == 1:
                        comp_kv[il][lat_row] = rms_norm(ck, sr.f32(b + "attn.compressor.norm.weight"), EPS)
                        have_lat = True
                    else:
                        cg = sr.linear_fp8_or_bf16(b + "attn.compressor.wgate", xn, round_out=False)
                        sl = pos % ratio
                        comp_state_kv[il][sl] = ck
                        comp_state_sc[il][sl] = cg
                        if (pos + 1) % ratio == 0:
                            mx = np.max(comp_state_sc[il], axis=0, keepdims=True)
                            ex = np.exp(comp_state_sc[il] - mx)
                            pooled = bf16r(np.sum(comp_state_kv[il] * (ex / np.sum(ex, axis=0, keepdims=True)), axis=0))
                            comp_kv[il][lat_row] = rms_norm(pooled, sr.f32(b + "attn.compressor.norm.weight"), EPS)
                            have_lat = True

                lat_pos = pos + 1 - ratio
                if il in IDX_SRC:
                    if have_lat:
                        k_raw = sr.linear_fp8_or_bf16(b + "attn.indexer.wk", comp_kv[il][lat_row], round_out=True)
                        k_n = rms_norm(k_raw, sr.f32(b + "attn.indexer.k_norm.weight"), EPS)
                        k_n = apply_rope(k_n, cos_c[lat_pos], sin_c[lat_pos], ROPE, inverse=False)
                        idx_k[il][lat_row] = act_quant_fp4(k_n, 32, False)
                    iq = sr.linear_fp8_or_bf16(b + "attn.indexer.wq_b", qr).reshape(IH, IDIM)
                    iq = apply_rope(iq, cos_c[pos], sin_c[pos], ROPE, inverse=False)
                    iq = act_quant_fp4(iq, 32, False)
                    iw = sr.linear_fp8_or_bf16(b + "attn.indexer.weights_proj", xn)
                    iw = bf16r(iw * float((1.0 / math.sqrt(IDIM)) * (1.0 / math.sqrt(IH))))
                    # For pos < 4 and index_topk=512, all comp_len <= 512 are picked!
                    assert comp_len <= ITOP
                if have_lat:
                    lat = apply_rope(comp_kv[il][lat_row], cos_c[lat_pos], sin_c[lat_pos], ROPE, inverse=False)
                    comp_kv[il][lat_row] = act_quant_fp4(lat, 16, True)
                if comp_len > 0:
                    owner = max(s for s in KV_SRC if s <= il)
                    kv_list.append(comp_kv[owner][:comp_len])

            # DSA sparse attention with sinks (matches STBLarge attn_mqa.cu: bf16r(exp(s - max_t s)))
            kv_all = np.concatenate(kv_list, axis=0)  # [M, HD]
            sinks = sr.f32(b + "attn.attn_sink")  # [HEADS]
            scores = mm_safe(q, kv_all.T) * (1.0 / math.sqrt(HD))  # [HEADS, M]
            mx = np.max(scores, axis=1, keepdims=True)
            ex = np.exp(scores - mx)
            pr = bf16r(ex)
            denom = np.sum(ex, axis=1, keepdims=True) + np.exp(sinks[:, None] - mx)
            o = bf16r(mm_safe(pr, kv_all) / denom)  # [HEADS, HD]
            o = apply_rope(o, cos_t[pos], sin_t[pos], ROPE, inverse=True)

            # Grouped wo_a (8 groups of 4096 -> 1024)
            o_q = act_quant_fp8(o.reshape(-1)).reshape(O_GROUPS, (HEADS * HD) // O_GROUPS)
            wa_buf, _, wa_sh = sr.raw(b + "attn.wo_a.weight")
            ws_buf, _, ws_sh = sr.raw(b + "attn.wo_a.scale")
            wa_u8 = np.frombuffer(wa_buf, dtype=np.uint8).reshape(wa_sh)
            ws_u8 = np.frombuffer(ws_buf, dtype=np.uint8).reshape(ws_sh)
            wa_f32 = (E4M3_LUT[wa_u8] * np.repeat(np.repeat(E8M0_LUT[ws_u8], 32, axis=0), 32, axis=1)).reshape(
                O_GROUPS, O_RANK, (HEADS * HD) // O_GROUPS
            )
            low = bf16r(np.einsum("gd,grd->gr", o_q.astype(np.float64), wa_f32.astype(np.float64), optimize=False).astype(np.float32)).reshape(-1)
            sub_a = sr.linear_fp8_or_bf16(b + "attn.wo_b", low, round_out=True)

            # Attention hc_post (comb[k, j] * h[k], matching stbl/ops/hc_mhc.cu k_hc_post & model.py dim=2)
            res = bf16r(post_a[:, None] * sub_a[None, :] + mm_safe(comb_a.T, h))

            # FFN mHC + norm
            pre_ffn, post_f, comb_f = hc_mixes(
                res, sr.f32(b + "hc_ffn_fn"), sr.f32(b + "hc_ffn_scale"), sr.f32(b + "hc_ffn_base"),
                HC, SINK_IT, EPS, HC_EPS,
            )
            x_f = bf16r(np.sum(pre_attn[:, None] * res, axis=0))
            xn_f = rms_norm(x_f, sr.f32(b + "ffn_norm.weight"), EPS)

            # Router (sqrt(softplus) + bias top-6)
            rlog = sr.linear_fp8_or_bf16(b + "ffn.gate", xn_f, round_out=False)
            rsc = np.sqrt(np.where(rlog > 20.0, rlog, np.log1p(np.exp(np.minimum(rlog, 20.0))))).astype(np.float32)
            gbias = sr.f32(b + "ffn.gate.bias")
            top_idx = np.argsort(-(rsc + gbias), kind="stable")[:K]
            rw = (rsc[top_idx] / (np.sum(rsc[top_idx]) + 1e-20)) * RSCALE

            # Routed MXFP4 experts + FP8 shared expert
            xq_f = act_quant_fp8(xn_f)
            acc = np.zeros(D, dtype=np.float32)
            for r_i, eid in enumerate(top_idx):
                ep = b + f"ffn.experts.{int(eid)}."
                eg = sr.linear_mxfp4(ep + "w1", xq_f)
                eu = sr.linear_mxfp4(ep + "w3", xq_f)
                em = act_quant_fp8(swiglu(eg, eu, float(rw[r_i]), LIMIT))
                acc += sr.linear_mxfp4(ep + "w2", em)
            sg = sr.linear_fp8_or_bf16(b + "ffn.shared_experts.w1", xn_f, round_out=True)
            su = sr.linear_fp8_or_bf16(b + "ffn.shared_experts.w3", xn_f, round_out=True)
            sm = swiglu(sg, su, 1.0, LIMIT)
            acc += sr.linear_fp8_or_bf16(b + "ffn.shared_experts.w2", sm, round_out=True)
            ffn_out = bf16r(acc)

            h = bf16r(post_f[:, None] * ffn_out[None, :] + mm_safe(comb_f.T, res))
            pre_mix = pre_ffn
            print(f"  [numpy ref] pos={pos} layer={il} top6={top_idx.tolist()} h_norm={float(np.linalg.norm(h)):.4f}")

        all_h.append(h)
        all_pre.append(pre_mix)
    return np.stack(all_h, axis=0), np.stack(all_pre, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to DeepSeek-V4.1-Flash-1214 checkpoint directory")
    ap.add_argument("--ds-cli", default=os.path.join(os.path.dirname(__file__), "build/ds_cli"))
    ap.add_argument("--spv-dir", default=os.path.join(os.path.dirname(__file__), "build/shaders"))
    ap.add_argument("--layers", type=int, default=3, help="Number of real landed layers to verify (1 or 3)")
    args = ap.parse_args()

    tokens = [0, 128, 1024, 42]
    shards = [
        "model-00002-of-00048.safetensors",
        "model-00003-of-00048.safetensors",
    ]
    if args.layers >= 2:
        shards.append("model-00004-of-00048.safetensors")
    if args.layers >= 3:
        shards.append("model-00005-of-00048.safetensors")

    shard_paths = [os.path.join(args.model, s) for s in shards]
    for p in shard_paths:
        assert os.path.isfile(p), f"Missing real shard: {p}"

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    probe_cfg = json.loads(json.dumps(cfg))
    tc = probe_cfg["text_config"]
    tc["num_hidden_layers"] = args.layers
    tc["compress_ratios"] = tc["compress_ratios"][:args.layers]
    tc["kv_source_layer_ids"] = [x for x in tc["kv_source_layer_ids"] if x < args.layers]
    tc["index_source_layer_ids"] = [x for x in tc["index_source_layer_ids"] if x < args.layers]
    tc["engram_layer_ids"] = []
    tc["candidate_source_layer_id"] = 20  # won't trigger at pos < 16384

    tmp = tempfile.mkdtemp(prefix="real_dsv41_parity_")
    try:
        with open(os.path.join(tmp, "config.json"), "w") as f:
            json.dump(probe_cfg, f, indent=2)

        wm = {}
        for s, p in zip(shards, shard_paths):
            os.symlink(p, os.path.join(tmp, s))
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            for k in hdr:
                if k != "__metadata__":
                    wm[k] = s
        with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": 0}, "weight_map": wm}, f)

        # 1. Run Borealis Vulkan DsEngine on REAL landed shards (both batch=1 and batch=4!)
        def run_vk(pb: int):
            dump_p = os.path.join(tmp, f"vk_state_pb{pb}.bin")
            cmd = [
                args.ds_cli, "--model", tmp, "--spv", args.spv_dir,
                "--tokens", ",".join(str(t) for t in tokens),
                "--max-tokens", "0", "--ctx", "64", "--headroom", "4.0",
                "--max-slots", "64", "--no-spec", "--prefill-batch", str(pb),
                "--dump-state", dump_p,
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            print(f"=== Vulkan ds_cli (REAL {args.layers} layers, batch={pb}, rc={r.returncode}) ===")
            print(r.stderr.strip())
            assert r.returncode == 0, f"ds_cli failed: {r.stderr}"
            raw = np.fromfile(dump_p, dtype=np.float32)
            D, HC = tc["hidden_size"], tc["hc_mult"]
            hs, ps = [], []
            if pb == 1:
                stride = HC * D + HC
                for i in range(len(tokens)):
                    chunk = raw[i * stride : (i + 1) * stride]
                    hs.append(chunk[:HC * D].reshape(HC, D))
                    ps.append(chunk[HC * D:])
                return np.stack(hs, axis=0), np.stack(ps, axis=0)
            else:
                n = len(tokens)
                h_arr = raw[: n * HC * D].reshape(n, HC, D)
                p_arr = raw[n * HC * D : n * HC * D + n * HC].reshape(n, HC)
                return h_arr, p_arr

        vk_h1, vk_p1 = run_vk(1)
        vk_h4, vk_p4 = run_vk(4)

        b_diff_h = float(np.max(np.abs(vk_h1 - vk_h4)))
        b_diff_p = float(np.max(np.abs(vk_p1 - vk_p4)))
        print(f"Vulkan batch=1 vs batch=4 on REAL weights: maxAbs(h)={b_diff_h:.3e}, maxAbs(pre)={b_diff_p:.3e}")
        assert b_diff_h == 0.0 and b_diff_p == 0.0, "Vulkan batch=1 vs batch=4 diverged!"

        # 2. Run independent NumPy reference on the EXACT SAME REAL shards!
        print(f"=== Running independent NumPy reference (official inference/model.py math, REAL {args.layers} layers) ===")
        sr = ShardReader(shard_paths)
        try:
            ref_h, ref_p = run_numpy_ref(sr, probe_cfg, tokens, args.layers)
        finally:
            sr.close()

        for i in range(len(tokens)):
            dh = np.abs(vk_h1[i] - ref_h[i])
            dp = np.abs(vk_p1[i] - ref_p[i])
            max_abs_h = float(np.max(dh))
            rmse_h = float(np.sqrt(np.mean(dh ** 2)))
            ref_rms = float(np.sqrt(np.mean(ref_h[i] ** 2)))
            rel_rmse = rmse_h / max(ref_rms, 1e-12)
            cos = float(np.dot(vk_h1[i].ravel(), ref_h[i].ravel()) /
                        (np.linalg.norm(vk_h1[i]) * np.linalg.norm(ref_h[i]) + 1e-12))
            max_abs_p = float(np.max(dp))
            print(f"  pos={i} tok={tokens[i]:4d} | h_cos={cos:.8f} relRMSE={rel_rmse:.3e} maxAbsH={max_abs_h:.3e} maxAbsPre={max_abs_p:.3e}")
            assert cos > 0.9995, f"pos={i} cosine similarity too low: {cos}"
            assert rel_rmse < 2.5e-2, f"pos={i} relRMSE too high: {rel_rmse}"
            assert max_abs_p < 5e-3, f"pos={i} pre_mix mismatch: {max_abs_p}"

        print(f"[PASS] REAL DeepSeek-V4.1-Flash-1214 ({args.layers} production layers, L0+L1+L2 w/ ratio=2 DSA) Borealis Vulkan vs independent NumPy ref VERIFIED!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
