# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
# Derived from Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca, Copyright contributors to the vLLM project),
# Apache License 2.0: MistralLarge5ForCausalLM's arithmetic, rewritten in PyTorch and changed here;
# this file is distributed under AGPL-3.0 with the rest of the repository.
"""Reference forward of NemoChonk-Nano-95B-A7B-Preview (mistralai/NemoChonk-Nano-95B-A7B-Preview @ 734979e), text only.

The arithmetic is that of Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca, the class
MistralLarge5ForCausalLM in vllm/models/mistral/mistral_large5/nvidia/), written out in PyTorch with its rounding points; the
fork itself is not imported (it needs about 60 GB of GPU memory and its kernels target SM90 / SM100). Each step below names the
fork's file and line it follows (ML5 = vllm/models/mistral/mistral_large5/nvidia/).

  - blocks: hybrid_layer_pattern, M = GDP mixer, * = sparse MQA mixer, '-' / 'E' = dense / MoE FFN of the mixer before it
    (vllm/models/mistral/common/layer_pattern.py:9-41); a block's MoE tensors sit on its mixer's sublayer index, a dense FFN's on
    its own;
  - three bf16 residual streams: reads sum bf16(sigmoid(rho_s)) * S_s in fp32 (s = 0, 1, 2), then the RMSNorm in fp32 with one
    bf16 rounding; writes S = bf16(u * 2 sigmoid(w) + S * (1 - 0.1 sigmoid(-k))) in fp32 (the fused CUDA kernel,
    ML5/wide_residual.py:115-237); a MoE block's router and latent input read the streams before the mixer writes
    (shortcut_moe_pos1, ML5/model.py:415-445);
  - trunk weights with a qscale_weight (sparse attention wq/wk/wv/wo, indexer wq_b, dense FFN and shared expert w1/w2) are the
    stored BF16 values rounded to e4m3 by their power-of-two scale per 1x32 block (ML5/model.py:152-181), and their input
    activations are MXFP8-quantized per 32 (ML5/wide_residual.py:84-112: W8A8, the Blackwell form); the GDP mixer, the router,
    the latent projections, indexer wk / weights_proj and the output head stay BF16 (ML5/fp8_scales.py:42-115);
  - routed experts: MXFP4 codes (even element in the low nibble) with E8M0 scales per 32, W4A8 (the latent and the activation
    MXFP8-quantized), act(x) = relu(16 tanh(x / 16))^2, the routing weights after the second GEMM (ML5/moe.py,
    ML5/flashinfer_cutedsl_mxfp4_moe.py:205-339);
  - GDP: causal depthwise conv (width 4, SiLU), g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b), each token decays
    the fp32 state once then applies three delta-rule steps with L2-normed k, the output read with the L2-normed q scaled by
    128^-1/2, then the gated RMSNorm per 64 and wo (ML5/gdp.py; fused_recurrent.py:121-149);
  - sparse MQA: no position encoding, scale 1/16, keys and values through the fp8 cache (a power-of-two scale per 128,
    ML5/sparse_mqa_fp8_cache.py:47-66), the 2048 positions the DSA indexer scores highest (all of them up to 2048)
    (ML5/indexer.py:570-704);
  - logits: bf16 h times the bf16 output head, fp32 accumulation and output (logits_processor.py:146-176).
Where the fork's production kernels (FlashInfer, DeepGEMM, cuDNN) round inside, unseen from the clone, this follows the fork's
own torch / Triton reference forms; their order of summation is not reproduced.

usage: run_ref_nemochonk.py OUT.pt [--ckpt DIR] [--prompt TEXT] [--tokens N] [--stepwise] [--effort low|high|max] [--mtp]
                            [--mtp-inductor] [--force IDS]
  OUT.pt: {"prompt_ids", "ids", "logits"} as scripts/compare.py reads it (greedy decoding; logits [tokens][vocab] fp32).
  --stepwise: the prompt fed one token at a time (the decode form) instead of in one forward: the reference's own spread.
  --mtp: after each step also the MTP head's 3 drafts from that position (MtpDrafter), added to OUT.pt as "mtp_drafts"
    [steps][3] (step i's for ids[i + 1 .. i + 3]), "mtp_match" [steps][3] (1 / 0, -1 past the generated tokens), "mtp_accept"
    [steps] (the drafts greedy verification keeps, -1 unknown), "mtp_top_ids" / "mtp_top_vals" [steps][3][8] (each draft's top
    8 logits, fp32). The head's norms as the fork serves this model by default (its vllm_c RMSNorm ops, no Inductor:
    rms_vllm); --mtp-inductor: as Inductor-compiled vLLM would round them (fp32 sums kept, one rounding).
  --force IDS: the generated tokens taken from IDS (a JSON list, or an .npz with "ids", e.g. an official dump) instead of the
    argmax, so that drafts and logits are compared on another run's sequence (teacher forcing).
The weights are read from the shards per sublayer as each forward needs them (the GPU keeps only the current sublayer's), so it
runs in about 6 GB of GPU memory (--mtp: about 2.5 GB more, the output head and the MTP layer's non-expert tensors kept).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

DEV = "cuda"
MTP_INDUCTOR = False  # --mtp-inductor: the MTP layer's norms and sums as Inductor-compiled vLLM rounds them (rms_vllm, MtpDrafter.layer)
BF = torch.bfloat16
F32 = torch.float32
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def bf(x):
    return x.to(BF)


class Ckpt:
    """The shards, opened once; get(name) -> the tensor on the GPU as stored."""

    def __init__(self, d):
        with open(os.path.join(d, "consolidated.safetensors.index.json")) as f:
            self.where = json.load(f)["weight_map"]
        self.files = {s: safe_open(os.path.join(d, s), framework="pt", device="cpu") for s in sorted(set(self.where.values()))}

    def has(self, name):
        return name in self.where

    def get(self, name):
        if name not in self.where:
            sys.exit(f"checkpoint: no tensor {name}")
        return self.files[self.where[name]].get_tensor(name).to(DEV)


# ---- quantization (bit-exact forms) ----

def ceil_pow2_exp(r):
    """The biased exponent e with 2^(e-127) = r rounded up to a power of two (r >= 0 fp32): exp + (mantissa != 0), clamped to
    [0, 254] (ML5/wide_residual.py:84-112)."""
    bits = r.contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return e.clamp(0, 254)


def mxfp8_qdq(x):
    """x [..., n] (n a multiple of 32) quantized per 32 to e4m3 with an E8M0 scale, returned dequantized in fp32 (exact)."""
    sh = x.shape
    y = x.float().reshape(*sh[:-1], sh[-1] // 32, 32)
    e = ceil_pow2_exp(y.abs().amax(-1, keepdim=True) / 448.0)
    q = torch.clamp(torch.ldexp(y, (127 - e).float()), -448.0, 448.0).to(torch.float8_e4m3fn).float()
    return torch.ldexp(q, (e - 127).float()).reshape(sh)


def ceil_pow2(r):
    """r rounded up to a power of two by its bits: (bits + 0x7FFFFF) & 0x7F800000 (0 stays 0) (sparse_mqa_fp8_cache.py:47-66)."""
    bits = r.contiguous().view(torch.int32)
    return ((bits + 0x7FFFFF) & 0x7F800000).view(F32)


def fp8_pow2_qdq(x, group):
    """fp8 with one power-of-two scale per `group` values (the KV cache's 128, the indexer's whole vector): (codes as fp32,
    scales [..., n/group])."""
    sh = x.shape
    y = x.float().reshape(*sh[:-1], sh[-1] // group, group)
    sc = ceil_pow2(y.abs().amax(-1, keepdim=True) / 448.0)
    inv = torch.where(sc == 0, torch.zeros_like(sc), 1.0 / sc)
    q = torch.clamp(y * inv, -448.0, 448.0).to(torch.float8_e4m3fn).float()
    return q.reshape(sh), sc.squeeze(-1)


def mx_weight(w, qscale):
    """A trunk weight served as MXFP8: the stored BF16 value / its scale rounded to e4m3, times the scale (fp32, exact)."""
    s = qscale.float()
    out, inn = w.shape
    sw = s.repeat_interleave(32, dim=1)[:, :inn]
    return torch.clamp(w.float() / sw, -448.0, 448.0).to(torch.float8_e4m3fn).float() * sw


def mxfp4_weight(codes, scales):
    """Routed expert weight [N][K] from its codes [N][K/2] (even element in the low nibble) and E8M0 scales [N][K/32]."""
    tab = torch.tensor(E2M1, device=codes.device)
    c = codes.to(torch.int64)
    v = torch.stack([tab[c & 0xF], tab[c >> 4]], dim=-1).reshape(codes.shape[0], -1)
    return torch.ldexp(v, (scales.to(torch.int32) - 127).float().repeat_interleave(32, dim=1))


# ---- linear maps ----

def lin_bf16(x, w):
    """bf16 x [T][in] times bf16 w [out][in]: fp32 accumulation, bf16 output (cuBLAS)."""
    return bf(x.float() @ w.float().t())


def lin_mx(x, w_eff):
    """W8A8 MXFP8: x quantized per 32, the e4m3 weight, fp32 accumulation, bf16 output."""
    return bf(mxfp8_qdq(x) @ w_eff.t())


def act_relu2(h):
    """relu(16 tanh(h / 16))^2 in fp32, one bf16 rounding (ML5/mlp.py:17-35)."""
    t = 16.0 * torch.tanh(h.float() / 16.0)
    return bf(torch.relu(t) ** 2)


def head_logits(h, W):
    """The output head: bf16 h [T][D] times the bf16 W [vocab][D], fp32 accumulation and output (logits_processor.py:146-176)."""
    return torch.cat([h.float() @ W[i:i + 32768].float().t() for i in range(0, W.shape[0], 32768)], dim=1)


def argmax_first(lg):
    """greedy_argmax (vllm/v1/worker/gpu/sample/greedy_argmax.py:38-49): NaN as -inf, ties to the first index."""
    return int(torch.argmax(lg.masked_fill(lg.isnan(), float("-inf"))))


# ---- norms ----

def rms_fused(mix, w, eps):
    """The fused read's RMSNorm: x = bf16(mix) in fp32, x rsqrt(sum x^2 / n + eps) w, one bf16 rounding."""
    x = bf(mix).float()
    var = (x * x).sum(-1, keepdim=True) / x.shape[-1]
    return bf(x * torch.rsqrt(var + eps) * w.float())


def rms_c(x, w, eps):
    """vLLM's RMSNorm module as the fork serves this model: VLLM_USE_BREAKABLE_CUDAGRAPH (on for it) turns compilation off, so
    the op runs as its vllm_c CUDA kernel (csrc/layernorm_kernels.cu rms_norm_kernel): x bf16, sum x^2 in fp32, out = bf16(x r w)
    with one rounding (x r w in fp32). fused_add_rms_norm's (residual given) is the same on bf16(x + residual), which it also
    returns as the new residual: callers round the sum first. The trunk's latent norm (routed_expert_norm) and the MTP head's:
    the fork's RMSNorm calls, recorded while it decodes, all take and give bf16 and match this form value for value."""
    xf = bf(x).float()
    return bf(xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + eps) * w.float())


def rms_vllm(x, w, eps):
    """The MTP head's norms: rms_c; --mtp-inductor: the Inductor form, the same single rounding but on an unrounded fp32 input
    (sums not rounded first)."""
    if not MTP_INDUCTOR:
        return rms_c(x, w, eps)
    xf = x.float()
    return bf(xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + eps) * w.float())


def layer_norm(x, w, b, eps):
    return bf(torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), eps))


# ---- wide residual ----

def wr_read(S, rho):
    """S [3][T][D] bf16; rho [3]: sum_s bf16(sigmoid(rho_s)) S_s in fp32, in stream order."""
    f = bf(torch.sigmoid(rho.float())).float()
    mix = torch.zeros(S.shape[1:], dtype=F32, device=S.device)
    for s in range(3):
        mix = torch.addcmul(mix, S[s].float(), f[s].expand_as(mix))
    return mix


def wr_write(S, omega, kappa, u):
    """S_s = bf16(fma(u, 2 sigmoid(omega_s), S_s * fma(sigmoid(-kappa_s), -0.1, 1))), u fp32."""
    wr = 2.0 * torch.sigmoid(omega.float())
    ret = torch.sigmoid(-kappa.float()) * -0.1 + 1.0
    return torch.stack([bf(u * wr[s] + S[s].float() * ret[s]) for s in range(3)])


# ---- the model ----

class Model:
    def __init__(self, d):
        self.ck = Ckpt(d)
        with open(os.path.join(d, "params.json")) as f:
            p = json.load(f)
        self.p = p
        self.D, self.eps = p["dim"], p["norm_eps"]
        pat = p["hybrid_layer_pattern"]
        if len(pat) != p["n_layers"]:
            sys.exit("params.json: hybrid_layer_pattern is not n_layers long")
        self.blocks = []  # (mixer kind, mixer sublayer, ffn kind, ffn sublayer)
        for s, ch in enumerate(pat):
            if ch in "M*":
                self.blocks.append([ch, s, None, None])
            elif ch in "-E":
                self.blocks[-1][2:] = [ch, s]
        g = p["gdp"]
        self.gH, self.gK, self.gV, self.gN = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
        self.aH, self.aD = p["n_heads"], p["head_dim"]
        ds = p["dsa"]
        self.topk, self.iH, self.iD = ds["topk"], ds["n_heads"], ds["head_dim"]
        moe = p["moe"]
        self.nexp, self.k, self.rscale = moe["num_experts"], moe["num_experts_per_tok"], moe["routed_scale"]
        self.keep_h = False   # forward: keep every position's final hidden state in self.h (the MTP drafter's input)
        self.h = None
        self.reset()

    def reset(self):
        n = len(self.blocks)
        self.conv = [None] * n   # GDP: the last 3 raw conv inputs [3][C] bf16
        self.S = [None] * n      # GDP: state [H][V][K] fp32
        self.kv = [[] for _ in range(n)]   # attention: per position (k [256] fp32 dequantized, v [256], index k codes, sK)

    def t(self, s, rest):
        return self.ck.get(f"layers.{s}.{rest}")

    # -- GDP mixer --
    def gdp(self, b, s, x):
        T, H, K, V, N = x.shape[0], self.gH, self.gK, self.gV, self.gN
        qr, kr, vr, z = (lin_bf16(x, self.t(s, f"attention.{n}.weight")) for n in ("wq", "wk", "wv", "wo_gate"))
        a = lin_bf16(x, self.t(s, "attention.w_decay.weight")).float()
        bb = lin_bf16(x, self.t(s, "attention.w_beta.weight")).float().reshape(T, H, N)
        raw = torch.cat([qr, kr, vr], dim=1)                                         # [T][C]
        cw = torch.cat([self.t(s, f"attention.{n}_conv1d.weight") for n in ("q", "k", "v")]).float()  # [C][4]
        hist = self.conv[b] if self.conv[b] is not None else torch.zeros(3, raw.shape[1], dtype=BF, device=DEV)
        seq = torch.cat([hist, raw])                                                 # [3 + T][C]
        c = torch.stack([(seq[i:i + 4].float().t() * cw).sum(-1) for i in range(T)])
        c = bf(torch.nn.functional.silu(c))
        self.conv[b] = seq[-3:].clone()
        q = c[:, :H * K].float().reshape(T, H, K)
        k = c[:, H * K:H * K + H * N * K].float().reshape(T, H, N, K)
        v = c[:, H * K + H * N * K:].float().reshape(T, H, N, V)
        A = self.t(s, "attention.decay.A_log").float()
        dtb = self.t(s, "attention.decay.dt_bias").float()
        g = -torch.exp(A) * torch.nn.functional.softplus(a + dtb)                    # [T][H]
        beta = torch.sigmoid(bb)                                                     # [T][H][N]
        S = self.S[b] if self.S[b] is not None else torch.zeros(H, V, K, dtype=F32, device=DEV)
        outs = []
        for t in range(T):
            S = S * torch.exp(g[t])[:, None, None]
            for i in range(N):
                kk = k[t, :, i]
                kk = kk / torch.sqrt((kk * kk).sum(-1, keepdim=True) + 1e-6)
                u = beta[t, :, i, None] * (v[t, :, i] - torch.einsum("hvk,hk->hv", S, kk))
                S = S + u[:, :, None] * kk[:, None, :]
            qq = q[t] / torch.sqrt((q[t] * q[t]).sum(-1, keepdim=True) + 1e-6) * K ** -0.5
            outs.append(torch.einsum("hvk,hk->hv", S, qq))
        self.S[b] = S
        o = bf(torch.stack(outs)).float()                                            # [T][H][V]
        xg = o * torch.nn.functional.silu(z.float().reshape(T, H, V))
        w = self.t(s, "attention.o_norm.weight").float().reshape(H, V)
        y = bf(xg * torch.rsqrt((xg * xg).mean(-1, keepdim=True) + self.eps) * w).reshape(T, H * V)
        return lin_bf16(y, self.t(s, "attention.wo.weight"))

    # -- sparse MQA mixer with its DSA indexer --
    def get(self, name):
        """A tensor by its checkpoint name (MtpDrafter replaces it with one that keeps the head's non-expert tensors)."""
        return self.ck.get(name)

    def mx(self, pre, name):
        return mx_weight(self.get(f"{pre}{name}.weight"), self.get(f"{pre}{name}.qscale_weight"))

    def attn(self, b, s, x):
        return self.sparse_mqa(f"layers.{s}.", x, self.kv[b], len(self.kv[b]))

    def sparse_mqa(self, pre, x, cache, pos0):
        """Rows at positions pos0 .. of the attention whose tensors are pre + "attention.*"; cache: per position (k, v, index key
        codes, its scale). Each row's entry is written at its position (over what an MTP draft step left there) before the row
        attends to the positions up to its own."""
        T, H, D = x.shape[0], self.aH, self.aD
        g = lambda n: self.get(pre + n)
        q = lin_mx(x, self.mx(pre, "attention.wq")).float().reshape(T, H, D)
        k = lin_mx(x, self.mx(pre, "attention.wk"))
        v = lin_mx(x, self.mx(pre, "attention.wv"))
        kc, ksc = fp8_pow2_qdq(k, 128)
        vc, vsc = fp8_pow2_qdq(v, 128)
        kd = (kc.reshape(T, -1, 128) * ksc[..., None]).reshape(T, D)
        vd = (vc.reshape(T, -1, 128) * vsc[..., None]).reshape(T, D)
        # indexer
        qin = layer_norm(x, g("attention.indexer.q_input_norm.weight"), g("attention.indexer.q_input_norm.bias"), 1e-6)
        iq = lin_mx(qin, self.mx(pre, "attention.indexer.wq_b")).reshape(T, self.iH, self.iD)
        ik = lin_bf16(x, g("attention.indexer.wk.weight"))
        iw = lin_bf16(x, g("attention.indexer.weights_proj.weight")).float()  # [T][4]
        ik = layer_norm(ik, g("attention.indexer.k_norm.weight"), g("attention.indexer.k_norm.bias"), 1e-6)
        ikq, isk = fp8_pow2_qdq(ik, self.iD)                                          # [T][128], [T][1]
        iqq, isq = fp8_pow2_qdq(iq, self.iD)                                          # [T][4][128], [T][4][1]
        isq = isq[..., 0]
        wq = iw * isq * (self.iD * self.iH) ** -0.5
        out = []
        for t in range(T):
            p = pos0 + t
            if p > len(cache):
                sys.exit(f"attention: position {p} past the cache's {len(cache)}")
            e = (kd[t], vd[t], ikq[t], isk[t, 0])
            if p == len(cache):
                cache.append(e)
            else:
                cache[p] = e
            n = p + 1
            K = torch.stack([c[0] for c in cache[:n]])
            Vv = torch.stack([c[1] for c in cache[:n]])
            if n > self.topk:
                IK = torch.stack([c[2] for c in cache[:n]])
                sk = torch.stack([c[3] for c in cache[:n]])
                sc = sk * (wq[t][:, None] * torch.relu(iqq[t] @ IK.t())).sum(0)
                sel = torch.topk(sc, self.topk).indices
                K, Vv = K[sel], Vv[sel]
            lg = (bf(q[t]).float() @ K.t()) / 16.0                                     # [H][n]
            p = torch.softmax(lg, dim=-1)
            out.append(bf(p @ Vv))
        o = torch.stack(out).reshape(T, H * D)
        return lin_mx(o, self.mx(pre, "attention.wo"))

    # -- FFNs --
    def dense(self, pre, x):
        """pre: the FFN's tensor prefix (layers.<s>.ffn.ffn., layers.<s>.shared_experts.)."""
        h = lin_mx(x, self.mx(pre, "w1"))
        return lin_mx(act_relu2(h), self.mx(pre, "w2"))

    def moe(self, pre, xsc, xf, latent_norm=None):
        """The MoE FFN whose tensors are pre + * (layers.<s>., mtp_layers.0.): shared(xf) + routed(xsc) in fp32 (both bf16).
        latent_norm: routed_expert_norm's form (the trunk's: rms_c, the vllm_c op)."""
        T = xsc.shape[0]
        g = lambda n: self.get(pre + n)
        logits = xsc.float() @ g("gate.weight").float().t()                         # fp32
        score = torch.sigmoid(logits)
        key = score + g("router_biases").float()
        ids = torch.topk(key, self.k, dim=-1).indices                                 # [T][k]
        sel = torch.gather(score, 1, ids)
        w = sel / sel.sum(-1, keepdim=True) * self.rscale
        zl = lin_bf16(xsc, g("routed_expert_down_proj.weight"))                     # [T][768]
        zq = mxfp8_qdq(zl)
        r = torch.zeros(T, zl.shape[1], dtype=F32, device=DEV)
        for t in range(T):
            for j in range(self.k):
                e = int(ids[t, j])
                w1 = mxfp4_weight(g(f"experts.{e}.w1.weight"), g(f"experts.{e}.w1.weight_scale"))
                w2 = mxfp4_weight(g(f"experts.{e}.w2.weight"), g(f"experts.{e}.w2.weight_scale"))
                h = zq[t] @ w1.t()
                a = act_relu2(h)
                y = mxfp8_qdq(a) @ w2.t()
                r[t] += w[t, j] * y
        r = (latent_norm or rms_c)(bf(r), g("routed_expert_norm.weight"), self.eps)
        routed = lin_bf16(r, g("routed_expert_up_proj.weight"))
        shared = self.dense(pre + "shared_experts.", xf)
        return shared.float() + routed.float()

    # -- forward of T new positions --
    @torch.no_grad()
    def forward(self, ids):
        E = self.ck.get("tok_embeddings.weight")
        x = E[torch.tensor(ids, device=DEV)]
        del E
        S = torch.stack([x, x, x])                                                   # [3][T][D] bf16
        for b, (mk, ms, fk, fs) in enumerate(self.blocks):
            xa = rms_fused(wr_read(S, self.t(ms, "attention_connection.reader.read_logit")), self.t(ms, "attention_norm.weight"), self.eps)
            if fk == "E":
                xsc = rms_fused(wr_read(S, self.t(ms, "shortcut_moe_reader.read_logit")), self.t(ms, "shortcut_moe_pre_norm.weight"), self.eps)
            m = self.gdp(b, ms, xa) if mk == "M" else self.attn(b, ms, xa)
            S = wr_write(S, self.t(ms, "attention_connection.writer.write_logit"),
                         self.t(ms, "attention_connection.writer.discount.retention_logit"), m.float())
            if fk is None:
                continue
            fs_t = fs if fk == "-" else ms
            xf = rms_fused(wr_read(S, self.t(fs_t, "ffn_connection.reader.read_logit")), self.t(fs_t, "ffn_norm.weight"), self.eps)
            f = self.dense(f"layers.{fs}.ffn.ffn.", xf).float() if fk == "-" else self.moe(f"layers.{ms}.", xsc, xf)
            S = wr_write(S, self.t(fs_t, "ffn_connection.writer.write_logit"),
                         self.t(fs_t, "ffn_connection.writer.discount.retention_logit"), f)
        # the readout and the final norm, row by row: every position's when the MTP drafter needs them (self.h [T][D] bf16, the
        # drafter's target hidden states: ML5/model.py:821-831 is the model's output, the output head's input)
        rows = S if self.keep_h else S[:, -1:]
        h = rms_fused(wr_read(rows, self.ck.get("wide_residual_readout.read_logit")), self.ck.get("norm.weight"), self.eps)
        self.h = h if self.keep_h else None
        return head_logits(h[-1:], self.ck.get("output.weight"))[0]


# ---- the MTP draft head (ML5/mtp.py: MistralLarge5MTP, driven by vLLM's MTPSpeculator) ----

class MtpDrafter:
    """The checkpoint's MTP head (params.json mtp: one layer, depth 3, norm_strategy megatron, MoE with the latent shortcut, its
    own DSA indexer), as Mistral's fork serves it with --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'.

    One row at position p, given the target's final hidden state h_p (the output head's input, ML5/model.py:821-831;
    vllm/v1/worker/gpu/spec_decode/utils.py:22-38) and the token at p + 1 (ML5/mtp.py:273-297):
        x   = mtp_linear([norm_e(embed(token)); norm_h(h_p)])            the embedding first (ML5/mtp.py:104-117, 288)
        a   = attention(input_layernorm(x))                              sparse MQA + its own indexer (ML5/mtp.py:172-179)
        s1  = a + x (fp32);  r = bf16(s1);  x_f = ffn_norm(s1)           post_attention_layernorm, fused add (ML5/mtp.py:180)
        x_sc = shortcut_moe_pre_norm(x)                                  the block input: shortcut_in (ML5/mtp.py:178, 185)
        f   = shared(x_f) + up(norm(routed(down(x_sc))))                 the trunk's MoE (ML5/mtp.py:188-189, ML5/moe.py:431-453)
        out = mtp_norm(f + r)                                            (ML5/mtp.py:293-294)
    out is both the draft's output-head input (the target's output head, fp32 logits, greedy argmax) and the next draft step's
    hidden state (target_dependent_ar/speculator.py:384-387, 666-676). The drafter's KV at position p is always the row of
    (h_p, the token at p + 1) once that token is known (the draft prefill, target_dependent_ar/speculator.py:442-522); a draft
    step k >= 1 writes a scratch row at position P + k (P the newest position) that the next rows overwrite.
    """

    def __init__(self, m, depth=3):
        self.m, self.depth = m, depth
        self.kv = []      # per position: as Model.kv's (sparse_mqa)
        self.keep = {}    # the head's non-expert tensors, read once from the shards
        self.W = None     # the output head (shared with the target: eagle/utils.py:117-150, ML5/mtp.py:360-366, 437-438)
        self.sl = None    # the embedding's slice reader (shared with the target)
        m_get = m.get
        def get(name):
            if name.startswith("mtp_") and ".experts." not in name:
                if name not in self.keep:
                    self.keep[name] = m_get(name)
                return self.keep[name]
            return m_get(name)
        m.get = get

    def reset(self):
        self.kv = []

    def embed(self, ids):
        if self.sl is None:
            ck = self.m.ck
            self.sl = ck.files[ck.where["tok_embeddings.weight"]].get_slice("tok_embeddings.weight")
        return torch.cat([self.sl[i:i + 1] for i in ids]).to(DEV)

    def head(self, out):
        if self.W is None:
            self.W = self.m.ck.get("output.weight")
        return head_logits(out, self.W)

    @torch.no_grad()
    def layer(self, pos0, ids, h):
        """Rows at positions pos0 .. pos0 + T - 1: ids [T] the token after each row's position, h [T][D] bf16 the hidden states.
        Writes the rows' KV and index keys at their positions; returns out [T][D] bf16."""
        m, eps, P = self.m, self.m.eps, "mtp_layers.0."
        g = m.get
        en = rms_vllm(self.embed(ids), g("mtp_norm_e.weight"), eps)                 # megatron norm strategy (ML5/mtp.py:226-233, 283-286)
        hn = rms_vllm(h, g("mtp_norm_h.weight"), eps)
        x = lin_mx(torch.cat([en, hn], dim=1), m.mx("", "mtp_linear"))              # 6144 -> 3072, MXFP8 W8A8
        xa = rms_vllm(x, g(P + "attention_norm.weight"), eps)                       # residual None: residual = x (ML5/mtp.py:172-174)
        a = m.sparse_mqa(P, xa, self.kv, pos0)
        s1 = a.float() + x.float()
        r = s1 if MTP_INDUCTOR else bf(s1)                                          # fused_add_rms_norm's residual: bf16(a + x)
        xf = rms_vllm(r, g(P + "ffn_norm.weight"), eps)                             # post_attention_layernorm (ML5/mtp.py:180)
        xsc = rms_vllm(x, g(P + "shortcut_moe_pre_norm.weight"), eps)
        f = m.moe(P, xsc, xf, latent_norm=rms_vllm)                                 # the latent norm too is an RMSNorm module
        if not MTP_INDUCTOR:
            f = bf(f)                                                               # ffn_out = routed_out + shared_out, bf16 (ML5/mtp.py:189)
            return rms_vllm(bf(f.float() + r.float()), g("mtp_norm.weight"), eps)   # norm(x, residual): fused add (ML5/mtp.py:293-294)
        return rms_vllm(f + r.float(), g("mtp_norm.weight"), eps)                   # Inductor: the sums stay fp32


    @torch.no_grad()
    def draft(self, pos0, ids, h):
        """The draft round after the target's rows at positions pos0 .. P (h [T][D], ids [T]: the token after each, the last
        one the token just sampled at P + 1): the rows into the drafter's cache (vLLM's draft prefill, the last row drafts),
        then depth - 1 serial steps (_run_multi_step_decode). Returns the drafts [depth] (for positions P + 2 ..) and their
        logits [depth][vocab] fp32."""
        out = self.layer(pos0, ids, h)[-1:]
        P = pos0 + len(ids) - 1
        drafts, logits = [], []
        for k in range(self.depth):
            lg = self.head(out)[0]
            d = argmax_first(lg)
            drafts.append(d)
            logits.append(lg)
            if k + 1 < self.depth:
                out = self.layer(P + 1 + k, [d], out)
        return drafts, torch.stack(logits)


def accept_stats(drafts, ids):
    """drafts [steps][depth]: step i's drafts for ids[i + 1 ..]. match [steps][depth]: 1 / 0, -1 past the generated tokens;
    accept [steps]: the drafts greedy verification keeps (the leading matches; rejection_sampler_utils.py:605-650, 756-771),
    -1 when a draft it would reach is past the generated tokens."""
    match, accept = [], []
    for i, ds in enumerate(drafts):
        row = [(1 if ds[k] == ids[i + 1 + k] else 0) if i + 1 + k < len(ids) else -1 for k in range(len(ds))]
        n = 0
        while n < len(row) and row[n] == 1:
            n += 1
        match.append(row)
        accept.append(n if n == len(row) or row[n] == 0 else -1)
    return match, accept


def encode(ckpt, prompt, effort):
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    tk = MistralTokenizer.from_file(os.path.join(ckpt, "tekken.json"))
    req = ChatCompletionRequest(messages=[{"role": "user", "content": prompt}], reasoning_effort=effort)
    return tk, tk.encode_chat_completion(req).tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--ckpt", default=os.path.expanduser("~/models/NemoChonk-Nano-95B-A7B-Preview"))
    ap.add_argument("--prompt", default="Write a short story about a lighthouse keeper who finds a message in a bottle from the future.")
    ap.add_argument("--prompt-ids", help="a JSON list of token ids in place of --prompt (the engine's own encoding)")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--effort", default="high", choices=["low", "high", "max"])
    ap.add_argument("--stepwise", action="store_true")
    ap.add_argument("--mtp", action="store_true", help="record the MTP head's drafts and their acceptance")
    ap.add_argument("--mtp-inductor", action="store_true", help="the MTP head's norms as Inductor-compiled vLLM rounds them")
    ap.add_argument("--force", help="the generated tokens from this file (JSON list, or .npz with ids) instead of the argmax")
    a = ap.parse_args()
    global MTP_INDUCTOR
    MTP_INDUCTOR = a.mtp_inductor
    forced = None
    if a.force:
        forced = [int(t) for t in (np.load(a.force)["ids"] if a.force.endswith(".npz") else json.load(open(a.force)))]
        a.tokens = min(a.tokens, len(forced))
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    if a.prompt_ids:
        prompt = json.loads(a.prompt_ids)
        tk = None
    else:
        tk, prompt = encode(a.ckpt, a.prompt, a.effort)
    m = Model(a.ckpt)
    mtp = MtpDrafter(m) if a.mtp else None
    m.keep_h = mtp is not None
    eos = 2
    if a.stepwise:
        hs = []
        for t in prompt:
            lg = m.forward([t])
            hs.append(m.h)
        hrows = torch.cat(hs) if mtp else None
    else:
        lg = m.forward(prompt)
        hrows = m.h
    p0 = 0  # the first position of hrows, the target rows the drafter has not taken yet
    ids, logits, drafts, tops = [], [], [], []
    for i in range(a.tokens):
        logits.append(lg.cpu())
        nxt = int(torch.argmax(lg)) if forced is None else forced[i]
        ids.append(nxt)
        if mtp:
            seq = prompt + ids
            ds, dl = mtp.draft(p0, seq[p0 + 1:p0 + 1 + hrows.shape[0]], hrows)
            drafts.append(ds)
            tv, ti = dl.topk(8, dim=-1)
            tops.append((ti.cpu(), tv.cpu()))
            print(f"{i}: {nxt}  mtp {ds}", file=sys.stderr, flush=True)
        else:
            print(f"{i}: {nxt}", file=sys.stderr, flush=True)
        if nxt == eos or i + 1 == a.tokens:
            break
        lg = m.forward([nxt])
        p0, hrows = len(prompt) + i, m.h
    out = {"prompt_ids": torch.tensor(prompt), "ids": torch.tensor(ids), "logits": torch.stack(logits)}
    if mtp:
        match, accept = accept_stats(drafts, ids)
        out.update({"mtp_drafts": torch.tensor(drafts), "mtp_match": torch.tensor(match), "mtp_accept": torch.tensor(accept),
                    "mtp_top_ids": torch.stack([t[0] for t in tops]), "mtp_top_vals": torch.stack([t[1] for t in tops])})
        known = [n for n in accept if n >= 0]
        if known:
            per = [sum(1 for r in match if r[k] == 1 and all(r[j] == 1 for j in range(k))) /
                   max(1, sum(1 for r in match if r[k] >= 0 and all(r[j] == 1 for j in range(k)))) for k in range(mtp.depth)]
            print(f"mtp: {len(known)} rounds, {sum(known) / len(known):.3f} drafts accepted a round (tokens a verify "
                  f"{1 + sum(known) / len(known):.3f}); draft k right given the ones before: "
                  + " ".join(f"{p:.3f}" for p in per), file=sys.stderr)
            # the rounds a speculative run makes: a round at step i, the next one after the tokens it gave (1 + accept[i])
            i, got = 0, []
            while i < len(accept) and accept[i] >= 0:
                got.append(1 + accept[i])
                i += 1 + accept[i]
            if got:
                print(f"mtp: as spec decoding rounds: {len(got)} verifies, {sum(got) / len(got):.3f} tokens a verify", file=sys.stderr)
    torch.save(out, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    if tk is not None:
        print(tk.decode(ids), file=sys.stderr)


if __name__ == "__main__":
    main()
