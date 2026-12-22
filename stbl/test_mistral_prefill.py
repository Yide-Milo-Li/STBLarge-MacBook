# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""NemoChonk-Nano's exact prefill kernels on the GPU, no model loaded, each against the decode path's kernel, bit for bit:
- the sparse attention of 32 positions or more (stbl_ml5_attn_mh, models/mistral_large5/kernels_ml5_pf.cu: 4 heads a block
  sharing the rows) against one call a position (k_attn, decoding's kernel), before and past 2048 positions;
- the indexer's scores and selection of 32 positions or more (stbl_ml5_idx_score_t: tiles of keys x positions) against one call a
  position, the scores (and the cells left unwritten) and the selected rows;
- the routed experts' products on the tensor cores (stbl_ml5_xtc_limbs + stbl_ml5_xtc, models/mistral_large5/kernels_ml5_xtc.cu)
  against stbl_ml5_xpf (each output the decode path's fma chain and butterfly), on MXFP8 inputs, with blocks that take the
  fallback chain (tiny values, zeros, an infinity) and expert groups of every width;
- the MTP draft head's prefill (mtp.cu cache_rows): wk | wv's rows of the merged wq / wk / wv (the MXFP8 codes and exponents, and
  a BF16 form) by the prefill's products (stbl_ml5_mx_gemm_pf / stbl_ml5_gemm_pf on the rows alone, many columns) against the
  decode path's on the whole matrix (stbl_ml5_mx_gemv / stbl_gemv_bf16_n, 8 columns a call), those rows of its outputs.
usage: test_mistral_prefill.py   (about a minute, under 2 GB of GPU memory)"""
import ctypes
import os

import torch

lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstbl.so"))
P, I = ctypes.c_void_p, ctypes.c_int
dev = "cuda"
bad = 0
torch.manual_seed(0)
TOPK, H, QKV = 2048, 16, 16 * 256 + 512


class XArgs(ctypes.Structure):  # Ml5XpfArgs (models/mistral_large5/kernels.h)
    _fields_ = [("w", P * 64), ("s", P * 64), ("q0", I * 64), ("cnt", I * 64), ("x", P), ("xrow", P), ("ldx", I), ("y", P), ("ldy", I)]


lib.stbl_ml5_attn.argtypes = [P, P, I, P, P, P, I, I, P]
lib.stbl_ml5_idx_select_at.argtypes = [P, P, P, P, P, P, I, I, I, I, P]
lib.stbl_ml5_xpf.argtypes = [ctypes.POINTER(XArgs), I, I, I, I, P]
lib.stbl_ml5_xtc_limbs.argtypes = [P, P, P, P, I, I, I, P, P]
lib.stbl_ml5_xtc.argtypes = [ctypes.POINTER(XArgs), I, I, I, I, P, P, I, P]
lib.stbl_ml5_mx_gemv.argtypes = [P, P, P, P, I, I, I, P]
lib.stbl_ml5_mx_gemm_pf.argtypes = [P, P, P, P, I, I, I, I, I, P]
lib.stbl_gemv_bf16_n.argtypes = [P, P, P, ctypes.c_size_t, I, I, I, I, I, P]
lib.stbl_ml5_gemm_pf.argtypes = [P, P, P, I, I, I, I, I, P]


def p(t, off=0):
    return P(t.data_ptr() + off * t.element_size())


def bits(t):
    return t.contiguous().view(torch.int32)


def check(name, a, b):
    global bad
    nd = (bits(a) != bits(b)).sum().item()
    print(f"{name}: {'ok' if nd == 0 else f'FAIL, {nd} values differ'}")
    bad += nd != 0


def e4m3(x):
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()


def mxfp8(x):  # the model's MXFP8 quantization of an input (values only): blocks of 32, a power-of-two scale
    b = x.reshape(-1, 32)
    am = (b.abs().amax(1, keepdim=True) / 448).view(torch.int32)
    e = ((am >> 23) & 0xFF) + ((am & 0x7FFFFF) != 0).int()
    sc = torch.pow(2.0, (e - 127).float())
    return (e4m3(b / sc) * sc).reshape(x.shape)


def attn():
    ctx = 4200
    kv = (torch.randn(ctx, 512, device=dev) * 0.7).bfloat16().view(torch.int16)
    for pos0, n in ((0, 64), (1990, 96), (3000, 40)):
        q = (torch.randn(n, QKV, device=dev) * 1.5).bfloat16().float()
        sel = torch.zeros(n, TOPK, dtype=torch.int32, device=dev)
        for j in range(n):
            if pos0 + j + 1 > TOPK:
                sel[j] = torch.randperm(pos0 + j + 1, device=dev)[:TOPK].sort().values.int()
        a = torch.full((n, H * 256), float("nan"), device=dev)
        b = a.clone()
        dv = torch.tensor([pos0, 0, 0, 0], dtype=torch.int32, device=dev)
        lib.stbl_ml5_attn(p(a), p(q), QKV, p(kv), p(sel), p(dv), TOPK, n, None)
        for j in range(n):
            dj = torch.tensor([pos0 + j, 0, 0, 0], dtype=torch.int32, device=dev)
            lib.stbl_ml5_attn(p(b, j * H * 256), p(q, j * QKV), QKV, p(kv), p(sel, j * TOPK), p(dj), TOPK, 1, None)
        torch.cuda.synchronize()
        check(f"attention, positions {pos0} .. {pos0 + n - 1}: {n} at once vs one at a time", a, b)


def indexer():
    ctx = 5000
    ik = torch.zeros(ctx, 132, device=dev)
    ik[:, :128] = e4m3(torch.randn(ctx, 128, device=dev) * 100)
    ik[:, 128] = 2.0 ** torch.randint(-12, -4, (ctx,), device=dev).float()
    for pos0, n, j0 in ((0, 70, 0), (1950, 128, 5), (4000, 33, 2)):
        iqq = e4m3(torch.randn(n + j0, 4, 128, device=dev) * 80)
        wq = torch.randn(n + j0, 4, device=dev) * 0.01
        dv = torch.tensor([pos0, 0, 0, 0], dtype=torch.int32, device=dev)
        sa = torch.full((n, ctx), float("nan"), device=dev)
        sb = sa.clone()
        la = torch.full((n, TOPK), -1, dtype=torch.int32, device=dev)
        lb = la.clone()
        # (rows j0 .. of iqq and wq: the positions dv[0] + j0 + j)
        lib.stbl_ml5_idx_select_at(p(la), p(sa), p(ik), p(iqq, j0 * 512), p(wq, j0 * 4), p(dv), j0, TOPK, ctx, n, None)
        for j in range(n):
            lib.stbl_ml5_idx_select_at(p(lb, j * TOPK), p(sb, j * ctx), p(ik), p(iqq, (j0 + j) * 512), p(wq, (j0 + j) * 4), p(dv),
                                       j0 + j, TOPK, ctx, 1, None)
        torch.cuda.synchronize()
        check(f"indexer scores, positions {pos0 + j0} .. {pos0 + j0 + n - 1}", sa, sb)
        check(f"indexer selection, positions {pos0 + j0} .. {pos0 + j0 + n - 1}", la, lb)


def experts():
    for rows, k, ne, per, odd in ((4096, 768, 6, 90, False), (768, 4096, 6, 90, False), (4096, 768, 5, 37, True),
                                  (768, 4096, 7, 61, True), (768, 4096, 12, 3, False)):
        cnts = [max(1, per + int(torch.randint(-per // 2, per // 2 + 1, (1,)))) for _ in range(ne)]
        q = sum(cnts)
        npos = q // 3 + 1
        x = torch.randn(npos, k, device=dev) * torch.exp(torch.randn(npos, 1, device=dev))
        if odd:  # blocks that take the chain: tiny values, a zero block, an infinity
            x[:, ::7] *= 1e-30
            x[0, :32] = 0
            x[1, 40] = float("inf")
        xq = mxfp8(x).contiguous()
        if odd:
            xq[1, 40] = float("inf")  # (the quantization above makes its block NaN)
        xrow = torch.randint(0, npos, (q,), device=dev, dtype=torch.int32)
        a = XArgs()
        ws = []
        for g in range(ne):
            codes = torch.randint(0, 256, (rows * k // 2,), device=dev, dtype=torch.uint8)
            scales = torch.randint(115, 128, (rows * k // 32,), device=dev, dtype=torch.uint8)
            ws.append(torch.cat([codes, scales]))
            a.w[g], a.s[g] = ws[g].data_ptr(), ws[g].data_ptr() + rows * k // 2
            a.q0[g], a.cnt[g] = sum(cnts[:g]), cnts[g]
        a.x, a.xrow, a.ldx, a.ldy = xq.data_ptr(), xrow.data_ptr(), k, rows
        y0 = torch.full((q, rows), float("nan"), device=dev)
        y1 = y0.clone()
        a.y = y0.data_ptr()
        lib.stbl_ml5_xpf(ctypes.byref(a), ne, max(cnts), rows, k, None)
        L = torch.zeros(q * 3 * k, dtype=torch.int8, device=dev)
        th = torch.zeros(q * (k // 32), device=dev)
        fl = torch.zeros(1, dtype=torch.int64, device=dev)
        a.y = y1.data_ptr()
        lib.stbl_ml5_xtc_limbs(p(L), p(th), p(xq), p(xrow), k, k, q, p(fl), None)
        lib.stbl_ml5_xtc(ctypes.byref(a), ne, max(cnts), rows, k, p(L), p(th), 0, None)
        torch.cuda.synchronize()
        check(f"experts {rows} x {k}, {ne} experts, {q} pairs ({fl.item()} blocks on the chain): tensor cores vs stbl_ml5_xpf", y0, y1)


def mtp_rows():
    rows, k, r0, kv = QKV, 3072, 16 * 256, 512
    for n in (300, 37, 5):
        x = mxfp8(torch.randn(n, k, device=dev) * torch.exp(torch.randn(n, 1, device=dev))).contiguous()
        codes = torch.randint(0, 256, (rows, k), device=dev, dtype=torch.uint8)
        codes[(codes & 0x7F) == 0x7F] = 0  # (no NaN codes)
        exps = torch.randint(115, 128, (rows, k // 32), device=dev, dtype=torch.uint8)
        w16 = (torch.randn(rows, k, device=dev) * 0.02).bfloat16()
        for name, full, part in (
                ("MXFP8", lambda y, c: lib.stbl_ml5_mx_gemv(p(y, c * rows), p(codes), p(exps), p(x, c * k), rows, k, min(8, n - c), None),
                 lambda y: lib.stbl_ml5_mx_gemm_pf(p(y), p(codes, r0 * k), p(exps, r0 * k // 32), p(x), k, kv, kv, k, n, None)),
                ("BF16", lambda y, c: lib.stbl_gemv_bf16_n(p(y, c * rows), p(w16), p(x, c * k), k, rows, k, 1, 0, min(8, n - c), None),
                 lambda y: lib.stbl_ml5_gemm_pf(p(y), p(w16, r0 * k), p(x), k, kv, kv, k, n, None))):
            y0 = torch.full((n, rows), float("nan"), device=dev)
            y1 = torch.full((n, kv), float("nan"), device=dev)
            for c in range(0, n, 8):
                full(y0, c)
            part(y1)
            torch.cuda.synchronize()
            check(f"MTP prefill k | v rows, {name}, {n} positions: rows {r0}.. alone vs the whole matrix's decode products",
                  y0[:, r0:r0 + kv].contiguous(), y1)


attn()
indexer()
experts()
mtp_rows()
print("all passed" if not bad else f"{bad} FAILED")
raise SystemExit(1 if bad else 0)
