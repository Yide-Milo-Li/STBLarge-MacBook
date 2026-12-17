// STBL_PF_FAST=4 (core/pf_fast.cu pff_tc): Hy4-flash's layer-wise prefill front on the tensor cores, the first line of HyRecipe::pf_front
// (prefill.cu) and of its copy HyResRecipe::pf_front (res_copy_pf.cu). Not bit for bit the decode front (hy_attention_at per group of
// kMaxPos positions, attn_mla.cu); per position the same steps in the same order, over a segment of up to kHyTcSeg positions:
//   - as the decode front, with its kernels, per group of kMaxPos: the iHC mixes and pre_norm; the q_a / kv_a norms; RoPE of the
//     absorbed query's rope columns and of the latent row, the row as BF16 (stbl_hy_attn_rope); the indexer (hy_indexer: token keys,
//     pooled groups, group scores, top-k); post_proj_norm with the iHC post, the second mixes, ffn_hc's post, pre_norm into p.xn;
//   - other arithmetic, BF16 operands and FP32 accumulation (the terms of each sum the same but for the roundings named, added in
//     another order): linear_gate, q_a, kv_a, q_b and o_proj as GEMMs on the segment (hy_pff, STBL_PF_FAST=3's; the decode kernels
//     when it does not take one); q_absorb as one GEMM batched over the heads (q holds BF16 values; the absorbed query stays FP32);
//     the scores (the absorbed query rounded to BF16), the softmax with the sink and the weighted sum on BF16 MMAs (stbl_hy_tc_attn,
//     hy4_pftc.cu); the value up-projection as one GEMM batched over the heads (the latent sum rounded to BF16), times the gate as
//     k_attn_vup_gate does (stbl_hy_tc_gate);
//   - the segment's rows go into the cache after its attention (a position's keys at or past the segment's first position are read
//     from the segment's rows, as the decode kernels read a forward's own rows), not per group.
// Buffers: one process-owned scratch (pff_scratch) holding kHyTcSeg positions of every intermediate. W.picks / W.picked are left as
// the decode front leaves them (the last group's: the groups start at the sub-chunk's first row, kMaxPos apart; the draft head reads
// them). false (nothing queued): images in the sequence (their RoPE rows are made per group of kMaxPos), STBL_HY_SCOUT_Q4,
// STBL_HY_EAGER, no cuBLAS, another weight form or shape; the caller's front runs. Not a compile unit: stbl/prefill.cuh includes
// it inside the anonymous namespace, after models/hy_v4_flash/res_copy_pf.cu.

constexpr int kHyTcSeg = 128;  // positions a segment

bool hy_pf_front_tc(stbl_model *m, PfState &p, int il, int j0, int sn) {
#ifndef STBL_HAVE_CUBLAS
    return false;
#else
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    HyPf &f = s.pf;
    const HyCfg &h = s.c;
    HyLayer &W = s.layer[il];
    const size_t H = (size_t)c.hc * c.dim;
    const int D = c.dim, la = h.kv_rank + h.rope, QR = h.q_rank, NH = W.heads, qk = h.nope + h.rope, G = NH * h.vdim, QB = NH * qk;
    const int R = h.kv_rank, gng = h.group_topk - 1;
    auto form = [](const Linear &l) { return l.type == kHyWv12 ? 1 : l.type == DT_BF16 ? 2 : 0; };
    const HyMm *mx = g_hy_mm_on.load(std::memory_order_relaxed) ? hy_mm(m) : nullptr;
    // the most keys a position of this layer has, and stbl_hy_tc_attn's shape checks made before anything is queued
    const int nb = W.sparse ? std::max(h.dense_max, 4 * gng + 4) : h.window;
    const size_t ld = (size_t)(nb + 15) & ~(size_t)15;
    if (!g_pff.h || s.q4_now || s.eager || (mx && mx->on) || h.ratio != 4 || !form(W.gate) || !form(W.q_b) || !form(W.o) || !form(W.q_a) ||
        !form(W.kv_a) || W.kv_b.type != DT_BF16 || W.gate.k != D || W.gate.rows != G || W.q_a.k != D || W.q_a.rows != QR || W.kv_a.k != D ||
        W.kv_a.rows != la || W.q_b.k != QR || W.q_b.rows != QB || W.o.k != G || W.o.rows != D || NH % 32 || la % 16 || R % 128 || R > la ||
        nb < 1 || ld * sizeof(void *) > 48 * 1024 || (W.sparse && gng < 1))
        return false;
    // the scratch: kHyTcSeg positions of each buffer, 256-byte aligned
    const int S_ = kHyTcSeg;
    size_t at = 0;
    auto room = [&](size_t bytes) {
        const size_t o = at;
        at += (bytes + 255) & ~(size_t)255;
        return o;
    };
    const size_t oX = room((size_t)S_ * D * 4), oGv = room((size_t)S_ * G * 4), oQa = room((size_t)S_ * QR * 4), oQr = room((size_t)S_ * QR * 4);
    const size_t oKv = room((size_t)S_ * la * 4), oQ = room((size_t)S_ * QB * 4), oQ16 = room((size_t)S_ * QB * 2);
    const size_t oQab = room((size_t)S_ * NH * la * 4), oKvs = room((size_t)S_ * la * 2), oPk = room((size_t)S_ * std::max(gng, 1) * 4);
    const size_t oSc = room((size_t)S_ * NH * ld * 4), oP = room((size_t)S_ * NH * ld * 2), oOl = room((size_t)S_ * NH * R * 4);
    const size_t oOl16 = room((size_t)S_ * NH * R * 2), oVo = room((size_t)S_ * G * 4), oAo = room((size_t)S_ * G * 4);
    const size_t oUp = room((size_t)S_ * D * 4), slot = ((size_t)kMaxPos * c.hc * 4 + 255) & ~(size_t)255, oPp = room(S_ / kMaxPos * slot);
    uint8_t *base = (uint8_t *)pff_scratch(m, at);
    if (!base) return false;
    float *const X = (float *)(base + oX), *const Gv = (float *)(base + oGv), *const Qa = (float *)(base + oQa), *const Qr = (float *)(base + oQr);
    float *const Kv = (float *)(base + oKv), *const Q = (float *)(base + oQ), *const Qab = (float *)(base + oQab), *const Sc = (float *)(base + oSc);
    float *const Ol = (float *)(base + oOl), *const Vo = (float *)(base + oVo), *const AO = (float *)(base + oAo), *const UP = (float *)(base + oUp);
    uint16_t *const Q16 = (uint16_t *)(base + oQ16), *const Kvs = (uint16_t *)(base + oKvs), *const Pb = (uint16_t *)(base + oP);
    uint16_t *const Ol16 = (uint16_t *)(base + oOl16);
    int *const Pk = (int *)(base + oPk);
    uint8_t *const Pp = base + oPp;
    cudaStream_t st = m->st;
    auto prod = [&](const Linear &l, float *y, const float *x, int n) {
        if (hy_pff(m, l, y, x, n)) return;  // STBL_PF_FAST=3's GEMM (prefill.cu); else the decode path's product, kMaxPos columns a call
        const int fm = form(l);
        const uint16_t *esc = fm == 1 ? (const uint16_t *)((const uint8_t *)l.s + (size_t)l.rows * wv12::kRec) : nullptr;
        for (int g = 0; g < n; g += kMaxPos)
            if (!stbl_pf_xbatch_dense(fm, y + (size_t)g * l.rows, l.w, fm == 1 ? l.s : nullptr, esc, x + (size_t)g * l.k, l.k, l.rows, l.rows, l.k,
                                      std::min(kMaxPos, n - g), 1, st))
                throw std::runtime_error("STBL_PF_FAST=4: a shape or alignment the decode path's product does not cover");
    };
    auto gemm_heads = [&](cublasOperation_t ta, int mm, int nn, int kk, const void *a, int lda, long long sa, const void *b, int ldb, long long sb,
                          float *y, int ldy, long long sy) {  // NH products, BF16 operands, FP32 accumulation and output
        const float one = 1.f, zero = 0.f;
        cublasSetStream(g_pff.h, st);
        const cublasStatus_t rc = cublasGemmStridedBatchedEx(g_pff.h, ta, CUBLAS_OP_N, mm, nn, kk, &one, a, CUDA_R_16BF, lda, sa, b, CUDA_R_16BF, ldb,
                                                              sb, &zero, y, CUDA_R_32F, ldy, sy, NH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST=4: cuBLAS batched GEMM failed (status " + std::to_string((int)rc) + ")");
    };
    struct Keep {  // s.x / s.qr back as they were (hy_res_pf_front_xb's way)
        HyState &s;
        float *x, *qr;
        ~Keep() { s.x = x, s.qr = qr; }
    } keep{s, s.x, s.qr};
    const uint16_t *kvb = (const uint16_t *)W.kv_b.w;
    for (int r0 = 0; r0 < sn; r0 += S_) {
        const int rn = std::min(S_, sn - r0), pos = (int)m->pos + j0 + r0;
        auto groups = [&](auto &&fn) {
            for (int g = 0; g < rn; g += kMaxPos) fn(g, std::min(kMaxPos, rn - g), j0 + r0 + g);
        };
        groups([&](int g, int cnt, int j) {  // the mixes and pre_norm, the post kept
            float *Sg = f.S + j * H;
            hy_mixes(m, s.pre, s.post, Sg, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, cnt);
            hy_pre_norm(m, X + (size_t)g * D, m->t0, Sg, s.pre, W.in_norm, cnt);
            CK(cudaMemcpyAsync(Pp + g / kMaxPos * slot, s.post, (size_t)cnt * c.hc * 4, cudaMemcpyDeviceToDevice, st));
        });
        mark(m, T_ATTN);
        prod(W.gate, Gv, X, rn);
        prod(W.q_a, Qa, X, rn);
        prod(W.kv_a, Kv, X, rn);
        groups([&](int g, int cnt, int) {
            float *qa = Qa + (size_t)g * QR, *qr = Qr + (size_t)g * QR, *kv = Kv + (size_t)g * la;
            if (m->fuse & 1) {
                stbl_hy_rms_norm2(qr, QR, qa, QR, W.q_a_norm, QR, kv, la, kv, la, W.kv_a_norm, R, cnt, m->c.eps, st);
            } else {
                stbl_hy_rms_norm(qr, QR, qa, QR, W.q_a_norm, cnt, QR, m->c.eps, st);
                stbl_hy_rms_norm(kv, la, kv, la, W.kv_a_norm, cnt, R, m->c.eps, st);
            }
        });
        prod(W.q_b, Q, Qr, rn);
        // q_absorb: Qab[j][hd][c] = sum over d < nope of q[j][hd][d] kv_b[hd (nope + vdim) + d][c] (c < rank), then q_rot as it is
        stbl_pf_gather16(Q16, Q, nullptr, QB, QB, rn, st);
        gemm_heads(CUBLAS_OP_N, R, rn, h.nope, kvb, R, (long long)(h.nope + h.vdim) * R, Q16, QB, qk, Qab, NH * la, la);
        CK(cudaMemcpy2DAsync(Qab + R, (size_t)la * 4, Q + h.nope, (size_t)qk * 4, (size_t)h.rope * 4, (size_t)rn * NH, cudaMemcpyDeviceToDevice, st));
        const float *table = hy_table(m, W.sparse);
        groups([&](int g, int cnt, int) {  // RoPE; the rows as BF16 into Kvs
            stbl_hy_attn_rope(Qab + (size_t)g * NH * la, Kv + (size_t)g * la, Kvs + (size_t)g * la, table, nullptr, pos + g, cnt, NH, R, h.rope, st);
        });
        if (W.sparse) {
            groups([&](int g, int cnt, int) {  // the indexer, the picks kept
                s.x = X + (size_t)g * D, s.qr = Qr + (size_t)g * QR;
                hy_indexer(m, W, cnt, pos + g);
                if (pos + g + cnt - 1 >= h.dense_max)
                    CK(cudaMemcpyAsync(Pk + (size_t)g * gng, W.picks, (size_t)cnt * gng * 4, cudaMemcpyDeviceToDevice, st));
            });
            s.x = keep.x, s.qr = keep.qr;
        }
        int nmax = 0;  // the most keys a position of the segment has
        for (int j = 0; j < rn; j++) {
            const int q = pos + j;
            nmax = std::max(nmax, W.sparse ? (q < h.dense_max ? q + 1 : 4 * gng + (q - q / 4 * 4 + 1)) : q - std::max(0, q - h.window + 1) + 1);
        }
        const StblHyTcKeys K{W.kv, Kvs, Pk, W.sparse ? 0 : h.window, pos, la, W.sparse ? h.dense_max : 0, h.window, gng};
        if (nmax > (int)ld || !stbl_hy_tc_attn(Ol, Sc, Pb, ld, Qab, &K, W.sinks, rn, NH, R, 1.f / sqrtf((float)qk), nmax, st))
            throw std::runtime_error("STBL_PF_FAST=4: the attention's shape not taken after its checks");
        if (W.sparse) CK(cudaMemcpyAsync(W.kv + (size_t)pos * la, Kvs, (size_t)rn * la * 2, cudaMemcpyDeviceToDevice, st));
        else stbl_hy_tc_ring(W.kv, Kvs, pos, h.window, la, rn, st);
        // the value up-projection: Vo[j][hd][v] = kv_b[hd (nope + vdim) + nope + v] . olat[j][hd], then times the gate
        stbl_pf_gather16(Ol16, Ol, nullptr, NH * R, NH * R, rn, st);
        gemm_heads(CUBLAS_OP_T, h.vdim, rn, R, kvb + (size_t)h.nope * R, R, (long long)(h.nope + h.vdim) * R, Ol16, NH * R, R, Vo, G, h.vdim);
        stbl_hy_tc_gate(AO, Vo, Gv, (size_t)rn * G, st);
        prod(W.o, UP, AO, rn);
        groups([&](int g, int cnt, int j) {  // post_proj_norm with the iHC post; the second mixes; ffn_hc's post; pre_norm into p.xn
            float *Sg = f.S + j * H;
            CK(cudaMemcpyAsync(s.post, Pp + g / kMaxPos * slot, (size_t)cnt * c.hc * 4, cudaMemcpyDeviceToDevice, st));
            if (m->fuse & 1) {
                stbl_hy_norm_post(m->sub, Sg, Sg, UP + (size_t)g * D, W.proj_norm, s.post, c.hc, c.dim, c.eps, cnt, st);
            } else {
                stbl_hy_rms_norm(m->sub, c.dim, UP + (size_t)g * D, c.dim, W.proj_norm, cnt, c.dim, c.eps, st);
                stbl_hy_ihc_post(Sg, Sg, m->sub, s.post, c.hc, c.dim, cnt, st);
            }
            mark(m, T_HC);
            hy_mixes(m, s.pre, s.post, Sg, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, cnt);
            CK(cudaMemcpyAsync(f.post + (size_t)j * c.hc, s.post, (size_t)cnt * c.hc * 4, cudaMemcpyDeviceToDevice, st));
            hy_pre_norm(m, p.xn + (size_t)(r0 + g) * c.dim, m->t0, Sg, s.pre, W.post_norm, cnt);
        });
    }
    return true;
#endif
}
