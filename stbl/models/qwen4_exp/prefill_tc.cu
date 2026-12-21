// STBL_PF_FAST=4 (core/pf_fast.cu kPfpExperts, kPfpAttn) on the Qwen recipe's layer-wise prefill: the routed experts as BF16 GEMMs and QSA's
// attention on BF16 MMAs (kernels: stbl/qw_pftc.cu). Not bit for bit the decode path: the same products, added in another order. Each
// returns false with nothing queued where it does not apply, and the caller runs its exact kernels. Not a compile unit: stbl/prefill.cuh
// includes it inside the anonymous namespace, before prefill.cu.

// A group's experts (ExpertOp::batch) in runs of whole items of at most p.pairs_cap / 4 pairs (the pair buffers' room, as the exact paths
// use them): per run the inputs once as BF16, per expert its matrix as BF16 (a BF16 slot as it is; an F11 block or the 4-bit codes decoded,
// exactly, into one matrix's scratch that the next expert reuses, so the GEMM reads it from L2) and a GEMM a projection, then the same
// rounding, SwiGLU and scatter as the exact path. The 4-bit gate and up quantize the input by scales of their own: two inputs, two GEMMs.
bool qw_experts_tc(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, cudaStream_t st) {
#ifndef STBL_HAVE_CUBLAS
    return false;
#else
    const int D = m->c.dim, I = m->c.inter, GI = 2 * I, run = p.pairs_cap / 4;
    const bool nv = qw_of(m)->kind == QwKind::kNvfp4, f11 = m->f12 && m->f12->f11;
    if (!g_pff.h || b.ne < 1 || b.ne > KQ_QWTC_ITEMS || b.widest > run || (m->f12 && !f11) || (nv && qw_of(m)->x_old)) return false;
    const size_t wn = (size_t)GI * D, xn = (size_t)run * D;
    uint16_t *W = (uint16_t *)pff_scratch(m, (wn + 2 * xn) * 2), *X = W + wn, *Xu = X + xn;
    if (!W) return false;
    auto gemm = [&](const uint16_t *w, int rows, int k, const uint16_t *x, int n, float *y, int ldy) {
        const float one = 1.f, zero = 0.f;
        cublasSetStream(g_pff.h, st);
        const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one, w, CUDA_R_16BF, k, x, CUDA_R_16BF, k, &zero, y,
                                               CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    };
    auto weights = [&](const uint8_t *slot, bool fc2) -> const uint16_t * {
        const int rows = fc2 ? D : GI, k = fc2 ? I : D;
        if (nv) {
            stbl_qwtc_nv_weights(W, slot + (fc2 ? kQwSlotFc2 : kQwSlotGate), slot + (fc2 ? kQwSlotDownS : kQwSlotGateS), rows, k, st);
            return W;
        }
        const uint8_t *w = slot + xs.mat_at[fc2];
        if (!f11) return (const uint16_t *)w;
        if (!stbl_f11_decode_k(W, w, rows, k, reinterpret_cast<const uint8_t *>(m->f12->esc), st))
            throw std::runtime_error("STBL_PF_FAST: an F11 expert block not decoded");
        return W;
    };
    for (int a = 0, z; a < b.ne; a = z) {
        const int lo = b.q0[a];
        QwTcItems t;
        for (z = a; z < b.ne && b.q0[z] + b.cnt[z] - lo <= run; z++) t.slot[z - a] = b.slot[z], t.q0[z - a] = b.q0[z] - lo;
        const int q = b.q0[z - 1] + b.cnt[z - 1] - lo;
        t.ne = z - a, t.q0[t.ne] = q;
        const int *xi = p.xi + lo;
        if (nv) stbl_qwtc_nv_inputs(X, p.xq, xi, D, D, q, &t, 0, st), stbl_qwtc_nv_inputs(Xu, p.xq, xi, D, D, q, &t, 1, st);
        else stbl_pf_gather16(X, p.xq, xi, D, D, q, st);
        for (int e = 0; e < t.ne; e++) {
            const uint16_t *w = weights(t.slot[e], false);
            const size_t q0 = t.q0[e];
            const int n = t.q0[e + 1] - t.q0[e];
            if (nv) gemm(w, I, D, X + q0 * D, n, p.g + q0 * GI, GI), gemm(w + (size_t)I * D, I, D, Xu + q0 * D, n, p.g + q0 * GI + I, GI);
            else gemm(w, GI, D, X + q0 * D, n, p.g + q0 * GI, GI);
        }
        if (nv) {
            stbl_qwtc_nv_finish(p.g, GI, q, &t, 0, st);
            stbl_qw_xpipe_act2(p.mid, p.g, q, I, st);
            stbl_qwtc_nv_inputs(X, p.mid, nullptr, I, I, q, &t, 2, st);
        } else {
            k_pff_round<<<(unsigned)(((size_t)q * GI + 255) / 256), 256, 0, st>>>(p.g, (size_t)q * GI);
            stbl_swiglu2_bf16(p.mid, p.g, q, I, 0.f, st);
            stbl_pf_gather16(X, p.mid, nullptr, I, I, q, st);
        }
        for (int e = 0; e < t.ne; e++) {
            const size_t q0 = t.q0[e];
            gemm(weights(t.slot[e], true), D, I, X + q0 * I, t.q0[e + 1] - t.q0[e], p.u + q0 * D, D);
        }
        if (nv) stbl_qwtc_nv_finish(p.u, D, q, &t, 1, st);
        else k_pff_round<<<(unsigned)(((size_t)q * D + 255) / 256), 256, 0, st>>>(p.u, (size_t)q * D);
        stbl_qw_nvfp4_scatter(p.eo, p.u, p.yi + lo, q, D, st);
    }
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_FAST: %s's routed experts as BF16 GEMMs (%s; said once)\n", m->recipe->name(), nv ? "4-bit" : f11 ? "F11" : "BF16");
    said = true;
    return true;
#endif
}

// What qw_attn_mid does on a QSA layer, for a whole sub-chunk of n positions from pos0: the q / k steps, the cache rows, the indexer's keys and
// pools once, the selections kMaxPos positions at a time by the same kernels (the same picks bit for bit), then the attention kSeg positions
// a launch. A position's selection holds no token after it, so the later rows already in the caches are not read.
bool qw_pf_qsa_tc(stbl_model *m, const QwLayer &W, int n, int pos0, const QwBufs &b) {
    const QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    const QwRound &r = *s.round;
    constexpr int kSeg = 256;
    if (r.kv_fp8 || r.rope != kQwFormHfSdpa || s.qsa_split || s.qsa_idx || s.mm) return false;
    int *sel = (int *)pff_scratch(m, (size_t)kSeg * (kQwSelCap + 1) * sizeof(int)), *nsel = sel + (size_t)kSeg * kQwSelCap;
    if (!sel) return false;
    const size_t A = (size_t)h.heads * h.hd, IQ = (size_t)h.idx_heads * h.idx_dim;
    const int g0 = pos0 / h.idx_ratio, count = (pos0 + n) / h.idx_ratio - g0;
    stbl_qw_qk_post(b.q, b.gate, b.kk, b.qraw, b.kraw, W.q_norm, W.k_norm, s.cs, pos0, n, h.heads, r.rope, m->st);
    stbl_qw_kv_write(W.kc, W.vc, b.kk, b.vraw, pos0, n, r.kv_fp8, r.kv_fp8, m->st);
    stbl_qw_idx_post(b.iq, W.ik, b.iqk, W.idx_qn, s.cs, pos0, n, r.idx_key, m->st);
    if (count > 0) stbl_qw_idx_pool(W.gk + (size_t)g0 * h.idx_dim, W.ik, W.idx_kn, s.cs, g0, count, r.idx_key, m->st);
    for (int a = 0; a < n; a += kSeg) {
        const int c = std::min(kSeg, n - a);
        for (int g = 0; g < c; g += kMaxPos)
            if (!stbl_qw_idx2(sel + (size_t)g * kQwSelCap, nsel + g, s.score, s.gcap, b.iq + (a + g) * IQ, W.gk, pos0 + a + g, std::min(kMaxPos, c - g), m->st))
                throw std::runtime_error("STBL_PF_FAST: a QSA selection not taken");
        stbl_qwtc_qsa(b.go + a * A, b.q + a * A, b.gate + a * A, W.kc, W.vc, sel, nsel, c, h.heads, m->st);
    }
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_FAST: %s's QSA on BF16 MMAs, %d positions a launch (said once)\n", m->recipe->name(), kSeg);
    said = true;
    return true;
}
