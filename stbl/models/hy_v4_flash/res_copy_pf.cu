// STBL_F12_RES: HyResRecipe's layer-wise prefill front (models/hy_v4_flash/res_copy.cu; checked by scripts/f12/check_res_copy.py).
// Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after models/hy_v4_flash/prefill.cu.

// STBL_PF_XBATCH_MASK bit 4 (stbl/hy4_xbatch.cu; the recipe's default): HyResRecipe::pf_front for a run of positions at once, every value
// bit for bit the copy's per group of kMaxPos: (1) the mixes and pre_norm (x into the run's buffer), the mixes' post kept; (2) gate,
// q_a, kv_a (stbl_pf_xbatch_dense: what hy_gemv / gemv_n give), the q_a / kv_a norms, q_b; (3) q_absorb (stbl_pf_qab_xb), an indexed
// layer's indexer with one top-k launch (hy_pf_index_run), then per group in position order RoPE, the attention and its cache rows
// (hy_pf_mid: a group reads the cache rows of the groups before it), the value up-projection times the gate (stbl_pf_vup_xb); (4)
// o_proj; (5) post_proj_norm with the iHC post, the second mixes, ffn_hc's post, pre_norm into p.xn. The kernels of (1), (2)'s norms
// and (5) compute a position a block, so the launch's positions change no value. With images in the sequence, or a kv_b that
// stbl_pf_kvb_ok refuses, (3) runs per group as the copy does (hy_attention_mid). The run's buffers are the experts' f.gu (idle until
// this layer's experts run, on the same stream): x then o_proj's output, the gate (then the pre's output), q then the value side then
// post_proj_norm's output, q_a, its norm, kv, the two iHC coefficients, the absorbed queries (then the attention's latent sums, group by
// group in place), the group scores, the picks; the run is as many groups as they hold. False, nothing queued, for what it does not take
// (STBL_HY_SCOUT_Q4, STBL_HY_EAGER, another weight form or shape).
bool hy_res_pf_front_xb(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    HyPf &f = s.pf;
    const HyCfg &h = s.c;
    HyLayer &W = s.layer[il];
    const size_t H = (size_t)c.hc * c.dim;
    const int D = c.dim, la = h.kv_rank + h.rope, QR = h.q_rank, G = W.gate.rows, QB = W.q_b.rows, OK = W.o.k, KP = h.group_topk - 1;
    auto form = [](const Linear &l) { return l.type == kHyWv12 ? 1 : l.type == DT_BF16 ? 2 : 0; };
    const bool wide = !hy_pf_images(m) && stbl_pf_kvb_ok(W.kv_b.w, h.nope, h.rope, h.vdim, h.kv_rank);  // (3) for the run
    const size_t QH = (size_t)W.heads * la, lds = W.sparse ? ((size_t)(m->pos + j0 + sn) / h.ratio + 4) / 4 * 4 : 0;
    const size_t per = (size_t)D + G + QB + 2 * QR + la + 2 * c.hc + (wide ? QH + (W.sparse ? lds + KP : 0) : 0);
    const size_t cap = f.gu ? (size_t)p.pairs_cap * 2 * c.inter : 0;
    const int run = (int)std::min<size_t>((size_t)(sn + kMaxPos - 1) / kMaxPos, cap / (kMaxPos * per)) * kMaxPos;
    if (s.q4_now || s.eager || run < kMaxPos || !form(W.gate) || !form(W.q_b) || !form(W.o) || form(W.q_a) != 2 || form(W.kv_a) != 2 ||
        W.gate.k != D || W.q_a.k != D || W.kv_a.k != D || W.q_a.rows != QR || W.kv_a.rows != la || W.q_b.k != QR || W.o.rows != D ||
        G != W.heads * h.vdim || OK != W.heads * h.vdim || OK > QB || G < D || QB < D) {
        stbl_pf_xbatch_attn_declined();
        return false;
    }
    float *const X = f.gu, *const Gv = X + (size_t)run * D, *const Q = Gv + (size_t)run * G, *const Qa = Q + (size_t)run * QB;
    float *const Qr = Qa + (size_t)run * QR, *const Kv = Qr + (size_t)run * QR, *const Pre = Kv + (size_t)run * la, *const Post = Pre + (size_t)run * c.hc;
    float *const QA = Post + (size_t)run * c.hc, *const GS = QA + (size_t)run * QH;
    int *const PK = (int *)(GS + (size_t)run * lds);
    float *const UP = X, *const AO = Q;  // o_proj's output over x (read last in (3)); the value side over q (read last by q_absorb)
    auto prod = [&](const Linear &l, float *y, const float *x, int n) {
        if (hy_pff(m, l, y, x, n)) return;  // STBL_PF_FAST=2 (prefill.cu)
        const int fm = form(l);
        const uint16_t *esc = fm == 1 ? (const uint16_t *)((const uint8_t *)l.s + (size_t)l.rows * wv12::kRec) : nullptr;
        if (!stbl_pf_xbatch_dense(fm, y, l.w, fm == 1 ? l.s : nullptr, esc, x, l.k, l.rows, l.rows, l.k, n, 1, m->st))
            throw std::runtime_error("STBL_F12_RES: a shape or alignment the wv12 kernel does not cover");
    };
    struct Keep {  // the buffers of a group back as they were (recipe.cu's guess swaps buffers the same way)
        HyState &s;
        float *x, *qr, *kv, *qab, *olat;
        ~Keep() { s.x = x, s.qr = qr, s.kv = kv, s.qab = qab, s.olat = olat; }
    } keep{s, s.x, s.qr, s.kv, s.qab, s.olat};
    for (int r0 = 0; r0 < sn; r0 += run) {
        const int rn = std::min(run, sn - r0), j = j0 + r0, pos = m->pos + j;
        float *const Sr = f.S + j * H;
        mark(m, T_HC);
        hy_mixes(m, Pre, Post, Sr, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, rn);  // (1)
        hy_pre_norm(m, X, Gv, Sr, Pre, W.in_norm, rn);
        pf_mark(m, p, 0);
        prod(W.gate, Gv, X, rn);  // (2)
        prod(W.q_a, Qa, X, rn);
        prod(W.kv_a, Kv, X, rn);
        if (m->fuse & 1) {
            stbl_hy_rms_norm2(Qr, QR, Qa, QR, W.q_a_norm, QR, Kv, la, Kv, la, W.kv_a_norm, h.kv_rank, rn, m->c.eps, m->st);
        } else {
            stbl_hy_rms_norm(Qr, QR, Qa, QR, W.q_a_norm, rn, QR, m->c.eps, m->st);
            stbl_hy_rms_norm(Kv, la, Kv, la, W.kv_a_norm, rn, h.kv_rank, m->c.eps, m->st);
        }
        prod(W.q_b, Q, Qr, rn);
        pf_mark(m, p, 1);
        mark(m, T_ATTN);  // (3)
        if (wide) {
            stbl_pf_qab_xb(QA, Q, W.kv_b.w, rn, W.heads, h.nope, h.rope, h.vdim, h.kv_rank, m->st);
            if (W.sparse) hy_pf_index_run(m, W, rn, pos, X, Qr, GS, lds, run, PK);
        }
        pf_mark(m, p, 2);
        for (int g = 0; g < rn; g += kMaxPos) {
            const int cnt = std::min(kMaxPos, rn - g);
            s.x = X + (size_t)g * D, s.qr = Qr + (size_t)g * QR, s.kv = Kv + (size_t)g * la;
            if (wide) {
                s.qab = s.olat = QA + (size_t)g * QH;  // (the scores are done with the queries before the latent sums are written)
                hy_pf_mid(m, il, cnt, pos + g, PK + (size_t)g * KP);
                continue;
            }
            stbl_hy_q_absorb(s.qab, Q + (size_t)g * QB, W.kv_b.w, cnt, W.heads, h.nope, h.rope, h.vdim, h.kv_rank, m->st);
            hy_attention_mid(m, il, cnt, pos + g, false);
            stbl_hy_attn_vup_gate(AO + (size_t)g * OK, s.olat, W.kv_b.w, Gv + (size_t)g * G, cnt, W.heads, h.nope, h.vdim, h.kv_rank, m->st);
        }
        s.x = keep.x, s.qr = keep.qr, s.kv = keep.kv, s.qab = keep.qab, s.olat = keep.olat;
        if (wide) stbl_pf_vup_xb(AO, QA, kMaxPos * QH, (size_t)W.heads * h.kv_rank, W.kv_b.w, Gv, rn, W.heads, h.nope, h.vdim, m->st);
        pf_mark(m, p, 3);
        prod(W.o, UP, AO, rn);  // (4)
        pf_mark(m, p, 16);
        if (m->fuse & 1) {      // (5)
            stbl_hy_norm_post(Q, Sr, Sr, UP, W.proj_norm, Post, c.hc, c.dim, c.eps, rn, m->st);
        } else {
            stbl_hy_rms_norm(Q, c.dim, UP, c.dim, W.proj_norm, rn, c.dim, c.eps, m->st);
            stbl_hy_ihc_post(Sr, Sr, Q, Post, c.hc, c.dim, rn, m->st);
        }
        mark(m, T_HC);
        hy_mixes(m, Pre, f.post + (size_t)j * c.hc, Sr, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, rn);
        hy_pre_norm(m, p.xn + (size_t)r0 * c.dim, Gv, Sr, Pre, W.post_norm, rn);
        pf_mark(m, p, 20);
    }
    return true;
}

// Copy of HyRecipe::pf_front (prefill.cu): hy_res_attention_at for hy_attention_at.
void HyResRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    if (pff_part(kPfpAttn) && hy_pf_front_tc(m, p, il, j0, sn)) return;  // STBL_PF_FAST=4 (models/hy_v4_flash/prefill_tc.cu)
    if (stbl_pf_xbatch_attn() && hy_res_pf_front_xb(m, p, il, j0, sn)) return;  // STBL_PF_XBATCH_MASK bit 4 (stbl/hy4_xbatch.cu)
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    HyPf &f = s.pf;
    const HyLayer &W = s.layer[il];
    const size_t H = (size_t)c.hc * c.dim;
    for (int g = 0; g < sn; g += kMaxPos) {
        const int cnt = std::min(kMaxPos, sn - g), j = j0 + g;
        float *Sg = f.S + j * H;
        hy_mixes(m, s.pre, s.post, Sg, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, cnt);
        hy_pre_norm(m, s.x, m->t0, Sg, s.pre, W.in_norm, cnt);
        hy_res_attention_at(m, il, cnt, m->pos + j, m->sub, false, Sg, Sg, s.post);  // and attn_hc's post into Sg
        hy_mixes(m, s.pre, s.post, Sg, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, cnt);
        HY_RES_CK(cudaMemcpyAsync(f.post + (size_t)j * c.hc, s.post, (size_t)cnt * c.hc * 4, cudaMemcpyDeviceToDevice, m->st));
        hy_pre_norm(m, p.xn + (size_t)g * c.dim, m->t0, Sg, s.pre, W.post_norm, cnt);
    }
}
