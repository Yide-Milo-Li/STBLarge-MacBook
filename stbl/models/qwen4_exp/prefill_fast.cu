// STBL_PF_FAST (core/pf_fast.cu) on the Qwen recipe's layer-wise prefill (prefill.cu): a sub-chunk's dense products (more than kMaxPos
// columns) through cuBLAS GEMMs on the weights' exact values, not bit for bit the decode path. The forward's steps the prefill runs on a
// sub-chunk (layer.cu qw_gr_up_mix, qw_gr_mix, qw_attn_pre, qw_attn_post) are copied here with their products made by qw_pf_lin /
// qw_pf_lin_group, which try the fast path and else call layer.cu's qw_lin / qw_lin_group as they are; the decode path's functions are
// not touched. scripts/f12/check_qwen_pf_copy.py checks the copies line for line. Not a compile unit: stbl/prefill.cuh includes it inside the
// anonymous namespace, before prefill.cu.

// MXFP8 projections of one x (cnt <= 4, the same k) under QwState::mx_off: x quantized once as stbl_qw_mxfp8_w8a8_multi quantizes it
// (stbl_qw_mxfp8_quant_act, into scratch), each projection through pff_mx8 (BF16 GEMMs on both operands' exact BF16 values); the ones it
// declines go into left / ly. Returns how many are left (cnt when it took none; left is then not filled).
int qw_pff_mx8(stbl_model *m, const QwLinear *const *l, float *const *y, int cnt, const float *x, size_t xs, int n, void *scratch,
               const QwLinear **left, float **ly) {
    if (n <= kMaxPos || n < 32 || cnt > 4 || pff_mode() < 1 || !scratch) return cnt;
    const int k = l[0]->k;
    for (int i = 0; i < cnt; i++)
        if (l[i]->kind != QwLinKind::kMXFP8 || l[i]->a16 || l[i]->k != k) return cnt;
    uint8_t *xq = (uint8_t *)scratch, *xsc = xq + (size_t)n * k;
    if (!stbl_qw_mxfp8_quant_act(x, xs, k, n, xq, xsc, m->st)) return cnt;
    int nl = 0;
    for (int i = 0; i < cnt; i++)
        if (!pff_mx8(m, l[i]->w, l[i]->s, l[i]->rows, k, y[i], xq, xsc, n, true)) left[nl] = l[i], ly[nl++] = y[i];
    return nl;
}

// qw_lin with STBL_PF_FAST first for a sub-chunk: BF16 (pff_bf16), wv12 (pff_wv12), F11 (pff_f11), MXFP8 under mx_off (qw_pff_mx8); what it
// declines goes to qw_lin.
void qw_pf_lin(stbl_model *m, const QwLinear &l, float *y, const float *x, size_t xs, int n, QwRole role, void *scratch = nullptr) {
    if (n > kMaxPos) {
        const QwLinear *one = &l, *left[1];
        float *ly[1];
        switch (l.kind) {
        case QwLinKind::kBF16:
            if (pff_bf16(m, l.w, l.rows, l.k, y, x, (int)xs, n, true)) return;
            break;
        case QwLinKind::kWV12:
            if (pff_wv12(m, l.w, l.s, l.esc, l.rows, l.k, y, x, (int)xs, n, true)) return;
            break;
        case QwLinKind::kF11:
            if (pff_f11(m, l.w, l.rows, l.k, y, x, (int)xs, n, true)) return;
            break;
        case QwLinKind::kMXFP8:
            if (qw_of(m)->mx_off && qw_pff_mx8(m, &one, &y, 1, x, xs, n, scratch ? scratch : qw_of(m)->lin_ws, left, ly) == 0) return;
            break;
        }
    }
    qw_lin(m, l, y, x, xs, n, role, scratch);
}

// qw_lin_group with STBL_PF_FAST first for a sub-chunk: an mx_off MXFP8 group through qw_pff_mx8 (the rest to qw_lin_group); a group
// of BF16 / wv12 / F11 matrices one qw_pf_lin each (as qw_lin_group runs them past kMaxPos: one qw_lin each); otherwise qw_lin_group.
void qw_pf_lin_group(stbl_model *m, const QwLinear *const *l, float *const *y, int cnt, const float *x, size_t xs, int n, QwRole role,
                     void *scratch) {
    if (n > kMaxPos && cnt <= 4) {
        if (qw_of(m)->mx_off) {
            const QwLinear *left[4];
            float *ly[4];
            const int nl = qw_pff_mx8(m, l, y, cnt, x, xs, n, scratch ? scratch : qw_of(m)->lin_ws, left, ly);
            if (nl == 0) return;
            if (nl < cnt) return qw_lin_group(m, left, ly, nl, x, xs, n, role, scratch);
        }
        bool w16 = true;
        for (int i = 0; i < cnt; i++) w16 = w16 && (l[i]->kind == QwLinKind::kBF16 || l[i]->kind == QwLinKind::kWV12 || l[i]->kind == QwLinKind::kF11);
        if (w16) {
            if (pff_part(kPfpX16)) pff_x16_keep(x);  // STBL_PF_PARTS J: one BF16 conversion of x for the group
            for (int i = 0; i < cnt; i++) qw_pf_lin(m, *l[i], y[i], x, xs, n, role, scratch);
            pff_x16_keep(nullptr);
            return;
        }
    }
    qw_lin_group(m, l, y, cnt, x, xs, n, role, scratch);
}

// ---- copies of layer.cu's (the rules of scripts/f12/check_qwen_pf_copy.py)

void qw_pf_gr_up_mix(stbl_model *m, const QwGr &r, const float *N, float *x, float *inj, const float *injl, int n, QwRole role, const QwBufs &b) {
    const QwState &s = *qw_of(m);
    const size_t L = s.c.hc_lowrank;
    if (s.upmix && r.up.kind == QwLinKind::kF11 && n <= kMaxPos &&
        stbl_qw_f11k_upmix(b.G, r.up.w, r.up.rows, r.up.k, b.lra, L, 1, n, x, inj, N, injl, (int)m->c.dim, s.round->gr_mix, m->st))
        return;
    qw_pf_lin(m, r.up, b.G, b.lra, L, n, role, b.ws);
    if (s.mix_plain) return stbl_qw_hc_mix_plain(x, inj, N, b.G, injl, n, (int)m->c.dim, s.round->gr_mix, m->st);
    stbl_qw_hc_mix(x, inj, N, b.G, injl, n, (int)m->c.dim, s.round->gr_mix, m->st);
}
void qw_pf_gr_mix(stbl_model *m, const QwGr &r, const float *N, float *x, float *inj, int n, QwRole role, const QwBufs &b) {
    const QwState &s = *qw_of(m);
    const size_t H = (size_t)m->c.hc * m->c.dim;
    if ((s.eng.merge || s.gr_bf16) && inj) {  // down and inject read N: one launch (STBL_QW_GR_BF16: both BF16)
        const QwLinear *l[2] = {&r.down, &r.inject};
        float *y[2] = {b.lr, b.injl};
        qw_pf_lin_group(m, l, y, 2, N, H, n, role, b.ws);
        stbl_qw_hc_lowrank_act(b.lra, b.lr, n, s.c.hc_lowrank, s.round->gr_mix, m->st);
        return qw_pf_gr_up_mix(m, r, N, x, inj, b.injl, n, role, b);
    }
    qw_pf_lin(m, r.down, b.lr, N, H, n, role, b.ws);
    stbl_qw_hc_lowrank_act(b.lra, b.lr, n, s.c.hc_lowrank, s.round->gr_mix, m->st);
    if (!inj) return qw_pf_gr_up_mix(m, r, N, x, nullptr, nullptr, n, role, b);
    if (s.upmix || s.mix_plain) {  // the inject before the up: the mix's inputs are all in when the up's launch forms it
        qw_pf_lin(m, r.inject, b.injl, N, H, n, role, b.ws);
        return qw_pf_gr_up_mix(m, r, N, x, inj, b.injl, n, role, b);
    }
    qw_pf_lin(m, r.up, b.G, b.lra, s.c.hc_lowrank, n, role, b.ws);
    qw_pf_lin(m, r.inject, b.injl, N, H, n, role, b.ws);
    stbl_qw_hc_mix(x, inj, N, b.G, b.injl, n, (int)m->c.dim, s.round->gr_mix, m->st);
}
void qw_pf_attn_pre(stbl_model *m, const QwLayer &W, int n, QwRole role, const QwBufs &b) {
    const size_t D = m->c.dim;
    if (qw_of(m)->eng.merge) {  // the projections of b.x: one launch
        const QwLinear *l[4] = {&W.q, &W.k, &W.v, &W.idx_qk}, *g[4] = {&W.qkv, &W.z, &W.a, &W.b};
        float *yq[4] = {b.qraw, b.kraw, b.vraw, b.iqk}, *yg[4] = {b.qkv, b.z, b.a, b.b};
        return qw_pf_lin_group(m, W.qsa ? l : g, W.qsa ? yq : yg, 4, b.x, D, n, role, b.ws);
    }
    if (qw_of(m)->f11m) {  // STBL_QW_F11_MERGE: the four F11 projections of b.x in one launch
        const QwLinear *l[4] = {&W.q, &W.k, &W.v, &W.idx_qk}, *g[4] = {&W.qkv, &W.z, &W.a, &W.b};
        float *yq[4] = {b.qraw, b.kraw, b.vraw, b.iqk}, *yg[4] = {b.qkv, b.z, b.a, b.b};
        if (qw_f11_group(m, W.qsa ? l : g, W.qsa ? yq : yg, 4, b.x, D, n)) return;
    }
    if (W.qsa) {
        qw_pf_lin(m, W.q, b.qraw, b.x, D, n, role, b.ws);
        qw_pf_lin(m, W.k, b.kraw, b.x, D, n, role, b.ws);
        qw_pf_lin(m, W.v, b.vraw, b.x, D, n, role, b.ws);
        qw_pf_lin(m, W.idx_qk, b.iqk, b.x, D, n, role, b.ws);
        return;
    }
    qw_pf_lin(m, W.qkv, b.qkv, b.x, D, n, role, b.ws);
    qw_pf_lin(m, W.z, b.z, b.x, D, n, role, b.ws);
    qw_pf_lin(m, W.a, b.a, b.x, D, n, role, b.ws);
    qw_pf_lin(m, W.b, b.b, b.x, D, n, role, b.ws);
}
void qw_pf_attn_post(stbl_model *m, const QwLayer &W, int n, QwRole role, const QwBufs &b, float *att) {
    const QwState &s = *qw_of(m);
    const size_t V = (size_t)s.c.lv_heads * s.c.lhd, A = (size_t)s.c.heads * s.c.hd;
    if (W.qsa) return qw_pf_lin(m, W.o, att, b.go, A, n, role, b.ws);
    stbl_qw_gdn_out(b.go, b.o, b.z, W.gnorm, n, s.c.lv_heads, s.round->gdn_gate, m->st);
    qw_pf_lin(m, W.out, att, b.go, V, n, role, b.ws);
}