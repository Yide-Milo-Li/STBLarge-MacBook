// Qwen3.8-Flash-Next's layer-wise prefill (core/recipe.h pf_*; core/prefill_pass.cu runs the pass): every position of a pass
// through a layer before the next layer, the routed experts once per layer for the whole pass (ExpertOp::batch). The decode
// path's steps on the pass's buffers (QwPf): GDN runs a sub-chunk's positions through the decode path's convolution and
// recurrence kernels in one launch each (the recurrence commits them; the last forward's kept positions folded first), QSA
// kMaxPos positions at a time (its rows written into the caches in position order), the projections on the whole sub-chunk.
// The 4-bit checkpoint's arithmetic follows the pass's role (QwState::role: a pass of more than 8 positions computes its MXFP8
// projections in W8A8, as the vLLM build does a prefill batch of more than 8 tokens); everything else is the decode path's.
// The pass's streams and their norms stay in QwPf::X / N. Not a compile unit: stbl/model.cu includes it through prefill.cuh,
// after core/prefill.cu (core/parts.h STBL_PART_PREFILL).

size_t qw_pf_bytes(const PfState &p) { return p.bytes; }  // load.cu qw_fit_check (PfState is complete only here)

void QwRecipe::pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {
    const Cfg &c = m->c;
    QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    QwPf &f = s.pf;
    const size_t N = p.ncap, S = std::min(p.sub, p.ncap), H = (size_t)c.hc * c.dim, D = c.dim, L = h.hc_lowrank;
    const size_t QKV = 2 * h.lk_heads * h.lhd + h.lv_heads * h.lhd, V = (size_t)h.lv_heads * h.lhd, A = (size_t)h.heads * h.hd;
    const size_t KV = (size_t)h.kv_heads * h.hd, per = (size_t)(h.ngram - 1) * h.ngram_heads;
    f.X = a.dev(N * H), f.N = a.dev(N * H), f.G = a.dev(S * H);
    f.lr = a.dev(S * L), f.lra = a.dev(S * L), f.injl = a.dev(S * c.hc), f.inj = a.dev(2 * N * c.hc);
    f.x = a.dev(S * D), f.att = a.dev(S * D);
    f.qkv = a.dev(S * QKV), f.qkvc = a.dev(S * QKV), f.z = a.dev(S * V), f.a = a.dev(S * h.lv_heads), f.b = a.dev(S * h.lv_heads);
    f.rec = a.dev(S * stbl_qw_gdn_rec_row(h.lv_heads)), f.qn = a.dev(S * h.lk_heads * h.lhd), f.o = a.dev(S * V), f.go = a.dev(S * std::max(V, A));
    f.qraw = a.dev(S * 2 * A), f.kraw = a.dev(S * KV), f.vraw = a.dev(S * KV), f.q = a.dev(S * A), f.gate = a.dev(S * A), f.kk = a.dev(S * KV);
    f.iqk = a.dev(S * (h.idx_heads + 1) * h.idx_dim), f.iq = a.dev(S * h.idx_heads * h.idx_dim);
    f.sg = a.dev(S * h.shared_inter), f.su = a.dev(S * h.shared_inter), f.smid = a.dev(S * h.shared_inter), f.sgate = a.dev(S);
    f.e = a.dev(S * D), f.key = a.dev(S * H), f.val = a.dev(S * D);
    f.ng_dev = a.raw(S * per * s.ng_row);
    f.lin_ws = a.raw(std::max(4 * (size_t)kMaxPos * std::max(QKV, 2 * A) * 4, stbl_qw_mxfp8_xq_bytes((int)S, (int)std::max(V, A))));
    a.host(f.ng_stage, N * per * s.ng_row);
}

QwBufs qw_pf_bufs(QwState &s) {
    QwPf &f = s.pf;
    return {f.N,  f.G,    f.lr, f.lra,  f.injl, f.x,    f.att,  f.qkv,  f.qkvc, f.z,   f.a,   f.b,
            f.qn, f.o,    f.go, f.qraw, f.kraw, f.vraw, f.q,    f.gate, f.kk,   f.iqk, f.iq,  f.lin_ws};
}

// The pass's start: its role, a sequence's start zeroes the recurrent states, the tokens into the history and every position's
// n-gram rows read (on a pool of threads, before the layers), the embeddings into every copy of the streams.
void QwRecipe::pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) {
    const Cfg &c = m->c;
    QwState &s = *qw_of(m);
    QwPf &f = s.pf;
    const int S = p.sub;
    const size_t H = (size_t)c.hc * c.dim;
    s.mm = stbl_qv_mm_find(m);
    f.n = n;
    f.tokens.assign(tokens, tokens + n);
    s.role = s.round->pf_role && n > kMaxPos ? QwRole::kPrefillQ : QwRole::kDecode;
    stbl_router_softmax_set(m->st, c.experts, qw_route_variant(s, n));  // the pass's rows, as one vLLM forward of the chunk
    if (m->pos == 0) qw_zero_states(m);
    s.hist.resize(m->pos);
    s.hist.insert(s.hist.end(), tokens, tokens + n);
    if (!s.ng_mem) qw_ng_pool(qw_ng_items(s, m->pos, n, f.ng_stage));  // the table in device memory: qw_ple gathers
    for (int j0 = 0; j0 < n; j0 += S) {
        const int sn = std::min(S, n - j0);
        if (m->emb.fd[0] >= 0) {
            CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
            const size_t row = (size_t)c.dim * 2;
            for (int j = 0; j < sn; j++)
                if (!row_read(m->emb, (uint64_t)tokens[j0 + j], (uint8_t *)p.emb_stage + j * row))
                    throw std::runtime_error("embedding row read failed");
            CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, sn * row, cudaMemcpyHostToDevice, m->st));
            stbl_pf_embed(f.X + j0 * H, p.emb_dev, nullptr, c.dim, c.hc, sn, m->st);
        } else {
            stbl_pf_embed(f.X + j0 * H, m->embed, p.tok_dev + j0, c.dim, c.hc, sn, m->st);
        }
        if (s.mm) stbl_qv_mm_embed(s.mm, f.X + j0 * H, m->pos + j0, sn, c.dim, c.hc, m->st);  // image tokens: their features
    }
}

void QwRecipe::pf_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    QwState &s = *qw_of(m);
    QwPf &f = s.pf;
    const QwLayer &W = s.layer[il];
    if (!W.ple) return;
    const size_t H = (size_t)m->c.hc * m->c.dim, per = (size_t)(s.c.ngram - 1) * s.c.ngram_heads;
    qw_ple(m, W, f.X + j0 * H, sn, m->pos + j0, f.ng_stage + j0 * per * s.ng_row, f.ng_dev, f.e, f.key, f.val, s.role, f.lin_ws);
}

// Rows j0 .. j0 + sn - 1 of layer il up to the FFN input: the attention side's norm (unless pf_back left it), mix, the attention,
// the write-back fused with the MoE side's norm, the MoE side's mix into p.xn (its coefficients kept for pf_back).
void QwRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const Cfg &c = m->c;
    QwState &s = *qw_of(m);
    QwPf &f = s.pf;
    QwLayer &W = s.layer[il];
    const size_t H = (size_t)c.hc * c.dim, D = c.dim;
    float *Xg = f.X + j0 * H, *Ng = f.N + j0 * H, *inj_a = f.inj, *inj_m = f.inj + ((size_t)p.ncap + j0) * c.hc;
    QwBufs b = qw_pf_bufs(s);
    b.N = Ng;
    if (qw_norm_in_front(W, il)) stbl_qw_hc_norm(Ng, Xg, W.gr[0].norm, sn, (int)D, s.round->rms, m->st);
    qw_pf_gr_mix(m, W.gr[0], Ng, f.x, inj_a, sn, s.role, b);
    pf_mark(m, p, 14);  // (STBL_PF_TIMING's parts: core/prefill_pass.cu names them)
    if (pff_part(kPfpX16)) pff_x16_keep(b.x);  // STBL_PF_PARTS J: one BF16 conversion of b.x for the projections on it
    qw_pf_attn_pre(m, W, sn, s.role, b);
    pff_x16_keep(nullptr);
    pf_mark(m, p, 1);
    if (W.qsa && pff_part(kPfpAttn) && qw_pf_qsa_tc(m, W, sn, m->pos + j0, b)) {  // STBL_PF_FAST=4 (prefill_tc.cu)
    } else if (W.qsa) {
        const QwCfg &h = s.c;
        const size_t A = (size_t)h.heads * h.hd, KV = (size_t)h.kv_heads * h.hd, I = (size_t)(h.idx_heads + 1) * h.idx_dim;
        for (int g = 0; g < sn; g += kMaxPos) {
            const int cnt = std::min(kMaxPos, sn - g);
            QwBufs t = b;
            t.qraw += g * 2 * A, t.kraw += g * KV, t.vraw += g * KV, t.iqk += g * I, t.go += g * A;
            qw_attn_mid(m, W, cnt, m->pos + j0 + g, t, nullptr, 0, 1, false);
        }
    } else {
        qw_attn_mid(m, W, sn, m->pos + j0, b, f.rec, j0 == 0 ? m->rec_pend : 0, 1, false);
    }
    pf_mark(m, p, W.qsa ? 3 : 2);  // QSA under "sparse attn", GDN under "compressor/indexer"
    qw_pf_attn_post(m, W, sn, s.role, b, f.att);
    pf_mark(m, p, 17);
    stbl_qw_hc_combine_norm(Xg, Ng, Xg, f.att, inj_a, W.gr[1].norm, sn, (int)D, s.round->gr_wb, s.fma_cnorm(), m->st);
    pf_mark(m, p, 18);
    qw_pf_gr_mix(m, W.gr[1], Ng, p.xn, inj_m, sn, s.role, b);
    pf_mark(m, p, 19);
    (void)D;
}

// The routed experts' input (ExpertOp::in_quant of p.xn) into p.xq rows j0.., the gated shared expert into p.shared rows j0...
void QwRecipe::pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    QwState &s = *qw_of(m);
    QwPf &f = s.pf;
    const QwLayer &W = s.layer[il];
    const size_t D = c.dim, I = s.c.shared_inter;
    m->L[il].xop->in_quant(p.xq + j0 * D, p.xn, sn * c.dim, m->st);
    float *out = p.shared + j0 * D;
    if (pff_part(kPfpX16)) pff_x16_keep(p.xn);  // STBL_PF_PARTS J
    qw_pf_lin(m, W.sh_gate, f.sg, p.xn, D, sn, s.role, f.lin_ws);
    qw_pf_lin(m, W.sh_up, f.su, p.xn, D, sn, s.role, f.lin_ws);
    pff_x16_keep(nullptr);
    stbl_qw_shared_act(f.smid, f.sg, f.su, sn, (int)I, s.round->shared_act, m->st);
    qw_pf_lin(m, W.sh_down, out, f.smid, I, sn, s.role, f.lin_ws);
    qw_pf_lin(m, W.sh_g, f.sgate, p.xn, D, sn, s.role, f.lin_ws);
    stbl_qw_shared_gate(out, out, f.sgate, sn, (int)D, s.round->shared_gate, m->st);
    pf_mark(m, p, 10);
}

void QwRecipe::pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    QwState &s = *qw_of(m);
    QwPf &f = s.pf;
    const size_t H = (size_t)c.hc * c.dim;
    float *Xg = f.X + j0 * H;
    qw_writeback(m, il, Xg, f.N + j0 * H, Xg, p.sub_out, f.inj + ((size_t)p.ncap + j0) * c.hc, sn);
}

// Row j's output-head input (the final mixer on the norm the last pf_back left) into p.xn, its streams into hfin4 row 0 (the
// draft head's input).
void QwRecipe::pf_final(stbl_model *m, PfState &p, int j) {
    const Cfg &c = m->c;
    QwState &s = *qw_of(m);
    const size_t H = (size_t)c.hc * c.dim;
    CK(cudaMemcpyAsync(s.hfin4, s.pf.X + j * H, H * 4, cudaMemcpyDeviceToDevice, m->st));
    QwBufs b = qw_pf_bufs(s);
    qw_gr_mix(m, s.mixer, s.pf.N + j * H, p.xn, nullptr, 1, QwRole::kDecode, b);
}

void QwRecipe::pf_end(stbl_model *m, PfState &p, bool ok) {
    QwState &s = *qw_of(m);
    s.role = QwRole::kDecode;
    stbl_router_softmax_set(m->st, m->c.experts, qw_route_variant(s, 1));
}
