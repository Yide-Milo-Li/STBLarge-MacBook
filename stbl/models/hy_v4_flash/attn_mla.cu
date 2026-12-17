// Hy4-flash's attention (HYV4FlashAttention.forward, Transformers PR #50903 c2ec850), absorbed MLA over latent KV rows stored
// in BF16 [kv_a_layernorm(kv_pass) | RoPE(k_rot)]: 30 sliding layers (a ring of `window` rows; the query attends to the window -
// 1 positions before it and its own) and 12 indexed layers (every position's row; up to dense_max keys the query attends to
// all before it, past that to the groups the compressed indexer recalls: IndexPool). The DFly draft head runs the same
// projections and attention on its own weights (models/hy_v4_flash/dfly.cu). Not a compile unit: stbl/model.cu includes it
// inside the anonymous namespace.

// The small steps around the sublayers, fused where STBL_FUSE bit 1 is set (the default; each value bit for bit the separate
// kernels', models/hy_v4_flash/kernels.h): the iHC mixes spread over many blocks (their scratch: one per stream that may run
// them at once, the stall-time guess's on sp_st), iHC pre + RMSNorm in one launch.
float *hy_mix_scr(stbl_model *m) {
    HyState &s = *hy_of(m);
    return !(m->fuse & 1) ? nullptr : m->sp_st && m->st == m->sp_st ? s.sp_mix_scr : s.mix_scr;
}
void hy_mixes(stbl_model *m, float *pre, float *post, const float *S, const float *fn, const float *scale, const float *base, int nmix,
              float mag, int n) {
    const Cfg &c = m->c;
    stbl_hy_ihc_mixes_s(pre, post, S, fn, scale, base, nmix, c.hc, c.dim, c.eps, hy_of(m)->c.hc_eps, mag, n, hy_mix_scr(m), m->st);
}
// ya = A x, yb = Bm x (BF16, both read x [n][k]): with STBL_GEMV_MERGE bit `bit` in one launch (stbl_gemv_multi, bit for bit
// the two).
void hy_gemv_pair(stbl_model *m, int bit, const Linear &A, float *ya, const Linear &Bm, float *yb, const float *x, int n) {
    if ((m->gmerge & bit) && A.type == DT_BF16 && Bm.type == DT_BF16 && A.k == Bm.k) {
        float *y[2] = {ya, yb};
        const void *w[2] = {A.w, Bm.w};
        const int r[2] = {A.rows, Bm.rows}, ro[2] = {1, 1};
        if (stbl_gemv_multi(0, 2, y, w, nullptr, r, ro, x, (size_t)A.k, A.k, n, m->st)) return;
    }
    gemv_n(m, A, ya, x, n, true);
    gemv_n(m, Bm, yb, x, n, true);
}
// y[i] = the MXFP4 copy q[i] times x [n][k] for nm <= 2 copies of one shape (one launch; stbl_gemv_mxfp4_cols_split, BF16
// outputs [n][rows]; its inputs and outputs 8 per matrix).
constexpr int kQ4Cols = 8;
void hy_q4_gemv(stbl_model *m, int nm, const HyMx4 *const *q, float *const *y, const float *x, int n) {
    const void *w[2], *sc[2];
    int nc[2];
    const float *xs[2 * kQ4Cols];
    float *ys[2 * kQ4Cols];
    for (int i = 0; i < nm; i++) {
        w[i] = q[i]->w, sc[i] = q[i]->s, nc[i] = n;
        for (int j = 0; j < n; j++) xs[i * kQ4Cols + j] = x + (size_t)j * q[i]->k, ys[i * kQ4Cols + j] = y[i] + (size_t)j * q[i]->rows;
    }
    stbl_gemv_mxfp4_cols_split(w, sc, nc, xs, ys, nm, q[0]->rows, q[0]->k, m->st);
}
void hy_q4_gemv1(stbl_model *m, const HyMx4 &q, float *y, const float *x, int n) {
    const HyMx4 *qs[1] = {&q};
    float *ys[1] = {y};
    hy_q4_gemv(m, 1, qs, ys, x, n);
}

// out [n][dim] = RMSNorm(w)(iHC pre of the streams S), t0 the pre's output.
void hy_pre_norm(stbl_model *m, float *out, float *t0, const float *S, const float *pre, const float *w, int n) {
    const Cfg &c = m->c;
    if (m->fuse & 1) {
        stbl_hy_ihc_pre_norm(out, t0, S, pre, w, c.hc, c.dim, c.eps, n, m->st);
        return;
    }
    stbl_hy_ihc_pre(t0, S, pre, c.hc, c.dim, n, m->st);
    stbl_hy_rms_norm(out, c.dim, t0, c.dim, w, n, c.dim, c.eps, m->st);
}

// The attention in three steps, so that the steps that do not depend on the position can be captured in CUDA graphs (the
// recipe's front parts 0 and 2; core/engine_graph.cu) and only the middle runs as plain launches (part 1):
// hy_attn_pre: from the attention input x [n][dim]: the output gate (linear_gate), q = q_b(q_a_layernorm(q_a(x))), the latent
// row kv_a(x) with kv_a_layernorm, and the absorbed query (W_UK^T q_nope; q_rot copied as it is, not yet rotated).
void hy_attn_pre(stbl_model *m, const HyLayer &W, const float *x, int n) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const int la = h.kv_rank + h.rope;
    if (s.q4_now) {  // STBL_HY_SCOUT_Q4: the same steps on the MXFP4 copies
        hy_q4_gemv1(m, W.q4[kQ4Gate], s.gatev, x, n);
        hy_q4_gemv1(m, W.q4[kQ4Qa], s.qa, x, n);
        hy_q4_gemv1(m, W.q4[kQ4KVa], s.kv, x, n);
        stbl_hy_rms_norm2(s.qr, h.q_rank, s.qa, h.q_rank, W.q_a_norm, h.q_rank, s.kv, la, s.kv, la, W.kv_a_norm, h.kv_rank, n, m->c.eps, m->st);
        hy_q4_gemv1(m, W.q4[kQ4Qb], s.q, s.qr, n);
        stbl_hy_q_absorb_q4(s.qab, s.q, W.q4[kQ4KVb].w, W.q4[kQ4KVb].s, n, W.heads, h.nope, h.rope, h.vdim, h.kv_rank, m->st);
        return;
    }
    gemv_n(m, W.gate, s.gatev, x, n, true);
    bool merged = false;  // STBL_GEMV_MERGE bit 4: q_a and kv_a (both read x) in one launch
    if (m->gmerge & 4) {
        float *ay[2] = {s.qa, s.kv};
        const void *aw[2] = {W.q_a.w, W.kv_a.w};
        const int ar[2] = {W.q_a.rows, W.kv_a.rows}, a1[2] = {1, 1};
        merged = W.q_a.type == DT_BF16 && W.kv_a.type == DT_BF16 && W.q_a.k == W.kv_a.k &&
                 stbl_gemv_multi(0, 2, ay, aw, nullptr, ar, a1, x, (size_t)W.q_a.k, W.q_a.k, n, m->st);
    }
    if (!merged) gemv_n(m, W.q_a, s.qa, x, n, true);
    if (m->fuse & 1) {  // q_a_layernorm and kv_a_layernorm in one launch
        if (!merged) gemv_n(m, W.kv_a, s.kv, x, n, true);
        stbl_hy_rms_norm2(s.qr, h.q_rank, s.qa, h.q_rank, W.q_a_norm, h.q_rank, s.kv, la, s.kv, la, W.kv_a_norm, h.kv_rank, n, m->c.eps, m->st);
        gemv_n(m, W.q_b, s.q, s.qr, n, true);
    } else {
        stbl_hy_rms_norm(s.qr, h.q_rank, s.qa, h.q_rank, W.q_a_norm, n, h.q_rank, m->c.eps, m->st);
        gemv_n(m, W.q_b, s.q, s.qr, n, true);
        if (!merged) gemv_n(m, W.kv_a, s.kv, x, n, true);
        stbl_hy_rms_norm(s.kv, la, s.kv, la, W.kv_a_norm, n, h.kv_rank, m->c.eps, m->st);
    }
    stbl_hy_q_absorb(s.qab, s.q, W.kv_b.w, n, W.heads, h.nope, h.rope, h.vdim, h.kv_rank, m->st);
}

// hy_attn_rope: RoPE at positions pos0.. on q_rot (in the absorbed query) and on k_rot, the rows as BF16 in s.kvs. RoPE: the
// indexed layers' table (theta 1e7) or the sliding layers' (1e4); with images in the sequence its rows of the 3-D positions
// (images.cu hy_mm_tables, indexed by slot as the text table is).
void hy_attn_rope(stbl_model *m, const HyLayer &W, int n, int pos0, bool sparse) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const int la = h.kv_rank + h.rope;
    const float *table = hy_table(m, sparse);
    if (m->fuse & 1) {  // STBL_FUSE bit 1: the three in one launch
        stbl_hy_attn_rope(s.qab, s.kv, s.kvs, table, nullptr, pos0, n, W.heads, h.kv_rank, h.rope, m->st);
        return;
    }
    stbl_rope_il(s.qab, (size_t)W.heads * la, n, W.heads, la, h.kv_rank, h.rope, table, pos0, m->st);
    stbl_rope_il(s.kv, la, n, 1, la, h.kv_rank, h.rope, table, pos0, m->st);
    stbl_hy_to_bf16(s.kvs, s.kv, n * la, m->st);
}

// hy_attn_core: scores (BF16, times 1 / sqrt(qk)), softmax with the sinks, the latent sum. Keys of position j: K (token t from
// s.kvs when t >= pos0, else cache).
void hy_attn_core(stbl_model *m, const HyLayer &W, int n, int pos0, const uint16_t *cache, int ring, const HyKeys &K) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const int qk = h.nope + h.rope;
    if (s.eager) {  // STBL_HY_EAGER: unabsorbed, the value side and the gate into s.ao (hy_attn_post skips its up-projection)
        stbl_hy_eager_scores(s.scores, s.lds, s.q, s.qab, W.kv_b.w, cache, ring, s.kvs, pos0, &K, n, W.heads, h.nope, h.rope, h.vdim,
                             h.kv_rank, 1.f / sqrtf((float)qk), m->st);
        stbl_hy_attn_softmax(s.scores, s.lds, W.sinks, &K, n, W.heads, m->st);
        stbl_hy_eager_value_gate(s.ao, s.scores, s.lds, W.kv_b.w, s.gatev, cache, ring, s.kvs, pos0, &K, n, W.heads, h.nope, h.rope,
                                 h.vdim, h.kv_rank, m->st);
        return;
    }
    stbl_hy_attn_scores(s.scores, s.lds, s.qab, cache, ring, s.kvs, pos0, &K, n, W.heads, h.kv_rank, h.rope, 1.f / sqrtf((float)qk), m->st);
    stbl_hy_attn_softmax(s.scores, s.lds, W.sinks, &K, n, W.heads, m->st);
    stbl_hy_attn_value(s.olat, s.scores, s.lds, cache, ring, s.kvs, pos0, &K, n, W.heads, h.kv_rank, h.rope, m->st);
}

// hy_attn_post: the value up-projection times the gate, o_proj, post_proj_norm into out [n][dim]; with S_out also the iHC post
// S_out = bf16(post * out + S_in) (STBL_FUSE bit 1: with the norm in one launch).
void hy_attn_post(stbl_model *m, const HyLayer &W, int n, float *out, float *S_out = nullptr, const float *S_in = nullptr,
                  const float *post = nullptr) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const Cfg &c = m->c;
    if (s.q4_now) {  // STBL_HY_SCOUT_Q4: on the MXFP4 copies
        stbl_hy_vup_gate_q4(s.ao, s.olat, W.q4[kQ4KVb].w, W.q4[kQ4KVb].s, s.gatev, n, W.heads, h.nope, h.vdim, h.kv_rank, m->st);
        hy_q4_gemv1(m, W.q4[kQ4O], s.up, s.ao, n);
    } else {
        if (!s.eager) stbl_hy_attn_vup_gate(s.ao, s.olat, W.kv_b.w, s.gatev, n, W.heads, h.nope, h.vdim, h.kv_rank, m->st);
        gemv_n(m, W.o, s.up, s.ao, n, true);
    }
    if (S_out && (m->fuse & 1)) {
        stbl_hy_norm_post(out, S_out, S_in, s.up, W.proj_norm, post, c.hc, c.dim, c.eps, n, m->st);
        return;
    }
    stbl_hy_rms_norm(out, c.dim, s.up, c.dim, W.proj_norm, n, c.dim, c.eps, m->st);
    if (S_out) stbl_hy_ihc_post(S_out, S_in, out, post, c.hc, c.dim, n, m->st);
}

// The compressed indexer of an indexed layer for positions pos0 .. pos0 + n - 1 (_mask_unrecalled_tokens): every position's
// index key token_key_norm(token_key_projection(x)) appended (BF16); the groups this forward completes pooled (pool_groups +
// RoPE at the group's start); for each position q past dense_max - 1 (the reference runs the indexer once the keys outnumber
// candidate_topk: kv_length = q + 1 > dense_max) its queries (query_projection of q_resid, RoPE at q), head weights
// (head_weight_projection(x) * (heads * dim)^-0.5), the scores of the q / ratio groups before its own, and the group_topk - 1
// best (stbl_index_topk: ascending, ties to the lower group); its own group is attended in full (up to q).
// write false (the scout's own, STBL_HY_SCOUT_OWN): no token keys or pooled groups written (the groups this forward completes
// keep what the cache holds), and no token-key projection.
void hy_indexer(stbl_model *m, HyLayer &W, int n, int pos0, bool write = true) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const float eps = m->c.eps;
    int ns[kMaxPos] = {}, most = 0;
    for (int j = 0; j < n; j++) {
        const int q = pos0 + j;
        ns[j] = q >= h.dense_max ? q / h.ratio : 0;
        most = std::max(most, ns[j]);
        W.picked[j] = ns[j] > 0;
    }
    // the token keys, and the head weights when a position scores groups: both read x (STBL_GEMV_MERGE bit 8: one launch)
    const bool pair = write && most && (m->gmerge & 8);
    if (write) {
        if (pair) hy_gemv_pair(m, 8, W.idx_tk, s.itk, W.idx_hw, s.ihw, s.x, n);
        else gemv_n(m, W.idx_tk, s.itk, s.x, n, true);
        stbl_hy_rms_norm(s.itk, h.idx_dim, s.itk, h.idx_dim, W.idx_tknorm, n, h.idx_dim, eps, m->st);
        stbl_hy_to_bf16(W.tk + (size_t)pos0 * h.idx_dim, s.itk, n * h.idx_dim, m->st);
        const int g0 = pos0 / h.ratio, g1 = (pos0 + n) / h.ratio;  // groups whose last position is in this forward
        stbl_pool4_keys(W.gk, W.tk, g0, g1 - g0, W.idx_kvp, W.idx_kgp, W.idx_ape, W.idx_knorm, eps, hy_table(m, true), h.rope, m->st);
    }
    if (!most) return;
    gemv_n(m, W.idx_q, s.iq, s.qr, n, true);
    stbl_rope_il(s.iq, (size_t)h.idx_heads * h.idx_dim, n, h.idx_heads, h.idx_dim, h.idx_dim - h.rope, h.rope, hy_table(m, true), pos0, m->st);
    if (!pair) gemv_n(m, W.idx_hw, s.ihw, s.x, n, true);
    stbl_hy_scale(s.ihw, (float)(pow((double)h.idx_heads, -0.5) * pow((double)h.idx_dim, -0.5)), n * h.idx_heads, m->st);
    stbl_group_score(s.gscore, s.glds, s.iq, s.ihw, W.gk, ns, most, n, h.idx_heads, m->st);
    for (int j = 0; j < n; j++)
        if (ns[j]) stbl_index_topk(W.picks + (size_t)j * (h.group_topk - 1), s.gscore + (size_t)j * s.glds, ns[j], h.group_topk - 1, 0, m->st);
}

// Position q's keys (of a forward from pos0): a sliding layer's window, an indexed layer's dense range or recalled groups.
void hy_keys(const HyCfg &h, const HyLayer &W, int j, int q, HyKeys &K) {
    K.ng[j] = 0, K.grp[j] = nullptr, K.own[j] = 0;
    if (!W.sparse) {
        K.lo[j] = std::max(0, q - h.window + 1), K.nk[j] = q - K.lo[j] + 1;
    } else if (!W.picked[j]) {
        K.lo[j] = 0, K.nk[j] = q + 1;
    } else {
        K.ng[j] = h.group_topk - 1, K.grp[j] = W.picks + (size_t)j * (h.group_topk - 1);
        K.own[j] = q / h.ratio * h.ratio, K.lo[j] = 0;
        K.nk[j] = 4 * K.ng[j] + (q - K.own[j] + 1);
    }
}

// Layer il's attention of n positions from pos0 on s.x into out; then their rows go into the layer's cache (with log: a
// sliding layer's ring rows logged first in a multi-position forward, core/state_list.cu state_undo; the layer-wise prefill
// writes the positions in order and logs nothing).
// The position-dependent middle (front part 1): RoPE, the indexer, the keys, the attention, the cache writes.
// write false (the scout's own, STBL_HY_SCOUT_OWN): the cache and the layer's picks left as they are (the picks in sc_picks).
void hy_attention_mid(stbl_model *m, int il, int n, int pos0, bool log, bool write = true) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    HyLayer &W = s.layer[il];
    const int la = h.kv_rank + h.rope;
    hy_mm_tables(m, pos0 / h.ratio * h.ratio, pos0 + n);  // images: the rows from the first group's start (its pooled key)
    hy_attn_rope(m, W, n, pos0, W.sparse);
    if (!write) {
        int *const picks = W.picks;
        bool picked[kMaxPos];
        std::copy(W.picked, W.picked + kMaxPos, picked);
        W.picks = s.sc_picks;
        if (W.sparse) hy_indexer(m, W, n, pos0, false);
        HyKeys K = {};
        for (int j = 0; j < n; j++) hy_keys(h, W, j, pos0 + j, K);
        hy_attn_core(m, W, n, pos0, W.kv, W.sparse ? 0 : h.window, K);
        W.picks = picks;
        std::copy(picked, picked + kMaxPos, W.picked);
        return;
    }
    if (W.sparse) hy_indexer(m, W, n, pos0);
    HyKeys K = {};
    for (int j = 0; j < n; j++) hy_keys(h, W, j, pos0 + j, K);
    hy_attn_core(m, W, n, pos0, W.kv, W.sparse ? 0 : h.window, K);
    if (W.sparse) {
        CK(cudaMemcpyAsync(W.kv + (size_t)pos0 * la, s.kvs, (size_t)n * la * 2, cudaMemcpyDeviceToDevice, m->st));
    } else {
        for (int j = 0; j < n; j++) {
            if (log) state_undo(m, il, pos0 + j, j, StateKind::kRing);
            CK(cudaMemcpyAsync(W.kv + (size_t)((pos0 + j) % h.window) * la, s.kvs + (size_t)j * la, (size_t)la * 2,
                               cudaMemcpyDeviceToDevice, m->st));
        }
    }
}

// A forward replaying CUDA graphs (STBL_FUSE bit 1): a layer's whole attention reads the position from m->d_pos, so it runs
// inside front's second graph segment (hy_attention_graph) instead of as part 1's plain launches; part 1 only makes the host's
// records (a sliding layer's ring undo records: stbl_win_write saves the rows into the ring's undo area, core/state_list.h; an
// indexed layer's picked flags). An indexed layer's segment depends on how far the positions are (hy_sparse_variant, the
// recipe's graph_variant): 0 no position scores groups yet; 1 / 2 the group scores' grid bound kGroupBound[v] groups; 3 past
// that: plain launches.
constexpr int kGroupBound[3] = {0, 4096, 32768};
// A sliding layer's: 1 once its last position has kKeyForm keys or more (the scores' and weighted sum's form follows the key
// count; a captured graph keeps one form).
constexpr int kKeyForm = 384;
uint32_t hy_sparse_variant(const stbl_model *m, const HyLayer &W) {
    const HyCfg &h = hy_of(m)->c;
    if (hy_of(m)->slots) return 3;  // sequence slots: the segments without the attention (no graph holds a slot's cache addresses)
    const int64_t last = m->pos + std::max(m->batch_n, 1) - 1;
    if (!W.sparse) return last + 1 >= kKeyForm;
    if (last < h.dense_max) return 0;
    return last / h.ratio < kGroupBound[1] ? 1 : last / h.ratio < kGroupBound[2] ? 2 : 3;
}
bool hy_graph_attn(const stbl_model *m, const HyLayer &W) {
    return m->graph_now && (m->fuse & 1) && !hy_of(m)->eager && (W.sparse ? hy_sparse_variant(m, W) < 3 : W.undo_ring != nullptr && !hy_of(m)->slots);
}

// hy_indexer with the positions from the device (the same steps and arithmetic; no host counts).
void hy_indexer_graph(stbl_model *m, HyLayer &W, int n) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const float eps = m->c.eps;
    const int *dp = (const int *)m->d_pos;
    const uint32_t v = hy_sparse_variant(m, W);
    const bool pair = v > 0 && (m->gmerge & 8);
    if (pair) hy_gemv_pair(m, 8, W.idx_tk, s.itk, W.idx_hw, s.ihw, s.x, n);
    else gemv_n(m, W.idx_tk, s.itk, s.x, n, true);
    stbl_hy_rms_norm(s.itk, h.idx_dim, s.itk, h.idx_dim, W.idx_tknorm, n, h.idx_dim, eps, m->st);
    stbl_hy_tk_write(W.tk, s.itk, dp, n, h.idx_dim, m->st);
    stbl_pool4_keys_dev(W.gk, W.tk, dp, n, W.idx_kvp, W.idx_kgp, W.idx_ape, W.idx_knorm, eps, s.rope_idx, h.rope, m->st);
    if (!v) return;
    gemv_n(m, W.idx_q, s.iq, s.qr, n, true);
    stbl_rope_il_dev(s.iq, (size_t)h.idx_heads * h.idx_dim, n, h.idx_heads, h.idx_dim, h.idx_dim - h.rope, h.rope, s.rope_idx, dp, m->st);
    if (!pair) gemv_n(m, W.idx_hw, s.ihw, s.x, n, true);
    stbl_hy_scale(s.ihw, (float)(pow((double)h.idx_heads, -0.5) * pow((double)h.idx_dim, -0.5)), n * h.idx_heads, m->st);
    stbl_group_score_dev(s.gscore, s.glds, s.iq, s.ihw, W.gk, dp, h.dense_max, kGroupBound[v], n, h.idx_heads, m->st);
    stbl_hy_index_topk_dev(W.picks, s.gscore, s.glds, dp, h.dense_max, h.ratio, h.group_topk - 1, n, m->st);
}

// write false (the stall-time guess's form, sliding layers): the ring rows are not written. The attention only reads the cache
// (its own rows come from kvs, and every ring write follows every read), so its output is the same, and there is nothing to
// put back.
void hy_attention_graph(stbl_model *m, int il, int n, bool write = true) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    HyLayer &W = s.layer[il];
    const int la = h.kv_rank + h.rope, *dp = (const int *)m->d_pos;
    stbl_hy_attn_rope(s.qab, s.kv, s.kvs, W.sparse ? s.rope_idx : s.rope_swa, dp, 0, n, W.heads, h.kv_rank, h.rope, m->st);
    HyKeys K = {};
    K.dpos = dp;
    if (W.sparse) {  // the forms: the one-chain scores, the one-chain weighted sum (up to dense_max keys)
        hy_indexer_graph(m, W, n);
        K.dense_max = h.dense_max, K.gng = h.group_topk - 1, K.picks = W.picks;
        K.nk[0] = 1, K.nk[1] = h.dense_max;
    } else {  // the forms by the window's key count on this side of kKeyForm
        K.win = h.window;
        K.nk[0] = K.nk[1] = hy_sparse_variant(m, W) ? h.window : kKeyForm - 1;
    }
    hy_attn_core(m, W, n, 0, W.kv, W.sparse ? 0 : h.window, K);
    if (write)  // the rows into the ring (its undo area first) or appended at the positions
        stbl_win_write((float *)W.kv, W.sparse ? m->ctx : h.window, (const float *)s.kvs, !W.sparse && n > 1 ? W.undo_ring : nullptr, dp, 0, n,
                       la / 2, m->st);
}

void hy_attention_at(stbl_model *m, int il, int n, int pos0, float *out, bool log, float *S_out = nullptr, const float *S_in = nullptr,
                     const float *post = nullptr, bool write = true) {
    HyState &s = *hy_of(m);
    mark(m, T_ATTN);
    hy_attn_pre(m, s.layer[il], s.x, n);
    hy_attention_mid(m, il, n, pos0, log, write);
    hy_attn_post(m, s.layer[il], n, out, S_out, S_in, post);
    mark(m, T_HC);
}
