// Hy4-flash's layer-wise prefill: the steps of an attention front that a run of many positions shares (res_copy_pf.cu, the exact
// front; prefill_tc.cu, STBL_PF_FAST=4's), each value bit for bit the per-group step's (groups of kMaxPos positions, attn_mla.cu).
// Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, before models/hy_v4_flash/res_copy_pf.cu.

// Whether the current sequence holds an image: its RoPE rows are made per group of kMaxPos positions (images.cu hy_mm_tables).
bool hy_pf_images(const stbl_model *m) {
    const HyMm *mx = g_hy_mm_on.load(std::memory_order_relaxed) ? hy_mm(m) : nullptr;
    return mx && mx->on;
}

// hy_indexer (write true) but for the top-k, of n <= kMaxPos positions from pos0 on s.x / s.qr: the token keys, the groups completed
// pooled, and the positions' group scores into gs (row j at gs + j * lds).
void hy_pf_index_scores(stbl_model *m, HyLayer &W, int n, int pos0, float *gs, size_t lds) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const float eps = m->c.eps;
    int ns[kMaxPos] = {}, most = 0;
    for (int j = 0; j < n; j++) {
        const int q = pos0 + j;
        ns[j] = q >= h.dense_max ? q / h.ratio : 0;
        most = std::max(most, ns[j]);
    }
    const bool pair = most && (m->gmerge & 8);
    if (pair) hy_gemv_pair(m, 8, W.idx_tk, s.itk, W.idx_hw, s.ihw, s.x, n);
    else gemv_n(m, W.idx_tk, s.itk, s.x, n, true);
    stbl_hy_rms_norm(s.itk, h.idx_dim, s.itk, h.idx_dim, W.idx_tknorm, n, h.idx_dim, eps, m->st);
    stbl_hy_to_bf16(W.tk + (size_t)pos0 * h.idx_dim, s.itk, n * h.idx_dim, m->st);
    const int g0 = pos0 / h.ratio, g1 = (pos0 + n) / h.ratio;  // groups whose last position is among these
    stbl_pool4_keys(W.gk, W.tk, g0, g1 - g0, W.idx_kvp, W.idx_kgp, W.idx_ape, W.idx_knorm, eps, hy_table(m, true), h.rope, m->st);
    if (!most) return;
    gemv_n(m, W.idx_q, s.iq, s.qr, n, true);
    stbl_rope_il(s.iq, (size_t)h.idx_heads * h.idx_dim, n, h.idx_heads, h.idx_dim, h.idx_dim - h.rope, h.rope, hy_table(m, true), pos0, m->st);
    if (!pair) gemv_n(m, W.idx_hw, s.ihw, s.x, n, true);
    stbl_hy_scale(s.ihw, (float)(pow((double)h.idx_heads, -0.5) * pow((double)h.idx_dim, -0.5)), n * h.idx_heads, m->st);
    stbl_group_score(gs, lds, s.iq, s.ihw, W.gk, ns, most, n, h.idx_heads, m->st);
}

// hy_indexer of the run pos0 .. pos0 + n - 1 (x [n][dim], qr [n][q_rank]): the groups of kMaxPos in order, the top-k of up to gr of
// their rows (a multiple of kMaxPos) in one launch; gs [gr][lds] the scores, the picks into pk [n][group_topk - 1]. Every group's keys
// are written before a later group scores them, as in the per-group order. The last group's picks and flags go where hy_indexer leaves
// them (the draft head reads the last position's).
void hy_pf_index_run(stbl_model *m, HyLayer &W, int n, int pos0, float *x, float *qr, float *gs, size_t lds, int gr, int *pk) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const int kp = h.group_topk - 1;
    struct Keep {
        HyState &s;
        float *x, *qr;
        ~Keep() { s.x = x, s.qr = qr; }
    } keep{s, s.x, s.qr};
    for (int c0 = 0; c0 < n; c0 += gr) {
        const int cn = std::min(gr, n - c0);
        for (int g = c0; g < c0 + cn; g += kMaxPos) {
            s.x = x + (size_t)g * m->c.dim, s.qr = qr + (size_t)g * h.q_rank;
            hy_pf_index_scores(m, W, std::min(kMaxPos, n - g), pos0 + g, gs + (size_t)(g - c0) * lds, lds);
        }
        if (pos0 + c0 + cn > h.dense_max)
            stbl_pf_topk_xb(pk + (size_t)c0 * kp, kp, gs, lds, pos0 + c0, cn, h.ratio, h.dense_max, kp, m->st);
    }
    const int last = (n - 1) / kMaxPos * kMaxPos, cl = n - last, a = std::max(0, h.dense_max - (pos0 + last));
    for (int j = 0; j < cl; j++) W.picked[j] = j >= a;
    if (a < cl) HY_RES_CK(cudaMemcpyAsync(W.picks + (size_t)a * kp, pk + (size_t)(last + a) * kp, (size_t)(cl - a) * kp * 4, cudaMemcpyDeviceToDevice, m->st));
}

// hy_attention_mid (log false) of n <= kMaxPos positions whose indexer hy_pf_index_run has run (an indexed layer: their picks at pk):
// RoPE on s.qab / s.kv, the attention into s.olat, the rows into the cache.
void hy_pf_mid(stbl_model *m, int il, int n, int pos0, int *pk) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    HyLayer &W = s.layer[il];
    const int la = h.kv_rank + h.rope;
    hy_attn_rope(m, W, n, pos0, W.sparse);
    HyKeys K = {};
    if (W.sparse) {
        int *const picks = W.picks;
        bool picked[kMaxPos];
        std::copy(W.picked, W.picked + kMaxPos, picked);
        W.picks = pk;
        for (int j = 0; j < n; j++) W.picked[j] = pos0 + j >= h.dense_max;
        for (int j = 0; j < n; j++) hy_keys(h, W, j, pos0 + j, K);
        W.picks = picks;
        std::copy(picked, picked + kMaxPos, W.picked);
    } else {
        for (int j = 0; j < n; j++) hy_keys(h, W, j, pos0 + j, K);
    }
    hy_attn_core(m, W, n, pos0, W.kv, W.sparse ? 0 : h.window, K);
    if (W.sparse) HY_RES_CK(cudaMemcpyAsync(W.kv + (size_t)pos0 * la, s.kvs, (size_t)n * la * 2, cudaMemcpyDeviceToDevice, m->st));
    else stbl_hy_tc_ring(W.kv, s.kvs, pos0, h.window, la, n, m->st);
}
