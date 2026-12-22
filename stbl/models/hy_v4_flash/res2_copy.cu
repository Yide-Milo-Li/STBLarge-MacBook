// STBL_F12_RES, the first batch of the rest of the resident matrices (models/hy_v4_flash/load.cu hy_weights, dfly.cu's load
// copied below): the shared expert's gate / up / down, routed_expert_down_proj / up_proj, Engram's key_projs and value_proj, layer
// 0's dense gate / up, and the draft head's q_b / linear_gate / o_proj, its MLP and the fusion's and hidden correction's matrices
// (q_a / kv_a stay BF16: on their shapes the wv12 kernel was not faster, wvshape 11-29), each in its wv12 form when the directory's
// manifest names it (else BF16), computed by stbl_gemv_wv_f12 bit for bit as the BF16 matrices. A manifest that names any of them makes the load swap the
// recipe for HyRes2Recipe after the layers (hy_res2_close; the HyResRecipe made at the start lives on inside it, its attention
// copies still the forwards'); one without them (the attention's 126 matrices) leaves everything as before: hy_linear for these
// matrices, hy_res_close, HyResRecipe.
// Each copy below is its original but for the names of the copies it calls and the products with these matrices: gemv_n(...,
// true) through hy_gemv, gemv_n(..., false) through hy_res2_gemv, hy_gemv_pair through hy_res2_pair, stbl_pf_strided through
// hy_res2_pf (res2_copy_pf.cu), each of which takes either form; CK is HY_RES_CK. scripts/f12/check_res2_copy.py checks them line
// for line. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after res_copy.cu.

// y = W x (n columns, outputs rounded to BF16 when round_out) of a matrix in either form (Linear::type kHyWv12 or BF16):
// hy_gemv's, with the rounding a parameter (Engram's products are not rounded).
void hy_res2_gemv(stbl_model *m, const Linear &l, float *y, const float *x, int n, bool round_out) {
    if (l.type != kHyWv12) return gemv_n(m, l, y, x, n, round_out);
    const uint16_t *esc = (const uint16_t *)((const uint8_t *)l.s + (size_t)l.rows * wv12::kRec);
    if (!stbl_gemv_wv_f12(y, l.w, l.s, esc, x, (size_t)l.k, l.rows, l.k, round_out ? 1 : 0, n, m->st))
        throw std::runtime_error("STBL_F12_RES: a shape or alignment the wv12 kernel does not cover");
}

// hy_gemv_pair (attn_mla.cu) when both are BF16 (its merged launch); with either packed, one hy_gemv each.
void hy_res2_pair(stbl_model *m, int bit, const Linear &A, float *ya, const Linear &Bm, float *yb, const float *x, int n) {
    if (A.type != kHyWv12 && Bm.type != kHyWv12) return hy_gemv_pair(m, bit, A, ya, Bm, yb, x, n);
    hy_gemv(m, A, ya, x, n);
    hy_gemv(m, Bm, yb, x, n);
}

// Any of an Engram layer's five products packed.
bool hy_res2_eng_packed(const HyLayer &W) {
    bool p = W.eng_value.type == kHyWv12;
    for (int q = 0; q < 4; q++) p = p || W.eng_key[q].type == kHyWv12;
    return p;
}

// After the draft head's load (HyRes2Recipe::drafter): the draft head's part of the manifest taken, its sample check, its line.
void hy_res2_close_draft(stbl_model *m, HyResIo *r) {
    if (!r || !hy_res_io_part_n(r, "model.dfly_layers.")) return;
    char err[1024];
    if (!hy_res_io_close_part(r, &m->f, "model.dfly_layers.", 1, err, sizeof err)) throw std::runtime_error(err);
}

// Copy of hy_engram_on (engram.cu): with any of the layer's five packed, the five products through hy_res2_gemv (unrounded, as
// gemv_n(..., false)) one launch each; all five BF16: the original, its merged launches (hy_engram_merged). Its name, HY_RES_CK.
void hy_res2_engram_on(stbl_model *m, int il, int n, float *S, const uint8_t *stage, const char *mask_) {
    if (!hy_res2_eng_packed(hy_of(m)->layer[il])) return hy_engram_on(m, il, n, S, stage, mask_);  // all BF16: the original (its merged launches)
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const HyLayer &W = s.layer[il];
    const float eps = 1.1920928955078125e-07f;
    const int per = (h.eng_ngram - 1) * h.eng_heads;
    const size_t D = c.dim, H = (size_t)c.hc * c.dim;
    HY_RES_CK(cudaMemcpyAsync(s.eng_raw, stage, (size_t)n * per * h.eng_hd * 2, cudaMemcpyHostToDevice, m->st));
    stbl_hy_engram_embed(s.eng_emb, s.eng_raw, W.eng_hnorm, n, per, h.eng_hd, h.eng_fp8, m->st);
    for (int q = 0; q < c.hc; q++) {
        float *k = s.eng_k + (size_t)q * n * D, *kn = s.eng_kn + (size_t)q * n * D, *qn = s.eng_qn + (size_t)q * n * D;
        hy_res2_gemv(m, W.eng_key[q], k, s.eng_emb, n, false);
        stbl_hy_add_bf16(k, k, W.eng_key_b[q], c.dim, n * c.dim, m->st);
        stbl_hy_rms_norm_fused(kn, D, k, D, W.eng_nkey + q * D, 0, n, c.dim, eps, m->st);
        stbl_hy_rms_norm_fused(qn, D, S + q * D, H, W.eng_nquery + q * D, 0, n, c.dim, eps, m->st);
    }
    hy_res2_gemv(m, W.eng_value, s.eng_v, s.eng_emb, n, false);
    stbl_hy_add_bf16(s.eng_v, s.eng_v, W.eng_value_b, c.dim, n * c.dim, m->st);
    stbl_hy_rms_norm_fused(s.eng_main, D, s.eng_v, D, nullptr, 0, n, c.dim, eps, m->st);
    stbl_hy_mul_bf16(s.eng_main, s.eng_main, W.eng_gamma, c.dim, n * c.dim, m->st);
    hy_engram_gate_of(m, W, n, S, mask_);
}

// Copy of hy_engram (engram.cu): hy_res2_engram_on for hy_engram_on.
void hy_res2_engram(stbl_model *m, int il, int n) {
    HyState &s = *hy_of(m);
    const int per = (s.c.eng_ngram - 1) * s.c.eng_heads;
    mark(m, T_ENGRAM);
    if (s.eng_read.valid()) s.eng_read.get();  // rethrows a failed read
    else if (s.eng_ring.ur) row_reap(s.eng_ring, s.layer[il].engram);
    hy_res2_engram_on(m, il, n, m->h, s.eng_stage + (size_t)s.layer[il].engram * kMaxPos * per * s.c.eng_hd * 2, s.eng_mask.data());
    mark(m, T_HC);
}

// Copy of hy_res_guess_check (res_copy.cu), its name (the copy below calls it).
void hy_res2_guess_check(stbl_model *m, int t, int n) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[t];
    const size_t nx = (size_t)n * c.dim, nr = (size_t)n * c.hc * c.dim, np = (size_t)n * c.hc;
    HY_RES_CK(cudaStreamSynchronize(m->st));
    std::vector<float> a = to_host(m, m->sp_xn, (int)nx), ar = to_host(m, s.sp_res, (int)nr), ap = to_host(m, s.post, (int)np);
    hy_mixes(m, s.pre, s.post, m->h, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, n);
    hy_pre_norm(m, s.x, m->t0, m->h, s.pre, W.in_norm, n);
    guess_save(m, t, m->pos, n);
    hy_res_attention_at(m, t, n, m->pos, s.sp_sub, false, s.sp_res, m->h, s.post, true);
    guess_restore(m);
    hy_mixes(m, s.pre, s.post, s.sp_res, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, n);
    hy_pre_norm(m, m->sp_xn, m->t0, s.sp_res, s.pre, W.post_norm, n);
    HY_RES_CK(cudaStreamSynchronize(m->st));
    const std::vector<float> b = to_host(m, m->sp_xn, (int)nx), br = to_host(m, s.sp_res, (int)nr), bp = to_host(m, s.post, (int)np);
    const bool same = !memcmp(a.data(), b.data(), nx * 4) && !memcmp(ar.data(), br.data(), nr * 4) && !memcmp(ap.data(), bp.data(), np * 4);
    s.guess_checks[0]++, s.guess_checks[1] += !same;
    if (!same || s.guess_checks[0] % 200 == 0)
        fprintf(stderr, "stbl: STBL_HY_GUESS_CHECK: %lld guesses compared, %lld differ%s\n", (long long)s.guess_checks[0],
                (long long)s.guess_checks[1], same ? "" : " (this one: layer differs)");
}

// Copy of hy_res_guess_front (res_copy.cu): hy_res2_engram and hy_res2_guess_check for hy_engram and hy_res_guess_check.
void hy_res2_guess_front(stbl_model *m, int t, int n, bool q4) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[t];
    float *const h = m->h, *const t0 = m->t0, *const pre = s.pre, *const post = s.post, *const up = s.up;
    m->h = m->sp_h, m->t0 = s.sp_t0, s.pre = s.sp_pre, s.post = s.sp_post, s.up = s.sp_up;
    s.q4_now = q4;
    if (!W.sparse && hy_graph_attn(m, W)) {  // a sliding layer in a forward replaying graphs: the whole guess as one graph segment on sp_st
        if (W.engram >= 0) hy_res2_engram(m, t, n);  // plain launches (its padding mask is a kernel argument)
        // keyed apart from the forward's segments
        const uint64_t key = gkey(m, t, n, 0) | 1ull << 62 | (q4 ? 1ull << 60 : 0);
        graph_part(m, key, [&] {
            hy_mixes(m, s.pre, s.post, m->h, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, n);
            hy_pre_norm(m, s.x, m->t0, m->h, s.pre, W.in_norm, n);
            hy_res_attn_pre(m, W, s.x, n);
            hy_attention_graph(m, t, n, false);
            hy_res_attn_post(m, W, n, s.sp_sub, s.sp_res, m->h, s.post);
            hy_mixes(m, s.pre, s.post, s.sp_res, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, n);
            hy_pre_norm(m, m->sp_xn, m->t0, s.sp_res, s.pre, W.post_norm, n);
        });
        if (s.guess_check) hy_res2_guess_check(m, t, n);
        s.q4_now = false;
        m->h = h, m->t0 = t0, s.pre = pre, s.post = post, s.up = up;
        return;
    }
    if (W.engram >= 0) hy_res2_engram(m, t, n);
    hy_mixes(m, s.pre, s.post, m->h, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, n);
    hy_pre_norm(m, s.x, m->t0, m->h, s.pre, W.in_norm, n);
    guess_save(m, t, m->pos, n);
    hy_res_attention_at(m, t, n, m->pos, s.sp_sub, false, s.sp_res, m->h, s.post, true);
    guess_restore(m);
    hy_mixes(m, s.pre, s.post, s.sp_res, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, n);
    hy_pre_norm(m, m->sp_xn, m->t0, s.sp_res, s.pre, W.post_norm, n);
    s.q4_now = false;
    m->h = h, m->t0 = t0, s.pre = pre, s.post = post, s.up = up;
}

class HyRes2Recipe final : public Recipe {
    HyRecipe r;                   // everything but the callers below goes to the recipe itself
    std::unique_ptr<Recipe> was;  // the HyResRecipe the load started with (its load was running when hy_res2_close swapped): its attention

   public:
    explicit HyRes2Recipe(std::unique_ptr<Recipe> w) : was(std::move(w)) {}
    void front(stbl_model *m, int il, int n, int part) override { was->front(m, il, n, part); }  // HyResRecipe's (q_a / kv_a stay BF16)
    void guess_front(stbl_model *m, int t, int n) override;
    void pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override { was->pf_front(m, p, il, j0, sn, n); }  // the same
    const char *name() const override { return r.name(); }
    void meta(CkptMeta &g, const std::string &dir) const override { r.meta(g, dir); }
    void load(stbl_model *m, const CkptMeta &g, LoadStep step) override { r.load(m, g, step); }
    LayerKind layer_kind(const stbl_model *m, int il) const override { return r.layer_kind(m, il); }
    void dense_ffn(stbl_model *m, int il, const float *x, int n) override;
    int expert_width(const stbl_model *m) const override { return r.expert_width(m); }
    const float *expert_input(stbl_model *m, int il, const float *x, int n) override;
    void expert_combine(stbl_model *m, int il, const float *routed, const float *shared, float *out, int n) override;
    RouterSpec router(const CkptMeta &g) const override { return r.router(g); }
    void begin(stbl_model *m, const int *tokens, int n) override { r.begin(m, tokens, n); }
    void begin_late(stbl_model *m, int n) override { r.begin_late(m, n); }
    void layer_input(stbl_model *m, int il, int n) override {  // copy of HyRecipe::layer_input (recipe.cu): hy_res2_engram
        if (hy_of(m)->layer[il].engram >= 0) hy_res2_engram(m, il, n);
    }
    bool dump_before_input() const override { return r.dump_before_input(); }
    void shared_ffn(stbl_model *m, int il, const float *x, int n) override;
    bool lookahead(const stbl_model *m) const override { return r.lookahead(m); }
    uint32_t graph_variant(const stbl_model *m, int il) const override { return r.graph_variant(m, il); }
    const float *lookahead_input(stbl_model *m, int il, const float *res, int n) override { return r.lookahead_input(m, il, res, n); }
    bool guesses() const override { return r.guesses(); }
    void guess_back(stbl_model *m, int il, const float *sum, int n) override { r.guess_back(m, il, sum, n); }
    void state(stbl_model *m, StateList &s) const override { r.state(m, s); }
    const ExpertOp &expert_op(int il) const override { return r.expert_op(il); }
    void back(stbl_model *m, int il, int n) override { r.back(m, il, n); }
    void final_hidden(stbl_model *m, int n) override { r.final_hidden(m, n); }
    void pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) override { r.pf_alloc(m, p, a); }
    void pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) override { r.pf_begin(m, p, tokens, n); }
    void pf_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;     // models/hy_v4_flash/res2_copy_pf.cu
    void pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) override;           // the same
    bool pf_dense_layers() const override { return r.pf_dense_layers(); }
    void pf_dense(stbl_model *m, PfState &p, int il, int j0, int sn) override;            // the same
    bool pf_combines() const override { return r.pf_combines(); }
    void pf_combine(stbl_model *m, PfState &p, int il, int j0, int sn) override;          // the same
    void pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) override { r.pf_back(m, p, il, j0, sn); }
    void pf_final(stbl_model *m, PfState &p, int j) override { r.pf_final(m, p, j); }
    void pf_end(stbl_model *m, PfState &p, bool ok) override { r.pf_end(m, p, ok); }
    bool pf_sched_default(const stbl_model *m) const override { return r.pf_sched_default(m); }
    std::unique_ptr<Drafter> drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) override;
    void close(stbl_model *m) override { r.close(m); }
    double load_reserve_gib(const stbl_model *m, const std::string &dir) const override { return r.load_reserve_gib(m, dir); }
    bool pf_devtmp_default() const override { return r.pf_devtmp_default(); }
    bool pf_auto_default() const override { return r.pf_auto_default(); }
};

// Copy of HyResRecipe::guess_front (res_copy.cu): hy_res2_guess_front for hy_res_guess_front.
void HyRes2Recipe::guess_front(stbl_model *m, int t, int n) { hy_res2_guess_front(m, t, n, hy_q4_use(m, t)); }

// Copy of HyRecipe::dense_ffn (recipe.cu): the products through hy_gemv (gate and up may be packed; down stays BF16).
void HyRes2Recipe::dense_ffn(stbl_model *m, int il, const float *x, int n) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[il];
    mark(m, T_SHARED);
    hy_gemv(m, W.d_gate, s.dg, x, n);
    hy_gemv(m, W.d_up, s.du, x, n);
    stbl_silu_mul_bf16(s.dg, s.dg, s.du, n * s.c.dense_inter, m->st);
    hy_gemv(m, W.d_down, s.up, s.dg, n);
    stbl_hy_rms_norm(m->sub, c.dim, s.up, c.dim, W.fc2_norm, n, c.dim, c.eps, m->st);
}

// Copy of HyRecipe::shared_ffn (recipe.cu): hy_res2_pair for hy_gemv_pair, down through hy_gemv.
void HyRes2Recipe::shared_ffn(stbl_model *m, int il, const float *x, int n) {
    const Cfg &c = m->c;
    const Layer &l = m->L[il];
    hy_res2_pair(m, 2, l.sh_w1, m->moe_g, l.sh_w3, m->moe_u, x, n);  // STBL_GEMV_MERGE bit 2: w1 and w3 in one launch
    stbl_silu_mul_bf16(m->moe_mid, m->moe_g, m->moe_u, n * c.inter, m->st);
    hy_gemv(m, l.sh_w2, m->moe_out, m->moe_mid, n);
}

// Copy of HyRecipe::expert_input (recipe.cu): routed_expert_down_proj through hy_gemv.
const float *HyRes2Recipe::expert_input(stbl_model *m, int il, const float *x, int n) {
    HyState &s = *hy_of(m);
    float *lat = m->sp_st && m->st == m->sp_st ? s.sp_lat : s.lat;
    hy_gemv(m, s.layer[il].lat_down, lat, x, n);
    return lat;
}

// Copy of HyRecipe::expert_combine (recipe.cu): routed_expert_up_proj through hy_gemv.
void HyRes2Recipe::expert_combine(stbl_model *m, int il, const float *routed, const float *shared, float *out, int n) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[il];
    hy_gemv(m, W.lat_up, s.up, routed, n);
    if (m->fuse & 2) {  // the add and combine_output_norm in one launch
        stbl_hy_add_norm(out, s.up, s.up, shared, W.combine_norm, c.dim, c.eps, n, m->st);
        return;
    }
    stbl_hy_add_bf16(s.up, s.up, shared, 0, n * c.dim, m->st);
    stbl_hy_rms_norm(out, c.dim, s.up, c.dim, W.combine_norm, n, c.dim, c.eps, m->st);
}

// Copy of HyDrafter (dfly.cu), its name: the draft head whose matrices may be packed (its blocks and head_input below).
class HyRes2Drafter final : public Drafter {
   public:
    std::vector<HyDflyLayer> L;
    std::vector<int> targets;  // main layers whose latent KV and recalled groups draft layer i reads
    int mask_id = 0, inter = 0;
    float *enorm = nullptr, *hnorm = nullptr, *fgate = nullptr, *c_hnorm = nullptr, *c_enorm = nullptr, *fin_norm = nullptr;
    Linear eh, cg, cu, cd;
    // buffers: the main model's final hidden states of its last forward [kMaxPos][dim]; the block's embeddings, stream, residual,
    // sublayer input / output [kMaxPos][dim]; the MLP's [kMaxPos][inter]; the block's hidden states [kMaxPos][dim]; the draft
    // context (the embedding of the token before the next draft) [dim]; the correction's [2 dim] and [dim] x 4; a zero bias
    float *hfin = nullptr, *emb = nullptr, *h = nullptr, *res = nullptr, *xb = nullptr, *ob = nullptr, *mg = nullptr, *mu = nullptr;
    float *hid = nullptr, *prev = nullptr, *cat = nullptr, *t1 = nullptr, *t2 = nullptr, *t3 = nullptr, *zero = nullptr;
    uint16_t *row_d = nullptr;  // an embedding row read from the drive, on the device
    uint8_t *row_h = nullptr;   // pinned
    bool have = false;          // hfin holds the last forward's rows
    // after a layer-wise prefill (pf_end): hfin row 0 is its last position's, and the target layers' picks of that position are
    // in row pf_row (the prefill's last group of kMaxPos positions); a forward clears it
    bool pf_done = false;
    int pf_row = 0;

    const char *name() const override { return "dfly"; }
    int block() const override { return 5; }
    int ctx_dim() const override { return 0; }
    const float *ctx_dev() const override { return prev; }
    bool serial_head() const override { return true; }

    // Embedding row of a token on the host into dst [dim] (fp32 BF16 values): the resident table's row, or read from the drive.
    void embed_host(stbl_model *m, int token, float *dst) {
        const int dim = m->c.dim;
        if (m->emb.fd[0] < 0) return stbl_embed(dst, m->embed, token, dim, 1, m->st);
        HY_RES_CK(cudaStreamSynchronize(m->st));  // the pinned row is reused
        if (!row_read(m->emb, (uint64_t)token, row_h)) throw std::runtime_error("embedding row read failed");
        HY_RES_CK(cudaMemcpyAsync(row_d, row_h, (size_t)dim * 2, cudaMemcpyHostToDevice, m->st));
        stbl_hy_from_bf16(dst, row_d, dim, m->st);
    }

    void on_final_hidden(stbl_model *m, int n) override {
        HY_RES_CK(cudaMemcpyAsync(hfin, m->xn, (size_t)n * m->c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
        have = true, pf_done = false;
    }
    void sync(stbl_model *m) override { have = pf_done = false; }  // a loaded state or a reset: nothing until a forward
    void pf_end(stbl_model *m, PfState &p, int n) override;  // models/hy_v4_flash/res2_copy_pf.cu

    void blocks(stbl_model *m, int token, int n, int shift) override;
    void features(stbl_model *m, int n) override { HY_RES_CK(cudaStreamSynchronize(m->st)); }
    void ctx_token(stbl_model *m, int token) override { embed_host(m, token, prev); }
    void ctx_draft(stbl_model *m, const int *dev_id) override {
        if (m->emb.fd[0] < 0) return stbl_embed_dev(prev, m->embed, dev_id, m->c.dim, m->st);
        int id;
        HY_RES_CK(cudaMemcpyAsync(&id, dev_id, sizeof id, cudaMemcpyDeviceToHost, m->st));
        HY_RES_CK(cudaStreamSynchronize(m->st));
        embed_host(m, id, prev);
    }
    const float *bias(stbl_model *m) override { return zero; }
    float confidence(int k, const float *ctx) const override { return 0.f; }
    void head_input(stbl_model *m, int k) override;
};

// Copy of HyDrafter::blocks (dfly.cu): hy_res_attn_pre / hy_res_attn_post (res_copy.cu) for hy_attn_pre / hy_attn_post, hy_res2_pair for
// hy_gemv_pair, the other products through hy_gemv, HY_RES_CK.
void HyRes2Drafter::blocks(stbl_model *m, int token, int n, int shift) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyCfg &hc = s.c;
    // the whole block whatever n (a batched round's share may be fewer drafts): draft k reads block positions 0 .. k + 1 only (causal)
    if (shift || n < 1 || n > block()) throw std::runtime_error("dfly: drafts come from its 6-position block only");
    if (!have || (!pf_done && m->batch_n < 1)) throw std::runtime_error("dfly: no final hidden state of the last forward");
    // the last kept position: row batch_n - 1 of the last forward (after its rollback), or the layer-wise prefill's last
    const int B = block() + 1, anchor = m->pos, row = pf_done ? 0 : m->batch_n - 1, prow = pf_done ? pf_row : row, q = anchor - 1;
    if (anchor + B > m->ctx) throw std::runtime_error("context full");
    const size_t D = c.dim;
    for (int j = 0; j < B; j++) embed_host(m, j ? mask_id : token, emb + j * D);
    // mtp_fusion (slot 0): e0 + gate * eh_proj([enorm(e0); hnorm(h_target)])
    const bool fz = m->fuse & 1;  // STBL_FUSE bit 1: the norm pairs in one launch, the residual adds with their norms
    if (fz) stbl_hy_rms_norm2(cat, D, emb, D, enorm, c.dim, cat + D, D, hfin + (size_t)row * D, D, hnorm, c.dim, 1, c.eps, m->st);
    else {
        stbl_hy_rms_norm(cat, D, emb, D, enorm, 1, c.dim, c.eps, m->st);
        stbl_hy_rms_norm(cat + D, D, hfin + (size_t)row * D, D, hnorm, 1, c.dim, c.eps, m->st);
    }
    hy_gemv(m, eh, t1, cat, 1);
    stbl_hy_mul_bf16(t1, t1, fgate, 0, c.dim, m->st);
    stbl_hy_add_bf16(h, emb, t1, 0, c.dim, m->st);
    HY_RES_CK(cudaMemcpyAsync(h + D, emb + D, (size_t)(B - 1) * D * 4, cudaMemcpyDeviceToDevice, m->st));
    hy_mm_tables(m, anchor / hc.ratio * hc.ratio, anchor + B);  // images in the sequence: the block's rows (text after the last image)
    for (size_t i = 0; i < L.size(); i++) {
        const HyDflyLayer &y = L[i];
        const HyLayer &T = s.layer[targets[i]];
        if (i && fz) {  // h + res into res (h is next written by the attention's residual add) and its norm
            stbl_hy_add_norm(xb, res, h, res, y.in_norm, c.dim, c.eps, B, m->st);
        } else {
            if (i) stbl_hy_add_bf16(h, h, res, 0, B * c.dim, m->st);
            HY_RES_CK(cudaMemcpyAsync(res, h, (size_t)B * D * 4, cudaMemcpyDeviceToDevice, m->st));
            stbl_hy_rms_norm(xb, D, h, D, y.in_norm, B, c.dim, c.eps, m->st);
        }
        hy_res_attn_pre(m, y.at, xb, B);
        hy_attn_rope(m, y.at, B, anchor, true);
        HyKeys K = {};
        for (int j = 0; j < B; j++) {  // history_tokens(recall of the last kept position) + the block causally
            if (!T.picked[prow]) {
                K.lo[j] = 0, K.nk[j] = anchor + j + 1;
            } else {
                K.ng[j] = hc.group_topk - 1, K.grp[j] = T.picks + (size_t)prow * (hc.group_topk - 1);
                K.own[j] = q / hc.ratio * hc.ratio;
                K.nk[j] = 4 * K.ng[j] + (anchor + j - K.own[j] + 1);
            }
        }
        hy_attn_core(m, y.at, B, anchor, T.kv, 0, K);
        hy_res_attn_post(m, y.at, B, ob);
        if (fz) {  // ob + res into res (h is next written by the FFN) and its norm
            stbl_hy_add_norm(xb, res, ob, res, y.post_norm, c.dim, c.eps, B, m->st);
        } else {
            stbl_hy_add_bf16(h, ob, res, 0, B * c.dim, m->st);
            HY_RES_CK(cudaMemcpyAsync(res, h, (size_t)B * D * 4, cudaMemcpyDeviceToDevice, m->st));
            stbl_hy_rms_norm(xb, D, h, D, y.post_norm, B, c.dim, c.eps, m->st);
        }
        hy_res2_pair(m, 2, y.g, mg, y.u, mu, xb, B);
        stbl_silu_mul_bf16(mg, mg, mu, B * inter, m->st);
        hy_gemv(m, y.d, h, mg, B);
    }
    if (fz) {
        stbl_hy_add_norm(hid, h, h, res, fin_norm, c.dim, c.eps, B, m->st);
        return;
    }
    stbl_hy_add_bf16(h, h, res, 0, B * c.dim, m->st);
    stbl_hy_rms_norm(hid, D, h, D, fin_norm, B, c.dim, c.eps, m->st);
}

// Copy of HyDrafter::head_input (dfly.cu): hy_res2_pair for hy_gemv_pair, down through hy_gemv.
void HyRes2Drafter::head_input(stbl_model *m, int k) {
    const Cfg &c = m->c;
    const size_t D = c.dim;
    const float *hk = hid + (size_t)(k + 1) * D;
    if (m->fuse & 1) stbl_hy_rms_norm2(cat, D, hk, D, c_hnorm, c.dim, cat + D, D, prev, D, c_enorm, c.dim, 1, c.eps, m->st);
    else {
        stbl_hy_rms_norm(cat, D, hk, D, c_hnorm, 1, c.dim, c.eps, m->st);
        stbl_hy_rms_norm(cat + D, D, prev, D, c_enorm, 1, c.dim, c.eps, m->st);
    }
    hy_res2_pair(m, 2, cg, t1, cu, t2, cat, 1);
    stbl_silu_mul_bf16(t1, t1, t2, cg.rows, m->st);
    hy_gemv(m, cd, t3, t1, 1);
    stbl_hy_add_bf16(m->xn + (size_t)k * D, hk, t3, 0, c.dim, m->st);
}

// Copy of HyRecipe::drafter (dfly.cu): HyRes2Drafter; the matrices through hy_res2_linear on the directory read again (q_a, kv_a
// and kv_b_proj stay BF16), the draft head's part of the manifest checked at the end.
std::unique_ptr<Drafter> HyRes2Recipe::drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const HyCfg &h = hy_of(m)->c;
    auto d = std::make_unique<HyRes2Drafter>();
    const std::unique_ptr<HyResIo, void (*)(HyResIo *)> rd(hy_res_open(m), hy_res_io_free);  // the draft head's matrices (hy_res2_close left them)
    const int layers = (int)g.u32("dfly_num_hidden_layers"), qk = h.nope + h.rope, la = h.kv_rank + h.rope;
    for (uint64_t v : g.uints("dfly_target_kv_layers")) d->targets.push_back((int)v);
    const std::vector<uint64_t> idx = g.uints("dfly_target_index_layer");
    if ((int)d->targets.size() != layers || std::vector<uint64_t>(d->targets.begin(), d->targets.end()) != idx)
        throw std::runtime_error("dfly: target KV and index layers differ");
    for (int t : d->targets)
        if (t < 0 || t >= c.layers || !h.sparse[t]) throw std::runtime_error("dfly: target layer " + std::to_string(t) + " is not indexed");
    if (g.strs("dfly_mtp_fusion") != std::vector<std::string>{"slot0"} || !g.u32("dfly_enable_hidden_correction") ||
        g.u32("dfly_target_index_topk") != (uint32_t)h.dense_max || g.u32("dfly.num_speculative_tokens") != (uint32_t)d->block())
        throw std::runtime_error("dfly: unexpected draft configuration");
    d->mask_id = (int)g.u32("dfly_mask_token_id");
    const std::string P = "model.dfly_layers.";
    d->L.resize(layers);
    for (int i = 0; i < layers; i++) {
        HyDflyLayer &y = d->L[i];
        const std::string b = P + std::to_string(i) + ".", a = b + "self_attn.";
        y.at.sparse = true, y.at.heads = h.heads_sparse;
        y.at.q_a = hy_linear(f, a + "q_a_proj", h.q_rank, c.dim);
        y.at.q_a_norm = upload_f32(f, a + "q_a_layernorm.weight");
        y.at.q_b = hy_res2_linear(rd.get(), f, a + "q_b_proj", y.at.heads * qk, h.q_rank);
        y.at.kv_a = hy_linear(f, a + "kv_a_proj_with_mqa", la, c.dim);
        y.at.kv_a_norm = upload_f32(f, a + "kv_a_layernorm.weight");
        y.at.kv_b = hy_linear(f, a + "kv_b_proj", y.at.heads * (h.nope + h.vdim), h.kv_rank);
        y.at.gate = hy_res2_linear(rd.get(), f, a + "linear_gate", y.at.heads * h.vdim, c.dim);
        y.at.o = hy_res2_linear(rd.get(), f, a + "o_proj", c.dim, y.at.heads * h.vdim);
        y.at.proj_norm = upload_f32(f, a + "post_proj_norm.weight");
        y.at.sinks = upload_f32(f, a + "learnable_sink_param");  // BF16 in the checkpoint, widened (vLLM keeps it in fp32)
        y.in_norm = upload_f32(f, b + "input_layernorm.weight");
        y.post_norm = upload_f32(f, b + "post_attention_layernorm.weight");
        d->inter = (int)need(f, b + "mlp.gate_proj.weight").dims[1];
        y.g = hy_res2_linear(rd.get(), f, b + "mlp.gate_proj", d->inter, c.dim);
        y.u = hy_res2_linear(rd.get(), f, b + "mlp.up_proj", d->inter, c.dim);
        y.d = hy_res2_linear(rd.get(), f, b + "mlp.down_proj", c.dim, d->inter);
    }
    d->enorm = upload_f32(f, P + "mtp_fusion.enorm.weight");
    d->hnorm = upload_f32(f, P + "mtp_fusion.hnorm.weight");
    d->fgate = upload_f32(f, P + "mtp_fusion.gate");
    d->eh = hy_res2_linear(rd.get(), f, P + "mtp_fusion.eh_proj", c.dim, 2 * c.dim);
    d->c_hnorm = upload_f32(f, P + "hidden_correction.hidden_norm.weight");
    d->c_enorm = upload_f32(f, P + "hidden_correction.embed_norm.weight");
    d->cg = hy_res2_linear(rd.get(), f, P + "hidden_correction.gate_proj", c.dim, 2 * c.dim);
    d->cu = hy_res2_linear(rd.get(), f, P + "hidden_correction.up_proj", c.dim, 2 * c.dim);
    d->cd = hy_res2_linear(rd.get(), f, P + "hidden_correction.down_proj", c.dim, c.dim);
    d->fin_norm = upload_f32(f, P + "final_norm.weight");
    const size_t NP = kMaxPos, D = c.dim;
    d->hfin = dalloc(NP * D), d->emb = dalloc(NP * D), d->h = dalloc(NP * D), d->res = dalloc(NP * D);
    d->xb = dalloc(NP * D), d->ob = dalloc(NP * D), d->hid = dalloc(NP * D);
    d->mg = dalloc(NP * d->inter), d->mu = dalloc(NP * d->inter);
    d->prev = dalloc(D), d->cat = dalloc(2 * D), d->t1 = dalloc(D), d->t2 = dalloc(D), d->t3 = dalloc(D);
    d->zero = dalloc(c.vocab);
    d->row_d = (uint16_t *)dalloc(D / 2);
    HY_RES_CK(cudaMallocHost(&d->row_h, D * 2));
    d->cal.ext = d->block();  // no longer block than the one it was trained on (STBL_DRAFT_EXT)
    // conf auto's acceptance curve P = sigmoid(a + b x margin) (DFly has no confidence output), fitted on prompts kept apart
    // from every evaluation sample: scripts/prompts_train.json less 5 on the same topics as the 13 speed samples or the
    // ablation's held-out ones, 91 prompts x 192 tokens, every draft verified (fitted 11-22: 14911 drafts, log loss
    // 0.4637; the withdrawn cal2 curve -1.3518 / 0.5692, fitted on 10 of the speed samples, 0.4659; DSpark's 0.4742)
    d->cal.mg_w[0] = 0.0, d->cal.mg_w[1] = -1.1732, d->cal.mg_w[2] = 0.5639;
    hy_res2_close_draft(m, rd.get());
    return d;
}

// name's matrix (rows x k) in its wv12 form when the manifest names it (hy_res_linear: a mat line, or a skip line's BF16), else
// hy_linear's BF16 one; no directory (STBL_F12_RES off): hy_linear.
Linear hy_res2_linear(HyResIo *r, const StDir &f, const std::string &name, int rows, int k) {
    if (!r || !hy_res_io_has(r, name.c_str())) return hy_linear(f, name, rows, k);
    return hy_res_linear(r, f, name, rows, k);
}

// Any of the main model's matrices of the batch in its wv12 form.
bool hy_res2_packed(const stbl_model *m) {
    const HyState &s = *hy_of(m);
    for (int il = 0; il < m->c.layers; il++) {
        const HyLayer &W = s.layer[il];
        const Layer &l = m->L[il];
        const Linear *a[7] = {&W.d_gate, &W.d_up, &l.sh_w1, &l.sh_w3, &l.sh_w2, &W.lat_down, &W.lat_up};
        for (const Linear *x : a)
            if (x->type == kHyWv12) return true;
        if (W.engram >= 0 && hy_res2_eng_packed(W)) return true;
    }
    return false;
}

// After the layers (hy_weights): a manifest without the batch: hy_res_close as before. With it: every matrix of the manifest but the
// draft head's taken (those are its load's: HyRes2Recipe::drafter, which does not run without STBL_DSPARK), the sample check and
// the line, then HyRes2Recipe for the recipe (the switch is on, so the recipe is the HyResRecipe hy_v4_flash_recipe made).
void hy_res2_close(stbl_model *m, HyResIo *r) {
    if (!r || (!hy_res2_packed(m) && !hy_res_io_part_n(r, "model.dfly_layers."))) return hy_res_close(m, r);
    char err[1024];
    if (!hy_res_io_close_part(r, &m->f, "model.dfly_layers.", 0, err, sizeof err)) throw std::runtime_error(err);
    if (!hy_res_on()) throw std::runtime_error("STBL_F12_RES: a directory without the switch on");
    std::unique_ptr<Recipe> was = std::move(m->recipe);
    m->recipe = std::make_unique<HyRes2Recipe>(std::move(was));
    fprintf(stderr, "stbl: STBL_F12_RES: the first batch of the rest in the manifest: the shared expert, the latent projections, Engram, layer 0's "
            "gate / up and the draft head's matrices it names read in their wv12 form\n");
}
