// STBL_F12_RES (default on; models/hy_v4_flash/load.cu): every layer's linear_gate, q_b_proj and o_proj resident in their wv12
// form (core/wv12_format.h), computed by stbl_gemv_wv_f12 bit for bit as the BF16 matrices. The recipe's factory
// (hy_v4_flash_recipe, recipe.cu) makes HyResRecipe when the switch is on, HyRecipe when it is off: the forwards reach the
// copies below through the recipe's own virtual calls, chosen at load, and with the switch off the original functions run,
// their text and code untouched. Each copy is its original but for the products with the three matrices (gemv_n -> hy_gemv)
// and the names of the copies it calls; scripts/f12/check_res_copy.py checks them line for line. The draft head (dfly.cu) keeps
// the originals: its own matrices stay BF16. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

// y = W x (n columns, outputs rounded to BF16) for the attention's three matrices: one in its wv12 form (Linear::type kHyWv12)
// through stbl_gemv_wv_f12, bit for bit what the BF16 matrix gives; one the converter left BF16 (a skip line) through gemv_n.
void hy_gemv(stbl_model *m, const Linear &l, float *y, const float *x, int n) {
    if (l.type != kHyWv12) return gemv_n(m, l, y, x, n, true);
    const uint16_t *esc = (const uint16_t *)((const uint8_t *)l.s + (size_t)l.rows * wv12::kRec);
    if (!stbl_gemv_wv_f12(y, l.w, l.s, esc, x, (size_t)l.k, l.rows, l.k, 1, n, m->st))
        throw std::runtime_error("STBL_F12_RES: a shape or alignment the wv12 kernel does not cover");
}

// Copy of hy_attn_pre (attn_mla.cu): linear_gate and q_b_proj through hy_gemv (3 lines), its name.
void hy_res_attn_pre(stbl_model *m, const HyLayer &W, const float *x, int n) {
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
    hy_gemv(m, W.gate, s.gatev, x, n);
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
        hy_gemv(m, W.q_b, s.q, s.qr, n);
    } else {
        stbl_hy_rms_norm(s.qr, h.q_rank, s.qa, h.q_rank, W.q_a_norm, n, h.q_rank, m->c.eps, m->st);
        hy_gemv(m, W.q_b, s.q, s.qr, n);
        if (!merged) gemv_n(m, W.kv_a, s.kv, x, n, true);
        stbl_hy_rms_norm(s.kv, la, s.kv, la, W.kv_a_norm, n, h.kv_rank, m->c.eps, m->st);
    }
    stbl_hy_q_absorb(s.qab, s.q, W.kv_b.w, n, W.heads, h.nope, h.rope, h.vdim, h.kv_rank, m->st);
}

// Copy of hy_attn_post (attn_mla.cu): o_proj through hy_gemv (1 line), its name.
void hy_res_attn_post(stbl_model *m, const HyLayer &W, int n, float *out, float *S_out = nullptr, const float *S_in = nullptr,
                  const float *post = nullptr) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const Cfg &c = m->c;
    if (s.q4_now) {  // STBL_HY_SCOUT_Q4: on the MXFP4 copies
        stbl_hy_vup_gate_q4(s.ao, s.olat, W.q4[kQ4KVb].w, W.q4[kQ4KVb].s, s.gatev, n, W.heads, h.nope, h.vdim, h.kv_rank, m->st);
        hy_q4_gemv1(m, W.q4[kQ4O], s.up, s.ao, n);
    } else {
        if (!s.eager) stbl_hy_attn_vup_gate(s.ao, s.olat, W.kv_b.w, s.gatev, n, W.heads, h.nope, h.vdim, h.kv_rank, m->st);
        hy_gemv(m, W.o, s.up, s.ao, n);
    }
    if (S_out && (m->fuse & 1)) {
        stbl_hy_norm_post(out, S_out, S_in, s.up, W.proj_norm, post, c.hc, c.dim, c.eps, n, m->st);
        return;
    }
    stbl_hy_rms_norm(out, c.dim, s.up, c.dim, W.proj_norm, n, c.dim, c.eps, m->st);
    if (S_out) stbl_hy_ihc_post(S_out, S_in, out, post, c.hc, c.dim, n, m->st);
}

// Copy of hy_attention_at (attn_mla.cu): hy_res_attn_pre / hy_res_attn_post for hy_attn_pre / hy_attn_post.
void hy_res_attention_at(stbl_model *m, int il, int n, int pos0, float *out, bool log, float *S_out = nullptr, const float *S_in = nullptr,
                     const float *post = nullptr, bool write = true) {
    HyState &s = *hy_of(m);
    mark(m, T_ATTN);
    hy_res_attn_pre(m, s.layer[il], s.x, n);
    hy_attention_mid(m, il, n, pos0, log, write);
    hy_res_attn_post(m, s.layer[il], n, out, S_out, S_in, post);
    mark(m, T_HC);
}

class HyResRecipe final : public Recipe {
    HyRecipe r;  // everything but the attention's three callers below goes to the recipe itself

   public:
    void front(stbl_model *m, int il, int n, int part) override;
    void guess_front(stbl_model *m, int t, int n) override;
    void pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;  // models/hy_v4_flash/res_copy_pf.cu
    const char *name() const override { return r.name(); }
    void meta(CkptMeta &g, const std::string &dir) const override { r.meta(g, dir); }
    void load(stbl_model *m, const CkptMeta &g, LoadStep step) override { r.load(m, g, step); }
    LayerKind layer_kind(const stbl_model *m, int il) const override { return r.layer_kind(m, il); }
    void dense_ffn(stbl_model *m, int il, const float *x, int n) override { r.dense_ffn(m, il, x, n); }
    int expert_width(const stbl_model *m) const override { return r.expert_width(m); }
    const float *expert_input(stbl_model *m, int il, const float *x, int n) override { return r.expert_input(m, il, x, n); }
    void expert_combine(stbl_model *m, int il, const float *routed, const float *shared, float *out, int n) override { r.expert_combine(m, il, routed, shared, out, n); }
    RouterSpec router(const CkptMeta &g) const override { return r.router(g); }
    void begin(stbl_model *m, const int *tokens, int n) override { r.begin(m, tokens, n); }
    void begin_late(stbl_model *m, int n) override { r.begin_late(m, n); }
    void layer_input(stbl_model *m, int il, int n) override { r.layer_input(m, il, n); }
    bool dump_before_input() const override { return r.dump_before_input(); }
    void shared_ffn(stbl_model *m, int il, const float *x, int n) override { r.shared_ffn(m, il, x, n); }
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
    void pf_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override { r.pf_input(m, p, il, j0, sn, n); }
    void pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) override { r.pf_shared(m, p, il, j0, sn); }
    bool pf_dense_layers() const override { return r.pf_dense_layers(); }
    void pf_dense(stbl_model *m, PfState &p, int il, int j0, int sn) override { r.pf_dense(m, p, il, j0, sn); }
    bool pf_combines() const override { return r.pf_combines(); }
    void pf_combine(stbl_model *m, PfState &p, int il, int j0, int sn) override { r.pf_combine(m, p, il, j0, sn); }
    void pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) override { r.pf_back(m, p, il, j0, sn); }
    void pf_final(stbl_model *m, PfState &p, int j) override { r.pf_final(m, p, j); }
    void pf_end(stbl_model *m, PfState &p, bool ok) override { r.pf_end(m, p, ok); }
    bool pf_sched_default(const stbl_model *m) const override { return r.pf_sched_default(m); }
    std::unique_ptr<Drafter> drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) override { return r.drafter(m, g, slot); }
    void close(stbl_model *m) override { r.close(m); }
    double load_reserve_gib(const stbl_model *m, const std::string &dir) const override { return r.load_reserve_gib(m, dir); }
    bool pf_devtmp_default() const override { return r.pf_devtmp_default(); }
    bool pf_auto_default() const override { return r.pf_auto_default(); }
};

// Copy of HyRecipe::front (recipe.cu): hy_res_attn_pre / hy_res_attn_post for hy_attn_pre / hy_attn_post.
void HyResRecipe::front(stbl_model *m, int il, int n, int part) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[il];
    if (part == 0) {
        mark(m, T_HC);
        if (s.post_def) {  // the last layer's ffn_hc post, then attn_hc's mixes, in one launch
            s.post_def = false;
            stbl_hy_ihc_post_mixes(m->h, m->res, m->sub, s.pre, s.post, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, c.hc, c.dim, c.eps,
                                   s.c.hc_eps, s.c.hc_mag, n, hy_mix_scr(m), m->st);
        } else {
            hy_mixes(m, s.pre, s.post, m->h, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, n);
        }
        hy_pre_norm(m, s.x, m->t0, m->h, s.pre, W.in_norm, n);
        mark(m, T_ATTN);
        hy_res_attn_pre(m, W, s.x, n);
    } else if (part == 1) {
        if (!hy_graph_attn(m, W)) return hy_attention_mid(m, il, n, m->pos, true);
        HyLayer &Wm = s.layer[il];
        for (int j = 0; j < n; j++) {
            if (Wm.sparse) Wm.picked[j] = m->pos + j >= s.c.dense_max;  // as hy_indexer (the draft head reads them)
            else state_undo(m, il, m->pos + j, j, StateKind::kRing, true);  // the ring's writer saves the rows
        }
    } else {
        if (hy_graph_attn(m, W)) hy_attention_graph(m, il, n);
        hy_res_attn_post(m, W, n, m->sub, m->res, m->h, s.post);  // and attn_hc's post into res
        mark(m, T_HC);
        hy_mixes(m, s.pre, s.post, m->res, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, n);
        hy_pre_norm(m, m->xn, m->t0, m->res, s.pre, W.post_norm, n);
    }
}

// Copy of hy_guess_check (recipe.cu): hy_res_attention_at for hy_attention_at.
void hy_res_guess_check(stbl_model *m, int t, int n) {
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

// Copy of hy_guess_front (recipe.cu): hy_res_attn_pre / hy_res_attn_post, hy_res_attention_at, hy_res_guess_check for
// hy_attn_pre / hy_attn_post, hy_attention_at, hy_guess_check.
void hy_res_guess_front(stbl_model *m, int t, int n, bool q4) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[t];
    float *const h = m->h, *const t0 = m->t0, *const pre = s.pre, *const post = s.post, *const up = s.up;
    m->h = m->sp_h, m->t0 = s.sp_t0, s.pre = s.sp_pre, s.post = s.sp_post, s.up = s.sp_up;
    s.q4_now = q4;
    if (!W.sparse && hy_graph_attn(m, W)) {  // a sliding layer in a forward replaying graphs: the whole guess as one graph segment on sp_st
        if (W.engram >= 0) hy_engram(m, t, n);  // plain launches (its padding mask is a kernel argument)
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
        if (s.guess_check) hy_res_guess_check(m, t, n);
        s.q4_now = false;
        m->h = h, m->t0 = t0, s.pre = pre, s.post = post, s.up = up;
        return;
    }
    if (W.engram >= 0) hy_engram(m, t, n);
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

// Copy of HyRecipe::guess_front (recipe.cu): hy_res_guess_front for hy_guess_front.
void HyResRecipe::guess_front(stbl_model *m, int t, int n) { hy_res_guess_front(m, t, n, hy_q4_use(m, t)); }

// hy_v4_flash_recipe's choice: HyResRecipe when STBL_F12_RES is on (1 or a directory) or not set (the default; without the
// directory beside the checkpoint the copies run on the BF16 matrices, hy_gemv's gemv_n path), else HyRecipe.
bool hy_res_on() {
    const char *v = getenv("STBL_F12_RES");
    return !v || !v[0] || strcmp(v, "0");
}
std::unique_ptr<Recipe> hy_res_recipe() { return std::make_unique<HyResRecipe>(); }
