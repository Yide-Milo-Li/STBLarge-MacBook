// The Hy4-flash recipe (core/recipe.h): tencent/Hy4-flash @ d88c9df, text only, greedy. A layer (HYV4FlashDecoderLayer.forward,
// Transformers PR #50903 c2ec850): Engram (4 layers) on the 4 streams; iHC (attn_hc) pre + input_layernorm; the attention
// (models/hy_v4_flash/attn_mla.cu); iHC post; iHC (ffn_hc) pre + post_attention_layernorm; layer 0's dense FFN with
// post_fc2_norm, or the LatentMoE (the core's sigmoid router on the full-width input, the shared expert, the routed experts on
// routed_expert_down_proj's latent input, routed_expert_up_proj, + shared, combine_output_norm); iHC post. After the last layer
// hc_head and model.norm give the output head's input (the fp32 lm_head is the core's BF16 head in fp32 arithmetic). The draft
// head is DFly (models/hy_v4_flash/dfly.cu).
// No stall-time guess, no look-ahead lens; the layer-wise prefill in models/hy_v4_flash/prefill.cu; CUDA graphs over the
// position-independent front parts (STBL_GRAPH=0: plain launches). Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

class HyRecipe final : public Recipe {
   public:
    const char *name() const override { return "hy_v4_flash"; }
    void meta(CkptMeta &g, const std::string &dir) const override;          // models/hy_v4_flash/load.cu
    void load(stbl_model *m, const CkptMeta &g, LoadStep step) override;  // models/hy_v4_flash/load.cu
    LayerKind layer_kind(const stbl_model *m, int il) const override {
        return hy_of(m)->c.dense[il] ? LayerKind::kDense : LayerKind::kMoE;
    }
    void dense_ffn(stbl_model *m, int il, const float *x, int n) override;
    int expert_width(const stbl_model *m) const override { return hy_of(m)->c.xw; }
    const float *expert_input(stbl_model *m, int il, const float *x, int n) override;
    void expert_combine(stbl_model *m, int il, const float *routed, const float *shared, float *out, int n) override;
    RouterSpec router(const CkptMeta &g) const override;
    void begin(stbl_model *m, const int *tokens, int n) override;
    void begin_late(stbl_model *m, int n) override;
    void layer_input(stbl_model *m, int il, int n) override {
        if (hy_of(m)->layer[il].engram >= 0) hy_engram(m, il, n);
    }
    bool dump_before_input() const override { return true; }  // STBL_DUMP: the reference's layer output (Engram adds at the input)
    void front(stbl_model *m, int il, int n, int part) override;
    void shared_ffn(stbl_model *m, int il, const float *x, int n) override;
    bool lookahead(const stbl_model *m) const override { return hy_of(m)->lens; }
    uint32_t graph_variant(const stbl_model *m, int il) const override { return hy_sparse_variant(m, hy_of(m)->layer[il]); }
    const float *lookahead_input(stbl_model *m, int il, const float *res, int n) override;
    bool guesses() const override { return true; }
    void guess_back(stbl_model *m, int il, const float *sum, int n) override;
    void guess_front(stbl_model *m, int t, int n) override;
    void state(stbl_model *m, StateList &s) const override;
    const ExpertOp &expert_op(int il) const override { return kHyExpertOp; }
    void back(stbl_model *m, int il, int n) override;
    void final_hidden(stbl_model *m, int n) override;
    // the layer-wise prefill (models/hy_v4_flash/prefill.cu)
    void pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) override;
    void pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) override;
    void pf_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;
    void pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;
    void pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    bool pf_dense_layers() const override { return true; }
    void pf_dense(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    bool pf_combines() const override { return true; }
    void pf_combine(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void pf_final(stbl_model *m, PfState &p, int j) override;
    void pf_end(stbl_model *m, PfState &p, bool ok) override;
    bool pf_sched_default(const stbl_model *) const override { return true; }  // one slot order and read queue (core/prefill_pass.cu pf_sched)
    std::unique_ptr<Drafter> drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) override;  // models/hy_v4_flash/dfly.cu
    void close(stbl_model *m) override { hy_mm_close(m); }                                      // models/hy_v4_flash/images.cu
    double load_reserve_gib(const stbl_model *m, const std::string &dir) const override;        // models/hy_v4_flash/load.cu
    bool pf_devtmp_default() const override { return true; }
    // One pass of a 32,801-token prompt (STBL_PF_FAST=10) left the cache other experts than passes of 16384 did, and the decoding after it
    // missed more; from mode 4 the output follows the passes' length too (core/pf_auto.cu)
    bool pf_auto_default() const override { return false; }
};

// sigmoid scores in fp32 (the reference's fp32 router), top k of score + bias, w = s / (sum + 1e-20) * routed_scaling_factor on
// the routed experts' outputs (HYV4FlashTopkRouter.forward; norm_topk_prob true, one group). sum: topk_weights.sum(dim=-1) as
// torch adds the K fp32 weights on the GPU, a halving tree in the order torch.topk hands them over (SumRule::kPairTree;
// measured by test_hy4_ops.py: 0 differences against torch at 1 to 300 tokens on values over many binades).
RouterSpec HyRecipe::router(const CkptMeta &g) const {
    RouterSpec r;
    r.fn = ScoreFn::kSigmoid, r.norm = NormRule::kSum, r.at = WeightAt::kOnOutput;
    r.n_group = (int)g.u32("n_group"), r.topk_group = (int)g.u32("topk_group");
    r.scale = g.f32("routed_scaling_factor");
    r.sum_rule = SumRule::kPairTree;
    if (!g.u32("norm_topk_prob")) throw std::runtime_error("hy_v4_flash: norm_topk_prob false is not supported");
    return r;
}

// The tokens' history (Engram) and padding mask, their Engram rows read in the background, the embeddings into every copy of
// the stream (HYV4FlashTextModel.forward: inputs_embeds expanded to hc_mult streams); the image tokens' features in their place
// (images.cu).
void HyRecipe::begin(stbl_model *m, const int *tokens, int n) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyMm *mx = hy_mm_begin(m);
    const int img = mx ? mx->img : -1, vid = mx ? mx->vid : -1;
    s.eng_mask.assign(n, 1);
    for (int j = 0; j < n; j++) {
        s.history.push_back(tokens[j]);
        // build_engram_inputs: the padding, image and video tokens own no n-gram
        s.eng_mask[j] = tokens[j] != s.c.eng_pad && tokens[j] != img && tokens[j] != vid;
    }
    s.n_last = n;
    s.post_def = false;
    if (!s.c.eng_layers.empty() && !s.eng_ring.ur) hy_engram_read(m, n);  // the threads start at once
    const size_t H = (size_t)c.hc * c.dim;
    embed_rows(m, tokens, n);
    for (int j = 0; j < n; j++) stbl_embed(m->h + j * H, m->embed, m->emb.fd[0] >= 0 ? j : tokens[j], c.dim, c.hc, m->st);
    if (mx && mx->mm) stbl_qv_mm_embed(mx->mm, m->h, m->pos, n, c.dim, c.hc, m->st);  // image tokens: their features (masked_scatter)
}

// STBL_ENGRAM_URING: the Engram batch once layer 0's front half is queued (as DeepSeek-V4.1's: submitted at the forward's start,
// its system calls delayed the first kernels).
void HyRecipe::begin_late(stbl_model *m, int n) {
    if (!hy_of(m)->c.eng_layers.empty() && hy_of(m)->eng_ring.ur && !hy_of(m)->conc) hy_engram_read(m, n);  // (a batched forward's: conc.cu)
}

// Part 0 (a graph segment): attn_hc and input_layernorm on the stream h, the attention's projections and absorbed query; part 1
// (plain launches: what depends on the position): RoPE, the indexer, the attention, the cache writes (a sliding layer's in
// a forward that replays graphs, and an indexed layer's up to hy_sparse_variant 2: only the host's records, its attention is
// part 2's, reading m->d_pos); part 2 (a graph segment):
// the value up-projection, gate, o_proj and post_proj_norm into sub, attn_hc's post into res, then ffn_hc and
// post_attention_layernorm on res into xn (the FFN input; the routers read it).
void HyRecipe::front(stbl_model *m, int il, int n, int part) {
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
        hy_attn_pre(m, W, s.x, n);
    } else if (part == 1) {
        if (!hy_graph_attn(m, W)) return hy_attention_mid(m, il, n, m->pos, true);
        HyLayer &Wm = s.layer[il];
        for (int j = 0; j < n; j++) {
            if (Wm.sparse) Wm.picked[j] = m->pos + j >= s.c.dense_max;  // as hy_indexer (the draft head reads them)
            else state_undo(m, il, m->pos + j, j, StateKind::kRing, true);  // the ring's writer saves the rows
        }
    } else {
        if (hy_graph_attn(m, W)) hy_attention_graph(m, il, n);
        hy_attn_post(m, W, n, m->sub, m->res, m->h, s.post);  // and attn_hc's post into res
        mark(m, T_HC);
        hy_mixes(m, s.pre, s.post, m->res, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, n);
        hy_pre_norm(m, m->xn, m->t0, m->res, s.pre, W.post_norm, n);
    }
}

// ffn_hc's post: the stream for the next layer into h. STBL_HY_POST_MIX=1 leaves it to the next layer's front, which does it in
// its mixes launch (stbl_hy_ihc_post_mixes), where nothing reads h in between: the next layer has no Engram step (layer_input
// adds to h) and STBL_DUMP is off. Off by default: in the engine that mixes launch took 17.8 us against 13.0 + 1.2 for the two
// (kprof, v4b), the streams being made again in each of its 72 blocks.
bool hy_post_defer(const stbl_model *m, int il) {
    static const bool on = [] {
        const char *e = getenv("STBL_HY_POST_MIX");
        return e && e[0] && atoi(e) != 0;
    }();
    return on && (m->fuse & 1) && !m->dump && il + 1 < m->c.layers && hy_of(m)->layer[il + 1].engram < 0;
}
void HyRecipe::back(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    if (hy_post_defer(m, il)) {
        hy_of(m)->post_def = true;
        return;
    }
    stbl_hy_ihc_post(m->h, m->res, m->sub, hy_of(m)->post, c.hc, c.dim, n, m->st);
}

// The stall-time guess: back's iHC post on the guess's sum (into sp_h; queued on the main stream before the guess starts, so
// post is still this layer's).
void HyRecipe::guess_back(stbl_model *m, int il, const float *sum, int n) {
    const Cfg &c = m->c;
    stbl_hy_ihc_post(m->sp_h, m->res, sum, hy_of(m)->post, c.hc, c.dim, n, m->st);
}

// Layer t's front half on sp_h into sp_xn, as layer_input and front do, on sp_st beside the main stream's experts, sum and back:
// the buffers those touch (pre, post, t0, o_proj's scratch up, res, sub) are swapped for the guess's own; the attention's
// scratch is shared (the main stream runs no attention until it has waited for the guess). The cache rows the attention writes
// are saved and put back (guess_save / guess_restore); it logs no undo records. The indexer's picks are rewritten by the real
// front before any read.
// STBL_HY_GUESS_CHECK=1 (diagnostic, synchronizes): after a guess in graph form, the same guess in plain launches on the same
// inputs; its outputs (the FFN input, the stream after the attention, the post coefficients) must be bit for bit equal.
void hy_guess_check(stbl_model *m, int t, int n) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[t];
    const size_t nx = (size_t)n * c.dim, nr = (size_t)n * c.hc * c.dim, np = (size_t)n * c.hc;
    CK(cudaStreamSynchronize(m->st));
    std::vector<float> a = to_host(m, m->sp_xn, (int)nx), ar = to_host(m, s.sp_res, (int)nr), ap = to_host(m, s.post, (int)np);
    hy_mixes(m, s.pre, s.post, m->h, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, n);
    hy_pre_norm(m, s.x, m->t0, m->h, s.pre, W.in_norm, n);
    guess_save(m, t, m->pos, n);
    hy_attention_at(m, t, n, m->pos, s.sp_sub, false, s.sp_res, m->h, s.post, true);
    guess_restore(m);
    hy_mixes(m, s.pre, s.post, s.sp_res, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, n);
    hy_pre_norm(m, m->sp_xn, m->t0, s.sp_res, s.pre, W.post_norm, n);
    CK(cudaStreamSynchronize(m->st));
    const std::vector<float> b = to_host(m, m->sp_xn, (int)nx), br = to_host(m, s.sp_res, (int)nr), bp = to_host(m, s.post, (int)np);
    const bool same = !memcmp(a.data(), b.data(), nx * 4) && !memcmp(ar.data(), br.data(), nr * 4) && !memcmp(ap.data(), bp.data(), np * 4);
    s.guess_checks[0]++, s.guess_checks[1] += !same;
    if (!same || s.guess_checks[0] % 200 == 0)
        fprintf(stderr, "stbl: STBL_HY_GUESS_CHECK: %lld guesses compared, %lld differ%s\n", (long long)s.guess_checks[0],
                (long long)s.guess_checks[1], same ? "" : " (this one: layer differs)");
}

// STBL_HY_SCOUT_Q4: whether the stall-time guess on layer t takes the MXFP4 copies (bit 2).
bool hy_q4_use(const stbl_model *m, int t) {
    const HyState &s = *hy_of(m);
    return (s.scout_q4 & 2) && s.layer[t].q4[0].w;
}

// Recipe::guess_front with the precision chosen: q4 the MXFP4 copies for the attention's matrices (hy_attn_pre / hy_attn_post),
// else the BF16 weights; the same buffers and steps either way.
void hy_guess_front(stbl_model *m, int t, int n, bool q4) {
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
            hy_attn_pre(m, W, s.x, n);
            hy_attention_graph(m, t, n, false);
            hy_attn_post(m, W, n, s.sp_sub, s.sp_res, m->h, s.post);
            hy_mixes(m, s.pre, s.post, s.sp_res, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, n);
            hy_pre_norm(m, m->sp_xn, m->t0, s.sp_res, s.pre, W.post_norm, n);
        });
        if (s.guess_check) hy_guess_check(m, t, n);
        s.q4_now = false;
        m->h = h, m->t0 = t0, s.pre = pre, s.post = post, s.up = up;
        return;
    }
    if (W.engram >= 0) hy_engram(m, t, n);
    hy_mixes(m, s.pre, s.post, m->h, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, n);
    hy_pre_norm(m, s.x, m->t0, m->h, s.pre, W.in_norm, n);
    guess_save(m, t, m->pos, n);
    hy_attention_at(m, t, n, m->pos, s.sp_sub, false, s.sp_res, m->h, s.post, true);
    guess_restore(m);
    hy_mixes(m, s.pre, s.post, s.sp_res, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, n);
    hy_pre_norm(m, m->sp_xn, m->t0, s.sp_res, s.pre, W.post_norm, n);
    s.q4_now = false;
    m->h = h, m->t0 = t0, s.pre = pre, s.post = post, s.up = up;
}
void HyRecipe::guess_front(stbl_model *m, int t, int n) { hy_guess_front(m, t, n, hy_q4_use(m, t)); }

// STBL_LENS: layer il + 1's router input estimated from res, the stream after layer il's attention: layer il + 1's FFN-site
// iHC pre mix (ffn_hc, the coefficients its router input is really mixed with) of res, then its FFN norm
// (post_attention_layernorm). The DeepSeek-V4.1 lens takes the next layer's attention-site mHC coefficients; for Hy4-flash
// the attention-site ones recall worse than no lens (top-16 recall a layer ahead: attention-site 62.8%, FFN-site 70.7%, no
// lens 63.8%; predictor/report.md v1, the reference's dumps). Own buffers (the main stream's pre / post are still this
// layer's, back reads post); queued on m->st inside moe_front.
const float *HyRecipe::lookahead_input(stbl_model *m, int il, const float *res, int n) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[il + 1];
    hy_mixes(m, s.lens_pre, s.lens_post, res, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, n);
    hy_pre_norm(m, s.lens_xn, s.lens_t0, res, s.lens_pre, W.post_norm, n);
    return s.lens_xn;
}

// HYV4FlashMLP with its post_fc2_norm (layer 0): down(silu(gate(x)) * up(x)), each BF16, into sub.
void HyRecipe::dense_ffn(stbl_model *m, int il, const float *x, int n) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[il];
    mark(m, T_SHARED);
    gemv_n(m, W.d_gate, s.dg, x, n, true);
    gemv_n(m, W.d_up, s.du, x, n, true);
    stbl_silu_mul_bf16(s.dg, s.dg, s.du, n * s.c.dense_inter, m->st);
    gemv_n(m, W.d_down, s.up, s.dg, n, true);
    stbl_hy_rms_norm(m->sub, c.dim, s.up, c.dim, W.fc2_norm, n, c.dim, c.eps, m->st);
}

// The shared expert (HYV4FlashMLP without post norm) on the full-width FFN input into moe_out.
void HyRecipe::shared_ffn(stbl_model *m, int il, const float *x, int n) {
    const Cfg &c = m->c;
    const Layer &l = m->L[il];
    hy_gemv_pair(m, 2, l.sh_w1, m->moe_g, l.sh_w3, m->moe_u, x, n);  // STBL_GEMV_MERGE bit 2: w1 and w3 in one launch
    stbl_silu_mul_bf16(m->moe_mid, m->moe_g, m->moe_u, n * c.inter, m->st);
    gemv_n(m, l.sh_w2, m->moe_out, m->moe_mid, n, true);
}

// routed_expert_down_proj(x): the routed experts' latent input [n][xw] (on the guess's stream, STBL_WAVE: its own buffer).
const float *HyRecipe::expert_input(stbl_model *m, int il, const float *x, int n) {
    HyState &s = *hy_of(m);
    float *lat = m->sp_st && m->st == m->sp_st ? s.sp_lat : s.lat;
    gemv_n(m, s.layer[il].lat_down, lat, x, n, true);
    return lat;
}

// HYV4FlashMoE.forward's end: routed_expert_up_proj(routed) + shared_experts(x), combine_output_norm (BF16 each).
void HyRecipe::expert_combine(stbl_model *m, int il, const float *routed, const float *shared, float *out, int n) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyLayer &W = s.layer[il];
    gemv_n(m, W.lat_up, s.up, routed, n, true);
    if (m->fuse & 2) {  // the add and combine_output_norm in one launch
        stbl_hy_add_norm(out, s.up, s.up, shared, W.combine_norm, c.dim, c.eps, n, m->st);
        return;
    }
    stbl_hy_add_bf16(s.up, s.up, shared, 0, n * c.dim, m->st);
    stbl_hy_rms_norm(out, c.dim, s.up, c.dim, W.combine_norm, n, c.dim, c.eps, m->st);
}

// HYV4FlashHyperHead (pre only) and model.norm: the output head's input into xn.
void HyRecipe::final_hidden(stbl_model *m, int n) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    hy_mixes(m, s.pre, nullptr, m->h, s.hc_head_fn, s.hc_head_scale, s.hc_head_base, c.hc, 0.f, n);
    hy_pre_norm(m, m->xn, m->t0, m->h, s.pre, m->out_norm, n);
}

// Every sliding layer's ring (BF16 rows: 2 per float); every indexed layer's latent KV, index keys (one row per position) and
// pooled group keys (one per ratio positions); the token history (Engram).
void HyRecipe::state(stbl_model *m, StateList &s) const {
    HyState &y = *hy_of(m);
    const HyCfg &h = y.c;
    const size_t la = (size_t)(h.kv_rank + h.rope) / 2;
    for (int il = 0; il < m->c.layers; il++) {
        HyLayer &W = y.layer[il];
        if (!W.sparse) {  // undo_ring: stbl_win_write's undo area (hy_attention_graph)
            s.e.push_back({StateKind::kRing, il, (float *)W.kv, la, h.window, 1, true, &W.undo_ring});
            continue;
        }
        s.e.push_back({StateKind::kAppend, il, (float *)W.kv, la, m->ctx});
        s.e.push_back({StateKind::kAppend, il, (float *)W.tk, (size_t)h.idx_dim / 2, m->ctx});
        s.e.push_back({StateKind::kAppend, il, W.gk, (size_t)h.idx_dim, m->ctx / h.ratio + 1, h.ratio});
    }
    s.hist = &hy_of(m)->history;
}

bool hy_res_on();                         // models/hy_v4_flash/res_copy.cu: STBL_F12_RES is on
std::unique_ptr<Recipe> hy_res_recipe();  // models/hy_v4_flash/res_copy.cu: HyResRecipe
std::unique_ptr<Recipe> hy_v4_flash_recipe() {
    if (hy_res_on()) return hy_res_recipe();
    return std::make_unique<HyRecipe>();
}
