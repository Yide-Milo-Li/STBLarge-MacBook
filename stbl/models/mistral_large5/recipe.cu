// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// Follows Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca, Copyright contributors to the vLLM project),
// Apache License 2.0: MistralLarge5ForCausalLM's arithmetic, rewritten in CUDA for this engine;
// this file is distributed under AGPL-3.0 with the rest of the repository.
// The NemoChonk-Nano recipe (core/recipe.h): mistralai/NemoChonk-Nano-95B-A7B-Preview @ 734979e, text only (no vision), greedy;
// its MTP draft head in mtp.cu. The arithmetic is the official's (Mistral's vLLM fork @ 16916ca, MistralLarge5ForCausalLM) as
// ref/run_ref_nemochonk.py writes it out with its rounding points; every step below names the reference step it follows.
//
// A block (hybrid_layer_pattern: M a Gated DeltaProduct mixer, * a sparse MQA mixer with its DSA indexer; '-' a dense FFN, 'E' an
// MoE FFN, each of the mixer before it), on three BF16 residual streams S (the core's h, hc 3):
//   x_a = RMSNorm(read(S))                          attention_connection.reader, attention_norm
//   x_sc = RMSNorm(read(S))  (MoE blocks)           shortcut_moe_reader, shortcut_moe_pre_norm: the router's and the latent input
//   S = write(S, mixer(x_a))                        attention_connection.writer
//   x_f = RMSNorm(read(S))  (blocks with an FFN)    ffn_connection.reader, ffn_norm
//   S = write(S, FFN)                               dense: MLP(x_f); MoE: shared(x_f) + up(norm(routed experts(down(x_sc))))
// read: x = bf16(sum_s bf16(sigmoid(rho_s)) S_s), out = bf16(x rsqrt(mean x^2 + eps) w); write: S_s = bf16(u 2 sigmoid(w_s) +
// S_s (1 - 0.1 sigmoid(-k_s))). The core's layers are the 28 MoE blocks: a layer's front half runs the blocks without an MoE before
// it whole, then its MoE block up to x_sc (into xn) and x_f; back writes the FFN's output; final_hidden runs the blocks after the
// last MoE block and the readout (wide_residual_readout, norm).
//
// MXFP8 trunk weights (those with a qscale_weight: sparse attention wq / wk / wv / wo, indexer wq_b, dense FFN and shared expert
// w1 / w2): the official rounds each stored BF16 value to e4m3 by its power-of-two scale per 1 x 32 at load (ML5/model.py:152-181)
// and multiplies W8A8 with the input MXFP8-quantized per 32. The stored BF16 values are not on that grid, so the served weight is not
// the stored one: an exception to CONTRIBUTING.md's "same weights", taken to serve the model as its official implementation does.
// The served value (e4m3 times a power of two) is kept as its e4m3 code and E8M0 exponent per 1 x 32 (one byte each, load.cu),
// half the bytes of BF16, and multiplied on the MXFP8-quantized input by kernels_ml5_mx.cu: the served value is exact in BF16 and
// in fp32, and each product and addition is the one the BF16 GEMV makes on the BF16 matrix of the same values (a matrix whose codes
// would not give its served values back bit for bit stays BF16). Every other weight is used as stored.
//
// The forward's position-dependent values come from device words (Ml5Work::dv: the first position, the GDP records to fold and
// their parity), written at begin, so the front halves are CUDA graph segments (part 0) whatever the position. The GDP states are
// kRecurrent (deferred commit, core/state_list.h): a forward's recurrence first folds the last forward's kept positions into the
// committed state and writes it back, then runs its own positions as records. The forward steps below run on an Ml5Work (a
// forward's rows, or the layer-wise prefill's: models/mistral_large5/prefill.cu). Not a compile unit: stbl/model.cu includes it
// inside the anonymous namespace.

class Ml5Recipe final : public Recipe {
   public:
    const char *name() const override { return "mistral_large5"; }
    void load(stbl_model *m, const CkptMeta &g, LoadStep step) override;  // models/mistral_large5/load.cu
    void close(stbl_model *m) override { stbl_ml5_img_forget(m); }  // the model's images (vision_tower.cpp), its forwards over
    int expert_width(const stbl_model *m) const override;
    const float *expert_input(stbl_model *m, int il, const float *x, int n) override;
    void expert_combine(stbl_model *m, int il, const float *routed, const float *shared, float *out, int n) override;
    RouterSpec router(const CkptMeta &g) const override;
    void begin(stbl_model *m, const int *tokens, int n) override;
    bool dump_before_input() const override { return true; }  // STBL_DUMP: the streams after the MoE block (back's write)
    void front(stbl_model *m, int il, int n, int part) override;
    void shared_ffn(stbl_model *m, int il, const float *x, int n) override;
    void state(stbl_model *m, StateList &s) const override;
    void state_fold(stbl_model *m) override;
    const ExpertOp &expert_op(int il) const override { return kMl5ExpertOp; }
    void back(stbl_model *m, int il, int n) override;
    void final_hidden(stbl_model *m, int n) override;
    // the layer-wise prefill (models/mistral_large5/prefill.cu)
    void pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) override;
    void pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) override;
    void pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;
    void pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    bool pf_combines() const override { return true; }
    void pf_combine(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void pf_layer_end(stbl_model *m, PfState &p, int il) override;
    void pf_final(stbl_model *m, PfState &p, int j) override;
    // the MTP draft head (STBL_DSPARK; models/mistral_large5/mtp.cu)
    std::unique_ptr<Drafter> drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) override;
};

inline Ml5State *ml5_of(const stbl_model *m) { return static_cast<Ml5State *>(m->rs.get()); }

int Ml5Recipe::expert_width(const stbl_model *m) const { return ml5_of(m)->c.xw; }

// sigmoid scores in fp32 (gate in BF16 with fp32 output), top 10 of score + router_biases (the bias for the selection only),
// w = score / (the 10 scores' sum) * routed_scale on the experts' outputs (ML5/moe.py:51-192; renorm_strategy NORMALIZED_SIGMOID,
// router_bias_space score). The sum as torch's sum(dim=-1) of torch.topk's sorted values (SumRule::kRankTree, RankRule::kTorchSorted).
RouterSpec Ml5Recipe::router(const CkptMeta &g) const {
    RouterSpec r;
    r.fn = ScoreFn::kSigmoid, r.norm = NormRule::kSum, r.at = WeightAt::kOnOutput;
    r.n_group = (int)g.u32("moe.num_expert_groups"), r.topk_group = (int)g.u32("moe.num_expert_groups_per_tok");
    r.scale = g.f32("moe.routed_scale");
    r.sum_rule = SumRule::kRankTree;
    r.rank_rule = RankRule::kTorchSorted;
    return r;
}

// y [n][rows] = bf16(W x), x [n][k] (lin_bf16 / lin_mx's product): W BF16 [rows][k], or (E, an MXFP8 trunk weight) its e4m3 codes
// [rows][k] with E8M0 exponents E [rows][k / 32] (kernels_ml5_mx.cu), each column bit for bit as on the BF16 matrix of the same
// values. A forward's: stbl_gemv_bf16_n / stbl_ml5_mx_gemv. The prefill's (any n): stbl_ml5_gemm_pf / stbl_ml5_mx_gemm_pf
// (STBL_ML5_PF_G=0: stbl_pf_strided / stbl_ml5_mx_gemv_strided 8 columns a launch), each column as the forward's computes it.
// STBL_PF_FAST (models/mistral_large5/prefill_fast.cu; off unless asked for): a prefill product through cuBLAS when a fast mode is
// on (true: done, not bit for bit); STBL_PF_FAST_CHECK's comparison after an exact one.
bool ml5_pff_gemv(stbl_model *m, float *y, const void *W, const uint8_t *E, const float *x, int rows, int k, int n);
void ml5_pff_check(stbl_model *m, const float *y, const void *W, const uint8_t *E, const float *x, int rows, int k, int n);
inline void ml5_gemv(stbl_model *m, const Ml5Work &w, float *y, const void *W, const float *x, int rows, int k, int n,
                     const uint8_t *E = nullptr) {
    if (w.pf) {
        if (ml5_pff_gemv(m, y, W, E, x, rows, k, n)) return;
        static const int g = [] {
            const char *e = getenv("STBL_ML5_PF_G");
            return e && e[0] ? atoi(e) : 1;
        }();
        if (E && g) {
            stbl_ml5_mx_gemm_pf(y, W, E, x, k, rows, rows, k, n, m->st);
        } else if (E) {
            for (int c = 0; c < n; c += 8)
                stbl_ml5_mx_gemv_strided(y + (size_t)c * rows, W, E, x + (size_t)c * k, rows, k, std::min(8, n - c), m->st);
        } else if (g) {
            stbl_ml5_gemm_pf(y, W, x, k, rows, rows, k, n, m->st);
        } else {
            stbl_pf_strided(y, W, 1, nullptr, x, k, rows, rows, k, n, 1, 0, m->st);
        }
        ml5_pff_check(m, y, W, E, x, rows, k, n);
    } else if (E) {
        stbl_ml5_mx_gemv(y, W, E, x, rows, k, n, m->st);
    } else {
        stbl_gemv_bf16_n(y, W, x, (size_t)k, rows, k, 1, 0, n, m->st);
    }
}

// The device words dv of positions from pos with `fold` kept positions of the last forward to fold into the GDP states.
void ml5_words(stbl_model *m, int *dv, int pos, int fold) {
    CU(cuStreamWriteValue32((CUstream)m->st, (CUdeviceptr)dv, (uint32_t)pos, CU_STREAM_WRITE_VALUE_DEFAULT));
    CU(cuStreamWriteValue32((CUstream)m->st, (CUdeviceptr)(dv + 1), (uint32_t)fold, CU_STREAM_WRITE_VALUE_DEFAULT));
    CU(cuStreamWriteValue32((CUstream)m->st, (CUdeviceptr)(dv + 2), (uint32_t)m->rec_par, CU_STREAM_WRITE_VALUE_DEFAULT));
}

// A sequence's first forward or prefill pass (position 0): the GDP recurrent states and convolution rings from zero, not from the
// last sequence's (after stbl_reset; a forward at position 0 has no kept positions to fold).
void ml5_zero_states(stbl_model *m) {
    const Ml5State &s = *ml5_of(m);
    const Ml5Cfg &k = s.c;
    for (const Ml5Block &B : s.blk)
        if (!B.attn && B.S) {
            CK(cudaMemsetAsync(B.S, 0, (size_t)k.gH * k.gV * k.gK * 4, m->st));
            CK(cudaMemsetAsync(B.ring, 0, (size_t)k.R * k.C * 4, m->st));
        }
}

// The embedding into the three streams; the forward's device words.
void Ml5Recipe::begin(stbl_model *m, const int *tokens, int n) {
    Ml5State &s = *ml5_of(m);
    const int D = m->c.dim;
    if (m->pos == 0) ml5_zero_states(m);
    s.w.S = m->h, s.w.xn = m->xn;
    s.tokens.assign(tokens, tokens + n);
    embed_rows(m, tokens, n);
    for (int j = 0; j < n; j++) stbl_embed(m->h + (size_t)j * 3 * D, m->embed, m->emb.fd[0] >= 0 ? j : tokens[j], D, 3, m->st);
    if (QvMm *mm = stbl_qv_mm_find(m)) stbl_qv_mm_embed(mm, m->h, m->pos, n, D, 3, m->st);  // [IMG] tokens: their features
    ml5_words(m, s.w.dv, m->pos, m->rec_pend);
}

// STBL_ML5_DUMP: block b's streams of position 0 (one-position forwards; plain launches, the load turns the graphs off)
void ml5_dump(stbl_model *m, const Ml5Work &w, int b, int n) {
    Ml5State &s = *ml5_of(m);
    if (!s.dump || n != 1 || w.pf) return;
    const std::vector<float> h = to_host(m, m->h, 3 * m->c.dim);
    const int32_t hdr[2] = {b, m->pos};
    fwrite(hdr, 4, 2, s.dump);
    fwrite(h.data(), 4, h.size(), s.dump);
    fflush(s.dump);
}

// GDP (ML5/gdp.py; Model.gdp): the merged projections (q k v | wo_gate | w_decay | w_beta, BF16), the convolution, the records and
// the recurrence, the gated norm, wo; u = the mixer's output.
// The prefill: the records of its positions in w.rec[0], the last forward's kept ones (the forward's buffers) folded first.
void ml5_gdp(stbl_model *m, Ml5Work &w, const Ml5Block &B, int n) {
    Ml5State &s = *ml5_of(m);
    const Ml5Cfg &c = s.c;
    const int GV = c.gH * c.gV;
    ml5_gemv(m, w, w.g, B.gin, w.xa, c.gin_rows, c.D, n);
    stbl_ml5_gdp_conv(w.conv, B.ring, w.g, c.gin_rows, B.cw, w.dv, c.C, c.R, n, m->st);
    float *r0 = w.rec[0] + (size_t)B.gidx * w.rec_blk, *r1 = w.rec[1] + (size_t)B.gidx * w.rec_blk;
    stbl_ml5_gdp_prep(r0, r1, w.qn, w.conv, w.g + c.C + GV, c.gin_rows, B.A_log, B.dt_bias, w.dv, n, m->st);
    if (w.pf)
        stbl_ml5_gdp_rec_pf(B.S, s.w.rec[0] + (size_t)B.gidx * s.w.rec_blk, s.w.rec[1] + (size_t)B.gidx * s.w.rec_blk, r0, w.qn, w.o,
                            w.dv, n, m->st);
    else stbl_ml5_gdp_rec(B.S, r0, r1, w.qn, w.o, w.dv, n, m->st);
    stbl_ml5_gdp_out(w.y, w.o, w.g + c.C, c.gin_rows, B.onorm, c.eps, n, m->st);
    ml5_gemv(m, w, w.u, B.gwo, w.y, c.D, GV, n);
}

// Sparse MQA with its DSA indexer (ML5/sparse_mqa.py, ML5/indexer.py; Model.attn): q k v (MXFP8 on x_a), the fp8 cache, the indexer
// (wq_b MXFP8 on LayerNorm(x_a); wk and weights_proj BF16 on x_a), the top k past topk keys, the attention, wo (MXFP8).
// The prefill selects for w.ga rows at a time (the index scores of ga rows of ctx keys).
void ml5_attn(stbl_model *m, Ml5Work &w, const Ml5Block &B, int n) {
    Ml5State &s = *ml5_of(m);
    const Ml5Cfg &c = s.c;
    const int Q = c.aH * c.aD, QKV = Q + 2 * c.aD, IQ = c.iH * c.iD;
    stbl_ml5_qdq(w.xq, w.xa, n * c.D, m->st);
    ml5_gemv(m, w, w.aq, B.qkv, w.xq, QKV, c.D, n, B.qkv_e);
    stbl_ml5_kv_write(B.kv, w.aq, QKV, w.dv, n, m->st);
    stbl_ml5_layernorm(w.iqin, w.xa, B.iqn_w, B.iqn_b, c.ieps, c.D, n, m->st);
    stbl_ml5_qdq(w.xq, w.iqin, n * c.D, m->st);
    ml5_gemv(m, w, w.iq, B.iqb, w.xq, IQ, c.D, n, B.iqb_e);
    ml5_gemv(m, w, w.ikwo, B.ikw, w.xa, c.iD + c.iH, c.D, n);
    stbl_ml5_idx_post(B.ik, w.iqq, w.wq, w.iq, w.ikwo, B.ikn_w, B.ikn_b, w.dv, n, m->st);
    if (!w.pf) {
        stbl_ml5_idx_select(w.sel, w.isc, B.ik, w.iqq, w.wq, w.dv, c.topk, m->ctx, n, m->st);
    } else {
        for (int g0 = 0; g0 < n; g0 += w.ga) {
            const int gn = std::min(w.ga, n - g0);
            stbl_ml5_idx_select_at(w.sel + (size_t)g0 * c.topk, w.isc, B.ik, w.iqq + (size_t)g0 * IQ, w.wq + (size_t)g0 * c.iH, w.dv, g0,
                                   c.topk, m->ctx, gn, m->st);
        }
    }
    stbl_ml5_attn(w.ao, w.aq, QKV, B.kv, w.sel, w.dv, c.topk, n, m->st);
    stbl_ml5_qdq(w.xq, w.ao, n * Q, m->st);
    ml5_gemv(m, w, w.u, B.awo, w.xq, c.D, Q, n, B.awo_e);
}

// A dense FFN or the shared expert (ML5/mlp.py; Model.dense): w2(act(w1 x)), both MXFP8, act = bf16(relu(16 tanh(h / 16))^2).
void ml5_mlp(stbl_model *m, Ml5Work &w, const Ml5Block &B, const float *x, float *out, int n) {
    Ml5State &s = *ml5_of(m);
    const int D = s.c.D;
    stbl_ml5_qdq(w.xq, x, n * D, m->st);
    ml5_gemv(m, w, w.h, B.f1, w.xq, B.inter, D, n, B.f1_e);
    stbl_ml5_act(w.hq, B.inter, w.h, B.inter, B.inter, n, 1, m->st);
    ml5_gemv(m, w, out, B.f2, w.hq, D, B.inter, n, B.f2_e);
}

// The mixer half of block b on the streams w.S: x_a, (MoE: x_sc into w.xn), the mixer, its write, (an FFN: x_f).
void ml5_mixer_half(stbl_model *m, Ml5Work &w, const Ml5Block &B, int n) {
    Ml5State &s = *ml5_of(m);
    const int D = s.c.D;
    stbl_ml5_read(w.xa, w.S, B.ar, B.an, s.c.eps, D, n, m->st);
    if (B.ffn == Ml5Ffn::kMoE) stbl_ml5_read(w.xn, w.S, B.sr, B.sn, s.c.eps, D, n, m->st);
    if (B.attn) ml5_attn(m, w, B, n);
    else ml5_gdp(m, w, B, n);
    stbl_ml5_write(w.S, w.u, B.aw, B.aret, D, n, m->st);
    if (B.ffn != Ml5Ffn::kNone) stbl_ml5_read(w.xf, w.S, B.fr, B.fn, s.c.eps, D, n, m->st);
}

// A block without an MoE, whole.
void ml5_block(stbl_model *m, Ml5Work &w, int b, int n) {
    Ml5State &s = *ml5_of(m);
    const Ml5Block &B = s.blk[b];
    ml5_mixer_half(m, w, B, n);
    if (B.ffn == Ml5Ffn::kDense) {
        ml5_mlp(m, w, B, w.xf, w.u, n);
        stbl_ml5_write(w.S, w.u, B.fw, B.fret, m->c.dim, n, m->st);
    }
    ml5_dump(m, w, b, n);
}

// Part 0 (a graph segment): the blocks before layer il's MoE block, then its mixer half (x_sc into xn, x_f kept for the shared
// expert). Parts 1 and 2: nothing.
void Ml5Recipe::front(stbl_model *m, int il, int n, int part) {
    if (part != 0) return;
    Ml5State &s = *ml5_of(m);
    mark(m, T_ATTN);
    for (int b = s.first[il]; b < s.moe_blk[il]; b++) ml5_block(m, s.w, b, n);
    ml5_mixer_half(m, s.w, s.blk[s.moe_blk[il]], n);
}

// The shared expert on x_f (shortcut_moe_pos1: the router and the latent input read x_sc, the shared expert x_f) into moe_out.
void Ml5Recipe::shared_ffn(stbl_model *m, int il, const float *x, int n) {
    Ml5State &s = *ml5_of(m);
    ml5_mlp(m, s.w, s.blk[s.moe_blk[il]], s.w.xf, m->moe_out, n);
}

// routed_expert_down_proj(x_sc) (BF16): the routed experts' latent input.
const float *Ml5Recipe::expert_input(stbl_model *m, int il, const float *x, int n) {
    Ml5State &s = *ml5_of(m);
    ml5_gemv(m, s.w, s.w.lat, s.blk[s.moe_blk[il]].down, x, s.c.xw, s.c.D, n);
    return s.w.lat;
}

// The MoE's output (ML5/moe.py:431-453; Model.moe): routed_expert_norm(bf16(routed)) (vLLM's RMSNorm op as the fork serves it,
// the vllm_c kernel: one rounding, kernels_mtp.cu), routed_expert_up_proj (BF16), + the shared expert's output in fp32.
void Ml5Recipe::expert_combine(stbl_model *m, int il, const float *routed, const float *shared, float *out, int n) {
    Ml5State &s = *ml5_of(m);
    const Ml5Block &B = s.blk[s.moe_blk[il]];
    stbl_ml5_rmsn(s.w.rn, s.c.xw, routed, s.c.xw, B.rnorm, s.c.eps, s.c.xw, n, 1, m->st);
    ml5_gemv(m, s.w, s.w.upo, B.up, s.w.rn, s.c.D, s.c.xw, n);
    stbl_ml5_add(out, shared, s.w.upo, n * s.c.D, m->st);
}

// The MoE FFN's write (ffn_connection.writer) of its output (sub).
void Ml5Recipe::back(stbl_model *m, int il, int n) {
    Ml5State &s = *ml5_of(m);
    const Ml5Block &B = s.blk[s.moe_blk[il]];
    stbl_ml5_write(m->h, m->sub, B.fw, B.fret, m->c.dim, n, m->st);
    ml5_dump(m, s.w, s.moe_blk[il], n);
}

// The blocks after the last MoE block, then the readout and the final norm into xn (the output head: BF16, fp32 out).
void Ml5Recipe::final_hidden(stbl_model *m, int n) {
    Ml5State &s = *ml5_of(m);
    for (int b = s.tail; b < (int)s.blk.size(); b++) ml5_block(m, s.w, b, n);
    stbl_ml5_read(m->xn, m->h, Ml5F3{{s.rd_final[0], s.rd_final[1], s.rd_final[2]}}, m->out_norm, s.c.eps, s.c.D, n, m->st);
}

// The core layer whose forward writes block b's state: an MoE block's, the next MoE block's for those before it, the last
// layer's for those after the last MoE block.
int ml5_state_layer(const Ml5State &s, int b, int layers) {
    for (int il = 0; il < layers; il++)
        if (b <= s.moe_blk[il]) return il;
    return layers - 1;
}

// Every GDP block's recurrent state (kRecurrent, a row per head) and convolution ring; every attention block's k | v rows and
// index keys (a row per position). A stall-time guess (none here) would write none of the GDP ones.
void Ml5Recipe::state(stbl_model *m, StateList &l) const {
    Ml5State &s = *ml5_of(m);
    const Ml5Cfg &c = s.c;
    for (int b = 0; b < (int)s.blk.size(); b++) {
        const Ml5Block &B = s.blk[b];
        const int il = ml5_state_layer(s, b, m->c.layers);
        if (B.attn) {
            l.e.push_back({StateKind::kAppend, il, (float *)B.kv, (size_t)c.aD, m->ctx});
            l.e.push_back({StateKind::kAppend, il, B.ik, (size_t)132, m->ctx});
            continue;
        }
        StateEntry r{StateKind::kRecurrent, il, B.S, (size_t)c.gV * c.gK, c.gH};
        r.written = false;
        l.e.push_back(r);
        StateEntry ring{StateKind::kRing, il, B.ring, (size_t)c.C, c.R};
        ring.written = false;
        l.e.push_back(ring);
    }
}

// The last forward's kept positions folded into every GDP block's committed state (before a session save).
void Ml5Recipe::state_fold(stbl_model *m) {
    Ml5State &s = *ml5_of(m);
    Ml5Work &w = s.w;
    CU(cuStreamWriteValue32((CUstream)m->st, (CUdeviceptr)(w.dv + 1), (uint32_t)m->rec_pend, CU_STREAM_WRITE_VALUE_DEFAULT));
    CU(cuStreamWriteValue32((CUstream)m->st, (CUdeviceptr)(w.dv + 2), (uint32_t)m->rec_par, CU_STREAM_WRITE_VALUE_DEFAULT));
    for (const Ml5Block &B : s.blk)
        if (!B.attn)
            stbl_ml5_gdp_rec(B.S, w.rec[0] + (size_t)B.gidx * w.rec_blk, w.rec[1] + (size_t)B.gidx * w.rec_blk, w.qn, w.o, w.dv, 0, m->st);
    CU(cuStreamWriteValue32((CUstream)m->st, (CUdeviceptr)(w.dv + 1), 0u, CU_STREAM_WRITE_VALUE_DEFAULT));
}

std::unique_ptr<Recipe> mistral_large5_recipe() { return std::make_unique<Ml5Recipe>(); }
