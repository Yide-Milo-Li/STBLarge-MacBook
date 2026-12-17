// Hy4-flash's draft head DFly (core/drafter.h; the checkpoint's model.dfly_layers.*), after vLLM PR #68296 @ 8cbb80e as ported
// to plain torch in ref/dfly_ref.py (branch hy4-ref): a block of 6 positions (the token after the last kept position, then 5
// mask tokens) at positions pos .. pos + 5; position 0's input fuses its embedding with the main model's final hidden state of
// the last kept position (mtp_fusion, slot 0); 5 pre-norm layers, each a gated MLA (32 heads, as the main model's indexed
// layers) and a dense SwiGLU; draft layer i reads the latent KV of main layer dfly_target_kv_layers[i] at the positions that
// layer's indexer recalled for the last kept position (all before it while the main model attends densely), then the block's
// own rows causally. Draft k comes from block position k + 1 through the hidden correction with the embedding of the token
// before it (serially: Drafter::serial_head), then the shared output head. The confidence head is in the checkpoint but has no
// official use (vLLM skips it): confidence is 0 and the margin carries the rule. Drafts only steer the verification.
// The block's own KV rows stay in the draft's scratch (s.kvs, read for the positions >= pos) instead of the main model's slots
// (vLLM writes them there): equivalent under two conditions, both held here. (1) Every target layer is an indexed layer, whose
// KV is append-only (kAppend: row p is position p's; a rollback only moves the position back): the load refuses a sliding
// target (a ring, whose rows the draft would overwrite). (2) The main model never reads a row at a position >= pos before its
// own forward writes it (its attention takes this forward's rows from s.kvs too). The reference port (ref/dfly_ref.py) keeps
// them beside the target cache as well. So nothing of the main state is written and nothing needs undoing (state_undo). Not a compile unit: stbl/model.cu includes it inside the
// anonymous namespace, after models/hy_v4_flash/load.cu.

struct HyDflyLayer {
    HyLayer at;  // the attention's weights (sparse-shaped, no indexer)
    float *in_norm = nullptr, *post_norm = nullptr;
    Linear g, u, d;
};

class HyDrafter final : public Drafter {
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
        CK(cudaStreamSynchronize(m->st));  // the pinned row is reused
        if (!row_read(m->emb, (uint64_t)token, row_h)) throw std::runtime_error("embedding row read failed");
        CK(cudaMemcpyAsync(row_d, row_h, (size_t)dim * 2, cudaMemcpyHostToDevice, m->st));
        stbl_hy_from_bf16(dst, row_d, dim, m->st);
    }

    void on_final_hidden(stbl_model *m, int n) override {
        CK(cudaMemcpyAsync(hfin, m->xn, (size_t)n * m->c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
        have = true, pf_done = false;
    }
    void sync(stbl_model *m) override { have = pf_done = false; }  // a loaded state or a reset: nothing until a forward
    void pf_end(stbl_model *m, PfState &p, int n) override;  // models/hy_v4_flash/prefill.cu

    void blocks(stbl_model *m, int token, int n, int shift) override;
    void features(stbl_model *m, int n) override { CK(cudaStreamSynchronize(m->st)); }
    void ctx_token(stbl_model *m, int token) override { embed_host(m, token, prev); }
    void ctx_draft(stbl_model *m, const int *dev_id) override {
        if (m->emb.fd[0] < 0) return stbl_embed_dev(prev, m->embed, dev_id, m->c.dim, m->st);
        int id;
        CK(cudaMemcpyAsync(&id, dev_id, sizeof id, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        embed_host(m, id, prev);
    }
    const float *bias(stbl_model *m) override { return zero; }
    float confidence(int k, const float *ctx) const override { return 0.f; }
    void head_input(stbl_model *m, int k) override;
};

// The block of 6 positions after `token`, through the 5 layers, into hid [6][dim] (HYV4DFlyModel.forward in dfly_ref.py
// propose; every op a BF16 tensor op: the HYV4FlashRMSNorm form, BF16 adds).
void HyDrafter::blocks(stbl_model *m, int token, int n, int shift) {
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
    gemv_n(m, eh, t1, cat, 1, true);
    stbl_hy_mul_bf16(t1, t1, fgate, 0, c.dim, m->st);
    stbl_hy_add_bf16(h, emb, t1, 0, c.dim, m->st);
    CK(cudaMemcpyAsync(h + D, emb + D, (size_t)(B - 1) * D * 4, cudaMemcpyDeviceToDevice, m->st));
    hy_mm_tables(m, anchor / hc.ratio * hc.ratio, anchor + B);  // images in the sequence: the block's rows (text after the last image)
    for (size_t i = 0; i < L.size(); i++) {
        const HyDflyLayer &y = L[i];
        const HyLayer &T = s.layer[targets[i]];
        if (i && fz) {  // h + res into res (h is next written by the attention's residual add) and its norm
            stbl_hy_add_norm(xb, res, h, res, y.in_norm, c.dim, c.eps, B, m->st);
        } else {
            if (i) stbl_hy_add_bf16(h, h, res, 0, B * c.dim, m->st);
            CK(cudaMemcpyAsync(res, h, (size_t)B * D * 4, cudaMemcpyDeviceToDevice, m->st));
            stbl_hy_rms_norm(xb, D, h, D, y.in_norm, B, c.dim, c.eps, m->st);
        }
        hy_attn_pre(m, y.at, xb, B);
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
        hy_attn_post(m, y.at, B, ob);
        if (fz) {  // ob + res into res (h is next written by the FFN) and its norm
            stbl_hy_add_norm(xb, res, ob, res, y.post_norm, c.dim, c.eps, B, m->st);
        } else {
            stbl_hy_add_bf16(h, ob, res, 0, B * c.dim, m->st);
            CK(cudaMemcpyAsync(res, h, (size_t)B * D * 4, cudaMemcpyDeviceToDevice, m->st));
            stbl_hy_rms_norm(xb, D, h, D, y.post_norm, B, c.dim, c.eps, m->st);
        }
        hy_gemv_pair(m, 2, y.g, mg, y.u, mu, xb, B);
        stbl_silu_mul_bf16(mg, mg, mu, B * inter, m->st);
        gemv_n(m, y.d, h, mg, B, true);
    }
    if (fz) {
        stbl_hy_add_norm(hid, h, h, res, fin_norm, c.dim, c.eps, B, m->st);
        return;
    }
    stbl_hy_add_bf16(h, h, res, 0, B * c.dim, m->st);
    stbl_hy_rms_norm(hid, D, h, D, fin_norm, B, c.dim, c.eps, m->st);
}

// Draft k's output-head input into row k of xn: HYV4DFlyHiddenCorrection: hidden + down(silu(gate(c)) * up(c)), c =
// [hidden_norm(hidden); embed_norm(embedding of the token before draft k)], hidden the block's position k + 1.
void HyDrafter::head_input(stbl_model *m, int k) {
    const Cfg &c = m->c;
    const size_t D = c.dim;
    const float *hk = hid + (size_t)(k + 1) * D;
    if (m->fuse & 1) stbl_hy_rms_norm2(cat, D, hk, D, c_hnorm, c.dim, cat + D, D, prev, D, c_enorm, c.dim, 1, c.eps, m->st);
    else {
        stbl_hy_rms_norm(cat, D, hk, D, c_hnorm, 1, c.dim, c.eps, m->st);
        stbl_hy_rms_norm(cat + D, D, prev, D, c_enorm, 1, c.dim, c.eps, m->st);
    }
    hy_gemv_pair(m, 2, cg, t1, cu, t2, cat, 1);
    stbl_silu_mul_bf16(t1, t1, t2, cg.rows, m->st);
    gemv_n(m, cd, t3, t1, 1, true);
    stbl_hy_add_bf16(m->xn + (size_t)k * D, hk, t3, 0, c.dim, m->st);
}

// The draft head's weights and buffers (STBL_DSPARK, before the expert cache is sized: about 1.7 GB resident).
std::unique_ptr<Drafter> HyRecipe::drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const HyCfg &h = hy_of(m)->c;
    auto d = std::make_unique<HyDrafter>();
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
        y.at.q_b = hy_linear(f, a + "q_b_proj", y.at.heads * qk, h.q_rank);
        y.at.kv_a = hy_linear(f, a + "kv_a_proj_with_mqa", la, c.dim);
        y.at.kv_a_norm = upload_f32(f, a + "kv_a_layernorm.weight");
        y.at.kv_b = hy_linear(f, a + "kv_b_proj", y.at.heads * (h.nope + h.vdim), h.kv_rank);
        y.at.gate = hy_linear(f, a + "linear_gate", y.at.heads * h.vdim, c.dim);
        y.at.o = hy_linear(f, a + "o_proj", c.dim, y.at.heads * h.vdim);
        y.at.proj_norm = upload_f32(f, a + "post_proj_norm.weight");
        y.at.sinks = upload_f32(f, a + "learnable_sink_param");  // BF16 in the checkpoint, widened (vLLM keeps it in fp32)
        y.in_norm = upload_f32(f, b + "input_layernorm.weight");
        y.post_norm = upload_f32(f, b + "post_attention_layernorm.weight");
        d->inter = (int)need(f, b + "mlp.gate_proj.weight").dims[1];
        y.g = hy_linear(f, b + "mlp.gate_proj", d->inter, c.dim);
        y.u = hy_linear(f, b + "mlp.up_proj", d->inter, c.dim);
        y.d = hy_linear(f, b + "mlp.down_proj", c.dim, d->inter);
    }
    d->enorm = upload_f32(f, P + "mtp_fusion.enorm.weight");
    d->hnorm = upload_f32(f, P + "mtp_fusion.hnorm.weight");
    d->fgate = upload_f32(f, P + "mtp_fusion.gate");
    d->eh = hy_linear(f, P + "mtp_fusion.eh_proj", c.dim, 2 * c.dim);
    d->c_hnorm = upload_f32(f, P + "hidden_correction.hidden_norm.weight");
    d->c_enorm = upload_f32(f, P + "hidden_correction.embed_norm.weight");
    d->cg = hy_linear(f, P + "hidden_correction.gate_proj", c.dim, 2 * c.dim);
    d->cu = hy_linear(f, P + "hidden_correction.up_proj", c.dim, 2 * c.dim);
    d->cd = hy_linear(f, P + "hidden_correction.down_proj", c.dim, c.dim);
    d->fin_norm = upload_f32(f, P + "final_norm.weight");
    const size_t NP = kMaxPos, D = c.dim;
    d->hfin = dalloc(NP * D), d->emb = dalloc(NP * D), d->h = dalloc(NP * D), d->res = dalloc(NP * D);
    d->xb = dalloc(NP * D), d->ob = dalloc(NP * D), d->hid = dalloc(NP * D);
    d->mg = dalloc(NP * d->inter), d->mu = dalloc(NP * d->inter);
    d->prev = dalloc(D), d->cat = dalloc(2 * D), d->t1 = dalloc(D), d->t2 = dalloc(D), d->t3 = dalloc(D);
    d->zero = dalloc(c.vocab);
    d->row_d = (uint16_t *)dalloc(D / 2);
    CK(cudaMallocHost(&d->row_h, D * 2));
    d->cal.ext = d->block();  // no longer block than the one it was trained on (STBL_DRAFT_EXT)
    // conf auto's acceptance curve P = sigmoid(a + b x margin) (DFly has no confidence output), fitted on prompts kept apart
    // from every evaluation sample: scripts/prompts_train.json less 5 on the same topics as the 13 speed samples or the
    // ablation's held-out ones, 91 prompts x 192 tokens, every draft verified (fitted 11-22: 14911 drafts, log loss
    // 0.4637; the withdrawn cal2 curve -1.3518 / 0.5692, fitted on 10 of the speed samples, 0.4659; DSpark's 0.4742)
    d->cal.mg_w[0] = 0.0, d->cal.mg_w[1] = -1.1732, d->cal.mg_w[2] = 0.5639;
    return d;
}
