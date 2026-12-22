// GLM-5.3-Flash's draft head: the MTP layer (model.language_model.layers.45; core/drafter.h), after vLLM @ ecc827e
// vllm/models/glm5next/common/mtp.py (Glm5NextMultiTokenPredictorLayer): e = eh_proj([enorm(embed(next token)); hnorm(h)])
// (the embedding zeroed at position 0), then one decoder layer without mHC (input_layernorm, MLA with its own DSA k-pool
// indexer, the residual, post_attention_layernorm, the full MoE: 288 routed experts in the core's cache under an expert group
// of their own, and the shared expert, the residual), shared_head.norm; the output head is the main model's. h is the main
// model's final hidden state (the output head's input) for the first step, the layer's own output after.
// The draft is serial (Drafter::serial_head): draft k's input needs draft k - 1. Its state: the layer's latent rows, index key
// rings and pooled keys at every committed position, written from the main model's hidden states and the true next tokens
// only (no lossy draft ever enters them): flush writes the last forward's kept positions but the newest one (whose next token
// comes with the next forward or draft), the first draft step writes that one; the later draft steps write nothing: they
// attend to the keys the first step's indexer picked (index_share_for_mtp_iteration: step 0 picks, steps 1+ reuse; whether
// vLLM's sparse backend adds the draft positions' own rows is not visible in the pinned sources and is left out here).
// Drafts only steer the verification; this layer is not held to the reference bit for bit. Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, after models/glm5_next/prefill.cu.

void group_moe(stbl_model *m, int g, const Layer &l, const float *x, const float *shared, float *out, int n, uint64_t &hits,
               uint64_t &misses);  // core/draft_moe.cu

class GlmMtp final : public Drafter {
   public:
    GlmLayer at;   // attention, indexer, shared expert and the caches
    Layer moe;     // router, segment table, ExpertOp
    float *enorm = nullptr, *hnorm = nullptr, *in_norm = nullptr, *post_norm = nullptr, *head_norm = nullptr;
    GLinear eh;
    int group = 0, drafts = 3;
    // the last forward's final hidden states [kMaxPos][dim], its first position and count; the newest kept position's
    // hidden state (carry) waiting for its next token
    float *hfin = nullptr, *carry = nullptr;
    int pend_p0 = 0, pend_n = 0, carry_pos = -1;
    bool carry_done = false;  // the first draft step wrote the carry's rows already
    std::vector<int> pend_tok;
    // a step's buffers [kMaxPos][...]; the draft context (the embedding of the token before the next draft); the previous
    // step's output; the first step's picks
    float *emb = nullptr, *hin = nullptr, *cat = nullptr, *e = nullptr, *xb = nullptr, *att = nullptr, *h1 = nullptr, *ffn = nullptr;
    float *shared = nullptr, *out = nullptr, *prev = nullptr, *hprev = nullptr, *zero = nullptr;
    int *picks0 = nullptr;
    HyKeys K0 = {};
    int anchor = -1;  // the position of the first step (the carry's)
    uint16_t *row_d = nullptr;
    uint8_t *row_h = nullptr;
    uint64_t hits = 0, misses = 0;

    const char *name() const override { return "mtp"; }
    int block() const override { return drafts; }
    int ctx_dim() const override { return 0; }
    const float *ctx_dev() const override { return prev; }
    bool serial_head() const override { return true; }
    std::vector<ExpertGroup> groups(const stbl_model *m) const override { return {{&moe.xs, m->c.experts, false}}; }
    void state(stbl_model *m, StateList &s) const override {
        const GlmCfg &h = glm_of(m)->c;
        const int L = m->c.layers;
        s.e.push_back({StateKind::kAppend, L, (float *)at.kv, (size_t)h.kv_rank / 2, m->ctx});
        s.e.push_back({StateKind::kRing, L, (float *)at.tk, (size_t)h.idx_dim / 2, h.iring});
        s.e.push_back({StateKind::kRing, L, (float *)at.tg, (size_t)h.idx_dim / 2, h.iring});
        s.e.push_back({StateKind::kAppend, L, at.gk, (size_t)h.idx_dim, m->ctx / h.kpool + 1, h.kpool});
    }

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
        pend_p0 = m->pos, pend_n = n, pend_tok = glm_of(m)->tokens;
    }
    void flush(stbl_model *m) override;
    void sync(stbl_model *m) override { pend_n = 0, carry_pos = -1, anchor = -1, carry_done = false; }
    int unwritten() const override { return carry_done ? -1 : carry_pos; }  // the carry's: written once its next token is known
    void pf_end(stbl_model *m, PfState &p, int n) override;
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
    void lookups(const stbl_model *m, uint64_t *h, uint64_t *mi) const override { *h = hits, *mi = misses; }

    // The layer on n rows: embeddings in emb, h in hin, positions p0 ..; commit: the indexer and attention as a forward (the rows
    // written into the caches), else (a later draft step, n 1) the first step's keys and nothing written. Output into out.
    void layer(stbl_model *m, int n, int p0, bool commit);
};

void GlmMtp::layer(stbl_model *m, int n, int p0, bool commit) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    const size_t D = c.dim;
    if (p0 == 0) CK(cudaMemsetAsync(emb, 0, D * 4, m->st));  // zero pos-0 embeds
    stbl_hy_rms_norm(cat, 2 * D, emb, D, enorm, n, c.dim, c.eps, m->st);
    stbl_hy_rms_norm(cat + D, 2 * D, hin, D, hnorm, n, c.dim, c.eps, m->st);
    glm_gemv(m, eh, e, cat, 2 * D, n, nullptr);
    stbl_hy_rms_norm(xb, D, e, D, in_norm, n, c.dim, c.eps, m->st);
    glm_attn_pre(m, at, xb, n);
    if (commit) {
        glm_attn_mid(m, at, n, p0, false);
        const int j = n - 1, q = p0 + j;  // the last row's keys: what the later steps reuse
        anchor = q;
        K0 = {};
        if (at.picked[j]) {
            const int per = h.idx_topk / h.kpool;
            CK(cudaMemcpyAsync(picks0, at.picks + (size_t)j * per, (size_t)per * sizeof(int), cudaMemcpyDeviceToDevice, m->st));
            K0.ng[0] = per, K0.grp[0] = picks0, K0.own[0] = (q + 1) / h.kpool * h.kpool;
            K0.nk[0] = per * h.kpool + (q + 1) % h.kpool;
        } else {
            K0.lo[0] = 0, K0.nk[0] = q + 1;
        }
    } else {
        if (n != 1 || anchor < 0) throw std::runtime_error("mtp: a draft step without the first step's keys");
        stbl_hy_attn_scores(s.scores, s.lds, s.qab, at.kv, 0, s.kvs, anchor + 1, &K0, 1, h.heads, h.kv_rank, 0,
                            1.f / sqrtf((float)h.nope), m->st);
        stbl_hy_attn_softmax(s.scores, s.lds, nullptr, &K0, 1, h.heads, m->st);
        stbl_hy_attn_value(s.olat, s.scores, s.lds, at.kv, 0, s.kvs, anchor + 1, &K0, 1, h.heads, h.kv_rank, 0, m->st);
    }
    glm_attn_post(m, at, n, att);
    stbl_glm_add_bf16(h1, att, e, n * c.dim, m->st);
    stbl_hy_rms_norm(xb, D, h1, D, post_norm, n, c.dim, c.eps, m->st);
    glm_mlp(m, at.sh_gate, at.sh_up, at.sh_down, xb, shared, n, s.qa2, s.dg, s.du, s.mid);
    group_moe(m, group, moe, xb, shared, ffn, n, hits, misses);
    stbl_glm_add_bf16(ffn, ffn, h1, n * c.dim, m->st);
    stbl_hy_rms_norm(out, D, ffn, D, head_norm, n, c.dim, c.eps, m->st);
}

// The last forward's kept positions (after its rollback: m->batch_n of them) into the layer's caches: the carry with the
// forward's first token, then every kept position but the newest with the token after it; the newest becomes the carry.
void GlmMtp::flush(stbl_model *m) {
    if (!pend_n) return;
    const size_t D = m->c.dim;
    const int keep = std::min(pend_n, m->batch_n);
    pend_n = 0;
    if (keep <= 0) return;
    int rows = 0, p0 = -1;
    if (carry_pos >= 0 && carry_pos == pend_p0 - 1 && !carry_done) {
        embed_host(m, pend_tok[0], emb);
        CK(cudaMemcpyAsync(hin, carry, D * 4, cudaMemcpyDeviceToDevice, m->st));
        rows = 1, p0 = carry_pos;
    }
    for (int j = 0; j + 1 < keep; j++) {
        if (p0 < 0) p0 = pend_p0 + j;
        embed_host(m, pend_tok[j + 1], emb + (size_t)rows * D);
        CK(cudaMemcpyAsync(hin + (size_t)rows * D, hfin + (size_t)j * D, D * 4, cudaMemcpyDeviceToDevice, m->st));
        rows++;
    }
    if (rows) layer(m, rows, p0, true);
    CK(cudaMemcpyAsync(carry, hfin + (size_t)(keep - 1) * D, D * 4, cudaMemcpyDeviceToDevice, m->st));
    carry_pos = pend_p0 + keep - 1, carry_done = false;
}

// After a layer-wise prefill (m->pos at its first position): the carry and the pass's positions but its last into the caches,
// kMaxPos rows a step (pf_final gives each position's hidden state), the last one the carry.
void GlmMtp::pf_end(stbl_model *m, PfState &p, int n) {
    const size_t D = m->c.dim;
    const std::vector<int> &tok = glm_of(m)->pf.tokens;
    const int P0 = m->pos;
    int rows = 0, p0 = -1;
    auto run = [&] {
        if (rows) layer(m, rows, p0, true);
        rows = 0, p0 = -1;
    };
    if (carry_pos >= 0 && carry_pos == P0 - 1 && !carry_done) {
        embed_host(m, tok[0], emb);
        CK(cudaMemcpyAsync(hin, carry, D * 4, cudaMemcpyDeviceToDevice, m->st));
        rows = 1, p0 = carry_pos;
    }
    for (int j = 0; j + 1 < n; j++) {
        if (p0 < 0) p0 = P0 + j;
        m->recipe->pf_final(m, p, j);
        CK(cudaMemcpyAsync(hin + (size_t)rows * D, p.xn, D * 4, cudaMemcpyDeviceToDevice, m->st));
        embed_host(m, tok[j + 1], emb + (size_t)rows * D);
        if (++rows == kMaxPos) run();
    }
    run();
    m->recipe->pf_final(m, p, n - 1);
    CK(cudaMemcpyAsync(carry, p.xn, D * 4, cudaMemcpyDeviceToDevice, m->st));
    carry_pos = P0 + n - 1, pend_n = 0, carry_done = false;
}

void GlmMtp::blocks(stbl_model *m, int token, int n, int shift) {
    if (shift || n < 1 || n > drafts) throw std::runtime_error("mtp: drafts come one at a time from the newest kept position");
    if (carry_pos < 0 || carry_pos != m->pos - 1) throw std::runtime_error("mtp: no final hidden state of the newest position");
}

// Draft k's output-head input into row k of xn: k 0 the carry's position with the context token (written into the caches),
// k > 0 the next position from the previous step's output and the previous draft (nothing written).
void GlmMtp::head_input(stbl_model *m, int k) {
    const size_t D = m->c.dim;
    CK(cudaMemcpyAsync(emb, prev, D * 4, cudaMemcpyDeviceToDevice, m->st));
    CK(cudaMemcpyAsync(hin, k ? hprev : carry, D * 4, cudaMemcpyDeviceToDevice, m->st));
    layer(m, 1, carry_pos + k, k == 0);
    if (k == 0) carry_done = true;
    CK(cudaMemcpyAsync(hprev, out, D * 4, cudaMemcpyDeviceToDevice, m->st));
    CK(cudaMemcpyAsync(m->xn + (size_t)k * D, out, D * 4, cudaMemcpyDeviceToDevice, m->st));
}

// STBL_GLM_LEAF (core/leaf.h): the leaf of the forward from pos0, kept at depth dep (the core's rollback kept dep + 1 positions; the
// leaf's own rows sit where its column col's go, past the drafts'): every row of its position copied into place from there (each
// KDA layer's record and convolution input, each MLA layer's latent row, index key and gate score), the k-pool group its position
// completes pooled again (the next forward pools from the group after it), its token and final hidden state where the draft head's
// flush reads them.
void glm_leaf_adopt(void *mv, int pos0, int dep, int col, int tok) {
    stbl_model *m = (stbl_model *)mv;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    const int pl = pos0 + dep, pc = pos0 + col;
    const size_t QKV = 3 * (size_t)h.kda_heads * h.kda_hd, rr = (size_t)h.kda_heads * stbl_glm_kda_rec_row(h.kda_hd);
    const size_t lat = (size_t)h.kv_rank / 2, ik = (size_t)h.idx_dim / 2;  // BF16 rows in floats
    constexpr int kCap = 128;
    float *dst[kCap];
    const float *src[kCap];
    size_t len[kCap];
    int cnt = 0;
    auto add = [&](float *base, size_t row, int to, int from) {
        if (cnt == kCap) throw std::runtime_error("glm5_next: a kept leaf's rows outgrow their copy list");
        dst[cnt] = base + (size_t)to * row, src[cnt] = base + (size_t)from * row, len[cnt] = row, cnt++;
    };
    for (GlmLayer &W : s.layer) {
        if (W.kda) {
            add(s.rec[m->rec_par] + (size_t)W.kidx * s.rec_layer, rr, dep, col);
            add(W.ring, QKV, pl % h.ring, pc % h.ring);
        } else {
            add((float *)W.kv, lat, pl, pc);
            add((float *)W.tk, ik, pl % h.iring, pc % h.iring);
            add((float *)W.tg, ik, pl % h.iring, pc % h.iring);
        }
    }
    GlmMtp *d = static_cast<GlmMtp *>(m->drafter.get());
    add(d->hfin, m->c.dim, dep, col);
    stbl_leaf_copy(m->leaf, dst, src, len, cnt, m->st);
    if ((pl + 1) % h.kpool == 0)
        for (const GlmLayer &W : s.layer)
            if (!W.kda) stbl_glm_pool4(W.gk, W.tk, W.tg, W.ape, pl / h.kpool, 1, h.idx_dim, h.iring, m->st);
    if ((int)s.tokens.size() > dep) s.tokens[dep] = tok;
    if ((int)d->pend_tok.size() > dep) d->pend_tok[dep] = tok;
}

std::unique_ptr<Drafter> GlmRecipe::drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const GlmCfg &h = glm_of(m)->c;
    if (h.mtp != 1) throw std::runtime_error("glm5_next: one MTP layer expected");
    auto d = std::make_unique<GlmMtp>();
    d->group = c.layers;
    const std::string b = std::string(kGlmPre) + "layers." + std::to_string(c.layers) + ".";
    d->enorm = upload_f32(f, b + "enorm.weight");
    d->hnorm = upload_f32(f, b + "hnorm.weight");
    d->eh = glm_linear(f, b + "eh_proj", c.dim, 2 * c.dim, false);
    d->in_norm = upload_f32(f, b + "input_layernorm.weight");
    d->post_norm = upload_f32(f, b + "post_attention_layernorm.weight");
    d->head_norm = upload_f32(f, b + "shared_head.norm.weight");
    glm_mla_weights(m, d->at, b + "self_attn.");
    glm_moe_weights(m, d->moe, d->at, b);
    d->moe.xop = m->p7_xop ? m->p7_xop : &kGlmExpertOp;  // STBL_GDEC_P7: the slots in the 7-bit form (GlmRecipe::load; the load checks it took)
    d->moe.rl = &d->at;
    if (d->moe.xs.slot > slot) throw std::runtime_error("mtp: experts larger than the cache slot");
    if (const char *e = getenv("STBL_MTP_DRAFTS"); e && e[0]) d->drafts = std::max(1, std::min(kMaxPos - 1, atoi(e)));
    const size_t NP = kMaxPos, D = c.dim;
    d->hfin = dalloc(NP * D), d->carry = dalloc(D);
    d->emb = dalloc(NP * D), d->hin = dalloc(NP * D), d->cat = dalloc(NP * 2 * D), d->e = dalloc(NP * D), d->xb = dalloc(NP * D);
    d->att = dalloc(NP * D), d->h1 = dalloc(NP * D), d->ffn = dalloc(NP * D), d->shared = dalloc(NP * D), d->out = dalloc(NP * D);
    d->prev = dalloc(D), d->hprev = dalloc(D), d->zero = dalloc(c.vocab);
    CK(cudaMalloc(&d->picks0, (size_t)(h.idx_topk / h.kpool) * sizeof(int)));
    d->row_d = (uint16_t *)dalloc(D / 2);
    CK(cudaMallocHost(&d->row_h, D * 2));
    d->cal.ext = d->block();  // no longer block (STBL_DRAFT_EXT)
    // The acceptance curve (fitted 2026-11-22): P(draft k right | the drafts before it right)
    // = sigmoid(-0.8109 + 0.5744 margin), margin = the main output head's top 1 - top 2 on the draft; the MTP head has no
    // confidence output (confidence() is 0). Fitted on 91 prompts of scripts/prompts_train.json outside the speed suite
    // (13,377 drafts, every round verifying all 3); mg_gate, screen_c and dynamic verification's cost priors stay DSpark's.
    d->cal.mg_w[0] = 0.0, d->cal.mg_w[1] = -0.8109, d->cal.mg_w[2] = 0.5744;
    return d;
}
