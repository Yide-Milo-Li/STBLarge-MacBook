// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// Follows Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca, Copyright contributors to the vLLM project),
// Apache License 2.0: MistralLarge5MTP's arithmetic and its MTP speculator's draft order, rewritten in CUDA for this engine;
// this file is distributed under AGPL-3.0 with the rest of the repository.
// NemoChonk-Nano's draft head (core/drafter.h): the checkpoint's MTP layer (params.json mtp: one layer, depth 3, norm strategy
// megatron, a LatentMoE with the shortcut, its own sparse MQA and DSA indexer), as the fork serves it with --speculative-config
// '{"method": "mtp", "num_speculative_tokens": 3}' (ML5/mtp.py, ref/run_ref_nemochonk.py MtpDrafter). One row at position p, from
// the main model's final hidden state h_p (the output head's input, m->xn) and the token at p + 1:
//   x   = mtp_linear([norm_e(embed(token)); norm_h(h_p)])        MXFP8 W8A8, the embedding first
//   a   = sparse MQA(attention_norm(x))                          its own fp8 cache and index keys (the trunk's kernels)
//   r   = bf16(a + x);  x_f = ffn_norm(r)                        post_attention_layernorm, a fused add
//   x_sc = shortcut_moe_pre_norm(x)                              the router's and the latent input
//   f   = bf16(shared(x_f) + up(norm(routed(down(x_sc)))))       the trunk's MoE form; its 512 experts an expert group of their own
//   out = mtp_norm(bf16(f + r))                                  a fused add
// out is the draft's output-head input (the main model's head) and the next draft step's h. Every RMSNorm is the fork's vllm_c op
// (models/mistral_large5/kernels_mtp.cu; STBL_ML5_MTP_INDUCTOR=1: the Inductor form, a check).
// The draft is serial (Drafter::serial_head). Its state: the layer's k | v rows and index keys per position (kAppend, as a trunk
// attention block's), and the carry (kSlot, one row: h of the newest position and that position, so that a session loaded with
// stbl_state_load drafts from its first round). The row at a committed position p is always the one of (h_p, the token at p + 1):
// flush writes the last forward's kept positions but the newest (whose next token comes with the next forward or draft), the first
// draft step writes that one; draft step k >= 1 writes a scratch row at the newest position + k (the fork's draft steps run the
// indexer and write their own rows too), which the next rows there overwrite before anything reads it. Drafts only steer the
// verification.
// Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after models/mistral_large5/prefill.cu.

class Ml5Mtp final : public Drafter {
   public:
    Ml5Block B;  // attention, indexer, norms, shared expert, latent projections, the caches (B.kv, B.ik)
    Layer moe;   // router, segment table
    const void *lin = nullptr;  // mtp_linear: MXFP8 codes [dim][2 dim] and E8M0 exponents (or BF16 when lin_e is null)
    const uint8_t *lin_e = nullptr;
    float *norm_e = nullptr, *norm_h = nullptr, *norm_out = nullptr;
    Ml5Work w;  // the layer's scratch rows (kMaxPos) and device words
    int group = 0, drafts = 3, rin = 1;
    bool pf_wide = true;  // pf_end over the prompt in the prefill's sub-chunks (STBL_ML5_MTP_PF=0: kMaxPos rows a call, as flush)
    // the last forward's final hidden states [kMaxPos][dim], its first position and count; the newest kept position's hidden
    // state (carry [dim + 1]: h, then that position's int bits, a state entry) waiting for its next token
    float *hfin = nullptr, *carry = nullptr;
    int pend_p0 = 0, pend_n = 0, carry_pos = -1;
    bool carry_done = false;  // the first draft step wrote the carry's row already
    std::vector<int> pend_tok;
    // with images in the sequence (vision.h): the last forward's rows' embeddings [kMaxPos][dim], [IMG] rows their features, made at
    // its end (flush runs at the next forward, after the caller may have freed the features: stbl_qv_mm_done)
    float *pemb = nullptr;
    bool pend_img = false;
    // a call's rows [kMaxPos][...]: embeddings, h, [norm_e; norm_h] and its MXFP8 form, x, r, x_sc, the shared expert's and the
    // routed experts' outputs (the latter fp32 at the latent width, then bf16 at dim), out; the draft context; the previous
    // step's output
    float *emb = nullptr, *hin = nullptr, *cat = nullptr, *catq = nullptr, *x = nullptr, *res = nullptr, *xsc = nullptr;
    float *shared = nullptr, *rsum = nullptr, *routed = nullptr, *out = nullptr, *prev = nullptr, *hprev = nullptr, *zero = nullptr;
    uint16_t *row_d = nullptr;
    uint8_t *row_h = nullptr;
    uint64_t hits = 0, misses = 0;
    // STBL_ML5_MTP_TRACE (diagnostic): every layer call's rows, as trace_rows writes them; rtok: the rows' tokens, prev_tok: the
    // draft context's
    FILE *trace = nullptr;
    int rtok[kMaxPos] = {}, prev_tok = -1;

    const char *name() const override { return "mtp"; }
    int block() const override { return drafts; }
    int ctx_dim() const override { return 0; }
    const float *ctx_dev() const override { return prev; }
    bool serial_head() const override { return true; }
    std::vector<ExpertGroup> groups(const stbl_model *m) const override { return {{&moe.xs, m->c.experts, false}}; }
    void state(stbl_model *m, StateList &s) const override {
        const int L = m->c.layers;
        s.e.push_back({StateKind::kAppend, L, (float *)B.kv, (size_t)ml5_of(m)->c.aD, m->ctx});
        s.e.push_back({StateKind::kAppend, L, B.ik, (size_t)132, m->ctx});
        s.e.push_back({StateKind::kSlot, L, carry, (size_t)m->c.dim + 1, 1});
    }

    // token's embedding into row j of emb (the token kept for the trace)
    void embed_row(stbl_model *m, int token, int j) {
        rtok[j] = token;
        embed_host(m, token, emb + (size_t)j * m->c.dim);
    }
    // the carry's position: in the carry's last word too (its state entry)
    void carry_at(stbl_model *m, int p) {
        carry_pos = p, carry_done = false;
        const int32_t w = p;
        CK(cudaMemcpyAsync(carry + m->c.dim, &w, 4, cudaMemcpyHostToDevice, m->st));  // pageable: staged before the call returns
    }
    void embed_host(stbl_model *m, int token, float *dst) {
        const int D = m->c.dim;
        if (m->emb.fd[0] < 0) return stbl_embed(dst, m->embed, token, D, 1, m->st);
        CK(cudaStreamSynchronize(m->st));  // the pinned row is reused
        if (!row_read(m->emb, (uint64_t)token, row_h)) throw std::runtime_error("embedding row read failed");
        CK(cudaMemcpyAsync(row_d, row_h, (size_t)D * 2, cudaMemcpyHostToDevice, m->st));
        stbl_embed(dst, row_d, 0, D, 1, m->st);
    }

    void on_final_hidden(stbl_model *m, int n) override {
        CK(cudaMemcpyAsync(hfin, m->xn, (size_t)n * m->c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
        pend_p0 = m->pos, pend_n = n, pend_tok = ml5_of(m)->tokens;
        pend_img = stbl_qv_mm_count(m) > 0;
        if (pend_img) {  // the draft head takes the target's image embeddings (the fork's speculator: the [IMG] rows' features)
            if (!pemb) pemb = dalloc((size_t)kMaxPos * m->c.dim);
            for (int j = 0; j < n; j++) embed_host(m, pend_tok[j], pemb + (size_t)j * m->c.dim);
            stbl_ml5_img_rows(m, pemb, pend_p0, n, m->c.dim, m->st);
        }
    }
    // flush's row `row`: the embedding of the last forward's token j (its image feature for an [IMG] token)
    void pend_row(stbl_model *m, int j, int row) {
        if (!pend_img) return embed_row(m, pend_tok[j], row);
        rtok[row] = pend_tok[j];
        CK(cudaMemcpyAsync(emb + (size_t)row * m->c.dim, pemb + (size_t)j * m->c.dim, (size_t)m->c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
    }
    void flush(stbl_model *m) override;
    // The carry is kept when its state entry stands for the newest position (a loaded session's, saved flushed)
    void sync(stbl_model *m) override {
        pend_n = 0, carry_pos = -1, carry_done = false;
        if (m->pos < 1) return;
        int32_t w = -1;
        CK(cudaMemcpyAsync(&w, carry + m->c.dim, 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        if (w == m->pos - 1) carry_pos = w;
    }
    int unwritten() const override { return carry_done ? -1 : carry_pos; }  // the carry's: written once its next token is known
    void pf_end(stbl_model *m, PfState &p, int n) override;
    void pf_end_rows(stbl_model *m, PfState &p, int n);
    void blocks(stbl_model *m, int token, int n, int shift) override {
        if (shift || n < 1 || n > drafts) throw std::runtime_error("mtp: drafts come one at a time from the newest kept position");
        if (carry_pos < 0 || carry_pos != m->pos - 1) throw std::runtime_error("mtp: no final hidden state of the newest position");
    }
    void features(stbl_model *m, int n) override { CK(cudaStreamSynchronize(m->st)); }
    void ctx_token(stbl_model *m, int token) override { prev_tok = token, embed_host(m, token, prev); }
    void ctx_draft(stbl_model *m, const int *dev_id) override {
        if (m->emb.fd[0] < 0 && !trace) return stbl_embed_dev(prev, m->embed, dev_id, m->c.dim, m->st);
        int id;
        CK(cudaMemcpyAsync(&id, dev_id, sizeof id, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        prev_tok = id;
        embed_host(m, id, prev);
    }
    const float *bias(stbl_model *m) override { return zero; }
    float confidence(int k, const float *ctx) const override { return 0.f; }
    void head_input(stbl_model *m, int k) override;
    void lookups(const stbl_model *m, uint64_t *h, uint64_t *mi) const override { *h = hits, *mi = misses; }
    void close(stbl_model *m) override {
        if (trace) fclose(trace), trace = nullptr;
    }

    // The layer on n rows (n <= kMaxPos) at positions p0 ..: embeddings in emb, h in hin; their k | v rows and index keys written at
    // their positions; out [n][dim].
    void layer(stbl_model *m, int n, int p0, int kind = 0);
    // The layer's cache writes alone on n rows (any n) of the prefill's Ml5Work: embeddings in e (x after), h in h, c and cq
    // [n][2 dim] its scratch.
    void cache_rows(stbl_model *m, Ml5Work &w, float *e, float *h, float *c, float *cq, int n);
    void trace_rows(stbl_model *m, int n, int p0, int kind);
    // The MoE's routed half: x_sc [n][dim] -> routed [n][dim] (bf16 values).
    void routed_moe(stbl_model *m, int n);
};

void Ml5Mtp::layer(stbl_model *m, int n, int p0, int kind) {
    const Ml5Cfg &c = ml5_of(m)->c;
    const int D = c.D;
    const float eps = c.eps;
    ml5_words(m, w.dv, p0, 0);
    stbl_ml5_rmsn(cat, 2 * D, emb, D, norm_e, eps, D, n, rin, m->st);
    stbl_ml5_rmsn(cat + D, 2 * D, hin, D, norm_h, eps, D, n, rin, m->st);
    stbl_ml5_qdq(catq, cat, n * 2 * D, m->st);
    ml5_gemv(m, w, x, lin, catq, D, 2 * D, n, lin_e);
    stbl_ml5_rmsn(w.xa, D, x, D, B.an, eps, D, n, rin, m->st);
    ml5_attn(m, w, B, n);                                                     // -> w.u
    stbl_ml5_add_rmsn(w.xf, res, w.u, x, nullptr, B.fn, eps, D, n, rin, m->st);  // r = bf16(a + x), x_f
    stbl_ml5_rmsn(xsc, D, x, D, B.sn, eps, D, n, rin, m->st);
    ml5_mlp(m, w, B, w.xf, shared, n);
    routed_moe(m, n);
    stbl_ml5_add_rmsn(out, nullptr, routed, shared, res, norm_out, eps, D, n, rin, m->st);
    if (trace) trace_rows(m, n, p0, kind);
}

// STBL_ML5_MTP_TRACE: a record per layer call: int32 {p0, n, kind (0 rows committed by flush or the prefill, 1 + k draft step k)},
// the rows' tokens [n] (int32), h [n][dim] and out [n][dim] (fp32; h and out bf16 values). Replayed by the reference's MtpDrafter
// (the same rows, the same h) it measures this head's arithmetic alone.
void Ml5Mtp::trace_rows(stbl_model *m, int n, int p0, int kind) {
    const size_t D = m->c.dim;
    const std::vector<float> h = to_host(m, hin, n * D), o = to_host(m, out, n * D);
    const int32_t hdr[3] = {p0, n, kind};
    fwrite(hdr, 4, 3, trace);
    fwrite(rtok, 4, n, trace);
    fwrite(h.data(), 4, h.size(), trace);
    fwrite(o.data(), 4, o.size(), trace);
    fflush(trace);
}

// The router (BF16 gate, fp32 scores) and the routing rule of the trunk's layers (Ml5Recipe::router), the latent input
// MXFP8-quantized, each routed expert's products as the trunk's (stbl_ml5_xgemv, act, xgemv), their weighted sum in rank order
// (stbl_ml5_xsum), routed_expert_norm (the vllm_c op on its bf16 input), routed_expert_up_proj. The experts are looked up in the
// core's cache under this head's group and read when missing, as core/draft_moe.cu group_moe does (the main model's hit and miss
// counts left as they were).
void Ml5Mtp::routed_moe(stbl_model *m, int n) {
    const Cfg &c = m->c;
    const Ml5Cfg &k = ml5_of(m)->c;
    const int E = m->xg[group].experts, K = c.topk, XW = k.xw, I = c.inter, D = k.D;
    router_gemv(moe, m->router, xsc, E, D, n, m->st);
    route_scores(c.router, m->router, n * E, m->st);
    ml5_gemv(m, w, w.lat, B.down, xsc, XW, D, n);
    stbl_ml5_qdq(m->moe_xq, w.lat, n * XW, m->st);
    const std::vector<float> sc = to_host(m, m->router, n * E);  // syncs: no queued kernel still reads a slot a miss evicts
    std::vector<std::vector<int>> order(n);
    std::vector<float> wk((size_t)n * K);
    for (int j = 0; j < n; j++) {
        order[j] = route_topk(c.router, sc.data() + (size_t)j * E, moe.bias_h, E, K);
        const float sum = route_sum(c.router, sc.data() + (size_t)j * E, order[j].data(), K);
        for (int i = 0; i < K; i++) wk[(size_t)j * K + i] = route_weight(c.router, sc[(size_t)j * E + order[j][i]], sum);
    }
    std::vector<int> us;
    for (int j = 0; j < n; j++)
        for (int e : order[j])
            if (std::find(us.begin(), us.end(), e) == us.end()) us.push_back(e);
    std::vector<const uint8_t *> ew(us.size());
    m->ds_tick++;  // a new call: to_host synced the stream, so the slots the calls before read may be evicted again
    const uint64_t h0 = m->ec.hits, m0 = m->ec.misses;
    for (int e : us) {  // touched first so that a miss cannot evict one of them (group_moe's bookkeeping)
        auto it = m->ec.where.find((uint64_t)group << 32 | (uint32_t)e);
        if (it != m->ec.where.end()) m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, it->second.second);
        if (m->evs && it != m->ec.where.end()) evs_front(m, it->first, it->second.first);
        if (it != m->ec.where.end()) m->ds_use[it->second.first] = m->ds_tick;
        if (m->ev_tail > 0) m->ev_freq[(size_t)group * c.experts + e] += exp((ev_clock(m) - m->ev_pos0) / m->ev_half);
    }
    std::vector<Piece> ps;
    std::vector<std::shared_ptr<PfJob>> pending(us.size());
    for (size_t u = 0; u < us.size(); u++) expert(m, group, us[u], ps, &ew[u], &pending[u]);
    read_pieces(m, ps);
    for (auto &jb : pending) {
        if (!jb) continue;
        while (jb->state.load() == 1) std::this_thread::yield();
        if (jb->state.load() == 4) read_pieces(m, jb->ps);
    }
    hits += m->ec.hits - h0, misses += m->ec.misses - m0;
    m->ec.hits = h0, m->ec.misses = m0;
    // the products: up to kMl5XMats experts a launch, an expert's columns its rows (n <= kMaxPos = kMl5XCols); pair q's hidden row
    // in moe_g / moe_mid, its output at its (row, rank) in moe_eo
    const uint64_t a1 = moe.xs.mat_at[0], a2 = moe.xs.mat_at[1];
    int q = 0;
    for (size_t u0 = 0; u0 < us.size(); u0 += kMl5XMats) {
        const int ne = (int)std::min<size_t>(kMl5XMats, us.size() - u0);
        std::vector<const void *> w1(ne), w2(ne);
        std::vector<int> nc(ne);
        std::vector<const float *> x1(ne * kMl5XCols), x2(ne * kMl5XCols);
        std::vector<float *> y1(ne * kMl5XCols), y2(ne * kMl5XCols);
        const int q0 = q;
        for (int g = 0; g < ne; g++) {
            w1[g] = ew[u0 + g] + a1, w2[g] = ew[u0 + g] + a2;
            int col = 0;
            for (int j = 0; j < n; j++)
                for (int i = 0; i < K; i++) {
                    if (order[j][i] != us[u0 + g]) continue;
                    x1[g * kMl5XCols + col] = m->moe_xq + (size_t)j * XW, y1[g * kMl5XCols + col] = m->moe_g + (size_t)q * I;
                    x2[g * kMl5XCols + col] = m->moe_mid + (size_t)q * I, y2[g * kMl5XCols + col] = m->moe_eo + ((size_t)j * K + i) * XW;
                    col++, q++;
                }
            nc[g] = col;
        }
        ml5_expert_gemv(m, w1, nc.data(), x1.data(), y1.data(), ne, I, XW);
        stbl_ml5_act(m->moe_mid + (size_t)q0 * I, I, m->moe_g + (size_t)q0 * I, I, I, q - q0, 1, m->st);
        ml5_expert_gemv(m, w2, nc.data(), x2.data(), y2.data(), ne, XW, I);
    }
    Ml5SumW sw{};
    for (int i = 0; i < n * K; i++) sw.w[i] = wk[i];
    stbl_ml5_xsum(rsum, m->moe_eo, sw, n, K, XW, m->st);
    stbl_ml5_rmsn(w.rn, XW, rsum, XW, B.rnorm, k.eps, XW, n, 1, m->st);  // the experts' output is bf16 in either form
    ml5_gemv(m, w, routed, B.up, w.rn, D, XW, n);
}

// The last forward's kept positions (after its rollback: m->batch_n of them) into the layer's caches: the carry with the
// forward's first token, then every kept position but the newest with the token after it; the newest becomes the carry.
void Ml5Mtp::flush(stbl_model *m) {
    if (!pend_n) return;
    const size_t D = m->c.dim;
    const int keep = std::min(pend_n, m->batch_n);
    pend_n = 0;
    if (keep <= 0) return;
    int rows = 0, p0 = -1;
    if (carry_pos >= 0 && carry_pos == pend_p0 - 1 && !carry_done) {
        pend_row(m, 0, 0);
        CK(cudaMemcpyAsync(hin, carry, D * 4, cudaMemcpyDeviceToDevice, m->st));
        rows = 1, p0 = carry_pos;
    }
    for (int j = 0; j + 1 < keep; j++) {
        if (p0 < 0) p0 = pend_p0 + j;
        pend_row(m, j + 1, rows);
        CK(cudaMemcpyAsync(hin + (size_t)rows * D, hfin + (size_t)j * D, D * 4, cudaMemcpyDeviceToDevice, m->st));
        if (++rows == kMaxPos) layer(m, rows, p0), rows = 0, p0 = pend_p0 + j + 1;
    }
    if (rows) layer(m, rows, p0);
    CK(cudaMemcpyAsync(carry, hfin + (size_t)(keep - 1) * D, D * 4, cudaMemcpyDeviceToDevice, m->st));
    carry_at(m, pend_p0 + keep - 1);
}

// After a layer-wise prefill (m->pos at its first position): the carry and the pass's positions but its last into the caches (the
// fork's draft prefill over the prompt), the last one the carry. A committed row is read later only through its k | v row and
// index key (a draft step's attention reads the caches; the draft's own row comes from the carry), so the pass writes those alone
// (cache_rows), in the prefill's sub-chunks of p.sub rows: the hidden states read out of the pass's streams for many rows at a
// time (pf_final's readout, a row per block), the embeddings of the next tokens as pf_begin's. The rows' attention outputs and
// their MoE (the 8-row path's: pf_end_rows) feed nothing that is kept. STBL_ML5_MTP_TRACE (every row's output) and
// STBL_ML5_MTP_PF=0 take pf_end_rows.
void Ml5Mtp::pf_end(stbl_model *m, PfState &p, int n) {
    Ml5State &s = *ml5_of(m);
    const std::vector<int> &tok = s.pf_tokens;
    if ((int)tok.size() != n) throw std::runtime_error("mtp: the prefill's tokens are not the pass's");
    if (trace || !pf_wide || !s.pf_mtp) return pf_end_rows(m, p, n);
    const int D = m->c.dim, P0 = m->pos, S = std::min(p.sub, p.ncap);
    const bool cr = carry_pos >= 0 && carry_pos == P0 - 1 && !carry_done;  // the carry's row first (position P0 - 1)
    const int rows = n - 1 + cr, p0 = cr ? P0 - 1 : P0;
    float *e = s.pf_mtp, *h = e + (size_t)S * D, *c = h + (size_t)S * D, *cq = c + (size_t)S * 2 * D;
    pff_layer(m);  // STBL_PF_FAST: the arena the trunk's last layer filled is free for this layer's matrices
    for (int i0 = 0; i0 < rows; i0 += S) {
        const int cnt = std::min(S, rows - i0);
        int r = 0;
        if (cr && i0 == 0) {
            embed_host(m, tok[0], e);
            CK(cudaMemcpyAsync(h, carry, (size_t)D * 4, cudaMemcpyDeviceToDevice, m->st));
            r = 1;
        }
        const int j0 = i0 + r - cr, jn = cnt - r;  // the pass's rows j0 .. j0 + jn - 1, each with the token after it
        if (jn > 0) {
            stbl_ml5_read(h + (size_t)r * D, s.pf_S + (size_t)j0 * 3 * D, Ml5F3{{s.rd_final[0], s.rd_final[1], s.rd_final[2]}},
                          m->out_norm, s.c.eps, D, jn, m->st);
            float *er = e + (size_t)r * D;
            if (m->emb.fd[0] >= 0) {
                CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
                const size_t row = (size_t)D * 2;
                for (int j = 0; j < jn; j++)
                    if (!row_read(m->emb, (uint64_t)tok[j0 + 1 + j], (uint8_t *)p.emb_stage + j * row))
                        throw std::runtime_error("embedding row read failed");
                CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, jn * row, cudaMemcpyHostToDevice, m->st));
                stbl_pf_embed(er, p.emb_dev, nullptr, D, 1, jn, m->st);
            } else {
                stbl_pf_embed(er, m->embed, p.tok_dev + j0 + 1, D, 1, jn, m->st);
            }
        }
        stbl_ml5_img_rows(m, e, p0 + i0 + 1, cnt, D, m->st);  // [IMG] next tokens: their features (row i's token at p0 + i0 + i + 1)
        ml5_words(m, s.pw.dv, p0 + i0, 0);
        cache_rows(m, s.pw, e, h, c, cq, cnt);
    }
    m->recipe->pf_final(m, p, n - 1);
    CK(cudaMemcpyAsync(carry, p.xn, (size_t)D * 4, cudaMemcpyDeviceToDevice, m->st));
    carry_at(m, P0 + n - 1);
    pend_n = 0;
}

// The layer's steps up to its k | v rows and index keys (layer's, bit for bit: the resident products by ml5_gemv's prefill forms,
// each column as the decode path's; of the merged wq / wk / wv only wk | wv's rows, the indexer's wq_b not at all: neither feeds
// a cache write).
void Ml5Mtp::cache_rows(stbl_model *m, Ml5Work &w, float *e, float *h, float *c, float *cq, int n) {
    const Ml5Cfg &k = ml5_of(m)->c;
    const int D = k.D, Q = k.aH * k.aD, KV = 2 * k.aD;
    stbl_ml5_rmsn(c, 2 * D, e, D, norm_e, k.eps, D, n, rin, m->st);
    stbl_ml5_rmsn(c + D, 2 * D, h, D, norm_h, k.eps, D, n, rin, m->st);
    stbl_ml5_qdq(cq, c, n * 2 * D, m->st);
    float *xr = e;  // x
    ml5_gemv(m, w, xr, lin, cq, D, 2 * D, n, lin_e);
    stbl_ml5_rmsn(w.xa, D, xr, D, B.an, k.eps, D, n, rin, m->st);
    stbl_ml5_qdq(w.xq, w.xa, n * D, m->st);
    // wk | wv: rows Q .. of the codes [rows][D] and exponents [rows][D / 32] (or BF16 [rows][D]); k | v [n][KV] at w.aq + Q, which
    // kv_write reads as a [n][Q + KV] matrix of row stride KV from w.aq
    const void *wkv = B.qkv_e ? (const void *)((const uint8_t *)B.qkv + (size_t)Q * D) : (const void *)((const uint16_t *)B.qkv + (size_t)Q * D);
    ml5_gemv(m, w, w.aq + Q, wkv, w.xq, KV, D, n, B.qkv_e ? B.qkv_e + (size_t)Q * D / 32 : nullptr);
    stbl_ml5_kv_write(B.kv, w.aq, KV, w.dv, n, m->st);
    ml5_gemv(m, w, w.ikwo, B.ikw, w.xa, k.iD + k.iH, D, n);
    stbl_ml5_idx_post(B.ik, w.iqq, w.wq, w.iq, w.ikwo, B.ikn_w, B.ikn_b, w.dv, n, m->st);  // (the queries from w.iq: not used)
}

// pf_end on the layer's 8-row path: kMaxPos rows a call (pf_final gives each position's hidden state), as flush.
void Ml5Mtp::pf_end_rows(stbl_model *m, PfState &p, int n) {
    const size_t D = m->c.dim;
    const std::vector<int> &tok = ml5_of(m)->pf_tokens;
    const int P0 = m->pos;
    int rows = 0, p0 = -1;
    auto run = [&] {
        if (rows) stbl_ml5_img_rows(m, emb, p0 + 1, rows, (int)D, m->st);  // [IMG] next tokens: their features
        if (rows) layer(m, rows, p0);
        rows = 0, p0 = -1;
    };
    if (carry_pos >= 0 && carry_pos == P0 - 1 && !carry_done) {
        embed_row(m, tok[0], 0);
        CK(cudaMemcpyAsync(hin, carry, D * 4, cudaMemcpyDeviceToDevice, m->st));
        rows = 1, p0 = carry_pos;
    }
    for (int j = 0; j + 1 < n; j++) {
        if (p0 < 0) p0 = P0 + j;
        m->recipe->pf_final(m, p, j);
        CK(cudaMemcpyAsync(hin + (size_t)rows * D, p.xn, D * 4, cudaMemcpyDeviceToDevice, m->st));
        embed_row(m, tok[j + 1], rows);
        if (++rows == kMaxPos) run();
    }
    run();
    m->recipe->pf_final(m, p, n - 1);
    CK(cudaMemcpyAsync(carry, p.xn, D * 4, cudaMemcpyDeviceToDevice, m->st));
    carry_at(m, P0 + n - 1);
    pend_n = 0;
}

// Draft k's output-head input into row k of xn: k 0 at the carry's position with the context token (its committed row), k > 0 at
// the next position from the previous step's output and the previous draft (a scratch row).
void Ml5Mtp::head_input(stbl_model *m, int k) {
    const size_t D = m->c.dim;
    CK(cudaMemcpyAsync(emb, prev, D * 4, cudaMemcpyDeviceToDevice, m->st));
    CK(cudaMemcpyAsync(hin, k ? hprev : carry, D * 4, cudaMemcpyDeviceToDevice, m->st));
    rtok[0] = prev_tok;
    layer(m, 1, carry_pos + k, 1 + k);
    if (k == 0) carry_done = true;
    CK(cudaMemcpyAsync(hprev, out, D * 4, cudaMemcpyDeviceToDevice, m->st));
    CK(cudaMemcpyAsync(m->xn + (size_t)k * D, out, D * 4, cudaMemcpyDeviceToDevice, m->st));
}

std::unique_ptr<Drafter> Ml5Recipe::drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    Ml5State &s = *ml5_of(m);
    const Ml5Cfg &k = s.c;
    const int D = k.D, Q = k.aH * k.aD;
    auto has = [&](const std::string &key) { return g.kv.count(key) != 0; };
    if (!has("mtp.n_layers")) throw std::runtime_error("mistral_large5: params.json has no mtp record (no draft head)");
    ml5_need(g.u32("mtp.n_layers") == 1 && ml5_str(g, "mtp.norm_strategy") == "megatron" && g.u32("mtp.is_moe") &&
                 g.u32("mtp.shortcut_moe") && ml5_str(g, "mtp.nope") == "nope",
             "an MTP head other than one MoE layer with the shortcut, megatron norms, nope");
    ml5_need(g.u32("mtp.dsa.topk") == (uint32_t)k.topk && g.u32("mtp.dsa.n_heads") == (uint32_t)k.iH &&
                 g.u32("mtp.dsa.head_dim") == (uint32_t)k.iD && fabsf(g.f32("mtp.dsa.norm_eps") - k.ieps) < 1e-12f,
             "an MTP indexer other than the trunk's shape");
    auto d = std::make_unique<Ml5Mtp>();
    d->group = c.layers;
    const std::string P = "mtp_layers.0.";
    Ml5Block &B = d->B;
    B.attn = true, B.ffn = Ml5Ffn::kMoE;
    B.an = ml5_lf32(f, P, "attention_norm.weight", D);
    B.fn = ml5_lf32(f, P, "ffn_norm.weight", D);
    B.sn = ml5_lf32(f, P, "shortcut_moe_pre_norm.weight", D);
    int r = 0;
    B.qkv = ml5_mats(f, P, {"attention.wq", "attention.wk", "attention.wv"}, D, true, &r, &B.qkv_e);
    if (r != Q + 2 * k.aD) throw std::runtime_error(P + ": attention wq / wk / wv rows");
    B.awo = ml5_mat(f, P, "attention.wo", D, Q, true, &B.awo_e);
    B.iqb = ml5_mat(f, P, "attention.indexer.wq_b", k.iH * k.iD, D, true, &B.iqb_e);
    B.ikw = ml5_mats(f, P, {"attention.indexer.wk", "attention.indexer.weights_proj"}, D, false, &r);
    if (r != k.iD + k.iH) throw std::runtime_error(P + ": indexer wk / weights_proj rows");
    B.iqn_w = ml5_lf32(f, P, "attention.indexer.q_input_norm.weight", D);
    B.iqn_b = ml5_lf32(f, P, "attention.indexer.q_input_norm.bias", D);
    B.ikn_w = ml5_lf32(f, P, "attention.indexer.k_norm.weight", k.iD);
    B.ikn_b = ml5_lf32(f, P, "attention.indexer.k_norm.bias", k.iD);
    B.kv = ml5_zeros<uint16_t>((size_t)m->ctx * 2 * k.aD);
    B.ik = ml5_zeros<float>((size_t)m->ctx * 132);
    B.inter = k.sh_inter;
    B.f1 = ml5_mat(f, P, "shared_experts.w1", B.inter, D, true, &B.f1_e);
    B.f2 = ml5_mat(f, P, "shared_experts.w2", D, B.inter, true, &B.f2_e);
    B.down = ml5_mat(f, P, "routed_expert_down_proj", k.xw, D, false);
    B.up = ml5_mat(f, P, "routed_expert_up_proj", D, k.xw, false);
    B.rnorm = ml5_lf32(f, P, "routed_expert_norm.weight", k.xw);
    Layer &l = d->moe;
    l.gate_w = nullptr;
    gate_bf16(l, f, P + "gate.weight", c.experts, D);
    l.bias_h = host_f32(f, P + "router_biases");
    if ((int)l.bias_h.size() != c.experts) throw std::runtime_error(P + "router_biases: not one per expert");
    l.gate_b = ml5_lf32(f, P, "router_biases", c.experts);
    ml5_expert_srcs(f, l, P, c.experts, c.inter, k.xw);
    l.xop = &kMl5ExpertOp;
    if (l.xs.slot > slot) throw std::runtime_error("mtp: experts larger than the cache slot");
    d->lin = ml5_mat(f, "", "mtp_linear", D, 2 * D, true, &d->lin_e);
    d->norm_e = ml5_f32(f, "mtp_norm_e.weight", D);
    d->norm_h = ml5_f32(f, "mtp_norm_h.weight", D);
    d->norm_out = ml5_f32(f, "mtp_norm.weight", D);
    if (const char *e = getenv("STBL_MTP_DRAFTS"); e && e[0]) d->drafts = std::max(1, std::min(kMaxPos - 1, atoi(e)));
    if (const char *e = getenv("STBL_ML5_MTP_INDUCTOR"); e && e[0] && atoi(e)) d->rin = 0;
    if (const char *e = getenv("STBL_ML5_MTP_PF"); e && e[0]) d->pf_wide = atoi(e) != 0;
    const size_t NP = kMaxPos;
    d->w.dv = ml5_zeros<int>(4);
    ml5_rows(m, d->w, NP, [](size_t n) { return dalloc(n); }, [](size_t n) { return ml5_zeros<int>(n); });
    d->hfin = dalloc(NP * D), d->carry = ml5_zeros<float>(D + 1);
    CK(cudaMemset(d->carry + D, 0xff, 4));  // no position yet (-1)
    d->emb = dalloc(NP * D), d->hin = dalloc(NP * D), d->cat = dalloc(NP * 2 * D), d->catq = dalloc(NP * 2 * D);
    d->x = dalloc(NP * D), d->res = dalloc(NP * D), d->xsc = dalloc(NP * D), d->shared = dalloc(NP * D);
    d->rsum = dalloc(NP * k.xw), d->routed = dalloc(NP * D), d->out = dalloc(NP * D);
    d->prev = dalloc(D), d->hprev = dalloc(D);
    d->zero = ml5_zeros<float>(c.vocab);
    d->row_d = (uint16_t *)dalloc(D / 2);
    CK(cudaMallocHost(&d->row_h, (size_t)D * 2));
    d->cal.ext = d->block();  // no longer block (STBL_DRAFT_EXT)
    // The MTP head has no confidence output (confidence() is 0): the rule's acceptance curve is on the output head's margin only,
    // fitted (logistic, maximum likelihood) on scripts/prompts_train.json's 91 prompts, 192 tokens each with every round verifying
    // its 3 drafts: 16054 labelled drafts, 54.6% right; log loss 0.523 (GLM-5.3-Flash's curve 0.536), each depth's own fit within
    // 0.002 of the pooled one, leaving one kind of prompt out 0.524.
    d->cal.mg_w[0] = 0.0, d->cal.mg_w[1] = -1.2349, d->cal.mg_w[2] = 0.6030;
    // The step prices' priors (seconds; the rule's moving averages start here at each request): their averages on those prompts,
    // measured on a DGX Spark (GB10). The core's defaults are DSpark's, whose later steps are cheap; a step here runs a MoE layer.
    d->cal.dc_b = 0.0012, d->cal.dc_hm = 0.0031, d->cal.dc_m = 0.0026;
    if (const char *e = getenv("STBL_ML5_MTP_TRACE"); e && e[0] && !(d->trace = fopen(e, "wb")))
        throw std::runtime_error("cannot open STBL_ML5_MTP_TRACE");
    fprintf(stderr, "stbl: mistral_large5: MTP draft head, %d drafts a round%s%s\n", d->drafts,
            d->rin ? "" : " (STBL_ML5_MTP_INDUCTOR: Inductor-form norms)", d->trace ? " (STBL_ML5_MTP_TRACE: every row to the trace)" : "");
    return d;
}
