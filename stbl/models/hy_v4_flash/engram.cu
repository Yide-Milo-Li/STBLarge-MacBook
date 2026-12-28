// Hy4-flash's Engram (HYV4FlashEngramLayer, Transformers PR #50903 c2ec850): before layers 1, 11, 21, 31's attention, a hashed
// 2- and 3-gram lookup (16 heads of 96 BF16 values, read from the table on the drive) gated into each of the 4 streams. The
// rows depend only on the tokens, so a forward's are read at its start (begin) while the GPU runs the layers before them.
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

// The hash of Engram layer li (its index among the Engram layers).
HyEngramHash hy_engram_hash(const HyState &s, int li) {
    const HyCfg &h = s.c;
    const size_t per = (size_t)(h.eng_ngram - 1) * h.eng_heads;
    HyEngramHash e;
    e.lookup = s.lookup.data(), e.lookup_n = (int64_t)s.lookup.size(), e.pad = h.eng_pad;
    e.ngram = h.eng_ngram, e.heads = h.eng_heads;
    e.mult = h.eng_mult.data() + (size_t)li * h.eng_ngram;
    e.primes = h.eng_primes.data() + li * per;
    e.off = s.eng_off.data() + li * per;
    return e;
}

// The last n history positions' rows of every Engram layer into eng_stage [layer][kMaxPos][heads][hd]: in one io_uring batch
// (STBL_ENGRAM_URING, core/row_table.cu; reaped by hy_engram, a group per Engram layer), else on a pool of threads in the
// background (eng_read); the rows are hashed here, on the calling thread.
void hy_engram_read(stbl_model *m, int n) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const int nl = (int)h.eng_layers.size(), per = (h.eng_ngram - 1) * h.eng_heads;
    const size_t row = (size_t)h.eng_hd * 2;
    struct Item {
        const RowTable *t;
        uint64_t row;
        uint8_t *dst;
    };
    auto items = std::make_shared<std::vector<Item>>();
    int64_t rows[16];
    for (int li = 0; li < nl; li++) {
        const HyEngramHash e = hy_engram_hash(s, li);
        const RowTable *t = &s.layer[h.eng_layers[li]].eng_rows;
        for (int j = 0; j < n; j++) {
            e.rows(s.history.data(), (int64_t)s.history.size() - n + j, rows);
            for (int r = 0; r < per; r++)
                items->push_back({t, (uint64_t)rows[r], s.eng_stage + (((size_t)li * kMaxPos + j) * per + r) * row});
        }
    }
    if (s.eng_ring.ur) {
        RowRing &rr = s.eng_ring;
        row_drop(rr);  // the last forward's reads (its Engram layers have reaped them unless it failed)
        unsigned tail = *rr.ur->sq_tail, queued = 0;
        for (size_t i = 0; i < items->size(); i++) {
            const Item &it = (*items)[i];
            const int li = (int)(i / ((size_t)n * per));  // items are by Engram layer, then position, then row
            queued += row_queue(rr, *it.t, it.row, it.dst, (uint32_t)li, i, m->dio_align, tail);
        }
        row_submit(rr, tail, queued);
        return;
    }
    s.eng_read = std::async(std::launch::async, [items] {
        std::atomic<size_t> next{0};
        std::atomic<bool> ok{true};
        auto work = [&] {
            for (size_t i; ok && (i = next++) < items->size();)
                if (!row_read(*(*items)[i].t, (*items)[i].row, (*items)[i].dst)) ok = false;
        };
        std::vector<std::thread> pool;
        for (int t = 0; t < 16; t++) pool.emplace_back(work);
        for (auto &t : pool) t.join();
        if (!ok) throw std::runtime_error("engram row read failed");
    });
}

// The gated update of the streams S from the Engram layer's normed keys, queries and value (padding positions skipped).
void hy_engram_gate_of(stbl_model *m, const HyLayer &W, int n, float *S, const char *mask_) {
    HyState &s = *hy_of(m);
    HyEngMask mask = {};
    for (int j = 0; j < n; j++) mask.on[j] = mask_[j];
    stbl_hy_engram_gate(S, s.eng_kn, s.eng_qn, s.eng_main, W.eng_scales, mask, m->c.hc, m->c.dim, n, m->st);
}

// The 4 key projections and the value projection (all read the rows' embedding): STBL_GEMV_MERGE bit 2 in two launches
// (stbl_gemv_multi takes up to 3); then (STBL_FUSE bit 1) the biases, the 9 norms and unified_pre_gamma in one launch. Each value
// bit for bit the separate calls'. False (nothing queued) when a shape is not covered.
bool hy_engram_merged(stbl_model *m, const HyLayer &W, int n, const float *S) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const size_t D = c.dim, H = (size_t)c.hc * c.dim;
    if (!(m->gmerge & 2) || !(m->fuse & 1) || c.hc != 4 || W.eng_value.type != DT_BF16) return false;
    for (int q = 0; q < 4; q++)
        if (W.eng_key[q].type != DT_BF16 || W.eng_key[q].k != W.eng_value.k) return false;
    const int k = W.eng_value.k, ro[3] = {0, 0, 0};
    float *y0[3] = {s.eng_k, s.eng_k + (size_t)n * D, s.eng_k + 2 * (size_t)n * D};
    const void *w0[3] = {W.eng_key[0].w, W.eng_key[1].w, W.eng_key[2].w};
    const int r0[3] = {W.eng_key[0].rows, W.eng_key[1].rows, W.eng_key[2].rows};
    float *y1[2] = {s.eng_k + 3 * (size_t)n * D, s.eng_v};
    const void *w1[2] = {W.eng_key[3].w, W.eng_value.w};
    const int r1[2] = {W.eng_key[3].rows, W.eng_value.rows};
    HyEngNorms J = {};
    J.nj = 9;
    for (int q = 0; q < 4; q++) {
        float *kq = s.eng_k + (size_t)q * n * D;
        J.j[q] = {kq, W.eng_key_b[q], W.eng_nkey + q * D, nullptr, kq, s.eng_kn + (size_t)q * n * D, D};
        J.j[4 + q] = {S + q * D, nullptr, W.eng_nquery + q * D, nullptr, nullptr, s.eng_qn + (size_t)q * n * D, H};
    }
    J.j[8] = {s.eng_v, W.eng_value_b, nullptr, W.eng_gamma, s.eng_v, s.eng_main, D};
    if (!stbl_gemv_multi(0, 3, y0, w0, nullptr, r0, ro, s.eng_emb, (size_t)k, k, n, m->st)) return false;
    if (!stbl_gemv_multi(0, 2, y1, w1, nullptr, r1, ro, s.eng_emb, (size_t)k, k, n, m->st)) {
        for (int q = 3; q < 4; q++) gemv_n(m, W.eng_key[q], y1[0], s.eng_emb, n, false);
        gemv_n(m, W.eng_value, s.eng_v, s.eng_emb, n, false);
    }
    if (!stbl_hy_engram_norms(&J, n, c.dim, 1.1920928955078125e-07f, m->st)) {
        for (int q = 0; q < 9; q++) {
            const HyEngNormJob &b = J.j[q];
            if (b.bias) stbl_hy_add_bf16(b.xb, b.x, b.bias, c.dim, n * c.dim, m->st);
            stbl_hy_rms_norm_fused(b.out, D, b.bias ? b.xb : b.x, b.xs, b.w, 0, n, c.dim, 1.1920928955078125e-07f, m->st);
            if (b.gamma) stbl_hy_mul_bf16(b.out, b.out, b.gamma, c.dim, n * c.dim, m->st);
        }
    }
    return true;
}

// Engram layer il on the n positions' streams m->h (HYV4FlashEngramLayer.forward, then `hidden_states + engram_output`): the
// rows' FP8 round trip and per-head norms, the 4 key projections (+ bias) normed, each stream's query norm, the value
// projection (+ bias) through the unweighted norm times unified_pre_gamma, and the gated update; positions holding the padding
// token (engram_mask) get nothing. The norms are nn.RMSNorm (eps FLT_EPSILON for BF16 input in torch 2.14).
// The streams S [n][hc][dim] of n <= kMaxPos positions, their rows (BF16, [n][heads][hd]) at stage (pinned host), mask: per
// position, not the padding token.
void hy_engram_on(stbl_model *m, int il, int n, float *S, const uint8_t *stage, const char *mask_) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const HyLayer &W = s.layer[il];
    const float eps = 1.1920928955078125e-07f;
    const int per = (h.eng_ngram - 1) * h.eng_heads;
    const size_t D = c.dim, H = (size_t)c.hc * c.dim;
    CK(cudaMemcpyAsync(s.eng_raw, stage, (size_t)n * per * h.eng_hd * 2, cudaMemcpyHostToDevice, m->st));
    stbl_hy_engram_embed(s.eng_emb, s.eng_raw, W.eng_hnorm, n, per, h.eng_hd, h.eng_fp8, m->st);
    if (hy_engram_merged(m, W, n, S)) return hy_engram_gate_of(m, W, n, S, mask_);
    for (int q = 0; q < c.hc; q++) {
        float *k = s.eng_k + (size_t)q * n * D, *kn = s.eng_kn + (size_t)q * n * D, *qn = s.eng_qn + (size_t)q * n * D;
        gemv_n(m, W.eng_key[q], k, s.eng_emb, n, false);
        stbl_hy_add_bf16(k, k, W.eng_key_b[q], c.dim, n * c.dim, m->st);
        stbl_hy_rms_norm_fused(kn, D, k, D, W.eng_nkey + q * D, 0, n, c.dim, eps, m->st);
        stbl_hy_rms_norm_fused(qn, D, S + q * D, H, W.eng_nquery + q * D, 0, n, c.dim, eps, m->st);
    }
    gemv_n(m, W.eng_value, s.eng_v, s.eng_emb, n, false);
    stbl_hy_add_bf16(s.eng_v, s.eng_v, W.eng_value_b, c.dim, n * c.dim, m->st);
    stbl_hy_rms_norm_fused(s.eng_main, D, s.eng_v, D, nullptr, 0, n, c.dim, eps, m->st);
    stbl_hy_mul_bf16(s.eng_main, s.eng_main, W.eng_gamma, c.dim, n * c.dim, m->st);
    hy_engram_gate_of(m, W, n, S, mask_);
}

void hy_engram(stbl_model *m, int il, int n) {
    HyState &s = *hy_of(m);
    const int per = (s.c.eng_ngram - 1) * s.c.eng_heads;
    mark(m, T_ENGRAM);
    if (s.eng_read.valid()) s.eng_read.get();  // rethrows a failed read
    else if (s.eng_ring.ur) row_reap(s.eng_ring, s.layer[il].engram);
    hy_engram_on(m, il, n, m->h, s.eng_stage + (size_t)s.layer[il].engram * kMaxPos * per * s.c.eng_hd * 2, s.eng_mask.data());
    mark(m, T_HC);
}

// The Engram ring's descriptor closed with the state (its mappings go at stbl_close: core/close_ledger.h; the ring with the last of
// them); the last forward's reads reaped first.
HyState::~HyState() {
    if (!eng_ring.ur) return;
    try {
        row_reap(eng_ring, -1);
    } catch (...) {
    }
    ::close(eng_ring.ur->fd);
}
