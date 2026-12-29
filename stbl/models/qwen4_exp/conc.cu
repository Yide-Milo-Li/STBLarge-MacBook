// Qwen3.8-Flash-Next's part of concurrency (core/conc.cu, core/conc_types.h ConcOps): a sequence slot's buffers (every GDN layer's
// recurrent state and convolution ring, every QSA layer's K / V, raw index keys and group keys, the PLE ring, the records, the streams the
// draft head reads, the token history; the draft head's caches and carry) and the steps of a batched verify forward that depend on the
// sequence: the n-gram rows and the PLE update, GDN and QSA (front part 1) per sequence, each the call the single-sequence forward makes
// with that sequence's state, its first position and its columns' rows. The front halves' graph segments (parts 0 and 2) read no position
// (layer.cu), so they run once over every column. Taken on the 4-bit checkpoint (every expert resident) and on the BF16 one, its n-gram
// rows staged as BF16 or gathered from the table in device memory; with its experts read from the drive (Qwen3.8-Flash-Next's, whose fit
// holds them not) a batched forward reads the union of its columns' experts as a forward of that many positions of one sequence does
// (core moe: each expert once, its columns' arithmetic unchanged), and makes no stall-time guess (core/conc.cu).
// Not a compile unit: stbl/model.cu includes it last, inside the anonymous namespace (core/parts.h STBL_PART_CONC).

struct QwSeqLayer {
    float *S = nullptr, *ring = nullptr, *gk = nullptr, *ple_ring = nullptr;
    void *kc = nullptr, *vc = nullptr, *ik = nullptr;
};

struct QwSeq {
    std::unique_ptr<QwSeqLayer[]> L;
    float *rec[2] = {}, *hfin4 = nullptr;
    std::vector<int64_t> hist;
    std::vector<int> tokens;
    // the draft head's (QwMtp)
    void *dkc = nullptr, *dvc = nullptr, *dik = nullptr;
    float *dgk = nullptr, *carry = nullptr;
    int pend_p0 = 0, pend_n = 0, carry_pos = -1, lab_p0 = -1, lab_steps = 0, lab_n = 0, lab_acc = -1, rows_max = -1;
    bool carry_done = false;
    size_t rows_seen = 0;
    std::vector<int> pend_tok;
};

// The part's scratch: a batched forward's streams after the last write-back, [kMaxPos][hc dim] (QwState::hfin4 while it runs), and the
// early n-gram switch the batched rounds turn off.
struct QwConc {
    float *hfin = nullptr;
    int ng_early = 0;
};

QwMtp *qw_conc_mtp(stbl_model *m) { return m->drafter ? static_cast<QwMtp *>(m->drafter.get()) : nullptr; }

const char *qw_conc_refuse(stbl_model *m) {
    const QwState &s = *qw_of(m);
    // (the BF16 checkpoint's stall-time guess is on by default: a batched forward makes none, core/conc.cu)
    if (s.kind == QwKind::kNvfp4 && m->recipe->guesses()) return "qwen4_exp: batched forwards do not go with the stall-time guess (STBL_SPEC_PF)";
    if (s.lens) return "qwen4_exp: batched forwards do not go with the look-ahead lens (STBL_LENS)";
    if (s.kind != QwKind::kNvfp4) return nullptr;  // the BF16 checkpoint: experts resident or from the drive alike
    size_t want = 0;
    for (const ExpertGroup &g : m->xg)
        if (!g.resident) want += (size_t)g.experts;
    if (m->ec.where.size() < want) return "qwen4_exp: batched forwards need every expert in the cache (some are read from the drive)";
    return nullptr;
}

void *qw_conc_open(stbl_model *m) {
    auto c = std::make_unique<QwConc>();  // (an allocation that throws leaves no host object behind; the device's: the ledger's)
    c->hfin = dalloc((size_t)kMaxPos * m->c.hc * m->c.dim);
    c->ng_early = qw_of(m)->ng_early;
    return c.release();
}

size_t qw_conc_bytes(const stbl_model *m, int ctx) {
    const QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    const size_t QKV = 2 * h.lk_heads * h.lhd + h.lv_heads * h.lhd, H = (size_t)m->c.hc * m->c.dim;
    const size_t kvb = (size_t)h.kv_heads * h.hd * (s.round->kv_fp8 ? 1 : 2), ikb = (size_t)h.idx_dim * (s.round->idx_key ? 1 : 2);
    const size_t attn = 2 * (((size_t)ctx * kvb + 3) / 4) + ((size_t)ctx * ikb + 3) / 4 + ((size_t)ctx / h.idx_ratio + 1) * h.idx_dim;
    size_t f = 2 * std::max(1, s.ngdn) * s.rec_layer + (size_t)kMaxPos * H;
    for (const QwLayer &W : s.layer) {
        if (W.qsa) f += attn;
        else f += (size_t)h.lv_heads * h.lhd * h.lhd + (size_t)h.ring * QKV;
        if (W.ple) f += (size_t)h.ple_ring * H;
    }
    if (m->drafter) f += attn + H;
    return f * 4;
}

void *qw_conc_seq_own(stbl_model *m) {
    QwSeq *q = new QwSeq();
    q->L.reset(new QwSeqLayer[m->c.layers]);
    return q;  // its fields come from the first save
}

void *qw_conc_seq_new(stbl_model *m, int ctx) {
    const QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    const size_t QKV = 2 * h.lk_heads * h.lhd + h.lv_heads * h.lhd, H = (size_t)m->c.hc * m->c.dim;
    const size_t kvb = (size_t)h.kv_heads * h.hd * (s.round->kv_fp8 ? 1 : 2), ikb = (size_t)h.idx_dim * (s.round->idx_key ? 1 : 2);
    auto q = std::make_unique<QwSeq>();  // (as qw_conc_open)
    q->L.reset(new QwSeqLayer[m->c.layers]);
    for (int il = 0; il < m->c.layers; il++) {
        const QwLayer &W = s.layer[il];
        QwSeqLayer &y = q->L[il];
        if (W.qsa) {
            y.kc = dalloc(((size_t)ctx * kvb + 3) / 4), y.vc = dalloc(((size_t)ctx * kvb + 3) / 4);
            y.ik = dalloc(((size_t)ctx * ikb + 3) / 4);
            y.gk = dalloc(((size_t)ctx / h.idx_ratio + 1) * h.idx_dim);
        } else {
            y.S = dalloc((size_t)h.lv_heads * h.lhd * h.lhd);
            y.ring = dalloc((size_t)h.ring * QKV);
        }
        if (W.ple) y.ple_ring = dalloc((size_t)h.ple_ring * H);
    }
    for (int p = 0; p < 2; p++) q->rec[p] = dalloc(std::max(1, s.ngdn) * s.rec_layer);
    q->hfin4 = dalloc((size_t)kMaxPos * H);
    if (m->drafter) {
        q->dkc = dalloc(((size_t)ctx * kvb + 3) / 4), q->dvc = dalloc(((size_t)ctx * kvb + 3) / 4);
        q->dik = dalloc(((size_t)ctx * ikb + 3) / 4);
        q->dgk = dalloc(((size_t)ctx / h.idx_ratio + 1) * h.idx_dim);
        q->carry = dalloc(H);
    }
    return q.release();
}

// The live fields (QwState, QwLayer, QwMtp) and a slot's, exchanged: save keeps the live values in the slot, load puts the slot's in place.
void qw_conc_swap(stbl_model *m, QwSeq &q, bool to_slot) {
    QwState &s = *qw_of(m);
    for (int il = 0; il < m->c.layers; il++) {
        QwLayer &W = s.layer[il];
        QwSeqLayer &y = q.L[il];
        if (to_slot) y.S = W.S, y.ring = W.ring, y.kc = W.kc, y.vc = W.vc, y.ik = W.ik, y.gk = W.gk, y.ple_ring = W.ple_ring;
        else W.S = y.S, W.ring = y.ring, W.kc = y.kc, W.vc = y.vc, W.ik = y.ik, W.gk = y.gk, W.ple_ring = y.ple_ring;
    }
    if (to_slot) q.rec[0] = s.rec[0], q.rec[1] = s.rec[1], q.hfin4 = s.hfin4;
    else s.rec[0] = q.rec[0], s.rec[1] = q.rec[1], s.hfin4 = q.hfin4;
    std::swap(s.hist, q.hist);
    std::swap(s.tokens, q.tokens);
    if (QwMtp *d = qw_conc_mtp(m)) {
        if (to_slot) {
            q.dkc = d->kc, q.dvc = d->vc, q.dik = d->ik, q.dgk = d->gk, q.carry = d->carry;
            q.pend_p0 = d->pend_p0, q.pend_n = d->pend_n, q.carry_pos = d->carry_pos, q.carry_done = d->carry_done;
            q.lab_p0 = d->lab_p0, q.lab_steps = d->lab_steps, q.lab_n = d->lab_n, q.lab_acc = d->lab_acc;
            q.rows_seen = d->rows_seen, q.rows_max = d->rows_max;
        } else {
            d->kc = q.dkc, d->vc = q.dvc, d->ik = q.dik, d->gk = q.dgk, d->carry = q.carry;
            d->pend_p0 = q.pend_p0, d->pend_n = q.pend_n, d->carry_pos = q.carry_pos, d->carry_done = q.carry_done;
            d->lab_p0 = q.lab_p0, d->lab_steps = q.lab_steps, d->lab_n = q.lab_n, d->lab_acc = q.lab_acc;
            d->rows_seen = q.rows_seen, d->rows_max = q.rows_max;
            d->anchor = -1, d->ctx_pending = false;  // a round's own: the next round starts them again
        }
        std::swap(d->pend_tok, q.pend_tok);
    }
    if (!to_slot) s.ng_pre_pos = -1, s.lf_col = -1, s.lf_dep = 0;  // a round's early rows and leaf belong to the sequence that made them
}

void qw_conc_save(stbl_model *m, void *seq) { qw_conc_swap(m, *(QwSeq *)seq, true); }
void qw_conc_load(stbl_model *m, void *seq) { qw_conc_swap(m, *(QwSeq *)seq, false); }

// The forward's start (QwRecipe::begin per sequence): each slot's history and last tokens; the n-gram rows of every column from its own
// sequence's history, staged in its columns and read in one batch (qw_ng_read's indices: column x rows a position); the embeddings of
// every column (column-wise). Refused while the model's image set holds an image: it is one sequence's (vision_mm.cpp), not a slot's.
void qw_conc_begin(stbl_model *m, void *ctx, void *const *seqs, const ConcBatch &b) {
    if (stbl_qv_mm_count(m) > 0) throw std::runtime_error("qwen4_exp: batched forwards do not take images (the image set is one sequence's)");
    QwState &s = *qw_of(m);
    const QwConc &cc = *(const QwConc *)ctx;
    s.xrun = QwXRun();
    s.lf_col = -1, s.lf_dep = 0, s.ng_pre_pos = -1;
    const int per = (s.c.ngram - 1) * s.c.ngram_heads;
    auto items = std::make_shared<std::vector<QwNgItem>>();
    for (int i = 0; i < b.R; i++) {
        QwSeq &q = *(QwSeq *)seqs[i];
        const int *t = b.tokens + b.col[i];
        q.hist.resize(b.pos[i]);
        q.hist.insert(q.hist.end(), t, t + b.n[i]);
        q.tokens.assign(t, t + b.n[i]);
        if (s.ng_mem) continue;  // the table in device memory: layer_input gathers each sequence's rows (qw_ng_read reads none)
        std::swap(s.hist, q.hist);
        const std::vector<QwNgItem> it = qw_ng_items(s, b.pos[i], b.n[i], s.ng_stage + (size_t)b.col[i] * per * s.ng_row);
        std::swap(s.hist, q.hist);
        items->insert(items->end(), it.begin(), it.end());
    }
    if (s.ng_mem) {
        // nothing to read here (as qw_ng_read with the table in device memory)
    } else if (s.ng_ring.ur) {
        RowRing &rr = s.ng_ring;
        row_drop(rr);  // what is still in flight (a draft's early rows, a forward that threw) before the stage is written again
        unsigned tail = *rr.ur->sq_tail, queued = 0;
        for (size_t k = 0; k < items->size(); k++)
            queued += row_queue(rr, *(*items)[k].t, (*items)[k].row, (*items)[k].dst, 0, k, m->dio_align, tail);
        row_submit(rr, tail, queued);
    } else {
        if (s.ng_read.valid()) s.ng_read.wait();
        s.ng_read = std::async(std::launch::async, [items] { qw_ng_pool(*items); });
    }
    const Cfg &c = m->c;
    const size_t H = (size_t)c.hc * c.dim;
    embed_rows(m, b.tokens, b.N);
    if (s.eng.embed1) {
        int rows[kMaxPos];
        for (int j = 0; j < b.N; j++) rows[j] = m->emb.fd[0] >= 0 ? j : b.tokens[j];
        stbl_qw_embed(m->h, m->embed, rows, b.N, (int)c.dim, m->st);
    } else {
        for (int j = 0; j < b.N; j++) stbl_embed(m->h + j * H, m->embed, m->emb.fd[0] >= 0 ? j : b.tokens[j], c.dim, c.hc, m->st);
    }
    s.hfin4 = cc.hfin;  // final_hidden writes every column there; end hands each slot its rows
}

// The PLE layer (QwRecipe::layer_input, qw_ple): the rows decoded (4-bit: NVFP4; BF16 as staged; with the table in device memory,
// hashed and gathered per sequence from its own history) and key_proj / value_proj over every column, then the gated, normed,
// convolved update per sequence on its own ring from its first position.
void qw_conc_layer_input(stbl_model *m, int il, void *ctx, void *const *seqs, const ConcBatch &b) {
    QwState &s = *qw_of(m);
    const QwLayer &W = s.layer[il];
    if (!W.ple) return;
    qw_ng_wait(m);
    const size_t D = m->c.dim, H = (size_t)m->c.hc * D, per = (size_t)(s.c.ngram - 1) * s.c.ngram_heads;
    if (s.ng_mem) {
        const int nc = s.c.ngram - 1;
        for (int i = 0; i < b.R; i++) {
            const QwSeq &q = *(const QwSeq *)seqs[i];
            std::vector<int64_t> win((size_t)b.n[i] + nc);
            for (int k = 0; k < b.n[i] + nc; k++) win[k] = b.pos[i] - nc + k < 0 ? KQ_NG_BEFORE : q.hist.at((size_t)(b.pos[i] - nc + k));
            stbl_qw_ng_gather(s.e + (size_t)b.col[i] * D, nullptr, s.ng_mem, s.c.ngram_hd, &s.ng_hash, win.data(), b.n[i], m->st);
        }
    } else {
        CK(cudaMemcpyAsync(s.ng_dev, s.ng_stage, b.N * per * s.ng_row, cudaMemcpyHostToDevice, m->st));
        if (s.kind == QwKind::kNvfp4) stbl_qw_ngram_nvfp4(s.e, (const uint8_t *)s.ng_dev, W.ng_scale2, b.N, m->st);
        else stbl_qw_ngram_bf16(s.e, (const uint16_t *)s.ng_dev, b.N, (int)D, m->st);
    }
    qw_lin(m, W.key, s.key, s.e, D, b.N, QwRole::kDecode, s.lin_ws);
    qw_lin(m, W.value, s.val, s.e, D, b.N, QwRole::kDecode, s.lin_ws);
    for (int i = 0; i < b.R; i++) {
        const QwSeq &q = *(const QwSeq *)seqs[i];
        const size_t c0 = (size_t)b.col[i];
        stbl_qw_ple(m->h + c0 * H, s.key + c0 * H, s.val + c0 * D, W.norm_key, W.norm_query, W.norm_conv, W.ple_conv, q.L[il].ple_ring,
                    s.c.ple_ring, b.pos[i], b.n[i], 1, (int)D, s.round->ple, m->st, -1, 0);
    }
}

// Front part 1 (layer.cu QwRecipe::front, qw_attn_mid) per sequence: its layer state, records and first position, the column buffers from
// its first column (every one [n][width], kq_dense.h).
void qw_conc_mid(stbl_model *m, int il, void *ctx, void *const *seqs, const ConcBatch &b) {
    QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    QwLayer &W = s.layer[il];
    const QwBufs b0 = qw_bufs(s);
    const size_t QKV = 2 * h.lk_heads * h.lhd + h.lv_heads * h.lhd, V = (size_t)h.lv_heads * h.lhd, QN = (size_t)h.lk_heads * h.lhd;
    const size_t A = (size_t)h.heads * h.hd, KV = (size_t)h.kv_heads * h.hd, IQK = (size_t)(h.idx_heads + 1) * h.idx_dim;
    const size_t IQ = (size_t)h.idx_heads * h.idx_dim;
    for (int i = 0; i < b.R; i++) {
        const QwSeq &q = *(const QwSeq *)seqs[i];
        const QwSeqLayer &y = q.L[il];
        const size_t c = (size_t)b.col[i];
        QwBufs x = b0;
        x.qkv = b0.qkv + c * QKV, x.qkvc = b0.qkvc + c * QKV, x.z = b0.z + c * V, x.a = b0.a + c * h.lv_heads, x.b = b0.b + c * h.lv_heads;
        x.qn = b0.qn + c * QN, x.o = b0.o + c * V, x.go = b0.go + c * std::max(V, A);
        x.qraw = b0.qraw + c * 2 * A, x.kraw = b0.kraw + c * KV, x.vraw = b0.vraw + c * KV, x.q = b0.q + c * A, x.gate = b0.gate + c * A;
        x.kk = b0.kk + c * KV, x.iqk = b0.iqk + c * IQK, x.iq = b0.iq + c * IQ;
        W.S = y.S, W.ring = y.ring, W.kc = y.kc, W.vc = y.vc, W.ik = y.ik, W.gk = y.gk;
        s.rec[0] = q.rec[0], s.rec[1] = q.rec[1];
        m->rec_par = b.rec_par[i];
        float *rec_new = W.qsa ? nullptr : s.rec[b.rec_par[i] ^ 1] + (size_t)W.gidx * s.rec_layer;
        qw_attn_mid(m, W, b.n[i], b.pos[i], x, rec_new, b.rec_pend[i], 0, false, -1, 0);
    }
}

// After final_hidden: each slot's rows of the streams the draft head reads, into its own hfin4.
void qw_conc_end(stbl_model *m, void *ctx, void *const *seqs, const ConcBatch &b) {
    const QwConc &cc = *(const QwConc *)ctx;
    const size_t H = (size_t)m->c.hc * m->c.dim;
    for (int i = 0; i < b.R; i++)
        CK(cudaMemcpyAsync(((QwSeq *)seqs[i])->hfin4, cc.hfin + (size_t)b.col[i] * H, b.n[i] * H * 4, cudaMemcpyDeviceToDevice, m->st));
}

void qw_conc_round(stbl_model *m, void *ctx, bool batched) { qw_of(m)->ng_early = batched ? 0 : ((const QwConc *)ctx)->ng_early; }

// stbl_close: the host objects (the device buffers are the ledger's).
void qw_conc_seq_free(void *seq) { delete (QwSeq *)seq; }
void qw_conc_close(void *ctx) { delete (QwConc *)ctx; }

const ConcOps kQwConcOps = {qw_conc_refuse, qw_conc_open, qw_conc_seq_own, qw_conc_seq_new, qw_conc_bytes, qw_conc_save, qw_conc_load,
                            qw_conc_begin, qw_conc_layer_input, qw_conc_mid, qw_conc_end, qw_conc_round, qw_conc_seq_free, qw_conc_close};
