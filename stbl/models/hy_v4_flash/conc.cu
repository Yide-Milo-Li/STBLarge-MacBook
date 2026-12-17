// Hy4-flash's part of concurrency (core/conc.cu, core/conc_types.h ConcOps): a sequence slot's buffers (every sliding layer's ring and
// its kernel undo area, every indexed layer's latent rows, index keys and pooled group keys and the indexer's picks of the last forward,
// the token history Engram hashes; the DFly draft head's final hidden states) and the steps of a batched verify forward that depend on
// the sequence. While slots are open (HyState::slots) every attention is plain launches in front part 1, in each slot's own forwards
// too (no graph segment holds one, so none holds a slot's cache addresses: graph variant 3), and a batched forward's graph segments of
// parts 0 and 2 read no position and run once over every column, as the embedding, the iHC mixes,
// Engram's projections, the FFNs and the head do; part 1 (attn_mla.cu hy_attention_mid) runs per sequence with that sequence's caches,
// picks, first position and rollback log (a sliding layer's ring rows logged before they are overwritten, as a multi-position forward
// of the sequence alone logs them), the scratch buffers taken from its first column. A batch's Engram rows are hashed from each
// sequence's own history, into the columns' rows of the stage, at its start. No stall-time guess in a batched forward (core/conc.cu),
// no images (the image set is one sequence's). Every buffer of a slot that grows with its context or holds its sequence is listed once,
// in hy_conc_arrays: what a slot allocates, what it costs, what save / load exchange.
// Not a compile unit: stbl/model.cu includes it last, inside the anonymous namespace (core/parts.h STBL_PART_CONC).

// A slot's per-layer buffers (HyLayer's sequence fields) and its picks (the indexer's of the last forward: the draft head reads the
// last kept position's).
struct HySeqLayer {
    uint16_t *kv = nullptr, *tk = nullptr;
    float *gk = nullptr, *undo_ring = nullptr;
    int *picks = nullptr;
    bool picked[kMaxPos] = {};
};

struct HySeq {
    std::unique_ptr<HySeqLayer[]> L;
    std::vector<int64_t> history;
    // the draft head's (HyDrafter / HyRes2Drafter): the main model's final hidden states of the slot's last forward, and whether they are there
    float *hfin = nullptr;
    bool have = false, pf_done = false;
    int pf_row = 0;
};

// The draft head's per-slot fields: HyDrafter's (dfly.cu) or its packed copy's (res2_copy.cu HyRes2Drafter), the same fields.
template <class D>
void hy_conc_dfly_swap(D &d, HySeq &q, bool to_slot) {
    if (to_slot) q.hfin = d.hfin, q.have = d.have, q.pf_done = d.pf_done, q.pf_row = d.pf_row;
    else d.hfin = q.hfin, d.have = q.have, d.pf_done = q.pf_done, d.pf_row = q.pf_row;
}

// Every array of a slot: visit(where it is kept in the slot, floats) for each, in one place (ctx positions; the load's own sizes,
// load.cu HyRecipe::load's layers, the core's ring undo areas core/state_list.cu state_place_undo, dfly.cu HyRecipe::drafter).
template <typename F>
void hy_conc_arrays(const stbl_model *m, HySeq &q, int ctx, F visit) {
    const HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const size_t la = (size_t)h.kv_rank + h.rope;
    for (int il = 0; il < m->c.layers; il++) {
        HySeqLayer &y = q.L[il];
        if (s.layer[il].sparse) {
            visit((float **)&y.kv, (size_t)ctx * la / 2);
            visit((float **)&y.tk, (size_t)ctx * h.idx_dim / 2);
            visit(&y.gk, ((size_t)ctx / h.ratio + 1) * h.idx_dim);
            visit((float **)&y.picks, (size_t)kMaxPos * (h.group_topk - 1));
        } else {
            visit((float **)&y.kv, (size_t)h.window * la / 2);
            visit(&y.undo_ring, (size_t)kMaxPos * la / 2);
        }
    }
    if (m->drafter) visit(&q.hfin, (size_t)kMaxPos * m->c.dim);
}

const char *hy_conc_refuse(stbl_model *m) {
    // (the stall-time guess and its second stream: none in a batched forward, core/conc.cu; the look-ahead lens reads every column's
    // streams only)
    if (hy_of(m)->eager) return "hy_v4_flash: batched forwards do not go with STBL_HY_EAGER (a diagnostic)";
    return nullptr;
}

// The part's own: the model, whose slot mode (HyState::slots) the slots' close ends.
struct HyConc {
    stbl_model *m = nullptr;
};

void *hy_conc_open(stbl_model *m) {
    auto c = std::make_unique<HyConc>();
    c->m = m;
    hy_of(m)->slots = true;
    return c.release();
}

size_t hy_conc_bytes(const stbl_model *m, int ctx) {
    HySeq q;
    q.L.reset(new HySeqLayer[m->c.layers]);
    size_t f = 0;
    hy_conc_arrays(m, q, ctx, [&](float **, size_t n) { f += n; });
    return f * 4;
}

void *hy_conc_seq_own(stbl_model *m) {
    auto q = std::make_unique<HySeq>();
    q->L.reset(new HySeqLayer[m->c.layers]);
    return q.release();  // its fields come from the first save
}

void *hy_conc_seq_new(stbl_model *m, int ctx) {
    auto q = std::make_unique<HySeq>();  // (an allocation that throws leaves no host object behind; the device's: the ledger's)
    q->L.reset(new HySeqLayer[m->c.layers]);
    hy_conc_arrays(m, *q, ctx, [&](float **p, size_t n) { *p = dalloc(n); });  // zeroed: a sequence at its start
    return q.release();
}

// The live fields (HyLayer, HyState, HyDrafter) and a slot's, exchanged: save keeps the live values in the slot, load puts the slot's
// in place (and ends a batched forward's mode: a load follows its end, and its error).
void hy_conc_swap(stbl_model *m, HySeq &q, bool to_slot) {
    HyState &s = *hy_of(m);
    for (int il = 0; il < m->c.layers; il++) {
        HyLayer &W = s.layer[il];
        HySeqLayer &y = q.L[il];
        if (to_slot) {
            y.kv = W.kv, y.tk = W.tk, y.gk = W.gk, y.undo_ring = W.undo_ring, y.picks = W.picks;
            std::copy(W.picked, W.picked + kMaxPos, y.picked);
        } else {
            W.kv = y.kv, W.tk = y.tk, W.gk = y.gk, W.undo_ring = y.undo_ring, W.picks = y.picks;
            std::copy(y.picked, y.picked + kMaxPos, W.picked);
        }
    }
    std::swap(s.history, q.history);
    if (auto *d = dynamic_cast<HyDrafter *>(m->drafter.get())) hy_conc_dfly_swap(*d, q, to_slot);
    else if (auto *d2 = dynamic_cast<HyRes2Drafter *>(m->drafter.get())) hy_conc_dfly_swap(*d2, q, to_slot);
    else if (m->drafter) throw std::runtime_error("hy_v4_flash: a draft head the slots do not know");
    if (!to_slot) s.conc = false;
}

void hy_conc_save(stbl_model *m, void *seq) { hy_conc_swap(m, *(HySeq *)seq, true); }
void hy_conc_load(stbl_model *m, void *seq) { hy_conc_swap(m, *(HySeq *)seq, false); }

// A batch's Engram rows (hy_engram_read per sequence): column col + j's rows hashed from its sequence's history at its own position,
// into the stage's row col + j of each Engram layer; in one io_uring batch (each Engram layer a group, reaped by hy_engram) or on the
// threads in the background.
void hy_conc_engram_read(stbl_model *m, void *const *seqs, const ConcBatch &b) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    const int nl = (int)h.eng_layers.size(), per = (h.eng_ngram - 1) * h.eng_heads;
    const size_t row = (size_t)h.eng_hd * 2;
    struct Item {
        const RowTable *t;
        uint64_t row;
        uint8_t *dst;
        int li;
    };
    auto items = std::make_shared<std::vector<Item>>();
    std::vector<int64_t> rows(per);
    for (int li = 0; li < nl; li++) {
        const HyEngramHash e = hy_engram_hash(s, li);
        const RowTable *t = &s.layer[h.eng_layers[li]].eng_rows;
        for (int i = 0; i < b.R; i++) {
            const std::vector<int64_t> &hist = ((const HySeq *)seqs[i])->history;
            for (int j = 0; j < b.n[i]; j++) {
                e.rows(hist.data(), (int64_t)hist.size() - b.n[i] + j, rows.data());
                for (int r = 0; r < per; r++)
                    items->push_back({t, (uint64_t)rows[r], s.eng_stage + (((size_t)li * kMaxPos + b.col[i] + j) * per + r) * row, li});
            }
        }
    }
    if (s.eng_ring.ur) {
        RowRing &rr = s.eng_ring;
        row_reap(rr, -1);  // the last forward's reads (its Engram layers have reaped them unless it failed)
        unsigned tail = *rr.ur->sq_tail, queued = 0;
        for (size_t i = 0; i < items->size(); i++) {
            const Item &it = (*items)[i];
            queued += row_queue(rr, *it.t, it.row, it.dst, (uint32_t)it.li, i, m->dio_align, tail);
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

// The forward's start (HyRecipe::begin per sequence): each slot's history (its tokens appended) and the columns' padding mask; the
// Engram rows of every column; the embeddings of every column. Refused while the model's image set holds an image: it is one
// sequence's (images.cu), not a slot's.
void hy_conc_begin(stbl_model *m, void *ctx, void *const *seqs, const ConcBatch &b) {
    if (stbl_qv_mm_count(m) > 0) throw std::runtime_error("hy_v4_flash: batched forwards do not take images (the image set is one sequence's)");
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    const HyMm *mx = hy_mm_begin(m);  // (no image: the text RoPE tables, and the graphs back on if the last forward had images)
    const int img = mx ? mx->img : -1, vid = mx ? mx->vid : -1;
    s.conc = true;
    s.eng_mask.assign(b.N, 1);
    for (int i = 0; i < b.R; i++) {
        std::vector<int64_t> &hist = ((HySeq *)seqs[i])->history;
        if (hist.size() > (size_t)b.pos[i]) hist.resize(b.pos[i]);  // a forward that threw left it ahead (core/engine_forward.cu)
        for (int j = 0; j < b.n[i]; j++) {
            const int t = b.tokens[b.col[i] + j];
            hist.push_back(t);
            s.eng_mask[b.col[i] + j] = t != s.c.eng_pad && t != img && t != vid;
        }
    }
    s.n_last = b.N;
    s.post_def = false;
    if (!s.c.eng_layers.empty()) hy_conc_engram_read(m, seqs, b);
    const size_t H = (size_t)c.hc * c.dim;
    embed_rows(m, b.tokens, b.N);
    for (int j = 0; j < b.N; j++) stbl_embed(m->h + j * H, m->embed, m->emb.fd[0] >= 0 ? j : b.tokens[j], c.dim, c.hc, m->st);
}

// Before layer il's front half: the recipe's own layer_input (Engram, or the packed copy's: res2_copy.cu) on every column (its rows by
// column; its projections column-wise).
void hy_conc_layer_input(stbl_model *m, int il, void *ctx, void *const *seqs, const ConcBatch &b) { m->recipe->layer_input(m, il, b.N); }

// Front part 1 (HyRecipe::front, hy_attention_mid) per sequence: its layer state, picks, rollback log and first position; the scratch
// buffers from its first column (each [n][width] as load.cu allocates them, a layer's heads its own: W.heads); the buffers put back after
// each sequence (part 2's graph segment reads them from column 0). A sliding layer's ring rows the sequence overwrites are logged first
// (its forward alone logs them when it has more than one position: core/state_list.cu state_undo, through its own log).
void hy_conc_mid(stbl_model *m, int il, void *ctx, void *const *seqs, const ConcBatch &b) {
    HyState &s = *hy_of(m);
    const HyCfg &h = s.c;
    HyLayer &W = s.layer[il];
    const size_t la = (size_t)h.kv_rank + h.rope, H = W.heads, D = m->c.dim;
    struct {  // the scratch pointers at column 0, put back after each sequence
        float *x, *qr, *q, *kv, *qab, *olat, *scores, *iq, *ihw, *itk, *gscore;
        uint16_t *kvs;
    } base = {s.x, s.qr, s.q, s.kv, s.qab, s.olat, s.scores, s.iq, s.ihw, s.itk, s.gscore, s.kvs};
    auto put_back = [&] {
        s.x = base.x, s.qr = base.qr, s.q = base.q, s.kv = base.kv, s.qab = base.qab, s.olat = base.olat, s.scores = base.scores;
        s.iq = base.iq, s.ihw = base.ihw, s.itk = base.itk, s.gscore = base.gscore, s.kvs = base.kvs;
    };
    for (int i = 0; i < b.R; i++) {
        HySeq &q = *(HySeq *)seqs[i];
        HySeqLayer &y = q.L[il];
        const size_t c = (size_t)b.col[i];
        const int n = b.n[i], pos0 = b.pos[i];
        W.kv = y.kv, W.tk = y.tk, W.gk = y.gk, W.undo_ring = y.undo_ring, W.picks = y.picks;
        s.x = base.x + c * D, s.qr = base.qr + c * h.q_rank, s.q = base.q + c * H * (h.nope + h.rope), s.kv = base.kv + c * la;
        s.qab = base.qab + c * H * la, s.olat = base.olat + c * H * h.kv_rank, s.scores = base.scores + c * H * s.lds;
        s.iq = base.iq + c * h.idx_heads * h.idx_dim, s.ihw = base.ihw + c * h.idx_heads, s.itk = base.itk + c * h.idx_dim;
        s.gscore = base.gscore + c * s.glds, s.kvs = base.kvs + c * la;
        conc_undo_swap(m, b, i);
        try {
            if (!W.sparse && n > 1)  // the ring rows its positions overwrite (state_undo's undo_save, the slot's ring)
                for (int j = 0; j < n; j++) undo_save(m, (float *)W.kv + (size_t)((pos0 + j) % h.window) * (la / 2), la / 2, j);
            hy_attention_mid(m, il, n, pos0, false);
        } catch (...) {
            conc_undo_swap(m, b, i);
            put_back();
            throw;
        }
        conc_undo_swap(m, b, i);
        put_back();
        std::copy(W.picked, W.picked + kMaxPos, y.picked);
    }
}

// (each slot's rows of xn reach its draft head's on_final_hidden through the core: core/conc.cu)
void hy_conc_end(stbl_model *m, void *ctx, void *const *seqs, const ConcBatch &b) {}

void hy_conc_round(stbl_model *m, void *ctx, bool batched) {}

// stbl_close: the host objects (the device buffers are the ledger's).
void hy_conc_seq_free(void *seq) { delete (HySeq *)seq; }
void hy_conc_close(void *ctx) {
    if (!ctx) return;
    hy_of(((HyConc *)ctx)->m)->slots = false;  // (a failed open; at stbl_close the state goes next)
    delete (HyConc *)ctx;
}

const ConcOps kHyConcOps = {hy_conc_refuse, hy_conc_open, hy_conc_seq_own, hy_conc_seq_new, hy_conc_bytes, hy_conc_save, hy_conc_load,
                            hy_conc_begin, hy_conc_layer_input, hy_conc_mid, hy_conc_end, hy_conc_round, hy_conc_seq_free, hy_conc_close};
