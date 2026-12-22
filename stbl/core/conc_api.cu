// Concurrency's C entry points (stbl.h, core/conc.cu). Not a compile unit: stbl/model.cu includes it last, inside extern "C".

stbl_conc *stbl_conc_open(stbl_model *m, int seqs, int ctx_each) {
    try {
        return conc_open(m, seqs, ctx_each);
    } catch (const std::exception &e) {
        m->err = e.what();
        return nullptr;
    }
}

int stbl_conc_bind(stbl_conc *c, int seq) {
    try {
        conc_bind(*c, seq);
        return 0;
    } catch (const std::exception &e) {
        c->m->err = e.what();
        return -1;
    }
}

int stbl_conc_bound(const stbl_conc *c) { return c->cur; }

int stbl_conc_slots(const stbl_conc *c) { return c->nseq; }

int stbl_conc_seq_ctx(const stbl_conc *c, int seq) { return seq >= 0 && seq < c->nseq ? (seq == c->cur ? c->m->ctx : c->seq[seq].ctx) : -1; }

int stbl_conc_seq_pos(const stbl_conc *c, int seq) { return seq >= 0 && seq < c->nseq ? (seq == c->cur ? c->m->pos : c->seq[seq].pos) : -1; }

// A batched round's draft for slot seq: stbl_draft_auto with at most cap drafts, no leaf (core/leaf.h keeps one round's state, and several
// drafts precede the batched forward) and the model's per-round reads off (ConcOps::round). cap 0: none (its pending positions flushed).
int stbl_conc_draft(stbl_conc *c, int seq, int token, int cap, int *ids, float *conf, const double *verify_s, double draft_s) {
    stbl_model *m = c->m;
    StblLeaf *leaf = nullptr;
    try {
        conc_bind(*c, seq);
        if (!m->drafter) throw std::runtime_error("no draft head loaded (STBL_DSPARK)");
        leaf = m->leaf;
        m->leaf = nullptr;
        c->ops->round(m, c->ctx, true);
        int r = 0;
        if (cap < 1) {
            reads_call(m, [&] { m->drafter->flush(m); });
        } else {
            if (!verify_s) throw std::runtime_error("no verify table: give the one stbl_verify_table returns");
            const DraftRule rule{verify_s, draft_s};
            const int X = m->drafter->cal.ext;
            const int n = m->draft_ext && m->ext_next && m->pos + X <= m->ctx ? X : m->drafter->block();
            r = reads_call(m, [&] { return draft(m, token, ids, conf, &rule, std::min(n, cap)); });
        }
        m->leaf = leaf;
        c->ops->round(m, c->ctx, false);
        return r;
    } catch (const std::exception &e) {
        if (leaf) m->leaf = leaf;
        c->ops->round(m, c->ctx, false);
        m->err = e.what();
        return -1;
    }
}

// The batched verify forward: R distinct slots seqs[i], ns[i] positions each from its position, tokens concatenated (N = sum ns <=
// kMaxPos); next[N] the greedy token after each position; logits [N][vocab] when not null. Each slot is then as after its own
// stbl_step_n; the bound slot stays bound. Returns 0, or -1.
int stbl_conc_step(stbl_conc *c, int R, const int *seqs, const int *ns, const int *tokens, float *logits, int *next) {
    stbl_model *m = c->m;
    try {
        if (R < 1 || R > kMaxPos) throw std::runtime_error("stbl_conc_step: 1 .. 8 slots");
        ConcBatch b;
        b.R = R, b.tokens = tokens;
        for (int i = 0; i < R; i++) {
            if (seqs[i] < 0 || seqs[i] >= c->nseq) throw std::runtime_error("stbl_conc_step: no slot " + std::to_string(seqs[i]));
            for (int k = 0; k < i; k++)
                if (seqs[k] == seqs[i]) throw std::runtime_error("stbl_conc_step: slot " + std::to_string(seqs[i]) + " twice");
            if (ns[i] < 1) throw std::runtime_error("stbl_conc_step: a slot with no position");
            b.seq[i] = seqs[i], b.n[i] = ns[i], b.col[i] = b.N, b.N += ns[i];
            if (b.N > kMaxPos) throw std::runtime_error("stbl_conc_step: more than 8 positions in all");
        }
        for (int j = 0; j < b.N; j++)
            if (tokens[j] < 0 || tokens[j] >= m->c.vocab) throw std::runtime_error("token out of range");
        if (m->mg) mg_poll(m);
        for (int i = 0; i < R; i++)
            if ((seqs[i] == c->cur ? m->seq_bad : c->seq[seqs[i]].seq_bad) && m->seq_guard)
                throw std::runtime_error("stbl_conc_step: slot " + std::to_string(seqs[i]) +
                                         " was left half written by a forward that failed: stbl_reset or a state load first");
        reads_call(m, [&] { conc_forward(*c, b, logits, next); });
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

// Slot seq's rows of the last batched forward (core/conc_rows.h), valid right after it (nothing run since but other slots' readers of
// the same forward, and the slot not rolled back yet); false when the head is not on the device (STBL_HEAD_ROWS). Throws.
static bool conc_rows_of(stbl_conc *c, int seq, StblCRows *r) {
    stbl_model *m = c->m;
    if (seq < 0 || seq >= c->nseq) throw std::runtime_error("stbl_conc: no slot " + std::to_string(seq));
    const ConcRowsAt &w = c->rows[seq];
    const int pos = seq == c->cur ? m->pos : c->seq[seq].pos;
    if (!w.batch || w.batch != c->batch || c->batch_fwd != m->hs_fwd || pos != w.pos0 + w.n)
        throw std::runtime_error("stbl_conc: slot " + std::to_string(seq) + " is not right after a batched forward it was in");
    if (!m->head || stbl_hr_owns(m->head) || stbl_hb_order(m->head)) return false;  // a head of order 1: core/conc_rows.cu's rows are not its own
    const Cfg &cf = m->c;
    *r = StblCRows{};
    r->model = m, r->fwd = (1ull << 63) | (c->batch << 8) | (uint64_t)seq;  // its own key: a full head computed for these rows marks them alone
    r->logits = m->logits + (size_t)w.col * cf.vocab, r->cb = m->hs_c, r->head = m->head, r->x = m->xn + (size_t)w.col * cf.dim;
    r->out4 = m->hs_dev, r->scr = m->hs_scr, r->V = cf.vocab, r->dim = cf.dim, r->n = w.n, r->maxpos = kMaxPos, r->cap = kScreenCap;
    r->full = c->batch_full || !m->hs_c, r->hb = stbl_hb_owns(m->head) != 0, r->st = m->st;
    return true;
}

// Slot seq's top logits of the last batched forward (as stbl_top1 after its own forward); its column count, or -1 (stbl_error).
int stbl_conc_top1(stbl_conc *c, int seq, float *out) {
    try {
        StblCRows r;
        conc_rows_of(c, seq, &r);
        const ConcRowsAt &w = c->rows[seq];
        std::copy(c->top1 + w.col, c->top1 + w.col + w.n, out);
        return w.n;
    } catch (const std::exception &e) {
        c->m->err = e.what();
        return -1;
    }
}

// stbl_logit_at on slot seq's rows of the last batched forward. 0, or -1 (stbl_error).
int stbl_conc_logit_at(stbl_conc *c, int seq, int count, const int *rows, const int *tokens, float *out) {
    try {
        StblCRows r;
        if (!conc_rows_of(c, seq, &r) || !r.scr) throw std::runtime_error("stbl_conc_logit_at: the head is not screened (STBL_HEAD_SCREEN=1)");
        stbl_crows_logit_at(&r, count, rows, tokens, out);
        return 0;
    } catch (const std::exception &e) {
        c->m->err = e.what();
        return -1;
    }
}

// stbl_sample_gpu on slot seq's n rows of the last batched forward (n its column count). n = 0: the cap, or -2 when the model cannot.
// 0, -1 (stbl_error), -2.
int stbl_conc_sample_gpu(stbl_conc *c, int seq, int n, const int64_t *pos, uint64_t seed, uint64_t choice, double T, int top_k, int *cnt,
                         int *tok, float *y, double *u, int *info) {
    stbl_model *m = c->m;
    try {
        if (!m->head || !m->c.vocab || stbl_hr_owns(m->head) || stbl_hb_order(m->head)) return -2;
        if (n == 0) return kScreenCap;
        StblCRows r;
        if (!conc_rows_of(c, seq, &r)) return -2;
        if (n != r.n) throw std::runtime_error("stbl_conc_sample_gpu: " + std::to_string(n) + " rows, the slot had " + std::to_string(r.n));
        return stbl_crows_sample(&r, pos, seed, choice, T, top_k, cnt, tok, y, u, info);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

// A batched round's rollback for slot seq (stbl_rollback, the leaf left out as in stbl_conc_draft).
int stbl_conc_rollback(stbl_conc *c, int seq, int keep) {
    stbl_model *m = c->m;
    try {
        conc_bind(*c, seq);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
    StblLeaf *leaf = m->leaf;
    m->leaf = nullptr;
    const int r = stbl_rollback(m, keep);
    m->leaf = leaf;
    return r;
}
