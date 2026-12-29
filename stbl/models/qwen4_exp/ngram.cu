// Qwen3.8-Flash-Next's n-gram rows (the PLE layer's table, one RowTable per part): the rows of a forward's positions hashed on the
// host (ngram_hash.h) and read at its start, while the GPU runs the layers before the PLE layer; then the PLE update itself.
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

const QwLayer &qw_ple_layer(const QwState &s) { return s.layer[s.c.ple_layers[0]]; }

QwNgramHash qw_ng_hash(const QwState &s) {
    const QwLayer &y = qw_ple_layer(s);
    QwNgramHash e;
    e.mult = y.ng_mult.data(), e.vsz = y.ng_vsz.data(), e.off = y.ng_off.data();
    e.ngram = s.c.ngram, e.heads = s.c.ngram_heads, e.eos = s.c.eos;
    return e;
}

// One row to read: its part, its row in the part, where it is staged.
struct QwNgItem {
    const RowTable *t;
    uint64_t row;
    uint8_t *dst;
};

// The rows of history positions first .. first + n - 1 staged at stage [n][heads][ng_row].
std::vector<QwNgItem> qw_ng_items(const QwState &s, int64_t first, int n, uint8_t *stage) {
    const QwLayer &y = qw_ple_layer(s);
    const QwNgramHash e = qw_ng_hash(s);
    const int per = (s.c.ngram - 1) * s.c.ngram_heads;
    std::vector<QwNgItem> it;
    it.reserve((size_t)n * per);
    int64_t rows[64];
    for (int j = 0; j < n; j++) {
        e.rows(s.hist.data(), first + j, rows);
        for (int r = 0; r < per; r++) {
            const int64_t part = rows[r] / s.c.ngram_part_rows;
            it.push_back({&y.ng[part], (uint64_t)(rows[r] % s.c.ngram_part_rows), stage + ((size_t)j * per + r) * s.ng_row});
        }
    }
    return it;
}

// Reads items on a pool of threads; throws when a read fails.
void qw_ng_pool(const std::vector<QwNgItem> &items) {
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto work = [&] {
        for (size_t i; ok && (i = next++) < items.size();)
            if (!row_read(*items[i].t, items[i].row, items[i].dst)) ok = false;
    };
    run_pool(16, work);
    if (!ok) throw std::runtime_error("qwen4_exp: n-gram row read failed");
}

// STBL_QW_NG_EARLY: the rows of position ng_pre_pos + j (j = ng_pre_n, the next slot; first: j = 0, the forward to come starts at
// m->pos) with token tok, from the history before m->pos and the slots before j, queued on the ring into stage slot j, as qw_ng_read
// would stage them. The first slot of a round reaps what is still in flight (a forward that threw before its PLE layer).
void qw_ng_early(stbl_model *m, int64_t tok, bool first) {
    QwState &s = *qw_of(m);
    RowRing &rr = s.ng_ring;
    if (first) s.ng_pre_pos = -1, row_drop(rr), s.ng_pre_pos = m->pos, s.ng_pre_n = 0;
    const int j = s.ng_pre_n;
    if (s.ng_pre_pos != m->pos || j >= kMaxPos || m->pos < 2 || (int64_t)s.hist.size() < m->pos) return;
    s.ng_pre_tok[j] = tok;
    int64_t win[3];  // the tokens at positions p - 2, p - 1, p (p = m->pos + j >= 2: the hash reads no further back)
    for (int b = 0; b < 3; b++) win[b] = j - 2 + b >= 0 ? s.ng_pre_tok[j - 2 + b] : s.hist[m->pos + j - 2 + b];
    qw_ng_hash(s).rows(win, 2, s.ng_pre_rows[j]);
    const QwLayer &y = qw_ple_layer(s);
    const int per = (s.c.ngram - 1) * s.c.ngram_heads;
    unsigned tail = *rr.ur->sq_tail, queued = 0;
    for (int r = 0; r < per; r++) {
        const int64_t row = s.ng_pre_rows[j][r], part = row / s.c.ngram_part_rows;
        queued += row_queue(rr, y.ng[part], (uint64_t)(row % s.c.ngram_part_rows), s.ng_stage + ((size_t)j * per + r) * s.ng_row, 0,
                            (size_t)j * per + r, m->dio_align, tail);
    }
    row_submit(rr, tail, queued);
    s.ng_pre_n = j + 1;
}

// STBL_QW_NG_EARLY: of a forward of n positions from `first`, the leading ones whose rows the draft round has queued (slots of that
// forward with the same rows); any slot with other rows: 0 (qw_ng_read then reaps the slots' reads before it queues the stage again).
int qw_ng_pre(const QwState &s, int64_t first, int n) {
    if (!s.ng_early || !s.ng_ring.ur || s.ng_pre_pos != first) return 0;
    const int pre = std::min(n, s.ng_pre_n), per = (s.c.ngram - 1) * s.c.ngram_heads;
    const QwNgramHash e = qw_ng_hash(s);
    for (int j = 0; j < pre; j++) {
        int64_t rows[64];
        e.rows(s.hist.data(), first + j, rows);
        for (int r = 0; r < per; r++)
            if (rows[r] != s.ng_pre_rows[j][r]) return 0;
    }
    return pre;
}

// The last n history positions' rows into ng_stage: one io_uring batch (STBL_ENGRAM_URING, as Hy4-flash's Engram), reaped by
// qw_ng_wait; else on a pool of threads in the background. STBL_QW_NG_EARLY: the leading positions the draft round queued are left out.
// A leaf (QwState::lf_col, the forward's last position, not in the history): its rows from its path's last two tokens and its own,
// staged after the history's (a slot the draft round may have queued for a draft past the verified ones: those reads reaped first).
void qw_ng_read(stbl_model *m, int n) {
    QwState &s = *qw_of(m);
    if (s.ng_mem) return;  // the table in device memory: qw_ple gathers its rows (the BF16 checkpoint: no leaf, no early reads)
    const bool leaf = s.lf_col >= 0;
    const int nc = n - leaf;
    const int64_t first = (int64_t)s.hist.size() - nc;
    const int pre = qw_ng_pre(s, first, nc), per = (s.c.ngram - 1) * s.c.ngram_heads;
    const bool late = leaf && s.ng_pre_pos == first && s.ng_pre_n > nc;  // an early read in flight into the leaf's slot
    s.ng_pre_pos = -1;
    auto items = std::make_shared<std::vector<QwNgItem>>(qw_ng_items(s, first + pre, nc - pre, s.ng_stage + (size_t)pre * per * s.ng_row));
    if (leaf) {
        const QwLayer &y = qw_ple_layer(s);
        int64_t win[3] = {s.hist[first + s.lf_dep - 2], s.hist[first + s.lf_dep - 1], s.tokens[s.lf_col]}, rows[64];
        qw_ng_hash(s).rows(win, 2, rows);
        for (int r = 0; r < per; r++) {
            const int64_t part = rows[r] / s.c.ngram_part_rows;
            items->push_back({&y.ng[part], (uint64_t)(rows[r] % s.c.ngram_part_rows), s.ng_stage + ((size_t)nc * per + r) * s.ng_row});
        }
    }
    if (s.ng_ring.ur) {
        RowRing &rr = s.ng_ring;
        if (!pre) row_drop(rr);  // the last forward's reads (its PLE layer has reaped them unless it failed); with pre the round's, which the
                                 // PLE layer reaps with these
        else if (late) row_reap(rr, -1);  // (the round's, pre of them kept: one that failed fails this forward)
        unsigned tail = *rr.ur->sq_tail, queued = 0;
        for (size_t i = 0; i < items->size(); i++) {
            const QwNgItem &it = (*items)[i];
            queued += row_queue(rr, *it.t, it.row, it.dst, 0, (size_t)pre * per + i, m->dio_align, tail);
        }
        row_submit(rr, tail, queued);
        return;
    }
    if (s.ng_read.valid()) s.ng_read.wait();
    s.ng_read = std::async(std::launch::async, [items] { qw_ng_pool(*items); });
}

void qw_ng_wait(stbl_model *m) {
    QwState &s = *qw_of(m);
    if (s.ng_read.valid()) s.ng_read.get();  // rethrows a failed read
    else if (s.ng_ring.ur) row_reap(s.ng_ring, 0);
}

// The PLE update of n positions' streams X [n][hc dim] from their staged rows (pinned stage [n][heads][ng_row], copied to dev): the
// rows decoded into e [n][dim] (4-bit: NVFP4 with the table's weight_scale_2; BF16 as stored), key_proj and value_proj, and the
// gated, normed, convolved update (stbl_qw_ple).
// With the table in device memory (QwState::ng_mem) the rows are hashed and gathered on the GPU from the history's tokens instead
// (kernels_engram.cu): the same rows, the same BF16 values in e.
void qw_ple(stbl_model *m, const QwLayer &W, float *X, int n, int pos0, const uint8_t *stage, void *dev, float *e, float *key, float *val,
            QwRole role, void *ws, int lc, int lp) {
    QwState &s = *qw_of(m);
    const size_t D = m->c.dim, per = (size_t)(s.c.ngram - 1) * s.c.ngram_heads;
    if (s.ng_mem) {
        const int ctx = s.c.ngram - 1;
        std::vector<int64_t> win((size_t)n + ctx);
        for (int i = 0; i < n + ctx; i++) win[i] = pos0 - ctx + i < 0 ? KQ_NG_BEFORE : s.hist.at((size_t)(pos0 - ctx + i));
        stbl_qw_ng_gather(e, nullptr, s.ng_mem, s.c.ngram_hd, &s.ng_hash, win.data(), n, m->st);
    } else {
        CK(cudaMemcpyAsync(dev, stage, n * per * s.ng_row, cudaMemcpyHostToDevice, m->st));
        if (s.kind == QwKind::kNvfp4) stbl_qw_ngram_nvfp4(e, (const uint8_t *)dev, W.ng_scale2, n, m->st);
        else stbl_qw_ngram_bf16(e, (const uint16_t *)dev, n, (int)D, m->st);
    }
    qw_lin(m, W.key, key, e, D, n, role, ws);
    qw_lin(m, W.value, val, e, D, n, role, ws);
    stbl_qw_ple(X, key, val, W.norm_key, W.norm_query, W.norm_conv, W.ple_conv, W.ple_ring, s.c.ple_ring, pos0, n, 1, (int)D, s.round->ple, m->st,
                lc, lp);
}

// This model's entries of the ops layer's hooks (the router's softmax on its stream, the BF16 output head) off again, leaving any
// other model's; then the n-gram reads waited for.
QwState::~QwState() {
    try {
        qw_env_restore(*this);  // a load that threw before LoadStep::kLookahead
        for (const std::string &k : env_keep) unsetenv(k.c_str());  // the draft rule's defaults (load.cu qw_rule_defaults)
        if (hook_head) stbl_hb_close(hook_head);
        if (hook_rs) stbl_router_softmax_set(hook_st, 0, 0);  // 0: off (E is not read)
        if (hook_sp) stbl_router_softmax_set(hook_sp, 0, 0);
        if (ng_read.valid()) ng_read.wait();
        if (ng_ring.ur) {
            row_reap(ng_ring, -1);
            ::close(ng_ring.ur->fd);  // (its mappings go at stbl_close: core/close_ledger.h; the ring with the last of them)
        }
        if (ng_mem) cudaFree(ng_mem);
    } catch (...) {
    }
}
