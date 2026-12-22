// Concurrency (stbl.h stbl_conc_*): sequence slots that share the weights and the expert cache, and a verify forward that holds several
// sequences' positions. Slot 0 is the load's own buffers; stbl_conc_open allocates the others (each its own context length, at most the
// load's). Binding a slot makes it the engine's sequence: its fields go into the live ones the single-sequence path reads (pointers and a
// few numbers: nothing is copied on the device), so every other entry point (stbl_prefill, stbl_draft_auto, stbl_step_n, stbl_rollback,
// stbl_reset, stbl_state_save / _load, stbl_pos) acts on it.
// A batched forward (conc_forward) lays the sequences' positions side by side in its columns (kMaxPos at most). The steps that are the
// same function of each column (the embedding, the front halves' graph segments, the routers, the shared and routed experts and their
// sums, the back halves, the final mixer, the output head) run once over every column: each column's output is what a forward of that
// sequence alone gives it, as a forward of n positions gives each what a forward of one gives (the multi-column kernels compute every
// column in the same arithmetic whatever the other columns hold and however many there are). The steps that depend on the sequence (its
// state, its positions) run per sequence through the model's ConcOps (core/conc_types.h), each the call the single-sequence forward makes.
// So every sequence's logits are bit for bit those of its own forward, whoever shares the batch.
// Not a compile unit: stbl/model.cu includes it last (after the models' STBL_PART_CONC), at file scope.

namespace {
const ConcEntry kConc[] = {
#define STBL_MODEL_PART STBL_PART_CONC_TABLE
#include "../build/models.gen.cuh"
    {nullptr, nullptr}};

// A slot's core fields (stbl_model's per sequence) and its model part.
struct ConcSeq {
    int pos = 0, ctx = 0, batch_pos0 = 0, batch_n = 0, rec_pend = 0, rec_par = 0, ext_nv = 0, draft_vocab = 0;
    bool round_open = false, ext_next = false;
    std::chrono::steady_clock::time_point round_t0;
    double fit_a = 0, fit_s = 0;
    int *ids = nullptr;
    float *top2 = nullptr;
    std::unique_ptr<double[]> rule;  // spec.cu rule_save's words
    bool seq_bad = false;            // stbl_model::seq_bad: a forward of it failed past its input checks
    void *rs = nullptr;
    // its rollback log (stbl_model::undo / undo_mem / undo_used: a recipe that logs overwrites, core/engine_multipos.cu undo_save):
    // a buffer of undo_cap floats per slot (slot 0's the load's)
    std::vector<stbl_model::UndoRec> undo;
    float *undo_mem = nullptr;
    size_t undo_used = 0;
};

// A slot's rows of the last batched forward it was in (stbl_conc_top1 / _logit_at / _sample_gpu read them): that forward's number,
// the slot's first column, its column count, its position before it.
struct ConcRowsAt {
    uint64_t batch = 0;
    int col = 0, n = 0, pos0 = 0;
};
}  // namespace

struct stbl_conc {
    stbl_model *m = nullptr;
    const ConcOps *ops = nullptr;
    void *ctx = nullptr;
    std::unique_ptr<ConcSeq[]> seq;
    int nseq = 0, cur = 0;
    size_t words = 0;
    // the last batched forward (conc_forward): its number, the screened-forward count after it, whether its head is the full one (every
    // column's full logits in m->logits) and each column's top logit (the screen's, else the full row's maximum)
    std::unique_ptr<ConcRowsAt[]> rows;
    uint64_t batch = 0, batch_fwd = 0;
    int batch_full = 1;
    float top1[kMaxPos] = {};
    stbl_conc *next = nullptr;  // the model's next handle (stbl_model::concs)
};

namespace {

// The live fields into slot k / slot k's into the live fields (then the state list follows the new buffers: sessions save and load them).
void conc_save(stbl_conc &C, int k) {
    stbl_model *m = C.m;
    ConcSeq &q = C.seq[k];
    q.undo.swap(m->undo), m->undo.clear();  // (the live log empty while no slot is loaded)
    q.undo_mem = m->undo_mem, q.undo_used = m->undo_used;
    q.pos = m->pos, q.ctx = m->ctx, q.batch_pos0 = m->batch_pos0, q.batch_n = m->batch_n, q.rec_pend = m->rec_pend, q.rec_par = m->rec_par;
    q.ext_nv = m->ext_nv, q.draft_vocab = m->draft_vocab, q.round_open = m->round_open, q.ext_next = m->ext_next;
    q.round_t0 = m->round_t0, q.fit_a = m->fit_a, q.fit_s = m->fit_s, q.ids = m->dh.ids, q.top2 = m->dh.top2, q.seq_bad = m->seq_bad;
    rule_save(m, q.rule.get());
    C.ops->save(m, q.rs);
}

void conc_load(stbl_conc &C, int k, bool list = true) {
    stbl_model *m = C.m;
    ConcSeq &q = C.seq[k];
    m->seq_epoch++;  // cluster support: another slot's sequence
    m->undo.swap(q.undo), q.undo.clear();
    m->undo_mem = q.undo_mem, m->undo_used = q.undo_used;
    m->pos = q.pos, m->ctx = q.ctx, m->batch_pos0 = q.batch_pos0, m->batch_n = q.batch_n, m->rec_pend = q.rec_pend, m->rec_par = q.rec_par;
    m->ext_nv = q.ext_nv, m->draft_vocab = q.draft_vocab, m->round_open = q.round_open, m->ext_next = q.ext_next;
    m->round_t0 = q.round_t0, m->fit_a = q.fit_a, m->fit_s = q.fit_s, m->dh.ids = q.ids, m->dh.top2 = q.top2, m->seq_bad = q.seq_bad;
    m->top1_n = -1;
    rule_load(m, q.rule.get());
    C.ops->load(m, q.rs);
    if (list) state_build(m);  // (a batched forward's own loads skip it: nothing there reads the list)
}

void conc_bind(stbl_conc &C, int k) {
    if (k < 0 || k >= C.nseq) throw std::runtime_error("stbl_conc: no slot " + std::to_string(k));
    if (k == C.cur) return;
    conc_save(C, C.cur);
    conc_load(C, k);
    if (C.m->lwp) C.m->lwp->hand_end = -1;  // (a prompt fed in pieces does not go on across it: core/prefill_pass.cu pf_hand_begin)
    C.cur = k;
}

// MemAvailable in bytes (0: unknown).
size_t conc_mem_available() {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, "MemAvailable:", 13)) kb = strtoull(line + 13, nullptr, 10);
    fclose(f);
    return kb * 1024;
}

// A handle and its host objects (the slots' and the model part's; their device buffers stay the ledger's).
void conc_free(stbl_conc *c) {
    for (int k = 0; k < c->nseq; k++)
        if (c->seq[k].rs) c->ops->seq_free(c->seq[k].rs);
    c->ops->close(c->ctx);
    delete c;
}

// stbl_close (core/engine_api.cu): every handle stbl_conc_open made on m, before m goes.
void conc_free_all(stbl_model *m) {
    for (stbl_conc *c = (stbl_conc *)m->concs, *n; c; c = n) {
        n = c->next;
        conc_free(c);
    }
    m->concs = nullptr, m->concs_free = nullptr;
}

// conc_open's slots: the model part's scratch, slot 0 the load's own sequence, the others new and empty.
void conc_slots(stbl_conc &C, int ctx_each) {
    stbl_model *m = C.m;
    const ConcOps *ops = C.ops;
    const int seqs = C.nseq;
    C.ctx = ops->open(m);
    C.seq[0].rs = ops->seq_own(m);
    conc_save(C, 0);
    // a new slot starts as after stbl_reset: the rule's priors (taken here and put back), the draft head with nothing pending
    std::unique_ptr<double[]> prior(new double[std::max<size_t>(C.words, 1)]);
    rule_reset(m);
    rule_save(m, prior.get());
    rule_load(m, C.seq[0].rule.get());
    for (int k = 1; k < seqs; k++) {
        ConcSeq &q = C.seq[k];
        q.ctx = ctx_each;
        q.rs = ops->seq_new(m, ctx_each);
        CK(cudaMalloc(&q.ids, kMaxPos * sizeof(int)));
        q.top2 = dalloc(2 * kMaxPos);
        if (m->undo_cap) q.undo_mem = dalloc(m->undo_cap);
        CK(cudaMemset(q.ids, 0, kMaxPos * sizeof(int)));
        std::copy(prior.get(), prior.get() + C.words, q.rule.get());
    }
}

stbl_conc *conc_open(stbl_model *m, int seqs, int ctx_each) {
    const ConcOps *ops = nullptr;
    for (const ConcEntry *e = kConc; e->model_type; e++)
        if (!strcmp(e->model_type, m->recipe->name())) ops = e->ops;
    if (!ops) throw std::runtime_error(std::string("stbl_conc: ") + m->recipe->name() + " has no batched forward (its directory gives no ConcOps)");
    if (seqs < 2 || seqs > 64) throw std::runtime_error("stbl_conc: 2 .. 64 slots");
    if (ctx_each <= 0) ctx_each = m->ctx;
    if (ctx_each > m->ctx) throw std::runtime_error("stbl_conc: a slot's context is at most the load's (" + std::to_string(m->ctx) + ")");
    if (m->timing || m->dump || m->dump_attn || m->dump_routes || m->dump_moe || m->hd_main || m->costlog || m->spec || m->trace)
        throw std::runtime_error("stbl_conc: not with STBL_TIMING, the dumps, STBL_HEAD_DUMP, STBL_COSTLOG, STBL_SPEC_LOG / _CHECK or STBL_TRACE");
    if (const char *why = ops->refuse(m)) throw std::runtime_error(why);
    const size_t need = (size_t)(seqs - 1) * (ops->seq_bytes(m, ctx_each) + 2 * kMaxPos * 4 * 2), avail = conc_mem_available();
    if (avail && need + ((size_t)1 << 30) > avail)
        throw std::runtime_error("stbl_conc: " + std::to_string(seqs - 1) + " slots of " + std::to_string(ctx_each) + " positions need " +
                                 std::to_string(need >> 20) + " MiB and 1 GiB to spare; MemAvailable is " + std::to_string(avail >> 20) + " MiB");
    auto C = std::make_unique<stbl_conc>();
    C->m = m, C->ops = ops, C->nseq = seqs, C->cur = 0, C->words = rule_words(m);
    C->seq.reset(new ConcSeq[seqs]);
    C->rows.reset(new ConcRowsAt[seqs]);
    for (int k = 0; k < seqs; k++) C->seq[k].rule.reset(new double[std::max<size_t>(C->words, 1)]);
    try {
        conc_slots(*C, ctx_each);
    } catch (...) {  // the load's own sequence back in place, then the host objects made so far (their device buffers: the ledger's)
        if (C->seq[0].rs) conc_load(*C, 0);
        conc_free(C.release());
        throw;
    }
    C->next = (stbl_conc *)m->concs;
    m->concs = C.get(), m->concs_free = conc_free_all;
    fprintf(stderr, "stbl: STBL_CONC: %d sequence slots (slot 0 the load's, %d positions; %d more of %d positions, %.2f GB)\n", seqs, m->ctx,
            seqs - 1, ctx_each, need / 1e9);
    return C.release();
}

void conc_undo_swap(stbl_model *m, const ConcBatch &b, int i) {
    ConcSeq &q = *(ConcSeq *)b.core[i];
    m->undo.swap(q.undo);
    std::swap(m->undo_mem, q.undo_mem), std::swap(m->undo_used, q.undo_used);
}

// A batched forward's front half of layer il (core/engine_graph.cu block_front with the recipe's part 1 per sequence).
void conc_block_front(stbl_conc &C, int il, void *const *rs, const ConcBatch &b) {
    stbl_model *m = C.m;
    Recipe &r = *m->recipe;
    const int N = b.N;
    const bool moe_layer = m->L[il].kind == LayerKind::kMoE;
    graph_part(m, gkey(m, il, N, 0), [&] { r.front(m, il, N, 0); });
    C.ops->mid(m, il, C.ctx, rs, b);
    m->lens_now[il & 1] = moe_layer && r.lookahead(m) && m->ahead > 0 && il + 1 < m->c.layers;
    graph_part(m, gkey(m, il, N, 1), [&] {
        r.front(m, il, N, 2);
        if (moe_layer) moe_front(m, il, m->xn, N, m->res);
        else r.dense_ffn(m, il, m->xn, N);
    });
    r.front_end(m, il, N);
}

// The batched verify forward (core/engine_forward.cu forward, its position-dependent steps per sequence): every slot of b saved; on
// return each slot is as after its own stbl_step_n of its tokens (next[col + j] the greedy token after its position pos + j), the slot
// bound before bound again.
void conc_forward(stbl_conc &C, ConcBatch &b, float *logits_out, int *next) {
    stbl_model *m = C.m;
    const Cfg &c = m->c;
    Recipe &r = *m->recipe;
    const int bound = C.cur, N = b.N;
    conc_save(C, C.cur);
    void *rs[kMaxPos];
    C.cur = -1;     // the live fields hold no slot until the end
    int live = -1;  // a slot loaded below, until it is saved again
    bool touched = false;  // the slots' state written from the forward's start on: a failure then leaves each half written
    // no stall-time guess in a batched forward (core/moe_guess.cu: its front half writes and puts back the bound slot's state list, not
    // the members'); a slot's own forwards keep it
    const int spec_pf = m->spec_pf;
    m->spec_pf = 0;
    try {
        // each slot's pending kept positions into its draft head (its draft round did it: then nothing), its batch
        for (int i = 0; i < b.R; i++) {
            conc_load(C, b.seq[i], false);
            live = b.seq[i];
            if (m->drafter) m->drafter->flush(m);
            m->batch_pos0 = m->pos, m->batch_n = b.n[i];
            m->undo.clear(), m->undo_used = 0;  // (a forward's start: core/engine_forward.cu)
            conc_save(C, b.seq[i]);
            live = -1;
            const ConcSeq &q = C.seq[b.seq[i]];
            b.pos[i] = q.pos, b.rec_par[i] = q.rec_par, b.rec_pend[i] = q.rec_pend, rs[i] = q.rs, b.core[i] = &C.seq[b.seq[i]];
            if (b.pos[i] < 1 || b.pos[i] + b.n[i] > q.ctx)
                throw std::runtime_error("stbl_conc_step: slot " + std::to_string(b.seq[i]) + " at position " + std::to_string(b.pos[i]) +
                                         " with " + std::to_string(b.n[i]) + " positions (a slot is prefilled first; its context " +
                                         std::to_string(q.ctx) + ")");
        }
        r.quiesce(m);
        m->pos = b.pos[0];
        m->batch_pos0 = b.pos[0], m->batch_n = N;  // the forward's width (a recipe's per-forward counts read it: STBL_QW_X_SCHED's pairs)
        trace_ev(m, 'F', N, m->pos);
        touched = true;
        C.ops->begin(m, C.ctx, rs, b);
        m->graph_now = m->graphs && !m->timing && !m->dump_attn;
        m->fuse_xq = (m->fuse & 2) && c.dim % 256 == 0;
        if (m->graph_now) CU(cuStreamWriteValue32((CUstream)m->st, m->d_pos, (uint32_t)m->pos, CU_STREAM_WRITE_VALUE_DEFAULT));
        auto run_front = [&](int il) {
            C.ops->layer_input(m, il, C.ctx, rs, b);
            conc_block_front(C, il, rs, b);
        };
        run_front(0);
        r.begin_late(m, N);
        for (int il = 0; il < c.layers; il++) {
            block_back(m, il, N);
            if (il + 1 < c.layers) run_front(il + 1);
        }
        m->graph_now = false;
        m->fuse_xq = false;
        if (!m->undo.empty())  // (each sequence's records go to its own log: conc_undo_swap)
            throw std::runtime_error("stbl_conc_step: the recipe logged overwrites outside its sequences' rollback logs");
        r.final_hidden(m, N);
        C.ops->end(m, C.ctx, rs, b);
        // the output head (forward's): screened unless logits are asked for, the full head where a position has too many candidates
        const bool screen = m->head_screen == 2 || (m->head_screen == 1 && !logits_out);
        int hs[kMaxPos][4];
        bool full = !screen;
        if (screen) {
            if (m->head6) stbl_gemv_mx6_n(m->logits, m->head6, m->xn, (size_t)c.dim, c.vocab, c.dim, N, m->st);
            else stbl_gemv_fp8w_n(m->logits, m->head8, m->head8_s, m->xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, N, m->st);
            stbl_head_screen(m->hs_dev, m->logits, m->hs_c, m->head, m->xn, c.vocab, c.dim, N, kScreenCap, m->hs_scr, m->st);
            CK(cudaMemcpyAsync(hs, m->hs_dev, sizeof(int) * 4 * N, cudaMemcpyDeviceToHost, m->st));
            CK(cudaStreamSynchronize(m->st));
            for (int j = 0; j < N; j++) {
                m->hs_counts.push_back(hs[j][1]);
                if (hs[j][1] < 1 || hs[j][1] > kScreenCap) full = true;
            }
            if (full) m->hs_fallback++;
            m->hs_fwd++;
            if (m->head_screen == 2) full = true;
        }
        std::vector<float> lg;
        if (full) {
            stbl_gemv_bf16_n(m->logits, m->head, m->xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, N, m->st);
            lg = to_host(m, m->logits, N * c.vocab);
        } else {
            CK(cudaStreamSynchronize(m->st));
        }
        if (logits_out) memcpy(logits_out, lg.data(), lg.size() * 4);
        for (int j = 0; j < N; j++) {
            if (!full) {
                next[j] = hs[j][0];
                continue;
            }
            const float *row = lg.data() + (size_t)j * c.vocab;
            next[j] = (int)(std::max_element(row, row + c.vocab) - row);
            if (screen && m->head_screen == 2 && hs[j][1] >= 1 && hs[j][1] <= kScreenCap && (hs[j][0] != next[j] || memcmp(&row[next[j]], &hs[j][2], 4)))
                m->hs_bad++;
        }
        // what each slot's readers after the forward take (stbl_conc_top1 / _logit_at / _sample_gpu): its columns of this forward
        C.batch++, C.batch_fwd = m->hs_fwd, C.batch_full = full ? 1 : 0;
        for (int j = 0; j < N; j++) {
            if (!full) memcpy(&C.top1[j], &hs[j][2], 4);
            else C.top1[j] = lg[(size_t)j * c.vocab + next[j]];  // the full row's maximum (the screen's top value, bit for bit)
        }
        for (int i = 0; i < b.R; i++) C.rows[b.seq[i]] = ConcRowsAt{C.batch, b.col[i], b.n[i], b.pos[i]};
        // each slot after its own forward: the draft head's note of its positions, the position, the records
        for (int i = 0; i < b.R; i++) {
            conc_load(C, b.seq[i], false);
            live = b.seq[i];
            if (m->drafter) {  // its columns of xn where the hook reads its forward's (core/drafter.h); xn's own pointer back after
                float *const xn = m->xn;
                m->xn = xn + (size_t)b.col[i] * c.dim;
                try {
                    m->drafter->on_final_hidden(m, b.n[i]);
                } catch (...) {
                    m->xn = xn;
                    throw;
                }
                m->xn = xn;
            }
            m->pos += b.n[i];
            if (m->state.recurrent) m->rec_par ^= 1, m->rec_pend = b.n[i];
            conc_save(C, b.seq[i]);
            live = -1;
        }
    } catch (...) {
        m->graph_now = false, m->fuse_xq = false;
        m->spec_pf = spec_pf;
        if (live >= 0) conc_save(C, live);
        if (touched)
            for (int i = 0; i < b.R; i++) C.seq[b.seq[i]].seq_bad = true;
        conc_load(C, bound);
        C.cur = bound;
        throw;
    }
    m->spec_pf = spec_pf;
    conc_load(C, bound);
    C.cur = bound;
}

}  // namespace
