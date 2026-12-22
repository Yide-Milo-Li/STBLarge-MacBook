// split_engine.py: stbl/session.cuh lines 12-150, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/session.cuh (included by stbl/model.cu) includes it in the original order, inside the anonymous namespace.

constexpr int64_t kStateMagic = 0x32534553'4c425453;   // "STBLSES2": the state list's format (S6 of the generic-engine migration)
constexpr int64_t kStateMagic1 = 0x31534553'4c425453;  // "STBLSES1": the format before it (refused: the caller prefills again)
// int64 header words: magic, version (3; 2 is still loaded), position, the state list's hash (state_hash), the model_type (16
// bytes, zero padded), the list's entries, whether the next draft takes the long block (STBL_DRAFT_EXT; the last word).
// Version 3 ends with the draft rule's learning (spec.cu rule_save): an int64 word count, then that many doubles. A version-2
// state has none: its load starts the rule from the priors, as stbl_reset does.
constexpr int kStateHdr = 8;
constexpr int64_t kStateVer = 3;

struct StateBlk {
    float *p;
    size_t n;  // floats
};

// The state list's buffers at position pos (core/state_list.h): whole, or an append-only one's rows up to pos.
std::vector<StateBlk> state_blocks(stbl_model *m, int64_t pos) {
    std::vector<StateBlk> b;
    for (const StateEntry &e : m->state.e) {
        const size_t rows = e.kind == StateKind::kAppend ? (size_t)((pos + e.per - 1) / e.per) : (size_t)e.rows;
        b.push_back({e.p, rows * e.row});
    }
    return b;
}

// FNV-1a of what a saved state's layout depends on: the model type, its vocabulary and expert counts, every entry's kind,
// layer, row floats and (but for appended rows, which follow the context) rows and positions per row, and whether there are
// host words. A state loads only into an engine whose list hashes the same.
uint64_t state_hash(const stbl_model *m) {
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; i++) h = (h ^ (v >> (8 * i) & 0xff)) * 0x100000001b3ull;
    };
    for (const char *t = m->recipe->name(); *t; t++) mix((uint8_t)*t);
    mix((uint64_t)m->c.vocab), mix((uint64_t)m->c.experts), mix(m->state.hist != nullptr);
    for (const StateEntry &e : m->state.e) {
        mix((uint64_t)e.kind), mix((uint64_t)e.layer), mix(e.row);
        if (e.kind != StateKind::kAppend) mix((uint64_t)e.rows);
        mix((uint64_t)e.per);
    }
    return h;
}

void state_header(stbl_model *m, int64_t pos, int64_t *h, int64_t ver = kStateVer) {
    int64_t type[2] = {};
    strncpy((char *)type, m->recipe->name(), sizeof type);
    const int64_t v[kStateHdr] = {kStateMagic, ver, pos, (int64_t)state_hash(m), type[0], type[1], (int64_t)m->state.e.size(),
                                  m->ext_next ? 1 : 0};
    std::copy(v, v + kStateHdr, h);
}

size_t state_size(stbl_model *m, int64_t pos, int64_t ver = kStateVer) {
    size_t n = kStateHdr * 8 + (m->state.hist ? (size_t)pos * 8 : 0);
    for (const StateBlk &b : state_blocks(m, pos)) n += b.n * 4;
    if (ver >= 3) n += 8 + rule_words(m) * 8;
    return n;
}

// Zeroes in a saved copy (o: its first block) the rows this sequence never wrote: the buffers are not cleared between sequences, so
// they hold an earlier one's. Only the host copy changes, and the main model reads none of these rows:
//   a ring's or a slot's from pos on while pos is below its rows (readers stop at position 0; a slot group is read once it is whole);
//   an appended row of `per` positions that pos has not completed (read once complete, and written whole then);
//   a recurrent state at position 0 (the recipe zeroes it when position 0 begins);
//   the draft head's at the position it has yet to write (Drafter::unwritten), and the group that position completes (past a ring's
//   first round its row holds this sequence's own older position). A draft head that does not save what it needs to write them
//   later drafts from them after a load: from zeros, not from another sequence.
void state_clear(const stbl_model *m, float *o) {
    const int64_t pos = m->pos, u = m->drafter ? m->drafter->unwritten() : -1;
    for (const StateEntry &e : m->state.e) {
        const bool app = e.kind == StateKind::kAppend;
        const int64_t rows = app ? (pos + e.per - 1) / e.per : e.rows;
        const int64_t own = e.kind == StateKind::kRecurrent && pos > 0 ? rows : std::min(pos / e.per, rows);
        std::fill(o + (size_t)own * e.row, o + (size_t)rows * e.row, 0.f);
        if (u >= 0 && u / e.per < rows && e.layer >= m->c.layers && (app || e.kind == StateKind::kRing))
            std::fill_n(o + (size_t)(u / e.per) * e.row, e.row, 0.f);
        o += (size_t)rows * e.row;
    }
}

size_t state_save(stbl_model *m, void *dst, size_t cap) {
    if (m->drafter) m->drafter->flush(m);  // the last forward's kept positions (the next forward would write the same)
    if (m->state.recurrent && m->rec_pend > 0) {  // kRecurrent: the kept positions folded into the committed state first
        m->recipe->state_fold(m);
        m->rec_pend = 0;
    }
    const size_t need = state_size(m, m->pos);
    if (cap < need) throw std::runtime_error("state buffer too small");
    uint8_t *o = (uint8_t *)dst;
    // One write per 4 KiB page first: pages of a fresh buffer that the copy engine faults in itself cost about 10 us each
    // (a 30 MiB state 0.26 s, 157 MiB 1.2 s); faulted in here, 0.1 ms per 4 MiB and the copies run at full speed.
    for (size_t i = 0; i < need; i += 4096) o[i] = 0;
    state_header(m, m->pos, (int64_t *)o);
    o += kStateHdr * 8;
    if (const std::vector<int64_t> *hs = m->state.hist) {  // the host words (DeepSeek: the Engram history)
        if ((int64_t)hs->size() != m->pos) throw std::runtime_error("history out of step");
        memcpy(o, hs->data(), (size_t)m->pos * 8);
        o += (size_t)m->pos * 8;
    }
    float *const blocks = (float *)o;
    for (const StateBlk &b : state_blocks(m, m->pos)) {
        CK(cudaMemcpyAsync(o, b.p, b.n * 4, cudaMemcpyDeviceToHost, m->st));
        o += b.n * 4;
    }
    const int64_t nw = (int64_t)rule_words(m);  // the draft rule's learning (version 3)
    memcpy(o, &nw, 8);
    std::vector<double> w(nw);
    rule_save(m, w.data());
    memcpy(o + 8, w.data(), (size_t)nw * 8);
    CK(cudaStreamSynchronize(m->st));
    state_clear(m, blocks);
    return need;
}

void state_load(stbl_model *m, const void *src, size_t len) {
    const int64_t *h = (const int64_t *)src;
    if (len < kStateHdr * 8) throw std::runtime_error("state too short");
    if (h[0] == kStateMagic1) throw std::runtime_error("state of an older format (STBLSES1): prefill the sequence again");
    const int64_t pos = h[2], ver = h[1] == 2 ? 2 : kStateVer;
    int64_t want[kStateHdr];
    state_header(m, pos, want, ver);
    if (!std::equal(want, want + kStateHdr - 1, h)) throw std::runtime_error("state of another model or format");
    if (pos < 0 || pos > m->ctx) throw std::runtime_error("state longer than the context");
    if (len != state_size(m, pos, ver)) throw std::runtime_error("state size mismatch");
    const size_t nw = rule_words(m);
    std::vector<double> rule(nw);
    if (ver >= 3) {  // the draft rule's learning at the end: its word count must be this engine's
        int64_t got;
        memcpy(&got, (const uint8_t *)src + len - 8 * (nw + 1), 8);
        if (got != (int64_t)nw) throw std::runtime_error("state of another model or format");
        memcpy(rule.data(), (const uint8_t *)src + len - 8 * nw, 8 * nw);
    }
    const uint8_t *s = (const uint8_t *)src + kStateHdr * 8;
    CK(cudaStreamSynchronize(m->st));  // nothing of the previous sequence still in flight
    if (m->state.hist) {
        m->state.hist->assign((const int64_t *)s, (const int64_t *)s + pos);
        s += (size_t)pos * 8;
    }
    for (const StateBlk &b : state_blocks(m, pos)) {
        CK(cudaMemcpyAsync(b.p, s, b.n * 4, cudaMemcpyHostToDevice, m->st));
        s += b.n * 4;
    }
    CK(cudaStreamSynchronize(m->st));
    m->ev_off += m->pos - pos;  // the eviction clock carries on
    m->pos = (int)pos;
    m->seq_epoch++;  // cluster support: another sequence's state
    if (m->lwp) m->lwp->hand_end = -1;  // (a prompt fed in pieces does not go on across it: core/prefill_pass.cu pf_hand_begin)
    m->batch_pos0 = m->pos, m->batch_n = 0;
    m->undo.clear(), m->undo_used = 0;
    m->rec_pend = 0;  // kRecurrent: saved folded
    if (m->drafter) m->drafter->sync(m);  // saved flushed
    if (ver >= 3) rule_load(m, rule.data());
    else rule_reset(m);  // a version-2 state carries none: the priors, as for a new request
    m->top1_n = -1;
    m->round_open = false;  // saved after a rollback: no draft round open
    m->ext_next = h[kStateHdr - 1] & 1, m->ext_nv = 0;
}

// The cached experts, the most used first (decayed use count; LRU order with STBL_EVICT_TAIL=0).
std::vector<uint64_t> cache_keys(const stbl_model *m) {
    std::vector<uint64_t> k(m->ec.lru.begin(), m->ec.lru.end());
    for (const auto &kv : m->nur_where) k.push_back(kv.first);  // STBL_NURSERY: resident there
    if (m->ev_tail > 0) {
        auto f = [&](uint64_t key) { return m->ev_freq[(size_t)(key >> 32) * m->c.experts + (uint32_t)key]; };
        std::stable_sort(k.begin(), k.end(), [&](uint64_t a, uint64_t b) { return f(a) > f(b); });
    }
    return k;
}

// Reads the listed experts that are not cached into free cache slots (never used or freed; nothing is evicted), at the
// cold end of the LRU with no use count, so the first eviction takes them unless they get used. Returns how many were read;
// stops early when no free slot is left.
int cache_warm(stbl_model *m, const uint64_t *keys, int n) {
    ExpertCache &ec = m->ec;
    const int groups = (int)m->xg.size();
    std::vector<Piece> ps;
    std::vector<std::pair<uint64_t, int>> got;
    for (int i = 0; i < n; i++) {
        const uint64_t key = keys[i];
        const int il = (int)(key >> 32), e = (int)(uint32_t)key;
        if (il < 0 || il >= groups || e < 0 || e >= m->xg[il].experts) continue;
        if (m->xg[il].resident) continue;  // STBL_DRAFT_RESIDENT
        if (resident(m, key) || m->pf_jobs.count(key)) continue;
        if (std::any_of(got.begin(), got.end(), [&](const auto &g) { return g.first == key; })) continue;
        int s;
        if (m->sp) {  // STBL_SLOT_POOLS: a free slot of its pool
            if ((s = sp_free(m, sp_pool_of(m, key))) < 0) continue;  // that pool is full: the others' experts still come
        } else if (!m->free_slots.empty()) s = m->free_slots.back(), m->free_slots.pop_back();
        else if (m->next_slot < ec.slots) s = m->next_slot++;
        else break;
        expert_pieces(m, il, e, ec.mem + (uint64_t)s * ec.slot_bytes, ps);
        got.push_back({key, s});
    }
    try {
        if (!ps.empty()) read_pieces(m, ps);
    } catch (...) {
        for (auto &g : got) m->free_slots.push_back(g.second);
        throw;
    }
    for (auto &[key, s] : got) {
        ec.lru.push_back(key);
        ec.where[key] = {s, std::prev(ec.lru.end())};
        if (m->evs) evs_back(m, key, s);
    }
    return (int)got.size();
}
