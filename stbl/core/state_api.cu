// split_engine.py: stbl/session.cuh lines 155-196, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/session.cuh (included by stbl/model.cu) includes it in the original order, inside extern "C".

size_t stbl_state_size(stbl_model *m) { return state_size(m, m->pos); }

int64_t stbl_state_save(stbl_model *m, void *dst, size_t cap) {
    try {
        seq_ready(m);  // (a half written sequence is not kept)
        return reads_call(m, [&] { return (int64_t)state_save(m, dst, cap); });
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_state_load(stbl_model *m, const void *src, size_t len) {
    try {
        ev_long_set(m, false);  // STBL_EVICT_LONG: the count of positions restarts at the loaded state
        state_load(m, src, len);
        m->seq_bad = false;
        m->ev_long_from = m->pos;
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_pos(const stbl_model *m) { return m->pos; }

int stbl_cache_keys(const stbl_model *m, uint64_t *keys, int cap) {
    const std::vector<uint64_t> k = cache_keys(m);
    if (keys) std::copy(k.begin(), k.begin() + std::min<size_t>(k.size(), (size_t)std::max(cap, 0)), keys);
    return (int)k.size();
}

int stbl_cache_warm(stbl_model *m, const uint64_t *keys, int n) {
    try {
        return cache_warm(m, keys, n);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_cache_free_slots(const stbl_model *m) {
    int n = (int)m->free_slots.size() + (m->ec.slots - m->next_slot);
    if (m->sp)  // STBL_SLOT_POOLS: the other pools' free slots, held apart from the list take_slot reads
        for (const std::vector<int> &f : m->sp->free) n += (int)f.size();
    return n;
}

int stbl_slot_pools(const stbl_model *m, int64_t *out, int cap) {
    if (!m->sp) return 0;
    const SlotPools &s = *m->sp;
    std::vector<int64_t> cached(s.p.size(), 0);
    for (const auto &kv : m->ec.where)
        if (const int i = s.of_unit(kv.second.first); i >= 0) cached[i]++;
    for (size_t i = 0; i < s.p.size() && (int)(5 * i + 4) < cap; i++) {
        const SlotPool &x = s.p[i];
        int64_t *o = out + 5 * i;
        o[0] = (int64_t)x.span * (int64_t)m->ec.slot_bytes, o[1] = (int64_t)x.bytes, o[2] = x.n, o[3] = cached[i], o[4] = x.reads;
    }
    return (int)s.p.size();
}
