// split_engine.py: stbl/prefill.cuh lines 93-404, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/prefill.cuh (included by stbl/model.cu) includes it in the original order, inside the anonymous namespace.

size_t pf_far_rows(const stbl_model *m, const PfState &p, int N, std::vector<size_t> &at);  // STBL_PF_FAR (core/prefill_pass.cu)
bool pf_x_async(stbl_model *m);                                                              // STBL_PF_PARTS X (core/prefill_pass.cu)
bool pf_sched();                                                                             // STBL_PF_SCHED (core/prefill_pass.cu)
bool pf_sched_prio();                                                                        // STBL_PF_SCHED_PRIO (core/prefill_pass.cu)

// The buffers of a prefill whose passes take at most N positions: the device ones bump-allocated (256-byte aligned) from
// `base` (null: only counted into p.bytes), the pinned host ones allocated (unless counting) and listed in p.pinned; the
// core's (routers, routed experts, embedding rows, tree GEMM records), then the recipe's (Recipe::pf_alloc).
void pf_alloc(stbl_model *m, PfState &p, int N_, uint8_t *base) {
    const Cfg &c = m->c;
    const size_t N = N_, S = std::min(p.sub, N_);
    p.ncap = N_;
    p.pairs_cap = (int)std::min<size_t>(8192, N * c.topk);  // >= any expert's pairs (<= N); the grouping of 8192 when it fits
    p.bytes = 0;
    PfAlloc a{p, base};
    p.eo = a.dev16(N * c.topk * c.xw);
    p.xq = a.dev(N * std::max(c.dim, c.xw)), p.shared = a.dev(N * c.dim);
    a.host(p.scores_h, N * c.experts * sizeof(float));
    a.host(p.scores2_h, N * c.experts * sizeof(float));
    if (const size_t fr = pf_far_rows(m, p, N_, p.far_at)) a.host(p.far_h, fr * c.experts * sizeof(float));  // STBL_PF_FAR
    else p.far_h = nullptr;
    p.xn = a.dev(S * c.dim);
    p.xqs = a.dev(S * std::max<size_t>(8192, 2 * c.dim));
    p.sub_out = a.dev(S * c.dim);
    p.router = a.dev(S * c.experts), p.router2 = a.dev(S * c.experts);
    a.host(p.emb_stage, S * c.dim * 2);
    p.emb_dev = a.raw(S * c.dim * 2);
    p.tok_dev = a.devi(N);
    p.g = a.dev((size_t)p.pairs_cap * c.inter), p.u = a.dev((size_t)p.pairs_cap * c.inter), p.mid = a.dev((size_t)p.pairs_cap * c.inter);
    p.wts = a.dev(p.pairs_cap);
    p.xi = a.devi(p.pairs_cap);
    p.yi = a.devi(p.pairs_cap);
    a.host(p.wts_h, p.pairs_cap * sizeof(float));
    a.host(p.xi_h, p.pairs_cap * sizeof(int));
    a.host(p.yi_h, p.pairs_cap * sizeof(int));
    p.ring_cap = pf_x_async(m) ? N * c.topk : 0;  // STBL_PF_PARTS X: a layer's pairs (each position's top k at most)
    if (p.ring_cap) {
        a.host(p.ring_xi, p.ring_cap * sizeof(int)), a.host(p.ring_yi, p.ring_cap * sizeof(int));
        a.host(p.ring_wts, p.ring_cap * sizeof(float));
    } else {
        p.ring_xi = p.ring_yi = nullptr, p.ring_wts = nullptr;
    }
    const size_t mb = (size_t)stbl_pf_mat_bytes() * p.mats_cap;
    a.host(p.mats_h, mb);
    p.mats_d = (uint8_t *)a.raw(mb);
    p.mats_used = 0;
    if (c.xw != c.dim) p.lat = a.dev(S * c.xw);  // LatentMoE only (Recipe::pf_combine)
    m->recipe->pf_alloc(m, p, a);
    if (base) CK(cudaMemsetAsync(base, 0, p.bytes, m->st));  // zeroed, as cudaMalloc + memset gave them
}

// Prefetches of the decode path still queued are cancelled (their slots freed) and the ones being read are waited for, so
// every expert in the cache has landed and no read lands in a slot the prefill takes; abandoned prefetches' slots whose
// reads are over are freed (the ones still being read stay out of every list). STBL_NURSERY: then the nursery empties.
void pf_settle(stbl_model *m) {
    if (m->pf_jobs.empty() && m->pf_free.empty() && m->nur_freed.empty()) return nur_flush(m);
    for (auto it = m->pf_jobs.begin(); it != m->pf_jobs.end();) {
        PfJob &jb = *it->second;
        int state = 0;
        if (jb.state.compare_exchange_strong(state, 3)) {
            job_unmap(m, it->first, jb, true);
            m->pf[3]++;
        } else {
            if (m->pf_defer) {  // its staged pieces land now
                jb.urgent = true;
                m->ur->cv.notify_all();
            }
            while ((state = jb.state.load()) == 1) std::this_thread::yield();
            if (state == 4) job_unmap(m, it->first, jb, false);  // a failed read: the expert leaves; its slot (pieces may still land) stays out of use
        }
        it = m->pf_jobs.erase(it);
    }
    {
        std::lock_guard<std::mutex> lk(m->pf_mu);
        m->free_slots.insert(m->free_slots.end(), m->pf_free.begin(), m->pf_free.end());
        m->pf_free.clear();
        m->nur_free.insert(m->nur_free.end(), m->nur_freed.begin(), m->nur_freed.end());
        m->nur_freed.clear();
    }
    nur_flush(m);  // STBL_NURSERY: the prefill and its retention see only the cache
}

void pft_take(stbl_model *m, PfState &p, int N);  // STBL_PF_DEVTMP (core/pf_devtmp.cu)
void pft_back(stbl_model *m);
void pf_keys_line(stbl_model *m, int n);

// Borrows the run of p.nslots contiguous cache slots whose cached experts are the least used (free or never used slots
// cost nothing; slots in no list, i.e. abandoned prefetches still being read, are never taken), drops their experts, and
// allocates the buffers of a prefill of passes of at most N positions in them.
void sp_pf_borrow(stbl_model *m, PfState &p, int N);

// pf_borrow's refusal: the buffers of passes of N positions (p.bytes) need more than a quarter of the cache's slots; the cache
// that would lend them and what sizes it.
[[noreturn]] void pf_room_refuse(const PfState &p, int N, int slots, uint64_t slot_bytes) {
    const double G = 1.0 / (1 << 30);
    const uint64_t k = (p.bytes + slot_bytes - 1) / slot_bytes;
    char b[768];
    snprintf(b, sizeof b, "prefill buffers need more than a quarter of the expert cache: a pass of %d positions takes %.2f GiB, the cache (%.2f GiB) "
             "lends %.2f GiB; an expert cache of %.2f GiB or more fits it (a smaller --reserve, STBL_CACHE_HEADROOM_GIB or STBL_CACHE_RESERVE_GIB, "
             "a larger STBL_CACHE_MAX_GIB, or more memory available)%s", N, p.bytes * G, slots * slot_bytes * G, (slots / 4) * slot_bytes * G,
             4.0 * k * slot_bytes * G, p.auto_cap ? "; STBL_PREFILL_MAX=auto takes no shorter pass (whole sub-chunks, STBL_PF_SUB)"
                                                 : "; or shorter passes: STBL_PREFILL_MAX=auto or a smaller STBL_PREFILL_MAX");
    throw std::runtime_error(b);
}

// STBL_PF_SCHED: the cached experts of the run [a, a + k) that pf_borrow would drop move, the warmest first, into the slots outside it
// that cost less (cost: pf_borrow's, free or never used 0, a cached expert 1 + its decayed use count; the cheapest first; a cached
// expert there is dropped in its place), a device copy each on the stream before the buffers are written; a moved expert stands at the
// LRU list's front. key_of: the run's moved ones cleared.
__attribute__((noinline)) void pf_borrow_move(stbl_model *m, int a, int k, const std::vector<double> &cost, std::vector<uint64_t> &key_of) {
    ExpertCache &ec = m->ec;
    std::vector<std::pair<double, int>> out;  // outside the run: (cost, slot)
    for (int s : m->free_slots) out.push_back({0.0, s});
    for (auto &kv : ec.where)
        if (kv.second.first < a || kv.second.first >= a + k) out.push_back({cost[kv.second.first], kv.second.first});
    std::stable_sort(out.begin(), out.end());
    std::vector<int> in;
    for (int s = a; s < a + k; s++)
        if (key_of[s] != ~0ull) in.push_back(s);
    std::stable_sort(in.begin(), in.end(), [&](int x, int y) { return cost[x] > cost[y]; });
    std::vector<char> took(ec.slots, 0);
    size_t o = 0;
    int moved = 0, onto = 0;
    for (int s : in) {
        if (o >= out.size() || !(out[o].first < cost[s])) break;
        const int d = out[o++].second;
        if (key_of[d] != ~0ull) {  // a colder expert outside the run leaves
            auto w = ec.where.find(key_of[d]);
            trace_ev(m, 'V', (int)(key_of[d] >> 32), (int)(uint32_t)key_of[d]);
            ec.lru.erase(w->second.second);
            ec.where.erase(w);
            if (m->evs) evs_drop(m, key_of[d]);
            key_of[d] = ~0ull, onto++;
        }
        took[d] = 1;
        CK(cudaMemcpyAsync(ec.mem + (uint64_t)d * ec.slot_bytes, ec.mem + (uint64_t)s * ec.slot_bytes, ec.slot_bytes, cudaMemcpyDeviceToDevice, m->st));
        auto w = ec.where.find(key_of[s]);
        w->second.first = d;
        ec.lru.splice(ec.lru.begin(), ec.lru, w->second.second);
        if (m->evs) evs_front(m, key_of[s], d);
        key_of[s] = ~0ull, moved++;
    }
    m->free_slots.erase(std::remove_if(m->free_slots.begin(), m->free_slots.end(), [&](int s) { return took[s] != 0; }), m->free_slots.end());
    fprintf(stderr, "stbl: STBL_PF_SCHED=1: the prefill buffers' %d slots held %zu cached experts, %d moved out (%d into colder experts' slots)\n", k,
            in.size(), moved, onto);
}

void pf_borrow(stbl_model *m, PfState &p, int N) {
    ExpertCache &ec = m->ec;
    pf_alloc(m, p, N, nullptr);
    if (m->pf_dev) {  // STBL_DIRECT_SLOT: device memory of their own
        if (p.bytes > m->pf_dev_bytes) throw std::runtime_error("prefill buffers exceed their device memory");
        p.slot0 = -1, p.nslots = 0;
        pf_alloc(m, p, N, m->pf_dev);
        return;
    }
    if (m->pft) return pft_take(m, p, N);  // STBL_PF_DEVTMP: device memory for this prefill, in the room of the last slots (or why not)
    if (m->sp) return sp_pf_borrow(m, p, N);  // STBL_SLOT_POOLS: a run of whole slots of the pool with the most bytes
    const int k = (int)((p.bytes + ec.slot_bytes - 1) / ec.slot_bytes);
    if (k > ec.slots / 4) pf_room_refuse(p, N, ec.slots, ec.slot_bytes);
    std::vector<double> cost(ec.slots, INFINITY);
    std::vector<uint64_t> key_of(ec.slots, ~0ull);
    for (int s = m->next_slot; s < ec.slots; s++) cost[s] = 0;
    for (int s : m->free_slots) cost[s] = 0;
    for (auto &kv : ec.where) {
        const uint64_t key = kv.first;
        key_of[kv.second.first] = key;
        cost[kv.second.first] = 1 + (m->ev_tail > 0 ? m->ev_freq[(size_t)(key >> 32) * m->c.experts + (uint32_t)key] /
                                                      exp((ev_clock(m) - m->ev_pos0) / m->ev_half) : 0.0);
    }
    double run = 0, best = INFINITY;
    int a = -1, barred = 0;  // barred: slots of the window that cannot be taken
    for (int s = ec.slots - 1; s >= 0; s--) {  // windows [s, s + k), the highest first
        if (std::isinf(cost[s])) barred++;
        else run += cost[s];
        if (s + k < ec.slots) {
            if (std::isinf(cost[s + k])) barred--;
            else run -= cost[s + k];
        }
        if (s + k <= ec.slots && !barred && run < best) best = run, a = s;
    }
    if (a < 0) throw std::runtime_error("no run of expert cache slots for the prefill buffers");
    // never used slots outside the run join the free list, so that next_slot cannot hand out the run
    for (int s = m->next_slot; s < ec.slots; s++)
        if (s < a || s >= a + k) m->free_slots.push_back(s);
    m->next_slot = ec.slots;
    m->free_slots.erase(std::remove_if(m->free_slots.begin(), m->free_slots.end(), [&](int s) { return s >= a && s < a + k; }),
                        m->free_slots.end());
    if (pf_sched() && m->ev_tail > 0) pf_borrow_move(m, a, k, cost, key_of);  // STBL_PF_SCHED: the run's warmer experts move out
    for (int s = a; s < a + k; s++)
        if (key_of[s] != ~0ull) {
            auto w = ec.where.find(key_of[s]);
            trace_ev(m, 'V', (int)(key_of[s] >> 32), (int)(uint32_t)key_of[s]);
            ec.lru.erase(w->second.second);
            ec.where.erase(w);
            if (m->evs) evs_drop(m, key_of[s]);
        }
    p.slot0 = a, p.nslots = k;
    pf_alloc(m, p, N, ec.mem + (uint64_t)a * ec.slot_bytes);
}

// The borrowed slots go back to the free list, the pinned buffers are freed (after the stream has drained).
void pf_return(stbl_model *m, PfState &p) {
    CK(cudaStreamSynchronize(m->st));
    for (void *h : p.pinned) CK(cudaFreeHost(h));
    p.pinned.clear();
    if (m->pft) pft_back(m);  // STBL_PF_DEVTMP: the buffers freed, the slots' room mapped again (nothing when it lent none)
    for (int s = p.slot0; s < p.slot0 + p.nslots; s += sp_span(m, s)) m->free_slots.push_back(s);  // (pools: slots of span units)
    p.slot0 = -1, p.nslots = 0;
    p.cone_end = -1;  // STBL_PF_PARTS C: the request's cone ends with it
    p.ced_floor = -1;  // (Z's with it)
    p.far_h = nullptr;  // (STBL_PF_FAR's, freed above)
    p.ring_xi = p.ring_yi = nullptr, p.ring_wts = nullptr, p.ring_cap = 0;  // (STBL_PF_PARTS X's, freed above)
}

struct PfMatH {  // the layout of PfMat (ops/prefill_tree.cu)
    const void *w, *s;
    const float *x;
    const int *xi;
    void *y;
    const int *yi;
    int n;
};

// Copies the records to the device ring; returns their device address.
const void *pf_mats(stbl_model *m, PfState &p, const std::vector<PfMatH> &v) {
    const size_t mb = stbl_pf_mat_bytes();
    if (p.mats_used + (int)v.size() > p.mats_cap) {  // the ring is full: wait for the copies queued so far
        CK(cudaStreamSynchronize(m->st));
        p.mats_used = 0;
    }
    uint8_t *h = p.mats_h + p.mats_used * mb, *d = p.mats_d + p.mats_used * mb;
    for (size_t i = 0; i < v.size(); i++) memcpy(h + i * mb, &v[i], sizeof(PfMatH));
    CK(cudaMemcpyAsync(d, h, v.size() * mb, cudaMemcpyHostToDevice, m->st));
    p.mats_used += (int)v.size();
    return d;
}

// f(0) .. f(n - 1) on `threads` threads, in contiguous ranges.
template <class F>
void pf_par(int threads, int n, F f) {
    std::vector<std::thread> th;
    const int per = (n + threads - 1) / threads;
    for (int a = 0; a < n; a += per)
        th.emplace_back([&, a] {
            for (int j = a; j < std::min(n, a + per); j++) f(j);
        });
    for (auto &t : th) t.join();
}

void pf_sync(stbl_model *m, PfState &p) {
    CK(cudaStreamSynchronize(m->st));
    p.mats_used = 0;
}

// gemv_n for n positions: FP8 weights quantize x (row stride l.k) into p.xqs unless xq_ready (then x is quantized).
void pf_linear(stbl_model *m, PfState &p, const Linear &l, float *y, const float *x, int n, bool round_out,
               bool xq_ready = false) {
    if (l.type == DT_F8_E4M3) {
        const float *xq = x;
        if (!xq_ready) {
            stbl_act_quant_fp8_to(p.xqs, x, n * l.k, m->st);
            xq = p.xqs;
        }
        if (pff_linear(m, l, y, xq, n, round_out)) return;  // STBL_PF_FAST
        const void *mt = pf_mats(m, p, {{l.w, l.s, xq, nullptr, y, nullptr, n}});
        stbl_pf_tree(mt, 1, n, 0, p.tr, l.rows, l.k, l.k, l.rows, round_out, 0, m->st);
        pff_check(m, l, y, xq, n, round_out);
    } else {
        if (pff_linear(m, l, y, x, n, round_out)) return;  // STBL_PF_FAST=2
        stbl_pf_strided(y, l.w, l.type == DT_BF16 ? 1 : 0, nullptr, x, l.k, l.rows, l.rows, l.k, n, round_out, 0, m->st);
        pff_check(m, l, y, x, n, round_out);
    }
}

// The state layer il leaves after the pass's last position, as the decode path leaves it: of every ring (kRing) and
// rewritten block (kSlot) of the layer's state list whose rows the recipe gives (Recipe::pf_rows, row j = position P0 + j),
// the last positions' rows, position q in row q % rows. Its kAppend rows the recipe's dense part writes in place.
void pf_write_state(stbl_model *m, PfState &p, int il, int n) {
    const int P0 = m->pos;
    for (int i : m->state.of[il]) {
        const StateEntry &s = m->state.e[i];
        if (s.kind != StateKind::kRing && s.kind != StateKind::kSlot) continue;
        const float *rows = m->recipe->pf_rows(m, p, il, s);
        if (!rows) continue;
        if (s.kind == StateKind::kRing) {
            const int wn = std::min(n, s.rows);
            stbl_win_write(s.p, s.rows, rows + (size_t)(n - wn) * s.row, nullptr, nullptr, P0 + n - wn, wn, (int)s.row, m->st);
            continue;
        }
        for (int q = std::max(P0, P0 + n - s.rows); q < P0 + n; q++)
            CK(cudaMemcpyAsync(s.p + (size_t)(q % s.rows) * s.row, rows + (size_t)(q - P0) * s.row, s.row * 4, cudaMemcpyDeviceToDevice,
                               m->st));
    }
}

// STBL_PF_TIMING: the time since the last mark (the stream synced) into stage cat.
void pf_mark(stbl_model *m, PfState &p, int cat) {
    if (!p.timing) return;
    CK(cudaStreamSynchronize(m->st));
    const auto now = std::chrono::steady_clock::now();
    // cat < 8: the stage, as always. 8 .. 20: a finer part, whose time also goes to the stage it belongs to (the stage whose
    // mark it would have reached), so the stages' line reads as it did before the parts were added.
    static const int stage_of[21] = {0, 1, 2, 3, 4, 5, 6, 7, 4, 4, 4, 4, 0, 0, 0, 4, 4, 4, 4, 4, 4};
    const double dt = std::chrono::duration<double>(now - p.t_last).count();
    p.t[stage_of[cat]] += dt;
    p.t2[cat] += dt;
    p.t_last = now;
}

// STBL_DUMP_ATTN / STBL_DUMP_MOE records as the decode path writes them (one record for n positions): header (layer, n,
// first position), routes [n][k] (when given), then the values [n][dim] as bf16 (device x, or host hx).
void pf_dump_bf16(stbl_model *m, FILE *f, int il, int n, int pos, const float *x, const int *routes, int k,
                  const std::vector<float> *hx = nullptr) {
    const int hdr[3] = {il, n, pos};
    fwrite(hdr, 4, 3, f);
    if (routes) fwrite(routes, 4, (size_t)n * k, f);
    const std::vector<float> v = hx ? *hx : to_host(m, x, n * m->c.dim);
    std::vector<uint16_t> b(v.size());
    for (size_t i = 0; i < v.size(); i++) {
        uint32_t u;
        memcpy(&u, &v[i], 4);
        b[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    fwrite(b.data(), 2, b.size(), f);
}

// The expert reads of a prefill: a reader thread takes (layer, expert) jobs in order and reads each into its pool slot.
struct PfReader {
    struct Job {
        int layer, e;
        uint8_t *dst;
        std::atomic<int> done{0};  // 1 landed, 2 failed
        std::atomic<int> want{0};  // STBL_PF_SCHED: 1 once its layer routes it (a read ahead or far read now a demand read)
    };
    std::deque<std::shared_ptr<Job>> q, qp;  // demand reads, reads ahead (taken only while no demand read waits)
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    std::thread th;
    std::atomic<uint64_t> reads{0};  // (STBL_PF_FAR_BUSY reads it while the reader runs)
    std::deque<std::shared_ptr<Job>> qf;  // STBL_PF_FAR: reads far ahead (taken only while no other read waits)
    std::atomic<uint64_t> reads_far{0};   // STBL_PF_FAR_GATE: of reads, those taken from qf
    std::atomic<uint64_t> ahead{0}, up{0}, held{0};  // STBL_PF_SCHED_PRIO: demand reads queued before guesses, guesses moved up, held back
};
// STBL_PF_SCHED_PRIO: a prefill demand read's pieces (counter w) into the global demand queue before the first waiting piece of a
// guess in flight (spec: their counters), in their own order (as uring_submit queues them, else).
__attribute__((noinline)) void pf_submit_ahead(stbl_model *m, const std::vector<Piece> &ps, UrWait &w, const std::vector<const std::atomic<int> *> &spec) {
    if (ps.empty()) return;
    w.left = (int)ps.size();
    Uring &u = *m->ur;
    {
        std::lock_guard<std::mutex> lk(u.mu);
        auto at = std::find_if(u.demand.begin(), u.demand.end(), [&](const UrReq &q) { return std::find(spec.begin(), spec.end(), q.left) != spec.end(); });
        std::vector<UrReq> add(ps.size());
        for (size_t i = 0; i < ps.size(); i++) add[i].pc = ps[i], add[i].left = &w.left, add[i].ok = &w.ok, add[i].seq = ++u.qseq;
        u.demand.insert(at, add.begin(), add.end());
    }
    u.cv.notify_all();
}
// STBL_PF_SCHED_PRIO: a guess its layer routes: its pieces still waiting in the global demand queue move before the first waiting
// piece of the other guesses (spec), in their order; the ones being read stay.
__attribute__((noinline)) void pf_pieces_up(stbl_model *m, UrWait &w, const std::vector<const std::atomic<int> *> &spec) {
    Uring &u = *m->ur;
    {
        std::lock_guard<std::mutex> lk(u.mu);
        std::vector<UrReq> mine;
        for (auto it = u.demand.begin(); it != u.demand.end();)
            if (it->left == &w.left) mine.push_back(*it), it = u.demand.erase(it);
            else ++it;
        auto at = std::find_if(u.demand.begin(), u.demand.end(), [&](const UrReq &q) { return std::find(spec.begin(), spec.end(), q.left) != spec.end(); });
        u.demand.insert(at, mine.begin(), mine.end());
    }
    u.cv.notify_all();
}
// The queue the reader takes from next: demand reads, then reads ahead, then reads far ahead.
std::deque<std::shared_ptr<PfReader::Job>> &pf_reader_next(PfReader *r) { return !r->q.empty() ? r->q : !r->qp.empty() ? r->qp : r->qf; }

void pf_reader_loop(stbl_model *m, PfReader *r) {
    if (!m->ur) {  // the reader threads: a few experts per read_pieces call
        for (;;) {
            std::vector<std::shared_ptr<PfReader::Job>> batch;
            bool far = false;
            {
                std::unique_lock<std::mutex> lk(r->mu);
                r->cv.wait(lk, [&] { return r->stop || !r->q.empty() || !r->qp.empty() || !r->qf.empty(); });
                if (r->stop) return;
                auto &from = pf_reader_next(r);
                far = &from == &r->qf;
                while (!from.empty() && batch.size() < 4) batch.push_back(from.front()), from.pop_front();
            }
            std::vector<Piece> ps;
            for (auto &j : batch) expert_pieces(m, j->layer, j->e, j->dst, ps);
            int ok = 1;
            try {
                read_pieces(m, ps);
            } catch (const std::exception &) {
                ok = 2;
            }
            for (auto &j : batch) j->done.store(ok);
            r->reads += batch.size();
            if (far) r->reads_far += batch.size();
        }
    }
    // io_uring: up to kInFlight experts submitted at a time (their pieces queue as demand pieces), the next one submitted
    // as soon as one lands, so the drive always has a full queue. STBL_PF_SCHED: reads ahead and far reads hold at most half of
    // them (as the decode path's prefetch pieces hold at most half of the reads in flight), so a demand read finds room at once.
    constexpr int kInFlight = 6;
    const bool cap = pf_sched(), prio = cap && pf_sched_prio();
    struct Fl {
        std::shared_ptr<PfReader::Job> j;
        std::unique_ptr<UrWait> w;
        bool far;   // taken from qf
        bool spec;  // taken from qp or qf (and its layer has not routed it yet)
    };
    std::vector<Fl> fl;
    auto specs = [&](const UrWait *but) {  // STBL_PF_SCHED_PRIO: the counters of the guesses in flight
        std::vector<const std::atomic<int> *> v;
        for (auto &f : fl)
            if (f.spec && f.w.get() != but) v.push_back(&f.w->left);
        return v;
    };
    for (;;) {
        for (size_t i = 0; i < fl.size();) {
            if (fl[i].w->left.load() == 0) {
                fl[i].j->done.store(fl[i].w->ok ? 1 : 2);
                r->reads++;
                if (fl[i].far) r->reads_far++;
                fl.erase(fl.begin() + i);
            } else {
                i++;
            }
        }
        if (prio)  // a guess its layer has routed: its pieces still waiting move before the guesses'
            for (auto &f : fl)
                if (f.spec && f.j->want.load()) pf_pieces_up(m, *f.w, specs(f.w.get())), f.spec = false, r->up++;
        std::shared_ptr<PfReader::Job> next;
        bool far = false, spec = false;
        {
            std::unique_lock<std::mutex> lk(r->mu);
            if (r->stop && fl.empty()) return;
            if ((int)fl.size() < kInFlight) {
                if (fl.empty()) r->cv.wait(lk, [&] { return r->stop || !r->q.empty() || !r->qp.empty() || !r->qf.empty(); });
                if (r->stop && fl.empty()) return;
                auto &from = pf_reader_next(r);
                spec = &from != &r->q && !(prio && !from.empty() && from.front()->want.load());
                const bool full = cap && !prio && spec && 2 * std::count_if(fl.begin(), fl.end(), [](const Fl &x) { return x.spec; }) >= kInFlight;
                if (!r->stop && !from.empty() && !full) next = from.front(), from.pop_front(), far = &from == &r->qf;
            }
        }
        std::vector<Piece> ps;
        if (next) expert_pieces(m, next->layer, next->e, next->dst, ps);
        if (next && prio && spec) {  // STBL_PF_SCHED_PRIO: guesses' pieces not landed at most about half the pieces in flight
            int left = 0;
            for (auto &f : fl) left += f.spec ? f.w->left.load() : 0;
            if (left > 0 && left + (int)ps.size() > std::max((int)ps.size(), std::max(1, m->ur->depth / 2))) {
                std::lock_guard<std::mutex> lk(r->mu);
                // its layer routed it while it was out of the queues: the pass took it for in flight and waits for it, so it is read now
                // as a demand read (back in qf, the layer's drop of unrouted far reads would take it unread)
                if (next->want.load()) spec = false;
                else (far ? r->qf : r->qp).push_front(next), next = nullptr, r->held++;  // (back where it was: the pass may drop it there)
            }
        }
        if (next) {
            fl.push_back({next, std::make_unique<UrWait>(), far, spec});
            if (prio && !spec) pf_submit_ahead(m, ps, *fl.back().w, specs(fl.back().w.get())), r->ahead++;
            else uring_submit(m, ps, *fl.back().w);
        } else if (!fl.empty()) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}
