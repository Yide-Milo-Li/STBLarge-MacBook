// split_engine.py: stbl/prefill.cuh lines 453-1157, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/prefill.cuh (included by stbl/model.cu) includes it in the original order, inside the anonymous namespace.

// STBL_HEAD_SCREEN=1 and no logits asked for: the pass's last position through forward's screened head (the screen's copy,
// stbl_head_screen, the candidates' exact values; a count outside 1 .. the cap: the full head), its counts and top1 as forward's.
// x: the head's input [dim]. Returns the greedy token.
__attribute__((noinline)) int pf_screened(stbl_model *m, const float *x) {
    const Cfg &c = m->c;
    if (m->head6) stbl_gemv_mx6_n(m->logits, m->head6, x, (size_t)c.dim, c.vocab, c.dim, 1, m->st);
    else stbl_gemv_fp8w_n(m->logits, m->head8, m->head8_s, x, (size_t)c.dim, c.vocab, c.dim, 0, 0, 1, m->st);
    stbl_head_screen(m->hs_dev, m->logits, m->hs_c, m->head, x, c.vocab, c.dim, 1, kScreenCap, m->hs_scr, m->st);
    int hs[4];
    CK(cudaMemcpyAsync(hs, m->hs_dev, sizeof hs, cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
    m->hs_counts.push_back(hs[1]);
    m->hs_fwd++;
    m->top1_n = 1;
    if (hs[1] >= 1 && hs[1] <= kScreenCap) {
        memcpy(&m->top1[0], &hs[2], 4);
        return hs[0];
    }
    m->hs_fallback++;
    stbl_gemv_bf16_n(m->logits, m->head, x, (size_t)c.dim, c.vocab, c.dim, 0, 0, 1, m->st);
    const std::vector<float> lg = to_host(m, m->logits, c.vocab);
    const int t = (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
    m->top1[0] = lg[t];
    return t;
}

// STBL_PF_PARTS l: the first row of layer il whose output a pass of n positions needs -- in the last layer the sub-chunk holding the pass's
// last position (pf_final reads its row; the drafter reads layer inputs, which every row still gets), the rows before it only what the
// state and the later rows need (Recipe::pf_split_ctx: no attention output, no FFN, not routed); 0 (every row) in the other layers, and when
// the recipe has no pf_split_ctx, the pass is split (cluster support), the last layer is dense, or a dump asks for every row.
bool pf_last_on(stbl_model *m, const PfState &p, int il, bool split) {
    return il == m->c.layers - 1 && !split && m->L[il].kind == LayerKind::kMoE && m->recipe->pf_split() && !m->dump_moe && !m->dump_attn && !p.dump &&
           pff_part(kPfpLast);
}
int pf_need_from(stbl_model *m, const PfState &p, int il, int n, bool split) { return pf_last_on(m, p, il, split) ? (n - 1) / p.sub * p.sub : 0; }
// l in the last layer's second stage (routing, the routed experts, their sum, pf_back): only the pass's last row is computed; the experts of
// its last p.keep rows (from pf_need_from's) are still read and stay cached for the decode path.
// The first row whose second-stage output layer il computes (0: every row).
int pf_out_from(stbl_model *m, const PfState &p, int il, int n, bool split) {
    return pf_last_on(m, p, il, split) ? n - 1 : 0;
}
// The first row whose routed experts layer il reads (0: every row); the reads ahead into it count the rows from here.
int pf_read_from(stbl_model *m, const PfState &p, int il, int n, bool split) {
    if (!pf_last_on(m, p, il, split)) return 0;
    return std::max(pf_need_from(m, p, il, n, split), std::min(n - 1, n - p.keep));
}

// STBL_PF_PARTS C with part 1 or with Z (without them pf_cone_full decides, in mode 0 too): 0 off; 2 each layer only the rows read later, the
// rows of a sub-chunk run only for the window of the rows after it through pf_split_ctx (the recipe's, when it has one; else through pf_front,
// its calls as they are). Mode 0 comes here only with Z (part 1 starts at mode 3) and gets 0: Z's window rows go through pf_front.
int pf_cone_mode() { return pff_part(kPfpCone) && pff_mode() > 0 ? 2 : 0; }
// STBL_PF_PARTS Z (or STBL_PF_CED, in every mode; changes the output): 0 off; 1 or 2 the layers Recipe::pf_trunc gives for it only on a
// request's last rows, their windows from the first of them (the cone's rows, so C's plan with or without C).
int pf_ced_mode() {
    static const int env = [] {
        const char *e = getenv("STBL_PF_CED");
        if (!e || !e[0]) return -1;
        if (strcmp(e, "0") && strcmp(e, "1") && strcmp(e, "2"))
            throw std::runtime_error(std::string("STBL_PF_CED=") + e + ": 0 (off), 1 (on) or 2 (on, from the recipe's second place)");
        return atoi(e);
    }();
    return env >= 0 ? env : pff_part(kPfpCed) ? 1 : 0;
}
// STBL_PF_PARTS C in every mode, 0 too, without part 1 and without Z: the request decides (pf_pass, PfState::cone_end kConePlanned). The first
// layer that computes only some rows is about to be read ahead; when the layers before it have routed the request to at least as many experts
// as the cache has slots now (those the prefill borrows left out), a later layer's expert can stay only in place of one of theirs, and the
// request takes its cone. With fewer, the slots left would have kept the experts of the rows C leaves out, and the decode after it would miss
// them: every row is computed. Both sides are counts of this request and this cache: there is no constant here, and none is to be tuned.
bool pf_cone_full() { return pff_part(kPfpCone) && !pff_part(kPfpOea) && !pf_ced_mode(); }
constexpr int64_t kConePlanned = -2;
void pf_cone_say() {
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS C: each layer only the rows later layers, the state and the heads read (said once)\n");
    said = true;
}
// A prefill request of n positions from m->pos: its cone (PfState::cone_*). Going back from the last layer, whose output the request reads at
// its last max(1, p.keep) positions (the rows whose experts stay cached), each layer's input at Recipe::pf_cone of its output (and at the draft
// head's rows), the layer before's output there, until a layer reads every position. Off (cone_end -1) without it, with a dump, or when the
// recipe keeps every row. Z: a layer Recipe::pf_trunc truncates to t rows reads them, not what pf_cone gives (still every row where pf_cone
// does); ced_floor = the request's end less t when that is past its start (else every row is computed and nothing is truncated).
// With pf_cone_full the cone is planned only.
void pf_cone_plan(stbl_model *m, PfState &p, int n) {
    p.cone_end = -1, p.ced_floor = -1;
    const int ced = pf_ced_mode();
    const bool full = pf_cone_full();
    if ((!full && !pf_cone_mode() && !ced) || m->dump_moe || m->dump_attn || p.dump) return;
    const int L = m->c.layers, dr = m->drafter ? n - m->drafter->pf_first_row(n) : 0;
    p.cone_in.assign(L, -1), p.cone_out.assign(L, -1), p.ced_on.assign(L, 0);
    bool any = false;
    int tz = 0, z0 = L;  // Z: the truncated rows, the first truncated layer
    for (int il = L - 1, q = std::max(1, p.keep); il >= 0 && q >= 0; il--) {
        p.cone_out[il] = q;
        int k = m->recipe->pf_cone(m, il, q);
        if (const int t = ced ? m->recipe->pf_trunc(m, il, ced) : 0; t > 0) {
            p.ced_on[il] = 1, tz = std::max(tz, t), z0 = il;
            if (k >= 0) k = std::max(q, t);
        }
        if (k >= 0) k = std::max(k, std::max(q, dr)), any = true;
        p.cone_in[il] = q = k;
    }
    static bool said = false, said_z = false;
    if (any && !full) pf_cone_say();
    if (!said && !any && pff_mode() > 0) fprintf(stderr, "stbl: STBL_PF_PARTS C: %s reads every row of every layer: no cone (said once)\n", m->recipe->name());
    said = true;
    if (ced && !said_z && tz)
        fprintf(stderr, "stbl: STBL_PF_PARTS Z: from layer %d on, a request's last %d positions only, each window from the first of them (STBL_PF_CED=%d; "
                "changes the output; said once)\n", z0, tz, ced);
    if (ced && !said_z && !tz) fprintf(stderr, "stbl: STBL_PF_PARTS Z: %s truncates no layer: not truncated (STBL_PF_CED=%d; said once)\n", m->recipe->name(), ced);
    said_z = said_z || ced;
    if (any) p.cone_end = full ? kConePlanned : m->pos + n;
    if (any && tz && n > tz) p.ced_floor = m->pos + n - tz;
}
// C: the pass's first row (0 .. n; n: none) of layer il whose input (out false) / output (out true) the request reads; 0 without the cone.
int pf_cone_row(const stbl_model *m, const PfState &p, int il, int n, bool split, bool out) {
    if (p.cone_end < 0 || split || il >= m->c.layers) return 0;
    const int t = (out ? p.cone_out : p.cone_in)[il];
    return t < 0 ? 0 : (int)std::max<int64_t>(0, std::min<int64_t>(n, p.cone_end - t - m->pos));
}

// STBL_PF_PARTS 1: the first layer Recipe::pf_cone cuts to the rows read later, with or without part C (-1: none). From it on pf_pass asks in
// every layer whether the request fills the cache: while the layers up to this one have routed it to fewer experts than the cache has slots
// now (those the prefill borrows left out), the reads ahead that no row takes are kept, as the expert pool keeps them: their slots would
// stay empty, and the decode after it reads some of them again. Once there are as many, a read more only puts another expert out, and they
// are dropped from there on. Both sides are counts of this request and this cache: no constant here.
int pf_cut_from(const stbl_model *m, const PfState &p) {
    const int L = m->c.layers;
    int il = L - 1;
    for (int q = std::max(1, p.keep); il > 0 && (q = m->recipe->pf_cone(m, il, q)) >= 0;) il--;
    return il < L - 1 ? il : -1;
}

// STBL_PF_PARTS X: the routed-expert groups without the host sync before each, when the recipe's groups take it (Recipe::pf_group_async):
// a layer's groups write their pairs one after another into a pinned ring of their own (PfState::ring_*, a layer's pairs at most), so no
// group rewrites what an earlier group's copies read; the next layer's start syncs (pf_sync) before the ring is written again.
bool pf_x_async(stbl_model *m) { return pff_part(kPfpKxr) && m->recipe->pf_group_async(m); }

// The prefill's slots and reads on one queue each, as the decode path's coordinator keeps them, and what a prefill request hands over to
// the decode path (the recipe's default, Recipe::pf_sched_default; STBL_PF_SCHED=1 / 0 takes it / the expert pool of the other recipes, for
// comparing the two). Every slot the prefill takes, for a demand read or a read ahead, comes from one order: a free or never used slot;
// then of the cached experts whose next use is after the pass -- those of the layers it has run, the current layer's that it does not route
// and, in a pass that does not end the request, those of the layers it routes no row in (STBL_PF_PARTS C: the back layers' experts of
// earlier requests would hold their slots through the pass while the front layers' put each other out; tier 3's of them stay), and the draft
// head's (the groups after the layers: no pass routes to them, so all of them are tier 1, those the decode path just read too) -- tier 1
// those this request (every pass of the prefill call) has not routed and the decode path has not read since the last
// prefill request, tier 2 those it has routed, tier 3 those the decode path read since the last prefill request and those its last p.keep
// rows route (its last pass), each tier the coldest first (decayed use counts at the request's end; ties: the least recently used first);
// then take_slot's own choice (at most the pool's 1024 a pass; a read ahead stops while no more than a layer's experts of these are left; with
// every cached expert in use a read has no slot, and pf_pass's make_room runs the layer in parts). A
// layer's cached experts are marked (none of its reads takes their slots) before its first read. A read joins the cache once its layer has
// run, with its use count over the pass, at the LRU list's front (no pool of slots kept apart, no KEEP / RETAIN quotas: what stays is what
// that order leaves); a read ahead its layer routes to no position stays cached at the LRU list's back with its count 0 (tier 1: the first a
// later read takes), and a queued one is dropped there (its slot free; not in the cut layers of a request with part 1 that leaves the cache
// room: pf_cut_from); the reader keeps reads ahead to at most half of its reads in flight
// (core/prefill.cu); a hit adds its use count over the pass, as a read that joins the cache does. pf_borrow moves the run's warmer experts
// into free or colder slots outside it instead of dropping them. The decode path's reads are those of slots whose ds_use is past the last
// prefill request's ds_tick (PfState::hand_tick); a prefill call that starts where the last one ended with no decode call in between (a
// prompt fed in pieces) goes on with the same request. Only which experts are read, when and into which slot change, never what is
// computed. With STBL_PF_LEDGER a line per prefill call of what it handed over. Not with STBL_SLOT_POOLS or without decay counts
// (STBL_EVICT_TAIL 0): the pool then. A request that finds the cache too small for its reads ahead (pf_room below 0) takes the pool too:
// the order would empty the front layers, which the decode path asks for first. Chosen once a request, before pf_borrow moves slots.
bool pf_sched(const stbl_model *m) {
    static const int env = [] {
        const char *e = getenv("STBL_PF_SCHED");
        if (!e || !e[0]) return -1;
        if (strcmp(e, "0") && strcmp(e, "1")) throw std::runtime_error(std::string("STBL_PF_SCHED=") + e + ": 0 (the expert pool) or 1 (one slot order)");
        return atoi(e);
    }();
    return (env < 0 ? m->recipe->pf_sched_default(m) : env == 1) && m->ev_tail > 0 && !m->sp && !m->lwp->hand_pool;
}
// The slots the one order has left for the reads ahead of a request of n positions, at the layer that has the fewest (below 0: a read
// ahead would find none): the cache's slots now (pf_borrow has taken none yet), less those of the cached experts of the layers after the
// next one (the order leaves them alone until their layer runs; the draft head's go first and do not count), less the most that the layer
// and the next one can route to, plus take_slot's picks open to reads ahead (pool_left past a layer's experts, as in queue_read). All of
// it counts of this request, this model and this cache: no constant here.
int pf_room(const stbl_model *m, const PfState &p, int n) {
    const int L = m->c.layers, E = m->c.experts;
    std::vector<int> held(L + 1, 0);
    for (auto &kv : m->ec.where)
        if (const int ly = (int)(kv.first >> 32); ly < L) held[ly]++;
    const int slots = (int)(m->ec.where.size() + m->free_slots.size()) + m->ec.slots - m->next_slot;
    const int most = (int)std::min<int64_t>((int64_t)n * m->c.topk, E), picks = std::max(0, p.pool_n - E);
    int room = INT32_MAX;
    for (int il = L - 2, later = 0; il >= 0; il--) {  // (the last layer reads ahead for none)
        later += held[il + 2];
        room = std::min(room, slots - later - 2 * most + picks);
    }
    return room;
}
// STBL_PF_LEDGER=1 (0, not set: off; reports only): a line per pass of how the cache served it -- per layer the experts it routes to,
// those cached, those cached at the end of the previous pass -- the cached experts at its start and how many of them were there at
// the previous pass's end, and the cached experts it evicted before their layer ran (of them, those it then routes to and reads).
bool pf_ledger() {
    static const bool on = [] {
        const char *e = getenv("STBL_PF_LEDGER");
        if (!e || !e[0]) return false;
        if (strcmp(e, "0") && strcmp(e, "1")) throw std::runtime_error(std::string("STBL_PF_LEDGER=") + e + ": 0 (off) or 1");
        return e[0] == '1';
    }();
    return on;
}
// STBL_PF_SCHED: the cached experts of the MoE layers before il (the pass ran their kernels and routes them no more) and from layer `from` on
// (it routes no row in them; c.layers: none), and the draft head's, the coldest first
// (ties: the least recently used first), into out, with their decayed use counts at clock (the request's end) -- the eviction's own score,
// ev_freq over exp((clock - ev_pos0) / ev_half): the uses it expects in the next ev_half positions. None without decay counts
// (STBL_EVICT_TAIL 0) or with STBL_SLOT_POOLS.
void pf_done_cold(const stbl_model *m, int il, int from, int64_t clock, std::vector<std::pair<double, uint64_t>> &out) {
    out.clear();
    if (m->ev_tail <= 0 || m->sp) return;
    const int E = m->c.experts;
    const double f = exp(-(double)(clock - m->ev_pos0) / m->ev_half);
    for (auto it = m->ec.lru.rbegin(); it != m->ec.lru.rend(); ++it) {
        const int layer = (int)(*it >> 32);
        if (layer < m->c.layers && ((layer >= il && layer < from) || m->L[layer].kind != LayerKind::kMoE)) continue;
        const double s = m->ev_freq[(size_t)layer * E + (uint32_t)*it] * f;
        out.push_back({s, *it});
    }
    std::stable_sort(out.begin(), out.end(), [](const std::pair<double, uint64_t> &a, const std::pair<double, uint64_t> &b) { return a.first < b.first; });
}

// STBL_PF_PARTS H: a layer's routing top k (route_topk, and top_k of the next layer's scores for the reads ahead) of each sub-chunk on host
// threads once its scores are on the host (a CUDA event after their copies, polled by one thread), while the GPU runs the next sub-chunks;
// the second stage then waits for the last one and takes the lists (the same lists as computed there). The events are the layer's.
struct PfHostTop {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::pair<cudaEvent_t, std::function<void()>>> q;
    std::vector<cudaEvent_t> ev;
    bool closed = false;
    std::exception_ptr err;
    std::thread th;
    void add(cudaStream_t st, std::function<void()> f) {  // f once the stream's work so far is done
        cudaEvent_t e;
        CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        ev.push_back(e);
        CK(cudaEventRecord(e, st));
        {
            std::lock_guard<std::mutex> lk(mu);
            q.push_back({e, std::move(f)});
        }
        cv.notify_one();
        if (!th.joinable()) try {
                th = std::thread([this] { loop(); });
            } catch (const std::system_error &) {  // (a limit on threads: the next add tries again, else wait() runs them)
            }
    }
    void loop() {
        for (;;) {
            std::pair<cudaEvent_t, std::function<void()>> t;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return closed || !q.empty(); });
                if (q.empty()) return;
                t = std::move(q.front());
                q.pop_front();
            }
            if (err) continue;  // (after a failure: the rest only drained)
            try {
                cudaError_t r;
                while ((r = cudaEventQuery(t.first)) == cudaErrorNotReady) std::this_thread::sleep_for(std::chrono::microseconds(20));
                if (r != cudaSuccess) throw std::runtime_error(std::string("STBL_PF_PARTS H: ") + cudaGetErrorString(r));
                t.second();
            } catch (...) {
                err = std::current_exception();
            }
        }
    }
    void wait() {  // every list in (a failure thrown here)
        {
            std::lock_guard<std::mutex> lk(mu);
            closed = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
        else loop();
        if (err) std::rethrow_exception(err);
    }
    ~PfHostTop() {
        {
            std::lock_guard<std::mutex> lk(mu);
            closed = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
    }
};

// STBL_PF_PARTS 1: its counts over a pass (a line at its end).
struct PfLess {
    long rows = 0, pairs = 0, dropped = 0, layers = 0, u0 = 0, uk = 0;  // u0 / uk: experts a layer routes to in some row's top k0 / top K
    double wsum = 0, wmax = 0;  // the share of a row's routing weight (its K experts' weights by the model's rule) left out
    long full = 0, uf = 0;  // the key rows (kept whole), and experts a layer routes to (the union with the key rows' experts), over the layers
};

// Stage 2's routing of rows lrow .. n - 1 of layer il into by, wpair, pids, routes, keep_cur, ub and rdx, as pf_pass's plain loop, for
// STBL_PF_PARTS 1 (k0 < K) and STBL_PF_ROUTE_DIAG. A pair (j, i) of rank i >= k0 stays only when its expert is in the union of the rows'
// top k0s and the key rows' (core/pf_fast.cu pff_key_row) top K, which keep all theirs (so the layer reads no expert outside it); the kept
// pairs' weights as the row routes them (route_sum over its K experts), a left-out pair's weight 0 and its output row j * K + i into drop
// (zeroed before the sum). With l1 (STBL_PF_PARTS l on the last layer) as the plain loop: every routed row's kept pairs into ub, the kept experts of the rows
// from rfrom into rdx, and only the rows from ofrom computed; the union is over the routed rows either way, so the computed rows keep the
// same pairs. tops (not null): every row's top K as route_topk gives it (STBL_PF_PAR, H). k0 == K: the plain loop's lists exactly.
// STBL_PF_ROUTE_DIAG (only reports) adds a line per layer: the experts in the union of the rows' top r (r = 1 .. K), and the mean share of a
// row's weight that keeping its top r only, or its top r and the later ones in that union, would leave out.
void pf_route_less(stbl_model *m, const PfState &p, const Layer &L, int il, int n, int lrow, int ofrom, int rfrom, bool l1, int k0,
                   const std::vector<float> *bvl, const std::vector<int> *tops, std::vector<std::vector<std::pair<int, int>>> &by,
                   std::vector<float> &wpair, std::vector<int> &pids, std::vector<int> &routes, std::vector<char> &keep_cur,
                   std::vector<std::vector<std::pair<int, int>>> &ub, std::vector<char> &rdx, std::vector<int> &drop, PfLess &less) {
    const Cfg &c = m->c;
    const int E = c.experts, K = c.topk;
    std::vector<int> ord((size_t)n * K);
    for (int j = lrow; j < n; j++) {
        if (tops) {
            std::copy(tops->begin() + (size_t)j * K, tops->begin() + (size_t)(j + 1) * K, ord.begin() + (size_t)j * K);
            continue;
        }
        const std::vector<float> &bh = (bvl && p.vl_mask[j]) ? *bvl : L.bias_h;
        const std::vector<int> o = route_topk(c.router, p.scores_h + (size_t)j * E, bh, E, K);
        std::copy(o.begin(), o.end(), ord.begin() + (size_t)j * K);
    }
    std::vector<int> minr(E, K);  // the best rank any row gives the expert
    for (int j = lrow; j < n; j++)
        for (int i = 0; i < K; i++) minr[ord[(size_t)j * K + i]] = std::min(minr[ord[(size_t)j * K + i]], i);
    // part 1's key rows keep all K, and the union holds their experts too (inu); the kept weights as the row routes them
    const bool fn = k0 < K;
    std::vector<char> inu;
    if (fn) {
        inu.assign(E, 0);
        const int64_t end = p.fk_end >= 0 ? p.fk_end : (int64_t)m->pos + n;
        for (int j = lrow; j < n; j++) {
            const bool key = pff_key_row((int64_t)m->pos + j, end);
            for (int i = 0; i < (key ? K : k0); i++) inu[ord[(size_t)j * K + i]] = 1;
            less.full += key;
        }
        less.uf += std::count(inu.begin(), inu.end(), 1);
    }
    const bool diag = pff_route_diag_on();
    std::vector<double> sh_top(K, 0.0), sh_oea(K, 0.0);  // (diag) the shares left out, summed over the rows, by r
    std::vector<float> tmp(E, 0.f);
    drop.clear();
    for (int j = lrow; j < n; j++) {
        const float *sc = p.scores_h + (size_t)j * E;
        const int *order = ord.data() + (size_t)j * K;
        bool kp[64];
        int nk = 0;
        for (int i = 0; i < K; i++) {
            kp[i] = i < k0 || minr[order[i]] < k0 || (fn && inu[order[i]]);  // (a key row's experts are all in inu)
            nk += kp[i];
            tmp[order[i]] = kp[i] ? sc[order[i]] : 0.f;
        }
        if (j >= n - p.keep)
            for (int i = 0; i < K; i++)
                if (kp[i]) keep_cur[order[i]] = 1;
        if (k0 < K || diag) {  // the shares of the row's own weights (its K experts by the model's rule)
            const float sum0 = route_sum(c.router, sc, order, K);
            double w[64], all = 0, out = 0;
            for (int i = 0; i < K; i++) all += w[i] = route_weight(c.router, sc[order[i]], sum0), out += kp[i] ? 0.0 : w[i];
            if (all > 0) {
                less.wsum += k0 < K ? out / all : 0.0, less.wmax = std::max(less.wmax, k0 < K ? out / all : 0.0);
                for (int r = 1; diag && r < K; r++)
                    for (int i = r; i < K; i++) sh_top[r] += w[i] / all, sh_oea[r] += minr[order[i]] < r ? 0.0 : w[i] / all;
            }
        }
        if (k0 < K) less.rows++, less.pairs += K, less.dropped += K - nk;
        if (l1) {
            for (int i = 0; i < K; i++)
                if (kp[i]) ub[order[i]].push_back({j, i});
            if (j >= rfrom)
                for (int i = 0; i < K; i++)
                    if (kp[i]) rdx[order[i]] = 1;
            if (j < ofrom) continue;
        }
        const float sum = route_sum(c.router, fn ? sc : tmp.data(), order, K);  // (part 1: the row's own K's sum)
        if (m->dump_moe) routes.insert(routes.end(), order, order + K);
        if (L.xop->sum_ids) pids.insert(pids.end(), order, order + K);
        for (int i = 0; i < K; i++) {
            if (kp[i]) {
                wpair[(size_t)j * K + i] = route_weight(c.router, sc[order[i]], sum);
                by[order[i]].push_back({j, i});
            } else {
                wpair[(size_t)j * K + i] = 0.f;
                drop.push_back(j * K + i);
            }
        }
    }
    int u[65] = {0};  // u[r]: experts in the union of the rows' top r
    for (int e = 0; e < E; e++)
        for (int r = minr[e] + 1; r <= K; r++) u[r]++;
    if (k0 < K) less.layers++, less.u0 += u[k0], less.uk += u[K];
    if (!diag) return;
    const int rows = std::max(1, n - lrow);
    fprintf(stderr, "stbl: STBL_PF_ROUTE_DIAG: layer %d, pass at %d, %d rows: experts in the union of the rows' top 1 .. %d:", il, (int)m->pos, n - lrow, K);
    for (int r = 1; r <= K; r++) fprintf(stderr, " %d", u[r]);
    fprintf(stderr, "; weight share left out by the top r only (r = 1 .. %d):", K - 1);
    for (int r = 1; r < K; r++) fprintf(stderr, " %.4f", sh_top[r] / rows);
    fprintf(stderr, "; by the top r and the later ones in that union:");
    for (int r = 1; r < K; r++) fprintf(stderr, " %.4f", sh_oea[r] / rows);
    fprintf(stderr, "\n");
}

// STBL_PF_READ_FAIL=K (a test of a pass's error path, default off): the K-th demand read of each pass fails, as one the drive refused.
// K:S it never lands instead, and the pass's wait ends after S seconds, not kPfReadWait.
struct PfReadFail {
    long k = 0;
    double wait = 0;
};
// The seconds without any read of the pass landing after which a pass that waits for one gives up. Linux aborts an NVMe command after 30 s and
// resets the controller after 60 s (then sends the command again): four minutes are left for the reset, so a drive that recovers is waited for.
constexpr double kPfReadWait = 300;
PfReadFail pf_read_fail() {
    PfReadFail f;
    if (const char *v = getenv("STBL_PF_READ_FAIL"); v && v[0]) {
        char *e;
        f.k = strtol(v, &e, 10);
        if (*e == ':') f.wait = atof(e + 1);
    }
    return f;
}

// One pass: positions m->pos .. m->pos + n - 1. Returns the greedy token after the last; logits (if given) its logits.
int pf_pass(stbl_model *m, PfState &p, const int *tokens, int n, float *logits_out) {
    const Cfg &c = m->c;
    const int P0 = m->pos, S = p.sub, E = c.experts, K = c.topk;
    p.t_last = std::chrono::steady_clock::now();
    CK(cudaMemcpyAsync(p.tok_dev, tokens, n * sizeof(int), cudaMemcpyHostToDevice, m->st));
    // a forward that threw left the recipe's host history (Engram) ahead of m->pos: cut it back before this pass appends
    m->recipe->quiesce(m);
    if (m->state.hist && m->state.hist->size() > (size_t)P0) m->state.hist->resize(P0);
    PfReader rd;  // before the row reads: they write into the pass's pinned memory, so nothing may throw past pf_end once they run
    rd.th = std::thread(pf_reader_loop, m, &rd);
    try {  // the stream's initial value, the recipe's row reads started
        m->recipe->pf_begin(m, p, tokens, n);
    } catch (...) {
        m->recipe->pf_end(m, p, false);
        throw;
    }
    // the expert pool: slots borrowed from the cache for the experts this prefill reads
    const bool sched = pf_sched(m);  // the one slot order (its pool_left: take_slot's picks still allowed)
    std::vector<int> pool_free;
    int pool_left = p.lazy || sched ? p.pool_n : 0;  // STBL_PF_LAZY: slots still to take from the cache, one per read that needs it
    if (!p.lazy && !sched) try {
            for (int i = 0; i < p.pool_n; i++) pool_free.push_back(m->sp ? sp_take(m, m->sp->big) : take_slot(m));  // (pools: the largest slots)
        } catch (...) {  // (no slot left to take: the ones taken go back, as at the pass's end below)
            for (int s : pool_free) m->free_slots.push_back(s);
            m->recipe->pf_end(m, p, false);
            throw;
        }
    // the pool: released pool slots whose expert is still intact (key, slot), the oldest first; reads take them
    // after the empty ones, and the ones left at the end join the cache (its least recently used end)
    struct Stale {
        uint64_t key;
        int slot;
        double use;  // its decayed use count over the pass (0: read ahead, not routed)
    };
    std::deque<Stale> stale;
    auto avail = [&] { return pool_free.size() + stale.size() + (size_t)pool_left; };
    std::unordered_map<uint64_t, std::pair<int, std::shared_ptr<PfReader::Job>>> pooled;  // key -> (slot, read)
    const PfReadFail rf = pf_read_fail();
    long rf_n = 0;  // (its demand reads so far)
    bool pf_remote = false;  // cluster support: this pass is split, so the worker computes the routed experts it holds
    std::vector<std::shared_ptr<PfReader::Job>> issued;  // STBL_PF_TIMING: the reads this pass queued
    std::vector<uint8_t> routed(p.timing ? (size_t)c.layers * E : 0);  // STBL_PF_TIMING: [layer][expert] 1 when some position routes to it
    // STBL_PF_SCHED: the slots' queue of the cached experts of the layers run and the current one's (through cur_il), and of those from layer
    // off on, in which this pass routes no row (set below; c.layers: none), and of the draft head's
    int cur_il = 0, off = c.layers;
    std::vector<std::pair<double, uint64_t>> td_cold;  // pf_done_cold's list for layer td_il, the next one td_next
    size_t td_next = 0;
    int td_il = -1;
    // STBL_PF_LEDGER: per slot the key last put there (take_slot's evicted expert), per (layer, expert) evicted before its layer ran
    const bool led = pf_ledger();
    std::vector<uint64_t> led_slot;
    std::vector<uint8_t> led_early, led_routed(led ? (size_t)c.layers * E : 0);  // (led_routed: routed in this pass)
    unsigned long led_ev = 0, led_back = 0;
    auto led_evict = [&](uint64_t key) {
        if (led && (int)(key >> 32) > cur_il && (int)(key >> 32) < c.layers) led_ev++, led_early[(size_t)(key >> 32) * E + (uint32_t)key] = 1;
    };
    auto tslot = [&]() -> int {  // take_slot (STBL_PF_LEDGER: its evicted expert counted)
        const size_t n0 = m->ec.where.size();
        const int s = take_slot(m);
        if (led && m->ec.where.size() < n0 && led_slot[s] != ~0ull) led_evict(led_slot[s]);
        return s;
    };
    // STBL_PF_SCHED: whether this pass ends the request (its last p.keep rows are the request's); a cached expert's tier
    const bool hand_last = sched && (int64_t)P0 + n == p.hand_end;
    if (sched && p.hand_mark.size() != m->xg.size() * E) p.hand_mark.assign(m->xg.size() * E, 0);
    unsigned long hd_kept = 0, hd_tier[4] = {0, 0, 0, 0};
    // STBL_PF_SCHED (reports only): tier 3's slots by demand read / read ahead and by mark (the last decode's only, the request's last rows' only,
    // both); per layer the first read ahead refused (layer, take_slot picks left)
    unsigned long hd_t3[2][3] = {{0, 0, 0}, {0, 0, 0}};
    std::vector<std::pair<int, int>> ra_stop;
    auto hclass = [&](uint64_t key) -> int {
        const uint8_t b = p.hand_mark[(size_t)(key >> 32) * E + (uint32_t)key];
        return b & 6 ? 3 : b & 1 ? 2 : 1;
    };
    auto hand_keep = [&](uint64_t key, int s) {  // a landed guess its layer did not route joins the cache: count 0, the LRU list's back
        m->ec.lru.push_back(key);
        m->ec.where[key] = {s, std::prev(m->ec.lru.end())};
        if (m->evs) evs_back(m, key, s);
        if (m->ev_tail > 0) m->ev_freq[(size_t)(key >> 32) * E + (uint32_t)key] = 0.0;
        if (led) led_slot[s] = key;
        p.hand_mark[(size_t)(key >> 32) * E + (uint32_t)key] |= 8, hd_kept++;
    };
    // STBL_PF_SCHED (through cur_il: its routed experts are marked; from off on: not tier 3's): the coldest such cached expert of the lowest
    // tier (by its decayed count at the request's end); -1 none
    auto tier = [&](bool ahead) -> int {
        const int lim = cur_il + 1;
        if (td_il != lim) {
            pf_done_cold(m, lim, off, (p.cone_end >= 0 ? p.cone_end : P0 + n) + m->ev_off, td_cold), td_next = 0, td_il = lim;
            std::stable_sort(td_cold.begin(), td_cold.end(), [&](const auto &a, const auto &b) { return hclass(a.second) < hclass(b.second); });
        }
        while (td_next < td_cold.size()) {
            const uint64_t key = td_cold[td_next++].second;
            auto w = m->ec.where.find(key);
            if (w == m->ec.where.end() || m->ds_use[w->second.first] == m->ds_tick) continue;  // gone, or read by the current call's kernels
            if ((int)(key >> 32) > cur_il && hclass(key) == 3) continue;  // the decode path's, of a layer from off on
            led_evict(key);
            trace_ev(m, 'V', (int)(key >> 32), (int)(uint32_t)key);
            const int s = w->second.first;
            m->ec.lru.erase(w->second.second);
            m->ec.where.erase(w);
            if (m->evs) evs_drop(m, key);
            hd_tier[hclass(key)]++;
            if (const uint8_t b = p.hand_mark[(size_t)(key >> 32) * E + (uint32_t)key] & 6) hd_t3[ahead][b == 4 ? 0 : b == 2 ? 1 : 2]++;
            return s;
        }
        return -1;
    };
    // STBL_PF_SCHED: per (layer, expert) 1 once a layer routes a position to it in this pass; the counts of its line
    std::vector<uint8_t> sc_routed(sched ? (size_t)c.layers * E : 0);
    unsigned long sc_join = 0, sc_drop = 0, sc_cancel = 0, sc_take = 0;
    auto none_out = [&] {  // STBL_PF_SCHED: every cached expert is in use by this layer or the next, or STBL_WAVE's: take_slot could put none out
        return std::none_of(m->ec.where.begin(), m->ec.where.end(), [&](const auto &kv) {
            return m->ds_use[kv.second.first] != m->ds_tick && std::find(m->wave_pin.begin(), m->wave_pin.end(), kv.first) == m->wave_pin.end();
        });
    };
    const int cut = sched && pff_part(kPfpOea) ? pf_cut_from(m, p) : -1;  // (part 1: pf_cut_from)
    bool keep_ahead = false;  // the reads ahead from cut on that no row takes
    auto queue_read = [&](int layer, int e, bool ahead) {  // false: no free slot
        const uint64_t key = (uint64_t)layer << 32 | (uint32_t)e;
        if (pf_remote && cl_owns(m, layer, e)) return true;  // cluster support: the worker computes it
        if (pooled.count(key)) return true;
        if (auto w = m->ec.where.find(key); w != m->ec.where.end()) {
            if (sched && ahead) m->ds_use[w->second.first] = m->ds_tick;  // STBL_PF_SCHED: the next layer's, cached: take_slot skips it till then
            return true;
        }
        int slot;
        if (sched) {  // STBL_PF_SCHED: a slot of the pool's, a free one, the slots' queue, take_slot's (at most pool_left of these; a read
            // ahead leaves the last E of them to the demand reads)
            if (!pool_free.empty()) {
                slot = pool_free.back();
                pool_free.pop_back();
            } else if (!m->free_slots.empty() || m->next_slot < m->ec.slots) {
                slot = take_slot(m);  // (free or never used: none evicted)
            } else if ((slot = tier(ahead)) < 0) {
                if (pool_left <= (ahead ? E : 0) || none_out()) {
                    if (ahead && (ra_stop.empty() || ra_stop.back().first != layer)) ra_stop.push_back({layer, pool_left});
                    return false;
                }
                slot = tslot(), pool_left--, sc_take++;
            }
        } else {
            if (!avail()) return false;
            if (!pool_free.empty()) {
                slot = pool_free.back();
                pool_free.pop_back();
            } else if (pool_left > 0) {
                slot = m->sp ? sp_take(m, m->sp->big) : tslot();  // STBL_SLOT_POOLS: the largest slots, any expert of the pass fits
                pool_left--;
            } else {
                slot = stale.front().slot;
                stale.pop_front();
            }
        }
        auto j = std::make_shared<PfReader::Job>();
        j->layer = layer, j->e = e, j->dst = m->ec.mem + (uint64_t)slot * m->ec.slot_bytes;
        pooled[key] = {slot, j};
        if (p.timing) issued.push_back(j);
        if (rf.k && !ahead && ++rf_n == rf.k) {  // STBL_PF_READ_FAIL
            if (rf.wait <= 0) j->done.store(2);
            return true;
        }
        {
            std::lock_guard<std::mutex> lk(rd.mu);
            (ahead ? rd.qp : rd.q).push_back(j);
        }
        rd.cv.notify_one();
        return true;
    };
    auto finish = [&] {
        {
            std::lock_guard<std::mutex> lk(rd.mu);
            rd.stop = true;
            rd.q.clear(), rd.qp.clear();
        }
        rd.cv.notify_one();
        if (rd.th.joinable()) rd.th.join();
    };
    // the pass's wait for an expert read to land: a read not landed after 60 s gets one line (where it is), and the wait goes on; once no
    // read of the pass has landed for kPfReadWait it ends (the pass fails; finish() still waits for the reads the drive holds: they write
    // into their slots until they end)
    auto wait_read = [&](const PfReader::Job &j) {
        const auto t0 = std::chrono::steady_clock::now();
        const double most = rf.wait > 0 ? rf.wait : kPfReadWait;
        auto t1 = t0;  // the last landing seen
        uint64_t landed = rd.reads.load();
        for (bool said = false; j.done.load() == 0;) {
            std::this_thread::yield();
            if (const uint64_t r = rd.reads.load(); r != landed) landed = r, t1 = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() > most)
                throw std::runtime_error("expert read failed: layer " + std::to_string(j.layer) + "'s expert " + std::to_string(j.e) +
                                         " did not land, and no read of the prefill has for " + std::to_string((int)most) + " s");
            if (!said && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) {
                said = true;
                std::lock_guard<std::mutex> lk(rd.mu);
                auto in = [&](const std::deque<std::shared_ptr<PfReader::Job>> &d) { return std::any_of(d.begin(), d.end(), [&](const auto &x) { return x.get() == &j; }); };
                fprintf(stderr, "stbl: prefill: the read of layer %d's expert %d has not landed after 60 s (%s); waiting on\n", j.layer, j.e,
                        in(rd.q) ? "queued as a demand read" : in(rd.qp) ? "queued as a read ahead" : "with the reader");
            }
        }
    };
    // experts that stay cached (previous / this layer): 1 the last p.keep positions route it, 2 the retention picked it
    std::vector<char> keep_prev(E, 0), keep_cur(E, 0);
    std::vector<uint64_t> convert;                     // pooled experts of the previous layer that join the cache
    // the retention: decayed use counts in ev_freq's units (each use weighted exp((pos - ev_pos0) / ev_half)), by expert of
    // the previous / this layer; the cold cached experts (below one use at the pass's first position), coldest first; the
    // slots left to share out; per routed (layer, expert) its last position, for the LRU order at the end
    const int64_t C0 = P0 + m->ev_off;  // the eviction clock at P0
    if (m->ev_tail > 0 && (C0 + n - m->ev_pos0) / m->ev_half > 600) {  // as moe() rebases
        const double f = exp(-(C0 - m->ev_pos0) / m->ev_half);
        for (double &v : m->ev_freq) v *= f;
        m->ev_pos0 = C0;
    }
    std::vector<double> use_prev(E, 0.0), use_cur(E, 0.0);
    std::vector<std::pair<double, uint64_t>> cold;
    size_t cold_next = 0;
    const double thr = exp((C0 - m->ev_pos0) / m->ev_half);
    if (p.retain && m->ev_tail > 0) {
        for (auto &kv : m->ec.where) {
            const double f = m->ev_freq[(size_t)(kv.first >> 32) * E + (uint32_t)kv.first];
            if (f < thr) cold.push_back({f, kv.first});
        }
        std::sort(cold.begin(), cold.end());
    }
    // STBL_PF_LEDGER: the slots' keys, the cached experts at the start and how many were cached at the last pass's end; per layer the
    // experts routed, cached at its routing, hits, routed and cached at the last pass's end, hits of those
    std::vector<unsigned long> lt(led ? c.layers : 0), lc(lt), lh(lt), lo(lt), lho(lt);
    unsigned long led_c0 = 0, led_s0 = 0;
    if (led) {
        led_slot.assign(m->ec.slots, ~0ull);
        led_early.assign((size_t)c.layers * E, 0);
        for (auto &kv : m->ec.where) {
            led_slot[kv.second.first] = kv.first, led_c0++;
            if (!p.led_mark.empty() && (int)(kv.first >> 32) < c.layers) led_s0 += p.led_mark[(size_t)(kv.first >> 32) * E + (uint32_t)kv.first];
        }
    }
    int64_t share = p.retain ? (int64_t)m->free_slots.size() + (m->ec.slots - m->next_slot) + (int64_t)cold.size() : 0;
    int64_t share0 = share, read_all = 0, kept_all = 0;  // the slots at the start; for the log: the pooled experts, those kept
    std::vector<std::pair<int, uint64_t>> last_use;  // (last position, key)
    // a slot without displacing a used expert: free, never used, or a cold expert's (dropped); -1 if none
    auto spare = [&]() -> int {
        if (m->sp) {  // STBL_SLOT_POOLS: the largest slots only (the pool's), free or a cold expert's
            if (const int s = sp_free(m, m->sp->big); s >= 0) return s;
        } else if (!m->free_slots.empty()) {
            const int s = m->free_slots.back();
            m->free_slots.pop_back();
            return s;
        }
        if (m->next_slot < m->ec.slots) return m->next_slot++;
        while (cold_next < cold.size()) {
            const uint64_t key = cold[cold_next++].second;
            auto w = m->ec.where.find(key);
            if (w == m->ec.where.end() || m->ev_freq[(size_t)(key >> 32) * E + (uint32_t)key] >= thr) continue;  // gone or used
            if (m->sp && m->sp->of_unit(w->second.first) != m->sp->big) continue;  // STBL_SLOT_POOLS: not of the largest slots
            trace_ev(m, 'V', (int)(key >> 32), (int)(uint32_t)key);
            const int s = w->second.first;
            m->ec.lru.erase(w->second.second);
            m->ec.where.erase(w);
            if (m->evs) evs_drop(m, key);
            led_evict(key);
            return s;
        }
        return -1;
    };
    // a pooled expert joins the cache (its slot leaves the pool; the pool gets a spare slot or, for an expert of the last
    // p.keep positions, one from the cache's least recently used end); `use`: its decayed use count over the pass
    auto adopt = [&](uint64_t key, int how, double use) {
        auto it = pooled.find(key);
        int s = p.retain ? spare() : -1;
        if (s < 0 && how == 2) return;  // no room: it goes with the pool
        if (s < 0) s = m->sp ? sp_take(m, m->sp->big) : tslot();
        m->ec.lru.push_front(key);
        m->ec.where[key] = {it->second.first, m->ec.lru.begin()};
        if (led) led_slot[it->second.first] = key;
        if (m->evs) evs_front(m, key, it->second.first);
        if (m->ev_tail > 0)
            m->ev_freq[(size_t)(key >> 32) * E + (uint32_t)key] += p.retain ? use : exp((ev_clock(m) + n - m->ev_pos0) / m->ev_half);
        pooled.erase(it);
        pool_free.push_back(s);
    };
    std::vector<float> dbg_x;  // STBL_DUMP_MOE: the layer's router inputs
    std::vector<int> tops, tops2;  // every position's top K: of the layer's scores (STBL_PF_PAR, H), of the next layer's (H)
    int split = n;  // cluster support (core/cluster_pf.cu): rows [split, n) are the worker's
    PfLess less;    // STBL_PF_PARTS 1
    double wait_cut = 0;  // STBL_PF_TIMING: the host's waits for expert reads at the layers whose rows the cone (C) cuts
    try {
        split = cl_pf_begin(m, p, n);  // (inside: a link that fails here fails this prefill, not the process)
        pf_remote = split < n;
        if (sched && !hand_last && split >= n && p.cone_end != -1 && p.cone_out[0] < 0) {
            while (p.cone_out[off - 1] >= 0 && p.hand_end - p.cone_out[off - 1] >= (int64_t)P0 + n) off--;
            // a planned cone counts as taken until ask_cone below settles it, in the last layer that computes every row: a dense one does not ask
            int ask = off;
            while (p.cone_out[ask - 1] >= 0) ask--;
            if (p.cone_end == kConePlanned && m->L[ask - 1].kind != LayerKind::kMoE) off = c.layers;
        }
        for (int il = 0; il < c.layers; il++) {
            Layer &l = m->L[il];
            cur_il = il;  // (STBL_PF_SCHED: the layers before il have run)
            pff_layer(m);  // STBL_PF_FAST
            const bool sp = split < n && l.kind == LayerKind::kMoE;
            const int lrow = pf_need_from(m, p, il, n, split < n);  // STBL_PF_PARTS l
            // STBL_PF_PARTS C: the rows of layer il the request reads, input from cin, output from cout; the sub-chunks of the pass's grid that
            // hold an input row run, those with no output row (before fout) only for their window rows; routing and the rest from cout
            const int cin = pf_cone_row(m, p, il, n, split < n, false), cout = pf_cone_row(m, p, il, n, split < n, true);
            // (STBL_PF_PARTS Z: a truncated layer that reads only the request's last rows runs one sub-chunk from cin, not the pass's grid: its rows
            // before cin are not computed, and its windows start at ced_floor, so nothing reads them)
            const bool cex = cin > 0 && cin < n && p.ced_floor >= 0 && p.ced_on[il] && p.cone_in[il] >= 0;
            const int cfrom = cin >= n ? n : cex ? cin : cin / S * S, fout = cout >= n ? n : cex ? cfrom : cout / S * S,
                      cmode = cfrom || fout ? (pf_cone_full() ? 2 : pf_cone_mode()) : 0;
            const bool ht = !sp && l.kind == LayerKind::kMoE && pff_part(kPfpHostTop);  // STBL_PF_PARTS H
            const std::vector<float> *bvl_h = ht && !p.vl_mask.empty() ? m->recipe->pf_bias_vl(m, il) : nullptr;
            const std::vector<float> *bvl2_h = ht && !p.vl_mask.empty() && il + 1 < c.layers ? m->recipe->pf_bias_vl(m, il + 1) : nullptr;
            PfHostTop hto;  // (after what its jobs read: destroyed, so waited for, first)
            if (ht) {
                static bool said = false;
                if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS H: each sub-chunk's routing top k on host threads while the GPU runs on (said once)\n");
                said = true;
                tops.resize((size_t)n * K), tops2.resize((size_t)n * K);
            }
            // ---- stage 1, sub-chunk by sub-chunk: the recipe's front half (the FFN input into p.xn), the routers, its shared FFN
            m->recipe->pf_layer(m, p, il, n);
            if (sp) cl_pf_export(m, p, il, n);
            for (int j0 = cex ? cfrom : 0; j0 < n; j0 += S) {
                const int sn = std::min(S, n - j0);
                if (sp && j0 >= split) {  // the worker's rows: only the draft head's view of their input here
                    if (m->drafter && j0 + sn > m->drafter->pf_first_row(n)) {
                        m->recipe->pf_input(m, p, il, j0, sn, n);
                        m->drafter->pf_layer_input(m, p, il, j0, sn, n);
                    }
                    continue;
                }
                if (j0 < cfrom) continue;  // STBL_PF_PARTS C: no row of it is read later
                const bool kv_only = j0 < fout, ctx = (j0 < lrow && !cex) || (kv_only && cmode == 2 && m->recipe->pf_split());  // C: only its window rows
                p.h_late = !ctx && !(m->drafter && j0 + sn > m->drafter->pf_first_row(n));  // (STBL_PF_PARTS P: nothing reads h before pf_front)
                m->recipe->pf_input(m, p, il, j0, sn, n);
                p.h_late = false;
                if (m->drafter) m->drafter->pf_layer_input(m, p, il, j0, sn, n);
                if (ctx) {  // STBL_PF_PARTS l (or C): only what the state and the later rows need
                    m->recipe->pf_split_ctx(m, p, il, j0, sn, n);
                    static bool said = false;
                    if (!said && j0 < lrow) fprintf(stderr, "stbl: STBL_PF_PARTS l: the last layer's rows before the sub-chunk holding the pass's last position take only what the state needs (said once)\n");
                    said = said || j0 < lrow;
                    continue;
                }
                m->recipe->pf_front(m, p, il, j0, sn, n);
                if (kv_only) continue;  // STBL_PF_PARTS C: its window rows written (and the rest of its rows, not read)
                if (sp) cl_pf_stash(m, p, j0, sn);  // cluster support: the worker's routed experts read this row's input too
                if (l.kind == LayerKind::kDense) {  // its FFN instead of the routers and the shared FFN
                    m->recipe->pf_dense(m, p, il, j0, sn);
                    continue;
                }
                if (m->dump_moe) {
                    const std::vector<float> xh = to_host(m, p.xn, sn * c.dim);
                    dbg_x.insert(dbg_x.end(), xh.begin(), xh.end());
                }
                // STBL_PF_PARTS E: this router and the next layer's below on one BF16 conversion of p.xn (nothing in between writes either)
                const bool x1 = m->recipe->pf_routers_x16() && pff_part(kPfpEncPass) && pff_part(kPfpRouter) && pff_part(kPfpAhead) && il + 1 < c.layers &&
                                l.gate16 && m->L[il + 1].gate16;
                if (x1) pff_x16_keep(p.xn);
                if (pff_part(kPfpRouter) && pff_router_gemm(m, l, p.router, p.xn, E, c.dim, sn)) {
                    // STBL_PF_FAST=10: the layer's router as a GEMM (BF16, or FP32 on an F32 router)
                } else if (l.gate16) stbl_pf_strided(p.router, l.gate16, 1, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                else stbl_pf_strided(p.router, l.gate_w, 0, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                route_scores(c.router, p.router, sn * E, m->st);
                CK(cudaMemcpyAsync(p.scores_h + (size_t)j0 * E, p.router, (size_t)sn * E * 4, cudaMemcpyDeviceToHost, m->st));
                if (pff_route_diag_on()) pff_route_diag(m, l, il, p.xn, p.router, sn);  // STBL_PF_ROUTE_DIAG: only reports
                if (il + 1 < c.layers) {  // the next layer's router on this input: which of its experts to read ahead
                    const Layer &nx = m->L[il + 1];
                    if (pff_part(kPfpAhead) && pff_router_gemm(m, nx, p.router2, p.xn, E, c.dim, sn)) {
                        // STBL_PF_PARTS p: a GEMM (it only picks the reads ahead)
                    } else if (nx.gate16) stbl_pf_strided(p.router2, nx.gate16, 1, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                    else stbl_pf_strided(p.router2, nx.gate_w, 0, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                    CK(cudaMemcpyAsync(p.scores2_h + (size_t)j0 * E, p.router2, (size_t)sn * E * 4, cudaMemcpyDeviceToHost, m->st));
                }
                if (x1) pff_x16_keep(nullptr);
                if (ht) {  // STBL_PF_PARTS H: this sub-chunk's lists once its copies are in
                    const Layer *nx = il + 1 < c.layers ? &m->L[il + 1] : nullptr;
                    hto.add(m->st, [&, j0, sn, nx] {
                        pf_par(std::max(1, p.par), sn, [&](int j) {
                            j += j0;
                            const std::vector<float> &bh = (bvl_h && p.vl_mask[j]) ? *bvl_h : l.bias_h;
                            const std::vector<int> o = route_topk(c.router, p.scores_h + (size_t)j * E, bh, E, K);
                            std::copy(o.begin(), o.end(), tops.begin() + (size_t)j * K);
                            if (!nx) return;
                            const std::vector<float> &bh2 = (bvl2_h && p.vl_mask[j]) ? *bvl2_h : nx->bias_h;
                            const std::vector<int> o2 = top_k(p.scores2_h + (size_t)j * E, bh2, E, K);
                            std::copy(o2.begin(), o2.end(), tops2.begin() + (size_t)j * K);
                        });
                    });
                }
                pf_mark(m, p, 9);
                m->recipe->pf_shared(m, p, il, j0, sn);
            }
            if (pff_route_diag_on()) pff_route_diag_flush();
            if (sp) cl_pf_import(m, p, il, n, split);
            if (cfrom < n) pf_write_state(m, p, il, n);  // (STBL_PF_PARTS C: a layer this pass runs no row of leaves its state as it was)
            pf_sync(m, p);  // the router scores are on the host
            m->ds_tick++;  // the kernels of the layers before have run: their cached experts may be evicted again
            pf_mark(m, p, 5);
            if (l.kind == LayerKind::kDense) {  // (only before the first MoE layer: no pooled experts yet) the recipe's back half
                for (int g0 = fout; g0 < n; g0 += S) {  // (STBL_PF_PARTS C: the sub-chunks from cout's, from cout)
                    const int j0 = std::max(g0, cout), sn = std::min(S, n - g0) - (j0 - g0);
                    CK(cudaMemcpyAsync(p.sub_out, p.shared + (size_t)j0 * c.dim, (size_t)sn * c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
                    m->recipe->pf_back(m, p, il, j0, sn);
                }
                m->recipe->pf_layer_end(m, p, il);
                pf_mark(m, p, 4);
                continue;
            }
            // ---- stage 2: routing, the routed experts by expert, the sum and hc_post
            const Layer &L = l;
            std::vector<std::vector<std::pair<int, int>>> by(E);  // expert -> (position, rank)
            std::vector<int> routes;
            std::vector<int> pids;  // ExpertOp::sum_ids: every position's routed experts [n][K]
            std::vector<int> drop;  // STBL_PF_PARTS 1: the output rows of the pairs left out (pf_route_less)
            std::vector<float> wpair((size_t)n * K);
            keep_prev.swap(keep_cur);
            std::fill(keep_cur.begin(), keep_cur.end(), 0);
            // STBL_PF_PAR: every position's top k first, on several threads (the same lists)
            const std::vector<float> *bvl = p.vl_mask.empty() ? nullptr : m->recipe->pf_bias_vl(m, il);
            // STBL_PF_PARTS l: the last layer computes from row ofrom = n - 1 and reads the experts of the rows from rfrom; ub
            // takes every routed row's pairs (the use counts and last uses as without it), rdx the experts read only
            const bool l1 = pf_last_on(m, p, il, split < n);
            // (STBL_PF_PARTS C: every row routed, read for and computed from cout; r0: the first row routed)
            const int r0 = std::max(lrow, cout), ofrom = std::max(l1 ? n - 1 : lrow, cout), rfrom = std::max(pf_read_from(m, p, il, n, split < n), cout);
            std::vector<std::vector<std::pair<int, int>>> ub(l1 ? E : 0);
            std::vector<std::vector<std::pair<int, int>>> &bu = l1 ? ub : by;
            std::vector<char> rdx(E, 0);
            if (L.xop->sum_ids) pids.assign((size_t)ofrom * K, 0);  // (STBL_PF_PARTS l: rows before ofrom are not computed)
            const bool have = ht || (p.par > 1 && n >= 256);
            if (ht) {
                hto.wait();  // STBL_PF_PARTS H: the lists are in
            } else if (p.par > 1 && n >= 256) {
                tops.resize((size_t)n * K);
                pf_par(p.par, n - r0, [&](int j) {
                    j += r0;
                    const std::vector<float> &bh = (bvl && p.vl_mask[j]) ? *bvl : L.bias_h;
                    const std::vector<int> o = route_topk(c.router, p.scores_h + (size_t)j * E, bh, E, K);
                    std::copy(o.begin(), o.end(), tops.begin() + (size_t)j * K);
                });
            }
            if (l1) {
                static bool said = false;
                if (!said)
                    fprintf(stderr, "stbl: STBL_PF_PARTS l: the last layer's experts, sum and stream for the pass's last row only, the experts of the last "
                            "rows read and kept (said once)\n");
                said = true;
            }
            const int k0 = pff_k0(K, split < n);  // STBL_PF_PARTS 1: K when it is off
            if (k0 < K || pff_route_diag_on())
                pf_route_less(m, p, L, il, n, r0, ofrom, rfrom, l1, k0, bvl, have ? &tops : nullptr, by, wpair, pids, routes, keep_cur, ub, rdx, drop, less);
            else
            for (int j = r0; j < n; j++) {
                const float *sc = p.scores_h + (size_t)j * E;
                const std::vector<float> &bh = (bvl && p.vl_mask[j]) ? *bvl : L.bias_h;
                const std::vector<int> order = have ? std::vector<int>(tops.begin() + (size_t)j * K, tops.begin() + (size_t)(j + 1) * K)
                                                    : route_topk(c.router, sc, bh, E, K);
                if (j >= n - p.keep)
                    for (int e : order) keep_cur[e] = 1;
                if (l1) {
                    for (int i = 0; i < K; i++) ub[order[i]].push_back({j, i});
                    if (j >= rfrom)
                        for (int e : order) rdx[e] = 1;
                    if (j < ofrom) continue;
                }
                const float sum = route_sum(c.router, sc, order.data(), K);
                if (m->dump_moe) routes.insert(routes.end(), order.begin(), order.end());
                if (L.xop->sum_ids) pids.insert(pids.end(), order.begin(), order.end());
                for (int i = 0; i < K; i++) {
                    wpair[(size_t)j * K + i] = route_weight(c.router, sc[order[i]], sum);
                    by[order[i]].push_back({j, i});
                }
            }
            if (m->dump_moe) {
                pf_dump_bf16(m, m->dump_moe, il, n, P0, nullptr, routes.data(), K, &dbg_x);
                dbg_x.clear();
            }
            use_prev.swap(use_cur);
            for (int e = 0; e < E; e++) {  // one use per 8-position forward of the decode path (positions P0 + 8 f ..)
                use_cur[e] = 0.0;
                for (size_t t = 0, f = ~(size_t)0; t < bu[e].size(); t++)
                    if ((size_t)bu[e][t].first / kMaxPos != f) {
                        f = bu[e][t].first / kMaxPos;
                        use_cur[e] += exp((C0 + (double)f * kMaxPos - m->ev_pos0) / m->ev_half);
                    }
                if ((p.retain || sched) && !bu[e].empty()) last_use.push_back({bu[e].back().first, (uint64_t)il << 32 | (uint32_t)e});
            }
            // the previous layer's pool slots are free (its kernels ran before the sync above), except reads in flight
            convert.clear();
            for (auto it = pooled.begin(); it != pooled.end();) {
                const int layer = (int)(it->first >> 32);
                if (sched) {  // STBL_PF_SCHED: its layer has run and its read is over (one read of its state: the reader may land it
                    // between two); a read still in flight waits for the next layer's recycling
                    const int dn = it->second.second->done.load();
                    if (layer >= il || dn == 0) {
                        ++it;
                        continue;
                    }
                    const uint64_t key = it->first;
                    const int s = it->second.first;
                    if (dn == 1 && sc_routed[(size_t)layer * E + (uint32_t)key]) {  // joins the cache
                        m->ec.lru.push_front(key);
                        m->ec.where[key] = {s, m->ec.lru.begin()};
                        if (m->evs) evs_front(m, key, s);
                        if (m->ev_tail > 0) m->ev_freq[(size_t)layer * E + (uint32_t)key] += layer == il - 1 ? use_prev[(uint32_t)key] : 0.0;
                        if (led) led_slot[s] = key;
                        sc_join++;
                    } else if (dn == 1) {  // a guess not routed stays, count 0, at the back
                        hand_keep(key, s);
                    } else {  // a failed read: the slot is free
                        m->free_slots.push_back(s), sc_drop++;
                    }
                    it = pooled.erase(it);
                    continue;
                }
                if (layer == il - 1 && keep_prev[(uint32_t)it->first] && it->second.second->done.load() == 1) {
                    convert.push_back(it->first);
                    ++it;
                } else if (layer < il && it->second.second->done.load() != 0) {
                    if (p.retain && it->second.second->done.load() == 1)
                        stale.push_back({it->first, it->second.first, layer == il - 1 ? use_prev[(uint32_t)it->first] : 0.0});
                    else pool_free.push_back(it->second.first);
                    it = pooled.erase(it);
                } else {
                    ++it;
                }
            }
            std::vector<int> need;  // routed experts, the most used first
            for (int e = 0; e < E; e++)
                if (!by[e].empty() || rdx[e]) need.push_back(e);  // (l1: the last rows' experts too, read and not computed)
            if (p.timing)
                for (int e : need) routed[(size_t)il * E + e] = 1;
            std::stable_sort(need.begin(), need.end(), [&](int a, int b) { return by[a].size() > by[b].size(); });
            std::vector<const uint8_t *> wslot(E, nullptr);
            std::vector<std::shared_ptr<PfReader::Job>> wjob(E);
            std::vector<char> ran(E, 0);  // a short pool's batches: experts already run (and their pool slots freed)
            const ExpertOp &xo = *L.xop;
            size_t ring_at = 0;  // STBL_PF_PARTS X (pf_x_async): the layer's pairs so far in p.ring_*
            // work items: an expert's (position, rank) pairs in slices of at most 2048, so no item outgrows the pair buffers
            auto run = [&](const std::vector<int> &es) {
                std::vector<std::tuple<int, int, int>> items;  // expert, first pair, pairs
                for (int e : es)
                    for (int a0 = 0; a0 < (int)by[e].size(); a0 += 2048) items.emplace_back(e, a0, std::min<int>(2048, (int)by[e].size() - a0));
                for (size_t a = 0; a < items.size();) {
                    std::vector<std::tuple<int, int, int>> grp;
                    int np = 0, widest = 0;
                    while (a < items.size() && grp.size() < 64 && np + std::get<2>(items[a]) <= p.pairs_cap) {
                        np += std::get<2>(items[a]);
                        widest = std::max(widest, std::get<2>(items[a]));
                        grp.push_back(items[a++]);
                    }
                    const auto tw = std::chrono::steady_clock::now();
                    for (auto &it : grp) {
                        const int e = std::get<0>(it);
                        if (wjob[e]) {
                            wait_read(*wjob[e]);
                            if (wjob[e]->done.load() == 2) throw std::runtime_error("expert read failed");
                        }
                    }
                    if (p.timing) {
                        const double w = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
                        p.read_wait += w, wait_cut += cout ? w : 0.0;
                    }
                    int *xi_h = p.xi_h, *yi_h = p.yi_h;
                    float *wts_h = p.wts_h;
                    if (p.ring_cap && ring_at + np <= p.ring_cap) {  // STBL_PF_PARTS X: no sync, the pairs after the layer's earlier groups'
                        xi_h = p.ring_xi + ring_at, yi_h = p.ring_yi + ring_at, wts_h = p.ring_wts + ring_at;
                        ring_at += np;
                        static bool said = false;
                        if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS X: the routed-expert groups without a host sync before each (said once)\n");
                        said = true;
                    } else {
                        CK(cudaStreamSynchronize(m->st));  // the pinned pair arrays are rewritten
                        p.mats_used = 0;
                    }
                    // the pairs: input row (position), output row (position * K + rank), routing weight; the ExpertOp's batch
                    std::vector<const uint8_t *> gslot;
                    std::vector<int> gq0, gcnt, gtot;
                    int q = 0;
                    for (auto &[e, a0, cnt] : grp) {
                        gslot.push_back(wslot[e]), gq0.push_back(q), gcnt.push_back(cnt), gtot.push_back((int)by[e].size());
                        for (int t = a0; t < a0 + cnt; t++) {
                            const auto [j, i] = by[e][t];
                            xi_h[q] = j, yi_h[q] = j * K + i, wts_h[q] = wpair[(size_t)j * K + i];
                            q++;
                        }
                    }
                    CK(cudaMemcpyAsync(p.xi, xi_h, q * sizeof(int), cudaMemcpyHostToDevice, m->st));
                    CK(cudaMemcpyAsync(p.yi, yi_h, q * sizeof(int), cudaMemcpyHostToDevice, m->st));
                    CK(cudaMemcpyAsync(p.wts, wts_h, q * sizeof(float), cudaMemcpyHostToDevice, m->st));
                    const ExpertBatch b{(int)grp.size(), widest, q, gslot.data(), gq0.data(), gcnt.data(), gtot.data()};
                    xo.batch(m, p, L.xs, b, c.swiglu_limit, m->st);
                }
            };
            // the pool cannot take this layer's next missing expert (small caches: pool_n = slots / 4): 1 the previous layer's
            // experts that join the cache join it now (this layer's cached experts touched first: none is evicted), the read-ahead
            // not started is dropped; 2 this layer's experts with a slot are run and their pool slots freed, then the reads in
            // flight are waited for and freed. Slower, and the cache keeps other experts after the prefill than with a large pool.
            auto make_room = [&](int e) {
                p.short_free++;
                for (int x : need)
                    if (auto w = m->ec.where.find((uint64_t)il << 32 | (uint32_t)x); w != m->ec.where.end())
                        m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, w->second.second), m->ds_use[w->second.first] = m->ds_tick;
                if (m->evs)
                    for (int x : need)
                        if (auto w = m->ec.where.find((uint64_t)il << 32 | (uint32_t)x); w != m->ec.where.end()) evs_front(m, w->first, w->second.first);
                for (uint64_t key : convert) {
                    adopt(key, keep_prev[(uint32_t)key], use_prev[(uint32_t)key]);
                    if (auto it = pooled.find(key); it != pooled.end()) {  // no room in the cache: back to the pool (its kernels ran)
                        if (p.retain) stale.push_back({key, it->second.first, use_prev[(uint32_t)key]});
                        else pool_free.push_back(it->second.first);
                        pooled.erase(it);
                    }
                }
                convert.clear();
                std::deque<std::shared_ptr<PfReader::Job>> qp;
                {
                    std::lock_guard<std::mutex> lk(rd.mu);
                    qp.swap(rd.qp);
                }
                for (auto &j : qp)
                    if (auto it = pooled.find((uint64_t)j->layer << 32 | (uint32_t)j->e); it != pooled.end() && it->second.second == j)
                        pool_free.push_back(it->second.first), pooled.erase(it), sc_cancel += sched;
                if (queue_read(il, e, false)) return;
                p.short_batch++;
                std::vector<int> got;
                for (int x : need)
                    if (x != e && wslot[x] && !ran[x]) got.push_back(x);
                run(got);
                CK(cudaStreamSynchronize(m->st));
                for (int x : got) {
                    ran[x] = 1;
                    if (!wjob[x]) continue;  // cached
                    wait_read(*wjob[x]);  // (l1's read-only experts: run() did not wait for them)
                    auto it = pooled.find((uint64_t)il << 32 | (uint32_t)x);
                    pool_free.push_back(it->second.first);
                    pooled.erase(it);
                    wjob[x] = nullptr;  // (not kept in the cache)
                }
                for (auto it = pooled.begin(); it != pooled.end();) {  // the other layers' reads: landed or in flight
                    if ((int)(it->first >> 32) == il) {
                        ++it;
                        continue;
                    }
                    wait_read(*it->second.second);
                    pool_free.push_back(it->second.first);
                    it = pooled.erase(it);
                }
                if (!queue_read(il, e, false))
                    throw std::runtime_error("prefill expert pool too small: " + std::to_string(p.pool_n) + " slots (a quarter of the expert " +
                                             "cache's " + std::to_string(m->ec.slots) + "); it needs at least 1: a larger " +
                                             "STBL_CACHE_MAX_GIB, or STBL_PREFILL_LAYERWISE=0");
            };
            if (sched || led)  // STBL_PF_SCHED: the layer's cached experts marked before its first read; STBL_PF_LEDGER: its counts
                for (int e : need) {
                    const uint64_t key = (uint64_t)il << 32 | (uint32_t)e;
                    auto w = m->ec.where.find(key);
                    if (sched) {
                        sc_routed[(size_t)il * E + e] = 1;
                        if (w != m->ec.where.end()) m->ds_use[w->second.first] = m->ds_tick;
                        p.hand_mark[(size_t)il * E + e] |= hand_last && keep_cur[e] ? 3 : 1;  // routed (its last rows)
                    }
                    if (led) {
                        led_routed[(size_t)il * E + e] = 1;
                        const bool was = !p.led_mark.empty() && p.led_mark[(size_t)il * E + e];
                        lt[il]++, lc[il] += w != m->ec.where.end(), lo[il] += was;
                        if (w == m->ec.where.end() && led_early[(size_t)il * E + e]) led_back++;
                    }
                }
            // STBL_PF_PARTS C, planned: this layer is the last that computes every row (pf_cone_full; a split pass computes them all). Once taken,
            // the request's later passes keep it (the rows left out have no state in those layers); not taken, its next pass asks again.
            // Part 1 asks the same there and in each layer after it (cut, pf_cut_from): never both, a planned cone has no part 1.
            const bool ask_cone = p.cone_end == kConePlanned && split >= n && il + 1 < c.layers && p.cone_out[il] < 0 && p.cone_out[il + 1] >= 0;
            if (ask_cone || (cut > 0 && il + 1 >= cut && split >= n)) {
                size_t used = 0;  // (routed by the request so far; none are marked without STBL_PF_SCHED: not taken)
                for (size_t i = 0; sched && i < (size_t)(il + 1) * E; i++) used += p.hand_mark[i] & 1;
                const size_t room = m->ec.where.size() + m->free_slots.size() + (m->ec.slots - m->next_slot) + pool_free.size() + stale.size() + pooled.size();
                if (ask_cone && sched && used >= room) p.cone_end = p.hand_end, pf_cone_say();
                if (ask_cone && p.cone_end < 0) off = c.layers;  // not taken: this pass routes rows in the layers after it
                if (led && ask_cone)
                    fprintf(stderr, "stbl: STBL_PF_LEDGER: a pass of %d positions: STBL_PF_PARTS C %s: layers 0 to %d routed the request to %zu experts, the "
                            "cache has %zu slots\n", n, p.cone_end >= 0 ? "taken" : "not taken", il, used, room);
                const bool was = keep_ahead;
                keep_ahead = !ask_cone && used < room;
                if (led && !ask_cone && (il + 1 == cut || keep_ahead != was))
                    fprintf(stderr, "stbl: STBL_PF_LEDGER: a pass of %d positions: reads ahead no row takes %s from layer %d on: layers 0 to %d routed the "
                            "request to %zu experts, the cache has %zu slots\n", n, keep_ahead ? "kept" : "dropped", std::max(cut, il), il, used, room);
            }
            std::vector<int> rem;  // cluster support: the worker's experts among them
            for (int e : need) {
                const uint64_t key = (uint64_t)il << 32 | (uint32_t)e;
                if (sp && cl_owns(m, il, e)) {
                    rem.push_back(e), ran[e] = 1;
                    continue;
                }
                auto it = m->ec.where.find(key);
                if (it != m->ec.where.end()) {
                    m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, it->second.second);
                    if (m->evs) evs_front(m, key, it->second.first);
                    m->ds_use[it->second.first] = m->ds_tick;  // read by this layer's kernels: take_slot skips it (pool, adopt)
                    wslot[e] = m->ec.mem + (uint64_t)it->second.first * m->ec.slot_bytes;
                    m->ec.hits++;
                    if (led) lh[il]++, lho[il] += !p.led_mark.empty() && p.led_mark[(size_t)il * E + e];
                    if ((p.retain || sched) && m->ev_tail > 0) m->ev_freq[(size_t)il * E + e] += use_cur[e];  // (now not cold)
                    continue;
                }
                auto pq = pooled.find(key);  // read ahead and still queued: now a demand read
                if (pq != pooled.end() && pq->second.second->done.load() == 0) {
                    std::lock_guard<std::mutex> lk(rd.mu);
                    auto f = std::find(rd.qp.begin(), rd.qp.end(), pq->second.second);
                    if (f != rd.qp.end()) rd.qp.erase(f), rd.q.push_back(pq->second.second);
                }
                if (!queue_read(il, e, false)) make_room(e);
                auto &pe = pooled[key];
                wslot[e] = m->ec.mem + (uint64_t)pe.first * m->ec.slot_bytes;
                wjob[e] = pe.second;
                m->ec.misses++;
            }
            // STBL_PF_SCHED: reads ahead still queued that their layer (this one or before) routes no position to: dropped (kept: pf_cut_from)
            if (sched && (il < cut || !keep_ahead)) {
                std::vector<std::shared_ptr<PfReader::Job>> gone;
                {
                    std::lock_guard<std::mutex> lk(rd.mu);
                    for (auto it = rd.qp.begin(); it != rd.qp.end();)
                        if ((*it)->layer <= il && !sc_routed[(size_t)(*it)->layer * E + (*it)->e]) gone.push_back(*it), it = rd.qp.erase(it);
                        else ++it;
                }
                for (auto &j : gone)
                    if (auto it = pooled.find((uint64_t)j->layer << 32 | (uint32_t)j->e); it != pooled.end() && it->second.second == j)
                        m->free_slots.push_back(it->second.first), pooled.erase(it), sc_cancel++;
            }
            // after this layer's cached experts were touched: none is evicted
            for (uint64_t key : convert) adopt(key, keep_prev[(uint32_t)key], use_prev[(uint32_t)key]);
            if (p.retain && !sched) {  // this layer's share of the spare slots: its read experts with the highest use counts
                std::vector<int> cand;
                int kept = 0;
                for (int e : need) {
                    if (!wjob[e]) continue;  // cached already
                    if (keep_cur[e]) kept++;
                    else cand.push_back(e);
                }
                const int rest = c.layers - il;  // this layer and the later ones
                read_all += kept + (int64_t)cand.size();
                // an even share of the slots (or what the later layers will not need), by use count
                std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return use_cur[a] > use_cur[b]; });
                const int64_t future = (int64_t)((double)read_all / (il + 1) * (rest - 1));
                const int64_t quota = std::max<int64_t>(0, std::max(share / rest, share - future) - kept);
                const int64_t take = std::min<int64_t>(quota, (int64_t)cand.size());
                for (int i = 0; i < (int)take; i++) keep_cur[cand[i]] = 2;
                share -= kept + take;
                kept_all += kept + take;
            }
            // read ahead: the next layer's experts that its router, on this layer's FFN input, puts in some position's top
            // K, by how many positions do (only while the pool has room for them besides this layer's); in a long pass every
            // uncached expert of the next two layers, while the pool has room
            if (il + 1 < c.layers && p.ahead > 0 && n >= p.ahead) {
                std::vector<int> cnt(E, 0);
                const int nx_from = std::max(pf_read_from(m, p, il + 1, n, split < n),  // STBL_PF_PARTS l: the rows whose experts the next layer reads
                                             pf_cone_row(m, p, il + 1, n, split < n, true));  // (C: the next layer's rows from its cout)
                const std::vector<float> *bvl_nx = p.vl_mask.empty() ? nullptr : m->recipe->pf_bias_vl(m, il + 1);
                const std::vector<float> &nx_bh0 = m->L[il + 1].bias_h;
                const int ka = pff_k0(K, split < n);  // STBL_PF_PARTS 1: the next layer reads only experts of some row's top k0
                const bool fnr = ka < K;  // (part 1: the key rows' later experts read ahead too)
                const int64_t fend = p.fk_end >= 0 ? p.fk_end : (int64_t)P0 + n;
                auto kaj = [&](int j) { return fnr && pff_key_row((int64_t)P0 + j, fend) ? K : ka; };
                if (ht) {  // STBL_PF_PARTS H: the lists are in (a row's top K by top_k: its first ka are top_k's ka)
                    for (int j = nx_from; j < n; j++)
                        for (int i = 0; i < kaj(j); i++) cnt[tops2[(size_t)j * K + i]]++;
                } else if (p.par > 1 && n >= 256) {
                    std::vector<std::atomic<int>> ac(E);
                    pf_par(p.par, n - nx_from, [&](int j) {
                        j += nx_from;
                        const std::vector<float> &bh = (bvl_nx && p.vl_mask[j]) ? *bvl_nx : nx_bh0;
                        for (int e : top_k(p.scores2_h + (size_t)j * E, bh, E, kaj(j))) ac[e].fetch_add(1, std::memory_order_relaxed);
                    });
                    for (int e = 0; e < E; e++) cnt[e] = ac[e].load();
                } else {
                    for (int j = nx_from; j < n; j++) {
                        const std::vector<float> &bh = (bvl_nx && p.vl_mask[j]) ? *bvl_nx : nx_bh0;
                        for (int e : top_k(p.scores2_h + (size_t)j * E, bh, E, kaj(j))) cnt[e]++;
                    }
                }
                std::vector<int> o(E);
                std::iota(o.begin(), o.end(), 0);
                std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
                const bool planned = p.cone_end == kConePlanned && il + 2 < c.layers && p.cone_out[il + 2] >= 0;  // (C may still leave out rows there)
                if (p.all_n > 0 && n >= p.all_n && !planned && !nx_from && !pf_read_from(m, p, il + 2, n, split < n) &&
                    !pf_cone_row(m, p, il + 2, n, split < n, true)) {
                    for (int e : o)
                        if ((!sched && !avail()) || !queue_read(il + 1, e, true)) break;
                    for (int e = 0; e < E && il + 2 < c.layers; e++)
                        if ((!sched && !avail()) || !queue_read(il + 2, e, true)) break;
                } else {  // (STBL_PF_SCHED: queue_read says when no slot is left for a read ahead)
                    for (int e : o)
                        if (!cnt[e] || (!sched && (int)avail() <= E) || !queue_read(il + 1, e, true)) break;
                }
            }
            pf_mark(m, p, 6);
            if (!rem.empty()) cl_pf_exp_send(m, p, il, split, rem, by, wpair);
            // experts already in place first, then the rest in read order
            std::vector<int> ready, later;
            for (int e : need)
                if (!ran[e]) (wjob[e] && wjob[e]->done.load() == 0 ? later : ready).push_back(e);
            run(ready);
            pf_mark(m, p, 7);
            run(later);
            if (l1) {  // the experts read for the cache, not computed: in before the pass's reader stops (they stay cached, as computed ones)
                const auto tw = std::chrono::steady_clock::now();
                for (int e : need)
                    if (by[e].empty() && wjob[e]) wait_read(*wjob[e]);
                if (p.timing) {
                    const double w = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
                    p.read_wait += w, wait_cut += cout ? w : 0.0;
                }
            }
            if (!rem.empty()) cl_pf_exp_recv(m, p, il);
            if (!drop.empty()) pff_zero_pairs(m, p.eo, drop, c.xw);  // STBL_PF_PARTS 1: the left-out pairs' outputs as zeros for the sum
            pf_mark(m, p, 7);
            // the experts' sum with the shared FFN's output, then the recipe's back half (the stream for the next layer)
            for (int g0 = ofrom / S * S; g0 < n; g0 += S) {  // the pass's sub-chunks, the first from ofrom
                const int j0 = std::max(g0, ofrom), sn = std::min(S, n - g0) - (j0 - g0);
                if (sn <= 0) break;  // (ofrom n: no row)
                const float *wo = L.xop->at == WeightAt::kOnOutput ? wpair.data() + (size_t)j0 * K : nullptr;  // kOnOutput
                const int *ids = pids.empty() ? nullptr : pids.data() + (size_t)j0 * K;
                if (c.xw == c.dim) {
                    op_sum(*l.xop, p.sub_out, nullptr, p.eo + (size_t)j0 * K * c.xw, p.shared + (size_t)j0 * c.dim, wo, ids, sn, K, c.xw, m->st);
                } else {  // LatentMoE: the sum at the experts' width, then the recipe's combine (as moe_sum and expert_combine)
                    op_sum(*l.xop, p.lat, nullptr, p.eo + (size_t)j0 * K * c.xw, nullptr, wo, ids, sn, K, c.xw, m->st);
                    m->recipe->pf_combine(m, p, il, j0, sn);
                }
                m->recipe->pf_back(m, p, il, j0, sn);
            }
            m->recipe->pf_layer_end(m, p, il);
            pf_mark(m, p, 11);
        }
    } catch (...) {
        if (split < n) cl_pf_end(m, P0, n, false);
        finish();
        // the pass's slots are free again, whatever they hold (no read is in flight past finish(); pf_return drains the stream before
        // anything takes one)
        for (auto &kv : pooled) m->free_slots.push_back(kv.second.first);
        for (const Stale &x : stale) m->free_slots.push_back(x.slot);
        for (int s : pool_free) m->free_slots.push_back(s);
        m->recipe->pf_end(m, p, false);
        throw;
    }
    finish();
    m->recipe->pf_end(m, p, true);
    for (int e = 0; e < E && !sched; e++) {  // the last layer's kept experts
        const uint64_t key = (uint64_t)(c.layers - 1) << 32 | (uint32_t)e;
        auto it = pooled.find(key);
        if (keep_cur[e] && it != pooled.end() && it->second.second->done.load() == 1) adopt(key, keep_cur[e], use_cur[e]);
    }
    // the pool's slots go back to the cache holding what they hold (the least recently used end), the rest free
    // (STBL_PF_SCHED: the routed ones, the rest free)
    for (auto &kv : pooled) {
        const bool unrouted = sched && !sc_routed[(size_t)(kv.first >> 32) * E + (uint32_t)kv.first];
        if (unrouted && kv.second.second->done.load() == 1) {  // STBL_PF_SCHED: kept as at the recycling (the reader has stopped)
            hand_keep(kv.first, kv.second.first);
        } else if (kv.second.second->done.load() == 1 && !unrouted) {
            sc_join += sched;
            m->ec.lru.push_back(kv.first);
            m->ec.where[kv.first] = {kv.second.first, std::prev(m->ec.lru.end())};
            if (m->evs) evs_back(m, kv.first, kv.second.first);
            if ((p.retain || sched) && m->ev_tail > 0 && (int)(kv.first >> 32) == c.layers - 1)  // the last layer's: its use counts
                m->ev_freq[(size_t)(kv.first >> 32) * E + (uint32_t)kv.first] += use_cur[(uint32_t)kv.first];
        } else {
            m->free_slots.push_back(kv.second.first);
            sc_drop += sched;
        }
    }
    for (auto it = stale.rbegin(); it != stale.rend(); ++it) {  // the pool's leftovers: the oldest at the very end
        m->ec.lru.push_back(it->key);
        m->ec.where[it->key] = {it->slot, std::prev(m->ec.lru.end())};
        if (m->evs) evs_back(m, it->key, it->slot);
        if (m->ev_tail > 0) m->ev_freq[(size_t)(it->key >> 32) * E + (uint32_t)it->key] += it->use;
    }
    if (p.retain || sched) {  // the pass's cached experts in the LRU order of their last use (the newest at the front), as the decode path
        std::stable_sort(last_use.begin(), last_use.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        for (auto &[pos, key] : last_use)
            if (auto w = m->ec.where.find(key); w != m->ec.where.end()) {
                m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, w->second.second);
                if (m->evs) evs_front(m, key, w->second.first);
            }
    }
    for (int s : pool_free) m->free_slots.push_back(s);
    if (p.timing) {
        // the reads that landed: those of an expert no position of its layer routes to (read ahead for nothing), and those of an
        // expert an earlier pass of this prefill read too (read again)
        std::vector<uint8_t> before((size_t)c.layers * E, 0);
        for (uint64_t key : p.read_prev) before[(size_t)(key >> 32) * E + (uint32_t)key] = 1;
        unsigned long unrouted = 0, again = 0;
        for (const auto &j : issued) {
            if (j->done.load() != 1) continue;
            const size_t at = (size_t)j->layer * E + j->e;
            unrouted += !routed[at], again += before[at];
            p.read_prev.push_back((uint64_t)j->layer << 32 | (uint32_t)j->e);
        }
        const double gb = (double)m->ec.slot_bytes / 1e9;
        fprintf(stderr, "stbl: prefill reads %lu experts (%.1f GB), host waits for them %.2fs; read ahead and routed to by no position %lu "
                "(%.1f GB), read again after an earlier pass %lu (%.1f GB); %.2fs of the waits at the layers the cone cuts\n", (unsigned long)rd.reads,
                rd.reads * gb, p.read_wait, unrouted, unrouted * gb, again, again * gb, wait_cut);
        p.read_wait = 0;
    }
    if (less.layers)  // STBL_PF_PARTS 1
        fprintf(stderr, "stbl: STBL_PF_PARTS 1: %d positions, %ld of %ld pairs left out (routing weight left out a row: mean %.4f, max %.4f); experts a "
                "layer routes to %.1f (some row's top %d) of %.1f (any rank)\n", n, less.dropped, less.pairs,
                less.rows ? less.wsum / less.rows : 0.0, less.wmax, (double)less.u0 / less.layers, pff_k0(c.topk, false), (double)less.uk / less.layers);
    if (less.layers)
        fprintf(stderr, "stbl: STBL_PF_PARTS 1: %d positions, %ld key rows kept whole over %ld layers; experts a layer routes to %.1f (%.1f without "
                "the key rows)\n", n, less.full, less.layers, (double)less.uf / less.layers, (double)less.u0 / less.layers);
    if (sched) kept_all = (int64_t)sc_join, read_all = (int64_t)(sc_join + sc_drop + sc_cancel + hd_kept);  // (STBL_PF_SCHED: what joined the cache)
    if (p.retain)
        fprintf(stderr, "stbl: prefill of %d positions keeps %ld of the %ld experts it read (%ld spare slots, %zu of them cold), "
                "%zu more left in the pool\n", n, (long)kept_all, (long)read_all, (long)share0, cold.size(), stale.size());
    if (sched && (led || p.timing))  // STBL_PF_SCHED (STBL_PF_LEDGER, STBL_PF_TIMING)
        fprintf(stderr, "stbl: STBL_PF_SCHED=1: a pass of %d positions%s: %lu reads joined the cache after their layer, %lu guesses read and not "
                "routed kept at the LRU list's back, %lu reads failed or never read (their slots freed), %lu queued reads ahead dropped at their layer; slots from cached "
                "experts by tier 1/2/3 %lu/%lu/%lu, through take_slot %lu (of at most %d)\n", n, hand_last ? " (the request's last)" : "", sc_join,
                hd_kept, sc_drop, sc_cancel, hd_tier[1], hd_tier[2], hd_tier[3], sc_take, p.pool_n);
    if (sched && (led || p.timing)) {  // STBL_PF_SCHED: where reads ahead stopped short, and who took tier 3's slots
        std::string at;
        for (auto &[ly, left] : ra_stop) at += " " + std::to_string(ly) + ":" + std::to_string(left);
        fprintf(stderr, "stbl: STBL_PF_SCHED=1: reads ahead in a pass of %d positions: refused at %zu layers (layer:take_slot picks left)%s; tier 3's "
                "slots to demand reads/reads ahead %lu/%lu, of them the last decode's only %lu/%lu, the request's last rows' only %lu/%lu, both %lu/%lu\n",
                n, ra_stop.size(), at.empty() ? " none" : at.c_str(), hd_t3[0][0] + hd_t3[0][1] + hd_t3[0][2], hd_t3[1][0] + hd_t3[1][1] + hd_t3[1][2],
                hd_t3[0][0], hd_t3[1][0], hd_t3[0][1], hd_t3[1][1], hd_t3[0][2], hd_t3[1][2]);
    }
    if (led) {  // STBL_PF_LEDGER
        unsigned long t = 0, ca = 0, h = 0, o = 0, ho = 0;
        std::string per;
        for (int il = 0; il < c.layers; il++) {
            t += lt[il], ca += lc[il], h += lh[il], o += lo[il], ho += lho[il];
            per += " " + std::to_string(lt[il]) + "/" + std::to_string(lc[il]) + "/" + std::to_string(lh[il]) + "/" + std::to_string(lo[il]);
        }
        fprintf(stderr, "stbl: STBL_PF_LEDGER: a pass of %d positions: routed %lu (layer, expert) pairs, cached at their layer's routing %lu, hits "
                "%lu; of the routed, cached at the last pass's end %lu (hits among them %lu); cached at the start %lu, of them cached at the last "
                "pass's end %lu (%s); evicted before their layer ran %lu, of them routed later and read %lu; per layer routed/cached/hits/at the "
                "last end:%s\n", n, t, ca, h, o, ho, led_c0, led_s0, p.led_mark.empty() ? "no last pass" : "the last pass's", led_ev, led_back,
                per.c_str());
        p.led_mark.assign((size_t)c.layers * E, 0);
        std::vector<unsigned long> sv(c.layers, 0), sr(c.layers, 0);  // per layer: cached at the pass's end, of them routed in it
        for (auto &kv : m->ec.where)
            if (const int ly = (int)(kv.first >> 32); ly < c.layers) {
                p.led_mark[(size_t)ly * E + (uint32_t)kv.first] = 1;
                sv[ly]++, sr[ly] += led_routed[(size_t)ly * E + (uint32_t)kv.first];
            }
        std::string per2;
        for (int il = 0; il < c.layers; il++) per2 += " " + std::to_string(sv[il]) + "/" + std::to_string(sr[il]);
        fprintf(stderr, "stbl: STBL_PF_LEDGER: a pass of %d positions: per layer cached at the pass's end/of them routed in it:%s\n", n, per2.c_str());
    }
    // the logits of the last position (STBL_PF_PARTS C: a pass of the request whose last row the last layer does not compute has none, nor
    // the drafter's state when the last layer reads no row of it: the request's later passes write the state read after it)
    const bool head = pf_cone_row(m, p, c.layers - 1, n, split < n, true) < n, dft = pf_cone_row(m, p, c.layers - 1, n, split < n, false) < n;
    if (head) m->recipe->pf_final(m, p, n - 1);  // the output head's input into p.xn
    const int scr = head && m->head_screen == 1 && !logits_out ? pf_screened(m, p.xn) : -1;  // STBL_HEAD_SCREEN, no logits asked for
    std::vector<float> lg;
    if (head && scr < 0) {
        stbl_gemv_bf16_n(m->logits, m->head, p.xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, 1, m->st);
        lg = to_host(m, m->logits, c.vocab);
        if (logits_out) memcpy(logits_out, lg.data(), lg.size() * 4);
    }
    // positions done; the drafter's state of them (DSpark: the draft windows of the last positions)
    m->undo.clear(), m->undo_used = 0, m->batch_n = 0;
    m->rec_pend = 0;  // kRecurrent: the pass folded the last forward's positions and committed its own
    if (m->drafter && dft) m->drafter->pf_end(m, p, n);
    if (split < n) cl_pf_end(m, P0, n, true);  // cluster support: the worker's sequence moves with the head's
    m->pos = P0 + n;
    m->batch_pos0 = m->pos;
    if (!head) return 0;  // (C: not the request's last pass; prefill takes the last pass's token)
    return scr >= 0 ? scr : (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
}

int pf_auto_cap(stbl_model *m, PfState &p, int n);  // STBL_PREFILL_MAX=auto: core/pf_auto.cu (else p.cap)
void pf_auto_line(stbl_model *m, PfState &p, int ctx);

// STBL_PF_SCHED: a prefill request of n positions from m->pos starts (before pf_borrow moves slots): its end, its marks cleared, the cached
// experts the decode path read since the last request marked, its slot order chosen (hand_pool); one that starts at the last call's end
// with no decode call since (ds_tick unchanged) goes on with that request's marks and order, its last rows' no longer the last
__attribute__((noinline)) void pf_hand_begin(stbl_model *m, PfState &p, int n) {
    if (!pf_sched(m) && !p.hand_pool) return;  // (hand_pool: the last request's choice, pf_sched's other terms held)
    const int L = m->c.layers, E = m->c.experts;
    const bool cont = m->ds_tick == p.hand_tick && m->pos == p.hand_end && p.hand_mark.size() == m->xg.size() * E;
    p.hand_end = m->pos + n;
    if (cont) {
        for (uint8_t &b : p.hand_mark) b &= (uint8_t)~2;
        return;
    }
    const int room = pf_room(m, p, n);
    p.hand_pool = room < 0;
    fprintf(stderr, "stbl: prefill of %d positions: %s (%d slots to spare for reads ahead at the tightest layer)\n", n,
            p.hand_pool ? "the expert pool, the cache is too small for the one slot order" : "the one slot order", room);
    p.hand_mark.assign(m->xg.size() * E, 0);
    for (auto &kv : m->ec.where)
        if (const uint32_t u = m->ds_use[kv.second.first]; (int)(kv.first >> 32) < L && u > p.hand_tick && u <= m->ds_tick)
            p.hand_mark[(size_t)(kv.first >> 32) * E + (uint32_t)kv.first] |= 4;
}
// the request ends (after pf_return): the decode path's reads from here on; STBL_PF_LEDGER: a line of what the cache hands over
__attribute__((noinline)) void pf_hand_end(stbl_model *m, PfState &p) {
    if (!pf_sched(m) && !p.hand_pool) return;
    p.hand_tick = m->ds_tick;  // (the pool's requests too: the next one marks what the decode path reads from here, not what this one read)
    if (!pf_ledger() || p.hand_pool) return;
    const int L = m->c.layers, E = m->c.experts;
    unsigned long q[4] = {0, 0, 0, 0}, dec = 0, dec_kept = 0, guess = 0;
    for (uint8_t b : p.hand_mark) dec += (b & 4) != 0;
    for (auto &kv : m->ec.where) {
        const int ly = (int)(kv.first >> 32);
        if (ly >= L) continue;
        const uint8_t b = p.hand_mark[(size_t)ly * E + (uint32_t)kv.first];
        q[std::min(3, ly * 4 / L)]++, dec_kept += (b & 4) != 0, guess += (b & 9) == 8;
    }
    fprintf(stderr, "stbl: STBL_PF_SCHED=1: handed over to the decode path: cached per quarter of layers %lu/%lu/%lu/%lu, empty slots %ld, "
            "the last decode's experts kept %lu of %lu, guesses kept %lu\n", q[0], q[1], q[2], q[3],
            (long)m->free_slots.size() + (m->ec.slots - m->next_slot), dec_kept, dec, guess);
}

int prefill(stbl_model *m, const int *tokens, int n, float *logits) {
    PfState *p = m->lwp;
    if (m->pos + n > m->ctx) throw std::runtime_error("context full");
    for (int j = 0; j < n; j++)
        if (tokens[j] < 0 || tokens[j] >= m->c.vocab) throw std::runtime_error("token out of range");
    if (!p || n < p->min_n) {  // the decode path, eight positions per forward
        std::vector<float> lg((size_t)kMaxPos * m->c.vocab);
        int next[kMaxPos], last = -1;
        for (int a = 0; a < n; a += kMaxPos) {
            const int cnt = std::min(kMaxPos, n - a);
            forward(m, tokens + a, cnt, a + cnt == n && logits ? lg.data() : nullptr, next);
            last = next[cnt - 1];
            if (a + cnt == n && logits) memcpy(logits, lg.data() + (size_t)(cnt - 1) * m->c.vocab, (size_t)m->c.vocab * 4);
        }
        return last;
    }
    if (m->drafter) m->drafter->flush(m);  // the last forward's positions, if any
    pf_settle(m);
    pf_hand_begin(m, *p, n);  // STBL_PF_SCHED: the request's marks
    pf_cone_plan(m, *p, n);  // STBL_PF_PARTS C (before the slots are borrowed: it may refuse STBL_PF_CED; pf_return ends it)
    p->fk_end = m->pos + n;  // STBL_PF_PARTS 1: the request's last rows
    const int cap = pf_auto_cap(m, *p, n);
    pf_borrow(m, *p, std::min(cap, n));
    p->read_prev.clear();  // (STBL_PF_TIMING's)
    int last = -1;
    try {
        for (int a = 0; a < n; a += cap) {
            const int cnt = std::min(cap, n - a);
            last = pf_pass(m, *p, tokens + a, cnt, a + cnt == n ? logits : nullptr);
        }
    } catch (...) {
        pf_return(m, *p);
        throw;
    }
    pf_return(m, *p);
    pf_hand_end(m, *p);
    if (p->keys) pf_keys_line(m, n);  // STBL_PF_KEYS
    if (p->timing) {
        const char *nm[8] = {"engram/hc", "attn products", "compressor/indexer", "sparse attn", "wo/ffn in/shared/moe sum",
                             "sync", "routing/reads queued", "experts"};
        fprintf(stderr, "stbl: prefill %d positions:", n);
        for (int i = 0; i < 8; i++) fprintf(stderr, " %s %.2fs", nm[i], p->t[i]);
        fprintf(stderr, "\n");
        std::fill(p->t, p->t + 8, 0.0);
        const char *nm2[21] = {"hc pre+norm (attn)", "attn products", "compressor/indexer", "sparse attn", "other dense", "sync", "routing/reads queued", "experts", "hb store", "routers", "shared expert", "moe sum/back", "input from hb", "engram", "mixes (attn)", "rope+quant of attn out", "wo_a", "wo_b", "hc_post", "mixes (ffn)", "hc pre+norm (ffn)"};
        fprintf(stderr, "stbl: prefill %d positions, parts:", n);  // a line of its own: the line above is read by scripts
        for (int i = 0; i < 21; i++) fprintf(stderr, " %s %.2fs |", nm2[i], p->t2[i]);
        fprintf(stderr, "\n");
        std::fill(p->t2, p->t2 + 21, 0.0);
    }
    return last;
}

int prefill_vl(stbl_model *m, const int *tokens, int n, const uint16_t *img_embeds, const int *img_pos, int n_img,
               float *logits) {
    if (n_img <= 0) return prefill(m, tokens, n, logits);
    if (!img_embeds || !img_pos) throw std::runtime_error("vision prefill: null image buffers");
    PfState *p = m->lwp;
    if (!p) throw std::runtime_error("vision prefill requires layer-wise prefill (STBL_PREFILL_LAYERWISE!=0)");
    if (m->pos + n > m->ctx) throw std::runtime_error("context full");
    for (int j = 0; j < n; j++)
        if (tokens[j] < 0 || tokens[j] >= m->c.vocab) throw std::runtime_error("token out of range");
    for (int k = 0; k < n_img; k++) {
        if (img_pos[k] < 0 || img_pos[k] >= n) throw std::runtime_error("vision prefill: img_pos out of range");
        if (k > 0 && img_pos[k] <= img_pos[k - 1]) throw std::runtime_error("vision prefill: img_pos must be strictly ascending");
    }
    if (m->drafter) m->drafter->flush(m);
    pf_settle(m);
    pf_hand_begin(m, *p, n);  // STBL_PF_SCHED: the request's marks
    pf_cone_plan(m, *p, n);  // STBL_PF_PARTS C (before the slots are borrowed: it may refuse STBL_PF_CED; pf_return ends it)
    p->fk_end = m->pos + n;  // STBL_PF_PARTS 1: the request's last rows
    const int cap = pf_auto_cap(m, *p, n);
    pf_borrow(m, *p, std::min(cap, n));
    p->read_prev.clear();  // (STBL_PF_TIMING's)
    int last = -1;
    uint8_t *d_mask = nullptr;
    auto clear_vl = [&] {
        p->vl_embeds = nullptr;
        p->vl_pos = nullptr;
        p->vl_n = 0;
        p->vl_mask.clear();
        p->vl_mask_d = nullptr;
        if (d_mask) { cudaFree(d_mask); d_mask = nullptr; }
    };
    try {
        int k = 0;
        for (int a = 0; a < n; a += cap) {
            const int cnt = std::min(cap, n - a);
            const int k0 = k;
            while (k < n_img && img_pos[k] < a + cnt) k++;
            const int k1 = k;
            std::vector<int> loc_pos;
            if (k1 > k0) {
                loc_pos.resize(k1 - k0);
                p->vl_mask.assign(cnt, 0);
                for (int i = k0; i < k1; i++) {
                    const int lp = img_pos[i] - a;
                    loc_pos[i - k0] = lp;
                    p->vl_mask[lp] = 1;
                }
                if (d_mask) { cudaFree(d_mask); d_mask = nullptr; }
                CK(cudaMalloc(&d_mask, (size_t)cnt));
                CK(cudaMemcpyAsync(d_mask, p->vl_mask.data(), (size_t)cnt, cudaMemcpyHostToDevice, m->st));
                p->vl_embeds = img_embeds + (size_t)k0 * m->c.dim;
                p->vl_pos = loc_pos.data();
                p->vl_n = k1 - k0;
                p->vl_mask_d = d_mask;
            } else {
                p->vl_embeds = nullptr;
                p->vl_pos = nullptr;
                p->vl_n = 0;
                p->vl_mask.clear();
                p->vl_mask_d = nullptr;
            }
            last = pf_pass(m, *p, tokens + a, cnt, a + cnt == n ? logits : nullptr);
        }
        clear_vl();
    } catch (...) {
        clear_vl();
        pf_return(m, *p);
        throw;
    }
    pf_return(m, *p);
    pf_hand_end(m, *p);
    if (p->keys) pf_keys_line(m, n);
    if (p->timing) {
        const char *nm[8] = {"engram/hc", "attn products", "compressor/indexer", "sparse attn", "wo/ffn in/shared/moe sum",
                             "sync", "routing/reads queued", "experts"};
        fprintf(stderr, "stbl: prefill_vl %d positions (%d image):", n, n_img);
        for (int i = 0; i < 8; i++) fprintf(stderr, " %s %.2fs", nm[i], p->t[i]);
        fprintf(stderr, "\n");
        std::fill(p->t, p->t + 8, 0.0);
    }
    return last;
}
