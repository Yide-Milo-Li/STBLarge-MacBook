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
// l in the last layer's second stage (routing, the routed experts, their sum, pf_back), STBL_PF_L1: 1 (not set) only the pass's last row is
// computed, the experts of its last p.keep rows (from pf_need_from's) are still read and stay cached for the decode path; 2 only the last row's
// experts are read and kept (to measure); 0 every row from pf_need_from's, as its first stage.
int pf_l1_mode() {
    static const int v = [] {
        const char *e = getenv("STBL_PF_L1");
        return e && e[0] ? (atoi(e) == 0 ? 0 : atoi(e) == 2 ? 2 : 1) : 1;
    }();
    return v;
}
// The first row whose second-stage output layer il computes (0: every row).
int pf_out_from(stbl_model *m, const PfState &p, int il, int n, bool split) {
    return !pf_last_on(m, p, il, split) ? 0 : pf_l1_mode() ? n - 1 : pf_need_from(m, p, il, n, split);
}
// The first row whose routed experts layer il reads (0: every row); the reads ahead into it count the rows from here.
int pf_read_from(stbl_model *m, const PfState &p, int il, int n, bool split) {
    if (!pf_last_on(m, p, il, split)) return 0;
    const int lrow = pf_need_from(m, p, il, n, split), mode = pf_l1_mode();
    return mode == 0 ? lrow : mode == 2 ? n - 1 : std::max(lrow, std::min(n - 1, n - p.keep));
}

// STBL_PF_PARTS C (or STBL_PF_CONE, in every mode): 0 off; 1 each layer only the rows read later, the rows of a sub-chunk run only for the
// window of the rows after it through pf_front (its calls as they are); 2 those through pf_split_ctx (the recipe's, when it has one).
int pf_cone_mode() {
    static const int env = [] {
        const char *e = getenv("STBL_PF_CONE");
        if (!e || !e[0]) return -1;
        if (strcmp(e, "0") && strcmp(e, "1") && strcmp(e, "2"))
            throw std::runtime_error(std::string("STBL_PF_CONE=") + e + ": 0 (off), 1 (on) or 2 (on, the window rows through pf_split_ctx)");
        return atoi(e);
    }();
    return env >= 0 ? env : pff_part(kPfpCone) ? 1 : 0;
}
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
// A prefill request of n positions from m->pos: its cone (PfState::cone_*). Going back from the last layer, whose output the request reads at
// its last max(1, p.keep) positions (the rows whose experts stay cached), each layer's input at Recipe::pf_cone of its output (and at the draft
// head's rows), the layer before's output there, until a layer reads every position. Off (cone_end -1) without it, with a dump, or when the
// recipe keeps every row. Z: a layer Recipe::pf_trunc truncates to t rows reads them, not what pf_cone gives (still every row where pf_cone
// does); ced_floor = the request's end less t when that is past its start (else every row is computed and nothing is truncated).
void pf_cone_plan(stbl_model *m, PfState &p, int n) {
    p.cone_end = -1, p.ced_floor = -1;
    const int ced = pf_ced_mode();
    if ((!pf_cone_mode() && !ced) || m->dump_moe || m->dump_attn || p.dump) return;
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
    if (!said && any) fprintf(stderr, "stbl: STBL_PF_PARTS C: each layer only the rows later layers, the state and the heads read (said once)\n");
    if (!said && !any) fprintf(stderr, "stbl: STBL_PF_PARTS C: %s reads every row of every layer: no cone (said once)\n", m->recipe->name());
    said = true;
    if (ced && !said_z && tz)
        fprintf(stderr, "stbl: STBL_PF_PARTS Z: from layer %d on, a request's last %d positions only, each window from the first of them (STBL_PF_CED=%d; "
                "changes the output; said once)\n", z0, tz, ced);
    if (ced && !said_z && !tz) fprintf(stderr, "stbl: STBL_PF_PARTS Z: %s truncates no layer: not truncated (STBL_PF_CED=%d; said once)\n", m->recipe->name(), ced);
    said_z = said_z || ced;
    if (any) p.cone_end = m->pos + n;
    if (any && tz && n > tz) p.ced_floor = m->pos + n - tz;
}
// C: the pass's first row (0 .. n; n: none) of layer il whose input (out false) / output (out true) the request reads; 0 without the cone.
int pf_cone_row(const stbl_model *m, const PfState &p, int il, int n, bool split, bool out) {
    if (p.cone_end < 0 || split || il >= m->c.layers) return 0;
    const int t = (out ? p.cone_out : p.cone_in)[il];
    return t < 0 ? 0 : (int)std::max<int64_t>(0, std::min<int64_t>(n, p.cone_end - t - m->pos));
}

// STBL_PF_PARTS X: the routed-expert groups without the host sync before each, when the recipe's groups take it (Recipe::pf_group_async):
// a layer's groups write their pairs one after another into a pinned ring of their own (PfState::ring_*, a layer's pairs at most), so no
// group rewrites what an earlier group's copies read; the next layer's start syncs (pf_sync) before the ring is written again.
// STBL_PF_X_SYNC=1: the sync before each group as without it.
bool pf_x_async(stbl_model *m) {
    static const int env = [] {
        const char *e = getenv("STBL_PF_X_SYNC");
        if (!e || !e[0]) return 0;
        if (strcmp(e, "0") && strcmp(e, "1")) throw std::runtime_error(std::string("STBL_PF_X_SYNC=") + e + ": 0 (no sync before each group) or 1");
        return atoi(e);
    }();
    return pff_part(kPfpKxr) && !env && m->recipe->pf_group_async(m);
}

// STBL_PF_FAR=D (D >= 2; not set or 0: off), with C: the experts of the layers whose rows the cone cuts, read ahead from far. Layer t's
// router runs on layer g's FFN input at t's rows, g = t - D (STBL_PF_FAR_CLAMP=1, the default: no later than the layer before the pass's first
// such layer; 0: t - D); each row's top STBL_PF_FAR_K (not set: the model's top k) of those scores, the experts by how many rows pick them,
// are read into spare slots (free or never used: no cached expert dropped, no pool slot taken) behind every other read, until none is spare.
// A guess only picks what to read: a missed expert is read when its layer routes to it, a guessed one it does not route to is not computed.
// STBL_PF_FAR=D1,D2,... (at most 4): each layer guessed at each distance in turn, the later guesses adding what the earlier did not read.
// STBL_PF_FAR_EVICT=u (u > 0; not set or 0: spare slots only): with no spare slot, a far read takes a cached expert's slot (pf_far_cold).
// STBL_PF_FAR_BUSY=b (b > 0; not set or 0: always): a layer queues its guesses only while the pass's expert reads so far ran at no more than b
// of the drive's speed (calib.json's): reads ahead from far only fill the drive's idle time.
// STBL_PF_FAR_GATE=b (b >= 0; not set: no such gate; not with STBL_PF_FAR_BUSY): a layer guesses only while the cache has no spare slot past
// the reserve and STBL_PF_FAR_EVICT can take cold ones (the guesses then save reads the full cache would make), or (b > 0) while the pass's
// expert reads so far but the far ones ran at no more than b of the drive's speed (idle time to fill).
// STBL_PF_FAR_EARLY=1: the gate (BUSY or GATE) decides at the guessing layer's start, before its routers run for the guesses: a layer held
// back computes no scores (0, not set: at the guesses, after the scores, as before).
// STBL_PF_FAR_SPREAD=1 (one distance D): the pass's T guessed layers, the k-th of them (layer order) guessed at layer c0 - D + floor(k D / T)
// (c0: the first of them): their reads spread evenly over the D layers before c0, each guessed once, instead of clamping every layer past
// c0 + D - 1 onto layer c0 - 1.
// STBL_PF_FAR_STALE=1 (with STBL_PF_RETAIN): a far read its layer has run goes with the pool's leftovers (stale, joining the cache at the
// pass's end unless the pool takes its slot), as the pool read it saved would have; 0, not set: its slot back to the free list.
struct PfFar {
    int d = 0, clamp = 1, k = 0;  // d: the first distance (0: off)
    std::vector<int> ds;          // the distances
    std::string list;             // as the lines print them
    double evict = 0, busy = 0;
    double gate = 0;
    bool gate_on = false;
    int early = 0, spread = 0, stale = 0;
};
const PfFar &pf_far() {
    static const PfFar f = [] {
        PfFar r;
        auto num = [](const char *k, int lo, int &v) {
            const char *e = getenv(k);
            if (!e || !e[0]) return;
            char *end = nullptr;
            const long x = strtol(e, &end, 10);
            if (*end || x < lo || x > 4096) throw std::runtime_error(std::string(k) + "=" + e + ": a whole number from " + std::to_string(lo));
            v = (int)x;
        };
        auto real = [](const char *k, double &v) {
            const char *e = getenv(k);
            if (!e || !e[0]) return;
            char *end = nullptr;
            const double x = strtod(e, &end);
            if (*end || !(x >= 0) || x > 1e6) throw std::runtime_error(std::string(k) + "=" + e + ": a number from 0");
            v = x;
        };
        if (const char *e = getenv("STBL_PF_FAR"); e && e[0]) {
            const std::string s = e, bad = std::string("STBL_PF_FAR=") + e +
                                         ": 0 (off), or distances of 2 or more layers (1 is the next layer's read ahead), at most 4, comma separated";
            for (size_t a = 0; a <= s.size();) {
                const size_t b = std::min(s.find(',', a), s.size());
                char *end = nullptr;
                const std::string t = s.substr(a, b - a);
                const long x = strtol(t.c_str(), &end, 10);
                if (t.empty() || *end || x < 0 || x > 4096 || x == 1 || (x == 0 && s != "0") || r.ds.size() >= 4) throw std::runtime_error(bad);
                if (x) r.ds.push_back((int)x), r.list += (r.list.empty() ? "" : ",") + std::to_string(x);
                a = b + 1;
            }
            r.d = r.ds.empty() ? 0 : r.ds[0];
        }
        num("STBL_PF_FAR_CLAMP", 0, r.clamp);
        num("STBL_PF_FAR_K", 1, r.k);
        real("STBL_PF_FAR_EVICT", r.evict);
        real("STBL_PF_FAR_BUSY", r.busy);
        r.clamp = r.clamp != 0;
        if (const char *e = getenv("STBL_PF_FAR_GATE"); e && e[0]) r.gate_on = true, real("STBL_PF_FAR_GATE", r.gate);
        num("STBL_PF_FAR_EARLY", 0, r.early);
        num("STBL_PF_FAR_SPREAD", 0, r.spread);
        num("STBL_PF_FAR_STALE", 0, r.stale);
        r.early = r.early != 0, r.spread = r.spread != 0, r.stale = r.stale != 0;
        if (r.gate_on && r.busy > 0) throw std::runtime_error("STBL_PF_FAR_GATE and STBL_PF_FAR_BUSY: one gate or the other");
        if (r.spread && r.ds.size() > 1) throw std::runtime_error("STBL_PF_FAR_SPREAD=1: one distance in STBL_PF_FAR");
        return r;
    }();
    return f;
}
// STBL_PF_TAKE_DONE=1 (0, not set: off): the pool's slots taken from the cache (take_slot's) are those of the cached experts of the layers
// the pass has run, the coldest first (their decayed use counts; ties: the least recently used first; not one the current kernels read),
// take_slot's own choice only when none is left: no expert of a layer still to run is evicted for the pass's reads. Not with STBL_SLOT_POOLS
// or without decay counts (STBL_EVICT_TAIL 0).
bool pf_take_done() {
    static const bool on = [] {
        const char *e = getenv("STBL_PF_TAKE_DONE");
        if (!e || !e[0]) return false;
        if (strcmp(e, "0") && strcmp(e, "1")) throw std::runtime_error(std::string("STBL_PF_TAKE_DONE=") + e + ": 0 (off) or 1");
        return e[0] == '1';
    }();
    return on;
}
// STBL_PF_SCHED=1 (0, not set: off): the prefill's slots and reads on one queue each, as the decode path's coordinator keeps them.
// Slots: a free or never used one first, then the cached experts whose next use is after the pass -- those of the layers it has run
// and the current layer's that it does not route -- the coldest first (decayed use counts at the request's end; ties: the least
// recently used first), then take_slot's own choice (at most STBL_PF_POOL of these a pass): every read the pass makes takes its slot
// there, far reads too (STBL_PF_FAR_EVICT: below its count). A layer's cached experts are marked (none of its reads takes their
// slots) before its first read. A read joins the cache once its layer has run, with its use count over the pass, at the LRU list's
// front (no pool of slots kept apart, no KEEP / RETAIN quotas: what stays is what that order leaves); a read ahead or far read its
// layer routes to no position goes back to the free slots, and a queued one is dropped there. Far reads queue in their layers' order
// (the nearest first, after the demand reads and the next layer's); the reader keeps reads ahead and far reads to at most half of its
// reads in flight (core/prefill.cu). pf_borrow moves the run's warmer experts into free or colder slots outside it instead of dropping them. Only which experts are read, when and into which slot change, never what is computed.
// Not with STBL_SLOT_POOLS or without decay counts (STBL_EVICT_TAIL 0): off then. With STBL_PF_TAKE_DONE: this.
bool pf_sched() {
    static const bool on = [] {
        const char *e = getenv("STBL_PF_SCHED");
        if (!e || !e[0]) return false;
        if (strcmp(e, "0") && strcmp(e, "1")) throw std::runtime_error(std::string("STBL_PF_SCHED=") + e + ": 0 (off) or 1");
        return e[0] == '1';
    }();
    return on;
}
// STBL_PF_SCHED_PRIO=1 (with STBL_PF_SCHED=1; 0, not set: off): in the global demand queue the prefill's demand pieces go before the
// first queued piece of its reads ahead and far reads, each class in its own order, and a guess its layer routes while its pieces wait
// moves up the same way (core/prefill.cu pf_submit_ahead); reads ahead and far reads hold at most about half of the reads in flight
// counted in pieces (in place of half of the experts). STBL_PF_SCHED_USE=1 (with STBL_PF_SCHED=1): a hit adds its use count over the
// pass with STBL_PF_RETAIN=0 too, as a read that joins the cache does.
static int pf_sched_sub(const char *k) {
    const char *e = getenv(k);
    if (!e || !e[0]) return 0;
    if (strcmp(e, "0") && strcmp(e, "1")) throw std::runtime_error(std::string(k) + "=" + e + ": 0 (off) or 1");
    return e[0] == '1';
}
bool pf_sched_prio() {
    static const bool on = pf_sched_sub("STBL_PF_SCHED_PRIO");
    return on;
}
bool pf_sched_use() {
    static const bool on = pf_sched_sub("STBL_PF_SCHED_USE");
    return on;
}
// STBL_PF_SCHED_HAND=1 (with STBL_PF_SCHED=1; 0, not set: off): what a prefill request hands over to the decode path. Every slot the
// prefill takes comes from one order -- a free or never used slot; then of the cached experts whose next use is after the pass (the
// queue's above), tier 1 those this request (every pass of the prefill call) has not routed and the decode path has not read since the
// last prefill request, tier 2 those it has routed, tier 3 those the decode path read since the last prefill request and those its last
// p.keep rows route (its last pass), each tier the coldest first; then take_slot's own choice (at most STBL_PF_POOL a pass). Demand reads
// take from all of it; reads ahead and far reads only a free slot or tier 1 (none left: not read). A guess read and not routed stays
// cached at the LRU list's back with its count 0 (tier 1: the first a later read takes), instead of its slot going back to the free
// ones; one dropped unread frees its slot. Far reads keep no reserve for the lazy pool's slots (there is none), only a layer's E free.
// 2: the same without the decode path's tier (only the last rows' in tier 3). 3: as 1, reads ahead (the next layer's) also from tier 2.
// 4: as 1, a kept guess at the LRU list's front (the last of its tier and count to go). The decode path's reads are those of slots whose
// ds_use is past the last prefill request's ds_tick (PfState::hand_tick); a prefill call that starts where the last one ended with no
// decode call in between (a prompt fed in pieces) goes on with the same request. Only which experts are read and kept, never what is
// computed. With STBL_PF_LEDGER a line per prefill call of what it handed over.
int pf_sched_hand() {
    static const int v = [] {
        const char *e = getenv("STBL_PF_SCHED_HAND");
        if (!e || !e[0]) return 0;
        if (strcmp(e, "0") && strcmp(e, "1") && strcmp(e, "2") && strcmp(e, "3") && strcmp(e, "4"))
            throw std::runtime_error(std::string("STBL_PF_SCHED_HAND=") + e + ": 0 (off), 1, 2 (no decode tier), 3 (reads ahead from tier 2 too) or "
                                     "4 (kept guesses at the LRU list's front)");
        return atoi(e);
    }();
    return v;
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
// STBL_PF_FAR: the score rows of a prefill whose passes take at most N positions (0: off), and each layer's first one (at): a layer of the
// cone (C) after the first layer has at most min(N, its cone_out) rows in a pass.
size_t pf_far_rows(const stbl_model *m, const PfState &p, int N, std::vector<size_t> &at) {
    at.assign(m->c.layers, SIZE_MAX);
    if (!pf_far().d || p.cone_end < 0) return 0;
    size_t r = 0;
    for (int t = 1; t < m->c.layers; t++)
        if (p.cone_out[t] >= 0 && m->L[t].kind == LayerKind::kMoE) at[t] = r, r += (size_t)std::min(N, p.cone_out[t]);
    return r;
}
// STBL_PF_FAR: per layer g of a pass of n positions the layers whose experts g's FFN input guesses, in order (empty: none): a layer t with a
// row in this pass at its output (from pf_cone_row) and a place for its scores (far_at), at each distance D, g = t - D (clamped as above), a
// MoE layer before t; t at most once per g. STBL_PF_FAR_SPREAD: the k-th such layer of T at g = c0 - D + floor(k D / T) instead.
std::vector<std::vector<int>> pf_far_src(const stbl_model *m, const PfState &p, int n, bool split) {
    std::vector<std::vector<int>> by(m->c.layers);
    const PfFar &f = pf_far();
    if (!f.d || !p.far_h || split) return by;
    std::vector<int> ts;  // the pass's such layers (ts[0]: c0)
    for (int t = 1; t < m->c.layers; t++)
        if (p.far_at[t] != SIZE_MAX && pf_cone_row(m, p, t, n, split, true) < n) ts.push_back(t);
    for (size_t k = 0; k < ts.size(); k++) {
        const int t = ts[k], c0 = ts[0];
        for (int d : f.ds) {
            const int g = std::max(0, f.spread ? c0 - d + (int)((long)k * d / (long)ts.size()) : f.clamp ? std::min(t - d, c0 - 1) : t - d);
            if (g < t && m->L[g].kind == LayerKind::kMoE && (by[g].empty() || by[g].back() != t)) by[g].push_back(t);
        }
    }
    return by;
}
// STBL_PF_FAR: a slot for a read far ahead, free or never used (-1: none); it goes back to the free slots unread, or with the pool once read.
int pf_far_slot(stbl_model *m) {
    if (m->sp) return sp_free(m, m->sp->big);  // STBL_SLOT_POOLS: the largest slots, free
    if (!m->free_slots.empty()) {
        const int s = m->free_slots.back();
        m->free_slots.pop_back();
        return s;
    }
    return m->next_slot < m->ec.slots ? m->next_slot++ : -1;
}
// STBL_PF_FAR_EVICT=u: the cached experts whose slots far reads may take, the coldest first (ties: the least recently used first), into out:
// those of a MoE layer before il (the pass ran their kernels and routes them no more) whose decayed use count at clock (the request's end) is
// below u -- the eviction's own score, ev_freq over exp((clock - ev_pos0) / ev_half): the uses it expects in the next ev_half positions.
// A guess read saves a read now with the chance it hits; a slot taken costs a read later with the chance its expert is used again: u is where
// the two meet (the coordinator's knob). None without decay counts (STBL_EVICT_TAIL 0) or with STBL_SLOT_POOLS.
void pf_far_cold(const stbl_model *m, int il, double u, int64_t clock, std::vector<std::pair<double, uint64_t>> &out) {
    out.clear();
    if (!(u > 0) || m->ev_tail <= 0 || m->sp) return;
    const int E = m->c.experts;
    const double f = exp(-(double)(clock - m->ev_pos0) / m->ev_half);
    for (auto it = m->ec.lru.rbegin(); it != m->ec.lru.rend(); ++it) {
        const int layer = (int)(*it >> 32);
        if (layer >= il || m->L[layer].kind != LayerKind::kMoE) continue;
        const double s = m->ev_freq[(size_t)layer * E + (uint32_t)*it] * f;
        if (s < u) out.push_back({s, *it});
    }
    std::stable_sort(out.begin(), out.end(), [](const std::pair<double, uint64_t> &a, const std::pair<double, uint64_t> &b) { return a.first < b.first; });
}
// STBL_PF_FAR_EVICT: the next one's slot of pf_far_cold's list from next (-1: none left, or the cache would keep no more than the lazy pool's
// slots still to take and two layers' experts: the pool's take_slot always finds one to evict); the expert leaves the cache as spare() drops
// a cold one. warmest: the highest score taken.
int pf_far_evict(stbl_model *m, const std::vector<std::pair<double, uint64_t>> &cold, size_t &next, int pool_left, double &warmest) {
    while (next < cold.size() && (long)m->ec.where.size() - 1 > (long)pool_left + 2L * m->c.experts) {
        const uint64_t key = cold[next++].second;
        auto w = m->ec.where.find(key);
        if (w == m->ec.where.end() || m->ds_use[w->second.first] == m->ds_tick) continue;  // gone, or read by the current call's kernels
        trace_ev(m, 'V', (int)(key >> 32), (int)(uint32_t)key);
        const int s = w->second.first;
        m->ec.lru.erase(w->second.second);
        m->ec.where.erase(w);
        if (m->evs) evs_drop(m, key);
        warmest = std::max(warmest, cold[next - 1].first);
        return s;
    }
    return -1;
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
        if (!th.joinable()) th = std::thread([this] { loop(); });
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
};

// Stage 2's routing of rows lrow .. n - 1 of layer il into by, wpair, pids, routes, keep_cur, ub and rdx, as pf_pass's plain loop, for
// STBL_PF_PARTS 1 (k0 < K) and STBL_PF_ROUTE_DIAG. A pair (j, i) of rank i >= k0 stays only when its expert is in some row's top k0 (so the
// layer reads no expert outside the union of the top k0s over the routed rows); the kept pairs' weights by the model's rule over the kept
// experts (route_sum with the left-out ones' scores as zeros), a left-out pair's weight 0 and its output row j * K + i into drop (zeroed before
// the sum). With l1 (STBL_PF_PARTS l on the last layer) as the plain loop: every routed row's kept pairs into ub, the kept experts of the rows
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
    const bool diag = pff_route_diag_on();
    const bool last1 = l1 && pf_l1_mode() == 2;  // STBL_PF_L1=2: the last row's experts alone kept
    std::vector<double> sh_top(K, 0.0), sh_oea(K, 0.0);  // (diag) the shares left out, summed over the rows, by r
    std::vector<float> tmp(E, 0.f);
    drop.clear();
    for (int j = lrow; j < n; j++) {
        const float *sc = p.scores_h + (size_t)j * E;
        const int *order = ord.data() + (size_t)j * K;
        bool kp[64];
        int nk = 0;
        for (int i = 0; i < K; i++) {
            kp[i] = i < k0 || minr[order[i]] < k0;
            nk += kp[i];
            tmp[order[i]] = kp[i] ? sc[order[i]] : 0.f;
        }
        if (last1 ? j == n - 1 : j >= n - p.keep)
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
        const float sum = route_sum(c.router, tmp.data(), order, K);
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

// One pass: positions m->pos .. m->pos + n - 1. Returns the greedy token after the last; logits (if given) its logits.
int pf_pass(stbl_model *m, PfState &p, const int *tokens, int n, float *logits_out) {
    const Cfg &c = m->c;
    const int P0 = m->pos, S = p.sub, E = c.experts, K = c.topk;
    p.t_last = std::chrono::steady_clock::now();
    CK(cudaMemcpyAsync(p.tok_dev, tokens, n * sizeof(int), cudaMemcpyHostToDevice, m->st));
    // a forward that threw left the recipe's host history (Engram) ahead of m->pos: cut it back before this pass appends
    m->recipe->quiesce(m);
    if (m->state.hist && m->state.hist->size() > (size_t)P0) m->state.hist->resize(P0);
    try {  // the stream's initial value, the recipe's row reads started
        m->recipe->pf_begin(m, p, tokens, n);
    } catch (...) {
        m->recipe->pf_end(m, p, false);
        throw;
    }
    // the expert pool: slots borrowed from the cache for the experts this prefill reads
    const bool sched = pf_sched() && m->ev_tail > 0 && !m->sp;  // STBL_PF_SCHED (its pool_left: take_slot's picks still allowed)
    std::vector<int> pool_free;
    int pool_left = p.lazy || sched ? p.pool_n : 0;  // STBL_PF_LAZY: slots still to take from the cache, one per read that needs it
    if (!p.lazy && !sched)
        for (int i = 0; i < p.pool_n; i++) pool_free.push_back(m->sp ? sp_take(m, m->sp->big) : take_slot(m));  // (pools: the largest slots)
    // STBL_PF_RETAIN: released pool slots whose expert is still intact (key, slot), the oldest first; reads take them
    // after the empty ones, and the ones left at the end join the cache (its least recently used end)
    struct Stale {
        uint64_t key;
        int slot;
        double use;  // its decayed use count over the pass (0: read ahead, not routed)
    };
    std::deque<Stale> stale;
    auto avail = [&] { return pool_free.size() + stale.size() + (size_t)pool_left; };
    std::unordered_map<uint64_t, std::pair<int, std::shared_ptr<PfReader::Job>>> pooled;  // key -> (slot, read)
    // STBL_PF_FAR: per (layer, expert) 1 read far ahead (its slot a spare one or a cold cached expert's, not the pool's), 2 dropped unread
    std::vector<std::vector<int>> far_by;  // per layer the layers it guesses (empty: none this pass)
    std::vector<char> far_src;             // per layer: some layer guesses it (empty: none this pass)
    std::vector<uint8_t> far_mark;
    std::vector<std::pair<double, uint64_t>> far_cold;  // STBL_PF_FAR_EVICT: pf_far_cold's list, the next one far_cold_next
    size_t far_cold_next = 0;
    PfReader rd;
    rd.th = std::thread(pf_reader_loop, m, &rd);
    bool pf_remote = false;  // cluster support: this pass is split, so the worker computes the routed experts it holds
    std::vector<std::shared_ptr<PfReader::Job>> issued;  // STBL_PF_TIMING: the reads this pass queued
    std::vector<uint8_t> routed(p.timing ? (size_t)c.layers * E : 0);  // STBL_PF_TIMING: [layer][expert] 1 when some position routes to it
    struct {
        unsigned long queued = 0, refused = 0, hit = 0, miss = 0, unrouted = 0, dropped = 0;
        long spare_min = LONG_MAX, pool_min = LONG_MAX;
        int layers = 0, first = -1;
        unsigned long evicted = 0, held_back = 0;  // STBL_PF_FAR_EVICT: slots taken from cached experts; STBL_PF_FAR_BUSY: guessing layers held back
        double warmest = 0, busy_lo = -1, busy_hi = -1;  // the highest score taken; the read speeds over the drive's at the guessing layers
        // the routed guesses at their layer: landed, in flight, still queued; queued ones the next layer's read ahead passed over; RETAIN's
        // chosen experts left out for want of a spare slot; STBL_PF_FAR_GATE / _EARLY: layers held back before their scores, open with a full
        // cache, with an idle drive, the speeds without the far reads; STBL_PF_TIMING: the guesses' score segment and host time
        unsigned long at_landed = 0, at_flight = 0, at_queued = 0, ahead_queued = 0, keep_short = 0, held_early = 0, open_full = 0, open_idle = 0;
        double gate_lo = -1, gate_hi = -1, score_s = 0, guess_s = 0;
    } fst;
    // STBL_PF_TAKE_DONE: the pool's slots from the cache (take_slot's) are the coldest cached experts of the layers run (before cur_il)
    int cur_il = 0;
    const bool tdone = pf_take_done() && m->ev_tail > 0 && !m->sp && !sched;
    std::vector<std::pair<double, uint64_t>> td_cold;  // pf_far_cold's list for layer td_il, the next one td_next
    size_t td_next = 0;
    int td_il = -1;
    unsigned long td_done = 0, td_none = 0;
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
    // STBL_PF_SCHED_HAND: its mode; whether this pass ends the request (its last p.keep rows are the request's); its tier of a cached expert
    const int hand = sched ? pf_sched_hand() : 0;
    const bool hand_last = hand && (int64_t)P0 + n == p.hand_end;
    if (hand && p.hand_mark.size() != (size_t)c.layers * E) p.hand_mark.assign((size_t)c.layers * E, 0);
    unsigned long hd_kept = 0, hd_refused = 0, hd_tier[4] = {0, 0, 0, 0};
    auto hclass = [&](uint64_t key) -> int {
        const uint8_t b = p.hand_mark[(size_t)(key >> 32) * E + (uint32_t)key];
        return b & (hand == 2 ? 2 : 6) ? 3 : b & 1 ? 2 : 1;
    };
    auto hand_keep = [&](uint64_t key, int s) {  // a landed guess its layer did not route joins the cache: count 0, the LRU list's back (4: front)
        if (hand == 4) {
            m->ec.lru.push_front(key);
            m->ec.where[key] = {s, m->ec.lru.begin()};
            if (m->evs) evs_front(m, key, s);
        } else {
            m->ec.lru.push_back(key);
            m->ec.where[key] = {s, std::prev(m->ec.lru.end())};
            if (m->evs) evs_back(m, key, s);
        }
        if (m->ev_tail > 0) m->ev_freq[(size_t)(key >> 32) * E + (uint32_t)key] = 0.0;
        if (led) led_slot[s] = key;
        p.hand_mark[(size_t)(key >> 32) * E + (uint32_t)key] |= 8, hd_kept++;
    };
    // STBL_PF_TAKE_DONE (the layers before cur_il) / STBL_PF_SCHED (through cur_il: its routed experts are marked): the coldest such cached
    // expert whose decayed count at the request's end is below `below` (tier_last: its count); -1 none. STBL_PF_SCHED_HAND: by tier first,
    // none past tier `top`
    double tier_last = 0;
    auto tier = [&](double below, int top = 3) -> int {
        const int lim = sched ? cur_il + 1 : cur_il;
        if (td_il != lim) {
            pf_far_cold(m, lim, INFINITY, (p.cone_end >= 0 ? p.cone_end : P0 + n) + m->ev_off, td_cold), td_next = 0, td_il = lim;
            if (hand) std::stable_sort(td_cold.begin(), td_cold.end(), [&](const auto &a, const auto &b) { return hclass(a.second) < hclass(b.second); });
        }
        while (td_next < td_cold.size()) {
            if (!(td_cold[td_next].first < below)) return -1;
            if (hand && hclass(td_cold[td_next].second) > top) return -1;
            tier_last = td_cold[td_next].first;
            const uint64_t key = td_cold[td_next++].second;
            auto w = m->ec.where.find(key);
            if (w == m->ec.where.end() || m->ds_use[w->second.first] == m->ds_tick) continue;  // gone, or read by the current call's kernels
            trace_ev(m, 'V', (int)(key >> 32), (int)(uint32_t)key);
            const int s = w->second.first;
            m->ec.lru.erase(w->second.second);
            m->ec.where.erase(w);
            if (m->evs) evs_drop(m, key);
            td_done++;
            if (hand) hd_tier[hclass(key)]++;
            return s;
        }
        return -1;
    };
    auto take = [&]() -> int {
        if ((tdone || sched) && m->free_slots.empty() && m->next_slot >= m->ec.slots) {
            if (const int s = tier(INFINITY); s >= 0) return s;
            td_none++;
        }
        return tslot();
    };
    // STBL_PF_SCHED: per (layer, expert) 1 once a layer routes a position to it in this pass; the counts of its line
    std::vector<uint8_t> sc_routed(sched ? (size_t)c.layers * E : 0);
    unsigned long sc_join = 0, sc_drop = 0, sc_cancel = 0, sc_take = 0;
    auto queue_read = [&](int layer, int e, bool ahead) {  // false: no free slot
        const uint64_t key = (uint64_t)layer << 32 | (uint32_t)e;
        if (pf_remote && cl_owns(m, layer, e)) return true;  // cluster support: the worker computes it
        if (auto pq = pooled.find(key); pq != pooled.end()) {
            if (ahead && !far_mark.empty() && far_mark[(size_t)layer * E + e] == 1 && pq->second.second->done.load() == 0) {  // STBL_PF_FAR
                std::lock_guard<std::mutex> lk(rd.mu);
                if (std::find(rd.qf.begin(), rd.qf.end(), pq->second.second) != rd.qf.end()) fst.ahead_queued++;
            }
            return true;
        }
        if (m->ec.where.count(key)) return true;
        int slot;
        if (sched) {  // STBL_PF_SCHED: a slot of the pool's, a free one, the slots' queue, take_slot's (at most pool_left of these)
            if (!pool_free.empty()) {
                slot = pool_free.back();
                pool_free.pop_back();
            } else if (!m->free_slots.empty() || m->next_slot < m->ec.slots) {
                slot = take_slot(m);  // (free or never used: none evicted)
            } else if ((slot = tier(INFINITY, hand && ahead ? (hand == 3 ? 2 : 1) : 3)) < 0) {
                if (hand && ahead) return hd_refused++, false;  // STBL_PF_SCHED_HAND: a guess takes no slot past its tiers
                if (pool_left <= 0) return false;
                slot = tslot(), pool_left--, sc_take++;
            }
        } else {
            if (!avail()) return false;
            if (!pool_free.empty()) {
                slot = pool_free.back();
                pool_free.pop_back();
            } else if (pool_left > 0) {
                slot = m->sp ? sp_take(m, m->sp->big) : take();  // STBL_SLOT_POOLS: the largest slots, any expert of the pass fits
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
            rd.q.clear(), rd.qp.clear(), rd.qf.clear();
        }
        rd.cv.notify_one();
        if (rd.th.joinable()) rd.th.join();
    };
    // the pass's wait for an expert read to land: a read not landed after 60 s gets one line (where it is), and the wait goes on
    auto wait_read = [&](const PfReader::Job &j) {
        const auto t0 = std::chrono::steady_clock::now();
        for (bool said = false; j.done.load() == 0;) {
            std::this_thread::yield();
            if (!said && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) {
                said = true;
                std::lock_guard<std::mutex> lk(rd.mu);
                auto in = [&](const std::deque<std::shared_ptr<PfReader::Job>> &d) { return std::any_of(d.begin(), d.end(), [&](const auto &x) { return x.get() == &j; }); };
                fprintf(stderr, "stbl: prefill: the read of layer %d's expert %d has not landed after 60 s (%s); waiting on\n", j.layer, j.e,
                        in(rd.q) ? "queued as a demand read" : in(rd.qp) ? "queued as a read ahead" : in(rd.qf) ? "queued as a far read" : "with the reader");
            }
        }
    };
    // experts that stay cached (previous / this layer): 1 the last p.keep positions route it, 2 STBL_PF_RETAIN picked it
    std::vector<char> keep_prev(E, 0), keep_cur(E, 0);
    std::vector<uint64_t> convert;                     // pooled experts of the previous layer that join the cache
    // STBL_PF_RETAIN: decayed use counts in ev_freq's units (each use weighted exp((pos - ev_pos0) / ev_half)), by expert of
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
    std::vector<int> lu_all;  // STBL_PF_RETAIN=2: last positions of the layers' read experts so far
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
        const bool far = !far_mark.empty() && far_mark[(size_t)(key >> 32) * E + (uint32_t)key] == 1;  // STBL_PF_FAR: the pool lent no slot
        int s = far || !p.retain ? -1 : spare();
        if (!far && s < 0 && how == 2) {  // no room: it goes with the pool
            fst.keep_short++;
            return;
        }
        if (!far && s < 0) s = m->sp ? sp_take(m, m->sp->big) : take();
        m->ec.lru.push_front(key);
        m->ec.where[key] = {it->second.first, m->ec.lru.begin()};
        if (led) led_slot[it->second.first] = key;
        if (m->evs) evs_front(m, key, it->second.first);
        if (m->ev_tail > 0)
            m->ev_freq[(size_t)(key >> 32) * E + (uint32_t)key] += p.retain ? use : exp((ev_clock(m) + n - m->ev_pos0) / m->ev_half);
        pooled.erase(it);
        if (!far) pool_free.push_back(s);
    };
    std::vector<float> dbg_x;  // STBL_DUMP_MOE: the layer's router inputs
    std::vector<int> tops, tops2;  // every position's top K: of the layer's scores (STBL_PF_PAR, H), of the next layer's (H)
    int split = n;  // cluster support (core/cluster_pf.cu): rows [split, n) are the worker's
    PfLess less;    // STBL_PF_PARTS 1
    const auto t_pass = std::chrono::steady_clock::now();  // (STBL_PF_FAR_BUSY: the pass's read speed from here)
    double wait_cut = 0;  // STBL_PF_TIMING: the host's waits for expert reads at the layers whose rows the cone (C) cuts
    auto spare_n = [&] {  // free or never used slots (STBL_SLOT_POOLS: the largest slots' and the free list)
        return (long)m->free_slots.size() + (m->ec.slots - m->next_slot) + (m->sp ? (long)m->sp->free[m->sp->big].size() : 0L);
    };
    // a far read may take a free slot: more of them than the lazy pool's still to take and a layer's experts (STBL_PF_SCHED_HAND: no pool)
    auto far_room = [&] { return spare_n() > (long)(hand ? 0 : pool_left) + E; };
    auto far_read = [&](int layer, int e) {  // false: no spare slot
        const uint64_t key = (uint64_t)layer << 32 | (uint32_t)e;
        if (pooled.count(key) || m->ec.where.count(key)) return true;
        // (the lazy pool's slots still to take, and a layer's for the experts the pass keeps, stay spare: nothing is evicted for these)
        int slot = far_room() ? pf_far_slot(m) : -1;
        if (slot < 0 && sched) {  // STBL_PF_SCHED: the slots' queue below the count, the cache keeping pf_far_evict's reserve
            if (pf_far().evict > 0 && p.retain && (long)m->ec.where.size() - 1 > (long)pool_left + 2L * E &&
                (slot = hand ? tier(INFINITY, 1) : tier(pf_far().evict)) >= 0)  // (STBL_PF_SCHED_HAND: tier 1, whatever its count)
                fst.evicted++, fst.warmest = std::max(fst.warmest, tier_last);
            else if (hand) hd_refused++;
        } else if (slot < 0 && (slot = pf_far_evict(m, far_cold, far_cold_next, pool_left, fst.warmest)) >= 0) {
            fst.evicted++;  // STBL_PF_FAR_EVICT
        }
        if (slot < 0) {
            fst.refused++;
            return false;
        }
        auto j = std::make_shared<PfReader::Job>();
        j->layer = layer, j->e = e, j->dst = m->ec.mem + (uint64_t)slot * m->ec.slot_bytes;
        pooled[key] = {slot, j};
        if (p.timing) issued.push_back(j);
        far_mark[(size_t)layer * E + e] = 1, fst.queued++;
        {
            std::lock_guard<std::mutex> lk(rd.mu);
            if (sched)  // STBL_PF_SCHED: in its layer's order (the nearest layer's first)
                rd.qf.insert(std::upper_bound(rd.qf.begin(), rd.qf.end(), layer, [](int l, const std::shared_ptr<PfReader::Job> &x) { return l < x->layer; }), j);
            else rd.qf.push_back(j);
        }
        rd.cv.notify_one();
        return true;
    };
    auto far_open = [&]() {  // STBL_PF_FAR_BUSY / STBL_PF_FAR_GATE: whether a guessing layer queues its guesses (false: held back)
        if (pf_far().busy > 0) {  // STBL_PF_FAR_BUSY: the pass's expert reads so far over the drive's speed
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pass).count();
            const double r = s > 0 ? (double)rd.reads.load() * (double)m->ec.slot_bytes / s / 1e9 / m->calib.disk_gbps : 0.0;
            fst.busy_lo = fst.busy_lo < 0 ? r : std::min(fst.busy_lo, r), fst.busy_hi = std::max(fst.busy_hi, r);
            if (r > pf_far().busy) {
                fst.held_back++;
                return false;
            }
        }
        if (pf_far().gate_on) {  // STBL_PF_FAR_GATE: a full cache that STBL_PF_FAR_EVICT can take cold slots of, or an idle drive
            if (pf_far().evict > 0 && p.retain && m->ev_tail > 0 && !m->sp && !far_room()) {
                fst.open_full++;
                return true;
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pass).count();
            const double r = s > 0 ? (double)(rd.reads.load() - rd.reads_far.load()) * (double)m->ec.slot_bytes / s / 1e9 / m->calib.disk_gbps : 0.0;
            fst.gate_lo = fst.gate_lo < 0 ? r : std::min(fst.gate_lo, r), fst.gate_hi = std::max(fst.gate_hi, r);
            if (pf_far().gate > 0 && r <= pf_far().gate) {
                fst.open_idle++;
                return true;
            }
            fst.held_back++;
            return false;
        }
        return true;
    };
    auto far_guess = [&](int il, bool decided) {  // the layers layer il guesses: their rows' top kf by the scores in far_h, the experts most rows pick first
        const int kf = pf_far().k ? std::min(pf_far().k, E) : K;
        if (far_by[il].empty()) return;
        if (!decided && !far_open()) return;  // (STBL_PF_FAR_EARLY: decided at the layer's start)
        // STBL_PF_FAR_EVICT (with STBL_PF_RETAIN, which counts the pass's own uses of the cached experts into ev_freq)
        if (pf_far().evict > 0 && p.retain && !sched) pf_far_cold(m, il, pf_far().evict, p.cone_end + m->ev_off, far_cold), far_cold_next = 0;
        bool room = true;
        for (size_t ti = 0; ti < far_by[il].size() && room; ti++) {
            const int t = far_by[il][ti];
            const int r0 = pf_cone_row(m, p, t, n, false, true);
            const std::vector<float> *bvl_t = p.vl_mask.empty() ? nullptr : m->recipe->pf_bias_vl(m, t);
            const std::vector<float> &bh0 = m->L[t].bias_h;
            const float *sc = p.far_h + p.far_at[t] * E;
            std::vector<std::atomic<int>> ac(E);
            pf_par(std::max(1, p.par), n - r0, [&](int j) {
                const std::vector<float> &bh = (bvl_t && p.vl_mask[r0 + j]) ? *bvl_t : bh0;
                for (int e : top_k(sc + (size_t)j * E, bh, E, kf)) ac[e].fetch_add(1, std::memory_order_relaxed);
            });
            std::vector<int> o;
            for (int e = 0; e < E; e++)
                if (ac[e].load()) o.push_back(e);
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return ac[a].load() > ac[b].load(); });
            fst.layers++;
            if (fst.first < 0) fst.first = il;
            for (int e : o)
                if (!(room = far_read(t, e))) break;
        }
        fst.spare_min = std::min(fst.spare_min, spare_n());
    };
    try {
        split = cl_pf_begin(m, p, n);  // (inside: a link that fails here fails this prefill, not the process)
        pf_remote = split < n;
        far_by = pf_far_src(m, p, n, split < n);  // STBL_PF_FAR
        for (int g = 0; g < c.layers; g++)
            for (int t : far_by[g]) {
                if (far_src.empty()) far_src.assign(c.layers, 0), far_mark.assign((size_t)c.layers * E, 0);
                far_src[t] = 1;
            }
        for (int il = 0; il < c.layers; il++) {
            Layer &l = m->L[il];
            cur_il = il;  // (STBL_PF_TAKE_DONE: the layers before il have run)
            pff_layer(m);  // STBL_PF_FAST
            // STBL_PF_FAR_EARLY: the gate at the guessing layer's start, before its routers run for the guesses (held back: no scores)
            const bool far_go = far_by[il].empty() || !pf_far().early || far_open();
            if (!far_go) fst.held_early++;
            const bool sp = split < n && l.kind == LayerKind::kMoE;
            const int lrow = pf_need_from(m, p, il, n, split < n);  // STBL_PF_PARTS l
            // STBL_PF_PARTS C: the rows of layer il the request reads, input from cin, output from cout; the sub-chunks of the pass's grid that
            // hold an input row run, those with no output row (before fout) only for their window rows; routing and the rest from cout
            const int cin = pf_cone_row(m, p, il, n, split < n, false), cout = pf_cone_row(m, p, il, n, split < n, true);
            // (STBL_PF_PARTS Z: a truncated layer that reads only the request's last rows runs one sub-chunk from cin, not the pass's grid: its rows
            // before cin are not computed, and its windows start at ced_floor, so nothing reads them)
            const bool cex = cin > 0 && cin < n && p.ced_floor >= 0 && p.ced_on[il] && p.cone_in[il] >= 0;
            const int cfrom = cin >= n ? n : cex ? cin : cin / S * S, fout = cout >= n ? n : cex ? cfrom : cout / S * S,
                      cmode = cfrom || fout ? pf_cone_mode() : 0;
            const bool ht = !sp && l.kind == LayerKind::kMoE && pff_part(kPfpHostTop);  // STBL_PF_PARTS H
            const bool v16 = pff_part(kPfpV16);  // STBL_PF_PARTS V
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
                if (ctx) {  // STBL_PF_PARTS l (or C with STBL_PF_CONE=2): only what the state and the later rows need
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
                if (v16) pff_v16_use(true);  // STBL_PF_PARTS V: the routers on p.xn read the BF16 copy its norm stored (when the recipe set it)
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
                const bool far_t = p.timing && far_go && !far_by[il].empty();  // STBL_PF_TIMING: the guesses' segment alone, the stream synced around it
                std::chrono::steady_clock::time_point tf0;
                if (far_t) {
                    CK(cudaStreamSynchronize(m->st));
                    tf0 = std::chrono::steady_clock::now();
                }
                for (size_t ti = 0; far_go && ti < far_by[il].size(); ti++) {  // STBL_PF_FAR: the scores of the layers this one guesses, at their rows here
                    const int t = far_by[il][ti];
                    const int r0 = pf_cone_row(m, p, t, n, false, true), a = std::max(j0, r0), r = j0 + sn - a;
                    if (r <= 0) continue;
                    const Layer &tl = m->L[t];
                    const float *x = p.xn + (size_t)(a - j0) * c.dim;
                    if (pff_part(kPfpAhead) && pff_router_gemm(m, tl, p.router2, x, E, c.dim, r)) {
                    } else if (tl.gate16) stbl_pf_strided(p.router2, tl.gate16, 1, nullptr, x, c.dim, E, E, c.dim, r, 0, 0, m->st);
                    else stbl_pf_strided(p.router2, tl.gate_w, 0, nullptr, x, c.dim, E, E, c.dim, r, 0, 0, m->st);
                    route_scores(c.router, p.router2, r * E, m->st);
                    CK(cudaMemcpyAsync(p.far_h + (p.far_at[t] + (size_t)(a - r0)) * E, p.router2, (size_t)r * E * 4, cudaMemcpyDeviceToHost, m->st));
                }
                if (v16) pff_v16_use(false), pff_v16_set(nullptr, 0, 0);
                if (far_t) {
                    CK(cudaStreamSynchronize(m->st));
                    fst.score_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
                }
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
            // STBL_PF_PARTS l, STBL_PF_L1 not 0: the last layer computes from row ofrom = n - 1 and reads the experts of the rows from rfrom; ub
            // takes every routed row's pairs (the use counts and last uses as without it), rdx the experts read only
            const bool l1 = pf_last_on(m, p, il, split < n) && pf_l1_mode() != 0;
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
                    fprintf(stderr, "stbl: STBL_PF_PARTS l: the last layer's experts, sum and stream for the pass's last row only, %s (STBL_PF_L1=%d; said once)\n",
                            pf_l1_mode() == 2 ? "its experts alone read and kept" : "the experts of the last rows read and kept", pf_l1_mode());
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
                if (l1 && pf_l1_mode() == 2 ? j == n - 1 : j >= n - p.keep)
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
                    } else if (hand && dn == 1) {  // STBL_PF_SCHED_HAND: a guess not routed stays, count 0, at the back (4: the front)
                        hand_keep(key, s);
                    } else {  // a guess its layer did not route (or a failed read): the slot is free
                        m->free_slots.push_back(s), sc_drop++;
                    }
                    it = pooled.erase(it);
                    continue;
                }
                if (layer == il - 1 && keep_prev[(uint32_t)it->first] && it->second.second->done.load() == 1) {
                    convert.push_back(it->first);
                    ++it;
                } else if (layer < il && it->second.second->done.load() != 0) {
                    if (!far_mark.empty() && far_mark[(size_t)layer * E + (uint32_t)it->first] == 1 &&  // STBL_PF_FAR: its spare slot back
                        !(pf_far().stale && p.retain && it->second.second->done.load() == 1))           // (STBL_PF_FAR_STALE: with the pool's)
                        m->free_slots.push_back(it->second.first);
                    else if (p.retain && it->second.second->done.load() == 1)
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
                    std::vector<int> gq0, gcnt;
                    int q = 0;
                    for (auto &[e, a0, cnt] : grp) {
                        gslot.push_back(wslot[e]), gq0.push_back(q), gcnt.push_back(cnt);
                        for (int t = a0; t < a0 + cnt; t++) {
                            const auto [j, i] = by[e][t];
                            xi_h[q] = j, yi_h[q] = j * K + i, wts_h[q] = wpair[(size_t)j * K + i];
                            q++;
                        }
                    }
                    CK(cudaMemcpyAsync(p.xi, xi_h, q * sizeof(int), cudaMemcpyHostToDevice, m->st));
                    CK(cudaMemcpyAsync(p.yi, yi_h, q * sizeof(int), cudaMemcpyHostToDevice, m->st));
                    CK(cudaMemcpyAsync(p.wts, wts_h, q * sizeof(float), cudaMemcpyHostToDevice, m->st));
                    const ExpertBatch b{(int)grp.size(), widest, q, gslot.data(), gq0.data(), gcnt.data()};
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
                    qp.insert(qp.end(), rd.qf.begin(), rd.qf.end()), rd.qf.clear();  // (STBL_PF_FAR's too)
                }
                for (auto &j : qp)
                    if (auto it = pooled.find((uint64_t)j->layer << 32 | (uint32_t)j->e); it != pooled.end() && it->second.second == j)
                        pool_free.push_back(it->second.first), pooled.erase(it);
                for (uint8_t &f : far_mark) f = f ? 2 : 0;  // (STBL_PF_FAR: what is still read far ahead goes with the pool below)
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
                        if (hand) p.hand_mark[(size_t)il * E + e] |= hand_last && keep_cur[e] ? 3 : 1;  // STBL_PF_SCHED_HAND: routed (its last rows)
                    }
                    if (led) {
                        led_routed[(size_t)il * E + e] = 1;
                        const bool was = !p.led_mark.empty() && p.led_mark[(size_t)il * E + e];
                        lt[il]++, lc[il] += w != m->ec.where.end(), lo[il] += was;
                        if (w == m->ec.where.end() && led_early[(size_t)il * E + e]) led_back++;
                    }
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
                    if ((p.retain || (sched && pf_sched_use())) && m->ev_tail > 0) m->ev_freq[(size_t)il * E + e] += use_cur[e];  // (now not cold)
                    continue;
                }
                auto pq = pooled.find(key);  // read ahead and still queued: now a demand read
                const int was = pq != pooled.end() ? pq->second.second->done.load() : -1;
                bool was_qf = false;  // (STBL_PF_FAR: a far read still queued)
                if (pq != pooled.end() && was == 0) {
                    std::lock_guard<std::mutex> lk(rd.mu);
                    if (sched) pq->second.second->want.store(1);  // STBL_PF_SCHED_PRIO: the reader moves its waiting pieces up
                    auto f = std::find(rd.qp.begin(), rd.qp.end(), pq->second.second);
                    if (f != rd.qp.end()) rd.qp.erase(f), rd.q.push_back(pq->second.second);
                    else if (auto g = std::find(rd.qf.begin(), rd.qf.end(), pq->second.second); g != rd.qf.end())
                        rd.qf.erase(g), rd.q.push_back(pq->second.second), was_qf = true;  // (STBL_PF_FAR's)
                }
                if (!far_src.empty() && far_src[il]) {  // STBL_PF_FAR: a guess routed here landed, in flight, or still queued
                    if (far_mark[(size_t)il * E + e] == 1) fst.hit++, (was_qf ? fst.at_queued : was == 1 ? fst.at_landed : fst.at_flight)++;
                    else fst.miss++;
                }
                if (!queue_read(il, e, false)) make_room(e);
                auto &pe = pooled[key];
                wslot[e] = m->ec.mem + (uint64_t)pe.first * m->ec.slot_bytes;
                wjob[e] = pe.second;
                m->ec.misses++;
            }
            if (!far_src.empty()) fst.pool_min = std::min(fst.pool_min, (long)avail());
            if (!far_src.empty() && far_src[il]) {  // STBL_PF_FAR: this layer's guesses it routes no row to: unread ones dropped (slot freed)
                std::vector<std::shared_ptr<PfReader::Job>> gone;
                {
                    std::lock_guard<std::mutex> lk(rd.mu);
                    for (auto it = rd.qf.begin(); it != rd.qf.end();)
                        if ((*it)->layer <= il) gone.push_back(*it), it = rd.qf.erase(it);
                        else ++it;
                }
                for (auto &j : gone)
                    if (auto it = pooled.find((uint64_t)j->layer << 32 | (uint32_t)j->e); it != pooled.end() && it->second.second == j) {
                        m->free_slots.push_back(it->second.first);
                        pooled.erase(it);
                        far_mark[(size_t)j->layer * E + j->e] = 2, fst.dropped++;
                    }
                for (int e = 0; e < E; e++)
                    if (far_mark[(size_t)il * E + e] == 1 && by[e].empty() && !rdx[e]) fst.unrouted++;
            }
            if (sched) {  // STBL_PF_SCHED: reads ahead still queued that their layer (this one or before) routes no position to: dropped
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
                int64_t take;
                if (p.retain == 2) {  // by last use over all layers: the newest last uses that the slots hold
                    for (int e : need)
                        if (wjob[e]) lu_all.push_back(bu[e].back().first);
                    std::sort(lu_all.begin(), lu_all.end(), std::greater<int>());
                    // the last-use threshold at which the layers so far, scaled to all layers, fill the slots
                    const size_t k = (size_t)((double)share0 * (il + 1) / c.layers);
                    const int T = k < lu_all.size() ? lu_all[k] : -1;  // keep last uses above T
                    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return bu[a].back().first > bu[b].back().first; });
                    take = 0;
                    while (take < (int64_t)cand.size() && bu[cand[take]].back().first > T) take++;
                    take = std::min<int64_t>(take, std::max<int64_t>(0, share - kept));
                } else {  // an even share of the slots (or what the later layers will not need), by use count
                    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return use_cur[a] > use_cur[b]; });
                    const int64_t future = (int64_t)((double)read_all / (il + 1) * (rest - 1));
                    const int64_t quota = std::max<int64_t>(0, std::max(share / rest, share - future) - kept);
                    take = std::min<int64_t>(quota, (int64_t)cand.size());
                }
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
                if (ht) {  // STBL_PF_PARTS H: the lists are in (a row's top K by top_k: its first ka are top_k's ka)
                    for (int j = nx_from; j < n; j++)
                        for (int i = 0; i < ka; i++) cnt[tops2[(size_t)j * K + i]]++;
                } else if (p.par > 1 && n >= 256) {
                    std::vector<std::atomic<int>> ac(E);
                    pf_par(p.par, n - nx_from, [&](int j) {
                        j += nx_from;
                        const std::vector<float> &bh = (bvl_nx && p.vl_mask[j]) ? *bvl_nx : nx_bh0;
                        for (int e : top_k(p.scores2_h + (size_t)j * E, bh, E, ka)) ac[e].fetch_add(1, std::memory_order_relaxed);
                    });
                    for (int e = 0; e < E; e++) cnt[e] = ac[e].load();
                } else {
                    for (int j = nx_from; j < n; j++) {
                        const std::vector<float> &bh = (bvl_nx && p.vl_mask[j]) ? *bvl_nx : nx_bh0;
                        for (int e : top_k(p.scores2_h + (size_t)j * E, bh, E, ka)) cnt[e]++;
                    }
                }
                std::vector<int> o(E);
                std::iota(o.begin(), o.end(), 0);
                std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
                if (p.all_n > 0 && n >= p.all_n && !nx_from && !pf_read_from(m, p, il + 2, n, split < n) && !pf_cone_row(m, p, il + 2, n, split < n, true)) {
                    for (int e : o)
                        if (!avail() || !queue_read(il + 1, e, true)) break;
                    for (int e = 0; e < E && il + 2 < c.layers; e++)
                        if (!avail() || !queue_read(il + 2, e, true)) break;
                } else {
                    for (int e : o)
                        if (!cnt[e] || (int)avail() <= E || !queue_read(il + 1, e, true)) break;
                }
            }
            pf_mark(m, p, 6);
            if (!rem.empty()) cl_pf_exp_send(m, p, il, split, rem, by, wpair);
            // experts already in place first, then the rest in read order
            std::vector<int> ready, later;
            for (int e : need)
                if (!ran[e]) (wjob[e] && wjob[e]->done.load() == 0 ? later : ready).push_back(e);
            run(ready);
            if (!far_src.empty() && far_go) {  // STBL_PF_FAR: (on the host while the GPU runs this layer's experts in place)
                const auto tg0 = std::chrono::steady_clock::now();
                far_guess(il, pf_far().early);
                if (p.timing) fst.guess_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
            }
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
        if (hand && unrouted && kv.second.second->done.load() == 1) {  // STBL_PF_SCHED_HAND: kept as at the recycling (the reader has stopped)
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
    if (!far_src.empty())  // STBL_PF_FAR
        fprintf(stderr, "stbl: STBL_PF_FAR=%s: a pass of %d positions guessed %d layers' experts from layer %d on (clamp %d, each row's top %d): %lu "
                "read far ahead, %lu not (no spare slot); at their layers %lu routed, %lu read and not routed, %lu dropped unread, %lu routed "
                "ones neither cached nor read far ahead; spare slots at least %ld, the pool at least %ld free\n", pf_far().list.c_str(), n, fst.layers,
                fst.first, pf_far().clamp, pf_far().k ? std::min(pf_far().k, E) : K, fst.queued, fst.refused, fst.hit, fst.unrouted, fst.dropped,
                fst.miss, fst.spare_min, fst.pool_min);
    if (!far_src.empty() && (pf_far().evict > 0 || pf_far().busy > 0))  // STBL_PF_FAR_EVICT, STBL_PF_FAR_BUSY
        fprintf(stderr, "stbl: STBL_PF_FAR_EVICT=%g STBL_PF_FAR_BUSY=%g: a pass of %d positions: %lu far reads into cached experts' slots (the "
                "coldest of the layers run, taken up to a decayed use count of %.4g at the request's end), %lu guessing layers held back by a busy "
                "drive (expert reads at %.2f to %.2f of its %.2f GB/s at the guessing layers)\n", pf_far().evict, pf_far().busy, n, fst.evicted,
                fst.warmest, fst.held_back, std::max(0.0, fst.busy_lo), std::max(0.0, fst.busy_hi), m->calib.disk_gbps);
    if (!far_src.empty())  // STBL_PF_FAR: the routed guesses' state when their layer took them; the gate; the reads ahead that passed far ones over
        fprintf(stderr, "stbl: STBL_PF_FAR at the routed layers: a pass of %d positions: of the %lu routed guesses %lu landed, %lu in flight, %lu "
                "still queued (moved to the demand reads); %lu queued far reads the next layer's read ahead passed over; %lu experts RETAIN chose "
                "not kept (no spare slot); STBL_PF_FAR_EARLY=%d STBL_PF_FAR_GATE=%g (-1: off): %lu guessing layers held back before their scores, open "
                "with a full cache %lu, with an idle drive %lu (reads but the far ones at %.2f to %.2f of the drive's); STBL_PF_FAR_SPREAD=%d "
                "STBL_PF_FAR_STALE=%d\n", n, fst.hit, fst.at_landed, fst.at_flight, fst.at_queued, fst.ahead_queued, fst.keep_short,
                pf_far().early, pf_far().gate_on ? pf_far().gate : -1.0, fst.held_early, fst.open_full, fst.open_idle,
                std::max(0.0, fst.gate_lo), std::max(0.0, fst.gate_hi), pf_far().spread, pf_far().stale);
    if (!far_src.empty() && p.timing)  // STBL_PF_FAR, STBL_PF_TIMING: the guesses' own time
        fprintf(stderr, "stbl: STBL_PF_FAR timing: a pass of %d positions: the guesses' routers and score copies %.3fs (the stream synced "
                "around them), their top k and queueing on the host %.3fs\n", n, fst.score_s, fst.guess_s);
    if (tdone)  // STBL_PF_TAKE_DONE
        fprintf(stderr, "stbl: STBL_PF_TAKE_DONE=1: a pass of %d positions: %lu pool slots from cached experts of the layers run (the coldest "
                "first), %lu through take_slot with none of those left\n", n, td_done, td_none);
    if (less.layers)  // STBL_PF_PARTS 1
        fprintf(stderr, "stbl: STBL_PF_PARTS 1: %d positions, %ld of %ld pairs left out (routing weight left out a row: mean %.4f, max %.4f); experts a "
                "layer routes to %.1f (some row's top %d) of %.1f (any rank)\n", n, less.dropped, less.pairs,
                less.rows ? less.wsum / less.rows : 0.0, less.wmax, (double)less.u0 / less.layers, pff_k0(c.topk, false), (double)less.uk / less.layers);
    if (sched) kept_all = (int64_t)sc_join, read_all = (int64_t)(sc_join + sc_drop + sc_cancel + hd_kept);  // (STBL_PF_SCHED: what joined the cache)
    if (p.retain)
        fprintf(stderr, "stbl: prefill of %d positions keeps %ld of the %ld experts it read (%ld spare slots, %zu of them cold), "
                "%zu more left in the pool\n", n, (long)kept_all, (long)read_all, (long)share0, cold.size(), stale.size());
    if (sched)  // STBL_PF_SCHED
        fprintf(stderr, "stbl: STBL_PF_SCHED=1: a pass of %d positions: %lu reads joined the cache after their layer, %lu guesses read and not "
                "routed went back to the free slots, %lu queued reads ahead dropped at their layer; slots from the layers run and the current "
                "layer's unrouted experts (the coldest first) %lu, through take_slot %lu (of at most %d); STBL_PF_SCHED_PRIO=%d (demand reads queued "
                "before guesses %llu, routed guesses moved up %llu, guesses held back %llu) STBL_PF_SCHED_USE=%d\n", n, sc_join, sc_drop, sc_cancel,
                td_done, sc_take, p.pool_n, (int)pf_sched_prio(), (unsigned long long)rd.ahead.load(), (unsigned long long)rd.up.load(),
                (unsigned long long)rd.held.load(), (int)pf_sched_use());
    if (hand)  // STBL_PF_SCHED_HAND
        fprintf(stderr, "stbl: STBL_PF_SCHED_HAND=%d: a pass of %d positions%s: %lu guesses read and not routed kept at the LRU list's back, %lu "
                "guesses not read (no free slot, no slot of their tiers); slots from cached experts by tier 1/2/3 %lu/%lu/%lu\n", hand, n,
                hand_last ? " (the request's last)" : "", hd_kept, hd_refused, hd_tier[1], hd_tier[2], hd_tier[3]);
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

// STBL_PF_SCHED_HAND: whether it is on (STBL_PF_SCHED's conditions); a prefill request of n positions from m->pos starts (before pf_borrow
// moves slots): its end, its marks cleared, the cached experts the decode path read since the last request marked (not with mode 2);
// one that starts at the last call's end with no decode call since (ds_tick unchanged) goes on with that request's marks, its last rows'
// no longer the last
bool pf_hand_on(const stbl_model *m) { return pf_sched() && m->ev_tail > 0 && !m->sp && pf_sched_hand(); }
__attribute__((noinline)) void pf_hand_begin(stbl_model *m, PfState &p, int n) {
    if (!pf_hand_on(m)) return;
    const int L = m->c.layers, E = m->c.experts;
    const bool cont = m->ds_tick == p.hand_tick && m->pos == p.hand_end && p.hand_mark.size() == (size_t)L * E;
    p.hand_end = m->pos + n;
    if (cont) {
        for (uint8_t &b : p.hand_mark) b &= (uint8_t)~2;
        return;
    }
    p.hand_mark.assign((size_t)L * E, 0);
    if (pf_sched_hand() == 2) return;
    for (auto &kv : m->ec.where)
        if (const uint32_t u = m->ds_use[kv.second.first]; (int)(kv.first >> 32) < L && u > p.hand_tick && u <= m->ds_tick)
            p.hand_mark[(size_t)(kv.first >> 32) * E + (uint32_t)kv.first] |= 4;
}
// the request ends (after pf_return): the decode path's reads from here on; STBL_PF_LEDGER: a line of what the cache hands over
__attribute__((noinline)) void pf_hand_end(stbl_model *m, PfState &p) {
    if (!pf_hand_on(m)) return;
    p.hand_tick = m->ds_tick;
    if (!pf_ledger()) return;
    const int L = m->c.layers, E = m->c.experts;
    unsigned long q[4] = {0, 0, 0, 0}, dec = 0, dec_kept = 0, guess = 0;
    for (uint8_t b : p.hand_mark) dec += (b & 4) != 0;
    for (auto &kv : m->ec.where) {
        const int ly = (int)(kv.first >> 32);
        if (ly >= L) continue;
        const uint8_t b = p.hand_mark[(size_t)ly * E + (uint32_t)kv.first];
        q[std::min(3, ly * 4 / L)]++, dec_kept += (b & 4) != 0, guess += (b & 9) == 8;
    }
    fprintf(stderr, "stbl: STBL_PF_SCHED_HAND=%d: handed over to the decode path: cached per quarter of layers %lu/%lu/%lu/%lu, empty slots %ld, "
            "the last decode's experts kept %lu of %lu, guesses kept %lu\n", pf_sched_hand(), q[0], q[1], q[2], q[3],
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
    pf_hand_begin(m, *p, n);  // STBL_PF_SCHED_HAND
    pf_cone_plan(m, *p, n);  // STBL_PF_PARTS C (before the slots are borrowed: it may refuse STBL_PF_CONE; pf_return ends it)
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
    pf_hand_begin(m, *p, n);  // STBL_PF_SCHED_HAND
    pf_cone_plan(m, *p, n);  // STBL_PF_PARTS C (before the slots are borrowed: it may refuse STBL_PF_CONE; pf_return ends it)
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
