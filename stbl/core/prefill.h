// split_engine.py: stbl/prefill.cuh lines 46-90, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/prefill.cuh (included by stbl/model.cu) includes it in the original order, at file scope.

// The layer-wise prefill's own state and the buffers the core uses (S7 of the generic-engine migration): the routers, the
// routed experts' inputs, pairs and outputs, the embedding rows, the tree GEMM records. The recipe keeps the buffers of its
// dense part itself (DeepSeek-V4.1: DsPf in models/deepseek_v41/state.h), allocated through PfAlloc (Recipe::pf_alloc).
struct PfState {
    int cap = 0, sub = 256, pool_n = 1024, tr = 2, min_n = 64, keep = 64, all_n = 0, retain = 1, lazy = 1, ahead = 512;
    int timing = 0;
    uint64_t short_free = 0, short_batch = 0;  // pf_pass's make_room: the pool short for a layer (room made / experts run in batches)
    int par = 8;                   // STBL_PF_PAR: threads for the routing on the host
    int ncap = 0;                  // positions the buffers of this prefill hold (min(prompt, cap))
    int slot0 = -1, nslots = 0;    // the borrowed cache slots holding the device buffers
    std::vector<void *> pinned;    // the pinned host buffers of this prefill
    FILE *dump = nullptr;          // STBL_PF_DUMP (the recipe's pf_back writes the stream)
    // per position of a pass
    uint16_t *eo = nullptr;                  // [cap][topk][dim] bf16: the routed experts' outputs
    float *xq = nullptr, *shared = nullptr;  // [cap][dim]: the routed experts' input (ExpertOp::in_quant's), the shared FFN's output
    float *scores_h = nullptr, *scores2_h = nullptr;  // pinned [cap][experts]: router, next layer's router
    // per sub-chunk
    float *xn = nullptr;       // [sub][dim]: the FFN input (the routers'), the output head's input (pf_final)
    float *xqs = nullptr;      // pf_linear's quantized input
    float *sub_out = nullptr;  // [sub][dim]: the experts' sum with the shared FFN (pf_back's input)
    float *lat = nullptr;      // [sub][xw]: LatentMoE (Cfg::xw != dim): the routed experts' sum at their width (pf_combine's input)
    float *router = nullptr, *router2 = nullptr;
    uint16_t *emb_stage = nullptr;  // pinned [sub][dim]
    void *emb_dev = nullptr;        // [sub][dim] bf16
    int *tok_dev = nullptr;
    // routed experts: pair buffers
    int pairs_cap = 8192;
    float *g = nullptr, *u = nullptr, *mid = nullptr, *wts = nullptr;
    int *xi = nullptr, *yi = nullptr;
    float *wts_h = nullptr;
    int *xi_h = nullptr, *yi_h = nullptr;
    // tree GEMM records: pinned ring copied to the device range at the same offset; reset at host syncs
    int mats_cap = 16384, mats_used = 0;
    uint8_t *mats_h = nullptr, *mats_d = nullptr;
    size_t bytes = 0;
    double t[8] = {};
    double read_wait = 0;  // STBL_PF_TIMING: host time waiting for expert reads before a group's GEMMs
    std::chrono::steady_clock::time_point t_last;  // STBL_PF_TIMING: the last pf_mark
    int keys = 0;  // STBL_PF_KEYS=1: after each prefill a line of the experts the cache holds (core/pf_devtmp.cu pf_keys_line)
    // Transient per-pass vision overrides (set only inside prefill_vl, cleared before return; all empty/null for text-only)
    const uint16_t *vl_embeds = nullptr;  // [vl_n][dim] BF16 host embeddings for this pass
    const int *vl_pos = nullptr;          // [vl_n] strictly ascending pass-local positions in 0..n-1
    int vl_n = 0;
    std::vector<uint8_t> vl_mask;         // [n] 1 at image positions, 0 at text (empty when vl_n == 0)
    uint8_t *vl_mask_d = nullptr;         // device copy of vl_mask for this pass (null when vl_n == 0)
    double t2[21] = {};  // STBL_PF_TIMING: the same time by finer parts (pf_mark; pf_pass prints them on a line of their own)
    std::vector<uint64_t> read_prev;  // STBL_PF_TIMING: the (layer, expert) keys the prefill's earlier passes read
    int auto_cap = 0;       // STBL_PREFILL_MAX=auto: a longer prompt in the fewest passes that fit (core/pf_auto.cu pf_auto_cap)
    size_t host_bytes = 0;  // the pinned host bytes PfAlloc::host asked for since it was last zeroed (pf_auto_cap counts with it)
    bool h_late = false;    // set by pf_pass around a pf_input whose rows pf_front takes next with nothing reading them in between (STBL_PF_PARTS P)
    int64_t cone_end = -1;  // STBL_PF_PARTS C: the prefill request's end position (-1: no cone; -2: planned, pf_pass decides), set by pf_cone_plan
    std::vector<int> cone_in, cone_out;  // C: per layer the request's trailing positions whose input / output is read (-1: every one)
    int *ring_xi = nullptr, *ring_yi = nullptr;  // STBL_PF_PARTS X (pf_x_async): pinned, a layer's pairs [ring_cap] (0: the sync before each group)
    float *ring_wts = nullptr;
    size_t ring_cap = 0;
    std::vector<uint8_t> led_mark;  // STBL_PF_LEDGER: per (layer, expert) 1 when it was cached at the end of the last pass
    int64_t ced_floor = -1;    // STBL_PF_PARTS Z: the request's first position the truncated layers compute (-1: none), set by pf_cone_plan
    std::vector<char> ced_on;  // Z: per layer whether it is truncated (its rows and window from ced_floor)
    // STBL_PF_SCHED (its hand-over): the ds_tick at the last prefill request's end (slots the decode path read since carry later ticks), this request's
    // end position, and per (layer, expert) of this request 1 routed, 2 routed in its last p.keep rows, 4 read by the decode path since the
    // last prefill request, 8 a guess read and kept unrouted (the draft head's groups after the layers, as in ev_freq: always 0)
    uint32_t hand_tick = 0;
    bool hand_pool = false;  // this request takes the expert pool: the cache is too small for the one order (pf_hand_begin; pf_sched reads it)
    int64_t hand_end = -1;
    std::vector<uint8_t> hand_mark;
    int64_t fk_end = -1;  // STBL_PF_PARTS 1: the prefill request's end position (its last rows), set by prefill / prefill_vl
    uint64_t head_bytes = 0;     // the headroom and reserve the cache was sized with (0: a fixed count of slots)
    bool own = false;            // STBL_PREFILL_MAX=auto: this prefill's buffers in memory of their own (pf_auto_cap, core/pf_auto.cu)
    uint8_t *own_buf = nullptr;  // they (pf_borrow; pf_return frees them)
    uint64_t reserve_bytes = 0;  // of head_bytes, the user's --reserve: STBL_CACHE_HEADROOM_GIB past the engine's own headroom
};

// The prefill buffers' allocator (pf_alloc): device buffers bump-allocated (256-byte aligned) from base (null: only counted
// into p.bytes), pinned host buffers allocated (unless counting) and listed in p.pinned.
struct PfAlloc {
    PfState &p;
    uint8_t *base;
    void *raw(size_t bytes) {
        void *d = base ? base + p.bytes : nullptr;
        p.bytes += (bytes + 255) & ~(size_t)255;
        return d;
    }
    float *dev(size_t n) { return (float *)raw(n * 4); }
    uint16_t *dev16(size_t n) { return (uint16_t *)raw(n * 2); }
    int *devi(size_t n) { return (int *)raw(n * sizeof(int)); }
    template <class T>
    void host(T *&ptr, size_t bytes) {
        ptr = nullptr;
        p.host_bytes += bytes;
        if (!base) return;
        void *h;
        CK(cudaMallocHost(&h, bytes));
        p.pinned.push_back(h);
        ptr = (T *)h;
    }
};
