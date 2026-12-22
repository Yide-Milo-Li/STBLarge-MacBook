// split_engine.py: stbl/model.cu lines 4593-5191, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

void head_rows_open(stbl_model *m);  // STBL_HEAD_ROWS: at the end of model.cu
double ds_pf_rows_reserve_gib(const stbl_model *m);  // models/deepseek_v41/pf_reserve.cu: at the end of model.cu

// The expert cache's slots from MemAvailable (load), no more than it can fill: every expert of its groups (those their owner does not
// keep resident), the slots the layer-wise prefill borrows, and a forward's own (load's condition after the allocation: its routed
// experts, STBL_WAVE's pinned next-layer ones, one to read into). Where all of them fit, the rest of MemAvailable stays free
// (STBL_CACHE_CAP_ALL=0: every slot that fits); otherwise `slots` as it is.
int cache_cap(const stbl_model *m, int slots, uint64_t expert_bytes) {
    int64_t all = 0;
    for (const ExpertGroup &x : m->xg)
        if (!x.resident) all += x.experts;
    const int64_t borrow = m->lwp ? (int64_t)((m->lwp->bytes + expert_bytes - 1) / expert_bytes) : 0;
    const int64_t own = 2 * (int64_t)std::min(kMaxPos * m->c.topk, m->c.experts) + 1, cap = all + borrow + own;
    if (slots <= cap) return slots;
    fprintf(stderr, "stbl: expert cache capped at %lld slots: every expert of its groups %lld, the layer-wise prefill's %lld, a forward's "
            "%lld; %.1f GiB of the room left free (STBL_CACHE_CAP_ALL=0: every slot that fits)\n", (long long)cap, (long long)all,
            (long long)borrow, (long long)own, (slots - cap) * (double)expert_bytes / (1LL << 30));
    return (int)cap;
}

void load(stbl_model *m, const char *path, int ctx, int slots) {
    // eager module loading: no kernel's first launch waits for the device under lazy loading
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    // and a hardware queue per stream: a stream must not hold up the read copies of a stream that would share its queue
    // (18+ streams with the io_uring copy streams; 8 queues by default)
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);
    const size_t uploaded0 = g_uploaded;  // this load's resident weights (stbl_model::resident)
    std::string e;
    std::string dir = path;
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    m->recipe = make_recipe(dir);
    if (!m->f.open(dir, e)) throw std::runtime_error(e);
    const StDir &f = m->f;
    CkptMeta g;  // config.json (safetensors.cpp), then the recipe's records (DeepSeek-V4.1: the Engram layout)
    if (!g.open(dir, e)) throw std::runtime_error(e);
    m->recipe->meta(g, dir);
    g.dump();
    Cfg &c = m->c;
    m->recipe->load(m, g, LoadStep::kConfig);
    load_fail_at("files");
    c.router = m->recipe->router(g);
    c.xw = m->recipe->expert_width(m);
    if (!c.xw) c.xw = c.dim;
    if (c.router.n_group != 1 || c.router.topk_group != 1) throw std::runtime_error("grouped expert selection is not supported");
    if (c.router.fn != ScoreFn::kSqrtSoftplus && c.router.fn != ScoreFn::kSigmoid) throw std::runtime_error("no kernel for the router's score function");
    if (c.router.sum_rule == SumRule::kPairTree && (c.topk < 1 || c.topk > 64 || (c.topk & (c.topk - 1))))
        throw std::runtime_error(std::string(m->recipe->name()) + ": the router's pair-tree sum (RouterSpec::sum_rule kPairTree) takes a power "
                                 "of 2 up to 64 routed experts; the checkpoint's routed experts per token (Cfg::topk, from the config's "
                                 "num_experts_per_tok) is " + std::to_string(c.topk));
    if (c.router.sum_rule == SumRule::kRankTree && (c.topk < 1 || c.topk > 64))
        throw std::runtime_error(std::string(m->recipe->name()) + ": the router's rank-order tree sum (RouterSpec::sum_rule kRankTree) takes up to 64 "
                                 "routed experts; the checkpoint routes " + std::to_string(c.topk));
    if (c.router.rank_rule == RankRule::kTorchSorted && (c.topk < 1 || c.topk > 32))
        throw std::runtime_error(std::string(m->recipe->name()) + ": torch.topk's rank order (RouterSpec::rank_rule kTorchSorted) is its 32-slot "
                                 "sort's, for up to 32 routed experts; the checkpoint routes " + std::to_string(c.topk));
    // A context past the checkpoint's max_position_embeddings (config.json): positions the model was not trained for, its output
    // not to be trusted; refused before anything is allocated (STBL_CTX_OVER_CONFIG=1: allowed)
    if (const auto mp = g.kv.find("max_position_embeddings"); mp != g.kv.end() && mp->second.size() == 1) {
        char *end = nullptr;
        const long long lim = strtoll(mp->second[0].c_str(), &end, 10);
        const char *ov = getenv("STBL_CTX_OVER_CONFIG");
        if (end && !*end && lim > 0 && (long long)ctx > lim && !(ov && ov[0] && atoi(ov)))
            throw std::runtime_error("context " + std::to_string(ctx) + " exceeds the model's max_position_embeddings " + mp->second[0] +
                                     " (config.json): pass --ctx " + mp->second[0] + " or less (STBL_CTX_OVER_CONFIG=1 allows it)");
    }
    m->ctx = ctx;
    // the compute stream at the highest priority: work on the copy streams only takes the SMs it leaves
    int prio_lo, prio_hi;
    CK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    CK(cudaStreamCreateWithPriority(&m->st, cudaStreamNonBlocking, prio_hi));

    m->L.resize(c.layers);
    gdec_decide(dir);  // STBL_GDEC_P7 (core/gdec_store.cu): on an x64 directory only; the recipe's weights and draft head follow it
    m->recipe->load(m, g, LoadStep::kWeights);  // the resident weights: upload / upload_f32 count them (stbl_model::resident)
    {  // the output head: the core reads it as BF16 [vocab][dim] (engine_forward, prefill_pass, spec, head, calib); by its bytes
        auto u = std::find_if(g_up_list.rbegin(), g_up_list.rend(), [&](const std::pair<const void *, size_t> &x) { return x.first == m->head; });
        if (!m->head || u == g_up_list.rend() || u->second != (size_t)c.vocab * c.dim * 2)
            throw std::runtime_error(std::string(m->recipe->name()) + ": the output head is not " + std::to_string((size_t)c.vocab * c.dim * 2) +
                                     " uploaded bytes: the core reads it as BF16 [vocab][dim] (an F16 head of the same bytes is not told "
                                     "apart by this check); a head of another type needs its own GEMV in the core");
    }
    uint64_t ckpt_expert_bytes = 0;  // the checkpoint's largest expert: the derived switches' E, whatever store the experts come from
    for (const Layer &l : m->L) ckpt_expert_bytes = std::max(ckpt_expert_bytes, l.xs.slot);
    // the checkpoint's expert segments, before a derived store (STBL_F12 below, STBL_ENT / an x64 directory further down) points
    // the tables at its files: the calibration (core/calib.cu) reads these, the checkpoint's shards, whatever store the experts
    // come from. ckpt_seg: per layer its segments' count, then kExpSegs code bytes; ckpt_src: per layer, segment and expert,
    // shard << 48 | the codes' offset
    std::vector<uint64_t> ckpt_seg((size_t)c.layers * (kExpSegs + 1), 0), ckpt_src((size_t)c.layers * kExpSegs * c.experts, 0);
    for (int il = 0; il < c.layers; il++) {
        const ExpertLayout &xs = m->L[il].xs;
        ckpt_seg[(size_t)il * (kExpSegs + 1)] = (uint64_t)xs.nseg;
        for (int p = 0; p < xs.nseg; p++) {
            ckpt_seg[(size_t)il * (kExpSegs + 1) + 1 + p] = xs.seg[p].bytes;
            for (int e = 0; e < c.experts && e < (int)xs.src[p].size(); e++)
                ckpt_src[((size_t)il * kExpSegs + p) * c.experts + e] = (uint64_t)xs.src[p][e].shard << 48 | xs.src[p][e].w;
        }
    }
    // STBL_F12: the MoE layers' segments turned to the f12 directory's blocks (core/f12_store.cu); unless the recipe opened
    // STBL_F11's F11 form already (core/f11_store.cu, at its kWeights)
    if (!m->f12) m->f12 = f12_open(m, dir);
    uint64_t expert_bytes = 0;  // a cache slot: the largest expert of any layer
    for (const Layer &l : m->L) expert_bytes = std::max(expert_bytes, l.xs.slot);
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        l.kind = m->recipe->layer_kind(m, il);
        if (l.kind == LayerKind::kDense) {  // the core's look-ahead and guesses target the next layer as an MoE layer
            if (il > 0 && m->L[il - 1].kind != LayerKind::kDense)
                throw std::runtime_error("layer " + std::to_string(il) + ": a dense layer after an MoE layer is not run by the core");
            continue;
        }
        check_layout(l.xs, "layer " + std::to_string(il));
        l.xop = &m->recipe->expert_op(il);
        if (m->f12) {  // STBL_F12: the recipe's arithmetic on f12 blocks
            if (!l.xop->f12) throw std::runtime_error(std::string("STBL_F12: ") + m->recipe->name() + " has no f12 form of its experts' arithmetic (ExpertOp::f12)");
            l.xop = l.xop->f12;
        }
        // the core's expert loops (moe, the stall-time wave, the guesses' approximate sums, the prefill's sum) have the branches
        // for the forms of core/expert_store.h: two or three matrices, the weights in the act or on the outputs; experts at
        // another width than the model's (LatentMoE) go through the recipe's expert_combine (moe_sum)
        const std::string at = "layer " + std::to_string(il) + ": ";
        if (l.xop->matrices != l.xs.matrices || (l.xop->matrices != 2 && l.xop->matrices != 3))
            throw std::runtime_error(at + "the experts' segment table and their arithmetic disagree on the matrices");
        if (l.xop->at != c.router.at) throw std::runtime_error(at + "the routing rule and the experts' arithmetic disagree on where the weights go");
        if (l.xop->matrices == 2 && !l.xop->act2) throw std::runtime_error(at + "two matrices need ExpertOp::act2");
        if (l.xop->sum_order == SumOrder::kTorchTopk && (l.xop->at != WeightAt::kOnOutput || !l.xop->sum_ids))
            throw std::runtime_error(at + std::string(m->recipe->name()) + ": ExpertOp::sum_order kTorchTopk needs the weights on the "
                                     "outputs (kOnOutput) and the routed ids (sum_ids)");
    }
    const char *dsp = getenv("STBL_DSPARK");  // set and not 0: the draft head too
    if (dsp && dsp[0] && strcmp(dsp, "0")) {  // before the cache is sized from free memory
        m->drafter = m->recipe->drafter(m, g, expert_bytes);
        if (!m->drafter) throw std::runtime_error(std::string("STBL_DSPARK: ") + m->recipe->name() + " has no draft head");
        draft_head_init(m);
        const DraftCalib &k = m->drafter->cal;  // the conf auto rule's priors
        m->dc_b = k.dc_b, m->dc_hm = k.dc_hm, m->dc_m = k.dc_m, m->rt_tok = k.rt_tok, m->rt_sec = k.rt_sec;
    }
    for (Layer &l : m->L) m->xg.push_back({&l.xs, c.experts, false});  // the expert groups: the layers, the drafter's
    if (m->drafter)
        for (const ExpertGroup &x : m->drafter->groups(m)) m->xg.push_back(x);
    for (const ExpertGroup &x : m->xg)
        if (x.experts > c.experts) throw std::runtime_error("a draft expert group larger than a layer's");  // ev_freq's stride
    {  // STBL_DS_NOWAIT: the drafter's groups, when they are in the cache and of one size
        int stride = 0;
        bool ok = m->xg.size() > (size_t)c.layers;
        for (size_t g = c.layers; g < m->xg.size(); g++) {
            if (m->xg[g].resident || (stride && m->xg[g].experts != stride)) ok = false;
            stride = m->xg[g].experts;
        }
        m->nw_stride = ok ? stride : 0;
    }
    if (!gdec_xopen(m, dir)) m->ent = ent_open(m, dir);  // STBL_ENT: the groups' segment tables to the derived files (nullptr: off; an x64 directory: m->gdec)
    expert_bytes = gdec_p7_open(m, expert_bytes);  // STBL_GDEC_P7: the slots in the 7-bit form (core/gdec_store.cu); else as they were
    const char *hs = getenv("STBL_HEAD_SCREEN");
    m->head_screen = hs && hs[0] ? atoi(hs) : m->dh.head8 || m->dh.head6 ? 1 : 0;
    if (m->head_screen) head_screen_init(m);  // so is its FP8 copy when the draft has none
    head_rows_open(m);  // STBL_HEAD_ROWS: the last use of the head's device copy is behind, the cache not yet sized
    if (!m->recipe->pf_layerwise())
        fprintf(stderr, "stbl: %s has no layer-wise prefill: prompts run as forwards of %d positions\n", m->recipe->name(), kMaxPos);
    else if (const char *pl = getenv("STBL_PREFILL_LAYERWISE"); !pl || !pl[0] || atoi(pl)) {  // buffers: borrowed slots (prefill.cuh)
        m->lwp = new PfState();
        PfState &p = *m->lwp;
        auto env = [](const char *k, int d) {
            const char *v = getenv(k);
            return v && v[0] ? atoi(v) : d;
        };
        const char *pmx = getenv("STBL_PREFILL_MAX");
        p.auto_cap = !pmx || !pmx[0] || !strcmp(pmx, "auto");  // the passes' length at each prefill (core/prefill_pass.cu pf_auto_cap), 16384 the floor
        p.cap = std::max(1, std::min(p.auto_cap ? 16384 : env("STBL_PREFILL_MAX", 16384), ctx));
        p.sub = std::max(8, std::min(env("STBL_PF_SUB", pff_load_sub(256)), p.cap));  // (STBL_PF_FAST 7 or more: core/pf_fast.cu)
        if (p.sub > 32768)  // a sub-chunk's positions are grid y / z dimensions (65,535 at most) and int element counts of its kernels
            throw std::runtime_error("STBL_PF_SUB: a sub-chunk of " + std::to_string(p.sub) + " positions is past the layer-wise prefill's "
                                     "32768: set STBL_PF_SUB to 32768 or less");
        p.lazy = env("STBL_PF_LAZY", 1);
        p.ahead = env("STBL_PF_AHEAD", 512);
        p.tr = env("STBL_PF_TR", 2) == 1 ? 1 : 2;
        p.min_n = env("STBL_PF_MIN", 64);
        p.all_n = env("STBL_PF_ALL", 0);
        p.par = std::max(1, env("STBL_PF_PAR", 8));
        p.timing = env("STBL_PF_TIMING", 0);
        p.keys = env("STBL_PF_KEYS", 0);
        if (const char *d = getenv("STBL_PF_DUMP"); d && d[0] && !(p.dump = fopen(d, "wb"))) throw std::runtime_error("cannot open STBL_PF_DUMP");
        if (m->L[0].kind == LayerKind::kDense && !m->recipe->pf_dense_layers())
            throw std::runtime_error(std::string(m->recipe->name()) + ": no dense layers in the layer-wise prefill: STBL_PREFILL_LAYERWISE=0");
        if (c.xw != c.dim && !m->recipe->pf_combines())  // its sum (ExpertOp::pf_sum) adds the shared FFN at one width
            throw std::runtime_error(std::string(m->recipe->name()) + ": no LatentMoE combine in the layer-wise prefill: STBL_PREFILL_LAYERWISE=0");
        pf_alloc(m, p, p.cap, nullptr);  // counts only
        fprintf(stderr, "stbl: layer-wise prefill: %d positions per pass, up to %.2f GiB borrowed from the expert cache\n", p.cap,
                p.bytes / (double)(1 << 30));
        pff_parts_note(m);  // parts 1, 3 (STBL_PF_PARTS, modes 11, 12) that this model does not have (core/pf_fast.cu)
        if (p.auto_cap) pf_auto_line(m, p, ctx);  // STBL_PREFILL_MAX=auto: the buffers of longer passes (counted; p's as above after)
    }
    slots = nursery_open(m, slots, expert_bytes);  // STBL_NURSERY (experimental): before the cache takes the rest
    if (m->f12 && m->nur_n) throw std::runtime_error("STBL_F12 with STBL_NURSERY is not supported");
    double head_gib = -1;  // the headroom the cache was sized with (STBL_MEMGUARD's growth keeps it)
    const bool fixed_slots = slots > 0;
    stbl_upload_stage_free();  // the uploads' stage (the resident weights', the draft head's), before the memory left is measured
    if (slots <= 0) {
        // MemAvailable less the headroom; on GB10 cudaMemGetInfo counts only MemFree, which leaves out the page cache Linux can
        // give back
        uint64_t avail_kb = 0;
        if (FILE *mi = fopen("/proc/meminfo", "r")) {
            char line[128];
            while (fgets(line, sizeof line, mi))
                if (sscanf(line, "MemAvailable: %lu kB", &avail_kb) == 1) break;
            fclose(mi);
        }
        // Headroom left to the rest of the process and the system: STBL_CACHE_HEADROOM_GIB, or by default (turbo: the machine
        // is ours) kTurboBaseGiB plus the host memory that grows with the sequence (Engram history, the caller's token lists:
        // kHostPerPos bytes per position of ctx); the KV buffers of ctx are allocated above, so MemAvailable already lacks them.
        // STBL_CACHE_RESERVE_GIB more for host buffers the caller will fill later (serve.py: its saved sessions).
        const char *hr = getenv("STBL_CACHE_HEADROOM_GIB"), *rs = getenv("STBL_CACHE_RESERVE_GIB");
        const double clr = cl_pf_load_reserve_gib(m, m->lwp ? m->lwp->cap : 0);  // STBL_CLUSTER_WORKER set at the load: room for a split prefill's buffers (core/cluster.cu)
        const double pfr = pff_load_reserve_gib();  // STBL_PF_FAST set at the load: room for cuBLAS and its arena (core/pf_fast.cu)
        const double kvr = ds_pf_rows_reserve_gib(m);  // and for the attention rows' BF16 copies, which grow with the context
        const double vrr = m->recipe->load_reserve_gib(m, dir);  // the recipe's own later allocations (a vision tower)
        const double own = kTurboBaseGiB + (double)ctx * kHostPerPos / (1LL << 30), hrg = hr && hr[0] ? atof(hr) : own;
        const double head = hrg + (rs && rs[0] ? atof(rs) : 0.0) + pfr + clr + vrr + kvr;
        if (pfr > 0) fprintf(stderr, "stbl: STBL_PF_FAST: %.2f GiB kept out of the expert cache for cuBLAS and its arena\n", pfr);
        if (kvr > 0) fprintf(stderr, "stbl: STBL_PF_FAST: %.2f GiB more kept out of the expert cache for the attention rows' BF16 copies (ctx %d)\n", kvr, ctx);
        if (clr > 0) fprintf(stderr, "stbl: cluster: %.2f GiB kept out of the expert cache for a split prefill's buffers\n", clr);
        if (vrr > 0) fprintf(stderr, "stbl: %s: %.2f GiB kept out of the expert cache for the vision tower\n", m->recipe->name(), vrr);
        head_gib = head;
        if (m->lwp)  // (STBL_PREFILL_MAX=auto: core/pf_auto.cu)
            m->lwp->head_bytes = (uint64_t)(head * (1LL << 30)), m->lwp->reserve_bytes = (uint64_t)(std::max(0.0, hrg - own) * (1LL << 30));
        const int64_t room = (int64_t)(avail_kb << 10) - (int64_t)(head * (1LL << 30));
        slots = (int)std::max<int64_t>(0, room / (int64_t)expert_bytes);
        if (const char *ca = getenv("STBL_CACHE_CAP_ALL"); !(ca && ca[0] && !atoi(ca))) slots = cache_cap(m, slots, expert_bytes);
        if (const char *mx = getenv("STBL_CACHE_MAX_GIB"); mx && mx[0] && atof(mx) > 0)  // a fixed upper bound
            slots = (int)std::min<int64_t>(slots, (int64_t)(atof(mx) * (1LL << 30)) / (int64_t)expert_bytes);
        if (slots < c.topk) throw std::runtime_error("not enough memory for the expert cache");
        fprintf(stderr, "stbl: expert cache %d slots (%.1f GiB)\n", slots, slots * (double)expert_bytes / (1 << 30));
    }
    if (stbl_p7c_layout10())
        slots = kc13::budget(slots, fixed_slots, c.topk, expert_bytes, kc11_index_bytes(m));
    m->ec.slots = slots;
    m->ec.slot_bytes = expert_bytes;
    // The load read the resident weights through the shards' mappings (about 10 GiB of mapped page cache, which reclaim can only
    // take by unmapping). Unmapped here, so the reclaim the cache allocation below wakes can take that page cache, clean, before
    // it swaps out anonymous pages; out of the page cache once the cache is allocated (below). Anything read from the mappings or
    // files later faults in again. STBL_LOAD_DROPCACHE=1: out of the page cache here, before the allocation (the earlier default,
    // which left the reclaim nothing but anonymous pages to take); 0: kept.
    const char *ldc = getenv("STBL_LOAD_DROPCACHE");
    const int load_drop = !ldc || !ldc[0] ? 2 : atoi(ldc);
    if (load_drop)
        for (size_t i = 0; i < f.fd.size(); i++) {
            if (i < f.map.size()) madvise((void *)f.map[i], f.size[i], MADV_DONTNEED);
            if (load_drop != 2) posix_fadvise(f.fd[i], 0, 0, POSIX_FADV_DONTNEED);
        }
    mg_open(m, head_gib);  // STBL_MEMGUARD: dslot_alloc maps the cache in bands
    {  // STBL_SLOT_POOLS (core/slot_pools.cu): the same bytes in pools of slots by expert size, counted in units
        uint64_t ub = expert_bytes;
        const int units = sp_plan(m, slots, ub, fixed_slots);
        if (m->sp) slots = units, expert_bytes = ub, m->ec.slots = units, m->ec.slot_bytes = ub;
    }
    if (const char *ds = getenv("STBL_DIRECT_SLOT"); ds && ds[0] && atoi(ds)) m->ec.mem = dslot_alloc(m, f.paths, slots, expert_bytes,
                                                                                        m->lwp ? m->lwp->bytes : 0);
    if (m->sp) slots = sp_trim(m, slots, expert_bytes), m->ec.slot_bytes = expert_bytes;  // STBL_SLOT_POOLS: within what dslot_alloc kept
    m->ec.slots = slots;
    if (!m->ec.mem && cband_on()) {  // STBL_CACHE_BANDS (core/io_uring.cu): device memory in bands in place of one cudaMalloc
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE, prop.location.id = 0;
        CUmemAccessDesc ad = {};
        ad.location = prop.location, ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        size_t gran = 0;
        int nb = 0;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || !gran)
            throw std::runtime_error("STBL_CACHE_BANDS: no device allocation granularity");
        const size_t sz = ((size_t)slots * expert_bytes + gran - 1) / gran * gran;
        if (!(m->ec.mem = (uint8_t *)cband_map(sz, gran, prop, &ad, 1, &nb)))
            throw std::runtime_error("STBL_CACHE_BANDS: mapping the expert cache in bands of device memory failed");
        m->ec_map = 4, m->ec_map_bytes = sz;  // (stbl_close frees it by this, also when the load stops below)
        cb_record(m, (CUdeviceptr)m->ec.mem, sz, cband_bytes(gran), slots, expert_bytes, prop, &ad, 1);
        fprintf(stderr, "stbl: STBL_CACHE_BANDS: device expert cache %d slots (%.1f GiB) in %d bands of %.0f MiB\n", slots,
                sz / (double)(1 << 30), nb, cband_bytes(gran) / 1048576.0);
    }
    if (!m->ec.mem) CK(cudaMalloc(&m->ec.mem, (size_t)slots * expert_bytes));
    if (load_drop == 2) {
        for (int fd : f.fd) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        fprintf(stderr, "stbl: load: the shards' page cache dropped after the expert cache was allocated (STBL_LOAD_DROPCACHE=1: before)\n");
    }
    m->ds_use.assign(slots, 0);
    if (m->mg && !m->mg->base) {  // the guard unmaps bands of the host NUMA cache only
        fprintf(stderr, "stbl: STBL_MEMGUARD off: the expert cache is not STBL_DIRECT_SLOT's host NUMA memory\n");
        if (m->mg->log) fclose(m->mg->log);
        delete m->mg;
        m->mg = nullptr;
    }
    if (m->lwp) m->lwp->pool_n = std::max(0, std::min(m->lwp->pool_n, (m->sp ? m->sp->p[m->sp->big].n : slots) / 4));  // (pools: the largest slots)
    const char *rt = getenv("STBL_READ_THREADS");
    const int readers = std::max(1, std::min(rt && rt[0] ? atoi(rt) : 4, 16));
    m->rstage.resize(readers);
    m->rstream.resize(readers);
    for (int w = 0; w < readers; w++) {
        CK(cudaMallocHost(&m->rstage[w], kStage));
        if ((uintptr_t)m->rstage[w] % kAlign) throw std::runtime_error("reader stage is not page aligned");  // O_DIRECT needs it
        CK(cudaStreamCreateWithFlags(&m->rstream[w], cudaStreamNonBlocking));
    }
    m->direct = true;  // O_DIRECT descriptors for the expert reads, or buffered ones where the file system refuses it
    for (const std::string &p : f.paths) {
        m->rfd.push_back(open(p.c_str(), O_RDONLY | O_DIRECT));
        if (m->rfd.back() < 0) m->direct = false;
    }
    if (!m->direct && m->dslot) {  // STBL_DIRECT_SLOT: the pieces are copied from the stage into the host NUMA slots
        m->dslot = false;
        fprintf(stderr, "stbl: STBL_DIRECT_SLOT: no O_DIRECT descriptors, reads go through the stage\n");
    }
    if (!m->direct) {
        for (int d : m->rfd)
            if (d >= 0) close(d);
        m->rfd = f.fd;
    }
    if (m->f12) f12_fds(m);  // the f12 files' descriptors after the shards'
    load_fail_at("cache");
    m->recipe->load(m, g, LoadStep::kFiles);
    // the machine's numbers (core/calib.cu: calib.json, or measured once) and the switches derived from them and the model
    // (core/knobs.cu; set in the environment, a switch keeps its value)
    calibrate(m, ckpt_seg, ckpt_src);
    m->disk_bpms = m->calib.disk_bpms();
    int moe_layers = 0;
    for (const Layer &l : m->L) moe_layers += l.kind == LayerKind::kMoE;
    // STBL_KNOB_SNAP=P (default off): the switches derived from the reference D (core/calib.h) when the measured D is within P
    // percent of it, so that a drive like the reference's gets the same whole-number switches (SPEC_CAP, PREFETCH) whatever the
    // measuring noise; D itself (STBL_SPEC_WAIT's read estimate) is kept
    double knob_gbps = m->calib.disk_gbps;
    if (const char *v = getenv("STBL_KNOB_SNAP"); v && v[0] && atof(v) > 0) {
        const bool near = fabs(knob_gbps / kRefDiskGbps - 1) * 100 <= atof(v);
        fprintf(stderr, "stbl: STBL_KNOB_SNAP %g%%: D %.2f GB/s %s the reference %.2f: switches from %.2f\n", atof(v), knob_gbps,
                near ? "near" : "not near", kRefDiskGbps, near ? kRefDiskGbps : knob_gbps);
        if (near) knob_gbps = kRefDiskGbps;
    }
    const Knobs kn = derive_knobs({moe_layers, c.experts, c.topk, (double)ckpt_expert_bytes, knob_gbps * 1e9});
    fprintf(stderr, "stbl: switches from the model and D: SPEC_TOPK %d, HEAT_SOFT K %d, PREFETCH_VERIFY %d, PREFETCH %d, SPEC_CAP %d, "
            "EVICT_TAIL %d, EVICT_LONG tail %d (each unless set)\n", kn.spec_topk, kn.heat_soft_k, kn.pf_verify, kn.prefetch, kn.spec_cap,
            kn.evict_tail, kn.evict_long_tail);
    m->ev_soft_k = kn.heat_soft_k;  // STBL_HEAT_SOFT's K: its environment below
    if (const char *cc = getenv("STBL_CACHE_CHECK"); cc && cc[0] && atoi(cc)) {  // keyed by the pieces' O_DIRECT fds
        for (size_t i = 0; i < m->rfd.size(); i++)
            m->cc_fd[m->rfd[i]] = open((i < f.paths.size() ? f.paths[i] : m->f12->paths[i - f.paths.size()]).c_str(), O_RDONLY);
        fprintf(stderr, "stbl: STBL_CACHE_CHECK: every piece the io_uring reader lands compared with the file (%s); not checked: "
                "STBL_URING=0's staged reads (land_piece), the layer-wise prefill's expert pool\n",
                m->dslot ? "direct reads, in the host NUMA slot" : "staged reads, read back from the device slot after their copy");
    }
    if (m->ent) ent_fds(m);  // STBL_ENT: after the shards' descriptors (and STBL_CACHE_CHECK's, which are the shards' only)
    if (m->gdec) gdec_xfds(m);  // STBL_GDEC: an x64 directory's, likewise
    m->recipe->load(m, g, LoadStep::kRows);

    const size_t n = (size_t)c.hc * c.dim, qd = (size_t)c.scratch, NP = kMaxPos;
    m->h = dalloc(NP * n); m->h2 = dalloc(NP * n); m->res = dalloc(NP * n);
    m->xn = dalloc(NP * c.dim); m->sub = dalloc(NP * c.dim);
    m->xq = dalloc(NP * std::max<size_t>(qd, 32768));
    m->recipe->load(m, g, LoadStep::kStream);
    m->t0 = dalloc(NP * std::max<size_t>(c.dim, qd));
    m->recipe->load(m, g, LoadStep::kScratch);
    m->router = dalloc(3 * NP * c.experts); m->moe_xq = dalloc(NP * std::max(c.dim, c.xw));  // router, router2, router3 (moe_front)
    size_t gi = c.inter;  // the gate / up outputs per pair (two matrices: both in moe_g)
    for (const Layer &l : m->L) gi = l.xop && l.xop->matrices == 2 ? 2 * (size_t)c.inter : gi;
    m->moe_g = dalloc(NP * c.topk * gi);  // one row per (position, rank) pair; also the shared expert's
    m->moe_u = dalloc(NP * c.topk * c.inter); m->moe_mid = dalloc(NP * c.topk * c.inter);
    m->moe_out = dalloc(NP * c.dim);
    m->moe_eo = dalloc(NP * c.topk * c.xw);
    if (c.xw != c.dim) m->moe_lat = dalloc(NP * c.xw);  // LatentMoE only
    // the expert loops launch kMxBatch / 2 experts (their gate and up: kMxBatch matrices) and SwiGLU over kMxBatch pairs at a
    // time, whatever the top k; an expert's columns are its positions
    if (kMaxPos > kMxBatch / 2) throw std::runtime_error("batched expert kernels too narrow");
    m->router2 = m->router + NP * c.experts;
    m->router3 = m->router2 + NP * c.experts;
    CK(cudaMallocHost(&m->route_h, 3 * NP * c.experts * sizeof(float)));
    for (int i = 0; i < 2; i++) {
        CK(cudaEventCreateWithFlags(&m->route_ev[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&m->route2_ev[i], cudaEventDisableTiming));
    }
    if (const char *wv = getenv("STBL_WAVE"); !wv || !wv[0] || atoi(wv)) {  // kMaxPos * topk pairs
        const size_t P = (size_t)kMaxPos * c.topk;
        m->wave = 1;
        m->wave_x = dalloc((size_t)kMaxPos * c.dim), m->wave_xq = dalloc((size_t)kMaxPos * c.xw), m->wave_eo = dalloc(P * c.xw);
        m->wave_g = dalloc(P * gi), m->wave_u = dalloc(P * c.inter), m->wave_mid = dalloc(P * c.inter);
        CK(cudaMallocHost(&m->wave_eq, kMaxPos * sizeof(int)));
        CK(cudaEventCreateWithFlags(&m->wave_ev, cudaEventDisableTiming));
    }
    if (const char *gr = getenv("STBL_GRAPH"); gr && gr[0]) m->graphs = atoi(gr) != 0;
    if (const char *fz = getenv("STBL_FUSE"); fz && fz[0]) m->fuse = atoi(fz) & 3;
    if (const char *gm = getenv("STBL_GEMV_MERGE"); gm && gm[0]) m->gmerge = atoi(gm) & 15;
    m->recipe->load(m, g, LoadStep::kSwitches);
    {  // a necessary condition (take_slot): a forward of kMaxPos positions may hold this layer's routed experts and, with
       // STBL_WAVE, the next layer's pinned ones at once, and needs one more slot to read into
        const int need = (m->wave ? 2 : 1) * std::min(kMaxPos * c.topk, c.experts) + 1;
        if (m->ec.slots < need) {
            char why[512];
            snprintf(why, sizeof why, "expert cache too small: %d slots; a forward of %d positions may need %d at once (its routed experts%s "
                     "and one to read into), %.1f GiB: a larger STBL_CACHE_MAX_GIB (or more slots). A necessary condition only: with "
                     "it met, a large backlog of prefetches can still use up the cache (take_slot's error)", m->ec.slots, kMaxPos, need,
                     m->wave ? ", STBL_WAVE's pinned next-layer experts" : "", need * (double)m->ec.slot_bytes / (1 << 30));
            throw std::runtime_error(why);
        }
    }
    CU(cuMemAlloc(&m->d_pos, 4));
    state_build(m);  // every state buffer exists now (the draft head's too)
    // STBL_PF_ENGRAM_THREADS=auto: the row reads' threads into m->calib (hist, set by state_build: a recipe without it reads no Engram rows)
    if (pff_engram_auto() && m->state.hist && pff_part(kPfpEngram)) calib_row_threads(m, ckpt_seg, ckpt_src);
    {
        size_t ulog, uring;
        state_undo_sizes(m, ulog, uring);
        float *mem = dalloc(ulog);
        state_place_undo(m, mem, ulog, dalloc(uring));
    }
    const char *ahead = getenv("STBL_LOOKAHEAD");
    m->ahead = ahead && ahead[0] ? atoi(ahead) : 0;
    m->prefetch = knob_env("STBL_PREFETCH", kn.prefetch);
    const char *pf2 = getenv("STBL_PREFETCH2");
    m->prefetch2 = m->prefetch > 0 && pf2 && pf2[0] ? atoi(pf2) : 0;
    m->ahead = std::max(m->ahead, m->prefetch);
    m->recipe->load(m, g, LoadStep::kLookahead);
    if (m->recipe->lookahead(m)) {  // its scores' pinned rows
        CK(cudaMallocHost(&m->lens_h[0], 2 * NP * c.experts * sizeof(float)));
        m->lens_h[1] = m->lens_h[0] + NP * c.experts;
    }
    const char *pfd = getenv("STBL_PF_DEMOTE");
    m->pf_verify = knob_env("STBL_PREFETCH_VERIFY", kn.pf_verify);
    m->pf_demote = pfd && pfd[0] ? atoi(pfd) : 1;
    const char *pfe = getenv("STBL_PF_EARLY");
    m->pf_early = pfe && pfe[0] ? atoi(pfe) : 1;
    if (const char *v = getenv("STBL_PF_ABANDON"); v && v[0]) m->pf_abandon = atoi(v);
    if (const char *v = getenv("STBL_PF_REFINE"); v && v[0]) m->pf_refine = atoi(v);
    if (const char *v = getenv("STBL_PF_PROMOTE"); v && v[0]) m->pf_dem = atoi(v);
    if (const char *v = getenv("STBL_PF_ADAPT"); v && v[0]) m->pf_adapt = atoi(v);
    if (const char *v = getenv("STBL_PA_CAL"); v && v[0]) m->pa_cal = atoi(v);
    if (m->pa_cal & 16) m->pa_gamma = 0;
    if (const char *v = getenv("STBL_PF_OFF"); v && v[0]) {  // c:b[:p],...
        for (const char *q = v; *q;) {
            int c = -1, b = -1, pp = -1, k = 0;
            if (sscanf(q, "%d:%d%n", &c, &b, &k) >= 2) {
                q += k;
                if (*q == ':') pp = (int)strtol(q + 1, (char **)&q, 10);
                for (int x = 0; x < 2; x++)
                    if (c >= 0 && c < 3 && b >= 0 && b < 6 && (pp < 0 || pp == x)) m->pa_off[(c * 6 + b) * 2 + x] = true;
            }
            while (*q && *q != ',') q++;
            if (*q == ',') q++;
        }
        if (!m->pf_adapt) m->pf_adapt = 1;
    }
    if (const char *v = getenv("STBL_PF_BW_MS"); v && v[0]) m->pa_bw = atof(v);
    if (const char *v = getenv("STBL_PF_KEEPQ"); v && v[0]) m->pf_keep = atoi(v);
    if (const char *v = getenv("STBL_PF_COLDCAP"); v && v[0] && atoi(v)) {
        m->pf_coldcap = 1;
        fprintf(stderr, "stbl: STBL_PF_COLDCAP: a guess's count counts the uncached experts it reads\n");
    }
    if (const char *v = getenv("STBL_PF_NOTAKE"); v && v[0]) m->pf_notake = atoi(v);
    if (const char *v = getenv("STBL_PF_PIECE"); v && v[0])
        m->pf_piece = std::max<uint64_t>(64, std::min<uint64_t>(kPiece >> 10, (uint64_t)atoi(v))) << 10;
    const char *pth = getenv("STBL_PF_THRESH");
    m->pf_thresh = pth && pth[0] ? (float)atof(pth) : 0.f;
    const char *evh = getenv("STBL_EVICT_HALF");
    m->ev_tail = knob_env("STBL_EVICT_TAIL", kn.evict_tail);
    if (evh && evh[0]) m->ev_half = atof(evh);
    m->ev_tail0 = m->ev_tail, m->ev_half0 = m->ev_half;
    if (m->ev_tail > 0) {
        const char *v = getenv("STBL_EVICT_LONG");
        double g = 1024, t = kn.evict_long_tail, h = 256;
        const int k = v && v[0] ? sscanf(v, "%lf,%lf,%lf", &g, &t, &h) : 1;
        m->ev_long = k >= 1 ? (int)g : 0, m->ev_long_tail = (int)t, m->ev_long_half = h;
        if (m->ev_long > 0)
            fprintf(stderr, "stbl: evict long: after %d positions, tail %d, time constant %g\n", m->ev_long, m->ev_long_tail, m->ev_long_half);
    }
    if (const char *hs = getenv("STBL_HEAT_SOFT"); hs && hs[0]) {
        m->ev_soft = atof(hs);
        if (const char *k2 = strchr(hs, ',')) m->ev_soft_k = std::max(c.topk, std::min(atoi(k2 + 1), c.experts));
        if (m->ev_soft > 0) fprintf(stderr, "stbl: heat soft counts %g^(rank - %d) to rank %d\n", m->ev_soft, c.topk, m->ev_soft_k);
    }
    m->ev_freq.assign(m->xg.size() * c.experts, 0.0);  // every expert group's (the draft head's too), c.experts apart
    evs_open(m);  // the eviction scan's copy of the LRU order (core/evict_scan.cu)
    if (const char *cl = getenv("STBL_COSTLOG"); cl && cl[0] && !(m->costlog = fopen(cl, "w")))
        throw std::runtime_error("cannot open STBL_COSTLOG");
    // STBL_HEAD_DUMP=<dir>: the draft's FP8 head copy (head8.bin, head8_s.bin) and, per draft round with a rule
    // (draft.bin) and per screened forward (main.bin), the output head's inputs, for offline analysis
    if (const char *hd = getenv("STBL_HEAD_DUMP"); hd && hd[0] && m->dh.head8) {
        const std::string d = hd;
        auto put = [&](const char *name, const void *p, size_t bytes) {
            std::vector<uint8_t> h(bytes);
            CK(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
            FILE *f = fopen((d + name).c_str(), "wb");
            if (!f || fwrite(h.data(), 1, bytes, f) != bytes) throw std::runtime_error("cannot write STBL_HEAD_DUMP");
            fclose(f);
        };
        put("/head8.bin", m->dh.head8, (size_t)c.vocab * c.dim);
        put("/head8_s.bin", m->dh.head8_s, (size_t)c.vocab / 32 * (c.dim / 32));
        m->hd_draft = fopen((d + "/draft.bin").c_str(), "wb"), m->hd_main = fopen((d + "/main.bin").c_str(), "wb");
        if (!m->hd_draft || !m->hd_main) throw std::runtime_error("cannot open STBL_HEAD_DUMP");
    }
    const char *dg = getenv("STBL_DSGUESS");
    m->dsguess = dg && dg[0] ? atoi(dg) : 0;
    m->dsg.assign((size_t)c.layers * 6, 0);
    m->rwait.assign((size_t)c.layers * 4, 0);
    const char *pt = getenv("STBL_PREFETCH_THREADS");
    if (m->ent) ent_late(m);  // STBL_ENT: refuses the switches it does not run with
    gdec_open(m);  // STBL_GDEC: an x64 directory's decode threads and the switch (no x64 directory: nothing)
    const char *ur = getenv("STBL_URING"), *ud = getenv("STBL_URING_DEPTH"), *up = getenv("STBL_URING_PF");
    if (!ur || !ur[0] || atoi(ur)) {
        const int depth = std::max(1, std::min(ud && ud[0] ? atoi(ud) : 16, 64));
        // generic: experimental (STBL_PF_DEFER)
        if (const char *v = getenv("STBL_PF_DEFER"); v && v[0]) m->pf_defer = std::max(0, std::min(atoi(v), 512));
        if (m->pf_defer) CK(cudaEventCreateWithFlags(&m->idle_ev, cudaEventDisableTiming));
        if (const char *v = getenv("STBL_PF_DEFER_FROM"); v && v[0]) m->pf_defer_from = std::max(0, atoi(v));
        uring_open(m, depth, up && up[0] ? std::max(1, atoi(up)) : std::min(depth, 8), m->pf_defer + (m->gdec ? gdec_extra(m) : 0));
    }
    const int pf_readers = m->prefetch > 0 && !m->ur ? std::max(1, std::min(pt && pt[0] ? atoi(pt) : 8, 16)) : 0;
    for (int t = 0; t < pf_readers; t++) m->pf_threads.emplace_back(prefetch_worker, m);
    load_fail_at("readers");
    m->recipe->load(m, g, LoadStep::kLate);
    m->logits = dalloc(NP * c.vocab);
    m->recipe->load(m, g, LoadStep::kLate2);
    CK(cudaDeviceSynchronize());  // the uploads and memsets above ran on the legacy stream, which m->st does not wait for
    const char *timing = getenv("STBL_TIMING");
    m->timing = timing && timing[0] ? atoi(timing) : 0;
    if (const char *tt = getenv("STBL_TEST_THROW"); tt && tt[0]) m->test_throw = atoi(tt);
    if (const char *tt = getenv("STBL_TEST_THROW_AFTER"); tt && tt[0]) m->test_throw_after = atoi(tt);
    if (const char *tt = getenv("STBL_TEST_READ_FAIL"); tt && atoi(tt) > 0) {
        const char *n = strchr(tt, ':');
        m->test_read_fail_n = n ? std::max(1, atoi(n + 1)) : 1, m->test_read_fail = atoi(tt) + m->test_read_fail_n - 1;
    }
    if (const char *sg = getenv("STBL_SEQ_GUARD"); sg && sg[0]) m->seq_guard = atoi(sg) != 0;
    m->tlast = std::chrono::steady_clock::now();
    const char *dump = getenv("STBL_DUMP");
    if (dump && dump[0] && !(m->dump = fopen(dump, "wb"))) throw std::runtime_error("cannot open STBL_DUMP");
    const char *routes = getenv("STBL_DUMP_ROUTES");
    if (routes && routes[0] && !(m->dump_routes = fopen(routes, "wb"))) throw std::runtime_error("cannot open STBL_DUMP_ROUTES");
    if (const char *pf = getenv("STBL_PREDICTOR"); pf && pf[0]) {
        m->pr_xs = dalloc(NP * c.dim);
        std::vector<float> one(c.dim, 1.f);
        m->pr_one = dalloc(c.dim);
        CK(cudaMemcpy(m->pr_one, one.data(), c.dim * 4, cudaMemcpyHostToDevice));
        std::string list = pf;
        for (size_t at = 0; at <= list.size();) {
            const size_t end = std::min(list.find(',', at), list.size());
            load_predictor(m, list.substr(at, end - at));
            at = end + 1;
        }
        int rank = 0;
        for (const Predictor &p : m->pr) rank = std::max(rank, p.rank);
        m->pr_h = dalloc(NP * rank);
    }
    if (const char *da = getenv("STBL_DRAFT_ALT"); da && da[0] && atoi(da)) m->draft_alt = true;
    if (const char *dt = getenv("STBL_DRAFT_TOPK"); dt && dt[0] && !(m->draft_topk = fopen(dt, "wb")))
        throw std::runtime_error("cannot open STBL_DRAFT_TOPK");
    const char *dl = getenv("STBL_DRAFT_LAZY");
    m->draft_lazy = !dl || !dl[0] || atoi(dl);
    if (const char *de = getenv("STBL_DRAFT_EXT"); de && de[0]) m->draft_ext = atoi(de) != 0;
    if (const char *v = getenv("STBL_DS_NOWAIT"); v && v[0]) m->nowait = atoi(v) & 7;
    if (const char *v = getenv("STBL_DS_NOWAIT_K"); v && v[0]) m->nowait_k = std::max(0, atoi(v));
    if (const char *dx = getenv("STBL_DRAFT_EXT_LOG"); dx && dx[0] && !(m->draft_ext_log = fopen(dx, "wb")))
        throw std::runtime_error("cannot open STBL_DRAFT_EXT_LOG");
    if (m->draft_alt || m->draft_topk || m->draft_ext_log || m->dsguess > 0 || m->costlog) m->draft_lazy = false;  // they read every draft
    const char *cp = getenv("STBL_CONF_DYN_VER");
    if (!cp || !cp[0]) cp = getenv("STBL_CONF_PRICE");  // the older name, still accepted when STBL_CONF_DYN_VER is not set
    if (cp && cp[0]) m->conf_dyn_ver = atoi(cp);
    if (const char *cl = getenv("STBL_CONF_LOG"); cl && cl[0] && !(m->conf_log = fopen(cl, "w")))
        throw std::runtime_error("cannot open STBL_CONF_LOG");
    if (const char *cf = getenv("STBL_CONF_FORCE"); cf && cf[0])
        for (const char *q = cf; *q;) {
            const int i = atoi(q);
            const char *c2 = strchr(q, ':');
            if (!c2 || i < 0) throw std::runtime_error("bad STBL_CONF_FORCE");
            if ((int)m->conf_force.size() <= i) m->conf_force.resize(i + 1, -1), m->conf_force_blk.resize(i + 1, 0);
            m->conf_force[i] = atoi(c2 + 1);
            const char *sl = strchr(c2, '/'), *cm = strchr(c2, ',');
            if (sl && (!cm || sl < cm)) {
                const int b = atoi(sl + 1);
                if (m->drafter && b != m->drafter->block() && b != m->drafter->cal.ext) throw std::runtime_error("bad STBL_CONF_FORCE block");
                m->conf_force_blk[i] = b;
            }
            const char *nx = strchr(c2, ',');
            q = nx ? nx + 1 : c2 + strlen(c2);
        }
    if (const char *cm = getenv("STBL_CONF_MARGIN"); cm && cm[0]) m->conf_margin = atoi(cm);
    if (const char *df = getenv("STBL_DRAFT_FORGET"); df && df[0]) m->draft_forget = atoi(df) != 0;
    if (const char *dc = getenv("STBL_DRAFT_CAL"); dc && dc[0] && atoi(dc)) {  // core/draft_cal.h
        if (m->drafter && m->conf_margin) {
            const DraftCalib &cl = m->drafter->cal;
            m->dcal = std::make_unique<DraftCal>();
            m->dcal->start(cl.mg_w[1], cl.mg_w[2]);
            fprintf(stderr, "stbl: STBL_DRAFT_CAL: the draft rule's acceptance curve fitted on the request's own verified drafts, from "
                            "the drafter's (%.4f + %.4f margin)\n", cl.mg_w[1], cl.mg_w[2]);
        } else {
            fprintf(stderr, "stbl: STBL_DRAFT_CAL: off (%s)\n", m->drafter ? "STBL_CONF_MARGIN=0: the rule prices no margin" : "no draft head");
        }
    }
    if (const char *dv = getenv("STBL_DRAFT_VOCAB"); dv && dv[0]) m->draft_vocab = atoi(dv) / 32 * 32;
    if (const char *tp = getenv("STBL_TRACE"); tp && tp[0]) m->trace = true, m->trace_path = tp;
    const char *dmoe = getenv("STBL_DUMP_MOE");
    if (dmoe && dmoe[0] && !(m->dump_moe = fopen(dmoe, "wb"))) throw std::runtime_error("cannot open STBL_DUMP_MOE");
    if (const char *da = getenv("STBL_DUMP_ATTN"); da && da[0] && !(m->dump_attn = fopen(da, "wb")))
        throw std::runtime_error("cannot open STBL_DUMP_ATTN");
    if (const char *gl = getenv("STBL_GUESS_LOG"); gl && gl[0]) {
        if (!(m->guess_log = fopen(gl, "wb"))) throw std::runtime_error("cannot open STBL_GUESS_LOG");
        const int hdr[3] = {c.layers, c.experts, c.topk};
        fwrite(hdr, 4, 3, m->guess_log);
        for (int il = 0; il < c.layers; il++) {
            std::vector<float> b = m->L[il].bias_h;
            b.resize(c.experts, 0.f);
            fwrite(b.data(), 4, c.experts, m->guess_log);
        }
    }
    {
        const char *sl = getenv("STBL_SPEC_LOG"), *sk = getenv("STBL_SPEC_CHECK");
        if (sl && sl[0] && !(m->spec_log = fopen(sl, "wb"))) throw std::runtime_error("cannot open STBL_SPEC_LOG");
        m->spec = sk && sk[0] && atoi(sk) ? 2 : m->spec_log ? 1 : 0;
        const char *sp = getenv("STBL_SPEC_PF"), *ss = getenv("STBL_SPEC_STALE");
        m->spec_pf = sp && sp[0] ? std::max(0, atoi(sp)) : 4;
        m->spec_stale = ss && ss[0] && atoi(ss) != 0;
        if (const char *v = getenv("STBL_SPEC_RULE"); v && v[0]) m->spec_rule = atoi(v) != 0;
        m->spec_topk = std::max(1, knob_env("STBL_SPEC_TOPK", kn.spec_topk));
        m->spec_cap = std::max(1, knob_env("STBL_SPEC_CAP", kn.spec_cap));
        if (const char *v = getenv("STBL_SPEC_LATE"); v && v[0]) m->spec_late = atoi(v) != 0;
        if (const char *v = getenv("STBL_SPEC_POLL"); v && v[0]) m->spec_poll = atoi(v) != 0;
        if (const char *v = getenv("STBL_EXPERT_EARLY"); v && v[0]) m->expert_early = std::max(0, std::min(2, atoi(v)));
        if (const char *v = getenv("STBL_SPEC_HOLD"); v && v[0]) m->spec_hold = atoi(v) != 0;
        if (const char *v = getenv("STBL_SPEC_STATS"); v && v[0]) m->spec_stats = atoi(v) != 0;
        if (const char *sm = getenv("STBL_SPEC_MIN"); sm && sm[0]) m->spec_min = std::max(1, atoi(sm));
        const char *sw = getenv("STBL_SPEC_WAIT");
        m->spec_wait_auto = !sw || !sw[0] || !strcmp(sw, "auto");
        m->spec_wait = m->spec_wait_auto ? 3.f : (float)atof(sw);
        if (!m->recipe->guesses()) {  // the stall-time guess needs the recipe's guess_back / guess_front
            if (m->spec) throw std::runtime_error(std::string("STBL_SPEC_LOG / STBL_SPEC_CHECK: ") + m->recipe->name() + " has no stall-time guess");
            m->spec_pf = 0;
        }
    }
    if (m->spec || m->spec_pf) {
        int lo, hi;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&m->sp_st, cudaStreamNonBlocking, lo));
        CK(cudaEventCreateWithFlags(&m->sp_ready, cudaEventDisableTiming));
        m->sp_h = dalloc(NP * n);
        m->recipe->load(m, g, LoadStep::kGuess0);
        m->sp_sub0 = dalloc(NP * c.dim), m->sp_xn = dalloc(NP * c.dim);
        m->recipe->load(m, g, LoadStep::kGuess1);
        m->sp_router = dalloc(NP * c.experts);
        m->guess_cap = guess_cap(m);  // from the state list
        m->guess_mem = dalloc(m->guess_cap);
        m->recipe->load(m, g, LoadStep::kGuess2);
        CK(cudaMallocHost(&m->sp_rh, NP * c.experts * sizeof(float)));
        m->sp_router2 = dalloc(NP * c.experts);
        for (int i = 0; i < 2; i++) {
            CK(cudaMallocHost(&m->sp_rh2[i], NP * c.experts * sizeof(float)));
            CK(cudaMallocHost(&m->sp_st2h[i], NP * c.experts * sizeof(float)));
        }
        CK(cudaEventCreate(&m->sp_t0));
        CK(cudaEventCreate(&m->sp_t1));
        CK(cudaDeviceSynchronize());
    }
    stbl_upload_stage_free();
    m->resident = (double)(g_uploaded - uploaded0);
    print_bound(m, moe_layers);
    m->rule0[0] = m->dc_b, m->rule0[1] = m->dc_hm, m->rule0[2] = m->dc_m, m->rule0[3] = m->rt_tok, m->rule0[4] = m->rt_sec;  // stbl_reset's
    bw_probe(m);  // STBL_BW_PROBE (a measurement, default off)
    graph_warm(m);  // STBL_GRAPH_WARM (default off; a recipe may turn it on for its load)
    mg_start(m);  // STBL_MEMGUARD: its sampler, once the load is over
    load_fail_at("end");
}
