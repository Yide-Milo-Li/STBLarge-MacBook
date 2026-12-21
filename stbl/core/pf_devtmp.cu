// STBL_PF_DEVTMP=1 (the recipe's default, else off; only with STBL_DIRECT_SLOT on and STBL_MEMGUARD off): the layer-wise prefill's buffers in device
// memory allocated for each prefill and freed after it, instead of device memory of their own for the whole run (pf_dev), so
// that the cache keeps those slots while it decodes. dslot_alloc maps the cache's last `take` slots (the bytes pf_dev would
// have had; with STBL_PREFILL_MAX=auto those of a pass of the context, at most a quarter of the cache) as bands of their own
// after the rest; a prefill whose buffers need k slots takes the cache's last k slots out of
// every list (their experts evicted: the slots D never had), unmaps the bands inside them, and cudaMallocs its buffers in the
// memory they gave back; at its end it frees the buffers, maps the bands again and the slots join the free list, empty. In
// a pass at the cap the slots the prefill sees are D's, in D's order, so it keeps the same experts. A step that
// fails refuses the prefill, saying why, with nothing changed: pf_borrow does not borrow slots of this cache (host NUMA memory
// in several mappings, where zeroing the borrowed slots, pf_alloc's cudaMemsetAsync, fails); a band that cannot be mapped
// again stays out with its slots (and later prefills are refused). STBL_PF_DEVTMP_FAIL=<step> (a test of those refusals,
// default off): malloc (its cudaMalloc fails), read (a slot it would take is in no list), map (the prefill's first band is
// not mapped again), pin (a pinned host buffer's allocation fails after the slots' room was taken: pf_borrow gives it back).
// One line on stderr a prefill, with the times.
// Not a compile unit: stbl/model.cu includes it last in its first anonymous namespace (the code before keeps its place).

struct PfTmp {
    CUdeviceptr base = 0;            // the cache's range
    uint64_t sz = 0, tail_at = 0, band = 0;  // tail_at: the first band's offset (gran-aligned, at or after slot S - take's start)
    int nb = 0, take = 0;            // bands of the tail; the slots of the largest prefill (the cap)
    std::vector<char> mapped;
    CUmemAllocationProp prop = {};
    CUmemAccessDesc ad[2] = {};
    bool dead = false;               // a band could not be mapped again: prefills borrow slots from now on
    uint8_t *buf = nullptr;          // the current prefill's buffers
    int sx = -1, b0 = 0, evicted = 0;
    double ms[2] = {};               // take: unmap, cudaMalloc
    long n = 0;                      // prefills by this path
    uint64_t hband = 0;              // the head part's mapping size (STBL_CACHE_BANDS: its bands'; else the whole head), for the close
};

void pft_free(PfTmp *t) { delete t; }

uint64_t pft_band_at(const PfTmp &t, int b) { return t.tail_at + (uint64_t)b * t.band; }
uint64_t pft_band_len(const PfTmp &t, int b) { return std::min<uint64_t>(t.band, t.sz - pft_band_at(t, b)); }

// dslot_alloc: STBL_PF_DEVTMP=1 asked for and possible (no memory guard) -> a new state, else nullptr (a line when asked for).
// Not set: the recipe's default (Recipe::pf_devtmp_default), which leaves the cache to STBL_MEMGUARD's and STBL_CACHE_BANDS's bands.
PfTmp *pft_want(stbl_model *m) {
    const char *e = getenv("STBL_PF_DEVTMP");
    if (!(e && e[0] ? atoi(e) != 0 : m->recipe->pf_devtmp_default() && !m->mg && !cband_on())) return nullptr;
    if (m->mg) {
        fprintf(stderr, "stbl: STBL_PF_DEVTMP off: STBL_MEMGUARD maps the cache in its own bands\n");
        return nullptr;
    }
    return new PfTmp();
}

// dslot_alloc's mapping of sz bytes for `slots` slots of eb bytes, the last `take` slots' bytes in bands of their own
// (STBL_PF_DEVTMP_BAND_MIB, default 32, rounded to gran): the range before them one mapping. Returns the base or 0 (undone).
CUdeviceptr pft_map(PfTmp &t, size_t sz, size_t gran, int slots, int take, uint64_t eb, const CUmemAllocationProp &prop,
                    const CUmemAccessDesc *ad) {
    const char *bm = getenv("STBL_PF_DEVTMP_BAND_MIB");
    t.band = std::max<uint64_t>(gran, ((bm && bm[0] && atoi(bm) > 0 ? (uint64_t)atoi(bm) : 32) << 20) / gran * gran);
    t.sz = sz, t.take = take, t.prop = prop, t.ad[0] = ad[0], t.ad[1] = ad[1];
    t.tail_at = std::min<uint64_t>(sz, ((uint64_t)(slots - take) * eb + gran - 1) / gran * gran);
    t.nb = (int)((sz - t.tail_at + t.band - 1) / t.band);
    CUdeviceptr ptr = 0;
    if (cuMemAddressReserve(&ptr, sz, gran, 0, 0) != CUDA_SUCCESS) return 0;
    std::vector<std::pair<uint64_t, uint64_t>> parts;  // (offset, length): the head, then the bands
    if (t.tail_at) {  // STBL_CACHE_BANDS: the head part in bands too
        const uint64_t hb = cband_on() ? cband_bytes(gran) : t.tail_at;
        t.hband = hb;
        for (uint64_t at = 0; at < t.tail_at; at += hb) parts.push_back({at, std::min<uint64_t>(hb, t.tail_at - at)});
    }
    for (int b = 0; b < t.nb; b++) parts.push_back({pft_band_at(t, b), pft_band_len(t, b)});
    size_t i = 0;
    for (; i < parts.size(); i++) {
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, parts[i].second, &prop, 0) != CUDA_SUCCESS) break;
        const bool ok = cuMemMap(ptr + parts[i].first, parts[i].second, 0, h, 0) == CUDA_SUCCESS;
        cuMemRelease(h);  // freed with its mapping
        if (!ok) break;
        if (cuMemSetAccess(ptr + parts[i].first, parts[i].second, ad, 2) != CUDA_SUCCESS) {
            cuMemUnmap(ptr + parts[i].first, parts[i].second);
            break;
        }
    }
    if (i < parts.size()) {
        for (size_t k = 0; k < i; k++) cuMemUnmap(ptr + parts[k].first, parts[k].second);
        cuMemAddressFree(ptr, sz);
        return 0;
    }
    t.base = ptr;
    t.mapped.assign(t.nb, 1);
    if (cband_on() && t.tail_at)
        fprintf(stderr, "stbl: STBL_CACHE_BANDS: host NUMA expert cache head in %zu bands of %.0f MiB (STBL_PF_DEVTMP's tail apart)\n",
                parts.size() - t.nb, cband_bytes(gran) / 1048576.0);
    fprintf(stderr, "stbl: STBL_PF_DEVTMP: the cache keeps the prefill buffers' %d slots (%.2f GiB), its last, in %d bands of %.0f MiB; "
            "each prefill takes the room of its own\n", take, take * (double)eb / (1 << 30), t.nb, t.band / 1048576.0);
    return ptr;
}

bool pft_fail(const char *step) {  // STBL_PF_DEVTMP_FAIL (a test)
    const char *v = getenv("STBL_PF_DEVTMP_FAIL");
    return v && !strcmp(v, step);
}

// pft_take's refusal (see the file's head).
[[noreturn]] void pft_refuse(const char *fmt, ...) {
    char b[512];
    const int at = snprintf(b, sizeof b, "STBL_PF_DEVTMP: no room for the prefill buffers: ");
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b + at, sizeof b - at, fmt, ap);
    va_end(ap);
    throw std::runtime_error(b);
}

// pf_borrow: the buffers of a prefill of passes of at most N positions (p.bytes counted) in device memory of their own, in
// the room of the cache's last slots; or its refusal (nothing changed).
void pft_take(stbl_model *m, PfState &p, int N) {
    PfTmp &t = *m->pft;
    ExpertCache &ec = m->ec;
    const int S = ec.slots, k = (int)((p.bytes + ec.slot_bytes - 1) / ec.slot_bytes);
    if (t.dead)
        pft_refuse("a band of the cache's last slots could not be mapped again after an earlier prefill (load the model again, or STBL_PF_DEVTMP=0)");
    if (k > t.take || k < 1)
        pft_refuse("a pass of %d positions needs %d slots (%.2f GiB), the cache lends its last %d (a pass of %d positions at the load): shorter "
                   "passes (STBL_PREFILL_MAX=auto or a smaller STBL_PREFILL_MAX), or STBL_PF_DEVTMP=0", N, k, p.bytes / (double)(1 << 30), t.take, p.cap);
    const auto c0 = std::chrono::steady_clock::now();
    // the first band wholly in slots S - k ..: the bands from it go; the slots touching them leave every list
    const uint64_t from = (uint64_t)(S - k) * ec.slot_bytes;
    const int b0 = std::min(t.nb - 1, from <= t.tail_at ? 0 : (int)((from - t.tail_at + t.band - 1) / t.band));
    const int sx = std::min(S - k, (int)(pft_band_at(t, b0) / ec.slot_bytes));
    // every slot from sx is free, never used or cached; another one is an abandoned read still landing: borrow instead
    std::vector<char> known(S - sx, 0);
    for (int s = std::max(m->next_slot, sx); s < S; s++) known[s - sx] = 1;
    for (int s : m->free_slots)
        if (s >= sx) known[s - sx] = 1;
    std::vector<uint64_t> drop;
    for (auto &kv : ec.where)
        if (kv.second.first >= sx) known[kv.second.first - sx] = 1, drop.push_back(kv.first);
    if (pft_fail("read")) known[0] = 0;
    for (size_t i = 0; i < known.size(); i++)
        if (!known[i])
            pft_refuse("slot %d of the cache's last %d is in no list (a read still landing there; load the model again, or STBL_PF_DEVTMP=0)",
                       sx + (int)i, S - sx);
    CK(cudaDeviceSynchronize());  // no queued kernel reads the slots that go
    for (uint64_t key : drop) {
        auto w = ec.where.find(key);
        trace_ev(m, 'V', (int)(key >> 32), (int)(uint32_t)key);
        ec.lru.erase(w->second.second);
        ec.where.erase(w);
        if (m->evs) evs_drop(m, key);
    }
    m->free_slots.erase(std::remove_if(m->free_slots.begin(), m->free_slots.end(), [&](int s) { return s >= sx; }), m->free_slots.end());
    if (m->next_slot < S) {  // the never used slots before sx: after the free ones, the lowest first (take_slot's order)
        std::vector<int> nu;
        for (int s = sx - 1; s >= m->next_slot; s--) nu.push_back(s);
        m->free_slots.insert(m->free_slots.begin(), nu.begin(), nu.end());
        m->next_slot = S;
    }
    for (int b = b0; b < t.nb; b++)
        if (t.mapped[b] && cuMemUnmap(t.base + pft_band_at(t, b), pft_band_len(t, b)) == CUDA_SUCCESS) t.mapped[b] = 0;
    const auto c1 = std::chrono::steady_clock::now();
    t.sx = sx, t.b0 = b0, t.evicted = (int)drop.size();
    if (pft_fail("malloc") || cudaMalloc(&t.buf, p.bytes) != cudaSuccess) {
        cudaGetLastError();
        t.buf = nullptr;
        pft_back(m);
        pft_refuse("cudaMalloc of %.2f GiB failed in the room of the cache's last %d slots (their bands are mapped again)", p.bytes / (double)(1 << 30),
                   S - sx);
    }
    t.ms[0] = std::chrono::duration<double, std::milli>(c1 - c0).count();
    t.ms[1] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c1).count();
    p.slot0 = -1, p.nslots = 0;
    if (pft_fail("pin")) throw std::runtime_error("STBL_PF_DEVTMP_FAIL=pin: the prefill's pinned host buffers could not be allocated");
    pf_alloc(m, p, N, t.buf);
    t.n++;
}

// pf_return (the stream drained) and pft_take's refusal after cudaMalloc: the buffers freed, the bands mapped again, their slots
// free (empty).
void pft_back(stbl_model *m) {
    PfTmp &t = *m->pft;
    ExpertCache &ec = m->ec;
    if (t.sx < 0) return;  // this prefill borrowed slots
    const auto c0 = std::chrono::steady_clock::now();
    const bool had = t.buf != nullptr;
    if (had) CK(cudaFree(t.buf));
    t.buf = nullptr;
    const auto c1 = std::chrono::steady_clock::now();
    int b = t.b0;
    for (; b < t.nb; b++) {
        if (t.mapped[b]) continue;
        const uint64_t at = pft_band_at(t, b), len = pft_band_len(t, b);
        CUmemGenericAllocationHandle h;
        if ((b == t.b0 && had && pft_fail("map")) || cuMemCreate(&h, len, &t.prop, 0) != CUDA_SUCCESS) break;
        const bool ok = cuMemMap(t.base + at, len, 0, h, 0) == CUDA_SUCCESS;
        cuMemRelease(h);
        if (!ok) break;
        if (cuMemSetAccess(t.base + at, len, t.ad, 2) != CUDA_SUCCESS) {
            cuMemUnmap(t.base + at, len);
            break;
        }
        t.mapped[b] = 1;
    }
    const auto c2 = std::chrono::steady_clock::now();
    // the slots back: all of them, or (a band left unmapped) those wholly before it
    const int end = b < t.nb ? std::max(t.sx, (int)(pft_band_at(t, b) / ec.slot_bytes)) : ec.slots;
    for (int s = t.sx; s < end; s++) m->free_slots.push_back(s);
    if (b < t.nb) {
        t.dead = true;
        fprintf(stderr, "stbl: STBL_PF_DEVTMP: band %d of %d could not be mapped again: slots %d .. %d stay out, later prefills are refused\n",
                b, t.nb, end, ec.slots - 1);
    }
    if (had)
        fprintf(stderr, "stbl: STBL_PF_DEVTMP: prefill %ld: buffers in device memory for slots %d .. %d (%d experts evicted, %d bands): "
                "take %.1f ms (unmap %.1f, cudaMalloc %.1f), back %.1f ms (cudaFree %.1f, map %.1f); %d slots free again\n", t.n, t.sx,
                ec.slots - 1, t.evicted, t.nb - t.b0, t.ms[0] + t.ms[1], t.ms[0], t.ms[1],
                std::chrono::duration<double, std::milli>(c2 - c0).count(), std::chrono::duration<double, std::milli>(c1 - c0).count(),
                std::chrono::duration<double, std::milli>(c2 - c1).count(), end - t.sx);
    t.sx = -1;
}

// STBL_PF_KEYS=1 (prefill(), after the buffers are back): the experts the cache holds, as a count and an FNV-1a hash of their
// sorted (layer, expert) keys, so that two runs can show they keep the same experts after a prefill.
void pf_keys_line(stbl_model *m, int n) {
    std::vector<uint64_t> k;
    k.reserve(m->ec.where.size());
    for (auto &kv : m->ec.where) k.push_back(kv.first);
    std::sort(k.begin(), k.end());
    uint64_t h = 1469598103934665603ull;
    for (uint64_t v : k)
        for (int i = 0; i < 8; i++) h = (h ^ ((v >> (8 * i)) & 0xff)) * 1099511628211ull;
    fprintf(stderr, "stbl: prefill keys: %d positions, %zu experts cached, %zu free slots, fnv %016llx\n", n, k.size(), m->free_slots.size(),
            (unsigned long long)h);
}
