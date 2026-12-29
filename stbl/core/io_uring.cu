// split_engine.py: stbl/model.cu lines 998-1581, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// ---- experts ------------------------------------------------------------------------------------

void trace_ev(stbl_model *m, char k, int layer, int e) {
    if (!m->trace) return;
    const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m->tr0).count();
    std::lock_guard<std::mutex> lk(m->tr_mu);
    m->tr.push_back({t, k, (int16_t)layer, (int16_t)e});
}

// stbl_io_bytes: a main-model prefetch's fate (1 used, 2 wasted), decided once; the bytes it has read go to that count, and
// so do those of its pieces that land later (pf_piece_read). A prefetch decided neither way keeps its bytes uncounted.
void pf_fate(const stbl_model *m, PfJob &jb, int f) {
    int z = 0;
    if (jb.bg || jb.layer >= m->c.layers || !jb.fate.compare_exchange_strong(z, f)) return;
    g_io.b[f == 1 ? kIoPfUsed : kIoPfWasted].fetch_add(jb.rd.exchange(0), std::memory_order_relaxed);
}

// stbl_io_bytes: a piece of rq (all its reads in, n bytes) by class; a main-model prefetch's bytes also by its fate. (The
// reader adds, then looks at the fate; pf_fate sets the fate, then takes the bytes: either way no byte is lost or counted
// twice.)
void io_piece(const stbl_model *m, const UrReq &rq, uint64_t n) {
    const bool draft = rq.pc.layer >= m->c.layers;  // the draft head's expert groups follow the layers
    g_io.read(rq.left ? (draft ? kIoDraft : kIoDemand) : rq.bg || draft ? kIoBackground : kIoPrefetch, n);
    if (rq.left || rq.bg || draft) return;
    PfJob &jb = *rq.job;
    jb.rd.fetch_add(n);
    if (const int f = jb.fate.load()) g_io.b[f == 1 ? kIoPfUsed : kIoPfWasted].fetch_add(jb.rd.exchange(0), std::memory_order_relaxed);
}

CUdeviceptr mg_map_bands(stbl_model *m, size_t sz, size_t gran, int slots, uint64_t slot_bytes, const CUmemAllocationProp &prop,
                         const CUmemAccessDesc *ad);  // STBL_MEMGUARD (core/memguard.cu)
PfTmp *pft_want(stbl_model *m);                       // STBL_PF_DEVTMP (core/pf_devtmp.cu)
uint64_t pfa_lend_bytes(stbl_model *m);               // (core/pf_auto.cu)
void cb_record(stbl_model *m, CUdeviceptr base, size_t sz, size_t band, int slots, uint64_t slot_bytes, const CUmemAllocationProp &prop,
               const CUmemAccessDesc *ad, int nad);  // STBL_CACHE_BANDS's leases (core/lend.cu)
CUdeviceptr pft_map(PfTmp &t, size_t sz, size_t gran, int slots, int take, uint64_t eb, const CUmemAllocationProp &prop,
                    const CUmemAccessDesc *ad);
void pft_free(PfTmp *t);                              // (where PfTmp is complete)

// STBL_CACHE_BANDS=1 (default off): the expert cache's memory in bands of STBL_CACHE_BAND_MIB (default 128, rounded to the
// allocation granularity), one cuMemCreate each, mapped back to back in one reserved range, so a slot's address is as with one
// allocation; nothing is unmapped while the engine runs. Device memory in place of the one cudaMalloc, or with
// STBL_DIRECT_SLOT host NUMA memory (STBL_PF_DEVTMP: its head part; its tail keeps its own bands). The bands are what a lease
// of memory unmaps; this switch alone measures what mapping in bands costs.
bool cband_on() {
    const char *v = getenv("STBL_CACHE_BANDS");
    return v && v[0] && atoi(v);
}

size_t cband_bytes(size_t gran) {
    const char *b = getenv("STBL_CACHE_BAND_MIB");
    const size_t band = (b && b[0] && atoi(b) > 0 ? (size_t)atoi(b) : 128) << 20;
    return std::max(gran, band / gran * gran);
}

// Reserves sz bytes (a multiple of gran) and maps them in bands; 0 (everything undone) when a step fails. *nb: the bands.
CUdeviceptr cband_map(size_t sz, size_t gran, const CUmemAllocationProp &prop, const CUmemAccessDesc *ad, int nad, int *nb) {
    const size_t band = cband_bytes(gran);
    CUdeviceptr ptr = 0;
    if (cuMemAddressReserve(&ptr, sz, gran, 0, 0) != CUDA_SUCCESS) return 0;
    size_t at = 0;
    for (; at < sz; at += band) {
        const size_t len = std::min(band, sz - at);
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, len, &prop, 0) != CUDA_SUCCESS) break;
        const bool ok = cuMemMap(ptr + at, len, 0, h, 0) == CUDA_SUCCESS;
        cuMemRelease(h);  // freed with its mapping
        if (!ok) break;
        if (cuMemSetAccess(ptr + at, len, ad, nad) != CUDA_SUCCESS) {
            cuMemUnmap(ptr + at, len);
            break;
        }
    }
    if (at < sz) {
        for (size_t u = 0; u < at; u += band) cuMemUnmap(ptr + u, std::min(band, sz - u));
        cuMemAddressFree(ptr, sz);
        return 0;
    }
    *nb = (int)((sz + band - 1) / band);
    return ptr;
}

// STBL_DIRECT_SLOT: the expert cache in host NUMA memory when the checks pass (see dslot), else nullptr; on success the
// prefill buffers' slots come off *slots and get device memory (pf_dev). STBL_MEMGUARD: mapped in bands (mg_map_bands).
uint8_t *dslot_alloc(stbl_model *m, const std::vector<std::string> &paths, int &slots, uint64_t expert_bytes,
                     uint64_t pf_bytes) {
    auto no = [](const char *why) {
        fprintf(stderr, "stbl: STBL_DIRECT_SLOT off: %s\n", why);
        return (uint8_t *)nullptr;
    };
    if (m->nur_n) return no("STBL_NURSERY on");
    if (expert_bytes % 4) return no("slot size not a multiple of 4");
    uint64_t A = 0;
    for (const std::string &p : paths) {
        struct statx sx;
        if (statx(AT_FDCWD, p.c_str(), 0, STATX_DIOALIGN, &sx) || !(sx.stx_mask & STATX_DIOALIGN) || !sx.stx_dio_offset_align ||
            !sx.stx_dio_mem_align || sx.stx_dio_mem_align > 4 || sx.stx_dio_offset_align > 4096)
            return no("O_DIRECT alignment unknown or memory alignment above 4");
        A = std::max<uint64_t>(A, sx.stx_dio_offset_align);
    }
    for (const ExpertGroup &xg : m->xg) {
        const ExpertLayout &xs = *xg.xs;
        for (int p = 0; p < xs.nseg; p++) {
            const ExpSeg &g = xs.seg[p];
            for (const ExpSrc &x : xs.src[p])
                if ((g.at - x.w) % 4 || (g.sdiv && (g.scale_at - x.s) % 4)) return no("an expert's codes or scales off the slot's phase mod 4");
        }
    }
    const int take = (int)((pf_bytes + expert_bytes - 1) / expert_bytes);
    if (slots - take < m->c.topk) return no("too few slots");
    // STBL_PF_DEVTMP: the cache keeps the take slots (its last ones, in bands) and lends their room to each prefill
    PfTmp *tmp = pf_bytes ? pft_want(m) : nullptr;
    const int kept = tmp ? slots : slots - take;
    const auto t0 = std::chrono::steady_clock::now();
    const double u0 = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA, prop.location.id = 0;
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || !gran) {
        pft_free(tmp);
        return no("no host NUMA allocation granularity");
    }
    const size_t sz = ((size_t)kept * expert_bytes + gran - 1) / gran * gran;
    CUdeviceptr ptr = 0;
    CUmemAccessDesc ad[2] = {};
    ad[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE, ad[0].location.id = 0, ad[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ad[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA, ad[1].location.id = 0, ad[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (tmp) {
        // STBL_PREFILL_MAX=auto: the bands of a longer pass too, up to a quarter of the cache; each prefill takes only its own
        const int lend = (int)std::min<uint64_t>(slots / 4, (pfa_lend_bytes(m) + expert_bytes - 1) / expert_bytes);
        if (!(ptr = pft_map(*tmp, sz, gran, slots, std::max(take, lend), expert_bytes, prop, ad))) {
            pft_free(tmp);
            return no("mapping the host NUMA memory in bands failed (STBL_PF_DEVTMP)");
        }
    } else if (m->mg) {
        if (!(ptr = mg_map_bands(m, sz, gran, slots - take, expert_bytes, prop, ad))) return no("mapping the host NUMA memory in bands failed");
    } else if (cband_on()) {
        int nb = 0;
        if (!(ptr = cband_map(sz, gran, prop, ad, 2, &nb))) return no("mapping the host NUMA memory in bands failed (STBL_CACHE_BANDS)");
        cb_record(m, ptr, sz, cband_bytes(gran), slots - take, expert_bytes, prop, ad, 2);
        fprintf(stderr, "stbl: STBL_CACHE_BANDS: host NUMA expert cache in %d bands of %.0f MiB\n", nb, cband_bytes(gran) / 1048576.0);
    } else {
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, sz, &prop, 0) != CUDA_SUCCESS) return no("cuMemCreate on the host NUMA node failed");
        if (cuMemAddressReserve(&ptr, sz, gran, 0, 0) != CUDA_SUCCESS || cuMemMap(ptr, sz, 0, h, 0) != CUDA_SUCCESS ||
            cuMemSetAccess(ptr, sz, ad, 2) != CUDA_SUCCESS) {
            if (ptr) cuMemUnmap(ptr, sz), cuMemAddressFree(ptr, sz);
            cuMemRelease(h);
            return no("mapping the host NUMA memory failed");
        }
        cuMemRelease(h);  // freed with the mapping
    }
    // the mapping is the model's from here (stbl_close frees it by ec_map, also when the load stops below or later)
    m->ec.mem = (uint8_t *)ptr, m->pft = tmp;
    m->ec_map = tmp ? 2 : m->mg ? 3 : m->cb ? 4 : 1, m->ec_map_bytes = sz;
    const auto t1 = std::chrono::steady_clock::now();
    if (pf_bytes && !tmp) {
        m->pf_dev_bytes = pf_bytes;
        CK(cudaMalloc(&m->pf_dev, m->pf_dev_bytes));
    }
    const auto t2 = std::chrono::steady_clock::now();
    slots = kept;
    m->dslot = true, m->dio_align = A;
    fprintf(stderr, "stbl: direct slots: expert cache %d slots (%.1f GiB) in host NUMA memory, reads land in place (%llu-byte "
            "alignment), prefill buffers %.2f GiB in device memory (%d slots)\n",
            slots, slots * (double)expert_bytes / (1 << 30), (unsigned long long)A, m->pf_dev_bytes / (double)(1 << 30), tmp ? 0 : take);
    fprintf(stderr, "stbl: direct slots: allocated from %.3f to %.3f (unix s): host NUMA mapping %.2f s, prefill buffers %.2f s\n", u0,
            u0 + std::chrono::duration<double>(t2 - t0).count(), std::chrono::duration<double>(t1 - t0).count(),
            std::chrono::duration<double>(t2 - t1).count());
    return (uint8_t *)ptr;
}

// A piece holds at most kPiece bytes of codes (and at most kPiece / 16 of scales: ExpSeg::sdiv >= 16). A stage holds its
// codes at 0 and its scales at kScaleAt, each read as the 4 KiB-aligned range around it (O_DIRECT).
constexpr uint64_t kPiece = 2 << 20, kAlign = 4096, kScaleAt = kPiece + 2 * kAlign, kStage = kScaleAt + kPiece / 16 + 2 * kAlign;

// Reads `bytes` at offset `off` of file fd into `stage`; returns where the data starts.
const uint8_t *read_range(stbl_model *m, uint8_t *stage, int fd, uint64_t off, uint64_t bytes) {
    const uint64_t start = m->direct ? off & ~(kAlign - 1) : off, need = off - start + bytes;
    const uint64_t len = m->direct ? (need + kAlign - 1) & ~(kAlign - 1) : need;
    uint64_t got = 0;
    while (got < need) {
        const ssize_t n = pread(fd, stage + got, len - got, (off_t)(start + got));
        if (n <= 0) return nullptr;  // n == 0: end of file (an O_DIRECT read may run past it)
        got += (uint64_t)n;
    }
    return stage + (off - start);
}

// Queues the copy of a piece's codes w and scales s (pinned) into the cache slot on st; returns the cudaError_t.
int land_copy(const Piece &pc, const uint8_t *w, const uint8_t *s, cudaStream_t st) {
    const cudaError_t e = cudaMemcpyAsync(pc.dst, w, pc.bytes, cudaMemcpyHostToDevice, st);
    return e != cudaSuccess || !pc.sbytes ? e : cudaMemcpyAsync(pc.sdst, s, pc.sbytes, cudaMemcpyHostToDevice, st);
}

// STBL_DIRECT_SLOT: reads `bytes` at off of fd into dst (a host NUMA cache slot): the aligned middle straight there, the
// head and tail blocks into stage and copied by the CPU; false on a failed read.
bool read_direct(stbl_model *m, uint8_t *stage, int fd, uint64_t off, uint64_t bytes, uint8_t *dst) {
    const uint64_t A = m->dio_align, end = off + bytes, a0 = (off + A - 1) / A * A, a1 = end / A * A;
    auto rd = [&](uint8_t *buf, uint64_t at, uint64_t len, uint64_t need) {
        for (uint64_t got = 0; got < need;) {
            const ssize_t n = pread(fd, buf + got, len - got, (off_t)(at + got));
            if (n <= 0) return false;
            got += (uint64_t)n;
        }
        return true;
    };
    if (a1 <= a0) {  // no whole block inside: all through the stage
        const uint64_t s = off / A * A;
        if (!rd(stage, s, (end + A - 1) / A * A - s, end - s)) return false;
        memcpy(dst, stage + (off - s), bytes);
        return true;
    }
    if (!rd(dst + (a0 - off), a0, a1 - a0, a1 - a0)) return false;
    if (off < a0) {
        if (!rd(stage, a0 - A, A, A)) return false;
        memcpy(dst, stage + A - (a0 - off), a0 - off);
    }
    if (a1 < end) {
        if (!rd(stage, a1, A, end - a1)) return false;
        memcpy(dst + (a1 - off), stage, end - a1);
    }
    return true;
}

// STBL_CACHE_CHECK: a direct read's codes and scales in the slot against the file (buffered descriptor).
void cache_check(stbl_model *m, const Piece &pc) {
    auto it = m->cc_fd.find(pc.fd);
    if (it == m->cc_fd.end()) return;
    std::vector<uint8_t> b(pc.bytes + pc.sbytes);
    const bool rd = pread(it->second, b.data(), pc.bytes, pc.off) == (ssize_t)pc.bytes &&
                    (!pc.sbytes || (pc.shost ? (memcpy(b.data() + pc.bytes, pc.shost, pc.sbytes), true)
                                             : pread(it->second, b.data() + pc.bytes, pc.sbytes, pc.soff) == (ssize_t)pc.sbytes));
    const uint8_t *w = pc.dst, *s = pc.sdst;
    std::vector<uint8_t> d;  // a staged read: the slot is device memory, read back after its copy
    if (!pc.dir) {
        d.resize(pc.bytes + pc.sbytes);
        if (cudaMemcpy(d.data(), pc.dst, pc.bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            (pc.sbytes && cudaMemcpy(d.data() + pc.bytes, pc.sdst, pc.sbytes, cudaMemcpyDeviceToHost) != cudaSuccess))
            d.assign(d.size(), 0);
        w = d.data(), s = d.data() + pc.bytes;
    }
    const bool bad = !rd || memcmp(b.data(), w, pc.bytes) || (pc.sbytes && memcmp(b.data() + pc.bytes, s, pc.sbytes));
    m->cc_n++;
    if (bad && m->cc_bad++ < 8)
        fprintf(stderr, "stbl: STBL_CACHE_CHECK: layer %d expert %d piece at %llu differs\n", pc.layer, pc.e, (unsigned long long)pc.off);
}

// Reads a piece into `stage` and queues its landing in the cache slot on st; false on a failed read or launch.
// STBL_DIRECT_SLOT (pc.dir): read into the slot, nothing queued.
bool land_piece(stbl_model *m, uint8_t *stage, const Piece &pc, cudaStream_t st) {
    if (pc.dir) {
        const bool ok = read_direct(m, stage, pc.fd, pc.off, pc.bytes, pc.dst) &&
                        (!pc.sbytes || (pc.shost ? (memcpy(pc.sdst, pc.shost, pc.sbytes), true)
                                                 : read_direct(m, stage, pc.fd, pc.soff, pc.sbytes, pc.sdst)));
        if (ok && !m->cc_fd.empty()) cache_check(m, pc);
        return ok;
    }
    const uint8_t *w = read_range(m, stage, pc.fd, pc.off, pc.bytes);
    const uint8_t *s = w && pc.sbytes ? pc.shost ? pc.shost : read_range(m, stage + kScaleAt, pc.fd, pc.soff, pc.sbytes) : w;
    return s && land_copy(pc, w, s, st) == 0;
}

// STBL_URING: demand pieces queued by uring_submit; uring_wait returns once every copy has landed.
struct UrWait {
    std::atomic<int> left{0};
    std::atomic<bool> ok{true};
    // left by an exception with pieces still queued or in flight: the reader thread counts them down here, in the caller's frame
    ~UrWait() {
        while (left.load()) std::this_thread::yield();
    }
};

void uring_submit(stbl_model *m, const std::vector<Piece> &ps, UrWait &w, const std::vector<std::atomic<int> *> *per = nullptr,
                  const std::vector<std::atomic<int> *> *per3 = nullptr) {
    if (ps.empty()) return;
    w.left = (int)ps.size();
    {
        std::lock_guard<std::mutex> lk(m->ur->mu);
        for (size_t i = 0; i < ps.size(); i++) {
            m->ur->demand.push_back({ps[i], &w.left, &w.ok, nullptr});
            m->ur->demand.back().seq = ++m->ur->qseq;
            if (per) m->ur->demand.back().left2 = (*per)[i];
            if (per3) m->ur->demand.back().left3 = (*per3)[i];
        }
    }
    m->ur->cv.notify_all();
}

void uring_wait(UrWait &w) {
    while (w.left.load()) std::this_thread::yield();
    if (!w.ok) throw std::runtime_error("expert read failed");
}

// Reads the pieces into device memory with all reader threads; returns once every copy has landed.
void read_pieces(stbl_model *m, const std::vector<Piece> &ps) {
    struct Demand {
        std::atomic<int> &n;
        explicit Demand(std::atomic<int> &c) : n(c) { n++; }
        ~Demand() { n--; }
    } demand(m->demand);
    if (m->ur) {
        UrWait w;
        uring_submit(m, ps, w);
        uring_wait(w);
        return;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto work = [&](int w) {
        for (size_t j; ok && (j = next++) < ps.size();) {
            if (!land_piece(m, m->rstage[w], ps[j], m->rstream[w]) || cudaStreamSynchronize(m->rstream[w]) != cudaSuccess)
                ok = false;
        }
    };
    std::vector<std::thread> pool;
    const int n = (int)std::min(m->rstage.size(), ps.size());
    try {
        for (int w = 1; w < n; w++) pool.emplace_back(work, w);
    } catch (const std::system_error &) {  // (a limit on threads: the ones that started and this one do all of the reads)
    }
    work(0);
    for (auto &t : pool) t.join();
    if (!ok) throw std::runtime_error("expert read failed");
}

// A failed piece of a prefetch: its gu_done from then on (below any count the pieces still landing can bring it to).
constexpr int kPfBad = -(1 << 20);

// A prefetch with no piece in flight any more (pf_mu held): one with a failed piece is failed only now, so that until then it counts as
// being read and its slot is not given to another expert under a piece still to land; an abandoned one frees its slot.
void pf_idle(stbl_model *m, PfJob &jb) {
    int state = 1;
    if (jb.gu_done.load() < 0 && jb.state.compare_exchange_strong(state, 4)) return;
    if (jb.state.load() == 6) (jb.nur ? m->nur_freed : m->pf_free).push_back(jb.slot);
}

// Reads queued prefetch pieces with its own pinned stage and copy stream, waiting before each piece
// while a demand read is in flight.
void prefetch_worker(stbl_model *m) {
    uint8_t *stage = nullptr;
    cudaStream_t st = nullptr;
    if ((cudaMallocHost)(&stage, kStage) != cudaSuccess ||  // (the thread's own: freed below; not the ledger's, core/close_ledger.h)
        cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess)
        return;  // queued jobs stay at 0 and are read on demand
    for (;;) {
        std::shared_ptr<PfJob> job;
        int piece;
        {
            std::unique_lock<std::mutex> lk(m->pf_mu);
            m->pf_cv.wait(lk, [&] { return m->pf_stop || !m->pf_queue.empty(); });
            if (m->pf_stop) break;
            std::tie(job, piece) = m->pf_queue.front();
            m->pf_queue.pop_front();
            m->pf_reading++;
        }
        while (m->demand.load() > 0) std::this_thread::yield();
        {  // as uring_next: the state check and the in-flight count under pf_mu, so that an abandon (STBL_PF_ABANDON, moe under
           // pf_mu) leaves the slot taken until this piece has landed instead of freeing it under the read
            std::lock_guard<std::mutex> lk(m->pf_mu);
            int state = 0;
            if (!job->state.compare_exchange_strong(state, 1) && state != 1) {  // cancelled, failed or taken
                m->pf_reading--;
                continue;
            }
            job->inflight++;
        }
        const bool ok = land_piece(m, stage, job->ps[piece], st) && cudaStreamSynchronize(st) == cudaSuccess;
        {  // as uring_done
            std::lock_guard<std::mutex> lk(m->pf_mu);
            m->pf_reading--;
            if (!ok) job->gu_done = kPfBad;
            if (--job->inflight == 0) pf_idle(m, *job);
        }
        if (!ok) continue;
        if (++job->done == (int)job->ps.size()) {
            int state = 1;
            job->state.compare_exchange_strong(state, 2);
        }
    }
    (cudaFreeHost)(stage);
    cudaStreamDestroy(st);
}

// STBL_URING: the next piece to start: a demand piece, else (with no demand piece busy) a prefetch piece.
// STBL_PF_NOPRIO=1 (default 0; for the paper's ablation): demand pieces do not go first: a prefetch piece queued before the
// oldest queued demand piece starts first (as its caps allow; else nothing starts until they do).
bool uring_next(stbl_model *m, UrReq &rq) {
    Uring &u = *m->ur;
    uint64_t dseq = 0;  // STBL_PF_NOPRIO: the oldest queued demand piece's number
    auto pop_demand = [&] {  // (u.mu held)
        rq = u.demand.front();
        u.demand.pop_front();
        u.demand_busy++;
        return true;
    };
    {
        std::lock_guard<std::mutex> lk(u.mu);
        if (!u.demand.empty()) {
            if (!u.noprio) return pop_demand();
            dseq = u.demand.front().seq;
        } else if (u.demand_busy > 0 && u.pf_busy >= u.with_demand) {
            u.held_wd.fetch_add(1, std::memory_order_relaxed);  // (stbl_pf_disposition: a check stopped at the cap)
            return false;
        }
    }
    const bool idle = u.demand_busy == 0;
    std::unique_lock<std::mutex> lk(m->pf_mu);
    auto take = [&](std::deque<std::pair<std::shared_ptr<PfJob>, int>> &q, bool bg) {
        while (!q.empty()) {
            auto [job, piece] = q.front();
            q.pop_front();
            int state = 0;
            if (!job->state.compare_exchange_strong(state, 1) && state != 1) continue;  // cancelled, failed or taken
            rq = {job->ps[piece], nullptr, nullptr, job, bg};
            job->inflight++;
            (bg ? u.bg_busy : u.pf_busy)++;
            return true;
        }
        return false;
    };
    if (dseq) {  // STBL_PF_NOPRIO (only the reader thread takes from either queue, so the demand front stays)
        while (!m->pf_queue.empty() && m->pf_queue.front().first->state.load() > 1) m->pf_queue.pop_front();  // not to read
        if (!m->pf_queue.empty() && m->pf_queue.front().first->seq < dseq) {
            const bool wd = u.demand_busy > 0 && u.pf_busy >= u.with_demand, mx = u.pf_busy >= u.pf_max;
            if (wd || mx) (wd ? u.held_wd : u.held_max).fetch_add(1, std::memory_order_relaxed);  // (stbl_pf_disposition)
            return !wd && !mx && take(m->pf_queue, false);
        }
        lk.unlock();
        std::lock_guard<std::mutex> dl(u.mu);
        return pop_demand();
    }
    if (u.pf_busy < u.pf_max) {
        if (take(m->pf_queue, false)) return true;
    } else {
        u.held_max.fetch_add(1, std::memory_order_relaxed);  // (stbl_pf_disposition: a check stopped at the cap)
    }
    return idle && m->pf_queue.empty() && u.bg_busy < u.bg_max && take(m->pf_bg, true);
}

// STBL_URING: a piece has been read and copied (ok) or failed.
void uring_done(stbl_model *m, UrReq &rq, bool ok) {
    if (rq.left) {
        if (!ok) *rq.ok = false;
        {
            std::lock_guard<std::mutex> lk(m->ur->mu);
            m->ur->demand_busy--;
        }
        if (rq.left3) rq.left3->fetch_sub(1);
        if (rq.left2) rq.left2->fetch_sub(1);  // before the total, so that a zero total implies every expert's zero
        rq.left->fetch_sub(1);
    } else {
        if (rq.dem) {
            std::lock_guard<std::mutex> lk(m->ur->mu);
            m->ur->demand_busy--;
        } else if (rq.counted) (rq.bg ? m->ur->bg_busy : m->ur->pf_busy)--;
        {
            std::lock_guard<std::mutex> lk(m->pf_mu);
            if (!ok) rq.job->gu_done = kPfBad;
            if (--rq.job->inflight == 0) pf_idle(m, *rq.job);
        }
        if (ok) {
            int down = 0;  // the last matrix (down): the pieces before it are gate / up (2 or 3 matrices)
            for (const Piece &p : rq.job->ps) down = std::max(down, (int)p.mat);
            if (rq.pc.mat < down) rq.job->gu_done++;
            if (++rq.job->done == (int)rq.job->ps.size()) {
                int state = 1;
                if (rq.job->state.compare_exchange_strong(state, 2)) trace_ev(m, 'L', rq.job->layer, rq.job->e);
            }
        }
    }
    rq = UrReq();
}

// STBL_URING: the reader thread.
void uring_loop(stbl_model *m) {
    Uring &u = *m->ur;
    int reading = 0, extra = 0;  // reads in flight; of them, STBL_DIRECT_SLOT reads past a piece's first two
    const char *dd = getenv("STBL_DS_DEBUG");  // STBL_DS_DEBUG=1: log submissions, completions and stalls
    const bool dbg = dd && dd[0] && atoi(dd);
    long dbg_n = 0;
    auto dbg_t = std::chrono::steady_clock::now();
    if (u.cpu >= 0) {  // STBL_IO_CPU
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(u.cpu, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    for (;;) {
        bool copying = false;
        for (Uring::Buf &bf : u.b) {
            if (bf.state != 2) continue;
            const cudaError_t q = cudaEventQuery(bf.ev);
            if (q == cudaErrorNotReady) {
                copying = true;
                continue;
            }
            if (q == cudaSuccess && !m->cc_fd.empty()) cache_check(m, bf.rq.pc);  // STBL_CACHE_CHECK: the staged piece in its slot
            uring_done(m, bf.rq, q == cudaSuccess);
            bf.state = 0;
        }
        if (!u.staged.empty()) {  // STBL_PF_DEFER: drop the abandoned, copy the urgent (or all while the GPU waits)
            const bool idle = m->gpu_wait.load() && cudaEventQuery(m->idle_ev) == cudaSuccess;
            int short_ = u.depth;
            for (const Uring::Buf &bf : u.b) short_ -= bf.state == 0;
            for (auto it = u.staged.begin(); it != u.staged.end();) {
                Uring::Buf &bf = u.b[*it];
                const int st = bf.rq.job->state.load();
                if (st == 6 || st == 3) {
                    if (m->pf_abandon) {
                        std::lock_guard<std::mutex> lk(m->pf_mu);
                        if (--bf.rq.job->inflight == 0 && st == 6) (bf.rq.job->nur ? m->nur_freed : m->pf_free).push_back(bf.rq.job->slot);
                    }
                    trace_ev(m, 'U', bf.rq.pc.layer, bf.rq.pc.e);
                    m->pf_unused++;
                    bf.rq = UrReq();
                    bf.state = 0;
                    it = u.staged.erase(it);
                    continue;
                }
                const bool urgent = bf.rq.job->urgent.load();
                if (!urgent && !idle && short_ <= 0) {
                    ++it;
                    continue;
                }
                if (!urgent && idle) m->pf_idle_copied++;
                short_--;
                trace_ev(m, 'C', bf.rq.pc.layer, bf.rq.pc.e);
                if (land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
                    uring_done(m, bf.rq, false);
                    bf.state = 0;
                } else {
                    bf.state = 2;
                    copying = true;
                }
                it = u.staged.erase(it);
            }
        }
        unsigned tail = *u.sq_tail, queued = 0, qextra = 0;
        for (int i = 0; i < (int)u.b.size(); i++) {
            Uring::Buf &bf = u.b[i];
            if (bf.state || reading - extra + (int)(queued - qextra) >= 2 * u.depth || !uring_next(m, bf.rq)) continue;
            const Piece &pc = bf.rq.pc;
            int nr = 0;
            auto sub = [&](uint8_t *buf, uint64_t start, uint64_t len, uint64_t need, int bi) {
                io_uring_sqe *e = &u.sqes[tail & *u.sq_mask];
                memset(e, 0, sizeof *e);
                e->opcode = u.fixed && bi >= 0 ? IORING_OP_READ_FIXED : IORING_OP_READ;
                e->fd = pc.fd, e->off = start, e->addr = (uint64_t)buf, e->len = (unsigned)len;
                e->buf_index = (uint16_t)std::max(bi, 0), e->user_data = (uint64_t)i * 8 + nr;
                bf.need[nr] = need;
                u.sq_arr[tail & *u.sq_mask] = tail & *u.sq_mask;
                tail++, queued++, qextra += nr >= 2, nr++;
            };
            bf.nf = 0;
            bf.src[1] = pc.shost;  // resident companion scales: copied, not read
            for (int r = 0; r < (pc.sbytes && !pc.shost ? 2 : 1); r++) {  // codes, scales
                const uint64_t off = r ? pc.soff : pc.off, bytes = r ? pc.sbytes : pc.bytes;
                if (pc.dir) {  // STBL_DIRECT_SLOT: the aligned middle into the slot, the head / tail blocks into the stage
                    uint8_t *dst = r ? pc.sdst : pc.dst;
                    const uint64_t A = m->dio_align, end = off + bytes, a0 = (off + A - 1) / A * A, a1 = end / A * A;
                    auto frag = [&](uint64_t s, uint64_t e2, uint64_t from, uint8_t *to, uint64_t n) {  // blocks [s, e2)
                        uint8_t *fb = bf.stage + (uint64_t)bf.nf * 2 * A;
                        bf.fsrc[bf.nf] = fb + (from - s), bf.fdst[bf.nf] = to, bf.flen[bf.nf] = (uint32_t)n, bf.nf++;
                        sub(fb, s, e2 - s, from + n - s, i);
                    };
                    if (a1 <= a0) frag(off / A * A, (end + A - 1) / A * A, off, dst, bytes);
                    else {
                        sub(dst + (a0 - off), a0, a1 - a0, a1 - a0, -1);
                        if (off < a0) frag(a0 - A, a0, off, dst, a0 - off);
                        if (a1 < end) frag(a1, a1 + A, a1, dst + (a1 - off), end - a1);
                    }
                    continue;
                }
                const uint64_t start = m->direct ? off & ~(kAlign - 1) : off;
                uint8_t *buf = pc.nur ? (r ? pc.sdst : pc.dst) - (off - start) : bf.stage + (r ? kScaleAt : 0);  // STBL_NURSERY: in place
                const uint64_t need = off - start + bytes;
                bf.src[r] = buf + (off - start);
                int bi = i;  // STBL_NURSERY: the registered chunk holding buf, or a plain read
                if (pc.nur) {
                    bi = -1;
                    for (int c = 0; u.nur_buf >= 0 && c < (int)m->nur_chunk.size(); c++)
                        if (buf >= m->nur_chunk[c].first && buf < m->nur_chunk[c].first + m->nur_chunk[c].second) bi = u.nur_buf + c;
                }
                sub(buf, start, m->direct ? (need + kAlign - 1) & ~(kAlign - 1) : need, need, bi);
            }
            bf.state = 1, bf.reads = nr, bf.bad = false, bf.got = 0;
            if (dbg && dbg_n++ < 400)
                fprintf(stderr, "stbl: ds-debug piece buf %d layer %d e %d dir %d reads %d nf %d\n", i, pc.layer, pc.e, (int)pc.dir, nr, bf.nf);
            trace_ev(m, bf.rq.left ? 'D' : bf.rq.bg ? 'B' : 'Q', pc.layer, pc.e);
        }
        __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);
        reading += (int)queued, extra += (int)qextra;
        if (dbg && queued && (queued > u.sq_n || dbg_n++ < 400))
            fprintf(stderr, "stbl: ds-debug submit %u (extra %u) reading %d extra %d sq %u%s\n", queued, qextra, reading, extra,
                    u.sq_n, queued > u.sq_n ? " SQ OVERFLOW" : "");
        if (dbg && reading && std::chrono::steady_clock::now() - dbg_t > std::chrono::seconds(2)) {
            dbg_t = std::chrono::steady_clock::now();
            fprintf(stderr, "stbl: ds-debug stall? reading %d extra %d copying %d staged %zu bufs:", reading, extra, (int)copying,
                    u.staged.size());
            for (int i = 0; i < (int)u.b.size(); i++)
                if (u.b[i].state) fprintf(stderr, " %d:s%d/r%d", i, u.b[i].state, u.b[i].reads);
            fprintf(stderr, "\n");
        }
        if (!reading && !copying && !(m->gpu_wait.load() && !u.staged.empty())) {
            std::unique_lock<std::mutex> lk(u.mu);
            if (u.stop) break;
            if (u.demand.empty()) u.cv.wait_for(lk, std::chrono::milliseconds(1));
            continue;
        }
        bool spin = u.spin == 2 && reading;  // STBL_IO_SPIN: poll the completion queue instead of sleeping in it
        for (const Uring::Buf &bf : u.b)
            if (u.spin == 1 && bf.state == 1 && (bf.rq.left || bf.rq.dem)) spin = true;
        const unsigned wait = reading && !copying && !spin ? 1 : 0;  // pending copies are polled
        if (syscall(__NR_io_uring_enter, u.fd, queued, wait, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 && errno != EINTR)
            throw std::runtime_error("io_uring_enter failed");
        unsigned head = *u.cq_head, reaped = 0;
        while (head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) {
            const io_uring_cqe &c = u.cqes[head & *u.cq_mask];
            Uring::Buf &bf = u.b[c.user_data / 8];
            head++, reaped++, reading--, extra -= c.user_data % 8 >= 2;
            if (c.res < 0 || (uint64_t)c.res < bf.need[c.user_data % 8]) bf.bad = true;
            if (c.res > 0) bf.got += (uint64_t)c.res;
            if (dbg && (c.res < 0 || (uint64_t)c.res < bf.need[c.user_data % 8] || dbg_n++ < 400))
                fprintf(stderr, "stbl: ds-debug cqe buf %llu read %llu res %d need %llu reads left %d reading %d\n",
                        (unsigned long long)(c.user_data / 8), (unsigned long long)(c.user_data % 8), c.res,
                        (unsigned long long)bf.need[c.user_data % 8], bf.reads - 1, reading);
            if (--bf.reads) continue;
            io_piece(m, bf.rq, bf.got);
            trace_ev(m, bf.rq.left ? 'Y' : bf.rq.bg ? 'b' : 'Z', bf.rq.pc.layer, bf.rq.pc.e);
            if (bf.rq.pc.dir && !bf.bad) {  // STBL_DIRECT_SLOT: the head / tail bytes from the stage
                for (int k = 0; k < bf.nf; k++) memcpy(bf.fdst[k], bf.fsrc[k], bf.flen[k]);
                if (bf.rq.pc.shost) memcpy(bf.rq.pc.sdst, bf.rq.pc.shost, bf.rq.pc.sbytes);  // resident companion scales
            }
            if (bf.rq.pc.dir && !bf.bad && !m->cc_fd.empty()) cache_check(m, bf.rq.pc);
            if (bf.rq.pc.nur || bf.rq.pc.dir) {  // STBL_NURSERY / STBL_DIRECT_SLOT: read in place, nothing to copy
                uring_done(m, bf.rq, !bf.bad);
                bf.state = 0;
                continue;
            }
            if (!bf.bad && !bf.rq.left && m->pf_defer && !bf.rq.job->urgent.load()) {  // STBL_PF_DEFER: stays staged
                (bf.rq.bg ? u.bg_busy : u.pf_busy)--;
                bf.rq.counted = false;
                bf.state = 3;
                u.staged.push_back((int)(c.user_data / 8));
                m->pf_staged++;
                continue;
            }
            if (bf.bad || land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 ||
                cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
                uring_done(m, bf.rq, false);
                bf.state = 0;
                continue;
            }
            bf.state = 2;
        }
        __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
        if (!reaped && (copying || !u.staged.empty() || spin)) std::this_thread::yield();
    }
}

// Sets up an io_uring of `entries` submission entries and maps its rings into u.
void ring_setup(Uring &u, unsigned entries) {
    io_uring_params pr;
    memset(&pr, 0, sizeof pr);
    u.fd = (int)syscall(__NR_io_uring_setup, entries, &pr);
    if (u.fd < 0) {
        const int e = errno;
        throw std::runtime_error(std::string("io_uring_setup failed: ") + strerror(e) + " (errno " + std::to_string(e) +
                                 "); the engine reads the checkpoint through io_uring: it may be turned off on this kernel (sysctl "
                                 "kernel.io_uring_disabled) or blocked by a container's seccomp profile; run on the host, or allow "
                                 "io_uring there");
    }
    auto ring = [&](size_t bytes, uint64_t what) {
        void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u.fd, (off_t)what);
        if (p == MAP_FAILED) throw std::runtime_error("io_uring mmap failed");
        stbl_ledger_mapped(p, bytes);  // unmapped at stbl_close: the ring (and the buffers registered with it) goes with its last mapping
        return (uint8_t *)p;
    };
    uint8_t *sq = ring(pr.sq_off.array + pr.sq_entries * 4, IORING_OFF_SQ_RING);
    uint8_t *cq = ring(pr.cq_off.cqes + pr.cq_entries * sizeof(io_uring_cqe), IORING_OFF_CQ_RING);
    u.sqes = (io_uring_sqe *)ring(pr.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES);
    u.sq_tail = (unsigned *)(sq + pr.sq_off.tail), u.sq_mask = (unsigned *)(sq + pr.sq_off.ring_mask);
    u.sq_arr = (unsigned *)(sq + pr.sq_off.array);
    u.cq_head = (unsigned *)(cq + pr.cq_off.head), u.cq_tail = (unsigned *)(cq + pr.cq_off.tail);
    u.cq_mask = (unsigned *)(cq + pr.cq_off.ring_mask), u.cqes = (io_uring_cqe *)(cq + pr.cq_off.cqes);
    u.sq_n = pr.sq_entries;
}

void uring_open(stbl_model *m, int depth, int pf_max, int extra) {
    auto made = std::make_unique<Uring>();
    Uring *u = made.get();
    u->pf_max = pf_max;
    u->depth = depth;
    const char *wd = getenv("STBL_PF_WITH_DEMAND"), *bi = getenv("STBL_PF_BG_INFLIGHT");
    u->with_demand = wd && wd[0] ? atoi(wd) : 8;
    const char *sp = getenv("STBL_IO_SPIN"), *ic = getenv("STBL_IO_CPU");
    u->spin = sp && sp[0] ? atoi(sp) : 1;
    u->cpu = ic && ic[0] ? atoi(ic) : -1;
    u->bg_max = bi && bi[0] ? atoi(bi) : 2;
    if (const char *v = getenv("STBL_PF_NOPRIO"); v && v[0]) u->noprio = atoi(v) != 0;
    m->ur = std::move(made);  // the model's from here: stbl_close closes what is made below when the load stops on the way
    ring_setup(*u, (m->dslot ? 6 : 2) * depth);  // two reads per piece (STBL_DIRECT_SLOT: up to six)
    const int nb = depth + extra;
    u->b.resize(nb);
    std::vector<iovec> iov(nb);
    for (int i = 0; i < nb; i++) {
        CK(cudaMallocHost(&u->b[i].stage, kStage));
        if ((uintptr_t)u->b[i].stage % kAlign) throw std::runtime_error("reader stage is not page aligned");
        CK(cudaStreamCreateWithFlags(&u->b[i].st, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&u->b[i].ev, cudaEventDisableTiming));
        iov[i] = {u->b[i].stage, kStage};
    }
    const char *nf = getenv("STBL_NURSERY_FIXED");
    if (!m->nur_chunk.empty() && (!nf || !nf[0] || atoi(nf))) {  // with the nursery chunks, else the stages alone
        for (auto [p, n] : m->nur_chunk) iov.push_back({p, n});
        u->fixed = syscall(__NR_io_uring_register, u->fd, IORING_REGISTER_BUFFERS, iov.data(), (unsigned)iov.size()) == 0;
        if (u->fixed) u->nur_buf = nb;
        fprintf(stderr, "stbl: nursery chunks %sregistered with io_uring\n", u->fixed ? "" : "not ");
    }
    if (!u->fixed) u->fixed = syscall(__NR_io_uring_register, u->fd, IORING_REGISTER_BUFFERS, iov.data(), nb) == 0;
    static std::atomic<bool> said{false};  // once a process
    if (!u->fixed && !said.exchange(true)) {
        const int e = errno;
        rlimit rl{};
        getrlimit(RLIMIT_MEMLOCK, &rl);
        auto kib = [](rlim_t v) { return v == RLIM_INFINITY ? std::string("unlimited") : std::to_string((unsigned long long)(v >> 10)) + " KiB"; };
        fprintf(stderr,
                "stbl: io_uring could not register its read buffers (%s, errno %d): the locked-memory limit (ulimit -l) is %s, its "
                "hard limit %s, and stblarge raises the first to the second at start; reads go on through io_uring without "
                "registered buffers. A higher hard limit is an administrator's to set: memlock in /etc/security/limits.conf, "
                "in effect from the next login, or LimitMEMLOCK= in a systemd service's unit, in effect once the service "
                "restarts after systemctl daemon-reload\n",
                strerror(e), e, kib(rl.rlim_cur).c_str(), kib(rl.rlim_max).c_str());
    }
    load_fail_at("uring");  // STBL_LOAD_FAIL (a test): the reader made but its thread not started
    m->ur->th = std::thread(m->gdec ? gdec_reader_for(m) : m->ent ? uring_loop_ent : uring_loop, m);  // STBL_ENT: the reader with the decode (an x64 directory's: STBL_GDEC)
}

// A background prefetch's queued pieces move to the prefetch queue, at its front when its layer is waiting for it (pf_mu
// held).
void pf_promote(stbl_model *m, const std::shared_ptr<PfJob> &jb, bool front) {
    std::vector<std::pair<std::shared_ptr<PfJob>, int>> mv;
    for (auto it = m->pf_bg.begin(); it != m->pf_bg.end();) {
        if (it->first == jb) {
            mv.push_back(*it);
            it = m->pf_bg.erase(it);
        } else {
            ++it;
        }
    }
    jb->bg = false;
    m->pf_promoted++;
    m->pf_promo_bg++;
    m->pf_queue.insert(front ? m->pf_queue.begin() : m->pf_queue.end(), mv.begin(), mv.end());
}

// STBL_PF_PROMOTE: the queued pieces of a prefetch its layer has routed move to the demand queue.
void pf_demand(stbl_model *m, const std::shared_ptr<PfJob> &jb) {
    std::vector<UrReq> mv;
    {
        std::lock_guard<std::mutex> lk(m->pf_mu);
        if (jb->state.load() != 1) return;  // failed since: its layer reads it whole
        for (auto *q : {&m->pf_queue, &m->pf_bg})
            for (auto it = q->begin(); it != q->end();) {
                if (it->first == jb) {
                    mv.push_back({jb->ps[it->second], nullptr, nullptr, jb, false, true, nullptr, nullptr, true, jb->seq});
                    it = q->erase(it);
                } else {
                    ++it;
                }
            }
        jb->inflight += (int)mv.size();
    }
    if (mv.empty()) return;
    m->pf_promoted++;
    m->pf_promo_dem++;
    {
        std::lock_guard<std::mutex> lk(m->ur->mu);
        m->ur->demand.insert(m->ur->demand.end(), mv.begin(), mv.end());
    }
    m->ur->cv.notify_all();
}
