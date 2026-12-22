// STBL_PREFILL_MAX=auto (not set: Recipe::pf_auto_default; core/engine_load.cu sets PfState::auto_cap): the passes of a prompt longer than p.cap (16384) as few as
// fit. Passes of equal length, n / k positions for the least k whose buffers fit in memory of their own -- what MemAvailable has
// past the load's headroom and reserve (PfState::head_bytes; a model whose experts are all in the cache leaves gigabytes), taken
// for this prefill and freed after it, nothing evicted -- or else where pf_borrow takes them -- at most a quarter
// of the expert cache (of its largest pool with STBL_SLOT_POOLS; the direct slots' own device buffers with STBL_DIRECT_SLOT; with
// STBL_PF_DEVTMP the cache's last slots it lends, pfa_lend_bytes') --
// and whose pinned host buffers leave, of MemAvailable now, the user's --reserve (PfState::reserve_bytes) and kMemFloor
// (core/memguard.h), past what a fast mode has yet to take of the room the load kept for it (pff_unspent, core/pf_fast.cu): the
// passes' length is fixed here and nothing gives memory back inside a pass; none of them: p.cap, as
// without it. When a pass of p.cap (of the prompt, if shorter) does not fit there either (a small cache), the longest whole
// number of sub-chunks that does; none: pf_borrow refuses, naming the cache that would fit one sub-chunk. One pass or several
// leave the same values in mode 0 (each position's arithmetic is the decode path's). In STBL_PF_FAST's modes a GEMM's sums can
// follow its rows, a sub-chunk's: with several passes n / k is rounded up to whole sub-chunks (k + 1 passes when that does not
// fit), so that every pass cuts the prompt where one pass does, and modes 1 .. 10 leave the values of one pass, but
// for Hy4-flash from mode 4 (an expert's kernel goes by its rows in the pass) and Qwen3.8's BF16 weights in mode 10. Part 1 (modes 11
// and 12) also takes its experts from the rows of a pass: its output follows the passes, so a longer prompt's are p.cap, however much more
// would fit, and a pass that the cache does not lend for takes memory of its own, as above; shorter ones only where neither holds
// it. Cluster support
// keeps p.cap (the worker's buffers are sized for it at its load). Not a compile unit: stbl/model.cu includes it inside the
// anonymous namespace, last.

// The bytes MemAvailable reports now (0: unread).
uint64_t pfa_mem_available() {
    uint64_t kb = 0;
    if (FILE *mi = fopen("/proc/meminfo", "r")) {
        char line[128];
        while (fgets(line, sizeof line, mi))
            if (sscanf(line, "MemAvailable: %lu kB", &kb) == 1) break;
        fclose(mi);
    }
    return kb << 10;
}

// p's buffers for passes of N positions counted (p.bytes, p.host_bytes); returns the pinned host bytes.
size_t pfa_count(stbl_model *m, PfState &p, int N) {
    p.host_bytes = 0;
    pf_alloc(m, p, N, nullptr);
    return p.host_bytes;
}

// The device bytes pf_borrow can lend the prefill's buffers (its own limits, see there).
uint64_t pfa_device_room(stbl_model *m) {
    const ExpertCache &ec = m->ec;
    if (m->pf_dev) return m->pf_dev_bytes;
    if (m->pft) return (uint64_t)m->pft->take * ec.slot_bytes;  // STBL_PF_DEVTMP: the slots pft_take lends (core/pf_devtmp.cu)
    if (m->sp) {
        const SlotPool &P = m->sp->p[m->sp->main];
        return (uint64_t)(P.n / 4) * P.span * ec.slot_bytes;
    }
    return (uint64_t)(ec.slots / 4) * ec.slot_bytes;
}

// dslot_alloc, STBL_PF_DEVTMP: the bytes of the longest pass a prefill may borrow for, a pass of the context (0: p.cap's are).
uint64_t pfa_lend_bytes(stbl_model *m) {
    if (!m->lwp || !m->lwp->auto_cap || m->ctx <= m->lwp->cap) return 0;
    pfa_count(m, *m->lwp, m->ctx);
    const uint64_t b = m->lwp->bytes;
    pfa_count(m, *m->lwp, m->lwp->cap);
    return b;
}

// The passes' length for a prompt of n positions (prefill, prefill_vl); sets p.own.
int pf_auto_cap(stbl_model *m, PfState &p, int n) {
    p.own = false;
    if (!p.auto_cap || m->cl) return p.cap;
    const uint64_t room = pfa_device_room(m);
    const bool fixed = pff_part(kPfpOea);
    const auto alone = [&](uint64_t avail) {  // part 1: p's counted buffers in memory of their own, if it holds them
        if (!fixed || !p.head_bytes || p.bytes + p.head_bytes > avail) return false;
        fprintf(stderr, "stbl: STBL_PREFILL_MAX=auto: %d positions in passes of %d (modes 11 and 12: the output follows the passes; buffers %.2f GiB of "
                "their own, %.2f GiB available)\n", n, p.cap, p.bytes / (double)(1 << 30), avail / (double)(1 << 30));
        return p.own = true;
    };
    if (n > p.cap) {
        const uint64_t fast = pff_unspent(pff_load_reserve_gib() + ds_pf_rows_reserve_gib(m));
        const size_t host0 = pfa_count(m, p, p.cap);
        const uint64_t avail = pfa_mem_available();
        for (int k = 1; !fixed; k++) {
            int N = (n + k - 1) / k;
            if (N <= p.cap) break;
            if (k > 1 && pff_mode()) N = (N + p.sub - 1) / p.sub * p.sub;
            const size_t host = pfa_count(m, p, N);
            const size_t more = host > host0 ? host - host0 : 0;
            if (p.head_bytes && p.bytes + more + p.head_bytes <= avail) {
                fprintf(stderr, "stbl: STBL_PREFILL_MAX=auto: %d positions in %d pass%s of up to %d (buffers %.2f GiB of their own, %.2f GiB pinned host, "
                        "%.2f GiB available)\n", n, k, k > 1 ? "es" : "", N, p.bytes / (double)(1 << 30), host / (double)(1 << 30), avail / (double)(1 << 30));
                p.own = true;
                return N;
            }
            if (p.bytes <= room && (!avail || host + fast + p.reserve_bytes + (uint64_t)kMemFloor <= avail)) {
                fprintf(stderr, "stbl: STBL_PREFILL_MAX=auto: %d positions in %d pass%s of up to %d (buffers %.2f GiB of the %.2f GiB the cache lends, "
                        "%.2f GiB pinned host, %.2f GiB available)\n", n, k, k > 1 ? "es" : "", N, p.bytes / (double)(1 << 30), room / (double)(1 << 30),
                        host / (double)(1 << 30), avail / (double)(1 << 30));
                return N;
            }
        }
        pfa_count(m, p, p.cap);
        if (alone(avail)) return p.cap;
        if (p.bytes <= room) {
            fprintf(stderr, "stbl: STBL_PREFILL_MAX=auto: %d positions in passes of %d (%s: %.2f GiB the cache lends, %.2f GiB available)\n", n,
                    p.cap, fixed ? "modes 11 and 12: the output follows the passes" : "no fewer fit", room / (double)(1 << 30), avail / (double)(1 << 30));
            return p.cap;
        }
    } else if (pfa_count(m, p, n), p.bytes <= room || alone(pfa_mem_available())) {
        return p.cap;
    }
    // a pass of min(p.cap, n) does not fit: the longest whole number of sub-chunks that does (the sub-chunk as at the load)
    const int N0 = std::min(p.cap, n);
    for (int N = (N0 - 1) / p.sub * p.sub; N >= p.sub; N -= p.sub) {
        const size_t host = pfa_count(m, p, N);
        if (p.bytes <= room) {
            const int k = (n + N - 1) / N;
            fprintf(stderr, "stbl: STBL_PREFILL_MAX=auto: %d positions in %d pass%s of up to %d (buffers %.2f GiB of the %.2f GiB the cache lends, "
                    "%.2f GiB pinned host, %.2f GiB available; a pass of %d does not fit)\n", n, k, k > 1 ? "es" : "", N, p.bytes / (double)(1 << 30),
                    room / (double)(1 << 30), host / (double)(1 << 30), pfa_mem_available() / (double)(1 << 30), N0);
            return N;
        }
    }
    return std::min(p.sub, N0);  // none: pf_borrow refuses it (core/prefill.cu pf_room_refuse)
}

// The load's line: the buffers of a pass of 32768, 65536, 131072 positions and of the context (those above p.cap, up to ctx).
void pf_auto_line(stbl_model *m, PfState &p, int ctx) {
    fprintf(stderr, "stbl: STBL_PREFILL_MAX=auto: a prompt longer than %d positions in the fewest passes that fit;", p.cap);
    int last = p.cap;
    for (int N : {32768, 65536, 131072, ctx}) {
        if (N <= last || N > ctx) continue;
        const size_t host = pfa_count(m, p, N);
        fprintf(stderr, " one pass of %d: %.2f GiB device, %.2f GiB pinned host;", N, p.bytes / (double)(1 << 30), host / (double)(1 << 30));
        last = N;
    }
    fprintf(stderr, "\n");
    pfa_count(m, p, p.cap);
}
