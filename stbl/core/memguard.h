// STBL_MEMGUARD (default 0: off): the running memory guard. The expert cache is sized once at load (MemAvailable less the
// headroom); while the engine runs, other processes, the page cache and the engine's own host memory move. The guard samples
// /proc a few times a second and, when memory runs short, hands bands of the cache back to the system (the coldest ones,
// their experts evicted, the bands' host NUMA memory unmapped), and maps them again once MemAvailable is back above the load's
// headroom and no lack has been seen for a while, never above the load's size. 1: it acts when the engine itself lacks memory
// (its pages swapped out or back in while MemFree is low) or the machine is about to run out (turbo: the machine is ours,
// other processes being swapped is not a reason); 2: also when other processes are being swapped while MemFree is low (agent
// mode: give memory back to the other services).
//
// This header is the guard's policy, free of CUDA and of the engine (a host-only unit test covers it): the /proc
// parsers, the judgement over a window of samples, and which bands to unmap or map again. core/memguard.cu is the engine's
// side (the banded allocation, the sampler thread, the actions at a safe point). Not a compile unit: stbl/model.cu includes
// it inside the anonymous namespace, so it includes nothing itself: it needs <stdint.h>, <stdio.h>, <stdlib.h>, <string.h>,
// <algorithm>, <deque>, <string> and <vector> before it.
#pragma once

struct MemGuard;  // core/memguard.cu (stbl_model::mg)
struct SlotPools;  // core/slot_pools.h (stbl_model::sp): STBL_SLOT_POOLS
struct CacheBands;  // core/lend.cu (stbl_model::cb): STBL_CACHE_BANDS's bands and leases

// What the engine leaves the machine while it runs: a shrink of the cache frees up to it, and a prefill's longer passes keep this much
// MemAvailable past the user's --reserve (core/pf_auto.cu).
constexpr double kMemFloor = 2.0 * (1ull << 30);

// The thresholds (defaults set from measured runs on a DGX Spark, 2026-11-19).
struct MgCfg {
    int mode = 0;                        // STBL_MEMGUARD: 0 off, 1 the engine's own lack, 2 also the other processes'
    double win_s = 2.0;                  // the rates are over the samples of the last win_s seconds since the last action
    double lo_free = 1.0 * (1ull << 30); // STBL_MEMGUARD_FREE_GIB: a lack counts while the window's lowest MemFree is below this
                                         // (normal turbo runs go down to 0.64 - 1.0 GiB with the engine never swapped)
    double target_free = kMemFloor;           // a shrink frees up to this MemFree
    double grow_avail = 5.0 * (1ull << 30);   // a growth leaves at least this MemAvailable (the load's headroom + 1 GiB), or
                                              // the running level (the median of the first base_s with the full cache) + 0.5
                                              // GiB when lower (turbo runs sit at 2.7 - 2.9 GiB, agent ones at 13.4: stress2)
    double base_s = 30.0;
    double self_swap = 2.0 * (1 << 20);       // the engine's VmSwap moving this much in the window (out or back in)
    double self_flt = 5000;                   // or its major faults per second (code pages thrashing; logged to calibrate)
    double sys_in = 2000;                     // mode 2: swap-ins per second of the other processes (pswpin less the engine's)
    double psi_some = 0.10;                   // mode 2: the share of the window some task stalled on memory (PSI)
    double oom = 1.5 * (1ull << 30);          // MemAvailable + SwapFree below this: about to run out, whatever the mode
    double max_step = 2.0 * (1ull << 30);     // at most this much per action
    double cooldown_s = 3.0;                  // no shrink sooner after an action (the kernel settles, the window refills)
    double quiet_s = 30.0;                    // a growth only after this long without a lack (doubled, up to 16 times, each
                                              // time a lack follows a growth within 2 quiet_s: no seesaw)
    double min_frac = 0.25;                   // never below this share of the load's cache
};

// One sample of the counters. -1: not available (PSI without CONFIG_PSI; a field the kernel lacks).
struct MgSample {
    double t = 0;                               // seconds (steady clock)
    int64_t mem_free = -1, mem_avail = -1, swap_free = -1;  // bytes (/proc/meminfo)
    int64_t pswpin = -1, pswpout = -1;          // pages (/proc/vmstat)
    int64_t psi_some = -1, psi_full = -1;       // microseconds stalled, cumulative (/proc/pressure/memory)
    int64_t self_majflt = -1;                   // the engine's major faults (/proc/self/stat field 12)
    int64_t self_swap = -1;                     // the engine's swapped out bytes (/proc/self/status VmSwap)
};

// "Name:   123 kB" lines (meminfo, status) -> bytes; "name 123" lines (vmstat) -> the number. -1 when absent.
inline int64_t mg_field(const std::string &text, const char *name, bool kb) {
    const size_t n = strlen(name);
    for (size_t at = 0; at < text.size();) {
        size_t end = text.find('\n', at);
        if (end == std::string::npos) end = text.size();
        if (end - at > n && text.compare(at, n, name) == 0 && (text[at + n] == ':' || text[at + n] == ' ')) {
            const long long v = strtoll(text.c_str() + at + n + 1, nullptr, 10);  // (strtoll skips the blanks)
            return kb ? v * 1024 : v;
        }
        at = end + 1;
    }
    return -1;
}

// /proc/pressure/memory: "some avg10=.. avg60=.. avg300=.. total=N" and "full ..." -> the totals (microseconds).
inline void mg_parse_psi(const std::string &text, MgSample &s) {
    for (const char *k : {"some", "full"}) {
        const size_t at = text.find(k);
        if (at == std::string::npos) continue;
        const size_t tt = text.find("total=", at);
        if (tt == std::string::npos) continue;
        (k[0] == 's' ? s.psi_some : s.psi_full) = strtoll(text.c_str() + tt + 6, nullptr, 10);
    }
}

// /proc/self/stat: field 12 (majflt), counted after the ")" that ends the command name (which may hold spaces).
inline int64_t mg_parse_majflt(const std::string &text) {
    const size_t rp = text.rfind(')');
    if (rp == std::string::npos) return -1;
    const char *p = text.c_str() + rp + 1;
    for (int field = 3; field <= 12; field++) {  // fields 3 (state) .. 12 (majflt)
        while (*p == ' ') p++;
        if (!*p) return -1;
        if (field == 12) return strtoll(p, nullptr, 10);
        while (*p && *p != ' ') p++;
    }
    return -1;
}

inline void mg_parse_meminfo(const std::string &t, MgSample &s) {
    s.mem_free = mg_field(t, "MemFree", true), s.mem_avail = mg_field(t, "MemAvailable", true);
    s.swap_free = mg_field(t, "SwapFree", true);
}
inline void mg_parse_vmstat(const std::string &t, MgSample &s) { s.pswpin = mg_field(t, "pswpin", false), s.pswpout = mg_field(t, "pswpout", false); }
inline void mg_parse_status(const std::string &t, MgSample &s) { s.self_swap = mg_field(t, "VmSwap", true); }

inline std::string mg_slurp(const char *path) {
    std::string out;
    if (FILE *f = fopen(path, "r")) {
        char buf[4096];
        for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) out.append(buf, n);
        fclose(f);
    }
    return out;
}

// A sample of this machine and process (only reads /proc; a few tens of microseconds).
inline MgSample mg_sample(double t) {
    MgSample s;
    s.t = t;
    mg_parse_meminfo(mg_slurp("/proc/meminfo"), s);
    mg_parse_vmstat(mg_slurp("/proc/vmstat"), s);
    mg_parse_psi(mg_slurp("/proc/pressure/memory"), s);
    s.self_majflt = mg_parse_majflt(mg_slurp("/proc/self/stat"));
    mg_parse_status(mg_slurp("/proc/self/status"), s);
    return s;
}

// What the window says.
enum MgWhy { kMgNone = 0, kMgSelf = 1, kMgOthers = 2, kMgOom = 3, kMgGrow = 4 };
inline const char *mg_why_name(int w) {
    static const char *const n[] = {"none", "the engine's pages swapped", "other processes swapped", "about to run out of memory", "memory free again"};
    return n[w >= 0 && w <= 4 ? w : 0];
}

struct MgRates {
    double dt = 0, self_out = 0, self_in = 0, self_flt = 0, sys_in = 0, psi_some = -1;  // bytes of the engine's swapped out / in
    int64_t min_free = -1;  // the lowest MemFree of the window (kswapd lifts it again right after it has swapped)
};

// The judge's state: the samples since the last action (at most win_s old), the last action's and the last lack's times.
struct MgJudge {
    std::deque<MgSample> win;
    double last_action = -1e9, last_lack = -1e9;  // (last_lack starts at the first sample: a growth waits quiet_s from there)
    double last_grow = -1e9, quiet_mul = 1;
    double t0 = -1, base_avail = -1;   // the first sample's time; the running MemAvailable with the full cache (-1: not yet)
    std::vector<int64_t> early;        // MemAvailable of the first base_s, while the cache is full
};

inline MgRates mg_rates(const MgJudge &j) {
    MgRates r;
    if (j.win.size() < 2) return r;
    const MgSample &a = j.win.front(), &b = j.win.back();
    r.dt = b.t - a.t;
    if (r.dt <= 0) return r;
    if (a.self_swap >= 0 && b.self_swap >= 0) {  // VmSwap: its swap entries (out: up; back in: down)
        r.self_out = (double)std::max<int64_t>(0, b.self_swap - a.self_swap);
        r.self_in = (double)std::max<int64_t>(0, a.self_swap - b.self_swap);
    }
    if (a.self_majflt >= 0 && b.self_majflt >= 0) r.self_flt = (b.self_majflt - a.self_majflt) / r.dt;
    if (a.pswpin >= 0 && b.pswpin >= 0) r.sys_in = std::max(0.0, (b.pswpin - a.pswpin - r.self_in / 4096) / r.dt);
    if (a.psi_some >= 0 && b.psi_some >= 0) r.psi_some = (b.psi_some - a.psi_some) / (r.dt * 1e6);
    for (const MgSample &x : j.win)
        if (x.mem_free >= 0 && (r.min_free < 0 || x.mem_free < r.min_free)) r.min_free = x.mem_free;
    return r;
}

// A verdict: bytes > 0 to free (shrink), < 0 to take back (grow), 0 nothing; why.
struct MgVerdict {
    int64_t bytes = 0;
    int why = kMgNone;
};

// Adds sample s and judges. live: the cache's mapped bytes now; full: the load's; band: the step. The caller reports an
// action it carried out with mg_acted (the window restarts there, so one burst is not answered twice).
inline MgVerdict mg_judge(const MgCfg &c, MgJudge &j, const MgSample &s, int64_t live, int64_t full, int64_t band) {
    MgVerdict v;
    if (!c.mode) return v;
    if (j.last_lack < -1e8) j.last_lack = s.t;
    if (j.t0 < 0) j.t0 = s.t;
    if (j.base_avail < 0) {
        if (s.t - j.t0 < c.base_s) {
            if (live == full && s.mem_avail >= 0) j.early.push_back(s.mem_avail);
        } else if (!j.early.empty()) {
            std::sort(j.early.begin(), j.early.end());
            j.base_avail = (double)j.early[j.early.size() / 2];
        }
    }
    j.win.push_back(s);
    while (j.win.size() > 2 && s.t - j.win[1].t >= c.win_s) j.win.pop_front();
    const MgRates r = mg_rates(j);
    const bool low = r.min_free >= 0 && r.min_free < c.lo_free;
    const bool full_window = r.dt >= 0.5 * c.win_s;
    const bool self = full_window && low && (r.self_out >= c.self_swap || r.self_in >= c.self_swap || r.self_flt >= c.self_flt);
    const bool others = c.mode >= 2 && full_window && low && (r.sys_in >= c.sys_in || r.psi_some >= c.psi_some);
    const bool oom = s.mem_avail >= 0 && s.swap_free >= 0 && s.mem_avail + s.swap_free < c.oom;
    if (self || others || oom) {
        if (j.last_lack < j.last_grow && s.t - j.last_grow < 2 * c.quiet_s * j.quiet_mul)  // the first lack after a growth
            j.quiet_mul = std::min(16.0, 2 * j.quiet_mul);
        j.last_lack = s.t;
    }
    const int64_t floor_bytes = (int64_t)(c.min_frac * full);
    if ((self || others || oom) && s.t - j.last_action >= c.cooldown_s && live > floor_bytes) {
        const double want = std::min(c.max_step, std::max<double>((double)band, c.target_free - (double)s.mem_free));
        v.bytes = std::min<int64_t>((int64_t)want, live - floor_bytes);
        v.why = oom ? kMgOom : self ? kMgSelf : kMgOthers;
        if (v.bytes < band) v.bytes = 0, v.why = kMgNone;  // less than a band above the floor
        return v;
    }
    // growth: MemAvailable back above the load's headroom (MemFree alone stays near the watermarks in turbo, the page cache
    // filling what the guard gave back), no lack for quiet_s (times the back-off)
    if (live < full && s.mem_avail >= 0 && s.t - j.last_lack >= c.quiet_s * j.quiet_mul && s.t - j.last_action >= c.cooldown_s) {
        const double keep = j.base_avail >= 0 ? std::min(c.grow_avail, j.base_avail + 0.5 * (1ull << 30)) : c.grow_avail;
        const double room = (double)s.mem_avail - keep;
        if (room >= band) {
            v.bytes = -(int64_t)std::min<double>({room, c.max_step, (double)(full - live)});
            v.why = kMgGrow;
            if (-v.bytes < band) v.bytes = 0, v.why = kMgNone;
        }
    }
    // a growth that stayed without a lack for as long as a lack after it would have doubled the quiet time: forgiven
    if (j.quiet_mul > 1 && j.last_grow > j.last_lack && s.t - j.last_grow >= 2 * c.quiet_s * j.quiet_mul) j.quiet_mul = 1;
    return v;
}

// The caller carried out verdict v at time t.
inline void mg_acted(MgJudge &j, double t, const MgVerdict &v) {
    j.last_action = t;
    if (v.bytes < 0) j.last_grow = t;
    j.win.clear();  // the window restarts after the action
}

// ---- the bands ---------------------------------------------------------------------------------------------------
// The cache is slots of slot_bytes back to back from its start; its memory is nb bands of band bytes (the last one may be
// shorter), each mapped on its own, so that one can be unmapped. A slot can hold an expert only while every band it
// touches is mapped.

struct MgGeom {
    int slots = 0;
    uint64_t slot_bytes = 0, band = 0, total = 0;  // total: the mapped size (slots x slot_bytes rounded up to the granularity)
    int nb() const { return band ? (int)((total + band - 1) / band) : 0; }
    int band_lo(int s) const { return (int)((uint64_t)s * slot_bytes / band); }
    int band_hi(int s) const { return (int)(((uint64_t)s * slot_bytes + slot_bytes - 1) / band); }
    int slot_lo(int b) const { return (int)((uint64_t)b * band / slot_bytes); }  // the first slot touching band b
    int slot_hi(int b) const {                                                    // the last
        const uint64_t end = std::min(total, (uint64_t)(b + 1) * band);
        return std::min(slots - 1, (int)((end - 1) / slot_bytes));
    }
    uint64_t band_at(int b) const { return (uint64_t)b * band; }
    uint64_t band_len(int b) const { return std::min(band, total - band_at(b)); }
};

inline bool mg_usable(const MgGeom &g, const std::vector<char> &mapped, int s) {
    for (int b = g.band_lo(s); b <= g.band_hi(s); b++)
        if (!mapped[b]) return false;
    return true;
}

// The slots' states for a shrink: what unmapping a band would cost.
enum MgSlot : int8_t { kSlotFree = 0, kSlotHeld = 1, kSlotBusy = 2 };

// Picks bands to unmap, bytes at least (whole bands), the coldest first: a band's cost is, over the usable slots it would
// make unusable, 0.01 for a free one plus its expert's warmth (0 the coldest cached expert, 1 the warmest), per byte it
// frees (the last band may be short); a band with a
// busy slot (being read, or used by work in flight) is never picked. Picks one at a time and updates `mapped` (a band next
// to an unmapped one costs less: its straddling slot is lost already). Returns the bands in the order picked.
inline std::vector<int> mg_pick_shrink(const MgGeom &g, std::vector<char> &mapped, const std::vector<int8_t> &state,
                                       const std::vector<float> &warmth, uint64_t bytes) {
    std::vector<int> out;
    uint64_t got = 0;
    while (got < bytes) {
        int best = -1;
        double best_c = 0;
        for (int b = g.nb() - 1; b >= 0; b--) {
            if (!mapped[b]) continue;
            double cost = 0;
            bool ok = true;
            for (int s = g.slot_lo(b); s <= g.slot_hi(b) && ok; s++) {
                if (!mg_usable(g, mapped, s)) continue;
                if (state[s] == kSlotBusy) ok = false;
                else cost += 0.01 + (state[s] == kSlotHeld ? warmth[s] : 0.0f);
            }
            cost /= (double)g.band_len(b);
            if (ok && (best < 0 || cost < best_c)) best = b, best_c = cost;
        }
        if (best < 0) break;
        mapped[best] = 0;
        got += g.band_len(best);
        out.push_back(best);
    }
    return out;
}

// Picks unmapped bands to map again, bytes at most (whole bands), those that make the most slots usable first (a band
// between mapped ones gives back its straddling slots too); ties: the lowest band. Updates `mapped`.
inline std::vector<int> mg_pick_grow(const MgGeom &g, std::vector<char> &mapped, uint64_t bytes) {
    std::vector<int> out;
    uint64_t got = 0;
    for (;;) {
        int best = -1, best_n = -1;
        for (int b = 0; b < g.nb(); b++) {
            if (mapped[b] || got + g.band_len(b) > bytes) continue;
            mapped[b] = 1;
            int n = 0;
            for (int s = g.slot_lo(b); s <= g.slot_hi(b); s++) n += mg_usable(g, mapped, s);
            mapped[b] = 0;
            if (n > best_n) best = b, best_n = n;
        }
        if (best < 0) break;
        mapped[best] = 1;
        got += g.band_len(best);
        out.push_back(best);
    }
    return out;
}

// Warmth of the cached experts in [0, 1] by rank (0 the coldest): score[s] for a held slot (higher: warmer; the eviction's
// own order), -1 for the others (warmth 0).
inline std::vector<float> mg_warmth(const std::vector<double> &score) {
    std::vector<int> held;
    for (int s = 0; s < (int)score.size(); s++)
        if (score[s] >= 0) held.push_back(s);
    std::stable_sort(held.begin(), held.end(), [&](int a, int b) { return score[a] < score[b]; });
    std::vector<float> w(score.size(), 0.0f);
    for (size_t i = 0; i < held.size(); i++) w[held[i]] = held.size() > 1 ? (float)i / (float)(held.size() - 1) : 0.0f;
    return w;
}
