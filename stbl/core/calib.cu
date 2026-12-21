// Load-time measurements (S9 of the generic-engine migration; design 4.3; core/calib.h). Measured once per (machine, drive,
// GPU) and kept in <state dir>/calib.json (STBL_STATE_DIR, default ~/.cache/stblarge; serve.py sets it to its --state-dir):
// a later load reads the file and measures nothing, so the switches derived from it (core/knobs.cu) do not move from load
// to load with the measuring noise.
//   D   the drive's speed for expert pieces, as the engine reads them (2 MiB pieces of expert segments, O_DIRECT, io_uring at
//       STBL_URING_DEPTH): the mean of the two best of 5..10 passes of 1 GiB (STBL_SPEC_WAIT's read estimate; STBL_PREFETCH /
//       STBL_SPEC_CAP's defaults); provisional, measured again at the next load, when the drive was busy or the passes unsteady;
//   t0  a read's start-up latency: 64 random 4 KiB reads one at a time, the median;
//   B   the GPU's read bandwidth: the BF16 GEMV over the output head, 5 times (device memory), and over the expert cache's
//       memory when it is host NUMA memory (STBL_DIRECT_SLOT);
//   wake  a sleeping thread's wake-up: 200 handovers between two threads, the median (STBL_IO_SPIN's reason);
//   row threads  how many threads read the rows of a pass (4 KiB reads) fastest beside expert reads: only at a load that asks for it
//       (STBL_PF_ENGRAM_THREADS=auto, core/pf_fast.cu), added to the entry then. The other numbers are measured as before it, so an
//       entry without it stays valid (kCalibVersion as it was).
// STBL_CALIB=redo measures again and prints the old values beside the new; STBL_CALIB=0 measures nothing and keeps the
// reference values (this Spark's: 10.72 GB/s, 0.35 ms, 240 GB/s, 145 us). STBL_DISK_GBPS=X forces D whatever the file says
// (X = 10.72, the reference D: the read estimate and the derived switches as before S9). Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, after core/knobs.cu.

#include "calib_pick.h"  // calib_disk's pieces (calib_pick)

std::string state_dir() {
    if (const char *d = getenv("STBL_STATE_DIR"); d && d[0]) return d;
    const char *home = getenv("HOME");
    return std::string(home && home[0] ? home : ".") + "/.cache/stblarge";
}

// (machine, drive, GPU): the host name, the checkpoint's block device (major:minor and its model when sysfs names it), the
// GPU's name; quotes and backslashes left out (it is a JSON key).
std::string calib_key(const stbl_model *m) {
    char host[256] = {};
    gethostname(host, sizeof host - 1);
    std::string drive = "?";
    struct stat st;
    if (!m->f.paths.empty() && stat(m->f.paths[0].c_str(), &st) == 0) {
        const unsigned ma = (unsigned)(st.st_dev >> 8) & 0xfff, mi = (unsigned)((st.st_dev & 0xff) | ((st.st_dev >> 12) & 0xfff00));
        drive = std::to_string(ma) + ":" + std::to_string(mi);
        for (const char *sub : {"/device/model", "/../device/model"}) {
            char model[128] = {};
            if (FILE *f = fopen(("/sys/dev/block/" + drive + sub).c_str(), "r")) {
                if (fgets(model, sizeof model, f)) {
                    std::string s = model;
                    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
                    if (!s.empty()) drive += " " + s;
                }
                fclose(f);
                break;
            }
        }
    }
    cudaDeviceProp prop;
    std::string gpu = cudaGetDeviceProperties(&prop, 0) == cudaSuccess ? prop.name : "?";
    std::string k = std::string(host) + " | " + drive + " | " + gpu;
    k.erase(std::remove_if(k.begin(), k.end(), [](char ch) { return ch == '"' || ch == '\\' || ch == '\n'; }), k.end());
    return k;
}

// calib.json: one entry per line, "key": {"disk_gbps": .., "t0_ms": .., "b_dev_gbps": .., "b_host_gbps": .., "wake_us": ..,
// "provisional": .., "calib_version": ..}, and "row_threads": .. once measured; an entry of another kCalibVersion does not parse
// (core/calib.h).
bool calib_parse(const std::string &line, std::string &key, Calib &c) {
    const size_t a = line.find('"'), b = a == std::string::npos ? a : line.find('"', a + 1);
    if (b == std::string::npos || line.find('{', b) == std::string::npos) return false;
    key = line.substr(a + 1, b - a - 1);
    auto num = [&](const char *name, double &v) {
        const size_t at = line.find(std::string("\"") + name + "\":", b);
        if (at == std::string::npos) return false;
        v = strtod(line.c_str() + at + strlen(name) + 3, nullptr);
        return true;
    };
    double prov = 0, ver = 1;
    if (num("provisional", prov)) c.provisional = prov != 0;  // (absent in files written before it: a settled value)
    num("calib_version", ver);  // (absent in files written before it: version 1)
    if (ver != kCalibVersion) return false;
    double rows = 0;
    if (num("row_threads", rows)) c.row_threads = rows >= 1 && rows <= 512 ? (int)rows : 0;
    return num("disk_gbps", c.disk_gbps) && num("t0_ms", c.t0_ms) && num("b_dev_gbps", c.b_dev_gbps) &&
           num("b_host_gbps", c.b_host_gbps) && num("wake_us", c.wake_us);
}

std::string calib_line(const std::string &key, const Calib &c) {
    char v[256];
    snprintf(v, sizeof v, "{\"disk_gbps\": %.3f, \"t0_ms\": %.4f, \"b_dev_gbps\": %.1f, \"b_host_gbps\": %.1f, \"wake_us\": %.1f, "
             "\"provisional\": %d, \"calib_version\": %d", c.disk_gbps, c.t0_ms, c.b_dev_gbps, c.b_host_gbps, c.wake_us, c.provisional ? 1 : 0,
             kCalibVersion);
    return "\"" + key + "\": " + v + (c.row_threads > 0 ? ", \"row_threads\": " + std::to_string(c.row_threads) : "") + "}";
}

bool calib_read(const std::string &path, const std::string &key, Calib &c) {
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        std::string k;
        Calib v;
        if (calib_parse(line, k, v) && k == key) {
            c.disk_gbps = v.disk_gbps, c.t0_ms = v.t0_ms, c.b_dev_gbps = v.b_dev_gbps, c.b_host_gbps = v.b_host_gbps, c.wake_us = v.wake_us;
            c.provisional = v.provisional, c.row_threads = v.row_threads;
            return true;
        }
    }
    return false;
}

// Writes the entry of key (the other machines' entries kept), through a temporary file renamed over the old one.
bool calib_write(const std::string &path, const std::string &key, const Calib &c) {
    std::vector<std::string> lines;
    {
        std::ifstream in(path);
        for (std::string line; std::getline(in, line);) {
            std::string k;
            Calib v;
            if (calib_parse(line, k, v) && k != key) lines.push_back(calib_line(k, v));
        }
    }
    lines.push_back(calib_line(key, c));
    // missing directories with 0777, as mkdir -p: the umask decides (another user of a shared state directory can then clear it)
    for (size_t at = 1; (at = path.find('/', at)) != std::string::npos; at++) mkdir(path.substr(0, at).c_str(), 0777);
    const std::string tmp = path + ".tmp." + std::to_string(getpid());
    FILE *f = fopen(tmp.c_str(), "w");
    if (!f) return false;
    fprintf(f, "{\n");
    for (size_t i = 0; i < lines.size(); i++) fprintf(f, "%s%s\n", lines[i].c_str(), i + 1 < lines.size() ? "," : "");
    fprintf(f, "}\n");
    const bool ok = fclose(f) == 0 && rename(tmp.c_str(), path.c_str()) == 0;
    if (!ok) unlink(tmp.c_str());
    return ok;
}

// The block device's sectors read and written so far (/proc/diskstats, the line of dev's major:minor); false when not found.
bool disk_sectors(dev_t dev, uint64_t &rd, uint64_t &wr) {
    const unsigned ma = (unsigned)(dev >> 8) & 0xfff, mi = (unsigned)((dev & 0xff) | ((dev >> 12) & 0xfff00));
    std::ifstream in("/proc/diskstats");
    for (std::string line; std::getline(in, line);) {
        unsigned a, b;
        char name[64];
        unsigned long long f[11];
        if (sscanf(line.c_str(), "%u %u %63s %llu %llu %llu %llu %llu %llu %llu %llu", &a, &b, name, &f[0], &f[1], &f[2], &f[3],
                   &f[4], &f[5], &f[6], &f[7]) == 11 && a == ma && b == mi) {
            rd = f[2], wr = f[6];
            return true;
        }
    }
    return false;
}

// D and t0 (core/calib.h) from random reads of the main layers' expert segments in the checkpoint's shards (ckpt_seg, ckpt_src:
// load()'s copy of the tables before a derived store rewrites them; with STBL_F11, which the recipe opens at its LoadStep::kWeights,
// they point at its files, whose read descriptors follow the shards' in m->rfd) through the O_DIRECT descriptors, each piece
// inside its file (fstat), the way the engine reads
// experts (2 MiB pieces, io_uring depth STBL_URING_DEPTH, default 16, O_DIRECT). D is a capability: anything
// else on the drive only lowers it, so D is the mean of the two best of 5 passes of 1 GiB each after one pass not counted,
// with up to 5 more passes while the passes differ by more than 10%. The drive's own counters (/proc/diskstats) tell
// whether something else read or wrote it meanwhile: then, or when the passes stay unsteady, the value is provisional
// (cal.provisional: used for this load, measured again at the next).
void calib_disk(stbl_model *m, Calib &cal, const std::vector<uint64_t> &ckpt_seg, const std::vector<uint64_t> &ckpt_src) {
    const char *ud = getenv("STBL_URING_DEPTH");
    const int kDepth = std::max(1, std::min(ud && ud[0] ? atoi(ud) : 16, 64));
    constexpr int kReads = 512;  // 1 GiB a pass, about 0.1 s
    constexpr uint64_t kPieceBytes = 2ull << 20, kSmall = 4096;
    std::mt19937_64 rng(0x5eed);
    std::vector<std::pair<int, uint64_t>> where;  // (shard, aligned offset) of random pieces
    std::vector<uint64_t> fsz(m->rfd.size(), 0);  // each read descriptor's file size: a piece stays inside its file
    for (size_t i = 0; i < fsz.size(); i++)
        if (struct stat fs; fstat(m->rfd[i], &fs) == 0) fsz[i] = (uint64_t)fs.st_size;
    auto pick = [&](uint64_t len) {
        return calib_pick<kExpSegs>(rng, len, m->c.layers, m->c.experts, m->xg, ckpt_seg, ckpt_src, fsz);
    };
    uint8_t *buf = (uint8_t *)aligned_alloc(4096, kDepth * kPieceBytes);
    if (!buf) throw std::runtime_error("calib: no read buffer");
    Uring u;
    ring_setup(u, 2 * kDepth);
    auto pass = [&]() {  // seconds for kReads pieces at depth kDepth
        where.clear();
        for (int i = 0; i < kReads; i++) where.push_back(pick(kPieceBytes));
        unsigned tail = *u.sq_tail;
        int next = 0, done = 0, inflight = 0;
        bool bad = false;
        const auto t0 = std::chrono::steady_clock::now();
        while (done < kReads) {
            unsigned submit = 0;
            for (; inflight < kDepth && next < kReads; next++, inflight++, submit++) {
                io_uring_sqe *e = &u.sqes[tail & *u.sq_mask];
                memset(e, 0, sizeof *e);
                e->opcode = IORING_OP_READ;
                e->fd = m->rfd[where[next].first];
                e->off = where[next].second;
                e->addr = (uint64_t)(buf + (size_t)(next % kDepth) * kPieceBytes);
                e->len = (uint32_t)kPieceBytes;
                u.sq_arr[tail & *u.sq_mask] = tail & *u.sq_mask;
                tail++;
            }
            __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);
            if (syscall(__NR_io_uring_enter, u.fd, submit, 1, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 && errno != EINTR)
                throw std::runtime_error("calib: io_uring_enter failed");
            unsigned head = *u.cq_head;
            for (; head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE); head++, done++, inflight--)
                bad = bad || u.cqes[head & *u.cq_mask].res != (int)kPieceBytes;
            __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
        }
        if (bad) throw std::runtime_error("calib: an expert read failed");
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    struct stat sst;
    const bool have_dev = !m->f.paths.empty() && stat(m->f.paths[0].c_str(), &sst) == 0;
    uint64_t rd0 = 0, wr0 = 0, rd1 = 0, wr1 = 0;
    pass();  // not counted: the path warmed up
    const bool counted = have_dev && disk_sectors(sst.st_dev, rd0, wr0);
    std::vector<double> gbps;
    for (int r = 0; r < 10 && (r < 5 || *std::max_element(gbps.begin(), gbps.end()) > 1.1 * *std::min_element(gbps.begin(), gbps.end())); r++)
        gbps.push_back(kReads * (double)kPieceBytes / pass() / 1e9);
    close(u.fd);
    const double ours = (double)gbps.size() * kReads * kPieceBytes;
    double other_rd = 0, other_wr = 0;  // bytes the drive moved besides these reads
    if (counted && disk_sectors(sst.st_dev, rd1, wr1)) other_rd = std::max(0.0, (rd1 - rd0) * 512.0 - ours), other_wr = (wr1 - wr0) * 512.0;
    std::vector<double> sorted = gbps;
    std::sort(sorted.begin(), sorted.end());
    cal.disk_gbps = (sorted[sorted.size() - 1] + sorted[sorted.size() - 2]) / 2;
    const bool unsteady = sorted.back() > 1.1 * sorted.front(), busy = other_rd > 0.1 * ours || other_wr > 64.0 * (1 << 20);
    cal.provisional = unsteady || busy;
    std::string all;
    for (double g : gbps) all += (all.empty() ? "" : " ") + std::to_string(g).substr(0, 5);
    fprintf(stderr, "stbl: calib: D passes %s GB/s (depth %d, 1 GiB each), D %.2f%s%s%s\n", all.c_str(), kDepth, cal.disk_gbps,
            counted ? "" : "; /proc/diskstats not readable", busy ? "; the drive was busy (other reads / writes): provisional" : "",
            unsteady && !busy ? "; passes unsteady: provisional" : "");
    std::vector<double> ms;
    for (int i = 0; i < 64; i++) {
        const auto [sh, off] = pick(kSmall);
        const auto t0 = std::chrono::steady_clock::now();
        if (pread(m->rfd[sh], buf, kSmall, (off_t)off) != (ssize_t)kSmall) throw std::runtime_error("calib: a small read failed");
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    free(buf);
    std::sort(ms.begin(), ms.end());
    cal.t0_ms = ms[ms.size() / 2];
}

// The arm to take of the thread counts measured twice each (rate[i], rows a second; fewest threads first): the fewest threads whose mean
// is within the spread of the fastest arm's two runs of its mean, so a gain inside the noise takes no more threads.
int row_threads_pick(const std::vector<int> &arms, const std::vector<std::pair<double, double>> &rate) {
    size_t best = 0;
    for (size_t i = 1; i < arms.size(); i++)
        if (rate[i].first + rate[i].second > rate[best].first + rate[best].second) best = i;
    for (size_t i = 0; i < best; i++)
        if ((rate[i].first + rate[i].second) / 2 >= (rate[best].first + rate[best].second) / 2 - fabs(rate[best].first - rate[best].second)) return arms[i];
    return arms[best];
}

// cal.row_threads, unless calib.json has it (or STBL_CALIB=0, or no O_DIRECT descriptors: 0 stays): random 4 KiB reads of the experts'
// segments (the rows' drive, every shard's) on 32 .. 256 threads for 0.1 s each, twice, the second time in the other order, while 16
// threads read 2 MiB pieces as the pass's expert reads do: a row's latency beside them is what decides how many threads pay. A read that
// fails leaves it unmeasured. Then into calib.json's entry (read again: STBL_DISK_GBPS's value does not go into the file).
void calib_row_threads(stbl_model *m, const std::vector<uint64_t> &ckpt_seg, const std::vector<uint64_t> &ckpt_src) {
    Calib &cal = m->calib;
    const char *mode = getenv("STBL_CALIB");
    if (cal.row_threads > 0 || !m->direct || (mode && !strcmp(mode, "0"))) return;
    std::vector<uint64_t> fsz(m->rfd.size(), 0);
    for (size_t i = 0; i < fsz.size(); i++)
        if (struct stat fs; fstat(m->rfd[i], &fs) == 0) fsz[i] = (uint64_t)fs.st_size;
    std::atomic<bool> bad{false};
    struct Readers {
        std::vector<std::thread> th;
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> n{0};
        ~Readers() {
            stop = true;
            for (auto &t : th) t.join();
        }
    };
    auto start = [&](Readers &r, int threads, uint64_t len, uint64_t seed) {
        for (int t = 0; t < threads && !bad; t++) try {
                r.th.emplace_back([&, len, seed, t] {
                    uint8_t *buf = (uint8_t *)aligned_alloc(4096, len);
                    std::mt19937_64 rng(seed + t);
                    while (buf && !r.stop && !bad) {
                        const auto [sh, off] = calib_pick<kExpSegs>(rng, len, m->c.layers, m->c.experts, m->xg, ckpt_seg, ckpt_src, fsz);
                        if (pread(m->rfd[sh], buf, len, (off_t)off) != (ssize_t)len) bad = true;
                        else r.n++;
                    }
                    if (!buf) bad = true;
                    free(buf);
                });
            } catch (const std::system_error &) {  // no more threads here
                bad = true;
            }
    };
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const std::vector<int> arms = {32, 64, 128, 256};
    std::vector<std::pair<double, double>> rate(arms.size());
    double gb = 0, s = 0;
    {
        Readers pieces;
        start(pieces, 16, 2ull << 20, 0x9e0);
        for (int r = 0; r < 2; r++)
            for (size_t k = 0; k < arms.size() && !bad; k++) {
                const size_t i = r ? arms.size() - 1 - k : k;
                Readers rows;
                start(rows, arms[i], 4096, 0x40000 + 1000 * (2 * i + r));
                std::this_thread::sleep_for(std::chrono::milliseconds(20));  // (every thread reading)
                const uint64_t a = rows.n, p = pieces.n;
                const auto ta = Clock::now();
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                const double dt = std::chrono::duration<double>(Clock::now() - ta).count();
                (r ? rate[i].second : rate[i].first) = (rows.n - a) / dt, gb += (pieces.n - p) * (double)(2ull << 20) / 1e9, s += dt;
            }
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (bad) {
        fprintf(stderr, "stbl: calib: row threads not measured (a read or a thread failed)\n");
        return;
    }
    cal.row_threads = row_threads_pick(arms, rate);
    std::string all;
    for (size_t i = 0; i < arms.size(); i++) {
        char b[64];
        snprintf(b, sizeof b, "%s%d %.0f/%.0f", i ? ", " : "", arms[i], rate[i].first / 1e3, rate[i].second / 1e3);
        all += b;
    }
    fprintf(stderr, "stbl: calib: 4 KiB row reads beside expert reads (%.2f GB/s) by threads, thousands a second: %s: %d threads (%.0f ms)\n", gb / s,
            all.c_str(), cal.row_threads, ms);
    const std::string path = state_dir() + "/calib.json", key = calib_key(m);
    Calib kept;
    if (calib_read(path, key, kept)) kept.row_threads = cal.row_threads, calib_write(path, key, kept);
}

// GB/s of the BF16 GEMV of [vocab][dim] at w (one position), over 5 launches after one to warm up.
double calib_gemv(stbl_model *m, const void *w) {
    const Cfg &c = m->c;
    float *x, *y;
    CK(cudaMalloc(&x, (size_t)c.dim * 4));
    CK(cudaMalloc(&y, (size_t)c.vocab * 4));
    CK(cudaMemsetAsync(x, 0, (size_t)c.dim * 4, m->st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    stbl_gemv_bf16_n(y, w, x, (size_t)c.dim, c.vocab, c.dim, 0, 0, 1, m->st);
    CK(cudaEventRecord(e0, m->st));
    for (int i = 0; i < 5; i++) stbl_gemv_bf16_n(y, w, x, (size_t)c.dim, c.vocab, c.dim, 0, 0, 1, m->st);
    CK(cudaEventRecord(e1, m->st));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaFree(x));
    CK(cudaFree(y));
    return ms > 0 ? 5.0 * c.vocab * c.dim * 2 / (ms / 1e3) / 1e9 : 0.0;
}

// Microseconds a thread sleeping on a condition variable takes to run once woken: the median of 200 handovers.
double calib_wake() {
    std::mutex mu;
    std::condition_variable cv;
    int turn = 0;
    std::vector<double> us;
    std::chrono::steady_clock::time_point sent;
    std::thread other([&] {
        for (int i = 0; i < 200; i++) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return turn == 1; });
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - sent).count());
            turn = 0;
            cv.notify_all();
        }
    });
    for (int i = 0; i < 200; i++) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));  // the other thread is asleep by now
        {
            std::lock_guard<std::mutex> lk(mu);
            turn = 1, sent = std::chrono::steady_clock::now();
        }
        cv.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return turn == 0; });
    }
    other.join();
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

// m->calib (core/calib.h): from calib.json, measured (and written there), or the reference; then STBL_DISK_GBPS. Needs the
// expert groups, the checkpoint's segment tables (ckpt_seg, ckpt_src: calib_disk), the shards' O_DIRECT descriptors, the expert
// cache and the output head.
void calibrate(stbl_model *m, const std::vector<uint64_t> &ckpt_seg, const std::vector<uint64_t> &ckpt_src) {
    Calib &cal = m->calib;
    const char *mode = getenv("STBL_CALIB");
    const bool off = mode && !strcmp(mode, "0"), redo = mode && !strcmp(mode, "redo");
    const std::string path = state_dir() + "/calib.json", key = off ? "" : calib_key(m);
    Calib old;
    const bool had = !off && calib_read(path, key, old);
    if (had && !redo && !old.provisional) {
        cal = old, cal.from = "calib.json";
    } else if (!off) {
        const auto t0 = std::chrono::steady_clock::now();
        if (m->direct) calib_disk(m, cal, ckpt_seg, ckpt_src);  // (without O_DIRECT descriptors the page cache would be measured: the reference)
        const uint64_t hb = (uint64_t)m->c.vocab * m->c.dim * 2;
        // STBL_HEAD_ROWS: the head's GEMV goes to the drive (=1: no device copy); as many bytes of the expert cache stand in for it
        cal.b_dev_gbps = !stbl_hr_owns(m->head) ? calib_gemv(m, m->head)
                         : (uint64_t)m->ec.slots * m->ec.slot_bytes >= hb ? calib_gemv(m, m->ec.mem) : 0.0;
        cal.b_host_gbps = m->dslot && (uint64_t)m->ec.slots * m->ec.slot_bytes >= hb ? calib_gemv(m, m->ec.mem) : 0.0;
        cal.wake_us = calib_wake();
        cal.from = "measured";
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (had)
            fprintf(stderr, "stbl: calib redone (%.0f ms): D %.2f -> %.2f GB/s, t0 %.3f -> %.3f ms, B %.0f -> %.0f GB/s (host %.0f -> %.0f), "
                    "wake %.0f -> %.0f us\n", ms, old.disk_gbps, cal.disk_gbps, old.t0_ms, cal.t0_ms, old.b_dev_gbps, cal.b_dev_gbps,
                    old.b_host_gbps, cal.b_host_gbps, old.wake_us, cal.wake_us);
        else
            fprintf(stderr, "stbl: calib measured in %.0f ms%s\n", ms, m->direct ? "" : " (no O_DIRECT: D and t0 are the reference)");
        if (!calib_write(path, key, cal)) fprintf(stderr, "stbl: cannot write %s (the next load measures again)\n", path.c_str());
    }
    if (const char *d = getenv("STBL_DISK_GBPS"); d && d[0] && atof(d) > 0) cal.disk_gbps = atof(d), cal.forced = true;
}

// One line of the model and the machine, and the read-bytes bound (design 4.3; an estimate from the resident weights read
// once per forward and the routed experts each position reads, at B).
void print_bound(const stbl_model *m, int moe_layers) {
    const Cfg &c = m->c;
    const Calib &k = m->calib;
    const double E = (double)(m->sp ? m->sp->p[m->sp->big].bytes : m->ec.slot_bytes), W = m->resident, all = (double)moe_layers * c.experts;
    fprintf(stderr, "stbl: %s | E %.1f MB x %d x %d | resident %.1f GB | cache %d slots (%.0f%%) | D %.2f GB/s%s t0 %.2f ms B %.0f GB/s "
            "(%s)\n", m->recipe->name(), E / 1e6, moe_layers, c.experts, W / 1e9, cache_slots(m), all > 0 ? 100.0 * cache_slots(m) / all : 0.0,
            k.disk_gbps, k.forced ? " (STBL_DISK_GBPS)" : "", k.t0_ms, k.b_dev_gbps, k.from.c_str());
    const double B = k.b_dev_gbps * 1e9, one = W + (double)moe_layers * c.topk * E, two = W + (double)moe_layers * 1.62 * c.topk * E;
    fprintf(stderr, "stbl: bound (estimate): no drafts <= B / (resident + L topk E) = %.1f tok/s; 2 positions a round, k 1.64, "
            "u(2) 1.62 topk (DeepSeek's) <= %.1f tok/s\n", B / one, 1.64 * B / two);
}
