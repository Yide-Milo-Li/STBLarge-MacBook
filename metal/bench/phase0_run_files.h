// Files of one Phase 0 run: its scratch data, its result file, and the read offsets of its passes.
//
// Host-only (POSIX, no Metal), so the cleanup on a failure and on Ctrl-C, the unique result paths
// and the offset plans are tested without a Mac.

#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <sched.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>

namespace phase0 {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed = 0x9e3779b97f4a7c15ULL) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// -----------------------------------------------------------------------------
// Files the run owns
// -----------------------------------------------------------------------------
//
// A run removes the files it created and nothing else. Every such file is created with O_EXCL and
// registered here first; the registry is emptied when the process exits, also through exit() on a
// fatal error, and on SIGINT, SIGTERM and SIGHUP. A file that was there before the run is never
// registered, so it is never removed.

constexpr int kMaxOwnedFiles = 8;

namespace detail {

struct OwnedState {
    char files[kMaxOwnedFiles][PATH_MAX];
    std::atomic<int> file_live[kMaxOwnedFiles];
    char dir[PATH_MAX];
    std::atomic<int> dir_live;
    std::atomic<int> creating;
    std::atomic<int> closing;
    std::atomic<int> installed;
};

inline OwnedState g_owned{};

inline const int kOwnedSignals[] = {SIGINT, SIGTERM, SIGHUP};

// Async-signal-safe: atomics, unlink and rmdir only.
inline void owned_cleanup() noexcept {
    OwnedState &s = g_owned;
    for (int i = 0; i < kMaxOwnedFiles; ++i) {
        if (s.file_live[i].exchange(0) != 0) unlink(s.files[i]);
    }
    // Fails, and leaves the directory, while a released file is still in it.
    if (s.dir_live.exchange(0) != 0) rmdir(s.dir);
}

// The cleanup of a process that is ending. From here on nothing new is created, so a thread that
// is still running cannot leave a file behind the cleanup's back.
inline void owned_final_cleanup() noexcept {
    g_owned.closing.store(1);
    // A thread inside CreateSection has the signals blocked, so this runs on another thread: wait
    // until the file it is creating is registered and exists.
    for (int spin = 0; g_owned.creating.load() != 0 && spin < 1000000; ++spin) sched_yield();
    owned_cleanup();
}

inline void owned_on_signal(int sig) {
    const int saved_errno = errno;
    owned_final_cleanup();
    errno = saved_errno;
    // Die of the signal, so the caller sees the usual status.
    signal(sig, SIG_DFL);
    raise(sig);
}

inline void owned_install() {
    if (g_owned.installed.exchange(1) != 0) return;
    atexit(owned_final_cleanup);
    for (int sig : kOwnedSignals) {
        struct sigaction old {};
        // A signal the caller chose to ignore (nohup) stays ignored.
        if (sigaction(sig, nullptr, &old) == 0 && old.sa_handler == SIG_IGN) continue;
        struct sigaction sa {};
        sa.sa_handler = owned_on_signal;
        sigemptyset(&sa.sa_mask);
        sigaction(sig, &sa, nullptr);
    }
}

// Between its constructor and destructor the final cleanup cannot run on this thread and waits on
// others. A section entered after the final cleanup began must create nothing: see closing().
struct CreateSection {
    sigset_t old_mask;
    CreateSection() {
        sigset_t block;
        sigemptyset(&block);
        for (int sig : kOwnedSignals) sigaddset(&block, sig);
        pthread_sigmask(SIG_BLOCK, &block, &old_mask);
        g_owned.creating.store(1);
    }
    ~CreateSection() {
        const int saved_errno = errno;
        g_owned.creating.store(0);
        pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
        errno = saved_errno;
    }
    bool closing() const { return g_owned.closing.load() != 0; }
};

inline int owned_find(const std::string &path) {
    for (int i = 0; i < kMaxOwnedFiles; ++i) {
        if (g_owned.file_live[i].load() != 0 && path == g_owned.files[i]) return i;
    }
    return -1;
}

}  // namespace detail

// Creates `path`, which must not exist yet, and registers it for removal. Returns the descriptor
// (read and write), or -1 with errno of the open and a message.
inline int owned_create(const std::string &path, mode_t mode, std::string &err) {
    detail::owned_install();
    if (path.empty() || path.size() >= PATH_MAX) {
        err = "path is empty or too long: " + path;
        errno = ENAMETOOLONG;
        return -1;
    }
    detail::CreateSection section;
    if (section.closing()) {
        err = "the run is ending, not creating " + path;
        errno = ECANCELED;
        return -1;
    }
    detail::OwnedState &s = detail::g_owned;
    int slot = -1;
    for (int i = 0; i < kMaxOwnedFiles; ++i) {
        if (s.file_live[i].load() == 0) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        err = "too many files owned by one run";
        errno = ENFILE;
        return -1;
    }
    memcpy(s.files[slot], path.c_str(), path.size() + 1);
    s.file_live[slot].store(1);
    const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, mode);
    if (fd < 0) {
        const int open_errno = errno;
        // Not created by this run (it may be someone else's file), so not this run's to remove.
        s.file_live[slot].store(0);
        err = "cannot create " + path + ": " + strerror(open_errno);
        errno = open_errno;
        return -1;
    }
    return fd;
}

// Removes a file this run created. A path the run does not own is left alone.
inline void owned_remove(const std::string &path) {
    const int slot = detail::owned_find(path);
    if (slot >= 0 && detail::g_owned.file_live[slot].exchange(0) != 0) unlink(path.c_str());
}

// Keeps a file this run created: it is no longer removed when the process ends.
inline void owned_release(const std::string &path) {
    const int slot = detail::owned_find(path);
    if (slot >= 0) detail::g_owned.file_live[slot].store(0);
}

// Makes a private directory under `parent` for the run's scratch files. It is removed with them.
inline bool scratch_dir_create(const std::string &parent, std::string &dir, std::string &err) {
    detail::owned_install();
    std::string tmpl = parent + "/stbl-phase0-XXXXXX";
    if (tmpl.size() >= PATH_MAX) {
        err = "scratch directory path is too long: " + tmpl;
        return false;
    }
    detail::CreateSection section;
    if (section.closing()) {
        err = "the run is ending, not creating a scratch directory";
        return false;
    }
    if (detail::g_owned.dir_live.load() != 0) {
        err = "the run already has a scratch directory";
        return false;
    }
    if (mkdtemp(&tmpl[0]) == nullptr) {
        err = "cannot create a scratch directory under " + parent + ": " + strerror(errno);
        return false;
    }
    memcpy(detail::g_owned.dir, tmpl.c_str(), tmpl.size() + 1);
    detail::g_owned.dir_live.store(1);
    dir = tmpl;
    return true;
}

// Removes everything still registered. The process does this by itself when it ends.
inline void owned_cleanup() { detail::owned_cleanup(); }

// Scratch of other runs under `dir`: this version's directories and the fixed names of earlier
// versions. They belong to a run that is still going or was killed, so they are reported, not removed.
inline std::vector<std::string> foreign_scratch(const std::string &dir, const std::string &own_dir) {
    std::vector<std::string> out;
    const size_t slash = own_dir.find_last_of('/');
    const std::string own_name = slash == std::string::npos ? own_dir : own_dir.substr(slash + 1);
    DIR *d = opendir(dir.c_str());
    if (d == nullptr) return out;
    while (const dirent *e = readdir(d)) {
        const std::string name = e->d_name;
        if (name == own_name) continue;
        if (name.rfind("stbl-phase0-", 0) == 0 || name.rfind("stbl_phase0_", 0) == 0) out.push_back(dir + "/" + name);
    }
    closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

// -----------------------------------------------------------------------------
// Scratch sizes
// -----------------------------------------------------------------------------

inline int mtlio_file_gb(int file_gb) { return file_gb >= 8 ? 20 : std::max(file_gb, 4); }
inline int mtlio_overlap_file_gb(int file_gb) { return file_gb >= 8 ? 20 : std::max(file_gb * 2, 4); }

struct ScratchPlan {
    bool want_ssd = false;
    bool want_contention = false;
    bool mtlio = false;             // the device has MTLIOCommandQueue
    bool external_io_file = false;  // --io-file: the pread workloads read a file the run did not write
    int file_gb = 8;
};

// The most scratch on disk at one time. The MTLIO file of the SSD suite is gone before the
// contention suite writes its own, so the two do not add up.
inline uint64_t scratch_peak_bytes(const ScratchPlan &p) {
    const uint64_t gib = 1ULL << 30;
    const bool pread_file = !p.external_io_file && (p.want_ssd || p.want_contention);
    const uint64_t pread = pread_file ? static_cast<uint64_t>(p.file_gb) * gib : 0;
    const uint64_t ssd = (p.mtlio && p.want_ssd) ? static_cast<uint64_t>(mtlio_file_gb(p.file_gb)) * gib : 0;
    const uint64_t overlap =
        (p.mtlio && p.want_contention) ? static_cast<uint64_t>(mtlio_overlap_file_gb(p.file_gb)) * gib : 0;
    return pread + std::max(ssd, overlap);
}

inline bool free_bytes_at(const std::string &dir, uint64_t &out) {
    struct statvfs v {};
    if (statvfs(dir.c_str(), &v) != 0) return false;
    out = static_cast<uint64_t>(v.f_bavail) * static_cast<uint64_t>(v.f_frsize);
    return true;
}

// -----------------------------------------------------------------------------
// Scratch data
// -----------------------------------------------------------------------------

enum class ScratchData {
    kFresh,   // every chunk is new PRNG output, so no two blocks of the file are alike
    kRepeat,  // the file of the first Phase 0 baseline: one 16 MiB chunk repeated, its first word varied
};

constexpr uint64_t kScratchChunkBytes = 16ULL << 20;

// Writes `bytes` of data to fd and syncs it. write_seconds is the time inside write() and fsync(),
// without the time to generate the data, so both modes measure the same thing.
inline bool write_scratch_data(int fd, uint64_t bytes, uint64_t seed, ScratchData mode, double &write_seconds,
                               std::string &err) {
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); };
    std::vector<uint64_t> buf(kScratchChunkBytes / sizeof(uint64_t));
    SplitMix64 rng(seed);
    for (uint64_t &w : buf) w = rng.next();

    write_seconds = 0.0;
    uint64_t written = 0;
    while (written < bytes) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(kScratchChunkBytes, bytes - written));
        const char *p = reinterpret_cast<const char *>(buf.data());
        size_t done = 0;
        const auto t0 = Clock::now();
        while (done < want) {
            const ssize_t n = write(fd, p + done, want - done);
            if (n > 0) {
                done += static_cast<size_t>(n);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                err = std::string("write of scratch data failed: ") + (n < 0 ? strerror(errno) : "wrote 0 bytes");
                return false;
            }
        }
        write_seconds += since(t0);
        written += want;
        if (written == bytes) break;
        if (mode == ScratchData::kRepeat) {
            buf[0] ^= written;
        } else {
            for (uint64_t &w : buf) w = rng.next();
        }
    }
    const auto t0 = Clock::now();
    if (fsync(fd) != 0) {
        err = std::string("fsync of scratch data failed: ") + strerror(errno);
        return false;
    }
    write_seconds += since(t0);
    return true;
}

// -----------------------------------------------------------------------------
// Read offsets
// -----------------------------------------------------------------------------

// Every aligned block of [slice_start, slice_start + slice_len) once, in a seeded order.
inline std::vector<uint64_t> build_shuffled_offsets(uint64_t slice_start, uint64_t slice_len, uint64_t blk_bytes,
                                                    uint64_t align, uint64_t seed) {
    const uint64_t blk_aligned = ((blk_bytes + align - 1ULL) / align) * align;
    const size_t cnt = static_cast<size_t>(slice_len / blk_aligned);
    std::vector<uint64_t> offs(cnt);
    for (size_t i = 0; i < cnt; ++i) offs[i] = slice_start + static_cast<uint64_t>(i) * blk_aligned;
    SplitMix64 rng(seed);
    for (size_t i = cnt; i > 1; --i) {
        const size_t j = static_cast<size_t>(rng.next() % i);
        std::swap(offs[i - 1], offs[j]);
    }
    return offs;
}

// The offsets of the first baseline's random reads: drawn independently at 4 KiB steps, so two
// reads of a pass may cover the same bytes. The file must be larger than a block.
inline std::vector<uint64_t> build_random_offsets(uint64_t file_bytes, uint64_t blk_bytes, int nreads, uint64_t seed) {
    const uint64_t max_blk_off = (file_bytes - blk_bytes) / 4096ULL;
    std::vector<uint64_t> offs(static_cast<size_t>(nreads));
    SplitMix64 rng(seed);
    for (uint64_t &o : offs) o = (rng.next() % max_blk_off) * 4096ULL;
    return offs;
}

// Reads that share bytes with the read before them in file order. 0 for a pass without replacement.
inline size_t count_overlapping_reads(std::vector<uint64_t> offs, uint64_t blk_bytes) {
    std::sort(offs.begin(), offs.end());
    size_t n = 0;
    for (size_t i = 1; i < offs.size(); ++i) {
        if (offs[i] < offs[i - 1] + blk_bytes) ++n;
    }
    return n;
}

// -----------------------------------------------------------------------------
// Result files
// -----------------------------------------------------------------------------

// "Apple M5 Pro" -> "apple-m5-pro"
inline std::string slugify(const std::string &s) {
    std::string out;
    for (const char c : s) {
        const bool alnum = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
        if (alnum) {
            out += c;
        } else if (c >= 'A' && c <= 'Z') {
            out += static_cast<char>(c - 'A' + 'a');
        } else if (!out.empty() && out.back() != '-') {
            out += '-';
        }
    }
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out.empty() ? "unknown" : out;
}

inline std::string utc_stamp(time_t t) {
    struct tm tm {};
    gmtime_r(&t, &tm);
    char buf[32];
    strftime(buf, sizeof(buf), "%Y%m%dT%H%M%SZ", &tm);
    return buf;
}

// The name of a run's result file without ".json": the device as the run found it, then when and
// which process, so no two runs share a name.
inline std::string result_stem(const std::string &device, uint64_t ram_bytes, time_t t, long pid) {
    const uint64_t ram_gib = (ram_bytes + (1ULL << 29)) >> 30;
    return "phase0-" + slugify(device) + "-" + std::to_string(ram_gib) + "gb-" + utc_stamp(t) + "-p" +
           std::to_string(pid);
}

inline bool mkdir_p(const std::string &dir, std::string &err) {
    if (dir.empty()) {
        err = "directory name is empty";
        return false;
    }
    for (size_t i = 1; i <= dir.size(); ++i) {
        if (i != dir.size() && dir[i] != '/') continue;
        const std::string part = dir.substr(0, i);
        if (mkdir(part.c_str(), 0755) != 0 && errno != EEXIST) {
            err = "cannot create directory " + part + ": " + strerror(errno);
            return false;
        }
    }
    struct stat st {};
    if (stat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
        err = dir + " is not a directory";
        return false;
    }
    return true;
}

// Reserves a new file for the run's result under `dir`. It never takes a name that exists: a
// second run in the same second by a reused pid gets "-2". The file stays owned, and so is
// removed if the run ends before it calls owned_release() on a written result.
inline int reserve_result_file(const std::string &dir, const std::string &stem, std::string &path, std::string &err) {
    if (!mkdir_p(dir, err)) return -1;
    for (int n = 1; n <= 99; ++n) {
        path = dir + "/" + stem + (n == 1 ? "" : "-" + std::to_string(n)) + ".json";
        const int fd = owned_create(path, 0644, err);
        if (fd >= 0) return fd;
        if (errno != EEXIST) return -1;
    }
    err = "no free result name under " + dir + " for " + stem;
    return -1;
}

inline bool write_all(int fd, const std::string &data, std::string &err) {
    size_t done = 0;
    while (done < data.size()) {
        const ssize_t n = write(fd, data.data() + done, data.size() - done);
        if (n > 0) {
            done += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            err = std::string("write failed: ") + (n < 0 ? strerror(errno) : "wrote 0 bytes");
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Option values
// -----------------------------------------------------------------------------

// "2.5" -> bytes of 2.5 GiB. Refuses text that is not a finite number at or above zero.
inline bool parse_gib(const std::string &text, uint64_t &bytes) {
    if (text.empty()) return false;
    char *end = nullptr;
    errno = 0;
    const double v = strtod(text.c_str(), &end);
    if (errno != 0 || end == text.c_str() || *end != '\0') return false;
    if (!std::isfinite(v) || v < 0.0 || v > 1e9) return false;
    bytes = static_cast<uint64_t>(std::llround(v * static_cast<double>(1ULL << 30)));
    return true;
}

// Decimal or 0x hexadecimal, the whole text.
inline bool parse_u64(const std::string &text, uint64_t &value) {
    if (text.empty() || text[0] < '0' || text[0] > '9') return false;
    const bool hex = text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X');
    char *end = nullptr;
    errno = 0;
    const unsigned long long v = strtoull(text.c_str(), &end, hex ? 16 : 10);
    if (errno != 0 || end == text.c_str() || *end != '\0') return false;
    value = v;
    return true;
}

}  // namespace phase0
