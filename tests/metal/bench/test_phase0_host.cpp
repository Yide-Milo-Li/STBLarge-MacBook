// Host tests for the Phase 0 benchmark's files and budget: what a run removes when it ends, fails
// or is interrupted, that result names never collide, the scratch data and read offsets, and the
// expert cache budget on machines we do not have. Usage: test_phase0_host --tmp DIR (an existing
// directory).

#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <functional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "phase0_budget.h"
#include "phase0_run_files.h"

using namespace phase0;

namespace {

int g_failures = 0;
int g_checks = 0;
std::string g_tmp;

#define CHECK(cond)                                                         \
    do {                                                                    \
        ++g_checks;                                                         \
        if (!(cond)) {                                                      \
            ++g_failures;                                                   \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                   \
    } while (0)

const uint64_t kGiB = 1ULL << 30;
const uint64_t kSlotBytes = 4374528;  // one Qwen4-35B-A3B expert in F11: gate_up and down

bool exists(const std::string &path) {
    struct stat st {};
    return lstat(path.c_str(), &st) == 0;
}

std::string read_file(const std::string &path) {
    std::string out;
    FILE *f = fopen(path.c_str(), "rb");
    if (f == nullptr) return out;
    char buf[65536];
    size_t n = 0;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    fclose(f);
    return out;
}

void write_file(const std::string &path, const std::string &data) {
    FILE *f = fopen(path.c_str(), "wb");
    if (f == nullptr) return;
    fwrite(data.data(), 1, data.size(), f);
    fclose(f);
}

// A new empty directory under the test's own.
std::string fresh_dir(const std::string &name) {
    std::string dir = g_tmp + "/" + name + "-XXXXXX";
    if (!mkdtemp(dir.data())) {
        perror("mkdtemp");
        exit(1);
    }
    return dir;
}

std::vector<std::string> list_dir(const std::string &dir) {
    std::vector<std::string> out;
    DIR *d = opendir(dir.c_str());
    if (d == nullptr) return out;
    while (const dirent *e = readdir(d)) {
        const std::string name = e->d_name;
        if (name != "." && name != "..") out.push_back(name);
    }
    closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

// What a child process left behind, as the parent sees it.
struct ChildEnd {
    bool exited = false;
    int code = -1;
    int signal = 0;
};

// Runs `body` in a child. The child writes one byte to the pipe once its files exist; the parent
// then runs `after_ready` (which may send a signal) and waits for the child to end.
ChildEnd run_child(const std::function<void(int ready_fd)> &body, const std::function<void(pid_t)> &after_ready) {
    ChildEnd end;
    int fds[2];
    if (pipe(fds) != 0) return end;
    fflush(stdout);
    fflush(stderr);
    const pid_t pid = fork();
    if (pid < 0) return end;
    if (pid == 0) {
        close(fds[0]);
        body(fds[1]);
        _exit(99);  // a body returns only by mistake
    }
    close(fds[1]);
    char byte = 0;
    const ssize_t got = read(fds[0], &byte, 1);
    close(fds[0]);
    if (got == 1 && after_ready) after_ready(pid);
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) return end;
    if (WIFEXITED(status)) {
        end.exited = true;
        end.code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        end.signal = WTERMSIG(status);
    }
    return end;
}

// The files of a small run under `parent`: a scratch directory with two files in it, and a result.
struct RunLayout {
    std::string scratch_dir;
    std::string scratch_a;
    std::string scratch_b;
    std::string result;
};

// The child's side: creates the layout, reports the paths through `path_file`, signals readiness.
RunLayout make_run(const std::string &parent, const std::string &path_file) {
    RunLayout r;
    std::string err;
    if (!scratch_dir_create(parent, r.scratch_dir, err)) _exit(90);
    r.scratch_a = r.scratch_dir + "/pread.bin";
    r.scratch_b = r.scratch_dir + "/mtlio.bin";
    const int fa = owned_create(r.scratch_a, 0600, err);
    const int fb = owned_create(r.scratch_b, 0600, err);
    if (fa < 0 || fb < 0) _exit(91);
    double seconds = 0;
    if (!write_scratch_data(fa, 1 << 20, 1, ScratchData::kFresh, seconds, err)) _exit(92);
    close(fa);
    close(fb);
    const int fr = reserve_result_file(parent + "/runs", "phase0-test", r.result, err);
    if (fr < 0) _exit(93);
    close(fr);
    write_file(path_file, r.scratch_dir + "\n" + r.scratch_a + "\n" + r.scratch_b + "\n" + r.result + "\n");
    return r;
}

RunLayout read_layout(const std::string &path_file) {
    RunLayout r;
    const std::string text = read_file(path_file);
    std::vector<std::string> lines;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) break;
        lines.push_back(text.substr(pos, nl - pos));
        pos = nl + 1;
    }
    if (lines.size() == 4) {
        r.scratch_dir = lines[0];
        r.scratch_a = lines[1];
        r.scratch_b = lines[2];
        r.result = lines[3];
    }
    return r;
}

void ready(int fd) {
    const char byte = 1;
    if (write(fd, &byte, 1) != 1) _exit(94);
}

// Files that were under `parent` before the run and must be there, unchanged, after it: a result
// of an earlier run, a tracked baseline, and scratch of some other run under the old fixed name.
struct Bystanders {
    std::string old_result;
    std::string tracked;
    std::string old_scratch;
    explicit Bystanders(const std::string &parent) {
        std::string err;
        mkdir_p(parent + "/runs", err);
        old_result = parent + "/runs/phase0-test.json";
        tracked = parent + "/phase0-m5pro-results.json";
        old_scratch = parent + "/stbl_phase0_pread.bin";
        write_file(old_result, "an earlier run\n");
        write_file(tracked, "the tracked baseline\n");
        write_file(old_scratch, "someone else's scratch\n");
    }
    bool untouched() const {
        return read_file(old_result) == "an earlier run\n" && read_file(tracked) == "the tracked baseline\n" &&
               read_file(old_scratch) == "someone else's scratch\n";
    }
};

// -----------------------------------------------------------------------------
// Budget
// -----------------------------------------------------------------------------

BudgetInput pro_input() {
    BudgetInput in;
    in.working_set_bytes = 40200896512ULL;  // docs/metal/phase0-m5pro-results.json
    in.max_buffer_bytes = 30150672384ULL;
    in.slot_bytes = kSlotBytes;
    in.total_experts = 10240;
    in.min_slots = 16;
    in.resident_bytes = 5 * kGiB;
    in.kv_state_bytes = 5 * kGiB / 2;
    in.staging_bytes = 2 * kGiB;
    return in;
}

void test_budget_pro() {
    const Budget b = compute_budget(pro_input());
    CHECK(b.ok);
    CHECK(b.reserved_bytes == 19 * kGiB / 2);
    CHECK(b.nominal_slots == 6857);  // the capacity Phase 3 was built on
    CHECK(b.buffer_slots == 6892);
    CHECK(b.usable_slots == 6857);
    CHECK(b.usable_bytes == 29996138496ULL);
    CHECK(std::string(b.limit) == "memory");
    CHECK(b.usable_pct > 66.9 && b.usable_pct < 67.0);
}

void test_budget_ultra() {
    // The device values of the runs in Discussion #22: 240 GiB working set, 180 GiB buffers.
    BudgetInput in = pro_input();
    in.working_set_bytes = 257698037760ULL;
    in.max_buffer_bytes = 193273528320ULL;
    const Budget b = compute_budget(in);
    CHECK(b.ok);
    CHECK(b.nominal_slots == 56576);  // what the first version reported as the cache, 552.5%
    CHECK(b.buffer_slots == 44181);
    CHECK(b.usable_slots == 10240);
    CHECK(std::string(b.limit) == "experts");
    CHECK(b.usable_pct == 100.0);
    CHECK(b.usable_bytes == 10240ULL * kSlotBytes);
}

void test_budget_constrained_pro() {
    // The Pro with 8 GiB kept free, as beside the other process of the pressure run.
    BudgetInput in = pro_input();
    in.headroom_bytes = 8 * kGiB;
    Budget b = compute_budget(in);
    CHECK(b.ok);
    CHECK(b.reserved_bytes == 35 * kGiB / 2);
    CHECK(b.nominal_slots == 4894);
    CHECK(b.usable_slots == 4894);
    CHECK(std::string(b.limit) == "memory");
    CHECK(b.usable_pct > 47.7 && b.usable_pct < 47.9);

    // Memory for more than one buffer can hold: the buffer bounds the cache.
    in = pro_input();
    in.max_buffer_bytes = 16 * kGiB;
    b = compute_budget(in);
    CHECK(b.ok);
    CHECK(b.nominal_slots == 6857);
    CHECK(b.buffer_slots == 3927);
    CHECK(b.usable_slots == 3927);
    CHECK(std::string(b.limit) == "max_buffer_length");

    // A tie names the model: every expert fits.
    in = pro_input();
    in.working_set_bytes = in.resident_bytes + in.kv_state_bytes + in.staging_bytes + 10240ULL * kSlotBytes;
    in.max_buffer_bytes = 10240ULL * kSlotBytes;
    b = compute_budget(in);
    CHECK(b.ok);
    CHECK(b.usable_slots == 10240);
    CHECK(std::string(b.limit) == "experts");
}

void test_budget_below_minimum() {
    // One slot short of the cache's minimum.
    BudgetInput in = pro_input();
    const uint64_t reserve = in.resident_bytes + in.kv_state_bytes + in.staging_bytes;
    in.working_set_bytes = reserve + 16 * kSlotBytes - 1;
    Budget b = compute_budget(in);
    CHECK(!b.ok);
    CHECK(b.usable_slots == 15);
    CHECK(b.error.find("15 slots fit") != std::string::npos);
    CHECK(b.error.find("at least 16") != std::string::npos);
    CHECK(b.error.find("limit: memory") != std::string::npos);

    // Exactly the minimum fits.
    in.working_set_bytes = reserve + 16 * kSlotBytes;
    b = compute_budget(in);
    CHECK(b.ok);
    CHECK(b.usable_slots == 16);

    // The reserve alone is more than the working set.
    in = pro_input();
    in.headroom_bytes = 64 * kGiB;
    b = compute_budget(in);
    CHECK(!b.ok);
    CHECK(b.memory_bytes == 0);
    CHECK(b.nominal_slots == 0);
    CHECK(b.error.find("0 slots fit") != std::string::npos);

    // The largest buffer is below the minimum.
    in = pro_input();
    in.max_buffer_bytes = 15 * kSlotBytes;
    b = compute_budget(in);
    CHECK(!b.ok);
    CHECK(b.error.find("limit: max_buffer_length") != std::string::npos);

    // A reserve that would overflow the sum.
    in = pro_input();
    in.headroom_bytes = UINT64_MAX - 5;
    b = compute_budget(in);
    CHECK(!b.ok);
    CHECK(b.reserved_bytes == UINT64_MAX);
}

void test_budget_missing_inputs() {
    BudgetInput in = pro_input();
    in.working_set_bytes = 0;  // the device suite did not run
    CHECK(!compute_budget(in).ok);
    CHECK(compute_budget(in).error.find("working set") != std::string::npos);
    in = pro_input();
    in.max_buffer_bytes = 0;
    CHECK(!compute_budget(in).ok);
    in = pro_input();
    in.slot_bytes = 0;
    CHECK(!compute_budget(in).ok);
    in = pro_input();
    in.total_experts = 0;
    CHECK(!compute_budget(in).ok);
}

// -----------------------------------------------------------------------------
// Result files
// -----------------------------------------------------------------------------

void test_result_names() {
    CHECK(slugify("Apple M5 Pro") == "apple-m5-pro");
    CHECK(slugify("  Apple  M5/Ultra (rev 2)  ") == "apple-m5-ultra-rev-2");
    CHECK(slugify("") == "unknown");
    CHECK(slugify("///") == "unknown");
    CHECK(utc_stamp(0) == "19700101T000000Z");
    CHECK(utc_stamp(1797588900) == "20261218T101500Z");
    CHECK(result_stem("Apple M5 Pro", 51539607552ULL, 0, 42) == "phase0-apple-m5-pro-48gb-19700101T000000Z-p42");
    CHECK(result_stem("Apple M5 Ultra", 274877906944ULL, 0, 7) == "phase0-apple-m5-ultra-256gb-19700101T000000Z-p7");
}

void test_two_runs_keep_both_results() {
    const std::string dir = fresh_dir("results");
    const Bystanders by(dir);
    // Two runs that end up with the same stem (the same second, a reused pid), and an earlier
    // result already under that very name.
    std::string first, second, err;
    const int f1 = reserve_result_file(dir + "/runs", "phase0-test", first, err);
    CHECK(f1 >= 0);
    CHECK(write_all(f1, "run one\n", err));
    close(f1);
    owned_release(first);
    const int f2 = reserve_result_file(dir + "/runs", "phase0-test", second, err);
    CHECK(f2 >= 0);
    CHECK(write_all(f2, "run two\n", err));
    close(f2);
    owned_release(second);

    CHECK(first == dir + "/runs/phase0-test-2.json");
    CHECK(second == dir + "/runs/phase0-test-3.json");
    CHECK(read_file(first) == "run one\n");
    CHECK(read_file(second) == "run two\n");
    CHECK(by.untouched());
    // Released results are no longer the run's to remove.
    owned_cleanup();
    CHECK(read_file(first) == "run one\n");
    CHECK(read_file(second) == "run two\n");
    CHECK(list_dir(dir + "/runs").size() == 3);
}

void test_existing_file_is_refused_and_kept() {
    const std::string dir = fresh_dir("refuse");
    const std::string path = dir + "/phase0-m5pro-results.json";
    write_file(path, "the tracked baseline\n");
    std::string err;
    const int fd = owned_create(path, 0644, err);
    CHECK(fd < 0);
    CHECK(errno == EEXIST);
    CHECK(err.find(path) != std::string::npos);
    // The refusal must not have registered the file: cleaning up leaves it.
    owned_remove(path);
    owned_cleanup();
    CHECK(read_file(path) == "the tracked baseline\n");

    // A directory that cannot be made is an error, not a fallback to somewhere else.
    std::string out;
    CHECK(reserve_result_file(path + "/sub", "x", out, err) < 0);
    CHECK(!err.empty());
}

// -----------------------------------------------------------------------------
// Cleanup when the run ends
// -----------------------------------------------------------------------------

void check_run_removed(const std::string &dir, const Bystanders &by, bool result_kept) {
    const RunLayout r = read_layout(dir + "/paths.txt");
    CHECK(!r.scratch_dir.empty());
    CHECK(!exists(r.scratch_a));
    CHECK(!exists(r.scratch_b));
    CHECK(!exists(r.scratch_dir));
    CHECK(exists(r.result) == result_kept);
    CHECK(by.untouched());
    CHECK(foreign_scratch(dir, "").size() == 1);  // the other run's file, nothing of this run
}

void test_cleanup_on_success() {
    const std::string dir = fresh_dir("success");
    const Bystanders by(dir);
    const ChildEnd end = run_child(
        [&](int fd) {
            const RunLayout r = make_run(dir, dir + "/paths.txt");
            ready(fd);
            // A finished run keeps its result and removes one scratch file itself.
            write_file(r.result, "{}\n");
            owned_release(r.result);
            owned_remove(r.scratch_b);
            exit(0);
        },
        nullptr);
    CHECK(end.exited && end.code == 0);
    check_run_removed(dir, by, true);
    CHECK(read_file(read_layout(dir + "/paths.txt").result) == "{}\n");
}

void test_cleanup_on_failure() {
    const std::string dir = fresh_dir("failure");
    const Bystanders by(dir);
    const ChildEnd end = run_child(
        [&](int fd) {
            make_run(dir, dir + "/paths.txt");
            ready(fd);
            fprintf(stderr, "(expected) FATAL: forced failure\n");
            exit(1);  // as every fatal path of the benchmark does
        },
        nullptr);
    CHECK(end.exited && end.code == 1);
    // The result was reserved but never written, so it goes too.
    check_run_removed(dir, by, false);
}

void test_safe_overwrite() {
    const std::string dir = fresh_dir("overwrite");
    const std::string path = dir + "/old.json", alias = dir + "/alias", sym = dir + "/link";
    std::string err;
    write_file(path, "previous");
    CHECK(link(path.c_str(), alias.c_str()) == 0);
    CHECK(symlink("old.json", sym.c_str()) == 0);
    for (const auto &input : {path, alias, sym}) {
        ResultFile result;
        CHECK(!result.reserve(path, true, input, err));
        CHECK(err.find("--io-file") != std::string::npos);
    }
    {
        ResultFile result;
        CHECK(!result.reserve(sym, true, "", err));
    }
    {
        ResultFile result;
        CHECK(result.reserve(path, true, "", err));
        CHECK(write_all(result.fd, "partial", err));
        CHECK(read_file(path) == "previous");
        // Force a write failure after a partial result has reached the staging file.
        CHECK(close(result.fd) == 0);
        result.fd = -1;
        CHECK(!result.finish("more", err));
        owned_cleanup();
        CHECK(!exists(result.staged) && read_file(path) == "previous");
    }
    {
        ResultFile result;
        CHECK(result.reserve(path, true, "", err));
        CHECK(result.finish("complete", err));
        owned_cleanup();
        CHECK(read_file(path) == "complete" && !exists(result.staged));
        CHECK(read_file(alias) == "previous");
    }
    {
        ResultFile result;
        CHECK(result.reserve(path, true, "", err));
        CHECK(rename(alias.c_str(), path.c_str()) == 0);
        CHECK(!result.finish("stale", err));
        owned_cleanup();
        CHECK(read_file(path) == "previous");
    }
}

void test_replaced_paths_survive_cleanup() {
    const std::string parent = fresh_dir("replacement");
    std::string dir, err;
    CHECK(scratch_dir_create(parent, dir, err));
    const std::string path = parent + "/reserved.json";
    const int fd = owned_create(path, 0644, err);
    CHECK(fd >= 0);
    close(fd);
    CHECK(rename(path.c_str(), (path + ".old").c_str()) == 0);
    write_file(path, "another run");
    CHECK(rename(dir.c_str(), (dir + ".old").c_str()) == 0);
    CHECK(mkdir(dir.c_str(), 0700) == 0);
    owned_cleanup();
    CHECK(read_file(path) == "another run");
    CHECK(exists(dir));
}

void test_cleanup_on_signal() {
    for (const int sig : {SIGINT, SIGTERM, SIGHUP}) {
        const std::string dir = fresh_dir("signal" + std::to_string(sig));
        const Bystanders by(dir);
        const ChildEnd end = run_child(
            [&](int fd) {
                const RunLayout r = make_run(dir, dir + "/paths.txt");
                // Interrupted in the middle of writing scratch data, as Ctrl-C during the SSD suite.
                const int wfd = open(r.scratch_b.c_str(), O_WRONLY);
                ready(fd);
                std::string err;
                double seconds = 0;
                for (;;) {
                    if (wfd < 0 || !write_scratch_data(wfd, 1 << 20, 2, ScratchData::kFresh, seconds, err)) _exit(95);
                    lseek(wfd, 0, SEEK_SET);
                }
            },
            [&](pid_t pid) { kill(pid, sig); });
        // The run dies of the signal itself, so a shell sees the usual status.
        CHECK(!end.exited && end.signal == sig);
        check_run_removed(dir, by, false);
    }
}

void test_ignored_signal_stays_ignored() {
    const std::string dir = fresh_dir("nohup");
    const Bystanders by(dir);
    const ChildEnd end = run_child(
        [&](int fd) {
            signal(SIGHUP, SIG_IGN);  // nohup
            const RunLayout r = make_run(dir, dir + "/paths.txt");
            ready(fd);
            // Give the parent's SIGHUP time to arrive; an ignored signal changes nothing.
            for (int i = 0; i < 20; ++i) usleep(10000);
            if (!exists(r.scratch_a)) _exit(96);
            exit(0);
        },
        [&](pid_t pid) { kill(pid, SIGHUP); });
    CHECK(end.exited && end.code == 0);
    check_run_removed(dir, by, false);
}

// A signal that lands while another thread is creating a file must still leave nothing: the
// handler waits for the file to be registered and to exist.
void test_signal_during_create() {
    const std::string dir = fresh_dir("race");
    int leaked = 0;
    for (int round = 0; round < 60; ++round) {
        const std::string parent = dir + "/r" + std::to_string(round);
        std::string err;
        mkdir_p(parent, err);
        const ChildEnd end = run_child(
            [&](int fd) {
                std::string scratch, e;
                if (!scratch_dir_create(parent, scratch, e)) _exit(90);
                std::thread creator([&]() {
                    for (uint64_t n = 0;; ++n) {
                        const std::string path = scratch + "/f" + std::to_string(n % 4);
                        const int cfd = owned_create(path, 0600, e);
                        if (cfd >= 0) close(cfd);
                        owned_remove(path);
                    }
                });
                ready(fd);
                for (;;) pause();
            },
            [&](pid_t pid) {
                usleep(static_cast<useconds_t>(200 + (round * 37) % 1500));
                kill(pid, SIGINT);
            });
        CHECK(!end.exited && end.signal == SIGINT);
        if (!list_dir(parent).empty()) ++leaked;
    }
    CHECK(leaked == 0);
}

void test_foreign_scratch() {
    const std::string dir = fresh_dir("foreign");
    write_file(dir + "/stbl_phase0_pread.bin", "old");
    write_file(dir + "/stbl_phase0_mtlio_ov.bin", "old");
    write_file(dir + "/unrelated.bin", "x");
    std::string err;
    mkdir_p(dir + "/stbl-phase0-OTHER1", err);
    mkdir_p(dir + "/stbl-phase0-MINE22", err);
    const std::vector<std::string> found = foreign_scratch(dir, dir + "/stbl-phase0-MINE22");
    CHECK(found.size() == 3);
    CHECK(found.size() == 3 && found[0] == dir + "/stbl-phase0-OTHER1");
    CHECK(found.size() == 3 && found[1] == dir + "/stbl_phase0_mtlio_ov.bin");
    CHECK(found.size() == 3 && found[2] == dir + "/stbl_phase0_pread.bin");
    CHECK(foreign_scratch(dir + "/missing", "").empty());
    // Listing is all it does.
    CHECK(list_dir(dir).size() == 5);
}

// -----------------------------------------------------------------------------
// Scratch sizes and data
// -----------------------------------------------------------------------------

void test_scratch_peak() {
    ScratchPlan p;
    CHECK(scratch_peak_bytes(p) == 0);  // device, memory, gemv: no file at all
    p.want_ssd = p.want_contention = p.mtlio = true;
    p.file_gb = 8;
    CHECK(scratch_peak_bytes(p) == 28 * kGiB);  // 8 + one 20 GiB MTLIO file at a time
    p.mtlio = false;
    CHECK(scratch_peak_bytes(p) == 8 * kGiB);
    p.mtlio = true;
    p.external_io_file = true;
    CHECK(scratch_peak_bytes(p) == 20 * kGiB);
    p.external_io_file = false;
    p.file_gb = 2;
    CHECK(scratch_peak_bytes(p) == 6 * kGiB);  // 2 + max(4, 4)
    p.file_gb = 5;
    CHECK(scratch_peak_bytes(p) == 15 * kGiB);  // 5 + max(5, 10)
    p.want_contention = false;
    CHECK(scratch_peak_bytes(p) == 10 * kGiB);
    p.want_ssd = false;
    p.want_contention = true;
    CHECK(scratch_peak_bytes(p) == 15 * kGiB);
    uint64_t free_bytes = 0;
    CHECK(free_bytes_at(g_tmp, free_bytes) && free_bytes > 0);
    CHECK(!free_bytes_at(g_tmp + "/missing", free_bytes));
}

void test_scratch_data() {
    const std::string dir = fresh_dir("data");
    const uint64_t chunk = kScratchChunkBytes;
    std::string err;
    double seconds = -1;

    // Fresh: three chunks, no 4 KiB block twice.
    const std::string fresh = dir + "/fresh.bin";
    int fd = owned_create(fresh, 0600, err);
    CHECK(fd >= 0);
    CHECK(write_scratch_data(fd, 3 * chunk, 0xf00dbabe12345678ULL, ScratchData::kFresh, seconds, err));
    close(fd);
    CHECK(seconds >= 0);
    std::string data = read_file(fresh);
    CHECK(data.size() == 3 * chunk);
    std::set<std::string> blocks;
    for (size_t off = 0; off + 4096 <= data.size(); off += 4096) blocks.insert(data.substr(off, 4096));
    CHECK(blocks.size() == data.size() / 4096);
    // The first chunk is what the first baseline wrote, so the start of the file did not change.
    SplitMix64 rng(0xf00dbabe12345678ULL);
    bool same_start = true;
    for (size_t i = 0; i < 1024; ++i) {
        uint64_t w = 0;
        memcpy(&w, data.data() + i * 8, 8);
        same_start = same_start && w == rng.next();
    }
    CHECK(same_start);

    // Repeat: the first baseline's file, every chunk the first one but for its first word.
    const std::string repeat = dir + "/repeat.bin";
    fd = owned_create(repeat, 0600, err);
    CHECK(fd >= 0);
    CHECK(write_scratch_data(fd, 3 * chunk, 0xf00dbabe12345678ULL, ScratchData::kRepeat, seconds, err));
    close(fd);
    const std::string rep = read_file(repeat);
    CHECK(rep.size() == 3 * chunk);
    CHECK(rep.compare(0, chunk, data, 0, chunk) == 0);
    CHECK(rep.compare(8, chunk - 8, rep, chunk + 8, chunk - 8) == 0);
    CHECK(rep.compare(8, chunk - 8, rep, 2 * chunk + 8, chunk - 8) == 0);
    uint64_t w0 = 0, w1 = 0, w2 = 0;
    memcpy(&w0, rep.data(), 8);
    memcpy(&w1, rep.data() + chunk, 8);
    memcpy(&w2, rep.data() + 2 * chunk, 8);
    CHECK(w1 == (w0 ^ chunk));
    CHECK(w2 == (w1 ^ (2 * chunk)));

    // A size that is not whole chunks is written to the byte.
    const std::string odd = dir + "/odd.bin";
    fd = owned_create(odd, 0600, err);
    CHECK(write_scratch_data(fd, chunk + 5, 1, ScratchData::kFresh, seconds, err));
    close(fd);
    CHECK(read_file(odd).size() == chunk + 5);

    // A descriptor that cannot be written fails with a message.
    fd = open(odd.c_str(), O_RDONLY);
    CHECK(!write_scratch_data(fd, chunk, 1, ScratchData::kFresh, seconds, err));
    CHECK(err.find("write of scratch data failed") != std::string::npos);
    close(fd);
    owned_cleanup();
    CHECK(list_dir(dir).empty());
}

void test_offsets() {
    const uint64_t file = 8 * kGiB;
    const std::vector<uint64_t> a = build_shuffled_offsets(0, file, kSlotBytes, 4096, 0x5eed);
    CHECK(a.size() == file / kSlotBytes);  // 1963 blocks: the slot is 4 KiB aligned already
    std::set<uint64_t> seen(a.begin(), a.end());
    CHECK(seen.size() == a.size());  // without replacement
    bool in_bounds = true, aligned = true;
    for (const uint64_t o : a) {
        in_bounds = in_bounds && o + kSlotBytes <= file;
        aligned = aligned && o % 4096 == 0;
    }
    CHECK(in_bounds && aligned);
    CHECK(count_overlapping_reads(a, kSlotBytes) == 0);
    CHECK(!std::is_sorted(a.begin(), a.end()));
    CHECK(a == build_shuffled_offsets(0, file, kSlotBytes, 4096, 0x5eed));  // seeded
    CHECK(a != build_shuffled_offsets(0, file, kSlotBytes, 4096, 0x5eee));

    // A slice in the middle of a file, and a block that needs rounding up.
    const std::vector<uint64_t> s = build_shuffled_offsets(3 * kGiB, kGiB, 5000, 4096, 1);
    CHECK(s.size() == kGiB / 8192);
    CHECK(*std::min_element(s.begin(), s.end()) == 3 * kGiB);
    CHECK(*std::max_element(s.begin(), s.end()) + 8192 == 4 * kGiB);
    CHECK(count_overlapping_reads(s, 5000) == 0);
    CHECK(build_shuffled_offsets(0, 4095, 4096, 4096, 1).empty());

    // The first baseline's draw: the 1 GiB pass at 4.17 MiB and QD 16 (seed 0x2000 + 16).
    const std::vector<uint64_t> r = build_random_offsets(file, kSlotBytes, 256, 0x2010);
    CHECK(r.size() == 256);
    in_bounds = aligned = true;
    for (const uint64_t o : r) {
        in_bounds = in_bounds && o + kSlotBytes <= file;
        aligned = aligned && o % 4096 == 0;
    }
    CHECK(in_bounds && aligned);
    CHECK(r == build_random_offsets(file, kSlotBytes, 256, 0x2010));
    // 256 reads of 4.17 MiB drawn freely from 8 GiB do overlap; the count is what the report states.
    CHECK(count_overlapping_reads(r, kSlotBytes) == 47);
    CHECK(count_overlapping_reads(build_random_offsets(kGiB, kSlotBytes, 256, 0x2010), kSlotBytes) == 234);

    CHECK(count_overlapping_reads({}, 4096) == 0);
    CHECK(count_overlapping_reads({0, 4096, 8192}, 4096) == 0);
    CHECK(count_overlapping_reads({8192, 0, 4096, 4096}, 4096) == 2);
    CHECK(count_overlapping_reads({0, 100, 200}, 4096) == 3);
}

void test_option_values() {
    uint64_t v = 1;
    CHECK(parse_gib("2.5", v) && v == 5 * kGiB / 2);
    CHECK(parse_gib("0", v) && v == 0);
    CHECK(parse_gib("8", v) && v == 8 * kGiB);
    CHECK(!parse_gib("", v));
    CHECK(!parse_gib("-1", v));
    CHECK(!parse_gib("2.5GiB", v));
    CHECK(!parse_gib("nan", v));
    CHECK(!parse_gib("inf", v));
    CHECK(!parse_gib("1e300", v));
    CHECK(parse_u64("0", v) && v == 0);
    CHECK(parse_u64("12345", v) && v == 12345);
    CHECK(parse_u64("0x5eed", v) && v == 0x5eed);
    CHECK(parse_u64("18446744073709551615", v) && v == UINT64_MAX);
    CHECK(parse_u64("010", v) && v == 10);  // decimal, not octal
    CHECK(!parse_u64("18446744073709551616", v));
    CHECK(!parse_u64("-1", v));
    CHECK(!parse_u64("+1", v));
    CHECK(!parse_u64("12x", v));
    CHECK(!parse_u64("", v));
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 3 || strcmp(argv[1], "--tmp") != 0) {
        fprintf(stderr, "usage: test_phase0_host --tmp DIR\n");
        return 2;
    }
    g_tmp = argv[2];
    const std::pair<const char *, void (*)()> tests[] = {
        // First, while this process has installed no handler yet: the child then installs its own
        // and has to notice the ignored signal.
        {"ignored_signal_stays_ignored", test_ignored_signal_stays_ignored},
        {"budget_pro", test_budget_pro},
        {"budget_ultra", test_budget_ultra},
        {"budget_constrained_pro", test_budget_constrained_pro},
        {"budget_below_minimum", test_budget_below_minimum},
        {"budget_missing_inputs", test_budget_missing_inputs},
        {"result_names", test_result_names},
        {"two_runs_keep_both_results", test_two_runs_keep_both_results},
        {"existing_file_is_refused_and_kept", test_existing_file_is_refused_and_kept},
        {"cleanup_on_success", test_cleanup_on_success},
        {"replaced_paths_survive_cleanup", test_replaced_paths_survive_cleanup},
        {"safe_overwrite", test_safe_overwrite},
        {"cleanup_on_failure", test_cleanup_on_failure},
        {"cleanup_on_signal", test_cleanup_on_signal},
        {"signal_during_create", test_signal_during_create},
        {"foreign_scratch", test_foreign_scratch},
        {"scratch_peak", test_scratch_peak},
        {"scratch_data", test_scratch_data},
        {"offsets", test_offsets},
        {"option_values", test_option_values},
    };
    for (const auto &t : tests) {
        const int before = g_failures;
        t.second();
        printf("%s %s\n", g_failures == before ? "PASS" : "FAIL", t.first);
    }
    printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
