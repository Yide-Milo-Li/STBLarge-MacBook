// How macOS treats the memory of expert slots in Metal buffers.
//
//   probe_slot_memory KERNELS SLOT_MEMORY [--slots N]
//
// KERNELS is kernels.metal and SLOT_MEMORY slot_memory.metal. Needs no checkpoint and takes the
// measurement lock. --slots sets the size of the large buffer (1,024, 4.2 GiB).
//
// Three questions, for a cache that gets more slots while it runs and gives them back:
//   partial   Does a command buffer that uses a partly written buffer make the whole of it resident?
//             Does madvise take written pages back?
//   segments  What do allocation, first write, first use and release of 64 or 128 slots cost, and
//             when does the footprint fall?
//   stall     Does a steady stream of GPU batches slow down while another thread does all that?
//
// Every step prints its time and the memory right after it. The sums that the GPU computes are
// checked, so each batch did read what the step says.

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "metal/compute/benchmark_lock.h"
#include "metal/compute/dispatcher.h"
#include "metal/engine/memory_sample.h"

using namespace stbl::metal::compute;
using stbl::metal::engine::MemorySample;
using stbl::metal::engine::sample_memory;

namespace {

using Clock = std::chrono::steady_clock;
constexpr uint64_t kSlot = 4374528, kPage = 16384;  // an expert of Qwen4, a page of Apple silicon
constexpr uint32_t kGroups = 32, kThreads = 32, kParts = kGroups * kThreads;
constexpr uint32_t kPartWords = kSlot / 4 / kParts;
static_assert(uint64_t{kPartWords} * 4 * kParts == kSlot);
constexpr uint32_t kReaders = 8;  // as the expert cache
constexpr double kGiB = 1ull << 30;

void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}
#define REQUIRE(call) check(call, std::string(#call) + ": " + err.format())

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void line(const std::string &step, double ms) {
    MemorySample m;
    sample_memory(m);
    printf("%-58s %9.2f ms | footprint %7.3f resident %7.3f | free %7.3f file %7.3f compressed %6.3f GiB | compressions %llu pressure %u\n",
           step.c_str(), ms, m.footprint / kGiB, m.resident / kGiB, m.free / kGiB, m.file_backed / kGiB, m.compressed / kGiB,
           static_cast<unsigned long long>(m.compressions), m.pressure);
    fflush(stdout);
}

// Runs the step, then prints its time and the memory it left.
template <class F>
void timed(const std::string &step, F body) {
    const auto start = Clock::now();
    body();
    line(step, ms_since(start));
}

uint8_t *slot(const DeviceBuffer &b, uint32_t s) { return static_cast<uint8_t *>(b.contents()) + s * kSlot; }

void fill(const DeviceBuffer &b, uint32_t first, uint32_t count, uint32_t word) {
    for (uint32_t s = first; s < first + count; ++s) std::fill_n(reinterpret_cast<uint32_t *>(slot(b, s)), kSlot / 4, word);
}

// One write a page is enough to make it resident.
void touch(const DeviceBuffer &b) {
    auto *p = static_cast<volatile uint8_t *>(b.contents());
    for (uint64_t at = 0; at < b.bytes(); at += kPage) p[at] = 0;
}

struct Probe {
    std::unique_ptr<Dispatcher> d;
    DeviceBuffer sums;
    ComputeError err;

    DeviceBuffer buffer(uint32_t slots) {
        DeviceBuffer b;
        REQUIRE(d->alloc_shared(slots * kSlot, b, err));
        return b;
    }

    // One command buffer that reads `count` slots from `first` and expects `word` everywhere in them.
    GemvTiming read(const DeviceBuffer &b, uint32_t first, uint32_t count, uint32_t word) {
        CommandBatch batch;
        GemvTiming t;
        REQUIRE(d->begin_batch(batch, err));
        for (uint32_t i = 0; i < count; ++i) {
            const KernelBuffer args[] = {{&b, b.slice((first + i) * kSlot, kSlot), false},
                                         {&sums, sums.slice(i * kParts * 4ull, kParts * 4), true}};
            REQUIRE(d->encode_kernel(batch, "slot_memory", "slot_sum", args, 2, &kPartWords, sizeof kPartWords, {kGroups, kThreads}, err));
        }
        REQUIRE(d->commit(batch, err));
        REQUIRE(d->wait(batch, t, err));
        const auto *sum = static_cast<const uint32_t *>(sums.contents());
        for (uint32_t i = 0; i < count * kParts; ++i) check(sum[i] == word * kPartWords, "the GPU read other words than were written");
        return t;
    }

    void timed_read(const std::string &step, const DeviceBuffer &b, uint32_t first, uint32_t count, uint32_t word) {
        const auto start = Clock::now();
        const GemvTiming t = read(b, first, count, word);
        const double ms = ms_since(start);
        char text[96];
        snprintf(text, sizeof text, "%s (GPU %.2f ms)", step.c_str(), t.gpu_seconds * 1e3);
        line(text, ms);
    }
};

void partial(Probe &p, uint32_t slots) {
    printf("\npartial: one buffer of %u slots (%.2f GiB)\n", slots, slots * kSlot / kGiB);
    line("before", 0);
    DeviceBuffer b;
    timed("allocate", [&] { b = p.buffer(slots); });
    timed("CPU writes slots 0-63", [&] { fill(b, 0, 64, 1); });
    p.timed_read("GPU reads slot 0, the buffer's first use", b, 0, 1, 1);
    p.timed_read("GPU reads slots 0-63", b, 0, 64, 1);
    p.timed_read("GPU reads slots 0-63 again", b, 0, 64, 1);
    p.timed_read("GPU reads slot 1000, never written", b, std::min(slots - 1, 1000u), 1, 0);
    timed("CPU writes slots 64-127, after the use by the GPU", [&] { fill(b, 64, 64, 2); });
    p.timed_read("GPU reads slots 64-127", b, 64, 64, 2);
    // What a cache in one buffer would need to shrink: take the pages of slots back and use them again.
#ifdef __APPLE__
    constexpr int kAdvice[] = {MADV_FREE, MADV_FREE_REUSABLE};
    constexpr const char *kNames[] = {"MADV_FREE", "MADV_FREE_REUSABLE"};
#else
    constexpr int kAdvice[] = {MADV_DONTNEED};
    constexpr const char *kNames[] = {"MADV_DONTNEED"};
#endif
    for (size_t i = 0; i < std::size(kAdvice); ++i) {
        const uint32_t first = 64 * i;
        const std::string range = " of slots " + std::to_string(first) + "-" + std::to_string(first + 63);
        int code = 0;
        timed(kNames[i] + range, [&] {
            auto *from = slot(b, first), *to = slot(b, first + 64);
            from += (kPage - reinterpret_cast<uintptr_t>(from) % kPage) % kPage;
            to -= reinterpret_cast<uintptr_t>(to) % kPage;
            code = madvise(from, to - from, kAdvice[i]) ? errno : 0;
        });
        printf("  madvise said: %s\n", code ? strerror(code) : "done");
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        line("  0.2 s later", 0);
        timed("  CPU writes them again", [&] { fill(b, first, 64, 3); });
        p.timed_read("  GPU reads them", b, first, 64, 3);
    }
    timed("release", [&] { b = {}; });
    for (int ms : {10, 100, 500}) {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        line("  " + std::to_string(ms) + " ms later", 0);
    }
}

void segments(Probe &p, uint32_t slots) {
    constexpr uint32_t kCount = 4;
    printf("\nsegments: %u buffers of %u slots (%.1f MiB)\n", kCount, slots, slots * kSlot / 1048576.0);
    line("before", 0);
    std::vector<DeviceBuffer> all(kCount);
    for (uint32_t i = 0; i < kCount; ++i) {
        const std::string name = "segment " + std::to_string(i) + ": ";
        timed(name + "allocate", [&] { all[i] = p.buffer(slots); });
        if (i == 0) {
            p.timed_read(name + "GPU reads one slot, nothing written", all[i], 0, 1, 0);
        } else if (i == 1) {
            timed(name + "CPU writes one slot", [&] { fill(all[i], 0, 1, 7); });
            p.timed_read(name + "GPU reads it", all[i], 0, 1, 7);
        } else {
            timed(name + "CPU writes one byte a page", [&] { touch(all[i]); });
            p.timed_read(name + "GPU reads one slot, all pages there", all[i], 0, 1, 0);
        }
        p.timed_read(name + "GPU reads one slot again", all[i], 0, 1, i == 1 ? 7 : 0);
        timed(name + "CPU fills it", [&] { fill(all[i], 0, slots, 9); });
        p.timed_read(name + "GPU reads 64 slots", all[i], 0, 64, 9);
    }
    for (uint32_t i = 0; i < kCount; ++i) timed("segment " + std::to_string(i) + ": release", [&] { all[i] = {}; });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    line("  0.2 s later", 0);
}

// Uncached reads of whole slots by eight threads, as a miss does them, into pages that exist and that do not.
void reads(Probe &p) {
    constexpr uint32_t kSlots = 64;
    printf("\nreads: %u slots from an unlinked temporary file, uncached, %u threads\n", kSlots, kReaders);
    const char *dir = getenv("TMPDIR");
    std::string path = std::string(dir && *dir ? dir : "/tmp") + "/stbl-slot-memory.XXXXXX";
    const int fd = mkstemp(path.data());
    check(fd >= 0, "cannot create a temporary file in " + path);
    struct Closer { int fd; ~Closer() { close(fd); } } closer{fd};
    unlink(path.c_str());
#ifdef __APPLE__
    check(fcntl(fd, F_NOCACHE, 1) == 0 && fcntl(fd, F_RDAHEAD, 0) == 0, "cannot turn the file cache off");
#endif
    DeviceBuffer b = p.buffer(kSlots);
    fill(b, 0, kSlots, 5);
    for (uint32_t s = 0; s < kSlots; ++s) check(pwrite(fd, slot(b, s), kSlot, s * kSlot) == ssize_t(kSlot), "short write");
    check(fsync(fd) == 0, "fsync");
    const auto load = [&] {
        std::atomic<uint32_t> next{0};
        std::atomic<bool> ok{true};
        std::vector<std::thread> threads;
        for (uint32_t t = 0; t < kReaders; ++t)
            threads.emplace_back([&] {
                for (uint32_t s; (s = next++) < kSlots;)
                    if (pread(fd, slot(b, s), kSlot, s * kSlot) != ssize_t(kSlot)) ok = false;
            });
        for (auto &t : threads) t.join();
        check(ok, "short read");
    };
    timed("read into pages that exist", load);
    timed("read into them again", load);
    b = {};
    b = p.buffer(kSlots);
    timed("read into a new buffer", load);
    p.timed_read("GPU reads the slots", b, 0, kSlots, 5);
    b = {};
    b = p.buffer(kSlots);
    timed("one byte a page in a new buffer", [&] { touch(b); });
    timed("read into it", load);
    p.timed_read("GPU reads the slots", b, 0, kSlots, 5);
}

// Batches that read eight slots each, one after another, as a layer of a decode does. What a helper
// does meanwhile must not show in their slowest percent.
void stall(Probe &p) {
    printf("\nstall: batches of 8 slots, one after another\n");
    DeviceBuffer base = p.buffer(64);
    fill(base, 0, 64, 4);
    std::vector<DeviceBuffer> grown(4);
    std::vector<double> times;
    const auto stream = [&](const char *name, auto helper) {
        std::atomic<bool> done{false};
        std::string failure;
        double helper_ms = 0;
        times.clear();
        const auto start = Clock::now();
        std::thread other([&] {
            try {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                const auto began = Clock::now();
                helper();
                helper_ms = ms_since(began);
            } catch (const std::exception &e) { failure = e.what(); }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            done = true;
        });
        try {
            for (uint32_t i = 0; !done || ms_since(start) < 500; ++i) times.push_back(p.read(base, i % 8 * 8, 8, 4).wall_seconds * 1e3);
        } catch (...) {
            other.join();
            throw;
        }
        other.join();
        check(failure.empty(), failure);
        std::sort(times.begin(), times.end());
        printf("  %-44s helper %8.2f ms | batch median %.3f  99%% %.3f  slowest %.3f ms of %zu\n", name, helper_ms,
               times[times.size() / 2], times[times.size() * 99 / 100], times.back(), times.size());
        fflush(stdout);
    };
    Probe helper;  // its own error text, the same dispatcher
    stream("nothing else", [] {});
    stream("4 segments: allocate", [&] {
        for (auto &b : grown) check(p.d->alloc_shared(64 * kSlot, b, helper.err), helper.err.format());
    });
    stream("4 segments: one byte a page", [&] { for (auto &b : grown) touch(b); });
    const GemvTiming first = p.read(grown[0], 0, 8, 0);
    printf("  first batch on a new segment: %.3f ms, GPU %.3f ms\n", first.wall_seconds * 1e3, first.gpu_seconds * 1e3);
    stream("4 segments: release", [&] { for (auto &b : grown) b = {}; });
    stream("nothing else", [] {});
}

void sample_cost() {
    constexpr int kRounds = 1000;
    MemorySample m;
    double slowest = 0;
    const auto start = Clock::now();
    for (int i = 0; i < kRounds; ++i) {
        const auto one = Clock::now();
        sample_memory(m);
        slowest = std::max(slowest, ms_since(one));
    }
    printf("\nsample: %.2f us each, slowest %.2f us\n", ms_since(start) * 1e3 / kRounds, slowest * 1e3);
}

}  // namespace

int main(int argc, char **argv) try {
    check(argc >= 3, "usage: probe_slot_memory KERNELS SLOT_MEMORY [--slots N]");
    uint32_t slots = 1024;
    for (int i = 3; i < argc; ++i) {
        check(std::string(argv[i]) == "--slots" && i + 1 < argc, std::string("unknown argument ") + argv[i]);
        slots = static_cast<uint32_t>(std::stoul(argv[++i]));
    }
    check(slots >= 128 && slots <= 4096, "--slots takes 128 to 4096");
    MemorySample before;
#ifdef __APPLE__
    stbl::metal::BenchmarkLock lock;
    if (!lock.acquire()) return 75;
    check(sample_memory(before), "cannot read the memory counters");
    // The probe may itself show that the whole buffer becomes resident. That must not push others out.
    check(before.free >= slots * kSlot + (2ull << 30), "not enough free memory: " + std::to_string(before.free / kGiB) +
                                                           " GiB. Close something or pass a smaller --slots");
#endif
    const auto start = Clock::now();
    Probe p;
    ComputeError &err = p.err;
    REQUIRE(Dispatcher::create(argv[1], "", p.d, err));
    REQUIRE(p.d->load_library("slot_memory", argv[2], err));
    REQUIRE(p.d->alloc_shared(64ull * kParts * 4, p.sums, err));
    memset(p.sums.contents(), 0, p.sums.bytes());
    printf("device %s, largest buffer %.2f GiB, slot %llu bytes\n", p.d->device_caps().name.c_str(),
           p.d->device_caps().max_buffer_length_bytes / kGiB, static_cast<unsigned long long>(kSlot));
    partial(p, slots);
    segments(p, 64);
    segments(p, 128);
    reads(p);
    stall(p);
    sample_cost();
    MemorySample after;
    sample_memory(after);
    printf("compressions %llu swapouts %llu during %.1f s\nPASS slot memory probe\n",
           static_cast<unsigned long long>(after.compressions - before.compressions),
           static_cast<unsigned long long>(after.swapouts - before.swapouts), ms_since(start) / 1e3);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "FAILED %s\n", e.what());
    return 1;
}
