// Holds memory, for the pressure run of the streaming replay (run_replay_pressure.py).
//
//   mem_hog --gib N [--seconds S] [--ready FILE]
//
// Maps N GiB (a fraction is fine), fills every byte with pseudo-random data so the system cannot
// compress the pages away, then writes one word to every page again and again so they stay in use.
// Once the memory is filled it writes FILE, one line of JSON with the byte count and the fill time.
// It ends on SIGTERM or SIGINT, or after S seconds (default 3600). Exit status: 0, or 2 on bad
// usage or when the memory cannot be mapped.

#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <string>
#include <thread>

namespace {

volatile sig_atomic_t g_stop = 0;

void on_signal(int) {
    g_stop = 1;
}

int usage() {
    fprintf(stderr, "usage: mem_hog --gib N [--seconds S] [--ready FILE]\n");
    return 2;
}

}  // namespace

int main(int argc, char **argv) {
    double gib = 0.0, seconds = 3600.0;
    std::string ready;
    for (int i = 1; i < argc; ++i) {
        const std::string opt = argv[i];
        if (i + 1 >= argc) return usage();
        const char *val = argv[++i];
        char *end = nullptr;
        if (opt == "--gib") gib = strtod(val, &end);
        else if (opt == "--seconds") seconds = strtod(val, &end);
        else if (opt == "--ready") ready = val;
        else return usage();
        if (end && (*end || end == val)) return usage();
    }
    if (!(gib > 0.0) || gib > 1024.0 || !(seconds > 0.0)) return usage();

    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    const uint64_t bytes = static_cast<uint64_t>(gib * 1024.0 * 1024.0 * 1024.0) / page * page;
    if (bytes == 0) return usage();
    void *map = mmap(nullptr, static_cast<size_t>(bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (map == MAP_FAILED) {
        fprintf(stderr, "mem_hog: cannot map %llu bytes: %s\n", static_cast<unsigned long long>(bytes), strerror(errno));
        return 2;
    }
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t *words = static_cast<uint64_t *>(map);
    uint64_t x = 0x9E3779B97F4A7C15ull;
    for (uint64_t i = 0; i < bytes / 8 && !g_stop; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        words[i] = x;
    }
    const double fill = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ready.empty() && !g_stop) {
        const std::string tmp = ready + ".tmp";
        FILE *f = fopen(tmp.c_str(), "w");
        const bool ok = f && fprintf(f, "{\"bytes\": %llu, \"fill_seconds\": %.3f}\n", static_cast<unsigned long long>(bytes), fill) > 0;
        if (!f || fclose(f) != 0 || !ok || rename(tmp.c_str(), ready.c_str()) != 0) {
            fprintf(stderr, "mem_hog: cannot write %s\n", ready.c_str());
            return 2;
        }
    }
    printf("mem_hog: holding %llu bytes (filled in %.2f s)\n", static_cast<unsigned long long>(bytes), fill);
    fflush(stdout);

    uint64_t pass = 0;
    while (!g_stop && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
        ++pass;
        for (uint64_t at = 0; at < bytes && !g_stop; at += page) words[at / 8] += pass;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    munmap(map, static_cast<size_t>(bytes));
    return 0;
}
