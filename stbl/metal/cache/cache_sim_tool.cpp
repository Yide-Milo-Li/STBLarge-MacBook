// cache_sim: replays a route trace through the expert cache simulator (cache_sim.h).
//
//   cache_sim run   --trace FILE --capacity N [--policy lru|tail|belady] [--prefetch MODE]
//                   [--warmup N] [--prefill skip|warm|count] [--limit N] [--slot-bytes N]
//                   [--tail T,TC,G,LT,LTC] [--keep-wrong] [--evict-guesses] [--json FILE]
//   cache_sim sweep --trace FILE [--capacities A,B,...] [--policies P,...] [--prefetch MODE,...]
//                   [--warmup N] [--prefill skip|warm|count] [--limit N] [--slot-bytes N]
//                   [--tail T,TC,G,LT,LTC] [--keep-wrong] [--evict-guesses] [--jobs N] [--json FILE]
//
// MODE is none, oracle, previous or lookahead:N. The sweep's defaults are the Phase 3 plan's
// matrix: capacities 4000 to 8000 with 6857, every policy, and none, oracle, previous and
// lookahead:8, :16 and :28 (the lookahead modes only when the trace holds L + 1 look-ahead scores).
// --tail sets the tail policy's tail, time constant, long-after, long tail and long time constant;
// by default they derive from the trace's shape as the CUDA engine derives them. --warmup
// defaults to 200 decode tokens, as the Phase 3 replay warms its cache. --keep-wrong leaves a wasted
// prefetch where it is in the LRU order, and --evict-guesses lets a prefetch round evict its own
// cached guesses, as the CUDA engine does.
//
// --prefill says what happens to the trace's prefill records, the prompt's positions. skip (the
// default) starts cold at the first decode record. warm replays them first, one position at a
// time as the Metal engine feeds a prompt, and counts none of them. count also counts them, with
// the warm-up taken from the trace's first record: `--prefill count --warmup 0` gives the lookups
// of a capture run of the Metal decoder from an empty cache. --limit replays only the trace's
// first N decode records, after all of its prefill records. --slot-bytes sets the bytes one read
// takes (default: a Qwen4-35B-A3B F11 slot), for a store of another format.
//
// Exit status: 0 done, 1 refused (the message names why), 2 bad usage.

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "cache_sim.h"
#include "draft_trace.h"
#include "route_trace.h"

using namespace stbl::metal::cache;

namespace {

constexpr uint64_t kDefaultWarmup = 200;

int usage(const std::string &why) {
    fprintf(stderr, "cache_sim: %s\n", why.c_str());
    fprintf(stderr,
            "usage:\n"
            "  cache_sim forwards --trace FILE --capacities A,B,... [--json FILE]\n"
            "  cache_sim drafts --trace FILE --capacity N [--json FILE]\n"
            "  cache_sim run   --trace FILE --capacity N [--policy lru|tail|belady] [--prefetch MODE]\n"
            "                  [--warmup N] [--prefill skip|warm|count] [--limit N] [--slot-bytes N]\n"
            "                  [--tail T,TC,G,LT,LTC] [--keep-wrong] [--evict-guesses] [--json FILE]\n"
            "  cache_sim sweep --trace FILE [--capacities A,B,...] [--policies P,...] [--prefetch MODE,...]\n"
            "                  [--warmup N] [--prefill skip|warm|count] [--limit N] [--slot-bytes N]\n"
            "                  [--tail T,TC,G,LT,LTC] [--keep-wrong] [--evict-guesses] [--jobs N] [--json FILE]\n"
            "  MODE: none, oracle, previous or lookahead:N\n");
    return 2;
}

int refuse(const char *command, const std::string &why) {
    fprintf(stderr, "cache_sim %s: %s\n", command, why.c_str());
    return 1;
}

bool parse_u64(const std::string &s, uint64_t &v) {
    if (s.empty() || s[0] < '0' || s[0] > '9') return false;
    errno = 0;
    char *end = nullptr;
    v = strtoull(s.c_str(), &end, 10);
    return errno == 0 && *end == '\0';
}

bool parse_u32(const std::string &s, uint32_t &v) {
    uint64_t w = 0;
    if (!parse_u64(s, w) || w > UINT32_MAX) return false;
    v = static_cast<uint32_t>(w);
    return true;
}

bool parse_double(const std::string &s, double &v) {
    if (s.empty()) return false;
    errno = 0;
    char *end = nullptr;
    v = strtod(s.c_str(), &end);
    return errno == 0 && *end == '\0';
}

std::vector<std::string> split(const std::string &s) {
    std::vector<std::string> out;
    size_t from = 0;
    for (;;) {
        const size_t comma = s.find(',', from);
        out.push_back(s.substr(from, comma == std::string::npos ? std::string::npos : comma - from));
        if (comma == std::string::npos) return out;
        from = comma + 1;
    }
}

// none, oracle, previous or lookahead:N.
bool parse_mode(const std::string &s, PrefetchMode &mode, uint32_t &n) {
    n = 0;
    if (s.rfind("lookahead:", 0) == 0) {
        mode = PrefetchMode::kLookahead;
        return parse_u32(s.substr(10), n) && n > 0;
    }
    return s != "lookahead" && parse_prefetch(s, mode);
}

bool parse_tail(const std::string &s, TailParams &p) {
    const std::vector<std::string> f = split(s);
    return f.size() == 5 && parse_u32(f[0], p.tail) && parse_double(f[1], p.time_constant) && parse_u32(f[2], p.long_after) &&
           parse_u32(f[3], p.long_tail) && parse_double(f[4], p.long_time_constant);
}

// --name value pairs and the flags given; false (with why) on a stray word, a missing value, a
// repeat or a name not allowed.
bool parse_options(int argc, char **argv, const std::vector<std::string> &allowed, const std::vector<std::string> &flags,
                   std::map<std::string, std::string> &out, std::string &why) {
    for (int i = 2; i < argc;) {
        const std::string name = argv[i];
        if (name.rfind("--", 0) != 0) {
            why = "unexpected argument " + name;
            return false;
        }
        bool known = false, flag = false;
        for (const auto &a : allowed) known = known || a == name.substr(2);
        for (const auto &a : flags) flag = flag || a == name.substr(2);
        if (!known && !flag) {
            why = "unknown option " + name;
            return false;
        }
        if (!flag && i + 1 >= argc) {
            why = name + " needs a value";
            return false;
        }
        if (!out.emplace(name.substr(2), flag ? "1" : argv[i + 1]).second) {
            why = name + " is given twice";
            return false;
        }
        i += flag ? 1 : 2;
    }
    return true;
}

bool write_text(const std::string &path, const std::string &text, std::string &error) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) {
        error = "cannot create " + path + ": " + strerror(errno);
        return false;
    }
    const bool ok = fwrite(text.data(), 1, text.size(), f) == text.size();
    if (fclose(f) != 0 || !ok) {
        error = "cannot write " + path;
        return false;
    }
    return true;
}

std::string mode_label(const SimConfig &c) {
    return c.prefetch == PrefetchMode::kLookahead ? "lookahead:" + std::to_string(c.prefetch_n) : prefetch_name(c.prefetch);
}

void print_header(const RouteTrace &t, const SimConfig &c) {
    const RouteTraceHeader &h = t.header;
    const unsigned long long prefill = t.prefill_records, decode = t.decode_records, warmup = c.warmup_tokens;
    printf("%s trace %s: layers %u, experts %u, top_k %u; ", h.synthetic() ? "synthetic" : "captured", h.workload.c_str(), h.layers,
           h.experts, h.top_k);
    if (c.prefill == PrefillMode::kCount)
        printf("%llu prefill and %llu decode records, the first %llu warm the cache\n", prefill, decode, warmup);
    else if (c.prefill == PrefillMode::kWarm)
        printf("%llu decode records, the %llu prefill records and the first %llu warm the cache\n", decode, prefill, warmup);
    else
        printf("%llu decode records, the first %llu warm the cache\n", decode, warmup);
    printf("%-7s %-13s %8s %7s %8s %10s %10s %10s %9s\n", "policy", "prefetch", "capacity", "hit%", "covered%", "SSD MB/tok",
           "demand MB", "wasted MB", "stalls/tok");
}

void print_row(const SimResult &r) {
    const SimConfig &c = r.config;
    printf("%-7s %-13s %8u %7.2f %8.2f %10.1f %10.1f %10.1f %9.2f\n", policy_name(c.policy), mode_label(c).c_str(), c.capacity,
           100 * r.hit_rate(), 100 * r.covered_rate(), r.per_token(r.ssd_reads() * c.slot_bytes) / 1e6,
           r.per_token(r.demand_misses * c.slot_bytes) / 1e6, r.per_token(r.wasted_prefetches * c.slot_bytes) / 1e6,
           r.per_token(r.stalled_layers));
}

// The options run and sweep share, parsed before the trace is read: the tail parameters left
// unset derive from its shape afterwards (read_common). `limit` is --limit, 0 without one.
bool parse_common(std::map<std::string, std::string> &o, SimConfig &base, uint64_t &limit, std::string &why) {
    base.demote_wrong = !o.count("keep-wrong");
    base.hold_guesses = !o.count("evict-guesses");
    base.warmup_tokens = kDefaultWarmup;
    if (o.count("warmup") && !parse_u64(o["warmup"], base.warmup_tokens)) return why = "--warmup takes a whole number", false;
    if (o.count("tail") && !parse_tail(o["tail"], base.tail)) return why = "--tail takes T,TC,G,LT,LTC", false;
    if (o.count("prefill") && !parse_prefill(o["prefill"], base.prefill)) return why = "--prefill takes skip, warm or count", false;
    if (o.count("slot-bytes") && (!parse_u64(o["slot-bytes"], base.slot_bytes) || base.slot_bytes == 0))
        return why = "--slot-bytes takes a whole number above 0", false;
    limit = 0;
    if (o.count("limit") && (!parse_u64(o["limit"], limit) || limit == 0)) return why = "--limit takes a whole number above 0", false;
    return true;
}

// Reads the trace, cuts it to its first `limit` decode records (0: all of them) and derives what
// depends on its shape.
bool read_common(std::map<std::string, std::string> &o, uint64_t limit, RouteTrace &t, SimConfig &base, std::string &error) {
    if (!read_route_trace(o["trace"], t, error)) return false;
    if (limit > t.decode_records) {
        error = "--limit " + std::to_string(limit) + " is above the trace's " + std::to_string(t.decode_records) + " decode records";
        return false;
    }
    if (limit) t = trace_head(t, limit);
    if (!o.count("tail")) base.tail = derive_tail_params(t.header.layers, t.header.experts);
    return true;
}

int run_one(int argc, char **argv) {
    std::map<std::string, std::string> o;
    std::string why;
    if (!parse_options(argc, argv, {"trace", "capacity", "policy", "prefetch", "warmup", "prefill", "limit", "slot-bytes", "tail", "json"},
                       {"keep-wrong", "evict-guesses"}, o, why))
        return usage(why);
    if (o["trace"].empty()) return usage("run needs --trace");
    if (o["capacity"].empty()) return usage("run needs --capacity");
    SimConfig c;
    if (!parse_u32(o["capacity"], c.capacity)) return usage("--capacity takes a whole number");
    if (o.count("policy") && !parse_policy(o["policy"], c.policy)) return usage("--policy takes lru, tail or belady");
    if (o.count("prefetch") && !parse_mode(o["prefetch"], c.prefetch, c.prefetch_n))
        return usage("--prefetch takes none, oracle, previous or lookahead:N");
    uint64_t limit = 0;
    if (!parse_common(o, c, limit, why)) return usage(why);
    RouteTrace t;
    std::string error;
    if (!read_common(o, limit, t, c, error)) return refuse("run", error);
    SimResult r;
    if (!simulate(t, c, r, error)) return refuse("run", error);
    if (o.count("json") && !write_text(o["json"], sim_report_json(t, {r}), error)) return refuse("run", error);
    print_header(t, c);
    print_row(r);
    return 0;
}

int run_drafts(int argc, char **argv) {
    std::map<std::string, std::string> o;
    std::string why;
    uint32_t cap;
    if (!parse_options(argc, argv, {"trace", "capacity", "json"}, {}, o, why)) return usage(why);
    if (o["trace"].empty() || !parse_u32(o["capacity"], cap) || !cap) return usage("drafts needs --trace and --capacity");
    std::ifstream in(o["trace"]);
    DraftReplay replay(cap);
    try {
        replay.read(in);
    } catch (const std::exception &e) {
        return refuse("drafts", e.what());
    }
    std::ostringstream report;
    report << "{\"capacity\":" << cap << ",\"main_hits\":" << replay.main.hits << ",\"main_misses\":" << replay.main.misses
           << ",\"draft_hits\":" << replay.mtp.hits << ",\"draft_misses\":" << replay.mtp.misses << "}\n";
    if (o.count("json")) {
        if (!write_text(o["json"], report.str(), why)) return refuse("drafts", why);
    } else printf("%s", report.str().c_str());
    return 0;
}

int run_forwards(int argc, char **argv) {
    std::map<std::string, std::string> o;
    std::string why;
    if (!parse_options(argc, argv, {"trace", "capacities", "json"}, {}, o, why)) return usage(why);
    if (o["trace"].empty() || o["capacities"].empty()) return usage("forwards needs --trace and --capacities");
    RouteTrace t;
    if (!read_route_trace(o["trace"], t, why)) return refuse("forwards", why);
    std::ostringstream report;
    report << "{\"synthetic\":" << (t.header.synthetic() ? "true" : "false")
           << ",\"layers\":" << t.header.layers << ",\"decode\":" << t.decode_records
           << ",\"prefill\":" << t.prefill_records << ",\"runs\":[";
    bool first = true;
    for (const auto &s : split(o["capacities"])) {
        uint32_t cap;
        if (!parse_u32(s, cap)) return usage("bad capacity");
        for (uint32_t width = 1; width <= 8; ++width) {
            ForwardStats r;
            if (!simulate_forwards(t, width, cap, r, why)) return refuse("forwards", why);
            report << (first ? "" : ",") << "\n{\"capacity\":" << cap << ",\"width\":" << width
                   << ",\"windows\":" << r.windows << ",\"pairs\":" << r.pairs << ",\"unique\":" << r.unique
                   << ",\"peak\":" << r.peak << ",\"misses\":" << r.misses << "}";
            first = false;
        }
    }
    report << "]}\n";
    if (o.count("json")) {
        if (!write_text(o["json"], report.str(), why)) return refuse("forwards", why);
    } else printf("%s", report.str().c_str());
    return 0;
}

int run_sweep(int argc, char **argv) {
    std::map<std::string, std::string> o;
    std::string why;
    if (!parse_options(argc, argv,
                       {"trace", "capacities", "policies", "prefetch", "warmup", "prefill", "limit", "slot-bytes", "tail", "jobs", "json"},
                       {"keep-wrong", "evict-guesses"}, o, why))
        return usage(why);
    if (o["trace"].empty()) return usage("sweep needs --trace");
    SimConfig base;
    uint64_t limit = 0;
    if (!parse_common(o, base, limit, why)) return usage(why);

    std::vector<uint32_t> capacities = {4000, 4500, 5000, 5500, 6000, 6500, 6857, 7000, 7500, 8000};
    if (o.count("capacities")) {
        capacities.clear();
        for (const std::string &s : split(o["capacities"])) {
            uint32_t v = 0;
            if (!parse_u32(s, v)) return usage("--capacities takes whole numbers separated by commas");
            capacities.push_back(v);
        }
    }
    std::vector<Policy> policies = {Policy::kLru, Policy::kTail, Policy::kBelady};
    if (o.count("policies")) {
        policies.clear();
        for (const std::string &s : split(o["policies"])) {
            Policy p;
            if (!parse_policy(s, p)) return usage("--policies takes lru, tail and belady");
            policies.push_back(p);
        }
    }
    std::vector<std::pair<PrefetchMode, uint32_t>> modes;
    if (o.count("prefetch")) {
        for (const std::string &s : split(o["prefetch"])) {
            PrefetchMode m;
            uint32_t n = 0;
            if (!parse_mode(s, m, n)) return usage("--prefetch takes none, oracle, previous and lookahead:N");
            modes.emplace_back(m, n);
        }
    }
    uint32_t jobs = std::thread::hardware_concurrency();
    if (o.count("jobs") && (!parse_u32(o["jobs"], jobs) || jobs == 0)) return usage("--jobs takes a whole number above 0");
    if (jobs == 0) jobs = 1;

    RouteTrace t;
    std::string error;
    if (!read_common(o, limit, t, base, error)) return refuse("sweep", error);
    if (!o.count("prefetch")) {
        modes = {{PrefetchMode::kNone, 0}, {PrefetchMode::kOracle, 0}, {PrefetchMode::kPrevious, 0}};
        if (t.header.has_lookahead(1))
            for (uint32_t n : {8u, 16u, 28u}) modes.emplace_back(PrefetchMode::kLookahead, n);
        else
            printf("the trace holds no look-ahead scores: the lookahead modes are left out\n");
    }

    std::vector<SimConfig> configs;
    for (Policy p : policies)
        for (const auto &m : modes)
            for (uint32_t cap : capacities) {
                SimConfig c = base;
                c.policy = p;
                c.prefetch = m.first;
                c.prefetch_n = m.second;
                c.capacity = cap;
                configs.push_back(c);
            }
    // Each run is independent and reads the trace only; the results keep the configs' order.
    std::vector<SimResult> results(configs.size());
    std::vector<std::string> errors(configs.size());
    std::vector<char> ok(configs.size(), 0);
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (size_t w = 0; w < std::min<size_t>(jobs, configs.size()); ++w)
        pool.emplace_back([&] {
            for (size_t i; (i = next.fetch_add(1)) < configs.size();) ok[i] = simulate(t, configs[i], results[i], errors[i]);
        });
    for (std::thread &th : pool) th.join();
    for (size_t i = 0; i < configs.size(); ++i)
        if (!ok[i])
            return refuse("sweep", std::string(policy_name(configs[i].policy)) + " " + mode_label(configs[i]) + " at capacity " +
                                       std::to_string(configs[i].capacity) + ": " + errors[i]);
    if (o.count("json") && !write_text(o["json"], sim_report_json(t, results), error)) return refuse("sweep", error);
    print_header(t, base);
    for (const SimResult &r : results) print_row(r);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) return usage("no command");
    const std::string command = argv[1];
    if (command == "run") return run_one(argc, argv);
    if (command == "forwards") return run_forwards(argc, argv);
    if (command == "drafts") return run_drafts(argc, argv);
    if (command == "sweep") return run_sweep(argc, argv);
    return usage("unknown command " + command);
}
