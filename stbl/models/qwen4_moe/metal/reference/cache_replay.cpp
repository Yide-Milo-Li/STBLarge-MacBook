// Offline Qwen4 replay. Only the ranked routes cross over from a capture.
// A run starts with an empty cache and ends after two consecutive decode windows.
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "core/crc32c.h"
#include "metal/cache/cache_sim.h"
#include "models/qwen4_moe/metal/reference/prefill.h"

namespace {

using namespace stbl::models::qwen4_moe::metal;
using stbl::metal::cache::RouteTrace;
namespace pf = reference::prefill;

struct Options {
    std::string trace, json, pipeline = "both";
    std::vector<uint32_t> capacities{4096, 4608, 5120}, spans{776, 1080};
    uint32_t first = 128, steady = 128, pool = UINT32_MAX, pinned_routes = 2;
    uint32_t slot_bytes = stbl::metal::cache::kSlotBytes;
};

uint32_t positive(const std::string &text) {
    uint32_t n = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || !n)
        throw std::invalid_argument("expected a positive uint32, got '" + text + "'");
    return n;
}

std::vector<uint32_t> numbers(const std::string &text) {
    std::vector<uint32_t> values;
    size_t start = 0;
    for (;;) {
        const size_t comma = text.find(',', start);
        const auto n = positive(text.substr(start, comma - start));
        if (std::find(values.begin(), values.end(), n) != values.end())
            throw std::invalid_argument("repeated value in " + text);
        values.push_back(n);
        if (comma == std::string::npos) return values;
        start = comma + 1;
    }
}

Options parse(int argc, char **argv) {
    Options o;
    std::set<std::string> seen;
    for (int i = 1; i < argc; i += 2) {
        const std::string name = argv[i];
        if (!seen.insert(name).second) throw std::invalid_argument("repeated " + name);
        if (i + 1 == argc || !*argv[i + 1] || std::string(argv[i + 1]).rfind("--", 0) == 0)
            throw std::invalid_argument("missing value for " + name);
        const std::string value = argv[i + 1];
        if (name == "--trace") o.trace = value;
        else if (name == "--json") o.json = value;
        else if (name == "--capacities") o.capacities = numbers(value);
        else if (name == "--spans") o.spans = numbers(value);
        else if (name == "--pool") o.pool = positive(value);
        else if (name == "--pinned-routes") o.pinned_routes = positive(value);
        else if (name == "--first") o.first = positive(value);
        else if (name == "--steady") o.steady = positive(value);
        else if (name == "--slot-bytes") o.slot_bytes = positive(value);
        else if (name == "--pipeline") o.pipeline = value;
        else throw std::invalid_argument("unknown option " + name);
    }
    if (o.trace.empty()) throw std::invalid_argument("missing --trace");
    std::error_code ec;
    if (!o.json.empty() && std::filesystem::equivalent(o.trace, o.json, ec))
        throw std::invalid_argument("--json would overwrite --trace");
    if (o.pipeline != "on" && o.pipeline != "off" && o.pipeline != "both")
        throw std::invalid_argument("--pipeline takes off, on or both");
    return o;
}

struct Counts {
    uint64_t lookups = 0, misses = 0;
};

struct Window {
    uint64_t start, tokens, spans = 0, leases = 0, ahead_leases = 0, evictions = 0;
    size_t peak_pinned = 0, peak_union = 0;
    std::vector<Counts> layers;

    Window(uint64_t start, uint32_t tokens, size_t n) : start(start), tokens(tokens), layers(n) {}

    void write(std::ostream &out, uint32_t top_k, uint32_t slot_bytes) const {
        Counts total;
        for (const auto &l : layers) {
            total.lookups += l.lookups;
            total.misses += l.misses;
        }
        if (total.misses > UINT64_MAX / slot_bytes) throw std::overflow_error("read_bytes overflow");
        out << R"({"start":)" << start << R"(,"tokens":)" << tokens << R"(,"spans":)" << spans
            << R"(,"pairs":)" << tokens * layers.size() * top_k
            << R"(,"leases":)" << leases << R"(,"ahead_leases":)" << ahead_leases
            << R"(,"peak_pinned":)" << peak_pinned << R"(,"peak_union":)" << peak_union
            << R"(,"lookups":)" << total.lookups << R"(,"hits":)" << total.lookups - total.misses
            << R"(,"misses":)" << total.misses << R"(,"evictions":)" << evictions
            << R"(,"read_bytes":)" << total.misses * slot_bytes << R"(,"layers":[)";
        for (size_t i = 0; i < layers.size(); ++i)
            out << (i ? "," : "") << R"({"lookups":)" << layers[i].lookups << R"(,"misses":)" << layers[i].misses << '}';
        out << "]}";
    }
};

struct Access {
    uint32_t key;
    uint64_t weight = 0, last = 0;
};

// Released keys alone are eligible victims. Ordering by acquisition time
// gives LRU, even when a lease is released after its successor was acquired.
class Cache {
    struct Entry {
        bool resident = false;
        uint64_t score = 0, time = 0;
    };
    using Priority = std::tuple<uint64_t, uint64_t, uint32_t>;
    std::vector<Entry> entries;
    std::set<Priority> free_to_evict;
    uint32_t capacity, size = 0;
    uint64_t clock = 0;

    Priority priority(uint32_t key) const { return {entries[key].score, entries[key].time, key}; }

    void acquire(const Access *batch, size_t n, Counts &counts, Window &w) {
        // ExpertCache protects every hit before the first miss, including
        // a hit at a later rank of a chunked forward or decode step.
        for (size_t i = 0; i < n; ++i) {
            const auto key = batch[i].key;
            if (has(key) && !free_to_evict.erase(priority(key))) throw std::logic_error("overlapping leases");
        }
        for (size_t i = 0; i < n; ++i) {
            const auto &use = batch[i];
            auto &e = entries[use.key];
            if (!e.resident) {
                if (size == capacity) {
                    if (free_to_evict.empty()) throw std::logic_error("no evictable slot");
                    entries[std::get<2>(*free_to_evict.begin())].resident = false;
                    free_to_evict.erase(free_to_evict.begin());
                    ++w.evictions;
                } else ++size;
                ++counts.misses;
                e.resident = true;
            }
            // Prompt frequencies survive eviction. A zero timestamp requests
            // physical acquisition order, including every decode access.
            e.score = use.last ? e.score + use.weight : 0;
            e.time = use.last ? use.last : ++clock;
        }
        counts.lookups += n;
        ++w.leases;
        w.peak_pinned = std::max(w.peak_pinned, size - free_to_evict.size());
    }

public:
    Cache(uint32_t capacity, size_t keys) : entries(keys), capacity(capacity) {}
    bool has(uint32_t key) const { return entries[key].resident; }

    void layer(const std::vector<Access> &keys, size_t width, bool pipeline, uint32_t layer, Window &w) {
        w.peak_union = std::max(w.peak_union, keys.size());
        // The previous lease can end only after the next one is in hand.
        // The last acquisition drains both, so no pin crosses a layer.
        size_t held = 0;
        for (size_t i = 0; i < keys.size(); i += width) {
            const auto n = std::min(width, keys.size() - i);
            acquire(keys.data() + i, n, w.layers[layer], w);
            if (i > held) ++w.ahead_leases;
            const bool ahead = pipeline && i + n < keys.size();
            const size_t release_end = ahead ? i : i + n;
            while (held < release_end) free_to_evict.insert(priority(keys[held++].key));
        }
    }

    // Preserve the prompt eviction order as decode's initial LRU stack.
    // No expert is reloaded or given a persistent frequency bonus.
    void start_decode(std::ostream &out, const ModelShape &s) {
        if (size != free_to_evict.size()) throw std::logic_error("lease left pinned");
        std::vector<uint32_t> residents(s.qsa.size());
        out << R"(,"resident_lru":[)";
        clock = 0;
        std::set<Priority> lru;
        for (const auto &item : free_to_evict) {
            const auto key = std::get<2>(item);
            ++residents[key / s.experts];
            out << (clock ? "," : "") << key;
            entries[key] = {true, 0, ++clock};
            lru.insert(lru.end(), priority(key));
        }
        free_to_evict.swap(lru);
        out << R"(],"resident_by_layer":[)";
        for (size_t i = 0; i < residents.size(); ++i) out << (i ? "," : "") << residents[i];
        out << ']';
    }
};

enum class Retention { Lru, Recency, Frequency, Tail };
constexpr const char *names[] = {"lru", "recency", "frequency", "tail"};

// The schedule's slot table is scratch, as in LayerPrefill::experts.
// Only initial membership and the ordered groups cross the cache boundary.
void schedule(const ModelShape &s, const Cache &cache, uint32_t layer, uint64_t start,
              const std::vector<RouteSelection> &rows, size_t batch, Retention policy,
              std::vector<Access> &keys) {
    const auto base = layer * s.experts;
    std::vector<reference::PrefillSlot> slots(s.experts);
    for (uint32_t e = 0; e < s.experts; ++e) {
        slots[e].key = {0, layer, e};
        slots[e].last_use = cache.has(base + e);
    }
    pf::schedule(s, layer, 1, rows, slots, batch, [&](const pf::Group *groups, size_t count, const pf::Pair *pairs) {
        for (size_t i = 0; i < count; ++i) {
            const auto &g = groups[i];
            Access a{base + g.id};
            if (policy != Retention::Lru) {
                const auto last = pairs[g.begin + g.count - 1];
                a.last = ((start + last.column) * s.qsa.size() + layer) * s.top_k + last.rank + 1;
                if (policy == Retention::Frequency) a.weight = g.count;
                if (policy == Retention::Tail)
                    for (size_t j = 0; j < g.count; ++j) a.weight += start + pairs[g.begin + j].column + 1;
            }
            keys.push_back(a);
        }
    });
}

void replay(const RouteTrace &t, const ModelShape &s, Cache &cache, Window &w, uint32_t span,
            uint32_t width, bool pipeline = false, Retention policy = Retention::Lru) {
    std::vector<RouteSelection> rows;
    std::vector<Access> keys;
    for (uint64_t start = w.start; start < w.start + w.tokens; start += span) {
        ++w.spans;
        rows.resize(std::min<uint64_t>(span, w.start + w.tokens - start));
        for (uint32_t layer = 0; layer < s.qsa.size(); ++layer) {
            for (size_t j = 0; j < rows.size(); ++j) {
                rows[j].top_k = s.top_k;
                std::copy_n(t.route(start + j, layer), s.top_k, rows[j].expert_ids);
            }
            keys.clear();
            // A short final span still follows the layer pass. Only a
            // control or decode window uses first occurrence order.
            if (span > kForwardWidth) {
                schedule(s, cache, layer, start, rows, pipeline ? s.experts : width, policy, keys);
            } else if (rows.size() == 1) {
                for (uint32_t rank = 0; rank < s.top_k; ++rank)
                    keys.push_back({layer * s.experts + rows[0].expert_ids[rank]});
            } else {
                for (const auto &g : forward_routes(rows.data(), rows.size()))
                    keys.push_back({layer * s.experts + g.id});
            }
            cache.layer(keys, width, pipeline, layer, w);
        }
    }
}

void report(std::ostream &out, const RouteTrace &t, const Options &o) {
    const auto &h = t.header;
    if (h.first_position || t.prefill_records <= kForwardWidth || t.prefill_records > (1u << 30))
        throw std::runtime_error("need a complete prompt from position zero, 9..2^30 records");
    if (t.decode_records < uint64_t{o.first} + o.steady)
        throw std::runtime_error("insufficient decode records for --first and --steady");
    if (h.top_k > kMaxRoutedExperts || h.experts > kMaxRouterExperts)
        throw std::runtime_error("shape exceeds Qwen4 router limits");
    for (uint64_t i = t.prefill_records; i < t.token_fed.size(); ++i)
        if (t.token_chosen[i - 1] < 0 || t.token_fed[i] != t.token_chosen[i - 1])
            throw std::runtime_error("ambiguous decode token chain at record " + std::to_string(i));
    ModelShape s;
    s.experts = h.experts;
    s.top_k = h.top_k;
    s.qsa.resize(h.layers);
    const uint32_t prompt = t.prefill_records;
    const uint32_t pool = std::min(o.pool, s.experts);
    const uint32_t limit = std::min(s.experts, kForwardWidth * s.top_k);
    for (auto c : o.capacities)
        if (c < uint64_t{limit} * o.pinned_routes || c > h.layers * h.experts)
            throw std::runtime_error("capacity must cover reserved route sets and fit the main expert catalog");
    for (auto span : o.spans)
        if (span <= kForwardWidth || (span < prompt && span % kForwardWidth))
            throw std::runtime_error("span must exceed eight and a split span must be a multiple of eight");

    out << std::boolalpha << R"({"schema":"qwen4-cache-replay","version":1,"trace":{"version":)" << t.version()
        << R"(,"synthetic":)" << h.synthetic() << R"(,"layers":)" << h.layers << R"(,"experts":)" << s.experts
        << R"(,"top_k":)" << s.top_k << R"(,"prefill_records":)" << prompt << R"(,"decode_records":)" << t.decode_records
        << R"(,"lookahead1":)" << h.has_lookahead(1) << R"(,"lookahead2":)" << h.has_lookahead(2)
        << R"(,"ids_crc32c":)" << stblcrc::crc32c(0, t.ids.data(), t.ids.size() * sizeof(uint16_t))
        << R"(},"assumptions":{"cold_start":true,"mtp":false,"prefetch":"none","lookahead":"ignored",)"
        << R"("capture_settings_verified":false,"decode":"single_step_lru"},"slot_bytes":)" << o.slot_bytes
        << R"(,"pinned_routes":)" << o.pinned_routes << R"(,"pool":)" << pool << R"(,"acquire_limit":)" << limit
        << R"(,"unused_decode_records":)" << t.decode_records - o.first - o.steady << R"(,"runs":[)";
    bool comma = false;
    for (auto capacity : o.capacities) {
        const auto run = [&](const char *mode, uint32_t span, bool requested, Retention policy) {
            const bool pipeline = requested && pool >= 2 && o.pinned_routes >= 2;
            const uint32_t width = span > kForwardWidth ? std::min(limit, pipeline ? pool / 2 : pool) : limit;
            Cache cache(capacity, h.layers * s.experts);
            Window prefill(0, span ? prompt : 0, h.layers);
            Window first(prompt, o.first, h.layers), steady(uint64_t{prompt} + o.first, o.steady, h.layers);
            if (span) replay(t, s, cache, prefill, span, width, pipeline, policy);
            out << (comma ? ",\n" : "\n") << R"({"mode":")" << mode << R"(","retention":")"
                << names[static_cast<int>(policy)] << R"(","capacity":)" << capacity << R"(,"span_cap":)" << span
                << R"(,"span_capacity":)" << std::min(span, prompt) << R"(,"lease_width":)" << width
                << R"(,"pipeline_requested":)" << requested << R"(,"pipeline":)" << pipeline << R"(,"prefill":)";
            comma = true;
            prefill.write(out, s.top_k, o.slot_bytes);
            cache.start_decode(out, s);
            replay(t, s, cache, first, 1, limit);
            replay(t, s, cache, steady, 1, limit);
            out << R"(,"first_decode":)";
            first.write(out, s.top_k, o.slot_bytes);
            out << R"(,"steady_decode":)";
            steady.write(out, s.top_k, o.slot_bytes);
            out << '}';
        };
        run("cold", 0, false, Retention::Lru);
        run("token", 1, false, Retention::Lru);
        run("chunked", kForwardWidth, false, Retention::Lru);
        for (auto span : o.spans)
            for (bool pipeline : {false, true})
                if (o.pipeline == "both" || o.pipeline == (pipeline ? "on" : "off"))
                    for (auto policy : {Retention::Lru, Retention::Recency, Retention::Frequency, Retention::Tail})
                        run("layer", span, pipeline, policy);
    }
    out << "\n]}\n";
}

}  // namespace

int main(int argc, char **argv) {
    Options o;
    try {
        o = parse(argc, argv);
    } catch (const std::invalid_argument &e) {
        std::cerr << "cache_replay: " << e.what() << "\nusage: cache_replay --trace FILE [--json FILE] "
                  << "[--capacities N,...] [--spans N,...] [--pipeline off|on|both] [--pool N] "
                  << "[--pinned-routes N] [--first N] [--steady N] [--slot-bytes N]\n";
        return 2;
    }
    try {
        RouteTrace trace;
        std::string error;
        if (!stbl::metal::cache::read_route_trace(o.trace, trace, error)) throw std::runtime_error(error);
        std::ostringstream json;
        json.exceptions(std::ios::badbit | std::ios::failbit);
        report(json, trace, o);
        if (o.json.empty()) {
            std::cout << json.str() << std::flush;
            if (!std::cout) throw std::runtime_error("cannot write stdout");
        } else {
            std::ofstream file(o.json);
            file << json.str();
            file.close();
            if (!file) throw std::runtime_error("cannot write " + o.json);
        }
    } catch (const std::exception &e) {
        std::cerr << "cache_replay: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
