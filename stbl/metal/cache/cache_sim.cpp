#include "cache_sim.h"

#include <math.h>
#include <stdio.h>

#include <algorithm>
#include <set>
#include <tuple>

namespace stbl::metal::cache {

namespace {

constexpr int32_t kNone = -1;
constexpr uint64_t kNever = UINT64_MAX;

class Simulator {
public:
    Simulator(const RouteTrace &t, const SimConfig &c, SimResult &r, std::vector<uint32_t> *log)
        : t_(t), c_(c), r_(r), log_(log), L_(t.header.layers), E_(t.header.experts), K_(t.header.top_k) {}

    bool run(std::string &error, uint32_t width = 1, ForwardStats *stats = nullptr);

private:
    // ---- the cache: slots, the key each holds, and the recency list (head: most recently used) ----
    void link_front(int32_t s) {
        prev_[s] = kNone;
        next_[s] = head_;
        if (head_ != kNone) prev_[head_] = s;
        head_ = s;
        if (back_ == kNone) back_ = s;
    }
    void link_back(int32_t s) {
        next_[s] = kNone;
        prev_[s] = back_;
        if (back_ != kNone) next_[back_] = s;
        back_ = s;
        if (head_ == kNone) head_ = s;
    }
    void unlink(int32_t s) {
        if (prev_[s] != kNone) next_[prev_[s]] = next_[s];
        else head_ = next_[s];
        if (next_[s] != kNone) prev_[next_[s]] = prev_[s];
        else back_ = prev_[s];
        prev_[s] = next_[s] = kNone;
    }
    // A slot routed by this layer (pinned) or guessed for the next (held) stays; so does one a
    // prefetch is reading into (busy).
    bool held(int32_t s) const { return pin_[s] == tick_ || hold_[s] == tick_; }
    bool evictable(int32_t s) const { return !held(s) && busy_[s] != tick_; }

    // A use or an insert at the most recently used end: Belady's order moves with it.
    void touch(int32_t s) {
        unlink(s);
        link_front(s);
        if (c_.policy == Policy::kBelady) {
            order_.erase(order_key(s));
            stamp_[s] = ++stamp_clock_;
            next_use_[s] = next_use(key_of_[s]);
            order_.insert(order_key(s));
        }
    }
    void place(uint32_t key, int32_t s) {
        key_of_[s] = key;
        slot_of_[key] = s;
        prev_[s] = next_[s] = kNone;
        link_front(s);
        if (c_.policy == Policy::kBelady) {
            stamp_[s] = ++stamp_clock_;
            next_use_[s] = next_use(key);
            order_.insert(order_key(s));
        }
    }

    // ---- Belady: the next access of a key after now ----
    // order_ sorts the cached slots farthest next use first, then oldest stamp first.
    std::tuple<uint64_t, uint64_t, int32_t> order_key(int32_t s) const { return {kNever - next_use_[s], stamp_[s], s}; }
    uint64_t next_use(uint32_t key) {
        uint64_t &i = cursor_[key];
        while (i < at_[key + 1] && times_[i] <= now_) ++i;
        return i < at_[key + 1] ? times_[i] : kNever;
    }
    void build_future() {
        const uint64_t keys = static_cast<uint64_t>(L_) * E_;
        at_.assign(keys + 1, 0);
        for (uint64_t r = first_; r < t_.records(); ++r)
            for (uint32_t l = 0; l < L_; ++l)
                for (uint32_t k = 0; k < K_; ++k) ++at_[static_cast<uint64_t>(l) * E_ + t_.route(r, l)[k] + 1];
        for (uint64_t k = 0; k < keys; ++k) at_[k + 1] += at_[k];
        times_.assign(at_[keys], 0);
        std::vector<uint64_t> fill(at_.begin(), at_.end() - 1);
        for (uint64_t r = first_; r < t_.records(); ++r)
            for (uint32_t l = 0; l < L_; ++l)
                for (uint32_t k = 0; k < K_; ++k)
                    times_[fill[static_cast<uint64_t>(l) * E_ + t_.route(r, l)[k]]++] = (r - first_) * L_ + l;
        cursor_.assign(at_.begin(), at_.end() - 1);
    }

    // ---- tail: decayed use counts ----
    void tail_layer(double pos, const uint16_t *route, uint32_t layer) {
        if (long_after_ > 0 && !long_on_ && pos - long_from_ >= long_after_) {
            const double f = exp(-(pos - pos0_) / half_);
            for (double &v : freq_) v *= f;
            pos0_ = pos;
            long_on_ = true;
            tail_n_ = c_.tail.long_tail;
            half_ = c_.tail.long_time_constant;
            r_.long_from_position = static_cast<int64_t>(pos);
        }
        if ((pos - pos0_) / half_ > 600) {
            const double f = exp(-(pos - pos0_) / half_);
            for (double &v : freq_) v *= f;
            pos0_ = pos;
        }
        const double w = exp((pos - pos0_) / half_);
        for (uint32_t k = 0; k < K_; ++k) freq_[static_cast<uint64_t>(layer) * E_ + route[k]] += w;
    }

    // ---- the pick ----
    int32_t pick_lru() const {
        for (int32_t s = back_; s != kNone; s = prev_[s])
            if (evictable(s)) return s;
        return kNone;
    }
    // take_slot's loop (core/evict_scan.cu evs_scan): a pinned slot is passed over uncounted; an
    // in-flight one too, except in the long mode, where only a slot whose count would win is
    // looked up and the others count towards the tail.
    int32_t pick_tail() const {
        int32_t best = kNone;
        double best_f = 0;
        uint32_t seen = 0;
        for (int32_t s = back_; s != kNone; s = prev_[s]) {
            if (held(s)) continue;
            if (long_on_) {
                const double f = freq_[key_of_[s]];
                if (best != kNone && f >= best_f) {
                    if (++seen >= tail_n_) break;
                    continue;
                }
                if (busy_[s] == tick_) continue;
                best = s, best_f = f;
                if (++seen >= tail_n_ || f == 0.0) break;
                continue;
            }
            if (busy_[s] == tick_) continue;
            const double f = tail_n_ > 0 ? freq_[key_of_[s]] : 0.0;
            if (best == kNone || f < best_f) best = s, best_f = f;
            if (++seen >= tail_n_ || f == 0.0) break;
        }
        return best;
    }
    int32_t pick_belady() const {
        for (const auto &e : order_)
            if (evictable(std::get<2>(e))) return std::get<2>(e);
        return kNone;
    }

    // A slot for key: one never used, else the policy's pick, its key dropped.
    bool take_slot(const char *what, uint32_t key, int32_t &out, std::string &error) {
        if (used_ < key_of_.size()) {
            out = static_cast<int32_t>(used_++);
            return true;
        }
        const int32_t s = c_.policy == Policy::kLru ? pick_lru() : c_.policy == Policy::kTail ? pick_tail() : pick_belady();
        if (s == kNone) {
            char buf[256];
            snprintf(buf, sizeof buf, "no evictable slot for the %s of layer %u expert %u at position %llu: all %u are pinned, held or in flight",
                     what, key / E_, key % E_, static_cast<unsigned long long>(t_.position(record_)), c_.capacity);
            error = buf;
            return false;
        }
        const uint32_t old = key_of_[s];
        if (c_.policy == Policy::kBelady) order_.erase(order_key(s));
        unlink(s);
        slot_of_[old] = kNone;
        if (counting_) ++r_.evictions;
        if (log_) log_->push_back(old);
        out = s;
        return true;
    }

    std::vector<uint32_t> guess(uint64_t record, uint32_t layer) const {
        return prefetch_guess(t_, c_.prefetch, c_.prefetch_n, record, layer);
    }

    const RouteTrace &t_;
    const SimConfig &c_;
    SimResult &r_;
    std::vector<uint32_t> *log_;
    const uint32_t L_, E_, K_;

    uint64_t first_ = 0;    // the first record replayed
    uint64_t record_ = 0;   // the record being replayed
    bool counting_ = false;
    uint64_t now_ = 0;      // (record - first_) x layers + layer
    uint64_t tick_ = 0;     // one per layer: pin_, hold_ and busy_ hold the tick they were set at
    uint32_t used_ = 0;     // slots handed out so far
    std::vector<int32_t> slot_of_;
    std::vector<uint32_t> key_of_;
    std::vector<int32_t> prev_, next_;
    int32_t head_ = kNone, back_ = kNone;
    std::vector<uint64_t> pin_, hold_, busy_;
    std::vector<uint32_t> pending_;  // keys prefetched for the next layer

    std::vector<double> freq_;
    double pos0_ = 0, half_ = 0, long_from_ = 0;
    uint32_t tail_n_ = 0, long_after_ = 0;
    bool long_on_ = false;

    std::vector<uint64_t> at_, times_, cursor_;
    std::vector<uint64_t> next_use_, stamp_;
    uint64_t stamp_clock_ = 0;
    std::set<std::tuple<uint64_t, uint64_t, int32_t>> order_;
};

bool Simulator::run(std::string &error, uint32_t width, ForwardStats *stats) {
    const uint64_t keys = static_cast<uint64_t>(L_) * E_;
    // A slot is never freed, only reused, so no more slots are handed out than there are keys.
    const uint32_t C = static_cast<uint32_t>(std::min<uint64_t>(c_.capacity, keys));
    first_ = c_.prefill == PrefillMode::kSkip ? t_.prefill_records : 0;
    // The counts start warmup_tokens records after the first decode record, or with kCount after
    // the first record.
    const uint64_t count_from = (c_.prefill == PrefillMode::kCount ? 0 : t_.prefill_records) + c_.warmup_tokens;
    slot_of_.assign(keys, kNone);
    key_of_.assign(C, 0);
    prev_.assign(C, kNone);
    next_.assign(C, kNone);
    pin_.assign(C, 0);
    hold_.assign(C, 0);
    busy_.assign(C, 0);
    if (c_.policy == Policy::kTail) {
        freq_.assign(keys, 0.0);
        tail_n_ = c_.tail.tail;
        half_ = c_.tail.time_constant;
        long_after_ = tail_n_ > 0 ? c_.tail.long_after : 0;  // the engine reads STBL_EVICT_LONG only with a tail
        long_from_ = static_cast<double>(t_.position(first_));
    }
    if (c_.policy == Policy::kBelady) {
        build_future();
        next_use_.assign(C, kNever);
        stamp_.assign(C, 0);
    }
    r_.layers.assign(L_, LayerSimStats{});

    std::vector<uint8_t> was_cached(width * K_), was_prefetched(width * K_);
    std::vector<uint16_t> group;
    std::vector<uint64_t> seen(width > 1 ? E_ : 0);
    uint64_t n = 1;
    for (record_ = first_; record_ < t_.records(); record_ += n) {
        const uint64_t end = record_ < t_.prefill_records ? t_.prefill_records : t_.records();
        n = std::min<uint64_t>(width, end - record_);
        counting_ = record_ >= count_from;
        if (counting_) r_.tokens += n;
        if (stats && counting_) ++stats->windows;
        const double pos = static_cast<double>(t_.position(record_));
        for (uint32_t l = 0; l < L_; ++l) {
            now_ = (record_ - first_) * L_ + l;
            ++tick_;
            const uint16_t *route = t_.route(record_, l);
            uint32_t count = K_;
            if (n > 1) {
                group.clear();
                for (uint64_t j = 0; j < n; ++j) {
                    const auto *ids = t_.route(record_ + j, l);
                    for (uint32_t k = 0; k < K_; ++k) {
                        if (seen[ids[k]] == tick_) continue;
                        seen[ids[k]] = tick_;
                        group.push_back(ids[k]);
                    }
                }
                route = group.data();
                count = static_cast<uint32_t>(group.size());
            }
            if (stats && counting_) {
                stats->unique += count;
                stats->peak = std::max(stats->peak, count);
            }
            LayerSimStats &ls = r_.layers[l];
            // 1. the prefetches issued for this layer settle
            for (uint32_t key : pending_) {
                const uint16_t e = static_cast<uint16_t>(key % E_);
                if (std::find(route, route + K_, e) != route + K_) continue;
                if (counting_) ++ls.wasted_prefetches;
                if (c_.demote_wrong && c_.policy != Policy::kBelady) {
                    const int32_t s = slot_of_[key];
                    unlink(s);
                    link_back(s);
                }
            }
            // 2. hits move to the front and are pinned
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t key = l * E_ + route[k];
                const int32_t s = slot_of_[key];
                was_cached[k] = s != kNone;
                was_prefetched[k] = s != kNone && std::find(pending_.begin(), pending_.end(), key) != pending_.end();
                if (s == kNone) continue;
                touch(s);
                pin_[s] = tick_;
            }
            pending_.clear();
            // 3. use counts
            if (c_.policy == Policy::kTail) tail_layer(pos, route, l);
            // 4. demand misses, in rank order; as the engine's expert() does, a hit moves to the front
            // again in its turn, so the layer's routes end up at the front in rank order
            bool stalled = false;
            for (uint32_t k = 0; k < count; ++k) {
                if (counting_) {
                    if (was_prefetched[k]) ++ls.prefetch_hits;
                    else if (was_cached[k]) ++ls.hits;
                }
                const uint32_t key = l * E_ + route[k];
                if (was_cached[k]) {
                    touch(slot_of_[key]);
                    continue;
                }
                int32_t s = kNone;
                if (!take_slot("demand read", key, s, error)) return false;
                place(key, s);
                pin_[s] = tick_;
                stalled = true;
                if (counting_) ++ls.demand_misses;
            }
            if (counting_ && stalled) ++r_.stalled_layers;
            // 5. the prefetch for the next layer
            if (c_.prefetch == PrefetchMode::kNone || l + 1 >= L_) continue;
            LayerSimStats &target = r_.layers[l + 1];
            const std::vector<uint32_t> g = guess(record_, l);
            if (c_.hold_guesses)
                for (uint32_t e : g)
                    if (const int32_t s = slot_of_[(l + 1) * E_ + e]; s != kNone) hold_[s] = tick_;
            for (uint32_t e : g) {
                const uint32_t key = (l + 1) * E_ + e;
                if (slot_of_[key] != kNone) continue;
                int32_t s = kNone;
                if (!take_slot("prefetch", key, s, error)) return false;
                place(key, s);
                busy_[s] = tick_;
                pending_.push_back(key);
                if (counting_) ++target.prefetch_reads;
            }
        }
    }
    for (const LayerSimStats &ls : r_.layers) {
        r_.hits += ls.hits;
        r_.prefetch_hits += ls.prefetch_hits;
        r_.demand_misses += ls.demand_misses;
        r_.prefetch_reads += ls.prefetch_reads;
        r_.wasted_prefetches += ls.wasted_prefetches;
    }
    r_.accesses = r_.tokens * L_ * K_;
    return true;
}

std::string quote(const std::string &s) {
    std::string out = "\"";
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (u < 0x20) {
            char buf[8];
            snprintf(buf, sizeof buf, "\\u%04x", u);
            out += buf;
        } else {
            out += c;
        }
    }
    return out + "\"";
}

std::string number(double v) {
    char buf[32];
    snprintf(buf, sizeof buf, "%.6f", v);
    return buf;
}

std::string u64(uint64_t v) { return std::to_string(v); }

}  // namespace

TailParams derive_tail_params(uint32_t layers, uint32_t experts) {
    TailParams p;
    p.tail = static_cast<uint32_t>(std::max(128L, lround(static_cast<double>(layers) * experts / 15 / 128) * 128));
    p.long_tail = 4 * p.tail;
    return p;
}

bool simulate(const RouteTrace &trace, const SimConfig &config, SimResult &out, std::string &error,
              std::vector<uint32_t> *eviction_log) {
    out = SimResult{};
    out.config = config;
    if (!validate_route_trace(trace, error)) return false;
    const RouteTraceHeader &h = trace.header;
    if (config.policy != Policy::kLru && config.policy != Policy::kTail && config.policy != Policy::kBelady) {
        error = "unknown policy";
        return false;
    }
    uint32_t guesses = 0;
    switch (config.prefetch) {
    case PrefetchMode::kNone:
        break;
    case PrefetchMode::kOracle:
    case PrefetchMode::kPrevious:
        guesses = h.top_k;
        break;
    case PrefetchMode::kLookahead:
        if (!h.has_lookahead(1)) {
            error = "the lookahead prefetch needs the trace's L + 1 look-ahead scores, which it does not hold";
            return false;
        }
        if (config.prefetch_n == 0 || config.prefetch_n > h.experts) {
            error = "the lookahead prefetch takes 1.." + std::to_string(h.experts) + " guesses, not " + std::to_string(config.prefetch_n);
            return false;
        }
        guesses = config.prefetch_n;
        break;
    default:
        error = "unknown prefetch mode";
        return false;
    }
    // A layer pins its top_k routes and a prefetch round holds up to `guesses` more in flight.
    if (config.capacity < h.top_k) {
        error = "capacity " + std::to_string(config.capacity) + " is below top_k " + std::to_string(h.top_k);
        return false;
    }
    if (config.capacity - h.top_k < guesses) {
        error = "capacity " + std::to_string(config.capacity) + " is below top_k " + std::to_string(h.top_k) + " plus the " +
                std::to_string(guesses) + " guesses a " + prefetch_name(config.prefetch) + " prefetch round may read";
        return false;
    }
    if (config.prefill != PrefillMode::kSkip && config.prefill != PrefillMode::kWarm && config.prefill != PrefillMode::kCount) {
        error = "unknown prefill mode";
        return false;
    }
    const bool every_record = config.prefill == PrefillMode::kCount;
    const uint64_t countable = every_record ? trace.records() : trace.decode_records;
    if (config.warmup_tokens >= countable) {
        error = "a warm-up of " + std::to_string(config.warmup_tokens) + " tokens leaves none of the trace's " +
                std::to_string(countable) + (every_record ? " records to count" : " decode records to count");
        return false;
    }
    if (config.policy == Policy::kTail && (!(config.tail.time_constant > 0) || !(config.tail.long_time_constant > 0))) {
        error = "the tail policy's time constants must be positive";
        return false;
    }
    if (eviction_log) eviction_log->clear();
    Simulator sim(trace, config, out, eviction_log);
    return sim.run(error);
}

bool simulate_forwards(const RouteTrace &trace, uint32_t width, uint32_t capacity, ForwardStats &out, std::string &error) {
    if (!validate_route_trace(trace, error)) return false;
    if (!width || width > 8 || !trace.decode_records || capacity < trace.header.top_k) {
        error = "need width 1..8, decode records and capacity at least top_k";
        return false;
    }
    SimConfig c;
    c.capacity = capacity;
    c.policy = Policy::kLru;
    c.prefetch = PrefetchMode::kNone;
    c.prefill = PrefillMode::kWarm;
    c.warmup_tokens = 0;
    SimResult result;
    ForwardStats stats;
    if (!Simulator(trace, c, result, nullptr).run(error, width, &stats)) return false;
    stats.pairs = result.accesses;
    stats.misses = result.demand_misses;
    out = stats;
    return true;
}

std::vector<uint32_t> prefetch_guess(const RouteTrace &trace, PrefetchMode mode, uint32_t n, uint64_t record, uint32_t layer) {
    const RouteTraceHeader &h = trace.header;
    const uint32_t next = layer + 1;
    if (mode == PrefetchMode::kNone || next >= h.layers || record >= trace.records()) return {};
    if (mode == PrefetchMode::kOracle) return std::vector<uint32_t>(trace.route(record, next), trace.route(record, next) + h.top_k);
    if (mode == PrefetchMode::kPrevious) {
        if (record == 0) return {};
        return std::vector<uint32_t>(trace.route(record - 1, next), trace.route(record - 1, next) + h.top_k);
    }
    return lookahead_top(trace, record, layer, 1, n);
}

uint32_t prefetch_round(PrefetchMode mode, uint32_t n, uint32_t top_k) {
    return mode == PrefetchMode::kNone ? 0 : mode == PrefetchMode::kLookahead ? n : top_k;
}

const char *policy_name(Policy p) {
    switch (p) {
    case Policy::kLru: return "lru";
    case Policy::kTail: return "tail";
    case Policy::kBelady: return "belady";
    }
    return "?";
}

const char *prefetch_name(PrefetchMode m) {
    switch (m) {
    case PrefetchMode::kNone: return "none";
    case PrefetchMode::kOracle: return "oracle";
    case PrefetchMode::kLookahead: return "lookahead";
    case PrefetchMode::kPrevious: return "previous";
    }
    return "?";
}

const char *prefill_name(PrefillMode m) {
    switch (m) {
    case PrefillMode::kSkip: return "skip";
    case PrefillMode::kWarm: return "warm";
    case PrefillMode::kCount: return "count";
    }
    return "?";
}

bool parse_policy(const std::string &s, Policy &p) {
    for (Policy q : {Policy::kLru, Policy::kTail, Policy::kBelady})
        if (s == policy_name(q)) return p = q, true;
    return false;
}

bool parse_prefetch(const std::string &s, PrefetchMode &m) {
    for (PrefetchMode q : {PrefetchMode::kNone, PrefetchMode::kOracle, PrefetchMode::kLookahead, PrefetchMode::kPrevious})
        if (s == prefetch_name(q)) return m = q, true;
    return false;
}

bool parse_prefill(const std::string &s, PrefillMode &m) {
    for (PrefillMode q : {PrefillMode::kSkip, PrefillMode::kWarm, PrefillMode::kCount})
        if (s == prefill_name(q)) return m = q, true;
    return false;
}

std::string sim_report_json(const RouteTrace &t, const std::vector<SimResult> &runs) {
    const RouteTraceHeader &h = t.header;
    std::string j = "{\n";
    j += "  \"schema\": \"stbl-cache-sim\",\n  \"schema_version\": 1,\n";
    j += "  \"trace\": {\n";
    j += "    \"format_version\": " + std::to_string(t.version()) + ",\n";
    if (t.version() == kTraceVersionTokens) j += "    \"sample\": " + quote(h.sample) + ",\n";  // a trace without tokens reports as before
    j += "    \"synthetic\": " + std::string(h.synthetic() ? "true" : "false") + ",\n";
    j += "    \"model_revision\": " + quote(h.model_revision) + ",\n";
    j += "    \"workload\": " + quote(h.workload) + ",\n";
    j += "    \"source\": " + quote(h.source) + ",\n";
    j += "    \"engine_revision\": " + quote(h.engine_revision) + ",\n";
    j += "    \"engine_switches\": " + quote(h.engine_switches) + ",\n";
    j += "    \"layers\": " + std::to_string(h.layers) + ",\n";
    j += "    \"experts\": " + std::to_string(h.experts) + ",\n";
    j += "    \"top_k\": " + std::to_string(h.top_k) + ",\n";
    j += "    \"prefill_records\": " + u64(t.prefill_records) + ",\n";
    j += "    \"decode_records\": " + u64(t.decode_records) + ",\n";
    j += "    \"lookahead1\": " + std::string(h.has_lookahead(1) ? "true" : "false") + "\n";
    j += "  },\n";
    j += "  \"runs\": [\n";
    for (size_t i = 0; i < runs.size(); ++i) {
        const SimResult &r = runs[i];
        const SimConfig &c = r.config;
        j += "    {\n";
        j += "      \"policy\": " + quote(policy_name(c.policy)) + ",\n";
        if (c.policy == Policy::kTail) {
            j += "      \"tail\": {\"tail\": " + std::to_string(c.tail.tail) + ", \"time_constant\": " + number(c.tail.time_constant) +
                 ", \"long_after\": " + std::to_string(c.tail.long_after) + ", \"long_tail\": " + std::to_string(c.tail.long_tail) +
                 ", \"long_time_constant\": " + number(c.tail.long_time_constant) + ", \"long_from_position\": " +
                 (r.long_from_position < 0 ? std::string("null") : std::to_string(r.long_from_position)) + "},\n";
        }
        j += "      \"capacity\": " + std::to_string(c.capacity) + ",\n";
        j += "      \"prefetch\": " + quote(prefetch_name(c.prefetch)) + ",\n";
        j += "      \"prefetch_n\": " +
             std::to_string(c.prefetch == PrefetchMode::kNone ? 0 : c.prefetch == PrefetchMode::kLookahead ? c.prefetch_n : h.top_k) + ",\n";
        j += "      \"demote_wrong\": " + std::string(c.demote_wrong && c.policy != Policy::kBelady ? "true" : "false") + ",\n";
        j += "      \"hold_guesses\": " + std::string(c.hold_guesses ? "true" : "false") + ",\n";
        // A run that skips the prefill records reports as before.
        if (c.prefill != PrefillMode::kSkip) j += "      \"prefill\": " + quote(prefill_name(c.prefill)) + ",\n";
        j += "      \"warmup_tokens\": " + u64(c.warmup_tokens) + ",\n";
        j += "      \"slot_bytes\": " + u64(c.slot_bytes) + ",\n";
        j += "      \"tokens\": " + u64(r.tokens) + ",\n";
        j += "      \"accesses\": " + u64(r.accesses) + ",\n";
        j += "      \"hits\": " + u64(r.hits) + ",\n";
        j += "      \"prefetch_hits\": " + u64(r.prefetch_hits) + ",\n";
        j += "      \"demand_misses\": " + u64(r.demand_misses) + ",\n";
        j += "      \"stalled_layers\": " + u64(r.stalled_layers) + ",\n";
        j += "      \"prefetch_reads\": " + u64(r.prefetch_reads) + ",\n";
        j += "      \"wasted_prefetches\": " + u64(r.wasted_prefetches) + ",\n";
        j += "      \"evictions\": " + u64(r.evictions) + ",\n";
        j += "      \"hit_rate\": " + number(r.hit_rate()) + ",\n";
        j += "      \"covered_rate\": " + number(r.covered_rate()) + ",\n";
        j += "      \"prefetch_accuracy\": " + number(r.prefetch_accuracy()) + ",\n";
        j += "      \"ssd_bytes_per_token\": " + number(r.per_token(r.ssd_reads() * c.slot_bytes)) + ",\n";
        j += "      \"demand_bytes_per_token\": " + number(r.per_token(r.demand_misses * c.slot_bytes)) + ",\n";
        j += "      \"wasted_bytes_per_token\": " + number(r.per_token(r.wasted_prefetches * c.slot_bytes)) + ",\n";
        j += "      \"demand_misses_per_token\": " + number(r.per_token(r.demand_misses)) + ",\n";
        j += "      \"stalled_layers_per_token\": " + number(r.per_token(r.stalled_layers)) + ",\n";
        j += "      \"layers\": [\n";
        for (size_t l = 0; l < r.layers.size(); ++l) {
            const LayerSimStats &ls = r.layers[l];
            j += "        {\"layer\": " + std::to_string(l) + ", \"hits\": " + u64(ls.hits) + ", \"prefetch_hits\": " + u64(ls.prefetch_hits) +
                 ", \"demand_misses\": " + u64(ls.demand_misses) + ", \"prefetch_reads\": " + u64(ls.prefetch_reads) +
                 ", \"wasted_prefetches\": " + u64(ls.wasted_prefetches) + "}" + (l + 1 < r.layers.size() ? ",\n" : "\n");
        }
        j += "      ]\n";
        j += std::string("    }") + (i + 1 < runs.size() ? ",\n" : "\n");
    }
    j += "  ]\n}\n";
    return j;
}

}  // namespace stbl::metal::cache
