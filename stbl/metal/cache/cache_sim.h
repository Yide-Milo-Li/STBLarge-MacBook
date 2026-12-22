#pragma once

// A deterministic expert cache simulator over a route trace (route_trace.h): which routed experts a
// cache of a given size holds when each layer routes, under an eviction policy and a prefetch
// mode, and what that costs in SSD reads. It models cache contents only, not time: a prefetch
// issued while layer L runs is taken to have landed when layer L + 1 routes. docs/metal/cache-sim.md
// describes the model and the report.
//
// The replay starts cold at the first decode record and takes each decode record's layers in
// order. With PrefillMode::kWarm or kCount it starts cold at the trace's first record instead and
// takes the prefill records the same way, one position at a time, as a capture feeds its
// prompt; kCount also counts them. At layer L of a token:
//   1. The prefetches issued for L settle. A routed one is a prefetch hit. An unrouted one is
//      wasted; under lru and tail it moves to the least recently used end, as the CUDA engine's
//      STBL_PF_DEMOTE (on by default) moves it. Several move in the order they were issued, so the
//      last one ends least recently used; the engine moves them in its job map's order, which is
//      not specified (an unordered_map).
//   2. Every routed expert already cached is a hit (or a prefetch hit), moves to the most recently
//      used end and is pinned until the layer ends.
//   3. tail only: the use counts of the routed experts grow (see TailParams).
//   4. Every routed expert not cached is a demand miss, read on the critical path, in rank order,
//      into a slot that is free or taken by eviction, and pinned. As the CUDA engine's expert()
//      does, the hits move to the most recently used end again in their turn among the misses, so
//      the layer's routes end there in rank order, the last rank most recent.
//   5. Unless L is the last layer, the prefetch mode's guess for L + 1 is read, in guess order:
//      every guessed expert not cached takes a slot by the same eviction rule and is in flight
//      (not evictable) until L + 1 routes. With hold_guesses, the guessed experts already cached
//      are first held (not evictable) until L + 1 routes, so a later guess cannot evict an earlier
//      one; the CUDA engine's issue() does not hold them. No prefetch crosses into the next token.
// Eviction never takes a pinned, held or in-flight slot. A slot never used is taken before any
// eviction.
//
// Policies, the pick among the evictable slots:
//   lru     the least recently used.
//   tail    the CUDA engine's tail scan (core/evict_scan.cu, take_slot's loop), condition for
//           condition: from the least recently used end, the lowest decayed use count among the
//           first `tail` evictable slots, ties to the less recently used, stopping at a count of 0.
//           A held slot is passed over like a pinned one.
//   belady  the slot whose next use in the trace is farthest away, never used again first, ties
//           to the less recently used. Optimal for demand reads alone, counted from the first
//           record replayed; after a warm-up or with a prefetch mode it is a reference, not a bound.
//
// Prefetch modes, the guess for layer L + 1 while layer L runs:
//   none       no prefetch.
//   oracle     the token's true routes of L + 1.
//   lookahead  the top prefetch_n of the trace's look-ahead scores for L + 1 on L's input, plus
//              the router bias (lookahead_top), as the CUDA engine's STBL_PREFETCH guesses.
//   previous   the previous record's routes of L + 1 (none for the trace's first record).
//
// Not modeled: read timing and queueing, STBL_HEAT_SOFT's counts for unrouted experts (the trace
// does not hold the layer's own router scores), the stall-time guess (STBL_SPEC_*), the L + 2
// prefetch (STBL_PREFETCH2) and the nursery. Only simulate_forwards batches positions.
// STBL_HEAT_SOFT is on in the engine by
// default (an unrouted expert at rank r = top_k + 1 .. 2 top_k adds 0.5^(r - top_k) uses: ranks
// 9 to 16 for Qwen4), so tail's counts are the engine's with STBL_HEAT_SOFT=0.
//
// The tail policy's counts use std::exp, so another C library may round one differently and, in a
// rare near-tie, change a pick.

#include <stdint.h>

#include <string>
#include <vector>

#include "route_trace.h"

namespace stbl::metal::cache {

// A Qwen4-35B-A3B F11 expert slot (Lxx.f11): 267 VM pages of 16 KiB.
constexpr uint64_t kSlotBytes = 4374528;

enum class Policy : uint32_t {
    kLru = 0,
    kTail = 1,
    kBelady = 2,
};

enum class PrefetchMode : uint32_t {
    kNone = 0,
    kOracle = 1,
    kLookahead = 2,
    kPrevious = 3,
};

// What the replay does with the trace's prefill records, the prompt's positions.
enum class PrefillMode : uint32_t {
    kSkip = 0,   // nothing: the replay starts cold at the first decode record
    kWarm = 1,   // replays them first and counts none of them
    kCount = 2,  // replays them and counts them as it counts decode records
};

// The tail policy's parameters, as the CUDA engine names them. A routed use at position p adds
// exp((p - p0) / time_constant) to the expert's count, where p0 moves forward (and every count is
// scaled to it) when (p - p0) / time_constant passes 600. Once long_after positions follow the
// first replayed position (0: never), the counts are scaled to the current position and the scan
// switches to long_tail and long_time_constant, as STBL_EVICT_LONG does.
struct TailParams {
    uint32_t tail = 640;             // STBL_EVICT_TAIL; 0 makes the scan plain LRU
    double time_constant = 128;      // STBL_EVICT_HALF
    uint32_t long_after = 1024;      // STBL_EVICT_LONG=G
    uint32_t long_tail = 2560;       // STBL_EVICT_LONG's TAIL
    double long_time_constant = 256; // STBL_EVICT_LONG's HALF
};

// The CUDA engine's derived defaults for a shape (core/knobs.cu): tail = L E / 15 to a multiple of
// 128 (at least 128), the long tail four times that, time constants 128 and 256, long after 1024.
TailParams derive_tail_params(uint32_t layers, uint32_t experts);

struct SimConfig {
    Policy policy = Policy::kLru;
    uint32_t capacity = 0;            // slots
    PrefetchMode prefetch = PrefetchMode::kNone;
    uint32_t prefetch_n = 0;          // lookahead only: how many guesses per layer
    PrefillMode prefill = PrefillMode::kSkip;
    // Records replayed before the counts start: decode records, or with kCount records of either
    // kind from the trace's first.
    uint64_t warmup_tokens = 0;
    uint64_t slot_bytes = kSlotBytes;
    TailParams tail;                  // tail only
    bool demote_wrong = true;         // lru and tail: move a wasted prefetch to the LRU end
    bool hold_guesses = true;         // keep a prefetch round from evicting its own cached guesses
};

// Counts over the records after the warm-up: decode records, and with kCount prefill records too.
struct LayerSimStats {
    uint64_t hits = 0;
    uint64_t prefetch_hits = 0;
    uint64_t demand_misses = 0;
    uint64_t prefetch_reads = 0;       // issued for this layer
    uint64_t wasted_prefetches = 0;    // issued for this layer, not routed by it
};

struct SimResult {
    SimConfig config;
    uint64_t tokens = 0;               // records counted
    uint64_t accesses = 0;             // tokens x layers x top_k
    uint64_t hits = 0;                 // cached before the layer, not by its own prefetch
    uint64_t prefetch_hits = 0;        // read by the prefetch issued for the layer
    uint64_t demand_misses = 0;        // read on the critical path
    uint64_t stalled_layers = 0;       // (token, layer) pairs with at least one demand miss
    uint64_t prefetch_reads = 0;
    uint64_t wasted_prefetches = 0;
    uint64_t evictions = 0;
    int64_t long_from_position = -1;   // tail: the position the long parameters took over at; -1 never
    std::vector<LayerSimStats> layers;

    uint64_t ssd_reads() const { return demand_misses + prefetch_reads; }
    // Accesses served without a read of their own. With no prefetch this is the "expert cache hit
    // rate" of the Phase 0 roofline, whose SSD reads per token are (1 - rate) x layers x top_k
    // slots; a prefetch mode also reads its wasted guesses, so ssd_reads() is larger by those.
    double hit_rate() const { return accesses ? static_cast<double>(hits) / accesses : 0.0; }
    // Accesses that did not wait on a read: hits and prefetch hits.
    double covered_rate() const { return accesses ? static_cast<double>(hits + prefetch_hits) / accesses : 0.0; }
    double prefetch_accuracy() const {
        return prefetch_reads ? static_cast<double>(prefetch_reads - wasted_prefetches) / prefetch_reads : 0.0;
    }
    double per_token(uint64_t n) const { return tokens ? static_cast<double>(n) / tokens : 0.0; }
};

// Replays trace under config. Refuses an invalid trace, a capacity below top_k (or below top_k
// plus the guesses a prefetch round may read), a lookahead mode on a trace without L + 1
// look-ahead scores, a prefetch_n of 0 or above experts for lookahead, and a warm-up that leaves
// no record to count. eviction_log, when given, receives every evicted key
// (layer x experts + expert) in order, the warm-up's included.
bool simulate(const RouteTrace &trace, const SimConfig &config, SimResult &out, std::string &error,
              std::vector<uint32_t> *eviction_log = nullptr);

// LRU, no guesses. Warm with the prompt in separate windows. Each layer acquires
// the union in first-use order, but still computes every (position, rank) pair.
struct ForwardStats {
    uint64_t windows = 0, pairs = 0, unique = 0, misses = 0;
    uint32_t peak = 0;
};
bool simulate_forwards(const RouteTrace &trace, uint32_t width, uint32_t capacity, ForwardStats &out, std::string &error);

// The guess a prefetch mode makes for layer + 1 while `layer` of `record` runs, in the order it is
// read: what simulate() reads at its step 5, for a replay that issues the same hints. `n` is the
// lookahead mode's count. Empty for kNone, for the last layer, for kPrevious at the trace's first
// record and for a record past the last one.
std::vector<uint32_t> prefetch_guess(const RouteTrace &trace, PrefetchMode mode, uint32_t n, uint64_t record, uint32_t layer);
// The most guesses one such round holds: 0, top_k, or n for the lookahead mode.
uint32_t prefetch_round(PrefetchMode mode, uint32_t n, uint32_t top_k);

const char *policy_name(Policy p);
const char *prefetch_name(PrefetchMode m);
const char *prefill_name(PrefillMode m);
bool parse_policy(const std::string &s, Policy &p);
bool parse_prefetch(const std::string &s, PrefetchMode &m);
bool parse_prefill(const std::string &s, PrefillMode &m);

// A JSON report of the trace's header and the runs, in the order given; names no local path.
std::string sim_report_json(const RouteTrace &trace, const std::vector<SimResult> &runs);

}  // namespace stbl::metal::cache
