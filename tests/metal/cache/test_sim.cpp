// Host tests for the expert cache simulator (stbl/metal/cache/cache_sim.h): small traces worked out
// by hand, the refusals, and random traces replayed against a reference written apart from the
// simulator (a std::list cache, the CUDA engine's take_slot loop over it, and Belady's next use
// found by scanning the trace). Usage: test_sim [--tmp DIR]; with DIR it also writes there
// sim-lookahead.trace, a trace with look-ahead scores for the command line tests (make test-host).

#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <list>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "metal/cache/cache_sim.h"
#include "metal/cache/route_trace.h"
#include "metal/cache/synth_trace.h"
#include "metal/cache/trace_stats.h"

using namespace stbl::metal::cache;

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_failures;                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
        }                                                                             \
    } while (0)

// The call failed and its message holds every fragment.
#define CHECK_REFUSED(ok, error, ...)                                                          \
    do {                                                                                       \
        ++g_checks;                                                                            \
        bool matched_ = !(ok);                                                                 \
        for (const char *f_ : {__VA_ARGS__}) matched_ = matched_ && (error).find(f_) != std::string::npos; \
        if (!matched_) {                                                                       \
            ++g_failures;                                                                      \
            fprintf(stderr, "FAIL %s:%d: expected a refusal naming [%s], got %s: %s\n", __FILE__, __LINE__, \
                    #__VA_ARGS__, (ok) ? "success" : "refusal", (error).c_str());              \
        }                                                                                      \
    } while (0)

using Routes = std::vector<std::vector<std::vector<uint16_t>>>;  // [record][layer][rank]

// A trace of the given routes, the first `prefill` records the prompt's, no look-ahead, zero bias.
RouteTrace make_trace(uint32_t layers, uint32_t experts, uint32_t top_k, const Routes &routes, uint64_t prefill = 0) {
    RouteTrace t;
    t.header.flags = kTraceSynthetic;
    t.header.layers = layers;
    t.header.experts = experts;
    t.header.top_k = top_k;
    t.header.workload = "hand";
    t.header.bias.assign(static_cast<uint64_t>(layers) * experts, 0.0f);
    t.prefill_records = prefill;
    t.decode_records = routes.size() - prefill;
    for (const auto &record : routes)
        for (const auto &route : record) t.ids.insert(t.ids.end(), route.begin(), route.end());
    return t;
}

// Adds zero L + 1 look-ahead scores; set_score fills them in.
void add_lookahead(RouteTrace &t) {
    t.header.flags |= kTraceLookahead1;
    t.lookahead1.assign(t.records() * t.header.layers * t.header.experts, 0.0f);
}

void set_score(RouteTrace &t, uint64_t record, uint32_t layer, uint32_t expert, float v) {
    t.lookahead1[(record * t.header.layers + layer) * t.header.experts + expert] = v;
}

uint32_t key(const RouteTrace &t, uint32_t layer, uint32_t expert) { return layer * t.header.experts + expert; }

SimConfig config(Policy p, uint32_t capacity, PrefetchMode m = PrefetchMode::kNone, uint32_t n = 0) {
    SimConfig c;
    c.policy = p;
    c.capacity = capacity;
    c.prefetch = m;
    c.prefetch_n = n;
    return c;
}

bool run(const RouteTrace &t, const SimConfig &c, SimResult &r, std::vector<uint32_t> *log = nullptr) {
    std::string error;
    const bool ok = simulate(t, c, r, error, log);
    if (!ok) fprintf(stderr, "simulate refused: %s\n", error.c_str());
    return ok;
}

// ---- small traces worked out by hand ----

// One layer, one expert per token: a b a c b a with two slots.
//   lru:    a miss, b miss, a hit, c miss (evicts b), b miss (evicts a), a miss (evicts c).
//   belady: c evicts a (next use at 5) over b (at 4); the last a finds b and c never used again
//           and evicts c, the less recently used.
void test_lru_and_belady_by_hand() {
    const RouteTrace t = make_trace(1, 4, 1, {{{0}}, {{1}}, {{0}}, {{2}}, {{1}}, {{0}}});
    SimResult r;
    std::vector<uint32_t> log;
    CHECK(run(t, config(Policy::kLru, 2), r, &log));
    CHECK(r.tokens == 6 && r.accesses == 6);
    CHECK(r.hits == 1 && r.demand_misses == 5 && r.stalled_layers == 5 && r.evictions == 3);
    CHECK(r.prefetch_hits == 0 && r.prefetch_reads == 0 && r.wasted_prefetches == 0);
    CHECK((log == std::vector<uint32_t>{1, 0, 2}));
    CHECK(run(t, config(Policy::kBelady, 2), r, &log));
    CHECK(r.hits == 2 && r.demand_misses == 4 && r.evictions == 2);
    CHECK((log == std::vector<uint32_t>{0, 2}));

    // The same with two warm-up tokens: the counts start at the second a.
    SimConfig c = config(Policy::kLru, 2);
    c.warmup_tokens = 2;
    CHECK(run(t, c, r, &log));
    CHECK(r.tokens == 4 && r.accesses == 4 && r.hits == 1 && r.demand_misses == 3 && r.evictions == 3);
    CHECK((log == std::vector<uint32_t>{1, 0, 2}));  // the log keeps every eviction
    c.policy = Policy::kBelady;
    CHECK(run(t, c, r));
    CHECK(r.tokens == 4 && r.hits == 2 && r.demand_misses == 2 && r.evictions == 2);
    CHECK(r.hit_rate() == 0.5 && r.covered_rate() == 0.5);
}

// One layer, two experts per token, four slots, positions 0..4, H=0 X=1 P=2 Q=3 R=4:
//   t0 {H, X}  t1 {H, X}  t2 {P, Q}  t3 {X, R}  t4 {Q, P}
// With w_p = exp(p / 128) the counts after t2 are H = X = w0 + w1 (about 2.008), P = Q = w2
// (about 1.016), and the list from its LRU end is H, X, P, Q. At t3, X is touched and pinned; R's
// scan takes H, then P (lower), then Q (a tie: the less recently used P stays), so P goes, where
// LRU evicts H. At t4, Q is pinned; P's scan sees H (2.008), X (3.03), R (w3, 1.024) and evicts R.
// LRU keeps P and Q and hits both. A tail of 1 looks at H alone and evicts it, as LRU does.
void test_tail_scan_by_hand() {
    const RouteTrace t = make_trace(1, 8, 2, {{{0, 1}}, {{0, 1}}, {{2, 3}}, {{1, 4}}, {{3, 2}}});
    SimConfig c = config(Policy::kTail, 4);
    c.tail = TailParams{8, 128, 0, 0, 1};
    SimResult r;
    std::vector<uint32_t> log;
    CHECK(run(t, c, r, &log));
    CHECK((log == std::vector<uint32_t>{2, 4}));
    CHECK(r.hits == 4 && r.demand_misses == 6 && r.evictions == 2 && r.long_from_position == -1);

    CHECK(run(t, config(Policy::kLru, 4), r, &log));
    CHECK((log == std::vector<uint32_t>{0}));
    CHECK(r.hits == 5 && r.demand_misses == 5);

    c.tail.tail = 1;
    CHECK(run(t, c, r, &log));
    CHECK((log == std::vector<uint32_t>{0}));
    CHECK(r.hits == 5);

    // The long parameters take over once two positions follow the first decode position.
    c.tail = TailParams{8, 128, 2, 8, 256};
    CHECK(run(t, c, r, &log));
    CHECK(r.long_from_position == 2);
    CHECK((log == std::vector<uint32_t>{2, 4}));

    // A tail of 0 is plain LRU, and the engine reads STBL_EVICT_LONG only with a tail, so the long
    // parameters never take over (else they would scan by count from position 1 and evict P).
    c.tail = TailParams{0, 128, 1, 8, 256};
    CHECK(run(t, c, r, &log));
    CHECK((log == std::vector<uint32_t>{0}));
    CHECK(r.hits == 5 && r.long_from_position == -1);
}

// The engine's derived tail for Qwen4-35B-A3B's 40 layers of 256 experts, and its floor. For 94
// layers of 256, 94 x 256 / 15 / 128 = 12.53 rounds to 13 multiples of 128, where a division by 16
// or a rounding down would give 12; 40 x 256 cannot tell those apart.
void test_derived_tail() {
    const TailParams p = derive_tail_params(40, 256);
    CHECK(p.tail == 640 && p.long_tail == 2560 && p.time_constant == 128 && p.long_time_constant == 256 && p.long_after == 1024);
    CHECK(derive_tail_params(4, 32).tail == 128);
    const TailParams q = derive_tail_params(94, 256);
    CHECK(q.tail == 1664 && q.long_tail == 6656);
}

// One layer, two experts per token, two slots, A=0 B=1 C=2 D=3: t0 {A, B}, t1 {A, C}, t2 {B, D}.
// At t1 Belady would evict A (never used again) but A is routed and pinned, so B goes. At t2, B's
// read finds A and C never used again and evicts A, the less recently used; D's read can take
// only C, since B is pinned. LRU makes the same picks. The tail scan at t2 evicts C (count w1)
// before A (w0 + w1), then A.
void test_pins_by_hand() {
    const RouteTrace t = make_trace(1, 4, 2, {{{0, 1}}, {{0, 2}}, {{1, 3}}});
    SimResult r;
    std::vector<uint32_t> log;
    CHECK(run(t, config(Policy::kBelady, 2), r, &log));
    CHECK((log == std::vector<uint32_t>{1, 0, 2}));
    CHECK(r.hits == 1 && r.demand_misses == 5 && r.stalled_layers == 3);
    CHECK(run(t, config(Policy::kLru, 2), r, &log));
    CHECK((log == std::vector<uint32_t>{1, 0, 2}));
    CHECK(run(t, config(Policy::kTail, 2), r, &log));
    CHECK((log == std::vector<uint32_t>{1, 2, 0}));
}

// One layer, two experts per token, three slots: t0 {0, 1}, t1 {2, 0}, t2 {3, 4}, t3 {0, 5}. At
// t1, 0 hits and 2 is read. moe_sched.cu passes the routes to expert() in rank order, which moves
// the hit 0 to the front again after 2 is pushed there, so the list from its front is 0, 2, 1.
// t2's reads evict 1, then 2, and t3's 0 hits. Moving hits only before the misses would leave
// 2, 0, 1: t2 would evict 1, then 0, and t3 would miss 0.
void test_rank_order_recency_by_hand() {
    const RouteTrace t = make_trace(1, 8, 2, {{{0, 1}}, {{2, 0}}, {{3, 4}}, {{0, 5}}});
    SimResult r;
    std::vector<uint32_t> log;
    CHECK(run(t, config(Policy::kLru, 3), r, &log));
    CHECK((log == std::vector<uint32_t>{1, 2, 3}));
    CHECK(r.hits == 2 && r.demand_misses == 6);
}

// Two layers, one expert per token, two slots: t0 (a, b), t1 (a, c). The oracle reads (1, b)
// while layer 0 runs, then (1, c) at t1, evicting (1, b), the least recently used; layer 1 never
// waits.
void test_oracle_by_hand() {
    const RouteTrace t = make_trace(2, 4, 1, {{{0}, {1}}, {{0}, {2}}});
    SimResult r;
    std::vector<uint32_t> log;
    CHECK(run(t, config(Policy::kLru, 2, PrefetchMode::kOracle), r, &log));
    CHECK(r.accesses == 4 && r.hits == 1 && r.prefetch_hits == 2 && r.demand_misses == 1 && r.stalled_layers == 1);
    CHECK(r.prefetch_reads == 2 && r.wasted_prefetches == 0 && r.ssd_reads() == 3);
    CHECK((log == std::vector<uint32_t>{key(t, 1, 1)}));
    CHECK(r.layers[0].hits == 1 && r.layers[0].demand_misses == 1 && r.layers[0].prefetch_reads == 0);
    CHECK(r.layers[1].prefetch_hits == 2 && r.layers[1].prefetch_reads == 2 && r.layers[1].demand_misses == 0);
}

// Two layers, one expert per token, three slots, two guesses: t0 (a, b), t1 (c, b), a=0 b=1 c=2
// d=3. At t0 the scores rank d over b, so (1, d) and (1, b) are read; d is wasted and, demoted,
// sits at the LRU end. At t1, (0, c) evicts (1, d); the guess b, a reads (1, a), evicting (0, a);
// (1, a) is wasted too. Without the demotion the LRU end at t1 is (0, a), then (1, d).
void test_lookahead_by_hand() {
    RouteTrace t = make_trace(2, 4, 1, {{{0}, {1}}, {{2}, {1}}});
    add_lookahead(t);
    set_score(t, 0, 0, 3, 2.0f);
    set_score(t, 0, 0, 1, 1.0f);
    set_score(t, 1, 0, 1, 2.0f);
    set_score(t, 1, 0, 0, 1.0f);
    SimResult r;
    std::vector<uint32_t> log;
    SimConfig c = config(Policy::kLru, 3, PrefetchMode::kLookahead, 2);
    CHECK(run(t, c, r, &log));
    CHECK(r.accesses == 4 && r.hits == 1 && r.prefetch_hits == 1 && r.demand_misses == 2);
    CHECK(r.prefetch_reads == 3 && r.wasted_prefetches == 2 && r.evictions == 2);
    CHECK(r.layers[1].prefetch_reads == 3 && r.layers[1].wasted_prefetches == 2 && r.layers[1].prefetch_hits == 1 && r.layers[1].hits == 1);
    CHECK((log == std::vector<uint32_t>{key(t, 1, 3), key(t, 0, 0)}));
    CHECK(r.prefetch_accuracy() == 1.0 / 3);
    c.demote_wrong = false;
    CHECK(run(t, c, r, &log));
    CHECK((log == std::vector<uint32_t>{key(t, 0, 0), key(t, 1, 3)}));
    CHECK(r.prefetch_reads == 3 && r.wasted_prefetches == 2 && r.hits == 1);

    // A bias on (1, b) above d's score turns the first guess around: b, then d.
    t.header.bias[key(t, 1, 1)] = 1.5f;
    c.demote_wrong = true;
    c.prefetch_n = 1;
    c.capacity = 2;
    CHECK(run(t, c, r, &log));
    CHECK(r.prefetch_hits == 1 && r.prefetch_reads == 1 && r.wasted_prefetches == 0);
}

// Three layers, one expert per token, two slots: t0 (a, b, c), t1 (d, b, c), a=0 b=1 c=2 d=3.
// t0 has no previous record and reads on demand. At t1, layer 0 reads (0, d) on demand, evicting
// (1, b), then prefetches (1, b) from t0, evicting (2, c); layer 1 prefetches (2, c), evicting
// (0, d). With t0 the prompt's, the replay starts cold at t1 and t0 still guesses for it.
void test_previous_by_hand() {
    const Routes routes = {{{0}, {1}, {2}}, {{3}, {1}, {2}}};
    RouteTrace t = make_trace(3, 4, 1, routes);
    SimResult r;
    std::vector<uint32_t> log;
    CHECK(run(t, config(Policy::kLru, 2, PrefetchMode::kPrevious), r, &log));
    CHECK(r.accesses == 6 && r.hits == 0 && r.prefetch_hits == 2 && r.demand_misses == 4 && r.prefetch_reads == 2);
    CHECK((log == std::vector<uint32_t>{key(t, 0, 0), key(t, 1, 1), key(t, 2, 2), key(t, 0, 3)}));

    t = make_trace(3, 4, 1, routes, 1);
    CHECK(run(t, config(Policy::kLru, 2, PrefetchMode::kPrevious), r, &log));
    CHECK(r.tokens == 1 && r.accesses == 3 && r.prefetch_hits == 2 && r.demand_misses == 1 && r.prefetch_reads == 2);
    CHECK((log == std::vector<uint32_t>{key(t, 0, 3)}));
}

// Two layers, two experts per token, four slots, oracle: t0 (a b, x z), t1 (a b, x y) with a=0 b=1
// in layer 0 and x=0 y=1 z=2 in layer 1. At t1's layer 0 the list from its LRU end is (1, x),
// (1, z), (0, a), (0, b); the guess is x (cached) and y. Held, x stays and y's read evicts (1, z);
// unheld, as in the CUDA engine, y's read evicts x, which layer 1 then reads on demand.
void test_held_guesses_by_hand() {
    const RouteTrace t = make_trace(2, 4, 2, {{{0, 1}, {0, 2}}, {{0, 1}, {0, 1}}});
    SimResult r;
    std::vector<uint32_t> log;
    SimConfig c = config(Policy::kLru, 4, PrefetchMode::kOracle);
    CHECK(run(t, c, r, &log));
    CHECK((log == std::vector<uint32_t>{key(t, 1, 2)}));
    CHECK(r.hits == 3 && r.prefetch_hits == 3 && r.demand_misses == 2 && r.prefetch_reads == 3 && r.layers[1].demand_misses == 0);
    c.hold_guesses = false;
    CHECK(run(t, c, r, &log));
    CHECK((log == std::vector<uint32_t>{key(t, 1, 0), key(t, 1, 2)}));
    CHECK(r.hits == 2 && r.prefetch_hits == 3 && r.demand_misses == 3 && r.layers[1].demand_misses == 1);
}

// One layer, one expert per token, two slots: a b | a c b a, the first two records the prompt's.
//   skip:  a, c, b (evicts a), a (evicts c) all miss.
//   warm:  the prompt's a and b are read first and not counted; then a hits, c evicts b, b evicts
//          a, a evicts c.
//   count: the same replay with the prompt's two misses counted too.
// Belady's future starts at the first record replayed: warmed, c evicts a (next used at record 5)
// over b (at 4), so b hits as well.
void test_prefill_modes_by_hand() {
    const RouteTrace t = make_trace(1, 4, 1, {{{0}}, {{1}}, {{0}}, {{2}}, {{1}}, {{0}}}, 2);
    SimResult r;
    std::vector<uint32_t> log;
    SimConfig c = config(Policy::kLru, 2);
    CHECK(run(t, c, r, &log));
    CHECK(r.tokens == 4 && r.accesses == 4 && r.hits == 0 && r.demand_misses == 4 && r.evictions == 2);
    CHECK((log == std::vector<uint32_t>{0, 2}));

    c.prefill = PrefillMode::kWarm;
    CHECK(run(t, c, r, &log));
    CHECK(r.tokens == 4 && r.accesses == 4 && r.hits == 1 && r.demand_misses == 3 && r.stalled_layers == 3 && r.evictions == 3);
    CHECK((log == std::vector<uint32_t>{1, 0, 2}));
    c.warmup_tokens = 1;  // the warm-up follows the prompt: the counts start at c
    CHECK(run(t, c, r));
    CHECK(r.tokens == 3 && r.hits == 0 && r.demand_misses == 3 && r.evictions == 3);

    c.prefill = PrefillMode::kCount;
    c.warmup_tokens = 0;
    CHECK(run(t, c, r, &log));
    CHECK(r.tokens == 6 && r.accesses == 6 && r.hits == 1 && r.demand_misses == 5 && r.stalled_layers == 5 && r.evictions == 3);
    CHECK((log == std::vector<uint32_t>{1, 0, 2}));
    c.warmup_tokens = 2;  // counted from the first record: the prompt's two are the warm-up
    CHECK(run(t, c, r));
    CHECK(r.tokens == 4 && r.hits == 1 && r.demand_misses == 3 && r.evictions == 3);
    c.warmup_tokens = 5;
    CHECK(run(t, c, r));
    CHECK(r.tokens == 1 && r.hits == 0 && r.demand_misses == 1 && r.evictions == 1);

    c = config(Policy::kBelady, 2);
    c.prefill = PrefillMode::kWarm;
    CHECK(run(t, c, r, &log));
    CHECK(r.tokens == 4 && r.hits == 2 && r.demand_misses == 2 && r.evictions == 2);
    CHECK((log == std::vector<uint32_t>{0, 2}));

    // The tail policy's long parameters take over long_after positions after the first position
    // replayed: position 2 with the prompt's two records replayed, position 4 without them.
    const RouteTrace u = make_trace(1, 8, 2, {{{0, 1}}, {{0, 1}}, {{2, 3}}, {{1, 4}}, {{3, 2}}}, 2);
    c = config(Policy::kTail, 4);
    c.tail = TailParams{8, 128, 2, 8, 256};
    CHECK(run(u, c, r));
    CHECK(r.long_from_position == 4);
    c.prefill = PrefillMode::kWarm;
    CHECK(run(u, c, r, &log));
    CHECK(r.long_from_position == 2 && r.tokens == 3);
    CHECK((log == std::vector<uint32_t>{2, 4}));  // test_tail_scan_by_hand's evictions
}

void test_refusals() {
    RouteTrace t = make_trace(2, 4, 2, {{{0, 1}, {2, 3}}, {{1, 2}, {0, 3}}});
    SimResult r;
    std::string error;
    bool ok = simulate(t, config(Policy::kLru, 1), r, error);
    CHECK_REFUSED(ok, error, "capacity 1", "top_k 2");
    ok = simulate(t, config(Policy::kLru, 3, PrefetchMode::kOracle), r, error);
    CHECK_REFUSED(ok, error, "capacity 3", "2 guesses", "oracle");
    ok = simulate(t, config(Policy::kLru, 8, PrefetchMode::kLookahead, 2), r, error);
    CHECK_REFUSED(ok, error, "look-ahead");
    SimConfig c = config(Policy::kLru, 8);
    c.warmup_tokens = 2;
    ok = simulate(t, c, r, error);
    CHECK_REFUSED(ok, error, "warm-up of 2", "2 decode records");
    c.warmup_tokens = 0;
    c.policy = Policy::kTail;
    c.tail.time_constant = 0;
    ok = simulate(t, c, r, error);
    CHECK_REFUSED(ok, error, "time constants");

    add_lookahead(t);
    ok = simulate(t, config(Policy::kLru, 8, PrefetchMode::kLookahead, 0), r, error);
    CHECK_REFUSED(ok, error, "1..4", "not 0");
    ok = simulate(t, config(Policy::kLru, 9, PrefetchMode::kLookahead, 5), r, error);
    CHECK_REFUSED(ok, error, "1..4", "not 5");
    ok = simulate(t, config(Policy::kLru, 6, PrefetchMode::kLookahead, 4), r, error);
    CHECK(ok);

    // An invalid trace: the validator's message comes through.
    t.ids[1] = t.ids[0];
    ok = simulate(t, config(Policy::kLru, 8), r, error);
    CHECK_REFUSED(ok, error, "appears twice");
    t = make_trace(2, 4, 2, {{{0, 1}, {2, 3}}}, 1);
    ok = simulate(t, config(Policy::kLru, 8), r, error);
    CHECK_REFUSED(ok, error, "warm-up of 0", "0 decode records");
    // Replayed, the prompt's record still is not one to count, unless the mode counts it.
    c = config(Policy::kLru, 8);
    c.prefill = PrefillMode::kWarm;
    ok = simulate(t, c, r, error);
    CHECK_REFUSED(ok, error, "warm-up of 0", "0 decode records");
    c.prefill = PrefillMode::kCount;
    ok = simulate(t, c, r, error);
    CHECK(ok && r.tokens == 1 && r.demand_misses == 4);
    c.warmup_tokens = 1;
    ok = simulate(t, c, r, error);
    CHECK_REFUSED(ok, error, "warm-up of 1", "1 records to count");
    c.warmup_tokens = 0;
    c.prefill = static_cast<PrefillMode>(3);
    ok = simulate(t, c, r, error);
    CHECK_REFUSED(ok, error, "unknown prefill mode");
}

// ---- the reference: the same rules over a std::list, the engine's loop, a brute-force future ----

struct Reference {
    const RouteTrace &t;
    const SimConfig &c;
    uint32_t L, E, K;
    uint64_t first, rec = 0;
    uint32_t layer = 0;
    bool counting = false;
    std::list<uint32_t> lru;  // front: most recently used
    std::map<uint32_t, std::list<uint32_t>::iterator> where;
    std::set<uint32_t> pinned, busy;  // pinned: routed by the layer, or a cached guess held for the next
    uint64_t used = 0;
    std::vector<double> freq;
    double pos0 = 0, half = 0, long_from = 0;
    uint32_t tail = 0, long_after = 0;
    bool long_on = false;
    SimResult res;
    std::vector<uint32_t> evicted;

    Reference(const RouteTrace &trace, const SimConfig &config)
        : t(trace), c(config), L(trace.header.layers), E(trace.header.experts), K(trace.header.top_k),
          first(config.prefill == PrefillMode::kSkip ? trace.prefill_records : 0) {}

    bool routed(uint64_t r, uint32_t l, uint32_t e) const {
        const uint16_t *route = t.route(r, l);
        return std::find(route, route + K, e) != route + K;
    }
    // The first access to key after (rec, layer), as (record - first) x layers + layer.
    uint64_t next_use(uint32_t k) const {
        const uint32_t kl = k / E, e = k % E;
        for (uint64_t r = rec; r < t.records(); ++r) {
            if (r == rec && kl <= layer) continue;
            if (routed(r, kl, e)) return (r - first) * L + kl;
        }
        return UINT64_MAX;
    }
    std::list<uint32_t>::iterator pick() {
        auto best = lru.end();
        if (c.policy == Policy::kLru) {
            for (auto it = lru.end(); it != lru.begin();) {
                --it;
                if (!pinned.count(*it) && !busy.count(*it)) return it;
            }
            return best;
        }
        if (c.policy == Policy::kBelady) {
            uint64_t best_use = 0;
            for (auto it = lru.end(); it != lru.begin();) {
                --it;
                if (pinned.count(*it) || busy.count(*it)) continue;
                const uint64_t u = next_use(*it);
                if (best == lru.end() || u > best_use) best = it, best_use = u;
            }
            return best;
        }
        // core/evict_scan.cu evs_ref, without the slot pools and the WAVE pin.
        double best_f = 0;
        uint32_t seen = 0;
        for (auto it = lru.end(); it != lru.begin();) {
            --it;
            if (pinned.count(*it)) continue;
            if (long_on) {
                const double f = freq[*it];
                if (best != lru.end() && f >= best_f) {
                    if (++seen >= tail) break;
                    continue;
                }
                if (busy.count(*it)) continue;
                best = it, best_f = f;
                if (++seen >= tail || f == 0.0) break;
                continue;
            }
            if (busy.count(*it)) continue;
            const double f = tail > 0 ? freq[*it] : 0.0;
            if (best == lru.end() || f < best_f) best = it, best_f = f;
            if (++seen >= tail || f == 0.0) break;
        }
        return best;
    }
    bool insert(uint32_t k) {
        if (used < std::min<uint64_t>(c.capacity, static_cast<uint64_t>(L) * E)) {
            ++used;
        } else {
            auto victim = pick();
            if (victim == lru.end()) return false;
            evicted.push_back(*victim);
            if (counting) ++res.evictions;
            where.erase(*victim);
            lru.erase(victim);
        }
        lru.push_front(k);
        where[k] = lru.begin();
        return true;
    }
    void to_front(uint32_t k) {
        lru.erase(where[k]);
        lru.push_front(k);
        where[k] = lru.begin();
    }
    std::vector<uint32_t> guess() const {
        std::vector<uint32_t> g;
        if (c.prefetch == PrefetchMode::kOracle) {
            g.assign(t.route(rec, layer + 1), t.route(rec, layer + 1) + K);
        } else if (c.prefetch == PrefetchMode::kPrevious) {
            if (rec > 0) g.assign(t.route(rec - 1, layer + 1), t.route(rec - 1, layer + 1) + K);
        } else {
            // The top n of score + bias, ties to the lower id, by repeated selection.
            const float *s = t.lookahead(rec, layer, 1);
            const float *b = t.header.bias.data() + static_cast<uint64_t>(layer + 1) * E;
            std::vector<char> taken(E, 0);
            for (uint32_t i = 0; i < c.prefetch_n; ++i) {
                int best = -1;
                for (uint32_t e = 0; e < E; ++e)
                    if (!taken[e] && (best < 0 || s[e] + b[e] > s[best] + b[best])) best = static_cast<int>(e);
                taken[best] = 1;
                g.push_back(static_cast<uint32_t>(best));
            }
        }
        return g;
    }

    bool run() {
        res.config = c;
        res.layers.assign(L, LayerSimStats{});
        if (c.policy == Policy::kTail) {
            freq.assign(static_cast<uint64_t>(L) * E, 0.0);
            tail = c.tail.tail;
            half = c.tail.time_constant;
            long_after = tail > 0 ? c.tail.long_after : 0;
            long_from = static_cast<double>(t.position(first));
        }
        std::vector<uint32_t> pending;
        for (rec = first; rec < t.records(); ++rec) {
            // The warm-up is taken from the decode records, or with kCount from every record.
            counting = c.prefill == PrefillMode::kCount
                           ? rec >= c.warmup_tokens
                           : t.kind(rec) == RecordKind::kDecode && rec - t.prefill_records >= c.warmup_tokens;
            res.tokens += counting;
            const double pos = static_cast<double>(t.position(rec));
            for (layer = 0; layer < L; ++layer) {
                LayerSimStats &ls = res.layers[layer];
                pinned.clear();
                busy.clear();
                std::set<uint32_t> prefetched(pending.begin(), pending.end());
                for (uint32_t k : pending) {
                    if (routed(rec, layer, k % E)) continue;
                    ls.wasted_prefetches += counting;
                    if (c.demote_wrong && c.policy != Policy::kBelady) {
                        lru.erase(where[k]);
                        lru.push_back(k);
                        where[k] = std::prev(lru.end());
                    }
                }
                pending.clear();
                const uint16_t *route = t.route(rec, layer);
                std::vector<char> hit(K, 0);
                for (uint32_t i = 0; i < K; ++i) {
                    const uint32_t k = layer * E + route[i];
                    if (!where.count(k)) continue;
                    hit[i] = 1;
                    if (counting) ++(prefetched.count(k) ? ls.prefetch_hits : ls.hits);
                    to_front(k);
                    pinned.insert(k);
                }
                if (c.policy == Policy::kTail) {
                    if (long_after > 0 && !long_on && pos - long_from >= long_after) {
                        const double f = exp(-(pos - pos0) / half);
                        for (double &v : freq) v *= f;
                        pos0 = pos;
                        long_on = true;
                        tail = c.tail.long_tail;
                        half = c.tail.long_time_constant;
                        res.long_from_position = static_cast<int64_t>(pos);
                    }
                    if ((pos - pos0) / half > 600) {
                        const double f = exp(-(pos - pos0) / half);
                        for (double &v : freq) v *= f;
                        pos0 = pos;
                    }
                    for (uint32_t i = 0; i < K; ++i) freq[layer * E + route[i]] += exp((pos - pos0) / half);
                }
                // moe_sched.cu's loop over routed_all through expert(): each rank in turn, a hit
                // spliced to the front again, a miss read into take_slot's slot and pushed there
                bool stalled = false;
                for (uint32_t i = 0; i < K; ++i) {
                    const uint32_t k = layer * E + route[i];
                    if (hit[i]) {
                        to_front(k);
                        continue;
                    }
                    if (!insert(k)) return false;
                    pinned.insert(k);
                    ls.demand_misses += counting;
                    stalled = true;
                }
                res.stalled_layers += counting && stalled;
                if (c.prefetch == PrefetchMode::kNone || layer + 1 >= L) continue;
                const std::vector<uint32_t> g = guess();
                if (c.hold_guesses)
                    for (uint32_t e : g)
                        if (where.count((layer + 1) * E + e)) pinned.insert((layer + 1) * E + e);
                for (uint32_t e : g) {
                    const uint32_t k = (layer + 1) * E + e;
                    if (where.count(k)) continue;
                    if (!insert(k)) return false;
                    busy.insert(k);
                    pending.push_back(k);
                    res.layers[layer + 1].prefetch_reads += counting;
                }
            }
        }
        for (const LayerSimStats &ls : res.layers) {
            res.hits += ls.hits;
            res.prefetch_hits += ls.prefetch_hits;
            res.demand_misses += ls.demand_misses;
            res.prefetch_reads += ls.prefetch_reads;
            res.wasted_prefetches += ls.wasted_prefetches;
        }
        res.accesses = res.tokens * L * K;
        return true;
    }
};

bool same_result(const SimResult &a, const SimResult &b) {
    if (a.tokens != b.tokens || a.accesses != b.accesses || a.hits != b.hits || a.prefetch_hits != b.prefetch_hits ||
        a.demand_misses != b.demand_misses || a.stalled_layers != b.stalled_layers || a.prefetch_reads != b.prefetch_reads ||
        a.wasted_prefetches != b.wasted_prefetches || a.evictions != b.evictions || a.long_from_position != b.long_from_position ||
        a.layers.size() != b.layers.size())
        return false;
    for (size_t l = 0; l < a.layers.size(); ++l) {
        const LayerSimStats &x = a.layers[l], &y = b.layers[l];
        if (x.hits != y.hits || x.prefetch_hits != y.prefetch_hits || x.demand_misses != y.demand_misses ||
            x.prefetch_reads != y.prefetch_reads || x.wasted_prefetches != y.wasted_prefetches)
            return false;
    }
    return true;
}

// What holds for every run whatever the policy.
void check_invariants(const RouteTrace &t, const SimResult &r) {
    CHECK(r.hits + r.prefetch_hits + r.demand_misses == r.accesses);
    for (size_t l = 0; l < r.layers.size(); ++l) {
        const LayerSimStats &ls = r.layers[l];
        CHECK(ls.prefetch_reads == ls.prefetch_hits + ls.wasted_prefetches);
        CHECK(ls.hits + ls.prefetch_hits + ls.demand_misses == r.tokens * t.header.top_k);
        if (r.config.prefetch == PrefetchMode::kOracle && l > 0) {
            CHECK(ls.wasted_prefetches == 0);
            if (r.config.hold_guesses) CHECK(ls.demand_misses == 0);
        }
        if (l == 0) CHECK(ls.prefetch_reads == 0);
    }
    CHECK(r.stalled_layers <= r.demand_misses);
}

uint64_t g_rng = 0x9e3779b97f4a7c15ull;
uint32_t next_random() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return static_cast<uint32_t>(g_rng >> 11);
}

// A synthetic trace with look-ahead scores on a coarse grid (so the guesses tie often) and a
// small bias.
RouteTrace random_trace(uint32_t layers, uint32_t experts, uint32_t top_k, uint64_t prefill, uint64_t decode, uint64_t seed) {
    SynthOptions o;
    o.layers = layers;
    o.experts = experts;
    o.top_k = top_k;
    o.prefill_tokens = prefill;
    o.decode_tokens = decode;
    o.seed = seed;
    o.reuse = 0.4;
    RouteTrace t;
    std::string error;
    if (!make_synthetic_trace(o, t, error)) {
        fprintf(stderr, "make_synthetic_trace: %s\n", error.c_str());
        ++g_failures;
        return t;
    }
    t.header.first_position = 7;
    add_lookahead(t);
    for (uint64_t r = 0; r < t.records(); ++r)
        for (uint32_t l = 0; l + 1 < layers; ++l)
            for (uint32_t e = 0; e < experts; ++e) set_score(t, r, l, e, static_cast<float>(next_random() % 5));
    for (float &b : t.header.bias) b = static_cast<float>(next_random() % 3) * 0.5f;
    return t;
}

void test_against_reference() {
    struct Shape {
        uint32_t layers, experts, top_k;
        uint64_t prefill, decode, seed;
    };
    const Shape shapes[] = {{4, 12, 3, 2, 60, 1}, {3, 9, 2, 0, 70, 2}, {5, 8, 1, 1, 50, 3}, {4, 10, 2, 13, 50, 4}};
    const TailParams tails[] = {{3, 4, 25, 6, 9}, {0, 128, 1024, 2560, 256}, {50, 128, 0, 0, 1}, {2, 0.04, 30, 1, 0.08}};
    int runs = 0, matched = 0;
    for (const Shape &s : shapes) {
        const RouteTrace t = random_trace(s.layers, s.experts, s.top_k, s.prefill, s.decode, s.seed);
        const uint32_t keys = s.layers * s.experts;
        for (Policy p : {Policy::kLru, Policy::kTail, Policy::kBelady})
            for (auto [m, n] : {std::pair<PrefetchMode, uint32_t>{PrefetchMode::kNone, 0}, {PrefetchMode::kOracle, 0},
                                {PrefetchMode::kPrevious, 0}, {PrefetchMode::kLookahead, 1}, {PrefetchMode::kLookahead, 4}})
                for (uint32_t cap : {s.top_k + 4, keys / 3, keys / 2, keys - 2, keys + 5})
                    for (int variant = 0; variant < (p == Policy::kTail ? 8 : p == Policy::kLru ? 4 : 2); ++variant) {
                        // demotion and held guesses on and off together (belady ignores demotion), warm-up 0
                        // and 11, for tail each parameter set, and the three prefill modes in turn
                        SimConfig c = config(p, cap, m, n);
                        c.prefill = static_cast<PrefillMode>(runs % 3);
                        c.demote_wrong = c.hold_guesses = variant % 2 == 0;
                        c.warmup_tokens = (p == Policy::kBelady ? variant : (variant / 2) % 2) ? 11 : 0;
                        c.tail = tails[p == Policy::kTail ? variant / 2 : 0];
                        SimResult got;
                        std::vector<uint32_t> got_log;
                        std::string error;
                        if (!simulate(t, c, got, error, &got_log)) {
                            fprintf(stderr, "FAIL: %s %s:%u capacity %u refused: %s\n", policy_name(p), prefetch_name(m), n, cap,
                                    error.c_str());
                            ++g_failures;
                            continue;
                        }
                        Reference ref(t, c);
                        const bool ref_ok = ref.run();
                        ++g_checks;
                        if (ref_ok && same_result(got, ref.res) && got_log == ref.evicted) {
                            ++matched;
                        } else {
                            ++g_failures;
                            fprintf(stderr,
                                    "FAIL: shape %u/%u/%u, %s %s:%u, capacity %u, variant %d: the simulator and the reference differ "
                                    "(hits %llu vs %llu, demand %llu vs %llu, evictions %zu vs %zu)\n",
                                    s.layers, s.experts, s.top_k, policy_name(p), prefetch_name(m), n, cap, variant,
                                    static_cast<unsigned long long>(got.hits), static_cast<unsigned long long>(ref.res.hits),
                                    static_cast<unsigned long long>(got.demand_misses),
                                    static_cast<unsigned long long>(ref.res.demand_misses), got_log.size(), ref.evicted.size());
                        }
                        check_invariants(t, got);
                        ++runs;
                    }
    }
    printf("  %d of %d runs matched the reference\n", matched, runs);
}

// Belady is optimal for demand reads: no policy misses less with prefetch none.
void test_belady_bound() {
    for (uint64_t seed = 10; seed < 16; ++seed) {
        const RouteTrace t = random_trace(4, 16, 4, 0, 120, seed);
        for (uint32_t cap : {6u, 12u, 24u, 40u}) {
            SimResult b, x;
            CHECK(run(t, config(Policy::kBelady, cap), b));
            for (Policy p : {Policy::kLru, Policy::kTail}) {
                SimConfig c = config(p, cap);
                c.tail = TailParams{5, 8, 0, 0, 1};
                CHECK(run(t, c, x));
                CHECK(b.demand_misses <= x.demand_misses);
            }
        }
    }
}

// With one expert per token, demand-only LRU is the stack model: an access hits exactly when its
// reuse distance (trace_stats.h) is below the capacity. A power-of-two capacity ends a bucket.
// With more, a layer touches its cached routes before reading its misses, so it hits at least as
// many: the distance counts the route's earlier ranks, which cannot evict a later rank's hit.
void test_lru_matches_reuse_distance() {
    // One layer, two experts per token, two slots: {0, 1}, {2, 0}. Expert 0's second access has
    // distance 2 (1, then 2 of its own route), not below 2, and still hits: 2's read evicts 1.
    {
        const RouteTrace t = make_trace(1, 4, 2, {{{0, 1}}, {{2, 0}}});
        const TraceStats st = compute_trace_stats(t);
        uint64_t below = 0, distance_2 = 0;
        for (const ReuseBucket &b : st.reuse_distance) {
            if (b.to <= 2) below += b.count;
            if (b.from <= 2 && 2 < b.to) distance_2 += b.count;
        }
        SimResult r;
        CHECK(run(t, config(Policy::kLru, 2), r));
        CHECK(below == 0 && distance_2 == 1 && st.cold_accesses == 3);
        CHECK(r.hits == 1);
    }
    for (uint32_t top_k : {1u, 4u}) {
        const RouteTrace t = random_trace(4, 16, top_k, 3, 300, 21);
        const TraceStats st = compute_trace_stats(t);
        for (uint32_t cap : {4u, 8u, 16u, 32u}) {
            uint64_t below = 0;
            for (const ReuseBucket &b : st.reuse_distance)
                if (b.to <= cap) below += b.count;
            SimResult r;
            CHECK(run(t, config(Policy::kLru, cap), r));
            CHECK(top_k == 1 ? r.hits == below : r.hits >= below);
            CHECK(r.accesses == st.accesses);
        }
    }
}

void test_deterministic_and_report() {
    const RouteTrace t = random_trace(4, 12, 3, 2, 60, 5);
    SimConfig c = config(Policy::kTail, 20, PrefetchMode::kLookahead, 4);
    c.tail = TailParams{3, 4, 25, 6, 9};
    SimResult a, b;
    std::vector<uint32_t> la, lb;
    CHECK(run(t, c, a, &la) && run(t, c, b, &lb));
    CHECK(same_result(a, b) && la == lb);
    const std::string j = sim_report_json(t, {a, b});
    CHECK(j.find("\"schema\": \"stbl-cache-sim\"") != std::string::npos);
    CHECK(j.find("\"policy\": \"tail\"") != std::string::npos && j.find("\"long_from_position\": 34") != std::string::npos);
    CHECK(j.find("\"prefetch\": \"lookahead\"") != std::string::npos && j.find("\"prefetch_n\": 4") != std::string::npos);
    // a run that skips the prompt reports no prefill mode, as before; the other two name theirs
    CHECK(j.find("\"prefill\"") == std::string::npos);
    c.prefill = PrefillMode::kWarm;
    CHECK(run(t, c, b));
    CHECK(b.tokens == a.tokens && sim_report_json(t, {b}).find("\"prefill\": \"warm\",\n      \"warmup_tokens\": 0") != std::string::npos);
    c.prefill = PrefillMode::kCount;
    CHECK(run(t, c, b));
    CHECK(b.tokens == a.tokens + t.prefill_records && sim_report_json(t, {b}).find("\"prefill\": \"count\"") != std::string::npos);

    // belady never demotes, whatever demote_wrong says, and the oracle reads top_k guesses
    SimResult o;
    CHECK(run(t, config(Policy::kBelady, 20, PrefetchMode::kOracle), o));
    const std::string jo = sim_report_json(t, {o});
    CHECK(jo.find("\"demote_wrong\": false") != std::string::npos && jo.find("\"hold_guesses\": true") != std::string::npos);
    CHECK(jo.find("\"prefetch_n\": 3") != std::string::npos && jo.find("\"tail\":") == std::string::npos);
    // the rates as the run computes them, the oracle's prefetch hits in covered_rate only
    char rates[128];
    snprintf(rates, sizeof rates, "\"hit_rate\": %.6f,\n      \"covered_rate\": %.6f,", o.hit_rate(), o.covered_rate());
    CHECK(o.prefetch_hits > 0 && jo.find(rates) != std::string::npos);

    // A trace's strings are bytes and the report is UTF-8, as in trace_tool's stats.
    RouteTrace u = t;
    u.header.workload = "caf\xe9 \"\xe2\x82\xac\"";
    CHECK(sim_report_json(u, {o}).find("\"workload\": \"caf\\ufffd \\\"\xe2\x82\xac\\\"\"") != std::string::npos);
}

// The command line tests' trace with look-ahead scores: 4 layers of 32 experts, top-4, 230 decode
// records, enough for the sweep's default look-ahead modes (up to 28 guesses) and warm-up (200).
bool write_lookahead_trace(const std::string &dir) {
    const RouteTrace t = random_trace(4, 32, 4, 2, 230, 31);
    std::string error;
    if (!write_route_trace(dir + "/sim-lookahead.trace", t, error)) {
        fprintf(stderr, "write_route_trace: %s\n", error.c_str());
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    const bool tmp = argc == 3 && strcmp(argv[1], "--tmp") == 0;
    if (argc != 1 && !tmp) {
        fprintf(stderr, "usage: test_sim [--tmp DIR]\n");
        return 2;
    }
    {
        // The prompt warms 0 and 1. The first decode union must pin both hits
        // before it installs 2. The last, partial window needs only 3.
        const auto t = make_trace(1, 4, 2, {{{0, 1}}, {{2, 1}}, {{0, 2}}, {{3, 0}}}, 1);
        ForwardStats r;
        std::string why;
        CHECK(simulate_forwards(t, 2, 3, r, why));
        CHECK(r.windows == 2 && r.pairs == 6 && r.unique == 5 && r.misses == 2 && r.peak == 3);
        CHECK(!simulate_forwards(t, 2, 2, r, why));
        CHECK(!simulate_forwards(t, 9, 4, r, why));
        CHECK(!simulate_forwards(t, 0, 4, r, why));
        CHECK(simulate_forwards(t, 1, 3, r, why));
        CHECK(r.windows == 3 && r.unique == 6 && r.misses == 2);
    }
    test_lru_and_belady_by_hand();
    test_tail_scan_by_hand();
    test_derived_tail();
    test_pins_by_hand();
    test_rank_order_recency_by_hand();
    test_oracle_by_hand();
    test_lookahead_by_hand();
    test_previous_by_hand();
    test_held_guesses_by_hand();
    test_prefill_modes_by_hand();
    test_refusals();
    test_against_reference();
    test_belady_bound();
    test_lru_matches_reuse_distance();
    test_deterministic_and_report();
    if (tmp && !write_lookahead_trace(argv[2])) ++g_failures;
    if (g_failures) {
        fprintf(stderr, "%d of %d checks failed\n", g_failures, g_checks);
        return 1;
    }
    printf("cache simulator tests passed (%d checks)\n", g_checks);
    return 0;
}
