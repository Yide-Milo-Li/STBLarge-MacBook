// Cold and warm prefill on the threaded cache. The two bytes
// of each test slot stand in for the two independently checked F11 blocks.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/crc32c.h"
#include "models/qwen4_moe/metal/prefill_retention.h"
#include "models/qwen4_moe/metal/reference/prefill.h"

namespace {

using namespace stbl::metal::cache;
using namespace stbl::models::qwen4_moe::metal;
namespace pf = reference::prefill;
using Recency = ExpertCache::Recency;

constexpr uint32_t layers = 4, experts = 8, ranks = 2, capacity = 16, width = 4;
constexpr uint32_t prompt = 41, span = 16, window = 128;

void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

CacheConfig config() {
    CacheConfig cfg;
    cfg.layers = layers;
    cfg.experts = cfg.top_k = experts;
    cfg.capacity = capacity;
    cfg.slot_bytes = 2;
    cfg.readers = 2;
    cfg.pinned_routes = 2;
    return cfg;
}

uint32_t id(ExpertKey key) { return uint32_t(key.ordinal(layers)) * experts + key.expert; }

bool seed_unchanged(PrefillRetention &policy, const ExpertCache &cache, bool expected) {
    const auto snapshot = [&] {
        std::array<uint64_t, capacity> order{};
        const auto n = cache.manifest(order.data(), order.size());
        const auto s = cache.stats();
        return std::make_tuple(order, n, cache.free_slots(), s.lookups, s.hits, s.demand_misses, s.loads,
                               s.failed_loads, s.evictions, s.read_bytes, s.prefetch_reads, s.prefetch_hits,
                               s.draft_hits, s.draft_misses, s.quarantined_slots, s.peak_pinned_slots);
    };
    const auto before = snapshot();
    return policy.seed(cache) == expected && snapshot() == before;
}

struct Host final : SlotCatalog, ByteSource, SlotBinder {
    uint8_t bytes[capacity * 2] = {};
    std::atomic<uint32_t> corrupt{kNoSlot}, source_reads{0};
    std::vector<uint32_t> misses, victims;
    std::vector<uint64_t> chunked_order;
    bool probe_seed = false;
    std::unique_ptr<ExpertCache> cache;
    // Every host made now can count uses in decode. Nothing may change for a prompt.
    static inline bool counting = false;

    explicit Host(CacheConfig cfg = config()) {
        std::string why;
        auto policy = counting ? make_fade_policy(cfg.layers + cfg.mtp_layers, cfg.experts) : make_lru_policy();
        if (!ExpertCache::create(cfg, bytes, sizeof bytes, *this, *this, *this, std::move(policy), cache, why))
            throw std::runtime_error(why);
        cache->set_eviction_log(&victims);
    }
    ~Host() { cache->drain(); }

    bool locate(const ExpertKey &key, SlotSource &out, std::string &) const override {
        out.file = uint32_t(key.ordinal(layers));
        out.offset = 2 * key.expert;
        const uint8_t data[] = {uint8_t(out.file), uint8_t(key.expert)};
        for (uint32_t b = 0; b < 2; ++b) out.blocks[b] = {b, 1, stblcrc::crc32c(0, data + b, 1)};
        return true;
    }

    bool rejects_seed() const {
        PrefillRetention trial(cache->config(), ranks, capacity - width);
        return seed_unchanged(trial, *cache, false);
    }

    // Both callbacks run outside the cache lock. Probe unready slots here
    // so the test never races the reader or relies on a sleep.
    int64_t read_at(uint32_t file, uint64_t offset, uint8_t *dst, uint64_t n, std::string &error) override {
        ++source_reads;
        const auto key = ExpertKey::from_ordinal(layers, file, uint32_t(offset / 2));
        if (probe_seed && !rejects_seed()) {
            error = "seed accepted or changed a cache with an active read";
            return -1;
        }
        if (n != 2 || cache->set_recency(key, Recency::kMostRecent)) {
            error = "bad read size or reordered a reading slot";
            return -1;
        }
        dst[0] = file;
        dst[1] = key.expert ^ (id(key) == corrupt);
        return 2;
    }
    std::string name(uint32_t) const override { return "tiny store"; }
    bool bind(const BlockBinding &b, std::string &) override {
        return (!probe_seed || rejects_seed()) && !cache->set_recency(b.key, Recency::kLeastRecent) &&
               bytes[b.buffer_offset] == (b.block ? b.key.expert : b.key.ordinal(layers));
    }

    void unpinned() const {
        for (uint32_t i = 0; i < capacity; ++i) {
            const auto s = cache->slot(i);
            check(!s.pins && !s.waiters && !s.holds, "leaked slot reference");
        }
    }
    std::vector<uint64_t> ready() const {
        unpinned();
        std::vector<uint64_t> keys(capacity);
        keys.resize(cache->manifest(keys.data(), capacity));
        check(keys.size() + cache->free_slots() == capacity, "incomplete READY order");
        return keys;
    }
};

struct Batch {
    Host &host;
    RouteLease lease;
    ~Batch() { if (!lease.empty()) host.cache->release(lease); }
    void start(const ExpertKey *keys, uint32_t count) {
        std::string why;
        if (!host.cache->acquire(keys, count, lease, why)) throw std::runtime_error(why);
        for (const auto &s : lease.slots()) host.misses.push_back(s.cached ? kNoSlot : id(s.key));
    }
    void wait() {
        std::string why;
        if (host.cache->wait(lease, 5000, why) != WaitResult::kReady) throw std::runtime_error(why);
    }
};

void replay(Host &h, uint32_t first, uint32_t count, uint32_t step,
            PrefillRetention *retain = nullptr, bool pipeline = false) {
    ModelShape s;
    s.qsa.resize(layers);
    s.experts = experts;
    s.top_k = ranks;
    for (uint32_t p = first; p < first + count; p += step) {
        std::vector<RouteSelection> rows(std::min(step, first + count - p));
        for (uint32_t l = 0; l < layers; ++l) {
            // Each full tile revisits experts in a different order from their
            // first touches. The final partial tile can change the survivor set.
            for (uint32_t j = 0; j < rows.size(); ++j)
                rows[j] = {ranks, {(p + j + 3 * l) % experts, (3 * (p + j) + l + 1) % experts}};
            ExpertKey keys[experts];
            Batch current{h, {}};
            if (step <= kForwardWidth) {
                uint32_t n = 0;
                for (const auto &g : forward_routes(rows.data(), rows.size())) {
                    keys[n++] = {0, l, g.id};
                    // An unbounded LRU also gives the expected order of any
                    // residents beyond the capacity of the chunked control.
                    const uint64_t key = (uint64_t{l} << 32) | g.id;
                    auto &order = h.chunked_order;
                    auto it = std::find(order.begin(), order.end(), key);
                    if (it != order.end()) order.erase(it);
                    order.insert(order.begin(), key);
                }
                current.start(keys, n);
                current.wait();
                continue;
            }
            if (retain) retain->observe(l, p, rows);
            std::vector<reference::PrefillSlot> slots(experts);
            for (uint32_t e = 0; e < experts; ++e) {
                slots[e].key = {0, l, e};
                slots[e].last_use = h.cache->find(slots[e].key) != kNoSlot;
            }
            pf::schedule(s, l, 1, rows, slots, pipeline ? experts : width,
                         [&](const pf::Group *groups, size_t n, const pf::Pair *) {
                for (size_t i = 0; i < n; ++i) keys[i] = {0, l, groups[i].id};
                const auto start = [&](Batch &batch, size_t first) {
                    const auto size = std::min<size_t>(width, n - first);
                    const auto absent = std::count_if(groups + first, groups + first + size, [](auto &g) { return !g.hit; });
                    if (retain) retain->prepare(*h.cache, absent);
                    batch.start(keys + first, size);
                };
                start(current, 0);
                for (size_t i = 0; i < n; i += width) {
                    current.wait();
                    Batch ahead{h, {}};
                    const auto next = i + width;
                    if (next < n) start(ahead, next);
                    if (retain) retain->completed(current.lease);
                    h.cache->release(current.lease);
                    std::swap(current.lease, ahead.lease);
                }
            });
        }
    }
}

uint64_t reads(const Host &h) {
    const auto stats = h.cache->stats();
    check(!stats.failed_loads && stats.loads == h.source_reads && stats.loads == stats.demand_misses &&
          stats.read_bytes == 2 * stats.loads && stats.lookups == stats.hits + stats.demand_misses, "read accounting mismatch");
    return stats.demand_misses;
}

void compare(bool pipeline) {
    Host chunked, plain, retained;
    replay(chunked, 0, prompt, kForwardWidth);
    replay(plain, 0, prompt, span, nullptr, pipeline);
    PrefillRetention policy(config(), ranks, PrefillRetention::target_slots(config(), ranks, width, pipeline));
    replay(retained, 0, prompt, span, &policy, pipeline);
    const auto target = chunked.ready(), before = retained.ready();
    const auto missing = std::count_if(target.begin(), target.end(), [&](auto k) {
        return std::find(before.begin(), before.end(), k) == before.end();
    });
    const auto start = retained.cache->stats();
    std::vector<uint64_t> expected;
    for (auto k : chunked.chunked_order)
        if (std::find(before.begin(), before.end(), k) != before.end()) expected.push_back(k);
    const auto gaps = policy.restore(*retained.cache);
    check(gaps > 0 && gaps == missing && retained.ready() == expected, "incorrect cache handoff");
    check(reads(retained) == start.demand_misses && retained.cache->stats().lookups == start.lookups &&
          start.lookups == plain.cache->stats().lookups, "handoff issued an extra lookup");
    check(reads(retained) < reads(plain) && reads(retained) < reads(chunked), "no prefill savings");
    std::printf("%s prefill reads: chunked %u, layer %u, retained %u (%u handoff gaps)\n",
                pipeline ? "pipeline" : "serial", chunked.source_reads.load(), plain.source_reads.load(), retained.source_reads.load(), gaps);
    uint32_t extra = 0;
    for (uint32_t p : {prompt, prompt + window}) {
        for (auto *h : {&chunked, &plain, &retained}) {
            h->misses.clear();
            h->victims.clear();
            replay(*h, p, window, 1);
        }
        check(!chunked.victims.empty() && retained.misses.size() == chunked.misses.size(), "missing decode lookups");
        for (size_t i = 0; i < retained.misses.size(); ++i)
            extra += retained.misses[i] != kNoSlot && chunked.misses[i] == kNoSlot;
        check(extra <= gaps && retained.ready() == chunked.ready(), "decode cache failed to converge");
        if (p != prompt)
            check(retained.misses == chunked.misses && retained.victims == chunked.victims, "steady decode changed");
    }
    check(reads(retained) < reads(plain) && reads(retained) < reads(chunked), "decode erased prefill savings");
}

void warm(Host &h, const std::vector<uint64_t> &keys) {
    std::string why;
    if (h.cache->warm(keys.data(), int(keys.size()), why) != int(keys.size())) throw std::runtime_error("warm: " + why);
    check(h.ready() == keys && h.source_reads == keys.size(), "wrong initial warm order");
}

void wide_history() {
    Host h;
    warm(h, {0, 1, 2, 3});
    PrefillRetention policy(config(), ranks, capacity - width);
    check(policy.seed(*h.cache), "warm order unavailable");
    // Consecutive tiles straddle a 32-bit timestamp wrap.
    constexpr uint64_t position = (uint64_t{1} << 32) / (layers * ranks);
    policy.observe(0, position - kForwardWidth, {{ranks, {0, 1}}});
    policy.observe(0, position, {{ranks, {2, 3}}});
    check(!policy.restore(*h.cache) && h.ready() == std::vector<uint64_t>{3, 2, 1, 0},
          "handoff truncated the absolute timestamp");
}

void equal_priority() {
    auto cfg = config();
    cfg.layers = 2;
    cfg.experts = capacity;
    Host h(cfg);
    std::vector<uint64_t> initial;
    for (uint32_t i = capacity; i--;) initial.push_back((1ull << 32) | i);
    warm(h, initial);
    PrefillRetention policy(cfg, 1, capacity - 1);
    check(policy.seed(*h.cache), "warm order unavailable");

    // Expert 1 is used seven times, so its one-slot lease comes first.
    // Its stamp (16 + 2) ties the next warm victim's rank (2 + 16).
    std::vector<RouteSelection> rows(kForwardWidth, RouteSelection{1, {1}});
    rows.front().expert_ids[0] = 0;
    policy.observe(0, 0, rows);
    for (uint32_t expert : {1u, 0u}) {
        const ExpertKey key{0, 0, expert};
        Batch batch{h, {}};
        policy.prepare(*h.cache, 1);
        batch.start(&key, 1);
        batch.wait();
        policy.completed(batch.lease);
    }
    check(h.victims == std::vector<uint32_t>{capacity, 1}, "equal priority did not evict the lower key");
}

// Reads for a layer whose tiles are not all routed yet take the oldest experts of the other layers, later
// layers by the same progress. The layer's own stay until its routes are known.
void reads_ahead() {
    auto cfg = config();
    cfg.layers = 3;
    cfg.experts = cfg.top_k = capacity;
    cfg.pinned_routes = 1;
    Host h(cfg);
    constexpr uint64_t row = uint64_t{1} << 32;
    std::vector<uint64_t> initial;  // most recent first, so the layer's own experts 0 and 1 are the oldest
    for (uint32_t e = 0; e < 7; ++e) initial.push_back(e), initial.push_back(2 * row + e);
    initial.push_back(row);
    initial.push_back(row + 1);
    warm(h, initial);
    PrefillRetention policy(cfg, 1, capacity - width);
    check(policy.seed(*h.cache), "warm order unavailable");
    policy.begin(1, kForwardWidth);
    std::vector<uint32_t> expected;
    for (uint32_t layer : {0, 2})
        for (uint32_t e = 7; e--;) expected.push_back(layer * capacity + e);
    Batch reads[14] = {{h, {}}, {h, {}}, {h, {}}, {h, {}}, {h, {}}, {h, {}}, {h, {}},
                       {h, {}}, {h, {}}, {h, {}}, {h, {}}, {h, {}}, {h, {}}, {h, {}}};
    for (uint32_t i = 0; i < 14; ++i) {
        const ExpertKey key{0, 1, i + 2};
        check(policy.prepare_ahead(*h.cache), "no victim for a read ahead");
        reads[i].start(&key, 1);
        reads[i].wait();
    }
    check(h.victims == expected, "a read ahead evicted out of order");
    check(!policy.prepare_ahead(*h.cache) && h.victims == expected, "a read ahead may evict an expert of its own layer");

    // Expert 0 is a hit after all and expert 1 is not. Only then may the latter go.
    std::vector<RouteSelection> rows(kForwardWidth);
    for (uint32_t j = 0; j < rows.size(); ++j) rows[j] = {1, {j ? j + 1 : 0}};
    policy.observe(1, 0, rows);
    for (auto &read : reads) h.cache->release(read.lease);
    policy.prepare(*h.cache, 1);
    const ExpertKey next{0, 2, 9};
    Batch batch{h, {}};
    batch.start(&next, 1);
    batch.wait();
    expected.push_back(capacity + 1);
    check(h.victims == expected, "a routed layer kept an unused expert");
}

void warm_handoff(bool pipeline, uint32_t count) {
    auto cfg = config();
    cfg.mtp_layers = 1;
    Host chunked(cfg), retained(cfg);
    const uint64_t draft = uint64_t{layers} << 32;
    std::vector<uint64_t> keys{draft | 3, 0, (2ull << 32) | 5, draft | 1, 1, (1ull << 32) | 3};
    // One position leaves old main and draft keys resident. A multi-span
    // prompt starts with no free slots and must make room for its first misses.
    if (count > 1) {
        for (uint32_t e = 0; e < 5; ++e) {
            keys.push_back((2ull << 32) | e);
            keys.push_back((3ull << 32) | e);
        }
    }
    // Distinguish the cache's current recency order from its slot allocation order.
    for (auto *h : {&chunked, &retained}) {
        warm(*h, keys);
        check(h->cache->set_recency({0, 2, 5}, Recency::kMostRecent), "could not promote a warm key");
    }
    chunked.chunked_order = chunked.ready();
    check(chunked.chunked_order != keys && chunked.chunked_order == retained.ready(), "unequal warm controls");
    PrefillRetention policy(cfg, ranks, PrefillRetention::target_slots(cfg, ranks, width, pipeline));
    check(seed_unchanged(policy, *retained.cache, true), "seed changed the warm cache");
    replay(chunked, 0, count, kForwardWidth);
    replay(retained, 0, count, span, &policy, pipeline);
    const auto target = chunked.ready(), before = retained.ready();
    std::vector<uint64_t> expected;
    for (auto k : chunked.chunked_order)
        if (std::find(before.begin(), before.end(), k) != before.end()) expected.push_back(k);
    const auto missing = std::count_if(target.begin(), target.end(), [&](auto k) {
        return std::find(before.begin(), before.end(), k) == before.end();
    });
    const auto start = retained.cache->stats();
    const auto gaps = policy.restore(*retained.cache);
    check(gaps == missing && retained.ready() == expected, "warm handoff lost a survivor or its order");
    check(retained.cache->stats().lookups == start.lookups && retained.source_reads == start.loads &&
          start.loads == keys.size() + start.demand_misses, "warm handoff read extra keys");
    if (count == 1) {
        check(!gaps && expected == target && expected.back() == (draft | 1), "draft order lost on partial warm cache");
    } else {
        // Draft keys get no layer-age offset, even if they were at the hot end.
        check(gaps && retained.victims.size() >= 2 && retained.victims[0] == id({1, 0, 3}) &&
              retained.victims[1] == id({1, 0, 1}), "draft keys aged like prompt layers");
    }
}

void busy_seed() {
    auto cfg = config();
    cfg.readers = 1;  // The callbacks can compare counters without another reader publishing a slot.
    cfg.pinned_routes = 1;
    cfg.prefetch_round = 1;
    Host h(cfg);
    h.probe_seed = true;
    PrefillRetention empty(cfg, ranks, capacity - width);
    check(seed_unchanged(empty, *h.cache, true), "empty cache seed");
    warm(h, {3, 2, 1});
    const ExpertKey held{0, 0, 2}, demand{0, 0, 4};
    std::string why;
    if (!h.cache->prefetch(&held, 1, why)) throw std::runtime_error(why);
    check(h.cache->slot(h.cache->find(held)).holds == 1 && h.rejects_seed(), "seed accepted a held slot");
    h.cache->drop_prefetch();
    Batch batch{h, {}};
    batch.start(&demand, 1);
    batch.wait();
    check(h.rejects_seed(), "seed accepted a pinned slot");
    h.cache->quarantine(batch.lease);
    check(h.rejects_seed(), "seed accepted a quarantined slot");
}

void failure() {
    Host h, chunked;
    replay(chunked, 0, prompt, kForwardWidth);
    PrefillRetention policy(config(), ranks, PrefillRetention::target_slots(config(), ranks, width, false));
    replay(h, 0, prompt, span, &policy);
    const auto target = chunked.ready(), actual = h.ready();
    const auto gap = std::find_if(target.begin(), target.end(), [&](auto k) {
        return std::find(actual.begin(), actual.end(), k) == actual.end();
    });
    check(gap != target.end(), "no missing key to test");
    const ExpertKey key{0, uint32_t(*gap >> 32), uint32_t(*gap)};
    h.corrupt = id(key);
    const auto before = reads(h);
    check(policy.restore(*h.cache) && reads(h) == before, "handoff attempted to read the missing key");
    try {
        Batch demand{h, {}};
        demand.start(&key, 1);
        demand.wait();
        throw std::logic_error("accepted a corrupt demand");
    } catch (const std::runtime_error &e) {
        check(std::string(e.what()).find("CRC32C") != std::string::npos, "wrong demand error");
    }
    h.cache->drain();
    h.unpinned();
    check(h.cache->stats().failed_loads == 1 && h.cache->free_slots() == 1, "failed slot still live");
}

void partial_cache() {
    // All targets are present but the most recent key is wrong. Restoring
    // the order must not issue an acquire or consume a free slot.
    Host h;
    const ExpertKey keys[] = {{0, 0, 1}, {0, 0, 0}};
    Batch batch{h, {}};
    batch.start(keys, 2);
    batch.wait();
    h.cache->release(batch.lease);
    PrefillRetention policy(config(), ranks, PrefillRetention::target_slots(config(), ranks, width, false));
    policy.observe(0, 0, {{ranks, {0, 1}}});
    check(!policy.restore(*h.cache) && h.ready() == std::vector<uint64_t>{1, 0} && h.cache->stats().lookups == 2 &&
          reads(h) == 2, "partial cache reorder");
}

void guards() {
    auto cfg = config();
    const auto target_slots = [&](bool pipeline) { return PrefillRetention::target_slots(cfg, ranks, width, pipeline); };
    check(target_slots(false) == 12 && target_slots(true) == 8, "lease headroom");
    check(!PrefillRetention::target_slots(cfg, 0, width, false) && !PrefillRetention::target_slots(cfg, ranks, 0, true), "empty lease");
    cfg.prefetch_round = 1;
    check(!target_slots(false), "prefetch admitted");
    cfg.prefetch_after_prompt = true;
    check(target_slots(false) == 12, "guesses in decode turned retention off");
    cfg.prefetch_round = 0, cfg.prefetch_after_prompt = false;
    cfg.capacity = layers * experts;
    check(!target_slots(false), "all-resident cache admitted");
    cfg.capacity = layers * ranks + width - 1;
    check(!target_slots(false) && !target_slots(true), "undersized share admitted");
    cfg.capacity = width;
    check(!target_slots(false) && !target_slots(true), "no live lease space");
    cfg.experts = UINT32_MAX;
    cfg.capacity = capacity;
    check(!target_slots(false), "key space overflow");
    cfg.layers = 0;
    check(!target_slots(false), "missing layers");

    Host h;
    auto &c = *h.cache;
    const ExpertKey key{0, 0, 0};
    check(!c.set_recency(key, Recency::kMostRecent) && c.free_slots() == capacity, "missing key was inserted");
    Batch batch{h, {}};
    batch.start(&key, 1);
    batch.wait();
    const auto slot = batch.lease.slots().front().slot;
    check(!c.set_recency(key, Recency::kLeastRecent) && !c.set_recency(key, Recency::kMostRecent) &&
          c.slot(slot).pins == 1, "reordered a pinned slot");
    c.quarantine(batch.lease);
    check(!c.set_recency(key, Recency::kLeastRecent) && c.slot(slot).state == SlotState::kQuarantined &&
          c.stats().lookups == 1 && !c.stats().hits && reads(h) == 1, "recency changed quarantine or counted a lookup");
}

void span_boundary(bool pipeline) {
    Host h;
    PrefillRetention policy(config(), ranks, PrefillRetention::target_slots(config(), ranks, width, pipeline));
    replay(h, 0, span, span, &policy, pipeline);

    // The first span leaves layers 2 and 3 resident. In the next span
    // layer 0 displaces layer 2's experts 3 and 6, then layer 1 displaces
    // the new layer 0 keys while layers 2 and 3 still get the span offset.
    h.victims.clear();
    const std::vector<RouteSelection> rows(span, {ranks, {3, 6}});
    for (uint32_t l = 0; l <= 2; ++l) {
        const ExpertKey keys[] = {{0, l, 3}, {0, l, 6}};
        check(h.cache->find(keys[0]) == kNoSlot && h.cache->find(keys[1]) == kNoSlot, "expected two cold keys");
        policy.observe(l, span, rows);
        policy.prepare(*h.cache, ranks);
        Batch batch{h, {}};
        batch.start(keys, ranks);
        batch.wait();
        policy.completed(batch.lease);
    }
    // Only later layers receive the span offset. Shifting layer 2 itself
    // would discard fresh layer 1 keys before the unused layer 2 survivors.
    check(h.victims.size() == 6 && h.victims[4] / experts == 2 && h.victims[5] / experts == 2,
          "current layer received the next layer's age offset");
}

void mixed_lease(bool pipeline) {
    Host h;
    PrefillRetention policy(config(), ranks, PrefillRetention::target_slots(config(), ranks, width, pipeline));
    const auto observe = [&](uint32_t l, uint32_t first, uint32_t count) {
        std::vector<RouteSelection> rows(span);
        for (uint32_t j = 0; j < span; ++j) rows[j] = {ranks, {j % count, (j + 1) % count}};
        policy.observe(l, first, rows);
    };
    const auto finish = [&](Batch &batch) {
        policy.completed(batch.lease);
        h.cache->release(batch.lease);
    };

    // These spans rank each layer's groups by ascending ID. Layer 1's
    // last tile starts at expert 3, even though expert 0 was loaded first.
    const uint32_t resident[layers] = {3, 5, 4, 4};
    ExpertKey keys[experts];
    for (uint32_t l = 0; l < layers; ++l) {
        observe(l, 0, resident[l]);
        for (uint32_t e = 0; e < resident[l]; ++e) keys[e] = {0, l, e};
        for (uint32_t i = 0; i < resident[l]; i += width) {
            Batch batch{h, {}};
            const auto n = std::min(width, resident[l] - i);
            policy.prepare(*h.cache, n);
            batch.start(keys + i, n);
            batch.wait();
            finish(batch);
        }
    }

    // The first batch hits 0, 1 and 2 and needs a victim for 3. A pending
    // hit must leave the heap before prepare(), even before acquire pins it.
    check(!h.cache->free_slots() && h.victims.empty(), "expected a full cold cache");
    observe(0, span, experts);
    for (uint32_t e = 0; e < experts; ++e) keys[e] = {0, 0, e};
    Batch current{h, {}}, next{h, {}};
    policy.prepare(*h.cache, 1);
    current.start(keys, width);
    current.wait();
    if (!pipeline) finish(current);
    policy.prepare(*h.cache, width);
    next.start(keys + width, width);
    if (pipeline) finish(current);
    next.wait();
    finish(next);
    check(h.victims.size() == width + 1 && h.victims.front() == id({0, 1, 3}) &&
          h.cache->stats().hits == 3 && reads(h) == capacity + 1 + width, "pending hit displaced a valid victim");
    h.unpinned();
}

// Decode counts uses after the handoff of one prompt, and the next prompt starts from the order of the counts.
void counted_turns(bool pipeline) {
    Host h;
    const auto pass = [&](uint32_t first) {
        PrefillRetention policy(config(), ranks, PrefillRetention::target_slots(config(), ranks, width, pipeline));
        check(seed_unchanged(policy, *h.cache, true), "no seed for a prompt");
        replay(h, first, prompt, span, &policy, pipeline);
        policy.restore(*h.cache);
    };
    pass(0);
    for (uint32_t turn = 1; turn <= 2; ++turn) {
        const auto handed = h.ready();
        check(h.cache->protect_decode(true, true) && h.cache->learns() && h.ready() == handed, "the handoff lost its order");
        h.victims.clear();
        for (uint32_t i = 0; i < 40; ++i) {
            const uint32_t l = i % layers;
            const ExpertKey keys[] = {{0, l, i % 3}, {0, l, 3 + (i / 7) % (experts - 3)}};
            float weights[experts] = {};
            uint32_t missed = 0;
            Batch batch{h, {}};
            batch.start(keys, 2);
            for (const auto &s : batch.lease.slots()) weights[s.key.expert] = 1, missed += !s.cached;
            h.cache->learn(0, l, weights, 2, missed);
            batch.wait();
        }
        check(!h.victims.empty(), "decode without a victim");
        const auto counted = h.ready();
        check(!h.cache->set_recency(ExpertKey::from_ordinal(layers, uint32_t(counted[0] >> 32), uint32_t(counted[0])), Recency::kLeastRecent),
              "the counts were overruled");
        check(!h.cache->protect_decode(false) && h.ready() == counted, "the end of the counting moved a slot");
        pass(turn * (prompt / kForwardWidth + 1) * kForwardWidth);
    }
    h.unpinned();
}

// Everything a prompt relies on, with the policy that Host::counting names.
void every_prompt() {
    guards();
    busy_seed();
    wide_history();
    equal_priority();
    reads_ahead();
    for (bool pipeline : {false, true}) {
        warm_handoff(pipeline, 1);
        warm_handoff(pipeline, prompt);
    }
    span_boundary(false);
    span_boundary(true);
    mixed_lease(false);
    mixed_lease(true);
    partial_cache();
    compare(false);
    compare(true);
    failure();
}

}  // namespace

int main() try {
    for (bool counting : {false, true}) {
        Host::counting = counting;
        every_prompt();
    }
    counted_turns(false);
    counted_turns(true);
    std::puts("PASS prefill retention");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL prefill retention: %s\n", e.what());
    return 1;
}
