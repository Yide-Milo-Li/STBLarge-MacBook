// Host tests for the expert cache (stbl/metal/cache/expert_cache.h), its slot table and its LRU
// policy, against a fake store and a fake binder: the slot rules of docs/metal/expert-cache.md,
// every load failure, the two read priorities and prefetch cancellation.
// Usage: test_cache [--tmp DIR]; with DIR it also runs the cache over real files written there.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <new>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/crc32c.h"
#include "metal/cache/expert_cache.h"
#include "metal/cache/fault_source.h"
#include "metal/cache/posix_files.h"
#include "metal/cache/route_trace.h"
#include "metal/cache/slot_crc.h"

using namespace stbl::metal::cache;

// Allocations this thread may still make before operator new throws; below 0: no limit. The reader
// threads keep their own, so a limit interrupts only the call under test. The operators stay out of
// line because GCC, when it inlines only one of a pair, takes malloc and free for a mismatch.
static thread_local int64_t t_allocations_left = -1;

__attribute__((noinline)) void *operator new(size_t bytes) {
    if (t_allocations_left == 0) throw std::bad_alloc();
    if (t_allocations_left > 0) --t_allocations_left;
    if (void *p = malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
__attribute__((noinline)) void operator delete(void *p) noexcept { free(p); }
__attribute__((noinline)) void operator delete(void *p, size_t) noexcept { free(p); }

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
        const bool ok_ = (ok);                                                                 \
        bool matched_ = !ok_;                                                                  \
        for (const char *f_ : {__VA_ARGS__}) matched_ = matched_ && (error).find(f_) != std::string::npos; \
        if (!matched_) {                                                                       \
            ++g_failures;                                                                      \
            fprintf(stderr, "FAIL %s:%d: expected a refusal naming [%s], got %s: %s\n", __FILE__, __LINE__, \
                    #__VA_ARGS__, ok_ ? "success" : "refusal", (error).c_str());               \
        }                                                                                      \
    } while (0)

// A test slot: two blocks of 64 and 32 bytes. Each file starts with a 16-byte header, so a slot's
// file offset differs from its number times its size.
constexpr uint64_t kSlot = 96;
constexpr uint64_t kBlock0 = 64;
constexpr uint64_t kHeader = 16;

// Byte i of the slot of key (layer x experts + expert).
uint8_t pattern(uint64_t key, uint64_t i) {
    uint64_t x = key * 0x9E3779B97F4A7C15ull + i * 0xBF58476D1CE4E5B9ull + 1;
    x ^= x >> 29;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 32;
    return static_cast<uint8_t>(x);
}

void test_slot_crc() {
    // The independent table implementation covers unaligned starts, stripe
    // boundaries, every byte tail, and the two production block lengths.
    std::vector<uint8_t> data(2899968 + 8);
    for (size_t i = 0; i < data.size(); ++i) data[i] = pattern(123, i);
    const auto compare = [&](size_t start, size_t n) {
        const uint8_t *p = data.data() + start;
        CHECK(slot_crc32c(p, n) == stblcrc::crc32c_table(0, p, n));
    };
    for (unsigned start = 0; start < 8; ++start) {
        for (unsigned n : {0u, 1u, 7u, 8u, 12287u, 12288u, 12289u, 24575u, 24576u, 65535u})
            compare(start, n);
        compare(start, 24576 + start);
    }
    compare(0, 2899968);
    compare(3, 1474560);
}

std::vector<uint8_t> slot_bytes(uint64_t key) {
    std::vector<uint8_t> v(kSlot);
    for (uint64_t i = 0; i < kSlot; ++i) v[i] = pattern(key, i);
    return v;
}

SlotSource source_of(uint32_t experts, const ExpertKey &key) {
    const std::vector<uint8_t> v = slot_bytes(static_cast<uint64_t>(key.layer) * experts + key.expert);
    SlotSource s;
    s.file = key.layer;
    s.offset = kHeader + key.expert * kSlot;
    s.blocks[0] = {0, kBlock0, stblcrc::crc32c(0, v.data(), kBlock0)};
    s.blocks[1] = {kBlock0, kSlot - kBlock0, stblcrc::crc32c(0, v.data() + kBlock0, kSlot - kBlock0)};
    return s;
}

// The store: one file per layer, generated bytes, and the faults a test asks for by key.
struct FakeStore final : SlotCatalog, ByteSource {
    FakeStore(uint32_t l, uint32_t e) : layers(l), experts(e) {}

    const uint32_t layers, experts;
    uint64_t max_chunk = 0;  // the most bytes one read returns; 0: all asked for

    mutable std::mutex mu;
    std::condition_variable cv;
    std::set<uint64_t> missing, bad_block, read_error, short_read, flip;
    std::set<uint64_t> gated, entered;
    std::vector<uint64_t> order;  // the keys in the order their reads began

    uint64_t key(const ExpertKey &k) const { return k.ordinal(layers) * experts + k.expert; }

    bool locate(const ExpertKey &k, SlotSource &out, std::string &error) const override {
        std::lock_guard<std::mutex> lock(mu);
        if (missing.count(key(k))) {
            error = "no such expert";
            return false;
        }
        out = source_of(experts, {0, uint32_t(k.ordinal(layers)), k.expert});
        if (bad_block.count(key(k))) out.blocks[1].bytes += 1;
        return true;
    }

    int64_t read_at(uint32_t file, uint64_t offset, uint8_t *dst, uint64_t bytes, std::string &error) override {
        const uint64_t expert = (offset - kHeader) / kSlot, at = (offset - kHeader) % kSlot;
        const uint64_t k = static_cast<uint64_t>(file) * experts + expert;
        bool fail = false, cut = false, damage = false;
        {
            std::unique_lock<std::mutex> lock(mu);
            if (at == 0) order.push_back(k);
            if (gated.count(k)) {
                entered.insert(k);
                cv.notify_all();
                cv.wait(lock, [&] { return !gated.count(k); });
            }
            fail = read_error.count(k) != 0;
            cut = short_read.count(k) != 0;
            damage = flip.count(k) != 0;
        }
        if (fail) {
            error = "injected I/O error";
            return -1;
        }
        uint64_t n = std::min(bytes, kSlot - at);
        if (max_chunk) n = std::min(n, max_chunk);
        if (cut) n = at >= kSlot / 2 ? 0 : std::min(n, kSlot / 2 - at);
        for (uint64_t i = 0; i < n; ++i) dst[i] = pattern(k, at + i);
        if (damage && at <= 70 && 70 < at + n) dst[70 - at] ^= 0x10;
        return static_cast<int64_t>(n);
    }

    std::string name(uint32_t file) const override {
        char buf[16];
        snprintf(buf, sizeof buf, "L%02u.bin", file);
        return buf;
    }

    void gate(uint64_t k) {
        std::lock_guard<std::mutex> lock(mu);
        gated.insert(k);
    }
    void open_gate(uint64_t k) {
        std::lock_guard<std::mutex> lock(mu);
        gated.erase(k);
        cv.notify_all();
    }
    // Blocks until a reader is inside the read of gated key k.
    void wait_entered(uint64_t k) {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return entered.count(k) != 0; });
    }
    std::vector<uint64_t> read_order() const {
        std::lock_guard<std::mutex> lock(mu);
        return order;
    }
};

// The binder: records each block it is given and whether the buffer held the key's bytes then.
struct FakeBinder final : SlotBinder {
    explicit FakeBinder(const FakeStore &s) : store(s) {}

    struct Bind {
        uint64_t key;
        uint32_t slot;
        uint64_t generation;
        uint32_t block;
        bool bytes_ok;
    };

    const FakeStore &store;
    const uint8_t *buffer = nullptr;
    mutable std::mutex mu;
    std::set<std::pair<uint64_t, uint32_t>> fail;  // (key, block)
    std::vector<Bind> binds;

    bool bind(const BlockBinding &b, std::string &error) override {
        const uint64_t k = store.key(b.key);
        const uint64_t from = b.block == 0 ? 0 : kBlock0;
        bool same = b.buffer_offset == b.slot * kSlot + from && b.bytes == (b.block == 0 ? kBlock0 : kSlot - kBlock0);
        for (uint64_t i = 0; i < b.bytes && same; ++i) same = buffer[b.buffer_offset + i] == pattern(k, from + i);
        std::lock_guard<std::mutex> lock(mu);
        binds.push_back({k, b.slot, b.generation, b.block, same});
        if (fail.count({k, b.block})) {
            error = "injected bind failure";
            return false;
        }
        return true;
    }

    std::vector<Bind> of(uint64_t key) const {
        std::lock_guard<std::mutex> lock(mu);
        std::vector<Bind> v;
        for (const Bind &b : binds)
            if (b.key == key) v.push_back(b);
        return v;
    }
    size_t count() const {
        std::lock_guard<std::mutex> lock(mu);
        return binds.size();
    }
    bool all_bytes_ok() const {
        std::lock_guard<std::mutex> lock(mu);
        return std::all_of(binds.begin(), binds.end(), [](const Bind &b) { return b.bytes_ok; });
    }
};

CacheConfig config(uint32_t capacity, uint32_t top_k, uint32_t pinned_routes = 1, uint32_t prefetch_round = 0,
                   uint32_t readers = 2) {
    CacheConfig c;
    c.capacity = capacity;
    c.top_k = top_k;
    c.pinned_routes = pinned_routes;
    c.prefetch_round = prefetch_round;
    c.readers = readers;
    return c;
}

struct Rig {
    Rig(uint32_t layers, uint32_t experts) : store(layers, experts), binder(store) {}

    // Every rig made now has the policy that counts uses. Until protect_decode() it has to behave like the LRU.
    static inline bool counting = false;

    FakeStore store;
    std::vector<uint8_t> buffer;
    FakeBinder binder;
    std::vector<uint32_t> evicted;
    std::unique_ptr<ExpertCache> cache;

    bool make(CacheConfig c, std::string &error) {
        c.slot_bytes = kSlot;
        c.layers = store.layers;
        c.experts = store.experts;
        buffer.assign(static_cast<size_t>(c.capacity) * kSlot, 0xEE);
        binder.buffer = buffer.data();
        auto policy = counting ? make_fade_policy(c.layers + c.mtp_layers, c.experts) : make_lru_policy();
        if (!ExpertCache::create(c, buffer.data(), buffer.size(), store, store, binder, std::move(policy), cache, error))
            return false;
        cache->set_eviction_log(&evicted);
        return true;
    }
    void must_make(const CacheConfig &c) {
        std::string error;
        const bool ok = make(c, error);
        CHECK(ok);
        if (!ok) fprintf(stderr, "create: %s\n", error.c_str());
    }

    // Whether the leased slot's bytes in the buffer are its key's.
    bool holds(const LeasedSlot &s) const {
        if (s.slot == kNoSlot || s.buffer_offset != s.slot * kSlot) return false;
        const std::vector<uint8_t> v = slot_bytes(store.key(s.key));
        return memcmp(buffer.data() + s.buffer_offset, v.data(), kSlot) == 0;
    }

    // Acquires the experts of one layer and waits for them.
    bool lease(uint32_t layer, std::vector<uint32_t> experts, RouteLease &out, std::string &error) {
        std::vector<ExpertKey> keys;
        for (uint32_t e : experts) keys.push_back({0, layer, e});
        if (!cache->acquire(keys.data(), static_cast<uint32_t>(keys.size()), out, error)) return false;
        return cache->wait(out, -1, error) == WaitResult::kReady;
    }
    bool prefetch(uint32_t layer, std::vector<uint32_t> experts, std::string &error) {
        std::vector<ExpertKey> keys;
        for (uint32_t e : experts) keys.push_back({0, layer, e});
        return cache->prefetch(keys.data(), static_cast<uint32_t>(keys.size()), error);
    }
    // Loads the experts of one layer and lets go of them.
    void touch(uint32_t layer, std::vector<uint32_t> experts) {
        RouteLease l;
        std::string error;
        const bool ok = lease(layer, std::move(experts), l, error);
        CHECK(ok);
        if (!ok) fprintf(stderr, "lease: %s\n", error.c_str());
        cache->release(l);
    }
    uint32_t find(uint32_t layer, uint32_t expert) const { return cache->find({0, layer, expert}); }
};

// ---- the slot table ----

void test_slot_table() {
    SlotTable t;
    std::string error;
    CHECK_REFUSED(t.init(0, 8, error), error, "slots");
    CHECK_REFUSED(t.init(kNoSlot, 8, error), error, "slots");
    CHECK_REFUSED(t.init(4, 0, error), error, "key");
    CHECK(t.init(3, 10, error) && t.capacity() == 3 && t.keys() == 10 && t.free_slots() == 3);

    // Free slots go lowest number first, each under generation 1.
    uint32_t s = kNoSlot, s1 = kNoSlot;
    uint64_t g = 0, g1 = 0;
    CHECK(t.place_free(7, s, g, error) && s == 0 && g == 1 && t.find(7) == 0 && t.free_slots() == 2);
    CHECK(t.place_free(2, s1, g1, error) && s1 == 1 && g1 == 1);
    CHECK_REFUSED(t.place_free(7, s1, g1, error), error, "already holds");
    CHECK_REFUSED(t.place_free(10, s1, g1, error), error, "out of range");
    CHECK(t.at(0).state == SlotState::kReading && !t.evictable(0));

    // reading: a reader may write; nobody may pin, publish or replace.
    CHECK(t.begin_write(0, 1, error));
    CHECK_REFUSED(t.begin_write(0, 2, error), error, "stale");
    CHECK_REFUSED(t.pin(0, 1, error), error, "cannot pin", "reading");
    CHECK_REFUSED(t.publish(0, 1, error), error, "cannot publish");
    CHECK_REFUSED(t.replace(0, 5, g, error), error, "cannot replace");
    CHECK_REFUSED(t.bound(0, 1, 0, error), error, "cannot record");
    CHECK(t.add_waiter(0, 1, error) && t.add_waiter(0, 1, error) && t.at(0).waiters == 2);

    // binding: no more writes; ready needs every block bound.
    CHECK(t.landed(0, 1, error) && t.at(0).state == SlotState::kBinding);
    CHECK_REFUSED(t.landed(0, 1, error), error, "no read");
    CHECK_REFUSED(t.begin_write(0, 1, error), error, "refused to write", "binding");
    CHECK_REFUSED(t.publish(0, 1, error), error, "cannot publish", "mask 0");
    CHECK(t.bound(0, 1, 0, error));
    CHECK_REFUSED(t.publish(0, 1, error), error, "cannot publish", "mask 1");
    CHECK_REFUSED(t.bound(0, 1, kSlotBlocks, error), error, "cannot record");
    CHECK(t.bound(0, 1, 1, error) && t.pinned_slots() == 0);
    CHECK(t.publish(0, 1, error) && t.at(0).state == SlotState::kReady);
    // The two waiters are now pins.
    CHECK(t.at(0).pins == 2 && t.at(0).waiters == 0 && t.pinned_slots() == 1);

    // ready and pinned: never written, replaced or evictable.
    CHECK_REFUSED(t.begin_write(0, 1, error), error, "refused to write", "ready");
    CHECK_REFUSED(t.replace(0, 5, g, error), error, "cannot replace", "2 pins");
    CHECK(!t.evictable(0));
    CHECK_REFUSED(t.add_waiter(0, 1, error), error, "nothing to wait for");
    CHECK(t.pin(0, 1, error) && t.at(0).pins == 3 && t.pinned_slots() == 1);
    CHECK(t.unpin(0, 1, error) && t.unpin(0, 1, error) && !t.evictable(0));
    CHECK(t.unpin(0, 1, error) && t.evictable(0) && t.pinned_slots() == 0);
    CHECK_REFUSED(t.unpin(0, 1, error), error, "no pin");

    // A hold keeps it too, and a stale unhold changes nothing.
    CHECK(t.hold(0, 1, error) && !t.evictable(0));
    CHECK(!t.unhold(0, 2) && !t.evictable(0));
    CHECK(t.unhold(0, 1) && t.evictable(0) && !t.unhold(0, 1));

    // Reuse: a new generation, the old key gone, the old generation's pin refused.
    CHECK(t.replace(0, 5, g, error) && g == 2 && t.find(7) == kNoSlot && t.find(5) == 0);
    CHECK(t.at(0).state == SlotState::kReading && t.at(0).bound == 0 && t.at(0).generation == 2);
    CHECK_REFUSED(t.pin(0, 1, error), error, "stale");
    CHECK_REFUSED(t.unpin(0, 1, error), error, "stale");
    CHECK_REFUSED(t.bound(0, 1, 0, error), error, "stale");

    // A failed load frees the slot; the freed slot is the next one taken, under a new generation.
    CHECK(t.add_waiter(0, 2, error) && t.hold(0, 2, error));
    CHECK(t.abandon(0, 2, error) && t.at(0).state == SlotState::kFree && t.find(5) == kNoSlot);
    CHECK(t.at(0).waiters == 0 && t.at(0).holds == 0 && t.free_slots() == 2);
    CHECK_REFUSED(t.abandon(0, 2, error), error, "cannot abandon");
    CHECK_REFUSED(t.hold(0, 2, error), error, "cannot hold");
    CHECK_REFUSED(t.drop_waiter(0, 2, error), error, "no waiter");
    CHECK(t.place_free(9, s, g, error) && s == 0 && g == 3);

    // Quarantine: only a ready slot, and for good.
    CHECK_REFUSED(t.quarantine(0, 3, error), error, "cannot quarantine");
    CHECK(t.landed(0, 3, error) && t.bound(0, 3, 0, error) && t.bound(0, 3, 1, error) && t.publish(0, 3, error));
    CHECK(t.pin(0, 3, error) && t.pinned_slots() == 1);
    CHECK_REFUSED(t.quarantine(0, 2, error), error, "stale");
    CHECK(t.quarantine(0, 3, error) && t.at(0).state == SlotState::kQuarantined && t.quarantined_slots() == 1);
    CHECK(t.find(9) == kNoSlot && !t.evictable(0) && t.pinned_slots() == 0 && t.free_slots() == 1);
    CHECK(t.quarantine(0, 3, error) && t.quarantined_slots() == 1);
    CHECK(t.unpin(0, 3, error));  // the pin of a batch that read it before
    CHECK_REFUSED(t.pin(0, 3, error), error, "cannot pin", "quarantined");
    CHECK_REFUSED(t.replace(0, 4, g, error), error, "cannot replace");
    CHECK_REFUSED(t.begin_write(0, 3, error), error, "refused to write");
    // The last free slot is slot 2; then none is left, though slot 0 exists.
    CHECK(t.place_free(9, s, g, error) && s == 2);
    CHECK_REFUSED(t.place_free(4, s, g, error), error, "no free slot");
    CHECK_REFUSED(t.pin(3, 1, error), error, "out of range");
}

// ---- the LRU policy ----

void test_lru_policy() {
    const std::unique_ptr<EvictionPolicy> p = make_lru_policy();
    const auto any = [](uint32_t) { return true; };
    uint32_t s = kNoSlot;
    p->reset(4);
    CHECK(std::string(p->name()) == "lru" && !p->pick(any, s));
    p->inserted(0);
    p->inserted(1);
    p->inserted(2);
    CHECK(p->pick(any, s) && s == 0);
    // Not the first acceptable slot from the wrong end.
    CHECK(p->pick([](uint32_t x) { return x != 0; }, s) && s == 1);
    CHECK(!p->pick([](uint32_t) { return false; }, s));
    p->used(0);
    CHECK(p->pick(any, s) && s == 1);
    p->demoted(2);
    CHECK(p->pick(any, s) && s == 2);
    p->demoted(0);
    CHECK(p->pick(any, s) && s == 0);
    p->removed(0);
    p->removed(0);
    p->removed(3);  // never inserted
    CHECK(p->pick(any, s) && s == 2);
    p->removed(2);
    CHECK(p->pick(any, s) && s == 1);
    p->removed(1);
    CHECK(!p->pick(any, s));
    p->inserted(3);
    p->reset(4);
    CHECK(!p->pick(any, s));
}

void test_segmented_lru() {
    auto p = make_lru_policy();
    const auto order = [&] {
        std::vector<uint32_t> result;
        p->visit([&](uint32_t slot) { result.push_back(slot); });
        return result;
    };
    p->reset(4);
    for (uint32_t i = 0; i < 4; ++i) p->inserted(i);
    CHECK(p->protect(3) == 3);
    CHECK(order() == std::vector<uint32_t>({3, 2, 1, 0}));
    for (uint32_t i = 0; i < 3; ++i) p->used(i);
    p->inserted(3);
    CHECK(order() == std::vector<uint32_t>({2, 1, 0, 3}));
    uint32_t victim = kNoSlot;
    CHECK(p->pick([](uint32_t s) { return s != 3; }, victim) && victim == 0);
    p->used(3);  // 0 moves out of the protected prefix.
    p->used(1);
    CHECK(order() == std::vector<uint32_t>({1, 3, 2, 0}));
    p->removed(2);
    p->demoted(3);
    p->inserted(2);
    CHECK(order() == std::vector<uint32_t>({1, 2, 0, 3}));
    CHECK(p->protect(0) == 0);
    CHECK(order() == std::vector<uint32_t>({1, 2, 0, 3}));
    p->inserted(3);
    CHECK(order() == std::vector<uint32_t>({3, 1, 2, 0}));

    // Three misses in a row release six protected slots, two hits restore four.
    p->reset(8);
    for (uint32_t i = 0; i < 8; ++i) p->inserted(i);
    CHECK(p->protect(6, true) == 6);
    for (uint32_t i = 0; i < 6; ++i) p->used(i);
    p->inserted(6);
    CHECK(order() == std::vector<uint32_t>({5, 6, 4, 3, 2, 1, 0, 7}));
    p->inserted(7);
    p->inserted(0);
    CHECK(order() == std::vector<uint32_t>({0, 7, 5, 6, 4, 3, 2, 1}));
    p->used(4);
    p->used(3);
    p->inserted(1);
    CHECK(order() == std::vector<uint32_t>({1, 3, 4, 0, 7, 5, 6, 2}));
    // A guess takes the same place without lowering the limit.
    p->guessed(2);
    CHECK(order() == std::vector<uint32_t>({2, 1, 3, 4, 0, 7, 5, 6}));
    p->used(4);
    p->used(3);
    p->guessed(1);
    CHECK(order() == std::vector<uint32_t>({3, 4, 1, 2, 0, 7, 5, 6}));
    CHECK(std::string(p->name()) == "slru" && p->protect(0) == 0 && std::string(p->name()) == "lru");

    // Two independent queues catch stale links when a protected slot is
    // removed, demoted, or picked because the unprotected ones are pinned.
    std::mt19937 rng(95831);
    for (uint32_t capacity : {1U, 2U, 4U, 13U, 80U}) {
        p->reset(capacity);
        std::deque<uint32_t> hot, cold;
        uint32_t limit = 0, ceiling = 0;
        bool adaptive = false;
        for (uint32_t i = 0; i < 4000; ++i) {
            const uint32_t op = rng() % 100, slot = rng() % capacity;
            if (op < 2) {
                limit = ceiling = rng() % 3 ? capacity * 3 / 4 : 0;
                adaptive = rng() % 2;
                CHECK(p->protect(limit, adaptive) == limit);
                cold.insert(cold.begin(), hot.begin(), hot.end());
                hot.clear();
            } else {
                for (auto q : {&hot, &cold}) {
                    auto it = std::find(q->begin(), q->end(), slot);
                    if (it != q->end()) q->erase(it);
                }
                if (op < 12) {
                    p->removed(slot);
                } else if (op < 20) {
                    p->demoted(slot);
                    cold.push_back(slot);
                } else if (op < 40) {
                    p->inserted(slot);
                    if (adaptive) limit -= std::min(limit, 5U);
                    for (; hot.size() > limit; hot.pop_back()) cold.push_front(hot.back());
                    cold.push_front(slot);
                } else {
                    p->used(slot);
                    if (adaptive) limit = std::min(ceiling, limit + 2);
                    hot.push_front(slot);
                    if (hot.size() > limit) {
                        cold.push_front(hot.back());
                        hot.pop_back();
                    }
                }
            }
            std::vector<uint32_t> expected(hot.begin(), hot.end());
            expected.insert(expected.end(), cold.begin(), cold.end());
            CHECK(order() == expected);
            auto eligible = [&](uint32_t s) { return i % 7 && (s + i) % 5 == 0; };
            auto it = std::find_if(expected.rbegin(), expected.rend(), eligible);
            CHECK(p->pick(eligible, victim) == (it != expected.rend()));
            if (it != expected.rend()) CHECK(victim == *it);
        }
    }
}

// ---- the fading count of uses ----

// A policy beside a table of its own, for lookups without reads.
struct CountRig {
    CountRig(uint32_t capacity, uint32_t rows, uint32_t experts) : rows(rows), experts(experts), policy(make_fade_policy(rows, experts)) {
        std::string error;
        CHECK(table.init(capacity, uint64_t{rows} * experts, error));
        policy->attach(table);
        policy->reset(capacity);
    }
    void put(uint32_t key) {
        std::string error;
        uint32_t s = kNoSlot;
        uint64_t g = 0;
        CHECK(table.place_free(key, s, g, error) && table.landed(s, g, error) && table.bound(s, g, 0, error) &&
              table.bound(s, g, 1, error) && table.publish(s, g, error));
        policy->inserted(s);
    }
    // Experts by their number in the layer.
    void learn(uint32_t row, std::vector<uint32_t> routed, uint32_t missed = 0, std::vector<std::pair<uint32_t, float>> near = {}) {
        std::vector<float> weights(experts, 0.0f);
        for (const auto &[e, w] : near) weights[e] = w;
        for (uint32_t e : routed) weights[e] = 1.0f;
        t_allocations_left = 0;  // decode calls both for every layer
        policy->learn({row, weights.data(), static_cast<uint32_t>(routed.size()), missed});
        policy->publish();
        t_allocations_left = -1;
    }
    std::vector<uint32_t> order() const {
        std::vector<uint32_t> keys;
        policy->visit([&](uint32_t s) { keys.push_back(static_cast<uint32_t>(table.at(s).key)); });
        return keys;
    }
    uint32_t victim(std::set<uint32_t> busy = {}) {
        uint32_t s = kNoSlot;
        const auto free = [&](uint32_t x) { return !busy.count(static_cast<uint32_t>(table.at(x).key)); };
        return policy->pick(free, s) ? static_cast<uint32_t>(table.at(s).key) : kNoSlot;
    }

    const uint32_t rows, experts;
    SlotTable table;
    std::unique_ptr<EvictionPolicy> policy;
};

void test_fade_policy() {
    using Keys = std::vector<uint32_t>;
    CountRig r(7, 2, 4);  // keys 0 .. 3 of layer 0, 4 .. 7 of layer 1
    for (uint32_t k : {5u, 0u, 6u, 1u}) r.put(k);
    EvictionPolicy &p = *r.policy;
    CHECK(std::string(p.name()) == "lru" && !p.learns() && r.victim() == 5 && r.order() == Keys({1, 6, 0, 5}));
    // Neither start nor end of the counting moves a slot.
    CHECK(p.protect(4, true) == 4 && p.learns() && std::string(p.name()) == "fade");
    CHECK(r.order() == Keys({1, 6, 0, 5}) && r.victim() == 5 && r.victim({5, 0}) == 6);
    CHECK(p.protect(0) == 0 && !p.learns() && r.order() == Keys({1, 6, 0, 5}));

    // Scores 1, 0.75, 0.5, 0.25. A use counts more than the rank, and a near miss lifts an expert above a faded one.
    p.protect(4, true);
    r.learn(0, {0});
    CHECK(r.order() == Keys({0, 1, 6, 5}));
    r.learn(1, {3}, 0, {{1, 0.3f}});
    CHECK(r.order() == Keys({0, 1, 6, 5}) && r.victim() == 5);  // 0.53 against 0.70
    r.learn(1, {3}, 0, {{1, 0.3f}});
    CHECK(r.order() == Keys({0, 1, 5, 6}) && r.victim() == 6);  // 0.79 against 0.65
    // used() and demoted() say nothing about the scores, and a slot with no evictable list entry is found all the same.
    p.demoted(r.table.find(0));
    p.used(r.table.find(6));
    CHECK(r.order() == Keys({0, 1, 5, 6}) && r.victim({6, 5, 1}) == 0 && r.victim({0, 1, 5, 6}) == kNoSlot);
    // A new slot counts from the lookups its expert had before it got one. Until its layer's next lookup it goes last.
    // Of experts with the same score the lower one goes first.
    r.put(7), r.put(3), r.put(2);
    CHECK(r.order() == Keys({7, 0, 1, 5, 6, 3, 2}) && r.victim() == 6 && r.victim({0, 1, 5, 6}) == 2);
    r.learn(0, {0});
    CHECK(r.victim() == 2);
    // The LRU goes on from the order of the scores.
    const Keys last = r.order();
    p.protect(0);
    CHECK(r.order() == last && r.victim() == last.back());
    p.used(r.table.find(last.back()));
    CHECK(r.order().front() == last.back() && r.victim() == last[last.size() - 2]);

    // A score stops at the cap of four uses, so an old favourite falls behind a new one in time.
    CountRig c(2, 1, 4);
    c.put(0), c.put(1);
    c.policy->protect(1, true);
    for (int i = 0; i < 100; ++i) c.learn(0, {0});
    int rounds = 0;
    while (c.victim() == 1 && rounds < 100) c.learn(0, {1}), ++rounds;
    CHECK(rounds == 4);  // 4 x 0.93^n against the uses of n rounds. Without the cap it would take ten.
    // While most lookups miss, everything older goes at once.
    for (int i = 0; i < 100; ++i) c.learn(0, {0});
    for (int i = 0; i < 20; ++i) c.learn(0, {2}, 1);
    c.learn(0, {1}, 1);
    CHECK(c.victim() == 0);
}

// The rule "fade" of the replay that it was chosen with, in the plainest form: every score in one array, every list entry
// looked at for each victim. It knows the keys that hold a slot and which of them are taken.
struct ReplayedFade {
    ReplayedFade(uint32_t rows, uint32_t experts) : experts(experts), score(size_t{rows} * experts, 0.0f), lists(rows) {}

    void learn(const std::set<uint32_t> &cached, uint32_t row, const std::vector<float> &weights, uint32_t routed, uint32_t missed) {
        misses += (float(missed) / float(routed) - misses) / 15;
        const float keep = std::max(0.0f, 0.93f - 2.0f * std::max(0.0f, misses - 0.28f));
        for (uint32_t e = 0; e < experts; ++e) {
            float &s = score[size_t{row} * experts + e];
            s = std::min(4.0f, s * keep + weights[e]);
        }
        lists[row].clear();
        for (uint32_t key : cached)
            if (key / experts == row) lists[row].insert(key);
    }
    uint32_t pick(const std::set<uint32_t> &busy) const {
        uint32_t best = kNoSlot;
        for (const auto &list : lists)
            for (uint32_t key : list)
                if (!busy.count(key) && (best == kNoSlot || score[key] < score[best])) best = key;
        return best;
    }
    // An expert whose slot went to another one leaves its list for good.
    void dropped(uint32_t key) { lists[key / experts].erase(key); }

    const uint32_t experts;
    float misses = 0;
    std::vector<float> score;
    std::vector<std::set<uint32_t>> lists;  // by layer, as of its last lookup
};

// Decode of random texts through the cache and through the replay's rule: the victims have to be the same ones in the same
// order, with drafts, with guesses right and wrong, and after a change of text.
void test_fade_replay(uint32_t capacity, uint32_t seed) {
    constexpr uint32_t kLayers = 6, kExperts = 32, kTop = 8, kRound = 3;
    Rig r(kLayers, kExperts);
    auto c = config(capacity, kTop, 1, kRound, 4);
    c.mtp_layers = 1;
    Rig::counting = true;
    r.must_make(c);
    Rig::counting = false;
    CHECK(r.cache->protect_decode(true, true) == capacity * 3 / 4 && r.cache->learns());
    ReplayedFade rule(kLayers + 1, kExperts);
    std::set<uint32_t> cached;
    std::vector<uint32_t> victims;
    std::mt19937 rng(seed);
    std::string error;

    // A text likes each expert more or less.
    std::vector<double> liking(size_t{kLayers + 1} * kExperts);
    const auto new_text = [&] { for (double &x : liking) x = std::pow(double(1 + rng() % 1000) / 1000, 6) + 0.002; };
    const auto draw = [&](uint32_t row, uint32_t n) {
        const auto from = liking.begin() + static_cast<std::ptrdiff_t>(size_t{row} * kExperts);
        std::discrete_distribution<uint32_t> expert(from, from + kExperts);
        std::vector<uint32_t> out;
        while (out.size() < n)
            if (const uint32_t e = expert(rng); std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
        return out;
    };
    const auto place = [&](uint32_t key, const std::set<uint32_t> &busy) {
        if (cached.size() == capacity) {
            const uint32_t victim = rule.pick(busy);
            CHECK(victim != kNoSlot);
            victims.push_back(victim);
            rule.dropped(victim), cached.erase(victim);
        }
        cached.insert(key);
    };
    uint64_t came_true = 0, wrong = 0;
    for (uint32_t forward = 0; forward < 90 && !g_failures; ++forward) {
        if (forward % 45 == 0) new_text();
        std::vector<std::vector<uint32_t>> routes;
        for (uint32_t row = 0; row <= kLayers; ++row) routes.push_back(draw(row, 4 + rng() % (kTop - 3)));
        std::vector<uint32_t> guesses;  // of the row at hand, those that were read
        for (uint32_t row = 0; row <= kLayers; ++row) {
            const auto key_of = [&](uint32_t at) { return ExpertKey::from_ordinal(kLayers, at, 0); };
            std::vector<ExpertKey> keys;
            std::set<uint32_t> busy;
            for (uint32_t e : routes[row]) {
                keys.push_back({key_of(row).group, key_of(row).layer, e});
                if (cached.count(row * kExperts + e)) busy.insert(row * kExperts + e);
            }
            uint32_t missed = 0;
            for (uint32_t e : routes[row]) {
                const uint32_t key = row * kExperts + e;
                const bool guessed = std::find(guesses.begin(), guesses.end(), e) != guesses.end();
                came_true += guessed;
                if (!cached.count(key)) place(key, busy), ++missed;
                else missed += guessed;
                busy.insert(key);
            }
            wrong += guesses.size();
            RouteLease lease;
            CHECK(r.cache->acquire(keys.data(), static_cast<uint32_t>(keys.size()), lease, error));

            std::vector<float> weights(kExperts, 0.0f);
            for (float &w : weights) w = rng() % 4 || row == kLayers ? 0.0f : 0.3f * float(rng() % 100) / 100;
            for (uint32_t e : routes[row]) weights[e] = 1.0f;
            uint32_t reported = 0;
            for (const LeasedSlot &s : lease.slots()) reported += !s.cached || s.prefetched;
            CHECK(reported == missed);
            const auto routed = static_cast<uint32_t>(keys.size());
            t_allocations_left = 0;
            r.cache->learn(keys[0].group, keys[0].layer, weights.data(), routed, reported);
            t_allocations_left = -1;
            rule.learn(cached, row, weights, routed, missed);

            guesses.clear();
            if (row < kLayers) {
                std::vector<ExpertKey> hints;
                const std::vector<uint32_t> others = draw(row + 1, kRound);
                for (uint32_t i = 0; i < kRound; ++i) {
                    const uint32_t e = rng() % 2 ? routes[row + 1][i] : others[i];
                    if (cached.count((row + 1) * kExperts + e) || std::find(guesses.begin(), guesses.end(), e) != guesses.end()) continue;
                    place((row + 1) * kExperts + e, busy);
                    busy.insert((row + 1) * kExperts + e);
                    guesses.push_back(e), hints.push_back({key_of(row + 1).group, key_of(row + 1).layer, e});
                }
                CHECK(hints.empty() || r.cache->prefetch(hints.data(), static_cast<uint32_t>(hints.size()), error));
            }
            CHECK(r.cache->wait(lease, 5000, error) == WaitResult::kReady);
            for (const LeasedSlot &s : lease.slots()) CHECK(r.holds(s));
            r.cache->drain();  // so that a wrong guess has its slot for sure
            r.cache->release(lease);
        }
    }
    const CacheStats st = r.cache->stats();
    CHECK(victims.size() > 300 && r.evicted == victims);
    CHECK(st.prefetch_hits == came_true && came_true > 20 && wrong > came_true + 20 && st.prefetch_skipped == 0);
    // Most valuable first, and every slot once.
    std::vector<uint32_t> idle;
    idle.reserve(capacity);
    CHECK(r.cache->idle_order(idle) && idle.size() == capacity && std::set<uint32_t>(idle.begin(), idle.end()) == cached);
    CHECK(std::is_sorted(idle.begin(), idle.end(), [&](uint32_t a, uint32_t b) {
        return rule.score[a] != rule.score[b] ? rule.score[a] > rule.score[b] : a > b;
    }));
}

// What reads or sets the order of the slots, while uses are counted and after.
void test_fade_order() {
    Rig::counting = true;
    Rig r(2, 8), other(2, 8);
    r.must_make(config(6, 2, 1, 2));
    Rig::counting = false;
    other.must_make(config(6, 2));
    std::string error;
    const auto manifest = [](Rig &rig) {
        std::vector<uint64_t> keys(6);
        keys.resize(rig.cache->manifest(keys.data(), 6));
        return keys;
    };
    const auto count = [&](uint32_t layer, std::vector<uint32_t> routed) {
        r.touch(layer, routed);
        std::vector<float> weights(8, 0.0f);
        for (uint32_t e : routed) weights[e] = 1.0f;
        r.cache->learn(0, layer, weights.data(), static_cast<uint32_t>(routed.size()), 0);
    };
    const auto refused = [&](uint32_t layer, uint32_t expert) {
        return !r.cache->set_recency({0, layer, expert}, ExpertCache::Recency::kLeastRecent) &&
               !r.cache->set_recency({0, layer, expert}, ExpertCache::Recency::kMostRecent);
    };
    const uint64_t one = uint64_t{1} << 32;
    r.touch(0, {0, 1});
    r.touch(1, {2, 3});
    r.touch(0, {4, 5});
    const auto before = manifest(r);
    CHECK(before == std::vector<uint64_t>({5, 4, one | 3, one | 2, 1, 0}));
    CHECK(!r.cache->learns());
    r.cache->learn(0, 0, nullptr, 2, 0);  // ignored
    r.cache->protect_decode(true, true);
    CHECK(manifest(r) == before);
    count(0, {0, 1});
    const auto counted = manifest(r);
    CHECK(counted == std::vector<uint64_t>({1, 0, 5, 4, one | 3, one | 2}));
    // The order is that of the counts, and nobody else may change it.
    CHECK(refused(0, 1) && refused(1, 2) && manifest(r) == counted);

    // A cache warmed from the saved keys holds the same experts in the same order.
    CHECK(other.cache->warm(counted.data(), 6, error) == 6 && manifest(other) == counted);

    // A slot that a failed load frees takes a warm key again, which is listed by its score.
    r.store.flip.insert(r.store.key({0, 0, 6}));
    RouteLease l;
    CHECK(!r.lease(0, {6}, l, error));
    r.cache->release(l);
    CHECK(r.cache->free_slots() == 1 && r.evicted == std::vector<uint32_t>({8 + 2}));
    const uint64_t back = one | 2;
    CHECK(r.cache->warm(&back, 1, error) == 1 && manifest(r) == counted);

    // A quarantined slot is never picked and leaves the order.
    CHECK(r.lease(1, {2}, l, error));
    r.cache->quarantine(l);
    CHECK(r.find(1, 2) == kNoSlot && manifest(r).size() == 5);
    r.touch(1, {7});
    CHECK(r.find(1, 7) != kNoSlot && r.find(1, 3) == kNoSlot && r.cache->stats().quarantined_slots == 1);

    // A prompt goes on with the LRU from there, and sets the order as it likes.
    const auto last = manifest(r);
    CHECK(r.cache->protect_decode(false) == 0 && !r.cache->learns() && manifest(r) == last);
    CHECK(r.cache->set_recency({0, 0, 1}, ExpertCache::Recency::kLeastRecent));
    r.touch(1, {0});
    CHECK(r.find(0, 1) == kNoSlot);
}

// learn() runs without the cache's lock: a policy that asks the cache something there gets an answer.
void test_learning_without_the_lock() {
    struct Asking final : EvictionPolicy {
        ExpertCache *cache = nullptr;
        uint32_t learned = 0, published = 0;
        LayerUse use;
        const char *name() const override { return "asking"; }
        void reset(uint32_t) override {}
        void inserted(uint32_t) override {}
        void used(uint32_t) override {}
        void demoted(uint32_t) override {}
        void removed(uint32_t) override {}
        void visit(const std::function<void(uint32_t)> &) const override {}
        bool pick(const std::function<bool(uint32_t)> &, uint32_t &) override { return false; }
        bool learns() const override { return true; }
        void learn(const LayerUse &u) override { learned += cache->free_slots(), use = u; }
        void publish() override { ++published; }
    };
    Rig r(3, 8);
    auto c = config(5, 2);
    c.slot_bytes = kSlot, c.layers = 3, c.experts = 8, c.mtp_layers = 1;
    r.buffer.assign(5 * kSlot, 0);
    auto policy = std::make_unique<Asking>();
    Asking &asked = *policy;
    std::string error;
    CHECK(ExpertCache::create(c, r.buffer.data(), r.buffer.size(), r.store, r.store, r.binder, std::move(policy), r.cache, error));
    asked.cache = r.cache.get();
    const float weights[8] = {};
    r.cache->learn(1, 0, weights, 2, 1);
    CHECK(asked.learned == 5 && asked.published == 1 && asked.use.row == 3 && asked.use.weights == weights);
    CHECK(asked.use.routed == 2 && asked.use.missed == 1);
}

// One thread decodes and learns while others look at the order and use the cache themselves.
void test_fade_threads() {
    Rig::counting = true;
    Rig r(4, 32);
    r.must_make(config(24, 4, 3, 4, 4));
    Rig::counting = false;
    r.cache->protect_decode(true, true);
    std::atomic<bool> stop{false}, ok{true};
    std::vector<std::thread> others;
    others.emplace_back([&] {
        std::vector<uint32_t> idle;
        idle.reserve(24);
        std::vector<uint64_t> keys(24);
        while (!stop) r.cache->idle_order(idle), ok = ok && r.cache->manifest(keys.data(), 24) <= 24;
    });
    others.emplace_back([&] {
        std::mt19937 rng(3);
        std::string error;
        while (!stop) {
            RouteLease l;
            ok = ok && r.lease(3, {static_cast<uint32_t>(rng() % 32)}, l, error) && r.holds(l.slots()[0]);
            r.cache->release(l);
        }
    });
    std::mt19937 rng(4);
    std::string error;
    for (uint32_t i = 0; i < 1500; ++i) {
        const uint32_t layer = i % 3, a = rng() % 8, b = 8 + rng() % 24;
        RouteLease l;
        CHECK(r.lease(layer, {a, b}, l, error));
        std::vector<float> weights(32, 0.0f);
        weights[a] = weights[b] = 1.0f;
        uint32_t missed = 0;
        for (const LeasedSlot &s : l.slots()) missed += !s.cached || s.prefetched;
        r.cache->learn(0, layer, weights.data(), 2, missed);
        const uint32_t x = rng() % 8, y = 8 + rng() % 24;
        CHECK(r.prefetch((layer + 1) % 3, {x, y}, error));
        for (const LeasedSlot &s : l.slots()) CHECK(r.holds(s));
        r.cache->release(l);
    }
    stop = true;
    for (std::thread &t : others) t.join();
    r.cache->drop_prefetch();
    r.cache->drain();
    CHECK(ok && r.cache->stats().failed_loads == 0 && r.binder.all_bytes_ok());
}

// ---- the cache ----

void test_setup_refusals() {
    Rig r(2, 8);
    std::string error;
    CHECK_REFUSED(r.make(config(0, 2), error), error, "above 0");
    CHECK_REFUSED(r.make(config(4, 0), error), error, "above 0");
    CHECK_REFUSED(r.make(config(4, 2, 0), error), error, "above 0");
    CHECK_REFUSED(r.make(config(1, 2), error), error, "capacity 1 is below top_k 2");
    CHECK_REFUSED(r.make(config(3, 2, 2), error), error, "capacity 3 is below top_k 2 x 2");
    // Room for the pinned routes, but not for a prefetch round on top.
    CHECK_REFUSED(r.make(config(5, 2, 2, 2), error), error, "plus a prefetch round of 2");
    CHECK_REFUSED(r.make(config(4, 9), error), error, "top_k 9 is above the 8 experts");
    CHECK_REFUSED(r.make(config(4, 2, 1, 0, 0), error), error, "reader threads");
    CHECK(r.make(config(6, 2, 2, 2), error));
    r.cache.reset();

    FakeStore store(2, 8);
    FakeBinder binder(store);
    std::vector<uint8_t> buffer(4 * kSlot);
    std::unique_ptr<ExpertCache> cache;
    CacheConfig c = config(4, 2);
    c.slot_bytes = kSlot;
    c.layers = 2;
    c.experts = 8;
    CHECK_REFUSED(ExpertCache::create(c, buffer.data(), buffer.size() - 1, store, store, binder, make_lru_policy(), cache, error),
                  error, "does not hold 4 slots");
    CHECK_REFUSED(ExpertCache::create(c, nullptr, buffer.size(), store, store, binder, make_lru_policy(), cache, error), error,
                  "does not hold");
    CHECK_REFUSED(ExpertCache::create(c, buffer.data(), buffer.size(), store, store, binder, nullptr, cache, error), error,
                  "eviction policy");
    c.slot_bytes = 0;
    CHECK_REFUSED(ExpertCache::create(c, buffer.data(), buffer.size(), store, store, binder, make_lru_policy(), cache, error),
                  error, "above 0");
    CHECK(!cache);
}

void test_load_and_hit() {
    Rig r(2, 8);
    r.store.max_chunk = 40;  // a slot arrives in three reads
    r.must_make(config(4, 2));
    std::string error;
    RouteLease a;
    CHECK(r.lease(1, {5, 3}, a, error));
    CHECK(a.slots().size() == 2 && r.holds(a.slots()[0]) && r.holds(a.slots()[1]));
    CHECK(a.slots()[0].key.expert == 5 && a.slots()[1].key.expert == 3);
    CHECK(!a.slots()[0].cached && !a.slots()[0].prefetched && a.slots()[0].generation == 1);
    for (const LeasedSlot &s : a.slots()) {
        const SlotInfo info = r.cache->slot(s.slot);
        CHECK(info.state == SlotState::kReady && info.pins == 1 && info.generation == s.generation && info.bound == 3);
        // Both blocks bound, in order, for this slot and generation, after the bytes landed.
        const auto b = r.binder.of(r.store.key(s.key));
        CHECK(b.size() == 2 && b[0].block == 0 && b[1].block == 1 && b[0].slot == s.slot && b[1].generation == s.generation);
    }
    CHECK(r.binder.all_bytes_ok());
    CacheStats st = r.cache->stats();
    CHECK(st.lookups == 2 && st.demand_misses == 2 && st.hits == 0 && st.loads == 2 && st.read_bytes == 2 * kSlot);
    CHECK(st.peak_pinned_slots == 2 && r.cache->free_slots() == 2);
    CHECK(r.cache->wait(a, 0, error) == WaitResult::kReady);

    // A second lookup while the first is pinned: hits on the same slots, nothing read or bound.
    RouteLease b;
    CHECK(r.lease(1, {3, 5}, b, error));
    CHECK(b.slots()[0].slot == a.slots()[1].slot && b.slots()[0].generation == a.slots()[1].generation && b.slots()[0].cached);
    CHECK(r.cache->slot(b.slots()[0].slot).pins == 2 && r.binder.count() == 4);
    st = r.cache->stats();
    CHECK(st.lookups == 4 && st.hits == 2 && st.demand_misses == 2 && st.read_bytes == 2 * kSlot);
    r.cache->release(a);
    CHECK(a.empty() && r.cache->slot(b.slots()[0].slot).pins == 1);
    r.cache->release(a);  // an empty lease: nothing happens
    r.cache->release(b);
    CHECK(r.cache->slot(r.find(1, 3)).pins == 0 && r.cache->stats().peak_pinned_slots == 2);
    CHECK(r.find(1, 4) == kNoSlot && r.find(2, 0) == kNoSlot);
}

// Side data: one more file, whose ranges start anywhere, cross pages and may be empty.
struct SideStore final : SlotCatalog, ByteSource {
    static constexpr uint64_t kArea = 40000;
    explicit SideStore(FakeStore &s) : slots(s) {
        uint64_t at = 5;
        for (uint64_t k = 0; k < uint64_t{s.layers} * s.experts; ++k) {
            SideSource side;
            side.file = s.layers;
            side.offset = at;
            side.bytes[0] = k % 3 == 1 ? 0 : 100 + 4001 * (k % 5);
            side.bytes[1] = k % 4 == 3 ? 0 : 7 + 3989 * (k % 4);
            side.at[1] = (side.bytes[0] + 31) / 16 * 16;
            at += side.bytes[0] + side.bytes[1];
            sides.push_back(side);
        }
        for (uint64_t i = 0; i < at; ++i) file.push_back(static_cast<uint8_t>(pattern(77, i) | 1));  // never zero
        for (SideSource &side : sides)
            side.crc32c = stblcrc::crc32c(0, file.data() + side.offset, side.bytes[0] + side.bytes[1]);
    }

    FakeStore &slots;
    std::vector<SideSource> sides;
    std::vector<uint8_t> file;
    std::atomic<uint64_t> max_chunk{0}, broken{UINT64_MAX}, side_bytes{0};
    std::atomic<bool> cut{false}, misplaced{false}, unaligned{false};

    bool locate(const ExpertKey &k, SlotSource &out, std::string &error) const override {
        if (!slots.locate(k, out, error)) return false;
        out.side = sides[slots.key(k)];
        if (misplaced) out.side.at[1] = kArea - out.side.bytes[1] + 1;
        return true;
    }
    int64_t read_at(uint32_t f, uint64_t offset, uint8_t *dst, uint64_t bytes, std::string &error) override {
        if (f < slots.layers) return slots.read_at(f, offset, dst, bytes, error);
        if (!max_chunk && (offset % 16384 || bytes % 16384 || reinterpret_cast<uintptr_t>(dst) % 16384)) unaligned = true;
        if (offset <= broken && broken < offset + bytes) {
            error = "injected side error";
            return -1;
        }
        const uint64_t size = cut ? file.size() / 2 : file.size();
        uint64_t n = offset < size ? std::min(bytes, size - offset) : 0;
        if (max_chunk) n = std::min<uint64_t>(n, max_chunk);
        if (n) memcpy(dst, file.data() + offset, n);
        side_bytes += n;
        return static_cast<int64_t>(n);
    }
    std::string name(uint32_t f) const override { return f < slots.layers ? slots.name(f) : "side.bin"; }

    // Whether a slot's area holds the key's parts and zeros around them.
    bool holds(uint64_t key, const uint8_t *area) const {
        std::vector<uint8_t> want(kArea);
        const SideSource &s = sides[key];
        std::copy_n(file.begin() + s.offset, s.bytes[0], want.begin());
        std::copy_n(file.begin() + s.offset + s.bytes[0], s.bytes[1], want.begin() + s.at[1]);
        return !memcmp(want.data(), area, kArea);
    }
};

struct SideBinder final : SlotBinder {
    const SideStore &store;
    FakeBinder &inner;
    const uint8_t *side;
    std::atomic<bool> ok{true};
    SideBinder(const SideStore &s, FakeBinder &b, const uint8_t *a) : store(s), inner(b), side(a) {}
    bool bind(const BlockBinding &b, std::string &error) override {
        // The first bind already sees the whole area.
        if (!store.holds(store.slots.key(b.key), side + uint64_t{b.slot} * SideStore::kArea)) ok = false;
        return inner.bind(b, error);
    }
};

void test_side_data() {
    std::string error;
    FakeStore slots(2, 16);
    SideStore store(slots);
    FakeBinder binder(slots);
    std::vector<uint8_t> buffer(6 * kSlot), side(6 * SideStore::kArea, 0xEE);
    binder.buffer = buffer.data();
    SideBinder checked(store, binder, side.data());
    std::unique_ptr<ExpertCache> cache;
    CacheConfig c = config(6, 4, 1, 0, 3);
    c.slot_bytes = kSlot, c.layers = 2, c.experts = 16, c.side_bytes = SideStore::kArea;
    const auto create = [&](uint8_t *area, uint64_t bytes) {
        return ExpertCache::create(c, buffer.data(), buffer.size(), store, store, checked, make_lru_policy(), cache, error, area, bytes);
    };
    CHECK_REFUSED(create(nullptr, side.size()), error, "side buffer");
    CHECK_REFUSED(create(side.data(), side.size() - 1), error, "does not hold 6 areas");
    CHECK(create(side.data(), side.size()));
    CHECK(c.slot_cost() == kSlot + SideStore::kArea);

    const auto lease = [&](uint32_t layer, std::vector<uint32_t> experts, RouteLease &out) {
        std::vector<ExpertKey> keys;
        for (uint32_t e : experts) keys.push_back({0, layer, e});
        return cache->acquire(keys.data(), static_cast<uint32_t>(keys.size()), out, error) &&
               cache->wait(out, -1, error) == WaitResult::kReady;
    };
    // Every key passes through reused slots, whole and in small reads.
    for (const uint64_t chunk : {0u, 777u}) {
        store.max_chunk = chunk;
        for (uint32_t layer = 0; layer < 2; ++layer)
            for (uint32_t e = 0; e < 16; e += 4) {
                RouteLease l;
                CHECK(lease(layer, {e, e + 1, e + 2, e + 3}, l));
                for (const LeasedSlot &s : l.slots()) CHECK(store.holds(slots.key(s.key), side.data() + s.slot * SideStore::kArea));
                cache->release(l);
            }
    }
    store.max_chunk = 0;
    CHECK(checked.ok && binder.all_bytes_ok() && !store.unaligned);
    const CacheStats st = cache->stats();
    CHECK(st.loads == 64 && st.read_bytes == 64 * kSlot + store.side_bytes && !st.failed_loads);

    // A failure names the side file, frees the slot and leaves the key loadable. The caller's next
    // lookup of a key that was never cached must not see it.
    const auto refused = [&](uint32_t e, const char *stage, const char *why) {
        const uint32_t free = cache->free_slots();
        RouteLease l;
        CHECK(!lease(0, {e}, l) && error.find(stage) != std::string::npos && error.find("side.bin") != std::string::npos &&
              error.find(why) != std::string::npos);
        cache->release(l);
        CHECK(cache->find({0, 0, e}) == kNoSlot && cache->free_slots() >= free);
    };
    store.broken = store.sides[4].offset;
    refused(4, "read failed", "injected side error");
    store.broken = UINT64_MAX;
    store.sides[5].crc32c ^= 1;
    refused(5, "crc failed", "side data has CRC32C");
    store.sides[5].crc32c ^= 1;
    store.cut = true;
    RouteLease late;
    CHECK(!lease(1, {4}, late) && error.find("short read") != std::string::npos);
    cache->release(late);
    store.cut = false;
    store.misplaced = true;
    CHECK_REFUSED(lease(0, {4}, late), error, "side bytes at offset", "area of 40000");
    store.misplaced = false;
    CHECK(lease(0, {4, 5}, late) && checked.ok);
    cache->release(late);
}

void test_reader_wakeup() {
    for (uint32_t readers : {1u, 8u}) {
        Rig r(1, 8);
        r.must_make(config(6, 2, 1, 2, readers));
        r.touch(0, {0, 1});
        ExpertKey warm[] = {{0, 0, 0}, {0, 0, 1}};
        ExpertKey mixed[] = {{0, 0, 1}, {0, 0, 2}};
        std::string error;
        RouteLease lease;
        for (int i = 0; i < 16; ++i) {
            CHECK(r.cache->prefetch(warm, 2, error));
            CHECK(r.cache->acquire(warm, 2, lease, error));
            CHECK(r.cache->wait(lease, 0, error) == WaitResult::kReady);
            r.cache->release(lease);
        }
        CHECK(r.cache->stats().loads == 2 && r.cache->stats().prefetch_reads == 0);
        CHECK(r.cache->acquire(mixed, 2, lease, error));
        CHECK(r.cache->wait(lease, 5000, error) == WaitResult::kReady);
        CHECK(lease.slots().size() == 2 && r.holds(lease.slots()[0]) && r.holds(lease.slots()[1]));
        r.cache->release(lease);

        // A later catalog failure must still wake the reader of the first guess.
        ExpertKey hints[] = {{0, 0, 3}, {0, 0, 4}};
        r.store.missing.insert(r.store.key(hints[1]));
        CHECK_REFUSED(r.cache->prefetch(hints, 2, error), error, "layer 0 expert 4");
        r.cache->drain();
        CHECK(r.cache->stats().loads == 4 && r.cache->stats().prefetch_reads == 1);
        CHECK(r.cache->acquire(hints, 1, lease, error));
        CHECK(r.cache->wait(lease, 0, error) == WaitResult::kReady);
        CHECK(lease.slots().size() == 1 && lease.slots()[0].prefetched && r.holds(lease.slots()[0]));
        r.cache->release(lease);
    }
}

void test_free_only_prefetch() {
    using Admission = ExpertCache::Admission;
    Rig r(1, 10);
    r.must_make(config(6, 2, 1, 2, 2));
    r.touch(0, {0, 1});
    r.touch(0, {2, 3});
    ExpertKey hints[] = {{0, 0, 4}, {0, 0, 5}};
    std::string error;
    CHECK(r.cache->prefetch(hints, 2, error, Admission::kFreeOnly));
    r.cache->drain();
    CHECK(r.cache->free_slots() == 0 && r.cache->stats().prefetch_reads == 2);
    r.touch(0, {4, 5});
    ExpertKey skipped[] = {{0, 0, 0}, {0, 0, 6}};
    CHECK(r.cache->prefetch(skipped, 2, error, Admission::kFreeOnly));
    r.cache->drain();
    CHECK(r.cache->stats().evictions == 0 && r.cache->stats().prefetch_reads == 2);
    CHECK(r.find(0, 0) != kNoSlot && r.find(0, 6) == kNoSlot);
    ExpertKey invalid[] = {{0, 0, 10}};
    CHECK(!r.cache->prefetch(invalid, 1, error, Admission::kFreeOnly));
    // The skipped call cannot hold the LRU key or leave a pending guess.
    ExpertKey normal[] = {{0, 0, 6}, {0, 0, 7}};
    CHECK(r.cache->prefetch(normal, 2, error));
    r.cache->drain();
    CHECK(r.find(0, 0) == kNoSlot && r.find(0, 1) == kNoSlot);
    CHECK(r.cache->stats().evictions == 2 && r.cache->stats().prefetch_reads == 4);
    r.touch(0, {6, 7});
}

// With a protected segment a guess that comes true stands where a miss would, behind the slots routed twice.
void test_guess_order() {
    Rig r(1, 10);
    r.must_make(config(6, 2, 1, 2, 2));
    r.touch(0, {0, 1});
    r.touch(0, {2, 3});
    r.touch(0, {4, 5});
    CHECK(r.cache->protect_decode(true) == 4);
    r.touch(0, {0, 1});
    std::vector<uint8_t> missing;
    r.cache->missing(0, 0, missing);
    CHECK(missing == std::vector<uint8_t>({0, 0, 0, 0, 0, 0, 1, 1, 1, 1}));
    ExpertKey hints[] = {{0, 0, 6}, {0, 0, 7}};
    std::string error;
    CHECK(r.cache->prefetch(hints, 2, error));
    r.cache->drain();
    r.touch(0, {6, 8});  // 6 came true, 7 did not and goes first
    CHECK(r.find(0, 7) == kNoSlot && r.find(0, 6) != kNoSlot && r.find(0, 8) != kNoSlot);
    r.touch(0, {9, 3});
    r.touch(0, {2, 7});
    CHECK(r.find(0, 0) != kNoSlot && r.find(0, 1) != kNoSlot && r.find(0, 6) == kNoSlot);
    CHECK(r.cache->stats().prefetch_hits == 1 && r.cache->stats().wasted_prefetches == 1);
}

// A guess that comes true is no miss: the adaptive limit stays, and with it every protected slot.
void test_guess_keeps_the_limit() {
    Rig r(1, 10);
    r.must_make(config(8, 2, 1, 2, 2));
    const auto order = [&] {
        uint64_t keys[8] = {};
        CHECK(r.cache->manifest(keys, 8) == 8);
        return std::vector<uint64_t>(keys, keys + 8);
    };
    for (uint32_t e = 0; e < 8; e += 2) r.touch(0, {e, e + 1});
    CHECK(r.cache->protect_decode(true, true) == 6);
    r.touch(0, {0, 1});
    r.touch(0, {2, 3});
    CHECK(order() == std::vector<uint64_t>({3, 2, 1, 0, 7, 6, 5, 4}));
    std::string error;
    CHECK(r.prefetch(0, {8}, error));
    r.cache->drain();
    r.touch(0, {8});
    CHECK(r.cache->stats().prefetch_hits == 1);
    CHECK(order() == std::vector<uint64_t>({3, 2, 1, 0, 8, 7, 6, 5}));
    // A miss takes five of the six protected slots.
    r.touch(0, {9});
    CHECK(order() == std::vector<uint64_t>({3, 9, 2, 1, 0, 8, 7, 6}));
}

void test_forward_leases() {
    Rig r(3, 256);
    std::string error;
    auto cfg = config(135, 64, 2);
    cfg.mtp_pins = 8;
    CHECK_REFUSED(r.make(cfg, error), error, "MTP pins");
    cfg.mtp_layers = 1;
    CHECK_REFUSED(r.make(cfg, error), error, "8 MTP pins");
    cfg.capacity = 136;
    cfg.prefetch_round = 1;
    CHECK_REFUSED(r.make(cfg, error), error, "prefetch round");
    cfg.prefetch_round = 0;
    r.must_make(cfg);
    std::vector<uint32_t> all;
    for (uint32_t e = 0; e < 64; ++e) all.push_back(e);
    RouteLease a, b, c;
    CHECK(r.lease(0, all, a, error) && r.lease(1, all, b, error));
    ExpertKey mtp[8];
    for (uint32_t i = 0; i < 8; ++i) mtp[i] = {1, 0, i};
    CHECK(r.cache->acquire(mtp, 8, c, error) && r.cache->wait(c, -1, error) == WaitResult::kReady);
    CHECK(r.cache->stats().draft_misses == 8 && !r.cache->stats().draft_hits);
    for (const auto *lease : {&a, &b, &c})
        for (const auto &s : lease->slots()) CHECK(r.holds(s));
    CHECK(r.cache->free_slots() == 0 && r.cache->stats().peak_pinned_slots == 136);
    RouteLease extra;
    CHECK(!r.lease(2, {8}, extra, error) && extra.empty());
    r.cache->quarantine(a);
    CHECK(r.cache->stats().quarantined_slots == 64);
    r.cache->release(b);
    r.cache->release(c);
    CHECK(r.lease(2, all, extra, error));
    for (const auto &s : extra.slots()) CHECK(r.holds(s));
    r.cache->release(extra);
}

void test_manifest() {
    Rig r(2, 8);
    r.must_make(config(4, 2));
    r.touch(0, {5, 6});
    std::string error;
    const uint64_t layer = uint64_t{1} << 32;
    const uint64_t keys[] = {5, UINT64_MAX, 8, layer + 3, layer + 3, 2, 0};
    CHECK(r.cache->warm(keys, 7, error) == 2);
    CHECK(r.cache->warm(keys, 7, error) == 0 && r.cache->free_slots() == 0);
    CHECK(r.cache->warm(nullptr, 1, error) == -1);
    CHECK(r.cache->stats().lookups == 2 && r.cache->stats().evictions == 0);
    CHECK(r.cache->manifest(nullptr, 0) == 4);
    uint64_t out[4] = {};
    CHECK(r.cache->manifest(out, 2) == 4 && out[0] == 6 && out[1] == 5 && !out[2]);
    CHECK(r.cache->manifest(out, 4) == 4 && out[2] == layer + 3 && out[3] == 2);
    r.touch(0, {0});
    CHECK(r.find(0, 2) == kNoSlot && r.find(0, 5) != kNoSlot);
    Rig bad(1, 8);
    bad.must_make(config(4, 2));
    bad.store.flip.insert(5);
    CHECK_REFUSED(bad.cache->warm(keys, 1, error) >= 0, error, "crc");
    CHECK(bad.cache->free_slots() == 4 && bad.cache->manifest(nullptr, 0) == 0);
}

void test_draft_group() {
    Rig r(2, 8);
    auto cfg = config(4, 2, 1, 2);
    cfg.mtp_layers = 1;
    r.must_make(cfg);
    const ExpertKey main{0, 0, 3}, mtp{1, 0, 3}, mixed[] = {main, mtp};
    RouteLease l;
    std::string error;
    CHECK(!r.cache->acquire(mixed, 2, l, error) && error == "acquire takes the keys of one layer, not of layers 0 and MTP 0");
    for (const ExpertKey &bad : {ExpertKey{1, 1, 3}, ExpertKey{2, 0, 3}, ExpertKey{0, 2, 3}}) {
        CHECK(!r.cache->acquire(&bad, 1, l, error));
        CHECK(!r.cache->prefetch(&bad, 1, error));
    }
    CHECK(r.cache->prefetch(&mtp, 1, error));
    r.touch(0, {3});
    CHECK(r.cache->find(main) != r.cache->find(mtp));
    CHECK(r.cache->acquire(&mtp, 1, l, error) && r.cache->wait(l, -1, error) == WaitResult::kReady);
    CHECK(l.slots()[0].prefetched && r.holds(l.slots()[0]));
    r.cache->release(l);
    uint64_t keys[2];
    CHECK(r.cache->manifest(keys, 2) == 2 && keys[0] == (uint64_t{2} << 32 | 3) && keys[1] == 3);
    Rig warm(2, 8);
    warm.must_make(cfg);
    CHECK(warm.cache->warm(keys, 2, error) == 2);
    CHECK(warm.cache->find(main) != warm.cache->find(mtp) && warm.binder.all_bytes_ok());
    r.touch(1, {1, 2});
    r.touch(1, {4});
    CHECK(r.cache->find(main) == kNoSlot && r.cache->find(mtp) != kNoSlot);
    const ExpertKey fault{1, 0, 4};
    r.store.flip.insert(r.store.key(fault));
    CHECK(r.cache->acquire(&fault, 1, l, error) && r.cache->wait(l, -1, error) == WaitResult::kFailed);
    CHECK(error.rfind("MTP layer 0 expert 4: crc failed for slot ", 0) == 0);
    r.cache->release(l);
    CHECK(r.cache->stats().draft_hits == 1 && r.cache->stats().draft_misses == 1);
    CHECK(r.cache->find(fault) == kNoSlot && r.binder.all_bytes_ok());
    // The same numbers in the main group keep their message.
    r.store.flip.insert(r.store.key({0, 0, 4}));
    CHECK(!r.lease(0, {4}, l, error) && error.rfind("layer 0 expert 4: crc failed for slot ", 0) == 0);
    r.cache->release(l);
}

void test_acquire_refusals() {
    Rig r(2, 8);
    r.must_make(config(4, 2, 1, 2));
    std::string error;
    RouteLease l;
    ExpertKey mtp[1] = {{1, 0, 3}};
    CHECK_REFUSED(r.cache->acquire(mtp, 1, l, error), error, "group 1", "group 0 (main) only");
    CHECK_REFUSED(r.cache->prefetch(mtp, 1, error), error, "group 1");
    ExpertKey far[1] = {{0, 2, 3}};
    CHECK_REFUSED(r.cache->acquire(far, 1, l, error), error, "layer 2 expert 3", "outside");
    ExpertKey wide[1] = {{0, 1, 8}};
    CHECK_REFUSED(r.cache->acquire(wide, 1, l, error), error, "layer 1 expert 8", "outside");
    ExpertKey twice[2] = {{0, 1, 4}, {0, 1, 4}};
    CHECK_REFUSED(r.cache->acquire(twice, 2, l, error), error, "layer 1 expert 4", "twice");
    ExpertKey mixed[2] = {{0, 0, 4}, {0, 1, 5}};
    CHECK_REFUSED(r.cache->acquire(mixed, 2, l, error), error, "one layer");
    ExpertKey three[3] = {{0, 0, 1}, {0, 0, 2}, {0, 0, 3}};
    CHECK_REFUSED(r.cache->acquire(three, 3, l, error), error, "1..2 keys");
    CHECK_REFUSED(r.cache->acquire(three, 0, l, error), error, "1..2 keys");
    CHECK_REFUSED(r.cache->acquire(nullptr, 1, l, error), error, "1..2 keys");
    CHECK(l.empty() && r.cache->stats().lookups == 0 && r.cache->free_slots() == 4);

    // A key the store does not hold, and one whose block leaves the slot: nothing is taken.
    r.store.missing.insert(r.store.key({0, 1, 6}));
    r.store.bad_block.insert(r.store.key({0, 1, 7}));
    ExpertKey gone[2] = {{0, 1, 2}, {0, 1, 6}};
    CHECK_REFUSED(r.cache->acquire(gone, 2, l, error), error, "layer 1 expert 6", "not in the store", "no such expert");
    ExpertKey bad[2] = {{0, 1, 2}, {0, 1, 7}};
    CHECK_REFUSED(r.cache->acquire(bad, 2, l, error), error, "layer 1 expert 7", "block of 33 bytes at offset 64");
    CHECK_REFUSED(r.cache->prefetch(gone, 2, error), error, "layer 1 expert 6", "not in the store");
    r.cache->drain();
    r.cache->drop_prefetch();
    CHECK(l.empty() && r.cache->free_slots() == 3 && r.find(1, 6) == kNoSlot);  // expert 2 of the prefetch landed

    CHECK(r.lease(1, {2}, l, error));
    RouteLease again;
    CHECK_REFUSED(r.cache->acquire(three, 2, l, error), error, "empty lease");
    r.cache->release(l);

    // Prefetch: off without a round, and never more outstanding than the round.
    CHECK_REFUSED(r.cache->prefetch(three, 3, error), error, "above the prefetch round of 2");
    CHECK(r.cache->prefetch(three, 2, error) && r.cache->prefetch(three, 2, error));  // the same two again: nothing new
    ExpertKey more[1] = {{0, 0, 5}};
    CHECK_REFUSED(r.cache->prefetch(more, 1, error), error, "on top of 2 outstanding");
    CHECK(r.cache->prefetch(nullptr, 0, error));
    Rig off(2, 8);
    off.must_make(config(4, 2));
    CHECK_REFUSED(off.cache->prefetch(more, 1, error), error, "prefetch is off");
}

void test_eviction_skips_pins() {
    Rig r(1, 12);
    r.must_make(config(4, 2, 2));
    std::string error;
    RouteLease a;
    CHECK(r.lease(0, {0, 1}, a, error));
    const uint32_t s0 = a.slots()[0].slot, s1 = a.slots()[1].slot;
    r.touch(0, {2, 3});
    // The cache is full, and experts 0 and 1 are least recently used, but pinned.
    r.touch(0, {4, 5});
    CHECK(r.evicted == std::vector<uint32_t>({2, 3}));
    CHECK(r.find(0, 0) == s0 && r.find(0, 1) == s1 && r.holds(a.slots()[0]) && r.holds(a.slots()[1]));
    CHECK(r.cache->slot(s0).generation == a.slots()[0].generation && r.cache->slot(s0).pins == 1);

    // Every slot pinned: the miss is refused, naming its key, and nothing changes.
    RouteLease b, c;
    CHECK(r.lease(0, {4, 5}, b, error));
    ExpertKey next[2] = {{0, 0, 6}, {0, 0, 7}};
    CHECK_REFUSED(r.cache->acquire(next, 2, c, error), error, "no slot can be taken", "demand read", "layer 0 expert 6", "all 4");
    CHECK(c.empty() && r.find(0, 6) == kNoSlot && r.evicted.size() == 2 && r.cache->stats().peak_pinned_slots == 4);
    for (uint32_t e : {0u, 1u, 4u, 5u}) CHECK(r.cache->slot(r.find(0, e)).pins == 1);

    // After the first route is released its slots go, least recently used first.
    r.cache->release(a);
    CHECK(r.lease(0, {6, 7}, c, error) && r.evicted == std::vector<uint32_t>({2, 3, 0, 1}));
    CHECK(c.slots()[0].slot == s0 && c.slots()[0].generation == 2 && r.holds(c.slots()[0]) && r.holds(b.slots()[0]));
    r.cache->release(b);
    r.cache->release(c);

    // A lookup that fails on its second miss lets go of the first: its slot loads and stays unpinned.
    Rig q(1, 12);
    q.must_make(config(5, 2, 2));
    RouteLease p0, p1, fail;
    CHECK(q.lease(0, {0, 1}, p0, error) && q.lease(0, {2, 3}, p1, error));
    q.touch(0, {4});
    CHECK_REFUSED(q.cache->acquire(next, 2, fail, error), error, "no slot can be taken", "layer 0 expert 7");
    q.cache->drain();
    CHECK(fail.empty() && q.find(0, 4) == kNoSlot && q.find(0, 7) == kNoSlot);
    const SlotInfo six = q.cache->slot(q.find(0, 6));
    CHECK(six.state == SlotState::kReady && six.pins == 0 && six.waiters == 0);
    q.cache->release(p0);
    q.cache->release(p1);
}

void test_load_failures() {
    std::string error;
    {
        // A read error: the lookup fails naming the key, the stage, the file and the offset; the
        // slot is free again; the other key of the route is cached and no longer pinned after release.
        Rig r(2, 8);
        r.must_make(config(4, 2));
        r.store.read_error.insert(r.store.key({0, 1, 5}));
        RouteLease l;
        CHECK_REFUSED(r.lease(1, {5, 2}, l, error), error, "layer 1 expert 5", "read failed", "slot 0 generation 1",
                      "file L01.bin", "offset 496", "injected I/O error");
        r.cache->drain();
        CHECK(!l.empty() && r.find(1, 5) == kNoSlot && r.cache->slot(0).state == SlotState::kFree);
        CHECK(r.binder.of(r.store.key({0, 1, 5})).empty() && r.cache->free_slots() == 3);
        CHECK(r.cache->wait(l, 0, error) == WaitResult::kFailed);
        r.cache->release(l);
        CHECK(r.cache->slot(r.find(1, 2)).pins == 0 && r.cache->stats().failed_loads == 1);
        // The fault gone, the same key loads.
        r.store.read_error.clear();
        r.touch(1, {5, 2});
        CHECK(r.find(1, 5) != kNoSlot && r.cache->stats().hits == 1);
    }
    {
        // A short read: the file ends halfway through the slot.
        Rig r(2, 8);
        r.must_make(config(4, 2));
        r.store.short_read.insert(r.store.key({0, 0, 3}));
        RouteLease l;
        CHECK_REFUSED(r.lease(0, {3}, l, error), error, "layer 0 expert 3", "read failed", "file L00.bin", "offset 352",
                      "short read: 48 of 96 bytes");
        CHECK(r.find(0, 3) == kNoSlot && r.cache->free_slots() == 4 && r.binder.count() == 0);
        r.cache->release(l);
    }
    {
        // A flipped bit after the read: the CRC of the block it is in catches it before any bind.
        Rig r(2, 8);
        r.must_make(config(4, 2));
        r.store.flip.insert(r.store.key({0, 1, 1}));
        RouteLease l;
        CHECK_REFUSED(r.lease(1, {1}, l, error), error, "layer 1 expert 1", "crc failed", "file L01.bin", "offset 176", "block 1",
                      "the store records");
        CHECK(r.find(1, 1) == kNoSlot && r.cache->free_slots() == 4 && r.binder.count() == 0);
        CHECK(r.cache->stats().failed_loads == 1 && r.cache->stats().loads == 0);
        r.cache->release(l);

        // Without the CRC check the damaged block reaches the binder.
        Rig u(2, 8);
        CacheConfig c = config(4, 2);
        c.verify_crc = false;
        u.must_make(c);
        u.store.flip.insert(u.store.key({0, 1, 1}));
        CHECK(u.lease(1, {1}, l, error) && !u.binder.all_bytes_ok());
        u.cache->release(l);
    }
    {
        // The second binding fails: both were tried, the slot is not published.
        Rig r(2, 8);
        r.must_make(config(4, 2));
        const uint64_t k = r.store.key({0, 1, 4});
        r.binder.fail.insert({k, 1});
        RouteLease l;
        CHECK_REFUSED(r.lease(1, {4}, l, error), error, "layer 1 expert 4", "bind failed", "block 1", "offset 464",
                      "injected bind failure");
        CHECK(r.find(1, 4) == kNoSlot && r.cache->slot(0).state == SlotState::kFree && r.cache->slot(0).pins == 0);
        CHECK(r.binder.of(k).size() == 2 && r.cache->stats().failed_loads == 1 && r.cache->stats().loads == 0);
        r.cache->release(l);
        CHECK(r.cache->free_slots() == 4);
        // The first binding fails: the second is not tried.
        r.binder.fail = {{k, 0}};
        CHECK_REFUSED(r.lease(1, {4}, l, error), error, "bind failed", "block 0", "offset 400");
        CHECK(r.binder.of(k).size() == 3 && r.find(1, 4) == kNoSlot);
        r.cache->release(l);
        // Bound again from scratch once the binder accepts it: the slot's third generation.
        r.binder.fail.clear();
        CHECK(r.lease(1, {4}, l, error) && l.slots()[0].generation == 3 && r.binder.of(k).size() == 5);
        r.cache->release(l);
    }
}

void test_generation_and_stale_pin() {
    Rig r(1, 8);
    r.must_make(config(2, 1));
    std::string error;
    RouteLease l;
    CHECK(r.lease(0, {1}, l, error));
    const uint32_t s = l.slots()[0].slot;
    const uint64_t g = l.slots()[0].generation;
    r.cache->release(l);
    r.touch(0, {2});
    // Expert 3 takes expert 1's slot: a new generation, both blocks bound for it.
    CHECK(r.lease(0, {3}, l, error) && l.slots()[0].slot == s && l.slots()[0].generation == g + 1 && r.holds(l.slots()[0]));
    const auto b = r.binder.of(r.store.key({0, 0, 3}));
    CHECK(b.size() == 2 && b[0].slot == s && b[0].generation == g + 1 && b[1].generation == g + 1 && b[1].block == 1);
    r.cache->release(l);
    // The reference a consumer kept from expert 1 no longer pins anything.
    CHECK_REFUSED(r.cache->pin(s, g, error), error, "stale");
    CHECK_REFUSED(r.cache->unpin(s, g, error), error, "stale");
    CHECK_REFUSED(r.cache->pin(7, 1, error), error, "out of range");
    // A second consumer by the current generation keeps the slot through later misses.
    CHECK(r.cache->pin(s, g + 1, error));
    r.touch(0, {4});
    r.touch(0, {5});
    CHECK(r.find(0, 3) == s && r.cache->slot(s).generation == g + 1 && r.find(0, 2) == kNoSlot);
    CHECK(r.cache->unpin(s, g + 1, error));
    CHECK_REFUSED(r.cache->unpin(s, g + 1, error), error, "no pin");
    r.touch(0, {6});
    r.touch(0, {7});
    CHECK(r.find(0, 3) == kNoSlot);
}

void test_quarantine() {
    Rig r(1, 12);
    r.must_make(config(4, 2));
    std::string error;
    RouteLease l, other;
    CHECK(r.lease(0, {0, 1}, l, error) && r.lease(0, {1}, other, error));
    const uint32_t q0 = l.slots()[0].slot, q1 = l.slots()[1].slot;
    const uint64_t g1 = l.slots()[1].generation;
    r.cache->quarantine(l);
    CHECK(l.empty() && r.cache->stats().quarantined_slots == 2);
    CHECK(r.cache->slot(q0).state == SlotState::kQuarantined && r.cache->slot(q1).state == SlotState::kQuarantined);
    CHECK(r.find(0, 0) == kNoSlot && r.find(0, 1) == kNoSlot);
    // The other consumer of expert 1 ends its pin without effect; nobody can pin it again.
    r.cache->release(other);
    CHECK_REFUSED(r.cache->pin(q1, g1, error), error, "cannot pin", "quarantined");
    // Every later load, the quarantined keys' included, lands in the two slots that are left.
    for (uint32_t e : {0u, 1u, 2u, 3u, 4u, 5u, 0u, 6u}) {
        RouteLease one;
        CHECK(r.lease(0, {e}, one, error) && one.slots()[0].slot != q0 && one.slots()[0].slot != q1 && r.holds(one.slots()[0]));
        r.cache->release(one);
    }
    CHECK(r.cache->slot(q0).state == SlotState::kQuarantined && r.cache->stats().quarantined_slots == 2);
    CHECK(r.evicted.size() == 6 && r.cache->free_slots() == 0);
    // With both usable slots pinned, a miss finds nothing: the quarantined ones do not count.
    RouteLease a, b, c;
    CHECK(r.lease(0, {7}, a, error) && r.lease(0, {8}, b, error));
    ExpertKey k[1] = {{0, 0, 9}};
    CHECK_REFUSED(r.cache->acquire(k, 1, c, error), error, "no slot can be taken");
    // Quarantining a lease whose load failed withdraws nothing.
    r.cache->release(a);
    r.store.read_error.insert(r.store.key({0, 0, 10}));
    CHECK(!r.lease(0, {10}, c, error));
    r.cache->quarantine(c);
    CHECK(r.cache->stats().quarantined_slots == 2 && r.cache->free_slots() == 1);
    r.cache->release(b);
}

void test_demand_before_prefetch() {
    Rig r(2, 8);
    r.must_make(config(8, 1, 1, 3, 1));
    std::string error;
    const uint64_t p1 = r.store.key({0, 1, 1}), p2 = r.store.key({0, 1, 2}), p3 = r.store.key({0, 1, 3});
    const uint64_t d = r.store.key({0, 0, 6});
    r.store.gate(p1);
    CHECK(r.prefetch(1, {1, 2, 3}, error));
    r.store.wait_entered(p1);
    CacheStats st = r.cache->stats();
    CHECK(st.prefetch_reads == 3 && st.lookups == 0);
    // The only reader is inside the first prefetch. A demand read queued now goes before the other two.
    ExpertKey k[1] = {{0, 0, 6}};
    RouteLease l;
    CHECK(r.cache->acquire(k, 1, l, error) && !l.slots()[0].ready);
    CHECK(r.cache->wait(l, 20, error) == WaitResult::kTimedOut && error.find("layer 0 expert 6") != std::string::npos &&
          error.find("still loading") != std::string::npos);
    r.store.open_gate(p1);
    CHECK(r.cache->wait(l, -1, error) == WaitResult::kReady && r.holds(l.slots()[0]));
    r.cache->drain();
    CHECK(r.store.read_order() == std::vector<uint64_t>({p1, d, p2, p3}));
    r.cache->release(l);
    // The guesses are ready and held; the layer's route takes one as a prefetch hit.
    for (uint32_t e : {1u, 2u, 3u}) CHECK(r.cache->slot(r.find(1, e)).state == SlotState::kReady && r.cache->slot(r.find(1, e)).holds == 1);
    CHECK(r.lease(1, {2}, l, error) && l.slots()[0].cached && l.slots()[0].prefetched && l.slots()[0].ready);
    st = r.cache->stats();
    CHECK(st.late_prefetch_hits == 0 && st.missed_guesses == 0);
    CHECK(st.prefetch_hits == 1 && st.wasted_prefetches == 2 && st.hits == 0 && st.demand_misses == 1 && st.cancelled_reads == 0);
    for (uint32_t e : {1u, 2u, 3u}) CHECK(r.cache->slot(r.find(1, e)).holds == 0);
    r.cache->release(l);
}

// A guess starts only once no lookup waits for bytes.
void test_guesses_yield() {
    Rig r(2, 8);
    r.must_make(config(8, 2, 1, 3, 4));
    std::string error;
    const uint64_t a = r.store.key({0, 0, 5}), b = r.store.key({0, 0, 6}), p1 = r.store.key({0, 1, 1}), p2 = r.store.key({0, 1, 2});
    r.store.gate(a), r.store.gate(b);
    ExpertKey k[2] = {{0, 0, 5}, {0, 0, 6}};
    RouteLease l;
    CHECK(r.cache->acquire(k, 2, l, error) && r.prefetch(1, {1, 2}, error));
    r.store.wait_entered(a), r.store.wait_entered(b);
    r.store.open_gate(a);
    CHECK(r.cache->wait(l, 20, error) == WaitResult::kTimedOut);
    CHECK(r.store.read_order().size() == 2);  // two readers are free, and one lookup still waits
    r.store.gate(p1);
    r.store.open_gate(b);
    CHECK(r.cache->wait(l, -1, error) == WaitResult::kReady);
    r.cache->release(l);
    // A guess under way that a lookup now waits for counts as well: the last guess stays queued behind it.
    r.store.wait_entered(p1);
    while (r.store.read_order().size() < 4) std::this_thread::yield();
    while (r.binder.of(p2).size() < 2) std::this_thread::yield();  // or the lookup below cancels its read
    CHECK(r.prefetch(1, {3}, error));
    while (r.store.read_order().size() < 5) std::this_thread::yield();
    ExpertKey late[1] = {{0, 1, 1}};
    CHECK(r.cache->acquire(late, 1, l, error) && l.slots()[0].prefetched && !l.slots()[0].ready);
    CHECK(r.prefetch(0, {1}, error));
    CHECK(r.cache->wait(l, 20, error) == WaitResult::kTimedOut && r.store.read_order().size() == 5);
    r.store.open_gate(p1);
    CHECK(r.cache->wait(l, -1, error) == WaitResult::kReady && r.holds(l.slots()[0]));
    r.cache->drain();
    CHECK(r.store.read_order().size() == 6 && r.store.read_order().back() == r.store.key({0, 0, 1}));
    CHECK(r.find(1, 2) != kNoSlot && r.binder.of(p2).size() == 2);
    r.cache->release(l);
}

// With guess_readers a guess starts only if it ends in time for the next lookup, and only a few run at once.
void test_guess_gate() {
    using Clock = std::chrono::steady_clock;
    using std::chrono::hours;
    using std::chrono::microseconds;
    const float chances[] = {0.1f, 0.9f, 0.2f, 0.3f, 0.4f, 0.5f};
    std::string error;
    const auto make = [&](Rig &r, uint32_t readers) {
        CacheConfig c = config(12, 2, 1, 6, 6);
        c.guess_readers = readers;
        r.must_make(c);
    };
    const auto hint = [&](Rig &r, uint32_t layer, std::vector<uint32_t> experts) {
        std::vector<ExpertKey> keys;
        for (uint32_t e : experts) keys.push_back({0, layer, e});
        CHECK(r.cache->prefetch(keys.data(), static_cast<uint32_t>(keys.size()), error, ExpertCache::Admission::kAllowEviction, chances));
    };
    // Time for a read that should not come to begin after all.
    const auto reads = [&](Rig &r, size_t n) {
        const auto until = Clock::now() + std::chrono::seconds(5);
        while (r.store.read_order().size() < n && Clock::now() < until) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return r.store.read_order().size() == n;
    };
    {
        // Six readers, but two guesses at a time, in their order.
        Rig r(2, 8);
        make(r, 2);
        for (uint32_t e = 0; e < 6; ++e) r.store.gate(r.store.key({0, 1, e}));
        hint(r, 1, {0, 1, 2, 3, 4, 5});
        for (uint32_t e = 0; e < 5; ++e) {
            CHECK(reads(r, e + 2));
            r.store.open_gate(r.store.key({0, 1, e}));
        }
        r.store.open_gate(r.store.key({0, 1, 5}));
        CHECK(reads(r, 6));
        r.cache->drain();
        r.cache->drop_prefetch();
        // A guess that a lookup waits for is no guess any more: two others could run beside it.
        r.store.gate(r.store.key({0, 0, 1}));
        hint(r, 0, {1});
        CHECK(reads(r, 7));
        ExpertKey late[1] = {{0, 0, 1}};
        RouteLease l;
        CHECK(r.cache->acquire(late, 1, l, error) && l.slots()[0].prefetched && !l.slots()[0].ready);
        hint(r, 1, {6, 7});
        CHECK(reads(r, 7));
        r.store.open_gate(r.store.key({0, 0, 1}));
        CHECK(r.cache->wait(l, -1, error) == WaitResult::kReady && reads(r, 9));
        r.cache->release(l);
    }
    {
        // Right before a lookup only the likely guess starts, the second one. Once there is time the others follow.
        Rig r(2, 8);
        make(r, 4);
        r.cache->expect_lookup(Clock::now());
        hint(r, 1, {1, 2, 3});
        CHECK(reads(r, 1) && r.store.read_order()[0] == r.store.key({0, 1, 2}));
        r.cache->expect_lookup({}, microseconds(100));
        CHECK(reads(r, 1));
        r.cache->expect_lookup({}, hours(1));
        CHECK(reads(r, 3));
        r.cache->drop_prefetch();
        // The lookup itself does not ask the gate. It takes over the guess that did not start, and drops the other.
        r.cache->expect_lookup(Clock::now());
        hint(r, 0, {5, 6});
        CHECK(reads(r, 4) && r.store.read_order()[3] == r.store.key({0, 0, 6}));
        hint(r, 1, {4, 7});
        ExpertKey route[2] = {{0, 0, 5}, {0, 0, 7}};
        RouteLease l;
        CHECK(r.cache->acquire(route, 2, l, error) && r.cache->wait(l, 5000, error) == WaitResult::kReady);
        CHECK(l.slots()[0].prefetched && !l.slots()[0].ready && r.holds(l.slots()[0]) && r.holds(l.slots()[1]));
        r.cache->release(l);
        // Neither does a warm start, and drain() opens the gate for what is left.
        r.cache->drop_prefetch();
        hint(r, 1, {5});
        const uint64_t warm[] = {uint64_t{1} << 32 | 0, uint64_t{1} << 32 | 6};
        CHECK(r.cache->warm(warm, 2, error) == 2);
        CHECK(r.cache->slot(r.find(1, 5)).state == SlotState::kReading);
        r.cache->drain();
        CHECK(r.cache->slot(r.find(1, 5)).state == SlotState::kReady && r.cache->stats().failed_loads == 0);
    }
}

// Many short rounds of guesses, right, wrong and wanted again.
void test_guess_storm(uint32_t guess_readers) {
    Rig r(4, 32);
    CacheConfig shape = config(24, 4, 2, 6, 6);
    shape.guess_readers = guess_readers;
    r.must_make(shape);
    CHECK(r.cache->protect_decode(true, true) == 18);
    std::mt19937 rng(7);
    std::string error;
    for (int i = 0; i < 6000; ++i) {
        std::vector<uint32_t> experts, guesses;
        const auto draw = [&](std::vector<uint32_t> &v, size_t n) {
            while (v.size() < n) {
                const uint32_t e = rng() % (rng() % 2 ? 6 : 32);
                if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
            }
        };
        draw(experts, 1 + rng() % 4), draw(guesses, rng() % 7);
        std::vector<ExpertKey> keys, next;
        for (uint32_t e : experts) keys.push_back({0, uint32_t(i) % 4, e});
        for (uint32_t e : guesses) next.push_back({0, uint32_t(i + 1) % 4, e});
        RouteLease l;
        CHECK(r.cache->acquire(keys.data(), static_cast<uint32_t>(keys.size()), l, error));
        const std::vector<float> chances(next.size(), float(rng() % 8) / 8);
        r.cache->expect_lookup(std::chrono::steady_clock::now() + std::chrono::microseconds(rng() % 2000), std::chrono::microseconds(rng() % 1000));
        CHECK(r.cache->prefetch(next.data(), static_cast<uint32_t>(next.size()), error, ExpertCache::Admission::kAllowEviction, chances.data()));
        CHECK(r.cache->wait(l, 5000, error) == WaitResult::kReady);
        for (const LeasedSlot &s : l.slots()) CHECK(r.holds(s));
        r.cache->release(l);
    }
    r.cache->drop_prefetch();
    r.cache->drain();
    const auto st = r.cache->stats();
    CHECK(st.failed_loads == 0 && r.binder.all_bytes_ok() && st.prefetch_hits > 100 && st.cancelled_reads > 0);  // fewer are cancelled on a busy host
    CHECK(st.prefetch_hits + st.wasted_prefetches == st.prefetch_reads);
}

void test_prefetch_cancel() {
    Rig r(2, 8);
    r.must_make(config(8, 2, 2, 3, 1));
    std::string error;
    const uint64_t p1 = r.store.key({0, 1, 1}), p3 = r.store.key({0, 1, 3}), x = r.store.key({0, 1, 6});
    r.store.gate(p1);
    CHECK(r.prefetch(1, {1, 2, 3}, error));
    r.store.wait_entered(p1);
    CHECK(r.cache->free_slots() == 5);
    // Layer 1 routes expert 3 and one nobody guessed. Expert 2's read has not begun: it is dropped
    // and its slot is free at once. Expert 1's is under way: it keeps its slot until it lands.
    ExpertKey k[2] = {{0, 1, 3}, {0, 1, 6}};
    RouteLease l;
    CHECK(r.cache->acquire(k, 2, l, error));
    CHECK(l.slots()[0].cached && l.slots()[0].prefetched && !l.slots()[1].cached);
    // Neither is ready: the guess's read waits behind expert 1's, the miss has just been queued.
    CHECK(!l.slots()[0].ready && !l.slots()[1].ready);
    CHECK(r.find(1, 2) == kNoSlot && r.cache->free_slots() == 5);  // one freed, one taken by expert 6
    const uint32_t s1 = r.find(1, 1);
    CHECK(s1 != kNoSlot && r.cache->slot(s1).state == SlotState::kReading && r.cache->slot(s1).holds == 0);
    CacheStats st = r.cache->stats();
    CHECK(st.late_prefetch_hits == 1 && st.missed_guesses == 1);
    CHECK(st.wasted_prefetches == 2 && st.cancelled_reads == 1 && st.prefetch_hits == 1 && st.demand_misses == 1);
    r.store.open_gate(p1);
    CHECK(r.cache->wait(l, -1, error) == WaitResult::kReady && r.holds(l.slots()[0]) && r.holds(l.slots()[1]));
    r.cache->drain();
    // The promoted guess was read before the miss queued after it; the cancelled one was never bound.
    CHECK(r.store.read_order() == std::vector<uint64_t>({p1, p3, x}));
    CHECK(r.find(1, 1) == kNoSlot && r.cache->slot(s1).state == SlotState::kFree && r.binder.of(p1).empty());
    st = r.cache->stats();
    CHECK(st.cancelled_reads == 2 && st.loads == 2 && st.failed_loads == 0 && r.cache->free_slots() == 6);
    CHECK(st.revived_reads == 0);
    r.cache->release(l);
}

void test_cancelled_prefetch_wanted_again() {
    Rig r(2, 8);
    r.must_make(config(8, 1, 2, 2, 1));
    std::string error;
    const uint64_t p1 = r.store.key({0, 1, 1});
    r.store.gate(p1);
    CHECK(r.prefetch(1, {1}, error));
    r.store.wait_entered(p1);
    // The layer routes another expert: the guess is wasted while its read is under way.
    ExpertKey other[1] = {{0, 1, 4}}, same[1] = {{0, 1, 1}};
    RouteLease a, b;
    CHECK(r.cache->acquire(other, 1, a, error) && r.cache->stats().wasted_prefetches == 1);
    // The next token routes the guessed expert before the read landed: it joins the read.
    CHECK(r.cache->acquire(same, 1, b, error) && b.slots()[0].cached && !b.slots()[0].prefetched);
    CHECK(r.cache->slot(b.slots()[0].slot).waiters == 1 && r.cache->stats().revived_reads == 1);
    r.store.open_gate(p1);
    CHECK(r.cache->wait(b, -1, error) == WaitResult::kReady && r.cache->wait(a, -1, error) == WaitResult::kReady);
    CHECK(r.holds(b.slots()[0]) && r.cache->slot(b.slots()[0].slot).pins == 1 && r.binder.of(p1).size() == 2);
    CHECK(r.cache->stats().cancelled_reads == 0 && r.cache->stats().hits == 1 && r.cache->stats().revived_reads == 1);
    r.cache->release(a);
    r.cache->release(b);

    // The same, but a new prefetch names the expert again instead: the read is kept and held.
    Rig q(2, 8);
    q.must_make(config(8, 1, 2, 2, 1));
    q.store.gate(p1);
    CHECK(q.prefetch(1, {1}, error));
    q.store.wait_entered(p1);
    CHECK(q.cache->acquire(other, 1, a, error) && q.cache->stats().revived_reads == 0);
    CHECK(q.prefetch(1, {1}, error) && q.cache->stats().revived_reads == 1);
    q.store.open_gate(p1);
    q.cache->drain();
    const uint32_t s = q.find(1, 1);
    CHECK(s != kNoSlot && q.cache->slot(s).state == SlotState::kReady && q.cache->slot(s).holds == 1);
    CHECK(q.cache->stats().cancelled_reads == 0 && q.cache->wait(a, -1, error) == WaitResult::kReady);
    q.cache->release(a);
}

void test_prefetch_holds_and_demotes() {
    Rig r(2, 12);
    r.must_make(config(5, 1, 1, 2));
    std::string error;
    for (uint32_t e : {0u, 1u, 2u}) r.touch(1, {e});
    // Expert 0 of layer 1 is least recently used. A guess holds it; a second guess is read.
    CHECK(r.prefetch(1, {0, 9}, error));
    r.cache->drain();
    CHECK(r.cache->slot(r.find(1, 0)).holds == 1 && r.cache->stats().prefetch_reads == 1);
    // Layer 0 misses twice with one free slot: the eviction passes over the held guesses.
    r.touch(0, {5});
    r.touch(0, {6});
    CHECK(r.evicted == std::vector<uint32_t>({12 + 1}) && r.find(1, 0) != kNoSlot && r.find(1, 9) != kNoSlot);
    // Layer 1 routes neither guess. The one that was read is wasted and goes first, ahead of
    // expert 0, which was only held and keeps the place it had: least recently used of the rest.
    r.touch(1, {7});
    CHECK(r.evicted == std::vector<uint32_t>({12 + 1, 12 + 9}) && r.cache->stats().wasted_prefetches == 1);
    r.touch(1, {8});
    CHECK(r.evicted == std::vector<uint32_t>({12 + 1, 12 + 9, 12 + 0}));

    // drop_prefetch wastes every outstanding guess: the last one issued is evicted first.
    Rig q(2, 12);
    q.must_make(config(4, 1, 1, 2));
    q.touch(0, {0});
    CHECK(q.prefetch(1, {3, 4}, error));
    q.cache->drain();
    q.cache->drop_prefetch();
    CHECK(q.cache->stats().wasted_prefetches == 2 && q.cache->slot(q.find(1, 3)).holds == 0);
    q.touch(0, {1});
    q.touch(0, {2});
    q.touch(0, {5});
    CHECK(q.evicted == std::vector<uint32_t>({12 + 4, 12 + 3}));

    // A guess with no slot to take is skipped, not an error.
    Rig p(2, 12);
    p.must_make(config(3, 1, 1, 2));
    RouteLease a, b, c;
    CHECK(p.lease(0, {0}, a, error) && p.lease(0, {1}, b, error) && p.lease(0, {2}, c, error));
    CHECK(p.prefetch(1, {3, 4}, error) && p.cache->stats().prefetch_skipped == 2 && p.cache->stats().prefetch_reads == 0);
    for (RouteLease *l : {&a, &b, &c}) p.cache->release(*l);
}

// The smallest capacity create() takes, with a reader for every guess of two rounds: the reads of
// wasted guesses are still under way when the next round is hinted.
void test_prefetch_at_the_floor() {
    Rig r(4, 16);
    r.must_make(config(4, 2, 1, 2, 8));
    std::string error;
    r.touch(0, {0, 1});
    // Both guesses of layer 1 and of layer 2 would be slow reads.
    const uint64_t slow[] = {r.store.key({0, 1, 0}), r.store.key({0, 1, 1}), r.store.key({0, 2, 0}), r.store.key({0, 2, 1})};
    for (uint64_t k : slow) r.store.gate(k);
    CHECK(r.prefetch(1, {0, 1}, error) && r.cache->stats().prefetch_reads == 2);
    r.store.wait_entered(slow[0]);
    r.store.wait_entered(slow[1]);
    r.touch(1, {2, 3});
    // Two slots hold those reads. A guess, cached or not, could keep one of the other two from layer 2.
    CHECK(r.prefetch(2, {0, 1}, error) && r.prefetch(1, {2}, error));
    CHECK(r.cache->stats().prefetch_reads == 2 && r.cache->stats().prefetch_skipped == 3);
    CHECK(r.cache->slot(r.find(1, 2)).holds == 0);
    // A guess that names one of the reads under way takes no other slot.
    CHECK(r.prefetch(1, {0}, error) && r.cache->stats().revived_reads == 1 && r.cache->slot(r.find(1, 0)).holds == 1);
    RouteLease l;
    CHECK(r.lease(2, {4, 5}, l, error) && r.holds(l.slots()[0]) && r.holds(l.slots()[1]));
    r.cache->release(l);
    for (uint64_t k : slow) r.store.open_gate(k);
    r.cache->drain();
    // Once they landed the round is whole again.
    r.cache->drop_prefetch();
    CHECK(r.prefetch(3, {0, 1}, error) && r.cache->stats().prefetch_reads == 4 && r.cache->stats().prefetch_skipped == 3);
    r.cache->drain();
    CHECK(r.lease(3, {0, 1}, l, error) && l.slots()[0].prefetched && l.slots()[1].prefetched);
    r.cache->release(l);
}

// Whether every load ends in time, leaving each slot free or ready. drain() has no deadline, so a
// load that no reader takes would hang the test there.
bool loads_end(const ExpertCache &cache) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (uint32_t s = 0; s < cache.config().capacity;) {
        const SlotState state = cache.slot(s).state;
        if (state != SlotState::kReading && state != SlotState::kBinding) {
            ++s;
            continue;
        }
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

// Runs `call` on a fresh cache with memory running out at its first allocation, then at its
// second, and so on until it gets all it asks for. Memory stays short while the exception unwinds,
// so the cleanup may not allocate either. After each interruption the loads already queued must
// land, no pin, waiter or hold may be left behind, and `retry` must succeed on the same cache.
void interrupt_each_allocation(const CacheConfig &c, const std::function<void(Rig &)> &prepare,
                               const std::function<bool(Rig &, std::string &)> &call,
                               const std::function<void(Rig &)> &retry) {
    int64_t allowed = 0;
    for (bool interrupted = true; interrupted; ++allowed) {
        Rig r(2, 128);
        r.must_make(c);
        prepare(r);
        const int failures = g_failures;
        std::string error;
        interrupted = false;
        t_allocations_left = allowed;
        try {
            CHECK(call(r, error));
        } catch (const std::bad_alloc &) {
            interrupted = true;
        }
        t_allocations_left = -1;
        for (uint64_t k : std::set<uint64_t>(r.store.gated)) r.store.open_gate(k);
        CHECK(loads_end(*r.cache));
        if (g_failures == failures && interrupted) {
            r.cache->drop_prefetch();
            uint32_t ready = 0;
            for (uint32_t s = 0; s < c.capacity; ++s) {
                const SlotInfo info = r.cache->slot(s);
                CHECK(info.pins == 0 && info.waiters == 0 && info.holds == 0);
                ready += info.state == SlotState::kReady;
            }
            CHECK(ready + r.cache->free_slots() == c.capacity);
            CHECK(r.cache->stats().evictions == r.evicted.size());
            retry(r);
            CHECK(r.cache->stats().failed_loads == 0 && r.binder.all_bytes_ok());
        }
        if (g_failures != failures) {
            fprintf(stderr, "with %lld allocations allowed\n", static_cast<long long>(allowed));
            return;  // a stranded load makes every later round wait for its deadline as well
        }
    }
    CHECK(allowed > 40);  // at least one interruption per load
}

// A call that runs out of memory while it schedules loads leaves a cache that still works.
void test_interrupted_scheduling() {
    // More loads than a block of libstdc++'s deque holds (32), so that some push onto a load queue
    // allocates whatever the queue's position.
    constexpr uint32_t kLoads = 40;
    std::vector<ExpertKey> guesses, misses, route = {{0, 0, 0}};
    std::vector<uint64_t> manifest;
    for (uint32_t i = 1; i <= kLoads; ++i) {
        guesses.push_back({0, 0, i});
        misses.push_back({0, 0, kLoads + i});
        manifest.push_back(i);
    }
    route.insert(route.end(), guesses.begin(), guesses.end());
    route.insert(route.end(), misses.begin(), misses.end());
    const uint32_t width = static_cast<uint32_t>(route.size());

    // acquire: one key is ready, 40 join guesses still queued behind a gated read, and 40 miss with
    // too few free slots, so the last ones evict.
    RouteLease lease;
    interrupt_each_allocation(
        config(width + kLoads + 1, width, 1, kLoads + 1, 1),
        [&](Rig &r) {
            std::vector<uint32_t> resident = {0};
            for (uint32_t e = width; e < 128; ++e) resident.push_back(e);
            r.touch(0, resident);
            const uint64_t blocker = r.store.key({0, 1, 0});
            r.store.gate(blocker);
            std::string error;
            CHECK(r.prefetch(1, {0}, error));
            r.store.wait_entered(blocker);
            CHECK(r.cache->prefetch(guesses.data(), kLoads, error) && r.cache->stats().prefetch_skipped == 0);
            CHECK(r.cache->free_slots() < kLoads);
        },
        [&](Rig &r, std::string &error) { return r.cache->acquire(route.data(), width, lease, error); },
        [&](Rig &r) {
            std::string error;
            CHECK(lease.empty());
            CHECK(r.cache->acquire(route.data(), width, lease, error));
            CHECK(r.cache->wait(lease, 5000, error) == WaitResult::kReady && lease.slots().size() == width);
            for (const LeasedSlot &s : lease.slots()) CHECK(r.holds(s) && r.cache->slot(s.slot).pins == 1);
            r.cache->release(lease);
            // Every read that was counted was published, once.
            const CacheStats st = r.cache->stats();
            CHECK(st.loads == st.demand_misses + st.prefetch_reads);
        });

    // prefetch: two guesses are cached and only held, 40 are read.
    std::vector<ExpertKey> hints = {{0, 0, 0}, {0, 0, 127}};
    hints.insert(hints.end(), guesses.begin(), guesses.end());
    const uint32_t round = static_cast<uint32_t>(hints.size());
    interrupt_each_allocation(
        config(round + 2, 2, 1, round, 1), [](Rig &r) { r.touch(0, {0, 127}); },
        [&](Rig &r, std::string &error) { return r.cache->prefetch(hints.data(), round, error); },
        [&](Rig &r) {
            std::string error;
            CHECK(r.cache->prefetch(hints.data(), round, error) && loads_end(*r.cache));
            for (const ExpertKey &k : hints) CHECK(r.cache->slot(r.cache->find(k)).holds == 1);
            CHECK(r.cache->stats().prefetch_reads == kLoads && r.cache->stats().prefetch_skipped == 0);
        });

    // warm: 40 free slots are filled from a manifest.
    interrupt_each_allocation(
        config(kLoads, 2, 1, 0, 1), [](Rig &) {},
        [&](Rig &r, std::string &error) { return r.cache->warm(manifest.data(), kLoads, error) == int(kLoads); },
        [&](Rig &r) {
            std::string error;
            const int left = static_cast<int>(r.cache->free_slots());
            CHECK(r.cache->warm(manifest.data(), kLoads, error) == left);
            CHECK(r.cache->manifest(nullptr, 0) == kLoads && r.cache->stats().loads == kLoads);
        });
}

// The cache is destroyed with one read under way and two queued behind it.
void test_close_with_loads() {
    Rig r(2, 8);
    r.must_make(config(8, 1, 2, 1, 1));
    std::string error;
    const uint64_t running = r.store.key({0, 0, 1}), queued = r.store.key({0, 0, 2});
    r.store.gate(running);
    RouteLease a, b;
    ExpertKey first[1] = {{0, 0, 1}}, second[1] = {{0, 0, 2}};
    CHECK(r.cache->acquire(first, 1, a, error));
    r.store.wait_entered(running);
    CHECK(r.cache->acquire(second, 1, b, error) && r.prefetch(1, {3}, error));
    const LeasedSlot kept = a.slots()[0];
    ExpertCache *closing = r.cache.release();
    std::thread closer([closing] { delete closing; });
    // The queued load ends at once, before the gated one, which the destructor waits for.
    CHECK(closing->wait(b, 5000, error) == WaitResult::kFailed && error == "layer 0 expert 2: the cache was closed");
    r.store.open_gate(running);
    closer.join();
    CHECK(r.store.read_order() == std::vector<uint64_t>({running}) && r.binder.of(queued).empty());
    CHECK(r.holds(kept) && r.binder.of(running).size() == 2 && r.binder.all_bytes_ok());
}

// ---- threads ----

// Four layers, one thread each: acquire, check the pinned bytes, prefetch for the layer's next
// route, release. Slots are evicted and reused throughout; a pinned slot must never change.
void test_threads() {
    Rig r(4, 16);
    r.must_make(config(24, 2, 4, 8, 4));
    std::mutex mu;
    int bad = 0;
    std::vector<std::thread> threads;
    for (uint32_t layer = 0; layer < 4; ++layer) {
        threads.emplace_back([&, layer] {
            uint64_t x = 0x1234567 + layer;
            const auto next = [&x] {
                x = x * 6364136223846793005ull + 1442695040888963407ull;
                return static_cast<uint32_t>(x >> 33);
            };
            int wrong = 0;
            for (int i = 0; i < 400; ++i) {
                const uint32_t a = next() % 16, b = (a + 1 + next() % 15) % 16;
                RouteLease lease;
                std::string error;
                if (!r.lease(layer, {a, b}, lease, error)) {
                    ++wrong;
                    fprintf(stderr, "thread %u: %s\n", layer, error.c_str());
                } else {
                    for (const LeasedSlot &s : lease.slots()) wrong += !r.holds(s);
                    if (!r.prefetch(layer, {next() % 16, next() % 16}, error)) ++wrong;
                    for (const LeasedSlot &s : lease.slots()) wrong += !r.holds(s);
                }
                r.cache->release(lease);
            }
            std::lock_guard<std::mutex> lock(mu);
            bad += wrong;
        });
    }
    for (std::thread &t : threads) t.join();
    r.cache->drop_prefetch();
    r.cache->drain();
    const CacheStats st = r.cache->stats();
    CHECK(bad == 0 && st.lookups == 4 * 400 * 2 && st.failed_loads == 0 && st.evictions > 0 && r.binder.all_bytes_ok());
    CHECK(st.hits + st.prefetch_hits + st.demand_misses == st.lookups && st.peak_pinned_slots <= 8);
    for (uint32_t s = 0; s < 24; ++s) {
        const SlotInfo info = r.cache->slot(s);
        CHECK(info.pins == 0 && info.waiters == 0 && info.holds == 0 &&
              (info.state == SlotState::kReady || info.state == SlotState::kFree));
    }
}

// ---- real files ----

bool write_file(const std::string &path, const std::vector<uint8_t> &bytes) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    return fclose(f) == 0 && ok;
}

void test_posix_files(const std::string &dir) {
    const uint32_t layers = 2, experts = 6;
    FakeStore store(layers, experts);  // the catalog only; the bytes come from the files
    std::vector<std::string> paths;
    for (uint32_t l = 0; l < layers; ++l) {
        std::vector<uint8_t> bytes(kHeader, 0xAB);
        for (uint32_t e = 0; e < experts; ++e) {
            const std::vector<uint8_t> v = slot_bytes(l * experts + e);
            bytes.insert(bytes.end(), v.begin(), v.end());
        }
        if (l == 1) bytes.resize(bytes.size() - 10);  // the last expert of layer 1 is cut short
        paths.push_back(dir + "/" + store.name(l));
        CHECK(write_file(paths.back(), bytes));
    }
    std::string error;
    PosixFiles files;
    CHECK_REFUSED(files.open({paths[0], dir + "/absent.bin"}, true, error), error, "cannot open absent.bin");
    CHECK(error.find(dir) == std::string::npos);  // the message names no directory
    uint8_t byte = 0;
    CHECK(files.read_at(0, 0, &byte, 1, error) == -1 && error.find("not open") != std::string::npos);
    CHECK(files.open(paths, true, error) && files.name(1) == "L01.bin" && files.name(9) == "file 9");
    CHECK(files.read_at(0, 0, &byte, 1, error) == 1 && byte == 0xAB);
    CHECK(files.read_at(0, kHeader + experts * kSlot, &byte, 1, error) == 0);

    FakeBinder binder(store);
    std::vector<uint8_t> buffer(4 * kSlot, 0xEE);
    binder.buffer = buffer.data();
    CacheConfig c = config(4, 2);
    c.slot_bytes = kSlot;
    c.layers = layers;
    c.experts = experts;
    std::unique_ptr<ExpertCache> cache;
    CHECK(ExpertCache::create(c, buffer.data(), buffer.size(), store, files, binder, make_lru_policy(), cache, error));
    if (!cache) return;
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t e = 0; e + 2 < experts; e += 2) {
            ExpertKey keys[2] = {{0, l, e}, {0, l, e + 1}};
            RouteLease lease;
            CHECK(cache->acquire(keys, 2, lease, error) && cache->wait(lease, -1, error) == WaitResult::kReady);
            for (const LeasedSlot &s : lease.slots()) {
                const std::vector<uint8_t> v = slot_bytes(store.key(s.key));
                CHECK(memcmp(buffer.data() + s.buffer_offset, v.data(), kSlot) == 0);
            }
            cache->release(lease);
        }
    }
    CHECK(cache->stats().read_bytes == 8 * kSlot && cache->stats().loads == 8 && binder.all_bytes_ok());
    // The cut slot: the read stops 10 bytes early, named with the file and the offset it stopped at.
    ExpertKey last[1] = {{0, 1, experts - 1}};
    RouteLease lease;
    CHECK(cache->acquire(last, 1, lease, error));
    CHECK_REFUSED(cache->wait(lease, -1, error) == WaitResult::kReady, error, "layer 1 expert 5", "read failed", "file L01.bin",
                  "offset 582", "short read: 86 of 96 bytes");
    cache->release(lease);
    cache.reset();
    files.close();
    CHECK(files.read_at(0, 0, &byte, 1, error) == -1);
}

// ---- the fault source ----

void test_fault_source() {
    const uint32_t experts = 8;
    FakeStore store(2, experts);
    const ExpertKey target{0, 1, 3}, neighbor{0, 1, 4};
    const SlotSource src = source_of(experts, target), next = source_of(experts, neighbor);
    const std::vector<uint8_t> want = slot_bytes(store.key(target));
    std::vector<uint8_t> got(kSlot);
    std::string error;

    FaultSource faults;
    CHECK(faults.read_at(src.file, src.offset, got.data(), kSlot, error) == -1 && error.find("no inner source") != std::string::npos);
    CHECK(faults.name(1) == "file 1");
    faults.attach(store);
    CHECK(faults.name(1) == "L01.bin");
    const auto read = [&](const SlotSource &from, uint64_t at, uint64_t n) {
        return faults.read_at(from.file, from.offset + at, got.data() + at, n, error);
    };
    // Unarmed, it changes nothing.
    CHECK(read(src, 0, kSlot) == static_cast<int64_t>(kSlot) && got == want && faults.fired() == 0);

    // error: the target's next load fails, another slot's does not, and the load after is clean.
    ReadFault f;
    f.kind = ReadFaultKind::kError;
    f.file = src.file;
    f.offset = src.offset;
    f.bytes = kSlot;
    faults.arm(f);
    CHECK(read(next, 0, kSlot) == static_cast<int64_t>(kSlot) && faults.fired() == 0);
    CHECK(read(src, 0, kSlot) == -1 && error == "injected read error" && faults.fired() == 1);
    CHECK(read(src, 0, kSlot) == static_cast<int64_t>(kSlot) && got == want && faults.fired() == 1);
    // The same range in another file is not the target.
    faults.arm(f);
    CHECK(faults.read_at(0, src.offset, got.data(), kSlot, error) == static_cast<int64_t>(kSlot) && faults.fired() == 0);

    // short: the file seems to end 40 bytes into the slot, however the reads are cut.
    f.kind = ReadFaultKind::kShort;
    f.arg = 40;
    faults.arm(f);
    std::fill(got.begin(), got.end(), 0);
    // The slot after the target is whole even while the target's load is the faulted one.
    std::vector<uint8_t> beside(kSlot);
    CHECK(read(src, 0, 30) == 30 && faults.read_at(next.file, next.offset, beside.data(), kSlot, error) == static_cast<int64_t>(kSlot));
    CHECK(beside == slot_bytes(store.key(neighbor)) && read(src, 30, kSlot - 30) == 10 && read(src, 40, kSlot - 40) == 0);
    CHECK(memcmp(got.data(), want.data(), 40) == 0 && got[40] == 0 && faults.fired() == 1);
    CHECK(read(src, 0, kSlot) == static_cast<int64_t>(kSlot) && got == want);
    f.arg = 0;
    faults.arm(f);
    CHECK(read(src, 0, kSlot) == 0 && faults.fired() == 1);

    // flip: one bit of byte 70, in whichever read delivers it, for two loads.
    f.kind = ReadFaultKind::kFlip;
    f.arg = 70;
    f.count = 2;
    faults.arm(f);
    std::vector<uint8_t> damaged = want;
    damaged[70] ^= 0x01;
    CHECK(read(src, 0, kSlot) == static_cast<int64_t>(kSlot) && got == damaged);
    CHECK(read(src, 0, 64) == 64 && read(src, 64, kSlot - 64) == static_cast<int64_t>(kSlot - 64) && got == damaged);
    CHECK(faults.fired() == 2 && read(src, 0, kSlot) == static_cast<int64_t>(kSlot) && got == want && faults.fired() == 2);

    // stall: the load's first read starts late, and counts as fired before its delay.
    f.kind = ReadFaultKind::kStall;
    f.arg = 80;
    f.count = 1;
    faults.arm(f);
    CHECK(!faults.wait_fired(1, 10));
    const auto t0 = std::chrono::steady_clock::now();
    int64_t stalled = 0;
    std::thread reader([&] { stalled = read(src, 0, kSlot); });
    const bool began = faults.wait_fired(1, -1);
    reader.join();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(began && stalled == static_cast<int64_t>(kSlot) && ms >= 80.0 && got == want && faults.wait_fired(1, 0));
    faults.disarm();
    CHECK(faults.fired() == 0 && read(src, 0, kSlot) == static_cast<int64_t>(kSlot));

    // Under the cache: each fault is the cache's own failure, named with the key, the stage, the
    // file and the offset, and the slot is free for the clean load that follows.
    FakeBinder binder(store);
    std::vector<uint8_t> buffer(4 * kSlot, 0xEE);
    binder.buffer = buffer.data();
    CacheConfig c = config(4, 1);
    c.slot_bytes = kSlot;
    c.layers = 2;
    c.experts = experts;
    std::unique_ptr<ExpertCache> cache;
    CHECK(ExpertCache::create(c, buffer.data(), buffer.size(), store, faults, binder, make_lru_policy(), cache, error));
    if (!cache) return;
    const std::string at = "offset " + std::to_string(src.offset), half = "offset " + std::to_string(src.offset + 48),
                      block1 = "offset " + std::to_string(src.offset + kBlock0);
    const auto load = [&] {
        RouteLease lease;
        const bool ok = cache->acquire(&target, 1, lease, error) && cache->wait(lease, -1, error) == WaitResult::kReady;
        const bool bytes = ok && memcmp(buffer.data() + lease.slots()[0].buffer_offset, want.data(), kSlot) == 0;
        cache->release(lease);
        return ok && bytes;
    };
    f.kind = ReadFaultKind::kError;
    faults.arm(f);
    CHECK_REFUSED(load(), error, "layer 1 expert 3", "read failed", "file L01.bin", at.c_str(), "injected read error");
    CHECK(cache->find(target) == kNoSlot && cache->free_slots() == 4 && load() && cache->stats().failed_loads == 1);
    // A cache of its own for each fault, so the target is read again.
    cache.reset();
    CHECK(ExpertCache::create(c, buffer.data(), buffer.size(), store, faults, binder, make_lru_policy(), cache, error));
    if (!cache) return;
    f.kind = ReadFaultKind::kShort;
    f.arg = 48;
    faults.arm(f);
    CHECK_REFUSED(load(), error, "layer 1 expert 3", "read failed", half.c_str(), "short read: 48 of 96 bytes");
    CHECK(faults.fired() == 1 && cache->find(target) == kNoSlot && load());
    cache.reset();
    CHECK(ExpertCache::create(c, buffer.data(), buffer.size(), store, faults, binder, make_lru_policy(), cache, error));
    if (!cache) return;
    f.kind = ReadFaultKind::kFlip;
    f.arg = 70;
    faults.arm(f);
    CHECK_REFUSED(load(), error, "layer 1 expert 3", "crc failed", "file L01.bin", block1.c_str(), "block 1 has CRC32C");
    CHECK(cache->find(target) == kNoSlot && binder.of(store.key(target)).size() == 4 && load());
    // With two bad blocks the first one must still win. Even a good first
    // block cannot reach the binder before the second checksum passes.
    for (bool parallel : {false, true}) {
        CacheConfig checks = c;
        checks.parallel_crc = parallel;
        for (unsigned mask : {1u, 2u, 3u}) {
            cache.reset();
            CHECK(ExpertCache::create(checks, buffer.data(), buffer.size(), store, faults, binder, make_lru_policy(), cache, error));
            if (!cache) return;
            const size_t before = binder.count();
            const bool first = (mask & 1u) != 0;
            f.arg = first ? kBlock0 - 1 : kBlock0;
            faults.arm(f);
            if (mask == 3) store.flip.insert(store.key(target));  // Also corrupt byte 70 of block 1.
            CHECK_REFUSED(load(), error, "crc failed", first ? at.c_str() : block1.c_str(),
                          first ? "block 0 has CRC32C" : "block 1 has CRC32C");
            CHECK(faults.fired() == 1 && binder.count() == before && cache->find(target) == kNoSlot);
            CHECK(cache->free_slots() == c.capacity && cache->stats().failed_loads == 1 && cache->stats().loads == 0);
            store.flip.clear();
            CHECK(load() && binder.count() == before + 2 && binder.all_bytes_ok());
        }
    }
    cache.reset();
    CHECK(ExpertCache::create(c, buffer.data(), buffer.size(), store, faults, binder, make_lru_policy(), cache, error));
    if (!cache) return;
    // A stalled read outlives the wait's deadline and still lands as a good slot.
    f.kind = ReadFaultKind::kStall;
    f.arg = 150;
    faults.arm(f);
    RouteLease lease;
    CHECK(cache->acquire(&target, 1, lease, error));
    CHECK(cache->wait(lease, 20, error) == WaitResult::kTimedOut && error.find("layer 1 expert 3: still loading") != std::string::npos);
    cache->release(lease);
    cache->drain();
    const uint32_t s = cache->find(target);
    CHECK(s != kNoSlot && cache->slot(s).state == SlotState::kReady && cache->slot(s).pins == 0 && cache->slot(s).waiters == 0);
    CHECK(load() && cache->stats().failed_loads == 0 && cache->stats().loads == 1);
}

// Everything that holds whatever the cache evicts by, with the policy that Rig::counting names.
void test_cache_rules() {
    test_setup_refusals();
    test_load_and_hit();
    test_side_data();
    test_reader_wakeup();
    test_free_only_prefetch();
    test_manifest();
    test_forward_leases();
    test_acquire_refusals();
    test_draft_group();
    test_eviction_skips_pins();
    test_load_failures();
    test_generation_and_stale_pin();
    test_quarantine();
    test_demand_before_prefetch();
    test_guesses_yield();
    test_guess_gate();
    test_guess_storm(0);
    test_guess_storm(3);
    test_prefetch_cancel();
    test_cancelled_prefetch_wanted_again();
    test_prefetch_holds_and_demotes();
    test_prefetch_at_the_floor();
    test_interrupted_scheduling();
    test_close_with_loads();
    test_threads();
}

}  // namespace

int main(int argc, char **argv) {
    const bool tmp = argc == 3 && strcmp(argv[1], "--tmp") == 0;
    if (argc != 1 && !tmp) {
        fprintf(stderr, "usage: test_cache [--tmp DIR]\n");
        return 2;
    }
    test_slot_crc();
    test_slot_table();
    test_lru_policy();
    test_segmented_lru();
    test_fade_policy();
    for (uint32_t seed : {1u, 2u}) {
        test_fade_replay(80, seed);
        test_fade_replay(12, seed);
    }
    test_fade_order();
    test_learning_without_the_lock();
    test_fade_threads();
    test_guess_order();
    test_guess_keeps_the_limit();
    for (bool counting : {false, true}) {
        Rig::counting = counting;
        test_cache_rules();
    }
    Rig::counting = false;
    test_fault_source();
    if (tmp) test_posix_files(argv[2]);
    if (g_failures) {
        fprintf(stderr, "%d of %d checks failed\n", g_failures, g_checks);
        return 1;
    }
    printf("expert cache tests passed (%d checks)\n", g_checks);
    return 0;
}
