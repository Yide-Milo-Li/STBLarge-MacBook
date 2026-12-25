// Host-only membership checks with the real slot table, LRU and reader threads.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <thread>

#include "fail_allocation.h"
#include "models/qwen4_moe/metal/reference/prefill.h"

using namespace stbl::metal::cache;
using namespace stbl::models::qwen4_moe::metal;

namespace {

#define CHECK(expr) do {                                                \
    if (!(expr)) {                                                      \
        std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr);    \
        std::abort();                                                   \
    }                                                                   \
} while (0)

struct Fixture final : SlotCatalog, ByteSource, SlotBinder {
    std::vector<uint8_t> buffer;
    std::function<void()> fail_read, fail_bind;
    std::unique_ptr<ExpertCache> cache;

    Fixture(uint32_t capacity, uint32_t experts, uint32_t drafts = 0, uint32_t hints = 0) : buffer(2 * capacity) {
        CacheConfig cfg;
        cfg.capacity = capacity;
        cfg.slot_bytes = 2;
        cfg.layers = 2;
        cfg.mtp_layers = drafts;
        cfg.experts = experts;
        cfg.top_k = cfg.pinned_routes = cfg.readers = 1;
        cfg.prefetch_round = hints;
        cfg.verify_crc = false;
        std::string error;
        CHECK(ExpertCache::create(cfg, buffer.data(), buffer.size(), *this, *this, *this, make_lru_policy(), cache, error));
    }

    bool locate(const ExpertKey &, SlotSource &out, std::string &) const override {
        out.blocks[0] = {0, 1, 0};
        out.blocks[1] = {1, 1, 0};
        return true;
    }

    int64_t read_at(uint32_t, uint64_t, uint8_t *dst, uint64_t bytes, std::string &error) override {
        if (fail_read) {
            fail_read();
            error = "injected read failure";
            return -1;
        }
        std::fill_n(dst, bytes, 0);
        return bytes;
    }

    std::string name(uint32_t) const override { return "lookup.bin"; }

    bool bind(const BlockBinding &block, std::string &error) override {
        if (fail_bind && block.block == 1) {
            fail_bind();
            error = "injected bind failure";
            return false;
        }
        return true;
    }

    void load(ExpertKey key) {
        std::string error;
        RouteLease lease;
        CHECK(cache->acquire(&key, 1, lease, error));
        CHECK(cache->wait(lease, 5000, error) == WaitResult::kReady);
        cache->release(lease);
    }
};

// Compare only when the writer is idle or blocked. The individual finds may
// otherwise observe several different states during a single scan.
void compare(const ExpertCache &cache, uint32_t group, uint32_t layer) {
    const auto n = cache.config().experts;
    std::vector<uint8_t> bytes(n + 2, 42);
    allocations_left = 0;
    CHECK(cache.layer_membership(group, layer, bytes.data() + 1, n + 1));
    CHECK(allocations_left == 0);
    allocations_left = -1;
    CHECK(bytes.front() == 42 && bytes.back() == 42);
    for (uint32_t id = 0; id < n; ++id)
        CHECK(bytes[id + 1] == (cache.find({group, layer, id}) != kNoSlot));
}

void check_keys_and_policy() {
    Fixture f(4, 7, 2, 1);
    auto &c = *f.cache;
    uint8_t small[7] = {};
    CHECK(!c.layer_membership(0, 0, nullptr, sizeof small));
    CHECK(!c.layer_membership(0, 0, small, 0));
    std::fill_n(small, sizeof small, 42);
    CHECK(!c.layer_membership(0, 0, small, sizeof small - 1));
    CHECK(std::all_of(small, small + sizeof small, [](auto b) { return b == 42; }));
    compare(c, 0, 0);
    f.load({0, 0, 6});
    f.load({1, 0, 6});
    f.load({1, 1, 0});
    f.load({0, 0, 1});
    uint64_t before[4], after[4];
    CHECK(c.manifest(before, 4) == 4);
    const auto stats = c.stats();
    for (uint32_t group : {0u, 1u, 2u, UINT32_MAX})
        for (uint32_t layer : {0u, 1u, 2u, UINT32_MAX}) compare(c, group, layer);
    CHECK(c.manifest(after, 4) == 4 && std::equal(before, before + 4, after));
    const auto now = c.stats();
    CHECK(now.lookups == stats.lookups && now.hits == stats.hits && now.demand_misses == stats.demand_misses);
    CHECK(now.loads == stats.loads && now.evictions == stats.evictions && now.read_bytes == stats.read_bytes);
    CHECK(now.draft_hits == stats.draft_hits && now.draft_misses == stats.draft_misses);

    // The oldest key must still be the next victim, even after scanning its layer.
    f.load({0, 1, 6});
    CHECK(c.find({0, 0, 6}) == kNoSlot && c.stats().evictions == 1);
    const ExpertKey key{0, 1, 6};
    std::string error;
    CHECK(c.prefetch(&key, 1, error));
    const auto slot = c.find(key);
    CHECK(slot != kNoSlot);
    compare(c, 0, 1);
    CHECK(c.slot(slot).holds == 1);
    RouteLease lease;
    CHECK(c.acquire(&key, 1, lease, error) && c.wait(lease, 5000, error) == WaitResult::kReady);
    compare(c, 0, 1);
    CHECK(c.slot(slot).pins == 1 && !c.slot(slot).holds);
    c.quarantine(lease);
    CHECK(c.find(key) == kNoSlot && c.stats().quarantined_slots == 1);
    compare(c, 0, 1);
}

void check_failure(bool binding) {
    std::promise<void> entered, resume;
    Fixture f(1, 9);
    auto &c = *f.cache;
    auto &fault = binding ? f.fail_bind : f.fail_read;
    fault = [&] {
        entered.set_value();
        resume.get_future().wait();
    };
    const ExpertKey key{0, 1, 8};
    std::string error;
    RouteLease lease;
    CHECK(c.acquire(&key, 1, lease, error));
    CHECK(entered.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    const auto slot = c.find(key);
    CHECK(slot != kNoSlot && c.slot(slot).state == (binding ? SlotState::kBinding : SlotState::kReading));
    compare(c, 0, 1);
    compare(c, 1, 0);
    CHECK(c.slot(slot).waiters == 1 && !c.slot(slot).pins);
    resume.set_value();
    CHECK(c.wait(lease, 5000, error) == WaitResult::kFailed);
    CHECK(error.find(binding ? "injected bind" : "injected read") != std::string::npos);
    c.release(lease);
    CHECK(c.free_slots() == 1 && c.find(key) == kNoSlot && c.stats().failed_loads == 1);
    compare(c, 0, 1);
    fault = {};
    f.load(key);
    compare(c, 0, 1);
    CHECK(c.stats().loads == 1 && !c.slot(slot).pins && !c.slot(slot).waiters);
}

void check_eviction_race() {
    Fixture f(1, 256);
    f.load({0, 0, 0});
    std::promise<void> replaced, sampled;
    std::atomic<bool> done{false};
    std::thread writer([&] {
        f.load({0, 0, 255});
        replaced.set_value();
        sampled.get_future().wait();
        for (unsigned i = 1; i < 512; ++i) f.load({0, 0, i % 2 ? 0u : 255u});
        done = true;
    });
    replaced.get_future().wait();
    uint8_t present[256];
    CHECK(f.cache->layer_membership(0, 0, present, sizeof present));
    CHECK(!present[0] && present[255]);
    sampled.set_value();
    // Replacement transfers the only slot under the cache mutex. A scan
    // split across replacements can see both endpoints or neither.
    do {
        CHECK(f.cache->layer_membership(0, 0, present, sizeof present));
        CHECK(present[0] + present[255] == 1);
        CHECK(std::all_of(present + 1, present + 255, [](auto b) { return !b; }));
        std::this_thread::yield();
    } while (!done);
    writer.join();
    CHECK(f.cache->stats().evictions == 512 && f.cache->stats().lookups == 513);
    compare(*f.cache, 0, 0);
}

void benchmark() {
    constexpr uint32_t experts = kQwen4RoutedShape.num_experts;
    constexpr unsigned scans = 20000;
    for (uint32_t hits : {0u, experts / 2, experts}) {
        Fixture f(experts, experts);
        const uint32_t step = hits == experts ? 1 : 2;
        for (uint32_t i = 0; i < hits; ++i) f.load({0, 1, i * step});
        const auto &cache = *f.cache;
        compare(cache, 0, 1);
        std::vector<reference::PrefillSlot> residents(experts);
        // Both arms build and consume the same scheduler input. Keep store
        // reads, allocations, environment parsing and scheduling out of time.
        const auto scan = [&](bool batch) {
            uint8_t present[kMaxRouterExperts];
            if (batch) CHECK(cache.layer_membership(0, 1, present, sizeof present));
            for (uint32_t id = 0; id < experts; ++id) {
                auto &r = residents[id];
                r.key = {0, 1, id};
                r.last_use = batch ? present[id] : cache.find(r.key) != kNoSlot;
            }
            uint64_t sum = 0;
            for (const auto &r : residents) sum += (r.key.expert + 1) * r.last_use;
            return sum;
        };
        const auto expected = scan(false);
        CHECK(scan(true) == expected);
        for (bool batch : {false, true, true, false}) {
            uint64_t checksum = 0;
            const auto start = std::chrono::steady_clock::now();
            for (unsigned i = 0; i < scans; ++i) checksum += scan(batch);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            CHECK(checksum == scans * expected);
            const double ns = std::chrono::duration<double, std::nano>(elapsed).count();
            std::printf("host only  present=%u/%u  %-5s  %u scans  %.1f ns/layer\n",
                        hits, experts, batch ? "batch" : "find", scans, ns / scans);
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) {
        benchmark();
        return 0;
    }
    CHECK(argc == 1);
    check_keys_and_policy();
    check_failure(false);
    check_failure(true);
    check_eviction_race();
    std::puts("PASS layer membership, bounds, LRU, failed reads and bindings, retries and concurrent eviction");
}
