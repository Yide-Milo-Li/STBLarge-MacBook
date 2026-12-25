#pragma once

// Host experiment for a single cold Qwen4 prefill call. Only completed
// prompt rows enter the shadow, in increasing position within each layer.
#include <algorithm>
#include <stdexcept>
#include <vector>

#include "metal/cache/expert_cache.h"
#include "models/qwen4_moe/metal/forward_routes.h"

namespace shadow_lru {

namespace cache = stbl::metal::cache;
namespace model = stbl::models::qwen4_moe::metal;
using Keys = std::vector<uint32_t>;

class Shadow {
    uint32_t positions, layers, experts, ranks;
    Keys next, stamp;

public:
    uint64_t touches = 0;

    Shadow(uint32_t positions, uint32_t layers, uint32_t experts, uint32_t ranks)
        : positions(positions), layers(layers), experts(experts), ranks(ranks) {
        // This also bounds the largest packed timestamp to 10,485,760.
        if (!positions || positions > 32768 || !layers || layers > 40 ||
            !experts || experts > 256 || !ranks || ranks > 8 || ranks > experts)
            throw std::invalid_argument("unsupported shadow dimensions");
        next.resize(layers);
        stamp.resize(layers * experts);
    }

    void observe(uint32_t layer, uint32_t pos, const model::RouteSelection &row) {
        if (layer >= layers || pos >= positions || next[layer] != pos || row.top_k != ranks)
            throw std::invalid_argument("incomplete or out-of-order prompt");
        constexpr auto width = model::kForwardWidth;
        const auto base = (pos / width * layers + layer) * width * ranks;
        const auto *ids = row.expert_ids;
        // Check every rank before stamping. A refused row leaves no key behind.
        for (uint32_t r = 0; r < ranks; ++r)
            if (ids[r] >= experts || std::find(ids, ids + r, ids[r]) != ids + r)
                throw std::invalid_argument("bad or duplicate ranked expert");
        for (uint32_t r = 0; r < ranks; ++r) {
            // A chunk acquires a key at its first (column, rank) only.
            // The absolute tile index is independent of layer span splits.
            auto &last = stamp[layer * experts + ids[r]];
            if (last <= base) {
                last = base + (pos % width) * ranks + r + 1;
                ++touches;
            }
        }
        ++next[layer];
    }

    Keys target(uint32_t capacity) const {
        for (auto end : next)
            if (end != positions) throw std::logic_error("missing prompt rows");
        Keys keys;
        keys.reserve(stamp.size());
        for (uint32_t k = 0; k < stamp.size(); ++k)
            if (stamp[k]) keys.push_back(k);
        // Every lease protects all its hits, then appends the complete
        // first-use union in order. The last C distinct touches survive.
        std::sort(keys.begin(), keys.end(), [&](auto a, auto b) { return stamp[a] < stamp[b]; });
        if (keys.size() > capacity) keys.erase(keys.begin(), keys.end() - capacity);
        return keys;
    }
};

// The harness owns this LRU cache exclusively, from construction through
// both windows. A manifest alone would silently omit loads and quarantine.
inline Keys snapshot(cache::ExpertCache &c) {
    const auto &cfg = c.config();
    const auto stats = c.stats();
    if (cfg.prefetch_round || cfg.mtp_layers || stats.failed_loads || stats.loads != stats.demand_misses)
        throw std::runtime_error("unsupported cache history");
    for (uint32_t slot = 0; slot < cfg.capacity; ++slot) {
        const auto info = c.slot(slot);
        if ((info.state != cache::SlotState::kReady && info.state != cache::SlotState::kFree) ||
            info.pins || info.waiters || info.holds)
            throw std::runtime_error("busy or quarantined cache");
    }
    std::vector<uint64_t> packed(cfg.capacity);
    auto n = c.manifest(packed.data(), cfg.capacity);
    if (n + c.free_slots() != cfg.capacity) throw std::logic_error("incomplete manifest");
    Keys keys;
    keys.reserve(n);
    while (n) {
        const auto key = packed[--n];
        keys.push_back(uint32_t(key >> 32) * cfg.experts + uint32_t(key));
    }
    return keys;
}

// Each operation uses one layer, at most the configured forward union,
// and one live lease. Each acquire supplies fresh slot and generation views.
struct Operations {
    uint32_t leases = 0, peak_pinned = 0;

    void run(cache::ExpertCache &c, const Keys &order) {
        if (order.empty()) return;
        const auto &cfg = c.config();
        std::vector<cache::ExpertKey> batch;
        batch.reserve(cfg.top_k);
        for (size_t i = 0; i < order.size();) {
            const auto layer = order[i] / cfg.experts;
            batch.clear();
            while (i < order.size() && order[i] / cfg.experts == layer && batch.size() < cfg.top_k)
                batch.push_back({0, layer, order[i++] % cfg.experts});
            cache::RouteLease lease;
            std::string error;
            if (!c.acquire(batch.data(), batch.size(), lease, error)) throw std::runtime_error(error);
            // No GPU work is submitted here. A failed wait or validation
            // still owns a lease, including any other ready slots.
            struct Release {
                cache::ExpertCache &c;
                cache::RouteLease &lease;
                ~Release() { c.release(lease); }
            } release{c, lease};
            if (c.wait(lease, -1, error) != cache::WaitResult::kReady) throw std::runtime_error(error);
            for (const auto &s : lease.slots()) {
                const auto info = c.slot(s.slot);
                if (info.state != cache::SlotState::kReady || info.generation != s.generation ||
                    info.key != layer * cfg.experts + s.key.expert || info.pins != 1)
                    throw std::logic_error("invalid leased slot");
            }
            ++leases;
            peak_pinned = std::max(peak_pinned, uint32_t(batch.size()));
        }
    }
};

struct Alignment {
    uint32_t missing = 0;
    Keys protect;
    Operations ops;
};

// On failure discard the run. A completed prefix of these operations can
// already have changed the cache even if a later load fails.
inline Alignment align(cache::ExpertCache &c, const Keys &target) {
    const auto &cfg = c.config();
    const auto before = snapshot(c);
    Alignment a;
    if (before == target) return a;
    if (before.size() != target.size()) throw std::logic_error("incompatible occupancy");
    std::vector<uint8_t> seen(cfg.layers * cfg.experts);
    a.protect.reserve(target.size());
    for (auto key : target) {
        if (key >= seen.size() || seen[key]++) throw std::logic_error("invalid target key");
        if (c.find({0, key / cfg.experts, key % cfg.experts}) != cache::kNoSlot)
            a.protect.push_back(key);
    }
    a.missing = target.size() - a.protect.size();
    if (!a.missing) a.protect.clear();
    else if (c.free_slots()) throw std::logic_error("incompatible cold histories");

    // Move every survivor ahead of the unwanted keys before loading
    // anything. A direct target sweep could evict a later survivor.
    const auto stats = c.stats();
    a.ops.run(c, a.protect);
    a.ops.run(c, target);
    const auto end = c.stats();
    if (end.demand_misses - stats.demand_misses != a.missing || end.evictions - stats.evictions != a.missing ||
        snapshot(c) != target)
        throw std::logic_error("shadow handoff mismatch");
    return a;
}

}  // namespace shadow_lru
