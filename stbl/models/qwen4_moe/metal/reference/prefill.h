#pragma once

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "metal/cache/expert_cache.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/model_shape.h"

namespace stbl::models::qwen4_moe::metal::reference {

struct PrefillSlot {
    stbl::metal::cache::ExpertKey key;
    uint64_t last_use = 0;  // zero is empty, larger is more recent
    bool pinned = false;    // an existing owner may share a hit, never lose its slot
    uint32_t late = 0;      // of a resident: its place among the reads that may still run, from 1
};

struct PrefillPlan {
    size_t dense_width = kForwardWidth;
    size_t pool_slots = 0;     // maximum simultaneous leases
    size_t scratch_bytes = 0;
    std::vector<PrefillSlot> slots;  // initial cache, replaced only on success
};

namespace prefill {

using Pair = ForwardExpert::Pair;

struct Group {
    uint32_t id = 0, late = 0;
    size_t begin = 0, count = 0;  // contiguous (position, rank) pairs
    size_t slot = SIZE_MAX;
    bool hit = false, already_pinned = false;
};

// Reserve a range of logical times after the warm cache. Layer-major execution
// must leave the newest *positions* hot, even in the first layer of the pass.
inline uint64_t start_clock(const ModelShape &s, bool mtp, size_t count, const PrefillPlan &plan) {
    if (!count || !s.top_k || s.qsa.empty()) throw std::invalid_argument("invalid prefill clock dimensions");
    uint64_t clock = 0;
    size_t available = 0;
    std::vector<uint64_t> keys;
    keys.reserve(plan.slots.size());
    for (const auto &slot : plan.slots) {
        available += !slot.pinned;
        if (!slot.last_use) {
            if (slot.pinned) throw std::invalid_argument("empty prefill slot is pinned");
            continue;
        }
        const auto &key = slot.key;
        const bool valid_layer = key.group == 0 ? key.layer < s.qsa.size() : key.group == 1 && mtp && key.layer == 0;
        if (key.expert >= s.experts || !valid_layer) throw std::invalid_argument("invalid prefill cache key");
        keys.push_back(key.ordinal(s.qsa.size()) * s.experts + key.expert);
        clock = std::max(clock, slot.last_use);
    }
    if (!plan.pool_slots || plan.pool_slots > available) throw std::invalid_argument("insufficient unpinned prefill slots");
    std::sort(keys.begin(), keys.end());
    if (std::adjacent_find(keys.begin(), keys.end()) != keys.end()) throw std::invalid_argument("duplicate prefill key");
    if (count > (UINT64_MAX - clock) / s.top_k / s.qsa.size()) throw std::overflow_error("prefill clock overflow");
    return clock;
}

// The pass owns its copy of the cache. A group runs once, even when a single
// borrowed slot has to serve the entire union in successive batches.
template <class Run>
void schedule(const ModelShape &s, uint32_t layer, uint64_t clock, const std::vector<RouteSelection> &routes,
              std::vector<PrefillSlot> &slots, size_t pool, Run run) {
    if (routes.empty() || routes.size() > INT32_MAX || layer >= s.qsa.size() || !pool ||
        !s.top_k || s.top_k > kMaxRoutedExperts)
        throw std::invalid_argument("invalid prefill schedule");
    std::vector<Group> groups(s.experts);
    for (const auto &row : routes) {
        if (row.top_k != s.top_k) throw std::invalid_argument("invalid prefill top_k");
        for (uint32_t r = 0; r < s.top_k; ++r) {
            const auto id = row.expert_ids[r];
            if (id >= s.experts || std::find(row.expert_ids, row.expert_ids + r, id) != row.expert_ids + r)
                throw std::invalid_argument("bad or repeated prefill expert");
            ++groups[id].count;
        }
    }
    size_t offset = 0;
    for (uint32_t e = 0; e < s.experts; ++e) {
        auto &g = groups[e];
        g.id = e;
        g.begin = offset;
        offset += g.count;
        g.count = 0;
    }
    std::vector<Pair> pairs(offset);
    for (uint32_t j = 0; j < routes.size(); ++j) {
        for (uint32_t r = 0; r < s.top_k; ++r) {
            auto &g = groups[routes[j].expert_ids[r]];
            pairs[g.begin + g.count++] = {j, r};
        }
    }
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto &slot = slots[i];
        if (slot.last_use && !slot.key.group && slot.key.layer == layer) {
            auto &g = groups.at(slot.key.expert);
            g.slot = i;
            g.hit = true;
            g.late = slot.late;
        }
    }
    groups.erase(std::remove_if(groups.begin(), groups.end(), [](const Group &g) { return !g.count; }), groups.end());
    // As in core/prefill_pass.cu, consume residents first, then read the
    // most-used experts first, breaking count ties by ascending expert ID.
    // Residents whose reads may still run come in between, in the order of those reads.
    std::sort(groups.begin(), groups.end(), [](const Group &a, const Group &b) {
        if (a.hit != b.hit) return a.hit;
        if (a.late != b.late) return a.late < b.late;
        return a.count != b.count ? a.count > b.count : a.id < b.id;
    });
    for (size_t first = 0; first < groups.size();) {
        const size_t n = std::min(pool, groups.size() - first);
        auto *batch = groups.data() + first;
        for (size_t i = 0; i < n; ++i) {
            auto &g = batch[i];
            if (!g.hit) {
                for (size_t k = 0; k < slots.size(); ++k)
                    if (!slots[k].pinned && (g.slot == SIZE_MAX || slots[k].last_use < slots[g.slot].last_use))
                        g.slot = k;
                if (g.slot == SIZE_MAX) throw std::invalid_argument("all prefill slots pinned");
            }
            auto &slot = slots[g.slot];
            g.already_pinned = slot.pinned;
            slot.pinned = true;
            slot.key = {0, layer, g.id};
            const auto last = pairs[g.begin + g.count - 1];
            slot.last_use = clock + (last.column * s.qsa.size() + layer) * s.top_k + last.rank + 1;
        }
        run(batch, n, pairs.data());
        for (size_t i = 0; i < n; ++i) slots[batch[i].slot].pinned = batch[i].already_pinned;
        first += n;
    }
}

}  // namespace prefill
}  // namespace stbl::models::qwen4_moe::metal::reference
