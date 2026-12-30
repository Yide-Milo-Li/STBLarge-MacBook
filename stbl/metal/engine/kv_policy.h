#pragma once

#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string_view>

#include "metal/cache/cache_budget.h"

namespace stbl::metal::engine {

enum class KvPolicy : uint32_t { Resident, Tiered, Auto };
constexpr uint32_t kHotWindow = 32768;
constexpr uint32_t kSmallWindow = 16384;

struct KvPlan {
    KvPolicy policy = KvPolicy::Resident;
    uint32_t hot = 0;
    uint64_t staging_bytes = 0;
    uint64_t map_bytes = 0;
    uint64_t resident_pending = 0, selected_pending = 0;
    uint32_t resident_slots = 0, selected_slots = 0;

    uint32_t extra_slots() const {
        return selected_slots > resident_slots ? selected_slots - resident_slots : 0;
    }

    // A nearly full window can cost more than the whole history once the ring guard and maps are included.
    void prefer_resident_if_cheaper(uint64_t resident, uint64_t windowed) {
        if (policy == KvPolicy::Auto && resident <= windowed) hot = 0;
    }

    // A fresh VM snapshot already reflects resident pages. Charge only the unallocated gather
    // and keep both reserves intact when deciding how much optional prefill scratch to request.
    uint64_t prefill_room(cache::CacheBudget budget, uint64_t available, bool staged) const {
        budget.available = available;
        budget.pending = staged ? 0 : staging_bytes + map_bytes;
        return budget.remaining();
    }
};

inline KvPlan kv_plan(std::string_view mode, std::string_view window, uint32_t context) {
    if (mode == "resident") return {};
    if (mode == "auto") return {KvPolicy::Auto, context <= kHotWindow ? 0u : kHotWindow};
    if (!mode.empty() && mode != "tiered")
        throw std::invalid_argument("STBL_METAL_KV_POLICY must be resident, tiered or auto");
    if (window.empty() || window == "0")
        return mode.empty() ? KvPlan{} : KvPlan{KvPolicy::Tiered, kHotWindow};
    uint32_t hot = 0;
    const auto *end = window.data() + window.size();
    const auto result = std::from_chars(window.data(), end, hot);
    if (result.ec != std::errc{} || result.ptr != end || !hot || hot % 4 || hot > (1u << 30))
        throw std::invalid_argument("STBL_METAL_KV_HOT must be 0 or a multiple of four up to 2^30");
    return {KvPolicy::Tiered, hot};
}

// The same VM sample, exception list, prefill allowance and caps apply to all layouts.
// Keep the larger window through 128K unless it would prevent opening the model.
inline void choose_kv_window(KvPlan &plan, uint32_t context, const cache::CacheConfig &cache,
                             uint64_t buffer_limit, cache::CacheBudget &budget, uint64_t resident,
                             uint64_t selected, uint64_t smaller) {
    const auto fit = [&](uint64_t bytes) {
        auto candidate = budget;
        candidate.pending = bytes;
        return candidate.slots_that_fit(cache, buffer_limit);
    };
    plan.resident_pending = resident;
    plan.resident_slots = fit(resident);
    if (plan.policy == KvPolicy::Auto && plan.hot && smaller &&
        (context > 131072 || fit(selected) < cache.minimum_slots()) && fit(smaller) > fit(selected)) {
        plan.hot = kSmallWindow;
        selected = smaller;
    }
    budget.pending = plan.selected_pending = selected;
}

}  // namespace stbl::metal::engine
