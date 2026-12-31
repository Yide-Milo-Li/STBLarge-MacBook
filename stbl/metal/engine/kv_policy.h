#pragma once

#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string_view>

#include "metal/cache/cache_budget.h"

namespace stbl::metal::engine {

enum class KvPolicy : uint32_t { Resident, Tiered, Auto };
constexpr uint32_t kHotWindow = 32768;
constexpr uint32_t kMiddleWindow = 24576;
constexpr uint32_t kSmallWindow = 16384;
constexpr uint32_t kRescueWindow = 8192;

struct KvPlan {
    KvPolicy policy = KvPolicy::Resident;
    uint32_t hot = 0;
    uint64_t staging_bytes = 0;
    uint64_t resident_pending = 0, selected_pending = 0;
    uint32_t resident_slots = 0, selected_slots = 0;

    uint32_t extra_slots() const {
        return selected_slots > resident_slots ? selected_slots - resident_slots : 0;
    }

    // A nearly full window can cost more than the whole history once the ring guard and maps are included.
    void prefer_resident_if_cheaper(uint64_t resident, uint64_t windowed) {
        if (policy == KvPolicy::Auto && resident <= windowed) hot = 0;
    }

};

struct KvHeadroom {
    uint64_t footprint_at_open = 0, planned = 0, reserve = 0, staging = 0;
    bool warned = false, staged = false;

    // A fresh snapshot already excludes committed pages. Count the rest of the slot pool,
    // decoder and session allowance, and never use the deferred gather as prefill scratch.
    uint64_t room(uint64_t available, uint64_t footprint, bool staged) const {
        const uint64_t growth = footprint_at_open ? footprint - std::min(footprint, footprint_at_open) : 0;
        const uint64_t remaining = std::max(planned - std::min(planned, growth), staged ? uint64_t{0} : staging);
        const uint64_t free = available - std::min(available, reserve);
        return free - std::min(free, remaining);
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
// Price extra windows only if the preferred layout is constrained. A slot
// is indivisible, and the staging allocation depends on the cold prefix.
template<class Price>
inline void choose_kv_window(KvPlan &plan, uint32_t context, const cache::CacheConfig &cache,
                             uint64_t buffer_limit, cache::CacheBudget &budget, uint64_t resident,
                             uint64_t selected, uint32_t route, Price price) {
    const auto fit = [&](uint64_t bytes) {
        auto candidate = budget;
        candidate.pending = bytes;
        return candidate.slots_that_fit(cache, buffer_limit);
    };
    plan.resident_pending = resident;
    plan.resident_slots = fit(resident);
    if (plan.policy == KvPolicy::Auto && plan.hot) {
        // A smaller layout must buy at least `least` slots, unless only that layout
        // reaches the minimum required to run the model.
        const auto minimum = cache.minimum_slots();
        const auto worth_shrinking = [&](uint32_t old_slots, uint32_t new_slots, uint32_t least) {
            return new_slots > old_slots && (old_slots < minimum || new_slots - old_slots >= least);
        };
        if (context > 131072 || fit(selected) < minimum) {
            const auto small = price(kSmallWindow);
            if (worth_shrinking(fit(selected), fit(small), route)) {
                plan.hot = kSmallWindow;
                selected = small;
            }
        }
        if (fit(selected) < minimum && plan.resident_slots < minimum) {
            const auto rescue = price(kRescueWindow);
            if (fit(rescue) > fit(selected)) {
                plan.hot = kRescueWindow;
                selected = rescue;
            }
        }
        if (plan.hot == kSmallWindow && fit(selected) >= minimum) {
            // Device or user limits can leave both windows at the same capacity.
            const auto middle = price(kMiddleWindow);
            if (fit(middle) >= fit(selected)) {
                plan.hot = kMiddleWindow;
                selected = middle;
            }
        }
        // Any window adds host selection and cold reads to every forward. At 64K on the M5 Pro
        // 6% more slots did not earn that back (docs/metal/results.md), so ask for an eighth.
        if (!worth_shrinking(plan.resident_slots, fit(selected), std::max(route, plan.resident_slots / 8))) {
            plan.hot = 0;
            selected = resident;
        }
    }
    budget.pending = plan.selected_pending = selected;
}

}  // namespace stbl::metal::engine
