#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "models/qwen4_moe/metal/reference/prefill.h"

namespace stbl::models::qwen4_moe::metal {

inline bool prefill_fast_plan_requested() {
    const char *flag = std::getenv("STBL_METAL_PREFILL_FAST_PLAN");
    return flag && !std::strcmp(flag, "1");
}

// One layer pass owns both tables. The callback borrows them through all
// lease retries. Only ExpertCache assigns slots and manages pins.
class PrefillFastPlan {
    using Group = reference::prefill::Group;
    using Pair = reference::prefill::Pair;
    std::vector<Group> groups_;
    std::vector<Pair> pairs_;

public:
    PrefillFastPlan(const ModelShape &s, size_t capacity) {
        if (!capacity || capacity > INT32_MAX || !s.top_k || s.top_k > kMaxRoutedExperts ||
            s.qsa.empty() || !s.experts || s.experts > groups_.max_size() || capacity > pairs_.max_size() / s.top_k)
            throw std::invalid_argument("invalid prefill schedule");
        groups_.resize(s.experts);
        pairs_.resize(capacity * s.top_k);
    }

    template <class Run>
    void schedule(const ModelShape &s, uint32_t layer, const std::vector<RouteSelection> &routes,
                  const std::vector<reference::PrefillSlot> &residents, size_t pool, Run run) {
        if (routes.empty() || routes.size() > INT32_MAX || layer >= s.qsa.size() || !pool ||
            !s.top_k || s.top_k > kMaxRoutedExperts || s.experts != groups_.size() ||
            routes.size() > pairs_.size() / s.top_k)
            throw std::invalid_argument("invalid prefill schedule");

        std::fill(groups_.begin(), groups_.end(), Group{});
        for (size_t j = 0; j < routes.size(); ++j) {
            const auto &row = routes[j];
            if (row.top_k != s.top_k) throw std::invalid_argument("invalid prefill top_k");
            for (uint32_t r = 0; r < s.top_k; ++r) {
                const auto id = row.expert_ids[r];
                // Before the prefix sum, begin holds the last row seen plus
                // one. Reuse across rows is valid, twice in one row is not.
                if (id >= s.experts || groups_[id].begin == j + 1)
                    throw std::invalid_argument("bad or repeated prefill expert");
                groups_[id].begin = j + 1;
                ++groups_[id].count;
            }
        }
        size_t offset = 0;
        for (uint32_t id = 0; id < s.experts; ++id) {
            auto &g = groups_[id];
            g.id = id;
            g.begin = offset;
            offset += g.count;
            g.count = 0;
        }
        for (uint32_t j = 0; j < routes.size(); ++j) {
            for (uint32_t r = 0; r < s.top_k; ++r) {
                auto &g = groups_[routes[j].expert_ids[r]];
                pairs_[g.begin + g.count++] = {j, r};
            }
        }
        for (const auto &slot : residents)
            if (slot.last_use && !slot.key.group && slot.key.layer == layer)
                groups_.at(slot.key.expert).hit = true;

        // Sort only live groups. Their offsets still refer to the original
        // expert-ID order, with pairs in position and rank order.
        const auto end = std::remove_if(groups_.begin(), groups_.end(), [](const Group &g) { return !g.count; });
        std::sort(groups_.begin(), end, [](const Group &a, const Group &b) {
            if (a.hit != b.hit) return a.hit;
            return a.count != b.count ? a.count > b.count : a.id < b.id;
        });
        const size_t count = end - groups_.begin();
        for (size_t first = 0; first < count;) {
            const size_t n = std::min(pool, count - first);
            run(groups_.data() + first, n, pairs_.data());
            first += n;
        }
    }
};

}  // namespace stbl::models::qwen4_moe::metal
