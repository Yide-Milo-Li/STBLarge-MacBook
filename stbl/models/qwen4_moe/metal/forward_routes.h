#pragma once

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "models/qwen4_moe/metal/route_select.h"

namespace stbl::models::qwen4_moe::metal {

constexpr uint32_t kForwardWidth = 8;
// Positions of a wide tile in layer-wise prefill, which shares a read of each weight among all of them.
constexpr uint32_t kWideWidth = 2 * kForwardWidth;
// Positions that the scratch of a forward or, with `wide`, of such a tile has room for.
constexpr uint32_t column_room(bool wide) { return wide ? kWideWidth : kForwardWidth; }

// One lease per layer, in first-use order. Each pair writes back at its
// original rank so sharing a slot never reorders the weighted sum.
struct ForwardExpert {
    struct Pair { uint32_t column, rank; };
    uint32_t id;
    std::vector<Pair> pairs;
};

inline std::vector<ForwardExpert> forward_routes(const RouteSelection *routes, uint32_t count) {
    if (!routes || !count || count > kForwardWidth) throw std::invalid_argument("bad forward width");
    std::vector<ForwardExpert> groups;
    for (uint32_t j = 0; j < count; ++j) {
        const auto &row = routes[j];
        if (!row.top_k || row.top_k != routes[0].top_k || row.top_k > kMaxRoutedExperts)
            throw std::invalid_argument("bad forward top_k");
        for (uint32_t r = 0; r < row.top_k; ++r) {
            const uint32_t id = row.expert_ids[r];
            auto it = std::find_if(groups.begin(), groups.end(), [id](const auto &g) { return g.id == id; });
            if (it == groups.end()) groups.push_back({id, {{j, r}}});
            else {
                if (it->pairs.back().column == j) throw std::invalid_argument("duplicate expert in route");
                it->pairs.push_back({j, r});
            }
        }
    }
    return groups;
}

}  // namespace stbl::models::qwen4_moe::metal
