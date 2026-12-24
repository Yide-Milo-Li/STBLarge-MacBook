#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "models/qwen4_moe/metal/wide_f11/wide_f11_projection.h"

namespace stbl::models::qwen4_moe::metal::replay {

// Entries 0..7 price one control dispatch with 1..8 active columns.
// The last three price a 16/32/64 tile, including its inactive columns.
// Zero means unqualified. A comparison needs the whole control row.
using Costs = std::array<uint32_t, 11>;
struct Piece {
    uint32_t jobs, width;  // width zero keeps the original split, including scalar tails
};
struct Plan {
    uint64_t cost = 0;
    uint32_t size = 0;
    std::array<Piece, kWideF11Jobs / 16> pieces{};
    uint32_t dispatches() const {
        uint32_t n = 0;
        for (size_t i = 0; i < size; ++i) n += pieces[i].width ? 1 : (pieces[i].jobs + 7) / 8;
        return n;
    }
};
using Plans = std::array<Plan, kWideF11Jobs + 1>;

inline Plans select(const Costs &costs) {
    Plans plans{};
    const bool qualified = std::all_of(costs.begin(), costs.begin() + 8, [](auto v) { return v != 0; });
    for (uint32_t n = 1; n <= kWideF11Jobs; ++n) {
        auto &best = plans[n];
        best.size = 1;
        best.pieces[0] = {n, 0};
        if (!qualified) continue;
        best.cost = (n / 8) * uint64_t{costs[7]} + (n % 8 ? costs[n % 8 - 1] : 0);
        // Try a full tile and the best remaining suffix, or a final
        // partially active tile. A tie leaves the original split intact.
        for (uint32_t i = 8, width = 16; i < costs.size(); ++i, width *= 2) {
            if (!costs[i] || n <= width / 2) continue;
            const auto used = std::min(n, width);
            const auto &tail = plans[n - used];
            const uint64_t cost = costs[i] + tail.cost;
            if (cost >= best.cost) continue;
            best.cost = cost;
            best.size = 1 + tail.size;
            best.pieces[0] = {used, width};
            // Each nonfinal piece consumes at least sixteen jobs.
            std::copy_n(tail.pieces.begin(), tail.size, best.pieces.begin() + 1);
        }
    }
    return plans;
}

}  // namespace stbl::models::qwen4_moe::metal::replay
