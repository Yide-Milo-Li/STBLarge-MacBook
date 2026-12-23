#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace stbl::models::qwen4_moe::metal::routing_exp {

// A BF16 difference d in [2^E,2^(E+1)) has a larger operand of magnitude
// at least 2^(E-1). That operand is a multiple of 2^15 FP32 ulps of d.
// Modulo that grid the smaller operand (or its reflection) has at most
// eight significant bits, including when subtraction rounded it to an ulp.
constexpr uint32_t grid = 1u << 15;
constexpr uint32_t tails = 2048;
constexpr uint32_t first = 0x32800000u;  // 2^-26. Smaller exp(-d) arguments round to one.
constexpr uint32_t pages = (0x43000000u - first) / grid;  // up to 128, covering the accepted span of 80
constexpr uint32_t words = grid + pages * tails;

// Generate once with the same scalar libm as router_softmax. No logits,
// predictions or selected IDs are needed to build this read-only table.
inline bool build(uint32_t *table) {
    uint32_t offsets[tails], n = 0;
    for (uint32_t i = 0; i < grid; ++i) {
        uint32_t v = std::min(i, grid - i);
        while (v && !(v & 1u)) v >>= 1;
        table[i] = UINT32_MAX;
        if (v > 255) continue;
        if (n == tails) return false;
        offsets[n] = i;
        table[i] = n++;
    }
    if (n != tails) return false;
    for (uint32_t page = 0; page < pages; ++page) {
        for (uint32_t i = 0; i < tails; ++i) {
            const uint32_t bits = first + page * grid + offsets[i];
            float distance;
            std::memcpy(&distance, &bits, sizeof distance);
            const float value = std::exp(-std::min(distance, 80.0f));
            std::memcpy(table + grid + page * tails + i, &value, sizeof value);
        }
    }
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal::routing_exp
