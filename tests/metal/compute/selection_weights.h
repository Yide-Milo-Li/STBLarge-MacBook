#pragma once

#include "f11_fixtures.h"
#include "metal/compute/validate.h"
#include "selection_manifest.h"

namespace stbl::metal::compute::selection {

enum class PoolKind : unsigned { Real, Phase0, High, Forced };
static_assert(static_cast<unsigned>(PoolKind::Forced) + 1 == kNumRequiredPools);

inline const char *pool_name(PoolKind kind) { return kRequiredPools[static_cast<unsigned>(kind)]; }

// Hash the matrix index before starting its stream. A one-step shift of
// SplitMix64 would give adjacent matrices almost identical random streams.
inline uint64_t matrix_seed(uint32_t logical_slot, unsigned p) { return fixtures::mix64(1 + 2ull * logical_slot + p); }

// Two SplitMix64 draws per word, as in phase0_bench.mm::gen_weight_bf16.
inline uint16_t phase0_word(uint64_t &state, double probability) {
    constexpr uint64_t step = 0x9e3779b97f4a7c15ULL;
    const uint64_t r = fixtures::mix64(state);
    const double u = double(fixtures::mix64(state + step) >> 11) * 0x1p-53;
    state += 2 * step;
    const unsigned bucket = (r >> 16) % 21;
    const unsigned exponent = u < probability ? (bucket < 10 ? 108 : 115) + bucket : 118 + (r >> 8) % 7;
    return uint16_t(((r >> 48) & 0x8000) | (exponent << 7) | ((r >> 56) & 127));
}

inline void generate_matrix(PoolKind kind, uint64_t seed, int rows, int k, uint16_t *out) {
    if (kind == PoolKind::Forced) {
        for (int r = 0; r < rows; ++r) {
            const int n = 254 + ((r / 4) & 1);
            for (int c = 0; c < k; ++c) {
                const bool outlier = (1031 * c + 17 * r) % k < n;
                *out++ = fixtures::bf16_with_exponent(fixtures::mix64(seed++), outlier ? 109 : 120);
            }
        }
    } else {
        const double probability = kind == PoolKind::Phase0 ? 0.015 : 0.10;
        for (int i = 0; i < rows * k; ++i) out[i] = phase0_word(seed, probability);
    }
}

// Global-list addressing matters here. Each 16-row threadgroup must include
// two SIMD-groups at the staging limit and two one word past it.
inline bool forced_records_ok(const uint8_t *records, int rows, const std::vector<uint32_t> &words) {
    if (rows % 16 || words.size() != size_t(rows / 4)) return false;
    for (int r = 0; r < rows; ++r) {
        f11::RecK rec;
        memcpy(&rec, records + r * f11::kRecK, sizeof(rec));
        const unsigned n = 254 + ((r / 4) & 1);
        if (rec.n != n || (r % 4 == 0 && rec.start % 4) || words[r / 4] != n + 2) return false;
    }
    return true;
}

struct PathTotals {
    uint64_t staged = 0, direct_by_design = 0, overflow_fallback = 0, mixed_threadgroups = 0;
    uint32_t max_words = 0;

    // Only count observed words after every path bit and word count matched.
    F11PathCheck add(const std::vector<uint32_t> &predicted, uint32_t capacity, const uint32_t *observed) {
        const auto check = check_f11_k_path_words(predicted, capacity, observed);
        if (check.mismatches) return check;
        max_words = std::max(max_words, check.max_words);
        staged += check.groups - check.gpu_direct;
        if (capacity)
            overflow_fallback += check.gpu_direct;
        else
            direct_by_design += check.gpu_direct;
        for (size_t g = 0; g + 4 <= predicted.size(); g += 4) {
            unsigned direct = 0;
            for (size_t i = g; i < g + 4; ++i) direct += !!(observed[i] & kF11PathDirectBit);
            mixed_threadgroups += direct > 0 && direct < 4;
        }
        return check;
    }
};

}  // namespace stbl::metal::compute::selection
