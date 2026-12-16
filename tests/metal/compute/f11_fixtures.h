#pragma once

// Synthetic BF16 matrices whose F11 K encoding has a property the kernels must be shown on:
// every combination of four exception codes at every cursor alignment, and SIMD-groups whose
// exception words sit exactly at, one over and far over a staging capacity. The host tests
// check that the encoded blocks really have the property; the Metal tests run the kernels on
// them. All values are finite, so the matrices also serve arithmetic comparisons.

#include <stdint.h>
#include <string.h>

#include <vector>

#include "core/f11_format.h"

namespace stbl::metal::compute::fixtures {

// Exponent byte the encoder must pick as code 0 of every fixture row.
constexpr uint32_t kFixtureBase = 118u;

inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint16_t bf16_with_exponent(uint64_t r, uint32_t exp_byte) {
    const uint32_t sign = static_cast<uint32_t>(r >> 63);
    const uint32_t mant = static_cast<uint32_t>((r >> 40) & 0x7fu);
    return static_cast<uint16_t>((sign << 15) | (exp_byte << 7) | mant);
}

// An exponent far from [kFixtureBase, kFixtureBase + 7), spread over 30 values in two ranges,
// so that no other 7-exponent window can hold more of a row than the intended one.
inline uint32_t far_exponent(uint64_t r) {
    const uint32_t v = static_cast<uint32_t>((r >> 8) % 30u);
    return v < 15u ? 90u + v : 125u + v;  // 90..104 or 140..154
}

constexpr int32_t kComboRows = 512;
constexpr int32_t kComboK = 512;

// The 12-bit code combination intended for thread j's block bb of a row. For a fixed block the
// map from (row, thread) is a bijection onto 0..4095, so each combination occurs at each of
// the 16 block positions, including the four whose code bits cross a 32-bit word.
inline uint32_t combo_at(int32_t row, uint32_t j, uint32_t bb) {
    return (static_cast<uint32_t>(row) * 8u + j + bb * 263u) & 4095u;
}

// 512 x 512 matrix holding every combination of four 3-bit codes in every block position.
inline std::vector<uint16_t> make_code_combo_matrix(uint64_t seed) {
    std::vector<uint16_t> w(static_cast<size_t>(kComboRows) * kComboK);
    for (int32_t r = 0; r < kComboRows; ++r) {
        for (uint32_t bb = 0; bb < 16; ++bb) {
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t combo = combo_at(r, j, bb);
                for (uint32_t m = 0; m < 4; ++m) {
                    const uint32_t c = bb * 32u + j * 4u + m;
                    const uint64_t rnd = mix64(seed ^ (static_cast<uint64_t>(r) << 20) ^ c);
                    const uint32_t code = (combo >> (3u * m)) & 7u;
                    const uint32_t e = code < 7u ? kFixtureBase + code : far_exponent(rnd);
                    w[static_cast<size_t>(r) * kComboK + c] = bf16_with_exponent(rnd, e);
                }
            }
        }
    }
    return w;
}

// Marks seen[alignment][combination] for every block of an encoded K block (k % 512 == 0),
// where alignment is the low two bits of the thread's exception cursor at that block after
// exc_base_sub is taken off, as the kernels see it.
inline void mark_code_coverage(const uint8_t *blk,
                               int32_t rows,
                               int32_t k,
                               uint64_t exc_base_sub,
                               std::vector<uint8_t> &seen) {  // 4 * 4096 flags
    const uint64_t rowb = f11::row_bytes_k(k);
    const uint8_t *recs = blk + f11::dense_bytes_k(rows, k);
    for (int32_t r = 0; r < rows; ++r) {
        f11::RecK rec;
        memcpy(&rec, recs + static_cast<uint64_t>(r) * f11::kRecK, sizeof(rec));
        // A row's exceptions are stored thread after thread, so one running cursor is each
        // thread's own cursor when its blocks are walked in order.
        uint64_t cursor = static_cast<uint64_t>(rec.start) - exc_base_sub;
        for (uint32_t j = 0; j < 8; ++j) {
            for (int32_t s = 0; s < k / f11::kSegVals; ++s) {
                const uint8_t *codes = blk + static_cast<uint64_t>(r) * rowb +
                                       static_cast<uint64_t>(s) * f11::kSegBytesK + 512u + 24u * j;
                for (uint32_t bb = 0; bb < 16; ++bb) {
                    uint32_t combo = 0, exceptions = 0;
                    for (uint32_t m = 0; m < 4; ++m) {
                        const uint32_t code = f11::get3(codes, static_cast<int>(3u * (4u * bb + m)));
                        combo |= code << (3u * m);
                        exceptions += (code == 7u) ? 1u : 0u;
                    }
                    seen[static_cast<size_t>(cursor & 3u) * 4096u + combo] = 1;
                    cursor += exceptions;
                }
            }
        }
    }
}

constexpr int32_t kStageRows = 32;
constexpr int32_t kStageK = 2048;
constexpr uint32_t kStageGroups = 8;

// The exception words each of the 8 SIMD-groups of the capacity fixture is built to span:
// at capacity, one over, none, far over, one under, at capacity, one over, a few.
inline std::vector<uint32_t> stage_capacity_targets(uint32_t capacity) {
    return {capacity, capacity + 1u, 2u, 2u * capacity + 3u, capacity - 1u, capacity, capacity + 1u, 5u};
}

// 32 x 2048 matrix, two threadgroups of four SIMD-groups, whose groups span exactly
// stage_capacity_targets(capacity) exception words when the block's first exception is at a
// multiple of 4 (global list) or the window base is taken off (bounded window). Within the
// first threadgroup a kernel staging `capacity` words has to mix both paths.
inline std::vector<uint16_t> make_stage_capacity_matrix(uint32_t capacity, uint64_t seed) {
    const std::vector<uint32_t> targets = stage_capacity_targets(capacity);
    std::vector<uint16_t> w(static_cast<size_t>(kStageRows) * kStageK);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint64_t rnd = mix64(seed ^ (i * 0x100000001b3ULL));
        w[i] = bf16_with_exponent(rnd, kFixtureBase + static_cast<uint32_t>((rnd >> 16) % 7u));
    }
    uint64_t start = 0;  // exceptions before this group
    for (uint32_t g = 0; g < kStageGroups; ++g) {
        // words = floor((start % 4 + n) / 4) + 2 for a group with n exceptions.
        const uint32_t a = static_cast<uint32_t>(start & 3u);
        const uint32_t n = targets[g] <= 2u ? 0u : 4u * (targets[g] - 2u) - a + (g & 3u);
        for (uint32_t q = 0; q < 4; ++q) {
            const uint32_t in_row = n / 4u + (q < n % 4u ? 1u : 0u);
            const int32_t r = static_cast<int32_t>(g * 4u + q);
            for (uint32_t i = 0; i < in_row; ++i) {
                // 1031 is odd, so the columns are distinct and spread evenly over the threads.
                const uint32_t c = (i * 1031u + static_cast<uint32_t>(r) * 17u) % static_cast<uint32_t>(kStageK);
                const uint64_t rnd = mix64(seed ^ 0xabcdefULL ^ (static_cast<uint64_t>(r) << 24) ^ c);
                w[static_cast<size_t>(r) * kStageK + c] = bf16_with_exponent(rnd, far_exponent(rnd));
            }
        }
        start += n;
    }
    return w;
}

}  // namespace stbl::metal::compute::fixtures
