#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "models/qwen4_moe/metal/kv_selection.h"

using namespace stbl::models::qwen4_moe::metal;

namespace {

// Use a full stable sort and build masks one position at a time, independent
// of the bounded heap, compact block builder and four-row mask arithmetic.
std::vector<uint32_t> reference(const std::vector<float> &scores, uint32_t n, uint32_t budget) {
    std::vector<uint32_t> order(scores.size());
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return scores[a] > scores[b]; });
    std::vector<bool> selected(n);
    for (uint32_t i = 0; i < budget / 4; ++i) std::fill_n(selected.begin() + 4 * order[i], 4, true);
    std::fill(selected.begin() + 4 * scores.size(), selected.end(), true);
    std::vector<uint32_t> result;
    for (uint32_t p = 0; p < n; ++p) {
        if (!selected[p] && p != n - 1) continue;
        if (result.empty() || result[result.size() - 5] != p / 128)
            result.insert(result.end(), {p / 128, 0, 0, 0, 0});
        if (selected[p]) result[result.size() - 4 + p / 32 % 4] |= 1u << (p % 32);
    }
    return result;
}

}  // namespace

int main() try {
    std::mt19937 rng(997);
    uint32_t count = 0, high = 0;
    for (uint32_t budget : {4u, 8u, 128u, 2048u}) {
        for (uint32_t length : {budget + 4, 4096u, 32768u, 65536u, 131072u, 1u << 20}) {
            for (uint32_t mode = 0; mode < 6; ++mode) {
                std::vector<float> scores(length / 4);
                for (uint32_t i = 0; i < scores.size(); ++i) {
                    if (mode == 0) scores[i] = i % 2 ? -0.0f : 0.0f;
                    if (mode == 1) scores[i] = float(i);
                    if (mode == 2) scores[i] = float(rng() % 31);
                    if (mode == 3) scores[i] = i % 32 ? 0.0f : 1.0f;
                    if (mode == 4) scores[i] = float(int(rng() % 1024) - 512) * std::numeric_limits<float>::denorm_min();
                    if (mode == 5) scores[i] = float(rng());
                }
                const auto capacity = kv_block_bound(budget);
                std::vector<uint32_t> actual(capacity * 5 + 1, 0xfeedbeef);
                uint32_t bad = ~0u;
                for (uint32_t tail = 0; tail < 4; ++tail) {
                    const auto n = length + tail;
                    const auto want = reference(scores, n, budget);
                    const auto got = kv_select_blocks(scores.data(), n, budget, actual.data(), capacity, bad);
                    if (got * 5 != want.size() || !std::equal(want.begin(), want.end(), actual.begin()) ||
                        got >= capacity || actual.back() != 0xfeedbeef || bad != ~0u)
                        throw std::runtime_error("tiered selection differs from a full sort");
                    high = std::max(high, got);
                    ++count;
                }
                for (float invalid : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                                      std::numeric_limits<float>::quiet_NaN()}) {
                    scores.back() = invalid;
                    if (kv_select_blocks(scores.data(), length, budget, actual.data(), capacity, bad) || bad != scores.size() - 1)
                        throw std::runtime_error("invalid losing score escaped validation");
                }
            }
        }
    }
    if (high != 513u) throw std::runtime_error("missing worst case");
    std::cout << "PASS " << count << " exact tiered selections through 1M, peak " << high << " entries\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
