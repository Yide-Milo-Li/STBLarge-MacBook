#include "models/qwen4_moe/metal/expert_guess.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>

namespace stbl::models::qwen4_moe::metal {

namespace {

// Older counts fade once a cell has seen this many, so the table can follow a change of topic.
constexpr float kMemory = 4096.0f;

float bf16_float(uint16_t word) {
    const uint32_t bits = static_cast<uint32_t>(word) << 16;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

}  // namespace

void near_routes(const uint16_t *logits, uint32_t columns, uint32_t experts, uint32_t top_k, float *weights) {
    constexpr uint32_t kMost = 1024;  // the experts a router may have
    int16_t order[kMost];
    if (!top_k || top_k > experts || experts > kMost) throw std::invalid_argument("invalid router row");
    const uint32_t wide = std::min(4 * top_k, experts);
    // A BF16 word as an integer that orders like its value, and back.
    const auto integer = [](uint16_t w) { return static_cast<int16_t>(w & 0x8000u ? -(w & 0x7fff) : w); };
    const auto value = [](int32_t i) { return bf16_float(static_cast<uint16_t>(i < 0 ? 0x8000u | uint32_t(-i) : uint32_t(i))); };
    // The rank-th largest: the highest value that so many experts reach. Decode does this for every layer and column, and
    // sixteen passes that vectorize are faster than std::nth_element.
    const auto largest = [&](int32_t rank) {
        int32_t low = -0x7fff, high = 0x7fff;
        while (low < high) {
            const int32_t middle = low + (high - low + 1) / 2;
            const auto limit = static_cast<int16_t>(middle);
            int16_t reach = 0;
            for (uint32_t e = 0; e < experts; ++e) reach = static_cast<int16_t>(reach + (order[e] >= limit));
            if (reach >= rank) low = middle;
            else high = middle - 1;
        }
        return value(low);
    };
    std::fill_n(weights, experts, 0.0f);
    for (uint32_t j = 0; j < columns; ++j) {
        const uint16_t *row = logits + size_t{j} * experts;
        for (uint32_t e = 0; e < experts; ++e) order[e] = integer(row[e]);
        const float low = largest(static_cast<int32_t>(wide)), cut = largest(static_cast<int32_t>(top_k));
        const float scale = kNearRoute / std::max(1e-3f, cut - low);
        for (uint32_t e = 0; e < experts; ++e)
            weights[e] = std::max(weights[e], std::min(kNearRoute, (bf16_float(row[e]) - low) * scale));
    }
}

ExpertGuess::ExpertGuess(const Config &config) : config_(config) {
    if (!config.layers || !config.top_k || config.experts < 4 * config.top_k || !config.reads || !(config.least > 0))
        throw std::invalid_argument("invalid expert guess");
    last_.assign(size_t{config.layers} * config.experts, 0);
    table_.assign(size_t{kDistances} * kAges, {});
    best_.resize(config.experts), row_.resize(config.experts);
    facts_.reserve(config.experts), picked_.reserve(config.experts);
}

uint32_t ExpertGuess::age(uint32_t layer, uint32_t expert) const {
    const uint32_t last = last_[size_t{layer} * config_.experts + expert];
    if (!last) return kAges - 1;
    const uint32_t rounds = round_ - last;
    return rounds < 16 ? 0 : rounds < 64 ? 1 : rounds < 256 ? 2 : rounds < 1024 ? 3 : 4;
}

const std::vector<uint32_t> &ExpertGuess::pick(uint32_t layer, const uint16_t *logits, uint32_t columns,
                                               const std::vector<uint8_t> &missing) {
    const uint32_t n = config_.experts, k = config_.top_k;
    picked_.clear(), facts_.clear();
    facts_layer_ = layer;
    std::fill(best_.begin(), best_.end(), -std::numeric_limits<float>::infinity());
    for (uint32_t j = 0; j < columns; ++j) {
        const uint16_t *row = logits + size_t{j} * n;
        for (uint32_t e = 0; e < n; ++e) {
            if ((row[e] & 0x7f80u) == 0x7f80u) return picked_;
            row_[e] = bf16_float(row[e]);
        }
        const auto rank = [&](uint32_t r) {
            std::nth_element(row_.begin(), row_.begin() + r - 1, row_.end(), std::greater<float>());
            return row_[r - 1];
        };
        const float cut = rank(k), gap = std::max(1e-3f, cut - rank(4 * k));
        for (uint32_t e = 0; e < n; ++e) best_[e] = std::max(best_[e], (bf16_float(row[e]) - cut) / gap);
    }
    for (uint32_t e = 0; e < n; ++e) {
        if (!missing[e]) continue;
        const float step = std::floor((best_[e] + 2.0f) * 4.0f);
        const uint32_t distance = static_cast<uint32_t>(std::clamp(step, 0.0f, float(kDistances - 1)));
        facts_.push_back({e, static_cast<uint16_t>(distance * kAges + age(layer, e))});
    }
    const auto chance = [&](const Fact &f) { return (table_[f.cell].routed + 0.05f) / (table_[f.cell].seen + 1.0f); };
    likely_.clear();
    for (const Fact &f : facts_)
        if (chance(f) >= config_.least) likely_.push_back(f);
    std::stable_sort(likely_.begin(), likely_.end(), [&](const Fact &a, const Fact &b) {
        const float x = chance(a), y = chance(b);
        return x != y ? x > y : best_[a.expert] > best_[b.expert];
    });
    for (const Fact &f : likely_) {
        if (picked_.size() == config_.reads) break;
        picked_.push_back(f.expert);
    }
    return picked_;
}

void ExpertGuess::learn(uint32_t layer, const uint32_t *experts, uint32_t count) {
    if (facts_layer_ == layer) {
        for (const Fact &f : facts_) {
            Cell &c = table_[f.cell];
            if (c.seen >= kMemory) c.seen *= 0.5f, c.routed *= 0.5f;
            c.seen += 1;
            c.routed += std::find(experts, experts + count, f.expert) != experts + count;
        }
    }
    facts_layer_ = UINT32_MAX;
    for (uint32_t i = 0; i < count; ++i) last_[size_t{layer} * config_.experts + experts[i]] = round_;
}

}  // namespace stbl::models::qwen4_moe::metal
