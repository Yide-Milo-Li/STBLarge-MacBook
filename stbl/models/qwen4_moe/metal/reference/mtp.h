#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

#include "metal/compute/reference.h"
#include "metal/engine/draft_rule.h"
#include "models/qwen4_moe/metal/model_shape.h"

namespace stbl::models::qwen4_moe::metal::reference {

struct MtpConfig {
    bool norm_per_stream = false, limit_rows = true;
    unsigned drafts = 7;
    stbl::metal::engine::RuleConfig rule;
    // Monotonic seconds. Tests can supply a deterministic clock.
    std::function<double()> now;
    // Optional prefetch hints for true successors. Never counted as acquisitions.
    // The device may leave out all but the newest successor of a flush.
    std::function<void(int64_t, const std::vector<uint32_t> &)> hint;
};

struct DraftPrediction {
    int32_t token = -1, alternate = -1;
    float margin = 0;
};

// Use one prefix throughout a round, based only on ordinary committed tokens.
inline uint32_t draft_rows(const ModelShape &s, const std::vector<int64_t> &history) {
    const uint32_t special = s.eos && s.eos < s.vocab ? s.eos : s.vocab;
    if (!special) return 0;
    const uint64_t step = ((uint64_t{special} + 8191) / 8192) * 1024;
    uint32_t largest = 0;
    for (int64_t token : history)
        if (token >= 0 && token < special) largest = std::max(largest, uint32_t(token));
    const uint64_t rows = (largest / step + 1) * step;
    return rows >= special ? s.vocab : uint32_t(rows);
}

// The first two rows win ties. Read exactly the scored prefix of a shared buffer.
inline DraftPrediction draft_top_two(const uint16_t *logits, size_t rows) {
    using stbl::metal::compute::bf16_is_finite;
    using stbl::metal::compute::bf16_to_f32;
    DraftPrediction p;
    float best = 0, second = 0;
    for (size_t i = 0; i < rows; ++i) {
        if (!bf16_is_finite(logits[i])) return {};
        const float v = bf16_to_f32(logits[i]);
        if (p.token < 0 || v > best) {
            p.alternate = p.token;
            second = best;
            p.token = static_cast<int32_t>(i);
            best = v;
        } else if (p.alternate < 0 || v > second) {
            p.alternate = static_cast<int32_t>(i);
            second = v;
        }
    }
    if (p.alternate < 0) return {};
    p.margin = best - second;
    if (!std::isfinite(p.margin)) return {};
    return p;
}

inline DraftPrediction draft_top_two(const std::vector<uint16_t> &logits) {
    return draft_top_two(logits.data(), logits.size());
}

}  // namespace stbl::models::qwen4_moe::metal::reference
