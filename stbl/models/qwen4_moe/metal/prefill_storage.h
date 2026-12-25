#pragma once

#include <algorithm>

#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/prefill_batch.h"
#include "models/qwen4_moe/metal/reference/prefill.h"

namespace stbl::models::qwen4_moe::metal {

struct PrefillSpanLimits {
    uint32_t cap = 0, short_tail = 0;
};

// Only the last span may end mid-tile. At a fixed pass count, shrinking
// capacity makes that span longer. Try at most one more pass, using the
// largest whole-tile capacity that leaves a nonempty final span.
inline uint32_t prefill_span_capacity(uint32_t count, uint32_t capacity, PrefillSpanLimits limits) {
    capacity = std::min(count, capacity);
    if (limits.cap) capacity = std::min(capacity, limits.cap);
    if (capacity < count) capacity -= capacity % kForwardWidth;
    if (capacity <= kForwardWidth) return 0;
    if (!limits.short_tail) return capacity;
    const uint32_t passes = 1 + (count - 1) / capacity;
    if (count - (passes - 1) * capacity <= limits.short_tail) return capacity;
    const uint32_t candidate = (count - 1) / passes / kForwardWidth * kForwardWidth;
    return candidate > kForwardWidth && count - passes * candidate <= limits.short_tail ? candidate : capacity;
}

// The decoder owns its tile buffers and persistent history. This budget
// covers the span and the scheduler tables live during expert execution.
struct PrefillStorage {
    uint64_t rank_stride = 0, down_offset = 0, workspace_bytes = 0;
    uint32_t capacity = 0;
};

inline PrefillStorage prefill_storage(const ModelShape &s, const RoutedScratchLayout &rank,
                                      uint32_t count, uint64_t budget, bool packed, PrefillSpanLimits limits = {}) {
    namespace pf = reference::prefill;
    PrefillStorage p;
    const uint64_t jobs = uint64_t{kForwardWidth} * s.top_k;
    p.rank_stride = packed ? rank.down_bf16_stride : rank.total_bytes;
    p.down_offset = packed ? 0 : rank.down_bf16;
    if (packed) p.workspace_bytes = jobs * (rank.gate_up_bf16_stride + rank.mid_bf16_stride);
    // Preserve the original split control's allowance and boundaries. Both
    // layouts allocate a job table, so charge it for either span experiment.
    const bool control = !packed && !limits.cap && !limits.short_tail;
    const uint64_t fixed = uint64_t{s.experts} * (sizeof(pf::Group) + sizeof(reference::PrefillSlot)) +
                           (control ? 7 * 15 : p.workspace_bytes + jobs * sizeof(PrefillJob));
    const uint64_t vec = 2ull * s.hidden, inj = 2ull * s.streams, gate = 2 * kSharedGateRows;
    const uint64_t stride = vec * s.streams + inj + 3 * vec + gate + sizeof(RouteSelection) +
                            s.top_k * (p.rank_stride + sizeof(pf::Pair));
    if (budget <= fixed) return p;
    p.capacity = static_cast<uint32_t>(std::min<uint64_t>(count, (budget - fixed) / stride));
    // All projection strides are multiples of 16. Only these two fields
    // can require padding, and only on a partial final tile.
    if (!control && p.capacity == count) {
        const auto padding = [count](uint64_t width) { return (16 - width * count % 16) % 16; };
        if (padding(inj) + padding(gate) > budget - fixed - stride * count) --p.capacity;
    }
    p.capacity = prefill_span_capacity(count, p.capacity, limits);
    return p;
}

}  // namespace stbl::models::qwen4_moe::metal
