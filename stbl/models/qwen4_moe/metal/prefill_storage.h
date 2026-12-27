#pragma once

#include <algorithm>

#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/prefill_batch.h"
#include "models/qwen4_moe/metal/reference/prefill.h"

namespace stbl::models::qwen4_moe::metal {

// The decoder owns its tile buffers and persistent history. This budget
// covers the span and the scheduler tables live during expert execution.
struct PrefillStorage {
    uint64_t rank_stride = 0, down_offset = 0, workspace_bytes = 0;
    uint64_t max_bytes = 0;  // Upper bound for any prompt of at most count positions.
    uint32_t capacity = 0;
};

inline PrefillStorage prefill_storage(const ModelShape &s, const RoutedScratchLayout &rank,
                                      uint32_t count, uint64_t budget, bool packed) {
    namespace pf = reference::prefill;
    PrefillStorage p;
    const uint64_t jobs = uint64_t{kForwardWidth} * s.top_k;
    p.rank_stride = packed ? rank.down_bf16_stride : rank.total_bytes;
    p.down_offset = packed ? 0 : rank.down_bf16;
    if (packed) p.workspace_bytes = jobs * (rank.gate_up_bf16_stride + rank.mid_bf16_stride);
    // Keep the control's original alignment allowance and span boundaries.
    // The packed path also charges its reusable job descriptors.
    const uint64_t fixed = uint64_t{s.experts} * (sizeof(pf::Group) + sizeof(reference::PrefillSlot)) +
                           (packed ? p.workspace_bytes + jobs * sizeof(PrefillJob) : 7 * 15);
    const uint64_t vec = 2ull * s.hidden, inj = 2ull * s.streams, gate = 2 * kSharedGateRows;
    const uint64_t stride = vec * s.streams + inj + 3 * vec + gate + sizeof(RouteSelection) +
                            s.top_k * (p.rank_stride + sizeof(pf::Pair));
    if (budget <= fixed) return p;
    p.capacity = static_cast<uint32_t>(std::min<uint64_t>(count, (budget - fixed) / stride));
    // All projection strides are multiples of 16. Only these two fields
    // can require padding, and only on a partial final tile.
    const auto padding = [count](uint64_t width) { return (16 - width * count % 16) % 16; };
    const uint64_t extra = packed ? padding(inj) + padding(gate) : 0;
    if (p.capacity == count && extra > budget - fixed - stride * count) --p.capacity;
    // A shorter prompt can fit an unrounded final tile. Bound it before
    // rounding the capacity for a split prompt down to a complete tile.
    if (p.capacity > kForwardWidth)
        p.max_bytes = p.capacity == count ? fixed + stride * count + extra : budget;
    if (p.capacity < count) p.capacity -= p.capacity % kForwardWidth;
    if (p.capacity <= kForwardWidth) p.capacity = 0;
    return p;
}

}  // namespace stbl::models::qwen4_moe::metal
