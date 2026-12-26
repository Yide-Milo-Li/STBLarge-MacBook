#pragma once

#include "models/qwen4_moe/metal/forward_routes.h"

namespace stbl::models::qwen4_moe::metal {

struct PrefillJob {
    size_t slot = 0;  // index in the current lease
    ForwardExpert::Pair pair{};
    stbl::metal::compute::ProjectionView gate_up, down;
    stbl::metal::compute::SwiGluView swiglu;  // only the first view is used when batched
};

// Plan the first count jobs of a single submission in lease order. The
// workspace expires after down. Ranks remain live until the layer reduction.
bool plan_prefill_batch(const RoutedShape &shape, const std::vector<RouteSelection> &routes,
                        const std::vector<ReadyExpertSlot> &slots, std::vector<PrefillJob> &jobs, size_t count,
                        const stbl::metal::compute::BufferSlice &inputs, const stbl::metal::compute::BufferSlice &workspace,
                        const stbl::metal::compute::BufferSlice &ranks, stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
