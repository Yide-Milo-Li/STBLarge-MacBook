#pragma once

#include "models/qwen4_moe/metal/moe_sublayer.h"

namespace stbl::models::qwen4_moe::metal {

// One resident Qwen4 main-layer MoE sublayer. Input is [columns][2048] BF16.
// Each selected expert must be resident. Slots may be in any order and must
// share the packed weight buffer and global exception list per projection.
struct MoeBatchRequest {
    const ReadyRouter *router = nullptr;
    const ReadySharedExpert *shared = nullptr;
    const ReadyExpertSlot *slots = nullptr;
    uint32_t slot_count = 0;
    const stbl::metal::compute::DeviceBuffer *input = nullptr;
    stbl::metal::compute::BufferSlice inputs;
    uint32_t columns = 0;
};

// Reuse for sequential calls. Use separate workspaces for concurrent calls.
// After a successful call, outputs are BF16 vectors in input order. Routes
// contain one RouteResultDevice per input, with indices into the grouped rows.
struct MoeBatchWorkspace {
    stbl::metal::compute::DeviceBuffer storage;
    stbl::metal::compute::BufferSlice outputs, routes;
    uint32_t active_experts = 0;
    uint32_t grouped_rows = 0;  // includes padding, never counted as input
    uint32_t dispatches = 0;
    double gpu_seconds = 0;
};

// Synchronous. The first submission computes logits and shared projections.
// Host selection uses the same recipe as single-position decode. The second
// submission executes the expert tiles and gathers results in route-rank order.
bool run_moe_batch(const stbl::metal::compute::Dispatcher &disp, const MoeBatchRequest &request,
                   MoeBatchWorkspace &workspace, stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
