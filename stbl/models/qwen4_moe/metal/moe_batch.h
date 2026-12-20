#pragma once

#include <vector>

#include "models/qwen4_moe/metal/moe_sublayer.h"

namespace stbl::models::qwen4_moe::metal {

// One resident Qwen4 main-layer MoE sublayer. Input is [columns][2048] BF16.
// Each selected expert must be resident. Slots may be in any order and must
// share one weight buffer per layout and projection. F11 slots also share
// a global exception list. A layer may mix BF16 and F11 experts.
struct MoeBatchRequest {
    const ReadyRouter *router = nullptr;
    const ReadySharedExpert *shared = nullptr;
    const ReadyExpertSlot *slots = nullptr;
    uint32_t slot_count = 0;
    const stbl::metal::compute::DeviceBuffer *input = nullptr;
    stbl::metal::compute::BufferSlice inputs;
    uint32_t columns = 0;
    // Offline replay only. One ranked selection per independent input.
    // The router still runs, but these routes drive the expert gather.
    const std::vector<RouteSelection> *trace_routes = nullptr;
    // Power of two through 32. One gives each routed projection a single input.
    uint32_t expert_tile_limit = 32;
};

// Reuse for sequential calls. Use separate workspaces for concurrent calls.
// After a successful call, outputs are BF16 vectors in input order. Routes
// contain one RouteResultDevice per input, with indices into the grouped rows.
struct MoeBatchWorkspace {
    stbl::metal::compute::DeviceBuffer storage;
    stbl::metal::compute::DeviceBuffer panels;  // lazy scratch for one shared BF16 or routed F11 projection
    stbl::metal::compute::BufferSlice outputs, routes;
    // BF16 views for comparison with the single-column stages.
    stbl::metal::compute::BufferSlice logits, shared_gate, shared_gu, shared_mid, shared_down;
    stbl::metal::compute::BufferSlice routed_gu, routed_mid, routed_down, routed_sum;  // sum only for replay
    uint32_t active_experts = 0;
    uint32_t expert_tiles = 0;  // logical tiles, including those sharing a decode
    uint32_t grouped_rows = 0;  // includes padding, never counted as input
    uint32_t submissions = 0;
    uint32_t dispatches = 0;
    double gpu_seconds = 0;
};

// Synchronous. The first submission computes logits and shared projections.
// Host selection uses the same recipe as single-position decode. The second
// submission executes the expert tiles and gathers results in route-rank order.
// With trace_routes the two submissions merge and host selection runs after completion.
bool run_moe_batch(const stbl::metal::compute::Dispatcher &disp, const MoeBatchRequest &request,
                   MoeBatchWorkspace &workspace, stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
