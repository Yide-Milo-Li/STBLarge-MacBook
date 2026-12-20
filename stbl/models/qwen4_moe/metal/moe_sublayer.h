#pragma once

// One Qwen4 MoE sublayer for one position, around the routed experts of routed_experts.h.
// With B rounding to BF16:
//
//   logits = B(W_router x)                                       encode_router
//   routes = select_routes(logits)                               on the host, route_select.h
//   [g; u] = B(W_shared_gate_up x)                               encode_moe_sublayer
//   shared = B(W_shared_down B(B(silu(g)) * u))
//   s      = B(w_shared_gate x)
//   routed = the routed experts of `routes` on x
//   out    = B(routed + B(B(sigmoid(s)) * shared))
//
// The host routing path chooses from logits the device computed, so the router runs in a
// submission of its own: the caller commits it, waits, selects, and then encodes the rest.
// Nothing here commits or waits.

#include <stddef.h>
#include <stdint.h>

#include <string>

#include "metal/compute/dispatcher.h"
#include "metal/compute/types.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "models/qwen4_moe/metal/routed_experts.h"

namespace stbl::models::qwen4_moe::metal {

struct MoeSublayerShape {
    RoutedShape routed;
    int32_t shared_inter = 512;
};

constexpr MoeSublayerShape kQwen4MoeSublayerShape{};

// The shared expert's gate is one row. The GEMV kernels take rows in fours, so the row is
// stored as the first of four with three rows of zeros after it. Each row of a GEMV is computed
// on its own, so row 0 has the value a one-row GEMV would give.
constexpr int32_t kSharedGateRows = 4;

// The router's weights as they sit on the device: [num_experts, hidden], BF16 row-major.
struct ReadyRouter {
    ReadyProjection weights;
};

// The shared expert of a layer as it sits on the device, all three BF16 row-major.
struct ReadySharedExpert {
    ReadyProjection gate_up;   // [2 * shared_inter, hidden]: the gate rows, then the up rows
    ReadyProjection down;      // [hidden, shared_inter]
    ReadyProjection gate_row;  // [kSharedGateRows, hidden]: shared_expert_gate, then zero rows
};

enum MoeTraceFlags : uint32_t {
    kMoeTraceNone = 0,
    // Every FP32 value before its rounding: the routed chain's (kRoutedTraceF32), the logits,
    // the shared expert's projections, SiLU and product, its gate and the gate's sigmoid.
    kMoeTraceF32 = kRoutedTraceF32,
    kMoeTraceTerms = kRoutedTraceTerms,
    // The shared expert's output after its gate, B(B(sigmoid(s)) * shared).
    kMoeTraceGated = 1u << 2,
};

// What one call of encode_moe_sublayer encodes. Parts left out must have run in an earlier
// submission that has completed: a part reads what the parts before it wrote.
enum MoeSublayerParts : uint32_t {
    kMoePartShared = 1u << 0,   // the shared expert and its gate value: 4 dispatches
    kMoePartRouted = 1u << 1,   // the routed experts and their weighted sum: 2 * top_k + 2
    kMoePartCombine = 1u << 2,  // out = B(routed + gated): 1 dispatch
    // The gated shared output alone, for a run without routed experts. Needs kMoeTraceGated.
    // Beside kMoePartCombine it adds nothing: the combine writes that vector under the flag.
    kMoePartGated = 1u << 3,
    kMoePartsAll = kMoePartShared | kMoePartRouted | kMoePartCombine,
};

// Where a sublayer keeps its intermediates, as byte offsets from the start of its scratch
// slice. The router's submission and the sublayer's use the same layout. A trace region that
// was not asked for is kNoScratchRegion.
struct MoeSublayerLayout {
    uint64_t logits_bf16 = 0;          // num_experts words
    uint64_t shared_gate_up_bf16 = 0;  // 2 * shared_inter words
    uint64_t shared_mid_bf16 = 0;      // shared_inter words
    uint64_t shared_down_bf16 = 0;     // hidden words
    uint64_t shared_gate_bf16 = 0;     // kSharedGateRows words; s is the first
    uint64_t routed = 0;               // the routed experts' scratch, laid out by routed_layout
    RoutedScratchLayout routed_layout;
    uint64_t routed_sum_bf16 = 0;      // hidden words

    uint64_t logits_f32 = kNoScratchRegion;
    uint64_t shared_gate_up_f32 = kNoScratchRegion;
    uint64_t shared_silu_f32 = kNoScratchRegion;
    uint64_t shared_mid_f32 = kNoScratchRegion;
    uint64_t shared_down_f32 = kNoScratchRegion;
    uint64_t shared_gate_f32 = kNoScratchRegion;  // kSharedGateRows values
    uint64_t sig_f32 = kNoScratchRegion;          // one value
    uint64_t gated_bf16 = kNoScratchRegion;       // hidden words

    uint64_t total_bytes = 0;
};

// The scratch a sublayer needs. Without trace this is the routed experts' scratch plus
//   (num_experts + 3 * shared_inter + 2 * hidden) * 2 + 16 bytes        69,136 in all for Qwen4
// and every region starts on a 16-byte boundary.
bool moe_sublayer_layout(const MoeSublayerShape &shape,
                         uint32_t trace_flags,
                         MoeSublayerLayout &out,
                         stbl::metal::compute::ComputeError &err);

struct RouterRequest {
    MoeSublayerShape shape;
    const ReadyRouter *router = nullptr;
    // shape.routed.hidden BF16 words at a 16-byte aligned offset.
    const stbl::metal::compute::DeviceBuffer *input = nullptr;
    stbl::metal::compute::BufferSlice input_slice;
    // The sublayer's scratch: at least moe_sublayer_layout().total_bytes at a 16-byte aligned
    // offset. The router writes its logits region only.
    const stbl::metal::compute::DeviceBuffer *scratch = nullptr;
    stbl::metal::compute::BufferSlice scratch_slice;
    uint32_t trace_flags = kMoeTraceNone;
};

struct RouterPlan {
    MoeSublayerLayout layout;
    stbl::metal::compute::ProjectionView view;
};

// Everything that can refuse a router request without a device: the shape ("shape",
// "num_experts"), the weights ("router"), the ranges ("input", "scratch", "overlap") and the
// GEMV view (the field its validator names).
bool plan_router(const RouterRequest &req, RouterPlan &plan, stbl::metal::compute::ComputeError &err);

// Adds the router's one GEMV to `batch`. After the batch has completed, the logits are
// shape.routed.num_experts BF16 words at plan.layout.logits_bf16 of the scratch slice.
bool encode_router(const stbl::metal::compute::Dispatcher &dispatcher,
                   stbl::metal::compute::CommandBatch &batch,
                   const RouterRequest &req,
                   RouterPlan &plan,
                   stbl::metal::compute::ComputeError &err);

struct MoeSublayerRequest {
    MoeSublayerShape shape;
    uint32_t parts = kMoePartsAll;

    // kMoePartRouted: the routes in rank order and the slots of their experts, as
    // RoutedExpertsRequest takes them. Staged non-routed requests may also pass resident `slots`
    // (or omit them with slot_count == 0) so plan_moe_sublayer protects them against scratch/output
    // overlap; keeping omitted resident slots disjoint remains the caller's responsibility.
    uint32_t expert_ids[kMaxRoutedExperts] = {};
    float weights[kMaxRoutedExperts] = {};
    const ReadyExpertSlot *slots = nullptr;
    size_t slot_count = 0;
    stbl::metal::compute::F11GemvVariant gate_up_variant = stbl::metal::compute::kF11ControlVariant;
    stbl::metal::compute::F11GemvVariant down_variant = stbl::metal::compute::kF11ControlVariant;

    // kMoePartShared. A request without that part may still pass it: its weights are then kept
    // clear of everything the request writes, as the resident slots are.
    const ReadySharedExpert *shared = nullptr;
    // Optional, and read by no part: the router's weights of the layer, which the next token's
    // router submission reads. When given, they are kept clear of everything the request writes.
    const ReadyRouter *router = nullptr;

    // The input, the scratch and its layout are those of the router's request.
    const stbl::metal::compute::DeviceBuffer *input = nullptr;
    stbl::metal::compute::BufferSlice input_slice;
    const stbl::metal::compute::DeviceBuffer *scratch = nullptr;
    stbl::metal::compute::BufferSlice scratch_slice;
    // kMoePartCombine: shape.routed.hidden BF16 words, the sublayer's output.
    const stbl::metal::compute::DeviceBuffer *output = nullptr;
    stbl::metal::compute::BufferSlice output_slice;

    uint32_t trace_flags = kMoeTraceNone;
    // Experimental throughput.metal path. Each set of F11 ranks shares
    // weights and exception buffers and uses dec4w_s0 for both projections.
    bool batch_ranks = false;
};

// Copies a selection's routes into a request. The request keeps no count of its own: planning
// takes req.shape.routed.top_k routes, so a selection of any other size is refused with field
// "top_k" and the request is left as it was. Set req.shape first.
[[nodiscard]] inline bool set_routes(MoeSublayerRequest &req,
                                     const RouteSelection &routes,
                                     stbl::metal::compute::ComputeError &err) {
    err = stbl::metal::compute::ComputeError{};
    if (routes.top_k != req.shape.routed.top_k) {
        err.field = "top_k";
        err.message = "the selection has " + std::to_string(routes.top_k) + " routes, the request's shape takes " +
                      std::to_string(req.shape.routed.top_k);
        return false;
    }
    for (uint32_t t = 0; t < kMaxRoutedExperts; ++t) {
        req.expert_ids[t] = routes.expert_ids[t];
        req.weights[t] = routes.weights[t];
    }
    return true;
}

struct SharedExpertPlan {
    stbl::metal::compute::ProjectionView gate_up;
    stbl::metal::compute::SwiGluView swiglu;
    stbl::metal::compute::ProjectionView down;
    stbl::metal::compute::ProjectionView gate_row;
};

// What a request turns into. The members of a part the request leaves out stay empty.
struct MoeSublayerPlan {
    MoeSublayerLayout layout;
    SharedExpertPlan shared;
    RoutedExpertsRequest routed_request;  // the routed half, on its regions of the scratch
    RoutedExpertsPlan routed;
    stbl::metal::compute::CombineView combine;
    uint32_t dispatches = 0;
};

// Everything that can refuse a request without a device: the parts ("parts"), the shape, the
// shared expert ("shared"), the ranges ("input", "scratch", "output", "overlap"), basic slice
// bounds and non-overlap against any passed resident `slots` (including for non-routed staged
// requests when slot_count > 0), against a passed `shared` whatever the parts, and against a
// passed `router` ("router" for a slice that is not valid), whatever plan_routed_experts refuses,
// and each dispatch's view.
// Fills `plan`.
bool plan_moe_sublayer(const MoeSublayerRequest &req,
                       MoeSublayerPlan &plan,
                       stbl::metal::compute::ComputeError &err);

// Adds routed and shared work in dependency order, followed by combine. A request that plan_moe_sublayer refuses, or that names a buffer other than
// the one its slice was cut from, encodes nothing and leaves the batch usable. Only the
// dispatcher's own checks (an F11 block without a matching binding) can fail later, and then
// the batch refuses to be committed.
bool encode_moe_sublayer(const stbl::metal::compute::Dispatcher &dispatcher,
                         stbl::metal::compute::CommandBatch &batch,
                         const MoeSublayerRequest &req,
                         MoeSublayerPlan &plan,
                         stbl::metal::compute::ComputeError &err);

struct MoeWeightCache {
    stbl::metal::compute::RoutedWeightCache gate_up, down;
};

// Single-command-buffer GPU routing. BF16 shared uses 10 dispatches, packed W uses 11.
struct MoeSublayerFusedRequest {
    MoeSublayerShape shape;
    const ReadyRouter *router = nullptr;
    const ReadySharedExpert *shared = nullptr;
    // Optional resident F11 W blocks for shared gate, up, and down; when their block buffer_ids
    // are valid they replace the BF16 shared projections via gemv_f11_w_view.
    const stbl::metal::compute::DeviceBuffer *shared_f11_w_buf = nullptr;
    stbl::metal::compute::BufferSlice shared_gate_w_block;
    stbl::metal::compute::BufferSlice shared_up_w_block;
    stbl::metal::compute::BufferSlice shared_down_w_block;

    // All candidate slots share a weight buffer per projection and a common exception
    // window. Missing experts fail wait(), including misses earlier in a multi-layer batch.
    const ReadyExpertSlot *slots = nullptr;
    uint32_t slot_count = 0;
    const stbl::metal::compute::DeviceBuffer *routes_buf = nullptr;
    stbl::metal::compute::BufferSlice routes_slice;           // RouteResultDevice

    const stbl::metal::compute::DeviceBuffer *input = nullptr;
    stbl::metal::compute::BufferSlice input_slice;
    const stbl::metal::compute::DeviceBuffer *scratch = nullptr;
    stbl::metal::compute::BufferSlice scratch_slice;
    const stbl::metal::compute::DeviceBuffer *output = nullptr;
    stbl::metal::compute::BufferSlice output_slice;
    MoeWeightCache *weight_cache = nullptr;
};

// Encodes the entire MoE sublayer (router + GPU route_select + routed/shared projections + fused
// weighted_sum_combine) into `batch` in wave order without CPU synchronization.
bool encode_moe_sublayer_fused(const stbl::metal::compute::Dispatcher &dispatcher,
                               stbl::metal::compute::CommandBatch &batch,
                               const MoeSublayerFusedRequest &req,
                               stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
