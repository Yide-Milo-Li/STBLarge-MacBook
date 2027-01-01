#pragma once

// The routed half of a Qwen4 MoE sublayer for one position: top_k experts, already chosen and
// already loaded, applied to one FFN input and reduced to one vector.
//
//   gate_up[t] = B(W_gate_up[id[t]] x)                      rows 0..inter-1 gate, the rest up
//   mid[t]     = B(B(silu(gate[t])) * up[t])
//   down[t]    = B(W_down[id[t]] mid[t])
//   routed     = weighted sum of down[0..top_k-1] with weights[t] (WeightedSumView, types.h)
//
// B rounds to BF16; t is the route rank. Route selection and the shared expert are not here.

#include <stddef.h>
#include <stdint.h>

#include "metal/compute/dispatcher.h"
#include "metal/compute/types.h"

namespace stbl::models::qwen4_moe::metal {

constexpr uint32_t kMaxRoutedExperts = stbl::metal::compute::kMaxWeightedSumTerms;

struct RoutedShape {
    int32_t hidden = 2048;
    int32_t inter = 512;
    uint32_t num_experts = 256;
    uint32_t top_k = 8;
};

constexpr RoutedShape kQwen4RoutedShape{};

// One projection's weights as they sit on the device. An F11 block must have been bound with
// Dispatcher::bind_f11_k_block to the exception range named here.
struct ReadyProjection {
    stbl::metal::compute::WeightLayout layout = stbl::metal::compute::WeightLayout::kF11K;
    const stbl::metal::compute::DeviceBuffer *weights = nullptr;
    stbl::metal::compute::BufferSlice weights_slice;
    // F11 only.
    stbl::metal::compute::ExceptionBindingMode exception_mode = stbl::metal::compute::ExceptionBindingMode::kNone;
    const stbl::metal::compute::DeviceBuffer *exceptions = nullptr;
    stbl::metal::compute::BufferSlice exceptions_slice;
    uint64_t exception_base = 0;
    uint64_t exception_length = 0;
};

// A loaded expert. expert_id is the logical expert the router names; physical_slot says where
// the caller keeps it and is carried into the views for reports only. Nothing here depends on
// the order of the slots or on where their bytes are.
struct ReadyExpertSlot {
    uint32_t expert_id = 0;
    uint32_t physical_slot = 0;
    ReadyProjection gate_up;  // [2 * inter, hidden]
    ReadyProjection down;     // [hidden, inter]
};

enum RoutedTraceFlags : uint32_t {
    kRoutedTraceNone = 0,
    // Keep every FP32 value before its rounding: both projections, SiLU, the SwiGLU product
    // and the routed sum.
    kRoutedTraceF32 = 1u << 0,
    // Keep each rank's weighted term B(down[t] * B(weights[t])).
    kRoutedTraceTerms = 1u << 1,
};

constexpr uint64_t kNoScratchRegion = UINT64_MAX;
constexpr uint32_t kEveryRank = UINT32_MAX;

// Where one submission keeps its intermediates, as byte offsets from the start of its scratch
// slice. Rank t's vector of a region is at offset + t * stride. A trace region that was not
// asked for is kNoScratchRegion.
struct RoutedScratchLayout {
    uint64_t gate_up_bf16 = 0;
    uint64_t gate_up_bf16_stride = 0;
    uint64_t mid_bf16 = 0;
    uint64_t mid_bf16_stride = 0;
    uint64_t down_bf16 = 0;
    uint64_t down_bf16_stride = 0;

    uint64_t gate_up_f32 = kNoScratchRegion;
    uint64_t gate_up_f32_stride = 0;
    uint64_t silu_f32 = kNoScratchRegion;
    uint64_t mid_f32 = kNoScratchRegion;
    uint64_t inter_f32_stride = 0;  // of silu_f32 and mid_f32
    uint64_t down_f32 = kNoScratchRegion;
    uint64_t down_f32_stride = 0;
    uint64_t sum_f32 = kNoScratchRegion;  // one vector, not per rank
    uint64_t terms_bf16 = kNoScratchRegion;
    uint64_t terms_bf16_stride = 0;

    uint64_t total_bytes = 0;
};

// The scratch a submission needs. Without trace this is
//   top_k * (2 * inter + inter + hidden) * 2 bytes        57,344 for Qwen4
// and every region starts on a 16-byte boundary.
bool routed_scratch_layout(const RoutedShape &shape,
                           uint32_t trace_flags,
                           RoutedScratchLayout &out,
                           stbl::metal::compute::ComputeError &err);

struct RoutedExpertsRequest {
    RoutedShape shape;
    // The routes in rank order: shape.top_k distinct expert IDs below shape.num_experts and
    // their finite weights. Each ID must have exactly one entry in `slots`.
    uint32_t expert_ids[kMaxRoutedExperts] = {};
    float weights[kMaxRoutedExperts] = {};
    const ReadyExpertSlot *slots = nullptr;
    size_t slot_count = 0;
    // The ranks to project, one bit each, and whether the weighted sum follows. Only those ranks need
    // a slot. The sum reads the down output of every rank, so the ranks left out must have been
    // projected into the same scratch by a submission that the device finishes before this one.
    uint32_t ranks = kEveryRank;
    bool sum = true;

    // shape.hidden BF16 words at a 16-byte aligned offset.
    const stbl::metal::compute::DeviceBuffer *input = nullptr;
    stbl::metal::compute::BufferSlice input_slice;
    // At least routed_scratch_layout().total_bytes at a 16-byte aligned offset. The submission
    // owns these bytes until it completes.
    const stbl::metal::compute::DeviceBuffer *scratch = nullptr;
    stbl::metal::compute::BufferSlice scratch_slice;
    // shape.hidden BF16 words: the routed sum.
    const stbl::metal::compute::DeviceBuffer *output = nullptr;
    stbl::metal::compute::BufferSlice output_slice;

    // Kernels for F11 slots; BF16 slots ignore them.
    stbl::metal::compute::F11GemvVariant gate_up_variant = stbl::metal::compute::kF11ControlVariant;
    stbl::metal::compute::F11GemvVariant down_variant = stbl::metal::compute::kF11ControlVariant;
    uint32_t trace_flags = kRoutedTraceNone;
};

// What a request turns into: the scratch layout, the slot each rank resolved to, and the view of
// every dispatch in the order it is encoded. Entries of ranks the request leaves out stay empty.
struct RoutedExpertsPlan {
    RoutedScratchLayout layout;
    uint32_t ranks = 0;  // those of the request, below top_k
    size_t slot_index[kMaxRoutedExperts] = {};  // rank -> index into RoutedExpertsRequest::slots
    stbl::metal::compute::ProjectionView gate_up[kMaxRoutedExperts];
    stbl::metal::compute::SwiGluView swiglu;  // over all ranks, see swiglu_ranks
    stbl::metal::compute::ProjectionView down[kMaxRoutedExperts];
    stbl::metal::compute::WeightedSumView sum;
    uint32_t dispatches = 0;  // with all ranks 2 * top_k projections, one SwiGLU, one sum

    bool projects(uint32_t rank) const { return ranks >> rank & 1u; }
};

// The part of a SwiGLU over all ranks that covers `count` of them from `first`.
stbl::metal::compute::SwiGluView swiglu_ranks(const stbl::metal::compute::SwiGluView &all, uint32_t first, uint32_t count);

// Adds the SwiGLU of plan.ranks, one dispatch for each run of neighbouring ranks. The kernel works on
// each element alone, so the split does not show in the result. `f32_out` is null without that trace.
bool encode_routed_swiglu(const stbl::metal::compute::Dispatcher &dispatcher,
                          stbl::metal::compute::CommandBatch &batch,
                          const RoutedExpertsPlan &plan,
                          const stbl::metal::compute::DeviceBuffer *scratch,
                          const stbl::metal::compute::DeviceBuffer *f32_out,
                          stbl::metal::compute::ComputeError &err);

// Everything that can refuse a request without a device: the shape ("shape", "top_k"), the
// routes ("expert_ids", "weights"), the slot of every route it projects ("ranks", "slots"), the input, scratch and
// output ranges ("input", "scratch", "output", "overlap") and each dispatch's view (the field
// its validator names). Checks scratch/output non-overlap against every slot in `slots` (including unselected
// resident slots; every slot in `slots` must therefore have non-empty, in-bounds weights_slice
// and, for kF11K, exceptions_slice), while validating full projection metadata only on the
// routed `top_k` slots. Keeping any resident slots omitted from `slots` disjoint remains the
// caller's responsibility. Fills `plan`.
bool plan_routed_experts(const RoutedExpertsRequest &req,
                         RoutedExpertsPlan &plan,
                         stbl::metal::compute::ComputeError &err);

// Adds the dispatches of one request to `batch`: gate/up per rank, one SwiGLU over all ranks,
// down per rank, then the weighted sum. Every rank writes its own slices of the scratch, so the
// intermediates of a completed submission can be read back by rank. The batch stays the
// caller's: several requests may share it, and nothing here commits or waits.
// A request that plan_routed_experts refuses, or that names a buffer other than the one its
// slice was cut from, encodes nothing and leaves the batch usable. Only the dispatcher's own
// checks (an F11 block without a matching binding) can fail later, and then the batch refuses
// to be committed.
bool encode_routed_experts(const stbl::metal::compute::Dispatcher &dispatcher,
                           stbl::metal::compute::CommandBatch &batch,
                           const RoutedExpertsRequest &req,
                           RoutedExpertsPlan &plan,
                           stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
