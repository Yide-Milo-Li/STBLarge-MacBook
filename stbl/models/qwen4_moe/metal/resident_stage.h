#pragma once

// The router and the shared expert of one Qwen4 main layer as BF16 matrices in the shape
// moe_sublayer.h runs them in, read from the weight store and checked on the CPU. This is
// load-time work: nothing here belongs in a timed path.
//
//   router          [num_experts, hidden]      the source tensor as it is
//   shared_gate_up  [2 * shared_inter, hidden] the gate projection's rows, then the up
//                                              projection's
//   shared_down     [hidden, shared_inter]
//   gate_row        [kSharedGateRows, hidden]  shared_expert_gate, then rows of zeros

#include <stdint.h>

#include <vector>

#include "metal/compute/dispatcher.h"
#include "metal/compute/types.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"

namespace stbl::models::qwen4_moe::metal {

// A layer's five source matrices as BF16 words, row-major, in the shapes of the checkpoint.
struct LayerResidentSources {
    const uint16_t *router = nullptr;       // [num_experts, hidden]
    const uint16_t *shared_gate = nullptr;  // [shared_inter, hidden]
    const uint16_t *shared_up = nullptr;    // [shared_inter, hidden]
    const uint16_t *shared_down = nullptr;  // [hidden, shared_inter]
    const uint16_t *gate_row = nullptr;     // [1, hidden]
};

struct LayerResidents {
    uint32_t layer = 0;
    std::vector<uint16_t> router;
    std::vector<uint16_t> shared_gate_up;
    std::vector<uint16_t> shared_down;
    std::vector<uint16_t> gate_row;
    uint64_t store_bytes_read = 0;  // packed and source bytes read from the store, 0 when assembled
};

// Builds the staged matrices from source words. Refuses a missing matrix ("sources") and a
// nonfinite weight ("nonfinite", naming the matrix).
bool assemble_layer_residents(const MoeSublayerShape &shape,
                              const LayerResidentSources &src,
                              uint32_t layer,
                              LayerResidents &out,
                              stbl::metal::compute::ComputeError &err);

// Reads a main layer from the store. The router and the gate row have no resident form and
// come from their source ranges. The three shared projections are decoded from the resident
// store with their block CRC checked, and each decoded word is compared with the source
// checkpoint. Refuses a missing tensor, a shape or dtype other than the expected one, a CRC or
// word mismatch, and whatever assemble_layer_residents refuses.
bool load_layer_residents(const stbl::metal::weights::WeightStore &store,
                          uint32_t layer,
                          const MoeSublayerShape &shape,
                          LayerResidents &out,
                          stbl::metal::compute::ComputeError &err);

// Where a layer's staged matrices go in one run of device memory, as byte offsets from its
// start. Every offset is a multiple of 16.
struct LayerResidentOffsets {
    uint64_t router = 0;
    uint64_t shared_gate_up = 0;
    uint64_t shared_down = 0;
    uint64_t gate_row = 0;
    uint64_t total_bytes = 0;  // 7,356,416 for Qwen4
};

LayerResidentOffsets layer_resident_offsets(const MoeSublayerShape &shape);

// Copies the staged matrices to `dst` at layer_resident_offsets(). False when `res` does not
// have the shape's sizes ("residents") or dst_bytes is too small ("dst").
bool copy_layer_residents(const LayerResidents &res,
                          const MoeSublayerShape &shape,
                          uint8_t *dst,
                          uint64_t dst_bytes,
                          stbl::metal::compute::ComputeError &err);

// The staged matrices of a layer that copy_layer_residents wrote at `base_offset` of `buffer`,
// as the requests take them. base_offset must be a multiple of 16.
inline void describe_layer_residents(const stbl::metal::compute::DeviceBuffer &buffer,
                                     uint64_t base_offset,
                                     const MoeSublayerShape &shape,
                                     ReadyRouter &router,
                                     ReadySharedExpert &shared) {
    const LayerResidentOffsets at = layer_resident_offsets(shape);
    const uint64_t hidden = static_cast<uint64_t>(shape.routed.hidden);
    const uint64_t inter = static_cast<uint64_t>(shape.shared_inter);
    const auto bf16 = [&](uint64_t offset, uint64_t rows, uint64_t k) {
        ReadyProjection p;
        p.layout = stbl::metal::compute::WeightLayout::kBf16RowMajor;
        p.weights = &buffer;
        p.weights_slice = buffer.slice(base_offset + offset, rows * k * 2ull);
        return p;
    };
    router.weights = bf16(at.router, shape.routed.num_experts, hidden);
    shared.gate_up = bf16(at.shared_gate_up, inter * 2ull, hidden);
    shared.down = bf16(at.shared_down, hidden, inter);
    shared.gate_row = bf16(at.gate_row, static_cast<uint64_t>(kSharedGateRows), hidden);
}

}  // namespace stbl::models::qwen4_moe::metal
