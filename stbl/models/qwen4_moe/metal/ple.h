#pragma once

// The n-gram (PLE) update of the four streams on the device, one position at a time: the key
// and value projections of the position's n-gram rows, the gate, the gated value's norm into a
// ring of ten positions, the dilated convolution over that ring and the update, in the
// operation order of reference/dense_ref.h (ple_update).
//
// Vectors are BF16 words in device buffers unless a comment says FP32. After encode_ple returns
// false the batch must not be committed.

#include <stdint.h>

#include "metal/compute/dense.h"
#include "metal/compute/dispatcher.h"
#include "models/qwen4_moe/metal/model_shape.h"

namespace stbl::models::qwen4_moe::metal {

constexpr uint32_t kPleRingRows = 10;   // positions the dilated convolution reaches back over, and this one
constexpr uint32_t kPleTraceValues = 5; // FP32 values qw_ple_gate traces per stream

// The layer's tensors as the checkpoint stores them, with all = streams * hidden.
struct PleWeights {
    stbl::metal::compute::DeviceSpan key;         // key_proj [all][hidden]
    stbl::metal::compute::DeviceSpan value;       // value_proj [hidden][hidden]
    stbl::metal::compute::DeviceSpan norm_key;    // norm_key [all]
    stbl::metal::compute::DeviceSpan norm_query;  // norm_query [all]
    stbl::metal::compute::DeviceSpan norm_conv;   // norm_conv [all]
    stbl::metal::compute::DeviceSpan conv;        // conv1d.weight [all][4]
};

// Where a step keeps its vectors, as byte offsets into its scratch span. Every offset is a
// multiple of 16.
struct PleLayout {
    uint64_t key = 0;    // [all]: the key projection
    uint64_t value = 0;  // [hidden]: the value projection
    uint64_t gated = 0;  // [all]: the gated value
    uint64_t trace = 0;  // [streams][kPleTraceValues] FP32: the inverse RMS of the key and of x, the dot product, the sigmoid, the inverse RMS of the gated value
    uint64_t conv = 0;   // [all] FP32: the convolution before its rounding
    uint64_t silu = 0;   // [all] FP32: its SiLU before the rounding
    uint64_t total_bytes = 0;
};

// False for a shape check_gated_residual_shape refuses.
bool ple_layout(const ModelShape &shape, PleLayout &out, stbl::metal::compute::ComputeError &err);

// The bytes of the ring: kPleRingRows rows of all words, the normed gated value of position p
// in row p % kPleRingRows. A sequence starts from zeroed bytes.
uint64_t ple_ring_bytes(const ModelShape &shape);

struct PleView {
    PleWeights weights;
    stbl::metal::compute::DeviceSpan x;        // [streams][hidden], the streams before the update
    stbl::metal::compute::DeviceSpan rows;     // [hidden]: the position's sixteen n-gram rows, in order
    stbl::metal::compute::DeviceSpan ring;     // ple_ring_bytes(), at a multiple of 16 bytes
    stbl::metal::compute::DeviceSpan scratch;  // ple_layout().total_bytes, at a multiple of 16 bytes
    stbl::metal::compute::DeviceSpan out;      // out: [streams][hidden], the updated streams
    uint64_t position = 0;
    // For ple_columns.h: the ring's rows of the nine positions before this one, then room for those of this view. With
    // consecutive views in one such array the host has nothing to copy in between. Unset, it lies in the scratch.
    stbl::metal::compute::DeviceSpan history;
};

// Four dispatches.
bool encode_ple(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                const ModelShape &shape, const PleView &view, stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
