#pragma once

// A Gated DeltaNet layer's attention body on the device, one position at a time: the four
// input projections, the causal convolution, the L2-normed queries and keys, the recurrence on
// the layer's FP32 state, the gated output norm and the output projection, in the operation
// order of reference/dense_ref.h.
//
// Vectors are BF16 words in device buffers unless a comment says FP32. After encode_gdn returns
// false the batch must not be committed.

#include <stdint.h>

#include "metal/compute/dense.h"
#include "metal/compute/dispatcher.h"
#include "models/qwen4_moe/metal/model_shape.h"

namespace stbl::models::qwen4_moe::metal {

// False with field "shape" for sizes the kernels cannot run: a head size that is a multiple of
// 32 up to 1024, and value heads that are a multiple of the key heads.
bool check_gdn_shape(const ModelShape &shape, stbl::metal::compute::ComputeError &err);

// A layer's tensors as the checkpoint stores them, with channels = (2 key_heads + value_heads) * dim.
struct GdnWeights {
    stbl::metal::compute::DeviceSpan qkv;      // in_proj_qkv [channels][hidden]
    stbl::metal::compute::DeviceSpan z;        // in_proj_z [value_heads * dim][hidden]
    stbl::metal::compute::DeviceSpan a;        // in_proj_a [value_heads][hidden]
    stbl::metal::compute::DeviceSpan b;        // in_proj_b [value_heads][hidden]
    stbl::metal::compute::DeviceSpan out;      // out_proj [hidden][value_heads * dim]
    stbl::metal::compute::DeviceSpan conv;     // conv1d.weight [channels][4]
    stbl::metal::compute::DeviceSpan a_log;    // A_log [value_heads]
    stbl::metal::compute::DeviceSpan dt_bias;  // dt_bias [value_heads]
    stbl::metal::compute::DeviceSpan norm;     // norm.weight [dim]
};

// What a layer keeps between positions, as byte offsets into its state span. A sequence starts
// from a span of zero bytes.
struct GdnStateLayout {
    uint64_t history = 0;    // [3][channels] words: the convolution's inputs of the last three positions
    uint64_t recurrent = 0;  // [value_heads][dim][dim] FP32
    uint64_t total_bytes = 0;
};

// FP32 values qw_gdn_gates traces per value head: exp(A_log), exp(a + dt_bias), the softplus,
// sigmoid(b), g and the decay exp(g).
constexpr uint32_t kGdnFunctions = 6;

// Where a step keeps its vectors, as byte offsets into its scratch span. Every offset is a
// multiple of 16.
struct GdnLayout {
    uint64_t qkv = 0;       // [channels]
    uint64_t z = 0;         // [value_heads * dim]
    uint64_t a = 0;         // [value_heads]
    uint64_t b = 0;         // [value_heads]
    uint64_t conv = 0;      // [channels]: query heads, key heads, value heads
    uint64_t silu = 0;      // [channels] FP32: the convolution before its last rounding
    uint64_t q = 0;         // [key_heads][dim] FP32
    uint64_t k = 0;         // [key_heads][dim] FP32
    uint64_t inv_norm = 0;  // [2 * key_heads] FP32
    uint64_t funcs = 0;     // [value_heads][kGdnFunctions] FP32
    uint64_t beta = 0;      // [value_heads]
    uint64_t o = 0;         // [value_heads * dim]: the recurrence's output
    uint64_t gated = 0;     // [value_heads * dim]: what the output projection reads
    uint64_t inv_rms = 0;   // [value_heads] FP32
    uint64_t sig = 0;       // [value_heads * dim] FP32: the output gate before its rounding
    uint64_t total_bytes = 0;
};

// Both false for a shape check_gdn_shape refuses.
bool gdn_state_layout(const ModelShape &shape, GdnStateLayout &out, stbl::metal::compute::ComputeError &err);
bool gdn_layout(const ModelShape &shape, GdnLayout &out, stbl::metal::compute::ComputeError &err);

struct GdnView {
    GdnWeights weights;
    stbl::metal::compute::DeviceSpan x;        // [hidden], the layer's input from the gated-residual mix
    stbl::metal::compute::DeviceSpan state;    // gdn_state_layout().total_bytes, updated in place
    stbl::metal::compute::DeviceSpan scratch;  // gdn_layout().total_bytes, at a multiple of 16 bytes
    stbl::metal::compute::DeviceSpan out;      // out: [hidden]
    uint64_t position = 0;                     // of this token in its sequence
    bool wide = false;                         // gdn_columns.h: scratch has room for kWideWidth positions
};

// Ten dispatches. The state span then holds this position's input and state.
bool encode_gdn(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                const ModelShape &shape, const GdnView &view, stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
