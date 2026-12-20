#pragma once

// The gated residual around every Qwen4 sublayer on the device: the grouped norm of the four
// streams, the mix that makes the sublayer's input, and the write-back of its output. Each
// encoder adds dispatches of kernels_qwen4.metal, kernels_dense.metal and the pinned GEMV to a
// caller's batch, in the operation order of reference/dense_ref.h.
//
// Vectors are BF16 words in device buffers. A view's spans must not overlap unless a comment
// says so. After an encoder returns false the batch must not be committed.

#include <stdint.h>

#include <string>

#include "metal/compute/dense.h"
#include "metal/compute/dispatcher.h"
#include "models/qwen4_moe/metal/model_shape.h"

namespace stbl::models::qwen4_moe::metal {

inline constexpr char kQwen4Library[] = "qwen4";

// Loads kernels_dense.metal and kernels_qwen4.metal under the names the encoders use, then
// runs check_contraction. Call once per Dispatcher.
bool load_decode_libraries(stbl::metal::compute::Dispatcher &dispatcher, const std::string &dense_path,
                           const std::string &qwen4_path, stbl::metal::compute::ComputeError &err);

// Runs qw_contract_probe: false with field "contraction" when the compiler fused a multiply
// and an add that kernels_qwen4.metal writes separately, or did not fuse an fma().
bool check_contraction(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::ComputeError &err);

// False with field "shape" for sizes the kernels cannot run: four streams, hidden a multiple
// of 256, a low rank that is a multiple of 32.
bool check_gated_residual_shape(const ModelShape &shape, stbl::metal::compute::ComputeError &err);

// Which columns a thread of the norm sums (NormOrder of the reference): kColumns for a norm on
// its own input, kPacks for the norm of a stream a write-back left.
enum class HcSumOrder : uint32_t { kColumns = 0, kPacks = 1 };

constexpr uint64_t kHcTraceBytes = 4 * 2 * sizeof(float);

struct HcNormView {
    HcSumOrder order = HcSumOrder::kColumns;
    stbl::metal::compute::DeviceSpan x;       // [streams][hidden]
    stbl::metal::compute::DeviceSpan weight;  // [streams][hidden], the norm's weight
    stbl::metal::compute::DeviceSpan n;       // out: [streams][hidden]
    stbl::metal::compute::DeviceSpan trace;   // out: kHcTraceBytes, FP32 sum of squares and inverse RMS per stream
};

// One dispatch.
bool encode_hc_norm(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                    const ModelShape &shape, const HcNormView &view, stbl::metal::compute::ComputeError &err);

struct HcCombineView {
    stbl::metal::compute::DeviceSpan x;    // [streams][hidden]
    stbl::metal::compute::DeviceSpan o;    // [hidden], the sublayer's output
    stbl::metal::compute::DeviceSpan inj;  // [streams], from the site's mix
    stbl::metal::compute::DeviceSpan out;  // out: [streams][hidden]
};

// One dispatch: out = B(x + B(o * inj)).
bool encode_hc_combine(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                       const ModelShape &shape, const HcCombineView &view, stbl::metal::compute::ComputeError &err);

struct HcCombineNormView {
    HcCombineView combine;
    stbl::metal::compute::DeviceSpan weight;  // the next norm's weight
    stbl::metal::compute::DeviceSpan n;       // out: the norm of `combine.out` in the kPacks order
    stbl::metal::compute::DeviceSpan trace;   // out: as HcNormView::trace
};

// encode_hc_combine and encode_hc_norm(kPacks) of its output in one dispatch, with the same
// bits in every output.
bool encode_hc_combine_norm(const stbl::metal::compute::Dispatcher &dispatcher,
                            stbl::metal::compute::CommandBatch &batch, const ModelShape &shape,
                            const HcCombineNormView &view, stbl::metal::compute::ComputeError &err);

// One site's projections, BF16 row-major as the checkpoint stores them.
struct GatedResidualWeights {
    stbl::metal::compute::DeviceSpan down;    // input_mix_weight_down [lowrank][streams * hidden]
    stbl::metal::compute::DeviceSpan up;      // input_mix_weight_up [streams * hidden][lowrank]
    stbl::metal::compute::DeviceSpan inject;  // block_inject_weight [streams][streams * hidden]; the mixer has none
};

// Where a mix keeps its intermediate vectors, as byte offsets into its scratch span. Every
// offset is a multiple of 16.
struct HcMixLayout {
    uint64_t down = 0;    // [lowrank] words: the down projection
    uint64_t inject = 0;  // [streams] words: the inject projection
    uint64_t act = 0;     // [lowrank] words
    uint64_t silu = 0;    // [lowrank] FP32: the activation before its rounding
    uint64_t gate = 0;    // [streams][hidden] words: the up projection
    uint64_t sig = 0;     // [streams][hidden] FP32 gate sigmoids, then [streams] of the inject vector
    uint64_t inj = 0;     // [streams] words: takes the kernel's inj argument when the view has none
    uint64_t total_bytes = 0;
};

// False for a shape check_gated_residual_shape refuses.
bool hc_mix_layout(const ModelShape &shape, HcMixLayout &out, stbl::metal::compute::ComputeError &err);

struct HcMixView {
    GatedResidualWeights weights;
    stbl::metal::compute::DeviceSpan n;        // [streams][hidden], the norm, at a multiple of 16 bytes
    stbl::metal::compute::DeviceSpan scratch;  // hc_mix_layout().total_bytes, at a multiple of 16 bytes
    stbl::metal::compute::DeviceSpan x;        // out: [hidden], the sublayer's input
    stbl::metal::compute::DeviceSpan inj;      // out: [streams]; given exactly when the weights have inject
};

// The down projection, the inject projection when the site has one, the activation, the up
// projection and the mix: five dispatches, four for the mixer.
bool encode_hc_mix(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                   const ModelShape &shape, const HcMixView &view, stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
