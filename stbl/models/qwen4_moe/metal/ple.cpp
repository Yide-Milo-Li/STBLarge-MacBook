#include "models/qwen4_moe/metal/ple.h"

#include <cmath>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/gated_residual.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

bool refuse(ComputeError &err, const char *field, const char *why) {
    err.field = field;
    err.message = why;
    return false;
}

// The parameter blocks of kernels_qwen4.metal.
struct PleGateParams {
    uint32_t hidden;
    float inv_count;
    float eps;
    float inv_sqrt;
    float least;
};

struct PleConvParams {
    uint32_t count;
    uint32_t row;
};

DeviceSpan at(const DeviceSpan &base, uint64_t offset) { return {base.buffer, base.offset_bytes + offset}; }

}  // namespace

bool ple_layout(const ModelShape &s, PleLayout &out, ComputeError &err) {
    out = {};
    if (!check_gated_residual_shape(s, err)) return false;
    PleLayout lay;
    uint64_t next = 0;
    const auto take = [&](uint64_t bytes) {
        const uint64_t offset = next;
        next += (bytes + 15) & ~uint64_t{15};
        return offset;
    };
    const uint64_t all = uint64_t{s.streams} * s.hidden;
    lay.key = take(all * 2);
    lay.value = take(uint64_t{s.hidden} * 2);
    lay.gated = take(all * 2);
    lay.trace = take(uint64_t{s.streams} * kPleTraceValues * 4);
    lay.conv = take(all * 4);
    lay.silu = take(all * 4);
    lay.total_bytes = next;
    out = lay;
    return true;
}

uint64_t ple_ring_bytes(const ModelShape &s) { return uint64_t{kPleRingRows} * s.streams * s.hidden * 2; }

bool encode_ple(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const PleView &view, ComputeError &err) {
    PleLayout lay;
    if (!ple_layout(s, lay, err)) return false;
    if (!view.scratch.buffer || view.scratch.offset_bytes % 16 != 0) return refuse(err, "scratch", "missing, or not at a multiple of 16 bytes");
    if (!view.ring.buffer || view.ring.offset_bytes % 16 != 0) return refuse(err, "ring", "missing, or not at a multiple of 16 bytes");
    const uint32_t all = s.streams * s.hidden;
    const uint64_t stream_bytes = uint64_t{all} * 2, row = view.position % kPleRingRows;
    const DeviceSpan key = at(view.scratch, lay.key), value = at(view.scratch, lay.value), gated = at(view.scratch, lay.gated);
    const PleWeights &w = view.weights;

    if (!encode_projection(d, batch, all, s.hidden, w.key, view.rows, key, err) ||
        !encode_projection(d, batch, s.hidden, s.hidden, w.value, view.rows, value, err)) {
        return false;
    }
    const KernelBuffer gate_args[9] = {
        kernel_arg(view.x, stream_bytes, false),
        kernel_arg(key, stream_bytes, false),
        kernel_arg(value, uint64_t{s.hidden} * 2, false),
        kernel_arg(w.norm_key, stream_bytes, false),
        kernel_arg(w.norm_query, stream_bytes, false),
        kernel_arg(w.norm_conv, stream_bytes, false),
        kernel_arg(gated, stream_bytes, true),
        kernel_arg(at(view.ring, row * stream_bytes), stream_bytes, true),
        kernel_arg(at(view.scratch, lay.trace), uint64_t{s.streams} * kPleTraceValues * 4, true),
    };
    const float least = bf16_to_f32(f32_to_bf16_rne(1e-6f));
    const PleGateParams gate_params{s.hidden, 1.0f / static_cast<float>(s.hidden), s.eps,
                                    1.0f / static_cast<float>(std::sqrt(static_cast<double>(s.hidden))), least};
    if (!d.encode_kernel(batch, kQwen4Library, "qw_ple_gate", gate_args, 9, &gate_params, sizeof gate_params,
                         {s.streams, 256}, err)) {
        return false;
    }
    const KernelBuffer conv_args[7] = {
        kernel_arg(view.x, stream_bytes, false),
        kernel_arg(gated, stream_bytes, false),
        kernel_arg(view.ring, ple_ring_bytes(s), false),
        kernel_arg(w.conv, uint64_t{all} * 4 * 2, false),
        kernel_arg(view.out, stream_bytes, true),
        kernel_arg(at(view.scratch, lay.conv), uint64_t{all} * 4, true),
        kernel_arg(at(view.scratch, lay.silu), uint64_t{all} * 4, true),
    };
    const PleConvParams conv_params{all, static_cast<uint32_t>(row)};
    return d.encode_kernel(batch, kQwen4Library, "qw_ple_conv", conv_args, 7, &conv_params, sizeof conv_params,
                           {(all + 255) / 256, 256}, err);
}

}  // namespace stbl::models::qwen4_moe::metal
