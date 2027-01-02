#include "models/qwen4_moe/metal/ple_columns.h"

#include <cmath>
#include <cstring>

#include "metal/compute/reference.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/gated_residual.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

constexpr uint32_t kHistory = kPleRingRows - 1;

DeviceSpan at(DeviceSpan base, uint64_t offset) { return {base.buffer, base.offset_bytes + offset}; }

uint8_t *data(DeviceSpan span) { return static_cast<uint8_t *>(span.buffer->contents()) + span.offset_bytes; }

bool layouts(const ModelShape &s, const PleView &v, uint32_t columns, PleLayout &lay, ComputeError &err) {
    if (!ple_columns_layout(s, lay, err)) return false;
    if (!columns || columns > kForwardWidth || v.position > UINT64_MAX - (columns - 1)) {
        err = {"columns", "PLE needs 1..8 consecutive positions"};
        return false;
    }
    const BufferSlice scratch = kernel_arg(v.scratch, lay.total_bytes, true).slice;
    const BufferSlice ring = kernel_arg(v.ring, ple_ring_bytes(s), false).slice;
    if (!validate_buffer_slice(scratch, lay.total_bytes, 16, "scratch", err) ||
        !validate_buffer_slice(ring, ple_ring_bytes(s), 16, "ring", err)) return false;
    if (slices_overlap(scratch, ring)) {
        err = {"scratch", "PLE scratch overlaps the committed ring"};
        return false;
    }
    return true;
}

uint64_t row_bytes(const ModelShape &s) { return uint64_t{s.streams} * s.hidden * 2; }

DeviceSpan history_of(const ModelShape &s, const PleView &v, const PleLayout &lay) {
    return v.history.buffer ? v.history : at(v.scratch, lay.total_bytes - (kHistory + kForwardWidth) * row_bytes(s));
}

}  // namespace

bool ple_columns_layout(const ModelShape &s, PleLayout &out, ComputeError &err) {
    if (!ple_layout(s, out, err)) return false;
    out.key *= kForwardWidth;
    out.value *= kForwardWidth;
    out.gated *= kForwardWidth;
    out.trace *= kForwardWidth;
    out.conv *= kForwardWidth;
    out.silu *= kForwardWidth;
    out.total_bytes = out.total_bytes * kForwardWidth + uint64_t{kHistory + kForwardWidth} * s.streams * s.hidden * 2;
    return true;
}

bool encode_ple_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const PleView &v,
                        uint32_t columns, ComputeError &err) {
    PleLayout lay;
    if (!layouts(s, v, columns, lay, err)) return false;
    const uint32_t all = s.streams * s.hidden;
    const uint64_t bytes = uint64_t{all} * 2, hidden_bytes = uint64_t{s.hidden} * 2;
    const uint64_t trace_bytes = uint64_t{s.streams} * kPleTraceValues * 4;
    const DeviceSpan key = at(v.scratch, lay.key), value = at(v.scratch, lay.value);
    const DeviceSpan history = history_of(s, v, lay);
    const PleWeights &w = v.weights;
    const auto streams = kernel_arg(v.x, columns * bytes, false).slice;
    const auto out = kernel_arg(v.out, columns * bytes, true).slice;
    if (!validate_buffer_slice(streams, columns * bytes, 2, "x", err) ||
        !validate_buffer_slice(out, columns * bytes, 2, "out", err)) return false;
    // Each convolution binds a single column. Check the whole output before an
    // earlier column can overwrite a later input or a row needed at fold time.
    if (slices_overlap(out, streams) || slices_overlap(out, v.ring.buffer->slice(v.ring.offset_bytes, ple_ring_bytes(s))) ||
        slices_overlap(out, v.scratch.buffer->slice(v.scratch.offset_bytes, lay.total_bytes)) ||
        slices_overlap(out, kernel_arg(history, (kHistory + columns) * bytes, true).slice)) {
        err = {"overlap", "PLE output overlaps streams, ring, history or scratch"};
        return false;
    }

    if (!encode_projection_columns(d, batch, {all, s.hidden, w.key, v.rows, key, {}}, columns, err) ||
        !encode_projection_columns(d, batch, {s.hidden, s.hidden, w.value, v.rows, value, {}}, columns, err)) return false;

    // Each column sees a ten-row window with its own normalized gate at row nine, even across a ring wrap.
    if (!v.history.buffer) unroll_ple_ring(s, v, history);
    const struct {
        uint32_t hidden;
        float inv_count, eps, inv_sqrt, least;
    } gate{s.hidden, 1.0f / static_cast<float>(s.hidden), s.eps,
           1.0f / static_cast<float>(std::sqrt(static_cast<double>(s.hidden))), bf16_to_f32(f32_to_bf16_rne(1e-6f))};
    for (uint32_t i = 0; i < columns; ++i) {
        const KernelBuffer args[] = {
            kernel_arg(at(v.x, i * bytes), bytes, false),
            kernel_arg(at(key, i * bytes), bytes, false),
            kernel_arg(at(value, i * hidden_bytes), hidden_bytes, false),
            kernel_arg(w.norm_key, bytes, false),
            kernel_arg(w.norm_query, bytes, false),
            kernel_arg(w.norm_conv, bytes, false),
            kernel_arg(at(v.scratch, lay.gated + i * bytes), bytes, true),
            kernel_arg(at(history, (kHistory + i) * bytes), bytes, true),
            kernel_arg(at(v.scratch, lay.trace + i * trace_bytes), trace_bytes, true),
        };
        if (!d.encode_kernel(batch, kQwen4Library, "qw_ple_gate", args, 9, &gate, sizeof gate, {s.streams, 256}, err))
            return false;
    }
    const uint32_t conv[] = {all, kHistory};
    for (uint32_t i = 0; i < columns; ++i) {
        const KernelBuffer args[] = {
            kernel_arg(at(v.x, i * bytes), bytes, false),
            kernel_arg(at(v.scratch, lay.gated + i * bytes), bytes, false),
            kernel_arg(at(history, i * bytes), ple_ring_bytes(s), false),
            kernel_arg(w.conv, bytes * 4, false),
            kernel_arg(at(v.out, i * bytes), bytes, true),
            kernel_arg(at(v.scratch, lay.conv + i * bytes * 2), bytes * 2, true),
            kernel_arg(at(v.scratch, lay.silu + i * bytes * 2), bytes * 2, true),
        };
        if (!d.encode_kernel(batch, kQwen4Library, "qw_ple_conv", args, 7, conv, sizeof conv, {(all + 255) / 256, 256}, err))
            return false;
    }
    return true;
}

void unroll_ple_ring(const ModelShape &s, const PleView &v, const DeviceSpan &history) {
    const uint64_t bytes = row_bytes(s), oldest = (v.position % kPleRingRows + 1) % kPleRingRows;
    for (uint32_t i = 0; i < kHistory; ++i) {
        memcpy(data(history) + i * bytes, data(v.ring) + (oldest + i) % kPleRingRows * bytes, bytes);
    }
}

void fold_ple_columns(const ModelShape &s, const PleView &v, uint32_t keep) {
    PleLayout lay;
    ComputeError err;
    if (!keep || !layouts(s, v, keep, lay, err)) return;
    const uint64_t bytes = row_bytes(s);
    const auto *pending = data(history_of(s, v, lay)) + kHistory * bytes;
    for (uint32_t i = 0; i < keep; ++i) {
        memcpy(data(v.ring) + (v.position + i) % kPleRingRows * bytes, pending + i * bytes, bytes);
    }
}

}  // namespace stbl::models::qwen4_moe::metal
