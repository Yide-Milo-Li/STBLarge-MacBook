#include "metal/compute/dense.h"

namespace stbl::metal::compute {

namespace {

bool refuse(ComputeError &err, const char *field, const char *why) {
    err.field = field;
    err.message = why;
    return false;
}

// The kernel's parameter block (GemvRowsParams in kernels_dense.metal).
struct GemvRowsParams {
    uint32_t rows;
    uint32_t k;
};

constexpr uint32_t kThreadsPerGroup = 256;

}  // namespace

KernelBuffer kernel_arg(const DeviceSpan &span, uint64_t bytes, bool write) {
    if (!span.buffer) return {nullptr, BufferSlice{}, write};
    return {span.buffer, span.buffer->slice(span.offset_bytes, bytes), write};
}

bool check_gemv_rows(const GemvRowsView &view, ComputeError &err) {
    err = {};
    if (view.rows == 0 || view.k == 0 || view.k % 32 != 0) {
        return refuse(err, "shape", "gemv_bf16_rows takes at least one row and k a multiple of 32");
    }
    // The grid is rows rounded up to whole groups, and the kernel indexes words with 32 bits.
    if (view.rows > UINT32_MAX - kThreadsPerGroup || uint64_t{view.rows} * view.k > UINT32_MAX) {
        return refuse(err, "shape", "gemv_bf16_rows matrix too large");
    }
    // The kernel loads four words at a time.
    if (view.weights.offset_bytes % 8 != 0) return refuse(err, "weights", "offset is not a multiple of 8 bytes");
    if (view.input.offset_bytes % 8 != 0) return refuse(err, "input", "offset is not a multiple of 8 bytes");
    return true;
}

bool encode_gemv_rows(const Dispatcher &dispatcher, CommandBatch &batch, const GemvRowsView &view, ComputeError &err) {
    if (!check_gemv_rows(view, err)) return false;
    const bool f32 = view.output_f32.buffer != nullptr;
    KernelBuffer args[4] = {
        kernel_arg(view.weights, uint64_t{view.rows} * view.k * 2, false),
        kernel_arg(view.input, uint64_t{view.k} * 2, false),
        kernel_arg(view.output_bf16, uint64_t{view.rows} * 2, true),
        kernel_arg(view.output_f32, uint64_t{view.rows} * 4, true),
    };
    const GemvRowsParams params{view.rows, view.k};
    const KernelGrid grid{(view.rows + kThreadsPerGroup - 1) / kThreadsPerGroup, kThreadsPerGroup};
    return dispatcher.encode_kernel(batch, kDenseLibrary, f32 ? "gemv_bf16_rows_f32" : "gemv_bf16_rows", args,
                                    f32 ? 4 : 3, &params, sizeof params, grid, err);
}

bool encode_projection(const Dispatcher &dispatcher, CommandBatch &batch, uint32_t rows, uint32_t k,
                       const DeviceSpan &w, const DeviceSpan &x, const DeviceSpan &y, ComputeError &err) {
    if (!w.buffer || !x.buffer || !y.buffer) return refuse(err, "buffers", "projection without a buffer");
    if (rows % 4 != 0 || k % 512 != 0 || rows > INT32_MAX || k > INT32_MAX) {
        GemvRowsView v;
        v.rows = rows, v.k = k, v.weights = w, v.input = x, v.output_bf16 = y;
        return encode_gemv_rows(dispatcher, batch, v, err);
    }
    ProjectionView v;
    v.rows = static_cast<int32_t>(rows);
    v.k = static_cast<int32_t>(k);
    v.layout = WeightLayout::kBf16RowMajor;
    v.weights = w.buffer->slice(w.offset_bytes, uint64_t{rows} * k * 2);
    v.input = x.buffer->slice(x.offset_bytes, uint64_t{k} * 2);
    v.output_bf16 = y.buffer->slice(y.offset_bytes, uint64_t{rows} * 2);
    v.output_flags = kOutputBf16;
    return dispatcher.encode_gemv(batch, v, {w.buffer, nullptr, x.buffer, y.buffer, nullptr}, kF11ControlVariant, err);
}

}  // namespace stbl::metal::compute
