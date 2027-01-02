#include "metal/compute/dense.h"

#include <string>

#include "metal/compute/validate.h"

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

// The auxiliary library is optional for the regular K512 projections.
// Keep the original encoder for an absent or different library or device.
bool use_pairs(const Dispatcher &d, uint32_t rows, uint32_t k) {
    const bool measured = (k == 8192 && (rows == 4 || rows == 256)) ||
                          (k == 2048 && rows == 32) || (k == 256 && rows == 8192);
    return measured && measured_dense(d);
}

// The shapes encode_projection runs as a ProjectionView, which takes weights and input only at
// multiples of 16 bytes. The others run as a GemvRowsView, at multiples of 8.
bool projection_view_shape(uint32_t rows, uint32_t k) {
    return rows % 4 == 0 && k % 512 == 0 && rows <= INT32_MAX && k <= INT32_MAX;
}

// Whether one encode_projection a column may replace the shared read of this view. Those calls
// each check their own column only: they miss an output that overwrites the input of a later
// column, and they reach a range that ends early with the columns before it already encoded.
// So the ranges of all columns are checked here, before the first dispatch.
bool columns_can_split(const GemvRowsView &v, uint32_t columns) {
    ComputeError unused;
    if (!columns || columns > 8 || v.output_f32.buffer || !check_gemv_rows(v, unused)) return false;
    const BufferSlice w = kernel_arg(v.weights, uint64_t{v.rows} * v.k * 2, false).slice;
    const BufferSlice x = kernel_arg(v.input, uint64_t{columns} * v.k * 2, false).slice;
    const BufferSlice y = kernel_arg(v.output_bf16, uint64_t{columns} * v.rows * 2, true).slice;
    // The offsets of column 0 decide for the others: with k a multiple of 32 and an even row
    // count, every column starts at the same alignment.
    const bool view = projection_view_shape(v.rows, v.k);
    return validate_buffer_slice(w, 1, view ? 16 : 8, "weights", unused) &&
           validate_buffer_slice(x, 1, view ? 16 : 8, "input", unused) &&
           validate_buffer_slice(y, 1, view ? 2 : 4, "output", unused) &&
           !slices_overlap(y, w) && !slices_overlap(y, x);
}

bool encode_pairs(const Dispatcher &d, CommandBatch &batch, uint32_t rows, uint32_t k,
                  const DeviceSpan &w, const DeviceSpan &x, const DeviceSpan &y, ComputeError &err) {
    const KernelBuffer args[] = {
        kernel_arg(w, uint64_t{rows} * k * 2, false),
        kernel_arg(x, uint64_t{k} * 2, false),
        kernel_arg(y, uint64_t{rows} * 2, true),
    };
    const GemvRowsParams params{rows, k};
    const uint32_t rows_per_group = k == 256 ? 8 : 4;
    const KernelGrid grid{rows / rows_per_group, 16 * rows_per_group};
    return d.encode_kernel(batch, kDenseLibrary, k == 256 ? "gemv_bf16_pairs_short" : "gemv_bf16_pairs",
                           args, 3, &params, sizeof params, grid, err);
}

}  // namespace

bool measured_dense(const Dispatcher &d) {
    const auto &caps = d.device_caps();
    const auto &settings = d.compiler_settings();
    return caps.name == "Apple M5 Pro" && caps.has_unified_memory && caps.thread_execution_width == 32 &&
           settings.language_version == "MTLLanguageVersion3_2" && settings.math_mode == "MTLMathModeSafe" &&
           settings.math_floating_point_functions == "MTLMathFloatingPointFunctionsPrecise" &&
           !settings.fast_math_enabled && d.library_sha256(kDenseLibrary) == kDensePairsSha256;
}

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
    if (!f32 && use_pairs(dispatcher, view.rows, view.k)) {
        return encode_pairs(dispatcher, batch, view.rows, view.k, view.weights, view.input, view.output_bf16, err);
    }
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

bool encode_gemv_columns(const Dispatcher &d, CommandBatch &batch, const GemvRowsView &v, uint32_t columns,
                         ComputeError &err) {
    if (!check_gemv_rows(v, err)) return false;
    if (!columns || columns > 8 || v.k > UINT32_MAX / columns || v.rows > UINT32_MAX / columns ||
        d.device_caps().thread_execution_width != 32)
        return refuse(err, "columns", "expected 1..8 columns with 32-bit offsets and 32 SIMD lanes");
    if (v.output_f32.buffer) return refuse(err, "output", "column projections write BF16 only");
    const KernelBuffer args[] = {
        kernel_arg(v.weights, uint64_t{v.rows} * v.k * 2, false),
        kernel_arg(v.input, uint64_t{columns} * v.k * 2, false),
        kernel_arg(v.output_bf16, uint64_t{columns} * v.rows * 2, true),
    };
    const uint32_t params[] = {v.rows, v.k, columns};
    return d.encode_kernel(batch, kColumnsLibrary, "gemv_bf16_columns", args, 3, params, sizeof params,
                           {(v.rows + 3) / 4, 128}, err);
}

bool bf16_tiles_take(uint32_t k, uint32_t columns) {
    return k != 0 && ((columns >= 2 && columns <= 8) || columns == kWideColumns) && k % (columns <= 4 ? 32 : 128) == 0;
}

bool encode_bf16_tiles(const Dispatcher &d, CommandBatch &batch, const GemvRowsView &v, uint32_t columns,
                       ComputeError &err) {
    if (!check_gemv_rows(v, err)) return false;
    // The kernels index the inputs and outputs of all columns with 32 bits.
    if (!bf16_tiles_take(v.k, columns) || v.k > UINT32_MAX / columns || v.rows > UINT32_MAX / columns ||
        d.device_caps().thread_execution_width != 32)
        return refuse(err, "columns", "no tile kernel for this k, number of columns or SIMD width");
    if (v.output_f32.buffer) return refuse(err, "output", "column projections write BF16 only");
    const KernelBuffer args[] = {
        kernel_arg(v.weights, uint64_t{v.rows} * v.k * 2, false),
        kernel_arg(v.input, uint64_t{columns} * v.k * 2, false),
        kernel_arg(v.output_bf16, uint64_t{columns} * v.rows * 2, true),
    };
    const uint32_t params[] = {v.rows, v.k};
    const char *kind = columns <= 4 ? "gemv_bf16_lanes_c" : columns <= 8 ? "gemv_bf16_tile8_c" : "gemv_bf16_tile16_c";
    const KernelGrid grid = columns <= 8 ? KernelGrid{(v.rows + 7) / 8, 64} : KernelGrid{(v.rows + 15) / 16, 128};
    return d.encode_kernel(batch, kBf16TilesLibrary, kind + std::to_string(columns), args, 3, params, sizeof params, grid, err);
}

bool encode_projection(const Dispatcher &dispatcher, CommandBatch &batch, uint32_t rows, uint32_t k,
                       const DeviceSpan &w, const DeviceSpan &x, const DeviceSpan &y, ComputeError &err) {
    if (!w.buffer || !x.buffer || !y.buffer) return refuse(err, "buffers", "projection without a buffer");
    if (!projection_view_shape(rows, k)) {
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
    // The auxiliary encoder requires four-byte offsets. Leave two-byte outputs
    // and invalid views to the original encoder, including its error handling.
    if (y.offset_bytes % 4 == 0 && use_pairs(dispatcher, rows, k) && validate_projection_view(v, err)) {
        return encode_pairs(dispatcher, batch, rows, k, w, x, y, err);
    }
    return dispatcher.encode_gemv(batch, v, {w.buffer, nullptr, x.buffer, y.buffer, nullptr}, kF11ControlVariant, err);
}

bool selects_bf16_tiles(const Dispatcher &d, uint32_t rows, uint32_t k, uint32_t columns) {
    if (!bf16_tiles_take(k, columns) || d.library_sha256(kBf16TilesLibrary).empty()) return false;
#ifdef STBL_DECODE_FIXTURE
    // The matrices of a fixture are all below the limit, so its decoder runs the tiles wherever it can.
    (void)rows;
    return true;
#else
    // One threadgroup walks all of k in order, so a matrix with few rows does not fill the GPU, and
    // separate dispatches finish first. The limits split every shape of the model as measured on the
    // M5 Pro (docs/metal/results.md). The one-row matrix would otherwise run the shared read.
    const uint64_t limit = columns > 4 ? 3072 : k > 512 ? 6144 : 8192;
    return rows == 1 || uint64_t{rows} * columns >= limit;
#endif
}

bool splits_projection_columns(const Dispatcher &d, uint32_t rows) { return rows % 2 == 0 && measured_dense(d); }

bool encode_projection_columns(const Dispatcher &d, CommandBatch &batch, const GemvRowsView &v, uint32_t columns,
                               ComputeError &err) {
    if (selects_bf16_tiles(d, v.rows, v.k, columns)) return encode_bf16_tiles(d, batch, v, columns, err);
    if (columns > 8 && columns <= kWideColumns) {
        // Nothing else takes more than eight. The first part must not write what the second one reads.
        GemvRowsView rest = v;
        rest.input.offset_bytes += uint64_t{8} * v.k * 2;
        rest.output_bf16.offset_bytes += uint64_t{8} * v.rows * 2;
        if (slices_overlap(kernel_arg(v.output_bf16, uint64_t{columns} * v.rows * 2, true).slice,
                           kernel_arg(v.input, uint64_t{columns} * v.k * 2, false).slice))
            return refuse(err, "overlap", "the output overlaps the input of a column");
        return encode_projection_columns(d, batch, v, 8, err) && encode_projection_columns(d, batch, rest, columns - 8, err);
    }
    // The shared read runs the views only it can take. It also refuses the invalid ones, so
    // the error and the state of the batch are the same on every device.
    if (!splits_projection_columns(d, v.rows) || !columns_can_split(v, columns))
        return encode_gemv_columns(d, batch, v, columns, err);
    for (uint32_t c = 0; c < columns; ++c) {
        const DeviceSpan x{v.input.buffer, v.input.offset_bytes + uint64_t{c} * v.k * 2};
        const DeviceSpan y{v.output_bf16.buffer, v.output_bf16.offset_bytes + uint64_t{c} * v.rows * 2};
        if (!encode_projection(d, batch, v.rows, v.k, v.weights, x, y, err)) return false;
    }
    return true;
}

}  // namespace stbl::metal::compute
