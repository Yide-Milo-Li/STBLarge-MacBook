#pragma once

// Encoders for the additional dense kernels in kernels_dense.metal. The file is
// an auxiliary library (Dispatcher::load_library), loaded under the name kDenseLibrary.

#include <stdint.h>

#include "metal/compute/dispatcher.h"
#include "metal/compute/types.h"

namespace stbl::metal::compute {

inline constexpr char kDenseLibrary[] = "dense";
inline constexpr char kColumnsLibrary[] = "columns";
inline constexpr char kBf16TilesLibrary[] = "bf16_tiles";

// The most columns of encode_projection_columns. Between eight and this only the tile kernel for all of them exists.
inline constexpr uint32_t kWideColumns = 16;

// Only the measured auxiliary source may replace a general projection.
inline constexpr char kDensePairsSha256[] = "ee6cc8f5ae42fb36e13b9783feb2d79be4f312587a5efcaaf25362b07c083493";

// Whether the device, the compiler settings and the dense library are those of the dense
// measurements on the M5 Pro.
bool measured_dense(const Dispatcher &dispatcher);

// A run of bytes in a DeviceBuffer, from offset_bytes on. Its length follows from the shape of
// the call that takes it.
struct DeviceSpan {
    const DeviceBuffer *buffer = nullptr;
    uint64_t offset_bytes = 0;
};

// The argument of Dispatcher::encode_kernel for `bytes` bytes of a span. A span without a
// buffer gives an argument encode_kernel refuses.
KernelBuffer kernel_arg(const DeviceSpan &span, uint64_t bytes, bool write);

// y = B(W x) in the order of gemv_bf16_ref, for any number of rows and k a multiple of 32:
// the shapes ProjectionView refuses (k < 512, rows not a multiple of 4).
struct GemvRowsView {
    uint32_t rows = 0;
    uint32_t k = 0;
    DeviceSpan weights;      // rows * k BF16 words, row-major, at a multiple of 8 bytes
    DeviceSpan input;        // k BF16 words, at a multiple of 8 bytes
    DeviceSpan output_bf16;  // rows BF16 words
    DeviceSpan output_f32;   // rows FP32 sums before the rounding; without a buffer: not written
};

// Refuses a shape or an offset the kernel cannot run ("shape", "weights", "input"), without
// touching the batch.
bool check_gemv_rows(const GemvRowsView &view, ComputeError &err);

// One dispatch. After a false return the batch must not be committed.
bool encode_gemv_rows(const Dispatcher &dispatcher, CommandBatch &batch, const GemvRowsView &view, ComputeError &err);

// Each column is one contiguous vector. A restricted head uses a prefix of the weight rows.
// One dispatch reads each weight once for every column.
bool encode_gemv_columns(const Dispatcher &dispatcher, CommandBatch &batch, const GemvRowsView &view, uint32_t columns,
                         ComputeError &err);

// The arguments and bits of encode_gemv_columns with the kernels of kernels_bf16_tiles.metal,
// loaded under kBf16TilesLibrary. One dispatch reads each weight once. bf16_tiles_take: 2 to 4
// columns with k a multiple of 32, 5 to 8 and kWideColumns with k a multiple of 128. Refuses other
// sizes with field "columns".
bool bf16_tiles_take(uint32_t k, uint32_t columns);
bool encode_bf16_tiles(const Dispatcher &dispatcher, CommandBatch &batch, const GemvRowsView &view, uint32_t columns,
                       ComputeError &err);

// y = B(W x) in the order of gemv_bf16_ref. Selected M5 Pro shapes use 16 lanes per row.
// The fallback is gemv_bf16_k_view for rows divisible by 4 and k divisible by 512,
// and gemv_bf16_rows for the other shapes.
// weights is rows * k words, input k words, output_bf16 rows words.
bool encode_projection(const Dispatcher &dispatcher, CommandBatch &batch, uint32_t rows, uint32_t k,
                       const DeviceSpan &weights, const DeviceSpan &input, const DeviceSpan &output_bf16,
                       ComputeError &err);

// The arguments and bits of encode_gemv_columns, with the kernels measured fastest.
//
// With the tile library loaded, selects_bf16_tiles gives the large matrices to encode_bf16_tiles.
//
// The others run as one encode_projection a column on the measured M5 Pro configuration, where
// that beats the shared read of encode_gemv_columns for every matrix of the model. The columns do
// not depend on one another, so the concurrent encoder overlaps them. Outputs with an odd row
// count keep the shared read, since a column could start at a two-byte offset. So does a view
// whose weights or input are at a multiple of 8 but not of 16 bytes, in the shapes where
// encode_projection needs 16. splits_projection_columns answers for the device and the row
// count, not for the offsets.
//
// The ranges of all columns are checked before the first dispatch: the output may not overlap
// the weights or the input of any column.
//
// More than eight columns run as eight and the rest, unless the tiles take all of them at once.
bool selects_bf16_tiles(const Dispatcher &dispatcher, uint32_t rows, uint32_t k, uint32_t columns);
bool splits_projection_columns(const Dispatcher &dispatcher, uint32_t rows);
bool encode_projection_columns(const Dispatcher &dispatcher, CommandBatch &batch, const GemvRowsView &view,
                               uint32_t columns, ComputeError &err);

}  // namespace stbl::metal::compute
