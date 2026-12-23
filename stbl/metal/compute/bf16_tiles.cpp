#include "metal/compute/bf16_tiles.h"

#include <string>

namespace stbl::metal::compute {

const char *bf16_tile_name(Bf16TileKind kind) {
    switch (kind) {
        case Bf16TileKind::kLanes: return "lanes";
        case Bf16TileKind::kTile8: return "tile8";
        case Bf16TileKind::kTile8x2: return "tile8x2";
        case Bf16TileKind::kTile16: return "tile16";
        case Bf16TileKind::kTile16x2: return "tile16x2";
    }
    return "";
}

bool bf16_tiles_take(Bf16TileKind kind, uint32_t k, uint32_t columns) {
    const bool lanes = kind == Bf16TileKind::kLanes;
    return columns >= 2 && columns <= (lanes ? 4u : 8u) && k != 0 && k % (lanes ? 32u : 128u) == 0;
}

bool encode_bf16_tiles(const Dispatcher &d, CommandBatch &batch, Bf16TileKind kind, const GemvRowsView &v,
                       uint32_t columns, ComputeError &err) {
    if (!check_gemv_rows(v, err)) return false;
    // The kernels index the output of all columns with 32 bits.
    if (!bf16_tiles_take(kind, v.k, columns) || v.rows > UINT32_MAX / columns ||
        d.device_caps().thread_execution_width != 32) {
        err = {"columns", "no tile kernel for this k, number of columns or SIMD width"};
        return false;
    }
    if (v.output_f32.buffer) {
        err = {"output", "tile kernels write BF16 only"};
        return false;
    }
    const KernelBuffer args[] = {
        kernel_arg(v.weights, uint64_t{v.rows} * v.k * 2, false),
        kernel_arg(v.input, uint64_t{columns} * v.k * 2, false),
        kernel_arg(v.output_bf16, uint64_t{columns} * v.rows * 2, true),
    };
    const uint32_t params[] = {v.rows, v.k};
    // One SIMD group computes four rows.
    const uint32_t rows = kind == Bf16TileKind::kTile16 || kind == Bf16TileKind::kTile16x2 ? 16 : 8;
    const std::string kernel = std::string("gemv_bf16_") + bf16_tile_name(kind) + "_c" + std::to_string(columns);
    return d.encode_kernel(batch, kBf16TilesLibrary, kernel, args, 3, params, sizeof params,
                           {(v.rows + rows - 1) / rows, rows * 8}, err);
}

}  // namespace stbl::metal::compute
