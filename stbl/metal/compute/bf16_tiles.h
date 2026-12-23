#pragma once

// Encoder for the candidate kernels in kernels_bf16_tiles.metal, an auxiliary library loaded
// under kBf16TilesLibrary. The engine library does not contain this code.

#include "metal/compute/dense.h"

namespace stbl::metal::compute {

inline constexpr char kBf16TilesLibrary[] = "bf16_tiles";

enum class Bf16TileKind {
    kLanes,    // 2 to 4 columns, straight from the device buffers
    kTile8,    // 2 to 8 columns by 8 rows, staged in threadgroup memory
    kTile8x2,  // the same with two banks and half the barriers
    kTile16,   // 16 rows a threadgroup
    kTile16x2,
};

inline constexpr Bf16TileKind kBf16TileKinds[] = {Bf16TileKind::kLanes, Bf16TileKind::kTile8, Bf16TileKind::kTile8x2,
                                                  Bf16TileKind::kTile16, Bf16TileKind::kTile16x2};

const char *bf16_tile_name(Bf16TileKind kind);

// Whether a kind has a kernel for this many columns and this k. Tiles need k a multiple of 128.
bool bf16_tiles_take(Bf16TileKind kind, uint32_t k, uint32_t columns);

// The arguments and bits of encode_gemv_columns, in one dispatch. Refuses what bf16_tiles_take
// refuses with field "columns". After a false return the batch must not be committed.
bool encode_bf16_tiles(const Dispatcher &dispatcher, CommandBatch &batch, Bf16TileKind kind, const GemvRowsView &view,
                       uint32_t columns, ComputeError &err);

}  // namespace stbl::metal::compute
