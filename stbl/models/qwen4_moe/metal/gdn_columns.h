#pragma once

#include "models/qwen4_moe/metal/gdn.h"

namespace stbl::models::qwen4_moe::metal {

inline constexpr char kQwen4GdnColumnsLibrary[] = "qwen4_gdn_columns";

// Each GdnLayout vector holds eight contiguous positions, kWideWidth with `wide`. total_bytes
// includes the pending FP32 deltas. The committed state still uses gdn_state_layout().
bool gdn_columns_layout(const ModelShape &shape, GdnLayout &out, stbl::metal::compute::ComputeError &err, bool wide = false);

// Up to eight positions from view.position on, or kWideWidth with GdnView::wide: five dispatches and
// five projections, each of one or more dispatches (encode_projection_columns). x and out are
// [columns][hidden] BF16. Writes only out and scratch. Keep this layer's scratch intact until fold or
// discard. As for encode_gdn, discard the batch on failure.
bool encode_gdn_columns(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                        const ModelShape &shape, const GdnView &view, uint32_t columns,
                        stbl::metal::compute::ComputeError &err);

// Commit exactly once before another forward, step or save. Pass the original
// start position, state and scratch, and the same `wide`. The caller tracks the pending width and
// supplies 1 <= keep <= width. To discard all positions, skip the fold.
bool encode_gdn_fold(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                     const ModelShape &shape, const GdnView &view, uint32_t keep,
                     stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
