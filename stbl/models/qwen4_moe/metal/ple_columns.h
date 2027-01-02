#pragma once

#include "models/qwen4_moe/metal/ple.h"

namespace stbl::models::qwen4_moe::metal {

// Space for eight columns and a private extension of the committed PLE ring.
bool ple_columns_layout(const ModelShape &shape, PleLayout &out, stbl::metal::compute::ComputeError &err);

// The host copies the nine rows before view.position from the idle single-step ring to `history`.
void unroll_ple_ring(const ModelShape &shape, const PleView &view, const stbl::metal::compute::DeviceSpan &history);

// x, rows and out contain contiguous vectors starting at view.position. Without view.history the host
// unrolls the ring into the scratch here. Keep this layer's scratch and history until fold or discard.
bool encode_ple_columns(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                        const ModelShape &shape, const PleView &view, uint32_t columns,
                        stbl::metal::compute::ComputeError &err);

// After completion, before the next forward, step or save, with the original start
// position and 0 <= keep <= columns.
void fold_ple_columns(const ModelShape &shape, const PleView &view, uint32_t keep);

}  // namespace stbl::models::qwen4_moe::metal
