#pragma once

#include "models/qwen4_moe/metal/qsa.h"

namespace stbl::models::qwen4_moe::metal {

// Space for eight columns and the indexer's pending rows. The state still uses
// qsa_state_layout. The attention dispatches share one set of FP32 traces.
bool qsa_columns_layout(const ModelShape &shape, uint64_t context, QsaLayout &out,
                        stbl::metal::compute::ComputeError &err);

// x and out contain contiguous vectors starting at view.position. The host reads the
// committed partial group and writes rotary rows, so the ring and scratch must be idle.
// Keep each layer's scratch until fold or discard.
bool encode_qsa_front_columns(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                              const ModelShape &shape, const QsaView &view, uint32_t columns,
                              stbl::metal::compute::ComputeError &err);

// Wait for the front batch first when the last column needs index selection.
bool qsa_write_column_blocks(const ModelShape &shape, const QsaView &view, uint32_t columns,
                             uint32_t *entries, stbl::metal::compute::ComputeError &err);

bool encode_qsa_attention_columns(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                                  const ModelShape &shape, const QsaView &view, uint32_t columns,
                                  const uint32_t *counts, stbl::metal::compute::ComputeError &err);

// After completion, before the next forward, step or save, with the original start
// position and 0 <= keep <= columns. Only the indexer's ring needs a copy.
void fold_qsa_columns(const ModelShape &shape, const QsaView &view, uint32_t keep);

}  // namespace stbl::models::qwen4_moe::metal
