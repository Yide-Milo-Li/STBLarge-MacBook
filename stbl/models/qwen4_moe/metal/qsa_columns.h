#pragma once

#include "models/qwen4_moe/metal/qsa.h"

namespace stbl::models::qwen4_moe::metal {

// Space for eight columns, kWideWidth with `wide`, and the indexer's pending rows. The state still uses
// qsa_state_layout. The attention dispatches share one set of FP32 traces.
bool qsa_columns_layout(const ModelShape &shape, uint64_t context, QsaLayout &out,
                        stbl::metal::compute::ComputeError &err, bool tiered = false, bool wide = false);

// x and out contain contiguous vectors starting at view.position. The host reads the
// committed partial group and writes rotary rows, so the ring and scratch must be idle.
// Keep each layer's scratch until fold or discard. With QsaView::wide this encoder, encode_compact_qsa
// and the fold take up to kWideWidth columns. The attention by block below refuses such a view where the
// device selects. kCacheOnly leaves out the queries and the scores. No attention may follow it.
// kExtendAnchor is refused: it takes single positions.
bool encode_qsa_front_columns(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                              const ModelShape &shape, const QsaView &view, uint32_t columns,
                              stbl::metal::compute::ComputeError &err, QsaFront mode = QsaFront::kFull);

// Wait for the front batch first when the last column needs index selection.
bool qsa_write_column_blocks(const ModelShape &shape, const QsaView &view, uint32_t columns,
                             uint32_t *entries, stbl::metal::compute::ComputeError &err);

bool encode_qsa_attention_columns(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                                  const ModelShape &shape, const QsaView &view, uint32_t columns,
                                  const uint32_t *counts, stbl::metal::compute::ComputeError &err);

// Zero keeps the original path. An unspilled ring can also use resident
// attention while every physical K/V row still has its absolute index.
// columns == 0 denotes a step. The list and counts come from qsa_write[_column]_blocks.
uint64_t resident_qsa_bytes(const ModelShape &shape, const QsaView &view, uint32_t columns, const uint32_t *counts);
bool encode_resident_qsa(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                         const ModelShape &shape, const QsaView &view, uint32_t columns, const uint32_t *counts,
                         stbl::metal::compute::DeviceSpan workspace, stbl::metal::compute::ComputeError &err);

// Room for one position's block partials, trace and gate in the workspace below.
uint64_t parallel_qsa_column_bytes(const ModelShape &shape, uint32_t max_entries);

// The same attention through encode_parallel_qsa's kernels, with the selection
// in this batch. Every position must satisfy parallel_qsa_position. The
// workspace holds parallel_qsa_column_bytes(max_entries of view.context) per
// position. After completion each part starts with that position's uint32_t
// entry count, where zero signals a non-finite score. Discard the batch then.
bool encode_parallel_qsa_columns(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                                 const ModelShape &shape, const QsaView &view, uint32_t columns,
                                 const stbl::metal::compute::DeviceSpan &workspace, stbl::metal::compute::ComputeError &err);

// After completion, before the next forward, step or save, with the original start
// position and 0 <= keep <= columns. Only the indexer's ring needs a copy.
void fold_qsa_columns(const ModelShape &shape, const QsaView &view, uint32_t keep);

}  // namespace stbl::models::qwen4_moe::metal
