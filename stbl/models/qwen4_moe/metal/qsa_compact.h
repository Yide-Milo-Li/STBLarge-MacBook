#pragma once

#include "models/qwen4_moe/metal/qsa.h"

namespace stbl::models::qwen4_moe::metal {

// QSA over the selected groups of four positions alone (kernels_qwen4_compact.metal). The cost
// follows index_budget, whatever the number of blocks the selection is scattered over. The output
// is bit for bit that of encode_qsa_attention. supports_compact_qsa (qsa.h) tells where it runs.
//
// The FP32 traces of QsaLayout (trace, sig, closed) are not written. For a comparison the
// workspace keeps the logits, the probabilities, the softmax sums and the output before its gate.

// Byte offsets into the workspace, which holds `columns` positions of a forward.
struct CompactQsaLayout {
    uint64_t counts = 0;   // [columns, at least kForwardWidth] uint32: entries of each column's list
    uint64_t lists = 0;    // [columns][kCompactGroups] uint32: a group, then the mask of its four slots
    uint64_t logits = 0;   // [columns][heads][kCompactGroups][4] FP32
    uint64_t probs = 0;    // the same shape in BF16
    uint64_t rescale = 0;  // [columns][heads][kCompactGroups] FP32
    uint64_t sums = 0;     // [columns][heads] FP32
    uint64_t closed = 0;   // [columns][heads][head_dim] FP32
    uint64_t total_bytes = 0;
};
CompactQsaLayout compact_qsa_layout(const ModelShape &shape, uint32_t columns);

// The attention and the output projection of `columns` positions, 0 for a step, after the front of
// qsa.h or qsa_columns.h: up to kForwardWidth, or kWideWidth for a wide view. `counts` are the entries
// of the block lists in the scratch. Null lets the device select, in the same batch as the front.
//
// The host writes lists into the workspace here, so no earlier submission may still use it. At a
// multiple of 16 bytes it holds compact_qsa_layout(columns).total_bytes. Resident rows only: a
// view of a ring needs kv_position == position.
bool encode_compact_qsa(const stbl::metal::compute::Dispatcher &d, stbl::metal::compute::CommandBatch &batch,
                        const ModelShape &shape, const QsaView &view, uint32_t columns, const uint32_t *counts,
                        const stbl::metal::compute::DeviceSpan &workspace, stbl::metal::compute::ComputeError &err);

// After completion of a batch that selected on the device: writes the block lists
// qsa_write[_column]_blocks would have written and their counts. False with field "scores" when a
// score was not finite. Discard the batch's output then.
bool read_compact_blocks(const ModelShape &shape, const QsaView &view, uint32_t columns,
                         const stbl::metal::compute::DeviceSpan &workspace, uint32_t *counts,
                         stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
