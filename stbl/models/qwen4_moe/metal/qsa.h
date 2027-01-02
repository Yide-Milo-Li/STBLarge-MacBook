#pragma once

// A QSA layer's attention body on the device, one position at a time: the projections, the
// normed and rotated queries and keys, the key and value caches, the indexer with its pooled
// keys and scores, the block-wise attention over the selected positions and the output
// projection, in the operation order of reference/dense_ref.h.
//
// A position is encoded in two parts. encode_qsa_front leaves everything the selection needs.
// qsa_write_blocks then lists the positions to attend to, and encode_qsa_attention runs the
// attention over them. Up to index_budget / index_ratio complete groups every position is
// attended to and both parts fit one batch. Past that (qsa_selects) the list depends on the
// scores the front part computes. The host selector waits for this batch to complete.
// On the measured device encode_parallel_qsa can consume the scores in the same batch.
//
// Vectors are BF16 words in device buffers unless a comment says FP32. After an encoder
// returns false the batch must not be committed.

#include <stdint.h>

#include <vector>

#include "metal/compute/dense.h"
#include "metal/compute/dispatcher.h"
#include "models/qwen4_moe/metal/model_shape.h"

namespace stbl::models::qwen4_moe::metal {

constexpr uint32_t kQsaKeyBlock = 128;    // cache positions of one attention block
constexpr uint32_t kQsaBlockWords = 5;    // of a block list entry: the block, then a 128-bit mask
constexpr uint32_t kQsaTraceValues = 1 + kQsaKeyBlock;  // FP32 values the attention traces per head and entry

// False with field "shape" for sizes the kernels cannot run: head sizes that are multiples of
// 32 up to 1024, query heads a multiple of the key heads, groups of four positions, an even
// rotary size within both head sizes.
bool check_qsa_shape(const ModelShape &shape, stbl::metal::compute::ComputeError &err);

// Row `position` of the rotary table: the cosines, then the sines (rotary_dim words), each the
// exact value of the FP32 angle rounded to FP32 and then to BF16, as rope_row of the reference.
void qsa_rope_row(const ModelShape &shape, uint64_t position, uint16_t *cos_sin);

// True when this position has more complete groups than the budget keeps.
bool qsa_selects(const ModelShape &shape, uint64_t position);

// The positions this one attends to, as one flag a position up to `position`. `scores` holds
// one value a complete group and is read only when qsa_selects: the index_budget / index_ratio
// groups with the highest scores are kept, equal scores to the lower group, and the positions
// after the last complete group.
void qsa_select(const ModelShape &shape, uint64_t position, const float *scores, std::vector<uint8_t> &selected);

// A layer's tensors as the checkpoint stores them.
struct QsaWeights {
    stbl::metal::compute::DeviceSpan q;             // q_proj [2 * heads * head_dim][hidden]
    stbl::metal::compute::DeviceSpan k;             // k_proj [kv_heads * head_dim][hidden]
    stbl::metal::compute::DeviceSpan v;             // v_proj [kv_heads * head_dim][hidden]
    stbl::metal::compute::DeviceSpan o;             // o_proj [hidden][heads * head_dim]
    stbl::metal::compute::DeviceSpan index_qk;      // indexer.index_qk_proj [(index_heads + 1) * index_dim][hidden]
    stbl::metal::compute::DeviceSpan q_norm;        // q_norm [head_dim]
    stbl::metal::compute::DeviceSpan k_norm;        // k_norm [head_dim]
    stbl::metal::compute::DeviceSpan index_q_norm;  // indexer.q_layernorm [index_dim]
    stbl::metal::compute::DeviceSpan index_k_norm;  // indexer.k_layernorm [index_dim]
};

// What a layer keeps for a sequence of up to `context` positions, as byte offsets into its
// state span.
struct QsaStateLayout {
    uint64_t keys = 0;    // [context][kv_heads][head_dim]
    uint64_t values = 0;  // [context][kv_heads][head_dim]
    uint64_t ring = 0;    // [4][(index_heads + 1) * index_dim]: the index projection of position p in slot p % 4
    uint64_t pooled = 0;  // [context / 4][index_dim]
    uint64_t total_bytes = 0;
};

// Where a step keeps its vectors, as byte offsets into its scratch span. Every offset is a
// multiple of 16.
struct QsaLayout {
    uint64_t qraw = 0;     // [heads][2 * head_dim]: per head the raw query, then the gate
    uint64_t kraw = 0;     // [kv_heads][head_dim]
    uint64_t q = 0;        // [heads][head_dim]
    uint64_t iq = 0;       // [index_heads][index_dim]
    uint64_t mean = 0;     // [index_dim]: of a completed group's raw keys
    uint64_t rope = 0;     // two rows of rotary_dim words at a stride of rope_stride bytes: this position, its group's first
    uint64_t rope_stride = 0;
    uint64_t inv_rms = 0;  // FP32: heads, then kv_heads, then index_heads, then one for the pooled key
    uint64_t scores = 0;   // [context / 4] FP32
    uint64_t blocks = 0;   // [max_entries][kQsaBlockWords] uint32
    uint64_t o = 0;        // [heads][head_dim]: what the output projection reads
    uint64_t trace = 0;    // [heads][entries][kQsaTraceValues] FP32
    uint64_t sig = 0;      // [heads][head_dim] FP32: the gate before its rounding
    uint64_t closed = 0;   // [heads][1 + head_dim] FP32: the softmax sum, then the output before its rounding
    uint64_t total_bytes = 0;
    uint32_t max_entries = 0;  // capacity of the block list and the trace
};

// Both false for a shape check_qsa_shape refuses and for a context that is zero or too large
// for 32-bit positions ("context").
bool qsa_state_layout(const ModelShape &shape, uint64_t context, QsaStateLayout &out,
                      stbl::metal::compute::ComputeError &err, uint64_t kv_rows = 0);
bool qsa_layout(const ModelShape &shape, uint64_t context, QsaLayout &out,
                stbl::metal::compute::ComputeError &err, bool tiered = false);

struct QsaView {
    QsaWeights weights;
    stbl::metal::compute::DeviceSpan x;        // [hidden], the layer's input from the gated-residual mix
    stbl::metal::compute::DeviceSpan state;    // qsa_state_layout().total_bytes
    stbl::metal::compute::DeviceSpan scratch;  // qsa_layout().total_bytes, at a multiple of 16 bytes
    stbl::metal::compute::DeviceSpan out;      // out: [hidden]
    uint64_t position = 0;                     // of this token in its sequence
    uint64_t context = 0;                      // the positions the state and the scratch were laid out for
    // Only K/V row addresses wrap. RoPE, masks and pooled indices always use position.
    // The resident attention needs kv_position == position. A wrapped ring takes KvAttention.
    uint64_t kv_rows = 0;
    uint64_t kv_position = 0;
    bool wide = false;  // qsa_columns.h: scratch has room for kWideWidth positions
    uint64_t write_row() const { return kv_rows ? kv_position : position; }
};

// A flush needs only K, V and the indexer's key history. Steps extending
// an MTP anchor use its selection and never touch that history.
enum class QsaFront { kFull, kCacheOnly, kExtendAnchor };

// Writes the rotary rows into the scratch on the host, then encodes the four projections, the
// three norms with their rotation, the pooled key when this position completes a group (two
// more dispatches) and the scores when qsa_selects (one more). No submission in flight may
// use the scratch.
bool encode_qsa_front(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                      const ModelShape &shape, const QsaView &view, stbl::metal::compute::ComputeError &err,
                      QsaFront mode = QsaFront::kFull);

// Writes the block list for this position into the scratch on the host and returns its number
// of entries. When qsa_selects it reads the scores, so the batch with encode_qsa_front must
// have completed; otherwise it may run before that batch is committed.
bool qsa_write_blocks(const ModelShape &shape, const QsaView &view, uint32_t &entries, stbl::metal::compute::ComputeError &err);

// The attention over the listed blocks and the output projection: two dispatches.
bool encode_qsa_attention(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                          const ModelShape &shape, const QsaView &view, uint32_t entries,
                          stbl::metal::compute::ComputeError &err);

// One layer at a time can use this space, sized by the context and capped
// at 256 blocks. The host path remains available at every position.
constexpr uint32_t kParallelQsaBlocks = 256;
// The path works block by block, so it starts once two whole blocks precede the position. That limit
// was chosen, not measured: the shortest attention timed on the M5 Pro had 16 blocks.
constexpr uint32_t kFirstParallelQsaPosition = 2 * kQsaKeyBlock;
constexpr bool parallel_qsa_position(uint64_t position) {
    return position >= kFirstParallelQsaPosition && position < uint64_t{kParallelQsaBlocks} * kQsaKeyBlock;
}
bool supports_parallel_qsa(const stbl::metal::compute::Dispatcher &d, const ModelShape &shape);
uint64_t parallel_qsa_bytes(uint32_t max_entries);

// After encode_qsa_front, encode selection if needed, attention by block
// and the output projection. No earlier submission may use the workspace.
// Its first uint32_t holds the compact entry count after completion.
// A zero count signals a non-finite indexer score. Discard the batch's output.
bool encode_parallel_qsa(const stbl::metal::compute::Dispatcher &d, stbl::metal::compute::CommandBatch &batch,
                         const ModelShape &shape, const QsaView &view, const stbl::metal::compute::DeviceSpan &workspace,
                         stbl::metal::compute::ComputeError &err);

// Loaded unless STBL_METAL_COMPACT_QSA is off. The index scores use it wherever it is loaded.
inline constexpr char kCompactLibrary[] = "qwen4_compact";
// A query's selected groups, its partial last group and two more that seven draft extensions can
// open, rounded up to a multiple of 16 bytes.
constexpr uint32_t kCompactGroups = 516;
// Whether qsa_compact.h runs here: the library is loaded and the lists hold the index budget.
bool supports_compact_qsa(const stbl::metal::compute::Dispatcher &d, const ModelShape &shape);

// The scores of every complete group for 1 to 8 positions from `first` on. iq and scores are the
// first column's, and `stride` bytes separate the scores of two columns. Only positions that
// qsa_selects get scores. Needs kCompactLibrary.
bool encode_compact_scores(const stbl::metal::compute::Dispatcher &d, stbl::metal::compute::CommandBatch &batch,
                           const ModelShape &shape, uint64_t first, uint32_t columns,
                           const stbl::metal::compute::DeviceSpan &iq, const stbl::metal::compute::DeviceSpan &pooled,
                           const stbl::metal::compute::DeviceSpan &scores, uint64_t stride,
                           stbl::metal::compute::ComputeError &err);

// Where one position's parallel attention keeps its vectors. The fields match
// QsaLayout, and workspace holds parallel_qsa_bytes of its own.
struct ParallelQsaSpans {
    stbl::metal::compute::DeviceSpan q, qraw, scores, blocks, trace, o, sig, closed, workspace;
    // A host-selected column owns only the count at workspace. Its partials
    // start after all counts so no GPU write can clobber a later column.
    uint32_t host_entries = 0;
    stbl::metal::compute::DeviceSpan host_maxima{};
};

// Each stage reads what the one before it wrote. Encoding a stage for every
// position before the next one lets the positions share its barrier.
enum class ParallelQsaStage { kSelect, kLogits, kProducts, kReduce };
inline constexpr ParallelQsaStage kParallelQsaStages[] = {ParallelQsaStage::kSelect, ParallelQsaStage::kLogits,
                                                          ParallelQsaStage::kProducts, ParallelQsaStage::kReduce};

// One stage at view.position, without the output projection. The caller has
// checked the device, position and spans. Where the position does not select,
// kSelect encodes nothing: the caller writes the block list and its count.
bool encode_parallel_qsa_stage(const stbl::metal::compute::Dispatcher &d, stbl::metal::compute::CommandBatch &batch,
                               const ModelShape &shape, const QsaView &view, const ParallelQsaSpans &spans,
                               ParallelQsaStage stage, stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
