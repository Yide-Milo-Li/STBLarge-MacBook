#pragma once

#include "models/qwen4_moe/metal/gated_residual_columns.h"
#include "models/qwen4_moe/metal/gdn_columns.h"
#include "models/qwen4_moe/metal/wide_gdn_projection.h"

namespace stbl::models::qwen4_moe::metal {

// Standalone, synchronous experiment for a single layer. The caller owns the
// buffers and must give the run exclusive access to all writable ranges.
struct WideGdnStage {
    using Span = stbl::metal::compute::DeviceSpan;
    Span residual;  // Read-only [positions][streams][hidden] BF16, retained through exit.
    Span entry_norm, exit_norm;
    GatedResidualWeights mix;
    GdnWeights gdn;
    Span state;  // Committed history and FP32 matrix of this layer.
    Span combined, normalized;  // Exit write-back and MLP norm, shaped like residual.
    Span scratch;
    uint64_t budget = 0;  // Maximum scratch bytes, including any requested traces.
};

struct WideGdnCursor {
    uint64_t position = 0, context = 0;
    bool failed = false;
};

struct WideGdnStagePlan {
    // Offsets within a bank. body holds a complete gdn_columns_layout.
    uint64_t norm = 0, norm_trace = 0, mix = 0, x = 0, inj = 0;
    uint64_t body = 0, out = 0, exit_trace = 0, folded_state = 0;
    uint64_t bank_bytes = 0, scratch_bytes = 0;
    uint32_t banks = 0;
    struct Projection {
        uint64_t work = 0, sums = 0, split_bf16 = 0;
        WideGdnPlan plan;
    };
    std::array<Projection, 3> projection{};  // QKV, Z, output. Offsets from scratch.
};

struct WideGdnStageReport {
    WideGdnStagePlan layout;
    stbl::metal::compute::GemvTiming timing;
};

// Tile 0 runs the existing columns control. Tiles 16 and 32 force a wide
// kernel even for short tails. A group contains 1..32 positions.
bool plan_wide_gdn_stage(const ModelShape &s, uint32_t positions, uint32_t tile, bool trace,
                         WideGdnStagePlan &plan, stbl::metal::compute::ComputeError &err);

// No submission on validation or encode failure. After submission, any error
// poisons the cursor. Restore the state and cursor together before resuming.
// The position and report are published only after confirmed completion.
bool run_wide_gdn_stage(const stbl::metal::compute::Dispatcher &d, const ModelShape &s, const WideGdnStage &stage,
                        WideGdnCursor &cursor, uint32_t positions, uint32_t tile, bool trace,
                        WideGdnStageReport &report, stbl::metal::compute::ComputeError &err);

namespace detail {
// Only built for this experiment. QKV and Z already occupy their normal
// column slots. Leave gated there for the subsequent wide output projection.
bool encode_projected_gdn_columns(const stbl::metal::compute::Dispatcher &d, stbl::metal::compute::CommandBatch &batch,
                                  const ModelShape &s, const GdnView &view, uint32_t columns,
                                  stbl::metal::compute::ComputeError &err);
}  // namespace detail

}  // namespace stbl::models::qwen4_moe::metal
