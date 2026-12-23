#pragma once

#include <array>

#include "metal/compute/dense.h"
#include "models/qwen4_moe/metal/forward_routes.h"

namespace stbl::models::qwen4_moe::metal {

inline constexpr char kWideGdnLibrary[] = "qwen4_wide_gdn";
inline constexpr uint32_t kWideGdnPositions = 32;

// Standalone prefill experiment. Each bank holds up to kForwardWidth contiguous
// BF16 vectors. Banks may live in separate allocations with unrelated offsets.
struct WideGdnView {
    using Span = stbl::metal::compute::DeviceSpan;
    uint32_t rows = 0, k = 0;
    Span weights;
    std::array<Span, kWideGdnPositions / kForwardWidth> input{}, output{};
    Span scratch;  // Gathered BF16 input, packed BF16 output, dummy FP32, device-written tile width (uint32).
    Span trace;  // Optional contiguous [positions][rows] FP32, before BF16 rounding.
};

struct WideGdnPlan {
    const char *function = nullptr;
    uint32_t dispatches = 0;
    uint64_t scratch_bytes = 0;
};

// Tile 0 forces one control GEMV per position. Tiles 8, 16 and 32 force
// exactly one GEMM, including when the last bank is short.
bool plan_wide_gdn(uint32_t rows, uint32_t k, uint32_t positions, uint32_t tile, WideGdnPlan &plan,
                   stbl::metal::compute::ComputeError &err);

// Discard the entire batch on failure. Only a successful encode sets encoded.
// Keep all spans alive through completion. No decoder state is read or changed.
bool encode_wide_gdn(const stbl::metal::compute::Dispatcher &d, stbl::metal::compute::CommandBatch &batch,
                     const WideGdnView &view, uint32_t positions, uint32_t tile, WideGdnPlan &encoded,
                     stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
