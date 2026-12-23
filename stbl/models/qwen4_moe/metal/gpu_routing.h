#pragma once

#include "models/qwen4_moe/metal/forward_routes.h"

namespace stbl::models::qwen4_moe::metal {

inline constexpr char kGpuRoutingLibrary[] = "qwen4_gpu_routing";

// Mirrors RoutingParams in kernels_qwen4_routing.metal. Sizes are valid
// only for a supported shape. All buffers start at byte zero.
struct GpuRoutingShape {
    uint32_t columns, experts, k;

    bool valid() const {
        return columns && columns <= kForwardWidth && experts >= 32 && experts <= kMaxRouterExperts &&
               experts % 32 == 0 && k && k <= kMaxRoutedExperts;
    }
    size_t pairs() const { return size_t(columns) * k; }
    size_t logits_bytes() const { return size_t(columns) * experts * sizeof(uint16_t); }
    size_t rows_bytes() const { return 2 * pairs() * sizeof(uint32_t); }
    size_t packet_words() const { return 1 + 3 * pairs(); }
};
static_assert(sizeof(GpuRoutingShape) == 12);
static_assert(kForwardWidth == 8 && kMaxRouterExperts == 1024 && kMaxRoutedExperts == 8);

// Packet words after wait(): count, pairs() first-use IDs (zero padded),
// then (union slot, FP32 weight bits) for each position and rank. If the
// high bit of count is set, the low bits name the first rejected position
// and the rest of the packet is undefined. kGpuRouteUnderflow is also set
// when that position is finite but spans more than kGpuRoutingMinExpArg.
inline constexpr uint32_t kGpuRouteRejected = 0x80000000u;
inline constexpr uint32_t kGpuRouteUnderflow = 0x40000000u;

// The smallest accepted (logit - largest logit) in a position. Metal may
// flush subnormals that select_routes keeps. exp(-80) exceeds 2^-116 and at
// most 1024 scores, none above 1, enter the sum. Every exp, probability and
// weight therefore stays a normal FP32 value, with room for a few ULP of
// device error. Route a rejected window on the CPU.
inline constexpr float kGpuRoutingMinExpArg = -80.0f;

// Experimental only. Prepare the lookup once per device, keep all four buffers
// distinct and discard the batch on failure. Check against select_routes
// before trusting any packet. CPU routing remains authoritative.
bool prepare_routing_exp(const stbl::metal::compute::Dispatcher &dispatcher,
                         stbl::metal::compute::DeviceBuffer &table,
                         stbl::metal::compute::ComputeError &err);

bool encode_gpu_routing(const stbl::metal::compute::Dispatcher &dispatcher,
                        stbl::metal::compute::CommandBatch &batch, GpuRoutingShape shape,
                        const stbl::metal::compute::DeviceBuffer &table,
                        const stbl::metal::compute::DeviceBuffer &logits,
                        const stbl::metal::compute::DeviceBuffer &rows,
                        const stbl::metal::compute::DeviceBuffer &packet,
                        stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
