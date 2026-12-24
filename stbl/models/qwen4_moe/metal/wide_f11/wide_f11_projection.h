#pragma once

#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/routed_experts.h"

namespace stbl::models::qwen4_moe::metal {

inline constexpr char kWideF11Library[] = "qwen4_wide_f11";
inline constexpr char kWideF11Function[] = "qw_wide_f11";
inline constexpr uint32_t kWideF11Jobs = 64;

// The offsets in Params are absolute byte offsets in the work buffers.
// One group covers at most the 64 jobs of a prefill submission. The caller
// holds the slot lease and all allocations through completion, as for GEMV.
struct WideF11Plan {
    struct Params {
        uint64_t exception_base_sub;
        uint32_t rows, k, count, flags;
        struct Column { uint64_t input, bf16, f32; } offsets[kWideF11Jobs];
    } params{};
    static_assert(sizeof(Params) == 1560);
    stbl::metal::compute::SliceUse uses[3 + 3 * kWideF11Jobs]{};
    size_t used = 0;
    stbl::metal::compute::KernelGrid grid{};
};

// A zero grid selects the existing 1..8 kernels. The wide grid writes its
// actual column capacity to the caller's disjoint selection word.
bool plan_wide_f11(const stbl::metal::compute::Dispatcher &dispatcher,
                   const stbl::metal::compute::ProjectionView *jobs, uint32_t count, bool wide,
                   stbl::metal::compute::KernelBuffer selected, WideF11Plan &plan,
                   stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
