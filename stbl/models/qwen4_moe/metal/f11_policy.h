#pragma once

#include "models/qwen4_moe/metal/moe_sublayer.h"

namespace stbl::models::qwen4_moe::metal {

// The fast variants are measured on one dispatcher profile. Choose once per dispatcher and bind after
// setting the request shape. Rebinding always replaces both variants, even on rollback.
// BF16 slots ignore these fields. The planner still validates every request as usual.
class F11Policy {
public:
    static F11Policy scalar() { return F11Policy(false); }

    static F11Policy selected(const stbl::metal::compute::Dispatcher &device) {
        return selected(device.device_caps(), device.compiler_settings());
    }

    static F11Policy selected(const stbl::metal::compute::DeviceCapabilities &caps,
                              const stbl::metal::compute::CompilerSettings &settings) {
        return F11Policy(caps.name == "Apple M5 Pro" && caps.has_unified_memory &&
                         caps.thread_execution_width == 32 && caps.max_total_threads_per_threadgroup == 1024 &&
                         caps.max_threadgroup_memory_bytes == 32768 && caps.max_buffer_length_bytes == 30150672384ULL &&
                         settings.language_version == "MTLLanguageVersion3_2" && settings.math_mode == "MTLMathModeSafe" &&
                         settings.math_floating_point_functions == "MTLMathFloatingPointFunctionsPrecise" &&
                         !settings.fast_math_enabled &&
                         settings.kernel_sha256 == "a39085a683af6e32cfcad92c3a97440f532baba84a9a34a97eab7a11ea3cc282");
    }

    // The four-value decoder is measured on this device. The shape still decides in bind.
    bool qualified() const { return qualified_; }

    void bind(RoutedExpertsRequest &req) const {
        apply(req, matches(req.shape));
    }

    void bind(MoeSublayerRequest &req) const {
        apply(req, matches(req.shape.routed) && req.shape.shared_inter == kQwen4MoeSublayerShape.shared_inter);
    }

private:
    bool qualified_;
    explicit F11Policy(bool qualified) : qualified_(qualified) {}

    bool matches(const RoutedShape &s) const {
        return qualified_ && s.hidden == kQwen4RoutedShape.hidden && s.inter == kQwen4RoutedShape.inter &&
               s.num_experts == kQwen4RoutedShape.num_experts && s.top_k == kQwen4RoutedShape.top_k;
    }

    template <typename Request>
    static void apply(Request &req, bool gd) {
        using namespace stbl::metal::compute;
        req.gate_up_variant = gd ? F11GemvVariant{F11DecodeKind::kDec4Words, 0} : kF11ControlVariant;
        req.down_variant = gd ? F11GemvVariant{F11DecodeKind::kDec4Bytes, 0} : kF11ControlVariant;
    }
};

}  // namespace stbl::models::qwen4_moe::metal
