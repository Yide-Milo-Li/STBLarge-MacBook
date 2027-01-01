#include "models/qwen4_moe/metal/routed_experts.h"

#include <string>

namespace stbl::models::qwen4_moe::metal {

namespace {

using namespace stbl::metal::compute;

bool set_err(ComputeError &err, const char *field, const std::string &msg) {
    err.field = field ? field : "";
    err.message = msg;
    return false;
}

// The dispatcher makes the same check per dispatch. Making it for the whole request first
// keeps a wrong buffer from being noticed only after earlier dispatches were encoded.
bool buffer_matches(const DeviceBuffer *buf, const BufferSlice &slice, const char *field, ComputeError &err) {
    if (!buf || !buf->valid()) {
        return set_err(err, field, "null or invalid DeviceBuffer");
    }
    if (buf->id() != slice.buffer_id || buf->bytes() != slice.buffer_bytes) {
        return set_err(err, field, "DeviceBuffer identity or size does not match its BufferSlice");
    }
    return true;
}

bool projection_buffers_match(const ReadyProjection &p, ComputeError &err) {
    if (!buffer_matches(p.weights, p.weights_slice, "slots", err)) {
        return false;
    }
    return p.layout != WeightLayout::kF11K || buffer_matches(p.exceptions, p.exceptions_slice, "slots", err);
}

bool refuse_dispatch(ComputeError &err, const std::string &what) {
    err.message = what + ": " + err.message;
    return false;
}

}  // namespace

bool encode_routed_swiglu(const Dispatcher &dispatcher, CommandBatch &batch, const RoutedExpertsPlan &plan,
                          const DeviceBuffer *scratch, const DeviceBuffer *f32_out, ComputeError &err) {
    for (uint32_t first = 0; first < kMaxRoutedExperts; ++first) {
        uint32_t end = first;
        while (end < kMaxRoutedExperts && plan.projects(end)) ++end;
        if (end == first) continue;
        if (!dispatcher.encode_swiglu(batch, swiglu_ranks(plan.swiglu, first, end - first), {scratch, scratch, f32_out, f32_out}, err))
            return refuse_dispatch(err, "SwiGLU");
        first = end;
    }
    return true;
}

bool encode_routed_experts(const Dispatcher &dispatcher,
                           CommandBatch &batch,
                           const RoutedExpertsRequest &req,
                           RoutedExpertsPlan &plan,
                           ComputeError &err) {
    if (!plan_routed_experts(req, plan, err)) {
        return false;
    }
    if (!buffer_matches(req.input, req.input_slice, "input", err) ||
        !buffer_matches(req.scratch, req.scratch_slice, "scratch", err) ||
        !buffer_matches(req.output, req.output_slice, "output", err)) {
        return false;
    }
    const uint32_t top_k = req.shape.top_k;
    bool any_gate_up_f11 = false;
    bool any_down_f11 = false;
    for (uint32_t t = 0; t < top_k; ++t) {
        if (!plan.projects(t)) continue;
        const ReadyExpertSlot &slot = req.slots[plan.slot_index[t]];
        if (!projection_buffers_match(slot.gate_up, err) || !projection_buffers_match(slot.down, err)) {
            return refuse_dispatch(err, "expert " + std::to_string(slot.expert_id));
        }
        any_gate_up_f11 = any_gate_up_f11 || slot.gate_up.layout == WeightLayout::kF11K;
        any_down_f11 = any_down_f11 || slot.down.layout == WeightLayout::kF11K;
    }
    if (any_gate_up_f11 && !f11_gemv_variant_supported(req.gate_up_variant)) {
        return set_err(err, "f11_variant",
                       "unsupported gate_up F11 GEMV variant: " + f11_gemv_variant_name(req.gate_up_variant));
    }
    if (any_down_f11 && !f11_gemv_variant_supported(req.down_variant)) {
        return set_err(err, "f11_variant",
                       "unsupported down F11 GEMV variant: " + f11_gemv_variant_name(req.down_variant));
    }

    const bool trace_f32 = (req.trace_flags & kRoutedTraceF32) != 0;
    const bool trace_terms = (req.trace_flags & kRoutedTraceTerms) != 0;
    const DeviceBuffer *f32_out = trace_f32 ? req.scratch : nullptr;

    for (uint32_t t = 0; t < top_k; ++t) {
        if (!plan.projects(t)) continue;
        const ReadyExpertSlot &slot = req.slots[plan.slot_index[t]];
        const ProjectionBuffers bufs{slot.gate_up.weights, slot.gate_up.exceptions, req.input, req.scratch, f32_out};
        if (!dispatcher.encode_gemv(batch, plan.gate_up[t], bufs, req.gate_up_variant, err)) {
            return refuse_dispatch(err, "rank " + std::to_string(t) + " gate_up");
        }
    }
    if (!encode_routed_swiglu(dispatcher, batch, plan, req.scratch, f32_out, err)) return false;
    for (uint32_t t = 0; t < top_k; ++t) {
        if (!plan.projects(t)) continue;
        const ReadyExpertSlot &slot = req.slots[plan.slot_index[t]];
        const ProjectionBuffers bufs{slot.down.weights, slot.down.exceptions, req.scratch, req.scratch, f32_out};
        if (!dispatcher.encode_gemv(batch, plan.down[t], bufs, req.down_variant, err)) {
            return refuse_dispatch(err, "rank " + std::to_string(t) + " down");
        }
    }
    if (!req.sum) return true;
    const WeightedSumBuffers sum_bufs{req.scratch, req.output, f32_out, trace_terms ? req.scratch : nullptr};
    if (!dispatcher.encode_weighted_sum(batch, plan.sum, sum_bufs, err)) {
        return refuse_dispatch(err, "weighted sum");
    }
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
