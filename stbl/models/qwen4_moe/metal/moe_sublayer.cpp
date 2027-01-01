#include "models/qwen4_moe/metal/moe_sublayer.h"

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

bool refuse_dispatch(ComputeError &err, const std::string &what) {
    err.message = what + ": " + err.message;
    return false;
}

}  // namespace

bool encode_router(const Dispatcher &dispatcher,
                   CommandBatch &batch,
                   const RouterRequest &req,
                   RouterPlan &plan,
                   ComputeError &err) {
    if (!plan_router(req, plan, err)) {
        return false;
    }
    if (!buffer_matches(req.router->weights.weights, req.router->weights.weights_slice, "router", err) ||
        !buffer_matches(req.input, req.input_slice, "input", err) ||
        !buffer_matches(req.scratch, req.scratch_slice, "scratch", err)) {
        return false;
    }
    const bool trace_f32 = (req.trace_flags & kMoeTraceF32) != 0;
    const ProjectionBuffers bufs{req.router->weights.weights, nullptr, req.input, req.scratch,
                                 trace_f32 ? req.scratch : nullptr};
    if (!dispatcher.encode_gemv(batch, plan.view, bufs, kF11ControlVariant, err)) {
        return refuse_dispatch(err, "router");
    }
    return true;
}

bool encode_moe_sublayer(const Dispatcher &dispatcher,
                         CommandBatch &batch,
                         const MoeSublayerRequest &req,
                         MoeSublayerPlan &plan,
                         ComputeError &err) {
    if (!plan_moe_sublayer(req, plan, err)) {
        return false;
    }
    const bool do_shared = (req.parts & kMoePartShared) != 0;
    const bool do_routed = (req.parts & kMoePartRouted) != 0;
    const bool do_combine = (req.parts & kMoePartCombine) != 0;
    const bool do_gated = (req.parts & kMoePartGated) != 0;
    if (!buffer_matches(req.input, req.input_slice, "input", err) ||
        !buffer_matches(req.scratch, req.scratch_slice, "scratch", err) ||
        (do_combine && !buffer_matches(req.output, req.output_slice, "output", err))) {
        return false;
    }
    if (do_shared) {
        for (const ReadyProjection *p : {&req.shared->gate_up, &req.shared->down, &req.shared->gate_row}) {
            if (!buffer_matches(p->weights, p->weights_slice, "shared", err)) {
                return false;
            }
        }
    }

    const bool trace_f32 = (req.trace_flags & kMoeTraceF32) != 0;
    const bool trace_gated = (req.trace_flags & kMoeTraceGated) != 0;
    const DeviceBuffer *f32_out = trace_f32 ? req.scratch : nullptr;

    // Validate all routed buffers and F11 variants up front without re-planning plan.routed.
    const RoutedExpertsRequest &rreq = plan.routed_request;
    const uint32_t top_k = do_routed ? rreq.shape.top_k : 0u;
    if (do_routed) {
        if (!buffer_matches(rreq.input, rreq.input_slice, "input", err) ||
            !buffer_matches(rreq.scratch, rreq.scratch_slice, "scratch", err) ||
            !buffer_matches(rreq.output, rreq.output_slice, "output", err)) {
            return false;
        }
        bool any_gu_f11 = false;
        bool any_dn_f11 = false;
        for (uint32_t t = 0; t < top_k; ++t) {
            if (!plan.routed.projects(t)) continue;
            const ReadyExpertSlot &slot = rreq.slots[plan.routed.slot_index[t]];
            auto proj_ok = [&](const ReadyProjection &p) {
                return buffer_matches(p.weights, p.weights_slice, "slots", err) &&
                       (p.layout != WeightLayout::kF11K || buffer_matches(p.exceptions, p.exceptions_slice, "slots", err));
            };
            if (!proj_ok(slot.gate_up) || !proj_ok(slot.down)) {
                return refuse_dispatch(err, "expert " + std::to_string(slot.expert_id));
            }
            any_gu_f11 = any_gu_f11 || slot.gate_up.layout == WeightLayout::kF11K;
            any_dn_f11 = any_dn_f11 || slot.down.layout == WeightLayout::kF11K;
        }
        if (any_gu_f11 && !f11_gemv_variant_supported(rreq.gate_up_variant)) {
            return set_err(err, "f11_variant",
                           "unsupported gate_up F11 GEMV variant: " + f11_gemv_variant_name(rreq.gate_up_variant));
        }
        if (any_dn_f11 && !f11_gemv_variant_supported(rreq.down_variant)) {
            return set_err(err, "f11_variant",
                           "unsupported down F11 GEMV variant: " + f11_gemv_variant_name(rreq.down_variant));
        }
    }

    const auto projections = [&](bool down) {
        const auto *views = down ? plan.routed.down : plan.routed.gate_up;
        const auto variant = down ? rreq.down_variant : rreq.gate_up_variant;
        const char *name = down ? "down" : "gate_up";
        for (uint32_t t = 0; t < top_k; ++t) {
            if (!plan.routed.projects(t)) continue;
            const ReadyExpertSlot &slot = rreq.slots[plan.routed.slot_index[t]];
            const auto &p = down ? slot.down : slot.gate_up;
            if (!dispatcher.encode_gemv(batch, views[t], {p.weights, p.exceptions, down ? rreq.scratch : rreq.input, rreq.scratch, f32_out},
                                        variant, err))
                return refuse_dispatch(err, "rank " + std::to_string(t) + " " + name);
        }
        return true;
    };

    // Wave 1: independent gate_up / gate_row projections reading req.input into distinct scratch slices.
    if (do_routed && !projections(false)) return false;
    if (do_shared) {
        const ReadySharedExpert &sh = *req.shared;
        if (!dispatcher.encode_gemv(batch, plan.shared.gate_up, {sh.gate_up.weights, nullptr, req.input, req.scratch, f32_out},
                                    kF11ControlVariant, err)) {
            return refuse_dispatch(err, "shared gate_up");
        }
        if (!dispatcher.encode_gemv(batch, plan.shared.gate_row, {sh.gate_row.weights, nullptr, req.input, req.scratch, f32_out},
                                    kF11ControlVariant, err)) {
            return refuse_dispatch(err, "shared gate row");
        }
    }

    // Wave 2: routed and shared SwiGLU (concurrent across distinct scratch regions).
    if (do_routed && !encode_routed_swiglu(dispatcher, batch, plan.routed, rreq.scratch, f32_out, err)) return false;
    if (do_shared) {
        if (!dispatcher.encode_swiglu(batch, plan.shared.swiglu, {req.scratch, req.scratch, f32_out, f32_out}, err)) {
            return refuse_dispatch(err, "shared SwiGLU");
        }
    }

    // Wave 3: routed down projections and shared down projection (concurrent across distinct scratch regions).
    if (do_routed && !projections(true)) return false;
    if (do_shared) {
        const ReadySharedExpert &sh = *req.shared;
        if (!dispatcher.encode_gemv(batch, plan.shared.down, {sh.down.weights, nullptr, req.scratch, req.scratch, f32_out},
                                    kF11ControlVariant, err)) {
            return refuse_dispatch(err, "shared down");
        }
    }

    // Wave 4: routed weighted sum.
    if (do_routed && rreq.sum) {
        const bool trace_terms = (rreq.trace_flags & kRoutedTraceTerms) != 0;
        const WeightedSumBuffers sum_bufs{rreq.scratch, rreq.output, f32_out, trace_terms ? rreq.scratch : nullptr};
        if (!dispatcher.encode_weighted_sum(batch, plan.routed.sum, sum_bufs, err)) {
            return refuse_dispatch(err, "weighted sum");
        }
    }

    // Wave 5: combine.
    if (do_combine || do_gated) {
        CombineBuffers bufs;
        bufs.gate_bf16 = req.scratch;
        bufs.shared_bf16 = req.scratch;
        bufs.routed_bf16 = do_combine ? req.scratch : nullptr;
        bufs.out_bf16 = do_combine ? req.output : nullptr;
        bufs.gated_bf16 = trace_gated ? req.scratch : nullptr;
        bufs.sig_f32 = f32_out;
        if (!dispatcher.encode_combine(batch, plan.combine, bufs, err)) {
            return refuse_dispatch(err, "combine");
        }
    }
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
