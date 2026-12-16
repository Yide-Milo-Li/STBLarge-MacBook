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

    if (do_routed) {
        // First, because its own checks of the slots' buffers and of the kernel variants run
        // before it encodes anything: a request they refuse has then encoded nothing at all.
        // Plans the routed half again, from the request plan_moe_sublayer built for it.
        if (!encode_routed_experts(dispatcher, batch, plan.routed_request, plan.routed, err)) {
            return false;
        }
    }
    if (do_shared) {
        const ReadySharedExpert &sh = *req.shared;
        if (!dispatcher.encode_gemv(batch, plan.shared.gate_up, {sh.gate_up.weights, nullptr, req.input, req.scratch, f32_out},
                                    kF11ControlVariant, err)) {
            return refuse_dispatch(err, "shared gate_up");
        }
        if (!dispatcher.encode_swiglu(batch, plan.shared.swiglu, {req.scratch, req.scratch, f32_out, f32_out}, err)) {
            return refuse_dispatch(err, "shared SwiGLU");
        }
        if (!dispatcher.encode_gemv(batch, plan.shared.down, {sh.down.weights, nullptr, req.scratch, req.scratch, f32_out},
                                    kF11ControlVariant, err)) {
            return refuse_dispatch(err, "shared down");
        }
        if (!dispatcher.encode_gemv(batch, plan.shared.gate_row, {sh.gate_row.weights, nullptr, req.input, req.scratch, f32_out},
                                    kF11ControlVariant, err)) {
            return refuse_dispatch(err, "shared gate row");
        }
    }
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
