#include "models/qwen4_moe/metal/moe_sublayer.h"

#include <string>
#include <vector>

#include "metal/compute/validate.h"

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

    if (do_routed && req.batch_ranks && !dispatcher.has_resident_kernels()) {
        return set_err(err, "kernels", "batched ranks require throughput.metal");
    }
    const auto projections = [&](bool down) {
        const auto *views = down ? plan.routed.down : plan.routed.gate_up;
        const auto variant = down ? rreq.down_variant : rreq.gate_up_variant;
        const char *name = down ? "down" : "gate_up";
        ProjectionBuffers bufs[kMaxRoutedExperts];
        for (uint32_t t = 0; t < top_k; ++t) {
            const ReadyExpertSlot &slot = rreq.slots[plan.routed.slot_index[t]];
            const auto &p = down ? slot.down : slot.gate_up;
            bufs[t] = {p.weights, p.exceptions, down ? rreq.scratch : rreq.input, rreq.scratch, f32_out};
            if (!req.batch_ranks && !dispatcher.encode_gemv(batch, views[t], bufs[t], variant, err))
                return refuse_dispatch(err, "rank " + std::to_string(t) + " " + name);
        }
        if (req.batch_ranks && !dispatcher.encode_gemv_batch_fused(batch, views, bufs, top_k, err))
            return refuse_dispatch(err, std::string("batched ") + name);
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
    if (do_routed) {
        if (!dispatcher.encode_swiglu(batch, plan.routed.swiglu, {rreq.scratch, rreq.scratch, f32_out, f32_out}, err)) {
            return refuse_dispatch(err, "SwiGLU");
        }
    }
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
    if (do_routed) {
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

bool encode_moe_sublayer_fused(const Dispatcher &dispatcher,
                               CommandBatch &batch,
                               const MoeSublayerFusedRequest &req,
                               ComputeError &err) {
    if (!dispatcher.has_resident_kernels()) return set_err(err, "kernels", "fused routing requires throughput.metal");
    if (!req.router || !req.shared) {
        return set_err(err, "request", "fused sublayer requires router and shared expert");
    }
    MoeSublayerLayout lay;
    if (!moe_sublayer_layout(req.shape, kMoeTraceNone, lay, err)) {
        return false;
    }
    const auto cut = [](const BufferSlice &base, uint64_t off, uint64_t len) {
        return BufferSlice{base.buffer_id, base.buffer_bytes, base.offset_bytes + off, len};
    };
    const uint64_t hidden = static_cast<uint64_t>(req.shape.routed.hidden);
    const uint64_t inter = static_cast<uint64_t>(req.shape.routed.inter);
    const uint64_t s_inter = static_cast<uint64_t>(req.shape.shared_inter);
    const uint32_t num_experts = req.shape.routed.num_experts;
    const uint32_t top_k = req.shape.routed.top_k;
    const uint64_t logits_bytes = static_cast<uint64_t>(num_experts) * 2ull;
    if (!req.slots || req.slot_count < top_k || req.slot_count > num_experts || req.slot_count > 256 ||
        num_experts > kMaxRouterExperts) {
        return set_err(err, "slots", "invalid resident expert count");
    }
    const bool use_f11_w = req.shared_f11_w_buf != nullptr;
    for (const auto &block : {req.shared_gate_w_block, req.shared_up_w_block, req.shared_down_w_block}) {
        if ((block.buffer_id != kInvalidBufferId) != use_f11_w)
            return set_err(err, "shared", "packed shared weights require a buffer and all three W blocks");
    }
    if (!validate_buffer_slice(req.scratch_slice, lay.total_bytes, 16, "scratch", err) ||
        !validate_buffer_slice(req.input_slice, hidden * 2u, 16, "input", err) ||
        !validate_buffer_slice(req.output_slice, hidden * 2u, 2, "output", err) ||
        !validate_buffer_slice(req.routes_slice, sizeof(RouteResultDevice), 4, "routes", err)) return false;
    const auto writable = [&](const BufferSlice &s) {
        return slices_overlap(s, req.scratch_slice) || slices_overlap(s, req.output_slice) ||
               slices_overlap(s, req.routes_slice);
    };
    if (writable(req.input_slice) || slices_overlap(req.scratch_slice, req.output_slice) ||
        slices_overlap(req.scratch_slice, req.routes_slice) || slices_overlap(req.output_slice, req.routes_slice) ||
        writable(req.router->weights.weights_slice) || writable(req.shared->gate_row.weights_slice) ||
        writable(req.shared->gate_up.weights_slice) || writable(req.shared->down.weights_slice) ||
        writable(req.shared_gate_w_block) || writable(req.shared_up_w_block) || writable(req.shared_down_w_block)) {
        return set_err(err, "overlap", "fused scratch, output and routes must be disjoint from each other and inputs");
    }
    std::vector<uint32_t> table(num_experts, UINT32_MAX);
    std::vector<ProjectionView> gu(req.slot_count), dn(req.slot_count);
    const auto &first = req.slots[0];
    for (uint32_t i = 0; i < req.slot_count; ++i) {
        const auto &slot = req.slots[i];
        if (slot.expert_id >= num_experts || table[slot.expert_id] != UINT32_MAX)
            return set_err(err, "slots", "duplicate or out-of-range expert ID");
        table[slot.expert_id] = i;
        auto prepare = [&](const ReadyProjection &src, const ReadyProjection &base, ProjectionView &v) {
            if (src.layout != base.layout || src.weights != base.weights || writable(src.weights_slice) ||
                (src.layout == WeightLayout::kF11K &&
                 (src.exceptions != base.exceptions || src.exceptions_slice.buffer_id != base.exceptions_slice.buffer_id ||
                  src.exceptions_slice.buffer_bytes != base.exceptions_slice.buffer_bytes ||
                  src.exceptions_slice.offset_bytes != base.exceptions_slice.offset_bytes ||
                  src.exceptions_slice.length_bytes != base.exceptions_slice.length_bytes || writable(src.exceptions_slice))))
                return set_err(err, "slots", "inconsistent or overlapping resident projections");
            v.expert_id = slot.expert_id;
            v.weights = src.weights_slice;
            v.exception_mode = src.exception_mode;
            v.exception_base = src.exception_base;
            v.exception_length = src.exception_length;
            return true;
        };
        if (!prepare(slot.gate_up, first.gate_up, gu[i]) || !prepare(slot.down, first.down, dn[i])) return false;
    }

    const BufferSlice logits_sl = cut(req.scratch_slice, lay.logits_bf16, logits_bytes);
    const BufferSlice sh_gu_sl = cut(req.scratch_slice, lay.shared_gate_up_bf16, s_inter * 4ull);
    const BufferSlice sh_mid_sl = cut(req.scratch_slice, lay.shared_mid_bf16, s_inter * 2ull);
    const BufferSlice sh_dn_sl = cut(req.scratch_slice, lay.shared_down_bf16, hidden * 2ull);
    const BufferSlice sh_gate_sl = cut(req.scratch_slice, lay.shared_gate_bf16, static_cast<uint64_t>(kSharedGateRows) * 2ull);
    const BufferSlice rt_gu_sl = cut(req.scratch_slice, lay.routed + lay.routed_layout.gate_up_bf16,
                                     top_k * lay.routed_layout.gate_up_bf16_stride);
    const BufferSlice rt_mid_sl = cut(req.scratch_slice, lay.routed + lay.routed_layout.mid_bf16,
                                      top_k * lay.routed_layout.mid_bf16_stride);
    const BufferSlice rt_dn_sl = cut(req.scratch_slice, lay.routed + lay.routed_layout.down_bf16,
                                     top_k * lay.routed_layout.down_bf16_stride);

    // Start the router and shared scalar gate together.
    ProjectionView router_v;
    router_v.rows = static_cast<int32_t>(num_experts);
    router_v.k = req.shape.routed.hidden;
    router_v.layout = req.router->weights.layout;
    router_v.weights = req.router->weights.weights_slice;
    router_v.input = req.input_slice;
    router_v.output_bf16 = logits_sl;
    router_v.output_flags = kOutputBf16;
    if (!dispatcher.encode_gemv(batch, router_v, {req.router->weights.weights, nullptr, req.input, req.scratch, nullptr},
                                kF11ControlVariant, err)) {
        return refuse_dispatch(err, "fused router");
    }

    ProjectionView sh_gr_v;
    sh_gr_v.rows = kSharedGateRows;
    sh_gr_v.k = req.shape.routed.hidden;
    sh_gr_v.layout = req.shared->gate_row.layout;
    sh_gr_v.weights = req.shared->gate_row.weights_slice;
    sh_gr_v.input = req.input_slice;
    sh_gr_v.output_bf16 = sh_gate_sl;
    sh_gr_v.output_flags = kOutputBf16;
    if (!dispatcher.encode_gemv(batch, sh_gr_v, {req.shared->gate_row.weights, nullptr, req.input, req.scratch, nullptr},
                                kF11ControlVariant, err)) {
        return refuse_dispatch(err, "fused shared gate_row");
    }

    // Overlap route selection with the independent shared gate/up projection.
    RouteSelectView rsel_v;
    rsel_v.num_experts = num_experts;
    rsel_v.top_k = top_k;
    rsel_v.cols = 1;
    rsel_v.logits_bf16 = logits_sl;
    rsel_v.slot_table = table.data();
    rsel_v.routes_out = req.routes_slice;
    if (!dispatcher.encode_route_select(batch, rsel_v, {req.scratch, req.routes_buf}, err)) {
        return refuse_dispatch(err, "fused route_select");
    }

    if (use_f11_w) {
        const BufferSlice sh_g_sl = cut(req.scratch_slice, lay.shared_gate_up_bf16, s_inter * 2ull);
        const BufferSlice sh_u_sl = cut(req.scratch_slice, lay.shared_gate_up_bf16 + s_inter * 2ull, s_inter * 2ull);
        F11WView sh_g_w{req.shape.shared_inter, req.shape.routed.hidden, kOutputBf16,
                        req.shared_gate_w_block, req.input_slice, sh_g_sl, {}};
        F11WView sh_u_w{req.shape.shared_inter, req.shape.routed.hidden, kOutputBf16,
                        req.shared_up_w_block, req.input_slice, sh_u_sl, {}};
        if (!dispatcher.encode_gemv_f11_w(batch, sh_g_w, {req.shared_f11_w_buf, req.input, req.scratch, nullptr}, err)) {
            return refuse_dispatch(err, "fused shared gate W");
        }
        if (!dispatcher.encode_gemv_f11_w(batch, sh_u_w, {req.shared_f11_w_buf, req.input, req.scratch, nullptr}, err)) {
            return refuse_dispatch(err, "fused shared up W");
        }
    } else {
        ProjectionView sh_gu_v;
        sh_gu_v.rows = static_cast<int32_t>(s_inter * 2ull);
        sh_gu_v.k = req.shape.routed.hidden;
        sh_gu_v.layout = req.shared->gate_up.layout;
        sh_gu_v.weights = req.shared->gate_up.weights_slice;
        sh_gu_v.input = req.input_slice;
        sh_gu_v.output_bf16 = sh_gu_sl;
        sh_gu_v.output_flags = kOutputBf16;
        if (!dispatcher.encode_gemv(batch, sh_gu_v, {req.shared->gate_up.weights, nullptr, req.input, req.scratch, nullptr},
                                    kF11ControlVariant, err)) {
            return refuse_dispatch(err, "fused shared gate_up");
        }
    }

    // The shared activation and the routed gate/up both depend on the previous wave.
    SwiGluView sh_sw_v;
    sh_sw_v.inter = req.shape.shared_inter;
    sh_sw_v.count = 1u;
    sh_sw_v.gate_up_bf16 = sh_gu_sl;
    sh_sw_v.gate_up_stride_elems = s_inter * 2ull;
    sh_sw_v.mid_bf16 = sh_mid_sl;
    sh_sw_v.mid_stride_elems = s_inter;
    sh_sw_v.output_flags = kOutputBf16;
    if (!dispatcher.encode_swiglu(batch, sh_sw_v, {req.scratch, req.scratch, nullptr, nullptr}, err)) {
        return refuse_dispatch(err, "fused shared swiglu");
    }

    RoutedGemvView rt_gu_v;
    rt_gu_v.rows = static_cast<int32_t>(inter * 2ull);
    rt_gu_v.k = req.shape.routed.hidden;
    rt_gu_v.top_k = top_k;
    rt_gu_v.output_flags = kOutputBf16;
    rt_gu_v.layout = first.gate_up.layout;
    rt_gu_v.slots = gu.data();
    rt_gu_v.slot_count = req.slot_count;
    rt_gu_v.exceptions = first.gate_up.exceptions_slice;
    rt_gu_v.input = req.input_slice;
    rt_gu_v.x_rank_stride_bytes = 0;  // all ranks read the same hidden input vector
    rt_gu_v.output_bf16 = rt_gu_sl;
    rt_gu_v.y16_rank_stride_bytes = lay.routed_layout.gate_up_bf16_stride;
    rt_gu_v.routes = req.routes_slice;
    if (!dispatcher.encode_gemv_routed(
            batch, rt_gu_v,
            {first.gate_up.weights, first.gate_up.exceptions, req.input, req.scratch, nullptr, req.routes_buf,
             req.weight_cache ? &req.weight_cache->gate_up : nullptr},
            err)) {
        return refuse_dispatch(err, "fused routed gate_up");
    }

    SwiGluView rt_sw_v;
    rt_sw_v.inter = req.shape.routed.inter;
    rt_sw_v.count = top_k;
    rt_sw_v.gate_up_bf16 = rt_gu_sl;
    rt_sw_v.gate_up_stride_elems = lay.routed_layout.gate_up_bf16_stride / 2ull;
    rt_sw_v.mid_bf16 = rt_mid_sl;
    rt_sw_v.mid_stride_elems = lay.routed_layout.mid_bf16_stride / 2ull;
    rt_sw_v.output_flags = kOutputBf16;
    if (!dispatcher.encode_swiglu(batch, rt_sw_v, {req.scratch, req.scratch, nullptr, nullptr}, err)) {
        return refuse_dispatch(err, "fused routed swiglu");
    }

    // Both down projections can run together once the routed activation is ready.
    RoutedGemvView rt_dn_v;
    rt_dn_v.rows = req.shape.routed.hidden;
    rt_dn_v.k = req.shape.routed.inter;
    rt_dn_v.top_k = top_k;
    rt_dn_v.output_flags = kOutputBf16;
    rt_dn_v.layout = first.down.layout;
    rt_dn_v.slots = dn.data();
    rt_dn_v.slot_count = req.slot_count;
    rt_dn_v.exceptions = first.down.exceptions_slice;
    rt_dn_v.input = rt_mid_sl;
    rt_dn_v.x_rank_stride_bytes = lay.routed_layout.mid_bf16_stride;
    rt_dn_v.output_bf16 = rt_dn_sl;
    rt_dn_v.y16_rank_stride_bytes = lay.routed_layout.down_bf16_stride;
    rt_dn_v.routes = req.routes_slice;
    if (!dispatcher.encode_gemv_routed(
            batch, rt_dn_v,
            {first.down.weights, first.down.exceptions, req.scratch, req.scratch, nullptr, req.routes_buf,
             req.weight_cache ? &req.weight_cache->down : nullptr},
            err)) {
        return refuse_dispatch(err, "fused routed down");
    }

    if (use_f11_w) {
        F11WView sh_dn_w{req.shape.routed.hidden, req.shape.shared_inter, kOutputBf16,
                         req.shared_down_w_block, sh_mid_sl, sh_dn_sl, {}};
        if (!dispatcher.encode_gemv_f11_w(batch, sh_dn_w, {req.shared_f11_w_buf, req.scratch, req.scratch, nullptr}, err)) {
            return refuse_dispatch(err, "fused shared down W");
        }
    } else {
        ProjectionView sh_dn_v;
        sh_dn_v.rows = req.shape.routed.hidden;
        sh_dn_v.k = req.shape.shared_inter;
        sh_dn_v.layout = req.shared->down.layout;
        sh_dn_v.weights = req.shared->down.weights_slice;
        sh_dn_v.input = sh_mid_sl;
        sh_dn_v.output_bf16 = sh_dn_sl;
        sh_dn_v.output_flags = kOutputBf16;
        if (!dispatcher.encode_gemv(batch, sh_dn_v, {req.shared->down.weights, nullptr, req.scratch, req.scratch, nullptr},
                                    kF11ControlVariant, err)) {
            return refuse_dispatch(err, "fused shared down");
        }
    }

    // Consume both down projections in the final dispatch.
    WeightedSumCombineView wsc_v;
    wsc_v.dim = req.shape.routed.hidden;
    wsc_v.count = top_k;
    wsc_v.output_flags = kOutputBf16;
    wsc_v.use_device_routes = true;
    wsc_v.inputs_bf16 = rt_dn_sl;
    wsc_v.input_stride_elems = lay.routed_layout.down_bf16_stride / 2ull;
    wsc_v.gate_bf16 = sh_gate_sl;
    wsc_v.shared_bf16 = sh_dn_sl;
    wsc_v.out_bf16 = req.output_slice;
    wsc_v.routes = req.routes_slice;
    if (!dispatcher.encode_weighted_sum_combine(
            batch, wsc_v, {req.scratch, req.scratch, req.scratch, req.output, nullptr, req.routes_buf}, err)) {
        return refuse_dispatch(err, "fused weighted_sum_combine");
    }
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
