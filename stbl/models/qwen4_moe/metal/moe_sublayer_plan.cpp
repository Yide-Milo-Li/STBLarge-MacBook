// Host-only half of moe_sublayer.h: the scratch layout and every check of a request that needs
// no device. Kept apart from the encoders so the host tests can link it without Metal.

#include "models/qwen4_moe/metal/moe_sublayer.h"

#include <string>

#include "metal/compute/validate.h"

namespace stbl::models::qwen4_moe::metal {

namespace {

using namespace stbl::metal::compute;

bool set_err(ComputeError &err, const char *field, const std::string &msg) {
    err.field = field ? field : "";
    err.message = msg;
    return false;
}

bool refuse_view(ComputeError &err, const std::string &what) {
    err.message = what + ": " + err.message;
    return false;
}

// `length` bytes of the scratch slice, `rel_offset` bytes from its start.
BufferSlice scratch_part(const BufferSlice &scratch, uint64_t rel_offset, uint64_t length) {
    return BufferSlice{scratch.buffer_id, scratch.buffer_bytes, scratch.offset_bytes + rel_offset, length};
}

constexpr uint32_t kKnownTrace = kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated;
constexpr uint32_t kKnownParts = kMoePartShared | kMoePartRouted | kMoePartCombine | kMoePartGated;

// A projection of the router or of the shared expert: BF16 only. The resident tensors have an
// F11 form on disk, but no GEMV kernel reads it yet.
bool require_bf16(const ReadyProjection &p, const char *field, const char *what, ComputeError &err) {
    if (p.layout != WeightLayout::kBf16RowMajor) {
        return set_err(err, field,
                       std::string(what) + " must be BF16 row-major, got " + weight_layout_name(p.layout));
    }
    return true;
}

// The checks the input and the scratch get in both requests.
bool validate_ranges(const MoeSublayerShape &shape,
                     const MoeSublayerLayout &lay,
                     const BufferSlice &input,
                     const BufferSlice &scratch,
                     ComputeError &err) {
    const uint64_t hidden = static_cast<uint64_t>(shape.routed.hidden);
    if (!validate_buffer_slice(input, hidden * 2ull, 16ull, "input", err) ||
        !validate_buffer_slice(scratch, lay.total_bytes, 16ull, "scratch", err)) {
        return false;
    }
    if (slices_overlap(scratch, input)) {
        return set_err(err, "overlap", "scratch overlaps the input");
    }
    return true;
}

}  // namespace

bool moe_sublayer_layout(const MoeSublayerShape &shape,
                         uint32_t trace_flags,
                         MoeSublayerLayout &out,
                         ComputeError &err) {
    out = MoeSublayerLayout{};
    err = ComputeError{};
    if ((trace_flags & ~kKnownTrace) != 0) {
        return set_err(err, "trace_flags", "unknown sublayer trace flag");
    }
    // Also checks hidden, inter and top_k.
    if (!routed_scratch_layout(shape.routed, trace_flags & (kMoeTraceF32 | kMoeTraceTerms), out.routed_layout, err)) {
        return false;
    }
    if (shape.shared_inter < 512 || (shape.shared_inter % 512) != 0) {
        return set_err(err, "shape",
                       "shared_inter " + std::to_string(shape.shared_inter) + " must be a positive multiple of 512");
    }
    if (shape.shared_inter > INT32_MAX / 2 ||
        static_cast<uint64_t>(shape.shared_inter) * 16ull > UINT32_MAX) {
        return set_err(err, "shape",
                       "shared_inter " + std::to_string(shape.shared_inter) +
                           " exceeds K-layout GEMV grid dimensions");
    }
    // The router is a GEMV of num_experts rows, and its softmax takes them in lanes of 32.
    if (shape.routed.num_experts < 32u || shape.routed.num_experts > kMaxRouterExperts ||
        (shape.routed.num_experts % 32u) != 0u) {
        return set_err(err, "num_experts",
                       "num_experts " + std::to_string(shape.routed.num_experts) +
                           " must be a multiple of 32 up to " + std::to_string(kMaxRouterExperts));
    }
    const uint64_t experts = shape.routed.num_experts;
    const uint64_t hidden = static_cast<uint64_t>(shape.routed.hidden);
    const uint64_t inter = static_cast<uint64_t>(shape.shared_inter);
    const uint64_t gate_rows = static_cast<uint64_t>(kSharedGateRows);
    uint64_t at = 0;
    // Every size is a multiple of 16 bytes, so every region starts on the 16-byte boundary a
    // GEMV needs for its input.
    const auto take = [&](uint64_t &offset, uint64_t bytes) {
        offset = at;
        at += (bytes + 15ull) & ~15ull;
    };
    take(out.logits_bf16, experts * 2ull);
    take(out.shared_gate_up_bf16, inter * 4ull);
    take(out.shared_mid_bf16, inter * 2ull);
    take(out.shared_down_bf16, hidden * 2ull);
    take(out.shared_gate_bf16, gate_rows * 2ull);
    take(out.routed, out.routed_layout.total_bytes);
    take(out.routed_sum_bf16, hidden * 2ull);
    if ((trace_flags & kMoeTraceF32) != 0) {
        take(out.logits_f32, experts * 4ull);
        take(out.shared_gate_up_f32, inter * 8ull);
        take(out.shared_silu_f32, inter * 4ull);
        take(out.shared_mid_f32, inter * 4ull);
        take(out.shared_down_f32, hidden * 4ull);
        take(out.shared_gate_f32, gate_rows * 4ull);
        take(out.sig_f32, 4ull);
    }
    if ((trace_flags & kMoeTraceGated) != 0) {
        take(out.gated_bf16, hidden * 2ull);
    }
    out.total_bytes = at;
    return true;
}

bool plan_router(const RouterRequest &req, RouterPlan &plan, ComputeError &err) {
    plan = RouterPlan{};
    if (!moe_sublayer_layout(req.shape, req.trace_flags, plan.layout, err)) {
        return false;
    }
    if (!req.router) {
        return set_err(err, "router", "no router weights were given");
    }
    if (!require_bf16(req.router->weights, "router", "the router's weights", err) ||
        !validate_ranges(req.shape, plan.layout, req.input_slice, req.scratch_slice, err)) {
        return false;
    }
    if (slices_overlap(req.scratch_slice, req.router->weights.weights_slice)) {
        return set_err(err, "overlap", "scratch overlaps the router's weights");
    }
    const MoeSublayerLayout &lay = plan.layout;
    const uint64_t experts = req.shape.routed.num_experts;
    const bool trace_f32 = (req.trace_flags & kMoeTraceF32) != 0;

    ProjectionView &v = plan.view;
    v.rows = static_cast<int32_t>(req.shape.routed.num_experts);
    v.k = req.shape.routed.hidden;
    v.layout = WeightLayout::kBf16RowMajor;
    v.weights = req.router->weights.weights_slice;
    v.input = req.input_slice;
    v.output_bf16 = scratch_part(req.scratch_slice, lay.logits_bf16, experts * 2ull);
    v.output_flags = kOutputBf16;
    if (trace_f32) {
        v.output_f32 = scratch_part(req.scratch_slice, lay.logits_f32, experts * 4ull);
        v.output_flags |= kOutputF32;
    }
    if (!validate_projection_view(v, err)) return refuse_view(err, "router");
    return true;
}

bool plan_moe_sublayer(const MoeSublayerRequest &req, MoeSublayerPlan &plan, ComputeError &err) {
    plan = MoeSublayerPlan{};
    if (!moe_sublayer_layout(req.shape, req.trace_flags, plan.layout, err)) {
        return false;
    }
    const bool do_shared = (req.parts & kMoePartShared) != 0;
    const bool do_routed = (req.parts & kMoePartRouted) != 0;
    const bool do_combine = (req.parts & kMoePartCombine) != 0;
    const bool do_gated = (req.parts & kMoePartGated) != 0;
    if (req.parts == 0 || (req.parts & ~kKnownParts) != 0) {
        return set_err(err, "parts", "a sublayer request needs at least one known part");
    }
    if (do_gated && (req.trace_flags & kMoeTraceGated) == 0) {
        return set_err(err, "parts", "kMoePartGated needs kMoeTraceGated for the region it writes");
    }

    const MoeSublayerShape &shape = req.shape;
    const MoeSublayerLayout &lay = plan.layout;
    const uint64_t hidden = static_cast<uint64_t>(shape.routed.hidden);
    const uint64_t inter = static_cast<uint64_t>(shape.shared_inter);
    const uint64_t gate_rows = static_cast<uint64_t>(kSharedGateRows);
    const bool trace_f32 = (req.trace_flags & kMoeTraceF32) != 0;
    const bool trace_gated = (req.trace_flags & kMoeTraceGated) != 0;

    if (!validate_ranges(shape, lay, req.input_slice, req.scratch_slice, err)) {
        return false;
    }
    if (do_combine) {
        if (!validate_buffer_slice(req.output_slice, hidden * 2ull, 2ull, "output", err)) {
            return false;
        }
        if (slices_overlap(req.output_slice, req.input_slice) || slices_overlap(req.output_slice, req.scratch_slice)) {
            return set_err(err, "overlap", "output overlaps the input or the scratch");
        }
    }
    // What this request writes outside the dispatch that reads a given weight matrix.
    const BufferSlice *written[2] = {&req.scratch_slice, do_combine ? &req.output_slice : nullptr};

    // Weights that other submissions read and this request does not: the router's, and the
    // shared expert's when the request leaves its part out. Whichever of them the request carries
    // are kept clear of what it writes, as the resident slots are below. A slice that is not
    // valid would overlap nothing, so it is refused first.
    const auto keep_clear = [&](const BufferSlice &weights, const char *field, const char *what) {
        if (!validate_buffer_slice(weights, 1ull, 1ull, field, err)) {
            return false;
        }
        for (const BufferSlice *mine : written) {
            if (mine && slices_overlap(*mine, weights)) {
                return set_err(err, "overlap", std::string("scratch or output overlaps ") + what);
            }
        }
        return true;
    };
    if (req.router && !keep_clear(req.router->weights.weights_slice, "router", "the router's weights")) {
        return false;
    }
    if (req.shared && !do_shared) {
        for (const ReadyProjection *p : {&req.shared->gate_up, &req.shared->down, &req.shared->gate_row}) {
            if (!keep_clear(p->weights_slice, "shared", "the shared expert's weights")) {
                return false;
            }
        }
    }

    uint32_t dispatches = 0;
    if (do_shared) {
        if (!req.shared) {
            return set_err(err, "shared", "no shared expert was given");
        }
        const ReadySharedExpert &sh = *req.shared;
        if (!require_bf16(sh.gate_up, "shared", "the shared expert's gate/up weights", err) ||
            !require_bf16(sh.down, "shared", "the shared expert's down weights", err) ||
            !require_bf16(sh.gate_row, "shared", "the shared expert's gate row", err)) {
            return false;
        }
        for (const ReadyProjection *p : {&sh.gate_up, &sh.down, &sh.gate_row}) {
            for (const BufferSlice *mine : written) {
                if (mine && slices_overlap(*mine, p->weights_slice)) {
                    return set_err(err, "overlap", "scratch or output overlaps the shared expert's weights");
                }
            }
        }
        const uint32_t proj_flags = kOutputBf16 | (trace_f32 ? static_cast<uint32_t>(kOutputF32) : 0u);

        ProjectionView &gu = plan.shared.gate_up;
        gu.rows = static_cast<int32_t>(inter * 2ull);
        gu.k = shape.routed.hidden;
        gu.layout = WeightLayout::kBf16RowMajor;
        gu.weights = sh.gate_up.weights_slice;
        gu.input = req.input_slice;
        gu.output_bf16 = scratch_part(req.scratch_slice, lay.shared_gate_up_bf16, inter * 4ull);
        if (trace_f32) gu.output_f32 = scratch_part(req.scratch_slice, lay.shared_gate_up_f32, inter * 8ull);
        gu.output_flags = proj_flags;
        if (!validate_projection_view(gu, err)) return refuse_view(err, "shared gate_up");

        SwiGluView &sw = plan.shared.swiglu;
        sw.inter = shape.shared_inter;
        sw.count = 1;
        sw.gate_up_bf16 = gu.output_bf16;
        sw.mid_bf16 = scratch_part(req.scratch_slice, lay.shared_mid_bf16, inter * 2ull);
        sw.output_flags = kOutputBf16;
        if (trace_f32) {
            sw.mid_f32 = scratch_part(req.scratch_slice, lay.shared_mid_f32, inter * 4ull);
            sw.silu_f32 = scratch_part(req.scratch_slice, lay.shared_silu_f32, inter * 4ull);
            sw.output_flags |= kOutputF32 | kOutputAuxF32;
        }
        if (!validate_swiglu_view(sw, err)) return refuse_view(err, "shared SwiGLU");

        ProjectionView &dn = plan.shared.down;
        dn.rows = shape.routed.hidden;
        dn.k = shape.shared_inter;
        dn.layout = WeightLayout::kBf16RowMajor;
        dn.weights = sh.down.weights_slice;
        dn.input = sw.mid_bf16;
        dn.output_bf16 = scratch_part(req.scratch_slice, lay.shared_down_bf16, hidden * 2ull);
        if (trace_f32) dn.output_f32 = scratch_part(req.scratch_slice, lay.shared_down_f32, hidden * 4ull);
        dn.output_flags = proj_flags;
        if (!validate_projection_view(dn, err)) return refuse_view(err, "shared down");

        ProjectionView &gr = plan.shared.gate_row;
        gr.rows = kSharedGateRows;
        gr.k = shape.routed.hidden;
        gr.layout = WeightLayout::kBf16RowMajor;
        gr.weights = sh.gate_row.weights_slice;
        gr.input = req.input_slice;
        gr.output_bf16 = scratch_part(req.scratch_slice, lay.shared_gate_bf16, gate_rows * 2ull);
        if (trace_f32) gr.output_f32 = scratch_part(req.scratch_slice, lay.shared_gate_f32, gate_rows * 4ull);
        gr.output_flags = proj_flags;
        if (!validate_projection_view(gr, err)) return refuse_view(err, "shared gate row");
        dispatches += 4u;
    }

    if (do_routed) {
        RoutedExpertsRequest &rr = plan.routed_request;
        rr.shape = shape.routed;
        for (uint32_t t = 0; t < kMaxRoutedExperts; ++t) {
            rr.expert_ids[t] = req.expert_ids[t];
            rr.weights[t] = req.weights[t];
        }
        rr.slots = req.slots;
        rr.slot_count = req.slot_count;
        rr.input = req.input;
        rr.input_slice = req.input_slice;
        rr.scratch = req.scratch;
        rr.scratch_slice = scratch_part(req.scratch_slice, lay.routed, lay.routed_layout.total_bytes);
        rr.output = req.scratch;
        rr.output_slice = scratch_part(req.scratch_slice, lay.routed_sum_bf16, hidden * 2ull);
        rr.gate_up_variant = req.gate_up_variant;
        rr.down_variant = req.down_variant;
        rr.trace_flags = req.trace_flags & (kMoeTraceF32 | kMoeTraceTerms);
        if (!plan_routed_experts(rr, plan.routed, err)) {
            return false;
        }
        if (req.batch_ranks) {
            for (const auto &v : {rr.gate_up_variant, rr.down_variant}) {
                if (v.decode != F11DecodeKind::kDec4Words || v.stage_words != 0)
                    return set_err(err, "f11_variant", "batched ranks require dec4w_s0");
            }
            for (const auto *views : {plan.routed.gate_up, plan.routed.down}) {
                for (uint32_t t = 0; t < rr.shape.top_k; ++t) {
                    if (views[t].layout != WeightLayout::kF11K ||
                        views[t].weights.buffer_id != views[0].weights.buffer_id ||
                        views[t].exceptions.buffer_id != views[0].exceptions.buffer_id ||
                        views[t].exceptions.offset_bytes != views[0].exceptions.offset_bytes) {
                        return set_err(err, "slots", "batched ranks require common F11 weights and exception window");
                    }
                }
            }
            // Two rank-wide projections, SwiGLU and weighted sum.
            dispatches += 4u;
        } else {
            dispatches += plan.routed.dispatches;
        }
    }

    // Keep everything this request writes clear of every resident slot passed in req.slots,
    // including for staged non-routed requests when the caller supplies resident slots.
    if (req.slot_count > 0) {
        if (!req.slots) {
            return set_err(err, "slots", "slot_count is nonzero with null slots");
        }
        for (size_t i = 0; i < req.slot_count; ++i) {
            const ReadyExpertSlot &slot = req.slots[i];
            for (const ReadyProjection *p : {&slot.gate_up, &slot.down}) {
                const bool f11 = p->layout == WeightLayout::kF11K;
                if (!do_routed) {
                    if (!validate_buffer_slice(p->weights_slice, 1ull, 1ull, "slots", err)) {
                        return false;
                    }
                    if (f11 && !validate_buffer_slice(p->exceptions_slice, 1ull, 1ull, "slots", err)) {
                        return false;
                    }
                }
                for (const BufferSlice *mine : written) {
                    if (!mine) continue;
                    if (slices_overlap(*mine, p->weights_slice) || (f11 && slices_overlap(*mine, p->exceptions_slice))) {
                        return set_err(err, "overlap",
                                       "scratch or output overlaps the weights or exceptions of expert " +
                                           std::to_string(slot.expert_id));
                    }
                }
            }
        }
    }

    if (do_combine || do_gated) {
        CombineView &cv = plan.combine;
        cv.dim = shape.routed.hidden;
        cv.gate_bf16 = scratch_part(req.scratch_slice, lay.shared_gate_bf16, 2ull);
        cv.shared_bf16 = scratch_part(req.scratch_slice, lay.shared_down_bf16, hidden * 2ull);
        cv.output_flags = 0;
        if (do_combine) {
            cv.routed_bf16 = scratch_part(req.scratch_slice, lay.routed_sum_bf16, hidden * 2ull);
            cv.out_bf16 = req.output_slice;
            cv.output_flags |= kOutputBf16;
        }
        if (trace_gated) {
            cv.gated_bf16 = scratch_part(req.scratch_slice, lay.gated_bf16, hidden * 2ull);
            cv.output_flags |= kOutputGated;
        }
        if (trace_f32) {
            cv.sig_f32 = scratch_part(req.scratch_slice, lay.sig_f32, 4ull);
            cv.output_flags |= kOutputAuxF32;
        }
        if (!validate_combine_view(cv, err)) return refuse_view(err, "combine");
        dispatches += 1u;
    }

    plan.dispatches = dispatches;
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
