// Host-only half of routed_experts.h: the scratch layout and every check of a request that
// needs no device. Kept apart from the encoder so the host tests can link it without Metal.

#include "models/qwen4_moe/metal/routed_experts.h"

#include <bitset>
#include <cstring>
#include <string>

#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/prefill_batch.h"

namespace stbl::models::qwen4_moe::metal {

namespace {

using namespace stbl::metal::compute;

bool set_err(ComputeError &err, const char *field, const std::string &msg) {
    err.field = field ? field : "";
    err.message = msg;
    return false;
}

bool validate_shape(const RoutedShape &shape, ComputeError &err) {
    // Both projections run on the K-layout GEMV kernels: k a multiple of 512, rows of 4.
    if (shape.hidden < 512 || (shape.hidden % 512) != 0 || shape.inter < 512 || (shape.inter % 512) != 0) {
        return set_err(err, "shape",
                       "hidden " + std::to_string(shape.hidden) + " and inter " + std::to_string(shape.inter) +
                           " must be positive multiples of 512");
    }
    if (shape.inter > INT32_MAX / 2 ||
        static_cast<uint64_t>(shape.inter) * 16ull > UINT32_MAX ||
        static_cast<uint64_t>(shape.hidden) * 8ull > UINT32_MAX) {
        return set_err(err, "shape",
                       "hidden " + std::to_string(shape.hidden) + " and inter " + std::to_string(shape.inter) +
                           " exceed K-layout GEMV grid dimensions");
    }
    if (shape.top_k == 0 || shape.top_k > kMaxRoutedExperts || shape.top_k > shape.num_experts) {
        return set_err(err, "top_k",
                       "top_k " + std::to_string(shape.top_k) + " must be 1 to " +
                           std::to_string(kMaxRoutedExperts) + " and at most num_experts " +
                           std::to_string(shape.num_experts));
    }
    return true;
}

// `length` bytes of the scratch slice, `rel_offset` bytes from its start.
BufferSlice scratch_part(const BufferSlice &scratch, uint64_t rel_offset, uint64_t length) {
    return BufferSlice{scratch.buffer_id, scratch.buffer_bytes, scratch.offset_bytes + rel_offset, length};
}

void fill_weights(const ReadyProjection &src, ProjectionView &pv) {
    pv.layout = src.layout;
    pv.weights = src.weights_slice;
    if (src.layout == WeightLayout::kF11K) {
        pv.exception_mode = src.exception_mode;
        pv.exceptions = src.exceptions_slice;
        pv.exception_base = src.exception_base;
        pv.exception_length = src.exception_length;
    }
}

// Says which dispatch of the request a validator refused.
bool refuse_view(ComputeError &err, const std::string &what) {
    err.message = what + ": " + err.message;
    return false;
}

}  // namespace

bool routed_scratch_layout(const RoutedShape &shape,
                           uint32_t trace_flags,
                           RoutedScratchLayout &out,
                           ComputeError &err) {
    out = RoutedScratchLayout{};
    err = ComputeError{};
    if (!validate_shape(shape, err)) {
        return false;
    }
    if ((trace_flags & ~(kRoutedTraceF32 | kRoutedTraceTerms)) != 0) {
        return set_err(err, "trace_flags", "unknown routed trace flag");
    }
    const uint64_t k = shape.top_k;
    const uint64_t inter = static_cast<uint64_t>(shape.inter);
    const uint64_t hidden = static_cast<uint64_t>(shape.hidden);
    uint64_t at = 0;
    // Strides are multiples of 1024 bytes, so every region and every rank's vector starts on
    // the 16-byte boundary the GEMV kernels need for their input.
    const auto take = [&](uint64_t &offset, uint64_t stride, uint64_t vectors) {
        offset = at;
        at += stride * vectors;
    };
    out.gate_up_bf16_stride = inter * 2ull * 2ull;
    out.mid_bf16_stride = inter * 2ull;
    out.down_bf16_stride = hidden * 2ull;
    take(out.gate_up_bf16, out.gate_up_bf16_stride, k);
    take(out.mid_bf16, out.mid_bf16_stride, k);
    take(out.down_bf16, out.down_bf16_stride, k);
    if ((trace_flags & kRoutedTraceF32) != 0) {
        out.gate_up_f32_stride = inter * 2ull * 4ull;
        out.inter_f32_stride = inter * 4ull;
        out.down_f32_stride = hidden * 4ull;
        take(out.gate_up_f32, out.gate_up_f32_stride, k);
        take(out.silu_f32, out.inter_f32_stride, k);
        take(out.mid_f32, out.inter_f32_stride, k);
        take(out.down_f32, out.down_f32_stride, k);
        take(out.sum_f32, hidden * 4ull, 1);
    }
    if ((trace_flags & kRoutedTraceTerms) != 0) {
        out.terms_bf16_stride = hidden * 2ull;
        take(out.terms_bf16, out.terms_bf16_stride, k);
    }
    out.total_bytes = at;
    return true;
}

bool plan_routed_experts(const RoutedExpertsRequest &req, RoutedExpertsPlan &plan, ComputeError &err) {
    plan = RoutedExpertsPlan{};
    if (!routed_scratch_layout(req.shape, req.trace_flags, plan.layout, err)) {
        return false;
    }
    const RoutedShape &shape = req.shape;
    const RoutedScratchLayout &lay = plan.layout;
    const uint32_t top_k = shape.top_k;
    const uint64_t inter = static_cast<uint64_t>(shape.inter);
    const uint64_t hidden = static_cast<uint64_t>(shape.hidden);
    const bool trace_f32 = (req.trace_flags & kRoutedTraceF32) != 0;
    const bool trace_terms = (req.trace_flags & kRoutedTraceTerms) != 0;
    plan.ranks = req.ranks & ((1u << top_k) - 1u);
    if (!plan.ranks && !req.sum) return set_err(err, "ranks", "the request projects no rank and has no sum");

    for (uint32_t t = 0; t < top_k; ++t) {
        if (req.expert_ids[t] >= shape.num_experts) {
            return set_err(err, "expert_ids",
                           "rank " + std::to_string(t) + " names expert " + std::to_string(req.expert_ids[t]) +
                               ", outside the " + std::to_string(shape.num_experts) + " experts of the layer");
        }
        for (uint32_t u = 0; u < t; ++u) {
            if (req.expert_ids[u] == req.expert_ids[t]) {
                return set_err(err, "expert_ids",
                               "expert " + std::to_string(req.expert_ids[t]) + " is routed twice, at ranks " +
                                   std::to_string(u) + " and " + std::to_string(t));
            }
        }
        uint32_t bits = 0;
        memcpy(&bits, &req.weights[t], sizeof(bits));
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            return set_err(err, "weights", "the weight of rank " + std::to_string(t) + " is not finite");
        }
    }

    if (!req.slots || req.slot_count == 0) {
        return set_err(err, "slots", "no ready slots were given");
    }
    for (uint32_t t = 0; t < top_k; ++t) {
        if (!plan.projects(t)) continue;
        size_t found = req.slot_count;
        for (size_t i = 0; i < req.slot_count; ++i) {
            if (req.slots[i].expert_id != req.expert_ids[t]) continue;
            if (found != req.slot_count) {
                return set_err(err, "slots",
                               "expert " + std::to_string(req.expert_ids[t]) + " has more than one ready slot");
            }
            found = i;
        }
        if (found == req.slot_count) {
            return set_err(err, "slots",
                           "expert " + std::to_string(req.expert_ids[t]) + " (rank " + std::to_string(t) +
                               ") has no ready slot");
        }
        plan.slot_index[t] = found;
    }

    if (!validate_buffer_slice(req.input_slice, hidden * 2ull, 16ull, "input", err) ||
        !validate_buffer_slice(req.scratch_slice, lay.total_bytes, 16ull, "scratch", err) ||
        !validate_buffer_slice(req.output_slice, hidden * 2ull, 2ull, "output", err)) {
        return false;
    }
    if (slices_overlap(req.scratch_slice, req.input_slice)) {
        return set_err(err, "overlap", "scratch overlaps the input");
    }
    if (slices_overlap(req.output_slice, req.input_slice) || slices_overlap(req.output_slice, req.scratch_slice)) {
        return set_err(err, "overlap", "output overlaps the input or the scratch");
    }
    // A dispatch only checks its own buffers; the routed output and the scratch are written by
    // other dispatches than the ones reading a slot, so check basic bounds on unselected slots
    // and keep scratch/output clear of every resident slot passed in req.slots.
    for (size_t i = 0; i < req.slot_count; ++i) {
        bool selected = false;
        for (uint32_t t = 0; t < top_k; ++t) {
            if (plan.projects(t) && plan.slot_index[t] == i) {
                selected = true;
                break;
            }
        }
        const ReadyExpertSlot &slot = req.slots[i];
        for (const ReadyProjection *p : {&slot.gate_up, &slot.down}) {
            const bool f11 = p->layout == WeightLayout::kF11K;
            if (!selected) {
                if (!validate_buffer_slice(p->weights_slice, 1ull, 1ull, "slots", err)) {
                    return false;
                }
                if (f11 && !validate_buffer_slice(p->exceptions_slice, 1ull, 1ull, "slots", err)) {
                    return false;
                }
            }
            for (const BufferSlice *mine : {&req.scratch_slice, &req.output_slice}) {
                if (slices_overlap(*mine, p->weights_slice) || (f11 && slices_overlap(*mine, p->exceptions_slice))) {
                    return set_err(err, "overlap",
                                   "scratch or output overlaps the weights or exceptions of expert " +
                                       std::to_string(slot.expert_id));
                }
            }
        }
    }

    const uint32_t proj_flags = kOutputBf16 | (trace_f32 ? static_cast<uint32_t>(kOutputF32) : 0u);
    for (uint32_t t = 0; t < top_k; ++t) {
        if (!plan.projects(t)) continue;
        plan.dispatches += 2u + !(t && plan.projects(t - 1));  // a run of ranks shares its SwiGLU
        const ReadyExpertSlot &slot = req.slots[plan.slot_index[t]];

        ProjectionView &gu = plan.gate_up[t];
        gu.route_rank = t;
        gu.expert_id = slot.expert_id;
        gu.physical_slot = slot.physical_slot;
        gu.rows = static_cast<int32_t>(inter * 2ull);
        gu.k = shape.hidden;
        fill_weights(slot.gate_up, gu);
        gu.input = req.input_slice;
        gu.output_bf16 = scratch_part(req.scratch_slice, lay.gate_up_bf16 + t * lay.gate_up_bf16_stride, inter * 4ull);
        if (trace_f32) {
            gu.output_f32 = scratch_part(req.scratch_slice, lay.gate_up_f32 + t * lay.gate_up_f32_stride, inter * 8ull);
        }
        gu.output_flags = proj_flags;
        if (!validate_projection_view(gu, err)) {
            return refuse_view(err, "rank " + std::to_string(t) + " (expert " + std::to_string(slot.expert_id) + ") gate_up");
        }

        ProjectionView &dn = plan.down[t];
        dn.route_rank = t;
        dn.expert_id = slot.expert_id;
        dn.physical_slot = slot.physical_slot;
        dn.rows = shape.hidden;
        dn.k = shape.inter;
        fill_weights(slot.down, dn);
        dn.input = scratch_part(req.scratch_slice, lay.mid_bf16 + t * lay.mid_bf16_stride, inter * 2ull);
        dn.output_bf16 = scratch_part(req.scratch_slice, lay.down_bf16 + t * lay.down_bf16_stride, hidden * 2ull);
        if (trace_f32) {
            dn.output_f32 = scratch_part(req.scratch_slice, lay.down_f32 + t * lay.down_f32_stride, hidden * 4ull);
        }
        dn.output_flags = proj_flags;
        if (!validate_projection_view(dn, err)) {
            return refuse_view(err, "rank " + std::to_string(t) + " (expert " + std::to_string(slot.expert_id) + ") down");
        }
    }

    SwiGluView &sw = plan.swiglu;
    sw.inter = shape.inter;
    sw.count = top_k;
    sw.gate_up_bf16 = scratch_part(req.scratch_slice, lay.gate_up_bf16, top_k * lay.gate_up_bf16_stride);
    sw.gate_up_stride_elems = inter * 2ull;
    sw.mid_bf16 = scratch_part(req.scratch_slice, lay.mid_bf16, top_k * lay.mid_bf16_stride);
    sw.mid_stride_elems = inter;
    sw.output_flags = kOutputBf16;
    if (trace_f32) {
        sw.mid_f32 = scratch_part(req.scratch_slice, lay.mid_f32, top_k * lay.inter_f32_stride);
        sw.silu_f32 = scratch_part(req.scratch_slice, lay.silu_f32, top_k * lay.inter_f32_stride);
        sw.output_flags |= kOutputF32 | kOutputAuxF32;
    }
    if (!validate_swiglu_view(sw, err)) return refuse_view(err, "SwiGLU");

    WeightedSumView &sum = plan.sum;
    sum.dim = shape.hidden;
    sum.count = top_k;
    for (uint32_t t = 0; t < top_k; ++t) sum.weights[t] = req.weights[t];
    sum.inputs_bf16 = scratch_part(req.scratch_slice, lay.down_bf16, top_k * lay.down_bf16_stride);
    sum.input_stride_elems = hidden;
    sum.sum_bf16 = req.output_slice;
    sum.output_flags = kOutputBf16;
    if (trace_f32) {
        sum.sum_f32 = scratch_part(req.scratch_slice, lay.sum_f32, hidden * 4ull);
        sum.output_flags |= kOutputF32;
    }
    if (trace_terms) {
        sum.terms_bf16 = scratch_part(req.scratch_slice, lay.terms_bf16, top_k * lay.terms_bf16_stride);
        sum.terms_stride_elems = hidden;
        sum.output_flags |= kOutputTerms;
    }
    if (!validate_weighted_sum_view(sum, err)) return refuse_view(err, "weighted sum");

    plan.dispatches += req.sum;
    return true;
}

SwiGluView swiglu_ranks(const SwiGluView &all, uint32_t first, uint32_t count) {
    SwiGluView part = all;
    part.count = count;
    const auto cut = [&](BufferSlice &slice, uint64_t stride_bytes) {
        slice.offset_bytes += first * stride_bytes;
        slice.length_bytes = count * stride_bytes;
    };
    cut(part.gate_up_bf16, all.gate_up_stride_elems * 2);
    cut(part.mid_bf16, all.mid_stride_elems * 2);
    if (all.output_flags & kOutputF32) cut(part.mid_f32, all.mid_stride_elems * 4);
    if (all.output_flags & kOutputAuxF32) cut(part.silu_f32, all.mid_stride_elems * 4);
    return part;
}

bool plan_prefill_batch(const RoutedShape &shape, const std::vector<RouteSelection> &routes,
                        const std::vector<ReadyExpertSlot> &slots, std::vector<PrefillJob> &jobs, size_t count,
                        const BufferSlice &inputs, const BufferSlice &workspace, const BufferSlice &ranks,
                        ComputeError &err) {
    err = {};
    if (!validate_shape(shape, err)) return false;
    if (!count || count > jobs.size() || count > kForwardWidth * shape.top_k || routes.empty() || routes.size() > INT32_MAX)
        return set_err(err, "count", "invalid routed prefill batch size");
    const uint64_t vec = 2ull * shape.hidden, mid = 2ull * shape.inter, gu = 2 * mid;
    uint64_t rank_bytes;
    if (!checked_mul_u64(vec * shape.top_k, routes.size(), rank_bytes))
        return set_err(err, "ranks", "prefill rank storage overflows");
    if (!validate_buffer_slice(inputs, routes.size() * vec, 16, "inputs", err) ||
        !validate_buffer_slice(workspace, count * (gu + mid), 16, "workspace", err) ||
        !validate_buffer_slice(ranks, rank_bytes, 16, "ranks", err)) return false;
    if (slices_overlap(inputs, workspace) || slices_overlap(inputs, ranks) || slices_overlap(workspace, ranks))
        return set_err(err, "overlap", "prefill inputs, workspace and ranks must be disjoint");
    // A projection validator only sees its own writes. The whole lease stays
    // readable through both waves, including the down weights during gate/up.
    std::bitset<kMaxRouterExperts> seen;
    for (const auto &slot : slots) {
        if (slot.expert_id >= shape.num_experts || slot.expert_id >= seen.size() || seen[slot.expert_id])
            return set_err(err, "slots", "invalid or repeated expert in the prefill lease");
        seen.set(slot.expert_id);
        for (const auto *p : {&slot.gate_up, &slot.down}) {
            for (const auto *dst : {&workspace, &ranks}) {
                if (slices_overlap(*dst, p->weights_slice) ||
                    (p->layout == WeightLayout::kF11K && slices_overlap(*dst, p->exceptions_slice)))
                    return set_err(err, "overlap", "prefill scratch overlaps a leased expert");
            }
        }
    }

    auto &sw = jobs.front().swiglu;
    sw = {};
    sw.inter = shape.inter;
    sw.count = static_cast<uint32_t>(count);
    sw.gate_up_bf16 = scratch_part(workspace, 0, count * gu);
    sw.gate_up_stride_elems = gu / 2;
    sw.mid_bf16 = scratch_part(workspace, count * gu, count * mid);
    sw.mid_stride_elems = mid / 2;
    if (!validate_swiglu_view(sw, err)) return false;
    for (size_t j = 0; j < count; ++j) {
        auto &job = jobs[j];
        const auto [column, rank] = job.pair;
        if (job.slot >= slots.size() || column >= routes.size() || rank >= shape.top_k)
            return set_err(err, "job", "prefill job outside its lease or span");
        const auto &slot = slots[job.slot];
        if (routes[column].top_k != shape.top_k || routes[column].expert_ids[rank] != slot.expert_id)
            return set_err(err, "job", "leased expert does not match the routed rank");
        // Each expert occurs once per lease and at most once per position.
        if (j && (job.slot < jobs[j - 1].slot ||
                  (job.slot == jobs[j - 1].slot && column <= jobs[j - 1].pair.column)))
            return set_err(err, "job", "duplicate or unordered prefill job");

        auto &up = job.gate_up;
        auto &down = job.down;
        up = down = {};
        up.route_rank = down.route_rank = rank;
        up.expert_id = down.expert_id = slot.expert_id;
        up.physical_slot = down.physical_slot = slot.physical_slot;
        up.rows = 2 * shape.inter;
        up.k = down.rows = shape.hidden;
        down.k = shape.inter;
        fill_weights(slot.gate_up, up);
        fill_weights(slot.down, down);
        up.input = scratch_part(inputs, column * vec, vec);
        up.output_bf16 = scratch_part(sw.gate_up_bf16, j * gu, gu);
        down.input = scratch_part(sw.mid_bf16, j * mid, mid);
        down.output_bf16 = scratch_part(ranks, (uint64_t{column} * shape.top_k + rank) * vec, vec);
        if (!validate_projection_view(up, err) || !validate_projection_view(down, err)) return false;
    }
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
