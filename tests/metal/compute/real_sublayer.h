#pragma once

// One MoE sublayer of the pinned checkpoint with routes computed from its own router: the
// layer's router and shared expert staged from the store, the eight experts the router picks
// loaded from it, and the F11 path compared with the Metal BF16 path at every stage. The BF16
// path is compared with a host reference anchored at the device's sigmoid: SiLU and the sigmoid
// by distance, the weighted sum, the gate and the final add bit for bit against the reference or
// one of its executions that flush FP32 subnormals, every other stage bit for bit. The reference
// is computed from the checkpoint's tensors read apart from the staging. A last run without
// trace is compared with the traced BF16 run at the stages the two have in common. One layer and
// one input per call.

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/expert_single.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/resident_stage.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "real_coverage.h"
#include "real_faults.h"
#include "safetensors.h"
#include "sublayer_compare.h"
#include "sublayer_fixtures.h"

namespace stbl::metal::compute::fixtures {

// The runs of a sublayer in the order they are made: three traced, then one without trace. Each
// takes the kernels of its sweep path (sweep_path_variant); which kernel a dispatch resolved to
// is not something a plan or the dispatcher reports, so the reports name the requested ones.
constexpr int kRealTracedRuns = 3;
constexpr int kRealRuns = 4;
inline const char *const kRealRunNames[kRealRuns] = {"bf16", "f11_control", "f11_candidate", "f11_candidate_untraced"};
// The sweep path of each run. A BF16 run takes no F11 kernel: the variants of run 0 are not used.
inline constexpr SweepPath kRealRunPaths[kRealRuns] = {SweepPath::kControl, SweepPath::kControl, SweepPath::kCandidate,
                                                       SweepPath::kCandidate};

struct RealSublayerOptions {
    // Compare the BF16 run with the host reference. Without it only the device's runs are
    // compared with each other, and the result's host fields stay as they start.
    bool host_reference = true;
    std::vector<SublayerProbe> *probes = nullptr;
};

struct RealSublayerResult {
    bool passed = false;
    uint32_t layer = 0;

    // Staging of the router and the shared expert: read, decoded and checked on the CPU.
    uint64_t staged_bytes = 0;
    uint64_t store_bytes_read = 0;
    double stage_seconds = 0.0;
    // Where the rest of the time went: loading and checking the eight routed experts, the
    // router and the four sublayer runs with their read-back, and the host reference with the
    // reading of its tensors.
    double load_seconds = 0.0;
    double device_seconds = 0.0;
    double host_seconds = 0.0;

    uint32_t expert_ids[8] = {};
    uint32_t weight_bits[8] = {};
    // The host reference was asked for (RealSublayerOptions::host_reference) and attempted.
    bool ran_host_reference = false;
    bool routes_match_host = false;
    uint32_t router_dispatches = 0;    // of the BF16 run
    uint32_t sublayer_dispatches = 0;  // of the BF16 run
    // Every run, in the order of kRealRunNames: the dispatches the device counted in the
    // router's batch and in the sublayer's, and those the sublayer's plan stated.
    uint32_t run_router_dispatches[kRealRuns] = {};
    uint32_t run_sublayer_dispatches[kRealRuns] = {};
    uint32_t run_planned_dispatches[kRealRuns] = {};
    // Every router was one dispatch and every sublayer the dispatches of its plan, the same
    // number in each run.
    bool dispatches_as_planned = false;
    // Every plan reads each rank's projections from the slot of the rank's expert (its physical
    // slot and weight bytes), in the layout of the run's slots (BF16 in the first run, F11 K in
    // the others) and bound to that slot's
    // exceptions, and every F11 plan takes the kernels its run asked for (routed_plan_fault).
    bool slot_layouts_as_planned = false;
    // The first plan that did not, and how; empty when every one did.
    std::string plan_fault;
    // The logits of every run's router select the routes of the first, which all runs use.
    bool routes_same_in_every_run = false;
    uint32_t trace_flags = 0;              // of the traced runs
    uint64_t scratch_bytes = 0;            // one run without trace, as the last run uses it
    uint64_t traced_scratch_bytes = 0;     // one traced run
    uint64_t allocated_scratch_bytes = 0;  // all four runs
    uint64_t packed_bytes = 0;
    uint64_t exception_bytes = 0;

    // Which comparisons ran. A first difference below is the result of its comparison only
    // when that ran: one that was not found is then "no difference", and otherwise says nothing.
    // host_compared is the comparison of every stage with the host reference. When the host's
    // routes differ from the device's, that comparison does not run, but bf16_vs_host holds the
    // route difference (route_difference), which is a finding of its own.
    bool host_compared = false;
    // Why there is no host reference to compare with, when the reference was attempted and
    // host_compared is false.
    std::string host_reference_error;
    bool f11_control_compared = false;
    bool f11_candidate_compared = false;
    bool untraced_compared = false;

    // The first difference of each comparison. A difference in a per-rank stage names the
    // expert routed at that rank. bf16_vs_host has stage "routes" or "route_weight_f32" when the
    // host reference selects other routes than the device's logits gave, "host_reference" when
    // the host could not select routes at all or the reference could not be computed for the
    // selected experts, and "layout" when the BF16 run's traced layout cannot hold the reference
    // (traced_layout_fault).
    ImageDifference bf16_vs_host;
    ImageDifference f11_control_vs_bf16;
    ImageDifference f11_candidate_vs_bf16;
    // The run without trace against the traced BF16 run: every BF16 stage and the output.
    ImageDifference untraced_vs_traced;

    uint16_t gate_bf16 = 0;
    uint32_t sig_f32_bits = 0;
    // SiLU and the sigmoid of the BF16 run against the host's, before their rounding. When the
    // host reference ran (host_compared) every value was measured, also when the comparison of
    // the stages stopped at an earlier difference. Without a reference nothing was measured and
    // the distances say nothing.
    ExpStageDistance exp_vs_host;
    uint64_t silu_values_expected = 0;      // top_k * inter + shared_inter, what a reference measures
    uint64_t silu_values = 0;               // the SiLU values measured against the host's
    uint64_t silu_values_beyond_bound = 0;  // of those, the ones further off than exp_vs_host.max_ulp
    // What the host comparison took from an execution of the reference that flushes FP32
    // subnormals (flushed_tails) instead of its own values: a device may flush them in the
    // weighted sum, the gate and the final add (docs/metal/numerical-contract.md). Counted over
    // every element when the host reference was compared (host_compared), zero otherwise.
    UnderflowFlushes flushes_vs_host;

    // Not part of `passed`. The reference of bf16_vs_host rounds the device's sigmoid, so it
    // shows that the gated vector and the output follow from that sigmoid, not that they are the
    // ones a host computes on its own. This is the BF16 run against the host's own sigmoid:
    // how many gated and output words differ, the first of them, and what the difference is:
    //   "none"              no word differs
    //   "sigmoid_rounding"  the device's sigmoid rounds to another BF16 word than the host's and
    //                       the anchored comparison holds: every difference follows from that word
    //                       and from the flushes it took (flushes_vs_host)
    //   "underflow_flush"   the sigmoid rounds as the host's and the anchored comparison holds:
    //                       the two references are one, so every difference is a flush it took
    //   "unexplained"       anything else; the anchored comparison fails on it as well
    bool unanchored_compared = false;
    uint64_t unanchored_gated_diffs = 0;
    uint64_t unanchored_out_diffs = 0;
    ImageDifference unanchored_first_difference;
    std::string unanchored_class;
    uint32_t nonfinite_outputs = 0;
    std::vector<uint16_t> sample_out_bf16;
};

// A different set of routes can stop the reference before any routed output exists.
inline ImageDifference route_difference(const stbl::models::qwen4_moe::metal::RouteSelection &host,
                                        const stbl::models::qwen4_moe::metal::RouteSelection &device) {
    ImageDifference d;
    for (uint32_t t = 0; t < std::min(host.top_k, device.top_k); ++t) {
        const bool id = host.expert_ids[t] != device.expert_ids[t];
        if (!id && f32_bits(host.weights[t]) == f32_bits(device.weights[t])) continue;
        d.found = d.located = d.ranked = true;
        d.stage = id ? "routes" : "route_weight_f32";
        d.rank = t;
        d.expert = device.expert_ids[t];
        d.element = t;
        d.expected_bits = id ? host.expert_ids[t] : f32_bits(host.weights[t]);
        d.actual_bits = id ? device.expert_ids[t] : f32_bits(device.weights[t]);
        d.text = d.stage + " differs at rank " + std::to_string(t);
        return d;
    }
    if (host.top_k != device.top_k) {
        d.found = true;
        d.stage = "routes";
        d.text = "the host and device selected different numbers of experts";
    }
    return d;
}

// Every comparison of the device's runs with each other ran and found nothing, and every run kept
// to its plan. A comparison that did not run leaves an ImageDifference that found nothing, so
// that alone does not show it held.
inline bool device_runs_held(const RealSublayerResult &r) {
    return r.f11_control_compared && r.f11_candidate_compared && r.untraced_compared && !r.f11_control_vs_bf16.found &&
           !r.f11_candidate_vs_bf16.found && !r.untraced_vs_traced.found && r.dispatches_as_planned &&
           r.slot_layouts_as_planned && r.routes_same_in_every_run && r.nonfinite_outputs == 0;
}

// Why a BF16 tensor read for the host reference cannot be one, or nothing: every word must be a
// finite value. A NaN or an infinity in the router or the shared expert reaches the reference's
// logits or its output, and the shape of the tensor does not show it.
inline std::string nonfinite_source_fault(const std::string &tensor, const std::vector<uint16_t> &words) {
    for (size_t i = 0; i < words.size(); ++i) {
        if (bf16_is_finite(words[i])) continue;
        char buf[80];
        snprintf(buf, sizeof buf, " holds 0x%04x at word %zu, not a finite value", words[i], i);
        return tensor + buf;
    }
    return "";
}

// Why the slot the store loaded is not the one asked for, or nothing. Its BF16, F11 and host
// copies are all labelled with the requested expert, so a slot of another expert, layer or group
// would be compared with itself under the wrong name, and agree.
inline std::string expert_slot_fault(const stbl::metal::weights::ExpertDescriptor &desc,
                                     stbl::metal::weights::ExpertGroup group,
                                     uint32_t layer,
                                     uint32_t expert) {
    if (desc.group == group && desc.group_layer == layer && desc.expert == expert) return "";
    using stbl::metal::weights::expert_group_name;
    return "the store gave expert " + std::to_string(desc.expert) + " of " + expert_group_name(desc.group) + " layer " +
           std::to_string(desc.group_layer) + " for expert " + std::to_string(expert) + " of " + expert_group_name(group) +
           " layer " + std::to_string(layer);
}

// Why a run's plan does not read the routed projections as the run gave them, or nothing. Each
// rank's two projections come from the slot of the rank's expert in `slots` (that slot's physical
// slot and weight bytes), in `layout` and with that slot's exception binding (none for BF16), and
// the routed request of an F11 run takes the kernels the run asked for. A planner that swapped
// the candidate kernels for the control ones, or bound another exception range, gives a run that
// can still match the BF16 one.
inline std::string routed_plan_fault(const stbl::models::qwen4_moe::metal::MoeSublayerPlan &plan,
                                     const stbl::models::qwen4_moe::metal::RouteSelection &routes,
                                     const std::vector<stbl::models::qwen4_moe::metal::ReadyExpertSlot> &slots,
                                     WeightLayout layout,
                                     const F11GemvVariant &gate_up_variant,
                                     const F11GemvVariant &down_variant) {
    using stbl::models::qwen4_moe::metal::ReadyProjection;
    const auto same_variant = [](const F11GemvVariant &a, const F11GemvVariant &b) {
        return a.decode == b.decode && a.stage_words == b.stage_words;
    };
    const auto same_slice = [](const BufferSlice &a, const BufferSlice &b) {
        return a.buffer_id == b.buffer_id && a.buffer_bytes == b.buffer_bytes && a.offset_bytes == b.offset_bytes &&
               a.length_bytes == b.length_bytes;
    };
    const auto slice_name = [](const BufferSlice &b) {
        return std::to_string(b.length_bytes) + " bytes at " + std::to_string(b.offset_bytes) + " of buffer " +
               std::to_string(b.buffer_id) + " (" + std::to_string(b.buffer_bytes) + " bytes)";
    };
    const auto &rr = plan.routed_request;
    if (layout == WeightLayout::kF11K) {
        if (!same_variant(rr.gate_up_variant, gate_up_variant) || !same_variant(rr.down_variant, down_variant)) {
            return "the plan takes " + f11_gemv_variant_name(rr.gate_up_variant) + " / " +
                   f11_gemv_variant_name(rr.down_variant) + ", the run asked for " + f11_gemv_variant_name(gate_up_variant) +
                   " / " + f11_gemv_variant_name(down_variant);
        }
    }
    if (rr.shape.top_k != routes.top_k || routes.top_k > stbl::models::qwen4_moe::metal::kMaxRoutedExperts) {
        return "the plan routes " + std::to_string(rr.shape.top_k) + " experts, the run " + std::to_string(routes.top_k);
    }
    for (uint32_t t = 0; t < routes.top_k; ++t) {
        const uint32_t expert = routes.expert_ids[t];
        const stbl::models::qwen4_moe::metal::ReadyExpertSlot *slot_of = nullptr;
        const ReadyProjection *want[2] = {nullptr, nullptr};
        for (const auto &slot : slots) {
            if (slot.expert_id != expert) continue;
            slot_of = &slot;
            want[0] = &slot.gate_up;
            want[1] = &slot.down;
        }
        const ProjectionView *view[2] = {&plan.routed.gate_up[t], &plan.routed.down[t]};
        const std::string rank = "rank " + std::to_string(t) + " (expert " + std::to_string(expert) + ")";
        if (!want[0]) return rank + " has no slot";
        for (int p = 0; p < 2; ++p) {
            const ProjectionView &v = *view[p];
            const ReadyProjection &w = *want[p];
            const std::string proj = rank + (p == 0 ? " gate/up" : " down");
            if (v.expert_id != expert) return proj + " reads expert " + std::to_string(v.expert_id);
            if (v.physical_slot != slot_of->physical_slot) {
                return proj + " reads physical slot " + std::to_string(v.physical_slot) + ", its slot is " +
                       std::to_string(slot_of->physical_slot);
            }
            if (!same_slice(v.weights, w.weights_slice)) {
                return proj + " reads weights " + slice_name(v.weights) + ", its slot holds them at " +
                       slice_name(w.weights_slice);
            }
            if (v.layout != layout || w.layout != layout) return proj + " is not in the layout of the run's slots";
            const bool f11 = layout == WeightLayout::kF11K;
            const ExceptionBindingMode mode = f11 ? w.exception_mode : ExceptionBindingMode::kNone;
            if (v.exception_mode != mode) {
                return proj + " binds its exceptions as " + exception_binding_mode_name(v.exception_mode) + ", not " +
                       exception_binding_mode_name(mode);
            }
            if (f11 && (!same_slice(v.exceptions, w.exceptions_slice) || v.exception_base != w.exception_base ||
                        v.exception_length != w.exception_length)) {
                return proj + " binds exceptions " + std::to_string(v.exception_base) + " + " +
                       std::to_string(v.exception_length) + ", its slot " + std::to_string(w.exception_base) + " + " +
                       std::to_string(w.exception_length) + " of its list";
            }
        }
    }
    return "";
}

// Why the host reference cannot be laid out like the BF16 run `run` (reference_image) and the
// run's exp stages and gated vector read beside it, or nothing: every region that writes or reads
// must be in the run's layout and lie whole inside its scratch. image_fault does not tell: it
// takes a layout without a traced region whenever its regions still tile the scratch, and it runs
// inside the comparison, after reference_image has written.
inline std::string traced_layout_fault(const SublayerImage &run) {
    namespace q = stbl::models::qwen4_moe::metal;
    const MoeSublayerShape &s = run.shape;
    if (s.routed.hidden <= 0 || s.routed.inter <= 0 || s.shared_inter <= 0 || s.routed.top_k > q::kMaxRoutedExperts) {
        return "the run's shape has no sublayer";
    }
    const uint64_t h = static_cast<uint64_t>(s.routed.hidden), n = static_cast<uint64_t>(s.routed.inter);
    const uint64_t sn = static_cast<uint64_t>(s.shared_inter), e = s.routed.num_experts;
    const uint32_t k = s.routed.top_k;
    const MoeSublayerLayout &l = run.layout;
    const RoutedScratchLayout &r = l.routed_layout;
    const uint64_t size = run.scratch.size();
    if (size != l.total_bytes) {
        return "the run holds " + std::to_string(size) + " scratch bytes, its layout takes " + std::to_string(l.total_bytes);
    }
    if (run.out.size() != h) return "the run's output is " + std::to_string(run.out.size()) + " words";
    // `vectors` vectors of `bytes` each, `stride` apart, from `offset` (and `base`, the routed
    // part's start, for a routed region).
    const auto region = [&](const char *name, uint64_t base, uint64_t offset, uint64_t stride, uint32_t vectors,
                            uint64_t bytes) -> std::string {
        if (base == q::kNoScratchRegion || offset == q::kNoScratchRegion) return std::string(name) + " is not in the layout";
        if (offset > size || base > size - offset) return std::string(name) + " starts past the scratch";
        const uint64_t room = size - base - offset;
        const uint64_t steps = vectors ? vectors - 1u : 0u;
        if (stride && steps > (UINT64_MAX - bytes) / stride) return std::string(name) + " runs past the scratch";
        if (vectors && steps * stride + bytes > room) return std::string(name) + " runs past the scratch";
        return "";
    };
    const std::string faults[] = {
        region("logits_bf16", 0, l.logits_bf16, 0, 1, e * 2),
        region("logits_f32", 0, l.logits_f32, 0, 1, e * 4),
        region("routed_gate_up_bf16", l.routed, r.gate_up_bf16, r.gate_up_bf16_stride, k, n * 4),
        region("routed_mid_bf16", l.routed, r.mid_bf16, r.mid_bf16_stride, k, n * 2),
        region("routed_down_bf16", l.routed, r.down_bf16, r.down_bf16_stride, k, h * 2),
        region("routed_gate_up_f32", l.routed, r.gate_up_f32, r.gate_up_f32_stride, k, n * 8),
        region("routed_silu_f32", l.routed, r.silu_f32, r.inter_f32_stride, k, n * 4),
        region("routed_mid_f32", l.routed, r.mid_f32, r.inter_f32_stride, k, n * 4),
        region("routed_down_f32", l.routed, r.down_f32, r.down_f32_stride, k, h * 4),
        region("routed_terms_bf16", l.routed, r.terms_bf16, r.terms_bf16_stride, k, h * 2),
        region("routed_sum_f32", l.routed, r.sum_f32, 0, 1, h * 4),
        region("routed_sum_bf16", 0, l.routed_sum_bf16, 0, 1, h * 2),
        region("shared_gate_up_bf16", 0, l.shared_gate_up_bf16, 0, 1, sn * 4),
        region("shared_gate_up_f32", 0, l.shared_gate_up_f32, 0, 1, sn * 8),
        region("shared_silu_f32", 0, l.shared_silu_f32, 0, 1, sn * 4),
        region("shared_mid_bf16", 0, l.shared_mid_bf16, 0, 1, sn * 2),
        region("shared_mid_f32", 0, l.shared_mid_f32, 0, 1, sn * 4),
        region("shared_down_bf16", 0, l.shared_down_bf16, 0, 1, h * 2),
        region("shared_down_f32", 0, l.shared_down_f32, 0, 1, h * 4),
        region("shared_gate_bf16", 0, l.shared_gate_bf16, 0, 1, 8),
        region("shared_gate_f32", 0, l.shared_gate_f32, 0, 1, 16),
        region("sig_f32", 0, l.sig_f32, 0, 1, 4),
        region("gated_bf16", 0, l.gated_bf16, 0, 1, h * 2),
    };
    for (const std::string &fault : faults) {
        if (!fault.empty()) return "region " + fault;
    }
    return "";
}

// Why `ref` does not hold every vector reference_image and compare_with_host read from it, of
// the lengths `shape` gives them, or nothing.
inline std::string reference_size_fault(const MoeSublayerShape &s, const SublayerReference &ref) {
    const uint64_t h = static_cast<uint64_t>(s.routed.hidden), n = static_cast<uint64_t>(s.routed.inter);
    const uint64_t sn = static_cast<uint64_t>(s.shared_inter), e = s.routed.num_experts;
    const uint32_t k = s.routed.top_k;
    const auto ranked = [&](const char *name, const auto &vectors, uint64_t values) -> std::string {
        if (vectors.size() < k) return std::string("the reference's ") + name + " has " + std::to_string(vectors.size()) + " ranks";
        for (uint32_t t = 0; t < k; ++t) {
            if (vectors[t].size() != values) return std::string("the reference's ") + name + " is short at rank " + std::to_string(t);
        }
        return "";
    };
    const auto one = [&](const char *name, size_t got, uint64_t values) -> std::string {
        return got == values ? "" : std::string("the reference's ") + name + " holds " + std::to_string(got) + " values";
    };
    const std::string short_ref[] = {
        one("logits_bf16", ref.logits_bf16.size(), e),
        one("logits_f32", ref.logits_f32.size(), e),
        ranked("routed_gate_up_bf16", ref.routed.gate_up_bf16, n * 2),
        ranked("routed_mid_bf16", ref.routed.mid_bf16, n),
        ranked("routed_down_bf16", ref.routed.down_bf16, h),
        ranked("routed_gate_up_f32", ref.routed.gate_up_f32, n * 2),
        ranked("routed_silu_f32", ref.routed.silu_f32, n),
        ranked("routed_mid_f32", ref.routed.mid_f32, n),
        ranked("routed_down_f32", ref.routed.down_f32, h),
        ranked("routed_terms_bf16", ref.routed.terms_bf16, h),
        one("routed_sum_f32", ref.routed.sum_f32.size(), h),
        one("routed_sum_bf16", ref.routed.routed_bf16.size(), h),
        one("shared_gate_up_bf16", ref.shared_gate_up_bf16.size(), sn * 2),
        one("shared_gate_up_f32", ref.shared_gate_up_f32.size(), sn * 2),
        one("shared_silu_f32", ref.shared_silu_f32.size(), sn),
        one("shared_mid_bf16", ref.shared_mid_bf16.size(), sn),
        one("shared_mid_f32", ref.shared_mid_f32.size(), sn),
        one("shared_down_bf16", ref.shared_down_bf16.size(), h),
        one("shared_down_f32", ref.shared_down_f32.size(), h),
        one("gated_bf16", ref.gated_bf16.size(), h),
        one("out", ref.out_bf16.size(), h),
    };
    for (const std::string &fault : short_ref) {
        if (!fault.empty()) return fault;
    }
    return "";
}

// The exp-stage figures of many sublayers' host comparisons. A comparison that found a difference
// may have measured a value no sigmoid or SiLU can have, at a distance of up to UINT32_MAX, and
// its sigmoid may round apart for the same reason: its figures are failure diagnostics, kept
// apart from those of the comparisons that held, which alone describe the device's exp.
struct HostExpTally {
    uint64_t compared = 0;  // sublayers whose host comparison ran (host_compared)
    uint64_t matched = 0;   // of those, the ones that found no difference: the figures below are theirs
    uint32_t silu_max_ulp = 0;
    uint32_t sig_max_ulp = 0;
    uint32_t sig_rounds_apart = 0;
    uint64_t flushed_elements = 0;  // elements that followed a flushed execution (flushes_vs_host)
    uint64_t differing = 0;         // the others, with the figures they measured
    uint32_t differing_silu_max_ulp = 0;
    uint32_t differing_sig_max_ulp = 0;
    uint32_t differing_sig_rounds_apart = 0;
    uint64_t differing_flushed_elements = 0;

    void add(const RealSublayerResult &r) {
        if (!r.host_compared) return;
        ++compared;
        const bool held = !r.bf16_vs_host.found;
        (held ? matched : differing) += 1u;
        uint32_t &silu = held ? silu_max_ulp : differing_silu_max_ulp;
        uint32_t &sig = held ? sig_max_ulp : differing_sig_max_ulp;
        silu = std::max(silu, r.exp_vs_host.silu_max_ulp);
        sig = std::max(sig, r.exp_vs_host.sig_ulp);
        (held ? sig_rounds_apart : differing_sig_rounds_apart) += r.exp_vs_host.sig_rounds_apart ? 1u : 0u;
        (held ? flushed_elements : differing_flushed_elements) +=
            r.flushes_vs_host.elements_ftz + r.flushes_vs_host.elements_ftz_daz;
    }
};

// The BF16 run `run`, fully traced, against the host reference `ref` (computed when `ref_ok`) of
// the routes the device selected: fills the result's host fields. The reference can only be
// computed for the experts that were loaded, the device's: when the host wants others, cannot
// select at all, or the run's layout cannot hold the reference (traced_layout_fault), there is
// nothing to compare the run with, and host_reference_error says which. out.nonfinite_outputs must already be counted.
inline void compare_with_host(const SublayerImage &run,
                              const stbl::models::qwen4_moe::metal::RouteSelection &routes,
                              const SublayerReference &ref,
                              bool ref_ok,
                              RealSublayerResult &out) {
    const MoeSublayerShape &shape = run.shape;
    const uint32_t top_k = shape.routed.top_k;
    const MoeSublayerLayout &lay = run.layout;
    // Every range of the run the reference and the measurements below touch, before any of them is.
    const std::string unfit = traced_layout_fault(run);
    if (!unfit.empty()) {
        out.host_reference_error = "the BF16 run's traced layout cannot hold the host reference: " + unfit;
        out.bf16_vs_host = ImageDifference{};
        out.bf16_vs_host.found = true;
        out.bf16_vs_host.stage = "layout";
        out.bf16_vs_host.text = out.host_reference_error;
        return;
    }
    if (ref.routes.top_k == 0) {
        // No routes to compare: the selection failed before any was built.
        out.host_reference_error = "the host could not select routes from its own logits";
        out.bf16_vs_host = ImageDifference{};
        out.bf16_vs_host.found = true;
        out.bf16_vs_host.stage = "host_reference";
        out.bf16_vs_host.text = out.host_reference_error;
        return;
    }
    out.bf16_vs_host = route_difference(ref.routes, routes);
    if (out.bf16_vs_host.found) {
        std::string host_ids;
        for (uint32_t t = 0; t < ref.routes.top_k; ++t) host_ids += (t ? " " : "") + std::to_string(ref.routes.expert_ids[t]);
        out.host_reference_error = "the host selects routes [" + host_ids + "], other experts or weights than the device's "
                                   "logits gave: " + out.bf16_vs_host.text;
        return;
    }
    if (!ref_ok) {
        out.host_reference_error = "the host reference could not be computed for the selected experts";
        out.bf16_vs_host.found = true;
        out.bf16_vs_host.stage = "host_reference";
        out.bf16_vs_host.text = out.host_reference_error;
        return;
    }
    const std::string short_ref = reference_size_fault(shape, ref);
    if (!short_ref.empty()) {
        out.host_reference_error = "the host reference is not of the run's shape: " + short_ref;
        out.bf16_vs_host.found = true;
        out.bf16_vs_host.stage = "host_reference";
        out.bf16_vs_host.text = out.host_reference_error;
        return;
    }
    out.routes_match_host = true;
    out.host_compared = true;
    const float device_sig = traced_sig_f32(run);
    // The reference with the executions a device that flushes FP32 subnormals may give in the
    // weighted sum, the gate and the final add: each element there follows one of them or the
    // reference's own, every other value bit for bit.
    SublayerImage want = reference_image(run, ref);
    want.flushed = flushed_tails(shape, ref);
    first_image_difference(want, run, {}, {}, out.bf16_vs_host, &out.exp_vs_host, &out.flushes_vs_host);
    name_expert(out.bf16_vs_host, out.expert_ids, top_k);
    if (out.nonfinite_outputs && !out.bf16_vs_host.found) {
        // An exact bit comparison can pass when both runs overflow at the same element.
        for (size_t i = 0; i < run.out.size(); ++i) {
            if (bf16_is_finite(run.out[i])) continue;
            auto &d = out.bf16_vs_host;
            d.found = d.located = true;
            d.stage = "out";
            d.element = i;
            d.expected_bits = d.actual_bits = run.out[i];
            d.text = "nonfinite sublayer output";
            break;
        }
    }

    // The comparison above stops at its first difference, which may come before the exp stages
    // or between them. Their distances are measured here over every value, by the rule the
    // comparison uses (ulp_diff_f32_flushed), so that they describe the whole run.
    const uint8_t *device = run.scratch.data();
    const RoutedScratchLayout &rl = lay.routed_layout;
    const auto measure_silu = [&](uint64_t offset, const std::vector<float> &host) {
        for (size_t i = 0; i < host.size(); ++i) {
            float got = 0.0f;
            memcpy(&got, device + offset + i * 4u, 4);
            const uint32_t ulp = ulp_diff_f32_flushed(got, host[i]);
            out.exp_vs_host.silu_max_ulp = std::max(out.exp_vs_host.silu_max_ulp, ulp);
            out.silu_values_beyond_bound += ulp > out.exp_vs_host.max_ulp ? 1u : 0u;
            ++out.silu_values;
        }
    };
    for (uint32_t t = 0; t < top_k; ++t) measure_silu(lay.routed + rl.silu_f32 + t * rl.inter_f32_stride, ref.routed.silu_f32[t]);
    measure_silu(lay.shared_silu_f32, ref.shared_silu_f32);
    out.exp_vs_host.sig_ulp = std::max(out.exp_vs_host.sig_ulp, ulp_diff_f32_flushed(device_sig, ref.sig_f32));
    out.exp_vs_host.sig_rounds_apart =
        out.exp_vs_host.sig_rounds_apart || f32_to_bf16_rne(device_sig) != f32_to_bf16_rne(ref.sig_f32);

    // The gated vector and the output of a host that rounds its own sigmoid: the same shared
    // and routed vectors, combined without the anchor.
    const size_t h = static_cast<size_t>(shape.routed.hidden);
    std::vector<uint16_t> host_gated(h), host_out(h);
    moe_combine_ref(ref.gate_bf16, ref.shared_down_bf16.data(), ref.routed.routed_bf16.data(), shape.routed.hidden,
                    host_out.data(), host_gated.data(), nullptr);
    const auto unanchored_difference = [&](const char *stage, size_t element, uint16_t want, uint16_t got) {
        ImageDifference &d = out.unanchored_first_difference;
        if (d.found) return;
        char buf[96];
        snprintf(buf, sizeof buf, "%s element %zu: expected 0x%04x, actual 0x%04x", stage, element, want, got);
        d.found = d.located = true;
        d.stage = stage;
        d.element = element;
        d.expected_bits = want;
        d.actual_bits = got;
        d.text = buf;
    };
    for (size_t d = 0; d < h; ++d) {
        uint16_t got = 0;
        memcpy(&got, device + lay.gated_bf16 + d * 2u, 2);
        if (got == host_gated[d]) continue;
        unanchored_difference("gated_bf16", d, host_gated[d], got);
        ++out.unanchored_gated_diffs;
    }
    for (size_t d = 0; d < h; ++d) {
        if (run.out[d] == host_out[d]) continue;
        unanchored_difference("out", d, host_out[d], run.out[d]);
        ++out.unanchored_out_diffs;
    }
    out.unanchored_compared = true;
    if (out.unanchored_gated_diffs == 0 && out.unanchored_out_diffs == 0) {
        out.unanchored_class = "none";
    } else if (out.exp_vs_host.sig_rounds_apart && !out.bf16_vs_host.found) {
        out.unanchored_class = "sigmoid_rounding";
    } else if (!out.bf16_vs_host.found) {
        out.unanchored_class = "underflow_flush";
    } else {
        out.unanchored_class = "unexplained";
    }
}

// The layer's router and shared expert as the checkpoint holds them, read apart from the staging
// (load_layer_residents). The gate and the up projection stay the two tensors they are, so a
// staging that merged them in the wrong order, or took another tensor, does not reach a host
// reference computed from these. False with field "host_source", also for a tensor that holds a
// word that is not a finite value (nonfinite_source_fault).
inline bool read_host_layer_sources(const stbl::metal::weights::WeightStore &store,
                                    uint32_t layer,
                                    const stbl::models::qwen4_moe::metal::MoeSublayerShape &shape,
                                    std::vector<uint16_t> &router,
                                    SharedExpertWeights &shared,
                                    ComputeError &err) {
    const std::string mlp = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
    const uint64_t hidden = static_cast<uint64_t>(shape.routed.hidden);
    const uint64_t inter = static_cast<uint64_t>(shape.shared_inter);
    const auto read = [&](const char *name, uint64_t rows, uint64_t k, std::vector<uint16_t> &words) {
        const std::string tensor = mlp + name;
        const auto refuse = [&](const std::string &msg) {
            err.field = "host_source";
            err.message = msg;
            return false;
        };
        stbl::metal::weights::SourceTensorDescriptor desc;
        stbl::metal::weights::Error werr;
        if (!store.locate_source(tensor, desc, werr)) return refuse(werr.format());
        const uint64_t bytes = rows * k * 2ull;
        if (desc.dtype != DT_BF16 || desc.rank != 2 || static_cast<uint64_t>(desc.rows) != rows ||
            static_cast<uint64_t>(desc.k) != k || desc.source_range.length != bytes) {
            return refuse(tensor + " is not a BF16 matrix of " + std::to_string(rows) + " x " + std::to_string(k));
        }
        words.resize(static_cast<size_t>(rows * k));
        if (!store.read_into(desc.source_range, reinterpret_cast<uint8_t *>(words.data()), bytes, werr)) {
            return refuse(werr.format());
        }
        const std::string nonfinite = nonfinite_source_fault(tensor, words);
        return nonfinite.empty() ? true : refuse(nonfinite);
    };
    return read("gate.weight", shape.routed.num_experts, hidden, router) &&
           read("shared_expert.gate_proj.weight", inter, hidden, shared.gate) &&
           read("shared_expert.up_proj.weight", inter, hidden, shared.up) &&
           read("shared_expert.down_proj.weight", hidden, inter, shared.down) &&
           read("shared_expert_gate.weight", 1, hidden, shared.gate_row);
}

// False with `err` set when the run could not be carried out. Otherwise out.passed says whether
// every comparison that was asked for ran and held.
inline bool run_real_sublayer(const Dispatcher &disp,
                              const stbl::metal::weights::WeightStore &store,
                              uint32_t layer,
                              const DeviceBuffer &global_exceptions,
                              const std::vector<uint16_t> &x,
                              const RealSublayerOptions &options,
                              RealSublayerResult &out,
                              ComputeError &err) {
    using namespace stbl::models::qwen4_moe::metal;
    using stbl::metal::weights::ExpertGroup;
    out = RealSublayerResult{};
    out.layer = layer;
    const MoeSublayerShape shape = kQwen4MoeSublayerShape;
    const uint32_t top_k = shape.routed.top_k;
    const uint64_t vec = static_cast<uint64_t>(shape.routed.hidden) * 2ull;
    const auto fail = [&](const char *field, const std::string &msg) {
        err.field = field;
        err.message = msg;
        return false;
    };
    if (x.size() != static_cast<size_t>(shape.routed.hidden) || top_k != 8u) {
        return fail("input", "a sublayer of the checkpoint takes one input of hidden BF16 words and eight routes");
    }

    // The router and the shared expert.
    const auto t_stage = std::chrono::steady_clock::now();
    LayerResidents res;
    if (!load_layer_residents(store, layer, shape, res, err)) return false;
    LayerResidentOffsets at;
    if (!layer_resident_offsets(shape, at, err)) return false;
    DeviceBuffer res_buf;
    if (!disp.alloc_shared(at.total_bytes, res_buf, err)) return false;
    if (!copy_layer_residents(res, shape, static_cast<uint8_t *>(res_buf.contents()), at.total_bytes, err)) return false;
    ReadyRouter router;
    ReadySharedExpert shared;
    if (!describe_layer_residents(res_buf, 0, shape, router, shared, err)) return false;
    out.stage_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_stage).count();
    out.staged_bytes = at.total_bytes;
    out.store_bytes_read = res.store_bytes_read;

    const uint32_t trace = kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated;
    MoeSublayerLayout lay, plain_lay;
    if (!moe_sublayer_layout(shape, trace, lay, err) || !moe_sublayer_layout(shape, kMoeTraceNone, plain_lay, err)) {
        return false;
    }
    out.scratch_bytes = plain_lay.total_bytes;
    out.traced_scratch_bytes = lay.total_bytes;
    out.trace_flags = trace;

    DeviceBuffer x_buf, scratch_buf, out_buf;
    // BF16, F11 on the control kernels and F11 on the candidate kernels with the whole trace,
    // then the last again without trace, in the scratch a caller with no use for the trace
    // gives it.
    constexpr int kRuns = kRealRuns;
    const uint32_t trace_of[kRuns] = {trace, trace, trace, kMoeTraceNone};
    const MoeSublayerLayout *lay_of[kRuns] = {&lay, &lay, &lay, &plain_lay};
    // Run i's scratch starts at i * lay.total_bytes; only the last run's is shorter.
    const uint64_t scratch_bytes = kRealTracedRuns * lay.total_bytes + plain_lay.total_bytes;
    out.allocated_scratch_bytes = scratch_bytes;
    if (!disp.alloc_shared(vec, x_buf, err) || !disp.alloc_shared(scratch_bytes, scratch_buf, err) ||
        !disp.alloc_shared(kRuns * vec, out_buf, err)) {
        return false;
    }
    memcpy(x_buf.contents(), x.data(), vec);
    memset(scratch_buf.contents(), 0xEE, scratch_bytes);
    memset(out_buf.contents(), 0xEE, kRuns * vec);

    // The router once per run, each into the scratch of its run, so that the runs' scratches
    // can be compared whole.
    const auto t_router = std::chrono::steady_clock::now();
    RouterRequest rreq[kRuns];
    GemvTiming timing;
    for (int i = 0; i < kRuns; ++i) {
        rreq[i].shape = shape;
        rreq[i].router = &router;
        rreq[i].input = &x_buf;
        rreq[i].input_slice = x_buf.slice(0, vec);
        rreq[i].scratch = &scratch_buf;
        rreq[i].scratch_slice = scratch_buf.slice(i * lay.total_bytes, lay_of[i]->total_bytes);
        rreq[i].trace_flags = trace_of[i];
        CommandBatch batch;
        RouterPlan rplan;
        if (!disp.begin_batch(batch, err) || !encode_router(disp, batch, rreq[i], rplan, err) || !disp.commit(batch, err) ||
            !disp.wait(batch, timing, err)) {
            return false;
        }
        out.run_router_dispatches[i] = timing.dispatches;
    }
    out.router_dispatches = out.run_router_dispatches[0];
    RouteSelection routes;
    const auto *logits =
        reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(scratch_buf.contents()) + lay.logits_bf16);
    if (!select_routes(logits, shape.routed, routes, nullptr, err)) return false;
    for (uint32_t t = 0; t < top_k; ++t) {
        out.expert_ids[t] = routes.expert_ids[t];
        out.weight_bits[t] = f32_bits(routes.weights[t]);
    }
    // Every run uses these routes. They are the routes of its own router only when that
    // router's logits select the same ones.
    out.routes_same_in_every_run = true;
    for (int i = 1; i < kRuns; ++i) {
        RouteSelection again;
        const auto *run_logits = reinterpret_cast<const uint16_t *>(
            static_cast<const uint8_t *>(scratch_buf.contents()) + i * lay.total_bytes + lay_of[i]->logits_bf16);
        if (!select_routes(run_logits, shape.routed, again, nullptr, err)) return false;
        out.routes_same_in_every_run = out.routes_same_in_every_run && !route_difference(routes, again).found;
    }
    out.device_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_router).count();

    // The eight experts the router picked: their packed slots as they are in the store, bound
    // to the whole exception list, and their source BF16 weights for the control path.
    const uint64_t slot_bytes = kQwen4SlotBytes;
    const uint64_t gu_words = static_cast<uint64_t>(kQwen4GateUpRows) * kQwen4HiddenSize;
    const uint64_t dn_words = static_cast<uint64_t>(kQwen4DownRows) * kQwen4MoeInter;
    const uint64_t bf16_slot_bytes = (gu_words + dn_words) * 2ull;
    const auto t_load = std::chrono::steady_clock::now();
    DeviceBuffer f11_buf, bf16_buf;
    if (!disp.alloc_shared(top_k * slot_bytes, f11_buf, err) || !disp.alloc_shared(top_k * bf16_slot_bytes, bf16_buf, err)) {
        return false;
    }
    std::vector<ReadyExpertSlot> f11_slots(top_k), bf16_slots(top_k);
    std::vector<RoutedExpertWeights> host_experts(top_k);
    for (uint32_t t = 0; t < top_k; ++t) {
        ValidatedExpertSlot slot;
        if (!load_and_validate_expert_slot(store, ExpertGroup::kMain, layer, routes.expert_ids[t], slot_bytes,
                                           /*require_finite_weights=*/true, slot, err)) {
            return false;
        }
        if (slot.desc.projections.size() != 2 || slot.source_bf16.size() != 2 || slot.source_bf16[0].size() != gu_words ||
            slot.source_bf16[1].size() != dn_words || slot.slot_packed.size() != slot_bytes) {
            return fail("slot", "expert " + std::to_string(routes.expert_ids[t]) + " is not a gate/up and a down projection");
        }
        const std::string other = expert_slot_fault(slot.desc, ExpertGroup::kMain, layer, routes.expert_ids[t]);
        if (!other.empty()) return fail("slot", other);
        out.packed_bytes += slot.desc.slot_range.length;
        out.exception_bytes += slot.desc.combined_exception_range.length;
        // Rank t sits at physical position top_k - 1 - t: the order of the slots is not the
        // order of the routes.
        const uint32_t pos = top_k - 1u - t;
        const uint64_t f11_at = pos * slot_bytes;
        memcpy(static_cast<uint8_t *>(f11_buf.contents()) + f11_at, slot.slot_packed.data(), slot_bytes);
        ReadyExpertSlot &fs = f11_slots[pos];
        fs.expert_id = routes.expert_ids[t];
        fs.physical_slot = pos;
        ReadyProjection *f11_proj[2] = {&fs.gate_up, &fs.down};
        for (int p = 0; p < 2; ++p) {
            const auto &d = slot.desc.projections[p];
            const F11KBinding binding{f11_at + d.relative_offset, d.rows, d.k, d.exception_range.offset,
                                      d.exception_range.length};
            if (!disp.bind_f11_k_block(f11_buf, binding, err)) return false;
            f11_proj[p]->layout = WeightLayout::kF11K;
            f11_proj[p]->weights = &f11_buf;
            f11_proj[p]->weights_slice = f11_buf.slice(f11_at + d.relative_offset, d.packed_bytes);
            f11_proj[p]->exception_mode = ExceptionBindingMode::kGlobalList;
            f11_proj[p]->exceptions = &global_exceptions;
            f11_proj[p]->exceptions_slice = global_exceptions.slice(0, global_exceptions.bytes());
            f11_proj[p]->exception_base = d.exception_range.offset;
            f11_proj[p]->exception_length = d.exception_range.length;
        }
        const uint64_t bf16_at = t * bf16_slot_bytes;
        uint8_t *bf16_dst = static_cast<uint8_t *>(bf16_buf.contents()) + bf16_at;
        memcpy(bf16_dst, slot.source_bf16[0].data(), gu_words * 2ull);
        memcpy(bf16_dst + gu_words * 2ull, slot.source_bf16[1].data(), dn_words * 2ull);
        ReadyExpertSlot &bs = bf16_slots[t];
        bs.expert_id = routes.expert_ids[t];
        bs.physical_slot = t;
        bs.gate_up.layout = bs.down.layout = WeightLayout::kBf16RowMajor;
        bs.gate_up.weights = bs.down.weights = &bf16_buf;
        bs.gate_up.weights_slice = bf16_buf.slice(bf16_at, gu_words * 2ull);
        bs.down.weights_slice = bf16_buf.slice(bf16_at + gu_words * 2ull, dn_words * 2ull);
        host_experts[t].expert_id = routes.expert_ids[t];
        host_experts[t].gate_up = std::move(slot.source_bf16[0]);
        host_experts[t].down = std::move(slot.source_bf16[1]);
    }
    out.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();

    const auto t_runs = std::chrono::steady_clock::now();
    const std::vector<ReadyExpertSlot> *slots_of[kRuns] = {&bf16_slots, &f11_slots, &f11_slots, &f11_slots};
    SublayerImage image[kRuns];
    out.dispatches_as_planned = true;
    out.slot_layouts_as_planned = true;
    for (int i = 0; i < kRuns; ++i) {
        MoeSublayerRequest req;
        req.shape = shape;
        if (!set_routes(req, routes, err)) return false;
        req.slots = slots_of[i]->data();
        req.slot_count = slots_of[i]->size();
        req.gate_up_variant = sweep_path_variant(kRealRunPaths[i], 0);
        req.down_variant = sweep_path_variant(kRealRunPaths[i], 1);
        req.shared = &shared;
        req.router = rreq[i].router;
        req.input = &x_buf;
        req.input_slice = rreq[i].input_slice;
        req.scratch = &scratch_buf;
        req.scratch_slice = rreq[i].scratch_slice;
        req.output = &out_buf;
        req.output_slice = out_buf.slice(i * vec, vec);
        req.trace_flags = trace_of[i];
        if (i == 2 && options.probes) {
            for (auto &probe : *options.probes) {
                if (!probe_sublayer(disp, req, image[0], probe, err)) return false;
            }
        }
        CommandBatch batch;
        MoeSublayerPlan plan;
        if (!disp.begin_batch(batch, err) || !encode_moe_sublayer(disp, batch, req, plan, err) || !disp.commit(batch, err) ||
            !disp.wait(batch, timing, err)) {
            return false;
        }
        out.run_sublayer_dispatches[i] = timing.dispatches;
        out.run_planned_dispatches[i] = plan.dispatches;
        out.dispatches_as_planned = out.dispatches_as_planned && out.run_router_dispatches[i] == 1u &&
                                    timing.dispatches == plan.dispatches && plan.dispatches != 0u &&
                                    plan.dispatches == out.run_planned_dispatches[0];
        const WeightLayout slot_layout = i == 0 ? WeightLayout::kBf16RowMajor : WeightLayout::kF11K;
        const std::string plan_fault =
            routed_plan_fault(plan, routes, *slots_of[i], slot_layout, req.gate_up_variant, req.down_variant);
        if (!plan_fault.empty() && out.plan_fault.empty()) out.plan_fault = std::string(kRealRunNames[i]) + ": " + plan_fault;
        out.slot_layouts_as_planned = out.slot_layouts_as_planned && plan_fault.empty();
        const uint8_t *scratch = static_cast<const uint8_t *>(scratch_buf.contents()) + i * lay.total_bytes;
        image[i].shape = shape;
        image[i].layout = *lay_of[i];
        image[i].scratch.assign(scratch, scratch + lay_of[i]->total_bytes);
        image[i].out.resize(static_cast<size_t>(shape.routed.hidden));
        memcpy(image[i].out.data(), static_cast<const uint8_t *>(out_buf.contents()) + i * vec, vec);
    }
    out.sublayer_dispatches = out.run_sublayer_dispatches[0];
    out.device_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_runs).count();

    const float device_sig = traced_sig_f32(image[0]);
    if (lay.shared_gate_bf16 <= image[0].scratch.size() && image[0].scratch.size() - lay.shared_gate_bf16 >= 2) {
        memcpy(&out.gate_bf16, image[0].scratch.data() + lay.shared_gate_bf16, 2);
    }
    out.sig_f32_bits = f32_bits(device_sig);
    for (uint16_t v : image[0].out) out.nonfinite_outputs += bf16_is_finite(v) ? 0u : 1u;
    out.sample_out_bf16.assign(image[0].out.begin(), image[0].out.begin() + 4);

    // The device's runs against each other need no host reference.
    first_image_difference(image[0], image[1], {}, {}, out.f11_control_vs_bf16);
    out.f11_control_compared = true;
    first_image_difference(image[0], image[2], {}, {}, out.f11_candidate_vs_bf16);
    out.f11_candidate_compared = true;
    first_image_difference(image[0], image[3], {}, kBf16Stages, out.untraced_vs_traced);
    out.untraced_compared = true;
    name_expert(out.f11_control_vs_bf16, out.expert_ids, top_k);
    name_expert(out.f11_candidate_vs_bf16, out.expert_ids, top_k);
    name_expert(out.untraced_vs_traced, out.expert_ids, top_k);
    const bool device_runs_hold = device_runs_held(out);
    out.silu_values_expected = static_cast<uint64_t>(top_k) * static_cast<uint64_t>(shape.routed.inter) +
                               static_cast<uint64_t>(shape.shared_inter);

    if (!options.host_reference) {
        out.passed = device_runs_hold;
        return true;
    }

    // The host reference: the routes it selects from its own logits, then every stage. Its
    // router and shared expert are the checkpoint's tensors read here, not the matrices staged
    // for the device. Without a comparison (compare_with_host) host_reference_error says why.
    out.ran_host_reference = true;
    const auto t_host = std::chrono::steady_clock::now();
    std::vector<uint16_t> host_router;
    SharedExpertWeights host_shared;
    if (!read_host_layer_sources(store, layer, shape, host_router, host_shared, err)) return false;
    uint16_t projected[kQwen4RoutedShape.num_experts];
    if (!qwen4_router_logits_host(host_router.data(), host_router.size(), x.data(), x.size(), projected, err))
        return false;
    if (memcmp(projected, logits, sizeof(projected)))
        return fail("host_router", "host projection differs from the device BF16 logits");
    // Anchored at the sigmoid the BF16 run traced: the device's exp may round to the next BF16
    // word, and the gated vector and the output are then exact for that word, not the host's.
    SublayerReference ref;
    const bool ref_ok = moe_sublayer_ref(shape, host_router, host_shared, host_experts, x.data(), nullptr, ref, &device_sig);
    out.host_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_host).count();
    compare_with_host(image[0], routes, ref, ref_ok, out);
    out.passed = out.host_compared && out.routes_match_host && !out.bf16_vs_host.found && device_runs_hold;
    return true;
}

}  // namespace stbl::metal::compute::fixtures
