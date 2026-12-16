#pragma once

// One MoE sublayer of the pinned checkpoint with routes computed from its own router: the
// layer's router and shared expert staged from the store, the eight experts the router picks
// loaded from it, and the F11 path compared with the Metal BF16 path at every stage. The BF16
// path is compared with a host reference anchored at the device's sigmoid: SiLU and the sigmoid
// by distance, every other stage bit for bit. One layer and one input per call.

#include <stdint.h>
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
#include "sublayer_compare.h"
#include "sublayer_fixtures.h"

namespace stbl::metal::compute::fixtures {

struct RealSublayerOptions {
    // Compare the BF16 run with the host reference. Without it only the two F11 runs are
    // compared, with the BF16 run, and the result's host fields stay as they start.
    bool host_reference = true;
};

struct RealSublayerResult {
    bool passed = false;
    uint32_t layer = 0;

    // Staging of the router and the shared expert: read, decoded and checked on the CPU.
    uint64_t staged_bytes = 0;
    uint64_t store_bytes_read = 0;
    double stage_seconds = 0.0;
    // Where the rest of the time went: loading and checking the eight routed experts, the
    // router and the three sublayer runs with their read-back, and the host reference.
    double load_seconds = 0.0;
    double device_seconds = 0.0;
    double host_seconds = 0.0;

    uint32_t expert_ids[8] = {};
    uint32_t weight_bits[8] = {};
    bool ran_host_reference = false;
    bool routes_match_host = false;
    uint32_t router_dispatches = 0;
    uint32_t sublayer_dispatches = 0;
    uint64_t scratch_bytes = 0;  // without trace
    uint64_t packed_bytes = 0;
    uint64_t exception_bytes = 0;

    // The first difference of each comparison. A difference in a per-rank stage names the
    // expert routed at that rank. bf16_vs_host has stage "routes" when the host reference
    // selects other experts than the device's logits gave.
    ImageDifference bf16_vs_host;
    ImageDifference f11_control_vs_bf16;
    ImageDifference f11_candidate_vs_bf16;

    uint16_t gate_bf16 = 0;
    uint32_t sig_f32_bits = 0;
    // SiLU and the sigmoid of the BF16 run against the host's, before their rounding.
    ExpStageDistance exp_vs_host;
    uint64_t silu_values = 0;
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

// False with `err` set when the run could not be carried out. Otherwise out.passed says whether
// every comparison held.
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

    DeviceBuffer x_buf, scratch_buf, out_buf;
    constexpr int kRuns = 3;  // BF16, F11 on the control kernels, F11 on the candidate kernels
    if (!disp.alloc_shared(vec, x_buf, err) || !disp.alloc_shared(kRuns * lay.total_bytes, scratch_buf, err) ||
        !disp.alloc_shared(kRuns * vec, out_buf, err)) {
        return false;
    }
    memcpy(x_buf.contents(), x.data(), vec);
    memset(scratch_buf.contents(), 0xEE, kRuns * lay.total_bytes);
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
        rreq[i].scratch_slice = scratch_buf.slice(i * lay.total_bytes, lay.total_bytes);
        rreq[i].trace_flags = trace;
        CommandBatch batch;
        RouterPlan rplan;
        if (!disp.begin_batch(batch, err) || !encode_router(disp, batch, rreq[i], rplan, err) || !disp.commit(batch, err) ||
            !disp.wait(batch, timing, err)) {
            return false;
        }
        out.router_dispatches = timing.dispatches;
    }
    RouteSelection routes;
    const auto *logits =
        reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(scratch_buf.contents()) + lay.logits_bf16);
    if (!select_routes(logits, shape.routed, routes, nullptr, err)) return false;
    for (uint32_t t = 0; t < top_k; ++t) {
        out.expert_ids[t] = routes.expert_ids[t];
        out.weight_bits[t] = f32_bits(routes.weights[t]);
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

    // A BF16 run takes no F11 kernel: the variants of run 0 are not used.
    const auto t_runs = std::chrono::steady_clock::now();
    const std::vector<ReadyExpertSlot> *slots_of[kRuns] = {&bf16_slots, &f11_slots, &f11_slots};
    const SweepPath path_of[kRuns] = {SweepPath::kControl, SweepPath::kControl, SweepPath::kCandidate};
    SublayerImage image[kRuns];
    for (int i = 0; i < kRuns; ++i) {
        MoeSublayerRequest req;
        req.shape = shape;
        if (!set_routes(req, routes, err)) return false;
        req.slots = slots_of[i]->data();
        req.slot_count = slots_of[i]->size();
        req.gate_up_variant = sweep_path_variant(path_of[i], 0);
        req.down_variant = sweep_path_variant(path_of[i], 1);
        req.shared = &shared;
        req.input = &x_buf;
        req.input_slice = rreq[i].input_slice;
        req.scratch = &scratch_buf;
        req.scratch_slice = rreq[i].scratch_slice;
        req.output = &out_buf;
        req.output_slice = out_buf.slice(i * vec, vec);
        req.trace_flags = trace;
        CommandBatch batch;
        MoeSublayerPlan plan;
        if (!disp.begin_batch(batch, err) || !encode_moe_sublayer(disp, batch, req, plan, err) || !disp.commit(batch, err) ||
            !disp.wait(batch, timing, err)) {
            return false;
        }
        out.sublayer_dispatches = timing.dispatches;
        const uint8_t *scratch = static_cast<const uint8_t *>(scratch_buf.contents()) + i * lay.total_bytes;
        image[i].shape = shape;
        image[i].layout = lay;
        image[i].scratch.assign(scratch, scratch + lay.total_bytes);
        image[i].out.resize(static_cast<size_t>(shape.routed.hidden));
        memcpy(image[i].out.data(), static_cast<const uint8_t *>(out_buf.contents()) + i * vec, vec);
    }

    out.device_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_runs).count();

    const float device_sig = traced_sig_f32(image[0]);
    memcpy(&out.gate_bf16, image[0].scratch.data() + lay.shared_gate_bf16, 2);
    out.sig_f32_bits = f32_bits(device_sig);
    for (uint16_t v : image[0].out) out.nonfinite_outputs += bf16_is_finite(v) ? 0u : 1u;
    out.sample_out_bf16.assign(image[0].out.begin(), image[0].out.begin() + 4);

    first_image_difference(image[0], image[1], {}, {}, out.f11_control_vs_bf16);
    first_image_difference(image[0], image[2], {}, {}, out.f11_candidate_vs_bf16);
    name_expert(out.f11_control_vs_bf16, out.expert_ids, top_k);
    name_expert(out.f11_candidate_vs_bf16, out.expert_ids, top_k);
    const bool f11_equal = !out.f11_control_vs_bf16.found && !out.f11_candidate_vs_bf16.found;

    if (!options.host_reference) {
        out.passed = f11_equal && out.nonfinite_outputs == 0;
        return true;
    }

    // The host reference from the same weights: the routes it selects, then every stage.
    out.ran_host_reference = true;
    const auto t_host = std::chrono::steady_clock::now();
    SharedExpertWeights host_shared;
    const size_t proj_words = static_cast<size_t>(shape.shared_inter) * static_cast<size_t>(shape.routed.hidden);
    host_shared.gate.assign(res.shared_gate_up.begin(), res.shared_gate_up.begin() + static_cast<ptrdiff_t>(proj_words));
    host_shared.up.assign(res.shared_gate_up.begin() + static_cast<ptrdiff_t>(proj_words), res.shared_gate_up.end());
    host_shared.down = res.shared_down;
    host_shared.gate_row.assign(res.gate_row.begin(), res.gate_row.begin() + shape.routed.hidden);
    // Anchored at the sigmoid the BF16 run traced: the device's exp may round to the next BF16
    // word, and the gated vector and the output are then exact for that word, not the host's.
    SublayerReference ref;
    const bool same_experts = moe_sublayer_ref(shape, res.router, host_shared, host_experts, x.data(), nullptr, ref, &device_sig);
    out.host_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_host).count();
    out.bf16_vs_host = route_difference(ref.routes, routes);
    if (out.bf16_vs_host.found) return true;
    if (!same_experts) {
        out.bf16_vs_host.found = true;
        out.bf16_vs_host.stage = "routes";
        out.bf16_vs_host.text = "the host reference could not run the selected experts";
        return true;
    }
    out.routes_match_host = true;
    first_image_difference(reference_image(image[0], ref), image[0], {}, {}, out.bf16_vs_host, &out.exp_vs_host);
    name_expert(out.bf16_vs_host, out.expert_ids, top_k);
    if (out.nonfinite_outputs && !out.bf16_vs_host.found) {
        // An exact bit comparison can pass when both runs overflow at the same element.
        for (size_t i = 0; i < image[0].out.size(); ++i) {
            if (bf16_is_finite(image[0].out[i])) continue;
            auto &d = out.bf16_vs_host;
            d.found = d.located = true;
            d.stage = "out";
            d.element = i;
            d.expected_bits = d.actual_bits = image[0].out[i];
            d.text = "nonfinite sublayer output";
            break;
        }
    }
    out.silu_values = static_cast<uint64_t>(top_k) * static_cast<uint64_t>(shape.routed.inter) +
                      static_cast<uint64_t>(shape.shared_inter);
    out.passed = out.routes_match_host && !out.bf16_vs_host.found && f11_equal && out.nonfinite_outputs == 0;
    return true;
}

}  // namespace stbl::metal::compute::fixtures
