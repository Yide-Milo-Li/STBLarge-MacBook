#pragma once

#include "selection_pool.h"

namespace stbl::metal::compute::selection {

constexpr uint32_t kFullTrace = qwen::kMoeTraceF32 | qwen::kMoeTraceTerms | qwen::kMoeTraceGated;
constexpr uint64_t kVectorBytes = 2 * kGateUpK;

struct PreflightBuffers {
    DeviceBuffer scratch, output, fp32, path;
    qwen::MoeSublayerLayout layouts[2];
    bool allocate(const Dispatcher &disp, ComputeError &err) {
        const auto &shape = qwen::kQwen4MoeSublayerShape;
        return qwen::moe_sublayer_layout(shape, 0, layouts[0], err) &&
               qwen::moe_sublayer_layout(shape, kFullTrace, layouts[1], err) &&
               disp.alloc_shared(layouts[1].total_bytes, scratch, err) &&
               disp.alloc_shared(kVectorBytes, output, err) && disp.alloc_shared(kDownRows * 4, fp32, err) &&
               disp.alloc_shared(kDownRows, path, err);
    }
};

inline fixtures::ImageDifference word_difference(const std::string &stage, int rank, uint64_t index, uint32_t expected,
                                                 uint32_t actual) {
    fixtures::ImageDifference d;
    d.found = d.located = true;
    d.stage = stage;
    d.ranked = rank >= 0;
    if (d.ranked) d.rank = rank;
    d.element = index;
    d.expected_bits = expected;
    d.actual_bits = actual;
    return d;
}

// Poisoning the output and all trace bytes with 0xff makes every unwritten
// value nonfinite, even if all implementations omit the same store.
inline std::string validate_control(const SelectionGroup &g, const fixtures::SublayerImage &image, PoolReport &report) {
    auto regions = fixtures::sublayer_regions(image.layout, image.shape);
    auto error = fixtures::traced_layout_fault(image);
    if (error.empty()) error = fixtures::image_fault(image, regions, "BF16");
    if (!error.empty()) return error;
    for (const auto &region : regions) {
        for (unsigned r = 0; r < region.vectors; ++r) {
            const auto *ptr = image.scratch.data() + region.offset + r * region.stride;
            for (uint64_t j = 0; j < region.values; ++j) {
                uint32_t bits = 0;
                memcpy(&bits, ptr + j * region.elem_bytes, region.elem_bytes);
                const bool valid = region.elem_bytes == 2
                                       ? bf16_is_finite(bits)
                                       : fixtures::exp_stage_value_possible(region.name == "sig_f32", bits);
                if (!valid)
                    return report.mismatch(g, word_difference(region.name, region.ranked ? int(r) : -1, j, 0, bits),
                                           true);
            }
        }
    }
    for (size_t j = 0; j < image.out.size(); ++j) {
        const uint16_t bits = image.out[j];
        if (!bf16_is_finite(bits)) return report.mismatch(g, word_difference("out", -1, j, 0, bits), true);
    }
    return "";
}

inline bool same_slice(const BufferSlice &a, const BufferSlice &b) {
    return a.buffer_id == b.buffer_id && a.buffer_bytes == b.buffer_bytes && a.offset_bytes == b.offset_bytes &&
           a.length_bytes == b.length_bytes;
}

inline std::string run_composition(const Dispatcher &disp, SelectionPool &pool, const SelectionGroup &g, unsigned i,
                                   bool complete, unsigned config, bool trace, PreflightBuffers &buf,
                                   PoolReport &report) {
    const auto &spec = workload_specs()[complete ? 5 : 4];
    report.at(g, spec.name);
    report.config = spec.configs[config];
    report.traced = trace;
    auto &ready = pool.ready[i];
    const auto &slots = config ? ready.packed : ready.bf16;
    const auto &layout = buf.layouts[trace];
    const auto &shape = qwen::kQwen4MoeSublayerShape;
    const auto pair = config ? static_cast<PairCode>(config - 1) : PairCode::kSS;
    if (config && report.config != pair_name(pair)) return "unexpected pair order";
    const uint32_t flags = trace ? kFullTrace : 0;
    const uint32_t routed_trace = flags & (qwen::kRoutedTraceF32 | qwen::kRoutedTraceTerms);
    const auto scratch_bytes = complete ? layout.total_bytes : layout.routed_layout.total_bytes;
    const auto scratch = buf.scratch.slice(0, scratch_bytes);
    const auto output = buf.output.slice(0, kVectorBytes);
    memset(buf.scratch.contents(), 0xff, scratch_bytes);
    memset(buf.output.contents(), 0xff, kVectorBytes);
    ComputeError err;
    GemvTiming timing;
    qwen::MoeSublayerPlan plan;
    CommandBatch batch;
    if (complete) {
        qwen::RouterRequest router;
        router.shape = shape;
        router.router = &pool.router[g.layer];
        router.input = &pool.inputs;
        router.input_slice = pool.input_slice(i);
        router.scratch = &buf.scratch;
        router.scratch_slice = scratch;
        router.trace_flags = flags;
        qwen::RouterPlan rp;
        CommandBatch first;
        if (!disp.begin_batch(first, err) || !qwen::encode_router(disp, first, router, rp, err) ||
            !disp.commit(first, err) || !disp.wait(first, timing, err))
            return err.format();
        if (timing.dispatches != 1 || memcmp(&rp.layout, &layout, sizeof(layout)) ||
            !same_slice(rp.view.weights, router.router->weights.weights_slice))
            return "router plan mismatch";
        const auto *logits = reinterpret_cast<const uint16_t *>(data(buf.scratch, layout.logits_bf16));
        qwen::RouteSelection routes;
        if (!qwen::select_routes(logits, shape.routed, routes, nullptr, err)) return err.format();
        auto drift = fixtures::route_difference(g.routes, routes);
        if (drift.found) return report.mismatch(g, drift);

        qwen::MoeSublayerRequest req;
        req.shape = shape;
        if (!qwen::set_routes(req, routes, err)) return err.format();
        req.slots = slots.data();
        req.slot_count = slots.size();
        req.router = router.router;
        req.shared = &pool.shared[g.layer];
        req.input = router.input;
        req.input_slice = router.input_slice;
        req.scratch = &buf.scratch;
        req.scratch_slice = scratch;
        req.output = &buf.output;
        req.output_slice = output;
        req.trace_flags = flags;
        req.gate_up_variant = pair_gate_up_variant(pair);
        req.down_variant = pair_down_variant(pair);
        if (!disp.begin_batch(batch, err) || !qwen::encode_moe_sublayer(disp, batch, req, plan, err))
            return err.format();
        if (plan.dispatches != 23 || memcmp(&plan.layout, &layout, sizeof(layout)) ||
            !same_slice(plan.shared.gate_up.weights, req.shared->gate_up.weights_slice) ||
            !same_slice(plan.shared.down.weights, req.shared->down.weights_slice) ||
            !same_slice(plan.shared.gate_row.weights, req.shared->gate_row.weights_slice))
            return "sublayer plan mismatch";
    } else {
        auto &req = plan.routed_request;
        req.shape = shape.routed;
        for (unsigned r = 0; r < kRanks; ++r) {
            req.expert_ids[r] = g.routes.expert_ids[r];
            req.weights[r] = g.routes.weights[r];
        }
        req.slots = slots.data();
        req.slot_count = slots.size();
        req.input = &pool.inputs;
        req.input_slice = pool.input_slice(i);
        req.scratch = &buf.scratch;
        req.scratch_slice = scratch;
        req.output = &buf.output;
        req.output_slice = output;
        req.trace_flags = routed_trace;
        req.gate_up_variant = pair_gate_up_variant(pair);
        req.down_variant = pair_down_variant(pair);
        if (!disp.begin_batch(batch, err) || !qwen::encode_routed_experts(disp, batch, req, plan.routed, err))
            return err.format();
    }
    const auto mode = config ? WeightLayout::kF11K : WeightLayout::kBf16RowMajor;
    auto fault =
        fixtures::routed_plan_fault(plan, g.routes, slots, mode, pair_gate_up_variant(pair), pair_down_variant(pair));
    if (!fault.empty()) return fault;
    if (plan.routed.dispatches != 18 || plan.routed_request.trace_flags != routed_trace ||
        memcmp(&plan.routed.layout, &layout.routed_layout, sizeof(layout.routed_layout)) ||
        plan.routed.sum.count != kRanks || batch.dispatches() != spec.expected_dispatches - unsigned(complete))
        return "routed layout or dispatch count mismatch";
    for (unsigned r = 0; r < kRanks; ++r) {
        if (plan.routed.slot_index[r] != r)
            return report.mismatch(g, word_difference("slot_index", r, r, r, plan.routed.slot_index[r]));
        for (unsigned p = 0; p < 2; ++p) {
            const auto &view = p ? plan.routed.down[r] : plan.routed.gate_up[r];
            if (view.route_rank != r) {
                report.projection = p;
                return report.mismatch(g, word_difference("route_rank", r, r, r, view.route_rank));
            }
        }
        const auto weight = f32_bits(plan.routed.sum.weights[r]), want = f32_bits(g.routes.weights[r]);
        if (weight != want) return report.mismatch(g, word_difference("route_weight_f32", r, r, want, weight));
    }
    if (!disp.commit(batch, err) || !disp.wait(batch, timing, err)) return err.format();
    if (timing.dispatches + unsigned(complete) != spec.expected_dispatches) return "wrong completed dispatch count";

    fixtures::SublayerImage image;
    image.shape = shape;
    image.layout = layout;
    image.scratch.resize(layout.total_bytes);
    image.out.resize(kGateUpK);
    std::vector<std::string> only;
    if (complete) {
        memcpy(image.scratch.data(), buf.scratch.contents(), scratch_bytes);
        memcpy(image.out.data(), buf.output.contents(), kVectorBytes);
        if (!trace) only = fixtures::kBf16Stages;
    } else {
        // Place just the standalone routed regions into their sublayer positions.
        // Compare only those regions, including its actual separate BF16 output.
        memcpy(image.scratch.data() + layout.routed, buf.scratch.contents(), scratch_bytes);
        memcpy(image.scratch.data() + layout.routed_sum_bf16, buf.output.contents(), kVectorBytes);
        for (const auto &rg : fixtures::sublayer_regions(layout, shape))
            if (rg.name.rfind("routed_", 0) == 0) only.push_back(rg.name);
        if (only.size() != (trace ? 10u : 4u)) return "missing routed trace";
    }
    if (complete && !config && trace) {
        fault = validate_control(g, image, report);
        if (!fault.empty()) return fault;
        ready.control = std::move(image);
    } else {
        fixtures::ImageDifference diff;
        if (fixtures::first_image_difference(ready.control, image, {}, only, diff)) return report.mismatch(g, diff);
    }
    ++report.runs[complete][config][trace];
    return "";
}

inline ProjectionView projection_view(const SelectionPool &pool, const qwen::ReadyExpertSlot &s, unsigned i,
                                      unsigned r, unsigned p) {
    const auto &a = p ? s.down : s.gate_up;
    ProjectionView view;
    view.route_rank = r;
    view.expert_id = s.expert_id;
    view.physical_slot = s.physical_slot;
    view.rows = p ? kDownRows : kGateUpRows;
    view.k = p ? kDownK : kGateUpK;
    view.layout = a.layout;
    view.weights = a.weights_slice;
    view.exception_mode = a.exception_mode;
    view.exceptions = a.exceptions_slice;
    view.exception_base = a.exception_base;
    view.exception_length = a.exception_length;
    view.input = p ? pool.down_slice(i, r) : pool.input_slice(i);
    return view;
}

// The first complete BF16 run supplies every expected value here. Run the
// independent BF16 GEMV too, so an incorrect isolated input fails qualification.
inline std::string qualify_projection(const Dispatcher &disp, SelectionPool &pool, const SelectionGroup &g, unsigned i,
                                      unsigned r, unsigned p, PreflightBuffers &buf, PoolReport &report) {
    report.at(g, "projection", r, p);
    const auto &ready = pool.ready[i];
    const auto &image = ready.control;
    const auto &l = image.layout.routed_layout;
    const auto *scratch = image.scratch.data() + image.layout.routed;
    const auto *ref32 = scratch + (p ? l.down_f32 + r * l.down_f32_stride : l.gate_up_f32 + r * l.gate_up_f32_stride);
    const auto *ref16 =
        scratch + (p ? l.down_bf16 + r * l.down_bf16_stride : l.gate_up_bf16 + r * l.gate_up_bf16_stride);
    const auto &slot = g.slots[r];
    const auto &d = slot.expert.projections[p];
    const auto *records = data(pool.packed, slot.packed_offset(p) + f11::dense_bytes_k(d.rows, d.k));
    std::vector<uint32_t> expected;
    ComputeError err;
    if (!f11_k_group_stage_words(records, d.rows, 0, expected, err)) return err.format();
    if (report.kind == PoolKind::Forced && !forced_records_ok(records, d.rows, expected))
        return "forced row counts, alignment or staging sizes differ";
    const auto &input = p ? pool.down_inputs : pool.inputs;
    const PathStatsTarget stats{&buf.path, buf.path.slice(0, d.rows)};
    for (unsigned c = 0; c < 3; ++c) {
        const auto &s = (c ? ready.packed : ready.bf16)[r];
        const auto &a = p ? s.down : s.gate_up;
        auto view = projection_view(pool, s, i, r, p);
        view.output_flags = kOutputBf16 | kOutputF32;
        view.output_bf16 = buf.output.slice(0, 2 * d.rows);
        view.output_f32 = buf.fp32.slice(0, 4 * d.rows);
        const ProjectionBuffers buffers{a.weights, a.exceptions, &input, &buf.output, &buf.fp32};
        memset(buf.output.contents(), 0xff, 2 * d.rows);
        memset(buf.fp32.contents(), 0xff, 4 * d.rows);
        if (!c) {
            report.config = "bf16";
            if (!disp.run_gemv(view, buffers, err)) return err.format();
        } else {
            const auto v = c == 1 ? scalar_control_variant()
                           : p    ? down_candidate_variant()
                                  : gate_up_candidate_variant();
            report.config = c == 1 ? "S" : p ? "D" : "G";
            report.variant = f11_gemv_variant_name(v);
            memset(buf.path.contents(), 0xff, d.rows);
            if (!disp.run_gemv_f11(view, buffers, v, &stats, err)) return err.format();
            const auto *actual = static_cast<const uint32_t *>(buf.path.contents());
            const auto check = report.paths[p][c - 1].add(expected, v.stage_words, actual);
            if (check.mismatches)
                return report.mismatch(g, word_difference("path_word", r, check.first_mismatch_group,
                                                          check.expected_word, check.actual_word));
        }
        for (int row = 0; row < d.rows; ++row) {
            uint32_t want32;
            uint16_t want16;
            memcpy(&want32, ref32 + 4 * row, 4);
            memcpy(&want16, ref16 + 2 * row, 2);
            const auto got32 = static_cast<const uint32_t *>(buf.fp32.contents())[row];
            const auto got16 = static_cast<const uint16_t *>(buf.output.contents())[row];
            if (want32 != got32) return report.mismatch(g, word_difference("projection_f32", r, row, want32, got32));
            if (want16 != got16) return report.mismatch(g, word_difference("projection_bf16", r, row, want16, got16));
        }
    }
    ++report.projections[p];
    return "";
}

inline std::string check_pool_coverage(const PoolReport &report) {
    if (report.layers != kMainLayers || report.slots != kSelectionSlots || report.bindings != 2 * kSelectionSlots ||
        report.groups != kSelectionGroups)
        return "incomplete pool";
    for (const auto &workload : report.runs)
        for (const auto &config : workload)
            for (const auto n : config)
                if (n != kSelectionGroups) return "missing traced or untraced composition";
    for (unsigned p = 0; p < 2; ++p) {
        const auto &scalar = report.paths[p][0], &candidate = report.paths[p][1];
        const uint64_t expected = kSelectionSlots * (p ? kDownRows : kGateUpRows) / 4;
        if (report.projections[p] != kSelectionSlots || scalar.staged + scalar.overflow_fallback != expected ||
            scalar.direct_by_design || candidate.direct_by_design != expected || candidate.staged ||
            candidate.overflow_fallback)
            return "incomplete projection or path coverage";
        if (report.kind == PoolKind::Forced &&
            (scalar.staged != expected / 2 || scalar.overflow_fallback != expected / 2 ||
             scalar.mixed_threadgroups != expected / 4 || scalar.max_words != 257))
            return "missing mixed fallback coverage";
    }
    return "";
}

inline std::string qualify_pool(const Dispatcher &disp, SelectionPool &pool, const SelectionManifest &groups,
                                PoolReport &report) {
    PreflightBuffers buf;
    ComputeError err;
    if (!buf.allocate(disp, err)) return err.format();
    auto error = report.sample();
    if (!error.empty()) return error;
    for (unsigned i = 0; i < groups.size(); ++i) {
        const auto &g = groups[i];
        error = run_composition(disp, pool, g, i, true, 0, true, buf, report);
        if (!error.empty()) return error;
        const auto &ref = pool.ready[i].control;
        const auto &l = ref.layout.routed_layout;
        for (unsigned r = 0; r < kRanks; ++r) {
            const auto *mid = ref.scratch.data() + ref.layout.routed + l.mid_bf16 + r * l.mid_bf16_stride;
            memcpy(data(pool.down_inputs, pool.down_slice(i, r).offset_bytes), mid, 2 * kDownK);
            if (report.kind == PoolKind::Real) {
                const auto &want = g.slots[r].down_input;
                report.at(g, "down_input", r, 1);
                report.config = "bf16";
                if (want.size() != kDownK) return "wrong manifest down input size";
                for (unsigned j = 0; j < kDownK; ++j) {
                    uint16_t got;
                    memcpy(&got, mid + j * 2, 2);
                    if (got != want[j]) return report.mismatch(g, word_difference("down_input", r, j, want[j], got));
                }
            }
            for (unsigned p = 0; p < 2; ++p) {
                error = qualify_projection(disp, pool, g, i, r, p, buf, report);
                if (!error.empty()) return error;
            }
        }
        for (bool complete : {false, true}) {
            for (unsigned c = 0; c < 5; ++c) {
                for (bool trace : {true, false}) {
                    if (complete && !c && trace) continue;  // Already used as the reference.
                    error = run_composition(disp, pool, g, i, complete, c, trace, buf, report);
                    if (!error.empty()) return error;
                }
            }
        }
        ++report.groups;
        error = report.sample();
        if (!error.empty()) return error;
    }
    report.operation = "coverage";
    report.down_inputs_sha256 = report::sha256_hex(data(pool.down_inputs), pool.down_inputs.bytes());
    return check_pool_coverage(report);
}

}  // namespace stbl::metal::compute::selection
