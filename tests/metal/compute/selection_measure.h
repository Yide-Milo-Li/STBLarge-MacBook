#pragma once

#include <chrono>

#include "selection_preflight.h"

namespace stbl::metal::compute::selection {

using TimingClock = std::chrono::steady_clock;
inline double elapsed_us(TimingClock::time_point start, TimingClock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - start).count();
}

struct TimingBuffers {
    DeviceBuffer scratch, output;
    qwen::MoeSublayerLayout layout;

    bool allocate(const Dispatcher &disp, ComputeError &err) {
        return qwen::moe_sublayer_layout(qwen::kQwen4MoeSublayerShape, qwen::kMoeTraceNone, layout, err) &&
               disp.alloc_shared(layout.total_bytes, scratch, err) &&
               disp.alloc_shared(kRanks * kVectorBytes, output, err);
    }
};

inline fixtures::ImageDifference compare_timed_words(const void *expected, const void *actual, size_t words,
                                                     const char *stage, int rank) {
    if (memcmp(expected, actual, words * 2) == 0) return {};
    for (size_t j = 0; j < words; ++j) {
        uint16_t a, b;
        memcpy(&a, static_cast<const uint8_t *>(expected) + 2 * j, 2);
        memcpy(&b, static_cast<const uint8_t *>(actual) + 2 * j, 2);
        if (a != b) return word_difference(stage, rank, j, a, b);
    }
    return {};
}

// The output poison and the entire comparison are outside the caller interval.
// Reference bytes are from the traced BF16 sublayer for this distribution.
inline fixtures::ImageDifference check_timed_output(const fixtures::SublayerImage &ref, const SelectionRequest &req,
                                                    const WorkloadSpec &w, const void *output) {
    if (w.has_gate_up && w.has_down) {
        if (w.expected_dispatches == 24) return compare_timed_words(ref.out.data(), output, kGateUpK, "out", -1);
        return compare_timed_words(ref.scratch.data() + ref.layout.routed_sum_bf16, output, kGateUpK, "routed_sum_bf16",
                                   -1);
    }
    const auto &l = ref.layout.routed_layout;
    const auto base = ref.layout.routed + (w.has_down ? l.down_bf16 : l.gate_up_bf16);
    const auto stride = w.has_down ? l.down_bf16_stride : l.gate_up_bf16_stride;
    const unsigned rows = w.has_down ? kDownRows : kGateUpRows;
    for (unsigned j = 0; j < req.count; ++j) {
        const unsigned rank = req.first + j;
        const auto *want = ref.scratch.data() + base + rank * stride;
        const auto *got = static_cast<const uint8_t *>(output) + j * 2 * rows;
        auto diff = compare_timed_words(want, got, rows, w.has_down ? "down_bf16" : "gate_up_bf16", rank);
        if (diff.found) return diff;
    }
    return {};
}

inline std::string time_projection(const Dispatcher &disp, const SelectionPool &pool, const SelectionRequest &req,
                                   unsigned i, const KernelChoice &choice, TimingBuffers &buf, TimingSample &s) {
    const auto start = TimingClock::now();
    ProjectionView views[kRanks];
    ProjectionBuffers buffers[kRanks];
    ComputeError err;
    const bool down = req.isolated_down;
    const auto *input = down ? &pool.down_inputs : &pool.inputs;
    auto lookup = TimingClock::now();
    const auto &slots = choice.packed ? pool.ready[i].packed : pool.ready[i].bf16;
    for (unsigned j = 0; j < req.count; ++j) {
        const unsigned r = req.first + j;
        if (slots[r].expert_id != req.group.routes.expert_ids[r]) return "projection slot lookup failed";
    }
    auto found = TimingClock::now();
    for (unsigned j = 0; j < req.count; ++j) {
        const unsigned r = req.first + j;
        const auto &slot = slots[r];
        const auto &a = down ? slot.down : slot.gate_up;
        auto &v = views[j];
        v = projection_view(pool, slot, i, r, down);
        v.output_bf16 = buf.output.slice(j * 2 * v.rows, 2 * v.rows);
        buffers[j] = {a.weights, a.exceptions, input, &buf.output};
    }
    const auto prepared = TimingClock::now();
    if (!disp.time_gemv_batch(views, buffers, req.count, down ? choice.down : choice.gate_up, s.commands[0], err))
        return err.format();
    s.wall_us = elapsed_us(start, TimingClock::now());
    s.lookup_us = elapsed_us(lookup, found);
    s.prepare_us = elapsed_us(start, lookup) + elapsed_us(found, prepared);
    for (unsigned j = 0; j < req.count; ++j) s.exception_bytes += views[j].exception_length;
    return "";
}

// Each encode interval includes begin_batch and encoder validation. The dispatcher
// measures commit to completion. Neither GPU time nor the nested waits are added
// to caller wall time. The first wait synchronizes the router with select_routes.
inline std::string time_chain(const Dispatcher &disp, const SelectionPool &pool, const SelectionGroup &g, unsigned i,
                              const KernelChoice &choice, bool complete, TimingBuffers &buf, TimingSample &s,
                              PoolReport &report) {
    const auto start = TimingClock::now();
    const auto &shape = qwen::kQwen4MoeSublayerShape;
    const auto bytes = complete ? buf.layout.total_bytes : buf.layout.routed_layout.total_bytes;
    const auto scratch = buf.scratch.slice(0, bytes);
    const auto input = pool.input_slice(i);
    const auto output = buf.output.slice(0, kVectorBytes);
    ComputeError err;
    CommandBatch first, last;
    qwen::RouterPlan rp;
    qwen::MoeSublayerPlan plan;
    qwen::MoeSublayerRequest sub;
    qwen::RouteSelection selected;
    auto prep_start = start;
    if (complete) {
        qwen::RouterRequest router;
        router.shape = shape;
        router.router = &pool.router[g.layer];
        router.input = &pool.inputs;
        router.input_slice = input;
        router.scratch = &buf.scratch;
        router.scratch_slice = scratch;
        const auto begin = TimingClock::now();
        if (!disp.begin_batch(first, err) || !qwen::encode_router(disp, first, router, rp, err)) return err.format();
        const auto encoded = TimingClock::now();
        if (!disp.commit(first, err) || !disp.wait(first, s.commands[0], err)) return err.format();
        const auto synced = TimingClock::now();
        const auto *logits = reinterpret_cast<const uint16_t *>(data(buf.scratch, buf.layout.logits_bf16));
        if (!qwen::select_routes(logits, shape.routed, selected, nullptr, err)) return err.format();
        prep_start = TimingClock::now();
        s.prepare_us = elapsed_us(start, begin);
        s.commands[0].encode_seconds = std::chrono::duration<double>(encoded - begin).count();
        s.select_us = elapsed_us(synced, prep_start);
    }
    const auto &routes = complete ? selected : g.routes;
    const auto lookup = TimingClock::now();
    const auto &slots = choice.packed ? pool.ready[i].packed : pool.ready[i].bf16;
    // Each preloaded group is already in rank order. Reject any other route
    // before handing the group to the encoder, which resolves IDs independently.
    for (unsigned r = 0; r < kRanks; ++r) {
        if (routes.top_k != kRanks || slots[r].expert_id != routes.expert_ids[r] ||
            f32_bits(routes.weights[r]) != f32_bits(g.routes.weights[r])) {
            const auto diff = fixtures::route_difference(g.routes, routes);
            return diff.found ? report.mismatch(g, diff) : "routed slot lookup failed";
        }
    }
    const auto found = TimingClock::now();
    const auto bind = [&](auto &req) {
        req.slots = slots.data();
        req.slot_count = slots.size();
        req.input = &pool.inputs;
        req.input_slice = input;
        req.scratch = &buf.scratch;
        req.scratch_slice = scratch;
        req.output = &buf.output;
        req.output_slice = output;
        req.gate_up_variant = choice.gate_up;
        req.down_variant = choice.down;
    };
    if (complete) {
        sub.shape = shape;
        sub.router = &pool.router[g.layer];
        sub.shared = &pool.shared[g.layer];
        bind(sub);
    } else {
        plan.routed_request.shape = shape.routed;
        bind(plan.routed_request);
    }
    const auto set = TimingClock::now();
    if (complete) {
        if (!qwen::set_routes(sub, routes, err)) return err.format();
    } else {
        for (unsigned r = 0; r < kRanks; ++r) {
            plan.routed_request.expert_ids[r] = routes.expert_ids[r];
            plan.routed_request.weights[r] = routes.weights[r];
        }
    }
    const auto begin = TimingClock::now();
    if (!disp.begin_batch(last, err)) return err.format();
    if (complete) {
        if (!qwen::encode_moe_sublayer(disp, last, sub, plan, err)) return err.format();
    } else if (!qwen::encode_routed_experts(disp, last, plan.routed_request, plan.routed, err))
        return err.format();
    const auto encoded = TimingClock::now();
    auto &command = s.commands[complete];
    if (!disp.commit(last, err) || !disp.wait(last, command, err)) return err.format();
    s.wall_us = elapsed_us(start, TimingClock::now());
    command.encode_seconds = std::chrono::duration<double>(encoded - begin).count();
    s.prepare_us += elapsed_us(prep_start, lookup) + elapsed_us(found, set);
    s.lookup_us = elapsed_us(lookup, found);
    s.set_routes_us = elapsed_us(set, begin);

    if (plan.routed_request.trace_flags || plan.routed.layout.total_bytes != buf.layout.routed_layout.total_bytes ||
        (complete && (plan.layout.total_bytes != bytes || rp.layout.total_bytes != bytes ||
                      !same_slice(rp.view.weights, sub.router->weights.weights_slice))))
        return "unexpected timed scratch layout or router binding";
    for (unsigned r = 0; r < kRanks; ++r)
        s.exception_bytes += plan.routed.gate_up[r].exception_length + plan.routed.down[r].exception_length;
    return fixtures::routed_plan_fault(plan, g.routes, slots,
                                       choice.packed ? WeightLayout::kF11K : WeightLayout::kBf16RowMajor,
                                       choice.gate_up, choice.down);
}

inline std::string measure_event(const Dispatcher &disp, const SelectionPool &pool, const SelectionManifest &groups,
                                 const SelectionEvent &e, TimingBuffers &buf, TimedWorkload &work, PoolReport &report) {
    const auto &w = workload_specs()[e.workload];
    const auto req = resolve_item(groups, w, e.item);
    const unsigned i = w.per_slot ? e.item / kRanks : e.item;
    const auto &g = req.group;
    const bool chain = w.has_gate_up && w.has_down;
    report.at(g, w.name, w.per_slot ? int(req.first) : -1, chain ? -1 : int(w.has_down));
    report.config = w.configs[e.config];
    report.traced = false;
    const KernelChoice choice(report.config.c_str());
    auto &cell = work.cells[e.config];
    TimingSample s;
    memset(buf.output.contents(), 0xff, chain ? kVectorBytes : req.count * 2 * (w.has_down ? kDownRows : kGateUpRows));
    auto error = chain ? time_chain(disp, pool, g, i, choice, e.workload == 5, buf, s, report)
                       : time_projection(disp, pool, req, i, choice, buf, s);
    if (!error.empty()) {
        // A completed command with a rejected plan is a binding fault. A
        // submission error can also occur before any output is available.
        cell.fault = report.difference.found                   ? TimingFault::Routes
                     : s.dispatches() == w.expected_dispatches ? TimingFault::Binding
                                                               : TimingFault::Submission;
        return error;
    }
    error = s.check(w);
    if (!error.empty()) {
        if (s.dispatches() != w.expected_dispatches || (e.workload == 5 && s.commands[0].dispatches != 1))
            cell.fault = TimingFault::Submission;
        return error;
    }
    const auto diff = check_timed_output(pool.ready[i].control, req, w, buf.output.contents());
    if (diff.found) {
        cell.fault = bf16_is_finite(diff.actual_bits) ? TimingFault::Output : TimingFault::Nonfinite;
        return report.mismatch(g, diff);
    }
    work.record(e, s);
    return "";
}

inline std::string measure_pool(const Dispatcher &disp, const SelectionPool &pool, const SelectionManifest &groups,
                                bool reverse, PoolReport &report, SelectionLog &completed) {
    if (!report.qualified) return "pool not qualified";
    TimingBuffers buf;
    ComputeError err;
    report.memory_check();
    if (!buf.allocate(disp, err)) return err.format();
    const unsigned count = workload_specs().size();
    for (unsigned n = 0; n < count; ++n) {
        const unsigned wi = reverse ? count - 1 - n : n;
        const auto &w = workload_specs()[wi];
        const uint64_t scratch = wi == 5 ? buf.layout.total_bytes : wi == 4 ? buf.layout.routed_layout.total_bytes : 0;
        auto &work = report.workloads.emplace_back(wi, scratch);
        const auto cycle = [&](unsigned c, bool warmup) -> std::string {
            SelectionLog events;
            append_cycle(events, unsigned(report.kind), wi, c, warmup, reverse);
            for (const auto &e : events) {
                auto error = measure_event(disp, pool, groups, e, buf, work, report);
                if (!error.empty()) {
                    report.timing_failed = true;
                    report.failed_event = e;
                    return error;
                }
                completed.push_back(e);
            }
            return report.sample();
        };
        for (unsigned c = 0; !work.ready(); ++c) {
            auto error = cycle(c, true);
            if (!error.empty()) return error;
        }
        for (unsigned c = 0; c < kSelectionCycles; ++c) {
            auto error = cycle(reverse ? kSelectionCycles - 1 - c : c, false);
            if (!error.empty()) return error;
        }
        for (const auto &cell : work.cells)
            if (cell.samples.size() != kSelectionCycles * (w.per_slot ? kSelectionSlots : kSelectionGroups))
                return "missing measured sample";
        fprintf(stderr, "PASS %s %s: %zu warmups, %u measured\n", pool_name(report.kind), w.name, work.warmup.size(),
                work.measured);
    }
    return "";
}

}  // namespace stbl::metal::compute::selection
