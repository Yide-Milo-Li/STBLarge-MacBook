#pragma STDC FP_CONTRACT OFF

// No arguments exercises a deterministic fixture. The checkpoint mode repeats
// the checks with the actual router and source weights, still without Metal.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "selection_output.h"
#include "selection_schedule.h"
#include "selection_measure.h"

namespace {
using namespace stbl::metal;
using namespace stbl::metal::compute;
using namespace stbl::metal::compute::selection;

#define REQUIRE(expr)                                                                                                  \
    do {                                                                                                               \
        if (!(expr)) return "failed at line " + std::to_string(__LINE__) + ": " #expr;                                 \
    } while (0)

std::string test_pool_inputs() {
    // Captured from phase0_bench.mm::gen_weight_bf16 with SplitMix64(1).
    const uint16_t first[] = {0xbc91, 0xbcf8, 0x3d71, 0xbe60, 0x3c49, 0x3d67, 0x3bf4, 0x3e6f};
    uint16_t low[128], high[128];
    generate_matrix(PoolKind::Phase0, 1, 4, 32, low);
    generate_matrix(PoolKind::High, 1, 4, 32, high);
    REQUIRE(std::equal(std::begin(first), std::end(first), low));
    REQUIRE(std::equal(std::begin(first), std::end(first), high));
    REQUIRE(low[110] == 0x3655 && high[110] == 0x3655);
    REQUIRE(high[10] == 0x3790 && high[12] == 0x41c9 && high[30] == 0xc386);
    unsigned changes = 0;
    for (int i = 0; i < 128; ++i) changes += low[i] != high[i];
    REQUIRE(changes == 17);
    std::set<uint64_t> seeds;
    for (unsigned i = 0; i < kSelectionSlots; ++i)
        for (unsigned p = 0; p < 2; ++p) REQUIRE(seeds.insert(matrix_seed(i, p)).second);
    std::vector<uint8_t> esc;
    for (unsigned p = 0; p < 2; ++p) {
        const int rows = p ? kDownRows : kGateUpRows, k = p ? kDownK : kGateUpK;
        std::vector<uint16_t> src(rows * k), decoded(rows * k);
        generate_matrix(PoolKind::Forced, matrix_seed(0, p), rows, k, src.data());
        std::vector<uint8_t> block(f11::expert_block_bytes(rows, k));
        const size_t start = esc.size();
        REQUIRE(f11::encode_k(src.data(), rows, k, block.data(), esc, 0));
        REQUIRE(esc.size() - start == size_t(rows / 2) * 509);
        REQUIRE(f11::records_ok_k(block.data(), rows, k, start, esc.size() - start));
        REQUIRE(f11::decode_k(block.data(), rows, k, esc.data() + start, start, esc.size() - start, decoded.data()));
        REQUIRE(src == decoded);
        auto *records = block.data() + f11::dense_bytes_k(rows, k);
        std::vector<uint32_t> predicted;
        ComputeError ce;
        REQUIRE(f11_k_group_stage_words(records, rows, 0, predicted, ce));
        REQUIRE(forced_records_ok(records, rows, predicted));
        records[0] ^= 1;
        REQUIRE(!forced_records_ok(records, rows, predicted));
        std::vector<uint32_t> observed = predicted;
        for (size_t i = 1; i < observed.size(); i += 2) observed[i] |= kF11PathDirectBit;
        PathTotals scalar, direct;
        REQUIRE(!scalar.add(predicted, 256, observed.data()).mismatches);
        REQUIRE(scalar.mixed_threadgroups == predicted.size() / 4 && scalar.staged == predicted.size() / 2);
        REQUIRE(scalar.overflow_fallback == scalar.staged && !scalar.direct_by_design);
        observed[3] ^= 1;
        REQUIRE(scalar.add(predicted, 256, observed.data()).first_mismatch_group == 3);
        observed[3] ^= 1;
        REQUIRE(direct.add(predicted, 0, observed.data()).mismatches == predicted.size() / 2);
        for (auto &word : observed) word |= kF11PathDirectBit;
        REQUIRE(!direct.add(predicted, 0, observed.data()).mismatches);
        REQUIRE(direct.direct_by_design == predicted.size() && !direct.overflow_fallback && !direct.staged);
    }
    MemorySample start;
    start.pressure = 1;
    auto now = start;
    ++now.pageins;
    REQUIRE(!memory_pressure(start, now));
    ++now.swapouts;
    REQUIRE(memory_pressure(start, now));
    now = start;
    now.pressure = 2;
    REQUIRE(memory_pressure(start, now));
    return "";
}

std::string test_preflight_failures() {
    SelectionGroup g;
    g.layer = 9;
    g.input = 1;
    g.routes.expert_ids[3] = 17;
    PoolReport report(PoolKind::Forced);
    report.at(g, "complete_sublayer");
    fixtures::SublayerImage control;
    ComputeError err;
    REQUIRE(qwen::moe_sublayer_layout(control.shape, kFullTrace, control.layout, err));
    control.scratch.resize(control.layout.total_bytes);
    control.out.resize(kGateUpK);
    REQUIRE(validate_control(g, control, report).empty());
    const auto &l = control.layout.routed_layout;
    const auto offset = control.layout.routed + l.down_f32 + 3 * l.down_f32_stride + 7 * 4;
    memset(control.scratch.data() + offset, 0xff, 4);
    REQUIRE(!validate_control(g, control, report).empty());
    REQUIRE(report.difference.stage == "routed_down_f32" && report.difference.actual_bits == UINT32_MAX);
    REQUIRE(report.layer == 9 && report.input == 1 && report.rank == 3 && report.expert == 17 &&
            report.projection == 1 && report.difference.element == 7);
    json_strict::JsonValue root;
    std::string error;
    REQUIRE(json_strict::parse(report.json(), root, error));
    const auto *pf = root.find("preflight");
    REQUIRE(pf && pf->find("first_failure"));
    const auto *expected = pf->find("first_failure")->find("expected_bits");
    REQUIRE(report.invalid_control && expected && expected->is_null());
    memset(control.scratch.data() + offset, 0, 4);
    control.layout.routed_layout.terms_bf16 = qwen::kNoScratchRegion;
    REQUIRE(!validate_control(g, control, report).empty());

    PoolReport full(PoolKind::Forced);
    full.layers = kMainLayers;
    full.slots = kSelectionSlots;
    full.groups = kSelectionGroups;
    full.bindings = 2 * kSelectionSlots;
    for (auto &workload : full.runs)
        for (auto &config : workload) config[0] = config[1] = kSelectionGroups;
    for (unsigned p = 0; p < 2; ++p) {
        full.projections[p] = kSelectionSlots;
        const uint64_t n = kSelectionSlots * (p ? kDownRows : kGateUpRows) / 4;
        full.paths[p][0] = {n / 2, 0, n / 2, n / 4, 257};
        full.paths[p][1] = {0, n, 0, 0, 257};
    }
    REQUIRE(check_pool_coverage(full).empty());
    --full.runs[1][2][0];
    REQUIRE(!check_pool_coverage(full).empty());
    ++full.runs[1][2][0];
    --full.paths[1][0].mixed_threadgroups;
    REQUIRE(!check_pool_coverage(full).empty());
    ++full.paths[1][0].mixed_threadgroups;
    --full.bindings;
    REQUIRE(!check_pool_coverage(full).empty());
    return "";
}

std::string test_timing() {
    const auto &specs = workload_specs();
    TimedWorkload work(5, 69136);
    for (auto &cell : work.cells) {
        for (int i = 0; i < 3; ++i) cell.warmup.add(12500);
        REQUIRE(!cell.warmup.ready());
        cell.warmup.add(12499);
        REQUIRE(!cell.warmup.ready());
        REQUIRE(!work.ready());
        cell.warmup.add(1);
    }
    REQUIRE(work.ready());
    WarmupBudget few{3, 50000};
    REQUIRE(!few.ready());
    const LogicalPayload full(specs[5], true), raw(specs[5], false), down(specs[3], true);
    REQUIRE(full.routed == 8 * kRawStride && full.packed == 8 * kPackedStride);
    REQUIRE(full.resident == 7344128 && full.padding == 12288);
    REQUIRE(!raw.packed && full.gbps(100) == raw.gbps(100));
    REQUIRE(down.packed == 8 * kDownPackedBytes && down.routed == 16777216 && !down.resident && !down.padding);
    REQUIRE(full.gbps(100) == (8 * kRawStride + 7356416) / 100000.0);
    TimingSample s;
    s.commands[0] = {1, 5e-6, 9e-6, 1e-6};
    s.commands[1] = {23, 35e-6, 38e-6, 2e-6};
    s.wall_us = 55;
    s.prepare_us = 1;
    s.lookup_us = 1;
    s.select_us = 2;
    s.set_routes_us = 1;
    REQUIRE(s.check(specs[5]).empty() && s.gpu_us() == 40 && s.dispatches() == 24);
    REQUIRE(!s.check(specs[4]).empty());
    work.record({0, 5, 1, 10, 4, false}, s);
    REQUIRE(work.measured == 1 && work.cells[4].samples.front().item == 10);
    s.wall_us -= 1;
    REQUIRE(!s.check(specs[5]).empty());
    s.wall_us += 1;
    s.commands[1].dispatches = 22;
    REQUIRE(!s.check(specs[5]).empty());
    s.commands[1].dispatches = 23;
    s.commands[0].gpu_seconds = 0;
    REQUIRE(!s.check(specs[5]).empty());
    s.commands[0].gpu_seconds = INFINITY;
    REQUIRE(!s.check(specs[5]).empty());

    SelectionGroup g;
    fixtures::SublayerImage ref;
    ComputeError err;
    REQUIRE(qwen::moe_sublayer_layout(ref.shape, kFullTrace, ref.layout, err));
    ref.scratch.resize(ref.layout.total_bytes);
    ref.out.resize(kGateUpK);
    const auto &l = ref.layout.routed_layout;
    ref.scratch[ref.layout.routed + l.down_bf16 + 7 * l.down_bf16_stride + 6] = 9;
    std::vector<uint16_t> words(kRanks * kDownRows);
    auto d = check_timed_output(ref, {g, 0, kRanks, true}, specs[3], words.data());
    REQUIRE(d.found && d.rank == 7 && d.element == 3 && d.expected_bits == 9);
    words[3] = 9;
    REQUIRE(!check_timed_output(ref, {g, 7, 1, true}, specs[1], words.data()).found);
    ref.scratch[ref.layout.routed_sum_bf16 + 6] = 9;
    REQUIRE(!check_timed_output(ref, {g, 0, kRanks, false}, specs[4], words.data()).found);
    REQUIRE(check_timed_output(ref, {g, 0, kRanks, false}, specs[5], words.data()).found);

    // Preserve completed observations and quarantine a timed failure even
    // when all preflight checks succeeded and no later pool could run.
    PoolReport result(PoolKind::Real);
    result.qualified = true;
    result.at(g, "complete_sublayer");
    result.config = "GD";
    result.traced = false;
    result.timing_failed = true;
    result.failed_event = {0, 5, 1, 11, 4, false};
    result.mismatch(g, word_difference("out", -1, 3, 0, 9));
    work.cells[4].fault = TimingFault::Output;
    result.workloads.push_back(std::move(work));
    json_strict::JsonValue doc;
    std::string error;
    REQUIRE(json_strict::parse("{\"pools\":[" + result.json() + "]}", doc, error));
    const auto &pool = doc.find("pools")->arr_val.at(0);
    REQUIRE(pool.find("preflight")->find("first_failure")->is_null());
    REQUIRE(pool.find("timing_failure")->find("item")->u64_val == 11);
    const auto &failed = pool.find("workloads")->arr_val.at(0).find("configs")->arr_val.at(4);
    REQUIRE(failed.find("summary")->is_null() && failed.find("samples")->arr_val.size() == 1);
    bool blocked = false;
    std::vector<Issue> issues;
    std::vector<std::string> controls, candidates;
    REQUIRE(stbl::metal::compute::selection::detail::collect_faults(doc, issues, blocked, controls, candidates));
    REQUIRE(!blocked && controls.empty() && candidates == std::vector<std::string>({"G", "D"}));
    return "";
}

// The counters of a pool that passed every coverage check.
PoolReport covered_pool(PoolKind kind) {
    PoolReport r(kind);
    r.layers = kMainLayers;
    r.slots = kSelectionSlots;
    r.groups = kSelectionGroups;
    r.bindings = 2 * kSelectionSlots;
    for (auto &workload : r.runs)
        for (auto &config : workload) config[0] = config[1] = kSelectionGroups;
    for (unsigned p = 0; p < 2; ++p) {
        r.projections[p] = kSelectionSlots;
        const uint64_t n = kSelectionSlots * (p ? kDownRows : kGateUpRows) / 4;
        if (kind == PoolKind::Forced)
            r.paths[p][0] = {n / 2, 0, n / 2, n / 4, 257};
        else
            r.paths[p][0] = {n, 0, 0, 0, 200};
        r.paths[p][1] = {0, n, 0, 0, r.paths[p][0].max_words};
    }
    return r;
}

// The sample checks, output comparisons and report fields that test_timing
// leaves untouched.
std::string test_timing_guards() {
    const auto &specs = workload_specs();
    REQUIRE(!KernelChoice("bf16").packed && KernelChoice("S").packed);
    const KernelChoice gs("GS"), gate("G"), down("D");
    REQUIRE(f11_gemv_variant_name(gs.gate_up) == "dec4w_s0" && f11_gemv_variant_name(gs.down) == "scalar_s256");
    REQUIRE(f11_gemv_variant_name(gate.gate_up) == "dec4w_s0" && f11_gemv_variant_name(gate.down) == "scalar_s256");
    REQUIRE(f11_gemv_variant_name(down.gate_up) == "scalar_s256" && f11_gemv_variant_name(down.down) == "dec4b_s0");
    // A single GEMV reads one slot of one projection. Only the complete sublayer reads residents.
    const LogicalPayload single(specs[0], true), routes(specs[4], true);
    REQUIRE(single.routed == kGateUpRawBytes && single.packed == kGateUpPackedBytes);
    REQUIRE(routes.routed == 8 * kRawStride && !routes.resident && !routes.padding);

    TimingSample s;
    s.commands[0] = {18, 40e-6, 45e-6, 3e-6};
    s.wall_us = 60;
    REQUIRE(s.check(specs[4]).empty());
    using Fault = void (*)(TimingSample &);
    const Fault faults[] = {
        [](TimingSample &t) { t.commands[0].dispatches = 17; },
        [](TimingSample &t) { t.lookup_us = -1; },
        [](TimingSample &t) { t.prepare_us = NAN; },
        // One command buffer ran, so a second duration belongs to no submission.
        [](TimingSample &t) { t.commands[1].wall_seconds = 1e-6; },
        [](TimingSample &t) { t.commands[0].wall_seconds = 0; },
        [](TimingSample &t) { t.commands[0].encode_seconds = 0; },
        // Durations below the tolerance of the interval sum still need a positive wall time.
        [](TimingSample &t) {
            t.commands[0] = {18, 1e-13, 1e-13, 1e-13};
            t.wall_us = 0;
        },
    };
    for (const auto fault : faults) {
        auto bad = s;
        fault(bad);
        REQUIRE(!bad.check(specs[4]).empty());
    }

    // Warmup feeds the budget and its own log. Measured visits are numbered across configs.
    TimedWorkload work(4, 57344);
    work.record({0, 4, 0, 3, 1, true}, s);
    REQUIRE(work.cells[1].warmup.count == 1 && work.cells[1].warmup.wall_us == 60 && work.warmup.size() == 1);
    REQUIRE(!work.measured && work.cells[1].samples.empty());
    s.commands[0].gpu_seconds = 20e-6;
    work.record({0, 4, 1, 3, 1, false}, s);
    s.commands[0].gpu_seconds = 40e-6;
    work.record({0, 4, 1, 5, 1, false}, s);
    work.record({0, 4, 1, 3, 0, false}, s);
    REQUIRE(work.cells[1].samples[1].cycle == 1 && work.cells[1].samples[1].event_index == 1 &&
            work.cells[0].samples[0].event_index == 2);
    std::ostringstream js;
    js << std::setprecision(17);
    work.write(js);
    json_strict::JsonValue doc;
    std::string error;
    REQUIRE(json_strict::parse(js.str(), doc, error));
    REQUIRE(doc.find("unique_items")->u64_val == kSelectionGroups && doc.find("warmup_events")->arr_val.size() == 1);
    const auto &cells = doc.find("configs")->arr_val;
    REQUIRE(cells[0].find("gate_up_variant")->is_null() && cells[0].find("preflight_paths")->arr_val.empty() &&
            cells[0].find("packed_bytes")->u64_val == 0);
    const auto &paths = cells[2].find("preflight_paths")->arr_val;  // GS reads the candidate's gate/up counts.
    REQUIRE(paths.size() == 2 && paths[0].str_val == "preflight.projections[0].paths[1]" &&
            paths[1].str_val == "preflight.projections[1].paths[0]");
    const auto *summary = cells[1].find("summary");
    const double low = 20e-6 * 1e6, high = 40e-6 * 1e6;
    double p50 = 0, p95 = 0, commit = 0;
    REQUIRE(summary->find("gpu_us")->find("p50")->get_f64(p50) && summary->find("gpu_us")->find("p95")->get_f64(p95) &&
            summary->find("commit_wall_us")->find("p50")->get_f64(commit));
    REQUIRE(p50 == low + (high - low) * .5 && p95 == low + (high - low) * .95 && commit == 45e-6 * 1e6);
    REQUIRE(!summary->find("router_commit_wall_us") && !summary->find("select_routes_us"));
    TimedWorkload complete(5, 69136);
    TimingSample two;
    two.commands[0] = {1, 5e-6, 9e-6, 1e-6};
    two.commands[1] = {23, 35e-6, 38e-6, 2e-6};
    two.wall_us = 60;
    complete.record({0, 5, 0, 0, 0, false}, two);
    std::ostringstream sublayer;
    complete.write(sublayer);
    json_strict::JsonValue full;
    REQUIRE(json_strict::parse(sublayer.str(), full, error));
    summary = full.find("configs")->arr_val[0].find("summary");
    REQUIRE(summary->find("router_commit_wall_us") && summary->find("select_routes_us") &&
            summary->find("set_routes_us"));

    // Each fault names the one count the evaluator reads. A nonfinite word is also a wrong word.
    const struct {
        TimingFault fault;
        const char *counted;
    } kinds[] = {{TimingFault::None, ""},
                 {TimingFault::Submission, ""},
                 {TimingFault::Binding, "binding_errors"},
                 {TimingFault::Routes, "route_mismatches"},
                 {TimingFault::Output, "bf16_diffs"},
                 {TimingFault::Nonfinite, "nonfinite"}};
    for (const auto &kind : kinds) {
        TimingCell cell;
        cell.fault = kind.fault;
        std::ostringstream out;
        cell.write(out, specs[0], 1);
        json_strict::JsonValue written;
        REQUIRE(json_strict::parse(out.str(), written, error));
        const auto *exact = written.find("exactness");
        bool qualified = false;
        REQUIRE(exact->find("qualified")->get_bool(qualified) && qualified == (kind.fault == TimingFault::None));
        for (const char *key :
             {"f32_diffs", "bf16_diffs", "nonfinite", "route_mismatches", "binding_errors", "path_mismatches"}) {
            const bool counted = !strcmp(key, kind.counted) ||
                                 (kind.fault == TimingFault::Nonfinite && !strcmp(key, "bf16_diffs"));
            REQUIRE(exact->find(key)->u64_val == counted);
        }
        REQUIRE(written.find("summary")->is_null());
    }

    PoolReport pool(PoolKind::Real);
    json_strict::JsonValue untimed, failed;
    REQUIRE(json_strict::parse(pool.json(), untimed, error));
    REQUIRE(untimed.find("workloads")->is_null() && !untimed.find("timing_failure"));
    pool.qualified = true;
    pool.workloads.emplace_back(4, 57344);
    pool.timing_failed = true;
    pool.failed_event = {0, 4, 2, 9, 1, true};
    REQUIRE(json_strict::parse(pool.json(), failed, error));
    const auto *failure = failed.find("timing_failure");
    bool warmup = false;
    REQUIRE(failure->find("warmup")->get_bool(warmup) && warmup && failure->find("cycle")->u64_val == 2 &&
            failure->find("item")->u64_val == 9);

    // Eight gate/up results lie one after another, each as long as its own row count.
    SelectionGroup g;
    fixtures::SublayerImage ref;
    ComputeError err;
    REQUIRE(qwen::moe_sublayer_layout(ref.shape, kFullTrace, ref.layout, err));
    ref.scratch.resize(ref.layout.total_bytes);
    ref.out.resize(kGateUpK);
    const auto &l = ref.layout.routed_layout;
    ref.scratch[ref.layout.routed + l.gate_up_bf16 + 5 * l.gate_up_bf16_stride + 2 * (kGateUpRows - 1)] = 7;
    std::vector<uint16_t> words(kRanks * kGateUpRows);
    const auto diff = check_timed_output(ref, {g, 0, kRanks, false}, specs[2], words.data());
    REQUIRE(diff.found && diff.stage == "gate_up_bf16" && diff.rank == 5 && diff.element == kGateUpRows - 1 &&
            diff.expected_bits == 7);
    words[5 * kGateUpRows + kGateUpRows - 1] = 7;
    REQUIRE(!check_timed_output(ref, {g, 0, kRanks, false}, specs[2], words.data()).found);
    return "";
}

// One case per condition that pool qualification relies on and the tests
// above leave untouched.
std::string test_pool_guards() {
    // The forced generator advances its seed by one per word. Seeds closer
    // than a matrix would give two matrices shifted copies of one stream.
    std::vector<uint64_t> seeds;
    for (unsigned i = 0; i < kSelectionSlots; ++i)
        for (unsigned p = 0; p < 2; ++p) seeds.push_back(matrix_seed(i, p));
    std::sort(seeds.begin(), seeds.end());
    for (size_t i = 0; i < seeds.size(); ++i)
        REQUIRE(seeds[(i + 1) % seeds.size()] - seeds[i] >= uint64_t(kGateUpRows) * kGateUpK);

    // Captured outlier counts. The first 128 words cannot tell 0.015 from 0.02.
    uint16_t words[64 * 256];
    const auto outliers = [&](PoolKind kind) {
        generate_matrix(kind, 1, 64, 256, words);
        return std::count_if(std::begin(words), std::end(words), [](uint16_t w) {
            const unsigned exponent = (w >> 7) & 0xff;
            return exponent < 118 || exponent > 124;
        });
    };
    REQUIRE(outliers(PoolKind::Phase0) == 259 && outliers(PoolKind::High) == 1667);

    const int rows = 32, k = kDownK;
    std::vector<uint16_t> src(rows * k);
    generate_matrix(PoolKind::Forced, matrix_seed(0, 1), rows, k, src.data());
    std::vector<uint8_t> block(f11::expert_block_bytes(rows, k)), esc;
    REQUIRE(f11::encode_k(src.data(), rows, k, block.data(), esc, 0));
    auto *records = block.data() + f11::dense_bytes_k(rows, k);
    std::vector<uint32_t> predicted;
    ComputeError ce;
    REQUIRE(f11_k_group_stage_words(records, rows, 0, predicted, ce));
    REQUIRE(forced_records_ok(records, rows, predicted));
    auto *count = records + 5 * f11::kRecK + offsetof(f11::RecK, n);
    *count ^= 1;  // One row trades its 255 exceptions for 254.
    REQUIRE(!forced_records_ok(records, rows, predicted));
    *count ^= 1;
    ++predicted[1];
    REQUIRE(!forced_records_ok(records, rows, predicted));
    --predicted[1];
    // Half a threadgroup cannot hold both a staged and an overflowing pair.
    REQUIRE(!forced_records_ok(records, 8, {predicted[0], predicted[1]}));
    auto observed = predicted;
    for (auto &word : observed) word |= kF11PathDirectBit;
    PathTotals direct;
    REQUIRE(!direct.add(predicted, 0, observed.data()).mismatches);
    REQUIRE(!direct.mixed_threadgroups && direct.max_words == 257);

    const auto pool = covered_pool;
    REQUIRE(check_pool_coverage(pool(PoolKind::High)).empty() && check_pool_coverage(pool(PoolKind::Forced)).empty());
    using Fault = void (*)(PoolReport &);
    const Fault faults[] = {
        [](PoolReport &r) { --r.layers; },
        [](PoolReport &r) { --r.slots; },
        [](PoolReport &r) { --r.groups; },
        [](PoolReport &r) { --r.projections[0]; },
        [](PoolReport &r) { --r.paths[0][0].staged; },
        [](PoolReport &r) { ++r.paths[1][0].direct_by_design; },
        [](PoolReport &r) { --r.paths[0][1].direct_by_design; },
        [](PoolReport &r) { ++r.paths[1][1].staged; },
        [](PoolReport &r) { ++r.paths[1][1].overflow_fallback; },
        // A pool that never overflowed is not the forced one.
        [](PoolReport &r) { r.kind = PoolKind::Forced; },
    };
    for (const auto fault : faults) {
        auto r = pool(PoolKind::High);
        fault(r);
        REQUIRE(!check_pool_coverage(r).empty());
    }
    auto forced = pool(PoolKind::Forced);
    ++forced.paths[0][0].staged;
    --forced.paths[0][0].overflow_fallback;
    REQUIRE(!check_pool_coverage(forced).empty());
    forced = pool(PoolKind::Forced);
    forced.paths[1][0].max_words = forced.paths[1][1].max_words = 256;
    REQUIRE(!check_pool_coverage(forced).empty());

    SelectionGroup g;
    PoolReport report(PoolKind::Real);
    fixtures::SublayerImage control;
    REQUIRE(qwen::moe_sublayer_layout(control.shape, kFullTrace, control.layout, ce));
    control.scratch.resize(control.layout.total_bytes);
    control.out.resize(kGateUpK);
    const auto &l = control.layout;
    const auto &routed = l.routed_layout;
    // A BF16 infinity, a sigmoid above one and a nonfinite value of the shared
    // expert. Only a routed gate/up or down stage names a projection.
    const struct {
        uint64_t offset;
        uint32_t bits;
        unsigned bytes;
        const char *stage;
        int rank;
    } invalid[] = {
        {l.routed + routed.mid_bf16 + 2 * routed.mid_bf16_stride + 10, 0x7f80, 2, "routed_mid_bf16", 2},
        {l.sig_f32, 0x3f800001, 4, "sig_f32", -1},
        {l.shared_down_f32 + 12, 0x7f800000, 4, "shared_down_f32", -1},
    };
    for (const auto &bad : invalid) {
        memcpy(control.scratch.data() + bad.offset, &bad.bits, bad.bytes);
        report.at(g, "complete_sublayer");
        REQUIRE(!validate_control(g, control, report).empty());
        REQUIRE(report.difference.stage == bad.stage && report.invalid_control && report.rank == bad.rank &&
                report.projection == -1);
        memset(control.scratch.data() + bad.offset, 0, bad.bytes);
    }
    control.out[9] = 0x7fc0;
    REQUIRE(!validate_control(g, control, report).empty() && report.difference.stage == "out");
    control.out[9] = 0;
    REQUIRE(validate_control(g, control, report).empty());

    // An untraced image tiles its scratch and holds no nonfinite word, but it
    // has none of the FP32 stages the projections are checked against.
    fixtures::SublayerImage plain;
    REQUIRE(qwen::moe_sublayer_layout(plain.shape, 0, plain.layout, ce));
    plain.scratch.resize(plain.layout.total_bytes);
    plain.out.resize(kGateUpK);
    REQUIRE(!validate_control(g, plain, report).empty());
    fixtures::ImageDifference layout;
    REQUIRE(fixtures::first_image_difference(control, plain, {}, {}, layout) && !layout.located);
    REQUIRE(!layout.text.empty() && report.mismatch(g, layout) == "comparison failed at layout: " + layout.text);

    MemorySample start;
    start.pressure = 1;
    start.recommended_bytes = 8;
    auto now = start;
    ++now.swapins;
    REQUIRE(memory_pressure(start, now));
    now = start;
    now.device_bytes = 8;
    REQUIRE(!memory_pressure(start, now));
    now.device_bytes = 9;
    REQUIRE(memory_pressure(start, now));
    return "";
}

std::string fixture(SelectionManifest &groups) {
    // All layers share the same eight IDs. Only odd layers have a disjoint
    // second input. Choosing by expert ID alone would discard 368 valid slots.
    const auto router = [](SelectionGroup &g) -> std::string {
        g.routes.top_k = kRanks;
        for (uint32_t r = 0; r < kRanks; ++r) {
            g.routes.expert_ids[r] = r + (g.input && g.layer % 2 ? kRanks : 0);
            g.routes.weights[r] = 0.125f;
        }
        return "";
    };
    auto err = choose_groups(router, groups);
    if (!err.empty()) return err;
    // The physical order is frozen with the manifest and must not follow rank order.
    REQUIRE(groups[0].slots[0].physical == 17 && groups[0].slots[1].physical == 118 &&
            groups.back().slots.back().physical == 300);
    for (uint32_t i = 0; i < groups.size(); ++i) {
        auto &g = groups[i];
        REQUIRE(g.layer == (i < 40 ? i : 2 * (i - 40) + 1));
        for (uint32_t r = 0; r < kRanks; ++r) {
            auto &s = g.slots[r];
            s.down_input.assign(kDownK, f32_to_bf16_rne(float(r + 1)));
            auto &d = s.expert;
            d.group_layer = g.layer;
            d.expert = g.routes.expert_ids[r];
            d.slot_range = {g.layer, d.expert * kPackedStride, kPackedStride};
            d.projections.resize(2);
            for (uint32_t p = 0; p < 2; ++p) {
                auto &a = d.projections[p];
                a.projection_index = p;
                a.rows = p ? kDownRows : kGateUpRows;
                a.k = p ? kDownK : kGateUpK;
                a.relative_offset = p ? kGateUpPackedBytes : 0;
                a.packed_bytes = p ? kDownPackedBytes : kGateUpPackedBytes;
                a.packed_range = {g.layer, d.slot_range.offset + a.relative_offset, a.packed_bytes};
                a.source_range.length = a.raw_bf16_bytes = 2ull * a.rows * a.k;
            }
        }
    }
    SelectionManifest bad;
    REQUIRE(!choose_groups(
                 [&](SelectionGroup &g) {
                     router(g);
                     g.routes.expert_ids[1] = g.routes.expert_ids[0];
                     return std::string{};
                 },
                 bad)
                 .empty());
    REQUIRE(!choose_groups(
                 [&](SelectionGroup &g) {
                     router(g);
                     if (g.input) g.routes.expert_ids[0] = 0;
                     return std::string{};
                 },
                 bad)
                 .empty());
    // A second input is compared with its own layer. Every later layer here is disjoint
    // from layer 0, yet only the odd ones are disjoint from their own first input.
    REQUIRE(choose_groups(
                [&](SelectionGroup &g) {
                    router(g);
                    if (g.layer)
                        for (uint32_t r = 0; r < kRanks; ++r) g.routes.expert_ids[r] += 2 * kRanks;
                    return std::string{};
                },
                bad)
                .empty());
    REQUIRE(bad[kMainLayers].layer == 1 && bad[kMainLayers + 1].layer == 3);
    return check_placement(groups);
}

std::string test_inputs(const SelectionManifest &groups) {
    for (uint32_t i = 0; i < kSelectionGroups; ++i) {
        const auto &g = groups[i];
        REQUIRE(g.x == make_dense_bf16_vec(kGateUpK, fixtures::sublayer_input_seed(1, g.layer, g.input)));
        for (const auto &w : workload_specs()) {
            for (uint32_t r = 0; r < kRanks; ++r) {
                const auto req = resolve_item(groups, w, w.per_slot ? i * kRanks + r : i);
                REQUIRE(&req.group == &g && req.count == (w.per_slot ? 1u : kRanks));
                REQUIRE(req.first == (w.per_slot ? r : 0));
                const auto &x = req.input(w.per_slot ? 0 : r);
                REQUIRE(&x == (w.has_gate_up ? &g.x : &g.slots[r].down_input));
                REQUIRE(x.size() == size_t(w.has_gate_up ? kGateUpK : kDownK));
            }
        }
    }
    std::vector<uint16_t> matrix(kGateUpRawBytes / 2, 0), x(kGateUpK, 0), mid;
    x[0] = matrix[0] = f32_to_bf16_rne(1);
    matrix[kDownK * kGateUpK] = f32_to_bf16_rne(2);
    REQUIRE(prepare_down_input(matrix, x, mid).empty());
    REQUIRE(mid.size() == kDownK && mid[0] == 0x3fbb && mid[1] == 0);
    matrix[0] = 0x7f80;
    REQUIRE(!prepare_down_input(matrix, x, mid).empty());
    return "";
}

std::string test_distances(const SelectionManifest &groups) {
    // A 128-slot rotation fails even when the same intervening ranges
    // are touched repeatedly.
    const auto &eight = workload_specs()[3];
    PackedHistory small;
    for (unsigned pass = 0; pass < 4; ++pass) {
        for (unsigned i = pass ? 1 : 0; i < 16; ++i) small.visit(resolve_item(groups, eight, i), kDownPackedBytes);
    }
    const auto distance = small.visit(resolve_item(groups, eight, 0), kDownPackedBytes);
    REQUIRE(distance == 120 * kDownPackedBytes && distance < kMinReuseDistanceBytes);
    // An eight-way request is as close as its most recently read rank. After the sixteen
    // slots of two groups are read singly, only the second group lies behind group 0's last rank.
    const auto &single = workload_specs()[1];
    PackedHistory ranks;
    for (unsigned i = 0; i < 2 * kRanks; ++i) ranks.visit(resolve_item(groups, single, i), kDownPackedBytes);
    REQUIRE(ranks.visit(resolve_item(groups, eight, 0), kDownPackedBytes) == kRanks * kDownPackedBytes);
    for (bool reverse : {false, true}) {
        for (const auto &w : workload_specs()) {
            const uint32_t n = w.per_slot ? kSelectionSlots : kSelectionGroups;
            PackedHistory history;
            for (uint32_t i = 0; i < n; ++i) {
                auto req = resolve_item(groups, w, reverse ? n - 1 - i % n : i % n);
                REQUIRE(history.visit(req, kDownPackedBytes) == UINT64_MAX);
            }
            const auto first = resolve_item(groups, w, reverse ? n - 1 : 0);
            REQUIRE(history.visit(first, kDownPackedBytes) == (w.per_slot ? 383 : 376) * kDownPackedBytes);
        }
    }
    return "";
}

std::string test_faults(SelectionManifest groups) {
    const auto forward = selection_schedule(false);
    auto log = forward;
    ScheduleAudit audit;
    auto reject = [&](const char *reason) {
        return audit_schedule(groups, log, false, audit).find(reason) != std::string::npos;
    };
    log[1].item = log[0].item;  // Old variant loop on the same item.
    REQUIRE(reject("reuse below"));
    for (size_t pos : {576u, 1152u, 2304u}) {  // Pass, warmup to measurement, cycle.
        log = forward;
        REQUIRE(log[pos].config != 0 && log[pos - 2].config != 0);
        log[pos].item = log[pos - 2].item;
        REQUIRE(reject("reuse below"));
    }
    // One history spans the workloads of a pool. The first eight-way gate/up request
    // may not take the group whose slots the single gate/up workload read last.
    log = forward;
    const size_t eight_way = 2 * 3 * 3 * kSelectionSlots;  // Two single workloads, three cycles, three events a slot.
    REQUIRE(log[eight_way].workload == 2 && log[eight_way].item == 0 && log[eight_way].config != 0);
    log[eight_way].item = kSelectionGroups - 1;
    REQUIRE(reject("reuse below"));
    log = forward;
    log.erase(log.begin() + 2);  // Missing BF16.
    REQUIRE(reject("unpaired"));
    log = forward;
    log[1].config = log[0].config;
    REQUIRE(reject("unpaired"));
    log = forward;
    log.pop_back();
    REQUIRE(reject("incomplete"));
    log = forward;
    log.push_back(log.back());
    REQUIRE(reject("extra"));
    log = selection_schedule(false, 0);
    REQUIRE(reject("warmup"));
    log = forward;
    REQUIRE(!audit_schedule(groups, log, true, audit).empty());
    auto &slot = groups[0].slots[0];
    const auto saved = slot;
    slot.physical = groups.back().slots.back().physical;
    REQUIRE(reject("aliased"));
    slot = saved;
    groups[1].slots[0].expert.slot_range = slot.expert.slot_range;
    REQUIRE(reject("aliased store"));
    groups[1].slots[0].expert.slot_range.file_id = 1;
    slot.expert.projections[1].packed_range = slot.expert.projections[0].packed_range;
    REQUIRE(reject("overlapping"));
    slot = saved;
    slot.expert.projections[1].relative_offset -= 16;
    REQUIRE(reject("overlapping"));
    slot = saved;
    slot.expert.group = weights::ExpertGroup::kMtp;
    REQUIRE(reject("key"));
    slot = saved;
    slot.expert.group_layer = 1;
    REQUIRE(reject("key"));
    slot = saved;
    groups[0].routes.expert_ids[1] = groups[0].slots[1].expert.expert = slot.expert.expert;
    REQUIRE(reject("key"));
    groups.resize(16);
    REQUIRE(reject("48 groups"));
    return "";
}

std::string check_both_orders(const SelectionManifest &groups, std::string &manifest) {
    auto err = test_inputs(groups);
    if (!err.empty()) return err;
    err = test_distances(groups);
    if (!err.empty()) return err;
    auto a = selection_schedule(false);
    auto b = selection_schedule(true, 2);
    ScheduleAudit first, second;
    err = audit_schedule(groups, a, false, first);
    if (!err.empty()) return err;
    err = audit_schedule(groups, b, true, second);
    if (!err.empty()) return err;
    REQUIRE(first.measured == 24576 && first.warmup == 12288);
    REQUIRE(second.measured == first.measured && second.warmup == 2 * first.warmup);
    REQUIRE(first.gate_up == 376 * kGateUpPackedBytes && first.down == 376 * kDownPackedBytes);
    REQUIRE(first.gate_up == second.gate_up && first.down == second.down);
    // The generator and the audit both place one BF16 after every M F11 visits.
    for (const auto &w : workload_specs())
        REQUIRE((w.per_slot ? kSelectionSlots : kSelectionGroups) % (w.configs.size() - 1) == 0);
    // The identity covers the measured order alone: more warmup keeps it, the other order changes it.
    REQUIRE(schedule_sha256(a) == schedule_sha256(selection_schedule(false, 3)));
    REQUIRE(schedule_sha256(a) != schedule_sha256(b));
    for (auto *log : {&a, &b}) {
        log->erase(std::remove_if(log->begin(), log->end(), [](const SelectionEvent &e) { return e.warmup; }),
                   log->end());
    }
    REQUIRE(std::equal(a.begin(), a.end(), b.rbegin(), b.rend()));
    // Count independently of the generator and its inverse. Each (pool,
    // workload, config, cycle, item) must occur exactly once.
    std::vector<unsigned> visits;
    size_t cursor = 0;
    for (uint32_t p = 0; p < kNumRequiredPools; ++p) {
        for (uint32_t wi = 0; wi < workload_specs().size(); ++wi) {
            const auto &w = workload_specs()[wi];
            const size_t n = w.per_slot ? kSelectionSlots : kSelectionGroups;
            visits.assign(n * kSelectionCycles * w.configs.size(), 0);
            while (cursor < a.size() && a[cursor].pool == p && a[cursor].workload == wi) {
                const auto &e = a[cursor++];
                ++visits.at((e.config * kSelectionCycles + e.cycle) * n + e.item);
            }
            REQUIRE(std::all_of(visits.begin(), visits.end(), [](unsigned count) { return count == 1; }));
        }
    }
    REQUIRE(cursor == a.size());
    manifest = workload_manifest_json(groups, first, schedule_sha256(a));
    json_strict::JsonValue doc;
    REQUIRE(json_strict::parse(manifest, doc, err));
    REQUIRE(doc.find("groups") && doc.find("groups")->arr_val.size() == kSelectionGroups);
    printf("paired events per order %zu, minimum gate/up %.3f MiB, down %.3f MiB\n", first.measured,
           double(first.gate_up) / 1048576, double(first.down) / 1048576);
    return "";
}

// A passing timed run with made-up durations, recorded the way measure_pool
// records one. It needs no device, so run_selection_negative.py can hand the
// report checker the bytes the runner writes.
std::string timed_report(const SelectionManifest &groups, uint64_t run, std::string &json) {
    const bool reverse = run % 2 == 0;
    const auto &specs = workload_specs();
    std::vector<PoolReport> pools;
    pools.reserve(kNumRequiredPools);
    SelectionLog completed;
    for (unsigned n = 0; n < kNumRequiredPools; ++n) {
        const auto kind = static_cast<PoolKind>(reverse ? kNumRequiredPools - 1 - n : n);
        auto &pool = pools.emplace_back(covered_pool(kind));
        pool.qualified = true;
        pool.resident_bytes = kMainLayers * 7356416ull;
        pool.resident_crc = 1;
        pool.down_inputs_sha256 = report::sha256_hex(pool_name(kind));
        for (unsigned p = 0; p < 2; ++p) {
            const uint64_t rows = p ? kDownRows : kGateUpRows, words = kSelectionSlots * rows * (p ? kDownK : kGateUpK);
            pool.exception_bytes[p] = kind == PoolKind::Forced   ? kSelectionSlots * rows * 509 / 2
                                      : kind == PoolKind::High   ? words / 10
                                      : kind == PoolKind::Phase0 ? words * 3 / 200
                                                                 : words / 40 + p;
            pool.list_bytes += pool.exception_bytes[p];
        }
        // The real list holds every expert of the store, not only the selected slots.
        if (kind == PoolKind::Real) pool.list_bytes = 935252630;
        pool.samples = 2;
        pool.start.recommended_bytes = 16ull << 30;
        pool.peak_device = 8ull << 30;
        pool.last.pressure = 1;
        for (unsigned i = 0; i < specs.size(); ++i) {
            const unsigned wi = reverse ? specs.size() - 1 - i : i;
            const auto &w = specs[wi];
            const bool complete = wi == 5;
            const uint32_t items = w.per_slot ? kSelectionSlots : kSelectionGroups;
            const uint64_t exceptions =
                (w.has_gate_up ? pool.exception_bytes[0] : 0) + (w.has_down ? pool.exception_bytes[1] : 0);
            auto &work = pool.workloads.emplace_back(wi, complete ? 69136 : wi == 4 ? 57344 : 0);
            const auto cycle = [&](unsigned c, bool warmup) -> std::string {
                SelectionLog events;
                append_cycle(events, unsigned(kind), wi, c, warmup, reverse);
                for (const auto &e : events) {
                    TimingSample s;
                    const double gpu = 1e-6 * (100 + (7 * e.item + 13 * e.config) % 50);
                    if (complete) s.commands[0] = {1, 5e-6, 9e-6, 1e-6};
                    s.commands[complete] = {uint32_t(w.expected_dispatches - complete), gpu, gpu + 3e-6, 2e-6};
                    s.prepare_us = 1;
                    s.lookup_us = .5;
                    if (complete) s.select_us = 2;
                    if (wi >= 4) s.set_routes_us = 1;
                    s.wall_us = s.gpu_us() + 30;
                    // Every F11 config reads the same exception bytes for an item.
                    if (e.config) s.exception_bytes = exceptions / items + (e.item ? 0 : exceptions % items);
                    REQUIRE(s.check(w).empty());
                    work.record(e, s);
                    completed.push_back(e);
                }
                return "";
            };
            // Forty-eight visits of about 150 microseconds stay below the budget, so the
            // eight-way and composed workloads warm up for several whole cycles.
            for (unsigned c = 0; !work.ready(); ++c) {
                const auto error = cycle(c, true);
                if (!error.empty()) return error;
            }
            REQUIRE(work.warmup.size() / (items * w.configs.size()) == (w.per_slot ? 1u : 7u));
            for (unsigned c = 0; c < kSelectionCycles; ++c) {
                const auto error = cycle(reverse ? kSelectionCycles - 1 - c : c, false);
                if (!error.empty()) return error;
            }
        }
    }
    ScheduleAudit audit;
    const auto error = audit_schedule(groups, completed, reverse, audit);
    if (!error.empty()) return error;
    const auto digest = schedule_sha256(completed), forward = schedule_sha256(selection_schedule(false));
    REQUIRE(audit.measured == 24576 && (digest == forward) == !reverse);
    std::ostringstream js;
    js << "{\"schema_version\":4,\"payload_version\":1,\"kind\":\"f11_kernel_selection_run\",\"run_id\":\"host-fixture\""
       << ",\"started_utc\":\"2026-12-17T00:00:00Z\",\"finished_utc\":\"2026-12-17T00:00:01Z\",\"status\":\"passed\""
       << ",\"passed\":true,\"mode\":\"run" << run << "\",\"error\":null,\"report_write\":{\"json\":true,\"runs_copy\":null}"
       << ",\"run\":" << run << ",\"run_order\":\"" << (reverse ? "reverse" : "forward")
       << "\",\"workload_manifest\":" << workload_manifest_json(groups, audit, forward) << ",\"pools\":[";
    for (size_t i = 0; i < pools.size(); ++i) js << (i ? "," : "") << pools[i].json();
    js << "],\"observations\":[{\"kind\":\"completed_schedule\",\"measured_events\":" << audit.measured
       << ",\"warmup_events\":" << audit.warmup << ",\"order_sha256\":\"" << digest << "\"}]}\n";
    json = js.str();
    return "";
}

std::string write_timed_report(int argc, char **argv) {
    std::string path, run_text = "1";
    const auto args = report::StrictArgParser::parse(argc, argv, {{"--timed-report", &path}, {"--run", &run_text}});
    uint64_t run = 0;
    if (!args.ok || path.empty() || !report::parse_u64_strict(run_text, run) || !run)
        return "expected --timed-report FILE and an optional --run N";
    SelectionManifest groups;
    std::string json;
    auto err = fixture(groups);
    if (err.empty()) err = timed_report(groups, run, json);
    if (!err.empty()) return err;
    std::ofstream out(path, std::ios::binary);
    out << json;
    out.close();
    return out ? "" : "could not write the timed report";
}

std::string real_manifest(int argc, char **argv) {
    std::string ckpt, f11, res, path, seed, output;
    const auto args = report::StrictArgParser::parse(argc, argv,
                                                     {{"--ckpt", &ckpt},
                                                      {"--f11", &f11},
                                                      {"--f11res", &res},
                                                      {"--route-archive", &path},
                                                      {"--seed", &seed},
                                                      {"--json", &output}});
    report::LatestReport latest(output, report::make_fresh_run_id());
    bool conflict = false;
    if (!latest.prepare({ckpt, f11, res, path}, args, "", conflict)) {
        return conflict ? "manifest output conflicts with an input" : "could not claim the manifest output";
    }
    if (!args.ok) return args.error_message;
    if (ckpt.empty() || f11.empty() || res.empty() || path.empty() || output.empty() || seed != "1") {
        return "expected --ckpt, --f11, --f11res, --route-archive, --json and --seed 1";
    }
    std::unique_ptr<weights::WeightStore> store;
    weights::Error we;
    weights::CheckpointRevision revision;
    if (!weights::WeightStore::open(ckpt, {f11, res}, weights::qwen4_moe_production_spec(), store, we, &revision)) {
        return we.format();
    }
    std::string archive, err;
    if (!validate_pinned_checkpoint_revision(revision, err)) return err;
    err = fixtures::coverage_difference(fixtures::qwen4_pinned_coverage(),
                                        fixtures::coverage_of_catalog(store->catalog().expert_store));
    if (!err.empty()) return err;
    if (!report::read_file_bytes(path, archive, err)) return err;
    SelectionManifest groups;
    err = build_selection_manifest(*store, archive, groups, prepare_down_input);
    if (!err.empty()) return err;
    const uint32_t extra[] = {1, 3, 4, 8, 10, 11, 12, 13};
    for (uint32_t i = 0; i < 8; ++i) REQUIRE(groups[kMainLayers + i].layer == extra[i]);
    std::string manifest;
    err = check_both_orders(groups, manifest);
    if (!err.empty()) return err;
    auto &last = groups.back().routes;
    last.weights[7] = f32_from_bits(f32_bits(last.weights[7]) ^ 1);
    REQUIRE(!check_archived_routes(groups, archive).empty());
    last.weights[7] = f32_from_bits(f32_bits(last.weights[7]) ^ 1);
    std::swap(last.expert_ids[0], last.expert_ids[1]);
    REQUIRE(!check_archived_routes(groups, archive).empty());
    std::swap(last.expert_ids[0], last.expert_ids[1]);
    REQUIRE(!check_archived_routes(groups, archive + "\n").empty());
    if (!latest.publish(manifest + "\n")) return "could not write workload manifest";
    printf("real main: 48 route groups, 384 ordered IDs and FP32 weights matched, 384 BF16 down inputs\n");
    return "";
}

}  // namespace

int main(int argc, char **argv) {
    std::string err;
    if (argc > 1 && !strcmp(argv[1], "--timed-report")) {
        err = write_timed_report(argc, argv);
    } else if (argc > 1) {
        err = real_manifest(argc, argv);
    } else {
        SelectionManifest groups;
        std::string manifest;
        err = test_pool_inputs();
        if (err.empty()) err = test_preflight_failures();
        if (err.empty()) err = test_timing();
        if (err.empty()) err = test_timing_guards();
        if (err.empty()) err = test_pool_guards();
        if (err.empty()) err = fixture(groups);
        if (err.empty()) err = check_both_orders(groups, manifest);
        if (err.empty()) err = test_faults(groups);
        // The reverse order of the fixture run, which the negative suite checks as run 1 and 2.
        if (err.empty()) err = timed_report(groups, 2, manifest);
    }
    if (!err.empty()) {
        fprintf(stderr, "test_selection_schedule: FAIL: %s\n", err.c_str());
        return 1;
    }
    puts("test_selection_schedule: PASS");
    return 0;
}
