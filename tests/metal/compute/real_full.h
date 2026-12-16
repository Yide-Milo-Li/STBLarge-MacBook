#pragma once

// Accounting for the full checkpoint walk. The ledger proves which projections were visited.
// These counters also require the host and path checks that a visit alone cannot prove.

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "real_coverage.h"
#include "real_smoke.h"
#include "real_sublayer.h"

namespace stbl::metal::compute::fixtures {

constexpr uint32_t kFullInputs = 2;
constexpr size_t kFullFailureLimit = 16;

struct FullFailure {
    SweepTarget target;
    int projection = -1;
    int input = -1;
    std::string comparison;
    ImageDifference difference;
};

struct FullFailures {
    uint64_t count = 0;
    std::vector<FullFailure> first;

    void add(const FullFailure &f) {
        ++count;
        if (first.size() < kFullFailureLimit) first.push_back(f);
    }
};

struct PathTotals {
    uint64_t checks = 0;
    uint64_t groups = 0;
    uint64_t predicted_direct = 0;
    uint64_t gpu_direct = 0;
    uint64_t mismatches = 0;
    uint32_t max_words = 0;
    uint64_t exception_words = 0;

    void add(const PathTotals &p) {
        checks += p.checks;
        groups += p.groups;
        predicted_direct += p.predicted_direct;
        gpu_direct += p.gpu_direct;
        mismatches += p.mismatches;
        max_words = std::max(max_words, p.max_words);
        exception_words += p.exception_words;
    }
};

struct SweepTotals {
    uint64_t slots = 0;
    uint64_t host_comparisons = 0;
    uint64_t output_comparisons = 0;  // pairs of FP32 and BF16 vectors, including the host check
    uint64_t packed_bytes = 0;
    uint64_t exception_bytes = 0;
    uint64_t f32_diffs = 0;
    uint64_t bf16_diffs = 0;
    uint64_t nonfinite = 0;
    double highest_rate[2] = {};
    PathTotals paths[kSweepPaths][2];  // path, then projection shape

    void add(const SweepTotals &s) {
        slots += s.slots;
        host_comparisons += s.host_comparisons;
        output_comparisons += s.output_comparisons;
        packed_bytes += s.packed_bytes;
        exception_bytes += s.exception_bytes;
        f32_diffs += s.f32_diffs;
        bf16_diffs += s.bf16_diffs;
        nonfinite += s.nonfinite;
        for (int p = 0; p < 2; ++p) {
            highest_rate[p] = std::max(highest_rate[p], s.highest_rate[p]);
            for (size_t i = 0; i < kSweepPaths; ++i) paths[i][p].add(s.paths[i][p]);
        }
    }

    bool passed(uint64_t expected_slots) const {
        using namespace stbl::models::qwen4_moe::metal;
        if (slots != expected_slots || host_comparisons != 2 * slots || output_comparisons != 6 * slots ||
            f32_diffs || bf16_diffs || nonfinite) return false;
        for (const auto &path : paths) {
            for (int p = 0; p < 2; ++p) {
                const auto &t = path[p];
                const uint32_t rows = p == 0 ? kQwen4GateUpRows : kQwen4DownRows;
                if (t.checks != slots || t.groups != slots * (rows / 4) || t.mismatches ||
                    t.gpu_direct != t.predicted_direct) return false;
            }
        }
        return true;
    }
};

struct SweepChecks {
    CoverageLedger &ledger;
    SweepTotals &totals;
    FullFailures &failures;

    // Compare both representations before another dispatch can reuse the output buffers.
    // Even identical infinities are failures. Count every bad word and retain a bounded sample.
    void outputs(const SweepTarget &target, int p, const char *comparison, uint32_t rows,
                 const float *want32, const uint16_t *want16, const float *got32, const uint16_t *got16) {
        const auto check = [&](uint32_t row, const char *stage, uint32_t want, uint32_t got, uint32_t mask,
                               uint64_t &diffs) {
            const bool nonfinite = (want & mask) == mask || (got & mask) == mask;
            if (want == got && !nonfinite) return;
            diffs += want != got;
            totals.nonfinite += nonfinite;
            if (failures.first.size() == kFullFailureLimit) {
                ++failures.count;
                return;
            }
            ImageDifference d;
            d.found = d.located = true;
            d.stage = stage;
            d.element = row;
            d.expected_bits = want;
            d.actual_bits = got;
            d.text = nonfinite ? "nonfinite projection output" : "projection output bits differ";
            failures.add({target, p, -1, comparison, d});
        };
        for (uint32_t r = 0; r < rows; ++r) {
            check(r, "output_f32", f32_bits(want32[r]), f32_bits(got32[r]), 0x7f800000u, totals.f32_diffs);
            check(r, "output_bf16", want16[r], got16[r], 0x7f80u, totals.bf16_diffs);
        }
        ++totals.output_comparisons;
    }

    void path_words(const SweepTarget &target, int p, SweepPath path, const weights::ExpertProjectionDescriptor &desc,
                    const std::vector<uint32_t> &words, const uint32_t *actual) {
        const auto check = check_f11_k_path_words(words, sweep_path_variant(path, p).stage_words, actual);
        auto &t = totals.paths[static_cast<size_t>(path)][p];
        t.add({1, check.groups, check.predicted_direct, check.gpu_direct, check.mismatches, check.max_words});
        for (uint32_t i = 0; i < check.groups; ++i) t.exception_words += actual[i] & ~kF11PathDirectBit;
        if (check.mismatches) {
            ImageDifference d;
            d.found = d.located = true;
            d.stage = "path_word";
            d.element = check.first_mismatch_group;
            d.expected_bits = check.expected_word;
            d.actual_bits = check.actual_word;
            d.text = "SIMD-group path differs from row records";
            failures.add({target, p, -1, sweep_path_name(path), d});
        }
        ledger.record(path, target, p, desc.packed_bytes, desc.exception_range);
    }
};

struct FullLayer {
    weights::ExpertGroup group;
    uint32_t layer;
    SweepTotals projections;
    std::set<uint32_t> experts;
    std::set<uint32_t> inputs;
    uint32_t failed = 0;

    FullLayer(weights::ExpertGroup g, uint32_t l) : group(g), layer(l) {}

    void record(uint32_t input, const RealSublayerResult &r, FullFailures &failures) {
        experts.insert(r.expert_ids, r.expert_ids + 8);
        const bool valid = r.layer == layer && input < kFullInputs && inputs.insert(input).second;
        const bool runs_held = r.dispatches_as_planned && r.slot_layouts_as_planned && r.routes_same_in_every_run;
        if (valid && r.passed && r.ran_host_reference && r.host_compared && r.routes_match_host && !r.nonfinite_outputs &&
            runs_held && !r.bf16_vs_host.found && !r.f11_control_vs_bf16.found && !r.f11_candidate_vs_bf16.found &&
            !r.untraced_vs_traced.found) {
            return;
        }
        ++failed;
        const auto before = failures.count;
        const auto report = [&](const char *comparison, const ImageDifference &d) {
            if (!d.found) return;
            const int p = d.stage.find("gate_up_") != std::string::npos ? 0 :
                          d.stage.find("down_") != std::string::npos ? 1 : -1;
            failures.add({{group, layer, d.expert}, p, static_cast<int>(input), comparison, d});
        };
        report("bf16_vs_host", r.bf16_vs_host);
        report("control", r.f11_control_vs_bf16);
        report("candidate", r.f11_candidate_vs_bf16);
        report("untraced", r.untraced_vs_traced);
        if (failures.count == before) {
            ImageDifference d;
            d.found = true;
            d.stage = !valid                                                ? "input_coverage"
                      : !r.ran_host_reference || !r.host_compared            ? "host_reference"
                      : !r.routes_match_host                                  ? "routes"
                      : r.nonfinite_outputs                                   ? "nonfinite_output"
                      : !r.dispatches_as_planned                              ? "dispatches"
                      : !r.slot_layouts_as_planned                            ? "slot_layouts"
                      : !r.routes_same_in_every_run                           ? "run_routes"
                                                                              : "sublayer";
            d.text = "sublayer check failed";
            report("bf16_vs_host", d);
        }
    }
};

// A successful partial run is useful for diagnosis but cannot close the full gate.
inline bool full_passed(const std::string &part, const CoverageExpectation &want, const CoverageSummary &coverage,
                        const std::vector<FullLayer> &layers, const FullFailures &failures) {
    if (failures.count || (part != "all" && part != "projections" && part != "sublayers")) return false;
    if (part != "sublayers" && !coverage.closed) return false;
    size_t i = 0;
    for (const auto &g : want.groups) {
        for (uint32_t l = 0; l < g.layers; ++l) {
            if (i == layers.size()) return false;
            const auto &row = layers[i++];
            if (row.group != g.group || row.layer != l) return false;
            if (part != "sublayers" && !row.projections.passed(want.experts)) return false;
            if (part != "projections" && g.group == weights::ExpertGroup::kMain &&
                (row.failed || row.inputs.size() != kFullInputs)) return false;
        }
    }
    return i == layers.size();
}

}  // namespace stbl::metal::compute::fixtures
