#pragma once

// What the smoke run of the pinned checkpoint counts and reports, apart from any device: how
// many comparisons a single-expert run made, a slot's exception rate, and the cost figures that
// size the full sweep. Tested on built results.

#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <string>

#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/expert_single.h"

namespace stbl::metal::compute::fixtures {

using stbl::models::qwen4_moe::metal::ProjectionParityTrace;
using stbl::models::qwen4_moe::metal::SingleExpertRunResult;
using stbl::models::qwen4_moe::metal::SwiGluParityTrace;

// The comparisons of one run_single_expert_parity. A comparison is one output or decode of one
// path against its reference, whatever its length; a path check is one dispatch's path words
// against the row records.
struct ParityTally {
    uint64_t comparisons = 0;
    uint64_t differing = 0;        // comparisons with at least one differing value
    uint64_t path_checks = 0;
    uint64_t path_mismatches = 0;  // SIMD-groups, over every path check
};

inline bool operator==(const ParityTally &a, const ParityTally &b) {
    return a.comparisons == b.comparisons && a.differing == b.differing && a.path_checks == b.path_checks &&
           a.path_mismatches == b.path_mismatches;
}

inline void tally_comparison(ParityTally &tally, bool ran, uint64_t diffs) {
    if (!ran) return;
    ++tally.comparisons;
    if (diffs != 0) ++tally.differing;
}

inline void tally_path(ParityTally &tally, bool ran, const F11PathCheck &path) {
    if (!ran) return;
    ++tally.path_checks;
    tally.path_mismatches += path.mismatches;
}

// A counter of a trace counts only when its comparison ran (see ProjectionParityTrace).
inline void tally_projection(ParityTally &tally, const ProjectionParityTrace &t) {
    const bool dec = t.ran_decode_checks;
    const bool glob = t.ran_global_exc;
    const bool p0 = t.ran_phase0_controls;
    tally_comparison(tally, dec, t.decode_bounded_word_diffs);
    tally_comparison(tally, dec && glob, t.decode_global_word_diffs);
    tally_comparison(tally, dec && p0, t.decode_phase0_word_diffs);
    tally_comparison(tally, true, t.bf16_vs_ref_f32_diffs);
    tally_comparison(tally, true, t.bf16_vs_ref_bf16_diffs);
    tally_comparison(tally, true, t.f11_bounded_vs_bf16_f32_diffs);
    tally_comparison(tally, true, t.f11_bounded_vs_bf16_bf16_diffs);
    tally_comparison(tally, glob, t.f11_global_vs_bf16_f32_diffs);
    tally_comparison(tally, glob, t.f11_global_vs_bf16_bf16_diffs);
    tally_comparison(tally, p0, t.phase0_bf16_vs_view_f32_diffs);
    tally_comparison(tally, p0, t.phase0_f11_vs_bf16_f32_diffs);
    tally_path(tally, true, t.control_bounded_path);
    tally_path(tally, glob, t.control_global_path);
    for (const auto &v : t.variants) {
        tally_comparison(tally, true, v.bounded_f32_diffs);
        tally_comparison(tally, true, v.bounded_bf16_diffs);
        tally_path(tally, true, v.bounded_path);
        tally_comparison(tally, v.ran_global_exc, v.global_f32_diffs);
        tally_comparison(tally, v.ran_global_exc, v.global_bf16_diffs);
        tally_path(tally, v.ran_global_exc, v.global_path);
    }
}

inline void tally_swiglu(ParityTally &tally, const SwiGluParityTrace &s) {
    // SiLU against the host is a comparison by distance: it differs past the bound.
    tally_comparison(tally, true, s.silu_max_ulp_vs_host > kExpMaxUlp ? 1u : 0u);
    tally_comparison(tally, true, s.mid_f32_diffs_vs_host);
    tally_comparison(tally, true, s.mid_bf16_diffs_vs_host);
    tally_comparison(tally, true, s.mid_f32_diffs_f11_vs_bf16);
    tally_comparison(tally, true, s.mid_bf16_diffs_f11_vs_bf16);
    tally_comparison(tally, true, s.silu_f32_diffs_f11_vs_bf16);
    tally_comparison(tally, s.ran_global_exc, s.mid_f32_diffs_f11_global_vs_bf16);
    tally_comparison(tally, s.ran_global_exc, s.mid_bf16_diffs_f11_global_vs_bf16);
    tally_comparison(tally, s.ran_global_exc, s.silu_f32_diffs_f11_global_vs_bf16);
}

// chained_gate_up is a copy of standalone_gate_up and is not counted again.
inline ParityTally tally_parity(const SingleExpertRunResult &r) {
    ParityTally tally;
    tally_projection(tally, r.standalone_gate_up);
    tally_projection(tally, r.standalone_down);
    tally_swiglu(tally, r.chained_swiglu);
    tally_projection(tally, r.chained_down);
    return tally;
}

// What a run with every F11 kernel variant, both exception bindings and the Phase 0 controls
// counts when nothing differs: decode checks on the two standalone projections, none on the
// chained down projection. A run that counts less left a comparison out.
inline ParityTally complete_parity_tally() {
    const uint64_t variants = (sizeof kF11DecodeKinds / sizeof kF11DecodeKinds[0]) *
                                  (sizeof kF11StageWordChoices / sizeof kF11StageWordChoices[0]) -
                              1u;  // the control is not among them
    const uint64_t outputs = 8u + 4u * variants;  // host, bounded, global and Phase 0, then the variants
    const uint64_t paths = 2u + 2u * variants;
    ParityTally tally;
    tally.comparisons = 2u * (3u + outputs) + outputs + 9u;
    tally.path_checks = 3u * paths;
    return tally;
}

// The share of a projection's weights that are exceptions. An exception is one byte of exc.bin.
inline double exception_rate(uint64_t exception_bytes, int32_t rows, int32_t k) {
    const double weights = static_cast<double>(rows) * static_cast<double>(k);
    return weights > 0.0 ? static_cast<double>(exception_bytes) / weights : 0.0;
}

// Seconds of one kind of work, slot by slot.
struct CostStat {
    uint32_t n = 0;
    double total = 0.0;
    double max = 0.0;

    void add(double seconds) {
        ++n;
        total += seconds;
        max = std::max(max, seconds);
    }
    double mean() const { return n ? total / n : 0.0; }
};

// The full sweep compares the Metal BF16 kernel with the host reference on every slot when the
// smoke run measures the reference under this budget per slot, and on every 16th slot when it
// does not. F11 and BF16 share their accumulation, so a fault in it shows only against the host.
constexpr double kSweepHostReferenceBudgetMs = 5.0;
constexpr uint32_t kSweepHostReferenceSparseStride = 16;

// 1 for every slot. A measurement that is not a time (no slot measured, a negative or nonfinite
// mean) justifies nothing and gives the sparse stride.
inline uint32_t sweep_host_reference_stride(const CostStat &host_reference) {
    const double ms = host_reference.mean() * 1e3;
    const bool measured = host_reference.n > 0 && std::isfinite(ms) && ms >= 0.0;
    return measured && ms < kSweepHostReferenceBudgetMs ? 1u : kSweepHostReferenceSparseStride;
}

}  // namespace stbl::metal::compute::fixtures
