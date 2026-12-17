#pragma once

// Frozen Phase 2.7.1 experiment contracts: report schema/payload versions, report kinds,
// pinned checkpoint revision, Metal compiler invariants, frozen F11 candidates/pairs,
// workloads/dispatch counts, and the ready-slot replay envelope contract.
// Pure C++17 header: no Metal or Foundation dependencies.

#include <cstdint>
#include <string>
#include <vector>

#include "metal/compute/types.h"
#include "metal/weights/catalog.h"
#include "real_coverage.h"
#include "report.h"

namespace stbl::metal::compute::selection {

constexpr int kSelectionSchemaVersion = 4;
constexpr int kSelectionPayloadVersion = 1;
constexpr int kFullGateSchemaVersion = 3;

constexpr const char *kKindSelectionRun = "f11_kernel_selection_run";
constexpr const char *kKindSelectionDecision = "f11_kernel_selection_decision";
constexpr const char *kKindReadySlotReplay = "ready_slot_replay";
constexpr const char *kKindFullGate = "real_checkpoint_full";

constexpr const char *kPinnedExpectedRevision = "c93e56b88723044caa5fb44d752795e41f7a0cc8";

constexpr int32_t kGateUpRows = 1024;
constexpr int32_t kGateUpK = 2048;
constexpr uint64_t kGateUpPackedBytes = 2899968ull;

constexpr int32_t kDownRows = 2048;
constexpr int32_t kDownK = 512;
constexpr uint64_t kDownPackedBytes = 1474560ull;

constexpr uint32_t kSelectionSlots = 384u;
constexpr uint32_t kSelectionGroups = 48u;
constexpr uint32_t kSelectionCycles = 2u;
constexpr uint64_t kMinReuseDistanceBytes = 512ull * 1024ull * 1024ull;

// Frozen candidates wired directly to types.h and real_coverage.h::sweep_path_variant.
inline F11GemvVariant scalar_control_variant() {
    return kF11ControlVariant;
}

inline F11GemvVariant gate_up_candidate_variant() {
    return fixtures::sweep_path_variant(fixtures::SweepPath::kCandidate, 0u);
}

inline F11GemvVariant down_candidate_variant() {
    return fixtures::sweep_path_variant(fixtures::SweepPath::kCandidate, 1u);
}

enum class PairCode : uint8_t {
    kSS = 0,
    kGS = 1,
    kSD = 2,
    kGD = 3,
};

inline const char *pair_name(PairCode pair) {
    switch (pair) {
        case PairCode::kSS: return "SS";
        case PairCode::kGS: return "GS";
        case PairCode::kSD: return "SD";
        case PairCode::kGD: return "GD";
    }
    return "unknown";
}

inline bool parse_pair_code(const std::string &name, PairCode &out) {
    if (name == "SS") { out = PairCode::kSS; return true; }
    if (name == "GS") { out = PairCode::kGS; return true; }
    if (name == "SD") { out = PairCode::kSD; return true; }
    if (name == "GD") { out = PairCode::kGD; return true; }
    return false;
}

inline F11GemvVariant pair_gate_up_variant(PairCode pair) {
    return (pair == PairCode::kGS || pair == PairCode::kGD)
               ? gate_up_candidate_variant()
               : scalar_control_variant();
}

inline F11GemvVariant pair_down_variant(PairCode pair) {
    return (pair == PairCode::kSD || pair == PairCode::kGD)
               ? down_candidate_variant()
               : scalar_control_variant();
}

constexpr const char *kRequiredPools[] = {
    "real_main",
    "phase0_synthetic",
    "high_exceptions",
    "forced_fallback",
};
constexpr size_t kNumRequiredPools = sizeof(kRequiredPools) / sizeof(kRequiredPools[0]);

struct WorkloadSpec {
    const char *name;
    uint32_t expected_dispatches;
    bool per_slot;  // true: slot_count items per cycle; false: group_count items per cycle
    bool has_gate_up;
    bool has_down;
    std::vector<const char *> configs;
};

inline const std::vector<WorkloadSpec> &workload_specs() {
    static const std::vector<WorkloadSpec> specs = {
        {"single_gate_up", 1u, true, true, false, {"bf16", "S", "G"}},
        {"single_down", 1u, true, false, true, {"bf16", "S", "D"}},
        {"eight_gate_up", 8u, false, true, false, {"bf16", "S", "G"}},
        {"eight_down", 8u, false, false, true, {"bf16", "S", "D"}},
        {"fixed_routes", 18u, false, true, true, {"bf16", "SS", "GS", "SD", "GD"}},
        {"complete_sublayer", 24u, false, true, true, {"bf16", "SS", "GS", "SD", "GD"}},
    };
    return specs;
}

inline const WorkloadSpec *find_workload_spec(const std::string &name) {
    for (const auto &w : workload_specs()) {
        if (name == w.name) return &w;
    }
    return nullptr;
}

inline bool is_known_pool_name(const std::string &name) {
    for (size_t i = 0; i < kNumRequiredPools; ++i) {
        if (name == kRequiredPools[i]) return true;
    }
    return false;
}

inline bool check_config_variants(const std::string &workload,
                                  const std::string &config,
                                  const std::string &gate_up_var,
                                  const std::string &down_var,
                                  std::string &err) {
    err.clear();
    const WorkloadSpec *spec = find_workload_spec(workload);
    if (!spec) {
        err = "unknown workload";
        return false;
    }
    bool cfg_ok = false;
    for (const char *c : spec->configs) {
        if (config == c) {
            cfg_ok = true;
            break;
        }
    }
    if (!cfg_ok) {
        err = "unexpected config for workload " + workload;
        return false;
    }

    const std::string s_name = f11_gemv_variant_name(scalar_control_variant());
    const std::string g_name = f11_gemv_variant_name(gate_up_candidate_variant());
    const std::string d_name = f11_gemv_variant_name(down_candidate_variant());

    std::string want_gu;
    std::string want_dn;
    if (config == "bf16") {
        // Both remain empty (null).
    } else if (config == "S") {
        if (spec->has_gate_up) want_gu = s_name;
        if (spec->has_down) want_dn = s_name;
    } else if (config == "G") {
        want_gu = g_name;
    } else if (config == "D") {
        want_dn = d_name;
    } else {
        PairCode pair = PairCode::kSS;
        if (!parse_pair_code(config, pair)) {
            err = "unknown pair config";
            return false;
        }
        want_gu = f11_gemv_variant_name(pair_gate_up_variant(pair));
        want_dn = f11_gemv_variant_name(pair_down_variant(pair));
    }

    if (gate_up_var != want_gu || down_var != want_dn) {
        err = workload + "/" + config + ": incorrect " +
              (gate_up_var != want_gu ? "gate_up_variant" : "down_variant");
        return false;
    }
    return true;
}

inline bool is_hex64_lower(const std::string &s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline bool is_valid_revision_evidence(const std::string &evidence) {
    return evidence == "shard_metadata" || evidence == "snapshot_path";
}

inline bool validate_pinned_checkpoint_revision(const weights::CheckpointRevision &rev, std::string &err) {
    err.clear();
    if (rev.expected != kPinnedExpectedRevision) {
        err = "expected_revision='" + rev.expected + "', expected '" + kPinnedExpectedRevision + "'";
        return false;
    }
    if (rev.source != rev.expected) {
        err = "source_revision='" + rev.source + "', expected '" + rev.expected + "'";
        return false;
    }
    if (!is_valid_revision_evidence(rev.evidence)) {
        err = "source_revision_evidence='" + rev.evidence + "', expected shard_metadata or snapshot_path";
        return false;
    }
    return true;
}

inline bool validate_required_metal_settings(const CompilerSettings &s, std::string &err) {
    err.clear();
    if (s.language_version != "MTLLanguageVersion3_2" || s.math_mode != "MTLMathModeSafe" ||
        s.math_floating_point_functions != "MTLMathFloatingPointFunctionsPrecise") {
        err = "expected MSL 3.2, safe math and precise floating point functions";
        return false;
    }
    if (s.fast_math_enabled) {
        err = "compiler_settings.fast_math_enabled=true, expected false";
        return false;
    }
    return true;
}

inline bool compiler_settings_equal(const CompilerSettings &a, const CompilerSettings &b) {
    return a.language_version == b.language_version &&
           a.math_mode == b.math_mode &&
           a.math_floating_point_functions == b.math_floating_point_functions &&
           a.fast_math_enabled == b.fast_math_enabled;
}

inline bool device_caps_equal(const DeviceCapabilities &a, const DeviceCapabilities &b) {
    return a.name == b.name &&
           a.thread_execution_width == b.thread_execution_width &&
           a.max_total_threads_per_threadgroup == b.max_total_threads_per_threadgroup &&
           a.max_threadgroup_memory_bytes == b.max_threadgroup_memory_bytes &&
           a.max_buffer_length_bytes == b.max_buffer_length_bytes &&
           a.has_unified_memory == b.has_unified_memory;
}

// Contract stub for P2.7.5 ready_slot_replay reports so report kinds/schemas are frozen in P2.7.1.
struct ReadySlotReplayContract {
    uint32_t layer = 0;
    uint32_t input_index = 0;
    uint64_t seed = 1;
    std::string selected_pair = "SS";
    bool forced_scalar = false;
    uint64_t routed_scratch_bytes = 57344ull;
    uint64_t sublayer_scratch_bytes = 69136ull;
    uint64_t output_bytes = 4096ull;
};

inline report::RunHeader make_ready_slot_replay_header(uint64_t seed,
                                                       const std::string &repo_revision,
                                                       const std::string &mode = "replay") {
    report::RunHeader h;
    h.schema_version = kSelectionSchemaVersion;
    h.payload_version = kSelectionPayloadVersion;
    h.kind = kKindReadySlotReplay;
    h.run_id = report::make_fresh_run_id();
    h.started_utc = report::utc_now_iso();
    h.mode = mode;
    h.seed = seed;
    h.repo_revision = repo_revision;
    return h;
}

}  // namespace stbl::metal::compute::selection
