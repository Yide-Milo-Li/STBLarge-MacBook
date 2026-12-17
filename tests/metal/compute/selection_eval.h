#pragma once

// Host-side evidence validator and Section 1 kernel selection engine.
// Pure C++17: requires no Metal GPU and no checkpoint on disk.
// Independently parses raw serialized samples, recomputes quantiles at q * (n - 1),
// compares ratios using exact IEEE-754 frexp/fma rational arithmetic, enforces
// provenance/manifest/comparability invariants, and separates valid speed misses from
// missing/incomparable evidence (open) and trial invalidation/quarantine (invalidated).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "host_env.h"
#include "json_strict.h"
#include "report.h"
#include "selection_contract.h"
#include "selection_schedule.h"

namespace stbl::metal::compute::selection {

// ------------------------------------------------------------------ exact quantile & rational math

inline double compute_quantile(const std::vector<double> &samples, double q) {
    if (samples.empty()) return std::nan("");
    std::vector<double> v = samples;
    std::sort(v.begin(), v.end());
    const double pos = q * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

inline double compute_mean(const std::vector<double> &samples) {
    if (samples.empty()) return std::nan("");
    double sum = 0.0;
    for (double x : samples) sum += x;
    return sum / static_cast<double>(samples.size());
}

inline double compute_min(const std::vector<double> &samples) {
    if (samples.empty()) return std::nan("");
    return *std::min_element(samples.begin(), samples.end());
}

// Exact comparison of positive finite IEEE-754 ratios (a_num / a_den) vs (b_num / b_den) over R.
// Returns -1 if lhs < rhs, 0 if lhs == rhs, +1 if lhs > rhs.
inline int ratio_cmp_exact(double a_num, double a_den, double b_num, double b_den) {
    int e_an = 0, e_bd = 0, e_bn = 0, e_ad = 0;
    const double m_an = std::frexp(a_num, &e_an);
    const double m_bd = std::frexp(b_den, &e_bd);
    const double m_bn = std::frexp(b_num, &e_bn);
    const double m_ad = std::frexp(a_den, &e_ad);

    const int exp_diff = (e_an + e_bd) - (e_bn + e_ad);
    if (exp_diff >= 3) return 1;
    if (exp_diff <= -3) return -1;

    const double p1_hi = m_an * m_bd;
    const double p1_lo = std::fma(m_an, m_bd, -p1_hi);
    const double p2_hi = m_bn * m_ad;
    const double p2_lo = std::fma(m_bn, m_ad, -p2_hi);

    const double s1_hi = std::ldexp(p1_hi, exp_diff);
    const double s1_lo = std::ldexp(p1_lo, exp_diff);

    if (s1_hi < p2_hi) return -1;
    if (s1_hi > p2_hi) return 1;
    if (s1_lo < p2_lo) return -1;
    if (s1_lo > p2_lo) return 1;
    return 0;
}

inline bool ratio_le_exact(double cand, double base, uint64_t num, uint64_t den) {
    if (!(cand > 0.0) || !(base > 0.0) || !std::isfinite(cand) || !std::isfinite(base) || den == 0) {
        return false;
    }
    return ratio_cmp_exact(cand, base, static_cast<double>(num), static_cast<double>(den)) <= 0;
}

inline bool ratio_ge_exact(double a, double b, uint64_t num, uint64_t den) {
    if (!(a > 0.0) || !(b > 0.0) || !std::isfinite(a) || !std::isfinite(b) || den == 0) {
        return false;
    }
    return ratio_cmp_exact(a, b, static_cast<double>(num), static_cast<double>(den)) >= 0;
}

inline bool bf16_speedup_strict(double bf16_p50, double sel_p50) {
    return std::isfinite(bf16_p50) && std::isfinite(sel_p50) && bf16_p50 > 0.0 && sel_p50 > 0.0 &&
           bf16_p50 > sel_p50;
}

// ------------------------------------------------------------------ policy & parsed structures

struct SelectionPolicy {
    std::string expected_revision = kPinnedExpectedRevision;
    uint32_t expected_slots = kSelectionSlots;
    uint32_t expected_groups = kSelectionGroups;
    uint32_t expected_cycles = kSelectionCycles;
    uint64_t min_reuse_distance_bytes = kMinReuseDistanceBytes;
    bool require_all_four_pools = true;
    bool require_full_gate_pinned_coverage = true;
    bool require_report_write_both = true;

    static SelectionPolicy production() { return SelectionPolicy{}; }
};

enum class Outcome : uint8_t {
    kDecided = 0,
    kOpen = 1,
    kInvalidated = 2,
};

inline const char *outcome_name(Outcome o) {
    switch (o) {
        case Outcome::kDecided: return "decided";
        case Outcome::kOpen: return "open";
        case Outcome::kInvalidated: return "invalidated";
    }
    return "unknown";
}

struct Issue {
    Outcome severity = Outcome::kOpen;
    std::string stage;
    std::string field;
    std::string message;
};

struct FullGateSummary {
    std::string started_utc, finished_utc;
    std::string run_id;
    std::string sha256;
    std::string repo_revision;
    weights::CheckpointRevision checkpoint;
    report::QualificationIdentity identity;
    std::string expert_tag;
    std::string resident_tag;
    std::string kernel_sha256;
    uint64_t seed = 0;
    DeviceCapabilities device;
    CompilerSettings compiler_settings;
};

struct WorkloadManifestInfo {
    bool has_groups = false;
    uint64_t manifest_version = 0;
    std::string manifest_sha256;
    uint64_t seed = 0;
    uint32_t slot_count = 0;
    uint32_t group_count = 0;
    uint32_t cycles = 0;
    uint64_t min_reuse_distance_bytes = 0;
    uint64_t observed_gate_up_reuse_bytes = 0;
    uint64_t observed_down_reuse_bytes = 0;
};

struct ConfigExactness {
    bool qualified = false;
    uint64_t f32_diffs = 0;
    uint64_t bf16_diffs = 0;
    uint64_t nonfinite = 0;
    uint64_t route_mismatches = 0;
    uint64_t binding_errors = 0;
    uint64_t path_mismatches = 0;

    bool clean() const {
        return qualified && f32_diffs == 0 && bf16_diffs == 0 && nonfinite == 0 &&
               route_mismatches == 0 && binding_errors == 0 && path_mismatches == 0;
    }
};

struct ComputedSeriesStats {
    size_t sample_count = 0;
    double p50_gpu_us = 0.0;
    double p95_gpu_us = 0.0;
    double min_gpu_us = 0.0;
    double mean_gpu_us = 0.0;
    double p50_wall_us = 0.0;
    double p95_wall_us = 0.0;
    double min_wall_us = 0.0;
    double mean_wall_us = 0.0;
    std::vector<double> gpu_samples;
    std::vector<double> wall_samples;
};

struct ParsedRunSummary {
    uint64_t run_number = 0;
    std::string run_id;
    std::string sha256;
    std::string run_order;
    std::string started_utc;
    std::string finished_utc;
    std::string repo_revision;
    weights::CheckpointRevision checkpoint;
    report::QualificationIdentity identity;
    std::string expert_tag;
    std::string resident_tag;
    std::string kernel_sha256;
    uint64_t seed = 0;
    bool interrupted = false;
    ToolchainInfo toolchain;
    HostEnvironment host;
    DeviceCapabilities device;
    CompilerSettings compiler_settings;
    WorkloadManifestInfo manifest;

    // key: pool -> workload -> config -> ComputedSeriesStats
    std::map<std::string, std::map<std::string, std::map<std::string, ComputedSeriesStats>>> stats;
    // key: pool -> workload -> config -> ConfigExactness
    std::map<std::string, std::map<std::string, std::map<std::string, ConfigExactness>>> exactness;
};

struct MissedThreshold {
    uint64_t run_number = 0;
    std::string target;  // "G", "D", "GS", "SD", "GD"
    std::string workload;
    std::string metric;  // "p50", "p95", "chain_p50"
    double actual_ratio = 0.0;
    double limit_ratio = 0.0;
};

struct Bf16SpeedupClaim {
    std::string workload;
    std::string selected_config;
    std::string metric;  // "gpu_us" or "wall_us"
    double run1_ratio = 0.0;
    double run2_ratio = 0.0;
    bool claimed = false;      // strictly > 1.0 in BOTH runs
    bool stretch_1_35x = false;  // >= 1.35 in BOTH runs (informational)
};

struct SublayerRegressionInfo {
    uint64_t run_number = 0;
    double gpu_p50_ratio_to_ss = 0.0;
    double gpu_p95_ratio_to_ss = 0.0;
    double wall_p50_ratio_to_ss = 0.0;
    double wall_p95_ratio_to_ss = 0.0;
    bool gpu_p50_regression = false;
    bool gpu_p95_regression = false;
    bool wall_p50_regression = false;
    bool wall_p95_regression = false;
};

// Wall time outside GPU execution can include queueing and synchronization.
// Only independent host probes can attribute time to specific CPU stages.
struct HostCostInfo {
    uint64_t run_number = 0;
    std::string config;
    size_t sample_count = 0;
    size_t negative_count = 0;
    double p50_wall_minus_gpu_us = 0.0;
    double p95_wall_minus_gpu_us = 0.0;
};

struct SelectionDecision {
    Outcome outcome = Outcome::kOpen;
    bool passed = false;
    bool decision_open = true;
    bool has_selected_pair = false;
    PairCode selected_pair = PairCode::kSS;
    std::string decision_kind = "missing_or_incomparable_evidence";
    bool signoff_blocked = false;

    std::vector<std::string> quarantined_candidates;
    std::vector<std::string> invalid_controls;
    std::vector<Issue> issues;

    bool has_full_gate = false;
    FullGateSummary full_gate;
    bool has_run1 = false;
    ParsedRunSummary run1;
    bool has_run2 = false;
    ParsedRunSummary run2;

    bool gate_up_qualified[2] = {false, false};
    bool down_qualified[2] = {false, false};
    bool pair_qualified[4][2] = {};  // indexed by PairCode (SS, GS, SD, GD) x run(0,1)

    std::vector<MissedThreshold> missed_thresholds;
    std::vector<Bf16SpeedupClaim> bf16_speedups;
    std::vector<SublayerRegressionInfo> sublayer_regressions;
    std::vector<HostCostInfo> host_costs;
};

// ------------------------------------------------------------------ internal validation helpers

namespace detail {

using json_strict::JsonValue;

inline void add_issue(std::vector<Issue> &issues,
                      Outcome severity,
                      const std::string &stage,
                      const std::string &field,
                      const std::string &msg) {
    issues.push_back({severity, stage, field, msg});
}

inline bool req_str(const JsonValue &obj, const char *key, std::string &out, std::string &err) {
    const JsonValue *v = obj.find(key);
    if (!v || !v->get_string(out) || out.empty()) {
        err = std::string("missing or empty string field '") + key + "'";
        return false;
    }
    return true;
}

inline bool opt_nullable_str(const JsonValue &obj, const char *key, std::string &out, std::string &err) {
    const JsonValue *v = obj.find(key);
    if (!v) {
        err = std::string("missing field '") + key + "' (expected string or null)";
        return false;
    }
    if (v->is_null()) {
        out.clear();
        return true;
    }
    if (!v->get_string(out) || out.empty()) {
        err = std::string("field '") + key + "' must be non-empty string or null";
        return false;
    }
    return true;
}

inline bool req_bool(const JsonValue &obj, const char *key, bool &out, std::string &err) {
    const JsonValue *v = obj.find(key);
    if (!v || !v->get_bool(out)) {
        err = std::string("missing or non-boolean field '") + key + "'";
        return false;
    }
    return true;
}

inline bool req_u64(const JsonValue &obj, const char *key, uint64_t &out, std::string &err) {
    const JsonValue *v = obj.find(key);
    if (!v || !v->get_u64(out)) {
        err = std::string("missing or non-uint64 field '") + key + "'";
        return false;
    }
    return true;
}

inline bool req_f64_pos(const JsonValue &obj, const char *key, double &out, std::string &err) {
    const JsonValue *v = obj.find(key);
    if (!v || !v->get_f64(out) || !(out > 0.0) || !std::isfinite(out)) {
        err = std::string("missing, non-numeric, or non-positive field '") + key + "'";
        return false;
    }
    return true;
}

inline bool valid_utc(const std::string &s) {
    constexpr char format[] = "0000-00-00T00:00:00Z";
    if (s.size() != sizeof(format) - 1) return false;
    for (size_t i = 0; i < s.size(); ++i) {
        if (format[i] == '0' ? (s[i] < '0' || s[i] > '9') : s[i] != format[i]) return false;
    }
    const auto two = [&](size_t pos) { return (s[pos] - '0') * 10 + s[pos + 1] - '0'; };
    const int year = two(0) * 100 + two(2), month = two(5), day = two(8);
    if (!year || !month || month > 12 || !day) return false;
    const bool leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    const int days[] = {31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    return day <= days[month - 1] && two(11) < 24 && two(14) < 60 && two(17) < 60;
}

inline bool valid_window(const JsonValue &root, std::string &start, std::string &end) {
    std::string err;
    return req_str(root, "started_utc", start, err) && valid_utc(start) &&
           req_str(root, "finished_utc", end, err) && valid_utc(end) && start <= end;
}

inline bool clean_revision(const std::string &rev) {
    return rev.size() == 40 && rev.find_first_not_of("0123456789abcdef") == std::string::npos &&
           rev.find_first_not_of('0') != std::string::npos;
}

inline bool valid_tag(const std::string &tag) {
    return report::safe_identifier(tag) && tag != "unknown";
}

inline bool parse_identity(const JsonValue &root, report::QualificationIdentity &id) {
    const auto *obj = root.find("qualification_identity");
    const auto digest = [&](const char *key, std::string &value) {
        std::string err;
        return obj && req_str(*obj, key, value, err) && is_hex64_lower(value) &&
               value.find_first_not_of('0') != std::string::npos;
    };
    return digest("build_sha256", id.build) && digest("expert_manifest_sha256", id.expert_manifest) &&
           digest("expert_index_sha256", id.expert_index) && digest("resident_manifest_sha256", id.resident_manifest);
}

inline bool parse_device_caps(const JsonValue &dev_obj, DeviceCapabilities &out, std::string &err) {
    if (!dev_obj.is_object()) {
        err = "device must be an object";
        return false;
    }
    uint64_t tew = 0, mtt = 0, mtm = 0, mbl = 0;
    if (!req_str(dev_obj, "name", out.name, err) ||
        !req_u64(dev_obj, "thread_execution_width", tew, err) ||
        !req_u64(dev_obj, "max_total_threads_per_threadgroup", mtt, err) ||
        !req_u64(dev_obj, "max_threadgroup_memory_bytes", mtm, err) ||
        !req_u64(dev_obj, "max_buffer_length_bytes", mbl, err) ||
        !req_bool(dev_obj, "has_unified_memory", out.has_unified_memory, err)) {
        return false;
    }
    if (tew != 32 || !mtt || mtt > UINT32_MAX || !mtm || !mbl || !out.has_unified_memory) {
        err = "invalid device limits, SIMD width or unified memory support";
        return false;
    }
    out.thread_execution_width = static_cast<uint32_t>(tew);
    out.max_total_threads_per_threadgroup = static_cast<uint32_t>(mtt);
    out.max_threadgroup_memory_bytes = mtm;
    out.max_buffer_length_bytes = mbl;
    return true;
}

inline bool parse_compiler_settings(const JsonValue &cs_obj, CompilerSettings &out, std::string &err) {
    if (!cs_obj.is_object()) {
        err = "compiler_settings must be an object";
        return false;
    }
    if (!req_str(cs_obj, "language_version", out.language_version, err) ||
        !req_str(cs_obj, "math_mode", out.math_mode, err) ||
        !req_str(cs_obj, "math_floating_point_functions", out.math_floating_point_functions, err) ||
        !req_bool(cs_obj, "fast_math_enabled", out.fast_math_enabled, err)) {
        return false;
    }
    return validate_required_metal_settings(out, err);
}

inline bool check_report_write(const JsonValue &root, bool require_both, std::string &err) {
    const JsonValue *rw = root.find("report_write");
    if (!rw || !rw->is_object()) {
        err = "missing report_write object";
        return false;
    }
    const JsonValue *j = rw->find("json");
    const JsonValue *r = rw->find("runs_copy");
    if (!j || !r) {
        err = "report_write missing json or runs_copy";
        return false;
    }
    bool jb = false, rb = false;
    const bool j_is_bool = j->get_bool(jb);
    const bool r_is_bool = r->get_bool(rb);
    if ((!j_is_bool && !j->is_null()) || (!r_is_bool && !r->is_null())) {
        err = "report_write entries must be boolean or null";
        return false;
    }
    if ((j_is_bool && !jb) || (r_is_bool && !rb)) {
        err = "report_write indicates a failed write";
        return false;
    }
    if (require_both && (!j_is_bool || !jb || !r_is_bool || !rb)) {
        err = "report_write must confirm both json and runs_copy were written";
        return false;
    }
    return true;
}

inline void add_unique(std::vector<std::string> &vec, const std::string &val) {
    if (std::find(vec.begin(), vec.end(), val) == vec.end()) {
        vec.push_back(val);
    }
}

inline void quarantine_for_config(const std::string &config,
                                  bool &signoff_blocked,
                                  std::vector<std::string> &invalid_controls,
                                  std::vector<std::string> &quarantined) {
    if (config == "bf16" || config == "S" || config == "SS") {
        signoff_blocked = true;
        add_unique(invalid_controls, config);
        return;
    }
    if (config == "G" || config == "GS") {
        add_unique(quarantined, "G");
    }
    if (config == "D" || config == "SD") {
        add_unique(quarantined, "D");
    }
    if (config == "GD") {
        add_unique(quarantined, "G");
        add_unique(quarantined, "D");
    }
}

inline bool number_is(const JsonValue &obj, const char *key, uint64_t expected) {
    const auto *v = obj.find(key);
    return v && v->is_u64 && v->u64_val == expected;
}

inline bool bool_is(const JsonValue &obj, const char *key, bool expected) {
    const auto *v = obj.find(key);
    return v && v->is_bool() && v->bool_val == expected;
}

inline bool null_field(const JsonValue &obj, const char *key) {
    const auto *v = obj.find(key);
    return v && v->is_null();
}

inline bool text_is(const JsonValue &obj, const char *key, const std::string &expected) {
    const auto *v = obj.find(key);
    return v && v->is_string() && v->str_val == expected;
}

inline bool validate_paths(const JsonValue &obj, uint64_t slots) {
    const auto *paths = obj.find("path_words");
    if (!paths || !paths->is_array() || paths->arr_val.size() != 4) return false;
    bool seen[2][2] = {};
    for (const auto &p : paths->arr_val) {
        const bool candidate = text_is(p, "path", "candidate");
        const bool down = number_is(p, "projection", 1);
        if ((!candidate && !text_is(p, "path", "control")) ||
            (!down && !number_is(p, "projection", 0)) || seen[candidate][down]) return false;
        seen[candidate][down] = true;
        const auto expected = !candidate ? scalar_control_variant() :
                              down ? down_candidate_variant() : gate_up_candidate_variant();
        const uint64_t groups = slots * (down ? 512 : 256);
        const uint64_t direct = candidate ? groups : 0;
        if (!text_is(p, "variant", f11_gemv_variant_name(expected)) ||
            !number_is(p, "checks", slots) || !number_is(p, "groups", groups) ||
            !number_is(p, "predicted_direct", direct) || !number_is(p, "gpu_direct", direct) ||
            !number_is(p, "mismatches", 0)) return false;
    }
    return true;
}

inline bool validate_sublayer(const JsonValue &sub) {
    for (const char *key : {"passed", "routes_recomputed", "host_reference", "routes_match_host",
                            "dispatches_as_planned", "slot_layouts_as_planned", "routes_same_in_every_run"}) {
        if (!bool_is(sub, key, true)) return false;
    }
    if (!number_is(sub, "nonfinite_outputs", 0) || !number_is(sub, "silu_values_beyond_bound", 0) ||
        !number_is(sub, "silu_values", 4608) || !number_is(sub, "silu_values_expected", 4608) ||
        !null_field(sub, "host_reference_error") || !null_field(sub, "plan_fault")) return false;
    const auto *ran = sub.find("comparisons_ran"), *diff = sub.find("first_difference");
    for (const char *key : {"bf16_vs_host", "f11_control_vs_bf16", "f11_candidate_vs_bf16", "untraced_vs_traced"}) {
        if (!ran || !diff || !bool_is(*ran, key, true) || !null_field(*diff, key)) return false;
    }
    const auto *runs = sub.find("runs");
    if (!runs || !runs->is_array() || runs->arr_val.size() != 4) return false;
    const char *names[] = {"bf16", "f11_control", "f11_candidate", "f11_candidate_untraced"};
    const auto control = f11_gemv_variant_name(scalar_control_variant());
    for (size_t i = 0; i < 4; ++i) {
        const auto &run = runs->arr_val[i];
        const bool kernels_ok = i == 0 ? null_field(run, "gate_up_kernel") && null_field(run, "down_kernel") :
            text_is(run, "gate_up_kernel", i == 1 ? control : f11_gemv_variant_name(gate_up_candidate_variant())) &&
            text_is(run, "down_kernel", i == 1 ? control : f11_gemv_variant_name(down_candidate_variant()));
        if (!text_is(run, "name", names[i]) || !bool_is(run, "traced", i != 3) || !kernels_ok ||
            !number_is(run, "router_dispatches", 1) || !number_is(run, "sublayer_dispatches", 23) ||
            !number_is(run, "planned_sublayer_dispatches", 23)) return false;
    }
    return true;
}

// Cross-check every per-layer ledger and per-input run against the pinned full/all sweep.
// A top-level closed flag alone cannot rule out dropped, duplicated or failed rows.
inline bool validate_full_ledger(const JsonValue &root, const JsonValue &cov) {
    const auto *failures = root.find("failures"), *layers = root.find("layers"), *subs = root.find("sublayers");
    const auto *differing = cov.find("host_differing");
    if (!number_is(root, "failure_count", 0) || !failures || !failures->is_array() || !failures->arr_val.empty() ||
        !differing || !number_is(*differing, "sublayers", 0) ||
        !number_is(cov, "dispatches", 62976) || !number_is(cov, "output_comparisons", 62976) ||
        !number_is(cov, "packed_bytes", 45915045888ull) || !number_is(cov, "exception_bytes", 935252630) ||
        !validate_paths(cov, 10496) || !layers || !layers->is_array() || layers->arr_val.size() != 41 ||
        !subs || !subs->is_array() || subs->arr_val.size() != 80) return false;
    uint64_t remaining = 935252630;
    for (size_t i = 0; i < layers->arr_val.size(); ++i) {
        const auto &l = layers->arr_val[i];
        const auto *ex = l.find("exception_bytes");
        if (!text_is(l, "group", i < 40 ? "main" : "mtp") || !number_is(l, "layer", i < 40 ? i : 0) ||
            !number_is(l, "slots", 256) || !number_is(l, "projections", 512) ||
            !number_is(l, "output_comparisons", 1536) || !number_is(l, "packed_bytes", 1119879168) ||
            !ex || !ex->is_u64 || !ex->u64_val || ex->u64_val > remaining ||
            !number_is(l, "sublayers", i < 40 ? 2 : 0) || !number_is(l, "sublayers_failed", 0) ||
            !number_is(l, "f32_diffs", 0) || !number_is(l, "bf16_diffs", 0) || !number_is(l, "nonfinite", 0) ||
            !validate_paths(l, 256)) return false;
        remaining -= ex->u64_val;
    }
    for (size_t i = 0; i < subs->arr_val.size(); ++i) {
        const auto &sub = subs->arr_val[i];
        if (!text_is(sub, "group", "main") || !number_is(sub, "layer", i / 2) ||
            !number_is(sub, "input", i % 2) || !validate_sublayer(sub)) return false;
    }
    return remaining == 0;
}

// The compact schema records only a manifest digest. If the runner also embeds
// the extended manifest, bind every group and projection to that digest using
// the producer's canonical field order, regardless of input JSON formatting.
// Only reduced test policies may omit it (see the production-scale check in the caller).
inline bool check_embedded_manifest(const JsonValue &wm, WorkloadManifestInfo &info) {
    const auto *groups = wm.find("groups");
    if (!groups && !wm.find("forward_schedule_sha256") && !wm.find("route_archive_sha256")) return true;
    static const auto forward = schedule_sha256(selection_schedule(false));
    if (!groups || groups->arr_val.size() != kSelectionGroups ||
        !text_is(wm, "forward_schedule_sha256", forward) ||
        !text_is(wm, "route_archive_sha256", kRouteArchiveSha256)) return false;
    std::ostringstream canonical;
    canonical << forward << "\n[";
    const auto write_fields = [&](const JsonValue &obj, std::initializer_list<const char *> fields) {
        bool first = true;
        for (const auto *key : fields) {
            const auto *v = obj.find(key);
            if (!v) return false;
            canonical << (first ? "" : ",") << '"' << key << "\":";
            first = false;
            if (v->is_u64) canonical << v->u64_val;
            else if (v->is_string()) canonical << report::json_escape(v->str_val);
            else return false;
        }
        return true;
    };
    bool used[kSelectionSlots] = {};
    for (size_t i = 0; i < kSelectionGroups; ++i) {
        const auto &group = groups->arr_val[i];
        const auto *slots = group.find("slots");
        canonical << (i ? ",{" : "{");
        if (group.obj_val.size() != 6 || !text_is(group, "group", "main") ||
            !slots || slots->arr_val.size() != kRanks ||
            !write_fields(group, {"group", "layer", "input", "input_seed", "input_crc32c"})) return false;
        canonical << ",\"slots\":[";
        for (size_t rank = 0; rank < kRanks; ++rank) {
            const auto &slot = slots->arr_val[rank];
            const auto *pos = slot.find("physical_slot");
            canonical << (rank ? ",{" : "{");
            if (slot.obj_val.size() != 7 || !number_is(slot, "rank", rank) ||
                !pos || !pos->is_u64 || pos->u64_val >= kSelectionSlots || used[pos->u64_val] ||
                !write_fields(slot, {"rank", "expert_id", "weight_f32_bits", "physical_slot", "down_input_crc32c"}))
                return false;
            used[pos->u64_val] = true;
            for (const auto *key : {"gate_up", "down"}) {
                const auto *projection = slot.find(key);
                canonical << ",\"" << key << "\":{";
                if (!projection || projection->obj_val.size() != 8 ||
                    !write_fields(*projection, {"packed_offset", "bf16_offset", "store_offset", "packed_bytes",
                                                "exception_offset", "exception_bytes", "crc_block", "crc_orig"}))
                    return false;
                canonical << "}";
            }
            canonical << "}";
        }
        canonical << "]}";
    }
    canonical << "]";
    info.has_groups = true;
    return report::sha256_hex(canonical.str()) == info.manifest_sha256;
}

// Faults in a later cell still matter when the run failed or an earlier cell is incomplete.
inline bool collect_faults(const JsonValue &root, std::vector<Issue> &issues, bool &blocked,
                           std::vector<std::string> &controls, std::vector<std::string> &quarantined) {
    const auto *pools = root.find("pools");
    if (!pools) return false;
    bool found = false;
    for (const auto &pool : pools->arr_val) {
        // A preflight may stop the run before the first timed workload exists.
        // Memory failures leave the experiment open without blaming a kernel.
        const auto *pf = pool.find("preflight");
        if (pf && bool_is(*pf, "qualified", false)) {
            const auto *failure = pf->find("first_failure");
            if (!failure || !text_is(*failure, "operation", "memory")) {
                const auto *config = failure ? failure->find("config") : nullptr;
                if (config && config->is_string())
                    quarantine_for_config(config->str_val, blocked, controls, quarantined);
                found = true;
                add_issue(issues, Outcome::kInvalidated, "selection_run", "exactness", "pool qualification failed");
            } else {
                add_issue(issues, Outcome::kOpen, "selection_run", "allocation", "pool memory check failed");
                found = true;
            }
        }
        const auto *workloads = pool.find("workloads");
        if (!workloads) continue;
        for (const auto &wl : workloads->arr_val) {
            const auto *name = wl.find("name"), *configs = wl.find("configs");
            const auto *spec = name ? find_workload_spec(name->str_val) : nullptr;
            if (!spec || !configs) continue;
            for (const auto &cfg : configs->arr_val) {
                const auto *key = cfg.find("name"), *ex = cfg.find("exactness"), *samples = cfg.find("samples");
                if (!key || std::find(spec->configs.begin(), spec->configs.end(), key->str_val) == spec->configs.end())
                    continue;
                bool fault = ex && bool_is(*ex, "qualified", false);
                if (ex) {
                    for (const char *field : {"f32_diffs", "bf16_diffs", "nonfinite", "route_mismatches",
                                              "binding_errors", "path_mismatches"}) {
                        const auto *v = ex->find(field);
                        if (v && v->is_u64 && v->u64_val) fault = true;
                    }
                }
                if (samples && !fault) {
                    for (const auto &sample : samples->arr_val) {
                        const auto *n = sample.find("dispatches");
                        if (bool_is(sample, "output_verified", false) ||
                            (n && n->is_u64 && n->u64_val != spec->expected_dispatches)) {
                            fault = true;
                            break;
                        }
                    }
                }
                if (!fault) continue;
                found = true;
                quarantine_for_config(key->str_val, blocked, controls, quarantined);
                add_issue(issues, Outcome::kInvalidated, "selection_run", "exactness",
                          "failed exactness or output verification on " + name->str_val + "/" + key->str_val);
            }
        }
    }
    return found;
}

}  // namespace detail

// ------------------------------------------------------------------ full gate validator

inline bool parse_and_validate_full_gate(const std::string &json_bytes,
                                         const std::string &file_sha256,
                                         const SelectionPolicy &policy,
                                         FullGateSummary &out,
                                         std::vector<Issue> &issues) {
    using namespace detail;
    out = FullGateSummary{};
    out.sha256 = file_sha256;

    JsonValue root;
    std::string perr;
    if (!json_strict::parse(json_bytes, root, perr) || !root.is_object()) {
        add_issue(issues, Outcome::kOpen, "full_gate", "json", "failed strict JSON parse: " + perr);
        return false;
    }

    uint64_t sv = 0;
    std::string kind, mode, part, status;
    bool passed = false, gate_closed = false;
    std::string e;
    if (!req_u64(root, "schema_version", sv, e) || sv != static_cast<uint64_t>(kFullGateSchemaVersion)) {
        add_issue(issues, Outcome::kOpen, "full_gate", "schema_version",
                  "full gate report must have schema_version=3");
        return false;
    }
    if (!req_str(root, "kind", kind, e) || kind != kKindFullGate ||
        !req_str(root, "mode", mode, e) || mode != "full" ||
        !req_str(root, "part", part, e) || part != "all") {
        add_issue(issues, Outcome::kOpen, "full_gate", "part",
                  "full gate requires kind='real_checkpoint_full', mode='full', part='all' (partial sweeps rejected)");
        return false;
    }
    if (!req_str(root, "run_id", out.run_id, e) || !valid_tag(out.run_id) ||
        !req_str(root, "repo_revision", out.repo_revision, e) || !clean_revision(out.repo_revision)) {
        add_issue(issues, Outcome::kOpen, "full_gate", "repo_revision",
                  "invalid run_id or missing clean Git revision in full gate");
        return false;
    }
    if (!req_str(root, "status", status, e) || status != "passed" ||
        !req_bool(root, "passed", passed, e) || !passed ||
        !req_bool(root, "gate_closed", gate_closed, e) || !gate_closed) {
        add_issue(issues, Outcome::kOpen, "full_gate", "gate_closed",
                  "full gate did not pass and close");
        return false;
    }
    const JsonValue *err_v = root.find("error");
    if (!err_v || !err_v->is_null()) {
        add_issue(issues, Outcome::kOpen, "full_gate", "error", "full gate report has non-null error");
        return false;
    }
    if (!check_report_write(root, policy.require_report_write_both, e)) {
        add_issue(issues, Outcome::kOpen, "full_gate", "report_write", e);
        return false;
    }

    if (!req_str(root, "expected_revision", out.checkpoint.expected, e) ||
        !req_str(root, "source_revision", out.checkpoint.source, e) ||
        !req_str(root, "source_revision_evidence", out.checkpoint.evidence, e)) {
        add_issue(issues, Outcome::kOpen, "full_gate", "source_revision",
                  "full gate missing observed checkpoint provenance (expected_revision, source_revision, source_revision_evidence)");
        return false;
    }
    if (out.checkpoint.expected != policy.expected_revision ||
        out.checkpoint.source != out.checkpoint.expected ||
        !is_valid_revision_evidence(out.checkpoint.evidence)) {
        add_issue(issues, Outcome::kOpen, "full_gate", "source_revision",
                  "full gate checkpoint revision mismatch or invalid evidence");
        return false;
    }

    if (!valid_window(root, out.started_utc, out.finished_utc) || !parse_identity(root, out.identity) ||
        !req_u64(root, "seed", out.seed, e) || out.seed != 1 ||
        !req_str(root, "expert_tag", out.expert_tag, e) || !valid_tag(out.expert_tag) ||
        !req_str(root, "resident_tag", out.resident_tag, e) || !valid_tag(out.resident_tag) ||
        !req_str(root, "kernel_sha256", out.kernel_sha256, e) || !is_hex64_lower(out.kernel_sha256)) {
        add_issue(issues, Outcome::kOpen, "full_gate", "provenance",
                  "invalid full gate timestamps, build, stores, seed or kernel digest");
        return false;
    }
    const JsonValue *dev_v = root.find("device");
    const JsonValue *cs_v = root.find("compiler_settings");
    if (!dev_v || !parse_device_caps(*dev_v, out.device, e) ||
        !cs_v || !parse_compiler_settings(*cs_v, out.compiler_settings, e)) {
        add_issue(issues, Outcome::kOpen, "full_gate", "metal_settings", e.empty() ? "invalid device/compiler settings" : e);
        return false;
    }

    const JsonValue *cov = root.find("coverage");
    if (!cov || !cov->is_object()) {
        add_issue(issues, Outcome::kOpen, "full_gate", "coverage", "missing coverage object");
        return false;
    }
    bool ledger_closed = false;
    const JsonValue *cov_err = cov->find("error");
    if (!req_bool(*cov, "closed", ledger_closed, e) || !ledger_closed || !cov_err || !cov_err->is_null()) {
        add_issue(issues, Outcome::kOpen, "full_gate", "coverage", "full gate ledger is not closed");
        return false;
    }

    uint64_t f32_diffs = 0, bf16_diffs = 0, nonfinite = 0;
    uint64_t sublayers_failed = 0, sublayers = 0, sub_hc = 0, sub_hm = 0;
    uint64_t host_comps = 0, slots = 0, projections = 0, sub_layers = 0;
    if (!req_u64(*cov, "f32_diffs", f32_diffs, e) ||
        !req_u64(*cov, "bf16_diffs", bf16_diffs, e) ||
        !req_u64(*cov, "nonfinite", nonfinite, e) ||
        !req_u64(*cov, "sublayers_failed", sublayers_failed, e) ||
        !req_u64(*cov, "sublayers", sublayers, e) ||
        !req_u64(*cov, "sublayers_host_compared", sub_hc, e) ||
        !req_u64(*cov, "sublayers_host_matched", sub_hm, e) ||
        !req_u64(*cov, "host_comparisons", host_comps, e) ||
        !req_u64(*cov, "slots", slots, e) ||
        !req_u64(*cov, "projections", projections, e) ||
        !req_u64(*cov, "sublayer_layers", sub_layers, e)) {
        add_issue(issues, Outcome::kOpen, "full_gate", "coverage", e);
        return false;
    }
    if (f32_diffs != 0 || bf16_diffs != 0 || nonfinite != 0 || sublayers_failed != 0 ||
        sub_hc != sublayers || sub_hm != sublayers || sublayers == 0) {
        add_issue(issues, Outcome::kOpen, "full_gate", "coverage",
                  "full gate recorded diffs, nonfinite outputs, or incomplete sublayer host comparisons");
        return false;
    }

    for (const char *path_key : {"control", "candidate"}) {
        const JsonValue *pobj = cov->find(path_key);
        if (!pobj || !pobj->is_object()) {
            add_issue(issues, Outcome::kOpen, "full_gate", path_key, "missing coverage path summary");
            return false;
        }
        uint64_t mc = 0, mtpc = 0, rep = 0, unexp = 0, pb = 0, eb = 0;
        if (!req_u64(*pobj, "main_comparisons", mc, e) ||
            !req_u64(*pobj, "mtp_comparisons", mtpc, e) ||
            !req_u64(*pobj, "repeated", rep, e) ||
            !req_u64(*pobj, "unexpected", unexp, e) ||
            !req_u64(*pobj, "packed_bytes", pb, e) ||
            !req_u64(*pobj, "exception_bytes", eb, e)) {
            add_issue(issues, Outcome::kOpen, "full_gate", path_key, e);
            return false;
        }
        if (rep != 0 || unexp != 0) {
            add_issue(issues, Outcome::kOpen, "full_gate", path_key, "repeated or unexpected comparisons in full gate");
            return false;
        }
        if (policy.require_full_gate_pinned_coverage) {
            if (mc != 20480ull || mtpc != 512ull || pb != 45915045888ull || eb != 935252630ull) {
                add_issue(issues, Outcome::kOpen, "full_gate", path_key,
                          "full gate coverage counts/bytes do not match pinned Qwen4 totals");
                return false;
            }
        }
    }

    if (policy.require_full_gate_pinned_coverage) {
        if (host_comps != 20992ull || slots != 10496ull || projections != 20992ull ||
            sub_layers != 40ull || sublayers != 80ull) {
            add_issue(issues, Outcome::kOpen, "full_gate", "coverage",
                      "full gate totals do not match pinned 10496 slots / 20992 projections / 40 layers / 80 sublayers");
            return false;
        }
    }

    if (policy.require_full_gate_pinned_coverage && !validate_full_ledger(root, *cov)) {
        add_issue(issues, Outcome::kOpen, "full_gate", "coverage",
                  "inconsistent failure, path, layer or sublayer ledger");
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ selection run validator

inline bool parse_and_validate_selection_run(const std::string &json_bytes,
                                             const std::string &file_sha256,
                                             const SelectionPolicy &policy,
                                             ParsedRunSummary &out,
                                             std::vector<Issue> &issues,
                                             bool &signoff_blocked,
                                             std::vector<std::string> &invalid_controls,
                                             std::vector<std::string> &quarantined_candidates) {
    using namespace detail;
    out = ParsedRunSummary{};
    out.sha256 = file_sha256;

    JsonValue root;
    std::string perr;
    if (!json_strict::parse(json_bytes, root, perr) || !root.is_object()) {
        add_issue(issues, Outcome::kOpen, "selection_run", "json", "failed strict JSON parse: " + perr);
        return false;
    }

    uint64_t sv = 0, pv = 0;
    std::string kind, e;
    if (!req_u64(root, "schema_version", sv, e) || sv != static_cast<uint64_t>(kSelectionSchemaVersion) ||
        !req_u64(root, "payload_version", pv, e) || pv != static_cast<uint64_t>(kSelectionPayloadVersion) ||
        !req_str(root, "kind", kind, e) || kind != kKindSelectionRun) {
        add_issue(issues, Outcome::kOpen, "selection_run", "schema",
                  "run report must have schema_version=4, payload_version=1, kind='f11_kernel_selection_run'");
        return false;
    }

    if (collect_faults(root, issues, signoff_blocked, invalid_controls, quarantined_candidates)) return false;

    if (!req_str(root, "run_id", out.run_id, e) || !valid_tag(out.run_id) ||
        !valid_window(root, out.started_utc, out.finished_utc) ||
        !req_u64(root, "run", out.run_number, e) || out.run_number == 0 ||
        !req_str(root, "run_order", out.run_order, e) ||
        out.run_order != (out.run_number % 2 ? "forward" : "reverse") ||
        !text_is(root, "mode", "run" + std::to_string(out.run_number))) {
        add_issue(issues, Outcome::kOpen, "selection_run", "run_header",
                  "missing or invalid run_id, timestamps, run number, or run_order");
        return false;
    }

    std::string status;
    bool passed = false;
    const JsonValue *err_v = root.find("error");
    if (!req_str(root, "status", status, e) || !req_bool(root, "passed", passed, e) ||
        status != "passed" || !passed || !err_v || !err_v->is_null()) {
        std::string stage;
        const bool trial_fault = err_v && req_str(*err_v, "stage", stage, e) &&
                                 (stage == "timing" || stage == "exactness" || stage == "verification");
        add_issue(issues, trial_fault ? Outcome::kInvalidated : Outcome::kOpen, "selection_run",
                  "failed_run_rejected", "failed or incomplete selection run cannot qualify");
        return false;
    }

    if (!check_report_write(root, policy.require_report_write_both, e)) {
        add_issue(issues, Outcome::kOpen, "selection_run", "report_write", e);
        return false;
    }

    if (!req_str(root, "repo_revision", out.repo_revision, e) || !clean_revision(out.repo_revision) ||
        !req_u64(root, "seed", out.seed, e) || out.seed != 1 || !parse_identity(root, out.identity)) {
        add_issue(issues, Outcome::kOpen, "selection_run", "repo_revision",
                  "missing clean Git revision, qualification identity or frozen seed");
        return false;
    }

    if (!req_str(root, "expected_revision", out.checkpoint.expected, e) ||
        !req_str(root, "source_revision", out.checkpoint.source, e) ||
        !req_str(root, "source_revision_evidence", out.checkpoint.evidence, e) ||
        out.checkpoint.expected != policy.expected_revision ||
        out.checkpoint.source != out.checkpoint.expected ||
        !is_valid_revision_evidence(out.checkpoint.evidence)) {
        add_issue(issues, Outcome::kOpen, "selection_run", "source_revision",
                  "run checkpoint revision mismatch or invalid evidence");
        return false;
    }

    if (!req_bool(root, "interrupted", out.interrupted, e)) {
        add_issue(issues, Outcome::kOpen, "selection_run", "interrupted", e);
        return false;
    }
    if (out.interrupted) {
        add_issue(issues, Outcome::kOpen, "selection_run", "interrupted", "documented interruption invalidates comparability");
        return false;
    }

    const JsonValue *build_v = root.find("build");
    const JsonValue *tc_v = build_v ? build_v->find("toolchain") : nullptr;
    if (!tc_v || !tc_v->is_object() ||
        !req_str(*tc_v, "compiler", out.toolchain.compiler, e) ||
        !req_str(*tc_v, "cxx_standard", out.toolchain.cxx_standard, e) ||
        !req_str(*tc_v, "flags_fingerprint", out.toolchain.flags_fingerprint, e) ||
        out.toolchain.flags_fingerprint != out.identity.build || out.toolchain.compiler == "unknown" ||
        out.toolchain.cxx_standard != "c++17") {
        add_issue(issues, Outcome::kOpen, "selection_run", "toolchain", "missing or invalid build.toolchain");
        return false;
    }

    const JsonValue *host_v = root.find("host");
    if (!host_v || !host_v->is_object() ||
        !req_str(*host_v, "os_name", out.host.os_name, e) ||
        !req_str(*host_v, "os_version", out.host.os_version, e) ||
        !req_str(*host_v, "os_build", out.host.os_build, e) ||
        !req_str(*host_v, "kernel_release", out.host.kernel_release, e) ||
        !req_str(*host_v, "architecture", out.host.architecture, e) ||
        !opt_nullable_str(*host_v, "power_source", out.host.power_source, e) ||
        !opt_nullable_str(*host_v, "power_mode", out.host.power_mode, e) ||
        !opt_nullable_str(*host_v, "thermal_state_start", out.host.thermal_state_start, e) ||
        !opt_nullable_str(*host_v, "thermal_state_end", out.host.thermal_state_end, e)) {
        add_issue(issues, Outcome::kOpen, "selection_run", "host", e.empty() ? "missing host object" : e);
        return false;
    }
    const JsonValue *lpm_v = host_v->find("low_power_mode");
    if (!lpm_v || (!lpm_v->is_null() && !lpm_v->get_bool(out.host.low_power_mode))) {
        add_issue(issues, Outcome::kOpen, "selection_run", "host.low_power_mode",
                  "host.low_power_mode must be boolean or null");
        return false;
    }
    out.host.has_low_power_mode = !lpm_v->is_null();
    if ((!out.host.power_source.empty() && !is_valid_power_source(out.host.power_source)) ||
        (!out.host.power_mode.empty() && !is_valid_power_mode(out.host.power_mode)) ||
        (!out.host.thermal_state_start.empty() && !is_valid_thermal_state(out.host.thermal_state_start)) ||
        (!out.host.thermal_state_end.empty() && !is_valid_thermal_state(out.host.thermal_state_end))) {
        add_issue(issues, Outcome::kOpen, "selection_run", "host", "invalid power or thermal enum value");
        return false;
    }
    if (out.host.power_source == "battery_power" ||
        (out.host.has_low_power_mode && !out.host.power_mode.empty() &&
         out.host.low_power_mode != (out.host.power_mode == "low_power"))) {
        add_issue(issues, Outcome::kOpen, "selection_run", "power", "battery power or inconsistent power mode");
        return false;
    }
    if (is_thermal_throttled(out.host.thermal_state_start) || is_thermal_throttled(out.host.thermal_state_end)) {
        add_issue(issues, Outcome::kOpen, "selection_run", "thermal_throttling",
                  "run recorded serious/critical thermal throttling");
        return false;
    }

    const JsonValue *stores_v = root.find("stores");
    bool exp_open = false, res_open = false;
    if (!stores_v || !stores_v->is_object() ||
        !req_bool(*stores_v, "expert_store_open", exp_open, e) || !exp_open ||
        !req_bool(*stores_v, "resident_store_open", res_open, e) || !res_open ||
        !req_str(*stores_v, "expert_tag", out.expert_tag, e) || !valid_tag(out.expert_tag) ||
        !req_str(*stores_v, "resident_tag", out.resident_tag, e) || !valid_tag(out.resident_tag)) {
        add_issue(issues, Outcome::kOpen, "selection_run", "stores",
                  "both expert and resident stores must be open with valid tags");
        return false;
    }

    if (!req_str(root, "kernel_sha256", out.kernel_sha256, e) || !is_hex64_lower(out.kernel_sha256)) {
        add_issue(issues, Outcome::kOpen, "selection_run", "kernel_sha256", "missing or invalid kernel_sha256");
        return false;
    }
    const JsonValue *dev_v = root.find("device");
    const JsonValue *cs_v = root.find("compiler_settings");
    if (!dev_v || !parse_device_caps(*dev_v, out.device, e) ||
        !cs_v || !parse_compiler_settings(*cs_v, out.compiler_settings, e)) {
        add_issue(issues, Outcome::kOpen, "selection_run", "metal_settings",
                  e.empty() ? "invalid device/compiler_settings" : e);
        return false;
    }

    // Workload manifest validation.
    const JsonValue *wm_v = root.find("workload_manifest");
    if (!wm_v || !wm_v->is_object()) {
        add_issue(issues, Outcome::kOpen, "selection_run", "workload_manifest", "missing workload_manifest");
        return false;
    }
    uint64_t sc = 0, gc = 0, cyc = 0;
    if (!req_u64(*wm_v, "manifest_version", out.manifest.manifest_version, e) || out.manifest.manifest_version != 1 ||
        !req_str(*wm_v, "manifest_sha256", out.manifest.manifest_sha256, e) || !is_hex64_lower(out.manifest.manifest_sha256) ||
        !req_u64(*wm_v, "seed", out.manifest.seed, e) || out.manifest.seed != out.seed ||
        !req_u64(*wm_v, "slot_count", sc, e) || !sc || sc != policy.expected_slots ||
        !req_u64(*wm_v, "group_count", gc, e) || !gc || gc != policy.expected_groups ||
        !req_u64(*wm_v, "cycles", cyc, e) || !cyc || cyc != policy.expected_cycles ||
        !req_u64(*wm_v, "min_reuse_distance_bytes", out.manifest.min_reuse_distance_bytes, e) ||
        out.manifest.min_reuse_distance_bytes != policy.min_reuse_distance_bytes ||
        !check_embedded_manifest(*wm_v, out.manifest)) {
        add_issue(issues, Outcome::kOpen, "selection_run", "workload_manifest",
                  "altered or non-conforming workload_manifest parameters");
        return false;
    }
    out.manifest.slot_count = static_cast<uint32_t>(sc);
    out.manifest.group_count = static_cast<uint32_t>(gc);
    out.manifest.cycles = static_cast<uint32_t>(cyc);
    const JsonValue *obs_reuse = wm_v->find("observed_min_reuse_distance_bytes");
    if (!obs_reuse || !obs_reuse->is_object() ||
        !req_u64(*obs_reuse, "gate_up", out.manifest.observed_gate_up_reuse_bytes, e) ||
        !req_u64(*obs_reuse, "down", out.manifest.observed_down_reuse_bytes, e) ||
        out.manifest.observed_gate_up_reuse_bytes < policy.min_reuse_distance_bytes ||
        out.manifest.observed_down_reuse_bytes < policy.min_reuse_distance_bytes) {
        add_issue(issues, Outcome::kOpen, "selection_run", "workload_manifest",
                  "observed reuse distance below required threshold");
        return false;
    }

    // With a complete rotation, the next eight-way visit follows exactly the
    // other 47 groups. Counts refer to packed bytes, excluding exception data.
    constexpr uint64_t intervening = kSelectionSlots - kSelectionSlots / kSelectionGroups;
    if (sc == kSelectionSlots && gc == kSelectionGroups &&
        (out.manifest.observed_gate_up_reuse_bytes != intervening * kGateUpPackedBytes ||
         out.manifest.observed_down_reuse_bytes != intervening * kDownPackedBytes)) {
        add_issue(issues, Outcome::kOpen, "selection_run", "workload_manifest",
                  "observed reuse does not match the frozen packed schedule");
        return false;
    }

    // Two runs can agree on a bare digest that describes no workload. The runner
    // embeds the groups, so a production-scale run without them is unverified.
    if (sc == kSelectionSlots && gc == kSelectionGroups && !out.manifest.has_groups) {
        add_issue(issues, Outcome::kOpen, "selection_run", "workload_manifest",
                  "workload_manifest has a digest but no groups to check it against");
        return false;
    }

    // Pools -> Workloads -> Configs -> Samples.
    const JsonValue *pools_v = root.find("pools");
    if (!pools_v || !pools_v->is_array()) {
        add_issue(issues, Outcome::kOpen, "selection_run", "pools", "missing pools array");
        return false;
    }

    bool ok = true;
    for (const auto &pool_obj : pools_v->arr_val) {
        if (!pool_obj.is_object()) {
            add_issue(issues, Outcome::kOpen, "selection_run", "pools", "pool entry is not an object");
            return false;
        }
        std::string pool_name;
        if (!req_str(pool_obj, "name", pool_name, e) || !is_known_pool_name(pool_name)) {
            add_issue(issues, Outcome::kOpen, "selection_run", "pools", "unknown or missing pool name");
            return false;
        }
        if (out.stats.count(pool_name)) {
            add_issue(issues, Outcome::kOpen, "selection_run", "pools", "duplicate pool '" + pool_name + "'");
            return false;
        }
        const JsonValue *wls_v = pool_obj.find("workloads");
        if (!wls_v || !wls_v->is_array()) {
            add_issue(issues, Outcome::kOpen, "selection_run", "workloads", "missing workloads array in " + pool_name);
            return false;
        }

        for (const auto &wl_obj : wls_v->arr_val) {
            if (!wl_obj.is_object()) {
                add_issue(issues, Outcome::kOpen, "selection_run", "workloads", "workload entry is not an object");
                return false;
            }
            std::string wl_name;
            if (!req_str(wl_obj, "name", wl_name, e)) {
                add_issue(issues, Outcome::kOpen, "selection_run", "workloads", e);
                return false;
            }
            const WorkloadSpec *wspec = find_workload_spec(wl_name);
            if (!wspec) {
                add_issue(issues, Outcome::kOpen, "selection_run", "workloads", "unknown workload");
                return false;
            }
            if (out.stats[pool_name].count(wl_name)) {
                add_issue(issues, Outcome::kOpen, "selection_run", "workloads",
                          "duplicate workload '" + wl_name + "' in pool '" + pool_name + "'");
                return false;
            }

            const JsonValue *cfgs_v = wl_obj.find("configs");
            if (!cfgs_v || !cfgs_v->is_array()) {
                add_issue(issues, Outcome::kOpen, "selection_run", "configs", "missing configs array");
                return false;
            }

            const uint64_t items_per_cycle = wspec->per_slot ? out.manifest.slot_count : out.manifest.group_count;
            const uint64_t expected_total = static_cast<uint64_t>(out.manifest.cycles) * items_per_cycle;
            const uint64_t width = wspec->configs.size();
            const uint64_t cycle_length = items_per_cycle * width;
            struct DeferredBf16Claim {
                std::string cfg;
                bool has_gpu = false, claim_gpu = false;
                bool has_wall = false, claim_wall = false;
            };
            std::vector<DeferredBf16Claim> bf16_claims;

            for (const auto &cfg_obj : cfgs_v->arr_val) {
                if (!cfg_obj.is_object()) {
                    add_issue(issues, Outcome::kOpen, "selection_run", "configs", "config entry is not an object");
                    return false;
                }
                std::string cfg_name, gu_var, dn_var;
                if (!req_str(cfg_obj, "name", cfg_name, e) ||
                    !opt_nullable_str(cfg_obj, "gate_up_variant", gu_var, e) ||
                    !opt_nullable_str(cfg_obj, "down_variant", dn_var, e)) {
                    add_issue(issues, Outcome::kOpen, "selection_run", "configs", e);
                    return false;
                }
                if (!check_config_variants(wl_name, cfg_name, gu_var, dn_var, e)) {
                    add_issue(issues, Outcome::kOpen, "selection_run", "wrong_kernel", e);
                    return false;
                }
                if (out.stats[pool_name][wl_name].count(cfg_name)) {
                    add_issue(issues, Outcome::kOpen, "selection_run", "configs",
                              "duplicate config '" + cfg_name + "' in " + pool_name + "/" + wl_name);
                    return false;
                }

                // Exactness gate check.
                const JsonValue *ex_v = cfg_obj.find("exactness");
                if (!ex_v || !ex_v->is_object()) {
                    add_issue(issues, Outcome::kOpen, "selection_run", "exactness",
                              "missing exactness object for " + pool_name + "/" + wl_name + "/" + cfg_name);
                    return false;
                }
                ConfigExactness ex;
                if (!req_bool(*ex_v, "qualified", ex.qualified, e) ||
                    !req_u64(*ex_v, "f32_diffs", ex.f32_diffs, e) ||
                    !req_u64(*ex_v, "bf16_diffs", ex.bf16_diffs, e) ||
                    !req_u64(*ex_v, "nonfinite", ex.nonfinite, e) ||
                    !req_u64(*ex_v, "route_mismatches", ex.route_mismatches, e) ||
                    !req_u64(*ex_v, "binding_errors", ex.binding_errors, e) ||
                    !req_u64(*ex_v, "path_mismatches", ex.path_mismatches, e)) {
                    add_issue(issues, Outcome::kOpen, "selection_run", "exactness", e);
                    return false;
                }
                out.exactness[pool_name][wl_name][cfg_name] = ex;
                if (!ex.clean()) {
                    quarantine_for_config(cfg_name, signoff_blocked, invalid_controls, quarantined_candidates);
                    add_issue(issues, Outcome::kInvalidated, "selection_run", "exactness",
                              "exactness failure on " + pool_name + "/" + wl_name + "/" + cfg_name);
                    ok = false;
                }

                // Samples check.
                const JsonValue *samples_v = cfg_obj.find("samples");
                if (!samples_v || !samples_v->is_array()) {
                    add_issue(issues, Outcome::kOpen, "selection_run", "samples",
                              "missing samples array for " + pool_name + "/" + wl_name + "/" + cfg_name);
                    return false;
                }
                if (!expected_total || samples_v->arr_val.size() != expected_total) {
                    add_issue(issues, Outcome::kOpen, "selection_run", "incomplete_samples",
                              "incorrect number of samples in " + pool_name + "/" + wl_name + "/" + cfg_name);
                    return false;
                }
                std::vector<uint8_t> seen_pair(static_cast<size_t>(expected_total), 0);
                ComputedSeriesStats st;
                st.gpu_samples.reserve(samples_v->arr_val.size());
                st.wall_samples.reserve(samples_v->arr_val.size());

                for (const auto &s_obj : samples_v->arr_val) {
                    if (!s_obj.is_object()) {
                        add_issue(issues, Outcome::kInvalidated, "selection_run", "samples", "sample entry is not an object");
                        ok = false;
                        break;
                    }
                    uint64_t cyc_idx = 0, item_idx = 0, ev_idx = 0, dispatches = 0;
                    bool verified = false;
                    double gpu_us = 0.0, wall_us = 0.0;
                    if (!req_u64(s_obj, "cycle", cyc_idx, e) ||
                        !req_u64(s_obj, "item", item_idx, e) ||
                        !req_u64(s_obj, "event_index", ev_idx, e) ||
                        !req_u64(s_obj, "dispatches", dispatches, e) ||
                        !req_bool(s_obj, "output_verified", verified, e)) {
                        add_issue(issues, Outcome::kInvalidated, "selection_run", "samples", e);
                        ok = false;
                        break;
                    }
                    if (!req_f64_pos(s_obj, "gpu_us", gpu_us, e) ||
                        !req_f64_pos(s_obj, "wall_us", wall_us, e)) {
                        add_issue(issues, Outcome::kInvalidated, "selection_run", "invalid_timing",
                                  "zero, negative, nonfinite, or non-numeric timing in " + pool_name + "/" + wl_name + "/" + cfg_name);
                        ok = false;
                        break;
                    }
                    if (!verified || dispatches != wspec->expected_dispatches) {
                        quarantine_for_config(cfg_name, signoff_blocked, invalid_controls, quarantined_candidates);
                        add_issue(issues, Outcome::kInvalidated, "selection_run", "sample_verification",
                                  "unverified output or wrong dispatch count on " + pool_name + "/" + wl_name + "/" + cfg_name);
                        ok = false;
                        break;
                    }
                    if (cyc_idx >= out.manifest.cycles || item_idx >= items_per_cycle ||
                        ev_idx / cycle_length >= out.manifest.cycles) {
                        add_issue(issues, Outcome::kInvalidated, "selection_run", "samples",
                                  "sample cycle/item/event index out of manifest bounds");
                        ok = false;
                        break;
                    }
                    const size_t flat = static_cast<size_t>(cyc_idx * items_per_cycle + item_idx);
                    if (seen_pair[flat]) {
                        add_issue(issues, Outcome::kInvalidated, "selection_run", "duplicate_sample",
                                  "duplicate (cycle, item) sample in " + pool_name + "/" + wl_name + "/" + cfg_name);
                        ok = false;
                        break;
                    }
                    seen_pair[flat] = 1;
                    // event_index counts measured visits within one pool/workload.
                    // Decode a block of F11 visits followed by its BF16 control.
                    const bool reverse = out.run_order == "reverse";
                    const auto cycle = ev_idx / cycle_length, offset = ev_idx % cycle_length;
                    const auto pos = reverse ? cycle_length - 1 - offset : offset;
                    const auto block = pos / width, lane = pos % width;
                    const auto visit = block * (width - 1) + lane;
                    const bool control = lane == width - 1;
                    const auto item = control ? block : visit % items_per_cycle;
                    const auto index = control ? 0 : 1 + (item + visit / items_per_cycle) % (width - 1);
                    if (cyc_idx != (reverse ? out.manifest.cycles - 1 - cycle : cycle) ||
                        item_idx != item || cfg_name != wspec->configs[index]) {
                        add_issue(issues, Outcome::kInvalidated, "selection_run", "event_index",
                                  "event does not match the paired schedule in " + pool_name + "/" + wl_name);
                        ok = false;
                        break;
                    }
                    st.gpu_samples.push_back(gpu_us);
                    st.wall_samples.push_back(wall_us);
                }

                if (!st.gpu_samples.empty()) {
                    st.sample_count = st.gpu_samples.size();
                    st.p50_gpu_us = compute_quantile(st.gpu_samples, 0.5);
                    st.p95_gpu_us = compute_quantile(st.gpu_samples, 0.95);
                    st.min_gpu_us = compute_min(st.gpu_samples);
                    st.mean_gpu_us = compute_mean(st.gpu_samples);
                    st.p50_wall_us = compute_quantile(st.wall_samples, 0.5);
                    st.p95_wall_us = compute_quantile(st.wall_samples, 0.95);
                    st.min_wall_us = compute_min(st.wall_samples);
                    st.mean_wall_us = compute_mean(st.wall_samples);
                }

                // Verify optional serialized summary against recomputed raw quantiles.
                if (ok) {
                    const JsonValue *sum_v = cfg_obj.find("summary");
                    if (sum_v && !sum_v->is_null()) {
                        if (!sum_v->is_object()) {
                            add_issue(issues, Outcome::kInvalidated, "selection_run", "forged_summary",
                                      "summary must be an object");
                            ok = false;
                        } else {
                            uint64_t sc_sum = 0;
                            if (!req_u64(*sum_v, "sample_count", sc_sum, e) || sc_sum != st.sample_count) {
                                add_issue(issues, Outcome::kInvalidated, "selection_run", "forged_summary",
                                          "summary.sample_count does not match raw samples");
                                ok = false;
                            }
                            const auto check_metric_sum = [&](const char *mname, double p50, double p95, double mn, double mean) {
                                const JsonValue *mv = sum_v->find(mname);
                                if (!mv || !mv->is_object()) {
                                    add_issue(issues, Outcome::kInvalidated, "selection_run", "forged_summary",
                                              std::string("missing summary.") + mname);
                                    ok = false;
                                    return;
                                }
                                double rp50 = 0.0, rp95 = 0.0;
                                if (!req_f64_pos(*mv, "p50", rp50, e) || !req_f64_pos(*mv, "p95", rp95, e) ||
                                    rp50 != p50 || rp95 != p95) {
                                    add_issue(issues, Outcome::kInvalidated, "selection_run", "forged_summary",
                                              std::string("summary.") + mname + " quantiles do not match raw samples");
                                    ok = false;
                                    return;
                                }
                                const JsonValue *min_v = mv->find("min");
                                if (min_v) {
                                    double rmin = 0.0;
                                    if (!min_v->get_f64(rmin) || rmin != mn) {
                                        add_issue(issues, Outcome::kInvalidated, "selection_run", "forged_summary",
                                                  std::string("summary.") + mname + ".min mismatch");
                                        ok = false;
                                        return;
                                    }
                                }
                                const JsonValue *mean_v = mv->find("mean");
                                if (mean_v) {
                                    double rmean = 0.0;
                                    if (!mean_v->get_f64(rmean) || rmean != mean) {
                                        add_issue(issues, Outcome::kInvalidated, "selection_run", "forged_summary",
                                                  std::string("summary.") + mname + ".mean mismatch");
                                        ok = false;
                                        return;
                                    }
                                }
                            };
                            if (ok) check_metric_sum("gpu_us", st.p50_gpu_us, st.p95_gpu_us, st.min_gpu_us, st.mean_gpu_us);
                            if (ok) check_metric_sum("wall_us", st.p50_wall_us, st.p95_wall_us, st.min_wall_us, st.mean_wall_us);
                        }
                    }
                }

                // Collect optional claimed_bf16_speedup to reject forged equality/loss claims.
                const JsonValue *claim_v = cfg_obj.find("claimed_bf16_speedup");
                if (claim_v && !claim_v->is_null()) {
                    if (!claim_v->is_object()) {
                        add_issue(issues, Outcome::kInvalidated, "selection_run", "forged_bf16_claim",
                                  "claimed_bf16_speedup must be an object");
                        ok = false;
                    } else {
                        DeferredBf16Claim dc;
                        dc.cfg = cfg_name;
                        if (const JsonValue *gv = claim_v->find("gpu_us")) {
                            if (!gv->get_bool(dc.claim_gpu)) {
                                add_issue(issues, Outcome::kInvalidated, "selection_run", "forged_bf16_claim",
                                          "claimed_bf16_speedup.gpu_us must be boolean");
                                ok = false;
                            }
                            dc.has_gpu = true;
                        }
                        if (const JsonValue *wv = claim_v->find("wall_us")) {
                            if (!wv->get_bool(dc.claim_wall)) {
                                add_issue(issues, Outcome::kInvalidated, "selection_run", "forged_bf16_claim",
                                          "claimed_bf16_speedup.wall_us must be boolean");
                                ok = false;
                            }
                            dc.has_wall = true;
                        }
                        bf16_claims.push_back(dc);
                    }
                }

                out.stats[pool_name][wl_name][cfg_name] = std::move(st);
            }

            if (ok) {
                for (const char *req_cfg : wspec->configs) {
                    if (!out.stats[pool_name][wl_name].count(req_cfg)) {
                        add_issue(issues, Outcome::kOpen, "selection_run", "missing_pair",
                                  std::string("missing config '") + req_cfg + "' in " + pool_name + "/" + wl_name);
                        return false;
                    }
                }
                const auto &bf16_st = out.stats[pool_name][wl_name].at("bf16");
                for (const auto &dc : bf16_claims) {
                    const auto &cfg_st = out.stats[pool_name][wl_name].at(dc.cfg);
                    if (dc.has_gpu && dc.claim_gpu && !bf16_speedup_strict(bf16_st.p50_gpu_us, cfg_st.p50_gpu_us)) {
                        add_issue(issues, Outcome::kInvalidated, "selection_run", "forged_bf16_claim",
                                  "claimed gpu_us BF16 speedup without strictly > 1.0 ratio on " +
                                      pool_name + "/" + wl_name + "/" + dc.cfg);
                        ok = false;
                    }
                    if (dc.has_wall && dc.claim_wall && !bf16_speedup_strict(bf16_st.p50_wall_us, cfg_st.p50_wall_us)) {
                        add_issue(issues, Outcome::kInvalidated, "selection_run", "forged_bf16_claim",
                                  "claimed wall_us BF16 speedup without strictly > 1.0 ratio on " +
                                      pool_name + "/" + wl_name + "/" + dc.cfg);
                        ok = false;
                    }
                }
            }
        }

        for (const auto &ws : workload_specs()) {
            if (!out.stats[pool_name].count(ws.name)) {
                add_issue(issues, Outcome::kOpen, "selection_run", "missing_workload",
                          std::string("missing workload '") + ws.name + "' in pool '" + pool_name + "'");
                return false;
            }
        }
    }

    if (!out.stats.count("real_main")) {
        add_issue(issues, Outcome::kOpen, "selection_run", "missing_pool", "missing required pool 'real_main'");
        return false;
    }
    if (policy.require_all_four_pools) {
        for (size_t i = 0; i < kNumRequiredPools; ++i) {
            if (!out.stats.count(kRequiredPools[i])) {
                add_issue(issues, Outcome::kOpen, "selection_run", "missing_pool",
                          std::string("missing required pool '") + kRequiredPools[i] + "'");
                return false;
            }
        }
    }

    return ok;
}

// ------------------------------------------------------------------ session manifest validation

inline bool validate_session_manifest(const std::string &manifest_bytes,
                                      const FullGateSummary &full,
                                      const ParsedRunSummary &r1,
                                      const ParsedRunSummary &r2,
                                      std::vector<Issue> &issues) {
    using namespace detail;
    JsonValue root;
    std::string perr;
    if (!json_strict::parse(manifest_bytes, root, perr) || !root.is_object()) {
        add_issue(issues, Outcome::kOpen, "session_manifest", "json", "failed strict JSON parse: " + perr);
        return false;
    }
    uint64_t mv = 0;
    std::string e;
    if (!req_u64(root, "manifest_version", mv, e) || mv != 1) {
        add_issue(issues, Outcome::kOpen, "session_manifest", "manifest_version",
                  "session_manifest.manifest_version must be 1");
        return false;
    }
    const JsonValue *fg = root.find("full_report");
    std::string fg_id, fg_sha;
    if (!fg || !fg->is_object() ||
        !req_str(*fg, "run_id", fg_id, e) ||
        !req_str(*fg, "sha256", fg_sha, e) ||
        fg_id != full.run_id || fg_sha != full.sha256) {
        add_issue(issues, Outcome::kOpen, "session_manifest", "full_report",
                  "session manifest full_report run_id/sha256 mismatch");
        return false;
    }
    const JsonValue *runs = root.find("runs");
    if (!runs || !runs->is_array() || runs->arr_val.size() != 2) {
        add_issue(issues, Outcome::kOpen, "session_manifest", "runs",
                  "session manifest runs must contain exactly 2 entries");
        return false;
    }
    bool seen1 = false, seen2 = false;
    for (const auto &entry : runs->arr_val) {
        if (!entry.is_object()) {
            add_issue(issues, Outcome::kOpen, "session_manifest", "runs", "session run entry is not an object");
            return false;
        }
        uint64_t rnum = 0;
        std::string rid, rsha;
        if (!req_u64(entry, "run", rnum, e) || !req_str(entry, "run_id", rid, e) || !req_str(entry, "sha256", rsha, e)) {
            add_issue(issues, Outcome::kOpen, "session_manifest", "runs", e);
            return false;
        }
        if (rnum == r1.run_number && rid == r1.run_id && rsha == r1.sha256 && !seen1) {
            seen1 = true;
        } else if (rnum == r2.run_number && rid == r2.run_id && rsha == r2.sha256 && !seen2) {
            seen2 = true;
        } else {
            add_issue(issues, Outcome::kOpen, "session_manifest", "runs",
                      "session manifest run entry does not match loaded run reports");
            return false;
        }
    }
    return seen1 && seen2;
}

// ------------------------------------------------------------------ full decision evaluation

inline SelectionDecision evaluate_selection(const std::string &full_gate_json,
                                            const std::string &full_gate_sha256,
                                            const std::string &run1_json,
                                            const std::string &run1_sha256,
                                            const std::string &run2_json,
                                            const std::string &run2_sha256,
                                            const std::string *session_manifest_json = nullptr,
                                            const SelectionPolicy &policy = SelectionPolicy::production()) {
    using namespace detail;
    SelectionDecision dec;

    dec.has_full_gate = parse_and_validate_full_gate(full_gate_json, full_gate_sha256, policy, dec.full_gate, dec.issues);
    dec.has_run1 = parse_and_validate_selection_run(run1_json, run1_sha256, policy, dec.run1, dec.issues,
                                                    dec.signoff_blocked, dec.invalid_controls, dec.quarantined_candidates);
    dec.has_run2 = parse_and_validate_selection_run(run2_json, run2_sha256, policy, dec.run2, dec.issues,
                                                    dec.signoff_blocked, dec.invalid_controls, dec.quarantined_candidates);

    const auto has_invalidated = [&]() {
        for (const auto &iss : dec.issues) {
            if (iss.severity == Outcome::kInvalidated) return true;
        }
        return false;
    };

    if (dec.has_full_gate && dec.has_run1 && dec.has_run2) {
        // Cross-run and full-gate comparability invariants.
        const auto check_eq = [&](bool cond, const char *field, const std::string &msg) {
            if (!cond) add_issue(dec.issues, Outcome::kOpen, "comparability", field, msg);
        };
        const FullGateSummary &fg = dec.full_gate;
        const ParsedRunSummary &r1 = dec.run1;
        const ParsedRunSummary &r2 = dec.run2;

        check_eq(r1.run_id != r2.run_id, "duplicate_run", "run1 and run2 share the same run_id");
        check_eq(r1.run_number != r2.run_number, "duplicate_run", "run1 and run2 share the same run number");
        check_eq(r1.run_id != fg.run_id && r2.run_id != fg.run_id, "duplicate_run", "full gate reused a run_id");
        check_eq(r1.run_order == "forward" && r2.run_order == "reverse" && r1.run_number < r2.run_number,
                 "run_order", "expected a forward run followed by a reverse run");
        check_eq(fg.finished_utc <= r1.started_utc && r1.finished_utc <= r2.started_utc,
                 "timestamps", "full gate and runs must be sequential");
        check_eq(r1.identity == fg.identity && r2.identity == fg.identity,
                 "qualification_identity", "build or store digests differ across full gate and runs");
        check_eq((r1.host.power_mode.empty() || r2.host.power_mode.empty() ||
                  r1.host.power_mode == r2.host.power_mode) &&
                 (!r1.host.has_low_power_mode || !r2.host.has_low_power_mode ||
                  r1.host.low_power_mode == r2.host.low_power_mode),
                 "power", "power modes differ between runs");

        check_eq(r1.repo_revision == fg.repo_revision && r2.repo_revision == fg.repo_revision,
                 "repo_revision", "repo_revision mismatch across full gate and runs");
        check_eq(r1.checkpoint.expected == fg.checkpoint.expected && r2.checkpoint.expected == fg.checkpoint.expected &&
                     r1.checkpoint.source == fg.checkpoint.source && r2.checkpoint.source == fg.checkpoint.source,
                 "source_revision", "checkpoint revision mismatch across full gate and runs");
        check_eq(r1.expert_tag == fg.expert_tag && r2.expert_tag == fg.expert_tag &&
                     r1.resident_tag == fg.resident_tag && r2.resident_tag == fg.resident_tag,
                 "store_tags", "expert_tag or resident_tag mismatch across full gate and runs");
        check_eq(r1.kernel_sha256 == fg.kernel_sha256 && r2.kernel_sha256 == fg.kernel_sha256,
                 "kernel_sha256", "kernel_sha256 mismatch across full gate and runs");
        check_eq(device_caps_equal(r1.device, fg.device) && device_caps_equal(r2.device, fg.device),
                 "device", "Metal device capabilities mismatch across full gate and runs");
        check_eq(compiler_settings_equal(r1.compiler_settings, fg.compiler_settings) &&
                     compiler_settings_equal(r2.compiler_settings, fg.compiler_settings),
                 "compiler_settings", "Metal compiler settings mismatch across full gate and runs");
        check_eq(r1.seed == fg.seed && r2.seed == fg.seed,
                 "seed", "seed mismatch across full gate and runs");

        check_eq(r1.manifest.has_groups == r2.manifest.has_groups &&
                     r1.manifest.manifest_version == r2.manifest.manifest_version &&
                     r1.manifest.manifest_sha256 == r2.manifest.manifest_sha256 &&
                     r1.manifest.seed == r2.manifest.seed &&
                     r1.manifest.slot_count == r2.manifest.slot_count &&
                     r1.manifest.group_count == r2.manifest.group_count &&
                     r1.manifest.cycles == r2.manifest.cycles &&
                     r1.manifest.min_reuse_distance_bytes == r2.manifest.min_reuse_distance_bytes &&
                     r1.manifest.observed_gate_up_reuse_bytes == r2.manifest.observed_gate_up_reuse_bytes &&
                     r1.manifest.observed_down_reuse_bytes == r2.manifest.observed_down_reuse_bytes,
                 "workload_manifest", "workload_manifest mismatch between run1 and run2");
        check_eq(r1.toolchain.compiler == r2.toolchain.compiler &&
                     r1.toolchain.cxx_standard == r2.toolchain.cxx_standard &&
                     r1.toolchain.flags_fingerprint == r2.toolchain.flags_fingerprint,
                 "toolchain", "toolchain mismatch between run1 and run2");
        check_eq(r1.host.os_name == r2.host.os_name &&
                     r1.host.os_version == r2.host.os_version &&
                     r1.host.os_build == r2.host.os_build &&
                     r1.host.kernel_release == r2.host.kernel_release &&
                     r1.host.architecture == r2.host.architecture,
                 "host", "OS environment mismatch between run1 and run2");

        if (session_manifest_json != nullptr) {
            validate_session_manifest(*session_manifest_json, fg, r1, r2, dec.issues);
        }
    }

    if (has_invalidated()) {
        dec.outcome = Outcome::kInvalidated;
        dec.passed = false;
        dec.decision_open = true;
        dec.has_selected_pair = false;
        if (dec.signoff_blocked) dec.decision_kind = "control_invalid_blocks_signoff";
        else if (!dec.quarantined_candidates.empty()) dec.decision_kind = "candidate_quarantined";
        else dec.decision_kind = "failed_run_rejected";
        return dec;
    }

    if (!dec.issues.empty() || !dec.has_full_gate || !dec.has_run1 || !dec.has_run2) {
        dec.outcome = Outcome::kOpen;
        dec.passed = false;
        dec.decision_open = true;
        dec.has_selected_pair = false;
        dec.decision_kind = "missing_or_incomparable_evidence";
        return dec;
    }

    // Section 1 decision rules on real_main GPU microseconds, evaluated independently per run.
    const ParsedRunSummary *runs[2] = {&dec.run1, &dec.run2};

    const auto stat_of = [&](size_t r, const std::string &wl, const std::string &cfg) -> const ComputedSeriesStats & {
        return runs[r]->stats.at("real_main").at(wl).at(cfg);
    };

    for (size_t r = 0; r < 2; ++r) {
        const auto &gu_s = stat_of(r, "eight_gate_up", "S");
        const auto &gu_g = stat_of(r, "eight_gate_up", "G");
        const bool g_p50 = ratio_le_exact(gu_g.p50_gpu_us, gu_s.p50_gpu_us, 95, 100);
        const bool g_p95 = ratio_le_exact(gu_g.p95_gpu_us, gu_s.p95_gpu_us, 105, 100);
        if (!g_p50) {
            dec.missed_thresholds.push_back(
                {runs[r]->run_number, "G", "eight_gate_up", "p50", gu_g.p50_gpu_us / gu_s.p50_gpu_us, 0.95});
        }
        if (!g_p95) {
            dec.missed_thresholds.push_back(
                {runs[r]->run_number, "G", "eight_gate_up", "p95", gu_g.p95_gpu_us / gu_s.p95_gpu_us, 1.05});
        }
        dec.gate_up_qualified[r] = g_p50 && g_p95;

        const auto &dn_s = stat_of(r, "eight_down", "S");
        const auto &dn_d = stat_of(r, "eight_down", "D");
        const bool d_p50 = ratio_le_exact(dn_d.p50_gpu_us, dn_s.p50_gpu_us, 95, 100);
        const bool d_p95 = ratio_le_exact(dn_d.p95_gpu_us, dn_s.p95_gpu_us, 105, 100);
        if (!d_p50) {
            dec.missed_thresholds.push_back(
                {runs[r]->run_number, "D", "eight_down", "p50", dn_d.p50_gpu_us / dn_s.p50_gpu_us, 0.95});
        }
        if (!d_p95) {
            dec.missed_thresholds.push_back(
                {runs[r]->run_number, "D", "eight_down", "p95", dn_d.p95_gpu_us / dn_s.p95_gpu_us, 1.05});
        }
        dec.down_qualified[r] = d_p50 && d_p95;

        const auto &fr_ss = stat_of(r, "fixed_routes", "SS");
        dec.pair_qualified[static_cast<size_t>(PairCode::kSS)][r] = true;
        for (PairCode p : {PairCode::kGS, PairCode::kSD, PairCode::kGD}) {
            const auto &fr_p = stat_of(r, "fixed_routes", pair_name(p));
            const bool chain_ok = ratio_le_exact(fr_p.p50_gpu_us, fr_ss.p50_gpu_us, 102, 100);
            if (!chain_ok) {
                dec.missed_thresholds.push_back(
                    {runs[r]->run_number, pair_name(p), "fixed_routes", "chain_p50",
                     fr_p.p50_gpu_us / fr_ss.p50_gpu_us, 1.02});
            }
            bool shape_ok = true;
            if (p == PairCode::kGS || p == PairCode::kGD) shape_ok = shape_ok && dec.gate_up_qualified[r];
            if (p == PairCode::kSD || p == PairCode::kGD) shape_ok = shape_ok && dec.down_qualified[r];
            dec.pair_qualified[static_cast<size_t>(p)][r] = shape_ok && chain_ok;
        }
    }

    const bool g_both = dec.gate_up_qualified[0] && dec.gate_up_qualified[1];
    const bool d_both = dec.down_qualified[0] && dec.down_qualified[1];
    const bool gd_both = g_both && d_both &&
                         dec.pair_qualified[static_cast<size_t>(PairCode::kGD)][0] &&
                         dec.pair_qualified[static_cast<size_t>(PairCode::kGD)][1];
    const bool gs_both = g_both &&
                         dec.pair_qualified[static_cast<size_t>(PairCode::kGS)][0] &&
                         dec.pair_qualified[static_cast<size_t>(PairCode::kGS)][1];
    const bool sd_both = d_both &&
                         dec.pair_qualified[static_cast<size_t>(PairCode::kSD)][0] &&
                         dec.pair_qualified[static_cast<size_t>(PairCode::kSD)][1];

    dec.outcome = Outcome::kDecided;
    dec.passed = true;
    dec.decision_open = false;
    dec.has_selected_pair = true;

    if (gd_both) {
        dec.selected_pair = PairCode::kGD;
        dec.decision_kind = "candidate_selected";
    } else if (gs_both && !sd_both) {
        dec.selected_pair = PairCode::kGS;
        dec.decision_kind = "mixed_fallback_speed_miss";
    } else if (!gs_both && sd_both) {
        dec.selected_pair = PairCode::kSD;
        dec.decision_kind = "mixed_fallback_speed_miss";
    } else if (gs_both && sd_both) {
        // Choose smaller worst-run routed p50 ratio to SS; break an exact tie in favor of GS.
        auto worst_ratio_pair = [&](PairCode p) -> std::pair<double, double> {
            const auto &p0 = stat_of(0, "fixed_routes", pair_name(p));
            const auto &s0 = stat_of(0, "fixed_routes", "SS");
            const auto &p1 = stat_of(1, "fixed_routes", pair_name(p));
            const auto &s1 = stat_of(1, "fixed_routes", "SS");
            const int cmp = ratio_cmp_exact(p0.p50_gpu_us, s0.p50_gpu_us, p1.p50_gpu_us, s1.p50_gpu_us);
            return cmp >= 0 ? std::make_pair(p0.p50_gpu_us, s0.p50_gpu_us)
                            : std::make_pair(p1.p50_gpu_us, s1.p50_gpu_us);
        };
        const auto gs_worst = worst_ratio_pair(PairCode::kGS);
        const auto sd_worst = worst_ratio_pair(PairCode::kSD);
        const int cmp = ratio_cmp_exact(sd_worst.first, sd_worst.second, gs_worst.first, gs_worst.second);
        dec.selected_pair = (cmp < 0) ? PairCode::kSD : PairCode::kGS;
        dec.decision_kind = "mixed_fallback_speed_miss";
    } else {
        dec.selected_pair = PairCode::kSS;
        dec.decision_kind = "scalar_fallback_speed_miss";
    }

    // Selected config per workload and BF16 speedup claims.
    const auto selected_cfg_for_workload = [&](const WorkloadSpec &ws) -> std::string {
        if (ws.has_gate_up && ws.has_down) return pair_name(dec.selected_pair);
        if (ws.has_gate_up) {
            return (dec.selected_pair == PairCode::kGS || dec.selected_pair == PairCode::kGD) ? "G" : "S";
        }
        return (dec.selected_pair == PairCode::kSD || dec.selected_pair == PairCode::kGD) ? "D" : "S";
    };

    for (const auto &ws : workload_specs()) {
        const std::string sel_cfg = selected_cfg_for_workload(ws);
        const auto &b0 = stat_of(0, ws.name, "bf16");
        const auto &b1 = stat_of(1, ws.name, "bf16");
        const auto &s0 = stat_of(0, ws.name, sel_cfg);
        const auto &s1 = stat_of(1, ws.name, sel_cfg);

        Bf16SpeedupClaim gpu_claim;
        gpu_claim.workload = ws.name;
        gpu_claim.selected_config = sel_cfg;
        gpu_claim.metric = "gpu_us";
        gpu_claim.run1_ratio = b0.p50_gpu_us / s0.p50_gpu_us;
        gpu_claim.run2_ratio = b1.p50_gpu_us / s1.p50_gpu_us;
        gpu_claim.claimed = bf16_speedup_strict(b0.p50_gpu_us, s0.p50_gpu_us) &&
                            bf16_speedup_strict(b1.p50_gpu_us, s1.p50_gpu_us);
        gpu_claim.stretch_1_35x = ratio_ge_exact(b0.p50_gpu_us, s0.p50_gpu_us, 135, 100) &&
                                  ratio_ge_exact(b1.p50_gpu_us, s1.p50_gpu_us, 135, 100);
        dec.bf16_speedups.push_back(gpu_claim);

        Bf16SpeedupClaim wall_claim;
        wall_claim.workload = ws.name;
        wall_claim.selected_config = sel_cfg;
        wall_claim.metric = "wall_us";
        wall_claim.run1_ratio = b0.p50_wall_us / s0.p50_wall_us;
        wall_claim.run2_ratio = b1.p50_wall_us / s1.p50_wall_us;
        wall_claim.claimed = bf16_speedup_strict(b0.p50_wall_us, s0.p50_wall_us) &&
                             bf16_speedup_strict(b1.p50_wall_us, s1.p50_wall_us);
        wall_claim.stretch_1_35x = ratio_ge_exact(b0.p50_wall_us, s0.p50_wall_us, 135, 100) &&
                                   ratio_ge_exact(b1.p50_wall_us, s1.p50_wall_us, 135, 100);
        dec.bf16_speedups.push_back(wall_claim);
    }

    // Informational sublayer regressions and signed wall-minus-GPU residuals.
    const std::string sel_pair_name = pair_name(dec.selected_pair);
    for (size_t r = 0; r < 2; ++r) {
        const auto &sub_sel = stat_of(r, "complete_sublayer", sel_pair_name);
        const auto &sub_ss = stat_of(r, "complete_sublayer", "SS");
        SublayerRegressionInfo sr;
        sr.run_number = runs[r]->run_number;
        sr.gpu_p50_ratio_to_ss = sub_sel.p50_gpu_us / sub_ss.p50_gpu_us;
        sr.gpu_p95_ratio_to_ss = sub_sel.p95_gpu_us / sub_ss.p95_gpu_us;
        sr.wall_p50_ratio_to_ss = sub_sel.p50_wall_us / sub_ss.p50_wall_us;
        sr.wall_p95_ratio_to_ss = sub_sel.p95_wall_us / sub_ss.p95_wall_us;
        sr.gpu_p50_regression = (sub_sel.p50_gpu_us > sub_ss.p50_gpu_us);
        sr.gpu_p95_regression = (sub_sel.p95_gpu_us > sub_ss.p95_gpu_us);
        sr.wall_p50_regression = (sub_sel.p50_wall_us > sub_ss.p50_wall_us);
        sr.wall_p95_regression = (sub_sel.p95_wall_us > sub_ss.p95_wall_us);
        dec.sublayer_regressions.push_back(sr);

        const auto record_residuals = [&](const std::string &cfg) {
            const auto &st = stat_of(r, "complete_sublayer", cfg);
            std::vector<double> residuals;
            residuals.reserve(st.sample_count);
            size_t neg = 0;
            for (size_t i = 0; i < st.sample_count; ++i) {
                const double d = st.wall_samples[i] - st.gpu_samples[i];
                if (d < 0.0) ++neg;
                residuals.push_back(d);
            }
            HostCostInfo hc;
            hc.run_number = runs[r]->run_number;
            hc.config = cfg;
            hc.sample_count = st.sample_count;
            hc.negative_count = neg;
            hc.p50_wall_minus_gpu_us = compute_quantile(residuals, 0.5);
            hc.p95_wall_minus_gpu_us = compute_quantile(residuals, 0.95);
            dec.host_costs.push_back(hc);
        };
        record_residuals("SS");
        if (sel_pair_name != "SS") record_residuals(sel_pair_name);
    }

    return dec;
}

// ------------------------------------------------------------------ decision report body JSON

inline std::string decision_body_json(const SelectionDecision &dec,
                                      const std::string &full_report_sha256,
                                      const std::string &run1_sha256,
                                      const std::string &run2_sha256,
                                      const std::string *session_manifest_sha256,
                                      const report::PathRedactor &redact) {
    using namespace report;
    std::ostringstream js;
    js << "  \"outcome\": " << json_escape(outcome_name(dec.outcome)) << ",\n";
    js << "  \"decision_open\": " << (dec.decision_open ? "true" : "false") << ",\n";
    js << "  \"decision_kind\": " << json_escape(dec.decision_kind) << ",\n";
    js << "  \"signoff_blocked\": " << (dec.signoff_blocked ? "true" : "false") << ",\n";

    if (dec.has_selected_pair) {
        js << "  \"selected_pair\": " << json_escape(pair_name(dec.selected_pair)) << ",\n";
        js << "  \"selected_variants\": {"
           << "\"gate_up\": " << json_escape(f11_gemv_variant_name(pair_gate_up_variant(dec.selected_pair)))
           << ", \"down\": " << json_escape(f11_gemv_variant_name(pair_down_variant(dec.selected_pair))) << "},\n";
    } else {
        js << "  \"selected_pair\": null,\n";
        js << "  \"selected_variants\": null,\n";
    }

    js << "  \"quarantined_candidates\": [";
    for (size_t i = 0; i < dec.quarantined_candidates.size(); ++i) {
        js << (i ? ", " : "") << json_escape(dec.quarantined_candidates[i]);
    }
    js << "],\n";

    js << "  \"invalid_controls\": [";
    for (size_t i = 0; i < dec.invalid_controls.size(); ++i) {
        js << (i ? ", " : "") << json_escape(dec.invalid_controls[i]);
    }
    js << "],\n";

    js << "  \"inputs\": {\n";
    js << "    \"full_report\": {\"run_id\": "
       << (dec.has_full_gate ? json_escape(dec.full_gate.run_id) : "null")
       << ", \"sha256\": " << (full_report_sha256.empty() ? "null" : json_escape(full_report_sha256)) << "},\n";
    js << "    \"run1\": {\"run_id\": "
       << (dec.has_run1 ? json_escape(dec.run1.run_id) : "null")
       << ", \"sha256\": " << (run1_sha256.empty() ? "null" : json_escape(run1_sha256)) << "},\n";
    js << "    \"run2\": {\"run_id\": "
       << (dec.has_run2 ? json_escape(dec.run2.run_id) : "null")
       << ", \"sha256\": " << (run2_sha256.empty() ? "null" : json_escape(run2_sha256)) << "},\n";
    js << "    \"session_manifest_sha256\": "
       << (session_manifest_sha256 && !session_manifest_sha256->empty() ? json_escape(*session_manifest_sha256) : "null")
       << "\n";
    js << "  },\n";

    js << "  \"issues\": [\n";
    for (size_t i = 0; i < dec.issues.size(); ++i) {
        const auto &iss = dec.issues[i];
        js << "    {\"severity\": " << json_escape(outcome_name(iss.severity))
           << ", \"stage\": " << json_escape(iss.stage)
           << ", \"field\": " << json_escape(iss.field)
           << ", \"message\": " << json_escape(redact.apply(iss.message)) << "}"
           << (i + 1 < dec.issues.size() ? "," : "") << "\n";
    }
    js << "  ],\n";

    js << "  \"gates\": ";
    if (dec.outcome != Outcome::kDecided) {
        js << "null,\n";
    } else {
        js << "{\n";
        js << "    \"gate_up_qualified\": [" << (dec.gate_up_qualified[0] ? "true" : "false")
           << ", " << (dec.gate_up_qualified[1] ? "true" : "false") << "],\n";
        js << "    \"down_qualified\": [" << (dec.down_qualified[0] ? "true" : "false")
           << ", " << (dec.down_qualified[1] ? "true" : "false") << "],\n";
        js << "    \"pairs_qualified\": {\n";
        for (size_t pi = 0; pi < 4; ++pi) {
            const PairCode p = static_cast<PairCode>(pi);
            js << "      " << json_escape(pair_name(p)) << ": ["
               << (dec.pair_qualified[pi][0] ? "true" : "false") << ", "
               << (dec.pair_qualified[pi][1] ? "true" : "false") << "]" << (pi + 1 < 4 ? "," : "") << "\n";
        }
        js << "    }\n";
        js << "  },\n";
    }

    js << "  \"missed_thresholds\": [\n";
    for (size_t i = 0; i < dec.missed_thresholds.size(); ++i) {
        const auto &m = dec.missed_thresholds[i];
        js << "    {\"run\": " << m.run_number
           << ", \"target\": " << json_escape(m.target)
           << ", \"workload\": " << json_escape(m.workload)
           << ", \"metric\": " << json_escape(m.metric)
           << ", \"actual_ratio\": " << json_f64_exact(m.actual_ratio)
           << ", \"limit_ratio\": " << json_f64_exact(m.limit_ratio) << "}"
           << (i + 1 < dec.missed_thresholds.size() ? "," : "") << "\n";
    }
    js << "  ],\n";

    js << "  \"bf16_speedups\": [\n";
    for (size_t i = 0; i < dec.bf16_speedups.size(); ++i) {
        const auto &c = dec.bf16_speedups[i];
        js << "    {\"workload\": " << json_escape(c.workload)
           << ", \"selected_config\": " << json_escape(c.selected_config)
           << ", \"metric\": " << json_escape(c.metric)
           << ", \"run1_ratio\": " << json_f64_exact(c.run1_ratio)
           << ", \"run2_ratio\": " << json_f64_exact(c.run2_ratio)
           << ", \"claimed\": " << (c.claimed ? "true" : "false")
           << ", \"stretch_1_35x\": " << (c.stretch_1_35x ? "true" : "false") << "}"
           << (i + 1 < dec.bf16_speedups.size() ? "," : "") << "\n";
    }
    js << "  ],\n";

    js << "  \"sublayer_regressions\": [\n";
    for (size_t i = 0; i < dec.sublayer_regressions.size(); ++i) {
        const auto &sr = dec.sublayer_regressions[i];
        js << "    {\"run\": " << sr.run_number
           << ", \"gpu_p50_ratio_to_ss\": " << json_f64_exact(sr.gpu_p50_ratio_to_ss)
           << ", \"gpu_p95_ratio_to_ss\": " << json_f64_exact(sr.gpu_p95_ratio_to_ss)
           << ", \"wall_p50_ratio_to_ss\": " << json_f64_exact(sr.wall_p50_ratio_to_ss)
           << ", \"wall_p95_ratio_to_ss\": " << json_f64_exact(sr.wall_p95_ratio_to_ss)
           << ", \"gpu_p50_regression\": " << (sr.gpu_p50_regression ? "true" : "false")
           << ", \"gpu_p95_regression\": " << (sr.gpu_p95_regression ? "true" : "false")
           << ", \"wall_p50_regression\": " << (sr.wall_p50_regression ? "true" : "false")
           << ", \"wall_p95_regression\": " << (sr.wall_p95_regression ? "true" : "false") << "}"
           << (i + 1 < dec.sublayer_regressions.size() ? "," : "") << "\n";
    }
    js << "  ],\n";

    js << "  \"host_costs\": [\n";
    for (size_t i = 0; i < dec.host_costs.size(); ++i) {
        const auto &hc = dec.host_costs[i];
        js << "    {\"run\": " << hc.run_number
           << ", \"config\": " << json_escape(hc.config)
           << ", \"pool\": \"real_main\", \"workload\": \"complete_sublayer\""
           << ", \"method\": \"per_sample_wall_minus_gpu\""
           << ", \"sample_count\": " << hc.sample_count
           << ", \"negative_count\": " << hc.negative_count
           << ", \"p50_host_us\": null, \"p95_host_us\": null"
           << ", \"p50_wall_minus_gpu_us\": " << json_f64_exact(hc.p50_wall_minus_gpu_us)
           << ", \"p95_wall_minus_gpu_us\": " << json_f64_exact(hc.p95_wall_minus_gpu_us) << "}"
           << (i + 1 < dec.host_costs.size() ? "," : "") << "\n";
    }
    js << "  ],\n";

    // Non-gating pool summaries recomputed from raw samples.
    js << "  \"recomputed_pools\": ";
    if (dec.outcome != Outcome::kDecided && dec.decision_kind != "report_write_failed") {
        js << "null\n";
    } else {
        js << "{\n";
        const ParsedRunSummary *runs_arr[2] = {&dec.run1, &dec.run2};
        for (size_t ri = 0; ri < 2; ++ri) {
            const auto &run = *runs_arr[ri];
            js << "    " << json_escape("run" + std::to_string(run.run_number)) << ": {\n";
            size_t pi = 0;
            for (const auto &p_kv : run.stats) {
                js << "      " << json_escape(p_kv.first) << ": {\n";
                size_t wi = 0;
                for (const auto &w_kv : p_kv.second) {
                    js << "        " << json_escape(w_kv.first) << ": {\n";
                    size_t ci = 0;
                    for (const auto &c_kv : w_kv.second) {
                        const auto &st = c_kv.second;
                        js << "          " << json_escape(c_kv.first) << ": {\"sample_count\": " << st.sample_count
                           << ", \"gpu_us\": {\"p50\": " << json_f64_exact(st.p50_gpu_us)
                           << ", \"p95\": " << json_f64_exact(st.p95_gpu_us) << "}"
                           << ", \"wall_us\": {\"p50\": " << json_f64_exact(st.p50_wall_us)
                           << ", \"p95\": " << json_f64_exact(st.p95_wall_us) << "}}"
                           << (++ci < w_kv.second.size() ? "," : "") << "\n";
                    }
                    js << "        }" << (++wi < p_kv.second.size() ? "," : "") << "\n";
                }
                js << "      }" << (++pi < run.stats.size() ? "," : "") << "\n";
            }
            js << "    }" << (ri == 0 ? "," : "") << "\n";
        }
        js << "  }\n";
    }

    return js.str();
}

}  // namespace stbl::metal::compute::selection
