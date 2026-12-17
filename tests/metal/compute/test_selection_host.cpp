#pragma STDC FP_CONTRACT OFF

// Pure C++17 host unit tests for Phase 2.7.1 selection contracts, provenance validation,
// lossless sample deserialization, exact rational boundary gates, and outcome separation.
// Runs without Metal or a checkpoint on disk.

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "host_env.h"
#include "json_strict.h"
#include "metal/compute/types.h"
#include "models/qwen4_moe/metal/f11_policy.h"
#include "report.h"
#include "selection_output.h"
#include "selection_contract.h"
#include "selection_eval.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::metal::compute::selection;

int g_failures = 0;

void fail(const char *name, const std::string &msg) {
    fprintf(stderr, "FAIL [%s]: %s\n", name, msg.c_str());
    ++g_failures;
}

#define CHECK(cond, name, msg)            \
    do {                                  \
        if (!(cond)) fail((name), (msg)); \
    } while (0)

void test_f11_policy() {
    using namespace stbl::models::qwen4_moe::metal;
    const DeviceCapabilities device{"Apple M5 Pro", 32, 1024, 32768, 30150672384ULL, true};
    const CompilerSettings settings{"MTLLanguageVersion3_2", "MTLMathModeSafe", "MTLMathFloatingPointFunctionsPrecise",
                                    false, "eef3a22e7a4c9853c7e58dd68903f1ba3729a41a4c49de5c99744e0eb0503d90", ""};
    const auto selected = F11Policy::selected(device, settings);
    const auto expect = [](const auto &req, const char *name, bool gd) {
        CHECK(f11_gemv_variant_name(req.gate_up_variant) == (gd ? "dec4w_s0" : "scalar_s256") &&
                  f11_gemv_variant_name(req.down_variant) == (gd ? "dec4b_s0" : "scalar_s256"),
              name, "unexpected F11 variants");
    };
    const auto fallback = [&](const char *name, const auto &change) {
        auto caps = device;
        auto compiler = settings;
        RoutedExpertsRequest routed;
        MoeSublayerRequest sub;
        expect(routed, "routed_default", false);
        expect(sub, "sublayer_default", false);
        selected.bind(routed);
        selected.bind(sub);
        expect(routed, "routed_selected", true);
        expect(sub, "sublayer_selected", true);
        change(caps, compiler, routed.shape);
        sub.shape.routed = routed.shape;
        const auto policy = F11Policy::selected(caps, compiler);
        policy.bind(routed);
        policy.bind(sub);
        expect(routed, name, false);
        expect(sub, name, false);
    };
    fallback("device", [](auto &d, auto &, auto &) { d.name = "Apple M5"; });
    fallback("simd", [](auto &d, auto &, auto &) { d.thread_execution_width = 64; });
    fallback("threads", [](auto &d, auto &, auto &) { d.max_total_threads_per_threadgroup = 512; });
    fallback("memory", [](auto &d, auto &, auto &) { d.max_threadgroup_memory_bytes /= 2; });
    fallback("buffer", [](auto &d, auto &, auto &) { d.max_buffer_length_bytes /= 2; });
    fallback("unified", [](auto &d, auto &, auto &) { d.has_unified_memory = false; });
    fallback("msl", [](auto &, auto &c, auto &) { c.language_version.clear(); });
    fallback("math", [](auto &, auto &c, auto &) { c.math_mode.clear(); });
    fallback("precision", [](auto &, auto &c, auto &) { c.math_floating_point_functions.clear(); });
    fallback("fast_math", [](auto &, auto &c, auto &) { c.fast_math_enabled = true; });
    fallback("shader", [](auto &, auto &c, auto &) { c.kernel_sha256[0] = '0'; });
    fallback("hidden", [](auto &, auto &, auto &s) { s.hidden /= 2; });
    fallback("inter", [](auto &, auto &, auto &s) { s.inter *= 2; });
    fallback("experts", [](auto &, auto &, auto &s) { s.num_experts /= 2; });
    fallback("top_k", [](auto &, auto &, auto &s) { s.top_k /= 2; });

    MoeSublayerRequest sub;
    selected.bind(sub);
    sub.shape.shared_inter *= 2;
    selected.bind(sub);
    expect(sub, "shared_inter", false);
    sub.shape = kQwen4MoeSublayerShape;
    selected.bind(sub);
    F11Policy::scalar().bind(sub);
    expect(sub, "rollback", false);
    RoutedExpertsRequest routed;
    selected.bind(routed);
    F11Policy::scalar().bind(routed);
    expect(routed, "routed_rollback", false);
}

// ------------------------------------------------------------------ fixture builders

const QualificationIdentity kTestIdentity{std::string(64, 'c'), std::string(64, 'd'),
                                            std::string(64, 'e'), std::string(64, 'f')};

struct FullGateOverrides {
    int schema_version = 3;
    std::string kind = kKindFullGate;
    std::string mode = "full";
    std::string part = "all";
    bool passed = true;
    bool gate_closed = true;
    bool ledger_closed = true;
    std::string expected_rev = kPinnedExpectedRevision;
    std::string source_rev = kPinnedExpectedRevision;
    std::string source_rev_evidence = "snapshot_path";
    bool omit_source_rev = false;
    std::string repo_revision = "1eb645b4c88ddbdbfc3a5c501407fca3cc4bc039";
    std::string expert_tag = "c9d2c9b50764e3779cc9f33a2477a711e23ab329";
    std::string resident_tag = "c9d2c9b50764e3779cc9f33a2477a711e23ab329";
    std::string kernel_sha256 = std::string(64, 'a');
    uint64_t seed = 1;
    std::string device_name = "Apple M5 Pro";
    bool fast_math_enabled = false;
    std::string math_mode = "MTLMathModeSafe";
    uint64_t main_comparisons = 20480ull;
    uint64_t mtp_comparisons = 512ull;
    uint64_t packed_bytes = 45915045888ull;
    uint64_t exception_bytes = 935252630ull;
    uint64_t sublayers_host_matched = 80ull;
    uint64_t f32_diffs = 0ull;
    bool runs_copy_written = true;
    std::string path_words_cand0 = "dec4w_s0";
};

std::string make_full_gate_json(const FullGateOverrides &ov = {}) {
    std::ostringstream js;
    js << "{\n";
    js << "  \"schema_version\": " << ov.schema_version << ",\n";
    js << "  \"kind\": " << json_escape(ov.kind) << ",\n";
    js << "  \"run_id\": \"20261217T060000Z-1001\",\n";
    js << "  \"started_utc\": \"2026-12-17T06:00:00Z\",\n";
    js << "  \"finished_utc\": \"2026-12-17T06:04:30Z\",\n";
    js << "  \"status\": " << json_escape(ov.passed ? "passed" : "failed") << ",\n";
    js << "  \"passed\": " << (ov.passed ? "true" : "false") << ",\n";
    js << "  \"mode\": " << json_escape(ov.mode) << ",\n";
    js << "  \"part\": " << json_escape(ov.part) << ",\n";
    js << "  \"seed\": " << ov.seed << ",\n";
    js << "  \"qualification_identity\": " << kTestIdentity.json() << ",\n";
    js << "  \"repo_revision\": " << json_escape(ov.repo_revision) << ",\n";
    js << "  \"expected_revision\": " << json_escape(ov.expected_rev) << ",\n";
    if (!ov.omit_source_rev) {
        js << "  \"source_revision\": " << json_escape(ov.source_rev) << ",\n";
        js << "  \"source_revision_evidence\": " << json_escape(ov.source_rev_evidence) << ",\n";
    }
    js << "  \"error\": null,\n";
    js << "  \"report_write\": {\"json\": true, \"runs_copy\": " << (ov.runs_copy_written ? "true" : "false") << "},\n";
    js << "  \"expert_tag\": " << json_escape(ov.expert_tag) << ",\n";
    js << "  \"resident_tag\": " << json_escape(ov.resident_tag) << ",\n";
    js << "  \"kernel_sha256\": " << json_escape(ov.kernel_sha256) << ",\n";
    js << "  \"device\": {\n";
    js << "    \"name\": " << json_escape(ov.device_name) << ",\n";
    js << "    \"thread_execution_width\": 32,\n";
    js << "    \"max_total_threads_per_threadgroup\": 1024,\n";
    js << "    \"max_threadgroup_memory_bytes\": 32768,\n";
    js << "    \"max_buffer_length_bytes\": 30150672384,\n";
    js << "    \"has_unified_memory\": true\n";
    js << "  },\n";
    js << "  \"compiler_settings\": {\n";
    js << "    \"language_version\": \"MTLLanguageVersion3_2\",\n";
    js << "    \"math_mode\": " << json_escape(ov.math_mode) << ",\n";
    js << "    \"math_floating_point_functions\": \"MTLMathFloatingPointFunctionsPrecise\",\n";
    js << "    \"fast_math_enabled\": " << (ov.fast_math_enabled ? "true" : "false") << "\n";
    js << "  },\n";
    js << "  \"gate_closed\": " << (ov.gate_closed ? "true" : "false") << ",\n";
    js << "  \"coverage\": {\n";
    js << "    \"closed\": " << (ov.ledger_closed ? "true" : "false") << ",\n";
    js << "    \"error\": null,\n";
    js << "    \"control\": {\"main_comparisons\": " << ov.main_comparisons
       << ", \"mtp_comparisons\": " << ov.mtp_comparisons
       << ", \"repeated\": 0, \"unexpected\": 0, \"packed_bytes\": " << ov.packed_bytes
       << ", \"exception_bytes\": " << ov.exception_bytes << "},\n";
    js << "    \"candidate\": {\"main_comparisons\": " << ov.main_comparisons
       << ", \"mtp_comparisons\": " << ov.mtp_comparisons
       << ", \"repeated\": 0, \"unexpected\": 0, \"packed_bytes\": " << ov.packed_bytes
       << ", \"exception_bytes\": " << ov.exception_bytes << "},\n";
    js << "    \"host_comparisons\": 20992,\n";
    js << "    \"sublayer_layers\": 40,\n";
    js << "    \"sublayers\": 80,\n";
    js << "    \"sublayers_failed\": 0,\n";
    js << "    \"sublayers_host_compared\": 80,\n";
    js << "    \"sublayers_host_matched\": " << ov.sublayers_host_matched << ",\n";
    js << "    \"slots\": 10496,\n";
    js << "    \"projections\": 20992,\n";
    js << "    \"f32_diffs\": " << ov.f32_diffs << ",\n";
    js << "    \"bf16_diffs\": 0,\n";
    js << "    \"nonfinite\": 0,\n";
    const auto write_paths = [&](uint64_t slots) {
        js << R"("path_words":[)";
        for (unsigned i = 0; i < 4; ++i) {
            const auto groups = slots * (i % 2 ? 512 : 256);
            const auto direct = i >= 2 ? groups : 0;
            js << (i ? "," : "") << R"({"path":)" << json_escape(i >= 2 ? "candidate" : "control")
               << R"(,"projection":)" << i % 2 << R"(,"variant":)"
               << json_escape(i < 2 ? "scalar_s256" : i == 2 ? ov.path_words_cand0 : "dec4b_s0")
               << R"(,"checks":)" << slots << R"(,"mismatches":0,"groups":)" << groups
               << R"(,"predicted_direct":)" << direct << R"(,"gpu_direct":)" << direct << "}";
        }
        js << "]";
    };
    js << R"("dispatches":62976,"output_comparisons":62976,"packed_bytes":45915045888,
             "exception_bytes":935252630,"host_differing":{"sublayers":0},)";
    write_paths(10496);
    js << R"(},"failure_count":0,"failures":[],"layers":[)";
    for (unsigned i = 0; i < 41; ++i) {
        js << (i ? "," : "") << R"({"group":)" << json_escape(i < 40 ? "main" : "mtp")
           << R"(,"layer":)" << i % 40 << R"(,"sublayers":)" << (i < 40 ? 2 : 0)
           << R"(,"slots":256,"projections":512,"output_comparisons":1536,"packed_bytes":1119879168,
                 "sublayers_failed":0,"f32_diffs":0,"bf16_diffs":0,"nonfinite":0,"exception_bytes":)"
           << 935252630 / 41 + (i < 935252630 % 41) << ",";
        write_paths(256);
        js << "}";
    }
    js << R"(],"sublayers":[)";
    for (unsigned i = 0; i < 80; ++i) {
        js << (i ? "," : "") << R"({"group":"main","layer":)" << i / 2 << R"(,"input":)" << i % 2
           << R"(,"passed":true,"routes_recomputed":true,"host_reference":true,"routes_match_host":true,
                  "dispatches_as_planned":true,"slot_layouts_as_planned":true,"routes_same_in_every_run":true,
                  "host_reference_error":null,"plan_fault":null,"nonfinite_outputs":0,
                  "silu_values":4608,"silu_values_expected":4608,"silu_values_beyond_bound":0,
                  "comparisons_ran":{"bf16_vs_host":true,"f11_control_vs_bf16":true,
                                     "f11_candidate_vs_bf16":true,"untraced_vs_traced":true},
                  "first_difference":{"bf16_vs_host":null,"f11_control_vs_bf16":null,
                                      "f11_candidate_vs_bf16":null,"untraced_vs_traced":null},
                  "runs":[)";
        const char *names[] = {"bf16", "f11_control", "f11_candidate", "f11_candidate_untraced"};
        for (unsigned r = 0; r < 4; ++r) {
            js << (r ? "," : "") << R"({"name":)" << json_escape(names[r])
               << R"(,"traced":)" << (r == 3 ? "false" : "true")
               << R"(,"gate_up_kernel":)" << (r ? json_escape(r == 1 ? "scalar_s256" : "dec4w_s0") : "null")
               << R"(,"down_kernel":)" << (r ? json_escape(r == 1 ? "scalar_s256" : "dec4b_s0") : "null")
               << R"(,"router_dispatches":1,"sublayer_dispatches":23,"planned_sublayer_dispatches":23})";
        }
        js << "]}";
    }
    js << "]}";
    return js.str();
}

struct TargetDist {
    double p50_gpu = 100.0;
    double p95_gpu = 120.0;
    double p50_wall = 200.0;
    double p95_wall = 240.0;
};

struct RunFixtureConfig {
    uint64_t run = 1;
    std::string run_id = "20261217T061000Z-2001-1-000001";
    std::string run_order = "forward";
    bool passed = true;
    bool interrupted = false;
    std::string repo_revision = "1eb645b4c88ddbdbfc3a5c501407fca3cc4bc039";
    std::string expected_rev = kPinnedExpectedRevision;
    std::string source_rev = kPinnedExpectedRevision;
    std::string source_rev_evidence = "snapshot_path";
    std::string expert_tag = "c9d2c9b50764e3779cc9f33a2477a711e23ab329";
    std::string resident_tag = "c9d2c9b50764e3779cc9f33a2477a711e23ab329";
    std::string kernel_sha256 = std::string(64, 'a');
    uint64_t seed = 1;
    std::string device_name = "Apple M5 Pro";
    bool fast_math_enabled = false;
    std::string os_build = "26C62";
    std::string thermal_start = "nominal";
    std::string thermal_end = "nominal";
    bool null_optional_host = false;
    std::string toolchain_compiler = "Apple LLVM 21.0.0";

    uint32_t slot_count = 4;
    uint32_t group_count = 2;
    uint32_t cycles = 2;
    uint64_t manifest_seed = 1;
    std::string manifest_sha256 = std::string(64, 'b');
    std::string manifest_extra;  // The embedded groups and their hashes (see embed_fixture_manifest).
    uint64_t obs_gu_reuse = 376 * kGateUpPackedBytes;
    uint64_t obs_dn_reuse = 376 * kDownPackedBytes;
    bool include_all_pools = true;

    // Targets for real_main keyed by (workload, config). Defaults pass GD clearly.
    std::map<std::pair<std::string, std::string>, TargetDist> dists;

    // Fault injection knobs for host/negative tests.
    std::string omit_pool;
    std::string omit_workload;
    std::pair<std::string, std::string> omit_config;
    std::pair<std::string, std::string> wrong_kernel_target;
    std::string wrong_kernel_gu;
    std::string wrong_kernel_dn;
    std::pair<std::string, std::string> exactness_fail_target;
    std::pair<std::string, std::string> unverified_sample_target;
    std::pair<std::string, std::string> bad_dispatch_target;
    std::pair<std::string, std::string> duplicate_sample_target;
    bool duplicate_event_index = false;
    std::pair<std::string, std::string> drop_last_sample_target;
    std::pair<std::string, std::string> bad_timing_target;
    double bad_timing_value = 0.0;
    bool bad_timing_on_wall = false;
    bool bad_timing_null = false;
    std::pair<std::string, std::string> forge_summary_target;
    double forged_p50_gpu = 1.0;
    std::pair<std::string, std::string> claim_bf16_target;
    bool emit_summary = true;

    RunFixtureConfig() {
        // Default distribution where GD qualifies cleanly and beats BF16.
        for (const auto &ws : workload_specs()) {
            for (const char *cfg : ws.configs) {
                TargetDist td;
                if (std::string(cfg) == "bf16") {
                    td = {130.0, 150.0, 230.0, 260.0};
                } else if (std::string(cfg) == "S" || std::string(cfg) == "SS") {
                    td = {120.0, 140.0, 220.0, 250.0};
                } else {
                    td = {100.0, 120.0, 190.0, 220.0};
                }
                dists[{ws.name, cfg}] = td;
            }
        }
    }
};

SelectionPolicy compact_policy() {
    SelectionPolicy p = SelectionPolicy::production();
    p.expected_slots = 8;
    p.expected_groups = 4;
    p.expected_cycles = 2;
    return p;
}

// Generate sorted-deterministic N samples whose exact quantile(0.5) == td.p50 and quantile(0.95) == td.p95.
// Works for any N >= 2 by assigning flat values below p95_idx and linear/exact at boundaries:
// Wait: for q=0.5: pos = 0.5*(N-1). If all elements in [0, ceil(0.5*(N-1))] equal p50, then
// v[lo] == v[hi] == p50 -> quantile(0.5) is EXACTLY p50!
// And for q=0.95: pos = 0.95*(N-1). Let lo95 = floor(pos), hi95 = ceil(pos).
// If all elements in [lo95, hi95] equal p95 (when lo95 > ceil(0.5*(N-1))), then quantile(0.95) is EXACTLY p95!
// What if N is small (e.g. N=4: pos95 = 2.85 -> lo=2, hi=3; pos50 = 1.5 -> lo=1, hi=2)?
// Notice for N=4: hi50 == 2 == lo95! If N >= 8 (e.g. 2 cycles * 4 groups = 8):
// pos50 = 3.5 (lo=3, hi=4), pos95 = 6.65 (lo=6, hi=7). Disjoint!
// For N=4 (group_count=2, cycles=2): pos50 = 1.5 (indices 1,2), pos95 = 2.85 (indices 2,3).
// Let v = [p50, p50, p50, x]: then quantile(0.5) = p50; quantile(0.95) = p50 + (x - p50) * 0.85.
// Wait: solving x = p50 + (p95 - p50) / 0.85 suffers floating-point rounding!
// Instead, make group_count = 4, cycles = 2 -> N = 8 (>= 8), where indices [0..4] = p50 and [6..7] = p95!
// Then BOTH p50 and p95 are 100% bit-exact with ZERO arithmetic rounding!
std::vector<double> make_exact_samples(size_t n, double p50, double p95) {
    std::vector<double> vals(n, p50);
    const size_t hi50 = (n - 1 + 1) / 2;  // ceil(0.5 * (n - 1))
    const size_t lo95 = static_cast<size_t>(0.95 * static_cast<double>(n - 1));
    for (size_t i = lo95; i < n; ++i) {
        if (i > hi50) vals[i] = p95;
    }
    return vals;
}

std::string make_selection_run_json(const RunFixtureConfig &rc) {
    std::ostringstream js;
    js << "{\n";
    js << "  \"schema_version\": 4,\n";
    js << "  \"payload_version\": 1,\n";
    js << "  \"kind\": " << json_escape(kKindSelectionRun) << ",\n";
    js << "  \"run_id\": " << json_escape(rc.run_id) << ",\n";
    js << "  \"started_utc\": \"2026-12-17T06:" << rc.run << "0:00Z\",\n";
    js << "  \"finished_utc\": \"2026-12-17T06:" << rc.run << "2:00Z\",\n";
    js << "  \"status\": " << json_escape(rc.passed ? "passed" : "failed") << ",\n";
    js << "  \"passed\": " << (rc.passed ? "true" : "false") << ",\n";
    js << "  \"mode\": " << json_escape("run" + std::to_string(rc.run)) << ",\n";
    js << "  \"seed\": " << rc.seed << ",\n";
    js << "  \"qualification_identity\": " << kTestIdentity.json() << ",\n";
    js << "  \"repo_revision\": " << json_escape(rc.repo_revision) << ",\n";
    js << "  \"expected_revision\": " << json_escape(rc.expected_rev) << ",\n";
    js << "  \"source_revision\": " << json_escape(rc.source_rev) << ",\n";
    js << "  \"source_revision_evidence\": " << json_escape(rc.source_rev_evidence) << ",\n";
    if (!rc.passed) {
        js << "  \"error\": {\"stage\": \"timing\", \"field\": \"\", \"message\": \"simulated run failure\"},\n";
    } else {
        js << "  \"error\": null,\n";
    }
    js << "  \"report_write\": {\"json\": true, \"runs_copy\": true},\n";
    js << "  \"run\": " << rc.run << ",\n";
    js << "  \"run_order\": " << json_escape(rc.run_order) << ",\n";
    js << "  \"interrupted\": " << (rc.interrupted ? "true" : "false") << ",\n";
    js << "  \"build\": {\"toolchain\": {\"compiler\": " << json_escape(rc.toolchain_compiler)
       << ", \"cxx_standard\": \"c++17\", \"flags_fingerprint\": " << json_escape(kTestIdentity.build) << "}},\n";
    js << "  \"host\": {\"os_name\": \"macOS\", \"os_version\": \"27.3\", \"os_build\": " << json_escape(rc.os_build)
       << ", \"kernel_release\": \"27.3.0\", \"architecture\": \"arm64\", "
       << "\"power_source\": " << (rc.null_optional_host ? "null" : "\"ac_power\"")
       << ", \"power_mode\": " << (rc.null_optional_host ? "null" : "\"high_power\"")
       << ", \"low_power_mode\": " << (rc.null_optional_host ? "null" : "false")
       << ", \"thermal_state_start\": " << (rc.thermal_start.empty() ? "null" : json_escape(rc.thermal_start))
       << ", \"thermal_state_end\": " << (rc.thermal_end.empty() ? "null" : json_escape(rc.thermal_end)) << "},\n";
    js << "  \"stores\": {\"expert_store_open\": true, \"resident_store_open\": true, "
       << "\"expert_tag\": " << json_escape(rc.expert_tag)
       << ", \"resident_tag\": " << json_escape(rc.resident_tag) << "},\n";
    js << "  \"kernel_sha256\": " << json_escape(rc.kernel_sha256) << ",\n";
    js << "  \"device\": {\"name\": " << json_escape(rc.device_name)
       << ", \"thread_execution_width\": 32, \"max_total_threads_per_threadgroup\": 1024, "
       << "\"max_threadgroup_memory_bytes\": 32768, \"max_buffer_length_bytes\": 30150672384, "
       << "\"has_unified_memory\": true},\n";
    js << "  \"compiler_settings\": {\"language_version\": \"MTLLanguageVersion3_2\", "
       << "\"math_mode\": \"MTLMathModeSafe\", "
       << "\"math_floating_point_functions\": \"MTLMathFloatingPointFunctionsPrecise\", "
       << "\"fast_math_enabled\": " << (rc.fast_math_enabled ? "true" : "false") << "},\n";

    if (!rc.passed) {
        js << "  \"workload_manifest\": null,\n";
        js << "  \"pools\": null\n";
        js << "}\n";
        return js.str();
    }

    js << "  \"workload_manifest\": {\"manifest_version\": 1, \"manifest_sha256\": "
       << json_escape(rc.manifest_sha256) << ", \"seed\": " << rc.manifest_seed
       << ", \"slot_count\": " << rc.slot_count << ", \"group_count\": " << rc.group_count
       << ", \"cycles\": " << rc.cycles << ", \"min_reuse_distance_bytes\": " << kMinReuseDistanceBytes
       << ", \"observed_min_reuse_distance_bytes\": {\"gate_up\": " << rc.obs_gu_reuse
       << ", \"down\": " << rc.obs_dn_reuse << "}" << rc.manifest_extra << "},\n";

    std::vector<std::string> pools;
    if (rc.include_all_pools) {
        for (size_t i = 0; i < kNumRequiredPools; ++i) {
            if (rc.omit_pool != kRequiredPools[i]) pools.emplace_back(kRequiredPools[i]);
        }
    } else if (rc.omit_pool != "real_main") {
        pools.emplace_back("real_main");
    }

    js << "  \"pools\": [\n";
    for (size_t pi = 0; pi < pools.size(); ++pi) {
        const std::string &pname = pools[pi];
        js << "    {\"name\": " << json_escape(pname) << ", \"workloads\": [\n";
        std::vector<WorkloadSpec> wls;
        for (const auto &ws : workload_specs()) {
            if (rc.omit_workload != ws.name) wls.push_back(ws);
        }
        for (size_t wi = 0; wi < wls.size(); ++wi) {
            const auto &ws = wls[wi];
            js << "      {\"name\": " << json_escape(ws.name) << ", \"configs\": [\n";
            std::vector<std::string> cfgs;
            for (const char *c : ws.configs) {
                if (!(rc.omit_config.first == ws.name && rc.omit_config.second == c)) {
                    cfgs.emplace_back(c);
                }
            }
            const size_t items = ws.per_slot ? rc.slot_count : rc.group_count;
            const size_t total_samples = static_cast<size_t>(rc.cycles) * items;
            const uint64_t m = ws.configs.size() - 1;

            for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                const std::string &cname = cfgs[ci];
                const auto index = std::find(ws.configs.begin(), ws.configs.end(), cname) - ws.configs.begin();
                std::string gu_var, dn_var;
                if (cname == "S") {
                    if (ws.has_gate_up) gu_var = "scalar_s256";
                    if (ws.has_down) dn_var = "scalar_s256";
                } else if (cname == "G") {
                    gu_var = "dec4w_s0";
                } else if (cname == "D") {
                    dn_var = "dec4b_s0";
                } else if (cname != "bf16") {
                    PairCode p = PairCode::kSS;
                    parse_pair_code(cname, p);
                    gu_var = f11_gemv_variant_name(pair_gate_up_variant(p));
                    dn_var = f11_gemv_variant_name(pair_down_variant(p));
                }
                if (pname == "real_main" && rc.wrong_kernel_target.first == ws.name &&
                    rc.wrong_kernel_target.second == cname) {
                    if (!rc.wrong_kernel_gu.empty()) gu_var = rc.wrong_kernel_gu;
                    if (!rc.wrong_kernel_dn.empty()) dn_var = rc.wrong_kernel_dn;
                }

                const bool fail_ex = (pname == "real_main" &&
                                      rc.exactness_fail_target.first == ws.name &&
                                      rc.exactness_fail_target.second == cname);
                js << "        {\"name\": " << json_escape(cname)
                   << ", \"gate_up_variant\": " << (gu_var.empty() ? "null" : json_escape(gu_var))
                   << ", \"down_variant\": " << (dn_var.empty() ? "null" : json_escape(dn_var))
                   << ", \"exactness\": {\"qualified\": " << (fail_ex ? "false" : "true")
                   << ", \"f32_diffs\": " << (fail_ex ? 1 : 0)
                   << ", \"bf16_diffs\": 0, \"nonfinite\": 0, \"route_mismatches\": 0, "
                   << "\"binding_errors\": 0, \"path_mismatches\": 0}";

                const TargetDist td = rc.dists.at({ws.name, cname});
                const std::vector<double> gpu_vals = make_exact_samples(total_samples, td.p50_gpu, td.p95_gpu);
                const std::vector<double> wall_vals = make_exact_samples(total_samples, td.p50_wall, td.p95_wall);

                js << ", \"samples\": [";
                const bool drop_last = (pname == "real_main" &&
                                        rc.drop_last_sample_target.first == ws.name &&
                                        rc.drop_last_sample_target.second == cname);
                const size_t emit_n = drop_last ? total_samples - 1 : total_samples;
                for (size_t s = 0; s < emit_n; ++s) {
                    uint64_t cyc = s / items;
                    uint64_t itm = s % items;
                    if (pname == "real_main" &&
                        rc.duplicate_sample_target.first == ws.name &&
                        rc.duplicate_sample_target.second == cname &&
                        s == emit_n - 1) {
                        cyc = 0;
                        itm = 0;
                    }
                    const uint64_t visit = ((index + m - 1 - itm % m) % m) * items + itm;
                    uint64_t ev = cyc * items * (m + 1) + (index ? visit + visit / m : itm * (m + 1) + m);
                    if (rc.run_order == "reverse") ev = total_samples * (m + 1) - 1 - ev;
                    if (pname == "real_main" && rc.duplicate_event_index && s == 0 && ci == 1) ev = m;
                    const bool verified = !(pname == "real_main" &&
                                            rc.unverified_sample_target.first == ws.name &&
                                            rc.unverified_sample_target.second == cname &&
                                            s == 0);
                    uint32_t disp = ws.expected_dispatches;
                    if (pname == "real_main" &&
                        rc.bad_dispatch_target.first == ws.name &&
                        rc.bad_dispatch_target.second == cname &&
                        s == 0) {
                        disp = ws.expected_dispatches + 1;
                    }
                    const bool bad_timing = (pname == "real_main" &&
                                             rc.bad_timing_target.first == ws.name &&
                                             rc.bad_timing_target.second == cname &&
                                             s == 0);
                    double gval = gpu_vals[s];
                    double wval = wall_vals[s];
                    bool g_null = false, w_null = false;
                    if (bad_timing) {
                        if (rc.bad_timing_null) {
                            if (rc.bad_timing_on_wall) w_null = true;
                            else g_null = true;
                        } else {
                            if (rc.bad_timing_on_wall) wval = rc.bad_timing_value;
                            else gval = rc.bad_timing_value;
                        }
                    }

                    js << (s ? ", " : "")
                       << "{\"cycle\": " << cyc << ", \"item\": " << itm
                       << ", \"event_index\": " << ev << ", \"dispatches\": " << disp
                       << ", \"output_verified\": " << (verified ? "true" : "false")
                       << ", \"gpu_us\": " << (g_null ? "null" : json_f64_exact(gval))
                       << ", \"wall_us\": " << (w_null ? "null" : json_f64_exact(wval)) << "}";
                }
                js << "]";

                if (rc.emit_summary) {
                    const double p50g = (pname == "real_main" &&
                                         rc.forge_summary_target.first == ws.name &&
                                         rc.forge_summary_target.second == cname)
                                            ? rc.forged_p50_gpu
                                            : compute_quantile(gpu_vals, 0.5);
                    js << ", \"summary\": {\"sample_count\": " << emit_n
                       << ", \"gpu_us\": {\"p50\": " << json_f64_exact(p50g)
                       << ", \"p95\": " << json_f64_exact(compute_quantile(gpu_vals, 0.95))
                       << ", \"min\": " << json_f64_exact(compute_min(gpu_vals))
                       << ", \"mean\": " << json_f64_exact(compute_mean(gpu_vals)) << "}"
                       << ", \"wall_us\": {\"p50\": " << json_f64_exact(compute_quantile(wall_vals, 0.5))
                       << ", \"p95\": " << json_f64_exact(compute_quantile(wall_vals, 0.95))
                       << ", \"min\": " << json_f64_exact(compute_min(wall_vals))
                       << ", \"mean\": " << json_f64_exact(compute_mean(wall_vals)) << "}}";
                }
                if (pname == "real_main" &&
                    rc.claim_bf16_target.first == ws.name &&
                    rc.claim_bf16_target.second == cname) {
                    js << ", \"claimed_bf16_speedup\": {\"gpu_us\": true, \"wall_us\": false}";
                }
                js << "}" << (ci + 1 < cfgs.size() ? "," : "") << "\n";
            }
            js << "      ]}" << (wi + 1 < wls.size() ? "," : "") << "\n";
        }
        js << "    ]}" << (pi + 1 < pools.size() ? "," : "") << "\n";
    }
    js << "  ]\n";
    js << "}\n";
    return js.str();
}

RunFixtureConfig make_compact_run(uint64_t run_num, const std::string &order) {
    RunFixtureConfig rc;
    rc.run = run_num;
    rc.run_id = run_num == 1 ? "20261217T061000Z-2001-1-000001" : "20261217T062000Z-2002-1-000002";
    rc.run_order = order;
    rc.slot_count = 8;
    rc.group_count = 4;
    rc.cycles = 2;
    return rc;
}

SelectionDecision eval_compact(const RunFixtureConfig &r1,
                               const RunFixtureConfig &r2,
                               const FullGateOverrides &fg_ov = {},
                               const std::string *session_manifest = nullptr) {
    const std::string fg_js = make_full_gate_json(fg_ov);
    const std::string r1_js = make_selection_run_json(r1);
    const std::string r2_js = make_selection_run_json(r2);
    return evaluate_selection(fg_js, sha256_hex(fg_js),
                              r1_js, sha256_hex(r1_js),
                              r2_js, sha256_hex(r2_js),
                              session_manifest, compact_policy());
}

// ------------------------------------------------------------------ test suites

void test_contracts_and_envelopes() {
    CHECK(kSchemaVersion == 3, "legacy_schema_3", "kSchemaVersion must remain 3");
    CHECK(kSelectionSchemaVersion == 4, "selection_schema_4", "kSelectionSchemaVersion must be 4");
    CHECK(kSelectionPayloadVersion == 1, "selection_payload_1", "kSelectionPayloadVersion must be 1");
    CHECK(std::string(kKindSelectionRun) != kKindSelectionDecision &&
              std::string(kKindSelectionDecision) != kKindReadySlotReplay &&
              std::string(kKindReadySlotReplay) != kKindFullGate,
          "distinct_report_kinds", "report kinds must be distinct");

    CHECK(f11_gemv_variant_name(scalar_control_variant()) == "scalar_s256", "frozen_scalar", "expected scalar_s256");
    CHECK(f11_gemv_variant_name(gate_up_candidate_variant()) == "dec4w_s0", "frozen_gu", "expected dec4w_s0");
    CHECK(f11_gemv_variant_name(down_candidate_variant()) == "dec4b_s0", "frozen_dn", "expected dec4b_s0");

    RunHeader legacy;
    legacy.kind = "real_checkpoint_sample";
    legacy.run_id = "20260101T000000Z-1";
    legacy.started_utc = "2026-01-01T00:00:00Z";
    legacy.repo_revision = "abc";
    const std::string leg_js = header_json(legacy, true);
    CHECK(leg_js.find("\"schema_version\": 3") != std::string::npos &&
              leg_js.find("\"payload_version\"") == std::string::npos,
          "legacy_header_compat", leg_js);

    const RunHeader replay_h = make_ready_slot_replay_header(7, "rev1");
    const std::string rep_js = header_json(replay_h, true);
    CHECK(rep_js.find("\"schema_version\": 4") != std::string::npos &&
              rep_js.find("\"payload_version\": 1") != std::string::npos &&
              rep_js.find("\"kind\": \"ready_slot_replay\"") != std::string::npos,
          "replay_header_envelope", rep_js);
}

void test_lossless_json_and_strict_parser() {
    const double vals[] = {
        0.0, 1.0, 95.0 / 100.0, 105.0 / 100.0, 102.0 / 100.0,
        120.75000000000001, 0.12345678901234568, 1e-12, 1e20, DBL_MIN,
    };
    for (double v : vals) {
        const std::string s = json_f64_exact(v);
        char *end = nullptr;
        const double round_trip = std::strtod(s.c_str(), &end);
        CHECK(end == s.c_str() + s.size() && round_trip == v, "f64_exact_roundtrip", s);
    }
    CHECK(json_f64_exact(-0.0) == "0", "f64_exact_neg_zero", json_f64_exact(-0.0));
    CHECK(json_f64_exact(std::nan("")) == "null", "f64_exact_nan", json_f64_exact(std::nan("")));
    CHECK(json_f64_exact(HUGE_VAL) == "null", "f64_exact_inf", json_f64_exact(HUGE_VAL));

    std::set<std::string> ids;
    for (int i = 0; i < 64; ++i) {
        const std::string id = make_fresh_run_id();
        CHECK(!id.empty() && id.find('/') == std::string::npos && id != "." && id != "..", "fresh_run_id_safe", id);
        CHECK(ids.insert(id).second, "fresh_run_id_unique", id);
    }

    json_strict::JsonValue v;
    std::string err;
    for (const char *bad : {"\x80", "\xc0\x80", "\xe0\x80\x80", "\xed\xa0\x80",
                            "\xf4\x90\x80\x80", "\xf0\x9f\x92"}) {
        CHECK(!json_strict::parse(json_escape(bad), v, err), "reject_invalid_utf8", err);
    }
    CHECK(json_strict::parse(json_escape("\xf0\x9f\x92\xa1"), v, err), "accept_valid_utf8", err);
    CHECK(!json_strict::parse("{\"x\": NaN}", v, err), "strict_reject_nan", err);
    CHECK(!json_strict::parse("{\"x\": Infinity}", v, err), "strict_reject_inf", err);
    CHECK(!json_strict::parse("{\"x\": 1, \"x\": 2}", v, err), "strict_reject_dup_key", err);
    CHECK(!json_strict::parse("{\"x\": 01}", v, err), "strict_reject_leading_zero", err);
    CHECK(!json_strict::parse("{\"x\": +1}", v, err), "strict_reject_plus", err);
    CHECK(!json_strict::parse("{\"x\": 1.}", v, err), "strict_reject_trailing_dot", err);
    CHECK(!json_strict::parse("{\"x\": .5}", v, err), "strict_reject_leading_dot", err);
    CHECK(!json_strict::parse("{\"x\": 1} trailing", v, err), "strict_reject_trailing", err);
    CHECK(json_strict::parse("{\"b\": true, \"f\": 1.5}", v, err), "strict_parse_valid", err);
    uint64_t u = 0;
    double d = 0.0;
    CHECK(!v.find("b")->get_u64(u) && !v.find("b")->get_f64(d), "strict_bool_not_num", "bool coerced to number");
    CHECK(!v.find("f")->get_u64(u) && v.find("f")->get_f64(d), "strict_float_not_u64", "float coerced to u64");
}

void test_provenance_and_metal_invariants() {
    CHECK(selection::detail::valid_utc("2000-02-29T23:59:59Z") &&
              !selection::detail::valid_utc("1900-02-29T00:00:00Z") &&
              !selection::detail::valid_utc("2000-03-01T24:00:00Z"),
          "utc_window", "invalid calendar or clock bounds");
    HostEnvironment env;
    env.os_name = "macOS";
    env.os_version = "27.3";
    env.os_build = "26C62";
    env.kernel_release = "27.3.0";
    env.architecture = "arm64";
    const std::string null_host = host_environment_json(env);
    json_strict::JsonValue parsed;
    std::string err;
    CHECK(json_strict::parse(null_host, parsed, err), "host_null_parse", err);
    CHECK(parsed.find("power_source")->is_null() &&
              parsed.find("power_mode")->is_null() &&
              parsed.find("low_power_mode")->is_null() &&
              parsed.find("thermal_state_start")->is_null() &&
              parsed.find("thermal_state_end")->is_null(),
          "host_unavailable_nulls", null_host);

    const ToolchainInfo tc = current_toolchain_info();
    CHECK(!tc.compiler.empty() && tc.compiler.find('/') == std::string::npos &&
              tc.flags_fingerprint.find('/') == std::string::npos,
          "toolchain_no_paths", tc.compiler + " | " + tc.flags_fingerprint);

    stbl::metal::weights::CheckpointRevision rev{
        kPinnedExpectedRevision, kPinnedExpectedRevision, "shard_metadata"};
    CHECK(validate_pinned_checkpoint_revision(rev, err), "rev_valid_shard", err);
    rev.evidence = "snapshot_path";
    CHECK(validate_pinned_checkpoint_revision(rev, err), "rev_valid_snap", err);
    rev.source = "unknown";
    CHECK(!validate_pinned_checkpoint_revision(rev, err), "rev_reject_unknown", err);
    rev.source = kPinnedExpectedRevision;
    rev.evidence = "unknown";
    CHECK(!validate_pinned_checkpoint_revision(rev, err), "rev_reject_bad_ev", err);

    CompilerSettings cs{"MTLLanguageVersion3_2", "MTLMathModeSafe", "MTLMathFloatingPointFunctionsPrecise", false, "", ""};
    CHECK(validate_required_metal_settings(cs, err), "metal_settings_valid", err);
    cs.fast_math_enabled = true;
    CHECK(!validate_required_metal_settings(cs, err), "metal_settings_reject_fast_math", err);
    cs.fast_math_enabled = false;
    cs.language_version = "MTLLanguageVersion3_1";
    CHECK(!validate_required_metal_settings(cs, err), "metal_settings_reject_msl", err);
}

void test_quantile_and_exact_math() {
    const std::vector<double> s4{40.0, 10.0, 30.0, 20.0};
    CHECK(compute_quantile(s4, 0.5) == 25.0, "q50_n4", "expected 25.0");
    CHECK(std::fabs(compute_quantile(s4, 0.95) - 38.5) < 1e-12, "q95_n4", "expected 38.5");

    CHECK(ratio_le_exact(19.0, 20.0, 95, 100), "exact_0_95_pass", "19/20 == 0.95");
    CHECK(!ratio_le_exact(std::nextafter(19.0, 20.0), 20.0, 95, 100), "exact_0_95_miss", "+1 ulp must miss");
    CHECK(ratio_le_exact(21.0, 20.0, 105, 100), "exact_1_05_pass", "21/20 == 1.05");
    CHECK(!ratio_le_exact(std::nextafter(21.0, 22.0), 20.0, 105, 100), "exact_1_05_miss", "+1 ulp must miss");
    CHECK(ratio_le_exact(51.0, 50.0, 102, 100), "exact_1_02_pass", "51/50 == 1.02");
    CHECK(!ratio_le_exact(std::nextafter(51.0, 52.0), 50.0, 102, 100), "exact_1_02_miss", "+1 ulp must miss");
    CHECK(!ratio_le_exact(2.85, 3.0, 95, 100), "exact_decimal_2_85_above",
          "double(2.85) > 57/20 in R, must miss 95/100");
    CHECK(ratio_le_exact(std::nextafter(2.85, 0.0), 3.0, 95, 100), "exact_decimal_2_85_below",
          "nextafter(2.85, 0.0) < 57/20 in R, must pass 95/100");
    CHECK(!ratio_le_exact(17.85, 17.0, 105, 100), "exact_decimal_17_85_above",
          "double(17.85) > 357/20 in R, must miss 105/100");
    CHECK(ratio_le_exact(std::nextafter(17.85, 0.0), 17.0, 105, 100), "exact_decimal_17_85_below",
          "nextafter(17.85, 0.0) < 357/20 in R, must pass 105/100");

    CHECK(ratio_cmp_exact(19.0, 20.0, 38.0, 40.0) == 0, "ratio_cmp_tie", "19/20 == 38/40");
    CHECK(!bf16_speedup_strict(100.0, 100.0), "bf16_strict_eq", "equality must not claim speedup");
    CHECK(bf16_speedup_strict(100.0, std::nextafter(100.0, 0.0)), "bf16_strict_gt", ">1.0 must claim");
}

// 48 groups in the shape the evaluator requires. The offsets and checksums are placeholders.
SelectionManifest fixture_manifest_groups() {
    SelectionManifest groups(kSelectionGroups);
    uint32_t pos = 0;
    for (size_t i = 0; i < groups.size(); ++i) {
        auto &g = groups[i];
        g.layer = i % kMainLayers;
        g.input = i / kMainLayers;
        g.input_seed = fixtures::sublayer_input_seed(1, g.layer, g.input);
        for (size_t j = 0; j < kRanks; ++j) {
            auto &s = g.slots[j];
            s.physical = pos++;
            s.expert.expert = j + kRanks * g.input;
            s.expert.projections.resize(2);
            s.expert.projections[1].relative_offset = kGateUpPackedBytes;
        }
    }
    return groups;
}

// A production-scale run carries the groups its digest covers, as the runner writes them.
void embed_fixture_manifest(RunFixtureConfig &rc) {
    const std::string forward = schedule_sha256(selection_schedule(false));
    const std::string data = groups_json(fixture_manifest_groups());
    rc.manifest_sha256 = sha256_hex(forward + "\n" + data);
    rc.manifest_extra = ", \"forward_schedule_sha256\": " + json_escape(forward) +
                        ", \"route_archive_sha256\": " + json_escape(kRouteArchiveSha256) + ", \"groups\": " + data;
}

void test_embedded_manifest_digest() {
    const SelectionManifest groups = fixture_manifest_groups();
    const std::string body = workload_manifest_json(groups, {}, schedule_sha256(selection_schedule(false)));
    json_strict::JsonValue manifest;
    std::string err;
    WorkloadManifestInfo info;
    CHECK(json_strict::parse(body, manifest, err) &&
              selection::detail::req_str(manifest, "manifest_sha256", info.manifest_sha256, err) &&
              selection::detail::check_embedded_manifest(manifest, info) && info.has_groups,
          "embedded_digest", "producer and evaluator must agree on canonical bytes");
    auto &last = manifest.obj_val.at("groups").arr_val.back().obj_val.at("slots").arr_val.back();
    ++last.obj_val.at("down").obj_val.at("crc_orig").u64_val;
    CHECK(!selection::detail::check_embedded_manifest(manifest, info),
          "embedded_crc", "mutating the final projection must invalidate the digest");
}

void test_production_scale_end_to_end() {
    RunFixtureConfig r1;
    r1.run = 1;
    r1.run_id = "20261217T061000Z-3001-1-000001";
    r1.run_order = "forward";
    r1.slot_count = 384;
    r1.group_count = 48;
    r1.cycles = 2;
    embed_fixture_manifest(r1);

    RunFixtureConfig r2 = r1;
    r2.run = 2;
    r2.run_id = "20261217T062000Z-3002-1-000002";
    r2.run_order = "reverse";

    const std::string fg_js = make_full_gate_json();
    const std::string r1_js = make_selection_run_json(r1);
    const std::string r2_js = make_selection_run_json(r2);
    const std::string fg_sha = sha256_hex(fg_js);
    const std::string r1_sha = sha256_hex(r1_js);
    const std::string r2_sha = sha256_hex(r2_js);

    std::ostringstream sess;
    sess << "{\"manifest_version\": 1, \"full_report\": {\"run_id\": \"20261217T060000Z-1001\", \"sha256\": "
         << json_escape(fg_sha) << "}, \"runs\": ["
         << "{\"run\": 1, \"run_id\": " << json_escape(r1.run_id) << ", \"sha256\": " << json_escape(r1_sha) << "}, "
         << "{\"run\": 2, \"run_id\": " << json_escape(r2.run_id) << ", \"sha256\": " << json_escape(r2_sha) << "}]}";
    const std::string sess_js = sess.str();

    const SelectionDecision dec = evaluate_selection(
        fg_js, fg_sha, r1_js, r1_sha, r2_js, r2_sha, &sess_js, SelectionPolicy::production());
    CHECK(dec.outcome == Outcome::kDecided && dec.passed && dec.selected_pair == PairCode::kGD &&
              dec.decision_kind == "candidate_selected" && dec.missed_thresholds.empty(),
          "prod_scale_gd", "expected production-scale GD selection");
    CHECK(dec.run1.stats.at("real_main").at("single_gate_up").at("G").sample_count == 768 &&
              dec.run1.stats.at("real_main").at("complete_sublayer").at("GD").sample_count == 96,
          "prod_scale_counts", "unexpected sample counts");

    // The same two runs with a bare digest agree with each other and prove nothing.
    {
        RunFixtureConfig b1 = r1, b2 = r2;
        b1.manifest_extra.clear();
        b2.manifest_extra.clear();
        const std::string b1_js = make_selection_run_json(b1), b2_js = make_selection_run_json(b2);
        const SelectionDecision bare = evaluate_selection(fg_js, fg_sha, b1_js, sha256_hex(b1_js), b2_js,
                                                          sha256_hex(b2_js), nullptr, SelectionPolicy::production());
        CHECK(bare.outcome == Outcome::kOpen && !bare.passed && bare.decision_open && !bare.has_selected_pair,
              "prod_scale_bare_digest", std::string("got outcome=") + outcome_name(bare.outcome));
    }

    // Also verify serialized decision JSON parses strictly with schema 4 / payload 1.
    RunHeader dh;
    dh.schema_version = kSelectionSchemaVersion;
    dh.payload_version = kSelectionPayloadVersion;
    dh.kind = kKindSelectionDecision;
    dh.run_id = make_fresh_run_id();
    dh.started_utc = utc_now_iso();
    dh.finished_utc = utc_now_iso();
    dh.mode = "select";
    dh.seed = 1;
    dh.repo_revision = r1.repo_revision;
    dh.checkpoint = dec.full_gate.checkpoint;
    PathRedactor redact;
    redact.add_cwd_and_home();
    const std::string sess_sha = sha256_hex(sess_js);
    const std::string dec_doc = header_json(dh, true) +
                                "  \"error\": null,\n  \"report_write\": {\"json\": true, \"runs_copy\": true},\n" +
                                decision_body_json(dec, fg_sha, r1_sha, r2_sha, &sess_sha, redact) + "}\n";
    json_strict::JsonValue parsed;
    std::string err;
    CHECK(json_strict::parse(dec_doc, parsed, err), "prod_scale_decision_json", err);
    uint64_t sv = 0, pv = 0;
    std::string kind, sel;
    CHECK(parsed.find("schema_version")->get_u64(sv) && sv == 4 &&
              parsed.find("payload_version")->get_u64(pv) && pv == 1 &&
              parsed.find("kind")->get_string(kind) && kind == kKindSelectionDecision &&
              parsed.find("selected_pair")->get_string(sel) && sel == "GD",
          "prod_scale_decision_fields", "unexpected decision envelope");
}

void test_boundary_equality_and_no_averaging() {
    // 1. Exact equality at 0.95 (19/20 -> 95/100), 1.05 (21/20 -> 105/100), 1.02 (51/50 -> 102/100) passes.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        for (RunFixtureConfig *r : {&r1, &r2}) {
            r->dists[{"eight_gate_up", "S"}] = {100.0, 100.0, 200.0, 200.0};
            r->dists[{"eight_gate_up", "G"}] = {95.0, 105.0, 190.0, 210.0};
            r->dists[{"eight_down", "S"}] = {100.0, 100.0, 200.0, 200.0};
            r->dists[{"eight_down", "D"}] = {95.0, 105.0, 190.0, 210.0};
            r->dists[{"fixed_routes", "SS"}] = {100.0, 100.0, 200.0, 200.0};
            r->dists[{"fixed_routes", "GD"}] = {102.0, 120.0, 204.0, 240.0};
        }
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided && dec.selected_pair == PairCode::kGD && dec.missed_thresholds.empty(),
              "boundary_exact_eq_all", "exact 0.95, 1.05, and 1.02 must pass");
    }

    // 2. Miss in Run 1 OR Run 2 (even when average easily passes!) must fail that threshold.
    const auto check_single_run_miss = [](bool in_run2, const std::string &wl, const std::string &cfg,
                                          double r1_p50, double r1_p95, double r2_p50, double r2_p95,
                                          PairCode expected_pair, const char *label) {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        for (RunFixtureConfig *r : {&r1, &r2}) {
            r->dists[{"eight_gate_up", "S"}] = {100.0, 100.0, 200.0, 200.0};
            r->dists[{"eight_gate_up", "G"}] = {90.0, 100.0, 190.0, 210.0};
            r->dists[{"eight_down", "S"}] = {100.0, 100.0, 200.0, 200.0};
            r->dists[{"eight_down", "D"}] = {90.0, 100.0, 190.0, 210.0};
            r->dists[{"fixed_routes", "SS"}] = {100.0, 100.0, 200.0, 200.0};
            r->dists[{"fixed_routes", "GS"}] = {95.0, 110.0, 195.0, 210.0};
            r->dists[{"fixed_routes", "SD"}] = {96.0, 110.0, 196.0, 210.0};
            r->dists[{"fixed_routes", "GD"}] = {94.0, 110.0, 194.0, 210.0};
        }
        RunFixtureConfig &bad = in_run2 ? r2 : r1;
        RunFixtureConfig &good = in_run2 ? r1 : r2;
        good.dists[{wl, cfg}] = {in_run2 ? r1_p50 : r2_p50, in_run2 ? r1_p95 : r2_p95, 190.0, 210.0};
        bad.dists[{wl, cfg}] = {in_run2 ? r2_p50 : r1_p50, in_run2 ? r2_p95 : r1_p95, 190.0, 210.0};
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided && dec.selected_pair == expected_pair && !dec.missed_thresholds.empty(),
              label, "expected miss without cross-run averaging");
    };

    // Average p50 = (50 + 96) / 2 = 73 <= 95, but Run 2 (or Run 1) is 96 > 95 -> G misses, falls back to SD.
    check_single_run_miss(false, "eight_gate_up", "G", 96.0, 100.0, 50.0, 100.0, PairCode::kSD, "miss_r1_p50_gu");
    check_single_run_miss(true, "eight_gate_up", "G", 50.0, 100.0, 96.0, 100.0, PairCode::kSD, "miss_r2_p50_gu");
    // Average p95 = (50 + 106) / 2 = 78 <= 105, but one run is 106 > 105 -> D misses, falls back to GS.
    check_single_run_miss(false, "eight_down", "D", 90.0, 106.0, 90.0, 50.0, PairCode::kGS, "miss_r1_p95_dn");
    check_single_run_miss(true, "eight_down", "D", 90.0, 50.0, 90.0, 106.0, PairCode::kGS, "miss_r2_p95_dn");
    // Average chain p50 = (50 + 103) / 2 = 76.5 <= 102, but one run is 103 > 102 -> GD misses, GS wins over SD.
    check_single_run_miss(false, "fixed_routes", "GD", 103.0, 110.0, 50.0, 110.0, PairCode::kGS, "miss_r1_chain_gd");
    check_single_run_miss(true, "fixed_routes", "GD", 50.0, 110.0, 103.0, 110.0, PairCode::kGS, "miss_r2_chain_gd");

    // 3. Faster chain qualifies without a lower bound.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r1.dists[{"fixed_routes", "GD"}] = {30.0, 40.0, 60.0, 80.0};
        r2.dists[{"fixed_routes", "GD"}] = {35.0, 45.0, 65.0, 85.0};
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided && dec.selected_pair == PairCode::kGD, "faster_chain_no_lower_bound",
              "fast chain must qualify");
    }

    // 4. BF16 speedup strictly > 1.0 in each run; equality does NOT claim speedup; forged claim rejected.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r1.dists[{"eight_gate_up", "bf16"}] = {100.0, 120.0, 200.0, 240.0};
        r1.dists[{"eight_gate_up", "G"}] = {100.0, 120.0, 200.0, 240.0};  // equality in Run 1
        r1.dists[{"eight_gate_up", "S"}] = {120.0, 140.0, 220.0, 250.0};
        r2.dists[{"eight_gate_up", "bf16"}] = {130.0, 150.0, 230.0, 260.0};
        r2.dists[{"eight_gate_up", "G"}] = {100.0, 120.0, 190.0, 220.0};
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided, "bf16_eq_decided", "expected decided");
        bool found_gu_gpu = false, found_gu_wall = false;
        for (const auto &c : dec.bf16_speedups) {
            if (c.workload == "eight_gate_up" && c.metric == "gpu_us") {
                found_gu_gpu = true;
                CHECK(!c.claimed, "bf16_eq_no_gpu_claim", "ratio == 1.0 in Run 1 must not claim speedup");
            }
            if (c.workload == "eight_gate_up" && c.metric == "wall_us") {
                found_gu_wall = true;
                CHECK(!c.claimed, "bf16_eq_no_wall_claim", "wall ratio == 1.0 in Run 1 must not claim speedup");
            }
        }
        CHECK(found_gu_gpu && found_gu_wall, "bf16_claims_present", "missing eight_gate_up speedup entries");

        r1.claim_bf16_target = {"eight_gate_up", "G"};
        const auto forged = eval_compact(r1, r2);
        CHECK(forged.outcome == Outcome::kInvalidated, "forged_bf16_claim_eq",
              "claiming BF16 speedup at equality must invalidate");
    }
}

void test_all_selection_branches() {
    // Branch 1: GD qualifies -> GD.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided && dec.selected_pair == PairCode::kGD &&
                  dec.decision_kind == "candidate_selected",
              "branch_gd", "expected GD");
    }

    // Branch 2: Only GS qualifies -> GS.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r1.dists[{"eight_down", "D"}] = {115.0, 130.0, 200.0, 230.0};  // misses 0.95x of 120 (114)
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided && dec.selected_pair == PairCode::kGS &&
                  dec.decision_kind == "mixed_fallback_speed_miss",
              "branch_gs_only", "expected GS");
    }

    // Branch 3: Only SD qualifies -> SD.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r2.dists[{"eight_gate_up", "G"}] = {115.0, 130.0, 200.0, 230.0};
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided && dec.selected_pair == PairCode::kSD &&
                  dec.decision_kind == "mixed_fallback_speed_miss",
              "branch_sd_only", "expected SD");
    }

    // Branch 4: Both GS and SD qualify (GD misses chain), GS has smaller worst-run ratio -> GS.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        for (RunFixtureConfig *r : {&r1, &r2}) {
            r->dists[{"fixed_routes", "SS"}] = {100.0, 120.0, 200.0, 240.0};
            r->dists[{"fixed_routes", "GD"}] = {103.0, 125.0, 205.0, 245.0};
        }
        r1.dists[{"fixed_routes", "GS"}] = {92.0, 110.0, 192.0, 210.0};
        r2.dists[{"fixed_routes", "GS"}] = {96.0, 110.0, 196.0, 210.0};  // worst GS = 0.96
        r1.dists[{"fixed_routes", "SD"}] = {98.0, 110.0, 198.0, 210.0};  // worst SD = 0.98
        r2.dists[{"fixed_routes", "SD"}] = {85.0, 110.0, 185.0, 210.0};
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided && dec.selected_pair == PairCode::kGS, "branch_both_pick_gs",
              "expected GS (0.96 < 0.98)");
    }

    // Branch 5: Both GS and SD qualify (GD misses chain), SD has smaller worst-run ratio -> SD.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        for (RunFixtureConfig *r : {&r1, &r2}) {
            r->dists[{"fixed_routes", "SS"}] = {100.0, 120.0, 200.0, 240.0};
            r->dists[{"fixed_routes", "GD"}] = {103.0, 125.0, 205.0, 245.0};
        }
        r1.dists[{"fixed_routes", "GS"}] = {80.0, 110.0, 180.0, 210.0};
        r2.dists[{"fixed_routes", "GS"}] = {101.0, 110.0, 201.0, 210.0};  // worst GS = 1.01
        r1.dists[{"fixed_routes", "SD"}] = {96.0, 110.0, 196.0, 210.0};
        r2.dists[{"fixed_routes", "SD"}] = {98.0, 110.0, 198.0, 210.0};  // worst SD = 0.98
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided && dec.selected_pair == PairCode::kSD, "branch_both_pick_sd",
              "expected SD (0.98 < 1.01)");
    }

    // Branch 6: Exact tie on worst-run ratio (across differently scaled SS baselines!) -> GS wins tie.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r1.dists[{"fixed_routes", "SS"}] = {100.0, 120.0, 200.0, 240.0};
        r2.dists[{"fixed_routes", "SS"}] = {200.0, 220.0, 300.0, 340.0};
        r1.dists[{"fixed_routes", "GD"}] = {105.0, 130.0, 210.0, 250.0};
        r2.dists[{"fixed_routes", "GD"}] = {210.0, 240.0, 320.0, 360.0};
        // GS worst = max(90/100=0.90, 200/200=1.00) = 1.00
        r1.dists[{"fixed_routes", "GS"}] = {90.0, 110.0, 190.0, 210.0};
        r2.dists[{"fixed_routes", "GS"}] = {200.0, 210.0, 290.0, 310.0};
        // SD worst = max(100/100=1.00, 170/200=0.85) = 1.00 (exact tie)
        r1.dists[{"fixed_routes", "SD"}] = {100.0, 110.0, 190.0, 210.0};
        r2.dists[{"fixed_routes", "SD"}] = {170.0, 210.0, 270.0, 310.0};
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided && dec.selected_pair == PairCode::kGS, "branch_tie_breaks_gs",
              "exact worst-run ratio tie must select GS");
    }

    // Branch 7: Both single shapes qualify, all three candidate chains miss 1.02 -> SS.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r1.dists[{"fixed_routes", "SS"}] = {100.0, 120.0, 200.0, 240.0};
        r1.dists[{"fixed_routes", "GS"}] = {103.0, 125.0, 205.0, 245.0};
        r1.dists[{"fixed_routes", "SD"}] = {103.0, 125.0, 205.0, 245.0};
        r1.dists[{"fixed_routes", "GD"}] = {103.0, 125.0, 205.0, 245.0};
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided && dec.selected_pair == PairCode::kSS &&
                  dec.decision_kind == "scalar_fallback_speed_miss",
              "branch_chain_misses_ss", "expected SS fallback");
    }

    // Branch 8: Neither G nor D qualifies (valid speed miss) -> SS with missed_thresholds, not open/invalidated.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r1.dists[{"eight_gate_up", "G"}] = {119.0, 130.0, 210.0, 240.0};
        r2.dists[{"eight_down", "D"}] = {119.0, 130.0, 210.0, 240.0};
        r1.dists[{"complete_sublayer", "SS"}] = {120.0, 140.0, 110.0, 130.0};
        r2.dists[{"complete_sublayer", "SS"}] = {120.0, 140.0, 120.0, 140.0};
        const auto dec = eval_compact(r1, r2);
        CHECK(dec.outcome == Outcome::kDecided && dec.passed && !dec.decision_open &&
                  dec.selected_pair == PairCode::kSS && dec.decision_kind == "scalar_fallback_speed_miss" &&
                  dec.quarantined_candidates.empty() && !dec.signoff_blocked &&
                  dec.missed_thresholds.size() == 2,
              "branch_valid_speed_miss_ss", "valid speed miss must cleanly keep verified SS fallback");
        CHECK(dec.host_costs.size() == 2 && dec.host_costs[0].run_number == 1 &&
                  dec.host_costs[1].run_number == 2 && dec.host_costs[0].config == "SS" &&
                  dec.host_costs[1].config == "SS" && dec.host_costs[0].negative_count == 8 &&
                  dec.host_costs[0].p50_wall_minus_gpu_us == -10.0 &&
                  dec.host_costs[0].p95_wall_minus_gpu_us == -10.0 &&
                  dec.host_costs[1].negative_count == 0 && dec.host_costs[1].p50_wall_minus_gpu_us == 0.0 &&
                  dec.host_costs[1].p95_wall_minus_gpu_us == 0.0,
              "ss_signed_residuals", "keep one signed, non-gating residual summary per SS run");
    }
}

void test_rejections_and_quarantine() {
    const auto expect_not_decided = [](const SelectionDecision &dec, Outcome want_out, const char *label) {
        CHECK(dec.outcome == want_out && !dec.passed && dec.decision_open && !dec.has_selected_pair,
              label, std::string("got outcome=") + outcome_name(dec.outcome));
    };

    // Duplicate runs (same run_id, same run number, same run_order).
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r2.run_id = r1.run_id;
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "dup_run_id");
    }
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(1, "reverse");
        r2.run_id = "20261217T062000Z-2002-1-000002";
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "dup_run_number");
    }
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "forward");
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "same_run_order");
    }

    // Partial sweep / unclosed ledger / missing source_revision / wrong full gate variant.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        FullGateOverrides fg;
        fg.part = "projections";
        expect_not_decided(eval_compact(r1, r2, fg), Outcome::kOpen, "partial_sweep_part");
        fg = FullGateOverrides{};
        fg.gate_closed = false;
        expect_not_decided(eval_compact(r1, r2, fg), Outcome::kOpen, "partial_sweep_gate_open");
        fg = FullGateOverrides{};
        fg.omit_source_rev = true;
        expect_not_decided(eval_compact(r1, r2, fg), Outcome::kOpen, "missing_source_rev");
        fg = FullGateOverrides{};
        fg.main_comparisons = 20479ull;
        expect_not_decided(eval_compact(r1, r2, fg), Outcome::kOpen, "partial_sweep_counts");
        fg = FullGateOverrides{};
        fg.path_words_cand0 = "dec4b_s0";
        expect_not_decided(eval_compact(r1, r2, fg), Outcome::kOpen, "wrong_full_gate_variant");
    }

    // Cross-run provenance & Metal setting mismatches.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r2.kernel_sha256 = std::string(64, 'c');
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "mismatch_kernel_sha");
        r2 = make_compact_run(2, "reverse");
        r2.seed = 99;
        r2.manifest_seed = 99;
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "mismatch_seed");
        r2 = make_compact_run(2, "reverse");
        r2.fast_math_enabled = true;
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "bad_fast_math");
        r2 = make_compact_run(2, "reverse");
        r2.device_name = "Other GPU";
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "mismatch_device");
        r2 = make_compact_run(2, "reverse");
        r2.os_build = "26C99";
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "mismatch_os_build");
        r2 = make_compact_run(2, "reverse");
        r2.toolchain_compiler = "Other Clang";
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "mismatch_toolchain");
    }

    // Wrong kernel on candidate / control.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r1.wrong_kernel_target = {"eight_gate_up", "G"};
        r1.wrong_kernel_gu = "dec4b_s0";
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "wrong_kernel_gu");

        r1 = make_compact_run(1, "forward");
        r1.wrong_kernel_target = {"eight_down", "S"};
        r1.wrong_kernel_dn = "scalar_s128";
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "wrong_kernel_ctrl");
    }

    // Altered manifest (sha mismatch, seed mismatch, reuse < 512 MiB, cycles < 2).
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r2.manifest_sha256 = std::string(64, 'f');
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "altered_manifest_sha");

        r2 = make_compact_run(2, "reverse");
        r2.manifest_seed = 42;
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "altered_manifest_seed");

        r2 = make_compact_run(2, "reverse");
        r2.obs_dn_reuse = kMinReuseDistanceBytes - 1ull;
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "altered_manifest_reuse");

        r1 = make_compact_run(1, "forward");
        r2 = make_compact_run(2, "reverse");
        r1.cycles = 1;
        r2.cycles = 1;
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "altered_manifest_cycles");

        r1 = make_compact_run(1, "forward");
        r2 = make_compact_run(2, "reverse");
        r1.slot_count = 4;
        r2.slot_count = 4;
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "altered_manifest_slots");

        r1 = make_compact_run(1, "forward");
        r2 = make_compact_run(2, "reverse");
        r1.group_count = 2;
        r2.group_count = 2;
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "altered_manifest_groups");
    }

    // Missing pair / workload / pool / sample.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r1.omit_config = {"fixed_routes", "SD"};
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "missing_pair_sd");

        r1 = make_compact_run(1, "forward");
        r1.omit_workload = "complete_sublayer";
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "missing_workload");

        r1 = make_compact_run(1, "forward");
        r1.omit_pool = "forced_fallback";
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "missing_pool");

        r1 = make_compact_run(1, "forward");
        r1.drop_last_sample_target = {"eight_down", "D"};
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "missing_sample");
    }

    // Interrupted / thermal throttling vs unavailable thermal/power (null).
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r1.interrupted = true;
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "interrupted_run");

        r1 = make_compact_run(1, "forward");
        r2.thermal_end = "serious";
        expect_not_decided(eval_compact(r1, r2), Outcome::kOpen, "thermal_throttling");

        r2 = make_compact_run(2, "reverse");
        r2.thermal_start.clear();
        r2.thermal_end.clear();
        r2.null_optional_host = true;
        const auto dec_null_host = eval_compact(r1, r2);
        CHECK(dec_null_host.outcome == Outcome::kDecided, "null_optional_host_allowed",
              "null thermal/power fields must be allowed when unavailable");
    }

    // Session manifest validation.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        const std::string bad_sess =
            "{\"manifest_version\": 1, \"full_report\": {\"run_id\": \"wrong\", \"sha256\": \"" +
            std::string(64, '0') + "\"}, \"runs\": []}";
        expect_not_decided(eval_compact(r1, r2, {}, &bad_sess), Outcome::kOpen, "bad_session_manifest");
    }

    // Duplicate sample, zero/negative/null timing, forged summary -> kInvalidated.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r1.duplicate_sample_target = {"eight_gate_up", "G"};
        expect_not_decided(eval_compact(r1, r2), Outcome::kInvalidated, "duplicate_sample");

        r1 = make_compact_run(1, "forward");
        r1.duplicate_event_index = true;
        expect_not_decided(eval_compact(r1, r2), Outcome::kInvalidated, "duplicate_event_index");

        r1 = make_compact_run(1, "forward");
        r1.bad_timing_target = {"eight_down", "D"};
        r1.bad_timing_value = 0.0;
        expect_not_decided(eval_compact(r1, r2), Outcome::kInvalidated, "zero_timing");

        r1 = make_compact_run(1, "forward");
        r1.bad_timing_target = {"eight_down", "D"};
        r1.bad_timing_value = -1.5;
        r1.bad_timing_on_wall = true;
        expect_not_decided(eval_compact(r1, r2), Outcome::kInvalidated, "negative_wall_timing");

        r1 = make_compact_run(1, "forward");
        r1.bad_timing_target = {"eight_gate_up", "S"};
        r1.bad_timing_null = true;
        expect_not_decided(eval_compact(r1, r2), Outcome::kInvalidated, "null_timing");

        r1 = make_compact_run(1, "forward");
        r1.forge_summary_target = {"fixed_routes", "GD"};
        r1.forged_p50_gpu = 12.34;
        expect_not_decided(eval_compact(r1, r2), Outcome::kInvalidated, "forged_summary");
    }

    // Trial invalidation & quarantine vs control sign-off block vs failed run rejection.
    {
        RunFixtureConfig r1 = make_compact_run(1, "forward");
        RunFixtureConfig r2 = make_compact_run(2, "reverse");
        r1.exactness_fail_target = {"eight_gate_up", "G"};
        const auto dec_g = eval_compact(r1, r2);
        CHECK(dec_g.outcome == Outcome::kInvalidated && dec_g.decision_kind == "candidate_quarantined" &&
                  !dec_g.signoff_blocked && dec_g.quarantined_candidates == std::vector<std::string>{"G"},
              "quarantine_g", "expected G quarantined");

        r1 = make_compact_run(1, "forward");
        r1.unverified_sample_target = {"fixed_routes", "SD"};
        const auto dec_d = eval_compact(r1, r2);
        CHECK(dec_d.outcome == Outcome::kInvalidated && dec_d.decision_kind == "candidate_quarantined" &&
                  !dec_d.signoff_blocked && dec_d.quarantined_candidates == std::vector<std::string>{"D"},
              "quarantine_d", "expected D quarantined");

        r1 = make_compact_run(1, "forward");
        r1.bad_dispatch_target = {"eight_down", "S"};
        const auto dec_ctrl = eval_compact(r1, r2);
        CHECK(dec_ctrl.outcome == Outcome::kInvalidated &&
                  dec_ctrl.decision_kind == "control_invalid_blocks_signoff" &&
                  dec_ctrl.signoff_blocked,
              "control_blocks_signoff", "control failure must block sign-off");

        r1 = make_compact_run(1, "forward");
        r1.passed = false;
        const auto dec_fail = eval_compact(r1, r2);
        CHECK(dec_fail.outcome == Outcome::kInvalidated &&
                  dec_fail.decision_kind == "failed_run_rejected",
              "failed_run_rejected", "failed run must be invalidated");
    }
}

void test_write_failures_and_stale_reports() {
    // 1. StrictArgParser and PathRedactor::add_cwd_and_home.
    {
        std::string a, b;
        const char *argv1[] = {"prog", "--a", "--b", "val"};
        const StrictArgResult r1 = StrictArgParser::parse(4, const_cast<char **>(argv1), {{"--a", &a}, {"--b", &b}});
        CHECK(!r1.ok && r1.error_field == "a" && b == "val", "strict_arg_opt_as_val", r1.error_message);

        const char *argv2[] = {"prog", "--a", "1", "--a", "2"};
        const StrictArgResult r2 = StrictArgParser::parse(5, const_cast<char **>(argv2), {{"--a", &a}});
        CHECK(!r2.ok && r2.error_field == "a", "strict_arg_dup", r2.error_message);

        const char *argv3[] = {"prog", "--bogus", "1"};
        const StrictArgResult r3 = StrictArgParser::parse(3, const_cast<char **>(argv3), {{"--a", &a}});
        CHECK(!r3.ok && r3.error_field == "arguments", "strict_arg_unknown", r3.error_message);

        char cwd_buf[4096] = {};
        if (getcwd(cwd_buf, sizeof cwd_buf)) {
            PathRedactor pr;
            pr.add_cwd_and_home();
            const std::string red = pr.apply(std::string("failed at ") + cwd_buf + "/secret/file.json");
            CHECK(red.find(cwd_buf) == std::string::npos && red.find("<cwd>/secret/file.json") != std::string::npos,
                  "redactor_cwd", red);
        }
    }

    // 2. Two-copy persistence, stale report removal, and failure of either destination.
    char tmpl[] = "/tmp/stbl_sel_host_XXXXXX";
    char *dir_p = mkdtemp(tmpl);
    CHECK(dir_p != nullptr, "mkdtemp", "failed creating temp dir");
    if (!dir_p) return;
    const std::string tmp_dir = dir_p;

    const auto render_stub = [](bool passed, const std::string &err_js, const std::string &rw_js) {
        return std::string("{\"schema_version\": 4, \"payload_version\": 1, \"passed\": ") +
               (passed ? "true" : "false") + ", \"status\": " + (passed ? "\"passed\"" : "\"failed\"") +
               ", \"error\": " + err_js + ", \"report_write\": " + rw_js + "}\n";
    };

    // Case A: stale latest --json removed & replaced, byte-identical with archived copy.
    {
        const std::string latest = tmp_dir + "/latest.json";
        const std::string runs = tmp_dir + "/runs";
        const std::string rid = make_fresh_run_id();
        CHECK(atomic_write_text(latest, "{\"passed\": true}\n"), "seed_stale", "write failed");
        LatestReport output(latest, rid);
        CHECK(output.claim({}), "remove_stale", "unlink failed");
        struct stat st{};
        CHECK(stat(latest.c_str(), &st) != 0, "stale_removed", "stale latest should be gone");
        ReportWriteStatus ws;
        CHECK(persist_two_copy_report(output, runs, rid, "sel.json", true, "null", render_stub, ws),
              "persist_both_ok", "expected write success");
        std::string b1, b2, rerr;
        CHECK(read_file_bytes(latest, b1, rerr) && read_file_bytes(runs + "/" + rid + "/sel.json", b2, rerr) &&
                  b1 == b2,
              "persist_identical", "both copies must match");
    }

    // Case B: runs_dir blocked by a regular file on a passing run -> --json gets failed report_write.
    {
        const std::string latest = tmp_dir + "/runs-blocked.json";
        const std::string runs_file = tmp_dir + "/runs-is-file";
        CHECK(atomic_write_text(runs_file, "blocker"), "seed_blocker_file", "write failed");
        ReportWriteStatus ws;
        const auto rid = make_fresh_run_id();
        LatestReport output(latest, rid);
        CHECK(output.claim({}), "claim_latest", "claim failed");
        CHECK(!persist_two_copy_report(output, runs_file, rid, "sel.json", true, "null", render_stub, ws),
              "persist_runs_fail", "expected write failure");
        CHECK(ws.json_written && !ws.runs_written, "ws_runs_fail", "expected json=true runs=false");
        std::string body, rerr;
        json_strict::JsonValue parsed;
        CHECK(read_file_bytes(latest, body, rerr) && json_strict::parse(body, parsed, rerr), "read_runs_fail_json", rerr);
        bool p = true;
        std::string stage, field;
        CHECK(parsed.find("passed")->get_bool(p) && !p &&
                  parsed.find("error")->find("stage")->get_string(stage) && stage == "report" &&
                  parsed.find("error")->find("field")->get_string(field) && field == "runs_dir",
              "runs_fail_report_fields", body);
    }

    // Case C: --json blocked by <json>.tmp.<pid> directory on a passing run -> stale --json stays gone,
    // archived copy rewritten with passed=false and report_write.json=false.
    {
        const std::string latest = tmp_dir + "/json-blocked.json";
        const std::string runs = tmp_dir + "/runs-json-blocked";
        const std::string rid = make_fresh_run_id();
        const std::string tmp_block = latest + ".tmp." + std::to_string(static_cast<unsigned long>(getpid()));
        CHECK(atomic_write_text(latest, "{\"stale\": true}\n"), "seed_stale_c", "write failed");
        LatestReport output(latest, rid);
        CHECK(output.claim({}), "remove_stale_c", "unlink failed");
        CHECK(mkdir(tmp_block.c_str(), 0755) == 0, "mkdir_tmp_block", "mkdir failed");
        ReportWriteStatus ws;
        CHECK(!persist_two_copy_report(output, runs, rid, "sel.json", true, "null", render_stub, ws),
              "persist_json_fail", "expected json write failure");
        CHECK(!ws.json_written && ws.runs_written, "ws_json_fail", "expected json=false runs=true");
        struct stat st{};
        CHECK(stat(latest.c_str(), &st) != 0, "stale_stays_gone", "stale latest must not exist");
        std::string body, rerr;
        json_strict::JsonValue parsed;
        CHECK(read_file_bytes(runs + "/" + rid + "/sel.json", body, rerr) &&
                  json_strict::parse(body, parsed, rerr),
              "read_json_fail_archive", rerr);
        bool p = true;
        std::string stage, field;
        CHECK(parsed.find("passed")->get_bool(p) && !p &&
                  parsed.find("error")->find("stage")->get_string(stage) && stage == "report" &&
                  parsed.find("error")->find("field")->get_string(field) && field == "json",
              "json_fail_archive_fields", body);
        rmdir(tmp_block.c_str());
    }

    // Supersession starts at claim time, even before the newer process has published.
    {
        const auto path = tmp_dir + "/concurrent.json";
        LatestReport a(path, make_fresh_run_id()), b(path, make_fresh_run_id());
        CHECK(a.claim({}) && b.claim({}), "claim_twice", "failed to claim latest report");
        CHECK(!a.publish("stale") && b.publish("current"), "claim_owner", "older run reclaimed latest");
        std::string contents, err;
        CHECK(read_file_bytes(path, contents, err) && contents == "current", "claim_contents", err);
        LatestReport protected_file(path, make_fresh_run_id());
        CHECK(!protected_file.claim({path}), "input_protected", "overwrote an input");
        CHECK(read_file_bytes(path, contents, err) && contents == "current", "preserved_input", err);
    }

    // Cleanup temp files cleanly.
    std::filesystem::remove_all(tmp_dir);
}

}  // namespace

int main() {
    test_f11_policy();
    test_contracts_and_envelopes();
    test_lossless_json_and_strict_parser();
    test_provenance_and_metal_invariants();
    test_quantile_and_exact_math();
    test_embedded_manifest_digest();
    test_production_scale_end_to_end();
    test_boundary_equality_and_no_averaging();
    test_all_selection_branches();
    test_rejections_and_quarantine();
    test_write_failures_and_stale_reports();

    if (g_failures == 0) {
        printf("test_selection_host: PASS (all host selection, provenance, boundary, and persistence tests passed)\n");
        return 0;
    }
    fprintf(stderr, "test_selection_host: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
