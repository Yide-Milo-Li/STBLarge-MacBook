#pragma STDC FP_CONTRACT OFF

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "metal/weights/catalog.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/expert_single.h"
#include "real_coverage.h"
#include "real_smoke.h"
#include "real_sublayer.h"
#include "real_sweep.h"
#include "report.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;

std::string hex8_str(uint32_t v) {
    char buf[16];
    snprintf(buf, sizeof buf, "0x%08x", v);
    return buf;
}

std::string hex4_str(uint16_t v) {
    char buf[16];
    snprintf(buf, sizeof buf, "0x%04x", v);
    return buf;
}

void write_u32_hex_array(std::ostringstream &os, const std::vector<uint32_t> &vals) {
    os << "[";
    for (size_t i = 0; i < vals.size(); ++i) {
        if (i) os << ", ";
        os << json_escape(hex8_str(vals[i]));
    }
    os << "]";
}

void write_u16_hex_array(std::ostringstream &os, const std::vector<uint16_t> &vals) {
    os << "[";
    for (size_t i = 0; i < vals.size(); ++i) {
        if (i) os << ", ";
        os << json_escape(hex4_str(vals[i]));
    }
    os << "]";
}

void write_f32_array(std::ostringstream &os, const std::vector<uint32_t> &bits) {
    os << "[";
    for (size_t i = 0; i < bits.size(); ++i) {
        if (i) os << ", ";
        os << json_f32(f32_from_bits(bits[i]));
    }
    os << "]";
}

// What the kernel reported per SIMD-group next to what the row records predict.
std::string path_check_json(bool ran, const F11PathCheck &p) {
    if (!ran) return "null";
    return "{\"groups\": " + std::to_string(p.groups) + ", \"max_words\": " + std::to_string(p.max_words) +
           ", \"predicted_direct\": " + std::to_string(p.predicted_direct) +
           ", \"gpu_direct\": " + std::to_string(p.gpu_direct) +
           ", \"mismatches\": " + std::to_string(p.mismatches) + "}";
}

void write_projection_json(std::ostringstream &os, const ProjectionParityTrace &t, const std::string &indent) {
    os << "{\n";
    os << indent << "  \"tensor_name\": " << json_escape(t.tensor_name) << ",\n";
    os << indent << "  \"projection_index\": " << t.projection_index << ",\n";
    os << indent << "  \"rows\": " << t.rows << ",\n";
    os << indent << "  \"k\": " << t.k << ",\n";
    os << indent << "  \"packed_bytes\": " << t.packed_bytes << ",\n";
    os << indent << "  \"exception_base\": " << t.exception_base << ",\n";
    os << indent << "  \"exception_length\": " << t.exception_length << ",\n";
    os << indent << "  \"fallback_groups\": " << t.fallback_groups << ",\n";
    os << indent << "  \"total_groups\": " << t.total_groups << ",\n";
    // A comparison that did not run is null: 0 would claim it ran and found no difference.
    const bool dec = t.ran_decode_checks;
    const bool glob = t.ran_global_exc;
    const bool p0 = t.ran_phase0_controls;
    os << indent << "  \"ran_decode_checks\": " << (dec ? "true" : "false") << ",\n";
    os << indent << "  \"ran_global_exc\": " << (glob ? "true" : "false") << ",\n";
    os << indent << "  \"ran_phase0_controls\": " << (p0 ? "true" : "false") << ",\n";
    os << indent << "  \"decode_bounded_word_diffs\": " << json_count(dec, t.decode_bounded_word_diffs) << ",\n";
    os << indent << "  \"decode_global_word_diffs\": " << json_count(dec && glob, t.decode_global_word_diffs) << ",\n";
    os << indent << "  \"decode_phase0_word_diffs\": " << json_count(dec && p0, t.decode_phase0_word_diffs) << ",\n";
    os << indent << "  \"bf16_vs_ref_f32_diffs\": " << t.bf16_vs_ref_f32_diffs << ",\n";
    os << indent << "  \"bf16_vs_ref_bf16_diffs\": " << t.bf16_vs_ref_bf16_diffs << ",\n";
    os << indent << "  \"f11_bounded_vs_bf16_f32_diffs\": " << t.f11_bounded_vs_bf16_f32_diffs << ",\n";
    os << indent << "  \"f11_bounded_vs_bf16_bf16_diffs\": " << t.f11_bounded_vs_bf16_bf16_diffs << ",\n";
    os << indent << "  \"f11_global_vs_bf16_f32_diffs\": " << json_count(glob, t.f11_global_vs_bf16_f32_diffs) << ",\n";
    os << indent << "  \"f11_global_vs_bf16_bf16_diffs\": " << json_count(glob, t.f11_global_vs_bf16_bf16_diffs) << ",\n";
    os << indent << "  \"phase0_bf16_vs_view_f32_diffs\": " << json_count(p0, t.phase0_bf16_vs_view_f32_diffs) << ",\n";
    os << indent << "  \"phase0_f11_vs_bf16_f32_diffs\": " << json_count(p0, t.phase0_f11_vs_bf16_f32_diffs) << ",\n";
    os << indent << "  \"control_variant\": " << json_escape(f11_gemv_variant_name(kF11ControlVariant)) << ",\n";
    os << indent << "  \"control_path_bounded\": " << path_check_json(true, t.control_bounded_path) << ",\n";
    os << indent << "  \"control_path_global\": " << path_check_json(glob, t.control_global_path) << ",\n";
    os << indent << "  \"variants\": [\n";
    for (size_t i = 0; i < t.variants.size(); ++i) {
        const auto &v = t.variants[i];
        os << indent << "    {\"name\": " << json_escape(f11_gemv_variant_name(v.variant))
           << ", \"bounded_f32_diffs\": " << v.bounded_f32_diffs
           << ", \"bounded_bf16_diffs\": " << v.bounded_bf16_diffs
           << ", \"bounded_path\": " << path_check_json(true, v.bounded_path)
           << ", \"global_f32_diffs\": " << json_count(v.ran_global_exc, v.global_f32_diffs)
           << ", \"global_bf16_diffs\": " << json_count(v.ran_global_exc, v.global_bf16_diffs)
           << ", \"global_path\": " << path_check_json(v.ran_global_exc, v.global_path) << "}"
           << (i + 1 < t.variants.size() ? "," : "") << "\n";
    }
    os << indent << "  ],\n";
    os << indent << "  \"nonfinite_count\": " << t.nonfinite_count << ",\n";
    os << indent << "  \"slot_bytes_unchanged\": " << (t.slot_bytes_unchanged ? "true" : "false") << ",\n";
    os << indent << "  \"fp64_diag\": {\n";
    os << indent << "    \"max_abs_err\": " << json_f64_sci(t.fp64_diag.max_abs_err) << ",\n";
    os << indent << "    \"max_rel_err\": " << json_f64_sci(t.fp64_diag.max_rel_err) << ",\n";
    os << indent << "    \"l2_rel_err\": " << json_f64_sci(t.fp64_diag.l2_rel_err) << ",\n";
    os << indent << "    \"max_abs_row\": " << t.fp64_diag.max_abs_row << ",\n";
    os << indent << "    \"max_rel_row\": " << t.fp64_diag.max_rel_row << ",\n";
    os << indent << "    \"nonfinite_count\": " << t.fp64_diag.nonfinite_count << "\n";
    os << indent << "  },\n";
    os << indent << "  \"sample_f32_values\": "; write_f32_array(os, t.sample_f32_bits); os << ",\n";
    os << indent << "  \"sample_f32_bits\": "; write_u32_hex_array(os, t.sample_f32_bits); os << ",\n";
    os << indent << "  \"sample_bf16_words\": "; write_u16_hex_array(os, t.sample_bf16_words); os << "\n";
    os << indent << "}";
}

std::string failure_json(const stbl::metal::compute::FailureDetail &f) {
    return "{\"group\": " + json_escape(f.group) + ", \"layer\": " + std::to_string(f.layer) +
           ", \"expert\": " + std::to_string(f.expert) + ", \"rank\": " + std::to_string(f.rank) +
           ", \"projection\": " + std::to_string(f.projection) + ", \"stage\": " + json_escape(f.stage) +
           ", \"index\": " + std::to_string(f.index) + ", \"expected_bits\": " + json_escape(hex8_str(f.expected_bits)) +
           ", \"actual_bits\": " + json_escape(hex8_str(f.actual_bits)) + ", \"message\": " + json_escape(f.message) + "}";
}

void write_expert_run_json(std::ostringstream &os, const SingleExpertRunResult &r, const std::string &indent) {
    os << "{\n";
    os << indent << "  \"group\": " << json_escape(r.group) << ",\n";
    os << indent << "  \"layer\": " << r.layer << ",\n";
    os << indent << "  \"expert\": " << r.expert << ",\n";
    os << indent << "  \"has_global_exc\": " << (r.has_global_exc ? "true" : "false") << ",\n";
    os << indent << "  \"ran_phase0_controls\": " << (r.ran_phase0_controls ? "true" : "false") << ",\n";
    os << indent << "  \"passed\": " << (r.passed ? "true" : "false") << ",\n";
    os << indent << "  \"standalone_gate_up\": "; write_projection_json(os, r.standalone_gate_up, indent + "  "); os << ",\n";
    os << indent << "  \"standalone_down\": "; write_projection_json(os, r.standalone_down, indent + "  "); os << ",\n";
    os << indent << "  \"chained_gate_sample_f32_bits\": "; write_u32_hex_array(os, r.chained_gate_sample_f32_bits); os << ",\n";
    os << indent << "  \"chained_gate_sample_bf16\": "; write_u16_hex_array(os, r.chained_gate_sample_bf16); os << ",\n";
    os << indent << "  \"chained_up_sample_f32_bits\": "; write_u32_hex_array(os, r.chained_up_sample_f32_bits); os << ",\n";
    os << indent << "  \"chained_up_sample_bf16\": "; write_u16_hex_array(os, r.chained_up_sample_bf16); os << ",\n";
    os << indent << "  \"chained_swiglu\": {\n";
    os << indent << "    \"inter\": " << r.chained_swiglu.inter << ",\n";
    os << indent << "    \"silu_max_ulp_vs_host\": " << r.chained_swiglu.silu_max_ulp_vs_host << ",\n";
    const bool sw_glob = r.chained_swiglu.ran_global_exc;
    os << indent << "    \"silu_max_abs_err_vs_fp64\": " << json_f64_sci(r.chained_swiglu.silu_max_abs_err_vs_fp64) << ",\n";
    os << indent << "    \"mid_f32_diffs_vs_host\": " << r.chained_swiglu.mid_f32_diffs_vs_host << ",\n";
    os << indent << "    \"mid_bf16_diffs_vs_host\": " << r.chained_swiglu.mid_bf16_diffs_vs_host << ",\n";
    os << indent << "    \"mid_f32_diffs_f11_vs_bf16\": " << r.chained_swiglu.mid_f32_diffs_f11_vs_bf16 << ",\n";
    os << indent << "    \"mid_bf16_diffs_f11_vs_bf16\": " << r.chained_swiglu.mid_bf16_diffs_f11_vs_bf16 << ",\n";
    os << indent << "    \"silu_f32_diffs_f11_vs_bf16\": " << r.chained_swiglu.silu_f32_diffs_f11_vs_bf16 << ",\n";
    os << indent << "    \"ran_global_exc\": " << (sw_glob ? "true" : "false") << ",\n";
    os << indent << "    \"mid_f32_diffs_f11_global_vs_bf16\": " << json_count(sw_glob, r.chained_swiglu.mid_f32_diffs_f11_global_vs_bf16) << ",\n";
    os << indent << "    \"mid_bf16_diffs_f11_global_vs_bf16\": " << json_count(sw_glob, r.chained_swiglu.mid_bf16_diffs_f11_global_vs_bf16) << ",\n";
    os << indent << "    \"silu_f32_diffs_f11_global_vs_bf16\": " << json_count(sw_glob, r.chained_swiglu.silu_f32_diffs_f11_global_vs_bf16) << ",\n";
    os << indent << "    \"nonfinite_count\": " << r.chained_swiglu.nonfinite_count << ",\n";
    os << indent << "    \"sample_silu_f32_bits\": "; write_u32_hex_array(os, r.chained_swiglu.sample_silu_f32_bits); os << ",\n";
    os << indent << "    \"sample_mid_f32_bits\": "; write_u32_hex_array(os, r.chained_swiglu.sample_mid_f32_bits); os << ",\n";
    os << indent << "    \"sample_mid_bf16_words\": "; write_u16_hex_array(os, r.chained_swiglu.sample_mid_bf16_words); os << "\n";
    os << indent << "  },\n";
    os << indent << "  \"chained_down\": "; write_projection_json(os, r.chained_down, indent + "  "); os << ",\n";
    os << indent << "  \"failures\": [";
    for (size_t i = 0; i < r.failures.size(); ++i) {
        const auto &f = r.failures[i];
        if (i == 0) os << "\n";
        os << indent << "    " << failure_json(f);
        if (i + 1 < r.failures.size()) os << ",";
        os << "\n";
        if (i + 1 == r.failures.size()) os << indent << "  ";
    }
    os << "]\n" << indent << "}";
}

// One line per projection: the control kernel's reported path next to the prediction, and the
// totals over the other kernel variants.
void print_variant_summary(const char *label, const ProjectionParityTrace &t) {
    uint64_t diffs = 0, path_mismatches = 0;
    for (const auto &v : t.variants) {
        diffs += v.bounded_f32_diffs + v.bounded_bf16_diffs + v.global_f32_diffs + v.global_bf16_diffs;
        path_mismatches += v.bounded_path.mismatches + v.global_path.mismatches;
    }
    printf("    %s paths: control direct gpu/predicted bounded=%u/%u global=%u/%u max_words=%u; "
           "%zu variants: output diffs=%llu path mismatches=%llu\n",
           label, t.control_bounded_path.gpu_direct, t.control_bounded_path.predicted_direct,
           t.control_global_path.gpu_direct, t.control_global_path.predicted_direct,
           t.control_bounded_path.max_words, t.variants.size(),
           (unsigned long long)diffs, (unsigned long long)path_mismatches);
}

void print_trace_summary(const SingleExpertRunResult &r) {
    printf("--- Trace: %s L%u E%u (passed=%s, global_exc=%s, phase0=%s) ---\n",
           r.group.c_str(), r.layer, r.expert,
           r.passed ? "true" : "false",
           r.has_global_exc ? "true" : "false",
           r.ran_phase0_controls ? "true" : "false");
    printf("  gate_up [%dx%d] exc=[%llu, +%llu) fallback_sg=%u/%u fp64_l2=%.3e\n",
           r.standalone_gate_up.rows, r.standalone_gate_up.k,
           (unsigned long long)r.standalone_gate_up.exception_base,
           (unsigned long long)r.standalone_gate_up.exception_length,
           r.standalone_gate_up.fallback_groups, r.standalone_gate_up.total_groups,
           r.standalone_gate_up.fp64_diag.l2_rel_err);
    print_variant_summary("gate_up", r.standalone_gate_up);
    printf("    gate[0..3] f32_bits=[0x%08x, 0x%08x, 0x%08x, 0x%08x] bf16=[0x%04x, 0x%04x, 0x%04x, 0x%04x]\n",
           r.chained_gate_sample_f32_bits[0], r.chained_gate_sample_f32_bits[1],
           r.chained_gate_sample_f32_bits[2], r.chained_gate_sample_f32_bits[3],
           r.chained_gate_sample_bf16[0], r.chained_gate_sample_bf16[1],
           r.chained_gate_sample_bf16[2], r.chained_gate_sample_bf16[3]);
    printf("    up  [0..3] f32_bits=[0x%08x, 0x%08x, 0x%08x, 0x%08x] bf16=[0x%04x, 0x%04x, 0x%04x, 0x%04x]\n",
           r.chained_up_sample_f32_bits[0], r.chained_up_sample_f32_bits[1],
           r.chained_up_sample_f32_bits[2], r.chained_up_sample_f32_bits[3],
           r.chained_up_sample_bf16[0], r.chained_up_sample_bf16[1],
           r.chained_up_sample_bf16[2], r.chained_up_sample_bf16[3]);
    printf("  swiglu  [inter=%d] silu_max_ulp=%u silu_fp64_err=%.3e mid_diffs(host=%llu/%llu f11=%llu/%llu)\n",
           r.chained_swiglu.inter, r.chained_swiglu.silu_max_ulp_vs_host,
           r.chained_swiglu.silu_max_abs_err_vs_fp64,
           (unsigned long long)r.chained_swiglu.mid_f32_diffs_vs_host,
           (unsigned long long)r.chained_swiglu.mid_bf16_diffs_vs_host,
           (unsigned long long)r.chained_swiglu.mid_f32_diffs_f11_vs_bf16,
           (unsigned long long)r.chained_swiglu.mid_bf16_diffs_f11_vs_bf16);
    printf("    f11 f32 diffs vs bf16 path: silu_bounded=%llu mid_global=%llu silu_global=%llu\n",
           (unsigned long long)r.chained_swiglu.silu_f32_diffs_f11_vs_bf16,
           (unsigned long long)r.chained_swiglu.mid_f32_diffs_f11_global_vs_bf16,
           (unsigned long long)r.chained_swiglu.silu_f32_diffs_f11_global_vs_bf16);
    printf("    silu[0..3] f32_bits=[0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
           r.chained_swiglu.sample_silu_f32_bits[0], r.chained_swiglu.sample_silu_f32_bits[1],
           r.chained_swiglu.sample_silu_f32_bits[2], r.chained_swiglu.sample_silu_f32_bits[3]);
    printf("    mid [0..3] f32_bits=[0x%08x, 0x%08x, 0x%08x, 0x%08x] bf16=[0x%04x, 0x%04x, 0x%04x, 0x%04x]\n",
           r.chained_swiglu.sample_mid_f32_bits[0], r.chained_swiglu.sample_mid_f32_bits[1],
           r.chained_swiglu.sample_mid_f32_bits[2], r.chained_swiglu.sample_mid_f32_bits[3],
           r.chained_swiglu.sample_mid_bf16_words[0], r.chained_swiglu.sample_mid_bf16_words[1],
           r.chained_swiglu.sample_mid_bf16_words[2], r.chained_swiglu.sample_mid_bf16_words[3]);
    printf("  down_indep [%dx%d] exc=[%llu, +%llu) fallback_sg=%u/%u fp64_l2=%.3e\n",
           r.standalone_down.rows, r.standalone_down.k,
           (unsigned long long)r.standalone_down.exception_base,
           (unsigned long long)r.standalone_down.exception_length,
           r.standalone_down.fallback_groups, r.standalone_down.total_groups,
           r.standalone_down.fp64_diag.l2_rel_err);
    print_variant_summary("down_indep", r.standalone_down);
    print_variant_summary("down_chain", r.chained_down);
    printf("  down_chain [%dx%d] fp64_l2=%.3e out[0..3] f32_bits=[0x%08x, 0x%08x, 0x%08x, 0x%08x] bf16=[0x%04x, 0x%04x, 0x%04x, 0x%04x]\n",
           r.chained_down.rows, r.chained_down.k, r.chained_down.fp64_diag.l2_rel_err,
           r.chained_down.sample_f32_bits[0], r.chained_down.sample_f32_bits[1],
           r.chained_down.sample_f32_bits[2], r.chained_down.sample_f32_bits[3],
           r.chained_down.sample_bf16_words[0], r.chained_down.sample_bf16_words[1],
           r.chained_down.sample_bf16_words[2], r.chained_down.sample_bf16_words[3]);
}

// What ran where: the checkpoint revision, the kernels, the device and the compiler settings.
void write_environment_json(std::ostringstream &js, const ExpectedSpec &spec, const WeightStore &store, const Dispatcher &disp) {
    const auto &caps = disp.device_caps();
    const auto &settings = disp.compiler_settings();
    const auto &cat = store.catalog();
    js << "  \"expected_revision\": " << json_escape(spec.expected_revision) << ",\n";
    js << "  \"expert_tag\": " << json_escape(cat.expert_store.tag) << ",\n";
    js << "  \"resident_tag\": " << json_escape(cat.resident_store.tag) << ",\n";
    js << "  \"kernel_sha256\": " << json_escape(settings.kernel_sha256) << ",\n";
    js << "  \"phase0_kernel_sha256\": " << json_escape(settings.phase0_kernel_sha256) << ",\n";
    js << "  \"device\": {\n";
    js << "    \"name\": " << json_escape(caps.name) << ",\n";
    js << "    \"thread_execution_width\": " << caps.thread_execution_width << ",\n";
    js << "    \"max_total_threads_per_threadgroup\": " << caps.max_total_threads_per_threadgroup << ",\n";
    js << "    \"max_threadgroup_memory_bytes\": " << caps.max_threadgroup_memory_bytes << ",\n";
    js << "    \"max_buffer_length_bytes\": " << caps.max_buffer_length_bytes << ",\n";
    js << "    \"has_unified_memory\": " << (caps.has_unified_memory ? "true" : "false") << "\n";
    js << "  },\n";
    js << "  \"compiler_settings\": {\n";
    js << "    \"language_version\": " << json_escape(settings.language_version) << ",\n";
    js << "    \"math_mode\": " << json_escape(settings.math_mode) << ",\n";
    js << "    \"math_floating_point_functions\": " << json_escape(settings.math_floating_point_functions) << ",\n";
    js << "    \"fast_math_enabled\": " << (settings.fast_math_enabled ? "true" : "false") << "\n";
    js << "  },\n";
}

std::string routes_text(const fixtures::RealSublayerResult &sub) {
    std::string routes;
    for (uint32_t t = 0; t < 8; ++t) routes += (t ? " " : "") + std::to_string(sub.expert_ids[t]);
    return routes;
}

// A difference of a sublayer comparison as one line, with the expert where the stage has ranks.
std::string difference_line(const fixtures::ImageDifference &d) {
    if (!d.found) return "no difference";
    return d.ranked ? d.text + " (expert " + std::to_string(d.expert) + ")" : d.text;
}

void print_sublayer_summary(const fixtures::RealSublayerResult &sub, const std::string &label) {
    printf("--- Sublayer: %s (passed=%s) routes [%s] gate=0x%04x ---\n", label.c_str(), sub.passed ? "true" : "false",
           routes_text(sub).c_str(), sub.gate_bf16);
    printf("  exp stages vs host: silu_max_ulp=%u over %llu values, sig_ulp=%u (bound %u), sigmoid rounds %s\n",
           sub.exp_vs_host.silu_max_ulp, (unsigned long long)sub.silu_values, sub.exp_vs_host.sig_ulp,
           sub.exp_vs_host.max_ulp, sub.exp_vs_host.sig_rounds_apart ? "to another BF16 word than the host's" : "as the host's");
    printf("  staged %llu bytes from %llu store bytes in %.3f ms; %u + %u dispatches, %llu scratch bytes\n",
           (unsigned long long)sub.staged_bytes, (unsigned long long)sub.store_bytes_read, sub.stage_seconds * 1e3,
           sub.router_dispatches, sub.sublayer_dispatches, (unsigned long long)sub.scratch_bytes);
    const std::pair<const char *, const fixtures::ImageDifference *> checks[] = {
        {"BF16 vs host reference", &sub.bf16_vs_host},
        {"F11 control kernels vs BF16", &sub.f11_control_vs_bf16},
        {"F11 dec4w_s0 / dec4b_s0 vs BF16", &sub.f11_candidate_vs_bf16},
    };
    for (const auto &c : checks) printf("  %s: %s\n", c.first, difference_line(*c.second).c_str());
}

using FailRun = std::function<int(const char *stage, const std::string &field, const std::string &message, int exit_code)>;

// What a mode needs from the setup main() shares between the modes.
struct ModeRun {
    const RunHeader &header;
    const std::string &json_path;
    const std::string &runs_dir;
    const std::string &report_name;
    const FailRun &fail_run;
    const Dispatcher &disp;
    const WeightStore &store;
    const DeviceBuffer &global_exc;  // the whole exc.bin and f11::kSlack zero bytes
    const ExpectedSpec &spec;
    uint64_t seed;
};

double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

std::string json_fixed3(double v) {
    char buf[40];
    snprintf(buf, sizeof buf, "%.3f", v);
    return buf;
}

std::string json_ms(double seconds) {
    return json_fixed3(seconds * 1e3);
}

std::string cost_json(const fixtures::CostStat &c) {
    return "{\"mean\": " + json_ms(c.mean()) + ", \"max\": " + json_ms(c.max) + "}";
}

std::string hex16_str(uint64_t v) {
    char buf[24];
    snprintf(buf, sizeof buf, "0x%016llx", (unsigned long long)v);
    return buf;
}

// The first difference of a sublayer comparison as fields, null when there is none. A field
// the difference does not have is null: a rank outside the per-rank stages, a value when the
// runs could not be compared at all.
std::string difference_json(const fixtures::ImageDifference &d) {
    if (!d.found) return "null";
    const std::string none = "null";
    return "{\"stage\": " + json_escape(d.stage) + ", \"rank\": " + (d.ranked ? std::to_string(d.rank) : none) +
           ", \"expert\": " + (d.ranked ? std::to_string(d.expert) : none) +
           ", \"element\": " + (d.located ? std::to_string(d.element) : none) +
           ", \"expected_bits\": " + (d.located ? json_escape(hex8_str(d.expected_bits)) : none) +
           ", \"actual_bits\": " + (d.located ? json_escape(hex8_str(d.actual_bits)) : none) +
           ", \"text\": " + json_escape(d.text) + "}";
}

// Two inputs per smoke layer, as in the full sweep.
constexpr uint32_t kSublayerInputs = 2;
// How many failures of the slots the smoke report lists in full.
constexpr size_t kReportedFailures = 16;

struct SmokeProjection {
    int32_t rows = 0;
    int32_t k = 0;
    uint64_t packed_bytes = 0;
    uint64_t exception_bytes = 0;
};

struct SmokeSlot {
    fixtures::SweepTarget target;
    SmokeProjection projections[2];
    SingleExpertRunResult result;
    fixtures::ParityTally tally;
    double load_seconds = 0.0;
    double parity_seconds = 0.0;
    fixtures::SweepSlotCost sweep;
};

struct SublayerRun {
    uint32_t layer = 0;
    uint32_t input = 0;
    uint64_t input_seed = 0;
    fixtures::RealSublayerResult result;
};

void write_smoke_slot_json(std::ostringstream &js, const SmokeSlot &s) {
    js << "    {\"group\": " << json_escape(expert_group_name(s.target.group)) << ", \"layer\": " << s.target.layer
       << ", \"expert\": " << s.target.expert << ", \"passed\": " << (s.result.passed ? "true" : "false") << ",\n";
    js << "     \"projections\": [";
    for (uint32_t p = 0; p < 2; ++p) {
        const SmokeProjection &proj = s.projections[p];
        const ProjectionParityTrace &trace = p == 0 ? s.result.standalone_gate_up : s.result.standalone_down;
        js << (p ? ",\n                     " : "") << "{\"projection\": " << p << ", \"rows\": " << proj.rows << ", \"k\": " << proj.k
           << ", \"packed_bytes\": " << proj.packed_bytes << ", \"exception_bytes\": " << proj.exception_bytes
           << ", \"exception_rate\": " << json_f64_sci(fixtures::exception_rate(proj.exception_bytes, proj.rows, proj.k))
           << ", \"fallback_groups\": " << trace.fallback_groups << ", \"total_groups\": " << trace.total_groups << "}";
    }
    js << "],\n";
    js << "     \"comparisons\": " << s.tally.comparisons << ", \"comparisons_differing\": " << s.tally.differing
       << ", \"path_checks\": " << s.tally.path_checks << ", \"path_mismatches\": " << s.tally.path_mismatches
       << ", \"silu_max_ulp_vs_host\": " << s.result.chained_swiglu.silu_max_ulp_vs_host
       << ", \"failures\": " << s.result.failures.size() << ",\n";
    js << "     \"ms\": {\"load\": " << json_ms(s.load_seconds) << ", \"parity\": " << json_ms(s.parity_seconds)
       << ", \"host_reference\": " << json_ms(s.sweep.host_seconds) << ", \"sweep_device\": " << json_ms(s.sweep.device_seconds)
       << "}}";
}

void write_sublayer_json(std::ostringstream &js, const SublayerRun &s) {
    const fixtures::RealSublayerResult &r = s.result;
    const bool host = r.ran_host_reference;
    js << "    {\"group\": \"main\", \"layer\": " << s.layer << ", \"input\": " << s.input << ", \"input_seed\": "
       << json_escape(hex16_str(s.input_seed)) << ", \"passed\": " << (r.passed ? "true" : "false") << ",\n";
    js << "     \"routes_recomputed\": true, \"host_reference\": " << (host ? "true" : "false")
       << ", \"routes_match_host\": " << (host ? (r.routes_match_host ? "true" : "false") : "null") << ",\n";
    js << "     \"expert_ids\": [";
    for (uint32_t t = 0; t < 8; ++t) js << (t ? ", " : "") << r.expert_ids[t];
    js << "],\n";
    js << "     \"weight_f32_bits\": ";
    write_u32_hex_array(js, std::vector<uint32_t>(r.weight_bits, r.weight_bits + 8));
    js << ",\n";
    js << "     \"gate_bf16\": " << json_escape(hex4_str(r.gate_bf16)) << ", \"sig_f32_bits\": " << json_escape(hex8_str(r.sig_f32_bits))
       << ", \"sig_ulp_vs_host\": " << json_count(host, r.exp_vs_host.sig_ulp) << ", \"sig_rounds_apart_from_host\": "
       << (host ? (r.exp_vs_host.sig_rounds_apart ? "true" : "false") : "null") << ",\n";
    js << "     \"silu_max_ulp_vs_host\": " << json_count(host, r.exp_vs_host.silu_max_ulp) << ", \"silu_values\": "
       << json_count(host, r.silu_values) << ", \"exp_max_ulp_allowed\": " << r.exp_vs_host.max_ulp
       << ", \"nonfinite_outputs\": " << r.nonfinite_outputs << ",\n";
    js << "     \"routed_packed_bytes\": " << r.packed_bytes << ", \"routed_exception_bytes\": " << r.exception_bytes
       << ", \"staged_bytes\": " << r.staged_bytes << ", \"scratch_bytes\": " << r.scratch_bytes << ",\n";
    js << "     \"first_difference\": {\"bf16_vs_host\": " << (host ? difference_json(r.bf16_vs_host) : "null")
       << ", \"f11_control_vs_bf16\": " << difference_json(r.f11_control_vs_bf16) << ", \"f11_candidate_vs_bf16\": "
       << difference_json(r.f11_candidate_vs_bf16) << "},\n";
    js << "     \"sample_out_bf16\": ";
    write_u16_hex_array(js, r.sample_out_bf16);
    js << ",\n";
    js << "     \"ms\": {\"stage\": " << json_ms(r.stage_seconds) << ", \"load\": " << json_ms(r.load_seconds)
       << ", \"device\": " << json_ms(r.device_seconds) << ", \"host_reference\": " << json_ms(r.host_seconds) << "}}";
}

// The smoke run of the pinned checkpoint: the twelve smoke slots through every F11 kernel
// variant, both exception bindings and the Phase 0 controls, then two sublayers of each smoke
// layer with routes computed from the layer's own router, compared with the host reference.
// It also measures, slot by slot, what the full sweep will cost.
int run_smoke(const ModeRun &run) {
    namespace fx = fixtures;
    const auto &es = run.store.catalog().expert_store;

    // The smoke set and the costs measured here are those of the pinned checkpoint. A store with
    // other totals is refused before a slot is loaded.
    const fx::CoverageExpectation pinned = fx::qwen4_pinned_coverage();
    const std::string not_pinned = fx::coverage_difference(pinned, fx::coverage_of_catalog(es));
    if (!not_pinned.empty()) {
        return run.fail_run("coverage", "expert_store", "the store is not the pinned checkpoint: " + not_pinned, 1);
    }
    fx::SmokeSelection selection;
    std::string why;
    if (!fx::select_smoke_targets(es, selection, why)) return run.fail_run("smoke_targets", "expert_store", why, 1);
    if (!fx::check_qwen4_smoke_selection(selection, why)) return run.fail_run("smoke_selection", "expert_store", why, 1);

    // One FFN input and one independent down input for the run, as in the sample mode.
    const auto x_ffn = make_dense_bf16_vec(kQwen4HiddenSize, run.seed + 101ull, 1.0f);
    const auto x_down_indep = make_dense_bf16_vec(kQwen4MoeInter, run.seed + 202ull, 1.0f);

    ComputeError cerr;
    fx::SweepBuffers sweep_buffers;
    if (!fx::alloc_sweep_buffers(run.disp, sweep_buffers, cerr)) {
        return run.fail_run("alloc_sweep_buffers", cerr.field, "allocating the sweep buffers failed: " + cerr.format(), 1);
    }

    const fx::ParityTally complete = fx::complete_parity_tally();
    std::vector<SmokeSlot> slots(selection.targets.size());
    fx::ParityTally total;
    fx::CostStat load_cost, parity_cost, host_cost, device_cost;
    uint64_t packed_bytes = 0, exception_bytes = 0;
    size_t slots_failed = 0;
    uint32_t sweep_dispatches = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        SmokeSlot &s = slots[i];
        s.target = selection.targets[i];
        const std::string name = fx::target_name(s.target);

        ValidatedExpertSlot slot;
        auto started = std::chrono::steady_clock::now();
        if (!load_and_validate_expert_slot(run.store, s.target.group, s.target.layer, s.target.expert, kQwen4SlotBytes,
                                           /*require_finite_weights=*/true, slot, cerr)) {
            return run.fail_run("load_expert_slot", cerr.field, "load_and_validate_expert_slot (" + name + "): " + cerr.format(), 1);
        }
        s.load_seconds = seconds_since(started);
        if (slot.desc.projections.size() != 2) {
            return run.fail_run("slot", "projections", name + " is not a gate/up and a down projection", 1);
        }
        for (uint32_t p = 0; p < 2; ++p) {
            const auto &d = slot.desc.projections[p];
            s.projections[p] = SmokeProjection{d.rows, d.k, d.packed_bytes, d.exception_range.length};
        }
        packed_bytes += slot.desc.slot_range.length;
        exception_bytes += slot.desc.combined_exception_range.length;

        started = std::chrono::steady_clock::now();
        if (!run_single_expert_parity(run.disp, slot, &run.global_exc, x_ffn, x_down_indep, /*run_phase0_controls=*/true,
                                      /*require_finite_outputs=*/true, s.result, cerr)) {
            return run.fail_run("single_expert_parity", cerr.field, "run_single_expert_parity (" + name + "): " + cerr.format(), 1);
        }
        s.parity_seconds = seconds_since(started);
        s.tally = fx::tally_parity(s.result);
        // A comparison that did not run cannot have found a difference, so a short count is
        // not a pass.
        if (s.tally.comparisons != complete.comparisons || s.tally.path_checks != complete.path_checks) {
            return run.fail_run("smoke_parity_coverage", "",
                                name + ": " + std::to_string(s.tally.comparisons) + " of " + std::to_string(complete.comparisons) +
                                    " comparisons and " + std::to_string(s.tally.path_checks) + " of " +
                                    std::to_string(complete.path_checks) + " path checks ran",
                                1);
        }
        if (!fx::time_sweep_slot(run.disp, slot, run.global_exc, x_ffn, x_down_indep, sweep_buffers, s.sweep, cerr)) {
            return run.fail_run("sweep_unit", cerr.field, "time_sweep_slot (" + name + "): " + cerr.format(), 1);
        }

        total.comparisons += s.tally.comparisons;
        total.differing += s.tally.differing;
        total.path_checks += s.tally.path_checks;
        total.path_mismatches += s.tally.path_mismatches;
        load_cost.add(s.load_seconds);
        parity_cost.add(s.parity_seconds);
        host_cost.add(s.sweep.host_seconds);
        device_cost.add(s.sweep.device_seconds);
        sweep_dispatches = s.sweep.dispatches;
        printf("%s: %s, %llu comparisons (%llu differing), %llu path checks (%llu mismatches), exception rate %.3f%% / %.3f%%; "
               "load %.1f ms, parity %.1f ms, host reference %.2f ms, sweep unit %.2f ms\n",
               name.c_str(), s.result.passed ? "passed" : "FAILED", (unsigned long long)s.tally.comparisons,
               (unsigned long long)s.tally.differing, (unsigned long long)s.tally.path_checks,
               (unsigned long long)s.tally.path_mismatches,
               100.0 * fx::exception_rate(s.projections[0].exception_bytes, s.projections[0].rows, s.projections[0].k),
               100.0 * fx::exception_rate(s.projections[1].exception_bytes, s.projections[1].rows, s.projections[1].k),
               s.load_seconds * 1e3, s.parity_seconds * 1e3, s.sweep.host_seconds * 1e3, s.sweep.device_seconds * 1e3);
        if (!s.result.passed) {
            ++slots_failed;
            print_trace_summary(s.result);
            for (const auto &f : s.result.failures) {
                fprintf(stderr, "  FAIL %s projection %u stage %s index %llu: expected 0x%08x, actual 0x%08x (%s)\n", name.c_str(),
                        f.projection, f.stage.c_str(), (unsigned long long)f.index, f.expected_bits, f.actual_bits,
                        f.message.c_str());
            }
        }
    }

    std::vector<SublayerRun> sublayers;
    size_t sublayers_failed = 0;
    for (const uint32_t layer : fx::kSmokeMainLayers) {
        for (uint32_t n = 0; n < kSublayerInputs; ++n) {
            SublayerRun s;
            s.layer = layer;
            s.input = n;
            s.input_seed = fx::sublayer_input_seed(run.seed, layer, n);
            const std::string label = "main L" + std::to_string(layer) + " input " + std::to_string(n);
            const auto x = make_dense_bf16_vec(kQwen4HiddenSize, s.input_seed, 1.0f);
            if (!fx::run_real_sublayer(run.disp, run.store, layer, run.global_exc, x, fx::RealSublayerOptions{}, s.result, cerr)) {
                return run.fail_run("sublayer", cerr.field, "run_real_sublayer (" + label + "): " + cerr.format(), 1);
            }
            print_sublayer_summary(s.result, label);
            if (!s.result.passed) ++sublayers_failed;
            sublayers.push_back(std::move(s));
        }
    }
    const bool all_passed = slots_failed == 0 && sublayers_failed == 0;

    // What the measured costs say about the full sweep: whether the host reference fits on
    // every slot, and how long the projection walk will take.
    uint64_t full_slots = 0;
    for (const auto &g : pinned.groups) full_slots += static_cast<uint64_t>(g.layers) * pinned.experts;
    const uint32_t host_stride = fx::sweep_host_reference_stride(host_cost);
    const double full_seconds =
        static_cast<double>(full_slots) * (load_cost.mean() + device_cost.mean() + host_cost.mean() / host_stride);
    const size_t f11_variants = (sizeof kF11DecodeKinds / sizeof kF11DecodeKinds[0]) *
                                (sizeof kF11StageWordChoices / sizeof kF11StageWordChoices[0]);
    printf("cost per slot over %u slots: load %.1f ms, host reference %.2f ms, sweep unit %.2f ms (%u dispatches); "
           "the full sweep of %llu slots takes the host reference on every %s and about %.0f s\n",
           load_cost.n, load_cost.mean() * 1e3, host_cost.mean() * 1e3, device_cost.mean() * 1e3, sweep_dispatches,
           (unsigned long long)full_slots, host_stride == 1 ? "slot" : "16th slot", full_seconds);

    std::ostringstream js;
    js << header_json(run.header, all_passed);
    js << "  \"error\": null,\n";
    write_environment_json(js, run.spec, run.store, run.disp);
    js << "  \"coverage\": {\n";
    js << "    \"slots\": " << slots.size() << ",\n";
    js << "    \"projections\": " << slots.size() * 2 << ",\n";
    js << "    \"packed_bytes\": " << packed_bytes << ",\n";
    js << "    \"exception_bytes\": " << exception_bytes << ",\n";
    js << "    \"global_exc_bin_bytes\": " << es.esc_total << ",\n";
    js << "    \"f11_variants\": " << f11_variants << ",\n";
    js << "    \"comparisons\": " << total.comparisons << ",\n";
    js << "    \"comparisons_differing\": " << total.differing << ",\n";
    js << "    \"path_checks\": " << total.path_checks << ",\n";
    js << "    \"path_mismatches\": " << total.path_mismatches << ",\n";
    js << "    \"slots_failed\": " << slots_failed << ",\n";
    js << "    \"sublayers\": " << sublayers.size() << ",\n";
    js << "    \"sublayers_failed\": " << sublayers_failed << "\n";
    js << "  },\n";
    js << "  \"smoke_selection\": {\n";
    js << "    \"matches_planning_scan\": true,\n";
    js << "    \"highest_rate\": [\n";
    for (size_t i = 0; i < selection.highest_rate.size(); ++i) {
        const fx::HighestRateSlot &h = selection.highest_rate[i];
        js << "      {\"projection\": " << h.projection << ", \"rows\": " << h.rows << ", \"k\": " << h.k << ", \"group\": "
           << json_escape(expert_group_name(h.target.group)) << ", \"layer\": " << h.target.layer << ", \"expert\": "
           << h.target.expert << ", \"exceptions\": " << h.exceptions << ", \"exception_rate\": "
           << json_f64_sci(fx::exception_rate(h.exceptions, h.rows, h.k)) << "}" << (i + 1 < selection.highest_rate.size() ? "," : "")
           << "\n";
    }
    js << "    ]\n";
    js << "  },\n";
    js << "  \"cost_per_slot_ms\": {\n";
    js << "    \"note\": \"sizes the full sweep; not a benchmark\",\n";
    js << "    \"slots\": " << load_cost.n << ",\n";
    js << "    \"load\": " << cost_json(load_cost) << ",\n";
    js << "    \"host_reference\": " << cost_json(host_cost) << ",\n";
    js << "    \"sweep_device\": " << cost_json(device_cost) << ",\n";
    js << "    \"parity\": " << cost_json(parity_cost) << ",\n";
    js << "    \"sweep_dispatches\": " << sweep_dispatches << ",\n";
    js << "    \"sweep_buffer_bytes\": " << sweep_buffers.allocated_bytes << ",\n";
    js << "    \"sweep_kernels\": {\"control\": " << json_escape(f11_gemv_variant_name(fx::sweep_path_variant(fx::SweepPath::kControl, 0)))
       << ", \"candidate_gate_up\": " << json_escape(f11_gemv_variant_name(fx::sweep_path_variant(fx::SweepPath::kCandidate, 0)))
       << ", \"candidate_down\": " << json_escape(f11_gemv_variant_name(fx::sweep_path_variant(fx::SweepPath::kCandidate, 1)))
       << "},\n";
    js << "    \"host_reference_budget_ms\": " << json_fixed3(fx::kSweepHostReferenceBudgetMs) << ",\n";
    js << "    \"full_sweep_host_reference_stride\": " << host_stride << ",\n";
    js << "    \"full_sweep_slots\": " << full_slots << ",\n";
    js << "    \"full_sweep_projected_seconds\": " << json_fixed3(full_seconds) << "\n";
    js << "  },\n";
    js << "  \"slots\": [\n";
    for (size_t i = 0; i < slots.size(); ++i) {
        write_smoke_slot_json(js, slots[i]);
        js << (i + 1 < slots.size() ? "," : "") << "\n";
    }
    js << "  ],\n";
    js << "  \"sublayers\": [\n";
    for (size_t i = 0; i < sublayers.size(); ++i) {
        write_sublayer_json(js, sublayers[i]);
        js << (i + 1 < sublayers.size() ? "," : "") << "\n";
    }
    js << "  ],\n";
    js << "  \"slot_failures\": [";
    size_t listed = 0;
    for (const SmokeSlot &s : slots) {
        for (const auto &f : s.result.failures) {
            if (listed == kReportedFailures) break;
            js << (listed ? ",\n" : "\n") << "    " << failure_json(f);
            ++listed;
        }
    }
    js << (listed ? "\n  " : "") << "]\n";
    js << "}\n";

    if (!write_run_reports(run.json_path, run.runs_dir, run.header.run_id, run.report_name, js.str())) return 1;

    if (all_passed) {
        printf("test_real [smoke]: PASS (%zu slots, %zu projections, %zu F11 kernel variants: %llu comparisons and %llu path "
               "checks without a difference; %zu sublayers of %zu main layers with recomputed routes: BF16 equals the "
               "anchored host reference and F11 equals BF16 at every stage)\n",
               slots.size(), slots.size() * 2, f11_variants, (unsigned long long)total.comparisons,
               (unsigned long long)total.path_checks, sublayers.size(), sublayers.size() / kSublayerInputs);
        return 0;
    }
    fprintf(stderr, "test_real [smoke]: FAILED (%zu of %zu slots, %zu of %zu sublayers)\n", slots_failed, slots.size(),
            sublayers_failed, sublayers.size());
    return 1;
}

struct FullRun {
    fixtures::CoverageSummary coverage;
    std::string coverage_error;
    fixtures::FullFailures failures;
    std::vector<fixtures::FullLayer> layers;
    std::vector<SublayerRun> sublayers;
    fixtures::CostStat load, host, device;
    uint64_t buffer_bytes = 0;
    uint64_t dispatches = 0;
};

void write_sweep_totals(std::ostringstream &js, const fixtures::SweepTotals &t) {
    js << "\"slots\": " << t.slots << ", \"projections\": " << t.host_comparisons
       << ", \"output_comparisons\": " << t.output_comparisons
       << ", \"packed_bytes\": " << t.packed_bytes << ", \"exception_bytes\": " << t.exception_bytes
       << ", \"highest_exception_rate\": [" << json_f64_sci(t.highest_rate[0]) << ", " << json_f64_sci(t.highest_rate[1])
       << "], \"f32_diffs\": " << t.f32_diffs << ", \"bf16_diffs\": " << t.bf16_diffs << ", \"nonfinite\": " << t.nonfinite
       << ", \"path_words\": [";
    for (size_t i = 0; i < fixtures::kSweepPaths; ++i) {
        const auto path = static_cast<fixtures::SweepPath>(i);
        for (int p = 0; p < 2; ++p) {
            const auto &v = t.paths[i][p];
            js << (i || p ? ", " : "") << "{\"path\": " << json_escape(fixtures::sweep_path_name(path))
               << ", \"projection\": " << p << ", \"variant\": " << json_escape(f11_gemv_variant_name(fixtures::sweep_path_variant(path, p)))
               << ", \"checks\": " << v.checks << ", \"groups\": " << v.groups << ", \"max_words\": " << v.max_words
               << ", \"exception_words\": " << v.exception_words
               << ", \"predicted_direct\": " << v.predicted_direct << ", \"gpu_direct\": " << v.gpu_direct
               << ", \"mismatches\": " << v.mismatches << "}";
        }
    }
    js << "]";
}

void write_full_results(std::ostringstream &js, const FullRun &r, bool closed) {
    namespace fx = fixtures;
    fx::SweepTotals totals;
    uint64_t unique_slots = 0, sublayer_layers = 0, failed = 0;
    uint32_t silu_max = 0, sig_max = 0, rounds_apart = 0;
    for (const auto &s : r.sublayers) {
        silu_max = std::max(silu_max, s.result.exp_vs_host.silu_max_ulp);
        sig_max = std::max(sig_max, s.result.exp_vs_host.sig_ulp);
        rounds_apart += s.result.exp_vs_host.sig_rounds_apart;
    }
    std::set<uint32_t> ids;
    for (const auto &row : r.layers) {
        totals.add(row.projections);
        unique_slots += row.experts.size();
        ids.insert(row.experts.begin(), row.experts.end());
        sublayer_layers += !row.inputs.empty();
        failed += row.failed;
    }
    js << "  \"gate_closed\": " << (closed ? "true" : "false") << ",\n"
       << "  \"coverage\": {\"closed\": " << (r.coverage.closed ? "true" : "false")
       << ", \"error\": " << (r.coverage_error.empty() ? "null" : json_escape(r.coverage_error)) << ",\n";
    for (size_t i = 0; i < fx::kSweepPaths; ++i) {
        const auto &s = r.coverage.paths[i];
        js << "    " << json_escape(fx::sweep_path_name(static_cast<fx::SweepPath>(i)))
           << ": {\"main_comparisons\": " << s.main_comparisons << ", \"mtp_comparisons\": " << s.mtp_comparisons
           << ", \"repeated\": " << s.repeated << ", \"unexpected\": " << s.unexpected
           << ", \"packed_bytes\": " << s.packed_bytes << ", \"exception_bytes\": " << s.exception_bytes << "},\n";
    }
    js << "    \"host_comparisons\": " << totals.host_comparisons << ", \"dispatches\": " << r.dispatches
       << ", \"sublayer_layers\": " << sublayer_layers << ", \"sublayers\": " << r.sublayers.size()
       << ", \"sublayers_failed\": " << failed << ", \"unique_routed_slots\": " << unique_slots
       << ", \"unique_expert_ids\": " << ids.size()
       << ", \"silu_max_ulp_vs_host\": " << json_count(!r.sublayers.empty(), silu_max)
       << ", \"sig_max_ulp_vs_host\": " << json_count(!r.sublayers.empty(), sig_max)
       << ", \"sig_rounds_apart\": " << json_count(!r.sublayers.empty(), rounds_apart) << ",\n    ";
    write_sweep_totals(js, totals);
    js << "},\n  \"sweep_buffer_bytes\": " << r.buffer_bytes << ",\n  \"cost_per_slot_ms\": ";
    if (!r.load.n) js << "null";
    else js << "{\"load\": " << cost_json(r.load) << ", \"host_reference\": " << cost_json(r.host)
            << ", \"device\": " << cost_json(r.device) << "}";
    js << ",\n  \"layers\": [";
    for (size_t i = 0; i < r.layers.size(); ++i) {
        const auto &row = r.layers[i];
        js << (i ? ",\n" : "\n") << "    {\"group\": " << json_escape(expert_group_name(row.group))
           << ", \"layer\": " << row.layer << ", \"sublayers\": " << row.inputs.size()
           << ", \"sublayers_failed\": " << row.failed << ", \"unique_experts\": " << row.experts.size() << ", ";
        write_sweep_totals(js, row.projections);
        js << "}";
    }
    js << "\n  ],\n  \"sublayers\": [";
    for (size_t i = 0; i < r.sublayers.size(); ++i) {
        js << (i ? ",\n" : "\n");
        write_sublayer_json(js, r.sublayers[i]);
    }
    js << "\n  ],\n  \"failure_count\": " << r.failures.count << ",\n  \"failures\": [";
    for (size_t i = 0; i < r.failures.first.size(); ++i) {
        const auto &f = r.failures.first[i];
        const auto &d = f.difference;
        js << (i ? ",\n" : "\n") << "    {\"group\": " << json_escape(expert_group_name(f.target.group))
           << ", \"layer\": " << f.target.layer << ", \"input\": " << (f.input < 0 ? "null" : std::to_string(f.input))
           << ", \"expert\": " << (f.input < 0 || d.ranked ? std::to_string(f.target.expert) : "null")
           << ", \"rank\": " << (d.ranked ? std::to_string(d.rank) : "null")
           << ", \"projection\": " << (f.projection < 0 ? "null" : std::to_string(f.projection))
           << ", \"comparison\": " << json_escape(f.comparison) << ", \"stage\": " << json_escape(d.stage)
           << ", \"element\": " << (d.located ? std::to_string(d.element) : "null")
           << ", \"expected_bits\": " << (d.located ? json_escape(hex8_str(d.expected_bits)) : "null")
           << ", \"actual_bits\": " << (d.located ? json_escape(hex8_str(d.actual_bits)) : "null")
           << ", \"message\": " << json_escape(d.text) << "}";
    }
    js << "\n  ]\n}\n";
}

int run_full(const ModeRun &run) {
    namespace fx = fixtures;
    const auto &es = run.store.catalog().expert_store;
    const auto want = fx::qwen4_pinned_coverage();
    const auto &part = run.header.part;
    FullRun r;
    for (const auto &layer : es.layers) r.layers.emplace_back(layer.group, layer.group_layer);
    ComputeError err;
    if (part != "sublayers") {
        fx::SweepBuffers buffers;
        if (!fx::alloc_sweep_buffers(run.disp, buffers, err)) {
            return run.fail_run("alloc_sweep_buffers", err.field, err.format(), 1);
        }
        const auto ids = buffers.ids();
        r.buffer_bytes = buffers.allocated_bytes;
        fx::CoverageLedger ledger;
        for (const auto &target : fx::enumerate_sweep_targets(es)) {
            ValidatedExpertSlot slot;
            const auto start = std::chrono::steady_clock::now();
            if (!load_and_validate_expert_slot(run.store, target.group, target.layer, target.expert, kQwen4SlotBytes,
                                               /*require_finite_weights=*/true, slot, err)) {
                return run.fail_run("load_expert_slot", err.field, fx::target_name(target) + ": " + err.format(), 1);
            }
            r.load.add(seconds_since(start));
            const auto row = std::find_if(r.layers.begin(), r.layers.end(), [&](const fx::FullLayer &l) {
                return l.group == target.group && l.layer == target.layer;
            });
            if (row == r.layers.end() || !(target == fx::SweepTarget{slot.desc.group, slot.desc.group_layer, slot.desc.expert})) {
                return run.fail_run("coverage", "slot", "wrong descriptor for " + fx::target_name(target), 1);
            }
            const auto gate = make_dense_bf16_vec(kQwen4HiddenSize, fx::projection_input_seed(run.seed, target, 0), 1.0f);
            const auto down = make_dense_bf16_vec(kQwen4MoeInter, fx::projection_input_seed(run.seed, target, 1), 1.0f);
            fx::SweepSlotCost cost;
            fx::SweepChecks checks{ledger, row->projections, r.failures};
            if (!fx::time_sweep_slot(run.disp, slot, run.global_exc, gate, down, buffers, cost, err, &checks)) {
                return run.fail_run("sweep_unit", err.field, fx::target_name(target) + ": " + err.format(), 1);
            }
            if (buffers.ids() != ids || buffers.device_bytes() != r.buffer_bytes || cost.dispatches != 6) {
                return run.fail_run("sweep_unit", "buffers", fx::target_name(target) + ": buffers changed or dispatch missing", 1);
            }
            r.host.add(cost.host_seconds);
            r.device.add(cost.device_seconds);
            r.dispatches += cost.dispatches;
            if (target.expert + 1 == es.experts) {
                printf("projections %s L%u: %llu slots, %llu failures so far\n", expert_group_name(target.group), target.layer,
                       (unsigned long long)row->projections.slots, (unsigned long long)r.failures.count);
                fflush(stdout);
            }
        }
        if (!ledger.close(want, r.coverage, r.coverage_error)) {
            fprintf(stderr, "FAIL [coverage]: %s\n", r.coverage_error.c_str());
        }
    }
    if (part != "projections") {
        for (auto &row : r.layers) {
            if (row.group != ExpertGroup::kMain) continue;
            for (uint32_t n = 0; n < fx::kFullInputs; ++n) {
                SublayerRun s;
                s.layer = row.layer;
                s.input = n;
                s.input_seed = fx::sublayer_input_seed(run.seed, row.layer, n);
                const auto x = make_dense_bf16_vec(kQwen4HiddenSize, s.input_seed, 1.0f);
                if (!fx::run_real_sublayer(run.disp, run.store, row.layer, run.global_exc, x, fx::RealSublayerOptions{},
                                            s.result, err)) {
                    return run.fail_run("sublayer", err.field, "main L" + std::to_string(row.layer) +
                                        " input " + std::to_string(n) + ": " + err.format(), 1);
                }
                row.record(n, s.result, r.failures);
                r.sublayers.push_back(std::move(s));
            }
            printf("sublayers main L%u: %zu inputs, %zu unique experts, %u failed\n", row.layer, row.inputs.size(),
                   row.experts.size(), row.failed);
            fflush(stdout);
        }
    }
    const bool passed = fx::full_passed(part, want, r.coverage, r.layers, r.failures);
    const bool closed = passed && part == "all";
    std::ostringstream js;
    js << header_json(run.header, passed) << "  \"error\": null,\n";
    write_environment_json(js, run.spec, run.store, run.disp);
    write_full_results(js, r, closed);
    if (!write_run_reports(run.json_path, run.runs_dir, run.header.run_id, run.report_name, js.str())) return 1;
    printf("test_real [full/%s]: %s (%u slots, %zu sublayers, %llu comparison failures, ledger=%s, gate_closed=%s)\n",
           part.c_str(), passed ? "PASS" : "FAILED", r.load.n, r.sublayers.size(), (unsigned long long)r.failures.count,
           part == "sublayers" ? "skipped" : r.coverage.closed ? "closed" : "open", closed ? "true" : "false");
    return passed ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
    std::string ckpt;
    std::string f11;
    std::string f11res;
    std::string kernels_path = "kernels.metal";
    std::string phase0_kernels_path = "../../../metal/bench/phase0_kernels.metal";
    std::string mode = "sample";
    std::string part = "all";
    std::string json_path;
    std::string runs_dir;
    uint64_t seed = 1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt = argv[++i];
        else if (strcmp(argv[i], "--f11") == 0 && i + 1 < argc) f11 = argv[++i];
        else if (strcmp(argv[i], "--f11res") == 0 && i + 1 < argc) f11res = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernels_path = argv[++i];
        else if (strcmp(argv[i], "--phase0-kernels") == 0 && i + 1 < argc) phase0_kernels_path = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--part") == 0) part = i + 1 < argc ? argv[++i] : "";
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (strcmp(argv[i], "--runs-dir") == 0 && i + 1 < argc) runs_dir = argv[++i];
    }

    RunHeader header;
    header.kind = mode == "full" ? "real_checkpoint_full" :
                  mode == "smoke" ? "real_checkpoint_smoke" : "real_checkpoint_sample";
    if (mode == "full") header.part = part;
    header.run_id = make_run_id();
    header.started_utc = utc_now_iso();
    header.mode = mode;
    header.seed = seed;
#ifdef STBL_REPO_REVISION
    header.repo_revision = STBL_REPO_REVISION;
#else
    header.repo_revision = "unknown";
#endif

    PathRedactor redact;
    redact.add(ckpt, "<ckpt>");
    redact.add(f11, "<f11>");
    redact.add(f11res, "<f11res>");
    redact.add(kernels_path, "<kernels>");
    redact.add(phase0_kernels_path, "<phase0-kernels>");
    redact.add(json_path, "<json>");
    redact.add(runs_dir, "<runs-dir>");
    if (const char *home = getenv("HOME")) redact.add(home, "<home>");

    // The mode is part of the report's file name, so keep it to characters that are safe there.
    std::string mode_tag;
    for (char c : mode) {
        const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                          c == '-' || c == '_';
        mode_tag += safe ? c : '_';
    }
    const bool partial = part == "projections" || part == "sublayers";
    const std::string report_name = "phase2-real-" + mode_tag + (mode == "full" && partial ? "-" + part : "") + ".json";

    // From here on a run ends either in fail_run or in the full report at the bottom. Both
    // overwrite the report at json_path, so a "passed" left by an earlier run cannot be read as
    // the result of a run that stopped early.
    const FailRun fail_run = [&](const char *stage, const std::string &field, const std::string &message, int exit_code) -> int {
        fprintf(stderr, "FAIL [%s]: %s\n", stage, message.c_str());
        write_run_reports(json_path, runs_dir, header.run_id, report_name,
                          failure_report_json(header, stage, field, redact.apply(message)));
        return exit_code;
    };

    if (ckpt.empty() || f11.empty() || f11res.empty()) {
        return fail_run("usage", "",
                        "usage: test_real --ckpt DIR --f11 DIR --f11res DIR [--mode sample|smoke|full] "
                        "[--part all|projections|sublayers] [--seed N]", 2);
    }
    if (mode != "sample" && mode != "smoke" && mode != "full") {
        return fail_run("mode", "mode", "unknown mode '" + mode + "' (use sample, smoke or full)", 2);
    }
    if (part != "all" && (mode != "full" || !partial)) {
        return fail_run("part", "part", "use PART=all, or PART=projections or sublayers with MODE=full", 2);
    }

    // The dispatcher comes first: a missing or empty kernel file then fails before the
    // checkpoint is opened.
    std::unique_ptr<Dispatcher> disp;
    ComputeError cerr;
    if (!Dispatcher::create(kernels_path, phase0_kernels_path, disp, cerr) || !disp) {
        return fail_run("dispatcher_create", cerr.field, "Dispatcher::create failed: " + cerr.format(), 1);
    }
    // This test's acceptance includes the unchanged Phase 0 kernels as controls. Without them
    // their comparisons would not run, and the run must not pass.
    if (!disp->has_phase0_controls()) {
        return fail_run("phase0_controls", "phase0_kernels_path",
                        "Phase 0 control kernels are required (pass --phase0-kernels FILE)", 1);
    }

    std::unique_ptr<WeightStore> store;
    Error werr;
    const ExpectedSpec spec = qwen4_moe_production_spec();
    if (!WeightStore::open(ckpt, StorePaths{f11, f11res}, spec, store, werr) || !store) {
        return fail_run("weight_store_open", werr.field, "WeightStore::open failed: " + werr.format(), 1);
    }

    if (mode == "full") {
        const auto diff = fixtures::coverage_difference(fixtures::qwen4_pinned_coverage(),
                                                        fixtures::coverage_of_catalog(store->catalog().expert_store));
        if (!diff.empty()) return fail_run("coverage", "expert_store", "unexpected checkpoint coverage: " + diff, 1);
    }

    SourceGateCheckResult gate_check;
    if (!validate_qwen4_source_gates(*store, 0, gate_check, cerr)) {
        return fail_run("source_gates", cerr.field, "validate_qwen4_source_gates failed: " + cerr.format(), 1);
    }
    printf("Source lookup PASS: %s (%dx%d, shard=%s, nonfinite=%u), %s (%dx%d, shard=%s, nonfinite=%u)\n",
           gate_check.router_tensor.c_str(), gate_check.router_rows, gate_check.router_k,
           gate_check.router_shard.c_str(), gate_check.router_nonfinite,
           gate_check.shared_gate_tensor.c_str(), gate_check.shared_gate_rows, gate_check.shared_gate_k,
           gate_check.shared_gate_shard.c_str(), gate_check.shared_gate_nonfinite);

    // Load the entire global exc.bin + 8 zero bytes of f11::kSlack.
    const auto &es = store->catalog().expert_store;
    if (es.layers.empty() || es.layers[0].projections.empty()) {
        return fail_run("expert_store", "", "empty expert store", 1);
    }

    ExpertDescriptor probe_slot;
    if (!store->locate_expert(ExpertGroup::kMain, 0, 0, probe_slot, werr)) {
        return fail_run("locate_expert", werr.field, "locate_expert probe failed: " + werr.format(), 1);
    }
    const ByteRange full_exc_range{probe_slot.combined_exception_range.file_id, 0ull, es.esc_total};
    DeviceBuffer global_exc_buf;
    const uint64_t g_alloc_bytes = es.esc_total + f11::kSlack;
    if (!disp->alloc_shared(g_alloc_bytes, global_exc_buf, cerr)) {
        return fail_run("alloc_global_exceptions", cerr.field,
                        "alloc global exc.bin (" + std::to_string(g_alloc_bytes) + " bytes) failed: " + cerr.format(),
                        1);
    }
    memset(global_exc_buf.contents(), 0, g_alloc_bytes);
    if (!store->read_into(full_exc_range, static_cast<uint8_t *>(global_exc_buf.contents()), es.esc_total, werr)) {
        return fail_run("read_global_exceptions", werr.field, "reading global exc.bin failed: " + werr.format(), 1);
    }

    if (mode == "full") {
        return run_full(ModeRun{header, json_path, runs_dir, report_name, fail_run, *disp, *store, global_exc_buf, spec, seed});
    }
    if (mode == "smoke") {
        return run_smoke(ModeRun{header, json_path, runs_dir, report_name, fail_run, *disp, *store, global_exc_buf, spec, seed});
    }

    struct TargetExpert {
        ExpertGroup group;
        uint32_t layer;
        uint32_t expert;
    };
    const TargetExpert targets[] = {
        {ExpertGroup::kMain, 0, 0},
        {ExpertGroup::kMain, 0, 1},
        {ExpertGroup::kMtp, 0, 255},
    };

    const auto x_ffn = make_dense_bf16_vec(kQwen4HiddenSize, seed + 101ull, 1.0f);
    const auto x_down_indep = make_dense_bf16_vec(kQwen4MoeInter, seed + 202ull, 1.0f);

    std::vector<SingleExpertRunResult> results(3);
    bool all_passed = true;
    uint64_t total_packed_bytes = 0;
    uint64_t total_exc_bytes = 0;

    for (size_t ti = 0; ti < 3; ++ti) {
        const std::string target_name = std::string(expert_group_name(targets[ti].group)) + " L" +
                                        std::to_string(targets[ti].layer) + " E" + std::to_string(targets[ti].expert);
        ValidatedExpertSlot slot;
        if (!load_and_validate_expert_slot(*store, targets[ti].group, targets[ti].layer, targets[ti].expert,
                                           kQwen4SlotBytes, /*require_finite_weights=*/true, slot, cerr)) {
            return fail_run("load_expert_slot", cerr.field,
                            "load_and_validate_expert_slot (" + target_name + "): " + cerr.format(), 1);
        }
        total_packed_bytes += slot.desc.slot_range.length;
        total_exc_bytes += slot.desc.combined_exception_range.length;

        if (!run_single_expert_parity(*disp, slot, &global_exc_buf, x_ffn, x_down_indep,
                                      /*run_phase0_controls=*/true, /*require_finite_outputs=*/true,
                                      results[ti], cerr)) {
            return fail_run("single_expert_parity", cerr.field,
                            "run_single_expert_parity (" + target_name + "): " + cerr.format(), 1);
        }
        print_trace_summary(results[ti]);
        if (!results[ti].passed) all_passed = false;
    }

    // One sublayer of main layer 0 with routes computed from its own router: the router and
    // the shared expert staged from the store, the eight experts it picks loaded from it.
    const auto x_sublayer = make_dense_bf16_vec(kQwen4HiddenSize, seed + 303ull, 1.0f);
    fixtures::RealSublayerResult sub;
    if (!fixtures::run_real_sublayer(*disp, *store, 0, global_exc_buf, x_sublayer, fixtures::RealSublayerOptions{}, sub, cerr)) {
        return fail_run("sublayer", cerr.field, "run_real_sublayer (main L0): " + cerr.format(), 1);
    }
    const std::string sub_routes = routes_text(sub);
    print_sublayer_summary(sub, "main L" + std::to_string(sub.layer));
    if (!sub.passed) all_passed = false;

    std::ostringstream js;
    js << header_json(header, all_passed);
    js << "  \"error\": null,\n";
    write_environment_json(js, spec, *store, *disp);
    js << "  \"unique_coverage\": {\n";
    js << "    \"unique_slots\": 3,\n";
    js << "    \"unique_projections\": 6,\n";
    js << "    \"packed_bytes\": " << total_packed_bytes << ",\n";
    js << "    \"exception_bytes\": " << total_exc_bytes << ",\n";
    js << "    \"global_exc_bin_bytes\": " << es.esc_total << "\n";
    js << "  },\n";
    js << "  \"source_lookup_checks\": {\n";
    js << "    \"router\": {\"tensor\": " << json_escape(gate_check.router_tensor)
       << ", \"shard\": " << json_escape(gate_check.router_shard)
       << ", \"rows\": " << gate_check.router_rows
       << ", \"k\": " << gate_check.router_k
       << ", \"bytes\": " << gate_check.router_bytes
       << ", \"nonfinite\": " << gate_check.router_nonfinite << "},\n";
    js << "    \"shared_gate\": {\"tensor\": " << json_escape(gate_check.shared_gate_tensor)
       << ", \"shard\": " << json_escape(gate_check.shared_gate_shard)
       << ", \"rows\": " << gate_check.shared_gate_rows
       << ", \"k\": " << gate_check.shared_gate_k
       << ", \"bytes\": " << gate_check.shared_gate_bytes
       << ", \"nonfinite\": " << gate_check.shared_gate_nonfinite << "}\n";
    js << "  },\n";
    js << "  \"sublayer_smoke\": {\n";
    js << "    \"group\": \"main\",\n";
    js << "    \"layer\": " << sub.layer << ",\n";
    js << "    \"passed\": " << (sub.passed ? "true" : "false") << ",\n";
    js << "    \"routes_recomputed\": true,\n";
    js << "    \"routes_match_host\": " << (sub.routes_match_host ? "true" : "false") << ",\n";
    js << "    \"expert_ids\": [";
    for (uint32_t t = 0; t < 8; ++t) js << (t ? ", " : "") << sub.expert_ids[t];
    js << "],\n";
    js << "    \"weight_f32_bits\": "; write_u32_hex_array(js, std::vector<uint32_t>(sub.weight_bits, sub.weight_bits + 8)); js << ",\n";
    js << "    \"staged_bytes\": " << sub.staged_bytes << ",\n";
    js << "    \"store_bytes_read\": " << sub.store_bytes_read << ",\n";
    js << "    \"stage_cpu_ms\": " << json_f64_sci(sub.stage_seconds * 1e3) << ",\n";
    js << "    \"router_dispatches\": " << sub.router_dispatches << ",\n";
    js << "    \"sublayer_dispatches\": " << sub.sublayer_dispatches << ",\n";
    js << "    \"scratch_bytes\": " << sub.scratch_bytes << ",\n";
    js << "    \"routed_packed_bytes\": " << sub.packed_bytes << ",\n";
    js << "    \"routed_exception_bytes\": " << sub.exception_bytes << ",\n";
    js << "    \"gate_bf16\": " << json_escape(hex4_str(sub.gate_bf16)) << ",\n";
    js << "    \"sig_f32_bits\": " << json_escape(hex8_str(sub.sig_f32_bits)) << ",\n";
    js << "    \"sig_ulp_vs_host\": " << sub.exp_vs_host.sig_ulp << ",\n";
    js << "    \"sig_rounds_apart_from_host\": " << (sub.exp_vs_host.sig_rounds_apart ? "true" : "false") << ",\n";
    js << "    \"silu_max_ulp_vs_host\": " << sub.exp_vs_host.silu_max_ulp << ",\n";
    js << "    \"silu_values\": " << sub.silu_values << ",\n";
    js << "    \"exp_max_ulp_allowed\": " << sub.exp_vs_host.max_ulp << ",\n";
    js << "    \"nonfinite_outputs\": " << sub.nonfinite_outputs << ",\n";
    const auto difference_text = [](const fixtures::ImageDifference &d) { return d.found ? json_escape(d.text) : std::string("null"); };
    js << "    \"first_difference\": {\"bf16_vs_host\": " << difference_text(sub.bf16_vs_host)
       << ", \"f11_control_vs_bf16\": " << difference_text(sub.f11_control_vs_bf16)
       << ", \"f11_dec4_vs_bf16\": " << difference_text(sub.f11_candidate_vs_bf16) << "},\n";
    js << "    \"sample_out_bf16\": "; write_u16_hex_array(js, sub.sample_out_bf16); js << "\n";
    js << "  },\n";
    js << "  \"expert_trace\": "; write_expert_run_json(js, results[0], "  "); js << ",\n";
    js << "  \"additional_experts\": [\n";
    for (size_t i = 1; i < results.size(); ++i) {
        js << "    ";
        write_expert_run_json(js, results[i], "    ");
        if (i + 1 < results.size()) js << ",";
        js << "\n";
    }
    js << "  ]\n";
    js << "}\n";

    if (!write_run_reports(json_path, runs_dir, header.run_id, report_name, js.str())) {
        return 1;
    }

    if (all_passed) {
        printf("test_real [%s]: PASS (3 real slots, 6 unique projections, %zu F11 kernel variants, "
               "0 diffs across all stages, GPU exception paths match the row records; "
               "main L0 sublayer with recomputed routes [%s]: F11 equals BF16 at every stage)\n",
               mode.c_str(), results[0].standalone_gate_up.variants.size() + 1, sub_routes.c_str());
        return 0;
    }
    fprintf(stderr, "test_real [%s]: FAILED\n", mode.c_str());
    return 1;
}
