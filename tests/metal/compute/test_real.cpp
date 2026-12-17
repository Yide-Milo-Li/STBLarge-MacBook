#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cerrno>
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

// The control kernel's path on one exception binding as "gpu/predicted (n mismatches)". A
// binding that was not run prints as such: 0/0 would read as a comparison that found nothing.
std::string control_path_str(bool ran, const F11PathCheck &p) {
    if (!ran) return "not run";
    return std::to_string(p.gpu_direct) + "/" + std::to_string(p.predicted_direct) + " (" +
           std::to_string(p.mismatches) + " mismatches)";
}

// A difference count of a comparison that may not have run.
std::string count_or_not_run(bool ran, uint64_t count) {
    return ran ? std::to_string(count) : "not run";
}

// Up to four samples as "[0x.., 0x..]": the ones the vector holds.
template <typename T>
std::string sample_list(const std::vector<T> &vals) {
    std::string out = "[";
    for (size_t i = 0; i < vals.size() && i < 4; ++i) {
        out += (i ? ", " : "") + (sizeof(T) == 2 ? hex4_str(static_cast<uint16_t>(vals[i])) : hex8_str(vals[i]));
    }
    return out + "]";
}

// One line per projection: the control kernel's reported path next to the prediction with its
// mismatches, and the totals over the other kernel variants. The whole-list binding is totalled
// over the variants that ran on it only.
void print_variant_summary(const char *label, const ProjectionParityTrace &t) {
    uint64_t bounded_diffs = 0, bounded_mismatches = 0, global_diffs = 0, global_mismatches = 0;
    size_t global_runs = 0;
    for (const auto &v : t.variants) {
        bounded_diffs += v.bounded_f32_diffs + v.bounded_bf16_diffs;
        bounded_mismatches += v.bounded_path.mismatches;
        if (!v.ran_global_exc) continue;
        ++global_runs;
        global_diffs += v.global_f32_diffs + v.global_bf16_diffs;
        global_mismatches += v.global_path.mismatches;
    }
    std::string global = "not run";
    if (global_runs != 0) {
        global = std::to_string(global_runs) + " variants, output diffs=" + std::to_string(global_diffs) +
                 " path mismatches=" + std::to_string(global_mismatches);
    }
    printf("    %s paths: control direct gpu/predicted bounded=%s global=%s max_words=%u; "
           "%zu variants bounded: output diffs=%llu path mismatches=%llu; global: %s\n",
           label, control_path_str(true, t.control_bounded_path).c_str(),
           control_path_str(t.ran_global_exc, t.control_global_path).c_str(),
           t.control_bounded_path.max_words, t.variants.size(),
           (unsigned long long)bounded_diffs, (unsigned long long)bounded_mismatches, global.c_str());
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
    printf("    gate[0..3] f32_bits=%s bf16=%s\n", sample_list(r.chained_gate_sample_f32_bits).c_str(),
           sample_list(r.chained_gate_sample_bf16).c_str());
    printf("    up  [0..3] f32_bits=%s bf16=%s\n", sample_list(r.chained_up_sample_f32_bits).c_str(),
           sample_list(r.chained_up_sample_bf16).c_str());
    printf("  swiglu  [inter=%d] silu_max_ulp=%u silu_fp64_err=%.3e mid_diffs(host=%llu/%llu f11=%llu/%llu)\n",
           r.chained_swiglu.inter, r.chained_swiglu.silu_max_ulp_vs_host,
           r.chained_swiglu.silu_max_abs_err_vs_fp64,
           (unsigned long long)r.chained_swiglu.mid_f32_diffs_vs_host,
           (unsigned long long)r.chained_swiglu.mid_bf16_diffs_vs_host,
           (unsigned long long)r.chained_swiglu.mid_f32_diffs_f11_vs_bf16,
           (unsigned long long)r.chained_swiglu.mid_bf16_diffs_f11_vs_bf16);
    const bool sw_glob = r.chained_swiglu.ran_global_exc;
    printf("    f11 f32 diffs vs bf16 path: silu_bounded=%llu mid_global=%s silu_global=%s\n",
           (unsigned long long)r.chained_swiglu.silu_f32_diffs_f11_vs_bf16,
           count_or_not_run(sw_glob, r.chained_swiglu.mid_f32_diffs_f11_global_vs_bf16).c_str(),
           count_or_not_run(sw_glob, r.chained_swiglu.silu_f32_diffs_f11_global_vs_bf16).c_str());
    printf("    silu[0..3] f32_bits=%s\n", sample_list(r.chained_swiglu.sample_silu_f32_bits).c_str());
    printf("    mid [0..3] f32_bits=%s bf16=%s\n", sample_list(r.chained_swiglu.sample_mid_f32_bits).c_str(),
           sample_list(r.chained_swiglu.sample_mid_bf16_words).c_str());
    printf("  down_indep [%dx%d] exc=[%llu, +%llu) fallback_sg=%u/%u fp64_l2=%.3e\n",
           r.standalone_down.rows, r.standalone_down.k,
           (unsigned long long)r.standalone_down.exception_base,
           (unsigned long long)r.standalone_down.exception_length,
           r.standalone_down.fallback_groups, r.standalone_down.total_groups,
           r.standalone_down.fp64_diag.l2_rel_err);
    print_variant_summary("down_indep", r.standalone_down);
    print_variant_summary("down_chain", r.chained_down);
    printf("  down_chain [%dx%d] fp64_l2=%.3e out[0..3] f32_bits=%s bf16=%s\n",
           r.chained_down.rows, r.chained_down.k, r.chained_down.fp64_diag.l2_rel_err,
           sample_list(r.chained_down.sample_f32_bits).c_str(), sample_list(r.chained_down.sample_bf16_words).c_str());
}

// A decimal uint64 and nothing else: no sign, no blanks, no value past 2^64 - 1.
bool parse_u64(const std::string &text, uint64_t &out) {
    if (text.empty()) return false;
    uint64_t v = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return false;
        const uint64_t digit = static_cast<uint64_t>(c - '0');
        if (v > (UINT64_MAX - digit) / 10ull) return false;
        v = v * 10ull + digit;
    }
    out = v;
    return true;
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

// One comparison of a sublayer and whether it ran. A comparison that did not run has no result:
// a difference that was not found is "no difference" only for one that ran. bf16_vs_host can
// hold a difference without having run: the host's routes differed from the device's, so the
// stages were not compared (RealSublayerResult::host_compared).
struct SubCheck {
    const char *label;
    const char *key;
    bool ran;
    const fixtures::ImageDifference *difference;
    std::string not_run_because;
};

// The four comparisons of a sublayer, in the order of the reports. `candidate_key` is the key
// of the candidate kernels' comparison: the sample report keeps its older name for it.
std::vector<SubCheck> sublayer_checks(const fixtures::RealSublayerResult &sub, const char *candidate_key) {
    const std::string host_not_run = !sub.ran_host_reference ? "the host reference was not asked for" : sub.host_reference_error;
    return {
        {"BF16 vs host reference", "bf16_vs_host", sub.host_compared, &sub.bf16_vs_host, host_not_run},
        {"F11 control kernels vs BF16", "f11_control_vs_bf16", sub.f11_control_compared, &sub.f11_control_vs_bf16, ""},
        {"F11 dec4w_s0 / dec4b_s0 vs BF16", candidate_key, sub.f11_candidate_compared, &sub.f11_candidate_vs_bf16, ""},
        {"F11 dec4w_s0 / dec4b_s0 without trace vs traced BF16", "untraced_vs_traced", sub.untraced_compared,
         &sub.untraced_vs_traced, ""},
    };
}

std::string not_run_text(const SubCheck &c) {
    return std::string("not run") + (c.not_run_because.empty() ? "" : ": " + c.not_run_because);
}

void print_sublayer_summary(const fixtures::RealSublayerResult &sub, const std::string &label) {
    printf("--- Sublayer: %s (passed=%s) routes [%s] gate=0x%04x ---\n", label.c_str(), sub.passed ? "true" : "false",
           routes_text(sub).c_str(), sub.gate_bf16);
    // How the BF16 run is held against the host. Printed with the result, so that "no
    // difference" is not read as bit-exact agreement with an independent host.
    printf("  host reference: SiLU and the sigmoid within %u ULP of the host's, values that are both zero or "
           "subnormal counting as equal (a device may flush a subnormal), and only values the stage can have: a "
           "finite SiLU, a finite sigmoid from +0.0 to 1.0 (0x3f800001 is refused against the host's 1.0 although "
           "it is 1 ULP away); the gated vector and the output bit for bit from the device's FP32 sigmoid, not the "
           "host's; every other stage bit for bit\n",
           sub.exp_vs_host.max_ulp);
    if (sub.host_compared) {
        printf("  exp stages vs host: silu_max_ulp=%u over %llu of %llu values (%llu beyond the bound), sig_ulp=%u, "
               "sigmoid rounds %s\n",
               sub.exp_vs_host.silu_max_ulp, (unsigned long long)sub.silu_values,
               (unsigned long long)sub.silu_values_expected, (unsigned long long)sub.silu_values_beyond_bound,
               sub.exp_vs_host.sig_ulp,
               sub.exp_vs_host.sig_rounds_apart ? "to another BF16 word than the host's" : "as the host's");
    } else {
        printf("  exp stages vs host: not measured, 0 of %llu values (no host reference)\n",
               (unsigned long long)sub.silu_values_expected);
    }
    if (sub.unanchored_compared) {
        printf("  against the host's own sigmoid (not part of the result): %llu gated and %llu output words differ, "
               "%s%s%s\n",
               (unsigned long long)sub.unanchored_gated_diffs, (unsigned long long)sub.unanchored_out_diffs,
               sub.unanchored_class.c_str(), sub.unanchored_first_difference.found ? "; first: " : "",
               sub.unanchored_first_difference.text.c_str());
    } else {
        printf("  against the host's own sigmoid (not part of the result): not run\n");
    }
    printf("  staged %llu bytes from %llu store bytes in %.3f ms; scratch bytes: %llu with the trace, %llu without, "
           "%llu allocated for the four runs\n",
           (unsigned long long)sub.staged_bytes, (unsigned long long)sub.store_bytes_read, sub.stage_seconds * 1e3,
           (unsigned long long)sub.traced_scratch_bytes, (unsigned long long)sub.scratch_bytes,
           (unsigned long long)sub.allocated_scratch_bytes);
    printf("  dispatches, router + sublayer (planned), kernels as requested:");
    for (int i = 0; i < fixtures::kRealRuns; ++i) {
        printf("%s %s %u + %u (%u)", i ? "," : "", fixtures::kRealRunNames[i], sub.run_router_dispatches[i],
               sub.run_sublayer_dispatches[i], sub.run_planned_dispatches[i]);
    }
    printf("; %s, slot layouts %s, routes %s\n", sub.dispatches_as_planned ? "as planned" : "NOT as planned",
           sub.slot_layouts_as_planned ? "as planned" : "NOT as planned",
           sub.routes_same_in_every_run ? "the same from every run's router" : "NOT the same from every run's router");
    if (!sub.plan_fault.empty()) printf("  plan fault: %s\n", sub.plan_fault.c_str());
    for (const SubCheck &c : sublayer_checks(sub, "f11_candidate_vs_bf16")) {
        const std::string line = c.ran                 ? difference_line(*c.difference)
                                 : c.difference->found ? difference_line(*c.difference) + "; stages " + not_run_text(c)
                                                       : not_run_text(c);
        printf("  %s: %s\n", c.label, line.c_str());
    }
}

using FailRun = std::function<int(const char *stage, const std::string &field, const std::string &message, int exit_code)>;
// The fields of a report after its header, "error" and "report_write", as lines that end in ",\n"
// but the last, which ends in "\n". `passed` is what the report says, which is false when a copy
// of it could not be written. Empty when there are none.
using ReportBody = std::function<std::string(bool passed)>;
// Writes a run's report to the runs directory and to --json. `passed` is what the run found and
// `error` its error object, or null. False, after saying so, when a copy could not be written:
// the copy that could be says the run failed and which copy is missing.
using Persist = std::function<bool(bool passed, const std::string &error, const ReportBody &body)>;

// What the failure report of a mode keeps of the work done so far, set for as long as the
// mode's state lives.
struct ProgressScope {
    ReportBody &slot;
    ProgressScope(ReportBody &s, ReportBody body) : slot(s) { slot = std::move(body); }
    ~ProgressScope() { slot = nullptr; }
    ProgressScope(const ProgressScope &) = delete;
    ProgressScope &operator=(const ProgressScope &) = delete;
};

// Fields written as lines that each end in ",\n", with the comma of the last one dropped.
std::string last_field(std::string fields) {
    if (fields.size() >= 2 && fields.compare(fields.size() - 2, 2, ",\n") == 0) fields.erase(fields.size() - 2, 1);
    return fields;
}

// What a mode needs from the setup main() shares between the modes.
struct ModeRun {
    const RunHeader &header;
    const std::string &json_path;
    const std::string &runs_dir;
    const std::string &report_name;
    const FailRun &fail_run;
    const Persist &persist;
    ReportBody &progress;  // what fail_run reports of the mode's work; see ProgressScope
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

// How a sublayer's BF16 run is held against the host: what bf16_vs_host compares with. "No
// difference" is agreement with a host reference that takes the device's sigmoid, within these
// bounds, not bit-exact independent parity.
std::string host_comparison_policy_json() {
    std::string js = "{\"exp_stages\": [";
    for (size_t i = 0; i < fixtures::kExpStages.size(); ++i) js += (i ? ", " : "") + json_escape(fixtures::kExpStages[i]);
    js += "], \"exp_stage_rule\": \"ulp_distance\", \"exp_max_ulp_allowed\": " + std::to_string(kExpMaxUlp) +
          ", \"flush_rule\": \"a device value and a host value that are both zero or subnormal are 0 ULP apart\""
          // exp_stage_value_possible: checked before the distance, so a value outside it differs
          // however near the host's it is.
          ", \"exp_value_rule\": {\"silu\": \"finite\", \"sigmoid\": \"finite, from +0.0 to 1.0: FP32 bits "
          "0x00000000 to 0x3f800000\", \"applies\": \"before exp_max_ulp_allowed: a value outside the rule is a "
          "difference at any distance, such as a sigmoid of 0x3f800001 against the host's 1.0\"}"
          ", \"sigmoid_anchor\": \"device_fp32_sigmoid\", \"anchored_stages\": [\"gated_bf16\", \"out\"]"
          ", \"other_stages\": \"bit_exact\"}";
    return js;
}

// The BF16 run against the host's own sigmoid, null when it did not run. Informational: it does
// not enter "passed". The first difference is its text, or with `fields` an object as
// difference_json writes it.
std::string unanchored_json(const fixtures::RealSublayerResult &sub, bool fields) {
    if (!sub.unanchored_compared) return "null";
    const fixtures::ImageDifference &d = sub.unanchored_first_difference;
    return "{\"affects_passed\": false, \"gated_diffs\": " + std::to_string(sub.unanchored_gated_diffs) +
           ", \"out_diffs\": " + std::to_string(sub.unanchored_out_diffs) +
           ", \"classification\": " + json_escape(sub.unanchored_class) + ", \"first_difference\": " +
           (fields ? difference_json(d) : d.found ? json_escape(d.text) : std::string("null")) + "}";
}

// Every run of a sublayer: its trace, the kernels it asked for and its dispatches. The kernels
// are the requested ones: the kernel a dispatch resolved to is not reported by the dispatcher.
std::string sublayer_runs_json(const fixtures::RealSublayerResult &sub, const std::string &indent) {
    std::string js = "[\n";
    for (int i = 0; i < fixtures::kRealRuns; ++i) {
        const bool traced = i < fixtures::kRealTracedRuns;
        const bool f11 = i != 0;
        const auto path = fixtures::kRealRunPaths[i];
        js += indent + "  {\"name\": " + json_escape(fixtures::kRealRunNames[i]) + ", \"traced\": " +
              (traced ? "true" : "false") + ", \"gate_up_kernel\": " +
              (f11 ? json_escape(f11_gemv_variant_name(fixtures::sweep_path_variant(path, 0))) : std::string("null")) +
              ", \"down_kernel\": " +
              (f11 ? json_escape(f11_gemv_variant_name(fixtures::sweep_path_variant(path, 1))) : std::string("null")) +
              ", \"router_dispatches\": " + std::to_string(sub.run_router_dispatches[i]) +
              ", \"sublayer_dispatches\": " + std::to_string(sub.run_sublayer_dispatches[i]) +
              ", \"planned_sublayer_dispatches\": " + std::to_string(sub.run_planned_dispatches[i]) +
              ", \"scratch_bytes\": " + std::to_string(traced ? sub.traced_scratch_bytes : sub.scratch_bytes) + "}" +
              (i + 1 < fixtures::kRealRuns ? "," : "") + "\n";
    }
    return js + indent + "]";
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
    uint64_t sweep_failures = 0;  // what the sweep unit's checks found on this slot

    bool passed() const { return result.passed && sweep_failures == 0; }
};

// Why a single-expert run made fewer comparisons than complete_parity_tally(), or nothing. A
// comparison that did not run cannot have found a difference, so a short count is not a pass.
std::string parity_coverage_gap(const std::string &name, const fixtures::ParityTally &got) {
    const fixtures::ParityTally want = fixtures::complete_parity_tally();
    if (got.comparisons == want.comparisons && got.path_checks == want.path_checks) return "";
    return name + ": " + std::to_string(got.comparisons) + " of " + std::to_string(want.comparisons) +
           " comparisons and " + std::to_string(got.path_checks) + " of " + std::to_string(want.path_checks) +
           " path checks ran";
}

// One failure of the sweep unit's checks or of a full sublayer, as the reports list it.
std::string full_failure_json(const fixtures::FullFailure &f) {
    const auto &d = f.difference;
    return "{\"group\": " + json_escape(expert_group_name(f.target.group)) + ", \"layer\": " +
           std::to_string(f.target.layer) + ", \"input\": " + (f.input < 0 ? "null" : std::to_string(f.input)) +
           ", \"expert\": " + (f.input < 0 || d.ranked ? std::to_string(f.target.expert) : "null") +
           ", \"rank\": " + (d.ranked ? std::to_string(d.rank) : "null") +
           ", \"projection\": " + (f.projection < 0 ? "null" : std::to_string(f.projection)) +
           ", \"comparison\": " + json_escape(f.comparison) + ", \"stage\": " + json_escape(d.stage) +
           ", \"element\": " + (d.located ? std::to_string(d.element) : "null") +
           ", \"expected_bits\": " + (d.located ? json_escape(hex8_str(d.expected_bits)) : "null") +
           ", \"actual_bits\": " + (d.located ? json_escape(hex8_str(d.actual_bits)) : "null") +
           ", \"message\": " + json_escape(d.text) + "}";
}

void write_sweep_totals(std::ostringstream &js, const fixtures::SweepTotals &t);

// The full sweep holds the Metal BF16 kernel against the host reference on every slot:
// time_sweep_slot computes it for each, and SweepTotals::passed requires two host comparisons per
// slot. The smoke run's projection of the full sweep uses this, whatever the host reference costs.
constexpr uint32_t kFullHostReferenceStride = 1;

struct SublayerRun {
    uint32_t layer = 0;
    uint32_t input = 0;
    uint64_t input_seed = 0;
    fixtures::RealSublayerResult result;
};

void write_smoke_slot_json(std::ostringstream &js, const SmokeSlot &s) {
    js << "    {\"group\": " << json_escape(expert_group_name(s.target.group)) << ", \"layer\": " << s.target.layer
       << ", \"expert\": " << s.target.expert << ", \"passed\": " << (s.passed() ? "true" : "false") << ",\n";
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
       << ", \"failures\": " << s.result.failures.size() << ", \"sweep_failures\": " << s.sweep_failures << ",\n";
    js << "     \"ms\": {\"load\": " << json_ms(s.load_seconds) << ", \"parity\": " << json_ms(s.parity_seconds)
       << ", \"host_reference\": " << json_ms(s.sweep.host_seconds) << ", \"sweep_device\": " << json_ms(s.sweep.device_seconds)
       << "}}";
}

void write_sublayer_json(std::ostringstream &js, const SublayerRun &s) {
    const fixtures::RealSublayerResult &r = s.result;
    const bool host = r.ran_host_reference;
    // The exp stages were measured only when the host reference was compared: null, not 0,
    // without it. silu_values counts the values that were measured, silu_values_expected the
    // population.
    const bool measured = r.host_compared;
    js << "    {\"group\": \"main\", \"layer\": " << s.layer << ", \"input\": " << s.input << ", \"input_seed\": "
       << json_escape(hex16_str(s.input_seed)) << ", \"input_generator\": \"make_dense_bf16_vec(hidden, input_seed, 1.0)\""
       << ", \"passed\": " << (r.passed ? "true" : "false") << ",\n";
    js << "     \"routes_recomputed\": true, \"host_reference\": " << (host ? "true" : "false")
       << ", \"routes_match_host\": " << (host ? (r.routes_match_host ? "true" : "false") : "null")
       << ", \"host_reference_error\": " << (r.host_reference_error.empty() ? "null" : json_escape(r.host_reference_error))
       << ",\n";
    js << "     \"expert_ids\": [";
    for (uint32_t t = 0; t < 8; ++t) js << (t ? ", " : "") << r.expert_ids[t];
    js << "],\n";
    js << "     \"weight_f32_bits\": ";
    write_u32_hex_array(js, std::vector<uint32_t>(r.weight_bits, r.weight_bits + 8));
    js << ",\n";
    js << "     \"gate_bf16\": " << json_escape(hex4_str(r.gate_bf16)) << ", \"sig_f32_bits\": " << json_escape(hex8_str(r.sig_f32_bits))
       << ", \"sig_ulp_vs_host\": " << json_count(measured, r.exp_vs_host.sig_ulp) << ", \"sig_rounds_apart_from_host\": "
       << (measured ? (r.exp_vs_host.sig_rounds_apart ? "true" : "false") : "null") << ",\n";
    js << "     \"silu_max_ulp_vs_host\": " << json_count(measured, r.exp_vs_host.silu_max_ulp) << ", \"silu_values\": "
       << r.silu_values << ", \"silu_values_expected\": " << r.silu_values_expected
       << ", \"silu_values_beyond_bound\": " << json_count(measured, r.silu_values_beyond_bound)
       << ", \"exp_max_ulp_allowed\": " << r.exp_vs_host.max_ulp << ", \"nonfinite_outputs\": " << r.nonfinite_outputs << ",\n";
    js << "     \"unanchored_vs_host\": " << unanchored_json(r, /*fields=*/true) << ",\n";
    js << "     \"routed_packed_bytes\": " << r.packed_bytes << ", \"routed_exception_bytes\": " << r.exception_bytes
       << ", \"staged_bytes\": " << r.staged_bytes << ", \"trace_flags\": " << r.trace_flags
       << ", \"scratch_bytes\": " << r.scratch_bytes << ", \"traced_scratch_bytes\": " << r.traced_scratch_bytes
       << ", \"allocated_scratch_bytes\": " << r.allocated_scratch_bytes << ",\n";
    js << "     \"dispatches_as_planned\": " << (r.dispatches_as_planned ? "true" : "false")
       << ", \"slot_layouts_as_planned\": " << (r.slot_layouts_as_planned ? "true" : "false")
       << ", \"plan_fault\": " << (r.plan_fault.empty() ? "null" : json_escape(r.plan_fault))
       << ", \"routes_same_in_every_run\": " << (r.routes_same_in_every_run ? "true" : "false")
       << ", \"kernels_are\": \"requested\", \"runs\": " << sublayer_runs_json(r, "     ") << ",\n";
    const std::vector<SubCheck> checks = sublayer_checks(r, "f11_candidate_vs_bf16");
    js << "     \"comparisons_ran\": {";
    for (size_t i = 0; i < checks.size(); ++i) {
        js << (i ? ", " : "") << json_escape(checks[i].key) << ": " << (checks[i].ran ? "true" : "false");
    }
    // null is "ran and found no difference"; a comparison that did not run is "not run: <reason>".
    js << "},\n     \"first_difference\": {";
    for (size_t i = 0; i < checks.size(); ++i) {
        const SubCheck &c = checks[i];
        js << (i ? ", " : "") << json_escape(c.key) << ": "
           << (c.ran || c.difference->found ? difference_json(*c.difference) : json_escape(not_run_text(c)));
    }
    js << "},\n";
    js << "     \"sample_out_bf16\": ";
    write_u16_hex_array(js, r.sample_out_bf16);
    js << ",\n";
    js << "     \"ms\": {\"stage\": " << json_ms(r.stage_seconds) << ", \"load\": " << json_ms(r.load_seconds)
       << ", \"device\": " << json_ms(r.device_seconds) << ", \"host_reference\": " << json_ms(r.host_seconds) << "}}";
}

// The smoke run of the pinned checkpoint: the twelve smoke slots through every F11 kernel
// variant, both exception bindings and the Phase 0 controls, then two sublayers of each smoke
// layer with routes computed from the layer's own router, compared with the host reference.
// Each slot also goes through the full sweep's unit, on its reused buffers and with its checks,
// which measures, slot by slot, what the full sweep will cost.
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

    std::vector<SmokeSlot> slots(selection.targets.size());
    size_t slots_done = 0;  // the slots before it finished; a run that stops early reports these
    fx::ParityTally total;
    fx::CostStat load_cost, parity_cost, host_cost, device_cost;
    uint64_t packed_bytes = 0, exception_bytes = 0;
    size_t slots_failed = 0;
    uint32_t sweep_dispatches = 0;
    std::vector<SublayerRun> sublayers;
    size_t sublayers_failed = 0;
    // The checks the full sweep makes, on the smoke slots: output words and path words that are
    // wrong only on the reused sweep buffers fail here as they would fail the full sweep.
    fx::CoverageLedger sweep_ledger;
    fx::SweepTotals sweep_totals;
    fx::FullFailures sweep_failures;
    fx::SweepChecks sweep_checks{sweep_ledger, sweep_totals, sweep_failures};
    const size_t f11_variants = (sizeof kF11DecodeKinds / sizeof kF11DecodeKinds[0]) *
                                (sizeof kF11StageWordChoices / sizeof kF11StageWordChoices[0]);
    // What the measured costs say about the full sweep: how long the projection walk will take
    // with the host reference on every slot, and whether that reference keeps to its budget.
    uint64_t full_slots = 0;
    for (const auto &g : pinned.groups) full_slots += static_cast<uint64_t>(g.layers) * pinned.experts;
    const auto full_seconds = [&]() {
        return static_cast<double>(full_slots) *
               (load_cost.mean() + device_cost.mean() + host_cost.mean() / kFullHostReferenceStride);
    };
    const auto host_within_budget = [&]() { return host_cost.mean() * 1e3 < fx::kSweepHostReferenceBudgetMs; };

    // The report's fields, of the whole run or, for a run that stops early, of the slots and
    // sublayers that finished.
    const auto report_body = [&]() {
        std::ostringstream js;
        write_environment_json(js, run.spec, run.store, run.disp);
        js << "  \"coverage\": {\n";
        js << "    \"slots\": " << slots_done << ",\n";
        js << "    \"slots_planned\": " << slots.size() << ",\n";
        js << "    \"projections\": " << slots_done * 2 << ",\n";
        js << "    \"packed_bytes\": " << packed_bytes << ",\n";
        js << "    \"exception_bytes\": " << exception_bytes << ",\n";
        js << "    \"global_exc_bin_bytes\": " << es.esc_total << ",\n";
        js << "    \"f11_variants\": " << f11_variants << ",\n";
        js << "    \"comparisons\": " << total.comparisons << ",\n";
        js << "    \"comparisons_differing\": " << total.differing << ",\n";
        js << "    \"path_checks\": " << total.path_checks << ",\n";
        js << "    \"path_mismatches\": " << total.path_mismatches << ",\n";
        js << "    \"slots_failed\": " << slots_failed << ",\n";
        js << "    \"sweep\": {";
        write_sweep_totals(js, sweep_totals);
        js << "},\n";
        js << "    \"sweep_failure_count\": " << sweep_failures.count << ",\n";
        js << "    \"sublayers\": " << sublayers.size() << ",\n";
        js << "    \"sublayers_planned\": " << (sizeof fx::kSmokeMainLayers / sizeof fx::kSmokeMainLayers[0]) * kSublayerInputs << ",\n";
        js << "    \"sublayers_failed\": " << sublayers_failed << "\n";
        js << "  },\n";
        js << "  \"host_comparison_policy\": " << host_comparison_policy_json() << ",\n";
        js << "  \"smoke_selection\": {\n";
        js << "    \"matches_planning_scan\": true,\n";
        js << "    \"highest_rate\": [\n";
        for (size_t i = 0; i < selection.highest_rate.size(); ++i) {
            const fx::HighestRateSlot &h = selection.highest_rate[i];
            js << "      {\"projection\": " << h.projection << ", \"rows\": " << h.rows << ", \"k\": " << h.k << ", \"group\": "
               << json_escape(expert_group_name(h.target.group)) << ", \"layer\": " << h.target.layer << ", \"expert\": "
               << h.target.expert << ", \"exceptions\": " << h.exceptions << ", \"exception_rate\": "
               << json_f64_sci(fx::exception_rate(h.exceptions, h.rows, h.k)) << "}"
               << (i + 1 < selection.highest_rate.size() ? "," : "") << "\n";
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
        js << "    \"sweep_kernels\": {\"control\": "
           << json_escape(f11_gemv_variant_name(fx::sweep_path_variant(fx::SweepPath::kControl, 0)))
           << ", \"candidate_gate_up\": " << json_escape(f11_gemv_variant_name(fx::sweep_path_variant(fx::SweepPath::kCandidate, 0)))
           << ", \"candidate_down\": " << json_escape(f11_gemv_variant_name(fx::sweep_path_variant(fx::SweepPath::kCandidate, 1)))
           << "},\n";
        js << "    \"host_reference_budget_ms\": " << json_fixed3(fx::kSweepHostReferenceBudgetMs) << ",\n";
        js << "    \"host_reference_within_budget\": " << (host_within_budget() ? "true" : "false") << ",\n";
        js << "    \"full_sweep_host_reference_stride\": " << kFullHostReferenceStride << ",\n";
        js << "    \"full_sweep_slots\": " << full_slots << ",\n";
        js << "    \"full_sweep_projected_seconds\": " << json_fixed3(full_seconds()) << "\n";
        js << "  },\n";
        js << "  \"slots\": [\n";
        for (size_t i = 0; i < slots_done; ++i) {
            write_smoke_slot_json(js, slots[i]);
            js << (i + 1 < slots_done ? "," : "") << "\n";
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
        for (size_t i = 0; i < slots_done; ++i) {
            for (const auto &f : slots[i].result.failures) {
                if (listed == kReportedFailures) break;
                js << (listed ? ",\n" : "\n") << "    " << failure_json(f);
                ++listed;
            }
        }
        js << (listed ? "\n  " : "") << "],\n";
        js << "  \"sweep_failures\": [";
        for (size_t i = 0; i < sweep_failures.first.size(); ++i) {
            js << (i ? ",\n" : "\n") << "    " << full_failure_json(sweep_failures.first[i]);
        }
        js << (sweep_failures.first.empty() ? "" : "\n  ") << "]\n";
        return js.str();
    };
    const ProgressScope progress(run.progress, [&](bool) { return report_body(); });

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

        started = std::chrono::steady_clock::now();
        if (!run_single_expert_parity(run.disp, slot, &run.global_exc, x_ffn, x_down_indep, /*run_phase0_controls=*/true,
                                      /*require_finite_outputs=*/true, s.result, cerr)) {
            return run.fail_run("single_expert_parity", cerr.field, "run_single_expert_parity (" + name + "): " + cerr.format(), 1);
        }
        s.parity_seconds = seconds_since(started);
        s.tally = fx::tally_parity(s.result);
        const std::string gap = parity_coverage_gap(name, s.tally);
        if (!gap.empty()) return run.fail_run("smoke_parity_coverage", "", gap, 1);
        const uint64_t sweep_failures_before = sweep_failures.count;
        if (!fx::time_sweep_slot(run.disp, slot, run.global_exc, x_ffn, x_down_indep, sweep_buffers, s.sweep, cerr,
                                 &sweep_checks)) {
            return run.fail_run("sweep_unit", cerr.field, "time_sweep_slot (" + name + "): " + cerr.format(), 1);
        }
        s.sweep_failures = sweep_failures.count - sweep_failures_before;

        packed_bytes += slot.desc.slot_range.length;
        exception_bytes += slot.desc.combined_exception_range.length;
        total.comparisons += s.tally.comparisons;
        total.differing += s.tally.differing;
        total.path_checks += s.tally.path_checks;
        total.path_mismatches += s.tally.path_mismatches;
        load_cost.add(s.load_seconds);
        parity_cost.add(s.parity_seconds);
        host_cost.add(s.sweep.host_seconds);
        device_cost.add(s.sweep.device_seconds);
        sweep_dispatches = s.sweep.dispatches;
        ++slots_done;
        printf("%s: %s, %llu comparisons (%llu differing), %llu path checks (%llu mismatches), %llu sweep unit failures, "
               "exception rate %.3f%% / %.3f%%; load %.1f ms, parity %.1f ms, host reference %.2f ms, sweep unit %.2f ms\n",
               name.c_str(), s.passed() ? "passed" : "FAILED", (unsigned long long)s.tally.comparisons,
               (unsigned long long)s.tally.differing, (unsigned long long)s.tally.path_checks,
               (unsigned long long)s.tally.path_mismatches, (unsigned long long)s.sweep_failures,
               100.0 * fx::exception_rate(s.projections[0].exception_bytes, s.projections[0].rows, s.projections[0].k),
               100.0 * fx::exception_rate(s.projections[1].exception_bytes, s.projections[1].rows, s.projections[1].k),
               s.load_seconds * 1e3, s.parity_seconds * 1e3, s.sweep.host_seconds * 1e3, s.sweep.device_seconds * 1e3);
        if (!s.passed()) {
            ++slots_failed;
            print_trace_summary(s.result);
            for (const auto &f : s.result.failures) {
                fprintf(stderr, "  FAIL %s projection %u stage %s index %llu: expected 0x%08x, actual 0x%08x (%s)\n", name.c_str(),
                        f.projection, f.stage.c_str(), (unsigned long long)f.index, f.expected_bits, f.actual_bits,
                        f.message.c_str());
            }
        }
    }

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
    for (size_t i = 0; i < sweep_failures.first.size(); ++i) {
        const fx::FullFailure &f = sweep_failures.first[i];
        fprintf(stderr, "  FAIL %s projection %d sweep unit %s %s element %llu: expected 0x%08x, actual 0x%08x (%s)\n",
                fx::target_name(f.target).c_str(), f.projection, f.comparison.c_str(), f.difference.stage.c_str(),
                (unsigned long long)f.difference.element, f.difference.expected_bits, f.difference.actual_bits, f.difference.text.c_str());
    }
    // The totals hold the sweep unit to the full sweep's counts: every output and path word of
    // every slot compared, none differing.
    const bool sweep_passed = sweep_failures.count == 0 && sweep_totals.passed(slots.size());
    const bool all_passed = slots_failed == 0 && sublayers_failed == 0 && sweep_passed;
    uint64_t sweep_path_checks = 0;
    for (const auto &path : sweep_totals.paths) {
        for (const auto &t : path) sweep_path_checks += t.checks;
    }

    printf("cost per slot over %u slots: load %.1f ms, host reference %.2f ms (%s the %.0f ms budget), sweep unit %.2f ms "
           "(%u dispatches); the full sweep of %llu slots compares the host reference on every slot and takes about %.0f s\n",
           load_cost.n, load_cost.mean() * 1e3, host_cost.mean() * 1e3, host_within_budget() ? "within" : "OVER",
           fx::kSweepHostReferenceBudgetMs, device_cost.mean() * 1e3, sweep_dispatches, (unsigned long long)full_slots,
           full_seconds());

    if (!run.persist(all_passed, "null", [&](bool) { return report_body(); })) return 1;

    if (all_passed) {
        printf("test_real [smoke]: PASS (%zu slots, %zu projections, %zu F11 kernel variants: %llu comparisons and %llu path "
               "checks without a difference, and %llu output and %llu path-word comparisons of the full sweep's unit; "
               "%zu sublayers of %zu main layers with recomputed routes: BF16 equals the host reference anchored at "
               "the device's sigmoid, SiLU and the sigmoid within %u ULP of the host's with flushed subnormals counting "
               "as equal; the traced F11 control and candidate runs equal the traced BF16 run at every stage, and the "
               "untraced F11 candidate run equals it at every BF16 stage and the output)\n",
               slots.size(), slots.size() * 2, f11_variants, (unsigned long long)total.comparisons,
               (unsigned long long)total.path_checks, (unsigned long long)sweep_totals.output_comparisons,
               (unsigned long long)sweep_path_checks,
               sublayers.size(), sublayers.size() / kSublayerInputs, kExpMaxUlp);
        return 0;
    }
    fprintf(stderr, "test_real [smoke]: FAILED (%zu of %zu slots, %zu of %zu sublayers, sweep unit totals %s)\n",
            slots_failed, slots.size(), sublayers_failed, sublayers.size(), sweep_passed ? "complete" : "INCOMPLETE OR DIFFERING");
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
    // The exp-stage figures cover the sublayers whose host comparison held, and are null when
    // there is none: an uncompared sublayer has measured nothing, and a differing one may have
    // measured a value no exp gives (fixtures::HostExpTally). Those are counted apart.
    fx::HostExpTally host_exp;
    for (const auto &s : r.sublayers) host_exp.add(s.result);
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
       << ", \"sublayers_host_compared\": " << host_exp.compared << ", \"sublayers_host_matched\": " << host_exp.matched
       << ", \"silu_max_ulp_vs_host\": " << json_count(host_exp.matched != 0, host_exp.silu_max_ulp)
       << ", \"sig_max_ulp_vs_host\": " << json_count(host_exp.matched != 0, host_exp.sig_max_ulp)
       << ", \"sig_rounds_apart\": " << json_count(host_exp.matched != 0, host_exp.sig_rounds_apart)
       << ", \"host_differing\": {\"sublayers\": " << host_exp.differing
       << ", \"silu_max_ulp_vs_host\": " << json_count(host_exp.differing != 0, host_exp.differing_silu_max_ulp)
       << ", \"sig_max_ulp_vs_host\": " << json_count(host_exp.differing != 0, host_exp.differing_sig_max_ulp)
       << ", \"sig_rounds_apart\": " << json_count(host_exp.differing != 0, host_exp.differing_sig_rounds_apart) << "},\n    ";
    write_sweep_totals(js, totals);
    js << "},\n  \"host_comparison_policy\": " << host_comparison_policy_json();
    js << ",\n  \"sweep_buffer_bytes\": " << r.buffer_bytes << ",\n  \"cost_per_slot_ms\": ";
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
        js << (i ? ",\n" : "\n") << "    " << full_failure_json(r.failures.first[i]);
    }
    js << "\n  ]\n";
}

int run_faults(const ModeRun &run, const std::string &name, fixtures::Fault fault) {
    namespace fx = fixtures;
    using fx::Fault;
    ComputeError err;
    std::ostringstream body;
    body << std::boolalpha << "  \"fault\": " << json_escape(name) << ", \"group\": \"main\", \"layer\": 0,\n";
    bool passed = true;
    std::string refusal;
    if (fault == Fault::kNone || fault == Fault::kOutputBit || fault == Fault::kException) {
        ValidatedExpertSlot slot;
        fx::SweepBuffers buffers;
        fx::CoverageLedger ledger;
        fx::SweepTotals totals;
        fx::FullFailures failures;
        fx::SweepChecks checks{ledger, totals, failures};
        fx::SweepSlotCost cost;
        fx::ProjectionProbe probe;
        probe.fault = fault;
        if (!load_and_validate_expert_slot(run.store, ExpertGroup::kMain, 0, 0, kQwen4SlotBytes, true, slot, err) ||
            !fx::alloc_sweep_buffers(run.disp, buffers, err) ||
            !fx::time_sweep_slot(run.disp, slot, run.global_exc,
                                 make_dense_bf16_vec(kQwen4HiddenSize, run.seed + 101ull, 1.0f),
                                 make_dense_bf16_vec(kQwen4MoeInter, run.seed + 202ull, 1.0f),
                                 buffers, cost, err, &checks, &probe)) {
            return run.fail_run("projection_probe", err.field, err.format(), 1);
        }
        refusal = probe.refusal;
        passed = refusal.empty() && !failures.count && totals.passed(1);
        const auto *first = failures.first.empty() ? nullptr : &failures.first.front();
        body << "  \"slot\": {\"expert\": " << slot.desc.expert << ", \"dispatches\": " << cost.dispatches
             << ", \"failure_count\": " << failures.count << ", \"f32_diffs\": " << totals.f32_diffs
             << ", \"bf16_diffs\": " << totals.bf16_diffs << ", \"nonfinite\": " << totals.nonfinite
             << ", \"projection\": " << (first ? std::to_string(first->projection) : "null")
             << ", \"comparison\": " << (first ? json_escape(first->comparison) : "null")
             << ", \"first_difference\": " << (first ? difference_json(first->difference) : "null");
        if (fault == Fault::kException) {
            body << ", \"exception\": {\"row\": " << probe.row << ", \"index\": " << probe.exception_index
                 << ", \"before\": " << unsigned(probe.original) << ", \"after\": " << unsigned(probe.altered) << "}";
        }
        body << "},\n";
    }

    if (fault != Fault::kException) {
        std::vector<fx::SublayerProbe> probes;
        if (fault == Fault::kPermutation || fault == Fault::kSwappedOffset || fault == Fault::kUnbound) {
            probes.emplace_back(fault, 1);
            if (fault == Fault::kPermutation) probes.emplace_back(fault, 4);
        } else {
            probes.emplace_back(fault);
        }
        const auto x = make_dense_bf16_vec(kQwen4HiddenSize, fx::sublayer_input_seed(run.seed, 0, 0), 1.0f);
        fx::RealSublayerResult sub;
        if (!fx::run_real_sublayer(run.disp, run.store, 0, run.global_exc, x, {true, &probes}, sub, err)) {
            return run.fail_run("sublayer_probe", err.field, err.format(), 1);
        }
        if (!sub.passed) {
            return run.fail_run("sublayer_baseline", "comparison", "clean layer 0 failed alongside the probe", 1);
        }
        body << "  \"expert_ids\": [";
        for (int i = 0; i < 8; ++i) body << (i ? ", " : "") << sub.expert_ids[i];
        body << "],\n  \"sublayers\": [";
        for (size_t i = 0; i < probes.size(); ++i) {
            const auto &p = probes[i];
            if (!p.refusal.empty()) refusal = p.refusal;
            passed = passed && p.refusal.empty() && !p.difference.found;
            body << (i ? ", " : "") << "{\"partner_rank\": " << p.partner << ", \"dispatches\": " << p.dispatches
                 << ", \"first_difference\": " << difference_json(p.difference);
            if (p.refusal.empty()) body << ", \"output_equal\": " << p.output_equal;
            else body << ", \"output_untouched\": " << p.output_untouched;
            body << "}";
        }
        body << "],\n";
    }
    std::ostringstream js;
    write_environment_json(js, run.spec, run.store, run.disp);
    js << body.str();
    const std::string error =
        passed            ? "null"
        : refusal.empty() ? R"({"stage":"comparison","field":"candidate","message":"candidate differs from BF16"})"
                          : "{\"stage\":\"dispatch\",\"field\":" + json_escape(refusal) + ",\"message\":\"candidate refused\"}";
    if (!run.persist(passed, error, [&](bool) { return last_field(js.str()); })) return 1;
    return passed ? 0 : 1;
}

int run_full(const ModeRun &run) {
    namespace fx = fixtures;
    const auto &es = run.store.catalog().expert_store;
    const auto want = fx::qwen4_pinned_coverage();
    const auto &part = run.header.part;
    FullRun r;
    for (const auto &layer : es.layers) r.layers.emplace_back(layer.group, layer.group_layer);
    ComputeError err;
    fx::CoverageLedger ledger;
    // A run that stops early reports what it compared so far, the failures it found and, from
    // the ledger as it stands, the first projection it had not covered yet.
    bool ledger_closed = false;
    const ProgressScope progress(run.progress, [&](bool) {
        if (part != "sublayers" && !ledger_closed) ledger.close(want, r.coverage, r.coverage_error);
        std::ostringstream js;
        write_environment_json(js, run.spec, run.store, run.disp);
        write_full_results(js, r, /*closed=*/false);
        return js.str();
    });
    if (part != "sublayers") {
        fx::SweepBuffers buffers;
        if (!fx::alloc_sweep_buffers(run.disp, buffers, err)) {
            return run.fail_run("alloc_sweep_buffers", err.field, err.format(), 1);
        }
        const auto ids = buffers.ids();
        r.buffer_bytes = buffers.allocated_bytes;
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
        ledger_closed = true;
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
    // The gate is closed only by a report that says the run passed: not by one whose other copy
    // could not be written.
    const bool persisted = run.persist(passed, "null", [&](bool says_passed) {
        std::ostringstream js;
        write_environment_json(js, run.spec, run.store, run.disp);
        write_full_results(js, r, closed && says_passed);
        return js.str();
    });
    if (!persisted) return 1;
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
    std::string fault_name;
    bool has_fault = false;
    std::string part = "all";
    std::string json_path;
    std::string runs_dir;
    uint64_t seed = 1;

    // Every argument is an option followed by its value. The first one that is not is kept and
    // refused below, once the report paths are known: the rest of the line is still read, so
    // that the refusal lands in the report the run was asked for. A value that starts with "--"
    // is the next option, not a value: taken as a value it would hide that option, and a report
    // path would become a file named after it. An option given twice, or with an empty value,
    // is refused too: the run would otherwise go on with a value that was not the one asked
    // for, or with a default where a value was asked for.
    std::string seed_text = "1";
    std::string arg_error, arg_error_field;
    const std::pair<const char *, std::string *> options[] = {
        {"--ckpt", &ckpt},       {"--f11", &f11},
        {"--f11res", &f11res},   {"--kernels", &kernels_path},
        {"--phase0-kernels", &phase0_kernels_path},
        {"--mode", &mode},       {"--part", &part},
        {"--fault", &fault_name},
        {"--seed", &seed_text},  {"--json", &json_path},
        {"--runs-dir", &runs_dir},
    };
    constexpr size_t kOptions = sizeof options / sizeof options[0];
    bool seen[kOptions] = {};
    const auto refuse = [&](const char *option, const std::string &why) {
        if (!arg_error.empty()) return;
        arg_error_field = option + 2;
        arg_error = "option " + std::string(option) + " " + why;
    };
    for (int i = 1; i < argc; ++i) {
        size_t o = kOptions;
        for (size_t j = 0; j < kOptions; ++j) {
            if (strcmp(argv[i], options[j].first) == 0) o = j;
        }
        if (o == kOptions) {
            if (arg_error.empty()) {
                arg_error_field = "arguments";
                // Only an option's name is repeated: anything else may be a path.
                arg_error = strncmp(argv[i], "--", 2) == 0 ? "unknown option '" + std::string(argv[i]) + "'"
                                                           : "argument " + std::to_string(i) + " is not an option";
            }
            continue;
        }
        if (options[o].second == &fault_name) has_fault = true;
        const bool repeated = seen[o];
        seen[o] = true;
        if (i + 1 >= argc || strncmp(argv[i + 1], "--", 2) == 0) {
            refuse(argv[i], "needs a value");
            continue;
        }
        const char *value = argv[++i];
        if (repeated) {
            refuse(options[o].first, "is given more than once");
        } else if (*value == '\0') {
            refuse(options[o].first, "needs a value that is not empty");
        } else {
            *options[o].second = value;
        }
    }
    if (arg_error.empty() && !parse_u64(seed_text, seed)) {
        arg_error_field = "seed";
        arg_error = "--seed takes a decimal number from 0 to 18446744073709551615";
    }

    RunHeader header;
    header.kind = mode == "faults" ? "real_checkpoint_faults" :
                  mode == "full" ? "real_checkpoint_full" :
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

    // The report an earlier run left at json_path goes first, before this run does anything:
    // whatever stops this run, that report cannot be read as its result. Later, json_path is
    // written once, at the end, and never removed: by then it may hold the report of another
    // run that shares it and ended meanwhile, and nothing in a report tells whether it is older
    // or newer than this run's.
    if (!json_path.empty() && unlink(json_path.c_str()) != 0 && errno != ENOENT) {
        fprintf(stderr, "FAIL [report]: the report an earlier run left at --json could not be removed (%s)\n",
                strerror(errno));
    }

    // From here on a run ends either in fail_run or in the full report of its mode. A report
    // that could not be written is a failure of its own, said apart from whatever the run found:
    // the run's own result is "passed" and "error", and "report_write" says which copies were
    // written. The copy in the runs directory is written first and is this run's own, so it can
    // be rewritten. json_path is written once, with what the runs directory's copy came to.
    ReportBody progress;
    const Persist persist = [&](bool passed, const std::string &error, const ReportBody &body) -> bool {
        const bool want_json = !json_path.empty(), want_runs = !runs_dir.empty();
        const auto render = [&](bool json_written, bool runs_written) {
            const bool written = json_written && runs_written;
            const bool says_passed = passed && written;
            const auto written_json = [](bool wanted, bool ok) { return wanted ? (ok ? "true" : "false") : "null"; };
            std::string js = header_json(header, says_passed);
            js += "  \"error\": ";
            if (passed && !written) {
                js += "{\"stage\": \"report\", \"field\": " + json_escape(json_written ? "runs_dir" : "json") +
                      ", \"message\": " +
                      json_escape(std::string("every comparison passed, but the copy of this report ") +
                                  (json_written ? "under --runs-dir" : "at --json") + " could not be written") +
                      "}";
            } else {
                js += error;
            }
            js += ",\n  \"report_write\": {\"json\": " + std::string(written_json(want_json, json_written)) +
                  ", \"runs_copy\": " + written_json(want_runs, runs_written) + "}";
            const std::string fields = body ? body(says_passed) : std::string();
            return js + (fields.empty() ? "\n" : ",\n" + fields) + "}\n";
        };
        const std::string complete = render(true, true);
        const std::string runs_file = runs_dir + "/" + header.run_id + "/" + report_name;
        const bool runs_ok = !want_runs || write_run_reports("", runs_dir, header.run_id, report_name, complete);
        if (!runs_ok) {
            if (want_json) write_run_reports(json_path, "", header.run_id, report_name, render(true, false));
            fprintf(stderr, "FAIL [report]: the copy of this run's report under --runs-dir could not be written\n");
            return false;
        }
        if (!want_json || write_run_reports(json_path, "", header.run_id, report_name, complete)) return true;
        // The runs directory's copy says every copy was written: it is rewritten to say which was
        // not, or removed when that fails too.
        if (want_runs && !write_run_reports("", runs_dir, header.run_id, report_name, render(false, true))) {
            unlink(runs_file.c_str());
        }
        fprintf(stderr, "FAIL [report]: this run's report could not be written to --json\n");
        return false;
    };
    // A run that stops early keeps, beside its error, what its mode reports of the work done so
    // far (progress), so that the comparisons that ran and the differences they found are not lost.
    const FailRun fail_run = [&](const char *stage, const std::string &field, const std::string &message, int exit_code) -> int {
        fprintf(stderr, "FAIL [%s]: %s\n", stage, message.c_str());
        const std::string error = "{\"stage\": " + json_escape(stage) + ", \"field\": " + json_escape(field) +
                                  ", \"message\": " + json_escape(redact.apply(message)) + "}";
        persist(false, error, [&](bool passed) {
            if (progress) return progress(passed);
            return header.mode == "full" ? std::string("  \"gate_closed\": false\n") : std::string();
        });
        return exit_code;
    };

    const char *const usage = "usage: test_real --ckpt DIR --f11 DIR --f11res DIR [--kernels FILE] "
                              "[--phase0-kernels FILE] [--mode sample|smoke|full|faults] [--fault NAME] "
                              "[--part all|projections|sublayers] "
                              "[--seed N] [--json FILE] [--runs-dir DIR]";
    if (!arg_error.empty()) {
        return fail_run("usage", arg_error_field, arg_error + "; " + usage, 2);
    }
    if (ckpt.empty() || f11.empty() || f11res.empty()) {
        return fail_run("usage", "", usage, 2);
    }
    if (mode != "sample" && mode != "smoke" && mode != "full" && mode != "faults") {
        return fail_run("mode", "mode", "unknown mode '" + mode + "' (use sample, smoke, full or faults)", 2);
    }
    fixtures::Fault fault = fixtures::Fault::kNone;
    if (mode == "faults" ? !fixtures::parse_fault(fault_name, fault) : has_fault) {
        return fail_run("usage", "fault", "use --mode faults with --fault none, output-bit, swapped-offset, "
                        "swapped-offset-unbound, altered-exception or rank-permutation", 2);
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

    if (mode == "faults") {
        return run_faults(ModeRun{header, json_path, runs_dir, report_name, fail_run, persist, progress, *disp, *store, global_exc_buf, spec, seed},
                          fault_name, fault);
    }
    if (mode == "full") {
        return run_full(ModeRun{header, json_path, runs_dir, report_name, fail_run, persist, progress, *disp, *store, global_exc_buf, spec, seed});
    }
    if (mode == "smoke") {
        return run_smoke(ModeRun{header, json_path, runs_dir, report_name, fail_run, persist, progress, *disp, *store, global_exc_buf, spec, seed});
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
    uint64_t target_packed_bytes[3] = {};
    uint64_t target_exc_bytes[3] = {};
    size_t experts_done = 0;
    fixtures::ParityTally sample_tally;

    // A run that stops early, at an expert or at the sublayer, reports the experts that
    // finished: their comparisons and the differences they found.
    const ProgressScope sample_progress(progress, [&](bool) {
        std::ostringstream js;
        write_environment_json(js, spec, *store, *disp);
        js << "  \"standalone\": {\"slots\": " << experts_done << ", \"slots_planned\": 3, \"packed_bytes\": "
           << total_packed_bytes << ", \"exception_bytes\": " << total_exc_bytes << "},\n";
        js << "  \"sublayer_smoke\": null,\n";
        js << "  \"expert_trace\": ";
        if (experts_done) write_expert_run_json(js, results[0], "  ");
        else js << "null";
        js << ",\n  \"additional_experts\": [";
        for (size_t i = 1; i < experts_done; ++i) {
            js << (i > 1 ? ",\n    " : "\n    ");
            write_expert_run_json(js, results[i], "    ");
        }
        js << (experts_done > 1 ? "\n  " : "") << "]\n";
        return js.str();
    });

    for (size_t ti = 0; ti < 3; ++ti) {
        const std::string target_name = std::string(expert_group_name(targets[ti].group)) + " L" +
                                        std::to_string(targets[ti].layer) + " E" + std::to_string(targets[ti].expert);
        ValidatedExpertSlot slot;
        if (!load_and_validate_expert_slot(*store, targets[ti].group, targets[ti].layer, targets[ti].expert,
                                           kQwen4SlotBytes, /*require_finite_weights=*/true, slot, cerr)) {
            return fail_run("load_expert_slot", cerr.field,
                            "load_and_validate_expert_slot (" + target_name + "): " + cerr.format(), 1);
        }
        target_packed_bytes[ti] = slot.desc.slot_range.length;
        target_exc_bytes[ti] = slot.desc.combined_exception_range.length;

        if (!run_single_expert_parity(*disp, slot, &global_exc_buf, x_ffn, x_down_indep,
                                      /*run_phase0_controls=*/true, /*require_finite_outputs=*/true,
                                      results[ti], cerr)) {
            return fail_run("single_expert_parity", cerr.field,
                            "run_single_expert_parity (" + target_name + "): " + cerr.format(), 1);
        }
        // As in the smoke run: a variant or a binding that was left out is not a pass, even
        // when the run recorded no failure for it.
        const fixtures::ParityTally tally = fixtures::tally_parity(results[ti]);
        const std::string gap = parity_coverage_gap(target_name, tally);
        if (!gap.empty()) return fail_run("sample_parity_coverage", "", gap, 1);
        sample_tally.comparisons += tally.comparisons;
        sample_tally.path_checks += tally.path_checks;
        total_packed_bytes += slot.desc.slot_range.length;
        total_exc_bytes += slot.desc.combined_exception_range.length;
        ++experts_done;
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

    // The slots the run read: the standalone targets and the sublayer's routed experts. A routed
    // expert that is also a standalone target is one slot and is counted once.
    uint32_t shared_slots = 0;
    uint64_t shared_packed_bytes = 0, shared_exc_bytes = 0;
    for (size_t ti = 0; ti < 3; ++ti) {
        if (targets[ti].group != ExpertGroup::kMain || targets[ti].layer != sub.layer) continue;
        for (uint32_t t = 0; t < 8; ++t) {
            if (sub.expert_ids[t] != targets[ti].expert) continue;
            ++shared_slots;
            shared_packed_bytes += target_packed_bytes[ti];
            shared_exc_bytes += target_exc_bytes[ti];
        }
    }
    const uint32_t unique_slots = 3u + 8u - shared_slots;
    // The F11 kernel variants each standalone and chained projection ran, the control included.
    size_t variants_min = SIZE_MAX, variants_max = 0;
    for (const auto &r : results) {
        for (const ProjectionParityTrace *t : {&r.standalone_gate_up, &r.standalone_down, &r.chained_down}) {
            variants_min = std::min(variants_min, t->variants.size() + 1);
            variants_max = std::max(variants_max, t->variants.size() + 1);
        }
    }

    std::ostringstream js;
    write_environment_json(js, spec, *store, *disp);
    // The union of the slots the run read. Up to schema 2 this section counted the three
    // standalone slots only.
    js << "  \"unique_coverage\": {\n";
    js << "    \"unique_slots\": " << unique_slots << ",\n";
    js << "    \"unique_projections\": " << 2u * unique_slots << ",\n";
    js << "    \"packed_bytes\": " << total_packed_bytes + sub.packed_bytes - shared_packed_bytes << ",\n";
    js << "    \"exception_bytes\": " << total_exc_bytes + sub.exception_bytes - shared_exc_bytes << ",\n";
    js << "    \"standalone\": {\"slots\": 3, \"projections\": 6, \"packed_bytes\": " << total_packed_bytes
       << ", \"exception_bytes\": " << total_exc_bytes << "},\n";
    js << "    \"sublayer_routed\": {\"slots\": 8, \"projections\": 16, \"packed_bytes\": " << sub.packed_bytes
       << ", \"exception_bytes\": " << sub.exception_bytes << ", \"slots_also_standalone\": " << shared_slots << "},\n";
    js << "    \"f11_variants_per_projection\": {\"min\": " << variants_min << ", \"max\": " << variants_max
       << ", \"projection_runs\": " << 3 * results.size() << "},\n";
    js << "    \"standalone_comparisons\": " << sample_tally.comparisons << ",\n";
    js << "    \"standalone_path_checks\": " << sample_tally.path_checks << ",\n";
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
    // The input of every run: make_dense_bf16_vec(length, seed, scale) of reference.h.
    js << "    \"input\": {\"generator\": \"make_dense_bf16_vec\", \"length\": " << x_sublayer.size()
       << ", \"seed\": " << seed + 303ull << ", \"seed_offset\": 303, \"scale\": 1.0},\n";
    js << "    \"router_dispatches\": " << sub.router_dispatches << ",\n";
    js << "    \"sublayer_dispatches\": " << sub.sublayer_dispatches << ",\n";
    // The kernels are the ones each run asked for: the kernel a dispatch resolved to is not
    // reported by the dispatcher.
    js << "    \"kernels_are\": \"requested\",\n";
    js << "    \"runs\": " << sublayer_runs_json(sub, "    ") << ",\n";
    js << "    \"dispatches_as_planned\": " << (sub.dispatches_as_planned ? "true" : "false") << ",\n";
    js << "    \"slot_layouts_as_planned\": " << (sub.slot_layouts_as_planned ? "true" : "false") << ",\n";
    js << "    \"plan_fault\": " << (sub.plan_fault.empty() ? "null" : json_escape(redact.apply(sub.plan_fault))) << ",\n";
    js << "    \"routes_same_in_every_run\": " << (sub.routes_same_in_every_run ? "true" : "false") << ",\n";
    js << "    \"trace_flags\": " << sub.trace_flags << ",\n";
    js << "    \"trace\": {\"f32\": " << ((sub.trace_flags & kMoeTraceF32) ? "true" : "false")
       << ", \"terms\": " << ((sub.trace_flags & kMoeTraceTerms) ? "true" : "false")
       << ", \"gated\": " << ((sub.trace_flags & kMoeTraceGated) ? "true" : "false") << "},\n";
    // scratch_bytes is one run without trace, as the last run used it.
    js << "    \"scratch_bytes\": " << sub.scratch_bytes << ",\n";
    js << "    \"traced_scratch_bytes\": " << sub.traced_scratch_bytes << ",\n";
    js << "    \"allocated_scratch_bytes\": " << sub.allocated_scratch_bytes << ",\n";
    js << "    \"routed_packed_bytes\": " << sub.packed_bytes << ",\n";
    js << "    \"routed_exception_bytes\": " << sub.exception_bytes << ",\n";
    js << "    \"gate_bf16\": " << json_escape(hex4_str(sub.gate_bf16)) << ",\n";
    js << "    \"sig_f32_bits\": " << json_escape(hex8_str(sub.sig_f32_bits)) << ",\n";
    // The exp stages were measured only when the host reference ran: null, not 0, without one.
    // silu_values counts the values that were measured, silu_values_expected the population.
    const bool exp_measured = sub.host_compared;
    js << "    \"sig_ulp_vs_host\": " << json_count(exp_measured, sub.exp_vs_host.sig_ulp) << ",\n";
    js << "    \"sig_rounds_apart_from_host\": "
       << (!exp_measured ? "null" : sub.exp_vs_host.sig_rounds_apart ? "true" : "false") << ",\n";
    js << "    \"silu_max_ulp_vs_host\": " << json_count(exp_measured, sub.exp_vs_host.silu_max_ulp) << ",\n";
    js << "    \"silu_values\": " << sub.silu_values << ",\n";
    js << "    \"silu_values_expected\": " << sub.silu_values_expected << ",\n";
    js << "    \"silu_values_beyond_bound\": " << json_count(exp_measured, sub.silu_values_beyond_bound) << ",\n";
    js << "    \"exp_max_ulp_allowed\": " << sub.exp_vs_host.max_ulp << ",\n";
    // What bf16_vs_host compares with. "No difference" is agreement with a host reference that
    // takes the device's sigmoid, within these bounds, not bit-exact independent parity.
    js << "    \"host_comparison_policy\": " << host_comparison_policy_json() << ",\n";
    // The same run against the host's own sigmoid. Informational: it does not enter "passed".
    js << "    \"unanchored_vs_host\": " << unanchored_json(sub, /*fields=*/false) << ",\n";
    js << "    \"nonfinite_outputs\": " << sub.nonfinite_outputs << ",\n";
    js << "    \"host_reference_error\": "
       << (sub.host_reference_error.empty() ? "null" : json_escape(redact.apply(sub.host_reference_error))) << ",\n";
    const std::vector<SubCheck> sub_checks = sublayer_checks(sub, "f11_dec4_vs_bf16");
    js << "    \"comparisons_ran\": {";
    for (size_t i = 0; i < sub_checks.size(); ++i) {
        js << (i ? ", " : "") << json_escape(sub_checks[i].key) << ": " << (sub_checks[i].ran ? "true" : "false");
    }
    js << "},\n";
    // null is "ran and found no difference". A comparison that did not run says so here too,
    // so that a reader of this object alone does not take it for one that matched.
    js << "    \"first_difference\": {";
    for (size_t i = 0; i < sub_checks.size(); ++i) {
        const SubCheck &c = sub_checks[i];
        js << (i ? ", " : "") << json_escape(c.key) << ": "
           << (c.difference->found ? json_escape(redact.apply(c.difference->text))
               : c.ran             ? std::string("null")
                                   : json_escape(redact.apply(not_run_text(c))));
    }
    js << "},\n";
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

    if (!persist(all_passed, "null", [&](bool) { return js.str(); })) {
        return 1;
    }

    if (all_passed) {
        const std::string variants = variants_min == variants_max
                                         ? std::to_string(variants_min)
                                         : std::to_string(variants_min) + " to " + std::to_string(variants_max);
        printf("test_real [%s]: PASS (3 standalone slots with 6 projections, %s F11 kernel variants on each of "
               "their %zu projection runs, %llu comparisons and %llu path checks, every one the runs make, without a "
               "difference, SiLU held to %u ULP of the host's, GPU exception paths match the row records; "
               "main L0 sublayer with recomputed routes [%s]: the traced F11 control and candidate runs equal the "
               "traced BF16 run at every stage, and the untraced F11 candidate run equals it at every BF16 stage and "
               "the output; BF16 equals the host reference anchored at the device's sigmoid, SiLU and the "
               "sigmoid within %u ULP of the host's with flushed subnormals counting as equal, %llu gated and %llu "
               "output words apart from the host's own sigmoid; %u unique slots read in all)\n",
               mode.c_str(), variants.c_str(), 3 * results.size(), (unsigned long long)sample_tally.comparisons,
               (unsigned long long)sample_tally.path_checks, kExpMaxUlp, sub_routes.c_str(), sub.exp_vs_host.max_ulp,
               (unsigned long long)sub.unanchored_gated_diffs, (unsigned long long)sub.unanchored_out_diffs,
               unique_slots);
        return 0;
    }
    fprintf(stderr, "test_real [%s]: FAILED\n", mode.c_str());
    return 1;
}
