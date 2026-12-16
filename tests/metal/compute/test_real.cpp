#pragma STDC FP_CONTRACT OFF

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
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
#include "real_sublayer.h"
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
        os << indent << "    {\"group\": " << json_escape(f.group)
           << ", \"layer\": " << f.layer
           << ", \"expert\": " << f.expert
           << ", \"rank\": " << f.rank
           << ", \"projection\": " << f.projection
           << ", \"stage\": " << json_escape(f.stage)
           << ", \"index\": " << f.index
           << ", \"expected_bits\": " << json_escape(hex8_str(f.expected_bits))
           << ", \"actual_bits\": " << json_escape(hex8_str(f.actual_bits))
           << ", \"message\": " << json_escape(f.message) << "}";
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

}  // namespace

int main(int argc, char **argv) {
    std::string ckpt;
    std::string f11;
    std::string f11res;
    std::string kernels_path = "kernels.metal";
    std::string phase0_kernels_path = "../../../metal/bench/phase0_kernels.metal";
    std::string mode = "sample";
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
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (strcmp(argv[i], "--runs-dir") == 0 && i + 1 < argc) runs_dir = argv[++i];
    }

    RunHeader header;
    header.kind = "real_checkpoint_sample";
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
    const std::string report_name = "phase2-real-" + mode_tag + ".json";

    // From here on a run ends either in fail_run or in the full report at the bottom. Both
    // overwrite the report at json_path, so a "passed" left by an earlier run cannot be read as
    // the result of a run that stopped early.
    auto fail_run = [&](const char *stage, const std::string &field, const std::string &message, int exit_code) -> int {
        fprintf(stderr, "FAIL [%s]: %s\n", stage, message.c_str());
        write_run_reports(json_path, runs_dir, header.run_id, report_name,
                          failure_report_json(header, stage, field, redact.apply(message)));
        return exit_code;
    };

    if (ckpt.empty() || f11.empty() || f11res.empty()) {
        return fail_run("usage", "",
                        "usage: test_real --ckpt DIR --f11 DIR --f11res DIR [--mode sample] [--seed N]", 2);
    }
    if (mode != "sample") {
        return fail_run("mode", "mode",
                        "mode '" + mode + "' is not implemented in P2.1/P2.2 (use MODE=sample; full sweep is P2.6)",
                        2);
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
    if (!fixtures::run_real_sublayer(*disp, *store, 0, global_exc_buf, x_sublayer, sub, cerr)) {
        return fail_run("sublayer", cerr.field, "run_real_sublayer (main L0): " + cerr.format(), 1);
    }
    std::string sub_routes;
    for (uint32_t t = 0; t < 8; ++t) sub_routes += (t ? " " : "") + std::to_string(sub.expert_ids[t]);
    printf("--- Sublayer: main L%u (passed=%s) routes [%s] gate=0x%04x ---\n", sub.layer, sub.passed ? "true" : "false",
           sub_routes.c_str(), sub.gate_bf16);
    printf("  exp stages vs host: silu_max_ulp=%u over %llu values, sig_ulp=%u (bound %u), sigmoid rounds %s\n",
           sub.exp_vs_host.silu_max_ulp, (unsigned long long)sub.silu_values, sub.exp_vs_host.sig_ulp,
           sub.exp_vs_host.max_ulp, sub.exp_vs_host.sig_rounds_apart ? "to another BF16 word than the host's" : "as the host's");
    printf("  staged %llu bytes from %llu store bytes in %.3f ms; %u + %u dispatches, %llu scratch bytes\n",
           (unsigned long long)sub.staged_bytes, (unsigned long long)sub.store_bytes_read, sub.stage_seconds * 1e3,
           sub.router_dispatches, sub.sublayer_dispatches, (unsigned long long)sub.scratch_bytes);
    const std::pair<const char *, const std::string *> sub_checks[] = {
        {"BF16 vs host reference", &sub.bf16_vs_host},
        {"F11 control kernels vs BF16", &sub.f11_control_vs_bf16},
        {"F11 dec4w_s0 / dec4b_s0 vs BF16", &sub.f11_dec4_vs_bf16},
    };
    for (const auto &c : sub_checks) {
        printf("  %s: %s\n", c.first, c.second->empty() ? "no difference" : c.second->c_str());
    }
    if (!sub.passed) all_passed = false;

    const auto &caps = disp->device_caps();
    const auto &settings = disp->compiler_settings();
    const auto &cat = store->catalog();

    std::ostringstream js;
    js << header_json(header, all_passed);
    js << "  \"error\": null,\n";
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
    js << "    \"first_difference\": {\"bf16_vs_host\": " << (sub.bf16_vs_host.empty() ? "null" : json_escape(sub.bf16_vs_host))
       << ", \"f11_control_vs_bf16\": " << (sub.f11_control_vs_bf16.empty() ? "null" : json_escape(sub.f11_control_vs_bf16))
       << ", \"f11_dec4_vs_bf16\": " << (sub.f11_dec4_vs_bf16.empty() ? "null" : json_escape(sub.f11_dec4_vs_bf16)) << "},\n";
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
