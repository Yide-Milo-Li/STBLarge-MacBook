#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cerrno>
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

// Whether the file at `path` holds exactly `text`.
bool file_holds(const std::string &path, const std::string &text) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    std::string got(text.size() + 1, '\0');
    const size_t n = fread(&got[0], 1, got.size(), f);
    fclose(f);
    return n == text.size() && got.compare(0, n, text) == 0;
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

    // Every argument is an option followed by its value. The first one that is not is kept and
    // refused below, once the report paths are known: the rest of the line is still read, so
    // that the refusal lands in the report the run was asked for.
    std::string seed_text = "1";
    std::string arg_error, arg_error_field;
    const std::pair<const char *, std::string *> options[] = {
        {"--ckpt", &ckpt},       {"--f11", &f11},
        {"--f11res", &f11res},   {"--kernels", &kernels_path},
        {"--phase0-kernels", &phase0_kernels_path},
        {"--mode", &mode},       {"--seed", &seed_text},
        {"--json", &json_path},  {"--runs-dir", &runs_dir},
    };
    for (int i = 1; i < argc; ++i) {
        std::string *value = nullptr;
        for (const auto &o : options) {
            if (strcmp(argv[i], o.first) == 0) value = o.second;
        }
        if (!value) {
            if (arg_error.empty()) {
                arg_error_field = "arguments";
                // Only an option's name is repeated: anything else may be a path.
                arg_error = strncmp(argv[i], "--", 2) == 0 ? "unknown option '" + std::string(argv[i]) + "'"
                                                           : "argument " + std::to_string(i) + " is not an option";
            }
            continue;
        }
        if (i + 1 >= argc) {
            if (arg_error.empty()) {
                arg_error_field = argv[i] + 2;
                arg_error = "option " + std::string(argv[i]) + " needs a value";
            }
            break;
        }
        *value = argv[++i];
    }
    if (arg_error.empty() && !parse_u64(seed_text, seed)) {
        arg_error_field = "seed";
        arg_error = "--seed takes a decimal number from 0 to 18446744073709551615";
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
    // A report that could not be written is a failure of its own, said apart from whatever the
    // run found. Either copy may be the one that failed. When json_path does not hold this
    // run's report, what it holds is an earlier run's and is removed: it is not this run's result.
    auto persist = [&](const std::string &text) -> bool {
        if (write_run_reports(json_path, runs_dir, header.run_id, report_name, text)) return true;
        bool stale_left = false;
        if (!json_path.empty() && !file_holds(json_path, text)) {
            stale_left = unlink(json_path.c_str()) != 0 && errno != ENOENT;
        }
        fprintf(stderr, "FAIL [report]: this run's report could not be written%s\n",
                stale_left ? "; the report of an earlier run is still in its place" : "");
        return false;
    };
    auto fail_run = [&](const char *stage, const std::string &field, const std::string &message, int exit_code) -> int {
        fprintf(stderr, "FAIL [%s]: %s\n", stage, message.c_str());
        persist(failure_report_json(header, stage, field, redact.apply(message)));
        return exit_code;
    };

    const char *const usage = "usage: test_real --ckpt DIR --f11 DIR --f11res DIR [--kernels FILE] "
                              "[--phase0-kernels FILE] [--mode sample] [--seed N] [--json FILE] [--runs-dir DIR]";
    if (!arg_error.empty()) {
        return fail_run("usage", arg_error_field, arg_error + "; " + usage, 2);
    }
    if (ckpt.empty() || f11.empty() || f11res.empty()) {
        return fail_run("usage", "", usage, 2);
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
    uint64_t target_packed_bytes[3] = {};
    uint64_t target_exc_bytes[3] = {};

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
        target_packed_bytes[ti] = slot.desc.slot_range.length;
        target_exc_bytes[ti] = slot.desc.combined_exception_range.length;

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
    // How the BF16 run is held against the host. Printed with the result, so that "no
    // difference" is not read as bit-exact agreement with an independent host.
    printf("  host reference: SiLU and the sigmoid within %u ULP of the host's, values that are both zero or "
           "subnormal counting as equal (a device may flush a subnormal); the gated vector and the output bit for "
           "bit from the device's FP32 sigmoid, not the host's; every other stage bit for bit\n",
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
               sub.unanchored_class.c_str(), sub.unanchored_first_difference.empty() ? "" : "; first: ",
               sub.unanchored_first_difference.c_str());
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
    // A comparison that did not run has no result: an empty difference is "no difference" only
    // for one that ran.
    struct SubCheck {
        const char *label;
        const char *key;
        bool ran;
        const std::string *difference;
        std::string not_run_because;
    };
    const SubCheck sub_checks[] = {
        {"BF16 vs host reference", "bf16_vs_host", sub.host_compared, &sub.bf16_vs_host, sub.host_reference_error},
        {"F11 control kernels vs BF16", "f11_control_vs_bf16", sub.f11_control_compared, &sub.f11_control_vs_bf16, ""},
        {"F11 dec4w_s0 / dec4b_s0 vs BF16", "f11_dec4_vs_bf16", sub.f11_dec4_compared, &sub.f11_dec4_vs_bf16, ""},
        {"F11 dec4w_s0 / dec4b_s0 without trace vs traced BF16", "untraced_vs_traced", sub.untraced_compared,
         &sub.untraced_vs_traced, ""},
    };
    const auto not_run_text = [](const SubCheck &c) {
        return std::string("not run") + (c.not_run_because.empty() ? "" : ": " + c.not_run_because);
    };
    for (const auto &c : sub_checks) {
        printf("  %s: %s\n", c.label,
               !c.ran ? not_run_text(c).c_str() : c.difference->empty() ? "no difference" : c.difference->c_str());
    }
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
    // The union of the slots the run read. Up to schema 2 reports without "standalone" this
    // section counted the three standalone slots only.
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
    js << "    \"runs\": [\n";
    for (int i = 0; i < fixtures::kRealRuns; ++i) {
        const bool traced = i < fixtures::kRealTracedRuns;
        js << "      {\"name\": " << json_escape(fixtures::kRealRunNames[i]) << ", \"traced\": " << (traced ? "true" : "false")
           << ", \"router_dispatches\": " << sub.run_router_dispatches[i]
           << ", \"sublayer_dispatches\": " << sub.run_sublayer_dispatches[i]
           << ", \"planned_sublayer_dispatches\": " << sub.run_planned_dispatches[i]
           << ", \"scratch_bytes\": " << (traced ? sub.traced_scratch_bytes : sub.scratch_bytes) << "}"
           << (i + 1 < fixtures::kRealRuns ? "," : "") << "\n";
    }
    js << "    ],\n";
    js << "    \"dispatches_as_planned\": " << (sub.dispatches_as_planned ? "true" : "false") << ",\n";
    js << "    \"slot_layouts_as_planned\": " << (sub.slot_layouts_as_planned ? "true" : "false") << ",\n";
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
    js << "    \"host_comparison_policy\": {\n";
    js << "      \"exp_stages\": [";
    for (size_t i = 0; i < fixtures::kExpStages.size(); ++i) js << (i ? ", " : "") << json_escape(fixtures::kExpStages[i]);
    js << "],\n";
    js << "      \"exp_stage_rule\": \"ulp_distance\",\n";
    js << "      \"exp_max_ulp_allowed\": " << sub.exp_vs_host.max_ulp << ",\n";
    js << "      \"flush_rule\": \"a device value and a host value that are both zero or subnormal are 0 ULP apart\",\n";
    js << "      \"sigmoid_anchor\": \"device_fp32_sigmoid\",\n";
    js << "      \"anchored_stages\": [\"gated_bf16\", \"out\"],\n";
    js << "      \"other_stages\": \"bit_exact\"\n";
    js << "    },\n";
    // The same run against the host's own sigmoid. Informational: it does not enter "passed".
    js << "    \"unanchored_vs_host\": ";
    if (sub.unanchored_compared) {
        js << "{\"affects_passed\": false, \"gated_diffs\": " << sub.unanchored_gated_diffs
           << ", \"out_diffs\": " << sub.unanchored_out_diffs << ", \"classification\": " << json_escape(sub.unanchored_class)
           << ", \"first_difference\": "
           << (sub.unanchored_first_difference.empty() ? "null" : json_escape(sub.unanchored_first_difference)) << "},\n";
    } else {
        js << "null,\n";
    }
    js << "    \"nonfinite_outputs\": " << sub.nonfinite_outputs << ",\n";
    js << "    \"host_reference_error\": "
       << (sub.host_reference_error.empty() ? "null" : json_escape(redact.apply(sub.host_reference_error))) << ",\n";
    js << "    \"comparisons_ran\": {";
    for (size_t i = 0; i < sizeof sub_checks / sizeof sub_checks[0]; ++i) {
        js << (i ? ", " : "") << json_escape(sub_checks[i].key) << ": " << (sub_checks[i].ran ? "true" : "false");
    }
    js << "},\n";
    // null is "ran and found no difference". A comparison that did not run says so here too,
    // so that a reader of this object alone does not take it for one that matched.
    js << "    \"first_difference\": {";
    for (size_t i = 0; i < sizeof sub_checks / sizeof sub_checks[0]; ++i) {
        const SubCheck &c = sub_checks[i];
        js << (i ? ", " : "") << json_escape(c.key) << ": "
           << (!c.ran ? json_escape(redact.apply(not_run_text(c)))
                      : c.difference->empty() ? "null" : json_escape(*c.difference));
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
    js << "}\n";

    if (!persist(js.str())) {
        return 1;
    }

    if (all_passed) {
        const std::string variants = variants_min == variants_max
                                         ? std::to_string(variants_min)
                                         : std::to_string(variants_min) + " to " + std::to_string(variants_max);
        printf("test_real [%s]: PASS (3 standalone slots with 6 projections, %s F11 kernel variants on each of "
               "their %zu projection runs, no difference at any stage with SiLU held to %u ULP of the host's, GPU "
               "exception paths match the row records; "
               "main L0 sublayer with recomputed routes [%s]: F11 equals BF16 at every stage, with and "
               "without trace; BF16 equals the host reference anchored at the device's sigmoid, SiLU and the "
               "sigmoid within %u ULP of the host's with flushed subnormals counting as equal, %llu gated and %llu "
               "output words apart from the host's own sigmoid; %u unique slots read in all)\n",
               mode.c_str(), variants.c_str(), 3 * results.size(), kExpMaxUlp, sub_routes.c_str(), sub.exp_vs_host.max_ulp,
               (unsigned long long)sub.unanchored_gated_diffs, (unsigned long long)sub.unanchored_out_diffs,
               unique_slots);
        return 0;
    }
    fprintf(stderr, "test_real [%s]: FAILED\n", mode.c_str());
    return 1;
}
