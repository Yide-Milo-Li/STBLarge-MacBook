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
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/weights/catalog.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/expert_single.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;

std::string json_escape(const std::string &s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    out += "\"";
    return out;
}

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

std::string utc_now_iso() {
    std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
    gmtime_r(&now, &tm_utc);
    char buf[32];
    strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return buf;
}

std::string make_run_id() {
    std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
    gmtime_r(&now, &tm_utc);
    char buf[32];
    strftime(buf, sizeof buf, "%Y%m%dT%H%M%SZ", &tm_utc);
    return std::string(buf) + "-" + std::to_string(static_cast<unsigned long>(getpid()));
}

bool atomic_write_text(const std::string &path, const std::string &text) {
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long>(getpid()));
    FILE *f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const bool ok = (fwrite(text.data(), 1, text.size(), f) == text.size()) && (fflush(f) == 0);
    if (fclose(f) != 0 || !ok) {
        unlink(tmp.c_str());
        return false;
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        return false;
    }
    return true;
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
    os << std::setprecision(8) << "[";
    for (size_t i = 0; i < bits.size(); ++i) {
        if (i) os << ", ";
        os << f32_from_bits(bits[i]);
    }
    os << "]";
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
    os << indent << "  \"decode_bounded_word_diffs\": " << t.decode_bounded_word_diffs << ",\n";
    os << indent << "  \"decode_global_word_diffs\": " << t.decode_global_word_diffs << ",\n";
    os << indent << "  \"decode_phase0_word_diffs\": " << t.decode_phase0_word_diffs << ",\n";
    os << indent << "  \"bf16_vs_ref_f32_diffs\": " << t.bf16_vs_ref_f32_diffs << ",\n";
    os << indent << "  \"bf16_vs_ref_bf16_diffs\": " << t.bf16_vs_ref_bf16_diffs << ",\n";
    os << indent << "  \"f11_bounded_vs_bf16_f32_diffs\": " << t.f11_bounded_vs_bf16_f32_diffs << ",\n";
    os << indent << "  \"f11_bounded_vs_bf16_bf16_diffs\": " << t.f11_bounded_vs_bf16_bf16_diffs << ",\n";
    os << indent << "  \"f11_global_vs_bf16_f32_diffs\": " << t.f11_global_vs_bf16_f32_diffs << ",\n";
    os << indent << "  \"f11_global_vs_bf16_bf16_diffs\": " << t.f11_global_vs_bf16_bf16_diffs << ",\n";
    os << indent << "  \"phase0_bf16_vs_view_f32_diffs\": " << t.phase0_bf16_vs_view_f32_diffs << ",\n";
    os << indent << "  \"phase0_f11_vs_bf16_f32_diffs\": " << t.phase0_f11_vs_bf16_f32_diffs << ",\n";
    os << indent << "  \"nonfinite_count\": " << t.nonfinite_count << ",\n";
    os << indent << "  \"slot_bytes_unchanged\": " << (t.slot_bytes_unchanged ? "true" : "false") << ",\n";
    os << indent << "  \"fp64_diag\": {\n";
    os << indent << "    \"max_abs_err\": " << std::scientific << std::setprecision(6) << t.fp64_diag.max_abs_err << ",\n";
    os << indent << "    \"max_rel_err\": " << t.fp64_diag.max_rel_err << ",\n";
    os << indent << "    \"l2_rel_err\": " << t.fp64_diag.l2_rel_err << ",\n";
    os << indent << "    \"max_abs_row\": " << t.fp64_diag.max_abs_row << ",\n";
    os << indent << "    \"max_rel_row\": " << t.fp64_diag.max_rel_row << ",\n";
    os << indent << "    \"nonfinite_count\": " << t.fp64_diag.nonfinite_count << "\n";
    os << indent << "  },\n" << std::defaultfloat;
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
    os << indent << "    \"silu_max_abs_err_vs_fp64\": " << std::scientific << std::setprecision(6) << r.chained_swiglu.silu_max_abs_err_vs_fp64 << std::defaultfloat << ",\n";
    os << indent << "    \"mid_f32_diffs_vs_host\": " << r.chained_swiglu.mid_f32_diffs_vs_host << ",\n";
    os << indent << "    \"mid_bf16_diffs_vs_host\": " << r.chained_swiglu.mid_bf16_diffs_vs_host << ",\n";
    os << indent << "    \"mid_f32_diffs_f11_vs_bf16\": " << r.chained_swiglu.mid_f32_diffs_f11_vs_bf16 << ",\n";
    os << indent << "    \"mid_bf16_diffs_f11_vs_bf16\": " << r.chained_swiglu.mid_bf16_diffs_f11_vs_bf16 << ",\n";
    os << indent << "    \"mid_bf16_diffs_f11_global_vs_bf16\": " << r.chained_swiglu.mid_bf16_diffs_f11_global_vs_bf16 << ",\n";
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
    printf("  down_chain [%dx%d] fp64_l2=%.3e out[0..3] f32_bits=[0x%08x, 0x%08x, 0x%08x, 0x%08x] bf16=[0x%04x, 0x%04x, 0x%04x, 0x%04x]\n",
           r.chained_down.rows, r.chained_down.k, r.chained_down.fp64_diag.l2_rel_err,
           r.chained_down.sample_f32_bits[0], r.chained_down.sample_f32_bits[1],
           r.chained_down.sample_f32_bits[2], r.chained_down.sample_f32_bits[3],
           r.chained_down.sample_bf16_words[0], r.chained_down.sample_bf16_words[1],
           r.chained_down.sample_bf16_words[2], r.chained_down.sample_bf16_words[3]);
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

    if (ckpt.empty() || f11.empty() || f11res.empty()) {
        fprintf(stderr, "usage: test_real --ckpt DIR --f11 DIR --f11res DIR [--mode sample] [--seed N]\n");
        return 2;
    }
    if (mode != "sample") {
        fprintf(stderr, "FAIL: mode '%s' is not implemented in P2.1/P2.2 (use MODE=sample; full sweep is P2.6)\n",
                mode.c_str());
        return 2;
    }

    const std::string run_id = make_run_id();
    const std::string started_utc = utc_now_iso();

    std::unique_ptr<WeightStore> store;
    Error werr;
    const ExpectedSpec spec = qwen4_moe_production_spec();
    if (!WeightStore::open(ckpt, StorePaths{f11, f11res}, spec, store, werr) || !store) {
        fprintf(stderr, "FAIL: WeightStore::open failed: %s\n", werr.format().c_str());
        return 1;
    }

    std::unique_ptr<Dispatcher> disp;
    ComputeError cerr;
    if (!Dispatcher::create(kernels_path, phase0_kernels_path, disp, cerr) || !disp) {
        fprintf(stderr, "FAIL: Dispatcher::create failed: %s\n", cerr.format().c_str());
        return 1;
    }

    SourceGateCheckResult gate_check;
    if (!validate_qwen4_source_gates(*store, 0, gate_check, cerr)) {
        fprintf(stderr, "FAIL: validate_qwen4_source_gates failed: %s\n", cerr.format().c_str());
        return 1;
    }
    printf("Source lookup PASS: %s (%dx%d, shard=%s, nonfinite=%u), %s (%dx%d, shard=%s, nonfinite=%u)\n",
           gate_check.router_tensor.c_str(), gate_check.router_rows, gate_check.router_k,
           gate_check.router_shard.c_str(), gate_check.router_nonfinite,
           gate_check.shared_gate_tensor.c_str(), gate_check.shared_gate_rows, gate_check.shared_gate_k,
           gate_check.shared_gate_shard.c_str(), gate_check.shared_gate_nonfinite);

    // Load the entire global exc.bin + 8 zero bytes of f11::kSlack.
    const auto &es = store->catalog().expert_store;
    if (es.layers.empty() || es.layers[0].projections.empty()) {
        fprintf(stderr, "FAIL: empty expert store\n");
        return 1;
    }

    ExpertDescriptor probe_slot;
    if (!store->locate_expert(ExpertGroup::kMain, 0, 0, probe_slot, werr)) {
        fprintf(stderr, "FAIL: locate_expert probe failed: %s\n", werr.format().c_str());
        return 1;
    }
    const ByteRange full_exc_range{probe_slot.combined_exception_range.file_id, 0ull, es.esc_total};
    DeviceBuffer global_exc_buf;
    const uint64_t g_alloc_bytes = es.esc_total + f11::kSlack;
    if (!disp->alloc_shared(g_alloc_bytes, global_exc_buf, cerr)) {
        fprintf(stderr, "FAIL: alloc global exc.bin (%llu bytes) failed: %s\n",
                (unsigned long long)g_alloc_bytes, cerr.format().c_str());
        return 1;
    }
    memset(global_exc_buf.contents(), 0, g_alloc_bytes);
    if (!store->read_into(full_exc_range, static_cast<uint8_t *>(global_exc_buf.contents()), es.esc_total, werr)) {
        fprintf(stderr, "FAIL: reading global exc.bin failed: %s\n", werr.format().c_str());
        return 1;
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
        ValidatedExpertSlot slot;
        if (!load_and_validate_expert_slot(*store, targets[ti].group, targets[ti].layer, targets[ti].expert,
                                           kQwen4SlotBytes, /*require_finite_weights=*/true, slot, cerr)) {
            fprintf(stderr, "FAIL: load_and_validate_expert_slot (%s L%u E%u): %s\n",
                    expert_group_name(targets[ti].group), targets[ti].layer, targets[ti].expert,
                    cerr.format().c_str());
            return 1;
        }
        total_packed_bytes += slot.desc.slot_range.length;
        total_exc_bytes += slot.desc.combined_exception_range.length;

        if (!run_single_expert_parity(*disp, slot, &global_exc_buf, x_ffn, x_down_indep,
                                      /*run_phase0_controls=*/true, /*require_finite_outputs=*/true,
                                      results[ti], cerr)) {
            fprintf(stderr, "FAIL: run_single_expert_parity (%s L%u E%u): %s\n",
                    expert_group_name(targets[ti].group), targets[ti].layer, targets[ti].expert,
                    cerr.format().c_str());
            return 1;
        }
        print_trace_summary(results[ti]);
        if (!results[ti].passed) all_passed = false;
    }

    const auto &caps = disp->device_caps();
    const auto &settings = disp->compiler_settings();
    const auto &cat = store->catalog();

    std::ostringstream js;
    js << "{\n";
    js << "  \"schema_version\": 1,\n";
    js << "  \"kind\": \"real_checkpoint_sample\",\n";
    js << "  \"run_id\": " << json_escape(run_id) << ",\n";
    js << "  \"started_utc\": " << json_escape(started_utc) << ",\n";
    js << "  \"finished_utc\": " << json_escape(utc_now_iso()) << ",\n";
    js << "  \"status\": " << json_escape(all_passed ? "passed" : "failed") << ",\n";
    js << "  \"passed\": " << (all_passed ? "true" : "false") << ",\n";
    js << "  \"mode\": " << json_escape(mode) << ",\n";
    js << "  \"seed\": " << seed << ",\n";
#ifdef STBL_REPO_REVISION
    js << "  \"repo_revision\": " << json_escape(STBL_REPO_REVISION) << ",\n";
#else
    js << "  \"repo_revision\": \"unknown\",\n";
#endif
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

    const std::string json_text = js.str();
    if (!json_path.empty()) {
        if (!atomic_write_text(json_path, json_text)) {
            fprintf(stderr, "FATAL: failed writing JSON report\n");
            return 1;
        }
    }
    if (!runs_dir.empty()) {
        const std::string rdir = runs_dir + "/" + run_id;
        mkdir(runs_dir.c_str(), 0755);
        mkdir(rdir.c_str(), 0755);
        if (!atomic_write_text(rdir + "/phase2-real-" + mode + ".json", json_text)) {
            fprintf(stderr, "FATAL: failed writing versioned JSON report\n");
            return 1;
        }
    }

    if (all_passed) {
        printf("test_real [%s]: PASS (3 real slots, 6 unique projections, 0 diffs across all stages)\n",
               mode.c_str());
        return 0;
    }
    fprintf(stderr, "test_real [%s]: FAILED\n", mode.c_str());
    return 1;
}
