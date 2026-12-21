#pragma STDC FP_CONTRACT OFF

// Phase 2.7 kernel selection benchmark runner.
// Everything Metal goes through stbl::metal::compute::Dispatcher; host OS/power/thermal
// queries go through tests/metal/compute/host_env.mm. Legacy phase2_bench.mm remains
// untouched for Phase 2.3 variant screening.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "metal/compute/benchmark_lock.h"
#include "core/f11_format.h"
#include "host_env.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "metal/weights/catalog.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/expert_single.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/resident_stage.h"
#include "models/qwen4_moe/metal/routed_experts.h"
#include "real_coverage.h"
#include "report.h"
#include "selection_output.h"
#include "selection_contract.h"
#include "selection_schedule.h"
#include "selection_measure.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::metal::compute::selection;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;

struct ProvenanceState {
    uint64_t run = 1;
    std::string run_order = "forward";
    bool interrupted = false;
    ToolchainInfo toolchain;
    QualificationIdentity identity;
    HostEnvironment host;
    bool expert_store_open = false;
    bool resident_store_open = false;
    std::string expert_tag;
    std::string resident_tag;
    std::string kernel_sha256;
    bool has_device = false;
    DeviceCapabilities device_caps;
    CompilerSettings compiler_settings;
    std::string manifest = "null";
    std::vector<PoolReport> pools;
    std::vector<std::string> observations;
};

std::string render_selection_run_report(const RunHeader &header,
                                        bool says_passed,
                                        const std::string &error_json,
                                        const std::string &report_write_json,
                                        const ProvenanceState &prov) {
    std::ostringstream js;
    js << header_json(header, says_passed);
    js << "  \"error\": " << error_json << ",\n";
    js << "  \"report_write\": " << report_write_json << ",\n";
    js << "  \"run\": " << prov.run << ",\n";
    js << "  \"run_order\": " << json_escape(prov.run_order) << ",\n";
    js << "  \"interrupted\": " << (prov.interrupted ? "true" : "false") << ",\n";
    js << "  \"build\": {\"toolchain\": " << toolchain_json(prov.toolchain) << "},\n";
    js << "  \"qualification_identity\": " << prov.identity.json() << ",\n";
    js << "  \"host\": " << host_environment_json(prov.host) << ",\n";
    js << "  \"stores\": {"
       << "\"expert_store_open\": " << (prov.expert_store_open ? "true" : "false")
       << ", \"resident_store_open\": " << (prov.resident_store_open ? "true" : "false")
       << ", \"expert_tag\": " << (prov.expert_tag.empty() ? "null" : store_tag_json(prov.expert_tag))
       << ", \"resident_tag\": " << (prov.resident_tag.empty() ? "null" : store_tag_json(prov.resident_tag))
       << "},\n";
    js << "  \"kernel_sha256\": " << (prov.kernel_sha256.empty() ? "null" : json_escape(prov.kernel_sha256)) << ",\n";
    if (prov.has_device) {
        js << "  \"device\": {"
           << "\"name\": " << json_escape(prov.device_caps.name)
           << ", \"thread_execution_width\": " << prov.device_caps.thread_execution_width
           << ", \"max_total_threads_per_threadgroup\": " << prov.device_caps.max_total_threads_per_threadgroup
           << ", \"max_threadgroup_memory_bytes\": " << prov.device_caps.max_threadgroup_memory_bytes
           << ", \"max_buffer_length_bytes\": " << prov.device_caps.max_buffer_length_bytes
           << ", \"has_unified_memory\": " << (prov.device_caps.has_unified_memory ? "true" : "false")
           << "},\n";
        js << "  \"compiler_settings\": {"
           << "\"language_version\": " << json_escape(prov.compiler_settings.language_version)
           << ", \"math_mode\": " << json_escape(prov.compiler_settings.math_mode)
           << ", \"math_floating_point_functions\": "
           << json_escape(prov.compiler_settings.math_floating_point_functions)
           << ", \"fast_math_enabled\": " << (prov.compiler_settings.fast_math_enabled ? "true" : "false")
           << "},\n";
    } else {
        js << "  \"device\": null,\n";
        js << "  \"compiler_settings\": null,\n";
    }
    js << "  \"workload_manifest\": " << prov.manifest << ",\n";
    js << "  \"pools\": ";
    if (prov.pools.empty()) js << "null";
    else {
        js << "[";
        for (size_t i = 0; i < prov.pools.size(); ++i) js << (i ? "," : "") << prov.pools[i].json();
        js << "]";
    }
    js << ",\n";
    js << "  \"observations\": [";
    for (size_t i = 0; i < prov.observations.size(); ++i) {
        js << (i ? ",\n    " : "\n    ") << prov.observations[i];
    }
    js << (prov.observations.empty() ? "" : "\n  ") << "]\n";
    js << "}\n";
    return js.str();
}

// Verify SUBLAYER_SRCS and expert_single linkage by checking Qwen4 layout invariants.
bool verify_qwen4_layout_contract(uint64_t &routed_bytes,
                                  uint64_t &sublayer_bytes,
                                  uint64_t &resident_bytes,
                                  std::string &err) {
    ComputeError cerr;
    RoutedScratchLayout routed_layout;
    if (!routed_scratch_layout(kQwen4RoutedShape, kRoutedTraceNone, routed_layout, cerr)) {
        err = "routed_scratch_layout failed: " + cerr.format();
        return false;
    }
    MoeSublayerLayout sub_layout;
    if (!moe_sublayer_layout(kQwen4MoeSublayerShape, kMoeTraceNone, sub_layout, cerr)) {
        err = "moe_sublayer_layout failed: " + cerr.format();
        return false;
    }
    LayerResidentOffsets res_offsets;
    if (!layer_resident_offsets(kQwen4MoeSublayerShape, res_offsets, cerr)) {
        err = "layer_resident_offsets failed: " + cerr.format();
        return false;
    }
    routed_bytes = routed_layout.total_bytes;
    sublayer_bytes = sub_layout.total_bytes;
    resident_bytes = res_offsets.total_bytes;
    return true;
}

// Use the device's BF16 control for isolated down inputs. Its SiLU can
// round differently from the host under the Phase 2 numerical contract.
std::string device_manifest(const Dispatcher &disp, const WeightStore &store, const std::string &archive,
                            SelectionManifest &groups) {
    DeviceBuffer weights, x, gate_up, mid;
    ComputeError err;
    if (!disp.alloc_shared(kGateUpRawBytes, weights, err) || !disp.alloc_shared(2 * kGateUpK, x, err) ||
        !disp.alloc_shared(2 * kGateUpRows, gate_up, err) || !disp.alloc_shared(2 * kDownK, mid, err)) {
        return err.format();
    }
    ProjectionView projection;
    projection.rows = kGateUpRows;
    projection.k = kGateUpK;
    projection.weights = weights.slice(0, kGateUpRawBytes);
    projection.input = x.slice(0, 2 * kGateUpK);
    projection.output_bf16 = gate_up.slice(0, 2 * kGateUpRows);
    SwiGluView swiglu;
    swiglu.inter = kDownK;
    swiglu.gate_up_bf16 = projection.output_bf16;
    swiglu.mid_bf16 = mid.slice(0, 2 * kDownK);
    const auto control = [&](const std::vector<uint16_t> &w, const std::vector<uint16_t> &input,
                             std::vector<uint16_t> &output) -> std::string {
        memcpy(weights.contents(), w.data(), kGateUpRawBytes);
        memcpy(x.contents(), input.data(), 2 * kGateUpK);
        if (!disp.run_gemv(projection, {&weights, nullptr, &x, &gate_up}, err)) return err.format();
        const auto *y = static_cast<const uint16_t *>(gate_up.contents());
        if (!std::all_of(y, y + kGateUpRows, bf16_is_finite)) return "nonfinite BF16 gate/up result";
        if (!disp.run_swiglu(swiglu, {&gate_up, &mid}, err)) return err.format();
        const auto *words = static_cast<const uint16_t *>(mid.contents());
        output.assign(words, words + kDownK);
        if (!std::all_of(output.begin(), output.end(), bf16_is_finite)) return "nonfinite BF16 down input";
        return "";
    };
    return build_selection_manifest(store, archive, groups, control);
}

}  // namespace

int main(int argc, char **argv) {
    stbl::metal::BenchmarkLock benchmark_lock;
    if (!benchmark_lock.acquire()) return 75;
    std::string ckpt, f11, f11res, kernels_path = "kernels.metal", json_path, runs_dir;
    std::string run_text = "1", order_text, seed_text = "1", mode = "benchmark";
    std::string archive_path = "../../../docs/metal/phase2.6-m5pro-full.json";

    const std::vector<std::pair<const char *, std::string *>> options = {
        {"--ckpt", &ckpt},
        {"--f11", &f11},
        {"--f11res", &f11res},
        {"--kernels", &kernels_path},
        {"--run", &run_text},
        {"--mode", &mode},
        {"--order", &order_text},
        {"--seed", &seed_text},
        {"--json", &json_path},
        {"--runs-dir", &runs_dir},
        {"--route-archive", &archive_path},
    };
    const StrictArgResult arg_res = StrictArgParser::parse(argc, argv, options);

    RunHeader header;
    header.schema_version = kSelectionSchemaVersion;
    header.payload_version = kSelectionPayloadVersion;
    header.kind = kKindSelectionRun;
    header.run_id = make_fresh_run_id();
    header.started_utc = utc_now_iso();
#ifdef STBL_REPO_REVISION
    header.repo_revision = STBL_REPO_REVISION;
#else
    header.repo_revision = "unknown";
#endif

    ProvenanceState prov;
    prov.toolchain = current_toolchain_info();
    prov.host = capture_host_environment_start();

    PathRedactor redact;
    redact.add(ckpt, "<ckpt>");
    redact.add(f11, "<f11>");
    redact.add(f11res, "<f11res>");
    redact.add(kernels_path, "<kernels>");
    redact.add(json_path, "<json>");
    redact.add(runs_dir, "<runs-dir>");
    redact.add(archive_path, "<route-archive>");
    redact.add_cwd_and_home();

    const std::vector<std::string> inputs = {ckpt, f11, f11res, kernels_path, archive_path};
    LatestReport latest(json_path, header.run_id);
    bool conflict = false;
    const bool claimed = latest.prepare(inputs, arg_res, runs_dir, conflict);

    std::string usage_field = arg_res.error_field;
    std::string usage_error = arg_res.error_message;
    const bool valid_run = parse_u64_strict(run_text, prov.run) && prov.run != 0;
    prov.run_order = (prov.run % 2 == 1) ? "forward" : "reverse";
    if (usage_error.empty()) {
        if (mode != "benchmark" && mode != "preflight") {
            usage_field = "mode";
            usage_error = "--mode must be benchmark or preflight";
        } else if (!valid_run) {
            usage_field = "run";
            usage_error = "--run takes a decimal integer >= 1";
        } else if (!parse_u64_strict(seed_text, header.seed) || header.seed != 1) {
            usage_field = "seed";
            usage_error = "the selection route reference requires --seed 1";
        } else if (ckpt.empty() || f11.empty() || f11res.empty()) {
            usage_field = "";
            usage_error =
                "usage: phase2_bench_select --ckpt DIR --f11 DIR --f11res DIR [--kernels FILE] "
                "[--mode preflight|benchmark] [--run N] [--order forward|reverse] [--seed 1] "
                "[--route-archive FILE] [--json FILE] [--runs-dir DIR]";
        } else if (!order_text.empty() && order_text != prov.run_order) {
            usage_field = "order";
            usage_error = "--order must be forward for odd runs and reverse for even runs";
        }
    }

    const bool preflight = mode == "preflight";
    if (preflight) header.kind = "f11_kernel_selection_preflight";
    header.mode = preflight ? "preflight" : "run" + std::to_string(prov.run);
    const std::string report_name = preflight ? "phase2-selection-pools.json" :
        "phase2-bench-select-run" + std::to_string(prov.run) + ".json";

    auto fail_run = [&](const char *stage, const std::string &field, const std::string &message, int code) -> int {
        capture_host_environment_end(prov.host);
        header.finished_utc = utc_now_iso();
        // Store and driver diagnostics may contain paths other than the arguments.
        const auto detail = redact.apply(message);
        const bool safe = detail.find_first_of("/\\") == std::string::npos &&
                          stbl::metal::compute::json_strict::detail::valid_utf8(detail);
        const auto diagnostic = safe ? detail : std::string(stage) + " failed (diagnostic redacted)";
        fprintf(stderr, "FAIL [%s]: %s\n", stage, diagnostic.c_str());
        const std::string err_json = "{\"stage\": " + json_escape(stage) +
                                     ", \"field\": " + json_escape(safe_identifier(field) ? field : "") +
                                     ", \"message\": " + json_escape(diagnostic) + "}";
        ReportWriteStatus ws;
        persist_two_copy_report(
            latest, runs_dir, header.run_id, report_name, /*run_passed=*/false, err_json,
            [&](bool says_passed, const std::string &eff_err, const std::string &rw_json) {
                return render_selection_run_report(header, says_passed, eff_err, rw_json, prov);
            },
            ws);
        return code;
    };

    if (!usage_error.empty()) {
        return fail_run("usage", usage_field, usage_error, 2);
    }

    if (conflict) return fail_run("usage", "json", "output conflicts with a protected input or archive", 2);
    if (!claimed) return fail_run("report", "json", "could not claim the latest report", 1);

    // Validate kernel file existence and SHA-256 on the host before invoking Metal or WeightStore.
    std::string kernel_bytes, read_err;
    if (!read_file_bytes(kernels_path, kernel_bytes, read_err)) {
        return fail_run("dispatcher_create", "kernels_path", read_err, 1);
    }
    if (kernel_bytes.empty()) {
        return fail_run("dispatcher_create", "kernels_path", "kernel source is empty: " + kernels_path, 1);
    }
    prov.kernel_sha256 = sha256_hex(kernel_bytes);
    prov.observations.push_back(
        "{\"kind\": \"kernel_source_read\", \"kernel_sha256\": " + json_escape(prov.kernel_sha256) + "}");

    // Open both expert and resident stores through the production WeightStore path.
    std::unique_ptr<WeightStore> store;
    Error werr;
    const ExpectedSpec spec = qwen4_moe_production_spec();
    if (!WeightStore::open(ckpt, StorePaths{f11, f11res}, spec, store, werr, &header.checkpoint) || !store) {
        return fail_run("weight_store_open", werr.field, "WeightStore::open failed: " + werr.format(), 1);
    }
    std::string inv_err;
    if (!validate_pinned_checkpoint_revision(header.checkpoint, inv_err)) {
        return fail_run("weight_store_open", "source_revision", inv_err, 1);
    }
    const auto &cat = store->catalog();
    if (!cat.has_expert_store || !cat.has_resident_store) {
        return fail_run("weight_store_open", "stores", "both expert and resident stores must be open", 1);
    }
    prov.expert_store_open = true;
    prov.resident_store_open = true;
    prov.expert_tag = cat.expert_store.tag;
    prov.resident_tag = cat.resident_store.tag;
    if (!capture_qualification_identity(cat, prov.identity)) {
        return fail_run("provenance", "qualification_identity", "cannot fingerprint the build or stores", 1);
    }

    const std::string cov_diff = fixtures::coverage_difference(
        fixtures::qwen4_pinned_coverage(), fixtures::coverage_of_catalog(cat.expert_store));
    if (!cov_diff.empty()) {
        return fail_run("coverage", "expert_store", "unexpected checkpoint coverage: " + cov_diff, 1);
    }
    prov.observations.push_back(
        "{\"kind\": \"stores_opened\", \"expert_slots\": " +
        std::to_string(cat.expert_store.layers.size() * cat.expert_store.experts) +
        ", \"resident_entries\": " + std::to_string(cat.resident_store.entries.size()) +
        ", \"global_exception_bytes\": " + std::to_string(cat.expert_store.esc_total) + "}");

    uint64_t routed_bytes = 0, sublayer_bytes = 0, resident_bytes = 0;
    if (!verify_qwen4_layout_contract(routed_bytes, sublayer_bytes, resident_bytes, inv_err)) {
        return fail_run("layout_contract", "shape", inv_err, 1);
    }
    prov.observations.push_back(
        "{\"kind\": \"qwen4_layout_verified\", \"slot_bytes\": " + std::to_string(kQwen4SlotBytes) +
        ", \"routed_scratch_bytes\": " + std::to_string(routed_bytes) +
        ", \"sublayer_scratch_bytes\": " + std::to_string(sublayer_bytes) +
        ", \"layer_resident_bytes\": " + std::to_string(resident_bytes) + "}");

    // Initialize Metal dispatcher with exact production settings.
    std::unique_ptr<Dispatcher> disp;
    ComputeError cerr;
    if (!Dispatcher::create(kernels_path, "", disp, cerr) || !disp) {
        return fail_run("dispatcher_create", cerr.field, "Dispatcher::create failed: " + cerr.format(), 1);
    }
    prov.has_device = true;
    prov.device_caps = disp->device_caps();
    prov.compiler_settings = disp->compiler_settings();
    if (!validate_required_metal_settings(prov.compiler_settings, inv_err)) {
        return fail_run("metal_settings", "compiler_settings", inv_err, 1);
    }
    if (prov.compiler_settings.kernel_sha256 != prov.kernel_sha256) {
        return fail_run("metal_settings", "kernel_sha256", "dispatcher kernel_sha256 mismatch", 1);
    }
    prov.observations.push_back("{\"kind\": \"dispatcher_initialized\", \"metal_settings_verified\": true}");

    std::string archive;
    if (!read_file_bytes(archive_path, archive, read_err)) return fail_run("manifest", "route_archive", read_err, 1);
    SelectionManifest groups;
    inv_err = device_manifest(*disp, *store, archive, groups);
    if (!inv_err.empty()) return fail_run("manifest", "groups", inv_err, 1);
    const bool reverse = prov.run_order == "reverse";
    const auto log = selection_schedule(reverse);
    ScheduleAudit audit;
    inv_err = audit_schedule(groups, log, reverse, audit);
    if (!inv_err.empty()) return fail_run("manifest", "schedule", inv_err, 1);
    const auto order_hash = schedule_sha256(log);
    prov.manifest =
        workload_manifest_json(groups, audit, reverse ? schedule_sha256(selection_schedule(false)) : order_hash);
    prov.observations.push_back(
        "{\"kind\":\"schedule_dry_run\",\"down_input_control\":\"metal_bf16\",\"planned_events\":" +
        std::to_string(audit.measured) + ",\"warmup_events\":" + std::to_string(audit.warmup) +
        ",\"order_sha256\":" + json_escape(order_hash) + "}");

    SelectionLog completed;
    for (size_t n = 0; n < kNumRequiredPools; ++n) {
        const auto kind = static_cast<PoolKind>(reverse ? kNumRequiredPools - n - 1 : n);
        auto &result = prov.pools.emplace_back(kind);
        fprintf(stderr, "Preloading %s\n", pool_name(kind));
        SelectionPool pool;
        try {
            inv_err = preload_pool(*disp, *store, groups, pool, result);
            if (inv_err.empty() && result.resident_crc != prov.pools.front().resident_crc) {
                result.operation = "residents";
                inv_err = "resident bytes changed between distributions";
            }
            if (inv_err.empty()) inv_err = qualify_pool(*disp, pool, groups, result);
        } catch (const std::bad_alloc &) {
            result.memory_check();
            return fail_run("allocation", pool_name(kind), "pool memory allocation failed", 1);
        }
        if (!inv_err.empty())
            return fail_run(result.operation == "memory" ? "allocation" : "exactness", pool_name(kind), inv_err, 1);
        result.qualified = true;
        fprintf(stderr, "PASS %s: %u slots, %u bindings, %u groups\n", pool_name(kind), result.slots, result.bindings,
                result.groups);
        if (preflight) continue;
        try {
            inv_err = measure_pool(*disp, pool, groups, reverse, result, completed);
        } catch (const std::bad_alloc &) {
            return fail_run("allocation", pool_name(kind), "timing memory allocation failed", 1);
        }
        if (!inv_err.empty())
            return fail_run(result.operation == "memory" ? "allocation" : "timing", pool_name(kind), inv_err, 1);
    }
    if (!preflight) {
        ScheduleAudit actual;
        inv_err = audit_schedule(groups, completed, reverse, actual);
        if (!inv_err.empty()) return fail_run("verification", "schedule", inv_err, 1);
        const auto digest = schedule_sha256(completed);
        if (digest != order_hash || actual.measured != audit.measured)
            return fail_run("verification", "schedule", "measured events differ from the frozen schedule", 1);
        prov.manifest =
            workload_manifest_json(groups, actual, reverse ? schedule_sha256(selection_schedule(false)) : digest);
        prov.observations.push_back(
            "{\"kind\":\"completed_schedule\",\"measured_events\":" + std::to_string(actual.measured) +
            ",\"warmup_events\":" + std::to_string(actual.warmup) + ",\"order_sha256\":" + json_escape(digest) + "}");
    }

    capture_host_environment_end(prov.host);
    header.finished_utc = utc_now_iso();
    ReportWriteStatus ws;
    return persist_two_copy_report(
               latest, runs_dir, header.run_id, report_name, true, "null",
               [&](bool passed, const std::string &error, const std::string &write) {
                   return render_selection_run_report(header, passed, error, write, prov);
               },
               ws)
               ? 0
               : 1;
}
