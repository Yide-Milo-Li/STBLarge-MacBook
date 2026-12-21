#pragma STDC FP_CONTRACT OFF

// Phase 3.1 measurement probe for STBLarge Metal port (Qwen4-35B-A3B).

#include "metal/compute/benchmark_lock.h"
#include "phase3_probe_common.h"
#include "phase3_probe_m1_m5_m6.h"
#include "phase3_probe_m2_m3_m4.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "metal/weights/catalog.h"
#include "metal/weights/store.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::metal::phase3;

bool want_measure(const std::string &only, const char *name) {
    if (only.empty()) return true;
    std::stringstream ss(only);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok == name) return true;
    }
    return false;
}

std::string strip_trailing_slashes(std::string s) {
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}

void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s --ckpt DIR [--f11 DIR] [--f11res DIR] [--kernels FILE]\n"
            "          [--only CSV] [--order forward|reverse] [--m6-seconds SEC] --json FILE\n",
            argv0);
}

}  // namespace

int main(int argc, char **argv) {
    stbl::metal::BenchmarkLock benchmark_lock;
    if (!benchmark_lock.acquire()) return 75;
    std::string ckpt, f11, f11res, kernels_path = "../compute/kernels.metal", only, order = "forward", json_path;
    double m6_seconds = 600.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing value for %s\n", flag);
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--ckpt") ckpt = next_val("--ckpt");
        else if (a == "--f11") f11 = next_val("--f11");
        else if (a == "--f11res") f11res = next_val("--f11res");
        else if (a == "--kernels") kernels_path = next_val("--kernels");
        else if (a == "--only") only = next_val("--only");
        else if (a == "--order") order = next_val("--order");
        else if (a == "--m6-seconds") m6_seconds = std::atof(next_val("--m6-seconds").c_str());
        else if (a == "--json") json_path = next_val("--json");
        else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    if (ckpt.empty() || json_path.empty() || (order != "forward" && order != "reverse") || m6_seconds <= 0.0) {
        print_usage(argv[0]);
        return 2;
    }

    ckpt = strip_trailing_slashes(ckpt);
    if (f11.empty()) f11 = ckpt + ".f11";
    if (f11res.empty()) f11res = ckpt + ".f11res";

    ProbeEnvRecord env;
    env.capture_start();
    if (env.host.power_source != "ac_power") {
        fprintf(stderr, "FATAL: Timed probe requires AC power (got '%s')\n", env.host.power_source.c_str());
        return 1;
    }

    ComputeError cerr;
    std::unique_ptr<Dispatcher> disp;
    if (!Dispatcher::create(kernels_path, "", disp, cerr)) {
        fprintf(stderr, "FATAL: Dispatcher::create failed: %s\n", cerr.format().c_str());
        return 1;
    }

    std::string err_out;
    if (!verify_gd_policy(*disp, err_out)) {
        fprintf(stderr, "FATAL: %s\n", err_out.c_str());
        return 1;
    }

    StorePaths spaths;
    spaths.expert_dir = f11;
    spaths.resident_dir = f11res;
    std::unique_ptr<WeightStore> store;
    Error werr;
    CheckpointRevision rev;
    if (!WeightStore::open(ckpt, spaths, qwen4_moe_production_spec(), store, werr, &rev)) {
        fprintf(stderr, "FATAL: WeightStore::open failed: %s\n", werr.format().c_str());
        return 1;
    }

    LayerFds lfds;
    if (!lfds.open_from_store(*store, err_out)) {
        fprintf(stderr, "FATAL: %s\n", err_out.c_str());
        return 1;
    }

    const bool reverse = (order == "reverse");
    const bool do_m1 = want_measure(only, "m1");
    const bool do_m2 = want_measure(only, "m2");
    const bool do_m3 = want_measure(only, "m3");
    const bool do_m4 = want_measure(only, "m4");
    const bool do_m5 = want_measure(only, "m5");
    const bool do_m6 = want_measure(only, "m6");

    M5Result m5_res;
    M1Result m1_res;
    M2Result m2_res;
    M3Result m3_res;
    M4Result m4_res;
    M6Result m6_res;

    // Run M5 before M1/M2/M6 when combined so layer files are as cold as possible.
    if (do_m5 && !run_measurement_5(*disp, *store, lfds, m5_res, err_out)) {
        fprintf(stderr, "FATAL [M5]: %s\n", err_out.c_str());
        return 1;
    }
    if (do_m1 && !run_measurement_1(*disp, *store, lfds, m1_res, err_out)) {
        fprintf(stderr, "FATAL [M1]: %s\n", err_out.c_str());
        return 1;
    }

    if (do_m2 || do_m4) {
        AllLayerFixture fix;
        if (!fix.init(*disp, *store, lfds, err_out)) {
            fprintf(stderr, "FATAL [AllLayerFixture]: %s\n", err_out.c_str());
            return 1;
        }
        if (do_m2 && !run_measurement_2(*disp, fix, reverse, m2_res, err_out)) {
            fprintf(stderr, "FATAL [M2]: %s\n", err_out.c_str());
            return 1;
        }
        if (do_m4 && !run_measurement_4(*disp, fix, reverse, m4_res, err_out)) {
            fprintf(stderr, "FATAL [M4]: %s\n", err_out.c_str());
            return 1;
        }
    }

    if (do_m3 && !run_measurement_3(kernels_path, *store, reverse, m3_res, err_out)) {
        fprintf(stderr, "FATAL [M3]: %s\n", err_out.c_str());
        return 1;
    }

    if (do_m6 && !run_measurement_6(*disp, *store, lfds, m6_seconds, m6_res, err_out)) {
        fprintf(stderr, "FATAL [M6]: %s\n", err_out.c_str());
        return 1;
    }

    env.capture_end();

    const auto &caps = disp->device_caps();
    const auto &cset = disp->compiler_settings();
#ifdef STBL_REPO_REVISION
    const char *repo_rev = STBL_REPO_REVISION;
#else
    const char *repo_rev = "unknown";
#endif

    std::ostringstream js;
    js << "{\n"
       << "  \"schema_version\": 1,\n"
       << "  \"kind\": \"phase3_probe_part\",\n"
       << "  \"repo_revision\": " << json_escape(repo_rev) << ",\n"
       << "  \"checkpoint_revision\": {\"expected\":" << json_escape(rev.expected)
       << ",\"source\":" << json_escape(rev.source)
       << ",\"evidence\":" << json_escape(rev.evidence) << "},\n"
       << "  \"effective_pair\": \"GD\",\n"
       << "  \"gate_up_variant\": \"dec4w_s0\",\n"
       << "  \"down_variant\": \"dec4b_s0\",\n"
       << "  \"kernel_sha256\": " << json_escape(cset.kernel_sha256) << ",\n"
       << "  \"order\": " << json_escape(order) << ",\n"
       << "  \"device\": {"
       << "\"name\":" << json_escape(caps.name)
       << ",\"thread_execution_width\":" << caps.thread_execution_width
       << ",\"max_total_threads_per_threadgroup\":" << caps.max_total_threads_per_threadgroup
       << ",\"max_threadgroup_memory_bytes\":" << caps.max_threadgroup_memory_bytes
       << ",\"max_buffer_length_bytes\":" << caps.max_buffer_length_bytes
       << ",\"has_unified_memory\":" << (caps.has_unified_memory ? "true" : "false") << "},\n"
       << "  \"compiler_settings\": {"
       << "\"language_version\":" << json_escape(cset.language_version)
       << ",\"math_mode\":" << json_escape(cset.math_mode)
       << ",\"math_floating_point_functions\":" << json_escape(cset.math_floating_point_functions)
       << ",\"fast_math_enabled\":" << (cset.fast_math_enabled ? "true" : "false") << "},\n"
       << "  \"environment\": " << env.json() << ",\n"
       << "  \"m1\": " << (do_m1 ? m1_res.json() : "null") << ",\n"
       << "  \"m2\": " << (do_m2 ? m2_res.json() : "null") << ",\n"
       << "  \"m3\": " << (do_m3 ? m3_res.json() : "null") << ",\n"
       << "  \"m4\": " << (do_m4 ? m4_res.json() : "null") << ",\n"
       << "  \"m5\": " << (do_m5 ? m5_res.json() : "null") << ",\n"
       << "  \"m6\": " << (do_m6 ? m6_res.json() : "null") << "\n"
       << "}\n";

    std::ofstream ofs(json_path, std::ios::binary);
    if (!ofs) {
        fprintf(stderr, "FATAL: Cannot write JSON output to %s\n", json_path.c_str());
        return 1;
    }
    ofs << js.str();
    ofs.close();
    if (!ofs) {
        fprintf(stderr, "FATAL: Failed writing JSON output to %s\n", json_path.c_str());
        return 1;
    }
    fprintf(stderr, "Wrote probe output to %s\n", json_path.c_str());
    return 0;
}
