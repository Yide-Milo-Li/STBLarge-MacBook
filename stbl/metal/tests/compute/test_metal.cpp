#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "core/crc32c.h"
#include "core/f11_format.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/expert_single.h"
#include "f11_fixtures.h"
#include "real_sweep.h"
#include "report.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;

int g_failures = 0;

void fail(const char *name, const std::string &msg) {
    fprintf(stderr, "FAIL [%s]: %s\n", name, msg.c_str());
    ++g_failures;
}

#define CHECK(cond, name, msg)            \
    do {                                  \
        if (!(cond)) fail((name), (msg)); \
    } while (0)

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

uint16_t gen_finite_weight_bf16(SplitMix64 &rng, double outlier_prob) {
    const uint64_t r = rng.next();
    const uint16_t sign = static_cast<uint16_t>((r >> 63) & 1u);
    const uint16_t mant = static_cast<uint16_t>((r >> 56) & 0x7fu);
    uint16_t exp_b = 0;
    if (rng.uniform01() < outlier_prob) {
        const uint32_t bucket = static_cast<uint32_t>((r >> 16) % 21u);
        exp_b = static_cast<uint16_t>(bucket < 10u ? (108u + bucket) : (115u + bucket));
    } else {
        exp_b = static_cast<uint16_t>(118u + ((r >> 8) % 7u));
    }
    return static_cast<uint16_t>((sign << 15) | (exp_b << 7) | mant);
}

void build_rebased_copy(const uint8_t *src_blk, int32_t rows, int32_t k, uint64_t exc_base, uint8_t *dst_blk) {
    const uint64_t nbytes = f11::expert_block_bytes(rows, k);
    memcpy(dst_blk, src_blk, nbytes);
    uint8_t *rec = dst_blk + f11::dense_bytes_k(rows, k);
    for (int r = 0; r < rows; ++r, rec += f11::kRecK) {
        f11::RecK row{};
        memcpy(&row, rec, sizeof(row));
        row.start = static_cast<uint32_t>(row.start - exc_base);
        memcpy(rec, &row, sizeof(row));
    }
}

uint32_t count_fallback_groups(const uint8_t *blk, int32_t rows, int32_t k, uint64_t exc_base) {
    const uint64_t dense_bytes = f11::dense_bytes_k(rows, k);
    uint32_t fb = 0;
    for (int g = 0; g < rows / 4; ++g) {
        f11::RecK r0{}, r3{};
        memcpy(&r0, blk + dense_bytes + static_cast<size_t>(g * 4) * f11::kRecK, sizeof(r0));
        memcpy(&r3, blk + dense_bytes + static_cast<size_t>(g * 4 + 3) * f11::kRecK, sizeof(r3));
        const uint64_t s0a = (static_cast<uint64_t>(r0.start) - exc_base) & ~3ull;
        const uint64_t s1 = (static_cast<uint64_t>(r3.start) - exc_base) + static_cast<uint64_t>(r3.n);
        const uint64_t words = ((s1 - s0a) >> 2) + 2ull;
        if (words > 256ull) ++fb;
    }
    return fb;
}

bool is_f32_subnormal(uint32_t bits) {
    return ((bits & 0x7f800000u) == 0u) && ((bits & 0x007fffffu) != 0u);
}

struct CaseReport {
    std::string name;
    int32_t rows = 0;
    int32_t k = 0;
    uint32_t fallback_groups = 0;
    bool passed = false;
};

struct VariantSweep {
    std::vector<uint32_t> bounded_words;  // exception words per SIMD-group, bounded window
    std::vector<F11GemvVariant> variants;
    std::vector<F11PathCheck> bounded_paths;  // per variant
    std::vector<F11PathCheck> global_paths;   // per variant
    uint32_t dispatches = 0;
};

uint64_t g_variant_dispatches = 0;

// Runs the Metal BF16 GEMV and every F11 kernel variant on one matrix, under both exception
// bindings, each bound to a buffer of exactly the size its view requires. Checks that the
// BF16 kernel matches the host reference, that every variant matches the BF16 kernel bit for
// bit with and without path words, and that the path each SIMD-group reports is the one its
// row records predict for that variant.
VariantSweep sweep_f11_variants(const Dispatcher &disp,
                                const std::string &name,
                                const std::vector<uint16_t> &w,
                                int32_t rows,
                                int32_t k,
                                uint64_t exc_base,
                                const std::vector<uint16_t> &x) {
    VariantSweep out;
    const char *tag = name.c_str();
    ComputeError err;
    const size_t nw = static_cast<size_t>(rows) * k;
    const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);
    std::vector<uint8_t> blk(blk_bytes, 0), esc;
    if (!f11::encode_k(w.data(), rows, k, blk.data(), esc, exc_base)) {
        fail(tag, "encode_k failed");
        return out;
    }
    const uint64_t b_len = std::max(esc.size() + f11::kSlack, (esc.size() & ~3ull) + 8ull);
    const uint64_t g_end = exc_base + esc.size();
    const uint64_t g_len = std::max(g_end + f11::kSlack, (g_end & ~3ull) + 8ull);
    const uint64_t y16_bytes = static_cast<uint64_t>(rows) * 2ull;
    const uint64_t y32_bytes = static_cast<uint64_t>(rows) * 4ull;
    const uint64_t path_bytes = static_cast<uint64_t>(rows / 4) * 4ull;

    DeviceBuffer w_bf16, w_f11, exc_b, exc_g, x_buf, y16_ref, y32_ref, y16, y32, path;
    if (!(disp.alloc_shared(nw * 2ull, w_bf16, err) && disp.alloc_shared(blk_bytes, w_f11, err) &&
          disp.alloc_shared(b_len, exc_b, err) && disp.alloc_shared(g_len, exc_g, err) &&
          disp.alloc_shared(static_cast<uint64_t>(k) * 2ull, x_buf, err) &&
          disp.alloc_shared(y16_bytes, y16_ref, err) && disp.alloc_shared(y32_bytes, y32_ref, err) &&
          disp.alloc_shared(y16_bytes, y16, err) && disp.alloc_shared(y32_bytes, y32, err) &&
          disp.alloc_shared(path_bytes, path, err))) {
        fail(tag, err.format());
        return out;
    }
    memcpy(w_bf16.contents(), w.data(), nw * 2ull);
    memcpy(w_f11.contents(), blk.data(), blk_bytes);
    memset(exc_b.contents(), 0, b_len);
    memset(exc_g.contents(), 0, g_len);
    if (!esc.empty()) {
        memcpy(exc_b.contents(), esc.data(), esc.size());
        memcpy(static_cast<uint8_t *>(exc_g.contents()) + exc_base, esc.data(), esc.size());
    }
    memcpy(x_buf.contents(), x.data(), static_cast<uint64_t>(k) * 2ull);
    if (!disp.bind_f11_k_block(w_f11, F11KBinding{0, rows, k, exc_base, esc.size()}, err)) {
        fail(tag, err.format());
        return out;
    }

    ProjectionView pv_bf16;
    pv_bf16.rows = rows;
    pv_bf16.k = k;
    pv_bf16.layout = WeightLayout::kBf16RowMajor;
    pv_bf16.weights = w_bf16.slice(0, nw * 2ull);
    pv_bf16.input = x_buf.slice(0, static_cast<uint64_t>(k) * 2ull);
    pv_bf16.output_bf16 = y16_ref.slice(0, y16_bytes);
    pv_bf16.output_f32 = y32_ref.slice(0, y32_bytes);
    pv_bf16.output_flags = kOutputBf16 | kOutputF32;
    if (!disp.run_gemv(pv_bf16, {&w_bf16, nullptr, &x_buf, &y16_ref, &y32_ref}, err)) {
        fail(tag, err.format());
        return out;
    }
    std::vector<float> host_f32(rows);
    std::vector<uint16_t> host_bf16(rows);
    gemv_bf16_ref(w.data(), rows, k, x.data(), host_f32.data(), host_bf16.data());
    CHECK(memcmp(y32_ref.contents(), host_f32.data(), y32_bytes) == 0 &&
              memcmp(y16_ref.contents(), host_bf16.data(), y16_bytes) == 0,
          tag, "Metal BF16 GEMV differs from the host reference");

    const uint8_t *records = blk.data() + f11::dense_bytes_k(rows, k);
    std::vector<uint32_t> words_global;
    if (!f11_k_group_stage_words(records, rows, exc_base, out.bounded_words, err) ||
        !f11_k_group_stage_words(records, rows, 0ull, words_global, err)) {
        fail(tag, err.format());
        return out;
    }

    ProjectionView pv_b = pv_bf16;
    pv_b.layout = WeightLayout::kF11K;
    pv_b.weights = w_f11.slice(0, blk_bytes);
    pv_b.exception_mode = ExceptionBindingMode::kBoundedWindow;
    pv_b.exceptions = exc_b.slice(0, b_len);
    pv_b.exception_base = exc_base;
    pv_b.exception_length = esc.size();
    pv_b.output_bf16 = y16.slice(0, y16_bytes);
    pv_b.output_f32 = y32.slice(0, y32_bytes);
    ProjectionView pv_g = pv_b;
    pv_g.exception_mode = ExceptionBindingMode::kGlobalList;
    pv_g.exceptions = exc_g.slice(0, g_len);

    const PathStatsTarget stats{&path, path.slice(0, path_bytes)};
    // One dispatch of a variant: outputs against the BF16 kernel, path words against the records.
    const auto run_one = [&](const ProjectionView &pv, const DeviceBuffer &exc, const F11GemvVariant &v,
                             const std::vector<uint32_t> *group_words, F11PathCheck *path_check,
                             const std::string &what) {
        memset(y16.contents(), 0xFF, y16_bytes);
        memset(y32.contents(), 0xFF, y32_bytes);
        memset(path.contents(), 0xFF, path_bytes);
        ++out.dispatches;
        if (!disp.run_gemv_f11(pv, {&w_f11, &exc, &x_buf, &y16, &y32}, v, group_words ? &stats : nullptr, err)) {
            fail(tag, what + ": " + err.format());
            return;
        }
        CHECK(memcmp(y32.contents(), y32_ref.contents(), y32_bytes) == 0, tag, what + ": FP32 differs from BF16 GEMV");
        CHECK(memcmp(y16.contents(), y16_ref.contents(), y16_bytes) == 0, tag, what + ": BF16 differs from BF16 GEMV");
        if (group_words) {
            *path_check = check_f11_k_path_words(*group_words, v.stage_words,
                                                 static_cast<const uint32_t *>(path.contents()));
            CHECK(path_check->mismatches == 0, tag,
                  what + ": path words differ from the row records in " +
                      std::to_string(path_check->mismatches) + " SIMD-groups, first group " +
                      std::to_string(path_check->first_mismatch_group));
        }
    };
    for (F11DecodeKind decode : kF11DecodeKinds) {
        for (uint32_t stage_words : kF11StageWordChoices) {
            const F11GemvVariant v{decode, stage_words};
            const std::string vn = f11_gemv_variant_name(v);
            F11PathCheck pb, pg;
            run_one(pv_b, exc_b, v, &out.bounded_words, &pb, vn + " bounded");
            run_one(pv_g, exc_g, v, &words_global, &pg, vn + " global");
            run_one(pv_b, exc_b, v, nullptr, nullptr, vn + " bounded without path words");
            out.variants.push_back(v);
            out.bounded_paths.push_back(pb);
            out.global_paths.push_back(pg);
        }
    }
    CHECK(memcmp(w_f11.contents(), blk.data(), blk_bytes) == 0, tag, "packed bytes were modified");
    g_variant_dispatches += out.dispatches;
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    std::string kernels_path = "kernels.metal";
    std::string control_kernels_path = "../../metal/tests/control_kernels.metal";
    std::string json_path;
    std::string runs_dir;
    uint64_t seed = 1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernels_path = argv[++i];
        else if (strcmp(argv[i], "--control-kernels") == 0 && i + 1 < argc) control_kernels_path = argv[++i];
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (strcmp(argv[i], "--runs-dir") == 0 && i + 1 < argc) runs_dir = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    }

    RunHeader header;
    header.kind = "synthetic_compute_gate";
    header.run_id = make_run_id();
    header.started_utc = utc_now_iso();
    header.seed = seed;
#ifdef STBL_REPO_REVISION
    header.repo_revision = STBL_REPO_REVISION;
#else
    header.repo_revision = "unknown";
#endif
    const std::string report_name = "metal-synthetic.json";

    // 1. Missing kernel source must fail cleanly.
    {
        std::unique_ptr<Dispatcher> bad_disp;
        ComputeError bad_err;
        const bool ok = Dispatcher::create("/nonexistent/metal_missing_kernels.metal", "", bad_disp, bad_err);
        CHECK(!ok && !bad_disp && bad_err.field == "kernels_path", "missing_kernel_fail", bad_err.format());
    }

    // 2. Initialize Metal dispatcher and verify compiler settings & device limits.
    std::unique_ptr<Dispatcher> disp;
    ComputeError err;
    if (!Dispatcher::create(kernels_path, control_kernels_path, disp, err) || !disp) {
        fprintf(stderr, "FATAL: Dispatcher::create failed: %s\n", err.format().c_str());
        // Leave a failed report for this run, so the report of an earlier pass is not read as its result.
        PathRedactor redact;
        redact.add(kernels_path, "<kernels>");
        redact.add(control_kernels_path, "<control-kernels>");
        if (const char *home = getenv("HOME")) redact.add(home, "<home>");
        write_failure_report(header, json_path, runs_dir, report_name, "dispatcher_create", err.field,
                             redact.apply("Dispatcher::create failed: " + err.format()));
        return 1;
    }
    const auto &caps = disp->device_caps();
    const auto &settings = disp->compiler_settings();
    CHECK(caps.thread_execution_width == 32u, "simd_width_32", "unexpected SIMD width");
    CHECK(caps.max_total_threads_per_threadgroup >= 256u, "tg_limit_256", "threadgroup limit too small");
    CHECK(settings.language_version == "MTLLanguageVersion3_2", "msl_3_2", "unexpected language version");
    CHECK(!settings.fast_math_enabled, "fast_math_disabled", "fast math must be disabled");
    CHECK(disp->has_control_kernels(), "controls_loaded", "control kernels missing");

    std::vector<CaseReport> reports;

    // 3. All 65,536 BF16 bit patterns in [256, 512] including NaNs/Infs/subnormals at nonzero unaligned exc_base.
    {
        const int32_t rows = 256, k = 512;
        const size_t n = static_cast<size_t>(rows) * k;
        std::vector<uint16_t> orig(n);
        for (size_t i = 0; i < n; ++i) orig[i] = static_cast<uint16_t>(i & 0xffffu);

        const uint64_t exc_base = 1003ull;
        const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);
        std::vector<uint8_t> blk(blk_bytes, 0), esc;
        CHECK(f11::encode_k(orig.data(), rows, k, blk.data(), esc, exc_base), "all65k_encode", "encode_k failed");

        DeviceBuffer w_buf, rebased_buf, exc_b_buf, exc_g_buf, out_buf;
        const uint64_t b_exc_len = std::max(esc.size() + f11::kSlack, (esc.size() & ~3ull) + 8ull);
        const uint64_t g_exc_len = exc_base + esc.size() + f11::kSlack;
        CHECK(disp->alloc_shared(blk_bytes, w_buf, err) &&
                  disp->alloc_shared(blk_bytes, rebased_buf, err) &&
                  disp->alloc_shared(b_exc_len, exc_b_buf, err) &&
                  disp->alloc_shared(g_exc_len, exc_g_buf, err) &&
                  disp->alloc_shared(n * 2ull, out_buf, err),
              "all65k_alloc", err.format());

        memcpy(w_buf.contents(), blk.data(), blk_bytes);
        CHECK(disp->bind_f11_k_block(w_buf, F11KBinding{0, rows, k, exc_base, esc.size()}, err),
              "all65k_bind", err.format());
        build_rebased_copy(blk.data(), rows, k, exc_base, static_cast<uint8_t *>(rebased_buf.contents()));
        memset(exc_b_buf.contents(), 0, b_exc_len);
        memcpy(exc_b_buf.contents(), esc.data(), esc.size());
        memset(exc_g_buf.contents(), 0, g_exc_len);
        memcpy(static_cast<uint8_t *>(exc_g_buf.contents()) + exc_base, esc.data(), esc.size());

        DecodeView dv_b;
        dv_b.rows = rows;
        dv_b.k = k;
        dv_b.weights = w_buf.slice(0, blk_bytes);
        dv_b.exception_mode = ExceptionBindingMode::kBoundedWindow;
        dv_b.exceptions = exc_b_buf.slice(0, b_exc_len);
        dv_b.exception_base = exc_base;
        dv_b.exception_length = esc.size();
        dv_b.output_bf16 = out_buf.slice(0, n * 2ull);
        CHECK(disp->run_f11_decode(dv_b, {&w_buf, &exc_b_buf, &out_buf}, err), "all65k_dec_b", err.format());
        CHECK(memcmp(out_buf.contents(), orig.data(), n * 2ull) == 0, "all65k_dec_b_cmp", "bounded decode mismatch");

        memset(out_buf.contents(), 0, n * 2ull);
        DecodeView dv_g = dv_b;
        dv_g.exception_mode = ExceptionBindingMode::kGlobalList;
        dv_g.exceptions = exc_g_buf.slice(0, g_exc_len);
        CHECK(disp->run_f11_decode(dv_g, {&w_buf, &exc_g_buf, &out_buf}, err), "all65k_dec_g", err.format());
        CHECK(memcmp(out_buf.contents(), orig.data(), n * 2ull) == 0, "all65k_dec_g_cmp", "global decode mismatch");

        memset(out_buf.contents(), 0, n * 2ull);
        CHECK(disp->run_control_f11_decode(rebased_buf, exc_b_buf, out_buf, rows, k, esc.size(), err),
              "all65k_dec_p0", err.format());
        CHECK(memcmp(out_buf.contents(), orig.data(), n * 2ull) == 0, "all65k_dec_p0_cmp", "control decode mismatch");
        CHECK(memcmp(w_buf.contents(), blk.data(), blk_bytes) == 0, "all65k_immut", "packed bytes modified");

        reports.push_back({"all_65536_bf16_decode", rows, k, 0, g_failures == 0});
    }

    // 4. Arithmetic edge cases on Metal (basis, cancellation, signed zero, order sensitivity, halfway rounding).
    {
        const int32_t rows = 16, k = 512;
        const size_t n = static_cast<size_t>(rows) * k;
        std::vector<uint16_t> w(n, 0x0000u);
        std::vector<uint16_t> x(k, 0x3f80u);  // 1.0f everywhere

        w[0 * k + 0] = 0x4020u;     // +2.5
        w[1 * k + 31] = 0xc050u;    // -3.25
        w[2 * k + 63] = 0x3e00u;    // 0.125
        w[3 * k + 511] = 0xbf00u;   // -0.5
        w[4 * k + 0] = 0x3fc0u;     // exact cancellation in residue 0
        w[4 * k + 32] = 0xbfc0u;
        for (int c = 0; c < k; ++c) w[5 * k + c] = 0x8000u;  // -0.0 weights
        // Order sensitivity: 1.0 at col 0, 2^-24 at cols 8, 16, 24 -> 0x3f800001
        w[6 * k + 0] = 0x3f80u;
        w[6 * k + 8] = 0x3380u;
        w[6 * k + 16] = 0x3380u;
        w[6 * k + 24] = 0x3380u;
        w[7 * k + 0] = 0x3f80u; w[7 * k + 1] = 0x3b80u;  // halfway even -> 0x3f80
        w[8 * k + 0] = 0x3f81u; w[8 * k + 1] = 0x3b80u;  // halfway odd -> 0x3f82
        SplitMix64 rng(seed + 404);
        for (int r = 9; r < rows; ++r) {
            for (int c = 0; c < k; ++c) w[static_cast<size_t>(r) * k + c] = gen_finite_weight_bf16(rng, 0.03);
        }

        std::vector<float> ref_f32(rows);
        std::vector<uint16_t> ref_bf16(rows);
        gemv_bf16_ref(w.data(), rows, k, x.data(), ref_f32.data(), ref_bf16.data());
        CHECK(f32_bits(ref_f32[6]) == 0x3f800001u, "gpu_edge_ref_order", "host ref order check failed");

        const uint64_t exc_base = 17ull;
        const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);
        std::vector<uint8_t> blk(blk_bytes, 0), esc;
        CHECK(f11::encode_k(w.data(), rows, k, blk.data(), esc, exc_base), "gpu_edge_enc", "encode_k failed");

        DeviceBuffer w_bf16_buf, w_f11_buf, exc_b_buf, exc_g_buf, x_buf, y16_bf16, y32_bf16, y16_f11b, y32_f11b, y16_f11g, y32_f11g;
        const uint64_t b_exc_len = std::max(esc.size() + f11::kSlack, (esc.size() & ~3ull) + 8ull);
        const uint64_t g_exc_len = exc_base + esc.size() + f11::kSlack;
        CHECK(disp->alloc_shared(n * 2ull, w_bf16_buf, err) &&
                  disp->alloc_shared(blk_bytes, w_f11_buf, err) &&
                  disp->alloc_shared(b_exc_len, exc_b_buf, err) &&
                  disp->alloc_shared(g_exc_len, exc_g_buf, err) &&
                  disp->alloc_shared(k * 2ull, x_buf, err) &&
                  disp->alloc_shared(rows * 2ull, y16_bf16, err) &&
                  disp->alloc_shared(rows * 4ull, y32_bf16, err) &&
                  disp->alloc_shared(rows * 2ull, y16_f11b, err) &&
                  disp->alloc_shared(rows * 4ull, y32_f11b, err) &&
                  disp->alloc_shared(rows * 2ull, y16_f11g, err) &&
                  disp->alloc_shared(rows * 4ull, y32_f11g, err),
              "gpu_edge_alloc", err.format());

        memcpy(w_bf16_buf.contents(), w.data(), n * 2ull);
        memcpy(w_f11_buf.contents(), blk.data(), blk_bytes);
        CHECK(disp->bind_f11_k_block(w_f11_buf, F11KBinding{0, rows, k, exc_base, esc.size()}, err),
              "gpu_edge_bind", err.format());
        memset(exc_b_buf.contents(), 0, b_exc_len);
        if (!esc.empty()) memcpy(exc_b_buf.contents(), esc.data(), esc.size());
        memset(exc_g_buf.contents(), 0, g_exc_len);
        if (!esc.empty()) memcpy(static_cast<uint8_t *>(exc_g_buf.contents()) + exc_base, esc.data(), esc.size());
        memcpy(x_buf.contents(), x.data(), k * 2ull);

        ProjectionView pv_bf16;
        pv_bf16.rows = rows;
        pv_bf16.k = k;
        pv_bf16.layout = WeightLayout::kBf16RowMajor;
        pv_bf16.weights = w_bf16_buf.slice(0, n * 2ull);
        pv_bf16.input = x_buf.slice(0, k * 2ull);
        pv_bf16.output_bf16 = y16_bf16.slice(0, rows * 2ull);
        pv_bf16.output_f32 = y32_bf16.slice(0, rows * 4ull);
        pv_bf16.output_flags = kOutputBf16 | kOutputF32;
        CHECK(disp->run_gemv(pv_bf16, {&w_bf16_buf, nullptr, &x_buf, &y16_bf16, &y32_bf16}, err),
              "gpu_edge_bf16", err.format());

        ProjectionView pv_f11b = pv_bf16;
        pv_f11b.layout = WeightLayout::kF11K;
        pv_f11b.weights = w_f11_buf.slice(0, blk_bytes);
        pv_f11b.exception_mode = ExceptionBindingMode::kBoundedWindow;
        pv_f11b.exceptions = exc_b_buf.slice(0, b_exc_len);
        pv_f11b.exception_base = exc_base;
        pv_f11b.exception_length = esc.size();
        pv_f11b.output_bf16 = y16_f11b.slice(0, rows * 2ull);
        pv_f11b.output_f32 = y32_f11b.slice(0, rows * 4ull);
        CHECK(disp->run_gemv(pv_f11b, {&w_f11_buf, &exc_b_buf, &x_buf, &y16_f11b, &y32_f11b}, err),
              "gpu_edge_f11b", err.format());

        ProjectionView pv_f11g = pv_f11b;
        pv_f11g.exception_mode = ExceptionBindingMode::kGlobalList;
        pv_f11g.exceptions = exc_g_buf.slice(0, g_exc_len);
        pv_f11g.output_bf16 = y16_f11g.slice(0, rows * 2ull);
        pv_f11g.output_f32 = y32_f11g.slice(0, rows * 4ull);
        CHECK(disp->run_gemv(pv_f11g, {&w_f11_buf, &exc_g_buf, &x_buf, &y16_f11g, &y32_f11g}, err),
              "gpu_edge_f11g", err.format());

        const auto *bf32 = static_cast<const uint32_t *>(y32_bf16.contents());
        const auto *f11b32 = static_cast<const uint32_t *>(y32_f11b.contents());
        const auto *f11g32 = static_cast<const uint32_t *>(y32_f11g.contents());
        for (int r = 0; r < rows; ++r) {
            CHECK(bf32[r] == f32_bits(ref_f32[r]), "gpu_edge_bf16_f32", "row " + std::to_string(r));
            CHECK(f11b32[r] == bf32[r], "gpu_edge_f11b_f32", "row " + std::to_string(r));
            CHECK(f11g32[r] == bf32[r], "gpu_edge_f11g_f32", "row " + std::to_string(r));
        }
        CHECK(memcmp(y16_bf16.contents(), ref_bf16.data(), rows * 2ull) == 0, "gpu_edge_bf16_16", "BF16 mismatch");
        CHECK(memcmp(y16_f11b.contents(), ref_bf16.data(), rows * 2ull) == 0, "gpu_edge_f11b_16", "F11b mismatch");
        CHECK(memcmp(y16_f11g.contents(), ref_bf16.data(), rows * 2ull) == 0, "gpu_edge_f11g_16", "F11g mismatch");

        reports.push_back({"arithmetic_edge_cases_gpu", rows, k, 0, g_failures == 0});
    }

    // 5. control parity & forced global fallback fixtures.
    struct ShapeCase {
        const char *name;
        int32_t rows;
        int32_t k;
        double exc_prob;
        bool require_fallback;
    };
    const ShapeCase shape_cases[] = {
        {"small_16x512", 16, 512, 0.02, false},
        {"gate_up_1024x2048_2pct", 1024, 2048, 0.02, false},
        {"gate_up_1024x2048_16pct_fallback", 1024, 2048, 0.16, true},
        {"down_2048x512_2pct", 2048, 512, 0.02, false},
    };
    for (size_t ci = 0; ci < sizeof(shape_cases) / sizeof(shape_cases[0]); ++ci) {
        const auto &sc = shape_cases[ci];
        SplitMix64 rng(seed + 1000ull + ci * 97ull);
        const size_t nw = static_cast<size_t>(sc.rows) * sc.k;
        std::vector<uint16_t> w(nw);
        for (size_t i = 0; i < nw; ++i) w[i] = gen_finite_weight_bf16(rng, sc.exc_prob);
        auto x = make_dense_bf16_vec(sc.k, seed + 2000ull + ci, 1.0f);

        const uint64_t exc_base = 259ull + ci * 13ull;
        const uint64_t blk_bytes = f11::expert_block_bytes(sc.rows, sc.k);
        std::vector<uint8_t> blk(blk_bytes, 0), esc;
        CHECK(f11::encode_k(w.data(), sc.rows, sc.k, blk.data(), esc, exc_base), sc.name, "encode_k failed");
        const uint32_t fb_groups = count_fallback_groups(blk.data(), sc.rows, sc.k, exc_base);
        if (sc.require_fallback) {
            CHECK(fb_groups > 0, sc.name, "expected forced fallback SIMD-groups > 0");
        }

        std::vector<float> ref_f32(sc.rows);
        std::vector<uint16_t> ref_bf16(sc.rows);
        gemv_bf16_ref(w.data(), sc.rows, sc.k, x.data(), ref_f32.data(), ref_bf16.data());

        DeviceBuffer w_bf16_buf, w_f11_buf, reb_buf, exc_b_buf, exc_g_buf, x_bf16_buf, x_f32_buf;
        DeviceBuffer y16_bf16, y32_bf16, y16_f11b, y32_f11b, y16_f11g, y32_f11g, yp0_bf16, yp0_f11;
        const uint64_t b_exc_len = std::max(esc.size() + f11::kSlack, (esc.size() & ~3ull) + 8ull);
        const uint64_t g_exc_len = exc_base + esc.size() + f11::kSlack;
        CHECK(disp->alloc_shared(nw * 2ull, w_bf16_buf, err) &&
                  disp->alloc_shared(blk_bytes, w_f11_buf, err) &&
                  disp->alloc_shared(blk_bytes, reb_buf, err) &&
                  disp->alloc_shared(b_exc_len, exc_b_buf, err) &&
                  disp->alloc_shared(g_exc_len, exc_g_buf, err) &&
                  disp->alloc_shared(sc.k * 2ull, x_bf16_buf, err) &&
                  disp->alloc_shared(sc.k * 4ull, x_f32_buf, err) &&
                  disp->alloc_shared(sc.rows * 2ull, y16_bf16, err) &&
                  disp->alloc_shared(sc.rows * 4ull, y32_bf16, err) &&
                  disp->alloc_shared(sc.rows * 2ull, y16_f11b, err) &&
                  disp->alloc_shared(sc.rows * 4ull, y32_f11b, err) &&
                  disp->alloc_shared(sc.rows * 2ull, y16_f11g, err) &&
                  disp->alloc_shared(sc.rows * 4ull, y32_f11g, err) &&
                  disp->alloc_shared(sc.rows * 4ull, yp0_bf16, err) &&
                  disp->alloc_shared(sc.rows * 4ull, yp0_f11, err),
              sc.name, err.format());

        memcpy(w_bf16_buf.contents(), w.data(), nw * 2ull);
        memcpy(w_f11_buf.contents(), blk.data(), blk_bytes);
        CHECK(disp->bind_f11_k_block(w_f11_buf, F11KBinding{0, sc.rows, sc.k, exc_base, esc.size()}, err),
              sc.name, err.format());
        build_rebased_copy(blk.data(), sc.rows, sc.k, exc_base, static_cast<uint8_t *>(reb_buf.contents()));
        memset(exc_b_buf.contents(), 0, b_exc_len);
        if (!esc.empty()) memcpy(exc_b_buf.contents(), esc.data(), esc.size());
        memset(exc_g_buf.contents(), 0, g_exc_len);
        if (!esc.empty()) memcpy(static_cast<uint8_t *>(exc_g_buf.contents()) + exc_base, esc.data(), esc.size());
        memcpy(x_bf16_buf.contents(), x.data(), sc.k * 2ull);
        auto *xf32 = static_cast<float *>(x_f32_buf.contents());
        for (int c = 0; c < sc.k; ++c) xf32[c] = bf16_to_f32(x[c]);

        ProjectionView pv_bf16;
        pv_bf16.rows = sc.rows;
        pv_bf16.k = sc.k;
        pv_bf16.layout = WeightLayout::kBf16RowMajor;
        pv_bf16.weights = w_bf16_buf.slice(0, nw * 2ull);
        pv_bf16.input = x_bf16_buf.slice(0, sc.k * 2ull);
        pv_bf16.output_bf16 = y16_bf16.slice(0, sc.rows * 2ull);
        pv_bf16.output_f32 = y32_bf16.slice(0, sc.rows * 4ull);
        pv_bf16.output_flags = kOutputBf16 | kOutputF32;

        ProjectionView pv_f11b = pv_bf16;
        pv_f11b.layout = WeightLayout::kF11K;
        pv_f11b.weights = w_f11_buf.slice(0, blk_bytes);
        pv_f11b.exception_mode = ExceptionBindingMode::kBoundedWindow;
        pv_f11b.exceptions = exc_b_buf.slice(0, b_exc_len);
        pv_f11b.exception_base = exc_base;
        pv_f11b.exception_length = esc.size();
        pv_f11b.output_bf16 = y16_f11b.slice(0, sc.rows * 2ull);
        pv_f11b.output_f32 = y32_f11b.slice(0, sc.rows * 4ull);

        ProjectionView pv_f11g = pv_f11b;
        pv_f11g.exception_mode = ExceptionBindingMode::kGlobalList;
        pv_f11g.exceptions = exc_g_buf.slice(0, g_exc_len);
        pv_f11g.output_bf16 = y16_f11g.slice(0, sc.rows * 2ull);
        pv_f11g.output_f32 = y32_f11g.slice(0, sc.rows * 4ull);

        CHECK(disp->run_gemv(pv_bf16, {&w_bf16_buf, nullptr, &x_bf16_buf, &y16_bf16, &y32_bf16}, err) &&
                  disp->run_gemv(pv_f11b, {&w_f11_buf, &exc_b_buf, &x_bf16_buf, &y16_f11b, &y32_f11b}, err) &&
                  disp->run_gemv(pv_f11g, {&w_f11_buf, &exc_g_buf, &x_bf16_buf, &y16_f11g, &y32_f11g}, err) &&
                  disp->run_control_gemv_bf16(w_bf16_buf, x_f32_buf, yp0_bf16, sc.rows, sc.k, err) &&
                  disp->run_control_gemv_f11(reb_buf, exc_b_buf, x_f32_buf, yp0_f11, sc.rows, sc.k, esc.size(), err),
              sc.name, err.format());

        const bool f32_match =
            (memcmp(y32_bf16.contents(), ref_f32.data(), sc.rows * 4ull) == 0) &&
            (memcmp(y32_f11b.contents(), y32_bf16.contents(), sc.rows * 4ull) == 0) &&
            (memcmp(y32_f11g.contents(), y32_bf16.contents(), sc.rows * 4ull) == 0) &&
            (memcmp(yp0_bf16.contents(), y32_bf16.contents(), sc.rows * 4ull) == 0) &&
            (memcmp(yp0_f11.contents(), y32_bf16.contents(), sc.rows * 4ull) == 0);
        const bool bf16_match =
            (memcmp(y16_bf16.contents(), ref_bf16.data(), sc.rows * 2ull) == 0) &&
            (memcmp(y16_f11b.contents(), y16_bf16.contents(), sc.rows * 2ull) == 0) &&
            (memcmp(y16_f11g.contents(), y16_bf16.contents(), sc.rows * 2ull) == 0);
        CHECK(f32_match && bf16_match, sc.name, "parity mismatch against host or control");
        reports.push_back({sc.name, sc.rows, sc.k, fb_groups, f32_match && bf16_match});

        // Keep a write outstanding until wait(), even if the GPU finishes the small GEMV first.
        if (ci == 0) {
            const int before = g_failures;
            DeviceBuffer shared;
            CHECK(disp->alloc_shared(nw * 2ull, shared, err), "sync_alloc", err.format());
            ProjectionView pending = pv_bf16;
            pending.output_flags = kOutputF32;
            pending.output_f32 = shared.slice(0, sc.rows * 4ull);
            const ProjectionBuffers pending_bufs{&w_bf16_buf, nullptr, &x_bf16_buf, nullptr, &shared};
            const ProjectionBuffers bf_bufs{&w_bf16_buf, nullptr, &x_bf16_buf, &y16_bf16, &y32_bf16};
            CommandBatch batch;
            GemvTiming timing;
            CHECK(disp->begin_batch(batch, err) &&
                      disp->encode_gemv(batch, pending, pending_bufs, kF11ControlVariant, err),
                  "sync_pending", err.format());
            // Exceed the local duplicate search. The first write must still
            // exclude every conflicting reader below. Keep slice 1 free.
            for (uint32_t i = 2; i < 66; ++i) {
                ProjectionView extra = pending;
                extra.output_f32.offset_bytes = i * pending.output_f32.length_bytes;
                CHECK(disp->encode_gemv(batch, extra, pending_bufs, kF11ControlVariant, err),
                      "sync_long_batch", err.format());
            }
            CHECK(disp->commit(batch, err), "sync_pending_commit", err.format());
            // Shared reads and adjacent writes are legal. Completing a synchronous call must
            // leave the pending batch's ranges protected.
            ProjectionView adjacent = pending;
            adjacent.output_f32.offset_bytes = pending.output_f32.length_bytes;
            CHECK(disp->run_gemv(adjacent, pending_bufs, err), "sync_adjacent", err.format());

            ComputeError busy;
            ProjectionView read = pv_bf16;
            read.input = shared.slice(0, sc.k * 2ull);
            CHECK(!disp->run_gemv(read, {&w_bf16_buf, nullptr, &shared, &y16_bf16, &y32_bf16}, busy) &&
                      busy.field == "in_flight",
                  "sync_gemv_read", "GEMV read a pending output");
            const PathStatsTarget stats{&shared, shared.slice(0, sc.rows)};
            CHECK(!disp->run_gemv_f11(pv_f11b, {&w_f11_buf, &exc_b_buf, &x_bf16_buf, &y16_f11b, &y32_f11b},
                                      kF11ControlVariant, &stats, busy) && busy.field == "in_flight",
                  "sync_path_stats", "F11 path stats overwrote a pending output");
            const ProjectionView views[] = {pv_bf16, pending};
            const ProjectionBuffers bufs[] = {bf_bufs, pending_bufs};
            memset(y16_bf16.contents(), 0x5a, sc.rows * 2ull);
            CHECK(!disp->time_gemv_batch(views, bufs, 2, kF11ControlVariant, timing, busy) &&
                      busy.field == "in_flight" && timing.dispatches == 0 &&
                      *static_cast<const uint16_t *>(y16_bf16.contents()) == 0x5a5a,
                  "sync_timed_batch", "a conflict in the last view allowed a partial submission");

            DecodeView decode;
            decode.rows = sc.rows;
            decode.k = sc.k;
            decode.weights = pv_f11b.weights;
            decode.exception_mode = pv_f11b.exception_mode;
            decode.exceptions = pv_f11b.exceptions;
            decode.exception_base = exc_base;
            decode.exception_length = esc.size();
            decode.output_bf16 = shared.slice(0, nw * 2ull);
            const DecodeBuffers dec_bufs{&w_f11_buf, &exc_b_buf, &shared};
            CHECK(!disp->run_f11_decode(decode, dec_bufs, busy) && busy.field == "in_flight",
                  "sync_decode", "decode overwrote a pending output");
            CHECK(!disp->run_f11_decode_dec4(decode, dec_bufs, F11DecodeKind::kDec4Words, busy) &&
                      busy.field == "in_flight",
                  "sync_decode_dec4", "dec4 overwrote a pending output");
            CHECK(!disp->run_control_f11_decode(reb_buf, exc_b_buf, shared, sc.rows, sc.k, esc.size(), busy) &&
                      busy.field == "in_flight",
                  "sync_control_decode", "control decode overwrote a pending output");
            CHECK(!disp->run_control_gemv_bf16(w_bf16_buf, x_f32_buf, shared, sc.rows, sc.k, busy) &&
                      busy.field == "in_flight",
                  "sync_control_bf16", "control BF16 overwrote a pending output");
            CHECK(!disp->run_control_gemv_f11(reb_buf, exc_b_buf, x_f32_buf, shared, sc.rows, sc.k, esc.size(), busy) &&
                      busy.field == "in_flight",
                  "sync_control_f11", "control F11 overwrote a pending output");

            SwiGluView sv;
            sv.inter = 4;
            sv.gate_up_bf16 = x_bf16_buf.slice(0, static_cast<uint64_t>(sv.inter) * 4ull);
            sv.mid_bf16 = shared.slice(0, static_cast<uint64_t>(sv.inter) * 2ull);
            sv.output_flags = kOutputBf16;
            CHECK(!disp->run_swiglu(sv, {&x_bf16_buf, &shared, nullptr, nullptr}, busy) && busy.field == "in_flight",
                  "sync_swiglu", "SwiGLU overwrote a pending output");

            WeightedSumView wsv;
            wsv.dim = sc.rows;
            wsv.count = 1;
            wsv.weights[0] = 1.0f;
            wsv.inputs_bf16 = x_bf16_buf.slice(0, static_cast<uint64_t>(sc.rows) * 2ull);
            wsv.sum_bf16 = shared.slice(0, static_cast<uint64_t>(sc.rows) * 2ull);
            wsv.output_flags = kOutputBf16;
            CHECK(!disp->run_weighted_sum(wsv, {&x_bf16_buf, &shared, nullptr, nullptr}, busy) &&
                      busy.field == "in_flight",
                  "sync_weighted_sum", "weighted sum overwrote a pending output");

            CHECK(disp->wait(batch, timing, err) && memcmp(shared.contents(), ref_f32.data(), sc.rows * 4ull) == 0,
                  "sync_pending_result", "the pending output changed");
            CHECK(disp->time_gemv_batch(views, bufs, 2, kF11ControlVariant, timing, err) && timing.dispatches == 2 &&
                      disp->run_f11_decode(decode, dec_bufs, err) && memcmp(shared.contents(), w.data(), nw * 2ull) == 0,
                  "sync_after_wait", err.format());
            CHECK(!disp->run_control_f11_decode(reb_buf, exc_b_buf, shared, sc.rows, sc.k, UINT64_MAX, busy) &&
                      busy.field == "buffers" &&
                      !disp->run_control_gemv_f11(reb_buf, exc_b_buf, x_f32_buf, shared, sc.rows, sc.k, UINT64_MAX,
                                                  busy) &&
                      busy.field == "buffers",
                  "control_exc_overflow", "overflowing control exception length was accepted");

            // A batch that reads what one in flight writes is refused, unless it is committed behind it. The
            // long batch is still running then, and its last dispatch writes the input of the other.
            SwiGluView half;
            half.inter = sc.rows / 2;
            half.gate_up_bf16 = pv_bf16.output_bf16;
            half.mid_bf16 = shared.slice(pending.output_f32.length_bytes, sc.rows);
            const SwiGluBuffers half_bufs{&y16_bf16, &shared, nullptr, nullptr};
            auto *mid = static_cast<uint8_t *>(shared.contents()) + half.mid_bf16.offset_bytes;
            CHECK(disp->run_gemv(pv_bf16, bf_bufs, err) && disp->run_swiglu(half, half_bufs, err), "after_serial", err.format());
            const std::vector<uint8_t> want(mid, mid + sc.rows);
            bool behind = true;
            for (int i = 0; i < 50 && behind; ++i) {
                memset(y16_bf16.contents(), 0x5a, sc.rows * 2ull);
                memset(mid, 0x5a, sc.rows);
                CommandBatch early, after;
                behind = disp->begin_batch(early, err);
                for (uint32_t n = 2; n < 66 && behind; ++n) {
                    ProjectionView extra = pending;
                    extra.output_f32.offset_bytes = n * pending.output_f32.length_bytes;
                    behind = disp->encode_gemv(early, extra, pending_bufs, kF11ControlVariant, err);
                }
                GemvTiming late;
                behind = behind && disp->encode_gemv(early, pv_bf16, bf_bufs, kF11ControlVariant, err) &&
                         disp->commit_early(early, err) && disp->begin_batch(after, err) &&
                         disp->encode_swiglu(after, half, half_bufs, err) &&
                         !disp->commit(after, busy) && busy.field == "in_flight" && disp->commit_after(after, early, err) &&
                         disp->wait(after, timing, err) && disp->wait(early, late, err) && late.end_seconds > 0.0 &&
                         late.end_seconds <= late.wall_seconds && !memcmp(mid, want.data(), want.size());
            }
            CHECK(behind, "after_early", "a batch behind one in flight was refused or read its input too soon: " + err.format());
            reports.push_back({"synchronous_in_flight_conflicts", sc.rows, sc.k, 0, g_failures == before});
        }
    }

    // 6. Non-contiguous slots in one shared buffer + boundary exception windows (empty, mod-4, exact kSlack).
    {
        const int32_t rows = 16, k = 512;
        const size_t nw = static_cast<size_t>(rows) * k;
        const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);
        SplitMix64 rng(seed + 3000ull);
        std::vector<uint16_t> w_empty(nw);
        for (size_t i = 0; i < nw; ++i) {
            const uint16_t mant = static_cast<uint16_t>(rng.next() & 0x7fu);
            const uint16_t sign = static_cast<uint16_t>(rng.next() & 1u);
            w_empty[i] = static_cast<uint16_t>((sign << 15) | ((120u + (rng.next() % 7u)) << 7) | mant);
        }
        std::vector<uint16_t> w_exc(nw);
        for (size_t i = 0; i < nw; ++i) w_exc[i] = gen_finite_weight_bf16(rng, 0.03);
        auto x = make_dense_bf16_vec(k, seed + 3001ull, 1.0f);

        std::vector<uint8_t> blk_empty(blk_bytes, 0), esc_empty;
        CHECK(f11::encode_k(w_empty.data(), rows, k, blk_empty.data(), esc_empty, 777ull) && esc_empty.empty(),
              "empty_exc_enc", "expected empty exception window");

        DeviceBuffer shared_w;
        const uint64_t slot_b_off = 65536ull;  // Non-contiguous gap between slot A (0) and slot B (65536)
        CHECK(disp->alloc_shared(slot_b_off + blk_bytes, shared_w, err), "noncontig_alloc", err.format());
        memset(shared_w.contents(), 0xA5, shared_w.bytes());
        memcpy(static_cast<uint8_t *>(shared_w.contents()) + slot_b_off, blk_empty.data(), blk_bytes);
        CHECK(disp->bind_f11_k_block(shared_w, F11KBinding{slot_b_off, rows, k, 777ull, 0ull}, err),
              "noncontig_bind", err.format());

        // Empty window at nonzero base (bounded: 8 bytes slack; global: 777 + 8 bytes at logical end).
        DeviceBuffer exc_empty_b, exc_empty_g, x_buf, y16, y32;
        CHECK(disp->alloc_shared(f11::kSlack, exc_empty_b, err) &&
                  disp->alloc_shared(777ull + f11::kSlack, exc_empty_g, err) &&
                  disp->alloc_shared(k * 2ull, x_buf, err) &&
                  disp->alloc_shared(rows * 2ull, y16, err) &&
                  disp->alloc_shared(rows * 4ull, y32, err),
              "empty_win_alloc", err.format());
        memset(exc_empty_b.contents(), 0, exc_empty_b.bytes());
        memset(exc_empty_g.contents(), 0, exc_empty_g.bytes());
        memcpy(x_buf.contents(), x.data(), k * 2ull);

        std::vector<float> ref_f32(rows);
        gemv_bf16_ref(w_empty.data(), rows, k, x.data(), ref_f32.data(), nullptr);

        ProjectionView pv;
        pv.route_rank = 5;
        pv.expert_id = 42;
        pv.physical_slot = 1;
        pv.rows = rows;
        pv.k = k;
        pv.layout = WeightLayout::kF11K;
        pv.weights = shared_w.slice(slot_b_off, blk_bytes);
        pv.exception_mode = ExceptionBindingMode::kBoundedWindow;
        pv.exceptions = exc_empty_b.slice(0, f11::kSlack);
        pv.exception_base = 777ull;
        pv.exception_length = 0ull;
        pv.input = x_buf.slice(0, k * 2ull);
        pv.output_bf16 = y16.slice(0, rows * 2ull);
        pv.output_f32 = y32.slice(0, rows * 4ull);
        pv.output_flags = kOutputBf16 | kOutputF32;

        CHECK(disp->run_gemv(pv, {&shared_w, &exc_empty_b, &x_buf, &y16, &y32}, err), "empty_b_run", err.format());
        CHECK(memcmp(y32.contents(), ref_f32.data(), rows * 4ull) == 0, "empty_b_cmp", "empty bounded mismatch");

        pv.exception_mode = ExceptionBindingMode::kGlobalList;
        pv.exceptions = exc_empty_g.slice(0, 777ull + f11::kSlack);
        CHECK(disp->run_gemv(pv, {&shared_w, &exc_empty_g, &x_buf, &y16, &y32}, err), "empty_g_run", err.format());
        CHECK(memcmp(y32.contents(), ref_f32.data(), rows * 4ull) == 0, "empty_g_cmp", "empty global mismatch");

        // Test all 4 mod-4 base residues (0, 1, 2, 3) and exact logical_end % 4 == 0 with exact 8-byte kSlack.
        std::vector<float> ref_exc_f32(rows);
        gemv_bf16_ref(w_exc.data(), rows, k, x.data(), ref_exc_f32.data(), nullptr);
        for (uint64_t mod = 0; mod < 4; ++mod) {
            std::vector<uint8_t> blk_m(blk_bytes, 0), esc_m;
            const uint64_t base = 100ull + mod;
            CHECK(f11::encode_k(w_exc.data(), rows, k, blk_m.data(), esc_m, base), "mod4_enc", "encode_k failed");
            // Pad esc_m up to a multiple of 4 in one synthetic case? No: test exact esc_m.size() + kSlack!
            const uint64_t b_len = std::max(esc_m.size() + f11::kSlack, (esc_m.size() & ~3ull) + 8ull);
            const uint64_t g_len = std::max(base + esc_m.size() + f11::kSlack, ((base + esc_m.size()) & ~3ull) + 8ull);
            DeviceBuffer eb, eg;
            CHECK(disp->alloc_shared(b_len, eb, err) && disp->alloc_shared(g_len, eg, err), "mod4_alloc", err.format());
            memset(eb.contents(), 0, b_len);
            memcpy(eb.contents(), esc_m.data(), esc_m.size());
            memset(eg.contents(), 0, g_len);
            memcpy(static_cast<uint8_t *>(eg.contents()) + base, esc_m.data(), esc_m.size());
            memcpy(shared_w.contents(), blk_m.data(), blk_bytes);
            // The block at offset 0 is rewritten for each residue, so it is bound again each time.
            CHECK(disp->bind_f11_k_block(shared_w, F11KBinding{0, rows, k, base, esc_m.size()}, err),
                  "mod4_bind", err.format());

            ProjectionView pvm = pv;
            pvm.weights = shared_w.slice(0, blk_bytes);
            pvm.exception_base = base;
            pvm.exception_length = esc_m.size();
            pvm.exception_mode = ExceptionBindingMode::kBoundedWindow;
            pvm.exceptions = eb.slice(0, b_len);
            CHECK(disp->run_gemv(pvm, {&shared_w, &eb, &x_buf, &y16, &y32}, err), "mod4_b_run", err.format());
            CHECK(memcmp(y32.contents(), ref_exc_f32.data(), rows * 4ull) == 0, "mod4_b_cmp", "mod4 bounded mismatch");

            pvm.exception_mode = ExceptionBindingMode::kGlobalList;
            pvm.exceptions = eg.slice(0, g_len);
            CHECK(disp->run_gemv(pvm, {&shared_w, &eg, &x_buf, &y16, &y32}, err), "mod4_g_run", err.format());
            CHECK(memcmp(y32.contents(), ref_exc_f32.data(), rows * 4ull) == 0, "mod4_g_cmp", "mod4 global mismatch");
        }
        reports.push_back({"noncontiguous_and_boundary_windows", rows, k, 0, g_failures == 0});
    }

    // 7. Exhaustive SwiGLU test across all 65,536 BF16 gate patterns, separating non-subnormal domain
    // from Metal's hardware FP32 FTZ/DAZ subnormal flushing domain.
    uint32_t norm_count = 0;
    uint32_t norm_silu_max_ulp = 0;
    uint32_t norm_mid_bf16_diffs = 0;
    uint32_t norm_mid_f32_diffs = 0;
    uint32_t subnormal_count = 0;
    uint32_t subnormal_ftz_diffs = 0;
    uint32_t subnormal_unexpected_diffs = 0;
    {
        const int32_t inter = 65536;
        std::vector<uint16_t> gu(static_cast<size_t>(inter) * 2);
        auto up_vals = make_dense_bf16_vec(inter, seed + 5000ull, 2.0f);
        for (int i = 0; i < inter; ++i) {
            gu[i] = static_cast<uint16_t>(i);
            gu[static_cast<size_t>(inter) + i] = up_vals[i];
        }
        std::vector<uint16_t> host_mid16(inter);
        std::vector<float> host_mid32(inter), host_silu32(inter);
        swiglu_bf16_ref(gu.data(), inter, host_mid16.data(), host_mid32.data(), host_silu32.data());

        DeviceBuffer gu_buf, m16_buf, m32_buf, s32_buf;
        CHECK(disp->alloc_shared(inter * 4ull, gu_buf, err) &&
                  disp->alloc_shared(inter * 2ull, m16_buf, err) &&
                  disp->alloc_shared(inter * 4ull, m32_buf, err) &&
                  disp->alloc_shared(inter * 4ull, s32_buf, err),
              "swiglu_65k_alloc", err.format());
        memcpy(gu_buf.contents(), gu.data(), inter * 4ull);

        SwiGluView sv;
        sv.inter = inter;
        sv.gate_up_bf16 = gu_buf.slice(0, inter * 4ull);
        sv.mid_bf16 = m16_buf.slice(0, inter * 2ull);
        sv.mid_f32 = m32_buf.slice(0, inter * 4ull);
        sv.silu_f32 = s32_buf.slice(0, inter * 4ull);
        sv.output_flags = kOutputBf16 | kOutputF32 | kOutputAuxF32;
        CHECK(disp->run_swiglu(sv, {&gu_buf, &m16_buf, &m32_buf, &s32_buf}, err), "swiglu_65k_run", err.format());

        const auto *gpu_m16 = static_cast<const uint16_t *>(m16_buf.contents());
        const auto *gpu_m32 = static_cast<const float *>(m32_buf.contents());
        const auto *gpu_s32 = static_cast<const float *>(s32_buf.contents());
        for (int i = 0; i < inter; ++i) {
            if (!bf16_is_finite(gu[i])) continue;
            const bool any_subnormal =
                is_f32_subnormal(f32_bits(bf16_to_f32(gu[i]))) ||
                is_f32_subnormal(f32_bits(host_silu32[i])) ||
                is_f32_subnormal(f32_bits(host_mid32[i]));
            if (!any_subnormal) {
                ++norm_count;
                const uint32_t ulp = ulp_diff_f32(gpu_s32[i], host_silu32[i]);
                if (ulp > norm_silu_max_ulp) norm_silu_max_ulp = ulp;
                if (gpu_m16[i] != host_mid16[i]) ++norm_mid_bf16_diffs;
                if (f32_bits(gpu_m32[i]) != f32_bits(host_mid32[i])) ++norm_mid_f32_diffs;
            } else {
                ++subnormal_count;
                if (gpu_m16[i] != host_mid16[i]) {
                    const bool is_signed_zero = (gpu_m16[i] & 0x7fffu) == 0u;
                    const bool sign_matches = (gpu_m16[i] & 0x8000u) == (host_mid16[i] & 0x8000u);
                    if (is_signed_zero && sign_matches) {
                        ++subnormal_ftz_diffs;
                    } else {
                        ++subnormal_unexpected_diffs;
                    }
                }
            }
        }
        CHECK(norm_count > 64000u, "swiglu_65k_norm_count",
              "unexpectedly small non-subnormal count: " + std::to_string(norm_count));
        CHECK(norm_silu_max_ulp <= kExpMaxUlp, "swiglu_65k_norm_ulp",
              "non-subnormal SiLU is " + std::to_string(norm_silu_max_ulp) + " ULP from the host's");
        CHECK(norm_mid_bf16_diffs == 0u, "swiglu_65k_norm_bf16",
              "non-subnormal SwiGLU BF16 diffs: " + std::to_string(norm_mid_bf16_diffs));
        CHECK(norm_mid_f32_diffs == 0u, "swiglu_65k_norm_f32",
              "non-subnormal SwiGLU FP32 diffs: " + std::to_string(norm_mid_f32_diffs));
        CHECK(subnormal_unexpected_diffs == 0u, "swiglu_65k_subnormal_ftz",
              "unexpected non-FTZ subnormal diffs: " + std::to_string(subnormal_unexpected_diffs));
        reports.push_back({"swiglu_exhaustive_65536", inter, 2, 0, g_failures == 0});
    }

    // 8. Synthetic Qwen4-shaped single-expert chain (1024x2048 -> SwiGLU(512) -> 2048x512).
    SingleExpertRunResult chain_res;
    {
        ValidatedExpertSlot slot;
        slot.desc.group = ExpertGroup::kMain;
        slot.desc.group_layer = 0;
        slot.desc.expert = 0;
        slot.desc.layer_file_id = 0;
        slot.desc.slot_range = ByteRange{0, 0, kQwen4SlotBytes};

        const uint64_t b0 = f11::expert_block_bytes(kQwen4GateUpRows, kQwen4HiddenSize);
        const uint64_t b1 = f11::expert_block_bytes(kQwen4DownRows, kQwen4MoeInter);
        const uint64_t exc_base0 = 12345ull;

        SplitMix64 rng(seed + 7000ull);
        std::vector<uint16_t> w0(static_cast<size_t>(kQwen4GateUpRows) * kQwen4HiddenSize);
        std::vector<uint16_t> w1(static_cast<size_t>(kQwen4DownRows) * kQwen4MoeInter);
        for (auto &v : w0) v = gen_finite_weight_bf16(rng, 0.03);
        for (auto &v : w1) v = gen_finite_weight_bf16(rng, 0.03);

        slot.slot_packed.assign(kQwen4SlotBytes, 0);
        std::vector<uint8_t> esc0, esc1;
        CHECK(f11::encode_k(w0.data(), kQwen4GateUpRows, kQwen4HiddenSize,
                            slot.slot_packed.data(), esc0, exc_base0),
              "chain_enc0", "encode_k gate_up failed");
        const uint64_t exc_base1 = exc_base0 + esc0.size();
        CHECK(f11::encode_k(w1.data(), kQwen4DownRows, kQwen4MoeInter,
                            slot.slot_packed.data() + b0, esc1, exc_base1),
              "chain_enc1", "encode_k down failed");

        slot.combined_exceptions = esc0;
        slot.combined_exceptions.insert(slot.combined_exceptions.end(), esc1.begin(), esc1.end());
        slot.source_bf16 = {w0, w1};
        slot.cpu_decoded_bf16 = {w0, w1};

        ExpertProjectionDescriptor p0, p1;
        p0.projection_index = 0;
        p0.tensor_name = "synthetic.gate_up_proj";
        p0.rows = kQwen4GateUpRows;
        p0.k = kQwen4HiddenSize;
        p0.relative_offset = 0;
        p0.packed_bytes = b0;
        p0.raw_bf16_bytes = static_cast<uint64_t>(p0.rows) * p0.k * 2ull;
        p0.packed_range = ByteRange{0, 0, b0};
        p0.exception_range = ByteRange{1, exc_base0, esc0.size()};

        p1.projection_index = 1;
        p1.tensor_name = "synthetic.down_proj";
        p1.rows = kQwen4DownRows;
        p1.k = kQwen4MoeInter;
        p1.relative_offset = b0;
        p1.packed_bytes = b1;
        p1.raw_bf16_bytes = static_cast<uint64_t>(p1.rows) * p1.k * 2ull;
        p1.packed_range = ByteRange{0, b0, b1};
        p1.exception_range = ByteRange{1, exc_base1, esc1.size()};

        slot.desc.combined_exception_range = ByteRange{1, exc_base0, slot.combined_exceptions.size()};
        slot.desc.projections = {p0, p1};

        DeviceBuffer global_exc_buf;
        const uint64_t g_bytes = exc_base0 + slot.combined_exceptions.size() + f11::kSlack;
        CHECK(disp->alloc_shared(g_bytes, global_exc_buf, err), "chain_gexc_alloc", err.format());
        memset(global_exc_buf.contents(), 0, g_bytes);
        memcpy(static_cast<uint8_t *>(global_exc_buf.contents()) + exc_base0,
               slot.combined_exceptions.data(), slot.combined_exceptions.size());

        auto x_ffn = make_dense_bf16_vec(kQwen4HiddenSize, seed + 8001ull, 1.0f);
        auto x_down = make_dense_bf16_vec(kQwen4MoeInter, seed + 8002ull, 1.0f);

        CHECK(run_single_expert_parity(*disp, slot, &global_exc_buf, x_ffn, x_down,
                                       /*run_controls=*/true, /*require_finite_outputs=*/true,
                                       chain_res, err) &&
                  chain_res.passed,
              "chain_parity", err.ok() ? "parity failure recorded" : err.format());
        reports.push_back({"synthetic_qwen4_chain", kQwen4GateUpRows, kQwen4HiddenSize,
                           chain_res.chained_gate_up.fallback_groups, chain_res.passed});

        // Exercise the full walk's six dispatches and the same bindings twice. Changing just
        // one source row must then distinguish both packed runs from the Metal BF16 baseline.
        {
            const int before = g_failures;
            fixtures::SweepBuffers buffers;
            if (!fixtures::alloc_sweep_buffers(*disp, buffers, err)) {
                fail("sweep_alloc", err.format());
            } else {
                const auto ids = buffers.ids();
                fixtures::CoverageLedger ledger;
                fixtures::SweepTotals totals;
                fixtures::FullFailures failures;
                fixtures::SweepChecks checks{ledger, totals, failures};
                fixtures::SweepSlotCost cost;
                const auto sweep = [&]() {
                    return fixtures::time_sweep_slot(*disp, slot, global_exc_buf, x_ffn, x_down, buffers, cost, err, &checks);
                };
                for (int i = 0; i < 2; ++i) {
                    CHECK(sweep() && cost.dispatches == 6 && buffers.ids() == ids && buffers.device_bytes() == 8587264 &&
                              buffers.allocated_bytes == buffers.device_bytes(), "sweep_reuse", err.format());
                }
                CHECK(!failures.count && totals.passed(2) && ledger.records() == 8 &&
                          totals.packed_bytes == 2 * kQwen4SlotBytes && totals.exception_bytes == 2 * slot.combined_exceptions.size() &&
                          totals.paths[1][0].gpu_direct == 512 && totals.paths[1][1].gpu_direct == 1024,
                      "sweep_clean", "missing host, output or path comparisons");
                const auto saved = slot.source_bf16[1];
                std::fill_n(slot.source_bf16[1].begin() + 7 * kQwen4MoeInter, kQwen4MoeInter, 0);
                CHECK(sweep() && failures.count == 4 && totals.f32_diffs == 2 && totals.bf16_diffs == 2 &&
                          failures.first.size() == 4 && failures.first[0].comparison == "control" &&
                          failures.first[2].comparison == "candidate" && !totals.passed(3),
                      "sweep_wrong_source", "each F11 run must differ at both outputs");
                for (const auto &f : failures.first) {
                    CHECK(f.projection == 1 && f.difference.element == 7 && f.difference.expected_bits == 0 &&
                              f.difference.actual_bits != 0, "sweep_wrong_row", f.difference.text);
                }
                slot.source_bf16[1] = saved;
                slot.nonfinite_weight_count = 1;
                CHECK(!sweep() && err.field == "nonfinite_weights" && cost.dispatches == 0,
                      "sweep_nonfinite_weight", "nonfinite weights reached dispatch");
                slot.nonfinite_weight_count = 0;
            }
            reports.push_back({"full_sweep_slot", kQwen4GateUpRows, kQwen4HiddenSize, 0, g_failures == before});
        }

        {
            using fixtures::Fault;
            const int before = g_failures;
            fixtures::SweepBuffers buffers;
            const bool ready = fixtures::alloc_sweep_buffers(*disp, buffers, err);
            CHECK(ready, "faults", err.format());
            for (Fault fault : {Fault::kOutputBit, Fault::kException, Fault::kNone}) {
                if (!ready) break;
                fixtures::CoverageLedger ledger;
                fixtures::SweepTotals totals;
                fixtures::FullFailures failures;
                fixtures::SweepChecks checks{ledger, totals, failures};
                fixtures::SweepSlotCost cost;
                fixtures::ProjectionProbe probe;
                probe.fault = fault;
                if (!fixtures::time_sweep_slot(*disp, slot, global_exc_buf, x_ffn, x_down, buffers, cost, err,
                                               &checks, &probe)) {
                    fail("faults", err.format());
                    continue;
                }
                CHECK(memcmp(static_cast<uint8_t *>(global_exc_buf.contents()) + exc_base0, esc0.data(), esc0.size()) == 0 &&
                          std::equal(esc0.begin(), esc0.end(), slot.combined_exceptions.begin()),
                      "fault_isolation", "gate/up exceptions changed outside the private window");
                if (fault == Fault::kNone) {
                    CHECK(!failures.count && totals.passed(1), "fault_none", "clean sweep failed after probes");
                    continue;
                }
                if (fault == Fault::kException) {
                    CHECK(probe.row > 0 && probe.row < kQwen4GateUpRows && (probe.original ^ probe.altered) == 128,
                          "exception_bit", "expected one changed exponent bit");
                    if (!probe.refusal.empty()) {
                        CHECK(cost.dispatches == 2 && !failures.count, "exception_refusal", "wrong refusal point");
                        continue;
                    }
                }
                CHECK(cost.dispatches == 6 && totals.f32_diffs == 1 && !totals.nonfinite && !failures.first.empty(),
                      "fault_detection", "expected a single bad FP32 row");
                for (const auto &f : failures.first) {
                    const auto &d = f.difference;
                    CHECK(f.projection == 0 && f.comparison == "candidate" && d.located && d.element == probe.row &&
                              d.actual_bits != d.expected_bits, "fault_location", d.text);
                    if (fault == Fault::kOutputBit) {
                        CHECK(failures.count == 1 && d.stage == "output_f32" && d.element == 7 &&
                                  (d.expected_bits ^ d.actual_bits) == 1, "fault_output_bit", d.text);
                    }
                }
            }
            reports.push_back({"projection_faults", kQwen4GateUpRows, kQwen4HiddenSize, 0, g_failures == before});
        }

        // 8a. Each SwiGLU FP32 comparison between an F11 path and the BF16 path must fail on a
        // one-bit difference, and on nothing else: one failure, at the flipped word.
        {
            const int before = g_failures;
            struct FaultCase {
                ParityFaultStage stage;
                const char *failure_stage;
            };
            const FaultCase fault_cases[] = {
                {ParityFaultStage::kSwiGluMidF32F11Bounded, "swiglu_mid_f32_f11_vs_bf16"},
                {ParityFaultStage::kSwiGluSiluF32F11Bounded, "swiglu_silu_f32_f11_vs_bf16"},
                {ParityFaultStage::kSwiGluMidF32F11Global, "swiglu_mid_f32_f11_global_vs_bf16"},
                {ParityFaultStage::kSwiGluSiluF32F11Global, "swiglu_silu_f32_f11_global_vs_bf16"},
            };
            for (const auto &fc : fault_cases) {
                ParityFault fault;
                fault.stage = fc.stage;
                fault.index = 3;
                fault.xor_bits = 1u;
                SingleExpertRunResult fault_res;
                const bool ran = run_single_expert_parity(*disp, slot, &global_exc_buf, x_ffn, x_down,
                                                          /*run_controls=*/true,
                                                          /*require_finite_outputs=*/true,
                                                          fault_res, err, &fault);
                const bool caught =
                    ran && !fault_res.passed && fault_res.failures.size() == 1 &&
                    fault_res.failures[0].stage == fc.failure_stage && fault_res.failures[0].index == 3 &&
                    (fault_res.failures[0].expected_bits ^ fault_res.failures[0].actual_bits) == 1u;
                CHECK(caught, fc.failure_stage,
                      ran ? "one-bit fault was not reported as exactly this stage's failure" : err.format());
            }
            // The BF16 path's SiLU against the host: past the bound it is a failure at the altered
            // word, at the bound it is not. Either way the F11 paths no longer match the altered
            // BF16 word, which their own comparisons report. The word is moved from the device's
            // value, which is up to `clean_ulp` from the host's already.
            const uint32_t clean_ulp = chain_res.chained_swiglu.silu_max_ulp_vs_host;
            const uint32_t clean_bits = chain_res.chained_swiglu.sample_silu_f32_bits[3];
            for (const bool beyond : {true, false}) {
                if (!beyond && clean_ulp >= kExpMaxUlp) continue;
                const uint32_t move = beyond ? kExpMaxUlp + 1u + clean_ulp : kExpMaxUlp - clean_ulp;
                ParityFault fault;
                fault.stage = ParityFaultStage::kSwiGluSiluF32Bf16;
                fault.index = 3;
                fault.xor_bits = clean_bits ^ (clean_bits + move);
                SingleExpertRunResult fault_res;
                const bool ran = run_single_expert_parity(*disp, slot, &global_exc_buf, x_ffn, x_down,
                                                          /*run_controls=*/true,
                                                          /*require_finite_outputs=*/true,
                                                          fault_res, err, &fault);
                uint32_t host_failures = 0, f11_failures = 0, other_failures = 0;
                for (const auto &f : fault_res.failures) {
                    if (f.stage == "swiglu_silu_f32_vs_host" && f.index == 3 && f.actual_bits == clean_bits + move) {
                        ++host_failures;
                    } else if (f.stage == "swiglu_silu_f32_f11_vs_bf16" || f.stage == "swiglu_silu_f32_f11_global_vs_bf16") {
                        ++f11_failures;
                    } else {
                        ++other_failures;
                    }
                }
                CHECK(ran && !fault_res.passed && other_failures == 0 && f11_failures == 2 &&
                          host_failures == (beyond ? 1u : 0u) &&
                          (fault_res.chained_swiglu.silu_max_ulp_vs_host > kExpMaxUlp) == beyond,
                      beyond ? "swiglu_silu_f32_vs_host_beyond" : "swiglu_silu_f32_vs_host_at_bound",
                      ran ? "SiLU moved by " + std::to_string(move) + " ULP gave " + std::to_string(host_failures) +
                                " host, " + std::to_string(f11_failures) + " F11 and " + std::to_string(other_failures) +
                                " other failure(s)"
                          : err.format());
            }
            reports.push_back({"swiglu_f32_fault_injection", kQwen4MoeInter, 2, 0, g_failures == before});
        }

        // 8b. control kernels that were asked for must run or fail the call, never be skipped.
        {
            const int before = g_failures;
            std::unique_ptr<Dispatcher> no_p0;
            ComputeError p0_err;
            CHECK(Dispatcher::create(kernels_path, "", no_p0, p0_err) && no_p0 && !no_p0->has_control_kernels(),
                  "no_control_create", p0_err.format());
            if (no_p0) {
                SingleExpertRunResult skipped_res;
                CHECK(!run_single_expert_parity(*no_p0, slot, &global_exc_buf, x_ffn, x_down,
                                                /*run_controls=*/true, /*require_finite_outputs=*/true,
                                                skipped_res, p0_err) &&
                          p0_err.field == "controls" && !skipped_res.passed,
                      "control_required", "requested control kernels were skipped instead of failing");
            }

            // An empty control kernel file is a broken control set, not a request for none.
            std::string empty_path = "/tmp/metal_empty_control.XXXXXX";
            const int fd = mkstemp(&empty_path[0]);
            CHECK(fd >= 0, "empty_control_tmp", "mkstemp failed");
            if (fd >= 0) {
                close(fd);
                std::unique_ptr<Dispatcher> empty_p0;
                CHECK(!Dispatcher::create(kernels_path, empty_path, empty_p0, p0_err) && !empty_p0 &&
                          p0_err.field == "control_kernels_path",
                      "empty_control_rejected", "empty control kernel file was accepted");
                unlink(empty_path.c_str());
            }
            reports.push_back({"controls_required", 0, 0, 0, g_failures == before});
        }
    }

    // 9. Malformed views must be rejected BEFORE dispatch without touching canary output buffers.
    {
        DeviceBuffer buf_w, buf_e, buf_x, buf_y;
        CHECK(disp->alloc_shared(65536ull, buf_w, err) &&
                  disp->alloc_shared(64ull, buf_e, err) &&
                  disp->alloc_shared(4096ull, buf_x, err) &&
                  disp->alloc_shared(4096ull, buf_y, err),
              "malformed_alloc", err.format());
        memset(buf_y.contents(), 0x5Au, 4096ull);
        std::vector<uint8_t> canary(4096ull, 0x5Au);

        ProjectionView bad_pv;
        bad_pv.rows = 1;  // unsupported
        bad_pv.k = 512;
        bad_pv.layout = WeightLayout::kBf16RowMajor;
        bad_pv.weights = buf_w.slice(0, 1024ull);
        bad_pv.input = buf_x.slice(0, 1024ull);
        bad_pv.output_bf16 = buf_y.slice(0, 2ull);
        bad_pv.output_flags = kOutputBf16;
        ComputeError rej_err;
        CHECK(!disp->run_gemv(bad_pv, {&buf_w, nullptr, &buf_x, &buf_y, nullptr}, rej_err),
              "malformed_gemv_reject", "expected pre-dispatch rejection");
        CHECK(memcmp(buf_y.contents(), canary.data(), 4096ull) == 0,
              "malformed_gemv_canary", "output buffer modified on rejected GEMV");

        DecodeView bad_dv;
        bad_dv.rows = 16;
        bad_dv.k = 512;
        bad_dv.weights = buf_w.slice(0, f11::expert_block_bytes(16, 512));
        bad_dv.exception_mode = ExceptionBindingMode::kBoundedWindow;
        bad_dv.exceptions = buf_e.slice(0, 4ull);  // too short for kSlack
        bad_dv.exception_base = 0;
        bad_dv.exception_length = 0;
        bad_dv.output_bf16 = buf_y.slice(0, 4096ull);
        CHECK(!disp->run_f11_decode(bad_dv, {&buf_w, &buf_e, &buf_y}, rej_err),
              "malformed_decode_reject", "expected pre-dispatch decode rejection");
        CHECK(memcmp(buf_y.contents(), canary.data(), 4096ull) == 0,
              "malformed_decode_canary", "output buffer modified on rejected decode");

        SwiGluView bad_sv;
        bad_sv.inter = 512;
        bad_sv.gate_up_bf16 = buf_y.slice(0, 2048ull);
        bad_sv.mid_bf16 = buf_y.slice(0, 1024ull);  // overlap!
        bad_sv.output_flags = kOutputBf16;
        CHECK(!disp->run_swiglu(bad_sv, {&buf_y, &buf_y, nullptr, nullptr}, rej_err),
              "malformed_swiglu_reject", "expected pre-dispatch swiglu rejection");
        CHECK(memcmp(buf_y.contents(), canary.data(), 4096ull) == 0,
              "malformed_swiglu_canary", "output buffer modified on rejected swiglu");
    }

    // 10. An F11 view is dispatched only with the exception range its block was validated
    // against. A view that declares another range would send the kernel's cursor outside the
    // bytes the caller bound, so it must be rejected before dispatch.
    {
        const int before = g_failures;
        const int32_t rows = 16, k = 512;
        const size_t nw = static_cast<size_t>(rows) * k;
        const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);
        SplitMix64 rng(seed + 9000ull);
        std::vector<uint16_t> w_a(nw), w_b(nw);
        for (auto &v : w_a) v = gen_finite_weight_bf16(rng, 0.03);
        for (auto &v : w_b) v = gen_finite_weight_bf16(rng, 0.06);
        auto x = make_dense_bf16_vec(k, seed + 9001ull, 1.0f);

        // Two slots, A then B, sharing one weight buffer and one exception list.
        const uint64_t base_a = 400ull;
        std::vector<uint8_t> blk_a(blk_bytes, 0), blk_b(blk_bytes, 0), esc_a, esc_b;
        CHECK(f11::encode_k(w_a.data(), rows, k, blk_a.data(), esc_a, base_a) && !esc_a.empty(),
              "bind_enc_a", "encode_k failed or produced no exceptions");
        const uint64_t base_b = base_a + esc_a.size();
        CHECK(f11::encode_k(w_b.data(), rows, k, blk_b.data(), esc_b, base_b) && !esc_b.empty(),
              "bind_enc_b", "encode_k failed or produced no exceptions");
        const uint64_t len_a = esc_a.size();
        const uint64_t len_b = esc_b.size();

        const uint64_t off_a = 0ull, off_b = blk_bytes;
        const uint64_t win_a_len = std::max(len_a + f11::kSlack, (len_a & ~3ull) + 8ull);
        const uint64_t list_len = base_b + len_b + f11::kSlack;
        const uint64_t dec_bytes = nw * 2ull;
        DeviceBuffer w_buf, win_a, list_buf, x_buf, y16, y32, dec_out;
        CHECK(disp->alloc_shared(2ull * blk_bytes, w_buf, err) &&
                  disp->alloc_shared(win_a_len, win_a, err) &&
                  disp->alloc_shared(list_len, list_buf, err) &&
                  disp->alloc_shared(k * 2ull, x_buf, err) &&
                  disp->alloc_shared(rows * 2ull, y16, err) &&
                  disp->alloc_shared(rows * 4ull, y32, err) &&
                  disp->alloc_shared(dec_bytes, dec_out, err),
              "bind_alloc", err.format());
        memcpy(static_cast<uint8_t *>(w_buf.contents()) + off_a, blk_a.data(), blk_bytes);
        memcpy(static_cast<uint8_t *>(w_buf.contents()) + off_b, blk_b.data(), blk_bytes);
        memset(win_a.contents(), 0, win_a_len);
        memcpy(win_a.contents(), esc_a.data(), len_a);
        memset(list_buf.contents(), 0, list_len);
        memcpy(static_cast<uint8_t *>(list_buf.contents()) + base_a, esc_a.data(), len_a);
        memcpy(static_cast<uint8_t *>(list_buf.contents()) + base_b, esc_b.data(), len_b);
        memcpy(x_buf.contents(), x.data(), k * 2ull);

        const auto fill_canaries = [&]() {
            memset(y16.contents(), 0x5A, rows * 2ull);
            memset(y32.contents(), 0x5A, rows * 4ull);
            memset(dec_out.contents(), 0x5A, dec_bytes);
        };
        const auto canaries_intact = [&]() {
            const auto all_5a = [](const void *p, uint64_t n) {
                const auto *b = static_cast<const uint8_t *>(p);
                for (uint64_t i = 0; i < n; ++i) {
                    if (b[i] != 0x5A) return false;
                }
                return true;
            };
            return all_5a(y16.contents(), rows * 2ull) && all_5a(y32.contents(), rows * 4ull) &&
                   all_5a(dec_out.contents(), dec_bytes);
        };
        fill_canaries();

        // The views a caller would build for slot A: bounded window and global list.
        ProjectionView pv_a;
        pv_a.rows = rows;
        pv_a.k = k;
        pv_a.layout = WeightLayout::kF11K;
        pv_a.weights = w_buf.slice(off_a, blk_bytes);
        pv_a.exception_mode = ExceptionBindingMode::kBoundedWindow;
        pv_a.exceptions = win_a.slice(0, win_a_len);
        pv_a.exception_base = base_a;
        pv_a.exception_length = len_a;
        pv_a.input = x_buf.slice(0, k * 2ull);
        pv_a.output_bf16 = y16.slice(0, rows * 2ull);
        pv_a.output_f32 = y32.slice(0, rows * 4ull);
        pv_a.output_flags = kOutputBf16 | kOutputF32;

        DecodeView dv_a;
        dv_a.rows = rows;
        dv_a.k = k;
        dv_a.weights = pv_a.weights;
        dv_a.exception_mode = ExceptionBindingMode::kBoundedWindow;
        dv_a.exceptions = pv_a.exceptions;
        dv_a.exception_base = base_a;
        dv_a.exception_length = len_a;
        dv_a.output_bf16 = dec_out.slice(0, dec_bytes);

        const auto gemv_rejected = [&](const ProjectionView &pv, const DeviceBuffer &exc) {
            ComputeError rej;
            return !disp->run_gemv(pv, {&w_buf, &exc, &x_buf, &y16, &y32}, rej) && rej.field == "f11_binding";
        };
        const auto decode_rejected = [&](const DecodeView &dv, const DeviceBuffer &exc) {
            ComputeError rej;
            return !disp->run_f11_decode(dv, {&w_buf, &exc, &dec_out}, rej) && rej.field == "f11_binding";
        };

        // (a) The block holds exceptions, the view declares none and binds an 8-byte window, so a
        // kernel that ran would read exception bytes past that window. Nothing is bound yet, so both entry points must refuse it.
        {
            ProjectionView pv = pv_a;
            pv.exception_length = 0ull;
            pv.exceptions = win_a.slice(0, f11::kSlack);
            DecodeView dv = dv_a;
            dv.exception_length = 0ull;
            dv.exceptions = pv.exceptions;
            CHECK(gemv_rejected(pv, win_a), "bind_unbound_gemv", "unbound F11 view with declared length 0 was dispatched");
            CHECK(decode_rejected(dv, win_a), "bind_unbound_decode", "unbound F11 decode with declared length 0 was dispatched");
        }

        // (b) Binding itself checks the records: a wrong length or base cannot be bound, and a
        // failed bind leaves the block unbound.
        ComputeError bind_err;
        CHECK(!disp->bind_f11_k_block(w_buf, F11KBinding{off_a, rows, k, base_a, 0ull}, bind_err) &&
                  bind_err.field == "f11_records",
              "bind_wrong_length", "binding with exception_length 0 was accepted");
        CHECK(!disp->bind_f11_k_block(w_buf, F11KBinding{off_a, rows, k, base_a + 4ull, len_a}, bind_err) &&
                  bind_err.field == "f11_records",
              "bind_wrong_base", "binding with a shifted exception_base was accepted");
        CHECK(!disp->bind_f11_k_block(w_buf, F11KBinding{off_a, rows, k, base_b, len_b}, bind_err) &&
                  bind_err.field == "f11_records",
              "bind_cross_slot", "slot A was bound to slot B's exception range");
        CHECK(gemv_rejected(pv_a, win_a), "bind_failed_leaves_unbound", "a failed bind left a usable binding");

        // (c) With both slots bound correctly, a view that departs from the binding is refused.
        CHECK(disp->bind_f11_k_block(w_buf, F11KBinding{off_a, rows, k, base_a, len_a}, bind_err) &&
                  disp->bind_f11_k_block(w_buf, F11KBinding{off_b, rows, k, base_b, len_b}, bind_err),
              "bind_ok", bind_err.format());
        {
            ProjectionView pv = pv_a;
            pv.exception_length = len_a - 1ull;
            CHECK(gemv_rejected(pv, win_a), "view_wrong_length", "view with a short exception_length was dispatched");
            DecodeView dv = dv_a;
            dv.exception_length = len_a - 1ull;
            CHECK(decode_rejected(dv, win_a), "decode_wrong_length", "decode with a short exception_length was dispatched");

            pv = pv_a;
            pv.exception_base = base_a + 4ull;
            CHECK(gemv_rejected(pv, win_a), "view_wrong_base", "view with a shifted exception_base was dispatched");
            dv = dv_a;
            dv.exception_base = base_a + 4ull;
            CHECK(decode_rejected(dv, win_a), "decode_wrong_base", "decode with a shifted exception_base was dispatched");

            // Cross-slot: slot A's block with slot B's range on the shared list, and the reverse.
            pv = pv_a;
            pv.exception_mode = ExceptionBindingMode::kGlobalList;
            pv.exceptions = list_buf.slice(0, list_len);
            pv.exception_base = base_b;
            pv.exception_length = len_b;
            CHECK(gemv_rejected(pv, list_buf), "view_cross_slot_a", "slot A was dispatched with slot B's range");
            pv.weights = w_buf.slice(off_b, blk_bytes);
            pv.exception_base = base_a;
            pv.exception_length = len_a;
            CHECK(gemv_rejected(pv, list_buf), "view_cross_slot_b", "slot B was dispatched with slot A's range");

            // An offset inside a bound block is not itself bound.
            pv = pv_a;
            pv.weights = w_buf.slice(off_a + 16ull, blk_bytes);
            CHECK(gemv_rejected(pv, win_a), "view_unbound_offset", "view at an unbound offset was dispatched");
        }
        CHECK(canaries_intact(), "bind_canary", "an output buffer was written by a rejected F11 dispatch");

        // (d) The matching views still run and agree with the host reference.
        std::vector<float> ref_a(rows), ref_b(rows);
        std::vector<uint16_t> ref_a_bf16(rows), ref_b_bf16(rows);
        gemv_bf16_ref(w_a.data(), rows, k, x.data(), ref_a.data(), ref_a_bf16.data());
        gemv_bf16_ref(w_b.data(), rows, k, x.data(), ref_b.data(), ref_b_bf16.data());
        CHECK(disp->run_gemv(pv_a, {&w_buf, &win_a, &x_buf, &y16, &y32}, err), "bind_ok_gemv_a", err.format());
        CHECK(memcmp(y32.contents(), ref_a.data(), rows * 4ull) == 0, "bind_ok_gemv_a_cmp", "slot A bounded mismatch");
        ProjectionView pv_b = pv_a;
        pv_b.weights = w_buf.slice(off_b, blk_bytes);
        pv_b.exception_mode = ExceptionBindingMode::kGlobalList;
        pv_b.exceptions = list_buf.slice(0, list_len);
        pv_b.exception_base = base_b;
        pv_b.exception_length = len_b;
        CHECK(disp->run_gemv(pv_b, {&w_buf, &list_buf, &x_buf, &y16, &y32}, err), "bind_ok_gemv_b", err.format());
        CHECK(memcmp(y32.contents(), ref_b.data(), rows * 4ull) == 0, "bind_ok_gemv_b_cmp", "slot B global mismatch");
        CHECK(disp->run_f11_decode(dv_a, {&w_buf, &win_a, &dec_out}, err), "bind_ok_decode_a", err.format());
        CHECK(memcmp(dec_out.contents(), w_a.data(), dec_bytes) == 0, "bind_ok_decode_a_cmp", "slot A decode mismatch");

        reports.push_back({"exception_binding_rejections", rows, k, 0, g_failures == before});

        // A successful replacement (even with identical metadata) or a failed validation
        // invalidates commands encoded against the old block. Slot B remains independent.
        const int before_rebind = g_failures;
        const F11KBinding bind_a{off_a, rows, k, base_a, len_a};
        const F11KBinding bind_b{off_b, rows, k, base_b, len_b};
        const ProjectionBuffers bufs_a{&w_buf, &win_a, &x_buf, &y16, &y32};
        const auto encode_a = [&](CommandBatch &batch) {
            return disp->begin_batch(batch, err) && disp->encode_gemv(batch, pv_a, bufs_a, kF11ControlVariant, err);
        };
        GemvTiming timing;
        for (bool valid : {true, false}) {
            fill_canaries();
            CommandBatch stale;
            CHECK(encode_a(stale), "rebind_encode", err.format());
            F11KBinding replacement = bind_a;
            if (!valid) ++replacement.exception_base;
            CHECK(disp->bind_f11_k_block(w_buf, replacement, err) == valid, "rebind_replace", err.format());
            CHECK(!disp->commit(stale, err) && err.field == "f11_binding" && !stale.in_flight(),
                  "rebind_stale", "a batch used a replaced or invalidated binding");
            if (stale.in_flight()) disp->wait(stale, timing, err);
            CHECK(!disp->commit(stale, err) && err.field == "batch" && canaries_intact(),
                  "rebind_failed_batch", "a stale batch wrote outputs or remained open");
            CHECK(disp->bind_f11_k_block(w_buf, bind_a, err), "rebind_restore", err.format());
        }
        CommandBatch live;
        CHECK(encode_a(live) && disp->bind_f11_k_block(w_buf, bind_b, err) && disp->commit(live, err),
              "rebind_disjoint", err.format());
        CHECK(!disp->bind_f11_k_block(w_buf, bind_a, err) && err.field == "in_flight",
              "rebind_busy", "an in-flight block was rebound");
        CHECK(disp->bind_f11_k_block(w_buf, bind_b, err), "rebind_other_slot", err.format());
        {
            std::unique_ptr<Dispatcher> other_disp;
            CHECK(Dispatcher::create(kernels_path, control_kernels_path, other_disp, err) && other_disp,
                  "rebind_other_disp_create", err.format());
            if (other_disp) {
                ComputeError other_err;
                CHECK(!other_disp->wait(live, timing, other_err) && other_err.field == "batch" && live.in_flight(),
                      "rebind_other_disp_wait", "another Dispatcher waited on a live batch");
                CHECK(!other_disp->bind_f11_k_block(w_buf, bind_a, other_err) && other_err.field == "weights",
                      "rebind_other_disp_bind", "another Dispatcher bound a foreign DeviceBuffer");
                CHECK(!other_disp->run_gemv(pv_a, bufs_a, other_err) && other_err.field == "weights",
                      "rebind_other_disp_gemv", "another Dispatcher ran a foreign DeviceBuffer");
                CHECK(!other_disp->run_control_f11_decode(w_buf, win_a, dec_out, rows, k, len_a, other_err) &&
                          other_err.field == "buffers",
                      "rebind_other_disp_control", "another Dispatcher ran a control kernel on a foreign DeviceBuffer");
            }
        }
        CHECK(disp->wait(live, timing, err) && memcmp(y32.contents(), ref_a.data(), rows * 4ull) == 0 &&
                  disp->run_gemv(pv_a, bufs_a, err) && disp->bind_f11_k_block(w_buf, bind_a, err),
              "rebind_after_wait", err.format());
        {
            DeviceBuffer tmp_w;
            CHECK(disp->alloc_shared(w_buf.bytes(), tmp_w, err), "rebind_tmp_alloc", err.format());
            memcpy(tmp_w.contents(), w_buf.contents(), w_buf.bytes());
            CHECK(disp->bind_f11_k_block(tmp_w, bind_a, err), "rebind_tmp_bind", err.format());

            fill_canaries();
            ProjectionView pv_tmp = pv_a;
            pv_tmp.weights = tmp_w.slice(off_a, blk_bytes);
            CommandBatch moved_ok_batch;
            CHECK(disp->begin_batch(moved_ok_batch, err) &&
                      disp->encode_gemv(moved_ok_batch, pv_tmp, {&tmp_w, &win_a, &x_buf, &y16, &y32},
                                        kF11ControlVariant, err),
                  "rebind_move_ok_encode", err.format());
            DeviceBuffer moved_ok_w = std::move(tmp_w);
            CHECK(disp->commit(moved_ok_batch, err) && disp->wait(moved_ok_batch, timing, err) &&
                      memcmp(y32.contents(), ref_a.data(), rows * 4ull) == 0,
                  "rebind_move_ok_commit", err.format());

            fill_canaries();
            pv_tmp.weights = moved_ok_w.slice(off_a, blk_bytes);
            CommandBatch moved_batch;
            CHECK(disp->begin_batch(moved_batch, err) &&
                      disp->encode_gemv(moved_batch, pv_tmp, {&moved_ok_w, &win_a, &x_buf, &y16, &y32},
                                        kF11ControlVariant, err),
                  "rebind_move_encode", err.format());
            DeviceBuffer moved_w = std::move(moved_ok_w);
            CHECK(disp->bind_f11_k_block(moved_w, bind_a, err) && !disp->commit(moved_batch, err) &&
                      err.field == "f11_binding" && !moved_batch.in_flight(),
                  "rebind_move_commit", "a batch survived rebind after DeviceBuffer move");
            CHECK(!disp->commit(moved_batch, err) && err.field == "batch" && canaries_intact(),
                  "rebind_move_poisoned", "stale moved batch remained open or wrote outputs");

            fill_canaries();
            ProjectionView pv_dead = pv_a;
            pv_dead.weights = moved_w.slice(off_a, blk_bytes);
            CommandBatch dead_batch;
            CHECK(disp->begin_batch(dead_batch, err) &&
                      disp->encode_gemv(dead_batch, pv_dead, {&moved_w, &win_a, &x_buf, &y16, &y32},
                                        kF11ControlVariant, err),
                  "rebind_destroy_encode", err.format());
            moved_w = DeviceBuffer{};
            CHECK(!disp->commit(dead_batch, err) && err.field == "f11_binding" && !dead_batch.in_flight(),
                  "rebind_destroy_commit", "a batch committed after its weight DeviceBuffer was destroyed");
            CHECK(!disp->commit(dead_batch, err) && err.field == "batch" && canaries_intact(),
                  "rebind_destroy_poisoned", "destroyed-weight batch remained open or wrote outputs");
        }
        reports.push_back({"f11_binding_lifetime", rows, k, 0, g_failures == before_rebind});

        // Concurrent threads sharing one Dispatcher and weight buffer must synchronize
        // submission numbering, InFlightLedger updates, and F11 binding table mutations.
        const int before_mt = g_failures;
        {
            DeviceBuffer y16_t0, y32_t0, y16_t1, y32_t1, y32_shared, x_shared;
            const bool mt_setup_ok =
                disp->bind_f11_k_block(w_buf, bind_a, err) && disp->bind_f11_k_block(w_buf, bind_b, err) &&
                disp->alloc_shared(rows * 2ull, y16_t0, err) && disp->alloc_shared(rows * 4ull, y32_t0, err) &&
                disp->alloc_shared(rows * 2ull, y16_t1, err) && disp->alloc_shared(rows * 4ull, y32_t1, err) &&
                disp->alloc_shared(rows * 4ull, y32_shared, err) && disp->alloc_shared(k * 2ull, x_shared, err);
            CHECK(mt_setup_ok, "mt_setup", err.format());
            if (mt_setup_ok) {
                const auto fill_0xA5 = [](DeviceBuffer &buf, uint64_t n) { memset(buf.contents(), 0xA5, n); };
                const auto all_0xA5 = [](const DeviceBuffer &buf, uint64_t n) {
                    const auto *p = static_cast<const uint8_t *>(buf.contents());
                    for (uint64_t i = 0; i < n; ++i) {
                        if (p[i] != 0xA5) return false;
                    }
                    return true;
                };
                const auto wait_flag = [](const std::atomic<bool> &flag, const std::atomic<bool> &abort_flag) {
                    while (!flag.load(std::memory_order_acquire)) {
                        if (abort_flag.load(std::memory_order_acquire)) return false;
                        std::this_thread::yield();
                    }
                    return true;
                };

                ProjectionView pv0 = pv_a;
                pv0.output_bf16 = y16_t0.slice(0, rows * 2ull);
                pv0.output_f32 = y32_t0.slice(0, rows * 4ull);
                ProjectionView pv1 = pv_b;
                pv1.output_bf16 = y16_t1.slice(0, rows * 2ull);
                pv1.output_f32 = y32_t1.slice(0, rows * 4ull);

                // Step 1: synchronized start barrier across concurrent batch submits on block A
                // and F11 rebind + sync GEMV on block B, checking canary overwrite and BF16+FP32.
                std::atomic<int> p1_failures{0};
                std::atomic<int> p1_ready{0};
                std::atomic<bool> p1_aborted{false};
                std::thread t0([&]() {
                    p1_ready.fetch_add(1, std::memory_order_acq_rel);
                    while (p1_ready.load(std::memory_order_acquire) < 2) {
                        if (p1_aborted.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                    for (int iter = 0; iter < 16; ++iter) {
                        fill_0xA5(y16_t0, rows * 2ull);
                        fill_0xA5(y32_t0, rows * 4ull);
                        CommandBatch batch;
                        ComputeError te;
                        GemvTiming tt;
                        if (!disp->begin_batch(batch, te) ||
                            !disp->encode_gemv(batch, pv0, {&w_buf, &win_a, &x_buf, &y16_t0, &y32_t0},
                                               kF11ControlVariant, te) ||
                            !disp->commit(batch, te) || !disp->wait(batch, tt, te) ||
                            memcmp(y16_t0.contents(), ref_a_bf16.data(), rows * 2ull) != 0 ||
                            memcmp(y32_t0.contents(), ref_a.data(), rows * 4ull) != 0) {
                            p1_aborted.store(true, std::memory_order_release);
                            ++p1_failures;
                            return;
                        }
                    }
                });
                std::thread t1([&]() {
                    p1_ready.fetch_add(1, std::memory_order_acq_rel);
                    while (p1_ready.load(std::memory_order_acquire) < 2) {
                        if (p1_aborted.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                    for (int iter = 0; iter < 16; ++iter) {
                        fill_0xA5(y16_t1, rows * 2ull);
                        fill_0xA5(y32_t1, rows * 4ull);
                        ComputeError te;
                        if (!disp->bind_f11_k_block(w_buf, bind_b, te) ||
                            !disp->run_gemv(pv1, {&w_buf, &list_buf, &x_buf, &y16_t1, &y32_t1}, te) ||
                            memcmp(y16_t1.contents(), ref_b_bf16.data(), rows * 2ull) != 0 ||
                            memcmp(y32_t1.contents(), ref_b.data(), rows * 4ull) != 0) {
                            p1_aborted.store(true, std::memory_order_release);
                            ++p1_failures;
                            return;
                        }
                    }
                });
                t0.join();
                t1.join();
                CHECK(p1_failures.load() == 0, "mt_concurrent_submit_rebind",
                      "concurrent Dispatcher submissions or disjoint F11 rebinds failed");

                // Step 2: cross-thread same-block rebind conflicts (in_flight refusal while live,
                // token invalidation across both valid and invalid rebinds, and output canary safety).
                std::atomic<int> p2_failures{0};
                std::atomic<bool> p2_aborted{false};
                std::atomic<bool> live_committed{false};
                std::atomic<bool> allow_wait{false};
                std::atomic<bool> live_done{false};
                std::atomic<bool> rebound_ok{false};
                std::atomic<bool> check_fail_rebind{false};
                std::atomic<bool> rebound_fail{false};
                std::atomic<bool> restore_ready{false};

                std::thread r0([&]() {
                    fill_0xA5(y16_t0, rows * 2ull);
                    fill_0xA5(y32_t0, rows * 4ull);
                    CommandBatch live, stale_ok, stale_fail;
                    ComputeError te;
                    GemvTiming tt;
                    const ProjectionBuffers bufs0{&w_buf, &win_a, &x_buf, &y16_t0, &y32_t0};
                    if (!disp->begin_batch(stale_ok, te) ||
                        !disp->encode_gemv(stale_ok, pv0, bufs0, kF11ControlVariant, te) ||
                        !disp->begin_batch(stale_fail, te) ||
                        !disp->encode_gemv(stale_fail, pv0, bufs0, kF11ControlVariant, te) ||
                        !disp->begin_batch(live, te) ||
                        !disp->encode_gemv(live, pv0, bufs0, kF11ControlVariant, te) ||
                        !disp->commit(live, te)) {
                        p2_aborted.store(true, std::memory_order_release);
                        ++p2_failures;
                        return;
                    }
                    live_committed.store(true, std::memory_order_release);
                    if (!wait_flag(allow_wait, p2_aborted)) {
                        disp->wait(live, tt, te);
                        return;
                    }
                    if (!disp->wait(live, tt, te) ||
                        memcmp(y16_t0.contents(), ref_a_bf16.data(), rows * 2ull) != 0 ||
                        memcmp(y32_t0.contents(), ref_a.data(), rows * 4ull) != 0) {
                        p2_aborted.store(true, std::memory_order_release);
                        ++p2_failures;
                        return;
                    }
                    fill_0xA5(y16_t0, rows * 2ull);
                    fill_0xA5(y32_t0, rows * 4ull);
                    live_done.store(true, std::memory_order_release);

                    if (!wait_flag(rebound_ok, p2_aborted)) return;
                    ComputeError ce1, ce2;
                    if (disp->commit(stale_ok, ce1) || ce1.field != "f11_binding" || stale_ok.in_flight() ||
                        disp->commit(stale_ok, ce2) || ce2.field != "batch" ||
                        !all_0xA5(y16_t0, rows * 2ull) || !all_0xA5(y32_t0, rows * 4ull)) {
                        p2_aborted.store(true, std::memory_order_release);
                        ++p2_failures;
                        return;
                    }
                    check_fail_rebind.store(true, std::memory_order_release);

                    if (!wait_flag(rebound_fail, p2_aborted)) return;
                    ComputeError fe1, fe2;
                    if (disp->commit(stale_fail, fe1) || fe1.field != "f11_binding" || stale_fail.in_flight() ||
                        disp->commit(stale_fail, fe2) || fe2.field != "batch" ||
                        !all_0xA5(y16_t0, rows * 2ull) || !all_0xA5(y32_t0, rows * 4ull)) {
                        p2_aborted.store(true, std::memory_order_release);
                        ++p2_failures;
                        return;
                    }
                    restore_ready.store(true, std::memory_order_release);
                });
                std::thread r1([&]() {
                    ComputeError te;
                    if (!wait_flag(live_committed, p2_aborted)) return;
                    const bool busy_ok = !disp->bind_f11_k_block(w_buf, bind_a, te) && te.field == "in_flight";
                    allow_wait.store(true, std::memory_order_release);
                    if (!busy_ok) {
                        p2_aborted.store(true, std::memory_order_release);
                        ++p2_failures;
                        return;
                    }
                    if (!wait_flag(live_done, p2_aborted)) return;
                    if (!disp->bind_f11_k_block(w_buf, bind_a, te)) {
                        p2_aborted.store(true, std::memory_order_release);
                        ++p2_failures;
                        return;
                    }
                    rebound_ok.store(true, std::memory_order_release);
                    if (!wait_flag(check_fail_rebind, p2_aborted)) return;
                    F11KBinding bad_a = bind_a;
                    ++bad_a.exception_base;
                    if (disp->bind_f11_k_block(w_buf, bad_a, te) || te.field != "f11_records") {
                        p2_aborted.store(true, std::memory_order_release);
                        ++p2_failures;
                        return;
                    }
                    rebound_fail.store(true, std::memory_order_release);
                    if (!wait_flag(restore_ready, p2_aborted)) return;
                    if (!disp->bind_f11_k_block(w_buf, bind_a, te)) {
                        p2_aborted.store(true, std::memory_order_release);
                        ++p2_failures;
                    }
                });
                r0.join();
                r1.join();
                CHECK(p2_failures.load() == 0, "mt_cross_thread_same_block_rebind",
                      "cross-thread same-block rebind or token invalidation failed");
                if (p2_failures.load() != 0) {
                    ComputeError restore_err;
                    disp->bind_f11_k_block(w_buf, bind_a, restore_err);
                }

                // Step 3: cross-thread in-flight conflicts covering write/write, write/read, and
                // read/write, with canary pre-fill and BF16+FP32 verification after wait/retry.
                std::atomic<int> p3_failures{0};
                std::atomic<bool> p3_aborted{false};
                std::atomic<bool> ww_committed{false};
                std::atomic<bool> ww_release{false};
                std::atomic<bool> ww_done{false};
                std::atomic<bool> wr_ready{false};
                std::atomic<bool> wr_committed{false};
                std::atomic<bool> wr_release{false};
                std::atomic<bool> rw_committed{false};
                std::atomic<bool> rw_release{false};
                std::atomic<bool> rw_done{false};

                ProjectionView pv0_ww = pv0;
                pv0_ww.output_f32 = y32_shared.slice(0, rows * 4ull);
                ProjectionView pv1_ww = pv1;
                pv1_ww.output_f32 = y32_shared.slice(0, rows * 4ull);

                ProjectionView pv0_wr = pv0;
                pv0_wr.output_bf16 = x_shared.slice(0, rows * 2ull);
                ProjectionView pv1_wr = pv1;
                pv1_wr.input = x_shared.slice(0, k * 2ull);

                ProjectionView pv0_rw = pv0;
                pv0_rw.input = x_shared.slice(0, k * 2ull);
                ProjectionView pv1_rw = pv1;
                pv1_rw.output_bf16 = x_shared.slice(0, rows * 2ull);

                memcpy(x_shared.contents(), x.data(), k * 2ull);

                std::thread c0([&]() {
                    // 3a: write/write on y32_shared
                    fill_0xA5(y16_t0, rows * 2ull);
                    fill_0xA5(y32_shared, rows * 4ull);
                    CommandBatch b_ww;
                    ComputeError te;
                    GemvTiming tt;
                    if (!disp->begin_batch(b_ww, te) ||
                        !disp->encode_gemv(b_ww, pv0_ww, {&w_buf, &win_a, &x_buf, &y16_t0, &y32_shared},
                                           kF11ControlVariant, te) ||
                        !disp->commit(b_ww, te)) {
                        p3_aborted.store(true, std::memory_order_release);
                        ++p3_failures;
                        return;
                    }
                    ww_committed.store(true, std::memory_order_release);
                    if (!wait_flag(ww_release, p3_aborted)) {
                        disp->wait(b_ww, tt, te);
                        return;
                    }
                    if (!disp->wait(b_ww, tt, te) ||
                        memcmp(y16_t0.contents(), ref_a_bf16.data(), rows * 2ull) != 0 ||
                        memcmp(y32_shared.contents(), ref_a.data(), rows * 4ull) != 0) {
                        p3_aborted.store(true, std::memory_order_release);
                        ++p3_failures;
                        return;
                    }
                    fill_0xA5(y32_shared, rows * 4ull);
                    ww_done.store(true, std::memory_order_release);

                    // 3b: write/read on x_shared (c0 writes x_shared[0..rows*2), c1 attempts read)
                    if (!wait_flag(wr_ready, p3_aborted)) return;
                    fill_0xA5(x_shared, rows * 2ull);
                    fill_0xA5(y32_t0, rows * 4ull);
                    CommandBatch b_wr;
                    if (!disp->begin_batch(b_wr, te) ||
                        !disp->encode_gemv(b_wr, pv0_wr, {&w_buf, &win_a, &x_buf, &x_shared, &y32_t0},
                                           kF11ControlVariant, te) ||
                        !disp->commit(b_wr, te)) {
                        p3_aborted.store(true, std::memory_order_release);
                        ++p3_failures;
                        return;
                    }
                    wr_committed.store(true, std::memory_order_release);
                    if (!wait_flag(wr_release, p3_aborted)) {
                        disp->wait(b_wr, tt, te);
                        return;
                    }
                    if (!disp->wait(b_wr, tt, te) ||
                        memcmp(x_shared.contents(), ref_a_bf16.data(), rows * 2ull) != 0 ||
                        memcmp(y32_t0.contents(), ref_a.data(), rows * 4ull) != 0) {
                        p3_aborted.store(true, std::memory_order_release);
                        ++p3_failures;
                        return;
                    }

                    // 3c: read/write on x_shared (c0 reads x_shared, c1 attempts write then retries)
                    memcpy(x_shared.contents(), x.data(), k * 2ull);
                    fill_0xA5(y16_t0, rows * 2ull);
                    fill_0xA5(y32_t0, rows * 4ull);
                    CommandBatch b_rw;
                    if (!disp->begin_batch(b_rw, te) ||
                        !disp->encode_gemv(b_rw, pv0_rw, {&w_buf, &win_a, &x_shared, &y16_t0, &y32_t0},
                                           kF11ControlVariant, te) ||
                        !disp->commit(b_rw, te)) {
                        p3_aborted.store(true, std::memory_order_release);
                        ++p3_failures;
                        return;
                    }
                    rw_committed.store(true, std::memory_order_release);
                    if (!wait_flag(rw_release, p3_aborted)) {
                        disp->wait(b_rw, tt, te);
                        return;
                    }
                    if (!disp->wait(b_rw, tt, te) ||
                        memcmp(y16_t0.contents(), ref_a_bf16.data(), rows * 2ull) != 0 ||
                        memcmp(y32_t0.contents(), ref_a.data(), rows * 4ull) != 0 ||
                        memcmp(x_shared.contents(), x.data(), k * 2ull) != 0) {
                        p3_aborted.store(true, std::memory_order_release);
                        ++p3_failures;
                        return;
                    }
                    fill_0xA5(x_shared, rows * 2ull);
                    fill_0xA5(y32_t1, rows * 4ull);
                    rw_done.store(true, std::memory_order_release);
                });
                std::thread c1([&]() {
                    // 3a: write/write conflict then retry
                    if (!wait_flag(ww_committed, p3_aborted)) return;
                    fill_0xA5(y16_t1, rows * 2ull);
                    ComputeError busy_ww;
                    const bool ww_conflicted =
                        !disp->run_gemv(pv1_ww, {&w_buf, &list_buf, &x_buf, &y16_t1, &y32_shared}, busy_ww) &&
                        busy_ww.field == "in_flight" && all_0xA5(y16_t1, rows * 2ull);
                    ww_release.store(true, std::memory_order_release);
                    if (!ww_conflicted) {
                        p3_aborted.store(true, std::memory_order_release);
                        ++p3_failures;
                        return;
                    }
                    if (!wait_flag(ww_done, p3_aborted)) return;
                    ComputeError retry_ww;
                    if (!disp->run_gemv(pv1_ww, {&w_buf, &list_buf, &x_buf, &y16_t1, &y32_shared}, retry_ww) ||
                        memcmp(y16_t1.contents(), ref_b_bf16.data(), rows * 2ull) != 0 ||
                        memcmp(y32_shared.contents(), ref_b.data(), rows * 4ull) != 0) {
                        p3_aborted.store(true, std::memory_order_release);
                        ++p3_failures;
                        return;
                    }
                    wr_ready.store(true, std::memory_order_release);

                    // 3b: write/read conflict on x_shared
                    if (!wait_flag(wr_committed, p3_aborted)) return;
                    fill_0xA5(y16_t1, rows * 2ull);
                    fill_0xA5(y32_t1, rows * 4ull);
                    ComputeError busy_wr;
                    const bool wr_conflicted =
                        !disp->run_gemv(pv1_wr, {&w_buf, &list_buf, &x_shared, &y16_t1, &y32_t1}, busy_wr) &&
                        busy_wr.field == "in_flight" &&
                        all_0xA5(y16_t1, rows * 2ull) && all_0xA5(y32_t1, rows * 4ull);
                    wr_release.store(true, std::memory_order_release);
                    if (!wr_conflicted) {
                        p3_aborted.store(true, std::memory_order_release);
                        ++p3_failures;
                        return;
                    }

                    // 3c: read/write conflict on x_shared then retry
                    if (!wait_flag(rw_committed, p3_aborted)) return;
                    fill_0xA5(y32_t1, rows * 4ull);
                    ComputeError busy_rw;
                    const bool rw_conflicted =
                        !disp->run_gemv(pv1_rw, {&w_buf, &list_buf, &x_buf, &x_shared, &y32_t1}, busy_rw) &&
                        busy_rw.field == "in_flight" && all_0xA5(y32_t1, rows * 4ull);
                    rw_release.store(true, std::memory_order_release);
                    if (!rw_conflicted) {
                        p3_aborted.store(true, std::memory_order_release);
                        ++p3_failures;
                        return;
                    }
                    if (!wait_flag(rw_done, p3_aborted)) return;
                    ComputeError retry_rw;
                    if (!disp->run_gemv(pv1_rw, {&w_buf, &list_buf, &x_buf, &x_shared, &y32_t1}, retry_rw) ||
                        memcmp(x_shared.contents(), ref_b_bf16.data(), rows * 2ull) != 0 ||
                        memcmp(y32_t1.contents(), ref_b.data(), rows * 4ull) != 0) {
                        p3_aborted.store(true, std::memory_order_release);
                        ++p3_failures;
                    }
                });
                c0.join();
                c1.join();
                CHECK(p3_failures.load() == 0, "mt_cross_thread_in_flight",
                      "cross-thread in_flight rejection (w/w, w/r, r/w) or post-wait retry failed");
            }
        }
        reports.push_back({"concurrent_dispatcher_submissions", rows, k, 0, g_failures == before_mt});
    }

    // 10b. A block bound by its row records alone (F11KBlockCheck::kRecords), as a streamed slot
    // is. Its views must keep a guard after the block's exception range; with the guard they run
    // and agree with the host. A block with more exception codes than its records count is
    // refused by the full scan, accepted by the records, and its direct-read kernels then stay
    // inside the guard.
    {
        const int before = g_failures;
        const int32_t rows = 16, k = 512;
        const size_t nw = static_cast<size_t>(rows) * k;
        const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);
        SplitMix64 rng(seed + 9500ull);
        std::vector<uint16_t> w(nw);
        for (auto &v : w) v = gen_finite_weight_bf16(rng, 0.03);
        const auto x = make_dense_bf16_vec(k, seed + 9501ull, 1.0f);
        const uint64_t base = 400ull;
        std::vector<uint8_t> blk(blk_bytes, 0), esc;
        CHECK(f11::encode_k(w.data(), rows, k, blk.data(), esc, base) && !esc.empty(), "rec_enc",
              "encode_k failed or produced no exceptions");
        const uint64_t len = esc.size();
        const uint64_t list_end = base + len;
        // What any F11 view needs of its exception slice, and what one of a records-bound block needs.
        const uint64_t plain_len = std::max(list_end + f11::kSlack, (list_end & ~3ull) + 8ull);
        const uint64_t guarded_len = list_end + f11_k_records_overrun_bytes(k);
        const uint64_t dec_bytes = nw * 2ull;
        DeviceBuffer w_buf, list_buf, x_buf, y16, y32, dec_out;
        CHECK(disp->alloc_shared(blk_bytes, w_buf, err) && disp->alloc_shared(guarded_len, list_buf, err) &&
                  disp->alloc_shared(k * 2ull, x_buf, err) && disp->alloc_shared(rows * 2ull, y16, err) &&
                  disp->alloc_shared(rows * 4ull, y32, err) && disp->alloc_shared(dec_bytes, dec_out, err),
              "rec_alloc", err.format());
        memcpy(w_buf.contents(), blk.data(), blk_bytes);
        memset(list_buf.contents(), 0, guarded_len);
        memcpy(static_cast<uint8_t *>(list_buf.contents()) + base, esc.data(), len);
        memcpy(x_buf.contents(), x.data(), k * 2ull);
        const auto fill_canaries = [&]() {
            memset(y16.contents(), 0x5A, rows * 2ull);
            memset(y32.contents(), 0x5A, rows * 4ull);
            memset(dec_out.contents(), 0x5A, dec_bytes);
        };
        const auto canaries_intact = [&]() {
            const auto all_5a = [](const void *p, uint64_t n) {
                const auto *b = static_cast<const uint8_t *>(p);
                for (uint64_t i = 0; i < n; ++i) {
                    if (b[i] != 0x5A) return false;
                }
                return true;
            };
            return all_5a(y16.contents(), rows * 2ull) && all_5a(y32.contents(), rows * 4ull) &&
                   all_5a(dec_out.contents(), dec_bytes);
        };

        ProjectionView pv;
        pv.rows = rows;
        pv.k = k;
        pv.layout = WeightLayout::kF11K;
        pv.weights = w_buf.slice(0, blk_bytes);
        pv.exception_mode = ExceptionBindingMode::kGlobalList;
        pv.exceptions = list_buf.slice(0, plain_len);
        pv.exception_base = base;
        pv.exception_length = len;
        pv.input = x_buf.slice(0, k * 2ull);
        pv.output_bf16 = y16.slice(0, rows * 2ull);
        pv.output_f32 = y32.slice(0, rows * 4ull);
        pv.output_flags = kOutputBf16 | kOutputF32;
        DecodeView dv;
        dv.rows = rows;
        dv.k = k;
        dv.weights = pv.weights;
        dv.exception_mode = ExceptionBindingMode::kGlobalList;
        dv.exceptions = pv.exceptions;
        dv.exception_base = base;
        dv.exception_length = len;
        dv.output_bf16 = dec_out.slice(0, dec_bytes);
        const ProjectionBuffers bufs{&w_buf, &list_buf, &x_buf, &y16, &y32};
        const F11KBinding binding{0ull, rows, k, base, len};
        const F11GemvVariant direct_variants[] = {{F11DecodeKind::kScalar, 0u},
                                                  {F11DecodeKind::kDec4Bytes, 0u},
                                                  {F11DecodeKind::kDec4Words, 0u}};
        std::vector<float> ref(rows);
        std::vector<uint16_t> ref_bf16(rows);
        gemv_bf16_ref(w.data(), rows, k, x.data(), ref.data(), ref_bf16.data());

        // The records are still checked: a range they do not chain over cannot be bound.
        ComputeError bind_err;
        CHECK(!disp->bind_f11_k_block(w_buf, F11KBinding{0ull, rows, k, base, len - 1ull}, F11KBlockCheck::kRecords,
                                      bind_err) &&
                  bind_err.field == "f11_records",
              "rec_bind_wrong_length", "a records bind accepted a short exception range");
        CHECK(!disp->bind_f11_k_block(w_buf, binding, static_cast<F11KBlockCheck>(7), bind_err) &&
                  bind_err.field == "check",
              "rec_bind_unknown_check", "an unknown block check was accepted");
        CHECK(disp->bind_f11_k_block(w_buf, binding, F11KBlockCheck::kRecords, bind_err), "rec_bind_ok",
              bind_err.format());

        // Without the guard every entry point refuses the view before dispatch.
        fill_canaries();
        {
            ComputeError rej;
            CHECK(!disp->run_gemv(pv, bufs, rej) && rej.field == "exceptions", "rec_guard_gemv",
                  "a records-bound block ran without its exception guard: " + rej.format());
            CHECK(!disp->run_gemv_f11(pv, bufs, direct_variants[2], nullptr, rej) && rej.field == "exceptions",
                  "rec_guard_gemv_variant", "a records-bound block ran a variant without its exception guard");
            CHECK(!disp->run_f11_decode(dv, {&w_buf, &list_buf, &dec_out}, rej) && rej.field == "exceptions",
                  "rec_guard_decode", "a records-bound block was decoded without its exception guard");
            CommandBatch batch;
            CHECK(disp->begin_batch(batch, rej) && !disp->encode_gemv(batch, pv, bufs, kF11ControlVariant, rej) &&
                      rej.field == "exceptions",
                  "rec_guard_encode", "a records-bound block was encoded without its exception guard");
            ProjectionView one_short = pv;
            one_short.exceptions = list_buf.slice(0, guarded_len - 1ull);
            CHECK(!disp->run_gemv(one_short, bufs, rej) && rej.field == "exceptions", "rec_guard_one_short",
                  "a guard one byte short was accepted");
        }
        CHECK(canaries_intact(), "rec_guard_canary", "an output buffer was written by a refused dispatch");

        // With the guard the same views run and agree with the host reference.
        pv.exceptions = list_buf.slice(0, guarded_len);
        dv.exceptions = pv.exceptions;
        CHECK(disp->run_gemv(pv, bufs, err) && memcmp(y32.contents(), ref.data(), rows * 4ull) == 0 &&
                  memcmp(y16.contents(), ref_bf16.data(), rows * 2ull) == 0,
              "rec_gemv_control", err.format());
        for (const F11GemvVariant &v : direct_variants) {
            fill_canaries();
            CHECK(disp->run_gemv_f11(pv, bufs, v, nullptr, err) && memcmp(y32.contents(), ref.data(), rows * 4ull) == 0 &&
                      memcmp(y16.contents(), ref_bf16.data(), rows * 2ull) == 0,
                  ("rec_gemv_" + f11_gemv_variant_name(v)).c_str(), err.format());
        }
        CHECK(disp->run_f11_decode(dv, {&w_buf, &list_buf, &dec_out}, err) &&
                  memcmp(dec_out.contents(), w.data(), dec_bytes) == 0,
              "rec_decode", err.format());

        // A full scan of the same bytes replaces the binding, and the guard is no longer asked for.
        pv.exceptions = list_buf.slice(0, plain_len);
        CHECK(disp->bind_f11_k_block(w_buf, binding, err) && disp->run_gemv(pv, bufs, err) &&
                  memcmp(y32.contents(), ref.data(), rows * 4ull) == 0,
              "rec_rebind_full_scan", err.format());

        // The worst block the records allow: every value of the last thread of the last row
        // claims an exception, so that thread's cursor runs k / 8 bytes past its own exceptions.
        {
            uint8_t *last_row = static_cast<uint8_t *>(w_buf.contents()) + static_cast<uint64_t>(rows - 1) * f11::row_bytes_k(k);
            for (int c = 0; c < k; ++c) {
                if ((c % 32) / 4 != 7) continue;
                uint64_t ra = 0, ca = 0;
                int bit = 0;
                f11::place_k(c, k, ra, ca, bit);
                f11::put3(last_row + ca, bit, 7u);
            }
            CHECK(!disp->bind_f11_k_block(w_buf, binding, bind_err) && bind_err.field == "f11_records",
                  "rec_worst_full_scan_rejects", "the full scan accepted more exception codes than the records count");
            ComputeError rej;
            CHECK(!disp->run_gemv(pv, bufs, rej) && rej.field == "f11_binding", "rec_worst_unbound_after_reject",
                  "a refused full scan left a usable binding");
            CHECK(disp->bind_f11_k_block(w_buf, binding, F11KBlockCheck::kRecords, bind_err), "rec_worst_bind",
                  bind_err.format());
            pv.exceptions = list_buf.slice(0, guarded_len);
            for (const F11GemvVariant &v : direct_variants) {
                CHECK(disp->run_gemv_f11(pv, bufs, v, nullptr, err),
                      ("rec_worst_runs_" + f11_gemv_variant_name(v)).c_str(), err.format());
            }
            // The guard was only read.
            const auto *guard = static_cast<const uint8_t *>(list_buf.contents()) + list_end;
            CHECK(std::all_of(guard, guard + (guarded_len - list_end), [](uint8_t b) { return b == 0; }),
                  "rec_worst_guard_unchanged", "the exception guard was written");
        }
        reports.push_back({"f11_records_binding_and_guard", rows, k, 0, g_failures == before});
    }

    // 11. The branchless four-value decode, bit for bit: every BF16 pattern (nonfinite ones
    // included), and every combination of four codes at every exception-cursor alignment and
    // every block position.
    {
        const int before = g_failures;
        const auto decode_all = [&](const char *tag, const std::vector<uint16_t> &orig, int32_t rows, int32_t k,
                                    uint64_t exc_base) {
            const size_t n = static_cast<size_t>(rows) * k;
            const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);
            std::vector<uint8_t> blk(blk_bytes, 0), esc;
            CHECK(f11::encode_k(orig.data(), rows, k, blk.data(), esc, exc_base), tag, "encode_k failed");
            const uint64_t b_len = std::max(esc.size() + f11::kSlack, (esc.size() & ~3ull) + 8ull);
            const uint64_t g_end = exc_base + esc.size();
            const uint64_t g_len = std::max(g_end + f11::kSlack, (g_end & ~3ull) + 8ull);
            DeviceBuffer w_buf, exc_b, exc_g, out_buf;
            CHECK(disp->alloc_shared(blk_bytes, w_buf, err) && disp->alloc_shared(b_len, exc_b, err) &&
                      disp->alloc_shared(g_len, exc_g, err) && disp->alloc_shared(n * 2ull, out_buf, err),
                  tag, err.format());
            memcpy(w_buf.contents(), blk.data(), blk_bytes);
            memset(exc_b.contents(), 0, b_len);
            memset(exc_g.contents(), 0, g_len);
            memcpy(exc_b.contents(), esc.data(), esc.size());
            memcpy(static_cast<uint8_t *>(exc_g.contents()) + exc_base, esc.data(), esc.size());
            CHECK(disp->bind_f11_k_block(w_buf, F11KBinding{0, rows, k, exc_base, esc.size()}, err), tag, err.format());

            DecodeView dv_b;
            dv_b.rows = rows;
            dv_b.k = k;
            dv_b.weights = w_buf.slice(0, blk_bytes);
            dv_b.exception_mode = ExceptionBindingMode::kBoundedWindow;
            dv_b.exceptions = exc_b.slice(0, b_len);
            dv_b.exception_base = exc_base;
            dv_b.exception_length = esc.size();
            dv_b.output_bf16 = out_buf.slice(0, n * 2ull);
            DecodeView dv_g = dv_b;
            dv_g.exception_mode = ExceptionBindingMode::kGlobalList;
            dv_g.exceptions = exc_g.slice(0, g_len);
            for (F11DecodeKind kind : {F11DecodeKind::kDec4Bytes, F11DecodeKind::kDec4Words}) {
                const std::string kn = f11_decode_kind_name(kind);
                memset(out_buf.contents(), 0xEE, n * 2ull);
                CHECK(disp->run_f11_decode_dec4(dv_b, {&w_buf, &exc_b, &out_buf}, kind, err), tag, err.format());
                CHECK(memcmp(out_buf.contents(), orig.data(), n * 2ull) == 0, tag, kn + " bounded decode mismatch");
                memset(out_buf.contents(), 0xEE, n * 2ull);
                CHECK(disp->run_f11_decode_dec4(dv_g, {&w_buf, &exc_g, &out_buf}, kind, err), tag, err.format());
                CHECK(memcmp(out_buf.contents(), orig.data(), n * 2ull) == 0, tag, kn + " global decode mismatch");
            }
            ComputeError kind_err;
            CHECK(!disp->run_f11_decode_dec4(dv_b, {&w_buf, &exc_b, &out_buf}, F11DecodeKind::kScalar, kind_err) &&
                      kind_err.field == "decode_kind",
                  tag, "run_f11_decode_dec4 accepted the scalar kind");
        };

        std::vector<uint16_t> all_words(static_cast<size_t>(256) * 512);
        for (size_t i = 0; i < all_words.size(); ++i) all_words[i] = static_cast<uint16_t>(i & 0xffffu);
        decode_all("dec4_all_65536", all_words, 256, 512, 1003ull);

        // The list start takes all four residues, so each block meets each cursor alignment.
        const auto combos = fixtures::make_code_combo_matrix(seed + 11000ull);
        const auto x_combo = make_dense_bf16_vec(fixtures::kComboK, seed + 11001ull, 1.0f);
        for (uint64_t pad = 0; pad < 4; ++pad) {
            const std::string tag = "dec4_code_combos_pad" + std::to_string(pad);
            decode_all(tag.c_str(), combos, fixtures::kComboRows, fixtures::kComboK, 2000ull + pad);
            sweep_f11_variants(*disp, tag, combos, fixtures::kComboRows, fixtures::kComboK, 2000ull + pad, x_combo);
        }
        reports.push_back({"dec4_decode_bitwise_and_code_combos", fixtures::kComboRows, fixtures::kComboK, 0,
                           g_failures == before});
    }

    // 12. Every F11 kernel variant on the Qwen4 projection shapes, at exception rates around
    // and above the real ones, including rates that overflow the smaller staging capacities.
    {
        const int before = g_failures;
        struct SweepCase {
            const char *name;
            int32_t rows;
            int32_t k;
            double exc_prob;
        };
        const SweepCase sweep_cases[] = {
            {"variants_16x512_3pct", 16, 512, 0.03},
            {"variants_gate_up_1024x2048_3pct", 1024, 2048, 0.03},
            {"variants_gate_up_1024x2048_16pct", 1024, 2048, 0.16},
            {"variants_down_2048x512_3pct", 2048, 512, 0.03},
            {"variants_down_2048x512_10pct", 2048, 512, 0.10},
        };
        for (size_t ci = 0; ci < sizeof(sweep_cases) / sizeof(sweep_cases[0]); ++ci) {
            const auto &sc = sweep_cases[ci];
            const int case_before = g_failures;
            SplitMix64 rng(seed + 12000ull + ci * 131ull);
            std::vector<uint16_t> w(static_cast<size_t>(sc.rows) * sc.k);
            for (auto &v : w) v = gen_finite_weight_bf16(rng, sc.exc_prob);
            const auto x = make_dense_bf16_vec(sc.k, seed + 12500ull + ci, 1.0f);
            const VariantSweep sw = sweep_f11_variants(*disp, sc.name, w, sc.rows, sc.k, 331ull + ci * 7ull, x);
            // Fallback groups of the control (scalar_s256), as its kernel reported them.
            uint32_t control_direct = 0;
            for (size_t vi = 0; vi < sw.variants.size(); ++vi) {
                if (sw.variants[vi].decode == kF11ControlVariant.decode &&
                    sw.variants[vi].stage_words == kF11ControlVariant.stage_words) {
                    control_direct = sw.bounded_paths[vi].gpu_direct;
                }
            }
            reports.push_back({sc.name, sc.rows, sc.k, control_direct, g_failures == case_before});
        }
        reports.push_back({"f11_variant_parity_shapes", 0, 0, 0, g_failures == before});
    }

    // 13. Staging capacity edges: SIMD-groups exactly at a capacity, one word over and far over
    // it, mixed inside one threadgroup. A kernel staging that capacity must stage the first
    // and read the bound buffer for the others, and say so in its path words.
    {
        const int before = g_failures;
        const auto x = make_dense_bf16_vec(fixtures::kStageK, seed + 13000ull, 1.0f);
        for (uint32_t capacity : {32u, 64u, 96u, 128u, 256u}) {
            const std::string tag = "stage_capacity_" + std::to_string(capacity);
            const auto w = fixtures::make_stage_capacity_matrix(capacity, seed + 13100ull + capacity);
            const VariantSweep sw =
                sweep_f11_variants(*disp, tag, w, fixtures::kStageRows, fixtures::kStageK, 4000ull, x);
            CHECK(sw.bounded_words == fixtures::stage_capacity_targets(capacity), tag.c_str(),
                  "encoded block does not span the intended exception words");
            for (size_t vi = 0; vi < sw.variants.size(); ++vi) {
                const uint32_t stage = sw.variants[vi].stage_words;
                const std::string vn = f11_gemv_variant_name(sw.variants[vi]);
                if (stage == capacity) {
                    CHECK(sw.bounded_paths[vi].gpu_direct == 3u && sw.global_paths[vi].gpu_direct == 3u, tag.c_str(),
                          vn + ": expected exactly the three over-capacity groups on the direct path");
                } else if (stage == 0u) {
                    CHECK(sw.bounded_paths[vi].gpu_direct == fixtures::kStageGroups, tag.c_str(),
                          vn + ": a kernel without staging must read every group directly");
                }
            }
        }
        reports.push_back({"f11_variant_stage_capacity_edges", fixtures::kStageRows, fixtures::kStageK, 0,
                           g_failures == before});
    }

    // 14. Window edges for every variant: an empty exception window bound to nothing but the
    // 8 slack bytes, and windows ending at each residue mod 4 with no byte to spare.
    {
        const int before = g_failures;
        const int32_t rows = 16, k = 512;
        SplitMix64 rng(seed + 14000ull);
        std::vector<uint16_t> w_empty(static_cast<size_t>(rows) * k);
        for (auto &v : w_empty) {
            const uint64_t r = rng.next();
            v = fixtures::bf16_with_exponent(r, 120u + static_cast<uint32_t>((r >> 8) % 7u));
        }
        const auto x = make_dense_bf16_vec(k, seed + 14001ull, 1.0f);
        sweep_f11_variants(*disp, "variants_empty_window", w_empty, rows, k, 777ull, x);
        std::vector<uint16_t> w_exc(static_cast<size_t>(rows) * k);
        for (auto &v : w_exc) v = gen_finite_weight_bf16(rng, 0.03);
        for (uint64_t mod = 0; mod < 4; ++mod) {
            sweep_f11_variants(*disp, "variants_window_mod" + std::to_string(mod), w_exc, rows, k, 100ull + mod, x);
        }
        reports.push_back({"f11_variant_boundary_windows", rows, k, 0, g_failures == before});
    }

    // 15. The path cross-check must notice a kernel that takes another path than the one the
    // records were checked for. Run kernels of one capacity against the prediction for another.
    {
        const int before = g_failures;
        const uint32_t capacity = 128u;
        const int32_t rows = fixtures::kStageRows, k = fixtures::kStageK;
        const auto w = fixtures::make_stage_capacity_matrix(capacity, seed + 15000ull);
        const auto x = make_dense_bf16_vec(k, seed + 15001ull, 1.0f);
        const uint64_t exc_base = 4000ull;
        const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);
        std::vector<uint8_t> blk(blk_bytes, 0), esc;
        CHECK(f11::encode_k(w.data(), rows, k, blk.data(), esc, exc_base), "path_sensitivity", "encode_k failed");
        const uint64_t b_len = std::max(esc.size() + f11::kSlack, (esc.size() & ~3ull) + 8ull);
        const uint64_t path_bytes = static_cast<uint64_t>(rows / 4) * 4ull;
        DeviceBuffer w_buf, exc_buf, x_buf, y32, path;
        CHECK(disp->alloc_shared(blk_bytes, w_buf, err) && disp->alloc_shared(b_len, exc_buf, err) &&
                  disp->alloc_shared(k * 2ull, x_buf, err) && disp->alloc_shared(rows * 4ull, y32, err) &&
                  disp->alloc_shared(path_bytes, path, err),
              "path_sensitivity", err.format());
        memcpy(w_buf.contents(), blk.data(), blk_bytes);
        memset(exc_buf.contents(), 0, b_len);
        memcpy(exc_buf.contents(), esc.data(), esc.size());
        memcpy(x_buf.contents(), x.data(), k * 2ull);
        CHECK(disp->bind_f11_k_block(w_buf, F11KBinding{0, rows, k, exc_base, esc.size()}, err),
              "path_sensitivity", err.format());
        std::vector<uint32_t> group_words;
        CHECK(f11_k_group_stage_words(blk.data() + f11::dense_bytes_k(rows, k), rows, exc_base, group_words, err),
              "path_sensitivity", err.format());

        ProjectionView pv;
        pv.rows = rows;
        pv.k = k;
        pv.layout = WeightLayout::kF11K;
        pv.weights = w_buf.slice(0, blk_bytes);
        pv.exception_mode = ExceptionBindingMode::kBoundedWindow;
        pv.exceptions = exc_buf.slice(0, b_len);
        pv.exception_base = exc_base;
        pv.exception_length = esc.size();
        pv.input = x_buf.slice(0, k * 2ull);
        pv.output_f32 = y32.slice(0, rows * 4ull);
        pv.output_flags = kOutputF32;
        const PathStatsTarget stats{&path, path.slice(0, path_bytes)};
        // Targets are {128, 129, 2, 259, 127, 128, 129, 5}. Against the prediction for 256
        // staged words (only the 259-word group direct), a kernel without staging differs in
        // the 7 other groups, and a kernel staging 128 words in the two 129-word groups.
        struct Probe {
            F11GemvVariant ran;
            uint32_t want_mismatches;
        };
        const Probe probes[] = {
            {F11GemvVariant{F11DecodeKind::kScalar, 0u}, 7u},
            {F11GemvVariant{F11DecodeKind::kDec4Words, 128u}, 2u},
            {F11GemvVariant{F11DecodeKind::kDec4Bytes, 256u}, 0u},
        };
        for (const auto &pr : probes) {
            memset(path.contents(), 0xFF, path_bytes);
            CHECK(disp->run_gemv_f11(pv, {&w_buf, &exc_buf, &x_buf, nullptr, &y32}, pr.ran, &stats, err),
                  "path_sensitivity", err.format());
            const F11PathCheck pc =
                check_f11_k_path_words(group_words, 256u, static_cast<const uint32_t *>(path.contents()));
            CHECK(pc.mismatches == pr.want_mismatches, "path_sensitivity",
                  f11_gemv_variant_name(pr.ran) + " against the prediction for 256 words: " +
                      std::to_string(pc.mismatches) + " mismatched groups, expected " +
                      std::to_string(pr.want_mismatches));
        }
        // A path-word target overlapping an output is refused before dispatch.
        ComputeError rej;
        const PathStatsTarget bad_stats{&y32, y32.slice(0, path_bytes)};
        CHECK(!disp->run_gemv_f11(pv, {&w_buf, &exc_buf, &x_buf, nullptr, &y32}, kF11ControlVariant, &bad_stats, rej) &&
                  rej.field == "overlap",
              "path_stats_overlap", "path words overlapping output_f32 were dispatched");
        CHECK(!disp->run_gemv_f11(pv, {&w_buf, &exc_buf, &x_buf, nullptr, &y32},
                                  F11GemvVariant{F11DecodeKind::kScalar, 100u}, nullptr, rej) &&
                  rej.field == "f11_variant",
              "unsupported_variant", "an F11 variant without a kernel was dispatched");
        reports.push_back({"f11_path_cross_check_sensitivity", rows, k, 0, g_failures == before});
    }

    const bool all_passed = (g_failures == 0);

    // Build versioned JSON report (no machine paths): the fields after its header, "error" and
    // "report_write", which persist_run_report writes.
    std::ostringstream js;
    js << "  \"kernel_sha256\": " << json_escape(settings.kernel_sha256) << ",\n";
    js << "  \"control_kernel_sha256\": " << json_escape(settings.control_kernel_sha256) << ",\n";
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
    js << "  \"swiglu_exhaustive_norm_count\": " << norm_count << ",\n";
    js << "  \"swiglu_exhaustive_norm_silu_max_ulp\": " << norm_silu_max_ulp << ",\n";
    js << "  \"swiglu_exhaustive_norm_bf16_diffs\": " << norm_mid_bf16_diffs << ",\n";
    js << "  \"swiglu_exhaustive_norm_f32_diffs\": " << norm_mid_f32_diffs << ",\n";
    js << "  \"swiglu_exhaustive_subnormal_count\": " << subnormal_count << ",\n";
    js << "  \"swiglu_exhaustive_subnormal_ftz_diffs\": " << subnormal_ftz_diffs << ",\n";
    js << "  \"swiglu_exhaustive_subnormal_unexpected_diffs\": " << subnormal_unexpected_diffs << ",\n";
    js << "  \"f11_variants\": [";
    {
        bool first = true;
        for (F11DecodeKind decode : kF11DecodeKinds) {
            for (uint32_t stage_words : kF11StageWordChoices) {
                js << (first ? "" : ", ") << json_escape(f11_gemv_variant_name(F11GemvVariant{decode, stage_words}));
                first = false;
            }
        }
    }
    js << "],\n";
    js << "  \"f11_variant_dispatches\": " << g_variant_dispatches << ",\n";
    js << "  \"cases\": [\n";
    for (size_t i = 0; i < reports.size(); ++i) {
        const auto &r = reports[i];
        js << "    {\"name\": " << json_escape(r.name) << ", \"rows\": " << r.rows << ", \"k\": " << r.k
           << ", \"fallback_groups\": " << r.fallback_groups << ", \"passed\": " << (r.passed ? "true" : "false") << "}";
        if (i + 1 < reports.size()) js << ",";
        js << "\n";
    }
    js << "  ],\n";
    js << "  \"failures_count\": " << g_failures << "\n";

    if (!persist_run_report(header, json_path, runs_dir, report_name, all_passed, "null",
                            [&](bool) { return js.str(); })) {
        return 1;
    }

    if (all_passed) {
        printf("test_metal: PASS (%s, norm_silu_max_ulp=%u, subnormal_ftz_diffs=%u, chain_fp64_l2_err=%.3e)\n",
               caps.name.c_str(), norm_silu_max_ulp, subnormal_ftz_diffs, chain_res.chained_down.fp64_diag.l2_rel_err);
        return 0;
    }
    fprintf(stderr, "test_metal: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
