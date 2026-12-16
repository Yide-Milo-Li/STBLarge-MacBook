#pragma STDC FP_CONTRACT OFF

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
#include <unistd.h>
#include <vector>

#include "core/crc32c.h"
#include "core/f11_format.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/expert_single.h"

namespace {

using namespace stbl::metal::compute;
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

}  // namespace

int main(int argc, char **argv) {
    std::string kernels_path = "kernels.metal";
    std::string phase0_kernels_path = "../../../metal/bench/phase0_kernels.metal";
    std::string json_path;
    std::string runs_dir;
    uint64_t seed = 1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernels_path = argv[++i];
        else if (strcmp(argv[i], "--phase0-kernels") == 0 && i + 1 < argc) phase0_kernels_path = argv[++i];
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (strcmp(argv[i], "--runs-dir") == 0 && i + 1 < argc) runs_dir = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    }

    const std::string run_id = make_run_id();
    const std::string started_utc = utc_now_iso();

    // 1. Missing kernel source must fail cleanly.
    {
        std::unique_ptr<Dispatcher> bad_disp;
        ComputeError bad_err;
        const bool ok = Dispatcher::create("/nonexistent/phase2_missing_kernels.metal", "", bad_disp, bad_err);
        CHECK(!ok && !bad_disp && bad_err.field == "kernels_path", "missing_kernel_fail", bad_err.format());
    }

    // 2. Initialize Metal dispatcher and verify compiler settings & device limits.
    std::unique_ptr<Dispatcher> disp;
    ComputeError err;
    if (!Dispatcher::create(kernels_path, phase0_kernels_path, disp, err) || !disp) {
        fprintf(stderr, "FATAL: Dispatcher::create failed: %s\n", err.format().c_str());
        return 1;
    }
    const auto &caps = disp->device_caps();
    const auto &settings = disp->compiler_settings();
    CHECK(caps.thread_execution_width == 32u, "simd_width_32", "unexpected SIMD width");
    CHECK(caps.max_total_threads_per_threadgroup >= 256u, "tg_limit_256", "threadgroup limit too small");
    CHECK(settings.language_version == "MTLLanguageVersion3_2", "msl_3_2", "unexpected language version");
    CHECK(!settings.fast_math_enabled, "fast_math_disabled", "fast math must be disabled");
    CHECK(disp->has_phase0_controls(), "phase0_controls_loaded", "Phase 0 control kernels missing");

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
        CHECK(disp->run_phase0_f11_decode(rebased_buf, exc_b_buf, out_buf, rows, k, esc.size(), err),
              "all65k_dec_p0", err.format());
        CHECK(memcmp(out_buf.contents(), orig.data(), n * 2ull) == 0, "all65k_dec_p0_cmp", "Phase 0 decode mismatch");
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

    // 5. Phase 0 control parity & forced global fallback fixtures.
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
                  disp->run_phase0_gemv_bf16(w_bf16_buf, x_f32_buf, yp0_bf16, sc.rows, sc.k, err) &&
                  disp->run_phase0_gemv_f11(reb_buf, exc_b_buf, x_f32_buf, yp0_f11, sc.rows, sc.k, esc.size(), err),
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
        CHECK(f32_match && bf16_match, sc.name, "parity mismatch against host/Phase 0");
        reports.push_back({sc.name, sc.rows, sc.k, fb_groups, f32_match && bf16_match});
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
        CHECK(norm_silu_max_ulp <= 3u, "swiglu_65k_norm_ulp",
              "non-subnormal SiLU max ULP > 3: " + std::to_string(norm_silu_max_ulp));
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
                                       /*run_phase0_controls=*/true, /*require_finite_outputs=*/true,
                                       chain_res, err) &&
                  chain_res.passed,
              "chain_parity", err.ok() ? "parity failure recorded" : err.format());
        reports.push_back({"synthetic_qwen4_chain", kQwen4GateUpRows, kQwen4HiddenSize,
                           chain_res.chained_gate_up.fallback_groups, chain_res.passed});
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

    const bool all_passed = (g_failures == 0);

    // Build versioned JSON report (no machine paths).
    std::ostringstream js;
    js << "{\n";
    js << "  \"schema_version\": 1,\n";
    js << "  \"kind\": \"synthetic_compute_gate\",\n";
    js << "  \"run_id\": " << json_escape(run_id) << ",\n";
    js << "  \"started_utc\": " << json_escape(started_utc) << ",\n";
    js << "  \"finished_utc\": " << json_escape(utc_now_iso()) << ",\n";
    js << "  \"status\": " << json_escape(all_passed ? "passed" : "failed") << ",\n";
    js << "  \"passed\": " << (all_passed ? "true" : "false") << ",\n";
#ifdef STBL_REPO_REVISION
    js << "  \"repo_revision\": " << json_escape(STBL_REPO_REVISION) << ",\n";
#else
    js << "  \"repo_revision\": \"unknown\",\n";
#endif
    js << "  \"seed\": " << seed << ",\n";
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
    js << "  \"swiglu_exhaustive_norm_count\": " << norm_count << ",\n";
    js << "  \"swiglu_exhaustive_norm_silu_max_ulp\": " << norm_silu_max_ulp << ",\n";
    js << "  \"swiglu_exhaustive_norm_bf16_diffs\": " << norm_mid_bf16_diffs << ",\n";
    js << "  \"swiglu_exhaustive_norm_f32_diffs\": " << norm_mid_f32_diffs << ",\n";
    js << "  \"swiglu_exhaustive_subnormal_count\": " << subnormal_count << ",\n";
    js << "  \"swiglu_exhaustive_subnormal_ftz_diffs\": " << subnormal_ftz_diffs << ",\n";
    js << "  \"swiglu_exhaustive_subnormal_unexpected_diffs\": " << subnormal_unexpected_diffs << ",\n";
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
        if (!atomic_write_text(rdir + "/phase2-metal-synthetic.json", json_text)) {
            fprintf(stderr, "FATAL: failed writing versioned JSON report\n");
            return 1;
        }
    }

    if (all_passed) {
        printf("test_metal: PASS (%s, norm_silu_max_ulp=%u, subnormal_ftz_diffs=%u, chain_fp64_l2_err=%.3e)\n",
               caps.name.c_str(), norm_silu_max_ulp, subnormal_ftz_diffs, chain_res.chained_down.fp64_diag.l2_rel_err);
        return 0;
    }
    fprintf(stderr, "test_metal: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
