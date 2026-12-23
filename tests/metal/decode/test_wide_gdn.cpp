// The same input banks, production encoder and bit checks run on the CPU
// simulator and on Metal. Only the native binary can report measurements.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "metal/compute/benchmark_lock.h"
#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/model_shape.h"
#include "models/qwen4_moe/metal/wide_gdn_projection.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

#define REQUIRE(call) do { if (!(call)) throw std::runtime_error(std::string(#call) + " " + err.format()); } while (0)

constexpr uint32_t kMax = kWideGdnPositions;
constexpr uint8_t kGuard = 0xa5;
constexpr uint64_t kSeed = 73;

uint8_t *data(DeviceSpan s) { return static_cast<uint8_t *>(s.buffer->contents()) + s.offset_bytes; }

void poison(DeviceSpan s) { std::memset(s.buffer->contents(), kGuard, s.buffer->bytes()); }

void guard(DeviceSpan s, uint64_t used) {
    auto *p = static_cast<uint8_t *>(s.buffer->contents());
    auto changed = [](uint8_t v) { return v != kGuard; };
    if (std::any_of(p, p + s.offset_bytes, changed) ||
        std::any_of(data(s) + used, p + s.buffer->bytes(), changed))
        throw std::runtime_error("write outside active positions");
}

void exact(const char *field, const void *actual, const void *expected, size_t bytes, uint32_t position) {
    if (std::memcmp(actual, expected, bytes) == 0) return;
    const auto *a = static_cast<const uint8_t *>(actual), *b = static_cast<const uint8_t *>(expected);
    const auto index = std::mismatch(a, a + bytes, b).first - a;
    throw std::runtime_error(std::string(field) + " mismatch at position " + std::to_string(position) +
                             " byte " + std::to_string(index) + " expected " + std::to_string(b[index]) +
                             " got " + std::to_string(a[index]));
}

struct Matrix {
    Dispatcher &d;
    const char *name;
    uint32_t rows, k;
    ComputeError err;
    WideGdnView v;
    std::vector<std::unique_ptr<DeviceBuffer>> buffers;
    std::vector<uint16_t> expected;
    std::vector<uint32_t> sums;

    DeviceSpan allocate(uint64_t bytes, uint32_t prefix = 16) {
        auto &b = buffers.emplace_back(std::make_unique<DeviceBuffer>());
        REQUIRE(d.alloc_shared(prefix + bytes + 16, *b, err));
        DeviceSpan span{b.get(), prefix};
        poison(span);
        return span;
    }

    Matrix(Dispatcher &d, const char *name, uint32_t rows, uint32_t k)
        : d(d), name(name), rows(rows), k(k), expected(kMax * rows), sums(kMax * rows) {
        v.rows = rows;
        v.k = k;
        WideGdnPlan plan;
        REQUIRE(plan_wide_gdn(rows, k, kMax, 32, plan, err));
        v.scratch = allocate(plan.scratch_bytes);
        v.trace = allocate(kMax * rows * 4, 20);
        v.weights = allocate(rows * k * 2);
        auto w = make_dense_bf16_vec(rows * k, kSeed, 0.0625f);
        // Two cancellation rows distinguish a changed XOR order from a
        // changed K traversal within one residue. Row 1 tests both RNE ties.
        std::fill_n(w.begin(), 8 * k, 0);
        w[0] = w[k + 1] = w[2 * k + 12] = w[5 * k + 70] = 0x3f80;
        w[k + 2] = 0x3b80;
        w[2 * k + 4] = w[5 * k + 6] = 0x4c80;
        w[2 * k + 20] = w[5 * k + 38] = 0xcc80;
        w[3 * k + 3] = 0xbb00;
        w[4 * k + 5] = 0xff7f;
        // In rows 6 and 7 a product of 2^128 meets a sum of -2^127. Only a
        // fused multiply-add stays finite.
        w[6 * k + 96] = w[7 * k + 96] = 0xff00;
        w[6 * k + 128] = w[7 * k + 128] = 0x7f00;
        // Rows 8 and 9 give -0 products alone at the second position of a
        // bank. Chains that start at +0 still end there.
        std::fill_n(w.begin() + 8 * k, 2 * k, 0x8000);
        std::memcpy(data(v.weights), w.data(), w.size() * 2);
        for (uint32_t b = 0; b < v.input.size(); ++b) {
            v.input[b] = allocate(kForwardWidth * k * 2, 16 * (b + 1));
            v.output[b] = allocate(kForwardWidth * rows * 2, 16 * (b + 1));
            auto input = make_dense_bf16_vec(kForwardWidth * k, kSeed + b + 1, 0.5f);
            for (uint32_t c = 0; c < kForwardWidth; ++c) {
                const uint16_t edge[] = {0x8000, 0, 1, 0x8001, 0x0080, 0x8080, 0x7f7f, 0xff7f};
                auto *x = input.data() + c * k;
                if (c == 1) for (uint32_t i = 0; i < k; ++i) x[i] &= 0x7fff;
                x[0] = edge[c];
                x[1] = 0x3f80 + (c & 1);
                x[3] = 0x0080;
                x[2] = x[4] = x[5] = x[6] = x[12] = x[20] = x[38] = x[70] = x[96] = 0x3f80;
                x[128] = 0x4000;
            }
            std::memcpy(data(v.input[b]), input.data(), input.size() * 2);
        }
    }

    void refusals(bool loaded) {
        auto reject = [&](WideGdnView bad, uint32_t n, uint32_t tile, const char *field) {
            CommandBatch batch;
            WideGdnPlan encoded{"stale", 1, 1};
            REQUIRE(d.begin_batch(batch, err));
            REQUIRE(!encode_wide_gdn(d, batch, bad, n, tile, encoded, err));
            REQUIRE(err.field == field && !batch.dispatches());
            REQUIRE(!encoded.function && !encoded.dispatches && !encoded.scratch_bytes);
        };
        if (!loaded) {
            reject(v, 16, 16, "library");
            return;
        }
        for (auto tile : {0u, 8u, 16u, 32u}) {
            reject(v, 0, tile, "positions");
            reject(v, (tile ? tile : kMax) + 1, tile, "positions");
        }
        reject(v, 1, 4, "positions");
        auto bad = v;
        bad.rows = 32;
        reject(bad, 16, 16, "shape");
        bad = v;
        bad.k = UINT32_MAX;
        reject(bad, 16, 16, "shape");
        bad = v;
        bad.scratch.offset_bytes += 32;
        reject(bad, 32, 32, "scratch");
        bad.scratch = v.weights;
        reject(bad, 32, 32, "scratch");
        bad.scratch = {};
        reject(bad, 1, 32, "scratch");
        // Every buffer ends 16 bytes after its range. Eight bytes further
        // on, only the alignment is wrong.
        bad = v;
        bad.scratch.offset_bytes += 8;
        reject(bad, 32, 32, "scratch");
        bad = v;
        bad.trace = v.scratch;
        reject(bad, 16, 16, "trace");
        for (auto tile : {0u, 32u}) {
            bad = v;
            bad.weights.offset_bytes = UINT64_MAX - 15;
            reject(bad, 32, tile, "weights");
            bad = v;
            bad.weights.offset_bytes += 8;
            reject(bad, 32, tile, "weights");
            bad = v;
            bad.trace.offset_bytes += 20;
            reject(bad, 32, tile, "trace");
            bad = v;
            bad.input[3].offset_bytes += 32;
            reject(bad, 32, tile, "input");
            bad = v;
            bad.input[3].offset_bytes += 8;
            reject(bad, 32, tile, "input");
            bad = v;
            bad.output[3].offset_bytes += 2;
            reject(bad, 32, tile, "output");
            bad = v;
            bad.output[3] = v.output[0];
            reject(bad, 32, tile, "output");
            bad = v;
            bad.input[3] = v.output[0];
            reject(bad, 25, tile, "input");
            bad = v;
            bad.output[2] = v.trace;
            reject(bad, 17, tile, "output");
        }
#ifdef STBL_WIDE_GDN_SIM
        // Metal's dispatcher never reports these settings. The simulator's
        // fields are not const, so change them for one refusal each.
        auto &lanes = const_cast<DeviceCapabilities &>(d.device_caps()).thread_execution_width;
        lanes = 16;
        reject(v, 16, 16, "device");
        lanes = 32;
        auto &fast_math = const_cast<CompilerSettings &>(d.compiler_settings()).fast_math_enabled;
        fast_math = true;
        reject(v, 16, 16, "device");
        fast_math = false;
#endif
    }

    void verify(uint32_t n, uint32_t tile, bool trace, bool capture, uint64_t scratch) {
        guard(v.trace, trace ? n * rows * 4 : 0);
        guard(v.scratch, scratch);
        for (uint32_t b = 0; b < v.output.size(); ++b) {
            const auto first = b * kForwardWidth;
            const auto count = n > first ? std::min(kForwardWidth, n - first) : 0;
            guard(v.output[b], count * rows * 2);
            if (tile && count)
                exact("gather", data(v.scratch) + first * k * 2, data(v.input[b]), count * k * 2, first);
        }
        for (uint32_t c = 0; c < n; ++c) {
            const auto *y = data(v.output[c / kForwardWidth]) + (c % kForwardWidth) * rows * 2;
            const auto *f = data(v.trace) + c * rows * 4;
            auto *ref = expected.data() + c * rows;
            auto *ref32 = sums.data() + c * rows;
            if (capture) {
                std::memcpy(ref, y, rows * 2);
                std::memcpy(ref32, f, rows * 4);
                REQUIRE(ref[1] == (c % 2 ? 0x3f82 : 0x3f80) && ref[2] == 0x3f80 && ref[5] == 0x3f80 &&
                        ref[6] == 0x7f00 && ref[7] == 0x7f00);
                for (uint32_t r = 0; r < rows; ++r)
                    REQUIRE(bf16_is_finite(ref[r]) && std::isfinite(f32_from_bits(ref32[r])));
                continue;
            }
            exact("BF16", y, ref, rows * 2, c);
            if (trace) exact("FP32", f, ref32, rows * 4, c);
            if (tile) exact("packed output", data(v.scratch) + (n * k + c * rows) * 2, ref, rows * 2, c);
        }
    }

    void run(uint32_t n, uint32_t tile, bool trace, bool capture = false, int sample = -1) {
        for (auto span : v.output) poison(span);
        poison(v.trace);
        poison(v.scratch);
        auto view = v;
        if (!trace) view.trace = {};
        if (!tile) view.scratch = {};
        CommandBatch batch;
        WideGdnPlan encoded;
        GemvTiming timing;
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        REQUIRE(d.begin_batch(batch, err));
        REQUIRE(encode_wide_gdn(d, batch, view, n, tile, encoded, err));
        REQUIRE(d.commit(batch, err) && d.wait(batch, timing, err));
        const auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        const auto dispatches = tile ? 2 * ((n + 7) / 8) + 1 : n;
        const std::string function = tile ? "qw_wide_gdn_" + std::to_string(tile) : "gemv_bf16_k_view";
        REQUIRE(encoded.function && function == encoded.function && encoded.dispatches == dispatches);
        REQUIRE(timing.dispatches == dispatches && batch.dispatches() == dispatches);
        uint32_t width = 0;
        if (tile) {
            REQUIRE(encoded.scratch_bytes == 2 * n * (k + rows) + 8);
            uint32_t dummy;
            std::memcpy(&dummy, data(v.scratch) + encoded.scratch_bytes - 8, 4);
            REQUIRE(dummy == 0xa5a5a5a5u);
            std::memcpy(&width, data(v.scratch) + encoded.scratch_bytes - 4, 4);
            REQUIRE(width == tile);
        }
        verify(n, tile, trace, capture, encoded.scratch_bytes);
        if (sample >= 0 || (tile && trace)) {
            std::cout << (sample >= 0 ? "sample" : "parity") << " shape=" << name << " rows=" << rows
                      << " k=" << k << " positions=" << n << " function=" << function << " width=" << width
                      << " dispatches=" << timing.dispatches << " scratch_bytes=" << encoded.scratch_bytes;
            if (sample >= 0) {
                REQUIRE(timing.gpu_seconds > 0 && timing.wall_seconds > 0 && elapsed > 0);
                std::cout << " index=" << sample << " elapsed_s=" << elapsed << " commit_s=" << timing.wall_seconds
                          << " gpu_s=" << timing.gpu_seconds;
            }
            std::cout << std::endl;
        }
    }
};

void exercise(Matrix &m, bool bench) {
    m.refusals(true);
    m.run(kMax, 0, true, true);
    m.run(kMax, 0, false);
    // A one-position remainder can also arrive in a fixed wide tile.
    m.run(1, 16, true);
    m.run(1, 32, true);
    for (uint32_t n : {1u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u}) {
        const uint32_t tile = n <= 8 ? 8 : n <= 16 ? 16 : 32;
        m.run(n, tile, true);
        m.run(n, tile, false);
        if (!bench) continue;
        m.run(n, 0, false);
        for (int i = 0; i < 4; ++i) m.run(n, i == 1 || i == 2 ? tile : 0, false, false, i);
    }
}

}  // namespace

int main(int argc, char **argv) try {
    const bool bench = argc == 5 && std::string(argv[4]) == "--bench";
    if (argc != 4 && !bench) throw std::runtime_error("expected KERNELS WIDE_GDN FIXTURE [--bench]");
#ifdef STBL_WIDE_GDN_SIM
    if (bench) throw std::runtime_error("measurements require native Metal");
    std::cout << "CPU shader simulation" << std::endl;
#else
    stbl::metal::BenchmarkLock lock;
    if (!lock.acquire()) return 1;
#endif
    ComputeError err;
    CkptMeta meta;
    ModelShape shape;
    std::string why;
    if (!meta.open(argv[3], why)) throw std::runtime_error(why);
    REQUIRE(model_shape(meta, shape, err));
    const auto h = shape.hidden, v = shape.value_heads * shape.linear_dim, qkv = 2 * shape.key_heads * shape.linear_dim + v;
    std::unique_ptr<Dispatcher> d;
    REQUIRE(Dispatcher::create(argv[1], "", d, err));
    {
        Matrix m(*d, "qkv", qkv, h);
        m.refusals(false);
        REQUIRE(d->load_library(kWideGdnLibrary, argv[2], err));
#ifndef STBL_WIDE_GDN_SIM
        const auto &c = d->compiler_settings();
        std::cout << std::setprecision(12) << "device=" << std::quoted(d->device_caps().name)
                  << " compiler=" << std::quoted(__VERSION__)
                  << " language=" << c.language_version << " math=" << c.math_mode
                  << " functions=" << c.math_floating_point_functions << " fast_math=" << c.fast_math_enabled
                  << " control_sha256=" << c.kernel_sha256 << " wide_sha256=" << d->library_sha256(kWideGdnLibrary)
                  << " seed=" << kSeed << std::endl;
#endif
        exercise(m, bench);
    }
    {
        Matrix m(*d, "z", v, h);
        exercise(m, bench);
    }
    Matrix m(*d, "out", h, v);
    exercise(m, bench);
    std::cout << "PASS wide GDN projections" << std::endl;
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL wide GDN: " << e.what() << std::endl;
    return 1;
}
