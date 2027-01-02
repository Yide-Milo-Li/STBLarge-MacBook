// The gated residual on the device against the ordered host reference, under the rules of
// docs/metal/numerical-contract.md.
//
//   test_dense KERNELS DENSE QWEN4 [--mock] [--ckpt DIR --ids FILE [--positions N] [--any-shape]]
//              [--columns 1..16 --column-library FILE [--qwen4-columns FILE]]
//
// KERNELS, DENSE and QWEN4 are kernels.metal, kernels_dense.metal and kernels_qwen4.metal.
// --columns checks every width through the given one on synthetic inputs, also at every site
// and projection of --ckpt when supplied. With --ckpt and --ids the host decode runs N positions of the
// token IDs in FILE, and every gated-residual site of every layer runs on the device from the
// host decode's vectors with the checkpoint's weights. --mock is for a CPU stand-in of the
// dispatcher: fewer cases and no timing.
//
// Every device vector is compared with the reference computed from the vectors the device
// read. A value counts as
//   exact       equal to the reference
//   anchored    equal once the reference starts from the device's own FP32 rsqrt, SiLU or
//               sigmoid, which is within kExpMaxUlp of the host's
//   underflow   equal to the reference run with subnormals flushed to zero
//   unexplained anything else; the test fails on the first one.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

#include "metal/compute/benchmark_lock.h"
#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/gated_residual_columns.h"
#include "models/qwen4_moe/metal/gdn.h"
#include "models/qwen4_moe/metal/ple.h"
#include "models/qwen4_moe/metal/qsa.h"
#include "models/qwen4_moe/metal/reference/dense_ref.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"

#include "column_layout_checks.h"
#include "dense_checks.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace ref = stbl::models::qwen4_moe::metal::reference;
using namespace decode_checks;

namespace {

#define REQUIRE(call) do { if (!(call)) throw std::runtime_error(std::string(#call) + " " + err.format()); } while (0)

// The device buffers of one site, reused for every site of a shape.
class Rig {
public:
    Rig(Dispatcher &d, const ModelShape &s) : d_(d), s_(s) {
        ComputeError err;
        REQUIRE(hc_mix_layout(s, lay_, err));
        all_ = size_t{s.streams} * s.hidden;
        for (DeviceBuffer *b : {&h_, &norm_w_, &next_w_, &n_, &out_, &n_next_, &out_fused_, &n_fused_})
            REQUIRE(d.alloc_shared(all_ * 2, *b, err));
        REQUIRE(d.alloc_shared(size_t{s.lowrank} * all_ * 2, down_w_, err));
        REQUIRE(d.alloc_shared(all_ * s.lowrank * 2, up_w_, err));
        REQUIRE(d.alloc_shared(size_t{s.streams} * all_ * 2, inject_w_, err));
        REQUIRE(d.alloc_shared(size_t{s.hidden} * 2, o_, err));
        REQUIRE(d.alloc_shared(size_t{s.hidden} * 2, x_, err));
        REQUIRE(d.alloc_shared(64, inj_, err));
        REQUIRE(d.alloc_shared(3 * kHcTraceBytes, trace_, err));
        REQUIRE(d.alloc_shared(lay_.total_bytes, scratch_, err));
    }

    // Loads the site, encodes it as `batch` and leaves the views for timing runs.
    void load(const Site &site) {
        site_ = site;
        put(h_, site.h, all_);
        put(norm_w_, site.norm_w, all_);
        put(down_w_, site.down_w, size_t{s_.lowrank} * all_);
        put(up_w_, site.up_w, all_ * s_.lowrank);
        if (site.inject_w) put(inject_w_, site.inject_w, size_t{s_.streams} * all_);
        if (site.o) put(o_, site.o, s_.hidden);
        if (site.next_norm_w) put(next_w_, site.next_norm_w, all_);
    }

    bool encode_norm(CommandBatch &batch, ComputeError &err) const {
        HcNormView v;
        v.order = site_.order == ref::NormOrder::kColumns ? HcSumOrder::kColumns : HcSumOrder::kPacks;
        v.x = {&h_, 0}, v.weight = {&norm_w_, 0}, v.n = {&n_, 0}, v.trace = {&trace_, 0};
        return encode_hc_norm(d_, batch, s_, v, err);
    }
    bool encode_mix(CommandBatch &batch, ComputeError &err) const {
        HcMixView v;
        v.weights.down = {&down_w_, 0}, v.weights.up = {&up_w_, 0};
        if (site_.inject_w) v.weights.inject = {&inject_w_, 0}, v.inj = {&inj_, 0};
        v.n = {&n_, 0}, v.scratch = {&scratch_, 0}, v.x = {&x_, 0};
        return encode_hc_mix(d_, batch, s_, v, err);
    }
    HcCombineView combine_view(const DeviceBuffer &out) const {
        HcCombineView v;
        v.x = {&h_, 0}, v.o = {&o_, 0}, v.inj = {&inj_, 0}, v.out = {&out, 0};
        return v;
    }
    bool encode_separate(CommandBatch &batch, ComputeError &err) const {
        HcNormView v;
        v.order = HcSumOrder::kPacks;
        v.x = {&out_, 0}, v.weight = {&next_w_, 0}, v.n = {&n_next_, 0}, v.trace = {&trace_, kHcTraceBytes};
        return encode_hc_combine(d_, batch, s_, combine_view(out_), err) && encode_hc_norm(d_, batch, s_, v, err);
    }
    bool encode_fused(CommandBatch &batch, ComputeError &err) const {
        HcCombineNormView v;
        v.combine = combine_view(out_fused_);
        v.weight = {&next_w_, 0}, v.n = {&n_fused_, 0}, v.trace = {&trace_, 2 * kHcTraceBytes};
        return encode_hc_combine_norm(d_, batch, s_, v, err);
    }

    // The whole site in one batch.
    SiteResult run() {
        ComputeError err;
        CommandBatch batch;
        GemvTiming timing;
        const bool wb = site_.o != nullptr;
        check(!wb || (site_.inject_w && site_.next_norm_w), "a write-back needs the inject vector and the next norm");
        REQUIRE(d_.begin_batch(batch, err));
        REQUIRE(encode_norm(batch, err));
        REQUIRE(encode_mix(batch, err));
        if (wb) REQUIRE(encode_separate(batch, err));
        if (wb) REQUIRE(encode_fused(batch, err));
        check(batch.dispatches() == (site_.inject_w ? 6u : 5u) + (wb ? 3u : 0u), "dispatch count");
        REQUIRE(d_.commit(batch, err));
        REQUIRE(d_.wait(batch, timing, err));
        SiteResult r;
        r.n = words(n_, 0, all_);
        r.trace = floats(trace_, 0, 8);
        r.down = words(scratch_, lay_.down, s_.lowrank);
        r.act = words(scratch_, lay_.act, s_.lowrank);
        r.silu = floats(scratch_, lay_.silu, s_.lowrank);
        r.gate = words(scratch_, lay_.gate, all_);
        r.sig = floats(scratch_, lay_.sig, all_ + s_.streams);
        r.x = words(x_, 0, s_.hidden);
        if (site_.inject_w) r.inject = words(scratch_, lay_.inject, s_.streams), r.inj = words(inj_, 0, s_.streams);
        if (wb) {
            r.out = words(out_, 0, all_), r.n_next = words(n_next_, 0, all_), r.trace_next = floats(trace_, kHcTraceBytes, 8);
            r.out_fused = words(out_fused_, 0, all_), r.n_fused = words(n_fused_, 0, all_);
            r.trace_fused = floats(trace_, 2 * kHcTraceBytes, 8);
        }
        return r;
    }

    const Dispatcher &dispatcher() const { return d_; }

private:
    static void put(DeviceBuffer &b, const uint16_t *src, size_t count) { memcpy(b.contents(), src, count * 2); }

    Dispatcher &d_;
    ModelShape s_;
    HcMixLayout lay_;
    size_t all_ = 0;
    Site site_;
    DeviceBuffer h_, norm_w_, next_w_, down_w_, up_w_, inject_w_, o_, n_, trace_, scratch_, x_, inj_;
    DeviceBuffer out_, n_next_, out_fused_, n_fused_;
};


Words random_words(size_t n, uint64_t seed, float scale) { return make_dense_bf16_vec(n, seed, scale); }

// Zeros of both signs, the smallest values, and values whose products leave the normal range.
void plant_edges(Words &v, uint64_t seed) {
    static const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080, 0x8080, 0x1c80, 0x9c80, 0x2000, 0x0100};
    for (size_t i = seed % 7; i < v.size(); i += 13) v[i] = edge[(i / 13 + seed) % (sizeof edge / sizeof edge[0])];
}

ModelShape synthetic_shape(uint32_t hidden, uint32_t lowrank) {
    ModelShape s;
    s.streams = 4, s.hidden = hidden, s.lowrank = lowrank, s.eps = 1e-6f;
    return s;
}

struct SyntheticCase {
    const char *name;
    float stream, weight, up;  // scales of the stream, the down and inject weights, the up weights
    bool edges;
};

Tally synthetic(Dispatcher &d, bool mock) {
    Tally total;
    const SyntheticCase cases[] = {
        {"plain", 2.0f, 0.05f, 0.5f, false},
        {"small", 1e-3f, 0.05f, 0.5f, false},
        {"saturated", 3.0f, 0.3f, 40.0f, false},  // gates far enough out for subnormal sigmoids
        {"edges", 2.0f, 0.05f, 0.5f, true},
    };
    for (const auto &dims : {std::pair<uint32_t, uint32_t>{2048, 256}, {256, 32}, {768, 96}}) {
        const ModelShape s = synthetic_shape(dims.first, dims.second);
        const size_t all = size_t{s.streams} * s.hidden;
        Rig rig(d, s);
        uint64_t seed = dims.first;
        for (const auto &c : cases) {
            for (int rep = 0; rep < (mock ? 1 : 4); ++rep) {
                for (bool mixer : {false, true}) {
                    for (ref::NormOrder order : {ref::NormOrder::kColumns, ref::NormOrder::kPacks}) {
                        Words h = random_words(all, ++seed, c.stream), norm_w = random_words(all, ++seed, 0.5f);
                        Words down = random_words(s.lowrank * all, ++seed, c.weight), up = random_words(all * s.lowrank, ++seed, c.up);
                        Words inject = random_words(s.streams * all, ++seed, c.weight), o = random_words(s.hidden, ++seed, c.stream);
                        Words next_w = random_words(all, ++seed, 0.5f);
                        if (c.edges) {
                            // The same columns in h and o, so a flushed product meets a small sum.
                            plant_edges(h, seed), plant_edges(norm_w, seed + 1), plant_edges(o, seed + 7);
                            norm_w[5] = 0xbf80;  // a gain of zero
                        }
                        Site site;
                        site.order = order, site.h = h.data(), site.norm_w = norm_w.data(), site.down_w = down.data();
                        site.up_w = up.data();
                        if (!mixer) site.inject_w = inject.data(), site.o = o.data(), site.next_norm_w = next_w.data();
                        rig.load(site);
                        const Tally t = check_site(s, site, rig.run());
                        total.add(t);
                        if (t.unexplained) {
                            total.print(std::string("synthetic ") + c.name + " hidden " + std::to_string(s.hidden));
                            throw std::runtime_error("unexplained difference in a synthetic case");
                        }
                    }
                }
            }
        }
    }
    check(mock || total.subnormal_sigmoids > 0, "no synthetic case reached a subnormal sigmoid");
    return total;
}

// Compare the public projection path with the original 32 ordered FMA chains.
// Run one regular shape before loading the auxiliary library as well.
void projection_cases(Dispatcher &d, bool loaded) {
    ComputeError err;
    uint64_t seed = 1403;
    for (const auto &dims : {std::pair<uint32_t, uint32_t>{4, 8192}, {256, 8192}, {32, 2048}, {8192, 256}}) {
        const uint32_t rows = dims.first, k = dims.second;
        if (!loaded && rows != 4) continue;
        Words w = random_words(size_t{rows} * k, ++seed, 0.1f), x = random_words(k, ++seed, 2.0f);
        DeviceBuffer wb, xb, yb;
        REQUIRE(d.alloc_shared(w.size() * 2 + 32, wb, err));
        REQUIRE(d.alloc_shared(k * 2 + 32, xb, err));
        REQUIRE(d.alloc_shared(rows * 2 + 16, yb, err));
        for (bool edges : {false, true}) {
            if (edges) {
                std::fill_n(w.begin(), 4 * k, 0);
                std::fill_n(x.begin(), 32, 0x3f80);  // 1
                w[0] = 0x3f80, w[1] = 0x3b80;       // even tie
                w[k] = 0x3f81, w[k + 1] = 0x3b80;   // odd tie
                w[2 * k] = 0x4c80, w[2 * k + 16] = 0xcc80, w[2 * k + 1] = 0x3f80;
                w[3 * k] = 1, w[3 * k + 16] = 0x8001, w[3 * k + 2] = 0x8000;
            }
            memcpy(static_cast<uint8_t *>(wb.contents()) + 16, w.data(), w.size() * 2);
            memcpy(static_cast<uint8_t *>(xb.contents()) + 32, x.data(), k * 2);
            Words want(rows);
            Floats sums(rows);
            gemv_bf16_ref(w.data(), rows, k, x.data(), sums.data(), want.data());
            if (edges) check(want[0] == 0x3f80 && want[1] == 0x3f82 && want[2] == 0x3f80 && want[3] == 0, "edge inputs");
            for (unsigned offset : {4u, 2u}) {
                if (offset == 2 && k == 256) continue;  // Only K512 accepts two-byte alignment.
                CommandBatch batch;
                GemvTiming timing;
                memset(yb.contents(), 0xee, yb.bytes());
                REQUIRE(d.begin_batch(batch, err));
                REQUIRE(encode_projection(d, batch, rows, k, {&wb, 16}, {&xb, 32}, {&yb, offset}, err));
                REQUIRE(d.commit(batch, err));
                REQUIRE(d.wait(batch, timing, err));
                const auto *guard = static_cast<const uint8_t *>(yb.contents());
                check(timing.dispatches == 1 && words(yb, offset, rows) == want &&
                      guard[offset - 1] == 0xee && guard[offset + rows * 2] == 0xee, "projection words or bounds");
            }
        }
        auto reject = [&](DeviceSpan w0, DeviceSpan y) {
            CommandBatch batch;
            REQUIRE(d.begin_batch(batch, err));
            check(!encode_projection(d, batch, rows, k, w0, {&xb, 32}, y, err), "invalid projection encoded");
        };
        reject({&wb, k == 256 ? 4u : 8u}, {&yb, 4});
        reject({&wb, 16}, {&yb, 20});
        reject({&wb, 16}, {&wb, 16});
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

// GPU time of one operation over n columns against n single-position dispatches of it, with the
// device warm: host work between batches lets the GPU clock down, so the two batches alternate
// back to back. Each batch repeats its operation `chain` times.
template <class Columns, class Single>
void time_columns(const Dispatcher &d, const std::string &label, uint32_t n, int chain, Columns columns, Single single) {
    constexpr int warm = 96, runs = 200;
    ComputeError err;
    std::vector<double> together, apart;
    for (int i = -warm; i < runs; ++i) {
        for (int which = 0; which < 2; ++which) {
            const bool batched = (which ^ (i & 1)) != 0;
            CommandBatch batch;
            GemvTiming timing;
            REQUIRE(d.begin_batch(batch, err));
            for (int r = 0; r < chain; ++r) {
                if (batched) {
                    REQUIRE(columns(batch, err));
                } else {
                    for (uint32_t c = 0; c < n; ++c) REQUIRE(single(batch, c, err));
                }
            }
            REQUIRE(d.commit(batch, err));
            REQUIRE(d.wait(batch, timing, err));
            if (i >= 0) (batched ? together : apart).push_back(timing.gpu_seconds * 1e6 / chain);
        }
    }
    std::cout << "timing columns " << n << " " << label << " gpu_us together " << median(together)
              << " single " << median(apart) << "\n";
}

// Use a different input per position, even when a checkpoint is supplied without prompt IDs.
// The oracle runs the selected single-position kernels, including any device specialization.
void column_site(Dispatcher &d, const ModelShape &s, Site site, uint32_t width, const std::string &name,
                 uint64_t seed, bool timed) {
    Rig single(d, s);
    const size_t all = size_t{s.streams} * s.hidden;
    const bool wb = site.inject_w != nullptr;
    Words h = random_words(width * all, ++seed, 2.0f);
    Words o = random_words(width * s.hidden, ++seed, 1.0f);
    plant_edges(h, seed);
    plant_edges(o, seed + 7);
    // Each small square is half an ULP of the large square. A pack loses all
    // seven additions, while the column reduction pairs six of them first.
    h[0] = f32_to_bf16_rne(128.0f);
    std::fill_n(h.begin() + 1, 7, f32_to_bf16_rne(1.0f / 32.0f));
    std::fill(h.begin() + 8, h.begin() + s.hidden, 0);
    std::vector<SiteResult> want;
    for (uint32_t c = 0; c < width; ++c) {
        site.h = h.data() + c * all;
        site.o = wb ? o.data() + c * s.hidden : nullptr;
        single.load(site);
        want.push_back(single.run());
    }
    const float extra = site.order == ref::NormOrder::kColumns ? 6.0f / 1024.0f : 0.0f;
    check(want.front().trace[0] == 16384.0f + extra, name + " single norm order");

    ComputeError err;
    std::deque<DeviceBuffer> buffers;
    const auto buffer = [&](size_t bytes, const uint16_t *data = nullptr) {
        auto &b = buffers.emplace_back();
        REQUIRE(d.alloc_shared(bytes + 32, b, err));
        memset(b.contents(), 0xee, b.bytes());
        if (data) memcpy(static_cast<uint8_t *>(b.contents()) + 16, data, bytes);
        return DeviceSpan{&b, 16};
    };
    const auto order = site.order == ref::NormOrder::kColumns ? HcSumOrder::kColumns : HcSumOrder::kPacks;
    HcNormView norm{order, buffer(h.size() * 2, h.data()), buffer(all * 2, site.norm_w),
                    buffer(h.size() * 2), buffer(width * kHcTraceBytes)};
    HcMixLayout maximum;
    REQUIRE(hc_mix_columns_layout(s, width, maximum, err));
    HcMixView mix;
    mix.n = norm.n;
    mix.weights.down = buffer(s.lowrank * all * 2, site.down_w);
    mix.weights.up = buffer(all * s.lowrank * 2, site.up_w);
    mix.scratch = buffer(maximum.total_bytes);
    mix.x = buffer(width * s.hidden * 2);
    HcCombineNormView fused;
    HcNormView next;
    HcCombineView combine;
    if (wb) {
        mix.weights.inject = buffer(s.streams * all * 2, site.inject_w);
        mix.inj = buffer(width * s.streams * 2);
        combine = {norm.x, buffer(o.size() * 2, o.data()), mix.inj, buffer(h.size() * 2)};
        next = {HcSumOrder::kPacks, combine.out, buffer(all * 2, site.next_norm_w),
                buffer(h.size() * 2), buffer(width * kHcTraceBytes)};
        fused = {combine, next.weight, buffer(h.size() * 2), buffer(width * kHcTraceBytes)};
        fused.combine.out = buffer(h.size() * 2);
    }
    const DeviceSpan outputs[] = {norm.n, norm.trace, mix.scratch, mix.x, mix.inj, combine.out, next.n, next.trace,
                                  fused.combine.out, fused.n, fused.trace};
    for (uint32_t n = 1; n <= width; ++n) {
        HcMixLayout lay;
        REQUIRE(hc_mix_columns_layout(s, n, lay, err));
        const auto scratch = [&](uint64_t offset) { return DeviceSpan{mix.scratch.buffer, mix.scratch.offset_bytes + offset}; };
        const auto label = name + " width " + std::to_string(n);
        // Poison reused outputs so missing writes cannot pass on a previous width's prefix.
        for (auto span : outputs) {
            if (span.buffer) memset(span.buffer->contents(), 0xee, span.buffer->bytes());
        }
        CommandBatch batch;
        GemvTiming timing;
        REQUIRE(d.begin_batch(batch, err));
        REQUIRE(encode_hc_norm_columns(d, batch, s, norm, n, err));
        REQUIRE(encode_hc_mix_columns(d, batch, s, mix, n, err));
        if (wb) {
            REQUIRE(encode_hc_combine_columns(d, batch, s, combine, n, err));
            REQUIRE(encode_hc_norm_columns(d, batch, s, next, n, err));
            REQUIRE(encode_hc_combine_norm_columns(d, batch, s, fused, n, err));
        }
        const uint32_t each = splits_projection_columns(d, s.lowrank) ? n : (n + 7) / 8;
        check(batch.dispatches() == (wb ? 6 + 3 * each : 3 + 2 * each), label + " dispatch count");
        REQUIRE(d.commit(batch, err));
        REQUIRE(d.wait(batch, timing, err));
        for (uint32_t c = 0; c < n; ++c) {
            const auto &r = want[c];
            const auto same = [&](const char *stage, DeviceSpan span, const auto &expected, size_t skip = 0) {
                const size_t size = sizeof(expected[0]), count = expected.size() - skip;
                const auto *p = static_cast<const uint8_t *>(span.buffer->contents()) + span.offset_bytes +
                                c * expected.size() * size;
                if (!memcmp(p, expected.data(), size * count)) return;
                size_t i = 0;
                while (i < count && !memcmp(p + size * i, &expected[i], size)) ++i;
                throw std::runtime_error(label + " column " + std::to_string(c) + " " + stage + " word " + std::to_string(i));
            };
            same("norm trace", norm.trace, r.trace);
            same("norm", norm.n, r.n);
            same("down", scratch(lay.down), r.down);
            same("SiLU", scratch(lay.silu), r.silu);
            same("activation", scratch(lay.act), r.act);
            same("gate", scratch(lay.gate), r.gate);
            same("sigmoid", scratch(lay.sig), r.sig, wb ? 0 : s.streams);
            same("mix", mix.x, r.x);
            if (wb) {
                same("inject", scratch(lay.inject), r.inject);
                same("inj", mix.inj, r.inj);
                same("write-back", combine.out, r.out);
                same("next trace", next.trace, r.trace_next);
                same("next norm", next.n, r.n_next);
                same("fused write-back", fused.combine.out, r.out_fused);
                same("fused trace", fused.trace, r.trace_fused);
                same("fused norm", fused.n, r.n_fused);
            }
        }
        for (auto span : outputs) {
            if (!span.buffer) continue;
            const auto *p = static_cast<const uint8_t *>(span.buffer->contents());
            const size_t size = span.buffer->bytes();
            const size_t end = span.offset_bytes + (size - 32) / width * n;
            const auto intact = [](uint8_t b) { return b == 0xee; };
            check(std::all_of(p, p + span.offset_bytes, intact) && std::all_of(p + end, p + size, intact),
                  label + " wrote outside the active columns");
        }
        if (!timed) continue;
        // Position c's part of a span that holds `bytes` a position.
        const auto part = [](DeviceSpan span, uint32_t c, uint64_t bytes) {
            return DeviceSpan{span.buffer, span.offset_bytes + c * bytes};
        };
        const auto combine_at = [&](HcCombineView v, uint32_t c) {
            v.x = part(v.x, c, all * 2), v.o = part(v.o, c, s.hidden * 2);
            v.inj = part(v.inj, c, s.streams * 2), v.out = part(v.out, c, all * 2);
            return v;
        };
        const auto measure = [&](const char *operation, auto columns, auto single) {
            time_columns(d, name + " " + operation, n, 8, columns, single);
        };
        measure("norm", [&](CommandBatch &b, ComputeError &e) { return encode_hc_norm_columns(d, b, s, norm, n, e); },
                [&](CommandBatch &b, uint32_t c, ComputeError &e) {
                    HcNormView v = norm;
                    v.x = part(v.x, c, all * 2), v.n = part(v.n, c, all * 2), v.trace = part(v.trace, c, kHcTraceBytes);
                    return encode_hc_norm(d, b, s, v, e);
                });
        measure("mix", [&](CommandBatch &b, ComputeError &e) { return encode_hc_mix_columns(d, b, s, mix, n, e); },
                [&](CommandBatch &b, uint32_t c, ComputeError &e) {
                    HcMixView v = mix;
                    v.n = part(v.n, c, all * 2), v.scratch = part(v.scratch, c, maximum.total_bytes / width);
                    v.x = part(v.x, c, s.hidden * 2), v.inj = part(v.inj, c, s.streams * 2);
                    return encode_hc_mix(d, b, s, v, e);
                });
        if (!wb) continue;
        measure("write_back",
                [&](CommandBatch &b, ComputeError &e) { return encode_hc_combine_columns(d, b, s, combine, n, e); },
                [&](CommandBatch &b, uint32_t c, ComputeError &e) { return encode_hc_combine(d, b, s, combine_at(combine, c), e); });
        measure("write_back_norm",
                [&](CommandBatch &b, ComputeError &e) { return encode_hc_combine_norm_columns(d, b, s, fused, n, e); },
                [&](CommandBatch &b, uint32_t c, ComputeError &e) {
                    HcCombineNormView v = fused;
                    v.combine = combine_at(v.combine, c), v.n = part(v.n, c, all * 2);
                    v.trace = part(v.trace, c, kHcTraceBytes);
                    return encode_hc_combine_norm(d, b, s, v, e);
                });
    }
}

void column_sites(Dispatcher &d, const ModelShape &s, ref::WeightSource &weights, uint32_t width) {
    const std::string root = "model.language_model.";
    const size_t all = size_t{s.streams} * s.hidden;
    const size_t last = 2 * s.qsa.size();
    const auto prefix = [&](size_t index) {
        if (index == last) return root + "hyper_connection_mixer.";
        return root + "layers." + std::to_string(index / 2) +
               (index % 2 ? ".mlp_hyper_connection." : ".attn_hyper_connection.");
    };
    const auto tensor = [&](const std::string &name, size_t count) {
        std::string why;
        const auto *w = weights.words(name, count, why);
        check(w != nullptr, name + " " + why);
        return w;
    };
    for (size_t i = 0; i <= last; ++i) {
        const std::string p = prefix(i);
        Site site;
        site.order = i == 0 || i == 2 * s.ple_layer ? ref::NormOrder::kColumns : ref::NormOrder::kPacks;
        site.norm_w = tensor(p + "hc_norm.weight", all);
        site.down_w = tensor(p + "input_mix_weight_down.weight", s.lowrank * all);
        site.up_w = tensor(p + "input_mix_weight_up.weight", all * s.lowrank);
        if (i != last) {
            site.inject_w = tensor(p + "block_inject_weight.weight", s.streams * all);
            site.next_norm_w = tensor(prefix(i + 1) + "hc_norm.weight", all);
        }
        column_site(d, s, site, width, p, 400 + i, false);
    }
    std::cout << "PASS " << last + 1 << " checkpoint sites at widths 1.." << width << " against single sites\n";
}

void column_refusals(Dispatcher &d) {
    const auto s = synthetic_shape(256, 32);
    ComputeError err;
    CommandBatch batch;
    REQUIRE(d.begin_batch(batch, err));
    HcMixLayout lay;
    for (uint32_t n : {0u, kWideWidth + 1, UINT32_MAX}) {
        check(!hc_mix_columns_layout(s, n, lay, err) && !lay.total_bytes && err.field == "columns", "layout width");
        check(!encode_hc_norm_columns(d, batch, s, {}, n, err) && err.field == "columns", "norm width");
        check(!encode_hc_mix_columns(d, batch, s, {}, n, err) && err.field == "columns", "mix width");
        check(!encode_hc_combine_columns(d, batch, s, {}, n, err) && err.field == "columns", "write-back width");
        check(!encode_hc_combine_norm_columns(d, batch, s, {}, n, err) && err.field == "columns", "fused width");
    }
    REQUIRE(hc_mix_columns_layout(s, 8, lay, err));
    DeviceBuffer buf;
    REQUIRE(d.alloc_shared(lay.total_bytes, buf, err));
    HcMixView mix;
    mix.inj = {&buf, 0};
    check(!encode_hc_mix_columns(d, batch, s, mix, 8, err) && err.field == "inj", "unpaired inject output");
    mix.inj = {};
    for (uint64_t offset : {uint64_t{8}, uint64_t{16}, UINT64_MAX - 15}) {
        mix.scratch = {&buf, offset};
        check(!encode_hc_mix_columns(d, batch, s, mix, 8, err) && err.field == "scratch", "invalid column scratch");
    }
    HcNormView norm;
    norm.order = static_cast<HcSumOrder>(2);
    check(!encode_hc_norm_columns(d, batch, s, norm, 8, err) && err.field == "order", "invalid order");
    check(!batch.dispatches(), "invalid column arguments dispatched work");
    norm = {HcSumOrder::kColumns, {&buf, 0}, {&buf, 16384}, {&buf, 18432},
            {&buf, buf.bytes() - 7 * kHcTraceBytes}};
    check(!encode_hc_norm_columns(d, batch, s, norm, 8, err) && err.field == "buffer", "short column trace");
    check(!d.commit(batch, err), "a refused column binding left a committable batch");
    std::cout << "PASS column refusals\n";
}

// Compare against the dispatcher's selected single-column path, including any device specialization.
void column_cases(Dispatcher &d, uint32_t width, const std::string &ckpt, bool any_shape, bool mock) {
    column_refusals(d);
    ComputeError err;
    uint64_t seed = 117;
    size_t tested = 0;
    std::set<std::pair<uint32_t, uint32_t>> timed;  // rows and k: the time does not depend on the words
    const auto compare = [&](const std::string &name, const uint16_t *w, const Words &x, uint32_t rows, uint32_t k,
                             uint32_t prefix, bool time) {
        DeviceBuffer wb, xb, yb, one;
        REQUIRE(d.alloc_shared(uint64_t{rows} * k * 2, wb, err));
        REQUIRE(d.alloc_shared(x.size() * 2, xb, err));
        REQUIRE(d.alloc_shared(uint64_t{rows} * width * 2 + 8, yb, err));
        REQUIRE(d.alloc_shared(uint64_t{rows} * 2, one, err));
        memcpy(wb.contents(), w, size_t{rows} * k * 2);
        memcpy(xb.contents(), x.data(), x.size() * 2);
        GemvRowsView v{rows, k, {&wb, 0}, {&xb, 0}, {&yb, 4}, {}};
        if (!tested) {
            CommandBatch invalid;
            REQUIRE(d.begin_batch(invalid, err));
            check(!encode_gemv_columns(d, invalid, v, 9, err), "invalid width of the shared read");
            for (uint32_t bad : {0u, kWideColumns + 1})
                check(!encode_gemv_columns(d, invalid, v, bad, err) && !encode_projection_columns(d, invalid, v, bad, err), "invalid width");
            auto bad = v;
            bad.output_f32 = {&one, 0};
            check(!encode_gemv_columns(d, invalid, bad, 1, err) && err.field == "output", "ignored FP32 output");
            bad = v;
            const uint32_t most = std::min(width, 8u);
            bad.input.offset_bytes = xb.bytes() - uint64_t{most} * k * 2 + 8;
            check(!encode_gemv_columns(d, invalid, bad, most, err) && err.field == "buffer", "short column input");
        }
        GemvTiming timing;
        Words baseline(size_t{rows} * width);
        for (uint32_t c = 0; c < width; ++c) {
            CommandBatch single;
            REQUIRE(d.begin_batch(single, err));
            REQUIRE(encode_projection(d, single, rows, k, v.weights, {&xb, uint64_t{c} * k * 2}, {&one, 0}, err));
            REQUIRE(d.commit(single, err));
            REQUIRE(d.wait(single, timing, err));
            memcpy(baseline.data() + size_t{c} * rows, one.contents(), size_t{rows} * 2);
        }
        // Score a restricted head from the same buffer and check it against the full single-column logits.
        for (const uint32_t active : {rows, prefix}) {
            if (!active) continue;
            v.rows = active;
            const std::string label = active == rows ? name : name + "_prefix";
            for (uint32_t i = 0; i < 2 * width; ++i) {
                // The shared read, then the encoder the model uses.
                const uint32_t n = i / 2 + 1;
                const bool chosen = i % 2 != 0;
                if (!chosen && n > 8) continue;  // the shared read takes eight
                CommandBatch batch;
                REQUIRE(d.begin_batch(batch, err));
                memset(yb.contents(), 0xee, yb.bytes());
                REQUIRE((chosen ? encode_projection_columns : encode_gemv_columns)(d, batch, v, n, err));
                check(batch.dispatches() == (chosen && splits_projection_columns(d, active) ? n : (n + 7) / 8), label + " column dispatch count");
                REQUIRE(d.commit(batch, err));
                REQUIRE(d.wait(batch, timing, err));
                const auto *p = static_cast<const uint8_t *>(yb.contents());
                const size_t bytes = size_t{n} * active * 2;
                const auto intact = [](uint8_t b) { return b == 0xee; };
                check(std::all_of(p, p + 4, intact) && std::all_of(p + 4 + bytes, p + yb.bytes(), intact),
                      label + " column output bounds");
                for (uint32_t c = 0; c < n; ++c) {
                    check(!memcmp(p + 4 + size_t{c} * active * 2, baseline.data() + size_t{c} * rows, active * 2),
                          label + " differs at width " + std::to_string(n) + " column " + std::to_string(c));
                }
            }
            ++tested;
            if (!time || !timed.insert({active, k}).second) continue;
            // The single dispatches write one 16-byte aligned vector a position.
            const uint64_t stride = (uint64_t{active} * 2 + 15) & ~uint64_t{15};
            DeviceBuffer out;
            REQUIRE(d.alloc_shared(width * stride, out, err));
            const int chain = uint64_t{active} * k <= (1u << 22) ? 8 : 1;
            for (uint32_t n = 1; n <= std::min(width, 8u); ++n) {
                time_columns(d, "matrix " + label + " rows " + std::to_string(active) + " k " + std::to_string(k), n, chain,
                             [&](CommandBatch &b, ComputeError &e) { return encode_gemv_columns(d, b, v, n, e); },
                             [&](CommandBatch &b, uint32_t c, ComputeError &e) {
                                 return encode_projection(d, b, active, k, v.weights, {&xb, uint64_t{c} * k * 2},
                                                          {&out, c * stride}, e);
                             });
            }
        }
    };
    for (auto [rows, k] : {std::pair<uint32_t, uint32_t>{5, 64}, {16, 512}, {7, 2048}}) {
        auto w = random_words(size_t{rows} * k, ++seed, 0.15f);
        auto x = random_words(size_t{width} * k, ++seed, 1.0f);
        // Row 0 sums to 1 only if 2^26 and -2^26 cancel at residue distance 16 before the 1 is
        // added at distance 1. The rounding to BF16 hides another order in most random rows.
        std::fill_n(w.begin(), k, 0);
        w[0] = 0x4c80, w[16] = 0xcc80, w[1] = 0x3f80;
        for (uint32_t c = 0; c < width; ++c) std::fill_n(x.begin() + size_t{c} * k, 32, 0x3f80);
        compare("synthetic", w.data(), x, rows, k, rows == 16 ? 5 : 0, false);
    }
    const auto s = synthetic_shape(mock ? 256 : 2048, mock ? 32 : 256);
    const size_t all = size_t{s.streams} * s.hidden;
    const auto norm = random_words(all, ++seed, 0.5f), next = random_words(all, ++seed, 0.5f);
    const auto down = random_words(s.lowrank * all, ++seed, 0.05f), up = random_words(all * s.lowrank, ++seed, 0.5f);
    const auto inject = random_words(s.streams * all, ++seed, 0.05f);
    Site site;
    site.norm_w = norm.data(), site.down_w = down.data(), site.up_w = up.data();
    site.inject_w = inject.data(), site.next_norm_w = next.data();
    column_site(d, s, site, width, "synthetic_residual", ++seed, !mock);
    site.inject_w = nullptr, site.next_norm_w = nullptr, site.order = ref::NormOrder::kPacks;
    column_site(d, s, site, width, "synthetic_mixer", ++seed, !mock);
    std::cout << "PASS synthetic residual and mixer at widths 1.." << width << " against single sites\n";
    if (!ckpt.empty()) {
        CkptMeta meta;
        ModelShape shape;
        std::string why;
        check(meta.open(ckpt, why), why);
        REQUIRE(any_shape ? config_shape(meta, shape, err) : model_shape(meta, shape, err));
        auto weights = ref::open_checkpoint(ckpt, why);
        check(weights != nullptr, why);
        column_sites(d, shape, *weights, width);
        for (const auto &t : decode_tensors(shape)) {
            if (t.shape.size() != 2 || (t.kind != WeightKind::kResident && t.kind != WeightKind::kRaw)) continue;
            const uint32_t rows = t.shape[0], k = t.shape[1];
            const auto *w = weights->words(t.name, size_t{rows} * k, why);
            check(w != nullptr, why);
            const auto prefix = t.name == "lm_head.weight" ? ref::draft_rows(shape, {0}) : 0u;
            const auto x = random_words(size_t{width} * k, ++seed, 1.0f);
            compare(t.name, w, x, rows, k, prefix < rows ? prefix : 0u, !mock);
        }
    }
    column_layout_checks::column_layout_cases(d);
    std::cout << "PASS " << tested << " BF16 matrices at widths 1.." << width << " against single projections\n";
}

// gemv_bf16_rows at shapes the pinned GEMV refuses, with the sums before their rounding.
void rows_cases(Dispatcher &d) {
    ComputeError err;
    uint64_t seed = 77;
    for (const auto &dims : {std::pair<uint32_t, uint32_t>{1, 32}, {3, 64}, {37, 256}, {300, 2048}, {8192, 256}}) {
        const uint32_t rows = dims.first, k = dims.second;
        const Words w = random_words(size_t{rows} * k, ++seed, 0.1f), x = random_words(k, ++seed, 2.0f);
        DeviceBuffer wb, xb, yb, fb;
        CommandBatch batch;
        GemvTiming timing;
        REQUIRE(d.alloc_shared(w.size() * 2 + 16, wb, err));
        REQUIRE(d.alloc_shared(k * 2 + 16, xb, err));
        REQUIRE(d.alloc_shared(rows * 2 + 16, yb, err));
        REQUIRE(d.alloc_shared(rows * 4 + 16, fb, err));
        memcpy(static_cast<uint8_t *>(wb.contents()) + 8, w.data(), w.size() * 2);
        memcpy(static_cast<uint8_t *>(xb.contents()) + 16, x.data(), x.size() * 2);
        memset(yb.contents(), 0xee, yb.bytes());
        GemvRowsView v;
        v.rows = rows, v.k = k, v.weights = {&wb, 8}, v.input = {&xb, 16}, v.output_bf16 = {&yb, 4}, v.output_f32 = {&fb, 8};
        REQUIRE(d.begin_batch(batch, err));
        REQUIRE(encode_gemv_rows(d, batch, v, err));
        v.output_f32 = {};
        v.output_bf16 = {&yb, (yb.bytes() + 3) & ~uint64_t{3}};
        check(!encode_gemv_rows(d, batch, v, err) && err.field == "buffer", "output past the buffer accepted");
        CommandBatch again;
        REQUIRE(d.begin_batch(again, err));
        v.output_bf16 = {&yb, 4};
        v.output_f32 = {&fb, 8};
        REQUIRE(encode_gemv_rows(d, again, v, err));
        REQUIRE(d.commit(again, err));
        REQUIRE(d.wait(again, timing, err));
        Floats want32(rows);
        Words want16(rows);
        gemv_bf16_ref(w.data(), static_cast<int32_t>(rows), static_cast<int32_t>(k), x.data(), want32.data(), want16.data());
        check(words(yb, 4, rows) == want16, "gemv_bf16_rows words at rows " + std::to_string(rows));
        check(!memcmp(static_cast<uint8_t *>(fb.contents()) + 8, want32.data(), rows * 4), "gemv_bf16_rows sums");
        const auto *guard = static_cast<const uint8_t *>(yb.contents());
        check(guard[3] == 0xee && guard[4 + rows * 2] == 0xee, "gemv_bf16_rows_f32 wrote outside its rows");
        // The kernel without the FP32 output.
        DeviceBuffer pb;
        CommandBatch plain;
        REQUIRE(d.alloc_shared(rows * 2 + 16, pb, err));
        memset(pb.contents(), 0xee, pb.bytes());
        v.output_bf16 = {&pb, 4};
        v.output_f32 = {};
        REQUIRE(d.begin_batch(plain, err));
        REQUIRE(encode_gemv_rows(d, plain, v, err));
        REQUIRE(d.commit(plain, err));
        REQUIRE(d.wait(plain, timing, err));
        guard = static_cast<const uint8_t *>(pb.contents());
        check(words(pb, 4, rows) == want16 && guard[3] == 0xee && guard[4 + rows * 2] == 0xee, "gemv_bf16_rows words or bounds");
    }
    GemvRowsView v;
    DeviceBuffer b;
    REQUIRE(d.alloc_shared(4096, b, err));
    v.rows = 4, v.k = 32, v.weights = {&b, 0}, v.input = {&b, 1024}, v.output_bf16 = {&b, 2048};
    const auto refused = [&](const char *field) { return !check_gemv_rows(v, err) && err.field == field; };
    check(check_gemv_rows(v, err), "valid rows view refused");
    v.k = 48;
    check(refused("shape"), "k 48 accepted");
    v.k = 32, v.rows = 0;
    check(refused("shape"), "no rows accepted");
    v.rows = UINT32_MAX;
    check(refused("shape"), "too many rows accepted");
    v.rows = 4, v.weights.offset_bytes = 4;
    check(refused("weights"), "misaligned weights accepted");
    v.weights.offset_bytes = 0, v.input.offset_bytes = 1028;
    check(refused("input"), "misaligned input accepted");
    std::cout << "PASS gemv_bf16_rows\n";
}

void refusals(Dispatcher &d) {
    ComputeError err;
    ModelShape s = synthetic_shape(256, 32);
    HcMixLayout lay;
    check(hc_mix_layout(s, lay, err) && lay.total_bytes % 16 == 0 && lay.gate % 16 == 0, "layout");
    for (const auto &bad : {std::pair<uint32_t, uint32_t>{300, 32}, {256, 48}, {0, 32}, {256, 0}}) {
        ModelShape w = synthetic_shape(bad.first, bad.second);
        check(!hc_mix_layout(w, lay, err) && err.field == "shape" && lay.total_bytes == 0, "bad shape accepted");
    }
    ModelShape three = s;
    three.streams = 3;
    check(!check_gated_residual_shape(three, err) && err.field == "shape", "three streams accepted");
    three = s, three.eps = 0;
    check(!check_gated_residual_shape(three, err) && err.field == "shape", "zero epsilon accepted");

    DeviceBuffer b;
    REQUIRE(d.alloc_shared(1 << 20, b, err));
    REQUIRE(hc_mix_layout(s, lay, err));
    HcMixView v;
    v.weights.down = {&b, 0}, v.weights.up = {&b, 1 << 17}, v.weights.inject = {&b, 1 << 18};
    v.n = {&b, 3 << 17}, v.scratch = {&b, 1 << 19}, v.x = {&b, 5 << 17};
    CommandBatch batch;
    REQUIRE(d.begin_batch(batch, err));
    check(!encode_hc_mix(d, batch, s, v, err) && err.field == "inj", "inject without its output accepted");
    v.inj = {&b, 6 << 17};
    v.scratch.offset_bytes += 8;
    check(!encode_hc_mix(d, batch, s, v, err) && err.field == "scratch", "misaligned scratch accepted");
    v.scratch = {};
    check(!encode_hc_mix(d, batch, s, v, err) && err.field == "scratch", "missing scratch accepted");
    // The output overlaps the norm it is computed from.
    HcNormView n;
    n.x = {&b, 0}, n.weight = {&b, 1 << 17}, n.n = {&b, 1024}, n.trace = {&b, 1 << 18};
    check(!encode_hc_norm(d, batch, s, n, err) && err.field == "overlap", "overlapping norm accepted");
    check(!d.commit(batch, err), "a refused encode left a batch that commits");
    std::cout << "PASS refusals\n";
}

// ---- Gated DeltaNet


class GdnRig {
public:
    GdnRig(Dispatcher &d, const ModelShape &s) : d_(d), s_(s) {
        ComputeError err;
        REQUIRE(gdn_layout(s, lay_, err));
        REQUIRE(gdn_state_layout(s, keep_, err));
        ch_ = gdn_channels(s), v_ = size_t{s.value_heads} * s.linear_dim;
        REQUIRE(d.alloc_shared(ch_ * s.hidden * 2, w_qkv_, err));
        REQUIRE(d.alloc_shared(v_ * s.hidden * 2, w_z_, err));
        REQUIRE(d.alloc_shared(size_t{s.value_heads} * s.hidden * 2, w_a_, err));
        REQUIRE(d.alloc_shared(size_t{s.value_heads} * s.hidden * 2, w_b_, err));
        REQUIRE(d.alloc_shared(s.hidden * v_ * 2, w_out_, err));
        REQUIRE(d.alloc_shared(ch_ * 4 * 2, w_conv_, err));
        // A_log, dt_bias and the norm weight, each at a multiple of 16 bytes.
        small_ = (size_t{s.value_heads} * 2 + 15) & ~size_t{15};
        REQUIRE(d.alloc_shared(2 * small_ + size_t{s.linear_dim} * 2, w_small_, err));
        REQUIRE(d.alloc_shared(size_t{s.hidden} * 2, x_, err));
        REQUIRE(d.alloc_shared(size_t{s.hidden} * 2, out_, err));
        REQUIRE(d.alloc_shared(keep_.total_bytes, state_, err));
        REQUIRE(d.alloc_shared(lay_.total_bytes, scratch_, err));
    }

    // Loads a layer's weights and starts a sequence.
    void load(const GdnTensors &t) {
        memcpy(w_qkv_.contents(), t.qkv, ch_ * s_.hidden * 2);
        memcpy(w_z_.contents(), t.z, v_ * s_.hidden * 2);
        memcpy(w_a_.contents(), t.a, size_t{s_.value_heads} * s_.hidden * 2);
        memcpy(w_b_.contents(), t.b, size_t{s_.value_heads} * s_.hidden * 2);
        memcpy(w_out_.contents(), t.out, s_.hidden * v_ * 2);
        memcpy(w_conv_.contents(), t.conv, ch_ * 4 * 2);
        auto *small = static_cast<uint8_t *>(w_small_.contents());
        memcpy(small, t.a_log, size_t{s_.value_heads} * 2);
        memcpy(small + small_, t.dt_bias, size_t{s_.value_heads} * 2);
        memcpy(small + 2 * small_, t.norm, size_t{s_.linear_dim} * 2);
        memset(state_.contents(), 0, state_.bytes());
    }

    Words history() const { return words(state_, keep_.history, 3 * ch_); }
    Floats state() const { return floats(state_, keep_.recurrent, v_ * s_.linear_dim); }

    GdnView view(uint64_t pos) const {
        GdnView v;
        v.weights.qkv = {&w_qkv_, 0}, v.weights.z = {&w_z_, 0}, v.weights.a = {&w_a_, 0}, v.weights.b = {&w_b_, 0};
        v.weights.out = {&w_out_, 0}, v.weights.conv = {&w_conv_, 0}, v.weights.a_log = {&w_small_, 0};
        v.weights.dt_bias = {&w_small_, small_}, v.weights.norm = {&w_small_, 2 * small_};
        v.x = {&x_, 0}, v.state = {&state_, 0}, v.scratch = {&scratch_, 0}, v.out = {&out_, 0}, v.position = pos;
        return v;
    }

    // GPU time of a step with the device warm: batches back to back, the whole step and its
    // five projections alone, alternating. The layer's state moves on; call it after the checks.
    void time(uint64_t pos, const std::string &label) {
        ComputeError err;
        constexpr int warm = 96, runs = 200;
        std::vector<double> whole, projections;
        const DeviceSpan x{&x_, 0};
        const auto at = [&](uint64_t offset) { return DeviceSpan{&scratch_, offset}; };
        for (int i = -warm; i < runs; ++i) {
            for (int part = 0; part < 2; ++part) {
                CommandBatch batch;
                GemvTiming timing;
                REQUIRE(d_.begin_batch(batch, err));
                if (part == 0) {
                    REQUIRE(encode_gdn(d_, batch, s_, view(pos++), err));
                } else {
                    REQUIRE(encode_projection(d_, batch, static_cast<uint32_t>(ch_), s_.hidden, {&w_qkv_, 0}, x, at(lay_.qkv), err));
                    REQUIRE(encode_projection(d_, batch, static_cast<uint32_t>(v_), s_.hidden, {&w_z_, 0}, x, at(lay_.z), err));
                    REQUIRE(encode_projection(d_, batch, s_.value_heads, s_.hidden, {&w_a_, 0}, x, at(lay_.a), err));
                    REQUIRE(encode_projection(d_, batch, s_.value_heads, s_.hidden, {&w_b_, 0}, x, at(lay_.b), err));
                    REQUIRE(encode_projection(d_, batch, s_.hidden, static_cast<uint32_t>(v_), {&w_out_, 0}, at(lay_.gated), {&out_, 0}, err));
                }
                REQUIRE(d_.commit(batch, err));
                REQUIRE(d_.wait(batch, timing, err));
                if (i >= 0) (part == 0 ? whole : projections).push_back(timing.gpu_seconds * 1e6);
            }
        }
        std::sort(whole.begin(), whole.end());
        std::sort(projections.begin(), projections.end());
        std::cout << "timing gdn " << label << " gpu_us step " << whole[runs / 2] << " p10 " << whole[runs / 10] << " p90 "
                  << whole[runs * 9 / 10] << " projections " << projections[runs / 2] << "\n";
    }

    GdnResult step(const uint16_t *x, uint64_t pos) {
        ComputeError err;
        CommandBatch batch;
        GemvTiming timing;
        memcpy(x_.contents(), x, size_t{s_.hidden} * 2);
        REQUIRE(d_.begin_batch(batch, err));
        REQUIRE(encode_gdn(d_, batch, s_, view(pos), err));
        check(batch.dispatches() == 10, "GDN dispatch count");
        REQUIRE(d_.commit(batch, err));
        REQUIRE(d_.wait(batch, timing, err));
        gpu_us_.push_back(timing.gpu_seconds * 1e6);
        const size_t keys = size_t{s_.key_heads} * s_.linear_dim;
        GdnResult r;
        r.qkv = words(scratch_, lay_.qkv, ch_), r.z = words(scratch_, lay_.z, v_);
        r.a = words(scratch_, lay_.a, s_.value_heads), r.b = words(scratch_, lay_.b, s_.value_heads);
        r.conv = words(scratch_, lay_.conv, ch_), r.silu = floats(scratch_, lay_.silu, ch_);
        r.q = floats(scratch_, lay_.q, keys), r.k = floats(scratch_, lay_.k, keys);
        r.inv_norm = floats(scratch_, lay_.inv_norm, 2 * s_.key_heads);
        r.funcs = floats(scratch_, lay_.funcs, size_t{s_.value_heads} * kGdnFunctions);
        r.beta = words(scratch_, lay_.beta, s_.value_heads), r.o = words(scratch_, lay_.o, v_);
        r.gated = words(scratch_, lay_.gated, v_), r.inv_rms = floats(scratch_, lay_.inv_rms, s_.value_heads);
        r.sig = floats(scratch_, lay_.sig, v_), r.out = words(out_, 0, s_.hidden);
        r.history = history(), r.state = state();
        return r;
    }

    std::vector<double> gpu_us_;  // of every checked step: the host work between them leaves the device cold

private:
    Dispatcher &d_;
    ModelShape s_;
    GdnLayout lay_;
    GdnStateLayout keep_;
    size_t ch_ = 0, v_ = 0, small_ = 0;
    DeviceBuffer w_qkv_, w_z_, w_a_, w_b_, w_out_, w_conv_, w_small_, x_, out_, state_, scratch_;
};


Tally gdn_synthetic(Dispatcher &d, bool mock) {
    Tally total;
    struct Case { const char *name; float gates; };
    for (const Case &c : {Case{"plain", 0.03f}, Case{"wide", 1.5f}}) {  // wide: sums above 20 and saturated gates
        for (int small = 0; small < 2; ++small) {
            ModelShape s = synthetic_shape(small ? 256 : 2048, 32);
            s.key_heads = small ? 2 : 16, s.value_heads = small ? 4 : 32, s.linear_dim = small ? 32 : 128;
            const size_t ch = gdn_channels(s), v = size_t{s.value_heads} * s.linear_dim;
            uint64_t seed = 900 + small;
            const Words qkv = random_words(ch * s.hidden, ++seed, 0.03f), z = random_words(v * s.hidden, ++seed, 0.05f);
            const Words a = random_words(size_t{s.value_heads} * s.hidden, ++seed, c.gates);
            const Words b = random_words(size_t{s.value_heads} * s.hidden, ++seed, c.gates);
            const Words out = random_words(s.hidden * v, ++seed, 0.02f), conv = random_words(ch * 4, ++seed, 0.6f);
            const Words a_log = random_words(s.value_heads, ++seed, 2.0f), dt_bias = random_words(s.value_heads, ++seed, 3.0f);
            const Words norm = random_words(s.linear_dim, ++seed, 0.5f);
            GdnTensors w;
            w.qkv = qkv.data(), w.z = z.data(), w.a = a.data(), w.b = b.data(), w.out = out.data(), w.conv = conv.data();
            w.a_log = a_log.data(), w.dt_bias = dt_bias.data(), w.norm = norm.data();
            GdnRig rig(d, s);
            rig.load(w);
            const uint64_t positions = mock ? 6 : 64;
            for (uint64_t pos = 0; pos < positions; ++pos) {
                const Words x = random_words(s.hidden, ++seed, pos % 5 == 4 ? 0.01f : 1.0f);
                const Words history = rig.history();
                const Floats state = rig.state();
                const Tally t = check_gdn_step(s, w, x.data(), pos, history, state, rig.step(x.data(), pos));
                total.add(t);
                if (t.unexplained) {
                    total.print(std::string("gdn synthetic ") + c.name + " hidden " + std::to_string(s.hidden) + " position " + std::to_string(pos));
                    throw std::runtime_error("unexplained difference in a synthetic GDN step");
                }
            }
        }
    }
    return total;
}

void gdn_refusals(Dispatcher &d) {
    ComputeError err;
    ModelShape s = synthetic_shape(256, 32);
    s.key_heads = 2, s.value_heads = 4, s.linear_dim = 32;
    GdnLayout lay;
    GdnStateLayout keep;
    check(gdn_layout(s, lay, err) && gdn_state_layout(s, keep, err) && lay.total_bytes % 16 == 0 && keep.recurrent % 16 == 0, "GDN layout");
    check(keep.total_bytes >= 3 * 256 * 2 + 4 * 32 * 32 * 4, "GDN state size");
    for (int bad = 0; bad < 3; ++bad) {
        ModelShape w = s;
        if (bad == 0) w.linear_dim = 48;
        if (bad == 1) w.value_heads = 5;
        if (bad == 2) w.key_heads = 0;
        check(!gdn_layout(w, lay, err) && err.field == "shape" && !gdn_state_layout(w, keep, err) && lay.total_bytes == 0, "bad GDN shape accepted");
    }
    DeviceBuffer b;
    CommandBatch batch;
    REQUIRE(d.alloc_shared(1 << 16, b, err));
    REQUIRE(d.begin_batch(batch, err));
    GdnView v;
    v.x = {&b, 0}, v.out = {&b, 1024}, v.state = {&b, 2048};
    check(!encode_gdn(d, batch, s, v, err) && err.field == "scratch", "GDN without scratch accepted");
    v.scratch = {&b, 4096}, v.state = {&b, 2056};
    check(!encode_gdn(d, batch, s, v, err) && err.field == "state", "misaligned GDN state accepted");
    v.state = {&b, 2048};
    check(!encode_gdn(d, batch, s, v, err) && err.field == "buffers", "GDN without weights accepted");
    std::cout << "PASS GDN refusals\n";
}

// Every GDN layer of the checkpoint on the host decode's layer inputs, its state kept on the device.
void gdn_checkpoint(Dispatcher &d, const ModelShape &s, ref::WeightSource &source, const struct Capture &cap, size_t positions, bool mock);

// ---- QSA


class QsaRig {
public:
    QsaRig(Dispatcher &d, const ModelShape &s, uint64_t context) : d_(d), s_(s), context_(context) {
        ComputeError err;
        REQUIRE(qsa_layout(s, context, lay_, err));
        REQUIRE(qsa_state_layout(s, context, keep_, err));
        qrow_ = size_t{s.heads} * s.head_dim, kvrow_ = size_t{s.kv_heads} * s.head_dim;
        slot_ = size_t{s.index_heads + 1} * s.index_dim;
        REQUIRE(d.alloc_shared(2 * qrow_ * s.hidden * 2, w_q_, err));
        REQUIRE(d.alloc_shared(kvrow_ * s.hidden * 2, w_k_, err));
        REQUIRE(d.alloc_shared(kvrow_ * s.hidden * 2, w_v_, err));
        REQUIRE(d.alloc_shared(s.hidden * qrow_ * 2, w_o_, err));
        REQUIRE(d.alloc_shared(slot_ * s.hidden * 2, w_iqk_, err));
        REQUIRE(d.alloc_shared(size_t{4} * 1024 * 2, w_small_, err));  // four norm weights of up to 1024 words
        REQUIRE(d.alloc_shared(size_t{s.hidden} * 2, x_, err));
        REQUIRE(d.alloc_shared(size_t{s.hidden} * 2, out_, err));
        REQUIRE(d.alloc_shared(keep_.total_bytes, state_, err));
        REQUIRE(d.alloc_shared(lay_.total_bytes, scratch_, err));
    }

    void load(const QsaTensors &t) {
        memcpy(w_q_.contents(), t.q, 2 * qrow_ * s_.hidden * 2);
        memcpy(w_k_.contents(), t.k, kvrow_ * s_.hidden * 2);
        memcpy(w_v_.contents(), t.v, kvrow_ * s_.hidden * 2);
        memcpy(w_o_.contents(), t.o, s_.hidden * qrow_ * 2);
        memcpy(w_iqk_.contents(), t.index_qk, slot_ * s_.hidden * 2);
        auto *small = static_cast<uint8_t *>(w_small_.contents());
        memcpy(small, t.q_norm, size_t{s_.head_dim} * 2);
        memcpy(small + 2048, t.k_norm, size_t{s_.head_dim} * 2);
        memcpy(small + 4096, t.index_q_norm, size_t{s_.index_dim} * 2);
        memcpy(small + 6144, t.index_k_norm, size_t{s_.index_dim} * 2);
        memset(state_.contents(), 0xa5, state_.bytes());  // nothing may depend on what a new sequence finds
    }

    // Random cache rows and pooled keys for the positions before `positions`, a multiple of 4.
    void fill(uint64_t positions, uint64_t seed) {
        const Words keys = random_words(positions * kvrow_, seed, 1.0f), values = random_words(positions * kvrow_, seed + 1, 1.0f);
        const Words pooled = random_words(positions / 4 * s_.index_dim, seed + 2, 1.0f);
        auto *state = static_cast<uint8_t *>(state_.contents());
        memcpy(state + keep_.keys, keys.data(), keys.size() * 2);
        memcpy(state + keep_.values, values.data(), values.size() * 2);
        memcpy(state + keep_.pooled, pooled.data(), pooled.size() * 2);
    }

    // Overwrites the raw key a ring slot holds with one word in every element.
    void set_raw_key(uint32_t slot, uint16_t word) {
        auto *raw = static_cast<uint16_t *>(state_.contents()) + keep_.ring / 2 + slot * slot_ + size_t{s_.index_heads} * s_.index_dim;
        std::fill_n(raw, s_.index_dim, word);
    }

    QsaState state(uint64_t positions) const {
        QsaState st;
        st.keys = words(state_, keep_.keys, positions * kvrow_), st.values = words(state_, keep_.values, positions * kvrow_);
        st.ring = words(state_, keep_.ring, 4 * slot_), st.pooled = words(state_, keep_.pooled, positions / 4 * s_.index_dim);
        return st;
    }

    QsaView view(uint64_t pos) const {
        QsaView v;
        v.weights.q = {&w_q_, 0}, v.weights.k = {&w_k_, 0}, v.weights.v = {&w_v_, 0}, v.weights.o = {&w_o_, 0};
        v.weights.index_qk = {&w_iqk_, 0}, v.weights.q_norm = {&w_small_, 0}, v.weights.k_norm = {&w_small_, 2048};
        v.weights.index_q_norm = {&w_small_, 4096}, v.weights.index_k_norm = {&w_small_, 6144};
        v.x = {&x_, 0}, v.state = {&state_, 0}, v.scratch = {&scratch_, 0}, v.out = {&out_, 0};
        v.position = pos, v.context = context_;
        return v;
    }

    // One position: one batch while every position is attended to, two once groups are selected.
    // Returns the GPU time in microseconds.
    double run(uint64_t pos, uint32_t &entries) {
        ComputeError err;
        CommandBatch batch;
        GemvTiming timing;
        const QsaView v = view(pos);
        double gpu = 0.0;
        REQUIRE(d_.begin_batch(batch, err));
        REQUIRE(encode_qsa_front(d_, batch, s_, v, err));
        const uint32_t front = 7 + ((pos + 1) % 4 == 0 ? 2 : 0) + (qsa_selects(s_, pos) ? 1 : 0);
        check(batch.dispatches() == front, "QSA front dispatch count");
        if (qsa_selects(s_, pos)) {
            REQUIRE(d_.commit(batch, err));
            REQUIRE(d_.wait(batch, timing, err));
            gpu += timing.gpu_seconds * 1e6;
            CommandBatch second;
            REQUIRE(qsa_write_blocks(s_, v, entries, err));
            REQUIRE(d_.begin_batch(second, err));
            REQUIRE(encode_qsa_attention(d_, second, s_, v, entries, err));
            REQUIRE(d_.commit(second, err));
            REQUIRE(d_.wait(second, timing, err));
        } else {
            REQUIRE(qsa_write_blocks(s_, v, entries, err));
            REQUIRE(encode_qsa_attention(d_, batch, s_, v, entries, err));
            check(batch.dispatches() == front + 2, "QSA dispatch count");
            REQUIRE(d_.commit(batch, err));
            REQUIRE(d_.wait(batch, timing, err));
        }
        return gpu + timing.gpu_seconds * 1e6;
    }

    QsaResult step(const uint16_t *x, uint64_t pos) {
        memcpy(x_.contents(), x, size_t{s_.hidden} * 2);
        // Stale values where this step must write.
        memset(static_cast<uint8_t *>(scratch_.contents()) + lay_.blocks, 0xff, size_t{lay_.max_entries} * kQsaBlockWords * 4);
        QsaResult r;
        run(pos, r.entries);
        r.qraw = words(scratch_, lay_.qraw, 2 * qrow_), r.kraw = words(scratch_, lay_.kraw, kvrow_);
        r.q = words(scratch_, lay_.q, qrow_), r.iq = words(scratch_, lay_.iq, size_t{s_.index_heads} * s_.index_dim);
        r.mean = words(scratch_, lay_.mean, s_.index_dim);
        r.rope = words(scratch_, lay_.rope, s_.rotary_dim);
        const Words group_row = words(scratch_, lay_.rope + lay_.rope_stride, s_.rotary_dim);
        r.rope.insert(r.rope.end(), group_row.begin(), group_row.end());
        r.inv_rms = floats(scratch_, lay_.inv_rms, s_.heads + s_.kv_heads + s_.index_heads + 1);
        r.scores = floats(scratch_, lay_.scores, (pos + 1) / 4);
        r.blocks.resize(size_t{r.entries} * kQsaBlockWords);
        memcpy(r.blocks.data(), static_cast<const uint8_t *>(scratch_.contents()) + lay_.blocks, r.blocks.size() * 4);
        r.o = words(scratch_, lay_.o, qrow_), r.out = words(out_, 0, s_.hidden);
        r.trace = floats(scratch_, lay_.trace, size_t{s_.heads} * r.entries * kQsaTraceValues);
        r.sig = floats(scratch_, lay_.sig, qrow_);
        r.closed = floats(scratch_, lay_.closed, qrow_ + s_.heads);
        r.after = state(pos + 1);
        return r;
    }

    // GPU time of a position with the device warm. A position writes the same rows every time
    // it runs, so it can repeat.
    void time(uint64_t pos, const std::string &label) {
        std::vector<double> gpu;
        uint32_t entries = 0;
        for (int i = -96; i < 200; ++i) {
            const double us = run(pos, entries);
            if (i >= 0) gpu.push_back(us);
        }
        std::sort(gpu.begin(), gpu.end());
        std::cout << "timing qsa " << label << " position " << pos << " entries " << entries << " gpu_us step " << gpu[100] << " p10 "
                  << gpu[20] << " p90 " << gpu[180] << "\n";
    }

private:
    Dispatcher &d_;
    ModelShape s_;
    uint64_t context_;
    QsaLayout lay_;
    QsaStateLayout keep_;
    size_t qrow_ = 0, kvrow_ = 0, slot_ = 0;
    DeviceBuffer w_q_, w_k_, w_v_, w_o_, w_iqk_, w_small_, x_, out_, state_, scratch_;
};


struct QsaWeightSet {
    Words q, k, v, o, index_qk, q_norm, k_norm, index_q_norm, index_k_norm;
    QsaTensors tensors() const {
        QsaTensors t;
        t.q = q.data(), t.k = k.data(), t.v = v.data(), t.o = o.data(), t.index_qk = index_qk.data();
        t.q_norm = q_norm.data(), t.k_norm = k_norm.data(), t.index_q_norm = index_q_norm.data(), t.index_k_norm = index_k_norm.data();
        return t;
    }
};

QsaWeightSet random_qsa(const ModelShape &s, uint64_t seed) {
    const size_t qrow = size_t{s.heads} * s.head_dim, kvrow = size_t{s.kv_heads} * s.head_dim;
    QsaWeightSet w;
    w.q = random_words(2 * qrow * s.hidden, seed + 1, 0.05f), w.k = random_words(kvrow * s.hidden, seed + 2, 0.05f);
    w.v = random_words(kvrow * s.hidden, seed + 3, 0.05f), w.o = random_words(s.hidden * qrow, seed + 4, 0.02f);
    w.index_qk = random_words(size_t{s.index_heads + 1} * s.index_dim * s.hidden, seed + 5, 0.05f);
    w.q_norm = random_words(s.head_dim, seed + 6, 0.5f), w.k_norm = random_words(s.head_dim, seed + 7, 0.5f);
    w.index_q_norm = random_words(s.index_dim, seed + 8, 0.5f), w.index_k_norm = random_words(s.index_dim, seed + 9, 0.5f);
    return w;
}

ModelShape qsa_shape(bool small) {
    ModelShape s = synthetic_shape(small ? 256 : 2048, 32);
    s.heads = small ? 4 : 16, s.kv_heads = 2, s.head_dim = small ? 32 : 256, s.rotary_dim = small ? 16 : 64;
    s.index_heads = small ? 2 : 4, s.index_dim = small ? 32 : 128, s.index_budget = small ? 8 : 2048, s.index_ratio = 4;
    s.rope_theta = 1e7f;
    return s;
}

Tally qsa_synthetic(Dispatcher &d, bool mock) {
    Tally total;
    uint64_t steps = 0, selecting = 0, closing = 0;
    const auto run = [&](QsaRig &rig, const ModelShape &s, const QsaTensors &w, uint64_t first, uint64_t end, uint64_t seed) {
        for (uint64_t pos = first; pos < end; ++pos) {
            const Words x = random_words(s.hidden, seed + pos, pos % 7 == 6 ? 0.02f : 1.0f);
            if (pos % 32 == 23) {
                // Raw keys whose sum depends on its order: 2^24 + 1 - 2^24, then this position's key.
                rig.set_raw_key(0, 0x4b80), rig.set_raw_key(1, 0x3f80), rig.set_raw_key(2, 0xcb80);
            }
            const QsaState before = rig.state(pos);
            const QsaResult r = rig.step(x.data(), pos);
            const Tally t = check_qsa_step(s, w, x.data(), pos, before, r);
            total.add(t);
            ++steps, selecting += qsa_selects(s, pos);
            closing += (r.blocks[r.blocks.size() - 4] | r.blocks[r.blocks.size() - 3] | r.blocks[r.blocks.size() - 2] | r.blocks.back()) == 0;
            if (t.unexplained) {
                total.print("qsa synthetic hidden " + std::to_string(s.hidden) + " position " + std::to_string(pos));
                throw std::runtime_error("unexplained difference in a synthetic QSA step");
            }
        }
    };
    {
        // A budget of two groups: selection from position 11 on, over three key blocks.
        const ModelShape s = qsa_shape(true);
        const QsaWeightSet w = random_qsa(s, 500);
        QsaRig rig(d, s, 512);
        rig.load(w.tensors());
        run(rig, s, w.tensors(), 0, mock ? 150 : 300, 7000);
    }
    {
        // The model's sizes: every position attended to, then a filled cache across the budget.
        const ModelShape s = qsa_shape(false);
        const QsaWeightSet w = random_qsa(s, 600);
        QsaRig rig(d, s, 4096);
        rig.load(w.tensors());
        run(rig, s, w.tensors(), 0, mock ? 5 : 24, 8000);
        rig.load(w.tensors());
        rig.fill(2048, 8100);
        run(rig, s, w.tensors(), 2048, mock ? 2053 : 2064, 8200);
        if (!mock) rig.time(2050, "synthetic, every position"), rig.time(2063, "synthetic, selected");
    }
    check(selecting > 0 && closing > 0, "the synthetic QSA steps reached no selection or no closing entry");
    std::cout << "qsa synthetic steps " << steps << " selecting " << selecting << " with a closing entry " << closing << "\n";
    return total;
}

// Run both encoders over the same resident K/V and score rows. Compare the
// compact list, FP32 traces, gated values, projection and untouched padding.
void qsa_parallel_cases(Dispatcher &d) {
    const ModelShape s = qsa_shape(false);
    check(!supports_parallel_qsa(d, qsa_shape(true)), "parallel QSA accepted a small shape");
    check(!parallel_qsa_position(255) && parallel_qsa_position(256) && parallel_qsa_position(32767) &&
          !parallel_qsa_position(32768), "parallel QSA position guard");
    if (d.device_caps().name != "Apple M5 Pro") return;
    check(supports_parallel_qsa(d, s), "unqualified parallel QSA on the measured profile");
    for (int bad = 0; bad < 9; ++bad) {
        ModelShape other = s;
        if (bad == 0) other.head_dim = 128;
        if (bad == 1) other.heads = 8;
        if (bad == 2) other.hidden = 4096;
        if (bad == 3) other.kv_heads = 4;
        if (bad == 4) other.index_budget = 4096;
        if (bad == 5) other.index_dim = 64;
        if (bad == 6) other.index_ratio = 8;
        if (bad == 7) other.index_heads = 8;
        if (bad == 8) other.rotary_dim = 32;
        check(!supports_parallel_qsa(d, other), "parallel QSA accepted an unmeasured shape");
    }
    ComputeError err;
    QsaLayout lay;
    REQUIRE(qsa_layout(s, 32769, lay, err));
    const uint64_t bytes = parallel_qsa_bytes(lay.max_entries);
    check(bytes == parallel_qsa_bytes(256), "workspace must stop growing at 256 blocks");
    DeviceBuffer workspace;
    REQUIRE(d.alloc_shared(bytes + 32, workspace, err));
    const DeviceSpan temp{&workspace, 16};
    QsaRig rig(d, s, 32769);
    rig.load(random_qsa(s, 2701).tensors());
    rig.fill(32768, 2702);
    const QsaView v = rig.view(32767);
    const auto reject = [&](const QsaView &view, const DeviceSpan &ws) {
        CommandBatch batch;
        REQUIRE(d.begin_batch(batch, err));
        check(!encode_parallel_qsa(d, batch, s, view, ws, err) && batch.dispatches() == 0,
              "invalid parallel QSA request reached a dispatch");
    };
    reject(v, {});
    reject(v, {&workspace, 1});
    reject(v, {&workspace, workspace.bytes() - 16});
    reject(v, v.scratch);
    reject(v, v.state);
    QsaView invalid = v;
    invalid.state.offset_bytes = v.state.buffer->bytes();
    reject(invalid, temp);
    reject(rig.view(255), temp);
    reject(rig.view(32768), temp);

    uint32_t cases = 0;
    auto *ws = static_cast<uint8_t *>(workspace.contents());
    const std::vector<uint8_t> fence(16, 0xd6);
    for (uint32_t pos : {256u, 383u, 384u, 1023u, 2047u, 2048u, 2050u, 2051u, 2052u, 2053u, 2054u,
                         2175u, 4095u, 4096u, 8191u, 16386u, 32643u, 32766u, 32767u}) {
        const QsaView view = rig.view(pos);
        auto *scratch = static_cast<uint8_t *>(view.scratch.buffer->contents());
        auto *out = static_cast<uint8_t *>(view.out.buffer->contents());
        const Words q = random_words(s.heads * s.head_dim, 7500 + pos, 1.0f);
        const Words raw = random_words(2 * q.size(), 7800 + pos, 1.0f);
        for (int mode = 0; mode < (qsa_selects(s, pos) ? 5 : 1); ++mode) {
            memset(scratch, 0x55, lay.total_bytes);
            memcpy(scratch + lay.q, q.data(), q.size() * 2);
            memcpy(scratch + lay.qraw, raw.data(), raw.size() * 2);
            auto *scores = reinterpret_cast<float *>(scratch + lay.scores);
            for (uint32_t j = 0; j < (pos + 1) / 4; ++j) {
                if (mode == 0) scores[j] = float((j * 7933u + pos) % 8563u);
                if (mode == 1) scores[j] = j % 2 ? -0.0f : 0.0f;  // ties, often an empty closing block
                if (mode == 2) scores[j] = float(j);                // no selected key in block zero
                if (mode == 3) scores[j] = float((j / 32) % 7);    // gaps and ties at the cutoff
                if (mode == 4) {
                    const uint32_t bits[] = {0x7f7fffffu, 0u, 1u, 2u, 0x80000001u, 0x80000000u, 0x007fffffu};
                    memcpy(scores + j, &bits[j % 7], 4);
                }
            }
            uint32_t entries = 0;
            REQUIRE(qsa_write_blocks(s, view, entries, err));
            GemvTiming timing;
            CommandBatch control;
            REQUIRE(d.begin_batch(control, err));
            REQUIRE(encode_qsa_attention(d, control, s, view, entries, err));
            REQUIRE(d.commit(control, err));
            REQUIRE(d.wait(control, timing, err));
            const std::vector<uint8_t> expected(scratch, scratch + lay.total_bytes);
            const std::vector<uint8_t> output(out, out + 2 * s.hidden);
            memset(scratch + lay.blocks, 0x55, lay.total_bytes - lay.blocks);
            memset(out, 0x33, 2 * s.hidden);
            memset(ws, 0xd6, bytes + 32);
            CommandBatch trial;
            REQUIRE(d.begin_batch(trial, err));
            REQUIRE(encode_parallel_qsa(d, trial, s, view, temp, err));
            check(trial.dispatches() == (qsa_selects(s, pos) ? 5u : 4u), "parallel QSA dispatch count");
            REQUIRE(d.commit(trial, err));
            REQUIRE(d.wait(trial, timing, err));
            check(memcmp(ws + 16, &entries, 4) == 0 && !memcmp(scratch, expected.data(), lay.total_bytes) &&
                  !memcmp(out, output.data(), output.size()), "parallel QSA differed at position " + std::to_string(pos) +
                  ", mode " + std::to_string(mode));
            check(!memcmp(ws, fence.data(), 16) && !memcmp(ws + 16 + bytes, fence.data(), 16), "parallel workspace overrun");
            ++cases;
        }
    }
    std::cout << "qsa parallel exact cases " << cases << " through position 32767\n";

    // The split and single-batch paths must both reject bad scores, even
    // in a block that would lose the top-k selection or in the last lane.
    for (uint32_t pos : {2051u, 32767u}) {
        const QsaView view = rig.view(pos);
        auto *scratch = static_cast<uint8_t *>(view.scratch.buffer->contents()) + view.scratch.offset_bytes;
        auto *scores = reinterpret_cast<float *>(scratch + lay.scores);
        const uint32_t groups = (pos + 1) / 4;
        for (uint32_t i : {0u, groups / 2, groups - 1}) {
            for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()}) {
                std::fill_n(scores, groups, 1.0f);
                scores[i] = bad;
                uint32_t entries = 0;
                check(!qsa_write_blocks(s, view, entries, err) && err.field == "scores", "bad host score accepted");
                memset(ws, 0xd6, bytes + 32);
                CommandBatch trial;
                GemvTiming timing;
                REQUIRE(d.begin_batch(trial, err));
                REQUIRE(encode_parallel_qsa(d, trial, s, view, temp, err));
                REQUIRE(d.commit(trial, err));
                REQUIRE(d.wait(trial, timing, err));
                memcpy(&entries, ws + 16, sizeof entries);
                check(!entries, "bad device score accepted");
                check(!memcmp(ws, fence.data(), 16) && !memcmp(ws + 16 + bytes, fence.data(), 16), "bad score workspace overrun");
            }
        }
    }
}

void qsa_units(Dispatcher &d) {
    ComputeError err;
    const ModelShape s = qsa_shape(true), big = qsa_shape(false);
    QsaLayout lay;
    QsaStateLayout keep;
    check(qsa_layout(s, 512, lay, err) && qsa_state_layout(s, 512, keep, err) && lay.max_entries == 4 && lay.total_bytes % 16 == 0, "QSA layout");
    check(!qsa_layout(s, 0, lay, err) && err.field == "context" && lay.total_bytes == 0, "empty context accepted");
    for (int bad = 0; bad < 4; ++bad) {
        ModelShape w = s;
        if (bad == 0) w.head_dim = 48;
        if (bad == 1) w.heads = 3;
        if (bad == 2) w.rotary_dim = 34;
        if (bad == 3) w.index_ratio = 8;
        check(!qsa_state_layout(w, 512, keep, err) && err.field == "shape", "bad QSA shape accepted");
    }
    // The rotary rows and the selection against the reference's, with equal scores.
    for (const ModelShape &m : {s, big}) {
        for (uint64_t pos : {uint64_t{0}, uint64_t{1}, uint64_t{5}, uint64_t{2051}, uint64_t{65535}, uint64_t{1} << 24}) {
            Words mine(m.rotary_dim), want(m.rotary_dim);
            qsa_rope_row(m, pos, mine.data());
            ref::rope_row(m, static_cast<int64_t>(pos), want.data());
            check(mine == want, "rotary row at " + std::to_string(pos));
        }
    }
    uint64_t seed = 40;
    for (uint64_t pos = 0; pos < 200; ++pos) {
        const size_t groups = (pos + 1) / 4;
        Floats scores(groups);
        const Words noise = random_words(groups + 1, ++seed, 1.0f);
        for (size_t g = 0; g < groups; ++g) scores[g] = static_cast<float>(noise[g] % 5);  // many equal scores
        std::vector<int32_t> tokens;
        std::vector<uint8_t> selected, want(pos + 1, 0);
        ref::idx_select(s, scores.data(), static_cast<int64_t>(pos), tokens);
        for (int32_t token : tokens) want[token] = 1;
        qsa_select(s, pos, scores.data(), selected);
        check(selected == want && qsa_selects(s, pos) == (groups > 2), "selection at " + std::to_string(pos));
    }
    DeviceBuffer b;
    CommandBatch batch;
    REQUIRE(d.alloc_shared(1 << 20, b, err));
    REQUIRE(d.begin_batch(batch, err));
    QsaView v;
    v.x = {&b, 0}, v.out = {&b, 1024}, v.state = {&b, 4096}, v.context = 8, v.position = 8;
    uint32_t entries = 0;
    check(!encode_qsa_front(d, batch, s, v, err) && err.field == "context", "position past the context accepted");
    v.position = 3;
    check(!encode_qsa_front(d, batch, s, v, err) && err.field == "scratch", "QSA without scratch accepted");
    check(!qsa_write_blocks(s, v, entries, err) && err.field == "scratch", "block list without scratch accepted");
    v.scratch = {&b, (1 << 20) - 64};
    check(!encode_qsa_front(d, batch, s, v, err) && err.field == "scratch", "short QSA scratch accepted");
    v.scratch = {&b, 1 << 19};
    check(!encode_qsa_attention(d, batch, s, v, 0, err) && err.field == "blocks", "empty block list accepted");
    check(!encode_qsa_attention(d, batch, s, v, 2, err) && err.field == "blocks", "block list past the context accepted");
    check(!encode_qsa_front(d, batch, s, v, err) && err.field == "buffers", "QSA without weights accepted");
    // Regression: non-finite indexer scores are refused by qsa_write_blocks, and qsa_select orders
    // finite scores ahead of NaN without violating strict weak ordering.
    {
        QsaLayout slay;
        REQUIRE(qsa_layout(s, 16, slay, err));
        QsaView sv = v;
        sv.context = 16, sv.position = 11, sv.scratch = {&b, 1 << 19};
        float bad_scores[3] = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 2.0f};
        memcpy(static_cast<uint8_t *>(b.contents()) + sv.scratch.offset_bytes + slay.scores, bad_scores, sizeof bad_scores);
        check(!qsa_write_blocks(s, sv, entries, err) && err.field == "scores", "NaN indexer score accepted");
        bad_scores[0] = std::numeric_limits<float>::infinity();
        memcpy(static_cast<uint8_t *>(b.contents()) + sv.scratch.offset_bytes + slay.scores, bad_scores, sizeof bad_scores);
        check(!qsa_write_blocks(s, sv, entries, err) && err.field == "scores", "Inf indexer score accepted");
        bad_scores[0] = std::numeric_limits<float>::quiet_NaN();
        std::vector<uint8_t> selected;
        qsa_select(s, 11, bad_scores, selected);
        check(selected == std::vector<uint8_t>({0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1}), "qsa_select NaN ordering");
    }
    std::cout << "PASS QSA layout, rotary rows, selection and refusals\n";
}

void qsa_checkpoint(Dispatcher &d, const ModelShape &s, ref::WeightSource &source, const struct Capture &cap, size_t positions, bool mock);

// ---- N-gram (PLE) update


class PleRig {
public:
    PleRig(Dispatcher &d, const ModelShape &s) : d_(d), s_(s) {
        ComputeError err;
        REQUIRE(ple_layout(s, lay_, err));
        all_ = size_t{s.streams} * s.hidden;
        REQUIRE(d.alloc_shared(all_ * s.hidden * 2, w_key_, err));
        REQUIRE(d.alloc_shared(size_t{s.hidden} * s.hidden * 2, w_value_, err));
        for (DeviceBuffer *b : {&norm_key_, &norm_query_, &norm_conv_, &x_, &out_}) REQUIRE(d.alloc_shared(all_ * 2, *b, err));
        REQUIRE(d.alloc_shared(all_ * 4 * 2, w_conv_, err));
        REQUIRE(d.alloc_shared(size_t{s.hidden} * 2, rows_, err));
        REQUIRE(d.alloc_shared(ple_ring_bytes(s), ring_, err));
        REQUIRE(d.alloc_shared(lay_.total_bytes, scratch_, err));
    }

    // Loads the weights and starts a sequence.
    void load(const PleTensors &t) {
        memcpy(w_key_.contents(), t.key, all_ * s_.hidden * 2);
        memcpy(w_value_.contents(), t.value, size_t{s_.hidden} * s_.hidden * 2);
        memcpy(norm_key_.contents(), t.norm_key, all_ * 2);
        memcpy(norm_query_.contents(), t.norm_query, all_ * 2);
        memcpy(norm_conv_.contents(), t.norm_conv, all_ * 2);
        memcpy(w_conv_.contents(), t.conv, all_ * 4 * 2);
        memset(ring_.contents(), 0, ring_.bytes());
    }

    Words ring() const { return words(ring_, 0, kPleRingRows * all_); }

    PleResult step(const uint16_t *x, const uint16_t *rows, uint64_t pos) {
        ComputeError err;
        CommandBatch batch;
        GemvTiming timing;
        memcpy(x_.contents(), x, all_ * 2);
        memcpy(rows_.contents(), rows, size_t{s_.hidden} * 2);
        PleView v;
        v.weights.key = {&w_key_, 0}, v.weights.value = {&w_value_, 0}, v.weights.norm_key = {&norm_key_, 0};
        v.weights.norm_query = {&norm_query_, 0}, v.weights.norm_conv = {&norm_conv_, 0}, v.weights.conv = {&w_conv_, 0};
        v.x = {&x_, 0}, v.rows = {&rows_, 0}, v.ring = {&ring_, 0}, v.scratch = {&scratch_, 0}, v.out = {&out_, 0}, v.position = pos;
        REQUIRE(d_.begin_batch(batch, err));
        REQUIRE(encode_ple(d_, batch, s_, v, err));
        check(batch.dispatches() == 4, "PLE dispatch count");
        REQUIRE(d_.commit(batch, err));
        REQUIRE(d_.wait(batch, timing, err));
        PleResult r;
        r.key = words(scratch_, lay_.key, all_), r.value = words(scratch_, lay_.value, s_.hidden);
        r.gated = words(scratch_, lay_.gated, all_), r.out = words(out_, 0, all_), r.ring = ring();
        r.trace = floats(scratch_, lay_.trace, size_t{s_.streams} * kPleTraceValues);
        r.conv = floats(scratch_, lay_.conv, all_), r.silu = floats(scratch_, lay_.silu, all_);
        return r;
    }

private:
    Dispatcher &d_;
    ModelShape s_;
    PleLayout lay_;
    size_t all_ = 0;
    DeviceBuffer w_key_, w_value_, norm_key_, norm_query_, norm_conv_, w_conv_, x_, rows_, out_, ring_, scratch_;
};


Tally ple_synthetic(Dispatcher &d, bool mock) {
    Tally total;
    for (uint32_t hidden : {2048u, 256u}) {
        const ModelShape s = synthetic_shape(hidden, 32);
        const size_t all = size_t{s.streams} * s.hidden;
        uint64_t seed = 12000 + hidden;
        const Words key = random_words(all * s.hidden, ++seed, 0.05f), value = random_words(size_t{s.hidden} * s.hidden, ++seed, 0.05f);
        const Words norm_key = random_words(all, ++seed, 0.5f), norm_query = random_words(all, ++seed, 0.5f);
        const Words norm_conv = random_words(all, ++seed, 0.5f), conv = random_words(all * 4, ++seed, 0.6f);
        PleTensors w;
        w.key = key.data(), w.value = value.data(), w.norm_key = norm_key.data(), w.norm_query = norm_query.data();
        w.norm_conv = norm_conv.data(), w.conv = conv.data();
        PleRig rig(d, s);
        rig.load(w);
        for (uint64_t pos = 0; pos < (mock ? 13u : 32u); ++pos) {
            // Position 5 has rows of zeros: the dot product is zero and the gate one half.
            const Words x = random_words(all, ++seed, 2.0f), rows = pos == 5 ? Words(s.hidden, 0) : random_words(s.hidden, ++seed, 1.0f);
            const Words ring = rig.ring();
            const Tally t = check_ple_step(s, w, x.data(), rows.data(), pos, ring, rig.step(x.data(), rows.data(), pos));
            total.add(t);
            if (t.unexplained) {
                total.print("ple synthetic hidden " + std::to_string(hidden) + " position " + std::to_string(pos));
                throw std::runtime_error("unexplained difference in a synthetic n-gram update");
            }
        }
    }
    ComputeError err;
    const ModelShape s = synthetic_shape(256, 32);
    PleLayout lay;
    check(ple_layout(s, lay, err) && lay.total_bytes % 16 == 0 && ple_ring_bytes(s) == 10 * 1024 * 2, "PLE layout");
    DeviceBuffer b;
    CommandBatch batch;
    REQUIRE(d.alloc_shared(1 << 20, b, err));
    REQUIRE(d.begin_batch(batch, err));
    PleView v;
    v.x = {&b, 0}, v.rows = {&b, 4096}, v.out = {&b, 8192}, v.ring = {&b, 1 << 16};
    check(!encode_ple(d, batch, s, v, err) && err.field == "scratch", "PLE without scratch accepted");
    v.scratch = {&b, 1 << 18}, v.ring = {};
    check(!encode_ple(d, batch, s, v, err) && err.field == "ring", "PLE without a ring accepted");
    v.ring = {&b, 1 << 16};
    check(!encode_ple(d, batch, s, v, err) && err.field == "buffers", "PLE without weights accepted");
    return total;
}

void ple_checkpoint(Dispatcher &d, const ModelShape &s, ref::WeightSource &source, const struct Capture &cap, size_t positions);

// ---- The checkpoint's sites on the host decode's vectors

struct Capture : ref::StageSink {
    std::map<std::tuple<int64_t, int, std::string>, Words> stages;
    void stage(int64_t pos, int layer, const char *name, ref::StageType type, const void *data, size_t count) override {
        static const char *const keep[] = {"embed", "ple_stream", "stream", "attn_stream", "attn_out", "moe_out"};
        const std::string n = name;
        const bool site = n.rfind("attn_", 0) == 0 || n.rfind("mlp_", 0) == 0 || n.rfind("final_", 0) == 0 || n.rfind("gdn_", 0) == 0 || n.rfind("qsa_", 0) == 0 || n.rfind("ple_", 0) == 0;
        if (type != ref::StageType::kBf16) return;
        if (!site && std::find_if(std::begin(keep), std::end(keep), [&](const char *k) { return n == k; }) == std::end(keep)) return;
        const auto *w = static_cast<const uint16_t *>(data);
        stages[{pos, layer, n}] = Words(w, w + count);
    }
    const Words &get(int64_t pos, int layer, const std::string &name) const {
        const auto it = stages.find({pos, layer, name});
        check(it != stages.end(), "the host decode recorded no " + name + " at layer " + std::to_string(layer));
        return it->second;
    }
};

struct Identity {
    std::map<std::string, std::pair<uint64_t, uint64_t>> by_stage;  // identical vectors, vectors
    void add(const std::string &stage, const Words &device, const Words &host) {
        auto &c = by_stage[stage];
        c.first += device == host, ++c.second;
    }
};

// GPU time of the write-back and the next norm as two dispatches and as the fused one, on the
// loaded site: `chain` copies of each in a batch, the two batches alternating.
void time_fusion(const Rig &rig, const std::string &label) {
    const Dispatcher &d = rig.dispatcher();
    ComputeError err;
    constexpr int chain = 32, warm = 64, runs = 200;
    std::vector<double> separate, fused;
    for (int i = -warm; i < runs; ++i) {
        for (int which = 0; which < 2; ++which) {
            const bool fuse = (which ^ (i & 1)) != 0;
            CommandBatch batch;
            GemvTiming timing;
            REQUIRE(d.begin_batch(batch, err));
            for (int c = 0; c < chain; ++c) REQUIRE(fuse ? rig.encode_fused(batch, err) : rig.encode_separate(batch, err));
            REQUIRE(d.commit(batch, err));
            REQUIRE(d.wait(batch, timing, err));
            if (i >= 0) (fuse ? fused : separate).push_back(timing.gpu_seconds * 1e6 / chain);
        }
    }
    std::vector<double> site;
    for (int i = -warm; i < runs; ++i) {
        CommandBatch batch;
        GemvTiming timing;
        REQUIRE(d.begin_batch(batch, err));
        for (int c = 0; c < 8; ++c) REQUIRE(rig.encode_norm(batch, err) && rig.encode_mix(batch, err));
        REQUIRE(d.commit(batch, err));
        REQUIRE(d.wait(batch, timing, err));
        if (i >= 0) site.push_back(timing.gpu_seconds * 1e6 / 8);
    }
    std::cout << "timing " << label << " gpu_us write_back_norm separate " << median(separate) << " fused " << median(fused)
              << " norm_and_mix " << median(site) << "\n";
}

void gdn_checkpoint(Dispatcher &d, const ModelShape &s, ref::WeightSource &source, const Capture &cap, size_t positions, bool mock) {
    std::string why;
    const size_t ch = gdn_channels(s), vh = s.value_heads, v = vh * s.linear_dim;
    const auto tensor = [&](const std::string &name, size_t count) {
        const uint16_t *w = source.words(name, count, why);
        check(w != nullptr, why);
        return w;
    };
    GdnRig rig(d, s);
    Tally total;
    Identity same;
    uint64_t steps = 0;
    int timed = 0;
    for (int il = 0; il < static_cast<int>(s.qsa.size()); ++il) {
        if (s.qsa[il]) continue;
        const std::string p = "model.language_model.layers." + std::to_string(il) + ".linear_attn.";
        GdnTensors w;
        w.qkv = tensor(p + "in_proj_qkv.weight", ch * s.hidden), w.z = tensor(p + "in_proj_z.weight", v * s.hidden);
        w.a = tensor(p + "in_proj_a.weight", vh * s.hidden), w.b = tensor(p + "in_proj_b.weight", vh * s.hidden);
        w.out = tensor(p + "out_proj.weight", s.hidden * v), w.conv = tensor(p + "conv1d.weight", ch * 4);
        w.a_log = tensor(p + "A_log", vh), w.dt_bias = tensor(p + "dt_bias", vh), w.norm = tensor(p + "norm.weight", s.linear_dim);
        rig.load(w);
        for (size_t pos = 0; pos < positions; ++pos) {
            const int64_t at = static_cast<int64_t>(pos);
            const Words &x = cap.get(at, il, "attn_x");
            const Words history = rig.history();
            const Floats state = rig.state();
            const GdnResult r = rig.step(x.data(), pos);
            const Tally t = check_gdn_step(s, w, x.data(), pos, history, state, r);
            total.add(t);
            ++steps;
            if (t.unexplained) {
                total.print("gdn checkpoint");
                throw std::runtime_error("unexplained difference at position " + std::to_string(pos) + " GDN layer " + std::to_string(il));
            }
            same.add("gdn_qkv", r.qkv, cap.get(at, il, "gdn_qkv"));
            same.add("gdn_conv", r.conv, cap.get(at, il, "gdn_conv"));
            same.add("gdn_o", r.o, cap.get(at, il, "gdn_o"));
            same.add("gdn_gated", r.gated, cap.get(at, il, "gdn_gated"));
            same.add("attn_out", r.out, cap.get(at, il, "attn_out"));
        }
        if (!mock && (timed++ == 0 || il + 2 >= static_cast<int>(s.qsa.size()))) rig.time(positions, "layer " + std::to_string(il));
    }
    total.print("gdn checkpoint positions " + std::to_string(positions) + " steps " + std::to_string(steps));
    for (const auto &item : same.by_stage) {
        std::cout << "identical to the host decode: " << item.first << " " << item.second.first << " of " << item.second.second << "\n";
    }
    std::cout << "timing gdn checked steps (cold) gpu_us median " << median(rig.gpu_us_) << " of " << rig.gpu_us_.size() << "\n";
    std::cout << "PASS checkpoint GDN layers\n";
}

void qsa_checkpoint(Dispatcher &d, const ModelShape &s, ref::WeightSource &source, const Capture &cap, size_t positions, bool mock) {
    std::string why;
    const size_t qrow = size_t{s.heads} * s.head_dim, kvrow = size_t{s.kv_heads} * s.head_dim;
    const auto tensor = [&](const std::string &name, size_t count) {
        const uint16_t *w = source.words(name, count, why);
        check(w != nullptr, why);
        return w;
    };
    // Room for the selected form: a cache filled up to the budget, then eight positions.
    const uint64_t filled = s.index_budget;
    QsaRig rig(d, s, std::max<uint64_t>(positions, filled + 64));
    Tally total;
    Identity same;
    uint64_t steps = 0, selecting = 0;
    int timed = 0;
    for (int il = 0; il < static_cast<int>(s.qsa.size()); ++il) {
        if (!s.qsa[il]) continue;
        const std::string p = "model.language_model.layers." + std::to_string(il) + ".self_attn.";
        QsaTensors w;
        w.q = tensor(p + "q_proj.weight", 2 * qrow * s.hidden), w.k = tensor(p + "k_proj.weight", kvrow * s.hidden);
        w.v = tensor(p + "v_proj.weight", kvrow * s.hidden), w.o = tensor(p + "o_proj.weight", s.hidden * qrow);
        w.index_qk = tensor(p + "indexer.index_qk_proj.weight", size_t{s.index_heads + 1} * s.index_dim * s.hidden);
        w.q_norm = tensor(p + "q_norm.weight", s.head_dim), w.k_norm = tensor(p + "k_norm.weight", s.head_dim);
        w.index_q_norm = tensor(p + "indexer.q_layernorm.weight", s.index_dim);
        w.index_k_norm = tensor(p + "indexer.k_layernorm.weight", s.index_dim);
        rig.load(w);
        for (size_t pos = 0; pos < positions; ++pos) {
            const int64_t at = static_cast<int64_t>(pos);
            const Words &x = cap.get(at, il, "attn_x");
            const QsaState before = rig.state(pos);
            const QsaResult r = rig.step(x.data(), pos);
            const Tally t = check_qsa_step(s, w, x.data(), pos, before, r);
            total.add(t);
            ++steps;
            if (t.unexplained) {
                total.print("qsa checkpoint");
                throw std::runtime_error("unexplained difference at position " + std::to_string(pos) + " QSA layer " + std::to_string(il));
            }
            same.add("qsa_q", r.q, cap.get(at, il, "qsa_q"));
            same.add("qsa_k", Words(r.after.keys.begin() + pos * kvrow, r.after.keys.end()), cap.get(at, il, "qsa_k"));
            same.add("qsa_iq", r.iq, cap.get(at, il, "qsa_iq"));
            same.add("qsa_o", r.o, cap.get(at, il, "qsa_o"));
            same.add("attn_out", r.out, cap.get(at, il, "attn_out"));
        }
        if (!mock && timed == 0) rig.time(positions - 1, "layer " + std::to_string(il));
        // The selected form on this layer's weights: random cache rows and pooled keys up to the
        // budget, then the first positions' inputs again.
        rig.load(w);
        rig.fill(filled, 3000 + static_cast<uint64_t>(il));
        for (uint64_t pos = filled; pos < filled + 8; ++pos) {
            const Words &x = cap.get(static_cast<int64_t>((pos - filled) % positions), il, "attn_x");
            const QsaState before = rig.state(pos);
            const Tally t = check_qsa_step(s, w, x.data(), pos, before, rig.step(x.data(), pos));
            total.add(t);
            ++steps, selecting += qsa_selects(s, pos);
            if (t.unexplained) {
                total.print("qsa checkpoint, selected form");
                throw std::runtime_error("unexplained difference at position " + std::to_string(pos) + " QSA layer " + std::to_string(il));
            }
        }
        if (!mock && timed++ == 0) rig.time(filled + 7, "layer " + std::to_string(il) + ", selected");
    }
    check(selecting > 0, "no checkpoint QSA step selected groups");
    total.print("qsa checkpoint positions " + std::to_string(positions) + " steps " + std::to_string(steps) + " selecting " +
                std::to_string(selecting));
    for (const auto &item : same.by_stage) {
        std::cout << "identical to the host decode: " << item.first << " " << item.second.first << " of " << item.second.second << "\n";
    }
    std::cout << "PASS checkpoint QSA layers\n";
}

void ple_checkpoint(Dispatcher &d, const ModelShape &s, ref::WeightSource &source, const Capture &cap, size_t positions) {
    std::string why;
    const size_t all = size_t{s.streams} * s.hidden;
    const int il = static_cast<int>(s.ple_layer);
    const auto tensor = [&](const std::string &name, size_t count) {
        const uint16_t *w = source.words(name, count, why);
        check(w != nullptr, why);
        return w;
    };
    const std::string p = "model.language_model.layers." + std::to_string(il) + ".ple.";
    PleTensors w;
    w.key = tensor(p + "key_proj.weight", all * s.hidden), w.value = tensor(p + "value_proj.weight", size_t{s.hidden} * s.hidden);
    w.norm_key = tensor(p + "norm_key.weight", all), w.norm_query = tensor(p + "norm_query.weight", all);
    w.norm_conv = tensor(p + "norm_conv.weight", all), w.conv = tensor(p + "conv1d.weight", all * 4);
    PleRig rig(d, s);
    rig.load(w);
    Tally total;
    Identity same;
    for (size_t pos = 0; pos < positions; ++pos) {
        const int64_t at = static_cast<int64_t>(pos);
        const Words &x = cap.get(at, il - 1, "stream"), &rows = cap.get(at, il, "ple_e");
        const Words ring = rig.ring();
        const PleResult r = rig.step(x.data(), rows.data(), pos);
        const Tally t = check_ple_step(s, w, x.data(), rows.data(), pos, ring, r);
        total.add(t);
        if (t.unexplained) {
            total.print("ple checkpoint");
            throw std::runtime_error("unexplained difference in the n-gram update at position " + std::to_string(pos));
        }
        same.add("ple_key", r.key, cap.get(at, il, "ple_key"));
        same.add("ple_value", r.value, cap.get(at, il, "ple_value"));
        same.add("ple_stream", r.out, cap.get(at, il, "ple_stream"));
    }
    total.print("ple checkpoint positions " + std::to_string(positions));
    for (const auto &item : same.by_stage) {
        std::cout << "identical to the host decode: " << item.first << " " << item.second.first << " of " << item.second.second << "\n";
    }
    std::cout << "PASS checkpoint n-gram layer\n";
}

void checkpoint(Dispatcher &d, const std::string &dir, const std::string &ids_path, size_t positions, bool any_shape, bool mock) {
    std::string why;
    ComputeError err;
    CkptMeta meta;
    check(meta.open(dir, why), "config: " + why);
    ModelShape s;
    REQUIRE(any_shape ? config_shape(meta, s, err) : model_shape(meta, s, err));
    if (any_shape) {
        // A small model's n-gram table has its own row count, as stbl/metal/tests/decode/host_decode.cpp reads it.
        StDir files;
        check(files.open(dir, why), why);
        const StTensor *t = files.tensor("model.language_model.layers." + std::to_string(s.ple_layer) +
                                         ".ple.ple_embedding.ngram_embedding.shard_0.weight");
        check(t && t->dims.size() == 2, "unexpected n-gram shard");
        s.ngram_rows = static_cast<uint32_t>(t->dims[1]);
    }
    auto source = ref::open_checkpoint(dir, why);
    check(source != nullptr, why);
    std::vector<int64_t> ids;
    {
        std::ifstream in(ids_path);
        for (int64_t id; in >> id;) ids.push_back(id);
    }
    check(ids.size() >= positions && positions > 0, "not enough token IDs in " + ids_path);

    ref::HostDecoder host;
    Capture cap;
    check(host.open(s, *source, 0, why), why);
    for (size_t pos = 0; pos < positions; ++pos) {
        ref::StepResult step;
        check(host.step(ids[pos], step, &cap, why), why);
    }

    const size_t all = size_t{s.streams} * s.hidden;
    const int layers = static_cast<int>(s.qsa.size());
    const auto tensor = [&](const std::string &name, size_t count) {
        const uint16_t *w = source->words(name, count, why);
        check(w != nullptr, why);
        return w;
    };
    const auto site_weights = [&](const std::string &prefix, bool inject, Site &site) {
        site.norm_w = tensor(prefix + "hc_norm.weight", all);
        site.down_w = tensor(prefix + "input_mix_weight_down.weight", s.lowrank * all);
        site.up_w = tensor(prefix + "input_mix_weight_up.weight", all * s.lowrank);
        site.inject_w = inject ? tensor(prefix + "block_inject_weight.weight", s.streams * all) : nullptr;
    };
    const std::string root = "model.language_model.";
    const auto layer_prefix = [&](int il, const char *site) { return root + "layers." + std::to_string(il) + "." + site + "_hyper_connection."; };
    const auto next_norm = [&](int il) {
        return tensor(il + 1 == layers ? root + "hyper_connection_mixer.hc_norm.weight" : layer_prefix(il + 1, "attn") + "hc_norm.weight", all);
    };

    Rig rig(d, s);
    Tally total;
    Identity same;
    uint64_t sites = 0;
    const auto run = [&](const Site &site, int64_t pos, int layer, const std::string &name, const char *out_stage) {
        rig.load(site);
        const SiteResult r = rig.run();
        const Tally t = check_site(s, site, r);
        total.add(t);
        ++sites;
        if (t.unexplained) {
            total.print("checkpoint");
            throw std::runtime_error("unexplained difference at position " + std::to_string(pos) + " layer " +
                                     std::to_string(layer) + " site " + name);
        }
        same.add("norm", r.n, cap.get(pos, layer, name + "_norm"));
        same.add("down", r.down, cap.get(pos, layer, name + "_down"));
        same.add("act", r.act, cap.get(pos, layer, name + "_act"));
        same.add("gate", r.gate, cap.get(pos, layer, name + "_gate"));
        same.add("x", r.x, cap.get(pos, layer, name + "_x"));
        if (site.inject_w) same.add("inject", r.inject, cap.get(pos, layer, name + "_inject"));
        if (site.inject_w) same.add("inj", r.inj, cap.get(pos, layer, name + "_inj"));
        if (out_stage) same.add("write-back", r.out, cap.get(pos, layer, out_stage));
    };
    for (int il = 0; il < layers; ++il) {
        const bool ple = static_cast<uint32_t>(il) == s.ple_layer;
        Site attn, mlp;
        site_weights(layer_prefix(il, "attn"), true, attn);
        site_weights(layer_prefix(il, "mlp"), true, mlp);
        attn.order = il == 0 || ple ? ref::NormOrder::kColumns : ref::NormOrder::kPacks;
        attn.next_norm_w = mlp.norm_w;
        mlp.order = ref::NormOrder::kPacks;
        mlp.next_norm_w = next_norm(il);
        for (size_t pos = 0; pos < positions; ++pos) {
            const int64_t p = static_cast<int64_t>(pos);
            attn.h = (il == 0 ? cap.get(p, -1, "embed") : ple ? cap.get(p, il, "ple_stream") : cap.get(p, il - 1, "stream")).data();
            attn.o = cap.get(p, il, "attn_out").data();
            run(attn, p, il, "attn", "attn_stream");
            mlp.h = cap.get(p, il, "attn_stream").data();
            mlp.o = cap.get(p, il, "moe_out").data();
            run(mlp, p, il, "mlp", "stream");
            if (!mock && pos == 0 && (il == 0 || il == layers / 2 || il + 1 == layers)) time_fusion(rig, "layer " + std::to_string(il));
        }
    }
    Site mixer;
    site_weights(root + "hyper_connection_mixer.", false, mixer);
    mixer.order = ref::NormOrder::kPacks;
    for (size_t pos = 0; pos < positions; ++pos) {
        mixer.h = cap.get(static_cast<int64_t>(pos), layers - 1, "stream").data();
        run(mixer, static_cast<int64_t>(pos), layers, "final", nullptr);
    }
    total.print("checkpoint positions " + std::to_string(positions) + " sites " + std::to_string(sites));
    for (const auto &item : same.by_stage) {
        std::cout << "identical to the host decode: " << item.first << " " << item.second.first << " of " << item.second.second << "\n";
    }
    check(sites == positions * (2 * static_cast<size_t>(layers) + 1), "site count");
    std::cout << "PASS checkpoint sites\n";
    gdn_checkpoint(d, s, *source, cap, positions, mock);
    qsa_checkpoint(d, s, *source, cap, positions, mock);
    ple_checkpoint(d, s, *source, cap, positions);
}

}  // namespace

int main(int argc, char **argv) try {
    stbl::metal::BenchmarkLock benchmark_lock;
    if (!benchmark_lock.acquire(stbl::metal::BenchmarkLock::Use::Checkpoint)) return 75;
    check(argc >= 4, "expected kernels.metal, kernels_dense.metal and kernels_qwen4.metal");
    bool mock = false, any_shape = false;
    std::string ckpt, ids;
    size_t positions = 8;
    uint32_t columns = 0;
    std::string column_library, qwen4_columns;
    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&] {
            check(i + 1 < argc, arg + " needs a value");
            return std::string(argv[++i]);
        };
        if (arg == "--mock") mock = true;
        else if (arg == "--any-shape") any_shape = true;
        else if (arg == "--ckpt") ckpt = value();
        else if (arg == "--ids") ids = value();
        else if (arg == "--positions") positions = std::stoul(value());
        else if (arg == "--column-library") column_library = value();
        else if (arg == "--qwen4-columns") qwen4_columns = value();
        else if (arg == "--columns") {
            const auto n = value();
            check(!n.empty() && n.size() <= 2 && n.find_first_not_of("0123456789") == std::string::npos, "--columns takes 1..16");
            columns = static_cast<uint32_t>(std::stoul(n));
            check(columns >= 1 && columns <= kWideWidth, "--columns takes 1..16");
        }
        else throw std::runtime_error("unknown argument " + arg);
    }
    ComputeError err;
    std::unique_ptr<Dispatcher> d;
    REQUIRE(Dispatcher::create(argv[1], "", d, err));
    const std::string pin = d->compiler_settings().kernel_sha256;
    if (!mock) {
        check(!supports_parallel_qsa(*d, qsa_shape(false)), "parallel QSA enabled before loading the model library");
        projection_cases(*d, false);
    }
    REQUIRE(load_decode_libraries(*d, argv[2], argv[3], err));
    if (!mock) {
        check(d->library_sha256(kDenseLibrary) == kDensePairsSha256, "recheck the optimized dense library hash");
        projection_cases(*d, true);
    }
    check(d->compiler_settings().kernel_sha256 == pin, "loading the libraries changed the pinned hash");
    check(!load_decode_libraries(*d, argv[2], argv[3], err) && err.field == "library", "libraries loaded twice");
    REQUIRE(check_contraction(*d, err));
    std::cout << "libraries dense " << d->library_sha256(kDenseLibrary) << " qwen4 " << d->library_sha256(kQwen4Library) << "\n";

    if (columns) {
        if (qwen4_columns.empty()) {
            const std::string single = argv[3];
            qwen4_columns = single.substr(0, single.find_last_of('/') + 1) + "kernels_qwen4_columns.metal";
        }
        REQUIRE(load_column_libraries(*d, column_library, qwen4_columns, err));
        check(d->compiler_settings().kernel_sha256 == pin, "loading the column libraries changed the pinned hash");
        std::cout << "libraries columns " << d->library_sha256(kColumnsLibrary)
                  << " qwen4_columns " << d->library_sha256(kQwen4ColumnsLibrary) << "\n";
        column_cases(*d, columns, ckpt, any_shape, mock);
    }
    rows_cases(*d);
    refusals(*d);
    const Tally t = synthetic(*d, mock);
    t.print("synthetic");
    std::cout << "PASS synthetic sites\n";
    gdn_refusals(*d);
    gdn_synthetic(*d, mock).print("gdn synthetic");
    std::cout << "PASS synthetic GDN steps\n";
    qsa_units(*d);
    if (!mock) qsa_parallel_cases(*d);
    qsa_synthetic(*d, mock).print("qsa synthetic");
    std::cout << "PASS synthetic QSA steps\n";
    ple_synthetic(*d, mock).print("ple synthetic");
    std::cout << "PASS synthetic n-gram updates\n";
    if (!ckpt.empty() && (!columns || !ids.empty())) checkpoint(*d, ckpt, ids, positions, any_shape, mock);
    std::cout << (mock ? "PASS CPU mock\n" : "PASS Metal dense\n");
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << "\n";
    return 1;
}
