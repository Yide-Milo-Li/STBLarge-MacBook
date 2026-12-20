// The gated residual on the device against the ordered host reference, under the rules of
// docs/metal/numerical-contract.md.
//
//   test_dense KERNELS DENSE QWEN4 [--mock] [--ckpt DIR --ids FILE [--positions N] [--any-shape]]
//
// KERNELS, DENSE and QWEN4 are kernels.metal, kernels_dense.metal and kernels_qwen4.metal.
// Without --ckpt only the synthetic cases run. With it the host decode runs N positions of the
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
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <tuple>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/gdn.h"
#include "models/qwen4_moe/metal/ple.h"
#include "models/qwen4_moe/metal/qsa.h"
#include "models/qwen4_moe/metal/reference/dense_ref.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace ref = stbl::models::qwen4_moe::metal::reference;

namespace {

using Words = std::vector<uint16_t>;
using Floats = std::vector<float>;

void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

#define REQUIRE(call) do { if (!(call)) throw std::runtime_error(std::string(#call) + " " + err.format()); } while (0)

struct Tally {
    uint64_t values = 0, anchored = 0, underflow = 0, unexplained = 0;
    uint32_t ulp_rsqrt = 0, ulp_silu = 0, ulp_sigmoid = 0, ulp_exp = 0, ulp_log1p = 0;
    uint64_t subnormal_sigmoids = 0;
    std::string first;  // the first unexplained value

    void fail(const std::string &stage, size_t index, const std::string &detail = "") {
        ++unexplained;
        if (first.empty()) first = stage + " at " + std::to_string(index) + (detail.empty() ? "" : " " + detail);
    }
    void add(const Tally &o) {
        values += o.values, anchored += o.anchored, underflow += o.underflow, unexplained += o.unexplained;
        ulp_rsqrt = std::max(ulp_rsqrt, o.ulp_rsqrt), ulp_silu = std::max(ulp_silu, o.ulp_silu);
        ulp_sigmoid = std::max(ulp_sigmoid, o.ulp_sigmoid), subnormal_sigmoids += o.subnormal_sigmoids;
        ulp_exp = std::max(ulp_exp, o.ulp_exp), ulp_log1p = std::max(ulp_log1p, o.ulp_log1p);
        if (first.empty()) first = o.first;
    }
    void print(const std::string &label) const {
        std::cout << "dense " << label << " values " << values << " anchored " << anchored << " underflow " << underflow
                  << " unexplained " << unexplained << " max_ulp rsqrt " << ulp_rsqrt << " silu " << ulp_silu
                  << " sigmoid " << ulp_sigmoid << " exp " << ulp_exp << " log1p " << ulp_log1p << " subnormal_sigmoids "
                  << subnormal_sigmoids << "\n";
        if (unexplained) std::cout << "first unexplained: " << first << "\n";
    }
};

bool subnormal(float x) { return x != 0.0f && std::fabs(x) < 1.17549435e-38f; }

// One device vector against the reference: `own` from the host's own FP32 values, `anchored`
// from the device's traced ones, then the two flushed executions.
void classify(Tally &t, const std::string &stage, const Words &device, const Words &own, const Words &anchored,
              const Words &flush_results, const Words &flush_all) {
    check(device.size() == own.size(), stage + ": size");
    for (size_t i = 0; i < device.size(); ++i) {
        ++t.values;
        if (device[i] == anchored[i]) {
            if (device[i] != own[i]) ++t.anchored;
        } else if (device[i] == flush_results[i] || device[i] == flush_all[i]) {
            ++t.underflow;
        } else {
            char detail[96];
            snprintf(detail, sizeof detail, "device %04x reference %04x", device[i], anchored[i]);
            t.fail(stage, i, detail);
        }
    }
}

void exact(Tally &t, const std::string &stage, const Words &device, const Words &want) {
    classify(t, stage, device, want, want, want, want);
}

// What one site computes. `h` is the stream the site starts from.
struct Site {
    ref::NormOrder order = ref::NormOrder::kColumns;
    const uint16_t *h = nullptr, *norm_w = nullptr, *down_w = nullptr, *up_w = nullptr;
    const uint16_t *inject_w = nullptr;  // null: the final mixer
    const uint16_t *o = nullptr;         // the sublayer's output; null: no write-back
    const uint16_t *next_norm_w = nullptr;  // the norm after the write-back
};

struct SiteResult {
    Words n, down, inject, act, gate, x, inj, out, n_next, out_fused, n_fused;
    Floats trace, silu, sig, trace_next, trace_fused;
};

Words words(const DeviceBuffer &b, uint64_t offset, size_t count) {
    Words v(count);
    if (count) memcpy(v.data(), static_cast<const uint8_t *>(b.contents()) + offset, count * 2);
    return v;
}

Floats floats(const DeviceBuffer &b, uint64_t offset, size_t count) {
    Floats v(count);
    if (count) memcpy(v.data(), static_cast<const uint8_t *>(b.contents()) + offset, count * 4);
    return v;
}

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

Words gemv(const uint16_t *w, size_t rows, size_t k, const Words &x) {
    Words y(rows);
    ref::gemv_rounded(w, rows, k, x.data(), y.data(), 8);
    return y;
}

// The norm of x from the device's trace (sum of squares and inverse RMS per stream).
void check_norm(Tally &t, const std::string &stage, const ModelShape &s, const uint16_t *x, const uint16_t *w,
                ref::NormOrder order, const Words &n, const Floats &trace) {
    float sums[ref::kStreams], own_r[ref::kStreams], device_r[ref::kStreams];
    ref::hc_square_sums(s, x, order, sums);
    for (uint32_t st = 0; st < s.streams; ++st) {
        own_r[st] = ref::hc_inv_rms(s, sums[st]);
        device_r[st] = trace[2 * st + 1];
        // A square below the normal range may be flushed; the sum is then not compared.
        bool tiny = false;
        for (uint32_t c = 0; c < s.hidden; ++c) {
            const float v = bf16_to_f32(x[st * s.hidden + c]);
            tiny = tiny || subnormal(v * v) || (v != 0.0f && v * v == 0.0f);
        }
        ++t.values;
        if (!tiny && f32_bits(trace[2 * st]) != f32_bits(sums[st])) t.fail(stage + " sum", st);
        const uint32_t ulp = ulp_diff_f32(device_r[st], own_r[st]);
        t.ulp_rsqrt = std::max(t.ulp_rsqrt, ulp);
        if (ulp > kExpMaxUlp) t.fail(stage + " rsqrt", st);
    }
    Words own(n.size()), anchored(n.size()), fr(n.size()), fa(n.size());
    ref::hc_scale(s, x, w, own_r, own.data());
    ref::hc_scale(s, x, w, device_r, anchored.data());
    ref::hc_scale(s, x, w, device_r, fr.data(), ref::Underflow::kFlushResults);
    ref::hc_scale(s, x, w, device_r, fa.data(), ref::Underflow::kFlushAll);
    classify(t, stage, n, own, anchored, fr, fa);
}

// Every vector of a site from the vectors the device read. Returns the tally of this site.
Tally check_site(const ModelShape &s, const Site &site, const SiteResult &r) {
    Tally t;
    const size_t all = size_t{s.streams} * s.hidden;
    const bool inject = site.inject_w != nullptr;
    check_norm(t, "norm", s, site.h, site.norm_w, site.order, r.n, r.trace);
    exact(t, "down", r.down, gemv(site.down_w, s.lowrank, all, r.n));
    if (inject) exact(t, "inject", r.inject, gemv(site.inject_w, s.streams, all, r.n));

    Floats silu(s.lowrank);
    Words own_act(s.lowrank), anchored_act(s.lowrank);
    ref::lowrank_silu(r.down.data(), s.lowrank, silu.data());
    for (uint32_t i = 0; i < s.lowrank; ++i) {
        const uint32_t ulp = ulp_diff_f32_flushed(r.silu[i], silu[i]);
        t.ulp_silu = std::max(t.ulp_silu, ulp);
        if (ulp > kExpMaxUlp) t.fail("silu", i);
        own_act[i] = f32_to_bf16_rne(silu[i]);
        anchored_act[i] = f32_to_bf16_rne(r.silu[i]);
    }
    classify(t, "act", r.act, own_act, anchored_act, anchored_act, anchored_act);
    exact(t, "gate", r.gate, gemv(site.up_w, all, s.lowrank, r.act));

    Floats sig(all), inj_sig(s.streams);
    ref::hc_mix_sigmoids(s, r.gate.data(), inject ? r.inject.data() : nullptr, sig.data(), inject ? inj_sig.data() : nullptr);
    for (size_t i = 0; i < all + (inject ? s.streams : 0); ++i) {
        const float own = i < all ? sig[i] : inj_sig[i - all];
        const uint32_t ulp = ulp_diff_f32_flushed(r.sig[i], own);
        t.ulp_sigmoid = std::max(t.ulp_sigmoid, ulp);
        t.subnormal_sigmoids += subnormal(own);
        if (ulp > kExpMaxUlp) t.fail("sigmoid", i);
    }
    const float *device_inj_sig = inject ? r.sig.data() + all : nullptr;
    Words x[4], inj[4];
    for (auto &v : x) v.resize(s.hidden);
    for (auto &v : inj) v.resize(s.streams);
    const auto injp = [&](int i) { return inject ? inj[i].data() : nullptr; };
    ref::hc_mix_from(s, r.n.data(), sig.data(), inject ? inj_sig.data() : nullptr, x[0].data(), injp(0));
    ref::hc_mix_from(s, r.n.data(), r.sig.data(), device_inj_sig, x[1].data(), injp(1));
    ref::hc_mix_from(s, r.n.data(), r.sig.data(), device_inj_sig, x[2].data(), injp(2), ref::Underflow::kFlushResults);
    ref::hc_mix_from(s, r.n.data(), r.sig.data(), device_inj_sig, x[3].data(), injp(3), ref::Underflow::kFlushAll);
    classify(t, "x", r.x, x[0], x[1], x[2], x[3]);
    if (inject) classify(t, "inj", r.inj, inj[0], inj[1], inj[2], inj[3]);

    if (site.o) {
        Words out[3];
        for (int i = 0; i < 3; ++i) {
            out[i].resize(all);
            ref::hc_combine(s, site.h, site.o, r.inj.data(), out[i].data(), static_cast<ref::Underflow>(i));
        }
        classify(t, "write-back", r.out, out[0], out[0], out[1], out[2]);
        check_norm(t, "next norm", s, r.out.data(), site.next_norm_w, ref::NormOrder::kPacks, r.n_next, r.trace_next);
        // The fused kernel runs on the same device from the same inputs: every bit is the same.
        exact(t, "fused write-back", r.out_fused, r.out);
        exact(t, "fused norm", r.n_fused, r.n_next);
        ++t.values;
        if (memcmp(r.trace_fused.data(), r.trace_next.data(), 8 * sizeof(float)) != 0) t.fail("fused trace", 0);
    }
    return t;
}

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

// log1p_precise of kernels_qwen4.metal is a logarithm, a division and a multiplication.
constexpr uint32_t kLog1pMaxUlp = 6;

struct GdnTensors {
    const uint16_t *qkv = nullptr, *z = nullptr, *a = nullptr, *b = nullptr, *out = nullptr;
    const uint16_t *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};

struct GdnResult {
    Words qkv, z, a, b, conv, beta, o, gated, out, history;
    Floats silu, q, k, inv_norm, funcs, inv_rms, sig, state;
};

uint32_t gdn_channels(const ModelShape &s) { return ref::gdn_channels(s); }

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

// FP32 device values against the reference's: the same bits, or the zero of a host value
// below the normal range.
void exact_f32(Tally &t, const std::string &stage, const Floats &device, const Floats &host) {
    check(device.size() == host.size(), stage + ": size");
    for (size_t i = 0; i < device.size(); ++i) {
        ++t.values;
        if (f32_bits(device[i]) == f32_bits(host[i])) continue;
        if (subnormal(host[i]) && device[i] == 0.0f && std::signbit(device[i]) == std::signbit(host[i])) ++t.underflow;
        else t.fail(stage, i);
    }
}

void within(Tally &t, uint32_t &worst, const std::string &stage, size_t i, float device, float host, uint32_t limit = kExpMaxUlp) {
    const uint32_t ulp = ulp_diff_f32_flushed(device, host);
    worst = std::max(worst, ulp);
    ++t.values;
    if (ulp > limit) t.fail(stage, i);
}

// One step from what the device read: x, and the layer's state before the step.
Tally check_gdn_step(const ModelShape &s, const GdnTensors &w, const uint16_t *x, uint64_t pos, const Words &history_before,
                     const Floats &state_before, const GdnResult &r) {
    Tally t;
    const uint32_t dim = s.linear_dim, vh = s.value_heads, kh = s.key_heads, ch = gdn_channels(s);
    const size_t v = size_t{vh} * dim;
    const Words xin(x, x + s.hidden);
    exact(t, "gdn qkv", r.qkv, gemv(w.qkv, ch, s.hidden, xin));
    exact(t, "gdn z", r.z, gemv(w.z, v, s.hidden, xin));
    exact(t, "gdn a", r.a, gemv(w.a, vh, s.hidden, xin));
    exact(t, "gdn b", r.b, gemv(w.b, vh, s.hidden, xin));

    Floats silu(ch);
    Words own_conv(ch), anchored_conv(ch);
    ref::gdn_conv_silu(s, r.qkv.data(), w.conv, history_before.data(), static_cast<int64_t>(pos), silu.data());
    for (uint32_t c = 0; c < ch; ++c) {
        within(t, t.ulp_silu, "gdn conv silu", c, r.silu[c], silu[c]);
        own_conv[c] = f32_to_bf16_rne(silu[c]), anchored_conv[c] = f32_to_bf16_rne(r.silu[c]);
    }
    classify(t, "gdn conv", r.conv, own_conv, anchored_conv, anchored_conv, anchored_conv);
    Words history = history_before;
    std::copy(r.qkv.begin(), r.qkv.end(), history.begin() + (pos % 3) * ch);
    exact(t, "gdn history", r.history, history);

    // Every function value against the host's function of the device's own argument.
    ref::GdnFunctions own, dev;
    ref::gdn_functions(s, r.conv.data(), r.a.data(), r.b.data(), w.a_log, w.dt_bias, own);
    dev = own;
    dev.inv_norm = r.inv_norm;
    for (uint32_t h = 0; h < 2 * kh; ++h) within(t, t.ulp_rsqrt, "gdn l2 rsqrt", h, r.inv_norm[h], own.inv_norm[h]);
    for (uint32_t h = 0; h < vh; ++h) {
        const float *f = r.funcs.data() + size_t{h} * kGdnFunctions;
        const float sum = bf16_to_f32(r.a[h]) + bf16_to_f32(w.dt_bias[h]);
        dev.exp_a_log[h] = f[0], dev.exp_x[h] = f[1], dev.softplus[h] = f[2], dev.sigmoid[h] = f[3], dev.decay[h] = f[5];
        within(t, t.ulp_exp, "gdn exp(A_log)", h, f[0], own.exp_a_log[h]);
        if (sum <= 20.0f) {
            within(t, t.ulp_exp, "gdn exp(a + dt_bias)", h, f[1], ref::exp_ref(sum));
            within(t, t.ulp_log1p, "gdn log1p", h, f[2], ref::log1p_ref(f[1]), kLog1pMaxUlp);
        } else if (f[1] != 0.0f || f32_bits(f[2]) != f32_bits(sum)) {
            t.fail("gdn softplus above 20", h);
        }
        within(t, t.ulp_sigmoid, "gdn sigmoid(b)", h, f[3], own.sigmoid[h]);
        const float g = -f[0] * f[2];
        exact_f32(t, "gdn g", {f[4]}, {g});
        within(t, t.ulp_exp, "gdn decay", h, f[5], ref::exp_ref(f[4]));
    }
    ref::GdnInputs in;
    ref::gdn_prep_from(s, r.conv.data(), dev, in);
    exact_f32(t, "gdn q", r.q, in.q);
    exact_f32(t, "gdn k", r.k, in.k);
    exact(t, "gdn beta", r.beta, in.beta);

    // The recurrence reads the device's own q and k, which a flushed product may have changed.
    in.q = r.q, in.k = r.k;
    Words o[3];
    Floats state[3];
    for (int m = 0; m < 3; ++m) {
        o[m].resize(v), state[m] = state_before;
        ref::gdn_recurrence_from(s, in, dev.decay.data(), state[m].data(), o[m].data(), static_cast<ref::Underflow>(m));
    }
    classify(t, "gdn o", r.o, o[0], o[0], o[1], o[2]);
    for (size_t i = 0; i < r.state.size(); ++i) {
        const uint32_t got = f32_bits(r.state[i]);
        ++t.values;
        if (got == f32_bits(state[0][i])) continue;
        if (got == f32_bits(state[1][i]) || got == f32_bits(state[2][i])) ++t.underflow;
        else t.fail("gdn state", i);
    }

    Floats sums(vh), own_r(vh), sig(v);
    ref::gdn_head_sums(s, r.o.data(), sums.data());
    for (uint32_t h = 0; h < vh; ++h) {
        own_r[h] = ref::gdn_inv_rms(s, sums[h]);
        within(t, t.ulp_rsqrt, "gdn output rsqrt", h, r.inv_rms[h], own_r[h]);
    }
    ref::gdn_output_sigmoids(s, r.z.data(), sig.data());
    for (size_t i = 0; i < v; ++i) within(t, t.ulp_sigmoid, "gdn sigmoid(z)", i, r.sig[i], sig[i]);
    Words gated[4];
    for (auto &g : gated) g.resize(v);
    ref::gdn_output_from(s, r.o.data(), w.norm, own_r.data(), sig.data(), gated[0].data());
    for (int m = 0; m < 3; ++m) {
        ref::gdn_output_from(s, r.o.data(), w.norm, r.inv_rms.data(), r.sig.data(), gated[m + 1].data(), static_cast<ref::Underflow>(m));
    }
    classify(t, "gdn gated", r.gated, gated[0], gated[1], gated[2], gated[3]);
    exact(t, "gdn out", r.out, gemv(w.out, s.hidden, v, r.gated));
    return t;
}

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

struct QsaTensors {
    const uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *index_qk = nullptr;
    const uint16_t *q_norm = nullptr, *k_norm = nullptr, *index_q_norm = nullptr, *index_k_norm = nullptr;
};

// The part of a layer's state a position can read: cache rows and pooled keys up to it.
struct QsaState {
    Words keys, values, ring, pooled;
};

struct QsaResult {
    Words qraw, kraw, q, iq, mean, rope, o, out;
    Floats inv_rms, scores, trace, sig, closed;
    std::vector<uint32_t> blocks;
    uint32_t entries = 0;
    QsaState after;
};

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

// One position from what the device read: x, and the layer's state before it.
Tally check_qsa_step(const ModelShape &s, const QsaTensors &w, const uint16_t *x, uint64_t pos, const QsaState &before, const QsaResult &r) {
    Tally t;
    const uint32_t hd = s.head_dim, id = s.index_dim, rot = s.rotary_dim;
    const size_t qrow = size_t{s.heads} * hd, kvrow = size_t{s.kv_heads} * hd, slotw = size_t{s.index_heads + 1} * id;
    const Words xin(x, x + s.hidden);
    const QsaState &after = r.after;
    const Words key_row(after.keys.begin() + pos * kvrow, after.keys.end());
    const Words value_row(after.values.begin() + pos * kvrow, after.values.end());
    const Words slot(after.ring.begin() + (pos % 4) * slotw, after.ring.begin() + (pos % 4 + 1) * slotw);
    exact(t, "qsa qraw", r.qraw, gemv(w.q, 2 * qrow, s.hidden, xin));
    exact(t, "qsa kraw", r.kraw, gemv(w.k, kvrow, s.hidden, xin));
    exact(t, "qsa value row", value_row, gemv(w.v, kvrow, s.hidden, xin));
    exact(t, "qsa index slot", slot, gemv(w.index_qk, slotw, s.hidden, xin));

    // What the step must leave alone: earlier cache rows, the other ring slots, earlier pooled keys.
    ++t.values;
    const auto kept = [](const Words &now, const Words &was) { return std::equal(was.begin(), was.end(), now.begin()); };
    if (!kept(after.keys, before.keys) || !kept(after.values, before.values) || !kept(after.pooled, before.pooled)) {
        t.fail("qsa earlier state", pos);
    }
    for (uint32_t j = 0; j < 4; ++j) {
        if (j != pos % 4 && memcmp(after.ring.data() + j * slotw, before.ring.data() + j * slotw, slotw * 2) != 0) t.fail("qsa ring slot", j);
    }

    Words rope(2 * rot);
    ref::rope_row(s, static_cast<int64_t>(pos), rope.data());
    ref::rope_row(s, static_cast<int64_t>(pos - pos % 4), rope.data() + rot);
    exact(t, "qsa rotary rows", r.rope, rope);

    const auto norm = [&](const std::string &stage, const uint16_t *in, uint32_t dim, const uint16_t *weight, const uint16_t *cos_sin,
                          float device_r, const uint16_t *device_out) {
        const float own_r = ref::norm_rope_inv_rms(s, in, dim);
        within(t, t.ulp_rsqrt, stage + " rsqrt", 0, device_r, own_r);
        Words v[4];
        for (auto &o : v) o.resize(dim);
        ref::norm_rope_from(s, in, dim, weight, cos_sin, own_r, v[0].data());
        for (int m = 0; m < 3; ++m) ref::norm_rope_from(s, in, dim, weight, cos_sin, device_r, v[m + 1].data(), static_cast<ref::Underflow>(m));
        classify(t, stage, Words(device_out, device_out + dim), v[0], v[1], v[2], v[3]);
    };
    for (uint32_t h = 0; h < s.heads; ++h) {
        norm("qsa q", r.qraw.data() + size_t{h} * 2 * hd, hd, w.q_norm, rope.data(), r.inv_rms[h], r.q.data() + size_t{h} * hd);
    }
    for (uint32_t h = 0; h < s.kv_heads; ++h) {
        norm("qsa k", r.kraw.data() + size_t{h} * hd, hd, w.k_norm, rope.data(), r.inv_rms[s.heads + h], key_row.data() + size_t{h} * hd);
    }
    for (uint32_t h = 0; h < s.index_heads; ++h) {
        norm("qsa index q", slot.data() + size_t{h} * id, id, w.index_q_norm, rope.data(), r.inv_rms[s.heads + s.kv_heads + h],
             r.iq.data() + size_t{h} * id);
    }
    if ((pos + 1) % 4 == 0) {
        Words raw(4 * id), mean(id);
        for (uint32_t j = 0; j < 4; ++j) {
            std::copy_n(after.ring.begin() + j * slotw + size_t{s.index_heads} * id, id, raw.begin() + j * id);
        }
        ref::idx_mean(s, raw.data(), mean.data());
        exact(t, "qsa mean", r.mean, mean);
        norm("qsa pooled", r.mean.data(), id, w.index_k_norm, rope.data() + rot, r.inv_rms[s.heads + s.kv_heads + s.index_heads],
             after.pooled.data() + (pos / 4) * id);
    }

    // The selection from the device's own scores, and the block list it must give.
    const size_t groups = (pos + 1) / 4;
    if (qsa_selects(s, pos)) {
        Floats scores(groups);
        ref::idx_scores(s, r.iq.data(), after.pooled.data(), groups, scores.data());
        exact_f32(t, "qsa scores", r.scores, scores);
    }
    std::vector<int32_t> tokens;
    ref::idx_select(s, r.scores.data(), static_cast<int64_t>(pos), tokens);
    std::vector<uint32_t> blocks;
    const uint32_t last = static_cast<uint32_t>(pos / kQsaKeyBlock);
    for (int32_t token : tokens) {
        const uint32_t block = static_cast<uint32_t>(token) / kQsaKeyBlock, c = static_cast<uint32_t>(token) % kQsaKeyBlock;
        if (blocks.empty() || blocks[blocks.size() - kQsaBlockWords] != block) blocks.insert(blocks.end(), {block, 0u, 0u, 0u, 0u});
        blocks[blocks.size() - 4 + (c >> 5)] |= 1u << (c & 31);
    }
    const size_t visited = blocks.size() / kQsaBlockWords;
    if (blocks.empty() || blocks[blocks.size() - kQsaBlockWords] != last) blocks.insert(blocks.end(), {last, 0u, 0u, 0u, 0u});
    ++t.values;
    if (r.blocks != blocks) {
        t.fail("qsa block list", pos);
        return t;
    }

    Words gate(qrow), own_o(qrow), device_o(qrow);
    for (uint32_t h = 0; h < s.heads; ++h) std::copy_n(r.qraw.begin() + size_t{h} * 2 * hd + hd, hd, gate.begin() + size_t{h} * hd);
    ref::AttentionFunctions own, dev;
    ref::qsa_attention(s, r.q.data(), gate.data(), after.keys.data(), after.values.data(), tokens.data(), tokens.size(),
                       static_cast<int64_t>(pos), own_o.data(), nullptr, &own);
    check(own.blocks == visited, "visited blocks");
    dev = own;
    for (uint32_t h = 0; h < s.heads; ++h) {
        for (size_t e = 0; e < visited; ++e) {
            const float *tr = r.trace.data() + (size_t{h} * r.entries + e) * kQsaTraceValues;
            const size_t slot_index = h * visited + e;
            dev.rescale[slot_index] = tr[0];
            within(t, t.ulp_exp, "qsa rescale", slot_index, tr[0], own.rescale[slot_index]);
            for (uint32_t c = 0; c < kQsaKeyBlock; ++c) {
                dev.p[slot_index * kQsaKeyBlock + c] = tr[1 + c];
                within(t, t.ulp_exp, "qsa exp2", slot_index * kQsaKeyBlock + c, tr[1 + c], own.p[slot_index * kQsaKeyBlock + c]);
            }
        }
    }
    dev.sigmoid = r.sig;
    for (size_t i = 0; i < qrow; ++i) within(t, t.ulp_sigmoid, "qsa sigmoid", i, r.sig[i], own.sigmoid[i]);
    ref::AttentionTrace fp32;
    ref::qsa_attention(s, r.q.data(), gate.data(), after.keys.data(), after.values.data(), tokens.data(), tokens.size(),
                       static_cast<int64_t>(pos), device_o.data(), &fp32, nullptr, &dev);
    // The FP32 sum and output the rounding hides: the block sums' order and every update of D.
    Floats closed;
    for (uint32_t h = 0; h < s.heads; ++h) {
        closed.push_back(fp32.sum[h]);
        closed.insert(closed.end(), fp32.out.begin() + size_t{h} * hd, fp32.out.begin() + size_t{h + 1} * hd);
    }
    exact_f32(t, "qsa sum and output", r.closed, closed);
    classify(t, "qsa o", r.o, own_o, device_o, device_o, device_o);
    exact(t, "qsa out", r.out, gemv(w.o, s.hidden, qrow, r.o));
    return t;
}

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
    std::cout << "PASS QSA layout, rotary rows, selection and refusals\n";
}

void qsa_checkpoint(Dispatcher &d, const ModelShape &s, ref::WeightSource &source, const struct Capture &cap, size_t positions, bool mock);

// ---- N-gram (PLE) update

struct PleTensors {
    const uint16_t *key = nullptr, *value = nullptr, *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr, *conv = nullptr;
};

struct PleResult {
    Words key, value, gated, out, ring;
    Floats trace, conv, silu;
};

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

// One position from what the device read: the streams, the n-gram rows and the ring before it.
Tally check_ple_step(const ModelShape &s, const PleTensors &w, const uint16_t *x, const uint16_t *rows, uint64_t pos,
                     const Words &ring_before, const PleResult &r) {
    Tally t;
    const size_t all = size_t{s.streams} * s.hidden;
    const Words e(rows, rows + s.hidden);
    exact(t, "ple key", r.key, gemv(w.key, all, s.hidden, e));
    exact(t, "ple value", r.value, gemv(w.value, s.hidden, s.hidden, e));

    ref::PleTrace own, host, device;
    device.silu = r.silu;
    for (uint32_t st = 0; st < s.streams; ++st) {
        const float *tr = r.trace.data() + size_t{st} * kPleTraceValues;
        device.inv_rms_key[st] = tr[0], device.inv_rms_query[st] = tr[1], device.sigmoid[st] = tr[3], device.inv_rms_gated[st] = tr[4];
    }
    Words x_own(x, x + all), x_device(x, x + all), ring_own = ring_before, ring_device = ring_before;
    const int64_t at = static_cast<int64_t>(pos);
    ref::ple_update(s, x_own.data(), r.key.data(), r.value.data(), w.norm_key, w.norm_query, w.norm_conv, w.conv, ring_own.data(), at, &own);
    ref::ple_update(s, x_device.data(), r.key.data(), r.value.data(), w.norm_key, w.norm_query, w.norm_conv, w.conv, ring_device.data(),
                    at, &host, &device);
    Floats dots, host_dots;
    Words gated(all);
    for (uint32_t st = 0; st < s.streams; ++st) {
        const float *tr = r.trace.data() + size_t{st} * kPleTraceValues;
        within(t, t.ulp_rsqrt, "ple key rsqrt", st, tr[0], host.inv_rms_key[st]);
        within(t, t.ulp_rsqrt, "ple query rsqrt", st, tr[1], host.inv_rms_query[st]);
        within(t, t.ulp_sigmoid, "ple sigmoid", st, tr[3], host.sigmoid[st]);
        within(t, t.ulp_rsqrt, "ple value rsqrt", st, tr[4], host.inv_rms_gated[st]);
        dots.push_back(tr[2]), host_dots.push_back(host.dot[st]);
        const float gate = bf16_to_f32(host.gate[st]);
        for (uint32_t c = 0; c < s.hidden; ++c) gated[st * s.hidden + c] = f32_to_bf16_rne(gate * bf16_to_f32(r.value[c]));
    }
    exact_f32(t, "ple dot", dots, host_dots);
    exact(t, "ple gated value", r.gated, gated);
    exact_f32(t, "ple convolution", r.conv, host.conv);
    for (size_t c = 0; c < all; ++c) within(t, t.ulp_silu, "ple silu", c, r.silu[c], host.silu[c]);
    classify(t, "ple ring", r.ring, ring_own, ring_device, ring_device, ring_device);
    classify(t, "ple streams", r.out, x_own, x_device, x_device, x_device);
    return t;
}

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

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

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
        // A small model's n-gram table has its own row count, as tests/metal/decode/host_decode.cpp reads it.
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
    check(argc >= 4, "expected kernels.metal, kernels_dense.metal and kernels_qwen4.metal");
    bool mock = false, any_shape = false;
    std::string ckpt, ids;
    size_t positions = 8;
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
        else throw std::runtime_error("unknown argument " + arg);
    }
    ComputeError err;
    std::unique_ptr<Dispatcher> d;
    REQUIRE(Dispatcher::create(argv[1], "", d, err));
    const std::string pin = d->compiler_settings().kernel_sha256;
    REQUIRE(load_decode_libraries(*d, argv[2], argv[3], err));
    check(d->compiler_settings().kernel_sha256 == pin, "loading the libraries changed the pinned hash");
    check(!load_decode_libraries(*d, argv[2], argv[3], err) && err.field == "library", "libraries loaded twice");
    REQUIRE(check_contraction(*d, err));
    std::cout << "libraries dense " << d->library_sha256(kDenseLibrary) << " qwen4 " << d->library_sha256(kQwen4Library) << "\n";

    rows_cases(*d);
    refusals(*d);
    const Tally t = synthetic(*d, mock);
    t.print("synthetic");
    std::cout << "PASS synthetic sites\n";
    gdn_refusals(*d);
    gdn_synthetic(*d, mock).print("gdn synthetic");
    std::cout << "PASS synthetic GDN steps\n";
    qsa_units(*d);
    qsa_synthetic(*d, mock).print("qsa synthetic");
    std::cout << "PASS synthetic QSA steps\n";
    ple_synthetic(*d, mock).print("ple synthetic");
    std::cout << "PASS synthetic n-gram updates\n";
    if (!ckpt.empty()) checkpoint(*d, ckpt, ids, positions, any_shape, mock);
    std::cout << (mock ? "PASS CPU mock\n" : "PASS Metal dense\n");
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << "\n";
    return 1;
}
