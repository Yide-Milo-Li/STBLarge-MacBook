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
    uint32_t ulp_rsqrt = 0, ulp_silu = 0, ulp_sigmoid = 0;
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
        if (first.empty()) first = o.first;
    }
    void print(const std::string &label) const {
        std::cout << "dense " << label << " values " << values << " anchored " << anchored << " underflow " << underflow
                  << " unexplained " << unexplained << " max_ulp rsqrt " << ulp_rsqrt << " silu " << ulp_silu
                  << " sigmoid " << ulp_sigmoid << " subnormal_sigmoids " << subnormal_sigmoids << "\n";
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
    memcpy(v.data(), static_cast<const uint8_t *>(b.contents()) + offset, count * 2);
    return v;
}

Floats floats(const DeviceBuffer &b, uint64_t offset, size_t count) {
    Floats v(count);
    memcpy(v.data(), static_cast<const uint8_t *>(b.contents()) + offset, count * 4);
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
        check(guard[3] == 0xee && guard[4 + rows * 2] == 0xee, "gemv_bf16_rows wrote outside its rows");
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

// ---- The checkpoint's sites on the host decode's vectors

struct Capture : ref::StageSink {
    std::map<std::tuple<int64_t, int, std::string>, Words> stages;
    void stage(int64_t pos, int layer, const char *name, ref::StageType type, const void *data, size_t count) override {
        static const char *const keep[] = {"embed", "ple_stream", "stream", "attn_stream", "attn_out", "moe_out"};
        const std::string n = name;
        const bool site = n.rfind("attn_", 0) == 0 || n.rfind("mlp_", 0) == 0 || n.rfind("final_", 0) == 0;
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
    if (!ckpt.empty()) checkpoint(*d, ckpt, ids, positions, any_shape, mock);
    std::cout << (mock ? "PASS CPU mock\n" : "PASS Metal dense\n");
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << "\n";
    return 1;
}
