#pragma once

// The checks of a device vector against the ordered host reference under the rules of
// docs/metal/numerical-contract.md, for the dense test and the decode test: one function a site
// of the gated residual, a GDN step, a QSA step and an n-gram update. Each takes the host
// pointers of what the device read and a copy of what it wrote.
//
// A value counts as
//   exact       equal to the reference
//   anchored    equal once the reference starts from the device's own FP32 function values,
//               which are within kExpMaxUlp of the host's
//   underflow   equal to the reference run with subnormals flushed to zero
//   unexplained anything else.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/gdn.h"
#include "models/qwen4_moe/metal/ple.h"
#include "models/qwen4_moe/metal/qsa.h"
#include "models/qwen4_moe/metal/reference/dense_ref.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"

namespace decode_checks {

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace ref = stbl::models::qwen4_moe::metal::reference;

using Words = std::vector<uint16_t>;
using Floats = std::vector<float>;

inline void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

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

inline bool subnormal(float x) { return x != 0.0f && std::fabs(x) < 1.17549435e-38f; }

// One device vector against the reference: `own` from the host's own FP32 values, `anchored`
// from the device's traced ones, then the two flushed executions.
inline void classify(Tally &t, const std::string &stage, const Words &device, const Words &own, const Words &anchored,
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

inline void exact(Tally &t, const std::string &stage, const Words &device, const Words &want) {
    classify(t, stage, device, want, want, want, want);
}

// What one site computes. `h` is the stream the site starts from.
struct Site {
    ref::NormOrder order = ref::NormOrder::kColumns;
    const uint16_t *h = nullptr, *norm_w = nullptr, *down_w = nullptr, *up_w = nullptr;
    const uint16_t *inject_w = nullptr;  // null: the final mixer
    const uint16_t *o = nullptr;         // the sublayer's output; null: no write-back
    const uint16_t *next_norm_w = nullptr;  // the norm after the write-back; null: none
};

struct SiteResult {
    Words n, down, inject, act, gate, x, inj, out, n_next, out_fused, n_fused;
    Floats trace, silu, sig, trace_next, trace_fused;
};

inline Words words(const DeviceBuffer &b, uint64_t offset, size_t count) {
    Words v(count);
    if (count) memcpy(v.data(), static_cast<const uint8_t *>(b.contents()) + offset, count * 2);
    return v;
}

inline Floats floats(const DeviceBuffer &b, uint64_t offset, size_t count) {
    Floats v(count);
    if (count) memcpy(v.data(), static_cast<const uint8_t *>(b.contents()) + offset, count * 4);
    return v;
}

inline Words gemv(const uint16_t *w, size_t rows, size_t k, const Words &x) {
    Words y(rows);
    ref::gemv_rounded(w, rows, k, x.data(), y.data(), 8);
    return y;
}

// The norm of x from the device's trace (sum of squares and inverse RMS per stream).
inline void check_norm(Tally &t, const std::string &stage, const ModelShape &s, const uint16_t *x, const uint16_t *w,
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
inline Tally check_site(const ModelShape &s, const Site &site, const SiteResult &r) {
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
        if (!site.next_norm_w) return t;  // the write-back before the n-gram layer: its norm comes after the update
        check_norm(t, "next norm", s, r.out.data(), site.next_norm_w, ref::NormOrder::kPacks, r.n_next, r.trace_next);
        // The fused kernel runs on the same device from the same inputs: every bit is the same.
        exact(t, "fused write-back", r.out_fused, r.out);
        exact(t, "fused norm", r.n_fused, r.n_next);
        ++t.values;
        if (memcmp(r.trace_fused.data(), r.trace_next.data(), 8 * sizeof(float)) != 0) t.fail("fused trace", 0);
    }
    return t;
}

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

inline uint32_t gdn_channels(const ModelShape &s) { return ref::gdn_channels(s); }

// FP32 device values against the reference's: the same bits, or the zero of a host value
// below the normal range.
inline void exact_f32(Tally &t, const std::string &stage, const Floats &device, const Floats &host) {
    check(device.size() == host.size(), stage + ": size");
    for (size_t i = 0; i < device.size(); ++i) {
        ++t.values;
        if (f32_bits(device[i]) == f32_bits(host[i])) continue;
        if (subnormal(host[i]) && device[i] == 0.0f && std::signbit(device[i]) == std::signbit(host[i])) ++t.underflow;
        else t.fail(stage, i);
    }
}

inline void within(Tally &t, uint32_t &worst, const std::string &stage, size_t i, float device, float host, uint32_t limit = kExpMaxUlp) {
    const uint32_t ulp = ulp_diff_f32_flushed(device, host);
    worst = std::max(worst, ulp);
    ++t.values;
    if (ulp > limit) t.fail(stage, i);
}

// One step from what the device read: x, and the layer's state before the step.
inline Tally check_gdn_step(const ModelShape &s, const GdnTensors &w, const uint16_t *x, uint64_t pos, const Words &history_before,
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

// One position from what the device read: x, and the layer's state before it.
inline Tally check_qsa_step(const ModelShape &s, const QsaTensors &w, const uint16_t *x, uint64_t pos, const QsaState &before, const QsaResult &r) {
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

struct PleTensors {
    const uint16_t *key = nullptr, *value = nullptr, *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr, *conv = nullptr;
};

struct PleResult {
    Words key, value, gated, out, ring;
    Floats trace, conv, silu;
};

// One position from what the device read: the streams, the n-gram rows and the ring before it.
inline Tally check_ple_step(const ModelShape &s, const PleTensors &w, const uint16_t *x, const uint16_t *rows, uint64_t pos,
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

}  // namespace decode_checks
