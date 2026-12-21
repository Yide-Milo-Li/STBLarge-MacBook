#pragma STDC FP_CONTRACT OFF

#include "models/qwen4_moe/metal/reference/dense_ref.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

#include "metal/compute/reference.h"

namespace stbl::models::qwen4_moe::metal::reference {

namespace {

using stbl::metal::compute::bf16_to_f32;
using stbl::metal::compute::f32_to_bf16_rne;

inline float val(uint16_t w) { return bf16_to_f32(w); }
inline uint16_t word(float x) { return f32_to_bf16_rne(x); }
inline float rnd(float x) { return val(word(x)); }

// Multiplies and adds under one of the executions of Underflow.
struct Arith {
    Underflow mode;
    static float flushed(float x) { return x != 0.0f && std::fabs(x) < FLT_MIN ? std::copysign(0.0f, x) : x; }
    float in(float x) const { return mode == Underflow::kFlushAll ? flushed(x) : x; }
    float out(float x) const { return mode == Underflow::kGradual ? x : flushed(x); }
    float mul(float a, float b) const { return out(in(a) * in(b)); }
    float add(float a, float b) const { return out(in(a) + in(b)); }
};

// The inverse RMS of the CUDA norms: the sum times the FP32 reciprocal of the count, plus eps.
inline float inv_rms(float sum, uint32_t count, float eps) {
    return rsqrt_ref(sum * (1.0f / static_cast<float>(count)) + eps);
}

// One value a thread: the sum of squares of `dim` words.
float square_sum(const uint16_t *x, uint32_t dim) {
    float sq[1024];
    for (uint32_t d = 0; d < dim; ++d) sq[d] = val(x[d]) * val(x[d]);
    return block_sum(sq, dim);
}

// Thread t of 256 takes columns t, t + 256, ... of `dim` values in order.
template <typename Term>
float column_sum(uint32_t dim, Term term) {
    float threads[256];
    for (uint32_t t = 0; t < 256; ++t) {
        float sum = 0.0f;
        for (uint32_t c = t; c < dim; c += 256) sum = sum + term(c);
        threads[t] = sum;
    }
    return block_sum(threads, 256);
}

// Thread t of 256 takes the eight columns of pack t, then those of pack t + 256.
template <typename Term>
float pack_sum(uint32_t dim, Term term) {
    float threads[256];
    const uint32_t packs = dim / 8;
    for (uint32_t t = 0; t < 256; ++t) {
        float sum = 0.0f;
        for (uint32_t p = t; p < packs; p += 256) {
            for (uint32_t e = 0; e < 8; ++e) sum = sum + term(p * 8 + e);
        }
        threads[t] = sum;
    }
    return block_sum(threads, 256);
}

// The rotary step on a rounded head n, element i of its first `rot` values.
inline uint16_t rotate(const uint16_t *n, uint32_t i, uint32_t rot, const uint16_t *cos_sin, const Arith &f32) {
    const uint32_t half = rot / 2, f = i % half;
    const float c = val(cos_sin[f]), sn = val(cos_sin[half + f]);
    const float a = rnd(f32.mul(val(n[i]), c));
    const float b = i < half ? rnd(f32.mul(-val(n[i + half]), sn)) : rnd(f32.mul(val(n[i - half]), sn));
    return word(f32.add(a, b));
}

}  // namespace

float exp_ref(float x) { return static_cast<float>(std::exp(static_cast<double>(x))); }
float exp2_ref(float x) { return static_cast<float>(std::exp2(static_cast<double>(x))); }
float log1p_ref(float x) { return static_cast<float>(std::log1p(static_cast<double>(x))); }
float rsqrt_ref(float x) { return static_cast<float>(1.0 / std::sqrt(static_cast<double>(x))); }
float cos_ref(float x) { return static_cast<float>(std::cos(static_cast<double>(x))); }
float sin_ref(float x) { return static_cast<float>(std::sin(static_cast<double>(x))); }
float sigmoid_ref(float x) { return 1.0f / (1.0f + exp_ref(-x)); }
float silu_ref(float x) { return x / (1.0f + exp_ref(-x)); }

float tree_sum32(const float *lanes) {
    float v[32];
    memcpy(v, lanes, sizeof v);
    for (uint32_t n = 32; n > 1; n /= 2) {
        for (uint32_t i = 0; i < n / 2; ++i) v[i] = v[2 * i] + v[2 * i + 1];
    }
    return v[0];
}

float block_sum(const float *threads, uint32_t count) {
    float warps[32] = {};
    for (uint32_t w = 0; w < count / 32; ++w) warps[w] = tree_sum32(threads + 32 * w);
    return tree_sum32(warps);
}

bool shape_supported(const ModelShape &s, std::string &why) {
    const auto fail = [&](const char *reason) {
        why = reason;
        return false;
    };
    const auto head = [](uint32_t n) { return n >= 32 && n <= 1024 && n % 32 == 0; };
    if (s.streams != kStreams) return fail("the gated residual runs four streams");
    if (s.hidden == 0 || s.hidden % 256 != 0 || s.hidden > 4096) return fail("hidden must be a multiple of 256 up to 4096");
    if (s.lowrank == 0 || s.experts == 0 || s.vocab == 0) return fail("empty projection");
    if (!head(s.linear_dim) || !head(s.head_dim) || !head(s.index_dim)) return fail("head sizes must be multiples of 32 up to 1024");
    if (s.key_heads == 0 || s.value_heads == 0 || s.value_heads % s.key_heads != 0) return fail("value heads must be a multiple of the key heads");
    if (s.kv_heads == 0 || s.heads == 0 || s.heads % s.kv_heads != 0) return fail("query heads must be a multiple of the KV heads");
    if (s.rotary_dim < 2 || s.rotary_dim % 2 != 0 || s.rotary_dim > s.head_dim || s.rotary_dim > s.index_dim) return fail("rotary size");
    if (s.index_heads == 0 || s.index_ratio != 4 || s.index_budget == 0 || s.index_budget % s.index_ratio != 0) return fail("indexer groups are four tokens");
    if (!(s.eps > 0) || !(s.rope_theta > 0)) return fail("normalization epsilon or rotary base");
    if (s.qsa.empty() || s.ple_layer == 0 || s.ple_layer >= s.qsa.size() || s.qsa[s.ple_layer]) return fail("the n-gram layer must be a GDN layer after the first");
    if (s.ngram_parts == 0 || s.ngram_rows == 0 || s.hidden % 16 != 0) return fail("n-gram table");
    return true;
}

// ---- Gated residual

void hc_square_sums(const ModelShape &s, const uint16_t *x, NormOrder order, float *sums) {
    const uint32_t dim = s.hidden;
    for (uint32_t st = 0; st < s.streams; ++st) {
        const uint16_t *xs = x + st * dim;
        const auto square = [&](uint32_t c) { return val(xs[c]) * val(xs[c]); };
        sums[st] = order == NormOrder::kColumns ? column_sum(dim, square) : pack_sum(dim, square);
    }
}

float hc_inv_rms(const ModelShape &s, float sum) { return inv_rms(sum, s.hidden, s.eps); }

void hc_scale(const ModelShape &s, const uint16_t *x, const uint16_t *w, const float *inv_rms, uint16_t *n, Underflow underflow) {
    const Arith a{underflow};
    const uint32_t dim = s.hidden;
    for (uint32_t st = 0; st < s.streams; ++st) {
        for (uint32_t c = 0; c < dim; ++c) {
            const uint32_t i = st * dim + c;
            n[i] = word(a.mul(a.mul(val(x[i]), inv_rms[st]), a.add(1.0f, val(w[i]))));
        }
    }
}

void hc_norm(const ModelShape &s, const uint16_t *x, const uint16_t *w, NormOrder order, uint16_t *n, float *inv_rms_opt) {
    float sums[kStreams], r[kStreams];
    hc_square_sums(s, x, order, sums);
    for (uint32_t st = 0; st < s.streams; ++st) r[st] = hc_inv_rms(s, sums[st]);
    if (inv_rms_opt) memcpy(inv_rms_opt, r, s.streams * sizeof(float));
    hc_scale(s, x, w, r, n);
}

void lowrank_silu(const uint16_t *down, size_t count, float *silu) {
    for (size_t i = 0; i < count; ++i) silu[i] = silu_ref(rnd(val(down[i]) * 0.25f));
}

void lowrank_act(const uint16_t *down, size_t count, uint16_t *act) {
    for (size_t i = 0; i < count; ++i) act[i] = word(silu_ref(rnd(val(down[i]) * 0.25f)));
}

void hc_mix_sigmoids(const ModelShape &s, const uint16_t *gate, const uint16_t *inject_opt, float *sig, float *inj_sig_opt) {
    if (inject_opt && inj_sig_opt) {
        for (uint32_t st = 0; st < s.streams; ++st) inj_sig_opt[st] = sigmoid_ref(rnd(val(inject_opt[st]) * 0.25f));
    }
    for (uint32_t i = 0; i < s.streams * s.hidden; ++i) sig[i] = sigmoid_ref(val(gate[i]));
}

void hc_mix_from(const ModelShape &s, const uint16_t *n, const float *sig, const float *inj_sig_opt, uint16_t *x, uint16_t *inj_opt,
                 Underflow underflow) {
    const Arith a{underflow};
    const uint32_t dim = s.hidden;
    if (inj_sig_opt && inj_opt) {
        for (uint32_t st = 0; st < s.streams; ++st) inj_opt[st] = word(a.mul(2.0f, rnd(inj_sig_opt[st])));
    }
    for (uint32_t c = 0; c < dim; ++c) {
        float total = 0.0f;
        for (uint32_t st = 0; st < s.streams; ++st) {
            const float g = rnd(sig[st * dim + c]);
            total = a.add(total, rnd(a.mul(g, val(n[st * dim + c]))));
        }
        x[c] = word(a.mul(total, 0.25f));
    }
}

void hc_mix(const ModelShape &s, const uint16_t *n, const uint16_t *gate, const uint16_t *inject_opt, uint16_t *x, uint16_t *inj_opt) {
    std::vector<float> sig(static_cast<size_t>(s.streams) * s.hidden);
    float inj_sig[kStreams];
    const bool inject = inject_opt && inj_opt;
    hc_mix_sigmoids(s, gate, inject ? inject_opt : nullptr, sig.data(), inject ? inj_sig : nullptr);
    hc_mix_from(s, n, sig.data(), inject ? inj_sig : nullptr, x, inject ? inj_opt : nullptr);
}

void hc_combine(const ModelShape &s, const uint16_t *x, const uint16_t *o, const uint16_t *inj, uint16_t *out, Underflow underflow) {
    const Arith a{underflow};
    const uint32_t dim = s.hidden;
    for (uint32_t st = 0; st < s.streams; ++st) {
        const float scale = val(inj[st]);
        for (uint32_t c = 0; c < dim; ++c) {
            out[st * dim + c] = word(a.add(val(x[st * dim + c]), rnd(a.mul(val(o[c]), scale))));
        }
    }
}

// ---- Gated DeltaNet

void gdn_conv_silu(const ModelShape &s, const uint16_t *x, const uint16_t *w, const uint16_t *history, int64_t pos, float *silu,
                   uint32_t ring_rows) {
    const uint32_t channels = gdn_channels(s);
    for (uint32_t c = 0; c < channels; ++c) {
        float a = 0.0f;
        for (uint32_t t = 0; t < kConvHistory; ++t) {
            const int64_t p = pos - kConvHistory + t;
            const float h = p < 0 ? 0.0f : val(history[static_cast<size_t>(p % ring_rows) * channels + c]);
            a = a + h * val(w[c * kConvTaps + t]);
        }
        a = a + val(x[c]) * val(w[c * kConvTaps + kConvHistory]);
        silu[c] = silu_ref(rnd(a));
    }
}

void gdn_conv(const ModelShape &s, const uint16_t *x, const uint16_t *w, const uint16_t *history, int64_t pos, uint16_t *out,
              uint32_t ring_rows) {
    const uint32_t channels = gdn_channels(s);
    std::vector<float> silu(channels);
    gdn_conv_silu(s, x, w, history, pos, silu.data(), ring_rows);
    for (uint32_t c = 0; c < channels; ++c) out[c] = word(silu[c]);
}

void gdn_functions(const ModelShape &s, const uint16_t *conv, const uint16_t *a, const uint16_t *b, const uint16_t *a_log,
                   const uint16_t *dt_bias, GdnFunctions &out) {
    const uint32_t hd = s.linear_dim, kh = s.key_heads, vh = s.value_heads;
    out.inv_norm.assign(2 * kh, 0.0f);
    for (auto *v : {&out.exp_a_log, &out.exp_x, &out.softplus, &out.sigmoid, &out.decay}) v->assign(vh, 0.0f);
    for (uint32_t head = 0; head < 2 * kh; ++head) {
        const uint16_t *src = conv + head * hd;
        float lanes[32];
        for (uint32_t l = 0; l < 32; ++l) {
            float sum = 0.0f;
            for (uint32_t i = l; i < hd; i += 32) sum = sum + val(src[i]) * val(src[i]);
            lanes[l] = sum;
        }
        out.inv_norm[head] = rsqrt_ref(tree_sum32(lanes) + kL2Eps);
    }
    for (uint32_t h = 0; h < vh; ++h) {
        const float x = val(a[h]) + val(dt_bias[h]);
        out.exp_a_log[h] = exp_ref(val(a_log[h]));
        out.exp_x[h] = x <= 20.0f ? exp_ref(x) : 0.0f;
        out.softplus[h] = x <= 20.0f ? log1p_ref(out.exp_x[h]) : x;
        out.sigmoid[h] = sigmoid_ref(val(b[h]));
        out.decay[h] = exp_ref(-out.exp_a_log[h] * out.softplus[h]);
    }
}

void gdn_prep_from(const ModelShape &s, const uint16_t *conv, const GdnFunctions &f, GdnInputs &out) {
    const uint32_t hd = s.linear_dim, kh = s.key_heads, vh = s.value_heads;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    out.q.assign(static_cast<size_t>(kh) * hd, 0.0f);
    out.k.assign(static_cast<size_t>(kh) * hd, 0.0f);
    out.v.assign(conv + 2 * kh * hd, conv + 2 * kh * hd + static_cast<size_t>(vh) * hd);
    out.g.assign(vh, 0.0f);
    out.beta.assign(vh, 0);
    for (uint32_t part = 0; part < 2; ++part) {
        for (uint32_t h = 0; h < kh; ++h) {
            const uint16_t *src = conv + (part * kh + h) * hd;
            const float inv = f.inv_norm[part * kh + h];
            for (uint32_t i = 0; i < hd; ++i) {
                const float n = val(src[i]) * inv;
                if (part == 0) out.q[h * hd + i] = n * q_scale;
                else out.k[h * hd + i] = n;
            }
        }
    }
    for (uint32_t h = 0; h < vh; ++h) {
        out.g[h] = -f.exp_a_log[h] * f.softplus[h];
        out.beta[h] = word(f.sigmoid[h]);
    }
}

void gdn_prep(const ModelShape &s, const uint16_t *conv, const uint16_t *a, const uint16_t *b, const uint16_t *a_log,
              const uint16_t *dt_bias, GdnInputs &out) {
    GdnFunctions f;
    gdn_functions(s, conv, a, b, a_log, dt_bias, f);
    gdn_prep_from(s, conv, f, out);
}

void gdn_recurrence_from(const ModelShape &s, const GdnInputs &in, const float *decays, float *state, uint16_t *o, Underflow underflow) {
    const Arith f{underflow};
    const uint32_t hd = s.linear_dim, vh = s.value_heads, per_key = vh / s.key_heads;
    const auto lanes8 = [&](const float *m) { return f.add(f.add(f.add(m[0], m[1]), f.add(m[2], m[3])), f.add(f.add(m[4], m[5]), f.add(m[6], m[7]))); };
    for (uint32_t h = 0; h < vh; ++h) {
        const float *k = in.k.data() + static_cast<size_t>(h / per_key) * hd;
        const float *q = in.q.data() + static_cast<size_t>(h / per_key) * hd;
        const float decay = decays[h], beta = val(in.beta[h]);
        for (uint32_t r = 0; r < hd; ++r) {
            float *row = state + (static_cast<size_t>(h) * hd + r) * hd;
            float m[8] = {};
            for (uint32_t l = 0; l < 8; ++l) {
                for (uint32_t i = l; i < hd; i += 8) {
                    row[i] = f.mul(row[i], decay);
                    m[l] = f.add(m[l], f.mul(row[i], k[i]));
                }
            }
            const float delta = f.mul(f.add(val(in.v[h * hd + r]), -lanes8(m)), beta);
            float a[8] = {};
            for (uint32_t l = 0; l < 8; ++l) {
                for (uint32_t i = l; i < hd; i += 8) {
                    row[i] = f.add(row[i], f.mul(delta, k[i]));
                    a[l] = f.add(a[l], f.mul(row[i], q[i]));
                }
            }
            o[h * hd + r] = word(lanes8(a));
        }
    }
}

void gdn_recurrence(const ModelShape &s, const GdnInputs &in, float *state, uint16_t *o) {
    std::vector<float> decay(s.value_heads);
    for (uint32_t h = 0; h < s.value_heads; ++h) decay[h] = exp_ref(in.g[h]);
    gdn_recurrence_from(s, in, decay.data(), state, o);
}

void gdn_head_sums(const ModelShape &s, const uint16_t *o, float *sums) {
    for (uint32_t h = 0; h < s.value_heads; ++h) sums[h] = square_sum(o + h * s.linear_dim, s.linear_dim);
}

float gdn_inv_rms(const ModelShape &s, float sum) { return inv_rms(sum, s.linear_dim, s.eps); }

void gdn_output_sigmoids(const ModelShape &s, const uint16_t *z, float *sig) {
    for (uint32_t i = 0; i < s.value_heads * s.linear_dim; ++i) sig[i] = sigmoid_ref(val(z[i]));
}

void gdn_output_from(const ModelShape &s, const uint16_t *o, const uint16_t *norm_w, const float *inv_rms, const float *sig,
                     uint16_t *out, Underflow underflow) {
    const Arith f{underflow};
    const uint32_t hd = s.linear_dim;
    for (uint32_t h = 0; h < s.value_heads; ++h) {
        for (uint32_t i = 0; i < hd; ++i) {
            const float nx = rnd(f.mul(val(o[h * hd + i]), inv_rms[h]));
            const float wx = rnd(f.mul(nx, val(norm_w[i])));
            out[h * hd + i] = word(f.mul(wx, sig[h * hd + i]));
        }
    }
}

void gdn_output(const ModelShape &s, const uint16_t *o, const uint16_t *z, const uint16_t *norm_w, uint16_t *out, float *inv_rms_opt) {
    const size_t v = static_cast<size_t>(s.value_heads) * s.linear_dim;
    std::vector<float> sums(s.value_heads), r(s.value_heads), sig(v);
    gdn_head_sums(s, o, sums.data());
    for (uint32_t h = 0; h < s.value_heads; ++h) r[h] = gdn_inv_rms(s, sums[h]);
    if (inv_rms_opt) memcpy(inv_rms_opt, r.data(), r.size() * sizeof(float));
    gdn_output_sigmoids(s, z, sig.data());
    gdn_output_from(s, o, norm_w, r.data(), sig.data(), out);
}

// ---- QSA and its indexer

void rope_row(const ModelShape &s, int64_t pos, uint16_t *cos_sin) {
    const uint32_t rot = s.rotary_dim, half = rot / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(rot);
        const float inv_freq = 1.0f / static_cast<float>(std::pow(static_cast<double>(s.rope_theta), static_cast<double>(exponent)));
        const float angle = static_cast<float>(pos) * inv_freq;
        cos_sin[i] = word(cos_ref(angle));
        cos_sin[half + i] = word(sin_ref(angle));
    }
}

float norm_rope_inv_rms(const ModelShape &s, const uint16_t *x, uint32_t dim) { return inv_rms(square_sum(x, dim), dim, s.eps); }

void norm_rope_from(const ModelShape &s, const uint16_t *x, uint32_t dim, const uint16_t *w, const uint16_t *cos_sin, float r,
                    uint16_t *out, Underflow underflow) {
    const Arith f32{underflow};
    uint16_t n[1024];
    for (uint32_t d = 0; d < dim; ++d) n[d] = word(f32.mul(f32.mul(val(x[d]), r), f32.add(1.0f, val(w[d]))));
    for (uint32_t d = 0; d < dim; ++d) out[d] = cos_sin && d < s.rotary_dim ? rotate(n, d, s.rotary_dim, cos_sin, f32) : n[d];
}

void norm_rope(const ModelShape &s, const uint16_t *x, uint32_t dim, const uint16_t *w, const uint16_t *cos_sin, uint16_t *out,
               float *inv_rms_opt) {
    const float r = norm_rope_inv_rms(s, x, dim);
    if (inv_rms_opt) *inv_rms_opt = r;
    norm_rope_from(s, x, dim, w, cos_sin, r, out);
}

void qk_post(const ModelShape &s, const uint16_t *qraw, const uint16_t *kraw, const uint16_t *q_norm, const uint16_t *k_norm,
             int64_t pos, uint16_t *q, uint16_t *gate, uint16_t *k) {
    const uint32_t hd = s.head_dim;
    std::vector<uint16_t> cos_sin(s.rotary_dim);
    rope_row(s, pos, cos_sin.data());
    for (uint32_t h = 0; h < s.heads; ++h) {
        norm_rope(s, qraw + h * 2 * hd, hd, q_norm, cos_sin.data(), q + h * hd);
        memcpy(gate + h * hd, qraw + h * 2 * hd + hd, hd * sizeof(uint16_t));
    }
    for (uint32_t h = 0; h < s.kv_heads; ++h) norm_rope(s, kraw + h * hd, hd, k_norm, cos_sin.data(), k + h * hd);
}

void idx_post(const ModelShape &s, const uint16_t *iqk, const uint16_t *q_norm, int64_t pos, uint16_t *iq, uint16_t *raw_key) {
    const uint32_t id = s.index_dim;
    std::vector<uint16_t> cos_sin(s.rotary_dim);
    rope_row(s, pos, cos_sin.data());
    for (uint32_t h = 0; h < s.index_heads; ++h) norm_rope(s, iqk + h * id, id, q_norm, cos_sin.data(), iq + h * id);
    memcpy(raw_key, iqk + s.index_heads * id, id * sizeof(uint16_t));
}

void idx_mean(const ModelShape &s, const uint16_t *raw_keys, uint16_t *mean) {
    const uint32_t id = s.index_dim;
    for (uint32_t d = 0; d < id; ++d) {
        float total = 0.0f;
        for (uint32_t t = 0; t < s.index_ratio; ++t) total = total + val(raw_keys[t * id + d]);
        mean[d] = word(total * 0.25f);
    }
}

void idx_pool(const ModelShape &s, const uint16_t *raw_keys, const uint16_t *k_norm, int64_t group, uint16_t *pooled) {
    const uint32_t id = s.index_dim;
    uint16_t mean[1024];
    idx_mean(s, raw_keys, mean);
    std::vector<uint16_t> cos_sin(s.rotary_dim);
    rope_row(s, group * s.index_ratio, cos_sin.data());
    norm_rope(s, mean, id, k_norm, cos_sin.data(), pooled);
}

void idx_scores(const ModelShape &s, const uint16_t *iq, const uint16_t *pooled, size_t groups, float *scores) {
    const uint32_t id = s.index_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(id));
    for (size_t g = 0; g < groups; ++g) {
        const uint16_t *key = pooled + g * id;
        float score = 0.0f;
        for (uint32_t h = 0; h < s.index_heads; ++h) {
            const uint16_t *q = iq + h * id;
            float lanes[32];
            for (uint32_t l = 0; l < 32; ++l) {
                float sum = 0.0f;
                for (uint32_t i = l; i < id; i += 32) sum = sum + val(q[i]) * val(key[i]);
                lanes[l] = sum;
            }
            const float dot = tree_sum32(lanes);
            score = score + (dot > 0.0f ? dot : 0.0f);
        }
        scores[g] = score * scale;
    }
}

void idx_select(const ModelShape &s, const float *scores, int64_t pos, std::vector<int32_t> &tokens) {
    const int64_t ratio = s.index_ratio, groups = (pos + 1) / ratio, top = s.index_budget / s.index_ratio;
    tokens.clear();
    if (groups <= top) {
        for (int64_t t = 0; t <= pos; ++t) tokens.push_back(static_cast<int32_t>(t));
        return;
    }
    std::vector<int32_t> order(static_cast<size_t>(groups));
    std::iota(order.begin(), order.end(), 0);
    // Non-NaN scores precede NaN so std::stable_sort preserves a strict weak ordering.
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const bool na = std::isnan(scores[a]), nb = std::isnan(scores[b]);
        if (na != nb) return !na;
        return !na && scores[a] > scores[b];
    });
    order.resize(static_cast<size_t>(top));
    std::sort(order.begin(), order.end());
    for (int32_t g : order) {
        for (int64_t t = 0; t < ratio; ++t) tokens.push_back(static_cast<int32_t>(g * ratio + t));
    }
    for (int64_t t = groups * ratio; t <= pos; ++t) tokens.push_back(static_cast<int32_t>(t));
}

float softmax_block_sum(float sum, const float *p) {
    for (uint32_t group = 0; group < kKeyBlock / 32; ++group) {
        const float *g = p + 32 * group;
        float partial[4];
        for (uint32_t j = 0; j < 4; ++j) {
            float t = 0.0f;
            for (uint32_t c = 2 * j; c < 32; c += 8) {
                t = t + g[c];
                t = t + g[c + 1];
            }
            partial[j] = t;
        }
        sum = sum + ((partial[0] + partial[1]) + (partial[2] + partial[3]));
    }
    return sum;
}

void qsa_attention(const ModelShape &s, const uint16_t *q, const uint16_t *gate, const uint16_t *keys, const uint16_t *values,
                   const int32_t *tokens, size_t count, int64_t pos, uint16_t *o, AttentionTrace *trace, AttentionFunctions *own,
                   const AttentionFunctions *given) {
    const uint32_t hd = s.head_dim, per_kv = s.heads / s.kv_heads;
    size_t visited = 0;
    for (size_t i = 0; i < count; ++i) visited += i == 0 || tokens[i] / kKeyBlock != tokens[i - 1] / kKeyBlock;
    if (own) {
        own->blocks = visited;
        own->rescale.assign(s.heads * visited, 1.0f);
        own->p.assign(s.heads * visited * kKeyBlock, 0.0f);
        own->sigmoid.assign(static_cast<size_t>(s.heads) * hd, 0.0f);
    }
    if (trace) {
        trace->out.assign(static_cast<size_t>(s.heads) * hd, 0.0f);
        trace->sum.assign(s.heads, 0.0f);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float log2e = 1.4426950408889634074f;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int64_t last = pos / kKeyBlock;
    std::vector<float> out(hd), block_out(hd);
    for (uint32_t h = 0; h < s.heads; ++h) {
        const uint32_t kv = h / per_kv;
        const uint16_t *qh = q + h * hd;
        float running_max = neg_inf, sum = 0.0f;
        std::fill(out.begin(), out.end(), 0.0f);
        int64_t done = -1;
        size_t i0 = 0, entry = 0;
        for (; i0 < count; ++entry) {
            const size_t slot = h * visited + entry;
            const int64_t block = tokens[i0] / kKeyBlock;
            size_t i1 = i0;
            while (i1 < count && tokens[i1] / kKeyBlock == block) ++i1;
            float y[kKeyBlock], p[kKeyBlock];
            std::fill(y, y + kKeyBlock, neg_inf);
            float block_max = neg_inf;
            for (size_t i = i0; i < i1; ++i) {
                const uint16_t *key = keys + (static_cast<size_t>(tokens[i]) * s.kv_heads + kv) * hd;
                float score = 0.0f;
                for (uint32_t d = 0; d < hd; ++d) score = std::fmaf(val(qh[d]), val(key[d]), score);
                const float logit = (score * scale + 0.0f) * log2e;
                y[tokens[i] - block * kKeyBlock] = logit;
                block_max = std::fmax(block_max, logit);
            }
            const float new_max = std::fmax(running_max, block_max);
            float rescale = 1.0f;
            if (running_max < new_max) {
                rescale = given ? given->rescale[slot] : exp2_ref(running_max - new_max);
                sum = sum * rescale;
            }
            const float shift = new_max == neg_inf ? 0.0f : new_max;
            running_max = new_max;
            for (uint32_t c = 0; c < kKeyBlock; ++c) p[c] = given ? given->p[slot * kKeyBlock + c] : exp2_ref(y[c] - shift);
            if (own) {
                own->rescale[slot] = rescale;
                memcpy(own->p.data() + slot * kKeyBlock, p, sizeof p);
            }
            sum = softmax_block_sum(sum, p);
            std::fill(block_out.begin(), block_out.end(), 0.0f);
            for (size_t i = i0; i < i1; ++i) {
                const uint16_t *value = values + (static_cast<size_t>(tokens[i]) * s.kv_heads + kv) * hd;
                const float prob = rnd(p[tokens[i] - block * kKeyBlock]);
                for (uint32_t d = 0; d < hd; ++d) block_out[d] = std::fmaf(prob, val(value[d]), block_out[d]);
            }
            const bool first = block == 0, final = block == last;
            const float a = 1.0f / (sum == 0.0f ? 1.0f : sum);
            for (uint32_t d = 0; d < hd; ++d) {
                if (!final) out[d] = first ? block_out[d] : std::fmaf(rescale, out[d], block_out[d]);
                else if (first) out[d] = a * block_out[d];
                else out[d] = std::fmaf(a, block_out[d], (a * rescale) * out[d]);
            }
            done = block;
            i0 = i1;
        }
        if (done < last) {
            // No selected token in the last block: it only applies the normalization.
            const float a = 1.0f / (sum == 0.0f ? 1.0f : sum);
            for (uint32_t d = 0; d < hd; ++d) out[d] = std::fmaf(a, 0.0f, (a * 1.0f) * out[d]);
        }
        if (trace) {
            memcpy(trace->out.data() + static_cast<size_t>(h) * hd, out.data(), hd * sizeof(float));
            trace->sum[h] = sum;
        }
        for (uint32_t d = 0; d < hd; ++d) {
            const float sig = given ? given->sigmoid[h * hd + d] : sigmoid_ref(val(gate[h * hd + d]));
            if (own) own->sigmoid[h * hd + d] = sig;
            o[h * hd + d] = word(rnd(out[d]) * rnd(sig));
        }
    }
}

void qsa_attention_eager(const ModelShape &s, const uint16_t *q, const uint16_t *gate, const uint16_t *keys, const uint16_t *values,
                         const int32_t *tokens, size_t count, uint16_t *o) {
    const uint32_t hd = s.head_dim, per_kv = s.heads / s.kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> logits(count), acc(hd);
    for (uint32_t h = 0; h < s.heads; ++h) {
        const uint32_t kv = h / per_kv;
        const uint16_t *qh = q + h * hd;
        float top = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < count; ++i) {
            const uint16_t *key = keys + (static_cast<size_t>(tokens[i]) * s.kv_heads + kv) * hd;
            float lanes[32];
            for (uint32_t l = 0; l < 32; ++l) {
                float sum = 0.0f;
                for (uint32_t d = l; d < hd; d += 32) sum = sum + val(qh[d]) * val(key[d]);
                lanes[l] = sum;
            }
            logits[i] = rnd(rnd(tree_sum32(lanes)) * scale);
            top = std::fmax(top, logits[i]);
        }
        float threads[256];
        for (uint32_t t = 0; t < 256; ++t) {
            float sum = 0.0f;
            for (size_t i = t; i < count; i += 256) {
                logits[i] = exp_ref(logits[i] - top);
                sum = sum + logits[i];
            }
            threads[t] = sum;
        }
        const float total = block_sum(threads, 256);
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (size_t i = 0; i < count; ++i) {
            const uint16_t *value = values + (static_cast<size_t>(tokens[i]) * s.kv_heads + kv) * hd;
            const float prob = rnd(logits[i] / total);
            for (uint32_t d = 0; d < hd; ++d) acc[d] = acc[d] + prob * val(value[d]);
        }
        for (uint32_t d = 0; d < hd; ++d) o[h * hd + d] = word(rnd(acc[d]) * rnd(sigmoid_ref(val(gate[h * hd + d]))));
    }
}

// ---- N-gram (PLE) update

void ple_update(const ModelShape &s, uint16_t *x, const uint16_t *key, const uint16_t *val_in, const uint16_t *norm_key,
                const uint16_t *norm_query, const uint16_t *norm_conv, const uint16_t *conv_w, uint16_t *ring, int64_t pos,
                PleTrace *trace, const PleTrace *given, uint32_t ring_rows) {
    const uint32_t dim = s.hidden, all = s.streams * dim;
    if (trace) trace->conv.assign(all, 0.0f), trace->silu.assign(all, 0.0f);
    const float inv_sqrt = 1.0f / static_cast<float>(std::sqrt(static_cast<double>(dim)));
    std::vector<uint16_t> gated(all);
    uint16_t *u = ring + static_cast<size_t>(pos % ring_rows) * all;
    for (uint32_t st = 0; st < s.streams; ++st) {
        const uint16_t *ks = key + st * dim, *xs = x + st * dim;
        const float own_rk = inv_rms(column_sum(dim, [&](uint32_t c) { return val(ks[c]) * val(ks[c]); }), dim, s.eps);
        const float own_rq = inv_rms(column_sum(dim, [&](uint32_t c) { return val(xs[c]) * val(xs[c]); }), dim, s.eps);
        const float rk = given ? given->inv_rms_key[st] : own_rk, rq = given ? given->inv_rms_query[st] : own_rq;
        const float dot = column_sum(dim, [&](uint32_t c) {
            const float kn = rnd((val(ks[c]) * rk) * (1.0f + val(norm_key[st * dim + c])));
            const float qn = rnd((val(xs[c]) * rq) * (1.0f + val(norm_query[st * dim + c])));
            return rnd(kn * qn);
        });
        const float g = rnd(rnd(dot) * inv_sqrt);
        const float sign = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
        const float own_sigmoid = sigmoid_ref(rnd(std::sqrt(std::fmax(std::fabs(g), rnd(1e-6f)))) * sign);
        const float gate = rnd(given ? given->sigmoid[st] : own_sigmoid);
        if (trace) trace->dot[st] = dot, trace->g[st] = word(g), trace->gate[st] = word(gate);
        uint16_t *vs = gated.data() + st * dim;
        for (uint32_t c = 0; c < dim; ++c) vs[c] = word(gate * val(val_in[c]));
        const float own_ru = inv_rms(column_sum(dim, [&](uint32_t c) { return val(vs[c]) * val(vs[c]); }), dim, s.eps);
        const float ru = given ? given->inv_rms_gated[st] : own_ru;
        if (trace) {
            trace->inv_rms_key[st] = own_rk, trace->inv_rms_query[st] = own_rq, trace->inv_rms_gated[st] = own_ru;
            trace->sigmoid[st] = own_sigmoid;
        }
        for (uint32_t c = 0; c < dim; ++c) u[st * dim + c] = word((val(vs[c]) * ru) * (1.0f + val(norm_conv[st * dim + c])));
    }
    for (uint32_t c = 0; c < all; ++c) {
        float a = 0.0f;
        for (uint32_t tap = 0; tap < kConvTaps; ++tap) {
            const int64_t p = pos - static_cast<int64_t>(kConvTaps - 1 - tap) * kPleDilation;
            const float uv = p < 0 ? 0.0f : val(ring[static_cast<size_t>(p % ring_rows) * all + c]);
            a = std::fmaf(uv, val(conv_w[c * kConvTaps + tap]), a);
        }
        const float own_silu = silu_ref(rnd(a));
        if (trace) trace->conv[c] = a, trace->silu[c] = own_silu;
        const float act = rnd(given ? given->silu[c] : own_silu);
        x[c] = word(val(x[c]) + rnd(val(gated[c]) + act));
    }
}

}  // namespace stbl::models::qwen4_moe::metal::reference
