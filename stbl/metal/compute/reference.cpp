#pragma STDC FP_CONTRACT OFF

#include "metal/compute/reference.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stbl::metal::compute {

namespace {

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

}  // namespace

float bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

uint32_t f32_bits(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

float f32_from_bits(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

bool bf16_is_finite(uint16_t b) {
    return (b & 0x7f80u) != 0x7f80u;
}

uint32_t ulp_diff_f32(float a, float b) {
    const uint32_t ua = f32_bits(a);
    const uint32_t ub = f32_bits(b);
    if (ua == ub) return 0;
    if ((ua & 0x7fffffffu) > 0x7f800000u || (ub & 0x7fffffffu) > 0x7f800000u) {
        return 0xffffffffu;
    }
    if ((ua >> 31) != (ub >> 31)) {
        if ((ua & 0x7fffffffu) == 0 && (ub & 0x7fffffffu) == 0) return 0;
        return 0xffffffffu;
    }
    return ua > ub ? (ua - ub) : (ub - ua);
}

uint32_t ulp_diff_f32_flushed(float device, float host) {
    const uint32_t exponent = 0x7f800000u;
    if ((f32_bits(device) & exponent) == 0u && (f32_bits(host) & exponent) == 0u) return 0;
    return ulp_diff_f32(device, host);
}

void gemv_bf16_ref(const uint16_t *w_bf16,
                   int32_t rows,
                   int32_t k,
                   const uint16_t *x_bf16,
                   float *out_f32,
                   uint16_t *out_bf16) {
    for (int32_t r = 0; r < rows; ++r) {
        float acc[32] = {};
        const uint16_t *w_row = w_bf16 + static_cast<size_t>(r) * static_cast<size_t>(k);
        for (int32_t c = 0; c < k; ++c) {
            const float xv = bf16_to_f32(x_bf16[c]);
            const float wv = bf16_to_f32(w_row[c]);
            acc[c & 31] = std::fmaf(xv, wv, acc[c & 31]);
        }
        for (int delta : {16, 8, 4, 2, 1}) {
            float next[32];
            for (int l = 0; l < 32; ++l) {
                next[l] = acc[l] + acc[l ^ delta];
            }
            memcpy(acc, next, sizeof(acc));
        }
        const float out = acc[0];
        if (out_f32) out_f32[r] = out;
        if (out_bf16) out_bf16[r] = f32_to_bf16_rne(out);
    }
}

Fp64Diagnostic gemv_bf16_fp64_diag(const uint16_t *w_bf16,
                                   int32_t rows,
                                   int32_t k,
                                   const uint16_t *x_bf16,
                                   const float *got_f32) {
    Fp64Diagnostic d;
    double err_sq_sum = 0.0;
    double ref_sq_sum = 0.0;
    for (int32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        const uint16_t *w_row = w_bf16 + static_cast<size_t>(r) * static_cast<size_t>(k);
        for (int32_t c = 0; c < k; ++c) {
            acc += static_cast<double>(bf16_to_f32(x_bf16[c])) * static_cast<double>(bf16_to_f32(w_row[c]));
        }
        const double got = static_cast<double>(got_f32[r]);
        if (!std::isfinite(got) || !std::isfinite(acc)) {
            d.nonfinite_count++;
            continue;
        }
        const double abs_err = std::abs(got - acc);
        const double denom = std::max(std::abs(acc), 1e-12);
        const double rel_err = abs_err / denom;
        if (abs_err > d.max_abs_err) {
            d.max_abs_err = abs_err;
            d.max_abs_row = r;
        }
        if (rel_err > d.max_rel_err) {
            d.max_rel_err = rel_err;
            d.max_rel_row = r;
        }
        err_sq_sum += abs_err * abs_err;
        ref_sq_sum += acc * acc;
    }
    d.l2_rel_err = std::sqrt(err_sq_sum / std::max(ref_sq_sum, 1e-30));
    return d;
}

void swiglu_bf16_ref(const uint16_t *gate_up_bf16,
                     int32_t inter,
                     uint16_t *mid_bf16,
                     float *mid_f32_opt,
                     float *silu_f32_opt) {
    for (int32_t i = 0; i < inter; ++i) {
        const float g = bf16_to_f32(gate_up_bf16[i]);
        const float u = bf16_to_f32(gate_up_bf16[static_cast<size_t>(inter) + static_cast<size_t>(i)]);
        const float silu_raw = g / (1.0f + std::exp(-g));
        const uint16_t silu_b = f32_to_bf16_rne(silu_raw);
        const float prod_raw = bf16_to_f32(silu_b) * u;
        const uint16_t mid_b = f32_to_bf16_rne(prod_raw);
        if (silu_f32_opt) silu_f32_opt[i] = silu_raw;
        if (mid_f32_opt) mid_f32_opt[i] = prod_raw;
        if (mid_bf16) mid_bf16[i] = mid_b;
    }
}

double silu_fp64(uint16_t g_bits) {
    const double g = static_cast<double>(bf16_to_f32(g_bits));
    return g / (1.0 + std::exp(-g));
}

void weighted_sum_bf16_ref(const uint16_t *inputs_bf16,
                           size_t input_stride_elems,
                           uint32_t count,
                           int32_t dim,
                           const float *weights,
                           uint16_t *sum_bf16,
                           float *sum_f32_opt,
                           uint16_t *terms_bf16_opt,
                           size_t terms_stride_elems) {
    if (dim <= 0 || count == 0) return;
    const size_t dim_u = static_cast<size_t>(dim);
    const size_t in_stride = input_stride_elems != 0 ? input_stride_elems : dim_u;
    const size_t out_terms_stride = terms_stride_elems != 0 ? terms_stride_elems : dim_u;
    for (size_t d = 0; d < dim_u; ++d) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t t = 0; t < count; ++t) {
            const float y = bf16_to_f32(inputs_bf16[static_cast<size_t>(t) * in_stride + d]);
            const float w = bf16_to_f32(f32_to_bf16_rne(weights[t]));
            const uint16_t term = f32_to_bf16_rne(y * w);
            if (terms_bf16_opt) terms_bf16_opt[static_cast<size_t>(t) * out_terms_stride + d] = term;
            acc[t & 3u] = acc[t & 3u] + bf16_to_f32(term);
        }
        float v = acc[0];
        v = v + acc[1];
        v = v + acc[2];
        v = v + acc[3];
        if (sum_f32_opt) sum_f32_opt[d] = v;
        if (sum_bf16) sum_bf16[d] = f32_to_bf16_rne(v);
    }
}

void moe_combine_ref(uint16_t gate_bf16,
                     const uint16_t *shared_bf16,
                     const uint16_t *routed_bf16_opt,
                     int32_t dim,
                     uint16_t *out_bf16_opt,
                     uint16_t *gated_bf16_opt,
                     float *sig_f32_opt,
                     const float *sig_anchor_opt) {
    const float s = bf16_to_f32(gate_bf16);
    const float sig_raw = 1.0f / (1.0f + std::exp(-s));
    const float sig = bf16_to_f32(f32_to_bf16_rne(sig_anchor_opt ? *sig_anchor_opt : sig_raw));
    if (sig_f32_opt) *sig_f32_opt = sig_raw;
    for (int32_t d = 0; d < dim; ++d) {
        const uint16_t gated = f32_to_bf16_rne(sig * bf16_to_f32(shared_bf16[d]));
        if (gated_bf16_opt) gated_bf16_opt[d] = gated;
        if (routed_bf16_opt && out_bf16_opt) {
            out_bf16_opt[d] = f32_to_bf16_rne(bf16_to_f32(routed_bf16_opt[d]) + bf16_to_f32(gated));
        }
    }
}

double sigmoid_fp64(uint16_t s_bits) {
    const double s = static_cast<double>(bf16_to_f32(s_bits));
    return 1.0 / (1.0 + std::exp(-s));
}

std::vector<uint16_t> make_dense_bf16_vec(size_t n, uint64_t seed, float scale) {
    SplitMix64 rng(seed);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        const double u = rng.uniform01() * 2.0 - 1.0;
        const float mag = static_cast<float>(u * static_cast<double>(scale));
        uint16_t b = f32_to_bf16_rne(mag);
        if (!bf16_is_finite(b)) b = 0x3f80u;
        out[i] = b;
    }
    return out;
}

}  // namespace stbl::metal::compute
