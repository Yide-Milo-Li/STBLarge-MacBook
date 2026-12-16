#pragma once

#include <stddef.h>
#include <stdint.h>

#include <vector>

namespace stbl::metal::compute {

float bf16_to_f32(uint16_t bits);

uint16_t f32_to_bf16_rne(float x);

uint32_t f32_bits(float x);

float f32_from_bits(uint32_t u);

bool bf16_is_finite(uint16_t b);

uint32_t ulp_diff_f32(float a, float b);

// Host vs. device SiLU and sigmoid only. Count zero distance when both values are
// zero or subnormal. Same-device comparisons use the raw bits.
uint32_t ulp_diff_f32_flushed(float device, float host);

// How far a device's exp may leave a SiLU or a sigmoid from the host's, in FP32 ULP, before the
// rounding that follows it. See docs/metal/numerical-contract.md for the underflow checks.
constexpr uint32_t kExpMaxUlp = 3;

// Ordered BF16 GEMV reference:
// Per row: 32 FP32 accumulators (c % 32), explicit std::fmaf in increasing column order
// per residue mod 32, then XOR butterfly at distances 16, 8, 4, 2, 1.
void gemv_bf16_ref(const uint16_t *w_bf16,
                   int32_t rows,
                   int32_t k,
                   const uint16_t *x_bf16,
                   float *out_f32,
                   uint16_t *out_bf16);

struct Fp64Diagnostic {
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    double l2_rel_err = 0.0;
    int32_t max_abs_row = 0;
    int32_t max_rel_row = 0;
    uint32_t nonfinite_count = 0;
};

Fp64Diagnostic gemv_bf16_fp64_diag(const uint16_t *w_bf16,
                                   int32_t rows,
                                   int32_t k,
                                   const uint16_t *x_bf16,
                                   const float *got_f32);

// Rounded SwiGLU reference, preserving FP32 subnormals on the host. The device may
// flush a gate, SiLU value or product to signed zero, even in safe math mode.
// silu_f32 = g / (1 + exp(-g)) in FP32, rounded to BF16, multiplied by u in FP32, rounded to BF16.
void swiglu_bf16_ref(const uint16_t *gate_up_bf16,
                     int32_t inter,
                     uint16_t *mid_bf16,
                     float *mid_f32_opt,
                     float *silu_f32_opt);

double silu_fp64(uint16_t g_bits);

// Weighted sum reference, the arithmetic of WeightedSumView (types.h): per element, term t is
// bf16(input[t] * bf16(weights[t])), added to FP32 accumulator t % 4 in order of t, each
// accumulator starting at +0.0; the sum is ((a0 + a1) + a2) + a3, rounded once to BF16.
// Input t and term t start input_stride_elems and terms_stride_elems after their predecessors
// (0 packs vectors back to back with stride `dim`, matching WeightedSumView).
// Under the default IEEE-754 floating-point environment, host arithmetic preserves FP32
// subnormals; Metal (MTLMathModeSafe) matches bit for bit when inputs, rounded weights,
// products, and intermediate/final sums stay in the normal FP32 domain or exact zero, and may
// flush FP32 subnormal inputs, products, or sums (0 < |x| < 2^-126) to signed zero (FTZ/DAZ).
void weighted_sum_bf16_ref(const uint16_t *inputs_bf16,
                           size_t input_stride_elems,
                           uint32_t count,
                           int32_t dim,
                           const float *weights,
                           uint16_t *sum_bf16,
                           float *sum_f32_opt,
                           uint16_t *terms_bf16_opt,
                           size_t terms_stride_elems);

// The end of the MoE sublayer, the arithmetic of CombineView (types.h): sig = 1 / (1 + exp(-s))
// in FP32, gated[d] = bf16(bf16(sig) * shared[d]), out[d] = bf16(routed[d] + gated[d]).
// routed_bf16_opt and out_bf16_opt go together; every output may be null.
// A device's exp is a few ULP from the host's, and for a few gates that moves bf16(sig) to the
// next word and every gated value with it. With sig_anchor_opt the rounding starts from that
// FP32 sigmoid, the one a device traced, instead of the host's own: the reference then pins
// everything computed from the sigmoid exactly, and the sigmoid itself is checked by distance
// (kExpMaxUlp). sig_f32_opt receives the host's own sigmoid either way.
void moe_combine_ref(uint16_t gate_bf16,
                     const uint16_t *shared_bf16,
                     const uint16_t *routed_bf16_opt,
                     int32_t dim,
                     uint16_t *out_bf16_opt,
                     uint16_t *gated_bf16_opt,
                     float *sig_f32_opt,
                     const float *sig_anchor_opt = nullptr);

double sigmoid_fp64(uint16_t s_bits);

std::vector<uint16_t> make_dense_bf16_vec(size_t n, uint64_t seed, float scale = 1.0f);

}  // namespace stbl::metal::compute
