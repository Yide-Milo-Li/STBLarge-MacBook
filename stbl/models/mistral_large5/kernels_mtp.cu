// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// Follows Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca, Copyright contributors to the vLLM project),
// Apache License 2.0: the RMSNorm arithmetic of its vllm_c ops (csrc/layernorm_kernels.cu), rewritten in CUDA for this engine;
// this file is distributed under AGPL-3.0 with the rest of the repository.
// NemoChonk-Nano's RMSNorm modules: the trunk's latent norm (routed_expert_norm: recipe.cu expert_combine, prefill.cu pf_combine)
// and the MTP draft head's norms (models/mistral_large5/mtp.cu). The fork serves this model with compilation off
// (VLLM_USE_BREAKABLE_CUDAGRAPH), so each RMSNorm module runs as the vllm_c kernel: rms_norm takes a BF16 row x and writes
// bf16(x r w) (r = rsqrt(sum x^2 / D + eps), the products in fp32, one rounding); fused_add_rms_norm first rounds the sum of its
// input and residual to BF16, keeps that as the new residual and normalizes it the same way. ref/run_ref_nemochonk.py rms_vllm
// writes the same. rin 0 (STBL_ML5_MTP_INDUCTOR, a check): the Inductor form, inputs and sums not rounded first. The sum of
// squares is added in this file's order. A compile unit.
#include "models/mistral_large5/kernels.h"
#include "ops/common.cuh"

namespace {

__device__ __forceinline__ float block_sum_m(float v, float *sh) {  // every thread gets the total (blockDim.x a multiple of 32)
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t += sh[i];
    return t;
}

// block j: row j. s = a (+ b) (+ c), each sum rounded to BF16 when rin (a alone: bf16(a)); res (if given) = s; out = the norm of s.
// D at most 256 * kPer.
constexpr int kPer = 16;
__global__ void k_rmsn(float *out, int ldo, float *res, const float *a, int lda, const float *b, const float *c, const float *w,
                       float eps, int D, int rin) {
    pdl_wait();
    __shared__ float sh[32];
    const int j = blockIdx.x;
    float v[kPer];
    float ss = 0.f;
    int q = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, q++) {
        float x = a[(size_t)j * lda + d];
        if (rin) x = bf16r(x);
        if (b) {
            x = __fadd_rn(x, b[(size_t)j * D + d]);
            if (rin) x = bf16r(x);
        }
        if (c) {
            x = __fadd_rn(x, c[(size_t)j * D + d]);
            if (rin) x = bf16r(x);
        }
        v[q] = x;
        ss = __fmaf_rn(x, x, ss);
    }
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(block_sum_m(ss, sh), (float)D), eps));
    q = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, q++) {
        if (res) res[(size_t)j * D + d] = v[q];
        out[(size_t)j * ldo + d] = bf16r(__fmul_rn(__fmul_rn(v[q], r), w[d]));
    }
}

}  // namespace

extern "C" {

void stbl_ml5_rmsn(float *out, int ldo, const float *x, int ldx, const float *w, float eps, int D, int n, int rin, cudaStream_t st) {
    if (D > 256 * kPer) throw std::runtime_error("stbl_ml5_rmsn: row too wide");
    launch(k_rmsn, n, 256, 0, st, out, ldo, (float *)nullptr, x, ldx, (const float *)nullptr, (const float *)nullptr, w, eps, D, rin);
}
void stbl_ml5_add_rmsn(float *out, float *res, const float *a, const float *b, const float *c, const float *w, float eps, int D, int n,
                       int rin, cudaStream_t st) {
    if (D > 256 * kPer) throw std::runtime_error("stbl_ml5_add_rmsn: row too wide");
    launch(k_rmsn, n, 256, 0, st, out, D, res, a, D, b, c, w, eps, D, rin);
}

}  // extern "C"
