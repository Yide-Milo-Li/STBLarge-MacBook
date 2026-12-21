// DeepSeek-V4.1 prefill's residual stream, a third unit beside pf_hbin.cu and pf_fold2.cu, whose kernels stay as they are (their helpers used
// here are copied); every output bit the same as theirs.
//  - k_pf_pre_norm16n (STBL_PF_PARTS N): pf_hbin.cu k_pf_pre_norm16 without the store of hc_pre's own output.
// A compile unit of its own, linked last; the decode path never calls it.
#include "ops/common.cuh"

namespace {

// pf_hbin.cu's: kernels_fused.cu quant8_warp, norm_r and hc_pre_norm_block with x read as BF16.
__device__ __forceinline__ float bi_quant8_warp(float v) {
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    return bf16r(e4m3_round(fminf(fmaxf(v / s, -448.f), 448.f)) * s);
}
template <int PER>
__device__ __forceinline__ float bi_norm_r(const float (&v)[PER], int dim, float eps) {
    __shared__ float part[32];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < PER; k++)
        if (threadIdx.x + 256 * k < dim) s += v[k] * v[k];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) part[0] = t;
    }
    __syncthreads();
    return rsqrtf(part[0] / dim + eps);
}
// STBL_PF_PARTS N: pf_hbin.cu k_pf_pre_norm16 (its body as it is) without t0's store: nothing reads hc_pre's output after this kernel (its values go on
// in registers, and pf_front's next writer of t0 comes before any reader).
template <int PER, int HC>
__global__ void __launch_bounds__(256) k_pf_pre_norm16n(float *out, float *q, const __nv_bfloat16 *x, const float *pre, const float *weight, int hc, int dim,
                                                       float eps) {
    pdl_wait();
    const int p = blockIdx.x;
    out += (size_t)p * dim, x += (size_t)p * hc * dim, pre += p * hc;
    if (q) q += (size_t)p * dim;
    float v[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int d = threadIdx.x + 256 * k;
        v[k] = 0.f;
        if (d < dim) {
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < HC; j++) s = __fadd_rn(s, __fmul_rn(pre[j], __bfloat162float(x[(size_t)j * dim + d])));
            v[k] = bf16r(s);
        }
    }
    float wt[PER];  // the weights in flight during the reduction
#pragma unroll
    for (int k = 0; k < PER; k++) wt[k] = threadIdx.x + 256 * k < dim ? weight[threadIdx.x + 256 * k] : 0.f;
    const float r = bi_norm_r<PER>(v, dim, eps);
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        if (i < dim) {
            const float o = bf16r(wt[k] * (v[k] * r));
            out[i] = o;
            if (q) q[i] = bi_quant8_warp(o);
        }
    }
}

}  // namespace

extern "C" {

// STBL_PF_PARTS N: stbl_pf_pre_norm16 without t0 (every other output bit the same). 0 (nothing queued): a shape it does not take (the same).
int stbl_pf_pre_norm16n(float *out, float *q, const void *x, const float *pre, const float *weight, int hc, int dim, float eps, int n, cudaStream_t st) {
    if (hc != 4 || dim % 256 || n <= 0) return 0;
    const __nv_bfloat16 *xb = (const __nv_bfloat16 *)x;
    switch (dim / 256) {
        case 2: launch(k_pf_pre_norm16n<2, 4>, n, 256, 0, st, out, q, xb, pre, weight, hc, dim, eps); return 1;
        case 5: launch(k_pf_pre_norm16n<5, 4>, n, 256, 0, st, out, q, xb, pre, weight, hc, dim, eps); return 1;
        case 20: launch(k_pf_pre_norm16n<20, 4>, n, 256, 0, st, out, q, xb, pre, weight, hc, dim, eps); return 1;
    }
    return 0;
}

}  // extern "C"
