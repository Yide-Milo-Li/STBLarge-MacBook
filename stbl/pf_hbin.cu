// STBL_PF_PARTS B and R (core/pf_fast.cu kPfpStream16, kPfpIn16): the DeepSeek-V4.1 recipe's residual stream read from its BF16 copy hb
// instead of an FP32 copy of the same values (models/deepseek_v41/prefill_dense.cu). hc_post's outputs are BF16 values (bf16r), so the FP32
// stream and hb hold the same numbers and BF16 -> FP32 is exact: every kernel here is the kernel it stands for with only the type of what it
// reads (and what it leaves out) changed, the same expressions in the same order.
//  - k_pf_hcf16: ops/pf_hcfold.cu k_pf_hcf<false> (the attention side's fold) on x read as BF16; copy (R) stores x's rows as they are, for the
//    FFN side's fold (which overwrites hb with the FFN side's stream before it reads all of the layer input's copies).
//  - k_pf_hbf16<RES16, OUT>: pf_hbfold.cu k_pf_hbf (the FFN side's fold, hb written) with the residual read as BF16 (RES16: R's copy) or FP32,
//    and the FP32 stream out written only when OUT (B leaves it out: the FFN side's norm reads hb).
//  - k_pf_pre_norm16: models/deepseek_v41/kernels_fused.cu k_hc_pre_norm (hc_pre, RMSNorm and, if q, the FP8 quantization; stbl_pff_pre_norm's
//    fused kernel) on x read as BF16.
// A compile unit of its own, linked after everything else (Makefile: PF_PARTS_LAST); nothing else calls its kernels, and the decode path never does.
#include "ops/common.cuh"

namespace {

constexpr int kBiP = 4;     // positions a CTA (pf_hcfold.cu kHfP)
constexpr int kBiC = 1024;  // columns a CTA (kHfC)
constexpr int kBiMix = 24;  // (2 + hc) hc with hc 4
constexpr int kBiS = kBiMix + 1;

// k_pf_hcf<false> with x [n_pos][hc * dim] read as BF16; copy (not null): x's values stored into copy [n_pos][hc * dim] as they are.
__global__ void __launch_bounds__(256) k_pf_hcf16(float *partial, __nv_bfloat16 *copy, const __nv_bfloat16 *x, const float *fn, int dim, int n_pos) {
    pdl_wait();
    constexpr int hc = 4;
    const int n = hc * dim, chunks = n / kBiC, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int p0 = blockIdx.y * kBiP;
    __shared__ float red[8][kBiP * kBiS];
    float acc[kBiP][kBiS];
#pragma unroll
    for (int p = 0; p < kBiP; p++)
#pragma unroll
        for (int m = 0; m < kBiS; m++) acc[p][m] = 0.f;
#pragma unroll
    for (int k = 0; k < kBiC / 256; k++) {
        const int col = blockIdx.x * kBiC + k * 256 + threadIdx.x;
        float w[kBiMix];
#pragma unroll
        for (int m = 0; m < kBiMix; m++) w[m] = fn[(size_t)m * n + col];
#pragma unroll
        for (int p = 0; p < kBiP; p++) {
            const int pos = p0 + p;
            if (pos >= n_pos) break;
            const __nv_bfloat16 xb = x[(size_t)pos * n + col];
            if (copy) copy[(size_t)pos * n + col] = xb;
            const float v = __bfloat162float(xb);
#pragma unroll
            for (int m = 0; m < kBiMix; m++) acc[p][m] = fmaf(v, w[m], acc[p][m]);
            acc[p][kBiMix] = fmaf(v, v, acc[p][kBiMix]);
        }
    }
#pragma unroll
    for (int p = 0; p < kBiP; p++)
#pragma unroll
        for (int m = 0; m < kBiS; m++) {
            const float s = warp_sum(acc[p][m]);
            if (lane == 0) red[warp][p * kBiS + m] = s;
        }
    __syncthreads();
    if (threadIdx.x < kBiP * kBiS) {
        const int p = threadIdx.x / kBiS, m = threadIdx.x % kBiS;
        if (p0 + p < n_pos) {
            float s = 0.f;
            for (int w8 = 0; w8 < 8; w8++) s += red[w8][threadIdx.x];
            partial[((size_t)(p0 + p) * chunks + blockIdx.x) * kBiS + m] = s;
        }
    }
}

// k_pf_hbf with the residual res [n_pos][hc][dim] read as BF16 (RES16: res16) or FP32 (res); out written only when OUT.
template <bool RES16, bool OUT>
__global__ void __launch_bounds__(256) k_pf_hbf16(float *partial, float *out, __nv_bfloat16 *hb, const float *x, const __nv_bfloat16 *res16,
                                                  const float *res, const float *post, const float *comb, const float *fn, int dim, int n_pos) {
    pdl_wait();
    constexpr int hc = 4;
    const int n = hc * dim, chunks = n / kBiC, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int p0 = blockIdx.y * kBiP;
    __shared__ float red[8][kBiP * kBiS];
    float acc[kBiP][kBiS];
#pragma unroll
    for (int p = 0; p < kBiP; p++)
#pragma unroll
        for (int m = 0; m < kBiS; m++) acc[p][m] = 0.f;
#pragma unroll
    for (int k = 0; k < kBiC / 256; k++) {
        const int col = blockIdx.x * kBiC + k * 256 + threadIdx.x;
        float w[kBiMix];
#pragma unroll
        for (int m = 0; m < kBiMix; m++) w[m] = fn[(size_t)m * n + col];
#pragma unroll
        for (int p = 0; p < kBiP; p++) {
            const int pos = p0 + p;
            if (pos >= n_pos) break;
            const int j = col / dim, d = col % dim;
            const float *cb = comb + (size_t)pos * hc * hc;
            float s = 0.f;
            for (int a = 0; a < hc; a++) {
                const float r = RES16 ? __bfloat162float(res16[(size_t)pos * n + (size_t)a * dim + d]) : res[(size_t)pos * n + (size_t)a * dim + d];
                s = __fadd_rn(s, __fmul_rn(cb[a * hc + j], r));
            }
            const float v = bf16r(__fadd_rn(__fmul_rn(post[(size_t)pos * hc + j], x[(size_t)pos * dim + d]), s));
            if (OUT) out[(size_t)pos * n + col] = v;
            hb[(size_t)pos * n + col] = __float2bfloat16_rn(v);
#pragma unroll
            for (int m = 0; m < kBiMix; m++) acc[p][m] = fmaf(v, w[m], acc[p][m]);
            acc[p][kBiMix] = fmaf(v, v, acc[p][kBiMix]);
        }
    }
#pragma unroll
    for (int p = 0; p < kBiP; p++)
#pragma unroll
        for (int m = 0; m < kBiS; m++) {
            const float s = warp_sum(acc[p][m]);
            if (lane == 0) red[warp][p * kBiS + m] = s;
        }
    __syncthreads();
    if (threadIdx.x < kBiP * kBiS) {
        const int p = threadIdx.x / kBiS, m = threadIdx.x % kBiS;
        if (p0 + p < n_pos) {
            float s = 0.f;
            for (int w8 = 0; w8 < 8; w8++) s += red[w8][threadIdx.x];
            partial[((size_t)(p0 + p) * chunks + blockIdx.x) * kBiS + m] = s;
        }
    }
}

// k_pf_hcf_fin: position blockIdx.x's chunks in order into part [position][65].
__global__ void k_pf_bif_fin(float *part, const float *partial, int chunks) {
    pdl_wait();
    const int m = threadIdx.x;
    if (m >= kBiS) return;
    const float *q = partial + (size_t)blockIdx.x * chunks * kBiS + m;
    float s = 0.f;
    for (int c = 0; c < chunks; c++) s += q[(size_t)c * kBiS];
    part[(size_t)blockIdx.x * 65 + m] = s;
}

// kernels_fused.cu quant8_warp, norm_r and hc_pre_norm_block with x read as BF16.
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
template <int PER, int HC>
__global__ void __launch_bounds__(256) k_pf_pre_norm16(float *out, float *q, float *t0, const __nv_bfloat16 *x, const float *pre, const float *weight,
                                                      int hc, int dim, float eps) {
    pdl_wait();
    const int p = blockIdx.x;
    out += (size_t)p * dim, t0 += (size_t)p * dim, x += (size_t)p * hc * dim, pre += p * hc;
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
#pragma unroll
    for (int k = 0; k < PER; k++)
        if (threadIdx.x + 256 * k < dim) t0[threadIdx.x + 256 * k] = v[k];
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

// STBL_PF_PARTS R: stbl_pf_hcf with x [n_pos][hc * dim] as BF16 (res null); copy (not null): x's rows stored there as they are. partial:
// stbl_pf_hcf_bytes of scratch. 0 (nothing queued): a shape it does not take (stbl_pf_hcf's).
int stbl_pf_hcf16(float *part, float *partial, void *copy, const void *x, const float *fn, int hc, int dim, int n_pos, cudaStream_t st) {
    if (hc != 4 || (hc * dim) % kBiC || n_pos <= 0 || !x) return 0;
    const dim3 grid((unsigned)(hc * dim / kBiC), (unsigned)((n_pos + kBiP - 1) / kBiP));
    launch(k_pf_hcf16, grid, 256, 0, st, partial, (__nv_bfloat16 *)copy, (const __nv_bfloat16 *)x, fn, dim, n_pos);
    launch(k_pf_bif_fin, n_pos, 32, 0, st, part, (const float *)partial, hc * dim / kBiC);
    return 1;
}

// STBL_PF_PARTS B / R: stbl_pf_hcf_hb with the residual read from res16 (BF16, R) or res (FP32; exactly one given) and out (FP32) written
// only when not null (B: null). 0 (nothing queued): a shape it does not take.
int stbl_pf_hbf16(float *part, float *partial, float *out, void *hb, const float *x, const void *res16, const float *res, const float *post,
                  const float *comb, const float *fn, int hc, int dim, int n_pos, cudaStream_t st) {
    if (hc != 4 || (hc * dim) % kBiC || n_pos <= 0 || !hb || !res16 == !res) return 0;
    const dim3 grid((unsigned)(hc * dim / kBiC), (unsigned)((n_pos + kBiP - 1) / kBiP));
    const __nv_bfloat16 *r16 = (const __nv_bfloat16 *)res16;
    __nv_bfloat16 *h = (__nv_bfloat16 *)hb;
    if (r16 && out) launch(k_pf_hbf16<true, true>, grid, 256, 0, st, partial, out, h, x, r16, res, post, comb, fn, dim, n_pos);
    else if (r16) launch(k_pf_hbf16<true, false>, grid, 256, 0, st, partial, out, h, x, r16, res, post, comb, fn, dim, n_pos);
    else if (out) launch(k_pf_hbf16<false, true>, grid, 256, 0, st, partial, out, h, x, r16, res, post, comb, fn, dim, n_pos);
    else launch(k_pf_hbf16<false, false>, grid, 256, 0, st, partial, out, h, x, r16, res, post, comb, fn, dim, n_pos);
    launch(k_pf_bif_fin, n_pos, 32, 0, st, part, (const float *)partial, hc * dim / kBiC);
    return 1;
}

// STBL_PF_PARTS B / R: stbl_hc_pre_norm (stbl_pff_pre_norm's fused kernel) with x [n][hc][dim] read as BF16. 0 (nothing queued): a shape
// it does not take (stbl_hc_pre_norm's: hc 4, dim / 256 of 2, 5 or 20).
int stbl_pf_pre_norm16(float *out, float *q, float *t0, const void *x, const float *pre, const float *weight, int hc, int dim, float eps, int n,
                       cudaStream_t st) {
    if (hc != 4 || dim % 256 || n <= 0) return 0;
    const __nv_bfloat16 *xb = (const __nv_bfloat16 *)x;
    switch (dim / 256) {
        case 2: launch(k_pf_pre_norm16<2, 4>, n, 256, 0, st, out, q, t0, xb, pre, weight, hc, dim, eps); return 1;
        case 5: launch(k_pf_pre_norm16<5, 4>, n, 256, 0, st, out, q, t0, xb, pre, weight, hc, dim, eps); return 1;
        case 20: launch(k_pf_pre_norm16<20, 4>, n, 256, 0, st, out, q, t0, xb, pre, weight, hc, dim, eps); return 1;
    }
    return 0;
}

}  // extern "C"
