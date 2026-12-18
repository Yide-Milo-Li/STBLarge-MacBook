// STBL_PF_PARTS t (core/pf_fast.cu pff_hc_fold_hb): f's pass over the stream before the FFN side (ops/pf_hcfold.cu stbl_pf_hcf with res)
// that also stores the stream it writes into hb as BF16 (k_pf_to_bf16 of the same values: hc_post's outputs are BF16 values, so exactly
// them), and the stbl_f32_to_bf16_async(hb, res) after the FFN side's norm is left out. Every value bit for bit f's: the kernels are
// ops/pf_hcfold.cu's (k_pf_hcf<true>, k_pf_hcf_fin), the same expressions in the same order, with the one store more. A compile unit of its
// own, linked after everything else (Makefile: PF_PARTS_LAST).
#include "ops/common.cuh"

namespace {

constexpr int kHbP = 4;     // positions a CTA (pf_hcfold.cu kHfP)
constexpr int kHbC = 1024;  // columns a CTA (kHfC)
constexpr int kHbMix = 24;  // (2 + hc) hc with hc 4
constexpr int kHbS = kHbMix + 1;

// k_pf_hcf<true> with hb [n_pos][hc * dim] (BF16) written next to out.
__global__ void __launch_bounds__(256) k_pf_hbf(float *partial, float *out, __nv_bfloat16 *hb, const float *x, const float *res, const float *post,
                                                const float *comb, const float *fn, int dim, int n_pos) {
    pdl_wait();
    constexpr int hc = 4;
    const int n = hc * dim, chunks = n / kHbC, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int p0 = blockIdx.y * kHbP;
    __shared__ float red[8][kHbP * kHbS];
    float acc[kHbP][kHbS];
#pragma unroll
    for (int p = 0; p < kHbP; p++)
#pragma unroll
        for (int m = 0; m < kHbS; m++) acc[p][m] = 0.f;
#pragma unroll
    for (int k = 0; k < kHbC / 256; k++) {
        const int col = blockIdx.x * kHbC + k * 256 + threadIdx.x;
        float w[kHbMix];
#pragma unroll
        for (int m = 0; m < kHbMix; m++) w[m] = fn[(size_t)m * n + col];
#pragma unroll
        for (int p = 0; p < kHbP; p++) {
            const int pos = p0 + p;
            if (pos >= n_pos) break;
            const int j = col / dim, d = col % dim;
            const float *rs = res + (size_t)pos * n, *cb = comb + (size_t)pos * hc * hc;
            float s = 0.f;
            for (int a = 0; a < hc; a++) s = __fadd_rn(s, __fmul_rn(cb[a * hc + j], rs[(size_t)a * dim + d]));
            const float v = bf16r(__fadd_rn(__fmul_rn(post[(size_t)pos * hc + j], x[(size_t)pos * dim + d]), s));
            out[(size_t)pos * n + col] = v;
            hb[(size_t)pos * n + col] = __float2bfloat16_rn(v);
#pragma unroll
            for (int m = 0; m < kHbMix; m++) acc[p][m] = fmaf(v, w[m], acc[p][m]);
            acc[p][kHbMix] = fmaf(v, v, acc[p][kHbMix]);
        }
    }
#pragma unroll
    for (int p = 0; p < kHbP; p++)
#pragma unroll
        for (int m = 0; m < kHbS; m++) {
            const float s = warp_sum(acc[p][m]);
            if (lane == 0) red[warp][p * kHbS + m] = s;
        }
    __syncthreads();
    if (threadIdx.x < kHbP * kHbS) {
        const int p = threadIdx.x / kHbS, m = threadIdx.x % kHbS;
        if (p0 + p < n_pos) {
            float s = 0.f;
            for (int w8 = 0; w8 < 8; w8++) s += red[w8][threadIdx.x];
            partial[((size_t)(p0 + p) * chunks + blockIdx.x) * kHbS + m] = s;
        }
    }
}

// k_pf_hcf_fin: position blockIdx.x's chunks in order into part [position][65].
__global__ void k_pf_hbf_fin(float *part, const float *partial, int chunks) {
    pdl_wait();
    const int m = threadIdx.x;
    if (m >= kHbS) return;
    const float *q = partial + (size_t)blockIdx.x * chunks * kHbS + m;
    float s = 0.f;
    for (int c = 0; c < chunks; c++) s += q[(size_t)c * kHbS];
    part[(size_t)blockIdx.x * 65 + m] = s;
}

}  // namespace

extern "C" {

// STBL_PF_PARTS t: stbl_pf_hcf with res (out = hc_post(x, res, post, comb), its 24 products and sum of squares into part), hb [n_pos][hc * dim]
// = bf16(out) as well. partial: stbl_pf_hcf_bytes of scratch. 0 (nothing queued): a shape it does not take (stbl_pf_hcf's).
int stbl_pf_hcf_hb(float *part, float *partial, float *out, void *hb, const float *x, const float *res, const float *post, const float *comb,
                   const float *fn, int hc, int dim, int n_pos, cudaStream_t st) {
    if (hc != 4 || (hc * dim) % kHbC || n_pos <= 0 || !res || !hb) return 0;
    const dim3 grid((unsigned)(hc * dim / kHbC), (unsigned)((n_pos + kHbP - 1) / kHbP));
    launch(k_pf_hbf, grid, 256, 0, st, partial, out, (__nv_bfloat16 *)hb, x, res, post, comb, fn, dim, n_pos);
    launch(k_pf_hbf_fin, n_pos, 32, 0, st, part, (const float *)partial, hc * dim / kHbC);
    return 1;
}

}  // extern "C"
