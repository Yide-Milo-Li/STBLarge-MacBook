// STBL_PF_FAST=8 / STBL_PF_PARTS f (core/pf_fast.cu pff_hc_fold): DeepSeek-V4.1's mHC mixes in the layer-wise prefill with their hc_fn
// product (F32 weights, as they are) and the sum of squares folded into one pass over the stream: the products of the exact kernels,
// added in another order (not stbl_pf_hc_mixes' nor the strict GEMM's bits). Before the FFN side the pass is hc_post itself
// (ops/hc_mhc.cu k_hc_post's bits for the stream it writes), so the stream is written once and never read back for the mixes.
//
// A CTA takes kHfP positions and kHfC columns of their hc * dim stream, a thread kHfC / 256 columns: for each column it loads the
// 24 weights once and adds value * weight into 24 FP32 sums per position (fmaf, columns in order), the value squared into a 25th;
// then each sum goes through warp_sum's tree, the 8 warps' in order, into partial [position][chunk][25]. k_pf_hcf_fin adds a
// position's chunks in order into part [position][65] (24 products, the sum of squares at 24), the layout stbl_pf_hc_mixes leaves
// for k_pf_hc_mixes. A compile unit of its own: nothing else calls these kernels, and the decode path never does.
#include "ops/common.cuh"

namespace {

constexpr int kHfP = 4;     // positions a CTA
constexpr int kHfC = 1024;  // columns a CTA
constexpr int kHfMix = 24;  // (2 + hc) hc with hc 4
constexpr int kHfS = kHfMix + 1;

// grid (hc dim / kHfC, positions / kHfP), 256 threads. POST: out = hc_post(x, res, post, comb) (k_hc_post's expression), the sums
// over out; else the sums over x.
template <bool POST>
__global__ void __launch_bounds__(256) k_pf_hcf(float *partial, float *out, const float *x, const float *res, const float *post, const float *comb,
                                                const float *fn, int dim, int n_pos) {
    pdl_wait();
    constexpr int hc = 4;
    const int n = hc * dim, chunks = n / kHfC, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int p0 = blockIdx.y * kHfP;
    __shared__ float red[8][kHfP * kHfS];
    float acc[kHfP][kHfS];
#pragma unroll
    for (int p = 0; p < kHfP; p++)
#pragma unroll
        for (int m = 0; m < kHfS; m++) acc[p][m] = 0.f;
#pragma unroll
    for (int k = 0; k < kHfC / 256; k++) {
        const int col = blockIdx.x * kHfC + k * 256 + threadIdx.x;
        float w[kHfMix];
#pragma unroll
        for (int m = 0; m < kHfMix; m++) w[m] = fn[(size_t)m * n + col];
#pragma unroll
        for (int p = 0; p < kHfP; p++) {
            const int pos = p0 + p;
            if (pos >= n_pos) break;
            float v;
            if (POST) {
                const int j = col / dim, d = col % dim;
                const float *rs = res + (size_t)pos * n, *cb = comb + (size_t)pos * hc * hc;
                float s = 0.f;
                for (int a = 0; a < hc; a++) s = __fadd_rn(s, __fmul_rn(cb[a * hc + j], rs[(size_t)a * dim + d]));
                v = bf16r(__fadd_rn(__fmul_rn(post[(size_t)pos * hc + j], x[(size_t)pos * dim + d]), s));
                out[(size_t)pos * n + col] = v;
            } else {
                v = x[(size_t)pos * n + col];
            }
#pragma unroll
            for (int m = 0; m < kHfMix; m++) acc[p][m] = fmaf(v, w[m], acc[p][m]);
            acc[p][kHfMix] = fmaf(v, v, acc[p][kHfMix]);
        }
    }
#pragma unroll
    for (int p = 0; p < kHfP; p++)
#pragma unroll
        for (int m = 0; m < kHfS; m++) {
            const float s = warp_sum(acc[p][m]);
            if (lane == 0) red[warp][p * kHfS + m] = s;
        }
    __syncthreads();
    if (threadIdx.x < kHfP * kHfS) {
        const int p = threadIdx.x / kHfS, m = threadIdx.x % kHfS;
        if (p0 + p < n_pos) {
            float s = 0.f;
            for (int w8 = 0; w8 < 8; w8++) s += red[w8][threadIdx.x];
            partial[((size_t)(p0 + p) * chunks + blockIdx.x) * kHfS + m] = s;
        }
    }
}

// grid n_pos, 32 threads: position blockIdx.x's chunks in order into part [position][65].
__global__ void k_pf_hcf_fin(float *part, const float *partial, int chunks) {
    pdl_wait();
    const int m = threadIdx.x;
    if (m >= kHfS) return;
    const float *q = partial + (size_t)blockIdx.x * chunks * kHfS + m;
    float s = 0.f;
    for (int c = 0; c < chunks; c++) s += q[(size_t)c * kHfS];
    part[(size_t)blockIdx.x * 65 + m] = s;
}

}  // namespace

extern "C" {

// The partials' bytes for n_pos positions of a stream hc * dim wide (scratch for stbl_pf_hcf).
size_t stbl_pf_hcf_bytes(int hc, int dim, int n_pos) { return (size_t)n_pos * (hc * dim / kHfC) * kHfS * sizeof(float); }

// STBL_PF_PARTS f: part [n_pos][65] for k_pf_hc_mixes (stbl_pf_hc_mixes_only): the 24 hc_fn products and the sum of squares of each
// position's stream, x [n_pos][hc * dim] (res null), or of out = hc_post(x [n_pos][dim], res [n_pos][hc][dim], post, comb), written into
// out first. partial: stbl_pf_hcf_bytes of scratch. 0 (nothing queued): a shape it does not take (hc not 4, hc dim not a multiple of kHfC).
int stbl_pf_hcf(float *part, float *partial, float *out, const float *x, const float *res, const float *post, const float *comb, const float *fn, int hc,
                int dim, int n_pos, cudaStream_t st) {
    if (hc != 4 || (hc * dim) % kHfC || n_pos <= 0) return 0;
    const dim3 grid((unsigned)(hc * dim / kHfC), (unsigned)((n_pos + kHfP - 1) / kHfP));
    if (res)
        launch(k_pf_hcf<true>, grid, 256, 0, st, partial, out, x, res, post, comb, fn, dim, n_pos);
    else
        launch(k_pf_hcf<false>, grid, 256, 0, st, partial, (float *)nullptr, x, (const float *)nullptr, (const float *)nullptr, (const float *)nullptr, fn,
               dim, n_pos);
    launch(k_pf_hcf_fin, n_pos, 32, 0, st, part, (const float *)partial, hc * dim / kHfC);
    return 1;
}

}  // extern "C"
