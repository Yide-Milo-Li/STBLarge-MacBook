// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// NemoChonk-Nano's MXFP8 trunk weights (the mistral_large5 recipe; recipe.cu says which): the served values e4m3 x 2^e (exact in
// BF16) kept as their e4m3 codes [rows][k] and E8M0 exponents [rows][k / 32], one byte each, and their products. Each product
// is bit for bit the one of the BF16 matrix of the same values: the decode path's as stbl_gemv_bf16_n computes it (round_out 1),
// the layer-wise prefill's as stbl_ml5_gemm_pf. Every weight is decoded to its exact fp32 value (code x 2^e) before the FMA that
// the BF16 kernel makes with the BF16 value, in the same order: lane l of a warp the FMA chain over i = l, l + 32, .. from 0,
// then the warp's xor butterfly (16, 8, 4, 2, 1). A compile unit.
#include "models/mistral_large5/kernels.h"
#include "ops/common.cuh"

namespace {

// The codes and exponents of served values v ([rows][k], BF16) of scales qs ([rows][k / 32] fp32 powers of two); bad counts the
// values that code x 2^e does not give back bit for bit.
__global__ void k_mx_pack(uint8_t *codes, uint8_t *exps, const uint16_t *v, const float *qs, int rows, int k, unsigned *bad) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * k) return;
    const size_t r = i / k, c = i % k;
    const float s = qs[r * (k / 32) + c / 32];
    const uint8_t e = (uint8_t)(__float_as_uint(s) >> 23);
    const float x = __uint_as_float((uint32_t)v[i] << 16);
    const uint8_t q = (uint8_t)__nv_cvt_float_to_fp8(__fdiv_rn(x, s), __NV_SATFINITE, __NV_E4M3);
    codes[i] = q;
    if (c % 32 == 0) exps[r * (k / 32) + c / 32] = e;
    if (__float_as_uint(__fmul_rn(e4m3_value(q), e8m0(e))) != __float_as_uint(x)) atomicAdd(bad, 1u);
}

// The decode path's products, 4 rows a warp (as ops/gemv_n.cu's gemv_wv on FP8 rows, whose scale is per 32 x 32 tile; here per
// row and 32 values): thread j of a row's 8 does the sums of lanes 4j .. 4j + 3 of the strided kernel (its 4 bytes of each block
// of 32, times the block's 2^e, exact), the butterfly by shuffles across the 8 threads (xor 16, 8, 4), then inside the thread
// (xor 2, 1). The warp loads kMxT blocks of its 4 rows at a time with 16-byte loads (the next ones ahead into registers) and
// passes them through shared memory to the threads' words. Needs rows % 4 == 0, k % (32 kMxT) == 0, 16-byte aligned w, x.
constexpr int kMxT = 16, kMxP = kMxT + 4;  // blocks a stage; words per thread column in shared memory (no bank conflicts)

__device__ __forceinline__ void e4m3x4(uint32_t v, float s, float f[4]) {  // the 4 values times s (exact)
    const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xffffu), __NV_E4M3)));
    const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v >> 16), __NV_E4M3)));
    f[0] = lo.x * s, f[1] = lo.y * s, f[2] = hi.x * s, f[3] = hi.y * s;
}

template <int NC>
__global__ void __launch_bounds__(256, 2) k_mx_gemv(float *y, const uint8_t *w, const uint8_t *exps, const float *x, int rows, int k) {
    extern __shared__ __align__(16) uint32_t mx_sm[];
    const int lane = threadIdx.x & 31, g = lane / 8, j = lane & 7;
    const int rb = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    const int rw = min(rb, rows - 4), r = rw + g;  // past the end: repeat the last rows (the shuffles need every thread)
    const uint8_t *w0 = w + (size_t)rw * k;
    const uint8_t *er = exps + (size_t)r * (k / 32);
    const float *xr = x + 4 * j;
    uint32_t *sw = mx_sm + threadIdx.x / 32 * 4 * 8 * kMxP;
    const uint32_t *col = sw + (g * 8 + j) * kMxP;
    uint4 nx[4];
    auto load = [&](int t0) {
#pragma unroll
        for (int q = 0; q < 4; q++) nx[q] = __ldcs((const uint4 *)(w0 + (size_t)q * k + t0 * 32) + lane);
    };
    float acc[NC][4] = {};
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    for (int t0 = 0; t0 < k / 32; t0 += kMxT) {
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; q++) {  // the lane's 16 bytes: half of block lane / 2, the words of threads 4 (lane % 2) ..
            uint32_t *d = sw + (q * 8 + 4 * (lane % 2)) * kMxP + lane / 2;
            d[0] = nx[q].x, d[kMxP] = nx[q].y, d[2 * kMxP] = nx[q].z, d[3 * kMxP] = nx[q].w;
        }
        __syncwarp();
        if (t0 + kMxT < k / 32) load(t0 + kMxT);
#pragma unroll 2
        for (int u = 0; u < kMxT; u += 4) {  // 16 bytes of the thread's column: 4 blocks
            const uint4 wq = *(const uint4 *)(col + u);
            const uint32_t wv[4] = {wq.x, wq.y, wq.z, wq.w};
            const uint32_t sv = *(const uint32_t *)(er + t0 + u);
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float wf[4];
                e4m3x4(wv[e], e8m0((uint8_t)(sv >> (8 * e))), wf);
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    const float4 xv = *(const float4 *)(xr + (size_t)c * k + (t0 + u + e) * 32);
                    acc[c][0] = fmaf(xv.x, wf[0], acc[c][0]);
                    acc[c][1] = fmaf(xv.y, wf[1], acc[c][1]);
                    acc[c][2] = fmaf(xv.z, wf[2], acc[c][2]);
                    acc[c][3] = fmaf(xv.w, wf[3], acc[c][3]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            v[e] = acc[c][e];
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);  // lane xor 16
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 2);  // xor 8
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 1);  // xor 4
        }
        const float a = (v[0] + v[2]) + (v[1] + v[3]);  // xor 2, then xor 1
        if (j == 0 && rb < rows) y[(size_t)c * rows + r] = bf16r(a);
    }
}

// The same products, strided (any shape: a warp a row, lane l the values i = l, l + 32, ..); n <= 8 columns.
__global__ void k_mx_gemv_s(float *y, const uint8_t *w, const uint8_t *exps, const float *x, int rows, int k, int n) {
    pdl_wait();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    const uint8_t *wr = w + (size_t)r * k, *er = exps + (size_t)r * (k / 32);
    float acc[8] = {};
    for (int i = lane; i < k; i += 32) {
        const float wv = __fmul_rn(e4m3_value(wr[i]), e8m0(er[i / 32]));
#pragma unroll
        for (int c = 0; c < 8; c++)
            if (c < n) acc[c] = __fmaf_rn(x[(size_t)c * k + i], wv, acc[c]);
    }
#pragma unroll
    for (int c = 0; c < 8; c++) {
        if (c >= n) break;
        const float a = warp_sum(acc[c]);
        if (lane == 0) y[(size_t)c * rows + r] = bf16r(a);
    }
}

// The layer-wise prefill's products (kernels_ml5.cu k_gemm_pf on the codes): grid (column tiles of NC, row tiles of 64), 8 warps
// of 8 rows x NC columns; lane l the FMA chain over i = l, l + 32, .. (block i / 32 the same for the warp), each lane's next
// operands loaded while it multiplies the current ones. Any k % 32 == 0 (k_mx_gemm_pf4 for the usual shapes).
template <int NC>
__global__ void __launch_bounds__(256) k_mx_gemm_pf(float *y, const uint8_t *w, const uint8_t *exps, const float *x, int ldx, int ldy,
                                                    int rows, int k, int n) {
    pdl_wait();
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.y * 8 + warp) * 8, c0 = blockIdx.x * NC;
    if (r0 >= rows) return;
    float acc[8][NC] = {};
    const float *xc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xc[c] = x + (size_t)min(c0 + c, n - 1) * ldx;
    const uint8_t *wr[8], *er[8];
#pragma unroll
    for (int r = 0; r < 8; r++) {
        const size_t rr = (size_t)min(r0 + r, rows - 1);
        wr[r] = w + rr * k, er[r] = exps + rr * (k / 32);
    }
    float wv[8], xv[NC];
#pragma unroll
    for (int r = 0; r < 8; r++) wv[r] = __fmul_rn(e4m3_value(wr[r][lane]), e8m0(er[r][0]));
#pragma unroll
    for (int c = 0; c < NC; c++) xv[c] = xc[c][lane];
    for (int i = lane; i < k; i += 32) {
        const int in = i + 32 < k ? i + 32 : i;
        float wn[8], xn[NC];
#pragma unroll
        for (int r = 0; r < 8; r++) wn[r] = __fmul_rn(e4m3_value(wr[r][in]), e8m0(er[r][in / 32]));
#pragma unroll
        for (int c = 0; c < NC; c++) xn[c] = xc[c][in];
#pragma unroll
        for (int r = 0; r < 8; r++)
#pragma unroll
            for (int c = 0; c < NC; c++) acc[r][c] = __fmaf_rn(xv[c], wv[r], acc[r][c]);
#pragma unroll
        for (int r = 0; r < 8; r++) wv[r] = wn[r];
#pragma unroll
        for (int c = 0; c < NC; c++) xv[c] = xn[c];
    }
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float a = warp_sum(acc[r][c]);
            if (lane == (r * NC + c) % 32 && r0 + r < rows && c0 + c < n) y[(size_t)(c0 + c) * ldy + r0 + r] = bf16r(a);
        }
}

// k_mx_gemm_pf with each row's codes and exponents of 4 blocks (128 values) a load: lane l loads codes 4l .. 4l + 3 of the group
// and takes the code of its value i = 32u + l from lane 8u + l / 4 (a shuffle), the 4 exponents in one word; the same products
// and additions in the same order. Needs k % 128 == 0 and 4-byte aligned w and exps.
template <int NC>
__global__ void __launch_bounds__(256) k_mx_gemm_pf4(float *y, const uint8_t *w, const uint8_t *exps, const float *x, int ldx, int ldy,
                                                     int rows, int k, int n) {
    pdl_wait();
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.y * 8 + warp) * 8, c0 = blockIdx.x * NC;
    if (r0 >= rows) return;
    float acc[8][NC] = {};
    const float *xc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xc[c] = x + (size_t)min(c0 + c, n - 1) * ldx;
    const uint8_t *wr[8], *er[8];
#pragma unroll
    for (int r = 0; r < 8; r++) {
        const size_t rr = (size_t)min(r0 + r, rows - 1);
        wr[r] = w + rr * k, er[r] = exps + rr * (k / 32);
    }
    uint32_t cw[8], ew[8];  // the group's codes (this lane's 4), its 4 exponents
#pragma unroll
    for (int r = 0; r < 8; r++) cw[r] = *(const uint32_t *)(wr[r] + 4 * lane), ew[r] = *(const uint32_t *)er[r];
    float xv[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xv[c] = xc[c][lane];
    for (int g0 = 0; g0 < k; g0 += 128) {
        const int gn = g0 + 128 < k ? g0 + 128 : g0;
        uint32_t cwn[8], ewn[8];
#pragma unroll
        for (int r = 0; r < 8; r++) cwn[r] = *(const uint32_t *)(wr[r] + gn + 4 * lane), ewn[r] = *(const uint32_t *)(er[r] + gn / 32);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int i = g0 + 32 * u + lane, in = i + 32 < k ? i + 32 : i;
            float xn[NC], wv[8];
#pragma unroll
            for (int c = 0; c < NC; c++) xn[c] = xc[c][in];
#pragma unroll
            for (int r = 0; r < 8; r++) {
                const uint32_t q = __shfl_sync(0xffffffffu, cw[r], 8 * u + lane / 4);
                wv[r] = __fmul_rn(e4m3_value((uint8_t)(q >> (8 * (lane & 3)))), e8m0((uint8_t)(ew[r] >> (8 * u))));
            }
#pragma unroll
            for (int r = 0; r < 8; r++)
#pragma unroll
                for (int c = 0; c < NC; c++) acc[r][c] = __fmaf_rn(xv[c], wv[r], acc[r][c]);
#pragma unroll
            for (int c = 0; c < NC; c++) xv[c] = xn[c];
        }
#pragma unroll
        for (int r = 0; r < 8; r++) cw[r] = cwn[r], ew[r] = ewn[r];
    }
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float a = warp_sum(acc[r][c]);
            if (lane == (r * NC + c) % 32 && r0 + r < rows && c0 + c < n) y[(size_t)(c0 + c) * ldy + r0 + r] = bf16r(a);
        }
}

}  // namespace

extern "C" {

unsigned stbl_ml5_mx_pack(void *codes, void *exps, const void *v, const float *qs, int rows, int k, cudaStream_t st) {
    if (k % 32) throw std::runtime_error("stbl_ml5_mx_pack: k not a multiple of 32");
    auto ck = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("stbl_ml5_mx_pack: ") + cudaGetErrorString(e));
    };
    unsigned *bad;
    ck(cudaMalloc(&bad, 4));
    ck(cudaMemsetAsync(bad, 0, 4, st));
    launch(k_mx_pack, (unsigned)GRID((size_t)rows * k, 256), 256, 0, st, (uint8_t *)codes, (uint8_t *)exps, (const uint16_t *)v, qs,
           rows, k, bad);
    unsigned h = 0;
    ck(cudaMemcpyAsync(&h, bad, 4, cudaMemcpyDeviceToHost, st));
    ck(cudaStreamSynchronize(st));
    ck(cudaFree(bad));
    return h;
}
void stbl_ml5_mx_gemv(float *y, const void *w, const void *exps, const float *x, int rows, int k, int n, cudaStream_t st) {
    if (k % 32 || n < 1 || n > 8) throw std::runtime_error("stbl_ml5_mx_gemv: unexpected shape");
    const uint8_t *wb = (const uint8_t *)w, *eb = (const uint8_t *)exps;
    if (rows % 4 || k % (32 * kMxT) || (((uintptr_t)w | (uintptr_t)exps | (uintptr_t)x) & 15)) {
        launch(k_mx_gemv_s, GRID(rows, 8), 256, 0, st, y, wb, eb, x, rows, k, n);
        return;
    }
    const int threads = rows >= 4096 ? 256 : 64, smem = threads / 32 * 4 * 8 * kMxP * 4;
    switch (n) {
#define MXV(c) case c: launch(k_mx_gemv<c>, GRID(rows, threads / 8), threads, smem, st, y, wb, eb, x, rows, k); break;
        MXV(1) MXV(2) MXV(3) MXV(4) MXV(5) MXV(6) MXV(7) MXV(8)
#undef MXV
    }
}
void stbl_ml5_mx_gemv_strided(float *y, const void *w, const void *exps, const float *x, int rows, int k, int n, cudaStream_t st) {
    if (k % 32 || n < 1 || n > 8) throw std::runtime_error("stbl_ml5_mx_gemv_strided: unexpected shape");
    launch(k_mx_gemv_s, GRID(rows, 8), 256, 0, st, y, (const uint8_t *)w, (const uint8_t *)exps, x, rows, k, n);
}
void stbl_ml5_mx_gemm_pf(float *y, const void *w, const void *exps, const float *x, int ldx, int ldy, int rows, int k, int n,
                         cudaStream_t st) {
    if (k % 32) throw std::runtime_error("stbl_ml5_mx_gemm_pf: k not a multiple of 32");
    const bool g4 = k % 128 == 0 && !(((uintptr_t)w | (uintptr_t)exps) & 3);
    launch(g4 ? k_mx_gemm_pf4<16> : k_mx_gemm_pf<16>, dim3(GRID(n, 16), GRID(rows, 64)), 256, 0, st, y, (const uint8_t *)w,
           (const uint8_t *)exps, x, ldx, ldy, rows, k, n);
}

}  // extern "C"
