// STBL_PF_FAST=4 (core/pf_fast.cu kPfpExperts, kPfpAttn) for the Qwen recipe's layer-wise prefill (models/qwen4_exp/prefill_tc.cu): the
// 4-bit checkpoint's routed experts as BF16 GEMM operands, and QSA's attention of many positions a launch on BF16 MMAs. A compile unit of
// its own, linked last: nothing else calls these kernels, and the decode path never does.
//
// The 4-bit experts (NVFP4: E2M1 codes, an E4M3 scale per 16 values): a code times its scale has at most 6 significant bits and lies in
// 2^-10 .. 2688, so it is a BF16 value exactly -- the weights' (k_qwtc_wnv) and the inputs' after the model's own quantization
// (kq_official.cuh ko_nvfp4_quant16, k_qwtc_xnv). A BF16 GEMM with FP32 accumulation on them adds the products the decode path's
// block-scaled MMAs add, in another order; k_qwtc_fin then multiplies by the projection's alpha and rounds once to BF16, as there.
// QSA (k_qwtc_qsa): the scores, the online softmax and P V of kernels_qsa.cu's kq_qsa_sdpa (torch's sdpa: P in BF16, FP32 sums) over the
// selected tokens packed 32 a step, not torch's blocks of 128 keys of the whole cache: the same terms, the running maximum's rescaling at
// other places.
#include "models/qwen4_exp/kq_dense_dev.cuh"
#include "models/qwen4_exp/kq_dense.h"
#include "models/qwen4_exp/kq_nvfp4.h"
#include "models/qwen4_exp/kq_official.cuh"
#include "models/qwen4_exp/kq_qsa_sdpa.cuh"

namespace {

__device__ __forceinline__ uint32_t qt_pair(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }

// The item (expert) of pair q.
__device__ __forceinline__ int qt_item(const QwTcItems &t, int q) {
    int e = 0;
    while (e + 1 < t.ne && q >= t.q0[e + 1]) e++;
    return e;
}
// Projection p's (0 gate, 1 up, 2 down) official scalar i (0 input_scale, 1 alpha) of a slot (kq_nvfp4.h kQwXScalars).
__device__ __forceinline__ float qt_scalar(const uint8_t *slot, int p, int i) { return ((const float *)(slot + kQwSlotScalars))[4 + 2 * p + i]; }

// A thread a block of 16 values: 8 code bytes (the even value in the low nibble) times the block's scale.
__global__ void k_qwtc_wnv(uint16_t *d, const uint8_t *codes, const uint8_t *scales, int blocks) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks) return;
    const uint2 c = ((const uint2 *)codes)[i];
    const float s = e4m3_value(scales[i]);
    uint32_t o[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const uint32_t w = j < 4 ? c.x : c.y;
        o[j] = qt_pair(kFp4[(w >> (8 * (j & 3))) & 15] * s, kFp4[(w >> (8 * (j & 3) + 4)) & 15] * s);
    }
    uint4 *dst = (uint4 *)d + (size_t)i * 2;
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]), dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// Block: pair blockIdx.x's input row (xi null: row q) quantized by its expert's input_scale of projection proj; a thread 16 values.
__global__ void k_qwtc_xnv(uint16_t *d, const float *x, const int *xi, int ldx, int k, const __grid_constant__ QwTcItems t, int proj) {
    pdl_wait();
    const int q = blockIdx.x;
    const float is = qt_scalar(t.slot[qt_item(t, q)], proj, 0);
    const float *r = x + (size_t)(xi ? xi[q] : q) * ldx;
    for (int b = threadIdx.x; b < k / 16; b += blockDim.x) {
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; i++) v[i] = r[16 * b + i];
        uint32_t lo, hi, sc;
        ko_nvfp4_quant16(v, is, lo, hi, sc);
        const float s = ko_e4m3(sc);
        uint32_t *o = (uint32_t *)(d + (size_t)q * k + 16 * b);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t w = j < 4 ? lo : hi;
            o[j] = qt_pair(kFp4[(w >> (8 * (j & 3))) & 15] * s, kFp4[(w >> (8 * (j & 3) + 4)) & 15] * s);
        }
    }
}

// Block: pair blockIdx.x's output row y [rows] times alpha, rounded to BF16: FC1 (fc2 0) the gate's rows then the up's, FC2 the down's.
__global__ void k_qwtc_fin(float *y, int rows, const __grid_constant__ QwTcItems t, int fc2) {
    pdl_wait();
    const uint8_t *slot = t.slot[qt_item(t, blockIdx.x)];
    const float a0 = qt_scalar(slot, fc2 ? 2 : 0, 1), a1 = qt_scalar(slot, fc2 ? 2 : 1, 1);
    float *r = y + (size_t)blockIdx.x * rows;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) r[i] = bf16r(__fmul_rn(i < rows / 2 ? a0 : a1, r[i]));
}

// mma.sync m16n8k16, BF16 operands, FP32 accumulation (the fragments as kernels_qsa.cu mma16816 has them).
__device__ __forceinline__ void qt_mma(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t qt_ld(const uint16_t *p) { return *(const uint32_t *)p; }

constexpr int kQtHd = 256, kQtKv = 2, kQtTile = 32, kQtS = kQtHd + 8, kQtP = kQtTile + 8;

// Block (position j, kv head): its kQh / 2 query heads (MMA rows, the others zero) over the position's selected tokens, 32 a step in the
// selection's (ascending) order; 128 threads. A step: the tokens' K and V rows into shared memory; warp w the scores of the step's columns
// 8 w ..; the softmax with 8 threads a row; P V with warp w the dims 64 w .. Then o = bf16(bf16(sum / s) bf16(sigmoid(gate))).
template <int kQh>
__global__ void __launch_bounds__(128) k_qwtc_qsa(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel,
                                                  const int *nsel) {
    pdl_wait();
    constexpr int R = kQh / kQtKv;
    static_assert(R <= 16, "a kv head's query heads in the 16 MMA rows");
    __shared__ __align__(16) uint16_t qs[16 * kQtS], ks[kQtTile * kQtS], vs[kQtTile * kQtS], ps[16 * kQtP];
    __shared__ float xs[16 * kQtTile], rsc[16];
    __shared__ int tok[kQtTile];
    const int j = blockIdx.x, kv = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, qd = lane & 3;
    const int ns = nsel[j], *sl = sel + (size_t)j * KQ_SEL_CAP;
    for (int i = t; i < 16 * kQtHd / 2; i += 128) {
        const int r = 2 * i / kQtHd, d = 2 * i % kQtHd;
        const float *p = q + ((size_t)j * kQh + kv * R + r) * kQtHd + d;
        *(uint32_t *)(qs + r * kQtS + d) = r < R ? qt_pair(p[0], p[1]) : 0u;  // (q holds BF16 values)
    }
    const int rr = t >> 3, u = t & 7;  // the softmax step: row rr, columns 4 u .. 4 u + 3
    float m = -INFINITY, s = 0.f, acc[32];
#pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.f;
    for (int c0 = 0; c0 < ns; c0 += kQtTile) {
        if (t < kQtTile) tok[t] = c0 + t < ns ? sl[c0 + t] : -1;
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 8; it++) {  // 32 rows of 32 x 16 bytes
            const int lin = t + 128 * it, r = lin >> 5, ch = (lin & 31) * 8, tk = tok[r];
            uint4 kx = {0, 0, 0, 0}, vx = {0, 0, 0, 0};
            if (tk >= 0) {
                const size_t at = ((size_t)tk * kQtKv + kv) * kQtHd + ch;
                kx = *(const uint4 *)(kc + at), vx = *(const uint4 *)(vc + at);
            }
            *(uint4 *)(ks + r * kQtS + ch) = kx, *(uint4 *)(vs + r * kQtS + ch) = vx;
        }
        __syncthreads();
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int k0 = 2 * qd; k0 < kQtHd; k0 += 16) {
            const uint16_t *a = qs + g * kQtS + k0, *b = ks + (8 * w + g) * kQtS + k0;
            qt_mma(c, qt_ld(a), qt_ld(a + 8 * kQtS), qt_ld(a + 8), qt_ld(a + 8 * kQtS + 8), qt_ld(b), qt_ld(b + 8));
        }
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int col = 8 * w + 2 * qd + (e & 1);
            xs[(g + 8 * (e >> 1)) * kQtTile + col] = tok[col] >= 0 ? qsdpa::ylog2(qsdpa::logit(c[e])) : -INFINITY;
        }
        __syncthreads();
        float *x = xs + rr * kQtTile + 4 * u;
        float bm = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, d));
        float r, mu, sum = 0.f;
        qsdpa::rise(m, s, r, mu, bm);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float p = qsdpa::pexp(x[i], mu);
            sum = __fadd_rn(sum, p);
            ps[rr * kQtP + 4 * u + i] = bf16bits(p);
        }
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, d));
        s = __fadd_rn(s, sum);
        if (u == 0) rsc[rr] = r;
        __syncthreads();
        if (c0)
#pragma unroll
            for (int i = 0; i < 32; i++) acc[i] = __fmul_rn(acc[i], rsc[g + 8 * ((i >> 1) & 1)]);
#pragma unroll
        for (int k0 = 2 * qd; k0 < kQtTile; k0 += 16) {
            const uint16_t *a = ps + g * kQtP + k0;
            const uint32_t a0 = qt_ld(a), a1 = qt_ld(a + 8 * kQtP), a2 = qt_ld(a + 8), a3 = qt_ld(a + 8 * kQtP + 8);
#pragma unroll
            for (int nb = 0; nb < 8; nb++) {
                const uint16_t *v = vs + k0 * kQtS + 64 * w + 8 * nb + g;
                qt_mma(acc + 4 * nb, a0, a1, a2, a3, (uint32_t)v[0] | (uint32_t)v[kQtS] << 16, (uint32_t)v[8 * kQtS] | (uint32_t)v[9 * kQtS] << 16);
            }
        }
        __syncthreads();
    }
    if (u == 0) rsc[rr] = s;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 32; i++) {
        const int hr = g + 8 * ((i >> 1) & 1), d = 64 * w + 8 * (i >> 2) + 2 * qd + (i & 1);
        if (hr >= R) continue;
        const size_t at = ((size_t)j * kQh + kv * R + hr) * kQtHd + d;
        o[at] = bf16r(__fmul_rn(bf16r(__fdiv_rn(acc[i], rsc[hr])), bf16r(sig_torch(gate[at]))));
    }
}

}  // namespace

extern "C" {

void stbl_qwtc_nv_weights(uint16_t *d, const uint8_t *codes, const uint8_t *scales, int rows, int k, cudaStream_t st) {
    const int blocks = rows * (k / 16);
    launch(k_qwtc_wnv, GRID(blocks, 256), 256, 0, st, d, codes, scales, blocks);
}
void stbl_qwtc_nv_inputs(uint16_t *d, const float *x, const int *xi, int ldx, int k, int q, const QwTcItems *t, int proj, cudaStream_t st) {
    launch(k_qwtc_xnv, q, 160, 0, st, d, x, xi, ldx, k, *t, proj);
}
void stbl_qwtc_nv_finish(float *y, int rows, int q, const QwTcItems *t, int fc2, cudaStream_t st) {
    launch(k_qwtc_fin, q, 256, 0, st, y, rows, *t, fc2);
}
void stbl_qwtc_qsa(float *o, const float *q, const float *gate, const void *kc, const void *vc, const int *sel, const int *nsel, int n, int qh,
                   cudaStream_t st) {
    KQ_QH(qh, launch(k_qwtc_qsa<Q>, dim3(n, kQtKv), 128, 0, st, o, q, gate, (const uint16_t *)kc, (const uint16_t *)vc, sel, nsel));
}

}  // extern "C"
