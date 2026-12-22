// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// NemoChonk-Nano's routed experts in the layer-wise prefill on the tensor cores, every output bit for bit what stbl_ml5_xpf (and so
// the decode path's stbl_ml5_xgemv) gives. Follows STBL_PF_XSUM's argument (ops/prefill_xsum.cu, DeepSeek-V4.1's routed experts):
// the products of each aligned block of 32 are added exactly as integers on the tensor cores, then the rest of the decode path's
// arithmetic is replayed on them. A compile unit.
//
// The arithmetic to match (kernels_ml5.cu k_xgemv / k_xpf), for a column x (MXFP8-quantized: every block of 32 holds E4M3 values
// times one power of two) and a row of E2M1 weights f with an E8M0 scale per 32: lane l of a warp takes the blocks b = l, l + 32,
// .. in order; per block d_b = the FMA chain fma(x_i, f_i, d) over its 32 values in order from 0, then acc = fma(d_b, scale_b,
// acc) (from 0); the output is the warp's xor butterfly (16, 8, 4, 2, 1) of the 32 lanes' acc.
//
// Why d_b comes out exact. Per block: m = max |x_i| (exponent field eb), X_i = x_i 2^(144 - eb) (an integer below 2^18 in
// magnitude for an MXFP8 block; checked), W_i = 2 f_i (an integer, |W_i| <= 12), tz the trailing zeros common to the X_i. Every
// product x_i f_i is X_i W_i t, t = 2^(eb - 145), an integer multiple of 2^tz t; every partial sum of the chain is one too, of
// magnitude at most sum |X_i W_i| t <= B 2^tz t with B = 12 sum |X_i| / 2^tz. When B <= 2^24 every partial sum is n 2^tz t with
// |n| <= 2^24, which binary32 holds exactly (2^tz t >= 2^-126 for eb >= 19, and below 2^128 for eb <= 246: every partial sum is
// at most 12 x 32 x 2^18 t < 2^(eb - 118)), so every rounding of the chain is exact and d_b = S t with S = sum X_i W_i. The tensor cores give S
// exactly: X in three 8-bit limbs (X = l0 + 256 l1 + 65536 l2), one s8 MMA (m16n8k32: k = one block) per limb with int32 sums
// (|S| < 32 2^18 12 < 2^31), combined in int32; S = n' 2^tz with |n'| <= B <= 2^24, so i2f(S) is exact and i2f(S) * t is d_b.
// A block whose B exceeds 2^24, eb < 19 or eb > 246, a value that is not finite, or a value that is not an integer multiple
// of t is flagged (k_xtc_limbs, th = -1): its d_b is computed by the chain itself (the same instructions as k_xpf) for the
// entries that need it. Measured on NemoChonk-Nano's prompts: 0.25 % of the latent inputs' blocks and ~0.003 % of the act
// outputs' are flagged.
//
// The replay. The MMA's C fragment holds outputs (row, column) at fixed threads, so a thread keeps, for each of its outputs, the
// lane accumulator acc of one lane l at a time: the blocks l, l + 32, .. in order (fma(d_b, scale_b, acc) from 0, as lane l does),
// and the lanes in the leaf order of the butterfly's tree. The butterfly pairs lane l with l ^ 16 first, then ^ 8, ^ 4, ^ 2, ^ 1:
// its value is the binary tree whose leaves, left to right, are the lanes in bit-reversed order (0, 16, 8, 24, 4, ..), each node
// the sum of its two children (a + b and b + a are the same float). Lanes taken in that order, each node is added as soon as its
// two children are known (a binary counter of five levels), so a thread keeps five partial nodes per output.

#include "models/mistral_large5/kernels.h"
#include "ops/common.cuh"

#include <stdio.h>

namespace {

__device__ __forceinline__ bool finite32(float x) { return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u; }

// One warp a (column, block), lane i value i of row xrow ? xrow[c] : c of x (MXFP8-quantized values, as the decode path's
// inputs): the limbs L [c][3][k] (int8), th [c][k / 32] = t, or -1 when the block is flagged (then its limbs are 0); flagged
// (optional) counts the flagged blocks. ops/prefill_xsum.cu k_xs_quant_ov's integer form and flags, on values already quantized.
__global__ void k_xtc_limbs(int8_t *L, float *th, const float *x, const int *xrow, int ldx, int k, int q, unsigned long long *flagged) {
    pdl_wait();
    const int nb = k / 32, wid = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (wid >= q * nb) return;
    const int c = wid / nb, b = wid % nb;
    const float v = x[(size_t)(xrow ? xrow[c] : c) * ldx + (size_t)b * 32 + lane];
    const float m = warp_max(fabsf(v));
    const int eb = (int)((__float_as_uint(m) >> 23) & 0xffu);
    bool ok = finite32(v) && finite32(m);
    int X = 0;
    float t = 0.f;
    if (ok && m != 0.f) {
        ok = eb >= 19 && eb <= 246;
        const float u = __fmul_rn(v, __uint_as_float((uint32_t)max(271 - eb, 1) << 23));  // v 2^(144 - eb): exact
        X = __float2int_rn(u);
        ok = ok && __int2float_rn(X) == u && X < 262144 && X > -262144;
        t = __uint_as_float((uint32_t)max(eb - 18, 1) << 23);  // 2^(eb - 145)
    }
    if (!ok) X = 0;
    int tz = X ? __ffs(X) - 1 : 32, sum = X < 0 ? -X : X;
    for (int o = 16; o > 0; o >>= 1) {
        tz = min(tz, __shfl_xor_sync(0xffffffffu, tz, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const bool flag = !__all_sync(0xffffffffu, ok) || 12LL * sum > (1LL << (24 + min(tz, 32)));
    if (flag) X = 0;
    const int l0 = (int)(int8_t)(uint8_t)(X & 0xff), r1 = (X - l0) / 256, l1 = (int)(int8_t)(uint8_t)(r1 & 0xff), l2 = (r1 - l1) / 256;
    int8_t *Lr = L + (size_t)c * 3 * k + (size_t)b * 32 + lane;
    Lr[0] = (int8_t)l0, Lr[k] = (int8_t)l1, Lr[2 * k] = (int8_t)l2;
    if (lane == 0) {
        th[(size_t)c * nb + b] = flag ? -1.f : t;
        if (flag && flagged) atomicAdd(flagged, 1ull);
    }
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
// 4 E2M1 codes (the low 16 bits, code j in bits 4j .. 4j + 3) -> 4 int8 of 2 x the value (ops/prefill_xsum.cu dec4).
__device__ __forceinline__ uint32_t dec4(uint32_t h) {
    const uint32_t sel = h & 0x7777u, m = prmt(h, h << 4, 0x9D8Cu);
    return (prmt(0x03020100u, 0x0C080604u, sel) & ~m) | (prmt(0xFDFEFF00u, 0xF4F8FAFCu, sel) & m);
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

// The products: grid (row tiles of kBR, column tiles of kBC, expert g), 8 warps of kMR x kNC MMA tiles of 16 rows x 8 columns;
// NU = the blocks a lane takes (k / 32 / 32 rounded up). Expert g's columns are pairs q0[g] .. q0[g] + cnt[g] - 1: pair q's
// limbs and t at row q - qbase of L and th, its input row (a flagged block's chain) xrow ? xrow[q] : q of x, its output row q
// of y (ldy).
// (2 x 1 tiles, two blocks an SM, the blocks of a lane one at a time: the fastest of the shapes tried on GB10; more outputs a
// thread spill the tree's nodes)
constexpr int kMR = 2, kNC = 1, kEnt = kMR * kNC * 4;  // MMA tiles a warp: rows, columns; outputs a thread
constexpr int kBR = 2 * kMR * 16, kBC = 4 * kNC * 8;  // a block's rows, columns (2 x 4 warps)
template <int NU>
__global__ void __launch_bounds__(256, 2) k_xtc(Ml5XpfArgs a, const int8_t *L, const float *th, int qbase, int rows, int k) {
    pdl_wait();
    __shared__ float fp4[16];
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    __syncthreads();
    const int g = blockIdx.z, cnt = a.cnt[g];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int cw0 = blockIdx.y * kBC + (warp >> 1) * (kNC * 8);  // the warp's first column (pair within the expert)
    if (blockIdx.y * kBC >= cnt) return;
    const int rw0 = blockIdx.x * kBR + (warp & 1) * (kMR * 16);  // the warp's first row
    const int nb = k / 32, kc = k / 2;
    const uint8_t *W = a.w[g], *Ws = a.s[g];
    // this thread's rows (per MMA row tile: gid, gid + 8) and columns (per column tile: 2 tig, 2 tig + 1; B's column: gid)
    int rr[kMR][2], qc[kNC][2], qb[kNC];
#pragma unroll
    for (int m = 0; m < kMR; m++) rr[m][0] = min(rw0 + 16 * m + gid, rows - 1), rr[m][1] = min(rw0 + 16 * m + gid + 8, rows - 1);
#pragma unroll
    for (int n = 0; n < kNC; n++) {
        qc[n][0] = a.q0[g] + min(cw0 + 8 * n + 2 * tig, cnt - 1) - qbase;
        qc[n][1] = a.q0[g] + min(cw0 + 8 * n + 2 * tig + 1, cnt - 1) - qbase;
        qb[n] = a.q0[g] + min(cw0 + 8 * n + gid, cnt - 1) - qbase;
    }
    float node[5][kEnt];  // the tree's partial nodes by level; after leaf 31, node[0] holds the root
#pragma unroll 1
    for (int kk = 0; kk < 32; kk++) {
        const int l = __brev(kk) >> 27;  // the butterfly tree's leaf kk: lane l
        float acc[kEnt];
#pragma unroll
        for (int e = 0; e < kEnt; e++) acc[e] = 0.f;
#pragma unroll 1
        for (int u = 0; u < NU; u++) {
            const int b = 32 * u + l;
            if (b >= nb) break;
            uint32_t A[kMR][4];
            float sc[kMR][2];
#pragma unroll
            for (int m = 0; m < kMR; m++) {
                const uint8_t *r0 = W + (size_t)rr[m][0] * kc + 16 * b, *r1 = W + (size_t)rr[m][1] * kc + 16 * b;
                A[m][0] = dec4(*(const uint16_t *)(r0 + 2 * tig)), A[m][1] = dec4(*(const uint16_t *)(r1 + 2 * tig));
                A[m][2] = dec4(*(const uint16_t *)(r0 + 8 + 2 * tig)), A[m][3] = dec4(*(const uint16_t *)(r1 + 8 + 2 * tig));
                sc[m][0] = e8m0(Ws[(size_t)rr[m][0] * nb + b]), sc[m][1] = e8m0(Ws[(size_t)rr[m][1] * nb + b]);
            }
#pragma unroll
            for (int n = 0; n < kNC; n++) {
                const int8_t *lb = L + (size_t)qb[n] * 3 * k + 32 * b + 4 * tig;
                uint32_t B0[3], B1[3];
#pragma unroll
                for (int li = 0; li < 3; li++) B0[li] = *(const uint32_t *)(lb + (size_t)li * k), B1[li] = *(const uint32_t *)(lb + (size_t)li * k + 16);
                const float t0 = th[(size_t)qc[n][0] * nb + b], t1 = th[(size_t)qc[n][1] * nb + b];
#pragma unroll
                for (int m = 0; m < kMR; m++) {
                    int c0[4], c1[4], c2[4];
                    mma_s8(c0, A[m], B0[0], B1[0]);
                    mma_s8(c1, A[m], B0[1], B1[1]);
                    mma_s8(c2, A[m], B0[2], B1[2]);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const int e = (m * kNC + n) * 4 + i;
                        const float tt = i & 1 ? t1 : t0;
                        float d;
                        if (tt >= 0.f) {
                            d = __fmul_rn(__int2float_rn(c0[i] + 256 * c1[i] + 65536 * c2[i]), tt);
                        } else {  // a flagged block: the chain itself, as k_xpf
                            const int q = qc[n][i & 1] + qbase;
                            const float *xr = a.x + (size_t)(a.xrow ? a.xrow[q] : q) * a.ldx + 32 * b;
                            const uint8_t *wr = W + (size_t)rr[m][i >> 1] * kc + 16 * b;
                            d = 0.f;
                            for (int j = 0; j < 16; j++) {
                                const uint8_t cb = wr[j];
                                d = __fmaf_rn(xr[2 * j], fp4[cb & 15], d), d = __fmaf_rn(xr[2 * j + 1], fp4[cb >> 4], d);
                            }
                        }
                        acc[e] = __fmaf_rn(d, sc[m][i >> 1], acc[e]);
                    }
                }
            }
        }
        // leaf kk into the tree: level j's node waits for its right sibling while bit j of kk is 0
        bool carry = true;
#pragma unroll
        for (int j = 0; j < 5; j++) {
            if (carry) {
                if ((kk >> j) & 1) {
#pragma unroll
                    for (int e = 0; e < kEnt; e++) acc[e] = node[j][e] + acc[e];
                } else {
#pragma unroll
                    for (int e = 0; e < kEnt; e++) node[j][e] = acc[e];
                    carry = false;
                }
            }
        }
        if (carry)  // (leaf 31: the root)
#pragma unroll
            for (int e = 0; e < kEnt; e++) node[0][e] = acc[e];
    }
#pragma unroll
    for (int m = 0; m < kMR; m++)
#pragma unroll
        for (int n = 0; n < kNC; n++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int r = rw0 + 16 * m + gid + 8 * (i >> 1), c = cw0 + 8 * n + 2 * tig + (i & 1);
                if (r < rows && c < cnt) a.y[(size_t)(a.q0[g] + c) * a.ldy + r] = node[0][(m * kNC + n) * 4 + i];
            }
}

}  // namespace

extern "C" {

void stbl_ml5_xtc_limbs(int8_t *L, float *th, const float *x, const int *xrow, int ldx, int k, int q, unsigned long long *flagged,
                        cudaStream_t st) {
    if (k % 32 || q < 1) return;
    launch(k_xtc_limbs, GRID((size_t)q * (k / 32), 8), 256, 0, st, L, th, x, xrow, ldx, k, q, flagged);
}

void stbl_ml5_xtc(const Ml5XpfArgs &a, int ne, int widest, int rows, int k, const int8_t *L, const float *th, int qbase, cudaStream_t st) {
    if (k % 32 || rows % kBR || ne > kMl5XpfMax) throw std::runtime_error("stbl_ml5_xtc: unexpected shape");
    const dim3 grid(GRID(rows, kBR), GRID(widest, kBC), ne);
    const int nu = (k / 32 + 31) / 32;
    if (nu == 1) launch(k_xtc<1>, grid, 256, 0, st, a, L, th, qbase, rows, k);
    else if (nu <= 4) launch(k_xtc<4>, grid, 256, 0, st, a, L, th, qbase, rows, k);
    else throw std::runtime_error("stbl_ml5_xtc: k above 4096");
}

}  // extern "C"
