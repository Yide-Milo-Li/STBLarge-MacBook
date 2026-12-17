// STBL_PF_FAST=4 (core/pf_fast.cu pff_tc), DeepSeek-V4.1's routed experts in the layer-wise prefill (ds_expert_batch,
// prefill_dense.cu): block-scaled FP8 MMAs (mma.sync m16n8k32 kind::mxf8f6f4 block_scale scale_vec::1X, e4m3 x e4m3, ue8m0
// scales) with the K blocks of 32 chained in the FP32 accumulator from 0. Not bit for bit the exact path (ops/prefill_tree.cu,
// ops/prefill_xsum.cu + prefill_x8.cuh): each product is the same (an E2M1 weight times its E8M0 scale, an E4M3 input times its
// power-of-two scale), only the additions differ (the hardware's inside a block, its FP32 accumulator across blocks; the exact
// path adds each block's tree value in block order). A compile unit with arch-specific instructions (arch_a.mk: built for the a
// target, linked after everything else); nothing else calls its kernels, and the decode path never does.
//
// Three kernels, in the exact path's order:
//   k_tcx_enc  the experts' input rows j0 .. j0 + sn - 1 (p.xq: the model's FP8 quantization, values E4M3 x 2^e per block of 32)
//              into E4M3 codes and a UE8M0 byte per block. The codes are exact: with m = max |q| of the block, e = floor(log2 m) - 8,
//              and e + 1 when m / 2^e > 448 (the block's largest code was 240 = 480 / 2), every q / 2^e is an E4M3 value (the
//              model's codes scaled by 1 or 2; its scale was 2^e or 2^(e + 1), the largest code in [224, 448]; with max |v| below
//              1e-4 its codes are smaller and scale up by a power of two to at most 448, exact likewise).
//   k_tcx<GU>  gate and up of an item together (a CTA: 64 gate rows and the same 64 up rows, 64 columns), then in the epilogue each
//              value rounded to BF16 (the exact path's round_out), the SwiGLU times the routing weight rounded to BF16
//              (k_pf_swiglu's expression), and the FP8 quantization of each 32 rows (k_act_quant_fp8's expression) into codes and
//              a UE8M0 byte per block, by pair: what down reads. No g / u / mid in FP32 (the exact path writes and reads them).
//   k_tcx<down> down on those codes, each value rounded to BF16 into p.eo row p.yi[pair] (through shared memory, a column's 128
//              rows as one 256-byte store).
// The CTA tile and stages are prefill_x8.cuh's (128 rows x 64 columns, 8 warps of 2 x 4 m16n8 tiles, 4 K blocks a stage, two stages
// in flight by cp.async, 40,448 bytes of shared memory: two CTAs an SM), without its exact-sum machinery (flags, fallback, per-block
// products and sums): one block-scaled MMA a block, the stage's 4 blocks unrolled, the weights prefetched into L2 three stages ahead.
// Fragments (PTX ISA, as models/qwen4_exp/kernels_mxfp8.cu kq_mma_mxf8): A a0 row g k 4t.., a1 row g + 8, a2 / a3 at k + 16; B b0
// column g k 4t.., b1 at k + 16; C c0 / c1 row g columns 2t, 2t + 1, c2 / c3 row g + 8. The A scale of row g from lane 4g, of row
// g + 8 from lane 4g + 1; the B scale of column g from lane 4g (selectors 0): every lane gives row g + 8 (t & 1)'s and column g's.
// The weights' E8M0 bytes are the MMA's UE8M0 scales as they are (byte 0: 2^-127 there, 0 in the exact path; 255: NaN in both).
#include "ops/common.cuh"

#include <stdio.h>

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define TCX_MMA_HW 1
#else
#define TCX_MMA_HW 0
#endif

__device__ int tcx_mma_hw = TCX_MMA_HW;

namespace {

constexpr int kTcxItems = 64;  // expert items a launch (core/prefill_pass.cu groups at most 64)
constexpr int kM = 128, kN = 64, kKB = 4;  // CTA tile rows (GU: 64 gate + 64 up), columns; K blocks of 32 a stage
constexpr int kWP = 64 + 16, kXP = 128 + 16;  // a weight row's stage bytes (4 blocks of 16 code bytes) and an input column's (4 x 32), padded
constexpr int kOffWS = kM * kWP, kOffX = kOffWS + kM * kKB, kOffXS = kOffX + kN * kXP, kStage = kOffXS + kN * kKB;
constexpr int kSmem = 2 * kStage;
constexpr int kTP = kN + 1;  // GU's epilogue: the tile's FP32 values [kM][kTP]
constexpr int kEP = kM + 8;  // down's epilogue: the tile's BF16 values [kN][kEP]
static_assert(kOffX % 16 == 0 && kStage % 16 == 0 && kOffWS % 4 == 0 && kOffXS % 4 == 0, "tcx: alignment of the staged arrays");
static_assert(kM * kTP * 4 <= kSmem && kN * kEP * 2 <= kSmem && (kEP * 2) % 8 == 0, "tcx: the epilogues fit the stages' shared memory");
static_assert(kSmem <= 48 * 1024, "tcx: within the default dynamic shared memory");

struct TcxArgs {
    const uint8_t *slot[kTcxItems];  // item z's expert (its cache slot)
    int q0[kTcxItems], cnt[kTcxItems];  // its pairs q0 .. q0 + cnt - 1
    uint64_t wc[3], ws[3];  // gate, up, down: the codes' and the scales' offsets in a slot (ExpertLayout::seg)
    const uint8_t *xc, *xs;  // the inputs: GU the positions' codes [N][dim] and bytes [N][dim / 32] (row xi[pair]); down the pairs'
    const int *xi, *yi;      // a pair's position, its row of eo
    const float *wts;        // a pair's routing weight
    uint8_t *mc, *ms;        // GU's outputs: the pairs' codes [pairs][inter], bytes [pairs][inter / 32]
    __nv_bfloat16 *eo;       // down's output
    int dim, inter;
    float limit;
};

struct TcxBufs {
    uint8_t *xc = nullptr, *xs = nullptr, *mc = nullptr, *ms = nullptr;
    int N = 0, pairs = 0, dim = 0, inter = 0;
    bool said = false, said_no = false;
} g_tcx;

#if defined(ES_EMU)
float *g_tcx_tap = nullptr;  // the CPU emulation's checks: GU's FP32 values [pair][2 inter] (gate, then up), before the epilogue
#endif

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
#else
    const uint64_t t = (uint64_t)b << 32 | a;
    uint32_t out = 0;
    for (int i = 0; i < 4; i++) {
        const uint32_t c = (sel >> (4 * i)) & 0xfu;
        uint32_t byte = (uint32_t)(t >> (8 * (c & 7u))) & 0xffu;
        if (c & 8u) byte = (byte & 0x80u) ? 0xffu : 0u;
        out |= byte << (8 * i);
    }
    return out;
#endif
}
// prefill_x8.cuh's dec4e: 4 E2M1 codes (the low 16 bits) -> 4 E4M3 bytes of the same values.
__device__ __forceinline__ uint32_t dec4e(uint32_t h) {
    const uint32_t sel = h & 0x7777u, m = prmt(h, h << 4, 0x9D8Cu);
    return prmt(0x3C383000u, 0x4C484440u, sel) | (m & 0x80808080u);
}
__device__ __forceinline__ void cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
#else
    *(uint4 *)dst = *(const uint4 *)src;
#endif
}
__device__ __forceinline__ void cp4(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
#else
    *(uint32_t *)dst = *(const uint32_t *)src;
#endif
}
__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void l2_prefetch(const void *p) {
#if defined(__CUDA_ARCH__)
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
#else
    (void)p;
#endif
}

#if defined(ES_EMU) && !defined(__CUDA_ARCH__)
// The CPU emulation: the warp's fragments into the 16 x 32 and 32 x 8 blocks (the layout above), the scales from the lanes the PTX ISA
// names (row g: lane 4g, row g + 8: lane 4g + 1, column g: lane 4g), each lane's four outputs D = C + sum A B sa sb with the sum exact
// (double) and rounded to FP32 once. Whether the hardware rounds so only the GPU can say; this checks the loads, fragments and scales.
inline const double *tcx_e4tab() {
    static double tab[256];
    static bool init = false;
    if (!init) {
        for (int c = 0; c < 256; c++) {
            __nv_fp8_e4m3 v;
            v.__x = (uint8_t)c;
            tab[c] = (double)(float)v;
        }
        init = true;
    }
    return tab;
}
inline double tcx_ue8(uint32_t b) { return (b & 0xffu) == 0xffu ? NAN : ldexp(1.0, (int)(b & 0xffu) - 127); }
inline void tcx_emu_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    EmuWarp &w = emu_warp();
    const int lane = emu_lane();
    memcpy(w.a[lane], a, 16), w.b[lane][0] = b0, w.b[lane][1] = b1, w.u[lane] = (sa & 0xffu) | (sb & 0xffu) << 8;
    emu_warp_phase();
    const double *e4 = tcx_e4tab();
    const int g = lane / 4, t = lane % 4;
    double A[2][32], B[32][2];  // this lane's rows g, g + 8 (from lanes 4g ..) and columns 2t, 2t + 1 (from lanes 8t .., 8t + 4 ..)
    for (int lt = 0; lt < 4; lt++) {
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) A[i & 1][4 * lt + j + 16 * (i >> 1)] = e4[w.a[4 * g + lt][i] >> (8 * j) & 0xffu];
        for (int col = 0; col < 2; col++)
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 4; j++) B[4 * lt + j + 16 * i][col] = e4[w.b[4 * (2 * t + col) + lt][i] >> (8 * j) & 0xffu];
    }
    const double ra[2] = {tcx_ue8(w.u[4 * g]), tcx_ue8(w.u[4 * g + 1])};
    const double cb[2] = {tcx_ue8(w.u[4 * (2 * t)] >> 8), tcx_ue8(w.u[4 * (2 * t + 1)] >> 8)};
    for (int i = 0; i < 4; i++) {
        const int r = i >> 1, col = i & 1;
        double s = 0;
        for (int k = 0; k < 32; k++) s += A[r][k] * B[k][col];
        c[i] = (float)(s * ra[r] * cb[col] + (double)c[i]);
    }
    emu_warp_phase();
}
#endif

// D += A B with A's rows and B's columns scaled per block of 32 (sa, sb: UE8M0 bytes in the low byte).
__device__ __forceinline__ void mma_bs(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
#if TCX_MMA_HW
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sb));
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    tcx_emu_mma(c, a, b0, b1, sa, sb);
#else
    (void)c, (void)a, (void)b0, (void)b1, (void)sa, (void)sb;  // (a build without the instruction: the entry refuses, tcx_hw_ok)
#endif
}

// One warp a block of 32 values of x: codes (E4M3, exact for the model's FP8 quantization, file head) and the block's UE8M0 byte.
// A block with a value not finite: byte 255 (NaN, so its products are NaN as in the exact path).
__global__ void k_tcx_enc(const float *x, uint8_t *codes, uint8_t *scales, int nblocks) {
    pdl_wait();
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= nblocks) return;
    const float q = x[(size_t)b * 32 + lane];
    const float m = warp_max(fabsf(q));
    uint32_t sb = 127, code = (__float_as_uint(q) >> 24) & 0x80u;  // (a block of zeros: their signs)
    if (!(m <= 3.4028235e38f)) {
        sb = 255;
    } else if (m > 0.f) {
        int e = (int)((__float_as_uint(m) >> 23) & 0xffu) - 127 - 8;
        e = max(e, -126);
        if (__fmul_rn(m, __uint_as_float((uint32_t)(127 - e) << 23)) > 448.f) e++;  // m / 2^e: the largest code at most 448
        code = __nv_fp8_e4m3(__fmul_rn(q, __uint_as_float((uint32_t)(127 - e) << 23))).__x;
        sb = (uint32_t)(e + 127);
    }
    codes[(size_t)b * 32 + lane] = (uint8_t)code;
    if (lane == 0) scales[b] = (uint8_t)sb;
}

// grid (row tiles, column tiles of the widest item, items), 256 threads, kSmem bytes. GU: K = dim, row tile rt = gate and up rows
// rt * 64 .. + 63; down: K = inter, rows rt * 128 .. + 127. Columns c0 .. c0 + 63 of item z (past its count: copies of its last,
// never written).
template <bool GU>
__global__ void __launch_bounds__(256, 2) k_tcx(TcxArgs a) {
    extern __shared__ __align__(16) uint8_t tcx_sm[];
    pdl_wait();
    const int z = blockIdx.z, n = a.cnt[z], c0 = blockIdx.y * kN, rt = blockIdx.x;
    if (c0 >= n) return;
    const int K = GU ? a.dim : a.inter, nblk = K / 32, nst = nblk / kKB, q0 = a.q0[z];
    const uint8_t *slot = a.slot[z];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wm = warp & 3, wn = warp >> 2;
    // the loads: weight rows (tid >> 2) and + 64, chunk tid & 3; weight scales row tid (< 128); input columns (tid >> 3) and + 32, chunk
    // tid & 7; input scales column tid (< 64)
    const uint8_t *wrow[2], *xrow[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int m = GU ? h : 2;  // GU: rows 0 .. 63 of the tile gate, 64 .. 127 up
        const size_t row = GU ? (size_t)rt * (kM / 2) + (tid >> 2) : (size_t)rt * kM + (tid >> 2) + 64 * h;
        wrow[h] = slot + a.wc[m] + row * (K / 2) + (tid & 3) * 16;
        const int c = min(c0 + (tid >> 3) + 32 * h, n - 1);
        xrow[h] = a.xc + (size_t)(GU ? a.xi[q0 + c] : q0 + c) * K + (tid & 7) * 16;
    }
    const int sr = tid & (kM - 1), sm_ = GU ? sr >> 6 : 2;
    const uint8_t *wsrow = slot + a.ws[sm_] + (GU ? (size_t)rt * (kM / 2) + (sr & 63) : (size_t)rt * kM + sr) * nblk;
    const int sc = min(c0 + (tid & (kN - 1)), n - 1);
    const uint8_t *xsrow = a.xs + (size_t)(GU ? a.xi[q0 + sc] : q0 + sc) * nblk;
    auto load = [&](int s, int buf) {
        uint8_t *b = tcx_sm + buf * kStage;
        const int kb0 = s * kKB;
#pragma unroll
        for (int h = 0; h < 2; h++) cp16(b + ((tid >> 2) + 64 * h) * kWP + (tid & 3) * 16, wrow[h] + (size_t)kb0 * 16);
        if (tid < kM) cp4(b + kOffWS + tid * kKB, wsrow + kb0);
#pragma unroll
        for (int h = 0; h < 2; h++) cp16(b + kOffX + ((tid >> 3) + 32 * h) * kXP + (tid & 7) * 16, xrow[h] + (size_t)kb0 * 32);
        if (tid < kN) cp4(b + kOffXS + tid * kKB, xsrow + kb0);
        cp_commit();
        if ((tid & 3) == 0 && s + 3 < nst) {  // L2 prefetch of this thread's weight rows three stages ahead
            l2_prefetch(wrow[0] + (size_t)(kb0 + 3 * kKB) * 16);
            l2_prefetch(wrow[1] + (size_t)(kb0 + 3 * kKB) * 16);
        }
    };
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;
    load(0, 0);
    for (int s = 0, buf = 0; s < nst; s++, buf ^= 1) {
        if (s + 1 < nst) {
            load(s + 1, buf ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const uint8_t *b = tcx_sm + buf * kStage;
#pragma unroll
        for (int kbl = 0; kbl < kKB; kbl++) {
            uint32_t A[2][4], sa[2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int ra = wm * 32 + mt * 16 + g;
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint8_t *wr = b + (ra + 8 * h) * kWP + kbl * 16;
                    const uint32_t w0 = *(const uint32_t *)(wr + (t >> 1) * 4), w1 = *(const uint32_t *)(wr + 8 + (t >> 1) * 4);
                    A[mt][h] = dec4e((t & 1) ? w0 >> 16 : w0 & 0xffffu);
                    A[mt][2 + h] = dec4e((t & 1) ? w1 >> 16 : w1 & 0xffffu);
                }
                sa[mt] = b[kOffWS + (ra + 8 * (t & 1)) * kKB + kbl];
            }
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int cb = wn * 32 + nt * 8;
                const uint8_t *lb = b + kOffX + (cb + g) * kXP + kbl * 32 + t * 4;
                const uint32_t b0 = *(const uint32_t *)lb, b1 = *(const uint32_t *)(lb + 16), sb = b[kOffXS + (cb + g) * kKB + kbl];
#pragma unroll
                for (int mt = 0; mt < 2; mt++) mma_bs(acc[mt][nt], A[mt], b0, b1, sa[mt], sb);
            }
        }
        __syncthreads();
    }
    if constexpr (GU) {
        float *T = (float *)tcx_sm;
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int row = wm * 32 + mt * 16 + g + 8 * (i >> 1), col = wn * 32 + nt * 8 + 2 * t + (i & 1);
                    T[row * kTP + col] = acc[mt][nt][i];
#if defined(ES_EMU) && !defined(__CUDA_ARCH__)
                    if (g_tcx_tap && c0 + col < n)
                        g_tcx_tap[(size_t)(q0 + c0 + col) * 2 * a.inter + (row >> 6) * a.inter + rt * (kM / 2) + (row & 63)] = acc[mt][nt][i];
#endif
                }
        __syncthreads();
        // per column and block of 32 rows (warp w: tasks w, w + 8, ..): BF16 gate and up, the SwiGLU, the FP8 quantization's codes
        for (int task = warp; task < 2 * kN; task += 8) {
            const int col = task >> 1, blk = task & 1, c = c0 + col;
            if (c >= n) continue;
            const int r = blk * 32 + lane;
            float gv = bf16r(T[r * kTP + col]), uv = bf16r(T[(64 + r) * kTP + col]);
            if (a.limit > 0) { uv = fminf(fmaxf(uv, -a.limit), a.limit); gv = fminf(gv, a.limit); }
            const float v = bf16r(gv / (1.f + expf(-gv)) * uv * a.wts[q0 + c]);
            const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
            const float s = pow2_ceil(amax * (1.0f / 448.0f));
            const size_t pair = (size_t)q0 + c;
            a.mc[pair * a.inter + rt * (kM / 2) + r] = __nv_fp8_e4m3(fminf(fmaxf(v / s, -448.f), 448.f)).__x;
            if (lane == 0) a.ms[pair * (a.inter / 32) + rt * 2 + blk] = (uint8_t)(__float_as_uint(s) >> 23);
        }
    } else {
        __nv_bfloat16 *E = (__nv_bfloat16 *)tcx_sm;
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int row = wm * 32 + mt * 16 + g + 8 * (i >> 1), col = wn * 32 + nt * 8 + 2 * t + (i & 1);
                    E[col * kEP + row] = __float2bfloat16_rn(acc[mt][nt][i]);
                }
        __syncthreads();
        for (int col = warp; col < kN; col += 8) {  // a column's 128 rows: 8 bytes a lane
            const int c = c0 + col;
            if (c >= n) continue;
            __nv_bfloat16 *dst = a.eo + (size_t)a.yi[q0 + c] * a.dim + (size_t)rt * kM;
            *(uint2 *)(dst + lane * 4) = *(const uint2 *)(E + col * kEP + lane * 4);
        }
    }
}

size_t up256(size_t b) { return (b + 255) & ~(size_t)255; }

// Whether this build's kernels carry the block-scaled MMA (read once from the device; a line when not).
bool tcx_hw_ok() {
    static int ok = -1;
    if (ok < 0) {
#if defined(ES_EMU)
        ok = 1;
#else
        int v = 0;
        if (cudaMemcpyFromSymbol(&v, tcx_mma_hw, sizeof v) != cudaSuccess) cudaGetLastError(), v = 0;
        ok = v != 0;
        if (!ok)
            fprintf(stderr, "stbl: STBL_PF_FAST=4: this build has no block-scaled FP8 MMA (not built for an sm_12x a target); DeepSeek's routed "
                            "experts take the exact path\n");
#endif
    }
    return ok;
}

}  // namespace

extern "C" {

size_t stbl_pf_tcx_bytes(int N, int pairs, int dim, int inter) {
    return up256((size_t)N * dim) + up256((size_t)N * (dim / 32)) + up256((size_t)pairs * inter) + up256((size_t)pairs * (inter / 32));
}

void stbl_pf_tcx_bufs(void *base, int N, int pairs, int dim, int inter) {
    if (!base) return;  // (pf_alloc counting the bytes: the buffers of the prefill under way stay)
    TcxBufs &b = g_tcx;
    uint8_t *p = (uint8_t *)base;
    b.xc = p, p += up256((size_t)N * dim);
    b.xs = p, p += up256((size_t)N * (dim / 32));
    b.mc = p, p += up256((size_t)pairs * inter);
    b.ms = p;
    b.N = N, b.pairs = pairs, b.dim = dim, b.inter = inter;
}

void stbl_pf_tcx_in(const float *xq, int j0, int sn, int dim, cudaStream_t st) {
    const TcxBufs &b = g_tcx;
    if (!b.xc || dim != b.dim || dim % 32 || j0 < 0 || sn <= 0 || j0 + sn > b.N) return;  // (the experts' entry then finds no buffers or refuses)
    const int nb = (int)((size_t)sn * dim / 32);
    launch(k_tcx_enc, GRID(nb, 8), 256, 0, st, xq, b.xc + (size_t)j0 * dim, b.xs + (size_t)j0 * (dim / 32), nb);
}

int stbl_pf_tcx_experts(const uint8_t *const *slot, const int *q0, const int *cnt, int ne, int widest, int q, const uint64_t *at, const int *xi,
                        const int *yi, const float *wts, void *eo, int dim, int inter, float limit, cudaStream_t st) {
    TcxBufs &bf = g_tcx;
    const char *why = nullptr;
    if (!bf.xc) why = "no buffers (pf_alloc did not run in this mode)";
    else if (dim != bf.dim || inter != bf.inter || q > bf.pairs) why = "a shape other than the buffers'";
    else if (ne <= 0 || ne > kTcxItems || widest <= 0) why = "more items than a launch takes";
    else if (dim % (32 * kKB) || inter % (32 * kKB) || dim % kM || inter % (kM / 2)) why = "dim or inter not a multiple of the tiles";
    else if (!tcx_hw_ok()) why = "no block-scaled MMA in this build";
    TcxArgs a = {};
    for (int z = 0; z < ne && !why; z++) {
        for (int m = 0; m < 3; m++)
            if (((uintptr_t)(slot[z] + at[2 * m]) & 15) || ((uintptr_t)(slot[z] + at[2 * m + 1]) & 3)) why = "weights not aligned";
        if (q0[z] < 0 || cnt[z] < 0 || q0[z] + cnt[z] > q || cnt[z] > widest) why = "an item outside the pairs";
        a.slot[z] = slot[z], a.q0[z] = q0[z], a.cnt[z] = cnt[z];
    }
    if (why) {
        if (!bf.said_no) fprintf(stderr, "stbl: STBL_PF_FAST=4: DeepSeek's routed experts: a group takes the exact path (%s; said once)\n", why);
        bf.said_no = true;
        return 0;
    }
    if (!bf.said)
        fprintf(stderr, "stbl: STBL_PF_FAST=4: DeepSeek's routed experts on block-scaled FP8 MMAs (gate, up and the SwiGLU's quantization in one "
                        "kernel, then down; not bit for bit the exact path)\n");
    bf.said = true;
    for (int m = 0; m < 3; m++) a.wc[m] = at[2 * m], a.ws[m] = at[2 * m + 1];
    a.xc = bf.xc, a.xs = bf.xs, a.xi = xi, a.yi = yi, a.wts = wts, a.mc = bf.mc, a.ms = bf.ms, a.eo = (__nv_bfloat16 *)eo;
    a.dim = dim, a.inter = inter, a.limit = limit;
    const unsigned ct = (unsigned)GRID(widest, kN);
    launch(k_tcx<true>, dim3(inter / (kM / 2), ct, ne), 256, kSmem, st, a);
    a.xc = bf.mc, a.xs = bf.ms;
    launch(k_tcx<false>, dim3(dim / kM, ct, ne), 256, kSmem, st, a);
    return 1;
}

}  // extern "C"
