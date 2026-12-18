// STBL_PF_FAST=7 / STBL_PF_PARTS n (core/pf_fast.cu pff_fp8n): DeepSeek-V4.1's FP8 linears in the layer-wise prefill, y [n][rows] =
// W [rows][k] x [n][k], on block-scaled FP8 MMAs (mma.sync m16n8k32 kind::mxf8f6f4 block_scale scale_vec::1X, e4m3 x e4m3, ue8m0
// scales), the K blocks of 32 chained in the FP32 accumulator from 0 in order. W: E4M3 codes with one E8M0 byte per 32 x 32 tile
// (s [rows / 32][k / 32], core/engine_upload.cu), both as they are (a row's MMA scale is its tile's byte); x: the model's FP8
// quantization (core/prefill.cu pf_linear), whose values each block of 32 recovers exactly as E4M3 codes and a UE8M0 byte (mx8_enc).
// Each product is mode 1's (the weight's value times the input's), only the additions differ. group_rows > 0 (DeepSeek's wo_a):
// row r reads the k inputs at (r / group_rows) * k of each position's ldx.
//
// The CTA tile is 128 rows x 64 positions (8 warps of 2 x 4 m16n8 tiles), 2 K blocks a stage, two stages in flight by cp.async,
// 20.7 KB of shared memory (two CTAs an SM), the weights' scale bytes of a stage staged with it. The CTAs run in panels of
// kMx8Panel row tiles, every position tile of a panel before the next panel: a weight larger than L2 (wq_b, wo_b: 40 MiB) is read
// from memory once a sub-chunk, not once per position tile (STBL_PF_MX8_RASTER=0: row tiles fastest, to take the panels apart).
// The value of every output depends only on its row's and position's codes and scales and on the K order, so neither the tile
// order nor the number of positions changes a bit. A compile unit with arch-specific instructions (arch_a.mk); nothing else calls
// its kernels, and the decode path never does.
#include "ops/common.cuh"

#include <stdio.h>
#include <stdlib.h>

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define MX8_MMA_HW 1
#else
#define MX8_MMA_HW 0
#endif

__device__ int mx8_mma_hw = MX8_MMA_HW;

namespace {

constexpr int kMx8M = 128, kMx8N = 64, kMx8KB = 2;  // CTA tile rows, positions; K blocks of 32 a stage
constexpr int kMx8WP = kMx8KB * 32 + 16, kMx8XP = kMx8KB * 32 + 16;  // a weight row's and an input column's stage bytes, padded
constexpr int kMx8OffX = kMx8M * kMx8WP, kMx8OffXS = kMx8OffX + kMx8N * kMx8XP, kMx8OffWS = kMx8OffXS + kMx8N * kMx8KB;
constexpr int kMx8Stage = (kMx8OffWS + (kMx8M / 32) * kMx8KB + 15) & ~15, kMx8Smem = 2 * kMx8Stage;
constexpr int kMx8Panel = 8;  // row tiles a panel
static_assert(kMx8OffX % 16 == 0 && kMx8Stage % 16 == 0 && kMx8Smem <= 48 * 1024, "mx8: the stages' layout");

struct Mx8Args {
    const uint8_t *w, *ws, *xc, *xs;
    float *y;
    int rows, k, n, ldx, group_rows, round_out, raster;
};

__device__ __forceinline__ void mx8_cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
#else
    *(uint4 *)dst = *(const uint4 *)src;
#endif
}
__device__ __forceinline__ void mx8_commit() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void mx8_wait() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void mx8_l2(const void *p) {
#if defined(__CUDA_ARCH__)
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
#else
    (void)p;
#endif
}

#if defined(ES_EMU) && !defined(__CUDA_ARCH__)
// The CPU emulation (as models/deepseek_v41/kernels_pftcx.cu's): the fragments from the lanes the PTX ISA names, each lane's four
// outputs D = C + sum A B sa sb with the sum exact (double) and rounded to FP32 once. Whether the hardware rounds so only the GPU says.
inline const double *mx8_e4tab() {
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
inline double mx8_ue8(uint32_t b) { return (b & 0xffu) == 0xffu ? NAN : ldexp(1.0, (int)(b & 0xffu) - 127); }
inline void mx8_emu_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    EmuWarp &w = emu_warp();
    const int lane = emu_lane();
    memcpy(w.a[lane], a, 16), w.b[lane][0] = b0, w.b[lane][1] = b1, w.u[lane] = (sa & 0xffu) | (sb & 0xffu) << 8;
    emu_warp_phase();
    const double *e4 = mx8_e4tab();
    const int g = lane / 4, t = lane % 4;
    double A[2][32], B[32][2];
    for (int lt = 0; lt < 4; lt++) {
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) A[i & 1][4 * lt + j + 16 * (i >> 1)] = e4[w.a[4 * g + lt][i] >> (8 * j) & 0xffu];
        for (int col = 0; col < 2; col++)
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 4; j++) B[4 * lt + j + 16 * i][col] = e4[w.b[4 * (2 * t + col) + lt][i] >> (8 * j) & 0xffu];
    }
    const double ra[2] = {mx8_ue8(w.u[4 * g]), mx8_ue8(w.u[4 * g + 1])};
    const double cb[2] = {mx8_ue8(w.u[4 * (2 * t)] >> 8), mx8_ue8(w.u[4 * (2 * t + 1)] >> 8)};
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
__device__ __forceinline__ void mx8_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
#if MX8_MMA_HW
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sb));
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    mx8_emu_mma(c, a, b0, b1, sa, sb);
#else
    (void)c, (void)a, (void)b0, (void)b1, (void)sa, (void)sb;  // (a build without the instruction: the entry refuses, mx8_hw_ok)
#endif
}

// One warp a block of 32 values of x: E4M3 codes and the block's UE8M0 byte. With m = max |q|, e = floor(log2 m) - 8 (at least
// -126), and e + 1 when m / 2^e > 448, every q / 2^e is an E4M3 value for the model's FP8 quantization (its codes scaled by 1 or 2).
// A block with a value not finite: byte 255 (NaN, so its products are NaN as in the exact path); a block of zeros: their signs, byte 127.
__global__ void mx8_enc(const float *x, uint8_t *codes, uint8_t *scales, int nblocks) {
    pdl_wait();
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= nblocks) return;
    const float q = x[(size_t)b * 32 + lane];
    const float m = warp_max(fabsf(q));
    uint32_t sb = 127, code = (__float_as_uint(q) >> 24) & 0x80u;
    if (!(m <= 3.4028235e38f)) {
        sb = 255;
    } else if (m > 0.f) {
        int e = (int)((__float_as_uint(m) >> 23) & 0xffu) - 127 - 8;
        e = max(e, -126);
        if (__fmul_rn(m, __uint_as_float((uint32_t)(127 - e) << 23)) > 448.f) e++;
        code = __nv_fp8_e4m3(__fmul_rn(q, __uint_as_float((uint32_t)(127 - e) << 23))).__x;
        sb = (uint32_t)(e + 127);
    }
    codes[(size_t)b * 32 + lane] = (uint8_t)code;
    if (lane == 0) scales[b] = (uint8_t)sb;
}

// STBL_PF_PARTS h: the attention output's inverse RoPE and FP8 quantization (models/deepseek_v41/kernels_fused.cu k_rope_quant with
// inverse 1, fp4 0: rope_lane and quant8_warp, the same expressions) and mx8_enc of the quantized values, in one pass: grid
// (heads * width / 256 rounded up, positions), 256 threads, thread i of row y the value at x [y][i] (rows heads * width floats apart; cs:
// the rows' (cos, sin) pairs, rope a row). The codes and bytes are mx8_enc's of what k_rope_quant would have written; x is not written.
__device__ __forceinline__ float mx8_rope_lane(float v, int d, int width, int rope, const float *cs) {  // rope_lane, inverse 1
    const float o = __shfl_xor_sync(0xffffffffu, v, 1);
    if (d < width - rope) return v;
    const int p = (d - (width - rope)) / 2;
    const float c = cs[2 * p], s = -cs[2 * p + 1];
    if (d & 1) {
        const float a = o, b = v;
        return bf16r(fmaf(a, s, __fmul_rn(b, c)));
    }
    const float a = v, b = o;
    return bf16r(fmaf(a, c, -__fmul_rn(b, s)));
}
__global__ void mx8_rq_enc(const float *x, const float *cs, int width, int rope, int hw, uint8_t *codes, uint8_t *scales) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    if (i >= hw) return;  // whole warps: hw % 32 == 0
    const size_t at = (size_t)blockIdx.y * hw + i;
    const float v = mx8_rope_lane(x[at], i % width, width, rope, cs + (size_t)blockIdx.y * rope);
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);  // quant8_warp
    const float sc = pow2_ceil(amax * (1.0f / 448.0f));
    const float q = bf16r(e4m3_round(fminf(fmaxf(v / sc, -448.f), 448.f)) * sc);
    const float m = warp_max(fabsf(q));  // mx8_enc
    uint32_t sb = 127, code = (__float_as_uint(q) >> 24) & 0x80u;
    if (!(m <= 3.4028235e38f)) {
        sb = 255;
    } else if (m > 0.f) {
        int e = (int)((__float_as_uint(m) >> 23) & 0xffu) - 127 - 8;
        e = max(e, -126);
        if (__fmul_rn(m, __uint_as_float((uint32_t)(127 - e) << 23)) > 448.f) e++;
        code = __nv_fp8_e4m3(__fmul_rn(q, __uint_as_float((uint32_t)(127 - e) << 23))).__x;
        sb = (uint32_t)(e + 127);
    }
    codes[at] = (uint8_t)code;
    if (lane == 0) scales[at / 32] = (uint8_t)sb;
}

// grid (row tiles x position tiles, as one dimension), 256 threads, kMx8Smem bytes. Positions past n: copies of the last, never written.
__global__ void __launch_bounds__(256, 2) mx8_gemm(Mx8Args a) {
    extern __shared__ __align__(16) uint8_t mx8_sm[];
    pdl_wait();
    const int nrt = a.rows / kMx8M, nct = (a.n + kMx8N - 1) / kMx8N, bid = blockIdx.x;
    int rt, ct;
    if (a.raster) {  // panels of kMx8Panel row tiles, every position tile of a panel in turn
        const int panel = bid / (kMx8Panel * nct), in = bid % (kMx8Panel * nct), g0 = panel * kMx8Panel, gsz = min(kMx8Panel, nrt - g0);
        rt = g0 + in % gsz, ct = in / gsz;
    } else {
        rt = bid % nrt, ct = bid / nrt;
    }
    const int c0 = ct * kMx8N, r0 = rt * kMx8M, K = a.k, nblk = K / 32, nst = nblk / kMx8KB, n = a.n;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wm = warp & 3, wn = warp >> 2;
    const int gk = a.group_rows > 0 ? r0 / a.group_rows * K : 0;  // the CTA's inputs: columns gk .. gk + K - 1 of x's rows
    const uint8_t *wrow[2];
#pragma unroll
    for (int h = 0; h < 2; h++) wrow[h] = a.w + (size_t)(r0 + (tid >> 2) + 64 * h) * K + (tid & 3) * 16;
    const uint8_t *xrow = a.xc + (size_t)min(c0 + (tid >> 2), n - 1) * a.ldx + gk + (tid & 3) * 16;
    const uint8_t *xsrow = a.xs + (size_t)min(c0 + (tid & (kMx8N - 1)), n - 1) * (a.ldx / 32) + gk / 32;
    const uint8_t *wsrow = a.ws + (size_t)(r0 / 32 + (tid & 3)) * nblk;  // (tid < 4) the tile row's scale bytes
    auto load = [&](int s, int buf) {
        uint8_t *b = mx8_sm + buf * kMx8Stage;
        const int kb0 = s * kMx8KB;
#pragma unroll
        for (int h = 0; h < 2; h++) mx8_cp16(b + ((tid >> 2) + 64 * h) * kMx8WP + (tid & 3) * 16, wrow[h] + (size_t)kb0 * 32);
        mx8_cp16(b + kMx8OffX + (tid >> 2) * kMx8XP + (tid & 3) * 16, xrow + (size_t)kb0 * 32);
        if (tid < kMx8N)
#pragma unroll
            for (int j = 0; j < kMx8KB; j++) b[kMx8OffXS + tid * kMx8KB + j] = xsrow[kb0 + j];
        if (tid < kMx8M / 32)
#pragma unroll
            for (int j = 0; j < kMx8KB; j++) b[kMx8OffWS + tid * kMx8KB + j] = wsrow[kb0 + j];
        mx8_commit();
        if ((tid & 3) == 0 && s + 3 < nst) {
            mx8_l2(wrow[0] + (size_t)(kb0 + 3 * kMx8KB) * 32);
            mx8_l2(wrow[1] + (size_t)(kb0 + 3 * kMx8KB) * 32);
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
            mx8_wait<1>();
        } else {
            mx8_wait<0>();
        }
        __syncthreads();
        const uint8_t *b = mx8_sm + buf * kMx8Stage;
#pragma unroll
        for (int kbl = 0; kbl < kMx8KB; kbl++) {
            uint32_t A[2][4], sa[2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int ra = wm * 32 + mt * 16 + g;
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint8_t *wr = b + (ra + 8 * h) * kMx8WP + kbl * 32;
                    A[mt][h] = *(const uint32_t *)(wr + 4 * t);
                    A[mt][2 + h] = *(const uint32_t *)(wr + 16 + 4 * t);
                }
                sa[mt] = b[kMx8OffWS + ((ra + 8 * (t & 1)) >> 5) * kMx8KB + kbl];
            }
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int cb = wn * 32 + nt * 8;
                const uint8_t *lb = b + kMx8OffX + (cb + g) * kMx8XP + kbl * 32 + t * 4;
                const uint32_t b0 = *(const uint32_t *)lb, b1 = *(const uint32_t *)(lb + 16), sb = b[kMx8OffXS + (cb + g) * kMx8KB + kbl];
#pragma unroll
                for (int mt = 0; mt < 2; mt++) mx8_mma(acc[mt][nt], A[mt], b0, b1, sa[mt], sb);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int row = wm * 32 + mt * 16 + g + 8 * (i >> 1), c = c0 + wn * 32 + nt * 8 + 2 * t + (i & 1);
                if (c < n) a.y[(size_t)c * a.rows + r0 + row] = a.round_out ? bf16r(acc[mt][nt][i]) : acc[mt][nt][i];
            }
}

// Whether this build's kernels carry the block-scaled MMA (read once from the device; a line when not).
bool mx8_hw_ok() {
    static int ok = -1;
    if (ok < 0) {
#if defined(ES_EMU)
        ok = 1;
#else
        int v = 0;
        if (cudaMemcpyFromSymbol(&v, mx8_mma_hw, sizeof v) != cudaSuccess) cudaGetLastError(), v = 0;
        ok = v != 0;
        if (!ok)
            fprintf(stderr, "stbl: STBL_PF_PARTS n: this build has no block-scaled FP8 MMA (not built for an sm_12x a target); the FP8 linears take "
                            "mode 1's GEMM\n");
#endif
    }
    return ok;
}

}  // namespace

extern "C" {

// STBL_PF_PARTS n: y [n][rows] (rounded to BF16 when round_out) = the FP8 linear (w, s) times x [n] (rows ldx floats apart; group_rows
// as mx8_gemm), the inputs' codes into xc [n][ldx] and xs [n][ldx / 32] first. 0 (nothing queued): a shape, alignment or build it does
// not take (the caller then runs mode 1's GEMM).
int stbl_pf_fp8n(float *y, const void *w, const void *s, const float *x, int ldx, int rows, int k, int n, int round_out, int group_rows, uint8_t *xc,
                 uint8_t *xs, cudaStream_t st) {
    if (n <= 0 || rows % kMx8M || k % (32 * kMx8KB) || ldx % 32 || ldx != (group_rows > 0 ? rows / group_rows * k : k) ||
        (group_rows > 0 && (group_rows % kMx8M || rows % group_rows)) || ((uintptr_t)w & 15) || ((uintptr_t)xc & 15) || !mx8_hw_ok())
        return 0;
    static const int raster = [] { const char *e = getenv("STBL_PF_MX8_RASTER"); return e && e[0] ? atoi(e) != 0 : 1; }();
    static bool said = false;
    if (!said)
        fprintf(stderr, "stbl: STBL_PF_PARTS n: the FP8 linears on block-scaled FP8 MMAs (the products of mode 1's, added in another order; %s)\n",
                raster ? "panels of 8 row tiles" : "STBL_PF_MX8_RASTER=0: row tiles fastest");
    said = true;
    const int nb = (int)((size_t)n * ldx / 32);
    launch(mx8_enc, GRID(nb, 8), 256, 0, st, x, xc, xs, nb);
    const Mx8Args a = {(const uint8_t *)w, (const uint8_t *)s, xc, xs, y, rows, k, n, ldx, group_rows, round_out, raster};
    launch(mx8_gemm, dim3((unsigned)((rows / kMx8M) * GRID(n, kMx8N))), 256, kMx8Smem, st, a);
    return 1;
}

// Whether stbl_pf_fp8n takes this shape (the same tests, xc 16-byte aligned) -- then so does stbl_pf_fp8n_codes.
int stbl_pf_fp8n_ok(const void *w, const void *xc, int ldx, int rows, int k, int n, int group_rows) {
    return !(n <= 0 || rows % kMx8M || k % (32 * kMx8KB) || ldx % 32 || ldx != (group_rows > 0 ? rows / group_rows * k : k) ||
             (group_rows > 0 && (group_rows % kMx8M || rows % group_rows)) || ((uintptr_t)w & 15) || ((uintptr_t)xc & 15) || !mx8_hw_ok());
}

// stbl_pf_fp8n on inputs already in codes (xc [n][ldx], xs [n][ldx / 32], as mx8_enc leaves them): mx8_gemm alone. 0: as stbl_pf_fp8n.
int stbl_pf_fp8n_codes(float *y, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n, int round_out,
                       int group_rows, cudaStream_t st) {
    if (!stbl_pf_fp8n_ok(w, xc, ldx, rows, k, n, group_rows)) return 0;
    static const int raster = [] { const char *e = getenv("STBL_PF_MX8_RASTER"); return e && e[0] ? atoi(e) != 0 : 1; }();
    const Mx8Args a = {(const uint8_t *)w, (const uint8_t *)s, xc, xs, y, rows, k, n, ldx, group_rows, round_out, raster};
    launch(mx8_gemm, dim3((unsigned)((rows / kMx8M) * GRID(n, kMx8N))), 256, kMx8Smem, st, a);
    return 1;
}

// STBL_PF_PARTS h: the codes and bytes mx8_enc would take of stbl_rope_quant_n(x, heads * width, cs, nullptr, n, heads, width, rope, 1, 0)
// into xc [n][heads * width] and xs [n][heads * width / 32] (mx8_rq_enc), x left as it is. 0 (nothing queued): a shape it does not take.
int stbl_pf_rq_codes(const float *x, const float *cs, int n, int heads, int width, int rope, uint8_t *xc, uint8_t *xs, cudaStream_t st) {
    const int hw = heads * width;
    if (n <= 0 || width % 32 || rope % 2 || rope > width || hw % 32 || ((uintptr_t)xc & 15)) return 0;
    launch(mx8_rq_enc, dim3((unsigned)GRID(hw, 256), (unsigned)n), 256, 0, st, x, cs, width, rope, hw, xc, xs);
    return 1;
}

}  // extern "C"
