// STBL_PF_PARTS W (core/pf_fast.cu, with n; default off): DeepSeek-V4.1's FP8 linears in the layer-wise prefill on a second hand-written
// block-scaled FP8 GEMM, every output bit the same as kernels_pfmx8.cu's mx8_gemm: each output is one FP32 accumulator from 0 with the K
// blocks of 32 chained in order, one block-scaled MMA (m16n8k32 kind::mxf8f6f4 block_scale scale_vec::1X, e4m3 x e4m3, ue8m0) a block, on
// the same codes and scale bytes. The operands swap roles (the inputs are A, the weights B; a block's products are the same either way),
// so the two adjacent weight rows a lane holds leave as one 8-byte (FP32) or 4-byte (BF16) store along y's contiguous direction.
//
// mx8w_gemm: a CTA tile of 128 positions x 128 weight rows, 128 K (4 blocks) a stage, two stages by cp.async, the rows padded to 144
// bytes (the 8 rows ldmatrix reads at one 16-byte column fall on 8 distinct bank groups), 4 warps of 64 positions x 64 rows, the
// fragments by ldmatrix.x4 (8 of them for a block's 32 MMAs), a stage's scale bytes packed: one 4-byte copy a position and a 32-row
// tile, each MMA taking its block's byte by the scale byte selector. The CTA order by shape and positions (raster_for). B16: the output
// in BF16 (stbl_pf_mx8w_codes16, for the readers that take BF16: STBL_PF_PARTS D).
// k_w8_enc is mx8_enc's expressions, kept apart so that kernels_pfmx8.cu stays as it is. A compile unit with arch-specific instructions
// (arch_a.mk), linked after everything else; nothing else calls its kernels, and the decode path never does.
#include "ops/common.cuh"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define MX8W_HW 1
#else
#define MX8W_HW 0
#endif

__device__ int mx8w_hw = MX8W_HW;

namespace {
namespace w8 {

// mx8w_gemm's layout: a stage is the inputs' 128 rows, the weights' 128 rows (kRP bytes each), 128 scale words of the positions, 4 of the
// weight tiles.
constexpr int kBM = 128, kBN = 128, kKS = 128, kNB = kKS / 32, kS = 2, kRP = kKS + 16;
constexpr int kOffW = kBM * kRP, kOffXS = kOffW + kBN * kRP, kOffWS = kOffXS + kBM * 4, kStage = kOffWS + 16, kSmem = kS * kStage;
static_assert(kOffW % 16 == 0 && kOffXS % 16 == 0 && kStage % 16 == 0 && kSmem <= 99 * 1024, "mx8w: the stages' layout");

struct Args {
    const uint8_t *w, *ws, *xc, *xs;
    void *y;
    int rows, k, n, ldx, group_rows, round_out, order, panel, ntw, ntp, tiles;
};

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
__device__ __forceinline__ void commit() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wait_n() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ uint32_t smem_u32(const void *p) {
#if defined(__CUDA_ARCH__)
    return (uint32_t)__cvta_generic_to_shared(p);
#else
    (void)p;
    return 0;
#endif
}

#if defined(ES_EMU) && !defined(__CUDA_ARCH__)
// The CPU emulation (as kernels_pftcx2.cu's): ldmatrix.m8n8.x4.b16 from the PTX ISA (lane 8j + r gives row r of matrix j, 16-byte
// aligned; register j of lane l holds row l / 4 of matrix j, its bytes 4 (l % 4) .. + 3); the MMA as the block's sum exact (double)
// times both scales plus C, rounded to FP32 once (whether the hardware rounds so only the GPU says).
inline const uint8_t *g_w8_rows[32][32];
inline void emu_ldsm(uint32_t (&r)[4], const void *p) {
    const int w = threadIdx.x / 32, lane = emu_lane();
    g_w8_rows[w][lane] = (const uint8_t *)p;
    emu_warp_phase();
    for (int j = 0; j < 4; j++) {
        const uint8_t *row = g_w8_rows[w][8 * j + lane / 4];
        if ((uintptr_t)row & 15) emu_die("ldmatrix: a row address not 16-byte aligned");
        uint32_t v = 0;
        for (int e = 0; e < 4; e++) v |= (uint32_t)row[4 * (lane % 4) + e] << (8 * e);
        r[j] = v;
    }
    emu_warp_phase();
}
inline double emu_e4(uint32_t c) {
    __nv_fp8_e4m3 v;
    v.__x = (uint8_t)c;
    return (double)(float)v;
}
inline double emu_ue8(uint32_t b) { return (b & 0xffu) == 0xffu ? NAN : ldexp(1.0, (int)(b & 0xffu) - 127); }
inline void emu_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    EmuWarp &w = emu_warp();
    const int lane = emu_lane();
    memcpy(w.a[lane], a, 16), w.b[lane][0] = b0, w.b[lane][1] = b1, w.u[lane] = (sa & 0xffu) | (sb & 0xffu) << 8;
    emu_warp_phase();
    const int g = lane / 4, t = lane % 4;
    double A[2][32], B[32][2];
    for (int lt = 0; lt < 4; lt++) {
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) A[i & 1][4 * lt + j + 16 * (i >> 1)] = emu_e4(w.a[4 * g + lt][i] >> (8 * j) & 0xffu);
        for (int col = 0; col < 2; col++)
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 4; j++) B[4 * lt + j + 16 * i][col] = emu_e4(w.b[4 * (2 * t + col) + lt][i] >> (8 * j) & 0xffu);
    }
    const double ra[2] = {emu_ue8(w.u[4 * g]), emu_ue8(w.u[4 * g + 1])};
    const double cb[2] = {emu_ue8(w.u[4 * (2 * t)] >> 8), emu_ue8(w.u[4 * (2 * t + 1)] >> 8)};
    for (int i = 0; i < 4; i++) {
        const int r = i >> 1, col = i & 1;
        double s = 0;
        for (int k = 0; k < 32; k++) s += A[r][k] * B[k][col];
        c[i] = (float)(s * ra[r] * cb[col] + (double)c[i]);
    }
    emu_warp_phase();
}
#endif

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void *p) {
#if MX8W_HW
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    emu_ldsm(r, p);
#else
    (void)p, r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

// D += A B, A's rows and B's columns scaled per block of 32 by byte ba of sa and byte bb of sb (UE8M0).
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb, int ba, int bb) {
#if MX8W_HW
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"((uint16_t)ba), "h"((uint16_t)0), "r"(sb), "h"((uint16_t)bb));
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    emu_mma(c, a, b0, b1, sa >> (8 * ba), sb >> (8 * bb));
#else
    (void)c, (void)a, (void)b0, (void)b1, (void)sa, (void)sb, (void)ba, (void)bb;  // (a build without the instruction: the entry refuses, hw_ok)
#endif
}

__device__ __forceinline__ uint32_t bf16x2(float a, float b) {
    const __nv_bfloat16 x = __float2bfloat16_rn(a), y = __float2bfloat16_rn(b);
    uint16_t u, v;
    memcpy(&u, &x, 2), memcpy(&v, &y, 2);
    return (uint32_t)u | (uint32_t)v << 16;
}

// The tile of CTA slot t: order 0 (along M) panels of `panel` weight tiles, a panel's weight tiles fastest and its position tiles in turn;
// order 1 (along N) panels of position tiles, the same with the roles swapped. Panel 1, order 1: the weight tiles fastest (no panels).
__device__ __forceinline__ void tile_of(const Args &a, int t, int &wt, int &pt) {
    const int P = a.panel;
    if (a.order == 0) {
        const int span = P * a.ntp, pan = t / span, in = t - pan * span, g0 = pan * P, gsz = min(P, a.ntw - g0);
        wt = g0 + in % gsz, pt = in / gsz;
    } else {
        const int span = P * a.ntw, pan = t / span, in = t - pan * span, g0 = pan * P, gsz = min(P, a.ntp - g0);
        pt = g0 + in % gsz, wt = in / gsz;
    }
}

// One stage of mx8w_gemm by cp.async: 8 16-byte copies of each operand a thread, a scale word a position, the
// 4 weight tiles' words. Positions past n: copies of the last.
template <int NCT>
__device__ __forceinline__ void load_stage(const Args &a, int r0, int c0, int gk, int s, uint8_t *b) {
    const int tid = threadIdx.x, kb0 = s * kNB, n = a.n;
#pragma unroll
    for (int i = 0; i < kBM * 8 / NCT; i++) {
        const int q = tid + NCT * i, r = q >> 3, c = q & 7;
        cp16(b + r * kRP + c * 16, a.xc + (size_t)min(c0 + r, n - 1) * a.ldx + gk + (size_t)kb0 * 32 + c * 16);
        cp16(b + kOffW + r * kRP + c * 16, a.w + (size_t)(r0 + r) * a.k + (size_t)kb0 * 32 + c * 16);
    }
    if (tid < kBM) cp4(b + kOffXS + tid * 4, a.xs + (size_t)min(c0 + tid, n - 1) * (a.ldx / 32) + gk / 32 + kb0);
    if (tid < 4) cp4(b + kOffWS + tid * 4, a.ws + (size_t)(r0 / 32 + tid) * (a.k / 32) + kb0);
    commit();
}

// A warp's MMAs on one stage: positions wp * WPOS .. + WPOS - 1 (MT tiles of 16, A) by weight rows ww * 64 .. + 63 (8 tiles of 8, B),
// the 4 blocks in order.
template <int MT, int WPOS>
__device__ __forceinline__ void compute_stage(const uint8_t *b, float (&acc)[MT][8][4], int wp, int ww, int lane) {
    const int g = lane >> 2, t = lane & 3;
    uint32_t sa[MT], sb[2];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) sa[mt] = *(const uint32_t *)(b + kOffXS + (wp * WPOS + mt * 16 + g + 8 * (t & 1)) * 4);
    sb[0] = *(const uint32_t *)(b + kOffWS + (ww * 2) * 4), sb[1] = *(const uint32_t *)(b + kOffWS + (ww * 2 + 1) * 4);
    const uint8_t *xa = b + (wp * WPOS + (lane & 7) + 8 * ((lane >> 3) & 1)) * kRP + 16 * (lane >> 4);
    const uint8_t *wb = b + kOffW + (ww * 64 + (lane & 7) + 8 * (lane >> 4)) * kRP + 16 * ((lane >> 3) & 1);
#pragma unroll
    for (int kb = 0; kb < kNB; kb++) {
        uint32_t A[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) ldsm4(A[mt], xa + mt * 16 * kRP + kb * 32);
#pragma unroll
        for (int np = 0; np < 4; np++) {
            uint32_t B[4];
            ldsm4(B, wb + np * 16 * kRP + kb * 32);
#pragma unroll
            for (int e = 0; e < 2; e++)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) mma(acc[mt][2 * np + e], A[mt], B[2 * e], B[2 * e + 1], sa[mt], sb[np >> 1], kb, kb);
        }
    }
}

template <int MT, int WPOS, bool B16>
__device__ __forceinline__ void epilogue(const Args &a, const float (&acc)[MT][8][4], int r0, int c0, int wp, int ww, int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int pos = c0 + wp * WPOS + mt * 16 + g + 8 * h;
            if (pos >= a.n) continue;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const size_t at = (size_t)pos * a.rows + r0 + ww * 64 + nt * 8 + 2 * t;
                float v0 = acc[mt][nt][2 * h], v1 = acc[mt][nt][2 * h + 1];
                if constexpr (B16) {
                    *(uint32_t *)((uint16_t *)a.y + at) = bf16x2(v0, v1);
                } else {
                    if (a.round_out) v0 = bf16r(v0), v1 = bf16r(v1);
                    uint2 u;
                    u.x = __float_as_uint(v0), u.y = __float_as_uint(v1);
                    *(uint2 *)((float *)a.y + at) = u;
                }
            }
        }
}

// grid: a.tiles CTAs, 128 threads (4 warps, 2 x 2 of 64 positions x 64 rows), kSmem bytes.
template <bool B16>
__global__ void __launch_bounds__(128, 1) mx8w_gemm(const Args a) {
    extern __shared__ __align__(128) uint8_t mx8w_sm[];
    constexpr int NCT = 128, WPS = 2, WPOS = kBM / WPS, MT = WPOS / 16;
    pdl_wait();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wp = warp % WPS, ww = warp / WPS;
    const int nst = a.k / kKS, tile = blockIdx.x;
    if (tile >= a.tiles) return;
    int wt, pt;
    tile_of(a, tile, wt, pt);
    const int r0 = wt * kBN, c0 = pt * kBM, gk = a.group_rows > 0 ? r0 / a.group_rows * a.k : 0;
    int buf = 0;
    load_stage<NCT>(a, r0, c0, gk, 0, mx8w_sm);
    float acc[MT][8][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int v = 0; v < 4; v++) acc[i][j][v] = 0.f;
    for (int s = 0; s < nst; s++) {
        if (s + 1 < nst) {
            load_stage<NCT>(a, r0, c0, gk, s + 1, mx8w_sm + (buf ^ 1) * kStage);
            wait_n<1>();
        } else {
            wait_n<0>();
        }
        __syncthreads();
        compute_stage<MT, WPOS>(mx8w_sm + buf * kStage, acc, wp, ww, lane);
        __syncthreads();
        buf ^= 1;
    }
    epilogue<MT, WPOS, B16>(a, acc, r0, c0, wp, ww, lane);
}

// mx8_enc's expressions (kernels_pfmx8.cu): one warp a block of 32 values of x into E4M3 codes and a UE8M0 byte.
__global__ void k_w8_enc(const float *x, uint8_t *codes, uint8_t *scales, int nblocks) {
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

// Whether this build's kernels carry the block-scaled MMA (read once from the device).
bool hw_ok() {
    static int ok = -1;
    if (ok < 0) {
#if defined(ES_EMU)
        ok = 1;
#else
        int v = 0;
        if (cudaMemcpyFromSymbol(&v, mx8w_hw, sizeof v) != cudaSuccess) cudaGetLastError(), v = 0;
        ok = v != 0;
#endif
    }
    return ok;
}

// The CTA order measured best on a DGX Spark (each raster x panel for each shape, against CUTLASS's and TileLang's orders) by shape
// and positions (n <= 4096 as 2048, <= 11585 as 8192, else as 16384): the shapes whose weights fit L2 (wq_a, wkv, w1 / w3, w2) the weight
// tiles fastest; wq_b along M with panels of 4 / 1 / 8; wo_b along N with panels of 8 at 2048, along M with 8 above; any other shape
// along M with panels of 8 (mx8_gemm's).
void raster_for(int rows, int k, int n, int &order, int &panel) {
    const int mb = n <= 4096 ? 0 : n <= 11585 ? 1 : 2;
    order = 0, panel = 8;
    if ((rows == 1280 && k == 5120) || (rows == 512 && k == 5120) || (rows == 2304 && k == 5120) || (rows == 5120 && k == 2304)) {
        order = 1, panel = 1;
    } else if (rows == 32768 && k == 1280) {
        order = 0, panel = mb == 0 ? 4 : mb == 1 ? 1 : 8;
    } else if (rows == 5120 && k == 8192) {
        order = mb == 0 ? 1 : 0, panel = 8;
    }
}

bool shape_ok(const void *y, const void *w, const void *s, const void *xc, const void *xs, int ldx, int rows, int k, int n, int group_rows) {
    return n > 0 && rows % 128 == 0 && k % kKS == 0 && ldx % 128 == 0 && ldx == (group_rows > 0 ? rows / group_rows * k : k) &&
           !(group_rows > 0 && (group_rows % 128 || rows % group_rows)) && !((uintptr_t)w & 15) && !((uintptr_t)xc & 15) && !((uintptr_t)y & 7) &&
           !((uintptr_t)xs & 3) && !((uintptr_t)s & 3) && hw_ok();
}

template <bool B16>
int run_w(const Args &a, cudaStream_t st) {
    static int attr = -1;
    if (attr < 0) {
        attr = cudaFuncSetAttribute(mx8w_gemm<B16>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess;
        if (!attr) cudaGetLastError();
    }
    if (!attr) return 0;
    launch(mx8w_gemm<B16>, dim3((unsigned)a.tiles), 128, kSmem, st, a);
    return 1;
}

Args args_of(void *y, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n, int round_out, int group_rows,
             int order, int panel) {
    Args a = {};
    a.w = (const uint8_t *)w, a.ws = (const uint8_t *)s, a.xc = xc, a.xs = xs, a.y = y;
    a.rows = rows, a.k = k, a.n = n, a.ldx = ldx, a.group_rows = group_rows, a.round_out = round_out;
    a.order = order, a.panel = panel, a.ntw = rows / kBN, a.ntp = (n + kBM - 1) / kBM, a.tiles = a.ntw * a.ntp;
    return a;
}

}  // namespace w8
}  // namespace

extern "C" {

// mx8w_gemm (FP32 output rounded to BF16 when round_out, the CTA order of raster_for) on inputs already in codes (xc [n][ldx], xs
// [n][ldx / 32] as mx8_enc leaves them): y [n][rows] with every bit of stbl_pf_fp8n_codes's. 0 (nothing queued): a shape, alignment or
// build it does not take (K and ldx multiples of 128 too); the caller then takes stbl_pf_fp8n_codes.
int stbl_pf_mx8w_codes(float *y, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n, int round_out,
                       int group_rows, cudaStream_t st) {
    if (!w8::shape_ok(y, w, s, xc, xs, ldx, rows, k, n, group_rows)) return 0;
    int order, panel;
    w8::raster_for(rows, k, n, order, panel);
    static bool said = false;
    if (!said)
        fprintf(stderr, "stbl: STBL_PF_PARTS W: the FP8 linears through kernels_pfmx8w.cu (128 x 128 x 128 tiles, every bit of n's; said once)\n");
    said = true;
    return w8::run_w<false>(w8::args_of(y, w, s, xc, xs, ldx, rows, k, n, round_out, group_rows, order, panel), st);
}

// stbl_pf_mx8w_codes with the output in BF16, y16 [n][rows]: each the BF16 value that round_out leaves in stbl_pf_mx8w_codes's FP32
// output (for readers that take BF16: core/pf_fast.cu pff_codes16, STBL_PF_PARTS D). 0 (nothing queued): as stbl_pf_mx8w_codes.
int stbl_pf_mx8w_codes16(void *y16, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n,
                         int group_rows, cudaStream_t st) {
    if (!w8::shape_ok(y16, w, s, xc, xs, ldx, rows, k, n, group_rows)) return 0;
    int order, panel;
    w8::raster_for(rows, k, n, order, panel);
    return w8::run_w<true>(w8::args_of(y16, w, s, xc, xs, ldx, rows, k, n, 1, group_rows, order, panel), st);
}

// stbl_pf_fp8n (kernels_pfmx8.cu) with the GEMM of stbl_pf_mx8w_codes: x's codes into xc / xs (k_w8_enc, mx8_enc's), then mx8w_gemm. 0: as
// stbl_pf_mx8w_codes, nothing written.
int stbl_pf_mx8w(float *y, const void *w, const void *s, const float *x, int ldx, int rows, int k, int n, int round_out, int group_rows, uint8_t *xc,
                 uint8_t *xs, cudaStream_t st) {
    if (!w8::shape_ok(y, w, s, xc, xs, ldx, rows, k, n, group_rows)) return 0;
    const int nb = (int)((size_t)n * ldx / 32);
    launch(w8::k_w8_enc, GRID(nb, 8), 256, 0, st, x, xc, xs, nb);
    return stbl_pf_mx8w_codes(y, w, s, xc, xs, ldx, rows, k, n, round_out, group_rows, st);
}

}  // extern "C"
