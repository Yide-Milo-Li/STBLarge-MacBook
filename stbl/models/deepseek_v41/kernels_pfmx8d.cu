// STBL_PF_PARTS T (core/pf_fast.cu, with W; default off): W's GEMMs (kernels_pfmx8w.cu) on a persistent tensor-copy GEMM, every output bit
// the same as W's and so as kernels_pfmx8.cu's mx8_gemm: each output is one FP32 accumulator from 0 with the K blocks of 32 chained in order,
// one block-scaled MMA (m16n8k32 kind::mxf8f6f4 block_scale scale_vec::1X, e4m3 x e4m3, ue8m0) a block, on the same codes and scale bytes,
// the inputs as A and the weights as B (W's roles).
//
// mx8d_gemm: a CTA tile of 128 positions x 128 weight rows, 128 K (4 blocks) a stage, two stages; at most one CTA an SM, each taking every
// gridDim.x-th tile in the order of pf_raster_for (pf_raster.h, W's). A producer warp fills a stage once the compute warps let it go: lane 0 the
// expected bytes and two 2D tensor copies to the CTA's own shared memory (the inputs' 128 x 128 bytes and the weights', rows of 128 bytes in
// the hardware's 128-byte swizzle; positions past n read as zeros), every lane its scale words by 4-byte cp.async, committed and waited for
// before its arrival on the stage's full mbarrier (1 + 32 arrivals). 4 compute warps of 64 positions x 64 rows read the fragments by
// ldmatrix.x4 (the 16-byte column XOR'd by the row's address bits 7..9); after a stage's reads each compute lane runs a proxy fence
// (fence.proxy.async: its shared-memory reads ordered before the next tensor copies into the stage, async-proxy writes), then the warp lets
// the stage go (empty mbarrier, 4 arrivals). The epilogue goes through each warp's 8 KiB of shared memory and 2D tensor stores (clipped at
// n), in flight while the next tile computes. The instances: 0x69ca (BF16 output, each the BF16 value of the FP32 one), 0x69c2 (FP32
// output, rounded to BF16 when round_out) and 0xe9ca (STBL_PF_PARTS E: 0x69ca's values as the codes and scale bytes kernels_pfw16.cu's k_w16_rq
// gives them, a block of 32 rows being one half of a warp's epilogue).
// A compile unit with arch-specific instructions (arch_a.mk), linked after everything else; nothing else calls its kernels, and the decode
// path never does. Host side: the tensor maps are encoded per call and the last 8 kept (under a lock: callers on several threads are safe);
// the kernels take them by value (__grid_constant__).
#include "ops/common.cuh"
#include "models/deepseek_v41/pf_raster.h"

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>
#include <mutex>
#include <vector>

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define MX8D_HW 1
#else
#define MX8D_HW 0
#endif

__device__ int mx8d_hw = MX8D_HW;

namespace {
namespace w8d {

constexpr int kBN = 128, kKS = 128, kNB = kKS / 32;
// The layout from a 1024-aligned base: the stages' tiles (inputs BM x 128 bytes, then the weights' 128 x 128), the stages' scale words (BM
// positions, 4 weight tiles), the full and empty mbarriers, each compute warp's 8 KiB for the epilogue. CFG: 2 persistent, 8 BF16 output,
// 0x80 the epilogue by tensor stores, 0x800 the scale words committed and waited for, 0x2000 the loads to .shared::cta, 0x4000 the proxy fence,
// 0x8000 (with 8) the output as E4M3 codes and UE8M0 bytes.
template <int CFG>
struct DL {
    static constexpr bool B16 = (CFG & 8) != 0, RQ = (CFG & 0x8000) != 0;
    static constexpr int BM = 128, NS = 2, NCW = 4, PT = 32, THREADS = 32 * NCW + PT;
    static constexpr int TX = BM * 128, TS = TX + 128 * 128, OffSC = NS * TS, SCB = BM * 4 + 16, OffBar = OffSC + NS * SCB;
    static constexpr int OffStg = (OffBar + 2 * NS * 8 + 127) & ~127, Layout = OffStg + NCW * 8192;
    static constexpr int Smem = Layout + 1024 <= 101376 ? Layout + 1024 : 101376;  // the slack for the 1024-alignment, as far as it fits
    static_assert((CFG == 0x69ca || CFG == 0x69c2 || CFG == 0xe9ca) && Layout <= 101376 && TS % 1024 == 0 && SCB % 16 == 0, "mx8d: the instances' layout");
};

struct Args {
    const uint8_t *w, *ws, *xc, *xs;
    void *y;
    int rows, k, n, ldx, group_rows, round_out, order, panel, ntw, ntp, tiles;
};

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
__device__ __forceinline__ void cp_wait_all() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_all;" ::: "memory");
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
// The CPU emulation (as kernels_pfmx8w.cu's): ldmatrix.m8n8.x4.b16 from the PTX ISA (lane 8j + r gives row r of matrix j, 16-byte
// aligned; register j of lane l holds row l / 4 of matrix j, its bytes 4 (l % 4) .. + 3); the MMA as the block's sum exact (double)
// times both scales plus C, rounded to FP32 once (whether the hardware rounds so only the GPU says); an mbarrier as a count of pending
// arrivals, a transaction count and a phase bit.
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
struct EmuBar {
    const void *at;
    int count, pend, phase;
    long tx;
};
inline std::vector<EmuBar> g_w8_bars;
inline EmuBar &emu_bar(const void *p) {
    for (auto &b : g_w8_bars)
        if (b.at == p) return b;
    emu_die("mbarrier: not initialized");
}
inline void emu_bar_step(EmuBar &b) {
    if (b.pend == 0 && b.tx == 0) b.phase ^= 1, b.pend = b.count;
    g_emu.idle = 0;
}
#endif

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void *p) {
#if MX8D_HW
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
#if MX8D_HW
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

// The mbarriers (a full and an empty one a stage).
__device__ __forceinline__ void bar_init(uint64_t *b, int count) {
#if MX8D_HW
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    for (auto &e : g_w8_bars)
        if (e.at == b) {
            e = EmuBar{b, count, count, 0, 0};
            return;
        }
    g_w8_bars.push_back(EmuBar{b, count, count, 0, 0});
#else
    (void)b, (void)count;
#endif
}
__device__ __forceinline__ void bar_fence_init() {
#if MX8D_HW
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}
__device__ __forceinline__ void bar_arrive(uint64_t *b) {
#if MX8D_HW
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    EmuBar &e = emu_bar(b);
    if (e.pend <= 0) emu_die("mbarrier: more arrivals than its count");
    e.pend--;
    emu_bar_step(e);
#else
    (void)b;
#endif
}
__device__ __forceinline__ void bar_arrive_tx(uint64_t *b, uint32_t bytes) {
#if MX8D_HW
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    EmuBar &e = emu_bar(b);
    if (e.pend <= 0) emu_die("mbarrier: more arrivals than its count");
    e.tx += bytes, e.pend--;
    emu_bar_step(e);
#else
    (void)b, (void)bytes;
#endif
}
// Waits until the phase of parity `parity` is complete (a fresh barrier: parity 1 at once, parity 0 after its first phase).
__device__ __forceinline__ void bar_wait(uint64_t *b, int parity) {
#if MX8D_HW
    uint32_t done = 0;
    while (!done)
        asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                     : "=r"(done)
                     : "r"(smem_u32(b)), "r"(parity)
                     : "memory");
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    while (emu_bar(b).phase == (parity & 1)) emu_yield();
#else
    (void)b, (void)parity;
#endif
}

// 2D tensor copies (the box at {c0 (innermost, elements), c1} of map m; loads to the CTA's own shared memory (.shared::cta, PTX 8.6),
// complete on mbarrier b, rows past the tensor's end read as zeros; stores clip them), the bulk async-groups of the stores, the proxy fence.
__device__ __forceinline__ void tma_load2d(void *dst, const CUtensorMap *m, int c0, int c1, uint64_t *b) {
#if MX8D_HW
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(smem_u32(dst)),
                 "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(smem_u32(b))
                 : "memory");
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    const EmuTmap &t = emu_tmap(m);
    if (((uintptr_t)dst & 127) || t.swz != 128 || t.esz != 1 || t.b0 != 128) emu_die("tma load: not a 128-byte swizzled box at a 128-aligned address");
    for (uint32_t r = 0; r < t.b1; r++)
        for (int c = 0; c < 8; c++) {
            uint8_t *d = (uint8_t *)dst + r * 128 + ((c ^ (int)((((uintptr_t)dst + r * 128) >> 7) & 7)) << 4);
            const uint64_t gr = (uint64_t)c1 + r, gc = (uint64_t)c0 + 16 * c;
            if (gr < t.d1 && gc + 16 <= t.d0) memcpy(d, t.base + gr * t.stride + gc, 16);
            else if (gr < t.d1 && gc < t.d0) emu_die("tma load: a 16-byte column partly out of the tensor");
            else memset(d, 0, 16);
        }
    EmuBar &e = emu_bar(b);
    e.tx -= (long)t.b1 * 128;
    emu_bar_step(e);
#else
    (void)dst, (void)m, (void)c0, (void)c1, (void)b;
#endif
}
__device__ __forceinline__ void tma_store2d(const CUtensorMap *m, int c0, int c1, const void *src) {
#if MX8D_HW
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" ::"l"((uint64_t)m), "r"(c0), "r"(c1), "r"(smem_u32(src))
                 : "memory");
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    const EmuTmap &t = emu_tmap(m);
    if (((uintptr_t)src & 127) || t.swz != 0) emu_die("tma store: not a plain box at a 128-aligned address");
    for (uint32_t r = 0; r < t.b1; r++)
        for (uint32_t e = 0; e < t.b0; e++) {
            const uint64_t gr = (uint64_t)c1 + r, gc = (uint64_t)c0 + e;
            if (gr < t.d1 && gc < t.d0) memcpy((uint8_t *)t.base + gr * t.stride + gc * t.esz, (const uint8_t *)src + (r * t.b0 + e) * t.esz, t.esz);
        }
#else
    (void)m, (void)c0, (void)c1, (void)src;
#endif
}
__device__ __forceinline__ void bulk_commit() {
#if MX8D_HW
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void bulk_wait_read() {  // at most N of this thread's store groups still reading shared memory
#if MX8D_HW
    asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void bulk_wait_all() {
#if MX8D_HW
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
}
__device__ __forceinline__ void fence_async_smem() {
#if MX8D_HW
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t bf16x2(float a, float b) {
    const __nv_bfloat16 x = __float2bfloat16_rn(a), y = __float2bfloat16_rn(b);
    uint16_t u, v;
    memcpy(&u, &x, 2), memcpy(&v, &y, 2);
    return (uint32_t)u | (uint32_t)v << 16;
}

// The tile of CTA slot t (kernels_pfmx8w.cu's): order 0 (along M) panels of `panel` weight tiles, a panel's weight tiles fastest and its
// position tiles in turn; order 1 (along N) panels of position tiles, the same with the roles swapped.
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

// A warp's MMAs on one stage, its 64 positions wp * 64 .. (A, 4 tiles of 16) by weight rows ww * 64 .. (B, 8 tiles of 8), the 4 blocks in
// order; the rows are 128 bytes in the 128-byte swizzle (16-byte column c of a row at c ^ (row address bits 7..9); the tiles are 1024-aligned
// and the rows a lane reads are 8-aligned plus lane & 7, so the XOR is lane & 7).
template <int BM>
__device__ __forceinline__ void compute_sw(const uint8_t *X, const uint8_t *W, const uint8_t *SC, float (&acc)[4][8][4], int wp, int ww, int lane) {
    const int g = lane >> 2, t = lane & 3, x7 = lane & 7;
    uint32_t sa[4], sb[2];
#pragma unroll
    for (int mt = 0; mt < 4; mt++) sa[mt] = *(const uint32_t *)(SC + (wp * 64 + mt * 16 + g + 8 * (t & 1)) * 4);
    sb[0] = *(const uint32_t *)(SC + BM * 4 + (ww * 2) * 4), sb[1] = *(const uint32_t *)(SC + BM * 4 + (ww * 2 + 1) * 4);
    const uint8_t *xa = X + (wp * 64 + (lane & 7) + 8 * ((lane >> 3) & 1)) * 128, *wb = W + (ww * 64 + (lane & 7) + 8 * (lane >> 4)) * 128;
    const int ha = lane >> 4, hb = (lane >> 3) & 1;
#pragma unroll
    for (int kb = 0; kb < 4; kb++) {
        uint32_t A[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; mt++) ldsm4(A[mt], xa + mt * 16 * 128 + (((2 * kb + ha) ^ x7) << 4));
#pragma unroll
        for (int np = 0; np < 4; np++) {
            uint32_t B[4];
            ldsm4(B, wb + np * 16 * 128 + (((2 * kb + hb) ^ x7) << 4));
#pragma unroll
            for (int e = 0; e < 2; e++)
#pragma unroll
                for (int mt = 0; mt < 4; mt++) mma(acc[mt][2 * np + e], A[mt], B[2 * e], B[2 * e + 1], sa[mt], sb[np >> 1], kb, kb);
        }
    }
}

// A warp's 64 positions x 64 rows through its 8 KiB: two halves of 32 rows (BF16: one buffer each, the store of a half in flight while the
// other is written; FP32: one buffer of 64 x 32, written again once its store has read it). Lane 0 issues and waits.
template <bool B16>
__device__ __forceinline__ void epilogue_tma(const Args &a, const CUtensorMap *ty, const float (&acc)[4][8][4], uint8_t *stg, int r0, int c0, int wp, int ww,
                                             int lane) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        uint8_t *buf = stg + (B16 ? h * 4096 : 0);
        if (lane == 0) {
            if constexpr (B16) bulk_wait_read<1>();
            else bulk_wait_read<0>();
        }
        __syncwarp();
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int p = mt * 16 + g + 8 * hh, col = j * 8 + 2 * t;
                    float v0 = acc[mt][4 * h + j][2 * hh], v1 = acc[mt][4 * h + j][2 * hh + 1];
                    if constexpr (B16) {
                        *(uint32_t *)(buf + p * 64 + col * 2) = bf16x2(v0, v1);
                    } else {
                        if (a.round_out) v0 = bf16r(v0), v1 = bf16r(v1);
                        uint2 u;
                        u.x = __float_as_uint(v0), u.y = __float_as_uint(v1);
                        *(uint2 *)(buf + p * 128 + col * 4) = u;
                    }
                }
        fence_async_smem();
        __syncwarp();
        if (lane == 0) {
            tma_store2d(ty, r0 + ww * 64 + h * 32, c0 + wp * 64, buf);
            bulk_commit();
        }
    }
}

// epilogue_tma of 0xe9ca: each half's 32 rows of a position are a block of 32, held by a quad (8 values a lane): k_w16_rq's expressions on their
// BF16 values, the codes through the half's buffer (32 bytes a position) and a tensor store into a.y [n][rows], the two halves' scale bytes
// together into the rows' [n][rows / 32] that follow the codes.
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ void epilogue_rq(const Args &a, const CUtensorMap *ty, const float (&acc)[4][8][4], uint8_t *stg, int r0, int c0, int wp, int ww,
                                            int lane) {
    const int g = lane >> 2, t = lane & 3;
    uint8_t *ys = (uint8_t *)a.y + (size_t)a.n * a.rows;
    uint32_t sbs[8];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        uint8_t *buf = stg + h * 4096;
        if (lane == 0) bulk_wait_read<1>();
        __syncwarp();
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int p = mt * 16 + g + 8 * hh, pos = c0 + wp * 64 + p;
                float v[8], x = 0.f;
#pragma unroll
                for (int i = 0; i < 8; i++) v[i] = bf16r(acc[mt][4 * h + (i >> 1)][2 * hh + (i & 1)]), x = fmaxf(x, fabsf(v[i]));
                const float amax = fmaxf(quad_max(x), 1e-4f);  // quant8_warp
                const float sc = pow2_ceil(amax * (1.0f / 448.0f));
                x = 0.f;
#pragma unroll
                for (int i = 0; i < 8; i++) v[i] = bf16r(e4m3_round(fminf(fmaxf(v[i] / sc, -448.f), 448.f)) * sc), x = fmaxf(x, fabsf(v[i]));
                const float m = quad_max(x);  // mx8_enc
                uint32_t sb = 127;
                float inv = 0.f;
                if (!(m <= 3.4028235e38f)) {
                    sb = 255;
                } else if (m > 0.f) {
                    int e = (int)((__float_as_uint(m) >> 23) & 0xffu) - 127 - 8;
                    e = max(e, -126);
                    if (__fmul_rn(m, __uint_as_float((uint32_t)(127 - e) << 23)) > 448.f) e++;
                    inv = __uint_as_float((uint32_t)(127 - e) << 23);
                    sb = (uint32_t)(e + 127);
                }
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    uint32_t c[2];
#pragma unroll
                    for (int i = 0; i < 2; i++) c[i] = inv != 0.f ? __nv_fp8_e4m3(__fmul_rn(v[2 * j + i], inv)).__x : (__float_as_uint(v[2 * j + i]) >> 24) & 0x80u;
                    *(uint16_t *)(buf + p * 32 + j * 8 + 2 * t) = (uint16_t)(c[0] | c[1] << 8);
                }
                if (h == 0) sbs[2 * mt + hh] = sb;
                else if (t == 0 && pos < a.n) *(uint16_t *)(ys + (size_t)pos * (a.rows / 32) + (r0 + ww * 64) / 32) = (uint16_t)(sbs[2 * mt + hh] | sb << 8);
            }
        fence_async_smem();
        __syncwarp();
        if (lane == 0) {
            tma_store2d(ty, r0 + ww * 64 + h * 32, c0 + wp * 64, buf);
            bulk_commit();
        }
    }
}

// grid: at most one CTA an SM, each taking every gridDim.x-th tile; DL<CFG>::THREADS threads, DL<CFG>::Smem bytes. The producer (warp NCW)
// fills stage q % NS once the compute warps let it go: lane 0 the expected bytes and the two tensor copies, every lane its scale words by
// cp.async, committed and waited for before its arrival (full: 1 + 32 arrivals); each compute warp lets a stage go after its MMAs and every
// lane's proxy fence (empty: NCW arrivals).
template <int CFG>
__global__ void __launch_bounds__(DL<CFG>::THREADS, 1)
    mx8d_gemm(const Args a, const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap ty) {
    using L = DL<CFG>;
    extern __shared__ __align__(128) uint8_t mx8d_sm[];
    const uint32_t mis = (1024 - (uint32_t)(MX8D_HW ? smem_u32(mx8d_sm) : (uint32_t)(uintptr_t)mx8d_sm)) & 1023;
    if (mis + L::Layout > (uint32_t)L::Smem) return;  // (the base too far from 1024-aligned for the slack; nothing written)
    uint8_t *sm = mx8d_sm + mis;
    uint64_t *full = (uint64_t *)(sm + L::OffBar), *empty = full + L::NS;
    pdl_wait();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nst = a.k / kKS, step = (int)gridDim.x;
    if (tid == 0) {
        for (int s = 0; s < L::NS; s++) bar_init(full + s, 33), bar_init(empty + s, L::NCW);
        bar_fence_init();
    }
    __syncthreads();
    if (warp >= L::NCW) {
        if (warp > L::NCW) return;
        int q = 0;
        for (int tile = blockIdx.x; tile < a.tiles; tile += step) {
            int wt, pt;
            tile_of(a, tile, wt, pt);
            const int r0 = wt * 128, c0 = pt * L::BM, gk = a.group_rows > 0 ? r0 / a.group_rows * a.k : 0;
            for (int s = 0; s < nst; s++, q++) {
                const int buf = q % L::NS;
                bar_wait(empty + buf, ((q / L::NS) & 1) ^ 1);
                uint8_t *X = sm + buf * L::TS, *SC = sm + L::OffSC + buf * L::SCB;
                if (lane == 0) {
                    bar_arrive_tx(full + buf, (uint32_t)L::TS);
                    tma_load2d(X, &tx, gk + s * kKS, c0, full + buf);
                    tma_load2d(X + L::TX, &tw, s * kKS, r0, full + buf);
                }
#pragma unroll
                for (int i = lane; i < L::BM; i += 32) cp4(SC + i * 4, a.xs + (size_t)min(c0 + i, a.n - 1) * (a.ldx / 32) + gk / 32 + s * kNB);
                if (lane < 4) cp4(SC + L::BM * 4 + lane * 4, a.ws + (size_t)(r0 / 32 + lane) * (a.k / 32) + s * kNB);
                commit();  // this lane's scale words landed before its arrival
                wait_n<0>();
                bar_arrive(full + buf);
            }
        }
        cp_wait_all();
        return;
    }
    constexpr int WPS = L::BM / 64;
    const int wp = warp % WPS, ww = warp / WPS;
    int q = 0;
    for (int tile = blockIdx.x; tile < a.tiles; tile += step) {
        int wt, pt;
        tile_of(a, tile, wt, pt);
        float acc[4][8][4];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int v = 0; v < 4; v++) acc[i][j][v] = 0.f;
        for (int s = 0; s < nst; s++, q++) {
            const int buf = q % L::NS;
            bar_wait(full + buf, (q / L::NS) & 1);
            compute_sw<L::BM>(sm + buf * L::TS, sm + buf * L::TS + L::TX, sm + L::OffSC + buf * L::SCB, acc, wp, ww, lane);
            fence_async_smem();  // this lane's reads of the stage before the tensor copies that will refill it
            __syncwarp();
            if (lane == 0) bar_arrive(empty + buf);
        }
        if constexpr (L::RQ) epilogue_rq(a, &ty, acc, sm + L::OffStg + warp * 8192, wt * 128, pt * L::BM, wp, ww, lane);
        else epilogue_tma<L::B16>(a, &ty, acc, sm + L::OffStg + warp * 8192, wt * 128, pt * L::BM, wp, ww, lane);
    }
    if (lane == 0) bulk_wait_all();
}

// Whether this build's kernels carry the block-scaled MMA (read once from the device; the engine runs on one device).
bool hw_ok() {
    static const bool ok = [] {
#if defined(ES_EMU)
        return true;
#else
        int v = 0;
        if (cudaMemcpyFromSymbol(&v, mx8d_hw, sizeof v) != cudaSuccess) cudaGetLastError(), v = 0;
        return v != 0;
#endif
    }();
    return ok;
}

// W's shapes (K, ldx and the rows multiples of 128; grouped: groups of a multiple of 128 rows), the operands 16-byte aligned, y 16-byte
// aligned (the tensor stores), the scale bytes 4-byte aligned; any n > 0 (a tile past n: its loads read zeros, its scales the last
// position's, its stores clipped).
bool shape_ok(const void *y, const void *w, const void *s, const void *xc, const void *xs, int ldx, int rows, int k, int n, int group_rows) {
    return n > 0 && rows % 128 == 0 && k % kKS == 0 && ldx % 128 == 0 && ldx == (group_rows > 0 ? rows / group_rows * k : k) &&
           !(group_rows > 0 && (group_rows % 128 || rows % group_rows)) && !((uintptr_t)w & 15) && !((uintptr_t)xc & 15) && !((uintptr_t)y & 15) &&
           !((uintptr_t)xs & 3) && !((uintptr_t)s & 3) && hw_ok();
}

// A 2D tensor map: d0 elements of the type innermost (rows `stride` bytes apart), d1 rows, boxes of b0 x b1. The last 8 built are kept
// (a layer's input and output buffers are the same call after call), the lookup and the encoding under one lock.
bool tmap2d(CUtensorMap *m, CUtensorMapDataType t, const void *p, uint64_t d0, uint64_t d1, uint64_t stride, uint32_t b0, uint32_t b1, CUtensorMapSwizzle sw) {
    struct Kept {
        uint64_t key[7];
        CUtensorMap m;
    };
    static Kept kept[8];
    static int nkept = 0, next = 0;
    static std::mutex mu;
    const uint64_t key[7] = {(uint64_t)t, (uint64_t)(uintptr_t)p, d0, d1, stride, (uint64_t)b0 << 32 | b1, (uint64_t)sw};
    std::lock_guard<std::mutex> lk(mu);
    for (int i = 0; i < nkept; i++)
        if (!memcmp(kept[i].key, key, sizeof key)) return *m = kept[i].m, true;
    const cuuint64_t dim[2] = {d0, d1}, str[1] = {stride};
    const cuuint32_t box[2] = {b0, b1}, es[2] = {1, 1};
    if (cuTensorMapEncodeTiled(m, t, 2, (void *)p, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    memcpy(kept[next].key, key, sizeof key), kept[next].m = *m;
    next = (next + 1) % 8, nkept = nkept < 8 ? nkept + 1 : 8;
    return true;
}

// One GEMM: the three maps, then (x not null) x's codes into xc / xs (stbl_pf_w16_enc, mx8_enc's), then the kernel. 0: nothing queued.
template <int CFG>
int run_d(const Args &a0, const float *x, cudaStream_t st) {
    using L = DL<CFG>;
    static const bool attr = [] {
        const bool ok = cudaFuncSetAttribute(mx8d_gemm<CFG>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::Smem) == cudaSuccess;
        if (!ok) cudaGetLastError();
        return ok;
    }();
    if (!attr) return 0;
    Args a = a0;
    a.ntp = (a.n + L::BM - 1) / L::BM, a.tiles = a.ntw * a.ntp;
    CUtensorMap tx, tw, ty;
    if (!tmap2d(&tx, CU_TENSOR_MAP_DATA_TYPE_UINT8, a.xc, (uint64_t)a.ldx, (uint64_t)a.n, (uint64_t)a.ldx, kKS, L::BM, CU_TENSOR_MAP_SWIZZLE_128B) ||
        !tmap2d(&tw, CU_TENSOR_MAP_DATA_TYPE_UINT8, a.w, (uint64_t)a.k, (uint64_t)a.rows, (uint64_t)a.k, kKS, kBN, CU_TENSOR_MAP_SWIZZLE_128B) ||
        !tmap2d(&ty, L::RQ ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : L::B16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT32, a.y, (uint64_t)a.rows,
                (uint64_t)a.n, (uint64_t)a.rows * (L::RQ ? 1 : L::B16 ? 2 : 4), 32, 64, CU_TENSOR_MAP_SWIZZLE_NONE))
        return 0;
    if (x) stbl_pf_w16_enc(x, (uint8_t *)a.xc, (uint8_t *)a.xs, (int)((size_t)a.n * a.ldx / 32), st);
    launch(mx8d_gemm<CFG>, dim3((unsigned)min(a.tiles, pf_raster_sms())), L::THREADS, L::Smem, st, a, tx, tw, ty);
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        fprintf(stderr, "stbl: STBL_PF_PARTS T: W's GEMMs through kernels_pfmx8d.cu (%s output, persistent tensor-copy tiles, every bit of W's; said once)\n",
                L::RQ ? "FP8 codes" : L::B16 ? "BF16" : "FP32");
    return 1;
}

int run(void *y, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n, int round_out, int group_rows,
        int b16, const float *x, cudaStream_t st) {
    if (!shape_ok(y, w, s, xc, xs, ldx, rows, k, n, group_rows)) return 0;
    Args a = {};
    a.w = (const uint8_t *)w, a.ws = (const uint8_t *)s, a.xc = xc, a.xs = xs, a.y = y;
    a.rows = rows, a.k = k, a.n = n, a.ldx = ldx, a.group_rows = group_rows, a.round_out = round_out, a.ntw = rows / kBN;
    pf_raster_for(rows, k, ldx, n, a.order, a.panel);
    return b16 == 2 ? run_d<0xe9ca>(a, x, st) : b16 ? run_d<0x69ca>(a, x, st) : run_d<0x69c2>(a, x, st);
}

}  // namespace w8d
}  // namespace

extern "C" {

// W's GEMM (stbl_pf_mx8w_codes, b16 0; stbl_pf_mx8w_codes16, b16 1: round_out not read) on mx8d_gemm, every bit the same, on inputs already
// in codes (xc [n][ldx], xs [n][ldx / 32] as mx8_enc leaves them): y [n][rows]. 0 (nothing queued): a shape, alignment or build it does not
// take, or a tensor map the driver does not encode; the caller then takes W's.
int stbl_pf_mx8d_codes(void *y, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n, int round_out,
                       int group_rows, int b16, cudaStream_t st) {
    return w8d::run(y, w, s, xc, xs, ldx, rows, k, n, round_out, group_rows, b16, nullptr, st);
}

// stbl_pf_mx8w (W's, kernels_pfmx8w.cu) on mx8d_gemm: x's codes into xc / xs (mx8_enc's), then the GEMM with FP32 output. 0: as
// stbl_pf_mx8d_codes, nothing written.
// stbl_pf_mx8d_rq (STBL_PF_PARTS E): stbl_pf_mx8d_codes (b16 1), then stbl_pf_w16_rq on its rows, in one kernel: yc [n][rows] codes with their
// scale bytes [n][rows / 32] right after them.
int stbl_pf_mx8d_rq(uint8_t *yc, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n, int group_rows,
                    cudaStream_t st) {
    return w8d::run(yc, w, s, xc, xs, ldx, rows, k, n, 1, group_rows, 2, nullptr, st);
}
int stbl_pf_mx8d(float *y, const void *w, const void *s, const float *x, int ldx, int rows, int k, int n, int round_out, int group_rows, uint8_t *xc,
                 uint8_t *xs, cudaStream_t st) {
    return w8d::run(y, w, s, xc, xs, ldx, rows, k, n, round_out, group_rows, 0, x, st);
}

}  // extern "C"
