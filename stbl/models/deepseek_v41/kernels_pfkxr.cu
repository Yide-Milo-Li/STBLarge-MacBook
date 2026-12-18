// DeepSeek-V4.1's routed experts in the layer-wise prefill on a persistent tensor-copy kernel (STBL_PF_PARTS X, prefill_dense.cu), every
// output bit the same as kernels_pftcx.cu's (and so kernels_pftcx2.cu's): each output is one FP32 accumulator from 0 with the K blocks of 32
// chained in order, one block-scaled MMA (m16n8k32 kind::mxf8f6f4 scale_vec::1X, .e2m1 weights x .e4m3 inputs, ue8m0) a block on the same
// codes and scale bytes; the epilogues are kernels_pftcx.cu's expressions (GU: BF16 gate and up, the SwiGLU, the routing weight, the FP8
// codes and scale byte of each 32 rows; down: the BF16 of each output into its pair's eo row). The sum over a position's experts stays in
// k_pf_moe_sum, untouched.
//
// kxr_gemm: a CTA tile of 128 weight rows (GU: 64 gate + the same 64 up rows) x w columns (w 128, 64 or 32: one per tile, by kernels_pftcx2.cu's
// widths), 128 K (4 blocks) a stage, two stages; at most one CTA an SM, each taking every gridDim.x-th entry of the launch's list. The list
// is computed from the items' counts, not stored: entry e is an item's (row tile, column tile) pair, an item's entries in a row (order 0:
// the row tiles outer, so the tiles of a row tile, the tail included, run side by side while its weights are in L2; order 1: the column tiles
// outer). A producer warp fills a stage once the compute warps let it go: lane 0 the expected bytes and the weights' 3D tensor copies (the
// expert arena as [slot][row][K] E2M1, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B: each 16 codes of a row into a 16-byte slot, its first 8 bytes,
// the layout ldmatrix .b4x16_p64 reads; rows of 128 bytes in the hardware's 128-byte swizzle), GU's inputs gathered by the pairs' rows
// (16-byte cp.async into the same swizzle) or, with XT, from a pair-ordered copy by a 2D tensor copy as down's inputs (mc is pair-ordered),
// every lane its scale words by 4-byte cp.async, then cp.async.mbarrier.arrive.noinc (full: 1 + 32 arrivals). 4 compute warps of 64 rows
// (GU: 32 gate + the same 32 up rows) x w / 2 columns read the fragments by ldmatrix (the weights' .m8n16.x4.b8x16.b4x16_p64, each byte's
// value then shifted into bits [5:2] as in kernels_pftcx2.cu; the inputs' .m8n8.x4.b16), the 16-byte column XOR'd by the row's address bits
// 7..9; after a stage's reads each compute lane runs a proxy fence (fence.proxy.async: its shared-memory reads ordered before the next tensor
// copies into the stage; F, on in every instance but the control one), then the warp lets the stage go (empty mbarrier, 4 arrivals). Each
// warp's epilogue goes through its own 8 KiB of shared memory, so the producer keeps filling the next entry's stages meanwhile.
// A compile unit with arch-specific instructions; only the prefill's routed experts call its kernels (STBL_PF_PARTS X), the decode path
// never does. Host side: the tensor
// maps are kept (under a lock) and taken by value (__grid_constant__).
#include "ops/common.cuh"

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>
#include <mutex>
#include <vector>

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define KXR_HW 1
#else
#define KXR_HW 0
#endif

__device__ int kxr_hw = KXR_HW;

namespace {
namespace kxr {

constexpr int kItems = 64, kKS = 128, NS = 2, NCW = 4, THREADS = 32 * NCW + 32;
// The layout from a 1024-aligned base: per stage the weights' 128 rows x 128 bytes, the inputs' up to 128 columns x 128 bytes, the weight
// rows' scale words, the columns' scale words; the full and empty mbarriers; each compute warp's 8 KiB for the epilogue.
constexpr int TW = 128 * 128, TX = 128 * 128, OffWS = TW + TX, OffXS = OffWS + 128 * 4, TS = OffXS + 128 * 4, OffBar = NS * TS;
constexpr int OffStg = (OffBar + 2 * NS * 8 + 127) & ~127, Layout = OffStg + NCW * 8192;
constexpr int Smem = Layout + 1024 <= 101376 ? Layout + 1024 : 101376;  // the slack for the 1024-alignment, as far as it fits
static_assert(TS % 1024 == 0 && Layout <= 101376, "kxr: two stages and the epilogue buffers fit a CTA's shared memory");

struct Args {
    int slot[kItems], q0[kItems], cnt[kItems], ent0[kItems + 1];  // an item's slot in the arena, first pair, pairs, first entry
    const uint8_t *arena;
    uint64_t sbytes, wsc[3];  // a slot's bytes; the gate, up, down scales' offsets in a slot
    const uint8_t *xc, *xs;   // GU's inputs [N][dim] (codes, scales), gathered by xi
    const int *xi, *yi;
    const float *wts;
    uint8_t *mc, *ms;  // GU's outputs = down's inputs [pairs][inter], [pairs][inter / 32]
    __nv_bfloat16 *eo;
    int ne, dim, inter, total, rows, order, wide;  // rows: the launch's row tiles; wide: every tile 128 columns
    float limit;
    int rot;  // the CTAs' entries rotated a step each round (with order 0)
};

struct Bufs {
    uint8_t *xc = nullptr, *xs = nullptr, *mc = nullptr, *ms = nullptr, *xg = nullptr;
    int N = 0, pairs = 0, dim = 0, inter = 0;
    bool said = false, said_no = false;
} g_bufs;

struct Stats {
    long long groups = 0, pairs = 0, entries = 0, tiles[3] = {0, 0, 0};
} g_st;

// kernels_pftcx2.cu's widths: 128 columns for each full 128 of an item, the rest 64 or 32 (64 + 32 above 64, 128 above 96); wide: all 128.
__host__ __device__ __forceinline__ int ntiles(int n, int wide) {
    if (wide) return (n + 127) / 128;
    const int f = n / 128, r = n - 128 * f;
    return f + (r > 96 ? 1 : r > 64 ? 2 : r > 0 ? 1 : 0);
}
__host__ __device__ __forceinline__ void tile_at(int n, int wide, int ct, int &c0, int &w) {
    const int f = n / 128;
    if (wide || ct < f) {
        c0 = 128 * ct, w = 128;
        return;
    }
    const int r = n - 128 * f;
    c0 = 128 * f, w = r > 96 ? 128 : r > 32 ? 64 : 32;
    if (r > 64 && r <= 96 && ct > f) c0 += 64, w = 32;
}
struct Ent {
    int z, rt, c0, w;
};
// Entry e of the list: the item whose entries hold it (the last z with ent0[z] <= e; items without pairs have none), then its row and column tile.
__device__ __forceinline__ Ent ent_of(const Args &a, int e) {
    int lo = 0, hi = a.ne - 1;
    while (lo < hi) {
        const int m = (lo + hi + 1) >> 1;
        if (a.ent0[m] <= e) lo = m;
        else hi = m - 1;
    }
    Ent t;
    t.z = lo;
    const int l = e - a.ent0[lo], n = a.cnt[lo], T = ntiles(n, a.wide);
    int ct;
    if (a.order == 0) t.rt = l / T, ct = l - t.rt * T;
    else ct = l / a.rows, t.rt = l - ct * a.rows;
    tile_at(n, a.wide, ct, t.c0, t.w);
    return t;
}
// A CTA's k-th entry: round k's entries are k * step .. + step - 1, one a CTA (blockIdx.x's; rot: blockIdx.x + k's, mod step, so that a CTA
// does not take the same column tile of every row tile when the item's tiles divide step).
__device__ __forceinline__ int kth(const Args &a, int k, int step) {
    return k * step + (a.rot ? (int)((blockIdx.x + (unsigned)k) % (unsigned)step) : (int)blockIdx.x);
}

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
#if defined(__CUDA_ARCH__)
    return (uint32_t)__cvta_generic_to_shared(p);
#else
    (void)p;
    return 0;
#endif
}
__device__ __forceinline__ void cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
#else
    memcpy(dst, src, 16);
#endif
}
__device__ __forceinline__ void cp4(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
#else
    memcpy(dst, src, 4);
#endif
}
__device__ __forceinline__ void cp_wait_all() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}

#if defined(ES_EMU) && !defined(__CUDA_ARCH__)
// The CPU emulation: ldmatrix from the PTX ISA (lane 8j + r gives row r of matrix j, 16-byte aligned; register j of lane l holds row l / 4 of
// matrix j, its bytes 4 (l % 4) .. + 3 (b16), or (b4x16_p64) its 4-bit elements 4 (l % 4) .. + 3 of the row's first 8 bytes, element 2i the
// low half of byte i, each in a byte's bits [3:0]); the MMA as the block's sum exact (double) times both scales plus C, rounded to FP32 once
// (whether the hardware rounds so only the GPU says); an mbarrier as a count of pending arrivals, a transaction count and a phase bit; a
// tensor copy at once (16U4_ALIGN16B: each 16 codes into the first 8 bytes of a 16-byte slot, the other 8 bytes 0xA5 here: nothing may read them).
inline const uint8_t *g_kx_rows[32][32];
inline void emu_ldsm(uint32_t (&r)[4], const void *p, bool b4) {
    const int w = threadIdx.x / 32, lane = emu_lane();
    g_kx_rows[w][lane] = (const uint8_t *)p;
    emu_warp_phase();
    for (int j = 0; j < 4; j++) {
        const uint8_t *row = g_kx_rows[w][8 * j + lane / 4];
        if ((uintptr_t)row & 15) emu_die("ldmatrix: a row address not 16-byte aligned");
        uint32_t v = 0;
        for (int e = 0; e < 4; e++) {
            const int i = 4 * (lane % 4) + e;
            v |= (b4 ? (uint32_t)(row[i / 2] >> (4 * (i & 1))) & 15u : (uint32_t)row[i]) << (8 * e);
        }
        r[j] = v;
    }
    emu_warp_phase();
}
inline double emu_e4(uint32_t c) {
    __nv_fp8_e4m3 v;
    v.__x = (uint8_t)c;
    return (double)(float)v;
}
inline double emu_e2(uint32_t c) {  // an E2M1 container: the value in bits [5:2]; the other bits must be 0 here
    static const double t[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
    if (c & 0xC3u) emu_die("mma e2m1: a container with bits outside [5:2]");
    return t[(c >> 2) & 15];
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
            for (int j = 0; j < 4; j++) A[i & 1][4 * lt + j + 16 * (i >> 1)] = emu_e2(w.a[4 * g + lt][i] >> (8 * j) & 0xffu);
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
inline std::vector<EmuBar> g_kx_bars;
inline EmuBar &emu_bar(const void *p) {
    for (auto &b : g_kx_bars)
        if (b.at == p) return b;
    emu_die("mbarrier: not initialized");
}
inline void emu_bar_step(EmuBar &b) {
    if (b.pend == 0 && b.tx == 0) b.phase ^= 1, b.pend = b.count;
    if (b.pend < 0 || b.tx < 0) emu_die("mbarrier: more arrivals or bytes than expected");
    g_emu.idle = 0;
}
#endif

// ldmatrix.m8n16.x4.b8x16.b4x16_p64 (E2M1 in 8-bit containers, bits [3:0]), then each byte's value into bits [5:2] (kernels_pftcx2.cu's).
__device__ __forceinline__ void ldsm_b4(uint32_t (&r)[4], const void *p) {
#if KXR_HW
    asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    emu_ldsm(r, p, true);
#else
    (void)p, r[0] = r[1] = r[2] = r[3] = 0;
#endif
#pragma unroll
    for (int i = 0; i < 4; i++) r[i] <<= 2;
}
// ldmatrix.m8n8.x4.b16 (the inputs' E4M3 bytes).
__device__ __forceinline__ void ldsm_b16(uint32_t (&r)[4], const void *p) {
#if KXR_HW
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    emu_ldsm(r, p, false);
#else
    (void)p, r[0] = r[1] = r[2] = r[3] = 0;
#endif
}
// D += A B, A E2M1 in containers, B E4M3; A's rows and B's columns scaled per block of 32 by byte ba of sa and byte bb of sb (UE8M0).
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb, int ba, int bb) {
#if KXR_HW
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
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
#if KXR_HW
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    for (auto &e : g_kx_bars)
        if (e.at == b) {
            e = EmuBar{b, count, count, 0, 0};
            return;
        }
    g_kx_bars.push_back(EmuBar{b, count, count, 0, 0});
#else
    (void)b, (void)count;
#endif
}
__device__ __forceinline__ void bar_fence_init() {
#if KXR_HW
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}
__device__ __forceinline__ void bar_arrive(uint64_t *b) {
#if KXR_HW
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
#if KXR_HW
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
// The arrival once every cp.async this thread issued before it has landed (.noinc: counted in the barrier's count).
__device__ __forceinline__ void bar_arrive_cp(uint64_t *b) {
#if KXR_HW
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(b)) : "memory");
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    bar_arrive(b);  // (the emulation's cp.async lands at once)
#else
    (void)b;
#endif
}
// Waits until the phase of parity `parity` is complete (a fresh barrier: parity 1 at once, parity 0 after its first phase).
__device__ __forceinline__ void bar_wait(uint64_t *b, int parity) {
#if KXR_HW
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

#if defined(ES_EMU) && !defined(__CUDA_ARCH__)
// A tensor copy's box (rank 2 or 3) into 128-byte rows in the 128-byte swizzle at a 1024-aligned address; out of the tensor: zeros.
inline void emu_tma(void *dst, const CUtensorMap *m, int c0, int c1, int c2, uint64_t *b) {
    const EmuTmap &t = emu_tmap(m);
    if (((uintptr_t)dst & 1023) || t.swz != 128 || (t.u4 ? t.b0 != 128 : t.esz != 1 || t.b0 != 128) || (t.rank == 3 && t.b2 != 1))
        emu_die("tma load: not a box of 128-byte rows in the 128-byte swizzle at a 1024-aligned address");
    for (uint32_t r = 0; r < t.b1; r++) {
        uint8_t *row = (uint8_t *)dst + r * 128;
        const int sw = (int)(((uintptr_t)row >> 7) & 7);
        const uint64_t gr = (uint64_t)c1 + r, gz = t.rank == 3 ? (uint64_t)c2 : 0;
        const bool in = gr < t.d1 && (t.rank < 3 || gz < t.d2);
        for (int j = 0; j < 8; j++) {
            uint8_t *d = row + ((j ^ sw) << 4);
            if (t.u4) {
                const uint64_t gk = (uint64_t)c0 + 16 * j;
                if (in && gk + 16 <= t.d0) memcpy(d, t.base + gz * t.stride2 + gr * t.stride + gk / 2, 8), memset(d + 8, 0xA5, 8);
                else if (in && gk < t.d0) emu_die("tma load: 16 codes partly out of the tensor");
                else memset(d, 0, 16);
            } else {
                const uint64_t gk = (uint64_t)c0 + 16 * j;
                if (in && gk + 16 <= t.d0) memcpy(d, t.base + gz * t.stride2 + gr * t.stride + gk, 16);
                else if (in && gk < t.d0) emu_die("tma load: a 16-byte column partly out of the tensor");
                else memset(d, 0, 16);
            }
        }
    }
    EmuBar &e = emu_bar(b);
    e.tx -= (long)t.b1 * (t.u4 ? 64 : 128);  // 16U4 counts the global bytes, 64 per row of 128 codes
    emu_bar_step(e);
}
#endif
// Tensor copies to the CTA's own shared memory (.shared::cta, PTX 8.6), complete on mbarrier b: 3D {c0 (innermost, elements), c1, c2}, 2D {c0, c1}.
__device__ __forceinline__ void tma3(void *dst, const CUtensorMap *m, int c0, int c1, int c2, uint64_t *b) {
#if KXR_HW
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(smem_u32(dst)),
                 "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(b))
                 : "memory");
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    emu_tma(dst, m, c0, c1, c2, b);
#else
    (void)dst, (void)m, (void)c0, (void)c1, (void)c2, (void)b;
#endif
}
__device__ __forceinline__ void tma2(void *dst, const CUtensorMap *m, int c0, int c1, uint64_t *b) {
#if KXR_HW
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(smem_u32(dst)),
                 "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(smem_u32(b))
                 : "memory");
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    emu_tma(dst, m, c0, c1, 0, b);
#else
    (void)dst, (void)m, (void)c0, (void)c1, (void)b;
#endif
}
__device__ __forceinline__ void fence_async_smem() {
#if KXR_HW
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

// kernels_pftcx.cu's k_tcx_enc (its expression, as kernels_pftcx2.cu's k_x2_enc): one warp a block of 32 values of x into E4M3 codes and a
// UE8M0 byte.
__global__ void k_kx_enc(const float *x, uint8_t *codes, uint8_t *scales, int nblocks) {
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

// XT: GU's input rows in pair order, xg[p] = xc[xi[p]] (16 bytes a thread).
__global__ void k_kx_pairs(const uint8_t *xc, const int *xi, uint8_t *xg, int q, int dim) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, per = (size_t)dim / 16;
    if (i >= (size_t)q * per) return;
    const size_t p = i / per, c = i - p * per;
    *(uint4 *)(xg + p * dim + c * 16) = *(const uint4 *)(xc + (size_t)xi[p] * dim + c * 16);
}

// A weight row tile's 4 A tiles of 16 rows for a compute warp (wr = warp & 1): GU rows wr * 32 .. + 31 of the gate (A tiles 0, 1) and the same
// rows of the up half (64 + ..: A tiles 2, 3), so each thread holds a gate value and its up value in acc[mt] and acc[mt + 2]; down rows wr * 64 ..
template <bool GU>
__device__ __forceinline__ int rbase(int mt, int wr) {
    return GU ? (mt < 2 ? wr * 32 + mt * 16 : 64 + wr * 32 + (mt - 2) * 16) : wr * 64 + mt * 16;
}

// A compute warp's MMAs on one stage: its 4 A tiles by NT n8 tiles of columns cb .. (NT = w / 16), the 4 blocks in order.
template <bool GU, int NT>
__device__ __forceinline__ void compute(const uint8_t *S, float (&acc)[4][8][4], int wr, int cb, int lane) {
    const uint8_t *W = S, *X = S + TW, *WS = S + OffWS, *XS = S + OffXS;
    const int g = lane >> 2, t = lane & 3, x7 = lane & 7, ha = lane >> 4, hb = (lane >> 3) & 1;
    uint32_t sa[4], sb[NT];
#pragma unroll
    for (int mt = 0; mt < 4; mt++) sa[mt] = *(const uint32_t *)(WS + (rbase<GU>(mt, wr) + g + 8 * (t & 1)) * 4);
#pragma unroll
    for (int nt = 0; nt < NT; nt++) sb[nt] = *(const uint32_t *)(XS + (cb + nt * 8 + g) * 4);
#pragma unroll
    for (int kb = 0; kb < 4; kb++) {
        uint32_t A[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; mt++) ldsm_b4(A[mt], W + (rbase<GU>(mt, wr) + (lane & 7) + 8 * hb) * 128 + (((2 * kb + ha) ^ x7) << 4));
#pragma unroll
        for (int np = 0; np < NT / 2; np++) {
            uint32_t B[4];
            ldsm_b16(B, X + (cb + (2 * np + ha) * 8 + (lane & 7)) * 128 + (((2 * kb + hb) ^ x7) << 4));
#pragma unroll
            for (int e = 0; e < 2; e++)
#pragma unroll
                for (int mt = 0; mt < 4; mt++) mma(acc[mt][2 * np + e], A[mt], B[2 * e], B[2 * e + 1], sa[mt], sb[2 * np + e], kb, kb);
        }
    }
}

// GU's epilogue (kernels_pftcx.cu's expressions per column and block of 32 rows, the block = wr): the codes through the warp's buffer
// [columns][32 rows], 32 bytes a column into mc, the scale byte into ms; columns past the item's count are not written.
template <int NT>
__device__ __forceinline__ void epi_gu(const Args &a, const Ent &t, const float (&acc)[4][8][4], uint8_t *stg, int wr, int cb, int lane) {
    const int g = lane >> 2, tq = lane & 3, n = a.cnt[t.z], q0 = a.q0[t.z];
    __syncwarp();
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int cl = nt * 8 + 2 * tq + e, c = t.c0 + cb + cl;
            const float wt = c < n ? a.wts[q0 + c] : 0.f;
            float v[4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    float gv = bf16r(acc[mt][nt][2 * h + e]), uv = bf16r(acc[mt + 2][nt][2 * h + e]);
                    if (a.limit > 0) { uv = fminf(fmaxf(uv, -a.limit), a.limit); gv = fminf(gv, a.limit); }
                    v[2 * mt + h] = bf16r(gv / (1.f + expf(-gv)) * uv * wt);
                }
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));  // the column's 32 rows (lanes of the same tq)
            const float amax = fmaxf(m, 1e-4f);
            const float s = pow2_ceil(amax * (1.0f / 448.0f));
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int h = 0; h < 2; h++) stg[cl * 32 + mt * 16 + g + 8 * h] = __nv_fp8_e4m3(fminf(fmaxf(v[2 * mt + h] / s, -448.f), 448.f)).__x;
            if (g == 0 && c < n) a.ms[(size_t)(q0 + c) * (a.inter / 32) + t.rt * 2 + wr] = (uint8_t)(__float_as_uint(s) >> 23);
        }
    __syncwarp();
    for (int i = lane; i < NT * 16; i += 32) {
        const int cl = i >> 1, c = t.c0 + cb + cl;
        if (c < n) *(uint4 *)(a.mc + (size_t)(q0 + c) * a.inter + t.rt * 64 + wr * 32 + (i & 1) * 16) = *(const uint4 *)(stg + cl * 32 + (i & 1) * 16);
    }
}

// down's epilogue: the BF16 values through the warp's buffer [columns][64 rows], 128 bytes a column into its pair's eo row.
template <int NT>
__device__ __forceinline__ void epi_down(const Args &a, const Ent &t, const float (&acc)[4][8][4], uint8_t *stg, int wr, int cb, int lane) {
    const int g = lane >> 2, tq = lane & 3, n = a.cnt[t.z], q0 = a.q0[t.z];
    __nv_bfloat16 *E = (__nv_bfloat16 *)stg;
    __syncwarp();
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) E[(nt * 8 + 2 * tq + (i & 1)) * 64 + mt * 16 + g + 8 * (i >> 1)] = __float2bfloat16_rn(acc[mt][nt][i]);
    __syncwarp();
    for (int i = lane; i < NT * 64; i += 32) {
        const int cl = i >> 3, c = t.c0 + cb + cl;
        if (c < n) *(uint4 *)(a.eo + (size_t)a.yi[q0 + c] * a.dim + t.rt * 128 + wr * 64 + (i & 7) * 8) = *(const uint4 *)(E + cl * 64 + (i & 7) * 8);
    }
}

// One entry for a compute warp: its stages (q counts this warp's stages across entries), then the epilogue.
template <bool GU, bool F, int NT>
__device__ __forceinline__ void run_entry(const Args &a, const Ent &t, uint8_t *sm, uint64_t *full, uint64_t *empty, int &q, int nst, int warp, int lane) {
    const int wr = warp & 1, cb = (warp >> 1) * NT * 8;
    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int v = 0; v < 4; v++) acc[i][j][v] = 0.f;
    for (int s = 0; s < nst; s++, q++) {
        const int buf = q % NS;
        bar_wait(full + buf, (q / NS) & 1);
        compute<GU, NT>(sm + buf * TS, acc, wr, cb, lane);
        if constexpr (F) fence_async_smem();  // this lane's reads of the stage before the tensor copies that will refill it
        __syncwarp();
        if (lane == 0) bar_arrive(empty + buf);
    }
    uint8_t *stg = sm + OffStg + warp * 8192;
    if constexpr (GU) epi_gu<NT>(a, t, acc, stg, wr, cb, lane);
    else epi_down<NT>(a, t, acc, stg, wr, cb, lane);
}

// grid: at most one CTA an SM, each taking every gridDim.x-th entry; THREADS threads, Smem bytes. GU (K = dim, row tile rt = gate and up rows
// rt * 64 .. + 63) or down (K = inter, rows rt * 128 ..). tA / tB: the weights' maps (GU gate / up; down: both the down one); tX0..2: the
// inputs' maps for columns of 32 / 64 / 128 (down: mc; GU with XT: the pair-ordered copy; GU without XT: not read).
template <bool GU, bool XT, bool F>
__global__ void __launch_bounds__(THREADS, 1)
    kxr_gemm(const Args a, const __grid_constant__ CUtensorMap tA, const __grid_constant__ CUtensorMap tB, const __grid_constant__ CUtensorMap tX0,
             const __grid_constant__ CUtensorMap tX1, const __grid_constant__ CUtensorMap tX2) {
    extern __shared__ __align__(128) uint8_t kxr_sm[];
    const uint32_t mis = (1024 - (uint32_t)(KXR_HW ? smem_u32(kxr_sm) : (uint32_t)(uintptr_t)kxr_sm)) & 1023;
    if (mis + Layout > (uint32_t)Smem) return;  // (the base too far from 1024-aligned for the slack; nothing written)
    uint8_t *sm = kxr_sm + mis;
    uint64_t *full = (uint64_t *)(sm + OffBar), *empty = full + NS;
    pdl_wait();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, K = GU ? a.dim : a.inter, nst = K / kKS, nblk = K / 32, step = (int)gridDim.x;
    if (tid == 0) {
        for (int s = 0; s < NS; s++) bar_init(full + s, 33), bar_init(empty + s, NCW);
        bar_fence_init();
    }
    __syncthreads();
    if (warp >= NCW) {  // the producer
        int q = 0;
        for (int k = 0, e; (e = kth(a, k, step)) < a.total; k++) {
            const Ent t = ent_of(a, e);
            const int n = a.cnt[t.z], q0 = a.q0[t.z], sl = a.slot[t.z];
            const uint8_t *slot = a.arena + (size_t)sl * a.sbytes;
            const CUtensorMap *tx = t.w == 128 ? &tX2 : t.w == 64 ? &tX1 : &tX0;
            for (int s = 0; s < nst; s++, q++) {
                const int buf = q % NS;
                bar_wait(empty + buf, ((q / NS) & 1) ^ 1);
                uint8_t *S = sm + buf * TS;
                if (lane == 0) {
                    // the weights count their global bytes (16U4: 64 per 128-code row; the probe on the machine, 12-17), not the 128 they fill
                    bar_arrive_tx(full + buf, (uint32_t)(TW / 2 + (GU && !XT ? 0 : t.w * 128)));
                    if constexpr (GU) {
                        tma3(S, &tA, s * kKS, t.rt * 64, sl, full + buf);
                        tma3(S + TW / 2, &tB, s * kKS, t.rt * 64, sl, full + buf);
                    } else {
                        tma3(S, &tA, s * kKS, t.rt * 128, sl, full + buf);
                    }
                    if constexpr (!GU || XT) tma2(S + TW, tx, s * kKS, q0 + t.c0, full + buf);
                }
                if constexpr (GU && !XT) {  // the gathered rows: chunk lane & 7 of columns lane >> 3, + 4, ..
                    const int ch = lane & 7;
                    for (int col = lane >> 3; col < t.w; col += 4) {
                        const int c = min(t.c0 + col, n - 1);
                        cp16(S + TW + col * 128 + ((ch ^ (col & 7)) << 4), a.xc + (size_t)a.xi[q0 + c] * K + s * kKS + ch * 16);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; i++) {  // the weight rows' scale words
                    const int r = lane + 32 * i;
                    const uint8_t *src = GU ? slot + a.wsc[r >> 6] + ((size_t)t.rt * 64 + (r & 63)) * nblk : slot + a.wsc[2] + ((size_t)t.rt * 128 + r) * nblk;
                    cp4(S + OffWS + r * 4, src + s * 4);
                }
                for (int i = lane; i < t.w; i += 32) {  // the columns' scale words (past the count: the last column's)
                    const int c = min(t.c0 + i, n - 1);
                    const uint8_t *src = GU ? a.xs + (size_t)a.xi[q0 + c] * nblk : a.ms + (size_t)(q0 + c) * nblk;
                    cp4(S + OffXS + i * 4, src + s * 4);
                }
                bar_arrive_cp(full + buf);
            }
        }
        cp_wait_all();
        return;
    }
    int q = 0;
    for (int k = 0, e; (e = kth(a, k, step)) < a.total; k++) {
        const Ent t = ent_of(a, e);
        if (t.w == 128) run_entry<GU, F, 8>(a, t, sm, full, empty, q, nst, warp, lane);
        else if (t.w == 64) run_entry<GU, F, 4>(a, t, sm, full, empty, q, nst, warp, lane);
        else run_entry<GU, F, 2>(a, t, sm, full, empty, q, nst, warp, lane);
    }
}

// Whether this build's kernels carry the block-scaled MMA (read once from the device).
bool hw_ok() {
    static const bool ok = [] {
#if defined(ES_EMU)
        return true;
#else
        int v = 0;
        if (cudaMemcpyFromSymbol(&v, kxr_hw, sizeof v) != cudaSuccess) cudaGetLastError(), v = 0;
        return v != 0;
#endif
    }();
    return ok;
}
int sm_count() {
    static const int n = [] {
        int d = 0, v = 0;
        if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d) != cudaSuccess || v <= 0) cudaGetLastError(), v = 1;
        return v;
    }();
    return n;
}

// A tensor map (rank 2 or 3: d[] elements of the type innermost, str[] bytes for the outer ones, box b[]), in the 128-byte swizzle. The last
// 16 built are kept, the lookup and the encoding under one lock.
bool tmap(CUtensorMap *m, CUtensorMapDataType t, int rank, const void *p, const uint64_t *d, const uint64_t *str, const uint32_t *b) {
    struct Kept {
        uint64_t key[10];
        CUtensorMap m;
    };
    static Kept kept[16];
    static int nkept = 0, next = 0;
    static std::mutex mu;
    const uint64_t key[10] = {(uint64_t)t, (uint64_t)rank, (uint64_t)(uintptr_t)p, d[0], d[1], rank > 2 ? d[2] : 0, str[0], rank > 2 ? str[1] : 0,
                              (uint64_t)b[0] << 32 | b[1], rank > 2 ? b[2] : 0};
    std::lock_guard<std::mutex> lk(mu);
    for (int i = 0; i < nkept; i++)
        if (!memcmp(kept[i].key, key, sizeof key)) return *m = kept[i].m, true;
    const cuuint64_t dim[3] = {d[0], d[1], rank > 2 ? d[2] : 1}, st[2] = {str[0], rank > 2 ? str[1] : 0};
    const cuuint32_t box[3] = {b[0], b[1], rank > 2 ? b[2] : 1}, es[3] = {1, 1, 1};
    if (cuTensorMapEncodeTiled(m, t, (cuuint32_t)rank, (void *)p, dim, st, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    memcpy(kept[next].key, key, sizeof key), kept[next].m = *m;
    next = (next + 1) % 16, nkept = nkept < 16 ? nkept + 1 : 16;
    return true;
}
// The weights of one matrix of every slot: [slots][rows][K] E2M1, boxes of 128 codes x br rows x 1 slot.
bool wmap(CUtensorMap *m, const uint8_t *arena, uint64_t off, uint64_t sbytes, int nslots, int K, int rows, int br) {
    const uint64_t d[3] = {(uint64_t)K, (uint64_t)rows, (uint64_t)nslots}, s[2] = {(uint64_t)K / 2, sbytes};
    const uint32_t b[3] = {128, (uint32_t)br, 1};
    return tmap(m, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 3, arena + off, d, s, b);
}
// Pair-ordered input rows [pairs][K] bytes, boxes of 128 bytes x w rows (rows past the buffer read as zeros).
bool xmap(CUtensorMap *m, const uint8_t *p, int pairs, int K, int w) {
    const uint64_t d[2] = {(uint64_t)K, (uint64_t)pairs}, s[1] = {(uint64_t)K};
    const uint32_t b[2] = {128, (uint32_t)w};
    return tmap(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, p, d, s, b);
}

template <bool GU, bool XT, bool F>
bool attr_ok() {
    static const bool attr = [] {
        const bool ok = cudaFuncSetAttribute(kxr_gemm<GU, XT, F>, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem) == cudaSuccess;
        if (!ok) cudaGetLastError();
        return ok;
    }();
    return attr;
}
template <bool GU, bool XT, bool F>
void launch_k(const Args &a, const CUtensorMap &tA, const CUtensorMap &tB, const CUtensorMap (&tx)[3], cudaStream_t st) {
    launch(kxr_gemm<GU, XT, F>, dim3((unsigned)min(a.total, sm_count())), THREADS, Smem, st, a, tA, tB, tx[0], tx[1], tx[2]);
#if defined(ES_EMU) && !defined(__CUDA_ARCH__)
    for (const EmuBar &b : g_kx_bars)  // (the emulation: the last CTA's barriers end with every phase whole: no arrival or byte left over)
        if (b.pend != b.count || b.tx != 0) emu_die("mbarrier: a phase left part done at the kernel's end");
#endif
}

}  // namespace kxr
}  // namespace

extern "C" {

// The unit's buffers: GU's input codes and scales [N][dim], [N][dim / 32]; GU's outputs [pairs][inter], [pairs][inter / 32]; xt: the
// pair-ordered input rows [pairs][dim] too.
size_t stbl_pf_kxr_bytes(int N, int pairs, int dim, int inter, int xt) {
    auto up = [](size_t b) { return (b + 1023) & ~(size_t)1023; };
    return up((size_t)N * dim) + up((size_t)N * (dim / 32)) + up((size_t)pairs * inter) + up((size_t)pairs * (inter / 32)) + (xt ? up((size_t)pairs * dim) : 0);
}

void stbl_pf_kxr_bufs(void *base, int N, int pairs, int dim, int inter, int xt) {
    if (!base) return;
    auto up = [](size_t b) { return (b + 1023) & ~(size_t)1023; };
    kxr::Bufs &b = kxr::g_bufs;
    uint8_t *p = (uint8_t *)base;
    b.xc = p, p += up((size_t)N * dim);
    b.xs = p, p += up((size_t)N * (dim / 32));
    b.mc = p, p += up((size_t)pairs * inter);
    b.ms = p, p += up((size_t)pairs * (inter / 32));
    b.xg = xt ? p : nullptr;
    b.N = N, b.pairs = pairs, b.dim = dim, b.inter = inter;
}

void stbl_pf_kxr_in(const float *xq, int j0, int sn, int dim, cudaStream_t st) {
    const kxr::Bufs &b = kxr::g_bufs;
    if (!b.xc || dim != b.dim || dim % 32 || j0 < 0 || sn <= 0 || j0 + sn > b.N) return;  // (the experts' entry then refuses)
    const int nb = (int)((size_t)sn * dim / 32);
    launch(kxr::k_kx_enc, GRID(nb, 8), 256, 0, st, xq, b.xc + (size_t)j0 * dim, b.xs + (size_t)j0 * (dim / 32), nb);
}

// The input codes and scales stbl_pf_kxr_in wrote for rows j0 .. j0 + sn - 1 of width dim ([sn][dim], [sn][dim / 32]: mx8_enc's expressions,
// so another FP8 linear on the same input may read them). 0 (nothing set): no buffers, another width or rows outside them.
int stbl_pf_kxr_codes(int j0, int sn, int dim, const uint8_t **xc, const uint8_t **xs) {
    const kxr::Bufs &b = kxr::g_bufs;
    if (!b.xc || dim != b.dim || j0 < 0 || sn <= 0 || j0 + sn > b.N) return 0;
    *xc = b.xc + (size_t)j0 * dim, *xs = b.xs + (size_t)j0 * (dim / 32);
    return 1;
}

// One group of routed-expert items (as stbl_pf_tcx2_experts, every bit the same), the weights in the arena of nslots slots of slot_bytes each
// (every slot[z] one of them; at: a slot's gate, gate scales, up, up scales, down, down scales offsets). flags: 1 XT (GU's inputs through a
// pair-ordered copy and 2D tensor copies), 2 order 1 (an item's column tiles outer), 4 every tile 128 columns, 8 no proxy fence (a control
// that can corrupt, for the kernel-level stress only), 16 the CTAs' entries rotated a step each round (with order 0). 1 when the group ran
// here, 0 when refused (nothing written).
int stbl_pf_kxr_experts(const uint8_t *arena, uint64_t slot_bytes, int nslots, const uint8_t *const *slot, const int *q0, const int *cnt, int ne, int widest,
                        int q, const uint64_t *at, const int *xi, const int *yi, const float *wts, void *eo, int dim, int inter, float limit, int flags,
                        cudaStream_t st) {
    kxr::Bufs &bf = kxr::g_bufs;
    const char *why = nullptr;
    if (!bf.xc) why = "no buffers";
    else if (dim != bf.dim || inter != bf.inter || q > bf.pairs || q <= 0) why = "a shape other than the buffers'";
    else if (ne <= 0 || ne > kxr::kItems || widest <= 0) why = "more items than a launch takes";
    else if (dim % 128 || inter % 128) why = "dim or inter not a multiple of 128";
    else if (!arena || ((uintptr_t)arena & 31) || slot_bytes % 32 || nslots <= 0) why = "the arena not 32-byte aligned or its slots not multiples of 32 bytes";
    else if ((flags & 1) && !bf.xg) why = "XT without its buffer";
    else if ((flags & ~31) || ((flags & 16) && (flags & 2))) why = "a flag it does not know";
    else if (!kxr::hw_ok()) why = "no block-scaled MMA in this build";
    for (int m = 0; m < 3 && !why; m++)
        if ((at[2 * m] & 31) || (at[2 * m + 1] & 3)) why = "weights not aligned";
    kxr::Args a = {};
    long long tiles[3] = {0, 0, 0};
    const int R0 = inter / 64, R1 = dim / 128;
    int e0 = 0, e1 = 0;
    std::vector<int> ent1(ne + 1);
    for (int z = 0; z < ne && !why; z++) {
        const ptrdiff_t off = slot[z] - arena;
        if (off < 0 || off % (ptrdiff_t)slot_bytes || off / (ptrdiff_t)slot_bytes >= nslots) why = "a slot outside the arena";
        if (q0[z] < 0 || cnt[z] < 0 || q0[z] + cnt[z] > q || cnt[z] > widest) why = "an item outside the pairs";
        if (why) break;
        a.slot[z] = (int)(off / (ptrdiff_t)slot_bytes), a.q0[z] = q0[z], a.cnt[z] = cnt[z];
        const int T = kxr::ntiles(cnt[z], (flags & 4) != 0);
        a.ent0[z] = e0, ent1[z] = e1;
        e0 += R0 * T, e1 += R1 * T;
        for (int ct = 0; ct < T; ct++) {
            int c0, w;
            kxr::tile_at(cnt[z], (flags & 4) != 0, ct, c0, w);
            tiles[w == 128 ? 0 : w == 64 ? 1 : 2]++;
        }
    }
    if (!why && !e0) why = "no pairs";
    CUtensorMap tg, tu, td, tx[3], tg2[3];
    if (!why) {
        const bool ok = kxr::wmap(&tg, arena, at[0], slot_bytes, nslots, dim, inter, 64) && kxr::wmap(&tu, arena, at[2], slot_bytes, nslots, dim, inter, 64) &&
                        kxr::wmap(&td, arena, at[4], slot_bytes, nslots, inter, dim, 128) && kxr::xmap(&tx[0], bf.mc, bf.pairs, inter, 32) &&
                        kxr::xmap(&tx[1], bf.mc, bf.pairs, inter, 64) && kxr::xmap(&tx[2], bf.mc, bf.pairs, inter, 128) &&
                        (!(flags & 1) || (kxr::xmap(&tg2[0], bf.xg, bf.pairs, dim, 32) && kxr::xmap(&tg2[1], bf.xg, bf.pairs, dim, 64) &&
                                          kxr::xmap(&tg2[2], bf.xg, bf.pairs, dim, 128)));
        if (!ok) why = "a tensor map the driver does not encode";
    }
    if (!why) {
        const bool nf = (flags & 8) != 0;
        const bool ok = ((flags & 1) ? kxr::attr_ok<true, true, true>() : nf ? kxr::attr_ok<true, false, false>() : kxr::attr_ok<true, false, true>()) &&
                        (nf ? kxr::attr_ok<false, false, false>() : kxr::attr_ok<false, false, true>());
        if (!ok) why = "the kernel's shared memory attribute refused";
    }
    if (why) {
        if (!bf.said_no) fprintf(stderr, "stbl: kernels_pfkxr.cu: DeepSeek's routed experts: a group refused (%s; said once)\n", why);
        bf.said_no = true;
        return 0;
    }
    if (!(flags & 1)) tg2[0] = tg2[1] = tg2[2] = tx[0];  // (not read)
    a.ent0[ne] = e0;
    a.arena = arena, a.sbytes = slot_bytes, a.wsc[0] = at[1], a.wsc[1] = at[3], a.wsc[2] = at[5];
    a.xc = bf.xc, a.xs = bf.xs, a.xi = xi, a.yi = yi, a.wts = wts, a.mc = bf.mc, a.ms = bf.ms, a.eo = (__nv_bfloat16 *)eo;
    a.ne = ne, a.dim = dim, a.inter = inter, a.order = (flags & 2) ? 1 : 0, a.wide = (flags & 4) ? 1 : 0, a.limit = limit, a.rot = (flags & 16) ? 1 : 0;
    // GU, then down
    a.total = e0, a.rows = R0;
    if (flags & 1) {
        launch(kxr::k_kx_pairs, GRID((size_t)q * (dim / 16), 256), 256, 0, st, (const uint8_t *)bf.xc, xi, bf.xg, q, dim);
        kxr::launch_k<true, true, true>(a, tg, tu, tg2, st);
    } else if (flags & 8) {
        kxr::launch_k<true, false, false>(a, tg, tu, tg2, st);
    } else {
        kxr::launch_k<true, false, true>(a, tg, tu, tg2, st);
    }
    for (int z = 0; z < ne; z++) a.ent0[z] = ent1[z];
    a.ent0[ne] = e1, a.total = e1, a.rows = R1;
    if (flags & 8) kxr::launch_k<false, false, false>(a, td, td, tx, st);
    else kxr::launch_k<false, false, true>(a, td, td, tx, st);
    if (!bf.said) fprintf(stderr, "stbl: kernels_pfkxr.cu: DeepSeek's routed experts on the persistent tensor-copy kernel (flags %d; said once)\n", flags);
    bf.said = true;
    kxr::Stats &S = kxr::g_st;
    S.groups++, S.pairs += q, S.entries += e0 + e1;
    for (int i = 0; i < 3; i++) S.tiles[i] += tiles[i];
    return 1;
}

}  // extern "C"
