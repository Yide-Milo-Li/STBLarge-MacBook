// STBL_PF_PARTS r and s (core/pf_fast.cu; exact parts, kPfEng): DeepSeek-V4.1's routed experts in the layer-wise prefill on the
// arithmetic of kernels_pftcx.cu (STBL_PF_FAST=4), every output bit the same. Each output is still one FP32 accumulator from 0 with
// the K blocks of 32 chained in order, one block-scaled MMA (m16n8k32 kind::mxf8f6f4 scale_vec::1X, ue8m0) a block, on the same
// values and scales; the epilogues are kernels_pftcx.cu's expressions on the same 32-row blocks. What changes is how the operands
// reach the MMA and which tiles run:
//   r  the weights' E2M1 codes stay 4-bit: copied as they are into rows of 16-byte slots (8 code bytes and 8 bytes of padding a slot,
//      the layout ldmatrix .b4x16_p64 reads), expanded by ldmatrix.m8n16.x4.b8x16.b4x16_p64 into 8-bit containers, shifted into
//      bits [5:2], and multiplied by the mixed-format MMA (.e2m1 x .e4m3): no software decode (kernels_pftcx.cu's dec4e). The
//      inputs' fragments come from ldmatrix.m8n8.x4.b16. E2M1 values are exact in E4M3, so the MMA sees the same numbers.
//   s  the tiles by width: a host-built list of only the non-empty tiles (no CTA past an item's count), 128 columns for each full
//      128 of an item, the rest 64 or 32 (64 + 32 above 64, 128 above 96).
// Without s every tile is 64 columns wide (the list, no empty CTAs); without r the weights go through dec4e as in kernels_pftcx.cu.
// r takes the 128-column tiles only: on the 64- and 32-column ones (a 16-byte slot per 8 code bytes, few columns a weight block feeds) it
// ran slower than dec4e; those take this kernel without r (STBL_PF_TCX2_RALL=1: r on every width, to compare).
// A K stage is 2 blocks; 3 stages in flight (2 for 128 columns), the scales of a stage pair in a 2-slot ring (a 4-byte copy covers 4
// blocks). 8 warps of 32 rows x NC/2 columns; the weights prefetched into L2 12 blocks ahead.
// STBL_PF_TCX2_GROUP=<1..16>: G tiles in a row walk the row tiles together (CTA order; default 1 = each tile's row tiles in a row).
// STBL_PF_TCX2_CHECK=1: every group also through kernels_pftcx.cu (its buffers and input codes too), eo compared value by value and
// both timed (CUDA events, the order alternating by group); a line at exit. A compile unit with arch-specific instructions
// (arch_a.mk), linked after everything else; nothing else calls its kernels, and the decode path never does.
#include "ops/common.cuh"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define TCX2_HW 1
#else
#define TCX2_HW 0
#endif

__device__ int tcx2_hw = TCX2_HW;

namespace {
namespace x2 {

constexpr int kItems = 64;      // expert items a group (core/prefill_pass.cu)
constexpr int kMaxTiles = 192;  // a group's tiles of one width (64 columns: at most 8,192 / 64 + 64)
constexpr int kM = 128, kKB = 2;  // CTA rows (GU: 64 gate + 64 up); K blocks of 32 a stage
constexpr int kXP = kKB * 32 + 16;  // an input column's stage bytes, padded
constexpr int kEP = kM + 8;         // down's epilogue: [columns][kEP] BF16

template <int NC, bool E2>
struct Lay {
    static constexpr int WP = E2 ? kKB * 32 + 16 : kKB * 16 + 16;  // a weight row's stage bytes: E2 4 slots of 16 (8 code bytes each), else
                                                                  // the 2 blocks' 32 code bytes; padded
    static constexpr int S = NC == 128 ? 2 : 3;  // stages
    static constexpr int OffX = kM * WP, Stage = OffX + NC * kXP;
    static constexpr int OffWS = S * Stage, OffXS = OffWS + 2 * kM * 4, Smem = OffXS + 2 * NC * 4;
    static constexpr int EC = NC < 64 ? NC : 64, NCH = NC / EC;  // epilogue column chunks
    static constexpr int NT = NC / 16;                          // n8 tiles a warp
    static constexpr int XI = NC < 64 ? 1 : NC / 64;            // input chunks a thread a stage
};
template <int NC, bool E2>
constexpr bool lay_ok() {
    using L = Lay<NC, E2>;
    return L::OffX % 16 == 0 && L::Stage % 16 == 0 && L::OffWS % 16 == 0 && kM * (L::EC + 1) * 4 <= L::Smem && L::EC * kEP * 2 <= L::Smem &&
           L::Smem <= 48 * 1024;
}
static_assert(lay_ok<32, false>() && lay_ok<64, false>() && lay_ok<128, false>() && lay_ok<32, true>() && lay_ok<64, true>() &&
                  lay_ok<128, true>(),
              "tcx2: the stages and epilogues fit 48 KiB of shared memory");

struct Args {
    const uint8_t *slot[kItems];
    int q0[kItems], cnt[kItems];
    uint64_t wc[3], ws[3];  // gate, up, down: codes' and scales' offsets in a slot
    const uint8_t *xc, *xs;
    const int *xi, *yi;
    const float *wts;
    uint8_t *mc, *ms;
    __nv_bfloat16 *eo;
    int dim, inter, rows, ntiles, group;  // rows: the row tiles; ntiles: this launch's tiles; group: STBL_PF_TCX2_GROUP
    float limit;
    uint8_t tz[kMaxTiles];    // a tile's item
    uint16_t tc0[kMaxTiles];  // its first column
};

struct Bufs {
    uint8_t *xc = nullptr, *xs = nullptr, *mc = nullptr, *ms = nullptr;
    __nv_bfloat16 *cmp = nullptr;       // STBL_PF_TCX2_CHECK: the first run's eo rows [pairs][dim]
    unsigned long long *diff = nullptr;  // its count of differing values
    int N = 0, pairs = 0, dim = 0, inter = 0;
    bool said = false, said_no = false;
} g_bufs;

struct Stats {
    long long groups = 0, pairs = 0, grid_cols = 0, tile_cols = 0, cols = 0, tiles[3] = {0, 0, 0};
    long long chk_groups = 0, chk_unchecked = 0;
    unsigned long long chk_diff = 0;
    double old_ms = 0, new_ms = 0;
} g_st;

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
// kernels_pftcx.cu's dec4e: 4 E2M1 codes (the low 16 bits) -> 4 E4M3 bytes of the same values.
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
__device__ __forceinline__ void cp8(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
#else
    *(uint2 *)dst = *(const uint2 *)src;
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
// The CPU emulation's ldmatrix (PTX ISA): lane 8j + r gives row r of matrix j (16-byte aligned); register j of lane l holds row l / 4
// of matrix j, its bytes 4 (l % 4) .. + 3 (b16), or (b4x16_p64) its 4-bit elements 4 (l % 4) .. + 3 of the row's first 8 bytes (element
// 2i the low half of byte i) each in a byte's bits [3:0], the rest 0.
inline const uint8_t *g_x2_rows[32][32];
inline void x2_emu_ldsm(uint32_t (&r)[4], const void *p, bool b4) {
    const int w = threadIdx.x / 32, lane = emu_lane();
    g_x2_rows[w][lane] = (const uint8_t *)p;
    emu_warp_phase();
    for (int j = 0; j < 4; j++) {
        const uint8_t *row = g_x2_rows[w][8 * j + lane / 4];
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
inline double x2_e4(uint32_t c) {
    __nv_fp8_e4m3 v;
    v.__x = (uint8_t)c;
    return (double)(float)v;
}
inline double x2_e2(uint32_t c) {  // an E2M1 container: the value in bits [5:2]; the other bits must be 0 here
    static const double t[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
    if (c & 0xC3u) emu_die("mma e2m1: a container with bits outside [5:2]");
    return t[(c >> 2) & 15];
}
inline double x2_ue8(uint32_t b) { return (b & 0xffu) == 0xffu ? NAN : ldexp(1.0, (int)(b & 0xffu) - 127); }
// kernels_pftcx.cu's model of the MMA (the block's sum exact, times both scales, plus C, rounded to FP32 once), A as E4M3 or E2M1.
inline void x2_emu_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb, bool e2) {
    EmuWarp &w = emu_warp();
    const int lane = emu_lane();
    memcpy(w.a[lane], a, 16), w.b[lane][0] = b0, w.b[lane][1] = b1, w.u[lane] = (sa & 0xffu) | (sb & 0xffu) << 8;
    emu_warp_phase();
    const int g = lane / 4, t = lane % 4;
    double A[2][32], B[32][2];
    for (int lt = 0; lt < 4; lt++) {
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                const uint32_t byte = w.a[4 * g + lt][i] >> (8 * j) & 0xffu;
                A[i & 1][4 * lt + j + 16 * (i >> 1)] = e2 ? x2_e2(byte) : x2_e4(byte);
            }
        for (int col = 0; col < 2; col++)
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 4; j++) B[4 * lt + j + 16 * i][col] = x2_e4(w.b[4 * (2 * t + col) + lt][i] >> (8 * j) & 0xffu);
    }
    const double ra[2] = {x2_ue8(w.u[4 * g]), x2_ue8(w.u[4 * g + 1])};
    const double cb[2] = {x2_ue8(w.u[4 * (2 * t)] >> 8), x2_ue8(w.u[4 * (2 * t + 1)] >> 8)};
    for (int i = 0; i < 4; i++) {
        const int r = i >> 1, col = i & 1;
        double s = 0;
        for (int k = 0; k < 32; k++) s += A[r][k] * B[k][col];
        c[i] = (float)(s * ra[r] * cb[col] + (double)c[i]);
    }
    emu_warp_phase();
}
#endif

// ldmatrix.m8n16.x4.b8x16.b4x16_p64 (r: E2M1 in 8-bit containers, bits [3:0]), then each byte's value into bits [5:2].
__device__ __forceinline__ void ldsm_b4(uint32_t (&r)[4], const void *p) {
#if TCX2_HW
    asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    x2_emu_ldsm(r, p, true);
#else
    (void)p, r[0] = r[1] = r[2] = r[3] = 0;
#endif
#pragma unroll
    for (int i = 0; i < 4; i++) r[i] <<= 2;
}
// ldmatrix.m8n8.x4.b16 (the inputs' E4M3 bytes).
__device__ __forceinline__ void ldsm_b16(uint32_t (&r)[4], const void *p) {
#if TCX2_HW
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    x2_emu_ldsm(r, p, false);
#else
    (void)p, r[0] = r[1] = r[2] = r[3] = 0;
#endif
}
// D += A B, A E4M3 (e2 false) or E2M1 in containers (e2 true), B E4M3; rows' and columns' UE8M0 scales a block of 32.
template <bool E2>
__device__ __forceinline__ void mma_bs(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
#if TCX2_HW
    if constexpr (E2)
        asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sb));
    else
        asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sb));
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    x2_emu_mma(c, a, b0, b1, sa, sb, E2);
#else
    (void)c, (void)a, (void)b0, (void)b1, (void)sa, (void)sb;  // (a build without the instructions: the entry refuses, hw_ok)
#endif
}

// kernels_pftcx.cu's k_tcx_enc (its expression): one warp a block of 32 values of x into E4M3 codes and a UE8M0 byte.
__global__ void k_x2_enc(const float *x, uint8_t *codes, uint8_t *scales, int nblocks) {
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

// grid (a.rows x a.ntiles), 256 threads, Lay::Smem bytes. GU: K = dim, row tile rt = gate and up rows rt * 64 .. + 63; down: K = inter,
// rows rt * 128 .. + 127. Tile t: columns tc0[t] .. + NC - 1 of item tz[t] (past its count: copies of its last, never written).
template <bool GU, int NC, bool E2>
__global__ void __launch_bounds__(256, 2) k_tcx2(const Args a) {
    using L = Lay<NC, E2>;
    extern __shared__ __align__(16) uint8_t tcx2_sm[];
    pdl_wait();
    // the CTA's row tile and tile: a.group tiles in a row walk the row tiles together
    const int G = a.group, R = a.rows, grp = blockIdx.x / (R * G), Tg = min(G, a.ntiles - grp * G), w_ = blockIdx.x - grp * R * G;
    const int rt = w_ / Tg, tile = grp * G + w_ % Tg;
    const int z = a.tz[tile], c0 = a.tc0[tile], n = a.cnt[z], q0 = a.q0[z];
    if (c0 >= n) return;
    const int K = GU ? a.dim : a.inter, nblk = K / 32, nst = nblk / kKB;
    const uint8_t *slot = a.slot[z];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wm = warp & 3, wn = warp >> 2;
    // the loads: weight row tid >> 1, blocks' half tid & 1 (E2: two 8-byte slots); weight scales row tid (< 128); input chunks tid + 256 i
    // (column >> 2, 16 bytes & 3); input scales column tid (< NC)
    const int wr_ = tid >> 1;
    const size_t grow = GU ? (size_t)rt * (kM / 2) + (wr_ & 63) : (size_t)rt * kM + wr_;
    const uint8_t *wrow = slot + a.wc[GU ? wr_ >> 6 : 2] + grow * (K / 2) + (tid & 1) * 16;
    const size_t gsrow = GU ? (size_t)rt * (kM / 2) + (tid & 63) : (size_t)rt * kM + (tid & (kM - 1));
    const uint8_t *wsrow = slot + a.ws[GU ? (tid >> 6) & 1 : 2] + gsrow * nblk;
    const uint8_t *xrow[L::XI];
#pragma unroll
    for (int i = 0; i < L::XI; i++) {
        const int c = min(c0 + ((tid + 256 * i) >> 2), n - 1);
        xrow[i] = a.xc + (size_t)(GU ? a.xi[q0 + c] : q0 + c) * K + (tid & 3) * 16;
    }
    const int sc = min(c0 + (tid & (NC - 1)), n - 1);
    const uint8_t *xsrow = a.xs + (size_t)(GU ? a.xi[q0 + sc] : q0 + sc) * nblk;
    auto load = [&](int s) {
        uint8_t *b = tcx2_sm + (s % L::S) * L::Stage;
        const int kb0 = s * kKB;
        if constexpr (E2) {
            cp8(b + wr_ * L::WP + (tid & 1) * 32, wrow + (size_t)kb0 * 16);
            cp8(b + wr_ * L::WP + (tid & 1) * 32 + 16, wrow + (size_t)kb0 * 16 + 8);
        } else {
            cp16(b + wr_ * L::WP + (tid & 1) * 16, wrow + (size_t)kb0 * 16);
        }
#pragma unroll
        for (int i = 0; i < L::XI; i++)
            if (NC * 4 > tid + 256 * i) cp16(b + L::OffX + ((tid + 256 * i) >> 2) * kXP + (tid & 3) * 16, xrow[i] + (size_t)kb0 * 32);
        if (!(s & 1)) {  // the scales of stages s and s + 1 (4 blocks) into the ring's slot (s / 2) & 1
            if (tid < kM) cp4(tcx2_sm + L::OffWS + ((s >> 1) & 1) * kM * 4 + tid * 4, wsrow + kb0);
            if (tid < NC) cp4(tcx2_sm + L::OffXS + ((s >> 1) & 1) * NC * 4 + tid * 4, xsrow + kb0);
        }
        cp_commit();
        if (!(tid & 1) && kb0 + 12 < nblk) l2_prefetch(wrow + (size_t)(kb0 + 12) * 16);  // this row 12 blocks ahead
    };
    float acc[2][L::NT][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < L::NT; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;
#pragma unroll
    for (int s = 0; s < L::S - 1; s++) {
        if (s < nst) load(s);
        else cp_commit();
    }
    for (int s = 0; s < nst; s++) {
        cp_wait<L::S - 2>();
        __syncthreads();  // stage s is in; every warp is done with stage s - 1, whose buffer the next load takes
        if (s + L::S - 1 < nst) load(s + L::S - 1);
        else cp_commit();
        const uint8_t *b = tcx2_sm + (s % L::S) * L::Stage;
        const uint8_t *ws = tcx2_sm + L::OffWS + ((s >> 1) & 1) * kM * 4, *xs = tcx2_sm + L::OffXS + ((s >> 1) & 1) * NC * 4;
        const int si = (s & 1) * kKB;
#pragma unroll
        for (int kbl = 0; kbl < kKB; kbl++) {
            uint32_t A[2][4], sa[2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int ra = wm * 32 + mt * 16 + g;
                if constexpr (E2) {
                    ldsm_b4(A[mt], b + (wm * 32 + mt * 16 + (lane & 7) + 8 * ((lane >> 3) & 1)) * L::WP + (2 * kbl + (lane >> 4)) * 16);
                } else {
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const uint8_t *wr = b + (ra + 8 * h) * L::WP + kbl * 16;
                        const uint32_t w0 = *(const uint32_t *)(wr + (t >> 1) * 4), w1 = *(const uint32_t *)(wr + 8 + (t >> 1) * 4);
                        A[mt][h] = dec4e((t & 1) ? w0 >> 16 : w0 & 0xffffu);
                        A[mt][2 + h] = dec4e((t & 1) ? w1 >> 16 : w1 & 0xffffu);
                    }
                }
                sa[mt] = ws[(ra + 8 * (t & 1)) * 4 + si + kbl];
            }
#pragma unroll
            for (int np = 0; np < L::NT / 2; np++) {
                uint32_t B[2][2];
                if constexpr (E2) {
                    uint32_t r[4];
                    ldsm_b16(r, b + L::OffX + (wn * (NC / 2) + (2 * np + (lane >> 4)) * 8 + (lane & 7)) * kXP + kbl * 32 + ((lane >> 3) & 1) * 16);
                    B[0][0] = r[0], B[0][1] = r[1], B[1][0] = r[2], B[1][1] = r[3];
                } else {
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const uint8_t *lb = b + L::OffX + (wn * (NC / 2) + (2 * np + e) * 8 + g) * kXP + kbl * 32 + t * 4;
                        B[e][0] = *(const uint32_t *)lb, B[e][1] = *(const uint32_t *)(lb + 16);
                    }
                }
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int nt = 2 * np + e;
                    const uint32_t sb = xs[(wn * (NC / 2) + nt * 8 + g) * 4 + si + kbl];
#pragma unroll
                    for (int mt = 0; mt < 2; mt++) mma_bs<E2>(acc[mt][nt], A[mt], B[e][0], B[e][1], sa[mt], sb);
                }
            }
        }
    }
    cp_wait<0>();
    __syncthreads();  // every warp is past its last stage: the epilogue takes the shared memory
#pragma unroll
    for (int ch = 0; ch < L::NCH; ch++) {
        const bool mine = L::NCH == 1 || wn == ch;  // the warps holding this chunk's columns
        if constexpr (GU) {
            float *T = (float *)tcx2_sm;
            if (mine)
#pragma unroll
                for (int mt = 0; mt < 2; mt++)
#pragma unroll
                    for (int nt = 0; nt < L::NT; nt++)
#pragma unroll
                        for (int i = 0; i < 4; i++) {
                            const int row = wm * 32 + mt * 16 + g + 8 * (i >> 1), col = wn * (NC / 2) + nt * 8 + 2 * t + (i & 1) - ch * L::EC;
                            T[row * (L::EC + 1) + col] = acc[mt][nt][i];
                        }
            __syncthreads();
            // per column and block of 32 rows: kernels_pftcx.cu's epilogue (BF16 gate and up, the SwiGLU, the FP8 quantization's codes)
            for (int task = warp; task < 2 * L::EC; task += 8) {
                const int col = task >> 1, blk = task & 1, c = c0 + ch * L::EC + col;
                if (c >= n) continue;
                const int r = blk * 32 + lane;
                float gv = bf16r(T[r * (L::EC + 1) + col]), uv = bf16r(T[(64 + r) * (L::EC + 1) + col]);
                if (a.limit > 0) { uv = fminf(fmaxf(uv, -a.limit), a.limit); gv = fminf(gv, a.limit); }
                const float v = bf16r(gv / (1.f + expf(-gv)) * uv * a.wts[q0 + c]);
                const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
                const float s = pow2_ceil(amax * (1.0f / 448.0f));
                const size_t pair = (size_t)q0 + c;
                a.mc[pair * a.inter + rt * (kM / 2) + r] = __nv_fp8_e4m3(fminf(fmaxf(v / s, -448.f), 448.f)).__x;
                if (lane == 0) a.ms[pair * (a.inter / 32) + rt * 2 + blk] = (uint8_t)(__float_as_uint(s) >> 23);
            }
            __syncthreads();
        } else {
            __nv_bfloat16 *E = (__nv_bfloat16 *)tcx2_sm;
            if (mine)
#pragma unroll
                for (int mt = 0; mt < 2; mt++)
#pragma unroll
                    for (int nt = 0; nt < L::NT; nt++)
#pragma unroll
                        for (int i = 0; i < 4; i++) {
                            const int row = wm * 32 + mt * 16 + g + 8 * (i >> 1), col = wn * (NC / 2) + nt * 8 + 2 * t + (i & 1) - ch * L::EC;
                            E[col * kEP + row] = __float2bfloat16_rn(acc[mt][nt][i]);
                        }
            __syncthreads();
            for (int col = warp; col < L::EC; col += 8) {  // a column's 128 rows: 8 bytes a lane
                const int c = c0 + ch * L::EC + col;
                if (c >= n) continue;
                __nv_bfloat16 *dst = a.eo + (size_t)a.yi[q0 + c] * a.dim + (size_t)rt * kM;
                *(uint2 *)(dst + lane * 4) = *(const uint2 *)(E + col * kEP + lane * 4);
            }
            __syncthreads();
        }
    }
}

// STBL_PF_TCX2_CHECK: the group's eo rows into cmp, then (second call) the count of values that differ from them.
__global__ void k_x2_rows(const __nv_bfloat16 *eo, const int *yi, int q, int dim, __nv_bfloat16 *cmp, unsigned long long *diff, int compare) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)q * dim) return;
    const uint16_t v = ((const uint16_t *)eo)[(size_t)yi[i / dim] * dim + i % dim];
    if (!compare) ((uint16_t *)cmp)[i] = v;
    else if (v != ((const uint16_t *)cmp)[i]) atomicAdd(diff, 1ull);
}

size_t up256(size_t b) { return (b + 255) & ~(size_t)255; }
#define CK_X2(x)                                                                                    \
    do {                                                                                            \
        if ((x) != cudaSuccess) throw std::runtime_error(std::string("STBL_PF_TCX2_CHECK: ") + #x); \
    } while (0)

bool check_on() {
    static const bool v = [] {
        const char *e = getenv("STBL_PF_TCX2_CHECK");
        return e && e[0] && atoi(e) != 0;
    }();
    return v;
}
bool rall_env() {
    static const bool v = [] {
        const char *e = getenv("STBL_PF_TCX2_RALL");
        return e && e[0] && atoi(e) != 0;
    }();
    return v;
}
int group_env() {
    static const int v = [] {
        const char *e = getenv("STBL_PF_TCX2_GROUP");
        const int g = e && e[0] ? atoi(e) : 1;
        if (g < 1 || g > 16) {
            fprintf(stderr, "stbl: STBL_PF_TCX2_GROUP=%s: not 1 .. 16; 1 taken\n", e);
            return 1;
        }
        return g;
    }();
    return v;
}

bool hw_ok() {
    static int ok = -1;
    if (ok < 0) {
#if defined(ES_EMU)
        ok = 1;
#else
        int v = 0;
        if (cudaMemcpyFromSymbol(&v, tcx2_hw, sizeof v) != cudaSuccess) cudaGetLastError(), v = 0;
        ok = v != 0;
#endif
    }
    return ok;
}

void at_exit() {
    const Stats &s = g_st;
    fprintf(stderr,
            "stbl: STBL_PF_PARTS r/s: routed expert groups %lld, pairs %lld; columns run: a grid of the widest %lld, 64-column tiles %lld, these tiles %lld "
            "(tiles of 128 / 64 / 32: %lld / %lld / %lld)\n",
            s.groups, s.pairs, s.grid_cols, s.tile_cols, s.cols, s.tiles[0], s.tiles[1], s.tiles[2]);
    if (check_on())
        fprintf(stderr, "stbl: STBL_PF_TCX2_CHECK: groups %lld, unchecked %lld, eo values differ %llu; kernels_pftcx.cu %.3f ms, these %.3f ms\n", s.chk_groups,
                s.chk_unchecked, s.chk_diff, s.old_ms, s.new_ms);
}

template <bool GU, int NC, bool E2>
void launch_w(Args &a, const std::vector<uint32_t> &tl, cudaStream_t st) {
    if (tl.empty()) return;
    a.ntiles = (int)tl.size();
    for (size_t i = 0; i < tl.size(); i++) a.tz[i] = (uint8_t)(tl[i] >> 16), a.tc0[i] = (uint16_t)(tl[i] & 0xffffu);
    a.rows = GU ? a.inter / (kM / 2) : a.dim / kM;
    launch(k_tcx2<GU, NC, E2>, dim3((unsigned)(a.rows * a.ntiles)), 256, Lay<NC, E2>::Smem, st, a);
}
// E2 (r): the 128-column tiles through it, the narrower ones without it unless STBL_PF_TCX2_RALL (NE2: theirs).
template <bool E2, bool NE2>
void run_w(Args &a, const std::vector<uint32_t> (&tl)[3], const uint8_t *xc, const uint8_t *xs, cudaStream_t st) {
    a.xc = xc, a.xs = xs;
    launch_w<true, 128, E2>(a, tl[0], st), launch_w<true, 64, NE2>(a, tl[1], st), launch_w<true, 32, NE2>(a, tl[2], st);
    a.xc = g_bufs.mc, a.xs = g_bufs.ms;
    launch_w<false, 128, E2>(a, tl[0], st), launch_w<false, 64, NE2>(a, tl[1], st), launch_w<false, 32, NE2>(a, tl[2], st);
}
template <bool E2>
void run_all(Args &a, const std::vector<uint32_t> (&tl)[3], const uint8_t *xc, const uint8_t *xs, cudaStream_t st) {
    if (E2 && !rall_env()) run_w<E2, false>(a, tl, xc, xs, st);
    else run_w<E2, E2>(a, tl, xc, xs, st);
}

}  // namespace x2
}  // namespace

extern "C" {

size_t stbl_pf_tcx2_bytes(int N, int pairs, int dim, int inter) {
    return x2::up256((size_t)N * dim) + x2::up256((size_t)N * (dim / 32)) + x2::up256((size_t)pairs * inter) + x2::up256((size_t)pairs * (inter / 32)) +
           (x2::check_on() ? x2::up256((size_t)pairs * dim * 2) + 256 : 0);
}

void stbl_pf_tcx2_bufs(void *base, int N, int pairs, int dim, int inter) {
    if (!base) return;  // (pf_alloc counting the bytes: the buffers of the prefill under way stay)
    x2::Bufs &b = x2::g_bufs;
    uint8_t *p = (uint8_t *)base;
    b.xc = p, p += x2::up256((size_t)N * dim);
    b.xs = p, p += x2::up256((size_t)N * (dim / 32));
    b.mc = p, p += x2::up256((size_t)pairs * inter);
    b.ms = p, p += x2::up256((size_t)pairs * (inter / 32));
    if (x2::check_on()) b.cmp = (__nv_bfloat16 *)p, p += x2::up256((size_t)pairs * dim * 2), b.diff = (unsigned long long *)p;
    b.N = N, b.pairs = pairs, b.dim = dim, b.inter = inter;
}

int stbl_pf_tcx2_check(void) { return x2::check_on() ? 1 : 0; }

void stbl_pf_tcx2_in(const float *xq, int j0, int sn, int dim, cudaStream_t st) {
    const x2::Bufs &b = x2::g_bufs;
    if (!b.xc || dim != b.dim || dim % 32 || j0 < 0 || sn <= 0 || j0 + sn > b.N) return;  // (the experts' entry then refuses)
    const int nb = (int)((size_t)sn * dim / 32);
    launch(x2::k_x2_enc, GRID(nb, 8), 256, 0, st, xq, b.xc + (size_t)j0 * dim, b.xs + (size_t)j0 * (dim / 32), nb);
}

// flags: 1 r (E2M1 through ldmatrix into the mixed MMA), 2 s (tiles by width). 1 when the group ran here, 0 when refused (nothing written).
int stbl_pf_tcx2_experts(const uint8_t *const *slot, const int *q0, const int *cnt, int ne, int widest, int q, const uint64_t *at, const int *xi,
                         const int *yi, const float *wts, void *eo, int dim, int inter, float limit, int flags, cudaStream_t st) {
    x2::Bufs &bf = x2::g_bufs;
    const char *why = nullptr;
    if (!bf.xc) why = "no buffers (pf_alloc did not run in this mode)";
    else if (dim != bf.dim || inter != bf.inter || q > bf.pairs) why = "a shape other than the buffers'";
    else if (ne <= 0 || ne > x2::kItems || widest <= 0 || widest > 65535) why = "more items than a launch takes";
    else if (dim % (32 * 4) || inter % (32 * 4) || dim % x2::kM || inter % (x2::kM / 2)) why = "dim or inter not a multiple of the tiles";
    else if (!(flags & 3)) why = "neither r nor s";
    else if (!x2::hw_ok()) why = "no block-scaled MMA in this build";
    x2::Args a = {};
    for (int z = 0; z < ne && !why; z++) {
        for (int m = 0; m < 3; m++)
            if (((uintptr_t)(slot[z] + at[2 * m]) & 15) || ((uintptr_t)(slot[z] + at[2 * m + 1]) & 3)) why = "weights not aligned";
        if (q0[z] < 0 || cnt[z] < 0 || q0[z] + cnt[z] > q || cnt[z] > widest) why = "an item outside the pairs";
        a.slot[z] = slot[z], a.q0[z] = q0[z], a.cnt[z] = cnt[z];
    }
    // the tiles (item << 16 | first column) by width: s 128 for each full 128, the rest 64 / 32 (64 + 32 above 64, 128 above 96); else 64
    std::vector<uint32_t> tl[3];
    long long cols = 0, tile_cols = 0;
    for (int z = 0; z < ne && !why; z++) {
        const int n = cnt[z];
        tile_cols += 64LL * ((n + 63) / 64);
        int c = 0;
        if (flags & 2) {
            for (; n - c >= 128; c += 128) tl[0].push_back((uint32_t)z << 16 | (uint32_t)c);
            const int r = n - c;
            if (r > 96) tl[0].push_back((uint32_t)z << 16 | (uint32_t)c), cols += 128;
            else if (r > 64) tl[1].push_back((uint32_t)z << 16 | (uint32_t)c), tl[2].push_back((uint32_t)z << 16 | (uint32_t)(c + 64)), cols += 96;
            else if (r > 32) tl[1].push_back((uint32_t)z << 16 | (uint32_t)c), cols += 64;
            else if (r > 0) tl[2].push_back((uint32_t)z << 16 | (uint32_t)c), cols += 32;
            cols += 128LL * (c / 128);
        } else {
            for (; c < n; c += 64) tl[1].push_back((uint32_t)z << 16 | (uint32_t)c), cols += 64;
        }
    }
    for (int i = 0; i < 3 && !why; i++)
        if (tl[i].size() > (size_t)x2::kMaxTiles) why = "more tiles than a launch takes";
    if (why) {
        if (!bf.said_no) fprintf(stderr, "stbl: STBL_PF_PARTS r/s: DeepSeek's routed experts: a group takes the path before (%s; said once)\n", why);
        bf.said_no = true;
        return 0;
    }
    if (!bf.said) {
        fprintf(stderr, "stbl: STBL_PF_PARTS r/s: DeepSeek's routed experts: r %s (E2M1 through ldmatrix into the mixed MMA), s %s (tiles by width), "
                        "group %d%s%s (every bit of kernels_pftcx.cu's; said once)\n",
                (flags & 1) ? "on" : "off", (flags & 2) ? "on" : "off", x2::group_env(), x2::check_on() ? ", STBL_PF_TCX2_CHECK on" : "",
                !(flags & 1) ? "" : x2::rall_env() ? ", r on every width (STBL_PF_TCX2_RALL)" : ", r on the 128-column tiles");
        atexit(x2::at_exit);
    }
    bf.said = true;
    x2::Stats &S = x2::g_st;
    S.groups++, S.pairs += q, S.cols += cols, S.tile_cols += tile_cols, S.grid_cols += 64LL * ne * ((widest + 63) / 64);
    for (int i = 0; i < 3; i++) S.tiles[i] += (long long)tl[i].size();
    for (int m = 0; m < 3; m++) a.wc[m] = at[2 * m], a.ws[m] = at[2 * m + 1];
    a.xi = xi, a.yi = yi, a.wts = wts, a.mc = bf.mc, a.ms = bf.ms, a.eo = (__nv_bfloat16 *)eo;
    a.dim = dim, a.inter = inter, a.limit = limit, a.group = x2::group_env();
    auto mine = [&] {
        if (flags & 1) x2::run_all<true>(a, tl, bf.xc, bf.xs, st);
        else x2::run_all<false>(a, tl, bf.xc, bf.xs, st);
    };
    if (!x2::check_on()) {
        mine();
        return 1;
    }
    // STBL_PF_TCX2_CHECK: kernels_pftcx.cu too (first on even groups), eo compared, both timed
    const bool old_first = !(S.chk_groups & 1);
    S.chk_groups++;
#if !defined(ES_EMU)
    cudaEvent_t ev[4];
    for (auto &e : ev) cudaEventCreate(&e);
#endif
    int ran_old = 1;
    CK_X2(cudaMemsetAsync(bf.diff, 0, sizeof(unsigned long long), st));
    for (int k = 0; k < 2; k++) {
        const bool old_now = (k == 0) == old_first;
#if !defined(ES_EMU)
        cudaEventRecord(ev[2 * k], st);
#endif
        if (old_now) ran_old = stbl_pf_tcx_experts(slot, q0, cnt, ne, widest, q, at, xi, yi, wts, eo, dim, inter, limit, st);
        else mine();
#if !defined(ES_EMU)
        cudaEventRecord(ev[2 * k + 1], st);
#endif
        launch(x2::k_x2_rows, GRID((size_t)q * dim, 256), 256, 0, st, (const __nv_bfloat16 *)eo, yi, q, dim, bf.cmp, bf.diff, k);
    }
    unsigned long long d = 0;
    CK_X2(cudaMemcpyAsync(&d, bf.diff, sizeof d, cudaMemcpyDeviceToHost, st));
    CK_X2(cudaStreamSynchronize(st));
    if (!ran_old) S.chk_unchecked++;
    else S.chk_diff += d;
#if !defined(ES_EMU)
    float t0 = 0, t1 = 0;
    cudaEventElapsedTime(&t0, ev[0], ev[1]), cudaEventElapsedTime(&t1, ev[2], ev[3]);
    (old_first ? S.old_ms : S.new_ms) += t0, (old_first ? S.new_ms : S.old_ms) += t1;
    for (auto &e : ev) cudaEventDestroy(e);
#endif
    return 1;
}

}  // extern "C"
