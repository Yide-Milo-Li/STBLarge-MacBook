// DeepSeek-V4.1 prefill attention, a second version of kernels_pfattn2.cu's k_ka_attn (its flags 27 = K Y T E on BF16 rows, 31 = the same
// on the compact records), every output bit the same: d 512, 32 heads a block, the output in BF16 (Y), q and the picks fetched in one batch
// at a query's start (K), PV's B fragments by ldmatrix .trans (T), the next stages issued as soon as their slots are free (E). Each step's
// 32 rows, the QK / softmax / PV expressions and their order, the denominators' chain and the masking of empty rows are k_w16_attn's
// (kernels_pfw16.cu), as in k_ka_attn. Flags, each on its own:
//  - R (1): the rows read as their quantized records (k_ka_attn's C: a window or pass row 528 bytes, a compressed row 288 bytes, a ring of
//    three 16-row stages, each step's 32 rows expanded once into BF16 in shared memory); else BF16 rows in a ring of three 16-row stages.
//  - D (2, with R): the expansion by pairs. An E4M3 pair goes into a BF16 pair by its bits (sign, exponent and mantissa shifted into place:
//    the value times 2^-120, exact, a BF16 subnormal for an E4M3 subnormal), an E2M1 quartet by byte permutes from two 8-entry tables
//    (the BF16 bits of 0, .5, 1, 1.5, 2, 3, 4, 6), then one mul.bf16x2 by the scale (2^(e - 7) for the UE8M0 byte e; the E4M3 scale's value).
//    Every product is the exact value code x scale rounded once to BF16, which is what k_ka_attn writes (bf16 of the FP32 product, exact in
//    FP32). A 16-value chunk with a NaN code or a UE8M0 byte outside 1 .. 134 (an E2M1 chunk: a NaN scale) takes k_ka_attn's expressions.
//  - Q (4): QK by ldmatrix (A: x4 a k-step from q; B: x4 two k-steps from the rows), the 32 k-steps unrolled: the same fragments into the
//    same MMAs in the same order.
//  - G (8): the two halves of the heads (warps 0..3: heads 0..15, warps 4..7: 16..31) exchange their softmax maxima and exps behind named
//    barriers of 128 threads; PV a half's 16 heads x 128 dims a warp (the same m16n8k16 tiles, kk 0 then 16). The ring's barriers stay
//    the block's.
//  - P (16): persistent: at most one CTA an SM, each taking every gridDim.x-th (head block, query). During a query's first step the next
//    one's picks are read and its rows' descriptors written (a second buffer); its first three stages go into the ring as the slots free
//    up; its q is copied in once every warp is past this query's last QK (that step's first barrier is then the block's). Per query the
//    arithmetic is unchanged.
//  - bench only: XS (32) one barrier left out (BF16 ring: the one before the early issue in PV; records: the one at the top of each step
//    after the first) -- it races; XD (64) one warp a step held 8,000 clocks at a point (before QK, before PV's first half, before its
//    second), the warp and the point by a hash of (query, step); Z* (128 QK, 256 PV, 512 the expansion, 1024 the row copies) parts left
//    out, for timing only.
// A compile unit of its own; the engine takes flags 12 (STBL_PF_PARTS A, models/deepseek_v41/prefill_dense.cu ds_attn2), the rest are the bench's.
#include "ops/common.cuh"

#include <stdio.h>

namespace {
namespace kb {

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

constexpr int kD = 512, kSH = 32, kSMax = 640, kSRing = 3, kR8 = 528, kR4 = 288, kLdq = kD + 8, kLdp = 32 + 8;
enum : int { kFR = 1, kFD = 2, kFQ = 4, kFG = 8, kFP = 16, kFXS = 32, kFXD = 64, kZQK = 128, kZPV = 256, kZDQ = 512, kZLD = 1024 };

struct Args {
    void *out;  // BF16 [nq][heads][512]: query z (0 = the sub-block's first) at out + z * qd
    size_t qd;
    const uint16_t *q16;  // [nq][heads][512]
    const float *cs;      // [nq][rope]
    int rope;
    const __nv_bfloat16 *win, *kv2, *kvs;  // BF16 rows: window ring, compressed rows, this pass's rows
    const uint8_t *rwin, *rkvs, *rkv2;     // R: their records
    const int *picks;
    int w, first, z0, ktop, ratio, pstride;
    const float *sink;
    float scale;
    int hblocks, items;  // items = hblocks * nq: item i is head block i % hblocks of query i / hblocks
};
struct Qi {
    int z, hb, pos, nwin, npick, n, steps;
};
__device__ __forceinline__ Qi qinfo(const Args &a, int item) {
    Qi q;
    q.hb = item % a.hblocks, q.z = item / a.hblocks;
    q.pos = a.first + a.z0 + q.z;
    q.nwin = min(a.w, q.pos + 1);
    q.npick = a.ratio ? min(a.ktop, (q.pos + 1) / a.ratio) : 0;
    q.n = q.nwin + q.npick, q.steps = (q.n + 31) / 32;
    return q;
}
// a row as (type << 30) | index: 0 none, 1 window ring slot, 2 pass row, 3 compressed row (SRows::slot / row's choice)
__device__ __forceinline__ uint32_t slot_desc(const Args &a, int pos, int s) {
    const int p = pos - (pos - s) % a.w;
    return p >= a.first ? (2u << 30) | (uint32_t)(p - a.first) : (1u << 30) | (uint32_t)s;
}
__device__ __forceinline__ uint32_t row_desc(const Args &a, const Qi &q, int t, int r) {
    if (t < q.nwin) return slot_desc(a, q.pos, t);
    return r < 0 ? 0u : r < a.w ? slot_desc(a, q.pos, r) : (3u << 30) | (uint32_t)(r - a.w);
}
// the picks a thread needs for rows tid, tid + 256, tid + 512 (loads in flight until desc_write uses them)
__device__ __forceinline__ void picks_load(const Args &a, const Qi &q, int (&pk)[3]) {
    const int *p = a.picks + (size_t)(a.z0 + q.z) * a.pstride;
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int t = threadIdx.x + 256 * k;
        pk[k] = t >= q.nwin && t < q.n ? p[t - q.nwin] : -1;
    }
}
__device__ __forceinline__ void desc_write(uint32_t *rd, const Args &a, const Qi &q, const int (&pk)[3]) {
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int t = threadIdx.x + 256 * k;
        if (t < kSMax) rd[t] = t < q.n ? row_desc(a, q, t, pk[k]) : 0u;
    }
}

__device__ __forceinline__ uint32_t s_pack(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const uint32_t *)&v;
}
__device__ __forceinline__ uint32_t bf16_bits(float f) {
    const __nv_bfloat16 b = __float2bfloat16_rn(f);
    return (uint32_t) * (const uint16_t *)&b;
}
__device__ __forceinline__ void s_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Q: four 8 x 8 BF16 tiles (rows from lanes 8i .. 8i + 7 of tile i; thread (g, t) gets row g, columns 2t, 2t + 1 of each)
__device__ __forceinline__ void s_ldsm4(uint32_t (&r)[4], const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
// T: the same, transposed (thread (g, t) gets rows 2t, 2t + 1 of column g)
__device__ __forceinline__ void s_ldsm_t4(uint32_t (&r)[4], const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void s_frag_a(uint32_t (&a)[4], const __nv_bfloat16 *s, int ld, int m0, int k0, int g, int t) {
    const __nv_bfloat16 *p = s + (size_t)(m0 + g) * ld + k0 + 2 * t;
    a[0] = *(const uint32_t *)p;
    a[1] = *(const uint32_t *)(p + 8 * ld);
    a[2] = *(const uint32_t *)(p + 8);
    a[3] = *(const uint32_t *)(p + 8 * ld + 8);
}
__device__ __forceinline__ void s_cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    if (src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
        return;
    }
#endif
    for (int i = 0; i < 4; i++) ((uint32_t *)dst)[i] = src ? ((const uint32_t *)src)[i] : 0u;
}
__device__ __forceinline__ void s_commit() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void s_wait() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}
// G: the 128 threads of a head half (barrier 1 + half; barrier 0 is __syncthreads)
__device__ __forceinline__ void kb_bar(int id) { asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory"); }
__device__ __forceinline__ uint32_t kb_mulbf2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ void kb_spin(int clocks) {
    const long long t0 = clock64();
    while (clock64() - t0 < clocks) {
    }
}
// XD: one warp a step held at one point, both by a hash of (query, step)
__device__ __forceinline__ void kb_delay(int item, int s, int point, int warp) {
    uint32_t h = (uint32_t)item * 0x9e3779b1u ^ (uint32_t)(s + 1) * 0x85ebca6bu;
    h ^= h >> 15, h *= 0x2c1b3c6du, h ^= h >> 12;
    if ((int)(h & 7u) == warp && (int)((h >> 3) % 3u) == point) kb_spin(8000);
}

// the BF16 ring: stage st's 16 rows (rows 16 st ..) into slot `slot`; an empty row zero-filled (k_ka_attn's s_issue, d 512)
template <bool ZLD>
__device__ __forceinline__ void b_stage(__nv_bfloat16 *ring, const uint32_t *rd, int st, int slot, const Args &a) {
    if (ZLD) return;
    __nv_bfloat16 *dst = ring + (size_t)slot * 16 * kLdq;
    const int sg = threadIdx.x & 63;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int r = (int)(threadIdx.x >> 6) + 4 * k;
        const uint32_t dsc = rd[16 * st + r], ty = dsc >> 30, ix = dsc & 0x3fffffffu;
        const __nv_bfloat16 *src = !ty ? nullptr : (ty == 1 ? a.win : ty == 2 ? a.kvs : a.kv2) + (size_t)ix * kD + sg * 8;
        s_cp16(dst + (size_t)r * kLdq + sg * 8, src);
    }
}
// R: stage st's 16 records into raw slot `slot` (each slot 16 x 528 bytes; a compressed record takes its first 288; none: nothing copied)
template <bool ZLD>
__device__ __forceinline__ void r_stage(uint8_t *raw, const uint32_t *rd, int st, int slot, const Args &a) {
    if (ZLD) return;
    uint8_t *dst = raw + (size_t)slot * 16 * kR8;
    for (int i = threadIdx.x; i < 16 * (kR8 / 16); i += blockDim.x) {
        const int r = i / (kR8 / 16), sg = i % (kR8 / 16);
        const uint32_t dsc = rd[16 * st + r], ty = dsc >> 30, ix = dsc & 0x3fffffffu;
        if (!ty || (ty == 3 && sg >= kR4 / 16)) continue;
        const uint8_t *src = ty == 3 ? a.rkv2 + (size_t)ix * kR4 : (ty == 2 ? a.rkvs : a.rwin) + (size_t)ix * kR8;
        s_cp16(dst + (size_t)r * kR8 + 16 * sg, src + 16 * sg);
    }
}
// an E2M1 code's value (common.cuh kFp4[c], by its bits: no table read; k_ka_attn's c_fp4)
__device__ __forceinline__ float c_fp4(uint32_t c) {
    const uint32_t e = (c >> 1) & 3u, m = c & 1u;
    const uint32_t b = (e ? ((e + 126u) << 23) | (m << 22) : (m ? 0x3f000000u : 0u)) | ((c & 8u) << 28);
    return __uint_as_float(b);
}
// D: lanes holding an E4M3 code in their low byte -> the BF16 with its sign, exponent and mantissa in place (the value times 2^-120)
__device__ __forceinline__ uint32_t e4m3_pair(uint32_t t) { return ((t & 0x007f007fu) << 4) | ((t & 0x00800080u) << 8); }
// D: eight E2M1 codes (nibbles, the lower k first) times the scale pair sc -> four BF16 pairs
__device__ __forceinline__ void fp4x8(uint32_t *o, uint32_t w, uint32_t sc) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const uint32_t v = w >> (16 * h), sel = v & 0x7777u;
        const uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, sel), hi = __byte_perm(0x3F3F3F00u, 0x40404040u, sel);
        const uint32_t s01 = ((v << 12) & 0x8000u) | ((v << 24) & 0x80000000u), s23 = ((v << 4) & 0x8000u) | ((v << 16) & 0x80000000u);
        o[2 * h] = kb_mulbf2(__byte_perm(lo, hi, 0x5140) | s01, sc);
        o[2 * h + 1] = kb_mulbf2(__byte_perm(lo, hi, 0x7362) | s23, sc);
    }
}
// R: step s's 32 rows (stages in raw slots sl0, sl1) from their records into eb [32][kLdq] BF16; a thread a 16-value segment at a time
template <bool D>
__device__ __forceinline__ void r_expand(__nv_bfloat16 *eb, const uint8_t *raw, const uint32_t *rd, int s, int sl0, int sl1) {
    for (int i = threadIdx.x; i < 32 * 32; i += blockDim.x) {
        const int r = i >> 5, j = i & 31;
        const uint32_t ty = rd[32 * s + r] >> 30;
        const uint8_t *src = raw + ((size_t)((r >> 4) ? sl1 : sl0) * 16 + (r & 15)) * kR8;
        uint32_t o[8];
        if (!ty) {
#pragma unroll
            for (int q = 0; q < 8; q++) o[q] = 0u;
        } else if (ty == 3) {
            const uint2 cw = *(const uint2 *)(src + 8 * j);
            const uint8_t sb = src[256 + j];
            if (D && (sb & 0x7fu) != 0x7fu) {
                const uint32_t s16 = bf16_bits(e4m3_value(sb)), sc = s16 | (s16 << 16);
                fp4x8(o, cw.x, sc);
                fp4x8(o + 4, cw.y, sc);
            } else {
                const float sc = e4m3_value(sb);
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const uint32_t b = ((q < 4 ? cw.x : cw.y) >> (8 * (q & 3))) & 0xffu;
                    o[q] = s_pack(__fmul_rn(c_fp4(b & 15u), sc), __fmul_rn(c_fp4(b >> 4), sc));
                }
            }
        } else {
            const uint4 cw = *(const uint4 *)(src + 16 * j);
            const uint32_t e = src[512 + (j >> 1)];
            const uint32_t w4[4] = {cw.x, cw.y, cw.z, cw.w};
            const uint32_t nan = (((w4[0] & 0x7f7f7f7fu) + 0x01010101u) | ((w4[1] & 0x7f7f7f7fu) + 0x01010101u) | ((w4[2] & 0x7f7f7f7fu) + 0x01010101u) |
                                  ((w4[3] & 0x7f7f7f7fu) + 0x01010101u)) & 0x80808080u;
            if (D && !nan && e >= 1u && e <= 134u) {
                const uint32_t sc = ((e + 120u) << 7) * 0x10001u;
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    o[2 * q] = kb_mulbf2(e4m3_pair(__byte_perm(w4[q], 0u, 0x4140)), sc);
                    o[2 * q + 1] = kb_mulbf2(e4m3_pair(__byte_perm(w4[q], 0u, 0x4342)), sc);
                }
            } else {
                const float sc = e8m0((uint8_t)e);
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const uint32_t v = w4[q >> 1] >> (16 * (q & 1));
                    o[q] = s_pack(__fmul_rn(e4m3_value((uint8_t)(v & 0xffu)), sc), __fmul_rn(e4m3_value((uint8_t)((v >> 8) & 0xffu)), sc));
                }
            }
        }
        uint4 *dst = (uint4 *)(eb + (size_t)r * kLdq + 16 * j);
        dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
        dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    }
}
// a query's q (its head block's 32 heads x 512 BF16) into qs, 16-byte cp.async (no commit)
__device__ __forceinline__ void q_copy(__nv_bfloat16 *qs, const Args &a, const Qi &q) {
    const uint16_t *src = a.q16 + (size_t)q.z * a.qd + (size_t)q.hb * kSH * kD;
    for (int i = threadIdx.x; i < kSH * (kD / 8); i += blockDim.x) {
        const int h = i >> 6, sg = i & 63;
        s_cp16(qs + (size_t)h * kLdq + 8 * sg, src + (size_t)h * kD + 8 * sg);
    }
}
// k_ka_attn's k_rope: s_begin16's RoPE on q in shared memory (thread i the pair (head, p) of the last rope dims), the same expressions
__device__ __forceinline__ void q_rope(__nv_bfloat16 *qs, const Args &a, const Qi &q) {
    const float *cs = a.cs + (size_t)q.z * a.rope;
    const int pairs = a.rope / 2;
    for (int i = threadIdx.x; i < kSH * pairs; i += blockDim.x) {
        const int h = i / pairs, p = i % pairs, k = kD - a.rope + 2 * p;
        uint32_t *at = (uint32_t *)(qs + (size_t)h * kLdq + k);
        const uint32_t v = *at;
        const float c = cs[2 * p], s = cs[2 * p + 1], x = bf16_lo(v), y = bf16_hi(v);
        *at = s_pack(bf16r(fmaf(x, c, -__fmul_rn(y, s))), bf16r(fmaf(x, s, __fmul_rn(y, c))));
    }
}
// QK of the warp's 16 x 8 tile: heads hb.. of qs against rows r0 .. r0 + 7 (r0: the row of g = 0), k from 0 to 511 in steps of 16
template <bool Q>
__device__ __forceinline__ void qk(float (&c)[4], const __nv_bfloat16 *qs, const __nv_bfloat16 *r0, int hb, int g, int t, int lane) {
    if (Q) {
        const __nv_bfloat16 *pa = qs + (size_t)(hb + (lane & 7) + 8 * ((lane >> 3) & 1)) * kLdq + 8 * (lane >> 4);
        const __nv_bfloat16 *pb = r0 + (size_t)(lane & 7) * kLdq + 8 * (lane >> 3);
#pragma unroll
        for (int kp = 0; kp < kD / 32; kp++) {
            uint32_t b[4], a0[4], a1[4];
            s_ldsm4(b, pb + 32 * kp);  // b0, b1 of k 32 kp, then of 32 kp + 16
            s_ldsm4(a0, pa + 32 * kp);
            s_mma(c, a0, b[0], b[1]);
            s_ldsm4(a1, pa + 32 * kp + 16);
            s_mma(c, a1, b[2], b[3]);
        }
    } else {
        const __nv_bfloat16 *r = r0 + (size_t)g * kLdq;
        for (int k0 = 0; k0 < kD; k0 += 16) {
            const uint32_t b0 = *(const uint32_t *)(r + k0 + 2 * t), b1 = *(const uint32_t *)(r + k0 + 2 * t + 8);
            uint32_t a[4];
            s_frag_a(a, qs, kLdq, hb, k0, g, t);
            s_mma(c, a, b0, b1);
        }
    }
}

// the dynamic shared memory (bytes from its start)
struct Lay {
    size_t qs, ps, rows, raw, rd, red, alpha, sum, ch, total;
};
__host__ __device__ inline Lay lay(int F) {
    Lay L{};
    L.qs = 0;
    L.ps = (size_t)kSH * kLdq * 2;
    L.rows = L.ps + (size_t)kSH * kLdp * 2;
    size_t o;
    if (F & kFR) {
        L.raw = L.rows + (size_t)32 * kLdq * 2;  // eb [32][kLdq] (after the loop: the denominators), then raw 3 x 16 x 528
        o = L.raw + (size_t)kSRing * 16 * kR8;
        L.ch = L.rows;
    } else {
        L.raw = 0;
        o = L.rows + (size_t)kSRing * 16 * kLdq * 2;
    }
    L.rd = o, o += (size_t)((F & kFP) ? 2 : 1) * kSMax * 4;
    L.red = o, o += (size_t)kSH * 4 * 4;
    L.alpha = o, o += (size_t)kSH * 4;
    L.sum = o, o += (size_t)kSH * 4;
    if (!(F & kFR)) L.ch = o, o += (size_t)kSH * 33 * 4;
    L.total = o;
    return L;
}

template <int F>
__global__ void __launch_bounds__(256, 1) k_kb_attn(const Args a) {
    extern __shared__ __align__(16) unsigned char s_sm[];
    constexpr bool R = F & kFR, D = F & kFD, Q = F & kFQ, G = F & kFG, P = F & kFP, XS = F & kFXS, XD = F & kFXD, ZQK = F & kZQK, ZPV = F & kZPV,
                   ZDQ = F & kZDQ, ZLD = F & kZLD;
    constexpr int NM = G ? 1 : 2, NJ = G ? 16 : 8, AQ = R ? 0 : 2;  // AQ: commit groups after the next query's q (P)
    pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, grp = warp >> 2, hb = grp * 16, rw = (warp & 3) * 8;
    const int dwb = G ? (warp & 3) * 128 : warp * 64;  // PV: the warp's first dim
    const Lay L = lay(F);
    __nv_bfloat16 *qs = (__nv_bfloat16 *)(s_sm + L.qs);    // q [32][kLdq]
    __nv_bfloat16 *ps = (__nv_bfloat16 *)(s_sm + L.ps);    // the step's exps [32][kLdp]
    __nv_bfloat16 *rows = (__nv_bfloat16 *)(s_sm + L.rows);  // the BF16 ring, or (R) eb: the step's rows
    uint8_t *raw = s_sm + L.raw;                           // R: the records' ring
    uint32_t *rdb = (uint32_t *)(s_sm + L.rd);             // the rows' descriptors (P: two buffers)
    float *red = (float *)(s_sm + L.red), *alpha = (float *)(s_sm + L.alpha), *sum = (float *)(s_sm + L.sum), *ch = (float *)(s_sm + L.ch);
    int item = P ? (int)blockIdx.x : (int)(blockIdx.y * gridDim.x + blockIdx.x);
    if (item >= a.items) return;
    Qi cur = qinfo(a, item);
    int nitem = item + (P ? (int)gridDim.x : a.items);
    bool has_nxt = P && nitem < a.items;
    Qi nxt = qinfo(a, has_nxt ? nitem : item);
    int base = 0, rdc = 0, ndue = 0, nsent = 0;  // base: the ring's stage number of the query's stage 0; ndue / nsent: the next query's stages
    bool ready = false;                          // due / issued so far, and whether its descriptors are written
    auto stage = [&](const uint32_t *rd, int st, int slot) {
        if (F & kFR) r_stage<(F & kZLD) != 0>(raw, rd, st, slot, a);
        else b_stage<(F & kZLD) != 0>(rows, rd, st, slot, a);
    };
    // the ring's stage gs into slot gs % 3, then one commit (empty past the queries this CTA has)
    auto issue = [&](int gs) {
        const int u = gs - base, nc = 2 * cur.steps;
        if (u < nc) {
            stage(rdb + kSMax * rdc, u, gs % kSRing);
        } else if (P && has_nxt && u - nc < 2 * nxt.steps) {
            ndue = u - nc + 1;
            if (ready)
                for (; nsent < ndue; nsent++) stage(rdb + kSMax * (rdc ^ 1), nsent, (base + nc + nsent) % kSRing);
        }
        s_commit();
    };
    {  // the first query's start (k_ka_attn's K, the picks read into registers)
        int pk[3];
        picks_load(a, cur, pk);
        q_copy(qs, a, cur);
        s_commit();
        desc_write(rdb, a, cur, pk);
        __syncthreads();
        issue(0);
        issue(1);
        issue(2);
        s_wait<3>();  // q in (the three stages may be in flight)
        __syncthreads();
        q_rope(qs, a, cur);
        __syncthreads();
    }
    for (;;) {
        const uint32_t *rd = rdb + kSMax * rdc;
        float mr0 = -1e30f, mr1 = -1e30f, l[4] = {0.f, 0.f, 0.f, 0.f};
        float acc[NM * NJ][4];
#pragma unroll
        for (int j = 0; j < NM * NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[j][e] = 0.f;
        int pk[3] = {-1, -1, -1};
        for (int s = 0; s < cur.steps; s++) {
            s_wait<1>();  // stages 2 s, 2 s + 1 in
            if (!(XS && R && s > 0)) __syncthreads();
            if (P && s == 0 && has_nxt) picks_load(a, nxt, pk);
            const int sl0 = (base + 2 * s) % kSRing, sl1 = (base + 2 * s + 1) % kSRing;
            if (R) {
                if (!ZDQ) r_expand<D>(rows, raw, rd, s, sl0, sl1);
                __syncthreads();  // the step's rows in BF16; the raw slots of stages 2 s, 2 s + 1 free
                issue(base + 2 * s + 3);
                issue(base + 2 * s + 4);
            }
            if (XD) kb_delay(item, s, 0, warp);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const __nv_bfloat16 *qr = R ? rows + (size_t)rw * kLdq : rows + ((size_t)((rw >> 4) ? sl1 : sl0) * 16 + (rw & 15)) * kLdq;
            if (!ZQK) qk<Q>(c, qs, qr, hb, g, t, lane);
            float x0 = -1e30f, x1 = -1e30f;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int col = s * 32 + rw + 2 * t + (e & 1);
                c[e] = col < cur.n && rd[col] != 0u ? c[e] * a.scale : -INFINITY;
                if (e < 2) x0 = fmaxf(x0, c[e]);
                else x1 = fmaxf(x1, c[e]);
            }
            for (int o = 1; o <= 2; o <<= 1) x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, o)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, o));
            if (t == 0) red[(hb + g) * 4 + (warp & 3)] = x0, red[(hb + g + 8) * 4 + (warp & 3)] = x1;
            const bool last = s == cur.steps - 1;
            if (G && !(P && last && has_nxt)) kb_bar(1 + grp);
            else __syncthreads();  // (P, last step: every warp past this query's QK)
            if (P && s == 0 && has_nxt) {
                desc_write(rdb + kSMax * (rdc ^ 1), a, nxt, pk);
                ready = true;
            }
            if (P && last && has_nxt) {
                q_copy(qs, a, nxt);
                s_commit();
            }
            float n0 = mr0, n1 = mr1;
            for (int j = 0; j < 4; j++) n0 = fmaxf(n0, red[(hb + g) * 4 + j]), n1 = fmaxf(n1, red[(hb + g + 8) * 4 + j]);
            const float a0 = expf(mr0 - n0), a1 = expf(mr1 - n1);
            mr0 = n0, mr1 = n1;
            if ((warp & 3) == 0 && t == 0) alpha[hb + g] = a0, alpha[hb + g + 8] = a1;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float ex = expf(c[e] - (e < 2 ? n0 : n1));
                l[e] = l[e] * (e < 2 ? a0 : a1) + ex;
                ps[(size_t)(hb + g + 8 * (e >> 1)) * kLdp + rw + 2 * t + (e & 1)] = __float2bfloat16_rn(ex);
            }
            if (G) kb_bar(1 + grp);
            else __syncthreads();
#pragma unroll
            for (int m = 0; m < NM; m++) {
                const int hm = 16 * (G ? grp : m);
                const float s0 = alpha[hm + g], s1 = alpha[hm + g + 8];
#pragma unroll
                for (int j = 0; j < NJ; j++) acc[m * NJ + j][0] *= s0, acc[m * NJ + j][1] *= s0, acc[m * NJ + j][2] *= s1, acc[m * NJ + j][3] *= s1;
            }
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                if (XD) kb_delay(item, s, 1 + kk / 16, warp);
                const __nv_bfloat16 *vs = R ? rows + (size_t)kk * kLdq : rows + (size_t)(kk ? sl1 : sl0) * 16 * kLdq;
                if (!ZPV) {
                    uint32_t af[NM][4];
#pragma unroll
                    for (int m = 0; m < NM; m++) s_frag_a(af[m], ps, kLdp, 16 * (G ? grp : m), kk, g, t);
#pragma unroll
                    for (int j = 0; j < NJ; j += 2) {
                        uint32_t b[4];  // b0, b1 of j, then of j + 1
                        const int q = lane >> 3;
                        s_ldsm_t4(b, vs + (size_t)((q & 1) * 8 + (lane & 7)) * kLdq + dwb + 8 * (j + (q >> 1)));
#pragma unroll
                        for (int m = 0; m < NM; m++) s_mma(acc[m * NJ + j], af[m], b[0], b[1]);
#pragma unroll
                        for (int m = 0; m < NM; m++) s_mma(acc[m * NJ + j + 1], af[m], b[2], b[3]);
                    }
                }
                if (!R && kk == 0) {  // E: stage 2 s's slot free once every warp is past QK and the first half of PV
                    if (!XS) __syncthreads();
                    issue(base + 2 * s + 3);
                }
            }
            if (!R) {
                __syncthreads();  // the stages, ps, alpha and red read: the next step's copies go over the stages
                issue(base + 2 * s + 4);
            }
        }
        if (!has_nxt) s_wait<0>();
        if (R) __syncthreads();  // (ch is in eb's room: the last step's PV read it)
#pragma unroll
        for (int e = 0; e < 4; e++) ch[(hb + g + 8 * (e >> 1)) * 33 + rw + 2 * t + (e & 1)] = l[e];
        if ((warp & 3) == 0 && t == 0) red[hb + g] = mr0, red[hb + g + 8] = mr1;
        __syncthreads();
        const int h0 = cur.hb * kSH;
        if (threadIdx.x < kSH) {
            const int h = threadIdx.x;
            float v = 0.f;
            for (int i = 0; i < 32; i++) v += ch[h * 33 + i];
            sum[h] = v + expf(a.sink[h0 + h] - red[h]);
        }
        __syncthreads();
        uint16_t *o16 = (uint16_t *)a.out + (size_t)cur.z * a.qd + (size_t)h0 * kD;
#pragma unroll
        for (int m = 0; m < NM; m++)
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int e = 0; e < 4; e += 2) {
                    const int h = 16 * (G ? grp : m) + g + 8 * (e >> 1), dim = dwb + 8 * j + 2 * t;
                    const uint32_t lo = __float_as_uint(bf16r(acc[m * NJ + j][e] / sum[h])) >> 16, hi = __float_as_uint(bf16r(acc[m * NJ + j][e + 1] / sum[h])) >> 16;
                    *(uint32_t *)(o16 + (size_t)h * kD + dim) = lo | (hi << 16);
                }
        if (!P || !has_nxt) break;
        // the next query: its first three stages are in the ring or due (issued now if its descriptors came late), its q in flight
        base += 2 * cur.steps, rdc ^= 1, cur = nxt;
        const int due = min(3, 2 * cur.steps);
        if (nsent < due) {
            for (; nsent < due; nsent++) stage(rdb + kSMax * rdc, nsent, (base + nsent) % kSRing);
            s_commit();
            s_wait<0>();
        } else {
            s_wait<AQ>();
        }
        __syncthreads();
        q_rope(qs, a, cur);
        __syncthreads();
        item = nitem, nitem += (int)gridDim.x, has_nxt = nitem < a.items;
        nxt = qinfo(a, has_nxt ? nitem : item);
        ready = false, ndue = 0, nsent = 0;
    }
}

static int kb_sms() {
    static int v = [] {
        int d = 0, n = 0;
        if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d) != cudaSuccess || n <= 0) n = 48;
        return n;
    }();
    return v;
}

template <int F>
int run(const Args &a, int nq, cudaStream_t st) {
    const size_t smem = lay(F).total;
    static bool granted = false;
    if (!granted) {
        if (cudaFuncSetAttribute(k_kb_attn<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        granted = true;
    }
    if (nq <= 0) return 1;
    const dim3 grid = (F & kFP) ? dim3((unsigned)min(a.items, kb_sms())) : dim3((unsigned)a.hblocks, (unsigned)nq);
    k_kb_attn<F><<<grid, 256, smem, st>>>(a);
    return 1;
}

}  // namespace kb
}  // namespace

extern "C" {

// stbl_pf_attn2's arguments (out BF16 [nq][heads][512] at the chunk's row 0, as there) with this file's flags (file head). 0 (nothing queued):
// a shape or a flag set it does not take, or no grant of its shared memory. nq 0: whether it takes them (and the grant made).
int stbl_pf_attn3(void *out, int flags, const void *q16, const float *cs, int rope, const void *win, int w, const void *kv2, const void *kvs,
                  const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d,
                  float scale, const void *rwin, const void *rkvs, const void *rkv2, cudaStream_t st) {
    using namespace kb;
    if (heads % kSH || heads <= 0 || d != kD || n_idx_max <= 0 || n_idx_max > kSMax || rope < 0 || rope > d || rope % 2 || w <= 0 || ((uintptr_t)q16 & 15))
        return 0;
    if ((flags & kFR) && (!rkvs || ((uintptr_t)rwin & 15) || ((uintptr_t)rkvs & 15) || ((uintptr_t)rkv2 & 15))) return 0;
    if ((flags & kFD) && !(flags & kFR)) return 0;
    const size_t qd = (size_t)heads * d;
    const Args a{(uint16_t *)out + (size_t)z0 * qd, qd, (const uint16_t *)q16, cs, rope, (const __nv_bfloat16 *)win, (const __nv_bfloat16 *)kv2,
                 (const __nv_bfloat16 *)kvs, (const uint8_t *)rwin, (const uint8_t *)rkvs, (const uint8_t *)rkv2, picks, w, first, z0, ktop, ratio, pstride,
                 sink, scale, heads / kSH, heads / kSH * (nq > 0 ? nq : 0)};
#define KB_CASE(F) \
    case F: return run<F>(a, nq, st);
    switch (flags) {
        KB_CASE(0) KB_CASE(4) KB_CASE(12) KB_CASE(20) KB_CASE(28)                // BF16 rows: base, Q, QG, QP, QGP
        KB_CASE(1) KB_CASE(3) KB_CASE(7) KB_CASE(15) KB_CASE(23) KB_CASE(31)    // records: base, D, DQ, DQG, DQP, DQGP
        KB_CASE(92) KB_CASE(95) KB_CASE(124) KB_CASE(127)                       // XD on QGP / DQGP; XS + XD on them (controls)
        KB_CASE(128) KB_CASE(256) KB_CASE(1024)                                 // timing only: base without QK / PV / row copies
        KB_CASE(129) KB_CASE(257) KB_CASE(513) KB_CASE(1025)                    // records base without QK / PV / expansion / row copies
        KB_CASE(135) KB_CASE(263) KB_CASE(519)                                  // DQ without QK / PV / expansion
    }
#undef KB_CASE
    return 0;
}

}  // extern "C"
