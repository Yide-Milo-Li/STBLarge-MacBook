// DeepSeek-V4.1 prefill attention, kernels_pfw16.cu's k_w16_attn with its entry, its exit and its rows changed, every output bit the same
// (nothing calls these yet: the kernel-level bench compares them with k_w16_attn before the engine takes any of them).
//  - K (flag 1): the block's q (32 heads of BF16) and its query's picks fetched in one batch of 16-byte cp.async at the start; the row
//    pointers from the picks in shared memory, the ring's first three stages issued, then the RoPE of q in shared memory (s_begin16's
//    expressions on the same values); the denominators' scratch 33 floats a row (the same sums in the same order).
//  - Y (flag 2): the output stored as BF16 (out written as bf16r(acc / sum), so the low half of every FP32 output is 0): the same bits,
//    half the bytes. stbl_pf_rq_codes16 is mx8_rq_enc (kernels_pfmx8.cu) reading those BF16 values: the same codes and scale bytes.
//  - C (flag 4, with K): the rows read as their quantized records -- a window or pass row 528 bytes (512 E4M3 codes, 16 UE8M0 bytes), a
//    compressed row 288 bytes (256 bytes of E2M1 codes, low nibble first, 32 E4M3 scales of 16) -- into a ring of three 16-row stages,
//    each step's 32 rows expanded once into BF16 in shared memory. A record's value is code x scale, at most 6 significant bits, exactly the
//    value ops/act_quant.cu wrote (bf16r of the same product), so the BF16 rows are those k_w16_attn reads. stbl_pf_kv_rec8 / _rec4 are
//    k_act_quant_fp8 / k_act_quant_fp4 (block 16, E4M3 scales) that also write the records, from the same expressions.
//  - T (flag 8): PV's B fragments by ldmatrix .trans (thread (g, t) gets rows 2t, 2t + 1 of column g of an 8 x 8 tile: the values s_pair
//    reads), the same MMAs.
//  - E (flag 16): the next stages issued as soon as their slots are free (C: right after the expansion; the BF16 ring: stage 2s + 3 after
//    the first half of PV, behind one more __syncthreads), not at the end of the step.
//  - flag 32: a control for the bench's stress run only (one __syncthreads left out: C the one after the expansion, the ring the one
//    before E's early issue); it races and is never taken by anything else.
// Each step's 32 rows, the QK / softmax / PV expressions and their order, and the denominators' chain are k_w16_attn's.
// A compile unit of its own; nothing else calls its kernels, and the decode path never does.
#include "ops/common.cuh"

#include <stdio.h>

namespace {
namespace ka {

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

constexpr int kSH = 32;      // heads a block
constexpr int kSSteps = 20;  // steps of 32 rows: rows a query at most
constexpr int kSMax = kSSteps * 32;
constexpr int kSRing = 3;  // stages of 16 rows in the ring
constexpr int kPk = 512;   // picks K holds in shared memory
constexpr int kR8 = 528, kR4 = 288;  // record bytes of a 512-wide row: E4M3 + UE8M0, E2M1 + E4M3
enum : int { kFK = 1, kFY = 2, kFC = 4, kFT = 8, kFE = 16, kFNS = 32 };

// kernels_pfw16.cu SRows, as it is there, and row_s: row with the picks read from shared memory (pks: the query's picks from its first).
struct SRows {
    const __nv_bfloat16 *win, *kv2, *kvs;
    const int *picks;
    int w, first, z0, ktop, ratio, pstride, d;
    int pos, nwin, npick;
    const int *pk;
    __device__ void at(int z) {
        pos = first + z0 + z;
        nwin = min(w, pos + 1);
        npick = ratio ? min(ktop, (pos + 1) / ratio) : 0;
        pk = picks + (size_t)(z0 + z) * pstride;
    }
    __device__ int count() const { return nwin + npick; }
    __device__ const __nv_bfloat16 *slot(int s) const {
        const int p = pos - (pos - s) % w;
        return p >= first ? kvs + (size_t)(p - first) * d : win + (size_t)s * d;
    }
    __device__ const __nv_bfloat16 *row(int t) const {
        if (t < nwin) return slot(t);
        const int r = pk[t - nwin];
        return r < 0 ? nullptr : r < w ? slot(r) : kv2 + (size_t)(r - w) * d;
    }
    __device__ const __nv_bfloat16 *row_s(int t, const int *pks) const {
        if (t < nwin) return slot(t);
        const int r = pks[t - nwin];
        return r < 0 ? nullptr : r < w ? slot(r) : kv2 + (size_t)(r - w) * d;
    }
    // C: the row's record as (type << 30) | index -- 0 none, 1 window ring slot, 2 pass row, 3 compressed row (the same choice as row)
    __device__ uint32_t slot_rec(int s) const {
        const int p = pos - (pos - s) % w;
        return p >= first ? (2u << 30) | (uint32_t)(p - first) : (1u << 30) | (uint32_t)s;
    }
    __device__ uint32_t rec(int t, const int *pks) const {
        if (t < nwin) return slot_rec(t);
        const int r = pks[t - nwin];
        return r < 0 ? 0u : r < w ? slot_rec(r) : (3u << 30) | (uint32_t)(r - w);
    }
};
struct SRec {
    const uint8_t *win, *kvs, *kv2;  // the window ring's, the pass rows', the compressed rows' records
};

__device__ __forceinline__ uint32_t s_pack(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const uint32_t *)&v;
}
__device__ __forceinline__ uint32_t s_pair(const __nv_bfloat16 *lo, const __nv_bfloat16 *hi) {
    return (uint32_t)*(const uint16_t *)lo | (uint32_t)*(const uint16_t *)hi << 16;
}
__device__ __forceinline__ void s_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// T: four 8 x 8 BF16 tiles, transposed (rows from lanes 8i .. 8i + 7 of tile i)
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
__device__ __forceinline__ void s_issue(__nv_bfloat16 *ring, const __nv_bfloat16 *const *rp, int t, int nch, int d, int ldq) {
    if (t < nch) {
        __nv_bfloat16 *dst = ring + (size_t)(t % kSRing) * 16 * ldq;
        const int segs = d / 8;
        for (int i = threadIdx.x; i < 16 * segs; i += blockDim.x) {
            const int r = i / segs, sg = i % segs;
            const __nv_bfloat16 *src = rp[16 * t + r];
            s_cp16(dst + (size_t)r * ldq + sg * 8, src ? src + sg * 8 : nullptr);
        }
    }
    s_commit();
}
// C: stage t's 16 records into raw slot t % 3 (each slot 528 bytes; a compressed record takes its first 288); none: nothing copied
__device__ __forceinline__ void c_issue(uint8_t *raw, const uint32_t *rd, int t, int nch, const SRec &rec) {
    if (t < nch) {
        uint8_t *dst = raw + (size_t)(t % kSRing) * 16 * kR8;
        for (int i = threadIdx.x; i < 16 * (kR8 / 16); i += blockDim.x) {
            const int r = i / (kR8 / 16), sg = i % (kR8 / 16);
            const uint32_t dsc = rd[16 * t + r], ty = dsc >> 30, ix = dsc & 0x3fffffffu;
            if (!ty || (ty == 3 && sg >= kR4 / 16)) continue;
            const uint8_t *src = ty == 3 ? rec.kv2 + (size_t)ix * kR4 : (ty == 2 ? rec.kvs : rec.win) + (size_t)ix * kR8;
            s_cp16(dst + (size_t)r * kR8 + 16 * sg, src + 16 * sg);
        }
    }
    s_commit();
}
// an E2M1 code's value (common.cuh kFp4[c], by its bits: no table read)
__device__ __forceinline__ float c_fp4(uint32_t c) {
    const uint32_t e = (c >> 1) & 3u, m = c & 1u;
    const uint32_t b = (e ? ((e + 126u) << 23) | (m << 22) : (m ? 0x3f000000u : 0u)) | ((c & 8u) << 28);
    return __uint_as_float(b);
}
// C: step s's 32 rows (stages 2 s, 2 s + 1) from their records into eb [32][ldq] BF16; a thread a 16-value segment at a time
__device__ __forceinline__ void c_expand(__nv_bfloat16 *eb, const uint8_t *raw, const uint32_t *rd, int s, int ldq) {
    for (int i = threadIdx.x; i < 32 * 32; i += blockDim.x) {
        const int r = i >> 5, j = i & 31;
        const uint32_t ty = rd[32 * s + r] >> 30;
        const uint8_t *src = raw + ((size_t)((2 * s + (r >> 4)) % kSRing) * 16 + (r & 15)) * kR8;
        uint32_t o[8];
        if (!ty) {
#pragma unroll
            for (int q = 0; q < 8; q++) o[q] = 0u;
        } else if (ty == 3) {
            const uint2 cw = *(const uint2 *)(src + 8 * j);
            const float sc = e4m3_value(src[256 + j]);
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const uint32_t b = ((q < 4 ? cw.x : cw.y) >> (8 * (q & 3))) & 0xffu;
                o[q] = s_pack(__fmul_rn(c_fp4(b & 15u), sc), __fmul_rn(c_fp4(b >> 4), sc));
            }
        } else {
            const uint4 cw = *(const uint4 *)(src + 16 * j);
            const float sc = e8m0(src[512 + (j >> 1)]);
            const uint32_t w4[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const uint32_t v = w4[q >> 1] >> (16 * (q & 1));
                o[q] = s_pack(__fmul_rn(e4m3_value((uint8_t)(v & 0xffu)), sc), __fmul_rn(e4m3_value((uint8_t)((v >> 8) & 0xffu)), sc));
            }
        }
        uint4 *dst = (uint4 *)(eb + (size_t)r * ldq + 16 * j);
        dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
        dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    }
}
// kernels_pfw16.cu s_begin16, as it is there
__device__ __forceinline__ void s_begin16(__nv_bfloat16 *qs, const __nv_bfloat16 **rp, const uint16_t *q16, const float *cs, int rope,
                                          const SRows &rows, int d, int ldq, int n) {
    for (int i = threadIdx.x; i < kSH * d / 2; i += blockDim.x) {
        const int h = 2 * i / d, k = 2 * i % d;
        uint32_t v = *(const uint32_t *)(q16 + (size_t)h * d + k);
        if (k >= d - rope) {
            const int p = (k - (d - rope)) / 2;
            const float c = cs[2 * p], s = cs[2 * p + 1], a = bf16_lo(v), b = bf16_hi(v);
            v = s_pack(bf16r(fmaf(a, c, -__fmul_rn(b, s))), bf16r(fmaf(a, s, __fmul_rn(b, c))));
        }
        *(uint32_t *)(qs + (size_t)h * ldq + k) = v;
    }
    for (int i = threadIdx.x; i < kSMax; i += blockDim.x) rp[i] = i < n ? rows.row(i) : nullptr;
}
// K: s_begin16's RoPE on q already in shared memory (thread i the pair (head, p) of the last rope dims), the same expressions
__device__ __forceinline__ void k_rope(__nv_bfloat16 *qs, const float *cs, int rope, int d, int ldq) {
    const int pairs = rope / 2;
    for (int i = threadIdx.x; i < kSH * pairs; i += blockDim.x) {
        const int h = i / pairs, p = i % pairs, k = d - rope + 2 * p;
        uint32_t *at = (uint32_t *)(qs + (size_t)h * ldq + k);
        const uint32_t v = *at;
        const float c = cs[2 * p], s = cs[2 * p + 1], a = bf16_lo(v), b = bf16_hi(v);
        *at = s_pack(bf16r(fmaf(a, c, -__fmul_rn(b, s))), bf16r(fmaf(a, s, __fmul_rn(b, c))));
    }
}
__device__ __forceinline__ void s_qk(float (&c)[4], const __nv_bfloat16 *qs, int ldq, const __nv_bfloat16 *r, int d, int hb, int g, int t) {
    c[0] = c[1] = c[2] = c[3] = 0.f;
    for (int k0 = 0; k0 < d; k0 += 16) {
        const uint32_t b0 = *(const uint32_t *)(r + k0 + 2 * t), b1 = *(const uint32_t *)(r + k0 + 2 * t + 8);
        uint32_t a[4];
        s_frag_a(a, qs, ldq, hb, k0, g, t);
        s_mma(c, a, b0, b1);
    }
}

// The layout of the dynamic shared memory (bytes from its start).
struct Lay {
    size_t qs, ps, ring, rp, red, alpha, ch, sum, pks, total;
};
__host__ __device__ inline Lay lay(int F, int d) {
    const size_t ldq = d + 8;
    Lay L{};
    L.qs = 0;
    L.ps = (size_t)kSH * ldq * 2;
    size_t o = L.ps + (size_t)kSH * 40 * 2;  // (k_w16_attn's s_r1)
    L.ring = o;
    if (F & kFC) {
        // eb [32][ldq] BF16 (the step's rows; before the loop the picks, after it the denominators), raw 3 x 16 x 528, rd 640 x 4
        o += (size_t)32 * ldq * 2;
        L.rp = o + (size_t)kSRing * 16 * kR8;  // (rd)
        o = L.rp + (size_t)kSMax * 4;
        L.pks = L.ring, L.ch = L.ring;
    } else {
        o += (size_t)kSRing * 16 * ldq * 2;
        L.rp = o;
        o += (size_t)kSMax * sizeof(void *);
    }
    L.red = o, o += (size_t)kSH * 4 * 4;
    L.alpha = o, o += (size_t)kSH * 4;
    if (!(F & kFC)) L.ch = o, o += (size_t)kSH * ((F & kFK) ? 33 : 32) * 4;
    L.sum = o, o += (size_t)kSH * 4;
    if ((F & kFK) && !(F & kFC)) L.pks = o, o += (size_t)kPk * 4;
    L.total = o;
    return L;
}

// k_w16_attn (kernels_pfw16.cu) with K / Y / C / T / E (file head). out: FP32 or, Y, BF16 [nq][heads][d] (query blockIdx.y at
// out + blockIdx.y * ostride); q16 / cs as k_w16_attn's; rec: C's records.
template <int F>
__global__ void __launch_bounds__(256, 1) k_ka_attn(void *out, size_t ostride, SRows rows, const uint16_t *q16, size_t qstride, const float *cs,
                                                    int rope, const float *sink, float scale, SRec rec) {
    extern __shared__ __align__(16) unsigned char s_sm[];
    constexpr bool K = F & kFK, Y = F & kFY, C = F & kFC, T = F & kFT, E = F & kFE, NS = F & kFNS;
    constexpr int CHS = K ? 33 : 32;
    pdl_wait();
    const int d = rows.d, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, h0 = blockIdx.x * kSH;
    rows.at(blockIdx.y);
    const int n = rows.count(), ldq = d + 8, ldp = 32 + 8, steps = (n + 31) / 32, nch = 2 * steps;
    const Lay L = lay(F, d);
    __nv_bfloat16 *qs = (__nv_bfloat16 *)(s_sm + L.qs);  // q [32][ldq]
    __nv_bfloat16 *ps = (__nv_bfloat16 *)(s_sm + L.ps);  // the step's exps [32][ldp]
    __nv_bfloat16 *ring = (__nv_bfloat16 *)(s_sm + L.ring);  // the BF16 ring (C: eb, the step's rows)
    uint8_t *raw = s_sm + L.ring + (size_t)32 * ldq * 2;     // C: the records' ring
    const __nv_bfloat16 **rp = (const __nv_bfloat16 **)(s_sm + L.rp);
    uint32_t *rd = (uint32_t *)(s_sm + L.rp);  // C: the rows' records
    int *pks = (int *)(s_sm + L.pks);
    float *red = (float *)(s_sm + L.red), *alpha = (float *)(s_sm + L.alpha), *ch = (float *)(s_sm + L.ch), *sum = (float *)(s_sm + L.sum);
    q16 += (size_t)blockIdx.y * qstride + (size_t)h0 * d;
    cs += (size_t)blockIdx.y * rope;
    if (K) {
        const int npk = (rows.npick + 3) / 4;
        for (int i = threadIdx.x; i < npk; i += blockDim.x) s_cp16(pks + 4 * i, rows.pk + 4 * i);
        s_commit();  // G1: the picks
        const int segs = d / 8;
        for (int i = threadIdx.x; i < kSH * segs; i += blockDim.x) {
            const int h = i / segs, sg = i % segs;
            s_cp16(qs + (size_t)h * ldq + 8 * sg, q16 + (size_t)h * d + 8 * sg);
        }
        s_commit();  // G2: q
        s_wait<1>();
        __syncthreads();
        if (C) {
            for (int i = threadIdx.x; i < kSMax; i += blockDim.x) rd[i] = i < n ? rows.rec(i, pks) : 0u;
        } else {
            for (int i = threadIdx.x; i < kSMax; i += blockDim.x) rp[i] = i < n ? rows.row_s(i, pks) : nullptr;
        }
        __syncthreads();
        if (C) {
            c_issue(raw, rd, 0, nch, rec);
            c_issue(raw, rd, 1, nch, rec);
            c_issue(raw, rd, 2, nch, rec);
        } else {
            s_issue(ring, rp, 0, nch, d, ldq);
            s_issue(ring, rp, 1, nch, d, ldq);
            s_issue(ring, rp, 2, nch, d, ldq);
        }
        s_wait<3>();  // G2 in (the three stages may be in flight)
        __syncthreads();
        k_rope(qs, cs, rope, d, ldq);
        __syncthreads();
    } else {
        s_begin16(qs, rp, q16, cs, rope, rows, d, ldq, n);
        __syncthreads();
        s_issue(ring, rp, 0, nch, d, ldq);
        s_issue(ring, rp, 1, nch, d, ldq);
        s_issue(ring, rp, 2, nch, d, ldq);
    }
    const int hb = (warp >> 2) * 16, rw = (warp & 3) * 8, nt = d / 64, dw = warp * (d / 8);
    float mr0 = -1e30f, mr1 = -1e30f, l[4] = {0.f, 0.f, 0.f, 0.f};
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[mt][j][e] = 0.f;
    for (int s = 0; s < steps; s++) {
        s_wait<1>();  // stages 2 s, 2 s + 1 in
        __syncthreads();
        if (C) {
            c_expand(ring, raw, rd, s, ldq);
            if (!NS) __syncthreads();  // the step's rows in BF16; the raw slots of stages 2 s, 2 s + 1 free
            if (E) {
                c_issue(raw, rd, 2 * s + 3, nch, rec);
                c_issue(raw, rd, 2 * s + 4, nch, rec);
            }
        }
        float c[4];
        const __nv_bfloat16 *qr = C ? ring + (size_t)(rw + g) * ldq : ring + ((size_t)((2 * s + (rw >> 4)) % kSRing) * 16 + (rw & 15) + g) * ldq;
        s_qk(c, qs, ldq, qr, d, hb, g, t);
        float x0 = -1e30f, x1 = -1e30f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int col = s * 32 + rw + 2 * t + (e & 1);
            c[e] = col < n && (C ? rd[col] != 0u : rp[col] != nullptr) ? c[e] * scale : -INFINITY;
            if (e < 2) x0 = fmaxf(x0, c[e]);
            else x1 = fmaxf(x1, c[e]);
        }
        for (int o = 1; o <= 2; o <<= 1) x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, o)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, o));
        if (t == 0) red[(hb + g) * 4 + (warp & 3)] = x0, red[(hb + g + 8) * 4 + (warp & 3)] = x1;
        __syncthreads();
        float n0 = mr0, n1 = mr1;
        for (int j = 0; j < 4; j++) n0 = fmaxf(n0, red[(hb + g) * 4 + j]), n1 = fmaxf(n1, red[(hb + g + 8) * 4 + j]);
        const float a0 = expf(mr0 - n0), a1 = expf(mr1 - n1);
        mr0 = n0, mr1 = n1;
        if ((warp & 3) == 0 && t == 0) alpha[hb + g] = a0, alpha[hb + g + 8] = a1;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float ex = expf(c[e] - (e < 2 ? n0 : n1));
            l[e] = l[e] * (e < 2 ? a0 : a1) + ex;
            ps[(size_t)(hb + g + 8 * (e >> 1)) * ldp + rw + 2 * t + (e & 1)] = __float2bfloat16_rn(ex);
        }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            const float s0 = alpha[16 * mt + g], s1 = alpha[16 * mt + g + 8];
#pragma unroll
            for (int j = 0; j < 8; j++) acc[mt][j][0] *= s0, acc[mt][j][1] *= s0, acc[mt][j][2] *= s1, acc[mt][j][3] *= s1;
        }
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const __nv_bfloat16 *vs = C ? ring + (size_t)kk * ldq : ring + (size_t)((2 * s + kk / 16) % kSRing) * 16 * ldq;
            uint32_t af[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) s_frag_a(af[mt], ps, ldp, 16 * mt, kk, g, t);
            if (T) {
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    if (j >= nt) break;
                    uint32_t b[4];  // b0, b1 of j, then of j + 1
                    const int q = lane >> 3;
                    s_ldsm_t4(b, vs + (size_t)((q & 1) * 8 + (lane & 7)) * ldq + dw + 8 * (j + (q >> 1)));
#pragma unroll
                    for (int mt = 0; mt < 2; mt++) s_mma(acc[mt][j], af[mt], b[0], b[1]);
#pragma unroll
                    for (int mt = 0; mt < 2; mt++) s_mma(acc[mt][j + 1], af[mt], b[2], b[3]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    if (j >= nt) break;
                    const int dim = dw + 8 * j + g;
                    const uint32_t b0 = s_pair(vs + (size_t)(2 * t) * ldq + dim, vs + (size_t)(2 * t + 1) * ldq + dim);
                    const uint32_t b1 = s_pair(vs + (size_t)(2 * t + 8) * ldq + dim, vs + (size_t)(2 * t + 9) * ldq + dim);
#pragma unroll
                    for (int mt = 0; mt < 2; mt++) s_mma(acc[mt][j], af[mt], b0, b1);
                }
            }
            if (!C && E && kk == 0) {  // E: stage 2 s's slot free once every warp is past QK and the first half of PV
                if (!NS) __syncthreads();
                s_issue(ring, rp, 2 * s + 3, nch, d, ldq);
            }
        }
        if (C) {
            if (!E) {
                c_issue(raw, rd, 2 * s + 3, nch, rec);
                c_issue(raw, rd, 2 * s + 4, nch, rec);
            }
        } else {
            __syncthreads();  // the stages, ps, alpha and red read: the next step's copies go over the stages
            if (!E) s_issue(ring, rp, 2 * s + 3, nch, d, ldq);
            s_issue(ring, rp, 2 * s + 4, nch, d, ldq);
        }
    }
    s_wait<0>();
    if (C) __syncthreads();  // (ch is in eb's room: the last step's PV read it)
#pragma unroll
    for (int e = 0; e < 4; e++) ch[(hb + g + 8 * (e >> 1)) * CHS + rw + 2 * t + (e & 1)] = l[e];
    if ((warp & 3) == 0 && t == 0) red[hb + g] = mr0, red[hb + g + 8] = mr1;
    __syncthreads();
    if (threadIdx.x < kSH) {
        const int h = threadIdx.x;
        float v = 0.f;
        for (int i = 0; i < 32; i++) v += ch[h * CHS + i];
        sum[h] = v + expf(sink[h0 + h] - red[h]);
    }
    __syncthreads();
    if (Y) {
        uint16_t *o16 = (uint16_t *)out + (size_t)blockIdx.y * ostride + (size_t)h0 * d;
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j >= nt) break;
#pragma unroll
                for (int e = 0; e < 4; e += 2) {
                    const int h = 16 * mt + g + 8 * (e >> 1), dim = dw + 8 * j + 2 * t;
                    const uint32_t lo = __float_as_uint(bf16r(acc[mt][j][e] / sum[h])) >> 16, hi = __float_as_uint(bf16r(acc[mt][j][e + 1] / sum[h])) >> 16;
                    *(uint32_t *)(o16 + (size_t)h * d + dim) = lo | (hi << 16);
                }
            }
    } else {
        float *o32 = (float *)out + (size_t)blockIdx.y * ostride + (size_t)h0 * d;
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j >= nt) break;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int h = 16 * mt + g + 8 * (e >> 1), dim = dw + 8 * j + 2 * t + (e & 1);
                    o32[(size_t)h * d + dim] = bf16r(acc[mt][j][e] / sum[h]);
                }
            }
    }
}

// kernels_pfmx8.cu mx8_rope_lane and mx8_rq_enc, as they are there, with x read as BF16 (x16: the attention's output in BF16).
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
__global__ void k_ka_rqr(const uint16_t *x16, const float *cs, int width, int rope, int hw, uint8_t *codes, uint8_t *scales) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    if (i >= hw) return;  // whole warps: hw % 32 == 0
    const size_t at = (size_t)blockIdx.y * hw + i;
    const float v = mx8_rope_lane(__uint_as_float((uint32_t)x16[at] << 16), i % width, width, rope, cs + (size_t)blockIdx.y * rope);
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

// ops/act_quant.cu k_act_quant_fp8 on x [rows][hd] in place, and the rows' records rec [rows][hd + hd / 32] (the E4M3 code of each value,
// then the UE8M0 byte of each block of 32: the exponent of its scale, a power of two). One warp a block of 32, as there.
__global__ void k_ka_rec8(float *x, uint8_t *rec, int hd, int n_blocks) {
    pdl_wait();
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    float v = x[b * 32 + lane];
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    const __nv_fp8_e4m3 q8(fminf(fmaxf(v / s, -448.f), 448.f));
    x[b * 32 + lane] = bf16r((float)q8 * s);
    const int row = b * 32 / hd, col = b * 32 % hd + lane;
    uint8_t *r = rec + (size_t)row * (hd + hd / 32);
    r[col] = q8.__x;
    if (lane == 0) r[hd + col / 32] = (uint8_t)(__float_as_uint(s) >> 23);
}
// k_act_quant_fp4 (block 16, E4M3 scales) on x [rows][hd] in place, and the records rec [rows][hd / 2 + hd / 16]: the E2M1 codes (two a
// byte, the even value in the low nibble), then each block of 16's E4M3 scale.
__global__ void k_ka_rec4(float *x, uint8_t *rec, int hd, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < n ? x[i] : 0.f;
    float a = fabsf(v);
    for (int o = 16 / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    a = fmaxf(a, 6.f * exp2f(-9.f));
    const __nv_fp8_e4m3 s8(a / 6.f);
    const float s = (float)s8;
    const float f = fp4_round(fminf(fmaxf(v / s, -6.f), 6.f));
    const float af = fabsf(f);
    const uint32_t ub = __float_as_uint(af);
    uint32_t c = af == 0.f ? 0u : af == .5f ? 1u : 2u + 2u * (((ub >> 23) & 0xffu) - 127u) + ((ub >> 22) & 1u);
    c |= signbit(f) ? 8u : 0u;
    const uint32_t other = __shfl_xor_sync(0xffffffffu, c, 1);
    if (i < n) {
        x[i] = bf16r(f * s);
        const int row = i / hd, col = i % hd;
        uint8_t *r = rec + (size_t)row * (hd / 2 + hd / 16);
        if (!(col & 1)) r[col / 2] = (uint8_t)(c | (other << 4));
        if (!(col & 15)) r[hd / 2 + col / 16] = s8.__x;
    }
}

template <int F>
int run(void *out, const SRows &rows, const uint16_t *q16, const float *cs, int rope, const float *sink, float scale, const SRec &rec, int heads,
        int d, int nq, cudaStream_t st) {
    const size_t smem = lay(F, d).total;
    static size_t granted = 48 * 1024;
    if (smem > granted) {
        if (cudaFuncSetAttribute(k_ka_attn<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        granted = smem;
    }
    if (nq <= 0) return 1;
    const size_t qd = (size_t)heads * d;
    void *o = (F & kFY) ? (void *)((uint16_t *)out + rows.z0 * qd) : (void *)((float *)out + rows.z0 * qd);
    k_ka_attn<F><<<dim3(heads / kSH, nq), 256, smem, st>>>(o, qd, rows, q16, qd, cs, rope, sink, scale, rec);
    return 1;
}

}  // namespace ka
}  // namespace

extern "C" {

// stbl_pf_w16_attn with flags (file head: 1 K, 2 Y, 4 C (with K), 8 T, 16 E; 32 the bench's control) -- out FP32, or with Y BF16 [nq][heads][d];
// C reads the rows from rwin / rkvs / rkv2 (the records of win / kvs / kv2, which it then does not read). 0 (nothing queued): a shape or a
// flag set it does not take, or no grant of its shared memory. nq 0: whether it takes them (and the grant made), nothing queued.
int stbl_pf_attn2(void *out, int flags, const void *q16, const float *cs, int rope, const void *win, int w, const void *kv2, const void *kvs,
                  const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d,
                  float scale, const void *rwin, const void *rkvs, const void *rkv2, cudaStream_t st) {
    using namespace ka;
    if (flags & kFC) flags |= kFK;
    if (heads % kSH || d % 64 || d > 512 || n_idx_max <= 0 || n_idx_max > kSMax || rope < 0 || rope > d || rope % 2) return 0;
    if ((flags & kFK) && (ktop > kPk || pstride % 4 || ((uintptr_t)picks & 15) || ((uintptr_t)q16 & 15))) return 0;
    if ((flags & kFC) && (d != 512 || !rkvs || ((uintptr_t)rwin & 15) || ((uintptr_t)rkvs & 15) || ((uintptr_t)rkv2 & 15))) return 0;
    if ((flags & kFT) && (d / 64) % 2) return 0;
    const SRows rows{(const __nv_bfloat16 *)win, (const __nv_bfloat16 *)kv2, (const __nv_bfloat16 *)kvs, picks, w, first, z0, ktop, ratio, pstride, d};
    const SRec rec{(const uint8_t *)rwin, (const uint8_t *)rkvs, (const uint8_t *)rkv2};
    const uint16_t *q = (const uint16_t *)q16;
#define KA_CASE(F) \
    case F: return run<F>(out, rows, q, cs, rope, sink, scale, rec, heads, d, nq, st);
    switch (flags) {
        KA_CASE(0) KA_CASE(1) KA_CASE(2) KA_CASE(3) KA_CASE(11) KA_CASE(19) KA_CASE(27) KA_CASE(7) KA_CASE(15) KA_CASE(23) KA_CASE(31)
        KA_CASE(51) KA_CASE(55)
    }
#undef KA_CASE
    return 0;
}

// stbl_pf_rq_codes on the attention's output stored as BF16 (x16 [n][heads * width]): the same codes and scale bytes. 0: as there.
int stbl_pf_rq_codes16(const void *x16, const float *cs, int n, int heads, int width, int rope, uint8_t *xc, uint8_t *xs, cudaStream_t st) {
    const int hw = heads * width;
    if (n <= 0 || width % 32 || rope % 2 || rope > width || hw % 32 || ((uintptr_t)xc & 15)) return 0;
    launch(ka::k_ka_rqr, dim3((unsigned)GRID(hw, 256), (unsigned)n), 256, 0, st, (const uint16_t *)x16, cs, width, rope, hw, xc, xs);
    return 1;
}

// stbl_act_quant_fp8 of x [rows][hd] (in place, the same values) that also writes the rows' records rec [rows][hd + hd / 32]. 0: hd not a
// multiple of 32.
int stbl_pf_kv_rec8(float *x, void *rec, int rows, int hd, cudaStream_t st) {
    if (hd <= 0 || hd % 32 || rows <= 0) return 0;
    const int nb = rows * hd / 32;
    launch(ka::k_ka_rec8, GRID(nb, 8), 256, 0, st, x, (uint8_t *)rec, hd, nb);
    return 1;
}
// stbl_act_quant_fp4(x, rows * hd, 16, 1) (in place, the same values) that also writes the records rec [rows][hd / 2 + hd / 16]. 0: hd not
// a multiple of 32.
int stbl_pf_kv_rec4(float *x, void *rec, int rows, int hd, cudaStream_t st) {
    if (hd <= 0 || hd % 32 || rows <= 0) return 0;
    launch(ka::k_ka_rec4, GRID(rows * hd, 256), 256, 0, st, x, (uint8_t *)rec, hd, rows * hd);
    return 1;
}

}  // extern "C"
