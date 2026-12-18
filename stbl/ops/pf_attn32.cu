// STBL_PF_PARTS c and o (core/pf_fast.cu pff_part): DeepSeek-V4.1's sparse attention of a sub-chunk (ops/pf_tc.cu's rows: a query's
// window rows, then its picks) on BF16 MMAs (mma.sync m16n8k16, FP32 accumulation), 32 heads a block, the rows read from their BF16
// copies (STBL_PF_PARTS k, models/deepseek_v41/prefill_dense.cu ds_kv16).
//
// c: the bits of ops/pf_tc.cu's k_pf_tc_attn (k), its scores kept in registers instead of a round trip through memory, and the
//    rows of the exps . rows product staged in shared memory 16 at a time (cp.async, two stages) instead of read one value at a time.
//    Warp w takes heads 16 (w / 4) .. + 15 and, of every 32 rows, rows 8 (w % 4) .. + 7, so a thread holds, step after step, the
//    scores of the same two heads at the same two places mod 32: the terms of k_pf_tc_attn's sums in the same order -- each score's
//    q . row over k in steps of 16 from 0, the maximum (no order), each head's 32 sums of exps (lane L: rows L, L + 32, .. below the
//    rows rounded up to 16) added by warp_sum's tree (pairs 16 apart, then 8, 4, 2, 1; x + y = y + x), the sink's exp after, and
//    exps . rows over the rows in steps of 16 from 0, divided by the sum and rounded to BF16.
// o: an online softmax over steps of 32 rows (not k_pf_tc_attn's bits): each head's running maximum, the exps of the step against
//    it (FP32 into the sum, BF16 into the product, as k_pf_tc_attn rounds them), the sum and the output scaled by
//    exp(old maximum - new maximum) as it grows; the sink's exp at the end. One pass over the rows; the scores never leave the block.
// A compile unit of its own: nothing else calls these kernels, and the decode path never does.
#include "ops/common.cuh"

#include <stdio.h>

namespace {

constexpr int kA32H = 32;      // heads a block
constexpr int kA32Steps = 20;  // steps of 32 rows: rows a query at most
constexpr int kA32Max = kA32Steps * 32;
constexpr int kA32V = 16;      // c: rows a stage of the exps . rows product

// The rows of query z0 + z, as ops/pf_tc.cu's TcRowsB gives them.
struct A32Rows {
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
};

__device__ __forceinline__ uint32_t a32_pack(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const uint32_t *)&v;
}
// Two BF16 values (lo, hi) into a fragment register.
__device__ __forceinline__ uint32_t a32_pair(const __nv_bfloat16 *lo, const __nv_bfloat16 *hi) {
    return (uint32_t)*(const uint16_t *)lo | (uint32_t)*(const uint16_t *)hi << 16;
}

// D += A B, m16n8k16, BF16 operands, FP32 accumulation (ops/pf_tc.cu's mma16816 and fragments).
__device__ __forceinline__ void a32_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void a32_frag_a(uint32_t (&a)[4], const __nv_bfloat16 *s, int ld, int m0, int k0, int g, int t) {
    const __nv_bfloat16 *p = s + (size_t)(m0 + g) * ld + k0 + 2 * t;
    a[0] = *(const uint32_t *)p;
    a[1] = *(const uint32_t *)(p + 8 * ld);
    a[2] = *(const uint32_t *)(p + 8);
    a[3] = *(const uint32_t *)(p + 8 * ld + 8);
}
// 16 bytes from global into shared memory (asynchronous on the GPU); a null source: zeros.
__device__ __forceinline__ void a32_cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    if (src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
        return;
    }
#endif
    for (int i = 0; i < 4; i++) ((uint32_t *)dst)[i] = src ? ((const uint32_t *)src)[i] : 0u;
}
__device__ __forceinline__ void a32_commit() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void a32_wait() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}

// Rows i0 .. i0 + nr - 1 of the query (rp; a null row: zeros) into shared memory dst [nr][ldq] (d values each), 16 bytes a copy.
__device__ __forceinline__ void a32_stage(__nv_bfloat16 *dst, const __nv_bfloat16 *const *rp, int i0, int nr, int d, int ldq) {
    const int segs = d / 8;
    for (int i = threadIdx.x; i < nr * segs; i += blockDim.x) {
        const int r = i / segs, sg = i % segs;
        const __nv_bfloat16 *src = rp[i0 + r];
        a32_cp16(dst + (size_t)r * ldq + sg * 8, src ? src + sg * 8 : nullptr);
    }
    a32_commit();
}

// The queries' q (BF16 values) into qs [kA32H][ldq] as BF16, and the row pointers rp [kA32Max] (null: empty, or past the query's).
__device__ __forceinline__ void a32_begin(__nv_bfloat16 *qs, const __nv_bfloat16 **rp, const float *q, const A32Rows &rows, int d, int ldq, int n) {
    for (int i = threadIdx.x; i < kA32H * d / 2; i += blockDim.x) {
        const int h = 2 * i / d, k = 2 * i % d;
        const float2 v = *(const float2 *)(q + (size_t)h * d + k);
        *(uint32_t *)(qs + (size_t)h * ldq + k) = a32_pack(v.x, v.y);
    }
    for (int i = threadIdx.x; i < kA32Max; i += blockDim.x) rp[i] = i < n ? rows.row(i) : nullptr;
}

// One step's q . rows of this warp: heads hb .. hb + 15 (from qs) times rows i0 .. i0 + 7 (rp, from their copies in memory).
__device__ __forceinline__ void a32_qk(float (&c)[4], const __nv_bfloat16 *qs, int ldq, const __nv_bfloat16 *const *rp, int i0, int hb, int d, int g, int t) {
    c[0] = c[1] = c[2] = c[3] = 0.f;
    const __nv_bfloat16 *r = rp[i0 + g];
    for (int k0 = 0; k0 < d; k0 += 16) {
        uint32_t b0 = 0, b1 = 0;
        if (r) b0 = *(const uint32_t *)(r + k0 + 2 * t), b1 = *(const uint32_t *)(r + k0 + 2 * t + 8);
        uint32_t a[4];
        a32_frag_a(a, qs, ldq, hb, k0, g, t);
        a32_mma(c, a, b0, b1);
    }
}

// The shared memory of either kernel for rows d (both lay out within it).
size_t a32_smem(int d) {
    const size_t ldq = d + 8, r1 = (size_t)kA32H * (ldq > kA32Max + 8 ? ldq : kA32Max + 8) * 2;
    return r1 + (size_t)32 * ldq * 2 + (size_t)kA32Max * sizeof(void *) + (size_t)kA32H * (4 + 1 + 32 + 1) * 4;
}

// grid (heads / 32, nq), 256 threads, a32_smem(d) bytes. d % 64 == 0, d <= 512, a query's rows <= kA32Max.
__global__ void __launch_bounds__(256, 1) k_pf_attn32(float *out, size_t ostride, A32Rows rows, const float *q, size_t qstride, const float *sink,
                                                      float scale) {
    extern __shared__ __align__(16) unsigned char a32_sm[];
    pdl_wait();
    const int d = rows.d, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, h0 = blockIdx.x * kA32H;
    rows.at(blockIdx.y);
    const int n = rows.count(), npad = (n + 15) & ~15, ldq = d + 8, ldp = npad + 8;
    const size_t r1 = (size_t)kA32H * (ldq > kA32Max + 8 ? ldq : kA32Max + 8) * 2;
    __nv_bfloat16 *qs = (__nv_bfloat16 *)a32_sm, *ps = qs;  // q [32][ldq], then the exps [32][ldp]
    __nv_bfloat16 *vs = (__nv_bfloat16 *)(a32_sm + r1);    // two stages [kA32V][ldq]
    const __nv_bfloat16 **rp = (const __nv_bfloat16 **)(a32_sm + r1 + (size_t)32 * ldq * 2);
    float *red = (float *)(rp + kA32Max), *ch = red + kA32H * 4, *sum = ch + kA32H * 32;  // [32][4] maxima, [32][32] sums, [32]
    q += (size_t)blockIdx.y * qstride + (size_t)h0 * d;
    out += (size_t)blockIdx.y * ostride + (size_t)h0 * d;
    a32_begin(qs, rp, q, rows, d, ldq, n);
    __syncthreads();
    // scores: warp w heads hb .. + 15, rows rw .. + 7 of each 32
    const int hb = (warp >> 2) * 16, rw = (warp & 3) * 8;
    float sc[kA32Steps][4];
    float m0 = -1e30f, m1 = -1e30f;  // heads hb + g, hb + g + 8
#pragma unroll
    for (int s = 0; s < kA32Steps; s++) {
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        if (s * 32 < npad) a32_qk(c, qs, ldq, rp, s * 32 + rw, hb, d, g, t);
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int col = s * 32 + rw + 2 * t + (e & 1);
            sc[s][e] = col < n && rp[col] ? c[e] * scale : -INFINITY;
            if (col < n) {
                if (e < 2) m0 = fmaxf(m0, sc[s][e]);
                else m1 = fmaxf(m1, sc[s][e]);
            }
        }
    }
    for (int o = 1; o <= 2; o <<= 1) m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o)), m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    if (t == 0) red[(hb + g) * 4 + (warp & 3)] = m0, red[(hb + g + 8) * 4 + (warp & 3)] = m1;
    __syncthreads();  // (q is no longer read: the exps go over it)
    m0 = -1e30f, m1 = -1e30f;
    for (int j = 0; j < 4; j++) m0 = fmaxf(m0, red[(hb + g) * 4 + j]), m1 = fmaxf(m1, red[(hb + g + 8) * 4 + j]);
    // the exps: FP32 into the four sums this thread holds (heads hb + g, + 8; places rw + 2t, + 1), BF16 into ps
    float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < kA32Steps; s++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int col = s * 32 + rw + 2 * t + (e & 1), h = hb + g + 8 * (e >> 1);
            if (col < npad) {
                const float ex = col < n ? expf(sc[s][e] - (e < 2 ? m0 : m1)) : 0.f;
                a[e] += ex;
                ps[(size_t)h * ldp + col] = __float2bfloat16_rn(ex);
            }
        }
#pragma unroll
    for (int e = 0; e < 4; e++) ch[(hb + g + 8 * (e >> 1)) * 32 + rw + 2 * t + (e & 1)] = a[e];
    __syncthreads();
    if (threadIdx.x < kA32H) {  // head threadIdx.x: warp_sum's tree over the 32 sums, then the sink's exp
        const int h = threadIdx.x;
        const float *v = ch + h * 32;
        float b16[16], b8[8], b4[4], b2[2];
        for (int i = 0; i < 16; i++) b16[i] = v[i] + v[i + 16];
        for (int i = 0; i < 8; i++) b8[i] = b16[i] + b16[i + 8];
        for (int i = 0; i < 4; i++) b4[i] = b8[i] + b8[i + 4];
        for (int i = 0; i < 2; i++) b2[i] = b4[i] + b4[i + 2];
        float m = -1e30f;
        for (int j = 0; j < 4; j++) m = fmaxf(m, red[h * 4 + j]);
        sum[h] = (b2[0] + b2[1]) + expf(sink[h0 + h] - m);
    }
    // exps . rows: warp w dims w d / 8 .. (d / 64 tiles of 8), all 32 heads; the rows 16 at a time through shared memory
    const int nt = d / 64, dw = warp * (d / 8), nch = npad / 16;
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[mt][j][e] = 0.f;
    if (nch > 0) a32_stage(vs, rp, 0, kA32V, d, ldq);
    for (int cc = 0; cc < nch; cc++) {
        if (cc + 1 < nch) {
            a32_stage(vs + (size_t)((cc + 1) & 1) * kA32V * ldq, rp, (cc + 1) * kA32V, kA32V, d, ldq);
            a32_wait<1>();
        } else {
            a32_wait<0>();
        }
        __syncthreads();
        const __nv_bfloat16 *v = vs + (size_t)(cc & 1) * kA32V * ldq;
        uint32_t af[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++) a32_frag_a(af[mt], ps, ldp, 16 * mt, cc * 16, g, t);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nt) break;
            const int dim = dw + 8 * j + g;
            const uint32_t b0 = a32_pair(v + (size_t)(2 * t) * ldq + dim, v + (size_t)(2 * t + 1) * ldq + dim);
            const uint32_t b1 = a32_pair(v + (size_t)(2 * t + 8) * ldq + dim, v + (size_t)(2 * t + 9) * ldq + dim);
#pragma unroll
            for (int mt = 0; mt < 2; mt++) a32_mma(acc[mt][j], af[mt], b0, b1);
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nt) break;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h = 16 * mt + g + 8 * (e >> 1), dim = dw + 8 * j + 2 * t + (e & 1);
                out[(size_t)h * d + dim] = bf16r(acc[mt][j][e] / sum[h]);
            }
        }
}

// grid (heads / 32, nq), 256 threads, a32_smem(d) bytes; the online softmax (file head), steps of 32 rows.
__global__ void __launch_bounds__(256, 1) k_pf_attn32_on(float *out, size_t ostride, A32Rows rows, const float *q, size_t qstride,
                                                         const float *sink, float scale) {
    extern __shared__ __align__(16) unsigned char a32_sm[];
    pdl_wait();
    const int d = rows.d, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, h0 = blockIdx.x * kA32H;
    rows.at(blockIdx.y);
    const int n = rows.count(), ldq = d + 8, ldp = 32 + 8;
    const size_t r1 = (size_t)kA32H * (ldq > kA32Max + 8 ? ldq : kA32Max + 8) * 2;
    __nv_bfloat16 *qs = (__nv_bfloat16 *)a32_sm;              // q [32][ldq]
    __nv_bfloat16 *ps = qs + (size_t)kA32H * ldq;              // the step's exps [32][ldp] (within r1: ldq + ldp <= its row)
    __nv_bfloat16 *vs = (__nv_bfloat16 *)(a32_sm + r1);       // the step's rows [32][ldq]
    const __nv_bfloat16 **rp = (const __nv_bfloat16 **)(a32_sm + r1 + (size_t)32 * ldq * 2);
    float *red = (float *)(rp + kA32Max), *alpha = red + kA32H * 4, *ch = alpha + kA32H, *sum = ch + kA32H * 32;
    q += (size_t)blockIdx.y * qstride + (size_t)h0 * d;
    out += (size_t)blockIdx.y * ostride + (size_t)h0 * d;
    a32_begin(qs, rp, q, rows, d, ldq, n);
    __syncthreads();
    const int hb = (warp >> 2) * 16, rw = (warp & 3) * 8, nt = d / 64, dw = warp * (d / 8), steps = (n + 31) / 32;
    float mr0 = -1e30f, mr1 = -1e30f, l[4] = {0.f, 0.f, 0.f, 0.f};  // running maxima of heads hb + g, + 8; the sums this thread holds
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[mt][j][e] = 0.f;
    for (int s = 0; s < steps; s++) {
        a32_stage(vs, rp, s * 32, 32, d, ldq);  // (read by the product below; the step before is done with vs)
        float c[4];
        a32_qk(c, qs, ldq, rp, s * 32 + rw, hb, d, g, t);
        float x0 = -1e30f, x1 = -1e30f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int col = s * 32 + rw + 2 * t + (e & 1);
            c[e] = col < n && rp[col] ? c[e] * scale : -INFINITY;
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
        a32_wait<0>();
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            const float s0 = alpha[16 * mt + g], s1 = alpha[16 * mt + g + 8];
#pragma unroll
            for (int j = 0; j < 8; j++) acc[mt][j][0] *= s0, acc[mt][j][1] *= s0, acc[mt][j][2] *= s1, acc[mt][j][3] *= s1;
        }
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            uint32_t af[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) a32_frag_a(af[mt], ps, ldp, 16 * mt, kk, g, t);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j >= nt) break;
                const int dim = dw + 8 * j + g;
                const uint32_t b0 = a32_pair(vs + (size_t)(kk + 2 * t) * ldq + dim, vs + (size_t)(kk + 2 * t + 1) * ldq + dim);
                const uint32_t b1 = a32_pair(vs + (size_t)(kk + 2 * t + 8) * ldq + dim, vs + (size_t)(kk + 2 * t + 9) * ldq + dim);
#pragma unroll
                for (int mt = 0; mt < 2; mt++) a32_mma(acc[mt][j], af[mt], b0, b1);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int e = 0; e < 4; e++) ch[(hb + g + 8 * (e >> 1)) * 32 + rw + 2 * t + (e & 1)] = l[e];
    if ((warp & 3) == 0 && t == 0) red[hb + g] = mr0, red[hb + g + 8] = mr1;  // (the maxima, now final)
    __syncthreads();
    if (threadIdx.x < kA32H) {
        const int h = threadIdx.x;
        float v = 0.f;
        for (int i = 0; i < 32; i++) v += ch[h * 32 + i];
        sum[h] = v + expf(sink[h0 + h] - red[h]);
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nt) break;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h = 16 * mt + g + 8 * (e >> 1), dim = dw + 8 * j + 2 * t + (e & 1);
                out[(size_t)h * d + dim] = bf16r(acc[mt][j][e] / sum[h]);
            }
        }
}

}  // namespace

extern "C" {

// STBL_PF_PARTS c (online 0) / o (online 1): ops/pf_tc.cu stbl_pf_tc_attn16's arguments (win, kv2, kvs: the rows' BF16 copies), the
// scores not written. 0 (nothing queued): a shape it does not take -- heads not a multiple of 32, d not a multiple of 64 up to 512, a
// query of more than 640 rows -- or no grant of its shared memory (said once).
int stbl_pf_attn32(int online, float *out, const float *q, const void *win, int w, const void *kv2, const void *kvs, const int *picks, int pstride,
                   int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    static bool said[2] = {false, false};
    const char *why = nullptr;
    if (heads % kA32H || d % 64 || d > 512 || n_idx_max <= 0 || n_idx_max > kA32Max) why = "a shape it does not take";
    const size_t smem = a32_smem(d);
    static size_t granted[2] = {48 * 1024, 48 * 1024};
    if (!why && smem > granted[online != 0]) {
        const cudaError_t e = online ? cudaFuncSetAttribute(k_pf_attn32_on, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)
                                     : cudaFuncSetAttribute(k_pf_attn32, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) cudaGetLastError(), why = "no grant of its shared memory";
        else granted[online != 0] = smem;
    }
    if (why) {
        if (!said[online != 0])
            fprintf(stderr, "stbl: STBL_PF_PARTS %c: the attention of %d heads x %d, %d rows a query: %s (said once)\n", online ? 'o' : 'c', heads, d,
                    n_idx_max, why);
        said[online != 0] = true;
        return 0;
    }
    if (nq <= 0) return 1;
    const A32Rows rows{(const __nv_bfloat16 *)win, (const __nv_bfloat16 *)kv2, (const __nv_bfloat16 *)kvs, picks, w, first, z0, ktop, ratio, pstride, d};
    const size_t qd = (size_t)heads * d;
    if (online)
        k_pf_attn32_on<<<dim3(heads / kA32H, nq), 256, smem, st>>>(out + z0 * qd, qd, rows, q + z0 * qd, qd, sink, scale);
    else
        k_pf_attn32<<<dim3(heads / kA32H, nq), 256, smem, st>>>(out + z0 * qd, qd, rows, q + z0 * qd, qd, sink, scale);
    return 1;
}

}  // extern "C"
