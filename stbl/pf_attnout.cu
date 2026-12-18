// STBL_PF_PARTS O (core/pf_fast.cu kPfpAttnCodes; with o, S, n and h): pf_attn32s.cu's online attention (k_pf_attn32s_on: both products
// from rows staged once a block) whose end writes wo_a's input codes instead of the output: each block's 32 heads x d outputs, the values
// k_pf_attn32s_on writes (bf16r(acc / sum)), go through shared memory into the inverse RoPE, the FP8 quantization and the codes of
// models/deepseek_v41/kernels_pfmx8.cu mx8_rq_enc (the same expressions, one warp a block of 32 values of a head), so the codes and scale
// bytes are those of h's pass over the output, and the output is not written (nor read back).
// The steps up to the end are k_pf_attn32s_on's (copied: that kernel stays as it is).
// A compile unit of its own, linked last: nothing else calls this kernel, and the decode path never does.
#include "ops/common.cuh"

#include <stdio.h>

namespace {

constexpr int kOH = 32;            // heads a block
constexpr int kOMax = 20 * 32;     // rows a query at most
constexpr int kORing = 3;          // stages of 16 rows in the ring

// The rows of query z0 + z, as pf_attn32s.cu's SRows gives them.
struct ORows {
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

__device__ __forceinline__ uint32_t o_pack(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const uint32_t *)&v;
}
__device__ __forceinline__ uint32_t o_pair(const __nv_bfloat16 *lo, const __nv_bfloat16 *hi) {
    return (uint32_t)*(const uint16_t *)lo | (uint32_t)*(const uint16_t *)hi << 16;
}
__device__ __forceinline__ void o_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void o_frag_a(uint32_t (&a)[4], const __nv_bfloat16 *s, int ld, int m0, int k0, int g, int t) {
    const __nv_bfloat16 *p = s + (size_t)(m0 + g) * ld + k0 + 2 * t;
    a[0] = *(const uint32_t *)p;
    a[1] = *(const uint32_t *)(p + 8 * ld);
    a[2] = *(const uint32_t *)(p + 8);
    a[3] = *(const uint32_t *)(p + 8 * ld + 8);
}
__device__ __forceinline__ void o_cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    if (src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
        return;
    }
#endif
    for (int i = 0; i < 4; i++) ((uint32_t *)dst)[i] = src ? ((const uint32_t *)src)[i] : 0u;
}
__device__ __forceinline__ void o_commit() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void o_wait() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void o_issue(__nv_bfloat16 *ring, const __nv_bfloat16 *const *rp, int t, int nch, int d, int ldq) {
    if (t < nch) {
        __nv_bfloat16 *dst = ring + (size_t)(t % kORing) * 16 * ldq;
        const int segs = d / 8;
        for (int i = threadIdx.x; i < 16 * segs; i += blockDim.x) {
            const int r = i / segs, sg = i % segs;
            const __nv_bfloat16 *src = rp[16 * t + r];
            o_cp16(dst + (size_t)r * ldq + sg * 8, src ? src + sg * 8 : nullptr);
        }
    }
    o_commit();
}
__device__ __forceinline__ void o_begin(__nv_bfloat16 *qs, const __nv_bfloat16 **rp, const float *q, const ORows &rows, int d, int ldq, int n) {
    for (int i = threadIdx.x; i < kOH * d / 2; i += blockDim.x) {
        const int h = 2 * i / d, k = 2 * i % d;
        const float2 v = *(const float2 *)(q + (size_t)h * d + k);
        *(uint32_t *)(qs + (size_t)h * ldq + k) = o_pack(v.x, v.y);
    }
    for (int i = threadIdx.x; i < kOMax; i += blockDim.x) rp[i] = i < n ? rows.row(i) : nullptr;
}
__device__ __forceinline__ void o_qk(float (&c)[4], const __nv_bfloat16 *qs, int ldq, const __nv_bfloat16 *ring, int s, int rw, int hb, int d, int g,
                                     int t) {
    c[0] = c[1] = c[2] = c[3] = 0.f;
    const __nv_bfloat16 *r = ring + ((size_t)((2 * s + (rw >> 4)) % kORing) * 16 + (rw & 15) + g) * ldq;
    for (int k0 = 0; k0 < d; k0 += 16) {
        const uint32_t b0 = *(const uint32_t *)(r + k0 + 2 * t), b1 = *(const uint32_t *)(r + k0 + 2 * t + 8);
        uint32_t a[4];
        o_frag_a(a, qs, ldq, hb, k0, g, t);
        o_mma(c, a, b0, b1);
    }
}

// mx8_rq_enc's inverse RoPE of the lane's value at column dim of a head row (models/deepseek_v41/kernels_pfmx8.cu mx8_rope_lane).
__device__ __forceinline__ float o_rope_lane(float v, int dim, int width, int rope, const float *cs) {
    const float o = __shfl_xor_sync(0xffffffffu, v, 1);
    if (dim < width - rope) return v;
    const int p = (dim - (width - rope)) / 2;
    const float c = cs[2 * p], s = -cs[2 * p + 1];
    if (dim & 1) {
        const float a = o, b = v;
        return bf16r(fmaf(a, s, __fmul_rn(b, c)));
    }
    const float a = v, b = o;
    return bf16r(fmaf(a, c, -__fmul_rn(b, s)));
}
// mx8_rq_enc's quantization and codes of the lane's value v (the inverse RoPE applied): the code; *sb the block's byte.
__device__ __forceinline__ uint32_t o_code(float v, uint32_t *sbp) {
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
    *sbp = sb;
    return code;
}

// The room: q [32][ldq] and the step's exps [32][40], the ring [3][16][ldq], the row pointers, maxima, scales, sums (pf_attn32s.cu s_smem
// with online); at the end the outputs [32][d] FP32 over q, the exps and the ring.
__host__ __device__ inline size_t o_r1(int d) { return (size_t)kOH * (d + 8) * 2 + (size_t)kOH * 40 * 2; }
size_t o_smem(int d) {
    const size_t ldq = d + 8;
    return o_r1(d) + (size_t)kORing * 16 * ldq * 2 + (size_t)kOMax * sizeof(void *) + (size_t)kOH * (4 + 1 + 32 + 1) * 4;
}

// grid (heads / 32, nq), 256 threads, o_smem(d) bytes. k_pf_attn32s_on's steps; then query blockIdx.y's codes into xc [.][ldx] and scale
// bytes into xs [.][ldx / 32] at its row blockIdx.y, the block's heads' columns; cs: the query's (cos, sin) pairs (rope of them a position).
__global__ void __launch_bounds__(256, 1) k_pf_attn_codes(uint8_t *xc, uint8_t *xs, size_t ldx, ORows rows, const float *q, size_t qstride,
                                                          const float *sink, float scale, const float *cs, int rope) {
    extern __shared__ __align__(16) unsigned char o_sm[];
    pdl_wait();
    const int d = rows.d, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, h0 = blockIdx.x * kOH;
    rows.at(blockIdx.y);
    const int n = rows.count(), ldq = d + 8, ldp = 32 + 8, steps = (n + 31) / 32, nch = 2 * steps;
    const size_t r1 = o_r1(d);
    __nv_bfloat16 *qs = (__nv_bfloat16 *)o_sm;           // q [32][ldq]
    __nv_bfloat16 *ps = qs + (size_t)kOH * ldq;           // the step's exps [32][ldp] (within r1)
    __nv_bfloat16 *ring = (__nv_bfloat16 *)(o_sm + r1);  // the ring
    const __nv_bfloat16 **rp = (const __nv_bfloat16 **)(o_sm + r1 + (size_t)kORing * 16 * ldq * 2);
    float *red = (float *)(rp + kOMax), *alpha = red + kOH * 4, *ch = alpha + kOH, *sum = ch + kOH * 32;
    float *ot = (float *)o_sm;  // the outputs [32][d] at the end (over q, the exps and the ring)
    q += (size_t)blockIdx.y * qstride + (size_t)h0 * d;
    o_begin(qs, rp, q, rows, d, ldq, n);
    __syncthreads();
    o_issue(ring, rp, 0, nch, d, ldq);
    o_issue(ring, rp, 1, nch, d, ldq);
    o_issue(ring, rp, 2, nch, d, ldq);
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
        o_wait<1>();  // stages 2 s, 2 s + 1 in
        __syncthreads();
        float c[4];
        o_qk(c, qs, ldq, ring, s, rw, hb, d, g, t);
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
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            const float s0 = alpha[16 * mt + g], s1 = alpha[16 * mt + g + 8];
#pragma unroll
            for (int j = 0; j < 8; j++) acc[mt][j][0] *= s0, acc[mt][j][1] *= s0, acc[mt][j][2] *= s1, acc[mt][j][3] *= s1;
        }
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const __nv_bfloat16 *vs = ring + (size_t)((2 * s + kk / 16) % kORing) * 16 * ldq;
            uint32_t af[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) o_frag_a(af[mt], ps, ldp, 16 * mt, kk, g, t);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j >= nt) break;
                const int dim = dw + 8 * j + g;
                const uint32_t b0 = o_pair(vs + (size_t)(2 * t) * ldq + dim, vs + (size_t)(2 * t + 1) * ldq + dim);
                const uint32_t b1 = o_pair(vs + (size_t)(2 * t + 8) * ldq + dim, vs + (size_t)(2 * t + 9) * ldq + dim);
#pragma unroll
                for (int mt = 0; mt < 2; mt++) o_mma(acc[mt][j], af[mt], b0, b1);
            }
        }
        __syncthreads();  // the stages, ps, alpha and red read: the next step's copies go over the stages
        o_issue(ring, rp, 2 * s + 3, nch, d, ldq);
        o_issue(ring, rp, 2 * s + 4, nch, d, ldq);
    }
    o_wait<0>();
#pragma unroll
    for (int e = 0; e < 4; e++) ch[(hb + g + 8 * (e >> 1)) * 32 + rw + 2 * t + (e & 1)] = l[e];
    if ((warp & 3) == 0 && t == 0) red[hb + g] = mr0, red[hb + g + 8] = mr1;
    __syncthreads();
    if (threadIdx.x < kOH) {
        const int h = threadIdx.x;
        float v = 0.f;
        for (int i = 0; i < 32; i++) v += ch[h * 32 + i];
        sum[h] = v + expf(sink[h0 + h] - red[h]);
    }
    __syncthreads();  // (and every step's reads of q, the exps and the ring are over: the outputs go over them)
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nt) break;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h = 16 * mt + g + 8 * (e >> 1), dim = dw + 8 * j + 2 * t + (e & 1);
                ot[(size_t)h * d + dim] = bf16r(acc[mt][j][e] / sum[h]);
            }
        }
    __syncthreads();
    // mx8_rq_enc on the block's rows: warp w the blocks of 32 values u = w, w + 8, ... (head u / (d / 32), columns 32 (u % (d / 32)) + lane)
    const int nb = d / 32;
    const size_t row = (size_t)blockIdx.y * ldx + (size_t)h0 * d;
    for (int u = warp; u < kOH * nb; u += 8) {
        const int h = u / nb, dim = (u % nb) * 32 + lane;
        const float v = o_rope_lane(ot[(size_t)h * d + dim], dim, d, rope, cs + (size_t)blockIdx.y * rope);
        uint32_t sb;
        const uint32_t code = o_code(v, &sb);
        const size_t at = row + (size_t)h * d + dim;
        xc[at] = (uint8_t)code;
        if (lane == 0) xs[at / 32] = (uint8_t)sb;
    }
}

}  // namespace

extern "C" {

// STBL_PF_PARTS O: stbl_pf_attn32s(1, ...) whose output goes straight into the codes and scale bytes stbl_pf_rq_codes would take of it
// (inverse RoPE with cs [nq][rope] the queries' (cos, sin) pairs from query z0: cs + z * rope for query z0 + z) into xc [nq][heads * d] and
// xs [nq][heads * d / 32], row z for query z0 + z; the output itself is not written. 0 (nothing queued): a shape it does not take, or no grant
// of its shared memory (said once).
int stbl_pf_attn_codes(uint8_t *xc, uint8_t *xs, const float *q, const void *win, int w, const void *kv2, const void *kvs, const int *picks,
                       int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d, float scale,
                       const float *cs, int rope, cudaStream_t st) {
    static bool said = false;
    const char *why = nullptr;
    if (heads % kOH || d % 64 || d > 512 || n_idx_max <= 0 || n_idx_max > kOMax || rope < 2 || rope > d || rope % 2)
        why = "a shape it does not take";
    const size_t smem = o_smem(d);
    if (!why && (size_t)kOH * d * 4 > o_r1(d) + (size_t)kORing * 16 * (d + 8) * 2) why = "a shape it does not take";
    static size_t granted = 48 * 1024;
    if (!why && smem > granted) {
        if (cudaFuncSetAttribute(k_pf_attn_codes, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) cudaGetLastError(), why = "no grant of its shared memory";
        else granted = smem;
    }
    if (why) {
        if (!said)
            fprintf(stderr, "stbl: STBL_PF_PARTS O: the attention of %d heads x %d, %d rows a query, rope %d: %s (said once)\n", heads, d, n_idx_max, rope, why);
        said = true;
        return 0;
    }
    if (nq <= 0) return 1;
    const ORows rows{(const __nv_bfloat16 *)win, (const __nv_bfloat16 *)kv2, (const __nv_bfloat16 *)kvs, picks, w, first, z0, ktop, ratio, pstride, d};
    const size_t qd = (size_t)heads * d;
    k_pf_attn_codes<<<dim3(heads / kOH, nq), 256, smem, st>>>(xc, xs, qd, rows, q + z0 * qd, qd, sink, scale, cs, rope);
    return 1;
}

}  // extern "C"
