// STBL_PF_PARTS D (core/pf_fast.cu, with W; default off): the readers of the FP8 linears whose outputs kernels_pfmx8w.cu writes in BF16. Each
// output is rounded to BF16 where it is written (round_out), so the BF16 rows hold the values the FP32 rows held, and each reader here is its
// FP32 reader with the load widened from BF16: the same values into the same expressions, every output bit the same.
// k_w16_enc: mx8_enc's expressions (kernels_pfmx8.cu), an FP32 input into E4M3 codes and UE8M0 bytes for a GEMM with BF16 output.
// k_w16_rq: mx8_rq_enc's with no RoPE (a linear's input quantized straight into its codes, STBL_PF_PARTS Q) on BF16 rows.
// k_w16_swiglu: ops/swiglu.cu's k_swiglu (one segment, weight 1) on BF16 gate and up rows.
// k_w16_swiglu_rq (STBL_PF_PARTS E): k_w16_swiglu, then mx8_rq_enc with no RoPE on its value, in one pass; the values themselves not written.
// k_w16_attn: pf_attn32s.cu's k_pf_attn32s_on with q read as BF16 before its RoPE, the RoPE (ops/rope.cu's k_rope, inverse 0: the
// expressions of kernels_pfmx8.cu's mx8_rope_lane) applied as q goes into shared memory; k_rope rounds its outputs to BF16 and the
// kernel's q in shared memory is BF16, so it holds the same values.
// A compile unit (arch_a.mk), linked after everything else; nothing else calls its kernels, and the decode path never does.
#include "ops/common.cuh"

#include <stdio.h>

namespace {
namespace w16 {

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float bf16_at(const uint16_t *p, size_t i) { return __uint_as_float((uint32_t)p[i] << 16); }

// mx8_enc's expressions: one warp a block of 32 values of x into E4M3 codes and a UE8M0 byte.
__global__ void k_w16_enc(const float *x, uint8_t *codes, uint8_t *scales, int nblocks) {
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

// mx8_rq_enc with rope 0 on x16 [n][hw] BF16: grid (hw / 256 rounded up, positions), 256 threads.
__global__ void k_w16_rq(const uint16_t *x16, int hw, uint8_t *codes, uint8_t *scales) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    if (i >= hw) return;  // whole warps: hw % 32 == 0
    const size_t at = (size_t)blockIdx.y * hw + i;
    const float v = bf16_at(x16, at);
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

// k_swiglu with one segment and weight 1 on BF16 gate and up rows.
__global__ void k_w16_swiglu(float *out, const uint16_t *g, const uint16_t *u, float weight, float limit, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = bf16_at(g, i), uv = bf16_at(u, i);
    if (limit > 0) { uv = fminf(fmaxf(uv, -limit), limit); gv = fminf(gv, limit); }
    out[i] = bf16r(gv / (1.f + expf(-gv)) * uv * weight);
}

// k_w16_swiglu's value v (its FP32 output) into the codes and scale bytes k_w16_rq's expressions give it: grid (hw / 256 rounded up, positions),
// 256 threads, g and u [n][hw].
__global__ void k_w16_swiglu_rq(const uint16_t *g, const uint16_t *u, float weight, float limit, int hw, uint8_t *codes, uint8_t *scales) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    if (i >= hw) return;  // whole warps: hw % 32 == 0
    const size_t at = (size_t)blockIdx.y * hw + i;
    float gv = bf16_at(g, at), uv = bf16_at(u, at);
    if (limit > 0) { uv = fminf(fmaxf(uv, -limit), limit); gv = fminf(gv, limit); }
    const float v = bf16r(gv / (1.f + expf(-gv)) * uv * weight);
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

// pf_attn32s.cu's pieces, as they are there.
constexpr int kSH = 32;            // heads a block
constexpr int kSSteps = 20;        // steps of 32 rows: rows a query at most
constexpr int kSMax = kSSteps * 32;
constexpr int kSRing = 3;          // stages of 16 rows in the ring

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
// s_begin with q16 (BF16, before its RoPE) and its row's (cos, sin) pairs cs: the last `rope` dims of each head rotated as k_rope does.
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
__device__ __forceinline__ void s_qk(float (&c)[4], const __nv_bfloat16 *qs, int ldq, const __nv_bfloat16 *ring, int s, int rw, int hb, int d, int g,
                                     int t) {
    c[0] = c[1] = c[2] = c[3] = 0.f;
    const __nv_bfloat16 *r = ring + ((size_t)((2 * s + (rw >> 4)) % kSRing) * 16 + (rw & 15) + g) * ldq;
    for (int k0 = 0; k0 < d; k0 += 16) {
        const uint32_t b0 = *(const uint32_t *)(r + k0 + 2 * t), b1 = *(const uint32_t *)(r + k0 + 2 * t + 8);
        uint32_t a[4];
        s_frag_a(a, qs, ldq, hb, k0, g, t);
        s_mma(c, a, b0, b1);
    }
}
__host__ __device__ inline size_t s_r1(int d) {
    const size_t ldq = d + 8, q = (size_t)kSH * ldq * 2;
    return q + (size_t)kSH * 40 * 2;
}
size_t s_smem(int d) {
    const size_t ldq = d + 8;
    return s_r1(d) + (size_t)kSRing * 16 * ldq * 2 + (size_t)kSMax * sizeof(void *) + (size_t)kSH * (4 + 1 + 32 + 1) * 4;
}

// k_pf_attn32s_on with q16 / cs (query blockIdx.y at q16 + blockIdx.y * qstride, cs + blockIdx.y * rope) in place of q.
__global__ void __launch_bounds__(256, 1) k_w16_attn(float *out, size_t ostride, SRows rows, const uint16_t *q16, size_t qstride, const float *cs,
                                                     int rope, const float *sink, float scale) {
    extern __shared__ __align__(16) unsigned char s_sm[];
    pdl_wait();
    const int d = rows.d, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, h0 = blockIdx.x * kSH;
    rows.at(blockIdx.y);
    const int n = rows.count(), ldq = d + 8, ldp = 32 + 8, steps = (n + 31) / 32, nch = 2 * steps;
    const size_t r1 = s_r1(d);
    __nv_bfloat16 *qs = (__nv_bfloat16 *)s_sm;           // q [32][ldq]
    __nv_bfloat16 *ps = qs + (size_t)kSH * ldq;           // the step's exps [32][ldp] (within r1)
    __nv_bfloat16 *ring = (__nv_bfloat16 *)(s_sm + r1);  // the ring
    const __nv_bfloat16 **rp = (const __nv_bfloat16 **)(s_sm + r1 + (size_t)kSRing * 16 * ldq * 2);
    float *red = (float *)(rp + kSMax), *alpha = red + kSH * 4, *ch = alpha + kSH, *sum = ch + kSH * 32;
    q16 += (size_t)blockIdx.y * qstride + (size_t)h0 * d;
    cs += (size_t)blockIdx.y * rope;
    out += (size_t)blockIdx.y * ostride + (size_t)h0 * d;
    s_begin16(qs, rp, q16, cs, rope, rows, d, ldq, n);
    __syncthreads();
    s_issue(ring, rp, 0, nch, d, ldq);
    s_issue(ring, rp, 1, nch, d, ldq);
    s_issue(ring, rp, 2, nch, d, ldq);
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
        float c[4];
        s_qk(c, qs, ldq, ring, s, rw, hb, d, g, t);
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
            const __nv_bfloat16 *vs = ring + (size_t)((2 * s + kk / 16) % kSRing) * 16 * ldq;
            uint32_t af[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) s_frag_a(af[mt], ps, ldp, 16 * mt, kk, g, t);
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
        __syncthreads();  // the stages, ps, alpha and red read: the next step's copies go over the stages
        s_issue(ring, rp, 2 * s + 3, nch, d, ldq);
        s_issue(ring, rp, 2 * s + 4, nch, d, ldq);
    }
    s_wait<0>();
#pragma unroll
    for (int e = 0; e < 4; e++) ch[(hb + g + 8 * (e >> 1)) * 32 + rw + 2 * t + (e & 1)] = l[e];
    if ((warp & 3) == 0 && t == 0) red[hb + g] = mr0, red[hb + g + 8] = mr1;
    __syncthreads();
    if (threadIdx.x < kSH) {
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

}  // namespace w16
}  // namespace

extern "C" {

// x [nblocks * 32] (FP8-quantized values) into codes and scale bytes as mx8_enc writes them. 1 queued.
int stbl_pf_w16_enc(const float *x, uint8_t *xc, uint8_t *xs, int nblocks, cudaStream_t st) {
    launch(w16::k_w16_enc, GRID(nblocks, 8), 256, 0, st, x, xc, xs, nblocks);
    return 1;
}

// x16 [n][k] BF16 into codes xc [n][k] and scale bytes xs [n][k / 32] as stbl_pf_rq_codes (rope 0) writes them from the same values in FP32.
// 0 (nothing queued): k not a multiple of 32.
int stbl_pf_w16_rq(const void *x16, int n, int k, uint8_t *xc, uint8_t *xs, cudaStream_t st) {
    if (k <= 0 || k % 32 || n <= 0) return 0;
    launch(w16::k_w16_rq, dim3((unsigned)GRID(k, 256), (unsigned)n), 256, 0, st, (const uint16_t *)x16, k, xc, xs);
    return 1;
}

// stbl_swiglu (weight 1) on BF16 gate and up rows: out [n] FP32.
void stbl_pf_w16_swiglu(float *out, const void *g16, const void *u16, float limit, int n, cudaStream_t st) {
    launch(w16::k_w16_swiglu, dim3(GRID(n, 256), 1), 256, 0, st, out, (const uint16_t *)g16, (const uint16_t *)u16, 1.f, limit, n);
}

// stbl_pf_w16_swiglu's values of g16 and u16 [n][k] BF16 as the codes xc [n][k] and scale bytes xs [n][k / 32] of stbl_pf_rq_codes (rope 0).
// 0 (nothing queued): k not a multiple of 32.
int stbl_pf_w16_swiglu_rq(const void *g16, const void *u16, float limit, int n, int k, uint8_t *xc, uint8_t *xs, cudaStream_t st) {
    if (k <= 0 || k % 32 || n <= 0) return 0;
    launch(w16::k_w16_swiglu_rq, dim3((unsigned)GRID(k, 256), (unsigned)n), 256, 0, st, (const uint16_t *)g16, (const uint16_t *)u16, 1.f, limit, k, xc, xs);
    return 1;
}

// stbl_pf_attn32s(1, ...) with q16 [nq][heads * d] BF16 before its RoPE (row z at q16 + z * heads * d; cs: row z's (cos, sin) pairs at
// cs + z * rope, rope the dims rotated) in place of q. 0 (nothing queued): a shape it does not take, or no grant of its shared memory (said
// once). nq 0: whether it takes the shape (and the grant made), nothing queued.
int stbl_pf_w16_attn(float *out, const void *q16, const float *cs, int rope, const void *win, int w, const void *kv2, const void *kvs,
                     const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d,
                     float scale, cudaStream_t st) {
    static bool said = false;
    const char *why = nullptr;
    if (heads % w16::kSH || d % 64 || d > 512 || n_idx_max <= 0 || n_idx_max > w16::kSMax || rope < 0 || rope > d || rope % 2) why = "a shape it does not take";
    const size_t smem = w16::s_smem(d);
    static size_t granted = 48 * 1024;
    if (!why && smem > granted) {
        if (cudaFuncSetAttribute(w16::k_w16_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess)
            cudaGetLastError(), why = "no grant of its shared memory";
        else granted = smem;
    }
    if (why) {
        if (!said)
            fprintf(stderr, "stbl: STBL_PF_PARTS D: the attention of %d heads x %d, %d rows a query, on BF16 q: %s (said once)\n", heads, d, n_idx_max, why);
        said = true;
        return 0;
    }
    if (nq <= 0) return 1;
    const w16::SRows rows{(const __nv_bfloat16 *)win, (const __nv_bfloat16 *)kv2, (const __nv_bfloat16 *)kvs, picks, w, first, z0, ktop, ratio, pstride, d};
    const size_t qd = (size_t)heads * d;
    w16::k_w16_attn<<<dim3(heads / w16::kSH, nq), 256, smem, st>>>(out + z0 * qd, qd, rows, (const uint16_t *)q16, qd, cs, rope, sink, scale);
    return 1;
}

}  // extern "C"
