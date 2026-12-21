// STBL_PF_PARTS S (core/pf_fast.cu kPfpOnStaged): ops/pf_attn32.cu's o kernel with each block's rows staged once in shared memory for
// both products. There, the q . rows product reads every row from memory in each of the two warps that hold its heads (and once more in
// each of a query's two blocks), one MMA per pair of loads; here a block copies each row into shared memory once (cp.async, 16 bytes a
// copy) and both warps read it from there, the copies running in a ring of three stages of 16 rows: a step's two stages in use, the next
// step's first one landing.
// The bits of k_pf_attn32_on: its q . rows and exps . rows both read the stages (there the step's 32 rows were staged for the second
// product only), the rest as there (a row copied into shared memory holds the same BF16 values; an empty row is zeros).
// A compile unit of its own, linked last: nothing else calls this kernel, and the decode path never does.
#include "ops/common.cuh"

#include <stdio.h>

namespace {

constexpr int kSH = 32;            // heads a block
constexpr int kSSteps = 20;        // steps of 32 rows: rows a query at most
constexpr int kSMax = kSSteps * 32;
constexpr int kSRing = 3;          // stages of 16 rows in the ring

// The rows of query z0 + z, as ops/pf_attn32.cu's A32Rows gives them.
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
// Rows 16 t .. 16 t + 15 (rp; a null row: zeros) into ring stage t % kSRing ([16][ldq]), when t < nch; a group committed either way.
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
__device__ __forceinline__ void s_begin(__nv_bfloat16 *qs, const __nv_bfloat16 **rp, const float *q, const SRows &rows, int d, int ldq, int n) {
    for (int i = threadIdx.x; i < kSH * d / 2; i += blockDim.x) {
        const int h = 2 * i / d, k = 2 * i % d;
        const float2 v = *(const float2 *)(q + (size_t)h * d + k);
        *(uint32_t *)(qs + (size_t)h * ldq + k) = s_pack(v.x, v.y);
    }
    for (int i = threadIdx.x; i < kSMax; i += blockDim.x) rp[i] = i < n ? rows.row(i) : nullptr;
}
// One step's q . rows of this warp from the ring: heads hb .. hb + 15 (qs) times rows i0 .. i0 + 7 (i0 = 32 s + rw), the rows of stage
// (2 s + rw / 16) at (rw % 16) + g; over k in steps of 16 from 0, as ops/pf_attn32.cu's a32_qk.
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

// The room before the ring: q [32][ldq] and the step's exps [32][40].
__host__ __device__ inline size_t s_r1(int d) { return (size_t)kSH * (d + 8) * 2 + (size_t)kSH * 40 * 2; }
// The shared memory of a kernel for rows d: s_r1, the ring [3][16][ldq], the row pointers, maxima, scales, sums.
size_t s_smem(int d) {
    const size_t ldq = d + 8;
    return s_r1(d) + (size_t)kSRing * 16 * ldq * 2 + (size_t)kSMax * sizeof(void *) + (size_t)kSH * (4 + 1 + 32 + 1) * 4;
}

// grid (heads / 32, nq), 256 threads, s_smem(d) bytes; k_pf_attn32_on's online softmax over steps of 32 rows, both products from the ring.
__global__ void __launch_bounds__(256, 1) k_pf_attn32s_on(float *out, size_t ostride, SRows rows, const float *q, size_t qstride, const float *sink,
                                                          float scale) {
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
    q += (size_t)blockIdx.y * qstride + (size_t)h0 * d;
    out += (size_t)blockIdx.y * ostride + (size_t)h0 * d;
    s_begin(qs, rp, q, rows, d, ldq, n);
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

}  // namespace

extern "C" {

// STBL_PF_PARTS S: stbl_pf_attn32's o (ops/pf_attn32.cu, online 1) through the kernel above. 0 (nothing queued): a shape it does not take, or no
// grant of its shared memory (said once).
int stbl_pf_attn32s(float *out, const float *q, const void *win, int w, const void *kv2, const void *kvs, const int *picks, int pstride, int ktop,
                    int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    static bool said = false;
    const char *why = nullptr;
    if (heads % kSH || d % 64 || d > 512 || n_idx_max <= 0 || n_idx_max > kSMax) why = "a shape it does not take";
    const size_t smem = s_smem(d);
    static size_t granted = 48 * 1024;
    if (!why && smem > granted) {
        const cudaError_t e = cudaFuncSetAttribute(k_pf_attn32s_on, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) cudaGetLastError(), why = "no grant of its shared memory";
        else granted = smem;
    }
    if (why) {
        if (!said)
            fprintf(stderr, "stbl: STBL_PF_PARTS S: the attention of %d heads x %d, %d rows a query: %s (said once)\n", heads, d, n_idx_max, why);
        said = true;
        return 0;
    }
    if (nq <= 0) return 1;
    const SRows rows{(const __nv_bfloat16 *)win, (const __nv_bfloat16 *)kv2, (const __nv_bfloat16 *)kvs, picks, w, first, z0, ktop, ratio, pstride, d};
    const size_t qd = (size_t)heads * d;
    k_pf_attn32s_on<<<dim3(heads / kSH, nq), 256, smem, st>>>(out + z0 * qd, qd, rows, q + z0 * qd, qd, sink, scale);
    return 1;
}

}  // extern "C"
