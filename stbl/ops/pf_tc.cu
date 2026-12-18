// STBL_PF_FAST=4 (core/pf_fast.cu pff_tc): the layer-wise prefill's parts that leave the decode path's arithmetic for the tensor
// cores. A compile unit of its own: nothing else calls these kernels, and the decode path never does.
//
// stbl_pf_tc_attn: DeepSeek-V4.1's sparse attention of a sub-chunk (the rows of stbl_pf_sparse_attn, ops/prefill_attn.cu: a query's
// window rows, then its picks) with BF16 MMAs (mma.sync m16n8k16, FP32 accumulation). One block a query and 64 heads:
//   1. q (BF16 values: the RoPE writes bf16r) into shared memory as BF16;
//   2. scores = q . row on the tensor cores, times scale, into sc (-inf for an empty pick); the rows are BF16 values too (FP8 / FP4
//      quantized by the model's rule, whose scales are powers of two), so each product is the exact kernels' and only the order of
//      the additions differs;
//   3. per head: the maximum, the exps (as BF16 in shared memory, the exact kernels' bf16r(exp)), their sum with the sink's;
//   4. out = (exps . rows) / sum on the tensor cores, rounded to BF16 as the exact kernels round.
// Not bit for bit the exact kernels (the order of the additions of each dot product); the same products and roundings otherwise.
#include "ops/common.cuh"

namespace {

constexpr int kTcHeads = 64;  // heads a block (4 MMA row tiles)
constexpr int kTcDimMax = 512;

// The rows of query z0 + z, as ops/prefill_attn.cu's AttnPf gives them.
struct TcRows {
    const float *win, *kv2, *kvs;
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
    __device__ const float *slot(int s) const {
        const int p = pos - (pos - s) % w;
        return p >= first ? kvs + (size_t)(p - first) * d : win + (size_t)s * d;
    }
    __device__ const float *row(int t) const {
        if (t < nwin) return slot(t);
        const int r = pk[t - nwin];
        return r < 0 ? nullptr : r < w ? slot(r) : kv2 + (size_t)(r - w) * d;
    }
};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const uint32_t *)&v;
}

// D += A B, m16n8k16, BF16 operands, FP32 accumulation (fragments: lane g = lane / 4, t = lane % 4; a0 rows g, k 2t..2t+1, a1 row
// g + 8, a2 / a3 the same at k + 8; b0 k 2t..2t+1 column g, b1 at k + 8; c0 / c1 row g columns 2t, 2t + 1, c2 / c3 row g + 8).
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The A fragment of rows m0.. of a BF16 matrix in shared memory (ld elements a row), k0.. .
__device__ __forceinline__ void frag_a(uint32_t (&a)[4], const __nv_bfloat16 *s, int ld, int m0, int k0, int g, int t) {
    const __nv_bfloat16 *p = s + (size_t)(m0 + g) * ld + k0 + 2 * t;
    a[0] = *(const uint32_t *)p;
    a[1] = *(const uint32_t *)(p + 8 * ld);
    a[2] = *(const uint32_t *)(p + 8);
    a[3] = *(const uint32_t *)(p + 8 * ld + 8);
}

// grid (heads / 64, nq), 256 threads; dynamic shared memory tc_attn_smem(d, npad). d % 64 == 0, d <= 512.
__global__ void __launch_bounds__(256, 1) k_pf_tc_attn(float *out, size_t ostride, TcRows rows, const float *q, size_t qstride,
                                                       const float *sink, float scale, float *sc_all, size_t sc_stride) {
    extern __shared__ __align__(16) unsigned char tc_sm[];
    pdl_wait();
    const int d = rows.d, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, h0 = blockIdx.x * kTcHeads;
    rows.at(blockIdx.y);
    const int n = rows.count(), npad = (n + 15) & ~15;
    const int ldq = d + 8, ldp = npad + 8;
    __nv_bfloat16 *qs = (__nv_bfloat16 *)tc_sm;  // [64][ldq], then the exps [64][ldp]
    float *sum = (float *)(tc_sm + (size_t)kTcHeads * (ldq > ldp ? ldq : ldp) * 2);  // [64] the sums
    const float **rp = (const float **)(sum + 2 * kTcHeads);  // [npad] the rows (nullptr: empty or padding)
    float *sc = sc_all + (size_t)blockIdx.y * sc_stride + (size_t)h0 * n;  // this block's heads [64][n] (heads x n of the query's)
    q += (size_t)blockIdx.y * qstride + (size_t)h0 * d;
    out += (size_t)blockIdx.y * ostride + (size_t)h0 * d;
    for (int i = threadIdx.x; i < kTcHeads * d / 2; i += blockDim.x) {
        const int h = 2 * i / d, k = 2 * i % d;
        const float2 v = *(const float2 *)(q + (size_t)h * d + k);
        *(uint32_t *)(qs + (size_t)h * ldq + k) = pack_bf16(v.x, v.y);
    }
    for (int i = threadIdx.x; i < npad; i += blockDim.x) rp[i] = i < n ? rows.row(i) : nullptr;
    __syncthreads();
    // 2. scores: warp w takes the 8-row tiles w, w + 8, ..; lane's B fragments from row n0 + g
    for (int n0 = warp * 8; n0 < npad; n0 += 64) {
        const float *r = rp[n0 + g];
        float c[4][4] = {};
        for (int k0 = 0; k0 < d; k0 += 16) {
            uint32_t b0 = 0, b1 = 0;
            if (r) {
                const float2 x0 = *(const float2 *)(r + k0 + 2 * t), x1 = *(const float2 *)(r + k0 + 2 * t + 8);
                b0 = pack_bf16(x0.x, x0.y), b1 = pack_bf16(x1.x, x1.y);
            }
#pragma unroll
            for (int mt = 0; mt < 4; mt++) {
                uint32_t a[4];
                frag_a(a, qs, ldq, 16 * mt, k0, g, t);
                mma16816(c[mt], a, b0, b1);
            }
        }
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h = 16 * mt + g + 8 * (e >> 1), col = n0 + 2 * t + (e & 1);
                if (col < n) sc[(size_t)h * n + col] = rp[col] ? c[mt][e] * scale : -INFINITY;
            }
    }
    __syncthreads();
    // 3. per head (warp w: heads w, w + 8, ..): the maximum, BF16 exps into shared memory (over q, no longer read), the sum with the sink's
    __nv_bfloat16 *ps = qs;
    for (int h = warp; h < kTcHeads; h += 8) {
        const float *s = sc + (size_t)h * n;
        float m = -1e30f;
        for (int i = lane; i < n; i += 32) m = fmaxf(m, s[i]);
        m = warp_max(m);
        float a = 0.f;
        for (int i = lane; i < npad; i += 32) {
            const float e = i < n ? expf(s[i] - m) : 0.f;
            a += e;
            ps[(size_t)h * ldp + i] = __float2bfloat16_rn(e);
        }
        a = warp_sum(a);
        if (lane == 0) sum[h] = a + expf(sink[h0 + h] - m);
    }
    __syncthreads();
    // 4. out = exps . rows: warp w takes dims w * d / 8 .. (d / 8 of them, d / 64 tiles of 8), all 64 heads
    const int nt = d / 64, dw = warp * (d / 8);
    float acc[4][kTcDimMax / 64][4];
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int j = 0; j < kTcDimMax / 64; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[mt][j][e] = 0.f;
    for (int k0 = 0; k0 < npad; k0 += 16) {
        uint32_t a[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; mt++) frag_a(a[mt], ps, ldp, 16 * mt, k0, g, t);
        const float *r0 = rp[k0 + 2 * t], *r1 = rp[k0 + 2 * t + 1], *r2 = rp[k0 + 2 * t + 8], *r3 = rp[k0 + 2 * t + 9];
#pragma unroll
        for (int j = 0; j < kTcDimMax / 64; j++) {
            if (j >= nt) break;
            const int dim = dw + 8 * j + g;
            const uint32_t b0 = pack_bf16(r0 ? r0[dim] : 0.f, r1 ? r1[dim] : 0.f), b1 = pack_bf16(r2 ? r2[dim] : 0.f, r3 ? r3[dim] : 0.f);
#pragma unroll
            for (int mt = 0; mt < 4; mt++) mma16816(acc[mt][j], a[mt], b0, b1);
        }
    }
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int j = 0; j < kTcDimMax / 64; j++) {
            if (j >= nt) break;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h = 16 * mt + g + 8 * (e >> 1), dim = dw + 8 * j + 2 * t + (e & 1);
                out[(size_t)h * d + dim] = bf16r(acc[mt][j][e] / sum[h]);
            }
        }
}

size_t tc_attn_smem(int d, int npad) {
    const size_t ld = (size_t)(d + 8 > npad + 8 ? d + 8 : npad + 8);
    return (size_t)kTcHeads * ld * 2 + (size_t)2 * kTcHeads * 4 + (size_t)npad * sizeof(void *);  // (the pointers 8-byte aligned: ld even)
}

// ---- STBL_PF_PARTS k, core/pf_fast.cu pff_part: k_pf_tc_attn with its rows read from BF16 copies (TcRowsB: TcRows's rows, in BF16
// arrays holding the same values). Every value is k_pf_tc_attn's (the same products, MMAs, roundings and order); k_pf_tc_attn itself
// stays as it is.
struct TcRowsB {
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

// q . row's B fragment pair (k0 + 2t, k0 + 2t + 1): as k_pf_tc_attn packs it (FP32 rows), or the two BF16 values as they are.
__device__ __forceinline__ uint32_t tc_b2(const float *r, int k) {
    const float2 x = *(const float2 *)(r + k);
    return pack_bf16(x.x, x.y);
}
__device__ __forceinline__ uint32_t tc_b2(const __nv_bfloat16 *r, int k) { return *(const uint32_t *)(r + k); }
// PV's B fragment of two rows (lo, hi) at dim; a null row gives 0.
__device__ __forceinline__ uint32_t tc_v2(const __nv_bfloat16 *lo, const __nv_bfloat16 *hi, int dim) {
    const uint32_t a = lo ? *(const uint16_t *)(lo + dim) : 0u, b = hi ? *(const uint16_t *)(hi + dim) : 0u;
    return a | b << 16;
}
// k_pf_tc_attn's steps with Rows (TcRowsB: rows of R).
template <class Rows, class R>
__global__ void __launch_bounds__(256, 1) k_pf_tc_attn_v(float *out, size_t ostride, Rows rows, const float *q, size_t qstride,
                                                         const float *sink, float scale, float *sc_all, size_t sc_stride) {
    extern __shared__ __align__(16) unsigned char tc_sm[];
    pdl_wait();
    const int d = rows.d, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, h0 = blockIdx.x * kTcHeads;
    rows.at(blockIdx.y);
    const int n = rows.count(), npad = (n + 15) & ~15;
    const int ldq = d + 8, ldp = npad + 8;
    __nv_bfloat16 *qs = (__nv_bfloat16 *)tc_sm;
    float *sum = (float *)(tc_sm + (size_t)kTcHeads * (ldq > ldp ? ldq : ldp) * 2);
    const R **rp = (const R **)(sum + 2 * kTcHeads);
    float *sc = sc_all + (size_t)blockIdx.y * sc_stride + (size_t)h0 * n;
    q += (size_t)blockIdx.y * qstride + (size_t)h0 * d;
    out += (size_t)blockIdx.y * ostride + (size_t)h0 * d;
    for (int i = threadIdx.x; i < kTcHeads * d / 2; i += blockDim.x) {
        const int h = 2 * i / d, k = 2 * i % d;
        const float2 v = *(const float2 *)(q + (size_t)h * d + k);
        *(uint32_t *)(qs + (size_t)h * ldq + k) = pack_bf16(v.x, v.y);
    }
    for (int i = threadIdx.x; i < npad; i += blockDim.x) rp[i] = i < n ? rows.row(i) : nullptr;
    __syncthreads();
    for (int n0 = warp * 8; n0 < npad; n0 += 64) {
        const R *r = rp[n0 + g];
        float c[4][4] = {};
        for (int k0 = 0; k0 < d; k0 += 16) {
            uint32_t b0 = 0, b1 = 0;
            if (r) b0 = tc_b2(r, k0 + 2 * t), b1 = tc_b2(r, k0 + 2 * t + 8);
#pragma unroll
            for (int mt = 0; mt < 4; mt++) {
                uint32_t a[4];
                frag_a(a, qs, ldq, 16 * mt, k0, g, t);
                mma16816(c[mt], a, b0, b1);
            }
        }
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h = 16 * mt + g + 8 * (e >> 1), col = n0 + 2 * t + (e & 1);
                if (col < n) sc[(size_t)h * n + col] = rp[col] ? c[mt][e] * scale : -INFINITY;
            }
    }
    __syncthreads();
    __nv_bfloat16 *ps = qs;
    for (int h = warp; h < kTcHeads; h += 8) {
        const float *s = sc + (size_t)h * n;
        float m = -1e30f;
        for (int i = lane; i < n; i += 32) m = fmaxf(m, s[i]);
        m = warp_max(m);
        float a = 0.f;
        for (int i = lane; i < npad; i += 32) {
            const float e = i < n ? expf(s[i] - m) : 0.f;
            a += e;
            ps[(size_t)h * ldp + i] = __float2bfloat16_rn(e);
        }
        a = warp_sum(a);
        if (lane == 0) sum[h] = a + expf(sink[h0 + h] - m);
    }
    __syncthreads();
    const int nt = d / 64, dw = warp * (d / 8);
    float acc[4][kTcDimMax / 64][4];
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int j = 0; j < kTcDimMax / 64; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[mt][j][e] = 0.f;
    for (int k0 = 0; k0 < npad; k0 += 16) {
        uint32_t a[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; mt++) frag_a(a[mt], ps, ldp, 16 * mt, k0, g, t);
        const R *r0 = rp[k0 + 2 * t], *r1 = rp[k0 + 2 * t + 1], *r2 = rp[k0 + 2 * t + 8], *r3 = rp[k0 + 2 * t + 9];
#pragma unroll
        for (int j = 0; j < kTcDimMax / 64; j++) {
            if (j >= nt) break;
            const int dim = dw + 8 * j + g;
            const uint32_t b0 = tc_v2(r0, r1, dim), b1 = tc_v2(r2, r3, dim);
#pragma unroll
            for (int mt = 0; mt < 4; mt++) mma16816(acc[mt][j], a[mt], b0, b1);
        }
    }
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int j = 0; j < kTcDimMax / 64; j++) {
            if (j >= nt) break;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h = 16 * mt + g + 8 * (e >> 1), dim = dw + 8 * j + 2 * t + (e & 1);
                out[(size_t)h * d + dim] = bf16r(acc[mt][j][e] / sum[h]);
            }
        }
}

// One instance's launch, as stbl_pf_tc_attn's (its own grant of dynamic shared memory).
template <class Rows, class R>
int tc_attn_v_launch(float *out, const Rows &rows, const float *q, const float *sink, int heads, int d, int nq, int z0, int n_idx_max, float scale,
                     float *sc, cudaStream_t st) {
    const int npad = (n_idx_max + 15) & ~15;
    const size_t smem = tc_attn_smem(d, npad);
    static size_t granted = 48 * 1024;
    static int opt_in = -1;
    if (opt_in < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&opt_in, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) cudaGetLastError(), opt_in = 0;
    }
    if (smem > (size_t)opt_in) return 0;
    if (smem > granted) {
        if (cudaFuncSetAttribute(k_pf_tc_attn_v<Rows, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        granted = smem;
    }
    const size_t qd = (size_t)heads * d;
    k_pf_tc_attn_v<Rows, R><<<dim3(heads / kTcHeads, nq), 256, smem, st>>>(out + z0 * qd, qd, rows, q + z0 * qd, qd, sink, scale, sc,
                                                                       stbl_pf_attn_scores_per_query());
    return 1;
}

// ---- STBL_PF_FAST=6 / STBL_PF_PARTS i: the indexer's scores (models/deepseek_v41/kernels_prefill.cu k_pf_index_score and
// k_pf_index_score_list) with each head's q . key on BF16 MMAs (q and the keys hold BF16 values, FP4 quantized), the rest as there:
// each head's dot rounded to BF16, its ReLU times the head's weight rounded to BF16, added over the heads in order, the sum rounded to
// BF16. A block: 64 keys of one query (8 warps of 8 keys, all heads); heads % 16 == 0, heads <= 64, d == 128.
// The keys a query reads with STBL_IDX_CAND (kernels_prefill.cu's cand_len).
__device__ inline int tc_cand_len(bool cand, const int *bl, int cnt, int n, int block) {
    if (!cand) return n;
    return cnt ? (cnt - 1) * block + min(block, n - bl[cnt - 1] * block) : 0;
}
template <bool LIST>
__global__ void __launch_bounds__(256) k_pf_index_tc(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n,
                                                     const int *m, const int *blist, const int *bcnt, int block, int blocks, int heads) {
    constexpr int d = 128, ldq = d + 8;
    __shared__ __align__(16) __nv_bfloat16 qs[64 * ldq];
    __shared__ float cs[8][64][9];  // a warp's dots [head][key]
    pdl_wait();
    const int y = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, nm = heads / 16;
    const int *bl = LIST ? blist + (size_t)y * blocks : nullptr;
    const bool cand = LIST && m[y] > 0;
    const int nk = LIST ? tc_cand_len(cand, bl, bcnt[y], n[y], block) : n[y];
    if ((int)blockIdx.x * 64 >= nk) return;
    for (int i = threadIdx.x; i < heads * d / 2; i += blockDim.x) {
        const int h = 2 * i / d, kk = 2 * i % d;
        const float2 v = *(const float2 *)(q + (size_t)y * heads * d + (size_t)h * d + kk);
        *(uint32_t *)(qs + h * ldq + kk) = pack_bf16(v.x, v.y);
    }
    __syncthreads();
    const int t0 = blockIdx.x * 64 + warp * 8, ki = t0 + g;
    const float *r = nullptr;
    if (ki < nk) r = k + (cand ? (size_t)bl[ki / block] * block + ki % block : (size_t)ki) * d;
    float c[4][4] = {};
    for (int k0 = 0; k0 < d; k0 += 16) {
        uint32_t b0 = 0, b1 = 0;
        if (r) b0 = tc_b2(r, k0 + 2 * t), b1 = tc_b2(r, k0 + 2 * t + 8);
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
            if (mt >= nm) break;
            uint32_t a[4];
            frag_a(a, qs, ldq, 16 * mt, k0, g, t);
            mma16816(c[mt], a, b0, b1);
        }
    }
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
        if (mt >= nm) break;
#pragma unroll
        for (int e = 0; e < 4; e++) cs[warp][16 * mt + g + 8 * (e >> 1)][2 * t + (e & 1)] = c[mt][e];
    }
    __syncwarp();
    if (lane < 8 && t0 + lane < nk) {
        float acc = 0.f;
        for (int h = 0; h < heads; h++) {
            const float s = bf16r(cs[warp][h][lane]);
            acc += bf16r(fmaxf(s, 0.f) * w[(size_t)y * heads + h]);
        }
        score[(size_t)y * lds + t0 + lane] = bf16r(acc);
    }
}

}  // namespace

extern "C" {

// Returns 0 (nothing queued) for a shape it does not take: heads % 64, d % 64, d > 512, or more rows a query than the shared memory
// holds; the caller then runs stbl_pf_sparse_attn. Arguments as stbl_pf_sparse_attn's (sc: nq * stbl_pf_attn_scores_per_query()).
int stbl_pf_tc_attn(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs, const int *picks, int pstride,
                    int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d, float scale, float *sc,
                    cudaStream_t st) {
    if (heads % kTcHeads || d % 64 || d > kTcDimMax || n_idx_max <= 0 || (size_t)heads * n_idx_max > stbl_pf_attn_scores_per_query())
        return 0;
    const int npad = (n_idx_max + 15) & ~15;
    const size_t smem = tc_attn_smem(d, npad);
    static size_t granted = 48 * 1024;
    static int opt_in = -1;
    if (opt_in < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&opt_in, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) cudaGetLastError(), opt_in = 0;
    }
    if (smem > (size_t)opt_in) return 0;
    if (smem > granted) {
        if (cudaFuncSetAttribute(k_pf_tc_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        granted = smem;
    }
    const TcRows rows{win, kv2, kvs, picks, w, first, z0, ktop, ratio, pstride, d};
    const size_t qd = (size_t)heads * d;
    k_pf_tc_attn<<<dim3(heads / kTcHeads, nq), 256, smem, st>>>(out + z0 * qd, qd, rows, q + z0 * qd, qd, sink, scale, sc,
                                                               stbl_pf_attn_scores_per_query());
    return 1;
}

// stbl_pf_tc_attn with win, kv2, kvs BF16 copies of its rows (the same layout); 0 (nothing queued) for a shape it does not take, as there.
int stbl_pf_tc_attn16(float *out, const float *q, const void *win, int w, const void *kv2, const void *kvs, const int *picks, int pstride, int ktop,
                      int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d, float scale, float *sc, cudaStream_t st) {
    if (heads % kTcHeads || d % 64 || d > kTcDimMax || n_idx_max <= 0 || (size_t)heads * n_idx_max > stbl_pf_attn_scores_per_query())
        return 0;
    const TcRowsB rows{(const __nv_bfloat16 *)win, (const __nv_bfloat16 *)kv2, (const __nv_bfloat16 *)kvs, picks, w, first, z0, ktop, ratio, pstride, d};
    return tc_attn_v_launch<TcRowsB, __nv_bfloat16>(out, rows, q, sink, heads, d, nq, z0, n_idx_max, scale, sc, st);
}

// The indexer's scores on BF16 MMAs (k_pf_index_tc): stbl_pf_index_score's arguments, and stbl_pf_index_cand's list scores (m, blist,
// bcnt from k_pf_cand_list; max_l the longest list). 0 (nothing queued): heads not a multiple of 16 up to 64.
int stbl_pf_index_tc_ok(int heads) { return heads > 0 && heads % 16 == 0 && heads <= 64; }
int stbl_pf_index_score_tc(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, int max_n, int heads, int nq,
                           cudaStream_t st) {
    if (!stbl_pf_index_tc_ok(heads)) return 0;
    if (max_n > 0) k_pf_index_tc<false><<<dim3((max_n + 63) / 64, nq), 256, 0, st>>>(score, lds, q, k, w, n, nullptr, nullptr, nullptr, 1, 0, heads);
    return 1;
}
void stbl_pf_index_score_list_tc(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, const int *m,
                                 const int *blist, const int *bcnt, int block, int blocks, int heads, int max_l, int nq, cudaStream_t st) {
    if (max_l > 0)
        k_pf_index_tc<true><<<dim3((max_l + 63) / 64, nq), 256, 0, st>>>(score, lds, q, k, w, n, m, blist, bcnt, block, blocks, heads);
}

}  // extern "C"
