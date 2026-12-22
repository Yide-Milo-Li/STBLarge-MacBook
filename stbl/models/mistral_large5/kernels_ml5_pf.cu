// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// NemoChonk-Nano's layer-wise prefill: the sparse MQA attention and the DSA indexer's scores laid out for many positions at a
// time (models/mistral_large5/kernels_ml5.cu has the decode path's forms). Every output is bit for bit what the decode path's
// kernel computes for that position: the same operations on the same values in the same order (each FMA chain, each butterfly,
// each block sum); only which thread does them and what is shared between outputs change. kernels_ml5.cu's entry points
// stbl_ml5_attn and stbl_ml5_idx_select_at take these kernels for passes of many positions. A compile unit.
#include "models/mistral_large5/kernels.h"
#include "ops/common.cuh"

namespace {

constexpr int kAH = 16, kAD = 256;  // attention heads, head dim (kernels_ml5.cu)
constexpr int kIH = 4, kID = 128, kIRow = 132;
constexpr int kTopMax = 2048;

// Block sum / max of 256 threads as kernels_ml5.cu's block_sum / block_max: the warp's butterfly, then the 8 warps' values in
// order from 0 (the max in any order: fmaxf of the same values).
__device__ __forceinline__ float block_sum256(float v, float *sh) {
    const int w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; i++) t += sh[i];
    return t;
}
__device__ __forceinline__ float block_max256(float v, float *sh) {
    const int w = threadIdx.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float t = sh[0];
    for (int i = 1; i < 8; i++) t = fmaxf(t, sh[i]);
    return t;
}

// warp_sum of HG values at once (a transposed butterfly). warp_sum(v[h]) adds, at the level of lane bit o (16, 8, .. 1), the value
// of lane l ^ o to lane l's: here, while a lane holds more than one head's values, the lanes with bit o set keep the upper half of
// the heads and the others the lower half, each adding its partner's value of a head it keeps (one shuffle for two heads); with
// one head left, the plain butterfly. Each head's additions are warp_sum's, pair for pair (a + b and b + a are the same float), so
// every lane ends with warp_sum's value of head lane >> (5 - log2 HG).
template <int HG>
__device__ __forceinline__ float warp_sum_t(float (&v)[HG]) {
    int cnt = HG;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        if (cnt > 1) {
            const bool up = threadIdx.x & o;
            const int half = cnt / 2;
#pragma unroll
            for (int c = 0; c < half; c++) {
                const float send = up ? v[c] : v[c + half], keep = up ? v[c + half] : v[c];
                v[c] = keep + __shfl_xor_sync(0xffffffffu, send, o);
            }
            cnt = half;
        } else {
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
        }
    }
    return v[0];
}
template <int HG>
struct Log2 {
    static constexpr int v = HG <= 1 ? 0 : 1 + Log2<HG / 2>::v;
};
template <>
struct Log2<1> {
    static constexpr int v = 0;
};

// Sparse MQA for HG heads of a position: grid (16 / HG, n), 256 threads. kernels_ml5.cu's k_attn for each head (block (head,
// position)): the logits a warp a key (lane l the FMA chain over dims 8l .. 8l + 7, the warp's butterfly, times 1/16), the
// softmax (the max; exp(l - max); thread t's sum over keys t, t + 256, .. in order, the block's sum), each probability e / sum,
// then thread t's FMA chain over the keys in order for dim t. Here each gathered key and value row is read once for the HG heads,
// the HG butterflies of a key share their shuffles (warp_sum_t), and each probability is divided once (k_attn: by every thread).
// Shared memory: the probabilities [2048][HG], the queries [HG][256], the selected rows [2048].
template <int HG>
__global__ void __launch_bounds__(256) k_attn_mh(float *out, const float *q, int ldq, const uint16_t *kv, const int *sel, const int *dv,
                                                 int topk) {
    pdl_wait();
    extern __shared__ __align__(16) float am_sm[];
    float *pr = am_sm, *qs = pr + kTopMax * HG;
    int *ss = (int *)(qs + HG * kAD);
    __shared__ float sh[32];
    const int h0 = blockIdx.x * HG, j = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int p = dv[0] + j, all = p + 1 <= topk, nk = all ? p + 1 : topk;
    const int *sj = sel + (size_t)j * topk;
#pragma unroll
    for (int h = 0; h < HG; h++) qs[h * kAD + t] = q[(size_t)j * ldq + (h0 + h) * kAD + t];
    for (int i = t; i < nk; i += 256) ss[i] = all ? i : sj[i];
    __syncthreads();
    constexpr int sh_ = 5 - Log2<HG>::v;
#pragma unroll 8  // (several rows' loads in flight)
    for (int i = w; i < nk; i += 8) {
        const uint4 kr = *(const uint4 *)(kv + (size_t)ss[i] * 2 * kAD + lane * 8);
        const uint32_t kw[4] = {kr.x, kr.y, kr.z, kr.w};
        float kf[8];
#pragma unroll
        for (int e = 0; e < 4; e++) kf[2 * e] = __uint_as_float(kw[e] << 16), kf[2 * e + 1] = __uint_as_float(kw[e] & 0xffff0000u);
        float v[HG];
#pragma unroll
        for (int h = 0; h < HG; h++) {
            const float4 a = *(const float4 *)(qs + h * kAD + lane * 8), b = *(const float4 *)(qs + h * kAD + lane * 8 + 4);
            float d = 0.f;
            d = __fmaf_rn(a.x, kf[0], d), d = __fmaf_rn(a.y, kf[1], d), d = __fmaf_rn(a.z, kf[2], d), d = __fmaf_rn(a.w, kf[3], d);
            d = __fmaf_rn(b.x, kf[4], d), d = __fmaf_rn(b.y, kf[5], d), d = __fmaf_rn(b.z, kf[6], d), d = __fmaf_rn(b.w, kf[7], d);
            v[h] = d;
        }
        const float d = warp_sum_t<HG>(v);
        if ((lane & ((1 << sh_) - 1)) == 0) pr[i * HG + (lane >> sh_)] = __fmul_rn(d, 0.0625f);
    }
    __syncthreads();
#pragma unroll 1
    for (int h = 0; h < HG; h++) {
        float mx = -INFINITY;
        for (int i = t; i < nk; i += 256) mx = fmaxf(mx, pr[i * HG + h]);
        mx = block_max256(mx, sh);
        float sum = 0.f;
        for (int i = t; i < nk; i += 256) {
            const float e = expf(__fsub_rn(pr[i * HG + h], mx));
            pr[i * HG + h] = e;
            sum += e;
        }
        sum = block_sum256(sum, sh);
        for (int i = t; i < nk; i += 256) pr[i * HG + h] = __fdiv_rn(pr[i * HG + h], sum);
    }
    __syncthreads();
    float acc[HG];
#pragma unroll
    for (int h = 0; h < HG; h++) acc[h] = 0.f;
    const uint16_t *vb = kv + kAD + t;
#pragma unroll 16
    for (int i = 0; i < nk; i++) {
        const float v = __uint_as_float((uint32_t)vb[(size_t)ss[i] * 2 * kAD] << 16);
#pragma unroll
        for (int h4 = 0; h4 < HG; h4 += 4) {
            const float4 pp = *(const float4 *)(pr + i * HG + h4);
            acc[h4] = __fmaf_rn(pp.x, v, acc[h4]);
            if (h4 + 1 < HG) acc[h4 + 1] = __fmaf_rn(pp.y, v, acc[h4 + 1]);
            if (h4 + 2 < HG) acc[h4 + 2] = __fmaf_rn(pp.z, v, acc[h4 + 2]);
            if (h4 + 3 < HG) acc[h4 + 3] = __fmaf_rn(pp.w, v, acc[h4 + 3]);
        }
    }
#pragma unroll
    for (int h = 0; h < HG; h++) out[(size_t)j * kAH * kAD + (h0 + h) * kAD + t] = bf16r(acc[h]);
}

// The index scores of a tile of kSK keys x kSQ positions: grid (key tiles, position tiles), 256 threads, each 4 keys x 4
// positions (keys kt + 16 a, positions kq + 16 b). kernels_ml5.cu's k_idx_score for each (position, key): per head h in order,
// d = the FMA chain q[i] k[i] over i = 0 .. 127 from 0, tot = tot + w_h max(d, 0) (from 0), the score k's scale times tot;
// written for keys up to the position, positions with more than topk keys. The key rows (codes and scale, 132 floats) are staged
// once a tile, coalesced, and each serves the tile's 64 positions; a head's query codes of the 64 positions likewise.
constexpr int kSK = 64, kSQ = 64, kSP = 132;  // keys, positions a tile; a staged row (floats)
__global__ void __launch_bounds__(256) k_idx_score_t(float *sc, const float *ik, const float *iqq, const float *wq, const int *dv, int j0,
                                                     int topk, int ctx, int n) {
    pdl_wait();
    extern __shared__ __align__(16) float is_sm[];
    float *ks = is_sm, *qsm = is_sm + kSK * kSP;
    const int s0 = blockIdx.x * kSK, q0 = blockIdx.y * kSQ, t = threadIdx.x, kt = t & 15, kq = t >> 4;
    const int pb = dv[0] + j0, qn = min(kSQ, n - q0), pmax = pb + q0 + qn - 1;
    if (pmax + 1 <= topk || s0 > pmax) return;
    for (int i = t; i < kSK * (kIRow / 4); i += 256) {
        const int r = i / (kIRow / 4), c = i % (kIRow / 4);
        *(float4 *)(ks + r * kSP + c * 4) = *(const float4 *)(ik + (size_t)min(s0 + r, ctx - 1) * kIRow + c * 4);
    }
    float tot[4][4];
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int b = 0; b < 4; b++) tot[a][b] = 0.f;
#pragma unroll 1
    for (int h = 0; h < kIH; h++) {
        __syncthreads();
        for (int i = t; i < kSQ * (kID / 4); i += 256) {
            const int r = i / (kID / 4), c = i % (kID / 4);
            *(float4 *)(qsm + r * kSP + c * 4) =
                r < qn ? *(const float4 *)(iqq + ((size_t)(q0 + r) * kIH + h) * kID + c * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
        float d[4][4];
#pragma unroll
        for (int a = 0; a < 4; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) d[a][b] = 0.f;
#pragma unroll 2
        for (int i = 0; i < kID; i += 4) {
            float4 kk[4], qq[4];
#pragma unroll
            for (int a = 0; a < 4; a++) kk[a] = *(const float4 *)(ks + (kt + 16 * a) * kSP + i);
#pragma unroll
            for (int b = 0; b < 4; b++) qq[b] = *(const float4 *)(qsm + (kq + 16 * b) * kSP + i);
#pragma unroll
            for (int a = 0; a < 4; a++)
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    float x = d[a][b];
                    x = __fmaf_rn(qq[b].x, kk[a].x, x), x = __fmaf_rn(qq[b].y, kk[a].y, x);
                    x = __fmaf_rn(qq[b].z, kk[a].z, x), x = __fmaf_rn(qq[b].w, kk[a].w, x);
                    d[a][b] = x;
                }
        }
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const int jj = min(q0 + kq + 16 * b, n - 1);
            const float wh = wq[(size_t)jj * kIH + h];
#pragma unroll
            for (int a = 0; a < 4; a++) tot[a][b] = __fadd_rn(tot[a][b], __fmul_rn(wh, fmaxf(d[a][b], 0.f)));
        }
    }
#pragma unroll
    for (int b = 0; b < 4; b++) {
        const int jj = q0 + kq + 16 * b, p = pb + jj;
        if (jj >= n || p + 1 <= topk) continue;
#pragma unroll
        for (int a = 0; a < 4; a++) {
            const int s = s0 + kt + 16 * a;
            if (s <= p) sc[(size_t)jj * ctx + s] = __fmul_rn(ks[(kt + 16 * a) * kSP + kID], tot[a][b]);
        }
    }
}

template <typename K>
void smem_grant(K k, size_t smem) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess)
        throw std::runtime_error("mistral_large5 prefill kernels: shared memory limit not raised");
}

}  // namespace

extern "C" {

void stbl_ml5_attn_mh(float *out, const float *q, int ldq, const uint16_t *kv, const int *sel, const int *dv, int topk, int n,
                      cudaStream_t st) {
    constexpr int HG = 4;  // (4: 44 KiB of shared memory, two blocks an SM; faster than 2 or 8 on GB10)
    if (topk > kTopMax) throw std::runtime_error("stbl_ml5_attn_mh: top k above 2048");
    const size_t smem = ((size_t)kTopMax * HG + HG * kAD + kTopMax) * 4;
    static bool granted = (smem_grant(k_attn_mh<HG>, smem), true);
    (void)granted;
    launch(k_attn_mh<HG>, dim3(kAH / HG, n), 256, smem, st, out, q, ldq, kv, sel, dv, topk);
}

void stbl_ml5_idx_score_t(float *sc, const float *ik, const float *iqq, const float *wq, const int *dv, int j0, int topk, int ctx, int n,
                          cudaStream_t st) {
    const size_t smem = (size_t)(kSK + kSQ) * kSP * 4;
    static bool granted = (smem_grant(k_idx_score_t, smem), true);
    (void)granted;
    launch(k_idx_score_t, dim3(GRID(ctx, kSK), GRID(n, kSQ)), 256, smem, st, sc, ik, iqq, wq, dv, j0, topk, ctx, n);
}

}  // extern "C"
