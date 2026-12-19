// STBL_PF_PARTS V, M and I (core/pf_fast.cu kPfpV16, kPfpLat1, kPfpTopkG): kernels that each stand for kernels the DeepSeek-V4.1 prefill runs
// (models/deepseek_v41/prefill_dense.cu, prefill_cluster.cu, prefill_index.cu), every output bit the same:
//  - k_pf_pre_norm16c (V): pf_hbin.cu k_pf_pre_norm16 that also stores its output's BF16 copy (o16): __float2bfloat16_rn of the value it writes,
//    which is core/pf_fast.cu k_pff_x16's conversion of that value, so the BF16 linears on the output (the routers, the compressor's and the
//    indexer's weights) read the copy instead of converting it again.
//  - k_pf_lat (M): a row of the compressor's latents in one pass -- kernels_prefill.cu k_pf_compress_pool (POOL), ops/norm.cu k_rms_norm,
//    ops/prefill_attn.cu k_pf_rope and ops/act_quant.cu k_act_quant_fp4 one after another on the values in registers (each step's expressions as
//    the kernel it stands for; thread t holds columns t + 256 k, k_rms_norm's), the norm's output (before RoPE) also stored for the index keys'
//    product; the same for a row of the index keys (no pool, E8M0 scales over blocks of 32).
//  - k_pf_topk_g (I): kernels_prefill.cu k_pf_index_topk with a guess from the row before: see the kernel.
// A compile unit of its own, linked after everything else (Makefile: PF_PARTS_LAST); nothing else calls its kernels, and the decode path never does.
#include "ops/common.cuh"
#include "ops/topk.cuh"

namespace {

// ---- V: pf_hbin.cu's bi_quant8_warp, bi_norm_r and k_pf_pre_norm16 as they are, the BF16 copy stored next to out

__device__ __forceinline__ float bc_quant8_warp(float v) {
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    return bf16r(e4m3_round(fminf(fmaxf(v / s, -448.f), 448.f)) * s);
}
template <int PER>
__device__ __forceinline__ float bc_norm_r(const float (&v)[PER], int dim, float eps) {
    __shared__ float part[32];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < PER; k++)
        if (threadIdx.x + 256 * k < dim) s += v[k] * v[k];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) part[0] = t;
    }
    __syncthreads();
    return rsqrtf(part[0] / dim + eps);
}
template <int PER, int HC>
__global__ void __launch_bounds__(256) k_pf_pre_norm16c(float *out, __nv_bfloat16 *o16, float *q, float *t0, const __nv_bfloat16 *x, const float *pre,
                                                       const float *weight, int hc, int dim, float eps) {
    pdl_wait();
    const int p = blockIdx.x;
    out += (size_t)p * dim, o16 += (size_t)p * dim, t0 += (size_t)p * dim, x += (size_t)p * hc * dim, pre += p * hc;
    if (q) q += (size_t)p * dim;
    float v[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int d = threadIdx.x + 256 * k;
        v[k] = 0.f;
        if (d < dim) {
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < HC; j++) s = __fadd_rn(s, __fmul_rn(pre[j], __bfloat162float(x[(size_t)j * dim + d])));
            v[k] = bf16r(s);
        }
    }
#pragma unroll
    for (int k = 0; k < PER; k++)
        if (threadIdx.x + 256 * k < dim) t0[threadIdx.x + 256 * k] = v[k];
    float wt[PER];  // the weights in flight during the reduction
#pragma unroll
    for (int k = 0; k < PER; k++) wt[k] = threadIdx.x + 256 * k < dim ? weight[threadIdx.x + 256 * k] : 0.f;
    const float r = bc_norm_r<PER>(v, dim, eps);
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        if (i < dim) {
            const float o = bf16r(wt[k] * (v[k] * r));
            out[i] = o;
            o16[i] = __float2bfloat16_rn(o);
            if (q) q[i] = bc_quant8_warp(o);
        }
    }
}

// ---- M: row blockIdx.x of the latents (POOL: from `ratio` rows of x / score each, k_pf_compress_pool) or of the index keys (x's row as it is):
// k_rms_norm (weight, eps), pre (not null): that output stored as it is, k_pf_rope on the last `rope` columns at position p0 + x * pstep of table,
// k_act_quant_fp4 (QB 16: E4M3 scales, block 16; QB 32: E8M0 scales, block 32), into out. D columns, 256 threads.
template <int D, bool POOL, int QB>
__global__ void __launch_bounds__(256) k_pf_lat(float *out, float *pre, const float *x, const float *score, int ratio, const float *weight, float eps,
                                                const float *table, int p0, int pstep, int rope) {
    constexpr int PER = (D + 255) / 256, KR = PER - 1;
    pdl_wait();
    const int y = blockIdx.x, t = threadIdx.x;
    float v[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int c = t + 256 * k;
        v[k] = 0.f;
        if (c < D) {
            if (POOL) {  // k_pf_compress_pool
                const float *kv = x + (size_t)y * ratio * D, *sc = score + (size_t)y * ratio * D;
                float mx = -INFINITY;
                for (int r = 0; r < ratio; r++) mx = fmaxf(mx, sc[(size_t)r * D + c]);
                float sum = 0.f, acc = 0.f;
                for (int r = 0; r < ratio; r++) sum += expf(sc[(size_t)r * D + c] - mx);
                for (int r = 0; r < ratio; r++) acc += kv[(size_t)r * D + c] * (expf(sc[(size_t)r * D + c] - mx) / sum);
                v[k] = bf16r(acc);
            } else {
                v[k] = x[(size_t)y * D + c];
            }
        }
    }
    // k_rms_norm
    __shared__ float part[32];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < PER; k++)
        if (t + 256 * k < D) s += v[k] * v[k];
    s = warp_sum(s);
    if ((t & 31) == 0) part[t / 32] = s;
    __syncthreads();
    if (t < 32) {
        float u = t < blockDim.x / 32 ? part[t] : 0.f;
        u = warp_sum(u);
        if (t == 0) part[0] = u;
    }
    __syncthreads();
    const float r = rsqrtf(part[0] / D + eps);
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int c = t + 256 * k;
        if (c < D) {
            v[k] = bf16r(weight[c] * (v[k] * r));
            if (pre) pre[(size_t)y * D + c] = v[k];
        }
    }
    // k_pf_rope (one head of width D; the pair 2 p, 2 p + 1 of the last rope columns sits on neighbouring lanes)
    {
        const float o = __shfl_xor_sync(0xffffffffu, v[KR], 1);
        const int c = t + 256 * KR;
        if (c >= D - rope && c < D) {
            const int p = (c - (D - rope)) / 2;
            const float *cos_sin = table + ((size_t)p0 + (size_t)y * pstep) * rope;
            const float cc = cos_sin[2 * p], sn = cos_sin[2 * p + 1];
            if (c & 1) {
                const float a = o, b = v[KR];
                v[KR] = bf16r(a * sn + b * cc);
            } else {
                const float a = v[KR], b = o;
                v[KR] = bf16r(a * cc - b * sn);
            }
        }
    }
    // k_act_quant_fp4 (a warp's 32 values are 32 neighbouring columns of the row: the blocks of QB lie as in the flat array)
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int c = t + 256 * k;
        float a = fabsf(v[k]);
        for (int o = QB / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        float sc;
        if (QB == 16) {
            a = fmaxf(a, 6.f * exp2f(-9.f));
            sc = e4m3_round(a / 6.f);
        } else {
            a = fmaxf(a, 6.f * exp2f(-126.f));
            sc = pow2_ceil(a * (1.0f / 6.0f));
        }
        if (c < D) out[(size_t)y * D + c] = bf16r(fp4_round(fminf(fmaxf(v[k] / sc, -6.f), 6.f)) * sc);
    }
}

// ---- I
constexpr int kTgCap = 4096;  // the candidates shared memory holds
__device__ unsigned long long g_tg[5];  // (count set) rows over k, of them with a guide in range, taken from the candidates, more than kTgCap, fewer than k

// k_pf_index_topk's picks for query blockIdx.x (s + x * lds, nn[x] scores; picks + x * pstride: the k largest keys -- fkey -- the lowest index
// first among equals, in ascending index), from fewer reads of the row: the guess t0 is the lowest key of this row at the picks of the row before
// (guide: k picks, written with the same offset; those out of [0, n) left out). Every score with a key >= t0 is gathered in index order into
// shared memory. With at least k gathered (and at most kTgCap) the k-th largest key is >= t0, so all keys above it and all equal to it are among
// them: k_pf_index_topk's radix over them (its bucket found by a scan over the 256 counts instead of thread 0's walk: the same bucket) and its
// ordered pass over them give its picks. Otherwise k_pf_index_topk's own passes over the row, as they are.
__global__ void __launch_bounds__(1024) k_pf_topk_g(int *picks, int pstride, const float *s, size_t lds, const int *nn, int k, int offset,
                                                    const int *guide, int count) {
    picks += (size_t)blockIdx.x * pstride, s += (size_t)blockIdx.x * lds;
    const int n = nn[blockIdx.x];
    if (n <= k) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) picks[i] = offset + i;
        return;
    }
    __shared__ unsigned ck[kTgCap];
    __shared__ int ci[kTgCap];
    __shared__ int hist[256], wg[32], we[32], scan[8];
    __shared__ unsigned prefix, gmin;
    __shared__ int need, need2, nvalid;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1;
    if (threadIdx.x == 0) gmin = 0xffffffffu, nvalid = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        const int i = guide[j] - offset;
        if (i >= 0 && i < n) {
            atomicMin(&gmin, fkey(s[i]));
            atomicAdd(&nvalid, 1);
        }
    }
    __syncthreads();
    const unsigned t0 = gmin;
    int m = 0;  // the gathered count (every thread the same)
    if (nvalid > 0) {
        for (int c0 = 0; c0 < n && m <= kTgCap; c0 += blockDim.x) {
            const int i = c0 + threadIdx.x;
            const unsigned key = i < n ? fkey(s[i]) : 0u;
            const bool in = i < n && key >= t0;
            const unsigned b = __ballot_sync(~0u, in);
            if (lane == 0) wg[w] = __popc(b);
            __syncthreads();
            int g = m;
            for (int v = 0; v < w; v++) g += wg[v];
            g += __popc(b & below);
            if (in && g < kTgCap) ck[g] = key, ci[g] = i;
            for (int v = 0; v < nw; v++) m += wg[v];
            __syncthreads();
        }
    }
    const bool fast = nvalid > 0 && m >= k && m <= kTgCap;
    if (count && threadIdx.x == 0) {
        atomicAdd(&g_tg[0], 1ull);
        if (nvalid > 0) atomicAdd(&g_tg[1], 1ull);
        if (fast) atomicAdd(&g_tg[2], 1ull);
        if (nvalid > 0 && m > kTgCap) atomicAdd(&g_tg[3], 1ull);
        if (nvalid > 0 && m < k) atomicAdd(&g_tg[4], 1ull);
    }
    if (!fast) {  // k_pf_index_topk's passes over the row, as they are
        if (threadIdx.x == 0) prefix = 0, need = k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
            __syncthreads();
            const unsigned hi = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const unsigned key = fkey(s[i]);
                if ((key & hi) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int b = 255;
                while (hist[b] < need) need -= hist[b--];
                prefix |= (unsigned)b << shift;
            }
            __syncthreads();
        }
        const unsigned T = prefix;
        const int quota = need;
        int base_g = 0, base_e = 0;
        for (int c0 = 0; c0 < n; c0 += blockDim.x) {
            const int i = c0 + threadIdx.x;
            const unsigned key = i < n ? fkey(s[i]) : 0u;
            const bool gt = i < n && key > T, eq = i < n && key == T;
            const unsigned bg = __ballot_sync(~0u, gt), be = __ballot_sync(~0u, eq);
            if (lane == 0) wg[w] = __popc(bg), we[w] = __popc(be);
            __syncthreads();
            int g = base_g, e = base_e;
            for (int v = 0; v < w; v++) g += wg[v], e += we[v];
            g += __popc(bg & below), e += __popc(be & below);
            if (gt || (eq && e < quota)) picks[g + min(e, quota)] = offset + i;
            for (int v = 0; v < nw; v++) base_g += wg[v], base_e += we[v];
            __syncthreads();
        }
        return;
    }
    // the radix over the m candidates
    if (threadIdx.x == 0) prefix = 0, need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const unsigned hi = shift == 24 ? 0u : 0xffffffffu << (shift + 8), pre = prefix;
        for (int j = threadIdx.x; j < m; j += blockDim.x) {
            const unsigned key = ck[j];
            if ((key & hi) == pre) atomicAdd(&hist[(key >> shift) & 255], 1);
        }
        __syncthreads();
        // thread x < 256 holds bucket 255 - x; cum = the count in buckets >= it. The walk from 255 down stops at the first bucket with cum >= need
        // (the counts above it < need), and leaves need - (the counts above it).
        const int b = 255 - (int)threadIdx.x, hb = threadIdx.x < 256 ? hist[b & 255] : 0;
        int cum = hb;
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(~0u, cum, o);
            if (lane >= o) cum += u;
        }
        if (threadIdx.x < 256 && lane == 31) scan[w] = cum;
        __syncthreads();
        if (threadIdx.x < 256) {
            for (int v = 0; v < w; v++) cum += scan[v];
            const int above = cum - hb, nd = need;
            if (above < nd && cum >= nd) {
                prefix = pre | (unsigned)b << shift;
                need2 = nd - above;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) need = need2;
        __syncthreads();
    }
    const unsigned T = prefix;
    const int quota = need;
    int base_g = 0, base_e = 0;
    for (int c0 = 0; c0 < m; c0 += blockDim.x) {  // the ordered pass over the candidates (in index order)
        const int j = c0 + threadIdx.x;
        const unsigned key = j < m ? ck[j] : 0u;
        const bool gt = j < m && key > T, eq = j < m && key == T;
        const unsigned bg = __ballot_sync(~0u, gt), be = __ballot_sync(~0u, eq);
        if (lane == 0) wg[w] = __popc(bg), we[w] = __popc(be);
        __syncthreads();
        int g = base_g, e = base_e;
        for (int v = 0; v < w; v++) g += wg[v], e += we[v];
        g += __popc(bg & below), e += __popc(be & below);
        if (gt || (eq && e < quota)) picks[g + min(e, quota)] = offset + ci[j];
        for (int v = 0; v < nw; v++) base_g += wg[v], base_e += we[v];
        __syncthreads();
    }
}

}  // namespace

extern "C" {

// V: stbl_pf_pre_norm16 with out's BF16 copy into out16 [n][dim] too. 0 (nothing queued): a shape it does not take (stbl_pf_pre_norm16's), or no out16.
int stbl_pf_pre_norm16c(float *out, void *out16, float *q, float *t0, const void *x, const float *pre, const float *weight, int hc, int dim, float eps,
                        int n, cudaStream_t st) {
    if (hc != 4 || dim % 256 || n <= 0 || !out16) return 0;
    const __nv_bfloat16 *xb = (const __nv_bfloat16 *)x;
    __nv_bfloat16 *o16 = (__nv_bfloat16 *)out16;
    switch (dim / 256) {
        case 2: launch(k_pf_pre_norm16c<2, 4>, n, 256, 0, st, out, o16, q, t0, xb, pre, weight, hc, dim, eps); return 1;
        case 5: launch(k_pf_pre_norm16c<5, 4>, n, 256, 0, st, out, o16, q, t0, xb, pre, weight, hc, dim, eps); return 1;
        case 20: launch(k_pf_pre_norm16c<20, 4>, n, 256, 0, st, out, o16, q, t0, xb, pre, weight, hc, dim, eps); return 1;
    }
    return 0;
}

// M: ng latents of width 512 into lat from kv / score (ratio > 1: stbl_pf_compress_pool's rows; 1: kv's rows as they are, score unused), then
// stbl_rms_norm (weight, eps; pre, not null: its output), stbl_pf_rope (table, row y at p0 + y * pstep, the last rope of the width) and
// stbl_act_quant_fp4 (16, E4M3) in place: what those calls leave in lat. 0 (nothing queued): a shape it does not take.
int stbl_pf_lat(float *lat, float *pre, const float *kv, const float *score, int ratio, int width, const float *weight, float eps, const float *table,
                int p0, int pstep, int rope, int ng, cudaStream_t st) {
    if (width != 512 || rope != 64 || ratio < 1 || ng <= 0 || (ratio > 1 && !score)) return 0;
    if (ratio > 1) launch(k_pf_lat<512, true, 16>, ng, 256, 0, st, lat, pre, kv, score, ratio, weight, eps, table, p0, pstep, rope);
    else launch(k_pf_lat<512, false, 16>, ng, 256, 0, st, lat, pre, kv, score, ratio, weight, eps, table, p0, pstep, rope);
    return 1;
}
// M: ng index keys of width 128 into key from x: stbl_rms_norm, stbl_pf_rope, stbl_act_quant_fp4 (32, E8M0). 0 (nothing queued): a shape it does not take.
int stbl_pf_key(float *key, const float *x, const float *weight, float eps, const float *table, int p0, int pstep, int rope, int width, int ng, cudaStream_t st) {
    if (width != 128 || rope != 64 || ng <= 0) return 0;
    launch(k_pf_lat<128, false, 32>, ng, 256, 0, st, key, (float *)nullptr, x, (const float *)nullptr, 1, weight, eps, table, p0, pstep, rope);
    return 1;
}

// I: stbl_pf_index_topk with the picks of the row before the first query (guide: k of them, the same offset) as the guess. maxn: the most scores
// a row of the launch has; past 32,768 (where stbl_pf_index_topk splits a row into segments for speed; up to there its segmented path and its
// one-block path give the picks defined above) and with no guide, stbl_pf_index_topk itself. count: tally the rows (stbl_pf_topk_g_stats).
void stbl_pf_index_topk_g(int *picks, int pstride, const float *s, size_t lds, const int *n, int nq, int k, int offset, const int *guide, int maxn,
                          int count, cudaStream_t st) {
    if (!guide || maxn > 32768 || k > kTgCap) return stbl_pf_index_topk(picks, pstride, s, lds, n, nq, k, offset, st);
    k_pf_topk_g<<<nq, 1024, 0, st>>>(picks, pstride, s, lds, n, k, offset, guide, count);
}
// I's tally since the last call (rows over k, with a guide in range, from the candidates, over the candidates' room, fewer than k candidates),
// then zeroed; waits for st. 0: a CUDA call failed.
int stbl_pf_topk_g_stats(unsigned long long *out5, cudaStream_t st) {
    static const unsigned long long zero[5] = {};
    if (cudaMemcpyFromSymbolAsync(out5, g_tg, sizeof zero, 0, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyToSymbolAsync(g_tg, zero, sizeof zero, 0, cudaMemcpyHostToDevice, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return 1;
}

}  // extern "C"
