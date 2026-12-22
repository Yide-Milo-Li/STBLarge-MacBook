// split_engine.py: stbl/prefill_kernels.cuh lines 465-918, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/topk.cuh"
#include "models/deepseek_v41/pf_raster.h"

#include <stdio.h>

namespace {

// k_compress_pool for group blockIdx.y: rows y * ratio .. of kv / score ([.][width]), out + y * width.
__global__ void k_pf_compress_pool(float *out, const float *kv, const float *score, int ratio, int width) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    out += (size_t)blockIdx.y * width, kv += (size_t)blockIdx.y * ratio * width, score += (size_t)blockIdx.y * ratio * width;
    float mx = -INFINITY;
    for (int r = 0; r < ratio; r++) mx = fmaxf(mx, score[(size_t)r * width + c]);
    float sum = 0.f, acc = 0.f;
    for (int r = 0; r < ratio; r++) sum += expf(score[(size_t)r * width + c] - mx);
    for (int r = 0; r < ratio; r++) acc += kv[(size_t)r * width + c] * (expf(score[(size_t)r * width + c] - mx) / sum);
    out[c] = bf16r(acc);
}

// k_engram_gate for position blockIdx.y (h + y * hc * dim, kv + y * (hc + 1) * dim).
__global__ void k_pf_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps,
                                 float inv_sqrt_dim) {
    const int j = blockIdx.x;
    h += (size_t)blockIdx.y * hc * dim, kv += (size_t)blockIdx.y * (hc + 1) * dim;
    float *hj = h + (size_t)j * dim;
    const float *key = kv + (size_t)j * dim, *value = kv + (size_t)hc * dim;
    __shared__ float part[3][8];
    float hh = 0.f, kk = 0.f, dot = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float w = qw[(size_t)j * dim + i] * kw[(size_t)j * dim + i];
        hh += hj[i] * hj[i];
        kk += key[i] * key[i];
        dot += hj[i] * w * key[i];
    }
    hh = warp_sum(hh); kk = warp_sum(kk); dot = warp_sum(dot);
    if ((threadIdx.x & 31) == 0) { part[0][threadIdx.x / 32] = hh; part[1][threadIdx.x / 32] = kk; part[2][threadIdx.x / 32] = dot; }
    __syncthreads();
    __shared__ float gate;
    if (threadIdx.x == 0) {
        float a = 0, b = 0, c = 0;
        for (int w = 0; w < (int)blockDim.x / 32; w++) { a += part[0][w]; b += part[1][w]; c += part[2][w]; }
        const float rstd = rsqrtf(a / dim + eps) * rsqrtf(b / dim + eps);
        const float d = c * rstd * inv_sqrt_dim;
        gate = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) hj[i] = bf16r(hj[i] + gate * value[i]);
}

// Separate masked variant for vision prefill: skips positions where skip_mask[blockIdx.y] != 0, leaving k_pf_engram_gate untouched.
__global__ void k_pf_engram_gate_masked(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc,
                                        float eps, float inv_sqrt_dim, const uint8_t *skip_mask) {
    if (skip_mask && skip_mask[blockIdx.y]) return;
    const int j = blockIdx.x;
    h += (size_t)blockIdx.y * hc * dim, kv += (size_t)blockIdx.y * (hc + 1) * dim;
    float *hj = h + (size_t)j * dim;
    const float *key = kv + (size_t)j * dim, *value = kv + (size_t)hc * dim;
    __shared__ float part[3][8];
    float hh = 0.f, kk = 0.f, dot = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float w = qw[(size_t)j * dim + i] * kw[(size_t)j * dim + i];
        hh += hj[i] * hj[i];
        kk += key[i] * key[i];
        dot += hj[i] * w * key[i];
    }
    hh = warp_sum(hh); kk = warp_sum(kk); dot = warp_sum(dot);
    if ((threadIdx.x & 31) == 0) { part[0][threadIdx.x / 32] = hh; part[1][threadIdx.x / 32] = kk; part[2][threadIdx.x / 32] = dot; }
    __syncthreads();
    __shared__ float gate;
    if (threadIdx.x == 0) {
        float a = 0, b = 0, c = 0;
        for (int w = 0; w < (int)blockDim.x / 32; w++) { a += part[0][w]; b += part[1][w]; c += part[2][w]; }
        const float rstd = rsqrtf(a / dim + eps) * rsqrtf(b / dim + eps);
        const float d = c * rstd * inv_sqrt_dim;
        gate = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) hj[i] = bf16r(hj[i] + gate * value[i]);
}

// k_index_score for query blockIdx.y (q + y * heads * d, w + y * heads; its n[y] keys, scores at score + y * lds), one
// thread per key: the 32 lane chains of the warp version (FMA over i = l, l + 32, ...) and its butterfly, in registers.
// Needs d == 128.
__global__ void __launch_bounds__(256) k_pf_index_score(float *score, size_t lds, const float *q, const float *k,
                                                        const float *w, const int *n, int heads) {
    constexpr int d = 128;
    extern __shared__ __align__(16) float qs[];  // [heads][d]
    const int y = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x, nk = n[y];
    if ((int)blockIdx.x * (int)blockDim.x >= nk) return;
    for (int i = threadIdx.x; i < heads * d; i += blockDim.x) qs[i] = q[(size_t)y * heads * d + i];
    __syncthreads();
    if (t >= nk) return;
    float kr[d];
#pragma unroll
    for (int i = 0; i < d; i += 4) {
        const float4 v = *(const float4 *)(k + (size_t)t * d + i);
        kr[i] = v.x, kr[i + 1] = v.y, kr[i + 2] = v.z, kr[i + 3] = v.w;
    }
    float acc = 0.f;
    for (int h = 0; h < heads; h++) {
        const float *qh = qs + h * d;
        float a[32];
#pragma unroll
        for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l], kr[l], 0.f);
#pragma unroll
        for (int u = 1; u < 4; u++)
#pragma unroll
            for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l + 32 * u], kr[l + 32 * u], a[l]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int l = 0; l < o; l++) a[l] = __fadd_rn(a[l], a[l + o]);
        const float s = bf16r(a[0]);
        acc += bf16r(fmaxf(s, 0.f) * w[(size_t)y * heads + h]);
    }
    score[(size_t)y * lds + t] = bf16r(acc);
}

// k_pf_index_score for the nq queries of a decode forward in one launch: each thread reads its key once and scores it for every
// query y whose n[y] keys include it, query after query, each with k_pf_index_score's arithmetic (so the same scores);
// 128 threads per block for more blocks per SM (one key's registers per thread). STBL_IDX_SHARE.
__global__ void __launch_bounds__(128) k_pf_index_score_q(float *score, size_t lds, const float *q, const float *k,
                                                          const float *w, const int *n, int heads, int nq) {
    constexpr int d = 128;
    extern __shared__ __align__(16) float qs[];  // [heads][d] of the current query
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    int nk = 0;
    for (int y = 0; y < nq; y++) nk = max(nk, n[y]);
    if ((int)blockIdx.x * (int)blockDim.x >= nk) return;
    float kr[d];
    if (t < nk) {
#pragma unroll
        for (int i = 0; i < d; i += 4) {
            const float4 v = *(const float4 *)(k + (size_t)t * d + i);
            kr[i] = v.x, kr[i + 1] = v.y, kr[i + 2] = v.z, kr[i + 3] = v.w;
        }
    }
    for (int y = 0; y < nq; y++) {
        __syncthreads();
        for (int i = threadIdx.x; i < heads * d; i += blockDim.x) qs[i] = q[(size_t)y * heads * d + i];
        __syncthreads();
        if (t >= n[y]) continue;
        float acc = 0.f;
        for (int h = 0; h < heads; h++) {
            const float *qh = qs + h * d;
            float a[32];
#pragma unroll
            for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l], kr[l], 0.f);
#pragma unroll
            for (int u = 1; u < 4; u++)
#pragma unroll
                for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l + 32 * u], kr[l + 32 * u], a[l]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int l = 0; l < o; l++) a[l] = __fadd_rn(a[l], a[l + o]);
            const float s = bf16r(a[0]);
            acc += bf16r(fmaxf(s, 0.f) * w[(size_t)y * heads + h]);
        }
        score[(size_t)y * lds + t] = bf16r(acc);
    }
}

// k_index_topk for query blockIdx.x: s + x * lds with nn[x] scores, picks + x * pstride (same code).
__global__ void k_pf_index_topk(int *picks, int pstride, const float *s, size_t lds, const int *nn, int k, int offset) {
    picks += (size_t)blockIdx.x * pstride, s += (size_t)blockIdx.x * lds;
    const int n = nn[blockIdx.x];
    if (n <= k) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) picks[i] = offset + i;
        return;
    }
    __shared__ int hist[256], wg[32], we[32];
    __shared__ unsigned prefix;
    __shared__ int need;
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
    const int quota = need, lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1;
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
}

// The official select_candidate_blocks on the device (candidate_mask's arithmetic): query blockIdx.y's n[y] scores (s + y *
// lds) as blocks of `block`, each scored by its maximum, the block of the newest position pinned to +inf, into bs + y * ldb
// (nb[y] blocks); then k_pf_index_topk picks the top `blocks` of them (lowest index first among equals).
__global__ void k_pf_block_max(float *bs, size_t ldb, int *nb, const float *s, size_t lds, const int *n, int block) {
    const int y = blockIdx.y, b = blockIdx.x * blockDim.x + threadIdx.x, ny = n[y], nby = (ny + block - 1) / block;
    if (b == 0) nb[y] = nby;
    if (b >= nby) return;
    float mx = -INFINITY;
    for (int i = b * block; i < min(ny, (b + 1) * block); i++) mx = fmaxf(mx, s[(size_t)y * lds + i]);
    bs[(size_t)y * ldb + b] = b == (ny - 1) / block ? INFINITY : mx;
}

// keep + y * ldk (cleared before): 1 for the picked blocks (picks + y * pstride, min(nb[y], blocks) of them) scored above
// -inf.
__global__ void k_pf_cand_set(uint8_t *keep, size_t ldk, const int *picks, int pstride, const float *bs, size_t ldb,
                              const int *nb, int blocks) {
    const int y = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < min(nb[y], blocks)) {
        const int b = picks[(size_t)y * pstride + i];
        if (bs[(size_t)y * ldb + b] > -INFINITY) keep[(size_t)y * ldk + b] = 1;
    }
}

// s[t] = -inf where the candidate block of t is not kept (query y's n[y] scores).
__global__ void k_pf_cand_mask(float *s, size_t lds, const uint8_t *keep, size_t ldk, const int *n, int block) {
    const int y = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n[y] && !keep[(size_t)y * ldk + t / block]) s[(size_t)y * lds + t] = -INFINITY;
}

// STBL_IDX_CAND: the candidate list of query blockIdx.x (m[y] > 0: past the candidate threshold), the blocks of its n[y]
// keys kept in keep + y * ldk, in ascending order into blist + y * blocks and their count into bcnt[y] (m[y] = 0: none,
// such a query reads all its keys). 1024 threads, each over a contiguous run of blocks: count, exclusive scan, write.
__global__ void __launch_bounds__(1024) k_pf_cand_list(int *blist, int *bcnt, const uint8_t *keep, size_t ldk, const int *n,
                                                      const int *m, int block, int blocks) {
    const int y = blockIdx.x, nb = m[y] > 0 ? (n[y] + block - 1) / block : 0, per = (nb + 1023) / 1024;
    const uint8_t *kp = keep + (size_t)y * ldk;
    const int b0 = min(nb, (int)threadIdx.x * per), b1 = min(nb, b0 + per);
    int cnt = 0;
    for (int b = b0; b < b1; b++) cnt += kp[b] != 0;
    __shared__ int ws[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = cnt;
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(~0u, x, o);
        if (lane >= o) x += v;
    }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        int v = ws[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(~0u, v, o);
            if (lane >= o) v += u;
        }
        ws[lane] = v;
    }
    __syncthreads();
    int r = x - cnt + (w ? ws[w - 1] : 0);
    if (threadIdx.x == 1023) bcnt[y] = min(r + cnt, blocks);
    for (int b = b0; b < b1 && r < blocks; b++)
        if (kp[b]) blist[(size_t)y * blocks + r++] = b;
}

// Keys a query reads with STBL_IDX_CAND: its candidate list's (bl, cnt blocks of its n keys; every listed block is full but
// the newest), or all n when it has no list (cand false).
__device__ inline int cand_len(bool cand, const int *bl, int cnt, int n, int block) {
    if (!cand) return n;
    return cnt ? (cnt - 1) * block + min(block, n - bl[cnt - 1] * block) : 0;
}

// k_pf_index_score over query blockIdx.y's candidate list (k_pf_cand_list; m[y] = 0: all its keys): score + y * lds holds
// the scores of its listed keys in list order (key bl[t / block] * block + t % block), each with k_pf_index_score's code
// for one key. d == 128.
__global__ void __launch_bounds__(256) k_pf_index_score_list(float *score, size_t lds, const float *q, const float *k,
                                                             const float *w, const int *n, const int *m, const int *blist,
                                                             const int *bcnt, int block, int blocks, int heads) {
    constexpr int d = 128;
    extern __shared__ __align__(16) float qs[];  // [heads][d]
    const int y = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x;
    const int *bl = blist + (size_t)y * blocks;
    const bool cand = m[y] > 0;
    const int nk = cand_len(cand, bl, bcnt[y], n[y], block);
    if ((int)blockIdx.x * (int)blockDim.x >= nk) return;
    for (int i = threadIdx.x; i < heads * d; i += blockDim.x) qs[i] = q[(size_t)y * heads * d + i];
    __syncthreads();
    if (t >= nk) return;
    const size_t key = cand ? (size_t)bl[t / block] * block + t % block : (size_t)t;
    float kr[d];
#pragma unroll
    for (int i = 0; i < d; i += 4) {
        const float4 v = *(const float4 *)(k + key * d + i);
        kr[i] = v.x, kr[i + 1] = v.y, kr[i + 2] = v.z, kr[i + 3] = v.w;
    }
    float acc = 0.f;
    for (int h = 0; h < heads; h++) {
        const float *qh = qs + h * d;
        float a[32];
#pragma unroll
        for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l], kr[l], 0.f);
#pragma unroll
        for (int u = 1; u < 4; u++)
#pragma unroll
            for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l + 32 * u], kr[l + 32 * u], a[l]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int l = 0; l < o; l++) a[l] = __fadd_rn(a[l], a[l + o]);
        const float s = bf16r(a[0]);
        acc += bf16r(fmaxf(s, 0.f) * w[(size_t)y * heads + h]);
    }
    score[(size_t)y * lds + t] = bf16r(acc);
}

// k_pf_index_topk's ordered pass: picks[g + min(e, quota)] = out(i) for each i < n with cls(i) = 2 (above the threshold)
// and the first quota with cls(i) = 1 (at it), g / e counting those before i.
template <class C, class O>
__device__ void topk_place(int *picks, int n, int quota, C cls, O out) {
    __shared__ int wg[32], we[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1;
    int base_g = 0, base_e = 0;
    for (int c0 = 0; c0 < n; c0 += blockDim.x) {
        const int i = c0 + threadIdx.x, ci = i < n ? cls(i) : 0;
        const bool gt = ci == 2, eq = ci == 1;
        const unsigned bg = __ballot_sync(~0u, gt), be = __ballot_sync(~0u, eq);
        if (lane == 0) wg[w] = __popc(bg), we[w] = __popc(be);
        __syncthreads();
        int g = base_g, e = base_e;
        for (int v = 0; v < w; v++) g += wg[v], e += we[v];
        g += __popc(bg & below), e += __popc(be & below);
        if (gt || (eq && e < quota)) picks[g + min(e, quota)] = out(i);
        for (int v = 0; v < nw; v++) base_g += wg[v], base_e += we[v];
        __syncthreads();
    }
}

// k_pf_index_topk over query blockIdx.x's candidate list (scores s + x * lds from k_pf_index_score_list), each pick mapped
// back to its key; the list is ascending, so the picks equal k_pf_index_topk's over all nn[x] scores with the unlisted
// ones at -inf (k_pf_cand_mask) whenever at least k listed scores are above -inf. Otherwise (a candidate query, mm[x] > 0)
// the full row's threshold is -inf: every listed score above it, then the lowest keys at -inf (unlisted, or listed with a
// -inf score) up to k, as k_pf_index_topk picks them from the masked row.
__global__ void k_pf_index_topk_list(int *picks, int pstride, const float *s, size_t lds, const int *nn, const int *mm,
                                     const int *blist, const int *bcnt, const uint8_t *keep, size_t ldk, int block, int blocks,
                                     int k, int offset) {
    picks += (size_t)blockIdx.x * pstride, s += (size_t)blockIdx.x * lds;
    const int *bl = blist + (size_t)blockIdx.x * blocks;
    const bool cand = mm[blockIdx.x] > 0;
    const int nf = nn[blockIdx.x], cnt = bcnt[blockIdx.x], n = cand_len(cand, bl, cnt, nf, block);
    auto key_of = [&](int i) { return offset + (cand ? bl[i / block] * block + i % block : i); };
    const unsigned K0 = fkey(-INFINITY);
    __shared__ int hist[256];
    __shared__ unsigned prefix;
    __shared__ int need;
    if (!(cand && n <= k)) {
        if (n <= k) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) picks[i] = key_of(i);
            return;
        }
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
        if (!cand || T > K0) {
            topk_place(picks, n, need, [&](int i) { const unsigned key = fkey(s[i]); return key > T ? 2 : key == T ? 1 : 0; }, key_of);
            return;
        }
        __syncthreads();
    }
    // fallback: the masked full row's threshold is -inf
    if (nf <= k) {
        for (int i = threadIdx.x; i < nf; i += blockDim.x) picks[i] = offset + i;
        return;
    }
    if (threadIdx.x == 0) need = 0;
    __syncthreads();
    int g = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) g += fkey(s[i]) > K0;
    atomicAdd(&need, g);
    __syncthreads();
    const uint8_t *kp = keep + (size_t)blockIdx.x * ldk;
    topk_place(picks, nf, k - need, [&](int i) {
        const int b = i / block;
        if (!kp[b]) return 1;
        int lo = 0, hi = cnt;  // the list position of block b
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (bl[mid] < b) lo = mid + 1;
            else hi = mid;
        }
        const unsigned key = fkey(s[lo * block + i % block]);
        return key > K0 ? 2 : key == K0 ? 1 : 0;
    }, [&](int i) { return offset + i; });
}

// STBL_IDX_TOPK_MB: rows of more than kTopkMbMin scores pick in segments of kTopkSeg, one block of kTopkSegThreads each.
constexpr int kTopkSeg = 16384, kTopkMbMin = 32768, kTopkSegThreads = 512;

// k_pf_index_topk's picks over n elements (key(i): fkey of element i's score, out(i): its pick), for any block size: the
// k largest keys, the lowest i first among equals, written in ascending i (n <= k: all). The histogram adds are combined
// per warp (__match_any_sync); the counts are the same.
template <class K, class O>
__device__ void topk_radix(int *picks, int n, int k, K key, O out) {
    if (n <= k) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) picks[i] = out(i);
        return;
    }
    __shared__ int hist[256];
    __shared__ unsigned prefix;
    __shared__ int need;
    if (threadIdx.x == 0) prefix = 0, need = k;
    const int lane = threadIdx.x & 31;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const unsigned hi = shift == 24 ? 0u : 0xffffffffu << (shift + 8), pre = prefix;
        for (int c0 = 0; c0 < n; c0 += blockDim.x) {
            const int i = c0 + threadIdx.x;
            const unsigned kv = i < n ? key(i) : 0u;
            const bool act = i < n && (kv & hi) == pre;
            const unsigned am = __ballot_sync(~0u, act);
            if (act) {
                const unsigned b = (kv >> shift) & 255, peers = __match_any_sync(am, b);
                if (lane == __ffs(peers) - 1) atomicAdd(&hist[b], __popc(peers));
            }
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
    topk_place(picks, n, quota, [&](int i) { const unsigned kv = key(i); return kv > T ? 2 : kv == T ? 1 : 0; }, out);
}

// STBL_IDX_TOPK_MB, first launch: segment blockIdx.x (kTopkSeg scores from x * kTopkSeg) of query blockIdx.y's nn[y]
// scores (s + y * lds) when nn[y] > kTopkMbMin: its top min(k, kTopkSeg) by topk_radix, as row indices in ascending order at
// cand + (y * nseg + x) * min(k, kTopkSeg).
__global__ void __launch_bounds__(kTopkSegThreads) k_pf_topk_seg(int *cand, int nseg, const float *s, size_t lds,
                                                                 const int *nn, int k) {
    const int y = blockIdx.y, n = nn[y], s0 = blockIdx.x * kTopkSeg;
    if (n <= kTopkMbMin || s0 >= n) return;
    const float *r = s + (size_t)y * lds + s0;
    topk_radix(cand + ((size_t)y * nseg + blockIdx.x) * min(k, kTopkSeg), min(kTopkSeg, n - s0), k,
               [&](int i) { return fkey(r[i]); }, [&](int i) { return s0 + i; });
}

// Second launch: query blockIdx.x's picks (picks + x * pstride), those of k_pf_index_topk. Past kTopkMbMin scores the top k
// of its segments' picks: each segment holds its own top k, so they hold the row's, in ascending index order (every
// segment but the last has min(k, kTopkSeg) picks, so they are contiguous); otherwise topk_radix over the row.
__global__ void __launch_bounds__(1024) k_pf_topk_merge(int *picks, int pstride, const float *s, size_t lds, const int *nn,
                                                        int k, int offset, const int *cand, int nseg) {
    picks += (size_t)blockIdx.x * pstride, s += (size_t)blockIdx.x * lds;
    const int n = nn[blockIdx.x];
    if (n <= kTopkMbMin) {
        topk_radix(picks, n, k, [&](int i) { return fkey(s[i]); }, [&](int i) { return offset + i; });
        return;
    }
    const int kc = min(k, kTopkSeg), ns = (n + kTopkSeg - 1) / kTopkSeg, m = (ns - 1) * kc + min(kc, n - (ns - 1) * kTopkSeg);
    const int *c = cand + (size_t)blockIdx.x * nseg * kc;
    topk_radix(picks, m, k, [&](int i) { return fkey(s[c[i]]); }, [&](int i) { return offset + c[i]; });
}

}  // namespace

extern "C" {

void stbl_pf_compress_pool(float *out, const float *kv, const float *score, int ratio, int width, int groups, cudaStream_t st) {
    k_pf_compress_pool<<<dim3(GRID(width, 256), groups), 256, 0, st>>>(out, kv, score, ratio, width);
}
void stbl_pf_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps, int n,
                         cudaStream_t st) {
    k_pf_engram_gate<<<dim3(hc, n), 256, 0, st>>>(h, kv, qw, kw, dim, hc, eps, (float)(1.0 / sqrt((double)dim)));
}
void stbl_pf_engram_gate_masked(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps,
                                int n, const uint8_t *skip_mask, cudaStream_t st) {
    k_pf_engram_gate_masked<<<dim3(hc, n), 256, 0, st>>>(h, kv, qw, kw, dim, hc, eps, (float)(1.0 / sqrt((double)dim)), skip_mask);
}
void stbl_pf_index_score(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, int max_n,
                         int heads, int nq, cudaStream_t st) {
    if (max_n <= 0) return;
    k_pf_index_score<<<dim3(GRID(max_n, 256), nq), 256, (size_t)heads * 128 * sizeof(float), st>>>(score, lds, q, k, w, n, heads);
}
void stbl_pf_index_score_q(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, int max_n,
                           int heads, int nq, cudaStream_t st) {
    if (max_n <= 0) return;
    k_pf_index_score_q<<<GRID(max_n, 128), 128, (size_t)heads * 128 * sizeof(float), st>>>(score, lds, q, k, w, n, heads, nq);
}
// Whether max_n keys fill the SMs with k_pf_index_score_q's blocks (one per 128 keys, for all queries; k_pf_index_score has one per 256 keys and
// query): then a key read once is the faster, whether or not the keys stay in L2; with fewer blocks SMs stand idle. sms: the device's, 1 or less
// when it does not say. 8 blocks for 3 SMs is the fewest measured faster: on a DGX Spark (48 SMs, 64 queries of 32 heads) k_pf_index_score_q took
// 3.44, 1.79 and 1.11 of k_pf_index_score's time at 2048, 4096 and 8192 keys (1/3, 2/3 and 4/3 blocks an SM), 0.72, 0.62 and 0.38 at 16384,
// 36864 and 61172.
static bool pf_index_keys_once(int sms, int max_n) {
    constexpr int kBlocks = 8, kSms = 3;
    return sms > 1 && (int64_t)GRID(max_n, 128) * kSms >= (int64_t)sms * kBlocks;
}
void stbl_pf_index_score_pass(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, int max_n,
                              int heads, int nq, cudaStream_t st) {
    if (!pf_index_keys_once(pf_raster_sms(), max_n)) return stbl_pf_index_score(score, lds, q, k, w, n, max_n, heads, nq, st);
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: prefill: the indexer reads each key once for all queries of a launch (%d keys; the same scores; said once)\n", max_n);
    said = true;
    stbl_pf_index_score_q(score, lds, q, k, w, n, max_n, heads, nq, st);
}
// STBL_IDX_TOPK_MB (default 1; 0: off): with rows of more than kTopkMbMin scores possible (lds), the top-k of k_pf_index_topk
// (and of stbl_pf_cand's blocks) runs as k_pf_topk_seg (each kTopkSeg-score segment's top k in its own block) and
// k_pf_topk_merge (the top k of those); the same picks. stbl_pf_index_topk_mode sets it (tests, benchmarks).
static int g_idx_topk_mb = [] {
    const char *e = getenv("STBL_IDX_TOPK_MB");
    return e && e[0] ? atoi(e) : 1;
}();
void stbl_pf_index_topk_mode(int v) { g_idx_topk_mb = v; }
static int *g_pf_cand = nullptr;  // pf_topk's segment picks, kept while models are open (stbl_pf_topk_forget: when the last one closes)
static size_t g_pf_cand_cap = 0;
void stbl_pf_topk_forget(void) {
    if (g_pf_cand) cudaFree(g_pf_cand);
    g_pf_cand = nullptr, g_pf_cand_cap = 0;
}
static void pf_topk(int *picks, int pstride, const float *s, size_t lds, const int *n, int nq, int k, int offset,
                    cudaStream_t st) {
    if (g_idx_topk_mb && lds > (size_t)kTopkMbMin + 8) {
        int *&cand = g_pf_cand;  // the segments' picks [nq][nseg][min(k, kTopkSeg)], grown outside graph captures
        size_t &cap = g_pf_cand_cap;
        const int nseg = (int)((lds + kTopkSeg - 1) / kTopkSeg);
        const size_t need = (size_t)std::max(nq, 64) * nseg * std::min(k, kTopkSeg);
        cudaStreamCaptureStatus cs;
        if (need > cap && cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
            if (cand) cudaFree(cand);  // waits for the launches that read it
            cand = nullptr, cap = 0;
            if (cudaMalloc(&cand, need * sizeof(int)) == cudaSuccess) cap = need;
            else cand = nullptr, (void)cudaGetLastError();
        }
        if (need <= cap) {
            k_pf_topk_seg<<<dim3(nseg, nq), kTopkSegThreads, 0, st>>>(cand, nseg, s, lds, n, k);
            k_pf_topk_merge<<<nq, 1024, 0, st>>>(picks, pstride, s, lds, n, k, offset, cand, nseg);
            return;
        }
    }
    k_pf_index_topk<<<nq, 1024, 0, st>>>(picks, pstride, s, lds, n, k, offset);
}
void stbl_pf_index_topk(int *picks, int pstride, const float *s, size_t lds, const int *n, int nq, int k, int offset,
                        cudaStream_t st) {
    pf_topk(picks, pstride, s, lds, n, nq, k, offset, st);
}
void stbl_pf_cand(uint8_t *keep, size_t ldk, float *bs, size_t ldb, int *nb, int *cpicks, const float *s, size_t lds,
                  const int *n, int max_n, int nq, int block, int blocks, cudaStream_t st) {
    const int max_nb = (max_n + block - 1) / block;
    k_pf_block_max<<<dim3(GRID(max_nb, 256), nq), 256, 0, st>>>(bs, ldb, nb, s, lds, n, block);
    pf_topk(cpicks, blocks, bs, ldb, nb, nq, blocks, 0, st);
    cudaMemsetAsync(keep, 0, ldk * nq, st);
    k_pf_cand_set<<<dim3(GRID(std::min(max_nb, blocks), 256), nq), 256, 0, st>>>(keep, ldk, cpicks, blocks, bs, ldb, nb, blocks);
}
void stbl_pf_cand_mask(float *s, size_t lds, const uint8_t *keep, size_t ldk, const int *n, int max_n, int nq, int block,
                       cudaStream_t st) {
    if (max_n > 0) k_pf_cand_mask<<<dim3(GRID(max_n, 256), nq), 256, 0, st>>>(s, lds, keep, ldk, n, block);
}
void stbl_pf_index_cand(int *picks, int pstride, float *score, size_t lds, const float *q, const float *k, const float *w,
                        const int *n, const int *m, const uint8_t *keep, size_t ldk, int *blist, int *bcnt, int max_l, int nq,
                        int block, int blocks, int heads, int topk, int offset, cudaStream_t st) {
    k_pf_cand_list<<<nq, 1024, 0, st>>>(blist, bcnt, keep, ldk, n, m, block, blocks);
    if (max_l > 0)
        k_pf_index_score_list<<<dim3(GRID(max_l, 256), nq), 256, (size_t)heads * 128 * sizeof(float), st>>>(
            score, lds, q, k, w, n, m, blist, bcnt, block, blocks, heads);
    k_pf_index_topk_list<<<nq, 1024, 0, st>>>(picks, pstride, score, lds, n, m, blist, bcnt, keep, ldk, block, blocks, topk,
                                              offset);
}
// STBL_PF_PARTS i: stbl_pf_index_cand with the list scores on BF16 MMAs (ops/pf_tc.cu); 0 (nothing queued): heads it does not take.
int stbl_pf_index_cand_tc(int *picks, int pstride, float *score, size_t lds, const float *q, const float *k, const float *w, const int *n,
                          const int *m, const uint8_t *keep, size_t ldk, int *blist, int *bcnt, int max_l, int nq, int block, int blocks, int heads,
                          int topk, int offset, cudaStream_t st) {
    if (!stbl_pf_index_tc_ok(heads)) return 0;
    k_pf_cand_list<<<nq, 1024, 0, st>>>(blist, bcnt, keep, ldk, n, m, block, blocks);
    stbl_pf_index_score_list_tc(score, lds, q, k, w, n, m, blist, bcnt, block, blocks, heads, max_l, nq, st);
    k_pf_index_topk_list<<<nq, 1024, 0, st>>>(picks, pstride, score, lds, n, m, blist, bcnt, keep, ldk, block, blocks, topk,
                                              offset);
    return 1;
}

}  // extern "C"
