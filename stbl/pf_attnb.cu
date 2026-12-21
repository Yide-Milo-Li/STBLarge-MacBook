// The layer-wise prefill's absorbed-MLA attention (ops/attn_mla.cu's kernels) for a run of many positions at once: what the decode
// kernels do per forward of kMaxPos (8) positions. A compile unit of its own, linked last; Hy4-flash's prefill fronts call it
// (models/hy_v4_flash/prefill_run.cu).
//
//   k_pf_topk_xb, one block per query of the run in one launch, is ops/topk.cu's k_index_topk (the same code: a 4-pass radix select of
//     the k-th largest key, then one ordered pass; ties to the lower index, ascending) on score row b of the run, its count from the
//     position: n = q / ratio, nothing written when q < qmin. The picks are a function of the row and n alone, so they are the same
//     whichever launch computes them.
//   k_pf_qab_xb (k_q_absorb_v: qa[j][h][c] = the fmaf chain over d = 0 .. nope - 1 of q[j][h][d] * w[h][d][c] from +0, the rope columns
//     copied) and k_pf_vup_xb (k_attn_vup_gate_v: lane l of a warp the chain over the columns c = l + 32 t, t ascending, from +0;
//     warp_sum; bf16r; times the BF16 sigmoid of the gate, bf16r). Each output's operands, operations and their order are the decode
//     kernel's; which thread computes it and how many positions share a read of the weights differ. Nothing depends on the launch (no
//     per-launch scale, maximum or norm).
#include "ops/common.cuh"
#include "ops/topk.cuh"
#include "kernels.h"

namespace {

// ---- the top-k of many queries ----
// k_index_topk on row blockIdx.x (s + b * lds, picks + b * ldp) with n from the position q = pos0 + b.
__global__ void k_pf_topk_xb(int *picks_all, int ldp, const float *s_all, size_t lds, int pos0, int ratio, int qmin, int k) {
    pdl_wait();
    const int q = pos0 + (int)blockIdx.x, n = q / ratio, offset = 0;
    if (q < qmin || n <= 0) return;
    int *picks = picks_all + (size_t)blockIdx.x * ldp;
    const float *s = s_all + (size_t)blockIdx.x * lds;
    if (n <= k) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) picks[i] = offset + i;
        return;
    }
    __shared__ int hist[256], wg[32], we[32];
    __shared__ unsigned prefix;  // key bits fixed so far
    __shared__ int need;         // picks still wanted among the keys with that prefix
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
    int base_g = 0, base_e = 0;  // larger / equal keys before this chunk (every thread keeps the same count)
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

// ---- q_absorb ----
// Block = head blockIdx.z, columns c0 .. c0 + 63 (blockIdx.y), positions p0 .. p0 + 63 (blockIdx.x); thread t the columns
// c0 + 4 (t % 16) .. + 3 of the positions p0 + 4 (t / 16) .. + 3. Per stage of 32 values of d: the weights [32][64] (BF16 as they
// are) and the queries [32][64 positions] in shared memory; acc = fmaf(q, w, acc) for d in order from +0, as k_q_absorb_v.
constexpr int kQxC = 64, kQxP = 64, kQxD = 32;
__global__ void __launch_bounds__(256) k_pf_qab_xb(float *qa, const float *q, const uint16_t *kvb, int n, int heads, int nope, int rope,
                                                   int vdim, int rank) {
    __shared__ __align__(16) uint16_t ws[kQxD][kQxC];
    __shared__ __align__(16) float qs[kQxD][kQxP];
    const int t = threadIdx.x, p0 = blockIdx.x * kQxP, c0 = blockIdx.y * kQxC, h = blockIdx.z;
    const int cq = t & 15, pq = t >> 4, qk = nope + rope, la = rank + rope;
    pdl_wait();
    float acc[4][4];
#pragma unroll
    for (int p = 0; p < 4; p++)
#pragma unroll
        for (int c = 0; c < 4; c++) acc[p][c] = 0.f;
    for (int d0 = 0; d0 < nope; d0 += kQxD) {
        {  // weights: row d0 + t / 8, columns c0 + (t % 8) * 8 .. + 7
            const int d = t >> 3, cc = (t & 7) * 8;
            *reinterpret_cast<uint4 *>(&ws[d][cc]) =
                *reinterpret_cast<const uint4 *>(kvb + ((size_t)h * (nope + vdim) + d0 + d) * rank + c0 + cc);
        }
        {  // queries: position p0 + t / 4, values d0 + (t % 4) * 8 .. + 7
            const int pp = t >> 2, dd = (t & 3) * 8, j = p0 + pp;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
            if (j < n) {
                const float4 *src = reinterpret_cast<const float4 *>(q + ((size_t)j * heads + h) * qk + d0 + dd);
                a = src[0], b = src[1];
            }
            qs[dd + 0][pp] = a.x, qs[dd + 1][pp] = a.y, qs[dd + 2][pp] = a.z, qs[dd + 3][pp] = a.w;
            qs[dd + 4][pp] = b.x, qs[dd + 5][pp] = b.y, qs[dd + 6][pp] = b.z, qs[dd + 7][pp] = b.w;
        }
        __syncthreads();
#pragma unroll 4
        for (int d = 0; d < kQxD; d++) {
            const uint2 wv = *reinterpret_cast<const uint2 *>(&ws[d][4 * cq]);
            const float w[4] = {__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u), __uint_as_float(wv.y << 16),
                                __uint_as_float(wv.y & 0xffff0000u)};
            const float4 qv = *reinterpret_cast<const float4 *>(&qs[d][4 * pq]);
            const float qq[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
            for (int p = 0; p < 4; p++)
#pragma unroll
                for (int c = 0; c < 4; c++) acc[p][c] = fmaf(qq[p], w[c], acc[p][c]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int p = 0; p < 4; p++) {
        const int j = p0 + 4 * pq + p;
        if (j < n) *reinterpret_cast<float4 *>(qa + ((size_t)j * heads + h) * la + c0 + 4 * cq) = make_float4(acc[p][0], acc[p][1], acc[p][2], acc[p][3]);
    }
    if (blockIdx.y == 0)  // the rope columns as they are
        for (int i = t; i < kQxP * rope; i += 256) {
            const int j = p0 + i / rope, r = i % rope;
            if (j < n) qa[((size_t)j * heads + h) * la + rank + r] = q[((size_t)j * heads + h) * qk + nope + r];
        }
}

// ---- the value up-projection times the gate ----
// Block = head blockIdx.z, rows v0 .. v0 + 31 (blockIdx.y; warp w the rows v0 + 4w .. + 3), positions p0 .. p0 + 63 (blockIdx.x) in
// passes of 8. Lane l holds the rows' weights at the columns c = l + 32 t (t = 0 .. 15) in registers (read before pdl_wait: weights
// only); a pass stages its positions' olat rows in shared memory. Position j's olat row (head h) at olat + (j / 8) * ogs +
// (j % 8) * ors + h * 512 (the decode kernel's [j][heads][512] within a group of 8). Per output the chain over t from +0, warp_sum,
// the gate and the roundings of k_attn_vup_gate_v.
constexpr int kVxR = 4, kVxRank = 512, kVxP = 8, kVxPos = 64;
__device__ __forceinline__ float bfw(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__global__ void __launch_bounds__(256) k_pf_vup_xb(float *out, const float *olat, size_t ogs, size_t ors, const uint16_t *kvb, const float *gate,
                                                   int n, int heads, int nope, int vdim) {
    __shared__ __align__(16) float os[kVxP][kVxRank];
    const int p0 = blockIdx.x * kVxPos, h = blockIdx.z, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v0 = blockIdx.y * 32 + w * kVxR;
    float wf[kVxR][16];
    {
        const uint16_t *wr = kvb + ((size_t)h * (nope + vdim) + nope + v0) * kVxRank + lane;
#pragma unroll
        for (int rr = 0; rr < kVxR; rr++)
#pragma unroll
            for (int t = 0; t < 16; t++) wf[rr][t] = bfw(__ldcs(wr + (size_t)rr * kVxRank + 32 * t));
    }
    pdl_wait();
    const int pend = min(n, p0 + kVxPos);
    for (int j0 = p0; j0 < pend; j0 += kVxP) {
        const int np = min(kVxP, pend - j0);
        __syncthreads();  // the previous pass is done with os
        for (int i = threadIdx.x; i < kVxP * kVxRank; i += 256) {
            const int jj = i / kVxRank, c = i % kVxRank, j = j0 + jj;
            os[jj][c] = jj < np ? olat[(size_t)(j >> 3) * ogs + (size_t)(j & 7) * ors + (size_t)h * kVxRank + c] : 0.f;
        }
        __syncthreads();
        float acc[kVxR][kVxP];
#pragma unroll
        for (int rr = 0; rr < kVxR; rr++)
#pragma unroll
            for (int jj = 0; jj < kVxP; jj++) acc[rr][jj] = 0.f;
#pragma unroll
        for (int t = 0; t < 16; t++) {
            const int c = lane + 32 * t;
#pragma unroll
            for (int jj = 0; jj < kVxP; jj++) {
                const float o = os[jj][c];
#pragma unroll
                for (int rr = 0; rr < kVxR; rr++) acc[rr][jj] = fmaf(o, wf[rr][t], acc[rr][jj]);
            }
        }
#pragma unroll
        for (int jj = 0; jj < kVxP; jj++) {
            if (jj >= np) break;
#pragma unroll
            for (int rr = 0; rr < kVxR; rr++) {
                const float a = warp_sum(acc[rr][jj]);
                if (lane == 0) {
                    const size_t at = (size_t)(j0 + jj) * heads * vdim + (size_t)h * vdim + v0 + rr;
                    if (!gate) {  // no output gate (GLM-5.3-Flash): the attention output as it is
                        out[at] = bf16r(a);
                        continue;
                    }
                    const float g = bf16r(1.f / (1.f + expf(-gate[at])));
                    out[at] = bf16r(__fmul_rn(bf16r(a), g));
                }
            }
        }
    }
}

}  // namespace

extern "C" {

// Whether k_pf_qab_xb / k_pf_vup_xb take the shape: what stbl_hy_q_absorb / stbl_hy_attn_vup_gate give their _v kernels, and this file's tiles.
int stbl_pf_kvb_ok(const void *kvb, int nope, int rope, int vdim, int rank) {
    return !kernels_old() && rank == kVxRank && nope % kQxD == 0 && nope <= 256 && vdim % 32 == 0 && rope >= 0 && (rank + rope) % 4 == 0 &&
           (nope + rope) % 4 == 0 && !((uintptr_t)kvb & 15);
}
void stbl_pf_qab_xb(float *qa, const float *q, const void *kvb, int n, int heads, int nope, int rope, int vdim, int rank, cudaStream_t st) {
    if (n > 0) launch(k_pf_qab_xb, dim3(GRID(n, kQxP), rank / kQxC, heads), 256, 0, st, qa, q, (const uint16_t *)kvb, n, heads, nope, rope, vdim, rank);
}
void stbl_pf_vup_xb(float *out, const float *olat, size_t ogs, size_t ors, const void *kvb, const float *gate, int n, int heads, int nope, int vdim,
                    cudaStream_t st) {
    if (n > 0) launch(k_pf_vup_xb, dim3(GRID(n, kVxPos), vdim / 32, heads), 256, 0, st, out, olat, ogs, ors, (const uint16_t *)kvb, gate, n, heads, nope, vdim);
}
void stbl_pf_topk_xb(int *picks, int ldp, const float *s, size_t lds, int pos0, int nq, int ratio, int qmin, int k, cudaStream_t st) {
    if (nq > 0) launch(k_pf_topk_xb, nq, 1024, 0, st, picks, ldp, s, lds, pos0, ratio, qmin, k);
}

}  // extern "C"
