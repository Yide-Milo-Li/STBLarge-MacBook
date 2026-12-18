// STBL_PF_PARTS w (core/pf_fast.cu kPfpWin2): the layer-wise prefill's exact sparse attention (stbl_pf_sparse_attn, ops/prefill_attn.cu,
// with STBL_PF_SCORES2 2 and 8 heads an output block, its defaults) with the scores by k_pfs3_scores instead of k_pf_scores2: every
// score, and so every output, bit for bit that call's. A compile unit of its own, linked after everything else (Makefile: PF_PARTS_LAST);
// ops/prefill_attn.cu is not changed: its output kernel k_pf_attn_out<R, 8, 2> is in its unit's anonymous namespace, so the same
// source is here as k_pfs3_out (and AttnPf as AttnPf3).
//
// k_pfs3_scores: a block takes 2 neighbouring queries x 8 heads x all their picks (k_pf_scores2: 1 query x 8 heads x 64 picks).
// The window slots first: a slot's row is loaded once for both queries when it is the same row there; then each query's picks,
// two rows a warp at a time. A warp takes one row (lane = lane chain l: values l + 32c), q of the 8 heads transposed in shared
// memory (four 16-byte reads a head, rows padded to 20 floats), the 8 heads' warp trees together (warp_sum8, ops/attn_mqa.cu).
// Each score: chain_l = fma(q[l + 32c], v[l + 32c], .) for c = 0 .. 15 from +0, the butterfly (l, l ^ 16), (l, l ^ 8),
// (l, l ^ 4), (l, l ^ 2), (l, l ^ 1), then s * scale (-inf without a row): k_pf_scores2's sequence (it holds lanes 4t .. 4t + 3
// in thread t and adds the same pairs); IEEE addition is commutative, so which thread holds which side does not matter.
// Measured as a kernel (real shapes, 5 + 5 cells, bit for bit): 1.78x k_pf_scores2 (3,100 -> 1,740 us a launch at nmax 640),
// 73 registers, 40 KiB of shared memory, 2 blocks an SM.
//
// STBL_PF_SCORES3=2 (read once): check: stbl_pf_sparse_attn runs as before, then this kernel into scratch, every score of the call
// compared word for word; a line at exit either way.
#include "ops/common.cuh"
#include "ops/attn_mqa.cuh"

#include <stdio.h>
#include <string.h>

#include <stdexcept>
#include <string>

extern "C" __attribute__((visibility("hidden"))) void stbl_ledger_on_idle(void (*fn)(void));  // core/close_ledger.h

namespace {

// AttnPf of ops/prefill_attn.cu, the same code.
struct AttnPf3 {
    const float *win, *kv2, *kvs;
    const int *picks;
    float *sc;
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
    __device__ float *scores(int z) const { return sc + (size_t)z * kAttnMax; }
};

constexpr int kS3D = 512;  // head width
constexpr int kS3Q = 20;   // a lane's 16 q values of a head, padded
constexpr int kS3QB = 2;   // queries a block
constexpr int kS3QT = kScoreHeads * 32 * kS3Q;
constexpr size_t kS3Smem = (size_t)kS3QB * kS3QT * sizeof(float);  // 40 KiB: no attribute needed

// warp_sum8 of ops/attn_mqa.cu: each xor step adds the pairs warp_sum adds, a lane keeping half of its values and handing the
// other half to its partner; at the end lane l holds the sum of a[l >> 2] in a[0].
__device__ __forceinline__ void s3_warp_sum8(float (&a)[8], int lane) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const bool hi = lane & 16;
        const float send = hi ? a[j] : a[4 + j], keep = hi ? a[4 + j] : a[j];
        a[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const bool hi = lane & 8;
        const float send = hi ? a[j] : a[2 + j], keep = hi ? a[2 + j] : a[j];
        a[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const bool hi = lane & 4;
    const float send = hi ? a[0] : a[1], keep = hi ? a[1] : a[0];
    a[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 2);
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 1);
}

// q of a query's 8 heads (q[h * 512 + i]) into qt [8][32][kS3Q]: q[h][lane + 32c] at c.
__device__ __forceinline__ void s3_stage_q(float *qt, const float *q) {
    for (int i = threadIdx.x; i < kScoreHeads * 128; i += 256) {  // (head h, lane l, quarter j): c = 4j .. 4j + 3
        const int l = i & 31, j = (i >> 5) & 3, h = i >> 7;
        const float *src = q + h * kS3D + l + 128 * j;
        *(float4 *)(qt + (h * 32 + l) * kS3Q + 4 * j) = make_float4(src[0], src[32], src[64], src[96]);
    }
}

// The 8 heads' scores of NP rows (r[k] null: -inf) at picks t .. t + NP - 1 of a query (valid[k]: write it); lane 4h writes head h.
template <int NP>
__device__ __forceinline__ void s3_rows(const float *qt, const float *const (&r)[NP], const bool (&valid)[NP], float *g_sc, int h0, int n_idx,
                                        int t, float scale, int lane) {
    float v[NP][16];
#pragma unroll
    for (int k = 0; k < NP; k++)
#pragma unroll
        for (int c = 0; c < 16; c++) v[k][c] = r[k] ? r[k][lane + 32 * c] : 0.f;
    float a[NP][8];
#pragma unroll
    for (int hh = 0; hh < 8; hh++) {
        const float4 *qp = (const float4 *)(qt + (hh * 32 + lane) * kS3Q);
        float x[NP];
#pragma unroll
        for (int k = 0; k < NP; k++) x[k] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float4 wq = qp[j];
#pragma unroll
            for (int k = 0; k < NP; k++) {
                x[k] = __fmaf_rn(wq.x, v[k][4 * j], x[k]);
                x[k] = __fmaf_rn(wq.y, v[k][4 * j + 1], x[k]);
                x[k] = __fmaf_rn(wq.z, v[k][4 * j + 2], x[k]);
                x[k] = __fmaf_rn(wq.w, v[k][4 * j + 3], x[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < NP; k++) a[k][hh] = x[k];
    }
#pragma unroll
    for (int k = 0; k < NP; k++) s3_warp_sum8(a[k], lane);
    if ((lane & 3) == 0)
#pragma unroll
        for (int k = 0; k < NP; k++)
            if (valid[k]) g_sc[(size_t)(h0 + (lane >> 2)) * n_idx + t + k] = r[k] ? __fmul_rn(a[k][0], scale) : -INFINITY;
}

// Grid (heads / 8, 1, ceil(nq / 2)), 256 threads, kS3Smem bytes: queries 2z, 2z + 1 (< nq) of rows, q + query * qstride.
__global__ void __launch_bounds__(256) k_pfs3_scores(AttnPf3 rows, const float *q, size_t qstride, int nq, float scale) {
    extern __shared__ __align__(16) float s3_qw[];  // [kS3QB][8][32][kS3Q]
    AttnPf3 rq[kS3QB];
    int nidx[kS3QB];
    float *sc[kS3QB];
    const int h0 = blockIdx.x * kScoreHeads, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int wmax = 0;
#pragma unroll
    for (int k = 0; k < kS3QB; k++) {
        const int z = blockIdx.z * kS3QB + k;
        rq[k] = rows;
        if (z < nq) {
            rq[k].at(z);
            nidx[k] = rq[k].count(), sc[k] = rq[k].scores(z), wmax = max(wmax, rq[k].nwin);
            s3_stage_q(s3_qw + k * kS3QT, q + z * qstride + (size_t)h0 * kS3D);
        } else {  // the last block of an odd count: no second query
            rq[k].nwin = 0, nidx[k] = 0, sc[k] = nullptr;
        }
    }
    __syncthreads();
    for (int t = warp; t < wmax; t += 8) {  // window slots
        const float *prev = nullptr;
        bool have = false;
        float v[16];
#pragma unroll
        for (int k = 0; k < kS3QB; k++) {
            if (t >= rq[k].nwin) continue;
            const float *rw = rq[k].row(t);
            if (!have || rw != prev) {
#pragma unroll
                for (int c = 0; c < 16; c++) v[c] = rw ? rw[lane + 32 * c] : 0.f;
                prev = rw, have = true;
            }
            const float *qt = s3_qw + k * kS3QT;
            float a[8];
#pragma unroll
            for (int hh = 0; hh < 8; hh++) {
                const float4 *qp = (const float4 *)(qt + (hh * 32 + lane) * kS3Q);
                float x = 0.f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float4 wq = qp[j];
                    x = __fmaf_rn(wq.x, v[4 * j], x);
                    x = __fmaf_rn(wq.y, v[4 * j + 1], x);
                    x = __fmaf_rn(wq.z, v[4 * j + 2], x);
                    x = __fmaf_rn(wq.w, v[4 * j + 3], x);
                }
                a[hh] = x;
            }
            s3_warp_sum8(a, lane);
            if ((lane & 3) == 0) sc[k][(size_t)(h0 + (lane >> 2)) * nidx[k] + t] = rw ? __fmul_rn(a[0], scale) : -INFINITY;
        }
    }
#pragma unroll
    for (int k = 0; k < kS3QB; k++) {  // each query's picks after its window
        const float *qt = s3_qw + k * kS3QT;
        for (int t = rq[k].nwin + 2 * warp; t < nidx[k]; t += 16) {
            const float *r[2];
            bool valid[2];
#pragma unroll
            for (int j = 0; j < 2; j++) valid[j] = t + j < nidx[k], r[j] = valid[j] ? rq[k].row(t + j) : nullptr;
            s3_rows<2>(qt, r, valid, sc[k], h0, nidx[k], t, scale, lane);
        }
    }
}

// k_pf_attn_out<R, 8, 2> of ops/prefill_attn.cu, the same source (HB = 8 heads a block, DPT = 2 output dims a thread).
template <class R, int HB, int DPT>
__global__ void __launch_bounds__(kAttnDims + 32) k_pfs3_out(float *out, size_t ostride, R rows, const float *sink, int d) {
    extern __shared__ __align__(16) float sm[];
    rows.at(blockIdx.z);
    const int n_idx = rows.count();
    out += blockIdx.z * ostride;
    const float *g_sc = rows.scores(blockIdx.z);
    float *sc = sm;                                         // [head][pick] scores, then exps
    float *pr = sc + HB * n_idx;                            // [listed pick][head] bf16(exp)
    const float **row = (const float **)(pr + HB * n_idx);  // [listed pick] kv row
    int *tl = (int *)(row + n_idx);                         // [listed pick] its index t
    __shared__ float red[HB][2];
    __shared__ int n_list;
    const int h0 = blockIdx.x * HB, lane = threadIdx.x & 31, warp = threadIdx.x / 32, nwarp = blockDim.x / 32;
    for (int t = threadIdx.x; t < HB * n_idx; t += blockDim.x) sc[t] = g_sc[(size_t)h0 * n_idx + t];
    __syncthreads();
    for (int hh = warp; hh < HB; hh += nwarp - 1) {  // the last warp builds the list
        if (warp == nwarp - 1) break;
        const float *s = sc + hh * n_idx;
        float mx = -1e30f;
        for (int t = lane; t < n_idx; t += 32) mx = fmaxf(mx, s[t]);
        mx = warp_max(mx);
        if (lane == 0) red[hh][1] = mx;
    }
    if (warp == nwarp - 1) {
        int base = 0;
        for (int t0 = 0; t0 < n_idx; t0 += 32) {
            const int t = t0 + lane;
            const float *rw = t < n_idx ? rows.row(t) : nullptr;
            const unsigned m = __ballot_sync(0xffffffffu, rw != nullptr);
            if (rw) {
                const int p = base + __popc(m & ((1u << lane) - 1));
                row[p] = rw;
                tl[p] = t;
            }
            base += __popc(m);
        }
        if (lane == 0) n_list = base;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < HB * n_idx; t += blockDim.x) sc[t] = expf(sc[t] - red[t / n_idx][1]);
    __syncthreads();
    const int nl = n_list;
    for (int e = threadIdx.x; e < nl * HB; e += blockDim.x) {
        const int p = e / HB, hh = e % HB;
        pr[e] = bf16r(sc[hh * n_idx + tl[p]]);
    }
    __syncthreads();
    const int i = (blockIdx.y * kAttnDims + threadIdx.x) * DPT;
    float a[HB][DPT] = {};
    if (threadIdx.x >= kAttnDims) {  // the extra warp: the sums of exps
        if (lane < HB) {
            const float *s = sc + lane * n_idx;
            float sum = 0.f;
            for (int t = 0; t < n_idx; t++) sum += s[t];
            red[lane][0] = sum + expf(sink[h0 + lane] - red[lane][1]);
        }
    } else if (i < d) {
        auto ld = [&](int p, float *v) {
            if constexpr (DPT == 2) {
                const float2 t2 = *(const float2 *)(row[p] + i);
                v[0] = t2.x, v[1] = t2.y;
            } else {
                v[0] = row[p][i];
            }
        };
        int p = 0;
        for (; p + 32 <= nl; p += 32) {
            float v[32][DPT];
#pragma unroll
            for (int u = 0; u < 32; u++) ld(p + u, v[u]);
#pragma unroll
            for (int u = 0; u < 32; u++) {
                const float *q = pr + (size_t)(p + u) * HB;
#pragma unroll
                for (int hh = 0; hh < HB; hh++)
#pragma unroll
                    for (int e = 0; e < DPT; e++) a[hh][e] += q[hh] * v[u][e];
            }
        }
        for (; p < nl; p++) {
            float v[DPT];
            ld(p, v);
            const float *q = pr + (size_t)p * HB;
#pragma unroll
            for (int hh = 0; hh < HB; hh++)
#pragma unroll
                for (int e = 0; e < DPT; e++) a[hh][e] += q[hh] * v[e];
        }
    }
    __syncthreads();
    if (threadIdx.x < kAttnDims && i < d)
#pragma unroll
        for (int hh = 0; hh < HB; hh++)
#pragma unroll
            for (int e = 0; e < DPT; e++) out[(size_t)(h0 + hh) * d + i + e] = bf16r(a[hh][e] / red[hh][0]);
}

// check mode: words of query blockIdx.y's heads x count() scores (sc vs scratch, both at query * kAttnMax) whose bits differ, into
// cnt[1]; the words compared into cnt[0].
__global__ void k_pfs3_cmp(AttnPf3 rows, const float *scratch, int heads, unsigned long long *cnt) {
    rows.at(blockIdx.y);
    const int n = heads * rows.count();
    const size_t base = (size_t)blockIdx.y * kAttnMax;
    unsigned long long w = 0, d = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        w++, d += __float_as_uint(rows.sc[base + i]) != __float_as_uint(scratch[base + i]);
    if (w) atomicAdd(&cnt[0], w);
    if (d) atomicAdd(&cnt[1], d);
}

struct S3State {
    long long calls = 0, taken = 0, unchecked = 0;
    unsigned long long words = 0, differ = 0;
    float *scratch = nullptr;  // check mode's (freed when no model is open)
    size_t scratch_n = 0;
    unsigned long long *cnt = nullptr;
    int mode = -1, printed = 0;
    size_t granted = 0;  // k_pfs3_out's dynamic shared memory granted so far
} g_s3;

void s3_exit_line() {
    if (g_s3.mode == 2)
        fprintf(stderr, "stbl: STBL_PF_SCORES3=2: calls %lld, checked %lld; words %llu, differ %llu, unchecked calls %lld\n", g_s3.calls, g_s3.taken,
                g_s3.words, g_s3.differ, g_s3.unchecked);
    else
        fprintf(stderr, "stbl: STBL_PF_PARTS w: calls %lld, new scores kernel %lld, as before %lld\n", g_s3.calls, g_s3.taken, g_s3.calls - g_s3.taken);
}
void s3_idle() {
    if (g_s3.scratch) cudaFree(g_s3.scratch);
    if (g_s3.cnt) cudaFree(g_s3.cnt);
    g_s3.scratch = nullptr, g_s3.scratch_n = 0, g_s3.cnt = nullptr;
}

AttnPf3 s3_rows_of(const float *win, int w, const float *kv2, const float *kvs, const int *picks, int pstride, int ktop, int ratio, int first, int z0,
                   int d, float *sc) {
    AttnPf3 r{};
    r.win = win, r.kv2 = kv2, r.kvs = kvs, r.picks = picks, r.sc = sc;
    r.w = w, r.first = first, r.z0 = z0, r.ktop = ktop, r.ratio = ratio, r.pstride = pstride, r.d = d;
    return r;
}

// The existing path's output kernel would be k_pf_attn_out<AttnPf, 8, 2>: STBL_PF_SCORES2 (default 2) at 2 and STBL_PF_HB not 16.
bool s3_default_path() {
    static const bool ok = [] {
        const char *s = getenv("STBL_PF_SCORES2"), *h = getenv("STBL_PF_HB");
        return (!(s && s[0]) || atoi(s) == 2) && !(h && h[0] && atoi(h) == 16);
    }();
    return ok;
}

}  // namespace

extern "C" {

// stbl_pf_sparse_attn's arguments: 1 = done here (its scores by k_pfs3_scores, its output by the same kernel as there); 0 = not taken
// (nothing queued: the caller runs stbl_pf_sparse_attn). Taken when d == 512, heads a multiple of 8, nq >= 1 and the existing path
// would run k_pf_scores2 and k_pf_attn_out<AttnPf, 8, 2>. Check mode (STBL_PF_SCORES3=2) runs stbl_pf_sparse_attn here and compares.
int stbl_pf_sparse_attn3(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs, const int *picks, int pstride,
                         int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d, float scale, float *sc,
                         cudaStream_t st) {
    if (g_s3.mode < 0) {
        const char *e = getenv("STBL_PF_SCORES3");
        g_s3.mode = e && !strcmp(e, "2") ? 2 : 1;
        atexit(s3_exit_line);
    }
    g_s3.calls++;
    if (d != kS3D || heads % kScoreHeads || nq < 1 || !s3_default_path() || d % (2 * kAttnDims)) return 0;
    g_s3.taken++;
    const size_t qd = (size_t)heads * d;
    const AttnPf3 rows = s3_rows_of(win, w, kv2, kvs, picks, pstride, ktop, ratio, first, z0, d, sc);
    if (g_s3.mode == 2) {
        stbl_pf_sparse_attn(out, q, win, w, kv2, kvs, picks, pstride, ktop, ratio, first, z0, nq, n_idx_max, sink, heads, d, scale, sc, st);
        const size_t need = (size_t)nq * kAttnMax;
        if (need > g_s3.scratch_n) {
            if (g_s3.scratch) cudaFree(g_s3.scratch);
            g_s3.scratch = nullptr, g_s3.scratch_n = 0;
            if (cudaMalloc(&g_s3.scratch, need * sizeof(float)) != cudaSuccess) {
                g_s3.scratch = nullptr, g_s3.unchecked++;
                cudaGetLastError();
                return 1;
            }
            g_s3.scratch_n = need;
            stbl_ledger_on_idle(s3_idle);
        }
        if (!g_s3.cnt && cudaMalloc(&g_s3.cnt, 2 * sizeof(unsigned long long)) != cudaSuccess) {
            g_s3.cnt = nullptr, g_s3.unchecked++;
            cudaGetLastError();
            return 1;
        }
        cudaMemsetAsync(g_s3.cnt, 0, 2 * sizeof(unsigned long long), st);
        k_pfs3_scores<<<dim3(heads / kScoreHeads, 1, GRID(nq, kS3QB)), 256, kS3Smem, st>>>(
            s3_rows_of(win, w, kv2, kvs, picks, pstride, ktop, ratio, first, z0, d, g_s3.scratch), q + z0 * qd, qd, nq, scale);
        k_pfs3_cmp<<<dim3(8, nq), 256, 0, st>>>(rows, g_s3.scratch, heads, g_s3.cnt);
        unsigned long long c[2] = {0, 0};
        if (cudaMemcpyAsync(c, g_s3.cnt, sizeof c, cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
            g_s3.unchecked++;
            cudaGetLastError();
            return 1;
        }
        g_s3.words += c[0], g_s3.differ += c[1];
        if (c[1] && g_s3.printed < 5) {
            g_s3.printed++;
            fprintf(stderr, "stbl: STBL_PF_SCORES3=2: differ: call %lld (first %d, z0 %d, queries %d, ratio %d): %llu of %llu scores\n", g_s3.calls, first,
                    z0, nq, ratio, c[1], c[0]);
        }
        return 1;
    }
    k_pfs3_scores<<<dim3(heads / kScoreHeads, 1, GRID(nq, kS3QB)), 256, kS3Smem, st>>>(rows, q + z0 * qd, qd, nq, scale);
    const size_t smem = (size_t)n_idx_max * (8 * 4 * 2 + 8 + 4);
    if (smem > g_s3.granted) {  // as ops/prefill_attn.cu pf_attn_grant
        if (cudaFuncSetAttribute(k_pfs3_out<AttnPf3, 8, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("sparse attention prefill: " + std::to_string(smem) +
                                     " bytes of dynamic shared memory a block were not granted (more rows a query than the device holds)");
        }
        g_s3.granted = smem;
    }
    k_pfs3_out<AttnPf3, 8, 2><<<dim3(heads / 8, d / (2 * kAttnDims), nq), kAttnDims + 32, smem, st>>>(out + z0 * qd, qd, rows, sink, d);
    return 1;
}

}  // extern "C"
