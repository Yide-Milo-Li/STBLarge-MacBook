// STBL_PF_PARTS Z (core/prefill_pass.cu pf_ced_mode; DeepSeek-V4.1 prefill_dense.cu pf_front): the sparse attention of the prefill's rows in a
// truncated layer, the window cut at a floor position -- a window row before it adds nothing (its score -inf, its exp 0, not in the sum), as
// for a pick of -1. The rows as stbl_pf_sparse_attn's (ops/prefill_attn.cu AttnPf: the FP32 window ring, compressed rows and pass rows), the
// arithmetic as its kernels': FP32 dot products times the scale, each head's exps of score less its maximum added in index order with the
// sink's, the exps rounded to BF16 before the value products added over the rows in index order, the output rounded to BF16. A compile unit
// of its own, linked after everything else (Makefile PF_PARTS_LAST); nothing calls it unless Z is on.
#include "ops/common.cuh"

namespace {

constexpr int kZHeads = 8;    // heads a block (one query row a block)
constexpr int kZMax = 640;    // rows a query at most (window 128 + 512 picks)
constexpr int kZThreads = 256;

struct ZRows {
    const float *win, *kv2, *kvs;
    const int *picks;
    int w, first, z0, ktop, ratio, pstride, d, floor;
    int pos, nwin, npick;
    const int *pk;
    __device__ void at(int z) {
        pos = first + z0 + z;
        nwin = min(w, pos + 1);
        npick = ratio ? min(ktop, (pos + 1) / ratio) : 0;
        pk = picks + (size_t)(z0 + z) * pstride;
    }
    __device__ const float *slot(int s) const {  // window slot s: position p (ring slot s before the pass), none before the floor
        const int p = pos - (pos - s) % w;
        return p < floor ? nullptr : p >= first ? kvs + (size_t)(p - first) * d : win + (size_t)s * d;
    }
    __device__ const float *row(int t) const {
        if (t < nwin) return slot(t);
        const int r = pk[t - nwin];
        return r < 0 ? nullptr : r < w ? slot(r) : kv2 + (size_t)(r - w) * d;
    }
};

// Block (head group blockIdx.x, query blockIdx.y): q [kZHeads][d], scores then exps [kZHeads][n], the heads' sums [kZHeads], row pointers [n]
// in shared memory.
__global__ void __launch_bounds__(kZThreads) k_pfz_attn(float *out, size_t ostride, ZRows rows, const float *q, size_t qstride, const float *sink,
                                                         float scale) {
    pdl_wait();
    extern __shared__ __align__(16) float zs[];
    rows.at(blockIdx.y);
    const int n = rows.nwin + rows.npick, d = rows.d, h0 = blockIdx.x * kZHeads, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float *qs = zs, *sc = qs + kZHeads * d, *red = sc + kZHeads * n;
    const float **rp = (const float **)(red + kZHeads);
    q += blockIdx.y * qstride + (size_t)h0 * d;
    out += blockIdx.y * ostride + (size_t)h0 * d;
    for (int i = threadIdx.x; i < kZHeads * d; i += kZThreads) qs[i] = q[i];
    for (int t = threadIdx.x; t < n; t += kZThreads) rp[t] = rows.row(t);
    __syncthreads();
    for (int t = warp; t < n; t += kZThreads / 32) {  // a row's values loaded once, dotted with each head's q
        const float *r = rp[t];
        float v[16];  // d <= 512
#pragma unroll
        for (int c = 0; c < 16; c++) v[c] = r && lane + c * 32 < d ? r[lane + c * 32] : 0.f;
        for (int hh = 0; hh < kZHeads; hh++) {
            float a = 0.f;
#pragma unroll
            for (int c = 0; c < 16; c++)
                if (lane + c * 32 < d) a += qs[hh * d + lane + c * 32] * v[c];
            a = warp_sum(a);
            if (lane == 0) sc[hh * n + t] = r ? a * scale : -INFINITY;
        }
    }
    __syncthreads();
    if (warp < kZHeads) {  // warp hh: head hh's maximum, exps, their sum in index order with the sink's, the exps rounded to BF16
        float *s = sc + warp * n;
        float mx = -1e30f;
        for (int t = lane; t < n; t += 32) mx = fmaxf(mx, s[t]);
        mx = warp_max(mx);
        for (int t = lane; t < n; t += 32) s[t] = expf(s[t] - mx);
        __syncwarp();
        if (lane == 0) {
            float sum = 0.f;
            for (int t = 0; t < n; t++) sum += s[t];
            red[warp] = sum + expf(sink[h0 + warp] - mx);
        }
        __syncwarp();
        for (int t = lane; t < n; t += 32) s[t] = bf16r(s[t]);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += kZThreads) {  // each output dim over the rows in index order
        float a[kZHeads] = {};
        for (int t = 0; t < n; t++) {
            if (!rp[t]) continue;
            const float v = rp[t][i];
#pragma unroll
            for (int hh = 0; hh < kZHeads; hh++) a[hh] += sc[hh * n + t] * v;
        }
#pragma unroll
        for (int hh = 0; hh < kZHeads; hh++) out[(size_t)hh * d + i] = bf16r(a[hh] / red[hh]);
    }
}

}  // namespace

extern "C" {

// stbl_pf_sparse_attn's arguments (kernels.h) and the floor position: rows z0 .. z0 + nq - 1 of the pass at positions first + z0 .., their window
// rows before floor left out. 1 queued; 0 (nothing queued) for a shape it does not take (d > 512 or not a multiple of 32, heads not a
// multiple of 8, more than 640 rows a query, more than 48 KiB of shared memory).
int stbl_pf_attn_floor(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs, const int *picks, int pstride, int ktop,
                       int ratio, int first, int z0, int nq, int n_idx_max, int floor, const float *sink, int heads, int d, float scale, float *sc,
                       cudaStream_t st) {
    (void)sc;
    const size_t smem = ((size_t)kZHeads * d + (size_t)kZHeads * n_idx_max + kZHeads) * 4 + (size_t)n_idx_max * sizeof(void *);
    if (d > 512 || d % 32 || heads % kZHeads || n_idx_max > kZMax || smem > 48 * 1024) return 0;
    if (nq <= 0) return 1;
    const ZRows rows{win, kv2, kvs, picks, w, first, z0, ktop, ratio, pstride, d, floor};
    const size_t qd = (size_t)heads * d;
#if defined(ES_EMU) && !defined(__CUDA_ARCH__)  // (the Mac CPU emulation, exactsum-1130/mac/emu/emu.h)
    es_emu_launch(dim3(heads / kZHeads, nq), dim3(kZThreads), [&] { k_pfz_attn(out + z0 * qd, qd, rows, q + z0 * qd, qd, sink, scale); });
#else
    k_pfz_attn<<<dim3(heads / kZHeads, nq), kZThreads, smem, st>>>(out + z0 * qd, qd, rows, q + z0 * qd, qd, sink, scale);
#endif
    return 1;
}

}  // extern "C"
