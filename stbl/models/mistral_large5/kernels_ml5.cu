// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// NemoChonk-Nano-95B-A7B-Preview's kernels (the mistral_large5 recipe): the wide residual's reads and writes, MXFP8 activation
// quantization, the clamped squared ReLU, Gated DeltaProduct (convolution, records, recurrence, gated norm), the sparse MQA with
// its fp8 cache and DSA indexer, the routed experts' MXFP4 products, and the layer-wise prefill's forms of these (products on many
// columns, the committed recurrence; each output bit for bit the decode path's). The rounding points are those of the official's
// arithmetic as ref/run_ref_nemochonk.py writes it out (Mistral's vLLM fork, MistralLarge5ForCausalLM); sums of many terms are
// added in this file's own order. A compile unit.
#include "models/mistral_large5/kernels.h"
#include "ops/common.cuh"

namespace {

constexpr int kH = 24, kK = 128, kV = 64, kN = 3;        // GDP heads, key dim, value dim, Householder steps
constexpr int kRec = kN * kK + kN * kV + 1 + kN;          // a head's record: keys [3][128], values [3][64], decay, betas [3]
constexpr int kC = kH * kK + kH * kN * kK + kH * kN * kV;  // the convolution's channels (q | k | v): 16896
constexpr int kAH = 16, kAD = 256;                        // attention heads, head dim
constexpr int kIH = 4, kID = 128, kIRow = 132;            // indexer heads, dim; an index key row (codes, scale, padding)

__device__ __forceinline__ float sigmoid_t(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }  // torch's sigmoid
__device__ __forceinline__ float silu_t(float x) { return __fdiv_rn(x, __fadd_rn(1.f, expf(-x))); }        // torch's silu

// The E8M0 exponent of an MXFP8 block: amax / 448 rounded up to a power of two by its bits (exponent + (mantissa != 0)),
// clamped to [0, 254] (ML5/wide_residual.py:84-112; the amax floor is 0).
__device__ __forceinline__ int mx_exp(float amax) {
    const uint32_t b = __float_as_uint(__fdiv_rn(amax, 448.f));
    const int e = (int)((b >> 23) & 0xff) + ((b & 0x7fffffu) != 0);
    return min(e, 254);
}
// One value of an MXFP8 block of exponent e, quantized and dequantized (exact in fp32).
__device__ __forceinline__ float mx_qdq(float v, int e) {
    const float q = e4m3_round(fminf(fmaxf(v * scalbnf(1.f, 127 - e), -448.f), 448.f));
    return q * scalbnf(1.f, e - 127);
}
// The fp8 cache's and the indexer's power-of-two scale: amax / 448 rounded up by its bits, (bits + 0x7FFFFF) & 0x7F800000.
__device__ __forceinline__ float pow2_up(float amax) {
    return __uint_as_float((__float_as_uint(__fdiv_rn(amax, 448.f)) + 0x7fffffu) & 0x7f800000u);
}
__device__ __forceinline__ float fp8_code(float v, float sc) {  // e4m3(clamp(v / sc)) as fp32 (sc 0: 0)
    const float inv = sc == 0.f ? 0.f : __fdiv_rn(1.f, sc);
    return e4m3_round(fminf(fmaxf(__fmul_rn(v, inv), -448.f), 448.f));
}

// Block sum / max of blockDim.x (a multiple of 32, at most 1024) threads; every thread gets the same total.
__device__ __forceinline__ float block_sum(float v, float *sh) {
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t += sh[i];
    return t;
}
__device__ __forceinline__ float block_max(float v, float *sh) {
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float t = sh[0];
    for (int i = 1; i < nw; i++) t = fmaxf(t, sh[i]);
    return t;
}

__global__ void k_mx_weight(uint16_t *w, const float *qs, int rows, int k) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * k) return;
    const size_t r = i / k, c = i % k;
    const float s = qs[r * (k / 32) + c / 32];
    const float v = __uint_as_float((uint32_t)w[i] << 16);
    const float q = e4m3_round(fminf(fmaxf(__fdiv_rn(v, s), -448.f), 448.f)) * s;
    w[i] = __bfloat16_as_ushort(__float2bfloat16_rn(q));
}

// block j: 256 threads over D
__global__ void k_read(float *out, const float *S, Ml5F3 f, const float *w, float eps, int D) {
    pdl_wait();
    __shared__ float sh[32];
    const int j = blockIdx.x;
    const float *s = S + (size_t)j * 3 * D;
    float *o = out + (size_t)j * D;
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float mix = 0.f;
        for (int t = 0; t < 3; t++) mix = __fmaf_rn(f.v[t], s[(size_t)t * D + d], mix);  // products exact (BF16 x BF16)
        const float x = bf16r(mix);
        o[d] = x;
        ss = __fmaf_rn(x, x, ss);
    }
    const float var = __fdiv_rn(block_sum(ss, sh), (float)D);
    const float r = rsqrtf(__fadd_rn(var, eps));
    for (int d = threadIdx.x; d < D; d += blockDim.x) o[d] = bf16r(__fmul_rn(__fmul_rn(o[d], r), w[d]));
}

__global__ void k_write(float *S, const float *u, Ml5F3 wr, Ml5F3 ret, int D, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * D) return;
    const int j = i / D, d = i % D;
    const float x = u[i];
    for (int t = 0; t < 3; t++) {
        float *p = S + ((size_t)j * 3 + t) * D + d;
        *p = bf16r(__fadd_rn(__fmul_rn(x, wr.v[t]), __fmul_rn(*p, ret.v[t])));
    }
}

// a warp per block of 32
__global__ void k_qdq(float *dst, const float *src, int count) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i - (threadIdx.x & 31) >= count) return;
    const float v = i < count ? src[i] : 0.f;
    const int e = mx_exp(warp_max(fabsf(v)));
    if (i < count) dst[i] = mx_qdq(v, e);
}

// a warp per 32 values of a row (inter % 32 == 0)
__global__ void k_act(float *dst, int ds, const float *src, int ss, int inter, int cnt, int q) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt * inter) return;
    const int c = i / inter, x = i % inter;
    const float h = src[(size_t)c * ss + x];
    const float t = fmaxf(__fmul_rn(16.f, tanhf(__fmul_rn(h, 0.0625f))), 0.f);
    float a = bf16r(__fmul_rn(t, t));
    if (q) a = mx_qdq(a, mx_exp(warp_max(fabsf(a))));
    dst[(size_t)c * ds + x] = a;
}

// thread per channel; window x_{p-3} .. x_p (tap 3 the current position), x_{<0} = 0
__global__ void k_gdp_conv(float *out, float *ring, const float *g, int ldg, const float *w, const int *dv, int C, int R, int n) {
    pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int pos0 = dv[0];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    auto at = [&](int q) -> float {
        if (q < 0) return 0.f;
        if (q < pos0) return ring[(size_t)(q % R) * C + c];
        return g[(size_t)(q - pos0) * ldg + c];
    };
    for (int j = 0; j < n; j++) {
        const int p = pos0 + j;
        float a = __fmul_rn(at(p - 3), w0);
        a = __fadd_rn(a, __fmul_rn(at(p - 2), w1));
        a = __fadd_rn(a, __fmul_rn(at(p - 1), w2));
        a = __fadd_rn(a, __fmul_rn(at(p), w3));
        out[(size_t)j * C + c] = bf16r(silu_t(a));
    }
    for (int j = 0; j < n; j++) ring[(size_t)((pos0 + j) % R) * C + c] = g[(size_t)j * ldg + c];
}

// block (head, position), 128 threads: the record and the query
__global__ void k_gdp_prep(float *rec0, float *rec1, float *qn, const float *conv, const float *ab, int ldg, const float *A_log,
                           const float *dt_bias, const int *dv) {
    pdl_wait();
    __shared__ float sh[32];
    const int h = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    float *rec = (dv[2] ? rec0 : rec1) + ((size_t)j * kH + h) * kRec;
    const float *c = conv + (size_t)j * kC;
    for (int i = 0; i < kN; i++) {
        const float k = c[kH * kK + (h * kN + i) * kK + t];
        const float nrm = __fsqrt_rn(__fadd_rn(block_sum(__fmul_rn(k, k), sh), 1e-6f));
        rec[i * kK + t] = __fdiv_rn(k, nrm);
        if (t < kV) rec[kN * kK + i * kV + t] = c[kH * kK + kH * kN * kK + (h * kN + i) * kV + t];
    }
    const float q = c[h * kK + t];
    const float nq = __fsqrt_rn(__fadd_rn(block_sum(__fmul_rn(q, q), sh), 1e-6f));
    qn[((size_t)j * kH + h) * kK + t] = __fmul_rn(__fdiv_rn(q, nq), 0.08838834764831845f);
    const float *a = ab + (size_t)j * ldg;
    if (t == 0) {  // g = -exp(A_log) softplus(a + dt_bias) (threshold 20); the decay exp(g)
        const float x = __fadd_rn(a[h], dt_bias[h]);
        const float sp = x > 20.f ? x : log1pf(expf(x));
        rec[kN * kK + kN * kV] = expf(__fmul_rn(-expf(A_log[h]), sp));
    } else if (t <= kN) {
        rec[kN * kK + kN * kV + t] = sigmoid_t(a[kH + h * kN + t - 1]);
    }
}

// block (head, 8 value rows), a warp per row; lane holds the row's columns lane + 32 e. The layer-wise prefill's form (PF): the
// new positions' records from rpf, and the state after them written back (committed).
template <bool PF>
__global__ void __launch_bounds__(256) k_gdp_rec(float *S, const float *rec0, const float *rec1, const float *qn, float *o,
                                                 const int *dv, int n, const float *rpf) {
    pdl_wait();
    const int h = blockIdx.x, lane = threadIdx.x & 31, vr = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int fold = dv[1], par = dv[2];
    const float *rold = par ? rec1 : rec0, *rnew = PF ? rpf : par ? rec0 : rec1;
    float *Sr = S + ((size_t)h * kV + vr) * kK;
    float s[4];
#pragma unroll
    for (int e = 0; e < 4; e++) s[e] = Sr[lane + 32 * e];
    auto step = [&](const float *r) {
        const float decay = r[kN * kK + kN * kV];
#pragma unroll
        for (int e = 0; e < 4; e++) s[e] = __fmul_rn(s[e], decay);
        for (int i = 0; i < kN; i++) {
            const float *kk = r + i * kK;
            float m = 0.f;
#pragma unroll
            for (int e = 0; e < 4; e++) m = __fmaf_rn(s[e], kk[lane + 32 * e], m);
            m = warp_sum(m);
            const float u = __fmul_rn(r[kN * kK + kN * kV + 1 + i], __fsub_rn(r[kN * kK + i * kV + vr], m));
#pragma unroll
            for (int e = 0; e < 4; e++) s[e] = __fadd_rn(s[e], __fmul_rn(u, kk[lane + 32 * e]));
        }
    };
    for (int j = 0; j < fold; j++) step(rold + ((size_t)j * kH + h) * kRec);
    if (fold > 0)
#pragma unroll
        for (int e = 0; e < 4; e++) Sr[lane + 32 * e] = s[e];
    for (int j = 0; j < n; j++) {
        step(rnew + ((size_t)j * kH + h) * kRec);
        const float *q = qn + ((size_t)j * kH + h) * kK;
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) a = __fmaf_rn(s[e], q[lane + 32 * e], a);
        a = warp_sum(a);
        if (lane == 0) o[((size_t)j * kH + h) * kV + vr] = bf16r(a);
    }
    if (PF && n > 0)
#pragma unroll
        for (int e = 0; e < 4; e++) Sr[lane + 32 * e] = s[e];
}

// block (head, position), 64 threads
__global__ void k_gdp_out(float *y, const float *o, const float *z, int ldz, const float *w, float eps) {
    pdl_wait();
    __shared__ float sh[32];
    const int h = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    const float x = __fmul_rn(o[((size_t)j * kH + h) * kV + t], silu_t(z[(size_t)j * ldz + h * kV + t]));
    const float ms = __fdiv_rn(block_sum(__fmul_rn(x, x), sh), (float)kV);
    const float r = rsqrtf(__fadd_rn(ms, eps));
    y[(size_t)j * kH * kV + h * kV + t] = bf16r(__fmul_rn(__fmul_rn(x, r), w[h * kV + t]));
}

// block j, 256 threads
__global__ void k_layernorm(float *out, const float *x, const float *w, const float *b, float eps, int D) {
    pdl_wait();
    __shared__ float sh[32];
    const float *xr = x + (size_t)blockIdx.x * D;
    float *o = out + (size_t)blockIdx.x * D;
    float s = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s = __fadd_rn(s, xr[d]);
    const float mean = __fdiv_rn(block_sum(s, sh), (float)D);
    float v = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float c = __fsub_rn(xr[d], mean);
        v = __fmaf_rn(c, c, v);
    }
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(block_sum(v, sh), (float)D), eps));
    for (int d = threadIdx.x; d < D; d += blockDim.x) o[d] = bf16r(__fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(xr[d], mean), r), w[d]), b[d]));
}

// block j, 256 threads: k[t] and v[t]
__global__ void k_kv_write(uint16_t *kv, const float *qkv, int ldq, const int *dv) {
    pdl_wait();
    __shared__ float sh[8];
    const int j = blockIdx.x, t = threadIdx.x, w = t >> 5;
    uint16_t *row = kv + (size_t)(dv[0] + j) * 2 * kAD;
    for (int m = 0; m < 2; m++) {
        const float x = qkv[(size_t)j * ldq + kAH * kAD + m * kAD + t];
        const float a = warp_max(fabsf(x));
        __syncthreads();
        if ((t & 31) == 0) sh[w] = a;
        __syncthreads();
        const int g = (t / 128) * 4;  // the 4 warps of this half
        const float amax = fmaxf(fmaxf(sh[g], sh[g + 1]), fmaxf(sh[g + 2], sh[g + 3]));
        const float sc = pow2_up(amax);
        row[m * kAD + t] = __bfloat16_as_ushort(__float2bfloat16_rn(fp8_code(x, sc) * sc));
    }
}

// block j, 128 threads
__global__ void k_idx_post(float *ik, float *iqq, float *wq, const float *iq, const float *ikw, const float *knw, const float *knb,
                           const int *dv) {
    pdl_wait();
    __shared__ float sh[32];
    const int j = blockIdx.x, t = threadIdx.x;
    const float *kw = ikw + (size_t)j * (kID + kIH);
    {  // the key: LayerNorm (eps 1e-6), BF16, fp8 with one scale
        const float x = kw[t];
        const float mean = __fdiv_rn(block_sum(x, sh), (float)kID);
        const float c = __fsub_rn(x, mean);
        const float r = rsqrtf(__fadd_rn(__fdiv_rn(block_sum(__fmul_rn(c, c), sh), (float)kID), 1e-6f));
        const float k = bf16r(__fadd_rn(__fmul_rn(__fmul_rn(c, r), knw[t]), knb[t]));
        const float sc = pow2_up(block_max(fabsf(k), sh));
        float *row = ik + (size_t)(dv[0] + j) * kIRow;
        row[t] = fp8_code(k, sc);
        if (t == 0) row[kID] = sc;
    }
    for (int h = 0; h < kIH; h++) {
        const float x = iq[(size_t)j * kIH * kID + h * kID + t];
        const float sc = pow2_up(block_max(fabsf(x), sh));
        iqq[((size_t)j * kIH + h) * kID + t] = fp8_code(x, sc);
        if (t == 0) wq[j * kIH + h] = __fmul_rn(__fmul_rn(kw[kID + h], sc), 0.044194173824159216f);
    }
}

// grid (key blocks, position): the index scores of keys 0 .. p, positions with more than topk keys only
__global__ void k_idx_score(float *sc, const float *ik, const float *iqq, const float *wq, const int *dv, int j0, int topk, int ctx) {
    pdl_wait();
    const int j = blockIdx.y, p = dv[0] + j0 + j, s = blockIdx.x * blockDim.x + threadIdx.x;
    if (p + 1 <= topk || s > p) return;
    const float *row = ik + (size_t)s * kIRow;
    float tot = 0.f;
    for (int h = 0; h < kIH; h++) {
        const float *q = iqq + ((size_t)j * kIH + h) * kID;
        float d = 0.f;
        for (int i = 0; i < kID; i++) d = __fmaf_rn(q[i], row[i], d);
        tot = __fadd_rn(tot, __fmul_rn(wq[j * kIH + h], fmaxf(d, 0.f)));
    }
    sc[(size_t)j * ctx + s] = __fmul_rn(row[kID], tot);
}

__device__ __forceinline__ uint32_t ord_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// block j, 1024 threads: the topk largest scores' keys in ascending order (ties at the boundary: the lower keys)
__global__ void __launch_bounds__(1024) k_idx_topk(int *sel, const float *sc, const int *dv, int j0, int topk, int ctx) {
    pdl_wait();
    __shared__ int cnt;
    __shared__ int pre[2][1024];
    const int j = blockIdx.x, p = dv[0] + j0 + j, t = threadIdx.x, N = p + 1;
    if (N <= topk) return;
    const float *s = sc + (size_t)j * ctx;
    uint32_t thr = 0;
    for (int b = 31; b >= 0; b--) {  // the largest thr with at least topk keys >= thr: the topk-th largest
        const uint32_t c = thr | (1u << b);
        if (t == 0) cnt = 0;
        __syncthreads();
        int m = 0;
        for (int i = t; i < N; i += 1024) m += ord_key(s[i]) >= c;
        atomicAdd(&cnt, m);
        __syncthreads();
        if (cnt >= topk) thr = c;
        __syncthreads();
    }
    // each thread a contiguous chunk: counts of keys above thr and equal to it, scanned, then written in key order
    const int per = (N + 1023) / 1024, lo = t * per, hi = min(N, lo + per);
    int gt = 0, eq = 0;
    for (int i = lo; i < hi; i++) {
        const uint32_t k = ord_key(s[i]);
        gt += k > thr, eq += k == thr;
    }
    pre[0][t] = gt, pre[1][t] = eq;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {  // inclusive scans
        const int a = t >= o ? pre[0][t - o] : 0, b = t >= o ? pre[1][t - o] : 0;
        __syncthreads();
        pre[0][t] += a, pre[1][t] += b;
        __syncthreads();
    }
    const int gt_all = pre[0][1023], need = topk - gt_all;
    int g0 = pre[0][t] - gt, e0 = pre[1][t] - eq;  // exclusive
    // the output's order: ascending key; slot of key i = (keys above thr before i) + (ties taken before i)
    for (int i = lo; i < hi; i++) {
        const uint32_t k = ord_key(s[i]);
        if (k > thr) {
            sel[(size_t)j * topk + g0 + min(e0, need)] = i;
            g0++;
        } else if (k == thr) {
            if (e0 < need) sel[(size_t)j * topk + g0 + e0] = i;
            e0++;
        }
    }
}

// block (head, position), 256 threads
__global__ void __launch_bounds__(256) k_attn(float *out, const float *q, int ldq, const uint16_t *kv, const int *sel, const int *dv,
                                              int topk) {
    pdl_wait();
    __shared__ float qs[kAD], lg[2048], sh[32];
    const int h = blockIdx.x, j = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int p = dv[0] + j, all = p + 1 <= topk, nk = all ? p + 1 : topk;
    const int *sj = sel + (size_t)j * topk;
    qs[t] = q[(size_t)j * ldq + h * kAD + t];
    __syncthreads();
    for (int i = w; i < nk; i += 8) {
        const uint16_t *kr = kv + (size_t)(all ? i : sj[i]) * 2 * kAD;
        float d = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) d = __fmaf_rn(qs[lane * 8 + e], __uint_as_float((uint32_t)kr[lane * 8 + e] << 16), d);
        d = warp_sum(d);
        if (lane == 0) lg[i] = __fmul_rn(d, 0.0625f);
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int i = t; i < nk; i += 256) mx = fmaxf(mx, lg[i]);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int i = t; i < nk; i += 256) {
        const float e = expf(__fsub_rn(lg[i], mx));
        lg[i] = e;
        sum += e;
    }
    sum = block_sum(sum, sh);
    for (int i = t; i < nk; i += 256) lg[i] = __fdiv_rn(lg[i], sum);  // each probability once (the same value in every thread)
    __syncthreads();
    float acc = 0.f;
    for (int i = 0; i < nk; i++) {
        const uint16_t *vr = kv + (size_t)(all ? i : sj[i]) * 2 * kAD + kAD;
        acc = __fmaf_rn(lg[i], __uint_as_float((uint32_t)vr[t] << 16), acc);
    }
    out[(size_t)j * kAH * kAD + h * kAD + t] = bf16r(acc);
}

// grid (row blocks of 8, matrix); a warp per row, lanes over the 32-value blocks
__global__ void __launch_bounds__(256) k_xgemv(Ml5XArgs a, int rows, int k) {
    pdl_wait();
    __shared__ float fp4[16];
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    __syncthreads();
    const int mj = blockIdx.y, lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int nc = a.nc[mj], nb = k / 32;
    const uint8_t *wr = a.w[mj] + (size_t)r * (k / 2), *sr = a.s[mj] + (size_t)r * nb;
    const bool al = (((uintptr_t)wr) & 15) == 0;
    float acc[kMl5XCols];
#pragma unroll
    for (int c = 0; c < kMl5XCols; c++) acc[c] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        uint8_t code[16];
        if (al) {
            *(uint4 *)code = *(const uint4 *)(wr + (size_t)b * 16);
        } else {
#pragma unroll
            for (int i = 0; i < 16; i++) code[i] = wr[(size_t)b * 16 + i];
        }
        float wv[32];
#pragma unroll
        for (int i = 0; i < 16; i++) wv[2 * i] = fp4[code[i] & 15], wv[2 * i + 1] = fp4[code[i] >> 4];
        const float sc = e8m0(sr[b]);
#pragma unroll
        for (int c = 0; c < kMl5XCols; c++) {
            if (c >= nc) break;
            const float4 *xv = (const float4 *)(a.x[mj * kMl5XCols + c] + (size_t)b * 32);
            float d = 0.f;
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const float4 x = xv[q];
                d = __fmaf_rn(x.x, wv[4 * q], d), d = __fmaf_rn(x.y, wv[4 * q + 1], d);
                d = __fmaf_rn(x.z, wv[4 * q + 2], d), d = __fmaf_rn(x.w, wv[4 * q + 3], d);
            }
            acc[c] = __fmaf_rn(d, sc, acc[c]);  // d sc exact (a power of two)
        }
    }
#pragma unroll
    for (int c = 0; c < kMl5XCols; c++) {
        if (c >= nc) break;
        const float v = warp_sum(acc[c]);
        if (lane == 0) a.y[mj * kMl5XCols + c][r] = v;
    }
}

__global__ void k_xsum(float *out, const float *eo, Ml5SumW w, int n, int K, int dim) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * dim) return;
    const int j = i / dim, d = i % dim;
    float acc = 0.f;
    for (int r = 0; r < K; r++) acc = __fadd_rn(acc, __fmul_rn(w.w[j * K + r], eo[((size_t)j * K + r) * dim + d]));
    out[i] = acc;
}

// The layer-wise prefill's routed-expert products: k_xgemv's arithmetic for every column (lane l the 32-value blocks l, l + 32,
// .., d per block in order, acc = fma(d, scale, acc), the warp's sum), on many columns per weight read. grid (rows / 16,
// column tiles of kXpfC, expert), 8 warps of 2 rows each; the columns' values of 32 blocks staged in shared memory at a time
// (a block's 32 values padded to 36 floats: the lanes' float4 reads fall on distinct banks).
constexpr int kXpfC = 8, kXpfRw = 2, kXpfPad = 36;
__global__ void __launch_bounds__(256) k_xpf(Ml5XpfArgs a, int rows, int k) {
    pdl_wait();
    extern __shared__ float xs[];  // [kXpfC][32][kXpfPad]
    __shared__ float fp4[16];
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    const int g = blockIdx.z, cnt = a.cnt[g], c0 = blockIdx.y * kXpfC;
    if (c0 >= cnt) return;
    const int nc = min(kXpfC, cnt - c0), q0 = a.q0[g] + c0;
    const int lane = threadIdx.x & 31, r0 = blockIdx.x * (8 * kXpfRw) + (threadIdx.x >> 5) * kXpfRw, nb = k / 32;
    float acc[kXpfRw][kXpfC];
#pragma unroll
    for (int rr = 0; rr < kXpfRw; rr++)
#pragma unroll
        for (int c = 0; c < kXpfC; c++) acc[rr][c] = 0.f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int nbl = min(32, nb - b0);
        __syncthreads();
        for (int i = threadIdx.x; i < nc * nbl * 8; i += blockDim.x) {  // float4 units: column, block, quarter
            const int c = i / (nbl * 8), r = i % (nbl * 8), bl = r / 8, e = r % 8;
            const float *xr = a.x + (size_t)(a.xrow ? a.xrow[q0 + c] : q0 + c) * a.ldx + (size_t)(b0 + bl) * 32;
            *(float4 *)(xs + ((size_t)c * 32 + bl) * kXpfPad + e * 4) = *(const float4 *)(xr + e * 4);
        }
        __syncthreads();
        const int b = b0 + lane;
        if (b >= nb) continue;
        float wv[kXpfRw][32], sc[kXpfRw];
#pragma unroll
        for (int rr = 0; rr < kXpfRw; rr++) {
            const int r = min(r0 + rr, rows - 1);  // (a row past rows: the last row's values, not stored)
            uint8_t code[16];
            *(uint4 *)code = *(const uint4 *)(a.w[g] + (size_t)r * (k / 2) + (size_t)b * 16);
#pragma unroll
            for (int i = 0; i < 16; i++) wv[rr][2 * i] = fp4[code[i] & 15], wv[rr][2 * i + 1] = fp4[code[i] >> 4];
            sc[rr] = e8m0(a.s[g][(size_t)r * nb + b]);
        }
#pragma unroll
        for (int c = 0; c < kXpfC; c++) {
            if (c >= nc) break;
            const float4 *xv = (const float4 *)(xs + ((size_t)c * 32 + lane) * kXpfPad);
            float d[kXpfRw];
#pragma unroll
            for (int rr = 0; rr < kXpfRw; rr++) d[rr] = 0.f;
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const float4 x = xv[q];
#pragma unroll
                for (int rr = 0; rr < kXpfRw; rr++) {
                    d[rr] = __fmaf_rn(x.x, wv[rr][4 * q], d[rr]), d[rr] = __fmaf_rn(x.y, wv[rr][4 * q + 1], d[rr]);
                    d[rr] = __fmaf_rn(x.z, wv[rr][4 * q + 2], d[rr]), d[rr] = __fmaf_rn(x.w, wv[rr][4 * q + 3], d[rr]);
                }
            }
#pragma unroll
            for (int rr = 0; rr < kXpfRw; rr++) acc[rr][c] = __fmaf_rn(d[rr], sc[rr], acc[rr][c]);
        }
    }
#pragma unroll
    for (int rr = 0; rr < kXpfRw; rr++)
#pragma unroll
        for (int c = 0; c < kXpfC; c++) {
            if (c >= nc) break;
            const float v = warp_sum(acc[rr][c]);
            if (lane == 0 && r0 + rr < rows) a.y[(size_t)(q0 + c) * a.ldy + r0 + rr] = v;
        }
}

// The layer-wise prefill's BF16 products y[c][r] = bf16(sum_i x[c][i] W[r][i]) as stbl_gemv_bf16_n computes each (k_pf_strided's
// arithmetic: lane l the FMA chain over i = l, l + 32, .. from 0, then warp_sum), each lane's next operands loaded while it
// multiplies the current ones. grid (column tiles of NC, row tiles of 64), 8 warps of 8 rows x NC columns.
template <int NC>
__global__ void __launch_bounds__(256) k_gemm_pf(float *y, const __nv_bfloat16 *w, const float *x, int ldx, int ldy, int rows, int k,
                                                 int n) {
    pdl_wait();
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.y * 8 + warp) * 8, c0 = blockIdx.x * NC;
    if (r0 >= rows) return;
    float acc[8][NC] = {};
    const float *xc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xc[c] = x + (size_t)min(c0 + c, n - 1) * ldx;
    const __nv_bfloat16 *wr[8];
#pragma unroll
    for (int r = 0; r < 8; r++) wr[r] = w + (size_t)min(r0 + r, rows - 1) * k;
    float wv[8], xv[NC];
#pragma unroll
    for (int r = 0; r < 8; r++) wv[r] = __bfloat162float(wr[r][lane]);
#pragma unroll
    for (int c = 0; c < NC; c++) xv[c] = xc[c][lane];
    for (int i = lane; i < k; i += 32) {
        const int in = i + 32 < k ? i + 32 : i;
        float wn[8], xn[NC];
#pragma unroll
        for (int r = 0; r < 8; r++) wn[r] = __bfloat162float(wr[r][in]);
#pragma unroll
        for (int c = 0; c < NC; c++) xn[c] = xc[c][in];
#pragma unroll
        for (int r = 0; r < 8; r++)
#pragma unroll
            for (int c = 0; c < NC; c++) acc[r][c] = __fmaf_rn(xv[c], wv[r], acc[r][c]);
#pragma unroll
        for (int r = 0; r < 8; r++) wv[r] = wn[r];
#pragma unroll
        for (int c = 0; c < NC; c++) xv[c] = xn[c];
    }
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float a = warp_sum(acc[r][c]);
            if (lane == (r * NC + c) % 32 && r0 + r < rows && c0 + c < n) y[(size_t)(c0 + c) * ldy + r0 + r] = bf16r(a);
        }
}

// the layer-wise prefill: pair q's output y [q][dim] times its routing weight into row yi[q] of eo [.][dim] (k_xsum's products)
__global__ void k_pf_scatter(float *eo, const float *y, const int *yi, const float *wts, int q, int dim) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q * dim) return;
    const int c = i / dim, d = i % dim;
    eo[(size_t)yi[c] * dim + d] = __fmul_rn(wts[c], y[i]);
}

// k_xsum on the products k_pf_scatter left: out [n][dim] = their sum over the K ranks (fp32, rank order)
__global__ void k_xsum_pre(float *out, const float *eo, int n, int K, int dim) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * dim) return;
    const int j = i / dim, d = i % dim;
    float acc = 0.f;
    for (int r = 0; r < K; r++) acc = __fadd_rn(acc, eo[((size_t)j * K + r) * dim + d]);
    out[i] = acc;
}

__global__ void k_add(float *out, const float *a, const float *b, int count) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __fadd_rn(a[i], b[i]);
}

}  // namespace

extern "C" {

void stbl_ml5_mx_weight(void *w, const float *qs, int rows, int k, cudaStream_t st) {
    if (k % 32) throw std::runtime_error("stbl_ml5_mx_weight: k not a multiple of 32");
    launch(k_mx_weight, (unsigned)GRID((size_t)rows * k, 256), 256, 0, st, (uint16_t *)w, qs, rows, k);
}
void stbl_ml5_read(float *out, const float *S, Ml5F3 f, const float *w, float eps, int D, int n, cudaStream_t st) {
    launch(k_read, n, 256, 0, st, out, S, f, w, eps, D);
}
void stbl_ml5_write(float *S, const float *u, Ml5F3 wr, Ml5F3 ret, int D, int n, cudaStream_t st) {
    launch(k_write, GRID(n * D, 256), 256, 0, st, S, u, wr, ret, D, n);
}
void stbl_ml5_qdq(float *dst, const float *src, int count, cudaStream_t st) {
    if (count % 32) throw std::runtime_error("stbl_ml5_qdq: count not a multiple of 32");
    launch(k_qdq, GRID(count, 256), 256, 0, st, dst, src, count);
}
void stbl_ml5_act(float *dst, int ds, const float *src, int ss, int inter, int cnt, int q, cudaStream_t st) {
    if (inter % 32) throw std::runtime_error("stbl_ml5_act: width not a multiple of 32");
    launch(k_act, GRID(cnt * inter, 256), 256, 0, st, dst, ds, src, ss, inter, cnt, q);
}
void stbl_ml5_gdp_conv(float *out, float *ring, const float *g, int ldg, const float *w, const int *dv, int C, int R, int n,
                       cudaStream_t st) {
    if (C != kC) throw std::runtime_error("stbl_ml5_gdp_conv: unexpected channel count");
    launch(k_gdp_conv, GRID(C, 256), 256, 0, st, out, ring, g, ldg, w, dv, C, R, n);
}
void stbl_ml5_gdp_prep(float *rec0, float *rec1, float *qn, const float *conv, const float *ab, int ldg, const float *A_log,
                       const float *dt_bias, const int *dv, int n, cudaStream_t st) {
    launch(k_gdp_prep, dim3(kH, n), kK, 0, st, rec0, rec1, qn, conv, ab, ldg, A_log, dt_bias, dv);
}
void stbl_ml5_gdp_rec(float *S, const float *rec0, const float *rec1, const float *qn, float *o, const int *dv, int n,
                      cudaStream_t st) {
    launch(k_gdp_rec<false>, dim3(kH, kV / 8), 256, 0, st, S, rec0, rec1, qn, o, dv, n, (const float *)nullptr);
}
void stbl_ml5_gdp_rec_pf(float *S, const float *rec0, const float *rec1, const float *rnew, const float *qn, float *o, const int *dv,
                         int n, cudaStream_t st) {
    launch(k_gdp_rec<true>, dim3(kH, kV / 8), 256, 0, st, S, rec0, rec1, qn, o, dv, n, rnew);
}
void stbl_ml5_gdp_out(float *y, const float *o, const float *z, int ldz, const float *w, float eps, int n, cudaStream_t st) {
    launch(k_gdp_out, dim3(kH, n), kV, 0, st, y, o, z, ldz, w, eps);
}
void stbl_ml5_layernorm(float *out, const float *x, const float *w, const float *b, float eps, int D, int n, cudaStream_t st) {
    launch(k_layernorm, n, 256, 0, st, out, x, w, b, eps, D);
}
void stbl_ml5_kv_write(uint16_t *kv, const float *qkv, int ldq, const int *dv, int n, cudaStream_t st) {
    launch(k_kv_write, n, kAD, 0, st, kv, qkv, ldq, dv);
}
void stbl_ml5_idx_post(float *ik, float *iqq, float *wq, const float *iq, const float *ikw, const float *knw, const float *knb,
                       const int *dv, int n, cudaStream_t st) {
    launch(k_idx_post, n, kID, 0, st, ik, iqq, wq, iq, ikw, knw, knb, dv);
}
void stbl_ml5_idx_select(int *sel, float *sc, const float *ik, const float *iqq, const float *wq, const int *dv, int topk, int ctx,
                         int n, cudaStream_t st) {
    stbl_ml5_idx_select_at(sel, sc, ik, iqq, wq, dv, 0, topk, ctx, n, st);
}
void stbl_ml5_idx_select_at(int *sel, float *sc, const float *ik, const float *iqq, const float *wq, const int *dv, int j0, int topk,
                            int ctx, int n, cudaStream_t st) {
    if (ctx <= topk) return;  // never more keys than topk
    if (n >= 32) stbl_ml5_idx_score_t(sc, ik, iqq, wq, dv, j0, topk, ctx, n, st);  // the same scores (kernels_ml5_pf.cu)
    else launch(k_idx_score, dim3(GRID(ctx, 128), n), 128, 0, st, sc, ik, iqq, wq, dv, j0, topk, ctx);
    launch(k_idx_topk, n, 1024, 0, st, sel, sc, dv, j0, topk, ctx);
}
void stbl_ml5_attn(float *out, const float *q, int ldq, const uint16_t *kv, const int *sel, const int *dv, int topk, int n,
                   cudaStream_t st) {
    if (topk > 2048) throw std::runtime_error("stbl_ml5_attn: top k above 2048");
    if (n >= 32) return stbl_ml5_attn_mh(out, q, ldq, kv, sel, dv, topk, n, st);  // the same outputs (kernels_ml5_pf.cu)
    launch(k_attn, dim3(kAH, n), 256, 0, st, out, q, ldq, kv, sel, dv, topk);
}
void stbl_ml5_xgemv(const Ml5XArgs &a, int nm, int rows, int k, cudaStream_t st) {
    if (k % 32 || nm > kMl5XMats) throw std::runtime_error("stbl_ml5_xgemv: unexpected shape");
    launch(k_xgemv, dim3(GRID(rows, 8), nm), 256, 0, st, a, rows, k);
}
void stbl_ml5_xsum(float *out, const float *eo, const Ml5SumW &w, int n, int K, int dim, cudaStream_t st) {
    if (n * K > kMl5SumMax) throw std::runtime_error("stbl_ml5_xsum: too many weights");
    launch(k_xsum, GRID(n * dim, 256), 256, 0, st, out, eo, w, n, K, dim);
}
void stbl_ml5_xpf(const Ml5XpfArgs &a, int ne, int widest, int rows, int k, cudaStream_t st) {
    if (k % 32 || ne > kMl5XpfMax || ((uintptr_t)a.x & 15) || a.ldx % 4) throw std::runtime_error("stbl_ml5_xpf: unexpected shape");
    for (int g = 0; g < ne; g++)
        if (((uintptr_t)a.w[g] | (size_t)k / 2) & 15) throw std::runtime_error("stbl_ml5_xpf: unaligned codes");
    const size_t smem = (size_t)kXpfC * 32 * kXpfPad * 4;
    static bool granted = false;
    if (!granted) {
        if (cudaFuncSetAttribute(k_xpf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess)
            throw std::runtime_error("stbl_ml5_xpf: shared memory limit not raised");
        granted = true;
    }
    launch(k_xpf, dim3((rows + 8 * kXpfRw - 1) / (8 * kXpfRw), (widest + kXpfC - 1) / kXpfC, ne), 256, smem, st, a, rows, k);
}
void stbl_ml5_gemm_pf(float *y, const void *w, const float *x, int ldx, int ldy, int rows, int k, int n, cudaStream_t st) {
    if (k % 32) throw std::runtime_error("stbl_ml5_gemm_pf: k not a multiple of 32");
    launch(k_gemm_pf<16>, dim3(GRID(n, 16), GRID(rows, 64)), 256, 0, st, y, (const __nv_bfloat16 *)w, x, ldx, ldy, rows, k, n);
}
void stbl_ml5_pf_scatter(float *eo, const float *y, const int *yi, const float *wts, int q, int dim, cudaStream_t st) {
    if (q > 0) launch(k_pf_scatter, GRID(q * dim, 256), 256, 0, st, eo, y, yi, wts, q, dim);
}
void stbl_ml5_xsum_pre(float *out, const float *eo, int n, int K, int dim, cudaStream_t st) {
    launch(k_xsum_pre, GRID(n * dim, 256), 256, 0, st, out, eo, n, K, dim);
}
void stbl_ml5_add(float *out, const float *a, const float *b, int count, cudaStream_t st) {
    launch(k_add, GRID(count, 256), 256, 0, st, out, a, b, count);
}

}  // extern "C"
