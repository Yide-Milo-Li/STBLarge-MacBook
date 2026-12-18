// split_engine.py: stbl/prefill_kernels.cuh lines 389-464, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// k_hc_dot_pos's sum of squares of position blockIdx.x (x [n_pos][n]) into part[p * 65 + mix].
__global__ void __launch_bounds__(256) k_pf_hc_sq(float *part, const float *x, int n, int mix) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    __shared__ float ws[8];
    x += (size_t)blockIdx.x * n;
    float s = 0.f;
#pragma unroll 40
    for (int i = threadIdx.x; i < n; i += blockDim.x) s = fmaf(x[i], x[i], s);
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)blockDim.x / 32; w++) t += ws[w];
        part[(size_t)blockIdx.x * 65 + mix] = t;
    }
}

// k_hc_mixes with the dot products in part [position][65] instead of g_hc_part (same code).
__global__ void k_pf_hc_mixes(float *pre, float *post, float *comb, const float *part, const float *scale, const float *base,
                              int hc, int dim, int iters, float norm_eps, float hc_eps) {
    pre += blockIdx.x * hc, post += blockIdx.x * hc, comb += blockIdx.x * hc * hc;
    const int n = hc * dim, mix = (2 + hc) * hc;
    __shared__ float mixes[65];
    if ((int)threadIdx.x <= mix) mixes[threadIdx.x] = part[(size_t)blockIdx.x * 65 + threadIdx.x];
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x, j = lane / hc, k = lane % hc;
    const float sq = rsqrtf(mixes[mix] / n + norm_eps);
    if (lane < hc) {
        pre[lane] = 1.f / (1.f + expf(-__fadd_rn(__fmul_rn(mixes[lane] * sq, scale[0]), base[lane]))) + hc_eps;
        post[lane] = 2.f / (1.f + expf(-__fadd_rn(__fmul_rn(mixes[lane + hc] * sq, scale[1]), base[lane + hc])));
    }
    const bool on = lane < hc * hc;
    float c = on ? __fadd_rn(__fmul_rn(mixes[2 * hc + lane] * sq, scale[2]), base[2 * hc + lane]) : 0.f;
    float mx = -INFINITY;
    for (int q = 0; q < hc; q++) mx = fmaxf(mx, __shfl_sync(0xffffffffu, c, j * hc + q));
    c = expf(c - mx);
    float sum = 0.f;
    for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, j * hc + q);
    c = c / sum + hc_eps;
    for (int it = 0; it < iters; it++) {
        if (it > 0) {
            sum = 0.f;
            for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, j * hc + q);
            c /= sum + hc_eps;
        }
        sum = 0.f;
        for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, q * hc + k);
        c /= sum + hc_eps;
    }
    if (on) comb[lane] = c;
}

// k_swiglu with one weight per n-long row (row blockIdx.y).
__global__ void k_pf_swiglu(float *out, const float *g, const float *u, const float *weights, float limit, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float weight = weights[blockIdx.y];
    const size_t at = (size_t)blockIdx.y * n;
    out += at, g += at, u += at;
    float gv = g[i], uv = u[i];
    if (limit > 0) { uv = fminf(fmaxf(uv, -limit), limit); gv = fminf(gv, limit); }
    out[i] = bf16r(gv / (1.f + expf(-gv)) * uv * weight);
}

// k_moe_sum with the expert outputs kept in bf16 (they are bf16 values).
__global__ void k_pf_moe_sum(float *out, const __nv_bfloat16 *eo, const float *shared, int n, int K, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * dim) return;
    const int j = i / dim, d = i % dim;
    float v = 0.f;
    for (int r = 0; r < K; r++) v += __bfloat162float(eo[((size_t)j * K + r) * dim + d]);
    out[i] = bf16r(v + shared[i]);
}

}  // namespace

extern "C" {

void stbl_pf_hc_mixes(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                      const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, int n_pos, float *part,
                      cudaStream_t st) {
    const int n = hc * dim, mix = (2 + hc) * hc;
    stbl_pf_strided(part, fn, 0, nullptr, x, n, 65, mix, n, n_pos, 0, 0, st);
    k_pf_hc_sq<<<n_pos, 256, 0, st>>>(part, x, n, mix);
    k_pf_hc_mixes<<<n_pos, 96, 0, st>>>(pre, post, comb, part, scale, base, hc, dim, iters, norm_eps, hc_eps);
}
void stbl_pf_swiglu(float *out, const float *g, const float *u, const float *weights, float limit, int n, int rows,
                    cudaStream_t st) {
    k_pf_swiglu<<<dim3(GRID(n, 256), rows), 256, 0, st>>>(out, g, u, weights, limit, n);
}
void stbl_pf_moe_sum(float *out, const void *eo, const float *shared, int n, int K, int dim, cudaStream_t st) {
    k_pf_moe_sum<<<GRID(n * dim, 256), 256, 0, st>>>(out, (const __nv_bfloat16 *)eo, shared, n, K, dim);
}
void stbl_pf_hc_mixes_part(float *pre, float *post, float *comb, const float *x, const float *scale, const float *base, int hc, int dim,
                           int iters, float norm_eps, float hc_eps, int n_pos, float *part, cudaStream_t st) {
    const int n = hc * dim, mix = (2 + hc) * hc;
    k_pf_hc_sq<<<n_pos, 256, 0, st>>>(part, x, n, mix);
    k_pf_hc_mixes<<<n_pos, 96, 0, st>>>(pre, post, comb, part, scale, base, hc, dim, iters, norm_eps, hc_eps);
}
void stbl_pf_hc_mixes_only(float *pre, float *post, float *comb, const float *part, const float *scale, const float *base, int hc, int dim,
                           int iters, float norm_eps, float hc_eps, int n_pos, cudaStream_t st) {
    k_pf_hc_mixes<<<n_pos, 96, 0, st>>>(pre, post, comb, part, scale, base, hc, dim, iters, norm_eps, hc_eps);
}

}  // extern "C"
