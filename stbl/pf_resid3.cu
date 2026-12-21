// DeepSeek-V4.1 prefill's residual stream, a third unit beside pf_hbin.cu and pf_fold2.cu, whose kernels stay as they are (their helpers used
// here are copied); every output bit the same as theirs.
//  - k_pf_pre_norm16n (STBL_PF_PARTS N): pf_hbin.cu k_pf_pre_norm16 without the store of hc_pre's own output.
//  - k_pf_fold2p<P, S> (STBL_PF_PARTS Y): pf_fold2.cu k_pf_sum_back and k_pf_fold2<0, true, ...> of the stream it leaves in one pass: the stream
//    computed from the routed experts' outputs, the shared FFN and the layer's middle stream, stored into copy, and folded.
//    Template flag NS (the bench's stress control only): the __syncthreads after a stage lands left out; it races, the engine never takes it.
// A compile unit of its own, linked last; the decode path never calls it.
#include "ops/common.cuh"

namespace {

// pf_hbin.cu's: kernels_fused.cu quant8_warp, norm_r and hc_pre_norm_block with x read as BF16.
__device__ __forceinline__ float bi_quant8_warp(float v) {
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    return bf16r(e4m3_round(fminf(fmaxf(v / s, -448.f), 448.f)) * s);
}
template <int PER>
__device__ __forceinline__ float bi_norm_r(const float (&v)[PER], int dim, float eps) {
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
// STBL_PF_PARTS N: pf_hbin.cu k_pf_pre_norm16 (its body as it is) without t0's store: nothing reads hc_pre's output after this kernel (its values go on
// in registers, and pf_front's next writer of t0 comes before any reader).
template <int PER, int HC>
__global__ void __launch_bounds__(256) k_pf_pre_norm16n(float *out, float *q, const __nv_bfloat16 *x, const float *pre, const float *weight, int hc, int dim,
                                                       float eps) {
    pdl_wait();
    const int p = blockIdx.x;
    out += (size_t)p * dim, x += (size_t)p * hc * dim, pre += p * hc;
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
    float wt[PER];  // the weights in flight during the reduction
#pragma unroll
    for (int k = 0; k < PER; k++) wt[k] = threadIdx.x + 256 * k < dim ? weight[threadIdx.x + 256 * k] : 0.f;
    const float r = bi_norm_r<PER>(v, dim, eps);
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        if (i < dim) {
            const float o = bf16r(wt[k] * (v[k] * r));
            out[i] = o;
            if (q) q[i] = bi_quant8_warp(o);
        }
    }
}

namespace r3 {

constexpr int kC = 1024;  // columns a CTA
constexpr int kMix = 24, kS = kMix + 1;

__device__ __forceinline__ void cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
#else
    for (int i = 0; i < 4; i++) ((uint32_t *)dst)[i] = ((const uint32_t *)src)[i];
#endif
}
__device__ __forceinline__ void commit() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wait() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}

// pf_fold2.cu tr_step / tr_reduce: warp_sum of v[0 .. 31] at once, lane l ends with sum l.
template <int C>
__device__ __forceinline__ void tr_step(float (&v)[32], int lane, int o) {
    constexpr int H = C / 2;
    const bool up = lane & o;
#pragma unroll
    for (int i = 0; i < H; i++) {
        const float keep = up ? v[i + H] : v[i], send = up ? v[i] : v[i + H];
        const float recv = __shfl_xor_sync(0xffffffffu, send, o);
        v[i] = up ? recv + keep : keep + recv;
    }
}
__device__ __forceinline__ float tr_reduce(float (&v)[32], int lane) {
    tr_step<32>(v, lane, 16);
    tr_step<16>(v, lane, 8);
    tr_step<8>(v, lane, 4);
    tr_step<4>(v, lane, 2);
    tr_step<2>(v, lane, 1);
    return v[0];
}

// STBL_PF_PARTS Y: k_pf_sum_back of n_pos positions, its stream into copy instead of res in place, and pf_fold2.cu k_pf_fold2<0, true, ...>'s partial of
// that stream in one pass. A CTA takes P positions of one 1024-column chunk (copy j = c * 1024 / dim, its d from c * 1024 % dim): a stage holds
// one position's inputs for those d (res's 4 copies, the kPK experts' rows, the shared FFN's), then the new values as BF16. Each value by
// k_pf_sum_back's expressions in their order (the experts from rank 0, the shared FFN last, bf16r; the copies from 0, bf16r), the fold by
// pf_fold2.cu pos_acc's and tr_reduce's.
constexpr int kPK = 6;                                          // routed experts a position
constexpr int kPIn = 4 * kC * 2 + kPK * kC * 2 + kC * 4;        // a stage's input bytes
constexpr int kPStage = kPIn + kC * 2;                          // and its new values
struct PostArgs {
    float *partial;                // [n_pos][chunks][25]
    const __nv_bfloat16 *eo;       // [n_pos][kPK][dim]
    const float *shared;           // [n_pos][dim]
    const __nv_bfloat16 *res;      // [n_pos][hc][dim]
    __nv_bfloat16 *copy;           // [n_pos][hc][dim]: the stream out
    const float *post, *comb;      // [n_pos][hc], [n_pos][hc][hc]
    const float *fn;               // [24][hc * dim]
    int dim, n_pos;
};
template <int S>
__host__ __device__ constexpr size_t fold2p_smem() {
    return (size_t)S * kPStage + 2 * 8 * kS * 4;
}
template <int P, int S, bool NS>
__global__ void __launch_bounds__(256, 1) k_pf_fold2p(PostArgs a) {
    extern __shared__ __align__(16) unsigned char r3_sm[];
    constexpr int hc = 4, kRes = 4 * kC * 2 / 16, kEo = kPK * kC * 2 / 16, kSeg = kC * 2 / 16;  // (16-byte pieces)
    const int n = hc * a.dim, chunks = n / kC, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = threadIdx.x, c = blockIdx.x, p0 = blockIdx.y * P;
    const int j = c * kC / a.dim, d0 = c * kC % a.dim;
    float *red = (float *)(r3_sm + (size_t)S * kPStage);  // [2][8][25]
    float w[4][kMix];
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
        for (int m = 0; m < kMix; m++) w[k][m] = a.fn[(size_t)m * n + (size_t)c * kC + k * 256 + t];
    pdl_wait();
    const int np = min(P, a.n_pos - p0);
    auto issue1 = [&](int q) {  // position p0 + q's inputs into stage q % S (past the CTA's positions: an empty group)
        if (q < np) {
            uint8_t *st = r3_sm + (size_t)(q % S) * kPStage;
            const size_t pos = p0 + q;
            for (int i = t; i < kPIn / 16; i += blockDim.x) {
                const uint8_t *src;
                if (i < kRes) src = (const uint8_t *)(a.res + pos * n + (size_t)(i / kSeg) * a.dim + d0) + 16 * (i % kSeg);
                else if (i < kRes + kEo) src = (const uint8_t *)(a.eo + (pos * kPK + (i - kRes) / kSeg) * a.dim + d0) + 16 * ((i - kRes) % kSeg);
                else src = (const uint8_t *)(a.shared + pos * a.dim + d0) + 16 * (i - kRes - kEo);
                cp16(st + 16 * i, src);
            }
        }
        commit();
    };
#pragma unroll
    for (int i = 0; i < S - 1; i++) issue1(i);
    for (int q = 0; q < np; q++) {
        issue1(q + S - 1);
        wait<S - 1>();
        if (!NS) __syncthreads();
        const int pos = p0 + q;
        uint8_t *st = r3_sm + (size_t)(q % S) * kPStage;
        const __nv_bfloat16 *rs = (const __nv_bfloat16 *)st, *es = rs + 4 * kC;
        const float *sh = (const float *)(es + kPK * kC);
        __nv_bfloat16 *out = (__nv_bfloat16 *)(st + kPIn);
        const float *cb = a.comb + (size_t)pos * hc * hc;
        const float pj = a.post[(size_t)pos * hc + j];
        float *rb = red + (size_t)(q & 1) * 8 * kS;
        float acc[kS];
#pragma unroll
        for (int m = 0; m < kS; m++) acc[m] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int lc = k * 256 + t;
            float v = 0.f;
#pragma unroll
            for (int r = 0; r < kPK; r++) v += __bfloat162float(es[r * kC + lc]);
            const float xv = bf16r(v + sh[lc]);
            float s = 0.f;
#pragma unroll
            for (int r = 0; r < hc; r++) s = __fadd_rn(s, __fmul_rn(cb[r * hc + j], __bfloat162float(rs[r * kC + lc])));
            const __nv_bfloat16 o = __float2bfloat16_rn(bf16r(__fadd_rn(__fmul_rn(pj, xv), s)));
            out[lc] = o;
            const float f = __bfloat162float(o);
#pragma unroll
            for (int m = 0; m < kMix; m++) acc[m] = fmaf(f, w[k][m], acc[m]);
            acc[kMix] = fmaf(f, f, acc[kMix]);
        }
        float v[32];
#pragma unroll
        for (int m = 0; m < 32; m++) v[m] = m < kS ? acc[m] : 0.f;
        const float s = tr_reduce(v, lane);
        if (lane < kS) rb[warp * kS + lane] = s;
        __syncthreads();  // the stage read (the next issue goes over its inputs), its new values and this position's sums in
        if (t < kS) {
            float x = 0.f;
            for (int w8 = 0; w8 < 8; w8++) x += rb[w8 * kS + t];
            a.partial[((size_t)pos * chunks + c) * kS + t] = x;
        }
        if (t < kSeg) *(uint4 *)(a.copy + (size_t)pos * n + (size_t)c * kC + 8 * t) = *(const uint4 *)(out + 8 * t);
    }
    wait<0>();
}

template <class K>
bool grant(K *k, size_t smem, size_t &granted) {  // granted: the kernel's own (each instance its static)
    if (smem <= granted) return true;
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    granted = smem;
    return true;
}

template <int P, int S, bool NS>
int gop(const PostArgs &a, cudaStream_t st) {
    constexpr size_t smem = fold2p_smem<S>();
    static size_t granted = 48 * 1024;
    auto *k = k_pf_fold2p<P, S, NS>;
    if (!grant(k, smem, granted)) return 0;
    if (a.n_pos > 0) launch(k, dim3((unsigned)(4 * a.dim / kC), (unsigned)GRID(a.n_pos, P)), 256, smem, st, a);
    return 1;
}

}  // namespace r3
}  // namespace

extern "C" {

// STBL_PF_PARTS N: stbl_pf_pre_norm16 without t0 (every other output bit the same). 0 (nothing queued): a shape it does not take (the same).
int stbl_pf_pre_norm16n(float *out, float *q, const void *x, const float *pre, const float *weight, int hc, int dim, float eps, int n, cudaStream_t st) {
    if (hc != 4 || dim % 256 || n <= 0) return 0;
    const __nv_bfloat16 *xb = (const __nv_bfloat16 *)x;
    switch (dim / 256) {
        case 2: launch(k_pf_pre_norm16n<2, 4>, n, 256, 0, st, out, q, xb, pre, weight, hc, dim, eps); return 1;
        case 5: launch(k_pf_pre_norm16n<5, 4>, n, 256, 0, st, out, q, xb, pre, weight, hc, dim, eps); return 1;
        case 20: launch(k_pf_pre_norm16n<20, 4>, n, 256, 0, st, out, q, xb, pre, weight, hc, dim, eps); return 1;
    }
    return 0;
}

// STBL_PF_PARTS Y: stbl_pf_sum_back(res, eo, shared, post, comb, K, hc, dim, n_pos) with the stream written into copy (res as it was), and
// stbl_pf_fold2(0, 1, ...)'s partial of that stream, in one kernel (k_pf_fold2p). Variant v: 0 P 16, 1 P 32, 2 P 16 with two stages; +16 the
// stress control. n_pos 0: whether it takes the shape (its shared memory granted), nothing queued. 0: a shape it does not take.
int stbl_pf_fold2_post(int v, float *partial, const void *eo, const float *shared, const void *res, void *copy, const float *post, const float *comb,
                       const float *fn, int K, int hc, int dim, int n_pos, cudaStream_t st) {
    using namespace r3;
    if (hc != 4 || K != kPK || dim <= 0 || dim % kC || n_pos < 0) return 0;
    if (((uintptr_t)eo & 15) || ((uintptr_t)shared & 15) || ((uintptr_t)res & 15) || ((uintptr_t)copy & 15)) return 0;
    const PostArgs a{partial, (const __nv_bfloat16 *)eo, shared, (const __nv_bfloat16 *)res, (__nv_bfloat16 *)copy, post, comb, fn, dim, n_pos};
    switch (v) {
        case 0: return gop<16, 3, false>(a, st);
        case 1: return gop<32, 3, false>(a, st);
        case 2: return gop<16, 2, false>(a, st);
        case 16: return gop<16, 3, true>(a, st);
    }
    return 0;
}

}  // extern "C"
