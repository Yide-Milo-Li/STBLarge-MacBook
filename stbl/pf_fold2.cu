// DeepSeek-V4.1 prefill's mHC folds with their reads rewritten, every output bit the same (STBL_PF_PARTS G: core/pf_fast.cu pff_hc_fold,
// pff_hc_fold16 and pff_hc_fold_hb16 take variants 1, 2 and 3; U: models/deepseek_v41/prefill_dense.cu pf_back takes stbl_pf_sum_back).
//  - k_pf_fold2<SIDE, IN16, P, RED, PF, S>: pf_hbin.cu k_pf_hcf16 (SIDE 0, IN16; ops/pf_hcfold.cu k_pf_hcf<false> with FP32 x) and
//    k_pf_hbf16<RES16, false> (SIDE 1) with each thread's columns, its fmaf chains (columns in order from 0), warp_sum's tree (or RED 1:
//    the same pairs, a + b with the operands in warp_sum's order, 32 sums at once: lane l ends with sum l), the 8 warps in order and the
//    chunks' layout as there; what changes is where the values come from: a CTA takes P positions of one 1024-column chunk, its 96 weights
//    read once into registers (before pdl_wait: they are the layer's), the positions' inputs two at a time through a ring of S stages in
//    shared memory by 16-byte cp.async (PF: stage g + S's lines prefetched into L2 when stage g is issued), the copy (SIDE 0) and hb
//    (SIDE 1) written back from shared memory 16 bytes at a time.
//  - k_pf_fold2m<SIDE>: the same with the 24 products in two batches of 12 (48 weight registers, two CTAs an SM): SIDE 0 holds its 16
//    positions' inputs in shared memory for both batches, SIDE 1 its 8 positions' new stream (written in the first batch).
//  - k_pf_fold2_mix: pf_hbin.cu k_pf_bif_fin (the chunks of a position in order) and ops/prefill_ops.cu k_pf_hc_mixes (as it is there) in one
//    kernel: part written as k_pf_bif_fin writes it, the mixes from the same values.
//  - k_pf_sum_back: ops/prefill_ops.cu k_pf_moe_sum's expressions and pf_fuse.cu k_pff_back's in one pass (a thread per (position, d), hb in
//    place as there): sub_out's value is used where it is made, not stored and read back.
// Template flag NS (the bench's stress control only): the __syncthreads after a stage lands left out; it races, the engine never takes it.
// A compile unit of its own; the decode path never calls it.
#include "ops/common.cuh"

namespace {
namespace f2 {

constexpr int kC = 1024;  // columns a CTA (kBiC)
constexpr int kMix = 24, kS = kMix + 1;

struct Args {
    float *partial;              // [n_pos][chunks][25]
    const void *x;               // SIDE 0: the stream [n_pos][hc * dim] (BF16 / FP32); SIDE 1: sub_out [n_pos][dim] FP32
    const void *res;             // SIDE 1: the residual [n_pos][hc][dim] (BF16: R's copy / FP32)
    void *copy;                  // SIDE 0, BF16: x's rows stored here as they are (null: not stored)
    __nv_bfloat16 *hb;           // SIDE 1: the stream out [n_pos][hc * dim]
    const float *post, *comb;    // SIDE 1
    const float *fn;             // [24][hc * dim]
    int dim, n_pos;
};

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
__device__ __forceinline__ void wait_dyn(int n) {  // n of 0 .. 7
    switch (n) {
        case 0: wait<0>(); break;
        case 1: wait<1>(); break;
        case 2: wait<2>(); break;
        case 3: wait<3>(); break;
        case 4: wait<4>(); break;
        case 5: wait<5>(); break;
        case 6: wait<6>(); break;
        default: wait<7>(); break;
    }
}
__device__ __forceinline__ void pf_l2(const void *p) {
#if defined(__CUDA_ARCH__)
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
#endif
}

// RED 1: warp_sum of v[0 .. 31] at once. Step o keeps half the sums (the upper half when lane & o) and adds the partner's value of the same
// sum; after the five steps lane l holds sum l (v[0]). Each add takes its operands in lane 0's order in warp_sum (ops/common.cuh): the
// value from the lanes without bit o first, then the one from the lanes with it -- the lane without o adds own + partner, the lane with o
// partner + own -- so every sum is lane 0's tree with the same operands in the same places, NaN payloads included.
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

// a position's input bytes in a stage (SIDE 0: its 1024 values; SIDE 1: the residual's hc rows of the chunk's 1024 d, then sub_out's)
template <int SIDE, bool IN16>
__host__ __device__ constexpr int in_bytes() {
    return SIDE == 0 ? kC * (IN16 ? 2 : 4) : 4 * kC * (IN16 ? 2 : 4) + kC * 4;
}
template <int SIDE, bool IN16>
__host__ __device__ constexpr int stage_bytes() {
    return 2 * (in_bytes<SIDE, IN16>() + (SIDE == 1 ? kC * 2 : 0));
}
template <int SIDE, bool IN16, int S>
__host__ __device__ constexpr size_t fold2_smem() {
    return (size_t)S * stage_bytes<SIDE, IN16>() + 2 * 8 * 2 * kS * 4;
}

// stage gi (positions p0 + 2 gi, + 1) of chunk c into its slot; PF: stage gi + S's lines into L2 as well
template <int SIDE, bool IN16, bool PF, int S>
__device__ __forceinline__ void issue(const Args &a, uint8_t *ring, int c, int p0, int gi, int ng) {
    constexpr int IB = in_bytes<SIDE, IN16>(), ES = IN16 ? 2 : 4;
    if (gi < ng) {
        uint8_t *st = ring + (size_t)(gi % S) * stage_bytes<SIDE, IN16>();
        const size_t n = (size_t)4 * a.dim;
        const int d0 = c * kC % a.dim;
        for (int i = threadIdx.x; i < 2 * IB / 16; i += blockDim.x) {
            const int pp = i / (IB / 16), ci = i % (IB / 16), pos = p0 + 2 * gi + pp;
            if (pos >= a.n_pos) continue;
            const uint8_t *src;
            if (SIDE == 0) {
                src = (const uint8_t *)a.x + ((size_t)pos * n + (size_t)c * kC) * ES + 16 * ci;
            } else if (ci < 4 * kC * ES / 16) {
                const int r = ci / (kC * ES / 16), q = ci % (kC * ES / 16);
                src = (const uint8_t *)a.res + ((size_t)pos * n + (size_t)r * a.dim + d0) * ES + 16 * q;
            } else {
                src = (const uint8_t *)a.x + ((size_t)pos * a.dim + d0) * 4 + 16 * (ci - 4 * kC * ES / 16);
            }
            cp16(st + (size_t)pp * IB + 16 * ci, src);
            if (PF && gi + S < ng && !(ci & 7)) {
                const int pq = p0 + 2 * (gi + S) + pp;
                if (pq < a.n_pos) pf_l2(src + ((ptrdiff_t)pq - pos) * (SIDE == 0 || ci < 4 * kC * ES / 16 ? (ptrdiff_t)n * ES : (ptrdiff_t)a.dim * 4));
            }
        }
    }
    commit();
}

// a position's 4 values of this thread (columns c * 1024 + k * 256 + t) into acc (the fmaf chains of k_pf_hcf); SIDE 1: hc_post's value
// (k_pf_hbf16's expressions) first, stored into the stage's out (BF16)
template <int SIDE, bool IN16>
__device__ __forceinline__ void pos_acc(float (&acc)[kS], const float (&w)[4][kMix], const uint8_t *in, __nv_bfloat16 *out, const Args &a, int pos, int c) {
    const int t = threadIdx.x;
    if (SIDE == 0) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int lc = k * 256 + t;
            const float v = IN16 ? __bfloat162float(((const __nv_bfloat16 *)in)[lc]) : ((const float *)in)[lc];
#pragma unroll
            for (int m = 0; m < kMix; m++) acc[m] = fmaf(v, w[k][m], acc[m]);
            acc[kMix] = fmaf(v, v, acc[kMix]);
        }
    } else {
        constexpr int hc = 4;
        const int j = c * kC / a.dim;
        const float *cb = a.comb + (size_t)pos * hc * hc;
        const float pj = a.post[(size_t)pos * hc + j];
        const float *xs = (const float *)(in + 4 * kC * (IN16 ? 2 : 4));
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int lc = k * 256 + t;
            float s = 0.f;
            for (int r = 0; r < hc; r++) {
                const float rv = IN16 ? __bfloat162float(((const __nv_bfloat16 *)in)[r * kC + lc]) : ((const float *)in)[r * kC + lc];
                s = __fadd_rn(s, __fmul_rn(cb[r * hc + j], rv));
            }
            const float v = bf16r(__fadd_rn(__fmul_rn(pj, xs[lc]), s));
            out[lc] = __float2bfloat16_rn(v);
#pragma unroll
            for (int m = 0; m < kMix; m++) acc[m] = fmaf(v, w[k][m], acc[m]);
            acc[kMix] = fmaf(v, v, acc[kMix]);
        }
    }
}

template <int SIDE, bool IN16, int P, int RED, bool PF, int S, bool NS>
__global__ void __launch_bounds__(256, 1) k_pf_fold2(Args a) {
    extern __shared__ __align__(16) unsigned char f2_sm[];
    constexpr int IB = in_bytes<SIDE, IN16>(), SB = stage_bytes<SIDE, IN16>();
    const int n = 4 * a.dim, chunks = n / kC, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, c = blockIdx.x, p0 = blockIdx.y * P;
    uint8_t *ring = f2_sm;
    float *red = (float *)(f2_sm + (size_t)S * SB);  // [2][8][2 * 25]
    float w[4][kMix];
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
        for (int m = 0; m < kMix; m++) w[k][m] = a.fn[(size_t)m * n + (size_t)c * kC + k * 256 + threadIdx.x];
    pdl_wait();
    const int np = min(P, a.n_pos - p0), ng = (np + 1) / 2;
#pragma unroll
    for (int i = 0; i < S - 1; i++) issue<SIDE, IN16, PF, S>(a, ring, c, p0, i, ng);
    for (int gi = 0; gi < ng; gi++) {
        issue<SIDE, IN16, PF, S>(a, ring, c, p0, gi + S - 1, ng);
        wait<S - 1>();
        const uint8_t *st = ring + (size_t)(gi % S) * SB;
        if (SIDE == 0 && IN16 && a.copy) {  // this thread's own chunks, landed: the copy as they are
            for (int i = threadIdx.x; i < 2 * IB / 16; i += blockDim.x) {
                const int pp = i / (IB / 16), ci = i % (IB / 16), pos = p0 + 2 * gi + pp;
                if (pos < a.n_pos) *(uint4 *)((uint8_t *)a.copy + ((size_t)pos * n + (size_t)c * kC) * 2 + 16 * ci) = *(const uint4 *)(st + (size_t)pp * IB + 16 * ci);
            }
        }
        if (!NS) __syncthreads();
        float *rb = red + (size_t)(gi & 1) * 8 * 2 * kS;
#pragma unroll
        for (int pp = 0; pp < 2; pp++) {
            const int pos = p0 + 2 * gi + pp;
            if (pos >= a.n_pos) break;
            float acc[kS];
#pragma unroll
            for (int m = 0; m < kS; m++) acc[m] = 0.f;
            pos_acc<SIDE, IN16>(acc, w, st + (size_t)pp * IB, (__nv_bfloat16 *)(st + 2 * IB) + (size_t)pp * kC, a, pos, c);
            if (RED) {
                float v[32];
#pragma unroll
                for (int m = 0; m < 32; m++) v[m] = m < kS ? acc[m] : 0.f;
                const float s = tr_reduce(v, lane);
                if (lane < kS) rb[warp * 2 * kS + pp * kS + lane] = s;
            } else {
#pragma unroll
                for (int m = 0; m < kS; m++) {
                    const float s = warp_sum(acc[m]);
                    if (lane == 0) rb[warp * 2 * kS + pp * kS + m] = s;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < 2 * kS) {
            const int pp = threadIdx.x / kS, m = threadIdx.x % kS, pos = p0 + 2 * gi + pp;
            if (pos < a.n_pos) {
                float s = 0.f;
                for (int w8 = 0; w8 < 8; w8++) s += rb[w8 * 2 * kS + threadIdx.x];
                a.partial[((size_t)pos * chunks + c) * kS + m] = s;
            }
        }
        if (SIDE == 1) {  // the group's stream, 16 bytes a thread
            const int pp = threadIdx.x / (kC * 2 / 16), ci = threadIdx.x % (kC * 2 / 16), pos = p0 + 2 * gi + pp;
            if (pos < a.n_pos) *(uint4 *)(a.hb + (size_t)pos * n + (size_t)c * kC + 8 * ci) = *(const uint4 *)(st + 2 * IB + (size_t)pp * kC * 2 + 16 * ci);
        }
    }
    wait<0>();
}

// two batches of 12 products (and the sum of squares with the second): RED 1's reduction over 2 positions x 16 sums (lane l: position l / 16,
// sum l % 16 of the batch). SIDE 0: P 16, the 16 positions' inputs (8 groups of 2) issued at the start and kept; SIDE 1: P 8, a ring of two
// one-position stages, the new stream kept in shared memory (BF16) for the second batch.
template <int SIDE>
__host__ __device__ constexpr int m_P() {
    return SIDE == 0 ? 16 : 8;
}
template <int SIDE>
__host__ __device__ constexpr size_t fold2m_smem() {
    return SIDE == 0 ? (size_t)16 * kC * 2 + (size_t)8 * 16 * kS * 4 : (size_t)2 * in_bytes<1, true>() + (size_t)8 * kC * 2 + (size_t)8 * 8 * kS * 4;
}
template <int SIDE, bool NS>
__global__ void __launch_bounds__(256, 2) k_pf_fold2m(Args a) {
    extern __shared__ __align__(16) unsigned char f2_sm[];
    constexpr int P = m_P<SIDE>(), IB1 = in_bytes<1, true>();
    const int n = 4 * a.dim, chunks = n / kC, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, c = blockIdx.x, p0 = blockIdx.y * P, t = threadIdx.x;
    const int np = min(P, a.n_pos - p0);
    __nv_bfloat16 *vs = (__nv_bfloat16 *)f2_sm;  // SIDE 0: the inputs [16][1024]; SIDE 1: the new stream [8][1024]
    uint8_t *ring = f2_sm + (size_t)P * kC * 2;    // SIDE 1: two one-position stages
    float *red = (float *)(f2_sm + (SIDE == 0 ? (size_t)16 * kC * 2 : (size_t)2 * IB1 + (size_t)8 * kC * 2));  // [8][P * 25]
    const int d0 = c * kC % a.dim;
    float w[4][12];
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
        for (int m = 0; m < 12; m++) w[k][m] = a.fn[(size_t)m * n + (size_t)c * kC + k * 256 + t];
    pdl_wait();
    auto issue1 = [&](int pp) {  // SIDE 1: position pp's residual and sub_out into stage pp % 2
        if (pp < np) {
            uint8_t *st = ring + (size_t)(pp % 2) * IB1;
            const int pos = p0 + pp;
            for (int i = t; i < IB1 / 16; i += blockDim.x) {
                const uint8_t *src = i < 4 * kC * 2 / 16 ? (const uint8_t *)a.res + ((size_t)pos * n + (size_t)(i / (kC * 2 / 16)) * a.dim + d0) * 2 + 16 * (i % (kC * 2 / 16))
                                                         : (const uint8_t *)a.x + ((size_t)pos * a.dim + d0) * 4 + 16 * (i - 4 * kC * 2 / 16);
                cp16(st + 16 * i, src);
            }
        }
        commit();
    };
    if (SIDE == 0) {
        for (int gi = 0; gi < 8; gi++) {
            for (int i = t; i < 2 * kC * 2 / 16; i += blockDim.x) {
                const int pp = i / (kC * 2 / 16), ci = i % (kC * 2 / 16), pos = p0 + 2 * gi + pp;
                if (pos < a.n_pos) cp16((uint8_t *)vs + ((size_t)(2 * gi + pp) * kC) * 2 + 16 * ci, (const uint8_t *)a.x + ((size_t)pos * n + (size_t)c * kC) * 2 + 16 * ci);
            }
            commit();
        }
    } else {
        issue1(0);
    }
    // batch 0: products 0 .. 11
    for (int g2 = 0; g2 < (np + 1) / 2; g2++) {
        float acc[2][12];
#pragma unroll
        for (int pp = 0; pp < 2; pp++)
#pragma unroll
            for (int m = 0; m < 12; m++) acc[pp][m] = 0.f;
        if (SIDE == 0) {
            wait_dyn(7 - g2);
            if (a.copy)
                for (int i = t; i < 2 * kC * 2 / 16; i += blockDim.x) {
                    const int pp = i / (kC * 2 / 16), ci = i % (kC * 2 / 16), pos = p0 + 2 * g2 + pp;
                    if (pos < a.n_pos) *(uint4 *)((uint8_t *)a.copy + ((size_t)pos * n + (size_t)c * kC) * 2 + 16 * ci) = *(const uint4 *)((uint8_t *)vs + ((size_t)(2 * g2 + pp) * kC) * 2 + 16 * ci);
                }
            if (!NS) __syncthreads();
#pragma unroll
            for (int pp = 0; pp < 2; pp++) {
                if (2 * g2 + pp >= np) break;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float v = __bfloat162float(vs[(size_t)(2 * g2 + pp) * kC + k * 256 + t]);
#pragma unroll
                    for (int m = 0; m < 12; m++) acc[pp][m] = fmaf(v, w[k][m], acc[pp][m]);
                }
            }
        } else {
#pragma unroll
            for (int pp = 0; pp < 2; pp++) {
                const int q = 2 * g2 + pp;
                if (q >= np) break;
                issue1(q + 1);
                wait<1>();
                if (!NS) __syncthreads();
                const uint8_t *st = ring + (size_t)(q % 2) * IB1;
                constexpr int hc = 4;
                const int pos = p0 + q, j = c * kC / a.dim;
                const float *cb = a.comb + (size_t)pos * hc * hc;
                const float pj = a.post[(size_t)pos * hc + j];
                const float *xs = (const float *)(st + 4 * kC * 2);
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int lc = k * 256 + t;
                    float s = 0.f;
                    for (int r = 0; r < hc; r++) s = __fadd_rn(s, __fmul_rn(cb[r * hc + j], __bfloat162float(((const __nv_bfloat16 *)st)[r * kC + lc])));
                    const float v = bf16r(__fadd_rn(__fmul_rn(pj, xs[lc]), s));
                    vs[(size_t)q * kC + lc] = __float2bfloat16_rn(v);
#pragma unroll
                    for (int m = 0; m < 12; m++) acc[pp][m] = fmaf(v, w[k][m], acc[pp][m]);
                }
                __syncthreads();  // the stage read: the next issue goes over it
            }
        }
        float v[32];
#pragma unroll
        for (int i = 0; i < 32; i++) v[i] = (i & 15) < 12 ? acc[i >> 4][i & 15] : 0.f;
        const float s = tr_reduce(v, lane);
        if ((lane & 15) < 12 && 2 * g2 + (lane >> 4) < np) red[warp * P * kS + (2 * g2 + (lane >> 4)) * kS + (lane & 15)] = s;
    }
    wait<0>();
    __syncthreads();
    if (SIDE == 1) {  // the new stream, 16 bytes a thread
        for (int i = t; i < np * kC * 2 / 16; i += blockDim.x) {
            const int q = i / (kC * 2 / 16), ci = i % (kC * 2 / 16);
            *(uint4 *)(a.hb + (size_t)(p0 + q) * n + (size_t)c * kC + 8 * ci) = *(const uint4 *)((uint8_t *)vs + (size_t)q * kC * 2 + 16 * ci);
        }
    }
    // batch 1: products 12 .. 23 and the sum of squares
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
        for (int m = 0; m < 12; m++) w[k][m] = a.fn[(size_t)(12 + m) * n + (size_t)c * kC + k * 256 + t];
    for (int g2 = 0; g2 < (np + 1) / 2; g2++) {
        float acc[2][13];
#pragma unroll
        for (int pp = 0; pp < 2; pp++)
#pragma unroll
            for (int m = 0; m < 13; m++) acc[pp][m] = 0.f;
#pragma unroll
        for (int pp = 0; pp < 2; pp++) {
            if (2 * g2 + pp >= np) break;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const float v = __bfloat162float(vs[(size_t)(2 * g2 + pp) * kC + k * 256 + t]);
#pragma unroll
                for (int m = 0; m < 12; m++) acc[pp][m] = fmaf(v, w[k][m], acc[pp][m]);
                acc[pp][12] = fmaf(v, v, acc[pp][12]);
            }
        }
        float v[32];
#pragma unroll
        for (int i = 0; i < 32; i++) v[i] = (i & 15) < 13 ? acc[i >> 4][i & 15] : 0.f;
        const float s = tr_reduce(v, lane);
        if ((lane & 15) < 13 && 2 * g2 + (lane >> 4) < np) red[warp * P * kS + (2 * g2 + (lane >> 4)) * kS + 12 + (lane & 15)] = s;
    }
    __syncthreads();
    for (int i = t; i < np * kS; i += blockDim.x) {
        const int q = i / kS, m = i % kS;
        float s = 0.f;
        for (int w8 = 0; w8 < 8; w8++) s += red[w8 * P * kS + i];
        a.partial[((size_t)(p0 + q) * chunks + c) * kS + m] = s;
    }
}

// k_pf_bif_fin (pf_hbin.cu) and k_pf_hc_mixes (ops/prefill_ops.cu) of position blockIdx.x, 96 threads: part [position][65] written as
// k_pf_bif_fin writes it, then k_pf_hc_mixes' body (as it is there) on the same values.
__global__ void k_pf_fold2_mix(float *pre, float *post, float *comb, float *part, const float *partial, int chunks, const float *scale, const float *base,
                               int hc, int dim, int iters, float norm_eps, float hc_eps) {
    pdl_wait();
    pre += blockIdx.x * hc, post += blockIdx.x * hc, comb += blockIdx.x * hc * hc;
    const int n = hc * dim, mix = (2 + hc) * hc;
    __shared__ float mixes[65];
    if ((int)threadIdx.x < kS) {
        const float *q = partial + (size_t)blockIdx.x * chunks * kS + threadIdx.x;
        float s = 0.f;
        for (int c = 0; c < chunks; c++) s += q[(size_t)c * kS];
        part[(size_t)blockIdx.x * 65 + threadIdx.x] = s;
        mixes[threadIdx.x] = s;
    }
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

// k_pf_moe_sum's sub_out value of (position blockIdx.y, d) and k_pff_back on it (hb in place: this thread alone reads and writes hb[p][*][d])
__global__ void k_pf_sum_back(__nv_bfloat16 *hb, const __nv_bfloat16 *eo, const float *shared, const float *post, const float *comb, int K, int hc, int dim) {
    pdl_wait();
    const size_t p = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float v = 0.f;
    for (int r = 0; r < K; r++) v += __bfloat162float(eo[(p * K + r) * dim + d]);
    const float xv = bf16r(v + shared[p * dim + d]);
    constexpr int kMaxHc = 8;
    hb += p * hc * dim, post += p * hc, comb += p * hc * hc;
    float res[kMaxHc];
#pragma unroll
    for (int a = 0; a < kMaxHc; a++)
        if (a < hc) res[a] = __bfloat162float(hb[(size_t)a * dim + d]);
#pragma unroll
    for (int j = 0; j < kMaxHc; j++) {
        if (j >= hc) break;
        float s = 0.f;
#pragma unroll
        for (int a = 0; a < kMaxHc; a++)
            if (a < hc) s = __fadd_rn(s, __fmul_rn(comb[a * hc + j], res[a]));
        const float o = bf16r(__fadd_rn(__fmul_rn(post[j], xv), s));
        hb[(size_t)j * dim + d] = __float2bfloat16_rn(o);
    }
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
template <int SIDE, bool IN16, int P, int RED, bool PF, int S, bool NS>
int go(const Args &a, cudaStream_t st) {
    constexpr size_t smem = fold2_smem<SIDE, IN16, S>();
    static size_t granted = 48 * 1024;
    auto *k = k_pf_fold2<SIDE, IN16, P, RED, PF, S, NS>;
    if (!grant(k, smem, granted)) return 0;
    launch(k, dim3((unsigned)(4 * a.dim / kC), (unsigned)GRID(a.n_pos, P)), 256, smem, st, a);
    return 1;
}
template <int SIDE, bool NS>
int gom(const Args &a, cudaStream_t st) {
    constexpr size_t smem = fold2m_smem<SIDE>();
    static size_t granted = 48 * 1024;
    auto *k = k_pf_fold2m<SIDE, NS>;
    if (!grant(k, smem, granted)) return 0;
    launch(k, dim3((unsigned)(4 * a.dim / kC), (unsigned)GRID(a.n_pos, m_P<SIDE>())), 256, smem, st, a);
    return 1;
}

}  // namespace f2
}  // namespace

extern "C" {

// The folds of pf_hbin.cu / ops/pf_hcfold.cu into partial (stbl_pf_hcf_bytes of it), variant v (the bench's arms):
//   0 P 32, warp_sum; 1 P 32, RED 1; 2 P 16, RED 1; 3 two batches of 12 (k_pf_fold2m, BF16 only); 4 = 1 with the L2 prefetch;
//   +16: the stress control (the __syncthreads after a stage lands left out; 1 and 3 only).
// side 0: x [n_pos][hc * dim] (in16: BF16, copy not null gets its rows; else FP32, copy null) -- k_pf_hcf16 / k_pf_hcf<false>;
// side 1: x = sub_out [n_pos][dim] FP32, res [n_pos][hc][dim] (in16: BF16, else FP32), hb written -- k_pf_hbf16<RES16, false>.
// 0 (nothing queued): a shape or variant it does not take (hc not 4, dim not a multiple of 1024, no grant of its shared memory).
int stbl_pf_fold2(int side, int in16, int v, float *partial, const void *x, const void *res, void *copy, void *hb, const float *post, const float *comb,
                  const float *fn, int hc, int dim, int n_pos, cudaStream_t st) {
    using namespace f2;
    if (hc != 4 || dim % kC || n_pos <= 0 || !x || !fn || !partial || (side && (!res || !hb || !post || !comb)) || (!in16 && copy)) return 0;
    if (((uintptr_t)x & 15) || ((uintptr_t)res & 15) || ((uintptr_t)copy & 15) || ((uintptr_t)hb & 15)) return 0;
    const Args a{partial, x, res, copy, (__nv_bfloat16 *)hb, post, comb, fn, dim, n_pos};
    const int key = side * 1000 + in16 * 100 + v;
    switch (key) {
        case 100: return go<0, true, 32, 0, false, 8, false>(a, st);
        case 101: return go<0, true, 32, 1, false, 8, false>(a, st);
        case 102: return go<0, true, 16, 1, false, 8, false>(a, st);
        case 103: return gom<0, false>(a, st);
        case 104: return go<0, true, 32, 1, true, 8, false>(a, st);
        case 117: return go<0, true, 32, 1, false, 8, true>(a, st);
        case 119: return gom<0, true>(a, st);
        case 1: return go<0, false, 32, 1, false, 6, false>(a, st);
        case 1100: return go<1, true, 32, 0, false, 3, false>(a, st);
        case 1101: return go<1, true, 32, 1, false, 3, false>(a, st);
        case 1102: return go<1, true, 16, 1, false, 3, false>(a, st);
        case 1103: return gom<1, false>(a, st);
        case 1104: return go<1, true, 32, 1, true, 3, false>(a, st);
        case 1117: return go<1, true, 32, 1, false, 3, true>(a, st);
        case 1119: return gom<1, true>(a, st);
        case 1001: return go<1, false, 32, 1, false, 2, false>(a, st);
    }
    return 0;
}

// stbl_pf_hc_mixes_only after k_pf_bif_fin as one kernel (part [n_pos][65] written as k_pf_bif_fin writes it). 1 queued.
int stbl_pf_fold2_mix(float *pre, float *post, float *comb, float *part, const float *partial, int chunks, const float *scale, const float *base, int hc,
                      int dim, int iters, float norm_eps, float hc_eps, int n_pos, cudaStream_t st) {
    if (n_pos <= 0 || hc != 4) return 0;  // (the 25 sums of a fold with hc 4)
    launch(f2::k_pf_fold2_mix, dim3((unsigned)n_pos), 96, 0, st, pre, post, comb, part, partial, chunks, scale, base, hc, dim, iters, norm_eps, hc_eps);
    return 1;
}

// stbl_pf_moe_sum(sub_out, eo, shared, n, K, dim) then stbl_pff_back(hb, ..., sub_out, post, comb, hc, dim, n) as one kernel (sub_out not
// written). 0 (nothing queued): hc over 8.
int stbl_pf_sum_back(void *hb, const void *eo, const float *shared, const float *post, const float *comb, int K, int hc, int dim, int n, cudaStream_t st) {
    if (hc > 8 || hc <= 0 || n <= 0 || dim <= 0) return 0;
    launch(f2::k_pf_sum_back, dim3((unsigned)GRID(dim, 256), (unsigned)n), 256, 0, st, (__nv_bfloat16 *)hb, (const __nv_bfloat16 *)eo, shared, post, comb, K, hc,
           dim);
    return 1;
}

}  // extern "C"
