// STBL_PF_FAST=4 (core/pf_fast.cu pff_tc) for Hy4-flash's layer-wise prefill front (models/hy_v4_flash/prefill_tc.cu): the absorbed
// MLA attention of a segment of positions on BF16 MMAs (mma.sync m16n8k16, FP32 accumulation), and the small steps around it. A
// compile unit of its own, linked last: nothing else calls these kernels, and the decode path never does.
//
// stbl_hy_tc_attn, per position j of the segment and its keys (hy_keys' sets: a sliding layer's window; an indexed layer's keys up
// to q below dense_max, else the picked groups' 4 tokens each, then its own group up to q; a token at or past the segment's first
// position from the segment's rows kvs, else from the cache), as stbl_hy_attn_scores / _softmax / _value (ops/attn_mla.cu) compute
// them but for the order of the additions and one rounding:
//   1. S = bf16(qa . key) * scaling, qa rounded to BF16 (the decode kernels keep it FP32; the keys are BF16 rows) -- k_hytc_scores;
//   2. the softmax over the keys and the sink (x - max, exp, / sum, FP32), the probabilities as BF16 -- k_hytc_softmax;
//   3. olat = sum over the keys of p * the key's latent, FP32 -- k_hytc_value.
// stbl_hy_tc_gate: out = bf16(bf16(vo) * bf16(sigmoid(gate))) (k_attn_vup_gate's gate and roundings on the value up-projection vo).
// stbl_hy_tc_ring: the segment's rows into a sliding layer's ring, after its attention read the ring.
#include "ops/common.cuh"
#include "models/hy_v4_flash/kernels.h"

namespace {

constexpr int kTcH = 32;       // heads a block (2 MMA row tiles)
constexpr int kTcChunk = 256;  // keys a score block
constexpr int kTcCols = 128;   // latent columns a value block (8 warps x 2 tiles of 8)

// Position j's keys: their count; lo the first token of a contiguous range (own < 0), else own the start of its own group.
__device__ __forceinline__ int tc_span(const StblHyTcKeys &K, int j, int &lo, int &own) {
    const int q = K.pos0 + j;
    own = -1;
    if (K.dense_max > 0) {  // an indexed layer
        lo = 0;
        if (q < K.dense_max) return q + 1;
        own = q / 4 * 4;
        return 4 * K.gng + (q - own + 1);
    }
    lo = max(0, q - K.win + 1);
    return q - lo + 1;
}
// Key i's latent row (BF16, la values).
__device__ __forceinline__ const uint16_t *tc_row(const StblHyTcKeys &K, int j, int lo, int own, int i) {
    int t;
    if (own < 0) t = lo + i;
    else if (i < 4 * K.gng) t = K.picks[(size_t)j * K.gng + (i >> 2)] * 4 + (i & 3);
    else t = own + (i - 4 * K.gng);
    if (t >= K.pos0) return K.kvs + (size_t)(t - K.pos0) * K.la;
    return K.cache + (size_t)(K.ring ? t % K.ring : t) * K.la;
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const uint32_t *)&v;
}
__device__ __forceinline__ uint16_t bf16_bits(float x) {
    const __nv_bfloat16 b = __float2bfloat16_rn(x);
    return *(const uint16_t *)&b;
}

// D += A B, m16n8k16, BF16 operands, FP32 accumulation (lane g = lane / 4, t = lane % 4: a0 row g, k 2t..2t+1, a1 row g + 8, a2 / a3
// the same at k + 8; b0 k 2t..2t+1 column g, b1 at k + 8; c0 / c1 row g columns 2t, 2t + 1, c2 / c3 row g + 8).
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// The A fragment of rows m0.. of a BF16 matrix (ld elements a row; 4-byte aligned pairs), k0.. .
__device__ __forceinline__ void frag_a(uint32_t (&a)[4], const uint16_t *s, size_t ld, int m0, int k0, int g, int t) {
    const uint16_t *p = s + (size_t)(m0 + g) * ld + k0 + 2 * t;
    a[0] = *(const uint32_t *)p;
    a[1] = *(const uint32_t *)(p + 8 * ld);
    a[2] = *(const uint32_t *)(p + 8);
    a[3] = *(const uint32_t *)(p + 8 * ld + 8);
}

// grid (heads / 32, chunks of 256 keys, positions), 256 threads; dynamic shared memory 32 (la + 8) BF16 + 256 pointers. Block: the
// 32 heads' absorbed queries as BF16 in shared memory, the chunk's key rows' addresses; warp w the 8-key tiles w, w + 8, .. of the
// chunk, lane g's B fragments straight from key row g of the tile.
__global__ void __launch_bounds__(256) k_hytc_scores(float *S, size_t lds, const float *qa, StblHyTcKeys K, int heads, float scaling) {
    extern __shared__ __align__(16) unsigned char tc_sm[];
    pdl_wait();
    const int j = blockIdx.z, h0 = blockIdx.x * kTcH, i0 = blockIdx.y * kTcChunk, la = K.la, ldq = la + 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    int lo, own;
    const int nk = tc_span(K, j, lo, own);
    if (i0 >= nk) return;
    uint16_t *qs = (uint16_t *)tc_sm;
    const uint16_t **rp = (const uint16_t **)(tc_sm + (size_t)kTcH * ldq * 2);
    const float *qj = qa + ((size_t)j * heads + h0) * la;
    for (int i = threadIdx.x; i < kTcH * la / 2; i += blockDim.x) {
        const int h = 2 * i / la, k = 2 * i % la;
        const float2 v = *(const float2 *)(qj + (size_t)h * la + k);
        *(uint32_t *)(qs + (size_t)h * ldq + k) = pack_bf16(v.x, v.y);
    }
    for (int i = threadIdx.x; i < kTcChunk; i += blockDim.x) rp[i] = i0 + i < nk ? tc_row(K, j, lo, own, i0 + i) : nullptr;
    __syncthreads();
    for (int n0 = warp * 8; n0 < kTcChunk && i0 + n0 < nk; n0 += 64) {
        const uint16_t *r = rp[n0 + g];
        float c[2][4] = {};
        for (int k0 = 0; k0 < la; k0 += 16) {
            uint32_t b0 = 0, b1 = 0;
            if (r) b0 = *(const uint32_t *)(r + k0 + 2 * t), b1 = *(const uint32_t *)(r + k0 + 2 * t + 8);
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                uint32_t a[4];
                frag_a(a, qs, ldq, 16 * mt, k0, g, t);
                mma16816(c[mt], a, b0, b1);
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h = 16 * mt + g + 8 * (e >> 1), i = i0 + n0 + 2 * t + (e & 1);
                if (i < nk) S[((size_t)j * heads + h0 + h) * lds + i] = __fmul_rn(bf16r(c[mt][e]), scaling);
            }
    }
}

// A warp a (position, head) row: the softmax with the sink (no sink: sinks null), the probabilities as BF16 into P, zeros past the
// keys up to the next multiple of 16 (the weighted sum's MMA steps).
__global__ void k_hytc_softmax(uint16_t *P, size_t ldp, const float *S, size_t lds, const float *sinks, StblHyTcKeys K, int heads, int rows) {
    pdl_wait();
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int j = row / heads, h = row % heads;
    int lo, own;
    const int nk = tc_span(K, j, lo, own), npad = (nk + 15) & ~15;
    const float *s = S + (size_t)row * lds;
    uint16_t *p = P + (size_t)row * ldp;
    const float sink = sinks ? sinks[h] : -INFINITY;
    float m = sink;
    for (int i = lane; i < nk; i += 32) m = fmaxf(m, s[i]);
    m = warp_max(m);
    float sum = 0.f;
    for (int i = lane; i < nk; i += 32) sum += expf(s[i] - m);
    sum = warp_sum(sum);
    const float tot = (sinks ? expf(sink - m) : 0.f) + sum;
    for (int i = lane; i < npad; i += 32) p[i] = i < nk ? bf16_bits(expf(s[i] - m) / tot) : (uint16_t)0;
}

// grid (heads / 32, rank / 128, positions), 256 threads; dynamic shared memory: the position's key rows' addresses (padded to 16).
// Block: 32 heads x 128 latent columns; warp w columns 16 w .. (2 tiles of 8); A = the heads' probabilities (P rows), B(key, column)
// = the key's latent value, k over the keys in steps of 16.
__global__ void __launch_bounds__(256) k_hytc_value(float *olat, const uint16_t *P, size_t ldp, StblHyTcKeys K, int heads, int rank) {
    extern __shared__ __align__(16) unsigned char tc_sm[];
    pdl_wait();
    const int j = blockIdx.z, h0 = blockIdx.x * kTcH, c0 = blockIdx.y * kTcCols + (threadIdx.x >> 5) * 16;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int lo, own;
    const int nk = tc_span(K, j, lo, own), npad = (nk + 15) & ~15;
    const uint16_t **rp = (const uint16_t **)tc_sm;
    for (int i = threadIdx.x; i < npad; i += blockDim.x) rp[i] = i < nk ? tc_row(K, j, lo, own, i) : nullptr;
    __syncthreads();
    const uint16_t *pj = P + ((size_t)j * heads + h0) * ldp;
    float acc[2][2][4] = {};
    for (int k0 = 0; k0 < npad; k0 += 16) {
        uint32_t a[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++) frag_a(a[mt], pj, ldp, 16 * mt, k0, g, t);
        const uint16_t *r0 = rp[k0 + 2 * t], *r1 = rp[k0 + 2 * t + 1], *r2 = rp[k0 + 2 * t + 8], *r3 = rp[k0 + 2 * t + 9];
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            const int col = c0 + 8 * nt + g;
            const uint32_t b0 = (uint32_t)(r0 ? r0[col] : 0) | (uint32_t)(r1 ? r1[col] : 0) << 16;
            const uint32_t b1 = (uint32_t)(r2 ? r2[col] : 0) | (uint32_t)(r3 ? r3[col] : 0) << 16;
#pragma unroll
            for (int mt = 0; mt < 2; mt++) mma16816(acc[mt][nt], a[mt], b0, b1);
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h = 16 * mt + g + 8 * (e >> 1), col = c0 + 8 * nt + 2 * t + (e & 1);
                olat[((size_t)j * heads + h0 + h) * rank + col] = acc[mt][nt][e];
            }
}

__global__ void k_hytc_gate(float *out, const float *vo, const float *gate, size_t n) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!gate) {  // no output gate: the attention output as it is
        out[i] = bf16r(vo[i]);
        return;
    }
    const float g = bf16r(1.f / (1.f + expf(-gate[i])));
    out[i] = bf16r(__fmul_rn(bf16r(vo[i]), g));
}

// Row blockIdx.x of kvs (la values) into the ring row (pos0 + blockIdx.x) % ring.
__global__ void k_hytc_ring(uint16_t *cache, const uint16_t *kvs, int pos0, int ring, int la) {
    pdl_wait();
    const int j = blockIdx.x;
    for (int i = threadIdx.x; i < la; i += blockDim.x) cache[(size_t)((pos0 + j) % ring) * la + i] = kvs[(size_t)j * la + i];
}

size_t tc_scores_smem(int la) { return (size_t)kTcH * (la + 8) * 2 + (size_t)kTcChunk * sizeof(void *); }

}  // namespace

extern "C" {

int stbl_hy_tc_attn(float *olat, float *S, uint16_t *P, size_t ld, const float *qa, const StblHyTcKeys *K, const float *sinks, int n, int heads,
                    int rank, float scaling, int nmax, cudaStream_t st) {
    const size_t npad = (size_t)(nmax + 15) & ~(size_t)15;
    if (n < 1 || heads % kTcH || K->la % 16 || K->la > 1024 || rank % kTcCols || rank > K->la || nmax < 1 || ld < npad || ld % 2 ||
        npad * sizeof(void *) > 48 * 1024 || tc_scores_smem(K->la) > 48 * 1024 || (K->dense_max <= 0 && K->win < 1))
        return 0;
    launch(k_hytc_scores, dim3(heads / kTcH, (unsigned)((nmax + kTcChunk - 1) / kTcChunk), n), 256, tc_scores_smem(K->la), st, S, ld, qa, *K, heads,
           scaling);
    launch(k_hytc_softmax, (unsigned)GRID(n * heads, 8), 256, 0, st, P, ld, (const float *)S, ld, sinks, *K, heads, n * heads);
    launch(k_hytc_value, dim3(heads / kTcH, rank / kTcCols, n), 256, npad * sizeof(void *), st, olat, (const uint16_t *)P, ld, *K, heads, rank);
    return 1;
}

void stbl_hy_tc_gate(float *out, const float *vo, const float *gate, size_t n, cudaStream_t st) {
    if (n) launch(k_hytc_gate, (unsigned)GRID(n, 256), 256, 0, st, out, vo, gate, n);
}

void stbl_hy_tc_ring(uint16_t *cache, const uint16_t *kvs, int pos0, int ring, int la, int n, cudaStream_t st) {
    if (n > 0 && ring > 0) launch(k_hytc_ring, (unsigned)n, 128, 0, st, cache, kvs, pos0, ring, la);
}

}  // extern "C"
