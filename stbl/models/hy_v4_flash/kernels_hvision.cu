// Hy4-flash vision tower: the device steps the Qwen tower's kernels do not have (vision.h). A compile unit linked last
// (stbl/Makefile HY_VISION_LAST); nothing here runs for a text-only request.
//   LayerNorm   nn.LayerNorm(dim, eps = rms_norm_eps): torch's vectorized Welford form, the Qwen tower's kernel text with eps a
//               parameter (its own kernel there keeps 1e-6 as a constant: that kernel is not changed)
//   positions   embeddings + interpolate_pos_encoding(...).to(BF16): one BF16 add of the host's table (stbl_hv_pos_table)
//   merger      the 2 x 2 Conv2d as a GEMM over each merged block's (channel, kh, kw) values (the weight's own order); the newline
//               vector after each merged row (modeling 961-983)
//   linear      (tiled, STBL_HV_GEMM) the Qwen tower's BF16 GEMM (models/qwen4_exp/kernels_vision.cu kv_gemm: the MMA chain over k
//               in chunks of 16 in order, one fp32 accumulator an output, its epilogue) by tiles of 128 x 128 through shared memory:
//               the GLM tower's kg_gemm_tiled text (models/glm5_next/vision_kernels.cu on the glm-images branch, kinds 0 .. 2, fp32
//               input), with kv_gemm's epilogue; every output the same operands into the same accumulator in the same order;
//               kinds 3 / 4: kind 1 / 0, then kv_gelu's erf GELU on that value (STBL_HV_FUSE: the GELU pass folded in)
//   attention   (STBL_HV_FATTN) kva_mma in mode 3 (models/qwen4_exp/kernels_vattn.cu: FlashAttention-2's order and forms, head-dim
//               chunks of 16 with zeros past hd) per query row, its text; the data's way in is the GLM tower's kg_attn<8, cp.async>
//               (a block 128 queries, 8 warps of 16 rows, K / V tiles of 64 keys by cp.async into two shared tiles, their MMA
//               fragments by ldmatrix) over q, k, v packed BF16 [3][heads][n][16 kC] with zeros past hd
#include <math.h>

#include <stdexcept>
#include <type_traits>
#include <string>

#include "ops/common.cuh"
#include "models/hy_v4_flash/vision.h"

namespace {

__device__ __forceinline__ float hv_bfw(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

// torch's WelfordDataLN (layer_norm_kernel.cu 140-203, v2.14.0), as kernels_vision.cu's KvW / kv_w_add / kv_w_comb
struct HvW {
    float mean, m2, count;
};
template <int kFma>
__device__ __forceinline__ HvW hv_w_add(float v, HvW a) {
    const float delta = __fsub_rn(v, a.mean), nc = __fadd_rn(a.count, 1.f), inv = __fdiv_rn(1.f, nc);
    const float nm = kFma ? __fmaf_rn(delta, inv, a.mean) : __fadd_rn(a.mean, __fmul_rn(delta, inv));
    const float dd = __fsub_rn(v, nm);
    return {nm, kFma ? __fmaf_rn(delta, dd, a.m2) : __fadd_rn(a.m2, __fmul_rn(delta, dd)), nc};
}
template <int kFma>
__device__ __forceinline__ HvW hv_w_comb(HvW a, HvW b) {
    const float delta = __fsub_rn(b.mean, a.mean), cnt = __fadd_rn(a.count, b.count);
    if (cnt == 0.f) return {0.f, 0.f, 0.f};
    const float coef = __fdiv_rn(1.f, cnt), na = __fmul_rn(a.count, coef), nb = __fmul_rn(b.count, coef);
    const float mean = kFma == 1   ? __fmaf_rn(na, a.mean, __fmul_rn(nb, b.mean))
                       : kFma == 2 ? __fmaf_rn(nb, b.mean, __fmul_rn(na, a.mean))
                                   : __fadd_rn(__fmul_rn(na, a.mean), __fmul_rn(nb, b.mean));
    const float t = __fmul_rn(__fmul_rn(__fmul_rn(delta, delta), a.count), nb), s = __fadd_rn(a.m2, b.m2);
    return {mean, kFma ? __fmaf_rn(__fmul_rn(__fmul_rn(delta, delta), a.count), nb, s) : __fadd_rn(s, t), cnt};
}
__device__ __forceinline__ float hv_shfl_down(float v, int o) { return __shfl_down_sync(0xffffffffu, v, o); }

// two BF16 values (exact in fp32) into a bf16x2 register, the lower k first
__device__ __forceinline__ uint32_t hv_pack(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }

__device__ __forceinline__ void hv_mma(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ldmatrix (m8n8, b16, from shared memory): x4 four 8 x 8 matrices, each lane giving one row's address (lane l: matrix l / 8, its row
// l % 8); a lane (g, t) = (lane / 4, lane % 4) gets of matrix j the pair at row g, columns 2 t, 2 t + 1 in register j
__device__ __forceinline__ void hv_ldm4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *row) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

struct HvG {
    float *y;
    const float *x, *res;
    const uint16_t *w, *bias;
    float ws2;
    int rows, k, n;
    int group;  // the raster: 1 the N tiles of an M tile one after another; g > 1 g M tiles over every N tile in turn
    uint16_t *pk;          // kind 5: kind 1's values as BF16 into the attention's pack [3][heads][n][kD] (rows = 3 heads hd: q, k, v)
    int heads, hd, kD;
    const uint16_t *xb;  // kinds 8 + k: x as BF16 bits [n][k]
    uint16_t *yb;        // kinds 10, 11: the output as BF16 bits [n][rows] (10: the residual stream, read and written in place)
};

// kv_gemm's epilogue: kind 0 bf16(bf16(acc) + bias); 1 bf16(acc ws2 + bias); 2 bf16(bf16(acc ws2 + bias) + res)
// kv_gelu<1, 0>'s arithmetic (the erf GELU) on one value, BF16 once
__device__ __forceinline__ float hv_gelu1(float v) {
    return bf16r(__fmul_rn(__fmul_rn(v, 0.5f), __fadd_rn(1.f, erff(__fmul_rn(v, 0.70710678118654752440f)))));
}

template <int kKind>
__device__ __forceinline__ float hv_epi(const HvG &g, float acc, int m, int r) {
    const float bias = hv_bfw(g.bias[r]);
    if (kKind == 0) return bf16r(__fadd_rn(bf16r(acc), bias));
    if (kKind == 4) return hv_gelu1(bf16r(__fadd_rn(bf16r(acc), bias)));
    const float t = bf16r(__fadd_rn(__fmul_rn(acc, g.ws2), bias));
    if (kKind == 3) return hv_gelu1(t);
    return kKind == 1 ? t : bf16r(__fadd_rn(t, g.res[(size_t)m * g.rows + r]));
}

// A block: 128 positions (M) x 128 output rows (N), 8 warps as 4 (M) x 2 (N), a warp 32 positions x 64 rows = 2 x 8 MMA tiles; k in
// steps of 32 through shared memory (two buffers: the next step's tiles read into registers while this step's MMAs run), each step
// two chunks of 16 in order. Shared rows of 32 + 8 BF16. x [n][k] fp32 (BF16 values), w [rows][k] BF16; k % 16 == 0 (kv_gemm's).
// Kinds 8 + k (k = 2, 3, 5: STBL_HV_ABF): kind k with x read as BF16 bits (xb), the Inkling tower's BF16 fetch (models/inkling2/
// kernels_vision.cu iv_gemm: 8 values a load, stored as read) — the bits hv_pack takes from those fp32 values, so the same operands
// into the same MMAs; 10 the residual from and into yb (BF16 bits, in place), 11 kind 3's value as BF16 bits into yb, 13 the pack.
constexpr int kHM = 128, kHN = 128, kHK = 32, kHS = kHK + 8;

__device__ __forceinline__ void hv_tile(const HvG &g, int &m0, int &n0) {
    const int nN = gridDim.x, nM = gridDim.y, L = blockIdx.y * nN + blockIdx.x, G = g.group > 1 ? g.group : 1;
    const int first = L / (G * nN) * G, gs = min(nM - first, G), r = L % (G * nN);
    m0 = (first + r % gs) * kHM, n0 = (r / gs) * kHN;
}

template <int kKind>
__global__ void __launch_bounds__(256) hv_gemm_tiled(HvG g) {
    constexpr bool kB = kKind >= 8;  // x as BF16 bits
    constexpr int kE = kKind & 7;    // the epilogue's kind
    pdl_wait();
    __shared__ __align__(16) uint16_t As[2][kHM][kHS];
    __shared__ __align__(16) uint16_t Bs[2][kHN][kHS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    int m0, n0;
    hv_tile(g, m0, n0);
    float c[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    float4 ra[4];  // A: 128 rows x 32 k fp32 = 1024 float4, 4 a thread
    uint4 rab[2];  // A (kB): 128 rows x 32 k BF16 = 512 chunks of 8, 2 a thread
    uint4 rb[2];   // B: 128 rows x 32 k BF16 = 512 chunks of 8, 2 a thread
    auto fetch = [&](int k0) {
        if constexpr (kKind >= 8) {  // kB (a lambda takes the template parameter, not the kernel's constexpr local)
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8, m = m0 + row, kk = k0 + kc;
                rab[i] = (m < g.n && kk < g.k) ? *(const uint4 *)(g.xb + (size_t)m * g.k + kk) : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int idx = tid + i * 256, row = idx >> 3, kc = (idx & 7) * 4, m = m0 + row, kk = k0 + kc;
                ra[i] = (m < g.n && kk < g.k) ? *(const float4 *)(g.x + (size_t)m * g.k + kk) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8, r = n0 + row, kk = k0 + kc;
            rb[i] = (r < g.rows && kk < g.k) ? *(const uint4 *)(g.w + (size_t)r * g.k + kk) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto stash = [&](int buf) {
        if constexpr (kKind >= 8) {  // kB
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8;
                *(uint4 *)&As[buf][row][kc] = rab[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int idx = tid + i * 256, row = idx >> 3, kc = (idx & 7) * 4;
                uint32_t *d = (uint32_t *)&As[buf][row][kc];
                d[0] = hv_pack(ra[i].x, ra[i].y), d[1] = hv_pack(ra[i].z, ra[i].w);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8;
            uint32_t *d = (uint32_t *)&Bs[buf][row][kc];
            d[0] = rb[i].x, d[1] = rb[i].y, d[2] = rb[i].z, d[3] = rb[i].w;
        }
    };
    const int steps = (g.k + kHK - 1) / kHK;
    fetch(0);
    stash(0);
    __syncthreads();
    for (int s = 0; s < steps; s++) {
        const int cur = s & 1;
        if (s + 1 < steps) fetch((s + 1) * kHK);
#pragma unroll
        for (int kk = 0; kk < kHK; kk += 16) {
            if (s * kHK + kk >= g.k) break;  // past the end (k % 32 == 16): no chunk of zeros runs (kv_gemm stops there too)
            uint32_t a[2][4], b[8][2];
            const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
            for (int i = 0; i < 2; i++)
                hv_ldm4(a[i][0], a[i][1], a[i][2], a[i][3], &As[cur][wm * 32 + i * 16 + (mi & 1) * 8 + mr][kk + (mi >> 1) * 8]);
#pragma unroll
            for (int j = 0; j < 8; j += 2)
                hv_ldm4(b[j][0], b[j][1], b[j + 1][0], b[j + 1][1], &Bs[cur][wn * 64 + (j + (mi >> 1)) * 8 + mr][kk + (mi & 1) * 8]);
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) hv_mma(c[i][j], a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
        }
        if (s + 1 < steps) stash(cur ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int ma = m0 + wm * 32 + i * 16 + gr, mb = ma + 8;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int r = n0 + wn * 64 + j * 8 + 2 * t;
            if (r >= g.rows) continue;
            if constexpr (kE == 5) {  // r, r + 1 in one head (hd even, r even): their pack row of q, k or v
                const int dimq = g.heads * g.hd, part = r / dimq, h = r % dimq / g.hd, d = r % g.hd;
                const size_t base = ((size_t)part * g.heads + h) * g.n;
                if (ma < g.n) {
                    uint16_t *q = g.pk + (base + ma) * g.kD + d;
                    q[0] = (uint16_t)(__float_as_uint(hv_epi<1>(g, c[i][j][0], ma, r)) >> 16), q[1] = (uint16_t)(__float_as_uint(hv_epi<1>(g, c[i][j][1], ma, r + 1)) >> 16);
                }
                if (mb < g.n) {
                    uint16_t *q = g.pk + (base + mb) * g.kD + d;
                    q[0] = (uint16_t)(__float_as_uint(hv_epi<1>(g, c[i][j][2], mb, r)) >> 16), q[1] = (uint16_t)(__float_as_uint(hv_epi<1>(g, c[i][j][3], mb, r + 1)) >> 16);
                }
                continue;
            }
            if constexpr (kB) {  // kinds 10, 11: the pair (r, r + 1) as one 32-bit word of BF16 bits (rows even, r even)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int m = h ? mb : ma;
                    if (m >= g.n) continue;
                    uint32_t *q = (uint32_t *)(g.yb + (size_t)m * g.rows + r);
                    float v0, v1;
                    if constexpr (kE == 2) {  // hv_epi<2>'s sum with the residual's BF16 value
                        const uint32_t w = *q;
                        v0 = bf16r(__fadd_rn(hv_epi<1>(g, c[i][j][2 * h], m, r), hv_bfw((uint16_t)w)));
                        v1 = bf16r(__fadd_rn(hv_epi<1>(g, c[i][j][2 * h + 1], m, r + 1), hv_bfw((uint16_t)(w >> 16))));
                    } else {
                        v0 = hv_epi<kE>(g, c[i][j][2 * h], m, r), v1 = hv_epi<kE>(g, c[i][j][2 * h + 1], m, r + 1);
                    }
                    *q = hv_pack(v0, v1);
                }
                continue;
            }
            if (ma < g.n) {
                float *o = g.y + (size_t)ma * g.rows + r;
                o[0] = hv_epi<kE>(g, c[i][j][0], ma, r), o[1] = hv_epi<kE>(g, c[i][j][1], ma, r + 1);
            }
            if (mb < g.n) {
                float *o = g.y + (size_t)mb * g.rows + r;
                o[0] = hv_epi<kE>(g, c[i][j][2], mb, r), o[1] = hv_epi<kE>(g, c[i][j][3], mb, r + 1);
            }
        }
    }
}

constexpr int kVec = 4;
template <int kFma, int kSwap>
__device__ __forceinline__ HvW hv_ln_comb(HvW self, HvW other) {
    return kSwap ? hv_w_comb<kFma>(other, self) : hv_w_comb<kFma>(self, other);
}
// one row a block of kThreads; the reduction as kernels_vision.cu kv_layernorm; rstd = rsqrt(var + eps). kForm: bit 0 the swapped
// combine (STBL_HV_LN_SWAP); bit 1 (STBL_HV_ABF) x and y BF16 bits (uint16_t [n][dim]) in place of fp32 of BF16 values: the same values
template <int kFma, int kThreads, int kForm>
__global__ void __launch_bounds__(kThreads) hv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int dim, float eps) {
    constexpr int kSwap = kForm & 1;
    constexpr bool kB = (kForm & 2) != 0;
    pdl_wait();
    __shared__ float buf[3 * (kThreads / 32)];
    const float *xr = x + (size_t)blockIdx.x * dim;
    const uint16_t *xh = (const uint16_t *)x + (size_t)blockIdx.x * dim;  // kB
    const int t = threadIdx.x, lane = t & 31, wy = t >> 5, nwarp = kThreads / 32, nvec = dim / kVec;
    HvW wd = {0.f, 0.f, 0.f};
    for (int i = t; i < nvec; i += kThreads)
        for (int ii = 0; ii < kVec; ii++) wd = hv_w_add<kFma>(kB ? hv_bfw(xh[i * kVec + ii]) : xr[i * kVec + ii], wd);
    for (int o = 16; o > 0; o >>= 1) {
        const HvW o2 = {hv_shfl_down(wd.mean, o), hv_shfl_down(wd.m2, o), hv_shfl_down(wd.count, o)};
        wd = hv_ln_comb<kFma, kSwap>(wd, o2);
    }
    for (int off = nwarp / 2; off > 0; off /= 2) {
        if (lane == 0 && wy >= off && wy < 2 * off) {
            const int k = wy - off;
            buf[2 * k] = wd.mean, buf[2 * k + 1] = wd.m2, buf[2 * nwarp + k] = wd.count;
        }
        __syncthreads();
        if (lane == 0 && wy < off) wd = hv_ln_comb<kFma, kSwap>(wd, HvW{buf[2 * wy], buf[2 * wy + 1], buf[2 * nwarp + wy]});
        __syncthreads();
    }
    if (t == 0) buf[0] = wd.mean, buf[1] = __fdiv_rn(wd.m2, (float)dim);
    __syncthreads();
    const float mean = buf[0], rstd = rsqrtf(__fadd_rn(buf[1], eps));
    float *yr = y + (size_t)blockIdx.x * dim;
    uint16_t *yh = (uint16_t *)y + (size_t)blockIdx.x * dim;  // kB
    for (int i = t; i < nvec; i += kThreads)
        for (int ii = 0; ii < kVec; ii++) {
            const int c = i * kVec + ii;
            const float g = hv_bfw(w[c]), z = __fmul_rn(rstd, __fsub_rn(kB ? hv_bfw(xh[c]) : xr[c], mean));
            const float v = bf16r(kFma ? __fmaf_rn(g, z, hv_bfw(b[c])) : __fadd_rn(__fmul_rn(g, z), hv_bfw(b[c])));
            if constexpr (kB) yh[c] = (uint16_t)(__float_as_uint(v) >> 16);
            else yr[c] = v;
        }
}

// h = bf16(h + pos): the embeddings (BF16 values) plus the BF16 position grid
__global__ void hv_pos_add(float *h, const uint16_t *pos, size_t count) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < count) h[i] = bf16r(__fadd_rn(h[i], hv_bfw(pos[i])));
}

// m [nm][dim mg2]: merged block r's value (c, s) = x[rows[r mg2 + s]][c] (s = kh merge + kw: Conv2d's [out][c][kh][kw] order)
__global__ void hv_im2col(float *m, const float *x, const int *rows, int nm, int dim, int mg2) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, per = (size_t)dim * mg2;
    if (i >= (size_t)nm * per) return;
    const int r = (int)(i / per), j = (int)(i % per), c = j / mg2, s = j % mg2;
    m[i] = x[(size_t)rows[r * mg2 + s] * dim + c];
}

// out token t: the merged row src[t] of o (BF16 values), or the newline vector (src -1)
__global__ void hv_newline(uint16_t *out, const float *o, const uint16_t *nl, const int *src, int tokens, int dim) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)tokens * dim) return;
    const int t = (int)(i / dim), c = (int)(i % dim), s = src[t];
    out[i] = s < 0 ? nl[c] : (uint16_t)(__float_as_uint(o[(size_t)s * dim + c]) >> 16);
}

template <int kFma, int kThreads>
void hv_ln(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, int form, cudaStream_t st) {
    if (form == 1) launch(hv_layernorm<kFma, kThreads, 1>, dim3((unsigned)n), kThreads, 0, st, y, x, w, b, dim, eps);
    else if (form == 0) launch(hv_layernorm<kFma, kThreads, 0>, dim3((unsigned)n), kThreads, 0, st, y, x, w, b, dim, eps);
    else if (form == 3) launch(hv_layernorm<kFma, kThreads, 3>, dim3((unsigned)n), kThreads, 0, st, y, x, w, b, dim, eps);
    else launch(hv_layernorm<kFma, kThreads, 2>, dim3((unsigned)n), kThreads, 0, st, y, x, w, b, dim, eps);
}
template <int kFma>
void hv_ln_t(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, int threads, int form, cudaStream_t st) {
    if (threads == 128) hv_ln<kFma, 128>(y, x, w, b, n, dim, eps, form, st);
    else if (threads == 256) hv_ln<kFma, 256>(y, x, w, b, n, dim, eps, form, st);
    else if (threads == 512) hv_ln<kFma, 512>(y, x, w, b, n, dim, eps, form, st);
    else throw std::runtime_error("stbl_hv_layernorm: threads " + std::to_string(threads));
}

// ---------------------------------------------------------------------------------------------------- attention (STBL_HV_FATTN)
constexpr int kVW = 8, kVQ = 16 * kVW, kVK = 64;

// q, k, v of qkv [n][3][heads][hd] (fp32, BF16 values) -> pack [3][heads][n][kD] BF16 with zeros past hd: a thread 8 values (hd % 8 == 0)
__global__ void hv_pack_qkv(uint16_t *pack, const float *qkv, int n, int heads, int hd, int kD) {
    pdl_wait();
    const int cpr = kD / 8;
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, per = (size_t)3 * heads * cpr;
    if (i >= (size_t)n * per) return;
    const int r = (int)(i / per), rest = (int)(i % per), part = rest / (heads * cpr), h = rest / cpr % heads, c = rest % cpr;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (8 * c < hd) {
        const float *x = qkv + (size_t)r * 3 * heads * hd + (size_t)part * heads * hd + (size_t)h * hd + 8 * c;
        const float4 a = *(const float4 *)x, b = *(const float4 *)(x + 4);
        v.x = hv_pack(a.x, a.y), v.y = hv_pack(a.z, a.w), v.z = hv_pack(b.x, b.y), v.w = hv_pack(b.z, b.w);
    }
    *(uint4 *)(pack + (((size_t)part * heads + h) * n + r) * kD + 8 * c) = v;
}

// this block's segment [j0, j1) and first query q0, the segments' blocks of per queries counted in segment order (kva_seg's)
__device__ __forceinline__ bool hv_seg(const int *cu, int segs, int per, int &j0, int &j1, int &q0) {
    int b = blockIdx.x;
    for (int s = 0; s < segs; s++) {
        const int a = cu[s], e = cu[s + 1], nb = (e - a + per - 1) / per;
        if (b < nb) {
            j0 = a, j1 = e, q0 = a + b * per;
            return true;
        }
        b -= nb;
    }
    return false;
}

__device__ __forceinline__ void hv_ldm2(uint32_t &r0, uint32_t &r1, const void *row) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a));
}
// each matrix transposed: lane (g, t) gets of matrix j the pair (rows 2t, 2t + 1; column g), row 2t in the low half
__device__ __forceinline__ void hv_ldm4t(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *row) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void hv_ldm2t(uint32_t &r0, uint32_t &r1, const void *row) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a));
}
// cp.async: 16 bytes global -> shared without registers; src-size 0 writes 16 zero bytes (the keys past a segment's end)
__device__ __forceinline__ void hv_cp16(void *smem, const void *gmem, bool in) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(gmem), "r"(in ? 16 : 0));
}
__device__ __forceinline__ void hv_cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void hv_cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// kva_mma<kC, 1> per row (the same tiles from the segment's last to its first, the same MMA chains over the kC chunks of q . k and
// over the 8-wide dims of p . v, the same lane sums, shuffles, exp2f and roundings); o [n][heads hd] fp32 (BF16 values). The p . v
// chains of dims past hd run on zeros and are not written (kva_mma does not run them: neither reaches an output).
// kMinB: the blocks an SM must hold (__launch_bounds__' second argument): 1 the compiler's choice, 2 registers kept to 128.
// kFP: full tiles by a softmax of their own without the bounds checks (the partial tile, the segment's last, as before)
template <int kC, int kMinB, bool kFP>
__global__ void __launch_bounds__(32 * kVW, kMinB) hv_attn(float *o, const uint16_t *pack, const int *cu, int segs, int n, int heads, int hd, float sl2) {
    pdl_wait();
    constexpr int kD = 16 * kC, kS = kD + 8, kChunks = kVK * (kD / 8);
    int j0, j1, q0;
    if (!hv_seg(cu, segs, kVQ, j0, j1, q0)) return;
    __shared__ __align__(16) uint16_t ks[2][kVK * kS];
    __shared__ __align__(16) uint16_t vs[2][kVK * kS];
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
    const uint16_t *Q = pack + (size_t)h * n * kD, *K = pack + ((size_t)heads + h) * n * kD, *Vv = pack + ((size_t)2 * heads + h) * n * kD;
    const int r0 = q0 + 16 * warp + gr, r1 = r0 + 8;
    const bool l0 = r0 < j1, l1 = r1 < j1;
    uint32_t qa[kC][4];
    {
        const uint16_t *x0 = Q + (size_t)(l0 ? r0 : j0) * kD, *x1 = Q + (size_t)(l1 ? r1 : j0) * kD;
#pragma unroll
        for (int c = 0; c < kC; c++) {
            const int ka = 16 * c + 2 * t, kb = ka + 8;
            qa[c][0] = l0 ? *(const uint32_t *)(x0 + ka) : 0u, qa[c][1] = l1 ? *(const uint32_t *)(x1 + ka) : 0u;
            qa[c][2] = l0 ? *(const uint32_t *)(x0 + kb) : 0u, qa[c][3] = l1 ? *(const uint32_t *)(x1 + kb) : 0u;
        }
    }
    float acc[2 * kC][4];
#pragma unroll
    for (int u = 0; u < 2 * kC; u++) acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int tiles = (j1 - j0 + kVK - 1) / kVK;
    auto issue = [&](int it, int b) {
        const int t0 = j0 + kVK * (tiles - 1 - it), nk = min(kVK, j1 - t0);
        for (int idx = tid; idx < kChunks; idx += 32 * kVW) {
            const int j = idx / (kD / 8), d0 = (idx % (kD / 8)) * 8;
            const bool in = j < nk;
            const size_t row = (size_t)(t0 + (in ? j : 0)) * kD + d0;
            hv_cp16(&ks[b][j * kS + d0], K + row, in);
            hv_cp16(&vs[b][j * kS + d0], Vv + row, in);
        }
        hv_cp_commit();
    };
    const int mi = lane >> 3, mr = lane & 7;
    issue(0, 0);
    hv_cp_wait0();
    __syncthreads();
    for (int it = 0; it < tiles; it++) {
        const int cur = it & 1;
        const int t0 = j0 + kVK * (tiles - 1 - it), nk = min(kVK, j1 - t0);
        if (it + 1 < tiles) issue(it + 1, cur ^ 1);
        float s[kVK / 8][4];
#pragma unroll
        for (int nt = 0; nt < kVK / 8; nt++) {
            uint32_t kb[kC + 1][2];
#pragma unroll
            for (int c = 0; c < kC; c += 2) {
                if (c + 1 < kC) hv_ldm4(kb[c][0], kb[c][1], kb[c + 1][0], kb[c + 1][1], &ks[cur][(8 * nt + mr) * kS + 16 * c + 8 * mi]);
                else hv_ldm2(kb[c][0], kb[c][1], &ks[cur][(8 * nt + mr) * kS + 16 * c + 8 * (mi & 1)]);
            }
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int c = 0; c < kC; c++) hv_mma(s[nt], qa[c][0], qa[c][1], qa[c][2], qa[c][3], kb[c][0], kb[c][1]);
        }
        float cf[2];
        // the softmax of this tile; kF: a full tile (64 keys in), its bounds checks known true at compile time (the same values)
        auto soft = [&](auto full) {
            constexpr bool kF = decltype(full)::value;
            float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < kVK / 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const bool in = kF || 8 * nt + 2 * t + (e & 1) < nk;
                    s[nt][e] = in ? s[nt][e] : -INFINITY;
                    if (in) mt[e >> 1] = fmaxf(mt[e >> 1], s[nt][e]);
                }
            float mn[2], ms[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
                mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
                mn[r] = fmaxf(m[r], mt[r]);
                cf[r] = it ? exp2f(__fmul_rn(__fsub_rn(m[r], mn[r]), sl2)) : 0.f;
                ms[r] = mn[r] == -INFINITY ? 0.f : __fmul_rn(mn[r], sl2);
                m[r] = mn[r];
            }
#pragma unroll
            for (int nt = 0; nt < kVK / 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const bool in = kF || 8 * nt + 2 * t + (e & 1) < nk;
                    const int r = e >> 1;
                    const float p = in ? exp2f(__fsub_rn(__fmul_rn(s[nt][e], sl2), ms[r])) : 0.f;
                    s[nt][e] = p;
                    if (nt == 0 && (e & 1) == 0)
                        l[r] = !it ? p : __fmaf_rn(l[r], cf[r], p);
                    else
                        l[r] = __fadd_rn(l[r], p);
                }
            if (it) {
#pragma unroll
                for (int u = 0; u < 2 * kC; u++)
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[u][e] = __fmul_rn(acc[u][e], cf[e >> 1]);
            }
        };
        if constexpr (kFP) {
            if (nk == kVK) soft(std::true_type{});
            else soft(std::false_type{});
        } else {
            soft(std::false_type{});
        }
#pragma unroll
        for (int kc = 0; kc < kVK / 16; kc++) {
            const uint32_t a0 = hv_pack(bf16r(s[2 * kc][0]), bf16r(s[2 * kc][1])), a1 = hv_pack(bf16r(s[2 * kc][2]), bf16r(s[2 * kc][3]));
            const uint32_t a2 = hv_pack(bf16r(s[2 * kc + 1][0]), bf16r(s[2 * kc + 1][1])), a3 = hv_pack(bf16r(s[2 * kc + 1][2]), bf16r(s[2 * kc + 1][3]));
#pragma unroll
            for (int u = 0; u < 2 * kC; u += 2) {
                uint32_t vb[4];
                hv_ldm4t(vb[0], vb[1], vb[2], vb[3], &vs[cur][(16 * kc + (mi & 1) * 8 + mr) * kS + 8 * (u + (mi >> 1))]);
                hv_mma(acc[u], a0, a1, a2, a3, vb[0], vb[1]);
                hv_mma(acc[u + 1], a0, a1, a2, a3, vb[2], vb[3]);
            }
        }
        if (it + 1 < tiles) hv_cp_wait0();
        __syncthreads();
    }
    float inv[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        l[r] = __fadd_rn(l[r], __shfl_xor_sync(0xffffffffu, l[r], 2));
        l[r] = __fadd_rn(l[r], __shfl_xor_sync(0xffffffffu, l[r], 1));
        inv[r] = l[r] == 0.f || l[r] != l[r] ? 1.f : __fdiv_rn(1.f, l[r]);
    }
#pragma unroll
    for (int u = 0; u < 2 * kC; u++) {
        const int d = 8 * u + 2 * t;
        if (d >= hd) break;
        if (l0) {
            float *y = o + (size_t)r0 * heads * hd + (size_t)h * hd + d;
            y[0] = bf16r(__fmul_rn(acc[u][0], inv[0])), y[1] = bf16r(__fmul_rn(acc[u][1], inv[0]));
        }
        if (l1) {
            float *y = o + (size_t)r1 * heads * hd + (size_t)h * hd + d;
            y[0] = bf16r(__fmul_rn(acc[u][2], inv[1])), y[1] = bf16r(__fmul_rn(acc[u][3], inv[1]));
        }
    }
}

// named barriers (barrier.sync waits until n threads arrived at barrier id, barrier.arrive arrives without waiting; ids 1 .. 15, 0 is
// __syncthreads'), with a barrier's memory ordering for the threads taking part. Without .aligned: the two warp groups run different
// barrier instructions (PTX ISA 9.0, bar / barrier: bar.sync and bar.arrive are barrier's .aligned forms, which require every thread of
// the CTA to execute the same one; barrier without .aligned needs sm_70 or later)
__device__ __forceinline__ void hv_bar_sync(int id, int n) { asm volatile("barrier.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void hv_bar_arrive(int id, int n) { asm volatile("barrier.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// hv_attn<kC, 2, true> (two blocks an SM asked, the full tiles' own softmax) in other forms, kForm's bits (STBL_HV_ATTNX); every row the
// same tiles in the same order, the same MMA chains, lane sums, exp2f and roundings, so the same bits:
//   1  two groups of 4 warps a tile apart in phase (models/glm5_next/vision_kernels.cu kg_attn_d's kOpt 16): group 1 starts a tile's S
//      once group 0 has done its S (named barrier 4), each group copies half of the next tile (keys 32 g .. 32 g + 31) and tells the
//      other when it is in (barriers 1, 2), group 0 writes the tile after group 1 has read it (barrier 3); no __syncthreads in the loop
//   2  q . k by pairs of head-dim chunks outer and the 8-key columns inner: each s[nt] still sums chunks 0 .. kC - 1 in order (the same
//      chain), and only one pair's K fragments are live
//   4  (with 2) q's fragments of a pair read from global memory each tile in place of kC x 4 registers held from the start
//   8  the last 8-wide p . v group left out when it lies wholly past hd (hd = 16 kC - 8: Hy4's 72): mode 3 runs it on zeros and never
//      writes it; every other group's chain is the same
//   16 the first tile (the only one that can be partial) run apart with the masked softmax, the rest with the full tiles' one only
//   64 (STBL_HV_ABF) o written as BF16 bits (uint16_t [n][heads hd]): the same values
// kForm's bits as constants a lambda may use (nvcc takes a kernel's own constexpr locals inside a lambda for run-time storage)
template <int kC, int kForm>
struct HvAx {
    static constexpr bool pp = (kForm & 1) != 0, ro = (kForm & 2) != 0, qg = (kForm & 4) != 0, pv = (kForm & 8) != 0, peel = (kForm & 16) != 0;
    static constexpr bool ob = (kForm & 64) != 0;
    static constexpr int groups = 2 * kC - (pv ? 1 : 0);  // the 8-wide p . v groups run (pv: the last, wholly past hd, left out)
};
template <int kC, int kForm>
__global__ void __launch_bounds__(32 * kVW, 2) hv_attn_x(float *o, const uint16_t *pack, const int *cu, int segs, int n, int heads, int hd, float sl2) {
    pdl_wait();
    using F = HvAx<kC, kForm>;
    static_assert(!F::qg || F::ro, "q from global memory goes with the pair order");
    constexpr int kD = 16 * kC, kS = kD + 8, kChunks = kVK * (kD / 8);
    int j0, j1, q0;
    if (!hv_seg(cu, segs, kVQ, j0, j1, q0)) return;
    __shared__ __align__(16) uint16_t ks[2][kVK * kS];
    __shared__ __align__(16) uint16_t vs[2][kVK * kS];
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
    const uint16_t *Q = pack + (size_t)h * n * kD, *K = pack + ((size_t)heads + h) * n * kD, *Vv = pack + ((size_t)2 * heads + h) * n * kD;
    const int r0 = q0 + 16 * warp + gr, r1 = r0 + 8;
    const bool l0 = r0 < j1, l1 = r1 < j1;
    const uint16_t *x0 = Q + (size_t)(l0 ? r0 : j0) * kD, *x1 = Q + (size_t)(l1 ? r1 : j0) * kD;
    auto qload = [&](int c, uint32_t *q) {
        const int ka = 16 * c + 2 * t, kb = ka + 8;
        q[0] = l0 ? *(const uint32_t *)(x0 + ka) : 0u, q[1] = l1 ? *(const uint32_t *)(x1 + ka) : 0u;
        q[2] = l0 ? *(const uint32_t *)(x0 + kb) : 0u, q[3] = l1 ? *(const uint32_t *)(x1 + kb) : 0u;
    };
    uint32_t qa[kC][4];
    if constexpr (!F::qg) {
#pragma unroll
        for (int c = 0; c < kC; c++) qload(c, qa[c]);
    }
    float acc[2 * kC][4];
#pragma unroll
    for (int u = 0; u < 2 * kC; u++) acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int tiles = (j1 - j0 + kVK - 1) / kVK;
    auto issue = [&](int it, int b) {
        const int t0 = j0 + kVK * (tiles - 1 - it), nk = min(kVK, j1 - t0);
        for (int idx = tid; idx < kChunks; idx += 32 * kVW) {
            const int j = idx / (kD / 8), d0 = (idx % (kD / 8)) * 8;
            const bool in = j < nk;
            const size_t row = (size_t)(t0 + (in ? j : 0)) * kD + d0;
            hv_cp16(&ks[b][j * kS + d0], K + row, in);
            hv_cp16(&vs[b][j * kS + d0], Vv + row, in);
        }
        hv_cp_commit();
    };
    const int grp = warp >> 2;  // kPP: the warp's group
    auto issue_half = [&](int it, int b) {  // kPP: keys 32 grp .. 32 grp + 31 of tile it by the group's 128 threads, one cp.async group
        const int t0 = j0 + kVK * (tiles - 1 - it), nk = min(kVK, j1 - t0), lt = tid & 127;
        for (int idx = lt; idx < (kVK / 2) * (kD / 8); idx += 128) {
            const int j = grp * (kVK / 2) + idx / (kD / 8), d0 = (idx % (kD / 8)) * 8;
            const bool in = j < nk;
            const size_t row = (size_t)(t0 + (in ? j : 0)) * kD + d0;
            hv_cp16(&ks[b][j * kS + d0], K + row, in);
            hv_cp16(&vs[b][j * kS + d0], Vv + row, in);
        }
        hv_cp_commit();
    };
    const int mi = lane >> 3, mr = lane & 7;
    issue(0, 0);
    hv_cp_wait0();
    __syncthreads();
    // one tile; mode 0 its softmax with the key mask, 1 without (a full tile), 2 by nk at run time
    auto body = [&](int it, auto mode) {
        const int cur = it & 1;
        const int t0 = j0 + kVK * (tiles - 1 - it), nk = min(kVK, j1 - t0);
        const bool nxt = it + 1 < tiles;
        if constexpr (F::pp) {
            if (grp == 0) {
                if (it) hv_bar_sync(1, 256);  // group 1's half of this tile is in
            } else {
                if (nxt) issue_half(it + 1, cur ^ 1);  // (group 0 read that tile before barrier 2 at the end of the last iteration)
                hv_bar_sync(4, 256);  // group 0 has done this tile's S
            }
        } else if (nxt) {
            issue(it + 1, cur ^ 1);
        }
        float s[kVK / 8][4];
        if constexpr (F::ro) {
#pragma unroll
            for (int nt = 0; nt < kVK / 8; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int c = 0; c < kC; c += 2) {
                uint32_t qp[2][4];
                if constexpr (F::qg) {
                    qload(c, qp[0]);
                    if (c + 1 < kC) qload(c + 1, qp[1]);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; i++) qp[0][i] = qa[c][i], qp[1][i] = qa[c + 1 < kC ? c + 1 : c][i];
                }
#pragma unroll
                for (int nt = 0; nt < kVK / 8; nt++) {
                    uint32_t kb[2][2];
                    if (c + 1 < kC) hv_ldm4(kb[0][0], kb[0][1], kb[1][0], kb[1][1], &ks[cur][(8 * nt + mr) * kS + 16 * c + 8 * mi]);
                    else hv_ldm2(kb[0][0], kb[0][1], &ks[cur][(8 * nt + mr) * kS + 16 * c + 8 * (mi & 1)]);
                    hv_mma(s[nt], qp[0][0], qp[0][1], qp[0][2], qp[0][3], kb[0][0], kb[0][1]);
                    if (c + 1 < kC) hv_mma(s[nt], qp[1][0], qp[1][1], qp[1][2], qp[1][3], kb[1][0], kb[1][1]);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < kVK / 8; nt++) {
                uint32_t kb[kC + 1][2];
#pragma unroll
                for (int c = 0; c < kC; c += 2) {
                    if (c + 1 < kC) hv_ldm4(kb[c][0], kb[c][1], kb[c + 1][0], kb[c + 1][1], &ks[cur][(8 * nt + mr) * kS + 16 * c + 8 * mi]);
                    else hv_ldm2(kb[c][0], kb[c][1], &ks[cur][(8 * nt + mr) * kS + 16 * c + 8 * (mi & 1)]);
                }
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
                for (int c = 0; c < kC; c++) hv_mma(s[nt], qa[c][0], qa[c][1], qa[c][2], qa[c][3], kb[c][0], kb[c][1]);
            }
        }
        if constexpr (F::pp) {
            if (grp == 0) {
                hv_bar_arrive(4, 256);  // this tile's S done: group 1 may start its own
                if (nxt) {
                    if (it) hv_bar_sync(3, 256);  // group 1 has read the tile that buffer held (tile it - 1)
                    issue_half(it + 1, cur ^ 1);
                }
            } else if (nxt) {
                hv_cp_wait0();
                hv_bar_arrive(1, 256);  // our half of the next tile is in
            }
        }
        float cf[2];
        auto soft = [&](auto full) {  // hv_attn's softmax text
            constexpr bool kF = decltype(full)::value;
            float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < kVK / 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const bool in = kF || 8 * nt + 2 * t + (e & 1) < nk;
                    s[nt][e] = in ? s[nt][e] : -INFINITY;
                    if (in) mt[e >> 1] = fmaxf(mt[e >> 1], s[nt][e]);
                }
            float mn[2], ms[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
                mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
                mn[r] = fmaxf(m[r], mt[r]);
                cf[r] = it ? exp2f(__fmul_rn(__fsub_rn(m[r], mn[r]), sl2)) : 0.f;
                ms[r] = mn[r] == -INFINITY ? 0.f : __fmul_rn(mn[r], sl2);
                m[r] = mn[r];
            }
#pragma unroll
            for (int nt = 0; nt < kVK / 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const bool in = kF || 8 * nt + 2 * t + (e & 1) < nk;
                    const int r = e >> 1;
                    const float p = in ? exp2f(__fsub_rn(__fmul_rn(s[nt][e], sl2), ms[r])) : 0.f;
                    s[nt][e] = p;
                    if (nt == 0 && (e & 1) == 0)
                        l[r] = !it ? p : __fmaf_rn(l[r], cf[r], p);
                    else
                        l[r] = __fadd_rn(l[r], p);
                }
            if (it) {
#pragma unroll
                for (int u = 0; u < F::groups; u++)
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[u][e] = __fmul_rn(acc[u][e], cf[e >> 1]);
            }
        };
        if constexpr (decltype(mode)::value == 2) {
            if (nk == kVK) soft(std::true_type{});
            else soft(std::false_type{});
        } else {
            soft(std::integral_constant<bool, decltype(mode)::value == 1>{});
        }
#pragma unroll
        for (int kc = 0; kc < kVK / 16; kc++) {
            const uint32_t a0 = hv_pack(bf16r(s[2 * kc][0]), bf16r(s[2 * kc][1])), a1 = hv_pack(bf16r(s[2 * kc][2]), bf16r(s[2 * kc][3]));
            const uint32_t a2 = hv_pack(bf16r(s[2 * kc + 1][0]), bf16r(s[2 * kc + 1][1])), a3 = hv_pack(bf16r(s[2 * kc + 1][2]), bf16r(s[2 * kc + 1][3]));
#pragma unroll
            for (int u = 0; u < F::groups; u += 2) {
                uint32_t vb[4];
                if (u + 1 < F::groups) {
                    hv_ldm4t(vb[0], vb[1], vb[2], vb[3], &vs[cur][(16 * kc + (mi & 1) * 8 + mr) * kS + 8 * (u + (mi >> 1))]);
                    hv_mma(acc[u], a0, a1, a2, a3, vb[0], vb[1]);
                    hv_mma(acc[u + 1], a0, a1, a2, a3, vb[2], vb[3]);
                } else {  // pv: group u alone (lanes 0-15 give the rows of its two 8 x 8 matrices)
                    hv_ldm2t(vb[0], vb[1], &vs[cur][(16 * kc + (mi & 1) * 8 + mr) * kS + 8 * u]);
                    hv_mma(acc[u], a0, a1, a2, a3, vb[0], vb[1]);
                }
            }
        }
        if constexpr (F::pp) {
            if (grp == 0) {
                if (nxt) {
                    hv_cp_wait0();
                    hv_bar_arrive(2, 256);  // our half of the next tile is in, and this tile's reading done
                }
            } else {
                if (nxt) hv_bar_sync(2, 256);  // group 0's half of the next tile is in (before barrier 3: a barrier's arrivals one round apart)
                if (it + 2 < tiles) hv_bar_arrive(3, 256);  // this tile read: group 0 may write tile it + 2 into it
            }
            return;
        }
        if (nxt) hv_cp_wait0();
        __syncthreads();
    };
    if constexpr (F::peel) {  // only the first tile (the segment's last keys) can be partial: it alone takes the masked softmax
        body(0, std::integral_constant<int, 0>{});
        for (int it = 1; it < tiles; it++) body(it, std::integral_constant<int, 1>{});
    } else {
        for (int it = 0; it < tiles; it++) body(it, std::integral_constant<int, 2>{});
    }
    float inv[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        l[r] = __fadd_rn(l[r], __shfl_xor_sync(0xffffffffu, l[r], 2));
        l[r] = __fadd_rn(l[r], __shfl_xor_sync(0xffffffffu, l[r], 1));
        inv[r] = l[r] == 0.f || l[r] != l[r] ? 1.f : __fdiv_rn(1.f, l[r]);
    }
#pragma unroll
    for (int u = 0; u < 2 * kC; u++) {
        const int d = 8 * u + 2 * t;
        if (d >= hd) break;
        if constexpr (F::ob) {  // the pair (d, d + 1) as one 32-bit word (hd and d even)
            uint16_t *ob = (uint16_t *)o + (size_t)h * hd + d;
            if (l0) *(uint32_t *)(ob + (size_t)r0 * heads * hd) = hv_pack(bf16r(__fmul_rn(acc[u][0], inv[0])), bf16r(__fmul_rn(acc[u][1], inv[0])));
            if (l1) *(uint32_t *)(ob + (size_t)r1 * heads * hd) = hv_pack(bf16r(__fmul_rn(acc[u][2], inv[1])), bf16r(__fmul_rn(acc[u][3], inv[1])));
            continue;
        }
        if (l0) {
            float *y = o + (size_t)r0 * heads * hd + (size_t)h * hd + d;
            y[0] = bf16r(__fmul_rn(acc[u][0], inv[0])), y[1] = bf16r(__fmul_rn(acc[u][1], inv[0]));
        }
        if (l1) {
            float *y = o + (size_t)r1 * heads * hd + (size_t)h * hd + d;
            y[0] = bf16r(__fmul_rn(acc[u][2], inv[1])), y[1] = bf16r(__fmul_rn(acc[u][3], inv[1]));
        }
    }
}

// One value of an image's position grid: stbl_hv_pos_table's arithmetic (vision_tower.cpp) for row (y, x), column k: the same IEEE
// operations on the same operands in the same order, each rounded once as there (rh, rw: its (float)(1 / scale), from the host).
__device__ __forceinline__ float hv_pos_one(const uint16_t *table, int edge, int dim, int hh, int ww, int y, int x, int k, float rh, float rw, int mode) {
    if (hh == edge && ww == edge && !(mode & 8)) return hv_bfw(table[((size_t)y * ww + x) * dim + k]);  // the same-size copy
    auto src = [&](float r, int d) {
        const float v = (mode & 1) ? __fmaf_rn(r, __fadd_rn((float)d, 0.5f), -0.5f) : __fadd_rn(__fmul_rn(r, __fadd_rn((float)d, 0.5f)), -0.5f);
        return v < 0.f ? 0.f : v;
    };
    auto two = [&](float a, float b, float c, float d, int m) {  // a b + c d
        if (m == 1) return __fmaf_rn(a, b, __fmul_rn(c, d));
        if (m == 2) return __fmaf_rn(c, d, __fmul_rn(a, b));
        return __fadd_rn(__fmul_rn(a, b), __fmul_rn(c, d));
    };
    const int lerp = (mode >> 1) & 3, mt = lerp == 3 ? 2 : lerp, mb = lerp == 3 ? 1 : lerp;
    const float hy = src(rh, y);
    const int y0 = (int)hy, y1 = y0 + (y0 < edge - 1 ? 1 : 0);
    const float l1h = __fadd_rn(hy, -(float)y0), l0h = __fadd_rn(1.f, -l1h);
    const float wx = src(rw, x);
    const int x0 = (int)wx, x1 = x0 + (x0 < edge - 1 ? 1 : 0);
    const float l1w = __fadd_rn(wx, -(float)x0), l0w = __fadd_rn(1.f, -l1w);
    auto val = [&](int r, int q) { return hv_bfw(table[((size_t)r * edge + q) * dim + k]); };
    const float top = two(l0w, val(y0, x0), l1w, val(y0, x1), mt), bot = two(l0w, val(y1, x0), l1w, val(y1, x1), mb);
    return two(l0h, top, l1h, bot, mb);
}

// h [hh ww][dim] (one image's rows) = bf16(h + bf16(the grid's value)): encode's round to nearest even (no NaN in the table), then
// hv_pos_add's add (STBL_HV_POSGPU: the host grid, its BF16 rows and their upload replaced)
__global__ void hv_pos_grid(float *h, const uint16_t *table, int edge, int dim, int hh, int ww, float rh, float rw, int mode) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)hh * ww * dim) return;
    const int k = (int)(i % dim), p = (int)(i / dim);
    uint32_t u = __float_as_uint(hv_pos_one(table, edge, dim, hh, ww, p / ww, p % ww, k, rh, rw, mode));
    u += 0x7fffu + ((u >> 16) & 1u);
    h[i] = bf16r(__fadd_rn(h[i], hv_bfw((uint16_t)(u >> 16))));
}

}  // namespace

extern "C" void stbl_hv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, int fma, int threads,
                                  int swap, cudaStream_t st) {
    if (dim % kVec) throw std::runtime_error("stbl_hv_layernorm: dim " + std::to_string(dim));
    if (n <= 0) return;
    const int form = swap ? 1 : 0;
    if (fma == 1) hv_ln_t<1>(y, x, w, b, n, dim, eps, threads, form, st);
    else if (fma == 2) hv_ln_t<2>(y, x, w, b, n, dim, eps, threads, form, st);
    else if (fma == 0) hv_ln_t<0>(y, x, w, b, n, dim, eps, threads, form, st);
    else throw std::runtime_error("stbl_hv_layernorm: fma " + std::to_string(fma));
}

extern "C" void stbl_hv_layernorm_b(uint16_t *y, const uint16_t *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, int fma, int threads,
                                    int swap, cudaStream_t st) {
    if (dim % kVec) throw std::runtime_error("stbl_hv_layernorm_b: dim " + std::to_string(dim));
    if (n <= 0) return;
    const int form = (swap ? 1 : 0) | 2;
    float *yf = (float *)y;
    const float *xf = (const float *)x;
    if (fma == 1) hv_ln_t<1>(yf, xf, w, b, n, dim, eps, threads, form, st);
    else if (fma == 2) hv_ln_t<2>(yf, xf, w, b, n, dim, eps, threads, form, st);
    else if (fma == 0) hv_ln_t<0>(yf, xf, w, b, n, dim, eps, threads, form, st);
    else throw std::runtime_error("stbl_hv_layernorm_b: fma " + std::to_string(fma));
}

extern "C" void stbl_hv_pos_add(float *h, const uint16_t *pos, size_t count, cudaStream_t st) {
    if (count) launch(hv_pos_add, dim3((unsigned)GRID(count, 256)), 256, 0, st, h, pos, count);
}

extern "C" void stbl_hv_im2col(float *m, const float *x, const int *rows, int nm, int dim, int merge, cudaStream_t st) {
    const int mg2 = merge * merge;
    if (nm > 0) launch(hv_im2col, dim3((unsigned)GRID((size_t)nm * dim * mg2, 256)), 256, 0, st, m, x, rows, nm, dim, mg2);
}

extern "C" void stbl_hv_newline(uint16_t *out, const float *o, const uint16_t *nl, const int *src, int tokens, int dim, cudaStream_t st) {
    if (tokens > 0) launch(hv_newline, dim3((unsigned)GRID((size_t)tokens * dim, 256)), 256, 0, st, out, o, nl, src, tokens, dim);
}

extern "C" void stbl_hv_linear(float *y, const QvLinear *l, const float *x, const float *res, int n, int kind, int group, cudaStream_t st) {
    if (l->mx || !l->wd || !l->bias || l->rows <= 0 || l->rows % 8 || l->k <= 0 || l->k % 16 || kind < 0 || kind > 4 || (kind == 2) != (res != nullptr) ||
        group < 1)
        throw std::runtime_error("stbl_hv_linear: shape " + std::to_string(l->rows) + " x " + std::to_string(l->k) + " / kind " + std::to_string(kind));
    if (n <= 0) return;
    HvG g = {};
    g.y = y, g.x = x, g.res = res, g.w = l->wd, g.bias = l->bias, g.ws2 = l->ws2, g.rows = l->rows, g.k = l->k, g.n = n, g.group = group;
    const dim3 grid((unsigned)GRID(g.rows, kHN), (unsigned)GRID(g.n, kHM));
    if (kind == 0) launch(hv_gemm_tiled<0>, grid, 256, 0, st, g);
    else if (kind == 1) launch(hv_gemm_tiled<1>, grid, 256, 0, st, g);
    else if (kind == 2) launch(hv_gemm_tiled<2>, grid, 256, 0, st, g);
    else if (kind == 3) launch(hv_gemm_tiled<3>, grid, 256, 0, st, g);
    else launch(hv_gemm_tiled<4>, grid, 256, 0, st, g);
}

extern "C" void stbl_hv_linear_pack(uint16_t *pack, const QvLinear *l, const float *x, int n, int heads, int hd, int group, cudaStream_t st) {
    const int kD = 16 * ((hd + 15) / 16);
    if (l->mx || !l->wd || !l->bias || l->rows != 3 * heads * hd || l->k <= 0 || l->k % 16 || hd % 2 || group < 1)
        throw std::runtime_error("stbl_hv_linear_pack: shape " + std::to_string(l->rows) + " x " + std::to_string(l->k) + " for " + std::to_string(heads) + " x " + std::to_string(hd));
    if (n <= 0) return;
    HvG g = {};
    g.x = x, g.w = l->wd, g.bias = l->bias, g.ws2 = l->ws2, g.rows = l->rows, g.k = l->k, g.n = n, g.group = group;
    g.pk = pack, g.heads = heads, g.hd = hd, g.kD = kD;
    launch(hv_gemm_tiled<5>, dim3((unsigned)GRID(g.rows, kHN), (unsigned)GRID(g.n, kHM)), 256, 0, st, g);
}

extern "C" void stbl_hv_linear_b(uint16_t *yb, const QvLinear *l, const uint16_t *xb, int n, int kind, int heads, int hd, int group, cudaStream_t st) {
    const int kD = 16 * ((hd + 15) / 16);
    if (l->mx || !l->wd || !l->bias || l->rows <= 0 || l->rows % 8 || l->k <= 0 || l->k % 16 || (kind != 2 && kind != 3 && kind != 5) || group < 1 ||
        (kind == 5 && (l->rows != 3 * heads * hd || hd % 2)))
        throw std::runtime_error("stbl_hv_linear_b: shape " + std::to_string(l->rows) + " x " + std::to_string(l->k) + " / kind " + std::to_string(kind));
    if (n <= 0) return;
    HvG g = {};
    g.w = l->wd, g.bias = l->bias, g.ws2 = l->ws2, g.rows = l->rows, g.k = l->k, g.n = n, g.group = group, g.xb = xb;
    if (kind == 5) g.pk = yb, g.heads = heads, g.hd = hd, g.kD = kD;
    else g.yb = yb;
    const dim3 grid((unsigned)GRID(g.rows, kHN), (unsigned)GRID(g.n, kHM));
    if (kind == 2) launch(hv_gemm_tiled<10>, grid, 256, 0, st, g);
    else if (kind == 3) launch(hv_gemm_tiled<11>, grid, 256, 0, st, g);
    else launch(hv_gemm_tiled<13>, grid, 256, 0, st, g);
}

extern "C" size_t stbl_hv_attn_pack_count(int n, int heads, int hd) { return (size_t)n * 3 * heads * (16 * ((hd + 15) / 16)); }

extern "C" void stbl_hv_attention(float *o, uint16_t *pack, const float *qkv, const int *cu, int segs, int n, int heads, int hd, int minb, cudaStream_t st) {
    const int kc = (hd + 15) / 16;
    if (hd <= 0 || hd % 8 || kc < 4 || kc > 5) throw std::runtime_error("stbl_hv_attention: head dim " + std::to_string(hd) + " (8 | hd, 49 .. 80)");
    if (n <= 0) return;
    const int kD = 16 * kc;
    const size_t chunks = (size_t)n * 3 * heads * (kD / 8);
    launch(hv_pack_qkv, dim3((unsigned)GRID(chunks, 256)), 256, 0, st, pack, qkv, n, heads, hd, kD);
    const float scale = (float)(1.0 / sqrt((double)hd));               // kv_attention's
    const float sl2 = (float)((double)scale * 1.4426950408889634074);  // kva_mma_launch's
    const dim3 grid((unsigned)(GRID(n, kVQ) + segs), (unsigned)heads);
    const uint16_t *pk = pack;
    // kC 5: 4 x 64 x 88 BF16 shared, 45,056 B. minb 3: two blocks an SM and the full tiles' own softmax
    if (kc == 4 && minb == 3) launch(hv_attn<4, 2, true>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);
    else if (kc == 4 && minb == 2) launch(hv_attn<4, 2, false>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);
    else if (kc == 4) launch(hv_attn<4, 1, false>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);
    else if (minb == 3) launch(hv_attn<5, 2, true>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);
    else if (minb == 2) launch(hv_attn<5, 2, false>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);
    else launch(hv_attn<5, 1, false>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);
}

extern "C" void stbl_hv_attention_x(float *o, uint16_t *pack, const float *qkv, const int *cu, int segs, int n, int heads, int hd, int form, cudaStream_t st) {
    const int kc = (hd + 15) / 16, f = form & 31;
    if (hd <= 0 || hd % 8 || kc < 4 || kc > 5) throw std::runtime_error("stbl_hv_attention_x: head dim " + std::to_string(hd) + " (8 | hd, 49 .. 80)");
    if ((f != 0 && f != 1 && f != 2 && f != 3 && f != 6 && f != 8 && f != 24) || (f == 0 && !(form & 32)) || (form & ~63))
        throw std::runtime_error("stbl_hv_attention_x: form " + std::to_string(form) + " (1, 2, 3, 6, 8, 24; + 32: q, k, v packed already)");
    if ((f & 8) && hd != 16 * kc - 8) throw std::runtime_error("stbl_hv_attention_x: form 8 / 24 take hd = 16 kC - 8, not " + std::to_string(hd));
    if (n <= 0) return;
    const int kD = 16 * kc;
    if (!(form & 32)) {  // + 32: the q . k . v GEMM wrote the pack (stbl_hv_linear_pack)
        const size_t chunks = (size_t)n * 3 * heads * (kD / 8);
        launch(hv_pack_qkv, dim3((unsigned)GRID(chunks, 256)), 256, 0, st, pack, qkv, n, heads, hd, kD);
    }
    const float scale = (float)(1.0 / sqrt((double)hd));               // stbl_hv_attention's
    const float sl2 = (float)((double)scale * 1.4426950408889634074);
    const dim3 grid((unsigned)(GRID(n, kVQ) + segs), (unsigned)heads);
    const uint16_t *pk = pack;
#define HV_AX(C)                                                                                                    \
    if (f == 0) launch(hv_attn<C, 2, true>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);             \
    else if (f == 1) launch(hv_attn_x<C, 1>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);           \
    else if (f == 2) launch(hv_attn_x<C, 2>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);           \
    else if (f == 3) launch(hv_attn_x<C, 3>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);           \
    else if (f == 6) launch(hv_attn_x<C, 6>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);           \
    else if (f == 8) launch(hv_attn_x<C, 8>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);           \
    else launch(hv_attn_x<C, 24>, grid, 32 * kVW, 0, st, o, pk, cu, segs, n, heads, hd, sl2);
    if (kc == 4) {
        HV_AX(4)
    } else {
        HV_AX(5)
    }
#undef HV_AX
}

extern "C" void stbl_hv_attention_xb(uint16_t *ob, const uint16_t *pack, const int *cu, int segs, int n, int heads, int hd, cudaStream_t st) {
    const int kc = (hd + 15) / 16;
    if (hd <= 0 || hd % 8 || kc < 4 || kc > 5 || hd != 16 * kc - 8)
        throw std::runtime_error("stbl_hv_attention_xb: head dim " + std::to_string(hd) + " (16 kC - 8, kC 4 or 5)");
    if (n <= 0) return;
    const float scale = (float)(1.0 / sqrt((double)hd));               // stbl_hv_attention's
    const float sl2 = (float)((double)scale * 1.4426950408889634074);
    const dim3 grid((unsigned)(GRID(n, kVQ) + segs), (unsigned)heads);
    if (kc == 4) launch(hv_attn_x<4, 88>, grid, 32 * kVW, 0, st, (float *)ob, pack, cu, segs, n, heads, hd, sl2);
    else launch(hv_attn_x<5, 88>, grid, 32 * kVW, 0, st, (float *)ob, pack, cu, segs, n, heads, hd, sl2);
}

extern "C" void stbl_hv_pos_grid_add(float *h, const uint16_t *table, int edge, int dim, int hh, int ww, float rh, float rw, int mode, cudaStream_t st) {
    const size_t count = (size_t)hh * ww * dim;
    if (count) launch(hv_pos_grid, dim3((unsigned)GRID(count, 256)), 256, 0, st, h, table, edge, dim, hh, ww, rh, rw, mode);
}
