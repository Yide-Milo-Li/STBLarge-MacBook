// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// Follows Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca, Copyright contributors to the vLLM project),
// Apache License 2.0: the Pixtral vision encoder's arithmetic (vllm/model_executor/models/pixtral.py) and its vllm_c ops
// (csrc/layernorm_kernels.cu rms_norm, csrc/activation_kernels.cu silu_and_mul), rewritten in CUDA for this engine;
// this file is distributed under AGPL-3.0 with the rest of the repository.
// NemoChonk-Nano's vision tower: its device steps (vision.h), every activation BF16 bits between steps, fp32 inside a step, each
// step's output rounded once where the fork's op rounds it. A compile unit; nothing here runs for a text-only request.
//   patches    pack_image_patches (pixtral.py 1824-1860): each patch row the (channel, py, px) values, raster order
//   RMSNorm    vllm_c rms_norm_kernel: r = rsqrtf(sum x^2 / D + eps), y = bf16(x r w) (the sum here in this kernel's order)
//   GEMM       the tiled BF16 tensor-core form of models/inkling2/kernels_vision.cu iv_gemm (the GLM tower's kg_gemm_tiled on BF16
//              inputs), its arithmetic copied with larger tiles and a cp.async pipeline, with this tower's epilogues: the 2-D RoPE (_apply_rotary_emb_vit_complex: a pair times the fp32
//              complex frequency, then BF16) into the attention's pack, SiluAndMul (bf16(bf16(silu(gate)) up)), the residual add
//              (bf16(h + r)), torch's tanh GELU
//   attention  FlashAttention-2's order and forms for head dim 128 (the fork's TORCH_SDPA runs pytorch_flash's kernel on this GPU):
//              a block 128 queries (8 warps of 16 rows), keys in tiles of 64 through two shared buffers by cp.async, S = q k^T by
//              BF16 MMA with fp32 sums, the online softmax in exp2 with the scale folded (p = exp2(s scale log2(e) - m)), p rounded to
//              BF16 for the p v MMA, the row sums in fp32 from the unrounded p, o = acc / l rounded to BF16
//   merge      _merge_patches_by_index (pixtral.py 179-200): a 2 x 2 block's rows channel-major, as F.unfold
#include "models/mistral_large5/vision.h"
#include "ops/common.cuh"

#include <math.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace {

__device__ __forceinline__ float mv_bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t mv_bits(float v) { return (uint16_t)(__float_as_uint(v) >> 16); }  // v a BF16 value already
__device__ __forceinline__ uint32_t mv_pack(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }

__global__ void mv_patches(uint16_t *x, const uint16_t *px, int H, int W, int ps, int kc) {
    pdl_wait();
    const int wp = W / ps, hp = H / ps;
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, total = (size_t)hp * wp * kc;
    if (i >= total) return;
    const int f = (int)(i % kc);
    const size_t p = i / kc;
    if (f >= 3 * ps * ps) {
        x[i] = 0;
        return;
    }
    const int c = f / (ps * ps), py = (f / ps) % ps, pxx = f % ps, pr = (int)(p / wp), pc = (int)(p % wp);
    x[i] = px[((size_t)c * H + (size_t)pr * ps + py) * W + (size_t)pc * ps + pxx];
}

// a block of 256 a row
__global__ void __launch_bounds__(256) mv_rmsnorm(uint16_t *y, const uint16_t *x, const uint16_t *w, int dim, float eps) {
    pdl_wait();
    __shared__ float red[8];
    const uint16_t *xr = x + (size_t)blockIdx.x * dim;
    float ss = 0.f;
    for (int d = threadIdx.x; d < dim; d += 256) {
        const float v = mv_bf(xr[d]);
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; i++) t += red[i];
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(t, (float)dim), eps));
    uint16_t *yr = y + (size_t)blockIdx.x * dim;
    for (int d = threadIdx.x; d < dim; d += 256) yr[d] = mv_bits(bf16r(__fmul_rn(__fmul_rn(mv_bf(xr[d]), r), mv_bf(w[d]))));
}

__global__ void mv_merge(uint16_t *y, const uint16_t *x, int hp, int wp, int dim, int m) {
    pdl_wait();
    const int bw = wp / m, mm = m * m, K = dim * mm;
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, total = (size_t)(hp / m) * bw * K;
    if (i >= total) return;
    const int f = (int)(i % K), d = f / mm, q = f % mm, ky = q / m, kx = q % m;
    const size_t t = i / K;
    const int by = (int)(t / bw), bx = (int)(t % bw);
    y[i] = x[((size_t)(m * by + ky) * wp + m * bx + kx) * dim + d];
}

// ---------------------------------------------------------------------------------------------------- the GEMM
// iv_gemm (models/inkling2/kernels_vision.cu: the GLM tower's kg_gemm_tiled<kind, kXb = true>), its MMA chain and fragments copied,
// its tiles and data path widened: a block 256 positions (M) x 128 output rows (N), 8 warps as 4 (M) x 2 (N), a warp 64 positions x
// 64 rows = 4 x 8 MMA tiles; k in steps of 32 through a 3-stage cp.async pipeline in shared memory (iv_gemm's 128 x 128 blocks of
// 32 x 64 warps through registers ran at 47-60 TFLOPS on the 1540 x 1540 image's GEMMs, this form at 54-72), each step two chunks of
// 16 in order: every output the same products into the same fp32 accumulator in the same order as iv_gemm's (the same bits,
// checked); the grouped raster (4 M tiles take the N tiles in turn). The epilogues are this tower's (vision.h stbl_mv_linear).
struct MvG {
    uint16_t *y;
    const uint16_t *xb, *w;
    const int *rc;
    const float *cs;
    int rows, k, n, group, heads, hd;
};
constexpr int kTM = 256, kTN = 128, kTK = 32, kTS = kTK + 8, kMI = kTM / 64;  // kMI: a warp's 16-row MMA tiles
constexpr int kGS = 3;                                       // the pipeline's stages
constexpr int kGStage = (kTM + kTN) * kTS;                   // BF16 values of a stage
constexpr size_t kGSmem = (size_t)kGS * kGStage * 2;         // 92,160 bytes

__device__ __forceinline__ void mv_mma(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mv_ldm4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *row) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mv_ldm4t(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *row) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void mv_cp16(void *dst, const void *src, bool live) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(live ? 16 : 0));
}
__device__ __forceinline__ void mv_cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int kN>
__device__ __forceinline__ void mv_cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(kN)); }

// torch's tanh GELU (ActivationGeluKernel.cu: kBeta = M_SQRT2 M_2_SQRTPI 0.5, kKappa = 0.044715 in the op's fp32; x + kKappa x^3
// contracted to one fma as nvcc does by default) on a BF16 value, rounded to BF16
__device__ __forceinline__ float mv_gelu_tanh(float x) {
    const float kBeta = (float)(M_SQRT2 * M_2_SQRTPI * 0.5), kKappa = 0.044715f;
    const float cube = __fmul_rn(__fmul_rn(x, x), x);
    const float inner = __fmul_rn(kBeta, __fmaf_rn(kKappa, cube, x));
    return bf16r(__fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.f, tanhf(inner))));
}
// vllm_c silu_and_mul: bf16(silu(gate)) in fp32 (x / (1 + expf(-x))), times up (+ beta 0), rounded
__device__ __forceinline__ float mv_swiglu(float g, float u) {
    const float s = bf16r(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))));
    return bf16r(__fmul_rn(s, u));
}

// the outputs (m, r) and (m, r + 1), r even: the pair a0, a1 (kMvSwiglu is handled by its caller)
template <int kKind>
__device__ __forceinline__ void mv_epi(const MvG &g, int m, int r, float a0, float a1) {
    const float v0 = bf16r(a0), v1 = bf16r(a1);
    const size_t o = (size_t)m * g.rows + r;
    if (kKind == kMvBits) {
        *(uint32_t *)(g.y + o) = mv_pack(v0, v1);
    } else if (kKind == kMvRes) {
        const uint32_t h = *(const uint32_t *)(g.y + o);
        const float h0 = __uint_as_float(h << 16), h1 = __uint_as_float(h & 0xffff0000u);
        *(uint32_t *)(g.y + o) = mv_pack(bf16r(__fadd_rn(h0, v0)), bf16r(__fadd_rn(h1, v1)));
    } else if (kKind == kMvGelu) {
        *(uint32_t *)(g.y + o) = mv_pack(mv_gelu_tanh(v0), mv_gelu_tanh(v1));
    } else {  // kMvQkv
        const int D = g.heads * g.hd, part = r / D, head = (r % D) / g.hd, d = r % g.hd, p = d / 2, half = g.hd / 2;
        float x0 = v0, x1 = v1;
        if (part < 2) {
            // freqs_cis[row, col][p]: rows' frequencies for the first quarter of the pairs, columns' after (precompute_freqs_cis_2d)
            const int at = p < half / 2 ? g.rc[2 * m] : g.rc[2 * m + 1];
            const float c = g.cs[((size_t)at * half + p) * 2], s = g.cs[((size_t)at * half + p) * 2 + 1];
            // c10::complex<float> operator*: (a c - b d) + (a d + b c) i, nvcc's contraction of each into one fma
            x0 = bf16r(__fmaf_rn(v0, c, -__fmul_rn(v1, s)));
            x1 = bf16r(__fmaf_rn(v0, s, __fmul_rn(v1, c)));
        }
        *(uint32_t *)(g.y + (((size_t)part * g.heads + head) * g.n + m) * g.hd + d) = mv_pack(x0, x1);
    }
}

template <int kKind>
__global__ void __launch_bounds__(256) mv_gemm(MvG g) {
    pdl_wait();
    extern __shared__ __align__(16) uint16_t smg[];  // kGS stages of [A kTM x kTS | B kTN x kTS]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const int nN = gridDim.x, nM = gridDim.y, L = blockIdx.y * nN + blockIdx.x, G = g.group > 1 ? g.group : 1;
    const int first = L / (G * nN) * G, gs = min(nM - first, G), rr = L % (G * nN);
    const int m0 = (first + rr % gs) * kTM, n0 = (rr / gs) * kTN;
    float c[kMI][8][4];
#pragma unroll
    for (int i = 0; i < kMI; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    // a step's tiles by cp.async (zeros past n, rows and k: k % 8 == 0, so a 16-byte chunk is all in or all out)
    auto load = [&](int stage, int k0) {
        uint16_t *As = smg + (size_t)stage * kGStage, *Bs = As + kTM * kTS;
#pragma unroll
        for (int i = 0; i < kTM / 64; i++) {
            const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8, m = m0 + row, kk = k0 + kc;
            const bool la = m < g.n && kk < g.k;
            mv_cp16(As + row * kTS + kc, g.xb + (la ? (size_t)m * g.k + kk : 0), la);
        }
#pragma unroll
        for (int i = 0; i < kTN / 64; i++) {
            const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8, r = n0 + row, kk = k0 + kc;
            const bool lb = r < g.rows && kk < g.k;
            mv_cp16(Bs + row * kTS + kc, g.w + (lb ? (size_t)r * g.k + kk : 0), lb);
        }
    };
    const int steps = (g.k + kTK - 1) / kTK;
#pragma unroll
    for (int s = 0; s < kGS - 1; s++) {
        if (s < steps) load(s, s * kTK);
        mv_cp_commit();
    }
    for (int s = 0; s < steps; s++) {
        mv_cp_wait<kGS - 2>();
        __syncthreads();  // step s's tiles are in; every warp is past step s - 1, whose stage the next load takes
        if (s + kGS - 1 < steps) load((s + kGS - 1) % kGS, (s + kGS - 1) * kTK);
        mv_cp_commit();
        const uint16_t *As = smg + (size_t)(s % kGS) * kGStage, *Bs = As + kTM * kTS;
#pragma unroll
        for (int kk = 0; kk < kTK; kk += 16) {
            if (s * kTK + kk >= g.k) break;
            uint32_t a[kMI][4], b[8][2];
            const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
            for (int i = 0; i < kMI; i++)
                mv_ldm4(a[i][0], a[i][1], a[i][2], a[i][3], As + (wm * (kTM / 4) + i * 16 + (mi & 1) * 8 + mr) * kTS + kk + (mi >> 1) * 8);
#pragma unroll
            for (int j = 0; j < 8; j += 2)
                mv_ldm4(b[j][0], b[j][1], b[j + 1][0], b[j + 1][1], Bs + (wn * 64 + (j + (mi >> 1)) * 8 + mr) * kTS + kk + (mi & 1) * 8);
#pragma unroll
            for (int i = 0; i < kMI; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) mv_mma(c[i][j], a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
        }
    }
#pragma unroll
    for (int i = 0; i < kMI; i++) {
        const int ma = m0 + wm * (kTM / 4) + i * 16 + gr, mb = ma + 8;
        if constexpr (kKind == kMvSwiglu) {
            // n-tile j even: 8 gate rows, j + 1 the up rows of the same 8 outputs (rows interleaved by 8; a warp's 64 rows start at a
            // multiple of 16)
            const int ow = g.rows / 2;
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const int r = n0 + wn * 64 + j * 8;
                if (r >= g.rows) continue;
                const int oc = r / 16 * 8 + 2 * t;
                if (ma < g.n)
                    *(uint32_t *)(g.y + (size_t)ma * ow + oc) =
                        mv_pack(mv_swiglu(bf16r(c[i][j][0]), bf16r(c[i][j + 1][0])), mv_swiglu(bf16r(c[i][j][1]), bf16r(c[i][j + 1][1])));
                if (mb < g.n)
                    *(uint32_t *)(g.y + (size_t)mb * ow + oc) =
                        mv_pack(mv_swiglu(bf16r(c[i][j][2]), bf16r(c[i][j + 1][2])), mv_swiglu(bf16r(c[i][j][3]), bf16r(c[i][j + 1][3])));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int r = n0 + wn * 64 + j * 8 + 2 * t;
                if (r >= g.rows) continue;
                if (ma < g.n) mv_epi<kKind>(g, ma, r, c[i][j][0], c[i][j][1]);
                if (mb < g.n) mv_epi<kKind>(g, mb, r, c[i][j][2], c[i][j][3]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------- the attention (head dim 128)
constexpr int kHD = 128, kAQ = 128, kAK = 64, kAS = kHD + 8, kAW = 8;  // queries a block, keys a tile, a shared row's stride, warps
constexpr size_t kATile = (size_t)kAK * kAS;                            // BF16 values of one K or V tile
constexpr size_t kASmem = 4 * kATile * 2;                               // [2 buffers][K, V] tiles: 69,632 bytes

// rows r0 .. r0 + 63 of src [n][128] (zeros past n) into the tile dst [64][kAS]: 1024 chunks of 16 bytes, 4 a thread
__device__ __forceinline__ void mv_tile(uint16_t *dst, const uint16_t *src, int r0, int n) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int idx = threadIdx.x + i * 256, row = idx >> 4, ch = (idx & 15) * 8, r = r0 + row;
        mv_cp16(dst + row * kAS + ch, src + (size_t)(r < n ? r : 0) * kHD + ch, r < n);
    }
}

__global__ void __launch_bounds__(32 * kAW) mv_attn(uint16_t *o, const uint16_t *pack, int n, int heads, float sl2) {
    pdl_wait();
    extern __shared__ __align__(16) uint16_t sm[];
    uint16_t *Kt[2] = {sm, sm + 2 * kATile}, *Vt[2] = {sm + kATile, sm + 3 * kATile};
    const int h = blockIdx.y, q0 = blockIdx.x * kAQ;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gr = lane >> 2, t = lane & 3, mi = lane >> 3, mr = lane & 7;
    const uint16_t *Q = pack + (size_t)h * n * kHD, *K = pack + ((size_t)heads + h) * n * kHD, *V = pack + ((size_t)2 * heads + h) * n * kHD;
    // the block's 128 queries staged through buffer 1 (its K and V tiles, contiguous: 128 rows), tile 0 into buffer 0
    mv_tile(Kt[1], Q, q0, n);
    mv_tile(Vt[1], Q, q0 + kAK, n);
    mv_cp_commit();
    mv_tile(Kt[0], K, 0, n);
    mv_tile(Vt[0], V, 0, n);
    mv_cp_commit();
    mv_cp_wait<1>();
    __syncthreads();
    uint32_t qa[8][4];
#pragma unroll
    for (int c = 0; c < 8; c++) mv_ldm4(qa[c][0], qa[c][1], qa[c][2], qa[c][3], Kt[1] + (warp * 16 + (mi & 1) * 8 + mr) * kAS + c * 16 + (mi >> 1) * 8);
    __syncthreads();
    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    float mx[2] = {-INFINITY, -INFINITY}, ls[2] = {0.f, 0.f};
    const int tiles = (n + kAK - 1) / kAK;
    for (int it = 0; it < tiles; it++) {
        const int cur = it & 1;
        if (it + 1 < tiles) {
            mv_tile(Kt[cur ^ 1], K, (it + 1) * kAK, n);
            mv_tile(Vt[cur ^ 1], V, (it + 1) * kAK, n);
        }
        mv_cp_commit();
        mv_cp_wait<1>();
        __syncthreads();
        const uint16_t *Ks = Kt[cur], *Vs = Vt[cur];
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int c = 0; c < 8; c++) {
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                uint32_t b0, b1, b2, b3;
                mv_ldm4(b0, b1, b2, b3, Ks + ((j + (mi >> 1)) * 8 + mr) * kAS + c * 16 + (mi & 1) * 8);
                mv_mma(s[j], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
                mv_mma(s[j + 1], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b2, b3);
            }
        }
        const int k0 = it * kAK;
        if (k0 + kAK > n) {  // the last tile: keys past n out
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int kc = k0 + j * 8 + 2 * t;
                if (kc >= n) s[j][0] = s[j][2] = -INFINITY;
                if (kc + 1 >= n) s[j][1] = s[j][3] = -INFINITY;
            }
        }
        // the online softmax (FlashAttention-2 softmax_rescale_o): rows gr (values 0, 1) and gr + 8 (2, 3)
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            float m = mx[hr];
#pragma unroll
            for (int j = 0; j < 8; j++) m = fmaxf(m, fmaxf(s[j][2 * hr], s[j][2 * hr + 1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const float ms = __fmul_rn(m, sl2);
            const float sc = exp2f(__fmul_rn(__fsub_rn(mx[hr], m), sl2));  // the old row's scale (0 at the first tile: -inf)
            mx[hr] = m;
            ls[hr] = __fmul_rn(ls[hr], sc);
#pragma unroll
            for (int j = 0; j < 16; j++) acc[j][2 * hr] = __fmul_rn(acc[j][2 * hr], sc), acc[j][2 * hr + 1] = __fmul_rn(acc[j][2 * hr + 1], sc);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float p0 = exp2f(__fmaf_rn(s[j][2 * hr], sl2, -ms)), p1 = exp2f(__fmaf_rn(s[j][2 * hr + 1], sl2, -ms));
                s[j][2 * hr] = p0, s[j][2 * hr + 1] = p1;
                ls[hr] = __fadd_rn(__fadd_rn(ls[hr], p0), p1);
            }
        }
        // o += p v: p (BF16) as the A operand, V's tile by ldmatrix.trans as B
#pragma unroll
        for (int kc = 0; kc < 4; kc++) {
            const uint32_t a0 = mv_pack(bf16r(s[2 * kc][0]), bf16r(s[2 * kc][1])), a1 = mv_pack(bf16r(s[2 * kc][2]), bf16r(s[2 * kc][3]));
            const uint32_t a2 = mv_pack(bf16r(s[2 * kc + 1][0]), bf16r(s[2 * kc + 1][1])), a3 = mv_pack(bf16r(s[2 * kc + 1][2]), bf16r(s[2 * kc + 1][3]));
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
                uint32_t b0, b1, b2, b3;
                mv_ldm4t(b0, b1, b2, b3, Vs + (kc * 16 + (mi & 1) * 8 + mr) * kAS + j * 8 + (mi >> 1) * 8);
                mv_mma(acc[j], a0, a1, a2, a3, b0, b1);
                mv_mma(acc[j + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
        float l = ls[hr];
        l = __fadd_rn(l, __shfl_xor_sync(0xffffffffu, l, 1));
        l = __fadd_rn(l, __shfl_xor_sync(0xffffffffu, l, 2));
        const float inv = __fdiv_rn(1.f, l);
        const int r = q0 + warp * 16 + gr + 8 * hr;
        if (r >= n) continue;
        uint16_t *orow = o + (size_t)r * heads * kHD + (size_t)h * kHD;
#pragma unroll
        for (int j = 0; j < 16; j++)
            *(uint32_t *)(orow + j * 8 + 2 * t) = mv_pack(bf16r(__fmul_rn(acc[j][2 * hr], inv)), bf16r(__fmul_rn(acc[j][2 * hr + 1], inv)));
    }
}

// the check's reference: a thread a (query, head), fp32 throughout (two passes over the keys), o fp32
__global__ void mv_attn_ref(float *o, const uint16_t *pack, int n, int heads, float scale) {
    const int r = blockIdx.x * 64 + threadIdx.x, h = blockIdx.y;
    if (r >= n) return;
    const uint16_t *q = pack + ((size_t)h * n + r) * kHD, *K = pack + ((size_t)heads + h) * n * kHD, *V = pack + ((size_t)2 * heads + h) * n * kHD;
    float m = -INFINITY;
    for (int j = 0; j < n; j++) {
        float d = 0.f;
        for (int e = 0; e < kHD; e++) d += mv_bf(q[e]) * mv_bf(K[(size_t)j * kHD + e]);
        m = fmaxf(m, d * scale);
    }
    float acc[kHD];
    for (int e = 0; e < kHD; e++) acc[e] = 0.f;
    float l = 0.f;
    for (int j = 0; j < n; j++) {
        float d = 0.f;
        for (int e = 0; e < kHD; e++) d += mv_bf(q[e]) * mv_bf(K[(size_t)j * kHD + e]);
        const float p = expf(d * scale - m);
        l += p;
        for (int e = 0; e < kHD; e++) acc[e] += p * mv_bf(V[(size_t)j * kHD + e]);
    }
    for (int e = 0; e < kHD; e++) o[((size_t)r * heads + h) * kHD + e] = acc[e] / l;
}

}  // namespace

extern "C" {

void stbl_mv_patches(uint16_t *x, const uint16_t *pixels, int H, int W, int patch, int kc, cudaStream_t st) {
    const size_t total = (size_t)(H / patch) * (W / patch) * kc;
    launch(mv_patches, dim3((unsigned)GRID(total, 256)), 256, 0, st, x, pixels, H, W, patch, kc);
}

void stbl_mv_rmsnorm(uint16_t *y, const uint16_t *x, const uint16_t *w, int n, int dim, float eps, cudaStream_t st) {
    if (n > 0) launch(mv_rmsnorm, dim3((unsigned)n), 256, 0, st, y, x, w, dim, eps);
}

void stbl_mv_merge(uint16_t *y, const uint16_t *x, int hp, int wp, int dim, int m, cudaStream_t st) {
    const size_t total = (size_t)hp * wp * dim;
    launch(mv_merge, dim3((unsigned)GRID(total, 256)), 256, 0, st, y, x, hp, wp, dim, m);
}

void stbl_mv_linear(int kind, uint16_t *y, const uint16_t *xb, const uint16_t *w, int rows, int k, int n, const int *rc, const float *cs,
                    int heads, int hd, cudaStream_t st) {
    if (rows <= 0 || rows % 16 || k <= 0 || k % 8 || kind < kMvBits || kind > kMvQkv || (kind == kMvQkv && (hd % 4 || rows != 3 * heads * hd)))
        throw std::runtime_error("stbl_mv_linear: shape " + std::to_string(rows) + " x " + std::to_string(k) + " / kind " + std::to_string(kind));
    if (n <= 0) return;
    static const bool attr = [] {
        const int b = (int)kGSmem;
        return cudaFuncSetAttribute(mv_gemm<kMvBits>, cudaFuncAttributeMaxDynamicSharedMemorySize, b) == cudaSuccess &&
               cudaFuncSetAttribute(mv_gemm<kMvRes>, cudaFuncAttributeMaxDynamicSharedMemorySize, b) == cudaSuccess &&
               cudaFuncSetAttribute(mv_gemm<kMvGelu>, cudaFuncAttributeMaxDynamicSharedMemorySize, b) == cudaSuccess &&
               cudaFuncSetAttribute(mv_gemm<kMvSwiglu>, cudaFuncAttributeMaxDynamicSharedMemorySize, b) == cudaSuccess &&
               cudaFuncSetAttribute(mv_gemm<kMvQkv>, cudaFuncAttributeMaxDynamicSharedMemorySize, b) == cudaSuccess;
    }();
    if (!attr) throw std::runtime_error("stbl_mv_linear: the GEMM's shared memory refused");
    MvG g = {y, xb, w, rc, cs, rows, k, n, 4, heads, hd};
    const dim3 grid((unsigned)GRID(rows, kTN), (unsigned)GRID(n, kTM));
    switch (kind) {
        case kMvBits: launch(mv_gemm<kMvBits>, grid, 256, kGSmem, st, g); break;
        case kMvRes: launch(mv_gemm<kMvRes>, grid, 256, kGSmem, st, g); break;
        case kMvGelu: launch(mv_gemm<kMvGelu>, grid, 256, kGSmem, st, g); break;
        case kMvSwiglu: launch(mv_gemm<kMvSwiglu>, grid, 256, kGSmem, st, g); break;
        default: launch(mv_gemm<kMvQkv>, grid, 256, kGSmem, st, g); break;
    }
}

void stbl_mv_attention(uint16_t *o, const uint16_t *pack, int n, int heads, cudaStream_t st) {
    static const bool attr = [] {
        return cudaFuncSetAttribute(mv_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kASmem) == cudaSuccess;
    }();
    if (!attr) throw std::runtime_error("stbl_mv_attention: the attention's shared memory (69,632 bytes) refused");
    if (n <= 0) return;
    const float scale = (float)(1.0 / sqrt((double)kHD));
    const float sl2 = (float)((double)scale * 1.4426950408889634074);  // FlashAttention-2's scale_softmax_log2
    launch(mv_attn, dim3((unsigned)GRID(n, kAQ), (unsigned)heads), 32 * kAW, kASmem, st, o, pack, n, heads, sl2);
}

int stbl_mv_attn_check(int n, int heads, uint32_t seed, long long *out, char *err, int errlen) {
    uint16_t *pack = nullptr, *o = nullptr;
    float *ref = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    int rc = 0;
    try {
        if (n <= 0 || heads <= 0) throw std::runtime_error("sizes");
        const size_t cnt = (size_t)3 * heads * n * kHD, oc = (size_t)n * heads * kHD;
        std::vector<uint16_t> h(cnt);
        uint32_t x = seed ? seed : 1u;
        for (size_t i = 0; i < cnt; i++) {
            x ^= x << 13, x ^= x >> 17, x ^= x << 5;
            const float v = ((float)(x >> 8) / 16777216.f - 0.5f) * 6.f;
            uint32_t u;
            memcpy(&u, &v, 4);
            h[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        auto ck = [](cudaError_t e, const char *w) {
            if (e != cudaSuccess) throw std::runtime_error(std::string(w) + ": " + cudaGetErrorString(e));
        };
        ck(cudaMalloc(&pack, cnt * 2), "cudaMalloc"), ck(cudaMalloc(&o, oc * 2), "cudaMalloc"), ck(cudaMalloc(&ref, oc * 4), "cudaMalloc");
        ck(cudaMemcpy(pack, h.data(), cnt * 2, cudaMemcpyHostToDevice), "upload");
        ck(cudaEventCreate(&e0), "event"), ck(cudaEventCreate(&e1), "event");
        stbl_mv_attention(o, pack, n, heads, 0);
        ck(cudaEventRecord(e0, 0), "event");
        stbl_mv_attention(o, pack, n, heads, 0);
        ck(cudaEventRecord(e1, 0), "event");
        mv_attn_ref<<<dim3((unsigned)GRID(n, 64), (unsigned)heads), 64>>>(ref, pack, n, heads, (float)(1.0 / sqrt((double)kHD)));
        ck(cudaDeviceSynchronize(), "run");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "event");
        std::vector<uint16_t> ho(oc);
        std::vector<float> hr(oc);
        ck(cudaMemcpy(ho.data(), o, oc * 2, cudaMemcpyDeviceToHost), "read");
        ck(cudaMemcpy(hr.data(), ref, oc * 4, cudaMemcpyDeviceToHost), "read");
        double worst = 0;
        for (size_t i = 0; i < oc; i++) {
            const uint32_t u = (uint32_t)ho[i] << 16;
            float v;
            memcpy(&v, &u, 4);
            worst = std::max(worst, (double)fabsf(v - hr[i]));
        }
        out[0] = (long long)(worst * 1e6), out[1] = (long long)(ms * 1000.0);
    } catch (const std::exception &x) {
        if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", x.what());
        rc = -1;
    }
    if (pack) cudaFree(pack);
    if (o) cudaFree(o);
    if (ref) cudaFree(ref);
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    return rc;
}

}  // extern "C"
