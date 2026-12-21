// GEMV on F11 blocks (core/f11_format.h; STBL_F11_RES resident matrices, STBL_F11 experts): the two BF16 GEMV skeletons with the
// 11-bit decode in place of the BF16 load. Every value reaches the thread and accumulator the BF16 kernel gives it and is multiplied
// and added in the same order, then the same butterfly, so each output is bit for bit stbl_gemv_bf16_n's (stbl_gemv_bf16_cols's)
// on the decoded matrix.
//   W (k % 512 == 0, resident): ops/gemv_wv_f12.cu's kernel (gemv_wv's loop) with a lane's 16 raw bytes per row and 24 code bytes
//     per group of 4 rows a stage, decoded into the same shared-memory words.
//   K (experts; resident with k % 512 != 0): models/qwen4_exp/kernels_f12q.cu's kc5 kernel: four rows a warp, eight threads a row,
//     a thread's 4 raw words + 24 code bytes a segment (one segment read ahead), the columns' activations a segment at a time in
//     shared memory, any tail of k % 512 (a multiple of 32) values after the segments.
//   Exceptions: at the start a warp copies its 4 rows' exception bytes into its part of shared memory (one coalesced pass; a warp
//     whose rows have more than fit reads them from the list instead); a block of 4 values takes its exponents by one byte permute
//     of the two exception words at its cursor, no branch (f11::dec4).
//   Decode (STBL_F11_RES's prefill of more than kMaxPos positions): a whole block into BF16, then the BF16 path.
// A compile unit.
#include <stdint.h>
#include <string.h>

#include <vector>

#include "core/f11_format.h"
#include "ops/common.cuh"

namespace {

constexpr int kF11ExcW = 256;  // a warp's exception words in shared memory (1 KiB)
constexpr int kF11Cols = 8;
constexpr int kF11T = 16;      // gemv_wv's kWvT: blocks of 32 values a stage (512 values)

__device__ __forceinline__ uint32_t *f11_smem() {
    extern __shared__ __align__(16) uint32_t f11_sm[];
    return f11_sm;
}

// The warp's exceptions s0 .. s1 - 1 of the list esc into its shared words sw (when they fit, with the two words a cursor reads):
// ep / off then read word i of the list's bytes from (i - off / 4); else the list itself.
__device__ __forceinline__ void f11_stage(uint32_t *sw, const uint8_t *esc, uint32_t s0, uint32_t s1, int lane, const uint32_t *&ep,
                                          uint32_t &off) {
    const uint32_t s0a = s0 & ~3u, words = (s1 - s0a) / 4 + 2;
    const uint32_t *g = reinterpret_cast<const uint32_t *>(esc + s0a);
    if (words <= (uint32_t)kF11ExcW) {
        for (uint32_t i = lane; i < words; i += 32) sw[i] = __ldg(g + i);
        __syncwarp();
        ep = sw, off = s0a;
    } else {
        ep = reinterpret_cast<const uint32_t *>(esc), off = 0;
    }
}

// The exception words at a cursor
__device__ __forceinline__ void f11_ew(const uint32_t *ep, uint32_t off, uint32_t cur, uint32_t &e0, uint32_t &e1) {
    const uint32_t i = (cur - off) >> 2;
    e0 = ep[i], e1 = ep[i + 1];
}

// 12 code bits at bit b (compile-time after unrolling) of a thread's code words
template <int N>
__device__ __forceinline__ uint32_t f11_c12(const uint32_t (&w)[N], int b) {
    const int i = b / 32, s = b % 32;
    return (s <= 20 ? w[i] >> s : f11::fsr(w[i], w[i + 1], s)) & 0xfffu;
}

// ---------------------------------------------------------------- W: gemv_wv_f12's kernel on the F11 stage
// IL (stbl_gemv_f11w_il, a measurement arm only): the stage's 768 code bytes as 6 lane-interleaved 4-byte words (word w of lane l at
// 2048 + 4 (32 w + l)), six 4-byte loads a lane in place of one 16-byte and one 8-byte; the same bits, the same decode.
template <int NC, bool IL = false>
__global__ void __launch_bounds__(256, 2) k_gemv_f11w(float *y, const uint8_t *dense, const f11::RecW *rec, const uint8_t *esc,
                                                      const float *x, size_t xs, int rows, int k, int round_out) {
    constexpr int T = kF11T, P = T * 2 + 4;  // gemv_wv's WT = 2 (BF16)
    uint32_t *sm = f11_smem();
    const int warps = blockDim.x / 32, wi = threadIdx.x / 32;
    const int lane = threadIdx.x & 31, g = lane / 8, j = lane & 7;
    const int rb = (blockIdx.x * warps + wi) * 4;
    const int rw = min(rb, rows - 4), r = rw + g;  // past the end: repeat the last rows (the shuffles need every thread)
    const int ns = k / (32 * T);
    const uint8_t *d0 = dense + (size_t)(rw / 4) * ns * f11::kStageBytesW;
    const float *xr = x + 4 * j;
    uint32_t *sw = sm + wi * 4 * 8 * P;
    uint32_t *se = sm + warps * 4 * 8 * P + wi * kF11ExcW;
    const uint32_t *col = sw + (g * 8 + j) * P;
    uint32_t base4[4], cur[4], tot3 = 0;
#pragma unroll
    for (int q = 0; q < 4; q++) {  // the lane's first exception in row q: the row's start plus the counts of the lanes before it
        const f11::RecW &R = rec[rw + q];
        const uint32_t c = R.cnt[lane];
        uint32_t incl = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += v;
        }
        base4[q] = R.base * 0x01010101u, cur[q] = R.start + incl - c;
        if (q == 3) tot3 = R.start + (uint32_t)__shfl_sync(0xffffffffu, (int)incl, 31);
    }
    uint4 nr[4], nc4;
    uint2 nc2;
    auto load = [&](int s) {
        const uint8_t *p = d0 + (size_t)s * f11::kStageBytesW;
#pragma unroll
        for (int q = 0; q < 4; q++) nr[q] = __ldcs((const uint4 *)(p + 512 * q) + lane);
        if (IL) {
            const unsigned *c = (const unsigned *)(p + 2048) + lane;
            nc4 = make_uint4(__ldcs(c), __ldcs(c + 32), __ldcs(c + 64), __ldcs(c + 96)), nc2 = make_uint2(__ldcs(c + 128), __ldcs(c + 160));
        } else {
            nc4 = __ldcs((const uint4 *)(p + 2048) + lane);
            nc2 = __ldcs((const uint2 *)(p + 2560) + lane);
        }
    };
    float acc[NC][4] = {};
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    const uint32_t *ep;
    uint32_t off;
    f11_stage(se, esc, rec[rw].start, tot3, lane, ep, off);
    for (int s = 0; s < ns; s++) {
        __syncwarp();
        const uint32_t cw[6] = {nc4.x, nc4.y, nc4.z, nc4.w, nc2.x, nc2.y};
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint32_t rv[4] = {nr[q].x, nr[q].y, nr[q].z, nr[q].w};
#pragma unroll
            for (int i = 0; i < 2; i++) {  // gemv_wv's store of the lane's 16-byte load i: block (lane + 32 i) / 4, thread 2 (lane % 4)
                uint32_t wd[4];
#pragma unroll
                for (int h = 0; h < 2; h++) {  // values t = 4 (2 i + h) .. + 3
                    const int gq = 2 * i + h;
                    uint32_t e0, e1;
                    f11_ew(ep, off, cur[q], e0, e1);
                    f11::dec4(rv[gq], f11_c12(cw, 48 * q + 12 * gq), base4[q], e0, e1, cur[q], wd[2 * h], wd[2 * h + 1]);
                }
                const int b = (lane + 32 * i) / 4, j0 = 2 * (lane % 4);
                uint32_t *d = sw + (q * 8 + j0) * P + b * 2;
                *(uint2 *)d = make_uint2(wd[0], wd[1]), *(uint2 *)(d + P) = make_uint2(wd[2], wd[3]);
            }
        }
        __syncwarp();
        if (s + 1 < ns) load(s + 1);
        const int t0 = s * T;
#pragma unroll 2
        for (int u = 0; u < T; u += 2) {  // gemv_wv's loop for W = BF16, word for word
            const uint4 wq = *(const uint4 *)(col + u * 2);
            const uint32_t wv[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
            for (int e = 0; e < 2; e++) {
                float wf[4];
                wf[0] = __uint_as_float(wv[2 * e] << 16), wf[1] = __uint_as_float(wv[2 * e] & 0xffff0000u);
                wf[2] = __uint_as_float(wv[2 * e + 1] << 16), wf[3] = __uint_as_float(wv[2 * e + 1] & 0xffff0000u);
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    const float4 xv = *(const float4 *)(xr + (size_t)c * xs + (t0 + u + e) * 32);
                    acc[c][0] = fmaf(xv.x, wf[0], acc[c][0]);
                    acc[c][1] = fmaf(xv.y, wf[1], acc[c][1]);
                    acc[c][2] = fmaf(xv.z, wf[2], acc[c][2]);
                    acc[c][3] = fmaf(xv.w, wf[3], acc[c][3]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            v[e] = acc[c][e];
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);  // lane xor 16
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 2);  // xor 8
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 1);  // xor 4
        }
        const float a = (v[0] + v[2]) + (v[1] + v[3]);  // xor 2, then xor 1
        if (j == 0 && rb < rows) y[(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}

// ---------------------------------------------------------------- K: the kc5 kernel on F11 rows
struct F11Cols {
    const uint8_t *w[kMxBatch];
    int n[kMxBatch];
    const float *x[kMxBatch][kF11Cols];
    float *y[kMxBatch][kF11Cols];
};

struct F11Seg {
    uint4 raw[4], c4;
    uint2 c2;
};

// Segment s of a row (row4: its first uint4): thread j's 4 raw words and its 24 code bytes (16 + 8 bytes; which comes first by j's
// parity, the 16-byte word aligned either way).
__device__ __forceinline__ F11Seg f11_seg(const uint4 *row4, int s, int j) {
    const uint4 *p = row4 + s * (f11::kSegBytesK / 16);
    const uint8_t *cb = reinterpret_cast<const uint8_t *>(p) + 512 + 24 * j;
    const int odd = j & 1;
    F11Seg v;
#pragma unroll
    for (int g = 0; g < 4; g++) v.raw[g] = __ldcs(p + g * 8 + j);
    v.c4 = __ldcs(reinterpret_cast<const uint4 *>(cb + 8 * odd));
    v.c2 = __ldcs(reinterpret_cast<const uint2 *>(cb + 16 - 16 * odd));
    return v;
}

template <int NC>
__device__ __forceinline__ void f11_fma(float (&acc)[NC > 0 ? NC : 1][4], const float4 *tile, int i, uint32_t ab, uint32_t cd) {
    const float w0 = __uint_as_float(ab << 16), w1 = __uint_as_float(ab & 0xffff0000u);
    const float w2 = __uint_as_float(cd << 16), w3 = __uint_as_float(cd & 0xffff0000u);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 a = tile[128 * c + i];
        acc[c][0] = __fmaf_rn(a.x, w0, acc[c][0]);
        acc[c][1] = __fmaf_rn(a.y, w1, acc[c][1]);
        acc[c][2] = __fmaf_rn(a.z, w2, acc[c][2]);
        acc[c][3] = __fmaf_rn(a.w, w3, acc[c][3]);
    }
}

// NC columns of matrix blockIdx.y; tile: 128 float4 a column (a segment's activations). k / 512 segments, then the tail.
template <int NC>
__device__ __forceinline__ void f11_dot(const F11Cols &b, const uint8_t *esc, int rows, int k, int ro, float4 *tile, uint32_t *se_all) {
    const int e = blockIdx.y, lane = threadIdx.x & 31, j = threadIdx.x & 7;
    const int rb = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    const int r = min(rb, rows - 4) + (lane >> 3);  // past the end: repeat the last rows (the shuffles need every thread)
    const int segs = k / 512, t = k % 512, nb = t / 32;
    const uint64_t rowb = (uint64_t)segs * f11::kSegBytesK + (t ? (uint64_t)t + 8ull * (((3 * t + 63) / 64 + 7) / 8 * 8) : 0);
    const uint8_t *w = b.w[e];
    const uint4 *row4 = reinterpret_cast<const uint4 *>(w + rowb * r);
    const uint4 rec = __ldcs(reinterpret_cast<const uint4 *>(w + rowb * rows) + r);
    F11Seg cur_s = {};
    if (segs) cur_s = f11_seg(row4, 0, j);
    // the tail: thread j's raw words (full groups, then the last nb % 4 blocks) and code words
    uint32_t traw[12] = {}, tpw[3] = {}, tc[6] = {};
    const int g4 = nb / 4, p = nb % 4;
    if (t) {
        const uint8_t *t0 = w + rowb * r + (uint64_t)segs * f11::kSegBytesK;
#pragma unroll
        for (int g = 0; g < 3; g++)
            if (g < g4) {
                const uint4 v = __ldcs(reinterpret_cast<const uint4 *>(t0 + 128 * g + 16 * j));
                traw[4 * g] = v.x, traw[4 * g + 1] = v.y, traw[4 * g + 2] = v.z, traw[4 * g + 3] = v.w;
            }
#pragma unroll
        for (int i = 0; i < 3; i++)
            if (i < p) tpw[i] = __ldcs(reinterpret_cast<const unsigned *>(t0 + 128 * g4 + 4 * p * j + 4 * i));
        const int cb = ((3 * t + 63) / 64 + 7) / 8 * 8;
#pragma unroll
        for (int i = 0; i < 3; i++)
            if (8 * i < cb) {
                const uint2 v = __ldcs(reinterpret_cast<const uint2 *>(t0 + t + cb * j + 8 * i));
                tc[2 * i] = v.x, tc[2 * i + 1] = v.y;
            }
    }
    pdl_wait();  // weights only before it (STBL_PDL)

    const uint32_t base4 = (rec.y & 255u) * 0x01010101u;
    uint32_t cursor = rec.x;
    for (int i = 0; i < j; ++i) cursor += (i < 3 ? rec.y >> (8 * (i + 1)) : rec.z >> (8 * (i - 3))) & 255u;
    const uint32_t s0 = (uint32_t)__shfl_sync(0xffffffffu, (int)rec.x, 0);
    const uint32_t s1 = (uint32_t)__shfl_sync(0xffffffffu, (int)(rec.x + (rec.w & 0xffffu)), 24);
    const uint32_t *ep;
    uint32_t off;
    f11_stage(se_all + (threadIdx.x / 32) * kF11ExcW, esc, s0, s1, lane, ep, off);

    const float4 *x[NC > 0 ? NC : 1];
#pragma unroll
    for (int c = 0; c < NC; ++c) x[c] = reinterpret_cast<const float4 *>(b.x[e][c]);
    float acc[NC > 0 ? NC : 1][4] = {};
#pragma unroll 1
    for (int s = 0; s < segs; ++s) {
        const F11Seg v = cur_s;
        if (s + 1 < segs) cur_s = f11_seg(row4, s + 1, j);
        if (s) __syncthreads();  // every reader of the previous segment's tile is done
#pragma unroll
        for (int c = 0; c < NC; ++c) tile[128 * c + threadIdx.x] = x[c][128 * s + threadIdx.x];
        __syncthreads();
        const int odd = j & 1;
        const uint32_t cw[6] = {odd ? v.c2.x : v.c4.x, odd ? v.c2.y : v.c4.y, odd ? v.c4.x : v.c4.z,
                                odd ? v.c4.y : v.c4.w, odd ? v.c4.z : v.c2.x, odd ? v.c4.w : v.c2.y};
#pragma unroll
        for (int bb = 0; bb < 16; ++bb) {
            const uint4 &rr = v.raw[bb / 4];
            const uint32_t raw = (bb & 3) == 0 ? rr.x : (bb & 3) == 1 ? rr.y : (bb & 3) == 2 ? rr.z : rr.w;
            uint32_t e0, e1, ab, cd;
            f11_ew(ep, off, cursor, e0, e1);
            f11::dec4(raw, f11_c12(cw, 12 * bb), base4, e0, e1, cursor, ab, cd);
            f11_fma<NC>(acc, tile, 8 * bb + j, ab, cd);
        }
    }
    if (t) {  // nb blocks: the activations' float4s 128 segs .. 128 segs + 8 nb - 1 of each column
        __syncthreads();
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if ((int)threadIdx.x < 8 * nb) tile[128 * c + threadIdx.x] = x[c][128 * segs + threadIdx.x];
        __syncthreads();
#pragma unroll
        for (int bb = 0; bb < 15; ++bb)
            if (bb < nb) {
                const int pi = bb - 4 * g4;
                const uint32_t raw = bb < 4 * g4 ? traw[bb < 12 ? bb : 0] : pi == 0 ? tpw[0] : pi == 1 ? tpw[1] : tpw[2];
                uint32_t e0, e1, ab, cd;
                f11_ew(ep, off, cursor, e0, e1);
                f11::dec4(raw, f11_c12(tc, 12 * bb), base4, e0, e1, cursor, ab, cd);
                f11_fma<NC>(acc, tile, 8 * bb + j, ab, cd);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float &v = acc[c][m];
#pragma unroll
            for (int d = 4; d; d /= 2) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));  // lane xor 16, 8, 4
        }
        const float out = __fadd_rn(__fadd_rn(acc[c][0], acc[c][2]), __fadd_rn(acc[c][1], acc[c][3]));  // xor 2, then xor 1
        if (!j && rb < rows) b.y[e][c][r] = ro ? bf16r(out) : out;
    }
}

// NC > 0: every matrix of the launch has NC columns; NC 0: each block takes its matrix's count (0: no columns).
template <int NC>
__global__ __launch_bounds__(128) void k_f11k(const __grid_constant__ F11Cols b, const uint8_t *esc, int rows, int k, int ro) {
    uint32_t *sm = f11_smem();
    uint32_t *se = sm;  // 4 warps x kF11ExcW words, then the tile
    float4 *tile = reinterpret_cast<float4 *>(sm + 4 * kF11ExcW);
    if constexpr (NC > 0) {
        f11_dot<NC>(b, esc, rows, k, ro, tile, se);
    } else {
#define F11K_N(c) \
    case c: f11_dot<c>(b, esc, rows, k, ro, tile, se); break;
        switch (b.n[blockIdx.y]) {
            F11K_N(1) F11K_N(2) F11K_N(3) F11K_N(4) F11K_N(5) F11K_N(6) F11K_N(7) F11K_N(8)
            default: pdl_wait(); break;  // a matrix without columns
        }
#undef F11K_N
    }
}

// ---------------------------------------------------------------- decode a whole block into BF16
// K: a thread per (row, j); esc the list the records' starts index.
__global__ void k_f11_dec_k(uint16_t *out, const uint8_t *w, const uint8_t *esc, int rows, int k) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x, r = id / 8, j = id % 8;
    pdl_wait();
    if (r >= rows) return;
    const int segs = k / 512, t = k % 512, nb = t / 32;
    const int cb = t ? ((3 * t + 63) / 64 + 7) / 8 * 8 : 0;
    const uint64_t rowb = (uint64_t)segs * f11::kSegBytesK + (t ? (uint64_t)t + 8ull * cb : 0);
    const uint8_t *row = w + rowb * r;
    const uint4 rec = *reinterpret_cast<const uint4 *>(w + rowb * rows + (uint64_t)16 * r);
    const uint32_t base4 = (rec.y & 255u) * 0x01010101u;
    uint32_t cursor = rec.x;
    for (int i = 0; i < j; ++i) cursor += (i < 3 ? rec.y >> (8 * (i + 1)) : rec.z >> (8 * (i - 3))) & 255u;
    const uint32_t *ep = reinterpret_cast<const uint32_t *>(esc);
    uint16_t *o = out + (size_t)r * k + 4 * j;
    for (int s = 0; s < segs + (t ? 1 : 0); s++) {
        const bool tl = s == segs;
        const uint8_t *p = row + (uint64_t)s * f11::kSegBytesK;
        const uint8_t *cp = tl ? p + t + cb * j : p + 512 + 24 * j;
        uint32_t cw[6];
        for (int i = 0; i < 6; i++) cw[i] = (tl && 4 * i >= cb) ? 0u : *reinterpret_cast<const uint32_t *>(cp + 4 * i);
        const int nblk = tl ? nb : 16;
        for (int bb = 0; bb < nblk; bb++) {
            uint32_t raw;
            if (!tl) raw = *reinterpret_cast<const uint32_t *>(p + ((bb / 4) * 8 + j) * 16 + (bb % 4) * 4);
            else if (bb < 4 * (nb / 4)) raw = *reinterpret_cast<const uint32_t *>(p + 128 * (bb / 4) + 16 * j + (bb % 4) * 4);
            else raw = *reinterpret_cast<const uint32_t *>(p + 128 * (nb / 4) + 4 * (nb % 4) * j + 4 * (bb - 4 * (nb / 4)));
            const int bit = 12 * bb, wi = bit / 32, sh = bit % 32;
            const uint32_t c12 = (sh <= 20 ? cw[wi] >> sh : f11::fsr(cw[wi], cw[wi + 1], sh)) & 0xfffu;
            uint32_t ab, cd;
            f11::dec4(raw, c12, base4, ep[cursor >> 2], ep[(cursor >> 2) + 1], cursor, ab, cd);
            *reinterpret_cast<uint2 *>(o + (size_t)s * 512 + 32 * bb) = make_uint2(ab, cd);
        }
    }
}

// W: a thread per (row, lane).
__global__ void k_f11_dec_w(uint16_t *out, const uint8_t *dense, const f11::RecW *rec, const uint8_t *esc, int rows, int k) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x, r = id / 32, lane = id % 32;
    pdl_wait();
    if (r >= rows) return;
    const int ns = k / 512, q = r % 4;
    const f11::RecW &R = rec[r];
    uint32_t cursor = R.start;
    for (int l = 0; l < lane; l++) cursor += R.cnt[l];
    const uint32_t base4 = R.base * 0x01010101u;
    const uint32_t *ep = reinterpret_cast<const uint32_t *>(esc);
    for (int s = 0; s < ns; s++) {
        const uint8_t *p = dense + ((size_t)(r / 4) * ns + s) * f11::kStageBytesW;
        const uint4 rv4 = *reinterpret_cast<const uint4 *>(p + 512 * q + 16 * lane);
        const uint4 c4 = *reinterpret_cast<const uint4 *>(p + 2048 + 16 * lane);
        const uint2 c2 = *reinterpret_cast<const uint2 *>(p + 2560 + 8 * lane);
        const uint32_t cw[6] = {c4.x, c4.y, c4.z, c4.w, c2.x, c2.y}, rv[4] = {rv4.x, rv4.y, rv4.z, rv4.w};
        uint32_t v[8];
        for (int gq = 0; gq < 4; gq++) {
            const int bit = 48 * q + 12 * gq, wi = bit / 32, sh = bit % 32;
            const uint32_t c12 = (sh <= 20 ? cw[wi] >> sh : f11::fsr(cw[wi], cw[wi + 1], sh)) & 0xfffu;
            f11::dec4(rv[gq], c12, base4, ep[cursor >> 2], ep[(cursor >> 2) + 1], cursor, v[2 * gq], v[2 * gq + 1]);
        }
        uint16_t *o = out + (size_t)r * k + (size_t)s * 512;
        *reinterpret_cast<uint4 *>(o + lane * 8) = make_uint4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<uint4 *>(o + (32 + lane) * 8) = make_uint4(v[4], v[5], v[6], v[7]);
    }
}

}  // namespace

extern "C" {

int stbl_f11_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, const uint8_t *esc,
                  int round_out, cudaStream_t st) {
    if (n < 1 || n > kMxBatch || !f11::shape_k(rows, k) || ((uintptr_t)esc & 3)) return 0;
    F11Cols b = {};
    int fixed = nc[0], widest = 0;
    for (int j = 0; j < n; j++) {
        if (nc[j] < 0 || nc[j] > kF11Cols || ((uintptr_t)w[j] & 15)) return 0;
        b.w[j] = (const uint8_t *)w[j], b.n[j] = nc[j];
        for (int c = 0; c < nc[j]; c++) {
            if ((uintptr_t)x[j * 8 + c] & 15) return 0;
            b.x[j][c] = x[j * 8 + c], b.y[j][c] = y[j * 8 + c];
        }
        if (nc[j] != fixed) fixed = 0;
        widest = std::max(widest, nc[j]);
    }
    const dim3 grid(GRID(rows, 16), n);
    const size_t smem = 4 * kF11ExcW * 4 + 2048 * (size_t)widest;
#define F11K_LAUNCH(c) \
    case c: launch(k_f11k<c>, grid, 128, smem, st, b, esc, rows, k, round_out); break;
    switch (fixed) {
        F11K_LAUNCH(0) F11K_LAUNCH(1) F11K_LAUNCH(2) F11K_LAUNCH(3) F11K_LAUNCH(4)
        F11K_LAUNCH(5) F11K_LAUNCH(6) F11K_LAUNCH(7) F11K_LAUNCH(8)
    }
#undef F11K_LAUNCH
    return 1;
}

int stbl_gemv_f11(float *y, const void *blk, int rows, int k, const float *x, size_t xs, int round_out, int n, cudaStream_t st) {
    if (n < 1 || n > 8 || !f11::shape_ok(rows, k) || xs % 4 || (((uintptr_t)blk | (uintptr_t)x) & 15)) return 0;
    const uint8_t *d = (const uint8_t *)blk, *esc = d + f11::dense_bytes(rows, k) + (size_t)rows * f11::rec_bytes(k);
    if (!f11::is_w(k)) {
        const void *w[1] = {blk};
        const int nc[1] = {n};
        const float *xp[8];
        float *yp[8];
        for (int c = 0; c < n; c++) xp[c] = x + (size_t)c * xs, yp[c] = y + (size_t)c * rows;
        return stbl_f11_cols(w, nc, xp, yp, 1, rows, k, esc, round_out, st);
    }
    const int threads = rows >= 4096 ? 256 : 64, smem = threads / 32 * (4 * 8 * (kF11T * 2 + 4) + kF11ExcW) * 4;
    const f11::RecW *r = (const f11::RecW *)(d + f11::dense_bytes_w(rows, k));
    switch (n) {
#define F11W(c) case c: launch(k_gemv_f11w<c>, GRID(rows, threads / 8), threads, smem, st, y, d, r, esc, x, xs, rows, k, round_out); break;
        F11W(1) F11W(2) F11W(3) F11W(4) F11W(5) F11W(6) F11W(7) F11W(8)
#undef F11W
    }
    return 1;
}

// The W kernel on a block whose stages' codes are lane-interleaved 4-byte words (IL above; the probe converts a block); k % 512 == 0.
int stbl_gemv_f11w_il(float *y, const void *blk, int rows, int k, const float *x, size_t xs, int round_out, int n, cudaStream_t st) {
    if (n < 1 || n > 8 || !f11::shape_w(rows, k) || xs % 4 || (((uintptr_t)blk | (uintptr_t)x) & 15)) return 0;
    const uint8_t *d = (const uint8_t *)blk, *esc = d + f11::dense_bytes_w(rows, k) + (size_t)rows * f11::kRecW;
    const int threads = rows >= 4096 ? 256 : 64, smem = threads / 32 * (4 * 8 * (kF11T * 2 + 4) + kF11ExcW) * 4;
    const f11::RecW *r = (const f11::RecW *)(d + f11::dense_bytes_w(rows, k));
    switch (n) {
#define F11WI(c) case c: launch(k_gemv_f11w<c, true>, GRID(rows, threads / 8), threads, smem, st, y, d, r, esc, x, xs, rows, k, round_out); break;
        F11WI(1) F11WI(2) F11WI(3) F11WI(4) F11WI(5) F11WI(6) F11WI(7) F11WI(8)
#undef F11WI
    }
    return 1;
}

int stbl_f11_decode(uint16_t *out, const void *blk, int rows, int k, const uint8_t *esc, cudaStream_t st) {
    if (!f11::shape_ok(rows, k) || ((uintptr_t)blk & 15) || ((uintptr_t)out & 15)) return 0;
    const uint8_t *d = (const uint8_t *)blk;
    if (!esc) esc = d + f11::dense_bytes(rows, k) + (size_t)rows * f11::rec_bytes(k);
    if (f11::is_w(k))
        launch(k_f11_dec_w, GRID(rows * 32, 256), 256, 0, st, out, d, (const f11::RecW *)(d + f11::dense_bytes_w(rows, k)), esc, rows, k);
    else
        launch(k_f11_dec_k, GRID(rows * 8, 256), 256, 0, st, out, d, esc, rows, k);
    return 1;
}

int stbl_f11_decode_k(uint16_t *out, const void *blk, int rows, int k, const uint8_t *esc, cudaStream_t st) {
    if (!f11::shape_k(rows, k) || !esc || (((uintptr_t)blk | (uintptr_t)out) & 15) || ((uintptr_t)esc & 3)) return 0;
    launch(k_f11_dec_k, GRID(rows * 8, 256), 256, 0, st, out, (const uint8_t *)blk, esc, rows, k);
    return 1;
}

}  // extern "C"
