// STBL_PF_PARTS 4 (core/pf_fast.cu, with i; default off): the indexer's scores (ops/pf_tc.cu k_pf_index_tc) on block-scaled FP4 MMAs, the
// queries and keys as E2M1 codes and UE8M0 bytes instead of FP32 values.
//
// The indexer's queries and keys are quantized by the model's rule (ops/act_quant.cu k_act_quant_fp4, blocks of 32, E8M0 scales), so a block's
// 32 values are E2M1 values times one power of two and k_f4_enc recovers codes and a scale byte exactly. A product of two of them is a
// multiple of 1/4 (at most 36) times the two scales, so a head's dot product of 4 blocks is a sum of 128 such terms: exact in FP32, whatever
// the order of the additions, while the largest and the smallest of its 4 blocks' scale products are at most 2^9 apart; then every bit of the
// score is k_pf_index_tc's. Past that the additions round, in the order the MMA takes. The rest is as there: each head's dot rounded to BF16,
// its ReLU times the head's weight rounded to BF16, added over the heads in order, the sum rounded to BF16.
//
// k_f4_score: a CTA tile of 128 query rows (128 / heads queries, all their heads) x 128 keys, K 128 in two MMAs
// (m16n8k64 kind::mxf4 block_scale, scale_vec::2X). Its rows come once into shared memory by cp.async (64 bytes of codes a row, padded to 80:
// the 8 rows ldmatrix reads at one 16-byte column fall on 8 distinct bank groups), a warp takes 64 query rows x 32 keys, and the dots go
// through the warp's buffer [key][query row] in BF16, a lane then summing one key's heads. Reads per product: 128 x 64 + 128 x 64 bytes
// for 128 x 128 dots, where k_pf_index_tc reads 32 KiB of FP32 for 32 x 64.
// A compile unit with arch-specific instructions (arch_a.mk), linked after everything else; the decode path never calls its kernels.
#include "ops/common.cuh"

#include <stdio.h>
#include <string.h>

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define F4_HW 1
#else
#define F4_HW 0
#endif

__device__ int f4_hw = F4_HW;

namespace {
namespace f4 {

constexpr int kD = 128, kT = 128, kRow = kD / 2, kPitch = kRow + 16, kSc = kD / 32;  // dims, a tile's rows and keys, a row's code bytes, its room
constexpr int kBufP = 144, kBuf = 32 * kBufP;  // a warp's dots: a key's 64 BF16 values, padded (the 4 lanes of a quad store to distinct banks)
constexpr int kOffS = 8 * kBuf, kSmem = kOffS + 2 * kT * 4 + kT * 4;  // the codes (queries, keys), later the 8 buffers; the scale words; the weights
static_assert(2 * kT * kPitch <= kOffS && kSc == 4, "the tile's codes fit the buffers' room");

// x [nblocks][32] into E2M1 codes (4 bits a value, the first lowest) and a UE8M0 byte a block: 4 threads a block, 8 values each.
__global__ void k_f4_enc(const float *x, uint32_t *codes, uint8_t *scales, int nblocks) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, b = i >> 2;
    float v[8], m = 0.f;
    for (int j = 0; j < 8; j++) v[j] = b < nblocks ? x[(size_t)i * 8 + j] : 0.f, m = fmaxf(m, fabsf(v[j]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    if (b >= nblocks) return;
    // the block's largest magnitude is 3, 4 or 6 times its scale: 4 or 6 times 2^e with e its exponent less 2
    const int e = m > 0.f ? max((int)((__float_as_uint(m) >> 23) & 0xffu) - 127 - 2, -127) : 0;
    const float inv = __uint_as_float((uint32_t)(127 - e) << 23);
    uint32_t c = 0;
    for (int j = 0; j < 8; j++) {
        const float a = __fmul_rn(fabsf(v[j]), inv);  // 0, 1/2, 1, 3/2, 2, 3, 4 or 6
        const uint32_t k = a < 2.f ? (uint32_t)(int)(2.f * a) : a < 4.f ? 2u + (uint32_t)(int)a : 4u + (uint32_t)(int)(0.5f * a);
        c |= (k | (__float_as_uint(v[j]) >> 28 & 8u)) << (4 * j);
    }
    codes[i] = c;
    if ((i & 3) == 0) scales[b] = (uint8_t)(e + 127);
}

__device__ __forceinline__ void cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
#else
    *(uint4 *)dst = *(const uint4 *)src;
#endif
}
__device__ __forceinline__ void cp_all() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}

#if defined(ES_EMU) && !defined(__CUDA_ARCH__)
// The CPU emulation: ldmatrix.m8n8.x4.b16 and the m16n8k64 MMA from the PTX ISA's fragment layouts, the MMA as the exact sum (double)
// of the 64 scaled products plus C, rounded to FP32 once (whether the hardware rounds so only the GPU says).
inline const uint8_t *g_rows[32][32];
inline void emu_ldsm(uint32_t (&r)[4], const void *p) {
    const int w = threadIdx.x / 32, lane = emu_lane();
    g_rows[w][lane] = (const uint8_t *)p;
    emu_warp_phase();
    for (int j = 0; j < 4; j++) {
        const uint8_t *row = g_rows[w][8 * j + lane / 4];
        if ((uintptr_t)row & 15) emu_die("ldmatrix: a row address not 16-byte aligned");
        memcpy(&r[j], row + 4 * (lane % 4), 4);
    }
    emu_warp_phase();
}
inline double emu_e2(uint32_t c) {
    static const double t[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return c & 8 ? -t[c & 7] : t[c & 7];
}
inline double emu_ue8(uint32_t b) { return (b & 0xffu) == 0xffu ? NAN : ldexp(1.0, (int)(b & 0xffu) - 127); }
inline void emu_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    EmuWarp &w = emu_warp();
    const int lane = emu_lane(), g = lane / 4, t = lane % 4;
    memcpy(w.a[lane], a, 16), w.b[lane][0] = b0, w.b[lane][1] = b1, w.u[lane] = (sa & 0xffffu) | sb << 16;
    emu_warp_phase();
    for (int i = 0; i < 4; i++) {
        const int hi = i >> 1, col = 2 * t + (i & 1);
        double s = 0;
        for (int k = 0; k < 64; k++) {
            const int lt = k % 32 / 8, h = k / 32, sh = 4 * (k % 8);
            const double sc = emu_ue8(w.u[4 * g + hi] >> (8 * h)) * emu_ue8(w.u[4 * col] >> (16 + 8 * h));
            s += emu_e2(w.a[4 * g + lt][2 * h + hi] >> sh & 15u) * emu_e2(w.b[4 * col + lt][h] >> sh & 15u) * sc;
        }
        c[i] = (float)(s + (double)c[i]);
    }
    emu_warp_phase();
}
#endif

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void *p) {
#if F4_HW
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    emu_ldsm(r, p);
#else
    (void)p, r[0] = r[1] = r[2] = r[3] = 0;
#endif
}
// D += A B, 64 values a row (A) and a column (B), each half of 32 with its own scale: bytes 2 half and 2 half + 1 of sa (lanes 0 and 1 of a
// quad: A's rows g and g + 8) and of sb (lane 0 of a quad: B's column g).
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb, int half) {
#if F4_HW
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%12, %13}, {%11}, {%12, %13};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "h"((uint16_t)(2 * half)),
                   "h"((uint16_t)0));
#elif defined(ES_EMU) && !defined(__CUDA_ARCH__)
    emu_mma(c, a, b0, b1, sa >> (16 * half), sb >> (16 * half));
#else
    (void)c, (void)a, (void)b0, (void)b1, (void)sa, (void)sb, (void)half;  // (a build without the instruction: the entry refuses, hw_ok)
#endif
}

// A lane's key against the warp's QW queries (64 / QW heads each): each query's heads added in order, the queries' chains side by side (neither
// waits for the other's additions). d16: the key's 64 dots in BF16, w: the 64 rows' weights.
template <int QW>
__device__ __forceinline__ void reduce(float *score, size_t lds, const uint8_t *d16, const float *w, const int *n, int nq, int z0, int key) {
    constexpr int HD = 64 / QW;
    float s[QW];
#pragma unroll
    for (int j = 0; j < QW; j++) s[j] = 0.f;
#pragma unroll 2
    for (int h = 0; h < HD; h += 8) {
        uint32_t d[QW][4];
        float f[QW][8];
#pragma unroll
        for (int j = 0; j < QW; j++) {
            const uint4 x = *(const uint4 *)(d16 + (j * HD + h) * 2);
            const float4 a = *(const float4 *)(w + j * HD + h), b = *(const float4 *)(w + j * HD + h + 4);
            d[j][0] = x.x, d[j][1] = x.y, d[j][2] = x.z, d[j][3] = x.w;
            f[j][0] = a.x, f[j][1] = a.y, f[j][2] = a.z, f[j][3] = a.w, f[j][4] = b.x, f[j][5] = b.y, f[j][6] = b.z, f[j][7] = b.w;
        }
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int j = 0; j < QW; j++) {
                const float v = __uint_as_float(i & 1 ? d[j][i >> 1] & 0xffff0000u : d[j][i >> 1] << 16);
                s[j] += bf16r(fmaxf(v, 0.f) * f[j][i]);
            }
    }
#pragma unroll
    for (int j = 0; j < QW; j++)
        if (z0 + j < nq && key < n[z0 + j]) score[(size_t)(z0 + j) * lds + key] = bf16r(s[j]);
}

// grid (keys / 128 rounded up, query rows / 128 rounded up), 256 threads. qc / qs: the queries' codes [nq * heads][64 bytes] and scale words
// [nq * heads]; kc / ks: the keys' [max_n]; w [nq][heads]; query z scores keys 0 .. n[z] - 1 into score [z][lds].
__global__ void __launch_bounds__(256, 2)
    k_f4_score(float *score, size_t lds, const uint8_t *qc, const uint32_t *qs, const uint8_t *kc, const uint32_t *ks, const float *w, const int *n, int max_n,
               int heads, int nq) {
    __shared__ __align__(16) uint8_t sm[kSmem];
    pdl_wait();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int q0 = blockIdx.y * kT, k0 = blockIdx.x * kT, qrows = nq * heads, qw = 64 / heads;  // the tile's first row and key, a warp's queries
    uint8_t *Q = sm, *C = sm + kT * kPitch;
    uint32_t *SQ = (uint32_t *)(sm + kOffS), *SC = SQ + kT;
    float *W = (float *)(SC + kT);
    for (int i = tid; i < 2 * kT * 4; i += 256) {  // 4 pieces a row; rows past the end: zeros
        const int r = i >> 2, p = (i & 3) * 16, at = r < kT ? q0 + r : k0 + r - kT;
        uint8_t *d = sm + r * kPitch + p;
        if (at < (r < kT ? qrows : max_n)) cp16(d, (r < kT ? qc : kc) + (size_t)at * kRow + p);
        else *(uint4 *)d = uint4{0, 0, 0, 0};
    }
    {
        const int r = tid & (kT - 1);
        if (tid < kT) {
            const bool in = q0 + r < qrows;
            SQ[r] = in ? qs[q0 + r] : 0u, W[r] = in ? w[q0 + r] : 0.f;
        } else SC[r] = k0 + r < max_n ? ks[k0 + r] : 0u;
    }
    cp_all();
    __syncthreads();
    const int wq = (warp & 1) * 64, wk = (warp >> 1) * 32, r8 = (lane & 7), ha = lane >> 4, hb = (lane >> 3) & 1;
    uint32_t sa[4], sb[4];
#pragma unroll
    for (int i = 0; i < 4; i++) sa[i] = SQ[wq + 16 * i + g + 8 * (t & 1)], sb[i] = SC[wk + 8 * i + g];
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 64; i++) acc[i >> 4][i >> 2 & 3][i & 3] = 0.f;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        uint32_t A[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; mt++) ldsm4(A[mt], Q + (wq + 16 * mt + r8 + 8 * hb) * kPitch + (2 * h + ha) * 16);
#pragma unroll
        for (int np = 0; np < 2; np++) {
            uint32_t B[4];
            ldsm4(B, C + (wk + 16 * np + r8 + 8 * ha) * kPitch + (2 * h + hb) * 16);
#pragma unroll
            for (int e = 0; e < 2; e++)
#pragma unroll
                for (int mt = 0; mt < 4; mt++) mma(acc[mt][2 * np + e], A[mt], B[2 * e], B[2 * e + 1], sa[mt], sb[2 * np + e], h);
        }
    }
    __syncthreads();  // every warp has read the codes: the buffers take their room
    uint8_t *buf = sm + warp * kBuf;
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++)
                *(__nv_bfloat16 *)(buf + (8 * nt + 2 * t + (i & 1)) * kBufP + (16 * mt + g + 8 * (i >> 1)) * 2) = __float2bfloat16_rn(acc[mt][nt][i]);
    __syncwarp();
    const int key = k0 + wk + lane;
    const int z0 = (q0 + wq) / heads;
    if (qw == 2) reduce<2>(score, lds, buf + lane * kBufP, W + wq, n, nq, z0, key);
    else reduce<1>(score, lds, buf + lane * kBufP, W + wq, n, nq, z0, key);
}

bool hw_ok() {
    static const bool ok = [] {
#if defined(ES_EMU)
        return true;
#else
        int v = 0;
        if (cudaMemcpyFromSymbol(&v, f4_hw, sizeof v) != cudaSuccess) cudaGetLastError(), v = 0;
        return v != 0;
#endif
    }();
    return ok;
}

}  // namespace f4
}  // namespace

extern "C" {

// Whether stbl_pf_index_score_f4 takes the indexer's shape on this build and device.
int stbl_pf_index_f4_ok(int heads, int d) { return (heads == 32 || heads == 64) && d == f4::kD && f4::hw_ok(); }

// x [rows][128] (k_act_quant_fp4's values, blocks of 32, E8M0 scales) into codes [rows][64 bytes] and scales [rows][4] (4-byte aligned).
void stbl_pf_f4_enc(const float *x, void *codes, void *scales, int rows, cudaStream_t st) {
    const int nb = rows * f4::kSc;
    launch(f4::k_f4_enc, GRID(nb, 64), 256, 0, st, x, (uint32_t *)codes, (uint8_t *)scales, nb);
}

// stbl_pf_index_score_tc's scores from stbl_pf_f4_enc's codes: qc / qs of q's nq * heads rows, kc / ks of the first max_n keys. The caller
// has checked the shape (stbl_pf_index_f4_ok).
void stbl_pf_index_score_f4(float *score, size_t lds, const void *qc, const void *qs, const void *kc, const void *ks, const float *w, const int *n, int max_n,
                            int heads, int nq, cudaStream_t st) {
    if (max_n > 0 && nq > 0)
        launch(f4::k_f4_score, dim3(GRID(max_n, f4::kT), GRID(nq * heads, f4::kT)), 256, 0, st, score, lds, (const uint8_t *)qc, (const uint32_t *)qs,
               (const uint8_t *)kc, (const uint32_t *)ks, w, n, max_n, heads, nq);
}

}  // extern "C"
