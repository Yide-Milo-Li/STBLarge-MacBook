// DeepSeek-V4.1 prefill attention that ends in h's codes (STBL_PF_PARTS L, models/deepseek_v41/prefill_dense.cu ds_attn2), beside kernels_pfattn3.cu,
// which stays as it is: that file's kernel with its flags Q and G on BF16 rows (12, what STBL_PF_PARTS A takes), copied, and two changes; every
// output bit the same.
//  - The end writes h's codes (kernels_pfattn2.cu k_ka_rqr's: the inverse RoPE, the FP8 quantization, the codes and scale bytes of blocks of 32)
//    instead of the output. A thread's 64 outputs are 8 of the 32 values of 8 blocks and both dims of each RoPE pair, so the RoPE takes no
//    shuffle and a block's maximum two (lanes t; the maximum of the same 32 values, whatever the order); v / s with s a power of two in
//    [2^-22, 2^120] as v * (1 / s), the same rounding of the same number. The codes go through shared memory (over q's room) and out 16 bytes at a
//    time.
//  - The fragments of PV's second half are read into registers, the stage released, and its products run between the next step's QK products
//    (the last step's at once): each accumulator takes the same products in the same order.
// A compile unit of its own.
#include "ops/common.cuh"

namespace {
namespace kc {

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

constexpr int kD = 512, kSH = 32, kSMax = 640, kSRing = 3, kLdq = kD + 8, kLdp = 32 + 8;

struct Args {
    size_t qd;            // heads * 512
    const uint16_t *q16;  // [nq][heads][512]
    const float *cs;      // [nq][rope]
    int rope;
    const __nv_bfloat16 *win, *kv2, *kvs;  // BF16 rows: window ring, compressed rows, this pass's rows
    const int *picks;
    int w, first, z0, ktop, ratio, pstride;
    const float *sink;
    float scale;
    int hblocks, items;  // items = hblocks * nq: item i is head block i % hblocks of query i / hblocks
    uint8_t *xc, *xs;    // the codes [nq][qd] and scale bytes [nq][qd / 32]
};
struct Qi {
    int z, hb, pos, nwin, npick, n, steps;
};
__device__ __forceinline__ Qi qinfo(const Args &a, int item) {
    Qi q;
    q.hb = item % a.hblocks, q.z = item / a.hblocks;
    q.pos = a.first + a.z0 + q.z;
    q.nwin = min(a.w, q.pos + 1);
    q.npick = a.ratio ? min(a.ktop, (q.pos + 1) / a.ratio) : 0;
    q.n = q.nwin + q.npick, q.steps = (q.n + 31) / 32;
    return q;
}
// a row as (type << 30) | index: 0 none, 1 window ring slot, 2 pass row, 3 compressed row (SRows::slot / row's choice)
__device__ __forceinline__ uint32_t slot_desc(const Args &a, int pos, int s) {
    const int p = pos - (pos - s) % a.w;
    return p >= a.first ? (2u << 30) | (uint32_t)(p - a.first) : (1u << 30) | (uint32_t)s;
}
__device__ __forceinline__ uint32_t row_desc(const Args &a, const Qi &q, int t, int r) {
    if (t < q.nwin) return slot_desc(a, q.pos, t);
    return r < 0 ? 0u : r < a.w ? slot_desc(a, q.pos, r) : (3u << 30) | (uint32_t)(r - a.w);
}
// the picks a thread needs for rows tid, tid + 256, tid + 512 (loads in flight until desc_write uses them)
__device__ __forceinline__ void picks_load(const Args &a, const Qi &q, int (&pk)[3]) {
    const int *p = a.picks + (size_t)(a.z0 + q.z) * a.pstride;
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int t = threadIdx.x + 256 * k;
        pk[k] = t >= q.nwin && t < q.n ? p[t - q.nwin] : -1;
    }
}
__device__ __forceinline__ void desc_write(uint32_t *rd, const Args &a, const Qi &q, const int (&pk)[3]) {
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int t = threadIdx.x + 256 * k;
        if (t < kSMax) rd[t] = t < q.n ? row_desc(a, q, t, pk[k]) : 0u;
    }
}

__device__ __forceinline__ uint32_t s_pack(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const uint32_t *)&v;
}
__device__ __forceinline__ void s_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Q: four 8 x 8 BF16 tiles (rows from lanes 8i .. 8i + 7 of tile i; thread (g, t) gets row g, columns 2t, 2t + 1 of each)
__device__ __forceinline__ void s_ldsm4(uint32_t (&r)[4], const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
// T: the same, transposed (thread (g, t) gets rows 2t, 2t + 1 of column g)
__device__ __forceinline__ void s_ldsm_t4(uint32_t (&r)[4], const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void s_frag_a(uint32_t (&a)[4], const __nv_bfloat16 *s, int ld, int m0, int k0, int g, int t) {
    const __nv_bfloat16 *p = s + (size_t)(m0 + g) * ld + k0 + 2 * t;
    a[0] = *(const uint32_t *)p;
    a[1] = *(const uint32_t *)(p + 8 * ld);
    a[2] = *(const uint32_t *)(p + 8);
    a[3] = *(const uint32_t *)(p + 8 * ld + 8);
}
__device__ __forceinline__ void s_cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    if (src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
        return;
    }
#endif
    for (int i = 0; i < 4; i++) ((uint32_t *)dst)[i] = src ? ((const uint32_t *)src)[i] : 0u;
}
__device__ __forceinline__ void s_commit() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void s_wait() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}
// the 128 threads of a head half (barrier 1 + half; barrier 0 is __syncthreads)
__device__ __forceinline__ void kc_bar(int id) { asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory"); }

// stage st's 16 rows (rows 16 st ..) into the ring's slot `slot`; an empty row zero-filled
__device__ __forceinline__ void b_stage(__nv_bfloat16 *ring, const uint32_t *rd, int st, int slot, const Args &a) {
    __nv_bfloat16 *dst = ring + (size_t)slot * 16 * kLdq;
    const int sg = threadIdx.x & 63;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int r = (int)(threadIdx.x >> 6) + 4 * k;
        const uint32_t dsc = rd[16 * st + r], ty = dsc >> 30, ix = dsc & 0x3fffffffu;
        const __nv_bfloat16 *src = !ty ? nullptr : (ty == 1 ? a.win : ty == 2 ? a.kvs : a.kv2) + (size_t)ix * kD + sg * 8;
        s_cp16(dst + (size_t)r * kLdq + sg * 8, src);
    }
}
// a query's q (its head block's 32 heads x 512 BF16) into qs, 16-byte cp.async (no commit)
__device__ __forceinline__ void q_copy(__nv_bfloat16 *qs, const Args &a, const Qi &q) {
    const uint16_t *src = a.q16 + (size_t)q.z * a.qd + (size_t)q.hb * kSH * kD;
    for (int i = threadIdx.x; i < kSH * (kD / 8); i += blockDim.x) {
        const int h = i >> 6, sg = i & 63;
        s_cp16(qs + (size_t)h * kLdq + 8 * sg, src + (size_t)h * kD + 8 * sg);
    }
}
// k_ka_attn's k_rope: s_begin16's RoPE on q in shared memory (thread i the pair (head, p) of the last rope dims), the same expressions
__device__ __forceinline__ void q_rope(__nv_bfloat16 *qs, const Args &a, const Qi &q) {
    const float *cs = a.cs + (size_t)q.z * a.rope;
    const int pairs = a.rope / 2;
    for (int i = threadIdx.x; i < kSH * pairs; i += blockDim.x) {
        const int h = i / pairs, p = i % pairs, k = kD - a.rope + 2 * p;
        uint32_t *at = (uint32_t *)(qs + (size_t)h * kLdq + k);
        const uint32_t v = *at;
        const float c = cs[2 * p], s = cs[2 * p + 1], x = bf16_lo(v), y = bf16_hi(v);
        *at = s_pack(bf16r(fmaf(x, c, -__fmul_rn(y, s))), bf16r(fmaf(x, s, __fmul_rn(y, c))));
    }
}
// QK of the warp's 16 x 8 tile: heads hb.. of qs against rows r0 .. r0 + 7 (r0: the row of g = 0), k from 0 to 511 in steps of 16
__device__ __forceinline__ void qk(float (&c)[4], const __nv_bfloat16 *qs, const __nv_bfloat16 *r0, int hb, int lane) {
    const __nv_bfloat16 *pa = qs + (size_t)(hb + (lane & 7) + 8 * ((lane >> 3) & 1)) * kLdq + 8 * (lane >> 4);
    const __nv_bfloat16 *pb = r0 + (size_t)(lane & 7) * kLdq + 8 * (lane >> 3);
#pragma unroll
    for (int kp = 0; kp < kD / 32; kp++) {
        uint32_t b[4], a0[4], a1[4];
        s_ldsm4(b, pb + 32 * kp);  // b0, b1 of k 32 kp, then of 32 kp + 16
        s_ldsm4(a0, pa + 32 * kp);
        s_mma(c, a0, b[0], b[1]);
        s_ldsm4(a1, pa + 32 * kp + 16);
        s_mma(c, a1, b[2], b[3]);
    }
}

// qk with one of the 16 held PV products after each pair of its own (af, b0 / b1 of the products 2 p, 2 p + 1 in b[p])
template <int NJ>
__device__ __forceinline__ void qk_pv(float (&c)[4], const __nv_bfloat16 *qs, const __nv_bfloat16 *r0, int hb, int lane, float (&acc)[NJ][4],
                                      const uint32_t (&af)[4], const uint32_t (&b)[NJ / 2][4]) {
    const __nv_bfloat16 *pa = qs + (size_t)(hb + (lane & 7) + 8 * ((lane >> 3) & 1)) * kLdq + 8 * (lane >> 4);
    const __nv_bfloat16 *pb = r0 + (size_t)(lane & 7) * kLdq + 8 * (lane >> 3);
#pragma unroll
    for (int kp = 0; kp < kD / 32; kp++) {
        uint32_t f[4], a0[4], a1[4];
        s_ldsm4(f, pb + 32 * kp);
        s_ldsm4(a0, pa + 32 * kp);
        s_mma(c, a0, f[0], f[1]);
        if (kp < NJ) s_mma(acc[kp % NJ], af, b[kp % NJ / 2][2 * (kp & 1)], b[kp % NJ / 2][2 * (kp & 1) + 1]);
        s_ldsm4(a1, pa + 32 * kp + 16);
        s_mma(c, a1, f[2], f[3]);
    }
}

// k_ka_rqr's codes of the thread's outputs x[j][e] (heads h0 + g and h0 + g + 8, dims dw + 8 j + 2 t + (e & 1); RoPE not yet undone): the
// codes in place of x, the 8 blocks' scale bytes in sb (block 4 (e >> 1) + j / 4: head h0 + g + 8 (e >> 1), dims dw + 32 (j / 4) ..).
__device__ __forceinline__ void out_codes(uint32_t (&code)[16][4], uint32_t (&sb)[8], float (&x)[16][4], int dw, int t, const float *cs, int rope) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const int dim = dw + 8 * j + 2 * t;
        if (dim < kD - rope) continue;
        const int p = (dim - (kD - rope)) / 2;
        const float c = cs[2 * p], s = -cs[2 * p + 1];
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
            const float a = x[j][e], b = x[j][e + 1];
            x[j][e] = bf16r(fmaf(a, c, -__fmul_rn(b, s)));
            x[j][e + 1] = bf16r(fmaf(a, s, __fmul_rn(b, c)));
        }
    }
    float mx[8];
    auto block_max = [&] {
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const int e = 2 * (k >> 2), j0 = 4 * (k & 3);
            mx[k] = fmaxf(fabsf(x[j0][e]), fabsf(x[j0][e + 1]));
#pragma unroll
            for (int j = 1; j < 4; j++) mx[k] = fmaxf(mx[k], fmaxf(fabsf(x[j0 + j][e]), fabsf(x[j0 + j][e + 1])));
        }
        for (int o = 1; o <= 2; o <<= 1)
#pragma unroll
            for (int k = 0; k < 8; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], o));
    };
    block_max();  // quant8_warp
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int e0 = 2 * (k >> 2), j0 = 4 * (k & 3);
        const float sc = pow2_ceil(fmaxf(mx[k], 1e-4f) * (1.0f / 448.0f)), rs = 1.f / sc;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float &v = x[j0 + (i >> 1)][e0 + (i & 1)];
            v = bf16r(e4m3_round(fminf(fmaxf(__fmul_rn(v, rs), -448.f), 448.f)) * sc);
        }
    }
    block_max();  // mx8_enc (this maximum decides the byte: the first one's scale can differ from it)
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int e0 = 2 * (k >> 2), j0 = 4 * (k & 3);
        const float m = mx[k];
        const bool on = m <= 3.4028235e38f && m > 0.f;
        int e = max((int)((__float_as_uint(m) >> 23) & 0xffu) - 127 - 8, -126);
        if (on && __fmul_rn(m, __uint_as_float((uint32_t)(127 - e) << 23)) > 448.f) e++;
        const float rs = on ? __uint_as_float((uint32_t)(127 - e) << 23) : 0.f;
        sb[k] = !(m <= 3.4028235e38f) ? 255u : on ? (uint32_t)(e + 127) : 127u;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float v = x[j0 + (i >> 1)][e0 + (i & 1)];
            code[j0 + (i >> 1)][e0 + (i & 1)] = on ? (uint32_t)__nv_fp8_e4m3(__fmul_rn(v, rs)).__x : (__float_as_uint(v) >> 24) & 0x80u;
        }
    }
}

// the dynamic shared memory (bytes from its start)
struct Lay {
    size_t qs, ps, rows, rd, red, alpha, sum, ch, total;
};
__host__ __device__ inline Lay lay() {
    Lay L{};
    L.ps = (size_t)kSH * kLdq * 2;
    L.rows = L.ps + (size_t)kSH * kLdp * 2;
    size_t o = L.rows + (size_t)kSRing * 16 * kLdq * 2;
    L.rd = o, o += (size_t)kSMax * 4;
    L.red = o, o += (size_t)kSH * 4 * 4;
    L.alpha = o, o += (size_t)kSH * 4;
    L.sum = o, o += (size_t)kSH * 4;
    L.ch = o, o += (size_t)kSH * 33 * 4;
    L.total = o;
    return L;
}

__global__ void __launch_bounds__(256, 1) k_kc_attn(const Args a) {
    extern __shared__ __align__(16) unsigned char s_sm[];
    constexpr int NJ = 16;  // PV: a warp's 16 x 8 tiles
    pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, grp = warp >> 2, hb = grp * 16, rw = (warp & 3) * 8;
    const int dwb = (warp & 3) * 128;  // PV: the warp's first dim
    const Lay L = lay();
    __nv_bfloat16 *qs = (__nv_bfloat16 *)(s_sm + L.qs);    // q [32][kLdq]
    __nv_bfloat16 *ps = (__nv_bfloat16 *)(s_sm + L.ps);    // the step's exps [32][kLdp]
    __nv_bfloat16 *rows = (__nv_bfloat16 *)(s_sm + L.rows);  // the rows' ring
    uint32_t *rd = (uint32_t *)(s_sm + L.rd);             // the rows' descriptors
    float *red = (float *)(s_sm + L.red), *alpha = (float *)(s_sm + L.alpha), *sum = (float *)(s_sm + L.sum), *ch = (float *)(s_sm + L.ch);
    const int item = (int)(blockIdx.y * gridDim.x + blockIdx.x);
    if (item >= a.items) return;
    const Qi cur = qinfo(a, item);
    // stage gs into slot gs % 3, then one commit (empty past the query's stages)
    auto issue = [&](int gs) {
        if (gs < 2 * cur.steps) b_stage(rows, rd, gs, gs % kSRing, a);
        s_commit();
    };
    {  // the query's start (k_ka_attn's K, the picks read into registers)
        int pk[3];
        picks_load(a, cur, pk);
        q_copy(qs, a, cur);
        s_commit();
        desc_write(rd, a, cur, pk);
        __syncthreads();
        issue(0);
        issue(1);
        issue(2);
        s_wait<3>();  // q in (the three stages may be in flight)
        __syncthreads();
        q_rope(qs, a, cur);
        __syncthreads();
    }
    float mr0 = -1e30f, mr1 = -1e30f, l[4] = {};
    float acc[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[j][e] = 0.f;
    uint32_t va[4], vb[NJ / 2][4];  // the last step's second half of PV
    for (int s = 0; s < cur.steps; s++) {
        s_wait<1>();  // stages 2 s, 2 s + 1 in
        __syncthreads();
        const int sl0 = 2 * s % kSRing, sl1 = (2 * s + 1) % kSRing;
        float c[4] = {};
        const __nv_bfloat16 *qr = rows + ((size_t)((rw >> 4) ? sl1 : sl0) * 16 + (rw & 15)) * kLdq;
        if (s > 0) qk_pv<NJ>(c, qs, qr, hb, lane, acc, va, vb);
        else qk(c, qs, qr, hb, lane);
        float x0 = -1e30f, x1 = -1e30f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int col = s * 32 + rw + 2 * t + (e & 1);
            c[e] = col < cur.n && rd[col] != 0u ? c[e] * a.scale : -INFINITY;
            if (e < 2) x0 = fmaxf(x0, c[e]);
            else x1 = fmaxf(x1, c[e]);
        }
        for (int o = 1; o <= 2; o <<= 1) x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, o)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, o));
        if (t == 0) red[(hb + g) * 4 + (warp & 3)] = x0, red[(hb + g + 8) * 4 + (warp & 3)] = x1;
        const bool last = s == cur.steps - 1;
        kc_bar(1 + grp);
        float n0 = mr0, n1 = mr1;
        for (int j = 0; j < 4; j++) n0 = fmaxf(n0, red[(hb + g) * 4 + j]), n1 = fmaxf(n1, red[(hb + g + 8) * 4 + j]);
        const float a0 = expf(mr0 - n0), a1 = expf(mr1 - n1);
        mr0 = n0, mr1 = n1;
        if ((warp & 3) == 0 && t == 0) alpha[hb + g] = a0, alpha[hb + g + 8] = a1;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float ex = expf(c[e] - (e < 2 ? n0 : n1));
            l[e] = l[e] * (e < 2 ? a0 : a1) + ex;
            ps[(size_t)(hb + g + 8 * (e >> 1)) * kLdp + rw + 2 * t + (e & 1)] = __float2bfloat16_rn(ex);
        }
        kc_bar(1 + grp);
        const float s0 = alpha[hb + g], s1 = alpha[hb + g + 8];
#pragma unroll
        for (int j = 0; j < NJ; j++) acc[j][0] *= s0, acc[j][1] *= s0, acc[j][2] *= s1, acc[j][3] *= s1;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const __nv_bfloat16 *vs = rows + (size_t)(kk ? sl1 : sl0) * 16 * kLdq;
            uint32_t af[4], b[NJ / 2][4];  // (b[j / 2]: b0, b1 of the tiles j, then j + 1)
            s_frag_a(kk ? va : af, ps, kLdp, hb, kk, g, t);
#pragma unroll
            for (int j = 0; j < NJ; j += 2) {
                uint32_t (&bj)[4] = kk ? vb[j / 2] : b[j / 2];
                s_ldsm_t4(bj, vs + (size_t)(((lane >> 3) & 1) * 8 + (lane & 7)) * kLdq + dwb + 8 * (j + (lane >> 4)));
                if (kk) continue;
                s_mma(acc[j], af, bj[0], bj[1]);
                s_mma(acc[j + 1], af, bj[2], bj[3]);
            }
            if (kk == 0) {  // stage 2 s's slot free once every warp is past QK and the first half of PV
                __syncthreads();
                issue(2 * s + 3);
            }
        }
        __syncthreads();  // the stages, ps, alpha and red read: the next step's copies go over the stages
        issue(2 * s + 4);
        if (last)
#pragma unroll
            for (int j = 0; j < NJ; j++) s_mma(acc[j], va, vb[j / 2][2 * (j & 1)], vb[j / 2][2 * (j & 1) + 1]);
    }
    s_wait<0>();
#pragma unroll
    for (int e = 0; e < 4; e++) ch[(hb + g + 8 * (e >> 1)) * 33 + rw + 2 * t + (e & 1)] = l[e];
    if ((warp & 3) == 0 && t == 0) red[hb + g] = mr0, red[hb + g + 8] = mr1;
    __syncthreads();
    const int h0 = cur.hb * kSH;
    if (threadIdx.x < kSH) {
        const int h = threadIdx.x;
        float v = 0.f;
        for (int i = 0; i < 32; i++) v += ch[h * 33 + i];
        sum[h] = v + expf(a.sink[h0 + h] - red[h]);
    }
    __syncthreads();
    {
        float x[16][4];
        uint32_t code[16][4], sb[8];
#pragma unroll
        for (int j = 0; j < 16; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) x[j][e] = bf16r(acc[j][e] / sum[hb + g + 8 * (e >> 1)]);
        out_codes(code, sb, x, dwb, t, a.cs + (size_t)cur.z * a.rope, a.rope);
        const size_t row = (size_t)cur.z * a.qd + (size_t)h0 * kD;
        constexpr int LR = kD + 16;   // a head's codes, then its 16 scale bytes
        uint8_t *cb = (uint8_t *)qs;  // (q's last reads are before the step's barriers)
#pragma unroll
        for (int j = 0; j < 16; j++)
#pragma unroll
            for (int e = 0; e < 4; e += 2)
                *(uint16_t *)(cb + (size_t)(hb + g + 8 * (e >> 1)) * LR + dwb + 8 * j + 2 * t) = (uint16_t)(code[j][e] | (code[j][e + 1] << 8));
        if (t == 0)
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const int h = hb + g + 8 * (k >> 2), at = dwb / 32 + (k & 3);
                cb[(size_t)h * LR + kD + at] = (uint8_t)sb[k];
            }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; k++) {  // 32 heads x 32 pieces
            const int i = threadIdx.x + 256 * k;
            *(uint4 *)(a.xc + row + 16 * i) = *(const uint4 *)(cb + (size_t)(i >> 5) * LR + 16 * (i & 31));
        }
        if (threadIdx.x < kSH) *(uint4 *)(a.xs + row / 32 + 16 * threadIdx.x) = *(const uint4 *)(cb + (size_t)threadIdx.x * LR + kD);
    }
}

}  // namespace kc
}  // namespace

extern "C" {

// stbl_pf_rq_codes16's codes and scale bytes (the same cs and rope) of kernels_pfattn3.cu stbl_pf_attn3's BF16 output (flags 12, its arguments) into
// xc [nq][heads * d] and xs [nq][heads * d / 32], row z for query z0 + z. 0 (nothing queued): a shape it does not take, or no grant of its shared
// memory. nq 0: whether it takes them (and the grant made).
int stbl_pf_attn4(uint8_t *xc, uint8_t *xs, const void *q16, const float *cs, int rope, const void *win, int w, const void *kv2, const void *kvs,
                  const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max, const float *sink, int heads, int d,
                  float scale, cudaStream_t st) {
    using namespace kc;
    if (heads % kSH || heads <= 0 || d != kD || n_idx_max <= 0 || n_idx_max > kSMax || rope < 0 || rope > d || rope % 2 || w <= 0 || ((uintptr_t)q16 & 15))
        return 0;
    if (!xc || !xs || ((uintptr_t)xc & 15) || ((uintptr_t)xs & 15)) return 0;
    const Args a{(size_t)heads * d, (const uint16_t *)q16, cs, rope, (const __nv_bfloat16 *)win, (const __nv_bfloat16 *)kv2, (const __nv_bfloat16 *)kvs,
                 picks, w, first, z0, ktop, ratio, pstride, sink, scale, heads / kSH, heads / kSH * (nq > 0 ? nq : 0), xc, xs};
    const size_t smem = lay().total;
    static bool granted = false;
    if (!granted) {
        if (cudaFuncSetAttribute(k_kc_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        granted = true;
    }
    if (nq > 0) k_kc_attn<<<dim3((unsigned)a.hblocks, (unsigned)nq), 256, smem, st>>>(a);
    return 1;
}

}  // extern "C"
