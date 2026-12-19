// Probe kernels of the Phase 0 benchmark: gemv_bf16_k and gemv_f11_k of phase0_kernels.metal
// with the size of a threadgroup as a compile-time parameter. `--only gemv_probe` compiles this
// file once per size and times the results beside the originals.
//
// STBL_PROBE_SG is the number of SIMD-groups in a threadgroup (32 threads each): 1, 2, 4 or 8.
// With 4 the kernels do what the originals do. A row is still computed by the same eight threads
// in the same order at every size, so every size must return the originals' output bit for bit;
// the probe checks that before it times anything.
//
// Nothing outside the probe uses this file. The dispatcher's kernels are in
// stbl/metal/compute/kernels.metal and are not measured here.

#include <metal_stdlib>
using namespace metal;

#ifndef STBL_PROBE_SG
#define STBL_PROBE_SG 4
#endif

#define PROBE_SIMD_GROUPS uint(STBL_PROBE_SG)
#define PROBE_THREADS (32u * uint(STBL_PROBE_SG))
// One segment of x: 512 values, staged as 128 float4 whatever the threadgroup's size.
#define PROBE_TILE 128u
// Exception staging of one SIMD-group, in 32-bit words (1 KiB), as in gemv_f11_k.
#define PROBE_EXC_WORDS 256u

struct GemvParams {
    uint rows;
    uint k;
    uint batch_stride_elems;
    uint y_stride;
    uint x_stride;
    uint base_idx;
};

struct F11GemvParams {
    uint rows;
    uint k;
    uint expert_bytes;
    uint y_stride;
    uint x_stride;
    uint base_idx;
};

kernel void probe_gemv_bf16_k(device const ushort* w [[buffer(0)]],
                              device const float* x [[buffer(1)]],
                              device float* y [[buffer(2)]],
                              constant GemvParams& p [[buffer(3)]],
                              uint2 tid_in_tg [[thread_position_in_threadgroup]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint sg_id [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint e_local = tgid.y;
    const uint e = p.base_idx + e_local;
    const uint rows = p.rows;
    const uint k = p.k;
    const uint segs = k >> 9;

    const uint rb = (tgid.x * PROBE_SIMD_GROUPS + sg_id) * 4u;
    const uint r = min(rb, rows - 4u) + (lane >> 3);
    const uint j = lane & 7u;

    device const ushort* w_e = w + ulong(e) * ulong(p.batch_stride_elems);
    device const ushort* row_w = w_e + ulong(r) * ulong(k);
    device const float4* x_vec = (device const float4*)(x + ulong(e_local) * ulong(p.x_stride));

    threadgroup float4 tile[PROBE_TILE];
    float4 acc = float4(0.0f);

    for (uint s = 0u; s < segs; ++s) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A threadgroup of fewer than 128 threads has each thread stage several entries; one of
        // more leaves the staging to its first 128.
        for (uint i = tid_in_tg.x; i < PROBE_TILE; i += PROBE_THREADS) {
            tile[i] = x_vec[PROBE_TILE * s + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const ushort* seg_w = row_w + (s << 9) + (j << 2);
        for (uint bb = 0u; bb < 16u; ++bb) {
            const ushort4 w4 = *(device const ushort4*)(seg_w + (bb << 5));
            const float4 a = tile[(bb << 3) + j];
            const float4 wf = float4(
                as_type<float>(uint(w4.x) << 16),
                as_type<float>(uint(w4.y) << 16),
                as_type<float>(uint(w4.z) << 16),
                as_type<float>(uint(w4.w) << 16)
            );
            acc = fma(a, wf, acc);
        }
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    const float out = (acc.x + acc.z) + (acc.y + acc.w);
    if (j == 0u && rb < rows) {
        y[ulong(e_local) * ulong(p.y_stride) + r] = out;
    }
}

inline uint probe_f11_c12(thread const uint (&cw)[6], uint bit) {
    const uint wi = bit >> 5;
    const uint sh = bit & 31u;
    if (sh <= 20u) {
        return (cw[wi] >> sh) & 0xfffu;
    }
    return ((cw[wi] >> sh) | (cw[wi + 1u] << (32u - sh))) & 0xfffu;
}

kernel void probe_gemv_f11_k(device const uchar* w [[buffer(0)]],
                             device const uchar* esc [[buffer(1)]],
                             device const float* x [[buffer(2)]],
                             device float* y [[buffer(3)]],
                             constant F11GemvParams& p [[buffer(4)]],
                             uint2 tid_in_tg [[thread_position_in_threadgroup]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint sg_id [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint e_local = tgid.y;
    const uint e = p.base_idx + e_local;
    const uint rows = p.rows;
    const uint k = p.k;
    const uint segs = k >> 9;
    const ulong rowb = ulong(segs) * 704ul;

    const uint rb = (tgid.x * PROBE_SIMD_GROUPS + sg_id) * 4u;
    const uint r = min(rb, rows - 4u) + (lane >> 3);
    const uint j = lane & 7u;

    device const uchar* w_e = w + ulong(e) * ulong(p.expert_bytes);
    device const uchar* row_ptr = w_e + ulong(r) * rowb;
    const uint4 rec = *(device const uint4*)(w_e + ulong(rows) * rowb + ulong(r) * 16ul);

    const uint base = rec.y & 255u;
    uint cursor = rec.x;
    for (uint i = 0u; i < j; ++i) {
        cursor += (i < 3u ? (rec.y >> (8u * (i + 1u))) : (rec.z >> (8u * (i - 3u)))) & 255u;
    }

    const uint s0 = simd_broadcast(rec.x, 0);
    const uint s1 = simd_broadcast(rec.x + (rec.w & 0xffffu), 24);
    const uint s0a = s0 & ~3u;
    const uint words = ((s1 - s0a) >> 2) + 2u;
    const bool use_tg = (words <= PROBE_EXC_WORDS);

    threadgroup uint se_all[PROBE_SIMD_GROUPS * PROBE_EXC_WORDS];
    threadgroup float4 tile[PROBE_TILE];
    threadgroup uint* se = se_all + sg_id * PROBE_EXC_WORDS;
    threadgroup const uchar* se_bytes = (threadgroup const uchar*)se;

    if (use_tg) {
        device const uint* esc_u32 = (device const uint*)(esc + s0a);
        for (uint i = lane; i < words; i += 32u) {
            se[i] = esc_u32[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float4* x_vec = (device const float4*)(x + ulong(e_local) * ulong(p.x_stride));
    float4 acc = float4(0.0f);

    for (uint s = 0u; s < segs; ++s) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid_in_tg.x; i < PROBE_TILE; i += PROBE_THREADS) {
            tile[i] = x_vec[PROBE_TILE * s + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const uchar* seg_p = row_ptr + ulong(s) * 704ul;
        device const uint4* raw_p = (device const uint4*)seg_p;
        const uint4 r0 = raw_p[j];
        const uint4 r1 = raw_p[8u + j];
        const uint4 r2 = raw_p[16u + j];
        const uint4 r3 = raw_p[24u + j];

        device const uint2* cp = (device const uint2*)(seg_p + 512u + 24u * j);
        const uint cw[6] = {cp[0].x, cp[0].y, cp[1].x, cp[1].y, cp[2].x, cp[2].y};

        const uint4 raws[4] = {r0, r1, r2, r3};

        for (uint g = 0u; g < 4u; ++g) {
            const uint4 rg = raws[g];
            const uint rw[4] = {rg.x, rg.y, rg.z, rg.w};
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint bb = g * 4u + sub;
                const uint raw = rw[sub];
                const uint c12 = probe_f11_c12(cw, 12u * bb);
                const float4 a = tile[(bb << 3) + j];

                for (uint m = 0u; m < 4u; ++m) {
                    const uint code = (c12 >> (3u * m)) & 7u;
                    const uint rb_v = (raw >> (8u * m)) & 0xffu;
                    uint exp_b = base + code;
                    if (code == 7u) {
                        exp_b = use_tg ? uint(se_bytes[cursor - s0a]) : uint(esc[cursor]);
                        cursor += 1u;
                    }
                    const uint fp_bits = ((rb_v & 0x80u) << 24) | (exp_b << 23) | ((rb_v & 0x7fu) << 16);
                    acc[m] = fma(a[m], as_type<float>(fp_bits), acc[m]);
                }
            }
        }
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    const float out = (acc.x + acc.z) + (acc.y + acc.w);
    if (j == 0u && rb < rows) {
        y[ulong(e_local) * ulong(p.y_stride) + r] = out;
    }
}
