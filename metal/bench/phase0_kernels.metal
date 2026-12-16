// Phase 0 Metal compute kernels for STBLarge Apple Silicon characterization.
// Compiled at runtime via [MTLDevice newLibraryWithSource:options:error:] (MSL 3.2).
// Implements memory-bandwidth microbenchmarks, BF16 GEMV, lossless F11 fused-decode GEMV,
// and lossless F11 full-matrix decode (bitwise identical to stbl/core/f11_format.h K-layout).

#include <metal_stdlib>
using namespace metal;

struct MemBwParams {
    uint n_vec4;
};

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

struct F11DecParams {
    uint rows;
    uint k;
};

kernel void nop_kernel(device uint* out [[buffer(0)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        // Minimal side effect so Metal never elides dispatch.
        out[0] = out[0] + 1u;
    }
}

kernel void mem_read_bw(device const uint4* src [[buffer(0)]],
                        device uint4* sink [[buffer(1)]],
                        constant MemBwParams& p [[buffer(2)]],
                        uint tid [[thread_position_in_grid]],
                        uint tid_in_tg [[thread_position_in_threadgroup]],
                        uint tgid [[threadgroup_position_in_grid]],
                        uint tg_count [[threadgroups_per_grid]],
                        uint sg_id [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint stride = tg_count * 256u;
    const uint n = p.n_vec4;
    uint4 a0 = uint4(0), a1 = uint4(0), a2 = uint4(0), a3 = uint4(0);
    uint idx = tid;
    const uint stride4 = stride * 4u;
    for (; idx + stride * 3u < n; idx += stride4) {
        a0 ^= src[idx];
        a1 ^= src[idx + stride];
        a2 ^= src[idx + stride * 2u];
        a3 ^= src[idx + stride * 3u];
    }
    for (; idx < n; idx += stride) {
        a0 ^= src[idx];
    }
    uint4 acc = (a0 ^ a1) ^ (a2 ^ a3);
    acc ^= simd_shuffle_xor(acc, 16);
    acc ^= simd_shuffle_xor(acc, 8);
    acc ^= simd_shuffle_xor(acc, 4);
    acc ^= simd_shuffle_xor(acc, 2);
    acc ^= simd_shuffle_xor(acc, 1);

    threadgroup uint4 sg_acc[8];
    if (lane == 0u) {
        sg_acc[sg_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid_in_tg == 0u) {
        sink[tgid] = (sg_acc[0] ^ sg_acc[1]) ^ (sg_acc[2] ^ sg_acc[3]) ^
                     (sg_acc[4] ^ sg_acc[5]) ^ (sg_acc[6] ^ sg_acc[7]);
    }
}

kernel void mem_copy_bw(device const uint4* src [[buffer(0)]],
                        device uint4* dst [[buffer(1)]],
                        constant MemBwParams& p [[buffer(2)]],
                        uint tid [[thread_position_in_grid]],
                        uint tg_count [[threadgroups_per_grid]]) {
    const uint stride = tg_count * 256u;
    const uint stride4 = stride * 4u;
    const uint n = p.n_vec4;
    uint idx = tid;
    for (; idx + stride * 3u < n; idx += stride4) {
        uint4 v0 = src[idx];
        uint4 v1 = src[idx + stride];
        uint4 v2 = src[idx + stride * 2u];
        uint4 v3 = src[idx + stride * 3u];
        dst[idx] = v0;
        dst[idx + stride] = v1;
        dst[idx + stride * 2u] = v2;
        dst[idx + stride * 3u] = v3;
    }
    for (; idx < n; idx += stride) {
        dst[idx] = src[idx];
    }
}

// BF16 GEMV matching the exact value-to-thread assignment and reduction order of F11 K-layout
// (128 threads/threadgroup = 4 SIMD-groups, 4 rows/SIMD-group, 8 threads/row, k % 512 == 0).
kernel void gemv_bf16_k(device const ushort* w [[buffer(0)]],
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

    const uint rb = (tgid.x * 4u + sg_id) * 4u;
    const uint r = min(rb, rows - 4u) + (lane >> 3);
    const uint j = lane & 7u;

    device const ushort* w_e = w + ulong(e) * ulong(p.batch_stride_elems);
    device const ushort* row_w = w_e + ulong(r) * ulong(k);
    device const float4* x_vec = (device const float4*)(x + ulong(e_local) * ulong(p.x_stride));

    threadgroup float4 tile[128];
    float4 acc = float4(0.0f);

    for (uint s = 0u; s < segs; ++s) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tile[tid_in_tg.x] = x_vec[128u * s + tid_in_tg.x];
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

// Helper for extracting 12 code bits at bit offset `bit` from 6 consecutive uint32 words.
inline uint f11_c12(thread const uint (&cw)[6], uint bit) {
    const uint wi = bit >> 5;
    const uint sh = bit & 31u;
    if (sh <= 20u) {
        return (cw[wi] >> sh) & 0xfffu;
    }
    return ((cw[wi] >> sh) | (cw[wi + 1u] << (32u - sh))) & 0xfffu;
}

// Lossless F11 K-layout fused-decode GEMV (port of stbl/ops/gemv_f11.cu k_f11k, k % 512 == 0).
// Produces bit-for-bit identical output to gemv_bf16_k on the decoded matrix.
kernel void gemv_f11_k(device const uchar* w [[buffer(0)]],
                       device const uchar* esc [[buffer(1)]],
                       device const float* x [[buffer(2)]],
                       device float* y [[buffer(3)]],
                       constant F11GemvParams& p [[buffer(4)]],
                       uint2 tid_in_tg [[thread_position_in_threadgroup]],
                       uint2 tgid [[threadgroup_position_in_grid]],
                       uint sg_id [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kF11ExcW = 256u;  // 1 KiB exception staging per SIMD-group

    const uint e_local = tgid.y;
    const uint e = p.base_idx + e_local;
    const uint rows = p.rows;
    const uint k = p.k;
    const uint segs = k >> 9;
    const ulong rowb = ulong(segs) * 704ul;

    const uint rb = (tgid.x * 4u + sg_id) * 4u;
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
    const bool use_tg = (words <= kF11ExcW);

    threadgroup uint se_all[4u * kF11ExcW];
    threadgroup float4 tile[128];
    threadgroup uint* se = se_all + sg_id * kF11ExcW;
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
        tile[tid_in_tg.x] = x_vec[128u * s + tid_in_tg.x];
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
                const uint c12 = f11_c12(cw, 12u * bb);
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

// Lossless F11 K-layout full matrix decode into BF16 (ushort), 1 thread per (row, j).
// Used by Phase 0 correctness gate to verify 100% bitwise BF16 round-trip fidelity on Metal.
kernel void f11_decode_k(device const uchar* w [[buffer(0)]],
                         device const uchar* esc [[buffer(1)]],
                         device ushort* out [[buffer(2)]],
                         constant F11DecParams& p [[buffer(3)]],
                         uint tid [[thread_position_in_grid]]) {
    const uint r = tid >> 3;
    const uint j = tid & 7u;
    if (r >= p.rows) {
        return;
    }
    const uint segs = p.k >> 9;
    const ulong rowb = ulong(segs) * 704ul;
    device const uchar* row_ptr = w + ulong(r) * rowb;
    const uint4 rec = *(device const uint4*)(w + ulong(p.rows) * rowb + ulong(r) * 16ul);

    const uint base = rec.y & 255u;
    uint cursor = rec.x;
    for (uint i = 0u; i < j; ++i) {
        cursor += (i < 3u ? (rec.y >> (8u * (i + 1u))) : (rec.z >> (8u * (i - 3u)))) & 255u;
    }

    device ushort* o_row = out + ulong(r) * ulong(p.k) + (j << 2);
    for (uint s = 0u; s < segs; ++s) {
        device const uchar* seg_p = row_ptr + ulong(s) * 704ul;
        device const uint4* raw_p = (device const uint4*)seg_p;
        device const uint2* cp = (device const uint2*)(seg_p + 512u + 24u * j);
        const uint cw[6] = {cp[0].x, cp[0].y, cp[1].x, cp[1].y, cp[2].x, cp[2].y};

        for (uint g = 0u; g < 4u; ++g) {
            const uint4 rg = raw_p[g * 8u + j];
            const uint rw[4] = {rg.x, rg.y, rg.z, rg.w};
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint bb = g * 4u + sub;
                const uint raw = rw[sub];
                const uint c12 = f11_c12(cw, 12u * bb);
                ushort vals[4];
                for (uint m = 0u; m < 4u; ++m) {
                    const uint code = (c12 >> (3u * m)) & 7u;
                    const uint rb_v = (raw >> (8u * m)) & 0xffu;
                    uint exp_b = base + code;
                    if (code == 7u) {
                        exp_b = uint(esc[cursor]);
                        cursor += 1u;
                    }
                    vals[m] = ushort(((rb_v & 0x80u) << 8) | (exp_b << 7) | (rb_v & 0x7fu));
                }
                *(device ushort4*)(o_row + (s << 9) + (bb << 5)) = ushort4(vals[0], vals[1], vals[2], vals[3]);
            }
        }
    }
}
