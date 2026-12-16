// Phase 2 MSL 3.2 compute kernels for Qwen4 BF16 and lossless F11 K-layout execution.
// Uses explicit 64-bit byte offsets from base Metal buffers and preserves exact FP32
// FMA and XOR butterfly reduction ordering.

#include <metal_stdlib>
using namespace metal;

struct F11DecodeViewParams {
    ulong w_offset_bytes;
    ulong exc_offset_bytes;
    ulong out_offset_bytes;
    ulong exc_base_sub;
    uint rows;
    uint k;
    uint reserved0;
    uint reserved1;
};

struct GemvBf16ViewParams {
    ulong w_offset_bytes;
    ulong x_offset_bytes;
    ulong y_bf16_offset_bytes;
    ulong y_f32_offset_bytes;
    uint rows;
    uint k;
    uint output_flags;
    uint reserved;
};

struct GemvF11ScalarViewParams {
    ulong w_offset_bytes;
    ulong exc_offset_bytes;
    ulong x_offset_bytes;
    ulong y_bf16_offset_bytes;
    ulong y_f32_offset_bytes;
    ulong exc_base_sub;
    uint rows;
    uint k;
    uint output_flags;
    uint reserved;
};

struct SwiGluViewParams {
    ulong gu_offset_bytes;
    ulong mid_bf16_offset_bytes;
    ulong mid_f32_offset_bytes;
    ulong silu_f32_offset_bytes;
    uint inter;
    uint output_flags;
    uint reserved0;
    uint reserved1;
};

inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

inline ushort f32_to_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    const uint lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return ushort(u >> 16);
}

inline uint f11_c12(thread const uint (&cw)[6], uint bit) {
    const uint wi = bit >> 5;
    const uint sh = bit & 31u;
    if (sh <= 20u) {
        return (cw[wi] >> sh) & 0xfffu;
    }
    return ((cw[wi] >> sh) | (cw[wi + 1u] << (32u - sh))) & 0xfffu;
}

// Lossless F11 K-layout decode accepting packed slots without modifying packed bytes.
// For bounded windows, exc_base_sub is subtracted from RecK::start prior to indexing.
kernel void f11_decode_k_view(device const uchar* w_buf [[buffer(0)]],
                              device const uchar* esc_buf [[buffer(1)]],
                              device uchar* out_buf [[buffer(2)]],
                              constant F11DecodeViewParams& p [[buffer(3)]],
                              uint tid [[thread_position_in_grid]]) {
    const uint r = tid >> 3;
    const uint j = tid & 7u;
    if (r >= p.rows) {
        return;
    }

    const uint segs = p.k >> 9;
    const ulong rowb = ulong(segs) * 704ul;
    device const uchar* w = w_buf + p.w_offset_bytes;
    device const uchar* esc = esc_buf + p.exc_offset_bytes;
    device ushort* out = (device ushort*)(out_buf + p.out_offset_bytes);

    device const uchar* row_ptr = w + ulong(r) * rowb;
    const uint4 rec = *(device const uint4*)(w + ulong(p.rows) * rowb + ulong(r) * 16ul);

    const uint base = rec.y & 255u;
    uint cursor = uint(ulong(rec.x) - p.exc_base_sub);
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

// BF16 GEMV matching exact ordered FMA and XOR butterfly semantics over BF16 x.
kernel void gemv_bf16_k_view(device const uchar* w_buf [[buffer(0)]],
                             device const uchar* x_buf [[buffer(1)]],
                             device uchar* y_bf16_buf [[buffer(2)]],
                             device uchar* y_f32_buf [[buffer(3)]],
                             constant GemvBf16ViewParams& p [[buffer(4)]],
                             uint2 tid_in_tg [[thread_position_in_threadgroup]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint sg_id [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = p.rows;
    const uint k = p.k;
    const uint segs = k >> 9;

    const uint rb = (tgid.x * 4u + sg_id) * 4u;
    const uint r = min(rb, rows - 4u) + (lane >> 3);
    const uint j = lane & 7u;

    device const ushort* w = (device const ushort*)(w_buf + p.w_offset_bytes);
    device const ushort* row_w = w + ulong(r) * ulong(k);
    device const ushort4* x_vec = (device const ushort4*)(x_buf + p.x_offset_bytes);

    threadgroup float4 tile[128];
    float4 acc = float4(0.0f);

    for (uint s = 0u; s < segs; ++s) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ushort4 x4 = x_vec[128u * s + tid_in_tg.x];
        tile[tid_in_tg.x] = float4(
            bf16_to_f32(x4.x),
            bf16_to_f32(x4.y),
            bf16_to_f32(x4.z),
            bf16_to_f32(x4.w)
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const ushort* seg_w = row_w + (s << 9) + (j << 2);
        for (uint bb = 0u; bb < 16u; ++bb) {
            const ushort4 w4 = *(device const ushort4*)(seg_w + (bb << 5));
            const float4 a = tile[(bb << 3) + j];
            const float4 wf = float4(
                bf16_to_f32(w4.x),
                bf16_to_f32(w4.y),
                bf16_to_f32(w4.z),
                bf16_to_f32(w4.w)
            );
            acc = fma(a, wf, acc);
        }
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    const float out = (acc.x + acc.z) + (acc.y + acc.w);
    if (j == 0u && rb < rows) {
        if ((p.output_flags & 2u) != 0u) {
            device float* y_f32 = (device float*)(y_f32_buf + p.y_f32_offset_bytes);
            y_f32[r] = out;
        }
        if ((p.output_flags & 1u) != 0u) {
            device ushort* y_bf16 = (device ushort*)(y_bf16_buf + p.y_bf16_offset_bytes);
            y_bf16[r] = f32_to_bf16_rne(out);
        }
    }
}

// Scalar F11 K-layout GEMV accepting unaligned views and both global/bounded exception bindings.
kernel void gemv_f11_k_scalar_view(device const uchar* w_buf [[buffer(0)]],
                                   device const uchar* esc_buf [[buffer(1)]],
                                   device const uchar* x_buf [[buffer(2)]],
                                   device uchar* y_bf16_buf [[buffer(3)]],
                                   device uchar* y_f32_buf [[buffer(4)]],
                                   constant GemvF11ScalarViewParams& p [[buffer(5)]],
                                   uint2 tid_in_tg [[thread_position_in_threadgroup]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint sg_id [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kF11ExcW = 256u;

    const uint rows = p.rows;
    const uint k = p.k;
    const uint segs = k >> 9;
    const ulong rowb = ulong(segs) * 704ul;

    const uint rb = (tgid.x * 4u + sg_id) * 4u;
    const uint r = min(rb, rows - 4u) + (lane >> 3);
    const uint j = lane & 7u;

    device const uchar* w = w_buf + p.w_offset_bytes;
    device const uchar* esc = esc_buf + p.exc_offset_bytes;
    device const uchar* row_ptr = w + ulong(r) * rowb;
    const uint4 rec = *(device const uint4*)(w + ulong(rows) * rowb + ulong(r) * 16ul);

    // Subtract window base before aligning the 4-row SIMD-group staging cursor.
    const uint local_start = uint(ulong(rec.x) - p.exc_base_sub);
    const uint base = rec.y & 255u;
    uint cursor = local_start;
    for (uint i = 0u; i < j; ++i) {
        cursor += (i < 3u ? (rec.y >> (8u * (i + 1u))) : (rec.z >> (8u * (i - 3u)))) & 255u;
    }

    const uint s0 = simd_broadcast(local_start, 0);
    const uint r3_start = simd_broadcast(local_start, 24);
    const uint r3_n = simd_broadcast(rec.w & 0xffffu, 24);
    const ulong s0a = ulong(s0) & ~3ul;
    const ulong s1 = ulong(r3_start) + ulong(r3_n);
    const uint words = uint(((s1 - s0a) >> 2) + 2ul);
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

    device const ushort4* x_vec = (device const ushort4*)(x_buf + p.x_offset_bytes);
    float4 acc = float4(0.0f);

    for (uint s = 0u; s < segs; ++s) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ushort4 x4 = x_vec[128u * s + tid_in_tg.x];
        tile[tid_in_tg.x] = float4(
            bf16_to_f32(x4.x),
            bf16_to_f32(x4.y),
            bf16_to_f32(x4.z),
            bf16_to_f32(x4.w)
        );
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
                        exp_b = use_tg ? uint(se_bytes[ulong(cursor) - s0a]) : uint(esc[cursor]);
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
        if ((p.output_flags & 2u) != 0u) {
            device float* y_f32 = (device float*)(y_f32_buf + p.y_f32_offset_bytes);
            y_f32[r] = out;
        }
        if ((p.output_flags & 1u) != 0u) {
            device ushort* y_bf16 = (device ushort*)(y_bf16_buf + p.y_bf16_offset_bytes);
            y_bf16[r] = f32_to_bf16_rne(out);
        }
    }
}

// Qwen4 SwiGLU: silu(gate) rounded to BF16, then multiplied by up in FP32 and rounded to BF16.
kernel void swiglu_bf16_view(device const uchar* gu_buf [[buffer(0)]],
                             device uchar* mid_bf16_buf [[buffer(1)]],
                             device uchar* mid_f32_buf [[buffer(2)]],
                             device uchar* silu_f32_buf [[buffer(3)]],
                             constant SwiGluViewParams& p [[buffer(4)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid >= p.inter) {
        return;
    }
    device const ushort* gu = (device const ushort*)(gu_buf + p.gu_offset_bytes);
    const float g = bf16_to_f32(gu[tid]);
    const float u = bf16_to_f32(gu[ulong(p.inter) + ulong(tid)]);
    const float silu_raw = precise::divide(g, 1.0f + precise::exp(-g));
    const ushort silu_b = f32_to_bf16_rne(silu_raw);
    const float prod_raw = bf16_to_f32(silu_b) * u;
    const ushort mid_b = f32_to_bf16_rne(prod_raw);

    if ((p.output_flags & 4u) != 0u) {
        device float* silu_f32 = (device float*)(silu_f32_buf + p.silu_f32_offset_bytes);
        silu_f32[tid] = silu_raw;
    }
    if ((p.output_flags & 2u) != 0u) {
        device float* mid_f32 = (device float*)(mid_f32_buf + p.mid_f32_offset_bytes);
        mid_f32[tid] = prod_raw;
    }
    if ((p.output_flags & 1u) != 0u) {
        device ushort* mid_bf16 = (device ushort*)(mid_bf16_buf + p.mid_bf16_offset_bytes);
        mid_bf16[tid] = mid_b;
    }
}
