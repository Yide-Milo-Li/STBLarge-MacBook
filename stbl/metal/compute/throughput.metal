// Phase 2 MSL 3.2 compute kernels for Qwen4 BF16 and lossless F11 K-layout execution.
// Uses explicit 64-bit byte offsets from base Metal buffers and preserves exact FP32
// FMA and XOR butterfly reduction ordering.

#include <metal_stdlib>
using namespace metal;

// Values of F11DecodeViewParams::decode_kind and of the decode argument of gemv_f11_k_core.
#define STBL_F11_DECODE_SCALAR 0u
#define STBL_F11_DECODE_DEC4_BYTES 1u
#define STBL_F11_DECODE_DEC4_WORDS 2u

// Set in a path word when the SIMD-group read the bound exception buffer directly.
#define STBL_F11_PATH_DIRECT_BIT 0x80000000u

struct F11DecodeViewParams {
    ulong w_offset_bytes;
    ulong exc_offset_bytes;
    ulong out_offset_bytes;
    ulong exc_base_sub;
    uint rows;
    uint k;
    uint decode_kind;  // f11_decode_k_dec4_view only: DEC4_BYTES or DEC4_WORDS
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

struct GemvF11ViewParams {
    ulong w_offset_bytes;
    ulong exc_offset_bytes;
    ulong x_offset_bytes;
    ulong y_bf16_offset_bytes;
    ulong y_f32_offset_bytes;
    ulong exc_base_sub;
    ulong path_offset_bytes;
    uint rows;
    uint k;
    uint output_flags;  // 1: BF16 output, 2: FP32 output, 8: path words
    uint reserved;
};

struct SwiGluViewParams {
    ulong gu_offset_bytes;
    ulong mid_bf16_offset_bytes;
    ulong mid_f32_offset_bytes;
    ulong silu_f32_offset_bytes;
    ulong gu_stride_elems;   // BF16 words from one gate/up vector to the next
    ulong mid_stride_elems;  // elements from one vector's outputs to the next, in every output
    uint inter;
    uint output_flags;
    uint count;  // gate/up vectors in the dispatch
    uint reserved;
};

struct WeightedSumViewParams {
    ulong in_offset_bytes;
    ulong in_stride_elems;
    ulong sum_bf16_offset_bytes;
    ulong sum_f32_offset_bytes;
    ulong terms_offset_bytes;
    ulong terms_stride_elems;
    uint dim;
    uint count;         // terms, at most 8
    uint output_flags;  // 1: BF16 sum, 2: FP32 sum before rounding, 16: each rounded term
    uint reserved;
    float weights[8];
};

struct MoeCombineViewParams {
    ulong gate_offset_bytes;
    ulong shared_offset_bytes;
    ulong routed_offset_bytes;
    ulong out_offset_bytes;
    ulong gated_offset_bytes;
    ulong sig_f32_offset_bytes;
    uint dim;
    uint output_flags;  // 1: routed + gated, 4: FP32 sigmoid before rounding, 32: gated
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

// The BF16 words of one thread's four values of a block, value m in component m, decoded
// without a branch (the semantics of f11::dec4 in stbl/core/f11_format.h). `win` holds the
// exception bytes at cursor, cursor + 1, cursor + 2 and cursor + 3 in its bytes 0..3; a value
// that is an exception takes the byte numbered by the exceptions among the values before it.
// Advances cursor by the exceptions of the four values.
inline uint4 f11_dec4(uint raw, uint c12, uint base, uint win, thread uint& cursor) {
    const uint4 code = (uint4(c12) >> uint4(0u, 3u, 6u, 9u)) & 7u;
    const bool4 is_exc = (code == uint4(7u));
    const uint4 ex = select(uint4(0u), uint4(1u), is_exc);
    const uint4 before = uint4(0u, ex.x, ex.x + ex.y, ex.x + ex.y + ex.z);
    const uint4 exc_exp = (uint4(win) >> (before << 3u)) & 0xffu;
    // base + code is at most 255 for a code below 7 (records keep base <= 249).
    const uint4 exp8 = select(uint4(base) + code, exc_exp, is_exc);
    const uint4 rb = (uint4(raw) >> uint4(0u, 8u, 16u, 24u)) & 0xffu;
    cursor += before.w + ex.w;
    return ((rb & 0x80u) << 8u) | (exp8 << 7u) | (rb & 0x7fu);
}

// The exception bytes cursor .. cursor + 3 out of the two aligned words holding them: ew0 is
// the word of the list containing cursor, ew1 the next one.
inline uint f11_window_from_words(uint ew0, uint ew1, uint cursor) {
    const uint sh = (cursor & 3u) << 3u;
    return (ew0 >> sh) | ((ew1 << 1u) << (31u - sh));
}

// Same semantics as f11_dec4, pre-packed into the upper 16 bits of each FP32 word to avoid a
// follow-on << 16u vector shift before as_type<float4>.
inline uint4 f11_dec4_hi(uint raw, uint c12, uint base, uint win, thread uint& cursor) {
    const uint4 code = (uint4(c12) >> uint4(0u, 3u, 6u, 9u)) & 7u;
    const bool4 is_exc = (code == uint4(7u));
    const uint4 ex = select(uint4(0u), uint4(1u), is_exc);
    const uint4 before = uint4(0u, ex.x, ex.x + ex.y, ex.x + ex.y + ex.z);
    const uint4 exc_exp = (uint4(win) >> (before << 3u)) & 0xffu;
    // base + code is at most 255 for a code below 7 (records keep base <= 249).
    const uint4 exp8 = select(uint4(base) + code, exc_exp, is_exc);
    cursor += before.w + ex.w;
    // Put each sign in bit 31. An arithmetic shift keeps it there
    // while moving the mantissa to 22:16. Discard the replicated bits
    // in the exponent field before inserting the decoded exponent.
    const int4 r_hi = as_type<int4>(uint4(raw << 24u, raw << 16u, raw << 8u, raw));
    return (uint4(r_hi >> 8) & 0x807f0000u) | (exp8 << 23u);
}

// Overflow-free branchless RecK prefix exception-count sum for lane j in 0..7.
inline uint f11_reck_cursor_offset(uint4 rec, uint j) {
    if (j == 0u) return 0u;
    const uint y_shifted = rec.y >> 8u;
    const uint z_val = rec.z;
    const uint m_y = (j >= 3u) ? 0x00ffffffu : ((1u << (j * 8u)) - 1u);
    const uint m_z = (j <= 3u) ? 0u : (j == 7u ? 0xffffffffu : ((1u << ((j - 3u) * 8u)) - 1u));
    const uint a_y = y_shifted & m_y;
    const uint a_z = z_val & m_z;
    const uint pairs = (a_y & 0x00ff00ffu) + ((a_y >> 8u) & 0x00ff00ffu)
                     + (a_z & 0x00ff00ffu) + ((a_z >> 8u) & 0x00ff00ffu);
    return (pairs & 0xffffu) + (pairs >> 16u);
}

// f11_decode_k_view with the branchless four-value decode of the GEMV variants, so that the
// decode itself is checked bit for bit on every BF16 pattern, nonfinite ones included.
kernel void f11_decode_k_dec4_view(device const uchar* w_buf [[buffer(0)]],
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
    const bool word_loads = (p.decode_kind == STBL_F11_DECODE_DEC4_WORDS);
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
                const uint c12 = f11_c12(cw, 12u * bb);
                uint win;
                if (word_loads) {
                    device const uint* ew = (device const uint*)(esc + (ulong(cursor) & ~3ul));
                    win = f11_window_from_words(ew[0], ew[1], cursor);
                } else {
                    device const uchar* b = esc + cursor;
                    win = uint(b[0]) | (uint(b[1]) << 8) | (uint(b[2]) << 16) | (uint(b[3]) << 24);
                }
                const uint4 bf = f11_dec4(rw[sub], c12, base, win, cursor);
                *(device ushort4*)(o_row + (s << 9) + (bb << 5)) = ushort4(bf);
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

    float4 acc = float4(0.0f);

    for (uint s = 0u; s < segs; ++s) {
        device const ushort* seg_w = row_w + (s << 9) + (j << 2);
        device const ushort4* seg_x = x_vec + (s << 7) + j;
        #pragma unroll
        for (uint bb = 0u; bb < 16u; ++bb) {
            const ushort4 w4 = *(device const ushort4*)(seg_w + (bb << 5));
            const ushort4 x4 = seg_x[bb << 3];
            const float4 a = float4(
                bf16_to_f32(x4.x),
                bf16_to_f32(x4.y),
                bf16_to_f32(x4.z),
                bf16_to_f32(x4.w)
            );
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

// F11 K-layout GEMV on a packed view, for global-list and bounded-window exception bindings.
//   gemv_f11_k_core       Control scalar Phase 0 algorithm (128 threads/TG, 16 rows/TG).
//   gemv_f11_k_dec4_core  Optimized dec4 algorithm (64 threads/TG, 8 rows/TG, preloaded x & weights,
//                         unboxed c0..c5, aligned 32-bit exception window with upper-16 decode).
// All variants feed the same BF16 words to the same accumulators in the same order, so their
// outputs are those of gemv_bf16_k_view on the decoded matrix, bit for bit.
inline void gemv_f11_k_core(device const uchar* w_buf,
                            device const uchar* esc_buf,
                            device const uchar* x_buf,
                            device uchar* y_bf16_buf,
                            device uchar* y_f32_buf,
                            device uchar* path_buf,
                            constant GemvF11ViewParams& p,
                            uint tid_x,
                            uint tg_x,
                            uint sg_id,
                            uint lane,
                            threadgroup uint* se_all,
                            threadgroup float4* tile,
                            const uint stage_words,
                            const uint decode_kind) {
    const uint rows = p.rows;
    const uint k = p.k;
    const uint segs = k >> 9;
    const ulong rowb = ulong(segs) * 704ul;

    const uint rb = (tg_x * 4u + sg_id) * 4u;
    const uint r = min(rb, rows - 4u) + (lane >> 3);
    const uint j = lane & 7u;

    device const uchar* w = w_buf + p.w_offset_bytes;
    device const uchar* esc = esc_buf + p.exc_offset_bytes;
    device const uchar* row_ptr = w + ulong(r) * rowb;
    const uint4 rec = *(device const uint4*)(w + ulong(rows) * rowb + ulong(r) * 16ul);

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
    const bool use_tg = (stage_words != 0u) && (words <= stage_words);

    if ((p.output_flags & 8u) != 0u && lane == 0u && rb < rows) {
        device uint* path = (device uint*)(path_buf + p.path_offset_bytes);
        path[rb >> 2] = words | (use_tg ? 0u : STBL_F11_PATH_DIRECT_BIT);
    }

    threadgroup uint* se = se_all + sg_id * stage_words;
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
        const ushort4 x4 = x_vec[128u * s + tid_x];
        tile[tid_x] = float4(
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

                if (decode_kind == STBL_F11_DECODE_SCALAR) {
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
                } else {
                    uint win;
                    if (decode_kind == STBL_F11_DECODE_DEC4_WORDS) {
                        uint ew0;
                        uint ew1;
                        if (use_tg) {
                            const uint wi = uint((ulong(cursor) - s0a) >> 2);
                            ew0 = se[wi];
                            ew1 = se[wi + 1u];
                        } else {
                            device const uint* ew = (device const uint*)(esc + (ulong(cursor) & ~3ul));
                            ew0 = ew[0];
                            ew1 = ew[1];
                        }
                        win = f11_window_from_words(ew0, ew1, cursor);
                    } else if (use_tg) {
                        threadgroup const uchar* b = se_bytes + (ulong(cursor) - s0a);
                        win = uint(b[0]) | (uint(b[1]) << 8) | (uint(b[2]) << 16) | (uint(b[3]) << 24);
                    } else {
                        device const uchar* b = esc + cursor;
                        win = uint(b[0]) | (uint(b[1]) << 8) | (uint(b[2]) << 16) | (uint(b[3]) << 24);
                    }
                    const uint4 bf = f11_dec4(raw, c12, base, win, cursor);
                    acc = fma(a, as_type<float4>(bf << 16u), acc);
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

inline void gemv_f11_k_dec4_core(device const uchar* w_buf,
                                 device const uchar* esc_buf,
                                 device const uchar* x_buf,
                                 device uchar* y_bf16_buf,
                                 device uchar* y_f32_buf,
                                 device uchar* path_buf,
                                 ulong w_off,
                                 ulong exc_off,
                                 ulong x_off,
                                 ulong y16_off,
                                 ulong y32_off,
                                 ulong exc_sub,
                                 ulong path_off,
                                 uint rows,
                                 uint k,
                                 uint output_flags,
                                 uint tid_x,
                                 uint tg_x,
                                 uint sg_id,
                                 uint lane,
                                 threadgroup uint* se_all,
                                 threadgroup float4* tile,
                                 const uint stage_words,
                                 const uint decode_kind) {
    const uint segs = k >> 9;
    const ulong rowb = ulong(segs) * 704ul;

    const uint rb = (tg_x * 2u + sg_id) * 4u;
    const uint r = min(rb, rows - 4u) + (lane >> 3);
    const uint j = lane & 7u;

    device const uchar* w = w_buf + w_off;
    device const uchar* esc = esc_buf + exc_off;
    device const uint* esc_u32 = (device const uint*)esc;
    device const uchar* row_ptr = w + ulong(r) * rowb;
    const uint4 rec = *(device const uint4*)(w + ulong(rows) * rowb + ulong(r) * 16ul);

    const uint local_start = uint(ulong(rec.x) - exc_sub);
    const uint base = rec.y & 255u;
    uint cursor = local_start + f11_reck_cursor_offset(rec, j);

    const uint s0 = simd_broadcast(local_start, 0);
    const uint r3_start = simd_broadcast(local_start, 24);
    const uint r3_n = simd_broadcast(rec.w & 0xffffu, 24);
    const ulong s0a = ulong(s0) & ~3ul;
    const ulong s1 = ulong(r3_start) + ulong(r3_n);
    const uint words = uint(((s1 - s0a) >> 2) + 2ul);
    const bool use_tg = (stage_words != 0u) && (words <= stage_words);

    if ((output_flags & 8u) != 0u && lane == 0u && rb < rows) {
        device uint* path = (device uint*)(path_buf + path_off);
        path[rb >> 2] = words | (use_tg ? 0u : STBL_F11_PATH_DIRECT_BIT);
    }

    threadgroup uint* se = se_all + sg_id * stage_words;
    threadgroup const uchar* se_bytes = (threadgroup const uchar*)se;

    if (use_tg) {
        device const uint* esc_stg = (device const uint*)(esc + s0a);
        for (uint i = lane; i < words; i += 32u) {
            se[i] = esc_stg[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const ushort4* x_vec = (device const ushort4*)(x_buf + x_off);
    float4 acc = float4(0.0f);

    for (uint s = 0u; s < segs; ++s) {
        const ushort4 px0 = x_vec[128u * s + tid_x];
        const ushort4 px1 = x_vec[128u * s + tid_x + 64u];

        device const uchar* seg_p = row_ptr + ulong(s) * 704ul;
        device const uint4* raw_p = (device const uint4*)seg_p;
        const uint4 cr0 = raw_p[j];
        const uint4 cr1 = raw_p[8u + j];
        const uint4 cr2 = raw_p[16u + j];
        const uint4 cr3 = raw_p[24u + j];
        device const uint2* cp = (device const uint2*)(seg_p + 512u + 24u * j);
        const uint2 p0 = cp[0], p1 = cp[1], p2 = cp[2];
        const uint c0 = p0.x, c1 = p0.y, c2 = p1.x, c3 = p1.y, c4 = p2.x, c5 = p2.y;

        if (s > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tile[tid_x] = float4(bf16_to_f32(px0.x), bf16_to_f32(px0.y), bf16_to_f32(px0.z), bf16_to_f32(px0.w));
        tile[tid_x + 64u] = float4(bf16_to_f32(px1.x), bf16_to_f32(px1.y), bf16_to_f32(px1.z), bf16_to_f32(px1.w));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto step_dec = [&](uint raw, uint c12, uint bb) {
            uint win;
            if (decode_kind == STBL_F11_DECODE_DEC4_WORDS) {
                uint ew0;
                uint ew1;
                if (use_tg) {
                    const uint wi = uint((ulong(cursor) - s0a) >> 2);
                    ew0 = se[wi];
                    ew1 = se[wi + 1u];
                } else {
                    const uint wi = cursor >> 2;
                    ew0 = esc_u32[wi];
                    ew1 = esc_u32[wi + 1u];
                }
                win = f11_window_from_words(ew0, ew1, cursor);
            } else if (use_tg) {
                threadgroup const uchar* b = se_bytes + (ulong(cursor) - s0a);
                win = uint(b[0]) | (uint(b[1]) << 8) | (uint(b[2]) << 16) | (uint(b[3]) << 24);
            } else {
                device const uchar* b = esc + cursor;
                win = uint(b[0]) | (uint(b[1]) << 8) | (uint(b[2]) << 16) | (uint(b[3]) << 24);
            }
            const uint4 w_hi = f11_dec4_hi(raw, c12, base, win, cursor);
            acc = fma(tile[(bb << 3) + j], as_type<float4>(w_hi), acc);
        };

        step_dec(cr0.x, c0 & 0xfffu, 0u);
        step_dec(cr0.y, (c0 >> 12u) & 0xfffu, 1u);
        step_dec(cr0.z, ((c0 >> 24u) | (c1 << 8u)) & 0xfffu, 2u);
        step_dec(cr0.w, (c1 >> 4u) & 0xfffu, 3u);
        step_dec(cr1.x, (c1 >> 16u) & 0xfffu, 4u);
        step_dec(cr1.y, ((c1 >> 28u) | (c2 << 4u)) & 0xfffu, 5u);
        step_dec(cr1.z, (c2 >> 8u) & 0xfffu, 6u);
        step_dec(cr1.w, ((c2 >> 20u) | (c3 << 12u)) & 0xfffu, 7u);
        step_dec(cr2.x, c3 & 0xfffu, 8u);
        step_dec(cr2.y, (c3 >> 12u) & 0xfffu, 9u);
        step_dec(cr2.z, ((c3 >> 24u) | (c4 << 8u)) & 0xfffu, 10u);
        step_dec(cr2.w, (c4 >> 4u) & 0xfffu, 11u);
        step_dec(cr3.x, (c4 >> 16u) & 0xfffu, 12u);
        step_dec(cr3.y, ((c4 >> 28u) | (c5 << 4u)) & 0xfffu, 13u);
        step_dec(cr3.z, (c5 >> 8u) & 0xfffu, 14u);
        step_dec(cr3.w, c5 >> 20u, 15u);
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    const float out = (acc.x + acc.z) + (acc.y + acc.w);
    if (j == 0u && rb < rows) {
        if ((output_flags & 2u) != 0u) {
            device float* y_f32 = (device float*)(y_f32_buf + y32_off);
            y_f32[r] = out;
        }
        if ((output_flags & 1u) != 0u) {
            device ushort* y_bf16 = (device ushort*)(y_bf16_buf + y16_off);
            y_bf16[r] = f32_to_bf16_rne(out);
        }
    }
}

// One kernel per (decode_kind, stage_words). SE_WORDS is the threadgroup staging array: four
// SIMD-groups of STAGE_WORDS for scalar (128 threads/TG), two SIMD-groups of STAGE_WORDS for
// dec4 (64 threads/TG), or a placeholder that is never read when STAGE_WORDS is 0.
#define STBL_F11_GEMV_KERNEL(NAME, STAGE_WORDS, SE_WORDS, DECODE)                                \
    kernel void NAME(device const uchar* w_buf [[buffer(0)]],                                   \
                     device const uchar* esc_buf [[buffer(1)]],                                 \
                     device const uchar* x_buf [[buffer(2)]],                                   \
                     device uchar* y_bf16_buf [[buffer(3)]],                                    \
                     device uchar* y_f32_buf [[buffer(4)]],                                     \
                     device uchar* path_buf [[buffer(5)]],                                      \
                     constant GemvF11ViewParams& p [[buffer(6)]],                               \
                     uint2 tid_in_tg [[thread_position_in_threadgroup]],                        \
                     uint2 tgid [[threadgroup_position_in_grid]],                               \
                     uint sg_id [[simdgroup_index_in_threadgroup]],                             \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        threadgroup uint se_all[SE_WORDS];                                                      \
        threadgroup float4 tile[128];                                                           \
        gemv_f11_k_core(w_buf, esc_buf, x_buf, y_bf16_buf, y_f32_buf, path_buf, p,              \
                        tid_in_tg.x, tgid.x, sg_id, lane, se_all, tile, STAGE_WORDS, DECODE);   \
    }

#define STBL_F11_GEMV_DEC4_KERNEL(NAME, STAGE_WORDS, SE_WORDS, DECODE)                           \
    kernel void NAME(device const uchar* w_buf [[buffer(0)]],                                   \
                     device const uchar* esc_buf [[buffer(1)]],                                 \
                     device const uchar* x_buf [[buffer(2)]],                                   \
                     device uchar* y_bf16_buf [[buffer(3)]],                                    \
                     device uchar* y_f32_buf [[buffer(4)]],                                     \
                     device uchar* path_buf [[buffer(5)]],                                      \
                     constant GemvF11ViewParams& p [[buffer(6)]],                               \
                     uint2 tid_in_tg [[thread_position_in_threadgroup]],                        \
                     uint2 tgid [[threadgroup_position_in_grid]],                               \
                     uint sg_id [[simdgroup_index_in_threadgroup]],                             \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        threadgroup uint se_all[SE_WORDS];                                                      \
        threadgroup float4 tile[128];                                                           \
        gemv_f11_k_dec4_core(w_buf, esc_buf, x_buf, y_bf16_buf, y_f32_buf, path_buf,            \
                             p.w_offset_bytes, p.exc_offset_bytes, p.x_offset_bytes,            \
                             p.y_bf16_offset_bytes, p.y_f32_offset_bytes, p.exc_base_sub,       \
                             p.path_offset_bytes, p.rows, p.k, p.output_flags,                  \
                             tid_in_tg.x, tgid.x, sg_id, lane, se_all, tile, STAGE_WORDS, DECODE); \
    }

// scalar_s256 is the Phase 0 kernel's algorithm: the control and the fallback.
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s0_view, 0u, 4, STBL_F11_DECODE_SCALAR)
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s32_view, 32u, 128, STBL_F11_DECODE_SCALAR)
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s64_view, 64u, 256, STBL_F11_DECODE_SCALAR)
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s96_view, 96u, 384, STBL_F11_DECODE_SCALAR)
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s128_view, 128u, 512, STBL_F11_DECODE_SCALAR)
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s256_view, 256u, 1024, STBL_F11_DECODE_SCALAR)

STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4b_s0_view, 0u, 4, STBL_F11_DECODE_DEC4_BYTES)
STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4b_s32_view, 32u, 64, STBL_F11_DECODE_DEC4_BYTES)
STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4b_s64_view, 64u, 128, STBL_F11_DECODE_DEC4_BYTES)
STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4b_s96_view, 96u, 192, STBL_F11_DECODE_DEC4_BYTES)
STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4b_s128_view, 128u, 256, STBL_F11_DECODE_DEC4_BYTES)
STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4b_s256_view, 256u, 512, STBL_F11_DECODE_DEC4_BYTES)

STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4w_s0_view, 0u, 4, STBL_F11_DECODE_DEC4_WORDS)
STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4w_s32_view, 32u, 64, STBL_F11_DECODE_DEC4_WORDS)
STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4w_s64_view, 64u, 128, STBL_F11_DECODE_DEC4_WORDS)
STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4w_s96_view, 96u, 192, STBL_F11_DECODE_DEC4_WORDS)
STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4w_s128_view, 128u, 256, STBL_F11_DECODE_DEC4_WORDS)
STBL_F11_GEMV_DEC4_KERNEL(gemv_f11_k_dec4w_s256_view, 256u, 512, STBL_F11_DECODE_DEC4_WORDS)

// Qwen4 SwiGLU: silu(gate) rounded to BF16, then multiplied by up in FP32 and rounded to BF16.
// One thread per element of each of p.count gate/up vectors.
kernel void swiglu_bf16_view(device const uchar* gu_buf [[buffer(0)]],
                             device uchar* mid_bf16_buf [[buffer(1)]],
                             device uchar* mid_f32_buf [[buffer(2)]],
                             device uchar* silu_f32_buf [[buffer(3)]],
                             constant SwiGluViewParams& p [[buffer(4)]],
                             uint tid [[thread_position_in_grid]]) {
    const uint v = tid / p.inter;
    if (v >= p.count) {
        return;
    }
    const uint i = tid - v * p.inter;
    device const ushort* gu = (device const ushort*)(gu_buf + p.gu_offset_bytes) + ulong(v) * p.gu_stride_elems;
    const ulong o = ulong(v) * p.mid_stride_elems + ulong(i);
    const float g = bf16_to_f32(gu[i]);
    const float u = bf16_to_f32(gu[ulong(p.inter) + ulong(i)]);
    const float silu_raw = precise::divide(g, 1.0f + precise::exp(-g));
    const ushort silu_b = f32_to_bf16_rne(silu_raw);
    const float prod_raw = bf16_to_f32(silu_b) * u;
    const ushort mid_b = f32_to_bf16_rne(prod_raw);

    if ((p.output_flags & 4u) != 0u) {
        device float* silu_f32 = (device float*)(silu_f32_buf + p.silu_f32_offset_bytes);
        silu_f32[o] = silu_raw;
    }
    if ((p.output_flags & 2u) != 0u) {
        device float* mid_f32 = (device float*)(mid_f32_buf + p.mid_f32_offset_bytes);
        mid_f32[o] = prod_raw;
    }
    if ((p.output_flags & 1u) != 0u) {
        device ushort* mid_bf16 = (device ushort*)(mid_bf16_buf + p.mid_bf16_offset_bytes);
        mid_bf16[o] = mid_b;
    }
}

// The routed experts' weighted sum (stbl/ops/moe_sum_w.cu with BF16 terms), one thread per
// element. Term t is bf16(input t * bf16(weight t)); terms go to four FP32 accumulators by
// t % 4 in order of t, each starting at +0.0, and the accumulators are added in order 0 to 3
// before the one rounding to BF16. Every product passes through a BF16 rounding before it is
// added, so no multiply can be fused with an add.
kernel void weighted_sum_bf16_view(device const uchar* in_buf [[buffer(0)]],
                                   device uchar* sum_bf16_buf [[buffer(1)]],
                                   device uchar* sum_f32_buf [[buffer(2)]],
                                   device uchar* terms_buf [[buffer(3)]],
                                   constant WeightedSumViewParams& p [[buffer(4)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid >= p.dim) {
        return;
    }
    device const ushort* src = (device const ushort*)(in_buf + p.in_offset_bytes);
    device ushort* terms = (device ushort*)(terms_buf + p.terms_offset_bytes);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint t = 0u; t < p.count; ++t) {
        const float y = bf16_to_f32(src[ulong(t) * p.in_stride_elems + ulong(tid)]);
        const float w = bf16_to_f32(f32_to_bf16_rne(p.weights[t]));
        const ushort term_b = f32_to_bf16_rne(y * w);
        if ((p.output_flags & 16u) != 0u) {
            terms[ulong(t) * p.terms_stride_elems + ulong(tid)] = term_b;
        }
        acc[t & 3u] = acc[t & 3u] + bf16_to_f32(term_b);
    }
    float v = acc[0];
    v = v + acc[1];
    v = v + acc[2];
    v = v + acc[3];

    if ((p.output_flags & 2u) != 0u) {
        device float* sum_f32 = (device float*)(sum_f32_buf + p.sum_f32_offset_bytes);
        sum_f32[tid] = v;
    }
    if ((p.output_flags & 1u) != 0u) {
        device ushort* sum_bf16 = (device ushort*)(sum_bf16_buf + p.sum_bf16_offset_bytes);
        sum_bf16[tid] = f32_to_bf16_rne(v);
    }
}

// The end of a Qwen4 MoE sublayer, one thread per element: the shared expert's output times
// the sigmoid of its one-value gate, then the routed sum. The sigmoid and the product are each
// rounded to BF16 before they are used, and both operands of the add are BF16 values, so no
// multiply can be fused with the add.
kernel void moe_combine_bf16_view(device const uchar* gate_buf [[buffer(0)]],
                                  device const uchar* shared_buf [[buffer(1)]],
                                  device const uchar* routed_buf [[buffer(2)]],
                                  device uchar* out_buf [[buffer(3)]],
                                  device uchar* gated_buf [[buffer(4)]],
                                  device uchar* sig_f32_buf [[buffer(5)]],
                                  constant MoeCombineViewParams& p [[buffer(6)]],
                                  uint tid [[thread_position_in_grid]]) {
    if (tid >= p.dim) {
        return;
    }
    const float s = bf16_to_f32(*(device const ushort*)(gate_buf + p.gate_offset_bytes));
    const float sig_raw = precise::divide(1.0f, 1.0f + precise::exp(-s));
    const float sig = bf16_to_f32(f32_to_bf16_rne(sig_raw));
    const float sh = bf16_to_f32(((device const ushort*)(shared_buf + p.shared_offset_bytes))[tid]);
    const ushort gated_b = f32_to_bf16_rne(sig * sh);

    if ((p.output_flags & 4u) != 0u && tid == 0u) {
        device float* sig_f32 = (device float*)(sig_f32_buf + p.sig_f32_offset_bytes);
        sig_f32[0] = sig_raw;
    }
    if ((p.output_flags & 32u) != 0u) {
        device ushort* gated = (device ushort*)(gated_buf + p.gated_offset_bytes);
        gated[tid] = gated_b;
    }
    if ((p.output_flags & 1u) != 0u) {
        const float routed = bf16_to_f32(((device const ushort*)(routed_buf + p.routed_offset_bytes))[tid]);
        device ushort* out = (device ushort*)(out_buf + p.out_offset_bytes);
        out[tid] = f32_to_bf16_rne(routed + bf16_to_f32(gated_b));
    }
}

// ================================================================================================
// Stage 3 Kernels: Batched Expert GEMV, GPU Route Selection, Routed GEMV, Fused Combine, F11 W
// ================================================================================================

struct GemvBatchSlot {
    ulong w_offset_bytes;
    ulong exc_base_sub;
    ulong x_offset_bytes;
    ulong y_bf16_offset_bytes;
    ulong y_f32_offset_bytes;
};

struct GemvBf16BatchParams {
    uint rows;
    uint k;
    uint output_flags;
    uint count;
    GemvBatchSlot slots[8];
};

struct GemvF11BatchParams {
    ulong exc_offset_bytes;
    uint rows;
    uint k;
    uint output_flags;
    uint count;
    GemvBatchSlot slots[8];
};

inline void gemv_bf16_k_impl(device const uchar* w_buf,
                             device const uchar* x_buf,
                             device uchar* y_bf16_buf,
                             device uchar* y_f32_buf,
                             ulong w_off,
                             ulong x_off,
                             ulong y16_off,
                             ulong y32_off,
                             uint rows,
                             uint k,
                             uint output_flags,
                             uint tg_x,
                             uint sg_id,
                             uint lane) {
    const uint segs = k >> 9;
    const uint rb = (tg_x * 4u + sg_id) * 4u;
    const uint r = min(rb, rows - 4u) + (lane >> 3);
    const uint j = lane & 7u;

    device const ushort* row_w = (device const ushort*)(w_buf + w_off) + ulong(r) * ulong(k);
    device const ushort4* x_vec = (device const ushort4*)(x_buf + x_off);
    float4 acc = float4(0.0f);

    for (uint s = 0u; s < segs; ++s) {
        device const ushort* seg_w = row_w + (s << 9) + (j << 2);
        device const ushort4* seg_x = x_vec + (s << 7) + j;
        #pragma unroll
        for (uint bb = 0u; bb < 16u; ++bb) {
            const ushort4 w4 = *(device const ushort4*)(seg_w + (bb << 5));
            const ushort4 x4 = seg_x[bb << 3];
            const float4 a = float4(bf16_to_f32(x4.x), bf16_to_f32(x4.y), bf16_to_f32(x4.z), bf16_to_f32(x4.w));
            const float4 wf = float4(bf16_to_f32(w4.x), bf16_to_f32(w4.y), bf16_to_f32(w4.z), bf16_to_f32(w4.w));
            acc = fma(a, wf, acc);
        }
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    const float out = (acc.x + acc.z) + (acc.y + acc.w);
    if (j == 0u && rb < rows) {
        if ((output_flags & 2u) != 0u) {
            ((device float*)(y_f32_buf + y32_off))[r] = out;
        }
        if ((output_flags & 1u) != 0u) {
            ((device ushort*)(y_bf16_buf + y16_off))[r] = f32_to_bf16_rne(out);
        }
    }
}

kernel void gemv_bf16_k_batched_view(device const uchar* w_buf [[buffer(0)]],
                                     device const uchar* x_buf [[buffer(1)]],
                                     device uchar* y_bf16_buf [[buffer(2)]],
                                     device uchar* y_f32_buf [[buffer(3)]],
                                     constant GemvBf16BatchParams& bp [[buffer(4)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint sg_id [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    if (tgid.y >= bp.count) {
        return;
    }
    const GemvBatchSlot sl = bp.slots[tgid.y];
    gemv_bf16_k_impl(w_buf, x_buf, y_bf16_buf, y_f32_buf,
                     sl.w_offset_bytes, sl.x_offset_bytes, sl.y_bf16_offset_bytes, sl.y_f32_offset_bytes,
                     bp.rows, bp.k, bp.output_flags, tgid.x, sg_id, lane);
}

kernel void gemv_f11_k_batched_view(device const uchar* w_buf [[buffer(0)]],
                                    device const uchar* esc_buf [[buffer(1)]],
                                    device const uchar* x_buf [[buffer(2)]],
                                    device uchar* y_bf16_buf [[buffer(3)]],
                                    device uchar* y_f32_buf [[buffer(4)]],
                                    device uchar* path_buf [[buffer(5)]],
                                    constant GemvF11BatchParams& bp [[buffer(6)]],
                                    uint2 tid_in_tg [[thread_position_in_threadgroup]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint sg_id [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (tgid.y >= bp.count) {
        return;
    }
    const GemvBatchSlot sl = bp.slots[tgid.y];
    threadgroup uint se_all[4];
    threadgroup float4 tile[128];
    gemv_f11_k_dec4_core(w_buf, esc_buf, x_buf, y_bf16_buf, y_f32_buf, path_buf,
                         sl.w_offset_bytes, bp.exc_offset_bytes, sl.x_offset_bytes,
                         sl.y_bf16_offset_bytes, sl.y_f32_offset_bytes, sl.exc_base_sub, 0ul,
                         bp.rows, bp.k, bp.output_flags,
                         tid_in_tg.x, tgid.x, sg_id, lane, se_all, tile, 0u, STBL_F11_DECODE_DEC4_WORDS);
}

struct RouteResultDevice {
    uint expert_ids[8];
    uint slot_indices[8];
    float weights[8];
    uint top_k;
    uint pad[3];
};

struct RouteSelectViewParams {
    ulong logits_offset_bytes;
    ulong logits_col_stride_bytes;
    ulong out_offset_bytes;
    ulong out_col_stride_bytes;
    uint num_experts;
    uint top_k;
    uint cols;
    uint reserved;
};

// Single SIMD-group GPU router matching CPU route_select.cpp (softmax -> SIMD topK ->
// torch_topk_order 32-slot bitonic sort -> SumRule::kRankTree -> route_weight).
kernel void route_select_bf16_view(device const uchar* logits_buf [[buffer(0)]],
                                   constant uint* slot_table [[buffer(1)]],
                                   device uchar* out_buf [[buffer(2)]],
                                   constant RouteSelectViewParams& p [[buffer(3)]],
                                   uint tgid_x [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (tgid_x >= p.cols) {
        return;
    }
    threadgroup float sc[1024];
    device const ushort* logits = (device const ushort*)(logits_buf + p.logits_offset_bytes + ulong(tgid_x) * p.logits_col_stride_bytes);
    device RouteResultDevice* out = (device RouteResultDevice*)(out_buf + p.out_offset_bytes + ulong(tgid_x) * p.out_col_stride_bytes);

    float m = -INFINITY;
    bool finite = true;
    for (uint i = lane; i < p.num_experts; i += 32u) {
        const float v = bf16_to_f32(logits[i]);
        finite = finite && isfinite(v);
        m = max(m, v);
    }
    if (!simd_all(finite)) {
        if (lane == 0u) out->top_k = 0u;
        return;
    }
    m = simd_max(m);

    float lane_sum = 0.0f;
    for (uint i = lane; i < p.num_experts; i += 32u) {
        const float e = precise::exp(bf16_to_f32(logits[i]) - m);
        sc[i] = e;
        lane_sum += e;
    }
    lane_sum += simd_shuffle_xor(lane_sum, 16u);
    lane_sum += simd_shuffle_xor(lane_sum, 8u);
    lane_sum += simd_shuffle_xor(lane_sum, 4u);
    lane_sum += simd_shuffle_xor(lane_sum, 2u);
    lane_sum += simd_shuffle_xor(lane_sum, 1u);
    const float total_sum = simd_broadcast(lane_sum, 0u);
    for (uint i = lane; i < p.num_experts; i += 32u) {
        sc[i] = precise::divide(sc[i], total_sum);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel Top-K (K <= 8), breaking ties to lowest expert index across all 32 lanes.
    const uint K = p.top_k;
    uint taken_bits = 0u;
    uint my_top_id = 0u;
    float my_top_val = 0.0f;

    for (uint t = 0u; t < K; ++t) {
        float l_max = -INFINITY;
        uint l_idx = 0xffffffffu;
        uint bit = 1u;
        for (uint e = lane; e < p.num_experts; e += 32u, bit <<= 1u) {
            if ((taken_bits & bit) == 0u) {
                const float v = sc[e];
                if (v > l_max) {
                    l_max = v;
                    l_idx = e;
                }
            }
        }
        const float g_max = simd_max(l_max);
        const uint cand_e = (l_max == g_max) ? l_idx : 0xffffffffu;
        const uint win_e = simd_min(cand_e);
        if (lane == t) {
            my_top_id = win_e;
            my_top_val = g_max;
        }
        if ((win_e & 31u) == lane) {
            taken_bits |= (1u << (win_e >> 5u));
        }
    }

    // Gather by ascending ID, with scores tied at the cutoff gathered last.
    const float kth = simd_broadcast(my_top_val, K - 1u);
    threadgroup uint gather_ids[8];
    threadgroup float gather_vals[8];
    if (lane < K) {
        const bool eq = (my_top_val == kth);
        uint pos = 0u;
        for (uint u = 0u; u < K; ++u) {
            const float uv = simd_broadcast(my_top_val, u);
            const uint uid = simd_broadcast(my_top_id, u);
            const bool ueq = (uv == kth);
            if ((!ueq && eq) || (ueq == eq && uid < my_top_id)) {
                ++pos;
            }
        }
        gather_ids[pos] = my_top_id;
        gather_vals[pos] = my_top_val;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 32-lane SIMD bitonic sort matching stbl/core/router.h torch_topk_order
    bool ok = (lane < K);
    int v = ok ? int(gather_ids[lane]) : -1;
    float k = ok ? gather_vals[lane] : 0.0f;

    for (uint sz = 2u; sz < 32u; sz <<= 1u) {
        const bool dir = (lane & sz) != 0u;
        for (uint st = sz >> 1u; st > 0u; st >>= 1u) {
            const float pk = simd_shuffle_xor(k, st);
            const int pv = simd_shuffle_xor(v, st);
            const bool pok = bool(simd_shuffle_xor(uint(ok), st));
            const bool is_lo = (lane & st) == 0u;
            const float ak = is_lo ? k : pk;
            const float bk = is_lo ? pk : k;
            const bool aok = is_lo ? ok : pok;
            const bool bok = is_lo ? pok : ok;
            const bool sw = (ak > bk && aok) || !bok;
            if (sw == dir) {
                k = pk;
                v = pv;
                ok = pok;
            }
        }
    }
    for (uint st = 16u; st > 0u; st >>= 1u) {
        const float pk = simd_shuffle_xor(k, st);
        const int pv = simd_shuffle_xor(v, st);
        const bool pok = bool(simd_shuffle_xor(uint(ok), st));
        const bool is_lo = (lane & st) == 0u;
        const float ak = is_lo ? k : pk;
        const float bk = is_lo ? pk : k;
        const bool aok = is_lo ? ok : pok;
        const bool bok = is_lo ? pok : ok;
        const bool sw = (ak > bk && aok) || !bok;
        if (!sw) {
            k = pk;
            v = pv;
            ok = pok;
        }
    }

    // SumRule::kRankTree in exact halving order for K <= 8 (P = 1,2,4,8)
    uint P = 1u;
    while (P < K) P <<= 1u;
    float my_s = (lane < K) ? k : 0.0f;
    float tsum = (lane < P) ? my_s : 0.0f;
    for (uint h = P >> 1u; h >= 1u; h >>= 1u) {
        const float peer = simd_shuffle_xor(tsum, h);
        if (lane < h) {
            tsum = tsum + peer;
        }
    }
    const float rsum = simd_broadcast(tsum, 0u);

    if (lane == 0u) {
        out->top_k = K;
    }
    if (lane < 8u) {
        if (lane < K) {
            const uint eid = uint(v);
            out->expert_ids[lane] = eid;
            out->slot_indices[lane] = slot_table[eid];
            out->weights[lane] = precise::divide(my_s, rsum + 1e-20f);
        } else {
            out->expert_ids[lane] = 0u;
            out->slot_indices[lane] = 0u;
            out->weights[lane] = 0.0f;
        }
    }
}

struct RoutedSlotDesc {
    ulong w_offset_bytes;
    uint exc_base_sub;
    uint expert_id;
};

struct GemvRoutedViewParams {
    ulong exc_offset_bytes;
    ulong x_base_offset_bytes;
    ulong x_rank_stride_bytes;
    ulong y16_base_offset_bytes;
    ulong y16_rank_stride_bytes;
    ulong y32_base_offset_bytes;
    ulong y32_rank_stride_bytes;
    ulong routes_offset_bytes;
    ulong slot_count;
    uint rows;
    uint k;
    uint output_flags;
    uint top_k;
};

kernel void gemv_f11_k_routed_view(device const uchar* w_buf [[buffer(0)]],
                                   device const uchar* esc_buf [[buffer(1)]],
                                   device const uchar* x_buf [[buffer(2)]],
                                   device uchar* y_bf16_buf [[buffer(3)]],
                                   device uchar* y_f32_buf [[buffer(4)]],
                                   device const uchar* routes_buf [[buffer(5)]],
                                   constant RoutedSlotDesc* slots [[buffer(6)]],
                                   constant GemvRoutedViewParams& p [[buffer(7)]],
                                   device atomic_uint* fault [[buffer(8)]],
                                   uint2 tid_in_tg [[thread_position_in_threadgroup]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint sg_id [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint rank = tgid.y;
    if (rank >= p.top_k) {
        return;
    }
    device const RouteResultDevice* rt = (device const RouteResultDevice*)(routes_buf + p.routes_offset_bytes);
    const uint slot_idx = rt->top_k == p.top_k ? rt->slot_indices[rank] : 0xffffffffu;
    if (slot_idx >= p.slot_count || slots[slot_idx].expert_id != rt->expert_ids[rank]) {
        if (tgid.x == 0u && sg_id == 0u && lane == 0u)
            atomic_fetch_or_explicit(fault, 1u, memory_order_relaxed);
        return;
    }
    const RoutedSlotDesc sd = slots[slot_idx];
    threadgroup uint se_all[4];
    threadgroup float4 tile[128];
    gemv_f11_k_dec4_core(w_buf, esc_buf, x_buf, y_bf16_buf, y_f32_buf, y_bf16_buf,
                         sd.w_offset_bytes, p.exc_offset_bytes,
                         p.x_base_offset_bytes + ulong(rank) * p.x_rank_stride_bytes,
                         p.y16_base_offset_bytes + ulong(rank) * p.y16_rank_stride_bytes,
                         p.y32_base_offset_bytes + ulong(rank) * p.y32_rank_stride_bytes,
                         sd.exc_base_sub, 0ul,
                         p.rows, p.k, p.output_flags,
                         tid_in_tg.x, tgid.x, sg_id, lane, se_all, tile, 0u, STBL_F11_DECODE_DEC4_WORDS);
}

kernel void gemv_bf16_k_routed_view(device const uchar* w_buf [[buffer(0)]],
                                    device const uchar* x_buf [[buffer(1)]],
                                    device uchar* y_bf16_buf [[buffer(2)]],
                                    device uchar* y_f32_buf [[buffer(3)]],
                                    device const uchar* routes_buf [[buffer(4)]],
                                    constant RoutedSlotDesc* slots [[buffer(5)]],
                                    constant GemvRoutedViewParams& p [[buffer(6)]],
                                   device atomic_uint* fault [[buffer(8)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint sg_id [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint rank = tgid.y;
    if (rank >= p.top_k) {
        return;
    }
    device const RouteResultDevice* rt = (device const RouteResultDevice*)(routes_buf + p.routes_offset_bytes);
    const uint slot_idx = rt->top_k == p.top_k ? rt->slot_indices[rank] : 0xffffffffu;
    if (slot_idx >= p.slot_count || slots[slot_idx].expert_id != rt->expert_ids[rank]) {
        if (tgid.x == 0u && sg_id == 0u && lane == 0u)
            atomic_fetch_or_explicit(fault, 1u, memory_order_relaxed);
        return;
    }
    const RoutedSlotDesc sd = slots[slot_idx];
    gemv_bf16_k_impl(w_buf, x_buf, y_bf16_buf, y_f32_buf,
                     sd.w_offset_bytes,
                     p.x_base_offset_bytes + ulong(rank) * p.x_rank_stride_bytes,
                     p.y16_base_offset_bytes + ulong(rank) * p.y16_rank_stride_bytes,
                     p.y32_base_offset_bytes + ulong(rank) * p.y32_rank_stride_bytes,
                     p.rows, p.k, p.output_flags, tgid.x, sg_id, lane);
}

struct WeightedSumCombineViewParams {
    ulong in_offset_bytes;
    ulong in_stride_elems;
    ulong gate_offset_bytes;
    ulong shared_offset_bytes;
    ulong out_offset_bytes;
    ulong routed_bf16_offset_bytes;
    ulong routes_offset_bytes;
    uint dim;
    uint count;
    uint output_flags;       // 1: out_bf16, 64: also write rounded routed sum to routed_bf16
    uint use_device_routes;  // 0: CPU weights[8], 1: RouteResultDevice weights
    float weights[8];
};

inline void weighted_sum_combine_impl(device const uchar* in_buf,
                                      device const uchar* gate_buf,
                                      device const uchar* shared_buf,
                                      device uchar* out_buf,
                                      device uchar* routed_bf16_buf,
                                      device const uchar* routes_buf,
                                      constant WeightedSumCombineViewParams& p,
                                      uint tid) {
    if (tid >= p.dim) {
        return;
    }
    device const ushort* src = (device const ushort*)(in_buf + p.in_offset_bytes);
    device const RouteResultDevice* rt = p.use_device_routes
        ? (device const RouteResultDevice*)(routes_buf + p.routes_offset_bytes)
        : nullptr;
    const uint cnt = p.use_device_routes ? min(rt->top_k, p.count) : p.count;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint t = 0u; t < cnt; ++t) {
        const float y = bf16_to_f32(src[ulong(t) * p.in_stride_elems + ulong(tid)]);
        const float raw_w = p.use_device_routes ? rt->weights[t] : p.weights[t];
        const float w = bf16_to_f32(f32_to_bf16_rne(raw_w));
        const ushort term_b = f32_to_bf16_rne(y * w);
        acc[t & 3u] = acc[t & 3u] + bf16_to_f32(term_b);
    }
    const float v = ((acc[0] + acc[1]) + acc[2]) + acc[3];
    const ushort routed_b = f32_to_bf16_rne(v);
    if ((p.output_flags & 64u) != 0u) {
        ((device ushort*)(routed_bf16_buf + p.routed_bf16_offset_bytes))[tid] = routed_b;
    }

    const float s = bf16_to_f32(*(device const ushort*)(gate_buf + p.gate_offset_bytes));
    const float sig_raw = precise::divide(1.0f, 1.0f + precise::exp(-s));
    const float sig = bf16_to_f32(f32_to_bf16_rne(sig_raw));
    const float sh = bf16_to_f32(((device const ushort*)(shared_buf + p.shared_offset_bytes))[tid]);
    const ushort gated_b = f32_to_bf16_rne(sig * sh);
    if ((p.output_flags & 1u) != 0u) {
        ((device ushort*)(out_buf + p.out_offset_bytes))[tid] =
            f32_to_bf16_rne(bf16_to_f32(routed_b) + bf16_to_f32(gated_b));
    }
}

kernel void weighted_sum_combine_bf16_view(device const uchar* in_buf [[buffer(0)]],
                                           device const uchar* gate_buf [[buffer(1)]],
                                           device const uchar* shared_buf [[buffer(2)]],
                                           device uchar* out_buf [[buffer(3)]],
                                           device uchar* routed_bf16_buf [[buffer(4)]],
                                           device const uchar* routes_buf [[buffer(5)]],
                                           constant WeightedSumCombineViewParams& p [[buffer(6)]],
                                           uint tid [[thread_position_in_grid]]) {
    weighted_sum_combine_impl(in_buf, gate_buf, shared_buf, out_buf, routed_bf16_buf, routes_buf, p, tid);
}

struct GemvF11WViewParams {
    ulong w_offset_bytes;
    ulong rec_offset_bytes;
    ulong exc_offset_bytes;
    ulong x_offset_bytes;
    ulong y_bf16_offset_bytes;
    ulong y_f32_offset_bytes;
    uint rows;
    uint k;
    uint output_flags;
    uint exception_bytes;
};

// Direct GPU decode + GEMV for F11 W-layout resident tensors (kStageBytesW = 2816, RecW = 40 B).
// 32 threads (1 SIMD-group) per 4-row W group; decodes in exact RecW (lane, stage, t) order into
// a 2048 B uint2 half-stage tile so accumulation runs in exact gemv_bf16_k_view FMA order.
kernel void gemv_f11_w_view(device const uchar* w_buf [[buffer(0)]],
                            device const uchar* x_buf [[buffer(1)]],
                            device uchar* y_bf16_buf [[buffer(2)]],
                            device uchar* y_f32_buf [[buffer(3)]],
                            constant GemvF11WViewParams& p [[buffer(4)]],
                            device atomic_uint* fault [[buffer(5)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint l [[thread_index_in_simdgroup]]) {
    const uint segs = p.k >> 9;
    const uint rb = tgid.x * 4u;
    const uint q_row = l >> 3;
    const uint j = l & 7u;
    const uint r = rb + q_row;
    if (rb >= p.rows) {
        return;
    }

    device const uchar* dense = w_buf + p.w_offset_bytes;
    device const uint* esc_u32 = (device const uint*)(w_buf + p.exc_offset_bytes);
    device const ushort4* x_vec = (device const ushort4*)(x_buf + p.x_offset_bytes);

    uint base[4];
    uint cur[4];
    const uint w_full = l >> 2;
    const uint tail_bits = (l & 3u) * 8u;
    const uint tail_mask = (tail_bits == 0u) ? 0u : ((1u << tail_bits) - 1u);
    for (uint q = 0u; q < 4u; ++q) {
        device const uchar* rp = w_buf + p.rec_offset_bytes + ulong(rb + q) * 40ul;
        uint start_cur = *(device const uint*)rp;
        base[q] = uint(rp[4]);
        device const uint* cnt_u32 = (device const uint*)(rp + 8ul);
        uint pair_sum = 0u;
        for (uint wi = 0u; wi < w_full; ++wi) {
            const uint cw = cnt_u32[wi];
            pair_sum += (cw & 0x00ff00ffu) + ((cw >> 8u) & 0x00ff00ffu);
        }
        if (tail_mask != 0u) {
            const uint tw = cnt_u32[w_full] & tail_mask;
            pair_sum += (tw & 0x00ff00ffu) + ((tw >> 8u) & 0x00ff00ffu);
        }
        const uint prefix = (pair_sum & 0xffffu) + (pair_sum >> 16u);
        if (start_cur > p.exception_bytes || prefix > p.exception_bytes - start_cur) {
            atomic_fetch_or_explicit(fault, 2u, memory_order_relaxed);
            start_cur = 0u;
        }
        cur[q] = start_cur + prefix;
    }

    threadgroup uint2 w_stage[4][8][8];
    const uint b_idx = l >> 2;
    const uint q_j = l & 3u;
    const uint j_even = 2u * q_j;
    const uint j_odd = j_even + 1u;

    auto read_win = [&](uint c) -> uint {
        if (c > p.exception_bytes) {
            atomic_fetch_or_explicit(fault, 2u, memory_order_relaxed);
            return 0u;
        }
        const uint wi = c >> 2;
        const uint ew0 = esc_u32[wi];
        const uint ew1 = esc_u32[wi + 1u];
        return f11_window_from_words(ew0, ew1, c);
    };

    float4 acc = float4(0.0f);

    for (uint s = 0u; s < segs; ++s) {
        device const uchar* sp = dense + (ulong(tgid.x) * ulong(segs) + ulong(s)) * 2816ul;
        const uint4 c4 = *(device const uint4*)(sp + 2048u + 16u * l);
        const uint2 c2 = *(device const uint2*)(sp + 2560u + 8u * l);
        const uint cw[6] = {c4.x, c4.y, c4.z, c4.w, c2.x, c2.y};
        const uint4 rv[4] = {
            *(device const uint4*)(sp + 16u * l),
            *(device const uint4*)(sp + 512u + 16u * l),
            *(device const uint4*)(sp + 1024u + 16u * l),
            *(device const uint4*)(sp + 1536u + 16u * l)
        };

        for (uint h = 0u; h < 2u; ++h) {
            if (s > 0u || h > 0u) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint q = 0u; q < 4u; ++q) {
                const uint r_e = (h == 0u) ? rv[q].x : rv[q].z;
                const uint r_o = (h == 0u) ? rv[q].y : rv[q].w;
                const uint bit_e = 48u * q + (h == 0u ? 0u : 24u);
                const uint bit_o = bit_e + 12u;
                const uint c12_e = f11_c12(cw, bit_e);
                const uint win_e = read_win(cur[q]);
                const uint4 bf_e = f11_dec4(r_e, c12_e, base[q], win_e, cur[q]);
                const uint c12_o = f11_c12(cw, bit_o);
                const uint win_o = read_win(cur[q]);
                const uint4 bf_o = f11_dec4(r_o, c12_o, base[q], win_o, cur[q]);
                if (cur[q] > p.exception_bytes)
                    atomic_fetch_or_explicit(fault, 2u, memory_order_relaxed);
                w_stage[q][b_idx][j_even] = uint2(bf_e.x | (bf_e.y << 16u), bf_e.z | (bf_e.w << 16u));
                w_stage[q][b_idx][j_odd]  = uint2(bf_o.x | (bf_o.y << 16u), bf_o.z | (bf_o.w << 16u));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            device const ushort4* seg_x = x_vec + (s << 7) + (h << 6) + j;
            #pragma unroll
            for (uint bb = 0u; bb < 8u; ++bb) {
                const ushort4 x4 = seg_x[bb << 3];
                const float4 a = float4(bf16_to_f32(x4.x), bf16_to_f32(x4.y), bf16_to_f32(x4.z), bf16_to_f32(x4.w));
                const uint2 wp = w_stage[q_row][bb][j];
                const float4 wf = as_type<float4>(uint4(
                    (wp.x & 0xffffu) << 16u,
                    wp.x & 0xffff0000u,
                    (wp.y & 0xffffu) << 16u,
                    wp.y & 0xffff0000u
                ));
                acc = fma(a, wf, acc);
            }
        }
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    const float out = (acc.x + acc.z) + (acc.y + acc.w);
    if (j == 0u) {
        if ((p.output_flags & 2u) != 0u) {
            ((device float*)(y_f32_buf + p.y_f32_offset_bytes))[r] = out;
        }
        if ((p.output_flags & 1u) != 0u) {
            ((device ushort*)(y_bf16_buf + p.y_bf16_offset_bytes))[r] = f32_to_bf16_rne(out);
        }
    }
}

// A single matrix is a batch of one. Every column follows the B=1 FMA and reduction order.
struct GemvBatchMcSlot {
    ulong w_offset_bytes;
    ulong exc_base_sub;
    ulong x_offset_bytes;
    ulong x_col_stride_bytes;
    ulong y_bf16_offset_bytes;
    ulong y_bf16_col_stride_bytes;
    ulong y_f32_offset_bytes;
    ulong y_f32_col_stride_bytes;
};

struct GemvBatchMcParams {
    ulong exc_offset_bytes;
    uint rows;
    uint k;
    uint output_flags;
    uint count;
    GemvBatchMcSlot slots[32];
};

// Each lane owns 24 bytes of codes per segment. Read exactly the six
// bytes for the current 16 weights, including the last group of lane 7.
// Group starts are only two-byte aligned. Each component supplies the
// low 12 bits consumed by the four 3-bit extracts in the decoder.
inline uint4 f11_k_codes(device const uchar* seg, uint j, uint q) {
    device const ushort* cp = (device const ushort*)(seg + 512u + j * 24u + q * 6u);
    const uint lo = cp[0], mid = cp[1], hi = cp[2];
    return uint4(lo, (lo >> 12u) | (mid << 4u), (mid >> 8u) | (hi << 8u), hi >> 4u) & 0xfffu;
}

inline float4 widen_bf16(ushort4 x) {
    return float4(as_type<bfloat4>(x));
}

// Decode one K quartet and advance the lane's exception cursor.
inline float4 mc_decode(uint raw, uint codes, uint base, device const uint* esc, thread uint& cursor) {
    const uint wi = cursor >> 2;
    const uint win = f11_window_from_words(esc[wi], esc[wi + 1u], cursor);
    return as_type<float4>(f11_dec4_hi(raw, codes, base, win, cursor));
}

// A pair exchanges the half that its partner owns. Keep the low-K
// operand on the left even when the high lane owns the result. Make
// each step a constant so the compiler can scalarize the accumulators.
template <uint step, uint L>
inline void mc_fold(thread float4 (&sums)[L], uint lane) {
    constexpr uint count = L * step / 32u;
    if (count) {
        #pragma unroll
        for (uint i = 0; i < count; ++i) {
            const float4 lo = sums[i], hi = sums[i + count];
            const bool upper = (lane & step) != 0u;
            const float4 peer = simd_shuffle_xor(upper ? lo : hi, step);
            sums[i] = (upper ? peer : lo) + (upper ? hi : peer);
        }
    } else {
        sums[0] += simd_shuffle_xor(sums[0], step);
    }
}

// Transpose four K-adjacent values per lane into four adjacent rows (or
// columns) at a fixed K. Each lane writes a different scalar address.
template <typename Scalar, typename Vector>
inline void mc_store(threadgroup Vector* tile, uint group, uint lane, uint block, Vector v) {
    threadgroup Scalar* dst = (threadgroup Scalar*)(tile + group * 128u + block * 32u);
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        dst[((lane & 7u) * 4u + i) * 4u + (lane >> 3u)] = v[i];
}

template <uint M, uint W, uint L>
inline void mc_finish(thread float4 (&sums)[L], uint lane, uint first, uint sr, uint sc, uint rows,
                      uint flags, GemvBatchMcSlot sl, device uchar* y16, device uchar* y32) {
    // XOR 16, 8, 4 reduces the original eight lanes. XOR 2, 1 completes
    // (x + z) + (y + w). Each pair keeps opposite halves of the output
    // tile, so only the last steps have to duplicate a partial sum.
    mc_fold<16, L>(sums, lane);
    mc_fold<8, L>(sums, lane);
    mc_fold<4, L>(sums, lane);
    mc_fold<2, L>(sums, lane);
    mc_fold<1, L>(sums, lane);
    const uint index = lane / (32u / L);
    if (lane % (32u / L) == 0u && index < M * W) {
        const ulong col = sc + index % W;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint out_row = first + (sr + index / W) * 4u + i;
            if (out_row < rows) {
                const float sum = sums[0][i];
                if (flags & 1u)
                    ((device ushort*)(y16 + sl.y_bf16_offset_bytes + col * sl.y_bf16_col_stride_bytes))[out_row] =
                        f32_to_bf16_rne(sum);
                if (flags & 2u)
                    ((device float*)(y32 + sl.y_f32_offset_bytes + col * sl.y_f32_col_stride_bytes))[out_row] = sum;
            }
        }
    }
}

// F11 projections with at least six columns alternate two 128-K tiles.
// Decoded weights have zero low bits, so both copies of W together
// occupy the same space as one FP32 tile.
template <bool DoubleBuffer>
struct McStage {
    using Vector = float4;
    using Scalar = float;
    enum : uint { banks = 1 };
    static inline float4 pack(float4 v) { return v; }
    static inline float4 load(float4 v) { return v; }
};

template <>
struct McStage<true> {
    using Vector = ushort4;
    using Scalar = ushort;
    enum : uint { banks = 2 };
    static inline ushort4 pack(float4 v) { return ushort4(as_type<uint4>(v) >> 16u); }
    static inline float4 load(ushort4 v) { return widen_bf16(v); }
};

template <uint NC, bool F11>
using McTile = McStage<F11 && NC >= 6>;

// Transpose four columns at a time. Replicate the last available
// column into unused components of a partial quartet.
template <uint NC>
inline void mc_stage_x(threadgroup ushort4* tile, device const ushort4* x, ulong stride,
                       uint xg, uint lane, uint offset) {
    const uint col = min(xg * 4u + (lane >> 3u), NC - 1u);
    const ulong xi = ulong(col) * stride + offset;
    #pragma unroll
    for (uint b = 0; b < 4; ++b)
        mc_store<ushort>(tile, xg, lane, b, x[xi + 8ul * b]);
}

// Each SIMD lane owns one of the 32 independent K chains, in the same
// order as the eight float4 accumulators of a single-column projection.
// A SIMD group computes M groups of four output rows and W columns.
template <uint M, uint W, uint L, typename Stage>
inline void mc_accumulate(thread float4 (&sums)[L], threadgroup const typename Stage::Vector* wtile,
                          threadgroup const ushort4* xtile, uint sr, uint sc, uint lane) {
    #pragma unroll
    for (uint b = 0; b < 4; ++b) {
        #pragma unroll
        for (uint r = 0; r < M; ++r) {
            const float4 wf = Stage::load(wtile[(sr + r) * 128u + b * 32u + lane]);
            #pragma unroll
            for (uint c = 0; c < (W + 3) / 4; ++c) {
                const float4 xv = widen_bf16(xtile[(sc / 4u + c) * 128u + b * 32u + lane]);
                #pragma unroll
                for (uint i = 0; i < 4u && 4u * c + i < W; ++i) {
                    const uint p = r * W + 4u * c + i;
                    sums[p] = fma(float4(xv[i]), wf, sums[p]);
                }
            }
        }
    }
}

template <uint NC, uint NR, bool F11, bool SingleSegment, bool Tall>
inline void gemv_mc(device const uchar* weights, device const uchar* exceptions,
                    device const uchar* inputs, device uchar* y16, device uchar* y32,
                    GemvBatchMcSlot sl, uint rows, uint k, uint flags, uint group,
                    uint sg, uint lane, threadgroup typename McTile<NC, F11>::Vector* wt,
                    threadgroup ushort4* xt) {
    using Stage = McTile<NC, F11>;
    constexpr uint XGroups = (NC + 3) / 4;
    // Both 16x4 and 8x8 SIMD tiles use 16 float4 accumulators, with the same
    // reduction per output. Only the 16x4 tile divides widths 20 and 28.
    constexpr bool quad = Tall || NC == 20 || NC == 28;
    constexpr uint W = quad ? 4 : NC >= 16 ? 8 : NC;
    constexpr uint M = quad ? 4 : NC >= 16 ? 2 : 1;
    // Pad only the temporary butterfly. No FMA or output uses the extra entries.
    constexpr uint L = M * (W == 6 ? 8 : W > 8 ? 16 : W);
    const uint sr = (sg % (NR / M)) * M;
    const uint sc = (sg / (NR / M)) * W;
    const uint first = group * (4u * NR);
    const uint j = lane & 7u;
    const uint out_row = first + 4u * sg + (lane >> 3);
    const uint row = min(out_row, rows - 1u);
    // The routed F11 down projection has exactly one 512-value segment.
    // Specializing it makes the row pitch and decoder loop bound constant.
    const uint segments = SingleSegment ? 1u : k >> 9;
    const ulong pitch = ulong(segments) * 704ul;
    device const uchar* w = weights + sl.w_offset_bytes;
    device const ushort4* x = (device const ushort4*)(inputs + sl.x_offset_bytes);
    device const uint* esc = (device const uint*)exceptions;
    uint base = 0u, cursor = 0u;
    if (F11 && sg < NR) {
        const uint4 rec = ((device const uint4*)(w + ulong(rows) * pitch))[row];
        base = rec.y & 255u;
        cursor = uint(ulong(rec.x) - sl.exc_base_sub) + f11_reck_cursor_offset(rec, j);
    }
    if (F11 && NC == 2) {
        // Eight lanes own one row. Reuse each decoded quartet for both
        // inputs without a transpose or a threadgroup rendezvous.
        float4 acc[2] = {};
        for (uint s = 0; s < segments; ++s) {
            device const uchar* seg = w + ulong(row) * pitch + ulong(s) * 704ul;
            #pragma unroll 1
            for (uint q = 0; q < 4; ++q) {
                const uint4 raw = ((device const uint4*)seg)[q * 8u + j];
                const uint4 codes = f11_k_codes(seg, j, q);
                float4 decoded[4];
                #pragma unroll
                for (uint b = 0; b < 4; ++b)
                    decoded[b] = mc_decode(raw[b], codes[b], base, esc, cursor);
                #pragma unroll
                for (uint c = 0; c < 2; ++c) {
                    const ulong xi = ulong(c) * (sl.x_col_stride_bytes >> 3u) + s * 128u + q * 32u + j;
                    #pragma unroll
                    for (uint b = 0; b < 4; ++b)
                        acc[c] = fma(widen_bf16(x[xi + 8u * b]), decoded[b], acc[c]);
                }
            }
        }
        // Match the single-column reduction, including the final component pairs.
        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            float4 v = acc[c];
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 1);
            if (j == 0 && out_row < rows) {
                const float sum = (v.x + v.z) + (v.y + v.w);
                if (flags & 1u)
                    ((device ushort*)(y16 + sl.y_bf16_offset_bytes + c * sl.y_bf16_col_stride_bytes))[row] =
                        f32_to_bf16_rne(sum);
                if (flags & 2u)
                    ((device float*)(y32 + sl.y_f32_offset_bytes + c * sl.y_f32_col_stride_bytes))[row] = sum;
            }
        }
        return;
    }
    constexpr bool overlap = F11 && (NC == 24 || NC == 32);
    float4 sums[L] = {};
    for (uint s = 0u; s < segments; ++s) {
        device const uchar* seg = w + ulong(row) * pitch + ulong(s) * 704ul;
        for (uint q = 0u; q < 4u; ++q) {
            // Four tiles per segment keep the bank alternation across segments.
            const uint bank = q % Stage::banks;
            auto wtile = wt + bank * NR * 128u;
            auto xtile = xt + bank * XGroups * 128u;
            const uint offset = s * 128u + q * 32u + j;
            const ulong stride = sl.x_col_stride_bytes >> 3u;
            if (!overlap && sg < XGroups) mc_stage_x<NC>(xtile, x, stride, sg, lane, offset);
            if (sg < NR) {
                uint4 raw = 0, codes = 0;
                if (F11) {
                    raw = ((device const uint4*)seg)[q * 8u + j];
                    codes = f11_k_codes(seg, j, q);
                }
                #pragma unroll
                for (uint b = 0; b < 4; ++b) {
                    float4 wf;
                    if (F11) {
                        wf = mc_decode(raw[b], codes[b], base, esc, cursor);
                    } else {
                        const ulong wi = ulong(row) * (k >> 2) + offset + 8u * b;
                        wf = widen_bf16(((device const ushort4*)w)[wi]);
                    }
                    mc_store<typename Stage::Scalar>(wtile, sg, lane, b, Stage::pack(wf));
                }
            }
            // Consume K-128 while staging K. No lane reads the bank being
            // filled, and the publish barrier retires all previous readers.
            if (overlap && (s || q)) {
                const uint prev = bank ^ 1u;
                mc_accumulate<M, W, L, Stage>(sums, wt + prev * NR * 128u, xt + prev * XGroups * 128u,
                                              sr, sc, lane);
            }
            if (overlap && sg >= NR) {
                // The four weight groups decode F11. Each remaining group
                // stages three groups of columns at width 24 or two at 32.
                constexpr uint copies = NC == 24 ? 3u : 2u;
                #pragma unroll
                for (uint i = 0; i < copies; ++i)
                    mc_stage_x<NC>(xtile, x, stride, (sg - NR) * copies + i, lane, offset);
            }
            // Publish all 128 K values before the outer products.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!overlap) mc_accumulate<M, W, L, Stage>(sums, wtile, xtile, sr, sc, lane);
            // With two banks the next publish barrier also completes all
            // reads of this bank before any group can overwrite it.
            if (Stage::banks == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // Four tiles per segment leave the final tile in bank one.
    if (overlap) {
        mc_accumulate<M, W, L, Stage>(sums, wt + NR * 128u, xt + XGroups * 128u, sr, sc, lane);
    }
    mc_finish<M, W, L>(sums, lane, first, sr, sc, rows, flags, sl, y16, y32);
}

#define STBL_MC_LAYOUT(NAME, NC, NR, F11, TALL)                                                \
kernel void NAME(device const uchar* w [[buffer(0)]],                                         \
                 device const uchar* esc [[buffer(1)]],                                       \
                 device const uchar* x [[buffer(2)]],                                         \
                 device uchar* y16 [[buffer(3)]],                                             \
                 device uchar* y32 [[buffer(4)]],                                             \
                 constant GemvBatchMcParams& p [[buffer(5)]],                                 \
                 uint2 group [[threadgroup_position_in_grid]],                                \
                 uint sg [[simdgroup_index_in_threadgroup]],                                  \
                 uint lane [[thread_index_in_simdgroup]]) {                                   \
    using Stage = McTile<NC, F11>;                                                            \
    threadgroup Stage::Vector wt[Stage::banks * NR * 128];                                    \
    threadgroup ushort4 xt[Stage::banks * ((NC + 3) / 4) * 128];                              \
    const GemvBatchMcSlot sl = p.slots[group.y];                                              \
    if (F11 && p.k == 512u)                                                                   \
        gemv_mc<NC, NR, F11, true, TALL>(w, esc + p.exc_offset_bytes, x, y16, y32, sl,        \
                                   p.rows, p.k, p.output_flags, group.x, sg, lane, wt, xt);   \
    else                                                                                      \
        gemv_mc<NC, NR, F11, false, TALL>(w, esc + p.exc_offset_bytes, x, y16, y32, sl,       \
                                    p.rows, p.k, p.output_flags, group.x, sg, lane, wt, xt);  \
}

STBL_MC_LAYOUT(gemv_f11_k_batched_mc16_tall_view, 16, 4, true, true)
STBL_MC_LAYOUT(gemv_f11_k_batched_mc24_tall_view, 24, 4, true, true)
STBL_MC_LAYOUT(gemv_f11_k_batched_mc32_tall_view, 32, 4, true, true)
#define STBL_MC(NAME, NC, NR, F11) STBL_MC_LAYOUT(NAME, NC, NR, F11, false)
STBL_MC(gemv_f11_k_batched_mc2_view, 2, 2, true)
STBL_MC(gemv_f11_k_batched_mc4_view, 4, 2, true)
STBL_MC(gemv_f11_k_batched_mc6_view, 6, 2, true)
STBL_MC(gemv_f11_k_batched_mc8_view, 8, 2, true)
STBL_MC(gemv_f11_k_batched_mc10_view, 10, 4, true)
STBL_MC(gemv_f11_k_batched_mc12_view, 12, 4, true)
STBL_MC(gemv_f11_k_batched_mc14_view, 14, 4, true)
STBL_MC(gemv_f11_k_batched_mc16_view, 16, 4, true)
STBL_MC(gemv_f11_k_batched_mc20_view, 20, 4, true)
STBL_MC(gemv_f11_k_batched_mc24_view, 24, 4, true)
STBL_MC(gemv_f11_k_batched_mc28_view, 28, 4, true)
STBL_MC(gemv_f11_k_batched_mc32_view, 32, 4, true)
STBL_MC(gemv_bf16_k_batched_mc2_view, 2, 2, false)
STBL_MC(gemv_bf16_k_batched_mc4_view, 4, 2, false)
STBL_MC(gemv_bf16_k_batched_mc6_view, 6, 2, false)
STBL_MC(gemv_bf16_k_batched_mc8_view, 8, 2, false)
STBL_MC(gemv_bf16_k_batched_mc10_view, 10, 4, false)
STBL_MC(gemv_bf16_k_batched_mc12_view, 12, 4, false)
STBL_MC(gemv_bf16_k_batched_mc14_view, 14, 4, false)
STBL_MC(gemv_bf16_k_batched_mc16_view, 16, 4, false)
STBL_MC(gemv_bf16_k_batched_mc20_view, 20, 4, false)
STBL_MC(gemv_bf16_k_batched_mc24_view, 24, 4, false)
STBL_MC(gemv_bf16_k_batched_mc28_view, 28, 4, false)
STBL_MC(gemv_bf16_k_batched_mc32_view, 32, 4, false)
#undef STBL_MC
#undef STBL_MC_LAYOUT

// A panel holds eight rows (or input columns) interleaved at each K.
// Keep the original BF16 words, including signed zeros and subnormals.
inline void panel_store(device ushort* dst, uint row, uint k, uint at, ushort4 v) {
    const uint start = (row & ~7u) * k + (row & 7u) + at * 8u;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) dst[start + i * 8u] = v[i];
}

// One dispatch packs a single expert and its entire run of 32-column tiles.
// The grid covers eight lanes per weight row followed by one per input ushort4.
kernel void f11_pack_panels(device const uchar* weights [[buffer(0)]],
                            device const uchar* exceptions [[buffer(1)]],
                            device const uchar* inputs [[buffer(2)]],
                            device ushort* panels [[buffer(3)]],
                            constant GemvBatchMcParams& p [[buffer(5)]],
                            uint tid [[thread_position_in_grid]]) {
    const GemvBatchMcSlot sl = p.slots[0];
    if (tid >= p.rows * 8u) {
        const uint t = tid - p.rows * 8u;
        const uint col = t / (p.k / 4u), j = t % (p.k / 4u);
        device const uchar* x = inputs + sl.x_offset_bytes + col * sl.x_col_stride_bytes;
        panel_store(panels + p.rows * p.k, col, p.k, j * 4u, ((device const ushort4*)x)[j]);
        return;
    }
    const uint row = tid >> 3, j = tid & 7u;
    const uint segments = p.k >> 9, pitch = segments * 704u;
    device const uchar* w = weights + sl.w_offset_bytes;
    device const uint* esc = (device const uint*)(exceptions + p.exc_offset_bytes);
    const uint4 rec = ((device const uint4*)(w + p.rows * pitch))[row];
    const uint base = rec.y & 255u;
    uint cursor = uint(ulong(rec.x) - sl.exc_base_sub) + f11_reck_cursor_offset(rec, j);
    for (uint s = 0; s < segments; ++s) {
        device const uchar* seg = w + row * pitch + s * 704u;
        for (uint q = 0; q < 4; ++q) {
            const uint4 raw = ((device const uint4*)seg)[q * 8u + j];
            const uint4 codes = f11_k_codes(seg, j, q);
            #pragma unroll
            for (uint b = 0; b < 4; ++b) {
                const uint wi = cursor >> 2;
                const uint win = f11_window_from_words(esc[wi], esc[wi + 1u], cursor);
                const ushort4 bits = ushort4(f11_dec4(raw[b], codes[b], base, win, cursor));
                panel_store(panels, row, p.k, s * 512u + q * 128u + b * 32u + j * 4u, bits);
            }
        }
    }
}

// Shared projections reuse the same panel product. One thread copies four
// unmodified BF16 words from either the matrix or a strided input column.
kernel void bf16_pack_panels(device const uchar* weights [[buffer(0)]],
                             device const uchar* inputs [[buffer(2)]],
                             device ushort* panels [[buffer(3)]],
                             constant GemvBatchMcParams& p [[buffer(5)]],
                             uint tid [[thread_position_in_grid]]) {
    const GemvBatchMcSlot sl = p.slots[0];
    const uint row = tid / (p.k / 4u), j = tid % (p.k / 4u);
    device const uchar* src = row < p.rows
        ? weights + sl.w_offset_bytes + row * p.k * 2u
        : inputs + sl.x_offset_bytes + (row - p.rows) * sl.x_col_stride_bytes;
    panel_store(panels, row, p.k, j * 4u, ((device const ushort4*)src)[j]);
}

// Each SIMD group reads two panels directly and owns an 8 by 8 output.
// Lanes retain the same 32 independent chains as gemv_mc.
kernel void gemv_panels(device const ushort4* panels [[buffer(0)]],
                        device uchar* y16 [[buffer(3)]],
                        device uchar* y32 [[buffer(4)]],
                        constant GemvBatchMcParams& p [[buffer(5)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x * 16u + (sg & 1u) * 8u;
    const uint col = group.y * 32u + (sg >> 1) * 8u;
    device const ushort4* w = panels + row * (p.k / 4u);
    device const ushort4* x = panels + (p.rows + col) * (p.k / 4u);
    float4 sums[16] = {};
    #pragma unroll 2
    for (uint z = lane; z < p.k; z += 32u) {
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const float4 wf = widen_bf16(w[z * 2u + r]);
            #pragma unroll
            for (uint c = 0; c < 2; ++c) {
                const float4 xv = widen_bf16(x[z * 2u + c]);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    const uint j = r * 8u + c * 4u + i;
                    sums[j] = fma(float4(xv[i]), wf, sums[j]);
                }
            }
        }
    }
    mc_finish<2, 8, 16>(sums, lane, row, 0, col, p.rows, p.output_flags, p.slots[0], y16, y32);
}

struct WeightedSumCombineMcParams {
    ulong in_offset_bytes;
    ulong in_rank_stride_bytes;
    ulong in_col_stride_bytes;
    ulong gate_offset_bytes;
    ulong gate_col_stride_bytes;
    ulong shared_offset_bytes;
    ulong shared_col_stride_bytes;
    ulong out_offset_bytes;
    ulong out_col_stride_bytes;
    ulong routed_bf16_offset_bytes;
    ulong routed_col_stride_bytes;
    ulong routes_offset_bytes;
    ulong routes_col_stride_bytes;
    uint dim;
    uint count;
    uint nc;
    uint output_flags;
    uint use_device_routes;
    uint gather_rows;
    float weights[8];
};

kernel void weighted_sum_combine_mc_bf16_view(device const uchar* in_buf [[buffer(0)]],
                                              device const uchar* gate_buf [[buffer(1)]],
                                              device const uchar* shared_buf [[buffer(2)]],
                                              device uchar* out_buf [[buffer(3)]],
                                              device uchar* routed_bf16_buf [[buffer(4)]],
                                              device const uchar* routes_buf [[buffer(5)]],
                                              constant WeightedSumCombineMcParams& p [[buffer(6)]],
                                              device atomic_uint* fault [[buffer(7)]],
                                              uint2 tid [[thread_position_in_grid]]) {
    const uint elem = tid.x;
    const uint col = tid.y;
    if (elem >= p.dim || col >= p.nc) {
        return;
    }
    device const RouteResultDevice* rt = p.use_device_routes
        ? (device const RouteResultDevice*)(routes_buf + p.routes_offset_bytes + ulong(col) * p.routes_col_stride_bytes)
        : nullptr;
    const uint cnt = p.use_device_routes ? min(rt->top_k, p.count) : p.count;
    if (p.use_device_routes && rt->top_k != p.count) {
        if (elem == 0u) atomic_fetch_or_explicit(fault, 4u, memory_order_relaxed);
        return;
    }
    device const uchar* src = in_buf + p.in_offset_bytes;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint t = 0u; t < cnt; ++t) {
        const uint row = p.gather_rows ? rt->slot_indices[t] : col;
        if (p.gather_rows && row >= p.gather_rows) {
            if (elem == 0u) atomic_fetch_or_explicit(fault, 4u, memory_order_relaxed);
            return;
        }
        const ulong offset = ulong(row) * p.in_col_stride_bytes + (p.gather_rows ? 0ul : ulong(t) * p.in_rank_stride_bytes);
        device const ushort* row_in = (device const ushort*)(src + offset);
        const float y = bf16_to_f32(row_in[elem]);
        const float raw_w = p.use_device_routes ? rt->weights[t] : p.weights[t];
        const float w = bf16_to_f32(f32_to_bf16_rne(raw_w));
        const ushort term_b = f32_to_bf16_rne(y * w);
        acc[t & 3u] = acc[t & 3u] + bf16_to_f32(term_b);
    }
    const float v = ((acc[0] + acc[1]) + acc[2]) + acc[3];
    const ushort routed_b = f32_to_bf16_rne(v);
    if ((p.output_flags & 64u) != 0u) {
        ((device ushort*)(routed_bf16_buf + p.routed_bf16_offset_bytes + ulong(col) * p.routed_col_stride_bytes))[elem] =
            routed_b;
    }

    const float s = bf16_to_f32(*(device const ushort*)(gate_buf + p.gate_offset_bytes + ulong(col) * p.gate_col_stride_bytes));
    const float sig_raw = precise::divide(1.0f, 1.0f + precise::exp(-s));
    const float sig = bf16_to_f32(f32_to_bf16_rne(sig_raw));
    const float sh = bf16_to_f32(
        ((device const ushort*)(shared_buf + p.shared_offset_bytes + ulong(col) * p.shared_col_stride_bytes))[elem]);
    const ushort gated_b = f32_to_bf16_rne(sig * sh);
    if ((p.output_flags & 1u) != 0u) {
        ((device ushort*)(out_buf + p.out_offset_bytes + ulong(col) * p.out_col_stride_bytes))[elem] =
            f32_to_bf16_rne(bf16_to_f32(routed_b) + bf16_to_f32(gated_b));
    }
}
