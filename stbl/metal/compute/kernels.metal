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
    return uint(((ulong(ew1) << 32) | ulong(ew0)) >> ((cursor & 3u) << 3u));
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

// F11 K-layout GEMV on a packed view, for global-list and bounded-window exception bindings.
// Every variant kernel below is this function with two constants:
//   stage_words  exception words a SIMD-group (4 rows) may copy into threadgroup memory before
//                its rows start. A group that needs more, and every group when stage_words is
//                0, reads the bound exception buffer directly.
//   decode_kind  STBL_F11_DECODE_SCALAR: one value at a time with a branch per exception;
//                STBL_F11_DECODE_DEC4_BYTES / _WORDS: f11_dec4 on four exception bytes read one
//                by one / taken from two aligned words.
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
    const bool use_tg = (stage_words != 0u) && (words <= stage_words);

    // The same use_tg selects every exception read below, so the word reports the path taken.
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
                    // Both reads stay in bounds with no exception left: the staged copy holds
                    // two words from the word of the group's last cursor, and a bound buffer
                    // ends with f11::kSlack zero bytes after an aligned two-word read.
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
                    // BF16 words first, then widened: the lanes and the FMA of gemv_bf16_k_view.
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

// One kernel per (decode_kind, stage_words). SE_WORDS is the threadgroup staging array: four
// SIMD-groups of STAGE_WORDS words, or a placeholder that is never read when STAGE_WORDS is 0.
// The host builds the names as gemv_f11_k_<decode>_s<stage_words>_view.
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

// scalar_s256 is the Phase 0 kernel's algorithm: the control and the fallback.
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s0_view, 0u, 4, STBL_F11_DECODE_SCALAR)
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s32_view, 32u, 128, STBL_F11_DECODE_SCALAR)
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s64_view, 64u, 256, STBL_F11_DECODE_SCALAR)
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s96_view, 96u, 384, STBL_F11_DECODE_SCALAR)
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s128_view, 128u, 512, STBL_F11_DECODE_SCALAR)
STBL_F11_GEMV_KERNEL(gemv_f11_k_scalar_s256_view, 256u, 1024, STBL_F11_DECODE_SCALAR)

STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4b_s0_view, 0u, 4, STBL_F11_DECODE_DEC4_BYTES)
STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4b_s32_view, 32u, 128, STBL_F11_DECODE_DEC4_BYTES)
STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4b_s64_view, 64u, 256, STBL_F11_DECODE_DEC4_BYTES)
STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4b_s96_view, 96u, 384, STBL_F11_DECODE_DEC4_BYTES)
STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4b_s128_view, 128u, 512, STBL_F11_DECODE_DEC4_BYTES)
STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4b_s256_view, 256u, 1024, STBL_F11_DECODE_DEC4_BYTES)

STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4w_s0_view, 0u, 4, STBL_F11_DECODE_DEC4_WORDS)
STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4w_s32_view, 32u, 128, STBL_F11_DECODE_DEC4_WORDS)
STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4w_s64_view, 64u, 256, STBL_F11_DECODE_DEC4_WORDS)
STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4w_s96_view, 96u, 384, STBL_F11_DECODE_DEC4_WORDS)
STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4w_s128_view, 128u, 512, STBL_F11_DECODE_DEC4_WORDS)
STBL_F11_GEMV_KERNEL(gemv_f11_k_dec4w_s256_view, 256u, 1024, STBL_F11_DECODE_DEC4_WORDS)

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
