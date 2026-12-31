// Sparse columns of one F11 K block. The dispatcher binds the block and
// exception slice at their starts. Work offsets are absolute byte offsets.
#include <metal_stdlib>
using namespace metal;

struct F11Column { ulong input, bf16, f32; };
struct F11ColumnsParams {
    ulong exception_base_sub;
    uint rows, k, count, flags;
    F11Column offsets[8];
};

inline ushort f32_to_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x0040u);
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Decodes four values. The binding validator
// guarantees two readable words even when the last code consumes no byte.
inline float4 decode4(uint raw, uint codes, uint base, device const uint* esc, thread ulong& cursor) {
    const ulong wi = cursor >> 2;
    const uint sh = (uint(cursor) & 3u) << 3u;
    const uint win = (esc[wi] >> sh) | ((esc[wi + 1u] << 1u) << (31u - sh));
    const uint4 code = (uint4(codes) >> uint4(0u, 3u, 6u, 9u)) & 7u;
    const bool4 is_exc = code == uint4(7u);
    const uint4 ex = select(uint4(0u), uint4(1u), is_exc);
    const uint4 before = uint4(0u, ex.x, ex.x + ex.y, ex.x + ex.y + ex.z);
    const uint4 exc_exp = (uint4(win) >> (before << 3u)) & 0xffu;
    const uint4 exp8 = select(uint4(base) + code, exc_exp, is_exc);
    const uint4 rb = (uint4(raw) >> uint4(0u, 8u, 16u, 24u)) & 0xffu;
    cursor += before.w + ex.w;
    return as_type<float4>(((rb & 0x80u) << 24u) | (exp8 << 23u) | ((rb & 0x7fu) << 16u));
}

template <uint Width>
inline void project(device const uchar* w, device const uint* esc, device const uchar* inputs,
                    device uchar* y16, device uchar* y32, constant F11ColumnsParams& p,
                    uint group, uint lane) {
    // The reduction exchanges SIMD lanes, so the lane itself has to pick the row
    // and residue. A grid position does not promise the same order.
    const uint row = group * 4u + (lane >> 3), j = lane & 7u;
    const uint segments = p.k >> 9;
    const ulong pitch = ulong(segments) * 704ul;
    const uint4 rec = ((device const uint4*)(w + ulong(p.rows) * pitch))[row];
    ulong cursor = ulong(rec.x) - p.exception_base_sub;
    for (uint i = 0; i < j; ++i)
        cursor += (i < 3u ? (rec.y >> (8u * (i + 1u))) : (rec.z >> (8u * (i - 3u)))) & 255u;

    // Extend the mc2 register tile to arbitrary ranks. Only the decoded
    // weights are shared. Each input keeps its own four FMA chains per lane.
    float4 acc[Width] = {};
    for (uint s = 0; s < segments; ++s) {
        device const uchar* seg = w + ulong(row) * pitch + ulong(s) * 704ul;
        #pragma unroll 1
        for (uint q = 0; q < 4; ++q) {
            const uint4 raw = ((device const uint4*)seg)[q * 8u + j];
            device const ushort* cp = (device const ushort*)(seg + 512u + j * 24u + q * 6u);
            const uint lo = cp[0], mid = cp[1], hi = cp[2];
            const uint4 codes = uint4(lo, (lo >> 12u) | (mid << 4u), (mid >> 8u) | (hi << 8u), hi >> 4u);
            float4 decoded[4];
            #pragma unroll
            for (uint b = 0; b < 4; ++b) decoded[b] = decode4(raw[b], codes[b], rec.y & 255u, esc, cursor);
            #pragma unroll
            for (uint c = 0; c < Width; ++c) {
                if (c >= p.count) continue;
                device const ushort4* x = (device const ushort4*)(inputs + p.offsets[c].input);
                #pragma unroll
                for (uint b = 0; b < 4; ++b) {
                    const ushort4 t = x[s * 128u + q * 32u + b * 8u + j];
                    acc[c] = fma(as_type<float4>(uint4(t) << 16u), decoded[b], acc[c]);
                }
            }
        }
    }
    #pragma unroll
    for (uint c = 0; c < Width; ++c) {
        if (c >= p.count) continue;
        float4 v = acc[c];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (j == 0u) {
            const float sum = (v.x + v.z) + (v.y + v.w);
            if (p.flags & 1u) ((device ushort*)(y16 + p.offsets[c].bf16))[row] = f32_to_bf16_rne(sum);
            if (p.flags & 2u) ((device float*)(y32 + p.offsets[c].f32))[row] = sum;
        }
    }
}

// The four values of decode4 as BF16 words.
inline ushort4 decode4_bf16(uint raw, uint codes, uint base, device const uint* esc, thread uint& cursor) {
    const uint wi = cursor >> 2, sh = (cursor & 3u) << 3u;
    const uint win = (esc[wi] >> sh) | ((esc[wi + 1u] << 1u) << (31u - sh));
    const uint4 code = (uint4(codes) >> uint4(0u, 3u, 6u, 9u)) & 7u;
    const bool4 is_exc = code == uint4(7u);
    const uint4 ex = select(uint4(0u), uint4(1u), is_exc);
    const uint4 before = uint4(0u, ex.x, ex.x + ex.y, ex.x + ex.y + ex.z);
    const uint4 exp8 = select(uint4(base) + code, (uint4(win) >> (before << 3u)) & 0xffu, is_exc);
    const uint4 rb = (uint4(raw) >> uint4(0u, 8u, 16u, 24u)) & 0xffu;
    cursor += before.w + ex.w;
    return ushort4(((rb & 0x80u) << 8u) | (exp8 << 7u) | (rb & 0x7fu));
}

inline float4 widen_bf16(ushort4 x) {
    return as_type<float4>(uint4(x) << 16u);
}

// One group of four rows (or columns) by 32 values of K, as in kernels_bf16_tiles.metal: eight
// lanes hold a row, and afterwards entry K holds that value of all four.
inline void store_transposed(threadgroup ushort4* tile, uint lane, ushort4 v) {
    threadgroup ushort* dst = (threadgroup ushort*)tile;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) dst[((lane & 7u) * 4u + i) * 4u + (lane >> 3u)] = v[i];
}

// Adds the partial sums at one residue distance. While a lane holds several outputs, the two
// lanes of a pair split them, so each addition runs once.
template <uint step>
inline void fold(thread float4 (&sums)[8], uint lane) {
    constexpr uint count = step / 4u;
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

// Five to eight columns by 8 rows a threadgroup. Eight lanes decode a row into threadgroup memory,
// where all 32 lanes read it, so a lane keeps one FMA chain an output instead of four a column.
// The chains, their order and the sums are those of project.
template <uint C>
inline void project_tiles(device const uchar* w, device const uint* esc, device const uchar* inputs,
                          device uchar* y16, device uchar* y32, constant F11ColumnsParams& p,
                          uint group, uint sg, uint lane,
                          threadgroup ushort4* weights, threadgroup ushort4* columns) {
    const uint first = group * 8u + sg * 4u, j = lane & 7u;
    // Rows past the end repeat the last one. They are computed and not written.
    const uint row = min(first + (lane >> 3u), p.rows - 1u);
    const uint column = min(sg * 4u + (lane >> 3u), C - 1u);
    const uint segments = p.k >> 9;
    const ulong pitch = ulong(segments) * 704ul;
    const uint4 rec = ((device const uint4*)(w + ulong(p.rows) * pitch))[row];
    uint cursor = uint(ulong(rec.x) - p.exception_base_sub);
    for (uint i = 0; i < j; ++i)
        cursor += (i < 3u ? (rec.y >> (8u * (i + 1u))) : (rec.z >> (8u * (i - 3u)))) & 255u;
    device const ushort4* x = (device const ushort4*)(inputs + p.offsets[column].input);

    float4 sums[8] = {};
    for (uint t = 0; t < segments * 4u; ++t) {
        device const uchar* seg = w + ulong(row) * pitch + ulong(t >> 2) * 704ul;
        const uint q = t & 3u;
        const uint4 raw = ((device const uint4*)seg)[q * 8u + j];
        device const ushort* cp = (device const ushort*)(seg + 512u + j * 24u + q * 6u);
        const uint lo = cp[0], mid = cp[1], hi = cp[2];
        const uint4 codes = uint4(lo, (lo >> 12u) | (mid << 4u), (mid >> 8u) | (hi << 8u), hi >> 4u);
        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            store_transposed(columns + (sg * 4u + b) * 32u, lane, x[t * 32u + b * 8u + j]);
            store_transposed(weights + (sg * 4u + b) * 32u, lane, decode4_bf16(raw[b], codes[b], rec.y & 255u, esc, cursor));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            const float4 a = widen_bf16(weights[(sg * 4u + b) * 32u + lane]);
            #pragma unroll
            for (uint g = 0; g < 2; ++g) {
                const float4 v = widen_bf16(columns[(g * 4u + b) * 32u + lane]);
                #pragma unroll
                for (uint i = 0; i < 4u && 4u * g + i < C; ++i)
                    sums[4u * g + i] = fma(float4(v[i]), a, sums[4u * g + i]);
            }
        }
        // The next step overwrites both tiles.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    fold<16>(sums, lane);
    fold<8>(sums, lane);
    fold<4>(sums, lane);
    fold<2>(sums, lane);
    fold<1>(sums, lane);
    const uint c = lane / 4u;
    if (lane % 4u != 0u || c >= C) return;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        if (first + i >= p.rows) continue;
        if (p.flags & 1u) ((device ushort*)(y16 + p.offsets[c].bf16))[first + i] = f32_to_bf16_rne(sums[0][i]);
        if (p.flags & 2u) ((device float*)(y32 + p.offsets[c].f32))[first + i] = sums[0][i];
    }
}

// Two to four columns, four rows a threadgroup.
kernel void gemv_f11_columns(device const uchar* w [[buffer(0)]],
                             device const uint* esc [[buffer(1)]],
                             device const uchar* inputs [[buffer(2)]],
                             device uchar* y16 [[buffer(3)]],
                             device uchar* y32 [[buffer(4)]],
                             constant F11ColumnsParams& p [[buffer(5)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    if (p.count == 2) project<2>(w, esc, inputs, y16, y32, p, group, lane);
    else if (p.count == 3) project<3>(w, esc, inputs, y16, y32, p, group, lane);
    else project<4>(w, esc, inputs, y16, y32, p, group, lane);
}

#define STBL_F11_TILES(NAME, C)                                                            \
kernel void NAME(device const uchar* w [[buffer(0)]],                                      \
                 device const uint* esc [[buffer(1)]],                                     \
                 device const uchar* inputs [[buffer(2)]],                                 \
                 device uchar* y16 [[buffer(3)]],                                          \
                 device uchar* y32 [[buffer(4)]],                                          \
                 constant F11ColumnsParams& p [[buffer(5)]],                               \
                 uint group [[threadgroup_position_in_grid]],                              \
                 uint sg [[simdgroup_index_in_threadgroup]],                               \
                 uint lane [[thread_index_in_simdgroup]]) {                                \
    threadgroup ushort4 weights[256];                                                      \
    threadgroup ushort4 columns[256];                                                      \
    project_tiles<C>(w, esc, inputs, y16, y32, p, group, sg, lane, weights, columns);      \
}

// Eight rows a threadgroup of two SIMD groups.
STBL_F11_TILES(gemv_f11_tiles_c5, 5)
STBL_F11_TILES(gemv_f11_tiles_c6, 6)
STBL_F11_TILES(gemv_f11_tiles_c7, 7)
STBL_F11_TILES(gemv_f11_tiles_c8, 8)
