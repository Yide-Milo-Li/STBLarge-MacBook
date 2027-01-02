// BF16 projections of 2 to 8 and of 16 columns that read each weight once: `lanes` for 2 to 4 columns,
// `tile8` for 5 to 8, `tile16` for 16. encode_projection_columns uses them where they beat one projection a
// column, and for 16 two of eight.
//
// Every kernel keeps the order of gemv_bf16_ref for each output: 32 FMA chains by column
// residue, added in pairs at residue distances 16, 8, 4, 2 and 1, then one rounding to BF16.

#include <metal_stdlib>
using namespace metal;

// A multiply and an add are fused only where fma() is written.
#pragma STDC FP_CONTRACT OFF

struct TileParams {
    uint rows, k;
};

inline ushort f32_to_bf16_rne(float x) {
    const uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x0040u);
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float4 widen_bf16(ushort4 x) {
    return float4(as_type<bfloat4>(x));
}

// One group of four rows (or columns) by 32 values of K. Eight lanes hold a row, four adjacent
// values each. Afterwards entry K holds that value of all four rows, and lane l can load the
// entry of residue l.
inline void store_transposed(threadgroup ushort4* tile, uint lane, ushort4 v) {
    threadgroup ushort* dst = (threadgroup ushort*)tile;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) dst[((lane & 7u) * 4u + i) * 4u + (lane >> 3u)] = v[i];
}

// Adds the partial sums of N outputs at one residue distance. While a lane holds several outputs, the two
// lanes of a pair split them, so each addition runs once.
template <uint N, uint step>
inline void fold(thread float4 (&sums)[N], uint lane) {
    constexpr uint count = N * step / 32u;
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

// C columns, at most 4 S, on a threadgroup of S SIMD groups. Each computes four rows, for which a lane
// keeps 4 S sums. Each step stages 128 values of K of the weights and of the inputs in threadgroup
// memory. The second barrier keeps the next step from overwriting a tile in use.
template <uint C, uint S>
inline void project_tiles(device const ushort4* w, device const ushort4* x, device ushort* y,
                          constant TileParams& p, uint group, uint sg, uint lane,
                          threadgroup ushort4* weights, threadgroup ushort4* inputs) {
    constexpr uint N = 4u * S;
    const uint first = group * N + sg * 4u;
    // Rows past the end repeat the last one. They are computed and not written.
    const uint row = min(first + (lane >> 3u), p.rows - 1u);
    const uint column = min(sg * 4u + (lane >> 3u), C - 1u);
    const uint pitch = p.k / 4u, tiles = p.k / 128u;
    float4 sums[N] = {};
    for (uint t = 0; t < tiles; ++t) {
        const uint at = t * 32u + (lane & 7u);
        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            store_transposed(inputs + (sg * 4u + b) * 32u, lane, x[column * pitch + at + b * 8u]);
            store_transposed(weights + (sg * 4u + b) * 32u, lane, w[row * pitch + at + b * 8u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint b = 0; b < 4; ++b) {
            const float4 a = widen_bf16(weights[(sg * 4u + b) * 32u + lane]);
            #pragma unroll
            for (uint g = 0; g < S; ++g) {
                const float4 v = widen_bf16(inputs[(g * 4u + b) * 32u + lane]);
                #pragma unroll
                for (uint i = 0; i < 4u && 4u * g + i < C; ++i)
                    sums[4u * g + i] = fma(float4(v[i]), a, sums[4u * g + i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    fold<N, 16>(sums, lane);
    fold<N, 8>(sums, lane);
    fold<N, 4>(sums, lane);
    fold<N, 2>(sums, lane);
    fold<N, 1>(sums, lane);
    const uint c = lane / (8u / S);
    if (lane % (8u / S) != 0u || c >= C) return;
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        if (first + i < p.rows) y[c * p.rows + first + i] = f32_to_bf16_rne(sums[0][i]);
}

// Eight lanes a row, four chains a lane and column, straight from the device buffers. No
// threadgroup memory and no barrier, at the price of one input load for every weight load and
// column.
template <uint C>
inline void project_lanes(device const ushort4* w, device const ushort4* x, device ushort* y,
                          constant TileParams& p, uint group, uint sg, uint lane) {
    // No lane leaves early: rows past the end repeat the last one, as in project_tiles.
    const uint out = group * 8u + sg * 4u + (lane >> 3u), j = lane & 7u;
    const uint row = min(out, p.rows - 1u);
    const uint pitch = p.k / 4u;
    float4 sums[C] = {};
    for (uint i = j; i < pitch; i += 8u) {
        const float4 a = widen_bf16(w[row * pitch + i]);
        #pragma unroll
        for (uint c = 0; c < C; ++c) sums[c] = fma(widen_bf16(x[c * pitch + i]), a, sums[c]);
    }
    #pragma unroll
    for (uint c = 0; c < C; ++c) {
        float4 v = sums[c];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (j == 0u && out < p.rows) y[c * p.rows + out] = f32_to_bf16_rne((v.x + v.z) + (v.y + v.w));
    }
}

#define STBL_TILES(NAME, C, S)                                                             \
kernel void NAME(device const ushort4* w [[buffer(0)]],                                   \
                 device const ushort4* x [[buffer(1)]],                                   \
                 device ushort* y [[buffer(2)]],                                          \
                 constant TileParams& p [[buffer(3)]],                                    \
                 uint group [[threadgroup_position_in_grid]],                             \
                 uint sg [[simdgroup_index_in_threadgroup]],                              \
                 uint lane [[thread_index_in_simdgroup]]) {                               \
    threadgroup ushort4 weights[128 * (S)];                                               \
    threadgroup ushort4 inputs[128 * (S)];                                                \
    project_tiles<C, S>(w, x, y, p, group, sg, lane, weights, inputs);                    \
}

#define STBL_LANES(NAME, C)                                                                \
kernel void NAME(device const ushort4* w [[buffer(0)]],                                   \
                 device const ushort4* x [[buffer(1)]],                                   \
                 device ushort* y [[buffer(2)]],                                          \
                 constant TileParams& p [[buffer(3)]],                                    \
                 uint group [[threadgroup_position_in_grid]],                             \
                 uint sg [[simdgroup_index_in_threadgroup]],                              \
                 uint lane [[thread_index_in_simdgroup]]) {                               \
    project_lanes<C>(w, x, y, p, group, sg, lane);                                        \
}

STBL_LANES(gemv_bf16_lanes_c2, 2)
STBL_LANES(gemv_bf16_lanes_c3, 3)
STBL_LANES(gemv_bf16_lanes_c4, 4)

STBL_TILES(gemv_bf16_tile8_c5, 5, 2)
STBL_TILES(gemv_bf16_tile8_c6, 6, 2)
STBL_TILES(gemv_bf16_tile8_c7, 7, 2)
STBL_TILES(gemv_bf16_tile8_c8, 8, 2)
STBL_TILES(gemv_bf16_tile16_c16, 16, 4)
