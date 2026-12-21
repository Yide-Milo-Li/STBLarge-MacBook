// Additional dense kernels for decode. Dispatcher::load_library compiles this file
// as an auxiliary library with its own hash, so kernels.metal and its qualification stay as
// they are. encode_kernel binds every buffer at its slice's offset: the pointers below start
// at the data.

#include <metal_stdlib>
using namespace metal;

// A multiply and an add are fused only where fma() is written.
#pragma STDC FP_CONTRACT OFF

struct GemvRowsParams {
    uint rows;
    uint k;  // a multiple of 32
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

inline float4 bf16_to_f32(ushort4 b) {
    return float4(bf16_to_f32(b.x), bf16_to_f32(b.y), bf16_to_f32(b.z), bf16_to_f32(b.w));
}

// Row r of W times x in the order of gemv_bf16_k_view and gemv_bf16_ref: 32 accumulators by
// column residue, each an FMA chain over its columns in increasing order, then added in pairs
// at residue distances 16, 8, 4, 2 and 1. acc[j] holds residues 4 j .. 4 j + 3.
inline float gemv_row(device const ushort *w, device const ushort *x, uint r, uint k) {
    device const ushort4 *row = (device const ushort4 *)(w + ulong(r) * ulong(k));
    device const ushort4 *x4 = (device const ushort4 *)x;
    float4 acc[8];
    for (uint j = 0u; j < 8u; ++j) {
        acc[j] = float4(0.0f);
    }
    const uint segs = k >> 5;
    for (uint s = 0u; s < segs; ++s) {
        for (uint j = 0u; j < 8u; ++j) {
            const uint i = 8u * s + j;
            acc[j] = fma(bf16_to_f32(x4[i]), bf16_to_f32(row[i]), acc[j]);
        }
    }
    const float4 even = (acc[0] + acc[4]) + (acc[2] + acc[6]);
    const float4 odd = (acc[1] + acc[5]) + (acc[3] + acc[7]);
    const float4 v = even + odd;
    return (v.x + v.z) + (v.y + v.w);
}

// y = B(W x), one thread a row. For any number of rows, where gemv_bf16_k_view needs k >= 512
// and whole groups of four rows.
kernel void gemv_bf16_rows(device const ushort *w [[buffer(0)]],
                           device const ushort *x [[buffer(1)]],
                           device ushort *y_bf16 [[buffer(2)]],
                           constant GemvRowsParams &p [[buffer(3)]],
                           uint r [[thread_position_in_grid]]) {
    if (r >= p.rows) {
        return;
    }
    y_bf16[r] = f32_to_bf16_rne(gemv_row(w, x, r, p.k));
}

// The same with the FP32 sums before their rounding.
kernel void gemv_bf16_rows_f32(device const ushort *w [[buffer(0)]],
                               device const ushort *x [[buffer(1)]],
                               device ushort *y_bf16 [[buffer(2)]],
                               device float *y_f32 [[buffer(3)]],
                               constant GemvRowsParams &p [[buffer(4)]],
                               uint r [[thread_position_in_grid]]) {
    if (r >= p.rows) {
        return;
    }
    const float y = gemv_row(w, x, r, p.k);
    y_f32[r] = y;
    y_bf16[r] = f32_to_bf16_rne(y);
}

// Each half of a 32-lane SIMD group owns a row. Lane j keeps the FMA chains
// for column residues 2*j and 2*j+1 in registers. The four shuffles then add
// at residue distances 16, 8, 4 and 2, followed by the final distance of 1.
// The two halves never exchange values. No threadgroup tile or barrier is needed.
template <uint Unroll>
inline void gemv_pairs(device const ushort2 *w, device const ushort2 *x, device ushort *y,
                       constant GemvRowsParams &p, uint tid) {
    const uint row = tid / 16u, lane = tid % 16u;
    if (row >= p.rows) return;
    const uint pairs = p.k / 2u;
    device const ushort2 *a = w + row * pairs + lane;
    float2 acc = float2(0.0f);
    #pragma unroll(Unroll)
    for (uint i = 0u; i < pairs; i += 16u) {
        const float2 input = as_type<float2>(uint2(x[i + lane]) << 16u);
        const float2 weight = as_type<float2>(uint2(a[i]) << 16u);
        acc = fma(input, weight, acc);
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lane == 0u) y[row] = f32_to_bf16_rne(acc.x + acc.y);
}

kernel void gemv_bf16_pairs(device const ushort2 *w [[buffer(0)]],
                            device const ushort2 *x [[buffer(1)]],
                            device ushort *y [[buffer(2)]],
                            constant GemvRowsParams &p [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
    gemv_pairs<16>(w, x, y, p, tid);
}

kernel void gemv_bf16_pairs_short(device const ushort2 *w [[buffer(0)]],
                                  device const ushort2 *x [[buffer(1)]],
                                  device ushort *y [[buffer(2)]],
                                  constant GemvRowsParams &p [[buffer(3)]],
                                  uint tid [[thread_position_in_grid]]) {
    gemv_pairs<4>(w, x, y, p, tid);
}
