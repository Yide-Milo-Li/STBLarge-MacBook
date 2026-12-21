#include <metal_stdlib>
using namespace metal;

#pragma STDC FP_CONTRACT OFF

struct ColumnParams {
    uint rows, k, columns;
};

// Each SIMD group owns a row. A lane reads the weight once for the whole
// forward and keeps the same residue chain as a single BF16 projection.
kernel void gemv_bf16_columns(device const ushort *w [[buffer(0)]],
                              device const ushort *x [[buffer(1)]],
                              device ushort *y [[buffer(2)]],
                              constant ColumnParams &p [[buffer(3)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 4u + sg;
    if (row >= p.rows) return;
    float acc[8] = {};
    for (uint i = lane; i < p.k; i += 32u) {
        const float a = as_type<float>(uint(w[row * p.k + i]) << 16u);
        for (uint c = 0; c < p.columns; ++c) {
            const float b = as_type<float>(uint(x[c * p.k + i]) << 16u);
            acc[c] = fma(b, a, acc[c]);
        }
    }
    for (uint c = 0; c < p.columns; ++c) {
        float v = acc[c];
        for (ushort mask = 16; mask; mask >>= 1) v += simd_shuffle_xor(v, mask);
        if (lane == 0) {
            const uint bits = as_type<uint>(v);
            y[c * p.rows + row] = (bits & 0x7fffffffu) > 0x7f800000u
                ? ushort((bits >> 16u) | 0x40u)
                : ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
        }
    }
}
