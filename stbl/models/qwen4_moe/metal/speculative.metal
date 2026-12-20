// Auxiliary kernels only. The target's qualified projection order is unchanged.
#include <metal_stdlib>
using namespace metal;

inline float value(ushort x) { return as_type<float>(uint(x) << 16); }
inline ushort rounded(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x40u);
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

kernel void mtp_add(device const ushort *hidden [[buffer(0)]],
                    device const ushort *embedding [[buffer(1)]],
                    device ushort *out [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    out[i] = rounded(value(hidden[i]) + value(embedding[i % 2048]));
}

// Every copied state range is padded to 16 bytes.
kernel void save_state(device const uint4 *src [[buffer(0)]],
                       device uint4 *dst [[buffer(1)]],
                       constant uint &count [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < count) dst[i] = src[i];
}

// One SIMD group per vocabulary row. The two positions reuse every head
// weight. Each output retains all 32 chains and the 16,8,4,2,1 reduction.
kernel void verify_head(device const ushort *w [[buffer(0)]],
                        device const ushort *x [[buffer(1)]],
                        device const ushort *y [[buffer(2)]],
                        device ushort *first [[buffer(3)]],
                        device ushort *second [[buffer(4)]],
                        uint i [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint r = i / 32;
    float2 acc = 0;
    for (uint k = lane; k < 2048; k += 32) {
        float weight = value(w[r * 2048 + k]);
        acc = fma(float2(value(x[k]), value(y[k])), float2(weight), acc);
    }
    for (uint d = 16; d; d >>= 1) acc += simd_shuffle_xor(acc, d);
    if (!lane) {
        first[r] = rounded(acc.x);
        second[r] = rounded(acc.y);
    }
}
