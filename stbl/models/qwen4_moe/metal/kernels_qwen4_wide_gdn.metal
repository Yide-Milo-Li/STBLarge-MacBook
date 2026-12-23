#include <metal_stdlib>
using namespace metal;

#pragma STDC FP_CONTRACT OFF

kernel void qw_wide_gdn_copy(device const ushort *src [[buffer(0)]],
                             device ushort *dst [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    dst[i] = src[i];
}

struct WideGdnParams {
    uint rows, k, positions, trace;
};

inline float widen(ushort word) {
    return as_type<float>(uint(word) << 16u);
}

inline ushort round_bf16(float x) {
    const uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16u) | 0x40u);
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

inline float reduce_row(float v) {
    for (ushort mask = 16; mask; mask >>= 1) v += simd_shuffle_xor(v, mask);
    return v;
}

// One SIMD group owns two rows by N positions. Each input feeds both
// rows and each weight feeds all active positions. Lane i keeps the
// single-column FMA chain for K indices congruent to i modulo 32.
template <uint N>
inline void project_wide(device const ushort *w, device const ushort *x, device ushort *y,
                         device float *sums, device uint *width, constant WideGdnParams &p, uint row, uint lane) {
    if (row == 0 && lane == 0) width[0] = N;
    float a[N] = {}, b[N] = {};
    for (uint i = lane; i < p.k; i += 32u) {
        const float w0 = widen(w[row * p.k + i]);
        const float w1 = widen(w[(row + 1u) * p.k + i]);
        #pragma unroll
        for (uint c = 0; c < N; ++c) {
            if (c < p.positions) {
                const float v = widen(x[c * p.k + i]);
                a[c] = fma(v, w0, a[c]);
                b[c] = fma(v, w1, b[c]);
            }
        }
    }
    #pragma unroll
    for (uint c = 0; c < N; ++c) {
        if (c < p.positions) {
            const float y0 = reduce_row(a[c]);
            const float y1 = reduce_row(b[c]);
            if (lane == 0) {
                const uint j = c * p.rows + row;
                if (p.trace) {
                    sums[j] = y0;
                    sums[j + 1u] = y1;
                }
                y[j] = round_bf16(y0);
                y[j + 1u] = round_bf16(y1);
            }
        }
    }
}

#define WIDE_GDN_ENTRY(NAME, N)                                                     \
kernel void NAME(device const ushort *w [[buffer(0)]],                              \
                 device const ushort *x [[buffer(1)]],                              \
                 device ushort *y [[buffer(2)]],                                    \
                 device float *sums [[buffer(3)]],                                  \
                 device uint *width [[buffer(4)]],                                  \
                 constant WideGdnParams &p [[buffer(5)]],                           \
                 uint group [[threadgroup_position_in_grid]],                       \
                 uint sg [[simdgroup_index_in_threadgroup]],                        \
                 uint lane [[thread_index_in_simdgroup]]) {                         \
    project_wide<N>(w, x, y, sums, width, p, group * 8u + sg * 2u, lane);           \
}

WIDE_GDN_ENTRY(qw_wide_gdn_8, 8)
WIDE_GDN_ENTRY(qw_wide_gdn_16, 16)
WIDE_GDN_ENTRY(qw_wide_gdn_32, 32)
