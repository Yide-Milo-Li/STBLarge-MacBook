// Standalone expert projection. This directory is outside the install shader list.
#include <metal_stdlib>
using namespace metal;

#pragma STDC FP_CONTRACT OFF

struct WideF11Column { ulong input, bf16, f32; };
struct WideF11Params {
    ulong exception_base_sub;
    uint rows, k, count, flags;
    WideF11Column offsets[64];
};

// Each group of four codes consumes zero to four consecutive exponent
// bytes. Both aligned reads are covered by the dispatcher's exception guard.
inline ushort4 unpack4(uint raw, uint codes, uint base, device const uint *esc, thread ulong &cursor) {
    const ulong word = cursor >> 2u;
    const uint shift = uint(cursor & 3ul) * 8u;
    const uint window = (esc[word] >> shift) | ((esc[word + 1u] << 1u) << (31u - shift));
    ushort4 bits;
    uint used = 0;
    #pragma unroll
    for (uint m = 0; m < 4; ++m) {
        const uint byte = (raw >> (8u * m)) & 255u;
        const uint code = (codes >> (3u * m)) & 7u;
        const uint e = code == 7u ? (window >> (8u * used)) & 255u : base + code;
        used += uint(code == 7u);
        bits[m] = ushort(((byte & 128u) << 8u) | (e << 7u) | (byte & 127u));
    }
    cursor += used;
    return bits;
}

inline float4 widen4(const ushort4 words) {
    float4 values;
    #pragma unroll
    for (uint m = 0; m < 4; ++m) values[m] = as_type<float>(uint(words[m]) << 16u);
    return values;
}

inline ushort round_bf16(float x) {
    const uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16u) | 0x40u);
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

kernel void qw_wide_f11(device const uchar *w [[buffer(0)]],
                        device const uint *esc [[buffer(1)]],
                        device const uchar *inputs [[buffer(2)]],
                        device uchar *y16 [[buffer(3)]],
                        device uchar *y32 [[buffer(4)]],
                        device uint *selected [[buffer(5)]],
                        constant WideF11Params &p [[buffer(6)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint groups [[simdgroups_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    // Four rows of at most 2048 BF16 words. SIMD group zero decodes the
    // panel once. Each of the 2, 4 or 8 SIMD groups consumes eight columns.
    threadgroup ushort4 panel[2048];
    const uint row = group * 4u + (lane >> 3u), j = lane & 7u;
    if (sg == 0u) {
        if (group == 0u && lane == 0u) *selected = groups * 8u;
        const uint segments = p.k / 512u, pitch = segments * 704u;
        device const uchar *record = w + p.rows * pitch + row * 16u;
        ulong cursor = ulong(*(device const uint *)record) - p.exception_base_sub;
        for (uint i = 0; i < j; ++i) cursor += record[5u + i];
        for (uint s = 0; s < segments; ++s) {
            device const uchar *seg = w + row * pitch + s * 704u;
            for (uint q = 0; q < 4; ++q) {
                device const uint *raw = (device const uint *)seg + (q * 8u + j) * 4u;
                device const ushort *cp = (device const ushort *)(seg + 512u + j * 24u + q * 6u);
                const uint a = cp[0], b = cp[1], c = cp[2];
                const uint codes[4] = {a, (a >> 12u) | (b << 4u), (b >> 8u) | (c << 8u), c >> 4u};
                #pragma unroll
                for (uint t = 0; t < 4; ++t) {
                    const uint block = s * 16u + q * 4u + t;
                    panel[block * 32u + lane] = unpack4(raw[t], codes[t], record[4], esc, cursor);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Even inactive groups reach the barrier. No inactive column dereferences
    // an offset. The four chains cover K residues 4*j through 4*j+3.
    const uint first = sg * 8u;
    if (first >= p.count) return;
    float4 acc[8] = {};
    for (uint block = 0; block < p.k / 32u; ++block) {
        const float4 weight = widen4(panel[block * 32u + lane]);
        #pragma unroll
        for (uint t = 0; t < 8; ++t) {
            const uint col = first + t;
            if (col >= p.count) continue;
            device const ushort4 *x = (device const ushort4 *)(inputs + p.offsets[col].input);
            acc[t] = fma(widen4(x[block * 8u + j]), weight, acc[t]);
        }
    }
    #pragma unroll
    for (uint t = 0; t < 8; ++t) {
        const uint col = first + t;
        if (col >= p.count) continue;
        float4 v = acc[t];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (j == 0u) {
            const float sum = (v[0] + v[2]) + (v[1] + v[3]);
            if (p.flags & 1u) ((device ushort *)(y16 + p.offsets[col].bf16))[row] = round_bf16(sum);
            if (p.flags & 2u) ((device float *)(y32 + p.offsets[col].f32))[row] = sum;
        }
    }
}
