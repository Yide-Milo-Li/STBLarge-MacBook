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

// The four-value decoder from throughput.metal. The binding validator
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

kernel void gemv_f11_columns(device const uchar* w [[buffer(0)]],
                             device const uint* esc [[buffer(1)]],
                             device const uchar* inputs [[buffer(2)]],
                             device uchar* y16 [[buffer(3)]],
                             device uchar* y32 [[buffer(4)]],
                             constant F11ColumnsParams& p [[buffer(5)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    if (p.count == 2) project<2>(w, esc, inputs, y16, y32, p, group, lane);
    else if (p.count <= 4) project<4>(w, esc, inputs, y16, y32, p, group, lane);
    else project<8>(w, esc, inputs, y16, y32, p, group, lane);
}
