// Only the layer prefill span uses position-major ranks. All four pointers
// start at the first requested position, with down at its first down vector.
#include <metal_stdlib>
using namespace metal;

struct PrefillReduceParams {
    ulong rank_stride_elems;
    uint dim, rows, top_k, gate_stride_elems;
    float weights[64 * 8];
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

kernel void qw_prefill_reduce(device const ushort* down [[buffer(0)]],
                              device const ushort* gate [[buffer(1)]],
                              device const ushort* shared [[buffer(2)]],
                              device ushort* out [[buffer(3)]],
                              constant PrefillReduceParams& p [[buffer(4)]],
                              uint tid [[thread_position_in_grid]]) {
    const uint row = tid / p.dim;
    if (row >= p.rows) return;
    const uint col = tid % p.dim;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint t = 0u; t < p.top_k; ++t) {
        const uint rank = row * p.top_k + t;
        const float y = bf16_to_f32(down[ulong(rank) * p.rank_stride_elems + col]);
        const float w = bf16_to_f32(f32_to_bf16_rne(p.weights[rank]));
        const ushort term_b = f32_to_bf16_rne(y * w);
        acc[t & 3u] = acc[t & 3u] + bf16_to_f32(term_b);
    }
    float v = acc[0];
    v = v + acc[1];
    v = v + acc[2];
    v = v + acc[3];
    // Preserve the BF16 store/load between weighted_sum_bf16_view and moe_combine_bf16_view.
    const float routed = bf16_to_f32(f32_to_bf16_rne(v));
    const float s = bf16_to_f32(gate[row * p.gate_stride_elems]);
    const float sig_raw = precise::divide(1.0f, 1.0f + precise::exp(-s));
    const float sig = bf16_to_f32(f32_to_bf16_rne(sig_raw));
    const ushort gated_b = f32_to_bf16_rne(sig * bf16_to_f32(shared[tid]));
    out[tid] = f32_to_bf16_rne(routed + bf16_to_f32(gated_b));
}
