// The gated residual for the positions of a forward or a prefill tile. All grids are
// exact multiples of 256 because the encoder checks the hidden width.
#include <metal_stdlib>
using namespace metal;

#pragma STDC FP_CONTRACT OFF

constant uint kStreams = 4u;
constant uint kGroup = 256u;

inline float unpack(ushort word) {
    return as_type<float>(uint(word) << 16u);
}

inline ushort to_bf16(float value) {
    const uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16u) | 0x40u);
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

inline float rounded(float value) { return unpack(to_bf16(value)); }

inline float sigmoid(float value) {
    return precise::divide(1.0f, 1.0f + precise::exp(-value));
}

struct NormParams {
    uint hidden, order;
    float inv_count, eps;
};

// Norms use the opposite shuffle order from GEMV. Each group owns one
// (position, stream) pair. Only the weights wrap at the stream count.
inline float lane_sum(float v) {
    for (ushort mask = 1; mask <= 16; mask <<= 1) v += simd_shuffle_xor(v, mask);
    return v;
}

#define QW_COLUMN_SUM(w) \
    (((w[0] + w[1]) + (w[2] + w[3])) + ((w[4] + w[5]) + (w[6] + w[7])))

inline float inverse_rms(float total, constant NormParams &p, device float *trace, uint group, uint t) {
    const float mean = total * p.inv_count;
    const float r = rsqrt(mean + p.eps);
    if (t == 0u) {
        trace[2u * group] = total;
        trace[2u * group + 1u] = r;
    }
    return r;
}

inline ushort normalized(ushort x, float r, ushort weight) {
    const float scaled = unpack(x) * r;
    const float gain = 1.0f + unpack(weight);
    return to_bf16(scaled * gain);
}

kernel void qw_hc_norm_columns(device const ushort *x [[buffer(0)]],
                               device const ushort *w [[buffer(1)]],
                               device ushort *n [[buffer(2)]],
                               device float *trace [[buffer(3)]],
                               constant NormParams &p [[buffer(4)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint t = sg * 32u + lane;
    const uint base = group * p.hidden;
    const uint weight = (group % kStreams) * p.hidden;
    const uint pack = p.order == 0u ? 1u : 8u;
    threadgroup float warp[8];
    float sum = 0.0f;
    for (uint first = t * pack; first < p.hidden; first += kGroup * pack) {
        for (uint e = 0; e < pack; ++e) {
            const float v = unpack(x[base + first + e]);
            const float sq = v * v;
            sum = sum + sq;
        }
    }
    sum = lane_sum(sum);
    if (lane == 0u) warp[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = inverse_rms(QW_COLUMN_SUM(warp), p, trace, group, t);
    for (uint c = t; c < p.hidden; c += kGroup) {
        n[base + c] = normalized(x[base + c], r, w[weight + c]);
    }
}

struct MixParams {
    uint hidden, inject;
};

kernel void qw_hc_mix_columns(device const ushort *n [[buffer(0)]],
                              device const ushort *gate [[buffer(1)]],
                              device const ushort *inject [[buffer(2)]],
                              device ushort *x [[buffer(3)]],
                              device ushort *inj [[buffer(4)]],
                              device float *sig [[buffer(5)]],
                              constant MixParams &p [[buffer(6)]],
                              uint i [[thread_position_in_grid]]) {
    const uint pos = i / p.hidden, c = i % p.hidden;
    const uint all = kStreams * p.hidden;
    const uint trace = pos * (all + kStreams);
    if (p.inject && c < kStreams) {
        const uint j = pos * kStreams + c;
        const float s = sigmoid(rounded(unpack(inject[j]) * 0.25f));
        sig[trace + all + c] = s;
        inj[j] = to_bf16(2.0f * rounded(s));
    }
    float total = 0.0f;
    for (uint stream = 0; stream < kStreams; ++stream) {
        const uint j = stream * p.hidden + c;
        const float s = sigmoid(unpack(gate[pos * all + j]));
        sig[trace + j] = s;
        const float term = rounded(rounded(s) * unpack(n[pos * all + j]));
        total = total + term;
    }
    x[i] = to_bf16(total * 0.25f);
}

inline ushort write_back(ushort x, ushort o, float scale) {
    const float add = rounded(unpack(o) * scale);
    return to_bf16(unpack(x) + add);
}

kernel void qw_hc_combine_columns(device const ushort *x [[buffer(0)]],
                                  device const ushort *o [[buffer(1)]],
                                  device const ushort *inj [[buffer(2)]],
                                  device ushort *out [[buffer(3)]],
                                  constant uint &hidden [[buffer(4)]],
                                  uint i [[thread_position_in_grid]]) {
    const uint group = i / hidden;
    const uint j = (group / kStreams) * hidden + i % hidden;
    out[i] = write_back(x[i], o[j], unpack(inj[group]));
}

kernel void qw_hc_combine_norm_columns(device const ushort *x [[buffer(0)]],
                                       device const ushort *o [[buffer(1)]],
                                       device const ushort *inj [[buffer(2)]],
                                       device const ushort *w [[buffer(3)]],
                                       device ushort *out [[buffer(4)]],
                                       device ushort *n [[buffer(5)]],
                                       device float *trace [[buffer(6)]],
                                       constant NormParams &p [[buffer(7)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint t = sg * 32u + lane;
    const uint base = group * p.hidden;
    const uint input = (group / kStreams) * p.hidden;
    const uint weight = (group % kStreams) * p.hidden;
    const float scale = unpack(inj[group]);
    threadgroup float warp[8];
    float sum = 0.0f;
    for (uint first = t * 8u; first < p.hidden; first += kGroup * 8u) {
        for (uint e = 0; e < 8u; ++e) {
            const uint c = first + e;
            const ushort word = write_back(x[base + c], o[input + c], scale);
            out[base + c] = word;
            const float v = unpack(word);
            const float sq = v * v;
            sum = sum + sq;
        }
    }
    sum = lane_sum(sum);
    if (lane == 0u) warp[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = inverse_rms(QW_COLUMN_SUM(warp), p, trace, group, t);
    // Recompute each thread's own packs as in the single-position kernel.
    for (uint first = t * 8u; first < p.hidden; first += kGroup * 8u) {
        for (uint e = 0; e < 8u; ++e) {
            const uint c = first + e;
            const ushort word = write_back(x[base + c], o[input + c], scale);
            n[base + c] = normalized(word, r, w[weight + c]);
        }
    }
}
