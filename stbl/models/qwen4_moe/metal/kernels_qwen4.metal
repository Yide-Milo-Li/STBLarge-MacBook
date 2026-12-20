// Qwen4's dense kernels outside the MoE sublayer, in the operation order and with the
// rounding points of the ordered host reference (reference/dense_ref.h). Dispatcher::load_library
// compiles this file as an auxiliary library with its own hash. encode_kernel binds every
// buffer at its slice's offset: the pointers below start at the data.
//
// B(x) is rounding to BF16, ties to even. Vectors are BF16 words unless a comment says FP32.
// The FP32 values a kernel traces are what docs/metal/numerical-contract.md compares by
// distance: the device's rsqrt and exp need not be the host's.

#include <metal_stdlib>
using namespace metal;

// A multiply and an add are fused only where fma() is written. qw_contract_probe checks that
// the compiler honors this; no kernel below also relies on it within one statement.
#pragma STDC FP_CONTRACT OFF

#define QW_STREAMS 4u
#define QW_GROUP 256u  // threads of a grouped norm: eight SIMD-groups of 32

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

inline float bf16_round(float x) {
    return bf16_to_f32(f32_to_bf16_rne(x));
}

inline float sigmoid_precise(float x) {
    return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

// The sum of a SIMD-group's 32 values by pairing lanes i and i ^ 1, then i ^ 2, 4, 8 and 16:
// tree_sum32 of the reference. Every lane returns the sum.
inline float simd_tree_sum(float v) {
    v = v + simd_shuffle_xor(v, ushort(1));
    v = v + simd_shuffle_xor(v, ushort(2));
    v = v + simd_shuffle_xor(v, ushort(4));
    v = v + simd_shuffle_xor(v, ushort(8));
    v = v + simd_shuffle_xor(v, ushort(16));
    return v;
}

// The eight SIMD-group sums of a group of 256 threads, added as block_sum of the reference
// adds them. Its two further additions of +0 change no sum of squares and are left out.
#define QW_GROUP_SUM(warp) \
    (((warp[0] + warp[1]) + (warp[2] + warp[3])) + ((warp[4] + warp[5]) + (warp[6] + warp[7])))

struct HcNormParams {
    uint hidden;      // values of one stream, a multiple of 256
    uint order;       // 0: thread t sums columns t, t + 256, ... 1: packs of eight columns
    float inv_count;  // fp32(1 / hidden)
    float eps;
};

// The grouped (1 + w) RMSNorm of the four streams: one threadgroup of 256 a stream.
//   n[s][c] = B((x[s][c] * r_s) * (1 + w[s][c])), r_s = rsqrt(sum_s * inv_count + eps)
// trace takes sum_s and r_s of every stream (FP32, [streams][2]).
kernel void qw_hc_norm(device const ushort *x [[buffer(0)]],
                       device const ushort *w [[buffer(1)]],
                       device ushort *n [[buffer(2)]],
                       device float *trace [[buffer(3)]],
                       constant HcNormParams &p [[buffer(4)]],
                       uint stream [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint t = sg * 32u + lane;
    const uint base = stream * p.hidden;
    threadgroup float warp[8];

    float sum = 0.0f;
    if (p.order == 0u) {
        for (uint c = t; c < p.hidden; c += QW_GROUP) {
            const float v = bf16_to_f32(x[base + c]);
            const float sq = v * v;
            sum = sum + sq;
        }
    } else {
        const uint packs = p.hidden >> 3;
        for (uint q = t; q < packs; q += QW_GROUP) {
            for (uint e = 0u; e < 8u; ++e) {
                const float v = bf16_to_f32(x[base + 8u * q + e]);
                const float sq = v * v;
                sum = sum + sq;
            }
        }
    }
    sum = simd_tree_sum(sum);
    if (lane == 0u) {
        warp[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = QW_GROUP_SUM(warp);
    const float mean = total * p.inv_count;
    const float r = rsqrt(mean + p.eps);
    if (t == 0u) {
        trace[2u * stream] = total;
        trace[2u * stream + 1u] = r;
    }
    for (uint c = t; c < p.hidden; c += QW_GROUP) {
        const float scaled = bf16_to_f32(x[base + c]) * r;
        const float gain = 1.0f + bf16_to_f32(w[base + c]);
        n[base + c] = f32_to_bf16_rne(scaled * gain);
    }
}

// The low-rank activation, one thread a value: act[i] = B(silu(B(down[i] / 4))).
// silu takes the FP32 values before the last rounding.
kernel void qw_lowrank_act(device const ushort *down [[buffer(0)]],
                           device ushort *act [[buffer(1)]],
                           device float *silu [[buffer(2)]],
                           constant uint &count [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= count) {
        return;
    }
    const float v = bf16_round(bf16_to_f32(down[i]) * 0.25f);
    const float s = precise::divide(v, 1.0f + precise::exp(-v));
    silu[i] = s;
    act[i] = f32_to_bf16_rne(s);
}

struct HcMixParams {
    uint hidden;
    uint flags;  // 1: with the inject vector
};

// The mix of the four normed streams, one thread a column:
//   x[c] = B((((0 + t0) + t1) + t2 + t3) / 4), t_s = B(B(sigmoid(gate[s][c])) * n[s][c])
// With flag 1 also inj[s] = B(2 * B(sigmoid(B(inject[s] / 4)))); inject and inj are untouched
// without it. sig takes the FP32 sigmoids: [streams][hidden] of the gate, then [streams] of
// the inject vector.
kernel void qw_hc_mix(device const ushort *n [[buffer(0)]],
                      device const ushort *gate [[buffer(1)]],
                      device const ushort *inject [[buffer(2)]],
                      device ushort *x [[buffer(3)]],
                      device ushort *inj [[buffer(4)]],
                      device float *sig [[buffer(5)]],
                      constant HcMixParams &p [[buffer(6)]],
                      uint c [[thread_position_in_grid]]) {
    if (c >= p.hidden) {
        return;
    }
    if ((p.flags & 1u) != 0u && c < QW_STREAMS) {
        const float s = sigmoid_precise(bf16_round(bf16_to_f32(inject[c]) * 0.25f));
        sig[QW_STREAMS * p.hidden + c] = s;
        inj[c] = f32_to_bf16_rne(2.0f * bf16_round(s));
    }
    float total = 0.0f;
    for (uint s = 0u; s < QW_STREAMS; ++s) {
        const uint i = s * p.hidden + c;
        const float sg = sigmoid_precise(bf16_to_f32(gate[i]));
        sig[i] = sg;
        const float term = bf16_round(bf16_round(sg) * bf16_to_f32(n[i]));
        total = total + term;
    }
    x[c] = f32_to_bf16_rne(total * 0.25f);
}

// One element of the write-back: B(x + B(o * inj)).
inline ushort hc_write_back(ushort x, ushort o, float inj) {
    const float add = bf16_round(bf16_to_f32(o) * inj);
    return f32_to_bf16_rne(bf16_to_f32(x) + add);
}

// The write-back of a sublayer's output o into the four streams, one thread an element:
// out[s][c] = B(x[s][c] + B(o[c] * inj[s])).
kernel void qw_hc_combine(device const ushort *x [[buffer(0)]],
                          device const ushort *o [[buffer(1)]],
                          device const ushort *inj [[buffer(2)]],
                          device ushort *out [[buffer(3)]],
                          constant uint &hidden [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= QW_STREAMS * hidden) {
        return;
    }
    const uint s = i / hidden;
    out[i] = hc_write_back(x[i], o[i - s * hidden], bf16_to_f32(inj[s]));
}

// qw_hc_combine and the next site's qw_hc_norm in one dispatch: thread t writes back and
// squares the eight columns of pack t, then those of pack t + 256, which is order 1 of
// qw_hc_norm. p.order is not read.
kernel void qw_hc_combine_norm(device const ushort *x [[buffer(0)]],
                               device const ushort *o [[buffer(1)]],
                               device const ushort *inj [[buffer(2)]],
                               device const ushort *w [[buffer(3)]],
                               device ushort *out [[buffer(4)]],
                               device ushort *n [[buffer(5)]],
                               device float *trace [[buffer(6)]],
                               constant HcNormParams &p [[buffer(7)]],
                               uint stream [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint t = sg * 32u + lane;
    const uint base = stream * p.hidden;
    const uint packs = p.hidden >> 3;
    const float scale = bf16_to_f32(inj[stream]);
    threadgroup float warp[8];

    float sum = 0.0f;
    for (uint q = t; q < packs; q += QW_GROUP) {
        for (uint e = 0u; e < 8u; ++e) {
            const uint c = 8u * q + e;
            const ushort word = hc_write_back(x[base + c], o[c], scale);
            out[base + c] = word;
            const float v = bf16_to_f32(word);
            const float sq = v * v;
            sum = sum + sq;
        }
    }
    sum = simd_tree_sum(sum);
    if (lane == 0u) {
        warp[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = QW_GROUP_SUM(warp);
    const float mean = total * p.inv_count;
    const float r = rsqrt(mean + p.eps);
    if (t == 0u) {
        trace[2u * stream] = total;
        trace[2u * stream + 1u] = r;
    }
    // A thread scales the values it wrote: no other thread's write is read back.
    for (uint q = t; q < packs; q += QW_GROUP) {
        for (uint e = 0u; e < 8u; ++e) {
            const uint c = 8u * q + e;
            const float scaled = bf16_to_f32(hc_write_back(x[base + c], o[c], scale)) * r;
            const float gain = 1.0f + bf16_to_f32(w[base + c]);
            n[base + c] = f32_to_bf16_rne(scaled * gain);
        }
    }
}

// in holds FP32 a, b and c. out[0] = a * b + c written in one statement, out[1] = fma(a, b, c).
// A caller that picks values for which the two differ sees whether the compiler fuses.
kernel void qw_contract_probe(device const float *in [[buffer(0)]],
                              device float *out [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    if (i != 0u) {
        return;
    }
    out[0] = in[0] * in[1] + in[2];
    out[1] = fma(in[0], in[1], in[2]);
}
