// Keep the rounding points and reduction trees of kernels_qwen4.metal.
#include <metal_stdlib>
using namespace metal;

#pragma STDC FP_CONTRACT OFF

inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

inline ushort f32_to_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

struct ConvParams {
    uint channels, row, columns;
};

// The extended history is the committed ring in chronological order followed
// by all projected rows. No column overwrites a tap another column may read.
kernel void qw_gdn_conv_columns(device const ushort *qkv [[buffer(0)]],
                                device const ushort *w [[buffer(1)]],
                                device const ushort *history [[buffer(2)]],
                                device ushort *conv [[buffer(3)]],
                                device float *silu [[buffer(4)]],
                                constant ConvParams &p [[buffer(5)]],
                                uint tid [[thread_position_in_grid]]) {
    const uint col = tid / p.channels, c = tid % p.channels;
    if (col >= p.columns) return;
    float a = 0.0f;
    for (uint t = 0; t < 4; ++t) {
        const uint r = col + t;
        const ushort word = r < 3u ? history[((p.row + r) % 3u) * p.channels + c]
                                   : qkv[(r - 3u) * p.channels + c];
        const float prod = bf16_to_f32(word) * bf16_to_f32(w[4u * c + t]);
        a = a + prod;
    }
    const float v = bf16_to_f32(f32_to_bf16_rne(a));
    const float s = precise::divide(v, 1.0f + precise::exp(-v));
    silu[tid] = s;
    conv[tid] = f32_to_bf16_rne(s);
}

struct NormParams {
    uint key_heads, dim, channels;
    float q_scale;
};

kernel void qw_gdn_l2norm_columns(device const ushort *conv [[buffer(0)]],
                                  device float *q [[buffer(1)]],
                                  device float *k [[buffer(2)]],
                                  device float *inv_norm [[buffer(3)]],
                                  constant NormParams &p [[buffer(4)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint col = group / (2u * p.key_heads), head = group % (2u * p.key_heads);
    const uint base = col * p.channels + head * p.dim;
    float sum = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) {
        const float v = bf16_to_f32(conv[base + i]);
        const float sq = v * v;
        sum = sum + sq;
    }
    for (ushort mask = 1; mask < 32; mask <<= 1) sum += simd_shuffle_xor(sum, mask);
    const float inv = rsqrt(sum + 1e-6f);
    if (lane == 0u) inv_norm[group] = inv;
    const uint dst = (col * p.key_heads + head % p.key_heads) * p.dim;
    for (uint i = lane; i < p.dim; i += 32u) {
        const float n = bf16_to_f32(conv[base + i]) * inv;
        if (head < p.key_heads) q[dst + i] = n * p.q_scale;
        else k[dst + i] = n;
    }
}

struct GateParams {
    uint heads, columns;
};

// Same six FP32 values per head as qw_gdn_gates. The fold reuses the decay
// directly so it cannot round differently from the forward.
kernel void qw_gdn_gates_columns(device const ushort *a [[buffer(0)]],
                                 device const ushort *b [[buffer(1)]],
                                 device const ushort *a_log [[buffer(2)]],
                                 device const ushort *dt_bias [[buffer(3)]],
                                 device float *funcs [[buffer(4)]],
                                 device ushort *beta [[buffer(5)]],
                                 constant GateParams &p [[buffer(6)]],
                                 uint tid [[thread_position_in_grid]]) {
    if (tid >= p.heads * p.columns) return;
    const uint h = tid % p.heads;
    const float x = bf16_to_f32(a[tid]) + bf16_to_f32(dt_bias[h]);
    const float e = precise::exp(bf16_to_f32(a_log[h]));
    float ex = 0.0f, softplus = x;
    if (x <= 20.0f) {
        ex = precise::exp(x);
        const float u = 1.0f + ex;
        const float d = u - 1.0f;
        softplus = d == 0.0f ? ex : precise::log(u) * precise::divide(ex, d);
    }
    const float g = -e * softplus;
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-bf16_to_f32(b[tid])));
    device float *f = funcs + 6u * tid;
    f[0] = e;
    f[1] = ex;
    f[2] = softplus;
    f[3] = sig;
    f[4] = g;
    f[5] = precise::exp(g);
    beta[tid] = f32_to_bf16_rne(sig);
}

struct RecParams {
    uint key_heads, value_heads, dim, columns, row;
};

// One eight-lane partition per state row, four rows per 32-lane SIMD group. Each lane owns
// exactly one accumulation chain of qw_gdn_recurrence, and XOR never crosses a row.
inline float sum8(float x) {
    x = x + simd_shuffle_xor(x, ushort(1));
    x = x + simd_shuffle_xor(x, ushort(2));
    return x + simd_shuffle_xor(x, ushort(4));
}

kernel void qw_gdn_recurrence_columns(device const float *q [[buffer(0)]],
                                      device const float *k [[buffer(1)]],
                                      device const ushort *conv [[buffer(2)]],
                                      device const float *funcs [[buffer(3)]],
                                      device const ushort *beta [[buffer(4)]],
                                      device const float *state [[buffer(5)]],
                                      device ushort *o [[buffer(6)]],
                                      device float *deltas [[buffer(7)]],
                                      constant RecParams &p [[buffer(8)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint index [[thread_index_in_simdgroup]]) {
    // encode_gdn_columns dispatches 256 threads a group. The shuffles need the SIMD group's own
    // lanes: Metal does not say how a position in the grid maps to them.
    const uint r = group * 32u + sg * 4u + index / 8u, lane = index % 8u, h = r / p.dim;
    const uint keys = p.key_heads * p.dim, values = p.value_heads * p.dim;
    const uint key_head = h / (p.value_heads / p.key_heads);
    // check_gdn_shape caps dim at 1024. Carry the working row across all
    // positions privately, leaving the committed matrix untouched.
    float row[1024 / 8];
    for (uint i = lane; i < p.dim; i += 8u) row[i / 8u] = state[ulong(r) * p.dim + i];
    for (uint col = 0; col < p.columns; ++col) {
        const uint head = col * p.value_heads + h;
        const uint key = col * keys + key_head * p.dim;
        const float decay = funcs[6u * head + 5u];
        float m = 0.0f;
        for (uint i = lane; i < p.dim; i += 8u) {
            const float decayed = row[i / 8u] * decay;
            row[i / 8u] = decayed;
            const float prod = decayed * k[key + i];
            m = m + prod;
        }
        const uint value = col * (2u * keys + values) + 2u * keys + r;
        const float diff = bf16_to_f32(conv[value]) - sum8(m);
        const float delta = diff * bf16_to_f32(beta[head]);
        float a = 0.0f;
        for (uint i = lane; i < p.dim; i += 8u) {
            const float step = delta * k[key + i];
            const float next = row[i / 8u] + step;
            row[i / 8u] = next;
            const float prod = next * q[key + i];
            a = a + prod;
        }
        const float result = sum8(a);
        if (lane == 0u) {
            deltas[col * values + r] = delta;
            o[col * values + r] = f32_to_bf16_rne(result);
        }
    }
}

kernel void qw_gdn_fold(device const ushort *qkv [[buffer(0)]],
                        device const float *k [[buffer(1)]],
                        device const float *funcs [[buffer(2)]],
                        device const float *deltas [[buffer(3)]],
                        device ushort *history [[buffer(4)]],
                        device float *state [[buffer(5)]],
                        constant RecParams &p [[buffer(6)]],
                        uint tid [[thread_position_in_grid]]) {
    const uint keys = p.key_heads * p.dim, values = p.value_heads * p.dim;
    const uint channels = 2u * keys + values;
    // There are eight threads per value and at most three channels per
    // value. Assign each channel to one writer, even across multiple wraps.
    if (tid < channels) {
        for (uint col = p.columns > 3u ? p.columns - 3u : 0u; col < p.columns; ++col) {
            history[((p.row + col) % 3u) * channels + tid] = qkv[col * channels + tid];
        }
    }
    const uint r = tid / 8u, h = r / p.dim;
    const uint key_head = h / (p.value_heads / p.key_heads);
    for (uint i = tid % 8u; i < p.dim; i += 8u) {
        const ulong index = ulong(r) * p.dim + i;
        float x = state[index];
        for (uint col = 0; col < p.columns; ++col) {
            const float decay = funcs[6u * (col * p.value_heads + h) + 5u];
            const float decayed = x * decay;
            const float step = deltas[col * values + r] * k[col * keys + key_head * p.dim + i];
            x = decayed + step;
        }
        state[index] = x;
    }
}
