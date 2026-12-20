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

// log(1 + x) for x >= 0. The language has no log1p; the quotient restores what 1 + x rounded
// away, so the result stays within a few ULP for a small x as well.
inline float log1p_precise(float x) {
    const float u = 1.0f + x;
    const float d = u - 1.0f;
    if (d == 0.0f) {
        return x;
    }
    return precise::log(u) * precise::divide(x, d);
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

// ---- Gated DeltaNet

struct GdnConvParams {
    uint channels;
    uint row;  // position % 3: the history row of the position three back, and this one's
};

// The causal convolution over this position's input x and the three before it, then SiLU, one
// thread a channel:
//   conv[c] = B(silu(B((((0 + h0 w0) + h1 w1) + h2 w2) + x w3)))
// history is [3][channels], the input of position p in row p % 3. A sequence starts from
// zeroed rows, which is how the positions before the first read. The thread then stores x in
// row `row`, whose old value it has read as h0. silu takes the FP32 values before the last rounding. w is [channels][4].
kernel void qw_gdn_conv(device const ushort *x [[buffer(0)]],
                        device const ushort *w [[buffer(1)]],
                        device ushort *history [[buffer(2)]],
                        device ushort *conv [[buffer(3)]],
                        device float *silu [[buffer(4)]],
                        constant GdnConvParams &p [[buffer(5)]],
                        uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) {
        return;
    }
    float a = 0.0f;
    for (uint t = 0u; t < 3u; ++t) {
        const uint row = (p.row + t) % 3u;
        const float h = bf16_to_f32(history[row * p.channels + c]);
        const float prod = h * bf16_to_f32(w[4u * c + t]);
        a = a + prod;
    }
    const ushort now = x[c];
    const float last = bf16_to_f32(now) * bf16_to_f32(w[4u * c + 3u]);
    a = a + last;
    const float v = bf16_round(a);
    const float s = precise::divide(v, 1.0f + precise::exp(-v));
    silu[c] = s;
    conv[c] = f32_to_bf16_rne(s);
    history[p.row * p.channels + c] = now;
}

struct GdnNormParams {
    uint key_heads;
    uint dim;       // values of a head, a multiple of 32
    float q_scale;  // fp32(1 / sqrt(dim))
    float l2_eps;   // 1e-6
};

// The L2 norm of every query and key head, one SIMD-group a head: conv holds the query heads,
// then the key heads. Lane l sums the squares of elements l, l + 32, ... and the lanes add as
// simd_tree_sum; inv = rsqrt(sum + l2_eps).
//   group g < key_heads:  q[g][i] = (conv * inv) * q_scale      (FP32)
//   otherwise:            k[g - key_heads][i] = conv * inv      (FP32)
// inv_norm takes inv of every group (FP32, [2 * key_heads]).
kernel void qw_gdn_l2norm(device const ushort *conv [[buffer(0)]],
                          device float *q [[buffer(1)]],
                          device float *k [[buffer(2)]],
                          device float *inv_norm [[buffer(3)]],
                          constant GdnNormParams &p [[buffer(4)]],
                          uint head [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint base = head * p.dim;
    float sum = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) {
        const float v = bf16_to_f32(conv[base + i]);
        const float sq = v * v;
        sum = sum + sq;
    }
    sum = simd_tree_sum(sum);
    const float inv = rsqrt(sum + p.l2_eps);
    if (lane == 0u) {
        inv_norm[head] = inv;
    }
    const bool query = head < p.key_heads;
    for (uint i = lane; i < p.dim; i += 32u) {
        const float n = bf16_to_f32(conv[base + i]) * inv;
        if (query) {
            q[base + i] = n * p.q_scale;
        } else {
            k[base - p.key_heads * p.dim + i] = n;
        }
    }
}

#define QW_GDN_FUNCS 6u  // FP32 values a value head traces, in the order of the kernel below

// The decay and the write strength of every value head, one thread a head:
//   x = a + dt_bias, softplus = log1p(exp(x)) up to 20 and x above
//   g = -exp(a_log) * softplus, decay = exp(g), beta = B(sigmoid(b))
// funcs takes, per head: exp(a_log), exp(x) (0 above 20), softplus, sigmoid(b), g, decay.
kernel void qw_gdn_gates(device const ushort *a [[buffer(0)]],
                         device const ushort *b [[buffer(1)]],
                         device const ushort *a_log [[buffer(2)]],
                         device const ushort *dt_bias [[buffer(3)]],
                         device float *funcs [[buffer(4)]],
                         device ushort *beta [[buffer(5)]],
                         constant uint &heads [[buffer(6)]],
                         uint h [[thread_position_in_grid]]) {
    if (h >= heads) {
        return;
    }
    const float x = bf16_to_f32(a[h]) + bf16_to_f32(dt_bias[h]);
    const float e = precise::exp(bf16_to_f32(a_log[h]));
    float ex = 0.0f;
    float softplus = x;
    if (x <= 20.0f) {
        ex = precise::exp(x);
        softplus = log1p_precise(ex);
    }
    const float g = -e * softplus;
    const float sig = sigmoid_precise(bf16_to_f32(b[h]));
    device float *f = funcs + QW_GDN_FUNCS * h;
    f[0] = e;
    f[1] = ex;
    f[2] = softplus;
    f[3] = sig;
    f[4] = g;
    f[5] = precise::exp(g);
    beta[h] = f32_to_bf16_rne(sig);
}

struct GdnRecParams {
    uint value_heads;
    uint per_key;  // value heads that share a key head
    uint dim;      // a multiple of 8
};

// One step of the recurrence, one thread a row of a value head's state. state is FP32
// [value_heads][dim][dim] and is updated in place. With k and q of the head's key head:
//   S = S * decay; m = S . k; delta = (v - m) * beta; S = S + delta * k; o = B(S . q)
// Each dot product keeps eight sums (sum l over columns l, l + 8, ...) and adds them as
// ((m0 + m1) + (m2 + m3)) + ((m4 + m5) + (m6 + m7)). No multiply is fused with an add.
// v is [value_heads][dim] words, funcs the trace of qw_gdn_gates.
kernel void qw_gdn_recurrence(device const float *q [[buffer(0)]],
                              device const float *k [[buffer(1)]],
                              device const ushort *v [[buffer(2)]],
                              device const float *funcs [[buffer(3)]],
                              device const ushort *beta [[buffer(4)]],
                              device float *state [[buffer(5)]],
                              device ushort *o [[buffer(6)]],
                              constant GdnRecParams &p [[buffer(7)]],
                              uint tid [[thread_position_in_grid]]) {
    const uint h = tid / p.dim;
    if (h >= p.value_heads) {
        return;
    }
    const uint key = (h / p.per_key) * p.dim;
    const float decay = funcs[QW_GDN_FUNCS * h + 5u];
    device float *row = state + ulong(tid) * ulong(p.dim);
    float m[8];
    float a[8];
    for (uint l = 0u; l < 8u; ++l) {
        m[l] = 0.0f;
        for (uint i = l; i < p.dim; i += 8u) {
            const float decayed = row[i] * decay;
            row[i] = decayed;
            const float prod = decayed * k[key + i];
            m[l] = m[l] + prod;
        }
    }
    const float dot = ((m[0] + m[1]) + (m[2] + m[3])) + ((m[4] + m[5]) + (m[6] + m[7]));
    const float diff = bf16_to_f32(v[tid]) - dot;
    const float delta = diff * bf16_to_f32(beta[h]);
    for (uint l = 0u; l < 8u; ++l) {
        a[l] = 0.0f;
        for (uint i = l; i < p.dim; i += 8u) {
            const float step = delta * k[key + i];
            const float next = row[i] + step;
            row[i] = next;
            const float prod = next * q[key + i];
            a[l] = a[l] + prod;
        }
    }
    const float out = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    o[tid] = f32_to_bf16_rne(out);
}

struct GdnOutParams {
    uint dim;         // values of a head, a multiple of 32 up to 1024
    float inv_count;  // fp32(1 / dim)
    float eps;
};

// The gated output norm, one threadgroup of `dim` threads a value head:
//   nx = B(o * r), r = rsqrt(sum(o^2) * inv_count + eps); wx = B(nx * w); out = B(wx * sigmoid(z))
// The squares add as block_sum of the reference: simd_tree_sum in every SIMD-group, then the
// group sums in lanes 0 .. dim / 32 - 1 of one more such tree whose other lanes are +0.
// inv_rms takes r of every head, sig the FP32 sigmoids ([heads][dim]). w is [dim].
kernel void qw_gdn_output(device const ushort *o [[buffer(0)]],
                          device const ushort *z [[buffer(1)]],
                          device const ushort *w [[buffer(2)]],
                          device ushort *out [[buffer(3)]],
                          device float *inv_rms [[buffer(4)]],
                          device float *sig [[buffer(5)]],
                          constant GdnOutParams &p [[buffer(6)]],
                          uint head [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint t = sg * 32u + lane;
    const uint i = head * p.dim + t;
    threadgroup float warp[32];
    const float value = bf16_to_f32(o[i]);
    float sum = simd_tree_sum(value * value);
    if (lane == 0u) {
        warp[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tree[32];
    const uint warps = p.dim >> 5;
    for (uint j = 0u; j < 32u; ++j) {
        tree[j] = j < warps ? warp[j] : 0.0f;
    }
    for (uint n = 32u; n > 1u; n >>= 1) {
        for (uint j = 0u; j < (n >> 1); ++j) {
            tree[j] = tree[2u * j] + tree[2u * j + 1u];
        }
    }
    const float mean = tree[0] * p.inv_count;
    const float r = rsqrt(mean + p.eps);
    if (t == 0u) {
        inv_rms[head] = r;
    }
    const float nx = bf16_round(value * r);
    const float wx = bf16_round(nx * bf16_to_f32(w[t]));
    const float s = sigmoid_precise(bf16_to_f32(z[i]));
    sig[i] = s;
    out[i] = f32_to_bf16_rne(wx * s);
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
