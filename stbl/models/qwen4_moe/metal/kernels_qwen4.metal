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

// ---- QSA and its indexer

#define QW_KEY_BLOCK 128u  // cache positions of one attention block

struct NormRopeParams {
    uint dim;         // values of a head, a multiple of 32 up to 1024
    uint rotary;      // values the rotation covers; 0: no rotation
    uint x_stride;    // words from one head's input to the next
    uint out_stride;  // words from one head's output to the next
    float inv_count;  // fp32(1 / dim)
    float eps;
};

// The (1 + w) RMSNorm of a head and the rotary step on its first `rotary` values, one
// threadgroup of `dim` threads a head. With n = B((x * r) * (1 + w)), r as in qw_gdn_output,
// and half = rotary / 2 (`pairs` below: half is a type of the language), f = i % half:
//   i < half:    out = B(B(n[i] c[f]) + B(-n[i + half] s[f]))
//   i < rotary:  out = B(B(n[i] c[f]) + B(n[i - half] s[f]))
//   otherwise:   out = n[i]
// cos_sin holds the cosines c, then the sines s, of the position (rotary words). inv_rms
// takes r of every head.
kernel void qw_norm_rope(device const ushort *x [[buffer(0)]],
                         device const ushort *w [[buffer(1)]],
                         device const ushort *cos_sin [[buffer(2)]],
                         device ushort *out [[buffer(3)]],
                         device float *inv_rms [[buffer(4)]],
                         constant NormRopeParams &p [[buffer(5)]],
                         uint head [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint t = sg * 32u + lane;
    threadgroup float warp[32];
    threadgroup ushort normed[1024];
    const float value = bf16_to_f32(x[head * p.x_stride + t]);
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
    const float scaled = value * r;
    const float gain = 1.0f + bf16_to_f32(w[t]);
    const ushort n = f32_to_bf16_rne(scaled * gain);
    normed[t] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ushort result = n;
    if (t < p.rotary) {
        const uint pairs = p.rotary >> 1;
        const uint f = t % pairs;
        const float c = bf16_to_f32(cos_sin[f]);
        const float sn = bf16_to_f32(cos_sin[pairs + f]);
        const float a = bf16_round(bf16_to_f32(n) * c);
        const float other = t < pairs ? -bf16_to_f32(normed[t + pairs]) : bf16_to_f32(normed[t - pairs]);
        const float b = bf16_round(other * sn);
        result = f32_to_bf16_rne(a + b);
    }
    out[head * p.out_stride + t] = result;
}

struct IdxMeanParams {
    uint dim;
    uint stride;  // words from one position's raw key to the next
};

// The mean of a completed group's four raw keys, one thread a value:
// mean[d] = B((0 + k0 + k1 + k2 + k3) / 4), the keys in token order.
kernel void qw_idx_mean(device const ushort *raw [[buffer(0)]],
                        device ushort *mean [[buffer(1)]],
                        constant IdxMeanParams &p [[buffer(2)]],
                        uint d [[thread_position_in_grid]]) {
    if (d >= p.dim) {
        return;
    }
    float total = 0.0f;
    for (uint t = 0u; t < 4u; ++t) {
        total = total + bf16_to_f32(raw[t * p.stride + d]);
    }
    mean[d] = f32_to_bf16_rne(total * 0.25f);
}

struct IdxScoreParams {
    uint heads;
    uint dim;     // a multiple of 32
    float scale;  // fp32(1 / sqrt(dim))
};

// The indexer's score of every pooled key, one SIMD-group a group:
// score[g] = (sum over heads of max(q_h . key_g, 0)) * scale. Lane l of a dot product takes
// elements l, l + 32, ... and the lanes add as simd_tree_sum.
kernel void qw_idx_scores(device const ushort *q [[buffer(0)]],
                          device const ushort *pooled [[buffer(1)]],
                          device float *scores [[buffer(2)]],
                          constant IdxScoreParams &p [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    float score = 0.0f;
    for (uint h = 0u; h < p.heads; ++h) {
        float sum = 0.0f;
        for (uint i = lane; i < p.dim; i += 32u) {
            const float prod = bf16_to_f32(q[h * p.dim + i]) * bf16_to_f32(pooled[group * p.dim + i]);
            sum = sum + prod;
        }
        const float dot = simd_tree_sum(sum);
        score = score + (dot > 0.0f ? dot : 0.0f);
    }
    if (lane == 0u) {
        scores[group] = score * p.scale;
    }
}

#define QW_BLOCK_WORDS 5u                       // of a block list entry: the block, then a 128-bit mask
#define QW_ATTN_TRACE (1u + QW_KEY_BLOCK)       // FP32 values traced per head and entry

struct AttentionParams {
    uint head_dim;   // a multiple of 32 up to 1024
    uint kv_heads;
    uint per_kv;     // query heads that share a key and value head
    uint entries;    // of the block list
    uint last;       // the block of this position
    float scale;     // fp32(1 / sqrt(head_dim))
};

// The sum of a block's 128 probabilities onto `sum`, as softmax_block_sum of the reference:
// per 32 columns four partial sums (partial j over columns 2 j, 2 j + 1, 2 j + 8, 2 j + 9, ...),
// added as (t0 + t1) + (t2 + t3), then the four groups in order.
#define QW_BLOCK_SUM(sum, probs)                                         \
    for (uint grp = 0u; grp < 4u; ++grp) {                               \
        float part[4];                                                   \
        for (uint j = 0u; j < 4u; ++j) {                                 \
            float acc = 0.0f;                                            \
            for (uint c = 2u * j; c < 32u; c += 8u) {                    \
                acc = acc + probs[32u * grp + c];                        \
                acc = acc + probs[32u * grp + c + 1u];                   \
            }                                                            \
            part[j] = acc;                                               \
        }                                                                \
        sum = sum + ((part[0] + part[1]) + (part[2] + part[3]));         \
    }

// Attention of one query head over the selected cache positions, then the output gate: one
// threadgroup of max(head_dim, 128) threads a head. blocks lists the blocks of 128 positions
// that hold a selected position, ascending, each with the mask of its selected slots; when the
// block of this position holds none, a last entry names it with an empty mask. Per entry, with
// m the running maximum, sum the running sum and D the output (all start at -inf, 0 and 0):
//   slot threads: S = q . k as one FMA chain from 0, y = (S * scale + 0) * log2(e)
//   m' = max(m, max y); when m < m': r = exp2(m - m'), sum = sum * r; otherwise r = 1
//   p = exp2(y - m') (0 for an empty slot), sum = sum + the block's p; P = B(p)
//   output threads: O = the FMA chain over the block's slots, ascending, of P * v from 0
//   D = O in block 0, fma(r, D, O) in later blocks, and in the block of this position
//       a = 1 / sum, D = a * O in block 0, otherwise fma(a, O, (a * r) * D)
// An entry with an empty mask only applies that last step with O = 0 and r = 1.
// Then o = B(B(D) * B(sigmoid(gate))). keys and values are [position][kv_heads][head_dim];
// qraw holds, per head, head_dim query words the kernel does not read and head_dim gate words.
// trace takes per head and entry r and the 128 p; sig the FP32 sigmoids; closed per head the
// final sum and the head_dim values of D before their rounding.
kernel void qw_qsa_attention(device const ushort *q [[buffer(0)]],
                             device const ushort *qraw [[buffer(1)]],
                             device const ushort *keys [[buffer(2)]],
                             device const ushort *values [[buffer(3)]],
                             device const uint *blocks [[buffer(4)]],
                             device ushort *o [[buffer(5)]],
                             device float *trace [[buffer(6)]],
                             device float *sig [[buffer(7)]],
                             device float *closed [[buffer(8)]],
                             constant AttentionParams &p [[buffer(9)]],
                             uint head [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint t = sg * 32u + lane;
    const uint hd = p.head_dim;
    const uint kv = head / p.per_kv;
    const ulong row_words = ulong(p.kv_heads) * ulong(hd);
    const float neg_inf = -INFINITY;
    threadgroup float logit[QW_KEY_BLOCK];
    threadgroup float prob[QW_KEY_BLOCK];
    threadgroup float shared_rescale;

    float running = neg_inf;
    float sum = 0.0f;
    float d_out = 0.0f;
    for (uint e = 0u; e < p.entries; ++e) {
        device const uint *entry = blocks + QW_BLOCK_WORDS * e;
        const uint block = entry[0];
        const bool selected = t < QW_KEY_BLOCK && ((entry[1u + (t >> 5)] >> (t & 31u)) & 1u) != 0u;
        const bool occupied = (entry[1] | entry[2] | entry[3] | entry[4]) != 0u;
        const bool first = block == 0u;
        const bool closing = block == p.last;
        device float *tr = trace + (ulong(head) * ulong(p.entries) + ulong(e)) * ulong(QW_ATTN_TRACE);
        float rescale = 1.0f;
        float block_out = 0.0f;
        if (occupied) {
            if (t < QW_KEY_BLOCK) {
                float y = neg_inf;
                if (selected) {
                    device const ushort *key = keys + (ulong(block) * ulong(QW_KEY_BLOCK) + ulong(t)) * row_words + ulong(kv) * ulong(hd);
                    float score = 0.0f;
                    for (uint d = 0u; d < hd; ++d) {
                        score = fma(bf16_to_f32(q[head * hd + d]), bf16_to_f32(key[d]), score);
                    }
                    const float scaled = score * p.scale;
                    const float plus = scaled + 0.0f;
                    y = plus * 1.4426950408889634074f;
                }
                logit[t] = y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float block_max = neg_inf;
            for (uint c = 0u; c < QW_KEY_BLOCK; ++c) {
                block_max = fmax(block_max, logit[c]);
            }
            const float new_max = fmax(running, block_max);
            const bool rises = running < new_max;
            const float shift = new_max == neg_inf ? 0.0f : new_max;
            if (t == 0u) {
                shared_rescale = rises ? exp2(running - new_max) : 1.0f;
            }
            if (t < QW_KEY_BLOCK) {
                prob[t] = exp2(logit[t] - shift);
            }
            running = new_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            rescale = shared_rescale;
            if (rises) {
                sum = sum * rescale;
            }
            QW_BLOCK_SUM(sum, prob)
            if (t == 0u) {
                tr[0] = rescale;
            }
            if (t < QW_KEY_BLOCK) {
                tr[1u + t] = prob[t];
            }
            if (t < hd) {
                for (uint c = 0u; c < QW_KEY_BLOCK; ++c) {
                    if (((entry[1u + (c >> 5)] >> (c & 31u)) & 1u) != 0u) {
                        device const ushort *value = values + (ulong(block) * ulong(QW_KEY_BLOCK) + ulong(c)) * row_words + ulong(kv) * ulong(hd);
                        block_out = fma(bf16_round(prob[c]), bf16_to_f32(value[t]), block_out);
                    }
                }
            }
        }
        const float a = 1.0f / (sum == 0.0f ? 1.0f : sum);
        if (!closing) {
            d_out = first ? block_out : fma(rescale, d_out, block_out);
        } else if (first && occupied) {
            d_out = a * block_out;
        } else {
            const float ar = a * rescale;
            const float kept = ar * d_out;
            d_out = fma(a, block_out, kept);
        }
        // The next entry writes logit and prob again.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) {
        closed[head * (hd + 1u)] = sum;
    }
    if (t < hd) {
        const uint i = head * hd + t;
        closed[head * (hd + 1u) + 1u + t] = d_out;
        const float s = sigmoid_precise(bf16_to_f32(qraw[head * 2u * hd + hd + t]));
        sig[i] = s;
        o[i] = f32_to_bf16_rne(bf16_round(d_out) * bf16_round(s));
    }
}

// Select complete groups of four from the scores without a host round trip.
// The local index of a score is also the stable tie breaker.
struct BlockSelectParams {
    uint positions;
    uint keep;
};

kernel void qw_select_blocks(device const uint *scores [[buffer(0)]],
                             device uint *blocks [[buffer(1)]],
                             device uint *used [[buffer(2)]],
                             constant BlockSelectParams &p [[buffer(3)]],
                             uint t [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint groups = p.positions / 4u;
    const uint begin = t * 32u;
    const uint last = (p.positions - 1u) / QW_KEY_BLOCK;
    threadgroup uint sums[8];
    threadgroup uint counts[256];
    threadgroup uint offsets[256];
    uint keys[32];
    // One thread per 128-key block. Both signed zeros tie. Padding ranks
    // last. Carry any non-finite score through the block count reduction.
    uint invalid = 0u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        const uint i = begin + j;
        const uint code = i < groups ? scores[i] : 0u;
        invalid |= uint((code & 0x7f800000u) == 0x7f800000u);
        const uint bits = (code & 0x7fffffffu) == 0u ? 0u : code;
        keys[j] = i < groups ? ((bits >> 31u) ? ~bits : (bits ^ 0x80000000u)) : 0u;
    }
    // Largest key with at least keep groups at or above it. If exactly
    // keep groups remain, this prefix already separates all winners.
    uint pivot = 0u;
    for (uint bit = 0x80000000u; bit != 0u; bit >>= 1u) {
        const uint candidate = pivot | bit;
        uint count = 0u;
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) count += uint(keys[j] >= candidate);
        const uint total = simd_sum(count);
        if (lane == 0u) sums[sg] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint ge = 0u;
        for (uint i = 0u; i < 8u; ++i) ge += sums[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ge >= p.keep) pivot = candidate;
        if (ge == p.keep) break;
    }
    uint higher = 0u, equal = 0u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        higher += uint(keys[j] > pivot);
        equal += uint(keys[j] == pivot);
    }
    // Start ties after all strictly greater scores, honoring lower indices first.
    counts[t] = higher;
    offsets[t] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
        uint rank = 0u;
        for (uint b = 0u; b <= last; ++b) rank += counts[b];
        for (uint b = 0u; b <= last; ++b) {
            const uint width = offsets[b];
            offsets[b] = rank;
            rank += width;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tie = offsets[t];
    uint mask[4] = {0u,0u,0u,0u};
    for (uint j = 0u; j < 32u; ++j) {
        const uint group = begin + j;
        uint bits = 0u;
        if (group < groups) {
            const bool tied = keys[j] == pivot;
            if (keys[j] > pivot || (tied && tie < p.keep)) bits = 15u;
            tie += uint(tied);
        } else if (group == groups) {
            bits = (1u << (p.positions & 3u)) - 1u;
        }
        mask[j >> 3u] |= bits << (4u * (j & 7u));
    }
    // Keep block order and always emit the block that closes the recurrence.
    const bool present = t == last || (mask[0] | mask[1] | mask[2] | mask[3]) != 0u;
    counts[t] = uint(present) | (invalid << 1u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
        uint index = 0u, flags = 0u;
        for (uint b = 0u; b <= last; ++b) {
            offsets[b] = index;
            index += counts[b] & 1u;
            flags |= counts[b];
        }
        // A valid list always includes its closing block. Zero signals
        // failure to the decoder at its existing completion boundary.
        used[0] = (flags & 2u) ? 0u : index;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (present) {
        device uint *entry = blocks + offsets[t] * QW_BLOCK_WORDS;
        entry[0] = t;
        for (uint word = 0u; word < 4u; ++word) entry[word + 1u] = mask[word];
    }
}

// Entries in the parameters bound the grid. The count at used[0] is the
// compact length, so the trace keeps the original per-head stride. First
// write the logits to the probability trace, then replace them in place.
kernel void qw_block_logits(device const ushort *q [[buffer(0)]],
                            device const ushort *keys [[buffer(1)]],
                            device const uint *blocks [[buffer(2)]],
                            device float *trace [[buffer(3)]],
                            device float *maxima [[buffer(4)]],
                            device const uint *used [[buffer(5)]],
                            constant AttentionParams &p [[buffer(6)]],
                            uint task [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]]) {
    const uint entries = used[0], head = task / p.entries, index = task % p.entries;
    if (entries > p.entries || index >= entries) return;
    const uint pair = head * entries + index;
    device const uint *entry = blocks + QW_BLOCK_WORDS * index;
    const bool occupied = (entry[1] | entry[2] | entry[3] | entry[4]) != 0u;
    float y = -INFINITY;
    threadgroup float logits[QW_KEY_BLOCK];
    if (((entry[1u + (t >> 5u)] >> (t & 31u)) & 1u) != 0u) {
        const uint position = entry[0] * QW_KEY_BLOCK + t;
        const ulong row = ulong(position) * p.kv_heads + head / p.per_kv;
        device const ushort *query = q + head * p.head_dim;
        device const ushort *key = keys + row * p.head_dim;
        float score = 0.0f;
        #pragma unroll(8)
        for (uint c = 0u; c < p.head_dim; ++c) {
            score = fma(bf16_to_f32(query[c]), bf16_to_f32(key[c]), score);
        }
        const float scaled = score * p.scale;
        y = (scaled + 0.0f) * 1.4426950408889634074f;
    }
    logits[t] = y;
    if (occupied) trace[pair * QW_ATTN_TRACE + 1u + t] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
        float m = -INFINITY;
        for (uint i = 0u; i < QW_KEY_BLOCK; ++i) m = fmax(m, logits[i]);
        maxima[pair] = m;
    }
}

// Each independent block needs the prefix maximum for its probability
// shift. Keep the original QW_BLOCK_SUM partial sums and serial value FMA
// chain. Each row stores four sums, a rise flag, padding and head_dim values.
kernel void qw_block_products(device const ushort *values [[buffer(0)]],
                              device const uint *blocks [[buffer(1)]],
                              device const float *maxima [[buffer(2)]],
                              device float *trace [[buffer(3)]],
                              device float *partial [[buffer(4)]],
                              device const uint *used [[buffer(5)]],
                              constant AttentionParams &p [[buffer(6)]],
                              uint task [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]]) {
    const uint entries = used[0], head = task / p.entries, index = task % p.entries;
    if (entries > p.entries || index >= entries) return;
    const uint pair = head * entries + index;
    device const uint *entry = blocks + QW_BLOCK_WORDS * index;
    if ((entry[1] | entry[2] | entry[3] | entry[4]) == 0u) return;
    device float *tr = trace + pair * QW_ATTN_TRACE;
    device float *dst = partial + pair * (p.head_dim + 8u);
    float running = -INFINITY;
    for (uint j = head * entries; j < pair; ++j) running = fmax(running, maxima[j]);
    const float new_max = fmax(running, maxima[pair]);
    const float shift = new_max == -INFINITY ? 0.0f : new_max;
    threadgroup float prob[QW_KEY_BLOCK];
    if (t == 0u) {
        const bool rises = running < new_max;
        tr[0] = rises ? exp2(running - new_max) : 1.0f;
        dst[4] = rises ? 1.0f : 0.0f;
    }
    if (t < QW_KEY_BLOCK) {
        const float v = exp2(tr[1u + t] - shift);
        prob[t] = v;
        tr[1u + t] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 4u) {
        float part[4];
        for (uint j = 0u; j < 4u; ++j) {
            float acc = 0.0f;
            for (uint c = 2u * j; c < 32u; c += 8u) {
                acc = acc + prob[32u * t + c];
                acc = acc + prob[32u * t + c + 1u];
            }
            part[j] = acc;
        }
        dst[t] = (part[0] + part[1]) + (part[2] + part[3]);
    }
    const ulong stride = ulong(p.kv_heads) * p.head_dim;
    const ulong start = ulong(entry[0]) * QW_KEY_BLOCK * stride + ulong(head / p.per_kv) * p.head_dim;
    float result = 0.0f;
    for (uint word = 0; word < 4u; ++word) {
        uint bits = entry[word + 1u];
        while (bits) {
            const uint c = word * 32u + ctz(bits);
            result = fma(bf16_round(prob[c]), bf16_to_f32(values[start + ulong(c) * stride + t]), result);
            bits &= bits - 1u;
        }
    }
    dst[8u + t] = result;
}

// Fold the partials in order. Closing an empty final block still normalizes
// the preceding output. A numeric rescale of 1 does not identify a rise.
kernel void qw_block_reduce(device const ushort *qraw [[buffer(0)]],
                            device const uint *blocks [[buffer(1)]],
                            device const float *trace [[buffer(2)]],
                            device const float *partial [[buffer(3)]],
                            device ushort *o [[buffer(4)]],
                            device float *sig [[buffer(5)]],
                            device float *closed [[buffer(6)]],
                            device const uint *used [[buffer(7)]],
                            constant AttentionParams &p [[buffer(8)]],
                            uint head [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]]) {
    const uint entries = used[0];
    if (entries == 0u || entries > p.entries) {
        // The output projection is already encoded in this batch.
        o[head * p.head_dim + t] = 0u;
        return;
    }
    const uint hd = p.head_dim;
    float sum = 0.0f;
    float d_out = 0.0f;
    for (uint e = 0u; e < entries; ++e) {
        device const uint *entry = blocks + QW_BLOCK_WORDS * e;
        const bool occupied = (entry[1] | entry[2] | entry[3] | entry[4]) != 0u;
        const bool first = entry[0] == 0u;
        const bool closing = entry[0] == p.last;
        const uint pair = head * entries + e;
        float rescale = 1.0f, block_out = 0.0f;
        if (occupied) {
            device const float *src = partial + pair * (hd + 8u);
            rescale = trace[pair * QW_ATTN_TRACE];
            if (src[4] != 0.0f) sum = sum * rescale;
            for (uint g = 0u; g < 4u; ++g) sum = sum + src[g];
            block_out = src[8u + t];
        }
        const float a = 1.0f / (sum == 0.0f ? 1.0f : sum);
        if (!closing) {
            d_out = first ? block_out : fma(rescale, d_out, block_out);
        } else if (first && occupied) {
            d_out = a * block_out;
        } else {
            const float ar = a * rescale;
            const float kept = ar * d_out;
            d_out = fma(a, block_out, kept);
        }
    }
    if (t == 0u) closed[head * (hd + 1u)] = sum;
    const uint i = head * hd + t;
    closed[head * (hd + 1u) + 1u + t] = d_out;
    const float s = sigmoid_precise(bf16_to_f32(qraw[head * 2u * hd + hd + t]));
    sig[i] = s;
    o[i] = f32_to_bf16_rne(bf16_round(d_out) * bf16_round(s));
}

// ---- N-gram (PLE) update

#define QW_PLE_TRACE 5u  // FP32 values qw_ple_gate traces per stream
#define QW_PLE_RING 10u  // positions the dilated convolution keeps

struct PleGateParams {
    uint hidden;      // a multiple of 256
    float inv_count;  // fp32(1 / hidden)
    float eps;
    float inv_sqrt;   // fp32(1 / sqrt(hidden))
    float least;      // B(1e-6), the least magnitude under the square root
};

// The gate of the n-gram update and the gated, normed value, one threadgroup of 256 a stream.
// Every sum runs as the grouped norm's column order: thread t over columns t, t + 256, ...,
// simd_tree_sum, then the eight group sums. With N(v, r, w) = B((v * r) * (1 + w)):
//   rk, rq = rsqrt(sum of squares * inv_count + eps) of the key and of x
//   dot = sum of B(N(key, rk, norm_key) * N(x, rq, norm_query)), g = B(B(dot) * inv_sqrt)
//   gate = B(sigmoid(B(sqrt(max(|g|, least))) * sign(g)))
//   V = B(gate * val), ru = rsqrt(sum of V^2 * inv_count + eps), U = N(V, ru, norm_conv)
// gated takes V and ring_row U ([streams][hidden] each). trace takes per stream rk, rq, dot,
// the sigmoid before its rounding and ru. val is [hidden].
kernel void qw_ple_gate(device const ushort *x [[buffer(0)]],
                        device const ushort *key [[buffer(1)]],
                        device const ushort *val [[buffer(2)]],
                        device const ushort *norm_key [[buffer(3)]],
                        device const ushort *norm_query [[buffer(4)]],
                        device const ushort *norm_conv [[buffer(5)]],
                        device ushort *gated [[buffer(6)]],
                        device ushort *ring_row [[buffer(7)]],
                        device float *trace [[buffer(8)]],
                        constant PleGateParams &p [[buffer(9)]],
                        uint stream [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint t = sg * 32u + lane;
    const uint base = stream * p.hidden;
    threadgroup float warp[8];
    threadgroup float shared_sigmoid;

    float key_sq = 0.0f;
    float x_sq = 0.0f;
    for (uint c = t; c < p.hidden; c += QW_GROUP) {
        const float kv = bf16_to_f32(key[base + c]);
        const float xv = bf16_to_f32(x[base + c]);
        const float k2 = kv * kv;
        const float x2 = xv * xv;
        key_sq = key_sq + k2;
        x_sq = x_sq + x2;
    }
    key_sq = simd_tree_sum(key_sq);
    if (lane == 0u) {
        warp[sg] = key_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float key_mean = QW_GROUP_SUM(warp) * p.inv_count;
    const float rk = rsqrt(key_mean + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    x_sq = simd_tree_sum(x_sq);
    if (lane == 0u) {
        warp[sg] = x_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float x_mean = QW_GROUP_SUM(warp) * p.inv_count;
    const float rq = rsqrt(x_mean + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dot = 0.0f;
    for (uint c = t; c < p.hidden; c += QW_GROUP) {
        const float k_scaled = bf16_to_f32(key[base + c]) * rk;
        const float k_gain = 1.0f + bf16_to_f32(norm_key[base + c]);
        const float kn = bf16_round(k_scaled * k_gain);
        const float q_scaled = bf16_to_f32(x[base + c]) * rq;
        const float q_gain = 1.0f + bf16_to_f32(norm_query[base + c]);
        const float qn = bf16_round(q_scaled * q_gain);
        const float prod = bf16_round(kn * qn);
        dot = dot + prod;
    }
    dot = simd_tree_sum(dot);
    if (lane == 0u) {
        warp[sg] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // block_sum's two additions of +0: they turn a sum of -0 into +0.
    float total = QW_GROUP_SUM(warp);
    total = total + 0.0f;
    total = total + 0.0f;
    const float g = bf16_round(bf16_round(total) * p.inv_sqrt);
    if (t == 0u) {
        const float sign = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
        const float root = bf16_round(sqrt(fmax(fabs(g), p.least)));
        shared_sigmoid = sigmoid_precise(root * sign);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sigmoid = shared_sigmoid;
    const float gate = bf16_round(sigmoid);

    float v_sq = 0.0f;
    for (uint c = t; c < p.hidden; c += QW_GROUP) {
        const ushort word = f32_to_bf16_rne(gate * bf16_to_f32(val[c]));
        gated[base + c] = word;
        const float v = bf16_to_f32(word);
        const float v2 = v * v;
        v_sq = v_sq + v2;
    }
    v_sq = simd_tree_sum(v_sq);
    if (lane == 0u) {
        warp[sg] = v_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v_mean = QW_GROUP_SUM(warp) * p.inv_count;
    const float ru = rsqrt(v_mean + p.eps);
    if (t == 0u) {
        device float *tr = trace + QW_PLE_TRACE * stream;
        tr[0] = rk;
        tr[1] = rq;
        tr[2] = total;
        tr[3] = sigmoid;
        tr[4] = ru;
    }
    for (uint c = t; c < p.hidden; c += QW_GROUP) {
        const float v = bf16_to_f32(f32_to_bf16_rne(gate * bf16_to_f32(val[c])));
        const float scaled = v * ru;
        const float gain = 1.0f + bf16_to_f32(norm_conv[base + c]);
        ring_row[base + c] = f32_to_bf16_rne(scaled * gain);
    }
}

struct PleConvParams {
    uint count;  // streams * hidden
    uint row;    // position % 10: the ring row qw_ple_gate wrote for this position
};

// The dilated convolution over the ring and the update of the streams, one thread a value:
//   a = the FMA chain from 0 over taps 0..3 of U(position - 9 + 3 tap) * w[tap]
//   out = B(x + B(V + B(silu(B(a)))))
// ring is [10][count], U of position p in row p % 10. A sequence starts from zeroed rows, which
// is how the positions before the first read. conv takes a and silu the SiLU before its
// rounding (FP32). w is [count][4].
kernel void qw_ple_conv(device const ushort *x [[buffer(0)]],
                        device const ushort *gated [[buffer(1)]],
                        device const ushort *ring [[buffer(2)]],
                        device const ushort *w [[buffer(3)]],
                        device ushort *out [[buffer(4)]],
                        device float *conv [[buffer(5)]],
                        device float *silu [[buffer(6)]],
                        constant PleConvParams &p [[buffer(7)]],
                        uint c [[thread_position_in_grid]]) {
    if (c >= p.count) {
        return;
    }
    float a = 0.0f;
    for (uint tap = 0u; tap < 4u; ++tap) {
        // Position - 9 + 3 tap lies 1 + 3 tap rows after this position's row, modulo 10.
        const uint row = (p.row + 1u + 3u * tap) % QW_PLE_RING;
        a = fma(bf16_to_f32(ring[ulong(row) * ulong(p.count) + c]), bf16_to_f32(w[4u * c + tap]), a);
    }
    conv[c] = a;
    const float v = bf16_round(a);
    const float s = precise::divide(v, 1.0f + precise::exp(-v));
    silu[c] = s;
    const float inner = bf16_round(bf16_to_f32(gated[c]) + bf16_round(s));
    out[c] = f32_to_bf16_rne(bf16_to_f32(x[c]) + inner);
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
