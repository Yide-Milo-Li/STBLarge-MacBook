// Same arithmetic as qw_qsa_attention. Only the address of a selected
// group changes. Block zero and the closing block are still logical IDs.
#include <metal_stdlib>
using namespace metal;
#pragma STDC FP_CONTRACT OFF

#define QW_KEY_BLOCK 128u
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

// A map entry holds the first row of its four positions. Inactive
// groups have no address and must never be dereferenced.
inline device const ushort *kv_row(device const ushort *hot, device const ushort *cold,
                                   device const uint *rows, uint entry, uint column, ulong stride) {
    const uint base = rows[entry * 32u + column / 4u];
    const ulong row = ulong(base & 0x7fffffffu) + ulong(column & 3u);
    return ((base & 0x80000000u) ? cold : hot) + row * stride;
}

kernel void qw_tiered_attention(device const ushort *q [[buffer(0)]],
                             device const ushort *qraw [[buffer(1)]],
                             device const ushort *keys [[buffer(2)]],
                             device const ushort *values [[buffer(3)]],
                             device const uint *blocks [[buffer(4)]],
                             device ushort *o [[buffer(5)]],
                             device float *trace [[buffer(6)]],
                             device float *sig [[buffer(7)]],
                             device float *closed [[buffer(8)]],
                             device const ushort *cold_k [[buffer(9)]],
                             device const ushort *cold_v [[buffer(10)]],
                             device const uint *rows [[buffer(11)]],
                             constant AttentionParams &p [[buffer(12)]],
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
                    device const ushort *key = kv_row(keys, cold_k, rows, e, t, row_words) + ulong(kv) * ulong(hd);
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
                        device const ushort *value = kv_row(values, cold_v, rows, e, c, row_words) + ulong(kv) * ulong(hd);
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

// The host has compacted the masks and gathered all selected groups. A
// threadgroup owns one head and entry, independent of the absolute prefix
// length. Use the resident reducer's count, trace and partial-sum layout.
kernel void qw_tiered_block_logits(device const ushort *q [[buffer(0)]],
                                   device const ushort *keys [[buffer(1)]],
                                   device const ushort *cold [[buffer(2)]],
                                   device const uint *rows [[buffer(3)]],
                                   device const uint *blocks [[buffer(4)]],
                                   device float *trace [[buffer(5)]],
                                   device float *maxima [[buffer(6)]],
                                   device uint *used [[buffer(7)]],
                                   constant AttentionParams &p [[buffer(8)]],
                                   uint pair [[threadgroup_position_in_grid]],
                                   uint t [[thread_index_in_threadgroup]]) {
    const uint head = pair / p.entries, index = pair % p.entries;
    device const uint *entry = blocks + QW_BLOCK_WORDS * index;
    const bool occupied = (entry[1] | entry[2] | entry[3] | entry[4]) != 0u;
    threadgroup float logits[QW_KEY_BLOCK];
    float y = -INFINITY;
    if (((entry[1u + (t >> 5u)] >> (t & 31u)) & 1u) != 0u) {
        const ulong stride = ulong(p.kv_heads) * p.head_dim;
        device const ushort *key = kv_row(keys, cold, rows, index, t, stride) + ulong(head / p.per_kv) * p.head_dim;
        device const ushort *query = q + head * p.head_dim;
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
        if (pair == 0u) used[0] = p.entries;
    }
}

// Each block uses the maximum over the preceding blocks of its own head.
// Preserve both the four grouped sums and the ascending value FMA chain.
kernel void qw_tiered_block_products(device const ushort *values [[buffer(0)]],
                                     device const ushort *cold [[buffer(1)]],
                                     device const uint *rows [[buffer(2)]],
                                     device const uint *blocks [[buffer(3)]],
                                     device const float *maxima [[buffer(4)]],
                                     device float *trace [[buffer(5)]],
                                     device float *partial [[buffer(6)]],
                                     constant AttentionParams &p [[buffer(7)]],
                                     uint pair [[threadgroup_position_in_grid]],
                                     uint t [[thread_index_in_threadgroup]]) {
    const uint head = pair / p.entries, index = pair % p.entries;
    device const uint *entry = blocks + QW_BLOCK_WORDS * index;
    if ((entry[1] | entry[2] | entry[3] | entry[4]) == 0u) return;
    device float *tr = trace + pair * QW_ATTN_TRACE;
    device float *dst = partial + pair * (p.head_dim + 8u);
    float running = -INFINITY;
    for (uint j = head * p.entries; j < pair; ++j) running = fmax(running, maxima[j]);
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
    const ulong channel = ulong(head / p.per_kv) * p.head_dim + t;
    float result = 0.0f;
    for (uint word = 0u; word < 4u; ++word) {
        uint bits = entry[word + 1u];
        while (bits) {
            const uint c = word * 32u + ctz(bits);
            device const ushort *value = kv_row(values, cold, rows, index, c, stride);
            result = fma(bf16_round(prob[c]), bf16_to_f32(value[channel]), result);
            bits &= bits - 1u;
        }
    }
    dst[8u + t] = result;
}
