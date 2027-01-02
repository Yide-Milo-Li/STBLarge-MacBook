// QSA over the selected positions alone, for all columns of a forward or a tile in one dispatch a stage.
//
// qw_qsa_attention of kernels_qwen4.metal defines the numbers. It walks blocks of 128 positions,
// and at 64K a query's 512 groups of four can lie in as many blocks. Here a list names the
// groups, ascending, and no thread visits a slot that holds none. The results keep their bits:
//   - a logit is the same FMA chain over the head.
//   - a maximum does not depend on the order. Its zero may have the other sign, and exp2 of a
//     difference with either zero is the same.
//   - an empty slot has p = exp2(-inf) = +0. Adding +0 changes no partial sum, since p >= 0 and
//     a sum that starts at +0 never becomes -0. Leaving it out keeps the order of the others.
//   - the FMA chain over the values of a block and the steps from block to block are the same,
//     computed for four neighbouring outputs at once.

#include <metal_stdlib>
using namespace metal;

// A multiply and an add are fused only where fma() is written.
#pragma STDC FP_CONTRACT OFF

#define QW_LIST_MAX 516u        // groups of the longest list: kCompactGroups of qsa_compact.h
#define QW_SELECT_THREADS 256u  // eight SIMD-groups
#define QW_AHEAD 4u             // groups whose values a thread loads before it adds them

// An entry of a list: the group of four positions, then the mask of its selected slots. Slots are
// in groups of 4, sections of 32 (QW_BLOCK_SUM) and blocks of 128 positions.
inline uint group_of(uint entry) { return entry >> 4; }
inline uint section_of(uint entry) { return entry >> 7; }
inline uint block_of(uint entry) { return entry >> 9; }

inline float4 widen_bf16(ushort4 x) {
    return float4(as_type<bfloat4>(x));
}

inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

inline ushort f32_to_bf16_rne(float x) {
    const uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x0040u);
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_round(float x) {
    return bf16_to_f32(f32_to_bf16_rne(x));
}

inline float sigmoid_precise(float x) {
    return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

struct CompactParams {
    uint columns;
    uint heads;
    uint kv_heads;
    uint head_dim;  // a multiple of 32
    uint stride;    // entries from one column's list to the next, at most QW_LIST_MAX
    uint longest;   // entries of the longest list of this dispatch
    uint first;     // the first column's position
    float scale;    // fp32(1 / sqrt(head_dim))
};

// One thread a slot: y = (q . k * scale + 0) * log2(e), -inf for a slot that is not selected.
// Neighbouring threads share the key rows of a group across the heads of one key head.
// logits is [columns][heads][stride][4], as are the probabilities below.
kernel void qw_compact_logits(device const ushort4 *q [[buffer(0)]],
                              device const ushort4 *keys [[buffer(1)]],
                              device const uint *counts [[buffer(2)]],
                              device const uint *lists [[buffer(3)]],
                              device float *logits [[buffer(4)]],
                              constant CompactParams &p [[buffer(5)]],
                              uint i [[thread_position_in_grid]]) {
    const uint slot = i % 4u, head = i / 4u % p.heads, task = i / 4u / p.heads;
    const uint column = task / p.longest, index = task % p.longest;
    if (column >= p.columns || index >= counts[column]) return;
    const uint entry = lists[column * p.stride + index];
    float y = -INFINITY;
    if (((entry >> slot) & 1u) != 0u) {
        const uint quads = p.head_dim / 4u;
        const ulong row = (ulong(group_of(entry)) * 4u + slot) * p.kv_heads + head / (p.heads / p.kv_heads);
        device const ushort4 *query = q + (column * p.heads + head) * quads;
        device const ushort4 *key = keys + row * quads;
        float score = 0.0f;
        for (uint c = 0u; c < quads; ++c) {
            const float4 a = widen_bf16(query[c]), b = widen_bf16(key[c]);
            score = fma(a.x, b.x, score);
            score = fma(a.y, b.y, score);
            score = fma(a.z, b.z, score);
            score = fma(a.w, b.w, score);
        }
        const float scaled = score * p.scale;
        const float plus = scaled + 0.0f;
        y = plus * 1.4426950408889634074f;
    }
    logits[((column * p.heads + head) * p.stride + index) * 4u + slot] = y;
}

// One threadgroup a column and head. With m the running maximum over the blocks:
//   p = exp2(y - m of its block), written as P = B(p)
//   r = exp2(the previous m - m) where m rises, otherwise 1, written at a block's first entry
//   sum = r * sum, then the four section sums of the block as in QW_BLOCK_SUM
// r = 1 leaves the sum as it is, so its product needs no test for a rise.
kernel void qw_compact_weights(device const float *logits [[buffer(0)]],
                               device const uint *counts [[buffer(1)]],
                               device const uint *lists [[buffer(2)]],
                               device ushort *probs [[buffer(3)]],
                               device float *rescale [[buffer(4)]],
                               device float *sums [[buffer(5)]],
                               constant CompactParams &p [[buffer(6)]],
                               uint task [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]],
                               uint threads [[threads_per_threadgroup]]) {
    const uint column = task / p.heads, n = counts[column];
    device const uint *list = lists + column * p.stride;
    device const float *y = logits + task * p.stride * 4u;
    threadgroup float prob[4u * QW_LIST_MAX];
    threadgroup float maxima[QW_LIST_MAX];
    threadgroup float rises[QW_LIST_MAX];  // r, at a block's first entry
    threadgroup float parts[QW_LIST_MAX];  // a section's sum, at its first entry
    for (uint i = t; i < n; i += threads) {
        float m = -INFINITY;
        for (uint s = 0u; s < 4u; ++s) m = fmax(m, y[4u * i + s]);
        maxima[i] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
        for (uint i = 1u; i < n; ++i) maxima[i] = fmax(maxima[i - 1u], maxima[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < n; i += threads) {
        const uint block = block_of(list[i]);
        uint first = i, last = i;
        while (first > 0u && block_of(list[first - 1u]) == block) --first;
        while (last + 1u < n && block_of(list[last + 1u]) == block) ++last;
        const float before = first > 0u ? maxima[first - 1u] : -INFINITY;
        const float now = maxima[last];
        const float shift = now == -INFINITY ? 0.0f : now;
        if (i == first) {
            const float r = before < now ? exp2(before - now) : 1.0f;
            rises[i] = r;
            rescale[task * p.stride + i] = r;
        }
        for (uint s = 0u; s < 4u; ++s) {
            const float v = exp2(y[4u * i + s] - shift);
            prob[4u * i + s] = v;
            probs[(task * p.stride + i) * 4u + s] = f32_to_bf16_rne(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < n; i += threads) {
        const uint section = section_of(list[i]);
        if (i > 0u && section_of(list[i - 1u]) == section) continue;
        // Partial j takes the columns 2 j and 2 j + 1 of every eight: an even group of four
        // belongs to the first two partials, an odd one to the others.
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint j = i; j < n && section_of(list[j]) == section; ++j) {
            const uint pair = 2u * (group_of(list[j]) & 1u);
            part[pair] = part[pair] + prob[4u * j];
            part[pair] = part[pair] + prob[4u * j + 1u];
            part[pair + 1u] = part[pair + 1u] + prob[4u * j + 2u];
            part[pair + 1u] = part[pair + 1u] + prob[4u * j + 3u];
        }
        parts[i] = (part[0] + part[1]) + (part[2] + part[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
        float sum = 0.0f;
        for (uint i = 0u; i < n; ++i) {
            const uint entry = list[i], previous = i > 0u ? list[i - 1u] : ~0u;
            if (i == 0u || block_of(entry) != block_of(previous)) sum = sum * rises[i];
            if (i == 0u || section_of(entry) != section_of(previous)) sum = sum + parts[i];
        }
        sums[task] = sum;
    }
}

// One thread for four neighbouring outputs of a column and head, over its whole list. O is the
// FMA chain of P * v over a block, D the output so far, both from 0:
//   D = O in block 0, fma(r, D, O) in later blocks, and in the block of the column's position
//       a = 1 / sum, D = a * O in block 0, otherwise fma(a, O, (a * r) * D)
// A list without an entry in that block still takes the last step, with O = 0 and r = 1.
// Then o = B(B(D) * B(sigmoid(gate))). qraw holds the query words, then the gate, of each head.
//
// Reading QW_AHEAD groups ahead of the chain keeps it from waiting for each row in turn. Storing O
// by block instead would write more bytes at 64K than the selected keys and values have.
kernel void qw_compact_values(device const ushort4 *qraw [[buffer(0)]],
                              device const ushort4 *values [[buffer(1)]],
                              device const uint *counts [[buffer(2)]],
                              device const uint *lists [[buffer(3)]],
                              device const ushort4 *probs [[buffer(4)]],
                              device const float *rescale [[buffer(5)]],
                              device const float *sums [[buffer(6)]],
                              device ushort *o [[buffer(7)]],
                              device float *closed [[buffer(8)]],
                              constant CompactParams &p [[buffer(9)]],
                              uint i [[thread_position_in_grid]]) {
    const uint quads = p.head_dim / 4u, task = i / quads, quad = i % quads;
    const uint column = task / p.heads, head = task % p.heads;
    if (column >= p.columns) return;
    const uint n = counts[column];
    if (n == 0u) {
        // A score was not finite. The output projection is already encoded in this batch.
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) o[4u * i + c] = 0u;
        return;
    }
    device const uint *list = lists + column * p.stride;
    device const ushort4 *prob = probs + task * p.stride;
    device const float *rise = rescale + task * p.stride;
    const ulong row = ulong(p.kv_heads) * quads;
    device const ushort4 *value = values + head / (p.heads / p.kv_heads) * quads + quad;

    float4 d = float4(0.0f), sum = float4(0.0f);
    float r = 1.0f;
    uint block = block_of(list[0]);
    for (uint first = 0u; first < n; first += QW_AHEAD) {
        uint entries[QW_AHEAD];
        float rises[QW_AHEAD];
        ushort4 weights[QW_AHEAD], rows[4u * QW_AHEAD];
        #pragma unroll
        for (uint g = 0u; g < QW_AHEAD; ++g) {
            // Past the end the last entry is read again and not used. A slot that is not selected
            // reads a selected one: its own row may be another column's or not written yet.
            const uint at = min(first + g, n - 1u), entry = list[at];
            entries[g] = entry;
            rises[g] = rise[at];
            weights[g] = prob[at];
            const uint spare = ctz(entry & 15u);
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint slot = ((entry >> s) & 1u) != 0u ? s : spare;
                rows[4u * g + s] = value[(ulong(group_of(entry)) * 4u + slot) * row];
            }
        }
        #pragma unroll
        for (uint g = 0u; g < QW_AHEAD; ++g) {
            if (first + g < n) {
                const uint entry = entries[g];
                if (first + g == 0u) {
                    r = rises[g];
                } else if (block_of(entry) != block) {
                    d = block == 0u ? sum : fma(float4(r), d, sum);
                    sum = float4(0.0f);
                    r = rises[g];
                    block = block_of(entry);
                }
                const float4 w = widen_bf16(weights[g]);
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    if (((entry >> s) & 1u) != 0u) sum = fma(float4(w[s]), widen_bf16(rows[4u * g + s]), sum);
                }
            }
        }
    }
    const uint closing = (p.first + column) / 128u;
    const float total = sums[task];
    const float a = 1.0f / (total == 0.0f ? 1.0f : total);
    if (block != closing) {
        d = block == 0u ? sum : fma(float4(r), d, sum);
        sum = float4(0.0f);
        r = 1.0f;
        block = closing;  // never block 0, which has entries whenever it closes
    }
    if (block == 0u) {
        d = float4(a) * sum;
    } else {
        const float ar = a * r;
        const float4 kept = float4(ar) * d;
        d = fma(float4(a), sum, kept);
    }
    const ushort4 gate = qraw[(task * 2u + 1u) * quads + quad];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        closed[4u * i + c] = d[c];
        const float s = sigmoid_precise(bf16_to_f32(gate[c]));
        o[4u * i + c] = f32_to_bf16_rne(bf16_round(d[c]) * bf16_round(s));
    }
}

struct CompactSelectParams {
    uint first;   // the first column's position
    uint keep;    // complete groups a query attends to
    uint scores;  // FP32 values from one column's scores to the next
    uint stride;  // entries from one column's list to the next
};

// A key that orders finite scores as unsigned integers, with both zeros equal.
inline uint score_key(uint code) {
    const uint bits = (code & 0x7fffffffu) == 0u ? 0u : code;
    return (bits >> 31u) != 0u ? ~bits : bits ^ 0x80000000u;
}

// The sum over the eight SIMD-groups of a selection, for every thread.
#define QW_SELECT_SUM(total, value)                              \
    {                                                            \
        const uint share = simd_sum(value);                      \
        if (lane == 0u) tally[sg] = share;                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);         \
        total = 0u;                                              \
        for (uint j = 0u; j < 8u; ++j) total += tally[j];        \
        threadgroup_barrier(mem_flags::mem_threadgroup);         \
    }

// The list of a column: the `keep` groups with the highest scores, equal scores to the lower
// group, then the positions after the last complete group. One threadgroup a column, each thread
// with an equal run of its groups. A column that keeps every group has its list from the host.
// A score that is not finite leaves the count at zero.
kernel void qw_compact_select(device const uint *scores [[buffer(0)]],
                              device uint *counts [[buffer(1)]],
                              device uint *lists [[buffer(2)]],
                              constant CompactSelectParams &p [[buffer(3)]],
                              uint column [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tally[8];
    threadgroup uint above[QW_SELECT_THREADS];
    threadgroup uint ties[QW_SELECT_THREADS];
    const uint positions = p.first + column + 1u, groups = positions / 4u;
    if (groups <= p.keep) return;
    const uint t = sg * 32u + lane;
    const uint span = (groups + QW_SELECT_THREADS - 1u) / QW_SELECT_THREADS;
    const uint begin = min(t * span, groups), end = min(begin + span, groups);
    device const uint *score = scores + column * p.scores;

    uint bad = 0u;
    for (uint i = begin; i < end; ++i) bad |= uint((score[i] & 0x7f800000u) == 0x7f800000u);
    uint invalid;
    QW_SELECT_SUM(invalid, bad)
    if (invalid != 0u) {
        if (t == 0u) counts[column] = 0u;
        return;
    }
    // The largest key with at least `keep` groups at or above it. If exactly `keep` are, the
    // bits found so far already separate them from the rest.
    uint pivot = 0u;
    for (uint bit = 0x80000000u; bit != 0u; bit >>= 1u) {
        const uint candidate = pivot | bit;
        uint count = 0u;
        for (uint i = begin; i < end; ++i) count += uint(score_key(score[i]) >= candidate);
        uint total;
        QW_SELECT_SUM(total, count)
        if (total >= p.keep) pivot = candidate;
        if (total == p.keep) break;
    }
    uint higher = 0u, equal = 0u;
    for (uint i = begin; i < end; ++i) {
        const uint key = score_key(score[i]);
        higher += uint(key > pivot);
        equal += uint(key == pivot);
    }
    above[t] = higher;
    ties[t] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
        // What the higher scores leave goes to the ties in the order of their groups.
        // Afterwards `ties` holds how many a thread takes and `above` where its entries begin.
        uint room = p.keep, next = 0u;
        for (uint j = 0u; j < QW_SELECT_THREADS; ++j) room -= above[j];
        for (uint j = 0u; j < QW_SELECT_THREADS; ++j) {
            const uint taken = min(ties[j], room), own = above[j] + taken;
            room -= taken;
            ties[j] = taken;
            above[j] = next;
            next += own;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *list = lists + column * p.stride;
    uint at = above[t], left = ties[t];
    for (uint i = begin; i < end; ++i) {
        const uint key = score_key(score[i]);
        const bool tied = key == pivot && left != 0u;
        if (key > pivot || tied) list[at++] = (i << 4) | 15u;
        left -= uint(tied);
    }
    if (t == 0u) {
        const uint tail = positions % 4u;
        if (tail != 0u) list[p.keep] = (groups << 4) | ((1u << tail) - 1u);
        counts[column] = p.keep + uint(tail != 0u);
    }
}

struct CompactScoreParams {
    uint columns;
    uint heads;
    uint dim;     // a multiple of 32
    uint first;   // the first column's position
    uint keep;    // a column with no more complete groups than this needs no scores
    uint stride;  // FP32 values from one column's scores to the next
    float scale;  // fp32(1 / sqrt(dim))
};

// qw_idx_scores with one thread a pooled key, for every column. lanes[k] holds the sums of that
// kernel's lanes 4 k to 4 k + 3, and the additions below pair them as its simd_tree_sum does.
kernel void qw_compact_scores(device const ushort4 *q [[buffer(0)]],
                              device const ushort4 *pooled [[buffer(1)]],
                              device float *scores [[buffer(2)]],
                              constant CompactScoreParams &p [[buffer(3)]],
                              uint group [[thread_position_in_grid]]) {
    const uint quads = p.dim / 4u;
    device const ushort4 *key = pooled + ulong(group) * quads;
    for (uint column = 0u; column < p.columns; ++column) {
        const uint groups = (p.first + column + 1u) / 4u;
        if (groups <= p.keep || group >= groups) continue;
        float score = 0.0f;
        for (uint h = 0u; h < p.heads; ++h) {
            device const ushort4 *query = q + (column * p.heads + h) * quads;
            float4 lanes[8];
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) lanes[k] = float4(0.0f);
            for (uint c = 0u; c < quads; c += 8u) {
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) {
                    const float4 prod = widen_bf16(query[c + k]) * widen_bf16(key[c + k]);
                    lanes[k] = lanes[k] + prod;
                }
            }
            float tree[8];
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) tree[k] = (lanes[k].x + lanes[k].y) + (lanes[k].z + lanes[k].w);
            const float dot = ((tree[0] + tree[1]) + (tree[2] + tree[3])) + ((tree[4] + tree[5]) + (tree[6] + tree[7]));
            score = score + (dot > 0.0f ? dot : 0.0f);
        }
        scores[column * p.stride + group] = score * p.scale;
    }
}
