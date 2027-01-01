// Kernels for drafts alone, over the 4-bit weights of draft_weights.h. The main model verifies every
// draft, so they need not give the bits of the exact kernels.

#include <metal_stdlib>
using namespace metal;

#pragma STDC FP_CONTRACT OFF

inline float4 bf16_to_f32(ushort4 b) {
    return as_type<float4>(uint4(b) << 16u);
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

// Four codes, one a byte.
inline float4 codes(uint bytes) {
    return float4(as_type<uchar4>(bytes & 0x0f0f0f0fu));
}

// y = B(W x) for the eight rows of one SIMD group of 32. A lane takes 16 neighbouring values at a time,
// half the values of a scale, and reads their inputs once for all eight rows. The 8 in every code comes
// off as one sum of the inputs. k is a multiple of 512, so all lanes do the same number of turns.
inline void draft_rows(device const uchar *w, device const ushort4 *x, device ushort *y, uint k, uint lane) {
    const uint pitch = k / 2u + k / 16u;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = lane * 16u; i < k; i += 512u) {
        device const ushort4 *in = x + i / 4u;
        const float4 x0 = bf16_to_f32(in[0]);
        const float4 x1 = bf16_to_f32(in[1]);
        const float4 x2 = bf16_to_f32(in[2]);
        const float4 x3 = bf16_to_f32(in[3]);
        const float4 sums = (x0 + x1) + (x2 + x3);
        const float eights = 8.0f * ((sums.x + sums.y) + (sums.z + sums.w));
        #pragma unroll(8)
        for (uint r = 0u; r < 8u; ++r) {
            device const uchar *row = w + r * pitch;
            const uint2 c = *(device const uint2 *)(row + i / 2u);
            const ushort scale = ((device const ushort *)(row + k / 2u))[i / 32u];
            float4 v = codes(c.x) * x0;
            v = fma(codes(c.y), x1, v);
            v = fma(codes(c.x >> 4u), x2, v);
            v = fma(codes(c.y >> 4u), x3, v);
            acc[r] = fma(as_type<float>(uint(scale) << 16u), ((v.x + v.y) + (v.z + v.w)) - eights, acc[r]);
        }
    }
    #pragma unroll(8)
    for (uint r = 0u; r < 8u; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            y[r] = f32_to_bf16_rne(sum);
        }
    }
}

struct DraftHeadParams {
    uint rows;  // a multiple of 8
    uint k;
};

// The logits of the first p.rows tokens. Four SIMD groups a threadgroup.
kernel void qw_draft_head(device const uchar *w [[buffer(0)]],
                          device const ushort4 *x [[buffer(1)]],
                          device ushort *y [[buffer(2)]],
                          constant DraftHeadParams &p [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint row = (group * 4u + sg) * 8u;
    if (row >= p.rows) {
        return;
    }
    draft_rows(w + ulong(row) * (p.k / 2u + p.k / 16u), x, y + row, p.k, lane);
}

struct DraftRouteParams {
    uint experts;  // also the threads of the one threadgroup
    uint top_k;    // at most 8
};

// The experts of the top_k largest router logits in rank order, the lower id first among equal ones, and the
// softmax over those logits alone: the weights that select_routes gives, up to the rounding.
kernel void qw_draft_routes(device const ushort *logits [[buffer(0)]],
                            device uint *ids [[buffer(1)]],
                            device float *weights [[buffer(2)]],
                            constant DraftRouteParams &p [[buffer(3)]],
                            uint i [[thread_index_in_threadgroup]]) {
    threadgroup float top[8];
    const float mine = as_type<float>(uint(logits[i]) << 16u);
    uint rank = 0u;
    for (uint j = 0u; j < p.experts; ++j) {
        const float other = as_type<float>(uint(logits[j]) << 16u);
        rank += uint(other > mine || (other == mine && j < i));
    }
    if (rank < p.top_k) {
        ids[rank] = i;
        top[rank] = mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < p.top_k) {
        float sum = 0.0f;
        for (uint t = 0u; t < p.top_k; ++t) {
            sum += precise::exp(top[t] - top[0]);
        }
        weights[i] = precise::exp(top[i] - top[0]) / sum;
    }
}

struct DraftExpertParams {
    uint rows;    // of one matrix, a multiple of 8
    uint k;
    uint top_k;
    uint experts;
    uint first;   // bytes from an expert's start to the matrix
    uint stride;  // bytes from one expert to the next
    uint x_step;  // words from one rank's input to the next, 0 if all share one
    uint y_step;
};

// One matrix of every routed expert, rank after rank.
kernel void qw_draft_experts(device const uchar *w [[buffer(0)]],
                             device const uint *ids [[buffer(1)]],
                             device const ushort4 *x [[buffer(2)]],
                             device ushort *y [[buffer(3)]],
                             constant DraftExpertParams &p [[buffer(4)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint at = (group * 4u + sg) * 8u;
    const uint rank = at / p.rows, row = at % p.rows;
    if (rank >= p.top_k) {
        return;
    }
    // No id may lead out of the buffer. Router logits that are NaN can leave one unwritten.
    const ulong expert = min(ids[rank], p.experts - 1u);
    draft_rows(w + expert * p.stride + p.first + row * (p.k / 2u + p.k / 16u), x + rank * p.x_step / 4u,
               y + rank * p.y_step + row, p.k, lane);
}

struct DraftSumParams {
    uint dim;
    uint top_k;
    uint step;  // words from one rank's vector to the next
};

// The weighted sum of the routed experts.
kernel void qw_draft_sum(device const ushort *terms [[buffer(0)]],
                         device const float *weights [[buffer(1)]],
                         device ushort *out [[buffer(2)]],
                         constant DraftSumParams &p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= p.dim) {
        return;
    }
    float sum = 0.0f;
    for (uint t = 0u; t < p.top_k; ++t) {
        sum = fma(as_type<float>(uint(terms[t * p.step + i]) << 16u), weights[t], sum);
    }
    out[i] = f32_to_bf16_rne(sum);
}
