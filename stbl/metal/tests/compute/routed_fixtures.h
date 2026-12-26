#pragma once

// Finite synthetic experts for the routed composition, their F11 encoding over one shared
// exception list, and a host reference of the whole routed chain. The writer fixtures of the weight tests
// hold two experts per group; a route needs eight.

#include <stdint.h>
#include <string.h>

#include <vector>

#include "core/f11_format.h"
#include "metal/compute/reference.h"
#include "f11_fixtures.h"

namespace stbl::metal::compute::fixtures {

// One expert's projections as BF16 words, row-major.
struct RoutedExpertWeights {
    uint32_t expert_id = 0;
    std::vector<uint16_t> gate_up;  // [2 * inter, hidden]
    std::vector<uint16_t> down;     // [hidden, inter]
};

// A finite weight: most exponents inside one 7-wide window, `outlier_prob` of them outside it,
// which the F11 encoder stores as exceptions.
inline uint16_t routed_weight(uint64_t r, double outlier_prob) {
    const double u = static_cast<double>(mix64(r) >> 11) * (1.0 / 9007199254740992.0);
    uint32_t exp_b = 118u + static_cast<uint32_t>((r >> 8) % 7u);
    if (u < outlier_prob) {
        const uint32_t bucket = static_cast<uint32_t>((r >> 16) % 14u);
        exp_b = bucket < 7u ? 111u + bucket : 118u + bucket;  // 111..117 or 125..131
    }
    return bf16_with_exponent(r, exp_b);
}

inline std::vector<RoutedExpertWeights> make_routed_experts(int32_t hidden,
                                                            int32_t inter,
                                                            const std::vector<uint32_t> &expert_ids,
                                                            uint64_t seed,
                                                            double outlier_prob) {
    std::vector<RoutedExpertWeights> out(expert_ids.size());
    for (size_t e = 0; e < expert_ids.size(); ++e) {
        out[e].expert_id = expert_ids[e];
        out[e].gate_up.resize(static_cast<size_t>(inter) * 2u * static_cast<size_t>(hidden));
        out[e].down.resize(static_cast<size_t>(hidden) * static_cast<size_t>(inter));
        uint64_t state = mix64(seed ^ (static_cast<uint64_t>(expert_ids[e]) << 32) ^ e);
        for (auto &v : out[e].gate_up) v = routed_weight(state = mix64(state), outlier_prob);
        for (auto &v : out[e].down) v = routed_weight(state = mix64(state), outlier_prob);
    }
    return out;
}

// An expert whose output is exactly the negation of `src`'s on every input: the same gate/up
// projection and a down projection with every sign flipped.
inline RoutedExpertWeights negated_expert(const RoutedExpertWeights &src, uint32_t expert_id) {
    RoutedExpertWeights out = src;
    out.expert_id = expert_id;
    for (auto &v : out.down) v = static_cast<uint16_t>(v ^ 0x8000u);
    return out;
}

// The F11 K encoding of a set of experts whose exceptions share one list, as in a layer file:
// gate/up then down of each expert, in the order given.
struct PackedRoutedExperts {
    struct Block {
        std::vector<uint8_t> bytes;  // f11::expert_block_bytes
        uint64_t exception_base = 0;  // position of the block's first exception in the list
        uint64_t exception_length = 0;
    };
    struct Expert {
        uint32_t expert_id = 0;
        Block gate_up;
        Block down;
    };
    std::vector<Expert> experts;
    // The list from position 0. Its first list_prefix bytes belong to no block of the set.
    std::vector<uint8_t> exception_list;
    uint64_t list_prefix = 0;
};

inline bool pack_routed_experts(const std::vector<RoutedExpertWeights> &experts,
                                int32_t hidden,
                                int32_t inter,
                                uint64_t list_prefix,
                                PackedRoutedExperts &out) {
    out = PackedRoutedExperts{};
    out.list_prefix = list_prefix;
    out.exception_list.assign(list_prefix, 0x5Au);
    out.experts.resize(experts.size());
    const auto pack = [&](const std::vector<uint16_t> &w, int32_t rows, int32_t k, PackedRoutedExperts::Block &b) {
        b.bytes.assign(f11::expert_block_bytes(rows, k), 0);
        b.exception_base = out.exception_list.size();
        if (!f11::encode_k(w.data(), rows, k, b.bytes.data(), out.exception_list, 0)) return false;
        b.exception_length = out.exception_list.size() - b.exception_base;
        return true;
    };
    for (size_t e = 0; e < experts.size(); ++e) {
        out.experts[e].expert_id = experts[e].expert_id;
        if (!pack(experts[e].gate_up, inter * 2, hidden, out.experts[e].gate_up) ||
            !pack(experts[e].down, hidden, inter, out.experts[e].down)) {
            return false;
        }
    }
    return true;
}

// Hand-computed weighted sums of one element: `count` BF16 inputs with FP32 weights given as
// bits, and the sum before and after its rounding.
struct WeightedSumHandCase {
    const char *label;
    uint32_t count;
    uint16_t in[8];
    uint32_t w_bits[8];
    uint32_t want_f32;
    uint16_t want_bf16;
};

inline std::vector<WeightedSumHandCase> weighted_sum_hand_cases() {
    const uint32_t one = 0x3f800000u;
    return {
        // Lanes: terms 0 and 4 share accumulator 0, so 2^-24 + 2^-24 = 2^-23 survives the add
        // to 1.0. Adding the eight terms in order would lose both.
        {"lane_pairs", 8, {0x3380u, 0x3f80u, 0, 0, 0x3380u, 0, 0, 0},
         {one, one, one, one, one, one, one, one}, 0x3f800001u, 0x3f80u},
        // The accumulators are added 0, 1, 2, 3 in turn: 1.0 absorbs each 2^-24. Pairing them
        // as (a0 + a1) + (a2 + a3) would give 0x3f800001.
        {"lane_combine_order", 4, {0x3f80u, 0, 0x3380u, 0x3380u}, {one, one, one, one}, 0x3f800000u, 0x3f80u},
        // Four accumulators, not two: terms 0 and 2 stay apart, and 1.0 absorbs each 2^-24.
        // Sharing an accumulator they would add up to 2^-23 first and give 0x3f800001.
        {"not_two_lanes", 3, {0x3380u, 0x3f80u, 0x3380u}, {one, one, one}, 0x3f800000u, 0x3f80u},
        // The weight is rounded to BF16 first: 1.00390625 is halfway and goes to 1.0. With the
        // FP32 weight the term would be bf16(1.505859375) = 0x3fc1.
        {"weight_rounded_even", 1, {0x3fc0u}, {0x3f808000u}, 0x3fc00000u, 0x3fc0u},
        // Just above halfway the weight is 1.0078125 and the product 1.51171875 is itself
        // halfway between 0x3fc1 and 0x3fc2: the term is rounded before it is added.
        {"term_rounded_even", 1, {0x3fc0u}, {0x3f808001u}, 0x3fc20000u, 0x3fc2u},
        // Every accumulator starts at +0.0, and +0.0 + -0.0 is +0.0.
        {"negative_zero_terms", 8, {0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u, 0x8000u},
         {one, one, one, one, one, one, one, one}, 0x00000000u, 0x0000u},
        {"cancel_across_lanes", 3, {0x4040u, 0xc040u, 0x3380u}, {one, one, one}, 0x33800000u, 0x3380u},
        {"cancel_in_one_lane", 5, {0x4040u, 0x3380u, 0, 0, 0xc040u}, {one, one, one, one, one}, 0x33800000u, 0x3380u},
        {"single_term", 1, {0x4020u}, {0x40000000u}, 0x40a00000u, 0x40a0u},
    };
}

// Every value of the routed chain for one input, per rank where the chain has ranks.
struct RoutedReference {
    std::vector<std::vector<float>> gate_up_f32;
    std::vector<std::vector<uint16_t>> gate_up_bf16;
    std::vector<std::vector<float>> silu_f32;  // the host's exp: a device is within kExpMaxUlp of it
    std::vector<std::vector<float>> mid_f32;
    std::vector<std::vector<uint16_t>> mid_bf16;
    std::vector<std::vector<float>> down_f32;
    std::vector<std::vector<uint16_t>> down_bf16;
    std::vector<std::vector<uint16_t>> terms_bf16;
    std::vector<float> sum_f32;
    std::vector<uint16_t> routed_bf16;
};

// Host reference of routed_experts.h. `experts` is searched by ID; false when a routed ID is
// not in it.
inline bool routed_experts_ref(const std::vector<RoutedExpertWeights> &experts,
                               int32_t hidden,
                               int32_t inter,
                               const uint32_t *expert_ids,
                               const float *weights,
                               uint32_t top_k,
                               const uint16_t *x_bf16,
                               RoutedReference &out) {
    out = RoutedReference{};
    const size_t h = static_cast<size_t>(hidden);
    const size_t n = static_cast<size_t>(inter);
    std::vector<uint16_t> down_all(h * top_k);
    std::vector<uint16_t> terms_all(h * top_k);
    for (uint32_t t = 0; t < top_k; ++t) {
        const RoutedExpertWeights *e = nullptr;
        for (const auto &cand : experts) {
            if (cand.expert_id == expert_ids[t]) e = &cand;
        }
        if (!e) return false;
        out.gate_up_f32.emplace_back(2 * n);
        out.gate_up_bf16.emplace_back(2 * n);
        gemv_bf16_ref(e->gate_up.data(), inter * 2, hidden, x_bf16, out.gate_up_f32[t].data(),
                      out.gate_up_bf16[t].data());
        out.silu_f32.emplace_back(n);
        out.mid_f32.emplace_back(n);
        out.mid_bf16.emplace_back(n);
        swiglu_bf16_ref(out.gate_up_bf16[t].data(), inter, out.mid_bf16[t].data(), out.mid_f32[t].data(),
                        out.silu_f32[t].data());
        out.down_f32.emplace_back(h);
        out.down_bf16.emplace_back(h);
        gemv_bf16_ref(e->down.data(), hidden, inter, out.mid_bf16[t].data(), out.down_f32[t].data(),
                      out.down_bf16[t].data());
        memcpy(down_all.data() + h * t, out.down_bf16[t].data(), h * 2);
    }
    out.sum_f32.resize(h);
    out.routed_bf16.resize(h);
    weighted_sum_bf16_ref(down_all.data(), h, top_k, hidden, weights, out.routed_bf16.data(), out.sum_f32.data(),
                          terms_all.data(), h);
    for (uint32_t t = 0; t < top_k; ++t) {
        out.terms_bf16.emplace_back(terms_all.begin() + static_cast<ptrdiff_t>(h * t),
                                    terms_all.begin() + static_cast<ptrdiff_t>(h * (t + 1)));
    }
    return true;
}

// x itself, or the zero of its sign when x is an FP32 subnormal: what FTZ makes of a result and
// DAZ of an operand (docs/metal/numerical-contract.md, Underflow).
inline float flush_f32_subnormal(float x) {
    const uint32_t u = f32_bits(x);
    if (((u & 0x7f800000u) == 0u) && ((u & 0x007fffffu) != 0u)) {
        return f32_from_bits(u & 0x80000000u);
    }
    return x;
}

// weighted_sum_bf16_ref on a device that flushes: every product and sum that is an FP32
// subnormal becomes the zero of its sign (FTZ), and with `flush_inputs` every subnormal operand
// is read as one too (DAZ). The executions a device's weighted sum may follow besides the IEEE one.
inline void weighted_sum_bf16_ref_ftz(const uint16_t *inputs_bf16,
                                      size_t input_stride_elems,
                                      uint32_t count,
                                      int32_t dim,
                                      const float *weights,
                                      bool flush_inputs,
                                      uint16_t *sum_bf16,
                                      float *sum_f32_opt,
                                      uint16_t *terms_bf16_opt,
                                      size_t terms_stride_elems) {
    if (dim <= 0 || count == 0) return;
    const size_t dim_u = static_cast<size_t>(dim);
    const size_t in_stride = input_stride_elems != 0 ? input_stride_elems : dim_u;
    const size_t out_terms_stride = terms_stride_elems != 0 ? terms_stride_elems : dim_u;
    for (size_t d = 0; d < dim_u; ++d) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t t = 0; t < count; ++t) {
            float y = bf16_to_f32(inputs_bf16[static_cast<size_t>(t) * in_stride + d]);
            float w = bf16_to_f32(f32_to_bf16_rne(weights[t]));
            if (flush_inputs) {
                y = flush_f32_subnormal(y);
                w = flush_f32_subnormal(w);
            }
            const float prod = flush_f32_subnormal(y * w);
            const uint16_t term = f32_to_bf16_rne(prod);
            if (terms_bf16_opt) terms_bf16_opt[static_cast<size_t>(t) * out_terms_stride + d] = term;
            float term_f = bf16_to_f32(term);
            if (flush_inputs) term_f = flush_f32_subnormal(term_f);
            acc[t & 3u] = flush_f32_subnormal(acc[t & 3u] + term_f);
        }
        float v = acc[0];
        v = flush_f32_subnormal(v + acc[1]);
        v = flush_f32_subnormal(v + acc[2]);
        v = flush_f32_subnormal(v + acc[3]);
        if (sum_f32_opt) sum_f32_opt[d] = v;
        if (sum_bf16) sum_bf16[d] = f32_to_bf16_rne(v);
    }
}

}  // namespace stbl::metal::compute::fixtures
