#pragma once

// A synthetic Qwen4 MoE layer around the routed experts of routed_fixtures.h: a router whose
// logits the fixture steers, a shared expert and its gate row, and a host reference of the
// whole sublayer that shares no code with the staging or the planning it is compared with.

#include <stdint.h>
#include <string.h>

#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "routed_fixtures.h"

namespace stbl::metal::compute::fixtures {

// The input column every steered row has its boost in. The input holds exactly 1.0 there, so
// a row's boost enters its dot product unscaled.
constexpr int32_t kBoostColumn = 37;

// How the router sees one expert. Experts that share row_seed and boost have the same row, so
// their logits, and with them their scores, are equal bit for bit.
struct RouterRow {
    uint32_t expert_id = 0;
    float boost = 0.0f;  // a BF16 value
    uint64_t row_seed = 0;
};

// A small finite weight, about 2^-9 .. 2^-6 in magnitude: over a few thousand columns the dot
// product with a unit-scale input stays well below the boosts that order the experts.
inline uint16_t noise_weight(uint64_t r) {
    return bf16_with_exponent(r, 118u + static_cast<uint32_t>((r >> 8) % 4u));
}

inline std::vector<uint16_t> noise_row(int32_t hidden, uint64_t row_seed, float boost) {
    std::vector<uint16_t> row(static_cast<size_t>(hidden));
    uint64_t state = mix64(row_seed);
    for (auto &v : row) v = noise_weight(state = mix64(state));
    row[kBoostColumn] = f32_to_bf16_rne(boost);
    return row;
}

// The router's [num_experts, hidden] matrix. Experts not named in `rows` get `rest_boost`, far
// below every named one, and a row of their own.
inline std::vector<uint16_t> make_router(int32_t hidden,
                                         uint32_t num_experts,
                                         const std::vector<RouterRow> &rows,
                                         float rest_boost,
                                         uint64_t seed) {
    std::vector<uint16_t> w(static_cast<size_t>(num_experts) * static_cast<size_t>(hidden));
    for (uint32_t e = 0; e < num_experts; ++e) {
        float boost = rest_boost;
        uint64_t row_seed = mix64(seed ^ (0x5151ull << 32) ^ e);
        for (const RouterRow &r : rows) {
            if (r.expert_id == e) {
                boost = r.boost;
                row_seed = r.row_seed;
            }
        }
        const auto row = noise_row(hidden, row_seed, boost);
        memcpy(w.data() + static_cast<size_t>(e) * static_cast<size_t>(hidden), row.data(), row.size() * 2);
    }
    return w;
}

// A dense finite input with exactly 1.0 in the boost column.
inline std::vector<uint16_t> make_sublayer_input(int32_t hidden, uint64_t seed) {
    auto x = make_dense_bf16_vec(static_cast<size_t>(hidden), seed, 1.0f);
    x[kBoostColumn] = 0x3f80u;
    return x;
}

// One arrangement of the router over a set of loaded experts, with the gate the shared expert
// gets beside it.
struct SublayerScenario {
    const char *name;
    std::vector<RouterRow> rows;
    float gate_boost;
};

// Boost of every expert a scenario does not name: no such expert can reach the top eight.
constexpr float kUnloadedBoost = -8.0f;

// The routings the sublayer has to be shown on. `loaded` holds at least 16 expert IDs in
// increasing order; `unloaded` is an expert outside it.
inline std::vector<SublayerScenario> sublayer_scenarios(const std::vector<uint32_t> &loaded,
                                                        uint32_t unloaded,
                                                        uint64_t seed) {
    const auto own_seed = [&](uint32_t i) { return mix64(seed ^ (0xabcull << 40) ^ i); };
    std::vector<SublayerScenario> out;

    // Sixteen distinct logits 0.75 apart: skewed weights, and a gate that is fully open.
    SublayerScenario skewed{"skewed", {}, 20.0f};
    for (uint32_t i = 0; i < 16; ++i) skewed.rows.push_back({loaded[(i * 5u) % 16u], 12.0f - 0.75f * i, own_seed(i)});
    out.push_back(skewed);

    // Seven clear winners, then two experts with one row: they tie for the eighth place and
    // the lower ID takes it. Negative gate.
    SublayerScenario cut{"tie_at_cut", {}, -3.0f};
    for (uint32_t i = 0; i < 7; ++i) cut.rows.push_back({loaded[15u - i], 12.0f - 0.5f * i, own_seed(100 + i)});
    cut.rows.push_back({loaded[2], 6.0f, own_seed(150)});
    cut.rows.push_back({loaded[6], 6.0f, own_seed(150)});
    for (uint32_t i = 0; i < 7; ++i) {
        const uint32_t pos = i < 2 ? i : (i < 5 ? i + 1 : i + 2);  // the loaded experts not yet used
        cut.rows.push_back({loaded[pos], 2.0f, own_seed(160 + i)});
    }
    out.push_back(cut);

    // A pair and a triple of equal scores inside the top eight: their order is the one the
    // sorting network leaves them in.
    SublayerScenario inside{"tie_inside", {}, 0.5f};
    inside.rows.push_back({loaded[9], 11.0f, own_seed(200)});
    inside.rows.push_back({loaded[1], 11.0f, own_seed(200)});
    inside.rows.push_back({loaded[14], 9.0f, own_seed(201)});
    inside.rows.push_back({loaded[4], 9.0f, own_seed(201)});
    inside.rows.push_back({loaded[11], 9.0f, own_seed(201)});
    inside.rows.push_back({loaded[0], 12.0f, own_seed(202)});
    inside.rows.push_back({loaded[15], 10.0f, own_seed(203)});
    inside.rows.push_back({loaded[7], 8.0f, own_seed(204)});
    {
        uint32_t i = 0;
        for (uint32_t pos : {2u, 3u, 5u, 6u, 8u, 10u, 12u, 13u}) inside.rows.push_back({loaded[pos], 3.0f, own_seed(210 + i++)});
    }
    out.push_back(inside);

    // One boost for all sixteen: the rows' noise alone orders them, the weights are close,
    // and the gate is closed.
    SublayerScenario flat{"flat", {}, -20.0f};
    for (uint32_t i = 0; i < 16; ++i) flat.rows.push_back({loaded[i], 8.0f, own_seed(300 + i)});
    out.push_back(flat);

    // One row for all sixteen: a sixteen-way tie. The eight lowest IDs are routed, with eight
    // equal weights.
    SublayerScenario tied{"all_tied", {}, 2.0f};
    for (uint32_t i = 0; i < 16; ++i) tied.rows.push_back({loaded[i], 8.0f, own_seed(400)});
    out.push_back(tied);

    // The best expert has no ready slot.
    SublayerScenario missing{"missing_slot", skewed.rows, 1.0f};
    missing.rows.push_back({unloaded, 14.0f, own_seed(500)});
    out.push_back(missing);
    return out;
}

// The shared expert in the shapes of the checkpoint: separate gate and up projections and a
// one-row gate.
struct SharedExpertWeights {
    std::vector<uint16_t> gate;      // [shared_inter, hidden]
    std::vector<uint16_t> up;        // [shared_inter, hidden]
    std::vector<uint16_t> down;      // [hidden, shared_inter]
    std::vector<uint16_t> gate_row;  // [1, hidden]
};

// gate_boost steers s = B(gate_row x): the sigmoid of the gate is about sigmoid(gate_boost).
inline SharedExpertWeights make_shared_expert(int32_t hidden, int32_t shared_inter, float gate_boost, uint64_t seed) {
    SharedExpertWeights out;
    const size_t n = static_cast<size_t>(shared_inter) * static_cast<size_t>(hidden);
    out.gate.resize(n);
    out.up.resize(n);
    out.down.resize(n);
    uint64_t state = mix64(seed ^ 0x7a7aull);
    for (auto &v : out.gate) v = routed_weight(state = mix64(state), 0.03);
    for (auto &v : out.up) v = routed_weight(state = mix64(state), 0.03);
    for (auto &v : out.down) v = routed_weight(state = mix64(state), 0.03);
    out.gate_row = noise_row(hidden, mix64(seed ^ 0x9191ull), gate_boost);
    return out;
}

// Every value of the sublayer for one input.
struct SublayerReference {
    std::vector<float> logits_f32;
    std::vector<uint16_t> logits_bf16;
    std::vector<float> scores;
    stbl::models::qwen4_moe::metal::RouteSelection routes;  // as used: recomputed or replayed
    RoutedReference routed;

    std::vector<float> shared_gate_up_f32;  // gate values, then up values
    std::vector<uint16_t> shared_gate_up_bf16;
    std::vector<float> shared_silu_f32;  // the host's exp: a device is within kExpMaxUlp of it
    std::vector<float> shared_mid_f32;
    std::vector<uint16_t> shared_mid_bf16;
    std::vector<float> shared_down_f32;
    std::vector<uint16_t> shared_down_bf16;
    float gate_f32 = 0.0f;
    uint16_t gate_bf16 = 0;  // s
    float sig_f32 = 0.0f;    // the host's own, also when the reference is anchored at another
    std::vector<uint16_t> gated_bf16;
    std::vector<uint16_t> out_bf16;
};

// Host reference of moe_sublayer.h. With `replay` the routes are taken from it instead of the
// router, whose logits and scores are computed all the same. With `sig_anchor` the gated vector
// and the output are computed from that FP32 sigmoid, the one a device traced, instead of the
// host's own (moe_combine_ref). False when route selection fails or a routed expert is not in
// `experts`.
inline bool moe_sublayer_ref(const stbl::models::qwen4_moe::metal::MoeSublayerShape &shape,
                             const std::vector<uint16_t> &router,
                             const SharedExpertWeights &shared,
                             const std::vector<RoutedExpertWeights> &experts,
                             const uint16_t *x_bf16,
                             const stbl::models::qwen4_moe::metal::RouteSelection *replay,
                             SublayerReference &out,
                             const float *sig_anchor = nullptr) {
    using namespace stbl::models::qwen4_moe::metal;
    out = SublayerReference{};
    const int32_t hidden = shape.routed.hidden;
    const int32_t inter = shape.shared_inter;
    const size_t h = static_cast<size_t>(hidden);
    const size_t n = static_cast<size_t>(inter);
    const size_t experts_n = shape.routed.num_experts;

    out.logits_f32.resize(experts_n);
    out.logits_bf16.resize(experts_n);
    gemv_bf16_ref(router.data(), static_cast<int32_t>(experts_n), hidden, x_bf16, out.logits_f32.data(),
                  out.logits_bf16.data());
    out.scores.resize(experts_n);
    ComputeError err;
    RouteSelection selected;
    if (!select_routes(out.logits_bf16.data(), shape.routed, selected, out.scores.data(), err)) return false;
    out.routes = replay ? *replay : selected;
    if (!routed_experts_ref(experts, hidden, shape.routed.inter, out.routes.expert_ids, out.routes.weights,
                            shape.routed.top_k, x_bf16, out.routed)) {
        return false;
    }

    // Gate and up as the two projections they are in the checkpoint, not as one merged matrix.
    out.shared_gate_up_f32.resize(2 * n);
    out.shared_gate_up_bf16.resize(2 * n);
    gemv_bf16_ref(shared.gate.data(), inter, hidden, x_bf16, out.shared_gate_up_f32.data(),
                  out.shared_gate_up_bf16.data());
    gemv_bf16_ref(shared.up.data(), inter, hidden, x_bf16, out.shared_gate_up_f32.data() + n,
                  out.shared_gate_up_bf16.data() + n);
    out.shared_silu_f32.resize(n);
    out.shared_mid_f32.resize(n);
    out.shared_mid_bf16.resize(n);
    swiglu_bf16_ref(out.shared_gate_up_bf16.data(), inter, out.shared_mid_bf16.data(), out.shared_mid_f32.data(),
                    out.shared_silu_f32.data());
    out.shared_down_f32.resize(h);
    out.shared_down_bf16.resize(h);
    gemv_bf16_ref(shared.down.data(), hidden, inter, out.shared_mid_bf16.data(), out.shared_down_f32.data(),
                  out.shared_down_bf16.data());
    // The gate as the one-row projection it is.
    gemv_bf16_ref(shared.gate_row.data(), 1, hidden, x_bf16, &out.gate_f32, &out.gate_bf16);

    out.gated_bf16.resize(h);
    out.out_bf16.resize(h);
    moe_combine_ref(out.gate_bf16, out.shared_down_bf16.data(), out.routed.routed_bf16.data(), hidden,
                    out.out_bf16.data(), out.gated_bf16.data(), &out.sig_f32, sig_anchor);
    return true;
}

// A gate whose host sigmoid is so close to a BF16 rounding boundary that an exp a few ULP off
// rounds it to the other word: the case the sigmoid anchor of moe_combine_ref is for.
struct BoundaryGate {
    bool found = false;
    uint16_t gate = 0;
    float sig = 0.0f;     // the host's sigmoid of the gate
    float across = 0.0f;  // the nearest FP32 value that rounds to another BF16 word
};

// The first finite gate, in order of its BF16 word, whose sigmoid has such a value within
// max_ulp FP32 steps.
inline BoundaryGate find_boundary_gate(uint32_t max_ulp) {
    const uint16_t one = 0x3f80u;
    for (uint32_t b = 0; b < 65536u; ++b) {
        const uint16_t gate = static_cast<uint16_t>(b);
        if (!bf16_is_finite(gate)) continue;
        float sig = 0.0f;
        moe_combine_ref(gate, &one, nullptr, 1, nullptr, nullptr, &sig);
        if ((f32_bits(sig) & 0x7f800000u) == 0u) continue;  // a device may flush a subnormal
        for (uint32_t step = 1; step <= max_ulp; ++step) {
            for (const uint32_t bits : {f32_bits(sig) + step, f32_bits(sig) - step}) {
                const float across = f32_from_bits(bits);
                if (f32_to_bf16_rne(across) != f32_to_bf16_rne(sig)) return {true, gate, sig, across};
            }
        }
    }
    return {};
}

// A shared expert's gate row that gives exactly `gate` as s on an input of make_sublayer_input:
// zeros, and the gate in the column where the input holds 1.0.
inline std::vector<uint16_t> exact_gate_row(int32_t hidden, uint16_t gate) {
    std::vector<uint16_t> row(static_cast<size_t>(hidden), 0x0000u);
    row[kBoostColumn] = gate;
    return row;
}

// Hand-computed combine cases of one element: the gate s, the shared and the routed value, and
// the rounded sigmoid, the gated value and the output they give. The sigmoids are exact (s = 0,
// or saturated) or far from a BF16 rounding boundary, so the cases do not depend on the last
// bit of exp.
struct CombineHandCase {
    const char *label;
    uint16_t gate;
    uint16_t shared;
    uint16_t routed;
    uint16_t want_sig_bf16;
    uint16_t want_gated;
    uint16_t want_out;
};

inline std::vector<CombineHandCase> combine_hand_cases() {
    return {
        // sigmoid(0) = 0.5 exactly.
        {"half_gate", 0x0000u, 0x4000u, 0x3f80u, 0x3f00u, 0x3f80u, 0x4000u},
        {"negative_zero_gate", 0x8000u, 0x4000u, 0x3f80u, 0x3f00u, 0x3f80u, 0x4000u},
        // 1.0 + 2^-8 is halfway between 0x3f80 and 0x3f81: the add rounds to even.
        {"add_halfway_even", 0x0000u, 0x3c00u, 0x3f80u, 0x3f00u, 0x3b80u, 0x3f80u},
        // 1.0078125 + 2^-8 is halfway between 0x3f81 and 0x3f82.
        {"add_halfway_odd", 0x0000u, 0x3c00u, 0x3f81u, 0x3f00u, 0x3b80u, 0x3f82u},
        // exp(-100) is far below 2^-24, so 1 + exp(-100) is 1 and the gate is fully open.
        {"open_gate", 0x42c8u, 0xc0a0u, 0x4040u, 0x3f80u, 0xc0a0u, 0xc000u},
        // exp(100) overflows FP32, 1 / inf is +0.0, and the gated value keeps the shared sign.
        {"closed_gate_positive", 0xc2c8u, 0x40a0u, 0x4040u, 0x0000u, 0x0000u, 0x4040u},
        {"closed_gate_negative", 0xc2c8u, 0xc0a0u, 0x4040u, 0x0000u, 0x8000u, 0x4040u},
        // Why gated is an output of its own: +0.0 + -0.0 is +0.0, not the gated -0.0.
        {"zero_routed_loses_sign", 0xc2c8u, 0xc0a0u, 0x0000u, 0x0000u, 0x8000u, 0x0000u},
        {"negative_zeros_add", 0xc2c8u, 0xc0a0u, 0x8000u, 0x0000u, 0x8000u, 0x8000u},
        // The sigmoid is rounded before the product. sigmoid(1) = 0.7310586 is BF16 0x3f3b =
        // 0.73046875, and 0.73046875 * 1.0234375 = 0.74758911 rounds to 0x3f3f. The unrounded
        // sigmoid would give 0.74819279 and 0x3f40. Then 3.0 + 0.74609375 = 3.74609375 rounds
        // to 3.75.
        {"sigmoid_rounded_first", 0x3f80u, 0x3f83u, 0x4040u, 0x3f3bu, 0x3f3fu, 0x4070u},
        // sigmoid(-1) = 0.2689414 is 0x3e8a = 0.26953125; times 1.0625 = 0.28637695, which
        // rounds to 0x3e93. The unrounded sigmoid would give 0.28575027 and 0x3e92.
        {"sigmoid_rounded_first_negative", 0xbf80u, 0x3f88u, 0xc000u, 0x3e8au, 0x3e93u, 0xbfdbu},
    };
}

}  // namespace stbl::metal::compute::fixtures
