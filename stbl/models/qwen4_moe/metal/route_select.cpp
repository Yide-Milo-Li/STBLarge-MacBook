#pragma STDC FP_CONTRACT OFF

#include "models/qwen4_moe/metal/route_select.h"

#include <cmath>
#include <cstring>
#include <string>

namespace stbl::models::qwen4_moe::metal {

namespace {

// The engine's routing rules. The header is written to be included on its own: it includes
// nothing and calls no kernel.
#include "core/router.h"

using stbl::metal::compute::ComputeError;

bool set_err(ComputeError &err, const char *field, const std::string &msg) {
    err.field = field ? field : "";
    err.message = msg;
    return false;
}

float bf16_value(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

bool is_finite_f32(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

// Qwen4's router as its recipe declares it: softmax scores, the weights on the experts'
// outputs, no scaling, torch's sum and torch's rank order. The engine has no softmax score
// function, so `fn` is the one the CUDA recipe declares for Qwen (models/qwen4_exp/recipe.cu,
// QwRecipe::router): kSigmoid, which its ops layer replaces with the softmax. Nothing here reads
// it: router_softmax computes the scores.
RouterSpec qwen4_router_spec() {
    RouterSpec r;
    r.fn = ScoreFn::kSigmoid;
    r.norm = NormRule::kSum;
    r.at = WeightAt::kOnOutput;
    r.scale = 1.f;
    r.sum_rule = SumRule::kRankTree;
    r.rank_rule = RankRule::kTorchSorted;
    return r;
}

// The layers have no selection bias: the engine's top k adds zeros.
const float kZeroBias[kMaxRouterExperts] = {};

}  // namespace

RouterSpecFields qwen4_router_spec_fields() {
    const RouterSpec r = qwen4_router_spec();
    RouterSpecFields f;
    f.fn = static_cast<uint8_t>(r.fn);
    f.norm = static_cast<uint8_t>(r.norm);
    f.at = static_cast<uint8_t>(r.at);
    f.n_group = r.n_group;
    f.topk_group = r.topk_group;
    f.scale = r.scale;
    f.sum_rule = static_cast<uint8_t>(r.sum_rule);
    f.rank_rule = static_cast<uint8_t>(r.rank_rule);
    return f;
}

bool router_softmax(const uint16_t *logits_bf16, uint32_t num_experts, float *scores, ComputeError &err) {
    err = ComputeError{};
    if (!logits_bf16 || !scores) {
        return set_err(err, "logits", "router softmax needs logits and a place for the scores");
    }
    if (num_experts < 32u || num_experts > kMaxRouterExperts || (num_experts % 32u) != 0u) {
        return set_err(err, "num_experts",
                       "router softmax takes a multiple of 32 experts up to " + std::to_string(kMaxRouterExperts) +
                           ", got " + std::to_string(num_experts));
    }
    float m = 0.0f;
    for (uint32_t i = 0; i < num_experts; ++i) {
        const float v = bf16_value(logits_bf16[i]);
        if (!is_finite_f32(v)) {
            return set_err(err, "logits", "logit " + std::to_string(i) + " is not finite");
        }
        // The value of a maximum does not depend on the order it is taken in, and a zero of
        // either sign gives the same exp below.
        if (i == 0 || v > m) m = v;
    }
    float lane[32];
    for (uint32_t t = 0; t < 32u; ++t) lane[t] = 0.0f;
    for (uint32_t i = 0; i < num_experts; ++i) {
        const float e = std::exp(bf16_value(logits_bf16[i]) - m);
        scores[i] = e;
        lane[i & 31u] = lane[i & 31u] + e;  // i increases, so each lane adds its values in order
    }
    for (uint32_t o = 16u; o > 0u; o >>= 1) {
        float next[32];
        for (uint32_t t = 0; t < 32u; ++t) next[t] = lane[t] + lane[t ^ o];
        for (uint32_t t = 0; t < 32u; ++t) lane[t] = next[t];
    }
    const float sum = lane[0];
    for (uint32_t i = 0; i < num_experts; ++i) scores[i] = scores[i] / sum;
    return true;
}

bool select_routes_from_scores(const float *scores, const RoutedShape &shape, RouteSelection &out, ComputeError &err) {
    out = RouteSelection{};
    err = ComputeError{};
    if (!scores) {
        return set_err(err, "scores", "route selection needs scores");
    }
    if (shape.num_experts == 0 || shape.num_experts > kMaxRouterExperts) {
        return set_err(err, "num_experts",
                       "route selection takes 1 to " + std::to_string(kMaxRouterExperts) + " experts, got " +
                           std::to_string(shape.num_experts));
    }
    if (shape.top_k == 0 || shape.top_k > kMaxRoutedExperts || shape.top_k > shape.num_experts) {
        return set_err(err, "top_k",
                       "top_k " + std::to_string(shape.top_k) + " must be 1 to " + std::to_string(kMaxRoutedExperts) +
                           " and at most num_experts " + std::to_string(shape.num_experts));
    }
    for (uint32_t i = 0; i < shape.num_experts; ++i) {
        if (!is_finite_f32(scores[i])) {
            return set_err(err, "scores", "score " + std::to_string(i) + " is not finite");
        }
    }

    // The engine's top_k (core/moe_sched.cu): the largest score + bias first, equal keys to
    // the lower expert. Scanning the experts upwards and replacing only on a larger key gives
    // that order.
    const int K = static_cast<int>(shape.top_k);
    int ids[kMaxRoutedExperts];
    bool taken[kMaxRouterExperts] = {};
    for (int t = 0; t < K; ++t) {
        int best = -1;
        float best_key = 0.0f;
        for (uint32_t e = 0; e < shape.num_experts; ++e) {
            if (taken[e]) continue;
            const float key = scores[e] + kZeroBias[e];
            if (best < 0 || key > best_key) {
                best = static_cast<int>(e);
                best_key = key;
            }
        }
        taken[best] = true;
        ids[t] = best;
    }

    const RouterSpec spec = qwen4_router_spec();
    torch_topk_order(ids, scores, kZeroBias, K);
    const float sum = route_sum(spec, scores, ids, K);
    if (!is_finite_f32(sum)) {
        return set_err(err, "scores", "the sum of the routed scores is not finite");
    }
    out.top_k = shape.top_k;
    out.score_sum = sum;
    for (int t = 0; t < K; ++t) {
        out.expert_ids[t] = static_cast<uint32_t>(ids[t]);
        out.scores[t] = scores[ids[t]];
        out.weights[t] = route_weight(spec, scores[ids[t]], sum);
        if (!is_finite_f32(out.weights[t])) {
            return set_err(err, "scores", "the weight of rank " + std::to_string(t) + " is not finite");
        }
    }
    return true;
}

bool select_routes(const uint16_t *logits_bf16,
                   const RoutedShape &shape,
                   RouteSelection &out,
                   float *scores_opt,
                   ComputeError &err) {
    out = RouteSelection{};
    float local[kMaxRouterExperts];
    float *scores = scores_opt ? scores_opt : local;
    if (!router_softmax(logits_bf16, shape.num_experts, scores, err)) {
        return false;
    }
    return select_routes_from_scores(scores, shape, out, err);
}

}  // namespace stbl::models::qwen4_moe::metal
