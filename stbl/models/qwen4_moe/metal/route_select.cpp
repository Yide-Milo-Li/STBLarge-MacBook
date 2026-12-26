#pragma STDC FP_CONTRACT OFF

#include "models/qwen4_moe/metal/route_select.h"
#include "metal/compute/reference.h"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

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

bool qwen4_router_logits_host(const uint16_t *weights, size_t weight_words,
                              const uint16_t *input, size_t input_words,
                              uint16_t (&logits)[kQwen4RoutedShape.num_experts], ComputeError &err,
                              HostRouterExecution execution) {
    err = ComputeError{};
    constexpr size_t k = kQwen4RoutedShape.hidden;
    constexpr size_t rows = kQwen4RoutedShape.num_experts;
    static_assert(k % 32 == 0);
    if (!weights || weight_words < rows * k) return set_err(err, "weights", "short or missing router matrix");
    if (!input || input_words < k) return set_err(err, "input", "short or missing hidden vector");

    float x[k];
    for (size_t i = 0; i < k; ++i) x[i] = bf16_value(input[i]);
    uint16_t result[rows];
    const auto project = [&](size_t first, size_t end) {
        for (size_t r = first; r < end; ++r) {
            // Preserve the ordered GEMV's 32 independent FMA chains. Unrolling
            // across chains lets the compiler vectorize without reassociation.
            float acc[32] = {};
            const uint16_t *row = weights + r * k;
            for (size_t i = 0; i < k; i += 32) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
                for (size_t j = 0; j < 32; ++j) {
                    acc[j] = std::fmaf(x[i + j], bf16_value(row[i + j]), acc[j]);
                }
            }
            // Only the lower half of each butterfly contributes to lane zero.
            for (unsigned step = 16; step; step >>= 1) {
                for (unsigned j = 0; j < step; ++j) acc[j] += acc[j + step];
            }
            result[r] = stbl::metal::compute::f32_to_bf16_rne(acc[0]);
        }
    };
#ifdef __APPLE__
    if (execution == HostRouterExecution::kParallel) {
        constexpr size_t parts = 4;
        static_assert(rows % parts == 0);
        // Each job owns disjoint rows. Finish all readers before publishing
        // the result, including when logits aliases the input.
        auto job = [&](size_t part) {
            constexpr size_t count = rows / parts;
            project(part * count, (part + 1) * count);
        };
        dispatch_apply_f(parts, DISPATCH_APPLY_AUTO, &job, [](void *context, size_t part) {
            (*static_cast<decltype(job) *>(context))(part);
        });
    } else {
        project(0, rows);
    }
#else
    (void)execution;
    project(0, rows);
#endif
    memcpy(logits, result, sizeof(result));
    return true;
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
    // the lower expert. Scanning experts in ascending order and inserting on strictly greater
    // keys preserves tie-breaking in a single O(num_experts) pass.
    const int K = static_cast<int>(shape.top_k);
    int ids[kMaxRoutedExperts];
    float keys[kMaxRoutedExperts];
    int count = 0;
    for (uint32_t e = 0; e < shape.num_experts; ++e) {
        const float key = scores[e] + kZeroBias[e];
        if (count == K && key <= keys[K - 1]) {
            continue;
        }
        int pos = count;
        while (pos > 0 && key > keys[pos - 1]) {
            --pos;
        }
        const int limit = (count < K) ? count : (K - 1);
        for (int s = limit; s > pos; --s) {
            ids[s] = ids[s - 1];
            keys[s] = keys[s - 1];
        }
        ids[pos] = static_cast<int>(e);
        keys[pos] = key;
        if (count < K) ++count;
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
