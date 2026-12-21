#pragma once

// Route selection of a Qwen4 MoE layer, on the host: the router's BF16 logits in, the ranked
// experts and their weights out. Nothing here touches a device, so the F11 and the BF16 path
// of a sublayer take their routes from the same code.
//
//   scores  = softmax(logits)                 router_softmax below
//   members = the top_k scores, equal scores to the lower expert
//   ranks   = torch.topk(sorted=True)'s order of the members
//   weights = score / (sum of the members' scores + 1e-20)
//
// The rank order, the sum and the weight are the engine's own (stbl/core/router.h:
// torch_topk_order, route_sum with SumRule::kRankTree, route_weight with scale 1). The weights
// come out in FP32; the weighted sum rounds each to BF16 when it uses it.

#include <stddef.h>
#include <stdint.h>

#include "metal/compute/types.h"
#include "models/qwen4_moe/metal/routed_experts.h"

namespace stbl::models::qwen4_moe::metal {

// Experts a router row may have: a multiple of 32 up to this (the range torch's warp softmax
// covers). The engine runs it at 256 and 512.
constexpr uint32_t kMaxRouterExperts = 1024;

// Apple builds split the 256 independent rows into four synchronous jobs.
// Serial execution is available for callers already parallelizing across inputs.
enum class HostRouterExecution { kParallel, kSerial };

// Optional host projection for one Qwen4 position. Both arrays must already be
// CPU-readable and free of concurrent writes. Pass the result to select_routes.
// This uses the ordered host arithmetic, including gradual underflow.
bool qwen4_router_logits_host(const uint16_t *weights, size_t weight_words,
                              const uint16_t *input, size_t input_words,
                              uint16_t (&logits)[kQwen4RoutedShape.num_experts],
                              stbl::metal::compute::ComputeError &err,
                              HostRouterExecution execution = HostRouterExecution::kParallel);

struct RouteSelection {
    uint32_t top_k = 0;
    uint32_t expert_ids[kMaxRoutedExperts] = {};  // rank order
    float weights[kMaxRoutedExperts] = {};
    float scores[kMaxRoutedExperts] = {};  // the softmax score of each rank
    float score_sum = 0.0f;                // of the top_k scores, before the 1e-20
};

// torch.softmax(logits, dim=-1, dtype=torch.float) on CUDA for one row (the STBL_RS_TORCH
// variant of stbl/ops/router_softmax.cu). With lane t holding logits t, t + 32, t + 64, ...:
//   m      = the largest logit
//   e[i]   = expf(logit[i] - m)
//   lane t = ((0 + e[t]) + e[t + 32]) + ...            in increasing i
//   sum    = the 32 lane sums by XOR butterfly: lane t += lane t ^ 16, then ^ 8, 4, 2, 1
//   p[i]   = e[i] / sum
// False for a nonfinite logit, or when num_experts is not a multiple of 32 in
// 32 .. kMaxRouterExperts. `scores` takes num_experts values.
bool router_softmax(const uint16_t *logits_bf16,
                    uint32_t num_experts,
                    float *scores,
                    stbl::metal::compute::ComputeError &err);

// The routes of one row of scores: shape.num_experts values, shape.top_k routes.
bool select_routes_from_scores(const float *scores,
                               const RoutedShape &shape,
                               RouteSelection &out,
                               stbl::metal::compute::ComputeError &err);

// The engine's RouterSpec (stbl/core/router.h) that select_routes_from_scores routes by, field by
// field, each enum as its underlying value. router.h is included only inside route_select.cpp,
// so this is how a host test reads the spec.
struct RouterSpecFields {
    uint8_t fn = 0;
    uint8_t norm = 0;
    uint8_t at = 0;
    int n_group = 0;
    int topk_group = 0;
    float scale = 0.0f;
    uint8_t sum_rule = 0;
    uint8_t rank_rule = 0;
};

RouterSpecFields qwen4_router_spec_fields();

// router_softmax, then select_routes_from_scores. scores_opt, when given, takes the
// shape.num_experts scores.
bool select_routes(const uint16_t *logits_bf16,
                   const RoutedShape &shape,
                   RouteSelection &out,
                   float *scores_opt,
                   stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
