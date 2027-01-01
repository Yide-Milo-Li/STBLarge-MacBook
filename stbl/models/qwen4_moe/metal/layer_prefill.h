#pragma once

#include "models/qwen4_moe/metal/decoder.h"

namespace stbl::models::qwen4_moe::metal {

// Span storage excludes the decoder's tile buffers. For an automatically
// sized cache, charge optional recency records only from the space left.
// `by_default` is Qwen4DecoderConfig::layer_prefill, for switches that the environment does not set.
uint64_t layer_prefill_budget(bool by_default = false);
uint64_t layer_prefill_max_bytes(const ModelShape &s, RoutedShape routed, uint32_t context, bool balance = false,
                                 bool by_default = false);
uint64_t layer_prefill_retention_bytes(const stbl::metal::cache::CacheConfig &cfg, uint32_t ranks, uint64_t span,
                                       bool by_default = false);

// Throws for a switch of the layer-wise prefill whose value means nothing. stbl_open calls it: each
// prefill reads the switches again, and there a wrong value passes for off or ends a long prompt.
void check_layer_prefill_switches();

// False permits ordinary chunked prefill, before committing even a pending
// verification suffix. Errors throw. Success leaves the last logits in row 0
// and commits all positions, including the MTP successor rows.
bool layer_prefill(Qwen4Decoder &decoder, const int *tokens, uint32_t count, uint64_t budget,
                   int &next, DecodeTokenReport &report, uint32_t pool_slots = UINT32_MAX);

}  // namespace stbl::models::qwen4_moe::metal
