#pragma once

#include "models/qwen4_moe/metal/decoder.h"

namespace stbl::models::qwen4_moe::metal {

// The additional span storage, independent of the decoder's existing tile buffers.
uint64_t layer_prefill_budget();
uint64_t layer_prefill_max_bytes(const ModelShape &s, RoutedShape routed, uint32_t context);

// Throws for a switch of the layer-wise prefill whose value means nothing. stbl_open calls it: each
// prefill reads the switches again, and there a wrong value passes for off or ends a long prompt.
void check_layer_prefill_switches();

// False permits ordinary chunked prefill, before committing even a pending
// verification suffix. Errors throw. Success leaves the last logits in row 0
// and commits all positions, including the MTP successor rows.
bool layer_prefill(Qwen4Decoder &decoder, const int *tokens, uint32_t count, uint64_t budget,
                   int &next, DecodeTokenReport &report, uint32_t pool_slots = UINT32_MAX);

}  // namespace stbl::models::qwen4_moe::metal
