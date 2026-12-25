#pragma once

#include "models/qwen4_moe/metal/decoder.h"
#include "models/qwen4_moe/metal/prefill_storage.h"

namespace stbl::models::qwen4_moe::metal {

// The additional span storage, independent of the decoder's existing tile buffers.
uint64_t layer_prefill_budget();

// The ABI reads these before discarding a pending verification block.
PrefillSpanLimits layer_prefill_limits();
bool use_fused_prefill_reduce(const stbl::metal::compute::Dispatcher &dispatcher);

// False permits ordinary chunked prefill, before committing even a pending
// verification suffix. Errors throw. Success leaves the last logits in row 0
// and commits all positions, including the MTP successor rows.
bool layer_prefill(Qwen4Decoder &decoder, const int *tokens, uint32_t count, uint64_t budget,
                   int &next, DecodeTokenReport &report, uint32_t pool_slots = UINT32_MAX);
bool layer_prefill(Qwen4Decoder &decoder, const int *tokens, uint32_t count, uint64_t budget,
                   PrefillSpanLimits limits, int &next, DecodeTokenReport &report, uint32_t pool_slots = UINT32_MAX);

#ifdef STBL_EXPERIMENTAL_HYBRID_SINGLE
// Same commit and fallback contract, but no readable logits or prediction.
bool layer_prefill_prefix(Qwen4Decoder &decoder, const int *tokens, uint32_t count, uint64_t budget,
                          PrefillSpanLimits limits, DecodeTokenReport &report);
#endif

}  // namespace stbl::models::qwen4_moe::metal
