#pragma once

// Converts a CUDA engine STBL_GUESS_LOG capture into a route trace (route_trace.h).
//
// The log, as stbl/core/engine_load.cu and stbl/core/moe_sched.cu write it (native int32 and
// float32, little-endian):
//   i32 layers, experts, top_k; f32 bias[layers][experts] (zeros for a layer without one)
//   then for every forward (1 to kMaxPos = 8 positions) and every MoE layer il, in layer order
//   (moe() writes them; all of Qwen4's layers are MoE layers, and a dense layer's gap is refused):
//     i32 il, n, first position
//     i32 ids[n][top_k]                  rank order
//     u8  uncached[2][experts]           in layers il + 1 and il + 2 at that moment (dropped:
//                                        it describes the CUDA engine's cache, not the routes)
//     f32 scores_next1[n][experts]       layer il + 1's router on layer il's FFN input (with
//                                        STBL_LENS on, on the lens input instead); zeros past
//                                        the last layer, or when neither STBL_PREFETCH nor
//                                        STBL_LOOKAHEAD is above 0
//     f32 scores_next2[n][experts]       the same for layer il + 2, whose router STBL_GUESS_LOG
//                                        turns on; zeros past the last layer
//
// The log does not say which forwards were the prompt's, so the caller gives the prompt's token
// count. A prompt that stbl_prefill runs layer by layer (STBL_PF_MIN tokens or more) is not in the
// log at all. Positions must follow one another: one sequence, no reset, no graph warm-up, and one
// position per forward after the prompt (no speculative verify forwards).

#include <stdint.h>

#include <string>

#include "route_trace.h"

namespace stbl::metal::cache {

struct GuessLogOptions {
    // The shape the log must have (Qwen4-35B-A3B's main MoE layers by default).
    uint32_t layers = 40;
    uint32_t experts = 256;
    uint32_t top_k = 8;
    // Positions below this are the prompt's (prefill records); the rest are decode records.
    uint64_t prompt_tokens = 0;
    std::string model_revision;
    std::string workload;
    std::string engine_revision;
    std::string engine_switches;
};

// On failure names the first offending log record by its index and byte offset.
bool convert_guess_log(const std::string &log_path, const GuessLogOptions &options, RouteTrace &out, std::string &error);

}  // namespace stbl::metal::cache
