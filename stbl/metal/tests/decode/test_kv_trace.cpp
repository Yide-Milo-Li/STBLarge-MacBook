// Write a small trace for test_kv_replay.py. The output must be a new file.
#include <iostream>
#include <stdexcept>
#include <string>

#include "models/qwen4_moe/metal/kv_trace.h"

using stbl::models::qwen4_moe::metal::KvTrace;

int main(int argc, char **argv) try {
    const bool sparse = argc == 3 && std::string(argv[2]) == "--sparse";
    const bool lost = argc == 3 && std::string(argv[2]) == "--lost";
    if (argc != 2 && !sparse && !lost) throw std::invalid_argument("usage: test_kv_trace FILE [--sparse|--lost]");
    KvTrace trace(argv[1]);
    trace.event("shape", 2048, 2);
    if (sparse) {
        trace.event("layers", 1, 0);
        trace.event("load", 383, 0);
        // Exclude the initial warm-up, but keep reads completed between
        // snapshots even when both measured phases saw no new bytes.
        trace.experts("main_experts", 383, 100, 100);
        trace.experts("main_experts", 383, 356, 356);
        // The first block is one. Its top bit is set and the closing block has no winner.
        const uint32_t blocks[] = {1, 15, 0, 0, 0xf0000000, 2, 0, 0, 0, 0};
        trace.selection("main", 7, 383, 0, 1, blocks, 2);
        return 0;  // Exercise the same automatic close used by the decoder.
    }
    if (lost) {
        // Everything after the refused selection is well formed, yet the file must stay unusable.
        trace.event("layers", 1, 0);
        const uint32_t block[] = {0, 1, 0, 0, 0};
        trace.selection("main", 7, 0, 0, 1, block, 1);
        for (int call = 0; call < 2; ++call) {
            try {
                if (call) trace.event("reset", 0, 0);
                else trace.selection("main", 7, 0, 0, 1, block, 0);
            } catch (const std::exception &) {
                continue;
            }
            throw std::logic_error("a trace went on after losing a selection");
        }
        return 0;
    }
    trace.event("layers", 2, 1);
    trace.event("load", 11, 0);

    // The two queries disagree on one winner. The second also has a one-token tail.
    const uint32_t first[] = {0, 0x0f0f, 0, 0, 0};
    const uint32_t second[] = {0, 0x10ff, 0, 0, 0};
    for (uint32_t layer : {3u, 7u}) {
        trace.selection("verify", layer, 11, 0, 2, first, 1);
        trace.selection("verify", layer, 12, 1, 2, second, 1);
    }
    trace.experts("verify_experts", 11, 8192, 8192 + 65536);
    trace.event("rollback", 12, 1);
    trace.event("mtp_commit", 11, 1);
    trace.event("commit", 12, 1);

    // MTP retains its anchor, including group two. The main retry chooses group one instead.
    const uint32_t extended[] = {0, 0x1f0f, 0, 0, 0};
    trace.selection("mtp", 0, 11, 0, 1, first, 1);
    trace.selection("mtp_extend", 0, 12, 0, 1, extended, 1);
    trace.experts("mtp_experts", 12, 8192 + 65536, 8192 + 65536 + 4096);
    for (uint32_t layer : {3u, 7u}) trace.selection("main", layer, 12, 0, 1, second, 1);
    trace.event("mtp_commit", 12, 1);
    trace.event("commit", 13, 1);
    trace.finish();
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
