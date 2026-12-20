#pragma once

#include "models/qwen4_moe/metal/decoder.h"

namespace stbl::models::qwen4_moe::metal {

inline constexpr char kSpecLibrary[] = "speculative";

struct PairResult {
    int32_t first = -1;   // prediction at the anchor
    int32_t next = -1;    // next anchor, after one or two committed inputs
    bool accepted = false;
    DecodeTokenReport time;
};

// One sequence. Owns only scratch, and borrows an idle device decoder. After a
// rejection the decoder is exactly one position farther along. After a match
// it is two positions farther along. A failed submission poisons the decoder.
class PairVerifier {
public:
    explicit PairVerifier(Qwen4Decoder &decoder) : d(decoder) {}
    bool open(std::string &error);
    bool bound_to(const Qwen4Decoder &decoder) const { return ready && &d == &decoder; }
    // With two positions of context and output budget left, feed the pending
    // token and its proposed successor. The same serial decoder may resume
    // after any successful call. Use step() instead for a one-position tail.
    bool verify(int32_t anchor, int32_t proposal, PairResult &out, std::string &error);
    // The first position survives until the next decoder operation, including
    // when the second was accepted. The decoder itself exposes the last one.
    const uint16_t *first_logits() const;
    const uint16_t *first_hidden() const;

private:
    using Batch = stbl::metal::compute::CommandBatch;
    using Error = stbl::metal::compute::ComputeError;
    Qwen4Decoder &d;
    stbl::metal::compute::DeviceBuffer other_work, other_logits, saved;
    std::vector<RouteSelection> other_routes;
    std::vector<uint32_t> other_entries;
    std::vector<ReadyExpertSlot> other_slots;
    int64_t other_rows[kNgramRows] = {};
    bool accepted = false, ready = false;
    void exchange();
    bool mixer(Batch &batch, Error &err);
    bool snapshot(Batch &batch, uint64_t offset, uint64_t bytes, Error &err);
};

class MtpDraft;

struct DecodeRound {
    int32_t anchor = -1, proposal = -1, first = -1, next = -1;
    bool accepted = false;
    double draft_us = 0, wall_us = 0;
    DecodeTokenReport target;
};

// A free-running greedy continuation. Feed the prompt with step(), appending
// each known prompt transition to the draft with prediction=nullptr. Pass
// the last prediction as anchor. Emit first and, on acceptance, next. Stop
// on EOS, otherwise use next as the new anchor. No draft is needed for
// serial decoding, a one-position tail or sparse QSA.
bool greedy_round(Qwen4Decoder &decoder, PairVerifier *pair, MtpDraft *draft, int32_t anchor,
                  uint64_t remaining, DecodeRound &out, std::string &error);
bool end_token(int32_t token);

}  // namespace stbl::models::qwen4_moe::metal
