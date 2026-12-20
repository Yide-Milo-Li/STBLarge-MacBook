#pragma once

#include "models/qwen4_moe/metal/decoder.h"

namespace stbl::models::qwen4_moe::metal {

// Qwen4's single BF16 MTP layer. Its QSA cache is advanced with committed
// target streams only. Neither the MTP state nor its routes enter the target.
class MtpDraft {
public:
    bool open(Qwen4Decoder &target, const std::string &checkpoint, std::string &error);
    void restart();
    bool bound_to(const Qwen4Decoder &decoder) const { return layer && target_ == &decoder; }
    // Append (final pre-mixer streams at position p, actual token at p+1).
    // For known prompt or accepted tokens, a null prediction stops after KV.
    bool append(uint64_t p, const uint16_t *streams, int32_t token, int32_t *prediction, std::string &error);
    uint64_t position() const { return layer ? layer->position() : 0; }

private:
    const Qwen4Decoder *target_ = nullptr;  // The target owns the shared output head.
    std::unique_ptr<Qwen4Decoder> layer;
    StDir source;
    const uint16_t *embedding = nullptr, *norm_e = nullptr, *norm_h = nullptr;
    stbl::metal::compute::DeviceSpan fc_e, fc_h;
    stbl::metal::compute::DeviceBuffer feedback;
    std::vector<ReadyExpertSlot> experts;
};

}  // namespace stbl::models::qwen4_moe::metal
