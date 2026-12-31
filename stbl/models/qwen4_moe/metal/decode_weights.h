#pragma once

#include <array>
#include <map>
#include <memory>
#include "models/qwen4_moe/metal/model_shape.h"
#include "models/qwen4_moe/metal/resident_stage.h"
#include "models/qwen4_exp/ngram_hash.h"

namespace stbl::models::qwen4_moe::metal {

class PackedHead;

struct DecodeWeights {
    ModelShape shape;
    std::map<std::string, stbl::metal::compute::DeviceBuffer> resident;
    std::shared_ptr<const PackedHead> head;  // replaces lm_head.weight in `resident` once packed
    // File IDs refer to the open WeightStore. Shards are in numeric order.
    stbl::metal::weights::ByteRange embedding;
    std::vector<stbl::metal::weights::ByteRange> ngrams;
    std::array<int64_t, 3> mult{};
    std::array<int64_t, 16> offsets{}, sizes{};
    QwNgramHash hash() const { return {mult.data(), sizes.data(), offsets.data(), 3, 8, shape.eos}; }
};

// The embedding and lm_head remain owned by the main model. The two expert
// tensors stream from group 1 and never enter this resident map.
struct MtpWeights {
    std::map<std::string, stbl::metal::compute::DeviceBuffer> resident;
};

// Assemble the five already verified MoE tensors and release their individual buffers on success.
bool take_layer_residents(DecodeWeights &weights, const std::string &mlp, uint32_t layer,
                          const MoeSublayerShape &shape, LayerResidents &out,
                          stbl::metal::compute::ComputeError &err);

bool stage_mtp_weights(const stbl::metal::compute::Dispatcher &device,
                       const stbl::metal::weights::WeightStore &store, const ModelShape &shape,
                       MtpWeights &out, stbl::metal::compute::ComputeError &err);

bool stage_resident(const stbl::metal::compute::Dispatcher &device,
                    const stbl::metal::weights::WeightStore &store, const DecodeTensor &tensor,
                    stbl::metal::compute::DeviceBuffer &out, stbl::metal::compute::ComputeError &err);

// Publish only after sample verification and all shape, byte and hash checks pass.
bool stage_decode_weights(const stbl::metal::compute::Dispatcher &device,
                          const stbl::metal::weights::WeightStore &store, DecodeWeights &out,
                          stbl::metal::compute::ComputeError &err);

#ifdef STBL_DECODE_FIXTURE
// The host fixture supplies a small geometry. Production builds always check the pinned config.
bool stage_decode_fixture(const stbl::metal::compute::Dispatcher &device,
                          const stbl::metal::weights::WeightStore &store, const ModelShape &shape,
                          DecodeWeights &out, stbl::metal::compute::ComputeError &err);
#endif

}  // namespace stbl::models::qwen4_moe::metal
