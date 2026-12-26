#pragma once

#include <string>
#include <vector>

#include "metal/compute/types.h"
#include "metal/weights/catalog.h"
#include "safetensors.h"

namespace stbl::models::qwen4_moe::metal {

struct ModelShape {
    uint32_t hidden = 0, vocab = 0, experts = 0, top_k = 0, inter = 0, shared_inter = 0;
    uint32_t streams = 0, lowrank = 0, key_heads = 0, value_heads = 0, linear_dim = 0;
    uint32_t heads = 0, kv_heads = 0, head_dim = 0, rotary_dim = 0;
    uint32_t index_heads = 0, index_dim = 0, index_budget = 0, index_ratio = 0;
    uint32_t ple_layer = 0, ngram_parts = 0, eos = 0;
    uint32_t ngram_rows = 1250028;  // Rows per shard, including the pinned checkpoint's padding.
    float eps = 0, rope_theta = 0;
    std::vector<bool> qsa;  // main layers only, zero based
};

enum class WeightKind { kRaw, kResident, kExpert, kEmbedding, kNgram, kHash };

struct DecodeTensor {
    std::string name;
    WeightKind kind;
    std::vector<uint32_t> shape;  // safetensors order, outermost first
};

// The shape a config.json describes, with the checks the decode code needs at any size. Tests
// and the host reference use it for small models. ngram_rows keeps its default: a caller with
// another table takes it from the shards.
bool config_shape(const CkptMeta &meta, ModelShape &out, stbl::metal::compute::ComputeError &err);
// config_shape, then the sizes of Qwen4-35B-A3B, the only ones the Metal engine serves.
bool model_shape(const CkptMeta &meta, ModelShape &out, stbl::metal::compute::ComputeError &err);
std::vector<DecodeTensor> decode_tensors(const ModelShape &shape);
// Separate so the main decoder never stages the optional draft head.
std::vector<DecodeTensor> mtp_tensors(const ModelShape &shape);
bool check_tensor(const DecodeTensor &expected, const stbl::metal::weights::SourceTensorInfo &actual,
                  stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
