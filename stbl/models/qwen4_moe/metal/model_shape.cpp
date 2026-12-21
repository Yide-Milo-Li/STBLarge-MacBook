#include "models/qwen4_moe/metal/model_shape.h"

#include <cmath>
#include <stdexcept>

namespace stbl::models::qwen4_moe::metal {

using stbl::metal::compute::ComputeError;
using stbl::metal::weights::SourceTensorInfo;

bool config_shape(const CkptMeta &g, ModelShape &out, ComputeError &err) {
    out = {};
    err = {};
    ModelShape s;
    try {
        s.hidden = g.u32("hidden_size");
        s.vocab = g.u32("vocab_size");
        s.experts = g.u32("num_experts");
        s.top_k = g.u32("num_experts_per_tok");
        s.inter = g.u32("moe_intermediate_size");
        s.shared_inter = g.u32("shared_expert_intermediate_size");
        s.streams = g.u32("hc_count");
        s.lowrank = g.u32("hc_lowrank");
        s.key_heads = g.u32("linear_num_key_heads");
        s.value_heads = g.u32("linear_num_value_heads");
        s.linear_dim = g.u32("linear_key_head_dim");
        s.heads = g.u32("num_attention_heads");
        s.kv_heads = g.u32("num_key_value_heads");
        s.head_dim = g.u32("head_dim");
        s.index_heads = g.u32("indexer_n_heads");
        s.index_dim = g.u32("indexer_head_dim");
        s.index_budget = g.u32("indexer_budget");
        s.index_ratio = g.u32("indexer_compress_ratio");
        s.ngram_parts = g.u32("split_ngram_parts");
        s.eos = g.u32("eos_token_id");
        s.eps = g.f32("rms_norm_eps");
        s.rope_theta = g.f32("rope_parameters.rope_theta");
        const double factor = g.f32("rope_parameters.partial_rotary_factor");
        if (!(factor > 0 && factor <= 1) || !std::isfinite(s.eps) || s.eps <= 0 ||
            !std::isfinite(s.rope_theta) || s.rope_theta <= 0)
            throw std::runtime_error("invalid rotary parameters or normalization epsilon");
        s.rotary_dim = std::round(s.head_dim * factor);
        // What the decode code is written for at any size.
        const auto layers = g.u32("num_hidden_layers");
        if (!layers || s.eos >= s.vocab || g.u32("linear_value_head_dim") != s.linear_dim ||
            g.u32("linear_conv_kernel_dim") != 4 || g.u32("indexer_kv_heads") != 1 ||
            g.strs("output_gate_type") != std::vector<std::string>{"sigmoid"} ||
            g.u32("ple_conv_kernel_size") != 4 || g.u32("ngram_size") != 3 ||
            g.u32("heads_per_ngram") != 8 || g.u32("ple_embed_dim") != s.hidden)
            throw std::runtime_error("unsupported Qwen4 decode structure");
        const auto ple = g.uints("ple_layer_ids");
        if (ple.size() != 1 || ple.front() < 2 || ple.front() > layers)
            throw std::runtime_error("expected one PLE layer after the first");
        s.ple_layer = ple.front() - 1;
        const auto &types = g.strs("layer_types");
        if (types.size() < layers) throw std::runtime_error("short layer_types");
        for (uint32_t i = 0; i < layers; ++i) {
            if (types[i] != "full_attention" && types[i] != "linear_attention")
                throw std::runtime_error("unknown layer type at layer " + std::to_string(i));
            s.qsa.push_back(types[i] == "full_attention");
        }
        if (s.qsa[s.ple_layer]) throw std::runtime_error("PLE requires a linear attention layer");
    } catch (const std::exception &e) {
        err.field = "config";
        err.message = e.what();
        return false;
    }
    out = std::move(s);
    return true;
}

bool model_shape(const CkptMeta &g, ModelShape &out, ComputeError &err) {
    ModelShape s;
    out = {};
    if (!config_shape(g, s, err)) return false;
    // load.cu also serves a 4-bit model. This path uses the production BF16 store and GD shapes.
    if (s.qsa.size() != 40 || s.hidden != 2048 || s.vocab != 248320 || s.experts != 256 || s.top_k != 8 ||
        s.inter != 512 || s.shared_inter != 512 || s.streams != 4 || s.lowrank != 256 || s.key_heads != 16 ||
        s.value_heads != 32 || s.linear_dim != 128 || s.heads != 16 || s.kv_heads != 2 || s.head_dim != 256 ||
        s.rotary_dim != 64 || s.index_heads != 4 || s.index_dim != 128 || s.index_budget != 2048 ||
        s.index_ratio != 4 || s.ngram_parts != 128) {
        err.field = "config";
        err.message = "unsupported Qwen4 BF16 decode shape";
        return false;
    }
    out = std::move(s);
    return true;
}

std::vector<DecodeTensor> decode_tensors(const ModelShape &s) {
    using K = WeightKind;
    std::vector<DecodeTensor> table;
    const auto add = [&](const std::string &name, std::vector<uint32_t> dims, K kind = K::kRaw) {
        table.push_back({name, kind, std::move(dims)});
    };
    const auto d = s.hidden, h = d * s.streams;
    const auto mix = [&](const std::string &p, bool inject) {
        add(p + "hc_norm.weight", {h});
        add(p + "input_mix_weight_down.weight", {s.lowrank, h}, K::kResident);
        add(p + "input_mix_weight_up.weight", {h, s.lowrank}, K::kResident);
        if (inject) add(p + "block_inject_weight.weight", {s.streams, h}, K::kResident);
    };
    const std::string root = "model.language_model.";
    add(root + "embed_tokens.weight", {s.vocab, d}, K::kEmbedding);
    add("lm_head.weight", {s.vocab, d});
    mix(root + "hyper_connection_mixer.", false);
    for (size_t i = 0; i < s.qsa.size(); ++i) {
        const auto base = root + "layers." + std::to_string(i) + ".";
        mix(base + "attn_hyper_connection.", true);
        mix(base + "mlp_hyper_connection.", true);
        if (s.qsa[i]) {
            const auto a = base + "self_attn.";
            add(a + "q_proj.weight", {2 * s.heads * s.head_dim, d}, K::kResident);
            for (auto name : {"k_proj.weight", "v_proj.weight"})
                add(a + name, {s.kv_heads * s.head_dim, d}, K::kResident);
            add(a + "o_proj.weight", {d, s.heads * s.head_dim}, K::kResident);
            add(a + "indexer.index_qk_proj.weight", {(s.index_heads + 1) * s.index_dim, d}, K::kResident);
            for (auto name : {"q_norm.weight", "k_norm.weight"}) add(a + name, {s.head_dim});
            for (auto name : {"indexer.q_layernorm.weight", "indexer.k_layernorm.weight"}) add(a + name, {s.index_dim});
        } else {
            const auto a = base + "linear_attn.";
            const auto v = s.value_heads * s.linear_dim, qkv = 2 * s.key_heads * s.linear_dim + v;
            add(a + "in_proj_qkv.weight", {qkv, d}, K::kResident);
            add(a + "in_proj_z.weight", {v, d}, K::kResident);
            for (auto name : {"in_proj_a.weight", "in_proj_b.weight"})
                add(a + name, {s.value_heads, d}, K::kResident);
            add(a + "out_proj.weight", {d, v}, K::kResident);
            add(a + "conv1d.weight", {qkv, 1, 4});
            add(a + "A_log", {s.value_heads});
            add(a + "dt_bias", {s.value_heads});
            add(a + "norm.weight", {s.linear_dim});
        }
        if (i == s.ple_layer) {
            const auto p = base + "ple.", e = p + "ple_embedding.";
            add(p + "key_proj.weight", {h, d}, K::kResident);
            add(p + "value_proj.weight", {d, d}, K::kResident);
            for (auto name : {"norm_key.weight", "norm_query.weight", "norm_conv.weight"}) add(p + name, {h});
            add(p + "conv1d.weight", {h, 1, 4});
            add(e + "layer_multipliers", {3}, K::kHash);
            add(e + "ngram_heads_offsets", {16}, K::kHash);
            add(e + "ngram_heads_vocab_sizes", {16}, K::kHash);
            for (uint32_t j = 0; j < s.ngram_parts; ++j)
                add(e + "ngram_embedding.shard_" + std::to_string(j) + ".weight", {s.ngram_rows, d / 16}, K::kNgram);
        }
        const auto m = base + "mlp.";
        add(m + "gate.weight", {s.experts, d});
        add(m + "shared_expert_gate.weight", {1, d});
        for (auto name : {"shared_expert.gate_proj.weight", "shared_expert.up_proj.weight"})
            add(m + name, {s.shared_inter, d}, K::kResident);
        add(m + "shared_expert.down_proj.weight", {d, s.shared_inter}, K::kResident);
        add(m + "experts.gate_up_proj", {s.experts, 2 * s.inter, d}, K::kExpert);
        add(m + "experts.down_proj", {s.experts, d, s.inter}, K::kExpert);
    }
    return table;
}

std::vector<DecodeTensor> mtp_tensors(const ModelShape &s) {
    const uint32_t d = s.hidden;
    std::vector<DecodeTensor> table = {
        {"mtp.pre_fc_norm_embedding.weight", WeightKind::kRaw, {d}},
        {"mtp.pre_fc_norm_hidden.weight", WeightKind::kRaw, {s.streams * d}},
        {"mtp.fc_embedding.weight", WeightKind::kRaw, {d, d}},
        {"mtp.fc_hidden.weight", WeightKind::kRaw, {d, d}},
    };
    // One QSA layer and its mixer. PLE is absent, the embedding and head are shared,
    // and only the experts have entries in a converted store.
    ModelShape block = s;
    block.qsa = {true};
    block.ple_layer = 1;
    for (auto t : decode_tensors(block)) {
        if (t.kind == WeightKind::kEmbedding || t.name == "lm_head.weight") continue;
        t.name.replace(0, sizeof("model.language_model.") - 1, "mtp.");
        if (t.kind == WeightKind::kResident) t.kind = WeightKind::kRaw;
        table.push_back(std::move(t));
    }
    return table;
}

bool check_tensor(const DecodeTensor &t, const SourceTensorInfo &a, ComputeError &err) {
    const auto &dims = t.shape;
    const bool hash = t.kind == WeightKind::kHash;
    uint64_t bytes = hash ? 8 : 2;
    for (auto n : dims) {
        if (!n || bytes > UINT64_MAX / n) { bytes = 0; break; }
        bytes *= n;
    }
    if (!bytes || a.name != t.name || (hash ? !a.is_i64 : a.dtype != DT_BF16) ||
        a.nbytes != bytes || a.rank != dims.size() || a.rank < 1 || a.rank > 3 ||
        (a.rank == 1 && a.vector_length != dims[0]) ||
        (a.rank == 3 && a.experts != dims[0]) ||
        (a.rank >= 2 && (uint32_t(a.rows) != dims[a.rank - 2] || uint32_t(a.k) != dims.back()))) {
        err.field = "source_shape";
        err.message = "wrong type, dimensions or byte count for " + t.name;
        return false;
    }
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
