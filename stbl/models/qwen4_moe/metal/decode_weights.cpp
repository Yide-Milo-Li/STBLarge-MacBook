#include "models/qwen4_moe/metal/decode_weights.h"

#include <cstring>

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;
using namespace stbl::metal::weights;

static bool source(const WeightStore &store, const DecodeTensor &t, ByteRange &range, ComputeError &err) {
    const auto &all = store.catalog().source_tensors;
    auto it = all.find(t.name);
    if (it == all.end()) {
        err = {"source", "missing " + t.name};
        return false;
    }
    if (!check_tensor(t, it->second, err)) return false;
    SourceTensorDescriptor desc;
    Error e;
    if (!store.locate_source(t.name, desc, e)) {
        err = {"source", e.format()};
        return false;
    }
    range = desc.source_range;
    return true;
}

bool stage_resident(const Dispatcher &device, const WeightStore &store, const DecodeTensor &t,
                    DeviceBuffer &out, ComputeError &err) {
    err = {};
    if (t.kind != WeightKind::kRaw && !(t.kind == WeightKind::kResident && t.shape.size() == 2)) {
        err = {"kind", "expected a resident BF16 tensor"};
        return false;
    }
    ByteRange range;
    DeviceBuffer tmp;
    if (!source(store, t, range, err) || !device.alloc_shared(range.length, tmp, err)) return false;
    auto *dst = static_cast<uint8_t *>(tmp.contents());
    if (t.kind == WeightKind::kResident) {
        std::vector<uint16_t> words;
        uint64_t bytes = 0;
        if (!read_resident(store, t.name, t.shape[0], t.shape[1], words, bytes, err)) return false;
        memcpy(dst, words.data(), range.length);
    } else {
        // The raw source is already BF16. Read directly into the unpublished allocation.
        Error e;
        if (!store.read_into(range, dst, range.length, e)) {
            err = {"read_source", e.format()};
            return false;
        }
    }
    for (uint64_t i = 0; i < range.length; i += 2) {
        uint16_t word;
        memcpy(&word, dst + i, 2);
        if ((word & 0x7f80u) == 0x7f80u) {
            err = {"nonfinite", t.name + " at word " + std::to_string(i / 2)};
            return false;
        }
    }
    out = std::move(tmp);
    return true;
}

bool take_layer_residents(DecodeWeights &weights, const std::string &mlp, uint32_t layer,
                          const MoeSublayerShape &shape, LayerResidents &out, ComputeError &err) {
    LayerResidentOffsets layout;
    if (!layer_resident_offsets(shape, layout, err)) return false;
    const auto row = static_cast<uint64_t>(shape.routed.hidden) * 2;
    const auto projection = row * shape.shared_inter;
    LayerResidentSources src;
    struct Input {
        const char *name;
        uint64_t bytes;
        const uint16_t *&words;
    };
    const Input inputs[] = {
        {"gate.weight", row * shape.routed.num_experts, src.router},
        {"shared_expert.gate_proj.weight", projection, src.shared_gate},
        {"shared_expert.up_proj.weight", projection, src.shared_up},
        {"shared_expert.down_proj.weight", projection, src.shared_down},
        {"shared_expert_gate.weight", row, src.gate_row},
    };
    for (const auto &input : inputs) {
        const auto it = weights.resident.find(mlp + input.name);
        if (it == weights.resident.end() || it->second.bytes() != input.bytes || !it->second.contents()) {
            err = {"residents", "missing or wrong-sized staged tensor " + mlp + input.name};
            return false;
        }
        input.words = static_cast<const uint16_t *>(it->second.contents());
    }
    if (!assemble_layer_residents(shape, src, layer, out, err)) return false;
    for (const auto &input : inputs) weights.resident.erase(mlp + input.name);
    return true;
}

bool stage_mtp_weights(const Dispatcher &device, const WeightStore &store, const ModelShape &shape,
                       MtpWeights &out, ComputeError &err) {
    const auto &catalog = store.catalog();
    if (!catalog.has_config_mtp_layers || catalog.config_mtp_layers != 1) {
        err = {"mtp_num_hidden_layers", "expected one MTP layer"};
        return false;
    }
    bool experts = false;
    for (const auto &g : catalog.expert_store.groups)
        if (g.group == ExpertGroup::kMtp && g.layer_count == 1) experts = true;
    if (!experts || catalog.expert_store.experts != shape.experts) {
        err = {"mtp", "missing or incompatible MTP expert group"};
        return false;
    }
    MtpWeights staged;
    for (const auto &t : mtp_tensors(shape)) {
        if (t.kind == WeightKind::kExpert) {
            ByteRange range;
            if (!source(store, t, range, err)) return false;
        } else if (!stage_resident(device, store, t, staged.resident[t.name], err)) return false;
    }
    out = std::move(staged);
    return true;
}

static bool stage_inventory(const Dispatcher &device, const WeightStore &store, ModelShape shape,
                            DecodeWeights &out, ComputeError &err) {
    DecodeWeights staged;
    staged.shape = std::move(shape);
    VerifyReport report;
    if (!store.verify(VerifyMode::kSample, 1, report)) {
        err = {"verify", report.failures.empty() ? "sample verification failed" : report.failures.front().message};
        return false;
    }
    for (const auto &t : decode_tensors(staged.shape)) {
        if (t.kind == WeightKind::kRaw || t.kind == WeightKind::kResident) {
            if (!stage_resident(device, store, t, staged.resident[t.name], err)) return false;
            continue;
        }
        ByteRange range;
        if (!source(store, t, range, err)) return false;
        if (t.kind == WeightKind::kEmbedding) staged.embedding = range;
        if (t.kind == WeightKind::kNgram) staged.ngrams.push_back(range);
        if (t.kind == WeightKind::kHash) {
            const auto key = t.name.substr(t.name.rfind('.') + 1);
            auto *dst = key == "layer_multipliers" ? staged.mult.data() :
                        key == "ngram_heads_offsets" ? staged.offsets.data() : staged.sizes.data();
            Error e;
            if (!store.read_into(range, reinterpret_cast<uint8_t *>(dst), range.length, e)) {
                err = {"hash", e.format()};
                return false;
            }
        }
    }
    const int64_t rows = int64_t(staged.shape.ngram_rows) * staged.shape.ngram_parts;
    for (size_t i = 0; i < staged.sizes.size(); ++i) {
        if (staged.offsets[i] < 0 || staged.sizes[i] <= 0 || staged.offsets[i] > rows - staged.sizes[i]) {
            err = {"hash", "n-gram head exceeds the table at index " + std::to_string(i)};
            return false;
        }
    }
    out = std::move(staged);
    return true;
}

bool stage_decode_weights(const Dispatcher &device, const WeightStore &store, DecodeWeights &out,
                          ComputeError &err) {
    CkptMeta meta;
    std::string why;
    if (!meta.open(store.catalog().checkpoint_dir, why)) {
        err = {"config", why};
        return false;
    }
    ModelShape shape;
    if (!model_shape(meta, shape, err)) return false;
    return stage_inventory(device, store, std::move(shape), out, err);
}

#ifdef STBL_DECODE_FIXTURE
bool stage_decode_fixture(const Dispatcher &device, const WeightStore &store, const ModelShape &shape,
                          DecodeWeights &out, ComputeError &err) {
    return stage_inventory(device, store, shape, out, err);
}
#endif

}  // namespace stbl::models::qwen4_moe::metal
