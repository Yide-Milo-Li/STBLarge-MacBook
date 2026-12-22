// AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
// direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
// Mistral native checkpoints: params.json, tekken.json and consolidated-*.safetensors with consolidated.safetensors.index.json,
// and no config.json (NemoChonk-Nano-95B-A7B-Preview). safetensors.cpp includes this after its Json and slurp and calls it at
// three places (StDir::open, CkptMeta::open, ckpt_arch), so the shared reader changes by those lines alone.
#pragma once

// A recipe that takes such a checkpoint: its params.json has every one of `keys` (space-separated) at its top level. The same
// keys as the model's model.json "params_keys" (model_registry.py picks the chat format by them).
struct NativeType {
    const char *model_type, *architecture, *keys;
};
inline const NativeType kNativeTypes[] = {
    {"mistral_large5", "MistralLarge5ForCausalLM", "hybrid_layer_pattern gdp"},
};

inline bool native_ckpt(const std::string &dir) {
    return access((dir + "/config.json").c_str(), F_OK) != 0 && access((dir + "/params.json").c_str(), F_OK) == 0;
}

// The safetensors index to read: model.safetensors.index.json, or a native checkpoint's own when that is missing.
inline std::string native_index(const std::string &dir) {
    const std::string hf = dir + "/model.safetensors.index.json";
    return native_ckpt(dir) && access(hf.c_str(), F_OK) != 0 ? dir + "/consolidated.safetensors.index.json" : hf;
}

// ckpt_arch for a native checkpoint: the model_type and architecture of the kNativeTypes line its params.json keys match.
inline bool native_arch(const std::string &dir, std::string &model_type, std::vector<std::string> &architectures, std::string &err) {
    try {
        const std::vector<uint8_t> text = slurp(dir + "/params.json");
        Json j{(const char *)text.data(), (const char *)text.data() + text.size()};
        std::set<std::string> have;
        j.object([&](const std::string &k) {
            have.insert(k);
            j.skip();
        });
        std::string known;
        for (const NativeType &t : kNativeTypes) {
            std::istringstream in(t.keys);
            bool all = true;
            for (std::string k; in >> k;) all = all && have.count(k);
            if (all) {
                model_type = t.model_type, architectures = {t.architecture};
                return true;
            }
            known += std::string(known.empty() ? "" : ", ") + t.model_type + " (params.json keys: " + t.keys + ")";
        }
        throw std::runtime_error("no recipe takes this Mistral checkpoint; supported: " + known);
    } catch (const std::exception &e) {
        err = dir + "/params.json: " + e.what();
        return false;
    }
}
