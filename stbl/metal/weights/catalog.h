#pragma once

#include <stdint.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace stbl::metal::weights {

// Structured validation or I/O error identifying the offending file and field.
struct Error {
    std::string file;
    std::string field;
    std::string message;

    bool ok() const { return message.empty(); }

    std::string format() const {
        if (message.empty()) return "";
        std::string out;
        if (!file.empty()) {
            out += file;
            if (!field.empty()) out += " [" + field + "]";
            out += ": ";
        } else if (!field.empty()) {
            out += "[" + field + "]: ";
        }
        out += message;
        return out;
    }
};

enum class IdentityEvidence : uint8_t {
    kVerifiedSha256 = 0,
    kMissingBothSha256 = 1,
    kMissingManifestSha256 = 2,
    kMissingSourceSha256 = 3,
};

inline const char *identity_evidence_name(IdentityEvidence ev) {
    switch (ev) {
        case IdentityEvidence::kVerifiedSha256: return "verified_sha256";
        case IdentityEvidence::kMissingBothSha256: return "missing_both_sha256";
        case IdentityEvidence::kMissingManifestSha256: return "missing_manifest_sha256";
        case IdentityEvidence::kMissingSourceSha256: return "missing_source_sha256";
    }
    return "unknown";
}

struct ShardIdentity {
    std::string name;
    uint64_t size = 0;
    uint32_t header_crc32c = 0;
    std::string manifest_sha256;
    std::string current_sha256;
    IdentityEvidence evidence = IdentityEvidence::kMissingBothSha256;
};

enum class ExpertGroup : uint32_t {
    kMain = 0,
    kMtp = 1,
};

inline const char *expert_group_name(ExpertGroup g) {
    return g == ExpertGroup::kMain ? "main" : "mtp";
}

struct ExpectedExpertGroupSpec {
    ExpertGroup group = ExpertGroup::kMain;
    std::vector<std::string> patterns;
    uint32_t expected_layers = 0;  // 0: match config.json count if present, require >= 1 when required
    bool required = true;
};

struct ExpectedSpec {
    std::string model_type = "qwen4_moe";
    std::string expected_architecture;
    std::string expected_repo;
    std::string expected_revision;  // Empty for unpinned registry and synthetic checkpoints.
    std::vector<ExpectedExpertGroupSpec> expert_groups;
    uint32_t expected_experts = 0;  // 0: match config.json num_experts if present, require >= 1
    std::vector<std::pair<int32_t, int32_t>> expected_block_shapes;
    std::vector<std::string> resident_patterns;
    bool allow_skip_shapes = true;
    bool allow_not_bf16_pass = false;
    bool require_exact_expert_coverage = true;
    bool require_exact_resident_coverage = true;
};

// Returns the pinned Qwen4-35B-A3B production specification (40 main + 1 MTP layers, 256 experts).
ExpectedSpec qwen4_moe_production_spec();

// Returns the Qwen4-35B-A3B registry specification matching checkpoint config.json dimensions.
ExpectedSpec qwen4_moe_registry_spec();

// Normalized outer-first source tensor metadata (dims normalized once from StTensor::dims).
struct SourceTensorInfo {
    std::string name;
    uint32_t dtype = 0;  // safetensors.h DT_*
    uint32_t rank = 0;
    uint32_t experts = 0;  // 0 for 2-D tensors
    int32_t rows = 0;
    int32_t k = 0;
    uint32_t shard_index = 0;
    std::string shard_name;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    bool is_i64 = false;
    uint64_t vector_length = 0;
};

struct SourceShardInfo {
    std::string name;
    std::string path;
    uint64_t size = 0;
    uint32_t header_crc32c = 0;
    std::string current_sha256;
};

// Matches f12conv.cpp IndexEntry (16 bytes per (manifest_ordinal, expert, block)).
struct ExpertIndexEntry {
    uint32_t crc_block = 0;
    uint32_t crc_orig = 0;
    uint32_t esc = 0;
    uint32_t first = 0;
};
static_assert(sizeof(ExpertIndexEntry) == 16, "ExpertIndexEntry must be 16 bytes");

struct ExpertProjectionCatalog {
    uint32_t projection_index = 0;
    std::string tensor_name;
    std::string shard_name;
    uint32_t source_shard_index = 0;
    uint64_t source_tensor_offset = 0;
    int32_t rows = 0;
    int32_t k = 0;
    uint64_t slot_offset = 0;
    uint64_t packed_bytes = 0;
    uint64_t raw_bf16_bytes = 0;
};

struct ExpertLayerCatalog {
    ExpertGroup group = ExpertGroup::kMain;
    uint32_t group_layer = 0;
    uint32_t manifest_layer = 0;
    uint32_t manifest_ordinal = 0;
    std::string file_name;
    std::string canonical_path;
    uint64_t file_size = 0;
    uint64_t esc_first = 0;
    uint64_t esc_n = 0;
    std::vector<ExpertProjectionCatalog> projections;
};

struct ExpertGroupCatalog {
    ExpertGroup group = ExpertGroup::kMain;
    uint32_t first_manifest_layer = 0;
    uint32_t layer_count = 0;
    std::vector<std::string> patterns;
};

struct ExpertStoreCatalog {
    std::string dir;
    std::string canonical_dir;
    std::string manifest_path;
    std::string tag;
    uint32_t experts = 0;
    uint64_t expert_bytes = 0;
    uint32_t blocks = 0;
    uint64_t raw_total = 0;
    uint64_t f11_total = 0;
    uint64_t esc_total = 0;
    std::vector<ShardIdentity> shards;
    std::vector<ExpertGroupCatalog> groups;
    std::vector<ExpertLayerCatalog> layers;
    std::vector<ExpertIndexEntry> index_entries;  // [ordinal * experts * blocks + expert * blocks + block]
    std::string exc_path;
    std::string index_path;
};

enum class ResidentStorageKind : uint8_t {
    kF11Packed = 0,
    kSkippedBf16 = 1,
};

enum class ResidentLayout : uint8_t {
    kK = 0,
    kW = 1,
    kBf16Raw = 2,
};

inline const char *resident_layout_name(ResidentLayout layout) {
    switch (layout) {
        case ResidentLayout::kK: return "K";
        case ResidentLayout::kW: return "W";
        case ResidentLayout::kBf16Raw: return "BF16";
    }
    return "unknown";
}

struct ResidentEntryCatalog {
    std::string tensor_name;
    ResidentStorageKind storage = ResidentStorageKind::kF11Packed;
    ResidentLayout layout = ResidentLayout::kK;
    std::string shard_name;
    uint32_t source_shard_index = 0;
    uint64_t source_offset = 0;
    int32_t rows = 0;
    int32_t k = 0;
    uint64_t raw_bf16_bytes = 0;
    uint64_t packed_offset = 0;
    uint64_t packed_bytes = 0;
    uint64_t esc_n = 0;
    uint32_t crc_block = 0;
};

struct ResidentStoreCatalog {
    std::string dir;
    std::string canonical_dir;
    std::string manifest_path;
    std::string tag;
    std::string res_bin_path;
    uint64_t res_bin_size = 0;
    std::vector<std::pair<int32_t, int32_t>> skip_shapes;
    bool not_bf16_pass = false;
    uint64_t raw_total = 0;
    uint64_t packed_total = 0;
    uint64_t esc_total = 0;
    std::vector<ShardIdentity> shards;
    std::vector<ResidentEntryCatalog> entries;
    std::map<std::string, size_t> by_name;
};

struct StorePaths {
    std::string expert_dir;    // empty to skip opening expert store
    std::string resident_dir;  // empty to skip opening resident store
};

struct CheckpointRevision {
    std::string expected;
    std::string source = "unknown";
    std::string evidence = "unknown";
};

struct WeightCatalog {
    std::string checkpoint_dir;
    CheckpointRevision revision;
    std::string model_type;
    std::vector<std::string> architectures;
    uint32_t config_crc32c = 0;
    bool has_config_layers = false;
    uint32_t config_layers = 0;
    bool has_config_mtp_layers = false;
    uint32_t config_mtp_layers = 0;
    bool has_config_experts = false;
    uint32_t config_experts = 0;

    std::vector<SourceShardInfo> source_shards;
    std::map<std::string, SourceTensorInfo> source_tensors;
    std::vector<std::string> out_of_scope_tensors;

    bool has_expert_store = false;
    ExpertStoreCatalog expert_store;

    bool has_resident_store = false;
    ResidentStoreCatalog resident_store;
};

// Checked unsigned arithmetic helpers.
inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t &out) {
    if (a > UINT64_MAX - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

// Opens and validates the source checkpoint and requested derived stores without loading model payloads.
bool open_catalog(const std::string &checkpoint_dir,
                  const StorePaths &paths,
                  const ExpectedSpec &spec,
                  WeightCatalog &out,
                  Error &err);

}  // namespace stbl::metal::weights
