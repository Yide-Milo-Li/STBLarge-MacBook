#pragma once

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>
#include <vector>

#include "catalog.h"

namespace stbl::metal::weights {

using FileId = uint32_t;
constexpr FileId kInvalidFileId = UINT32_MAX;

struct ByteRange {
    FileId file_id = kInvalidFileId;
    uint64_t offset = 0;
    uint64_t length = 0;
};

struct ExpertProjectionDescriptor {
    uint32_t projection_index = 0;
    std::string tensor_name;
    int32_t rows = 0;
    int32_t k = 0;
    uint64_t relative_offset = 0;
    uint64_t packed_bytes = 0;
    uint64_t raw_bf16_bytes = 0;
    ByteRange packed_range;     // file_id = layer file, offset = slot + relative_offset
    ByteRange exception_range;  // file_id = exc.bin (valid even when length == 0)
    ByteRange source_range;     // file_id = source shard
    uint32_t crc_block = 0;
    uint32_t crc_orig = 0;
};

struct ExpertDescriptor {
    ExpertGroup group = ExpertGroup::kMain;
    uint32_t group_layer = 0;
    uint32_t manifest_layer = 0;
    uint32_t manifest_ordinal = 0;
    uint32_t expert = 0;
    FileId layer_file_id = kInvalidFileId;
    ByteRange slot_range;                 // full slot in Lxx.f11
    ByteRange combined_exception_range;   // contiguous exception slice across projections in exc.bin
    std::vector<ExpertProjectionDescriptor> projections;
};

struct ResidentDescriptor {
    std::string tensor_name;
    ResidentStorageKind storage = ResidentStorageKind::kF11Packed;
    ResidentLayout layout = ResidentLayout::kK;
    int32_t rows = 0;
    int32_t k = 0;
    uint64_t raw_bf16_bytes = 0;
    ByteRange packed_range;  // res.bin range when kF11Packed; invalid when kSkippedBf16
    uint64_t exception_count = 0;
    uint32_t crc_block = 0;
    ByteRange source_range;  // original BF16 slice in source shard
};

struct SourceTensorDescriptor {
    std::string tensor_name;
    uint32_t dtype = 0;      // safetensors.h DT_*
    uint32_t rank = 0;
    uint32_t experts = 0;    // 0 for non-3D tensors
    int32_t rows = 0;        // 0 unless rank == 2 || rank == 3
    int32_t k = 0;           // 0 unless rank == 2 || rank == 3
    std::string shard_name;
    ByteRange source_range;  // file_id resolved from private shard_file_ids_
};

enum class VerifyMode : uint8_t {
    kMetadata = 0,
    kSample = 1,
    kFull = 2,
};

inline const char *verify_mode_name(VerifyMode mode) {
    switch (mode) {
        case VerifyMode::kMetadata: return "metadata";
        case VerifyMode::kSample: return "sample";
        case VerifyMode::kFull: return "full";
    }
    return "unknown";
}

struct FailureDetail {
    std::string kind;   // e.g. "crc_block_mismatch", "invalid_records", "word_mismatch", "read_error"
    std::string store;  // "expert" or "resident"
    ExpertGroup group = ExpertGroup::kMain;
    uint32_t group_layer = 0;
    uint32_t manifest_layer = 0;
    uint32_t expert = 0;
    uint32_t projection = 0;
    std::string tensor_name;
    uint64_t byte_offset = 0;
    uint64_t first_word_index = 0;
    int32_t row = 0;
    int32_t col = 0;
    uint16_t expected_word = 0;
    uint16_t actual_word = 0;
    bool has_word_diff = false;
    std::string message;
};

struct VerifyReport {
    VerifyMode mode = VerifyMode::kMetadata;
    uint64_t seed = 0;
    bool passed = false;

    uint64_t total_expert_layers = 0;
    uint64_t total_expert_slots = 0;
    uint64_t total_expert_blocks = 0;
    uint64_t expert_blocks_compared = 0;
    uint64_t expert_packed_bytes_read = 0;
    uint64_t expert_exc_bytes_read = 0;
    uint64_t expert_raw_bytes_compared = 0;

    uint64_t total_resident_mats = 0;
    uint64_t total_resident_skips = 0;
    uint64_t resident_mats_compared = 0;
    uint64_t resident_skips_verified = 0;
    uint64_t resident_packed_bytes_read = 0;
    uint64_t resident_raw_bytes_compared = 0;

    uint64_t peak_scratch_bytes = 0;
    bool all_shards_sha256_verified = false;
    std::vector<ShardIdentity> shard_identities;
    std::vector<std::string> out_of_scope_tensors;
    std::vector<std::string> sampled_items;
    std::vector<FailureDetail> failures;
};

class WeightStore {
public:
    ~WeightStore();

    WeightStore(const WeightStore &) = delete;
    WeightStore &operator=(const WeightStore &) = delete;

    // A caller writing a report can retain the evidence even when the pin rejects the store.
    static bool open(const std::string &checkpoint_dir,
                     const StorePaths &paths,
                     const ExpectedSpec &spec,
                     std::unique_ptr<WeightStore> &out,
                     Error &err,
                     CheckpointRevision *revision = nullptr);

    const WeightCatalog &catalog() const { return catalog_; }
    // Set before sampling or staging. Other readers use separate descriptors.
    bool use_uncached_reads(Error &err);
    size_t file_count() const { return files_.size(); }
    const std::string &file_path(FileId id) const;
    uint64_t file_size(FileId id) const;

    bool locate_expert(ExpertGroup group,
                       uint32_t group_layer,
                       uint32_t expert,
                       ExpertDescriptor &out,
                       Error &err) const;

    bool locate_resident(const std::string &name,
                         ResidentDescriptor &out,
                         Error &err) const;

    bool locate_source(const std::string &name,
                       SourceTensorDescriptor &out,
                       Error &err) const;

    bool read_into(const ByteRange &range,
                   uint8_t *dst,
                   size_t dst_size,
                   Error &err) const;

    // Pre-decode structural validators preventing unchecked out-of-bounds reads in f11_format.h.
    static bool validate_k_codes(const uint8_t *blk,
                                 size_t blk_size,
                                 int rows,
                                 int k,
                                 uint64_t esc_first,
                                 uint64_t esc_n,
                                 Error &err);

    static bool validate_w_codes(const uint8_t *blk,
                                 size_t blk_size,
                                 int rows,
                                 int k,
                                 uint64_t esc_n,
                                 Error &err);

    static bool validate_zero_slack(const uint8_t *blk,
                                    size_t blk_size,
                                    int rows,
                                    int k,
                                    uint64_t esc_n,
                                    Error &err);

    // For both decode methods, consume out only on success. A final CRC
    // mismatch can be detected after the decoder has written the buffer.
    static bool decode_expert_projection_into(const ExpertProjectionDescriptor &proj,
                                              const uint8_t *packed,
                                              size_t packed_size,
                                              const uint8_t *exceptions,
                                              size_t exceptions_size,
                                              uint16_t *out,
                                              size_t out_words,
                                              bool verify_crc,
                                              Error &err);

    static bool decode_resident_into(const ResidentDescriptor &desc,
                                     const uint8_t *packed_or_raw,
                                     size_t in_size,
                                     uint16_t *out,
                                     size_t out_words,
                                     bool verify_crc,
                                     Error &err);

    bool verify(VerifyMode mode, uint64_t seed, VerifyReport &report) const;

private:
    struct OpenFile {
        int fd = -1;
        uint64_t size = 0;
        std::string path;
    };

    WeightStore() = default;
    bool open_read_only_file(const std::string &path, uint64_t expected_size, const std::string &field, FileId &out_id, Error &err);

    WeightCatalog catalog_;
    std::vector<OpenFile> files_;
    std::vector<FileId> shard_file_ids_;
    std::vector<FileId> expert_layer_file_ids_;
    FileId exc_file_id_ = kInvalidFileId;
    FileId res_file_id_ = kInvalidFileId;
};

}  // namespace stbl::metal::weights
