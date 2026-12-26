// Reader for the official checkpoint directory: model.safetensors.index.json names the shards, each shard is
// an 8-byte little-endian header length, a JSON header (dtype, shape, data_offsets past the header) and the data.
#pragma once
#include <stdint.h>

#include <map>
#include <string>
#include <vector>

// StTensor::type: the safetensors dtypes the engine reads (~0u for others)
enum : uint32_t { DT_F32, DT_BF16, DT_I8, DT_F8_E4M3, DT_F8_E8M0 };

struct StTensor {
    uint32_t type = 0;           // DT_*
    std::vector<uint64_t> dims;  // innermost first: dims[0] is the contiguous (last safetensors) dimension
    int shard = 0;
    bool is_i64 = false;         // type is ~0u for I64 as for any other type without a DT_* code
    uint64_t offset = 0;         // absolute offset of the data in the shard file
    uint64_t nbytes = 0;
};

struct StDir {
    std::vector<std::string> paths;  // shard files
    std::vector<int> fd;
    std::vector<const uint8_t *> map;
    std::vector<uint64_t> size;
    std::map<std::string, StTensor> tensors;

    bool open(const std::string &dir, std::string &err);
    // One more safetensors file the index does not name (Inkling 2's mtp.safetensors beside the shards), as the next shard: its
    // tensors join `tensors` (a name already there is an error). Throws when it cannot be read.
    void add_file(const std::string &path);
    ~StDir();

    const StTensor *tensor(const std::string &name) const;
    const uint8_t *data(const StTensor &t) const { return map[t.shard] + t.offset; }
};

// The records the engine takes from the checkpoint directory, "key -> values as written": config.json's text_config (open:
// numbers, strings, booleans as 1 / 0 and one-kind lists of them; an object's members as key.member), then the recipe's own
// (Recipe::meta; DeepSeek-V4.1: compress_ratios cut to the main layers and the Engram hash layout from
// stbl/meta/<tokenizer.json's sha256, 16 hex digits>.engram, models/deepseek_v41/load.cu). STBL_META_DUMP=FILE: dump()
// writes every record (test hook).
struct CkptMeta {
    std::map<std::string, std::vector<std::string>> kv;  // key -> its values as written

    bool open(const std::string &dir, std::string &err);
    void dump() const;
    uint32_t u32(const std::string &key) const;
    float f32(const std::string &key) const;  // the value's double, rounded to float
    std::vector<uint64_t> uints(const std::string &key) const;
    const std::vector<std::string> &strs(const std::string &key) const;  // the values as written (strings, word lists)
    // For a recipe's meta: the records of a JSON file's member object (empty: the top level), flattened as open flattens
    // text_config, and nested lists of scalars too (row-major: a list of lists -> all the values in order); keys prefixed.
    void add_json(const std::string &path, const std::string &member, const std::string &prefix);
};

// For the recipes' own files: a file's bytes (throws when it cannot be read), SHA-256 as lowercase hex (as sha256sum prints
// it), the directory of libstbl.so.
std::vector<uint8_t> slurp(const std::string &path);
std::string sha256_hex(const std::vector<uint8_t> &data);
std::string lib_dir();

// config.json's top-level model_type and architectures (either may be missing: empty), which pick the engine's model
// recipe (core/registry.cu).
bool ckpt_arch(const std::string &dir, std::string &model_type, std::vector<std::string> &architectures, std::string &err);
