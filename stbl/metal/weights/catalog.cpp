#include "catalog.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "core/content_id.h"
#include "core/crc32c.h"
#include "core/f11_format.h"
#include "safetensors.h"

namespace stbl::metal::weights {

namespace {

bool set_err(Error &err, const std::string &file, const std::string &field, const std::string &msg) {
    err.file = file;
    err.field = field;
    err.message = msg;
    return false;
}

std::string hex8(uint32_t v) {
    char buf[16];
    snprintf(buf, sizeof buf, "%08x", v);
    return buf;
}

class JsonReader {
  public:
    JsonReader(const char *data, size_t len) : p_(data), end_(data + len) {}

    bool parse_string(std::string &out, std::string &err) {
        skip_ws();
        if (!consume('"', err)) return false;
        out.clear();
        while (p_ < end_ && *p_ != '"') {
            unsigned char ch = (unsigned char)*p_;
            if (ch < 0x20) {
                err = "unescaped control character in JSON string";
                return false;
            }
            if (ch != '\\') {
                out.push_back((char)ch);
                p_++;
                continue;
            }
            p_++;
            if (p_ >= end_) {
                err = "unterminated escape in JSON string";
                return false;
            }
            const char esc = *p_++;
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp, err)) return false;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if ((size_t)(end_ - p_) < 2 || p_[0] != '\\' || p_[1] != 'u') {
                            err = "unpaired high surrogate in JSON string";
                            return false;
                        }
                        p_ += 2;
                        uint32_t low = 0;
                        if (!parse_hex4(low, err)) return false;
                        if (low < 0xDC00u || low > 0xDFFFu) {
                            err = "invalid low surrogate in JSON string";
                            return false;
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        err = "unpaired low surrogate in JSON string";
                        return false;
                    }
                    append_utf8(cp, out);
                    break;
                }
                default:
                    err = std::string("invalid JSON escape sequence \\") + esc;
                    return false;
            }
        }
        return consume('"', err);
    }

    bool skip_value(int depth, std::string &err) {
        if (depth > kMaxDepth) {
            err = "JSON nesting exceeds maximum depth";
            return false;
        }
        skip_ws();
        if (p_ >= end_) {
            err = "unexpected end of JSON";
            return false;
        }
        const char ch = *p_;
        if (ch == '"') {
            std::string dummy;
            return parse_string(dummy, err);
        }
        if (ch == '{') {
            p_++;
            skip_ws();
            if (p_ < end_ && *p_ == '}') {
                p_++;
                return true;
            }
            for (;;) {
                std::string k;
                if (!parse_string(k, err)) return false;
                if (!consume(':', err)) return false;
                if (!skip_value(depth + 1, err)) return false;
                skip_ws();
                if (p_ < end_ && *p_ == ',') {
                    p_++;
                    continue;
                }
                return consume('}', err);
            }
        }
        if (ch == '[') {
            p_++;
            skip_ws();
            if (p_ < end_ && *p_ == ']') {
                p_++;
                return true;
            }
            for (;;) {
                if (!skip_value(depth + 1, err)) return false;
                skip_ws();
                if (p_ < end_ && *p_ == ',') {
                    p_++;
                    continue;
                }
                return consume(']', err);
            }
        }
        if (ch == 't') return consume_literal("true", 4, err);
        if (ch == 'f') return consume_literal("false", 5, err);
        if (ch == 'n') return consume_literal("null", 4, err);
        return skip_number(err);
    }

    template <typename Fn>
    bool parse_object(int depth, Fn &&on_member, std::string &err) {
        if (depth > kMaxDepth) {
            err = "JSON nesting exceeds maximum depth";
            return false;
        }
        skip_ws();
        if (!consume('{', err)) return false;
        skip_ws();
        if (p_ < end_ && *p_ == '}') {
            p_++;
            return true;
        }
        for (;;) {
            std::string key;
            if (!parse_string(key, err)) return false;
            if (!consume(':', err)) return false;
            if (!on_member(key, err)) return false;
            skip_ws();
            if (p_ < end_ && *p_ == ',') {
                p_++;
                continue;
            }
            return consume('}', err);
        }
    }

    bool expect_eof(std::string &err) {
        skip_ws();
        if (p_ != end_) {
            err = "unexpected trailing data after JSON root";
            return false;
        }
        return true;
    }

  private:
    static constexpr int kMaxDepth = 64;
    const char *p_;
    const char *end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) p_++;
    }

    bool consume(char want, std::string &err) {
        skip_ws();
        if (p_ >= end_ || *p_ != want) {
            err = std::string("expected '") + want + "'";
            return false;
        }
        p_++;
        return true;
    }

    bool consume_literal(const char *lit, size_t n, std::string &err) {
        if ((size_t)(end_ - p_) < n || memcmp(p_, lit, n) != 0) {
            err = std::string("expected literal ") + lit;
            return false;
        }
        p_ += n;
        return true;
    }

    bool parse_hex4(uint32_t &out, std::string &err) {
        if ((size_t)(end_ - p_) < 4) {
            err = "truncated unicode escape in JSON string";
            return false;
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            const char c = p_[i];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') d = 10u + (uint32_t)(c - 'a');
            else if (c >= 'A' && c <= 'F') d = 10u + (uint32_t)(c - 'A');
            else {
                err = "invalid hex digit in JSON unicode escape";
                return false;
            }
            v = (v << 4) | d;
        }
        p_ += 4;
        out = v;
        return true;
    }

    static void append_utf8(uint32_t cp, std::string &out) {
        if (cp <= 0x7Fu) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FFu) {
            out.push_back((char)(0xC0u | (cp >> 6)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back((char)(0xE0u | (cp >> 12)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char)(0xF0u | (cp >> 18)));
            out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
    }

    bool skip_number(std::string &err) {
        if (p_ < end_ && *p_ == '-') p_++;
        if (p_ >= end_) {
            err = "invalid JSON number";
            return false;
        }
        if (*p_ == '0') {
            p_++;
        } else if (*p_ >= '1' && *p_ <= '9') {
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') p_++;
        } else {
            err = "invalid JSON value";
            return false;
        }
        if (p_ < end_ && *p_ == '.') {
            p_++;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                err = "invalid fraction in JSON number";
                return false;
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') p_++;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            p_++;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) p_++;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                err = "invalid exponent in JSON number";
                return false;
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') p_++;
        }
        return true;
    }
};

bool parse_index_weight_map(const std::string &text, std::map<std::string, std::string> &weight_map, std::string &err) {
    weight_map.clear();
    JsonReader jr(text.data(), text.size());
    bool seen_weight_map = false;
    if (!jr.parse_object(
            0,
            [&](const std::string &key, std::string &merr) -> bool {
                if (key != "weight_map") {
                    return jr.skip_value(1, merr);
                }
                if (seen_weight_map) {
                    merr = "duplicate weight_map key in index JSON";
                    return false;
                }
                seen_weight_map = true;
                return jr.parse_object(
                    1,
                    [&](const std::string &tensor_name, std::string &werr) -> bool {
                        std::string shard_val;
                        if (!jr.parse_string(shard_val, werr)) return false;
                        if (!weight_map.emplace(tensor_name, shard_val).second) {
                            werr = "duplicate tensor key in weight_map: " + tensor_name;
                            return false;
                        }
                        return true;
                    },
                    merr);
            },
            err)) {
        return false;
    }
    if (!jr.expect_eof(err)) return false;
    if (!seen_weight_map || weight_map.empty()) {
        err = "missing or empty weight_map in index JSON";
        return false;
    }
    return true;
}

bool parse_shard_header_tensor_names(const char *data, size_t len, std::set<std::string> &names, std::string &err) {
    names.clear();
    JsonReader jr(data, len);
    std::set<std::string> seen_keys;
    if (!jr.parse_object(
            0,
            [&](const std::string &key, std::string &merr) -> bool {
                if (!seen_keys.insert(key).second) {
                    merr = "duplicate key in safetensors header: " + key;
                    return false;
                }
                if (key != "__metadata__") names.insert(key);
                return jr.skip_value(1, merr);
            },
            err)) {
        return false;
    }
    return jr.expect_eof(err);
}

bool is_safe_basename(const std::string &name) {
    if (name.empty() || name == "." || name == "..") return false;
    for (char c : name) {
        if (c == '/' || c == '\0') return false;
    }
    return true;
}

bool canonicalize_dir(const std::string &dir, std::string &out, const std::string &file_label, Error &err) {
    if (dir.empty()) return set_err(err, file_label, "dir", "directory path is empty");
    char buf[PATH_MAX];
    if (!realpath(dir.c_str(), buf)) {
        return set_err(err, dir, "dir", std::string("cannot resolve directory: ") + strerror(errno));
    }
    struct stat st;
    if (stat(buf, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return set_err(err, dir, "dir", "path is not a directory");
    }
    out = buf;
    return true;
}

bool resolve_regular_file_under_dir(const std::string &canonical_dir,
                                    const std::string &filename,
                                    const std::string &field,
                                    std::string &canonical_file,
                                    uint64_t &size_out,
                                    std::pair<dev_t, ino_t> &inode_out,
                                    Error &err) {
    if (!is_safe_basename(filename)) {
        return set_err(err, filename, field, "unsafe filename (must be a plain basename inside the store)");
    }
    const std::string joined = (canonical_dir == "/" ? "" : canonical_dir) + "/" + filename;
    char resolved[PATH_MAX];
    if (!realpath(joined.c_str(), resolved)) {
        return set_err(err, joined, field, std::string("missing or unresolvable file: ") + strerror(errno));
    }
    const std::string cand(resolved);
    const std::string prefix = canonical_dir == "/" ? "/" : canonical_dir + "/";
    if (cand.size() <= prefix.size() || cand.compare(0, prefix.size(), prefix) != 0 ||
        cand.find('/', prefix.size()) != std::string::npos) {
        return set_err(err, joined, field, "resolved path escapes store directory: " + cand);
    }
    struct stat st;
    if (stat(cand.c_str(), &st) != 0) {
        return set_err(err, cand, field, std::string("stat failed: ") + strerror(errno));
    }
    if (!S_ISREG(st.st_mode)) {
        return set_err(err, cand, field, "store entry is not a regular file");
    }
    if (st.st_size < 0) {
        return set_err(err, cand, field, "negative file size");
    }
    canonical_file = cand;
    size_out = (uint64_t)st.st_size;
    inode_out = {st.st_dev, st.st_ino};
    return true;
}

bool read_text_file(const std::string &path, std::string &out, const std::string &field, Error &err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return set_err(err, path, field, std::string("cannot open: ") + strerror(errno));
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return set_err(err, path, field, "not a regular file");
    }
    out.clear();
    char buf[1 << 16];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof buf);
        if (r > 0) {
            out.append(buf, (size_t)r);
            continue;
        }
        if (r == 0) break;
        if (errno == EINTR) continue;
        const int e = errno;
        ::close(fd);
        return set_err(err, path, field, std::string("read error: ") + strerror(e));
    }
    ::close(fd);
    return true;
}

bool read_exact_file(const std::string &path, const std::string &field, uint8_t *dst, size_t n, Error &err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return set_err(err, path, field, std::string("cannot open: ") + strerror(errno));
    }
    size_t got = 0;
    while (got < n) {
        const size_t chunk = std::min<size_t>(n - got, (size_t)1 << 30);
        const ssize_t r = ::pread(fd, dst + got, chunk, (off_t)got);
        if (r > 0) {
            got += (size_t)r;
            continue;
        }
        if (r < 0 && errno == EINTR) continue;
        const int e = r < 0 ? errno : 0;
        ::close(fd);
        return set_err(err, path, field, r == 0 ? "unexpected EOF" : std::string("read failed: ") + strerror(e));
    }
    ::close(fd);
    return true;
}

std::vector<std::string> split_tokens(const std::string &line) {
    std::vector<std::string> toks;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) i++;
        if (i >= line.size()) break;
        const size_t j = i;
        while (i < line.size() && line[i] != ' ' && line[i] != '\t') i++;
        toks.emplace_back(line, j, i - j);
    }
    return toks;
}

bool parse_u64_exact(const std::string &s, uint64_t &out) {
    if (s.empty()) return false;
    if (s.size() > 1 && s[0] == '0') return false;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char *end = nullptr;
    const unsigned long long v = strtoull(s.c_str(), &end, 10);
    if (errno == ERANGE || end != s.c_str() + s.size()) return false;
    out = (uint64_t)v;
    return true;
}

bool parse_u32_exact(const std::string &s, uint32_t &out) {
    uint64_t v = 0;
    if (!parse_u64_exact(s, v) || v > UINT32_MAX) return false;
    out = (uint32_t)v;
    return true;
}

bool parse_i32_exact(const std::string &s, int32_t &out) {
    uint64_t v = 0;
    if (!parse_u64_exact(s, v) || v > (uint64_t)INT32_MAX) return false;
    out = (int32_t)v;
    return true;
}

bool parse_hex32_exact(const std::string &s, uint32_t &out) {
    if (s.size() != 8) return false;
    for (unsigned char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    }
    errno = 0;
    char *end = nullptr;
    const unsigned long v = strtoul(s.c_str(), &end, 16);
    if (errno == ERANGE || end != s.c_str() + s.size() || v > UINT32_MAX) return false;
    out = (uint32_t)v;
    return true;
}

bool parse_finite_nonneg_double(const std::string &s, double &out) {
    if (s.empty() || s[0] == '-') return false;
    errno = 0;
    char *end = nullptr;
    const double v = strtod(s.c_str(), &end);
    if (errno == ERANGE || end != s.c_str() + s.size() || !std::isfinite(v) || v < 0.0) return false;
    out = v;
    return true;
}

std::string replace_layer_token(const std::string &pat, uint32_t layer) {
    const size_t pos = pat.find("{L}");
    if (pos == std::string::npos) return pat;
    std::string out = pat;
    out.replace(pos, 3, std::to_string(layer));
    return out;
}

std::vector<std::string> qwen4_resident_patterns_from_registry() {
    return {
        "model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.{L}.linear_attn.in_proj_z.weight",
        "model.language_model.layers.{L}.linear_attn.in_proj_a.weight",
        "model.language_model.layers.{L}.linear_attn.in_proj_b.weight",
        "model.language_model.layers.{L}.linear_attn.out_proj.weight",
        "model.language_model.layers.{L}.self_attn.q_proj.weight",
        "model.language_model.layers.{L}.self_attn.k_proj.weight",
        "model.language_model.layers.{L}.self_attn.v_proj.weight",
        "model.language_model.layers.{L}.self_attn.o_proj.weight",
        "model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.{L}.attn_hyper_connection.block_inject_weight.weight",
        "model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight",
        "model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight",
        "model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight",
        "model.language_model.layers.{L}.ple.key_proj.weight",
        "model.language_model.layers.{L}.ple.value_proj.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
    };
}

bool validate_shard_identity_line(const std::vector<std::string> &toks,
                                  const std::string &manifest_path,
                                  const WeightCatalog &cat,
                                  const std::map<std::string, size_t> &shard_by_name,
                                  std::set<std::string> &seen_shards,
                                  std::vector<ShardIdentity> &out_shards,
                                  Error &err) {
    if (toks.size() != 4 && toks.size() != 5) {
        return set_err(err, manifest_path, "shard", "shard line must have 4 or 5 fields");
    }
    const std::string &name = toks[1];
    if (!is_safe_basename(name)) {
        return set_err(err, manifest_path, "shard", "unsafe shard filename: " + name);
    }
    if (!seen_shards.insert(name).second) {
        return set_err(err, manifest_path, "shard", "duplicate shard entry: " + name);
    }
    uint64_t declared_size = 0;
    uint32_t declared_crc = 0;
    if (!parse_u64_exact(toks[2], declared_size)) {
        return set_err(err, manifest_path, "shard.size", "invalid shard size for " + name + ": " + toks[2]);
    }
    if (!parse_hex32_exact(toks[3], declared_crc)) {
        return set_err(err, manifest_path, "shard.header_crc32c", "invalid shard header CRC32C for " + name + ": " + toks[3]);
    }
    std::string man_sha;
    if (toks.size() == 5) {
        if (!stblid::is_sha256(toks[4])) {
            return set_err(err, manifest_path, "shard.sha256", "invalid shard SHA-256 for " + name);
        }
        man_sha = toks[4];
    }

    auto it = shard_by_name.find(name);
    if (it == shard_by_name.end()) {
        return set_err(err, manifest_path, "shard", "checkpoint has no shard named " + name);
    }
    const SourceShardInfo &src = cat.source_shards[it->second];
    if (src.size != declared_size) {
        return set_err(err, manifest_path, "shard.size",
                       name + " size mismatch (manifest " + std::to_string(declared_size) +
                           ", checkpoint " + std::to_string(src.size) + ")");
    }
    if (src.header_crc32c != declared_crc) {
        return set_err(err, manifest_path, "shard.header_crc32c",
                       name + " header CRC32C mismatch (manifest " + hex8(declared_crc) +
                           ", checkpoint " + hex8(src.header_crc32c) + ")");
    }

    IdentityEvidence ev = IdentityEvidence::kMissingBothSha256;
    if (!man_sha.empty() && !src.current_sha256.empty()) {
        if (man_sha != src.current_sha256) {
            return set_err(err, manifest_path, "shard.sha256",
                           name + " content SHA-256 mismatch (manifest " + man_sha.substr(0, 12) +
                               ", checkpoint " + src.current_sha256.substr(0, 12) + ")");
        }
        ev = IdentityEvidence::kVerifiedSha256;
    } else if (man_sha.empty() && !src.current_sha256.empty()) {
        ev = IdentityEvidence::kMissingManifestSha256;
    } else if (!man_sha.empty() && src.current_sha256.empty()) {
        ev = IdentityEvidence::kMissingSourceSha256;
    }

    ShardIdentity id;
    id.name = name;
    id.size = declared_size;
    id.header_crc32c = declared_crc;
    id.manifest_sha256 = man_sha;
    id.current_sha256 = src.current_sha256;
    id.evidence = ev;
    out_shards.push_back(std::move(id));
    return true;
}

using FileIdentities = std::set<std::pair<dev_t, ino_t>>;

bool open_expert_store_catalog(const std::string &expert_dir,
                               const ExpectedSpec &spec,
                               const WeightCatalog &cat,
                               const std::map<std::string, size_t> &shard_by_name,
                               FileIdentities &seen_inodes,
                               std::set<std::string> &in_scope_tensors,
                               ExpertStoreCatalog &out,
                               Error &err) {
    std::string canonical_dir;
    if (!canonicalize_dir(expert_dir, canonical_dir, expert_dir, err)) return false;

    std::string man_path;
    uint64_t man_size = 0;
    std::pair<dev_t, ino_t> man_inode{};
    if (!resolve_regular_file_under_dir(canonical_dir, "f11.manifest", "f11.manifest", man_path, man_size, man_inode, err)) {
        return false;
    }
    if (!seen_inodes.insert(man_inode).second) {
        return set_err(err, man_path, "manifest", "manifest aliases a source shard or another store file");
    }
    std::string text;
    if (!read_text_file(man_path, text, "f11.manifest", err)) return false;

    out = ExpertStoreCatalog{};
    out.dir = expert_dir;
    out.canonical_dir = canonical_dir;
    out.manifest_path = man_path;

    bool seen_head = false;
    bool seen_end = false;
    bool seen_tag = false;
    bool seen_model_type = false;
    bool seen_cfg_crc = false;
    bool seen_experts = false;
    bool seen_expert_bytes = false;
    bool seen_blocks = false;
    bool seen_total = false;
    std::string declared_model_type;
    std::string declared_cfg_crc;
    double declared_ratio = 0.0;

    std::set<std::string> seen_shards;
    struct ParsedPattern {
        uint32_t block_idx = 0;
        std::string pattern;
        bool has_from = false;
        uint32_t from_layer = 0;
    };
    std::vector<ParsedPattern> parsed_patterns;

    struct ParsedSrc {
        uint32_t layer = 0;
        uint32_t block = 0;
        std::string tensor;
        std::string shard;
        uint64_t off = 0;
        int32_t rows = 0;
        int32_t k = 0;
        uint64_t at = 0;
        uint64_t bytes = 0;
    };
    struct ParsedLayer {
        uint32_t layer = 0;
        std::string file_name;
        uint64_t esc_first = 0;
        uint64_t esc_n = 0;
        std::vector<ParsedSrc> srcs;
    };
    std::vector<ParsedLayer> parsed_layers;
    std::map<uint32_t, size_t> layer_idx_by_id;

    size_t pos = 0;
    size_t line_no = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        const std::string raw_line = nl == std::string::npos ? text.substr(pos) : text.substr(pos, nl - pos);
        pos = nl == std::string::npos ? text.size() + 1 : nl + 1;
        line_no++;
        if (raw_line.find('\r') != std::string::npos) {
            return set_err(err, man_path, "line " + std::to_string(line_no), "unexpected carriage return in manifest");
        }
        const auto toks = split_tokens(raw_line);
        if (toks.empty()) continue;

        if (seen_end) {
            return set_err(err, man_path, "end", "unexpected content after end line");
        }
        const std::string &key = toks[0];
        if (!seen_head) {
            uint32_t ver = 0;
            if (toks.size() != 2 || key != "stbl-f11" || !parse_u32_exact(toks[1], ver) || ver != f11::kVersion) {
                return set_err(err, man_path, "header",
                               "unsupported magic or version (expected 'stbl-f11 " +
                                   std::to_string(f11::kVersion) + "', got '" + raw_line + "')");
            }
            seen_head = true;
            continue;
        }

        if (key == "tag") {
            if (seen_tag || toks.size() != 2) {
                return set_err(err, man_path, "tag", "duplicate or malformed tag line");
            }
            seen_tag = true;
            out.tag = toks[1];
        } else if (key == "model_type") {
            if (seen_model_type || toks.size() != 2) {
                return set_err(err, man_path, "model_type", "duplicate or malformed model_type line");
            }
            seen_model_type = true;
            declared_model_type = toks[1];
        } else if (key == "config_crc32c") {
            uint32_t tmp = 0;
            if (seen_cfg_crc || toks.size() != 2 || !parse_hex32_exact(toks[1], tmp)) {
                return set_err(err, man_path, "config_crc32c", "duplicate or malformed config_crc32c line");
            }
            seen_cfg_crc = true;
            declared_cfg_crc = hex8(tmp);
        } else if (key == "shard") {
            if (!validate_shard_identity_line(toks, man_path, cat, shard_by_name, seen_shards, out.shards, err)) {
                return false;
            }
        } else if (key == "experts") {
            if (seen_experts || toks.size() != 2 || !parse_u32_exact(toks[1], out.experts) || out.experts == 0) {
                return set_err(err, man_path, "experts", "invalid or duplicate experts line");
            }
            seen_experts = true;
        } else if (key == "expert_bytes") {
            if (seen_expert_bytes || toks.size() != 2 || !parse_u64_exact(toks[1], out.expert_bytes) ||
                out.expert_bytes == 0 || (out.expert_bytes % f11::kAlign) != 0) {
                return set_err(err, man_path, "expert_bytes", "invalid, unaligned, or duplicate expert_bytes line");
            }
            seen_expert_bytes = true;
        } else if (key == "blocks") {
            if (seen_blocks || toks.size() != 2 || !parse_u32_exact(toks[1], out.blocks) || out.blocks == 0) {
                return set_err(err, man_path, "blocks", "invalid or duplicate blocks line");
            }
            seen_blocks = true;
        } else if (key == "pattern") {
            ParsedPattern pat;
            if (toks.size() == 3) {
                pat.has_from = false;
            } else if (toks.size() == 5 && toks[3] == "from") {
                pat.has_from = true;
                if (!parse_u32_exact(toks[4], pat.from_layer)) {
                    return set_err(err, man_path, "pattern.from", "invalid pattern from layer: " + toks[4]);
                }
            } else {
                return set_err(err, man_path, "pattern", "malformed pattern line");
            }
            if (!parse_u32_exact(toks[1], pat.block_idx)) {
                return set_err(err, man_path, "pattern.block", "invalid pattern block index: " + toks[1]);
            }
            pat.pattern = toks[2];
            parsed_patterns.push_back(std::move(pat));
        } else if (key == "layer") {
            if (toks.size() != 5) {
                return set_err(err, man_path, "layer", "malformed layer line");
            }
            ParsedLayer ly;
            if (!parse_u32_exact(toks[1], ly.layer) || !is_safe_basename(toks[2]) ||
                !parse_u64_exact(toks[3], ly.esc_first) || !parse_u64_exact(toks[4], ly.esc_n)) {
                return set_err(err, man_path, "layer", "invalid field in layer line: " + raw_line);
            }
            if (layer_idx_by_id.count(ly.layer)) {
                return set_err(err, man_path, "layer", "duplicate layer number " + std::to_string(ly.layer));
            }
            layer_idx_by_id[ly.layer] = parsed_layers.size();
            ly.file_name = toks[2];
            parsed_layers.push_back(std::move(ly));
        } else if (key == "src") {
            if (toks.size() != 10) {
                return set_err(err, man_path, "src", "malformed src line");
            }
            ParsedSrc s;
            if (!parse_u32_exact(toks[1], s.layer) || !parse_u32_exact(toks[2], s.block) ||
                !is_safe_basename(toks[4]) || !parse_u64_exact(toks[5], s.off) ||
                !parse_i32_exact(toks[6], s.rows) || !parse_i32_exact(toks[7], s.k) ||
                !parse_u64_exact(toks[8], s.at) || !parse_u64_exact(toks[9], s.bytes)) {
                return set_err(err, man_path, "src", "invalid numeric or shard field in src line: " + raw_line);
            }
            s.tensor = toks[3];
            s.shard = toks[4];
            auto it = layer_idx_by_id.find(s.layer);
            if (it == layer_idx_by_id.end()) {
                return set_err(err, man_path, "src", "src before its layer line: layer " + std::to_string(s.layer));
            }
            ParsedLayer &ly = parsed_layers[it->second];
            if (s.block != (uint32_t)ly.srcs.size()) {
                return set_err(err, man_path, "src",
                               "layer " + std::to_string(s.layer) + " block " + std::to_string(s.block) + " out of order");
            }
            ly.srcs.push_back(std::move(s));
        } else if (key == "total") {
            if (seen_total || toks.size() != 5 ||
                !parse_u64_exact(toks[1], out.raw_total) || !parse_u64_exact(toks[2], out.f11_total) ||
                !parse_u64_exact(toks[3], out.esc_total) || !parse_finite_nonneg_double(toks[4], declared_ratio)) {
                return set_err(err, man_path, "total", "duplicate or malformed total line");
            }
            seen_total = true;
        } else if (key == "end") {
            if (toks.size() != 1) {
                return set_err(err, man_path, "end", "end line takes no arguments");
            }
            seen_end = true;
        } else {
            return set_err(err, man_path, key, "unknown manifest key: " + key);
        }
    }

    if (!seen_head || !seen_end || !seen_model_type || !seen_cfg_crc || !seen_experts || !seen_expert_bytes || !seen_blocks || !seen_total) {
        return set_err(err, man_path, "manifest", "incomplete f11.manifest (missing required header/total/end fields)");
    }
    if (out.shards.empty()) {
        return set_err(err, man_path, "shard", "f11.manifest names no source shard");
    }
    if (declared_model_type != spec.model_type) {
        return set_err(err, man_path, "model_type",
                       "manifest model_type '" + declared_model_type + "' != expected '" + spec.model_type + "'");
    }
    if (declared_cfg_crc != hex8(cat.config_crc32c)) {
        return set_err(err, man_path, "config_crc32c",
                       "manifest config_crc32c " + declared_cfg_crc + " != checkpoint " + hex8(cat.config_crc32c));
    }
    if (spec.expected_experts != 0 && out.experts != spec.expected_experts) {
        return set_err(err, man_path, "experts",
                       "manifest experts " + std::to_string(out.experts) + " != spec " + std::to_string(spec.expected_experts));
    }
    if (cat.has_config_experts && out.experts != cat.config_experts) {
        return set_err(err, man_path, "experts",
                       "manifest experts " + std::to_string(out.experts) + " != config.json " + std::to_string(cat.config_experts));
    }

    // Reconstruct and validate pattern groups against spec.expert_groups.
    if (parsed_patterns.empty() || parsed_patterns.size() % out.blocks != 0) {
        return set_err(err, man_path, "pattern", "pattern count does not match blocks count");
    }
    const size_t n_groups = parsed_patterns.size() / out.blocks;
    if (n_groups != spec.expert_groups.size()) {
        return set_err(err, man_path, "pattern",
                       "manifest has " + std::to_string(n_groups) + " pattern group(s), expected " +
                           std::to_string(spec.expert_groups.size()));
    }
    for (size_t gi = 0; gi < n_groups; gi++) {
        const auto &eg_spec = spec.expert_groups[gi];
        if (eg_spec.patterns.size() != out.blocks) {
            return set_err(err, man_path, "blocks",
                           "manifest blocks " + std::to_string(out.blocks) + " != spec group pattern count " +
                               std::to_string(eg_spec.patterns.size()));
        }
        uint32_t group_from = 0;
        ExpertGroupCatalog gc;
        gc.group = eg_spec.group;
        for (uint32_t b = 0; b < out.blocks; b++) {
            const ParsedPattern &pp = parsed_patterns[gi * out.blocks + b];
            if (pp.block_idx != b) {
                return set_err(err, man_path, "pattern", "pattern block index out of order");
            }
            if (gi == 0) {
                if (pp.has_from) {
                    return set_err(err, man_path, "pattern.from", "first pattern group must not specify 'from'");
                }
            } else {
                if (!pp.has_from) {
                    return set_err(err, man_path, "pattern.from", "subsequent pattern group must specify 'from'");
                }
                if (b == 0) {
                    group_from = pp.from_layer;
                } else if (pp.from_layer != group_from) {
                    return set_err(err, man_path, "pattern.from", "inconsistent 'from' inside pattern group");
                }
            }
            if (pp.pattern != eg_spec.patterns[b]) {
                return set_err(err, man_path, "pattern",
                               "unexpected pattern '" + pp.pattern + "' (expected '" + eg_spec.patterns[b] + "')");
            }
            gc.patterns.push_back(pp.pattern);
        }
        gc.first_manifest_layer = group_from;
        if (gi > 0 && gc.first_manifest_layer <= out.groups.back().first_manifest_layer) {
            return set_err(err, man_path, "pattern.from", "pattern group 'from' offsets must strictly increase");
        }
        out.groups.push_back(std::move(gc));
    }

    // Validate layer order, group assignments, source tensor matching, shapes, and byte bounds.
    if (parsed_layers.empty()) {
        return set_err(err, man_path, "layer", "f11.manifest has zero layers");
    }
    for (size_t gi = 1; gi < n_groups; gi++) {
        if (out.groups[gi].first_manifest_layer >= parsed_layers.size()) {
            return set_err(err, man_path, "pattern.from",
                           "pattern group 'from' layer " + std::to_string(out.groups[gi].first_manifest_layer) +
                               " is out of range for " + std::to_string(parsed_layers.size()) + " manifest layer(s)");
        }
    }
    if (out.esc_total > 0xffffffffull) {
        return set_err(err, man_path, "total.esc_total", "exception count exceeds uint32 range");
    }

    uint64_t layer_file_bytes = 0;
    if (!checked_mul_u64(out.expert_bytes, out.experts, layer_file_bytes)) {
        return set_err(err, man_path, "expert_bytes", "expert_bytes * experts overflows uint64");
    }

    uint64_t esc_cursor = 0;
    uint64_t calc_raw_total = 0;
    uint64_t calc_f11_total = 0;
    std::vector<uint32_t> group_layer_counts(n_groups, 0);
    std::vector<std::pair<int32_t, int32_t>> ref_shapes(out.blocks);
    std::set<std::string> seen_layer_files;
    std::set<std::string> seen_layer_canonical_paths;

    for (size_t li = 0; li < parsed_layers.size(); li++) {
        const ParsedLayer &pl = parsed_layers[li];
        if (pl.layer != (uint32_t)li) {
            return set_err(err, man_path, "layer",
                           "expected sequential manifest layer " + std::to_string(li) + ", got " + std::to_string(pl.layer));
        }
        if (pl.srcs.size() != out.blocks) {
            return set_err(err, man_path, "src",
                           "layer " + std::to_string(pl.layer) + " has " + std::to_string(pl.srcs.size()) +
                               " src entries, expected " + std::to_string(out.blocks));
        }
        if (pl.esc_first != esc_cursor) {
            return set_err(err, man_path, "layer.esc_first",
                           "layer " + std::to_string(pl.layer) + " exception window is not contiguous (expected " +
                               std::to_string(esc_cursor) + ", got " + std::to_string(pl.esc_first) + ")");
        }
        if (!checked_add_u64(esc_cursor, pl.esc_n, esc_cursor) || esc_cursor > 0xffffffffull) {
            return set_err(err, man_path, "layer.esc_n", "layer exception window overflows uint32 range");
        }

        size_t gi = 0;
        for (size_t g = 0; g < n_groups; g++) {
            if (pl.layer >= out.groups[g].first_manifest_layer) gi = g;
        }
        const uint32_t group_layer = pl.layer - out.groups[gi].first_manifest_layer;
        if (group_layer != group_layer_counts[gi]) {
            return set_err(err, man_path, "layer",
                           "group " + std::string(expert_group_name(out.groups[gi].group)) +
                               " layer index discontinuity at manifest layer " + std::to_string(pl.layer));
        }
        group_layer_counts[gi]++;

        if (!seen_layer_files.insert(pl.file_name).second) {
            return set_err(err, man_path, "layer.file", "duplicate layer file " + pl.file_name);
        }
        std::string canonical_layer_file;
        uint64_t actual_file_size = 0;
        std::pair<dev_t, ino_t> layer_inode{};
        if (!resolve_regular_file_under_dir(canonical_dir, pl.file_name, "layer.file", canonical_layer_file, actual_file_size, layer_inode, err)) {
            return false;
        }
        if (canonical_layer_file == man_path) {
            return set_err(err, canonical_layer_file, "layer.file", "layer file aliases f11.manifest");
        }
        if (!seen_layer_canonical_paths.insert(canonical_layer_file).second ||
            !seen_inodes.insert(layer_inode).second) {
            return set_err(err, canonical_layer_file, "layer.file",
                           "multiple entries resolve to the same file: " + canonical_layer_file);
        }
        if (actual_file_size != layer_file_bytes) {
            return set_err(err, canonical_layer_file, "file_size",
                           "expected " + std::to_string(layer_file_bytes) + " bytes, got " + std::to_string(actual_file_size));
        }

        ExpertLayerCatalog lc;
        lc.group = out.groups[gi].group;
        lc.group_layer = group_layer;
        lc.manifest_layer = pl.layer;
        lc.manifest_ordinal = (uint32_t)li;
        lc.file_name = pl.file_name;
        lc.canonical_path = canonical_layer_file;
        lc.file_size = actual_file_size;
        lc.esc_first = pl.esc_first;
        lc.esc_n = pl.esc_n;

        uint64_t slot_cursor = 0;
        for (uint32_t b = 0; b < out.blocks; b++) {
            const ParsedSrc &ps = pl.srcs[b];
            const std::string want_tensor = replace_layer_token(out.groups[gi].patterns[b], group_layer);
            if (ps.tensor != want_tensor) {
                return set_err(err, man_path, "src.tensor",
                               "layer " + std::to_string(pl.layer) + " block " + std::to_string(b) +
                                   " tensor mismatch (manifest '" + ps.tensor + "', expected '" + want_tensor + "')");
            }
            if (!seen_shards.count(ps.shard)) {
                return set_err(err, man_path, "src.shard", "src references undeclared shard " + ps.shard);
            }
            auto sit = cat.source_tensors.find(ps.tensor);
            if (sit == cat.source_tensors.end()) {
                return set_err(err, man_path, "src.tensor", "checkpoint missing source tensor " + ps.tensor);
            }
            const SourceTensorInfo &st = sit->second;
            if (st.dtype != DT_BF16 || st.rank != 3) {
                return set_err(err, man_path, "src.tensor", ps.tensor + " must be 3-D BF16");
            }
            if (st.shard_name != ps.shard || st.offset != ps.off || st.experts != out.experts ||
                st.rows != ps.rows || st.k != ps.k) {
                return set_err(err, man_path, "src",
                               ps.tensor + " metadata does not match checkpoint shard/offset/shape");
            }
            if (!f11::shape_k(ps.rows, ps.k)) {
                return set_err(err, man_path, "src.shape", ps.tensor + " has unsupported F11 K shape");
            }
            if (li == 0) {
                ref_shapes[b] = {ps.rows, ps.k};
                if (!spec.expected_block_shapes.empty() &&
                    (b >= spec.expected_block_shapes.size() ||
                     spec.expected_block_shapes[b] != ref_shapes[b])) {
                    return set_err(err, man_path, "src.shape",
                                   ps.tensor + " shape does not match expected production shape");
                }
            } else if (ref_shapes[b] != std::make_pair(ps.rows, ps.k)) {
                return set_err(err, man_path, "src.shape", ps.tensor + " shape differs across layers");
            }

            const uint64_t expected_packed = f11::expert_block_bytes(ps.rows, ps.k);
            if ((ps.at % f11::kAlign) != 0 || ps.at != slot_cursor || ps.bytes != expected_packed) {
                return set_err(err, man_path, "src.layout",
                               ps.tensor + " packed offset/size mismatch (at=" + std::to_string(ps.at) +
                                   ", bytes=" + std::to_string(ps.bytes) + ", expected_bytes=" +
                                   std::to_string(expected_packed) + ")");
            }
            if (!checked_add_u64(slot_cursor, ps.bytes, slot_cursor)) {
                return set_err(err, man_path, "src.at", "slot offset overflow");
            }

            uint64_t raw_proj = 0;
            uint64_t raw_tensor = 0;
            if (!checked_mul_u64((uint64_t)ps.rows, (uint64_t)ps.k, raw_proj) ||
                !checked_mul_u64(raw_proj, 2ull, raw_proj) ||
                !checked_mul_u64(raw_proj, out.experts, raw_tensor) ||
                raw_tensor != st.nbytes) {
                return set_err(err, man_path, "src.nbytes", ps.tensor + " raw BF16 byte count mismatch");
            }
            if (!checked_add_u64(calc_raw_total, raw_tensor, calc_raw_total)) {
                return set_err(err, man_path, "total.raw_total", "raw_total overflow");
            }

            if (!in_scope_tensors.insert(ps.tensor).second) {
                return set_err(err, man_path, "src.tensor", "duplicate expert tensor coverage: " + ps.tensor);
            }

            ExpertProjectionCatalog pc;
            pc.projection_index = b;
            pc.tensor_name = ps.tensor;
            pc.shard_name = ps.shard;
            pc.source_shard_index = st.shard_index;
            pc.source_tensor_offset = ps.off;
            pc.rows = ps.rows;
            pc.k = ps.k;
            pc.slot_offset = ps.at;
            pc.packed_bytes = ps.bytes;
            pc.raw_bf16_bytes = raw_proj;
            lc.projections.push_back(std::move(pc));
        }
        if (slot_cursor != out.expert_bytes) {
            return set_err(err, man_path, "expert_bytes",
                           "layer " + std::to_string(pl.layer) + " blocks end at " + std::to_string(slot_cursor) +
                               " != expert_bytes " + std::to_string(out.expert_bytes));
        }
        if (!checked_add_u64(calc_f11_total, layer_file_bytes, calc_f11_total)) {
            return set_err(err, man_path, "total.f11_total", "f11_total overflow");
        }
        out.layers.push_back(std::move(lc));
    }

    for (size_t gi = 0; gi < n_groups; gi++) {
        out.groups[gi].layer_count = group_layer_counts[gi];
        const uint32_t want_layers = spec.expert_groups[gi].expected_layers;
        if (want_layers != 0 && group_layer_counts[gi] != want_layers) {
            return set_err(err, man_path, "layer",
                           "group " + std::string(expert_group_name(out.groups[gi].group)) + " has " +
                               std::to_string(group_layer_counts[gi]) + " layer(s), expected " + std::to_string(want_layers));
        }
        if (spec.expert_groups[gi].required && group_layer_counts[gi] == 0) {
            return set_err(err, man_path, "layer",
                           "required expert group " + std::string(expert_group_name(out.groups[gi].group)) + " has 0 layers");
        }
        if (out.groups[gi].group == ExpertGroup::kMain && cat.has_config_layers &&
            group_layer_counts[gi] != cat.config_layers) {
            return set_err(err, man_path, "layer",
                           "main expert layer count " + std::to_string(group_layer_counts[gi]) +
                               " != config.json num_hidden_layers " + std::to_string(cat.config_layers));
        }
        if (out.groups[gi].group == ExpertGroup::kMtp && cat.has_config_mtp_layers &&
            group_layer_counts[gi] != cat.config_mtp_layers) {
            return set_err(err, man_path, "layer",
                           "MTP expert layer count " + std::to_string(group_layer_counts[gi]) +
                               " != config.json mtp_num_hidden_layers " + std::to_string(cat.config_mtp_layers));
        }
        if (gi > 0) {
            const uint32_t prev_end = out.groups[gi - 1].first_manifest_layer + out.groups[gi - 1].layer_count;
            if (out.groups[gi].first_manifest_layer != prev_end) {
                return set_err(err, man_path, "pattern.from",
                               "group " + std::string(expert_group_name(out.groups[gi].group)) +
                                   " starts at " + std::to_string(out.groups[gi].first_manifest_layer) +
                                   ", expected " + std::to_string(prev_end));
            }
        }
    }

    // Verify all in-scope checkpoint expert tensors are covered exactly once (no missing layers or wrong-dtype tensors).
    if (spec.require_exact_expert_coverage) {
        for (size_t gi = 0; gi < spec.expert_groups.size(); gi++) {
            const auto &eg_spec = spec.expert_groups[gi];
            const uint32_t expected_cnt = group_layer_counts[gi];
            for (uint32_t L = 0; L < 4096; L++) {
                int hits = 0;
                for (const std::string &pat : eg_spec.patterns) {
                    const std::string tname = replace_layer_token(pat, L);
                    if (cat.source_tensors.count(tname)) hits++;
                }
                if (L < expected_cnt) {
                    if (hits != (int)eg_spec.patterns.size()) {
                        return set_err(err, man_path, "coverage",
                                       "missing checkpoint tensor for " + std::string(expert_group_name(eg_spec.group)) +
                                           " layer " + std::to_string(L));
                    }
                } else if (hits > 0) {
                    return set_err(err, man_path, "coverage",
                                   "checkpoint has unmapped expert layer " + std::to_string(L) + " in group " +
                                       expert_group_name(eg_spec.group));
                }
            }
        }
    }

    if (esc_cursor != out.esc_total) {
        return set_err(err, man_path, "total.esc_total",
                       "layer exception sum " + std::to_string(esc_cursor) + " != total " + std::to_string(out.esc_total));
    }
    if (calc_raw_total != out.raw_total || calc_f11_total != out.f11_total) {
        return set_err(err, man_path, "total",
                       "total line mismatch (computed raw=" + std::to_string(calc_raw_total) +
                           ", f11=" + std::to_string(calc_f11_total) + "; manifest raw=" +
                           std::to_string(out.raw_total) + ", f11=" + std::to_string(out.f11_total) + ")");
    }

    // Validate exc.bin and index.bin files & sizes, then read and verify index.bin contiguity.
    uint64_t actual_exc_size = 0;
    std::pair<dev_t, ino_t> exc_inode{};
    if (!resolve_regular_file_under_dir(canonical_dir, "exc.bin", "exc.bin", out.exc_path, actual_exc_size, exc_inode, err)) {
        return false;
    }
    if (out.exc_path == man_path || seen_layer_canonical_paths.count(out.exc_path) ||
        !seen_inodes.insert(exc_inode).second) {
        return set_err(err, out.exc_path, "exc.bin", "exc.bin resolves to the same file as another store entry");
    }
    if (actual_exc_size != out.esc_total) {
        return set_err(err, out.exc_path, "file_size",
                       "exc.bin size " + std::to_string(actual_exc_size) + " != manifest esc_total " +
                           std::to_string(out.esc_total));
    }

    uint64_t total_index_entries = 0;
    uint64_t expected_index_bytes = 0;
    if (!checked_mul_u64((uint64_t)out.layers.size(), out.experts, total_index_entries) ||
        !checked_mul_u64(total_index_entries, out.blocks, total_index_entries) ||
        !checked_mul_u64(total_index_entries, sizeof(ExpertIndexEntry), expected_index_bytes)) {
        return set_err(err, man_path, "index.bin", "index size overflows uint64");
    }

    uint64_t actual_index_size = 0;
    std::pair<dev_t, ino_t> index_inode{};
    if (!resolve_regular_file_under_dir(canonical_dir, "index.bin", "index.bin", out.index_path, actual_index_size, index_inode, err)) {
        return false;
    }
    if (out.index_path == man_path || out.index_path == out.exc_path ||
        seen_layer_canonical_paths.count(out.index_path) || !seen_inodes.insert(index_inode).second) {
        return set_err(err, out.index_path, "index.bin", "index.bin resolves to the same file as another store entry");
    }
    if (actual_index_size != expected_index_bytes) {
        return set_err(err, out.index_path, "file_size",
                       "index.bin size " + std::to_string(actual_index_size) + " != expected " +
                           std::to_string(expected_index_bytes));
    }

    out.index_entries.resize((size_t)total_index_entries);
    if (expected_index_bytes > 0) {
        if (!read_exact_file(out.index_path, "index.bin",
                             reinterpret_cast<uint8_t *>(out.index_entries.data()),
                             (size_t)expected_index_bytes, err)) {
            return false;
        }
    }

    // Validate every index entry's exception range against layer windows and exc_total.
    for (size_t li = 0; li < out.layers.size(); li++) {
        const ExpertLayerCatalog &lc = out.layers[li];
        uint64_t cursor = lc.esc_first;
        uint64_t layer_end = 0;
        if (!checked_add_u64(lc.esc_first, lc.esc_n, layer_end) || layer_end > out.esc_total) {
            return set_err(err, out.index_path, "layer_window", "layer exception window exceeds esc_total");
        }
        for (uint32_t e = 0; e < out.experts; e++) {
            for (uint32_t b = 0; b < out.blocks; b++) {
                const size_t idx = ((li * out.experts + e) * out.blocks) + b;
                const ExpertIndexEntry &ix = out.index_entries[idx];
                const ExpertProjectionCatalog &pc = lc.projections[b];
                const uint64_t max_esc =
                    std::min<uint64_t>((uint64_t)pc.rows * (uint64_t)pc.k, (uint64_t)pc.rows * 8ull * 255ull);
                if (ix.esc > max_esc) {
                    return set_err(err, out.index_path, "esc",
                                   "exception count " + std::to_string(ix.esc) +
                                       " exceeds K-layout bound " + std::to_string(max_esc) +
                                       " at layer " + std::to_string(lc.manifest_layer) +
                                       " expert " + std::to_string(e) + " block " + std::to_string(b));
                }
                if (ix.first != cursor) {
                    return set_err(err, out.index_path, "first",
                                   "non-contiguous exception offset at layer " + std::to_string(lc.manifest_layer) +
                                       " expert " + std::to_string(e) + " block " + std::to_string(b) +
                                       " (expected " + std::to_string(cursor) + ", got " + std::to_string(ix.first) + ")");
                }
                uint64_t next = 0;
                if (!checked_add_u64(ix.first, ix.esc, next) || next > layer_end || next > out.esc_total) {
                    return set_err(err, out.index_path, "esc",
                                   "exception range overflow at layer " + std::to_string(lc.manifest_layer) +
                                       " expert " + std::to_string(e) + " block " + std::to_string(b));
                }
                cursor = next;
            }
        }
        if (cursor != layer_end) {
            return set_err(err, out.index_path, "esc",
                           "index entries in layer " + std::to_string(lc.manifest_layer) + " end at " +
                               std::to_string(cursor) + " != layer end " + std::to_string(layer_end));
        }
    }

    return true;
}

bool parse_scope_tokens(const std::vector<std::string> &toks,
                        const std::string &man_path,
                        const ExpectedSpec &spec,
                        std::vector<std::pair<int32_t, int32_t>> &skip_shapes,
                        bool &not_bf16_pass,
                        Error &err) {
    skip_shapes.clear();
    not_bf16_pass = false;
    if (toks.size() < 2) {
        return set_err(err, man_path, "scope", "scope line has no options");
    }
    if (toks.size() == 2 && toks[1] == "all") {
        return true;
    }
    size_t i = 1;
    std::set<std::pair<int32_t, int32_t>> seen_skips;
    while (i < toks.size()) {
        if (toks[i] == "skip-shape") {
            if (!spec.allow_skip_shapes) {
                return set_err(err, man_path, "scope", "skip-shape is disallowed by spec");
            }
            if (i + 1 >= toks.size()) {
                return set_err(err, man_path, "scope", "missing ROWSxK after skip-shape");
            }
            const std::string &dim_str = toks[i + 1];
            const size_t x = dim_str.find('x');
            int32_t r = 0, k = 0;
            if (x == std::string::npos ||
                !parse_i32_exact(dim_str.substr(0, x), r) ||
                !parse_i32_exact(dim_str.substr(x + 1), k) ||
                r <= 0 || k <= 0) {
                return set_err(err, man_path, "scope", "invalid skip-shape dimensions: " + dim_str);
            }
            if (seen_skips.insert({r, k}).second) {
                skip_shapes.emplace_back(r, k);
            }
            i += 2;
        } else if (toks[i] == "not-bf16") {
            if (i + 1 >= toks.size() || toks[i + 1] != "pass") {
                return set_err(err, man_path, "scope", "malformed not-bf16 scope token");
            }
            if (!spec.allow_not_bf16_pass) {
                return set_err(err, man_path, "scope", "not-bf16 pass is disallowed by spec");
            }
            not_bf16_pass = true;
            i += 2;
        } else {
            return set_err(err, man_path, "scope", "unsupported scope option: " + toks[i]);
        }
    }
    return true;
}

bool open_resident_store_catalog(const std::string &resident_dir,
                                 const ExpectedSpec &spec,
                                 const WeightCatalog &cat,
                                 const std::map<std::string, size_t> &shard_by_name,
                                 FileIdentities &seen_inodes,
                                 std::set<std::string> &in_scope_tensors,
                                 ResidentStoreCatalog &out,
                                 Error &err) {
    std::string canonical_dir;
    if (!canonicalize_dir(resident_dir, canonical_dir, resident_dir, err)) return false;

    std::string man_path;
    uint64_t man_size = 0;
    std::pair<dev_t, ino_t> man_inode{};
    if (!resolve_regular_file_under_dir(canonical_dir, "res.manifest", "res.manifest", man_path, man_size, man_inode, err)) {
        return false;
    }
    if (!seen_inodes.insert(man_inode).second) {
        return set_err(err, man_path, "manifest", "manifest aliases a source shard or another store file");
    }
    std::string text;
    if (!read_text_file(man_path, text, "res.manifest", err)) return false;

    out = ResidentStoreCatalog{};
    out.dir = resident_dir;
    out.canonical_dir = canonical_dir;
    out.manifest_path = man_path;

    bool seen_head = false;
    bool seen_end = false;
    bool seen_tag = false;
    bool seen_model_type = false;
    bool seen_cfg_crc = false;
    bool seen_scope = false;
    bool seen_total = false;
    std::string declared_model_type;
    std::string declared_cfg_crc;
    uint64_t declared_mat_count = 0;
    double declared_ratio = 0.0;

    std::set<std::string> seen_shards;
    std::vector<ResidentEntryCatalog> parsed_mats;
    std::vector<ResidentEntryCatalog> parsed_skips;
    std::set<std::string> seen_names;

    size_t pos = 0;
    size_t line_no = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        const std::string raw_line = nl == std::string::npos ? text.substr(pos) : text.substr(pos, nl - pos);
        pos = nl == std::string::npos ? text.size() + 1 : nl + 1;
        line_no++;
        if (raw_line.find('\r') != std::string::npos) {
            return set_err(err, man_path, "line " + std::to_string(line_no), "unexpected carriage return in manifest");
        }
        const auto toks = split_tokens(raw_line);
        if (toks.empty()) continue;

        if (seen_end) {
            return set_err(err, man_path, "end", "unexpected content after end line");
        }
        const std::string &key = toks[0];
        if (!seen_head) {
            uint32_t ver = 0;
            if (toks.size() != 2 || key != "stbl-f11res" || !parse_u32_exact(toks[1], ver) || ver != f11::kVersion) {
                return set_err(err, man_path, "header",
                               "unsupported magic or version (expected 'stbl-f11res " +
                                   std::to_string(f11::kVersion) + "', got '" + raw_line + "')");
            }
            seen_head = true;
            continue;
        }

        if (key == "tag") {
            if (seen_tag || toks.size() != 2) {
                return set_err(err, man_path, "tag", "duplicate or malformed tag line");
            }
            seen_tag = true;
            out.tag = toks[1];
        } else if (key == "model_type") {
            if (seen_model_type || toks.size() != 2) {
                return set_err(err, man_path, "model_type", "duplicate or malformed model_type line");
            }
            seen_model_type = true;
            declared_model_type = toks[1];
        } else if (key == "config_crc32c") {
            uint32_t tmp = 0;
            if (seen_cfg_crc || toks.size() != 2 || !parse_hex32_exact(toks[1], tmp)) {
                return set_err(err, man_path, "config_crc32c", "duplicate or malformed config_crc32c line");
            }
            seen_cfg_crc = true;
            declared_cfg_crc = hex8(tmp);
        } else if (key == "shard") {
            if (!validate_shard_identity_line(toks, man_path, cat, shard_by_name, seen_shards, out.shards, err)) {
                return false;
            }
        } else if (key == "scope") {
            if (seen_scope) {
                return set_err(err, man_path, "scope", "duplicate scope line");
            }
            if (!parse_scope_tokens(toks, man_path, spec, out.skip_shapes, out.not_bf16_pass, err)) {
                return false;
            }
            seen_scope = true;
        } else if (key == "skip") {
            if (toks.size() != 6) {
                return set_err(err, man_path, "skip", "malformed skip line");
            }
            ResidentEntryCatalog e;
            e.storage = ResidentStorageKind::kSkippedBf16;
            e.layout = ResidentLayout::kBf16Raw;
            e.tensor_name = toks[1];
            e.shard_name = toks[2];
            if (!is_safe_basename(e.shard_name) ||
                !parse_u64_exact(toks[3], e.source_offset) ||
                !parse_i32_exact(toks[4], e.rows) ||
                !parse_i32_exact(toks[5], e.k)) {
                return set_err(err, man_path, "skip", "invalid skip line: " + raw_line);
            }
            if (!seen_names.insert(e.tensor_name).second) {
                return set_err(err, man_path, "skip", "duplicate resident tensor: " + e.tensor_name);
            }
            parsed_skips.push_back(std::move(e));
        } else if (key == "mat") {
            if (toks.size() != 10) {
                return set_err(err, man_path, "mat", "malformed mat line");
            }
            ResidentEntryCatalog e;
            e.storage = ResidentStorageKind::kF11Packed;
            e.tensor_name = toks[1];
            e.shard_name = toks[2];
            if (!is_safe_basename(e.shard_name) ||
                !parse_u64_exact(toks[3], e.source_offset) ||
                !parse_i32_exact(toks[4], e.rows) ||
                !parse_i32_exact(toks[5], e.k) ||
                !parse_u64_exact(toks[6], e.packed_offset) ||
                !parse_u64_exact(toks[7], e.packed_bytes) ||
                !parse_u64_exact(toks[8], e.esc_n) ||
                !parse_hex32_exact(toks[9], e.crc_block)) {
                return set_err(err, man_path, "mat", "invalid field in mat line: " + raw_line);
            }
            if (!seen_names.insert(e.tensor_name).second) {
                return set_err(err, man_path, "mat", "duplicate resident tensor: " + e.tensor_name);
            }
            parsed_mats.push_back(std::move(e));
        } else if (key == "total") {
            if (seen_total || toks.size() != 6 ||
                !parse_u64_exact(toks[1], declared_mat_count) ||
                !parse_u64_exact(toks[2], out.raw_total) ||
                !parse_u64_exact(toks[3], out.packed_total) ||
                !parse_u64_exact(toks[4], out.esc_total) ||
                !parse_finite_nonneg_double(toks[5], declared_ratio)) {
                return set_err(err, man_path, "total", "duplicate or malformed total line");
            }
            seen_total = true;
        } else if (key == "end") {
            if (toks.size() != 1) {
                return set_err(err, man_path, "end", "end line takes no arguments");
            }
            seen_end = true;
        } else {
            return set_err(err, man_path, key, "unknown manifest key: " + key);
        }
    }

    if (!seen_head || !seen_end || !seen_model_type || !seen_cfg_crc || !seen_scope || !seen_total) {
        return set_err(err, man_path, "manifest", "incomplete res.manifest");
    }
    if (out.shards.empty()) {
        return set_err(err, man_path, "shard", "res.manifest names no source shard");
    }
    if (declared_model_type != spec.model_type) {
        return set_err(err, man_path, "model_type",
                       "manifest model_type '" + declared_model_type + "' != expected '" + spec.model_type + "'");
    }
    if (declared_cfg_crc != hex8(cat.config_crc32c)) {
        return set_err(err, man_path, "config_crc32c",
                       "manifest config_crc32c " + declared_cfg_crc + " != checkpoint " + hex8(cat.config_crc32c));
    }
    if (parsed_mats.empty()) {
        return set_err(err, man_path, "mat", "res.manifest names zero converted matrices");
    }

    const std::set<std::pair<int32_t, int32_t>> skip_shape_set(out.skip_shapes.begin(), out.skip_shapes.end());
    uint64_t calc_raw = 0;
    uint64_t calc_packed = 0;
    uint64_t calc_esc = 0;
    uint64_t max_end = 0;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(parsed_mats.size());

    for (ResidentEntryCatalog &e : parsed_mats) {
        if (!seen_shards.count(e.shard_name)) {
            return set_err(err, man_path, "mat.shard", e.tensor_name + " references undeclared shard " + e.shard_name);
        }
        auto sit = cat.source_tensors.find(e.tensor_name);
        if (sit == cat.source_tensors.end()) {
            return set_err(err, man_path, "mat.tensor", "checkpoint missing resident tensor " + e.tensor_name);
        }
        const SourceTensorInfo &st = sit->second;
        if (st.dtype != DT_BF16 || st.rank != 2) {
            return set_err(err, man_path, "mat.tensor", e.tensor_name + " must be 2-D BF16");
        }
        if (st.shard_name != e.shard_name || st.offset != e.source_offset || st.rows != e.rows || st.k != e.k) {
            return set_err(err, man_path, "mat", e.tensor_name + " metadata does not match checkpoint shard/offset/shape");
        }
        if (skip_shape_set.count({e.rows, e.k})) {
            return set_err(err, man_path, "mat.shape", e.tensor_name + " has a shape declared as skipped in scope");
        }
        if (!f11::shape_ok(e.rows, e.k)) {
            return set_err(err, man_path, "mat.shape", e.tensor_name + " has unsupported F11 shape");
        }
        if (e.esc_n > 0xffffffffull) {
            return set_err(err, man_path, "mat.esc", e.tensor_name + " exception count exceeds uint32 range");
        }
        const uint64_t raw_elems = (uint64_t)e.rows * (uint64_t)e.k;
        const uint64_t lane_cap = (uint64_t)e.rows * (f11::is_w(e.k) ? 32ull : 8ull) * 255ull;
        const uint64_t max_esc = std::min(raw_elems, lane_cap);
        if (e.esc_n > max_esc) {
            return set_err(err, man_path, "mat.esc",
                           e.tensor_name + " exception count " + std::to_string(e.esc_n) +
                               " exceeds layout upper bound " + std::to_string(max_esc));
        }
        const uint64_t want_bytes = f11::block_bytes(e.rows, e.k, e.esc_n);
        if ((e.packed_offset % f11::kAlign) != 0 || (e.packed_bytes % f11::kAlign) != 0 || e.packed_bytes != want_bytes) {
            return set_err(err, man_path, "mat.layout",
                           e.tensor_name + " alignment or block byte count mismatch");
        }
        uint64_t block_end = 0;
        if (!checked_add_u64(e.packed_offset, e.packed_bytes, block_end)) {
            return set_err(err, man_path, "mat.packed_offset", e.tensor_name + " offset + bytes overflows uint64");
        }
        uint64_t raw_bytes = 0;
        if (!checked_mul_u64((uint64_t)e.rows, (uint64_t)e.k, raw_bytes) ||
            !checked_mul_u64(raw_bytes, 2ull, raw_bytes) ||
            raw_bytes != st.nbytes) {
            return set_err(err, man_path, "mat.nbytes", e.tensor_name + " raw byte count mismatch");
        }
        e.source_shard_index = st.shard_index;
        e.raw_bf16_bytes = raw_bytes;
        e.layout = f11::is_w(e.k) ? ResidentLayout::kW : ResidentLayout::kK;

        if (!checked_add_u64(calc_raw, raw_bytes, calc_raw) ||
            !checked_add_u64(calc_packed, e.packed_bytes, calc_packed) ||
            !checked_add_u64(calc_esc, e.esc_n, calc_esc)) {
            return set_err(err, man_path, "total", "resident totals overflow uint64");
        }
        spans.emplace_back(e.packed_offset, e.packed_bytes);
        max_end = std::max(max_end, block_end);
        out.entries.push_back(e);
    }

    for (ResidentEntryCatalog &e : parsed_skips) {
        if (!seen_shards.count(e.shard_name)) {
            return set_err(err, man_path, "skip.shard", e.tensor_name + " references undeclared shard " + e.shard_name);
        }
        if (!skip_shape_set.count({e.rows, e.k})) {
            return set_err(err, man_path, "skip.shape",
                           e.tensor_name + " shape " + std::to_string(e.rows) + "x" + std::to_string(e.k) +
                               " is not declared in scope skip-shape");
        }
        auto sit = cat.source_tensors.find(e.tensor_name);
        if (sit == cat.source_tensors.end()) {
            return set_err(err, man_path, "skip.tensor", "checkpoint missing skipped tensor " + e.tensor_name);
        }
        const SourceTensorInfo &st = sit->second;
        if (st.dtype != DT_BF16 || st.rank != 2 ||
            st.shard_name != e.shard_name || st.offset != e.source_offset || st.rows != e.rows || st.k != e.k) {
            return set_err(err, man_path, "skip", e.tensor_name + " metadata does not match checkpoint");
        }
        uint64_t raw_bytes = 0;
        if (!checked_mul_u64((uint64_t)e.rows, (uint64_t)e.k, raw_bytes) ||
            !checked_mul_u64(raw_bytes, 2ull, raw_bytes) ||
            raw_bytes != st.nbytes) {
            return set_err(err, man_path, "skip.nbytes", e.tensor_name + " raw byte count mismatch");
        }
        e.source_shard_index = st.shard_index;
        e.raw_bf16_bytes = raw_bytes;
        out.entries.push_back(e);
    }

    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); i++) {
        if (spans[i].first < spans[i - 1].first + spans[i - 1].second) {
            return set_err(err, man_path, "mat.packed_offset",
                           "two resident blocks overlap at byte offset " + std::to_string(spans[i].first));
        }
    }
    if (declared_mat_count != parsed_mats.size() || calc_raw != out.raw_total ||
        calc_packed != out.packed_total || calc_esc != out.esc_total || max_end != out.packed_total) {
        return set_err(err, man_path, "total",
                       "resident total line mismatch with manifest mat entries");
    }

    uint64_t actual_res_size = 0;
    std::pair<dev_t, ino_t> res_inode{};
    if (!resolve_regular_file_under_dir(canonical_dir, "res.bin", "res.bin", out.res_bin_path, actual_res_size, res_inode, err)) {
        return false;
    }
    if (out.res_bin_path == man_path || !seen_inodes.insert(res_inode).second) {
        return set_err(err, out.res_bin_path, "res.bin", "res.bin aliases a source shard or another store file");
    }
    if (actual_res_size != max_end) {
        return set_err(err, out.res_bin_path, "file_size",
                       "res.bin size " + std::to_string(actual_res_size) + " != expected " + std::to_string(max_end));
    }
    out.res_bin_size = actual_res_size;

    for (size_t i = 0; i < out.entries.size(); i++) {
        out.by_name[out.entries[i].tensor_name] = i;
    }

    // Validate exact coverage of spec.resident_patterns against checkpoint tensors.
    if (spec.require_exact_resident_coverage && !spec.resident_patterns.empty()) {
        std::set<std::string> expected_bf16_names;
        for (const std::string &pat : spec.resident_patterns) {
            const bool fixed = pat.find("{L}") == std::string::npos;
            if (fixed) {
                auto sit = cat.source_tensors.find(pat);
                if (sit == cat.source_tensors.end()) {
                    return set_err(err, man_path, "coverage", "missing required fixed resident tensor " + pat);
                }
                const SourceTensorInfo &st = sit->second;
                if (st.dtype != DT_BF16 || st.rank != 2) {
                    if (!out.not_bf16_pass) {
                        return set_err(err, man_path, "coverage", pat + " is not 2-D BF16");
                    }
                    continue;
                }
                expected_bf16_names.insert(pat);
                continue;
            }
            for (uint32_t L = 0; L < 4096; L++) {
                const std::string tname = replace_layer_token(pat, L);
                auto sit = cat.source_tensors.find(tname);
                if (sit == cat.source_tensors.end()) continue;
                if (cat.has_config_layers && L >= cat.config_layers) {
                    return set_err(err, man_path, "coverage",
                                   "checkpoint has resident tensor past config num_hidden_layers: " + tname);
                }
                const SourceTensorInfo &st = sit->second;
                if (st.dtype != DT_BF16 || st.rank != 2) {
                    if (!out.not_bf16_pass) {
                        return set_err(err, man_path, "coverage", tname + " is not 2-D BF16");
                    }
                    continue;
                }
                expected_bf16_names.insert(tname);
            }
        }
        for (const std::string &tname : expected_bf16_names) {
            if (!out.by_name.count(tname)) {
                return set_err(err, man_path, "coverage", "in-scope resident tensor missing from res.manifest: " + tname);
            }
            if (!in_scope_tensors.insert(tname).second) {
                return set_err(err, man_path, "coverage", "tensor appears in both expert and resident stores: " + tname);
            }
        }
        for (const auto &entry : out.entries) {
            if (!expected_bf16_names.count(entry.tensor_name)) {
                return set_err(err, man_path, "coverage",
                               "res.manifest contains unexpected out-of-scope tensor: " + entry.tensor_name);
            }
        }
    } else {
        for (const auto &entry : out.entries) {
            if (!in_scope_tensors.insert(entry.tensor_name).second) {
                return set_err(err, man_path, "coverage", "tensor appears in both expert and resident stores: " + entry.tensor_name);
            }
        }
    }

    return true;
}

bool is_revision(const std::string &s) {
    return s.size() == 40 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

// Resolve the pin once, before any derived store is opened. Local downloads must agree
// across all shards. A cache snapshot can supply the commit without per-shard notes.
bool check_source_revision(WeightCatalog &cat, Error &err) {
    auto &revision = cat.revision;
    const auto unconfirmed = [&](const std::string &reason) {
        return revision.expected.empty() ||
               set_err(err, "", "source_revision", "cannot confirm expected revision " + revision.expected + ": " + reason);
    };
    if (cat.source_shards.empty()) return unconfirmed("no source shards");
    std::string resolved;
    if (!canonicalize_dir(cat.checkpoint_dir, resolved, cat.checkpoint_dir, err)) return false;
    const std::filesystem::path dir(resolved);
    const std::string leaf = dir.filename().string();
    const bool snapshot = dir.parent_path().filename() == "snapshots" && is_revision(leaf);
    std::string observed = snapshot ? leaf : "";
    for (const auto &sh : cat.source_shards) {
        if (sh.current_sha256.empty()) return unconfirmed("missing or stale SHA-256 evidence for " + sh.name);
        const auto path = dir / ".cache/huggingface/download" / (sh.name + ".metadata");
        struct stat st{};
        if (snapshot && stat(path.c_str(), &st) != 0 && errno == ENOENT) continue;
        std::ifstream meta(path);
        std::string commit, etag;
        if (!std::getline(meta, commit) || !std::getline(meta, etag)) {
            return unconfirmed("missing or incomplete metadata for " + sh.name);
        }
        while (!commit.empty() && (commit.back() == '\r' || commit.back() == ' ')) commit.pop_back();
        while (!etag.empty() && (etag.back() == '\r' || etag.back() == ' ')) etag.pop_back();
        if (!is_revision(commit) || etag != sh.current_sha256) {
            return unconfirmed("invalid commit or ETag for " + sh.name);
        }
        if (!observed.empty() && observed != commit) {
            return unconfirmed("conflicting revisions " + observed + " and " + commit + " at " + sh.name);
        }
        observed = commit;
    }
    revision.source = observed;
    revision.evidence = snapshot ? "snapshot_path" : "shard_metadata";
    if (!revision.expected.empty() && observed != revision.expected) {
        return set_err(err, "", "source_revision",
                       revision.evidence + " revision " + observed + " != expected " + revision.expected);
    }
    return true;
}

}  // namespace

ExpectedSpec qwen4_moe_production_spec() {
    ExpectedSpec s;
    s.model_type = "qwen4_moe";
    s.expected_architecture = "Qwen4MoeForConditionalGeneration";
    s.expected_repo = "Qwen/Qwen4-35B-A3B";
    s.expected_revision = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
    s.expert_groups = {
        {
            ExpertGroup::kMain,
            {
                "model.language_model.layers.{L}.mlp.experts.gate_up_proj",
                "model.language_model.layers.{L}.mlp.experts.down_proj",
            },
            40,
            true,
        },
        {
            ExpertGroup::kMtp,
            {
                "mtp.layers.{L}.mlp.experts.gate_up_proj",
                "mtp.layers.{L}.mlp.experts.down_proj",
            },
            1,
            true,
        },
    };
    s.expected_experts = 256;
    s.expected_block_shapes = {{1024, 2048}, {2048, 512}};
    s.resident_patterns = qwen4_resident_patterns_from_registry();
    s.allow_skip_shapes = true;
    s.allow_not_bf16_pass = false;
    s.require_exact_expert_coverage = true;
    s.require_exact_resident_coverage = true;
    return s;
}

ExpectedSpec qwen4_moe_registry_spec() {
    ExpectedSpec s = qwen4_moe_production_spec();
    s.expected_revision.clear();
    s.expert_groups[0].expected_layers = 0;
    s.expert_groups[1].expected_layers = 0;
    s.expected_experts = 0;
    s.expected_block_shapes.clear();
    return s;
}

bool open_catalog(const std::string &checkpoint_dir,
                  const StorePaths &paths,
                  const ExpectedSpec &spec,
                  WeightCatalog &out,
                  Error &err) {
    err = Error{};
    out = WeightCatalog{};
    out.checkpoint_dir = checkpoint_dir;
    out.revision.expected = spec.expected_revision;

    if (checkpoint_dir.empty()) {
        return set_err(err, "", "checkpoint_dir", "checkpoint directory is empty");
    }

    const std::string cfg_path = checkpoint_dir + "/config.json";
    std::string cfg_bytes;
    if (!read_text_file(cfg_path, cfg_bytes, "config.json", err)) return false;
    out.config_crc32c = stblcrc::crc32c(0, cfg_bytes.data(), cfg_bytes.size());

    std::string st_err;
    if (!ckpt_arch(checkpoint_dir, out.model_type, out.architectures, st_err)) {
        return set_err(err, cfg_path, "config.json", st_err);
    }
    if (out.model_type != spec.model_type) {
        return set_err(err, cfg_path, "model_type",
                       "checkpoint model_type '" + out.model_type + "' != expected '" + spec.model_type + "'");
    }
    if (!spec.expected_architecture.empty() &&
        std::find(out.architectures.begin(), out.architectures.end(), spec.expected_architecture) ==
            out.architectures.end()) {
        return set_err(err, cfg_path, "architectures",
                       "checkpoint missing expected architecture '" + spec.expected_architecture + "'");
    }

    CkptMeta meta;
    if (!meta.open(checkpoint_dir, st_err)) {
        return set_err(err, cfg_path, "text_config", st_err);
    }
    try {
        if (meta.kv.count("num_hidden_layers")) {
            out.has_config_layers = true;
            out.config_layers = meta.u32("num_hidden_layers");
        }
        if (meta.kv.count("mtp_num_hidden_layers")) {
            out.has_config_mtp_layers = true;
            out.config_mtp_layers = meta.u32("mtp_num_hidden_layers");
        }
        if (meta.kv.count("num_experts")) {
            out.has_config_experts = true;
            out.config_experts = meta.u32("num_experts");
        }
    } catch (const std::exception &e) {
        return set_err(err, cfg_path, "text_config", e.what());
    }

    if (spec.expected_experts != 0 && (!out.has_config_experts || out.config_experts != spec.expected_experts)) {
        return set_err(err, cfg_path, "num_experts",
                       out.has_config_experts
                           ? "config num_experts " + std::to_string(out.config_experts) +
                                 " != expected " + std::to_string(spec.expected_experts)
                           : "config.json missing required num_experts");
    }
    for (const auto &eg : spec.expert_groups) {
        if (eg.group == ExpertGroup::kMain && eg.expected_layers != 0) {
            if (!out.has_config_layers || out.config_layers != eg.expected_layers) {
                return set_err(err, cfg_path, "num_hidden_layers",
                               out.has_config_layers
                                   ? "config num_hidden_layers " + std::to_string(out.config_layers) +
                                         " != expected " + std::to_string(eg.expected_layers)
                                   : "config.json missing required num_hidden_layers");
            }
        } else if (eg.group == ExpertGroup::kMtp && eg.expected_layers != 0) {
            if (!out.has_config_mtp_layers || out.config_mtp_layers != eg.expected_layers) {
                return set_err(err, cfg_path, "mtp_num_hidden_layers",
                               out.has_config_mtp_layers
                                   ? "config mtp_num_hidden_layers " + std::to_string(out.config_mtp_layers) +
                                         " != expected " + std::to_string(eg.expected_layers)
                                   : "config.json missing required mtp_num_hidden_layers");
            }
        }
    }

    const std::string index_path = checkpoint_dir + "/model.safetensors.index.json";
    std::string index_text;
    if (!read_text_file(index_path, index_text, "model.safetensors.index.json", err)) {
        return false;
    }
    std::map<std::string, std::string> weight_map;
    std::string jerr;
    if (!parse_index_weight_map(index_text, weight_map, jerr)) {
        return set_err(err, index_path, "weight_map", jerr);
    }
    std::set<std::string> checked_headers;
    for (const auto &[tensor_name, shard_name] : weight_map) {
        if (!is_safe_basename(shard_name)) {
            return set_err(err, index_path, "weight_map",
                           "unsafe shard filename for " + tensor_name + ": " + shard_name);
        }
        // StDir forms the header end pointer before returning its mapped shards.
        // Guard its unchecked 8 + hlen addition before entering that parser.
        if (checked_headers.insert(shard_name).second) {
            const std::string path = checkpoint_dir + "/" + shard_name;
            uint64_t hlen = 0;
            if (!read_exact_file(path, "header", reinterpret_cast<uint8_t *>(&hlen), sizeof hlen, err)) return false;
            if (hlen > UINT64_MAX - sizeof hlen) {
                return set_err(err, path, "header", "safetensors header length overflows uint64");
            }
        }
    }

    StDir f;
    if (!f.open(checkpoint_dir, st_err)) {
        return set_err(err, index_path, "safetensors", st_err);
    }

    const std::string ckpt_prefix = checkpoint_dir + "/";
    std::map<std::string, size_t> shard_by_name;
    std::map<std::string, std::string> actual_tensor_shard;
    FileIdentities seen_inodes;
    std::vector<uint64_t> data_starts(f.paths.size());
    out.source_shards.reserve(f.paths.size());
    for (size_t i = 0; i < f.paths.size(); i++) {
        if (f.paths[i].size() <= ckpt_prefix.size() ||
            f.paths[i].compare(0, ckpt_prefix.size(), ckpt_prefix) != 0) {
            return set_err(err, index_path, "weight_map",
                           "unexpected shard path outside checkpoint directory: " + f.paths[i]);
        }
        const std::string rel = f.paths[i].substr(ckpt_prefix.size());
        if (!is_safe_basename(rel)) {
            return set_err(err, index_path, "weight_map", "unsafe shard basename: " + rel);
        }
        if (f.size[i] < 8) {
            return set_err(err, f.paths[i], "header", "shard file smaller than 8 bytes");
        }
        uint64_t hlen = 0;
        memcpy(&hlen, f.map[i], 8);
        uint64_t hdr_total = 0;
        if (!checked_add_u64(8ull, hlen, hdr_total) || hdr_total > f.size[i] ||
            (uint64_t)(size_t)hlen != hlen) {
            return set_err(err, f.paths[i], "header", "invalid safetensors header length");
        }
        data_starts[i] = hdr_total;
        struct stat st{};
        if (fstat(f.fd[i], &st) != 0 || !S_ISREG(st.st_mode)) {
            return set_err(err, f.paths[i], "shard", "cannot identify regular shard file");
        }
        if (!seen_inodes.emplace(st.st_dev, st.st_ino).second) {
            return set_err(err, f.paths[i], "shard", "multiple shards resolve to the same file");
        }
        SourceShardInfo si;
        si.name = rel;
        si.path = f.paths[i];
        si.size = f.size[i];
        si.header_crc32c = stblcrc::crc32c(0, f.map[i], hdr_total);
        si.current_sha256 = stblid::content_sha256(checkpoint_dir, si.name);
        if (!shard_by_name.emplace(si.name, i).second) {
            return set_err(err, si.path, "shard", "duplicate shard basename in index: " + si.name);
        }
        std::set<std::string> shard_tensors;
        if (!parse_shard_header_tensor_names(
                reinterpret_cast<const char *>(f.map[i] + 8), (size_t)hlen, shard_tensors, jerr)) {
            return set_err(err, si.path, "header", "invalid safetensors header JSON: " + jerr);
        }
        for (const std::string &tname : shard_tensors) {
            auto [it, inserted] = actual_tensor_shard.emplace(tname, si.name);
            if (!inserted) {
                return set_err(err, index_path, "weight_map",
                               "tensor '" + tname + "' appears in multiple shards ('" + it->second + "' and '" + si.name + "')");
            }
        }
        out.source_shards.push_back(std::move(si));
    }

    for (const auto &[tname, mapped_shard] : weight_map) {
        auto it = actual_tensor_shard.find(tname);
        if (it == actual_tensor_shard.end()) {
            return set_err(err, index_path, "weight_map",
                           "weight_map tensor '" + tname + "' missing from checkpoint shards");
        }
        if (it->second != mapped_shard) {
            return set_err(err, index_path, "weight_map",
                           "weight_map maps '" + tname + "' to '" + mapped_shard +
                               "', but shard '" + it->second + "' holds it");
        }
    }
    for (const auto &[tname, actual_shard] : actual_tensor_shard) {
        if (!weight_map.count(tname)) {
            return set_err(err, index_path, "weight_map",
                           "shard '" + actual_shard + "' contains tensor '" + tname + "' missing from weight_map");
        }
    }

    // Normalize StTensor::dims from innermost-first once.
    for (const auto &[name, t] : f.tensors) {
        SourceTensorInfo info;
        info.name = name;
        info.dtype = t.type;
        info.rank = (uint32_t)t.dims.size();
        info.is_i64 = t.is_i64;
        if (info.rank == 1) info.vector_length = t.dims[0];
        info.shard_index = (uint32_t)t.shard;
        info.shard_name = out.source_shards[t.shard].name;
        info.offset = t.offset;
        info.nbytes = t.nbytes;
        if (t.dims.size() == 2) {
            if (t.dims[1] > (uint64_t)INT32_MAX || t.dims[0] > (uint64_t)INT32_MAX) {
                return set_err(err, out.source_shards[t.shard].path, name, "2-D tensor dimension overflows int32");
            }
            info.rows = (int32_t)t.dims[1];
            info.k = (int32_t)t.dims[0];
        } else if (t.dims.size() == 3) {
            if (t.dims[2] > UINT32_MAX || t.dims[1] > (uint64_t)INT32_MAX || t.dims[0] > (uint64_t)INT32_MAX) {
                return set_err(err, out.source_shards[t.shard].path, name, "3-D tensor dimension overflows bounds");
            }
            info.experts = (uint32_t)t.dims[2];
            info.rows = (int32_t)t.dims[1];
            info.k = (int32_t)t.dims[0];
        }
        out.source_tensors.emplace(name, std::move(info));
    }

    struct ShardSpan {
        uint64_t offset;
        uint64_t end;
        std::string name;
    };
    std::vector<std::vector<ShardSpan>> shard_spans(out.source_shards.size());
    for (const auto &[tname, info] : out.source_tensors) {
        uint64_t end = 0;
        if (info.offset < data_starts[info.shard_index]) {
            return set_err(err, out.source_shards[info.shard_index].path, "data_offsets",
                           "tensor '" + tname + "' starts inside the shard header");
        }
        if (!checked_add_u64(info.offset, info.nbytes, end) ||
            end > out.source_shards[info.shard_index].size) {
            return set_err(err, out.source_shards[info.shard_index].path, "data_offsets",
                           "tensor '" + tname + "' byte range exceeds shard size");
        }
        shard_spans[info.shard_index].push_back(ShardSpan{info.offset, end, tname});
    }
    for (size_t si = 0; si < shard_spans.size(); si++) {
        auto &spans = shard_spans[si];
        std::sort(spans.begin(), spans.end(), [](const ShardSpan &a, const ShardSpan &b) {
            if (a.offset != b.offset) return a.offset < b.offset;
            if (a.end != b.end) return a.end < b.end;
            return a.name < b.name;
        });
        for (size_t j = 1; j < spans.size(); j++) {
            if (spans[j].offset < spans[j - 1].end) {
                return set_err(err, out.source_shards[si].path, "data_offsets",
                               "overlapping data_offsets between '" + spans[j - 1].name +
                                   "' and '" + spans[j].name + "'");
            }
        }
    }

    if (!check_source_revision(out, err)) return false;

    std::set<std::string> in_scope_tensors;
    if (!paths.expert_dir.empty()) {
        if (!open_expert_store_catalog(paths.expert_dir, spec, out, shard_by_name, seen_inodes,
                                        in_scope_tensors, out.expert_store, err)) {
            return false;
        }
        out.has_expert_store = true;
    }
    if (!paths.resident_dir.empty()) {
        if (!open_resident_store_catalog(paths.resident_dir, spec, out, shard_by_name, seen_inodes,
                                        in_scope_tensors, out.resident_store, err)) {
            return false;
        }
        out.has_resident_store = true;
    }

    if (out.has_expert_store && out.has_resident_store) {
        std::map<std::string, std::string> exp_sha_by_shard;
        for (const auto &sh : out.expert_store.shards) {
            if (!sh.manifest_sha256.empty()) exp_sha_by_shard[sh.name] = sh.manifest_sha256;
        }
        for (const auto &sh : out.resident_store.shards) {
            if (sh.manifest_sha256.empty()) continue;
            auto it = exp_sha_by_shard.find(sh.name);
            if (it != exp_sha_by_shard.end() && it->second != sh.manifest_sha256) {
                return set_err(err, out.resident_store.manifest_path, "shard.sha256",
                               "shard " + sh.name + " manifest SHA-256 conflicts between f11.manifest and res.manifest");
            }
        }
    }

    for (const auto &[name, _] : out.source_tensors) {
        if (!in_scope_tensors.count(name)) {
            out.out_of_scope_tensors.push_back(name);
        }
    }
    return true;
}

}  // namespace stbl::metal::weights
