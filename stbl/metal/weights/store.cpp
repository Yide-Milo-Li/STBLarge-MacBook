#include "store.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "core/crc32c.h"
#include "core/f11_format.h"

namespace stbl::metal::weights {

namespace {

constexpr size_t kMaxCollectedFailures = 16;

bool set_err(Error &err, const std::string &file, const std::string &field, const std::string &msg) {
    err.file = file;
    err.field = field;
    err.message = msg;
    return false;
}

std::string hex4(uint16_t v) {
    char buf[16];
    snprintf(buf, sizeof buf, "0x%04x", (unsigned)v);
    return buf;
}

bool find_first_word_mismatch(const uint16_t *expected,
                              const uint16_t *actual,
                              size_t count,
                              int32_t k,
                              uint64_t &word_idx,
                              int32_t &row,
                              int32_t &col) {
    for (size_t i = 0; i < count; i++) {
        if (expected[i] != actual[i]) {
            word_idx = (uint64_t)i;
            row = (int32_t)(i / (size_t)k);
            col = (int32_t)(i % (size_t)k);
            return true;
        }
    }
    return false;
}

void collect_shard_identities(const WeightCatalog &cat, VerifyReport &report) {
    std::map<std::string, ShardIdentity> merged;
    if (cat.has_expert_store) {
        for (const auto &s : cat.expert_store.shards) merged[s.name] = s;
    }
    if (cat.has_resident_store) {
        for (const auto &s : cat.resident_store.shards) {
            auto it = merged.find(s.name);
            if (it == merged.end()) {
                merged[s.name] = s;
            } else if (it->second.evidence == IdentityEvidence::kVerifiedSha256 &&
                       s.evidence != IdentityEvidence::kVerifiedSha256) {
                it->second = s;
            }
        }
    }
    report.shard_identities.clear();
    bool all_verified = !merged.empty();
    for (const auto &[_, s] : merged) {
        if (s.evidence != IdentityEvidence::kVerifiedSha256) all_verified = false;
        report.shard_identities.push_back(s);
    }
    report.all_shards_sha256_verified = all_verified;
}

}  // namespace

WeightStore::~WeightStore() {
    for (OpenFile &f : files_) {
        if (f.fd >= 0) {
            ::close(f.fd);
            f.fd = -1;
        }
    }
}

bool WeightStore::use_uncached_reads(Error &err) {
#if defined(__APPLE__)
    // These reads populate the engine's own buffers. Avoid a second copy
    // in the file cache, including the checkpoint reads used for validation.
    for (const auto &file : files_) {
        if (fcntl(file.fd, F_NOCACHE, 1) != 0 || fcntl(file.fd, F_RDAHEAD, 0) != 0)
            return set_err(err, file.path, "uncached_reads", strerror(errno));
    }
#else
    (void)err;
#endif
    return true;
}

const std::string &WeightStore::file_path(FileId id) const {
    static const std::string kEmpty;
    return id < files_.size() ? files_[id].path : kEmpty;
}

uint64_t WeightStore::file_size(FileId id) const {
    return id < files_.size() ? files_[id].size : 0;
}

bool WeightStore::open_read_only_file(const std::string &path,
                                      uint64_t expected_size,
                                      const std::string &field,
                                      FileId &out_id,
                                      Error &err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return set_err(err, path, field, std::string("cannot open file: ") + strerror(errno));
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        return set_err(err, path, field, std::string("fstat failed: ") + strerror(e));
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        return set_err(err, path, field, "not a regular file");
    }
    if (st.st_size < 0 || (uint64_t)st.st_size != expected_size) {
        ::close(fd);
        return set_err(err, path, field,
                       "file size mismatch (expected " + std::to_string(expected_size) + ", got " +
                           std::to_string(st.st_size) + ")");
    }
    out_id = (FileId)files_.size();
    files_.push_back(OpenFile{fd, (uint64_t)st.st_size, path});
    return true;
}

bool WeightStore::open(const std::string &checkpoint_dir,
                     const StorePaths &paths,
                     const ExpectedSpec &spec,
                     std::unique_ptr<WeightStore> &out,
                     Error &err,
                     CheckpointRevision *revision) {
    out.reset();
    std::unique_ptr<WeightStore> store(new WeightStore());
    const bool opened = open_catalog(checkpoint_dir, paths, spec, store->catalog_, err);
    if (revision) *revision = store->catalog_.revision;
    if (!opened) return false;

    store->shard_file_ids_.resize(store->catalog_.source_shards.size(), kInvalidFileId);
    for (size_t i = 0; i < store->catalog_.source_shards.size(); i++) {
        const auto &sh = store->catalog_.source_shards[i];
        if (!store->open_read_only_file(sh.path, sh.size, "source_shard", store->shard_file_ids_[i], err)) {
            return false;
        }
    }

    if (store->catalog_.has_expert_store) {
        const auto &es = store->catalog_.expert_store;
        store->expert_layer_file_ids_.resize(es.layers.size(), kInvalidFileId);
        for (size_t i = 0; i < es.layers.size(); i++) {
            const auto &ly = es.layers[i];
            if (!store->open_read_only_file(ly.canonical_path, ly.file_size, ly.file_name,
                                            store->expert_layer_file_ids_[i], err)) {
                return false;
            }
        }
        if (!store->open_read_only_file(es.exc_path, es.esc_total, "exc.bin", store->exc_file_id_, err)) {
            return false;
        }
    }

    if (store->catalog_.has_resident_store) {
        const auto &rs = store->catalog_.resident_store;
        if (!store->open_read_only_file(rs.res_bin_path, rs.res_bin_size, "res.bin", store->res_file_id_, err)) {
            return false;
        }
    }

    out = std::move(store);
    return true;
}

bool WeightStore::locate_expert(ExpertGroup group,
                                uint32_t group_layer,
                                uint32_t expert,
                                ExpertDescriptor &out,
                                Error &err) const {
    if (!catalog_.has_expert_store) {
        return set_err(err, "", "expert_store", "expert store was not opened");
    }
    const ExpertStoreCatalog &es = catalog_.expert_store;
    if (expert >= es.experts) {
        return set_err(err, es.manifest_path, "expert",
                       "expert index " + std::to_string(expert) + " out of range (experts=" +
                           std::to_string(es.experts) + ")");
    }
    const ExpertLayerCatalog *found_layer = nullptr;
    size_t found_ordinal = 0;
    for (size_t i = 0; i < es.layers.size(); i++) {
        if (es.layers[i].group == group && es.layers[i].group_layer == group_layer) {
            found_layer = &es.layers[i];
            found_ordinal = i;
            break;
        }
    }
    if (!found_layer) {
        return set_err(err, es.manifest_path, "layer",
                       std::string("expert layer not found: group=") + expert_group_name(group) +
                           " layer=" + std::to_string(group_layer));
    }

    uint64_t slot_off = 0;
    if (!checked_mul_u64((uint64_t)expert, es.expert_bytes, slot_off)) {
        return set_err(err, found_layer->canonical_path, "slot_offset", "slot offset overflow");
    }
    uint64_t slot_end = 0;
    if (!checked_add_u64(slot_off, es.expert_bytes, slot_end) || slot_end > found_layer->file_size) {
        return set_err(err, found_layer->canonical_path, "slot_range", "slot range exceeds layer file size");
    }

    out = ExpertDescriptor{};
    out.group = found_layer->group;
    out.group_layer = found_layer->group_layer;
    out.manifest_layer = found_layer->manifest_layer;
    out.manifest_ordinal = found_layer->manifest_ordinal;
    out.expert = expert;
    out.layer_file_id = expert_layer_file_ids_[found_ordinal];
    out.slot_range = ByteRange{out.layer_file_id, slot_off, es.expert_bytes};

    uint64_t combined_exc_len = 0;
    uint64_t combined_exc_first = 0;
    out.projections.reserve(found_layer->projections.size());
    for (size_t b = 0; b < found_layer->projections.size(); b++) {
        const ExpertProjectionCatalog &pc = found_layer->projections[b];
        const size_t idx_pos = ((found_ordinal * es.experts + expert) * es.blocks) + b;
        const ExpertIndexEntry &ix = es.index_entries[idx_pos];

        uint64_t packed_off = 0;
        if (!checked_add_u64(slot_off, pc.slot_offset, packed_off)) {
            return set_err(err, found_layer->canonical_path, "packed_offset", "packed offset overflow");
        }
        uint64_t src_off = 0;
        uint64_t src_rel = 0;
        if (!checked_mul_u64((uint64_t)expert, pc.raw_bf16_bytes, src_rel) ||
            !checked_add_u64(pc.source_tensor_offset, src_rel, src_off)) {
            return set_err(err, pc.shard_name, "source_offset", "source tensor slice offset overflow");
        }

        if (b == 0) combined_exc_first = ix.first;
        if (!checked_add_u64(combined_exc_len, ix.esc, combined_exc_len)) {
            return set_err(err, es.exc_path, "exception_length", "combined exception length overflow");
        }

        ExpertProjectionDescriptor pd;
        pd.projection_index = pc.projection_index;
        pd.tensor_name = pc.tensor_name;
        pd.rows = pc.rows;
        pd.k = pc.k;
        pd.relative_offset = pc.slot_offset;
        pd.packed_bytes = pc.packed_bytes;
        pd.raw_bf16_bytes = pc.raw_bf16_bytes;
        pd.packed_range = ByteRange{out.layer_file_id, packed_off, pc.packed_bytes};
        pd.exception_range = ByteRange{exc_file_id_, ix.first, ix.esc};
        pd.source_range = ByteRange{shard_file_ids_[pc.source_shard_index], src_off, pc.raw_bf16_bytes};
        pd.crc_block = ix.crc_block;
        pd.crc_orig = ix.crc_orig;
        out.projections.push_back(std::move(pd));
    }
    out.combined_exception_range = ByteRange{exc_file_id_, combined_exc_first, combined_exc_len};
    return true;
}

bool WeightStore::locate_resident(const std::string &name,
                                  ResidentDescriptor &out,
                                  Error &err) const {
    if (!catalog_.has_resident_store) {
        return set_err(err, "", "resident_store", "resident store was not opened");
    }
    const ResidentStoreCatalog &rs = catalog_.resident_store;
    auto it = rs.by_name.find(name);
    if (it == rs.by_name.end()) {
        return set_err(err, rs.manifest_path, "tensor_name", "resident tensor not found: " + name);
    }
    const ResidentEntryCatalog &e = rs.entries[it->second];
    out = ResidentDescriptor{};
    out.tensor_name = e.tensor_name;
    out.storage = e.storage;
    out.layout = e.layout;
    out.rows = e.rows;
    out.k = e.k;
    out.raw_bf16_bytes = e.raw_bf16_bytes;
    if (e.storage == ResidentStorageKind::kF11Packed) {
        out.packed_range = ByteRange{res_file_id_, e.packed_offset, e.packed_bytes};
    } else {
        out.packed_range = ByteRange{};
    }
    out.exception_count = e.esc_n;
    out.crc_block = e.crc_block;
    out.source_range = ByteRange{shard_file_ids_[e.source_shard_index], e.source_offset, e.raw_bf16_bytes};
    return true;
}

bool WeightStore::locate_source(const std::string &name,
                                SourceTensorDescriptor &out,
                                Error &err) const {
    auto it = catalog_.source_tensors.find(name);
    if (it == catalog_.source_tensors.end()) {
        return set_err(err, catalog_.checkpoint_dir, "source_tensor", "source tensor not found: " + name);
    }
    const SourceTensorInfo &info = it->second;
    if (info.shard_index >= shard_file_ids_.size()) {
        return set_err(err, catalog_.checkpoint_dir, "source_shard",
                       "source shard index out of range for " + name);
    }
    const FileId fid = shard_file_ids_[info.shard_index];
    if (fid >= files_.size()) {
        return set_err(err, catalog_.checkpoint_dir, "source_shard",
                       "invalid source file handle for " + name);
    }
    uint64_t end = 0;
    if (!checked_add_u64(info.offset, info.nbytes, end) || end > files_[fid].size) {
        return set_err(err, files_[fid].path, "source_range",
                       "source tensor range exceeds shard size for " + name);
    }
    out = SourceTensorDescriptor{};
    out.tensor_name = info.name;
    out.dtype = info.dtype;
    out.rank = info.rank;
    out.experts = info.experts;
    out.rows = info.rows;
    out.k = info.k;
    out.shard_name = info.shard_name;
    out.source_range = ByteRange{fid, info.offset, info.nbytes};
    return true;
}

bool WeightStore::read_into(const ByteRange &range,
                            uint8_t *dst,
                            size_t dst_size,
                            Error &err) const {
    if (range.file_id >= files_.size()) {
        return set_err(err, "", "file_id", "invalid file handle id");
    }
    const OpenFile &f = files_[range.file_id];
    uint64_t end = 0;
    if (!checked_add_u64(range.offset, range.length, end) || end > f.size) {
        return set_err(err, f.path, "range",
                       "read range [" + std::to_string(range.offset) + ", +" + std::to_string(range.length) +
                           ") exceeds file size " + std::to_string(f.size));
    }
    if (range.length > (uint64_t)dst_size) {
        return set_err(err, f.path, "destination",
                       "destination buffer too small (" + std::to_string(dst_size) + " < " +
                           std::to_string(range.length) + ")");
    }
    if (range.length == 0) return true;
    if (!dst) {
        return set_err(err, f.path, "destination", "null destination buffer for non-zero read");
    }

    uint64_t done = 0;
    while (done < range.length) {
        const size_t want = (size_t)std::min<uint64_t>(range.length - done, (uint64_t)1 << 30);
        const ssize_t r = ::pread(f.fd, dst + done, want, (off_t)(range.offset + done));
        if (r > 0) {
            done += (uint64_t)r;
            continue;
        }
        if (r < 0 && errno == EINTR) continue;
        return set_err(err, f.path, "pread",
                       r == 0 ? "unexpected EOF during bounded read" : std::string("pread failed: ") + strerror(errno));
    }
    return true;
}

bool WeightStore::validate_k_codes(const uint8_t *blk,
                                   size_t blk_size,
                                   int rows,
                                   int k,
                                   uint64_t esc_first,
                                   uint64_t esc_n,
                                   Error &err) {
    if (!f11::shape_k(rows, k)) {
        return set_err(err, "", "shape", "invalid F11 K shape");
    }
    const uint64_t need_min = f11::dense_bytes_k(rows, k) + (uint64_t)rows * f11::kRecK;
    if (!blk || blk_size < need_min) {
        return set_err(err, "", "packed_size", "packed K buffer smaller than dense + row records");
    }
    if (!f11::records_ok_k(blk, rows, k, esc_first, esc_n)) {
        return set_err(err, "", "records_k", "malformed K row records or exception count mismatch");
    }
    const uint64_t rowb = f11::row_bytes_k(k);
    const uint8_t *rec = blk + f11::dense_bytes_k(rows, k);
    for (int r = 0; r < rows; r++) {
        f11::RecK R;
        memcpy(&R, rec + (uint64_t)r * f11::kRecK, f11::kRecK);
        const uint8_t *row = blk + (uint64_t)r * rowb;
        uint32_t obs[8] = {0};
        for (int c = 0; c < k; c++) {
            uint64_t ra = 0, ca = 0;
            int bit = 0;
            f11::place_k(c, k, ra, ca, bit);
            if (f11::get3(row + ca, bit) == 7u) {
                obs[(c % 32) / 4]++;
            }
        }
        uint32_t sum_0_6 = 0;
        for (int j = 0; j < 7; j++) {
            if (obs[j] != R.cnt[j]) {
                return set_err(err, "", "codes_k",
                               "row " + std::to_string(r) + " thread " + std::to_string(j) +
                                   " exception code count " + std::to_string(obs[j]) +
                                   " != record " + std::to_string(R.cnt[j]));
            }
            sum_0_6 += R.cnt[j];
        }
        const uint32_t want_t7 = (uint32_t)R.n - sum_0_6;
        if (obs[7] != want_t7) {
            return set_err(err, "", "codes_k",
                           "row " + std::to_string(r) + " thread 7 exception code count " +
                               std::to_string(obs[7]) + " != record " + std::to_string(want_t7));
        }
    }
    return true;
}

bool WeightStore::validate_w_codes(const uint8_t *blk,
                                   size_t blk_size,
                                   int rows,
                                   int k,
                                   uint64_t esc_n,
                                   Error &err) {
    if (!f11::shape_w(rows, k)) {
        return set_err(err, "", "shape", "invalid F11 W shape");
    }
    const uint64_t need_min = f11::dense_bytes_w(rows, k) + (uint64_t)rows * f11::kRecW;
    if (!blk || blk_size < need_min) {
        return set_err(err, "", "packed_size", "packed W buffer smaller than dense + row records");
    }
    if (!f11::records_ok_w(blk, rows, k, esc_n)) {
        return set_err(err, "", "records_w", "malformed W row records or exception count mismatch");
    }
    const int ns = k / f11::kSegVals;
    const uint8_t *rec = blk + f11::dense_bytes_w(rows, k);
    for (int r = 0; r < rows; r++) {
        f11::RecW R;
        memcpy(&R, rec + (uint64_t)r * f11::kRecW, f11::kRecW);
        uint32_t obs[32] = {0};
        for (int s = 0; s < ns; s++) {
            for (int lane = 0; lane < 32; lane++) {
                for (int t = 0; t < 16; t++) {
                    uint64_t ra = 0, st = 0;
                    int bit = 0;
                    f11::place_w(r, s, lane, t, k, ra, st, bit);
                    if (f11::get3w(blk + st, lane, bit) == 7u) {
                        obs[lane]++;
                    }
                }
            }
        }
        for (int lane = 0; lane < 32; lane++) {
            if (obs[lane] != R.cnt[lane]) {
                return set_err(err, "", "codes_w",
                               "row " + std::to_string(r) + " lane " + std::to_string(lane) +
                                   " exception code count " + std::to_string(obs[lane]) +
                                   " != record " + std::to_string(R.cnt[lane]));
            }
        }
    }
    return true;
}

bool WeightStore::validate_zero_slack(const uint8_t *blk,
                                      size_t blk_size,
                                      int rows,
                                      int k,
                                      uint64_t esc_n,
                                      Error &err) {
    if (!f11::shape_ok(rows, k)) {
        return set_err(err, "", "shape", "invalid F11 resident shape");
    }
    uint64_t slack_off = 0, slack_end = 0;
    if (esc_n > UINT32_MAX ||
        !checked_add_u64(f11::dense_bytes(rows, k), (uint64_t)rows * f11::rec_bytes(k), slack_off) ||
        !checked_add_u64(slack_off, esc_n, slack_off) ||
        !checked_add_u64(slack_off, f11::kSlack, slack_end) || !blk || blk_size < slack_end) {
        return set_err(err, "", "slack", "resident block smaller than dense + records + exceptions + slack");
    }
    for (uint64_t i = 0; i < f11::kSlack; i++) {
        if (blk[slack_off + i] != 0) {
            return set_err(err, "", "slack",
                           "non-zero slack byte at offset " + std::to_string(slack_off + i));
        }
    }
    return true;
}

bool WeightStore::decode_expert_projection_into(const ExpertProjectionDescriptor &proj,
                                                const uint8_t *packed,
                                                size_t packed_size,
                                                const uint8_t *exceptions,
                                                size_t exceptions_size,
                                                uint16_t *out,
                                                size_t out_words,
                                                bool verify_crc,
                                                Error &err) {
    if (!f11::shape_k(proj.rows, proj.k)) {
        return set_err(err, proj.tensor_name, "shape", "unsupported expert K shape");
    }
    uint64_t total_words = 0;
    uint64_t expected_raw = 0;
    if (!checked_mul_u64((uint64_t)proj.rows, (uint64_t)proj.k, total_words) ||
        !checked_mul_u64(total_words, 2ull, expected_raw) ||
        out == nullptr || (uint64_t)out_words < total_words) {
        return set_err(err, proj.tensor_name, "output", "output buffer null or smaller than rows * k BF16 words");
    }
    if (proj.raw_bf16_bytes != expected_raw) {
        return set_err(err, proj.tensor_name, "raw_bf16_bytes",
                       "raw_bf16_bytes does not match rows * k * 2");
    }
    if (proj.packed_bytes != f11::expert_block_bytes(proj.rows, proj.k)) {
        return set_err(err, proj.tensor_name, "packed_bytes",
                       "packed_bytes does not match expected F11 expert block size");
    }
    if (!packed || packed_size < proj.packed_bytes) {
        return set_err(err, proj.tensor_name, "packed", "packed buffer null or smaller than packed_bytes");
    }
    const uint64_t esc_n = proj.exception_range.length;
    const uint64_t esc_first = proj.exception_range.offset;
    if ((uint64_t)exceptions_size < esc_n || (esc_n > 0 && exceptions == nullptr)) {
        return set_err(err, proj.tensor_name, "exceptions", "exception buffer null or smaller than exception count");
    }
    if (verify_crc) {
        const uint32_t got_crc = stblcrc::crc32c(0, packed, proj.packed_bytes);
        if (got_crc != proj.crc_block) {
            return set_err(err, proj.tensor_name, "crc_block",
                           "packed block CRC32C mismatch (got " + std::to_string(got_crc) +
                               ", expected " + std::to_string(proj.crc_block) + ")");
        }
    }
    if (!validate_k_codes(packed, packed_size, proj.rows, proj.k, esc_first, esc_n, err)) {
        err.file = proj.tensor_name;
        return false;
    }
    uint8_t dummy_esc = 0;
    const uint8_t *esc_ptr = esc_n > 0 ? exceptions : &dummy_esc;
    if (!f11::decode_k(packed, proj.rows, proj.k, esc_ptr, esc_first, esc_n, out)) {
        return set_err(err, proj.tensor_name, "decode_k", "f11::decode_k rejected block");
    }
    if (verify_crc) {
        const uint32_t got_orig = stblcrc::crc32c(0, out, expected_raw);
        if (got_orig != proj.crc_orig) {
            return set_err(err, proj.tensor_name, "crc_orig",
                           "decoded BF16 CRC32C mismatch (got " + std::to_string(got_orig) +
                               ", expected " + std::to_string(proj.crc_orig) + ")");
        }
    }
    return true;
}

bool WeightStore::decode_resident_into(const ResidentDescriptor &desc,
                                       const uint8_t *packed_or_raw,
                                       size_t in_size,
                                       uint16_t *out,
                                       size_t out_words,
                                       bool verify_crc,
                                       Error &err) {
    if (desc.rows <= 0 || desc.k <= 0) {
        return set_err(err, desc.tensor_name, "shape", "resident tensor dimensions must be positive");
    }
    uint64_t total_words = 0;
    uint64_t expected_raw = 0;
    if (!checked_mul_u64((uint64_t)desc.rows, (uint64_t)desc.k, total_words) ||
        !checked_mul_u64(total_words, 2ull, expected_raw) ||
        out == nullptr || (uint64_t)out_words < total_words) {
        return set_err(err, desc.tensor_name, "output", "output buffer null or smaller than rows * k BF16 words");
    }
    if (desc.raw_bf16_bytes != expected_raw) {
        return set_err(err, desc.tensor_name, "raw_bf16_bytes",
                       "raw_bf16_bytes does not match rows * k * 2");
    }
    if (desc.storage == ResidentStorageKind::kSkippedBf16) {
        if (!packed_or_raw || (uint64_t)in_size < expected_raw) {
            return set_err(err, desc.tensor_name, "raw_bf16", "source BF16 buffer null or undersized");
        }
        memcpy(out, packed_or_raw, (size_t)expected_raw);
        return true;
    }

    if (!f11::shape_ok(desc.rows, desc.k)) {
        return set_err(err, desc.tensor_name, "shape", "unsupported resident F11 shape");
    }
    if (desc.exception_count > UINT32_MAX) {
        return set_err(err, desc.tensor_name, "exception_count", "resident exception count exceeds uint32");
    }
    const uint64_t need_bytes = f11::block_bytes(desc.rows, desc.k, desc.exception_count);
    if (!packed_or_raw || (uint64_t)in_size < need_bytes || need_bytes != desc.packed_range.length) {
        return set_err(err, desc.tensor_name, "packed", "resident block buffer null or undersized");
    }
    if (verify_crc) {
        const uint32_t got_crc = stblcrc::crc32c(0, packed_or_raw, desc.packed_range.length);
        if (got_crc != desc.crc_block) {
            return set_err(err, desc.tensor_name, "crc_block",
                           "resident block CRC32C mismatch");
        }
    }
    if (!validate_zero_slack(packed_or_raw, in_size, desc.rows, desc.k, desc.exception_count, err)) {
        err.file = desc.tensor_name;
        return false;
    }
    const bool codes_ok = f11::is_w(desc.k)
                              ? validate_w_codes(packed_or_raw, in_size, desc.rows, desc.k, desc.exception_count, err)
                              : validate_k_codes(packed_or_raw, in_size, desc.rows, desc.k, 0, desc.exception_count, err);
    if (!codes_ok) {
        err.file = desc.tensor_name;
        return false;
    }
    if (!f11::decode_block(packed_or_raw, desc.rows, desc.k, desc.exception_count, out)) {
        return set_err(err, desc.tensor_name, "decode_block", "f11::decode_block rejected block");
    }
    return true;
}

bool WeightStore::verify(VerifyMode mode, uint64_t seed, VerifyReport &report) const {
    report = VerifyReport{};
    report.mode = mode;
    report.seed = seed;
    collect_shard_identities(catalog_, report);
    report.out_of_scope_tensors = catalog_.out_of_scope_tensors;

    if (!catalog_.has_expert_store && !catalog_.has_resident_store) {
        FailureDetail f;
        f.kind = "no_stores";
        f.store = "store";
        f.message = "neither expert nor resident store is open";
        report.failures.push_back(std::move(f));
        report.passed = false;
        return false;
    }

    if (catalog_.has_expert_store) {
        const auto &es = catalog_.expert_store;
        report.total_expert_layers = es.layers.size();
        report.total_expert_slots = (uint64_t)es.layers.size() * es.experts;
        report.total_expert_blocks = report.total_expert_slots * es.blocks;
    }
    if (catalog_.has_resident_store) {
        for (const auto &e : catalog_.resident_store.entries) {
            if (e.storage == ResidentStorageKind::kF11Packed) {
                report.total_resident_mats++;
            } else {
                report.total_resident_skips++;
            }
        }
    }

    if (mode == VerifyMode::kMetadata) {
        report.passed = true;
        return true;
    }

    // Allocate reusable scratch proportional only to the single largest block.
    uint64_t max_packed = 0;
    uint64_t max_exc = 0;
    uint64_t max_raw = 0;
    if (catalog_.has_expert_store) {
        const auto &es = catalog_.expert_store;
        for (const auto &ly : es.layers) {
            for (const auto &pc : ly.projections) {
                max_packed = std::max(max_packed, pc.packed_bytes);
                max_raw = std::max(max_raw, pc.raw_bf16_bytes);
            }
        }
        for (const auto &ix : es.index_entries) {
            max_exc = std::max<uint64_t>(max_exc, ix.esc);
        }
    }
    if (catalog_.has_resident_store) {
        for (const auto &e : catalog_.resident_store.entries) {
            max_raw = std::max(max_raw, e.raw_bf16_bytes);
            if (e.storage == ResidentStorageKind::kF11Packed) {
                max_packed = std::max(max_packed, e.packed_bytes);
            }
        }
    }

    std::vector<uint8_t> packed_buf((size_t)max_packed);
    std::vector<uint8_t> exc_buf((size_t)std::max<uint64_t>(max_exc, 1));
    std::vector<uint8_t> src_buf((size_t)max_raw);
    std::vector<uint16_t> dec_buf((size_t)(max_raw / 2));
    std::vector<uint16_t> expected_buf((size_t)(max_raw / 2));
    report.peak_scratch_bytes =
        packed_buf.capacity() + exc_buf.capacity() + src_buf.capacity() +
        (dec_buf.capacity() + expected_buf.capacity()) * sizeof(uint16_t);

    auto push_failure = [&](FailureDetail f) {
        if (report.failures.size() < kMaxCollectedFailures) {
            report.failures.push_back(std::move(f));
        }
    };

    auto verify_expert_block = [&](const ExpertLayerCatalog &ly, uint32_t expert, uint32_t block) {
        ExpertDescriptor ed;
        Error err;
        if (!locate_expert(ly.group, ly.group_layer, expert, ed, err)) {
            FailureDetail f;
            f.kind = "locate_error";
            f.store = "expert";
            f.group = ly.group;
            f.group_layer = ly.group_layer;
            f.manifest_layer = ly.manifest_layer;
            f.expert = expert;
            f.projection = block;
            f.message = err.format();
            push_failure(std::move(f));
            return;
        }
        const ExpertProjectionDescriptor &pd = ed.projections[block];
        if (!read_into(pd.packed_range, packed_buf.data(), packed_buf.size(), err)) {
            FailureDetail f;
            f.kind = "read_error";
            f.store = "expert";
            f.group = ed.group;
            f.group_layer = ed.group_layer;
            f.manifest_layer = ed.manifest_layer;
            f.expert = expert;
            f.projection = block;
            f.tensor_name = pd.tensor_name;
            f.byte_offset = pd.packed_range.offset;
            f.message = err.format();
            push_failure(std::move(f));
            return;
        }
        report.expert_packed_bytes_read += pd.packed_bytes;

        if (!read_into(pd.exception_range, exc_buf.data(), exc_buf.size(), err)) {
            FailureDetail f;
            f.kind = "read_error";
            f.store = "expert";
            f.group = ed.group;
            f.group_layer = ed.group_layer;
            f.manifest_layer = ed.manifest_layer;
            f.expert = expert;
            f.projection = block;
            f.tensor_name = pd.tensor_name;
            f.byte_offset = pd.exception_range.offset;
            f.message = err.format();
            push_failure(std::move(f));
            return;
        }
        report.expert_exc_bytes_read += pd.exception_range.length;

        if (!read_into(pd.source_range, src_buf.data(), src_buf.size(), err)) {
            FailureDetail f;
            f.kind = "read_error";
            f.store = "expert";
            f.group = ed.group;
            f.group_layer = ed.group_layer;
            f.manifest_layer = ed.manifest_layer;
            f.expert = expert;
            f.projection = block;
            f.tensor_name = pd.tensor_name;
            f.byte_offset = pd.source_range.offset;
            f.message = err.format();
            push_failure(std::move(f));
            return;
        }

        const uint32_t got_blk_crc = stblcrc::crc32c(0, packed_buf.data(), pd.packed_bytes);
        if (got_blk_crc != pd.crc_block) {
            FailureDetail f;
            f.kind = "crc_block_mismatch";
            f.store = "expert";
            f.group = ed.group;
            f.group_layer = ed.group_layer;
            f.manifest_layer = ed.manifest_layer;
            f.expert = expert;
            f.projection = block;
            f.tensor_name = pd.tensor_name;
            f.byte_offset = pd.packed_range.offset;
            f.message = std::string("expert ") + expert_group_name(ed.group) + " layer " +
                        std::to_string(ed.group_layer) + " expert " + std::to_string(expert) +
                        " proj " + std::to_string(block) + " (" + pd.tensor_name + ") at packed offset " +
                        std::to_string(pd.packed_range.offset) + ": packed CRC32C mismatch";
            push_failure(std::move(f));
            return;
        }

        if (!decode_expert_projection_into(pd, packed_buf.data(), (size_t)pd.packed_bytes,
                                           exc_buf.data(), (size_t)pd.exception_range.length,
                                           dec_buf.data(), dec_buf.size(), /*verify_crc=*/false, err)) {
            FailureDetail f;
            f.kind = "invalid_records";
            f.store = "expert";
            f.group = ed.group;
            f.group_layer = ed.group_layer;
            f.manifest_layer = ed.manifest_layer;
            f.expert = expert;
            f.projection = block;
            f.tensor_name = pd.tensor_name;
            f.byte_offset = pd.packed_range.offset;
            f.message = std::string("expert ") + expert_group_name(ed.group) + " layer " +
                        std::to_string(ed.group_layer) + " expert " + std::to_string(expert) +
                        " proj " + std::to_string(block) + " (" + pd.tensor_name + ") at packed offset " +
                        std::to_string(pd.packed_range.offset) + ": " + err.format();
            push_failure(std::move(f));
            return;
        }

        const size_t n_words = (size_t)pd.rows * (size_t)pd.k;
        memcpy(expected_buf.data(), src_buf.data(), (size_t)pd.raw_bf16_bytes);
        report.expert_blocks_compared++;
        report.expert_raw_bytes_compared += pd.raw_bf16_bytes;

        uint64_t word_idx = 0;
        int32_t row = 0, col = 0;
        if (find_first_word_mismatch(expected_buf.data(), dec_buf.data(), n_words, pd.k, word_idx, row, col)) {
            FailureDetail f;
            f.kind = "word_mismatch";
            f.store = "expert";
            f.group = ed.group;
            f.group_layer = ed.group_layer;
            f.manifest_layer = ed.manifest_layer;
            f.expert = expert;
            f.projection = block;
            f.tensor_name = pd.tensor_name;
            f.byte_offset = pd.source_range.offset + word_idx * 2ull;
            f.first_word_index = word_idx;
            f.row = row;
            f.col = col;
            f.expected_word = expected_buf[word_idx];
            f.actual_word = dec_buf[word_idx];
            f.has_word_diff = true;
            f.message = std::string("BF16 word mismatch: group=") + expert_group_name(ed.group) +
                        " layer=" + std::to_string(ed.group_layer) + " (manifest L" +
                        std::to_string(ed.manifest_layer) + ") expert=" + std::to_string(expert) +
                        " projection=" + std::to_string(block) + " (" + pd.tensor_name +
                        ") at byte_offset=" + std::to_string(f.byte_offset) +
                        " (slice_byte=" + std::to_string(word_idx * 2ull) + ", row=" + std::to_string(row) +
                        ", col=" + std::to_string(col) + "): expected=" + hex4(f.expected_word) +
                        " actual=" + hex4(f.actual_word);
            push_failure(std::move(f));
            return;
        }

        const uint32_t got_orig_crc = stblcrc::crc32c(0, src_buf.data(), pd.raw_bf16_bytes);
        if (got_orig_crc != pd.crc_orig) {
            FailureDetail f;
            f.kind = "crc_orig_mismatch";
            f.store = "expert";
            f.group = ed.group;
            f.group_layer = ed.group_layer;
            f.manifest_layer = ed.manifest_layer;
            f.expert = expert;
            f.projection = block;
            f.tensor_name = pd.tensor_name;
            f.byte_offset = pd.source_range.offset;
            f.message = std::string("expert ") + expert_group_name(ed.group) + " layer " +
                        std::to_string(ed.group_layer) + " expert " + std::to_string(expert) +
                        " proj " + std::to_string(block) + " (" + pd.tensor_name +
                        "): index.bin crc_orig mismatch";
            push_failure(std::move(f));
            return;
        }
    };

    auto verify_resident_entry = [&](const ResidentEntryCatalog &entry) {
        ResidentDescriptor rd;
        Error err;
        if (!locate_resident(entry.tensor_name, rd, err)) {
            FailureDetail f;
            f.kind = "locate_error";
            f.store = "resident";
            f.tensor_name = entry.tensor_name;
            f.message = err.format();
            push_failure(std::move(f));
            return;
        }

        if (!read_into(rd.source_range, src_buf.data(), src_buf.size(), err)) {
            FailureDetail f;
            f.kind = "read_error";
            f.store = "resident";
            f.tensor_name = rd.tensor_name;
            f.byte_offset = rd.source_range.offset;
            f.message = err.format();
            push_failure(std::move(f));
            return;
        }

        if (rd.storage == ResidentStorageKind::kSkippedBf16) {
            if (!decode_resident_into(rd, src_buf.data(), (size_t)rd.raw_bf16_bytes,
                                      dec_buf.data(), dec_buf.size(), /*verify_crc=*/false, err) ||
                memcmp(dec_buf.data(), src_buf.data(), (size_t)rd.raw_bf16_bytes) != 0) {
                FailureDetail f;
                f.kind = "skip_verify_error";
                f.store = "resident";
                f.tensor_name = rd.tensor_name;
                f.byte_offset = rd.source_range.offset;
                f.message = "explicit skip verification failed for " + rd.tensor_name + ": " + err.format();
                push_failure(std::move(f));
                return;
            }
            report.resident_skips_verified++;
            return;
        }

        if (!read_into(rd.packed_range, packed_buf.data(), packed_buf.size(), err)) {
            FailureDetail f;
            f.kind = "read_error";
            f.store = "resident";
            f.tensor_name = rd.tensor_name;
            f.byte_offset = rd.packed_range.offset;
            f.message = err.format();
            push_failure(std::move(f));
            return;
        }
        report.resident_packed_bytes_read += rd.packed_range.length;

        const uint32_t got_crc = stblcrc::crc32c(0, packed_buf.data(), rd.packed_range.length);
        if (got_crc != rd.crc_block) {
            FailureDetail f;
            f.kind = "crc_block_mismatch";
            f.store = "resident";
            f.tensor_name = rd.tensor_name;
            f.byte_offset = rd.packed_range.offset;
            f.message = "resident " + rd.tensor_name + " at res.bin offset " +
                        std::to_string(rd.packed_range.offset) + ": block CRC32C mismatch";
            push_failure(std::move(f));
            return;
        }

        if (!decode_resident_into(rd, packed_buf.data(), (size_t)rd.packed_range.length,
                                  dec_buf.data(), dec_buf.size(), /*verify_crc=*/false, err)) {
            FailureDetail f;
            f.kind = "invalid_records";
            f.store = "resident";
            f.tensor_name = rd.tensor_name;
            f.byte_offset = rd.packed_range.offset;
            f.message = "resident " + rd.tensor_name + " at res.bin offset " +
                        std::to_string(rd.packed_range.offset) + ": " + err.format();
            push_failure(std::move(f));
            return;
        }

        const size_t n_words = (size_t)rd.rows * (size_t)rd.k;
        memcpy(expected_buf.data(), src_buf.data(), (size_t)rd.raw_bf16_bytes);
        report.resident_mats_compared++;
        report.resident_raw_bytes_compared += rd.raw_bf16_bytes;

        uint64_t word_idx = 0;
        int32_t row = 0, col = 0;
        if (find_first_word_mismatch(expected_buf.data(), dec_buf.data(), n_words, rd.k, word_idx, row, col)) {
            FailureDetail f;
            f.kind = "word_mismatch";
            f.store = "resident";
            f.tensor_name = rd.tensor_name;
            f.byte_offset = rd.source_range.offset + word_idx * 2ull;
            f.first_word_index = word_idx;
            f.row = row;
            f.col = col;
            f.expected_word = expected_buf[word_idx];
            f.actual_word = dec_buf[word_idx];
            f.has_word_diff = true;
            f.message = "BF16 word mismatch: resident=" + rd.tensor_name +
                        " at byte_offset=" + std::to_string(f.byte_offset) +
                        " (slice_byte=" + std::to_string(word_idx * 2ull) + ", row=" + std::to_string(row) +
                        ", col=" + std::to_string(col) + "): expected=" + hex4(f.expected_word) +
                        " actual=" + hex4(f.actual_word);
            push_failure(std::move(f));
            return;
        }
    };

    if (mode == VerifyMode::kSample) {
        std::mt19937_64 rng(seed);
        if (catalog_.has_expert_store) {
            const auto &es = catalog_.expert_store;
            for (const auto &ly : es.layers) {
                const uint32_t e = (uint32_t)(rng() % es.experts);
                for (uint32_t b = 0; b < es.blocks; b++) {
                    report.sampled_items.push_back(
                        std::string("expert:") + expert_group_name(ly.group) + "/" +
                        std::to_string(ly.group_layer) + "/L" + std::to_string(ly.manifest_layer) +
                        "/e" + std::to_string(e) + "/p" + std::to_string(b));
                    verify_expert_block(ly, e, b);
                    if (report.failures.size() >= kMaxCollectedFailures) break;
                }
                if (report.failures.size() >= kMaxCollectedFailures) break;
            }
        }
        if (catalog_.has_resident_store && report.failures.size() < kMaxCollectedFailures) {
            const auto &rs = catalog_.resident_store;
            std::map<std::string, std::vector<size_t>> mats_by_shard;
            std::map<ResidentLayout, std::vector<size_t>> mats_by_layout;
            std::vector<size_t> skip_indices;
            for (size_t i = 0; i < rs.entries.size(); i++) {
                const auto &e = rs.entries[i];
                if (e.storage == ResidentStorageKind::kSkippedBf16) {
                    skip_indices.push_back(i);
                } else {
                    mats_by_shard[e.shard_name].push_back(i);
                    mats_by_layout[e.layout].push_back(i);
                }
            }
            std::set<size_t> chosen;
            std::vector<size_t> ordered;
            auto add_pick = [&](size_t idx) {
                if (chosen.insert(idx).second) ordered.push_back(idx);
            };
            for (const auto &[_, idxs] : mats_by_shard) {
                add_pick(idxs[rng() % idxs.size()]);
            }
            for (const auto &[layout, idxs] : mats_by_layout) {
                bool covered = false;
                for (size_t idx : ordered) {
                    if (rs.entries[idx].layout == layout) {
                        covered = true;
                        break;
                    }
                }
                if (!covered && !idxs.empty()) {
                    add_pick(idxs[rng() % idxs.size()]);
                }
            }
            if (!skip_indices.empty()) {
                add_pick(skip_indices[rng() % skip_indices.size()]);
            }
            for (size_t idx : ordered) {
                const auto &e = rs.entries[idx];
                const char *tag = e.storage == ResidentStorageKind::kSkippedBf16 ? "resident_skip:" : "resident_mat:";
                report.sampled_items.push_back(tag + e.tensor_name + "[" + resident_layout_name(e.layout) + "]");
                verify_resident_entry(e);
                if (report.failures.size() >= kMaxCollectedFailures) break;
            }
        }
        report.passed = report.failures.empty();
        return report.passed;
    }

    // Full verification: every converted expert block and every resident entry.
    if (catalog_.has_expert_store) {
        const auto &es = catalog_.expert_store;
        for (const auto &ly : es.layers) {
            for (uint32_t e = 0; e < es.experts; e++) {
                for (uint32_t b = 0; b < es.blocks; b++) {
                    verify_expert_block(ly, e, b);
                    if (report.failures.size() >= kMaxCollectedFailures) break;
                }
                if (report.failures.size() >= kMaxCollectedFailures) break;
            }
            if (report.failures.size() >= kMaxCollectedFailures) break;
        }
    }
    if (catalog_.has_resident_store && report.failures.size() < kMaxCollectedFailures) {
        for (const auto &e : catalog_.resident_store.entries) {
            verify_resident_entry(e);
            if (report.failures.size() >= kMaxCollectedFailures) break;
        }
    }

    if (report.failures.empty()) {
        if (report.expert_blocks_compared != report.total_expert_blocks ||
            report.resident_mats_compared != report.total_resident_mats ||
            report.resident_skips_verified != report.total_resident_skips) {
            FailureDetail f;
            f.kind = "coverage_mismatch";
            f.message = "full scan comparison counts did not match catalog totals";
            report.failures.push_back(std::move(f));
        }
    }
    report.passed = report.failures.empty();
    return report.passed;
}

}  // namespace stbl::metal::weights
