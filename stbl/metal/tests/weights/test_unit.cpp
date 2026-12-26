#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "catalog.h"
#include "core/crc32c.h"
#include "core/f11_format.h"
#include "safetensors.h"
#include "store.h"

namespace {

using namespace stbl::metal::weights;

int g_failures = 0;

void fail(const char *test_name, const std::string &msg) {
    fprintf(stderr, "FAIL [%s]: %s\n", test_name, msg.c_str());
    g_failures++;
}

#define CHECK(cond, name, msg)            \
    do {                                  \
        if (!(cond)) fail((name), (msg)); \
    } while (0)

int count_open_fds() {
    DIR *d = opendir("/dev/fd");
    if (!d) return -1;
    int count = 0;
    while (readdir(d) != nullptr) count++;
    closedir(d);
    return count;
}

std::string hex8(uint32_t v) {
    char buf[16];
    snprintf(buf, sizeof buf, "%08x", v);
    return buf;
}

uint16_t make_bf16(uint32_t sign, uint32_t exp, uint32_t mant) {
    return (uint16_t)(((sign & 1u) << 15) | ((exp & 0xffu) << 7) | (mant & 0x7fu));
}

std::vector<uint16_t> make_matrix(int rows, int k, uint64_t seed, bool no_exc = false) {
    std::mt19937_64 rng(seed);
    std::vector<uint16_t> w((size_t)rows * k);
    const uint16_t edges[] = {0x0000, 0x8000, 0x0001, 0x7f80, 0xff80, 0x7fc1, 0xffff};
    for (int r = 0; r < rows; r++) {
        const uint32_t base = (uint32_t)(120 + (r % 8));
        for (int c = 0; c < k; c++) {
            w[(size_t)r * k + c] = make_bf16((uint32_t)(rng() & 1u), base + (uint32_t)(rng() % 7u), (uint32_t)(rng() & 0x7fu));
        }
        if (!no_exc) {
            for (int c = (r * 5) % 19; c < k; c += 32) {
                w[(size_t)r * k + c] = edges[(r + c + seed) % (sizeof(edges) / sizeof(edges[0]))];
            }
        }
    }
    return w;
}

bool write_file_bytes(const std::string &path, const void *data, size_t n) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = (n == 0 || fwrite(data, 1, n, f) == n);
    fclose(f);
    return ok;
}

struct TempDirGuard {
    std::string path;
    explicit TempDirGuard(std::string p) : path(std::move(p)) {}
    ~TempDirGuard() {
        if (!path.empty()) {
            std::string cmd = "rm -rf \"" + path + "\"";
            (void)system(cmd.c_str());
        }
    }
};

void test_w_dense_corruption_guard() {
    // Construct valid W block, then flip dense code bits in lane 0 to 7 without updating RecW.
    // This creates excess code==7 entries; validate_w_codes must reject before decode_w runs.
    const int rows = 4, k = 512;
    auto w = make_matrix(rows, k, 11);
    std::vector<uint8_t> blk;
    uint64_t esc_n = 0;
    CHECK(f11::encode_block(w.data(), rows, k, blk, esc_n), "w_guard_enc", "encode_block failed");

    // Find a slot in lane 0 of row 0 whose code is not 7 and force it to 7.
    uint64_t ra = 0, st = 0;
    int bit = 0;
    bool mutated = false;
    for (int t = 0; t < 16; t++) {
        f11::place_w(0, 0, 0, t, k, ra, st, bit);
        if (f11::get3w(blk.data() + st, 0, bit) != 7u) {
            f11::put3w(blk.data() + st, 0, bit, 7u);
            mutated = true;
            break;
        }
    }
    CHECK(mutated, "w_guard_mut", "failed to mutate a lane 0 code to 7");
    CHECK(f11::records_ok_w(blk.data(), rows, k, esc_n), "w_guard_rec_still_ok", "RecW check should still pass before dense check");

    ResidentDescriptor desc;
    desc.tensor_name = "test.w.weight";
    desc.storage = ResidentStorageKind::kF11Packed;
    desc.layout = ResidentLayout::kW;
    desc.rows = rows;
    desc.k = k;
    desc.raw_bf16_bytes = (uint64_t)rows * k * 2;
    desc.packed_range = ByteRange{0, 0, blk.size()};
    desc.exception_count = esc_n;
    desc.crc_block = stblcrc::crc32c(0, blk.data(), blk.size());

    std::vector<uint16_t> out((size_t)rows * k, 0xDEADu);
    Error err;
    const bool ok = WeightStore::decode_resident_into(desc, blk.data(), blk.size(), out.data(), out.size(), true, err);
    CHECK(!ok, "w_guard_reject", "decode_resident_into must reject corrupt W dense code==7 mismatch");
    CHECK(err.field == "codes_w", "w_guard_field", "expected codes_w error, got: " + err.format());
    for (uint16_t v : out) {
        if (v != 0xDEADu) {
            fail("w_guard_untouched", "output buffer was modified on failure");
            break;
        }
    }
}

void test_decode_guards() {
    // Resident K and W edge guards: undersized buffers, non-zero slack, CRC mismatch, zero-exception expert K.
    {
        const int rows = 4, k = 32;
        auto w = make_matrix(rows, k, 22);
        std::vector<uint8_t> blk;
        uint64_t esc_n = 0;
        CHECK(f11::encode_block(w.data(), rows, k, blk, esc_n), "res_k_enc", "encode_block failed");

        ResidentDescriptor desc;
        desc.tensor_name = "test.k.weight";
        desc.storage = ResidentStorageKind::kF11Packed;
        desc.layout = ResidentLayout::kK;
        desc.rows = rows;
        desc.k = k;
        desc.raw_bf16_bytes = (uint64_t)rows * k * 2;
        desc.packed_range = ByteRange{0, 0, blk.size()};
        desc.exception_count = esc_n;
        desc.crc_block = stblcrc::crc32c(0, blk.data(), blk.size());

        std::vector<uint16_t> out((size_t)rows * k, 0xBEEFu);
        Error err;
        // Valid decode
        CHECK(WeightStore::decode_resident_into(desc, blk.data(), blk.size(), out.data(), out.size(), true, err),
              "res_k_valid", err.format());
        CHECK(out == w, "res_k_words", "resident K mismatch");

        // An unchecked addition would wrap the slack offset to zero.
        ResidentDescriptor wrapped = desc;
        const uint64_t prefix = f11::dense_bytes(rows, k) + rows * f11::rec_bytes(k);
        wrapped.exception_count = UINT64_MAX - prefix + 1;
        uint8_t tiny[f11::kSlack] = {};
        CHECK(!WeightStore::validate_zero_slack(tiny, sizeof tiny, rows, k, wrapped.exception_count, err),
              "res_slack_wrap", "must reject wrapped slack offset");
        CHECK(!WeightStore::decode_resident_into(wrapped, blk.data(), blk.size(), out.data(), out.size(), false, err)
                  && err.field == "exception_count",
              "res_count_wrap", "must reject oversized count before accessing records");

        // Undersized out buffer
        std::fill(out.begin(), out.end(), 0xBEEFu);
        CHECK(!WeightStore::decode_resident_into(desc, blk.data(), blk.size(), out.data(), out.size() - 1, true, err),
              "res_k_small_out", "must reject undersized out buffer");
        CHECK(!WeightStore::decode_resident_into(desc, blk.data(), blk.size(), nullptr, 0, true, err),
              "res_k_null_out", "must reject null out buffer");

        // Undersized packed buffer
        CHECK(!WeightStore::decode_resident_into(desc, blk.data(), blk.size() - 1, out.data(), out.size(), true, err),
              "res_k_small_in", "must reject undersized input buffer");

        // Corrupted CRC
        auto blk_bad_crc = blk;
        blk_bad_crc[0] ^= 0x01u;
        std::fill(out.begin(), out.end(), 0xBEEFu);
        CHECK(!WeightStore::decode_resident_into(desc, blk_bad_crc.data(), blk_bad_crc.size(), out.data(), out.size(), true, err),
              "res_k_crc", "must reject CRC mismatch");
        CHECK(out[0] == 0xBEEFu, "res_k_crc_untouched", "out touched on CRC failure");

        // Non-zero slack byte (with updated CRC)
        auto blk_slack = blk;
        const uint64_t slack_off = f11::dense_bytes(rows, k) + (uint64_t)rows * f11::rec_bytes(k) + esc_n;
        blk_slack[slack_off + 3] = 0x42u;
        ResidentDescriptor desc_slack = desc;
        desc_slack.crc_block = stblcrc::crc32c(0, blk_slack.data(), blk_slack.size());
        CHECK(!WeightStore::decode_resident_into(desc_slack, blk_slack.data(), blk_slack.size(), out.data(), out.size(), true, err),
              "res_k_slack", "must reject non-zero slack byte");
        CHECK(err.field == "slack", "res_k_slack_field", "expected slack error, got " + err.format());

        // Corrupted K dense code==7 mismatch (with updated CRC)
        auto blk_bad_code = blk;
        bool flipped_k = false;
        for (int c = 0; c < k; c++) {
            uint64_t ra = 0, ca = 0;
            int bit = 0;
            f11::place_k(c, k, ra, ca, bit);
            if (f11::get3(blk_bad_code.data() + ca, bit) != 7u) {
                f11::put3(blk_bad_code.data() + ca, bit, 7u);
                flipped_k = true;
                break;
            }
        }
        CHECK(flipped_k, "res_k_flip", "failed to find non-7 K code");
        ResidentDescriptor desc_bad_code = desc;
        desc_bad_code.crc_block = stblcrc::crc32c(0, blk_bad_code.data(), blk_bad_code.size());
        CHECK(!WeightStore::decode_resident_into(desc_bad_code, blk_bad_code.data(), blk_bad_code.size(), out.data(), out.size(), true, err),
              "res_k_code7", "must reject K dense code==7 mismatch");
    }

    // Skipped BF16 resident path
    {
        const int rows = 4, k = 32;
        auto w = make_matrix(rows, k, 33);
        ResidentDescriptor skip_desc;
        skip_desc.tensor_name = "skip.weight";
        skip_desc.storage = ResidentStorageKind::kSkippedBf16;
        skip_desc.layout = ResidentLayout::kBf16Raw;
        skip_desc.rows = rows;
        skip_desc.k = k;
        skip_desc.raw_bf16_bytes = (uint64_t)rows * k * 2;
        std::vector<uint16_t> out(rows * k, 0);
        Error err;
        CHECK(WeightStore::decode_resident_into(skip_desc, reinterpret_cast<const uint8_t *>(w.data()),
                                                w.size() * 2, out.data(), out.size(), true, err),
              "res_skip_ok", err.format());
        CHECK(out == w, "res_skip_eq", "skip copy mismatch");
        CHECK(!WeightStore::decode_resident_into(skip_desc, reinterpret_cast<const uint8_t *>(w.data()),
                                                 w.size() * 2 - 1, out.data(), out.size(), true, err),
              "res_skip_short", "must reject short skip buffer");

        // Mismatched raw_bf16_bytes must be rejected before copying, leaving trailing guard intact.
        ResidentDescriptor bad_raw_desc = skip_desc;
        bad_raw_desc.raw_bf16_bytes = (uint64_t)rows * k * 2 + 2;
        std::vector<uint8_t> in_over(bad_raw_desc.raw_bf16_bytes, 0x11u);
        std::vector<uint16_t> out_guard((size_t)rows * k + 1, 0x7777u);
        CHECK(!WeightStore::decode_resident_into(bad_raw_desc, in_over.data(), in_over.size(),
                                                 out_guard.data(), (size_t)rows * k, true, err),
              "res_skip_raw_mismatch", "must reject mismatched raw_bf16_bytes");
        CHECK(err.field == "raw_bf16_bytes", "res_skip_raw_field", "expected raw_bf16_bytes error, got " + err.format());
        CHECK(out_guard.back() == 0x7777u, "res_skip_raw_guard", "guard word after out buffer was modified");
    }

    // Expert K zero-length exceptions with nullptr + nonzero global base
    {
        const int rows = 4, k = 32;
        auto w = make_matrix(rows, k, 44, /*no_exc=*/true);
        std::vector<uint8_t> blk(f11::expert_block_bytes(rows, k), 0);
        std::vector<uint8_t> esc;
        CHECK(f11::encode_k(w.data(), rows, k, blk.data(), esc, 0) && esc.empty(), "exp_noexc_enc", "expected 0 exceptions");
        CHECK(f11::rebase_k(blk.data(), rows, k, 55), "exp_noexc_rebase", "rebase failed");

        ExpertProjectionDescriptor pd;
        pd.tensor_name = "exp.zero_exc";
        pd.rows = rows;
        pd.k = k;
        pd.packed_bytes = blk.size();
        pd.raw_bf16_bytes = (uint64_t)rows * k * 2;
        pd.exception_range = ByteRange{0, 55, 0};
        pd.crc_block = stblcrc::crc32c(0, blk.data(), blk.size());
        pd.crc_orig = stblcrc::crc32c(0, w.data(), pd.raw_bf16_bytes);

        std::vector<uint16_t> out(rows * k, 0);
        Error err;
        CHECK(WeightStore::decode_expert_projection_into(pd, blk.data(), blk.size(), nullptr, 0,
                                                         out.data(), out.size(), true, err),
              "exp_noexc_dec", err.format());
        CHECK(out == w, "exp_noexc_eq", "expert zero-exc mismatch");

        // Now nonzero exception count with nullptr exceptions and crc_orig verification
        auto w2 = make_matrix(rows, k, 45, /*no_exc=*/false);
        std::vector<uint8_t> blk2(f11::expert_block_bytes(rows, k), 0);
        std::vector<uint8_t> esc2;
        CHECK(f11::encode_k(w2.data(), rows, k, blk2.data(), esc2, 0) && !esc2.empty(), "exp_exc_enc", "encode failed");
        pd.exception_range = ByteRange{0, 0, esc2.size()};
        pd.crc_block = stblcrc::crc32c(0, blk2.data(), blk2.size());
        pd.crc_orig = stblcrc::crc32c(0, w2.data(), pd.raw_bf16_bytes);
        CHECK(!WeightStore::decode_expert_projection_into(pd, blk2.data(), blk2.size(), nullptr, 0,
                                                          out.data(), out.size(), true, err),
              "exp_null_exc", "must reject nullptr exceptions when esc_n > 0");
        CHECK(!WeightStore::decode_expert_projection_into(pd, blk2.data(), blk2.size(), esc2.data(), esc2.size() - 1,
                                                          out.data(), out.size(), true, err),
              "exp_short_exc", "must reject short exceptions buffer");
        CHECK(WeightStore::decode_expert_projection_into(pd, blk2.data(), blk2.size(), esc2.data(), esc2.size(),
                                                         out.data(), out.size(), true, err),
              "exp_exc_valid", err.format());

        // Flip last exception byte with verify_crc=true -> must fail crc_orig!
        auto bad_esc2 = esc2;
        bad_esc2.back() ^= 1u;
        CHECK(!WeightStore::decode_expert_projection_into(pd, blk2.data(), blk2.size(), bad_esc2.data(), bad_esc2.size(),
                                                          out.data(), out.size(), true, err),
              "exp_exc_crc_orig_reject", "must reject flipped exception byte when verify_crc=true");
        CHECK(err.field == "crc_orig", "exp_exc_crc_orig_field", "expected crc_orig error, got " + err.format());
    }
}

void write_safetensors_file(const std::string &path,
                            const std::vector<std::pair<std::string, std::pair<std::vector<uint64_t>, std::vector<uint16_t>>>> &items) {
    std::string hdr = "{";
    uint64_t off = 0;
    std::vector<uint8_t> blob;
    for (size_t i = 0; i < items.size(); i++) {
        if (i) hdr += ",";
        const std::string &name = items[i].first;
        const auto &shape = items[i].second.first;
        const auto &words = items[i].second.second;
        const uint64_t nbytes = (uint64_t)words.size() * 2ull;
        hdr += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < shape.size(); d++) {
            if (d) hdr += ",";
            hdr += std::to_string(shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
        off += nbytes;
        const size_t old = blob.size();
        blob.resize(old + nbytes);
        memcpy(blob.data() + old, words.data(), nbytes);
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr += " ";
    const uint64_t hlen = hdr.size();
    std::vector<uint8_t> out(8 + hlen + blob.size());
    memcpy(out.data(), &hlen, 8);
    memcpy(out.data() + 8, hdr.data(), hlen);
    if (!blob.empty()) memcpy(out.data() + 8 + hlen, blob.data(), blob.size());
    CHECK(write_file_bytes(path, out.data(), out.size()), "unit_write_st", "failed to write safetensors");
}

bool exercise_access_patterns(const WeightStore &store) {
    const WeightCatalog &cat = store.catalog();
    if (!cat.has_expert_store || !cat.has_resident_store) {
        fprintf(stderr, "exercise_access_patterns requires both stores\n");
        return false;
    }
    const auto &es = cat.expert_store;

    // Collect every (group, group_layer, expert) in forward order, then test sequential, reversed, repeated, out-of-order.
    struct Target {
        ExpertGroup g;
        uint32_t gl;
        uint32_t e;
    };
    std::vector<Target> seq_targets;
    for (const auto &ly : es.layers) {
        for (uint32_t e = 0; e < es.experts; e++) {
            seq_targets.push_back({ly.group, ly.group_layer, e});
        }
    }
    std::vector<Target> rev_targets(seq_targets.rbegin(), seq_targets.rend());
    std::vector<Target> mixed_targets = seq_targets;
    std::mt19937_64 rng(2026);
    std::shuffle(mixed_targets.begin(), mixed_targets.end(), rng);
    if (!seq_targets.empty()) {
        mixed_targets.push_back(seq_targets.front());
        mixed_targets.push_back(seq_targets.back());
        mixed_targets.push_back(seq_targets.front());
    }

    auto verify_targets = [&](const std::vector<Target> &list, const char *label) -> bool {
        for (const auto &t : list) {
            ExpertDescriptor ed;
            Error err;
            if (!store.locate_expert(t.g, t.gl, t.e, ed, err)) {
                fail(label, err.format());
                return false;
            }
            for (const auto &pd : ed.projections) {
                std::vector<uint8_t> packed(pd.packed_bytes);
                std::vector<uint8_t> exc(std::max<uint64_t>(pd.exception_range.length, 1));
                std::vector<uint8_t> raw_src(pd.raw_bf16_bytes);
                std::vector<uint16_t> dec((size_t)pd.rows * pd.k);
                if (!store.read_into(pd.packed_range, packed.data(), packed.size(), err) ||
                    !store.read_into(pd.exception_range, exc.data(), exc.size(), err) ||
                    !store.read_into(pd.source_range, raw_src.data(), raw_src.size(), err) ||
                    !WeightStore::decode_expert_projection_into(
                        pd, packed.data(), packed.size(),
                        pd.exception_range.length > 0 ? exc.data() : nullptr,
                        (size_t)pd.exception_range.length,
                        dec.data(), dec.size(), true, err)) {
                    fail(label, err.format());
                    return false;
                }
                if (memcmp(dec.data(), raw_src.data(), pd.raw_bf16_bytes) != 0) {
                    fail(label, "expert word mismatch on " + pd.tensor_name);
                    return false;
                }
            }
        }
        return true;
    };

    if (!verify_targets(seq_targets, "access_exp_seq")) return false;
    if (!verify_targets(rev_targets, "access_exp_rev")) return false;
    if (!verify_targets(mixed_targets, "access_exp_mixed")) return false;

    // Also verify resident sequential, reversed, and repeated reads across K, W, and skipped entries.
    std::vector<std::string> res_names;
    for (const auto &e : cat.resident_store.entries) res_names.push_back(e.tensor_name);
    std::vector<std::string> res_order = res_names;
    res_order.insert(res_order.end(), res_names.rbegin(), res_names.rend());
    if (!res_names.empty()) res_order.push_back(res_names.front());

    for (const std::string &name : res_order) {
        ResidentDescriptor rd;
        Error err;
        if (!store.locate_resident(name, rd, err)) {
            fail("access_res_loc", err.format());
            return false;
        }
        std::vector<uint8_t> raw_src(rd.raw_bf16_bytes);
        if (!store.read_into(rd.source_range, raw_src.data(), raw_src.size(), err)) {
            fail("access_res_src", err.format());
            return false;
        }
        std::vector<uint16_t> dec((size_t)rd.rows * rd.k);
        if (rd.storage == ResidentStorageKind::kSkippedBf16) {
            if (!WeightStore::decode_resident_into(rd, raw_src.data(), raw_src.size(), dec.data(), dec.size(), true, err)) {
                fail("access_res_skip_dec", err.format());
                return false;
            }
        } else {
            std::vector<uint8_t> packed(rd.packed_range.length);
            if (!store.read_into(rd.packed_range, packed.data(), packed.size(), err) ||
                !WeightStore::decode_resident_into(rd, packed.data(), packed.size(), dec.data(), dec.size(), true, err)) {
                fail("access_res_dec", err.format());
                return false;
            }
        }
        if (memcmp(dec.data(), raw_src.data(), rd.raw_bf16_bytes) != 0) {
            fail("access_res_cmp", "resident word mismatch on " + name);
            return false;
        }
    }
    return true;
}

void test_store_fd_leaks_and_bounds() {
    char tmpl[] = "/tmp/stbl_unit_XXXXXX";
    char *dir_c = mkdtemp(tmpl);
    CHECK(dir_c != nullptr, "mkdtemp", "failed to create temp dir");
    if (!dir_c) return;
    TempDirGuard guard(dir_c);
    const std::string root(dir_c);
    const std::string ckpt = root + "/ckpt";
    const std::string f11d = root + "/ckpt.f11";
    const std::string resd = root + "/ckpt.f11res";
    mkdir(ckpt.c_str(), 0755);
    mkdir(f11d.c_str(), 0755);
    mkdir(resd.c_str(), 0755);

    // 1 main layer (L=0) + 1 MTP layer (L=0 -> manifest L=1), 2 experts, 2 projections ([4, 32] and [4, 64])
    auto m_gu = make_matrix(8, 32, 1001);
    auto m_dn = make_matrix(8, 64, 1002);
    auto mtp_gu = make_matrix(8, 32, 1003);
    auto mtp_dn = make_matrix(8, 64, 1004);
    auto r_w = make_matrix(4, 512, 2001);
    auto r_k = make_matrix(4, 32, 2002);
    auto r_l0 = make_matrix(4, 64, 2003);
    auto oos = make_matrix(4, 32, 3001);

    const std::string sh0_name = "model-00001-of-00002.safetensors";
    const std::string sh1_name = "model-00002-of-00002.safetensors";
    write_safetensors_file(ckpt + "/" + sh0_name, {
        {"model.language_model.layers.0.mlp.experts.gate_up_proj", {{2, 4, 32}, m_gu}},
        {"model.language_model.layers.0.mlp.experts.down_proj", {{2, 4, 64}, m_dn}},
        {"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {{4, 512}, r_w}},
    });
    write_safetensors_file(ckpt + "/" + sh1_name, {
        {"mtp.layers.0.mlp.experts.gate_up_proj", {{2, 4, 32}, mtp_gu}},
        {"mtp.layers.0.mlp.experts.down_proj", {{2, 4, 64}, mtp_dn}},
        {"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {{4, 32}, r_k}},
        {"model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", {{4, 64}, r_l0}},
        {"model.language_model.embed_tokens.weight", {{4, 32}, oos}},
    });

    const std::string idx_json =
        "{\"weight_map\":{"
        "\"model.language_model.layers.0.mlp.experts.gate_up_proj\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.mlp.experts.down_proj\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight\":\"model-00001-of-00002.safetensors\","
        "\"mtp.layers.0.mlp.experts.gate_up_proj\":\"model-00002-of-00002.safetensors\","
        "\"mtp.layers.0.mlp.experts.down_proj\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.embed_tokens.weight\":\"model-00002-of-00002.safetensors\"}}";
    write_file_bytes(ckpt + "/model.safetensors.index.json", idx_json.data(), idx_json.size());
    const std::string cfg_json =
        "{\"model_type\":\"qwen4_moe\",\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],"
        "\"text_config\":{\"num_hidden_layers\":1,\"num_experts\":2,\"mtp_num_hidden_layers\":1}}";
    write_file_bytes(ckpt + "/config.json", cfg_json.data(), cfg_json.size());

    // Build F11 expert files + manifest
    const uint64_t b0 = f11::expert_block_bytes(4, 32);
    const uint64_t b1 = f11::expert_block_bytes(4, 64);
    const uint64_t stride = b0 + b1;
    std::vector<uint8_t> exc_all;
    std::vector<ExpertIndexEntry> ix_all;

    struct LayerDef {
        int L;
        std::string fn;
        std::string t0, t1, sh0, sh1;
        uint64_t off0, off1;
        const std::vector<uint16_t> *d0, *d1;
    };

    // Inspect offsets via StDir? Even simpler: open catalog-free by using StDir or just use StDir directly!
    // Wait: let's read header lengths directly from the two shard files using WeightStore/open_catalog?
    // Even cleaner: write a small parser of the 8-byte header to find exact data offsets or use safetensors.h!
    // We only included catalog.h/store.h; let's compute data offsets directly (we wrote JSON right in order!).
    auto offset_of_tensor = [&](const std::string &sh_path, const std::string &tname) -> uint64_t {
        FILE *fp = fopen(sh_path.c_str(), "rb");
        uint64_t hlen = 0;
        fread(&hlen, 8, 1, fp);
        std::string hdr(hlen, '\0');
        fread(hdr.data(), 1, hlen, fp);
        fclose(fp);
        const size_t p = hdr.find("\"" + tname + "\"");
        const size_t q = hdr.find("\"data_offsets\":[", p) + 16;
        return 8 + hlen + strtoull(hdr.c_str() + q, nullptr, 10);
    };

    const LayerDef ldefs[2] = {
        {0, "L00.f11",
         "model.language_model.layers.0.mlp.experts.gate_up_proj",
         "model.language_model.layers.0.mlp.experts.down_proj",
         sh0_name, sh0_name,
         offset_of_tensor(ckpt + "/" + sh0_name, "model.language_model.layers.0.mlp.experts.gate_up_proj"),
         offset_of_tensor(ckpt + "/" + sh0_name, "model.language_model.layers.0.mlp.experts.down_proj"),
         &m_gu, &m_dn},
        {1, "L01.f11",
         "mtp.layers.0.mlp.experts.gate_up_proj",
         "mtp.layers.0.mlp.experts.down_proj",
         sh1_name, sh1_name,
         offset_of_tensor(ckpt + "/" + sh1_name, "mtp.layers.0.mlp.experts.gate_up_proj"),
         offset_of_tensor(ckpt + "/" + sh1_name, "mtp.layers.0.mlp.experts.down_proj"),
         &mtp_gu, &mtp_dn},
    };

    auto shard_meta = [&](const std::string &sh_path) -> std::pair<uint64_t, uint32_t> {
        FILE *fp = fopen(sh_path.c_str(), "rb");
        fseek(fp, 0, SEEK_END);
        const uint64_t sz = (uint64_t)ftell(fp);
        fseek(fp, 0, SEEK_SET);
        uint64_t hlen = 0;
        fread(&hlen, 8, 1, fp);
        fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> buf(8 + hlen);
        fread(buf.data(), 1, buf.size(), fp);
        fclose(fp);
        return {sz, stblcrc::crc32c(0, buf.data(), buf.size())};
    };
    const auto sm0 = shard_meta(ckpt + "/" + sh0_name);
    const auto sm1 = shard_meta(ckpt + "/" + sh1_name);
    const uint32_t cfg_crc = stblcrc::crc32c(0, cfg_json.data(), cfg_json.size());

    std::string f11_man = "stbl-f11 1\ntag unit\nmodel_type qwen4_moe\nconfig_crc32c " + hex8(cfg_crc) + "\n";
    f11_man += "shard " + sh0_name + " " + std::to_string(sm0.first) + " " + hex8(sm0.second) + "\n";
    f11_man += "shard " + sh1_name + " " + std::to_string(sm1.first) + " " + hex8(sm1.second) + "\n";
    f11_man += "experts 2\nexpert_bytes " + std::to_string(stride) + "\nblocks 2\n";
    f11_man += "pattern 0 model.language_model.layers.{L}.mlp.experts.gate_up_proj\n";
    f11_man += "pattern 1 model.language_model.layers.{L}.mlp.experts.down_proj\n";
    f11_man += "pattern 0 mtp.layers.{L}.mlp.experts.gate_up_proj from 1\n";
    f11_man += "pattern 1 mtp.layers.{L}.mlp.experts.down_proj from 1\n";

    uint64_t raw_total = 0;
    for (int li = 0; li < 2; li++) {
        const auto &ld = ldefs[li];
        std::vector<uint8_t> lbuf(2 * stride, 0);
        const uint64_t esc_first_l = exc_all.size();
        for (int e = 0; e < 2; e++) {
            for (int b = 0; b < 2; b++) {
                const int rows = 4;
                const int k = b == 0 ? 32 : 64;
                const uint64_t at = b == 0 ? 0 : b0;
                const uint64_t pbytes = b == 0 ? b0 : b1;
                const auto &src_vec = b == 0 ? *ld.d0 : *ld.d1;
                const uint16_t *wptr = src_vec.data() + (size_t)e * rows * k;
                uint8_t *blk = lbuf.data() + (size_t)e * stride + at;
                const uint64_t first = exc_all.size();
                std::vector<uint8_t> esc_blk;
                CHECK(f11::encode_k(wptr, rows, k, blk, esc_blk, 0), "unit_enc_k", "encode_k failed");
                CHECK(f11::rebase_k(blk, rows, k, first), "unit_rebase_k", "rebase_k failed");
                exc_all.insert(exc_all.end(), esc_blk.begin(), esc_blk.end());
                ExpertIndexEntry ix;
                ix.crc_block = stblcrc::crc32c(0, blk, pbytes);
                ix.crc_orig = stblcrc::crc32c(0, wptr, (uint64_t)rows * k * 2);
                ix.esc = (uint32_t)(exc_all.size() - first);
                ix.first = (uint32_t)first;
                ix_all.push_back(ix);
                raw_total += (uint64_t)rows * k * 2;
            }
        }
        write_file_bytes(f11d + "/" + ld.fn, lbuf.data(), lbuf.size());
        const uint64_t esc_n_l = exc_all.size() - esc_first_l;
        f11_man += "layer " + std::to_string(ld.L) + " " + ld.fn + " " +
                   std::to_string(esc_first_l) + " " + std::to_string(esc_n_l) + "\n";
        f11_man += "src " + std::to_string(ld.L) + " 0 " + ld.t0 + " " + ld.sh0 + " " +
                   std::to_string(ld.off0) + " 4 32 0 " + std::to_string(b0) + "\n";
        f11_man += "src " + std::to_string(ld.L) + " 1 " + ld.t1 + " " + ld.sh1 + " " +
                   std::to_string(ld.off1) + " 4 64 " + std::to_string(b0) + " " + std::to_string(b1) + "\n";
    }
    f11_man += "total " + std::to_string(raw_total) + " " + std::to_string(4 * stride) + " " +
               std::to_string(exc_all.size()) + " 0.700000\nend\n";
    write_file_bytes(f11d + "/exc.bin", exc_all.data(), exc_all.size());
    write_file_bytes(f11d + "/index.bin", ix_all.data(), ix_all.size() * sizeof(ExpertIndexEntry));
    write_file_bytes(f11d + "/f11.manifest", f11_man.data(), f11_man.size());

    // Build F11 resident files + manifest (with 2 mats and 1 skipped 4x64 tensor!)
    std::vector<uint8_t> res_bin;
    std::vector<uint8_t> bw, bk;
    uint64_t ew = 0, ek = 0;
    CHECK(f11::encode_block(r_w.data(), 4, 512, bw, ew), "unit_res_w", "encode_block failed");
    CHECK(f11::encode_block(r_k.data(), 4, 32, bk, ek), "unit_res_k", "encode_block failed");
    const uint64_t at_w = 0, at_k = bw.size();
    res_bin.insert(res_bin.end(), bw.begin(), bw.end());
    res_bin.insert(res_bin.end(), bk.begin(), bk.end());
    write_file_bytes(resd + "/res.bin", res_bin.data(), res_bin.size());

    std::string res_man = "stbl-f11res 1\ntag unit\nmodel_type qwen4_moe\nconfig_crc32c " + hex8(cfg_crc) + "\n";
    res_man += "shard " + sh0_name + " " + std::to_string(sm0.first) + " " + hex8(sm0.second) + "\n";
    res_man += "shard " + sh1_name + " " + std::to_string(sm1.first) + " " + hex8(sm1.second) + "\n";
    res_man += "scope skip-shape 4x64\n";
    res_man += "skip model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight " +
               sh1_name + " " + std::to_string(offset_of_tensor(ckpt + "/" + sh1_name, "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight")) + " 4 64\n";
    res_man += "mat model.language_model.hyper_connection_mixer.input_mix_weight_down.weight " +
               sh0_name + " " + std::to_string(offset_of_tensor(ckpt + "/" + sh0_name, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")) +
               " 4 512 " + std::to_string(at_w) + " " + std::to_string(bw.size()) + " " + std::to_string(ew) + " " +
               hex8(stblcrc::crc32c(0, bw.data(), bw.size())) + "\n";
    res_man += "mat model.language_model.hyper_connection_mixer.input_mix_weight_up.weight " +
               sh1_name + " " + std::to_string(offset_of_tensor(ckpt + "/" + sh1_name, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")) +
               " 4 32 " + std::to_string(at_k) + " " + std::to_string(bk.size()) + " " + std::to_string(ek) + " " +
               hex8(stblcrc::crc32c(0, bk.data(), bk.size())) + "\n";
    const uint64_t res_raw = 4 * 512 * 2 + 4 * 32 * 2;
    res_man += "total 2 " + std::to_string(res_raw) + " " + std::to_string(res_bin.size()) + " " +
               std::to_string(ew + ek) + " 0.700000\nend\n";
    write_file_bytes(resd + "/res.manifest", res_man.data(), res_man.size());

    // 1) Repeated failed opens must leak zero fds!
    const int fds_before = count_open_fds();
    for (int iter = 0; iter < 50; iter++) {
        std::unique_ptr<WeightStore> bad_store;
        Error err;
        const bool ok = WeightStore::open(ckpt, StorePaths{root + "/missing_f11", resd},
                                          qwen4_moe_registry_spec(), bad_store, err);
        CHECK(!ok && !bad_store, "fd_leak_missing", "expected open failure");

        // Also test failure AFTER opening shards and L00 (by omitting exc.bin momentarily or passing bad res dir)
        const bool ok2 = WeightStore::open(ckpt, StorePaths{f11d, root + "/missing_res"},
                                           qwen4_moe_registry_spec(), bad_store, err);
        CHECK(!ok2 && !bad_store, "fd_leak_partial", "expected partial open failure");
    }
    const int fds_after = count_open_fds();
    CHECK(fds_before == fds_after, "fd_leak_zero",
          "fd leak detected: before=" + std::to_string(fds_before) + " after=" + std::to_string(fds_after));

    // 2) Open valid store & exercise bounds, group isolation, access patterns, verify modes
    {
        std::unique_ptr<WeightStore> store;
        Error err;
        const bool ok = WeightStore::open(ckpt, StorePaths{f11d, resd}, qwen4_moe_registry_spec(), store, err);
        CHECK(ok && store, "unit_open_ok", err.format());
        if (!ok) return;

        // read_into bounds
        uint8_t small_buf[4] = {};
        CHECK(store->read_into(ByteRange{0, 0, 0}, nullptr, 0, err), "read_zero_len", err.format());
        CHECK(!store->read_into(ByteRange{kInvalidFileId, 0, 4}, small_buf, sizeof small_buf, err), "read_bad_fid", "expected error");
        CHECK(!store->read_into(ByteRange{0, UINT64_MAX - 2, 8}, small_buf, sizeof small_buf, err), "read_u64_ov", "expected overflow error");
        CHECK(!store->read_into(ByteRange{0, store->file_size(0), 1}, small_buf, sizeof small_buf, err), "read_past_eof", "expected EOF error");
        CHECK(!store->read_into(ByteRange{0, 0, 8}, small_buf, 4, err), "read_short_dst", "expected short dst error");
        CHECK(!store->read_into(ByteRange{0, 0, 4}, nullptr, 4, err), "read_null_dst", "expected null dst error");

        // locate_expert / locate_resident bounds & main vs MTP isolation
        ExpertDescriptor ed_main, ed_mtp, ed_bad;
        CHECK(store->locate_expert(ExpertGroup::kMain, 0, 0, ed_main, err), "loc_main", err.format());
        CHECK(store->locate_expert(ExpertGroup::kMtp, 0, 0, ed_mtp, err), "loc_mtp", err.format());
        CHECK(ed_main.layer_file_id != ed_mtp.layer_file_id, "main_mtp_distinct_fid", "expected distinct layer file ids");
        CHECK(ed_main.manifest_layer == 0 && ed_mtp.manifest_layer == 1, "main_mtp_layers", "layer numbers mismatch");
        CHECK(!store->locate_expert(ExpertGroup::kMain, 1, 0, ed_bad, err), "loc_oob_layer", "must fail");
        CHECK(!store->locate_expert(ExpertGroup::kMain, 0, 2, ed_bad, err), "loc_oob_expert", "must fail");

        ResidentDescriptor rd_bad;
        CHECK(!store->locate_resident("nonexistent.weight", rd_bad, err), "loc_bad_res", "must fail");

        SourceTensorDescriptor sd_oos;
        CHECK(store->locate_source("model.language_model.embed_tokens.weight", sd_oos, err),
              "loc_src_in_store", err.format());
        CHECK(sd_oos.dtype == DT_BF16 && sd_oos.rank == 2 && sd_oos.rows == 4 && sd_oos.k == 32,
              "loc_src_in_store_meta", "unexpected metadata");
        CHECK(store->file_path(sd_oos.source_range.file_id).size() >= sd_oos.shard_name.size() &&
                  store->file_path(sd_oos.source_range.file_id)
                          .compare(store->file_path(sd_oos.source_range.file_id).size() - sd_oos.shard_name.size(),
                                   sd_oos.shard_name.size(), sd_oos.shard_name) == 0,
              "loc_src_shard_match", "file_id does not resolve to expected shard");

        CHECK(exercise_access_patterns(*store), "unit_access_patterns", "access pattern check failed");

        VerifyReport rep;
        CHECK(store->verify(VerifyMode::kFull, 1, rep) && rep.passed, "unit_verify_full", "full verify failed");
        CHECK(rep.expert_blocks_compared == 8, "unit_exp_cnt", "expected 8 expert blocks compared");
        CHECK(rep.resident_mats_compared == 2 && rep.resident_skips_verified == 1, "unit_res_cnt", "expected 2 mats and 1 skip");
        CHECK(rep.out_of_scope_tensors.size() == 1 && rep.out_of_scope_tensors[0] == "model.language_model.embed_tokens.weight",
              "unit_oos", "out of scope mismatch");
    }
    // Keep the two small shards and both stores fixed. Only the revision evidence changes.
    {
        auto spec = qwen4_moe_registry_spec();
        spec.expected_revision = qwen4_moe_production_spec().expected_revision;
        const std::string other(40, '1');
        const std::string cache = ckpt + "/.cache";
        const std::string notes = cache + "/huggingface/download";
        mkdir(cache.c_str(), 0755);
        mkdir((cache + "/huggingface").c_str(), 0755);
        mkdir(notes.c_str(), 0755);
        const auto note = [&](const std::string &shard, const std::string &revision, bool stale = false) {
            const std::string text = revision + "\n" + std::string(64, 'a') + (stale ? "\n0\n" : "\n4102444800\n");
            CHECK(write_file_bytes(notes + "/" + shard + ".metadata", text.data(), text.size()),
                  "revision_note", "could not write fixture metadata");
        };
        std::unique_ptr<WeightStore> store;
        Error err;
        const auto open = [&]() { return WeightStore::open(ckpt, {f11d, resd}, spec, store, err); };
        const auto refused = [&](const char *name) {
            CHECK(!open() && !store && err.field == "source_revision" &&
                      err.message.find(spec.expected_revision) != std::string::npos,
                  name, "expected a revision error, got " + err.format());
        };
        refused("revision_missing");
        note(sh0_name, spec.expected_revision);
        refused("revision_incomplete");
        note(sh1_name, spec.expected_revision);
        CHECK(open() && store, "revision_matched", err.format());
        note(sh1_name, other);
        refused("revision_mixed");
        note(sh0_name, other);
        refused("revision_mismatch");
        CHECK(err.message.find(other) != std::string::npos, "revision_actual", err.format());
        note(sh0_name, spec.expected_revision);
        note(sh1_name, spec.expected_revision, true);
        refused("revision_stale");
        note(sh1_name, "not-a-revision");
        refused("revision_invalid");
    }
    const int fds_final = count_open_fds();
    CHECK(fds_before == fds_final, "fd_leak_after_close", "fds leaked after store close");
}

void test_locate_source() {
    char tmpl[] = "/tmp/stbl_locsrc_XXXXXX";
    char *dir_c = mkdtemp(tmpl);
    CHECK(dir_c != nullptr, "locsrc_mkdtemp", "failed to create temp dir");
    if (!dir_c) return;
    TempDirGuard guard(dir_c);
    const std::string ckpt(dir_c);

    auto router_w = make_matrix(256, 32, 7001, /*no_exc=*/true);
    auto shared_gate_w = make_matrix(1, 32, 7002, /*no_exc=*/true);

    const std::string sh0 = "model-00001-of-00002.safetensors";
    const std::string sh1 = "model-00002-of-00002.safetensors";
    write_safetensors_file(ckpt + "/" + sh0, {
        {"model.language_model.layers.0.mlp.gate.weight", {{256, 32}, router_w}},
    });
    write_safetensors_file(ckpt + "/" + sh1, {
        {"model.language_model.layers.0.mlp.shared_expert_gate.weight", {{1, 32}, shared_gate_w}},
    });
    const std::string idx_json =
        "{\"weight_map\":{"
        "\"model.language_model.layers.0.mlp.gate.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.mlp.shared_expert_gate.weight\":\"model-00002-of-00002.safetensors\"}}";
    write_file_bytes(ckpt + "/model.safetensors.index.json", idx_json.data(), idx_json.size());
    const std::string cfg_json =
        "{\"model_type\":\"qwen4_moe\",\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],"
        "\"text_config\":{\"num_hidden_layers\":1,\"num_experts\":256}}";
    write_file_bytes(ckpt + "/config.json", cfg_json.data(), cfg_json.size());

    ExpectedSpec spec;
    spec.model_type = "qwen4_moe";
    spec.expected_architecture = "Qwen4MoeForConditionalGeneration";
    spec.require_exact_expert_coverage = false;
    spec.require_exact_resident_coverage = false;

    std::unique_ptr<WeightStore> store;
    Error err;
    CHECK(WeightStore::open(ckpt, StorePaths{"", ""}, spec, store, err) && store, "locsrc_open", err.format());
    if (!store) return;

    auto verify_tensor = [&](const std::string &name,
                             const std::string &expected_shard,
                             int32_t exp_rows,
                             int32_t exp_k,
                             const std::vector<uint16_t> &expected_words) {
        SourceTensorDescriptor desc;
        CHECK(store->locate_source(name, desc, err), "locsrc_found", err.format());
        CHECK(desc.tensor_name == name, "locsrc_name", "name mismatch");
        CHECK(desc.dtype == DT_BF16, "locsrc_dtype", "dtype mismatch");
        CHECK(desc.rank == 2 && desc.experts == 0, "locsrc_rank", "rank/experts mismatch");
        CHECK(desc.rows == exp_rows && desc.k == exp_k, "locsrc_dims", "dims mismatch");
        CHECK(desc.shard_name == expected_shard, "locsrc_shard", "shard mismatch");
        CHECK(desc.source_range.length == expected_words.size() * 2ull, "locsrc_len", "byte length mismatch");
        const std::string &fp = store->file_path(desc.source_range.file_id);
        CHECK(fp.size() >= expected_shard.size() &&
                  fp.compare(fp.size() - expected_shard.size(), expected_shard.size(), expected_shard) == 0,
              "locsrc_path", "resolved file path mismatch");
        std::vector<uint16_t> got(expected_words.size(), 0);
        CHECK(store->read_into(desc.source_range, reinterpret_cast<uint8_t *>(got.data()), got.size() * 2ull, err),
              "locsrc_read", err.format());
        CHECK(got == expected_words, "locsrc_words", "BF16 words mismatch for " + name);
    };

    verify_tensor("model.language_model.layers.0.mlp.gate.weight", sh0, 256, 32, router_w);
    verify_tensor("model.language_model.layers.0.mlp.shared_expert_gate.weight", sh1, 1, 32, shared_gate_w);

    SourceTensorDescriptor missing;
    CHECK(!store->locate_source("missing.tensor.weight", missing, err), "locsrc_missing", "expected error");
    CHECK(err.field == "source_tensor", "locsrc_missing_field", "expected source_tensor error, got " + err.format());
}

}  // namespace

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--exercise-access") == 0) {
        std::string ckpt, f11d, resd;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt = argv[++i];
            else if (strcmp(argv[i], "--f11") == 0 && i + 1 < argc) f11d = argv[++i];
            else if (strcmp(argv[i], "--f11res") == 0 && i + 1 < argc) resd = argv[++i];
        }
        std::unique_ptr<WeightStore> store;
        Error err;
        if (!WeightStore::open(ckpt, StorePaths{f11d, resd}, qwen4_moe_registry_spec(), store, err)) {
            fprintf(stderr, "exercise-access open failed: %s\n", err.format().c_str());
            return 2;
        }
        if (!exercise_access_patterns(*store) || g_failures > 0) {
            return 1;
        }
        printf("exercise-access: PASS\n");
        return 0;
    }

    test_w_dense_corruption_guard();
    test_decode_guards();
    test_store_fd_leaks_and_bounds();
    test_locate_source();

    if (g_failures == 0) {
        printf("test_unit: PASS (all WeightStore unit tests passed)\n");
        return 0;
    }
    fprintf(stderr, "test_unit: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
