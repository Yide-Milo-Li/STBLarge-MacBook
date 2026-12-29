#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/statvfs.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "catalog.h"
#include "core/content_id.h"
#include "core/crc32c.h"
#include "core/f11_format.h"
#include "safetensors.h"
#include "store.h"

#ifndef STBL_CONVERTER_REVISION
#define STBL_CONVERTER_REVISION "unknown"
#endif

namespace {

using Clock = std::chrono::steady_clock;
using SkipShapes = std::set<std::pair<int32_t, int32_t>>;

using namespace stbl::metal::weights;

std::string json_escape(const std::string &s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char)c;
                }
        }
    }
    out += "\"";
    return out;
}

std::string hex4(uint16_t v) {
    char buf[16];
    snprintf(buf, sizeof buf, "0x%04x", (unsigned)v);
    return buf;
}

std::string hex8(uint32_t v) {
    char buf[16];
    snprintf(buf, sizeof buf, "%08x", v);
    return buf;
}

std::string replace_layer(const std::string &pat, int layer) {
    const size_t p = pat.find("{L}");
    if (p == std::string::npos) return pat;
    std::string s = pat;
    s.replace(p, 3, std::to_string(layer));
    return s;
}

std::string strip_trailing_slashes(std::string s) {
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}

bool parse_u64_strict(const std::string &s, uint64_t &out) {
    if (s.empty()) return false;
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

bool write_json_text(const std::string &json_path, const std::string &payload) {
    if (json_path.empty()) return true;
    if (json_path == "-") {
        return fwrite(payload.data(), 1, payload.size(), stdout) == payload.size();
    }
    FILE *fp = fopen(json_path.c_str(), "wb");
    if (!fp) return false;
    const bool ok = fwrite(payload.data(), 1, payload.size(), fp) == payload.size();
    return fclose(fp) == 0 && ok;  // a full disk can show only here
}

std::string revision_fields(const CheckpointRevision &revision) {
    return "  \"expected_revision\": " + json_escape(revision.expected) + ",\n" +
           "  \"source_revision\": " + json_escape(revision.source) + ",\n" +
           "  \"source_revision_evidence\": " + json_escape(revision.evidence) + ",\n";
}

void emit_error_json(const std::string &json_path,
                     const std::string &mode_str,
                     const std::string &msg,
                     const std::string &file,
                     const std::string &field,
                     const CheckpointRevision &revision = {}) {
    if (json_path.empty()) return;
    std::string err_json = "{\n" + revision_fields(revision) + "  \"mode\": " + json_escape(mode_str) +
                           ",\n  \"passed\": false,\n  \"error\": " + json_escape(msg) +
                           ",\n  \"open_error\": " + json_escape(msg) +
                           ",\n  \"error_file\": " + json_escape(file) +
                           ",\n  \"error_field\": " + json_escape(field) + "\n}\n";
    (void)write_json_text(json_path, err_json);
}

std::string run_fields(const WeightCatalog &cat, Clock::time_point start) {
    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    struct rusage usage{};
    const bool measured = getrusage(RUSAGE_SELF, &usage) == 0;
    uint64_t rss = usage.ru_maxrss;
#if defined(__linux__)
    rss *= 1024;  // Linux reports KiB, macOS reports bytes.
#endif
    std::string j = revision_fields(cat.revision);
    j += "  \"converter_revision\": " + json_escape(STBL_CONVERTER_REVISION) + ",\n";
    j += "  \"converter_revision_evidence\": \"local_build\",\n";
    j += "  \"elapsed_seconds\": " + std::to_string(elapsed) + ",\n";
    j += "  \"peak_rss_bytes\": " + (measured ? std::to_string(rss) : "null") + ",\n";
    return j;
}

struct Totals {
    uint64_t count = 0, raw = 0, packed = 0, exceptions = 0;
};

std::string totals_json(const std::map<std::string, Totals> &groups) {
    std::string j = "{";
    for (const auto &[key, t] : groups) {
        if (j.size() > 1) j += ", ";
        char rate[48];
        snprintf(rate, sizeof rate, "%.12g", t.raw ? 2.0 * t.exceptions / t.raw : 0.0);
        j += json_escape(key) + ": {\"count\": " + std::to_string(t.count) +
             ", \"raw_bytes\": " + std::to_string(t.raw) +
             ", \"packed_bytes\": " + std::to_string(t.packed) +
             ", \"exception_count\": " + std::to_string(t.exceptions) +
             ", \"exception_rate\": " + (t.packed ? rate : "null") + "}";
    }
    return j + "}";
}

// Logical lengths of the opened stores' binary files, independent of how many blocks verification read.
// An expert miss reads one slot. exc.bin is loaded separately. Resident exceptions are already in res.bin.
std::string store_bytes_json(const WeightCatalog &cat) {
    std::string expert = "null", resident = "null";
    if (cat.has_expert_store) {
        const auto &es = cat.expert_store;
        const uint64_t slots = es.layers.size() * uint64_t{es.experts};
        const uint64_t index = es.index_entries.size() * sizeof(ExpertIndexEntry);
        uint64_t total;
        const bool fits = checked_add_u64(es.f11_total, es.esc_total, total) && checked_add_u64(total, index, total);
        expert = "{\"raw_bf16\": " + std::to_string(es.raw_total) +
                 ", \"raw_bf16_per_slot\": " + std::to_string(es.raw_total / slots) +
                 ", \"f11_per_slot\": " + std::to_string(es.expert_bytes) +
                 ", \"layer_files\": " + std::to_string(es.f11_total) +
                 ", \"exc_bin\": " + std::to_string(es.esc_total) +
                 ", \"index_bin\": " + std::to_string(index) +
                 ", \"binary_total\": " + (fits ? std::to_string(total) : "null") + "}";
    }
    if (cat.has_resident_store) {
        const auto &rs = cat.resident_store;
        uint64_t skipped = 0;
        bool fits = true;
        for (const auto &entry : rs.entries) {
            if (entry.storage == ResidentStorageKind::kSkippedBf16)
                fits = fits && checked_add_u64(skipped, entry.raw_bf16_bytes, skipped);
        }
        resident = "{\"converted_bf16\": " + std::to_string(rs.raw_total) +
                   ", \"res_bin\": " + std::to_string(rs.res_bin_size) +
                   ", \"exceptions_in_res_bin\": " + std::to_string(rs.esc_total) +
                   ", \"skipped_bf16\": " + (fits ? std::to_string(skipped) : "null") + "}";
    }
    return "{\"expert\": " + expert + ", \"resident\": " + resident + "}";
}

std::string report_to_json(const VerifyReport &r, const WeightCatalog &cat, Clock::time_point start, bool uncached) {
    std::map<std::string, Totals> experts, residents;
    const auto &es = cat.expert_store;
    for (const auto &ly : es.layers) {
        auto &t = experts[expert_group_name(ly.group)];
        t.count += (uint64_t)es.experts * es.blocks;
        for (const auto &p : ly.projections) t.raw += p.raw_bf16_bytes * es.experts;
        t.packed += ly.file_size;
        t.exceptions += ly.esc_n;
    }
    for (const auto &entry : cat.resident_store.entries) {
        auto &t = residents[resident_layout_name(entry.layout)];
        t.count++;
        t.raw += entry.raw_bf16_bytes;
        t.packed += entry.packed_bytes;
        t.exceptions += entry.esc_n;
    }
    std::string j = "{\n" + run_fields(cat, start);
    j += "  \"expert_tag\": " + json_escape(es.tag) + ",\n";
    j += "  \"resident_tag\": " + json_escape(cat.resident_store.tag) + ",\n";
    j += "  \"store_bytes\": " + store_bytes_json(cat) + ",\n";
    j += "  \"expert_blocks_by_group\": " + totals_json(experts) + ",\n";
    j += "  \"resident_matrices_by_layout\": " + totals_json(residents) + ",\n";
    j += "  \"mode\": " + json_escape(verify_mode_name(r.mode)) + ",\n";
    j += "  \"uncached_reads\": " + std::string(uncached ? "true" : "false") + ",\n";
    j += "  \"seed\": " + std::to_string(r.seed) + ",\n";
    j += "  \"passed\": " + std::string(r.passed ? "true" : "false") + ",\n";
    j += "  \"all_shards_sha256_verified\": " + std::string(r.all_shards_sha256_verified ? "true" : "false") + ",\n";
    j += "  \"total_expert_layers\": " + std::to_string(r.total_expert_layers) + ",\n";
    j += "  \"total_expert_slots\": " + std::to_string(r.total_expert_slots) + ",\n";
    j += "  \"total_expert_blocks\": " + std::to_string(r.total_expert_blocks) + ",\n";
    j += "  \"expert_blocks_compared\": " + std::to_string(r.expert_blocks_compared) + ",\n";
    j += "  \"expert_packed_bytes_read\": " + std::to_string(r.expert_packed_bytes_read) + ",\n";
    j += "  \"expert_exc_bytes_read\": " + std::to_string(r.expert_exc_bytes_read) + ",\n";
    j += "  \"expert_raw_bytes_compared\": " + std::to_string(r.expert_raw_bytes_compared) + ",\n";
    j += "  \"total_resident_mats\": " + std::to_string(r.total_resident_mats) + ",\n";
    j += "  \"total_resident_skips\": " + std::to_string(r.total_resident_skips) + ",\n";
    j += "  \"resident_mats_compared\": " + std::to_string(r.resident_mats_compared) + ",\n";
    j += "  \"resident_skips_verified\": " + std::to_string(r.resident_skips_verified) + ",\n";
    j += "  \"resident_packed_bytes_read\": " + std::to_string(r.resident_packed_bytes_read) + ",\n";
    j += "  \"resident_raw_bytes_compared\": " + std::to_string(r.resident_raw_bytes_compared) + ",\n";
    j += "  \"peak_scratch_bytes\": " + std::to_string(r.peak_scratch_bytes) + ",\n";

    j += "  \"shard_identities\": [\n";
    for (size_t i = 0; i < r.shard_identities.size(); i++) {
        const auto &s = r.shard_identities[i];
        j += "    {\"name\": " + json_escape(s.name) +
             ", \"size\": " + std::to_string(s.size) +
             ", \"header_crc32c\": " + json_escape(hex8(s.header_crc32c)) +
             ", \"manifest_sha256\": " + json_escape(s.manifest_sha256) +
             ", \"current_sha256\": " + json_escape(s.current_sha256) +
             ", \"evidence\": " + json_escape(identity_evidence_name(s.evidence)) + "}";
        if (i + 1 < r.shard_identities.size()) j += ",";
        j += "\n";
    }
    j += "  ],\n";

    j += "  \"out_of_scope_tensors\": [";
    for (size_t i = 0; i < r.out_of_scope_tensors.size(); i++) {
        if (i) j += ", ";
        j += json_escape(r.out_of_scope_tensors[i]);
    }
    j += "],\n";

    j += "  \"sampled_items\": [";
    for (size_t i = 0; i < r.sampled_items.size(); i++) {
        if (i) j += ", ";
        j += json_escape(r.sampled_items[i]);
    }
    j += "],\n";

    j += "  \"failures\": [\n";
    for (size_t i = 0; i < r.failures.size(); i++) {
        const auto &f = r.failures[i];
        j += "    {\"kind\": " + json_escape(f.kind) +
             ", \"store\": " + json_escape(f.store) +
             ", \"group\": " + json_escape(expert_group_name(f.group)) +
             ", \"group_layer\": " + std::to_string(f.group_layer) +
             ", \"manifest_layer\": " + std::to_string(f.manifest_layer) +
             ", \"expert\": " + std::to_string(f.expert) +
             ", \"projection\": " + std::to_string(f.projection) +
             ", \"tensor_name\": " + json_escape(f.tensor_name) +
             ", \"byte_offset\": " + std::to_string(f.byte_offset) +
             ", \"first_word_index\": " + std::to_string(f.first_word_index) +
             ", \"row\": " + std::to_string(f.row) +
             ", \"col\": " + std::to_string(f.col) +
             ", \"has_word_diff\": " + std::string(f.has_word_diff ? "true" : "false") +
             ", \"expected_word\": " + json_escape(hex4(f.expected_word)) +
             ", \"actual_word\": " + json_escape(hex4(f.actual_word)) +
             ", \"message\": " + json_escape(f.message) + "}";
        if (i + 1 < r.failures.size()) j += ",";
        j += "\n";
    }
    j += "  ]\n}\n";
    return j;
}

int run_preflight(const std::string &ckpt, const ExpectedSpec &spec, const SkipShapes &skip_shapes,
                  const std::string &json_path, Clock::time_point start) {
    WeightCatalog cat;
    auto fail_preflight = [&](const std::string &file, const std::string &field, const std::string &msg) -> int {
        Error e{file, field, msg};
        const std::string formatted = e.format();
        fprintf(stderr, "preflight error: %s\n", formatted.c_str());
        emit_error_json(json_path, "preflight", formatted, file, field, cat.revision);
        return 2;
    };

    Error err;
    StorePaths empty_paths;
    if (!open_catalog(ckpt, empty_paths, spec, cat, err)) {
        const std::string formatted = err.format();
        fprintf(stderr, "preflight error: %s\n", formatted.c_str());
        emit_error_json(json_path, "preflight", formatted, err.file, err.field, cat.revision);
        return 2;
    }

    if (spec.expected_experts != 0 && cat.has_config_experts && cat.config_experts != spec.expected_experts) {
        return fail_preflight("config.json", "num_experts",
                              "config num_experts " + std::to_string(cat.config_experts) +
                                  " != expected " + std::to_string(spec.expected_experts));
    }

    struct statvfs sv;
    uint64_t avail_bytes = 0;
    const std::string ckpt_clean = strip_trailing_slashes(ckpt);
    const size_t slash = ckpt_clean.rfind('/');
    const std::string parent = slash == std::string::npos ? "."
                             : (slash == 0 ? "/" : ckpt_clean.substr(0, slash));
    if (statvfs(parent.c_str(), &sv) == 0) {
        avail_bytes = (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
    }

    uint64_t exp_raw = 0, exp_f11 = 0;
    size_t exp_tensors = 0;
    std::set<std::string> seen_in_scope;
    std::string selected = "[";
    auto record_tensor = [&](const SourceTensorInfo &st, const char *group, const char *layout) {
        if (selected.size() > 1) selected += ", ";
        std::string shape = st.rank == 3 ? std::to_string(st.experts) + ", " : "";
        shape += std::to_string(st.rows) + ", " + std::to_string(st.k);
        selected += "{\"name\": " + json_escape(st.name) + ", \"group\": " + json_escape(group) +
                    ", \"layout\": " + json_escape(layout) + ", \"dtype\": \"BF16\", \"shape\": [" +
                    shape + "], \"raw_bytes\": " + std::to_string(st.nbytes) + "}";
    };
    uint32_t expected_experts = spec.expected_experts != 0 ? spec.expected_experts
                              : (cat.has_config_experts ? cat.config_experts : 0);
    size_t expected_blocks = 0;
    std::vector<std::pair<int32_t, int32_t>> ref_shapes;
    uint32_t main_expected_layers = cat.has_config_layers ? cat.config_layers : 0;

    for (const auto &eg : spec.expert_groups) {
        if (eg.patterns.empty()) {
            return fail_preflight("", "expert_groups", "expert group has no tensor patterns");
        }
        if (expected_blocks == 0) {
            expected_blocks = eg.patterns.size();
            if (!spec.expected_block_shapes.empty() && spec.expected_block_shapes.size() != expected_blocks) {
                return fail_preflight("", "expected_block_shapes",
                                      "expected_block_shapes size does not match expert pattern count");
            }
            ref_shapes.resize(expected_blocks);
        } else if (eg.patterns.size() != expected_blocks) {
            return fail_preflight("", "expert_groups", "expert groups have mismatched pattern counts");
        }

        if (eg.group == ExpertGroup::kMain) {
            if (eg.expected_layers != 0) {
                if (cat.has_config_layers && cat.config_layers != eg.expected_layers) {
                    return fail_preflight("config.json", "num_hidden_layers",
                                          "config num_hidden_layers " + std::to_string(cat.config_layers) +
                                              " != expected " + std::to_string(eg.expected_layers));
                }
                main_expected_layers = eg.expected_layers;
            }
        } else if (eg.group == ExpertGroup::kMtp) {
            if (eg.expected_layers != 0 && cat.has_config_mtp_layers && cat.config_mtp_layers != eg.expected_layers) {
                return fail_preflight("config.json", "mtp_num_hidden_layers",
                                      "config mtp_num_hidden_layers " + std::to_string(cat.config_mtp_layers) +
                                          " != expected " + std::to_string(eg.expected_layers));
            }
        }

        uint32_t group_layers = 0;
        bool seen_gap = false;
        for (int L = 0; L < 4096; L++) {
            int hits = 0;
            for (size_t b = 0; b < eg.patterns.size(); b++) {
                const std::string tn = replace_layer(eg.patterns[b], L);
                auto it = cat.source_tensors.find(tn);
                if (it == cat.source_tensors.end()) continue;
                hits++;
                if (seen_gap) {
                    return fail_preflight("model.safetensors.index.json", "coverage",
                                          std::string("non-contiguous expert layer ") + std::to_string(L) +
                                              " in group " + expert_group_name(eg.group));
                }
                const SourceTensorInfo &st = it->second;
                if (st.dtype != DT_BF16 || st.rank != 3) {
                    return fail_preflight(tn, "dtype", tn + " must be 3-D BF16");
                }
                if (st.experts == 0) {
                    return fail_preflight(tn, "shape", tn + " has zero experts");
                }
                if (expected_experts == 0) {
                    expected_experts = st.experts;
                } else if (st.experts != expected_experts) {
                    return fail_preflight(tn, "experts",
                                          tn + " has " + std::to_string(st.experts) +
                                              " experts, expected " + std::to_string(expected_experts));
                }
                if (!f11::shape_k(st.rows, st.k)) {
                    return fail_preflight(tn, "shape", tn + " has unsupported F11 K shape");
                }
                const std::pair<int32_t, int32_t> blk_shape{st.rows, st.k};
                if (!spec.expected_block_shapes.empty() && spec.expected_block_shapes[b] != blk_shape) {
                    return fail_preflight(tn, "shape",
                                          tn + " shape " + std::to_string(st.rows) + "x" + std::to_string(st.k) +
                                              " != expected " + std::to_string(spec.expected_block_shapes[b].first) +
                                              "x" + std::to_string(spec.expected_block_shapes[b].second));
                }
                if (ref_shapes[b].first == 0) {
                    ref_shapes[b] = blk_shape;
                } else if (ref_shapes[b] != blk_shape) {
                    return fail_preflight(tn, "shape", tn + " block shape differs across layers or groups");
                }
                if (!seen_in_scope.insert(tn).second) {
                    return fail_preflight(tn, "coverage", "duplicate expert tensor coverage: " + tn);
                }
                uint64_t blk_f11 = 0;
                if (!checked_mul_u64((uint64_t)st.experts, f11::expert_block_bytes(st.rows, st.k), blk_f11) ||
                    !checked_add_u64(exp_raw, st.nbytes, exp_raw) ||
                    !checked_add_u64(exp_f11, blk_f11, exp_f11)) {
                    return fail_preflight(tn, "bytes", "expert byte count overflow");
                }
                record_tensor(st, expert_group_name(eg.group), "K");
                exp_tensors++;
            }
            if (hits == 0) {
                seen_gap = true;
            } else if (hits != (int)eg.patterns.size()) {
                return fail_preflight("model.safetensors.index.json", "coverage",
                                      std::string("expert group ") + expert_group_name(eg.group) +
                                          " layer " + std::to_string(L) + " has incomplete projection tensors");
            } else {
                group_layers++;
            }
        }

        if (eg.required && group_layers == 0) {
            return fail_preflight("model.safetensors.index.json", "coverage",
                                  std::string("required expert group ") + expert_group_name(eg.group) + " has 0 layers");
        }
        if (eg.expected_layers != 0 && group_layers != eg.expected_layers) {
            return fail_preflight("model.safetensors.index.json", "coverage",
                                  std::string("expert group ") + expert_group_name(eg.group) + " has " +
                                      std::to_string(group_layers) + " layer(s), expected " +
                                      std::to_string(eg.expected_layers));
        }
        if (eg.group == ExpertGroup::kMain && cat.has_config_layers && group_layers != cat.config_layers) {
            return fail_preflight("model.safetensors.index.json", "coverage",
                                  "main expert layer count " + std::to_string(group_layers) +
                                      " != config num_hidden_layers " + std::to_string(cat.config_layers));
        }
        if (eg.group == ExpertGroup::kMtp && cat.has_config_mtp_layers && group_layers != cat.config_mtp_layers) {
            return fail_preflight("model.safetensors.index.json", "coverage",
                                  "MTP expert layer count " + std::to_string(group_layers) +
                                      " != config mtp_num_hidden_layers " + std::to_string(cat.config_mtp_layers));
        }
    }

    uint64_t res_raw = 0;
    size_t res_tensors = 0, res_skips = 0;
    std::set<std::string> seen_res;
    for (const auto &pat : spec.resident_patterns) {
        const bool fixed = pat.find("{L}") == std::string::npos;
        for (int L = 0; L < (fixed ? 1 : 4096); L++) {
            const std::string tn = replace_layer(pat, L);
            auto it = cat.source_tensors.find(tn);
            if (it == cat.source_tensors.end()) {
                if (fixed) {
                    return fail_preflight("model.safetensors.index.json", "coverage",
                                          "missing required fixed resident tensor " + tn);
                }
                continue;
            }
            if (!fixed && main_expected_layers != 0 && (uint32_t)L >= main_expected_layers) {
                return fail_preflight("model.safetensors.index.json", "coverage",
                                      "resident tensor past expected main layers: " + tn);
            }
            const SourceTensorInfo &st = it->second;
            if (st.dtype != DT_BF16 || st.rank != 2) {
                if (!spec.allow_not_bf16_pass) {
                    return fail_preflight(tn, "dtype", tn + " is not 2-D BF16");
                }
                continue;
            }
            const bool skip = skip_shapes.count({st.rows, st.k}) != 0;
            if (!skip && !f11::shape_ok(st.rows, st.k)) {
                return fail_preflight(tn, "shape", tn + " has unsupported F11 shape");
            }
            if (!seen_res.insert(tn).second) continue;
            if (!seen_in_scope.insert(tn).second) {
                return fail_preflight(tn, "coverage", "tensor appears in both expert and resident patterns: " + tn);
            }
            if (!checked_add_u64(res_raw, st.nbytes, res_raw)) {
                return fail_preflight(tn, "bytes", "resident byte count overflow");
            }
            record_tensor(st, "resident", skip ? "BF16" : (f11::is_w(st.k) ? "W" : "K"));
            res_tensors++;
            if (skip) res_skips++;
        }
    }
    if (!spec.resident_patterns.empty() && res_tensors == res_skips) {
        return fail_preflight("model.safetensors.index.json", "coverage", "no packable BF16 resident tensors");
    }
    const size_t oos_count = cat.source_tensors.size() - seen_in_scope.size();

    bool all_sha = !cat.source_shards.empty();
    for (const auto &sh : cat.source_shards) {
        if (sh.current_sha256.empty()) all_sha = false;
    }

    std::string j = "{\n" + run_fields(cat, start);
    j += "  \"selected_tensors\": " + selected + "],\n";
    j += "  \"resident_skips\": " + std::to_string(res_skips) + ",\n";
    j += "  \"mode\": \"preflight\",\n";
    j += "  \"passed\": true,\n";
    j += "  \"model_type\": " + json_escape(cat.model_type) + ",\n";
    j += "  \"config_crc32c\": " + json_escape(hex8(cat.config_crc32c)) + ",\n";
    j += "  \"all_shards_have_sha256\": " + std::string(all_sha ? "true" : "false") + ",\n";
    j += "  \"expert_tensors\": " + std::to_string(exp_tensors) + ",\n";
    j += "  \"expert_raw_bytes\": " + std::to_string(exp_raw) + ",\n";
    j += "  \"expert_f11_bytes\": " + std::to_string(exp_f11) + ",\n";
    j += "  \"resident_tensors\": " + std::to_string(res_tensors) + ",\n";
    j += "  \"resident_raw_bytes\": " + std::to_string(res_raw) + ",\n";
    j += "  \"out_of_scope_tensors\": " + std::to_string(oos_count) + ",\n";
    j += "  \"available_bytes\": " + std::to_string(avail_bytes) + ",\n";
    j += "  \"shards\": [\n";
    for (size_t i = 0; i < cat.source_shards.size(); i++) {
        const auto &sh = cat.source_shards[i];
        j += "    {\"name\": " + json_escape(sh.name) +
             ", \"size\": " + std::to_string(sh.size) +
             ", \"header_crc32c\": " + json_escape(hex8(sh.header_crc32c)) +
             ", \"sha256\": " + json_escape(sh.current_sha256) + "}";
        if (i + 1 < cat.source_shards.size()) j += ",";
        j += "\n";
    }
    j += "  ]\n}\n";

    fprintf(stderr,
            "preflight: model_type=%s config_crc32c=%s shards=%zu sha256_evidence=%s "
            "experts=(tensors=%zu raw=%.2fMB f11=%.2fMB) resident=(tensors=%zu raw=%.2fMB) "
            "out_of_scope=%zu avail=%.2fGB\n",
            cat.model_type.c_str(), hex8(cat.config_crc32c).c_str(), cat.source_shards.size(),
            all_sha ? "complete" : "missing",
            exp_tensors, exp_raw / 1e6, exp_f11 / 1e6,
            res_tensors, res_raw / 1e6,
            oos_count, avail_bytes / 1e9);

    if (!write_json_text(json_path, j)) {
        fprintf(stderr, "cannot write json report: %s\n", json_path.c_str());
        return 2;
    }
    return 0;
}

void usage() {
    fprintf(stderr,
            "usage: verify --ckpt DIR [--f11 DIR | --no-f11] [--f11res DIR | --no-f11res]\n"
            "              [--mode metadata|sample|full|preflight] [--seed U64] [--uncached]\n"
            "              [--spec registry|production] [--allow-not-bf16-pass]\n"
            "              [--disallow-skip-shapes] [--skip-shape ROWSxK (preflight)] [--json PATH|-]\n"
            "The default spec is production. Use --spec registry for unpinned fixtures.\n"
            "On macOS, --uncached disables file caching and read-ahead for sample or full comparisons.\n");
}

}  // namespace

int main(int argc, char **argv) {
    const auto start = Clock::now();
    SkipShapes skip_shapes;
    std::string ckpt;
    std::string f11_dir;
    std::string f11res_dir;
    bool use_f11 = true;
    bool use_f11res = true;
    bool explicit_f11 = false;
    bool explicit_f11res = false;
    std::string mode_str = "metadata";
    bool uncached = false;
    uint64_t seed = 1;
    std::string spec_str = "production";
    bool allow_not_bf16_pass = false;
    bool disallow_skip_shapes = false;
    std::string json_path;

    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        auto need_val = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", flag);
                exit(2);
            }
            return argv[++i];
        };
        if (arg == "--ckpt") {
            ckpt = need_val("--ckpt");
            if (ckpt.empty()) {
                fprintf(stderr, "invalid --ckpt: path must not be empty\n");
                return 2;
            }
        } else if (arg == "--f11") {
            f11_dir = need_val("--f11");
            if (f11_dir.empty()) {
                fprintf(stderr, "invalid --f11: path must not be empty\n");
                return 2;
            }
            explicit_f11 = true;
            use_f11 = true;
        } else if (arg == "--no-f11") use_f11 = false;
        else if (arg == "--f11res") {
            f11res_dir = need_val("--f11res");
            if (f11res_dir.empty()) {
                fprintf(stderr, "invalid --f11res: path must not be empty\n");
                return 2;
            }
            explicit_f11res = true;
            use_f11res = true;
        } else if (arg == "--no-f11res") use_f11res = false;
        else if (arg == "--mode") mode_str = need_val("--mode");
        else if (arg == "--uncached") uncached = true;
        else if (arg == "--seed") {
            const std::string sv = need_val("--seed");
            if (!parse_u64_strict(sv, seed)) {
                fprintf(stderr, "invalid --seed: %s\n", sv.c_str());
                return 2;
            }
        }
        else if (arg == "--spec") spec_str = need_val("--spec");
        else if (arg == "--allow-not-bf16-pass") allow_not_bf16_pass = true;
        else if (arg == "--disallow-skip-shapes") disallow_skip_shapes = true;
        else if (arg == "--skip-shape") {
            const std::string dims = need_val("--skip-shape");
            const size_t x = dims.find('x');
            uint64_t rows = 0, k = 0;
            if (x == std::string::npos || !parse_u64_strict(dims.substr(0, x), rows) ||
                !parse_u64_strict(dims.substr(x + 1), k) || !rows || !k || rows > INT32_MAX || k > INT32_MAX ||
                dims != std::to_string(rows) + "x" + std::to_string(k)) {
                fprintf(stderr, "invalid --skip-shape: %s\n", dims.c_str());
                return 2;
            }
            skip_shapes.emplace(rows, k);
        }
        else if (arg == "--json") {
            json_path = need_val("--json");
            if (json_path.empty()) {
                fprintf(stderr, "invalid --json: path must not be empty\n");
                return 2;
            }
        }
        else if (arg == "-h" || arg == "--help") { usage(); return 0; }
        else {
            fprintf(stderr, "unknown option: %s\n", arg.c_str());
            usage();
            return 2;
        }
    }

    if (ckpt.empty()) {
        usage();
        return 2;
    }

    ExpectedSpec spec = (spec_str == "production") ? qwen4_moe_production_spec()
                      : (spec_str == "registry")   ? qwen4_moe_registry_spec()
                                                   : (fprintf(stderr, "unknown --spec: %s\n", spec_str.c_str()), exit(2), ExpectedSpec{});
    spec.allow_not_bf16_pass = allow_not_bf16_pass;
    spec.allow_skip_shapes = !disallow_skip_shapes;

    if (!skip_shapes.empty() && (mode_str != "preflight" || disallow_skip_shapes)) {
        fprintf(stderr, "--skip-shape requires preflight with skip shapes enabled\n");
        return 2;
    }
    if (uncached && mode_str != "sample" && mode_str != "full") {
        fprintf(stderr, "--uncached requires --mode sample or full\n");
        return 2;
    }
#if !defined(__APPLE__)
    if (uncached) {
        fprintf(stderr, "--uncached requires macOS\n");
        return 2;
    }
#endif
    if (mode_str == "preflight") {
        return run_preflight(ckpt, spec, skip_shapes, json_path, start);
    }

    VerifyMode mode = VerifyMode::kMetadata;
    if (mode_str == "metadata") mode = VerifyMode::kMetadata;
    else if (mode_str == "sample") mode = VerifyMode::kSample;
    else if (mode_str == "full") mode = VerifyMode::kFull;
    else {
        fprintf(stderr, "unknown --mode: %s\n", mode_str.c_str());
        return 2;
    }

    const std::string ckpt_clean = strip_trailing_slashes(ckpt);
    StorePaths paths;
    if (use_f11) paths.expert_dir = explicit_f11 ? f11_dir : ckpt_clean + ".f11";
    if (use_f11res) paths.resident_dir = explicit_f11res ? f11res_dir : ckpt_clean + ".f11res";

    if (paths.expert_dir.empty() && paths.resident_dir.empty()) {
        const std::string msg = "at least one store (--f11 or --f11res) must be enabled";
        fprintf(stderr, "verify error: %s\n", msg.c_str());
        emit_error_json(json_path, mode_str, msg, "", "stores");
        return 2;
    }

    std::unique_ptr<WeightStore> store;
    Error err;
    CheckpointRevision revision;
    if (!WeightStore::open(ckpt, paths, spec, store, err, &revision) ||
        (uncached && !store->use_uncached_reads(err))) {
        const std::string formatted = err.format();
        fprintf(stderr, "verify open failed: %s\n", formatted.c_str());
        emit_error_json(json_path, mode_str, formatted, err.file, err.field, revision);
        return 2;
    }

    VerifyReport report;
    const bool ok = store->verify(mode, seed, report);

    fprintf(stderr,
            "verify [%s]: passed=%s expert_blocks=%llu/%llu resident_mats=%llu/%llu "
            "resident_skips=%llu/%llu sha256_verified=%s peak_scratch=%llu\n",
            verify_mode_name(mode), ok ? "true" : "false",
            (unsigned long long)report.expert_blocks_compared, (unsigned long long)report.total_expert_blocks,
            (unsigned long long)report.resident_mats_compared, (unsigned long long)report.total_resident_mats,
            (unsigned long long)report.resident_skips_verified, (unsigned long long)report.total_resident_skips,
            report.all_shards_sha256_verified ? "true" : "false",
            (unsigned long long)report.peak_scratch_bytes);
    for (const auto &f : report.failures) {
        fprintf(stderr, "  FAILURE [%s]: %s\n", f.kind.c_str(), f.message.c_str());
    }

    if (!json_path.empty() && !write_json_text(json_path, report_to_json(report, store->catalog(), start, uncached))) {
        fprintf(stderr, "cannot write json report: %s\n", json_path.c_str());
        return 2;
    }

    return ok ? 0 : 1;
}
