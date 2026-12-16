// Scans the row records of every expert projection in an F11 store and reports how many
// exception words each 4-row SIMD-group spans, which is what decides a kernel's staging
// capacity. Reads only index data and the 16-byte row records, never the packed values, and
// needs no Metal. Phase 2.3 uses it to reproduce the planning scan before any capacity is tuned.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "metal/weights/catalog.h"
#include "metal/weights/store.h"
#include "report.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::metal::weights;

constexpr size_t kStages = sizeof(kF11StageWordChoices) / sizeof(kF11StageWordChoices[0]);

// One projection kind of one expert group, over all its layers and experts.
struct KindStats {
    std::string group;
    uint32_t projection = 0;
    int32_t rows = 0;
    int32_t k = 0;
    uint64_t projections = 0;
    uint64_t groups = 0;
    uint64_t values = 0;
    uint64_t exceptions = 0;
    // Words under the global list (starts as stored) and under a per-projection bounded
    // window (starts minus the projection's first exception). They differ by alignment only.
    uint32_t max_words_global = 0;
    uint32_t max_words_bounded = 0;
    uint64_t above_global[kStages] = {};   // groups needing more than kF11StageWordChoices[i]
    uint64_t above_bounded[kStages] = {};
};

// The planning scan of the pinned Qwen4-35B-A3B store (global starts), from the Phase 2 plan.
struct Expected {
    const char *group;
    uint32_t projection;
    uint64_t groups;            // 0: not stated in the plan
    uint32_t max_words;
    double rate_percent;        // < 0: not stated
    uint32_t stage;             // a capacity the plan gives a count for, 0: none
    uint64_t above_stage;
    uint32_t stage2;
    uint64_t above_stage2;
};
const Expected kPlanningScan[] = {
    {"main", 0, 2621440ull, 119u, 2.8988, 128u, 0ull, 96u, 105ull},
    {"main", 1, 5242880ull, 38u, 2.7069, 64u, 0ull, 32u, 16ull},
    {"mtp", 0, 0ull, 107u, -1.0, 0u, 0ull, 0u, 0ull},
    {"mtp", 1, 0ull, 29u, -1.0, 0u, 0ull, 0u, 0ull},
};

size_t stage_index(uint32_t stage_words) {
    for (size_t i = 0; i < kStages; ++i) {
        if (kF11StageWordChoices[i] == stage_words) return i;
    }
    return kStages;
}

}  // namespace

int main(int argc, char **argv) {
    std::string ckpt, f11, f11res, json_path, runs_dir;
    bool check_expected = true;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt = argv[++i];
        else if (strcmp(argv[i], "--f11") == 0 && i + 1 < argc) f11 = argv[++i];
        else if (strcmp(argv[i], "--f11res") == 0 && i + 1 < argc) f11res = argv[++i];
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (strcmp(argv[i], "--runs-dir") == 0 && i + 1 < argc) runs_dir = argv[++i];
        else if (strcmp(argv[i], "--no-expect") == 0) check_expected = false;
    }

    RunHeader header;
    header.kind = "f11_stage_scan";
    header.run_id = make_run_id();
    header.started_utc = utc_now_iso();
#ifdef STBL_REPO_REVISION
    header.repo_revision = STBL_REPO_REVISION;
#else
    header.repo_revision = "unknown";
#endif
    const std::string report_name = "phase2-stage-scan.json";

    PathRedactor redact;
    redact.add(ckpt, "<ckpt>");
    redact.add(f11, "<f11>");
    redact.add(f11res, "<f11res>");
    redact.add(json_path, "<json>");
    redact.add(runs_dir, "<runs-dir>");
    if (const char *home = getenv("HOME")) redact.add(home, "<home>");

    auto fail_run = [&](const char *stage, const std::string &field, const std::string &message, int code) -> int {
        fprintf(stderr, "FAIL [%s]: %s\n", stage, message.c_str());
        write_run_reports(json_path, runs_dir, header.run_id, report_name,
                          failure_report_json(header, stage, field, redact.apply(message)));
        return code;
    };

    if (ckpt.empty() || f11.empty() || f11res.empty()) {
        return fail_run("usage", "", "usage: stage_scan --ckpt DIR --f11 DIR --f11res DIR [--no-expect]", 2);
    }

    std::unique_ptr<WeightStore> store;
    Error werr;
    const ExpectedSpec spec = qwen4_moe_production_spec();
    if (!WeightStore::open(ckpt, StorePaths{f11, f11res}, spec, store, werr) || !store) {
        return fail_run("weight_store_open", werr.field, "WeightStore::open failed: " + werr.format(), 1);
    }
    const auto &es = store->catalog().expert_store;

    std::vector<KindStats> kinds;
    std::vector<uint8_t> records;
    std::vector<uint32_t> words_global, words_bounded;
    uint64_t slots = 0;
    for (const auto &grp : es.groups) {
        for (uint32_t layer = 0; layer < grp.layer_count; ++layer) {
            for (uint32_t expert = 0; expert < es.experts; ++expert) {
                ExpertDescriptor desc;
                if (!store->locate_expert(grp.group, layer, expert, desc, werr)) {
                    return fail_run("locate_expert", werr.field, "locate_expert failed: " + werr.format(), 1);
                }
                ++slots;
                for (const auto &p : desc.projections) {
                    KindStats *ks = nullptr;
                    for (auto &cand : kinds) {
                        if (cand.group == expert_group_name(grp.group) && cand.projection == p.projection_index) {
                            ks = &cand;
                        }
                    }
                    if (!ks) {
                        kinds.emplace_back();
                        ks = &kinds.back();
                        ks->group = expert_group_name(grp.group);
                        ks->projection = p.projection_index;
                        ks->rows = p.rows;
                        ks->k = p.k;
                    }
                    if (p.rows != ks->rows || p.k != ks->k || !f11::shape_k(p.rows, p.k) || (p.k % f11::kSegVals) != 0) {
                        return fail_run("shape", "", "projection shape differs within a group or is not K with k % 512 == 0", 1);
                    }
                    const uint64_t rec_bytes = static_cast<uint64_t>(p.rows) * f11::kRecK;
                    records.resize(rec_bytes);
                    const ByteRange rec_range{p.packed_range.file_id,
                                              p.packed_range.offset + f11::dense_bytes_k(p.rows, p.k), rec_bytes};
                    if (!store->read_into(rec_range, records.data(), records.size(), werr)) {
                        return fail_run("read_records", werr.field, "reading row records failed: " + werr.format(), 1);
                    }
                    ComputeError cerr;
                    if (!f11_k_group_stage_words(records.data(), p.rows, 0ull, words_global, cerr) ||
                        !f11_k_group_stage_words(records.data(), p.rows, p.exception_range.offset, words_bounded, cerr)) {
                        return fail_run("stage_words", cerr.field,
                                        std::string(expert_group_name(grp.group)) + " L" + std::to_string(layer) +
                                            " E" + std::to_string(expert) + ": " + cerr.format(),
                                        1);
                    }
                    ks->projections += 1;
                    ks->groups += words_global.size();
                    ks->values += static_cast<uint64_t>(p.rows) * static_cast<uint64_t>(p.k);
                    ks->exceptions += p.exception_range.length;
                    for (size_t g = 0; g < words_global.size(); ++g) {
                        if (words_global[g] > ks->max_words_global) ks->max_words_global = words_global[g];
                        if (words_bounded[g] > ks->max_words_bounded) ks->max_words_bounded = words_bounded[g];
                        for (size_t si = 0; si < kStages; ++si) {
                            if (words_global[g] > kF11StageWordChoices[si]) ++ks->above_global[si];
                            if (words_bounded[g] > kF11StageWordChoices[si]) ++ks->above_bounded[si];
                        }
                    }
                }
            }
        }
    }

    // Compare with the planning scan, value by value.
    std::vector<std::string> mismatches;
    if (check_expected) {
        for (const auto &e : kPlanningScan) {
            const KindStats *ks = nullptr;
            for (const auto &cand : kinds) {
                if (cand.group == e.group && cand.projection == e.projection) ks = &cand;
            }
            const std::string who = std::string(e.group) + " projection " + std::to_string(e.projection);
            if (!ks) {
                mismatches.push_back(who + ": not present in the store");
                continue;
            }
            if (e.groups != 0 && ks->groups != e.groups) {
                mismatches.push_back(who + ": groups " + std::to_string(ks->groups) + ", plan " + std::to_string(e.groups));
            }
            if (ks->max_words_global != e.max_words) {
                mismatches.push_back(who + ": max words " + std::to_string(ks->max_words_global) + ", plan " +
                                     std::to_string(e.max_words));
            }
            if (e.rate_percent >= 0.0) {
                const double rate = 100.0 * static_cast<double>(ks->exceptions) / static_cast<double>(ks->values);
                if (rate < e.rate_percent - 0.00006 || rate > e.rate_percent + 0.00006) {
                    char buf[96];
                    snprintf(buf, sizeof buf, ": exception rate %.4f%%, plan %.4f%%", rate, e.rate_percent);
                    mismatches.push_back(who + buf);
                }
            }
            const uint32_t stages[2] = {e.stage, e.stage2};
            const uint64_t above[2] = {e.above_stage, e.above_stage2};
            for (int i = 0; i < 2; ++i) {
                if (stages[i] == 0) continue;
                const size_t si = stage_index(stages[i]);
                if (si == kStages || ks->above_global[si] != above[i]) {
                    mismatches.push_back(who + ": groups above " + std::to_string(stages[i]) + " words " +
                                         (si == kStages ? std::string("n/a") : std::to_string(ks->above_global[si])) +
                                         ", plan " + std::to_string(above[i]));
                }
            }
        }
    }
    const bool passed = mismatches.empty();

    printf("F11 stage scan: %llu slots\n", (unsigned long long)slots);
    for (const auto &ks : kinds) {
        printf("  %s projection %u [%dx%d]: projections=%llu groups=%llu exception_rate=%.4f%% "
               "max_words global=%u bounded=%u\n",
               ks.group.c_str(), ks.projection, ks.rows, ks.k, (unsigned long long)ks.projections,
               (unsigned long long)ks.groups,
               100.0 * static_cast<double>(ks.exceptions) / static_cast<double>(ks.values),
               ks.max_words_global, ks.max_words_bounded);
        printf("    groups above a stage of N words (global/bounded):");
        for (size_t si = 0; si < kStages; ++si) {
            if (kF11StageWordChoices[si] == 0) continue;
            printf(" %u:%llu/%llu", kF11StageWordChoices[si], (unsigned long long)ks.above_global[si],
                   (unsigned long long)ks.above_bounded[si]);
        }
        printf("\n");
    }

    std::ostringstream js;
    js << header_json(header, passed);
    js << "  \"error\": null,\n";
    js << "  \"expected_revision\": " << json_escape(spec.expected_revision) << ",\n";
    js << "  \"expert_tag\": " << json_escape(es.tag) << ",\n";
    js << "  \"slots\": " << slots << ",\n";
    js << "  \"logical_exception_bytes\": " << es.esc_total << ",\n";
    js << "  \"compared_with_planning_scan\": " << (check_expected ? "true" : "false") << ",\n";
    js << "  \"planning_scan_mismatches\": [";
    for (size_t i = 0; i < mismatches.size(); ++i) js << (i ? ", " : "") << json_escape(mismatches[i]);
    js << "],\n";
    js << "  \"projection_kinds\": [\n";
    for (size_t i = 0; i < kinds.size(); ++i) {
        const auto &ks = kinds[i];
        js << "    {\"group\": " << json_escape(ks.group) << ", \"projection\": " << ks.projection
           << ", \"rows\": " << ks.rows << ", \"k\": " << ks.k << ", \"projections\": " << ks.projections
           << ", \"groups\": " << ks.groups << ", \"values\": " << ks.values << ", \"exceptions\": " << ks.exceptions
           << ", \"exception_rate\": " << json_f64_sci(static_cast<double>(ks.exceptions) / static_cast<double>(ks.values))
           << ", \"max_words_global\": " << ks.max_words_global << ", \"max_words_bounded\": " << ks.max_words_bounded
           << ", \"groups_above_stage\": [";
        bool first = true;
        for (size_t si = 0; si < kStages; ++si) {
            if (kF11StageWordChoices[si] == 0) continue;
            js << (first ? "" : ", ") << "{\"stage_words\": " << kF11StageWordChoices[si]
               << ", \"global\": " << ks.above_global[si] << ", \"bounded\": " << ks.above_bounded[si] << "}";
            first = false;
        }
        js << "]}" << (i + 1 < kinds.size() ? "," : "") << "\n";
    }
    js << "  ]\n";
    js << "}\n";
    if (!write_run_reports(json_path, runs_dir, header.run_id, report_name, js.str())) {
        return 1;
    }

    if (!passed) {
        for (const auto &m : mismatches) fprintf(stderr, "MISMATCH: %s\n", m.c_str());
        fprintf(stderr, "stage_scan: FAILED (%zu value(s) differ from the planning scan)\n", mismatches.size());
        return 1;
    }
    printf("stage_scan: PASS (%s)\n", check_expected ? "matches the planning scan" : "no expectation checked");
    return 0;
}
