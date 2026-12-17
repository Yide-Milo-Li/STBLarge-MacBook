#pragma once

// The selection workload is built from the checkpoint. The archived sweep is a
// route oracle only. It cannot qualify a build for timing (see selection_eval.h).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "core/crc32c.h"
#include "json_strict.h"
#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "safetensors.h"
#include "selection_contract.h"

namespace stbl::metal::compute::selection {

namespace qwen = stbl::models::qwen4_moe::metal;
constexpr uint32_t kRanks = qwen::kQwen4RoutedShape.top_k;
constexpr uint32_t kMainLayers = 40;
constexpr uint64_t kPackedStride = kGateUpPackedBytes + kDownPackedBytes;
constexpr uint64_t kGateUpRawBytes = 2ull * kGateUpRows * kGateUpK;
constexpr uint64_t kRawStride = kGateUpRawBytes + 2ull * kDownRows * kDownK;
constexpr const char *kRouteArchiveSha256 = "d77e2b340f822fa7cfe92d713c68a1d786491524b02c12dad11227712bee69ad";
static_assert(kSelectionGroups * kRanks == kSelectionSlots && kGateUpRows == 2 * kDownK);

struct SelectionSlot {
    uint32_t physical = 0;
    weights::ExpertDescriptor expert;
    std::vector<uint16_t> down_input;  // Isolated down only. Chains compute their own.

    uint64_t packed_offset(unsigned p) const {
        return physical * kPackedStride + expert.projections[p].relative_offset;
    }
    uint64_t bf16_offset(unsigned p) const { return physical * kRawStride + (p ? kGateUpRawBytes : 0); }
};

struct SelectionGroup {
    uint32_t layer = 0;
    uint32_t input = 0;
    uint64_t input_seed = 0;
    std::vector<uint16_t> x;
    qwen::RouteSelection routes;
    std::array<SelectionSlot, kRanks> slots;
};

using SelectionManifest = std::vector<SelectionGroup>;

inline std::string route_label(const SelectionGroup &g) {
    return "main L" + std::to_string(g.layer) + " input " + std::to_string(g.input);
}

// Both inputs use the same production router. Stop at the eighth disjoint
// second input, retaining the first forty groups in layer order.
template <typename Router> std::string choose_groups(const Router &router, SelectionManifest &groups) {
    groups.clear();
    for (uint32_t input = 0; input < 2; ++input) {
        for (uint32_t layer = 0; layer < kMainLayers && groups.size() < kSelectionGroups; ++layer) {
            SelectionGroup g;
            g.layer = layer;
            g.input = input;
            g.input_seed = fixtures::sublayer_input_seed(1, layer, input);
            g.x = make_dense_bf16_vec(kGateUpK, g.input_seed, 1.0f);
            const std::string err = router(g);
            if (!err.empty()) return route_label(g) + ": " + err;
            if (g.routes.top_k != kRanks) return route_label(g) + ": expected eight routes";
            std::set<uint32_t> ids;
            bool overlap = false;
            for (uint32_t rank = 0; rank < kRanks; ++rank) {
                const auto id = g.routes.expert_ids[rank];
                if (id >= qwen::kQwen4RoutedShape.num_experts || !ids.insert(id).second ||
                    !std::isfinite(g.routes.weights[rank]) || g.routes.weights[rank] < 0) {
                    return route_label(g) + ": invalid route at rank " + std::to_string(rank);
                }
                if (input) {
                    const auto &first = groups[layer].routes.expert_ids;
                    overlap |= std::find(first, first + kRanks, id) != first + kRanks;
                }
                // 101 is coprime to 384. Slot order differs from rank order
                // without depending on a platform's shuffle implementation.
                g.slots[rank].physical = (101 * (groups.size() * kRanks + rank) + 17) % kSelectionSlots;
            }
            if (!overlap) groups.push_back(std::move(g));
        }
    }
    return groups.size() == kSelectionGroups ? "" : "fewer than eight disjoint second inputs";
}

inline std::string checkpoint_routes(const weights::WeightStore &store, SelectionGroup &g) {
    const auto &shape = qwen::kQwen4RoutedShape;
    const std::string name = "model.language_model.layers." + std::to_string(g.layer) + ".mlp.gate.weight";
    weights::SourceTensorDescriptor src;
    weights::Error we;
    if (!store.locate_source(name, src, we)) return we.format();
    std::vector<uint16_t> matrix(shape.num_experts * shape.hidden), logits(shape.num_experts);
    if (src.dtype != DT_BF16 || src.rank != 2 || src.rows != int32_t(shape.num_experts) || src.k != shape.hidden ||
        src.source_range.length != matrix.size() * 2)
        return "wrong router shape or dtype";
    if (!store.read_into(src.source_range, reinterpret_cast<uint8_t *>(matrix.data()), matrix.size() * 2, we)) {
        return we.format();
    }
    gemv_bf16_ref(matrix.data(), src.rows, src.k, g.x.data(), nullptr, logits.data());
    ComputeError ce;
    if (!qwen::select_routes(logits.data(), shape, g.routes, nullptr, ce)) return ce.format();
    return "";
}

inline std::string hex_word(uint64_t word, int width) {
    char buf[19];
    snprintf(buf, sizeof buf, "0x%0*llx", width, static_cast<unsigned long long>(word));
    return buf;
}

inline std::string check_archived_routes(const SelectionManifest &groups, const std::string &archive) {
    if (report::sha256_hex(archive) != kRouteArchiveSha256) return "unexpected Phase 2.6 route archive SHA-256";
    json_strict::JsonValue root;
    std::string error;
    if (!json_strict::parse(archive, root, error)) return error;
    const auto *rows = root.find("sublayers");
    if (!rows || rows->arr_val.size() != 2 * kMainLayers || groups.size() != kSelectionGroups) {
        return "incomplete route comparison";
    }
    for (const auto &g : groups) {
        if (g.layer >= kMainLayers || g.input > 1) return "invalid route key";
        const auto &row = rows->arr_val[g.layer * 2 + g.input];
        const auto *ids = row.find("expert_ids"), *bits = row.find("weight_f32_bits"), *seed = row.find("input_seed");
        if (!seed || seed->str_val != hex_word(g.input_seed, 16) || !ids || !bits || ids->arr_val.size() != kRanks ||
            bits->arr_val.size() != kRanks) {
            return route_label(g) + ": route reference mismatch";
        }
        for (uint32_t r = 0; r < kRanks; ++r) {
            uint64_t id;
            if (!ids->arr_val[r].get_u64(id) || id != g.routes.expert_ids[r] ||
                bits->arr_val[r].str_val != hex_word(f32_bits(g.routes.weights[r]), 8)) {
                return route_label(g) + " rank " + std::to_string(r) + ": expert ID or FP32 route weight drift";
            }
        }
    }
    return "";
}

// This also proves that physical slots are a one-to-one index of distinct
// packed ranges. Only after this check may the distance audit use that index.
inline std::string check_placement(const SelectionManifest &groups) {
    if (groups.size() != kSelectionGroups) return "expected 48 groups of eight slots";
    std::set<std::pair<uint32_t, uint32_t>> keys;
    std::set<std::pair<weights::FileId, uint64_t>> sources;
    std::array<bool, kSelectionSlots> used{};
    for (size_t i = 0; i < groups.size(); ++i) {
        const auto &g = groups[i];
        if (g.routes.top_k != kRanks || g.layer >= kMainLayers || g.input != (i >= kMainLayers) ||
            (i < kMainLayers ? g.layer != i : i > kMainLayers && g.layer <= groups[i - 1].layer) ||
            g.input_seed != fixtures::sublayer_input_seed(1, g.layer, g.input))
            return "unexpected group order or seed";
        for (uint32_t r = 0; r < kRanks; ++r) {
            const auto &s = g.slots[r];
            const auto &d = s.expert;
            if (d.group != weights::ExpertGroup::kMain || d.group_layer != g.layer ||
                d.expert != g.routes.expert_ids[r] || d.expert >= qwen::kQwen4RoutedShape.num_experts ||
                !keys.emplace(g.layer, d.expert).second) {
                return route_label(g) + ": duplicate or incorrect expert key";
            }
            if (s.physical >= used.size() || used[s.physical]) return "aliased or out-of-range physical slot";
            used[s.physical] = true;
            if (d.projections.size() != 2 || d.slot_range.length != kPackedStride ||
                d.slot_range.file_id == weights::kInvalidFileId || d.slot_range.offset != d.expert * kPackedStride ||
                !sources.emplace(d.slot_range.file_id, d.slot_range.offset).second) {
                return route_label(g) + ": invalid or aliased store slot";
            }
            for (unsigned p = 0; p < 2; ++p) {
                const auto &a = d.projections[p];
                if (a.projection_index != p || a.rows != (p ? kDownRows : kGateUpRows) ||
                    a.k != (p ? kDownK : kGateUpK) || a.packed_bytes != (p ? kDownPackedBytes : kGateUpPackedBytes) ||
                    a.relative_offset != (p ? kGateUpPackedBytes : 0) || a.raw_bf16_bytes != 2ull * a.rows * a.k ||
                    a.source_range.length != a.raw_bf16_bytes || a.packed_range.length != a.packed_bytes ||
                    a.packed_range.file_id != d.slot_range.file_id ||
                    a.packed_range.offset != d.slot_range.offset + a.relative_offset) {
                    return route_label(g) + ": invalid or overlapping projection ranges";
                }
            }
        }
    }
    return "";
}

inline uint32_t input_crc(const std::vector<uint16_t> &x) {
    return stblcrc::crc32c(0, x.data(), x.size() * sizeof(uint16_t));
}

// The host control uses the same BF16 rounding points as the routed chain.
// A generated pool must repeat this step with that pool's own BF16 gate/up.
inline std::string prepare_down_input(const std::vector<uint16_t> &gate_up, const std::vector<uint16_t> &x,
                                      std::vector<uint16_t> &mid) {
    if (gate_up.size() != kGateUpRawBytes / 2 || x.size() != kGateUpK) return "bad BF16 control shape";
    std::array<uint16_t, kGateUpRows> y;
    gemv_bf16_ref(gate_up.data(), kGateUpRows, kGateUpK, x.data(), nullptr, y.data());
    if (!std::all_of(y.begin(), y.end(), bf16_is_finite)) return "nonfinite BF16 gate/up result";
    mid.resize(kDownK);
    swiglu_bf16_ref(y.data(), kDownK, mid.data(), nullptr, nullptr);
    return std::all_of(mid.begin(), mid.end(), bf16_is_finite) ? "" : "nonfinite BF16 down input";
}

template <typename Bf16Control>
std::string build_selection_manifest(const weights::WeightStore &store, const std::string &archive,
                                     SelectionManifest &groups, const Bf16Control &control) {
    std::string err = choose_groups([&](SelectionGroup &g) { return checkpoint_routes(store, g); }, groups);
    if (!err.empty()) return err;
    err = check_archived_routes(groups, archive);
    if (!err.empty()) return err;
    weights::Error we;
    for (auto &g : groups) {
        for (uint32_t r = 0; r < kRanks; ++r) {
            if (!store.locate_expert(weights::ExpertGroup::kMain, g.layer, g.routes.expert_ids[r], g.slots[r].expert,
                                     we)) {
                return we.format();
            }
        }
    }
    err = check_placement(groups);
    if (!err.empty()) return err;
    std::vector<uint16_t> gate_up(kGateUpRawBytes / 2);
    for (auto &g : groups) {
        for (auto &s : g.slots) {
            const auto &proj = s.expert.projections[0];
            if (!store.read_into(proj.source_range, reinterpret_cast<uint8_t *>(gate_up.data()), kGateUpRawBytes, we)) {
                return we.format();
            }
            if (input_crc(gate_up) != proj.crc_orig) return route_label(g) + ": gate/up source CRC mismatch";
            err = control(gate_up, g.x, s.down_input);
            if (!err.empty()) return route_label(g) + " expert " + std::to_string(s.expert.expert) + ": " + err;
        }
    }
    return "";
}

inline std::string groups_json(const SelectionManifest &groups) {
    std::ostringstream js;
    js << "[";
    for (size_t i = 0; i < groups.size(); ++i) {
        const auto &g = groups[i];
        js << (i ? "," : "") << "{\"group\":\"main\",\"layer\":" << g.layer << ",\"input\":" << g.input
           << ",\"input_seed\":\"" << hex_word(g.input_seed, 16) << "\",\"input_crc32c\":" << input_crc(g.x)
           << ",\"slots\":[";
        for (uint32_t r = 0; r < kRanks; ++r) {
            const auto &s = g.slots[r];
            js << (r ? "," : "") << "{\"rank\":" << r << ",\"expert_id\":" << s.expert.expert
               << ",\"weight_f32_bits\":\"" << hex_word(f32_bits(g.routes.weights[r]), 8)
               << "\",\"physical_slot\":" << s.physical << ",\"down_input_crc32c\":" << input_crc(s.down_input);
            for (unsigned p = 0; p < 2; ++p) {
                const auto &d = s.expert.projections[p];
                js << (p ? ",\"down\":" : ",\"gate_up\":") << "{\"packed_offset\":" << s.packed_offset(p)
                   << ",\"bf16_offset\":" << s.bf16_offset(p) << ",\"store_offset\":" << d.packed_range.offset
                   << ",\"packed_bytes\":" << d.packed_bytes << ",\"exception_offset\":" << d.exception_range.offset
                   << ",\"exception_bytes\":" << d.exception_range.length << ",\"crc_block\":" << d.crc_block
                   << ",\"crc_orig\":" << d.crc_orig << "}";
            }
            js << "}";
        }
        js << "]}";
    }
    js << "]";
    return js.str();
}

}  // namespace stbl::metal::compute::selection
