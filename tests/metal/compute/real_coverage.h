#pragma once

// What the Phase 2.6 sweep of the pinned checkpoint has to visit, and a ledger that shows it
// did. The targets come from the expert store's catalog. The ledger only collects what a walk
// reports; every check is made when it is closed, against totals stated before the walk. None of
// this needs a device or a checkpoint, so it is tested on built catalogs.

#include <stdint.h>

#include <algorithm>
#include <string>
#include <vector>

#include "metal/compute/types.h"
#include "metal/weights/catalog.h"
#include "metal/weights/store.h"
#include "f11_fixtures.h"

namespace stbl::metal::compute::fixtures {

// One expert slot of the store.
struct SweepTarget {
    weights::ExpertGroup group = weights::ExpertGroup::kMain;
    uint32_t layer = 0;  // within the group
    uint32_t expert = 0;
};

inline bool operator==(const SweepTarget &a, const SweepTarget &b) {
    return a.group == b.group && a.layer == b.layer && a.expert == b.expert;
}

inline std::string target_name(const SweepTarget &t) {
    return std::string(weights::expert_group_name(t.group)) + " L" + std::to_string(t.layer) + " E" +
           std::to_string(t.expert);
}

// Every slot once, in store order: the layers as the manifest lists them, each with its experts
// ascending. The exception ranges ascend in this order too.
inline std::vector<SweepTarget> enumerate_sweep_targets(const weights::ExpertStoreCatalog &es) {
    std::vector<SweepTarget> out;
    out.reserve(es.layers.size() * es.experts);
    for (const auto &layer : es.layers) {
        for (uint32_t expert = 0; expert < es.experts; ++expert) {
            out.push_back({layer.group, layer.group_layer, expert});
        }
    }
    return out;
}

// ---------------------------------------------------------------- the smoke set

// The main layers the smoke run takes its slots and its sublayers from.
constexpr uint32_t kSmokeMainLayers[] = {0, 2, 26, 39};

// The main slot with the most exceptions among the projections of one shape. Within a shape the
// most exceptions is the highest exception rate.
struct HighestRateSlot {
    uint32_t projection = 0;  // index within the slot
    int32_t rows = 0;
    int32_t k = 0;
    SweepTarget target;
    uint64_t exceptions = 0;
};

struct SmokeSelection {
    std::vector<SweepTarget> targets;           // each slot once
    std::vector<HighestRateSlot> highest_rate;  // one per projection shape of the main group
};

// The first and the last expert of the smoke main layers and of MTP layer 0, then the
// highest-rate main slot of each projection shape. Among slots with equal counts the first in
// store order is taken. A slot that qualifies twice is listed once.
inline bool select_smoke_targets(const weights::ExpertStoreCatalog &es, SmokeSelection &out, std::string &err) {
    using weights::ExpertGroup;
    out = SmokeSelection{};
    err.clear();
    if (es.experts == 0 || es.blocks == 0) {
        err = "the expert store has no slots";
        return false;
    }
    if (es.index_entries.size() != es.layers.size() * es.experts * es.blocks) {
        err = "the expert store's index does not hold one entry per projection";
        return false;
    }
    for (const auto &layer : es.layers) {
        if (layer.projections.size() != es.blocks) {
            err = std::string(weights::expert_group_name(layer.group)) + " layer " +
                  std::to_string(layer.group_layer) + " does not list one projection per block";
            return false;
        }
    }

    const auto add = [&out](const SweepTarget &t) {
        if (std::find(out.targets.begin(), out.targets.end(), t) == out.targets.end()) out.targets.push_back(t);
    };
    const auto add_ends_of_layer = [&](ExpertGroup group, uint32_t layer) {
        for (const auto &lc : es.layers) {
            if (lc.group != group || lc.group_layer != layer) continue;
            add({group, layer, 0});
            add({group, layer, es.experts - 1});
            return true;
        }
        err = std::string("the store has no ") + weights::expert_group_name(group) + " layer " + std::to_string(layer);
        return false;
    };
    for (uint32_t layer : kSmokeMainLayers) {
        if (!add_ends_of_layer(ExpertGroup::kMain, layer)) return false;
    }
    if (!add_ends_of_layer(ExpertGroup::kMtp, 0)) return false;

    for (size_t li = 0; li < es.layers.size(); ++li) {
        const auto &lc = es.layers[li];
        if (lc.group != ExpertGroup::kMain) continue;
        for (uint32_t expert = 0; expert < es.experts; ++expert) {
            for (uint32_t b = 0; b < es.blocks; ++b) {
                const auto &pc = lc.projections[b];
                const uint64_t exceptions = es.index_entries[(li * es.experts + expert) * es.blocks + b].esc;
                HighestRateSlot *best = nullptr;
                for (auto &h : out.highest_rate) {
                    if (h.rows == pc.rows && h.k == pc.k) best = &h;
                }
                if (!best) {
                    out.highest_rate.push_back({pc.projection_index, pc.rows, pc.k, {lc.group, lc.group_layer, expert}, exceptions});
                } else if (exceptions > best->exceptions) {
                    best->projection = pc.projection_index;
                    best->target = {lc.group, lc.group_layer, expert};
                    best->exceptions = exceptions;
                }
            }
        }
    }
    for (const auto &h : out.highest_rate) add(h.target);
    return true;
}

// The smoke set of the pinned Qwen4-35B-A3B store: twelve slots, with the highest-rate slots the
// Phase 2 planning scan named. A store that selects anything else is not the one the plan was
// written for.
constexpr size_t kQwen4SmokeSlots = 12;

inline bool check_qwen4_smoke_selection(const SmokeSelection &sel, std::string &err) {
    struct Planned {
        uint32_t projection;
        uint32_t layer;
        uint32_t expert;
    };
    static const Planned planned[] = {{0, 2, 19}, {1, 26, 209}};
    const size_t n_planned = sizeof planned / sizeof planned[0];
    err.clear();
    if (sel.highest_rate.size() != n_planned) {
        err = std::to_string(sel.highest_rate.size()) + " projection shapes in the main group, the planning scan has " +
              std::to_string(n_planned);
        return false;
    }
    for (size_t i = 0; i < n_planned; ++i) {
        const SweepTarget want{weights::ExpertGroup::kMain, planned[i].layer, planned[i].expert};
        const auto &got = sel.highest_rate[i];
        if (got.projection != planned[i].projection || !(got.target == want)) {
            err = "highest exception rate of projection " + std::to_string(got.projection) + " at " +
                  target_name(got.target) + ", the planning scan has projection " +
                  std::to_string(planned[i].projection) + " at " + target_name(want);
            return false;
        }
    }
    if (sel.targets.size() != kQwen4SmokeSlots) {
        err = std::to_string(sel.targets.size()) + " smoke slots, expected " + std::to_string(kQwen4SmokeSlots);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- input seeds

// The seed of the input vector of one projection in the full sweep, and of input n of one main
// layer's sublayer. Each input has its own tag, and mix64 maps the 64-bit words one to one, so for
// one run seed distinct tags give distinct seeds: no two inputs of a run are the same vector.
// That holds while a layer fits 16 bits, an expert 24 and a projection 8, which the tag's fields
// assume.
inline uint64_t projection_input_seed(uint64_t run_seed, const SweepTarget &t, uint32_t projection) {
    const uint64_t tag = (1ull << 56) | (static_cast<uint64_t>(t.group) << 48) |
                         (static_cast<uint64_t>(t.layer) << 32) | (static_cast<uint64_t>(t.expert) << 8) | projection;
    return mix64(mix64(run_seed) ^ tag);
}

inline uint64_t sublayer_input_seed(uint64_t run_seed, uint32_t layer, uint32_t n) {
    const uint64_t tag = (2ull << 56) | (static_cast<uint64_t>(layer) << 32) | n;
    return mix64(mix64(run_seed) ^ tag);
}

// ---------------------------------------------------------------- coverage

// The F11 kernels a projection is run through, each compared with the Metal BF16 kernel.
enum class SweepPath : uint8_t {
    kControl = 0,
    kCandidate = 1,
};
constexpr size_t kSweepPaths = 2;

inline const char *sweep_path_name(SweepPath path) {
    return path == SweepPath::kControl ? "control" : "candidate";
}

// The kernel a path runs on a projection of a slot: the Phase 0 kernel on the control path, and
// on the candidate path the two kernels Phase 2.3 measured fastest, dec4w_s0 for gate/up
// (projection 0) and dec4b_s0 for down. Phase 2.7 may promote only what the sweep ran, so the
// reports name the kernels from here.
inline F11GemvVariant sweep_path_variant(SweepPath path, uint32_t projection) {
    if (path == SweepPath::kControl) return kF11ControlVariant;
    return projection == 0 ? F11GemvVariant{F11DecodeKind::kDec4Words, 0u} : F11GemvVariant{F11DecodeKind::kDec4Bytes, 0u};
}

struct CoverageGroup {
    weights::ExpertGroup group = weights::ExpertGroup::kMain;
    uint32_t layers = 0;
};

// What a complete walk covers, on each path.
struct CoverageExpectation {
    std::vector<CoverageGroup> groups;  // store order
    uint32_t experts = 0;
    uint32_t projections = 0;      // per slot
    uint64_t packed_bytes = 0;     // every projection of every slot, once
    uint64_t exception_bytes = 0;  // the exception ranges run through [0, exception_bytes)

    uint64_t comparisons(weights::ExpertGroup group) const {
        for (const auto &g : groups) {
            if (g.group == group) return static_cast<uint64_t>(g.layers) * experts * projections;
        }
        return 0;
    }
};

inline CoverageExpectation coverage_of_catalog(const weights::ExpertStoreCatalog &es) {
    CoverageExpectation out;
    out.experts = es.experts;
    out.projections = es.blocks;
    out.exception_bytes = es.esc_total;
    for (const auto &layer : es.layers) {
        CoverageGroup *group = nullptr;
        for (auto &g : out.groups) {
            if (g.group == layer.group) group = &g;
        }
        if (!group) {
            out.groups.push_back({layer.group, 0});
            group = &out.groups.back();
        }
        ++group->layers;
        for (const auto &pc : layer.projections) out.packed_bytes += static_cast<uint64_t>(es.experts) * pc.packed_bytes;
    }
    return out;
}

// The pinned Qwen4-35B-A3B store: 10,240 main and 256 MTP slots of 4,374,528 bytes, and the size
// of its exc.bin. These are 20,480 main and 512 MTP projection comparisons on each path.
inline CoverageExpectation qwen4_pinned_coverage() {
    CoverageExpectation out;
    out.groups = {{weights::ExpertGroup::kMain, 40}, {weights::ExpertGroup::kMtp, 1}};
    out.experts = 256;
    out.projections = 2;
    out.packed_bytes = 45915045888ull;
    out.exception_bytes = 935252630ull;
    return out;
}

// The first field in which a store's coverage is not the expected one, empty when there is none.
// The sweep asks this before it reads anything, so that a store of another revision fails at
// once and not at the close of a walk over all of it.
inline std::string coverage_difference(const CoverageExpectation &want, const CoverageExpectation &got) {
    const auto differ = [](const std::string &what, uint64_t g, uint64_t w) {
        return what + ": " + std::to_string(g) + ", expected " + std::to_string(w);
    };
    if (got.groups.size() != want.groups.size()) return differ("expert groups", got.groups.size(), want.groups.size());
    for (size_t i = 0; i < want.groups.size(); ++i) {
        const std::string want_name = weights::expert_group_name(want.groups[i].group);
        if (got.groups[i].group != want.groups[i].group) {
            return "expert group " + std::to_string(i) + ": " + weights::expert_group_name(got.groups[i].group) +
                   ", expected " + want_name;
        }
        if (got.groups[i].layers != want.groups[i].layers) {
            return differ(want_name + " layers", got.groups[i].layers, want.groups[i].layers);
        }
    }
    if (got.experts != want.experts) return differ("experts", got.experts, want.experts);
    if (got.projections != want.projections) return differ("projections per slot", got.projections, want.projections);
    if (got.packed_bytes != want.packed_bytes) return differ("packed bytes", got.packed_bytes, want.packed_bytes);
    if (got.exception_bytes != want.exception_bytes) {
        return differ("exception bytes", got.exception_bytes, want.exception_bytes);
    }
    return "";
}

// What the ledger held on one path. A projection of a slot counts once however often it was
// reported; the reports past the first are the repeated ones.
struct CoveragePathSummary {
    uint64_t main_comparisons = 0;
    uint64_t mtp_comparisons = 0;
    uint64_t repeated = 0;
    uint64_t unexpected = 0;  // reports of something the expectation does not hold
    uint64_t packed_bytes = 0;
    uint64_t exception_bytes = 0;
};

struct CoverageSummary {
    bool closed = false;
    CoveragePathSummary paths[kSweepPaths];
};

class CoverageLedger {
public:
    // One comparison of one projection on one path. Nothing is checked here: a report the
    // expectation does not hold is found when the ledger is closed.
    void record(SweepPath path, const SweepTarget &target, uint32_t projection, uint64_t packed_bytes,
                const weights::ByteRange &exception_range) {
        records_.push_back({path, target, projection, packed_bytes, exception_range});
    }

    size_t records() const { return records_.size(); }

    // True when each path covered every projection of every slot exactly once, read the expected
    // packed bytes, and its exception ranges run through [0, exception_bytes) of one file in
    // store order. Otherwise err names the first thing that is wrong. The summary is filled
    // either way.
    bool close(const CoverageExpectation &want, CoverageSummary &out, std::string &err) const {
        out = CoverageSummary{};
        err.clear();

        // Items are numbered in store order: layer, expert, projection.
        std::vector<uint64_t> first_layer(want.groups.size());
        uint64_t layers = 0;
        for (size_t gi = 0; gi < want.groups.size(); ++gi) {
            first_layer[gi] = layers;
            layers += want.groups[gi].layers;
        }
        const uint64_t items = layers * want.experts * want.projections;
        const auto item_of = [&](const Record &r, uint64_t &item) {
            if (r.projection >= want.projections || r.target.expert >= want.experts) return false;
            for (size_t gi = 0; gi < want.groups.size(); ++gi) {
                if (want.groups[gi].group != r.target.group) continue;
                if (r.target.layer >= want.groups[gi].layers) return false;
                item = ((first_layer[gi] + r.target.layer) * want.experts + r.target.expert) * want.projections +
                       r.projection;
                return true;
            }
            return false;
        };
        const auto item_name = [&](uint64_t item) {
            const uint64_t layer = item / want.projections / want.experts;
            SweepTarget t;
            for (size_t gi = 0; gi < want.groups.size(); ++gi) {
                if (layer < first_layer[gi]) break;
                t.group = want.groups[gi].group;
                t.layer = static_cast<uint32_t>(layer - first_layer[gi]);
            }
            t.expert = static_cast<uint32_t>(item / want.projections % want.experts);
            return target_name(t) + " projection " + std::to_string(item % want.projections);
        };
        const auto path_prefix = [](size_t p) {
            return std::string(sweep_path_name(static_cast<SweepPath>(p))) + " path: ";
        };

        constexpr size_t kNone = static_cast<size_t>(-1);
        std::vector<uint32_t> visits[kSweepPaths];
        std::vector<size_t> first_record[kSweepPaths];
        for (size_t p = 0; p < kSweepPaths; ++p) {
            visits[p].assign(items, 0);
            first_record[p].assign(items, kNone);
        }
        std::string unexpected;
        for (size_t i = 0; i < records_.size(); ++i) {
            const Record &r = records_[i];
            const size_t p = r.path == SweepPath::kControl ? 0 : 1;
            CoveragePathSummary &sum = out.paths[p];
            uint64_t item = 0;
            if (!item_of(r, item)) {
                ++sum.unexpected;
                if (unexpected.empty()) {
                    unexpected = path_prefix(p) + target_name(r.target) + " projection " + std::to_string(r.projection) +
                                 " is not in the expectation";
                }
                continue;
            }
            if (visits[p][item]++ != 0) {
                ++sum.repeated;
                continue;
            }
            first_record[p][item] = i;
            ++(r.target.group == weights::ExpertGroup::kMain ? sum.main_comparisons : sum.mtp_comparisons);
            sum.packed_bytes += r.packed_bytes;
            sum.exception_bytes += r.exception_range.length;
        }
        if (!unexpected.empty()) {
            err = unexpected;
            return false;
        }

        for (size_t p = 0; p < kSweepPaths; ++p) {
            for (uint64_t item = 0; item < items; ++item) {
                if (visits[p][item] == 1) continue;
                err = path_prefix(p) + item_name(item) +
                      (visits[p][item] == 0 ? std::string(" was not visited")
                                            : " was visited " + std::to_string(visits[p][item]) + " times");
                return false;
            }
        }
        for (size_t p = 0; p < kSweepPaths; ++p) {
            if (out.paths[p].packed_bytes != want.packed_bytes) {
                err = path_prefix(p) + std::to_string(out.paths[p].packed_bytes) + " packed bytes recorded, " +
                      std::to_string(want.packed_bytes) + " expected";
                return false;
            }
        }

        // exc.bin holds the exceptions in store order, so each range must start where the one
        // before it ends, from 0 to the total. That is the byte total and the absence of gaps and
        // overlaps in one pass, and it also fails a walk that took one projection's range for
        // another's, which a check of the ranges as a set would let through.
        for (size_t p = 0; p < kSweepPaths; ++p) {
            const auto range_of = [&](uint64_t item) -> const weights::ByteRange & {
                return records_[first_record[p][item]].exception_range;
            };
            for (uint64_t item = 1; item < items; ++item) {
                if (range_of(item).file_id == range_of(0).file_id) continue;
                err = path_prefix(p) + "the exception range of " + item_name(item) + " is in file " +
                      std::to_string(range_of(item).file_id) + ", that of " + item_name(0) + " in file " +
                      std::to_string(range_of(0).file_id);
                return false;
            }
            uint64_t cursor = 0;
            uint64_t previous = 0;
            for (uint64_t item = 0; item < items; ++item) {
                const auto &range = range_of(item);
                if (range.offset > cursor) {
                    err = path_prefix(p) + "exception bytes [" + std::to_string(cursor) + ", " +
                          std::to_string(range.offset) + ") belong to no projection; the next range is that of " +
                          item_name(item);
                    return false;
                }
                if (range.offset < cursor) {
                    err = path_prefix(p) + "the exception range [" + std::to_string(range.offset) + ", " +
                          std::to_string(range.offset + range.length) + ") of " + item_name(item) +
                          " overlaps that of " + item_name(previous) + ", which ends at " + std::to_string(cursor);
                    return false;
                }
                cursor = range.offset + range.length;
                previous = item;
            }
            if (cursor != want.exception_bytes) {
                err = path_prefix(p) + "the exception ranges end at " + std::to_string(cursor) + ", expected " +
                      std::to_string(want.exception_bytes);
                return false;
            }
        }

        out.closed = true;
        return true;
    }

private:
    struct Record {
        SweepPath path;
        SweepTarget target;
        uint32_t projection;
        uint64_t packed_bytes;
        weights::ByteRange exception_range;
    };
    std::vector<Record> records_;
};

}  // namespace stbl::metal::compute::fixtures
