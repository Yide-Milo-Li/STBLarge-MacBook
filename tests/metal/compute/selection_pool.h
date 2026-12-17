#pragma once

#include <iomanip>

#include "host_env.h"
#include "real_sublayer.h"
#include "selection_weights.h"
#include "selection_timing.h"

namespace stbl::metal::compute::selection {

inline uint8_t *data(const DeviceBuffer &b, uint64_t offset = 0) {
    return static_cast<uint8_t *>(b.contents()) + offset;
}

inline const char *projection_name(unsigned p) { return p ? "down" : "gate_up"; }

struct PoolReport {
    explicit PoolReport(PoolKind kind) : kind(kind) {}
    PoolKind kind;
    bool qualified = false;
    std::vector<TimedWorkload> workloads;
    bool timing_failed = false;
    SelectionEvent failed_event{};
    uint32_t slots = 0, bindings = 0, layers = 0, groups = 0;
    uint32_t projections[2] = {};
    uint64_t exception_bytes[2] = {}, list_bytes = 0, resident_bytes = 0;
    uint32_t resident_crc = 0;
    PathTotals paths[2][2];       // projection, then scalar or candidate
    uint32_t runs[2][5][2] = {};  // fixed or complete, config, trace off or on
    std::string down_inputs_sha256;
    MemorySample start, last;
    uint64_t peak_device = 0, peak_footprint = 0;
    unsigned samples = 0;

    // Preserve the active request even if a loader or a command failed before comparison.
    std::string operation, config, variant;
    int traced = -1;
    int layer = -1, input = -1, rank = -1, expert = -1, projection = -1;
    fixtures::ImageDifference difference;
    bool invalid_control = false;

    void at(const SelectionGroup &g, const char *what, int r = -1, int p = -1) {
        operation = what;
        config.clear();
        variant.clear();
        traced = -1;
        layer = g.layer;
        input = g.input;
        rank = r;
        expert = r < 0 ? -1 : int(g.routes.expert_ids[r]);
        projection = p;
    }

    std::string mismatch(const SelectionGroup &g, fixtures::ImageDifference diff, bool bad_control = false) {
        fixtures::name_expert(diff, g.routes.expert_ids, kRanks);
        difference = diff;
        invalid_control = bad_control;
        if (diff.ranked) {
            rank = diff.rank;
            expert = diff.expert;
        }
        // Only a routed stage belongs to a selected projection. The shared
        // expert has gate/up and down stages too, and no F11 kernel reads them.
        if (diff.stage.rfind("routed_gate_up", 0) == 0) projection = 0;
        if (diff.stage.rfind("routed_down", 0) == 0) projection = 1;
        // Images that cannot be compared have no element. Keep the reason.
        return (bad_control ? "invalid or missing BF16 control value at " : "comparison failed at ") + diff.stage +
               (diff.located || diff.text.empty() ? "" : ": " + diff.text);
    }

    void memory_check() {
        operation = "memory";
        config.clear();
        variant.clear();
        layer = input = rank = expert = projection = traced = -1;
    }

    std::string sample() {
        memory_check();
        MemorySample current;
        if (!sample_memory(current)) return "could not read device or VM memory counters";
        last = current;
        if (!samples++) start = last;
        peak_device = std::max(peak_device, last.device_bytes);
        peak_footprint = std::max(peak_footprint, last.footprint_bytes);
        if (memory_pressure(start, last)) return "memory pressure, swap activity or device budget exceeded";
        return "";
    }

    std::string json() const {
        using report::json_escape;
        std::ostringstream js;
        js << std::setprecision(17) << "{\"name\":" << json_escape(pool_name(kind))
           << ",\"preflight\":{\"qualified\":" << (qualified ? "true" : "false") << ",\"slots\":" << slots
           << ",\"bindings\":" << bindings << ",\"resident_layers\":" << layers
           << ",\"resident_bytes\":" << resident_bytes << ",\"resident_crc32c\":" << resident_crc
           << ",\"groups\":" << groups << ",\"exception_list_bytes\":" << list_bytes
           << ",\"exception_slack_bytes\":" << f11::kSlack
           << ",\"down_inputs_sha256\":" << nullable_string_json(down_inputs_sha256) << ",\"memory\":";
        if (!samples)
            js << "null";
        else
            js << "{\"samples\":" << samples << ",\"recommended_bytes\":" << start.recommended_bytes
               << ",\"start_device_bytes\":" << start.device_bytes << ",\"peak_device_bytes\":" << peak_device
               << ",\"peak_footprint_bytes\":" << peak_footprint
               << ",\"process_peak_rss_bytes\":" << last.peak_rss_bytes << ",\"pressure_level\":" << last.pressure
               << ",\"pageins\":" << last.pageins - start.pageins << ",\"pageouts\":" << last.pageouts - start.pageouts
               << ",\"swapins\":" << last.swapins - start.swapins << ",\"swapouts\":" << last.swapouts - start.swapouts
               << "}";
        js << ",\"projections\":[";
        for (unsigned p = 0; p < 2; ++p) {
            const uint64_t words = p ? kDownK * kDownRows : kGateUpK * kGateUpRows;
            js << (p ? "," : "") << "{\"name\":" << json_escape(projection_name(p))
               << ",\"verified_slots\":" << projections[p] << ",\"exception_bytes\":" << exception_bytes[p]
               << ",\"exception_density\":";
            if (slots == kSelectionSlots)
                js << double(exception_bytes[p]) / (slots * words);
            else
                js << "null";
            js << ",\"paths\":[";
            for (unsigned c = 0; c < 2; ++c) {
                const auto v = !c  ? scalar_control_variant()
                               : p ? down_candidate_variant()
                                   : gate_up_candidate_variant();
                const auto &t = paths[p][c];
                js << (c ? "," : "") << "{\"variant\":" << json_escape(f11_gemv_variant_name(v))
                   << ",\"staged\":" << t.staged << ",\"direct_by_design\":" << t.direct_by_design
                   << ",\"overflow_fallback\":" << t.overflow_fallback << ",\"max_words\":" << t.max_words
                   << ",\"mixed_threadgroups\":" << t.mixed_threadgroups << "}";
            }
            js << "]}";
        }
        js << "],\"compositions\":[";
        for (unsigned w = 0; w < 2; ++w) {
            const auto &spec = workload_specs()[4 + w];
            for (unsigned c = 0; c < 5; ++c) {
                js << (w || c ? "," : "") << "{\"workload\":" << json_escape(spec.name)
                   << ",\"config\":" << json_escape(spec.configs[c]) << ",\"traced\":" << runs[w][c][1]
                   << ",\"untraced\":" << runs[w][c][0] << "}";
            }
        }
        js << "],\"first_failure\":";
        if (qualified) js << "null";
        const auto write_failure = [&]() {
            auto number = [](int n) { return n < 0 ? std::string("null") : std::to_string(n); };
            const auto &d = difference;
            js << "{\"operation\":" << json_escape(operation) << ",\"config\":" << nullable_string_json(config)
               << ",\"variant\":" << nullable_string_json(variant) << ",\"traced\":"
               << (traced < 0 ? "null"
                   : traced   ? "true"
                              : "false")
               << ",\"stage\":" << json_escape(d.found ? d.stage : operation) << ",\"layer\":" << number(layer)
               << ",\"input\":" << number(input) << ",\"rank\":" << number(rank) << ",\"expert\":" << number(expert)
               << ",\"projection\":" << (projection < 0 ? "null" : json_escape(projection_name(projection)))
               << ",\"element\":" << (d.located ? std::to_string(d.element) : "null")
               << ",\"invalid_control\":" << (invalid_control ? "true" : "false") << ",\"expected_bits\":"
               << (d.located && !invalid_control ? json_escape(hex_word(d.expected_bits, 8)) : "null")
               << ",\"actual_bits\":" << (d.located ? json_escape(hex_word(d.actual_bits, 8)) : "null") << "}";
        };
        if (!qualified) write_failure();
        js << "},\"workloads\":";
        if (workloads.empty()) js << "null";
        else {
            js << "[";
            for (size_t i = 0; i < workloads.size(); ++i) {
                if (i) js << ",";
                workloads[i].write(js);
            }
            js << "],\"timing_failure\":";
            if (timing_failed) {
                js << "{\"warmup\":" << (failed_event.warmup ? "true" : "false") << ",\"cycle\":" << failed_event.cycle
                   << ",\"item\":" << failed_event.item << ",\"detail\":";
                write_failure();
                js << "}";
            } else js << "null";
        }
        js << "}";
        return js.str();
    }
};

struct ReadyGroup {
    std::vector<qwen::ReadyExpertSlot> bf16, packed;
    fixtures::SublayerImage control;  // All six workloads share these per-rank reference outputs.
};

// Ready projections point into this object's buffers. Keep it in place and
// discard it in its entirety before allocating the next distribution.
struct SelectionPool {
    SelectionPool() = default;
    SelectionPool(const SelectionPool &) = delete;
    SelectionPool &operator=(const SelectionPool &) = delete;
    DeviceBuffer bf16, packed, exceptions, residents, inputs, down_inputs;
    std::array<qwen::ReadyRouter, kMainLayers> router;
    std::array<qwen::ReadySharedExpert, kMainLayers> shared;
    std::array<ReadyGroup, kSelectionGroups> ready;

    BufferSlice input_slice(unsigned i) const { return inputs.slice(i * 2 * kGateUpK, 2 * kGateUpK); }
    BufferSlice down_slice(unsigned i, unsigned rank) const {
        return down_inputs.slice((i * kRanks + rank) * 2 * kDownK, 2 * kDownK);
    }
};

inline bool same_range(const weights::ByteRange &a, const weights::ByteRange &b) {
    return a.file_id == b.file_id && a.offset == b.offset && a.length == b.length;
}

inline std::string load_real_slot(const weights::WeightStore &store, SelectionPool &pool, const SelectionGroup &g,
                                  unsigned r) {
    const auto &s = g.slots[r];
    qwen::ValidatedExpertSlot slot;
    ComputeError err;
    if (!qwen::load_and_validate_expert_slot(store, weights::ExpertGroup::kMain, g.layer, g.routes.expert_ids[r],
                                             kPackedStride, true, slot, err))
        return err.format();
    const auto &d = slot.desc;
    const auto &esc = d.combined_exception_range;
    const auto size = pool.exceptions.bytes() - f11::kSlack;
    if (!fixtures::expert_slot_fault(d, weights::ExpertGroup::kMain, g.layer, g.routes.expert_ids[r]).empty() ||
        d.projections.size() != 2 || !same_range(d.slot_range, s.expert.slot_range) ||
        !same_range(esc, s.expert.combined_exception_range) || esc.offset > size || esc.length > size - esc.offset ||
        slot.slot_packed.size() != kPackedStride || slot.source_bf16.size() != 2 ||
        slot.combined_exceptions.size() < esc.length ||
        memcmp(data(pool.exceptions, esc.offset), slot.combined_exceptions.data(), esc.length))
        return "real slot or global exception bytes disagree with the validated slot";
    for (unsigned p = 0; p < 2; ++p) {
        const auto &a = d.projections[p], &b = s.expert.projections[p];
        if (a.rows != b.rows || a.k != b.k || a.relative_offset != b.relative_offset ||
            !same_range(a.source_range, b.source_range) || !same_range(a.exception_range, b.exception_range) ||
            !same_range(a.packed_range, b.packed_range) || a.crc_block != b.crc_block || a.crc_orig != b.crc_orig ||
            slot.source_bf16[p].size() * 2 != b.raw_bf16_bytes)
            return "real projection descriptor drift";
        memcpy(data(pool.bf16, s.bf16_offset(p)), slot.source_bf16[p].data(), b.raw_bf16_bytes);
    }
    memcpy(data(pool.packed, s.packed_offset(0)), slot.slot_packed.data(), kPackedStride);
    return "";
}

inline std::string preload_pool(const Dispatcher &disp, const weights::WeightStore &store,
                                const SelectionManifest &groups, SelectionPool &pool, PoolReport &report) {
    auto error = report.sample();
    if (!error.empty()) return error;
    report.operation = "placement";
    error = check_placement(groups);
    if (!error.empty()) return error;
    const bool real = report.kind == PoolKind::Real;
    const auto &shape = qwen::kQwen4MoeSublayerShape;
    qwen::LayerResidentOffsets offsets;
    ComputeError ce;
    if (!qwen::layer_resident_offsets(shape, offsets, ce)) return ce.format();
    const uint64_t real_bytes = store.catalog().expert_store.esc_total;
    report.memory_check();
    // A generated matrix needs at most one exception byte per source word.
    const uint64_t budget = kSelectionSlots * (kPackedStride + kRawStride + 2 * kDownK) +
                            kMainLayers * offsets.total_bytes + kSelectionGroups * 2 * kGateUpK +
                            (real ? real_bytes : kSelectionSlots * kRawStride / 2) + f11::kSlack;
    if (budget > report.start.recommended_bytes - report.start.device_bytes)
        return "insufficient recommended working set for a full pool";
    if (!disp.alloc_shared(kSelectionSlots * kRawStride, pool.bf16, ce) ||
        !disp.alloc_shared(kSelectionSlots * kPackedStride, pool.packed, ce) ||
        !disp.alloc_shared(kMainLayers * offsets.total_bytes, pool.residents, ce) ||
        !disp.alloc_shared(kSelectionGroups * 2 * kGateUpK, pool.inputs, ce) ||
        !disp.alloc_shared(kSelectionSlots * 2 * kDownK, pool.down_inputs, ce))
        return ce.format();

    if (real) {
        const auto file = groups[0].slots[0].expert.combined_exception_range.file_id;
        weights::Error we;
        if (!disp.alloc_shared(real_bytes + f11::kSlack, pool.exceptions, ce)) return ce.format();
        report.operation = "read_exceptions";
        if (!store.read_into({file, 0, real_bytes}, data(pool.exceptions), real_bytes, we)) return we.format();
        report.list_bytes = real_bytes;
    }
    for (unsigned l = 0; l < kMainLayers; ++l) {
        report.at(groups[l], "residents");
        qwen::LayerResidents res;
        const uint64_t base = l * offsets.total_bytes;
        if (!qwen::load_layer_residents(store, l, shape, res, ce) ||
            !qwen::copy_layer_residents(res, shape, data(pool.residents, base), offsets.total_bytes, ce) ||
            !qwen::describe_layer_residents(pool.residents, base, shape, pool.router[l], pool.shared[l], ce))
            return ce.format();
        if (res.layer != l) return "resident layer mismatch";
        ++report.layers;
    }
    report.resident_bytes = pool.residents.bytes();
    report.resident_crc = stblcrc::crc32c(0, pool.residents.contents(), pool.residents.bytes());
    error = report.sample();
    if (!error.empty()) return error;

    std::vector<uint8_t> generated;
    std::vector<uint16_t> decoded;
    for (unsigned i = 0; i < groups.size(); ++i) {
        const auto &g = groups[i];
        auto &ready = pool.ready[i];
        ready.bf16.resize(kRanks);
        ready.packed.resize(kRanks);
        if (g.x.size() != kGateUpK) return "unexpected input shape";
        memcpy(data(pool.inputs, pool.input_slice(i).offset_bytes), g.x.data(), 2 * kGateUpK);
        for (unsigned r = 0; r < kRanks; ++r) {
            report.at(g, "load_slot", r);
            const auto &s = g.slots[r];
            if (real) {
                error = load_real_slot(store, pool, g, r);
                if (!error.empty()) return error;
            }
            auto &raw = ready.bf16[r], &packed = ready.packed[r];
            raw.expert_id = packed.expert_id = s.expert.expert;
            raw.physical_slot = packed.physical_slot = s.physical;
            for (unsigned p = 0; p < 2; ++p) {
                report.projection = p;
                const auto &d = s.expert.projections[p];
                auto *src = reinterpret_cast<uint16_t *>(data(pool.bf16, s.bf16_offset(p)));
                auto *block = data(pool.packed, s.packed_offset(p));
                uint64_t base = d.exception_range.offset, n = d.exception_range.length;
                if (!real) {
                    base = generated.size();
                    generate_matrix(report.kind, matrix_seed(i * kRanks + r, p), d.rows, d.k, src);
                    if (!f11::encode_k(src, d.rows, d.k, block, generated, 0)) return "F11 K encoding failed";
                    n = generated.size() - base;
                    decoded.resize(d.raw_bf16_bytes / 2);
                    if (!f11::records_ok_k(block, d.rows, d.k, base, n) ||
                        !f11::decode_k(block, d.rows, d.k, generated.data() + base, base, n, decoded.data()) ||
                        !std::equal(decoded.begin(), decoded.end(), src) ||
                        !std::all_of(decoded.begin(), decoded.end(), bf16_is_finite))
                        return "invalid or nonfinite generated F11 round trip";
                }
                auto &a = p ? raw.down : raw.gate_up;
                a.layout = WeightLayout::kBf16RowMajor;
                a.weights = &pool.bf16;
                a.weights_slice = pool.bf16.slice(s.bf16_offset(p), d.raw_bf16_bytes);
                auto &b = p ? packed.down : packed.gate_up;
                b.weights = &pool.packed;
                b.weights_slice = pool.packed.slice(s.packed_offset(p), d.packed_bytes);
                b.exception_mode = ExceptionBindingMode::kGlobalList;
                b.exception_base = base;
                b.exception_length = n;
                report.exception_bytes[p] += n;
            }
            ++report.slots;
        }
        error = report.sample();
        if (!error.empty()) return error;
    }
    if (!real) {
        report.list_bytes = generated.size();
        if (!disp.alloc_shared(generated.size() + f11::kSlack, pool.exceptions, ce)) return ce.format();
        memcpy(pool.exceptions.contents(), generated.data(), generated.size());
        error = report.sample();
        if (!error.empty()) return error;
        std::vector<uint8_t>().swap(generated);
    }
    memset(data(pool.exceptions, report.list_bytes), 0, f11::kSlack);
    for (unsigned i = 0; i < groups.size(); ++i) {
        for (unsigned r = 0; r < kRanks; ++r) {
            auto &slot = pool.ready[i].packed[r];
            for (unsigned p = 0; p < 2; ++p) {
                report.at(groups[i], "bind", r, p);
                auto &b = p ? slot.down : slot.gate_up;
                const auto &d = groups[i].slots[r].expert.projections[p];
                if (b.exception_base > report.list_bytes || b.exception_length > report.list_bytes - b.exception_base)
                    return "exception range outside global list";
                b.exceptions = &pool.exceptions;
                b.exceptions_slice = pool.exceptions.slice(0, pool.exceptions.bytes());
                const F11KBinding binding{b.weights_slice.offset_bytes, d.rows, d.k, b.exception_base,
                                          b.exception_length};
                if (!disp.bind_f11_k_block(pool.packed, binding, ce)) return ce.format();
                ++report.bindings;
            }
        }
    }
    return report.sample();
}

}  // namespace stbl::metal::compute::selection
