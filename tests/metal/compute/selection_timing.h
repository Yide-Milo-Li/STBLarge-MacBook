#pragma once

// Host-only accounting. Device submission and reference reads live in selection_measure.h.
#include <cstring>

#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "selection_eval.h"

namespace stbl::metal::compute::selection {

struct WarmupBudget {
    uint32_t count = 0;
    double wall_us = 0;
    void add(double us) {
        ++count;
        wall_us += us;
    }
    bool ready() const { return count >= 4 && std::isfinite(wall_us) && wall_us >= 50000; }
};

struct KernelChoice {
    F11GemvVariant gate_up = scalar_control_variant(), down = scalar_control_variant();
    bool packed = false;
    explicit KernelChoice(const char *config) {
        packed = strcmp(config, "bf16") != 0;
        PairCode pair = PairCode::kSS;
        if (parse_pair_code(config, pair)) {
            gate_up = pair_gate_up_variant(pair);
            down = pair_down_variant(pair);
        } else if (!strcmp(config, "G"))
            gate_up = gate_up_candidate_variant();
        else if (!strcmp(config, "D"))
            down = down_candidate_variant();
    }
};

struct LogicalPayload {
    uint64_t routed = 0, packed = 0, resident = 0, padding = 0;
    LogicalPayload(const WorkloadSpec &w, bool f11) {
        const unsigned ranks = w.per_slot ? 1 : kRanks;
        if (w.has_gate_up) {
            routed += kGateUpRawBytes * ranks;
            if (f11) packed += kGateUpPackedBytes * ranks;
        }
        if (w.has_down) {
            routed += (kRawStride - kGateUpRawBytes) * ranks;
            if (f11) packed += kDownPackedBytes * ranks;
        }
        if (w.expected_dispatches == 24) {
            const auto &shape = qwen::kQwen4MoeSublayerShape;
            const uint64_t row = 2 * shape.routed.hidden;
            resident = row * (shape.routed.num_experts + 3 * shape.shared_inter + 1);
            padding = row * (qwen::kSharedGateRows - 1);
        }
    }
    double gbps(double gpu_us) const { return (routed + resident + padding) / (gpu_us * 1000); }
};

struct TimingSample {
    uint32_t cycle = 0, item = 0, event_index = 0;
    uint64_t exception_bytes = 0;
    GemvTiming commands[2];
    double wall_us = 0, prepare_us = 0, lookup_us = 0, select_us = 0, set_routes_us = 0;
    double gpu_us() const { return commands[0].gpu_seconds * 1e6 + commands[1].gpu_seconds * 1e6; }
    uint32_t dispatches() const { return commands[0].dispatches + commands[1].dispatches; }

    std::string check(const WorkloadSpec &w) const {
        const bool complete = w.expected_dispatches == 24;
        if (commands[0].dispatches != (complete ? 1 : w.expected_dispatches) ||
            commands[1].dispatches != (complete ? 23u : 0u))
            return "unexpected completed dispatch count";
        double accounted = 0;
        for (double us : {prepare_us, lookup_us, select_us, set_routes_us}) {
            if (!std::isfinite(us) || us < 0) return "invalid host stage duration";
            accounted += us;
        }
        for (const auto &cmd : commands) {
            if (!cmd.dispatches) {
                if (cmd.gpu_seconds || cmd.wall_seconds || cmd.encode_seconds) return "unexpected extra submission";
                continue;
            }
            if (!(cmd.gpu_seconds > 0 && cmd.wall_seconds > 0 && cmd.encode_seconds > 0))
                return "missing submission duration";
            accounted += (cmd.wall_seconds + cmd.encode_seconds) * 1e6;
        }
        if (!std::isfinite(gpu_us()) || !std::isfinite(wall_us) || !std::isfinite(accounted) || wall_us <= 0 ||
            accounted > wall_us + 1e-6)
            return "invalid or overlapping timing intervals";
        return "";
    }

    void write(std::ostream &js, const LogicalPayload &payload) const {
        js << "{\"cycle\":" << cycle << ",\"item\":" << item << ",\"event_index\":" << event_index
           << ",\"output_verified\":true,\"dispatches\":" << dispatches() << ",\"gpu_us\":" << gpu_us()
           << ",\"wall_us\":" << wall_us << ",\"prepare_us\":" << prepare_us << ",\"slot_lookup_us\":" << lookup_us
           << ",\"select_routes_us\":" << select_us << ",\"set_routes_us\":" << set_routes_us
           << ",\"exception_bytes\":" << exception_bytes << ",\"bf16_equivalent_gbps\":" << payload.gbps(gpu_us())
           << ",\"submissions\":[";
        for (unsigned i = 0; i < 2 && commands[i].dispatches; ++i) {
            const auto &cmd = commands[i];
            js << (i ? "," : "") << "{\"dispatches\":" << cmd.dispatches << ",\"gpu_us\":" << cmd.gpu_seconds * 1e6
               << ",\"commit_wall_us\":" << cmd.wall_seconds * 1e6 << ",\"encode_us\":" << cmd.encode_seconds * 1e6
               << "}";
        }
        js << "]}";
    }
};

enum class TimingFault { None, Submission, Binding, Routes, Output, Nonfinite };

struct TimingCell {
    WarmupBudget warmup;
    std::vector<TimingSample> samples;
    TimingFault fault = TimingFault::None;

    void write(std::ostream &js, const WorkloadSpec &w, unsigned c) const {
        using report::json_escape;
        const auto *name = w.configs[c];
        const KernelChoice choice(name);
        const LogicalPayload payload(w, choice.packed);
        const auto variant = [&](bool used, F11GemvVariant v) {
            return used && choice.packed ? json_escape(f11_gemv_variant_name(v)) : "null";
        };
        js << "{\"name\":" << json_escape(name) << ",\"gate_up_variant\":" << variant(w.has_gate_up, choice.gate_up)
           << ",\"down_variant\":" << variant(w.has_down, choice.down) << ",\"preflight_paths\":[";
        bool comma = false;
        for (unsigned p = 0; choice.packed && p < 2; ++p) {
            if (!(p ? w.has_down : w.has_gate_up)) continue;
            js << (comma ? "," : "") << "\"preflight.projections[" << p << "].paths["
               << ((p ? choice.down : choice.gate_up).stage_words ? 0 : 1) << "]\"";
            comma = true;
        }
        js << "],\"routed_bf16_bytes\":" << payload.routed << ",\"packed_bytes\":" << payload.packed
           << ",\"resident_bf16_bytes\":" << payload.resident << ",\"gate_padding_bytes\":" << payload.padding
           << ",\"warmup_count\":" << warmup.count << ",\"warmup_wall_us\":" << warmup.wall_us
           << ",\"exactness\":{\"qualified\":" << (fault == TimingFault::None ? "true" : "false")
           << ",\"f32_diffs\":0,\"path_mismatches\":0,\"bf16_diffs\":"
           << (fault == TimingFault::Output || fault == TimingFault::Nonfinite)
           << ",\"nonfinite\":" << (fault == TimingFault::Nonfinite)
           << ",\"route_mismatches\":" << (fault == TimingFault::Routes)
           << ",\"binding_errors\":" << (fault == TimingFault::Binding) << "},\"samples\":[";
        for (size_t i = 0; i < samples.size(); ++i) {
            if (i) js << ",";
            samples[i].write(js, payload);
        }
        js << "],\"summary\":";
        if (samples.empty() || fault != TimingFault::None) {
            js << "null}";
            return;
        }
        js << "{\"sample_count\":" << samples.size();
        auto metric = [&](const char *key, auto value) {
            std::vector<double> times;
            times.reserve(samples.size());
            for (const auto &s : samples) times.push_back(value(s));
            js << ",\"" << key << "\":{\"p50\":" << compute_quantile(times, .5)
               << ",\"p95\":" << compute_quantile(times, .95) << "}";
        };
        metric("gpu_us", [](const auto &s) { return s.gpu_us(); });
        metric("wall_us", [](const auto &s) { return s.wall_us; });
        metric("bf16_equivalent_gbps", [&](const auto &s) { return payload.gbps(s.gpu_us()); });
        metric("prepare_us", [](const auto &s) { return s.prepare_us; });
        metric("slot_lookup_us", [](const auto &s) { return s.lookup_us; });
        metric("encode_us",
               [](const auto &s) { return (s.commands[0].encode_seconds + s.commands[1].encode_seconds) * 1e6; });
        metric("commit_wall_us",
               [](const auto &s) { return (s.commands[0].wall_seconds + s.commands[1].wall_seconds) * 1e6; });
        if (w.expected_dispatches == 24) {
            metric("router_commit_wall_us", [](const auto &s) { return s.commands[0].wall_seconds * 1e6; });
            metric("select_routes_us", [](const auto &s) { return s.select_us; });
            metric("set_routes_us", [](const auto &s) { return s.set_routes_us; });
        }
        js << "}}";
    }
};

struct TimedWorkload {
    uint32_t index;
    uint64_t scratch_bytes;
    std::vector<TimingCell> cells;
    struct WarmupVisit {
        SelectionEvent key;
        double wall_us;
    };
    std::vector<WarmupVisit> warmup;
    uint32_t measured = 0;

    TimedWorkload(uint32_t index, uint64_t scratch)
        : index(index), scratch_bytes(scratch), cells(workload_specs()[index].configs.size()) {}
    bool ready() const {
        return std::all_of(cells.begin(), cells.end(), [](const auto &cell) { return cell.warmup.ready(); });
    }
    void record(const SelectionEvent &e, TimingSample &s) {
        auto &cell = cells[e.config];
        if (e.warmup) {
            cell.warmup.add(s.wall_us);
            warmup.push_back({e, s.wall_us});
        } else {
            s.cycle = e.cycle;
            s.item = e.item;
            s.event_index = measured++;
            cell.samples.push_back(s);
        }
    }
    void write(std::ostream &js) const {
        const auto &w = workload_specs()[index];
        js << "{\"name\":" << report::json_escape(w.name) << ",\"scratch_high_water_bytes\":" << scratch_bytes
           << ",\"unique_items\":" << (w.per_slot ? kSelectionSlots : kSelectionGroups)
           << ",\"warmup_columns\":[\"cycle\",\"item\",\"config_index\",\"wall_us\"],\"warmup_events\":[";
        for (size_t i = 0; i < warmup.size(); ++i) {
            const auto &v = warmup[i];
            js << (i ? "," : "") << "[" << v.key.cycle << "," << v.key.item << "," << v.key.config << "," << v.wall_us
               << "]";
        }
        js << "],\"configs\":[";
        for (size_t i = 0; i < cells.size(); ++i) {
            if (i) js << ",";
            cells[i].write(js, w, i);
        }
        js << "]}";
    }
};

}  // namespace stbl::metal::compute::selection
