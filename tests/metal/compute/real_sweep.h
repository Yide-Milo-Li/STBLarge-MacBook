#pragma once

// The unit of work of the sweep over the pinned checkpoint: one validated slot, and for each of
// its two projections the Metal BF16 GEMV on the source words, then the control and the
// candidate F11 kernels on the packed block with path words, bound to the whole exception list
// as in production. The buffers are allocated once and reused for every slot.
// This file holds the buffers and a timed run of the unit, which the smoke run uses to measure
// what a slot of the full sweep costs. It compares nothing: the smoke run compares the same
// kernels on the same slots through run_single_expert_parity, and the sweep's own comparisons
// are Phase 2.6.4.

#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "models/qwen4_moe/metal/expert_single.h"
#include "real_coverage.h"

namespace stbl::metal::compute::fixtures {

// Sized for the larger of the two projection shapes of a Qwen4 slot.
struct SweepBuffers {
    DeviceBuffer slot;    // one packed slot, as it is in the store
    DeviceBuffer source;  // the BF16 words of one projection
    DeviceBuffer x;
    DeviceBuffer y_bf16;
    DeviceBuffer y_f32;
    DeviceBuffer path;  // one word per 4-row SIMD-group
    uint64_t allocated_bytes = 0;
};

inline bool alloc_sweep_buffers(const Dispatcher &disp, SweepBuffers &b, ComputeError &err) {
    using namespace stbl::models::qwen4_moe::metal;
    const uint64_t gate_up_words = static_cast<uint64_t>(kQwen4GateUpRows) * kQwen4HiddenSize;
    const uint64_t down_words = static_cast<uint64_t>(kQwen4DownRows) * kQwen4MoeInter;
    const uint64_t rows = std::max(kQwen4GateUpRows, kQwen4DownRows);
    const uint64_t k = std::max(kQwen4HiddenSize, kQwen4MoeInter);
    struct Want {
        DeviceBuffer *buffer;
        uint64_t bytes;
    };
    const Want wants[] = {
        {&b.slot, kQwen4SlotBytes}, {&b.source, std::max(gate_up_words, down_words) * 2ull},
        {&b.x, k * 2ull},           {&b.y_bf16, rows * 2ull},
        {&b.y_f32, rows * 4ull},    {&b.path, rows},
    };
    b.allocated_bytes = 0;
    for (const Want &w : wants) {
        if (!disp.alloc_shared(w.bytes, *w.buffer, err)) return false;
        b.allocated_bytes += w.bytes;
    }
    return true;
}

struct SweepSlotCost {
    double host_seconds = 0.0;    // gemv_bf16_ref on both projections
    double device_seconds = 0.0;  // the copies into the buffers, the two bindings, the dispatches
    uint32_t dispatches = 0;
};

// Runs the unit on one slot and times it. `x_gate_up` and `x_down` are the inputs of the two
// projections. False with `err` set when a step could not be carried out.
inline bool time_sweep_slot(const Dispatcher &disp,
                            const stbl::models::qwen4_moe::metal::ValidatedExpertSlot &slot,
                            const DeviceBuffer &global_exceptions,
                            const std::vector<uint16_t> &x_gate_up,
                            const std::vector<uint16_t> &x_down,
                            SweepBuffers &b,
                            SweepSlotCost &cost,
                            ComputeError &err) {
    cost = SweepSlotCost{};
    const auto fail = [&err](const char *field, const std::string &msg) {
        err.field = field;
        err.message = msg;
        return false;
    };
    const auto since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    };
    const std::vector<uint16_t> *x_of[2] = {&x_gate_up, &x_down};
    if (slot.desc.projections.size() != 2 || slot.source_bf16.size() != 2 || slot.slot_packed.size() != b.slot.bytes()) {
        return fail("slot", "the sweep unit takes a slot of a gate/up and a down projection");
    }
    for (uint32_t p = 0; p < 2; ++p) {
        const auto &d = slot.desc.projections[p];
        const uint64_t rows = d.rows > 0 ? static_cast<uint64_t>(d.rows) : 0;
        const uint64_t k = d.k > 0 ? static_cast<uint64_t>(d.k) : 0;
        if (rows == 0 || k == 0 || slot.source_bf16[p].size() != rows * k || d.raw_bf16_bytes != rows * k * 2ull ||
            d.raw_bf16_bytes > b.source.bytes() || x_of[p]->size() != k || k * 2ull > b.x.bytes() ||
            rows * 2ull > b.y_bf16.bytes() || rows > b.path.bytes()) {
            return fail("slot", "projection " + std::to_string(p) + " does not fit the sweep buffers");
        }
    }

    const auto t_host = std::chrono::steady_clock::now();
    std::vector<float> ref_f32;
    std::vector<uint16_t> ref_bf16;
    for (uint32_t p = 0; p < 2; ++p) {
        const auto &d = slot.desc.projections[p];
        ref_f32.assign(static_cast<size_t>(d.rows), 0.0f);
        ref_bf16.assign(static_cast<size_t>(d.rows), 0);
        gemv_bf16_ref(slot.source_bf16[p].data(), d.rows, d.k, x_of[p]->data(), ref_f32.data(), ref_bf16.data());
    }
    cost.host_seconds = since(t_host);

    const auto t_device = std::chrono::steady_clock::now();
    memcpy(b.slot.contents(), slot.slot_packed.data(), slot.slot_packed.size());
    // Binding a block again replaces the binding the slot before left at the same offset.
    for (const auto &d : slot.desc.projections) {
        const F11KBinding binding{d.relative_offset, d.rows, d.k, d.exception_range.offset, d.exception_range.length};
        if (!disp.bind_f11_k_block(b.slot, binding, err)) return false;
    }
    for (uint32_t p = 0; p < 2; ++p) {
        const auto &d = slot.desc.projections[p];
        const uint64_t rows = static_cast<uint64_t>(d.rows);
        const uint64_t k = static_cast<uint64_t>(d.k);
        memcpy(b.source.contents(), slot.source_bf16[p].data(), d.raw_bf16_bytes);
        memcpy(b.x.contents(), x_of[p]->data(), k * 2ull);

        ProjectionView view;
        view.expert_id = slot.desc.expert;
        view.physical_slot = slot.desc.expert;
        view.rows = d.rows;
        view.k = d.k;
        view.layout = WeightLayout::kBf16RowMajor;
        view.weights = b.source.slice(0, d.raw_bf16_bytes);
        view.exception_mode = ExceptionBindingMode::kNone;
        view.input = b.x.slice(0, k * 2ull);
        view.output_bf16 = b.y_bf16.slice(0, rows * 2ull);
        view.output_f32 = b.y_f32.slice(0, rows * 4ull);
        view.output_flags = kOutputBf16 | kOutputF32;
        if (!disp.run_gemv(view, {&b.source, nullptr, &b.x, &b.y_bf16, &b.y_f32}, err)) return false;
        ++cost.dispatches;

        view.layout = WeightLayout::kF11K;
        view.weights = b.slot.slice(d.relative_offset, d.packed_bytes);
        view.exception_mode = ExceptionBindingMode::kGlobalList;
        view.exceptions = global_exceptions.slice(0, global_exceptions.bytes());
        view.exception_base = d.exception_range.offset;
        view.exception_length = d.exception_range.length;
        const PathStatsTarget stats{&b.path, b.path.slice(0, rows / 4ull * 4ull)};
        for (const SweepPath path : {SweepPath::kControl, SweepPath::kCandidate}) {
            if (!disp.run_gemv_f11(view, {&b.slot, &global_exceptions, &b.x, &b.y_bf16, &b.y_f32},
                                   sweep_path_variant(path, p), &stats, err)) {
                return false;
            }
            ++cost.dispatches;
        }
    }
    cost.device_seconds = since(t_device);
    return true;
}

}  // namespace stbl::metal::compute::fixtures
