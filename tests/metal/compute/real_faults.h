#pragma once

// Test-only mutations. The validated slot, the shared exception list and the clean
// request remain available for comparison and for a second probe of the same routes.

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/dispatcher.h"
#include "sublayer_compare.h"

namespace stbl::metal::compute::fixtures {

enum class Fault { kNone, kOutputBit, kSwappedOffset, kUnbound, kException, kPermutation };

inline bool parse_fault(const std::string &name, Fault &fault) {
    if (name == "none") fault = Fault::kNone;
    else if (name == "output-bit") fault = Fault::kOutputBit;
    else if (name == "swapped-offset") fault = Fault::kSwappedOffset;
    else if (name == "swapped-offset-unbound") fault = Fault::kUnbound;
    else if (name == "altered-exception") fault = Fault::kException;
    else if (name == "rank-permutation") fault = Fault::kPermutation;
    else return false;
    return true;
}

constexpr uint32_t kFaultElement = 7;

struct ProjectionProbe {
    Fault fault = Fault::kNone;
    uint32_t row = kFaultElement;
    uint64_t exception_index = 0;
    uint8_t original = 0, altered = 0;
    std::string refusal;

    // Skip row zero so the comparison has to pass earlier rows. Raising an exponent
    // by 128 makes the change visible after accumulation while keeping it finite
    // for the dense input in [-1, 1].
    bool alter(const uint8_t *records, int rows, uint64_t base, uint64_t length, uint8_t *window) {
        for (int r = 1; r < rows; ++r) {
            f11::RecK rec;
            memcpy(&rec, records + r * f11::kRecK, sizeof rec);
            if (rec.start < base || rec.start - base + rec.n > length) return false;
            for (uint32_t i = 0; i < rec.n; ++i) {
                const uint64_t at = rec.start - base + i;
                if (window[at] < 64 || window[at] > 120) continue;
                row = r;
                exception_index = base + at;
                original = window[at];
                window[at] ^= 0x80;
                altered = window[at];
                return true;
            }
        }
        return false;
    }
};

struct SublayerProbe {
    Fault fault = Fault::kNone;
    uint32_t partner = 0;
    uint32_t dispatches = 0;
    std::string refusal;
    bool output_untouched = false;
    bool output_equal = false;
    ImageDifference difference;

    explicit SublayerProbe(Fault f, uint32_t other = 0) : fault(f), partner(other) {}
};

// Called after the router has settled and before the clean sublayer writes its scratch.
// Each probe starts from the same logits. Only a refusal from encode counts as evidence
// of a rejected binding. Setup, commit and wait failures propagate to the caller.
inline bool probe_sublayer(const Dispatcher &disp,
                           const stbl::models::qwen4_moe::metal::MoeSublayerRequest &clean,
                           const SublayerImage &bf16, SublayerProbe &probe, ComputeError &err) {
    using namespace stbl::models::qwen4_moe::metal;
    MoeSublayerRequest req = clean;
    const uint32_t other = probe.partner;
    if (other >= req.shape.routed.top_k || !req.slots || !req.scratch ||
        clean.scratch_slice.length_bytes != bf16.layout.total_bytes || bf16.scratch.size() != bf16.layout.total_bytes ||
        bf16.out.size() <= kFaultElement || bf16.layout.routed_layout.gate_up_f32 == kNoScratchRegion ||
        bf16.layout.routed_layout.terms_bf16 == kNoScratchRegion) {
        err = {"probe", "invalid traced sublayer or rank"};
        return false;
    }
    std::vector<ReadyExpertSlot> slots(req.slots, req.slots + req.slot_count);
    req.slots = slots.data();
    if (probe.fault == Fault::kPermutation) {
        std::swap(req.expert_ids[0], req.expert_ids[other]);
        std::swap(req.weights[0], req.weights[other]);
    } else if (probe.fault == Fault::kSwappedOffset || probe.fault == Fault::kUnbound) {
        // A physical slot need not be at its expert's rank.
        const auto at_rank = [&](uint32_t rank) {
            return std::find_if(slots.begin(), slots.end(), [&](const ReadyExpertSlot &s) {
                return s.expert_id == req.expert_ids[rank];
            });
        };
        auto a = at_rank(0), b = at_rank(other);
        if (a == slots.end() || b == slots.end() || a == b || a->gate_up.weights != b->gate_up.weights) {
            err = {"probe", "expected two gate/up blocks in one buffer"};
            return false;
        }
        if (probe.fault == Fault::kUnbound) {
            std::swap(a->gate_up.weights_slice.offset_bytes, b->gate_up.weights_slice.offset_bytes);
        } else {
            std::swap(a->gate_up, b->gate_up);
        }
    }

    DeviceBuffer scratch, output;
    const uint64_t bytes = bf16.out.size() * 2ull;
    if (!disp.alloc_shared(bf16.layout.total_bytes, scratch, err) || !disp.alloc_shared(bytes, output, err)) return false;
    auto *trace = static_cast<uint8_t *>(scratch.contents());
    auto *out = static_cast<uint8_t *>(output.contents());
    memcpy(trace, static_cast<const uint8_t *>(clean.scratch->contents()) + clean.scratch_slice.offset_bytes, scratch.bytes());
    memset(out, 0xee, bytes);
    req.scratch = &scratch;
    req.scratch_slice = scratch.slice(0, scratch.bytes());
    req.output = &output;
    req.output_slice = output.slice(0, bytes);

    CommandBatch batch;
    MoeSublayerPlan plan;
    GemvTiming timing;
    if (!disp.begin_batch(batch, err)) return false;
    if (!encode_moe_sublayer(disp, batch, req, plan, err)) {
        if (probe.fault != Fault::kUnbound || err.field != "f11_binding") return false;
        probe.refusal = err.field;
        probe.dispatches = batch.dispatches();
        probe.output_untouched = std::all_of(out, out + bytes, [](uint8_t b) { return b == 0xee; });
        err = {};
        return true;
    }
    if (!disp.commit(batch, err) || !disp.wait(batch, timing, err)) return false;
    probe.dispatches = timing.dispatches;
    if (!timing.dispatches || timing.dispatches != plan.dispatches) {
        err = {"dispatches", "probe did not run the planned sublayer"};
        return false;
    }
    if (probe.fault == Fault::kOutputBit) out[2 * kFaultElement] ^= 1;
    SublayerImage got;
    got.shape = req.shape;
    got.layout = bf16.layout;
    got.scratch.assign(trace, trace + scratch.bytes());
    got.out.resize(bf16.out.size());
    memcpy(got.out.data(), out, bytes);
    probe.output_equal = got.out == bf16.out;
    first_image_difference(bf16, got, {}, {}, probe.difference);
    name_expert(probe.difference, clean.expert_ids, req.shape.routed.top_k);
    // A difference at rank zero alone cannot tell which pair moved, or whether
    // the route weights followed the IDs. Check both vectors against the clean trace.
    if (probe.fault == Fault::kSwappedOffset || probe.fault == Fault::kPermutation) {
        const auto &r = bf16.layout.routed_layout;
        const auto exchanged = [&](uint64_t at, uint64_t stride) {
            const auto *want = bf16.scratch.data() + bf16.layout.routed + at;
            const auto *actual = trace + bf16.layout.routed + at;
            return !memcmp(actual, want + other * stride, stride) && !memcmp(actual + other * stride, want, stride);
        };
        if (!exchanged(r.gate_up_f32, r.gate_up_f32_stride) ||
            (probe.fault == Fault::kPermutation && !exchanged(r.terms_bf16, r.terms_bf16_stride))) {
            err = {"probe", "ranked gate/up or weighted terms do not match the requested exchange"};
            return false;
        }
    }
    return true;
}

}  // namespace stbl::metal::compute::fixtures
