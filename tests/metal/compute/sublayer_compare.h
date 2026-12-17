#pragma once

// What a sublayer left in its scratch and its output, region by region: the regions of a
// layout stage by stage, the first value two runs disagree on in that order, and the host
// reference laid out like a run.

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <type_traits>
#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "sublayer_fixtures.h"

namespace stbl::metal::compute::fixtures {

using stbl::models::qwen4_moe::metal::kNoScratchRegion;
using stbl::models::qwen4_moe::metal::MoeSublayerLayout;
using stbl::models::qwen4_moe::metal::MoeSublayerShape;
using stbl::models::qwen4_moe::metal::RoutedScratchLayout;

// The stages the underflow rule of docs/metal/numerical-contract.md covers in a host
// comparison: the routed weighted sum, the shared expert's gate and the final add, in the order
// of sublayer_regions, then the output.
inline const std::vector<std::string> kUnderflowStages = {"routed_terms_bf16", "routed_sum_f32", "routed_sum_bf16",
                                                          "gated_bf16", "out"};

// One execution of the kUnderflowStages on a device that flushes FP32 subnormals, computed from
// a host reference's own inputs to them (flushed_tails): its values as the stages hold them.
struct FlushedTail {
    std::string name;                  // "ftz" (FTZ alone) or "ftz_daz" (FTZ with DAZ)
    std::vector<uint16_t> terms_bf16;  // rank t's vector at t * hidden
    std::vector<float> sum_f32;
    std::vector<uint16_t> sum_bf16;
    std::vector<uint16_t> gated_bf16;
    std::vector<uint16_t> out;
};

// What a host comparison accepted by the underflow rule, over every element of the hidden size,
// also when the comparison stopped at a difference: the elements whose values in the
// kUnderflowStages differ from the reference's and all are those of one flushed execution, by
// execution (FTZ alone counted first when both give them), and the values that differ, by stage.
struct UnderflowFlushes {
    uint64_t elements_ftz = 0;
    uint64_t elements_ftz_daz = 0;
    uint64_t terms_bf16 = 0;
    uint64_t sum_f32 = 0;
    uint64_t sum_bf16 = 0;
    uint64_t gated_bf16 = 0;
    uint64_t out = 0;
};

// The bytes one sublayer left behind.
struct SublayerImage {
    MoeSublayerShape shape;
    MoeSublayerLayout layout;
    std::vector<uint8_t> scratch;  // layout.total_bytes
    std::vector<uint16_t> out;
    // The image of a host reference whose gated vector and output follow a device's sigmoid
    // (SublayerReference::sig_anchored). False for a run.
    bool sig_anchored = false;
    uint32_t sig_anchor_bits = 0;  // SublayerReference::sig_anchor_bits
    // The executions of a host reference that flush (flushed_tails), which a device may follow
    // in place of the reference's own values (first_image_difference). Empty for a run, and for a
    // reference held bit for bit.
    std::vector<FlushedTail> flushed;
};

struct Region {
    std::string name;
    uint64_t offset;   // from the start of the sublayer's scratch
    uint64_t stride;   // bytes from one rank's vector to the next, and compared per vector
    uint32_t vectors;  // 1 where the stage has no ranks
    uint32_t elem_bytes;
    uint64_t values;  // of each vector; what the stride holds after them is padding
    // One vector per route, whatever top_k is: with top_k 1 the one vector is still rank 0's.
    bool ranked;
};

// The regions of a layout stage by stage: no region depends on one listed after it, so the
// first region two runs disagree on is the earliest stage that went wrong. This is not the order
// the dispatches run in. A stage's FP32 trace comes before its BF16 words and every rank of a
// stage before any rank of the next one, so a difference in rank 7's FP32 gate/up values is
// reported before one in rank 0's BF16 words, and the routed stages come before the shared
// expert's whichever was encoded first.
inline std::vector<Region> sublayer_regions(const MoeSublayerLayout &l, const MoeSublayerShape &shape) {
    const uint32_t k = shape.routed.top_k;
    const uint64_t experts = shape.routed.num_experts;
    const uint64_t hidden = static_cast<uint64_t>(shape.routed.hidden);
    const uint64_t inter = static_cast<uint64_t>(shape.shared_inter);
    const RoutedScratchLayout &r = l.routed_layout;
    std::vector<Region> out;
    const auto one = [&](const char *name, uint64_t offset, uint64_t bytes, uint32_t elem) {
        if (offset != kNoScratchRegion) out.push_back({name, offset, (bytes + 15ull) & ~15ull, 1, elem, bytes / elem, false});
    };
    const auto ranked = [&](const char *name, uint64_t offset, uint64_t stride, uint32_t elem) {
        if (offset != kNoScratchRegion) out.push_back({name, l.routed + offset, stride, k, elem, stride / elem, true});
    };
    one("logits_f32", l.logits_f32, experts * 4, 4);
    one("logits_bf16", l.logits_bf16, experts * 2, 2);
    ranked("routed_gate_up_f32", r.gate_up_f32, r.gate_up_f32_stride, 4);
    ranked("routed_gate_up_bf16", r.gate_up_bf16, r.gate_up_bf16_stride, 2);
    ranked("routed_silu_f32", r.silu_f32, r.inter_f32_stride, 4);
    ranked("routed_mid_f32", r.mid_f32, r.inter_f32_stride, 4);
    ranked("routed_mid_bf16", r.mid_bf16, r.mid_bf16_stride, 2);
    ranked("routed_down_f32", r.down_f32, r.down_f32_stride, 4);
    ranked("routed_down_bf16", r.down_bf16, r.down_bf16_stride, 2);
    ranked("routed_terms_bf16", r.terms_bf16, r.terms_bf16_stride, 2);
    if (r.sum_f32 != kNoScratchRegion) out.push_back({"routed_sum_f32", l.routed + r.sum_f32, hidden * 4, 1, 4, hidden, false});
    one("routed_sum_bf16", l.routed_sum_bf16, hidden * 2, 2);
    one("shared_gate_up_f32", l.shared_gate_up_f32, inter * 8, 4);
    one("shared_gate_up_bf16", l.shared_gate_up_bf16, inter * 4, 2);
    one("shared_silu_f32", l.shared_silu_f32, inter * 4, 4);
    one("shared_mid_f32", l.shared_mid_f32, inter * 4, 4);
    one("shared_mid_bf16", l.shared_mid_bf16, inter * 2, 2);
    one("shared_down_f32", l.shared_down_f32, hidden * 4, 4);
    one("shared_down_bf16", l.shared_down_bf16, hidden * 2, 2);
    one("shared_gate_f32", l.shared_gate_f32, 16, 4);
    one("shared_gate_bf16", l.shared_gate_bf16, 8, 2);
    one("sig_f32", l.sig_f32, 4, 4);
    one("gated_bf16", l.gated_bf16, hidden * 2, 2);
    return out;
}

inline bool named(const std::vector<std::string> &names, const std::string &name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

// Every name `skip` and `only` of first_image_difference may hold: the regions of a layout with
// every trace, and "out".
inline std::vector<std::string> comparable_names() {
    MoeSublayerLayout traced;
    traced.logits_f32 = traced.shared_gate_up_f32 = traced.shared_silu_f32 = traced.shared_mid_f32 = 0;
    traced.shared_down_f32 = traced.shared_gate_f32 = traced.sig_f32 = traced.gated_bf16 = 0;
    RoutedScratchLayout &r = traced.routed_layout;
    r.gate_up_f32 = r.silu_f32 = r.mid_f32 = r.down_f32 = r.sum_f32 = r.terms_bf16 = 0;
    std::vector<std::string> names;
    for (const Region &rg : sublayer_regions(traced, MoeSublayerShape{})) names.push_back(rg.name);
    names.push_back("out");
    return names;
}

// What is wrong with an image on its own, or nothing: its scratch is the size of its layout, its
// regions lie inside the scratch and tile it, every byte in exactly one of them, and its output
// is one vector. `which` is "expected" or "actual".
inline std::string image_fault(const SublayerImage &img, std::vector<Region> regions, const std::string &which) {
    const uint64_t size = img.scratch.size();
    const std::string run = "the " + which + " run";
    if (size != img.layout.total_bytes) {
        return run + " holds " + std::to_string(size) + " scratch bytes, its layout takes " +
               std::to_string(img.layout.total_bytes);
    }
    if (img.shape.routed.hidden <= 0 || img.out.size() != static_cast<size_t>(img.shape.routed.hidden)) {
        return run + " has an output of " + std::to_string(img.out.size()) + " words, its shape a hidden size of " +
               std::to_string(img.shape.routed.hidden);
    }
    std::stable_sort(regions.begin(), regions.end(), [](const Region &a, const Region &b) { return a.offset < b.offset; });
    uint64_t at = 0;
    const Region *before = nullptr;
    for (const Region &rg : regions) {
        if (rg.vectors == 0 || rg.stride == 0 || rg.stride % rg.elem_bytes != 0) {
            return "region " + rg.name + " of " + run + " holds no whole values";
        }
        if (rg.offset < at) {
            return "region " + rg.name + " of " + run + " starts at byte " + std::to_string(rg.offset) + ", inside region " +
                   (before ? before->name : rg.name) + " that ends at " + std::to_string(at);
        }
        if (rg.offset > at) {
            return "bytes " + std::to_string(at) + " to " + std::to_string(rg.offset) + " of " + run +
                   "'s scratch are in no region, before " + rg.name;
        }
        if (rg.stride > (size - rg.offset) / rg.vectors) {
            return "region " + rg.name + " of " + run + " runs past the " + std::to_string(size) + " bytes of its scratch";
        }
        at = rg.offset + rg.stride * rg.vectors;
        before = &rg;
    }
    if (at != size) {
        return "bytes " + std::to_string(at) + " to " + std::to_string(size) + " of " + run + "'s scratch are in no region";
    }
    // Tiling alone takes a layout made for another shape, or one without a stage it must have,
    // as long as the scratch matches it. The layout must be the one moe_sublayer_layout gives the
    // image's shape with the traces the layout holds: every region where that puts it, with its
    // stride and its number of values, and every stage the shape and those traces require.
    static_assert(std::has_unique_object_representations<MoeSublayerLayout>::value, "layouts are compared as bytes");
    namespace q = stbl::models::qwen4_moe::metal;
    uint32_t trace = q::kMoeTraceNone;
    if (img.layout.logits_f32 != kNoScratchRegion) trace |= q::kMoeTraceF32;
    if (img.layout.routed_layout.terms_bf16 != kNoScratchRegion) trace |= q::kMoeTraceTerms;
    if (img.layout.gated_bf16 != kNoScratchRegion) trace |= q::kMoeTraceGated;
    MoeSublayerLayout from_shape;
    ComputeError err;
    if (!q::moe_sublayer_layout(img.shape, trace, from_shape, err)) {
        return "the shape of " + run + " has no layout: " + err.format();
    }
    if (memcmp(&from_shape, &img.layout, sizeof(from_shape)) != 0) {
        return "the layout of " + run + " is not the one its shape gives with its traces";
    }
    return "";
}

// Why two images cannot be compared value by value, or nothing when they can: each must be whole
// (image_fault), `skip` and `only` must hold names a region can have, without `only` both must
// have one shape and one layout, and with it every region it names must be in both layouts with
// the same vectors.
inline std::string comparison_fault(const SublayerImage &want,
                                    const SublayerImage &got,
                                    const std::vector<Region> &want_regions,
                                    const std::vector<Region> &got_regions,
                                    const std::vector<std::string> &skip,
                                    const std::vector<std::string> &only) {
    std::string fault = image_fault(want, want_regions, "expected");
    if (fault.empty()) fault = image_fault(got, got_regions, "actual");
    if (!fault.empty()) return fault;
    const std::vector<std::string> names = comparable_names();
    for (const std::vector<std::string> *list : {&skip, &only}) {
        for (const std::string &name : *list) {
            if (!named(names, name)) return "\"" + name + "\" is not a region of a sublayer's scratch, nor \"out\"";
        }
    }
    const auto find = [](const std::vector<Region> &regions, const std::string &name) {
        const Region *found = nullptr;
        for (const Region &rg : regions) {
            if (rg.name == name) found = &rg;
        }
        return found;
    };
    const auto vectors_text = [](const Region &rg) {
        return std::to_string(rg.vectors) + " vectors of " + std::to_string(rg.stride) + " bytes in " +
               std::to_string(rg.elem_bytes) + "-byte values (" + std::to_string(rg.values) + " of them)";
    };
    // The values too: two regions of one stride can hold different numbers of values before
    // their padding.
    const auto same_vectors = [](const Region &a, const Region &b) {
        return a.stride == b.stride && a.vectors == b.vectors && a.elem_bytes == b.elem_bytes && a.values == b.values;
    };
    if (only.empty()) {
        const MoeSublayerShape &a = want.shape, &b = got.shape;
        if (a.routed.hidden != b.routed.hidden || a.routed.inter != b.routed.inter ||
            a.routed.num_experts != b.routed.num_experts || a.routed.top_k != b.routed.top_k ||
            a.shared_inter != b.shared_inter) {
            return "runs have different shapes";
        }
        for (const Region &rg : want_regions) {
            if (!find(got_regions, rg.name)) {
                return "runs have different layouts: region " + rg.name + " is traced in the expected run only";
            }
        }
        for (const Region &rg : got_regions) {
            const Region *w = find(want_regions, rg.name);
            if (!w) return "runs have different layouts: region " + rg.name + " is traced in the actual run only";
            if (!same_vectors(*w, rg)) {
                return "runs have different layouts: region " + rg.name + " is " + vectors_text(*w) +
                       " in the expected run and " + vectors_text(rg) + " in the actual run";
            }
            if (w->offset != rg.offset) {
                return "runs have different layouts: region " + rg.name + " is at byte " + std::to_string(w->offset) +
                       " of the expected run's scratch and at " + std::to_string(rg.offset) + " of the actual run's";
            }
        }
    }
    for (const std::string &name : only) {
        if (name == "out") {
            if (want.out.size() != got.out.size()) {
                return "out is " + std::to_string(want.out.size()) + " words in the expected run and " +
                       std::to_string(got.out.size()) + " in the actual run";
            }
            continue;
        }
        const Region *w = find(want_regions, name), *g = find(got_regions, name);
        if (!w || !g) {
            return "region " + name + " was asked for and is not in the layout of the " +
                   (w ? "actual" : g ? "expected" : "expected or the actual") + " run";
        }
        if (!same_vectors(*w, *g)) {
            return "region " + name + " is " + vectors_text(*w) + " in the expected run and " + vectors_text(*g) +
                   " in the actual run";
        }
    }
    return "";
}

// The FP32 values that come straight out of exp: SiLU and the sigmoid before their rounding.
// Two runs on one device agree on them bit for bit. A device and the host do not: their exp
// functions are a few ULP apart.
inline const std::vector<std::string> kExpStages = {"routed_silu_f32", "shared_silu_f32", "sig_f32"};

// Whether an FP32 word can be a device's value of an exp stage at all, however near the host's
// it is: a SiLU value is finite, and a sigmoid is a finite value in [0, 1], which -0.0 is not.
// The host's 1.0 and a device's 0x3f800001 are one ULP apart and round to one BF16 word.
inline bool exp_stage_value_possible(bool is_sig, uint32_t bits) {
    if ((bits & 0x7f800000u) == 0x7f800000u) return false;
    return !is_sig || bits <= 0x3f800000u;
}

// The FP32 sigmoid a run traced with kMoeTraceF32 left in its scratch: the anchor of the run's
// host reference (moe_sublayer_ref). NaN for a run without that trace or with a scratch that
// does not hold it: no device's sigmoid, so a reference anchored at it matches no run.
inline float traced_sig_f32(const SublayerImage &run) {
    float sig = f32_from_bits(0x7fc00000u);
    const uint64_t at = run.layout.sig_f32;
    if (at != kNoScratchRegion && at <= run.scratch.size() && run.scratch.size() - at >= 4) {
        memcpy(&sig, run.scratch.data() + at, 4);
    }
    return sig;
}

// Why an anchored reference cannot be compared this way, or nothing. Its gated vector and its
// output were computed from a device's sigmoid, so they match a device that carries any sigmoid
// through its combine consistently, a wrong one too. Only the comparison of the sigmoid itself
// tells: a call that compares either of the two must compare sig_f32 with them. And they are a
// reference for the run that traced that sigmoid alone: against a run that traced another, the
// anchor is the wrong one. Either side may be the anchored one.
inline std::string anchor_fault(const SublayerImage &want,
                                const SublayerImage &got,
                                const std::vector<Region> &want_regions,
                                const std::vector<Region> &got_regions,
                                const std::vector<std::string> &skip,
                                const std::vector<std::string> &only) {
    const auto side = [&](const SublayerImage &anchored, const std::vector<Region> &regions, const SublayerImage &other,
                          const std::string &which, const std::string &other_which) -> std::string {
        if (!anchored.sig_anchored) return "";
        const auto compared = [&](const char *name) {
            bool present = std::string(name) == "out";
            for (const Region &rg : regions) present = present || rg.name == name;
            return present && !named(skip, name) && (only.empty() || named(only, name));
        };
        if (!compared("gated_bf16") && !compared("out")) return "";
        if (!compared("sig_f32")) {
            return "the " + which + " run is anchored at the device's sigmoid: its gated vector and output cannot be "
                   "compared without sig_f32";
        }
        // Two references anchored at one sigmoid follow the same anchor.
        const uint32_t traced = other.sig_anchored ? other.sig_anchor_bits : f32_bits(traced_sig_f32(other));
        if (traced != anchored.sig_anchor_bits) {
            char buf[200];
            snprintf(buf, sizeof buf, "the %s run is anchored at the sigmoid 0x%08x, and the %s run %s 0x%08x",
                     which.c_str(), anchored.sig_anchor_bits, other_which.c_str(),
                     other.sig_anchored ? "is anchored at" : "traced", traced);
            return buf;
        }
        return "";
    };
    std::string fault = side(want, want_regions, got, "expected", "actual");
    if (fault.empty()) fault = side(got, got_regions, want, "actual", "expected");
    return fault;
}

// How a device's exp stages are compared with the host's, and what the comparison found. The
// three fields after max_ulp describe one comparison: first_image_difference clears them on
// entry, so an object that is used again holds nothing of the run before. A caller that wants
// them over several runs adds them up itself.
struct ExpStageDistance {
    uint32_t max_ulp = kExpMaxUlp;  // a value further from the host's is a difference
    uint32_t silu_max_ulp = 0;
    uint32_t sig_ulp = 0;
    // The device's sigmoid rounds to another BF16 word than the host's. Not a difference: the
    // reference is anchored at the device's sigmoid for this case (moe_combine_ref).
    bool sig_rounds_apart = false;
};

// The first value two images disagree on.
struct ImageDifference {
    bool found = false;
    // The region the value is in, "out", or "layout" when the images cannot be compared value by
    // value.
    std::string stage;
    // A value was found: `element` and the bits say which and what. False for "layout".
    bool located = false;
    bool ranked = false;  // the region holds one vector per route, and `rank` says which
    uint32_t rank = 0;
    // The expert routed at `rank`. Zero until a caller that knows the routes sets it
    // (name_expert).
    uint32_t expert = 0;
    uint64_t element = 0;
    uint32_t expected_bits = 0;
    uint32_t actual_bits = 0;
    // The difference as one line: "region [rank r] element i: expected 0x.., actual 0x..".
    std::string text;
};

// Fills in the expert of a difference in a ranked region from the routes of the run.
inline void name_expert(ImageDifference &diff, const uint32_t *expert_ids, uint32_t top_k) {
    if (diff.found && diff.ranked && diff.rank < top_k) diff.expert = expert_ids[diff.rank];
}

// Why want's flushed executions cannot be read element by element, or nothing: each must hold
// every value of its stages for want's shape.
inline std::string flushed_fault(const SublayerImage &want) {
    const size_t h = want.out.size();
    const size_t terms = h * want.shape.routed.top_k;
    for (const FlushedTail &e : want.flushed) {
        if (e.terms_bf16.size() != terms || e.sum_f32.size() != h || e.sum_bf16.size() != h || e.gated_bf16.size() != h ||
            e.out.size() != h) {
            return "the expected run's flushed execution \"" + e.name + "\" is not of its shape";
        }
    }
    return "";
}

// The flushed execution of want.flushed that each element of the hidden size follows in `got`,
// -1 for none. An element follows one when its values in the kUnderflowStages that the
// comparison compares are not all the reference's, and all are that execution's: the contract
// lets the weighted sum, the gate and the final add jointly match one execution with gradual
// underflow, FTZ alone or FTZ with DAZ, so a value is taken from an execution only together with
// the rest of its element. Empty when want has no flushed execution, or got another hidden size
// or top_k. An element that follows none is compared bit for bit, like every other value. Fills
// `tally`.
inline std::vector<int> flushed_elements(const SublayerImage &want,
                                         const SublayerImage &got,
                                         const std::vector<Region> &want_regions,
                                         const std::vector<Region> &got_regions,
                                         const std::vector<std::string> &skip,
                                         const std::vector<std::string> &only,
                                         UnderflowFlushes *tally) {
    const size_t h = want.out.size();
    if (want.flushed.empty() || got.out.size() != h || got.shape.routed.top_k != want.shape.routed.top_k) return {};
    const auto find = [](const std::vector<Region> &regions, const std::string &name) -> const Region * {
        const Region *found = nullptr;
        for (const Region &rg : regions) {
            if (rg.name == name) found = &rg;
        }
        return found;
    };
    // The compared stages, by their index in kUnderflowStages; "out" has no region.
    struct Stage {
        size_t index;
        const Region *want_rg;
        const Region *got_rg;
        uint32_t vectors;
    };
    std::vector<Stage> stages;
    for (size_t s = 0; s < kUnderflowStages.size(); ++s) {
        const std::string &name = kUnderflowStages[s];
        if (named(skip, name) || (!only.empty() && !named(only, name))) continue;
        if (name == "out") {
            stages.push_back({s, nullptr, nullptr, 1});
            continue;
        }
        const Region *a = find(want_regions, name);
        const Region *b = find(got_regions, name);
        if (!a || !b) continue;  // a layout without that trace
        if (a->values < h || b->values < h || a->vectors != b->vectors || a->elem_bytes != b->elem_bytes) return {};
        stages.push_back({s, a, b, a->vectors});
    }
    const auto image_value = [](const SublayerImage &img, const Region *rg, uint32_t t, size_t d) -> uint32_t {
        if (!rg) return img.out[d];
        uint32_t v = 0;
        memcpy(&v, img.scratch.data() + rg->offset + rg->stride * t + d * rg->elem_bytes, rg->elem_bytes);
        return v;
    };
    // In the order of kUnderflowStages.
    const auto tail_value = [h](const FlushedTail &e, size_t stage, uint32_t t, size_t d) -> uint32_t {
        switch (stage) {
            case 0: return e.terms_bf16[t * h + d];
            case 1: return f32_bits(e.sum_f32[d]);
            case 2: return e.sum_bf16[d];
            case 3: return e.gated_bf16[d];
            default: return e.out[d];
        }
    };
    uint64_t UnderflowFlushes::*const by_stage[] = {&UnderflowFlushes::terms_bf16, &UnderflowFlushes::sum_f32,
                                                     &UnderflowFlushes::sum_bf16, &UnderflowFlushes::gated_bf16,
                                                     &UnderflowFlushes::out};
    std::vector<int> follows(h, -1);
    for (size_t d = 0; d < h; ++d) {
        bool reference = true;
        for (const Stage &s : stages) {
            for (uint32_t t = 0; t < s.vectors; ++t) {
                if (image_value(want, s.want_rg, t, d) != image_value(got, s.got_rg, t, d)) reference = false;
            }
        }
        if (reference) continue;
        for (size_t e = 0; e < want.flushed.size() && follows[d] < 0; ++e) {
            bool all = true;
            for (const Stage &s : stages) {
                for (uint32_t t = 0; t < s.vectors; ++t) {
                    if (tail_value(want.flushed[e], s.index, t, d) != image_value(got, s.got_rg, t, d)) all = false;
                }
            }
            if (all) follows[d] = static_cast<int>(e);
        }
        if (follows[d] < 0 || !tally) continue;
        (want.flushed[follows[d]].name == "ftz_daz" ? tally->elements_ftz_daz : tally->elements_ftz) += 1;
        for (const Stage &s : stages) {
            for (uint32_t t = 0; t < s.vectors; ++t) {
                if (image_value(want, s.want_rg, t, d) != image_value(got, s.got_rg, t, d)) ++(tally->*by_stage[s.index]);
            }
        }
    }
    return follows;
}

// The first value two images disagree on. Both images must have one layout, unless `only` names
// the regions to compare, which are then looked up by name in each. `skip` names regions to
// leave out. The output is compared last, as "out".
// With `host_exp`, `want` is the host reference and `got` a device's run: the exp stages are
// then compared by ULP distance against host_exp->max_ulp, every other region bit for bit.
// The distance is for the values alone: the padding after the one sigmoid is compared bit for
// bit, and a device's value that no sigmoid or SiLU can have (exp_stage_value_possible) is a
// difference at any distance, also where the host's word is the same. So is such a value in the
// reference, reported as the reference's: no distance from it means anything.
// Where want carries flushed executions (SublayerImage::flushed, a host reference's), the values
// of an element in the kUnderflowStages may instead all be those of one of them
// (flushed_elements); `flushes` then counts what was taken so.
// A reference anchored at the device's sigmoid must have its sig_f32 compared whenever its gated
// vector or its output is, and be compared with the run that traced that sigmoid (anchor_fault).
// Images that cannot be compared value by value are a difference too, described as what it is
// (comparison_fault) before any value is read: an image whose regions do not tile its scratch or
// whose output is short, a name in `skip` or `only` that no region has, a region `only` names
// that a layout does not hold, or one that holds other vectors in the two runs.
inline bool first_image_difference(const SublayerImage &want,
                            const SublayerImage &got,
                            const std::vector<std::string> &skip,
                            const std::vector<std::string> &only,
                            ImageDifference &diff,
                            ExpStageDistance *host_exp = nullptr,
                            UnderflowFlushes *flushes = nullptr) {
    diff = ImageDifference{};
    if (flushes) *flushes = UnderflowFlushes{};
    const auto cannot_compare = [&diff](const std::string &why) {
        diff.found = true;
        diff.stage = "layout";
        diff.text = why;
        return true;
    };
    const auto value_differs = [&diff](const std::string &stage, bool ranked, uint32_t rank, uint64_t element, uint32_t want_bits,
                                       uint32_t got_bits, const char *text) {
        diff.found = true;
        diff.stage = stage;
        diff.located = true;
        diff.ranked = ranked;
        diff.rank = ranked ? rank : 0u;
        diff.element = element;
        diff.expected_bits = want_bits;
        diff.actual_bits = got_bits;
        diff.text = text;
        return true;
    };
    const auto want_regions = sublayer_regions(want.layout, want.shape);
    const auto got_regions = sublayer_regions(got.layout, got.shape);
    if (host_exp) {
        host_exp->silu_max_ulp = 0;
        host_exp->sig_ulp = 0;
        host_exp->sig_rounds_apart = false;
    }
    std::string unfit = comparison_fault(want, got, want_regions, got_regions, skip, only);
    if (unfit.empty()) unfit = anchor_fault(want, got, want_regions, got_regions, skip, only);
    if (unfit.empty()) unfit = flushed_fault(want);
    if (!unfit.empty()) return cannot_compare(unfit);
    if (only.empty() && (want.scratch.size() != got.scratch.size() || want_regions.size() != got_regions.size())) {
        return cannot_compare("runs have different layouts");
    }
    const std::vector<int> follows = flushed_elements(want, got, want_regions, got_regions, skip, only, flushes);
    const auto flushed_at = [&follows](uint64_t element) { return element < follows.size() && follows[element] >= 0; };
    uint64_t covered = 0;
    char buf[240];
    for (const Region &rg : want_regions) {
        covered += rg.stride * rg.vectors;
        if (named(skip, rg.name) || (!only.empty() && !named(only, rg.name))) continue;
        const bool by_distance = host_exp && named(kExpStages, rg.name);
        const bool is_sig = rg.name == "sig_f32";
        const bool ranked = rg.ranked;
        const bool underflow = named(kUnderflowStages, rg.name);
        const Region *other = nullptr;
        for (const Region &o : got_regions) {
            if (o.name == rg.name) other = &o;
        }
        if (!other || other->stride != rg.stride || other->vectors != rg.vectors) {
            return cannot_compare("region " + rg.name + " is missing from a run");
        }
        for (uint32_t t = 0; t < rg.vectors; ++t) {
            const uint8_t *a = want.scratch.data() + rg.offset + rg.stride * t;
            const uint8_t *b = got.scratch.data() + other->offset + rg.stride * t;
            if (!by_distance && memcmp(a, b, rg.stride) == 0) continue;
            for (uint64_t i = 0; i < rg.stride / rg.elem_bytes; ++i) {
                uint32_t va = 0, vb = 0;
                memcpy(&va, a + i * rg.elem_bytes, rg.elem_bytes);
                memcpy(&vb, b + i * rg.elem_bytes, rg.elem_bytes);
                const bool measured = by_distance && i < rg.values;
                // The distance of a value no sigmoid or SiLU can have is recorded too, so that
                // the statistics of a refused comparison do not read as within the bound.
                if (measured && va != vb) {
                    const uint32_t ulp = ulp_diff_f32_flushed(f32_from_bits(vb), f32_from_bits(va));
                    uint32_t &worst = is_sig ? host_exp->sig_ulp : host_exp->silu_max_ulp;
                    worst = std::max(worst, ulp);
                }
                if (measured && !exp_stage_value_possible(is_sig, va)) {
                    snprintf(buf, sizeof buf, "%s%s element %llu: the reference's 0x%08x is not %s", rg.name.c_str(),
                             ranked ? (" rank " + std::to_string(t)).c_str() : "",
                             static_cast<unsigned long long>(i), va,
                             is_sig ? "a sigmoid, a finite value in [0, 1]" : "a finite SiLU value");
                    return value_differs(rg.name, ranked, t, i, va, vb, buf);
                }
                if (measured && !exp_stage_value_possible(is_sig, vb)) {
                    snprintf(buf, sizeof buf, "%s%s element %llu: actual 0x%08x is not %s", rg.name.c_str(),
                             ranked ? (" rank " + std::to_string(t)).c_str() : "",
                             static_cast<unsigned long long>(i), vb,
                             is_sig ? "a sigmoid, a finite value in [0, 1]" : "a finite SiLU value");
                    return value_differs(rg.name, ranked, t, i, va, vb, buf);
                }
                if (va == vb) continue;
                if (underflow && flushed_at(i)) continue;
                if (measured) {
                    const float host = f32_from_bits(va), device = f32_from_bits(vb);
                    const uint32_t ulp = ulp_diff_f32_flushed(device, host);
                    if (is_sig && f32_to_bf16_rne(device) != f32_to_bf16_rne(host)) host_exp->sig_rounds_apart = true;
                    if (ulp <= host_exp->max_ulp) continue;
                    snprintf(buf, sizeof buf, "%s%s element %llu: expected 0x%08x, actual 0x%08x, %u ULP apart with %u allowed",
                             rg.name.c_str(), ranked ? (" rank " + std::to_string(t)).c_str() : "",
                             static_cast<unsigned long long>(i), va, vb, ulp, host_exp->max_ulp);
                    return value_differs(rg.name, ranked, t, i, va, vb, buf);
                }
                snprintf(buf, sizeof buf, "%s%s element %llu: expected 0x%0*x, actual 0x%0*x", rg.name.c_str(),
                         ranked ? (" rank " + std::to_string(t)).c_str() : "", static_cast<unsigned long long>(i),
                         static_cast<int>(rg.elem_bytes * 2), va, static_cast<int>(rg.elem_bytes * 2), vb);
                return value_differs(rg.name, ranked, t, i, va, vb, buf);
            }
        }
    }
    if (covered != want.scratch.size()) return cannot_compare("scratch regions do not tile the scratch");
    if (named(skip, "out") || (!only.empty() && !named(only, "out"))) return false;
    for (size_t i = 0; i < want.out.size(); ++i) {
        if (want.out[i] != got.out[i] && !flushed_at(i)) {
            snprintf(buf, sizeof buf, "out element %zu: expected 0x%04x, actual 0x%04x", i, want.out[i], got.out[i]);
            return value_differs("out", false, 0, i, want.out[i], got.out[i], buf);
        }
    }
    return false;
}

// The same comparison with the difference as one line in `where`, which is left as it is when
// the images agree.
inline bool first_image_difference(const SublayerImage &want,
                            const SublayerImage &got,
                            const std::vector<std::string> &skip,
                            const std::vector<std::string> &only,
                            std::string &where,
                            ExpStageDistance *host_exp = nullptr,
                            UnderflowFlushes *flushes = nullptr) {
    ImageDifference diff;
    if (!first_image_difference(want, got, skip, only, diff, host_exp, flushes)) return false;
    where = diff.text;
    return true;
}

// Every BF16 stage and the output: what a run without trace has in common with a traced one.
inline const std::vector<std::string> kBf16Stages = {"logits_bf16",      "routed_gate_up_bf16", "routed_mid_bf16",
                                              "routed_down_bf16", "routed_sum_bf16",     "shared_gate_up_bf16",
                                              "shared_mid_bf16",  "shared_down_bf16",    "shared_gate_bf16",
                                              "out"};

inline void put(std::vector<uint8_t> &scratch, uint64_t offset, const void *src, size_t bytes) {
    memcpy(scratch.data() + offset, src, bytes);
}

// The byte a sublayer run's scratch is filled with before the run: test_sublayer's run_sublayer
// and the runs of real_sublayer.h fill it so, and the host tests' runs do too.
constexpr uint8_t kRunScratchCanary = 0xEE;

// The host reference laid out like the fully traced run `like`, so that first_image_difference
// can name a mismatch. The exp stages hold the host's own values: compare them by distance, with
// an ExpStageDistance. Only `like`'s shape, layout and sizes are taken, not its bytes: the bytes
// between the values (after the gate's four words, after the one sigmoid, past a rank's vector)
// are kRunScratchCanary, so a run that wrote there differs from the reference.
inline SublayerImage reference_image(const SublayerImage &like, const SublayerReference &ref) {
    SublayerImage img = like;
    img.scratch.assign(like.scratch.size(), kRunScratchCanary);
    const MoeSublayerLayout &l = like.layout;
    const RoutedScratchLayout &r = l.routed_layout;
    const size_t n = static_cast<size_t>(like.shape.routed.inter);
    const size_t h = static_cast<size_t>(like.shape.routed.hidden);
    const size_t sn = static_cast<size_t>(like.shape.shared_inter);
    const size_t e = like.shape.routed.num_experts;
    std::vector<uint8_t> &s = img.scratch;
    put(s, l.logits_bf16, ref.logits_bf16.data(), e * 2);
    put(s, l.logits_f32, ref.logits_f32.data(), e * 4);
    for (uint32_t t = 0; t < like.shape.routed.top_k; ++t) {
        put(s, l.routed + r.gate_up_bf16 + t * r.gate_up_bf16_stride, ref.routed.gate_up_bf16[t].data(), n * 4);
        put(s, l.routed + r.mid_bf16 + t * r.mid_bf16_stride, ref.routed.mid_bf16[t].data(), n * 2);
        put(s, l.routed + r.down_bf16 + t * r.down_bf16_stride, ref.routed.down_bf16[t].data(), h * 2);
        put(s, l.routed + r.gate_up_f32 + t * r.gate_up_f32_stride, ref.routed.gate_up_f32[t].data(), n * 8);
        put(s, l.routed + r.silu_f32 + t * r.inter_f32_stride, ref.routed.silu_f32[t].data(), n * 4);
        put(s, l.routed + r.mid_f32 + t * r.inter_f32_stride, ref.routed.mid_f32[t].data(), n * 4);
        put(s, l.routed + r.down_f32 + t * r.down_f32_stride, ref.routed.down_f32[t].data(), h * 4);
        put(s, l.routed + r.terms_bf16 + t * r.terms_bf16_stride, ref.routed.terms_bf16[t].data(), h * 2);
    }
    put(s, l.routed + r.sum_f32, ref.routed.sum_f32.data(), h * 4);
    put(s, l.routed_sum_bf16, ref.routed.routed_bf16.data(), h * 2);
    put(s, l.shared_gate_up_bf16, ref.shared_gate_up_bf16.data(), sn * 4);
    put(s, l.shared_gate_up_f32, ref.shared_gate_up_f32.data(), sn * 8);
    put(s, l.shared_silu_f32, ref.shared_silu_f32.data(), sn * 4);
    put(s, l.shared_mid_bf16, ref.shared_mid_bf16.data(), sn * 2);
    put(s, l.shared_mid_f32, ref.shared_mid_f32.data(), sn * 4);
    put(s, l.shared_down_bf16, ref.shared_down_bf16.data(), h * 2);
    put(s, l.shared_down_f32, ref.shared_down_f32.data(), h * 4);
    // The gate: row 0 is s, the three pad rows give +0.0.
    const uint16_t gate16[4] = {ref.gate_bf16, 0, 0, 0};
    const float gate32[4] = {ref.gate_f32, 0.0f, 0.0f, 0.0f};
    put(s, l.shared_gate_bf16, gate16, 8);
    put(s, l.shared_gate_f32, gate32, 16);
    put(s, l.sig_f32, &ref.sig_f32, 4);
    put(s, l.gated_bf16, ref.gated_bf16.data(), h * 2);
    img.out = ref.out_bf16;
    img.sig_anchored = ref.sig_anchored;
    img.sig_anchor_bits = ref.sig_anchor_bits;
    return img;
}

// The executions of the kUnderflowStages a device that flushes FP32 subnormals may give for the
// reference `ref` of `shape`, FTZ alone and then FTZ with DAZ, from the reference's own inputs to
// them: its routed down vectors and route weights, the sigmoid it rounds (the device's when it is
// anchored) and its shared down vector. For a host comparison that takes the underflow rule: put
// them in the reference's image (SublayerImage::flushed). `ref` must hold every vector of the
// shape (reference_size_fault).
inline std::vector<FlushedTail> flushed_tails(const MoeSublayerShape &shape, const SublayerReference &ref) {
    const uint32_t k = shape.routed.top_k;
    const int32_t hidden = shape.routed.hidden;
    const size_t h = static_cast<size_t>(hidden);
    std::vector<uint16_t> down(h * k);
    for (uint32_t t = 0; t < k; ++t) memcpy(down.data() + h * t, ref.routed.down_bf16[t].data(), h * 2);
    const float sig = ref.sig_anchored ? f32_from_bits(ref.sig_anchor_bits) : ref.sig_f32;
    std::vector<FlushedTail> tails;
    for (const bool daz : {false, true}) {
        FlushedTail e;
        e.name = daz ? "ftz_daz" : "ftz";
        e.terms_bf16.resize(h * k);
        e.sum_f32.resize(h);
        e.sum_bf16.resize(h);
        e.gated_bf16.resize(h);
        e.out.resize(h);
        weighted_sum_bf16_ref_ftz(down.data(), h, k, hidden, ref.routes.weights, daz, e.sum_bf16.data(), e.sum_f32.data(),
                                  e.terms_bf16.data(), h);
        moe_combine_ref_ftz(sig, ref.shared_down_bf16.data(), e.sum_bf16.data(), hidden, daz, e.out.data(),
                            e.gated_bf16.data());
        tails.push_back(std::move(e));
    }
    return tails;
}

}  // namespace stbl::metal::compute::fixtures
