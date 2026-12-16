#pragma once

// What a sublayer left in its scratch and its output, region by region: the regions of a
// layout in the order their values are computed in, the first value two runs disagree on, and
// the host reference laid out like a run.

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "sublayer_fixtures.h"

namespace stbl::metal::compute::fixtures {

using stbl::models::qwen4_moe::metal::kNoScratchRegion;
using stbl::models::qwen4_moe::metal::MoeSublayerLayout;
using stbl::models::qwen4_moe::metal::MoeSublayerShape;
using stbl::models::qwen4_moe::metal::RoutedScratchLayout;

// The bytes one sublayer left behind.
struct SublayerImage {
    MoeSublayerShape shape;
    MoeSublayerLayout layout;
    std::vector<uint8_t> scratch;  // layout.total_bytes
    std::vector<uint16_t> out;
};

struct Region {
    std::string name;
    uint64_t offset;   // from the start of the sublayer's scratch
    uint64_t stride;   // bytes from one rank's vector to the next, and compared per vector
    uint32_t vectors;  // 1 where the stage has no ranks
    uint32_t elem_bytes;
};

// The regions of a layout in the order the values are computed in, so that the first region
// two runs disagree on is the first stage that went wrong.
inline std::vector<Region> sublayer_regions(const MoeSublayerLayout &l, const MoeSublayerShape &shape) {
    const uint32_t k = shape.routed.top_k;
    const uint64_t experts = shape.routed.num_experts;
    const uint64_t hidden = static_cast<uint64_t>(shape.routed.hidden);
    const uint64_t inter = static_cast<uint64_t>(shape.shared_inter);
    const RoutedScratchLayout &r = l.routed_layout;
    std::vector<Region> out;
    const auto one = [&](const char *name, uint64_t offset, uint64_t bytes, uint32_t elem) {
        if (offset != kNoScratchRegion) out.push_back({name, offset, (bytes + 15ull) & ~15ull, 1, elem});
    };
    const auto ranked = [&](const char *name, uint64_t offset, uint64_t stride, uint32_t elem) {
        if (offset != kNoScratchRegion) out.push_back({name, l.routed + offset, stride, k, elem});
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
    if (r.sum_f32 != kNoScratchRegion) out.push_back({"routed_sum_f32", l.routed + r.sum_f32, hidden * 4, 1, 4});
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

// The FP32 values that come straight out of exp: SiLU and the sigmoid before their rounding.
// Two runs on one device agree on them bit for bit. A device and the host do not: their exp
// functions are a few ULP apart.
inline const std::vector<std::string> kExpStages = {"routed_silu_f32", "shared_silu_f32", "sig_f32"};

// How a device's exp stages are compared with the host's, and what the comparison found.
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

// The first value two images disagree on. Both images must have one layout, unless `only` names
// the regions to compare, which are then looked up by name in each. `skip` names regions to
// leave out. The output is compared last, as "out".
// With `host_exp`, `want` is the host reference and `got` a device's run: the exp stages are
// then compared by ULP distance against host_exp->max_ulp, every other region bit for bit.
inline bool first_image_difference(const SublayerImage &want,
                            const SublayerImage &got,
                            const std::vector<std::string> &skip,
                            const std::vector<std::string> &only,
                            ImageDifference &diff,
                            ExpStageDistance *host_exp = nullptr) {
    diff = ImageDifference{};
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
    if (only.empty() && (want.scratch.size() != got.scratch.size() || want_regions.size() != got_regions.size())) {
        return cannot_compare("runs have different layouts");
    }
    uint64_t covered = 0;
    char buf[240];
    for (const Region &rg : want_regions) {
        covered += rg.stride * rg.vectors;
        if (named(skip, rg.name) || (!only.empty() && !named(only, rg.name))) continue;
        const bool by_distance = host_exp && named(kExpStages, rg.name);
        const bool is_sig = rg.name == "sig_f32";
        const bool ranked = rg.vectors > 1;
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
            if (memcmp(a, b, rg.stride) == 0) continue;
            for (uint64_t i = 0; i < rg.stride / rg.elem_bytes; ++i) {
                uint32_t va = 0, vb = 0;
                memcpy(&va, a + i * rg.elem_bytes, rg.elem_bytes);
                memcpy(&vb, b + i * rg.elem_bytes, rg.elem_bytes);
                if (va == vb) continue;
                if (by_distance) {
                    const float host = f32_from_bits(va), device = f32_from_bits(vb);
                    const uint32_t ulp = ulp_diff_f32_flushed(device, host);
                    uint32_t &worst = is_sig ? host_exp->sig_ulp : host_exp->silu_max_ulp;
                    worst = std::max(worst, ulp);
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
        if (want.out[i] != got.out[i]) {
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
                            ExpStageDistance *host_exp = nullptr) {
    ImageDifference diff;
    if (!first_image_difference(want, got, skip, only, diff, host_exp)) return false;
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

// The FP32 sigmoid a run traced with kMoeTraceF32 left in its scratch: the anchor of the run's
// host reference (moe_sublayer_ref).
inline float traced_sig_f32(const SublayerImage &run) {
    float sig = 0.0f;
    memcpy(&sig, run.scratch.data() + run.layout.sig_f32, 4);
    return sig;
}

// The host reference laid out like the fully traced run `like`, so that first_image_difference
// can name a mismatch. The exp stages hold the host's own values: compare them by distance, with
// an ExpStageDistance.
inline SublayerImage reference_image(const SublayerImage &like, const SublayerReference &ref) {
    SublayerImage img = like;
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
    return img;
}

}  // namespace stbl::metal::compute::fixtures
