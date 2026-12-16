#pragma STDC FP_CONTRACT OFF

// Device tests of Phase 2.4: the weighted sum and the multi-vector SwiGLU on their own, then
// eight routed experts composed in caller-owned command batches. The F11 path is compared with
// the Metal BF16 path at every rank and stage, and the BF16 path with a host reference.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/routed_experts.h"
#include "device_experts.h"
#include "report.h"
#include "routed_fixtures.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::models::qwen4_moe::metal;

int g_failures = 0;

void fail(const char *name, const std::string &msg) {
    fprintf(stderr, "FAIL [%s]: %s\n", name, msg.c_str());
    ++g_failures;
}

#define CHECK(cond, name, msg)            \
    do {                                  \
        if (!(cond)) fail((name), (msg)); \
    } while (0)

constexpr uint8_t kCanary = 0xEE;
constexpr uint64_t kGuardBytes = 64;

bool all_canary(const uint8_t *p, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) {
        if (p[i] != kCanary) return false;
    }
    return true;
}

using fixtures::bytes_of;
using fixtures::DeviceExperts;
using fixtures::exception_buffer_bytes;
using fixtures::F11Placement;
using fixtures::load_bf16;
using fixtures::load_f11;

struct RouteSpec {
    const char *name;
    uint32_t ids[kMaxRoutedExperts];
    float weights[kMaxRoutedExperts];
};

RoutedExpertsRequest make_request(const RoutedShape &shape,
                                  const RouteSpec &route,
                                  const std::vector<ReadyExpertSlot> &slots,
                                  const DeviceBuffer &x,
                                  const DeviceBuffer &scratch,
                                  uint64_t scratch_offset,
                                  uint64_t scratch_bytes,
                                  const DeviceBuffer &out,
                                  uint64_t out_offset,
                                  uint32_t trace_flags) {
    RoutedExpertsRequest req;
    req.shape = shape;
    for (uint32_t t = 0; t < shape.top_k; ++t) {
        req.expert_ids[t] = route.ids[t];
        req.weights[t] = route.weights[t];
    }
    req.slots = slots.data();
    req.slot_count = slots.size();
    req.input = &x;
    req.input_slice = x.slice(0, static_cast<uint64_t>(shape.hidden) * 2ull);
    req.scratch = &scratch;
    req.scratch_slice = scratch.slice(scratch_offset, scratch_bytes);
    req.output = &out;
    req.output_slice = out.slice(out_offset, static_cast<uint64_t>(shape.hidden) * 2ull);
    req.trace_flags = trace_flags;
    return req;
}

// What one completed submission left behind.
struct RunOutput {
    bool ok = false;
    RoutedScratchLayout layout;
    uint32_t top_k = 0;
    std::vector<uint8_t> scratch;  // layout.total_bytes
    std::vector<uint16_t> routed;
    GemvTiming timing;
};

uint64_t g_routed_submissions = 0;
uint64_t g_weighted_sum_submissions = 0;
uint64_t g_swiglu_submissions = 0;

inline float flush_f32_subnormal(float x) {
    const uint32_t u = f32_bits(x);
    if (((u & 0x7f800000u) == 0u) && ((u & 0x007fffffu) != 0u)) {
        return f32_from_bits(u & 0x80000000u);
    }
    return x;
}

void weighted_sum_bf16_ref_ftz(const uint16_t *inputs_bf16,
                               size_t input_stride_elems,
                               uint32_t count,
                               int32_t dim,
                               const float *weights,
                               bool flush_inputs,
                               uint16_t *sum_bf16,
                               float *sum_f32_opt,
                               uint16_t *terms_bf16_opt,
                               size_t terms_stride_elems) {
    if (dim <= 0 || count == 0) return;
    const size_t dim_u = static_cast<size_t>(dim);
    const size_t in_stride = input_stride_elems != 0 ? input_stride_elems : dim_u;
    const size_t out_terms_stride = terms_stride_elems != 0 ? terms_stride_elems : dim_u;
    for (size_t d = 0; d < dim_u; ++d) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t t = 0; t < count; ++t) {
            float y = bf16_to_f32(inputs_bf16[static_cast<size_t>(t) * in_stride + d]);
            float w = bf16_to_f32(f32_to_bf16_rne(weights[t]));
            if (flush_inputs) {
                y = flush_f32_subnormal(y);
                w = flush_f32_subnormal(w);
            }
            const float prod = flush_f32_subnormal(y * w);
            const uint16_t term = f32_to_bf16_rne(prod);
            if (terms_bf16_opt) terms_bf16_opt[static_cast<size_t>(t) * out_terms_stride + d] = term;
            float term_f = bf16_to_f32(term);
            if (flush_inputs) term_f = flush_f32_subnormal(term_f);
            acc[t & 3u] = flush_f32_subnormal(acc[t & 3u] + term_f);
        }
        float v = acc[0];
        v = flush_f32_subnormal(v + acc[1]);
        v = flush_f32_subnormal(v + acc[2]);
        v = flush_f32_subnormal(v + acc[3]);
        if (sum_f32_opt) sum_f32_opt[d] = v;
        if (sum_bf16) sum_bf16[d] = f32_to_bf16_rne(v);
    }
}

// One request in a batch of its own, with canaries around its scratch and its output.
RunOutput run_routed(const Dispatcher &disp,
                     const std::string &tag,
                     const RoutedShape &shape,
                     const RouteSpec &route,
                     const std::vector<ReadyExpertSlot> &slots,
                     const std::vector<uint16_t> &x,
                     uint32_t trace_flags,
                     const F11GemvVariant &gate_up_variant = kF11ControlVariant,
                     const F11GemvVariant &down_variant = kF11ControlVariant) {
    RunOutput out;
    out.top_k = shape.top_k;
    ComputeError err;
    if (!routed_scratch_layout(shape, trace_flags, out.layout, err)) {
        fail(tag.c_str(), err.format());
        return out;
    }
    const uint64_t total = out.layout.total_bytes;
    const uint64_t out_bytes = static_cast<uint64_t>(shape.hidden) * 2ull;
    DeviceBuffer x_buf, scratch_buf, out_buf;
    if (!disp.alloc_shared(x.size() * 2ull, x_buf, err) ||
        !disp.alloc_shared(total + 2 * kGuardBytes, scratch_buf, err) ||
        !disp.alloc_shared(out_bytes + 2 * kGuardBytes, out_buf, err)) {
        fail(tag.c_str(), err.format());
        return out;
    }
    memcpy(x_buf.contents(), x.data(), x.size() * 2ull);
    memset(scratch_buf.contents(), kCanary, total + 2 * kGuardBytes);
    memset(out_buf.contents(), kCanary, out_bytes + 2 * kGuardBytes);

    RoutedExpertsRequest req =
        make_request(shape, route, slots, x_buf, scratch_buf, kGuardBytes, total, out_buf, kGuardBytes, trace_flags);
    req.gate_up_variant = gate_up_variant;
    req.down_variant = down_variant;
    CommandBatch batch;
    RoutedExpertsPlan plan;
    if (!disp.begin_batch(batch, err) || !encode_routed_experts(disp, batch, req, plan, err) ||
        !disp.commit(batch, err) || !disp.wait(batch, out.timing, err)) {
        fail(tag.c_str(), err.format());
        return out;
    }
    ++g_routed_submissions;
    CHECK(batch.dispatches() == plan.dispatches && out.timing.dispatches == plan.dispatches, tag.c_str(),
          "dispatch count differs from the plan");
    CHECK(all_canary(bytes_of(scratch_buf), kGuardBytes) &&
              all_canary(bytes_of(scratch_buf) + kGuardBytes + total, kGuardBytes) &&
              all_canary(bytes_of(out_buf), kGuardBytes) &&
              all_canary(bytes_of(out_buf) + kGuardBytes + out_bytes, kGuardBytes),
          tag.c_str(), "a dispatch wrote outside the scratch or the output slice");
    CHECK(memcmp(x_buf.contents(), x.data(), x.size() * 2ull) == 0, tag.c_str(), "the input was modified");
    out.scratch.assign(bytes_of(scratch_buf) + kGuardBytes, bytes_of(scratch_buf) + kGuardBytes + total);
    out.routed.resize(static_cast<size_t>(shape.hidden));
    memcpy(out.routed.data(), bytes_of(out_buf) + kGuardBytes, out_bytes);
    out.ok = true;
    return out;
}

struct Region {
    const char *name;
    uint64_t offset;
    uint64_t stride;  // bytes from one rank's vector to the next, and of one vector
    uint32_t vectors;
    uint32_t elem_bytes;
};

std::vector<Region> scratch_regions(const RoutedScratchLayout &l, uint32_t top_k) {
    std::vector<Region> r = {
        {"gate_up_bf16", l.gate_up_bf16, l.gate_up_bf16_stride, top_k, 2},
        {"mid_bf16", l.mid_bf16, l.mid_bf16_stride, top_k, 2},
        {"down_bf16", l.down_bf16, l.down_bf16_stride, top_k, 2},
    };
    if (l.gate_up_f32 != kNoScratchRegion) {
        r.push_back({"gate_up_f32", l.gate_up_f32, l.gate_up_f32_stride, top_k, 4});
        r.push_back({"silu_f32", l.silu_f32, l.inter_f32_stride, top_k, 4});
        r.push_back({"mid_f32", l.mid_f32, l.inter_f32_stride, top_k, 4});
        r.push_back({"down_f32", l.down_f32, l.down_f32_stride, top_k, 4});
        r.push_back({"sum_f32", l.sum_f32, l.down_f32_stride, 1, 4});
    }
    if (l.terms_bf16 != kNoScratchRegion) {
        r.push_back({"terms_bf16", l.terms_bf16, l.terms_bf16_stride, top_k, 2});
    }
    return r;
}

// The first value two runs of one layout disagree on, as "region rank r element i: expected
// 0x.., actual 0x..". Regions tile the scratch, so every byte is compared unless `skip` names
// a region to leave out.
bool first_difference(const RunOutput &want, const RunOutput &got, const char *skip, std::string &where) {
    if (!want.ok || !got.ok) {
        where = "a run did not complete";
        return true;
    }
    if (want.scratch.size() != got.scratch.size() || want.routed.size() != got.routed.size()) {
        where = "runs have different layouts";
        return true;
    }
    uint64_t covered = 0;
    char buf[160];
    for (const Region &rg : scratch_regions(want.layout, want.top_k)) {
        covered += rg.stride * rg.vectors;
        if (skip && strcmp(skip, rg.name) == 0) continue;
        for (uint32_t t = 0; t < rg.vectors; ++t) {
            const uint64_t at = rg.offset + rg.stride * t;
            if (memcmp(want.scratch.data() + at, got.scratch.data() + at, rg.stride) == 0) continue;
            for (uint64_t i = 0; i < rg.stride / rg.elem_bytes; ++i) {
                uint32_t a = 0, b = 0;
                memcpy(&a, want.scratch.data() + at + i * rg.elem_bytes, rg.elem_bytes);
                memcpy(&b, got.scratch.data() + at + i * rg.elem_bytes, rg.elem_bytes);
                if (a != b) {
                    snprintf(buf, sizeof buf, "%s rank %u element %llu: expected 0x%0*x, actual 0x%0*x", rg.name, t,
                             static_cast<unsigned long long>(i), static_cast<int>(rg.elem_bytes * 2), a,
                             static_cast<int>(rg.elem_bytes * 2), b);
                    where = buf;
                    return true;
                }
            }
        }
    }
    if (covered != want.scratch.size()) {
        where = "scratch regions do not tile the scratch";
        return true;
    }
    for (size_t i = 0; i < want.routed.size(); ++i) {
        if (want.routed[i] != got.routed[i]) {
            snprintf(buf, sizeof buf, "routed element %zu: expected 0x%04x, actual 0x%04x", i, want.routed[i],
                     got.routed[i]);
            where = buf;
            return true;
        }
    }
    return false;
}

void expect_same(const std::string &tag, const std::string &what, const RunOutput &want, const RunOutput &got,
                 const char *skip = nullptr) {
    std::string where;
    CHECK(!first_difference(want, got, skip, where), tag.c_str(), what + ": " + where);
}

// The host reference laid out like `like`, so first_difference can name a mismatch. SiLU before
// rounding is not part of the reference (the device's exp differs from the host's by a few
// ULP); its region keeps the device's values and callers skip it.
RunOutput reference_image(const RoutedShape &shape, const RunOutput &like, const fixtures::RoutedReference &ref) {
    RunOutput img = like;
    const RoutedScratchLayout &l = like.layout;
    const size_t n = static_cast<size_t>(shape.inter);
    const size_t h = static_cast<size_t>(shape.hidden);
    for (uint32_t t = 0; t < like.top_k; ++t) {
        memcpy(img.scratch.data() + l.gate_up_bf16 + t * l.gate_up_bf16_stride, ref.gate_up_bf16[t].data(), n * 4);
        memcpy(img.scratch.data() + l.mid_bf16 + t * l.mid_bf16_stride, ref.mid_bf16[t].data(), n * 2);
        memcpy(img.scratch.data() + l.down_bf16 + t * l.down_bf16_stride, ref.down_bf16[t].data(), h * 2);
        if (l.gate_up_f32 != kNoScratchRegion) {
            memcpy(img.scratch.data() + l.gate_up_f32 + t * l.gate_up_f32_stride, ref.gate_up_f32[t].data(), n * 8);
            memcpy(img.scratch.data() + l.mid_f32 + t * l.inter_f32_stride, ref.mid_f32[t].data(), n * 4);
            memcpy(img.scratch.data() + l.down_f32 + t * l.down_f32_stride, ref.down_f32[t].data(), h * 4);
        }
        if (l.terms_bf16 != kNoScratchRegion) {
            memcpy(img.scratch.data() + l.terms_bf16 + t * l.terms_bf16_stride, ref.terms_bf16[t].data(), h * 2);
        }
    }
    if (l.sum_f32 != kNoScratchRegion) memcpy(img.scratch.data() + l.sum_f32, ref.sum_f32.data(), h * 4);
    img.routed = ref.routed_bf16;
    return img;
}

// A run without trace against a traced run of the same request: the three BF16 regions come
// first in both layouts, so the untraced scratch is a prefix of the traced one.
void expect_same_untraced(const std::string &tag, const std::string &what, const RunOutput &traced,
                          const RunOutput &plain) {
    CHECK(traced.ok && plain.ok && plain.scratch.size() <= traced.scratch.size() &&
              memcmp(plain.scratch.data(), traced.scratch.data(), plain.scratch.size()) == 0 &&
              plain.routed == traced.routed,
          tag.c_str(), what + ": a run without trace differs from the traced run");
}

std::vector<uint32_t> identity_order(size_t n) {
    std::vector<uint32_t> o(n);
    for (size_t i = 0; i < n; ++i) o[i] = static_cast<uint32_t>(i);
    return o;
}

// A fixed permutation with no fixed point for n > 1.
std::vector<uint32_t> shuffled_order(size_t n, uint64_t seed) {
    std::vector<uint32_t> o = identity_order(n);
    for (size_t i = n; i > 1; --i) {
        const size_t j = static_cast<size_t>(fixtures::mix64(seed + i) % (i - 1));  // Sattolo: one cycle
        std::swap(o[i - 1], o[j]);
    }
    return o;
}

struct CaseReport {
    std::string name;
    bool passed = false;
};

}  // namespace

int main(int argc, char **argv) {
    std::string kernels_path = "kernels.metal";
    std::string json_path;
    std::string runs_dir;
    uint64_t seed = 1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernels_path = argv[++i];
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (strcmp(argv[i], "--runs-dir") == 0 && i + 1 < argc) runs_dir = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    }

    RunHeader header;
    header.kind = "routed_experts_gate";
    header.run_id = make_run_id();
    header.started_utc = utc_now_iso();
    header.seed = seed;
#ifdef STBL_REPO_REVISION
    header.repo_revision = STBL_REPO_REVISION;
#else
    header.repo_revision = "unknown";
#endif
    const std::string report_name = "phase2-metal-routed.json";

    std::unique_ptr<Dispatcher> disp_ptr;
    ComputeError err;
    if (!Dispatcher::create(kernels_path, "", disp_ptr, err) || !disp_ptr) {
        fprintf(stderr, "FATAL: Dispatcher::create failed: %s\n", err.format().c_str());
        PathRedactor redact;
        redact.add(kernels_path, "<kernels>");
        if (const char *home = getenv("HOME")) redact.add(home, "<home>");
        write_run_reports(json_path, runs_dir, header.run_id, report_name,
                          failure_report_json(header, "dispatcher_create", err.field,
                                              redact.apply("Dispatcher::create failed: " + err.format())));
        return 1;
    }
    const Dispatcher &disp = *disp_ptr;
    std::vector<CaseReport> reports;
    uint64_t wsum_subnormal_checked = 0;
    uint64_t wsum_subnormal_ftz_diffs = 0;
    uint64_t wsum_subnormal_unexpected_diffs = 0;

    // 1. The weighted sum kernel against the host reference: the hand-computed cases that pin
    // the accumulator order and both roundings, then dense vectors for every term count, with
    // strides wider than the vectors and canaries in the gaps.
    {
        const int before = g_failures;
        for (const auto &c : fixtures::weighted_sum_hand_cases()) {
            DeviceBuffer in, s16, s32;
            const bool alloc_ok =
                disp.alloc_shared(16, in, err) && disp.alloc_shared(2, s16, err) && disp.alloc_shared(4, s32, err);
            CHECK(alloc_ok, c.label, err.format());
            if (!alloc_ok) continue;
            memcpy(in.contents(), c.in, 16);
            memset(s16.contents(), kCanary, 2);
            memset(s32.contents(), kCanary, 4);
            WeightedSumView v;
            v.dim = 1;
            v.count = c.count;
            for (uint32_t t = 0; t < 8; ++t) v.weights[t] = f32_from_bits(c.w_bits[t]);
            v.inputs_bf16 = in.slice(0, 16);
            v.sum_bf16 = s16.slice(0, 2);
            v.sum_f32 = s32.slice(0, 4);
            v.output_flags = kOutputBf16 | kOutputF32;
            const bool ran_ws = disp.run_weighted_sum(v, {&in, &s16, &s32, nullptr}, err);
            CHECK(ran_ws, c.label, err.format());
            if (!ran_ws) continue;
            ++g_weighted_sum_submissions;
            uint16_t got16 = 0;
            uint32_t got32 = 0;
            memcpy(&got16, s16.contents(), 2);
            memcpy(&got32, s32.contents(), 4);
            char msg[96];
            snprintf(msg, sizeof msg, "got f32 0x%08x bf16 0x%04x, want 0x%08x 0x%04x", got32, got16, c.want_f32,
                     c.want_bf16);
            CHECK(got32 == c.want_f32 && got16 == c.want_bf16, c.label, msg);
        }

        // Normal-domain edge cases: smallest normals, exact cancellation to +0.0, signed-zero
        // terms (-0.0 * +1, +0.0 * -1, -1 * +0, +1 * -0), normal*normal -> smallest normal, and
        // large finite normals. Must agree bit for bit with the host reference.
        {
            struct NormalEdgeCase {
                const char *label;
                uint32_t count;
                uint16_t in[8];
                uint32_t w_bits[8];
            };
            const uint32_t one = 0x3f800000u;
            const uint32_t n_one = 0xbf800000u;
            const uint32_t p_zero = 0x00000000u;
            const uint32_t n_zero = 0x80000000u;
            const NormalEdgeCase norm_cases[] = {
                {"wsum_norm_min_pos", 1, {0x0080u}, {one}},
                {"wsum_norm_min_neg", 1, {0x8080u}, {one}},
                {"wsum_norm_min_cancel", 2, {0x0080u, 0x8080u}, {one, one}},
                {"wsum_norm_diff_stays_norm", 2, {0x0100u, 0x8080u}, {one, one}},
                {"wsum_norm_neg_zero_terms", 4, {0x8000u, 0x0000u, 0xbf80u, 0x3f80u}, {one, n_one, p_zero, n_zero}},
                {"wsum_norm_mul_min_pos", 1, {0x2000u}, {0x20000000u}},
                {"wsum_norm_mul_min_cancel", 2, {0x2000u, 0xa000u}, {0x20000000u, 0x20000000u}},
                {"wsum_norm_large_finite", 2, {0x7e00u, 0x7e00u}, {one, one}},
            };
            for (const auto &nc : norm_cases) {
                float w[8] = {};
                for (uint32_t t = 0; t < 8; ++t) w[t] = f32_from_bits(nc.w_bits[t]);
                uint16_t ref16 = 0;
                float ref32 = 0.0f;
                std::vector<uint16_t> ref_terms(nc.count, 0);
                weighted_sum_bf16_ref(nc.in, 0, nc.count, 1, w, &ref16, &ref32, ref_terms.data(), 0);
                DeviceBuffer in, s16, s32, terms;
                const bool alloc_ok = disp.alloc_shared(16, in, err) && disp.alloc_shared(2, s16, err) &&
                                      disp.alloc_shared(4, s32, err) && disp.alloc_shared(nc.count * 2ull, terms, err);
                CHECK(alloc_ok, nc.label, err.format());
                if (!alloc_ok) continue;
                memcpy(in.contents(), nc.in, 16);
                memset(s16.contents(), kCanary, 2);
                memset(s32.contents(), kCanary, 4);
                memset(terms.contents(), kCanary, nc.count * 2ull);
                WeightedSumView v;
                v.dim = 1;
                v.count = nc.count;
                for (uint32_t t = 0; t < nc.count; ++t) v.weights[t] = w[t];
                v.inputs_bf16 = in.slice(0, 16);
                v.sum_bf16 = s16.slice(0, 2);
                v.sum_f32 = s32.slice(0, 4);
                v.terms_bf16 = terms.slice(0, nc.count * 2ull);
                v.output_flags = kOutputBf16 | kOutputF32 | kOutputTerms;
                const bool ran_ws = disp.run_weighted_sum(v, {&in, &s16, &s32, &terms}, err);
                CHECK(ran_ws, nc.label, err.format());
                if (!ran_ws) continue;
                ++g_weighted_sum_submissions;
                uint16_t got16 = 0;
                uint32_t got32 = 0;
                memcpy(&got16, s16.contents(), 2);
                memcpy(&got32, s32.contents(), 4);
                CHECK(got32 == f32_bits(ref32) && got16 == ref16 &&
                          memcmp(terms.contents(), ref_terms.data(), nc.count * 2ull) == 0,
                      nc.label, "normal-domain edge case differed from host reference");
            }
        }

        // Subnormal / FTZ boundary cases: verify that any difference from the IEEE host
        // reference matches Metal's FP32 subnormal FTZ/DAZ semantics and produces no
        // unexpected divergence.
        {
            struct SubnormalCase {
                const char *label;
                uint32_t count;
                uint16_t in[8];
                uint32_t w_bits[8];
            };
            const uint32_t one = 0x3f800000u;
            const uint32_t four = 0x40800000u;
            const SubnormalCase sub_cases[] = {
                {"wsum_sub_in_pos", 1, {0x0040u}, {one}},
                {"wsum_sub_in_neg", 1, {0x8040u}, {one}},
                {"wsum_sub_in_min_pos", 1, {0x0001u}, {one}},
                {"wsum_sub_in_min_neg", 1, {0x8001u}, {one}},
                {"wsum_sub_in_times_4", 1, {0x0040u}, {four}},
                {"wsum_sub_prod_pos", 1, {0x1c80u}, {0x21800000u}},
                {"wsum_sub_prod_neg", 1, {0x9c80u}, {0x21800000u}},
                {"wsum_sub_prod_cancel", 2, {0x1c80u, 0x9c80u}, {0x21800000u, 0x21800000u}},
                {"wsum_sub_diff_same_lane", 5, {0x0081u, 0, 0, 0, 0x8080u}, {one, one, one, one, one}},
                {"wsum_sub_diff_cross_lane", 2, {0x0081u, 0x8080u}, {one, one}},
                {"wsum_sub_plus_one", 2, {0x3f80u, 0x0040u}, {one, one}},
                {"wsum_sub_weight_pos", 1, {0x4080u}, {0x00400000u}},
                {"wsum_sub_weight_neg", 1, {0xc080u}, {0x00400000u}},
                {"wsum_sub_cancel", 2, {0x0001u, 0x8001u}, {one, one}},
                {"wsum_sub_daz_vs_ftz", 2, {0x0040u, 0x1c80u}, {four, 0x21800000u}},
            };
            bool saw_three_way_split = false;
            for (const auto &sc : sub_cases) {
                float w[8] = {};
                for (uint32_t t = 0; t < 8; ++t) w[t] = f32_from_bits(sc.w_bits[t]);
                uint16_t ieee16 = 0, ftz_daz16 = 0, ftz_nodaz16 = 0;
                float ieee32 = 0.0f, ftz_daz32 = 0.0f, ftz_nodaz32 = 0.0f;
                std::vector<uint16_t> ieee_terms(sc.count), ftz_daz_terms(sc.count), ftz_nodaz_terms(sc.count);
                weighted_sum_bf16_ref(sc.in, 0, sc.count, 1, w, &ieee16, &ieee32, ieee_terms.data(), 0);
                weighted_sum_bf16_ref_ftz(sc.in, 0, sc.count, 1, w, true, &ftz_daz16, &ftz_daz32,
                                          ftz_daz_terms.data(), 0);
                weighted_sum_bf16_ref_ftz(sc.in, 0, sc.count, 1, w, false, &ftz_nodaz16, &ftz_nodaz32,
                                          ftz_nodaz_terms.data(), 0);
                const bool diff_ieee_daz =
                    (f32_bits(ieee32) != f32_bits(ftz_daz32) || ieee16 != ftz_daz16 || ieee_terms != ftz_daz_terms);
                const bool diff_ieee_nodaz =
                    (f32_bits(ieee32) != f32_bits(ftz_nodaz32) || ieee16 != ftz_nodaz16 || ieee_terms != ftz_nodaz_terms);
                const bool diff_daz_nodaz =
                    (f32_bits(ftz_daz32) != f32_bits(ftz_nodaz32) || ftz_daz16 != ftz_nodaz16 ||
                     ftz_daz_terms != ftz_nodaz_terms);
                if (diff_ieee_daz && diff_ieee_nodaz && diff_daz_nodaz) saw_three_way_split = true;

                DeviceBuffer in, s16, s32, terms;
                const bool alloc_ok = disp.alloc_shared(16, in, err) && disp.alloc_shared(2, s16, err) &&
                                      disp.alloc_shared(4, s32, err) && disp.alloc_shared(sc.count * 2ull, terms, err);
                CHECK(alloc_ok, sc.label, err.format());
                if (!alloc_ok) continue;
                memcpy(in.contents(), sc.in, 16);
                memset(s16.contents(), kCanary, 2);
                memset(s32.contents(), kCanary, 4);
                memset(terms.contents(), kCanary, sc.count * 2ull);
                WeightedSumView v;
                v.dim = 1;
                v.count = sc.count;
                for (uint32_t t = 0; t < sc.count; ++t) v.weights[t] = w[t];
                v.inputs_bf16 = in.slice(0, 16);
                v.sum_bf16 = s16.slice(0, 2);
                v.sum_f32 = s32.slice(0, 4);
                v.terms_bf16 = terms.slice(0, sc.count * 2ull);
                v.output_flags = kOutputBf16 | kOutputF32 | kOutputTerms;
                const bool ran_ws = disp.run_weighted_sum(v, {&in, &s16, &s32, &terms}, err);
                CHECK(ran_ws, sc.label, err.format());
                if (!ran_ws) continue;
                ++g_weighted_sum_submissions;

                uint16_t got16 = 0;
                uint32_t got32 = 0;
                memcpy(&got16, s16.contents(), 2);
                memcpy(&got32, s32.contents(), 4);
                std::vector<uint16_t> got_terms(sc.count);
                memcpy(got_terms.data(), terms.contents(), sc.count * 2ull);

                ++wsum_subnormal_checked;
                const bool eq_ieee = (got32 == f32_bits(ieee32) && got16 == ieee16 && got_terms == ieee_terms);
                const bool eq_daz = (got32 == f32_bits(ftz_daz32) && got16 == ftz_daz16 && got_terms == ftz_daz_terms);
                const bool eq_nodaz =
                    (got32 == f32_bits(ftz_nodaz32) && got16 == ftz_nodaz16 && got_terms == ftz_nodaz_terms);
                if (!eq_ieee) {
                    if (eq_daz || eq_nodaz) {
                        ++wsum_subnormal_ftz_diffs;
                    } else {
                        ++wsum_subnormal_unexpected_diffs;
                        fail(sc.label, "GPU subnormal result matches neither IEEE nor FTZ/DAZ reference");
                    }
                }
            }
            const uint64_t expected_sub_cases = sizeof(sub_cases) / sizeof(sub_cases[0]);
            CHECK(wsum_subnormal_checked == expected_sub_cases && saw_three_way_split &&
                      wsum_subnormal_unexpected_diffs == 0,
                  "wsum_subnormal_ftz",
                  "unexpected or incomplete weighted_sum subnormal verification: checked=" +
                      std::to_string(wsum_subnormal_checked) + ", unexpected=" +
                      std::to_string(wsum_subnormal_unexpected_diffs));
        }

        const int32_t dim = 2048;
        for (uint32_t count : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
            for (uint64_t pad : {0ull, 24ull}) {
                const std::string tag = "wsum_dense_count" + std::to_string(count) + "_pad" + std::to_string(pad);
                const uint64_t stride = static_cast<uint64_t>(dim) + pad;
                const uint64_t vec_elems = (count - 1ull) * stride + dim;
                // Exponents spread over 2^-27 .. 2^22: sums of a few BF16 values of one
                // magnitude are exact in FP32 in any order, and would not show the order.
                std::vector<uint16_t> inputs(vec_elems);
                for (uint64_t i = 0; i < vec_elems; ++i) {
                    const uint64_t r = fixtures::mix64((seed + 2000ull + count * 10ull + pad) * 0x10001ull + i);
                    inputs[i] = fixtures::bf16_with_exponent(r, 100u + static_cast<uint32_t>((r >> 8) % 50u));
                }
                float w[8] = {};
                for (uint32_t t = 0; t < count; ++t) {
                    const double u = static_cast<double>(fixtures::mix64(seed + 2100ull + count * 16ull + t) >> 11) *
                                     (1.0 / 9007199254740992.0);
                    w[t] = static_cast<float>(t == 2 ? -u : u);  // one negative weight where there is a term 2
                }
                std::vector<uint16_t> ref16(dim), ref_terms(vec_elems, 0xeeeeu);
                std::vector<float> ref32(dim);
                weighted_sum_bf16_ref(inputs.data(), stride, count, dim, w, ref16.data(), ref32.data(),
                                      ref_terms.data(), stride);

                DeviceBuffer in, s16, s32, terms;
                CHECK(disp.alloc_shared(vec_elems * 2ull, in, err) && disp.alloc_shared(dim * 2ull, s16, err) &&
                          disp.alloc_shared(dim * 4ull, s32, err) && disp.alloc_shared(vec_elems * 2ull, terms, err),
                      tag.c_str(), err.format());
                memcpy(in.contents(), inputs.data(), vec_elems * 2ull);
                memset(s16.contents(), kCanary, dim * 2ull);
                memset(s32.contents(), kCanary, dim * 4ull);
                memset(terms.contents(), kCanary, vec_elems * 2ull);
                WeightedSumView v;
                v.dim = dim;
                v.count = count;
                for (uint32_t t = 0; t < count; ++t) v.weights[t] = w[t];
                v.inputs_bf16 = in.slice(0, vec_elems * 2ull);
                v.input_stride_elems = pad ? stride : 0;
                v.sum_bf16 = s16.slice(0, dim * 2ull);
                v.sum_f32 = s32.slice(0, dim * 4ull);
                v.terms_bf16 = terms.slice(0, vec_elems * 2ull);
                v.terms_stride_elems = pad ? stride : 0;
                v.output_flags = kOutputBf16 | kOutputF32 | kOutputTerms;
                const bool ran_ws1 = disp.run_weighted_sum(v, {&in, &s16, &s32, &terms}, err);
                CHECK(ran_ws1, tag.c_str(), err.format());
                if (ran_ws1) ++g_weighted_sum_submissions;
                CHECK(memcmp(s32.contents(), ref32.data(), dim * 4ull) == 0, tag.c_str(), "FP32 sum differs from host");
                CHECK(memcmp(s16.contents(), ref16.data(), dim * 2ull) == 0, tag.c_str(), "BF16 sum differs from host");
                CHECK(memcmp(terms.contents(), ref_terms.data(), vec_elems * 2ull) == 0, tag.c_str(),
                      "terms differ from host, or a gap between two terms was written");
                CHECK(memcmp(in.contents(), inputs.data(), vec_elems * 2ull) == 0, tag.c_str(), "inputs were modified");

                // The sum alone must not depend on which outputs were asked for.
                memset(s32.contents(), kCanary, dim * 4ull);
                v.output_flags = kOutputF32;
                const bool ran_ws2 = disp.run_weighted_sum(v, {&in, nullptr, &s32, nullptr}, err);
                CHECK(ran_ws2, tag.c_str(), err.format());
                if (ran_ws2) ++g_weighted_sum_submissions;
                CHECK(memcmp(s32.contents(), ref32.data(), dim * 4ull) == 0, tag.c_str(),
                      "FP32 sum without the other outputs differs from host");
            }
        }
        // A view the validator refuses reaches no kernel.
        DeviceBuffer in, s16;
        CHECK(disp.alloc_shared(4096, in, err) && disp.alloc_shared(4096, s16, err), "wsum_reject", err.format());
        memset(s16.contents(), kCanary, 4096);
        WeightedSumView v;
        v.dim = 256;
        v.count = 9;
        v.inputs_bf16 = in.slice(0, 4096);
        v.sum_bf16 = s16.slice(0, 512);
        ComputeError rej;
        CHECK(!disp.run_weighted_sum(v, {&in, &s16, nullptr, nullptr}, rej) && rej.field == "count" &&
                  all_canary(bytes_of(s16), 4096),
              "wsum_reject", "nine terms were dispatched");
        reports.push_back({"weighted_sum_kernel_vs_host", g_failures == before});
    }

    // 2. SwiGLU over eight gate/up vectors in one dispatch equals eight dispatches of one
    // vector, bit for bit in all three outputs, and leaves the gaps of wider strides alone.
    {
        const int before = g_failures;
        const int32_t inter = 512;
        const uint32_t count = 8;
        for (uint64_t pad : {0ull, 88ull}) {
            const std::string tag = "swiglu_batched_pad" + std::to_string(pad);
            const uint64_t gu_stride = 2ull * inter + pad;
            const uint64_t mid_stride = static_cast<uint64_t>(inter) + pad;
            const uint64_t gu_elems = (count - 1ull) * gu_stride + 2ull * inter;
            const uint64_t mid_elems = (count - 1ull) * mid_stride + inter;
            const auto gu = make_dense_bf16_vec(gu_elems, seed + 3000ull + pad, 6.0f);
            DeviceBuffer gu_buf, m16, m32, s32, one16, one32, ones32;
            CHECK(disp.alloc_shared(gu_elems * 2ull, gu_buf, err) && disp.alloc_shared(mid_elems * 2ull, m16, err) &&
                      disp.alloc_shared(mid_elems * 4ull, m32, err) && disp.alloc_shared(mid_elems * 4ull, s32, err) &&
                      disp.alloc_shared(mid_elems * 2ull, one16, err) &&
                      disp.alloc_shared(mid_elems * 4ull, one32, err) &&
                      disp.alloc_shared(mid_elems * 4ull, ones32, err),
                  tag.c_str(), err.format());
            memcpy(gu_buf.contents(), gu.data(), gu_elems * 2ull);
            for (const DeviceBuffer *b : {&m16, &one16}) memset(b->contents(), kCanary, mid_elems * 2ull);
            for (const DeviceBuffer *b : {&m32, &s32, &one32, &ones32}) memset(b->contents(), kCanary, mid_elems * 4ull);

            SwiGluView batched;
            batched.inter = inter;
            batched.count = count;
            batched.gate_up_bf16 = gu_buf.slice(0, gu_elems * 2ull);
            batched.gate_up_stride_elems = pad ? gu_stride : 0;
            batched.mid_bf16 = m16.slice(0, mid_elems * 2ull);
            batched.mid_f32 = m32.slice(0, mid_elems * 4ull);
            batched.silu_f32 = s32.slice(0, mid_elems * 4ull);
            batched.mid_stride_elems = pad ? mid_stride : 0;
            batched.output_flags = kOutputBf16 | kOutputF32 | kOutputAuxF32;
            const bool ran_sw_batched = disp.run_swiglu(batched, {&gu_buf, &m16, &m32, &s32}, err);
            CHECK(ran_sw_batched, tag.c_str(), err.format());
            if (ran_sw_batched) ++g_swiglu_submissions;

            for (uint32_t t = 0; t < count; ++t) {
                SwiGluView single;
                single.inter = inter;
                single.gate_up_bf16 = gu_buf.slice(t * gu_stride * 2ull, inter * 4ull);
                single.mid_bf16 = one16.slice(t * mid_stride * 2ull, inter * 2ull);
                single.mid_f32 = one32.slice(t * mid_stride * 4ull, inter * 4ull);
                single.silu_f32 = ones32.slice(t * mid_stride * 4ull, inter * 4ull);
                single.output_flags = kOutputBf16 | kOutputF32 | kOutputAuxF32;
                const bool ran_sw_single = disp.run_swiglu(single, {&gu_buf, &one16, &one32, &ones32}, err);
                CHECK(ran_sw_single, tag.c_str(), err.format());
                if (ran_sw_single) ++g_swiglu_submissions;
            }
            CHECK(memcmp(m16.contents(), one16.contents(), mid_elems * 2ull) == 0, tag.c_str(),
                  "batched mid BF16 differs from single dispatches (gaps included)");
            CHECK(memcmp(m32.contents(), one32.contents(), mid_elems * 4ull) == 0, tag.c_str(),
                  "batched mid FP32 differs from single dispatches (gaps included)");
            CHECK(memcmp(s32.contents(), ones32.contents(), mid_elems * 4ull) == 0, tag.c_str(),
                  "batched SiLU FP32 differs from single dispatches (gaps included)");
            // Not all canary: the comparison above would also pass if neither path wrote anything.
            CHECK(!all_canary(bytes_of(m16), inter * 2ull) &&
                      !all_canary(bytes_of(m16) + (count - 1ull) * mid_stride * 2ull, inter * 2ull),
                  tag.c_str(), "the first or last vector's output was not written");
            if (pad) {
                CHECK(all_canary(bytes_of(m16) + inter * 2ull, pad * 2ull), tag.c_str(), "a gap was written");
            }
        }
        reports.push_back({"swiglu_batched_vs_single", g_failures == before});
    }

    // Fixture of the small shape: twelve experts, IDs 0 and 255 among them, packed over one
    // exception list that starts 37 bytes into the list.
    const RoutedShape small{512, 512, 256, 8};
    const std::vector<uint32_t> small_ids = {0, 255, 7, 19, 64, 100, 128, 131, 200, 201, 254, 3};
    const auto small_experts = fixtures::make_routed_experts(small.hidden, small.inter, small_ids, seed + 4000ull, 0.03);
    fixtures::PackedRoutedExperts small_packed;
    if (!fixtures::pack_routed_experts(small_experts, small.hidden, small.inter, 37ull, small_packed)) {
        fail("small_fixture", "encode_k failed");
    }
    const auto x_small = make_dense_bf16_vec(static_cast<size_t>(small.hidden), seed + 4100ull, 1.0f);
    const auto x_small_2 = make_dense_bf16_vec(static_cast<size_t>(small.hidden), seed + 4101ull, 1.0f);

    const RouteSpec routes[] = {
        {"ascending_equal", {0, 3, 7, 19, 64, 100, 128, 255},
         {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f}},
        {"shuffled_skewed", {255, 7, 200, 0, 131, 19, 254, 64}, {0.41f, 0.2f, 0.13f, 0.09f, 0.07f, 0.05f, 0.03f, 0.02f}},
        // Weights that are not BF16 values, so the rounding of the weights matters.
        {"id0_at_rank7", {19, 201, 3, 128, 100, 254, 7, 0},
         {0.33333334f, 0.25f, 0.14285715f, 0.1f, 0.083333336f, 0.05f, 0.027777778f, 0.012345679f}},
        {"id0_at_rank0_id255_at_rank7", {0, 128, 64, 3, 201, 131, 100, 255},
         {0.7f, 0.1f, 0.06f, 0.05f, 0.04f, 0.03f, 0.015f, 0.005f}},
    };
    const size_t n_routes = sizeof(routes) / sizeof(routes[0]);
    const uint32_t kTraceAll = kRoutedTraceF32 | kRoutedTraceTerms;

    DeviceExperts small_bf16, small_f11_global, small_f11_bounded;
    {
        const auto order = identity_order(small_experts.size());
        F11Placement bounded;
        bounded.mode = ExceptionBindingMode::kBoundedWindow;
        CHECK(load_bf16(disp, small_experts, order, small_bf16, err) &&
                  load_f11(disp, small_packed, small, order, F11Placement{}, small_f11_global, err) &&
                  load_f11(disp, small_packed, small, order, bounded, small_f11_bounded, err),
              "small_fixture_load", err.format());
    }

    // BF16 runs of every route, traced: the reference every later case compares with.
    std::vector<RunOutput> bf16_runs(n_routes);

    // 3. Fixed routes: the Metal BF16 path against the host reference at every rank and stage,
    // then the F11 path against the BF16 path, for both exception bindings and several kernel
    // pairs, with and without trace.
    {
        const int before = g_failures;
        struct F11Config {
            const char *name;
            const DeviceExperts *experts;
            F11GemvVariant gate_up;
            F11GemvVariant down;
        };
        const F11Config configs[] = {
            {"global_control", &small_f11_global, kF11ControlVariant, kF11ControlVariant},
            {"bounded_control", &small_f11_bounded, kF11ControlVariant, kF11ControlVariant},
            {"global_dec4w_s0_dec4b_s0", &small_f11_global, {F11DecodeKind::kDec4Words, 0u},
             {F11DecodeKind::kDec4Bytes, 0u}},
            {"bounded_scalar_s0_dec4w_s128", &small_f11_bounded, {F11DecodeKind::kScalar, 0u},
             {F11DecodeKind::kDec4Words, 128u}},
        };
        for (size_t ri = 0; ri < n_routes; ++ri) {
            const RouteSpec &route = routes[ri];
            const std::string tag = std::string("routes_") + route.name;
            fixtures::RoutedReference ref;
            CHECK(fixtures::routed_experts_ref(small_experts, small.hidden, small.inter, route.ids, route.weights,
                                               small.top_k, x_small.data(), ref),
                  tag.c_str(), "reference: a routed ID is not in the fixture");
            bf16_runs[ri] = run_routed(disp, tag + "_bf16", small, route, small_bf16.slots, x_small, kTraceAll);
            if (!bf16_runs[ri].ok) continue;
            expect_same(tag, "Metal BF16 path against the host reference",
                        reference_image(small, bf16_runs[ri], ref), bf16_runs[ri], "silu_f32");
            const RunOutput bf16_plain =
                run_routed(disp, tag + "_bf16_plain", small, route, small_bf16.slots, x_small, kRoutedTraceNone);
            expect_same_untraced(tag, "BF16", bf16_runs[ri], bf16_plain);

            for (const F11Config &cfg : configs) {
                const RunOutput f11 = run_routed(disp, tag + "_" + cfg.name, small, route, cfg.experts->slots, x_small,
                                                 kTraceAll, cfg.gate_up, cfg.down);
                expect_same(tag, std::string("F11 ") + cfg.name + " against the BF16 path", bf16_runs[ri], f11);
                const RunOutput f11_plain = run_routed(disp, tag + "_" + cfg.name + "_plain", small, route,
                                                       cfg.experts->slots, x_small, kRoutedTraceNone, cfg.gate_up,
                                                       cfg.down);
                expect_same_untraced(tag, std::string("F11 ") + cfg.name, bf16_runs[ri], f11_plain);
            }
        }
        // The same request three times over: nothing carries over from one submission to the next.
        for (int rep = 0; rep < 3; ++rep) {
            const RunOutput again = run_routed(disp, "routes_repeated", small, routes[1], small_f11_global.slots, x_small,
                                               kTraceAll);
            expect_same("routes_repeated", "submission " + std::to_string(rep), bf16_runs[1], again);
        }
        // Another input changes every stage.
        const RunOutput other = run_routed(disp, "routes_other_input", small, routes[1], small_f11_global.slots,
                                           x_small_2, kTraceAll);
        std::string where;
        CHECK(other.ok && first_difference(bf16_runs[1], other, nullptr, where), "routes_other_input",
              "a different input gave the same result");
        // Fewer routes than eight.
        RoutedShape top3 = small;
        top3.top_k = 3;
        fixtures::RoutedReference ref3;
        CHECK(fixtures::routed_experts_ref(small_experts, small.hidden, small.inter, routes[1].ids, routes[1].weights,
                                           3, x_small.data(), ref3),
              "routes_top3", "reference failed");
        const RunOutput bf16_3 = run_routed(disp, "routes_top3_bf16", top3, routes[1], small_bf16.slots, x_small, kTraceAll);
        const RunOutput f11_3 =
            run_routed(disp, "routes_top3_f11", top3, routes[1], small_f11_bounded.slots, x_small, kTraceAll);
        if (bf16_3.ok) {
            expect_same("routes_top3", "BF16 against the host reference", reference_image(top3, bf16_3, ref3), bf16_3,
                        "silu_f32");
            expect_same("routes_top3", "F11 against BF16", bf16_3, f11_3);
        }
        reports.push_back({"routed_fixed_routes_f11_vs_bf16", g_failures == before});
    }

    // 4. Where the slots are must not matter: the same routes over other physical arrangements
    // of the same packed bytes give every bit of every stage unchanged.
    {
        const int before = g_failures;
        const size_t n = small_experts.size();
        const auto reversed = [&] {
            std::vector<uint32_t> o = identity_order(n);
            return std::vector<uint32_t>(o.rbegin(), o.rend());
        }();
        const auto shuffled = shuffled_order(n, seed + 5000ull);
        F11Placement gaps;
        gaps.gap_bytes = 8192;
        F11Placement per_slot;
        per_slot.buffer_per_slot = true;
        per_slot.gap_bytes = 4096;
        per_slot.mode = ExceptionBindingMode::kBoundedWindow;
        DeviceExperts f11_reversed, f11_shuffled_gaps, f11_per_slot, bf16_shuffled;
        CHECK(load_f11(disp, small_packed, small, reversed, F11Placement{}, f11_reversed, err) &&
                  load_f11(disp, small_packed, small, shuffled, gaps, f11_shuffled_gaps, err) &&
                  load_f11(disp, small_packed, small, shuffled, per_slot, f11_per_slot, err) &&
                  load_bf16(disp, small_experts, shuffled, bf16_shuffled, err),
              "reorder_load", err.format());
        bool moved = false;
        for (size_t i = 0; i < n; ++i) moved = moved || shuffled[i] != i;
        CHECK(moved, "reorder_load", "the shuffled order is the identity");

        // The slot array handed to the request in an order unrelated to the physical one, and
        // a set whose ranks alternate between BF16 and F11 slots.
        std::vector<ReadyExpertSlot> array_reordered(small_f11_global.slots.rbegin(), small_f11_global.slots.rend());
        std::vector<ReadyExpertSlot> mixed;
        for (size_t i = 0; i < n; ++i) {
            mixed.push_back((i % 2) == 0 ? small_bf16.slots[i] : small_f11_global.slots[i]);
        }
        struct Arrangement {
            const char *name;
            const std::vector<ReadyExpertSlot> *slots;
        };
        const Arrangement arrangements[] = {
            {"f11_reversed", &f11_reversed.slots},
            {"f11_shuffled_with_gaps", &f11_shuffled_gaps.slots},
            {"f11_one_buffer_per_slot", &f11_per_slot.slots},
            {"bf16_shuffled", &bf16_shuffled.slots},
            {"f11_slot_array_reordered", &array_reordered},
            {"bf16_and_f11_mixed", &mixed},
        };
        for (size_t ri = 0; ri < n_routes; ++ri) {
            for (const Arrangement &a : arrangements) {
                const std::string tag = std::string("reorder_") + routes[ri].name;
                const RunOutput run = run_routed(disp, tag + "_" + a.name, small, routes[ri], *a.slots, x_small, kTraceAll);
                expect_same(tag, a.name, bf16_runs[ri], run);
            }
        }
        reports.push_back({"routed_physical_reorder", g_failures == before});
    }

    // The loaders of device_experts.h refuse an order that is not a permutation of the experts
    // ("order"), and load_f11 a block of another size than the shape's or an exception range
    // outside the list ("packed") and a placement it cannot size ("place"), before anything is
    // allocated or copied. Permutations of three experts still load, each slot holding the
    // expert its position names. A lambda, so that a fixture that cannot be packed ends the case.
    [&] {
        const int before = g_failures;
        const std::vector<fixtures::RoutedExpertWeights> three(small_experts.begin(), small_experts.begin() + 3);
        fixtures::PackedRoutedExperts three_packed;
        // The corruptions below assume every block was made.
        if (!fixtures::pack_routed_experts(three, small.hidden, small.inter, 37ull, three_packed) ||
            three_packed.experts.size() != 3) {
            fail("loader_pack", "encode_k failed");
            reports.push_back({"device_expert_loader_refusals", false});
            return;
        }
        F11Placement bounded;
        bounded.mode = ExceptionBindingMode::kBoundedWindow;
        const F11Placement global{};
        const F11Placement *modes[2] = {&global, &bounded};
        // A refusal leaves `out` as it was: no buffer, no slot.
        const auto refused = [](bool ok, const DeviceExperts &out, const ComputeError &e, const char *field) {
            return !ok && e.field == field && out.buffers.empty() && out.slots.empty();
        };
        const std::vector<std::vector<uint32_t>> bad_orders = {
            {0, 0, 2},  // expert 0 twice, expert 1 left out
            {2, 1, 2},
            {0, 1, 3},  // past the three experts
            {0, 1, 0xffffffffu},
            {0, 1},     // short
            {0, 1, 2, 0},
            {},
        };
        for (const auto &order : bad_orders) {
            std::string name = "loader_order_{";
            for (size_t i = 0; i < order.size(); ++i) name += (i ? "," : "") + std::to_string(order[i]);
            name += "}";
            ComputeError e;
            DeviceExperts bf16;
            CHECK(refused(load_bf16(disp, three, order, bf16, e), bf16, e, "order"), name.c_str(),
                  "load_bf16: " + e.format());
            for (const F11Placement *mode : modes) {
                ComputeError fe;
                DeviceExperts f11;
                CHECK(refused(load_f11(disp, three_packed, small, order, *mode, f11, fe), f11, fe, "order"), name.c_str(),
                      "load_f11: " + fe.format());
            }
        }

        // Each corruption on its own, of the last expert's or a middle one's block: the size of
        // every block is checked, not only expert 0's, and every exception range.
        const uint64_t list_bytes = three_packed.exception_list.size();
        struct Corruption {
            const char *name;
            void (*apply)(fixtures::PackedRoutedExperts &, uint64_t list_bytes);
        };
        const Corruption corruptions[] = {
            {"loader_oversized_later_block",
             [](fixtures::PackedRoutedExperts &pk, uint64_t) { pk.experts[2].down.bytes.push_back(0); }},
            {"loader_oversized_later_gate_up",
             [](fixtures::PackedRoutedExperts &pk, uint64_t) { pk.experts[1].gate_up.bytes.resize(pk.experts[1].gate_up.bytes.size() + 16); }},
            {"loader_short_block",
             [](fixtures::PackedRoutedExperts &pk, uint64_t) { pk.experts[1].gate_up.bytes.pop_back(); }},
            {"loader_short_later_down",
             [](fixtures::PackedRoutedExperts &pk, uint64_t) { pk.experts[2].down.bytes.resize(pk.experts[2].down.bytes.size() - 16); }},
            {"loader_exceptions_past_list",
             [](fixtures::PackedRoutedExperts &pk, uint64_t list) {
                 auto &b = pk.experts[1].down;
                 b.exception_length = list - b.exception_base + 1;
             }},
            {"loader_exception_base_past_list",
             [](fixtures::PackedRoutedExperts &pk, uint64_t list) {
                 pk.experts[2].gate_up.exception_base = list + 1;
                 pk.experts[2].gate_up.exception_length = 0;
             }},
            {"loader_exception_records_short_by_one",
             [](fixtures::PackedRoutedExperts &pk, uint64_t) {
                 // Still inside the list, one byte short of what the block's row records chain over.
                 auto &b = pk.experts[2].gate_up.exception_length != 0 ? pk.experts[2].gate_up : pk.experts[2].down;
                 b.exception_length -= 1;
             }},
            {"loader_exception_range_wraps",
             [](fixtures::PackedRoutedExperts &pk, uint64_t) {
                 // base + length wraps to 8, inside the list, when it is formed.
                 pk.experts[2].down.exception_base = 16;
                 pk.experts[2].down.exception_length = UINT64_MAX - 7;
             }},
        };
        CHECK(three_packed.experts[2].gate_up.exception_length != 0 || three_packed.experts[2].down.exception_length != 0,
              "loader_exception_records_short_by_one", "premise: expert index 2 has exceptions to cut short");
        for (const Corruption &c : corruptions) {
            fixtures::PackedRoutedExperts bad = three_packed;
            c.apply(bad, list_bytes);
            for (const F11Placement *mode : modes) {
                ComputeError fe;
                DeviceExperts f11;
                CHECK(refused(load_f11(disp, bad, small, identity_order(3), *mode, f11, fe), f11, fe, "packed"), c.name,
                      fe.format());
            }
        }
        // A placement whose gap is not a multiple of 16, or whose slots' sizes overflow: the sum
        // of a slot and its gap, or, with a gap of 2^63 that the sum still takes, the product of
        // three such slots. The overflow is named, not taken for a size past the device's limit.
        // Both bindings, one buffer for all slots or one per slot.
        const struct {
            uint64_t gap;
            bool per_slot;
            const char *says;
        } places[] = {{8, false, "multiple of 16"},
                      {4096 + 1, false, "multiple of 16"},
                      {UINT64_MAX - 15, false, "overflows"},
                      {UINT64_MAX - 15, true, "overflows"},
                      {uint64_t{1} << 63, false, "overflows"},
                      {uint64_t{1} << 63, true, "overflows"},
                      // No overflow: three slots of 2^60 bytes and more, past the device's limit.
                      {uint64_t{1} << 60, false, "maxBufferLength"},
                      {uint64_t{1} << 60, true, "maxBufferLength"}};
        for (const auto &pl : places) {
            for (const F11Placement *mode : modes) {
                F11Placement place = *mode;
                place.gap_bytes = pl.gap;
                place.buffer_per_slot = pl.per_slot;
                ComputeError fe;
                DeviceExperts f11;
                CHECK(refused(load_f11(disp, three_packed, small, identity_order(3), place, f11, fe), f11, fe, "place") &&
                          fe.message.find(pl.says) != std::string::npos,
                      "loader_place", "gap " + std::to_string(pl.gap) + (pl.per_slot ? " per slot: " : ": ") + fe.format());
            }
        }
        // Only the two bindings a kernel takes.
        {
            F11Placement place;
            place.mode = ExceptionBindingMode::kNone;
            ComputeError fe;
            DeviceExperts f11;
            CHECK(refused(load_f11(disp, three_packed, small, identity_order(3), place, f11, fe), f11, fe, "place"),
                  "loader_place_no_binding", fe.format());
        }
        // A DeviceExperts already in use is not loaded into.
        {
            ComputeError fe;
            DeviceExperts used;
            used.buffers.emplace_back();
            CHECK(!load_f11(disp, three_packed, small, identity_order(3), F11Placement{}, used, fe) && fe.field == "out" &&
                      used.buffers.size() == 1 && used.slots.empty(),
                  "loader_out_in_use", fe.format());
        }
        // The bounded windows are sized with checked sums: one range so long that its slack
        // wraps, two whose windows together wrap, and four whose total does.
        {
            std::vector<uint64_t> off, len;
            uint64_t total = 0;
            const std::vector<std::vector<uint64_t>> wrapping = {
                {UINT64_MAX - 3}, {uint64_t{1} << 63, uint64_t{1} << 63}, std::vector<uint64_t>(4, uint64_t{1} << 62)};
            for (const auto &lengths : wrapping) {
                CHECK(!fixtures::bounded_exception_windows(lengths, off, len, total), "loader_windows_wrap",
                      std::to_string(lengths.size()) + " windows were sized at " + std::to_string(total) + " bytes");
            }
            // Ranges of 0, 5 and 9 bytes take 16, 16 and 32: max(length + 8, length / 4 * 4 + 8)
            // up to a multiple of 16, end to end.
            const bool sized = fixtures::bounded_exception_windows({0, 5, 9}, off, len, total);
            CHECK(sized && off == std::vector<uint64_t>({0, 16, 32}) && len == std::vector<uint64_t>({16, 16, 32}) &&
                      total == 64,
                  "loader_windows_sized", "windows of 0, 5 and 9 exception bytes");
        }

        // Every permutation of the three loads, and position i holds expert order[i] with its
        // own bytes.
        const std::vector<std::vector<uint32_t>> good_orders = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2},
                                                                {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
        for (const auto &order : good_orders) {
            std::string name = "loader_permutation_{";
            for (size_t i = 0; i < order.size(); ++i) name += (i ? "," : "") + std::to_string(order[i]);
            name += "}";
            ComputeError e;
            DeviceExperts bf16;
            const bool bf16_ok = load_bf16(disp, three, order, bf16, e);
            CHECK(bf16_ok && bf16.slots.size() == 3, name.c_str(), "load_bf16: " + e.format());
            for (size_t pos = 0; bf16_ok && pos < bf16.slots.size(); ++pos) {
                const ReadyExpertSlot &s = bf16.slots[pos];
                const auto &want = three[order[pos]];
                const uint8_t *gu = bytes_of(*s.gate_up.weights) + s.gate_up.weights_slice.offset_bytes;
                const uint8_t *dn = bytes_of(*s.down.weights) + s.down.weights_slice.offset_bytes;
                CHECK(s.expert_id == want.expert_id && s.physical_slot == pos &&
                          s.gate_up.weights_slice.length_bytes == want.gate_up.size() * 2ull &&
                          memcmp(gu, want.gate_up.data(), want.gate_up.size() * 2ull) == 0 &&
                          memcmp(dn, want.down.data(), want.down.size() * 2ull) == 0,
                      name.c_str(), "BF16 position " + std::to_string(pos) + " does not hold its expert");
            }
            for (const F11Placement *mode : modes) {
                ComputeError fe;
                DeviceExperts f11;
                const bool f11_ok = load_f11(disp, three_packed, small, order, *mode, f11, fe);
                CHECK(f11_ok && f11.slots.size() == 3, name.c_str(), "load_f11: " + fe.format());
                // Each projection against the packed fixture: its layout, its bytes, its binding
                // mode, its exception range, and the exception bytes its slice holds. The whole
                // list, from the start of its slice, with the global binding; the block's own
                // range, then zeros up to a window of max(length + 8, length / 4 * 4 + 8) bytes
                // rounded up to 16, with bounded windows.
                const auto projection_holds = [&](const ReadyProjection &p, const fixtures::PackedRoutedExperts::Block &want) {
                    if (p.layout != WeightLayout::kF11K || !p.weights || !p.exceptions ||
                        p.weights_slice.length_bytes != want.bytes.size() || p.exception_mode != mode->mode ||
                        p.exception_base != want.exception_base || p.exception_length != want.exception_length ||
                        memcmp(bytes_of(*p.weights) + p.weights_slice.offset_bytes, want.bytes.data(), want.bytes.size()) != 0) {
                        return false;
                    }
                    const uint8_t *exc = bytes_of(*p.exceptions) + p.exceptions_slice.offset_bytes;
                    const std::vector<uint8_t> &list = three_packed.exception_list;
                    if (mode->mode == ExceptionBindingMode::kGlobalList) {
                        return p.exceptions_slice.length_bytes >= list.size() + 8 &&
                               memcmp(exc, list.data(), list.size()) == 0;
                    }
                    const uint64_t len = want.exception_length;
                    const uint64_t window = (std::max(len + 8, len / 4 * 4 + 8) + 15) / 16 * 16;
                    if (p.exceptions_slice.length_bytes != window ||
                        memcmp(exc, list.data() + want.exception_base, len) != 0) {
                        return false;
                    }
                    for (uint64_t i = len; i < window; ++i) {
                        if (exc[i] != 0) return false;
                    }
                    return true;
                };
                for (size_t pos = 0; f11_ok && pos < f11.slots.size(); ++pos) {
                    const ReadyExpertSlot &s = f11.slots[pos];
                    const auto &want = three_packed.experts[order[pos]];
                    CHECK(s.expert_id == want.expert_id && s.physical_slot == pos && projection_holds(s.gate_up, want.gate_up) &&
                              projection_holds(s.down, want.down),
                          name.c_str(), "F11 position " + std::to_string(pos) + " does not hold its expert");
                }
            }
        }
        reports.push_back({"device_expert_loader_refusals", g_failures == before});
    }();

    // 5. Cancellation: four experts and their exact negations, each pair with one weight. The
    // routed sum is +0.0 in every element, whether a pair shares an accumulator (ranks t and
    // t + 4) or sits in two neighbouring ones.
    {
        const int before = g_failures;
        std::vector<fixtures::RoutedExpertWeights> pairs(small_experts.begin(), small_experts.begin() + 4);
        for (uint32_t i = 0; i < 4; ++i) pairs.push_back(fixtures::negated_expert(small_experts[i], 240 + i));
        fixtures::PackedRoutedExperts pairs_packed;
        CHECK(fixtures::pack_routed_experts(pairs, small.hidden, small.inter, 0ull, pairs_packed), "cancel_pack",
              "encode_k failed");
        DeviceExperts pairs_bf16, pairs_f11;
        CHECK(load_bf16(disp, pairs, identity_order(8), pairs_bf16, err) &&
                  load_f11(disp, pairs_packed, small, shuffled_order(8, seed + 6000ull), F11Placement{}, pairs_f11, err),
              "cancel_load", err.format());
        const float pw[4] = {0.4f, 0.3f, 0.2f, 0.1f};
        for (int arrangement = 0; arrangement < 2; ++arrangement) {
            const std::string tag = arrangement == 0 ? "cancel_same_accumulator" : "cancel_neighbouring_accumulators";
            RouteSpec route{tag.c_str(), {}, {}};
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t pos = arrangement == 0 ? i : 2 * i;
                const uint32_t neg = arrangement == 0 ? i + 4 : 2 * i + 1;
                route.ids[pos] = pairs[i].expert_id;
                route.ids[neg] = 240 + i;
                route.weights[pos] = route.weights[neg] = pw[i];
            }
            fixtures::RoutedReference ref;
            CHECK(fixtures::routed_experts_ref(pairs, small.hidden, small.inter, route.ids, route.weights, 8,
                                               x_small.data(), ref),
                  tag.c_str(), "reference failed");
            const RunOutput bf16 = run_routed(disp, tag + "_bf16", small, route, pairs_bf16.slots, x_small, kTraceAll);
            const RunOutput f11 = run_routed(disp, tag + "_f11", small, route, pairs_f11.slots, x_small, kTraceAll);
            if (!bf16.ok) continue;
            expect_same(tag, "BF16 against the host reference", reference_image(small, bf16, ref), bf16, "silu_f32");
            expect_same(tag, "F11 against BF16", bf16, f11);
            bool zero = true, terms_nonzero = false;
            for (uint16_t v : f11.routed) zero = zero && v == 0x0000u;
            for (size_t i = 0; f11.ok && i < static_cast<size_t>(small.hidden) * 4; ++i) {
                zero = zero && f11.scratch[f11.layout.sum_f32 + i] == 0;
            }
            for (size_t i = 0; f11.ok && i < static_cast<size_t>(small.hidden) * 2; ++i) {
                terms_nonzero = terms_nonzero || (f11.scratch[f11.layout.terms_bf16 + i] & 0x7f) != 0;
            }
            CHECK(f11.ok && zero, tag.c_str(), "negated experts did not cancel to +0.0 in every element");
            CHECK(terms_nonzero, tag.c_str(), "the cancelling terms are themselves zero");
        }
        reports.push_back({"routed_cancellation", g_failures == before});
    }

    // 6. Two submissions in flight, with different inputs and routes and disjoint scratch in
    // one buffer, waited for in the opposite order: each equals its run alone. A submission
    // whose scratch is still in use by another is refused until that one completes.
    {
        const int before = g_failures;
        const char *tag = "in_flight";
        RoutedScratchLayout lay;
        CHECK(routed_scratch_layout(small, kTraceAll, lay, err), tag, err.format());
        const uint64_t total = lay.total_bytes;
        const uint64_t out_bytes = static_cast<uint64_t>(small.hidden) * 2ull;
        DeviceBuffer x1, x2, scratch, outs;
        CHECK(disp.alloc_shared(out_bytes, x1, err) && disp.alloc_shared(out_bytes, x2, err) &&
                  disp.alloc_shared(2 * total, scratch, err) && disp.alloc_shared(3 * out_bytes, outs, err),
              tag, err.format());
        memcpy(x1.contents(), x_small.data(), out_bytes);
        memcpy(x2.contents(), x_small_2.data(), out_bytes);
        const RunOutput solo_a = bf16_runs[0];
        const RunOutput solo_b =
            run_routed(disp, "in_flight_solo_b", small, routes[1], small_f11_bounded.slots, x_small_2, kTraceAll);
        const auto collect = [&](uint64_t scratch_off, uint64_t out_off) {
            RunOutput r;
            r.ok = true;
            r.layout = lay;
            r.top_k = small.top_k;
            r.scratch.assign(bytes_of(scratch) + scratch_off, bytes_of(scratch) + scratch_off + total);
            r.routed.resize(static_cast<size_t>(small.hidden));
            memcpy(r.routed.data(), bytes_of(outs) + out_off, out_bytes);
            return r;
        };
        const RoutedExpertsRequest req_a =
            make_request(small, routes[0], small_f11_global.slots, x1, scratch, 0, total, outs, 0, kTraceAll);
        const RoutedExpertsRequest req_b =
            make_request(small, routes[1], small_f11_bounded.slots, x2, scratch, total, total, outs, out_bytes, kTraceAll);
        RoutedExpertsPlan plan;
        GemvTiming timing;
        {
            memset(scratch.contents(), kCanary, 2 * total);
            memset(outs.contents(), kCanary, 3 * out_bytes);
            CommandBatch a, b;
            CHECK(disp.begin_batch(a, err) && disp.begin_batch(b, err), tag, err.format());
            CHECK(encode_routed_experts(disp, a, req_a, plan, err), tag, err.format());
            CHECK(encode_routed_experts(disp, b, req_b, plan, err), tag, err.format());
            CHECK(disp.commit(a, err), tag, err.format());
            CHECK(disp.commit(b, err), tag, err.format());
            CHECK(a.in_flight() && b.in_flight(), tag, "committed batches are not in flight");
            ComputeError again;
            CHECK(!disp.commit(a, again) && again.field == "batch", tag, "a batch was committed twice");
            CHECK(!encode_routed_experts(disp, a, req_a, plan, again) && again.field == "batch", tag,
                  "a committed batch took another dispatch");
            const bool waited_b = disp.wait(b, timing, err);
            CHECK(waited_b, tag, err.format());
            if (waited_b) ++g_routed_submissions;
            const bool waited_a = disp.wait(a, timing, err);
            CHECK(waited_a, tag, err.format());
            if (waited_a) ++g_routed_submissions;
            CHECK(!a.in_flight() && !b.in_flight(), tag, "a waited batch is still in flight");
            CHECK(!disp.wait(a, timing, again) && again.field == "batch", tag, "a batch was waited for twice");
            expect_same(tag, "submission A among two in flight", solo_a, collect(0, 0));
            expect_same(tag, "submission B among two in flight", solo_b, collect(total, out_bytes));
            CHECK(all_canary(bytes_of(outs) + 2 * out_bytes, out_bytes), tag, "the unused output slice was written");
        }
        {
            // Both requests in one batch.
            memset(scratch.contents(), kCanary, 2 * total);
            memset(outs.contents(), kCanary, 3 * out_bytes);
            CommandBatch both;
            const bool ran_both = disp.begin_batch(both, err) && encode_routed_experts(disp, both, req_a, plan, err) &&
                                  encode_routed_experts(disp, both, req_b, plan, err) &&
                                  both.dispatches() == 2 * plan.dispatches && disp.commit(both, err) &&
                                  disp.wait(both, timing, err);
            CHECK(ran_both, tag, err.format());
            if (ran_both) ++g_routed_submissions;
            expect_same(tag, "request A sharing a batch", solo_a, collect(0, 0));
            expect_same(tag, "request B sharing a batch", solo_b, collect(total, out_bytes));
        }
        {
            // C wants A's scratch while A is in flight.
            memset(scratch.contents(), kCanary, 2 * total);
            memset(outs.contents(), kCanary, 3 * out_bytes);
            const RoutedExpertsRequest req_c = make_request(small, routes[1], small_f11_bounded.slots, x2, scratch, 0,
                                                            total, outs, 2 * out_bytes, kTraceAll);
            CommandBatch a, c;
            CHECK(disp.begin_batch(a, err) && disp.begin_batch(c, err) &&
                      encode_routed_experts(disp, a, req_a, plan, err) &&
                      encode_routed_experts(disp, c, req_c, plan, err) && disp.commit(a, err),
                  tag, err.format());
            ComputeError busy;
            CHECK(!disp.commit(c, busy) && busy.field == "in_flight" && !c.in_flight(), tag,
                  "a submission was admitted onto scratch another one is using");
            const bool waited_a = disp.wait(a, timing, err);
            CHECK(waited_a, tag, err.format());
            if (waited_a) ++g_routed_submissions;
            expect_same(tag, "submission A before the refused one", solo_a, collect(0, 0));
            CHECK(all_canary(bytes_of(outs) + 2 * out_bytes, out_bytes), tag, "the refused submission wrote its output");
            const bool ran_c = disp.commit(c, err) && disp.wait(c, timing, err);
            CHECK(ran_c, tag, err.format());
            if (ran_c) ++g_routed_submissions;
            expect_same(tag, "the refused submission, committed after A completed", solo_b, collect(0, 2 * out_bytes));
        }
        {
            // A batch dropped while in flight completes before its buffers can go away.
            memset(outs.contents(), kCanary, 3 * out_bytes);
            bool committed_dropped = false;
            {
                CommandBatch dropped;
                committed_dropped = disp.begin_batch(dropped, err) &&
                                    encode_routed_experts(disp, dropped, req_a, plan, err) &&
                                    disp.commit(dropped, err);
                CHECK(committed_dropped, tag, err.format());
            }
            if (committed_dropped) ++g_routed_submissions;
            expect_same(tag, "a batch destroyed while in flight", solo_a, collect(0, 0));
            CommandBatch after;
            const bool ran_after = disp.begin_batch(after, err) && encode_routed_experts(disp, after, req_a, plan, err) &&
                                   disp.commit(after, err) && disp.wait(after, timing, err);
            CHECK(ran_after, tag, "the scratch of a destroyed batch was not released: " + err.format());
            if (ran_after) ++g_routed_submissions;
        }
        {
            ComputeError e;
            CommandBatch never_begun, empty;
            CHECK(!disp.commit(never_begun, e) && e.field == "batch", tag, "a batch that was never begun was committed");
            CHECK(disp.begin_batch(empty, err) && !disp.commit(empty, e) && e.field == "batch", tag,
                  "an empty batch was committed");
            CHECK(!disp.wait(empty, timing, e) && e.field == "batch", tag, "a batch that was not committed was waited for");
        }
        reports.push_back({"routed_two_submissions_in_flight", g_failures == before});
    }

    // 7. Requests that must be refused. A request refused before encoding leaves the batch
    // usable; one refused by the dispatcher half way leaves a batch that cannot be committed.
    // Either way the output keeps its canary.
    {
        const int before = g_failures;
        const char *tag = "rejections";
        RoutedScratchLayout lay;
        CHECK(routed_scratch_layout(small, kRoutedTraceNone, lay, err), tag, err.format());
        const uint64_t out_bytes = static_cast<uint64_t>(small.hidden) * 2ull;
        DeviceBuffer x, scratch, out, other;
        CHECK(disp.alloc_shared(out_bytes, x, err) && disp.alloc_shared(lay.total_bytes, scratch, err) &&
                  disp.alloc_shared(out_bytes, out, err) && disp.alloc_shared(lay.total_bytes, other, err),
              tag, err.format());
        memcpy(x.contents(), x_small.data(), out_bytes);
        memset(scratch.contents(), kCanary, lay.total_bytes);
        memset(out.contents(), kCanary, out_bytes);
        const RoutedExpertsRequest good =
            make_request(small, routes[1], small_f11_global.slots, x, scratch, 0, lay.total_bytes, out, 0, kRoutedTraceNone);

        CommandBatch batch;
        RoutedExpertsPlan plan;
        GemvTiming timing;
        CHECK(disp.begin_batch(batch, err), tag, err.format());
        const auto refused = [&](const char *what, const RoutedExpertsRequest &r, const char *field) {
            ComputeError e;
            const bool ok = encode_routed_experts(disp, batch, r, plan, e);
            CHECK(!ok && e.field == field && batch.dispatches() == 0, tag,
                  std::string(what) + (ok ? ": request was encoded" : ": " + e.format()));
        };
        RoutedExpertsRequest r = good;
        r.expert_ids[6] = r.expert_ids[2];
        refused("duplicate expert ID", r, "expert_ids");
        r = good;
        r.expert_ids[0] = 256;
        refused("expert ID out of range", r, "expert_ids");
        r = good;
        r.expert_ids[3] = 5;  // a valid ID with no ready slot
        refused("missing slot", r, "slots");
        r = good;
        std::vector<ReadyExpertSlot> twice = small_f11_global.slots;
        twice.push_back(small_f11_bounded.slots[0]);  // expert 0 again
        r.slots = twice.data();
        r.slot_count = twice.size();
        refused("two slots for one expert", r, "slots");
        r = good;
        r.weights[4] = f32_from_bits(0x7fc00000u);
        refused("NaN weight", r, "weights");
        r = good;
        r.scratch = &other;  // not the buffer the scratch slice was cut from
        refused("scratch buffer mismatch", r, "scratch");
        r = good;
        r.output = nullptr;
        refused("no output buffer", r, "output");
        r = good;
        r.gate_up_variant = F11GemvVariant{F11DecodeKind::kScalar, 100u};
        refused("unsupported F11 variant", r, "f11_variant");
        r = good;
        r.scratch_slice.length_bytes -= 16;
        refused("scratch too small", r, "scratch");
        CHECK(all_canary(bytes_of(out), out_bytes) && all_canary(bytes_of(scratch), lay.total_bytes), tag,
              "a refused request wrote something");

        // The batch that refused all of the above still takes the good request.
        const bool ran_good =
            encode_routed_experts(disp, batch, good, plan, err) && disp.commit(batch, err) && disp.wait(batch, timing, err);
        CHECK(ran_good, tag, err.format());
        if (ran_good) ++g_routed_submissions;
        CHECK(memcmp(out.contents(), bf16_runs[1].routed.data(), out_bytes) == 0, tag,
              "the request encoded after the refused ones gave another result");

        // F11 blocks that were never validated: the dispatcher refuses the first projection.
        F11Placement unbound;
        unbound.bind = false;
        DeviceExperts f11_unbound;
        CHECK(load_f11(disp, small_packed, small, identity_order(small_experts.size()), unbound, f11_unbound, err), tag,
              err.format());
        memset(out.contents(), kCanary, out_bytes);
        RoutedExpertsRequest no_binding = good;
        no_binding.slots = f11_unbound.slots.data();
        no_binding.slot_count = f11_unbound.slots.size();
        CommandBatch poisoned;
        ComputeError e;
        CHECK(disp.begin_batch(poisoned, err), tag, err.format());
        CHECK(!encode_routed_experts(disp, poisoned, no_binding, plan, e) && e.field == "f11_binding" &&
                  e.message.find("rank 0 gate_up") == 0,
              tag, "unvalidated F11 blocks were encoded: " + e.format());
        CHECK(!encode_routed_experts(disp, poisoned, good, plan, e) && e.field == "batch", tag,
              "a batch with a failed encode took another request");
        CHECK(!disp.commit(poisoned, e) && e.field == "batch", tag, "a batch with a failed encode was committed");
        CHECK(all_canary(bytes_of(out), out_bytes), tag, "a batch that was never committed wrote its output");

        // Mixed-layout F11/BF16 expert slots validate only the side(s) that actually use F11.
        {
            std::vector<ReadyExpertSlot> gu_f11_dn_bf16 = small_f11_global.slots;
            std::vector<ReadyExpertSlot> gu_bf16_dn_f11 = small_bf16.slots;
            for (size_t i = 0; i < gu_f11_dn_bf16.size(); ++i) {
                gu_f11_dn_bf16[i].down = small_bf16.slots[i].down;
                gu_bf16_dn_f11[i].down = small_f11_global.slots[i].down;
            }
            const F11GemvVariant bad_var{F11DecodeKind::kScalar, 100u};
            CommandBatch mix_batch;
            CHECK(disp.begin_batch(mix_batch, err), tag, err.format());
            RoutedExpertsRequest rej_gu = good;
            rej_gu.slots = gu_f11_dn_bf16.data();
            rej_gu.slot_count = gu_f11_dn_bf16.size();
            rej_gu.gate_up_variant = bad_var;
            CHECK(!encode_routed_experts(disp, mix_batch, rej_gu, plan, e) && e.field == "f11_variant" &&
                      mix_batch.dispatches() == 0,
                  tag, "unsupported gate_up F11 variant was accepted");
            RoutedExpertsRequest rej_dn = good;
            rej_dn.slots = gu_bf16_dn_f11.data();
            rej_dn.slot_count = gu_bf16_dn_f11.size();
            rej_dn.down_variant = bad_var;
            CHECK(!encode_routed_experts(disp, mix_batch, rej_dn, plan, e) && e.field == "f11_variant" &&
                      mix_batch.dispatches() == 0,
                  tag, "unsupported down F11 variant was accepted");

            const RunOutput ok_gu_f11 = run_routed(disp, "mixed_gu_f11_dn_bf16", small, routes[1], gu_f11_dn_bf16,
                                                   x_small, kTraceAll, kF11ControlVariant, bad_var);
            expect_same(tag, "mixed gate_up F11 / down BF16 ignores unsupported down variant", bf16_runs[1],
                        ok_gu_f11);
            const RunOutput ok_dn_f11 = run_routed(disp, "mixed_gu_bf16_dn_f11", small, routes[1], gu_bf16_dn_f11,
                                                   x_small, kTraceAll, bad_var, kF11ControlVariant);
            expect_same(tag, "mixed gate_up BF16 / down F11 ignores unsupported gate_up variant", bf16_runs[1],
                        ok_dn_f11);
        }
        reports.push_back({"routed_rejections", g_failures == before});
    }

    // 8. The Qwen4 shapes: nine experts, eight routed, on both paths and on the kernel pair
    // that measured fastest in Phase 2.3. Times are single unwarmed submissions, kept only to
    // show the order of magnitude; Phase 2.7 measures.
    double qwen4_bf16_us = 0.0, qwen4_f11_control_us = 0.0, qwen4_f11_dec4_us = 0.0;
    RoutedScratchLayout qwen4_layout;
    uint32_t qwen4_dispatches = 0;
    {
        const int before = g_failures;
        const char *tag = "qwen4_shape";
        const RoutedShape shape = kQwen4RoutedShape;
        const std::vector<uint32_t> ids = {0, 255, 31, 77, 128, 129, 200, 254, 13};
        const auto experts = fixtures::make_routed_experts(shape.hidden, shape.inter, ids, seed + 8000ull, 0.03);
        fixtures::PackedRoutedExperts packed;
        CHECK(fixtures::pack_routed_experts(experts, shape.hidden, shape.inter, 1003ull, packed), tag, "encode_k failed");
        CHECK(packed.experts[0].gate_up.bytes.size() + packed.experts[0].down.bytes.size() == 4374528ull, tag,
              "fixture slot is not the size of a Qwen4 slot");
        DeviceExperts bf16, f11_global, f11_bounded;
        F11Placement bounded;
        bounded.mode = ExceptionBindingMode::kBoundedWindow;
        bounded.gap_bytes = 4096;
        CHECK(load_bf16(disp, experts, identity_order(ids.size()), bf16, err) &&
                  load_f11(disp, packed, shape, shuffled_order(ids.size(), seed + 8100ull), F11Placement{}, f11_global, err) &&
                  load_f11(disp, packed, shape, shuffled_order(ids.size(), seed + 8200ull), bounded, f11_bounded, err),
              tag, err.format());
        const auto x = make_dense_bf16_vec(static_cast<size_t>(shape.hidden), seed + 8300ull, 1.0f);
        const RouteSpec route{"qwen4", {254, 0, 129, 77, 255, 13, 200, 31},
                              {0.31f, 0.22f, 0.15f, 0.11f, 0.08f, 0.06f, 0.04f, 0.03f}};
        fixtures::RoutedReference ref;
        CHECK(fixtures::routed_experts_ref(experts, shape.hidden, shape.inter, route.ids, route.weights, 8, x.data(), ref),
              tag, "reference failed");
        const RunOutput run_bf16 = run_routed(disp, "qwen4_bf16", shape, route, bf16.slots, x, kTraceAll);
        if (run_bf16.ok) {
            expect_same(tag, "BF16 against the host reference", reference_image(shape, run_bf16, ref), run_bf16,
                        "silu_f32");
            const RunOutput f11_control = run_routed(disp, "qwen4_f11_control", shape, route, f11_global.slots, x, kTraceAll);
            expect_same(tag, "F11 control kernels against BF16", run_bf16, f11_control);
            const RunOutput f11_dec4 = run_routed(disp, "qwen4_f11_dec4", shape, route, f11_bounded.slots, x, kTraceAll,
                                                  {F11DecodeKind::kDec4Words, 0u}, {F11DecodeKind::kDec4Bytes, 0u});
            expect_same(tag, "F11 dec4w_s0 / dec4b_s0 against BF16", run_bf16, f11_dec4);
            uint32_t nonfinite = 0;
            for (uint16_t v : run_bf16.routed) nonfinite += bf16_is_finite(v) ? 0u : 1u;
            CHECK(nonfinite == 0, tag, "routed output holds nonfinite values");

            // Without trace, for the scratch a real caller needs and for the times.
            const RunOutput plain_bf16 = run_routed(disp, "qwen4_bf16_plain", shape, route, bf16.slots, x, kRoutedTraceNone);
            const RunOutput plain_control =
                run_routed(disp, "qwen4_f11_control_plain", shape, route, f11_global.slots, x, kRoutedTraceNone);
            const RunOutput plain_dec4 =
                run_routed(disp, "qwen4_f11_dec4_plain", shape, route, f11_bounded.slots, x, kRoutedTraceNone,
                           {F11DecodeKind::kDec4Words, 0u}, {F11DecodeKind::kDec4Bytes, 0u});
            expect_same_untraced(tag, "BF16", run_bf16, plain_bf16);
            expect_same_untraced(tag, "F11 control", run_bf16, plain_control);
            expect_same_untraced(tag, "F11 dec4", run_bf16, plain_dec4);
            CHECK(plain_bf16.layout.total_bytes == 57344ull, tag, "Qwen4 scratch without trace is not 57,344 bytes");
            qwen4_bf16_us = plain_bf16.timing.gpu_seconds * 1e6;
            qwen4_f11_control_us = plain_control.timing.gpu_seconds * 1e6;
            qwen4_f11_dec4_us = plain_dec4.timing.gpu_seconds * 1e6;
            qwen4_layout = plain_bf16.layout;
            qwen4_dispatches = plain_bf16.timing.dispatches;
        }
        reports.push_back({"routed_qwen4_shape", g_failures == before});
    }

    const uint64_t total_submissions = g_routed_submissions + g_weighted_sum_submissions + g_swiglu_submissions;
    const bool all_passed = (g_failures == 0);
    const auto &caps = disp.device_caps();
    const auto &settings = disp.compiler_settings();
    std::ostringstream js;
    js << header_json(header, all_passed);
    js << "  \"error\": null,\n";
    js << "  \"kernel_sha256\": " << json_escape(settings.kernel_sha256) << ",\n";
    js << "  \"device\": " << json_escape(caps.name) << ",\n";
    js << "  \"math_mode\": " << json_escape(settings.math_mode) << ",\n";
    js << "  \"submissions\": " << total_submissions << ",\n";
    js << "  \"submissions_by_kind\": {\"routed\": " << g_routed_submissions
       << ", \"weighted_sum\": " << g_weighted_sum_submissions << ", \"swiglu\": " << g_swiglu_submissions << "},\n";
    js << "  \"weighted_sum_subnormal\": {\"checked\": " << wsum_subnormal_checked
       << ", \"ftz_diffs\": " << wsum_subnormal_ftz_diffs
       << ", \"unexpected_diffs\": " << wsum_subnormal_unexpected_diffs << "},\n";
    js << "  \"qwen4_routed\": {\n";
    js << "    \"dispatches\": " << qwen4_dispatches << ",\n";
    js << "    \"scratch_bytes\": " << qwen4_layout.total_bytes << ",\n";
    js << "    \"single_unwarmed_gpu_us\": {\"bf16\": " << json_f64_sci(qwen4_bf16_us)
       << ", \"f11_scalar_s256\": " << json_f64_sci(qwen4_f11_control_us)
       << ", \"f11_dec4w_s0_dec4b_s0\": " << json_f64_sci(qwen4_f11_dec4_us) << "}\n";
    js << "  },\n";
    js << "  \"cases\": [\n";
    for (size_t i = 0; i < reports.size(); ++i) {
        js << "    {\"name\": " << json_escape(reports[i].name) << ", \"passed\": "
           << (reports[i].passed ? "true" : "false") << "}" << (i + 1 < reports.size() ? "," : "") << "\n";
    }
    js << "  ],\n";
    js << "  \"failures_count\": " << g_failures << "\n";
    js << "}\n";
    if (!write_run_reports(json_path, runs_dir, header.run_id, report_name, js.str())) {
        return 1;
    }
    if (all_passed) {
        printf("test_routed: PASS (%s, %zu cases, %llu submissions [routed=%llu, weighted_sum=%llu, swiglu=%llu], "
               "wsum_subnormal_ftz_diffs=%llu, Qwen4 routed chain: %u dispatches, %llu scratch bytes)\n",
               caps.name.c_str(), reports.size(), static_cast<unsigned long long>(total_submissions),
               static_cast<unsigned long long>(g_routed_submissions),
               static_cast<unsigned long long>(g_weighted_sum_submissions),
               static_cast<unsigned long long>(g_swiglu_submissions),
               static_cast<unsigned long long>(wsum_subnormal_ftz_diffs), qwen4_dispatches,
               static_cast<unsigned long long>(qwen4_layout.total_bytes));
        return 0;
    }
    fprintf(stderr, "test_routed: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
