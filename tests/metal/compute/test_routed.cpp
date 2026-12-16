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

uint8_t *bytes_of(const DeviceBuffer &b) {
    return static_cast<uint8_t *>(b.contents());
}

uint64_t exception_buffer_bytes(uint64_t logical_end) {
    return std::max(logical_end + f11::kSlack, (logical_end & ~3ull) + 8ull);
}

// One arrangement of a fixture on the device. Slots point into `buffers`, so an instance stays
// where it was built.
struct DeviceExperts {
    std::deque<DeviceBuffer> buffers;
    std::vector<ReadyExpertSlot> slots;  // in physical order

    DeviceExperts() = default;
    DeviceExperts(const DeviceExperts &) = delete;
    DeviceExperts &operator=(const DeviceExperts &) = delete;
};

// BF16 weights of all experts in one buffer; physical position i holds experts[order[i]].
bool load_bf16(const Dispatcher &disp,
               const std::vector<fixtures::RoutedExpertWeights> &experts,
               const std::vector<uint32_t> &order,
               DeviceExperts &out,
               ComputeError &err) {
    uint64_t total = 0;
    for (uint32_t idx : order) total += (experts[idx].gate_up.size() + experts[idx].down.size()) * 2ull;
    out.buffers.emplace_back();
    DeviceBuffer &buf = out.buffers.back();
    if (!disp.alloc_shared(total, buf, err)) return false;
    uint64_t at = 0;
    for (uint32_t pos = 0; pos < order.size(); ++pos) {
        const auto &e = experts[order[pos]];
        ReadyExpertSlot s;
        s.expert_id = e.expert_id;
        s.physical_slot = pos;
        const auto put = [&](const std::vector<uint16_t> &w, ReadyProjection &p) {
            memcpy(bytes_of(buf) + at, w.data(), w.size() * 2ull);
            p.layout = WeightLayout::kBf16RowMajor;
            p.weights = &buf;
            p.weights_slice = buf.slice(at, w.size() * 2ull);
            at += w.size() * 2ull;
        };
        put(e.gate_up, s.gate_up);
        put(e.down, s.down);
        out.slots.push_back(s);
    }
    return true;
}

struct F11Placement {
    ExceptionBindingMode mode = ExceptionBindingMode::kGlobalList;
    bool buffer_per_slot = false;
    uint64_t gap_bytes = 0;  // before every slot; a multiple of 16
    bool bind = true;        // false leaves the blocks unvalidated, for the rejection test
};

// Packed slots, unchanged, at the offsets `place` asks for; physical position i holds
// packed.experts[order[i]]. Exceptions are bound as the whole list or as one window per block.
bool load_f11(const Dispatcher &disp,
              const fixtures::PackedRoutedExperts &packed,
              const RoutedShape &shape,
              const std::vector<uint32_t> &order,
              const F11Placement &place,
              DeviceExperts &out,
              ComputeError &err) {
    const size_t n = packed.experts.size();
    out.buffers.emplace_back();
    DeviceBuffer &exc = out.buffers.back();
    // Offset and length of each block's exception slice, gate/up then down per expert.
    std::vector<uint64_t> win_off(2 * n, 0), win_len(2 * n, 0);
    if (place.mode == ExceptionBindingMode::kGlobalList) {
        const uint64_t bytes = exception_buffer_bytes(packed.exception_list.size());
        if (!disp.alloc_shared(bytes, exc, err)) return false;
        memset(exc.contents(), 0, bytes);
        memcpy(exc.contents(), packed.exception_list.data(), packed.exception_list.size());
        for (size_t i = 0; i < 2 * n; ++i) win_len[i] = bytes;
    } else {
        uint64_t total = 0;
        for (size_t e = 0; e < n; ++e) {
            const uint64_t lens[2] = {packed.experts[e].gate_up.exception_length, packed.experts[e].down.exception_length};
            for (int b = 0; b < 2; ++b) {
                win_off[2 * e + b] = total;
                win_len[2 * e + b] = (exception_buffer_bytes(lens[b]) + 15ull) & ~15ull;
                total += win_len[2 * e + b];
            }
        }
        if (!disp.alloc_shared(total, exc, err)) return false;
        memset(exc.contents(), 0, total);
        for (size_t e = 0; e < n; ++e) {
            const fixtures::PackedRoutedExperts::Block *blocks[2] = {&packed.experts[e].gate_up, &packed.experts[e].down};
            for (int b = 0; b < 2; ++b) {
                memcpy(bytes_of(exc) + win_off[2 * e + b], packed.exception_list.data() + blocks[b]->exception_base,
                       blocks[b]->exception_length);
            }
        }
    }

    const uint64_t slot_bytes = packed.experts[0].gate_up.bytes.size() + packed.experts[0].down.bytes.size();
    DeviceBuffer *wbuf = nullptr;
    if (!place.buffer_per_slot) {
        out.buffers.emplace_back();
        wbuf = &out.buffers.back();
        const uint64_t bytes = order.size() * (slot_bytes + place.gap_bytes);
        if (!disp.alloc_shared(bytes, *wbuf, err)) return false;
        memset(wbuf->contents(), 0xC3, bytes);
    }
    for (uint32_t pos = 0; pos < order.size(); ++pos) {
        const size_t e = order[pos];
        const auto &pe = packed.experts[e];
        uint64_t off = pos * (slot_bytes + place.gap_bytes) + place.gap_bytes;
        if (place.buffer_per_slot) {
            out.buffers.emplace_back();
            wbuf = &out.buffers.back();
            if (!disp.alloc_shared(place.gap_bytes + slot_bytes, *wbuf, err)) return false;
            memset(wbuf->contents(), 0xC3, place.gap_bytes + slot_bytes);
            off = place.gap_bytes;
        }
        ReadyExpertSlot s;
        s.expert_id = pe.expert_id;
        s.physical_slot = pos;
        const auto put = [&](const fixtures::PackedRoutedExperts::Block &blk, int which, int32_t rows, int32_t k,
                             ReadyProjection &p) -> bool {
            memcpy(bytes_of(*wbuf) + off, blk.bytes.data(), blk.bytes.size());
            p.layout = WeightLayout::kF11K;
            p.weights = wbuf;
            p.weights_slice = wbuf->slice(off, blk.bytes.size());
            p.exception_mode = place.mode;
            p.exceptions = &exc;
            p.exceptions_slice = exc.slice(win_off[2 * e + which], win_len[2 * e + which]);
            p.exception_base = blk.exception_base;
            p.exception_length = blk.exception_length;
            const F11KBinding binding{off, rows, k, blk.exception_base, blk.exception_length};
            off += blk.bytes.size();
            return !place.bind || disp.bind_f11_k_block(*wbuf, binding, err);
        };
        if (!put(pe.gate_up, 0, shape.inter * 2, shape.hidden, s.gate_up) ||
            !put(pe.down, 1, shape.hidden, shape.inter, s.down)) {
            return false;
        }
        out.slots.push_back(s);
    }
    return true;
}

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

uint64_t g_submissions = 0;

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
    ++g_submissions;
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

    // 1. The weighted sum kernel against the host reference: the hand-computed cases that pin
    // the accumulator order and both roundings, then dense vectors for every term count, with
    // strides wider than the vectors and canaries in the gaps.
    {
        const int before = g_failures;
        for (const auto &c : fixtures::weighted_sum_hand_cases()) {
            DeviceBuffer in, s16, s32;
            CHECK(disp.alloc_shared(16, in, err) && disp.alloc_shared(2, s16, err) && disp.alloc_shared(4, s32, err),
                  c.label, err.format());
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
            CHECK(disp.run_weighted_sum(v, {&in, &s16, &s32, nullptr}, err), c.label, err.format());
            uint16_t got16 = 0;
            uint32_t got32 = 0;
            memcpy(&got16, s16.contents(), 2);
            memcpy(&got32, s32.contents(), 4);
            char msg[96];
            snprintf(msg, sizeof msg, "got f32 0x%08x bf16 0x%04x, want 0x%08x 0x%04x", got32, got16, c.want_f32,
                     c.want_bf16);
            CHECK(got32 == c.want_f32 && got16 == c.want_bf16, c.label, msg);
        }

        const int32_t dim = 2048;
        for (uint32_t count : {1u, 2u, 3u, 4u, 5u, 7u, 8u}) {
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
                CHECK(disp.run_weighted_sum(v, {&in, &s16, &s32, &terms}, err), tag.c_str(), err.format());
                CHECK(memcmp(s32.contents(), ref32.data(), dim * 4ull) == 0, tag.c_str(), "FP32 sum differs from host");
                CHECK(memcmp(s16.contents(), ref16.data(), dim * 2ull) == 0, tag.c_str(), "BF16 sum differs from host");
                CHECK(memcmp(terms.contents(), ref_terms.data(), vec_elems * 2ull) == 0, tag.c_str(),
                      "terms differ from host, or a gap between two terms was written");
                CHECK(memcmp(in.contents(), inputs.data(), vec_elems * 2ull) == 0, tag.c_str(), "inputs were modified");

                // The sum alone must not depend on which outputs were asked for.
                memset(s32.contents(), kCanary, dim * 4ull);
                v.output_flags = kOutputF32;
                CHECK(disp.run_weighted_sum(v, {&in, nullptr, &s32, nullptr}, err), tag.c_str(), err.format());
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
            CHECK(disp.run_swiglu(batched, {&gu_buf, &m16, &m32, &s32}, err), tag.c_str(), err.format());

            for (uint32_t t = 0; t < count; ++t) {
                SwiGluView single;
                single.inter = inter;
                single.gate_up_bf16 = gu_buf.slice(t * gu_stride * 2ull, inter * 4ull);
                single.mid_bf16 = one16.slice(t * mid_stride * 2ull, inter * 2ull);
                single.mid_f32 = one32.slice(t * mid_stride * 4ull, inter * 4ull);
                single.silu_f32 = ones32.slice(t * mid_stride * 4ull, inter * 4ull);
                single.output_flags = kOutputBf16 | kOutputF32 | kOutputAuxF32;
                CHECK(disp.run_swiglu(single, {&gu_buf, &one16, &one32, &ones32}, err), tag.c_str(), err.format());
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
            CHECK(disp.wait(b, timing, err), tag, err.format());
            CHECK(disp.wait(a, timing, err), tag, err.format());
            CHECK(!a.in_flight() && !b.in_flight(), tag, "a waited batch is still in flight");
            CHECK(!disp.wait(a, timing, again) && again.field == "batch", tag, "a batch was waited for twice");
            g_submissions += 2;
            expect_same(tag, "submission A among two in flight", solo_a, collect(0, 0));
            expect_same(tag, "submission B among two in flight", solo_b, collect(total, out_bytes));
            CHECK(all_canary(bytes_of(outs) + 2 * out_bytes, out_bytes), tag, "the unused output slice was written");
        }
        {
            // Both requests in one batch.
            memset(scratch.contents(), kCanary, 2 * total);
            memset(outs.contents(), kCanary, 3 * out_bytes);
            CommandBatch both;
            CHECK(disp.begin_batch(both, err) && encode_routed_experts(disp, both, req_a, plan, err) &&
                      encode_routed_experts(disp, both, req_b, plan, err) && both.dispatches() == 2 * plan.dispatches &&
                      disp.commit(both, err) && disp.wait(both, timing, err),
                  tag, err.format());
            ++g_submissions;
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
            CHECK(disp.wait(a, timing, err), tag, err.format());
            expect_same(tag, "submission A before the refused one", solo_a, collect(0, 0));
            CHECK(all_canary(bytes_of(outs) + 2 * out_bytes, out_bytes), tag, "the refused submission wrote its output");
            CHECK(disp.commit(c, err) && disp.wait(c, timing, err), tag, err.format());
            g_submissions += 2;
            expect_same(tag, "the refused submission, committed after A completed", solo_b, collect(0, 2 * out_bytes));
        }
        {
            // A batch dropped while in flight completes before its buffers can go away.
            memset(outs.contents(), kCanary, 3 * out_bytes);
            {
                CommandBatch dropped;
                CHECK(disp.begin_batch(dropped, err) && encode_routed_experts(disp, dropped, req_a, plan, err) &&
                          disp.commit(dropped, err),
                      tag, err.format());
            }
            ++g_submissions;
            expect_same(tag, "a batch destroyed while in flight", solo_a, collect(0, 0));
            CommandBatch after;
            CHECK(disp.begin_batch(after, err) && encode_routed_experts(disp, after, req_a, plan, err) &&
                      disp.commit(after, err) && disp.wait(after, timing, err),
                  tag, "the scratch of a destroyed batch was not released: " + err.format());
            ++g_submissions;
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
        CHECK(encode_routed_experts(disp, batch, good, plan, err) && disp.commit(batch, err) &&
                  disp.wait(batch, timing, err),
              tag, err.format());
        ++g_submissions;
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

    const bool all_passed = (g_failures == 0);
    const auto &caps = disp.device_caps();
    const auto &settings = disp.compiler_settings();
    std::ostringstream js;
    js << header_json(header, all_passed);
    js << "  \"error\": null,\n";
    js << "  \"kernel_sha256\": " << json_escape(settings.kernel_sha256) << ",\n";
    js << "  \"device\": " << json_escape(caps.name) << ",\n";
    js << "  \"math_mode\": " << json_escape(settings.math_mode) << ",\n";
    js << "  \"submissions\": " << g_submissions << ",\n";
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
        printf("test_routed: PASS (%s, %zu cases, %llu submissions, Qwen4 routed chain: %u dispatches, %llu scratch bytes)\n",
               caps.name.c_str(), reports.size(), static_cast<unsigned long long>(g_submissions), qwen4_dispatches,
               static_cast<unsigned long long>(qwen4_layout.total_bytes));
        return 0;
    }
    fprintf(stderr, "test_routed: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
