#pragma STDC FP_CONTRACT OFF

// Device tests of Phase 2.5: the combine kernel on its own, then whole MoE sublayers with the
// router's logits computed on the device and the routes chosen from them on the host. The F11
// path is compared with the Metal BF16 path at every stage, and the BF16 path with a host
// reference that shares no code with the staging or the planning.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/resident_stage.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "device_experts.h"
#include "report.h"
#include "routed_fixtures.h"
#include "sublayer_compare.h"
#include "sublayer_fixtures.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::models::qwen4_moe::metal;
using fixtures::bytes_of;
using fixtures::DeviceExperts;
using fixtures::F11Placement;
using fixtures::kBf16Stages;
using fixtures::load_bf16;
using fixtures::load_f11;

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
constexpr uint16_t kCanaryWord = 0xEEEEu;
constexpr uint64_t kGuardBytes = 64;
// What a layer's buffer holds before and after its residents.
constexpr uint8_t kResidentFill = 0xC3;

bool all_bytes(const uint8_t *p, uint64_t n, uint8_t value) {
    for (uint64_t i = 0; i < n; ++i) {
        if (p[i] != value) return false;
    }
    return true;
}

bool all_canary(const uint8_t *p, uint64_t n) {
    return all_bytes(p, n, kCanary);
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::string ids_text(const uint32_t *ids, uint32_t n) {
    std::string s;
    for (uint32_t t = 0; t < n; ++t) s += (t ? " " : "") + std::to_string(ids[t]);
    return s;
}

// A layer's router and shared expert on the device. The descriptions point into `buf`, so an
// instance stays where it was built.
struct DeviceLayer {
    DeviceBuffer buf;
    ReadyRouter router;
    ReadySharedExpert shared;
    // The whole buffer as load_layer left it, the fill around the residents included, and where
    // the residents are in it. Empty until the layer is loaded. No submission writes any of it.
    std::vector<uint8_t> loaded;
    uint64_t residents_at = 0;
    uint64_t residents_bytes = 0;

    DeviceLayer() = default;
    DeviceLayer(const DeviceLayer &) = delete;
    DeviceLayer &operator=(const DeviceLayer &) = delete;
};

bool load_layer(const Dispatcher &disp,
                const MoeSublayerShape &shape,
                const std::vector<uint16_t> &router,
                const fixtures::SharedExpertWeights &sh,
                DeviceLayer &out,
                ComputeError &err) {
    LayerResidents res;
    const LayerResidentSources src{router.data(), sh.gate.data(), sh.up.data(), sh.down.data(), sh.gate_row.data()};
    if (!assemble_layer_residents(shape, src, 0, res, err)) return false;
    LayerResidentOffsets at;
    if (!layer_resident_offsets(shape, at, err)) return false;
    const uint64_t base = 4096;  // not at the start of the buffer
    if (!disp.alloc_shared(base + at.total_bytes + kGuardBytes, out.buf, err)) return false;
    memset(out.buf.contents(), kResidentFill, base + at.total_bytes + kGuardBytes);
    if (!copy_layer_residents(res, shape, bytes_of(out.buf) + base, at.total_bytes, err)) return false;
    if (!describe_layer_residents(out.buf, base, shape, out.router, out.shared, err)) return false;
    out.residents_at = base;
    out.residents_bytes = at.total_bytes;
    out.loaded.assign(bytes_of(out.buf), bytes_of(out.buf) + base + at.total_bytes + kGuardBytes);
    return true;
}

// What a submission did to a layer's buffer, which it only reads; empty when nothing.
std::string layer_damage(const DeviceLayer &layer) {
    const uint8_t *now = bytes_of(layer.buf);
    const uint64_t end = layer.residents_at + layer.residents_bytes;
    if (!all_bytes(now, layer.residents_at, kResidentFill)) return "the bytes before the layer's residents were written";
    if (!all_bytes(now + end, layer.loaded.size() - end, kResidentFill)) {
        return "the bytes after the layer's residents were written";
    }
    if (memcmp(now + layer.residents_at, layer.loaded.data() + layer.residents_at, layer.residents_bytes) != 0) {
        return "the layer's resident weights were changed";
    }
    return "";
}

struct RunSpec {
    const std::vector<ReadyExpertSlot> *slots = nullptr;
    F11GemvVariant gate_up_variant = kF11ControlVariant;
    F11GemvVariant down_variant = kF11ControlVariant;
    uint32_t trace_flags = kMoeTraceNone;
    const RouteSelection *replay = nullptr;  // routes to use in place of the router's
    uint32_t parts = kMoePartsAll;
    // The shared expert in a submission of its own, committed before the routes are chosen.
    bool shared_first = false;
};

bool same_variant(const F11GemvVariant &a, const F11GemvVariant &b) {
    return a.decode == b.decode && a.stage_words == b.stage_words;
}

// Where the plan of a run took its routed experts from. This is as far as the API reports: the
// plan names each rank's slot, its layout and exception binding, and the F11 variants it hands
// the dispatcher; the dispatcher does not say which kernel it then ran.
struct ResolvedRouted {
    bool recorded = false;  // the run encoded the routed experts
    uint32_t top_k = 0;
    F11GemvVariant gate_up_variant;
    F11GemvVariant down_variant;
    struct Rank {
        uint32_t expert_id = 0;
        uint32_t physical_slot = 0;
        WeightLayout gate_up_layout = WeightLayout::kBf16RowMajor;
        WeightLayout down_layout = WeightLayout::kBf16RowMajor;
        ExceptionBindingMode gate_up_mode = ExceptionBindingMode::kNone;
        ExceptionBindingMode down_mode = ExceptionBindingMode::kNone;
    } rank[kMaxRoutedExperts];
};

ResolvedRouted resolved_routed(const MoeSublayerPlan &plan, uint32_t top_k) {
    ResolvedRouted r;
    r.recorded = true;
    r.top_k = std::min(top_k, kMaxRoutedExperts);
    r.gate_up_variant = plan.routed_request.gate_up_variant;
    r.down_variant = plan.routed_request.down_variant;
    for (uint32_t t = 0; t < r.top_k; ++t) {
        const ProjectionView &gu = plan.routed.gate_up[t];
        const ProjectionView &dn = plan.routed.down[t];
        r.rank[t].expert_id = gu.expert_id;
        r.rank[t].physical_slot = gu.physical_slot;
        r.rank[t].gate_up_layout = gu.layout;
        r.rank[t].down_layout = dn.layout;
        r.rank[t].gate_up_mode = gu.exception_mode;
        r.rank[t].down_mode = dn.exception_mode;
    }
    return r;
}

bool same_resolved(const ResolvedRouted &a, const ResolvedRouted &b) {
    bool same = a.recorded == b.recorded && a.top_k == b.top_k && same_variant(a.gate_up_variant, b.gate_up_variant) &&
                same_variant(a.down_variant, b.down_variant);
    for (uint32_t t = 0; same && t < a.top_k; ++t) {
        const ResolvedRouted::Rank &x = a.rank[t], &y = b.rank[t];
        same = x.expert_id == y.expert_id && x.physical_slot == y.physical_slot && x.gate_up_layout == y.gate_up_layout &&
               x.down_layout == y.down_layout && x.gate_up_mode == y.gate_up_mode && x.down_mode == y.down_mode;
    }
    return same;
}

// What the submissions of one sublayer left behind.
struct SublayerRun : fixtures::SublayerImage {
    // `executed`: every submission completed and the scratch and the output were read back.
    // `validated`: no check run_sublayer makes of the run itself failed (guards, regions no part
    // of it writes, the layer, the input, dispatch counts). `ok` is both, and what a comparison
    // may rely on: a run that wrote where it must not is not compared as if it were sound.
    bool ok = false;
    bool executed = false;
    bool validated = false;
    int failures = 0;         // checks of this run that failed
    RouteSelection selected;  // from the device's logits
    RouteSelection routes;    // as used
    ResolvedRouted resolved;  // what the plan made of the routes
    GemvTiming router_timing;
    GemvTiming sublayer_timing;
    double select_seconds = 0.0;
    uint32_t sublayer_dispatches = 0;
};

uint64_t g_submissions = 0;

// Who writes a region of the scratch (fixtures::sublayer_regions names them).
enum RegionWriter : uint32_t {
    kByRouter = 1u << 0,   // logits
    kByShared = 1u << 1,   // kMoePartShared
    kByRouted = 1u << 2,   // kMoePartRouted
    kByCombine = 1u << 3,  // kMoePartCombine or kMoePartGated: the sigmoid and the gated vector
};

uint32_t region_writer(const std::string &name) {
    if (name.rfind("logits_", 0) == 0) return kByRouter;
    if (name.rfind("shared_", 0) == 0) return kByShared;
    if (name.rfind("routed_", 0) == 0) return kByRouted;
    if (name == "sig_f32" || name == "gated_bf16") return kByCombine;
    return 0u;  // a region no one is known to write must stay as it was
}

uint32_t writers_of_parts(uint32_t parts) {
    uint32_t w = 0;
    if ((parts & kMoePartShared) != 0) w |= kByShared;
    if ((parts & kMoePartRouted) != 0) w |= kByRouted;
    if ((parts & (kMoePartCombine | kMoePartGated)) != 0) w |= kByCombine;
    return w;
}

// The first region none of `writers` writes that no longer holds the canary; empty when none.
std::string first_touched_region(const uint8_t *scratch, const std::vector<fixtures::Region> &regions, uint32_t writers) {
    for (const fixtures::Region &rg : regions) {
        if ((region_writer(rg.name) & writers) == 0 && !all_canary(scratch + rg.offset, rg.stride * rg.vectors)) {
            return rg.name;
        }
    }
    return "";
}

// Copies the regions of `writers` into `kept`, to compare them after a later submission.
void keep_regions(std::vector<uint8_t> &kept, const uint8_t *scratch, const std::vector<fixtures::Region> &regions,
                  uint32_t writers) {
    for (const fixtures::Region &rg : regions) {
        if ((region_writer(rg.name) & writers) != 0) {
            memcpy(kept.data() + rg.offset, scratch + rg.offset, rg.stride * rg.vectors);
        }
    }
}

// The first region of `writers` that differs from its copy in `kept`; empty when none.
std::string first_changed_region(const uint8_t *scratch, const std::vector<uint8_t> &kept,
                                 const std::vector<fixtures::Region> &regions, uint32_t writers) {
    for (const fixtures::Region &rg : regions) {
        if ((region_writer(rg.name) & writers) != 0 &&
            memcmp(kept.data() + rg.offset, scratch + rg.offset, rg.stride * rg.vectors) != 0) {
            return rg.name;
        }
    }
    return "";
}

// One sublayer: the router's submission, route selection on the host, then the rest, with
// canaries around the scratch and the output. After every submission the run checks what must
// still be as it was: the guards, the regions no part that has run writes, the output until the
// combine, the layer's buffer and the input. A later submission overwrites the scratch, so a
// write past a region would not show at the end.
SublayerRun run_sublayer(const Dispatcher &disp,
                         const std::string &tag,
                         const MoeSublayerShape &shape,
                         const DeviceLayer &layer,
                         const RunSpec &spec,
                         const std::vector<uint16_t> &x) {
    SublayerRun out;
    out.shape = shape;
    ComputeError err;
    // A check of this run: a failure is the test's and the run's.
    const auto check = [&](bool cond, const std::string &msg) {
        if (cond) return;
        fail(tag.c_str(), msg);
        ++out.failures;
    };
    if (layer.loaded.empty()) {
        check(false, "the layer was not loaded");
        return out;
    }
    if (!moe_sublayer_layout(shape, spec.trace_flags, out.layout, err)) {
        check(false, err.format());
        return out;
    }
    const uint64_t total = out.layout.total_bytes;
    const uint64_t out_bytes = static_cast<uint64_t>(shape.routed.hidden) * 2ull;
    DeviceBuffer x_buf, scratch_buf, out_buf;
    if (!disp.alloc_shared(x.size() * 2ull, x_buf, err) || !disp.alloc_shared(total + 2 * kGuardBytes, scratch_buf, err) ||
        !disp.alloc_shared(out_bytes + 2 * kGuardBytes, out_buf, err)) {
        check(false, err.format());
        return out;
    }
    memcpy(x_buf.contents(), x.data(), x.size() * 2ull);
    memset(scratch_buf.contents(), kCanary, total + 2 * kGuardBytes);
    memset(out_buf.contents(), kCanary, out_bytes + 2 * kGuardBytes);

    const std::vector<fixtures::Region> regions = fixtures::sublayer_regions(out.layout, shape);
    const uint8_t *scratch = bytes_of(scratch_buf) + kGuardBytes;
    // What holds once a submission has completed. `writers` are those that have run or may be
    // running: a submission in flight may or may not have written its regions yet, so nothing
    // is asserted of them and they are not read.
    const auto settled = [&](const std::string &after, uint32_t writers, bool output_written) {
        check(all_canary(bytes_of(scratch_buf), kGuardBytes) && all_canary(scratch + total, kGuardBytes),
              after + ": a dispatch wrote outside the scratch slice");
        check(all_canary(bytes_of(out_buf), kGuardBytes) &&
                  all_canary(bytes_of(out_buf) + kGuardBytes + out_bytes, kGuardBytes),
              after + ": a dispatch wrote outside the output slice");
        check(output_written || all_canary(bytes_of(out_buf) + kGuardBytes, out_bytes),
              after + ": the output was written before or without the combine");
        const std::string touched = first_touched_region(scratch, regions, writers);
        check(touched.empty(), after + ": region " + touched + " was written, which no part that has run writes");
        const std::string damage = layer_damage(layer);
        check(damage.empty(), after + ": " + damage);
        check(memcmp(x_buf.contents(), x.data(), x.size() * 2ull) == 0, after + ": the input was modified");
    };

    RouterRequest rreq;
    rreq.shape = shape;
    rreq.router = &layer.router;
    rreq.input = &x_buf;
    rreq.input_slice = x_buf.slice(0, out_bytes);
    rreq.scratch = &scratch_buf;
    rreq.scratch_slice = scratch_buf.slice(kGuardBytes, total);
    rreq.trace_flags = spec.trace_flags;

    MoeSublayerRequest req;
    req.shape = shape;
    req.slots = spec.slots ? spec.slots->data() : nullptr;
    req.slot_count = spec.slots ? spec.slots->size() : 0;
    req.gate_up_variant = spec.gate_up_variant;
    req.down_variant = spec.down_variant;
    req.shared = &layer.shared;
    req.input = rreq.input;
    req.input_slice = rreq.input_slice;
    req.scratch = rreq.scratch;
    req.scratch_slice = rreq.scratch_slice;
    const bool do_combine = (spec.parts & kMoePartCombine) != 0;
    if (do_combine) {
        req.output = &out_buf;
        req.output_slice = out_buf.slice(kGuardBytes, out_bytes);
    }
    req.trace_flags = spec.trace_flags;

    // The shared expert does not wait for the routes.
    CommandBatch shared_batch;
    MoeSublayerPlan shared_plan;
    const bool shared_first = spec.shared_first && (spec.parts & kMoePartShared) != 0;
    if (shared_first) {
        MoeSublayerRequest sreq = req;
        sreq.parts = kMoePartShared;
        sreq.output = nullptr;
        sreq.output_slice = BufferSlice{};
        if (!disp.begin_batch(shared_batch, err) || !encode_moe_sublayer(disp, shared_batch, sreq, shared_plan, err) ||
            !disp.commit(shared_batch, err)) {
            check(false, "shared submission: " + err.format());
            return out;
        }
    }
    // Until the last submission: the router's regions, and the shared expert's once its own
    // submission is under way.
    const uint32_t early = kByRouter | (shared_first ? static_cast<uint32_t>(kByShared) : 0u);

    CommandBatch router_batch;
    RouterPlan rplan;
    if (!disp.begin_batch(router_batch, err) || !encode_router(disp, router_batch, rreq, rplan, err) ||
        !disp.commit(router_batch, err) || !disp.wait(router_batch, out.router_timing, err)) {
        check(false, "router submission: " + err.format());
        return out;
    }
    ++g_submissions;
    check(router_batch.dispatches() == 1, "the router is not one dispatch");
    settled("after the router's submission", early, false);
    // The logits as the router left them: no later submission writes them.
    std::vector<uint8_t> kept(static_cast<size_t>(total), kCanary);
    keep_regions(kept, scratch, regions, kByRouter);

    const auto t_select = std::chrono::steady_clock::now();
    const auto *logits = reinterpret_cast<const uint16_t *>(scratch + out.layout.logits_bf16);
    const bool selected = select_routes(logits, shape.routed, out.selected, nullptr, err);
    out.select_seconds = seconds_since(t_select);
    if (!selected) {
        check(false, "route selection: " + err.format());
        return out;
    }
    out.routes = spec.replay ? *spec.replay : out.selected;
    if (!set_routes(req, out.routes, err)) {
        check(false, "routes: " + err.format());
        return out;
    }
    req.parts = shared_first ? (spec.parts & ~static_cast<uint32_t>(kMoePartShared)) : spec.parts;

    CommandBatch batch;
    MoeSublayerPlan plan;
    if (!disp.begin_batch(batch, err) || !encode_moe_sublayer(disp, batch, req, plan, err)) {
        check(false, "sublayer encode: " + err.format());
        return out;
    }
    if ((req.parts & kMoePartRouted) != 0) out.resolved = resolved_routed(plan, shape.routed.top_k);
    if (shared_first) {
        // The rest reads what the shared submission writes: while that one is in flight the
        // commit is refused, and the batch stays open for another commit.
        if ((req.parts & kMoePartCombine) != 0) {
            ComputeError busy;
            check(!disp.commit(batch, busy) && busy.field == "in_flight",
                  "the combine was committed while the shared expert's submission was in flight");
        }
        GemvTiming st;
        if (!disp.wait(shared_batch, st, err)) {
            check(false, "shared submission: " + err.format());
            return out;
        }
        ++g_submissions;
        check(st.dispatches == 4 && shared_plan.dispatches == 4, "the shared expert is not four dispatches");
        settled("after the shared expert's submission", early, false);
        const std::string changed = first_changed_region(scratch, kept, regions, kByRouter);
        check(changed.empty(), "the shared expert's submission rewrote region " + changed);
        keep_regions(kept, scratch, regions, kByShared);
    }
    if (!disp.commit(batch, err) || !disp.wait(batch, out.sublayer_timing, err)) {
        check(false, "sublayer submission: " + err.format());
        return out;
    }
    ++g_submissions;
    out.sublayer_dispatches = batch.dispatches();
    check(batch.dispatches() == plan.dispatches && out.sublayer_timing.dispatches == plan.dispatches,
          "dispatch count differs from the plan");
    // Regions of a part the run leaves out stay as they were, and so does the output without
    // the combine.
    settled("after the sublayer's submission", kByRouter | writers_of_parts(spec.parts), do_combine);
    const std::string changed = first_changed_region(scratch, kept, regions, early);
    check(changed.empty(), "the last submission rewrote region " + changed + ", which an earlier one had written");
    out.scratch.assign(scratch, scratch + total);
    out.out.resize(static_cast<size_t>(shape.routed.hidden));
    memcpy(out.out.data(), bytes_of(out_buf) + kGuardBytes, out_bytes);
    out.executed = true;
    out.validated = out.failures == 0;
    out.ok = out.executed && out.validated;
    return out;
}

// The first value two runs disagree on (fixtures::first_image_difference); a run that did not
// complete, or that failed a check of its own, differs from everything.
bool first_difference(const SublayerRun &want,
                      const SublayerRun &got,
                      const std::vector<std::string> &skip,
                      const std::vector<std::string> &only,
                      std::string &where) {
    if (!want.ok || !got.ok) {
        const SublayerRun &bad = want.ok ? got : want;
        where = bad.executed ? "a run failed its own checks" : "a run did not complete";
        return true;
    }
    return fixtures::first_image_difference(want, got, skip, only, where);
}

void expect_same(const std::string &tag, const std::string &what, const SublayerRun &want, const SublayerRun &got,
                 const std::vector<std::string> &skip = {}, const std::vector<std::string> &only = {}) {
    std::string where;
    CHECK(!first_difference(want, got, skip, only, where), tag.c_str(), what + ": " + where);
}

// The first region of a fully traced layout that this one lacks; empty when all are there. The
// host reference has a value for every one of them, and nowhere to put it without the region.
std::string missing_trace_region(const MoeSublayerLayout &l) {
    const RoutedScratchLayout &r = l.routed_layout;
    const std::pair<const char *, uint64_t> traced[] = {
        {"logits_f32", l.logits_f32},
        {"routed_gate_up_f32", r.gate_up_f32},
        {"routed_silu_f32", r.silu_f32},
        {"routed_mid_f32", r.mid_f32},
        {"routed_down_f32", r.down_f32},
        {"routed_terms_bf16", r.terms_bf16},
        {"routed_sum_f32", r.sum_f32},
        {"shared_gate_up_f32", l.shared_gate_up_f32},
        {"shared_silu_f32", l.shared_silu_f32},
        {"shared_mid_f32", l.shared_mid_f32},
        {"shared_down_f32", l.shared_down_f32},
        {"shared_gate_f32", l.shared_gate_f32},
        {"sig_f32", l.sig_f32},
        {"gated_bf16", l.gated_bf16},
    };
    for (const auto &region : traced) {
        if (region.second == kNoScratchRegion) return region.first;
    }
    return "";
}

// The image a traced run laid out like `like` must have left: the canary run_sublayer fills the
// scratch with, and the reference's values over it. It is not built from the run's own bytes, so
// whatever a device wrote between the values (after the gate's four words, after the one
// sigmoid, past a rank's vector) differs from it.
fixtures::SublayerImage expected_image(const fixtures::SublayerImage &like, const fixtures::SublayerReference &ref) {
    fixtures::SublayerImage blank;
    blank.shape = like.shape;
    blank.layout = like.layout;
    blank.scratch.assign(like.scratch.size(), kCanary);
    blank.out.assign(like.out.size(), kCanaryWord);
    return fixtures::reference_image(blank, ref);
}

// The host reference laid out like the fully traced run `like`. From a run that lacks a trace
// region there is no image to build: the result is then not `ok`, and differs from everything.
SublayerRun reference_image(const SublayerRun &like, const fixtures::SublayerReference &ref) {
    SublayerRun img = like;
    const std::string missing = missing_trace_region(like.layout);
    if (!missing.empty()) {
        fail("reference_image", "the run is not fully traced: its layout has no " + missing);
        img.ok = img.executed = false;
        return img;
    }
    static_cast<fixtures::SublayerImage &>(img) = expected_image(like, ref);
    return img;
}

// Calls of expect_host: all of them, and those that had a sound, fully traced run to compare.
// The ones that then found no difference are g_host_comparisons below.
struct HostComparisonCounts {
    uint32_t attempted = 0;
    uint32_t completed = 0;
};
HostComparisonCounts g_host_counts;

// What the comparisons with the host reference found in the exp stages, over the whole run:
// g_host_comparisons comparisons found no difference, and the distances are theirs alone. One
// that stops at a difference has seen only the stages before it.
uint32_t g_host_comparisons = 0;
uint32_t g_silu_max_ulp_vs_host = 0;
uint32_t g_sig_max_ulp_vs_host = 0;
uint32_t g_sig_rounded_apart = 0;

// A traced BF16 run against its host reference: SiLU and the sigmoid by distance, every other
// stage bit for bit. `ref` must be anchored at the run's own sigmoid (traced_sig_f32), or a
// sigmoid that rounds to another word than the host's shows up as a difference in gated_bf16.
void expect_host(const std::string &tag, const SublayerRun &run, const fixtures::SublayerReference &ref) {
    const std::string what = "Metal BF16 path against the host reference: ";
    ++g_host_counts.attempted;
    if (!run.ok) {
        fail(tag.c_str(), what + (run.executed ? "the run failed its own checks" : "the run did not complete"));
        return;
    }
    // The expected image has a value for every trace region: a run without one cannot be
    // compared, and is not taken for a run that agrees.
    const std::string missing = missing_trace_region(run.layout);
    if (!missing.empty()) {
        fail(tag.c_str(), what + "the run is not fully traced: its layout has no " + missing);
        return;
    }
    ++g_host_counts.completed;
    fixtures::ExpStageDistance dist;
    std::string where;
    if (fixtures::first_image_difference(expected_image(run, ref), run, {}, {}, where, &dist)) {
        fail(tag.c_str(), what + where);
        return;
    }
    ++g_host_comparisons;
    g_silu_max_ulp_vs_host = std::max(g_silu_max_ulp_vs_host, dist.silu_max_ulp);
    g_sig_max_ulp_vs_host = std::max(g_sig_max_ulp_vs_host, dist.sig_ulp);
    g_sig_rounded_apart += dist.sig_rounds_apart ? 1u : 0u;
}

// Both selections hold `top_k` routes, and the same ones: a selection of another size is not
// the same as anything.
bool same_routes(const RouteSelection &a, const RouteSelection &b, uint32_t top_k) {
    if (top_k > kMaxRoutedExperts || a.top_k != top_k || b.top_k != top_k) return false;
    bool same = f32_bits(a.score_sum) == f32_bits(b.score_sum);
    for (uint32_t t = 0; t < top_k; ++t) {
        same = same && a.expert_ids[t] == b.expert_ids[t] && f32_bits(a.weights[t]) == f32_bits(b.weights[t]) &&
               f32_bits(a.scores[t]) == f32_bits(b.scores[t]);
    }
    return same;
}

// What the plan resolved every route of a run to, against what the case asked for: slots of
// `layout`, bound as `mode`, and these F11 variants handed on to the dispatcher (BF16 slots
// ignore them). See ResolvedRouted for what this does not show.
void expect_resolved(const std::string &tag, const SublayerRun &run, WeightLayout layout, ExceptionBindingMode mode,
                     const F11GemvVariant &gate_up, const F11GemvVariant &down) {
    const ResolvedRouted &r = run.resolved;
    if (!run.ok || !r.recorded || r.top_k != run.routes.top_k) {
        fail(tag.c_str(), "the run has no routed plan to check");
        return;
    }
    CHECK(same_variant(r.gate_up_variant, gate_up) && same_variant(r.down_variant, down), tag.c_str(),
          "the plan hands the dispatcher " + f11_gemv_variant_name(r.gate_up_variant) + " / " +
              f11_gemv_variant_name(r.down_variant) + ", the case asked for " + f11_gemv_variant_name(gate_up) + " / " +
              f11_gemv_variant_name(down));
    for (uint32_t t = 0; t < r.top_k; ++t) {
        const ResolvedRouted::Rank &k = r.rank[t];
        CHECK(k.expert_id == run.routes.expert_ids[t], tag.c_str(),
              "rank " + std::to_string(t) + " resolved to the slot of expert " + std::to_string(k.expert_id));
        CHECK(k.gate_up_layout == layout && k.down_layout == layout && k.gate_up_mode == mode && k.down_mode == mode,
              tag.c_str(),
              "rank " + std::to_string(t) + " resolved to " + weight_layout_name(k.gate_up_layout) + " (" +
                  exception_binding_mode_name(k.gate_up_mode) + ") / " + weight_layout_name(k.down_layout) + " (" +
                  exception_binding_mode_name(k.down_mode) + "), the case asked for " + weight_layout_name(layout) + " (" +
                  exception_binding_mode_name(mode) + ")");
    }
}

// Two runs of one request that differ in what they trace: the same routes selected and used,
// resolved to the same slots, in as many dispatches.
void expect_same_routing(const std::string &tag, const std::string &what, const SublayerRun &a, const SublayerRun &b,
                         uint32_t top_k) {
    if (!a.ok || !b.ok) {
        fail(tag.c_str(), what + ": a run did not complete or failed its own checks");
        return;
    }
    CHECK(same_routes(a.selected, b.selected, top_k) && same_routes(a.routes, b.routes, top_k), tag.c_str(),
          what + ": routes " + ids_text(b.routes.expert_ids, top_k) + ", against " + ids_text(a.routes.expert_ids, top_k));
    CHECK(same_resolved(a.resolved, b.resolved), tag.c_str(), what + ": the routes resolved to other slots or kernels");
    CHECK(a.sublayer_dispatches == b.sublayer_dispatches && a.router_timing.dispatches == b.router_timing.dispatches,
          tag.c_str(), what + ": another number of dispatches");
}

// How a device's FP32 sigmoid of one gate stands against the host's.
enum class SigmoidVerdict {
    kWithinBound,  // the host's class of value, at most kExpMaxUlp from it
    kFlushed,      // +0.0 where the host's sigmoid is an FP32 subnormal
    kWrong,
};

// A device's exp is a few ULP from the host's (kExpMaxUlp). So where the host's sigmoid is a
// normal number the device's is one too, within the bound, and where the host's is exactly zero
// (exp overflowed) so is the device's. Only where the host's sigmoid is an FP32 subnormal, for
// the BF16 gates -87.5, -88 and -88.5, may a device give +0.0 in its place: Metal flushes
// subnormals to zero. A device that keeps them is held to the bound there as well. A sigmoid is
// never negative, above 1 or nonfinite. `ulp` is the distance when the verdict is kWithinBound.
SigmoidVerdict judge_sigmoid(float device, float host, uint32_t &ulp) {
    const uint32_t exponent = 0x7f800000u;
    const uint32_t d = f32_bits(device), h = f32_bits(host);
    ulp = 0;
    if ((d >> 31) != 0u || (d & exponent) == exponent || device > 1.0f) return SigmoidVerdict::kWrong;
    const bool host_normal = (h & exponent) != 0u;
    if (!host_normal && h != 0u && d == 0u) return SigmoidVerdict::kFlushed;
    if (host_normal && (d & exponent) == 0u) return SigmoidVerdict::kWrong;
    if (h == 0u && d != 0u) return SigmoidVerdict::kWrong;
    const uint32_t distance = ulp_diff_f32(device, host);
    if (distance > kExpMaxUlp) return SigmoidVerdict::kWrong;
    ulp = distance;
    return SigmoidVerdict::kWithinBound;
}

std::string sigmoid_text(uint16_t gate, float device, float host) {
    char buf[96];
    snprintf(buf, sizeof buf, "gate 0x%04x: device sigmoid 0x%08x, host 0x%08x", gate, f32_bits(device), f32_bits(host));
    return buf;
}

// FP32 steps from `sig` to the nearest value that may round to another BF16 word than it does:
// the tie between two words, which the low sixteen bits reach at 0x8000. A device's sigmoid
// fewer steps than this from the host's rounds to the host's word.
uint32_t steps_to_bf16_boundary(float sig) {
    const uint32_t low = f32_bits(sig) & 0xffffu;
    return low < 0x8000u ? 0x8000u - low : low - 0x8000u;
}

// One sublayer whose gate s is exactly `gate`, where the combine kernel on its own gave a
// sigmoid that rounds to another BF16 word than the host's (`expect_apart`), by flushing a
// subnormal to zero (`expect_flushed`) or by a few ULP of exp at a rounding boundary. The gated
// vector and the output follow the device's word: the reference anchored at the run's own
// sigmoid matches the run, and the unanchored one differs from it, at the gated vector, exactly
// when the sigmoid rounds apart.
void expect_boundary_gate_sublayer(const Dispatcher &disp,
                                   const std::string &tag,
                                   const MoeSublayerShape &shape,
                                   const std::vector<uint16_t> &router,
                                   fixtures::SharedExpertWeights shared,
                                   const std::vector<fixtures::RoutedExpertWeights> &experts,
                                   const std::vector<ReadyExpertSlot> &slots,
                                   const std::vector<uint16_t> &x,
                                   uint16_t gate,
                                   bool expect_apart,
                                   bool expect_flushed) {
    shared.gate_row = fixtures::exact_gate_row(shape.routed.hidden, gate);
    DeviceLayer layer;
    ComputeError err;
    if (!load_layer(disp, shape, router, shared, layer, err)) {
        fail(tag.c_str(), err.format());
        return;
    }
    RunSpec spec;
    spec.slots = &slots;
    spec.trace_flags = kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated;
    const SublayerRun run = run_sublayer(disp, tag + "_bf16", shape, layer, spec, x);
    if (!run.ok) return;  // run_sublayer has said why
    const float dev_sig = fixtures::traced_sig_f32(run);
    fixtures::SublayerReference anchored, unanchored;
    if (!fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, anchored, &dev_sig) ||
        !fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, unanchored) ||
        anchored.gate_bf16 != gate) {
        fail(tag.c_str(), "the reference failed, or the fixture's gate row does not give the gate");
        return;
    }
    uint32_t ulp = 0;
    const SigmoidVerdict verdict = judge_sigmoid(dev_sig, anchored.sig_f32, ulp);
    CHECK(verdict == (expect_flushed ? SigmoidVerdict::kFlushed : SigmoidVerdict::kWithinBound), tag.c_str(),
          sigmoid_text(gate, dev_sig, anchored.sig_f32) +
              (expect_flushed ? ", which the combine kernel on its own flushed to zero"
                              : ", which the combine kernel on its own kept within the exp bound"));
    const bool apart = f32_to_bf16_rne(dev_sig) != f32_to_bf16_rne(anchored.sig_f32);
    CHECK(apart == expect_apart, tag.c_str(),
          "the sublayer's sigmoid of this gate does not round as the combine kernel's did on its own");
    const uint32_t apart_before = g_sig_rounded_apart;
    expect_host(tag, run, anchored);
    CHECK(g_sig_rounded_apart - apart_before == (apart ? 1u : 0u), tag.c_str(),
          "the comparison did not report how the sigmoid rounds");
    fixtures::ExpStageDistance dist;
    std::string where;
    const bool differs = fixtures::first_image_difference(expected_image(run, unanchored), run, {}, {}, where, &dist);
    CHECK(differs == apart && (!differs || where.rfind("gated_bf16", 0) == 0), tag.c_str(),
          "against the unanchored reference: " + (differs ? where : std::string("no difference")));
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

// One fixture of sixteen experts on the device in the arrangements the cases use.
struct ExpertSet {
    std::vector<uint32_t> loaded;
    std::vector<fixtures::RoutedExpertWeights> weights;
    fixtures::PackedRoutedExperts packed;
    DeviceExperts bf16, f11_global, f11_bounded;
};

bool build_expert_set(const Dispatcher &disp, const MoeSublayerShape &shape, uint64_t seed, ExpertSet &out, ComputeError &err) {
    out.loaded = {0, 3, 17, 31, 42, 64, 77, 99, 128, 129, 150, 200, 201, 230, 254, 255};
    out.weights = fixtures::make_routed_experts(shape.routed.hidden, shape.routed.inter, out.loaded, seed, 0.03);
    if (!fixtures::pack_routed_experts(out.weights, shape.routed.hidden, shape.routed.inter, 1003ull, out.packed)) {
        err.field = "fixture";
        err.message = "encode_k failed";
        return false;
    }
    F11Placement bounded;
    bounded.mode = ExceptionBindingMode::kBoundedWindow;
    bounded.gap_bytes = 4096;
    return load_bf16(disp, out.weights, identity_order(out.loaded.size()), out.bf16, err) &&
           load_f11(disp, out.packed, shape.routed, shuffled_order(out.loaded.size(), seed + 1), F11Placement{},
                    out.f11_global, err) &&
           load_f11(disp, out.packed, shape.routed, shuffled_order(out.loaded.size(), seed + 2), bounded, out.f11_bounded,
                    err);
}

struct F11Config {
    const char *name;
    const DeviceExperts *experts;
    F11GemvVariant gate_up;
    F11GemvVariant down;
    ExceptionBindingMode mode;  // how `experts` binds its exceptions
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
    header.kind = "moe_sublayer_gate";
    header.run_id = make_run_id();
    header.started_utc = utc_now_iso();
    header.seed = seed;
#ifdef STBL_REPO_REVISION
    header.repo_revision = STBL_REPO_REVISION;
#else
    header.repo_revision = "unknown";
#endif
    const std::string report_name = "phase2-metal-sublayer.json";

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
    const uint32_t kTraceAll = kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated;

    // 1. The combine kernel against the host reference: the hand-computed cases, dense vectors
    // under every set of outputs, and the sigmoid of every finite BF16 gate.
    uint32_t sigmoid_max_ulp = 0;  // over sigmoid_measured gates
    uint32_t sigmoid_gates = 0;
    // Of the gates: those whose FP32 sigmoid was compared with the host's by distance, and those
    // where the host's sigmoid is an FP32 subnormal and the device gave +0.0 (judge_sigmoid).
    uint32_t sigmoid_measured = 0;
    uint32_t sigmoid_flushed = 0;
    uint32_t sigmoid_bf16_diffs = 0;
    // The first gate whose sigmoid this device rounds to another BF16 word than the host, and
    // the first of each cause: a normal sigmoid a few ULP across a rounding boundary, and a
    // subnormal one flushed to zero. A device may have either, both or none.
    const uint32_t kNoGate = 0x10000u;
    uint32_t rounds_apart_gate = kNoGate;
    uint32_t normal_rounds_apart_gate = kNoGate;
    uint32_t flushed_rounds_apart_gate = kNoGate;
    {
        const int before = g_failures;
        // Standalone combines that ran: one submission each, not counted in g_submissions.
        size_t combine_runs = 0;
        std::vector<fixtures::CombineHandCase> hand_cases = fixtures::combine_hand_cases();
        // The product is rounded before the add. B(sigmoid(1)) = 0.73046875 times 1.0234375 is
        // 0.74758911, which rounds to 0x3f3f = 0.74609375, and the routed -0.74609375 cancels it
        // exactly. Adding the product before its rounding would leave 0.00149536.
        const fixtures::CombineHandCase cancels{"product_rounding_cancels", 0x3f80u, 0x3f83u, 0xbf3fu,
                                                0x3f3bu,                    0x3f3fu, 0x0000u};
        if (std::none_of(hand_cases.begin(), hand_cases.end(), [&](const fixtures::CombineHandCase &c) {
                return c.gate == cancels.gate && c.shared == cancels.shared && c.routed == cancels.routed;
            })) {
            hand_cases.push_back(cancels);
        }
        for (const auto &c : hand_cases) {
            DeviceBuffer in, o16, g16, s32;
            if (!disp.alloc_shared(16, in, err) || !disp.alloc_shared(2, o16, err) || !disp.alloc_shared(2, g16, err) ||
                !disp.alloc_shared(4, s32, err)) {
                fail(c.label, err.format());
                continue;
            }
            const uint16_t words[3] = {c.gate, c.shared, c.routed};
            memcpy(in.contents(), words, 6);
            memset(o16.contents(), kCanary, 2);
            memset(g16.contents(), kCanary, 2);
            memset(s32.contents(), kCanary, 4);
            CombineView v;
            v.dim = 1;
            v.gate_bf16 = in.slice(0, 2);
            v.shared_bf16 = in.slice(2, 2);
            v.routed_bf16 = in.slice(4, 2);
            v.out_bf16 = o16.slice(0, 2);
            v.gated_bf16 = g16.slice(0, 2);
            v.sig_f32 = s32.slice(0, 4);
            v.output_flags = kOutputBf16 | kOutputGated | kOutputAuxF32;
            if (!disp.run_combine(v, {&in, &in, &in, &o16, &g16, &s32}, err)) {
                fail(c.label, err.format());
                continue;
            }
            ++combine_runs;
            uint16_t got_out = 0, got_gated = 0;
            float got_sig = 0.0f;
            memcpy(&got_out, o16.contents(), 2);
            memcpy(&got_gated, g16.contents(), 2);
            memcpy(&got_sig, s32.contents(), 4);
            char msg[160];
            snprintf(msg, sizeof msg, "sig 0x%04x gated 0x%04x out 0x%04x, want 0x%04x 0x%04x 0x%04x",
                     f32_to_bf16_rne(got_sig), got_gated, got_out, c.want_sig_bf16, c.want_gated, c.want_out);
            CHECK(f32_to_bf16_rne(got_sig) == c.want_sig_bf16 && got_gated == c.want_gated && got_out == c.want_out,
                  c.label, msg);
            // The sigmoid before its rounding, on its own: a rounded word hides most of it.
            float host_sig = 0.0f;
            moe_combine_ref(c.gate, &c.shared, nullptr, 1, nullptr, nullptr, &host_sig);
            uint32_t ulp = 0;
            CHECK(judge_sigmoid(got_sig, host_sig, ulp) == SigmoidVerdict::kWithinBound, c.label,
                  sigmoid_text(c.gate, got_sig, host_sig));
        }

        const int32_t dim = 2048;
        const uint16_t gates[] = {0x0000u, 0x3f80u, 0xbf80u, 0x4040u, 0xc0a0u, 0x3e00u, 0x42c8u, 0xc2c8u};
        // Every set of outputs the view takes: the output, the gated vector or both, each with
        // and without the sigmoid.
        const uint32_t flag_sets[] = {kOutputBf16 | kOutputGated | kOutputAuxF32, kOutputBf16,
                                      kOutputGated,                               kOutputGated | kOutputAuxF32,
                                      kOutputBf16 | kOutputGated,                 kOutputBf16 | kOutputAuxF32};
        for (uint16_t gate : gates) {
            const std::string tag = "combine_dense_gate_" + std::to_string(gate);
            const auto shared = make_dense_bf16_vec(static_cast<size_t>(dim), seed + 100ull + gate, 4.0f);
            const auto routed = make_dense_bf16_vec(static_cast<size_t>(dim), seed + 200ull + gate, 4.0f);
            std::vector<uint16_t> ref_out(dim), ref_gated(dim);
            float ref_sig = 0.0f;
            moe_combine_ref(gate, shared.data(), routed.data(), dim, ref_out.data(), ref_gated.data(), &ref_sig);
            // Gate, shared and routed in one buffer at offsets of their own; outputs with gaps.
            DeviceBuffer in, o16, g16, s32;
            const uint64_t vec = static_cast<uint64_t>(dim) * 2ull;
            if (!disp.alloc_shared(64 + 2 * vec, in, err) || !disp.alloc_shared(vec + 2 * kGuardBytes, o16, err) ||
                !disp.alloc_shared(vec + 2 * kGuardBytes, g16, err) || !disp.alloc_shared(64, s32, err)) {
                fail(tag.c_str(), err.format());
                continue;
            }
            memset(in.contents(), kCanary, 64);
            memcpy(bytes_of(in) + 6, &gate, 2);
            memcpy(bytes_of(in) + 64, shared.data(), vec);
            memcpy(bytes_of(in) + 64 + vec, routed.data(), vec);
            const std::vector<uint8_t> in_before(bytes_of(in), bytes_of(in) + 64 + 2 * vec);
            CombineView v;
            v.dim = dim;
            v.gate_bf16 = in.slice(6, 2);
            v.shared_bf16 = in.slice(64, vec);
            v.routed_bf16 = in.slice(64 + vec, vec);
            v.out_bf16 = o16.slice(kGuardBytes, vec);
            v.gated_bf16 = g16.slice(kGuardBytes, vec);
            v.sig_f32 = s32.slice(32, 4);
            const CombineBuffers bufs{&in, &in, &in, &o16, &g16, &s32};
            for (uint32_t flags : flag_sets) {
                memset(o16.contents(), kCanary, vec + 2 * kGuardBytes);
                memset(g16.contents(), kCanary, vec + 2 * kGuardBytes);
                memset(s32.contents(), kCanary, 64);
                v.output_flags = flags;
                if (!disp.run_combine(v, bufs, err)) {
                    fail(tag.c_str(), "outputs " + std::to_string(flags) + ": " + err.format());
                    continue;
                }
                ++combine_runs;
                const bool has_out = (flags & kOutputBf16) != 0, has_gated = (flags & kOutputGated) != 0,
                           has_sig = (flags & kOutputAuxF32) != 0;
                float got_sig = 0.0f;
                memcpy(&got_sig, bytes_of(s32) + 32, 4);
                if (has_sig) {
                    uint32_t ulp = 0;
                    CHECK(judge_sigmoid(got_sig, ref_sig, ulp) == SigmoidVerdict::kWithinBound, tag.c_str(),
                          sigmoid_text(gate, got_sig, ref_sig));
                    CHECK(f32_to_bf16_rne(got_sig) == f32_to_bf16_rne(ref_sig), tag.c_str(),
                          "the rounded sigmoid differs from the host's");
                    CHECK(all_canary(bytes_of(s32), 32) && all_canary(bytes_of(s32) + 36, 28), tag.c_str(),
                          "more than one sigmoid value was written");
                } else {
                    CHECK(all_canary(bytes_of(s32), 64), tag.c_str(), "the sigmoid was written without its flag");
                }
                CHECK(has_out ? memcmp(bytes_of(o16) + kGuardBytes, ref_out.data(), vec) == 0
                              : all_canary(bytes_of(o16) + kGuardBytes, vec),
                      tag.c_str(), has_out ? "output differs from host" : "output was written without its flag");
                CHECK(has_gated ? memcmp(bytes_of(g16) + kGuardBytes, ref_gated.data(), vec) == 0
                                : all_canary(bytes_of(g16) + kGuardBytes, vec),
                      tag.c_str(), has_gated ? "gated differs from host" : "gated was written without its flag");
                CHECK(all_canary(bytes_of(o16), kGuardBytes) && all_canary(bytes_of(o16) + kGuardBytes + vec, kGuardBytes) &&
                          all_canary(bytes_of(g16), kGuardBytes) &&
                          all_canary(bytes_of(g16) + kGuardBytes + vec, kGuardBytes),
                      tag.c_str(), "a combine wrote outside its output slices");
            }
            CHECK(memcmp(in.contents(), in_before.data(), in_before.size()) == 0, tag.c_str(), "inputs were modified");
        }
        CHECK(combine_runs == hand_cases.size() + (sizeof gates / sizeof gates[0]) * (sizeof flag_sets / sizeof flag_sets[0]),
              "combine_standalone", "only " + std::to_string(combine_runs) + " of the standalone combines ran");

        // Every finite BF16 gate, 256 dispatches to a submission. The four shared values show
        // that every thread of a dispatch uses the same rounded sigmoid.
        do {
            const uint16_t shared4[4] = {0x3f80u, 0xbfc0u, 0x3f83u, 0x0000u};
            DeviceBuffer gates_buf, shared_buf, gated_buf, sig_buf;
            if (!disp.alloc_shared(65536ull * 2, gates_buf, err) || !disp.alloc_shared(8, shared_buf, err) ||
                !disp.alloc_shared(65536ull * 8, gated_buf, err) || !disp.alloc_shared(65536ull * 4, sig_buf, err)) {
                fail("combine_all_gates", err.format());
                break;
            }
            auto *gate_words = static_cast<uint16_t *>(gates_buf.contents());
            for (uint32_t b = 0; b < 65536u; ++b) gate_words[b] = static_cast<uint16_t>(b);
            memcpy(shared_buf.contents(), shared4, 8);
            memset(gated_buf.contents(), kCanary, 65536ull * 8);
            memset(sig_buf.contents(), kCanary, 65536ull * 4);
            bool ran = true;
            uint32_t dispatched = 0;
            for (uint32_t first = 0; first < 65536u && ran; first += 256u) {
                CommandBatch batch;
                GemvTiming timing;
                ran = disp.begin_batch(batch, err);
                uint32_t encoded = 0;
                for (uint32_t b = first; b < first + 256u && ran; ++b) {
                    if (!bf16_is_finite(static_cast<uint16_t>(b))) continue;
                    CombineView v;
                    v.dim = 4;
                    v.gate_bf16 = gates_buf.slice(b * 2ull, 2);
                    v.shared_bf16 = shared_buf.slice(0, 8);
                    v.gated_bf16 = gated_buf.slice(b * 8ull, 8);
                    v.sig_f32 = sig_buf.slice(b * 4ull, 4);
                    v.output_flags = kOutputGated | kOutputAuxF32;
                    ran = disp.encode_combine(batch, v, {&gates_buf, &shared_buf, nullptr, nullptr, &gated_buf, &sig_buf}, err);
                    ++encoded;
                }
                if (ran && encoded != 0) {
                    ran = disp.commit(batch, err) && disp.wait(batch, timing, err);
                    if (ran) {
                        ++g_submissions;
                        dispatched += timing.dispatches;
                    }
                }
            }
            if (!ran) {
                fail("combine_all_gates", err.format());
                break;
            }
            uint32_t gated_diffs = 0, unwritten = 0;
            std::string first_wrong_sig, first_wrong_gated;
            const auto *sig_dev = static_cast<const float *>(sig_buf.contents());
            const auto *gated_dev = static_cast<const uint16_t *>(gated_buf.contents());
            for (uint32_t b = 0; b < 65536u; ++b) {
                const uint16_t s = static_cast<uint16_t>(b);
                if (!bf16_is_finite(s)) {
                    // Not dispatched: its slices of both outputs are as they were.
                    const bool untouched =
                        all_canary(bytes_of(gated_buf) + b * 8ull, 8) && all_canary(bytes_of(sig_buf) + b * 4ull, 4);
                    unwritten += untouched ? 0u : 1u;
                    continue;
                }
                ++sigmoid_gates;
                float ref_sig = 0.0f;
                moe_combine_ref(s, shared4, nullptr, 4, nullptr, nullptr, &ref_sig);
                const float dev = sig_dev[b];
                uint32_t ulp = 0;
                const SigmoidVerdict verdict = judge_sigmoid(dev, ref_sig, ulp);
                switch (verdict) {
                    case SigmoidVerdict::kWithinBound:
                        ++sigmoid_measured;
                        sigmoid_max_ulp = std::max(sigmoid_max_ulp, ulp);
                        break;
                    case SigmoidVerdict::kFlushed:
                        ++sigmoid_flushed;
                        break;
                    case SigmoidVerdict::kWrong:
                        if (first_wrong_sig.empty()) first_wrong_sig = sigmoid_text(s, dev, ref_sig);
                        break;
                }
                if (f32_to_bf16_rne(dev) != f32_to_bf16_rne(ref_sig)) {
                    ++sigmoid_bf16_diffs;
                    if (rounds_apart_gate == kNoGate) rounds_apart_gate = b;
                    uint32_t &example =
                        verdict == SigmoidVerdict::kFlushed ? flushed_rounds_apart_gate : normal_rounds_apart_gate;
                    if (verdict != SigmoidVerdict::kWrong && example == kNoGate) example = b;
                }
                // Whatever the device's sigmoid is, the gated vector follows from its rounded
                // word: also where that word is not the host's.
                const float sig16 = bf16_to_f32(f32_to_bf16_rne(dev));
                uint16_t want_gated[4];
                for (int d = 0; d < 4; ++d) want_gated[d] = f32_to_bf16_rne(sig16 * bf16_to_f32(shared4[d]));
                if (memcmp(gated_dev + b * 4ull, want_gated, 8) != 0) {
                    ++gated_diffs;
                    if (first_wrong_gated.empty()) {
                        char buf[160];
                        const uint16_t *got = gated_dev + b * 4ull;
                        snprintf(buf, sizeof buf,
                                 "gate 0x%04x with sigmoid 0x%08x: gated 0x%04x 0x%04x 0x%04x 0x%04x, want 0x%04x 0x%04x "
                                 "0x%04x 0x%04x",
                                 s, f32_bits(dev), got[0], got[1], got[2], got[3], want_gated[0], want_gated[1],
                                 want_gated[2], want_gated[3]);
                        first_wrong_gated = buf;
                    }
                }
            }
            CHECK(unwritten == 0, "combine_all_gates", "an output slice of a gate that was not dispatched was written");
            CHECK(sigmoid_gates == 65280u && dispatched == 65280u, "combine_all_gates",
                  std::to_string(dispatched) + " dispatches ran and " + std::to_string(sigmoid_gates) +
                      " gates were compared, not the 65,280 finite ones");
            const uint32_t wrong = sigmoid_gates - sigmoid_measured - sigmoid_flushed;
            CHECK(wrong == 0, "combine_sigmoid_ulp",
                  std::to_string(wrong) + " sigmoids before rounding are neither within " + std::to_string(kExpMaxUlp) +
                      " ULP of the host's nor a flushed subnormal; first " + first_wrong_sig);
            CHECK(gated_diffs == 0, "combine_all_gates_gated",
                  std::to_string(gated_diffs) + " gates give another gated vector than their own rounded sigmoid does; first " +
                      first_wrong_gated);
        } while (false);

        // A view the validator refuses reaches no kernel and leaves every buffer it names as it
        // was.
        do {
            DeviceBuffer in, o16, other;
            if (!disp.alloc_shared(8192, in, err) || !disp.alloc_shared(4096, o16, err) || !disp.alloc_shared(4096, other, err)) {
                fail("combine_reject", err.format());
                break;
            }
            const auto in_words = make_dense_bf16_vec(4096, seed + 300ull, 4.0f);
            memcpy(in.contents(), in_words.data(), 8192);
            memset(o16.contents(), kCanary, 4096);
            memset(other.contents(), kCanary, 4096);
            const auto untouched = [&] {
                return memcmp(in.contents(), in_words.data(), 8192) == 0 && all_canary(bytes_of(o16), 4096) &&
                       all_canary(bytes_of(other), 4096);
            };
            CombineView v;
            v.dim = 1024;
            v.gate_bf16 = in.slice(0, 2);
            v.shared_bf16 = in.slice(64, 2048);
            v.routed_bf16 = in.slice(4096, 2048);
            v.out_bf16 = in.slice(4096 + 1024, 2048);  // over the routed input
            ComputeError rej;
            CHECK(!disp.run_combine(v, {&in, &in, &in, &in, nullptr, nullptr}, rej) && rej.field == "overlap",
                  "combine_reject", "an output over an input was dispatched");
            CHECK(untouched(), "combine_reject", "a refused combine wrote one of its buffers");
            v.out_bf16 = o16.slice(0, 2048);
            CHECK(!disp.run_combine(v, {&in, &in, &in, &other, nullptr, nullptr}, rej) && rej.field == "out_bf16",
                  "combine_reject_buffer", "a buffer other than the slice's was accepted");
            CHECK(untouched(), "combine_reject_buffer", "a refused combine wrote one of its buffers");
        } while (false);
        reports.push_back({"combine_kernel_vs_host", g_failures == before});
    }

    // The fixture of the small cases: a 512-wide layer with sixteen loaded experts.
    MoeSublayerShape small;
    small.routed.hidden = 512;
    small.routed.inter = 512;
    small.shared_inter = 512;
    ExpertSet set;
    // False once any part of the small fixture failed to build: the cases on it do not run.
    bool small_ready = build_expert_set(disp, small, seed + 4000ull, set, err);
    if (!small_ready) fail("small_fixture", err.format());
    const auto scenarios = fixtures::sublayer_scenarios(set.loaded, 5, seed + 4100ull);
    const auto x_small = fixtures::make_sublayer_input(small.routed.hidden, seed + 4200ull);
    const auto x_small_2 = fixtures::make_sublayer_input(small.routed.hidden, seed + 4300ull);
    const F11Config configs[] = {
        {"global_control", &set.f11_global, kF11ControlVariant, kF11ControlVariant, ExceptionBindingMode::kGlobalList},
        {"bounded_dec4w_s0_dec4b_s0", &set.f11_bounded, {F11DecodeKind::kDec4Words, 0u}, {F11DecodeKind::kDec4Bytes, 0u},
         ExceptionBindingMode::kBoundedWindow},
        {"bounded_scalar_s0_dec4w_s128", &set.f11_bounded, {F11DecodeKind::kScalar, 0u}, {F11DecodeKind::kDec4Words, 128u},
         ExceptionBindingMode::kBoundedWindow},
    };
    // The layer of each scenario, built once.
    std::vector<std::vector<uint16_t>> routers;
    std::vector<fixtures::SharedExpertWeights> shareds;
    std::vector<std::unique_ptr<DeviceLayer>> layers;
    for (const auto &sc : scenarios) {
        routers.push_back(fixtures::make_router(small.routed.hidden, small.routed.num_experts, sc.rows,
                                                fixtures::kUnloadedBoost, seed + 4400ull));
        shareds.push_back(fixtures::make_shared_expert(small.routed.hidden, small.shared_inter, sc.gate_boost, seed + 4500ull));
        layers.push_back(std::make_unique<DeviceLayer>());
        // A layer that failed to load stays empty, and run_sublayer refuses it.
        if (!load_layer(disp, small, routers.back(), shareds.back(), *layers.back(), err)) {
            fail(sc.name, err.format());
            small_ready = false;
        }
    }
    const size_t kMissing = scenarios.size() - 1;  // the scenario whose best expert is not loaded
    std::vector<SublayerRun> bf16_runs(scenarios.size());

    // 1b. A sublayer on a gate of each kind the sweep above tells apart. The normal kind: the
    // first gate whose sigmoid this device rounds to another word than the host by a few ULP of
    // exp, or, on a device that has none, the first gate that sits at a rounding boundary on the
    // host, where both references then match the run. The flushed kind, when the device has
    // one: a subnormal sigmoid it gives as zero. Neither stands in for the other.
    {
        const int before = g_failures;
        const fixtures::BoundaryGate near = fixtures::find_boundary_gate(kExpMaxUlp);
        CHECK(near.found, "sigmoid_normal_gate", "no gate has a sigmoid within the exp bound of a rounding boundary");
        const bool normal_apart = normal_rounds_apart_gate != kNoGate;
        const uint32_t normal_gate = normal_apart ? normal_rounds_apart_gate : (near.found ? near.gate : kNoGate);
        if (small_ready && normal_gate != kNoGate) {
            expect_boundary_gate_sublayer(disp, "sigmoid_normal_gate", small, routers[0], shareds[0], set.weights,
                                          set.bf16.slots, x_small, static_cast<uint16_t>(normal_gate), normal_apart, false);
        }
        if (small_ready && flushed_rounds_apart_gate != kNoGate) {
            expect_boundary_gate_sublayer(disp, "sigmoid_flushed_gate", small, routers[0], shareds[0], set.weights,
                                          set.bf16.slots, x_small, static_cast<uint16_t>(flushed_rounds_apart_gate), true,
                                          true);
        }
        reports.push_back({"sublayer_sigmoid_normal_and_flushed_gates", g_failures == before});
    }

    // 2. Routes recomputed from the device's logits, for every scenario: the routes against
    // the host's, the BF16 path against the host reference at every stage, and every F11
    // configuration against the BF16 path, with and without trace.
    {
        const int before = g_failures;
        for (size_t si = 0; small_ready && si < kMissing; ++si) {
            const std::string tag = std::string("recomputed_") + scenarios[si].name;
            RunSpec spec;
            spec.slots = &set.bf16.slots;
            spec.trace_flags = kTraceAll;
            bf16_runs[si] = run_sublayer(disp, tag + "_bf16", small, *layers[si], spec, x_small);
            const SublayerRun &bf16 = bf16_runs[si];
            if (!bf16.ok) continue;
            expect_resolved(tag + "_bf16", bf16, WeightLayout::kBf16RowMajor, ExceptionBindingMode::kNone,
                            kF11ControlVariant, kF11ControlVariant);
            CHECK(same_routes(bf16.routes, bf16.selected, 8), tag.c_str(), "the routes used are not the ones selected");
            // What two of the scenarios fix without any route selection: sixteen equal rows give
            // the eight lowest IDs an eighth each, in whatever rank order, and of two equal rows
            // at the cut the lower ID is routed, last.
            const std::string scenario = scenarios[si].name;
            if (scenario == "all_tied") {
                std::vector<uint32_t> ids(bf16.selected.expert_ids, bf16.selected.expert_ids + 8);
                std::sort(ids.begin(), ids.end());
                bool lowest_eight = true;
                for (uint32_t t = 0; t < 8; ++t) {
                    lowest_eight = lowest_eight && ids[t] == set.loaded[t] &&
                                   f32_bits(bf16.selected.weights[t]) == f32_bits(0.125f);
                }
                CHECK(lowest_eight, tag.c_str(),
                      "sixteen equal rows did not route the eight lowest IDs with weight 1/8: " +
                          ids_text(bf16.selected.expert_ids, 8));
            } else if (scenario == "tie_at_cut") {
                const uint32_t *ids = bf16.selected.expert_ids;
                CHECK(ids[7] == set.loaded[2] && std::find(ids, ids + 8, set.loaded[6]) == ids + 8, tag.c_str(),
                      "of the two equal rows at the cut the lower ID is not the eighth route: " + ids_text(ids, 8));
            }
            const float dev_sig = fixtures::traced_sig_f32(bf16);
            fixtures::SublayerReference ref;
            const bool ref_ok =
                fixtures::moe_sublayer_ref(small, routers[si], shareds[si], set.weights, x_small.data(), nullptr, ref, &dev_sig);
            CHECK(ref_ok, tag.c_str(), "reference failed");
            if (!ref_ok) continue;
            CHECK(same_routes(bf16.selected, ref.routes, 8), tag.c_str(),
                  "routes from the device's logits are " + ids_text(bf16.selected.expert_ids, 8) + ", the host's " +
                      ids_text(ref.routes.expert_ids, 8));
            expect_host(tag, bf16, ref);
            // The scenario's gate has the fixture's seeded noise in it. Its sigmoid rounds on a
            // device as on the host only when no value within the exp bound of the host's rounds
            // to another word: measured here, not assumed.
            const uint32_t to_boundary = steps_to_bf16_boundary(ref.sig_f32);
            CHECK(to_boundary > kExpMaxUlp, tag.c_str(),
                  "the fixture's gate has a sigmoid " + std::to_string(to_boundary) +
                      " FP32 steps from a BF16 rounding boundary, within the exp bound of " + std::to_string(kExpMaxUlp));
            CHECK(f32_to_bf16_rne(dev_sig) == f32_to_bf16_rne(ref.sig_f32), tag.c_str(),
                  "the rounded sigmoid of the gate differs from the host's");
            CHECK(bf16.sublayer_dispatches == 23, tag.c_str(), "the sublayer is not 23 dispatches");
            spec.trace_flags = kMoeTraceNone;
            const SublayerRun plain = run_sublayer(disp, tag + "_bf16_plain", small, *layers[si], spec, x_small);
            expect_same(tag, "BF16 without trace", bf16, plain, {}, kBf16Stages);
            expect_same_routing(tag, "BF16 without trace", bf16, plain, 8);

            for (const F11Config &cfg : configs) {
                RunSpec f;
                f.slots = &cfg.experts->slots;
                f.gate_up_variant = cfg.gate_up;
                f.down_variant = cfg.down;
                f.trace_flags = kTraceAll;
                const SublayerRun f11 = run_sublayer(disp, tag + "_" + cfg.name, small, *layers[si], f, x_small);
                expect_same(tag, std::string("F11 ") + cfg.name + " against the BF16 path", bf16, f11);
                CHECK(f11.ok && same_routes(f11.selected, bf16.selected, 8) && same_routes(f11.routes, bf16.routes, 8),
                      tag.c_str(), std::string("F11 ") + cfg.name + " chose other routes");
                expect_resolved(tag + "_" + cfg.name, f11, WeightLayout::kF11K, cfg.mode, cfg.gate_up, cfg.down);
                f.trace_flags = kMoeTraceNone;
                const SublayerRun f11_plain = run_sublayer(disp, tag + "_" + cfg.name + "_plain", small, *layers[si], f, x_small);
                expect_same(tag, std::string("F11 ") + cfg.name + " without trace", bf16, f11_plain, {}, kBf16Stages);
                expect_same_routing(tag, std::string("F11 ") + cfg.name + " without trace", f11, f11_plain, 8);
            }
        }
        // Another input changes the routes' weights and every stage after them.
        if (bf16_runs[0].ok) {
            RunSpec spec;
            spec.slots = &set.f11_global.slots;
            spec.trace_flags = kTraceAll;
            const SublayerRun other = run_sublayer(disp, "recomputed_other_input", small, *layers[0], spec, x_small_2);
            std::string where;
            CHECK(other.ok && first_difference(bf16_runs[0], other, {}, {"logits_bf16"}, where) &&
                      first_difference(bf16_runs[0], other, {}, {"out"}, where),
                  "recomputed_other_input", "a different input gave the same logits or the same output");
        }
        reports.push_back({"sublayer_recomputed_routes", g_failures == before});
    }

    // 2b. A gate whose sigmoid the device rounds to another BF16 word than the host: a few ULP
    // of exp at a rounding boundary, or a subnormal sigmoid the device flushes to zero. The
    // gated vector and the output follow the device's word, so the reference anchored at the
    // device's sigmoid matches the run and the unanchored one differs from it at the gated
    // vector. The gate is the first one the sweep above found. On a device that rounds every
    // sigmoid as the host does, it is the first gate near a boundary on the host, and both
    // references match.
    bool boundary_gate_rounds_apart = false;
    uint16_t boundary_gate = 0;
    {
        const int before = g_failures;
        const char *tag = "sigmoid_boundary_gate";
        const fixtures::BoundaryGate near = fixtures::find_boundary_gate(kExpMaxUlp);
        CHECK(near.found, tag, "no gate has a sigmoid within the exp bound of a rounding boundary");
        boundary_gate = rounds_apart_gate != kNoGate ? static_cast<uint16_t>(rounds_apart_gate) : near.gate;
        fixtures::SharedExpertWeights shared = shareds[0];
        shared.gate_row = fixtures::exact_gate_row(small.routed.hidden, boundary_gate);
        DeviceLayer layer;
        CHECK(load_layer(disp, small, routers[0], shared, layer, err), tag, err.format());
        RunSpec spec;
        spec.slots = &set.bf16.slots;
        spec.trace_flags = kTraceAll;
        const SublayerRun bf16 = run_sublayer(disp, std::string(tag) + "_bf16", small, layer, spec, x_small);
        if (bf16.ok) {
            const float dev_sig = fixtures::traced_sig_f32(bf16);
            fixtures::SublayerReference anchored, unanchored;
            const bool ref_ok =
                fixtures::moe_sublayer_ref(small, routers[0], shared, set.weights, x_small.data(), nullptr, anchored, &dev_sig) &&
                fixtures::moe_sublayer_ref(small, routers[0], shared, set.weights, x_small.data(), nullptr, unanchored);
            CHECK(ref_ok && anchored.gate_bf16 == boundary_gate, tag, "the fixture's gate row does not give the gate");
            if (ref_ok) {
                boundary_gate_rounds_apart = f32_to_bf16_rne(dev_sig) != f32_to_bf16_rne(anchored.sig_f32);
                CHECK(boundary_gate_rounds_apart == (rounds_apart_gate != kNoGate), tag,
                      "the sublayer's sigmoid of this gate does not round as the combine kernel's did on its own");
                const uint32_t apart_before = g_sig_rounded_apart;
                expect_host(tag, bf16, anchored);
                CHECK(g_sig_rounded_apart - apart_before == (boundary_gate_rounds_apart ? 1u : 0u), tag,
                      "the comparison did not report how the sigmoid rounds");
                fixtures::ExpStageDistance dist;
                std::string where;
                const bool differs =
                    fixtures::first_image_difference(fixtures::reference_image(bf16, unanchored), bf16, {}, {}, where, &dist);
                CHECK(differs == boundary_gate_rounds_apart && (!differs || where.rfind("gated_bf16", 0) == 0), tag,
                      "against the unanchored reference: " + (differs ? where : std::string("no difference")));
                RunSpec f = spec;
                f.slots = &configs[1].experts->slots;
                f.gate_up_variant = configs[1].gate_up;
                f.down_variant = configs[1].down;
                expect_same(tag, "F11 against the BF16 path", bf16,
                            run_sublayer(disp, std::string(tag) + "_f11", small, layer, f, x_small));
            }
        }
        reports.push_back({"sublayer_sigmoid_boundary_gate", g_failures == before});
    }

    // 3. Routes replayed: given, not chosen. Non-monotonic IDs with the lowest and the highest
    // expert at ranks 7 and 0, and weights that are no one's softmax.
    {
        const int before = g_failures;
        RouteSelection replay;
        replay.top_k = 8;
        const uint32_t ids[8] = {255, 42, 201, 3, 150, 17, 254, 0};
        const float w[8] = {0.31f, 0.22f, 0.15f, 0.11f, 0.08f, 0.06f, 0.04f, 0.03f};
        for (uint32_t t = 0; t < 8; ++t) {
            replay.expert_ids[t] = ids[t];
            replay.weights[t] = w[t];
        }
        for (size_t si : {size_t{1}, size_t{3}}) {
            const std::string tag = std::string("replayed_") + scenarios[si].name;
            RunSpec spec;
            spec.slots = &set.bf16.slots;
            spec.trace_flags = kTraceAll;
            spec.replay = &replay;
            const SublayerRun bf16 = run_sublayer(disp, tag + "_bf16", small, *layers[si], spec, x_small);
            if (!bf16.ok) continue;
            const float dev_sig = fixtures::traced_sig_f32(bf16);
            fixtures::SublayerReference ref;
            const bool ref_ok =
                fixtures::moe_sublayer_ref(small, routers[si], shareds[si], set.weights, x_small.data(), &replay, ref, &dev_sig);
            CHECK(ref_ok, tag.c_str(), "reference failed");
            if (!ref_ok) continue;
            expect_host(tag, bf16, ref);
            // The router ran all the same and would have chosen otherwise.
            CHECK(!same_routes(bf16.selected, replay, 8) && same_routes(bf16.selected, bf16_runs[si].selected, 8),
                  tag.c_str(), "the replayed routes are the router's own");
            std::string where;
            CHECK(bf16_runs[si].ok && first_difference(bf16_runs[si], bf16, {}, {"out"}, where), tag.c_str(),
                  "replayed routes gave the output of the recomputed ones");
            for (const F11Config &cfg : configs) {
                RunSpec f = spec;
                f.slots = &cfg.experts->slots;
                f.gate_up_variant = cfg.gate_up;
                f.down_variant = cfg.down;
                const SublayerRun f11 = run_sublayer(disp, tag + "_" + cfg.name, small, *layers[si], f, x_small);
                expect_same(tag, std::string("F11 ") + cfg.name + " against the BF16 path", bf16, f11);
            }
        }
        reports.push_back({"sublayer_replayed_routes", g_failures == before});
    }

    // 4. The parts on their own, and the shared expert in a submission that does not wait for
    // the routes: three submissions leave the bytes two leave.
    {
        const int before = g_failures;
        const size_t si = 2;  // tie_inside
        const SublayerRun &full = bf16_runs[si];
        fixtures::SublayerReference ref;
        CHECK(fixtures::moe_sublayer_ref(small, routers[si], shareds[si], set.weights, x_small.data(), nullptr, ref),
              "parts", "reference failed");
        const std::vector<std::string> shared_stages = {"shared_gate_up_f32", "shared_gate_up_bf16", "shared_mid_f32",
                                                        "shared_mid_bf16",    "shared_down_f32",     "shared_down_bf16",
                                                        "shared_gate_f32",    "shared_gate_bf16",    "gated_bf16"};
        const std::vector<std::string> routed_stages = {
            "routed_gate_up_f32", "routed_gate_up_bf16", "routed_silu_f32",  "routed_mid_f32",   "routed_mid_bf16",
            "routed_down_f32",    "routed_down_bf16",    "routed_terms_bf16", "routed_sum_f32",  "routed_sum_bf16"};

        RunSpec spec;
        spec.slots = &set.f11_bounded.slots;
        spec.gate_up_variant = {F11DecodeKind::kDec4Words, 0u};
        spec.down_variant = {F11DecodeKind::kDec4Bytes, 0u};
        spec.trace_flags = kTraceAll;

        RunSpec shared_only = spec;
        shared_only.parts = kMoePartShared | kMoePartGated;
        const SublayerRun sh = run_sublayer(disp, "parts_shared_only", small, *layers[si], shared_only, x_small);
        if (sh.ok && full.ok) {
            CHECK(sh.sublayer_dispatches == 5, "parts_shared_only", "shared and gated are not five dispatches");
            expect_same("parts_shared_only", "against the host reference", reference_image(full, ref), sh, {}, shared_stages);
            expect_same("parts_shared_only", "against the full run", full, sh, {}, shared_stages);
            // The gated vector is not the output with a zero routed sum.
            CHECK(memcmp(sh.scratch.data() + sh.layout.gated_bf16, ref.gated_bf16.data(), ref.gated_bf16.size() * 2) == 0,
                  "parts_shared_only", "gated differs from the reference");
            const auto *routed_sum = sh.scratch.data() + sh.layout.routed_sum_bf16;
            CHECK(all_canary(routed_sum, sh.shape.routed.hidden * 2ull) &&
                      all_canary(reinterpret_cast<const uint8_t *>(sh.out.data()), sh.out.size() * 2),
                  "parts_shared_only", "a part that was left out wrote its region or the output");
        }

        RunSpec routed_only = spec;
        routed_only.parts = kMoePartRouted;
        const SublayerRun ro = run_sublayer(disp, "parts_routed_only", small, *layers[si], routed_only, x_small);
        if (ro.ok && full.ok) {
            CHECK(ro.sublayer_dispatches == 18, "parts_routed_only", "the routed half is not 18 dispatches");
            expect_same("parts_routed_only", "against the full run", full, ro, {}, routed_stages);
            CHECK(memcmp(ro.scratch.data() + ro.layout.routed_sum_bf16, ref.routed.routed_bf16.data(),
                         ref.routed.routed_bf16.size() * 2) == 0,
                  "parts_routed_only", "routed sum differs from the reference");
            CHECK(all_canary(ro.scratch.data() + ro.layout.shared_down_bf16, ro.shape.routed.hidden * 2ull) &&
                      all_canary(ro.scratch.data() + ro.layout.gated_bf16, ro.shape.routed.hidden * 2ull),
                  "parts_routed_only", "a part that was left out wrote its region");
        }

        for (uint32_t trace : {kTraceAll, static_cast<uint32_t>(kMoeTraceNone)}) {
            RunSpec two = spec, three = spec;
            two.trace_flags = three.trace_flags = trace;
            three.shared_first = true;
            const SublayerRun a = run_sublayer(disp, "parts_two_submissions", small, *layers[si], two, x_small);
            const SublayerRun b = run_sublayer(disp, "parts_three_submissions", small, *layers[si], three, x_small);
            expect_same("parts_three_submissions", "against two submissions", a, b);
            CHECK(a.ok && b.ok && a.sublayer_dispatches == 23 && b.sublayer_dispatches == 19, "parts_three_submissions",
                  "dispatch counts of the two layouts");
            if (trace == kTraceAll && full.ok) expect_same("parts_two_submissions", "F11 against the BF16 path", full, a);
        }
        reports.push_back({"sublayer_parts_and_submissions", g_failures == before});
    }

    // 5. Where the slots are does not matter: another physical order, a buffer per slot, and
    // BF16 and F11 slots mixed leave every bit unchanged.
    {
        const int before = g_failures;
        const size_t si = 0;
        const SublayerRun &want = bf16_runs[si];
        DeviceExperts reversed, per_slot, mixed;
        std::vector<uint32_t> rev = identity_order(set.loaded.size());
        std::reverse(rev.begin(), rev.end());
        F11Placement each;
        each.buffer_per_slot = true;
        each.gap_bytes = 64;
        CHECK(load_bf16(disp, set.weights, rev, reversed, err) &&
                  load_f11(disp, set.packed, small.routed, shuffled_order(set.loaded.size(), seed + 5000ull), each, per_slot, err),
              "reorder", err.format());
        // Even positions from the BF16 arrangement, odd ones from an F11 one, by expert.
        for (size_t i = 0; i < set.loaded.size(); ++i) {
            const std::vector<ReadyExpertSlot> &from = (i % 2 == 0) ? set.bf16.slots : set.f11_global.slots;
            for (const ReadyExpertSlot &s : from) {
                if (s.expert_id == set.loaded[i]) mixed.slots.push_back(s);
            }
        }
        std::reverse(mixed.slots.begin(), mixed.slots.end());
        CHECK(mixed.slots.size() == set.loaded.size(), "reorder", "mixed arrangement is incomplete");
        const std::pair<const char *, const std::vector<ReadyExpertSlot> *> arrangements[] = {
            {"bf16_reversed", &reversed.slots}, {"f11_buffer_per_slot", &per_slot.slots}, {"bf16_f11_mixed", &mixed.slots}};
        for (const auto &arr : arrangements) {
            RunSpec spec;
            spec.slots = arr.second;
            spec.trace_flags = kTraceAll;
            spec.gate_up_variant = {F11DecodeKind::kDec4Words, 0u};
            const SublayerRun got = run_sublayer(disp, std::string("reorder_") + arr.first, small, *layers[si], spec, x_small);
            if (want.ok) expect_same("reorder", std::string(arr.first) + " against the first arrangement", want, got);
        }
        reports.push_back({"sublayer_physical_reorder", g_failures == before});
    }

    // 6. Two sublayers in flight at once, each on its own scratch, waited for in the other
    // order: each leaves what it leaves alone. A second sublayer on the first one's scratch is
    // refused while the first is in flight.
    {
        const int before = g_failures;
        const char *tag = "two_in_flight";
        const size_t si_a = 0, si_b = 3;
        MoeSublayerLayout lay;
        CHECK(moe_sublayer_layout(small, kTraceAll, lay, err), tag, err.format());
        const uint64_t vec = static_cast<uint64_t>(small.routed.hidden) * 2ull;
        DeviceBuffer xa, xb, scratch, outs;
        // Both scratches in one buffer, side by side: the ledger tells them apart by range.
        CHECK(disp.alloc_shared(vec, xa, err) && disp.alloc_shared(vec, xb, err) &&
                  disp.alloc_shared(2 * lay.total_bytes, scratch, err) && disp.alloc_shared(2 * vec, outs, err),
              tag, err.format());
        memcpy(xa.contents(), x_small.data(), vec);
        memcpy(xb.contents(), x_small_2.data(), vec);
        memset(scratch.contents(), kCanary, 2 * lay.total_bytes);
        memset(outs.contents(), kCanary, 2 * vec);
        const DeviceLayer *layer_of[2] = {layers[si_a].get(), layers[si_b].get()};
        const DeviceBuffer *x_of[2] = {&xa, &xb};
        const std::vector<ReadyExpertSlot> *slots_of[2] = {&set.f11_global.slots, &set.f11_bounded.slots};
        RouterRequest rreq[2];
        MoeSublayerRequest req[2];
        for (int i = 0; i < 2; ++i) {
            rreq[i].shape = small;
            rreq[i].router = &layer_of[i]->router;
            rreq[i].input = x_of[i];
            rreq[i].input_slice = x_of[i]->slice(0, vec);
            rreq[i].scratch = &scratch;
            rreq[i].scratch_slice = scratch.slice(i * lay.total_bytes, lay.total_bytes);
            rreq[i].trace_flags = kTraceAll;
            req[i].shape = small;
            req[i].slots = slots_of[i]->data();
            req[i].slot_count = slots_of[i]->size();
            req[i].shared = &layer_of[i]->shared;
            req[i].input = rreq[i].input;
            req[i].input_slice = rreq[i].input_slice;
            req[i].scratch = &scratch;
            req[i].scratch_slice = rreq[i].scratch_slice;
            req[i].output = &outs;
            req[i].output_slice = outs.slice(i * vec, vec);
            req[i].trace_flags = kTraceAll;
        }
        CommandBatch router_batch[2], batch[2];
        RouterPlan rplan;
        MoeSublayerPlan plan;
        GemvTiming timing;
        bool ok = true;
        for (int i = 0; i < 2 && ok; ++i) {
            ok = disp.begin_batch(router_batch[i], err) && encode_router(disp, router_batch[i], rreq[i], rplan, err) &&
                 disp.commit(router_batch[i], err);
        }
        CHECK(ok && router_batch[0].in_flight() && router_batch[1].in_flight(), tag, "routers: " + err.format());
        for (int i = 1; i >= 0 && ok; --i) ok = disp.wait(router_batch[i], timing, err);
        RouteSelection routes[2];
        for (int i = 0; i < 2 && ok; ++i) {
            const auto *logits = reinterpret_cast<const uint16_t *>(bytes_of(scratch) + i * lay.total_bytes + lay.logits_bf16);
            ok = select_routes(logits, small.routed, routes[i], nullptr, err) && set_routes(req[i], routes[i], err);
        }
        for (int i = 0; i < 2 && ok; ++i) {
            ok = disp.begin_batch(batch[i], err) && encode_moe_sublayer(disp, batch[i], req[i], plan, err) &&
                 disp.commit(batch[i], err);
        }
        CHECK(ok && batch[0].in_flight() && batch[1].in_flight(), tag, "sublayers: " + err.format());
        if (ok) {
            // A third sublayer on the first one's scratch, writing a third output.
            DeviceBuffer out3;
            CHECK(disp.alloc_shared(vec, out3, err), tag, err.format());
            memset(out3.contents(), kCanary, vec);
            MoeSublayerRequest clash = req[0];
            clash.output = &out3;
            clash.output_slice = out3.slice(0, vec);
            CommandBatch clash_batch;
            ComputeError busy;
            CHECK(disp.begin_batch(clash_batch, err) && encode_moe_sublayer(disp, clash_batch, clash, plan, err) &&
                      !disp.commit(clash_batch, busy) && busy.field == "in_flight",
                  tag, "a sublayer was committed onto the scratch of one in flight");
            for (int i = 1; i >= 0 && ok; --i) ok = disp.wait(batch[i], timing, err);
            g_submissions += 4;
            CHECK(ok, tag, err.format());
            // After the first has completed the same batch can be committed.
            CHECK(disp.commit(clash_batch, err) && disp.wait(clash_batch, timing, err), tag, err.format());
            ++g_submissions;
            CHECK(memcmp(out3.contents(), outs.contents(), vec) == 0, tag, "the repeated sublayer gave another output");
        }
        // Each against a run of its own.
        for (int i = 0; i < 2 && ok; ++i) {
            RunSpec spec;
            spec.slots = slots_of[i];
            spec.trace_flags = kTraceAll;
            const SublayerRun solo = run_sublayer(disp, std::string(tag) + "_solo", small, *layer_of[i], spec,
                                                  i == 0 ? x_small : x_small_2);
            SublayerRun both = solo;
            both.scratch.assign(bytes_of(scratch) + i * lay.total_bytes, bytes_of(scratch) + (i + 1) * lay.total_bytes);
            memcpy(both.out.data(), bytes_of(outs) + i * vec, vec);
            expect_same(tag, "sublayer " + std::to_string(i) + " in flight with the other against its own run", solo, both);
        }
        reports.push_back({"sublayer_two_in_flight", g_failures == before});
    }

    // 7. Requests that must be refused before anything is encoded.
    {
        const int before = g_failures;
        const uint64_t vec = static_cast<uint64_t>(small.routed.hidden) * 2ull;
        MoeSublayerLayout lay;
        CHECK(moe_sublayer_layout(small, kMoeTraceNone, lay, err), "reject", err.format());
        DeviceBuffer x_buf, scratch, out_buf, other;
        CHECK(disp.alloc_shared(vec, x_buf, err) && disp.alloc_shared(lay.total_bytes, scratch, err) &&
                  disp.alloc_shared(vec, out_buf, err) && disp.alloc_shared(lay.total_bytes, other, err),
              "reject", err.format());
        memcpy(x_buf.contents(), x_small.data(), vec);
        memset(scratch.contents(), kCanary, lay.total_bytes);
        memset(out_buf.contents(), kCanary, vec);

        // The router chooses an expert that has no ready slot.
        const DeviceLayer &missing_layer = *layers[kMissing];
        RouterRequest rreq;
        rreq.shape = small;
        rreq.router = &missing_layer.router;
        rreq.input = &x_buf;
        rreq.input_slice = x_buf.slice(0, vec);
        rreq.scratch = &scratch;
        rreq.scratch_slice = scratch.slice(0, lay.total_bytes);
        CommandBatch rb;
        RouterPlan rplan;
        GemvTiming timing;
        CHECK(disp.begin_batch(rb, err) && encode_router(disp, rb, rreq, rplan, err) && disp.commit(rb, err) &&
                  disp.wait(rb, timing, err),
              "reject_missing_slot", err.format());
        ++g_submissions;
        RouteSelection routes;
        const auto *logits = reinterpret_cast<const uint16_t *>(bytes_of(scratch) + lay.logits_bf16);
        CHECK(select_routes(logits, small.routed, routes, nullptr, err) && routes.expert_ids[0] == 5, "reject_missing_slot",
              "the scenario's unloaded expert should be the best route: " + ids_text(routes.expert_ids, 8));
        MoeSublayerRequest req;
        req.shape = small;
        CHECK(set_routes(req, routes, err), "reject_missing_slot", err.format());
        req.slots = set.f11_global.slots.data();
        req.slot_count = set.f11_global.slots.size();
        req.shared = &missing_layer.shared;
        req.input = &x_buf;
        req.input_slice = rreq.input_slice;
        req.scratch = &scratch;
        req.scratch_slice = rreq.scratch_slice;
        req.output = &out_buf;
        req.output_slice = out_buf.slice(0, vec);

        const std::vector<uint8_t> scratch_before(bytes_of(scratch), bytes_of(scratch) + lay.total_bytes);
        const auto refused = [&](const char *name, const MoeSublayerRequest &r, const char *field) {
            CommandBatch b;
            MoeSublayerPlan p;
            ComputeError e, e2;
            const bool began = disp.begin_batch(b, e2);
            const bool encoded = began && encode_moe_sublayer(disp, b, r, p, e);
            CHECK(began && !encoded && e.field == field, name, encoded ? std::string("request was encoded") : e.format());
            CHECK(b.dispatches() == 0, name, "a refused request left dispatches in the batch");
            // The batch is still usable: nothing was encoded, so there is nothing to commit.
            ComputeError empty;
            CHECK(!disp.commit(b, empty) && empty.field == "batch", name, "an empty batch was committed");
        };
        refused("reject_missing_slot", req, "slots");

        // From here on, routes whose experts are all loaded.
        MoeSublayerRequest good = req;
        good.shared = &layers[0]->shared;
        const uint32_t ids[8] = {255, 42, 201, 3, 150, 17, 254, 0};
        for (uint32_t t = 0; t < 8; ++t) {
            good.expert_ids[t] = ids[t];
            good.weights[t] = 0.125f;
        }
        MoeSublayerRequest r = good;
        ReadySharedExpert f11_shared = layers[0]->shared;
        f11_shared.gate_up.layout = WeightLayout::kF11K;
        r.shared = &f11_shared;
        refused("reject_shared_layout", r, "shared");
        r = good;
        r.scratch = &other;  // not the buffer the slice was cut from
        refused("reject_scratch_identity", r, "scratch");
        r = good;
        r.output = &other;
        refused("reject_output_identity", r, "output");
        // Without the routed half, whose encoder has the same check of its own.
        r = good;
        r.parts = kMoePartShared;
        r.scratch = &other;
        refused("reject_scratch_identity_shared_only", r, "scratch");
        r = good;
        r.parts = kMoePartShared;
        r.input = &other;
        refused("reject_input_identity_shared_only", r, "input");
        r = good;
        ReadySharedExpert wrong_shared = layers[0]->shared;
        wrong_shared.down.weights = &other;
        r.shared = &wrong_shared;
        refused("reject_shared_identity", r, "shared");
        r = good;
        r.gate_up_variant = F11GemvVariant{F11DecodeKind::kScalar, 48u};
        refused("reject_variant", r, "f11_variant");
        r = good;
        r.parts = kMoePartShared | kMoePartGated;  // no region for the gated vector
        refused("reject_gated_without_trace", r, "parts");
        r = good;
        r.expert_ids[3] = r.expert_ids[6];
        refused("reject_duplicate_route", r, "expert_ids");
        {
            // A layer described at a base that wraps around 2^64: its router's range would be
            // out of bounds, but the shared expert's three would land inside the buffer. Nothing
            // is described, so a request without the router encodes nothing from it either.
            ReadyRouter wrapped_router = layers[0]->router;
            ReadySharedExpert wrapped_shared = layers[0]->shared;
            LayerResidentOffsets at;
            ComputeError e;
            const bool laid_out = layer_resident_offsets(small, at, e);
            const bool described =
                laid_out && describe_layer_residents(layers[0]->buf, 0ull - at.shared_gate_up, small, wrapped_router,
                                                     wrapped_shared, e);
            CHECK(laid_out && !described && e.field == "residents" && wrapped_shared.gate_up.weights == nullptr,
                  "reject_wrapped_residents", described ? std::string("a wrapped base was described") : e.format());
            r = good;
            r.parts = kMoePartShared;
            r.shared = &wrapped_shared;
            refused("reject_wrapped_residents", r, "shared");
        }
        CHECK(all_canary(bytes_of(out_buf), vec) &&
                  memcmp(scratch.contents(), scratch_before.data(), lay.total_bytes) == 0,
              "reject", "a refused request wrote the output or the scratch");

        // The router's own refusals.
        RouterRequest rr = rreq;
        rr.scratch = &other;
        CommandBatch b;
        ComputeError e;
        CHECK(disp.begin_batch(b, err) && !encode_router(disp, b, rr, rplan, e) && e.field == "scratch" && b.dispatches() == 0,
              "reject_router_scratch_identity", e.format());
        ReadyRouter wrong_router = missing_layer.router;
        wrong_router.weights.weights = &other;
        rr = rreq;
        rr.router = &wrong_router;
        CHECK(!encode_router(disp, b, rr, rplan, e) && e.field == "router" && b.dispatches() == 0,
              "reject_router_identity", e.format());
        // After the refusals the same batch takes the good request and runs it.
        MoeSublayerPlan plan;
        CHECK(encode_moe_sublayer(disp, b, good, plan, err) && disp.commit(b, err) && disp.wait(b, timing, err) &&
                  !all_canary(bytes_of(out_buf), vec),
              "reject_then_accept", err.format());
        ++g_submissions;
        reports.push_back({"sublayer_rejections", g_failures == before});
    }

    // 8. The Qwen4 shape: 256 experts of 2048 x 512, sixteen of them loaded. One router
    // dispatch, 23 for the rest, 69,136 bytes of scratch, and the times of single submissions
    // that nothing warmed up.
    uint32_t qwen4_router_dispatches = 0, qwen4_dispatches = 0;
    uint64_t qwen4_scratch = 0;
    double router_gpu_us = 0.0, router_wall_us = 0.0, select_us = 0.0;
    double qwen4_bf16_us = 0.0, qwen4_control_us = 0.0, qwen4_dec4_us = 0.0;
    std::string qwen4_routes;
    {
        const int before = g_failures;
        const char *tag = "qwen4_shape";
        const MoeSublayerShape shape = kQwen4MoeSublayerShape;
        ExpertSet big;
        CHECK(build_expert_set(disp, shape, seed + 8000ull, big, err), tag, err.format());
        CHECK(big.packed.experts[0].gate_up.bytes.size() + big.packed.experts[0].down.bytes.size() == 4374528ull, tag,
              "fixture slot is not the size of a Qwen4 slot");
        const auto big_scenarios = fixtures::sublayer_scenarios(big.loaded, 5, seed + 8100ull);
        const auto x = fixtures::make_sublayer_input(shape.routed.hidden, seed + 8200ull);
        for (size_t si : {size_t{0}, size_t{2}}) {
            const std::string name = std::string(tag) + "_" + big_scenarios[si].name;
            const auto router = fixtures::make_router(shape.routed.hidden, shape.routed.num_experts, big_scenarios[si].rows,
                                                      fixtures::kUnloadedBoost, seed + 8300ull);
            const auto shared = fixtures::make_shared_expert(shape.routed.hidden, shape.shared_inter,
                                                             big_scenarios[si].gate_boost, seed + 8400ull);
            DeviceLayer layer;
            CHECK(load_layer(disp, shape, router, shared, layer, err), name.c_str(), err.format());
            RunSpec spec;
            spec.slots = &big.bf16.slots;
            spec.trace_flags = kTraceAll;
            const SublayerRun bf16 = run_sublayer(disp, name + "_bf16", shape, layer, spec, x);
            if (!bf16.ok) continue;
            const float dev_sig = fixtures::traced_sig_f32(bf16);
            fixtures::SublayerReference ref;
            const bool ref_ok = fixtures::moe_sublayer_ref(shape, router, shared, big.weights, x.data(), nullptr, ref, &dev_sig);
            CHECK(ref_ok, name.c_str(), "reference failed");
            if (!ref_ok) continue;
            CHECK(same_routes(bf16.selected, ref.routes, 8), name.c_str(),
                  "routes from the device's logits are " + ids_text(bf16.selected.expert_ids, 8) + ", the host's " +
                      ids_text(ref.routes.expert_ids, 8));
            expect_host(name, bf16, ref);
            uint32_t nonfinite = 0;
            for (uint16_t v : bf16.out) nonfinite += bf16_is_finite(v) ? 0u : 1u;
            CHECK(nonfinite == 0, name.c_str(), "the output holds nonfinite values");

            RunSpec control = spec, dec4 = spec;
            control.slots = &big.f11_global.slots;
            dec4.slots = &big.f11_bounded.slots;
            dec4.gate_up_variant = {F11DecodeKind::kDec4Words, 0u};
            dec4.down_variant = {F11DecodeKind::kDec4Bytes, 0u};
            expect_same(name, "F11 control kernels against BF16", bf16, run_sublayer(disp, name + "_f11_control", shape, layer, control, x));
            expect_same(name, "F11 dec4w_s0 / dec4b_s0 against BF16", bf16, run_sublayer(disp, name + "_f11_dec4", shape, layer, dec4, x));

            // Without trace, for the scratch a real caller needs and for the times.
            spec.trace_flags = control.trace_flags = dec4.trace_flags = kMoeTraceNone;
            const SublayerRun plain_bf16 = run_sublayer(disp, name + "_bf16_plain", shape, layer, spec, x);
            const SublayerRun plain_control = run_sublayer(disp, name + "_f11_control_plain", shape, layer, control, x);
            const SublayerRun plain_dec4 = run_sublayer(disp, name + "_f11_dec4_plain", shape, layer, dec4, x);
            expect_same(name, "BF16 without trace", bf16, plain_bf16, {}, kBf16Stages);
            expect_same(name, "F11 control without trace", bf16, plain_control, {}, kBf16Stages);
            expect_same(name, "F11 dec4 without trace", bf16, plain_dec4, {}, kBf16Stages);
            CHECK(plain_bf16.layout.total_bytes == 69136ull, name.c_str(), "Qwen4 scratch without trace is not 69,136 bytes");
            CHECK(plain_bf16.sublayer_dispatches == 23 && plain_bf16.router_timing.dispatches == 1, name.c_str(),
                  "Qwen4 sublayer is not 1 + 23 dispatches");
            if (si == 0 && plain_bf16.ok && plain_control.ok && plain_dec4.ok) {
                qwen4_router_dispatches = plain_bf16.router_timing.dispatches;
                qwen4_dispatches = plain_bf16.sublayer_dispatches;
                qwen4_scratch = plain_bf16.layout.total_bytes;
                router_gpu_us = plain_bf16.router_timing.gpu_seconds * 1e6;
                router_wall_us = plain_bf16.router_timing.wall_seconds * 1e6;
                select_us = plain_bf16.select_seconds * 1e6;
                qwen4_bf16_us = plain_bf16.sublayer_timing.gpu_seconds * 1e6;
                qwen4_control_us = plain_control.sublayer_timing.gpu_seconds * 1e6;
                qwen4_dec4_us = plain_dec4.sublayer_timing.gpu_seconds * 1e6;
                qwen4_routes = ids_text(plain_bf16.routes.expert_ids, 8);
            }
        }
        reports.push_back({"sublayer_qwen4_shape", g_failures == before});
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
    js << "  \"combine\": {\n";
    js << "    \"gates_checked\": " << sigmoid_gates << ",\n";
    js << "    \"sigmoid_max_ulp_vs_host\": " << sigmoid_max_ulp << ",\n";
    js << "    \"sigmoid_bf16_diffs_vs_host\": " << sigmoid_bf16_diffs << "\n";
    js << "  },\n";
    js << "  \"sublayers_vs_host\": {\n";
    js << "    \"comparisons\": " << g_host_comparisons << ",\n";
    js << "    \"exp_max_ulp_allowed\": " << kExpMaxUlp << ",\n";
    js << "    \"silu_max_ulp\": " << g_silu_max_ulp_vs_host << ",\n";
    js << "    \"sigmoid_max_ulp\": " << g_sig_max_ulp_vs_host << ",\n";
    js << "    \"sigmoid_rounded_apart\": " << g_sig_rounded_apart << ",\n";
    char boundary_gate_hex[8];
    snprintf(boundary_gate_hex, sizeof boundary_gate_hex, "0x%04x", boundary_gate);
    js << "    \"boundary_gate\": " << json_escape(boundary_gate_hex) << ",\n";
    js << "    \"boundary_gate_rounds_apart\": " << (boundary_gate_rounds_apart ? "true" : "false") << "\n";
    js << "  },\n";
    js << "  \"qwen4_sublayer\": {\n";
    js << "    \"router_dispatches\": " << qwen4_router_dispatches << ",\n";
    js << "    \"sublayer_dispatches\": " << qwen4_dispatches << ",\n";
    js << "    \"scratch_bytes\": " << qwen4_scratch << ",\n";
    js << "    \"routes\": " << json_escape(qwen4_routes) << ",\n";
    js << "    \"route_sync_single_unwarmed_us\": {\"router_gpu\": " << json_f64_sci(router_gpu_us)
       << ", \"router_commit_to_done\": " << json_f64_sci(router_wall_us) << ", \"host_select\": "
       << json_f64_sci(select_us) << "},\n";
    js << "    \"single_unwarmed_gpu_us\": {\"bf16\": " << json_f64_sci(qwen4_bf16_us) << ", \"f11_scalar_s256\": "
       << json_f64_sci(qwen4_control_us) << ", \"f11_dec4w_s0_dec4b_s0\": " << json_f64_sci(qwen4_dec4_us) << "}\n";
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
        printf("test_sublayer: PASS (%s, %zu cases, %llu submissions, Qwen4 sublayer: %u + %u dispatches, %llu scratch "
               "bytes, sigmoid within %u ULP of the host over %u gates, %u rounded differently)\n",
               caps.name.c_str(), reports.size(), static_cast<unsigned long long>(g_submissions), qwen4_router_dispatches,
               qwen4_dispatches, static_cast<unsigned long long>(qwen4_scratch), sigmoid_max_ulp, sigmoid_gates,
               sigmoid_bf16_diffs);
        return 0;
    }
    fprintf(stderr, "test_sublayer: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
