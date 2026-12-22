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
#include <functional>
#include <limits>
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
#include "models/qwen4_moe/metal/moe_batch.h"
#include "models/qwen4_moe/metal/moe_chain.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/resident_stage.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "device_experts.h"
#include "real_faults.h"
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
        uint32_t expert_id = 0;  // of the gate/up projection's view
        uint32_t physical_slot = 0;
        uint32_t down_expert_id = 0;  // of the down projection's view
        uint32_t down_physical_slot = 0;
        WeightLayout gate_up_layout = WeightLayout::kBf16RowMajor;
        WeightLayout down_layout = WeightLayout::kBf16RowMajor;
        ExceptionBindingMode gate_up_mode = ExceptionBindingMode::kNone;
        ExceptionBindingMode down_mode = ExceptionBindingMode::kNone;
        BufferId gate_up_buffer = kInvalidBufferId;  // the weights' buffers
        BufferId down_buffer = kInvalidBufferId;
        // The route as the plan encodes it: the ID the routed request carries and the FP32 weight
        // the weighted sum takes, bit for bit.
        uint32_t routed_id = 0;
        uint32_t weight_bits = 0;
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
        r.rank[t].down_expert_id = dn.expert_id;
        r.rank[t].down_physical_slot = dn.physical_slot;
        r.rank[t].gate_up_layout = gu.layout;
        r.rank[t].down_layout = dn.layout;
        r.rank[t].gate_up_mode = gu.exception_mode;
        r.rank[t].down_mode = dn.exception_mode;
        r.rank[t].gate_up_buffer = gu.weights.buffer_id;
        r.rank[t].down_buffer = dn.weights.buffer_id;
        r.rank[t].routed_id = plan.routed_request.expert_ids[t];
        r.rank[t].weight_bits = f32_bits(plan.routed.sum.weights[t]);
    }
    return r;
}

bool same_resolved(const ResolvedRouted &a, const ResolvedRouted &b) {
    bool same = a.recorded == b.recorded && a.top_k == b.top_k && same_variant(a.gate_up_variant, b.gate_up_variant) &&
                same_variant(a.down_variant, b.down_variant);
    for (uint32_t t = 0; same && t < a.top_k; ++t) {
        const ResolvedRouted::Rank &x = a.rank[t], &y = b.rank[t];
        same = x.expert_id == y.expert_id && x.physical_slot == y.physical_slot && x.down_expert_id == y.down_expert_id &&
               x.down_physical_slot == y.down_physical_slot && x.gate_up_layout == y.gate_up_layout &&
               x.down_layout == y.down_layout && x.gate_up_mode == y.gate_up_mode && x.down_mode == y.down_mode &&
               x.gate_up_buffer == y.gate_up_buffer && x.down_buffer == y.down_buffer && x.routed_id == y.routed_id &&
               x.weight_bits == y.weight_bits;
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

// The pattern of every case below whose check expects a commit, or an encode, to be refused:
// when the check fails, the batch it ran on may be in flight, still writing what its request
// named. It is waited for before anything it names is read or released, and the case then ends.
// A batch that completes is counted as every committed batch that completes is. True when the
// batch was in flight.
bool settle_unexpected(const Dispatcher &disp, CommandBatch &batch, const char *tag) {
    if (!batch.in_flight()) return false;
    GemvTiming timing;
    ComputeError e;
    if (disp.wait(batch, timing, e)) {
        ++g_submissions;
    } else {
        fail(tag, "a batch committed against the check: " + e.format());
    }
    return true;
}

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
                         const std::vector<uint16_t> &x,
                         const SublayerRun *fault_reference = nullptr) {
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
    req.router = rreq.router;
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
    // The shared submission alone first, on a scratch of its own: there it is the only writer,
    // so what it leaves outside its own regions is its own. In the run below the router shares
    // the scratch with it and would write the logits over a shared stage that wrote them early.
    std::vector<uint8_t> shared_alone;
    if (shared_first) {
        DeviceBuffer alone_buf;
        if (!disp.alloc_shared(total + 2 * kGuardBytes, alone_buf, err)) {
            check(false, "shared submission alone: " + err.format());
            return out;
        }
        memset(alone_buf.contents(), kCanary, total + 2 * kGuardBytes);
        MoeSublayerRequest alone = req;
        alone.parts = kMoePartShared;
        alone.output = nullptr;
        alone.output_slice = BufferSlice{};
        alone.scratch = &alone_buf;
        alone.scratch_slice = alone_buf.slice(kGuardBytes, total);
        CommandBatch alone_batch;
        MoeSublayerPlan alone_plan;
        GemvTiming alone_timing;
        if (!disp.begin_batch(alone_batch, err) || !encode_moe_sublayer(disp, alone_batch, alone, alone_plan, err) ||
            !disp.commit(alone_batch, err) || !disp.wait(alone_batch, alone_timing, err)) {
            check(false, "shared submission alone: " + err.format());
            return out;
        }
        ++g_submissions;
        const uint8_t *alone_scratch = bytes_of(alone_buf) + kGuardBytes;
        check(all_canary(bytes_of(alone_buf), kGuardBytes) && all_canary(alone_scratch + total, kGuardBytes),
              "the shared submission alone wrote outside its scratch slice");
        const std::string touched = first_touched_region(alone_scratch, regions, kByShared);
        check(touched.empty(), "the shared submission alone wrote region " + touched + ", which only other parts write");
        shared_alone.assign(alone_scratch, alone_scratch + total);
    }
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

    if (fault_reference) {
        using fixtures::Fault;
        using fixtures::SublayerProbe;
        for (auto p : {SublayerProbe(Fault::kNone), SublayerProbe(Fault::kOutputBit),
                       SublayerProbe(Fault::kSwappedOffset, 1), SublayerProbe(Fault::kUnbound, 1),
                       SublayerProbe(Fault::kPermutation, 1), SublayerProbe(Fault::kPermutation, 4)}) {
            if (!fixtures::probe_sublayer(disp, req, *fault_reference, p, err)) {
                check(false, "fault probe: " + err.format());
                continue;
            }
            const auto &d = p.difference;
            if (p.fault == Fault::kUnbound) {
                check(p.refusal == "f11_binding" && !p.dispatches && p.output_untouched,
                      "unbound gate/up reached a dispatch or changed the output");
                continue;
            }
            check(p.dispatches == fault_reference->sublayer_dispatches, "fault probe dispatch count");
            ++g_submissions;
            if (p.fault == Fault::kNone) {
                check(!d.found && p.output_equal, "clean probe differs: " + d.text);
            } else if (p.fault == Fault::kOutputBit) {
                check(d.located && d.stage == "out" && d.element == 7 && (d.expected_bits ^ d.actual_bits) == 1,
                      "wrong output-bit difference: " + d.text);
            } else {
                check(d.located && d.ranked && d.rank == 0 && d.expert == fault_reference->routes.expert_ids[0] &&
                          d.stage == "routed_gate_up_f32" && d.expected_bits != d.actual_bits,
                      "wrong ranked difference: " + d.text);
                // Ranks 0 and 4 share a two-term accumulator. Only the trace exposes the exchange.
                if (p.partner == 4) check(p.output_equal, "permutation 0/4 changed the combined output");
            }
        }
    }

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
            const bool committed = disp.commit(batch, busy);
            check(!committed && busy.field == "in_flight",
                  "the combine was committed while the shared expert's submission was in flight");
            if (committed) {
                // Both are now in flight: nothing of this run is read until both have completed,
                // and the run ends there.
                settle_unexpected(disp, batch, tag.c_str());
                settle_unexpected(disp, shared_batch, tag.c_str());
                return out;
            }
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
    // And from a count derived here from the parts alone, so a dispatch the planner and the
    // encoder both added, or both left out, shows: four for the shared expert, two a route and
    // two more for the routed experts, one for the combine. A full request is 23.
    const uint32_t k = shape.routed.top_k;
    const uint32_t want_dispatches = ((req.parts & kMoePartShared) != 0 ? 4u : 0u) +
                                     ((req.parts & kMoePartRouted) != 0 ? 2u * k + 2u : 0u) +
                                     ((req.parts & (kMoePartCombine | kMoePartGated)) != 0 ? 1u : 0u);
    check(batch.dispatches() == want_dispatches && out.sublayer_timing.dispatches == want_dispatches,
          "the sublayer ran " + std::to_string(batch.dispatches()) + " dispatches, its parts take " +
              std::to_string(want_dispatches));
    // Regions of a part the run leaves out stay as they were, and so does the output without
    // the combine.
    settled("after the sublayer's submission", kByRouter | writers_of_parts(spec.parts), do_combine);
    const std::string changed = first_changed_region(scratch, kept, regions, early);
    check(changed.empty(), "the last submission rewrote region " + changed + ", which an earlier one had written");
    if (shared_first) {
        // The same inputs and weights: the shared regions are those of the submission alone.
        const std::string apart = first_changed_region(scratch, shared_alone, regions, kByShared);
        check(apart.empty(), "the shared expert's region " + apart + " differs from what its submission alone left");
    }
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
    // reference_image writes a value into every trace region. A layout without one has no
    // expected image: the empty scratch returned instead differs from every run (image_fault).
    if (!missing_trace_region(like.layout).empty()) return blank;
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

// Every dispatch of a sublayer on its own, each in a submission of its own, against the bytes the
// whole sublayer left in `full`. A dispatch starts from those bytes with its own output slices
// set to the canary, so it reads what it read in the whole run, and it must leave every byte of
// the scratch and the output as `full` has it: its outputs again, and nothing else written. In
// one submission a later dispatch can write over a byte an earlier one wrote outside its own
// slices, so only a dispatch on its own shows such a write. Only Dispatcher's encode_* calls are
// used, as the encoders make them, so this runs on a device as on the mock.
void expect_dispatch_writes(const Dispatcher &disp,
                            const std::string &tag,
                            const MoeSublayerShape &shape,
                            const DeviceLayer &layer,
                            const RunSpec &spec,
                            const std::vector<uint16_t> &x,
                            const SublayerRun &full) {
    if (!full.ok || !missing_trace_region(full.layout).empty() || spec.parts != kMoePartsAll || !spec.slots) {
        fail(tag.c_str(), "no sound, fully traced run of every part to take the dispatches from");
        return;
    }
    ComputeError err;
    const uint64_t total = full.layout.total_bytes;
    const uint64_t out_bytes = static_cast<uint64_t>(shape.routed.hidden) * 2ull;
    DeviceBuffer x_buf, scratch_buf, out_buf;
    if (!disp.alloc_shared(x.size() * 2ull, x_buf, err) || !disp.alloc_shared(total + 2 * kGuardBytes, scratch_buf, err) ||
        !disp.alloc_shared(out_bytes + 2 * kGuardBytes, out_buf, err)) {
        fail(tag.c_str(), err.format());
        return;
    }
    memcpy(x_buf.contents(), x.data(), x.size() * 2ull);
    MoeSublayerRequest req;
    req.shape = shape;
    req.slots = spec.slots->data();
    req.slot_count = spec.slots->size();
    req.gate_up_variant = spec.gate_up_variant;
    req.down_variant = spec.down_variant;
    req.shared = &layer.shared;
    req.input = &x_buf;
    req.input_slice = x_buf.slice(0, out_bytes);
    req.scratch = &scratch_buf;
    req.scratch_slice = scratch_buf.slice(kGuardBytes, total);
    req.output = &out_buf;
    req.output_slice = out_buf.slice(kGuardBytes, out_bytes);
    req.trace_flags = spec.trace_flags;
    MoeSublayerPlan plan;
    if (!set_routes(req, full.routes, err) || !plan_moe_sublayer(req, plan, err)) {
        fail(tag.c_str(), "planning the run's routes: " + err.format());
        return;
    }
    // What every dispatch must leave: the whole run's bytes, between canary guards.
    std::vector<uint8_t> want_scratch(static_cast<size_t>(total + 2 * kGuardBytes), kCanary);
    std::vector<uint8_t> want_out(static_cast<size_t>(out_bytes + 2 * kGuardBytes), kCanary);
    memcpy(want_scratch.data() + kGuardBytes, full.scratch.data(), total);
    memcpy(want_out.data() + kGuardBytes, full.out.data(), out_bytes);

    const bool f32 = (spec.trace_flags & kMoeTraceF32) != 0;
    const DeviceBuffer *f32_out = f32 ? &scratch_buf : nullptr;
    struct Dispatch {
        std::string name;
        std::vector<BufferSlice> writes;  // in the scratch or the output buffer
        std::function<bool(CommandBatch &, ComputeError &)> encode;
    };
    std::vector<Dispatch> dispatches;
    const auto projection_writes = [](const ProjectionView &v) {
        std::vector<BufferSlice> w;
        if ((v.output_flags & kOutputBf16) != 0) w.push_back(v.output_bf16);
        if ((v.output_flags & kOutputF32) != 0) w.push_back(v.output_f32);
        return w;
    };
    const auto swiglu_writes = [](const SwiGluView &v) {
        std::vector<BufferSlice> w;
        if ((v.output_flags & kOutputBf16) != 0) w.push_back(v.mid_bf16);
        if ((v.output_flags & kOutputF32) != 0) w.push_back(v.mid_f32);
        if ((v.output_flags & kOutputAuxF32) != 0) w.push_back(v.silu_f32);
        return w;
    };
    const RoutedExpertsPlan &rp = plan.routed;
    const uint32_t top_k = shape.routed.top_k;
    for (uint32_t t = 0; t < top_k; ++t) {
        const ReadyExpertSlot *slot = &(*spec.slots)[rp.slot_index[t]];
        dispatches.push_back({"routed gate_up rank " + std::to_string(t), projection_writes(rp.gate_up[t]),
                              [&, t, slot](CommandBatch &b, ComputeError &e) {
                                  return disp.encode_gemv(b, rp.gate_up[t],
                                                          {slot->gate_up.weights, slot->gate_up.exceptions, &x_buf,
                                                           &scratch_buf, f32_out},
                                                          spec.gate_up_variant, e);
                              }});
    }
    dispatches.push_back({"routed SwiGLU", swiglu_writes(rp.swiglu), [&](CommandBatch &b, ComputeError &e) {
                              return disp.encode_swiglu(b, rp.swiglu, {&scratch_buf, &scratch_buf, f32_out, f32_out}, e);
                          }});
    for (uint32_t t = 0; t < top_k; ++t) {
        const ReadyExpertSlot *slot = &(*spec.slots)[rp.slot_index[t]];
        dispatches.push_back({"routed down rank " + std::to_string(t), projection_writes(rp.down[t]),
                              [&, t, slot](CommandBatch &b, ComputeError &e) {
                                  return disp.encode_gemv(b, rp.down[t],
                                                          {slot->down.weights, slot->down.exceptions, &scratch_buf,
                                                           &scratch_buf, f32_out},
                                                          spec.down_variant, e);
                              }});
    }
    {
        std::vector<BufferSlice> w;
        if ((rp.sum.output_flags & kOutputBf16) != 0) w.push_back(rp.sum.sum_bf16);
        if ((rp.sum.output_flags & kOutputF32) != 0) w.push_back(rp.sum.sum_f32);
        if ((rp.sum.output_flags & kOutputTerms) != 0) w.push_back(rp.sum.terms_bf16);
        const bool terms = (rp.sum.output_flags & kOutputTerms) != 0;
        dispatches.push_back({"routed weighted sum", w, [&, terms](CommandBatch &b, ComputeError &e) {
                                  return disp.encode_weighted_sum(
                                      b, rp.sum, {&scratch_buf, &scratch_buf, f32_out, terms ? &scratch_buf : nullptr}, e);
                              }});
    }
    const SharedExpertPlan &sp = plan.shared;
    dispatches.push_back({"shared gate_up", projection_writes(sp.gate_up), [&](CommandBatch &b, ComputeError &e) {
                              return disp.encode_gemv(b, sp.gate_up,
                                                      {layer.shared.gate_up.weights, nullptr, &x_buf, &scratch_buf, f32_out},
                                                      kF11ControlVariant, e);
                          }});
    dispatches.push_back({"shared SwiGLU", swiglu_writes(sp.swiglu), [&](CommandBatch &b, ComputeError &e) {
                              return disp.encode_swiglu(b, sp.swiglu, {&scratch_buf, &scratch_buf, f32_out, f32_out}, e);
                          }});
    dispatches.push_back({"shared down", projection_writes(sp.down), [&](CommandBatch &b, ComputeError &e) {
                              return disp.encode_gemv(b, sp.down,
                                                      {layer.shared.down.weights, nullptr, &scratch_buf, &scratch_buf, f32_out},
                                                      kF11ControlVariant, e);
                          }});
    dispatches.push_back({"shared gate row", projection_writes(sp.gate_row), [&](CommandBatch &b, ComputeError &e) {
                              return disp.encode_gemv(b, sp.gate_row,
                                                      {layer.shared.gate_row.weights, nullptr, &x_buf, &scratch_buf, f32_out},
                                                      kF11ControlVariant, e);
                          }});
    {
        const CombineView &cv = plan.combine;
        std::vector<BufferSlice> w;
        if ((cv.output_flags & kOutputBf16) != 0) w.push_back(cv.out_bf16);
        if ((cv.output_flags & kOutputGated) != 0) w.push_back(cv.gated_bf16);
        if ((cv.output_flags & kOutputAuxF32) != 0) w.push_back(cv.sig_f32);
        dispatches.push_back({"combine", w, [&](CommandBatch &b, ComputeError &e) {
                                  const CombineView &cv = plan.combine;
                                  CombineBuffers bufs;
                                  bufs.gate_bf16 = &scratch_buf;
                                  bufs.shared_bf16 = &scratch_buf;
                                  bufs.routed_bf16 = (cv.output_flags & kOutputBf16) != 0 ? &scratch_buf : nullptr;
                                  bufs.out_bf16 = (cv.output_flags & kOutputBf16) != 0 ? &out_buf : nullptr;
                                  bufs.gated_bf16 = (cv.output_flags & kOutputGated) != 0 ? &scratch_buf : nullptr;
                                  bufs.sig_f32 = (cv.output_flags & kOutputAuxF32) != 0 ? &scratch_buf : nullptr;
                                  return disp.encode_combine(b, cv, bufs, e);
                              }});
    }
    // A full request is 23 of them, and these are its dispatches.
    CHECK(dispatches.size() == 2u * top_k + 2u + 4u + 1u && dispatches.size() == plan.dispatches, tag.c_str(),
          std::to_string(dispatches.size()) + " dispatches taken apart, the plan has " + std::to_string(plan.dispatches));

    const std::vector<fixtures::Region> regions = fixtures::sublayer_regions(full.layout, shape);
    // Where a byte of the scratch buffer is: a region's name, or a guard.
    const auto where_in_scratch = [&](uint64_t at) -> std::string {
        if (at < kGuardBytes || at >= kGuardBytes + total) return "a guard of the scratch";
        const uint64_t rel = at - kGuardBytes;
        for (const fixtures::Region &rg : regions) {
            if (rel >= rg.offset && rel < rg.offset + rg.stride * rg.vectors) return "region " + rg.name;
        }
        return "no region";
    };
    for (const Dispatch &d : dispatches) {
        memcpy(scratch_buf.contents(), want_scratch.data(), want_scratch.size());
        memcpy(out_buf.contents(), want_out.data(), want_out.size());
        for (const BufferSlice &w : d.writes) {
            uint8_t *base = w.buffer_id == out_buf.id() ? bytes_of(out_buf) : bytes_of(scratch_buf);
            memset(base + w.offset_bytes, kCanary, w.length_bytes);
        }
        CommandBatch b;
        GemvTiming timing;
        if (!disp.begin_batch(b, err) || !d.encode(b, err) || !disp.commit(b, err) || !disp.wait(b, timing, err)) {
            settle_unexpected(disp, b, tag.c_str());
            fail(tag.c_str(), d.name + " on its own: " + err.format());
            continue;
        }
        ++g_submissions;
        CHECK(timing.dispatches == 1, tag.c_str(), d.name + " on its own was not one dispatch");
        const uint8_t *got_scratch = bytes_of(scratch_buf);
        size_t at = 0;
        while (at < want_scratch.size() && got_scratch[at] == want_scratch[at]) ++at;
        CHECK(at == want_scratch.size(), tag.c_str(),
              d.name + " on its own left byte " + std::to_string(at) + " of the scratch buffer, in " + where_in_scratch(at) +
                  ", other than the whole sublayer did: a write outside its slices, or another value in them");
        CHECK(memcmp(out_buf.contents(), want_out.data(), want_out.size()) == 0, tag.c_str(),
              d.name + " on its own left the output other than the whole sublayer did");
    }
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
// True when the comparison was made and found no difference: what a caller builds on the run
// afterwards (another reference's image, the unanchored tally) needs a run that got this far.
bool expect_host(const std::string &tag, const SublayerRun &run, const fixtures::SublayerReference &ref) {
    const std::string what = "Metal BF16 path against the host reference: ";
    ++g_host_counts.attempted;
    if (!run.ok) {
        fail(tag.c_str(), what + (run.executed ? "the run failed its own checks" : "the run did not complete"));
        return false;
    }
    // The expected image has a value for every trace region: a run without one cannot be
    // compared, and is not taken for a run that agrees.
    const std::string missing = missing_trace_region(run.layout);
    if (!missing.empty()) {
        fail(tag.c_str(), what + "the run is not fully traced: its layout has no " + missing);
        return false;
    }
    ++g_host_counts.completed;
    fixtures::ExpStageDistance dist;
    std::string where;
    if (fixtures::first_image_difference(expected_image(run, ref), run, {}, {}, where, &dist)) {
        fail(tag.c_str(), what + where);
        return false;
    }
    ++g_host_comparisons;
    g_silu_max_ulp_vs_host = std::max(g_silu_max_ulp_vs_host, dist.silu_max_ulp);
    g_sig_max_ulp_vs_host = std::max(g_sig_max_ulp_vs_host, dist.sig_ulp);
    g_sig_rounded_apart += dist.sig_rounds_apart ? 1u : 0u;
    return true;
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

// Each rank of a run against the slot its expert has in `slots`, the arrangement the run was
// given: both projections' views name that expert and that slot's physical position, and carry
// the slot's layout, exception binding and weight buffer. The expectation is the arrangement's,
// never what the planner made of it.
void expect_ranks_on_slots(const std::string &tag, const SublayerRun &run, const std::vector<ReadyExpertSlot> &slots) {
    const ResolvedRouted &r = run.resolved;
    if (!run.ok || !r.recorded || r.top_k != run.routes.top_k) {
        fail(tag.c_str(), "the run has no routed plan to check");
        return;
    }
    for (uint32_t t = 0; t < r.top_k; ++t) {
        const ResolvedRouted::Rank &k = r.rank[t];
        const uint32_t id = run.routes.expert_ids[t];
        const ReadyExpertSlot *slot = nullptr;
        uint32_t holding = 0;
        for (const ReadyExpertSlot &s : slots) {
            if (s.expert_id != id) continue;
            slot = &s;
            ++holding;
        }
        if (holding != 1) {
            fail(tag.c_str(), "rank " + std::to_string(t) + ": expert " + std::to_string(id) + " has " +
                                  std::to_string(holding) + " slots in the arrangement");
            continue;
        }
        const ReadyProjection &gu = slot->gate_up, &dn = slot->down;
        const ExceptionBindingMode gu_mode = gu.layout == WeightLayout::kF11K ? gu.exception_mode : ExceptionBindingMode::kNone;
        const ExceptionBindingMode dn_mode = dn.layout == WeightLayout::kF11K ? dn.exception_mode : ExceptionBindingMode::kNone;
        CHECK(k.expert_id == id && k.down_expert_id == id && k.physical_slot == slot->physical_slot &&
                  k.down_physical_slot == slot->physical_slot,
              tag.c_str(),
              "rank " + std::to_string(t) + " of expert " + std::to_string(id) + " in physical slot " +
                  std::to_string(slot->physical_slot) + ": gate/up resolved to expert " + std::to_string(k.expert_id) +
                  " in slot " + std::to_string(k.physical_slot) + ", down to expert " + std::to_string(k.down_expert_id) +
                  " in slot " + std::to_string(k.down_physical_slot));
        CHECK(k.gate_up_layout == gu.layout && k.down_layout == dn.layout && k.gate_up_mode == gu_mode &&
                  k.down_mode == dn_mode && k.gate_up_buffer == gu.weights_slice.buffer_id &&
                  k.down_buffer == dn.weights_slice.buffer_id,
              tag.c_str(),
              "rank " + std::to_string(t) + " of expert " + std::to_string(id) + " resolved to " +
                  weight_layout_name(k.gate_up_layout) + " (" + exception_binding_mode_name(k.gate_up_mode) + ") / " +
                  weight_layout_name(k.down_layout) + " (" + exception_binding_mode_name(k.down_mode) +
                  ") or other weight buffers than its slot's " + weight_layout_name(gu.layout) + " (" +
                  exception_binding_mode_name(gu_mode) + ") / " + weight_layout_name(dn.layout) + " (" +
                  exception_binding_mode_name(dn_mode) + ")");
    }
}

// What the plan resolved every route of a run to, against what the case asked for: slots of
// `layout`, bound as `mode`, and these F11 variants handed on to the dispatcher (BF16 slots
// ignore them), each rank on its own expert's slot of `slots`. See ResolvedRouted for what this
// does not show.
void expect_resolved(const std::string &tag, const SublayerRun &run, const std::vector<ReadyExpertSlot> &slots,
                     WeightLayout layout, ExceptionBindingMode mode, const F11GemvVariant &gate_up,
                     const F11GemvVariant &down) {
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
        CHECK(k.gate_up_layout == layout && k.down_layout == layout && k.gate_up_mode == mode && k.down_mode == mode,
              tag.c_str(),
              "rank " + std::to_string(t) + " resolved to " + weight_layout_name(k.gate_up_layout) + " (" +
                  exception_binding_mode_name(k.gate_up_mode) + ") / " + weight_layout_name(k.down_layout) + " (" +
                  exception_binding_mode_name(k.down_mode) + "), the case asked for " + weight_layout_name(layout) + " (" +
                  exception_binding_mode_name(mode) + ")");
    }
    expect_ranks_on_slots(tag, run, slots);
}

// The routes the plan of a run actually encoded, against `want`: at each rank the ID the routed
// request carries and the FP32 weight of the weighted sum, bit for bit. run.routes is what the
// run was given, not what it encoded, so it cannot stand in for this.
void expect_encoded_routes(const std::string &tag, const SublayerRun &run, const RouteSelection &want) {
    const ResolvedRouted &r = run.resolved;
    if (!run.ok || !r.recorded || r.top_k != want.top_k) {
        fail(tag.c_str(), "the run has no routed plan of " + std::to_string(want.top_k) + " routes to check");
        return;
    }
    for (uint32_t t = 0; t < r.top_k; ++t) {
        char msg[160];
        snprintf(msg, sizeof msg, "rank %u encodes expert %u with weight 0x%08x, want expert %u with 0x%08x", t,
                 r.rank[t].routed_id, r.rank[t].weight_bits, want.expert_ids[t], f32_bits(want.weights[t]));
        CHECK(r.rank[t].routed_id == want.expert_ids[t] && r.rank[t].weight_bits == f32_bits(want.weights[t]), tag.c_str(),
              msg);
    }
}

// Whether the plan of a sound run put every route on slots of `layout` bound as `binding`.
bool resolved_on(const SublayerRun &run, WeightLayout layout, ExceptionBindingMode binding) {
    const ResolvedRouted &r = run.resolved;
    if (!run.ok || !r.recorded || r.top_k == 0 || r.top_k != run.routes.top_k) return false;
    for (uint32_t t = 0; t < r.top_k; ++t) {
        const ResolvedRouted::Rank &k = r.rank[t];
        if (k.gate_up_layout != layout || k.down_layout != layout || k.gate_up_mode != binding || k.down_mode != binding) {
            return false;
        }
    }
    return true;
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

// The gated words a correct combine may write for one gate and one shared word: those of every
// sigmoid judge_sigmoid accepts against the host's, within kExpMaxUlp of it, or +0.0 in place of a
// host subnormal, each rounded to BF16 before it is multiplied as the kernel rounds it
// (moe_combine_ref anchored there). A device's exp is not the host's, so a sigmoid near a BF16
// rounding boundary may give either word; nothing outside the set is within the contract.
std::vector<uint16_t> gated_words_within_bound(uint16_t gate, uint16_t shared) {
    float host = 0.0f;
    moe_combine_ref(gate, &shared, nullptr, 1, nullptr, nullptr, &host);
    std::vector<uint16_t> words;
    const auto consider = [&](float device) {
        uint32_t ulp = 0;
        if (judge_sigmoid(device, host, ulp) == SigmoidVerdict::kWrong) return;
        uint16_t gated = 0;
        moe_combine_ref(gate, &shared, nullptr, 1, nullptr, &gated, nullptr, &device);
        if (std::find(words.begin(), words.end(), gated) == words.end()) words.push_back(gated);
    };
    const uint32_t h = f32_bits(host);
    for (uint32_t d = 0; d <= kExpMaxUlp; ++d) {
        consider(f32_from_bits(h + d));
        consider(f32_from_bits(h - d));
    }
    consider(0.0f);
    std::sort(words.begin(), words.end());
    return words;
}

// What a device's sigmoid is where the host's is an FP32 subnormal, as the report counts it:
// flushed to +0.0, kept as a subnormal, a normal number within the bound, or a value
// judge_sigmoid refuses (negative, -0.0, nonfinite, above 1, or too far).
enum class FlushClass { kZero, kSubnormal, kNormal, kIllegal };

FlushClass flush_class(float device, float host) {
    uint32_t ulp = 0;
    const SigmoidVerdict v = judge_sigmoid(device, host, ulp);
    if (v == SigmoidVerdict::kFlushed) return FlushClass::kZero;
    if (v == SigmoidVerdict::kWrong) return FlushClass::kIllegal;
    return (f32_bits(device) & 0x7f800000u) != 0u ? FlushClass::kNormal : FlushClass::kSubnormal;
}

const char *flush_class_name(FlushClass c) {
    switch (c) {
        case FlushClass::kZero: return "zero";
        case FlushClass::kSubnormal: return "subnormal";
        case FlushClass::kNormal: return "normal";
        case FlushClass::kIllegal: return "illegal";
    }
    return "illegal";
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
// when the sigmoid rounds apart. True when every comparison was made: the run was a sound one,
// with the sigmoid of the expected class, and matched its anchored reference.
void tally_unanchored(const fixtures::SublayerImage &run);
bool expect_boundary_gate_sublayer(const Dispatcher &disp,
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
        return false;
    }
    RunSpec spec;
    spec.slots = &slots;
    spec.trace_flags = kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated;
    const SublayerRun run = run_sublayer(disp, tag + "_bf16", shape, layer, spec, x);
    if (!run.ok) return false;  // run_sublayer has said why
    const float dev_sig = fixtures::traced_sig_f32(run);
    fixtures::SublayerReference anchored, unanchored;
    if (!fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, anchored, &dev_sig) ||
        !fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, unanchored) ||
        anchored.gate_bf16 != gate) {
        fail(tag.c_str(), "the reference failed, or the fixture's gate row does not give the gate");
        return false;
    }
    uint32_t ulp = 0;
    const SigmoidVerdict verdict = judge_sigmoid(dev_sig, anchored.sig_f32, ulp);
    const SigmoidVerdict want_verdict = expect_flushed ? SigmoidVerdict::kFlushed : SigmoidVerdict::kWithinBound;
    CHECK(verdict == want_verdict, tag.c_str(),
          sigmoid_text(gate, dev_sig, anchored.sig_f32) +
              (expect_flushed ? ", which the combine kernel on its own flushed to zero"
                              : ", which the combine kernel on its own kept within the exp bound"));
    // A sigmoid of another class is the difference: the comparisons below would measure the
    // run against references built on it, and a wrong subnormal is no distance from the host's.
    if (verdict != want_verdict) return false;
    const bool apart = f32_to_bf16_rne(dev_sig) != f32_to_bf16_rne(anchored.sig_f32);
    CHECK(apart == expect_apart, tag.c_str(),
          "the sublayer's sigmoid of this gate does not round as the combine kernel's did on its own");
    const uint32_t apart_before = g_sig_rounded_apart;
    if (!expect_host(tag, run, anchored)) return false;
    // Counted against the unanchored reference like every run whose anchored comparison passed.
    tally_unanchored(run);
    CHECK(g_sig_rounded_apart - apart_before == (apart ? 1u : 0u), tag.c_str(),
          "the comparison did not report how the sigmoid rounds");
    fixtures::ExpStageDistance dist;
    std::string where;
    const bool differs = fixtures::first_image_difference(expected_image(run, unanchored), run, {}, {}, where, &dist);
    CHECK(differs == apart && (!differs || where.rfind("gated_bf16", 0) == 0), tag.c_str(),
          "against the unanchored reference: " + (differs ? where : std::string("no difference")));
    return true;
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

// Helpers of the cases from the second input on.
namespace {

// Routes compared by what a request takes from them: the IDs and the weights, rank by rank.
bool same_ids_and_weights(const RouteSelection &a, const RouteSelection &b, uint32_t top_k) {
    if (a.top_k != top_k || b.top_k != top_k) return false;
    for (uint32_t t = 0; t < top_k; ++t) {
        if (a.expert_ids[t] != b.expert_ids[t] || f32_bits(a.weights[t]) != f32_bits(b.weights[t])) return false;
    }
    return true;
}

// The weighted sum rounds each weight to BF16 before it uses it, so only a weight that rounds
// to another word changes a term.
bool rounded_weights_differ(const RouteSelection &a, const RouteSelection &b, uint32_t top_k) {
    for (uint32_t t = 0; t < top_k; ++t) {
        if (f32_to_bf16_rne(a.weights[t]) != f32_to_bf16_rne(b.weights[t])) return true;
    }
    return false;
}

// True when every region of the image's layout that `written` does not name still holds the
// canary, and the output too unless `written` names "out". Otherwise `where` says what was
// found. A name the layout does not have is refused, so a misspelt region cannot hide a write.
bool untouched_outside(const fixtures::SublayerImage &run, const std::vector<std::string> &written, std::string &where) {
    const auto regions = fixtures::sublayer_regions(run.layout, run.shape);
    for (const std::string &name : written) {
        bool known = name == "out";
        for (const fixtures::Region &rg : regions) known = known || rg.name == name;
        if (!known) {
            where = "the layout has no region " + name;
            return false;
        }
    }
    uint64_t covered = 0;
    for (const fixtures::Region &rg : regions) {
        const uint64_t bytes = rg.stride * rg.vectors;
        if (rg.offset > run.scratch.size() || bytes > run.scratch.size() - rg.offset) {
            where = rg.name + " lies outside the scratch";
            return false;
        }
        covered += bytes;
        if (fixtures::named(written, rg.name)) continue;
        if (!all_canary(run.scratch.data() + rg.offset, bytes)) {
            where = rg.name + " was written";
            return false;
        }
    }
    if (covered != run.scratch.size()) {
        where = "the regions do not tile the scratch";
        return false;
    }
    if (!fixtures::named(written, "out") &&
        !all_canary(reinterpret_cast<const uint8_t *>(run.out.data()), run.out.size() * 2)) {
        where = "the output was written";
        return false;
    }
    return true;
}

// What the planner resolves one rank of a request to, for gate/up and for down.
struct PlannedRank {
    uint32_t expert_id = 0;
    uint32_t physical_slot = 0;
    WeightLayout layout[2] = {};
    ExceptionBindingMode binding[2] = {};
    BufferId weights_buffer[2] = {};
};

// The slot, weight layout and exception binding each rank of `routes` resolves to over `slots`,
// from plan_moe_sublayer on buffers of the sublayer's sizes: the planning encode_moe_sublayer
// starts with. Nothing is encoded. The dispatcher does not report which kernel a batch ran for
// an F11 variant, so a run's variants are known as they were requested, not as observed.
bool plan_ranks(const Dispatcher &disp,
                const MoeSublayerShape &shape,
                const ReadySharedExpert &shared,
                const std::vector<ReadyExpertSlot> &slots,
                const RouteSelection &routes,
                PlannedRank ranks[kMaxRoutedExperts],
                ComputeError &err) {
    MoeSublayerLayout lay;
    if (!moe_sublayer_layout(shape, kMoeTraceNone, lay, err)) return false;
    const uint64_t vec = static_cast<uint64_t>(shape.routed.hidden) * 2ull;
    DeviceBuffer x, scratch, out;
    if (!disp.alloc_shared(vec, x, err) || !disp.alloc_shared(lay.total_bytes, scratch, err) ||
        !disp.alloc_shared(vec, out, err)) {
        return false;
    }
    MoeSublayerRequest req;
    req.shape = shape;
    req.slots = slots.data();
    req.slot_count = slots.size();
    req.shared = &shared;
    req.input = &x;
    req.input_slice = x.slice(0, vec);
    req.scratch = &scratch;
    req.scratch_slice = scratch.slice(0, lay.total_bytes);
    req.output = &out;
    req.output_slice = out.slice(0, vec);
    MoeSublayerPlan plan;
    if (!set_routes(req, routes, err) || !plan_moe_sublayer(req, plan, err)) return false;
    for (uint32_t t = 0; t < shape.routed.top_k; ++t) {
        const ProjectionView *views[2] = {&plan.routed.gate_up[t], &plan.routed.down[t]};
        ranks[t].expert_id = views[0]->expert_id;
        ranks[t].physical_slot = views[0]->physical_slot;
        for (int p = 0; p < 2; ++p) {
            ranks[t].layout[p] = views[p]->layout;
            ranks[t].binding[p] = views[p]->exception_mode;
            ranks[t].weights_buffer[p] = views[p]->weights.buffer_id;
        }
    }
    return true;
}

// How many of the first top_k ranks have both projections on `layout` with `binding`.
uint32_t ranks_on(const PlannedRank *ranks, uint32_t top_k, WeightLayout layout, ExceptionBindingMode binding) {
    uint32_t n = 0;
    for (uint32_t t = 0; t < top_k; ++t) {
        n += (ranks[t].layout[0] == layout && ranks[t].layout[1] == layout && ranks[t].binding[0] == binding &&
              ranks[t].binding[1] == binding)
                 ? 1u
                 : 0u;
    }
    return n;
}

// Plans `routes` over `slots` and requires every rank on one layout and one exception binding.
// True when that is what the planner resolved them to.
bool expect_ranks_on(const std::string &tag,
                     const Dispatcher &disp,
                     const MoeSublayerShape &shape,
                     const ReadySharedExpert &shared,
                     const std::vector<ReadyExpertSlot> &slots,
                     const RouteSelection &routes,
                     WeightLayout layout,
                     ExceptionBindingMode binding) {
    PlannedRank ranks[kMaxRoutedExperts];
    ComputeError err;
    if (!plan_ranks(disp, shape, shared, slots, routes, ranks, err)) {
        fail(tag.c_str(), "planning the run's routes: " + err.format());
        return false;
    }
    const uint32_t on = ranks_on(ranks, shape.routed.top_k, layout, binding);
    CHECK(on == shape.routed.top_k, tag.c_str(),
          std::to_string(on) + " of " + std::to_string(shape.routed.top_k) + " ranks resolve to " +
              weight_layout_name(layout) + " slots bound as " + exception_binding_mode_name(binding));
    return on == shape.routed.top_k;
}

// Opens a batch of its own for the one combine `v`, commits it and waits. "" when the dispatch
// ran; the field of the refusal when the commit was refused, which leaves nothing in flight;
// otherwise what went wrong before or after the commit.
std::string commit_combine(const Dispatcher &disp, const CombineView &v, const CombineBuffers &bufs) {
    CommandBatch batch;
    GemvTiming timing;
    ComputeError e;
    if (!disp.begin_batch(batch, e) || !disp.encode_combine(batch, v, bufs, e)) return "encode: " + e.format();
    if (!disp.commit(batch, e)) return e.field;
    if (!disp.wait(batch, timing, e)) return "wait: " + e.format();
    ++g_submissions;
    return "";
}

// How the host's FP32 sigmoid of every finite BF16 gate is distributed: the population behind
// a maximum that is taken over normal values only.
struct SigmoidPopulation {
    uint32_t normal = 0;
    uint32_t subnormal = 0;
    uint32_t zero = 0;
};

SigmoidPopulation host_sigmoid_population() {
    SigmoidPopulation out;
    const uint16_t one = 0x3f80u;
    for (uint32_t b = 0; b < 65536u; ++b) {
        if (!bf16_is_finite(static_cast<uint16_t>(b))) continue;
        float sig = 0.0f;
        moe_combine_ref(static_cast<uint16_t>(b), &one, nullptr, 1, nullptr, nullptr, &sig);
        const uint32_t bits = f32_bits(sig);
        if ((bits & 0x7f800000u) != 0u) ++out.normal;
        else if ((bits & 0x7fffffffu) != 0u) ++out.subnormal;
        else ++out.zero;
    }
    return out;
}

// The combine kernel on its own for each of up to 256 gates, one dispatch a gate in one
// submission: the FP32 sigmoid of each gate before its rounding. The submission ran one dispatch
// a gate, and each gated word, with a shared value of 1.0, is the sigmoid's own BF16 word;
// otherwise the measurement is refused with field "standalone".
bool standalone_sigmoids(const Dispatcher &disp, const std::vector<uint16_t> &gates, std::vector<float> &sig, ComputeError &err) {
    const size_t n = gates.size();
    sig.assign(n, 0.0f);
    if (n == 0 || n > 256) {
        err.field = "fixture";
        err.message = "standalone_sigmoids takes 1 to 256 gates";
        return false;
    }
    DeviceBuffer gates_buf, shared_buf, gated_buf, sig_buf;
    if (!disp.alloc_shared(n * 2, gates_buf, err) || !disp.alloc_shared(2, shared_buf, err) ||
        !disp.alloc_shared(n * 2, gated_buf, err) || !disp.alloc_shared(n * 4, sig_buf, err)) {
        return false;
    }
    const uint16_t one = 0x3f80u;
    memcpy(gates_buf.contents(), gates.data(), n * 2);
    memcpy(shared_buf.contents(), &one, 2);
    memset(gated_buf.contents(), kCanary, n * 2);
    memset(sig_buf.contents(), kCanary, n * 4);
    CommandBatch batch;
    GemvTiming timing;
    if (!disp.begin_batch(batch, err)) return false;
    for (size_t i = 0; i < n; ++i) {
        CombineView v;
        v.dim = 1;
        v.gate_bf16 = gates_buf.slice(i * 2, 2);
        v.shared_bf16 = shared_buf.slice(0, 2);
        v.gated_bf16 = gated_buf.slice(i * 2, 2);
        v.sig_f32 = sig_buf.slice(i * 4, 4);
        v.output_flags = kOutputGated | kOutputAuxF32;
        if (!disp.encode_combine(batch, v, {&gates_buf, &shared_buf, nullptr, nullptr, &gated_buf, &sig_buf}, err)) return false;
    }
    if (!disp.commit(batch, err) || !disp.wait(batch, timing, err)) return false;
    ++g_submissions;
    memcpy(sig.data(), sig_buf.contents(), n * 4);
    const auto refuse = [&](const std::string &msg) {
        err.field = "standalone";
        err.message = msg;
        return false;
    };
    if (timing.dispatches != n || batch.dispatches() != n) {
        return refuse(std::to_string(timing.dispatches) + " dispatches ran for " + std::to_string(n) + " gates");
    }
    const auto *gated = static_cast<const uint16_t *>(gated_buf.contents());
    for (size_t i = 0; i < n; ++i) {
        if (gated[i] != f32_to_bf16_rne(sig[i])) {
            char msg[96];
            snprintf(msg, sizeof msg, "gate 0x%04x: gated 0x%04x, its sigmoid 0x%08x rounds to 0x%04x", gates[i], gated[i],
                     f32_bits(sig[i]), f32_to_bf16_rne(sig[i]));
            return refuse(msg);
        }
    }
    return true;
}

// What the comparisons with the host would have found without the anchor at the device's
// sigmoid, over the fully traced runs given to tally_unanchored.
struct UnanchoredTally {
    uint32_t runs = 0;
    uint32_t runs_differing = 0;
    uint64_t gated_elements = 0;
    uint64_t out_elements = 0;
};
UnanchoredTally g_unanchored;

// The gated vector and the output that the host's own sigmoid gives for the gate, the shared
// output and the routed sum this run left, against the ones the run left. Those three are the
// run's own: its comparison with the anchored reference checks them bit for bit, so the count
// is the number of values the reference without an anchor differs in. Nothing fails here: a
// difference is the device's sigmoid rounding to another BF16 word, which the anchor allows.
void tally_unanchored(const fixtures::SublayerImage &run) {
    const MoeSublayerLayout &l = run.layout;
    const size_t h = static_cast<size_t>(run.shape.routed.hidden);
    if (l.gated_bf16 == kNoScratchRegion || run.out.size() != h || run.scratch.size() != l.total_bytes) return;
    uint16_t gate = 0;
    std::vector<uint16_t> shared(h), routed(h), left_gated(h), want_gated(h), want_out(h);
    memcpy(&gate, run.scratch.data() + l.shared_gate_bf16, 2);
    memcpy(shared.data(), run.scratch.data() + l.shared_down_bf16, h * 2);
    memcpy(routed.data(), run.scratch.data() + l.routed_sum_bf16, h * 2);
    memcpy(left_gated.data(), run.scratch.data() + l.gated_bf16, h * 2);
    moe_combine_ref(gate, shared.data(), routed.data(), run.shape.routed.hidden, want_out.data(), want_gated.data(), nullptr);
    uint64_t gated_diffs = 0, out_diffs = 0;
    for (size_t d = 0; d < h; ++d) {
        gated_diffs += left_gated[d] != want_gated[d] ? 1u : 0u;
        out_diffs += run.out[d] != want_out[d] ? 1u : 0u;
    }
    ++g_unanchored.runs;
    g_unanchored.runs_differing += (gated_diffs != 0 || out_diffs != 0) ? 1u : 0u;
    g_unanchored.gated_elements += gated_diffs;
    g_unanchored.out_elements += out_diffs;
}

void check_gpu_routes(const Dispatcher &disp) {
    constexpr const char *name = "gpu_routes";
    auto shape = kQwen4MoeSublayerShape.routed;
    constexpr uint32_t n = 256, cols = 4;
    DeviceBuffer input, output;
    ComputeError err;
    if (!disp.alloc_shared(cols * n * 2, input, err) ||
        !disp.alloc_shared(cols * sizeof(RouteResultDevice), output, err)) return fail(name, err.format());
    auto *x = static_cast<uint16_t *>(input.contents());
    uint32_t slots[n];
    for (uint32_t i = 0; i < n; ++i) {
        slots[i] = n - 1 - i;
        x[i] = 0;
        x[n + i] = 0x3e00 + i;
        x[2 * n + i] = i % 32 == 31 ? 0x4040 : (i % 13 == 0 ? 0x4000 : 0);
        x[3 * n + i] = i == n - 1 ? 0x7fc1 : 0;
    }
    RouteSelectView v{};
    v.num_experts = n;
    v.cols = cols;
    v.logits_bf16 = input.slice(0, input.bytes());
    v.routes_out = output.slice(0, output.bytes());
    v.slot_table = slots;
    for (uint32_t k = 1; k <= 8; ++k) {
        v.top_k = shape.top_k = k;
        CommandBatch b;
        GemvTiming t;
        if (!disp.begin_batch(b, err) || !disp.encode_route_select(b, v, {&input, &output}, err) ||
            !disp.commit(b, err) || !disp.wait(b, t, err)) return fail(name, err.format());
        ++g_submissions;
        const auto *actual = static_cast<const RouteResultDevice *>(output.contents());
        CHECK(actual[3].top_k == 0, name, "nonfinite logits did not invalidate routes");
        for (unsigned c = 0; c < 3; ++c) {
            RouteSelection ref;
            if (!select_routes(x + n * c, shape, ref, nullptr, err)) return fail(name, err.format());
            CHECK(actual[c].top_k == k, name, "top_k mismatch");
            for (uint32_t r = 0; r < k; ++r) {
                CHECK(actual[c].expert_ids[r] == ref.expert_ids[r] &&
                      actual[c].slot_indices[r] == slots[ref.expert_ids[r]], name, "rank or slot mismatch");
                CHECK(f32_to_bf16_rne(actual[c].weights[r]) == f32_to_bf16_rne(ref.weights[r]),
                      name, "rounded GPU route weight mismatch");
            }
        }
    }
    CommandBatch b;
    v.logits_col_stride_bytes = UINT64_MAX - 1;
    CHECK(disp.begin_batch(b, err) && !disp.encode_route_select(b, v, {&input, &output}, err) &&
          err.field == "route_select" && !disp.commit(b, err), name, "overflowing stride accepted");
    v.logits_col_stride_bytes = 0;
    v.routes_out = input.slice(0, input.bytes());
    CHECK(disp.begin_batch(b, err) && !disp.encode_route_select(b, v, {&input, &input}, err) &&
          err.field == "overlap", name, "overlapping logits and routes accepted");
    GemvMcView mc{};
    mc.nc = 3;
    CHECK(disp.begin_batch(b, err) && !disp.encode_gemv_mc(b, mc, {}, err) && err.field == "batch",
          name, "unsupported tile width accepted");
}

void check_device_bounds(const Dispatcher &disp) {
    constexpr const char *name = "device_bounds";
    DeviceBuffer storage;
    ComputeError err;
    if (!disp.alloc_shared(8192, storage, err)) return fail(name, err.format());
    memset(storage.contents(), 0, storage.bytes());
    CommandBatch b;
    GemvTiming t;
    WeightedSumCombineMcView v{};
    v.dim = 8;
    v.count = 1;
    v.use_device_routes = true;
    v.gather_rows = 1;
    v.inputs_bf16 = storage.slice(0, 16);
    v.gate_bf16 = storage.slice(16, 2);
    v.shared_bf16 = storage.slice(32, 16);
    v.out_bf16 = storage.slice(48, 16);
    v.routes = storage.slice(64, sizeof(RouteResultDevice));
    RouteResultDevice routes{};
    routes.top_k = 1;
    routes.slot_indices[0] = v.gather_rows;
    memcpy(bytes_of(storage) + 64, &routes, sizeof(routes));
    const WeightedSumCombineBuffers bufs{&storage, &storage, &storage, &storage, nullptr, &storage};
    if (!disp.begin_batch(b, err) || !disp.encode_weighted_sum_combine_mc(b, v, bufs, err) ||
        !disp.commit(b, err)) return fail(name, err.format());
    CHECK(!disp.wait(b, t, err) && err.field == "routes", name, "out-of-range gather row accepted");
    ++g_submissions;

    const uint64_t dense = f11::dense_bytes_w(4, 512);
    const uint32_t invalid = UINT32_MAX;
    memcpy(bytes_of(storage) + dense, &invalid, sizeof(invalid));
    const F11WView w{4, 512, kOutputBf16, storage.slice(0, dense + 4 * f11::kRecW + f11::kSlack),
                     storage.slice(4096, 1024), storage.slice(5120, 8), {}};
    if (!disp.begin_batch(b, err) ||
        !disp.encode_gemv_f11_w(b, w, {&storage, &storage, &storage, nullptr}, err) ||
        !disp.commit(b, err)) return fail(name, err.format());
    CHECK(!disp.wait(b, t, err) && err.field == "block", name, "out-of-range exception cursor accepted");
    ++g_submissions;
}

// Reuse the small synthetic matrices under 256 logical IDs. The real
// checkpoint benchmark supplies distinct matrices for every layer and ID.
void check_chain(const Dispatcher &disp, const DeviceLayer &layer, const ExpertSet &experts,
                 const std::vector<uint16_t> &x) {
    constexpr const char *name = "moe_chain";
    constexpr unsigned depth = 4;
    auto layers = [&](const DeviceExperts &pool) {
        std::vector<MoeChainLayer> result(depth);
        for (unsigned i = 0; i < depth; ++i) {
            auto &l = result[i];
            l.router = layer.router;
            l.shared = layer.shared;
            for (unsigned e = 0; e < 256; ++e) {
                const uint32_t id = experts.loaded[(e + i) % experts.loaded.size()];
                auto slot = std::find_if(pool.slots.begin(), pool.slots.end(),
                                         [id](const auto &s) { return s.expert_id == id; });
                l.slots.push_back(*slot);
                l.slots.back().expert_id = e;
            }
        }
        return result;
    };
    ComputeError err;
    std::unique_ptr<MoeChain> ref, packed;
    ChainTiming t;
    if (!MoeChain::create(disp, layers(experts.bf16), ref, err) ||
        !MoeChain::create(disp, layers(experts.f11_global), packed, err) ||
        !ref->run(x.data(), x.size(), {}, t, err)) return fail(name, err.format());
    g_submissions += t.submissions;
    CHECK(t.submissions == 8 && t.dispatches == 100, name, "serial accounting");
    for (uint32_t step : {1u, 2u, 3u, 4u}) {
        if (!packed->run(x.data(), x.size(), {ChainRouting::kCheckedDevice, step, true}, t, err))
            return fail(name, err.format());
        g_submissions += t.submissions;
        CHECK(t.submissions == (depth + step - 1) / step + 2 * t.replayed_layers &&
              t.dispatches == 44 + 25 * t.replayed_layers && t.table_hits == (step == 1 ? 0u : 8u),
              name, "chain accounting");
        for (unsigned i = 0; i < depth; ++i) {
            CHECK(!memcmp(ref->logits(i), packed->logits(i), 512) &&
                  !memcmp(ref->moe(i), packed->moe(i), x.size() * 2) &&
                  !memcmp(ref->output(i), packed->output(i), x.size() * 2) &&
                  !memcmp(ref->routes(i)->expert_ids, packed->routes(i)->expert_ids, 8 * sizeof(uint32_t)) &&
                  !memcmp(ref->routes(i)->weights, packed->routes(i)->weights, 8 * sizeof(float)),
                  name, "per-layer trace differs from the serial BF16 path");
        }
        if (t.replayed_layers) printf("chain replay: step=%u layers=%u\n", step, t.replayed_layers);
    }
    CHECK(!packed->run(nullptr, x.size(), {}, t, err) && !packed->output(0) && !packed->routes(0),
          name, "failed run exposed stale output");
}

// For each of the 16 blocks, (row, lane) enumerates every 12-bit code
// quartet. XOR rotates each component through 0..7 twice per row, making
// 118 the unique best base. Project the identity to observe every weight
// individually, including consecutive exceptions and both signs.
void check_f11_code_quartets(const Dispatcher &disp) {
    constexpr const char *name = "f11_code_quartets";
    // A partial final tile wraps around to the first identity columns.
    constexpr uint32_t n = 512, capacity = n + 31;
    std::vector<fixtures::RoutedExpertWeights> weights(1);
    weights[0].gate_up.resize(2 * n * n);
    auto &w = weights[0].down;
    w.resize(n * n);
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t lane = (k / 4) % 8, block = k / 32;
            const uint32_t quartet = (r * 8 + lane) ^ ((block % 8) * 0x249u);
            const uint32_t code = (quartet >> (3 * (k % 4))) & 7u;
            const uint32_t exp = code == 7 ? 127 + (k + r) % 5 : 118 + code;
            const uint32_t raw = (r * 37 + k * 13) & 255u;
            w[r * n + k] = ((raw & 128u) << 8) | (exp << 7) | (raw & 127u);
        }
    }
    fixtures::PackedRoutedExperts packed;
    DeviceExperts loaded;
    ComputeError err;
    if (!fixtures::pack_routed_experts(weights, n, n, 37, packed))
        return fail(name, "F11 encode failed");
    if (!load_f11(disp, packed, RoutedShape{n, n}, {0}, F11Placement{}, loaded, err))
        return fail(name, err.format());
    const auto &a = loaded.slots[0].down;
    DeviceBuffer x, y16, y32;
    if (!disp.alloc_shared(2 * capacity * n, x, err) || !disp.alloc_shared(2 * capacity * n, y16, err) ||
        !disp.alloc_shared(4 * capacity * n, y32, err))
        return fail(name, err.format());
    memset(x.contents(), 0, x.bytes());
    for (uint32_t i = 0; i < capacity; ++i)
        static_cast<uint16_t *>(x.contents())[i * n + i % n] = 0x3f80u;
    ProjectionView v{};
    v.rows = v.k = n;
    v.layout = a.layout;
    v.weights = a.weights_slice;
    v.exceptions = a.exceptions_slice;
    v.exception_mode = a.exception_mode;
    v.exception_base = a.exception_base;
    v.exception_length = a.exception_length;
    v.output_flags = kOutputBf16 | kOutputF32;
    const ProjectionBuffers bufs{a.weights, a.exceptions, &x, &y16, &y32};
    for (uint32_t width : kGemvMcWidths) {
        if (is_fine_mc_width(width) && !disp.has_fine_mc_widths()) continue;
        const uint32_t cols = (n + width - 1) / width * width;
        memset(y16.contents(), kCanary, y16.bytes());
        memset(y32.contents(), kCanary, y32.bytes());
        CommandBatch batch;
        GemvTiming timing;
        if (!disp.begin_batch(batch, err))
            return fail(name, err.format());
        for (uint32_t k = 0; k < n; k += width) {
            v.input = x.slice(2 * k * n, 2 * width * n);
            v.output_bf16 = y16.slice(2 * k * n, 2 * width * n);
            v.output_f32 = y32.slice(4 * k * n, 4 * width * n);
            if (!disp.encode_gemv_mc(batch, {v, width}, bufs, err))
                return fail(name, err.format());
        }
        if (!disp.commit(batch, err) || !disp.wait(batch, timing, err))
            return fail(name, err.format());
        ++g_submissions;
        const auto *bf16 = static_cast<const uint16_t *>(y16.contents());
        const auto *fp32 = static_cast<const uint32_t *>(y32.contents());
        for (uint32_t k = 0; k < cols; ++k) {
            for (uint32_t r = 0; r < n; ++r) {
                const uint32_t bits = w[r * n + k % n];
                if (bf16[k * n + r] != bits || fp32[k * n + r] != (bits << 16))
                    return fail(name, "weight mismatch at width " + std::to_string(width) + ", row " +
                                          std::to_string(r) + ", K " + std::to_string(k));
            }
        }
    }
}

// Rounding can hide a change in the reduction tree. Compare both outputs
// against independent one-column dispatches and include the stride gaps.
void check_mc_projection(const Dispatcher &disp, const ReadyProjection &a, int rows, int k) {
    constexpr const char *name = "mc_projection";
    const bool reuse = a.layout == WeightLayout::kF11K ? disp.has_f11_panels()
                                                       : disp.has_bf16_panels() && rows != kSharedGateRows;
    const uint32_t cols = reuse ? Dispatcher::kMaxPanelColumns : 32;
    const uint64_t sx = 2ull * k + 16, sy = 2ull * rows + 6, sf = 4ull * rows + 20;
    const uint64_t plane = cols * (sy + sf);
    ComputeError err;
    DeviceBuffer x, y;
    if (!disp.alloc_shared(cols * sx, x, err) || !disp.alloc_shared(2 * plane, y, err))
        return fail(name, err.format());
    memset(y.contents(), kCanary, y.bytes());
    memset(x.contents(), kCanary, x.bytes());
    for (uint32_t c = 0; c < cols; ++c) {
        auto input = make_dense_bf16_vec(k, 0x356100ull + c, 0.125f);
        if (c == 0) {
            constexpr uint16_t tiny[] = {0, 0x8000, 1, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080};
            for (size_t i = 0; i < input.size(); ++i) input[i] = tiny[i % 8];
        }
        memcpy(bytes_of(x) + c * sx, input.data(), 2ull * k);
    }
    const ProjectionBuffers bufs{a.weights, a.exceptions, &x, &y, &y};
    CommandBatch batch;
    GemvTiming timing;
    if (!disp.begin_batch(batch, err)) return fail(name, err.format());
    auto view = [&](uint32_t c, uint32_t n, uint64_t at) {
        ProjectionView v{};
        v.k = k;
        v.rows = rows;
        v.layout = a.layout;
        v.weights = a.weights_slice;
        v.exceptions = a.exceptions_slice;
        v.exception_mode = a.exception_mode;
        v.exception_base = a.exception_base;
        v.exception_length = a.exception_length;
        v.input = x.slice(c * sx, n * sx);
        v.output_flags = kOutputBf16 | kOutputF32;
        v.output_bf16 = y.slice(at + c * sy, n * sy);
        v.output_f32 = y.slice(at + cols * sy + c * sf, n * sf);
        return v;
    };
    for (uint32_t c = 0; c < cols; ++c)
        if (!disp.encode_gemv(batch, view(c, 1, 0), bufs, kF11ControlVariant, err)) return fail(name, err.format());
    if (!disp.commit(batch, err) || !disp.wait(batch, timing, err)) return fail(name, err.format());
    ++g_submissions;
    DeviceBuffer panels;
    const uint64_t capacity = 2ull * (rows + cols) * k;
    if (reuse && !disp.alloc_shared(capacity + 16, panels, err)) return fail(name, err.format());
    auto encode = [&](uint32_t n, const DeviceBuffer &scratch) {
        const auto v = view(0, n, &scratch == &y ? 0 : plane);
        GemvBatchMcView group{n, 1, rows, k, v.output_flags, v.layout, v.exceptions, &v, sx, sy, sf};
        return disp.encode_gemv_batch_mc(batch, group, &bufs, err, &scratch);
    };
    for (uint32_t n : {2u, 4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 24u, 28u, 32u, 96u, 320u, 512u}) {
        if (n > cols) break;
        if (is_fine_mc_width(n) && !disp.has_fine_mc_widths()) continue;
        if (n > 32) memset(panels.contents(), kCanary, panels.bytes());
        if (!disp.begin_batch(batch, err)) return fail(name, err.format());
        const bool ok = n > 32 ? encode(n, panels)
                               : disp.encode_gemv_mc(batch, {view(0, n, plane), n, sx, sy, sf}, bufs, err);
        if (!ok || !disp.commit(batch, err) || !disp.wait(batch, timing, err)) return fail(name, err.format());
        ++g_submissions;
        if (n > 32) {
            const uint64_t end = 2ull * (rows + n) * k;
            CHECK(timing.dispatches == 2 && all_bytes(bytes_of(panels) + end, panels.bytes() - end, kCanary),
                  name, "panel dispatch count or scratch overrun");
        }
        const uint8_t *ref = bytes_of(y), *got = ref + plane;
        CHECK(!memcmp(ref, got, n * sy) && !memcmp(ref + cols * sy, got + cols * sy, n * sf) &&
              all_bytes(got + n * sy, (cols - n) * sy, kCanary) &&
              all_bytes(got + cols * sy + n * sf, (cols - n) * sf, kCanary),
              name, "FP32, BF16 or stride gap differs at width " + std::to_string(n));
        memset(bytes_of(y) + plane, kCanary, plane);
    }
    if (!reuse) return;
    if (disp.has_bf16_panels()) {
        // Exercise the full descriptor table and both pipelined widths.
        // Each slot uses distinct columns, including nonzero stride gaps.
        ProjectionView slots[Dispatcher::kMaxMcBatch];
        ProjectionBuffers buffers[Dispatcher::kMaxMcBatch];
        for (uint32_t width : {2u, 24u, 32u}) {
            const uint32_t count = std::min(Dispatcher::kMaxMcBatch, cols / width);
            for (uint32_t i = 0; i < count; ++i) {
                slots[i] = view(width * i, width, plane);
                buffers[i] = bufs;
            }
            GemvBatchMcView group{width, count, rows, k, slots[0].output_flags, a.layout, slots[0].exceptions,
                                  slots, sx,    sy,   sf};
            memset(bytes_of(y) + plane, kCanary, plane);
            if (!disp.begin_batch(batch, err) || !disp.encode_gemv_batch_mc(batch, group, buffers, err) ||
                !disp.commit(batch, err) || !disp.wait(batch, timing, err))
                return fail(name, err.format());
            ++g_submissions;
            const uint8_t *ref = bytes_of(y), *got = ref + plane;
            const uint32_t used = width * count;
            CHECK(timing.dispatches == 1 && !memcmp(ref, got, used * sy) &&
                      !memcmp(ref + cols * sy, got + cols * sy, used * sf) &&
                      all_bytes(got + used * sy, (cols - used) * sy, kCanary) &&
                      all_bytes(got + cols * sy + used * sf, (cols - used) * sf, kCanary),
                  name, "multi-column batch mismatch at width " + std::to_string(width));
            group.count = Dispatcher::kMaxMcBatch + 1;
            CHECK(disp.begin_batch(batch, err) && !disp.encode_gemv_batch_mc(batch, group, buffers, err) &&
                      err.field == "batch" && !disp.commit(batch, err),
                  name, "oversized batch accepted");
            group.count = count;
            slots[count - 1].output_f32 = slots[0].output_f32;
            CHECK(disp.begin_batch(batch, err) && !disp.encode_gemv_batch_mc(batch, group, buffers, err) &&
                      err.field == "overlap" && !disp.commit(batch, err),
                  name, "overlapping final slot accepted");
        }
    }
    for (uint32_t n : {1u, 32u, 64u, 97u, 544u}) {
        CHECK(disp.begin_batch(batch, err) && !encode(n, panels) && err.field == "panels" &&
              !disp.commit(batch, err), name, "invalid panel width accepted");
    }
    DeviceBuffer short_scratch;
    if (!disp.alloc_shared(2ull * (rows + 96) * k - 16, short_scratch, err)) return fail(name, err.format());
    CHECK(disp.begin_batch(batch, err) && !encode(96, short_scratch) && err.field == "panels" &&
          !disp.commit(batch, err), name, "short panel scratch accepted");
    CHECK(disp.begin_batch(batch, err) && !encode(96, y) && err.field == "overlap" &&
          !disp.commit(batch, err), name, "panel scratch overlapping output accepted");
}

// Two route sets over twelve experts. With more than top_k experts active, run_moe_batch gathers
// the routed inputs into rows of their own. A column on its own has eight and reads its input
// directly, so those runs are the reference: a tile limit of one gathers too and would repeat a
// wrong gather.
void check_gathered_routes(const Dispatcher &disp, const DeviceLayer &layer, const ExpertSet &experts) {
    constexpr const char *name = "gathered_routes";
    constexpr auto model = kQwen4MoeSublayerShape.routed;
    const auto &slots = experts.f11_global.slots;
    // The experts of one set see 19 or 18 columns, those of both sets 37. All of them end in a
    // padded tile, and the rows pass the 256 that one part of the parallel copy takes.
    constexpr uint32_t cols = 37;
    const uint32_t rows = disp.has_intermediate_mc_widths() ? 4 * 24 + 4 * (32 + 6) + 4 * 24 : 4 * 32 + 4 * (32 + 8) + 4 * 32;
    constexpr uint64_t bytes = 2ull * model.hidden, gate_up = 4ull * model.inter;
    if (slots.size() < 12) return fail(name, "the fixture needs twelve experts");
    ComputeError err;
    DeviceBuffer input;
    if (!disp.alloc_shared(cols * bytes, input, err)) return fail(name, err.format());
    std::vector<RouteSelection> routes(cols);
    for (uint32_t c = 0; c < cols; ++c) {
        const auto column = make_dense_bf16_vec(model.hidden, 0x6a7e00ull + c, 0.125f);
        memcpy(bytes_of(input) + c * bytes, column.data(), bytes);
        routes[c].top_k = model.top_k;
        for (uint32_t r = 0; r < model.top_k; ++r) {
            routes[c].expert_ids[r] = slots[(c % 2 ? 4 : 0) + (r + c) % 8].expert_id;
            routes[c].weights[r] = 0.25f / static_cast<float>(r + 1);
        }
    }
    const auto run = [&](uint32_t first, uint32_t n, uint32_t limit, MoeBatchWorkspace &ws) {
        const std::vector<RouteSelection> recorded(routes.begin() + first, routes.begin() + first + n);
        const MoeBatchRequest req{&layer.router, &layer.shared, slots.data(), static_cast<uint32_t>(slots.size()),
                                  &input, input.slice(first * bytes, n * bytes), n, &recorded, limit};
        if (!run_moe_batch(disp, req, ws, err)) return false;
        g_submissions += ws.submissions;
        return true;
    };
    MoeBatchWorkspace wide, narrow;
    if (!run(0, cols, 32, wide) || !run(0, cols, 1, narrow)) return fail(name, err.format());
    CHECK(wide.active_experts == 12 && wide.grouped_rows == rows && narrow.active_experts == 12 &&
              narrow.grouped_rows == cols * model.top_k,
          name, "unexpected gather schedule");
    const auto routes_of = [](const MoeBatchWorkspace &ws) {
        return reinterpret_cast<const RouteResultDevice *>(bytes_of(ws.storage) + ws.routes.offset_bytes);
    };
    for (uint32_t c = 0; c < cols; ++c) {
        MoeBatchWorkspace alone;
        if (!run(c, 1, 32, alone)) return fail(name, err.format());
        CHECK(alone.active_experts == 8, name, "a single column must read its input directly");
        for (const MoeBatchWorkspace *ws : {&wide, &narrow}) {
            const std::string where = std::string(ws == &wide ? "tiles" : "single rows") + ", column " + std::to_string(c);
            CHECK(!memcmp(bytes_of(ws->storage) + ws->outputs.offset_bytes + c * bytes,
                          bytes_of(alone.storage) + alone.outputs.offset_bytes, bytes),
                  name, "output mismatch in " + where);
            for (uint32_t r = 0; r < model.top_k; ++r) {
                const uint32_t a = routes_of(*ws)[c].slot_indices[r], b = routes_of(alone)[0].slot_indices[r];
                if (a >= ws->grouped_rows || b >= alone.grouped_rows ||
                    memcmp(bytes_of(ws->storage) + ws->routed_gu.offset_bytes + a * gate_up,
                           bytes_of(alone.storage) + alone.routed_gu.offset_bytes + b * gate_up, gate_up))
                    return fail(name, "gate/up mismatch in " + where + ", rank " + std::to_string(r));
            }
        }
    }
}

void check_resident_paths(const Dispatcher &disp, const DeviceLayer &layer, ExpertSet &experts,
                          const std::vector<uint16_t> &x, const SublayerRun &ref) {
    constexpr const char *name = "resident_paths";
    const auto &slots = experts.f11_global.slots;
    const auto &shape = kQwen4MoeSublayerShape;
    const uint64_t bytes = x.size() * sizeof(uint16_t);
    DeviceBuffer input, temp;
    ComputeError err;
    MoeSublayerLayout layout;
    if (!moe_sublayer_layout(shape, kMoeTraceNone, layout, err) ||
        !disp.alloc_shared(bytes, input, err) ||
        !disp.alloc_shared(layout.total_bytes + bytes + sizeof(RouteResultDevice), temp, err))
        return fail(name, err.format());
    memcpy(input.contents(), x.data(), bytes);
    const auto n = static_cast<uint32_t>(slots.size());
    MoeBatchRequest req{&layer.router, &layer.shared, slots.data(), n, &input, input.slice(0, bytes), 1};
    MoeBatchWorkspace ws;
    if (!run_moe_batch(disp, req, ws, err)) return fail(name, err.format());
    g_submissions += 2;
    CHECK(ws.active_experts == 8 && ws.grouped_rows == (disp.has_bf16_panels() ? 8u : 16u) &&
          ws.submissions == 2 &&
          !memcmp(bytes_of(ws.storage) + ws.outputs.offset_bytes, ref.out.data(), bytes), name, "singleton batch mismatch");
    std::vector<RouteSelection> recorded{ref.selected};
    req.trace_routes = &recorded;
    if (!run_moe_batch(disp, req, ws, err)) return fail(name, err.format());
    ++g_submissions;
    CHECK(ws.grouped_rows == 8 && ws.expert_tiles == 8 && ws.dispatches == 9 && ws.submissions == 1 &&
          !memcmp(bytes_of(ws.storage) + ws.outputs.offset_bytes, ref.out.data(), bytes), name, "single-row trace");
    auto rejected = [&]() {
        return !run_moe_batch(disp, req, ws, err) && err.field == "moe_batch" &&
               !ws.outputs.length_bytes && !ws.routes.length_bytes && !ws.logits.length_bytes && !ws.dispatches;
    };
    for (uint32_t limit : {0u, 3u, 64u}) {
        req.expert_tile_limit = limit;
        CHECK(rejected(), name, "bad tile limit accepted");
    }
    req.expert_tile_limit = 32;
    recorded[0].weights[0] = std::numeric_limits<float>::infinity();
    CHECK(rejected(), name, "nonfinite trace weight accepted");
    recorded[0] = ref.selected;
    recorded[0].expert_ids[0] = recorded[0].expert_ids[1];
    CHECK(rejected(), name, "repeated trace expert accepted");
    recorded[0].expert_ids[0] = shape.routed.num_experts;
    CHECK(rejected(), name, "out-of-range trace expert accepted");
    recorded[0] = ref.selected;
    --recorded[0].top_k;
    CHECK(rejected(), name, "short trace route accepted");
    recorded.clear();
    CHECK(rejected(), name, "short trace batch accepted");
    req.trace_routes = nullptr;
    // Exercise the second selection chunk, including an error in its last row.
    DeviceBuffer many;
    constexpr uint32_t columns = 65, long_run = 512 + 89;
    if (!disp.alloc_shared(bytes * long_run, many, err)) return fail(name, err.format());
    auto *inputs = static_cast<uint16_t *>(many.contents());
    for (uint32_t c = 0; c < long_run; ++c) memcpy(inputs + c * x.size(), x.data(), bytes);
    req.input = &many;
    // Identical inputs select the same eight experts. Each reads directly
    // from a full tile followed by a tail that need not divide 32.
    struct Tail {
        uint32_t real, rounded;
    };
    for (const Tail tail : {Tail{5, 6}, Tail{9, 12}, Tail{17, 24}, Tail{25, 32}}) {
        req.columns = 32 + tail.real;
        req.inputs = many.slice(0, bytes * req.columns);
        if (!run_moe_batch(disp, req, ws, err)) return fail(name, err.format());
        g_submissions += 2;
        CHECK(ws.active_experts == 8 && ws.expert_tiles == 16 && ws.grouped_rows == 8 * (32 + tail.rounded),
              name, "unexpected direct tail schedule");
        for (uint32_t c = 0; c < req.columns; ++c)
            CHECK(!memcmp(bytes_of(ws.storage) + ws.outputs.offset_bytes + c * bytes, ref.out.data(), bytes),
                  name, "direct tail output mismatch");
    }
    CHECK(!ws.panels.valid(), name, "short tiles allocated panel scratch");
    if (disp.has_f11_panels()) {
        // One full panel leaves exactly one standalone tail. Check both
        // scheduling and rank-preserving outputs with current and older shaders.
        const bool fine = disp.has_fine_mc_widths();
        struct PanelTail {
            uint32_t real, older, current;
        };
        for (const auto tail : {PanelTail{9, 12, 10}, PanelTail{13, 16, 14}, PanelTail{17, 24, 20}, PanelTail{25, 32, 28}}) {
            req.columns = 512 + tail.real;
            req.inputs = many.slice(0, bytes * req.columns);
            if (!run_moe_batch(disp, req, ws, err)) return fail(name, err.format());
            g_submissions += ws.submissions;
            CHECK(ws.expert_tiles == 8 * 17 && ws.grouped_rows == 8 * (512 + (fine ? tail.current : tail.older)) &&
                  ws.submissions == 2, name, "unexpected dynamic panel tail");
            for (uint32_t c = 0; c < req.columns; ++c)
                CHECK(!memcmp(bytes_of(ws.storage) + ws.outputs.offset_bytes + c * bytes, ref.out.data(), bytes),
                      name, "dynamic panel tail output mismatch");
        }
        // Fixed routes put each expert through a panel and a narrow tail.
        // Distinct columns make accidental permutations visible at either stage.
        constexpr uint32_t mixed = 96 + 8;
        for (uint32_t c = 0; c < mixed; ++c) {
            const auto column = make_dense_bf16_vec(shape.routed.hidden, 0x561200ull + c, 0.125f);
            memcpy(inputs + c * x.size(), column.data(), bytes);
        }
        MoeBatchWorkspace single;
        auto run_prefix = [&](uint32_t cols, uint32_t limit, MoeBatchWorkspace &out) {
            recorded.assign(cols, ref.selected);
            auto prefix = req;
            prefix.columns = cols;
            prefix.inputs = many.slice(0, bytes * cols);
            prefix.trace_routes = &recorded;
            prefix.expert_tile_limit = limit;
            if (!run_moe_batch(disp, prefix, out, err)) return false;
            g_submissions += out.submissions;
            return true;
        };
        if (!run_prefix(mixed, 1, single)) return fail(name, err.format());
        const auto *oracle =
            reinterpret_cast<const RouteResultDevice *>(bytes_of(single.storage) + single.routes.offset_bytes);
        for (uint32_t tail : {2u, 4u, 5u, 8u}) {
            const uint32_t cols = 96 + tail, width = tail == 5 ? 6 : tail;
            if (!run_prefix(cols, 32, ws)) return fail(name, err.format());
            CHECK(ws.expert_tiles == 8 * 4 && ws.grouped_rows == 8 * (96 + width) && ws.dispatches == 7 + 4 * 8 + 2,
                  name, "panel and narrow tail accounting");
            CHECK(!memcmp(bytes_of(ws.storage) + ws.outputs.offset_bytes,
                          bytes_of(single.storage) + single.outputs.offset_bytes, cols * bytes),
                  name, "panel and narrow tail output mismatch");
            const auto *map =
                reinterpret_cast<const RouteResultDevice *>(bytes_of(ws.storage) + ws.routes.offset_bytes);
            for (uint32_t c = 0; c < cols; ++c) {
                for (uint32_t r = 0; r < shape.routed.top_k; ++r) {
                    const uint32_t a = map[c].slot_indices[r], b = oracle[c].slot_indices[r];
                    auto same = [&](BufferSlice got, BufferSlice expected, uint64_t stride) {
                        return (a + 1ull) * stride <= got.length_bytes &&
                               (b + 1ull) * stride <= expected.length_bytes &&
                               !memcmp(bytes_of(ws.storage) + got.offset_bytes + a * stride,
                                       bytes_of(single.storage) + expected.offset_bytes + b * stride, stride);
                    };
                    if (!same(ws.routed_gu, single.routed_gu, 4ull * shape.routed.inter) ||
                        !same(ws.routed_down, single.routed_down, bytes))
                        return fail(name, "panel and narrow tail projection mismatch");
                }
            }
        }
        for (uint32_t c = 0; c < mixed; ++c) memcpy(inputs + c * x.size(), x.data(), bytes);
        // A maximum run followed by three tiles, the last with seven padded columns.
        req.inputs = many.slice(0, many.bytes());
        req.columns = long_run;
        if (!run_moe_batch(disp, req, ws, err)) return fail(name, err.format());
        g_submissions += 2;
        CHECK(ws.expert_tiles == 8 * 19 && ws.grouped_rows == 8 * 608 && ws.panels.bytes() == 6 * 1024 * 1024 &&
              ws.dispatches == 4 * 3 + 3 + 4 * 8 * 2, name, "panel run accounting");
        for (uint32_t c = 0; c < long_run; ++c)
            CHECK(!memcmp(bytes_of(ws.storage) + ws.outputs.offset_bytes + c * bytes, ref.out.data(), bytes),
                  name, "panel split output mismatch");
    }
    req.inputs = many.slice(0, bytes * columns);
    req.columns = columns;
    if (!run_moe_batch(disp, req, ws, err)) return fail(name, err.format());
    g_submissions += 2;
    for (uint32_t c = 0; c < columns; ++c)
        CHECK(!memcmp(bytes_of(ws.storage) + ws.outputs.offset_bytes + c * bytes, ref.out.data(), bytes),
              name, "multi-chunk selection mismatch");
    inputs[(columns - 1) * x.size()] = 0x7fc0u;
    CHECK(!run_moe_batch(disp, req, ws, err) && err.field == "logits" &&
          !ws.routes.length_bytes && !ws.outputs.length_bytes, name, "late nonfinite row accepted");
    ++g_submissions;
    req.input = &input;
    req.inputs = input.slice(0, bytes);
    req.columns = 0;
    CHECK(!run_moe_batch(disp, req, ws, err) && !ws.outputs.length_bytes, name, "empty batch retained output");
    req.columns = 1;
    auto missing = slots;
    uint32_t absent = 0;
    while (std::any_of(slots.begin(), slots.end(), [&](const auto &s) { return s.expert_id == absent; })) ++absent;
    for (auto &s : missing) {
        if (s.expert_id == ref.selected.expert_ids[0]) s.expert_id = absent;
    }
    req.slots = missing.data();
    CHECK(!run_moe_batch(disp, req, ws, err) && err.field == "moe_batch" && !ws.outputs.length_bytes,
          name, "missing expert accepted by grouped path");
    ++g_submissions;  // The shared projections and router finished before the residency check.
    MoeSublayerFusedRequest f{};
    f.shape = shape;
    f.router = req.router;
    f.shared = req.shared;
    f.input = &input;
    f.input_slice = req.inputs;
    f.slots = slots.data();
    f.slot_count = n;
    f.output = f.scratch = f.routes_buf = &temp;
    f.scratch_slice = temp.slice(0, layout.total_bytes);
    f.output_slice = temp.slice(layout.total_bytes, bytes);
    f.routes_slice = temp.slice(layout.total_bytes + bytes, sizeof(RouteResultDevice));
    CommandBatch b;
    GemvTiming t;
    if (!disp.begin_batch(b, err) || !encode_moe_sublayer_fused(disp, b, f, err) ||
        !disp.commit(b, err) || !disp.wait(b, t, err)) return fail(name, err.format());
    ++g_submissions;
    CHECK(t.dispatches == 10 && !memcmp(bytes_of(temp) + f.output_slice.offset_bytes, ref.out.data(), bytes),
          name, "fused output or dispatch count mismatch");

    MoeWeightCache weights;
    f.weight_cache = &weights;
    for (unsigned i = 0; i < 2; ++i) {
        if (!disp.begin_batch(b, err) || !encode_moe_sublayer_fused(disp, b, f, err) ||
            !disp.commit(b, err) || !disp.wait(b, t, err)) return fail(name, err.format());
        ++g_submissions;
        CHECK(weights.gate_up.hits() == i && weights.down.hits() == i &&
              !memcmp(bytes_of(temp) + f.output_slice.offset_bytes, ref.out.data(), bytes),
              name, "cold or cached resident projection mismatch");
    }
    // A checked first slot must never authorize an unchecked later descriptor.
    auto bad = slots;
    const auto refused = [&](const char *field) {
        f.slots = bad.data();
        if (!disp.begin_batch(b, err) || encode_moe_sublayer_fused(disp, b, f, err) || err.field != field)
            return false;
        return !disp.commit(b, err) && !b.in_flight();
    };
    bad.back().down.weights_slice.buffer_id = input.id();
    CHECK(refused("weights"), name, "foreign final weight allocation accepted");
    bad.back() = slots.back();
    ++bad.back().gate_up.weights_slice.buffer_bytes;
    CHECK(refused("weights"), name, "forged weight allocation size accepted");
    bad.back() = slots.back();
    --bad.back().down.weights_slice.length_bytes;
    CHECK(refused("weights"), name, "short final weight slice accepted");
    bad.back() = slots.back();
    ++bad.back().down.exception_base;
    CHECK(refused("f11_binding"), name, "wrong final exception binding accepted");

    f.slots = slots.data();
    const auto &last = slots.back().down;
    auto &slab = experts.f11_global.buffers.back();
    const F11KBinding binding{last.weights_slice.offset_bytes, shape.routed.hidden, shape.routed.inter,
                              last.exception_base, last.exception_length};
    if (last.weights != &slab || !disp.begin_batch(b, err) || !encode_moe_sublayer_fused(disp, b, f, err) ||
        !disp.bind_f11_k_block(slab, binding, err)) return fail(name, "rebind setup failed " + err.format());
    CHECK(!disp.commit(b, err) && err.field == "f11_binding", name, "replaced binding survived commit");
    const uint64_t old_hits = weights.down.hits();
    if (!disp.begin_batch(b, err) || !encode_moe_sublayer_fused(disp, b, f, err) || !disp.commit(b, err))
        return fail(name, err.format());
    CHECK(weights.down.hits() == old_hits, name, "rebind did not evict cached slab");
    CHECK(!disp.bind_f11_k_block(slab, binding, err) && err.field == "in_flight",
          name, "in-flight final weight slice was not protected");
    if (!disp.wait(b, t, err)) return fail(name, err.format());
    ++g_submissions;
    CHECK(!memcmp(bytes_of(temp) + f.output_slice.offset_bytes, ref.out.data(), bytes),
          name, "output after rebind mismatch");

    if (!disp.begin_batch(b, err) || !encode_moe_sublayer_fused(disp, b, f, err) || !disp.commit(b, err))
        return fail(name, err.format());
    CHECK(weights.down.hits() == old_hits + 1 && !disp.bind_f11_k_block(slab, binding, err) &&
          err.field == "in_flight", name, "cache hit lost protection of last slot");
    if (!disp.wait(b, t, err)) return fail(name, err.format());
    ++g_submissions;
    // A failed bind must invalidate both a cached hit already encoded
    // and a later attempt to reuse the same table.
    auto invalid = binding;
    ++invalid.exception_length;
    if (!disp.begin_batch(b, err) || !encode_moe_sublayer_fused(disp, b, f, err) ||
        disp.bind_f11_k_block(slab, invalid, err)) return fail(name, "failed bind setup");
    CHECK(!disp.commit(b, err) && err.field == "f11_binding", name, "failed bind survived commit");
    bad = slots;
    CHECK(refused("f11_binding"), name, "failed bind survived cache lookup");
    if (!disp.bind_f11_k_block(slab, binding, err)) return fail(name, err.format());

    // The down projection at the end of the exception list has only
    // full-scan slack. Its byte range stays identical across a check change.
    const auto end_slot = std::max_element(slots.begin(), slots.end(), [](const auto &a, const auto &b) {
        return a.down.exception_base + a.down.exception_length < b.down.exception_base + b.down.exception_length;
    });
    const auto &edge = end_slot->down;
    const F11KBinding tail{edge.weights_slice.offset_bytes, shape.routed.hidden, shape.routed.inter,
                           edge.exception_base, edge.exception_length};
    f.slots = slots.data();
    if (!disp.begin_batch(b, err) || !encode_moe_sublayer_fused(disp, b, f, err) ||
        !disp.bind_f11_k_block(slab, tail, F11KBlockCheck::kRecords, err)) return fail(name, err.format());
    CHECK(refused("exceptions"), name, "table bypassed guard after records-only bind");
    if (!disp.bind_f11_k_block(slab, tail, err)) return fail(name, err.format());

    f.slots = experts.bf16.slots.data();
    if (!disp.begin_batch(b, err) || !encode_moe_sublayer_fused(disp, b, f, err) ||
        !disp.commit(b, err) || !disp.wait(b, t, err)) return fail(name, err.format());
    ++g_submissions;
    CHECK(!memcmp(bytes_of(temp) + f.output_slice.offset_bytes, ref.out.data(), bytes),
          name, "resident BF16 output mismatch");

    f.slots = missing.data();
    if (!disp.begin_batch(b, err) || !encode_moe_sublayer_fused(disp, b, f, err)) return fail(name, err.format());
    f.slots = slots.data();
    if (!encode_moe_sublayer_fused(disp, b, f, err) || !disp.commit(b, err)) return fail(name, err.format());
    CHECK(!disp.wait(b, t, err) && err.field == "route", name, "later dispatch hid a missing expert");
    ++g_submissions;
    f.shared_f11_w_buf = &temp;
    CHECK(disp.begin_batch(b, err) && !encode_moe_sublayer_fused(disp, b, f, err) && err.field == "shared",
          name, "incomplete W blocks accepted");
}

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
        write_failure_report(header, json_path, runs_dir, report_name, "dispatcher_create", err.field,
                             redact.apply("Dispatcher::create failed: " + err.format()));
        return 1;
    }
    const Dispatcher &disp = *disp_ptr;
    std::vector<CaseReport> reports;
    const uint32_t kTraceAll = kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated;

    // 1. The combine kernel against the host reference: the hand-computed cases, dense vectors
    // under every set of outputs, and the sigmoid of every finite BF16 gate.
    uint32_t sigmoid_gates = 0;
    // Of the gates: those whose FP32 sigmoid was compared with the host's by distance, and those
    // where the host's sigmoid is an FP32 subnormal and the device gave +0.0 (judge_sigmoid).
    uint32_t sigmoid_measured = 0;
    uint32_t sigmoid_flushed = 0;
    uint32_t sigmoid_bf16_diffs = 0;
    // The gates judge_sigmoid takes, by class: both FP32 sigmoids normal, a host subnormal the
    // device kept nonzero, and both exactly zero; each with the largest distance in it. The
    // report's maximum is the first class's alone, as its rule says.
    struct SigmoidClass {
        uint32_t gates = 0;
        uint32_t max_ulp = 0;
    };
    SigmoidClass sig_both_normal, sig_host_subnormal_kept, sig_both_zero;
    // What the sweep gave where the host's sigmoid is an FP32 subnormal: the flush measurement
    // of section 2c classifies the same gates again and must agree.
    std::vector<std::pair<uint16_t, float>> sweep_host_subnormal;
    // The first gate whose sigmoid this device rounds to another BF16 word than the host, for
    // each cause apart: a normal sigmoid within the bound across a rounding boundary, and a
    // subnormal flushed to +0.0. A sigmoid judge_sigmoid refuses is an example of neither. A
    // device may have either, both or none.
    const uint32_t kNoGate = 0x10000u;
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
                const bool host_normal = (f32_bits(ref_sig) & 0x7f800000u) != 0u;
                const bool host_subnormal = !host_normal && f32_bits(ref_sig) != 0u;
                if (host_subnormal) sweep_host_subnormal.push_back({s, dev});
                switch (verdict) {
                    case SigmoidVerdict::kWithinBound: {
                        ++sigmoid_measured;
                        // judge_sigmoid takes a normal device value for a normal host one only.
                        SigmoidClass &c = host_normal ? sig_both_normal : host_subnormal ? sig_host_subnormal_kept : sig_both_zero;
                        ++c.gates;
                        c.max_ulp = std::max(c.max_ulp, ulp);
                        break;
                    }
                    case SigmoidVerdict::kFlushed:
                        ++sigmoid_flushed;
                        break;
                    case SigmoidVerdict::kWrong:
                        if (first_wrong_sig.empty()) first_wrong_sig = sigmoid_text(s, dev, ref_sig);
                        break;
                }
                if (f32_to_bf16_rne(dev) != f32_to_bf16_rne(ref_sig)) {
                    ++sigmoid_bf16_diffs;
                    if (verdict == SigmoidVerdict::kFlushed && flushed_rounds_apart_gate == kNoGate) {
                        flushed_rounds_apart_gate = b;
                    }
                    if (verdict == SigmoidVerdict::kWithinBound && host_normal && normal_rounds_apart_gate == kNoGate) {
                        normal_rounds_apart_gate = b;
                    }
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
    // Which of those runs their host comparison found no difference in: only those are tallied
    // against the unanchored reference (tally_unanchored).
    std::vector<bool> bf16_matched_host(scenarios.size(), false);

    // 1b. A sublayer on a gate of each kind the sweep above tells apart. The normal kind: the
    // first gate whose sigmoid this device rounds to another word than the host by a few ULP of
    // exp, or, on a device that has none, the first gate that sits at a rounding boundary on the
    // host, where both references then match the run. The flushed kind, when the device has
    // one: a subnormal sigmoid it gives as zero. Neither stands in for the other.
    // What the case ran, for the report: whether the fixture was there, the gates it chose, and
    // which of their sublayers went through every comparison.
    const bool gate_sublayers_fixture = small_ready;
    uint32_t gate_sublayer_normal = kNoGate, gate_sublayer_flushed = kNoGate;
    bool gate_sublayer_normal_done = false, gate_sublayer_flushed_done = false;
    {
        const int before = g_failures;
        const char *tag = "sigmoid_normal_and_flushed_gates";
        const fixtures::BoundaryGate near = fixtures::find_boundary_gate(kExpMaxUlp);
        CHECK(near.found, "sigmoid_normal_gate", "no gate has a sigmoid within the exp bound of a rounding boundary");
        const bool normal_apart = normal_rounds_apart_gate != kNoGate;
        gate_sublayer_normal = normal_apart ? normal_rounds_apart_gate : (near.found ? near.gate : kNoGate);
        gate_sublayer_flushed = flushed_rounds_apart_gate;
        // Without the fixture nothing runs: the case says so instead of passing on nothing.
        if (!small_ready) fail(tag, "the small fixture is not available: the gate sublayers did not run");
        if (small_ready && gate_sublayer_normal != kNoGate) {
            gate_sublayer_normal_done = expect_boundary_gate_sublayer(
                disp, "sigmoid_normal_gate", small, routers[0], shareds[0], set.weights, set.bf16.slots, x_small,
                static_cast<uint16_t>(gate_sublayer_normal), normal_apart, false);
            CHECK(gate_sublayer_normal_done, tag, "the normal gate's sublayer did not complete its comparisons");
        }
        if (small_ready && gate_sublayer_flushed != kNoGate) {
            gate_sublayer_flushed_done = expect_boundary_gate_sublayer(
                disp, "sigmoid_flushed_gate", small, routers[0], shareds[0], set.weights, set.bf16.slots, x_small,
                static_cast<uint16_t>(gate_sublayer_flushed), true, true);
            CHECK(gate_sublayer_flushed_done, tag, "the flushed gate's sublayer did not complete its comparisons");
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
            expect_resolved(tag + "_bf16", bf16, set.bf16.slots, WeightLayout::kBf16RowMajor, ExceptionBindingMode::kNone,
                            kF11ControlVariant, kF11ControlVariant);
            CHECK(same_routes(bf16.routes, bf16.selected, 8), tag.c_str(), "the routes used are not the ones selected");
            // run.routes is a copy of the selection: what was encoded is the plan's.
            expect_encoded_routes(tag + "_bf16", bf16, bf16.selected);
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
            bf16_matched_host[si] = expect_host(tag, bf16, ref);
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
                expect_resolved(tag + "_" + cfg.name, f11, cfg.experts->slots, WeightLayout::kF11K, cfg.mode, cfg.gate_up,
                                cfg.down);
                f.trace_flags = kMoeTraceNone;
                const SublayerRun f11_plain = run_sublayer(disp, tag + "_" + cfg.name + "_plain", small, *layers[si], f, x_small);
                expect_same(tag, std::string("F11 ") + cfg.name + " without trace", bf16, f11_plain, {}, kBf16Stages);
                expect_same_routing(tag, std::string("F11 ") + cfg.name + " without trace", f11, f11_plain, 8);
                // The run was on F11 slots bound as the configuration says, not on a fallback.
                if (f11.ok) {
                    expect_ranks_on(tag + "_" + cfg.name, disp, small, layers[si]->shared, cfg.experts->slots, f11.routes,
                                    WeightLayout::kF11K,
                                    cfg.experts == &set.f11_bounded ? ExceptionBindingMode::kBoundedWindow
                                                                    : ExceptionBindingMode::kGlobalList);
                }
            }
        }
        // Another input changes the routes, their weights, the gate and every stage after them.
        // The layer is the flat scenario's router, whose noise alone orders the experts, so the
        // input decides which eight are routed, and the shared expert of tie_inside, whose gate
        // of about 0.5 leaves the sigmoid far from 0 and 1. Two host references computed apart
        // from the device show that each of these differs between the two inputs, so a run that
        // kept the first input's routes, weights, gate or shared stages is told apart.
        if (small_ready) {
            const char *tag = "recomputed_other_input";
            const size_t router_of = 3, shared_of = 2;  // flat, tie_inside
            const std::vector<uint16_t> *inputs[2] = {&x_small, &x_small_2};
            fixtures::SublayerReference host[2];
            bool premises = true;
            for (int i = 0; i < 2; ++i) {
                premises = premises && fixtures::moe_sublayer_ref(small, routers[router_of], shareds[shared_of], set.weights,
                                                                  inputs[i]->data(), nullptr, host[i]);
            }
            CHECK(premises, tag, "the host references of the two inputs failed");
            if (premises) {
                std::vector<uint32_t> ids[2];
                for (int i = 0; i < 2; ++i) {
                    ids[i].assign(host[i].routes.expert_ids, host[i].routes.expert_ids + 8);
                    std::sort(ids[i].begin(), ids[i].end());
                }
                const auto unsaturated = [](float sig) { return sig > 0.0625f && sig < 0.9375f; };
                CHECK(ids[0] != ids[1], tag, "premise: the two inputs route the same experts: " + ids_text(ids[0].data(), 8));
                CHECK(rounded_weights_differ(host[0].routes, host[1].routes, 8), tag,
                      "premise: the two inputs' weights round to the same BF16 words");
                CHECK(host[0].gate_bf16 != host[1].gate_bf16 && unsaturated(host[0].sig_f32) && unsaturated(host[1].sig_f32),
                      tag, "premise: the gates are the same, or a sigmoid is saturated");
                CHECK(host[0].shared_down_bf16 != host[1].shared_down_bf16, tag,
                      "premise: the two inputs give the same shared expert output");
            }
            DeviceLayer varied;
            const bool loaded = load_layer(disp, small, routers[router_of], shareds[shared_of], varied, err);
            CHECK(loaded, tag, err.format());
            RunSpec spec;
            spec.slots = &set.bf16.slots;
            spec.trace_flags = kTraceAll;
            SublayerRun runs[2];
            for (int i = 0; loaded && i < 2; ++i) {
                runs[i] = run_sublayer(disp, std::string(tag) + "_bf16_input" + std::to_string(i), small, varied, spec, *inputs[i]);
                if (!runs[i].ok) continue;
                const float dev_sig = fixtures::traced_sig_f32(runs[i]);
                fixtures::SublayerReference ref;
                const bool ref_ok = fixtures::moe_sublayer_ref(small, routers[router_of], shareds[shared_of], set.weights,
                                                               inputs[i]->data(), nullptr, ref, &dev_sig);
                CHECK(ref_ok, tag, "reference failed");
                if (!ref_ok) continue;
                CHECK(same_routes(runs[i].selected, ref.routes, 8), tag,
                      "routes from the device's logits are " + ids_text(runs[i].selected.expert_ids, 8) + ", the host's " +
                          ids_text(ref.routes.expert_ids, 8));
                expect_encoded_routes(tag, runs[i], runs[i].selected);
                if (expect_host(tag, runs[i], ref)) tally_unanchored(runs[i]);
            }
            if (runs[0].ok && runs[1].ok) {
                std::string where;
                for (const char *stage : {"logits_bf16", "shared_down_bf16", "shared_gate_bf16", "out"}) {
                    CHECK(first_difference(runs[0], runs[1], {}, {stage}, where), tag,
                          std::string("the two inputs left the same ") + stage);
                }
                spec.slots = &set.f11_global.slots;
                expect_same(tag, "F11 against the BF16 path",
                            runs[1], run_sublayer(disp, tag, small, varied, spec, x_small_2));
            }
        }
        // The scenarios' BF16 runs above were compared with references anchored at their own
        // sigmoid: what the host's sigmoid alone would have given is counted for the report, of
        // the runs that comparison found no difference in. One it found a difference in may hold
        // a wrong shared value, from which tally_unanchored would recompute a matching output.
        for (size_t si = 0; si < kMissing; ++si) {
            if (bf16_runs[si].ok && bf16_matched_host[si]) tally_unanchored(bf16_runs[si]);
        }
        reports.push_back({"sublayer_recomputed_routes", g_failures == before});
    }

    // 2a. Every dispatch of a whole sublayer on its own, on BF16 slots and on F11 slots bound
    // as windows: each writes its own slices and nothing else (expect_dispatch_writes).
    {
        const int before = g_failures;
        const char *tag = "dispatch_writes";
        if (small_ready && bf16_runs[0].ok) {
            RunSpec bf16_spec;
            bf16_spec.slots = &set.bf16.slots;
            bf16_spec.trace_flags = kTraceAll;
            expect_dispatch_writes(disp, std::string(tag) + "_bf16", small, *layers[0], bf16_spec, x_small, bf16_runs[0]);
            RunSpec f11_spec = bf16_spec;
            f11_spec.slots = &configs[1].experts->slots;
            f11_spec.gate_up_variant = configs[1].gate_up;
            f11_spec.down_variant = configs[1].down;
            const SublayerRun f11 = run_sublayer(disp, std::string(tag) + "_f11", small, *layers[0], f11_spec, x_small);
            expect_dispatch_writes(disp, std::string(tag) + "_f11", small, *layers[0], f11_spec, x_small, f11);
        } else {
            fail(tag, "no clean BF16 run of the first scenario to take the dispatches from");
        }
        reports.push_back({"sublayer_dispatch_writes", g_failures == before});
    }

    {
        const int before = g_failures;
        // The first route in tie_at_cut has a nonzero ID, so a missing expert cannot look correct.
        if (small_ready && bf16_runs[1].ok) {
            RunSpec spec;
            spec.slots = &set.f11_global.slots;
            spec.gate_up_variant = {F11DecodeKind::kDec4Words, 0u};
            spec.down_variant = {F11DecodeKind::kDec4Bytes, 0u};
            spec.trace_flags = kTraceAll;
            const auto clean = run_sublayer(disp, "faults", small, *layers[1], spec, x_small, &bf16_runs[1]);
            expect_same("faults", "candidate after probes", bf16_runs[1], clean);
        } else {
            fail("faults", "no clean BF16 reference");
        }
        reports.push_back({"sublayer_faults", g_failures == before});
    }

    // 2b. A gate whose sigmoid the device rounds to another BF16 word than the host: a few ULP
    // of exp at a rounding boundary, or a subnormal sigmoid the device flushes to zero. The
    // gated vector and the output follow the device's word, so the reference anchored at the
    // device's sigmoid matches the run and the unanchored one differs from it at the gated
    // vector. The gate is the first one the sweep above found to round apart with a normal
    // sigmoid within the bound (a flushed one is reported apart). On a device that rounds every
    // normal sigmoid as the host does, it is the first gate near a boundary on the host, and both
    // references match.
    bool boundary_gate_rounds_apart = false;
    // Whether the BF16 run and its references were there to tell how the sigmoid rounds.
    bool boundary_rounds_measured = false;
    uint16_t boundary_gate = 0;
    // The FP32 sigmoid of that gate for the report: the host's, the combine kernel's on its own
    // and the sublayer's. The last two are there once they were measured.
    uint32_t boundary_sig_host = 0, boundary_sig_alone = 0, boundary_sig_composed = 0;
    bool boundary_alone_measured = false, boundary_composed_measured = false;
    // The output element that shows the gate's rounding in the final result.
    bool controlled_ran = false;
    // Whether the element was under control: a shared value of 1.0 and a routed sum of +0.0.
    bool controlled_held = false;
    uint16_t controlled_out = 0, controlled_out_unanchored = 0;
    {
        const int before = g_failures;
        const char *tag = "sigmoid_boundary_gate";
        const fixtures::BoundaryGate near = fixtures::find_boundary_gate(kExpMaxUlp);
        CHECK(near.found, tag, "no gate has a sigmoid within the exp bound of a rounding boundary");
        boundary_gate =
            normal_rounds_apart_gate != kNoGate ? static_cast<uint16_t>(normal_rounds_apart_gate) : near.gate;
        // The host's sigmoid of the gate by the formula itself, not through the reference.
        const float host_sig = 1.0f / (1.0f + std::exp(-bf16_to_f32(boundary_gate)));
        boundary_sig_host = f32_bits(host_sig);
        // The combine kernel on its own, as in the sweep, with its FP32 sigmoid kept.
        std::vector<float> alone;
        boundary_alone_measured = standalone_sigmoids(disp, {boundary_gate}, alone, err);
        CHECK(boundary_alone_measured, tag, "the combine kernel on its own: " + err.format());
        if (boundary_alone_measured) boundary_sig_alone = f32_bits(alone[0]);

        fixtures::SharedExpertWeights shared = shareds[0];
        shared.gate_row = fixtures::exact_gate_row(small.routed.hidden, boundary_gate);
        DeviceLayer layer;
        const bool layer_loaded = load_layer(disp, small, routers[0], shared, layer, err);
        CHECK(layer_loaded, tag, err.format());
        RunSpec spec;
        spec.slots = &set.bf16.slots;
        spec.trace_flags = kTraceAll;
        const SublayerRun bf16 =
            layer_loaded ? run_sublayer(disp, std::string(tag) + "_bf16", small, layer, spec, x_small) : SublayerRun{};
        if (bf16.ok) {
            const float dev_sig = fixtures::traced_sig_f32(bf16);
            boundary_composed_measured = true;
            boundary_sig_composed = f32_bits(dev_sig);
            fixtures::SublayerReference anchored, unanchored;
            const bool ref_ok =
                fixtures::moe_sublayer_ref(small, routers[0], shared, set.weights, x_small.data(), nullptr, anchored, &dev_sig) &&
                fixtures::moe_sublayer_ref(small, routers[0], shared, set.weights, x_small.data(), nullptr, unanchored);
            CHECK(ref_ok && anchored.gate_bf16 == boundary_gate, tag, "the fixture's gate row does not give the gate");
            if (ref_ok) {
                CHECK(f32_bits(anchored.sig_f32) == f32_bits(host_sig), tag,
                      "the reference's own sigmoid is not the formula's");
                // One kernel, one gate: the sublayer's sigmoid is the value the kernel gave on
                // its own, not only a value that rounds the same way.
                char sig_msg[128];
                snprintf(sig_msg, sizeof sig_msg, "0x%08x in the sublayer, 0x%08x on its own", boundary_sig_composed,
                         boundary_sig_alone);
                CHECK(boundary_alone_measured && boundary_sig_composed == boundary_sig_alone, tag,
                      std::string("the FP32 sigmoid of the gate is ") + sig_msg);
                boundary_gate_rounds_apart = f32_to_bf16_rne(dev_sig) != f32_to_bf16_rne(anchored.sig_f32);
                boundary_rounds_measured = true;
                CHECK(boundary_gate_rounds_apart == (normal_rounds_apart_gate != kNoGate), tag,
                      "the sublayer's sigmoid of this gate does not round as the combine kernel's did on its own");
                const uint32_t apart_before = g_sig_rounded_apart;
                // What follows builds on a run that matched its anchored reference.
                if (expect_host(tag, bf16, anchored)) {
                    CHECK(g_sig_rounded_apart - apart_before == (boundary_gate_rounds_apart ? 1u : 0u), tag,
                          "the comparison did not report how the sigmoid rounds");
                    fixtures::ExpStageDistance dist;
                    std::string where;
                    const bool differs =
                        fixtures::first_image_difference(expected_image(bf16, unanchored), bf16, {}, {}, where, &dist);
                    CHECK(differs == boundary_gate_rounds_apart && (!differs || where.rfind("gated_bf16", 0) == 0), tag,
                          "against the unanchored reference: " + (differs ? where : std::string("no difference")));
                    tally_unanchored(bf16);
                }
                RunSpec f = spec;
                f.slots = &configs[1].experts->slots;
                f.gate_up_variant = configs[1].gate_up;
                f.down_variant = configs[1].down;
                expect_same(tag, "F11 against the BF16 path", bf16,
                            run_sublayer(disp, std::string(tag) + "_f11", small, layer, f, x_small));
            }
        }

        // The same gate with one output element under control, to follow the sigmoid's
        // rounding into the final result. Row kMidRow of the shared gate and up projections
        // holds 32 and 1/32 in the column where the input is 1.0: SiLU of 32 is 32 whatever the
        // last bits of exp are, since exp(-32) is far below half an ULP of 1, so the SwiGLU
        // value of that row is exactly 1. Row kElem of the shared down projection holds 1.0 in
        // column kMidRow and zeros elsewhere, and row kElem of every routed down projection is
        // zero. Element kElem of the shared output is then 1.0 and of the routed sum +0.0, and
        // the output there is the word the sigmoid rounds to: the device's with the anchor,
        // the host's without.
        const size_t kElem = 5, kMidRow = 3;
        const size_t hid = static_cast<size_t>(small.routed.hidden), mid = static_cast<size_t>(small.shared_inter);
        fixtures::SharedExpertWeights ctl_shared = shared;
        for (size_t c = 0; c < hid; ++c) ctl_shared.gate[kMidRow * hid + c] = ctl_shared.up[kMidRow * hid + c] = 0x0000u;
        ctl_shared.gate[kMidRow * hid + fixtures::kBoostColumn] = 0x4200u;  // 32
        ctl_shared.up[kMidRow * hid + fixtures::kBoostColumn] = 0x3d00u;    // 1/32
        for (size_t j = 0; j < mid; ++j) ctl_shared.down[kElem * mid + j] = 0x0000u;
        ctl_shared.down[kElem * mid + kMidRow] = 0x3f80u;
        std::vector<fixtures::RoutedExpertWeights> ctl_weights = set.weights;
        for (fixtures::RoutedExpertWeights &e : ctl_weights) {
            for (size_t j = 0; j < static_cast<size_t>(small.routed.inter); ++j) {
                e.down[kElem * static_cast<size_t>(small.routed.inter) + j] = 0x0000u;
            }
        }
        DeviceExperts ctl_experts;
        DeviceLayer ctl_layer;
        const bool ctl_loaded = load_bf16(disp, ctl_weights, identity_order(ctl_weights.size()), ctl_experts, err) &&
                                load_layer(disp, small, routers[0], ctl_shared, ctl_layer, err);
        CHECK(ctl_loaded, tag, "the controlled element's fixture: " + err.format());
        spec.slots = &ctl_experts.slots;
        const std::string ctl_tag = std::string(tag) + "_controlled";
        const SublayerRun ctl = ctl_loaded ? run_sublayer(disp, ctl_tag, small, ctl_layer, spec, x_small) : SublayerRun{};
        if (ctl.ok) {
            const float dev_sig = fixtures::traced_sig_f32(ctl);
            fixtures::SublayerReference anchored, unanchored;
            const bool ref_ok = fixtures::moe_sublayer_ref(small, routers[0], ctl_shared, ctl_weights, x_small.data(), nullptr,
                                                           anchored, &dev_sig) &&
                                fixtures::moe_sublayer_ref(small, routers[0], ctl_shared, ctl_weights, x_small.data(), nullptr,
                                                           unanchored);
            CHECK(ref_ok, ctl_tag.c_str(), "reference failed");
            // The element is read by offset from four regions, the output and both references:
            // only of a run that traced every region, with the element inside each vector.
            const std::string missing = missing_trace_region(ctl.layout);
            const bool readable = missing.empty() && kElem < hid && ctl.out.size() == hid &&
                                  ctl.scratch.size() == ctl.layout.total_bytes &&
                                  (!ref_ok || (anchored.out_bf16.size() == hid && unanchored.out_bf16.size() == hid));
            CHECK(readable, ctl_tag.c_str(),
                  "the controlled element cannot be read: " +
                      (missing.empty() ? std::string("a vector is shorter than the element") : "the layout has no " + missing));
            if (ref_ok && readable) {
                const auto word_at = [&](uint64_t region) {
                    uint16_t w = 0;
                    memcpy(&w, ctl.scratch.data() + region + kElem * 2, 2);
                    return w;
                };
                const uint16_t got_gated = word_at(ctl.layout.gated_bf16), got_out = ctl.out[kElem];
                // What the element is by its construction, from the two sigmoids alone.
                const uint16_t want_anchored = f32_to_bf16_rne(dev_sig), want_unanchored = f32_to_bf16_rne(host_sig);
                char msg[200];
                snprintf(msg, sizeof msg,
                         "shared 0x%04x, routed sum 0x%04x, gated 0x%04x, out 0x%04x; the device's sigmoid rounds to "
                         "0x%04x, the host's to 0x%04x",
                         word_at(ctl.layout.shared_down_bf16), word_at(ctl.layout.routed_sum_bf16), got_gated, got_out,
                         want_anchored, want_unanchored);
                controlled_held =
                    word_at(ctl.layout.shared_down_bf16) == 0x3f80u && word_at(ctl.layout.routed_sum_bf16) == 0x0000u;
                CHECK(controlled_held, ctl_tag.c_str(), std::string("the element is not under control: ") + msg);
                CHECK(!boundary_composed_measured || f32_bits(dev_sig) == boundary_sig_composed, ctl_tag.c_str(),
                      "the sigmoid of the gate changed between two sublayers");
                if (expect_host(ctl_tag, ctl, anchored)) tally_unanchored(ctl);
                CHECK(got_gated == want_anchored && got_out == want_anchored, ctl_tag.c_str(),
                      std::string("the output does not follow the device's sigmoid: ") + msg);
                CHECK(anchored.out_bf16[kElem] == want_anchored && unanchored.out_bf16[kElem] == want_unanchored,
                      ctl_tag.c_str(), std::string("the references do not give the expected element: ") + msg);
                // The rounding reaches the output exactly when the two sigmoids round apart.
                const bool apart = want_anchored != want_unanchored;
                std::string where;
                const bool out_differs =
                    fixtures::first_image_difference(expected_image(ctl, unanchored), ctl, {}, {"out"}, where);
                CHECK(apart == boundary_gate_rounds_apart && out_differs == apart, ctl_tag.c_str(),
                      "the output against the unanchored reference: " + (out_differs ? where : std::string("no difference")));
                controlled_ran = true;
                controlled_out = got_out;
                controlled_out_unanchored = unanchored.out_bf16[kElem];
            }
        }
        reports.push_back({"sublayer_sigmoid_boundary_gate", g_failures == before});
    }

    // 2c. The gates whose sigmoid is subnormal on the host: -87.5, -88 and -88.5, where exp is
    // just short of overflowing. A device may flush such a value to zero, and the distance rule
    // of the comparisons with the host counts that as no distance. What this device does with
    // each is measured for the report.
    bool flush_measured = false;
    // By flush_class: +0.0, a positive subnormal or a normal number within the bound, and a value
    // judge_sigmoid refuses, which is in none of the other three.
    uint32_t flush_gates = 0, flush_zero = 0, flush_subnormal = 0, flush_normal = 0, flush_illegal = 0;
    {
        const int before = g_failures;
        const char *tag = "sigmoid_flush_gates";
        const uint16_t one = 0x3f80u;
        std::vector<uint16_t> gates;
        std::vector<float> host;
        for (uint32_t b = 0; b < 65536u; ++b) {
            if (!bf16_is_finite(static_cast<uint16_t>(b))) continue;
            float sig = 0.0f;
            moe_combine_ref(static_cast<uint16_t>(b), &one, nullptr, 1, nullptr, nullptr, &sig);
            if ((f32_bits(sig) & 0x7f800000u) != 0u || f32_bits(sig) == 0u) continue;
            gates.push_back(static_cast<uint16_t>(b));
            host.push_back(sig);
        }
        flush_gates = static_cast<uint32_t>(gates.size());
        CHECK(gates == std::vector<uint16_t>({0xc2afu, 0xc2b0u, 0xc2b1u}), tag,
              "the host's subnormal sigmoids are not those of -87.5, -88 and -88.5: " + std::to_string(gates.size()) + " gates");
        std::vector<float> device;
        flush_measured = !gates.empty() && gates.size() <= 256 && standalone_sigmoids(disp, gates, device, err);
        CHECK(flush_measured, tag, err.format());
        for (size_t i = 0; flush_measured && i < gates.size(); ++i) {
            // judge_sigmoid's rule, not the distance alone: a -0.0 or a negative subnormal is no
            // distance from a host subnormal by ulp_diff_f32_flushed, and no sigmoid either.
            const FlushClass cls = flush_class(device[i], host[i]);
            switch (cls) {
                case FlushClass::kZero: ++flush_zero; break;
                case FlushClass::kSubnormal: ++flush_subnormal; break;
                case FlushClass::kNormal: ++flush_normal; break;
                case FlushClass::kIllegal: ++flush_illegal; break;
            }
            char msg[160];
            snprintf(msg, sizeof msg, "gate 0x%04x: device 0x%08x, host 0x%08x", gates[i], f32_bits(device[i]),
                     f32_bits(host[i]));
            CHECK(cls != FlushClass::kIllegal, tag,
                  std::string("not a sigmoid within the exp bound of the host's subnormal, nor +0.0 in its place: ") + msg);
            // The sweep of section 1 measured the same gate in another submission: it must fall
            // in the same class there.
            const auto in_sweep = std::find_if(sweep_host_subnormal.begin(), sweep_host_subnormal.end(),
                                               [&](const std::pair<uint16_t, float> &g) { return g.first == gates[i]; });
            CHECK(in_sweep != sweep_host_subnormal.end() && flush_class(in_sweep->second, host[i]) == cls, tag,
                  std::string(msg) + " is " + flush_class_name(cls) + " here and " +
                      (in_sweep == sweep_host_subnormal.end() ? std::string("not in the sweep")
                                                              : flush_class_name(flush_class(in_sweep->second, host[i]))) +
                      " in the sweep");
        }
        reports.push_back({"combine_flush_sensitive_gates", g_failures == before});
    }

    // 3. Routes replayed: given, not chosen. Non-monotonic IDs with the lowest and the highest
    // expert at ranks 7 and 0, and weights that are no one's softmax and in no order, so that an
    // encoder that sorted what it was given would pair them with other experts.
    {
        const int before = g_failures;
        RouteSelection replay;
        replay.top_k = 8;
        const uint32_t ids[8] = {255, 42, 201, 3, 150, 17, 254, 0};
        const float w[8] = {0.11f, 0.31f, 0.04f, 0.22f, 0.03f, 0.15f, 0.08f, 0.06f};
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
            if (expect_host(tag, bf16, ref)) tally_unanchored(bf16);
            // The router ran all the same and would have chosen otherwise: its selection is the
            // recomputed run's, the routes used are the replayed ones, and the two differ in
            // their IDs and in the words their weights round to. The replay carries no scores,
            // so the routes are compared by their IDs and weights.
            CHECK(bf16_runs[si].ok && same_routes(bf16.selected, bf16_runs[si].selected, 8), tag.c_str(),
                  "the router's selection under replay is not the recomputed run's");
            CHECK(same_ids_and_weights(bf16.routes, replay, 8), tag.c_str(), "the routes used are not the replayed ones");
            // bf16.routes is the replay itself: the IDs and the FP32 weights the plan encoded are
            // compared with it, so a weight rounded on the way shows.
            expect_encoded_routes(tag, bf16, replay);
            uint32_t ranks_with_other_id = 0;
            for (uint32_t t = 0; t < 8; ++t) ranks_with_other_id += bf16.selected.expert_ids[t] != replay.expert_ids[t] ? 1u : 0u;
            CHECK(ranks_with_other_id != 0 && rounded_weights_differ(bf16.selected, replay, 8), tag.c_str(),
                  "the replayed routes are the router's own: " + ids_text(bf16.selected.expert_ids, 8));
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
        // Every region a half writes under the full trace, with the router's logits, which
        // every run has. What a list does not name, its run must leave alone.
        const std::vector<std::string> shared_stages = {
            "logits_f32",      "logits_bf16",      "shared_gate_up_f32", "shared_gate_up_bf16", "shared_silu_f32",
            "shared_mid_f32",  "shared_mid_bf16",  "shared_down_f32",    "shared_down_bf16",    "shared_gate_f32",
            "shared_gate_bf16", "sig_f32",         "gated_bf16"};
        const std::vector<std::string> routed_stages = {
            "logits_f32",      "logits_bf16",     "routed_gate_up_f32", "routed_gate_up_bf16", "routed_silu_f32",
            "routed_mid_f32",  "routed_mid_bf16", "routed_down_f32",    "routed_down_bf16",    "routed_terms_bf16",
            "routed_sum_f32",  "routed_sum_bf16"};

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
            // Against the host: SiLU and the sigmoid by distance, the rest bit for bit, with
            // the reference's gated vector computed from this run's own sigmoid.
            const float sh_sig = fixtures::traced_sig_f32(sh);
            fixtures::SublayerReference sh_ref;
            const bool sh_ref_ok = fixtures::moe_sublayer_ref(small, routers[si], shareds[si], set.weights, x_small.data(),
                                                              nullptr, sh_ref, &sh_sig);
            CHECK(sh_ref_ok, "parts_shared_only", "reference failed");
            if (sh_ref_ok) {
                fixtures::ExpStageDistance dist;
                std::string where;
                CHECK(!fixtures::first_image_difference(reference_image(full, sh_ref), sh, {}, shared_stages, where, &dist),
                      "parts_shared_only", "against the host reference: " + where);
                // The gated vector is not the output with a zero routed sum. It is read only where
                // the run's layout holds it whole: the comparison above may have been refused for
                // a region that is missing or out of range.
                const uint64_t gated_at = sh.layout.gated_bf16, gated_bytes = sh_ref.gated_bf16.size() * 2;
                const bool gated_whole = gated_at != kNoScratchRegion && gated_at <= sh.scratch.size() &&
                                         gated_bytes == static_cast<uint64_t>(small.routed.hidden) * 2ull &&
                                         gated_bytes <= sh.scratch.size() - gated_at;
                CHECK(gated_whole && memcmp(sh.scratch.data() + gated_at, sh_ref.gated_bf16.data(), gated_bytes) == 0,
                      "parts_shared_only",
                      gated_whole ? "gated differs from the reference" : "the run holds no whole gated vector");
            }
            // The same kernels ran on the same values as in the full run: every traced value
            // is the full run's, SiLU and the sigmoid included.
            expect_same("parts_shared_only", "against the full run", full, sh, {}, shared_stages);
            std::string touched;
            CHECK(untouched_outside(sh, shared_stages, touched), "parts_shared_only",
                  "a part that was left out wrote: " + touched);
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
            std::string touched;
            CHECK(untouched_outside(ro, routed_stages, touched), "parts_routed_only",
                  "a part that was left out wrote: " + touched);
        }

        // Two submissions against three, on both F11 bindings and on BF16 slots, with the gate
        // of this scenario and with the fully open gate of the first one, whose sigmoid is 1.
        struct SubmissionConfig {
            const char *name;
            size_t scenario;
            const std::vector<ReadyExpertSlot> *slots;
            F11GemvVariant gate_up;
            F11GemvVariant down;
        };
        const SubmissionConfig submission_configs[] = {
            {"f11_bounded", si, &set.f11_bounded.slots, spec.gate_up_variant, spec.down_variant},
            {"f11_global", si, &set.f11_global.slots, kF11ControlVariant, kF11ControlVariant},
            {"bf16", si, &set.bf16.slots, kF11ControlVariant, kF11ControlVariant},
            {"open_gate_f11_bounded", 0, &set.f11_bounded.slots, spec.gate_up_variant, spec.down_variant},
            {"open_gate_f11_global", 0, &set.f11_global.slots, kF11ControlVariant, kF11ControlVariant},
            {"open_gate_bf16", 0, &set.bf16.slots, kF11ControlVariant, kF11ControlVariant},
        };
        for (const SubmissionConfig &cfg : submission_configs) {
            const std::string two_tag = std::string("parts_two_submissions_") + cfg.name;
            const std::string three_tag = std::string("parts_three_submissions_") + cfg.name;
            for (uint32_t trace : {kTraceAll, static_cast<uint32_t>(kMoeTraceNone)}) {
                RunSpec two;
                two.slots = cfg.slots;
                two.gate_up_variant = cfg.gate_up;
                two.down_variant = cfg.down;
                two.trace_flags = trace;
                RunSpec three = two;
                three.shared_first = true;
                const SublayerRun a = run_sublayer(disp, two_tag, small, *layers[cfg.scenario], two, x_small);
                const SublayerRun b = run_sublayer(disp, three_tag, small, *layers[cfg.scenario], three, x_small);
                expect_same(three_tag, "against two submissions", a, b);
                CHECK(a.ok && b.ok && a.sublayer_dispatches == 23 && b.sublayer_dispatches == 19, three_tag.c_str(),
                      "dispatch counts of the two layouts");
                if (trace != kTraceAll) continue;
                if (bf16_runs[cfg.scenario].ok) expect_same(two_tag, "against the BF16 path", bf16_runs[cfg.scenario], a);
                if (cfg.scenario == 0 && a.ok) {
                    CHECK(f32_bits(fixtures::traced_sig_f32(a)) == 0x3f800000u, two_tag.c_str(),
                          "the first scenario's gate does not leave the sigmoid at 1");
                }
            }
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
        bool arranged = load_bf16(disp, set.weights, rev, reversed, err) &&
                        load_f11(disp, set.packed, small.routed, shuffled_order(set.loaded.size(), seed + 5000ull), each,
                                 per_slot, err);
        CHECK(arranged, "reorder", err.format());
        // Even positions from the BF16 arrangement, odd ones from an F11 one, by expert.
        for (size_t i = 0; i < set.loaded.size(); ++i) {
            const std::vector<ReadyExpertSlot> &from = (i % 2 == 0) ? set.bf16.slots : set.f11_global.slots;
            for (const ReadyExpertSlot &s : from) {
                if (s.expert_id == set.loaded[i]) mixed.slots.push_back(s);
            }
        }
        std::reverse(mixed.slots.begin(), mixed.slots.end());
        CHECK(mixed.slots.size() == set.loaded.size(), "reorder", "mixed arrangement is incomplete");
        arranged = arranged && mixed.slots.size() == set.loaded.size();
        const std::pair<const char *, const std::vector<ReadyExpertSlot> *> arrangements[] = {
            {"bf16_reversed", &reversed.slots}, {"f11_buffer_per_slot", &per_slot.slots}, {"bf16_f11_mixed", &mixed.slots}};
        for (const auto &arr : arrangements) {
            if (!arranged) break;  // an arrangement that was not built is not run
            const std::string tag = std::string("reorder_") + arr.first;
            RunSpec spec;
            spec.slots = arr.second;
            spec.trace_flags = kTraceAll;
            spec.gate_up_variant = {F11DecodeKind::kDec4Words, 0u};
            const SublayerRun got = run_sublayer(disp, tag, small, *layers[si], spec, x_small);
            if (want.ok) expect_same("reorder", std::string(arr.first) + " against the first arrangement", want, got);
            if (!got.ok) continue;
            // What the routes resolved to is the arrangement's own: the slot of each expert
            // where this arrangement keeps it, on the layout and the binding it was loaded with.
            PlannedRank ranks[kMaxRoutedExperts];
            if (!plan_ranks(disp, small, layers[si]->shared, *arr.second, got.routes, ranks, err)) {
                fail(tag.c_str(), "planning the run's routes: " + err.format());
                continue;
            }
            const uint32_t on_bf16 = ranks_on(ranks, 8, WeightLayout::kBf16RowMajor, ExceptionBindingMode::kNone);
            const uint32_t on_f11 = ranks_on(ranks, 8, WeightLayout::kF11K, ExceptionBindingMode::kGlobalList);
            uint32_t at_its_slot = 0, own_buffers = 0;
            for (uint32_t t = 0; t < 8; ++t) {
                for (const ReadyExpertSlot &s : *arr.second) {
                    at_its_slot += (s.expert_id == got.routes.expert_ids[t] && s.expert_id == ranks[t].expert_id &&
                                    s.physical_slot == ranks[t].physical_slot)
                                       ? 1u
                                       : 0u;
                }
                bool own = true;
                for (uint32_t u = 0; u < t; ++u) own = own && ranks[u].weights_buffer[0] != ranks[t].weights_buffer[0];
                own_buffers += own ? 1u : 0u;
            }
            CHECK(at_its_slot == 8, tag.c_str(), "a rank did not resolve to its expert's slot of this arrangement");
            // Rank by rank and projection by projection, from the run's own plan: two ranks with
            // their layouts or bindings swapped keep every total above.
            expect_ranks_on_slots(tag, got, *arr.second);
            if (arr.second == &reversed.slots) {
                CHECK(on_bf16 == 8, tag.c_str(), "not every rank is on a BF16 slot");
            } else if (arr.second == &per_slot.slots) {
                CHECK(on_f11 == 8 && own_buffers == 8, tag.c_str(),
                      "not every rank is on an F11 slot in a weight buffer of its own");
            } else {
                CHECK(on_bf16 != 0 && on_f11 != 0 && on_bf16 + on_f11 == 8, tag.c_str(),
                      "the routes do not take both BF16 and F11 slots: " + std::to_string(on_bf16) + " and " +
                          std::to_string(on_f11));
            }
        }
        reports.push_back({"sublayer_physical_reorder", g_failures == before});
    }

    // 6. Two sublayers in flight at once, each on its own scratch, waited for in the other
    // order: each leaves what it leaves alone. While they are in flight the ledger refuses
    // whatever would touch a range one of them uses, down to its last word, and admits the word
    // next to it. A second sublayer on the first one's scratch is refused, and runs once the
    // first has completed.
    {
        const int before = g_failures;
        const char *tag = "two_in_flight";
        const size_t si_a = 0, si_b = 3;
        MoeSublayerLayout lay;
        const uint64_t vec = static_cast<uint64_t>(small.routed.hidden) * 2ull;
        DeviceBuffer xa, xb, scratch, outs, probe;
        // Both scratches in one buffer, side by side: the ledger tells them apart by range.
        bool ok = moe_sublayer_layout(small, kTraceAll, lay, err) && disp.alloc_shared(vec, xa, err) &&
                  disp.alloc_shared(vec, xb, err) && disp.alloc_shared(2 * lay.total_bytes, scratch, err) &&
                  disp.alloc_shared(2 * vec, outs, err) && disp.alloc_shared(64, probe, err);
        CHECK(ok, tag, err.format());
        const uint64_t total = lay.total_bytes;
        // Everything from here on reads or writes these buffers: without them the case ends.
        if (ok) {
            memcpy(xa.contents(), x_small.data(), vec);
            memcpy(xb.contents(), x_small_2.data(), vec);
            memset(scratch.contents(), kCanary, 2 * total);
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
                rreq[i].scratch_slice = scratch.slice(i * total, total);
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
            for (int i = 0; i < 2 && ok; ++i) {
                ok = disp.begin_batch(router_batch[i], err) && encode_router(disp, router_batch[i], rreq[i], rplan, err) &&
                     disp.commit(router_batch[i], err);
            }
            CHECK(ok && router_batch[0].in_flight() && router_batch[1].in_flight(), tag, "routers: " + err.format());
            // A batch that was committed is waited for whatever else failed, and counted as a
            // submission only when it completed.
            for (int i = 1; i >= 0; --i) {
                if (!router_batch[i].in_flight()) continue;
                ComputeError waited;
                if (disp.wait(router_batch[i], timing, waited)) {
                    ++g_submissions;
                } else {
                    fail(tag, "router " + std::to_string(i) + ": " + waited.format());
                    ok = false;
                }
            }
            RouteSelection routes[2];
            for (int i = 0; i < 2 && ok; ++i) {
                const auto *logits = reinterpret_cast<const uint16_t *>(bytes_of(scratch) + i * total + lay.logits_bf16);
                ok = select_routes(logits, small.routed, routes[i], nullptr, err) && set_routes(req[i], routes[i], err);
            }
            for (int i = 0; i < 2 && ok; ++i) {
                ok = disp.begin_batch(batch[i], err) && encode_moe_sublayer(disp, batch[i], req[i], plan, err) &&
                     disp.commit(batch[i], err);
            }
            CHECK(ok && batch[0].in_flight() && batch[1].in_flight(), tag, "sublayers: " + err.format());

            DeviceBuffer out3;
            CommandBatch clash_batch;
            bool clash_encoded = false;
            if (ok) {
                // A third sublayer on the first one's scratch, writing a third output.
                const bool have_out3 = disp.alloc_shared(vec, out3, err);
                CHECK(have_out3, tag, err.format());
                if (have_out3) {
                    memset(out3.contents(), kCanary, vec);
                    MoeSublayerRequest clash = req[0];
                    clash.output = &out3;
                    clash.output_slice = out3.slice(0, vec);
                    ComputeError busy;
                    clash_encoded =
                        disp.begin_batch(clash_batch, err) && encode_moe_sublayer(disp, clash_batch, clash, plan, err);
                    CHECK(clash_encoded && !disp.commit(clash_batch, busy) && busy.field == "in_flight", tag,
                          "a sublayer was committed onto the scratch of one in flight");
                }

                // Single combines of one or two elements at the edges of what is in flight. A
                // ledger that admitted every overlap, or one that looked at whole buffers, gets
                // some of these wrong. The slices a combine does not aim at a range in flight
                // are in `probe`, which nothing else uses. Under the full trace the last word of
                // a scratch is the last gated value its combine writes, and the first words of a
                // scratch are the logits, which the router left there and the sublayer in
                // flight does not use.
                CHECK(lay.gated_bf16 + vec == total && lay.logits_bf16 == 0 && lay.shared_gate_up_bf16 >= 2, tag,
                      "the layout is not the one the overlap cases are written for");
                memset(probe.contents(), kCanary, 64);
                const uint16_t probe_in[3] = {0x0000u, 0x3f80u, 0x3f80u};  // the gate, two shared values
                memcpy(probe.contents(), probe_in, 6);
                const BufferSlice own_gate = probe.slice(0, 2), own_gated = probe.slice(16, 4);
                struct Overlap {
                    const char *what;
                    const DeviceBuffer *gate_buffer;
                    BufferSlice gate;  // read
                    const DeviceBuffer *shared_buffer;
                    BufferSlice shared;  // read
                    const DeviceBuffer *gated_buffer;
                    BufferSlice gated;  // written
                    const char *want;   // the field of the refusal; "" when the combine must run
                };
                const Overlap overlaps[] = {
                    {"a write of the last word of the first scratch", &probe, own_gate, &probe, probe.slice(2, 2), &scratch,
                     scratch.slice(total - 2, 2), "in_flight"},
                    {"a write across the end of the first scratch", &probe, own_gate, &probe, probe.slice(2, 4), &scratch,
                     scratch.slice(total - 2, 4), "in_flight"},
                    {"a read of the last word of the first scratch", &scratch, scratch.slice(total - 2, 2), &probe,
                     probe.slice(2, 2), &probe, own_gated, "in_flight"},
                    {"a read across the start of a region the second sublayer writes", &probe, own_gate, &scratch,
                     scratch.slice(total + lay.shared_gate_up_bf16 - 2, 4), &probe, own_gated, "in_flight"},
                    {"a write of the last word of the first output", &probe, own_gate, &probe, probe.slice(2, 2), &outs,
                     outs.slice(vec - 2, 2), "in_flight"},
                    {"a write across the two outputs", &probe, own_gate, &probe, probe.slice(2, 4), &outs,
                     outs.slice(vec - 2, 4), "in_flight"},
                    {"a write of the last word of an input in flight", &probe, own_gate, &probe, probe.slice(2, 2), &xa,
                     xa.slice(vec - 2, 2), "in_flight"},
                    // Next to a range in flight, not in it: the word after the first scratch,
                    // and an input that is only read.
                    {"a read of the word after the first scratch and of an input in flight", &scratch,
                     scratch.slice(total, 2), &xa, xa.slice(vec - 2, 2), &probe, own_gated, ""},
                };
                for (const Overlap &o : overlaps) {
                    CombineView v;
                    v.dim = static_cast<int32_t>(o.shared.length_bytes / 2ull);
                    v.gate_bf16 = o.gate;
                    v.shared_bf16 = o.shared;
                    v.gated_bf16 = BufferSlice{o.gated.buffer_id, o.gated.buffer_bytes, o.gated.offset_bytes, o.shared.length_bytes};
                    v.output_flags = kOutputGated;
                    CombineBuffers bufs;
                    bufs.gate_bf16 = o.gate_buffer;
                    bufs.shared_bf16 = o.shared_buffer;
                    bufs.gated_bf16 = o.gated_buffer;
                    const std::string got = commit_combine(disp, v, bufs);
                    const bool refusal = o.want[0] != '\0';
                    CHECK(got == o.want, tag,
                          std::string(o.what) + (refusal ? " was not refused as in flight: " : " was not admitted: ") +
                              (got.empty() ? std::string("it ran") : got));
                    // A refused combine ran nowhere, and the admitted one wrote its one value.
                    CHECK(all_canary(bytes_of(probe) + 16, 2) == refusal && all_canary(bytes_of(probe) + 18, 46), tag,
                          std::string(o.what) + (refusal ? ": a refused combine wrote its output" : ": no output"));
                    if (!refusal && got.empty()) {
                        // The value it wrote is one a correct combine gives for the very words it
                        // read: the second scratch's first logit, which no submission in flight
                        // writes, and the last word of the first input. The gate is a device's
                        // logit, so its sigmoid may lie near a BF16 rounding boundary: every word
                        // of a sigmoid within the exp bound of the host's is taken, and no other.
                        uint16_t gate = 0, shared_word = 0, got_gated = 0;
                        memcpy(&gate, bytes_of(*o.gate_buffer) + o.gate.offset_bytes, 2);
                        memcpy(&shared_word, bytes_of(*o.shared_buffer) + o.shared.offset_bytes, 2);
                        memcpy(&got_gated, bytes_of(probe) + 16, 2);
                        const std::vector<uint16_t> allowed = gated_words_within_bound(gate, shared_word);
                        std::string allowed_text;
                        for (uint16_t w : allowed) {
                            char word[8];
                            snprintf(word, sizeof word, "0x%04x", w);
                            allowed_text += (allowed_text.empty() ? "" : " ") + std::string(word);
                        }
                        char msg[96];
                        snprintf(msg, sizeof msg, ": gate 0x%04x, shared 0x%04x gave 0x%04x", gate, shared_word, got_gated);
                        CHECK(std::find(allowed.begin(), allowed.end(), got_gated) != allowed.end() &&
                                  shared_word == x_small[vec / 2 - 1],
                              tag,
                              std::string(o.what) + msg + ", not one of the words of a sigmoid within " +
                                  std::to_string(kExpMaxUlp) + " ULP of the host's: " + allowed_text);
                    }
                }

                for (int i = 1; i >= 0; --i) {
                    ComputeError waited;
                    if (disp.wait(batch[i], timing, waited)) {
                        ++g_submissions;
                    } else {
                        fail(tag, "sublayer " + std::to_string(i) + ": " + waited.format());
                        ok = false;
                    }
                }
                // Had the third sublayer been committed after all, it is in flight too: waited for,
                // counted, and not committed again below.
                if (settle_unexpected(disp, clash_batch, tag)) clash_encoded = false;
                // With everything waited for: the refused writes into the first input and the
                // refused third sublayer left their buffers as they were.
                CHECK(memcmp(xa.contents(), x_small.data(), vec) == 0 && memcmp(xb.contents(), x_small_2.data(), vec) == 0,
                      tag, "a refused combine wrote an input that was in flight");
                CHECK(!have_out3 || all_canary(bytes_of(out3), vec), tag,
                      "the refused third sublayer wrote its output before it was committed again");
            }

            // What the two left, taken before anything else runs on these buffers: a later
            // submission on the first scratch would replace a trace that went wrong with a
            // good one.
            std::vector<uint8_t> scratch_after, outs_after;
            if (ok) {
                scratch_after.assign(bytes_of(scratch), bytes_of(scratch) + 2 * total);
                outs_after.assign(bytes_of(outs), bytes_of(outs) + 2 * vec);
            }
            // Each against a run of its own.
            for (int i = 0; i < 2 && ok; ++i) {
                RunSpec spec;
                spec.slots = slots_of[i];
                spec.trace_flags = kTraceAll;
                const SublayerRun solo = run_sublayer(disp, std::string(tag) + "_solo", small, *layer_of[i], spec,
                                                      i == 0 ? x_small : x_small_2);
                if (!solo.ok) {
                    fail(tag, "sublayer " + std::to_string(i) + " did not complete on its own");
                    continue;
                }
                fixtures::SublayerImage both;
                both.shape = small;
                both.layout = lay;
                both.scratch.assign(scratch_after.begin() + static_cast<ptrdiff_t>(i * total),
                                    scratch_after.begin() + static_cast<ptrdiff_t>((i + 1) * total));
                both.out.resize(static_cast<size_t>(small.routed.hidden));
                memcpy(both.out.data(), outs_after.data() + i * vec, vec);
                std::string where;
                CHECK(!fixtures::first_image_difference(solo, both, {}, {}, where), tag,
                      "sublayer " + std::to_string(i) + " in flight with the other against its own run: " + where);
            }
            // After the first has completed, the batch that was refused can be committed. It
            // is the first sublayer's request again, so it gives the first output and leaves
            // both scratches and both outputs as they were.
            if (ok && clash_encoded) {
                const bool reran = disp.commit(clash_batch, err) && disp.wait(clash_batch, timing, err);
                CHECK(reran, tag, "the refused sublayer after the first had completed: " + err.format());
                if (reran) {
                    ++g_submissions;
                    CHECK(memcmp(out3.contents(), outs_after.data(), vec) == 0, tag,
                          "the repeated sublayer gave another output");
                    CHECK(memcmp(scratch.contents(), scratch_after.data(), 2 * total) == 0 &&
                              memcmp(outs.contents(), outs_after.data(), 2 * vec) == 0,
                          tag, "the repeated sublayer changed a scratch or an output of the first two");
                }
            }
        }
        reports.push_back({"sublayer_two_in_flight", g_failures == before});
    }

    // 7. Requests that must be refused before anything is encoded. A refusal writes none of the
    // buffers the request named, and it leaves its batch usable: the batch then takes a valid
    // request and runs it to the bytes a batch of its own leaves.
    {
        const int before = g_failures;
        const uint64_t vec = static_cast<uint64_t>(small.routed.hidden) * 2ull;
        MoeSublayerLayout lay;
        DeviceBuffer x_buf, scratch, out_buf, other;
        const bool setup = moe_sublayer_layout(small, kMoeTraceNone, lay, err) && disp.alloc_shared(vec, x_buf, err) &&
                           disp.alloc_shared(lay.total_bytes, scratch, err) && disp.alloc_shared(vec, out_buf, err) &&
                           disp.alloc_shared(lay.total_bytes, other, err);
        CHECK(setup, "reject", err.format());
        // Everything from here on reads or writes these buffers: without them the case ends.
        if (setup) {
            const uint64_t total = lay.total_bytes;
            memcpy(x_buf.contents(), x_small.data(), vec);
            memset(scratch.contents(), kCanary, total);
            memset(out_buf.contents(), kCanary, vec);
            memset(other.contents(), kCanary, total);

            // The router chooses an expert that has no ready slot.
            const DeviceLayer &missing_layer = *layers[kMissing];
            RouterRequest rreq;
            rreq.shape = small;
            rreq.router = &missing_layer.router;
            rreq.input = &x_buf;
            rreq.input_slice = x_buf.slice(0, vec);
            rreq.scratch = &scratch;
            rreq.scratch_slice = scratch.slice(0, total);
            CommandBatch rb;
            RouterPlan rplan;
            GemvTiming timing;
            const bool router_ran = disp.begin_batch(rb, err) && encode_router(disp, rb, rreq, rplan, err) &&
                                    disp.commit(rb, err) && disp.wait(rb, timing, err);
            CHECK(router_ran, "reject_missing_slot", err.format());
            if (router_ran) ++g_submissions;
            RouteSelection routes;
            const auto *logits = reinterpret_cast<const uint16_t *>(bytes_of(scratch) + lay.logits_bf16);
            CHECK(router_ran && select_routes(logits, small.routed, routes, nullptr, err) && routes.expert_ids[0] == 5,
                  "reject_missing_slot",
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

            // The scratch as the router left it: its logits, and the canary everywhere else.
            const std::vector<uint8_t> scratch_before(bytes_of(scratch), bytes_of(scratch) + total);
            // Every other buffer a request below names, whole: the residents of both layers, the
            // F11 slots' weights and exceptions. No request writes any of them, refused or not,
            // so a refusal that corrupted a byte no stage reads shows as well.
            std::vector<std::pair<const DeviceBuffer *, std::vector<uint8_t>>> named;
            const auto keep = [&](const DeviceBuffer &buf) {
                for (const auto &n : named) {
                    if (n.first == &buf) return;
                }
                named.push_back({&buf, std::vector<uint8_t>(bytes_of(buf), bytes_of(buf) + buf.bytes())});
            };
            keep(missing_layer.buf);
            keep(layers[0]->buf);
            for (const DeviceBuffer &buf : set.f11_global.buffers) keep(buf);

            // Routes whose experts are all loaded, for every request but the first.
            MoeSublayerRequest good = req;
            good.shared = &layers[0]->shared;
            RouteSelection good_routes;
            good_routes.top_k = 8;
            const uint32_t ids[8] = {255, 42, 201, 3, 150, 17, 254, 0};
            for (uint32_t t = 0; t < 8; ++t) {
                good.expert_ids[t] = good_routes.expert_ids[t] = ids[t];
                good.weights[t] = good_routes.weights[t] = 0.125f;
            }

            // The valid request in a batch of its own: what it leaves there is what it has to
            // leave in the batch of every refused request.
            std::vector<uint8_t> good_scratch, good_out;
            {
                CommandBatch gb;
                MoeSublayerPlan gp;
                const bool ran = disp.begin_batch(gb, err) && encode_moe_sublayer(disp, gb, good, gp, err) &&
                                 disp.commit(gb, err) && disp.wait(gb, timing, err);
                CHECK(ran, "reject_known_good", err.format());
                if (ran) {
                    ++g_submissions;
                    good_scratch.assign(bytes_of(scratch), bytes_of(scratch) + total);
                    good_out.assign(bytes_of(out_buf), bytes_of(out_buf) + vec);
                }
            }
            // And it is the host's: the logits of this router, the shared expert of the first
            // scenario and the routes above. That scenario's gate leaves the sigmoid at exactly
            // 1 whatever the last bits of exp are, so the reference needs no anchor.
            if (!good_out.empty()) {
                fixtures::SublayerReference ref;
                const bool ref_ok = fixtures::moe_sublayer_ref(small, routers[kMissing], shareds[0], set.weights,
                                                               x_small.data(), &good_routes, ref);
                CHECK(ref_ok && f32_bits(ref.sig_f32) == 0x3f800000u, "reject_known_good", "reference failed");
                if (ref_ok) {
                    CHECK(memcmp(good_scratch.data() + lay.logits_bf16, ref.logits_bf16.data(), ref.logits_bf16.size() * 2) == 0 &&
                              memcmp(good_scratch.data() + lay.shared_down_bf16, ref.shared_down_bf16.data(), vec) == 0 &&
                              memcmp(good_scratch.data() + lay.routed_sum_bf16, ref.routed.routed_bf16.data(), vec) == 0 &&
                              memcmp(good_out.data(), ref.out_bf16.data(), vec) == 0,
                          "reject_known_good", "the valid request differs from the host reference");
                }
            }

            const auto restore = [&] {
                memcpy(scratch.contents(), scratch_before.data(), total);
                memset(out_buf.contents(), kCanary, vec);
            };
            // No buffer a refused request named was written, the wrongly supplied one included.
            const auto expect_untouched = [&](const char *name) {
                CHECK(memcmp(x_buf.contents(), x_small.data(), vec) == 0 &&
                          memcmp(scratch.contents(), scratch_before.data(), total) == 0 &&
                          all_canary(bytes_of(out_buf), vec) && all_canary(bytes_of(other), total),
                      name, "a refused request wrote a buffer it was given");
                for (size_t i = 0; i < named.size(); ++i) {
                    CHECK(memcmp(named[i].first->contents(), named[i].second.data(), named[i].second.size()) == 0, name,
                          "a refused request wrote the residents or a slot's weights or exceptions (buffer " +
                              std::to_string(named[i].first->id()) + ")");
                }
            };
            // The valid request in the batch of a refused one. A batch that a refusal had
            // poisoned would also hold no dispatch and refuse an empty commit.
            const auto expect_good_in = [&](const char *name, CommandBatch &b) {
                MoeSublayerPlan p;
                ComputeError e;
                GemvTiming t;
                const bool ran =
                    encode_moe_sublayer(disp, b, good, p, e) && disp.commit(b, e) && disp.wait(b, t, e);
                CHECK(ran, name, "a valid request in the batch of a refused one: " + e.format());
                if (!ran) return;
                ++g_submissions;
                CHECK(p.dispatches == 23 && b.dispatches() == p.dispatches && t.dispatches == p.dispatches, name,
                      "the valid request after a refusal is not 23 dispatches");
                CHECK(!good_out.empty() && memcmp(scratch.contents(), good_scratch.data(), total) == 0 &&
                          memcmp(out_buf.contents(), good_out.data(), vec) == 0,
                      name, "a valid request after a refusal did not leave the bytes of a batch of its own");
                CHECK(memcmp(x_buf.contents(), x_small.data(), vec) == 0 && all_canary(bytes_of(other), total), name,
                      "a valid request after a refusal wrote its input or a buffer it was not given");
            };
            const auto refused = [&](const char *name, const MoeSublayerRequest &r, const char *field) {
                restore();
                CommandBatch b;
                MoeSublayerPlan p;
                ComputeError e, e2;
                const bool began = disp.begin_batch(b, e2);
                const bool encoded = began && encode_moe_sublayer(disp, b, r, p, e);
                CHECK(began && !encoded && e.field == field, name, encoded ? std::string("request was encoded") : e.format());
                // A request that was encoded ends the case: its batch is never committed, so
                // nothing runs on the buffers that are read below.
                if (!began || encoded) return;
                CHECK(b.dispatches() == 0, name, "a refused request left dispatches in the batch");
                // Nothing was encoded, so there is nothing to commit. A commit that went through
                // all the same is waited for before the case ends.
                ComputeError empty;
                const bool committed = disp.commit(b, empty);
                CHECK(!committed && empty.field == "batch", name, "an empty batch was committed");
                if (committed) {
                    settle_unexpected(disp, b, name);
                    return;
                }
                expect_untouched(name);
                expect_good_in(name, b);
            };
            refused("reject_missing_slot", req, "slots");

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
                // A layer described at a base that wraps around 2^64: its router's range would
                // be out of bounds, but the shared expert's three would land inside the buffer.
                // Nothing is described, so a request without the router encodes nothing from it
                // either.
                ReadyRouter wrapped_router = layers[0]->router;
                ReadySharedExpert wrapped_shared = layers[0]->shared;
                LayerResidentOffsets at;
                ComputeError we;
                const bool laid_out = layer_resident_offsets(small, at, we);
                const bool described =
                    laid_out && describe_layer_residents(layers[0]->buf, 0ull - at.shared_gate_up, small, wrapped_router,
                                                         wrapped_shared, we);
                CHECK(laid_out && !described && we.field == "residents" && wrapped_shared.gate_up.weights == nullptr,
                      "reject_wrapped_residents", described ? std::string("a wrapped base was described") : we.format());
                r = good;
                r.parts = kMoePartShared;
                r.shared = &wrapped_shared;
                refused("reject_wrapped_residents", r, "shared");
            }

            // The router's own refusals.
            restore();
            RouterRequest rr = rreq;
            rr.scratch = &other;
            CommandBatch b;
            ComputeError e;
            const bool router_began = disp.begin_batch(b, err);
            const bool scratch_refused = router_began && !encode_router(disp, b, rr, rplan, e);
            CHECK(scratch_refused && e.field == "scratch" && b.dispatches() == 0, "reject_router_scratch_identity", e.format());
            expect_untouched("reject_router_scratch_identity");
            ReadyRouter wrong_router = missing_layer.router;
            wrong_router.weights.weights = &other;
            rr = rreq;
            rr.router = &wrong_router;
            const bool router_refused = router_began && !encode_router(disp, b, rr, rplan, e);
            CHECK(router_refused && e.field == "router" && b.dispatches() == 0, "reject_router_identity", e.format());
            expect_untouched("reject_router_identity");
            // After the refusals the same batch takes the good request and runs it. A router
            // request it took instead would run with it: then the batch is not committed.
            if (scratch_refused && router_refused && b.dispatches() == 0) expect_good_in("reject_then_accept", b);
        }
        reports.push_back({"sublayer_rejections", g_failures == before});
    }

    // 8. The Qwen4 shape: 256 experts of 2048 x 512, sixteen of them loaded. One router
    // dispatch, 23 for the rest, 69,136 bytes of scratch, and the time of one untraced
    // submission of each configuration, taken after the traced run of the same configuration.
    // Of the first scenario's untraced BF16 run, when it completed: its dispatches, scratch,
    // routes and the times of its router and route selection.
    bool qwen4_bf16_sampled = false;
    uint32_t qwen4_router_dispatches = 0, qwen4_dispatches = 0;
    uint64_t qwen4_scratch = 0;
    double router_gpu_us = 0.0, router_wall_us = 0.0, select_us = 0.0;
    std::string qwen4_routes;
    // The three timed configurations as the report describes them, each from its own untraced
    // run of the first scenario: the slots and the kernels the plan of that very run resolved
    // the routes to, and its time. A configuration whose run did not complete has no sample.
    struct TimedConfig {
        const char *name;
        const char *legacy_key;  // in single_unwarmed_gpu_us
        WeightLayout layout;
        ExceptionBindingMode binding;
        bool sampled = false;   // the run completed, and gpu_us is its time
        double gpu_us = 0.0;
        bool resolved = false;  // the run's plan put every rank on `layout` slots bound as `binding`
        std::string gate_up_variant, down_variant;  // as the run's plan handed them on; empty for BF16
    };
    TimedConfig timed[3] = {
        {"bf16", "bf16", WeightLayout::kBf16RowMajor, ExceptionBindingMode::kNone, false, 0.0, false, "", ""},
        {"f11_control", "f11_scalar_s256", WeightLayout::kF11K, ExceptionBindingMode::kGlobalList, false, 0.0, false, "", ""},
        {"f11_dec4", "f11_dec4w_s0_dec4b_s0", WeightLayout::kF11K, ExceptionBindingMode::kBoundedWindow, false, 0.0,
         false, "", ""},
    };
    {
        const int before = g_failures;
        if (disp.has_resident_kernels()) {
            check_gpu_routes(disp);
            check_device_bounds(disp);
        } else {
            CommandBatch batch;
            ComputeError e;
            CHECK(disp.begin_batch(batch, e) && !disp.encode_route_select(batch, {}, {}, e) &&
                  e.field == "kernels" && batch.dispatches() == 0, "resident_unavailable", e.format());
        }
        const char *tag = "qwen4_shape";
        const MoeSublayerShape shape = kQwen4MoeSublayerShape;
        ExpertSet big;
        const bool built = build_expert_set(disp, shape, seed + 8000ull, big, err);
        CHECK(built, tag, err.format());
        if (built) {
            CHECK(big.packed.experts[0].gate_up.bytes.size() + big.packed.experts[0].down.bytes.size() == 4374528ull, tag,
                  "fixture slot is not the size of a Qwen4 slot");
        }
        const auto big_scenarios =
            built ? fixtures::sublayer_scenarios(big.loaded, 5, seed + 8100ull) : std::vector<fixtures::SublayerScenario>{};
        const auto x = fixtures::make_sublayer_input(shape.routed.hidden, seed + 8200ull);
        for (size_t si : {size_t{0}, size_t{2}}) {
            if (!built) break;  // no experts to run on
            const std::string name = std::string(tag) + "_" + big_scenarios[si].name;
            const auto router = fixtures::make_router(shape.routed.hidden, shape.routed.num_experts, big_scenarios[si].rows,
                                                      fixtures::kUnloadedBoost, seed + 8300ull);
            const auto shared = fixtures::make_shared_expert(shape.routed.hidden, shape.shared_inter,
                                                             big_scenarios[si].gate_boost, seed + 8400ull);
            DeviceLayer layer;
            const bool layer_loaded = load_layer(disp, shape, router, shared, layer, err);
            CHECK(layer_loaded, name.c_str(), err.format());
            if (!layer_loaded) continue;
            RunSpec spec;
            spec.slots = &big.bf16.slots;
            spec.trace_flags = kTraceAll;
            const SublayerRun bf16 = run_sublayer(disp, name + "_bf16", shape, layer, spec, x);
            if (!bf16.ok) continue;
            if (disp.has_resident_kernels()) {
                if (si == 0) {
                    check_f11_code_quartets(disp);
                    if (disp.has_bf16_panels())
                        check_mc_projection(disp, layer.router.weights, shape.routed.num_experts, shape.routed.hidden);
                    check_mc_projection(disp, layer.shared.gate_row, kSharedGateRows, shape.routed.hidden);
                    for (const auto *arrangement : {&big.bf16, &big.f11_global, &big.f11_bounded}) {
                        const auto &slot = arrangement->slots.front();
                        check_mc_projection(disp, slot.gate_up, 2 * shape.routed.inter, shape.routed.hidden);
                        check_mc_projection(disp, slot.down, shape.routed.hidden, shape.routed.inter);
                    }
                }
                check_resident_paths(disp, layer, big, x, bf16);
                if (si == 0) check_gathered_routes(disp, layer, big);
                check_chain(disp, layer, big, x);
            }
            const float dev_sig = fixtures::traced_sig_f32(bf16);
            fixtures::SublayerReference ref;
            const bool ref_ok = fixtures::moe_sublayer_ref(shape, router, shared, big.weights, x.data(), nullptr, ref, &dev_sig);
            CHECK(ref_ok, name.c_str(), "reference failed");
            if (!ref_ok) continue;
            CHECK(same_routes(bf16.selected, ref.routes, 8), name.c_str(),
                  "routes from the device's logits are " + ids_text(bf16.selected.expert_ids, 8) + ", the host's " +
                      ids_text(ref.routes.expert_ids, 8));
            if (expect_host(name, bf16, ref)) tally_unanchored(bf16);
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
            // The slots each configuration's routes resolve to: BF16, F11 on the whole list,
            // F11 on a window per block.
            const RunSpec *timed_specs[3] = {&spec, &control, &dec4};
            for (int c = 0; c < 3; ++c) {
                expect_ranks_on(name + "_" + timed[c].name, disp, shape, layer.shared, *timed_specs[c]->slots, bf16.routes,
                                timed[c].layout, timed[c].binding);
            }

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
            if (si == 0 && plain_bf16.ok) {
                qwen4_bf16_sampled = true;
                qwen4_router_dispatches = plain_bf16.router_timing.dispatches;
                qwen4_dispatches = plain_bf16.sublayer_dispatches;
                qwen4_scratch = plain_bf16.layout.total_bytes;
                router_gpu_us = plain_bf16.router_timing.gpu_seconds * 1e6;
                router_wall_us = plain_bf16.router_timing.wall_seconds * 1e6;
                select_us = plain_bf16.select_seconds * 1e6;
                qwen4_routes = ids_text(plain_bf16.routes.expert_ids, 8);
            }
            if (si == 0) {
                // Each timed run as its own plan resolved it, required to be what was asked for.
                const SublayerRun *plain[3] = {&plain_bf16, &plain_control, &plain_dec4};
                for (int c = 0; c < 3; ++c) {
                    TimedConfig &t = timed[c];
                    const SublayerRun &run = *plain[c];
                    if (!run.ok) continue;
                    t.sampled = true;
                    t.gpu_us = run.sublayer_timing.gpu_seconds * 1e6;
                    t.resolved = resolved_on(run, t.layout, t.binding);
                    CHECK(t.resolved, (name + "_" + t.name + "_plain").c_str(),
                          std::string("the timed run's routes did not all resolve to ") + weight_layout_name(t.layout) +
                              " slots bound as " + exception_binding_mode_name(t.binding));
                    if (t.layout != WeightLayout::kF11K) continue;
                    const bool as_asked = run.resolved.recorded &&
                                          same_variant(run.resolved.gate_up_variant, timed_specs[c]->gate_up_variant) &&
                                          same_variant(run.resolved.down_variant, timed_specs[c]->down_variant);
                    CHECK(as_asked, (name + "_" + t.name + "_plain").c_str(),
                          "the timed run's plan handed the dispatcher other kernels than the configuration's");
                    if (as_asked) {
                        t.gate_up_variant = f11_gemv_variant_name(run.resolved.gate_up_variant);
                        t.down_variant = f11_gemv_variant_name(run.resolved.down_variant);
                    }
                }
            }
        }
        reports.push_back({"sublayer_qwen4_shape", g_failures == before});
    }

    // The unanchored tally is over the runs whose anchored comparison found no difference, and
    // over every one of them: the two counts are of the same runs.
    CHECK(g_unanchored.runs == g_host_comparisons, "unanchored_tally",
          std::to_string(g_unanchored.runs) + " runs were tallied against the unanchored reference, " +
              std::to_string(g_host_comparisons) + " matched their anchored one");
    const bool all_passed = (g_failures == 0);
    // What the sweep's maximum sigmoid distance is a maximum over.
    const SigmoidPopulation sigmoid_host = host_sigmoid_population();
    const auto &caps = disp.device_caps();
    const auto &settings = disp.compiler_settings();
    // A run whose checks failed says so in `error` too, with the cases they failed in. The
    // messages of the checks themselves go to stderr.
    std::string error = "null";
    if (!all_passed) {
        std::string failed_cases;
        uint32_t failed_count = 0;
        for (const CaseReport &r : reports) {
            if (r.passed) continue;
            failed_cases += (failed_count++ ? ", " : "") + json_escape(r.name);
        }
        error = "{\"stage\": \"checks\", \"field\": \"\", \"message\": " +
                json_escape(std::to_string(g_failures) + " check(s) failed in " + std::to_string(failed_count) +
                            " case(s)") +
                ", \"failed_checks\": " + std::to_string(g_failures) + ", \"failed_cases\": [" + failed_cases + "]}";
    }
    // The fields after the header, "error" and "report_write", which persist_run_report writes.
    std::ostringstream js;
    js << "  \"kernel_sha256\": " << json_escape(settings.kernel_sha256) << ",\n";
    js << "  \"device\": " << json_escape(caps.name) << ",\n";
    js << "  \"math_mode\": " << json_escape(settings.math_mode) << ",\n";
    js << "  \"submissions\": " << g_submissions << ",\n";
    js << "  \"submissions_counted\": "
       << json_escape("batches this test committed itself and waited for; the combine cases that go through "
                      "Dispatcher::run_combine are submissions too and are not in the count")
       << ",\n";
    js << "  \"combine\": {\n";
    js << "    \"gates_checked\": " << sigmoid_gates << ",\n";
    // Over the gates where both sigmoids are normal and within the bound, as
    // sigmoid_max_ulp_population.rule says.
    js << "    \"sigmoid_max_ulp_vs_host\": " << json_count(sig_both_normal.gates != 0, sig_both_normal.max_ulp) << ",\n";
    // Every gate in one class, by judge_sigmoid: within the bound with both sigmoids normal, with
    // a host subnormal the device kept nonzero, with both zero; a host subnormal flushed to +0.0;
    // and refused. Each distance is over its own class, null when the class is empty.
    js << "    \"sigmoid_classes\": {\"both_normal\": {\"gates\": " << sig_both_normal.gates
       << ", \"max_ulp\": " << json_count(sig_both_normal.gates != 0, sig_both_normal.max_ulp)
       << "}, \"host_subnormal_device_nonzero\": {\"gates\": " << sig_host_subnormal_kept.gates
       << ", \"max_ulp\": " << json_count(sig_host_subnormal_kept.gates != 0, sig_host_subnormal_kept.max_ulp)
       << "}, \"both_zero\": {\"gates\": " << sig_both_zero.gates << "}, \"host_subnormal_flushed\": {\"gates\": "
       << sigmoid_flushed << "}, \"refused\": {\"gates\": " << (sigmoid_gates - sigmoid_measured - sigmoid_flushed)
       << "}},\n";
    js << "    \"sigmoid_bf16_diffs_vs_host\": " << sigmoid_bf16_diffs << ",\n";
    js << "    \"sigmoid_max_ulp_population\": {\n";
    js << "      \"rule\": "
       << json_escape("the maximum is over the gates whose FP32 sigmoid is a normal number on the host and on the "
                      "device and within the bound; a gate where either is zero or subnormal, or that is out of the "
                      "bound, is left out of it")
       << ",\n";
    js << "      \"finite_gates\": " << (sigmoid_host.normal + sigmoid_host.subnormal + sigmoid_host.zero) << ",\n";
    js << "      \"host_normal\": " << sigmoid_host.normal << ",\n";
    js << "      \"host_subnormal\": " << sigmoid_host.subnormal << ",\n";
    js << "      \"host_zero\": " << sigmoid_host.zero << ",\n";
    js << "      \"left_out_by_host_value\": " << (sigmoid_host.subnormal + sigmoid_host.zero) << ",\n";
    // What the device gives where the host's sigmoid is subnormal, by judge_sigmoid: +0.0, a
    // positive subnormal or a normal number within the bound, or refused. Null when not measured.
    js << "      \"host_subnormal_on_device\": {\"gates\": " << flush_gates << ", \"zero\": "
       << json_count(flush_measured, flush_zero) << ", \"subnormal\": " << json_count(flush_measured, flush_subnormal)
       << ", \"normal\": " << json_count(flush_measured, flush_normal)
       << ", \"illegal\": " << json_count(flush_measured, flush_illegal) << "}\n";
    js << "    }\n";
    js << "  },\n";
    js << "  \"sublayers_vs_host\": {\n";
    // Comparisons with the host: those asked for, those that ran on a sound, fully traced run,
    // and of these the ones that found no difference. The distances and the rounding count are
    // over the last alone, null when there is none.
    const bool host_matched_any = g_host_comparisons != 0;
    js << "    \"comparisons\": " << g_host_comparisons << ",\n";
    js << "    \"comparisons_attempted\": " << g_host_counts.attempted << ",\n";
    js << "    \"comparisons_completed\": " << g_host_counts.completed << ",\n";
    js << "    \"exp_max_ulp_allowed\": " << kExpMaxUlp << ",\n";
    js << "    \"silu_max_ulp\": " << json_count(host_matched_any, g_silu_max_ulp_vs_host) << ",\n";
    js << "    \"sigmoid_max_ulp\": " << json_count(host_matched_any, g_sig_max_ulp_vs_host) << ",\n";
    js << "    \"sigmoid_rounded_apart\": " << json_count(host_matched_any, g_sig_rounded_apart) << ",\n";
    const auto gate_or_null = [](uint32_t gate) {
        char buf[8];
        snprintf(buf, sizeof buf, "0x%04x", gate);
        return gate == kNoGate ? std::string("null") : json_escape(buf);
    };
    js << "    \"boundary_gate\": " << gate_or_null(boundary_gate) << ",\n";
    js << "    \"boundary_gate_rounds_apart\": "
       << (boundary_rounds_measured ? (boundary_gate_rounds_apart ? "true" : "false") : "null") << ",\n";
    // The first gate whose sigmoid rounds apart from the host's, by cause, from the sweep: a
    // normal sigmoid within the bound across a boundary, and a host subnormal flushed to +0.0.
    js << "    \"rounds_apart_examples\": {\"normal\": " << gate_or_null(normal_rounds_apart_gate)
       << ", \"flushed\": " << gate_or_null(flushed_rounds_apart_gate) << "},\n";
    // The sublayers on those gates (section 1b): whether the fixture was there, and for each
    // gate chosen whether its sublayer went through every comparison; null for no gate.
    const auto done_or_null = [](uint32_t gate, bool done) {
        return gate == kNoGate ? std::string("null") : std::string(done ? "true" : "false");
    };
    js << "    \"gate_sublayers\": {\"fixture_available\": " << (gate_sublayers_fixture ? "true" : "false")
       << ", \"normal_gate\": " << gate_or_null(gate_sublayer_normal)
       << ", \"normal_completed\": " << done_or_null(gate_sublayer_normal, gate_sublayer_normal_done)
       << ", \"flushed_gate\": " << gate_or_null(gate_sublayer_flushed)
       << ", \"flushed_completed\": " << done_or_null(gate_sublayer_flushed, gate_sublayer_flushed_done) << "},\n";
    // How to read the figures above: what the references were computed from, how the exp
    // stages were measured, and what the references would have differed in without the anchor.
    js << "    \"reference_anchor\": \"device_sigmoid\",\n";
    js << "    \"anchor_policy\": "
       << json_escape("each host reference computes its gated vector and its output from the FP32 sigmoid the device "
                      "traced for that run; the sigmoid itself is compared with the host's by distance, every stage "
                      "that does not come out of exp bit for bit")
       << ",\n";
    js << "    \"exp_distance_rule\": "
       << json_escape("SiLU and the sigmoid before their rounding: FP32 ULP distance from the host's value, at most "
                      "exp_max_ulp_allowed, and no distance where the device's and the host's value are both zero or "
                      "subnormal, since a device may flush a subnormal to zero")
       << ",\n";
    js << "    \"unanchored\": {\"what\": "
       << json_escape("the traced BF16 runs that were compared with a host reference, against the gated vector and the "
                      "output the host's own sigmoid gives; a difference is not a failure")
       << ", \"runs\": " << g_unanchored.runs << ", \"runs_differing\": " << g_unanchored.runs_differing
       << ", \"gated_elements_differing\": " << g_unanchored.gated_elements << ", \"out_elements_differing\": "
       << g_unanchored.out_elements << "},\n";
    const auto hex_or_null = [](bool have, uint32_t bits, int digits) {
        char buf[16];
        snprintf(buf, sizeof buf, "0x%0*x", digits, bits);
        return have ? json_escape(buf) : std::string("null");
    };
    js << "    \"boundary_gate_sigmoid_f32\": {\"host\": " << hex_or_null(true, boundary_sig_host, 8)
       << ", \"combine_alone\": " << hex_or_null(boundary_alone_measured, boundary_sig_alone, 8) << ", \"in_sublayer\": "
       << hex_or_null(boundary_composed_measured, boundary_sig_composed, 8) << "},\n";
    // The element is what "what" says only when the run left it under control: control_held
    // says whether it did, and the two words are null otherwise.
    const bool controlled_valid = controlled_ran && controlled_held;
    js << "    \"boundary_gate_controlled_element\": {\"what\": "
       << json_escape("an output element with a shared value of 1.0 and a routed sum of +0.0: the word the sigmoid "
                      "rounds to, as the device left it and as the unanchored reference has it")
       << ", \"control_held\": " << (controlled_ran ? (controlled_held ? "true" : "false") : "null")
       << ", \"out\": " << hex_or_null(controlled_valid, controlled_out, 4) << ", \"unanchored_reference_out\": "
       << hex_or_null(controlled_valid, controlled_out_unanchored, 4) << "}\n";
    js << "  },\n";
    js << "  \"qwen4_sublayer\": {\n";
    // Each figure of a run that did not complete is null, never the zero it started as.
    const auto f64_or_null = [](bool have, double v) { return have ? json_f64_sci(v) : std::string("null"); };
    js << "    \"router_dispatches\": " << json_count(qwen4_bf16_sampled, qwen4_router_dispatches) << ",\n";
    js << "    \"sublayer_dispatches\": " << json_count(qwen4_bf16_sampled, qwen4_dispatches) << ",\n";
    js << "    \"scratch_bytes\": " << json_count(qwen4_bf16_sampled, qwen4_scratch) << ",\n";
    js << "    \"routes\": " << (qwen4_bf16_sampled ? json_escape(qwen4_routes) : std::string("null")) << ",\n";
    js << "    \"route_sync_single_unwarmed_us\": {\"router_gpu\": " << f64_or_null(qwen4_bf16_sampled, router_gpu_us)
       << ", \"router_commit_to_done\": " << f64_or_null(qwen4_bf16_sampled, router_wall_us) << ", \"host_select\": "
       << f64_or_null(qwen4_bf16_sampled, select_us) << "},\n";
    js << "    \"single_unwarmed_gpu_us\": {\"bf16\": " << f64_or_null(timed[0].sampled, timed[0].gpu_us)
       << ", \"f11_scalar_s256\": " << f64_or_null(timed[1].sampled, timed[1].gpu_us)
       << ", \"f11_dec4w_s0_dec4b_s0\": " << f64_or_null(timed[2].sampled, timed[2].gpu_us) << "},\n";
    // What the two timing fields above hold, under names that say it.
    js << "    \"timing_samples\": {\n";
    js << "      \"what\": "
       << json_escape("one untraced submission of each configuration, timed once, after the traced run of the same "
                      "configuration in this process; not warmed up in a controlled way and not repeated")
       << ",\n";
    js << "      \"f11_variants\": \"requested\",\n";
    js << "      \"f11_variants_note\": "
       << json_escape("the dispatcher does not report which kernel a batch ran; weight_layout, exception_binding and "
                      "the variants are what the plan of the timed run itself resolved the routes to and handed the "
                      "dispatcher, null when that run did not complete or resolved them otherwise")
       << ",\n";
    js << "      \"configurations\": [\n";
    for (int c = 0; c < 3; ++c) {
        const TimedConfig &t = timed[c];
        const auto or_null = [](bool have, const std::string &s) { return have ? json_escape(s) : std::string("null"); };
        js << "        {\"name\": " << json_escape(t.name) << ", \"single_unwarmed_gpu_us_key\": " << json_escape(t.legacy_key)
           << ", \"sampled\": " << (t.sampled ? "true" : "false")
           << ", \"weight_layout\": " << or_null(t.resolved, weight_layout_name(t.layout))
           << ", \"exception_binding\": " << or_null(t.resolved, exception_binding_mode_name(t.binding))
           << ", \"requested_gate_up_variant\": " << or_null(!t.gate_up_variant.empty(), t.gate_up_variant)
           << ", \"requested_down_variant\": " << or_null(!t.down_variant.empty(), t.down_variant)
           << ", \"gpu_us\": " << f64_or_null(t.sampled, t.gpu_us) << "}" << (c + 1 < 3 ? "," : "") << "\n";
    }
    js << "      ]\n";
    js << "    }\n";
    js << "  },\n";
    js << "  \"cases\": [\n";
    for (size_t i = 0; i < reports.size(); ++i) {
        js << "    {\"name\": " << json_escape(reports[i].name) << ", \"passed\": "
           << (reports[i].passed ? "true" : "false") << "}" << (i + 1 < reports.size() ? "," : "") << "\n";
    }
    js << "  ],\n";
    js << "  \"failures_count\": " << g_failures << "\n";
    if (!persist_run_report(header, json_path, runs_dir, report_name, all_passed, error,
                            [&](bool) { return js.str(); })) {
        return 1;
    }
    if (all_passed) {
        printf("test_sublayer: PASS (%s, %zu cases, %llu batches committed and waited for, Qwen4 sublayer: %u + %u "
               "dispatches, %llu scratch bytes, sigmoid of %u finite gates: within %u ULP of the host where both values "
               "are normal (the host's is for %u gates, subnormal for %u, zero for %u), %u rounded differently; "
               "sublayers against host references anchored at the device's sigmoid, exp stages within %u ULP: %u of "
               "%u runs differ from the unanchored reference)\n",
               caps.name.c_str(), reports.size(), static_cast<unsigned long long>(g_submissions), qwen4_router_dispatches,
               qwen4_dispatches, static_cast<unsigned long long>(qwen4_scratch), sigmoid_gates, sig_both_normal.max_ulp,
               sigmoid_host.normal, sigmoid_host.subnormal, sigmoid_host.zero, sigmoid_bf16_diffs, kExpMaxUlp,
               g_unanchored.runs_differing, g_unanchored.runs);
        return 0;
    }
    fprintf(stderr, "test_sublayer: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
