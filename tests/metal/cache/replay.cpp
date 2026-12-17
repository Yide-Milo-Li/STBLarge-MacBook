// The streaming MoE replay of Phase 3.5 on a device: a route trace is replayed token by token
// through MoeReplay (models/qwen4_moe/metal/moe_replay.h), with the routed experts streamed from
// the F11 store into the expert cache. docs/metal/moe-replay.md describes the modes and the report.
//
//   --mode correct   On every --check-every-th token and on the last one, every layer is computed
//                    again the Phase 2 way (a router batch, then one batch for the whole sublayer,
//                    on slots read straight from the store and bound by the full scan) and every
//                    stage of the two is compared bit for bit. The hinted reads are left to land
//                    before the layer goes on (unless --no-settle), so the cache's counts must be
//                    the simulator's for the same trace, capacity and prefetch mode.
//   --mode time      The first --warmup tokens run untimed; for each token after them the report
//                    holds the wall time and its parts, the SSD bytes and the lookups' outcomes.
//                    Nothing is compared. A --pair selected whose policy fell back is refused.
//
// Exit status: 0 passed, 1 failed, 2 bad usage. --json receives the report either way.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/f11_format.h"
#include "host_env.h"
#include "metal/cache/cache_sim.h"
#include "metal/cache/expert_cache.h"
#include "metal/cache/route_trace.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/types.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/expert_stream.h"
#include "models/qwen4_moe/metal/f11_policy.h"
#include "models/qwen4_moe/metal/moe_replay.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "report.h"

#ifndef STBL_REPO_REVISION
#define STBL_REPO_REVISION "unknown"
#endif

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
namespace env = stbl::metal::compute::selection;
using stbl::metal::compute::report::json_escape;

// The expert cache's share of the Phase 0 memory budget (Gate E): 6,857 Qwen4 slots.
constexpr uint64_t kCacheBudgetBytes = 29996138496ull;

uint64_t g_checks = 0;
std::vector<std::string> g_failures;
// The directories the run was given, and the working and home directories: a message of the
// store or of a file read can name them, and neither the report nor the log should.
stbl::metal::compute::report::PathRedactor g_paths;

void check(bool ok, const std::string &name, const std::string &detail) {
    ++g_checks;
    if (ok) return;
    const std::string text = g_paths.apply(name + ": " + detail);
    fprintf(stderr, "FAIL %s\n", text.c_str());
    if (g_failures.size() < 64) g_failures.push_back(text);
}

std::string u64(uint64_t v) {
    return std::to_string(v);
}

std::string num(double v, int digits = 3) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.*f", digits, v);
    return buf;
}

struct Args {
    std::string ckpt, f11, f11res, kernels, trace, json;
    std::string mode;
    std::string spec = "production";
    std::string pair = "selected";
    std::string prefetch = "none";
    std::string block_check = "records";
    std::string run_label;
    uint32_t capacity = 0;      // 0: the budget's slots, at most one per key
    uint32_t readers = 8;
    uint64_t tokens = 0;        // 0: every decode record
    uint64_t warmup = 200;      // time mode
    uint64_t check_every = 50;  // correct mode
    uint64_t seed = 1;
    double input_scale = 0.125;
    bool settle = true;         // correct mode
    // A test's injection: before the commit of the batch that runs `layer`'s routed experts in
    // token `token`, one of its bindings is replaced, on `count` attempts in a row.
    bool stale = false;
    uint64_t stale_token = 0;
    uint32_t stale_layer = 0, stale_count = 0;
};

bool parse_u64(const std::string &text, uint64_t &out) {
    return stbl::metal::compute::report::parse_u64_strict(text, out);
}

bool parse_u32(const std::string &text, uint32_t &out) {
    uint64_t v = 0;
    if (!parse_u64(text, v) || v > UINT32_MAX) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

std::vector<std::string> split(const std::string &text, char sep) {
    std::vector<std::string> out;
    size_t at = 0;
    for (;;) {
        const size_t next = text.find(sep, at);
        out.push_back(text.substr(at, next == std::string::npos ? std::string::npos : next - at));
        if (next == std::string::npos) return out;
        at = next + 1;
    }
}

bool parse_args(int argc, char **argv, Args &a, std::string &error) {
    for (int i = 1; i < argc; ++i) {
        const std::string opt = argv[i];
        if (opt == "--no-settle") {
            a.settle = false;
            continue;
        }
        if (i + 1 >= argc) {
            error = "option " + opt + " needs a value";
            return false;
        }
        const std::string val = argv[++i];
        bool ok = true;
        if (opt == "--ckpt") a.ckpt = val;
        else if (opt == "--f11") a.f11 = val;
        else if (opt == "--f11res") a.f11res = val;
        else if (opt == "--kernels") a.kernels = val;
        else if (opt == "--trace") a.trace = val;
        else if (opt == "--json") a.json = val;
        else if (opt == "--mode") a.mode = val;
        else if (opt == "--spec") a.spec = val;
        else if (opt == "--pair") a.pair = val;
        else if (opt == "--prefetch") a.prefetch = val;
        else if (opt == "--block-check") a.block_check = val;
        else if (opt == "--run-label") a.run_label = val;
        else if (opt == "--capacity") ok = parse_u32(val, a.capacity);
        else if (opt == "--readers") ok = parse_u32(val, a.readers);
        else if (opt == "--tokens") ok = parse_u64(val, a.tokens);
        else if (opt == "--warmup") ok = parse_u64(val, a.warmup);
        else if (opt == "--check-every") ok = parse_u64(val, a.check_every);
        else if (opt == "--seed") ok = parse_u64(val, a.seed);
        else if (opt == "--input-scale") {
            char *end = nullptr;
            a.input_scale = strtod(val.c_str(), &end);
            ok = !val.empty() && !*end && isfinite(a.input_scale) && a.input_scale > 0.0;
        } else if (opt == "--stale-binding") {
            const std::vector<std::string> parts = split(val, ':');
            ok = parts.size() == 3 && parse_u64(parts[0], a.stale_token) && parse_u32(parts[1], a.stale_layer) &&
                 parse_u32(parts[2], a.stale_count) && a.stale_count >= 1 && a.stale_count <= 2;
            a.stale = ok;
        } else {
            error = "unknown option " + opt;
            return false;
        }
        if (!ok) {
            error = "bad value for " + opt + ": " + val;
            return false;
        }
    }
    if (a.ckpt.empty() || a.f11.empty() || a.kernels.empty() || a.trace.empty() || a.json.empty()) {
        error = "--ckpt, --f11, --kernels, --trace and --json are required";
        return false;
    }
    if (a.mode != "correct" && a.mode != "time") {
        error = "--mode is correct or time";
        return false;
    }
    if (a.spec != "production" && a.spec != "registry") {
        error = "--spec is production or registry";
        return false;
    }
    if (a.block_check != "records" && a.block_check != "full_scan") {
        error = "--block-check is records or full_scan";
        return false;
    }
    if (a.readers == 0 || a.check_every == 0) {
        error = "--readers and --check-every need at least 1";
        return false;
    }
    if (a.mode == "time" && (a.stale || !a.settle)) {
        error = "--stale-binding and --no-settle belong to --mode correct";
        return false;
    }
    if (!stbl::metal::compute::report::safe_identifier(a.run_label.empty() ? "x" : a.run_label)) {
        error = "--run-label takes letters, digits, '.', '_' and '-'";
        return false;
    }
    return true;
}

bool parse_prefetch(const std::string &text, cache::PrefetchMode &mode, uint32_t &n) {
    const std::vector<std::string> parts = split(text, ':');
    n = 0;
    if (!cache::parse_prefetch(parts[0], mode)) return false;
    if (mode == cache::PrefetchMode::kLookahead) return parts.size() == 2 && parse_u32(parts[1], n) && n > 0;
    return parts.size() == 1;
}

const F11GemvVariant kGdGateUp{F11DecodeKind::kDec4Words, 0u};
const F11GemvVariant kGdDown{F11DecodeKind::kDec4Bytes, 0u};

bool same_variant(const F11GemvVariant &a, const F11GemvVariant &b) {
    return a.decode == b.decode && a.stage_words == b.stage_words;
}

struct Pair {
    F11GemvVariant gate_up = kF11ControlVariant;
    F11GemvVariant down = kF11ControlVariant;
    bool qualified = false;  // the device policy selects the qualified pair for this shape
};

// "selected" is the policy of this device and must be the qualified pair: a run that fell back to
// scalar would be reported under the wrong name. "scalar" is the rollback pair on purpose, and
// "gd" the qualified kernels by name, for a device or a shape the policy does not qualify.
bool make_pair(const std::string &name, const Dispatcher &disp, const MoeSublayerShape &shape, Pair &out, std::string &error) {
    out = Pair{};
    MoeSublayerRequest probe;
    probe.shape = shape;
    F11Policy::selected(disp).bind(probe);
    out.qualified = same_variant(probe.gate_up_variant, kGdGateUp) && same_variant(probe.down_variant, kGdDown);
    if (name == "scalar") return true;
    if (name == "gd") {
        out.gate_up = kGdGateUp;
        out.down = kGdDown;
        return true;
    }
    if (name == "selected") {
        if (!out.qualified) {
            error = "the device policy fell back to " + f11_gemv_variant_name(probe.gate_up_variant) + " / " +
                    f11_gemv_variant_name(probe.down_variant) + " for this device and shape; a run asked for the selected "
                    "pair is refused";
            return false;
        }
        out.gate_up = probe.gate_up_variant;
        out.down = probe.down_variant;
        return true;
    }
    error = "unknown pair " + name + " (selected, scalar or gd)";
    return false;
}

uint8_t *bytes_of(const DeviceBuffer &b) {
    return static_cast<uint8_t *>(b.contents());
}

// Bytes that differ between the replay and the reference, by the stage that wrote them.
struct StageDiffs {
    uint64_t logits = 0, shared_gate_up = 0, shared_mid = 0, shared_down = 0, shared_gate = 0;
    uint64_t routed_gate_up = 0, routed_mid = 0, routed_down = 0, routed_sum = 0, output = 0;
    uint64_t other = 0;  // scratch bytes outside every stage's region
    uint64_t total() const {
        return logits + shared_gate_up + shared_mid + shared_down + shared_gate + routed_gate_up + routed_mid + routed_down +
               routed_sum + output + other;
    }
    void add(const StageDiffs &d) {
        logits += d.logits;
        shared_gate_up += d.shared_gate_up;
        shared_mid += d.shared_mid;
        shared_down += d.shared_down;
        shared_gate += d.shared_gate;
        routed_gate_up += d.routed_gate_up;
        routed_mid += d.routed_mid;
        routed_down += d.routed_down;
        routed_sum += d.routed_sum;
        output += d.output;
        other += d.other;
    }
    std::string json() const {
        return "{\"logits\": " + u64(logits) + ", \"shared_gate_up\": " + u64(shared_gate_up) + ", \"shared_mid\": " +
               u64(shared_mid) + ", \"shared_down\": " + u64(shared_down) + ", \"shared_gate\": " + u64(shared_gate) +
               ", \"routed_gate_up\": " + u64(routed_gate_up) + ", \"routed_mid\": " + u64(routed_mid) + ", \"routed_down\": " +
               u64(routed_down) + ", \"routed_sum\": " + u64(routed_sum) + ", \"output\": " + u64(output) + ", \"other\": " +
               u64(other) + "}";
    }
};

uint64_t count_diff(const uint8_t *a, const uint8_t *b, uint64_t n) {
    uint64_t d = 0;
    for (uint64_t i = 0; i < n; ++i) d += a[i] != b[i];
    return d;
}

// The Phase 2 path for one layer: the route's slots read straight from the store into a buffer of
// their own and bound by the full scan, a private exception list with the format's slack and no
// guard, a router batch that is waited for, then one batch for the whole sublayer. It reads the
// replay's staged residents and layer inputs, so both paths run on the same weights and input.
struct Reference {
    const Dispatcher &disp;
    const WeightStore &store;
    MoeSublayerShape shape;
    Pair pair;
    MoeSublayerLayout layout;
    uint64_t slot_bytes = 0, out_bytes = 0;
    DeviceBuffer slots, exceptions, scratch, out;

    Reference(const Dispatcher &d, const WeightStore &s, const MoeSublayerShape &sh, const Pair &p)
        : disp(d), store(s), shape(sh), pair(p) {}

    bool open(const StoreSlotCatalog &catalog, std::string &error) {
        slot_bytes = catalog.slot_bytes();
        out_bytes = static_cast<uint64_t>(shape.routed.hidden) * 2ull;
        const uint64_t list = catalog.exception_bytes();
        ComputeError err;
        if (!moe_sublayer_layout(shape, kMoeTraceNone, layout, err) ||
            !disp.alloc_shared(static_cast<uint64_t>(shape.routed.top_k) * slot_bytes, slots, err) ||
            !disp.alloc_shared(list + f11::kSlack, exceptions, err) || !disp.alloc_shared(layout.total_bytes, scratch, err) ||
            !disp.alloc_shared(out_bytes, out, err)) {
            error = err.format();
            return false;
        }
        Error werr;
        if (list != 0 && !store.read_into(ByteRange{catalog.exception_file(), 0, list}, bytes_of(exceptions),
                                           static_cast<size_t>(list), werr)) {
            error = werr.format();
            return false;
        }
        memset(bytes_of(exceptions) + list, 0, f11::kSlack);
        return true;
    }

    bool load(uint32_t layer, const uint16_t *route, std::vector<ReadyExpertSlot> &ready, std::string &error) {
        ready.clear();
        for (uint32_t rank = 0; rank < shape.routed.top_k; ++rank) {
            ExpertDescriptor d;
            Error werr;
            const uint64_t at = static_cast<uint64_t>(rank) * slot_bytes;
            if (!store.locate_expert(ExpertGroup::kMain, layer, route[rank], d, werr) || d.projections.size() != 2 ||
                d.slot_range.length != slot_bytes ||
                !store.read_into(d.slot_range, bytes_of(slots) + at, static_cast<size_t>(slot_bytes), werr)) {
                error = "direct load of layer " + std::to_string(layer) + " expert " + std::to_string(route[rank]) + ": " +
                        werr.format();
                return false;
            }
            ReadyExpertSlot slot;
            slot.expert_id = route[rank];
            slot.physical_slot = rank;
            ReadyProjection *projections[2] = {&slot.gate_up, &slot.down};
            for (uint32_t p = 0; p < 2; ++p) {
                const ExpertProjectionDescriptor &pd = d.projections[p];
                const F11KBinding binding{at + pd.relative_offset, pd.rows, pd.k, pd.exception_range.offset,
                                          pd.exception_range.length};
                ComputeError err;
                if (!disp.bind_f11_k_block(slots, binding, err)) {
                    error = "direct bind of layer " + std::to_string(layer) + " expert " + std::to_string(route[rank]) + ": " +
                            err.format();
                    return false;
                }
                ReadyProjection &rp = *projections[p];
                rp.layout = WeightLayout::kF11K;
                rp.weights = &slots;
                rp.weights_slice = slots.slice(at + pd.relative_offset, pd.packed_bytes);
                rp.exception_mode = ExceptionBindingMode::kGlobalList;
                rp.exceptions = &exceptions;
                rp.exceptions_slice = exceptions.slice(0, exceptions.bytes());
                rp.exception_base = pd.exception_range.offset;
                rp.exception_length = pd.exception_range.length;
            }
            ready.push_back(slot);
        }
        return true;
    }

    // Runs `layer` on `route` into this reference's scratch and output.
    bool run(const MoeReplay &replay, uint32_t layer, const uint16_t *route, std::string &error) {
        std::vector<ReadyExpertSlot> ready;
        if (!load(layer, route, ready, error)) return false;
        // Poisoned as the replay's slices were: a dispatch that did not run leaves the poison in
        // one image only, unless it ran in neither, which the dispatch counts rule out.
        memset(scratch.contents(), 0xEE, static_cast<size_t>(scratch.bytes()));
        memset(out.contents(), 0xEE, static_cast<size_t>(out.bytes()));
        const BufferSlice scratch_slice = scratch.slice(0, layout.total_bytes);
        ComputeError err;
        GemvTiming timing;

        RouterRequest router;
        router.shape = shape;
        router.router = &replay.router(layer);
        router.input = &replay.inputs();
        router.input_slice = replay.input_slice(layer);
        router.scratch = &scratch;
        router.scratch_slice = scratch_slice;
        CommandBatch first;
        RouterPlan router_plan;
        if (!disp.begin_batch(first, err) || !encode_router(disp, first, router, router_plan, err) ||
            !disp.commit(first, err) || !disp.wait(first, timing, err) || timing.dispatches != 1) {
            error = "reference router of layer " + std::to_string(layer) + ": " + err.format();
            return false;
        }
        RouteSelection discarded;
        if (!select_routes(reinterpret_cast<const uint16_t *>(bytes_of(scratch) + layout.logits_bf16), shape.routed,
                           discarded, nullptr, err)) {
            error = "reference routes of layer " + std::to_string(layer) + ": " + err.format();
            return false;
        }

        MoeSublayerRequest req;
        req.shape = shape;
        req.parts = kMoePartsAll;
        for (uint32_t rank = 0; rank < shape.routed.top_k; ++rank) {
            req.expert_ids[rank] = route[rank];
            req.weights[rank] = replay.config().rank_weights[rank];
        }
        req.slots = ready.data();
        req.slot_count = ready.size();
        req.gate_up_variant = pair.gate_up;
        req.down_variant = pair.down;
        req.shared = &replay.shared(layer);
        req.router = &replay.router(layer);
        req.input = &replay.inputs();
        req.input_slice = replay.input_slice(layer);
        req.scratch = &scratch;
        req.scratch_slice = scratch_slice;
        req.output = &out;
        req.output_slice = out.slice(0, out_bytes);
        CommandBatch second;
        MoeSublayerPlan plan;
        const uint32_t want = 2 * shape.routed.top_k + 7;
        if (!disp.begin_batch(second, err) || !encode_moe_sublayer(disp, second, req, plan, err) ||
            !disp.commit(second, err) || !disp.wait(second, timing, err)) {
            error = "reference sublayer of layer " + std::to_string(layer) + ": " + err.format();
            return false;
        }
        if (timing.dispatches != want) {
            error = "reference sublayer of layer " + std::to_string(layer) + " ran " + std::to_string(timing.dispatches) +
                    " dispatches, not " + std::to_string(want);
            return false;
        }
        return true;
    }

    // The replay's images of `layer` against this reference's. `where` names the first difference.
    StageDiffs compare(const MoeReplay &replay, uint32_t layer, std::string &where) const {
        StageDiffs d;
        where.clear();
        const uint8_t *a = bytes_of(replay.scratch()) + replay.scratch_slice(layer).offset_bytes;
        const uint8_t *b = bytes_of(scratch);
        const uint64_t hidden = static_cast<uint64_t>(shape.routed.hidden), inter = static_cast<uint64_t>(shape.routed.inter);
        const uint64_t shared_inter = static_cast<uint64_t>(shape.shared_inter);
        const auto region = [&](const char *name, uint64_t offset, uint64_t bytes, uint64_t &count) {
            const uint64_t n = count_diff(a + offset, b + offset, bytes);
            if (n != 0 && where.empty()) where = name;
            count += n;
        };
        region("logits", layout.logits_bf16, static_cast<uint64_t>(shape.routed.num_experts) * 2ull, d.logits);
        region("shared_gate_up", layout.shared_gate_up_bf16, shared_inter * 4ull, d.shared_gate_up);
        region("shared_mid", layout.shared_mid_bf16, shared_inter * 2ull, d.shared_mid);
        region("shared_down", layout.shared_down_bf16, hidden * 2ull, d.shared_down);
        region("shared_gate", layout.shared_gate_bf16, static_cast<uint64_t>(kSharedGateRows) * 2ull, d.shared_gate);
        const RoutedScratchLayout &r = layout.routed_layout;
        for (uint32_t rank = 0; rank < shape.routed.top_k; ++rank) {
            const std::string at = " rank " + std::to_string(rank);
            region(("routed_gate_up" + at).c_str(), layout.routed + r.gate_up_bf16 + r.gate_up_bf16_stride * rank, inter * 4ull,
                   d.routed_gate_up);
            region(("routed_mid" + at).c_str(), layout.routed + r.mid_bf16 + r.mid_bf16_stride * rank, inter * 2ull, d.routed_mid);
            region(("routed_down" + at).c_str(), layout.routed + r.down_bf16 + r.down_bf16_stride * rank, hidden * 2ull,
                   d.routed_down);
        }
        region("routed_sum", layout.routed_sum_bf16, hidden * 2ull, d.routed_sum);
        d.output = count_diff(bytes_of(replay.outputs()) + replay.output_slice(layer).offset_bytes, bytes_of(out), out_bytes);
        if (d.output != 0 && where.empty()) where = "output";
        // Anything else of the scratch, such as the padding between regions, must agree too.
        if (d.total() == 0) {
            d.other = count_diff(a, b, layout.total_bytes);
            if (d.other != 0) where = "scratch bytes outside the stage regions";
        }
        return d;
    }
};

// Interpolated at q x (n - 1), as the Phase 2.7 reports take their quantiles.
double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double pos = q * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(floor(pos));
    const size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

// One metric of the timed tokens: its samples in token order, to three decimals, and the summary
// of exactly those rounded values, so a checker can recompute it from the report alone.
struct Metric {
    const char *name;
    std::vector<double> samples;

    void add(double v) { samples.push_back(round(v * 1000.0) / 1000.0); }
    std::string summary_json() const {
        double sum = 0.0, lo = 0.0, hi = 0.0;
        for (size_t i = 0; i < samples.size(); ++i) {
            sum += samples[i];
            lo = i ? std::min(lo, samples[i]) : samples[i];
            hi = i ? std::max(hi, samples[i]) : samples[i];
        }
        return "{\"p50\": " + num(quantile(samples, 0.50)) + ", \"p95\": " + num(quantile(samples, 0.95)) + ", \"mean\": " +
               num(samples.empty() ? 0.0 : sum / static_cast<double>(samples.size())) + ", \"min\": " + num(lo) + ", \"max\": " +
               num(hi) + "}";
    }
    std::string samples_json() const {
        std::string j = "[";
        for (size_t i = 0; i < samples.size(); ++i) j += (i ? "," : "") + num(samples[i]);
        return j + "]";
    }
};

std::string counts_json(uint64_t accesses, uint64_t hits, uint64_t prefetch_hits, uint64_t demand_misses,
                        uint64_t prefetch_reads, uint64_t wasted, uint64_t evictions) {
    return "{\"accesses\": " + u64(accesses) + ", \"hits\": " + u64(hits) + ", \"prefetch_hits\": " + u64(prefetch_hits) +
           ", \"demand_misses\": " + u64(demand_misses) + ", \"prefetch_reads\": " + u64(prefetch_reads) +
           ", \"wasted_prefetches\": " + u64(wasted) + ", \"evictions\": " + u64(evictions) + "}";
}

std::string stats_json(const cache::CacheStats &s) {
    const auto per_load = [&](uint64_t ns) { return s.loads ? static_cast<double>(ns) / 1e3 / static_cast<double>(s.loads) : 0.0; };
    return "{\"lookups\": " + u64(s.lookups) + ", \"hits\": " + u64(s.hits) + ", \"prefetch_hits\": " + u64(s.prefetch_hits) +
           ", \"demand_misses\": " + u64(s.demand_misses) + ", \"prefetch_reads\": " + u64(s.prefetch_reads) +
           ", \"prefetch_skipped\": " + u64(s.prefetch_skipped) + ", \"wasted_prefetches\": " + u64(s.wasted_prefetches) +
           ", \"cancelled_reads\": " + u64(s.cancelled_reads) + ", \"evictions\": " + u64(s.evictions) + ", \"loads\": " +
           u64(s.loads) + ", \"failed_loads\": " + u64(s.failed_loads) + ", \"read_bytes\": " + u64(s.read_bytes) +
           ", \"quarantined_slots\": " + u64(s.quarantined_slots) + ", \"peak_pinned_slots\": " + u64(s.peak_pinned_slots) +
           ", \"read_us_per_load\": " + num(per_load(s.read_ns)) + ", \"crc_us_per_load\": " + num(per_load(s.crc_ns)) +
           ", \"bind_us_per_load\": " + num(per_load(s.bind_ns)) + "}";
}

// The trace's first `tokens` decode records, with every record before them: what the replay runs.
cache::RouteTrace head_of(const cache::RouteTrace &t, uint64_t tokens) {
    cache::RouteTrace out;
    out.header = t.header;
    out.prefill_records = t.prefill_records;
    out.decode_records = tokens;
    const uint64_t records = out.records();
    const uint64_t per_ids = static_cast<uint64_t>(t.header.layers) * t.header.top_k;
    const uint64_t per_scores = static_cast<uint64_t>(t.header.layers) * t.header.experts;
    out.ids.assign(t.ids.begin(), t.ids.begin() + static_cast<std::ptrdiff_t>(records * per_ids));
    if (!t.lookahead1.empty()) {
        out.lookahead1.assign(t.lookahead1.begin(), t.lookahead1.begin() + static_cast<std::ptrdiff_t>(records * per_scores));
    }
    if (!t.lookahead2.empty()) {
        out.lookahead2.assign(t.lookahead2.begin(), t.lookahead2.begin() + static_cast<std::ptrdiff_t>(records * per_scores));
    }
    return out;
}

int usage(const std::string &error) {
    fprintf(stderr, "replay: %s\n", error.c_str());
    fprintf(stderr,
            "usage: replay --mode correct|time --ckpt DIR --f11 DIR [--f11res DIR] --kernels FILE --trace FILE --json FILE\n"
            "         [--spec production|registry] [--pair selected|scalar|gd] [--capacity SLOTS]\n"
            "         [--prefetch none|oracle|previous|lookahead:N] [--readers N] [--block-check records|full_scan]\n"
            "         [--tokens N] [--seed N] [--input-scale X] [--run-label TEXT]\n"
            "         correct: [--check-every N] [--no-settle] [--stale-binding TOKEN:LAYER:COUNT]\n"
            "         time:    [--warmup N]\n");
    return 2;
}

}  // namespace

int main(int argc, char **argv) {
    Args args;
    std::string error;
    if (!parse_args(argc, argv, args, error)) return usage(error);
    cache::PrefetchMode prefetch = cache::PrefetchMode::kNone;
    uint32_t prefetch_n = 0;
    if (!parse_prefetch(args.prefetch, prefetch, prefetch_n)) return usage("--prefetch is none, oracle, previous or lookahead:N");
    const bool timing = args.mode == "time";
    const bool settle = !timing && args.settle && prefetch != cache::PrefetchMode::kNone;

    std::string stage = "dispatcher_create", device, kernel_sha, revision, trace_sha;
    const std::string started = stbl::metal::compute::report::utc_now_iso();
    env::HostEnvironment host;
    cache::RouteTrace trace;
    MoeSublayerShape shape = kQwen4MoeSublayerShape;
    Pair pair;
    uint32_t layers = 0, capacity = 0;
    uint64_t slot_bytes = 0, tokens = 0, warmup = 0, replayed = 0;
    bool comparable = false, matches = false, have_sim = false;
    cache::CacheStats totals;
    cache::SimResult sim;
    // correct mode
    uint64_t checked_tokens = 0, layers_compared = 0, nonfinite_words = 0, rebuilt = 0, injections = 0;
    StageDiffs diffs;
    std::string output_sha;
    // time mode
    Metric m_wall{"wall_us", {}}, m_gpu{"gpu_us", {}}, m_batch{"batch_us", {}}, m_read{"read_wait_us", {}},
        m_host{"host_us", {}}, m_select{"select_us", {}}, m_lookup{"lookup_us", {}}, m_encode{"encode_us", {}};
    std::vector<uint64_t> s_bytes, s_hits, s_prefetch_hits, s_misses, s_late, s_stalled;
    cache::CacheStats timed_before, timed_after;
    uint64_t timed_late_prefetch = 0, timed_late_hits = 0, timed_stalled = 0, timed_guesses = 0;
    double timed_seconds = 0.0;
    uint64_t sample_blocks = 0, resident_bytes = 0, dispatches_per_token = 0;

    const auto finish = [&](const std::string &fatal) {
        if (!fatal.empty()) check(false, stage, fatal);
        env::capture_host_environment_end(host);
        const bool passed = g_failures.empty();
        const auto ints = [](const std::vector<uint64_t> &v) {
            std::string j = "[";
            for (size_t i = 0; i < v.size(); ++i) j += (i ? "," : "") + u64(v[i]);
            return j + "]";
        };
        const cache::RouteTraceHeader &h = trace.header;
        std::string j = "{\n";
        j += "  \"schema_version\": 1,\n  \"kind\": \"phase3_moe_replay\",\n";
        j += "  \"status\": " + json_escape(passed ? "passed" : "failed") + ",\n";
        j += "  \"passed\": " + std::string(passed ? "true" : "false") + ",\n";
        j += "  \"mode\": " + json_escape(args.mode) + ",\n";
        j += "  \"run_label\": " + json_escape(args.run_label) + ",\n";
        j += "  \"started_utc\": " + json_escape(started) + ",\n";
        j += "  \"finished_utc\": " + json_escape(stbl::metal::compute::report::utc_now_iso()) + ",\n";
        j += "  \"repo_revision\": " + json_escape(STBL_REPO_REVISION) + ",\n";
        j += "  \"checkpoint_revision\": " + json_escape(revision) + ",\n";
        j += "  \"device\": " + json_escape(device) + ",\n";
        j += "  \"kernel_sha256\": " + json_escape(kernel_sha) + ",\n";
        j += "  \"spec\": " + json_escape(args.spec) + ",\n";
        j += "  \"environment\": " + env::host_environment_json(host) + ",\n";
        j += "  \"trace\": {\"sha256\": " + json_escape(trace_sha) + ", \"workload\": " + json_escape(h.workload) +
             ", \"synthetic\": " + (h.synthetic() ? "true" : "false") + ", \"model_revision\": " + json_escape(h.model_revision) +
             ", \"engine_revision\": " + json_escape(h.engine_revision) + ", \"layers\": " + u64(h.layers) + ", \"experts\": " +
             u64(h.experts) + ", \"top_k\": " + u64(h.top_k) + ", \"first_position\": " + u64(h.first_position) +
             ", \"prefill_records\": " + u64(trace.prefill_records) + ", \"decode_records\": " + u64(trace.decode_records) +
             ", \"lookahead1\": " + (h.has_lookahead(1) ? "true" : "false") + "},\n";
        j += "  \"shape\": {\"hidden\": " + u64(static_cast<uint64_t>(shape.routed.hidden)) + ", \"inter\": " +
             u64(static_cast<uint64_t>(shape.routed.inter)) + ", \"shared_inter\": " +
             u64(static_cast<uint64_t>(shape.shared_inter)) + ", \"num_experts\": " + u64(shape.routed.num_experts) +
             ", \"top_k\": " + u64(shape.routed.top_k) + ", \"layers\": " + u64(layers) + "},\n";
        j += "  \"config\": {\"capacity\": " + u64(capacity) + ", \"slot_bytes\": " + u64(slot_bytes) + ", \"cache_bytes\": " +
             u64(static_cast<uint64_t>(capacity) * slot_bytes) + ", \"policy\": \"lru\", \"prefetch\": " +
             json_escape(cache::prefetch_name(prefetch)) + ", \"prefetch_n\": " + u64(prefetch_n) + ", \"prefetch_round\": " +
             u64(cache::prefetch_round(prefetch, prefetch_n, shape.routed.top_k)) + ", \"readers\": " + u64(args.readers) +
             ", \"block_check\": " + json_escape(args.block_check) + ", \"settle_prefetch\": " + (settle ? "true" : "false") +
             ",\n             \"pair_asked\": " + json_escape(args.pair) + ", \"gate_up\": " +
             json_escape(f11_gemv_variant_name(pair.gate_up)) + ", \"down\": " + json_escape(f11_gemv_variant_name(pair.down)) +
             ", \"policy_qualified\": " + (pair.qualified ? "true" : "false") + ", \"input_seed\": " + u64(args.seed) +
             ", \"input_scale\": " + num(args.input_scale, 6) + ", \"tokens\": " + u64(tokens) + ", \"warmup_tokens\": " +
             u64(warmup) + ", \"check_every\": " + u64(timing ? 0 : args.check_every) + "},\n";
        j += "  \"replayed_tokens\": " + u64(replayed) + ",\n";
        j += "  \"batches_per_token\": " + u64(layers ? layers + 1 : 0) + ",\n";
        j += "  \"dispatches_per_token\": " + u64(dispatches_per_token) + ",\n";
        j += "  \"resident_bytes\": " + u64(resident_bytes) + ",\n";
        j += "  \"sample_expert_blocks\": " + u64(sample_blocks) + ",\n";
        j += "  \"cache\": " + stats_json(totals) + ",\n";
        j += "  \"simulator\": " +
             (have_sim ? counts_json(sim.accesses, sim.hits, sim.prefetch_hits, sim.demand_misses, sim.prefetch_reads,
                                     sim.wasted_prefetches, sim.evictions)
                       : std::string("null")) +
             ",\n";
        j += "  \"simulator_comparable\": " + std::string(comparable ? "true" : "false") + ",\n";
        j += "  \"matches_simulator\": " + std::string(matches ? "true" : "false") + ",\n";
        if (!timing) {
            j += "  \"correctness\": {\"checked_tokens\": " + u64(checked_tokens) + ", \"layers_compared\": " + u64(layers_compared) +
                 ", \"nonfinite_output_words\": " + u64(nonfinite_words) + ", \"rebuilt_batches\": " + u64(rebuilt) +
                 ", \"stale_binding_injections\": " + u64(injections) + ",\n                  \"last_output_sha256\": " +
                 json_escape(output_sha) + ",\n                  \"diff_bytes\": " + diffs.json() + "},\n";
        } else {
            const uint64_t accesses = timed_after.lookups - timed_before.lookups;
            const uint64_t reads = timed_after.prefetch_reads - timed_before.prefetch_reads;
            const uint64_t wasted = timed_after.wasted_prefetches - timed_before.wasted_prefetches;
            const size_t n = m_wall.samples.size();
            j += "  \"timing\": {\"timed_tokens\": " + u64(n) + ", \"timed_seconds\": " + num(timed_seconds) + ",\n";
            j += "    \"totals\": {\"accesses\": " + u64(accesses) + ", \"hits\": " + u64(timed_after.hits - timed_before.hits) +
                 ", \"prefetch_hits\": " + u64(timed_after.prefetch_hits - timed_before.prefetch_hits) + ", \"demand_misses\": " +
                 u64(timed_after.demand_misses - timed_before.demand_misses) + ", \"late_prefetch_hits\": " +
                 u64(timed_late_prefetch) + ", \"late_hits\": " + u64(timed_late_hits) + ", \"stalled_layers\": " +
                 u64(timed_stalled) + ",\n               \"prefetch_guesses\": " + u64(timed_guesses) + ", \"prefetch_reads\": " +
                 u64(reads) + ", \"wasted_prefetches\": " + u64(wasted) + ", \"cancelled_reads\": " +
                 u64(timed_after.cancelled_reads - timed_before.cancelled_reads) + ", \"wasted_prefetch_bytes\": " +
                 u64(wasted * slot_bytes) + ", \"evictions\": " + u64(timed_after.evictions - timed_before.evictions) +
                 ", \"read_bytes\": " + u64(timed_after.read_bytes - timed_before.read_bytes) + "},\n";
            // Derived from the totals, for a reader: lookups that found their slot cached without the
            // layer's prefetch, lookups that needed no demand read, prefetch reads their layer routed.
            const uint64_t timed_hits = timed_after.hits - timed_before.hits;
            const uint64_t timed_prefetch_hits = timed_after.prefetch_hits - timed_before.prefetch_hits;
            const auto ratio = [](uint64_t a, uint64_t b) { return b ? static_cast<double>(a) / static_cast<double>(b) : 0.0; };
            j += "    \"rates\": {\"hit_rate\": " + num(ratio(timed_hits, accesses), 6) + ", \"covered_rate\": " +
                 num(ratio(timed_hits + timed_prefetch_hits, accesses), 6) + ", \"prefetch_accuracy\": " +
                 num(ratio(reads - std::min(reads, wasted), reads), 6) + ", \"read_bytes_per_token\": " +
                 num(ratio(timed_after.read_bytes - timed_before.read_bytes, n), 1) + "},\n";
            j += "    \"summary\": {";
            const Metric *metrics[] = {&m_wall, &m_gpu, &m_batch, &m_read, &m_host, &m_select, &m_lookup, &m_encode};
            for (size_t i = 0; i < 8; ++i) {
                j += std::string(i ? ",\n                " : "") + "\"" + metrics[i]->name + "\": " + metrics[i]->summary_json();
            }
            j += "},\n    \"samples\": {";
            for (size_t i = 0; i < 8; ++i) {
                j += std::string(i ? ",\n      " : "\n      ") + "\"" + metrics[i]->name + "\": " + metrics[i]->samples_json();
            }
            j += ",\n      \"read_bytes\": " + ints(s_bytes) + ",\n      \"hits\": " + ints(s_hits) +
                 ",\n      \"prefetch_hits\": " + ints(s_prefetch_hits) + ",\n      \"demand_misses\": " + ints(s_misses) +
                 ",\n      \"late_prefetch_hits\": " + ints(s_late) + ",\n      \"stalled_layers\": " + ints(s_stalled) + "\n    }\n  },\n";
        }
        j += "  \"checks\": " + u64(g_checks) + ",\n";
        j += "  \"failures\": [";
        for (size_t i = 0; i < g_failures.size(); ++i) {
            j += std::string(i ? ",\n    " : "\n    ") + json_escape(g_failures[i]);
        }
        j += g_failures.empty() ? "]\n}\n" : "\n  ]\n}\n";
        const bool written = stbl::metal::compute::report::atomic_write_text(args.json, j);
        if (!written) fprintf(stderr, "replay: could not write the report to --json\n");
        printf("replay %s: %s (%llu tokens, %llu checks, %zu failed)\n", args.mode.c_str(), passed && written ? "PASS" : "FAIL",
               static_cast<unsigned long long>(replayed), static_cast<unsigned long long>(g_checks), g_failures.size());
        return passed && written ? 0 : 1;
    };

    // No report of an earlier run survives a run that stops early.
    remove(args.json.c_str());
    g_paths.add(args.ckpt, "<ckpt>");
    g_paths.add(args.f11, "<f11>");
    g_paths.add(args.f11res, "<f11res>");
    g_paths.add(args.trace, "<trace>");
    g_paths.add_cwd_and_home();
    host = env::capture_host_environment_start();

    std::unique_ptr<Dispatcher> disp;
    ComputeError err;
    if (!Dispatcher::create(args.kernels, "", disp, err) || !disp) return finish(err.format());
    device = disp->device_caps().name;
    kernel_sha = disp->compiler_settings().kernel_sha256;

    stage = "trace";
    if (!cache::read_route_trace(args.trace, trace, error)) return finish(error);
    if (!stbl::metal::compute::report::sha256_file_hex(args.trace, trace_sha, error)) return finish(error);
    if (trace.decode_records == 0) return finish("the trace holds no decode record");
    if (trace.header.top_k == 0 || trace.header.top_k > kMaxRoutedExperts) {
        return finish("the trace routes " + std::to_string(trace.header.top_k) + " experts per layer, the kernels take 1 to " +
                      std::to_string(kMaxRoutedExperts));
    }
    tokens = args.tokens ? args.tokens : trace.decode_records;
    if (tokens > trace.decode_records) {
        return finish("--tokens " + std::to_string(tokens) + " is above the trace's " + std::to_string(trace.decode_records) +
                      " decode records");
    }
    warmup = timing ? args.warmup : 0;
    if (timing && warmup >= tokens) {
        return finish("a warm-up of " + std::to_string(warmup) + " tokens leaves none of the " + std::to_string(tokens) + " to time");
    }

    stage = "weight_store_open";
    std::unique_ptr<WeightStore> store;
    Error werr;
    CheckpointRevision rev;
    const ExpectedSpec spec = args.spec == "registry" ? qwen4_moe_registry_spec() : qwen4_moe_production_spec();
    if (!WeightStore::open(args.ckpt, StorePaths{args.f11, args.f11res}, spec, store, werr, &rev) || !store) {
        return finish("WeightStore::open failed: " + werr.format());
    }
    revision = rev.expected;

    stage = "setup";
    shape.routed.num_experts = store->catalog().expert_store.experts;
    shape.routed.top_k = trace.header.top_k;
    if (!make_pair(args.pair, *disp, shape, pair, error)) return finish(error);

    ExpertStreamConfig stream_config;
    stream_config.shape = shape.routed;
    {
        StoreSlotCatalog probe;
        if (!probe.load(*store, shape.routed, error)) return finish(error);
        slot_bytes = probe.slot_bytes();
        layers = probe.layers();
        const uint64_t keys = static_cast<uint64_t>(probe.layers()) * probe.experts();
        capacity = args.capacity ? args.capacity : static_cast<uint32_t>(std::min<uint64_t>(kCacheBudgetBytes / slot_bytes, keys));
    }
    stream_config.capacity = capacity;
    // Layer L - 1's slots are released before layer L's are looked up: one route set is pinned.
    stream_config.pinned_routes = 1;
    stream_config.prefetch_round = cache::prefetch_round(prefetch, prefetch_n, shape.routed.top_k);
    stream_config.readers = args.readers;
    stream_config.block_check = args.block_check == "records" ? F11KBlockCheck::kRecords : F11KBlockCheck::kFullScan;
    stream_config.sample_seed = args.seed;
    std::unique_ptr<ExpertStream> stream;
    if (!ExpertStream::open(*disp, *store, stream_config, stream, error)) return finish(error);
    sample_blocks = stream->sample_report().expert_blocks_compared;

    MoeReplayConfig replay_config;
    replay_config.shape = shape;
    replay_config.gate_up_variant = pair.gate_up;
    replay_config.down_variant = pair.down;
    replay_config.prefetch = prefetch;
    replay_config.prefetch_n = prefetch_n;
    replay_config.settle_prefetch = settle;
    replay_config.input_seed = args.seed;
    replay_config.input_scale = static_cast<float>(args.input_scale);
    std::unique_ptr<MoeReplay> replay;
    if (!MoeReplay::open(*disp, *store, *stream, replay_config, replay, error)) return finish(error);
    if (!replay->accepts(trace, error)) return finish(error);
    resident_bytes = replay->resident_bytes();
    dispatches_per_token = replay->dispatches_per_token();

    // What the simulator says a cache of this size does on the same records, from a cold start.
    {
        cache::SimConfig sc;
        sc.policy = cache::Policy::kLru;
        sc.capacity = capacity;
        sc.prefetch = prefetch;
        sc.prefetch_n = prefetch_n;
        sc.slot_bytes = slot_bytes;
        if (!cache::simulate(head_of(trace, tokens), sc, sim, error)) return finish("simulate: " + error);
        have_sim = true;
    }

    Reference reference(*disp, *store, shape, pair);
    if (!timing && !reference.open(stream->catalog(), error)) return finish(error);

    if (args.stale) {
        if (args.stale_token >= tokens || args.stale_layer >= layers) return finish("--stale-binding names a token or a layer the run does not have");
        const uint64_t stale_record = trace.prefill_records + args.stale_token;
        replay->set_commit_hook([&, stale_record](uint64_t record, uint32_t layer, uint32_t attempt,
                                                  const std::vector<ReadyExpertSlot> &slots) {
            if (record != stale_record || layer != args.stale_layer || attempt >= args.stale_count || slots.empty()) return;
            // The same bytes bound again: the binding is replaced by an equal one, which is enough
            // to invalidate the batch encoded against the old one.
            const StoreSlotCatalog::Entry *e = stream->catalog().entry(cache::ExpertKey{0, layer, slots[0].expert_id});
            ComputeError cerr;
            const bool bound =
                e && disp->bind_f11_k_block(const_cast<DeviceBuffer &>(stream->slots()),
                                            F11KBinding{slots[0].gate_up.weights_slice.offset_bytes, e->blocks[0].rows,
                                                        e->blocks[0].k, e->blocks[0].exception_base,
                                                        e->blocks[0].exception_length},
                                            stream->config().block_check, cerr);
            check(bound, "stale binding injection", cerr.format());
            ++injections;
        });
    }

    stage = "replay";
    const uint64_t first = trace.prefill_records;
    const auto t_start = std::chrono::steady_clock::now();
    auto t_timed = t_start;
    for (uint64_t t = 0; t < tokens; ++t) {
        const uint64_t record = first + t;
        const bool checked = !timing && (t % args.check_every == 0 || t + 1 == tokens);
        if (checked) replay->poison(0xEE);
        if (timing && t == warmup) {
            timed_before = stream->cache().stats();
            t_timed = std::chrono::steady_clock::now();
        }
        cache::CacheStats before;
        if (timing && t >= warmup) before = stream->cache().stats();
        MoeTokenReport tr;
        if (!replay->run_token(trace, record, tr, error)) {
            totals = stream->cache().stats();
            return finish(error);
        }
        ++replayed;
        rebuilt += tr.rebuilt_batches;
        if (timing && t >= warmup) {
            const cache::CacheStats after = stream->cache().stats();
            m_wall.add(tr.wall_us);
            m_gpu.add(tr.gpu_us);
            m_batch.add(tr.batch_us);
            m_read.add(tr.read_wait_us);
            m_host.add(tr.wall_us - tr.batch_us - tr.read_wait_us);
            m_select.add(tr.select_us);
            m_lookup.add(tr.lookup_us);
            m_encode.add(tr.encode_us);
            s_bytes.push_back(after.read_bytes - before.read_bytes);
            s_hits.push_back(tr.hits);
            s_prefetch_hits.push_back(tr.prefetch_hits);
            s_misses.push_back(tr.demand_misses);
            s_late.push_back(tr.late_prefetch_hits);
            s_stalled.push_back(tr.stalled_layers);
            timed_late_prefetch += tr.late_prefetch_hits;
            timed_late_hits += tr.late_hits;
            timed_stalled += tr.stalled_layers;
            timed_guesses += tr.prefetch_guesses;
        }
        if (!checked) continue;
        ++checked_tokens;
        const std::string at = "token " + std::to_string(t);
        for (uint32_t layer = 0; layer < layers; ++layer) {
            if (!reference.run(*replay, layer, trace.route(record, layer), error)) {
                totals = stream->cache().stats();
                return finish(at + ": " + error);
            }
            std::string where;
            const StageDiffs d = reference.compare(*replay, layer, where);
            diffs.add(d);
            ++layers_compared;
            check(where.empty(), at + " layer " + std::to_string(layer) + " parity",
                  "the replay and the Phase 2 path differ at " + where + " (" + std::to_string(d.total()) + " bytes)");
            const uint16_t *words = reinterpret_cast<const uint16_t *>(bytes_of(replay->outputs()) +
                                                                       replay->output_slice(layer).offset_bytes);
            for (int32_t i = 0; i < shape.routed.hidden; ++i) nonfinite_words += (words[i] & 0x7f80u) == 0x7f80u;
        }
        output_sha = stbl::metal::compute::report::sha256_hex(bytes_of(replay->outputs()),
                                                              static_cast<size_t>(replay->outputs().bytes()));
    }
    // The reads still under way belong to the run: wait for them before the last counts.
    stream->cache().drain();
    totals = stream->cache().stats();
    if (timing) {
        timed_after = totals;
        timed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_timed).count();
    }

    stage = "checks";
    const uint64_t accesses = tokens * layers * shape.routed.top_k;
    check(totals.lookups == accesses && totals.hits + totals.prefetch_hits + totals.demand_misses == accesses, "lookups",
          stats_json(totals));
    check(totals.failed_loads == 0 && totals.quarantined_slots == 0, "loads", stats_json(totals));
    check(totals.peak_pinned_slots <= shape.routed.top_k && totals.peak_pinned_slots > 0, "pins",
          "a peak of " + std::to_string(totals.peak_pinned_slots) + " pinned slots, expected at most one route set");
    // A wasted guess whose read had not landed when its layer routed is dropped, where the
    // simulator keeps it cached; without one the cache's contents are the simulator's.
    comparable = totals.cancelled_reads == 0 && totals.prefetch_skipped == 0;
    matches = totals.lookups == sim.accesses && totals.hits == sim.hits && totals.prefetch_hits == sim.prefetch_hits &&
              totals.demand_misses == sim.demand_misses && totals.prefetch_reads == sim.prefetch_reads &&
              totals.wasted_prefetches == sim.wasted_prefetches && totals.evictions == sim.evictions;
    if (comparable) {
        check(matches, "simulator",
              "the cache counted " + stats_json(totals) + ", the simulator " +
                  counts_json(sim.accesses, sim.hits, sim.prefetch_hits, sim.demand_misses, sim.prefetch_reads,
                              sim.wasted_prefetches, sim.evictions));
    }
    if (!timing) {
        if (prefetch == cache::PrefetchMode::kNone || settle) {
            check(comparable, "settled", "reads were cancelled or guesses skipped in a run that lets every read land: " +
                                             stats_json(totals));
        }
        check(checked_tokens > 0 && layers_compared == checked_tokens * layers, "coverage",
              std::to_string(layers_compared) + " layers compared on " + std::to_string(checked_tokens) + " tokens");
        check(diffs.total() == 0, "parity", std::to_string(diffs.total()) + " differing bytes: " + diffs.json());
        check(nonfinite_words == 0, "finite", std::to_string(nonfinite_words) + " nonfinite output words; lower --input-scale");
        if (args.stale) {
            check(injections == args.stale_count && rebuilt == 1, "stale binding",
                  std::to_string(injections) + " injections, " + std::to_string(rebuilt) + " batches encoded again");
        } else {
            check(rebuilt == 0, "rebuilt", std::to_string(rebuilt) + " batches were refused at commit and encoded again");
        }
    } else {
        check(rebuilt == 0, "rebuilt", std::to_string(rebuilt) + " batches were refused at commit and encoded again");
    }
    return finish("");
}
