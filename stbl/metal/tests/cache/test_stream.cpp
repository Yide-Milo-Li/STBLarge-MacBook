// Device test of the streamed expert cache: route sets of real experts go through
// ExpertStream, a cache too small to hold them, so slots are reused all the time. After every
// acquire
//   - each leased slot holds exactly the store's bytes of its expert, and
//   - the routed composition over the leased slots (gate/up, SwiGLU, down, weighted sum) equals
//     the same request over directly loaded slots bound by the full scan, in every byte of its
//     scratch and output, for each kernel pair asked for.
// The direct slots are the arrangement of the compute tests: their own buffer, their own copy of the exception
// list without a guard. The run is repeated for the bind by row records and for the full scan.
//
// A second, smaller stream checks the slot contract of docs/metal/expert-cache.md on the device:
// a third route set cannot take pinned slots, a released or reused slot is refused by generation,
// a batch encoded against slots that were reused since is refused at commit, and the binder
// refuses a block that is not where the catalog puts it.
//
// Exit status: 0 passed, 1 failed, 2 bad usage. --json receives the report either way.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/f11_format.h"
#include "metal/cache/expert_cache.h"
#include "metal/compute/benchmark_lock.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/expert_stream.h"
#include "models/qwen4_moe/metal/f11_policy.h"
#include "models/qwen4_moe/metal/routed_experts.h"
#include "report.h"

#ifndef STBL_REPO_REVISION
#define STBL_REPO_REVISION "unknown"
#endif

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
using stbl::metal::compute::report::json_escape;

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

struct Args {
    std::string ckpt, f11, f11res, kernels, json;
    std::string spec = "production";
    std::string pairs = "selected,scalar";
    std::string checks = "records,full_scan";
    uint64_t seed = 1;
    uint32_t route_sets = 8;
    uint32_t top_k = 8;
    uint32_t capacity = 0;  // 0: two route sets
    uint32_t passes = 2;
    uint32_t readers = 8;
};

bool parse_u32(const char *text, uint32_t &out) {
    char *end = nullptr;
    const unsigned long long v = strtoull(text, &end, 10);
    if (!*text || *end || v > UINT32_MAX) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_args(int argc, char **argv, Args &a, std::string &error) {
    for (int i = 1; i < argc; ++i) {
        const std::string opt = argv[i];
        if (i + 1 >= argc) {
            error = "option " + opt + " needs a value";
            return false;
        }
        const char *val = argv[++i];
        uint32_t n = 0;
        if (opt == "--ckpt") a.ckpt = val;
        else if (opt == "--f11") a.f11 = val;
        else if (opt == "--f11res") a.f11res = val;
        else if (opt == "--kernels") a.kernels = val;
        else if (opt == "--json") a.json = val;
        else if (opt == "--spec") a.spec = val;
        else if (opt == "--pairs") a.pairs = val;
        else if (opt == "--checks") a.checks = val;
        else if (opt == "--seed" && parse_u32(val, n)) a.seed = n;
        else if (opt == "--route-sets" && parse_u32(val, n)) a.route_sets = n;
        else if (opt == "--top-k" && parse_u32(val, n)) a.top_k = n;
        else if (opt == "--capacity" && parse_u32(val, n)) a.capacity = n;
        else if (opt == "--passes" && parse_u32(val, n)) a.passes = n;
        else if (opt == "--readers" && parse_u32(val, n)) a.readers = n;
        else {
            error = "unknown option or bad value: " + opt + " " + val;
            return false;
        }
    }
    if (a.ckpt.empty() || a.f11.empty() || a.kernels.empty() || a.json.empty()) {
        error = "--ckpt, --f11, --kernels and --json are required";
        return false;
    }
    if (a.spec != "production" && a.spec != "registry") {
        error = "--spec is production or registry";
        return false;
    }
    if (a.route_sets < 4 || a.passes == 0 || a.top_k == 0 || a.top_k > kMaxRoutedExperts || a.readers == 0) {
        error = "--route-sets needs at least 4, --passes and --readers at least 1, --top-k 1 to 8";
        return false;
    }
    return true;
}

std::vector<std::string> split_list(const std::string &text) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= text.size()) {
        const size_t comma = text.find(',', at);
        const size_t end = comma == std::string::npos ? text.size() : comma;
        if (end > at) out.push_back(text.substr(at, end - at));
        at = end + 1;
    }
    return out;
}

// The kernels of one comparison.
struct Pair {
    std::string name;
    F11GemvVariant gate_up = kF11ControlVariant;
    F11GemvVariant down = kF11ControlVariant;
};

const F11GemvVariant kGdGateUp{F11DecodeKind::kDec4Words, 0u};
const F11GemvVariant kGdDown{F11DecodeKind::kDec4Bytes, 0u};

bool same_variant(const F11GemvVariant &a, const F11GemvVariant &b) {
    return a.decode == b.decode && a.stage_words == b.stage_words;
}

// "selected" is the policy of this device and must be the qualified pair: a fallback would repeat
// the scalar run under another name. "gd" names the same kernels on a device the policy does not
// qualify, and "scalar" the rollback pair.
bool make_pair(const std::string &name, const Dispatcher &disp, const RoutedShape &shape, Pair &out, std::string &error) {
    out = Pair{};
    out.name = name;
    if (name == "scalar") return true;
    if (name == "gd") {
        out.gate_up = kGdGateUp;
        out.down = kGdDown;
        return true;
    }
    if (name == "selected") {
        RoutedExpertsRequest probe;
        probe.shape = shape;
        F11Policy::selected(disp).bind(probe);
        out.gate_up = probe.gate_up_variant;
        out.down = probe.down_variant;
        if (!same_variant(out.gate_up, kGdGateUp) || !same_variant(out.down, kGdDown)) {
            error = "the device policy fell back to " + f11_gemv_variant_name(out.gate_up) + " / " +
                    f11_gemv_variant_name(out.down) + " for this device and shape";
            return false;
        }
        return true;
    }
    error = "unknown pair " + name + " (selected, gd or scalar)";
    return false;
}

struct RouteSet {
    uint32_t layer = 0;
    std::vector<uint32_t> experts;  // in rank order
};

// `count` route sets of top_k distinct experts each. Every fourth set stays in the layer of the
// set before it and keeps half of that set's experts at other ranks, so the cache also sees hits
// next to misses; the others take a random layer and random experts.
std::vector<RouteSet> choose_route_sets(uint64_t seed, uint32_t layers, uint32_t experts, uint32_t top_k, uint32_t count) {
    std::mt19937_64 rng(seed);
    std::vector<RouteSet> sets;
    const auto fill = [&](RouteSet &set, const std::vector<uint32_t> &keep) {
        std::vector<uint32_t> pool;
        for (uint32_t e = 0; e < experts; ++e) {
            if (std::find(keep.begin(), keep.end(), e) == keep.end()) pool.push_back(e);
        }
        while (set.experts.size() + keep.size() < top_k) {
            const size_t pick = static_cast<size_t>(rng() % pool.size());
            set.experts.push_back(pool[pick]);
            pool.erase(pool.begin() + static_cast<std::ptrdiff_t>(pick));
        }
        set.experts.insert(set.experts.end(), keep.begin(), keep.end());
    };
    for (uint32_t i = 0; i < count; ++i) {
        RouteSet set;
        std::vector<uint32_t> keep;
        if (i % 4 == 3) {
            set.layer = sets.back().layer;
            keep.assign(sets.back().experts.begin(), sets.back().experts.begin() + top_k / 2);
        } else {
            set.layer = static_cast<uint32_t>(rng() % layers);
        }
        fill(set, keep);
        sets.push_back(set);
    }
    return sets;
}

std::vector<cache::ExpertKey> keys_of(const RouteSet &set) {
    std::vector<cache::ExpertKey> keys;
    for (uint32_t e : set.experts) keys.push_back(cache::ExpertKey{0, set.layer, e});
    return keys;
}

uint8_t *bytes_of(const DeviceBuffer &b) {
    return static_cast<uint8_t *>(b.contents());
}

// The reference: a route set's slots read straight from the store into a buffer of their own and
// bound by the full scan, with a private exception list that has the format's slack and no guard.
struct DirectSlots {
    const Dispatcher &disp;
    const WeightStore &store;
    RoutedShape shape;
    uint64_t slot_bytes = 0;
    DeviceBuffer slots;
    DeviceBuffer exceptions;

    DirectSlots(const Dispatcher &d, const WeightStore &s, const RoutedShape &sh) : disp(d), store(s), shape(sh) {}

    bool open(const StoreSlotCatalog &catalog, std::string &error) {
        slot_bytes = catalog.slot_bytes();
        const uint64_t list = catalog.exception_bytes();
        ComputeError err;
        if (!disp.alloc_shared(static_cast<uint64_t>(shape.top_k) * slot_bytes, slots, err) ||
            !disp.alloc_shared(list + f11::kSlack, exceptions, err)) {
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

    bool load(const RouteSet &set, std::vector<ReadyExpertSlot> &out, std::string &error) {
        out.clear();
        for (size_t i = 0; i < set.experts.size(); ++i) {
            ExpertDescriptor d;
            Error werr;
            const uint64_t at = static_cast<uint64_t>(i) * slot_bytes;
            if (!store.locate_expert(ExpertGroup::kMain, set.layer, set.experts[i], d, werr) ||
                d.projections.size() != 2 || d.slot_range.length != slot_bytes ||
                !store.read_into(d.slot_range, bytes_of(slots) + at, static_cast<size_t>(slot_bytes), werr)) {
                error = "direct load of layer " + std::to_string(set.layer) + " expert " + std::to_string(set.experts[i]) +
                        ": " + werr.format();
                return false;
            }
            ReadyExpertSlot slot;
            slot.expert_id = set.experts[i];
            slot.physical_slot = static_cast<uint32_t>(i);
            ReadyProjection *projections[2] = {&slot.gate_up, &slot.down};
            for (uint32_t p = 0; p < 2; ++p) {
                const ExpertProjectionDescriptor &pd = d.projections[p];
                const F11KBinding binding{at + pd.relative_offset, pd.rows, pd.k, pd.exception_range.offset,
                                          pd.exception_range.length};
                ComputeError err;
                if (!disp.bind_f11_k_block(slots, binding, err)) {
                    error = "direct bind: " + err.format();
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
            out.push_back(slot);
        }
        return true;
    }
};

// The input, scratch and output of one routed request, reused for every run.
struct Rig {
    RoutedShape shape;
    RoutedScratchLayout layout;
    DeviceBuffer x, scratch, out;
    uint64_t out_bytes = 0;

    bool open(const Dispatcher &disp, const RoutedShape &sh, std::string &error) {
        shape = sh;
        ComputeError err;
        out_bytes = static_cast<uint64_t>(shape.hidden) * 2ull;
        if (!routed_scratch_layout(shape, kRoutedTraceNone, layout, err) || !disp.alloc_shared(out_bytes, x, err) ||
            !disp.alloc_shared(layout.total_bytes, scratch, err) || !disp.alloc_shared(out_bytes, out, err)) {
            error = err.format();
            return false;
        }
        return true;
    }

    void request(const RouteSet &set, const std::vector<ReadyExpertSlot> &slots, const Pair &pair,
                 RoutedExpertsRequest &req) const {
        // Finite weights by rank, as a trace replay will use: the trace has IDs and no weights.
        static const float kWeights[kMaxRoutedExperts] = {0.30f, 0.20f, 0.15f, 0.10f, 0.09f, 0.07f, 0.05f, 0.04f};
        req = RoutedExpertsRequest{};
        req.shape = shape;
        for (uint32_t r = 0; r < shape.top_k; ++r) {
            req.expert_ids[r] = set.experts[r];
            req.weights[r] = kWeights[r];
        }
        req.slots = slots.data();
        req.slot_count = slots.size();
        req.input = &x;
        req.input_slice = x.slice(0, out_bytes);
        req.scratch = &scratch;
        req.scratch_slice = scratch.slice(0, layout.total_bytes);
        req.output = &out;
        req.output_slice = out.slice(0, out_bytes);
        req.gate_up_variant = pair.gate_up;
        req.down_variant = pair.down;
    }
};

struct RoutedResult {
    std::vector<uint8_t> scratch, out;
};

bool run_routed(const Dispatcher &disp, Rig &rig, const RouteSet &set, const std::vector<ReadyExpertSlot> &slots,
                const Pair &pair, RoutedResult &result, std::string &error) {
    RoutedExpertsRequest req;
    rig.request(set, slots, pair, req);
    // Poison first: a dispatch that did not run leaves bytes no weight can produce in both runs'
    // images only if neither ran, and the dispatch count below rules that out.
    memset(rig.scratch.contents(), 0xEE, rig.layout.total_bytes);
    memset(rig.out.contents(), 0xEE, rig.out_bytes);
    CommandBatch batch;
    RoutedExpertsPlan plan;
    GemvTiming timing;
    ComputeError err;
    if (!disp.begin_batch(batch, err) || !encode_routed_experts(disp, batch, req, plan, err) ||
        !disp.commit(batch, err) || !disp.wait(batch, timing, err)) {
        error = err.format();
        return false;
    }
    const uint32_t want = 2 * rig.shape.top_k + 2;
    if (plan.dispatches != want || timing.dispatches != want) {
        error = "the routed request ran " + std::to_string(timing.dispatches) + " dispatches, not " + std::to_string(want);
        return false;
    }
    result.scratch.assign(bytes_of(rig.scratch), bytes_of(rig.scratch) + rig.layout.total_bytes);
    result.out.assign(bytes_of(rig.out), bytes_of(rig.out) + rig.out_bytes);
    return true;
}

// Bytes that differ between two results, by stage. `where` names the first one.
struct StageDiffs {
    uint64_t gate_up = 0, mid = 0, down = 0, sum = 0;
    uint64_t total() const { return gate_up + mid + down + sum; }
};

StageDiffs compare_results(const Rig &rig, const RoutedResult &a, const RoutedResult &b, std::string &where) {
    StageDiffs d;
    where.clear();
    const RoutedScratchLayout &l = rig.layout;
    struct Region {
        const char *name;
        uint64_t offset, stride, vector_bytes;
        uint64_t *count;
    };
    const uint64_t inter = static_cast<uint64_t>(rig.shape.inter), hidden = static_cast<uint64_t>(rig.shape.hidden);
    const Region regions[] = {
        {"gate_up", l.gate_up_bf16, l.gate_up_bf16_stride, inter * 4ull, &d.gate_up},
        {"mid", l.mid_bf16, l.mid_bf16_stride, inter * 2ull, &d.mid},
        {"down", l.down_bf16, l.down_bf16_stride, hidden * 2ull, &d.down},
    };
    for (const Region &r : regions) {
        for (uint32_t rank = 0; rank < rig.shape.top_k; ++rank) {
            const uint64_t at = r.offset + r.stride * rank;
            for (uint64_t i = 0; i < r.vector_bytes; ++i) {
                if (a.scratch[at + i] == b.scratch[at + i]) continue;
                if (where.empty()) {
                    where = std::string(r.name) + " rank " + std::to_string(rank) + " byte " + std::to_string(i);
                }
                ++*r.count;
            }
        }
    }
    for (uint64_t i = 0; i < rig.out_bytes; ++i) {
        if (a.out[i] == b.out[i]) continue;
        if (where.empty()) where = "sum byte " + std::to_string(i);
        ++d.sum;
    }
    // Anything else of the scratch, such as padding between regions, must agree too.
    if (d.total() == 0 && a.scratch != b.scratch) where = "scratch bytes outside the stage regions";
    return d;
}

struct PairTotals {
    std::string name, gate_up, down;
    uint64_t comparisons = 0;
    StageDiffs diffs;
};

struct StreamRun {
    std::string check;
    bool opened = false;
    uint64_t route_sets = 0;
    uint64_t leased_slots = 0;
    uint64_t reused_slots = 0;       // leased under a generation above 1
    uint64_t slot_byte_mismatches = 0;
    std::vector<PairTotals> pairs;
    cache::CacheStats stats;
    double seconds = 0.0;
    uint64_t sample_blocks = 0;
    bool sampled = false;
};

std::string stats_json(const cache::CacheStats &s) {
    const auto per_load = [&](uint64_t ns) { return s.loads ? static_cast<double>(ns) / 1e3 / static_cast<double>(s.loads) : 0.0; };
    char buf[768];
    snprintf(buf, sizeof buf,
             "{\"lookups\": %llu, \"hits\": %llu, \"demand_misses\": %llu, \"loads\": %llu, \"failed_loads\": %llu, "
             "\"evictions\": %llu, \"read_bytes\": %llu, \"quarantined_slots\": %u, \"peak_pinned_slots\": %u, "
             "\"read_us_per_load\": %.3f, \"crc_us_per_load\": %.3f, \"bind_us_per_load\": %.3f}",
             static_cast<unsigned long long>(s.lookups), static_cast<unsigned long long>(s.hits),
             static_cast<unsigned long long>(s.demand_misses), static_cast<unsigned long long>(s.loads),
             static_cast<unsigned long long>(s.failed_loads), static_cast<unsigned long long>(s.evictions),
             static_cast<unsigned long long>(s.read_bytes), s.quarantined_slots, s.peak_pinned_slots,
             per_load(s.read_ns), per_load(s.crc_ns), per_load(s.bind_ns));
    return buf;
}

// One stream under one block check: every route set, `passes` times. The route set before stays
// pinned while the next is looked up, as a layer's batch is still in flight when the next layer's
// routes arrive, so two route sets are pinned at the peak and a third always finds room.
void run_stream(const Dispatcher &disp, const WeightStore &store, const Args &args, const RoutedShape &shape,
                F11KBlockCheck block_check, bool sample, const std::vector<RouteSet> &sets, const std::vector<Pair> &pairs,
                DirectSlots &direct, Rig &rig, StreamRun &run) {
    run.check = f11_k_block_check_name(block_check);
    const std::string tag = run.check + ": ";
    for (const Pair &p : pairs) {
        run.pairs.push_back(PairTotals{p.name, f11_gemv_variant_name(p.gate_up), f11_gemv_variant_name(p.down), 0, {}});
    }
    ExpertStreamConfig cfg;
    cfg.shape = shape;
    cfg.capacity = args.capacity ? args.capacity : 2 * shape.top_k;
    cfg.pinned_routes = 2;
    cfg.readers = args.readers;
    cfg.block_check = block_check;
    // Each check covers one place of the exceptions, the records check the one a decode uses.
    cfg.exceptions = block_check == F11KBlockCheck::kRecords ? ExceptionPlace::kSlots : ExceptionPlace::kList;
    cfg.sample_store = sample;
    cfg.sample_seed = args.seed;
    std::unique_ptr<ExpertStream> stream;
    std::string error;
    const auto t0 = std::chrono::steady_clock::now();
    if (!ExpertStream::open(disp, store, cfg, stream, error)) {
        check(false, tag + "open", error);
        return;
    }
    run.opened = true;
    run.sampled = sample;
    run.sample_blocks = stream->sample_report().expert_blocks_compared;
    if (sample) {
        check(stream->sample_report().passed && run.sample_blocks >= 2ull * stream->catalog().layers(), tag + "sample",
              "the sample verification compared " + std::to_string(run.sample_blocks) + " expert blocks");
    }
    const uint64_t area = stream->catalog().side_bytes();
    if (stream->slot_exceptions()) {
        check(stream->exceptions().bytes() == cfg.capacity * area, tag + "areas",
              "the exceptions take " + std::to_string(stream->exceptions().bytes()) + " bytes");
    } else {
        check(stream->exception_guard_bytes() >= f11_k_records_overrun_bytes(shape.hidden), tag + "guard",
              "the exception list has a guard of " + std::to_string(stream->exception_guard_bytes()) + " bytes");
        const uint8_t *guard = bytes_of(stream->exceptions()) + stream->catalog().exception_bytes();
        check(std::all_of(guard, guard + stream->exception_guard_bytes(), [](uint8_t b) { return b == 0; }), tag + "guard zero",
              "the guard after the exception list is not zero");
    }
    check(stream->cache().config().verify_crc, tag + "crc on", "the stream's cache does not check the CRC32C of what it reads");

    const uint64_t slot_bytes = stream->catalog().slot_bytes();
    cache::RouteLease previous;
    for (uint32_t pass = 0; pass < args.passes; ++pass) {
        for (size_t i = 0; i < sets.size(); ++i) {
            const RouteSet &set = sets[i];
            const std::string at = tag + "pass " + std::to_string(pass) + " set " + std::to_string(i) + " layer " +
                                   std::to_string(set.layer);
            const std::vector<cache::ExpertKey> keys = keys_of(set);
            cache::RouteLease lease;
            if (!stream->cache().acquire(keys.data(), static_cast<uint32_t>(keys.size()), lease, error)) {
                check(false, at + " acquire", error);
                continue;
            }
            const cache::WaitResult waited = stream->cache().wait(lease, 120000, error);
            // The set before is no longer needed once this one is pinned.
            if (!previous.empty()) stream->cache().release(previous);
            std::vector<ReadyExpertSlot> ready, reference;
            if (waited != cache::WaitResult::kReady) {
                check(false, at + " wait", waited == cache::WaitResult::kTimedOut ? "timed out" : error);
                stream->cache().release(lease);
                continue;
            }
            if (!stream->ready_slots(lease, ready, error) || !direct.load(set, reference, error)) {
                check(false, at + " slots", error);
                stream->cache().release(lease);
                continue;
            }
            ++run.route_sets;
            for (size_t r = 0; r < lease.slots().size(); ++r) {
                const cache::LeasedSlot &leased = lease.slots()[r];
                // Both projections see the whole list and its guard, wherever their exceptions are,
                // or their part of the slot's area, up to a zero guard.
                bool placed = ready[r].expert_id == set.experts[r];
                uint64_t from = leased.slot * area;
                for (const ReadyProjection *p : {&ready[r].gate_up, &ready[r].down}) {
                    const uint64_t begin = p->exceptions_slice.offset_bytes, bytes = p->exceptions_slice.length_bytes;
                    if (!stream->slot_exceptions()) {
                        placed = placed && begin == 0 && bytes == stream->exceptions().bytes();
                        continue;
                    }
                    std::vector<uint8_t> want(bytes);
                    Error werr;
                    placed = placed && begin == from && begin + bytes <= (leased.slot + 1) * area &&
                             bytes >= p->exception_length + f11_k_records_overrun_bytes(shape.inter) &&
                             store.read_into({stream->catalog().exception_file(), p->exception_base, p->exception_length}, want.data(),
                                             static_cast<size_t>(p->exception_length), werr) &&
                             !memcmp(want.data(), bytes_of(stream->exceptions()) + begin, static_cast<size_t>(bytes));
                    from = begin + bytes;
                }
                check(placed, at + " ready slot", "rank " + std::to_string(r) + " is not expert " + std::to_string(set.experts[r]) +
                                                      " over its exceptions");
                ++run.leased_slots;
                if (leased.generation > 1) ++run.reused_slots;
                const bool same = memcmp(bytes_of(stream->slots()) + leased.buffer_offset,
                                         bytes_of(direct.slots) + static_cast<uint64_t>(r) * slot_bytes,
                                         static_cast<size_t>(slot_bytes)) == 0;
                if (!same) ++run.slot_byte_mismatches;
                check(same, at + " bytes", "slot " + std::to_string(leased.slot) + " generation " +
                                               std::to_string(leased.generation) + " differs from the store's bytes of expert " +
                                               std::to_string(leased.key.expert));
            }
            // One input per route set and pass, the same for the streamed and the direct run.
            const auto x = make_dense_bf16_vec(static_cast<size_t>(shape.hidden),
                                               args.seed * 1000003ull + pass * 1009ull + i, 1.0f);
            memcpy(rig.x.contents(), x.data(), rig.out_bytes);
            if (pass == 0 && i == 0) {
                // Which check the stream's bindings carry, as the dispatcher sees it: a view whose
                // exception slice ends with the format's slack is refused for a block bound by its
                // records, which needs the guard, and runs for a block bound by the full scan.
                const ReadyProjection &g = ready[0].gate_up;
                const uint64_t end = (stream->slot_exceptions() ? 0 : g.exception_base) + g.exception_length;
                ProjectionView view;
                view.rows = shape.inter * 2;
                view.k = shape.hidden;
                view.layout = WeightLayout::kF11K;
                view.weights = g.weights_slice;
                view.exception_mode = g.exception_mode;
                view.exceptions = stream->exceptions().slice(g.exceptions_slice.offset_bytes,
                                                             std::max(end + f11::kSlack, (end & ~3ull) + 8ull));
                view.exception_base = g.exception_base;
                view.exception_length = g.exception_length;
                view.input = rig.x.slice(0, rig.out_bytes);
                view.output_bf16 = rig.scratch.slice(0, static_cast<uint64_t>(view.rows) * 2ull);
                view.output_flags = kOutputBf16;
                ComputeError verr;
                const bool ran = disp.run_gemv(view, {&stream->slots(), &stream->exceptions(), &rig.x, &rig.scratch, nullptr}, verr);
                if (block_check == F11KBlockCheck::kRecords) {
                    check(!ran && verr.field == "exceptions", at + " guard required",
                          "a streamed block bound by its records ran without the exception guard: " + verr.format());
                } else {
                    check(ran, at + " no guard required", verr.format());
                }
            }
            for (size_t p = 0; p < pairs.size(); ++p) {
                RoutedResult streamed, directly;
                if (!run_routed(disp, rig, set, ready, pairs[p], streamed, error) ||
                    !run_routed(disp, rig, set, reference, pairs[p], directly, error)) {
                    check(false, at + " " + pairs[p].name + " run", error);
                    continue;
                }
                std::string where;
                const StageDiffs d = compare_results(rig, streamed, directly, where);
                PairTotals &totals = run.pairs[p];
                ++totals.comparisons;
                totals.diffs.gate_up += d.gate_up;
                totals.diffs.mid += d.mid;
                totals.diffs.down += d.down;
                totals.diffs.sum += d.sum;
                check(where.empty(), at + " " + pairs[p].name + " parity",
                      "streamed and direct slots differ at " + where + " (" + std::to_string(d.total()) + " bytes)");
            }
            previous = std::move(lease);
        }
    }
    if (!previous.empty()) stream->cache().release(previous);
    stream->cache().drain();
    run.stats = stream->cache().stats();
    run.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const cache::CacheStats &s = run.stats;
    const uint64_t want_lookups = static_cast<uint64_t>(sets.size()) * shape.top_k * args.passes;
    check(run.route_sets == sets.size() * args.passes && s.lookups == want_lookups, tag + "coverage",
          std::to_string(run.route_sets) + " route sets compared, " + std::to_string(s.lookups) + " lookups of " +
              std::to_string(want_lookups));
    check(s.failed_loads == 0 && s.quarantined_slots == 0 && s.loads == s.demand_misses && s.hits + s.demand_misses == s.lookups,
          tag + "loads", stats_json(s));
    check(s.evictions > 0 && run.reused_slots > 0, tag + "reuse",
          "the cache was not small enough to reuse a slot: " + stats_json(s));
    check(s.hits > 0, tag + "hits", "no lookup found its slot already cached: " + stats_json(s));
    check(s.peak_pinned_slots > shape.top_k && s.peak_pinned_slots <= 2 * shape.top_k, tag + "pins",
          "peak of " + std::to_string(s.peak_pinned_slots) + " pinned slots, expected more than one route set and at most two");
    for (const PairTotals &t : run.pairs) {
        check(t.comparisons == run.route_sets && t.diffs.total() == 0, tag + t.name + " totals",
              std::to_string(t.comparisons) + " comparisons, " + std::to_string(t.diffs.total()) + " differing bytes");
    }
}

struct ContractRun {
    bool ran = false;
    uint64_t checks_before = 0, checks = 0;
};

// The slot contract on the device, on a stream of exactly two route sets.
void run_contract(const Dispatcher &disp, const WeightStore &store, const Args &args, const RoutedShape &shape,
                  const Pair &pair, Rig &rig, ContractRun &out) {
    out.checks_before = g_checks;
    ExpertStreamConfig cfg;
    cfg.shape = shape;
    cfg.capacity = 2 * shape.top_k;
    cfg.pinned_routes = 2;
    cfg.readers = args.readers;
    cfg.block_check = F11KBlockCheck::kRecords;
    cfg.sample_store = false;
    std::unique_ptr<ExpertStream> stream;
    std::string error;
    {
        // A capacity below two route sets, and a shape of another expert count, are refused at open.
        ExpertStreamConfig small = cfg;
        small.capacity = 2 * shape.top_k - 1;
        std::unique_ptr<ExpertStream> refused;
        check(!ExpertStream::open(disp, store, small, refused, error) && !refused, "contract: capacity refused",
              "a stream of fewer slots than two route sets opened");
        ExpertStreamConfig other = cfg;
        other.shape.num_experts = shape.num_experts + 1;
        check(!ExpertStream::open(disp, store, other, refused, error) && !refused, "contract: experts refused",
              "a stream opened with another expert count than the store's");
    }
    if (!ExpertStream::open(disp, store, cfg, stream, error)) {
        check(false, "contract: open", error);
        return;
    }
    out.ran = true;
    cache::ExpertCache &c = stream->cache();
    const StoreSlotCatalog &catalog = stream->catalog();

    // Three route sets without a key in common: consecutive runs of top_k experts, layer by layer.
    std::vector<RouteSet> chunks;
    for (uint32_t layer = 0; layer < catalog.layers() && chunks.size() < 3; ++layer) {
        for (uint32_t first = 0; first + shape.top_k <= catalog.experts() && chunks.size() < 3; first += shape.top_k) {
            RouteSet set;
            set.layer = layer;
            for (uint32_t e = 0; e < shape.top_k; ++e) set.experts.push_back(first + e);
            chunks.push_back(set);
        }
    }
    if (chunks.size() < 3) {
        check(false, "contract: route sets", "the store is too small for three disjoint route sets");
        return;
    }
    const auto take = [&](const RouteSet &set, cache::RouteLease &lease) {
        const std::vector<cache::ExpertKey> keys = keys_of(set);
        return c.acquire(keys.data(), static_cast<uint32_t>(keys.size()), lease, error) &&
               c.wait(lease, 120000, error) == cache::WaitResult::kReady;
    };

    cache::RouteLease a, b, third;
    std::vector<ReadyExpertSlot> ready_a;
    check(take(chunks[0], a) && take(chunks[1], b), "contract: two route sets", error);
    check(stream->ready_slots(a, ready_a, error), "contract: ready slots", error);
    const std::vector<cache::LeasedSlot> a_slots = a.slots();
    if (a_slots.size() != shape.top_k || ready_a.size() != shape.top_k) return;
    {
        // The loader's check: a pinned slot is handed out only for its own key, generation and place.
        ReadyExpertSlot got;
        cache::LeasedSlot forged = a_slots[0];
        ++forged.generation;
        check(!stream->ready_slot(forged, got, error), "contract: forged generation", "a slot was handed out under a generation it never had");
        forged = a_slots[0];
        forged.key.expert = a_slots[1].key.expert;
        check(!stream->ready_slot(forged, got, error), "contract: forged key", "a slot was handed out as another expert");
        forged = a_slots[0];
        forged.buffer_offset += catalog.slot_bytes();
        check(!stream->ready_slot(forged, got, error), "contract: forged offset", "a slot was handed out at another slot's offset");
        forged = a_slots[0];
        forged.slot = cfg.capacity;
        forged.buffer_offset = static_cast<uint64_t>(cfg.capacity) * catalog.slot_bytes();
        check(!stream->ready_slot(forged, got, error) && error.find("not a slot of this cache") != std::string::npos,
              "contract: forged slot", "a slot beyond the cache was not refused by its number: " + error);
        forged = a_slots[0];
        forged.key.group = 1;
        check(!stream->ready_slot(forged, got, error), "contract: forged group", "a slot of the MTP group was handed out");
    }

    // Every slot is pinned: a third route set finds none to take.
    const std::vector<cache::ExpertKey> third_keys = keys_of(chunks[2]);
    check(!c.acquire(third_keys.data(), static_cast<uint32_t>(third_keys.size()), third, error) && third.empty() &&
              !error.empty(),
          "contract: all pinned", "a third route set was given slots while two were pinned");

    // A batch encoded against route set A, kept unsubmitted while A's slots are reused.
    const auto x = make_dense_bf16_vec(static_cast<size_t>(shape.hidden), args.seed + 77ull, 1.0f);
    memcpy(rig.x.contents(), x.data(), rig.out_bytes);
    RoutedExpertsRequest req;
    rig.request(chunks[0], ready_a, pair, req);
    CommandBatch stale;
    RoutedExpertsPlan plan;
    ComputeError err;
    check(disp.begin_batch(stale, err) && encode_routed_experts(disp, stale, req, plan, err), "contract: encode", err.format());

    c.release(a);
    c.release(b);
    ReadyExpertSlot slot;
    check(!stream->ready_slot(a_slots[0], slot, error), "contract: unpinned refused",
          "a slot whose lease was released was handed to an encoder");

    // Route set C takes the least recently used slots: all of A's.
    check(take(chunks[2], third), "contract: third route set", error);
    bool all_reused = true, stale_refused = true, pin_refused = true;
    for (const cache::LeasedSlot &old : a_slots) {
        const cache::SlotInfo now = c.slot(old.slot);
        all_reused = all_reused && now.generation > old.generation;
        stale_refused = stale_refused && !stream->ready_slot(old, slot, error);
        pin_refused = pin_refused && !c.pin(old.slot, old.generation, error);
    }
    check(all_reused, "contract: reuse", "route set A's slots were not all given to route set C");
    check(stale_refused, "contract: stale generation refused", "a reused slot was handed out under its old generation");
    check(pin_refused, "contract: stale pin refused", "a reused slot was pinned under its old generation");
    check(!disp.commit(stale, err) && err.field == "f11_binding" && !stale.in_flight(), "contract: stale batch refused",
          "a batch encoded before its slots were reused was committed: " + err.format());
    c.release(third);

    // The binder, on a buffer of one slot with expert A0's bytes: only the block the catalog puts
    // at that place is bound.
    const cache::ExpertKey key{0, chunks[0].layer, chunks[0].experts[0]};
    const StoreSlotCatalog::Entry *entry = catalog.entry(key);
    DeviceBuffer one;
    Error werr;
    if (!entry || !disp.alloc_shared(catalog.slot_bytes(), one, err)) {
        check(false, "contract: binder setup", entry ? err.format() : "no catalog entry for the first route");
        return;
    }
    {
        ExpertDescriptor d;
        if (!store.locate_expert(ExpertGroup::kMain, key.layer, key.expert, d, werr) ||
            !store.read_into(d.slot_range, bytes_of(one), static_cast<size_t>(catalog.slot_bytes()), werr)) {
            check(false, "contract: binder read", werr.format());
            return;
        }
    }
    MetalSlotBinder by_records(disp, one, catalog, F11KBlockCheck::kRecords);
    MetalSlotBinder by_scan(disp, one, catalog, F11KBlockCheck::kFullScan);
    const auto block = [&](uint32_t b) {
        cache::BlockBinding bb;
        bb.key = key;
        bb.slot = 0;
        bb.generation = 1;
        bb.block = b;
        bb.buffer_offset = entry->source.blocks[b < cache::kSlotBlocks ? b : 0].offset;
        bb.bytes = entry->source.blocks[b < cache::kSlotBlocks ? b : 0].bytes;
        return bb;
    };
    check(by_records.bind(block(0), error) && by_records.bind(block(1), error) && by_scan.bind(block(0), error) &&
              by_scan.bind(block(1), error),
          "contract: binder binds", error);
    {
        cache::BlockBinding bad = block(2);
        // By its number, before anything is read from the catalog entry at that index.
        check(!by_records.bind(bad, error) && error.find("no block 2") != std::string::npos, "contract: binder block number",
              "block 2 of a slot was not refused by its number: " + error);
        bad = block(0);
        bad.buffer_offset += 16;
        check(!by_records.bind(bad, error), "contract: binder offset", "a block was bound 16 bytes off its place");
        bad = block(1);
        bad.bytes -= 16;
        check(!by_records.bind(bad, error), "contract: binder size", "a block of another size was bound");
        bad = block(0);
        bad.slot = 1;
        check(!by_records.bind(bad, error), "contract: binder slot", "a block was bound at another slot's offset");
        bad = block(0);
        bad.key.group = 1;
        check(!by_records.bind(bad, error), "contract: binder group", "a block of the MTP group was bound");
        bad = block(0);
        bad.key.layer = catalog.layers();
        check(!by_records.bind(bad, error), "contract: binder layer", "a block of a layer the store lacks was bound");
        bad = block(0);
        bad.key.expert ^= 1u;  // another expert's exception range over this expert's records
        check(!by_records.bind(bad, error), "contract: binder cross expert",
              "a block was bound to another expert's exception range");
    }
    {
        // One more exception code than row 0's record counts: only the full scan can see it.
        const StoreSlotCatalog::Block &shape0 = entry->blocks[0];
        uint8_t *row0 = bytes_of(one);
        bool flipped = false;
        for (int col = 0; col < shape0.k && !flipped; ++col) {
            uint64_t ra = 0, ca = 0;
            int bit = 0;
            f11::place_k(col, shape0.k, ra, ca, bit);
            if (f11::get3(row0 + ca, bit) != 7u) {
                f11::put3(row0 + ca, bit, 7u);
                flipped = true;
            }
        }
        check(flipped && !by_scan.bind(block(0), error), "contract: full scan sees codes",
              "the full scan bound a block with one more exception code than its records count");
        check(by_records.bind(block(0), error), "contract: records do not see codes", error);
        // A row record that no longer chains is refused by both.
        bytes_of(one)[f11::dense_bytes_k(shape0.rows, shape0.k) + 4] = 250;  // row 0: exponent base above 249
        check(!by_records.bind(block(0), error) && !by_scan.bind(block(0), error), "contract: records refused",
              "a block with a broken row record was bound");
    }
    out.checks = g_checks - out.checks_before;
}

int usage(const std::string &error) {
    fprintf(stderr, "test_stream: %s\n", error.c_str());
    fprintf(stderr,
            "usage: test_stream --ckpt DIR --f11 DIR [--f11res DIR] --kernels FILE --json FILE\n"
            "         [--spec production|registry] [--pairs selected,scalar|gd,...] [--checks records,full_scan]\n"
            "         [--seed N] [--route-sets N] [--top-k N] [--capacity N] [--passes N] [--readers N]\n");
    return 2;
}

}  // namespace

int main(int argc, char **argv) {
    stbl::metal::BenchmarkLock benchmark_lock;
    if (!benchmark_lock.acquire(stbl::metal::BenchmarkLock::Use::Checkpoint)) return 75;
    Args args;
    std::string error;
    if (!parse_args(argc, argv, args, error)) return usage(error);

    std::string stage = "dispatcher_create", device, kernel_sha, revision;
    std::vector<StreamRun> runs;
    ContractRun contract;
    std::vector<Pair> pairs;
    RoutedShape shape = kQwen4RoutedShape;
    std::vector<RouteSet> sets;

    const auto finish = [&](const std::string &fatal) {
        if (!fatal.empty()) check(false, stage, fatal);
        const bool passed = g_failures.empty();
        std::string j = "{\n";
        j += "  \"schema_version\": 1,\n  \"kind\": \"stream_parity\",\n";
        j += "  \"status\": " + json_escape(passed ? "passed" : "failed") + ",\n";
        j += "  \"passed\": " + std::string(passed ? "true" : "false") + ",\n";
        j += "  \"repo_revision\": " + json_escape(STBL_REPO_REVISION) + ",\n";
        j += "  \"checkpoint_revision\": " + json_escape(revision) + ",\n";
        j += "  \"device\": " + json_escape(device) + ",\n";
        j += "  \"kernel_sha256\": " + json_escape(kernel_sha) + ",\n";
        j += "  \"spec\": " + json_escape(args.spec) + ",\n";
        j += "  \"seed\": " + std::to_string(args.seed) + ",\n";
        j += "  \"shape\": {\"hidden\": " + std::to_string(shape.hidden) + ", \"inter\": " + std::to_string(shape.inter) +
             ", \"num_experts\": " + std::to_string(shape.num_experts) + ", \"top_k\": " + std::to_string(shape.top_k) + "},\n";
        j += "  \"capacity\": " + std::to_string(args.capacity ? args.capacity : 2 * shape.top_k) + ",\n";
        j += "  \"route_sets\": " + std::to_string(sets.size()) + ",\n";
        j += "  \"passes\": " + std::to_string(args.passes) + ",\n";
        j += "  \"readers\": " + std::to_string(args.readers) + ",\n";
        j += "  \"checks\": " + std::to_string(g_checks) + ",\n";
        j += "  \"contract\": {\"ran\": " + std::string(contract.ran ? "true" : "false") + ", \"checks\": " +
             std::to_string(contract.checks) + "},\n";
        j += "  \"runs\": [";
        for (size_t i = 0; i < runs.size(); ++i) {
            const StreamRun &r = runs[i];
            char secs[32];
            snprintf(secs, sizeof secs, "%.3f", r.seconds);
            j += std::string(i ? "," : "") + "\n    {\"block_check\": " + json_escape(r.check) +
                 ", \"opened\": " + (r.opened ? "true" : "false") +
                 ", \"sampled_store\": " + (r.sampled ? "true" : "false") +
                 ", \"sample_expert_blocks\": " + std::to_string(r.sample_blocks) +
                 ", \"route_sets_compared\": " + std::to_string(r.route_sets) +
                 ", \"leased_slots\": " + std::to_string(r.leased_slots) +
                 ", \"reused_slots\": " + std::to_string(r.reused_slots) +
                 ", \"slot_byte_mismatches\": " + std::to_string(r.slot_byte_mismatches) +
                 ", \"seconds\": " + secs + ",\n     \"cache\": " + stats_json(r.stats) + ",\n     \"pairs\": [";
            for (size_t p = 0; p < r.pairs.size(); ++p) {
                const PairTotals &t = r.pairs[p];
                j += std::string(p ? ", " : "") + "{\"pair\": " + json_escape(t.name) + ", \"gate_up\": " +
                     json_escape(t.gate_up) + ", \"down\": " + json_escape(t.down) + ", \"comparisons\": " +
                     std::to_string(t.comparisons) + ", \"gate_up_diff_bytes\": " + std::to_string(t.diffs.gate_up) +
                     ", \"mid_diff_bytes\": " + std::to_string(t.diffs.mid) + ", \"down_diff_bytes\": " +
                     std::to_string(t.diffs.down) + ", \"sum_diff_bytes\": " + std::to_string(t.diffs.sum) + "}";
            }
            j += "]}";
        }
        j += runs.empty() ? "],\n" : "\n  ],\n";
        j += "  \"failures\": [";
        for (size_t i = 0; i < g_failures.size(); ++i) {
            j += std::string(i ? ",\n    " : "\n    ") + json_escape(g_failures[i]);
        }
        j += g_failures.empty() ? "]\n}\n" : "\n  ]\n}\n";
        const bool written = stbl::metal::compute::report::atomic_write_text(args.json, j);
        if (!written) fprintf(stderr, "test_stream: could not write the report to --json\n");
        printf("test_stream: %s (%llu checks, %zu failed)\n", passed && written ? "PASS" : "FAIL",
               static_cast<unsigned long long>(g_checks), g_failures.size());
        return passed && written ? 0 : 1;
    };

    // No report of an earlier run survives a run that stops early.
    remove(args.json.c_str());
    g_paths.add(args.ckpt, "<ckpt>");
    g_paths.add(args.f11, "<f11>");
    g_paths.add(args.f11res, "<f11res>");
    g_paths.add_cwd_and_home();

    std::unique_ptr<Dispatcher> disp;
    ComputeError err;
    if (!Dispatcher::create(args.kernels, "", disp, err) || !disp) return finish(err.format());
    device = disp->device_caps().name;
    kernel_sha = disp->compiler_settings().kernel_sha256;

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
    shape.num_experts = store->catalog().expert_store.experts;
    shape.top_k = args.top_k;
    StoreSlotCatalog catalog;
    if (!catalog.load(*store, shape, error)) return finish(error);
    if (shape.top_k + shape.top_k / 2 > catalog.experts()) {
        return finish("route sets of " + std::to_string(shape.top_k) + " need more than " +
                      std::to_string(catalog.experts()) + " experts per layer");
    }
    for (const std::string &name : split_list(args.pairs)) {
        Pair pair;
        if (!make_pair(name, *disp, shape, pair, error)) return finish(error);
        pairs.push_back(pair);
    }
    std::vector<F11KBlockCheck> block_checks;
    for (const std::string &name : split_list(args.checks)) {
        if (name == "records") block_checks.push_back(F11KBlockCheck::kRecords);
        else if (name == "full_scan") block_checks.push_back(F11KBlockCheck::kFullScan);
        else return finish("unknown block check " + name + " (records or full_scan)");
    }
    if (pairs.empty() || block_checks.empty()) return finish("no pair or no block check to run");
    sets = choose_route_sets(args.seed, catalog.layers(), catalog.experts(), shape.top_k, args.route_sets);

    DirectSlots direct(*disp, *store, shape);
    Rig rig;
    if (!direct.open(catalog, error) || !rig.open(*disp, shape, error)) return finish(error);

    stage = "contract";
    run_contract(*disp, *store, args, shape, pairs.front(), rig, contract);

    stage = "stream";
    runs.resize(block_checks.size());
    for (size_t i = 0; i < block_checks.size(); ++i) {
        // The store is sampled once; the stream of the second check reads the same open store.
        run_stream(*disp, *store, args, shape, block_checks[i], i == 0, sets, pairs, direct, rig, runs[i]);
    }
    return finish("");
}
