// Offline Phase 3 grouped replay. Stage one layer at a time so that every
// schedule sees the same resident slots without requiring the whole checkpoint.
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "metal/compute/benchmark_lock.h"
#include "host_env.h"
#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/moe_batch.h"
#include "models/qwen4_moe/metal/moe_replay.h"
#include "models/qwen4_moe/metal/resident_stage.h"
#include "report.h"

namespace {
using namespace stbl::metal::compute;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
using Clock = std::chrono::steady_clock;
constexpr auto shape = kQwen4MoeSublayerShape;
constexpr uint32_t ranks = shape.routed.top_k, experts = shape.routed.num_experts;
constexpr uint64_t hidden = 2 * shape.routed.hidden, mid = 2 * shape.routed.inter;
constexpr uint64_t shared = 2 * shape.shared_inter;

void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

const uint8_t *ptr(const DeviceBuffer &buf, uint64_t offset = 0) {
    return static_cast<const uint8_t *>(buf.contents()) + offset;
}

struct Sample {
    double wall = 0, gpu = 0;
    uint32_t submissions = 0, dispatches = 0, unique = 0, tiles = 0, rows = 0;
    void add(double seconds, uint32_t count, Clock::time_point start) {
        wall += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        gpu += seconds * 1e6;
        ++submissions;
        dispatches += count;
    }
};

struct Layer {
    ReadyRouter router;
    ReadySharedExpert common;
    DeviceBuffer residents, input, scratch, output;
    MoeSublayerLayout layout;
    std::vector<ReadyExpertSlot> slots;
    std::array<uint32_t, experts> lookup{};
    std::vector<RouteSelection> routes;
    std::vector<cache::RouteLease> pins;
    MoeBatchWorkspace ws;
    ComputeError err;

    void load(const Dispatcher &d, const WeightStore &store, ExpertStream &stream, const cache::RouteTrace &trace,
              uint32_t layer, uint32_t first, uint32_t n) {
        LayerResidents weights;
        LayerResidentOffsets offsets;
        require(load_layer_residents(store, layer, shape, weights, err) &&
                layer_resident_offsets(shape, offsets, err) && d.alloc_shared(offsets.total_bytes, residents, err) &&
                copy_layer_residents(weights, shape, static_cast<uint8_t *>(residents.contents()), residents.bytes(), err) &&
                describe_layer_residents(residents, 0, shape, router, common, err) &&
                moe_sublayer_layout(shape, kMoeTraceNone, layout, err) &&
                d.alloc_shared(n * hidden, input, err) && d.alloc_shared(n * hidden, output, err) &&
                d.alloc_shared(n * layout.total_bytes, scratch, err), "layer setup");
        MoeReplayConfig cfg;
        std::array<bool, experts> used{};
        routes.resize(n);
        for (uint32_t c = 0; c < n; ++c) {
            const auto x = make_dense_bf16_vec(shape.routed.hidden, cfg.input_seed + layer + 40ull * (first + c),
                                               cfg.input_scale);
            memcpy(static_cast<uint8_t *>(input.contents()) + c * hidden, x.data(), hidden);
            auto &route = routes[c];
            route.top_k = ranks;
            for (uint32_t r = 0; r < ranks; ++r) {
                const uint32_t id = trace.route(trace.prefill_records + first + c, layer)[r];
                used[id] = true;
                route.expert_ids[r] = id;
                route.weights[r] = cfg.rank_weights[r];
            }
        }
        std::vector<cache::ExpertKey> keys;
        for (uint32_t id = 0; id < experts; ++id)
            if (used[id]) keys.push_back({0, layer, id});
        std::string error;
        for (size_t i = 0; i < keys.size(); i += ranks) {
            pins.emplace_back();
            require(stream.cache().acquire(keys.data() + i, std::min<size_t>(ranks, keys.size() - i),
                                           pins.back(), error), "pin");
        }
        for (auto &lease : pins) {
            require(stream.cache().wait(lease, 60000, error) == cache::WaitResult::kReady, "load");
            for (const auto &s : lease.slots()) {
                ReadyExpertSlot slot;
                require(stream.ready_slot(s, slot, error), "ready slot");
                lookup[slot.expert_id] = slots.size();
                slots.push_back(slot);
            }
        }
    }

    // Keep the previous rank-batched F11 path. Amortize commit and wait over
    // independent inputs even in the control. Scratch and outputs stay distinct.
    Sample serial(const Dispatcher &d) {
        Sample sample;
        for (uint32_t i = 0; i < routes.size(); i += 40) {
            const auto start = Clock::now();
            const uint32_t end = std::min<uint32_t>(routes.size(), i + 40);
            CommandBatch b;
            require(d.begin_batch(b, err), "begin");
            for (uint32_t c = i; c < end; ++c) {
                MoeSublayerRequest req{};
                req.shape = shape;
                req.shared = &common;
                req.router = &router;
                req.input = &input;
                req.input_slice = input.slice(c * hidden, hidden);
                req.output = &output;
                req.output_slice = output.slice(c * hidden, hidden);
                req.scratch = &scratch;
                req.scratch_slice = scratch.slice(c * layout.total_bytes, layout.total_bytes);
                req.gate_up_variant = req.down_variant = {F11DecodeKind::kDec4Words, 0};
                req.batch_ranks = true;
                ReadyExpertSlot active[ranks];
                for (uint32_t r = 0; r < ranks; ++r) active[r] = slots[lookup[routes[c].expert_ids[r]]];
                req.slots = active;
                req.slot_count = ranks;
                RouterRequest head{shape, &router, &input, req.input_slice, &scratch, req.scratch_slice};
                RouterPlan rp;
                MoeSublayerPlan plan;
                require(set_routes(req, routes[c], err) && encode_router(d, b, head, rp, err) &&
                        encode_moe_sublayer(d, b, req, plan, err), "serial encode");
            }
            GemvTiming t;
            require(d.commit(b, err) && d.wait(b, t, err), "serial submit");
            for (uint32_t c = i; c < end; ++c) {
                const auto *p = ptr(scratch, c * layout.total_bytes + layout.logits_bf16);
                RouteSelection ignored;
                require(select_routes(reinterpret_cast<const uint16_t *>(p), shape.routed, ignored, nullptr, err),
                        "serial selection");
            }
            sample.add(t.gpu_seconds, t.dispatches, start);
        }
        sample.unique = sample.tiles = sample.rows = ranks * routes.size();
        return sample;
    }

    void compare(uint32_t i, uint32_t n) const {
        const auto *map = reinterpret_cast<const RouteResultDevice *>(ptr(ws.storage, ws.routes.offset_bytes));
        const auto &rt = layout.routed_layout;
        for (uint32_t c = 0; c < n; ++c) {
            const auto *s = ptr(scratch, (i + c) * layout.total_bytes);
            auto same = [&](BufferSlice sl, uint32_t row, uint64_t length, const uint8_t *ref, const char *name) {
                require((row + 1ull) * length <= sl.length_bytes &&
                        !memcmp(ptr(ws.storage, sl.offset_bytes + row * length), ref, length), name);
            };
            same(ws.outputs, c, hidden, ptr(output, (i + c) * hidden), "output");
            same(ws.routed_sum, c, hidden, s + layout.routed_sum_bf16, "routed sum");
            same(ws.logits, c, 2 * experts, s + layout.logits_bf16, "logits");
            same(ws.shared_gate, c, 2 * kSharedGateRows, s + layout.shared_gate_bf16, "gate");
            same(ws.shared_gu, c, 2 * shared, s + layout.shared_gate_up_bf16, "shared gate/up");
            same(ws.shared_mid, c, shared, s + layout.shared_mid_bf16, "shared mid");
            same(ws.shared_down, c, hidden, s + layout.shared_down_bf16, "shared down");
            require(map[c].top_k == ranks, "rank count");
            for (uint32_t r = 0; r < ranks; ++r) {
                require(map[c].expert_ids[r] == routes[i + c].expert_ids[r] &&
                        !memcmp(&map[c].weights[r], &routes[i + c].weights[r], sizeof(float)), "rank or weight");
                const auto row = map[c].slot_indices[r];
                same(ws.routed_gu, row, 2 * mid, s + layout.routed + rt.gate_up_bf16 + r * rt.gate_up_bf16_stride, "gate/up");
                same(ws.routed_mid, row, mid, s + layout.routed + rt.mid_bf16 + r * rt.mid_bf16_stride, "mid");
                same(ws.routed_down, row, hidden, s + layout.routed + rt.down_bf16 + r * rt.down_bf16_stride, "down");
            }
        }
    }

    Sample grouped(const Dispatcher &d, uint32_t width, uint32_t limit, bool poison = false) {
        Sample sample;
        for (uint32_t i = 0; i < routes.size(); i += width) {
            const uint32_t n = std::min<uint32_t>(width, routes.size() - i);
            if (poison && ws.storage.valid()) memset(ws.storage.contents(), 0xff, ws.storage.bytes());
            const auto start = Clock::now();
            std::vector<RouteSelection> batch(routes.begin() + i, routes.begin() + i + n);
            MoeBatchRequest req{&router, &common, slots.data(), uint32_t(slots.size()), &input,
                                input.slice(i * hidden, n * hidden), n, &batch, limit};
            require(run_moe_batch(d, req, ws, err), "grouped");
            sample.add(ws.gpu_seconds, ws.dispatches, start);
            require(ws.submissions == 1, "trace submission count");
            sample.unique += ws.active_experts;
            sample.tiles += ws.expert_tiles;
            sample.rows += ws.grouped_rows;
            compare(i, n);
        }
        return sample;
    }
};

uint32_t number(const char *text, uint32_t limit) {
    uint32_t v = 0;
    const auto *end = text + std::strlen(text);
    const auto result = std::from_chars(text, end, v);
    require(result.ec == std::errc{} && result.ptr == end && v <= limit, "number out of range");
    return v;
}

void run(int argc, char **argv) {
    require(argc >= 10, "usage: bench_grouped CKPT F11 F11RES KERNELS TRACE SKIP LAYERS PASSES WIDTH[/TILE]...");
    const uint32_t first = number(argv[6], 4096), layers = number(argv[7], 40), passes = number(argv[8], 100);
    require(layers && passes, "empty run");
    cache::RouteTrace trace;
    std::string error, trace_sha;
    require(cache::read_route_trace(argv[5], trace, error) && report::sha256_file_hex(argv[5], trace_sha, error),
            "read trace");
    require(trace.header.layers == 40 && trace.header.experts == experts && trace.header.top_k == ranks &&
            trace.decode_records > first && trace.decode_records - first <= 4096, "unexpected trace dimensions");
    const uint32_t n = trace.decode_records - first;
    using Cell = std::pair<uint32_t, uint32_t>;
    std::vector<Cell> widths{{1, 1}};
    for (int i = 9; i < argc; ++i) {
        const std::string arg(argv[i]);
        const auto slash = arg.find('/');
        const auto width = number(arg.substr(0, slash).c_str(), n);
        const auto limit = slash == std::string::npos ? 32u : number(arg.c_str() + slash + 1, 32);
        const Cell cell{width, limit};
        require(width > 1 && limit && !(limit & (limit - 1)) &&
                std::find(widths.begin(), widths.end(), cell) == widths.end(), "bad or duplicate schedule");
        widths.push_back(cell);
    }
    auto host = selection::capture_host_environment_start();
    std::unique_ptr<Dispatcher> d;
    ComputeError err;
    if (!Dispatcher::create(argv[4], "", d, err)) throw std::runtime_error(err.format());
    require(d->has_resident_kernels(), "load throughput kernels");
    std::unique_ptr<WeightStore> store;
    Error werr;
    CheckpointRevision rev;
    require(WeightStore::open(argv[1], StorePaths{argv[2], argv[3]}, qwen4_moe_production_spec(), store, werr, &rev),
            "open production store");
    std::unique_ptr<ExpertStream> stream;
    ExpertStreamConfig cfg;
    cfg.capacity = experts;
    cfg.pinned_routes = experts / ranks;
    require(ExpertStream::open(*d, *store, cfg, stream, error), "open expert stream");
    const auto kind = d->has_bf16_panels() ? "phase3_grouped_v4" :
                      d->has_f11_panels() ? "phase3_grouped_v3" :
                      d->has_intermediate_mc_widths() ? "phase3_grouped_v2" : "phase3_grouped_v1";
    std::cout << "{\"kind\":\"" << kind << "\",\"device\":" << report::json_escape(d->device_caps().name)
              << ",\"revision\":" << report::json_escape(STBL_REPO_REVISION)
              << ",\"checkpoint\":" << report::json_escape(rev.expected)
              << ",\"kernel\":\"" << d->compiler_settings().kernel_sha256 << "\",\"trace\":\"" << trace_sha
              << "\",\"skip\":" << first << ",\"tokens\":" << n << ",\"layers\":" << layers
              << ",\"passes\":" << passes << ",\"samples\":[\n";
    selection::MemorySample before, after;
    require(selection::sample_memory(before), "memory sample");
    for (uint32_t l = 0; l < layers; ++l) {
        Layer layer;
        try {
            layer.load(*d, *store, *stream, trace, l, first, n);
            layer.serial(*d);
            const auto *words = static_cast<const uint16_t *>(layer.output.contents());
            for (uint64_t i = 0; i < n * hidden / 2; ++i)
                require((words[i] & 0x7f80u) != 0x7f80u, "nonfinite control output");
            const auto digest = report::sha256_hex(ptr(layer.output), n * hidden);
            for (const auto &[width, limit] : widths)
                if (width != 1) layer.grouped(*d, width, limit, true);
            auto order = widths;
            for (uint32_t pass = 0; pass < passes; ++pass) {
                for (const auto &cell : order) {
                    const auto [width, limit] = cell;
                    // Include every submission of the cell in the paging check.
                    // None of these system calls are inside a wall timer.
                    selection::MemorySample start, end;
                    require(selection::sample_memory(start), "cell memory sample");
                    const Sample s = width == 1 ? layer.serial(*d) : layer.grouped(*d, width, limit);
                    require(selection::sample_memory(end), "cell memory sample");
                    require(s.wall > 0 && s.gpu > 0 && report::sha256_hex(ptr(layer.output), n * hidden) == digest,
                            "invalid timing or changed control");
                    if (l || pass || cell != order.front()) std::cout << ",\n";
                    std::cout << "{\"layer\":" << l << ",\"pass\":" << pass << ",\"width\":" << width << ",\"limit\":" << limit
                              << ",\"wall_us\":" << s.wall << ",\"gpu_us\":" << s.gpu
                              << ",\"submissions\":" << s.submissions << ",\"dispatches\":" << s.dispatches
                              << ",\"unique\":" << s.unique << ",\"tiles\":" << s.tiles << ",\"rows\":" << s.rows
                              << ",\"swapins\":" << end.swapins - start.swapins
                              << ",\"swapouts\":" << end.swapouts - start.swapouts
                              << ",\"pressure\":" << end.pressure
                              << ",\"verified_rows\":" << (width == 1 ? 0 : n) << ",\"output\":\"" << digest << "\"}" << std::flush;
                    fprintf(stderr, "L%02u pass %u width %4u/%2u wall %7.2f GPU %7.2f us/row\n",
                            l, pass, width, limit, s.wall / n, s.gpu / n);
                }
                std::reverse(order.begin(), order.end());
            }
        } catch (...) {
            for (auto &p : layer.pins) stream->cache().quarantine(p);
            if (!layer.err.field.empty()) std::cerr << layer.err.format() << "\n";
            throw;
        }
        for (auto &p : layer.pins) stream->cache().release(p);
    }
    require(selection::sample_memory(after), "memory sample");
    selection::capture_host_environment_end(host);
    std::cout << "],\"swapins\":" << after.swapins - before.swapins << ",\"swapouts\":" << after.swapouts - before.swapouts
              << ",\"pressure\":" << after.pressure << ",\"environment\":" << selection::host_environment_json(host) << "}\n";
}
}  // namespace

int main(int argc, char **argv) {
    stbl::metal::BenchmarkLock benchmark_lock;
    if (!benchmark_lock.acquire()) return 75;
    try {
        run(argc, argv);
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
