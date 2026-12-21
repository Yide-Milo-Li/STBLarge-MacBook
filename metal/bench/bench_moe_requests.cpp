// Compare independent requests with P0 on a single resident main layer.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>

#include "host_env.h"
#include "metal/compute/benchmark_lock.h"
#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/moe_chain_weights.h"
#include "models/qwen4_moe/metal/moe_requests.h"
#include "report.h"
#include "selection_eval.h"

namespace {
using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::metal::compute::selection;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;
using Clock = MoeRequestBatcher::Clock;
constexpr auto shape = kQwen4MoeSublayerShape;
constexpr unsigned hidden = shape.routed.hidden, experts = shape.routed.num_experts, ranks = shape.routed.top_k;
constexpr unsigned block = MoeRequestBatcher::capacity, count = 2 * block;
constexpr unsigned bytes = hidden * sizeof(uint16_t);

int fail(const std::string &what, const ComputeError &err = {}) {
    std::fprintf(stderr, "bench_moe_requests: %s %s\n", what.c_str(), err.format().c_str());
    return 1;
}

uint64_t request_id(unsigned i) { return (1ull << 40) + count - i; }

struct Output {
    uint64_t id;
    uint16_t logits[experts], output[hidden];
    uint32_t ids[ranks];
    float weights[ranks];

    bool matches(const Output &ref) const {
        return id == ref.id && !std::memcmp(logits, ref.logits, sizeof(logits)) &&
               !std::memcmp(output, ref.output, sizeof(output)) && !std::memcmp(ids, ref.ids, sizeof(ids)) &&
               !std::memcmp(weights, ref.weights, sizeof(weights));
    }
};

struct Single {
    const Dispatcher &disp;
    DeviceBuffer input, scratch, output;
    MoeSublayerLayout layout;

    explicit Single(const Dispatcher &d) : disp(d) {}
    bool init(ComputeError &err) {
        return moe_sublayer_layout(shape, kMoeTraceNone, layout, err) && disp.alloc_shared(bytes, input, err) &&
               disp.alloc_shared(layout.total_bytes, scratch, err) && disp.alloc_shared(bytes, output, err);
    }

    // The oracle uses a separate GPU projection and unpacked BF16 experts.
    // P0 uses the four-way host projection and packed GD projections.
    bool run(const MoeChainLayer &layer, bool oracle, uint64_t id, const uint16_t *x,
             Output &out, double &gpu, ComputeError &err) {
        const auto in = input.slice(0, bytes), tmp = scratch.slice(0, layout.total_bytes);
        std::memcpy(input.contents(), x, bytes);
        if (oracle) {
            RouterRequest router{shape, &layer.router, &input, in, &scratch, tmp, kMoeTraceNone};
            RouterPlan plan;
            CommandBatch cb;
            GemvTiming t;
            if (!disp.begin_batch(cb, err) || !encode_router(disp, cb, router, plan, err) ||
                !disp.commit(cb, err) || !disp.wait(cb, t, err) || t.dispatches != 1) return false;
            std::memcpy(out.logits, static_cast<const uint8_t *>(scratch.contents()) + layout.logits_bf16,
                        sizeof(out.logits));
        } else {
            const auto &w = layer.router.weights;
            const auto *base = static_cast<const uint8_t *>(w.weights->contents()) + w.weights_slice.offset_bytes;
            if (!qwen4_router_logits_host(reinterpret_cast<const uint16_t *>(base), w.weights_slice.length_bytes / 2,
                                          x, hidden, out.logits, err)) return false;
        }
        MoeSublayerRequest req{};
        req.shape = shape;
        req.router = &layer.router;
        req.shared = &layer.shared;
        req.input = &input;
        req.input_slice = in;
        req.scratch = &scratch;
        req.scratch_slice = tmp;
        req.output = &output;
        req.output_slice = output.slice(0, bytes);
        req.gate_up_variant = {F11DecodeKind::kDec4Words, 0};
        req.down_variant = {F11DecodeKind::kDec4Bytes, 0};
        RouteSelection sel;
        if (!select_routes(out.logits, shape.routed, sel, nullptr, err) || !set_routes(req, sel, err)) return false;
        ReadyExpertSlot slots[ranks];
        for (unsigned i = 0; i < ranks; ++i) slots[i] = layer.slots[sel.expert_ids[i]];
        req.slots = slots;
        req.slot_count = ranks;
        MoeSublayerPlan plan;
        CommandBatch cb;
        GemvTiming t;
        if (!disp.begin_batch(cb, err) || !encode_moe_sublayer(disp, cb, req, plan, err) ||
            !disp.commit(cb, err) || !disp.wait(cb, t, err) || t.dispatches != 23) return false;
        gpu += t.gpu_seconds;
        out.id = id;
        std::memcpy(out.ids, sel.expert_ids, sizeof(out.ids));
        std::memcpy(out.weights, sel.weights, sizeof(out.weights));
        std::memcpy(out.output, output.contents(), bytes);
        return true;
    }
};

bool copy_results(const MoeRequestBatcher &q, unsigned n, Output *out) {
    if (q.pending() || q.completed() != n || !q.batch() || q.batch()->submissions != 2 ||
        q.result(n).output) return false;
    for (unsigned j = 0; j < n; ++j) {
        const auto r = q.result(j);
        if (!r.routes || r.routes->top_k != ranks) return false;
        auto &o = out[j];
        o.id = r.id;
        std::memcpy(o.output, r.output, sizeof(o.output));
        std::memcpy(o.logits, r.logits, sizeof(o.logits));
        std::memcpy(o.ids, r.routes->expert_ids, sizeof(o.ids));
        std::memcpy(o.weights, r.routes->weights, sizeof(o.weights));
    }
    return true;
}

// Use a controlled clock for deadlines. A short final batch cannot inherit
// the previous group's deadline, results or route map.
bool boundaries(MoeRequestBatcher &q, const uint16_t *x, const Output &ref, ComputeError &err) {
    using namespace std::chrono_literals;
    const auto now = Clock::time_point{};
    if (q.ready(now) || q.flush(err) || q.enqueue(1, nullptr, hidden, err) ||
        q.enqueue(1, x, hidden - 1, err) || q.pending()) return false;
    std::vector<uint16_t> row(x, x + hidden);
    if (!q.enqueue(ref.id, row.data(), hidden, err, now)) return false;
    row[0] = 0x7fc0;
    Output out;
    if (q.ready(now + 999us) || !q.ready(now + 1ms) || !q.flush(err) ||
        !copy_results(q, 1, &out) || !out.matches(ref)) return false;
    if (!q.enqueue(2, x, hidden, err, now + 2ms) || q.ready(now + 2ms) || q.batch() || q.result(0).output ||
        !q.enqueue(3, row.data(), hidden, err, now + 2500us) || !q.ready(now + 3ms) ||
        q.flush(err) || err.field != "logits" || q.pending() || q.completed() || q.batch() || q.result(0).output)
        return false;
    for (unsigned i = 0; i < block; ++i) {
        if (!q.enqueue(i, x, hidden, err, now) || q.ready(now) != (i + 1 >= 512)) return false;
    }
    return !q.enqueue(0, x, hidden, err, now) && q.pending() == block && q.flush(err) &&
           q.completed() == block && q.result(block - 1).id == block - 1 &&
           !std::memcmp(q.result(block - 1).output, ref.output, bytes);
}
}  // namespace

int main(int argc, char **argv) {
    std::string ckpt, f11, res, kernels = "throughput.metal", json, layer_arg, mode = "benchmark";
    const auto args = StrictArgParser::parse(argc, argv, {
        {"--ckpt", &ckpt}, {"--f11", &f11}, {"--f11res", &res}, {"--kernels", &kernels},
        {"--layer", &layer_arg}, {"--json", &json}, {"--mode", &mode}});
    uint64_t layer = 0;
    const bool verify = mode == "verify";
    if (!args.ok || !parse_u64_strict(layer_arg, layer) || layer >= 40 || ckpt.empty() ||
        (!verify && (mode != "benchmark" || json.empty()))) return fail("bad arguments");
    using Lock = stbl::metal::BenchmarkLock;
    Lock lock;
    if (!lock.acquire(verify ? Lock::Use::Checkpoint : Lock::Use::Measurement)) return 75;
    RunHeader header;
    header.kind = "resident_moe_requests";
    header.run_id = make_fresh_run_id();
    header.started_utc = utc_now_iso();
    header.repo_revision = STBL_REPO_REVISION;
    header.seed = 0x82130000ull + layer * 65536;
    auto env = capture_host_environment_start();
    MemorySample start{}, loaded{}, warmed{}, end{};
    if (!sample_memory(start)) return fail("initial memory");
    std::unique_ptr<Dispatcher> disp;
    std::unique_ptr<WeightStore> store;
    std::unique_ptr<ResidentMoeLayer> owner;
    ComputeError err;
    Error we;
    if (f11.empty()) f11 = ckpt + ".f11";
    if (res.empty()) res = ckpt + ".f11res";
    if (!WeightStore::open(ckpt, {f11, res}, qwen4_moe_production_spec(), store, we)) return fail(we.format());
    header.checkpoint = store->catalog().revision;
    if (!Dispatcher::create(kernels, "", disp, err) || !ResidentMoeLayer::load(*disp, *store, layer, true, owner, err) ||
        !sample_memory(loaded)) return fail("resident layer", err);
    Single single(*disp);
    if (!single.init(err)) return fail("single setup", err);
    MoeRequestBatcher q(*disp, owner->packed(), std::chrono::milliseconds(1));
    std::vector<Output> ref(count), got(block);
    std::vector<std::vector<uint16_t>> inputs(count);
    double unused = 0;
    for (unsigned i = 0; i < count; ++i) {
        inputs[i] = make_dense_bf16_vec(hidden, header.seed + i);
        if (!single.run(owner->control(), true, request_id(i), inputs[i].data(), ref[i], unused, err))
            return fail("BF16 control", err);
    }
    if (!boundaries(q, inputs[0].data(), ref[0], err)) return fail("request boundaries", err);
    std::ostringstream rows;
    rows << std::setprecision(17);
    bool first = true;
    auto run = [&](unsigned width, unsigned offset, unsigned round, bool record) {
        const unsigned n = width == 1 ? block : width;
        double gpu = 0;
        const auto begin = Clock::now();
        for (unsigned j = 0; j < n; ++j) {
            const unsigned i = offset + j;
            if (width == 1) {
                if (!single.run(owner->packed(), false, request_id(i), inputs[i].data(), got[j], gpu, err))
                    return false;
            } else if (!q.enqueue(request_id(i), inputs[i].data(), hidden, err)) return false;
        }
        if (width != 1) {
            if (!q.ready() || !q.flush(err) || !copy_results(q, n, got.data())) return false;
            gpu = q.batch()->gpu_seconds;
        }
        const double wall = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
        for (unsigned j = 0; j < n; ++j) {
            if (!got[j].matches(ref[offset + j])) {
                err = {"parity", "width " + std::to_string(width) + " input " + std::to_string(offset + j)};
                return false;
            }
        }
        if (record) {
            rows << (first ? "" : ",\n") << "{\"round\":" << round << ",\"width\":" << width
                 << ",\"offset\":" << offset << ",\"inputs\":" << n << ",\"wall_us\":" << wall
                 << ",\"gpu_us\":" << gpu * 1e6;
            if (width != 1) {
                const auto &ws = *q.batch();
                rows << ",\"active\":" << ws.active_experts << ",\"tiles\":" << ws.expert_tiles
                     << ",\"padded_rows\":" << ws.grouped_rows << ",\"submissions\":" << ws.submissions
                     << ",\"dispatches\":" << ws.dispatches;
            }
            rows << "}";
            first = false;
        }
        return true;
    };
    constexpr unsigned paths[] = {1, 512, 1024};
    for (auto width : paths) {
        for (unsigned i = 0; i < count; i += width == 1 ? block : width)
            if (!run(width, i, 0, false)) return fail("warmup parity", err);
    }
    std::printf("L%llu: queue boundaries and %u BF16 controls passed at all widths\n", layer, count);
    if (verify) return 0;
    if (!sample_memory(warmed)) return fail("warmup memory");
    // All six permutations, repeated on both halves of the input corpus.
    for (unsigned round = 0; round < 12; ++round) {
        for (unsigned j = 0; j < 3; ++j) {
            const unsigned k = (j + round / 2) % 3;
            const unsigned width = paths[round % 2 ? 2 - k : k];
            const unsigned offset = (round / 6) * block;
            if (!run(width, offset, round, true) ||
                (width == 512 && !run(width, offset + width, round, true))) return fail("timed parity", err);
        }
    }
    if (!sample_memory(end)) return fail("final memory");
    capture_host_environment_end(env);
    const bool valid = !memory_pressure(start, start) && !memory_pressure(start, loaded) &&
                       !memory_pressure(start, warmed) && !memory_pressure(start, end) &&
                       env.power_source == "ac_power" && env.has_low_power_mode && !env.low_power_mode &&
                       env.thermal_state_start == "nominal" && env.thermal_state_end == "nominal";
    std::ostringstream js;
    js << header_json(header, valid) << "  \"layer\":" << layer
       << ",\"device\":" << json_escape(disp->device_caps().name)
       << ",\"kernel_sha256\":" << json_escape(disp->compiler_settings().kernel_sha256)
       << ",\"host\":" << host_environment_json(env) << ",\"memory\":[";
    for (const auto *s : {&start, &loaded, &warmed, &end}) {
        js << (s == &start ? "" : ",") << "{\"swapins\":" << s->swapins << ",\"swapouts\":" << s->swapouts
           << ",\"pressure\":" << s->pressure << ",\"device_bytes\":" << s->device_bytes
           << ",\"recommended_bytes\":" << s->recommended_bytes << "}";
    }
    js << "],\"verified_inputs_per_path\":" << 12 * block << ",\"rows\":[\n" << rows.str() << "]}\n";
    if (!atomic_write_text(json, js.str())) return fail("report write");
    if (!valid) return fail("swap, pressure, device budget, power or thermal state");
    return 0;
}
