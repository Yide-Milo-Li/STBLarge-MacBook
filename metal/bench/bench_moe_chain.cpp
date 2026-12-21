// Four dependent MoE blocks, one input per run. No attention or token sampling.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "metal/compute/benchmark_lock.h"
#include "host_env.h"
#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/moe_chain_weights.h"
#include "report.h"
#include "selection_eval.h"

namespace {
using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::metal::compute::selection;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;
using Clock = std::chrono::steady_clock;
constexpr unsigned depth = 4, warmup = 16, hidden = 2048, experts = 256;
constexpr auto checked = ChainRouting::kCheckedDevice;

struct Path {
    const char *name;
    bool raw;
    ChainOptions options;
};
constexpr Path paths[] = {
    {"bf16", true, {}},
    {"gd", false, {}},
    {"host", false, {ChainRouting::kHostProjection}},
    {"bf16_chain", true, {checked, depth, true}},
    {"layer_wait", false, {checked, 1, true}},
    {"uncached_chain", false, {checked, depth, false}},
    {"pairs", false, {checked, 2, true}},
    {"chain", false, {checked, depth, true}},
};
constexpr size_t count = sizeof(paths) / sizeof(paths[0]);

struct Reference {
    uint16_t logits[experts], moe[hidden], output[hidden];
    RouteSelection routes;

    bool matches(const MoeChain &c, unsigned i) const {
        return !memcmp(logits, c.logits(i), sizeof(logits)) && !memcmp(moe, c.moe(i), sizeof(moe)) &&
               !memcmp(output, c.output(i), sizeof(output)) &&
               !memcmp(routes.expert_ids, c.routes(i)->expert_ids, sizeof(routes.expert_ids)) &&
               !memcmp(routes.weights, c.routes(i)->weights, sizeof(routes.weights));
    }
};

struct Row {
    std::vector<double> wall, gpu;
    uint64_t hits = 0, submissions = 0, dispatches = 0, replay = 0;
    void record(double us, const ChainTiming &t) {
        wall.push_back(us);
        gpu.push_back(t.gpu_seconds * 1e6);
        hits += t.table_hits;
        submissions += t.submissions;
        dispatches += t.dispatches;
        replay += t.replayed_layers;
    }

    void write(std::ostream &js, const char *name) const {
        js << "{\"name\":" << json_escape(name) << ",\"hits\":" << hits << ",\"submissions\":" << submissions
           << ",\"dispatches\":" << dispatches << ",\"replayed_layers\":" << replay;
        const auto emit = [&](const std::string &key, const std::vector<double> &v) {
            js << ",\"" << key << "_p50_us\":" << compute_quantile(v, .50)
               << ",\"" << key << "_p95_us\":" << compute_quantile(v, .95) << ",\"" << key << "_us\":[";
            for (size_t i = 0; i < v.size(); ++i) js << (i ? "," : "") << v[i];
            js << "]";
        };
        emit("wall", wall);
        emit("gpu", gpu);
        js << "}";
    }
};

int fail(const std::string &message) {
    fprintf(stderr, "bench_moe_chain failed: %s\n", message.c_str());
    return 1;
}
}  // namespace

int main(int argc, char **argv) {
    stbl::metal::BenchmarkLock benchmark_lock;
    if (!benchmark_lock.acquire()) return 75;
    std::string ckpt, f11, res, kernels = "throughput.metal", json, first = "0", samples = "256", order = "forward";
    const auto args = StrictArgParser::parse(argc, argv, {
        {"--ckpt", &ckpt}, {"--f11", &f11}, {"--f11res", &res}, {"--kernels", &kernels},
        {"--first", &first}, {"--samples", &samples}, {"--order", &order}, {"--json", &json}});
    uint64_t start = 0, n = 0;
    if (!args.ok || ckpt.empty() || json.empty() || !parse_u64_strict(first, start) || start > 40 - depth ||
        !parse_u64_strict(samples, n) || n < count || n > 4096 || n % count ||
        (order != "forward" && order != "reverse")) return fail("invalid argument " + args.error_message);
    if (f11.empty()) f11 = ckpt + ".f11";
    if (res.empty()) res = ckpt + ".f11res";
    RunHeader header;
    header.kind = "resident_moe_chain";
    header.run_id = make_fresh_run_id();
    header.started_utc = utc_now_iso();
    header.repo_revision = STBL_REPO_REVISION;
    header.seed = 0x62a00000ull + start * 65536;
    Error we;
    ComputeError err;
    std::unique_ptr<WeightStore> store;
    std::unique_ptr<Dispatcher> dispatcher;
    if (!WeightStore::open(ckpt, {f11, res}, qwen4_moe_production_spec(), store, we)) return fail(we.format());
    header.checkpoint = store->catalog().revision;
    if (!Dispatcher::create(kernels, "", dispatcher, err)) return fail(err.format());
    if (!dispatcher->has_resident_kernels()) return fail("resident pipelines unavailable");
    MemorySample init;
    if (!sample_memory(init) || init.pressure != 1 || init.device_bytes > init.recommended_bytes ||
        init.recommended_bytes - init.device_bytes < depth * 3000000000ull)
        return fail("insufficient recommended working set for both controls");
    std::unique_ptr<ResidentMoeLayer> owners[depth];
    std::vector<MoeChainLayer> raw, packed;
    uint64_t raw_bytes = 0, packed_bytes = 0;
    const auto load_start = Clock::now();
    // Parallelize setup only. Each thread owns a slab and the store
    // reads through bounded pread calls. Join before any GPU submission.
    std::vector<std::thread> readers;
    ComputeError errors[depth];
    try {
        for (unsigned i = 0; i < depth; ++i) {
            readers.emplace_back([&, i] {
                try {
                    ResidentMoeLayer::load(*dispatcher, *store, start + i, true, owners[i], errors[i]);
                } catch (const std::exception &e) {
                    errors[i] = {"load", e.what()};
                }
            });
        }
    } catch (const std::exception &e) {
        for (auto &reader : readers) reader.join();
        return fail(e.what());
    }
    for (auto &reader : readers) reader.join();
    MemorySample loaded;
    if (!sample_memory(loaded) || loaded.pressure != 1) return fail("memory pressure during load");
    for (unsigned i = 0; i < depth; ++i) {
        if (!owners[i]) return fail(errors[i].format());
        raw.push_back(owners[i]->control());
        packed.push_back(owners[i]->packed());
        raw_bytes += owners[i]->control_bytes();
        packed_bytes += owners[i]->packed_bytes();
        fprintf(stderr, "Layer %llu loaded and validated\n", (unsigned long long)start + i);
    }
    const double load_s = std::chrono::duration<double>(Clock::now() - load_start).count();
    std::unique_ptr<MoeChain> oracle, candidates[count];
    if (!MoeChain::create(*dispatcher, raw, oracle, err)) return fail(err.format());
    for (unsigned j = 0; j < count; ++j) {
        if (!MoeChain::create(*dispatcher, paths[j].raw ? raw : packed, candidates[j], err)) return fail(err.format());
    }

    // Build an independent BF16 trace before rotating the timed order. Check
    // every bridge against a host addition as well as cross-path equality.
    const size_t total = n + warmup;
    std::vector<std::array<Reference, depth>> refs(total);
    std::vector<std::vector<uint16_t>> inputs(total);
    std::set<std::array<uint32_t, 8>> routes[depth];
    uint64_t selected_bytes = 0;
    for (size_t r = 0; r < total; ++r) {
        inputs[r] = make_dense_bf16_vec(hidden, header.seed + r);
        ChainTiming t;
        if (!oracle->run(inputs[r].data(), hidden, {}, t, err)) return fail(err.format());
        for (unsigned i = 0; i < depth; ++i) {
            auto &ref = refs[r][i];
            memcpy(ref.logits, oracle->logits(i), sizeof(ref.logits));
            memcpy(ref.moe, oracle->moe(i), sizeof(ref.moe));
            memcpy(ref.output, oracle->output(i), sizeof(ref.output));
            ref.routes = *oracle->routes(i);
            const auto *x = i ? refs[r][i - 1].output : inputs[r].data();
            for (unsigned h = 0; h < hidden; ++h) {
                if (!bf16_is_finite(ref.output[h]) ||
                    ref.output[h] != f32_to_bf16_rne(bf16_to_f32(x[h]) + bf16_to_f32(ref.moe[h])))
                    return fail("invalid BF16 bridge at layer " + std::to_string(i));
            }
            if (r >= warmup) {
                std::array<uint32_t, 8> ids{};
                memcpy(ids.data(), ref.routes.expert_ids, sizeof(ids));
                routes[i].insert(ids);
                const auto &layer = packed[i];
                for (const auto &p : {layer.router.weights, layer.shared.gate_up, layer.shared.down, layer.shared.gate_row})
                    selected_bytes += p.weights_slice.length_bytes;
                for (auto e : ids) {
                    for (const auto &p : {layer.slots[e].gate_up, layer.slots[e].down})
                        selected_bytes += p.weights_slice.length_bytes + p.exception_length;
                }
            }
        }
    }
    for (const auto &set : routes) if (set.size() < 2) return fail("fixed routes");
    Row rows[count];
    HostEnvironment env;
    MemorySample before, after;
    // Keep the first complete swap-free attempt. Never filter on latency
    // or drop individual timings. Rewarm on identical inputs before retrying.
    std::vector<std::pair<uint64_t, uint64_t>> excluded;
    for (;;) {
        for (auto &row : rows) row = {};
        for (size_t r = 0; r < total; ++r) {
            if (r % 32 == 0) {
                MemorySample sample;
                if (!sample_memory(sample) || sample.pressure != 1) return fail("memory pressure during run");
            }
            if (r == warmup) {
                env = capture_host_environment_start();
                if (!sample_memory(before)) return fail("initial memory sample");
            }
            // Rotate the first path every input and reverse the entire schedule
            // in the second process. Each path runs to completion before the next.
            for (size_t offset = 0; offset < count; ++offset) {
                const size_t pos = (r + offset) % count;
                const size_t j = order == "forward" ? pos : count - 1 - pos;
                auto &c = *candidates[j];
                ChainTiming timing;
                const auto begin = Clock::now();
                if (!c.run(inputs[r].data(), hidden, paths[j].options, timing, err))
                    return fail(std::string(paths[j].name) + " " + err.format());
                const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
                for (unsigned i = 0; i < depth; ++i) {
                    if (!refs[r][i].matches(c, i))
                        return fail(std::string(paths[j].name) + " mismatch at input " + std::to_string(r) +
                                    " layer " + std::to_string(start + i));
                }
                if (r >= warmup) rows[j].record(us, timing);
            }
        }
        if (!sample_memory(after)) return fail("final memory sample");
        capture_host_environment_end(env);
        if (before.swapins == after.swapins && before.swapouts == after.swapouts) break;
        excluded.emplace_back(after.swapins - before.swapins, after.swapouts - before.swapouts);
        fprintf(stderr, "Excluded entire round for swap activity (%llu in, %llu out)\n",
                (unsigned long long)excluded.back().first, (unsigned long long)excluded.back().second);
        if (excluded.size() == 12) return fail("no swap-free round");
    }
    ChainTiming t;
    if (oracle->run(nullptr, hidden, {}, t, err) || oracle->output(0) || oracle->routes(0) ||
        oracle->run(inputs[0].data(), hidden, {checked, 0, true}, t, err) ||
        oracle->run(inputs[0].data(), hidden - 1, {}, t, err)) return fail("invalid input accepted or stale output");
    packed.back().slots.back().expert_id = 0;
    if (MoeChain::create(*dispatcher, packed, oracle, err) || oracle) return fail("invalid slot map accepted");

    std::ostringstream js;
    js << std::setprecision(17) << header_json(header, true)
       << "  \"device\":" << json_escape(dispatcher->device_caps().name)
       << ",\"kernel_sha256\":" << json_escape(dispatcher->compiler_settings().kernel_sha256)
       << ",\"first\":" << start << ",\"layers\":" << depth << ",\"batch\":1,\"samples\":" << n
       << ",\"warmup\":" << warmup << ",\"order\":" << json_escape(order)
       << ",\"load_s\":" << load_s << ",\"packed_bytes\":" << packed_bytes << ",\"bf16_bytes\":" << raw_bytes
       << ",\"selected_bytes\":" << selected_bytes << ",\"verified_layer_outputs\":" << n * depth * count
       << ",\"route_counts\":[";
    for (unsigned i = 0; i < depth; ++i) js << (i ? "," : "") << routes[i].size();
    js << "],\n  \"excluded_swap_rounds\":[";
    for (size_t j = 0; j < excluded.size(); ++j)
        js << (j ? "," : "") << "[" << excluded[j].first << "," << excluded[j].second << "]";
    js << "],\n  \"host\":" << host_environment_json(env) << ",\"memory\":{\"pressure_start\":" << before.pressure
       << ",\"pressure_end\":" << after.pressure << ",\"swapins_delta\":" << after.swapins - before.swapins
       << ",\"swapouts_delta\":" << after.swapouts - before.swapouts
       << ",\"before_timing_swapins_delta\":" << before.swapins - init.swapins
       << ",\"before_timing_swapouts_delta\":" << before.swapouts - init.swapouts
       << ",\"device_bytes\":" << after.device_bytes << ",\"recommended_bytes\":" << after.recommended_bytes
       << "},\n  \"rows\":[\n";
    for (size_t j = 0; j < count; ++j) {
        if (j) js << ",\n";
        rows[j].write(js, paths[j].name);
        printf("%-16s wall %.2f GPU %.2f us  replay %llu\n", paths[j].name,
               compute_quantile(rows[j].wall, .5), compute_quantile(rows[j].gpu, .5),
               static_cast<unsigned long long>(rows[j].replay));
    }
    js << "]\n}\n";
    return atomic_write_text(json, js.str()) ? 0 : fail("report write");
}
