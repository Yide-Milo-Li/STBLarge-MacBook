// Standalone projection replay. Planning, fixture generation and verification
// happen outside the measured command buffer, including on the control arm.
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>

#include "metal/compute/benchmark_lock.h"
#include "routed_fixtures.h"
#include "wide_f11_workload.h"

// The native make target supplies this. The driver refuses any other build.
#ifndef STBL_WIDE_F11_POOL_REVISION
#define STBL_WIDE_F11_POOL_REVISION "unknown"
#endif

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::models::qwen4_moe::metal::replay;

namespace {

void checked(bool ok, const ComputeError &error) {
    if (!ok) throw std::runtime_error(error.format());
}

struct Weights {
    DeviceBuffer block, exceptions;
    ProjectionView view;
    std::array<std::vector<uint16_t>, kWideF11Jobs> reference;
};

using Mask = std::bitset<kWideF11Jobs>;

// Only keep reference vectors that the schedule uses. Drop the dense
// matrix before constructing the next expert, and before warmup.
void pack(Dispatcher &d, Weights &w, uint32_t slot, uint32_t seed, bool down, ExceptionBindingMode mode,
          const Mask &needed, const std::vector<uint16_t> &inputs) {
    auto &v = w.view;
    v.rows = down ? 2048 : 1024;
    v.k = down ? 512 : 2048;
    v.layout = WeightLayout::kF11K;
    v.physical_slot = slot;
    v.exception_mode = mode;
    v.exception_base = 13 + slot * 4;
    constexpr double rates[] = {0, .005, .015, .026, .05, .10, .19};
    const auto rate = rates[(slot + 3 * down) % std::size(rates)];
    const auto key = fixtures::mix64((uint64_t{seed} << 32) + 2 * slot + down);
    std::vector<uint16_t> dense(v.rows * v.k);
    for (size_t i = 0; i < dense.size(); ++i)
        dense[i] = fixtures::routed_weight(fixtures::mix64(key + i), rate);
    std::vector<uint8_t> list(v.exception_base, 0xab);
    const auto bytes = f11::expert_block_bytes(v.rows, v.k);
    ComputeError err;
    checked(d.alloc_shared(16 + bytes, w.block, err), err);
    check(f11::encode_k(dense.data(), v.rows, v.k, static_cast<uint8_t *>(w.block.contents()) + 16, list, 0),
          "pool encode failed");
    v.exception_length = list.size() - v.exception_base;
    check(bool(v.exception_length) == bool(rate), "wrong exception fixture");
    const auto skip = mode == ExceptionBindingMode::kBoundedWindow ? v.exception_base : 0;
    list.resize(list.size() + f11::kSlack);
    checked(d.alloc_shared(16 + list.size() - skip, w.exceptions, err), err);
    std::memcpy(static_cast<uint8_t *>(w.exceptions.contents()) + 16, list.data() + skip, list.size() - skip);
    v.weights = w.block.slice(16, bytes);
    v.exceptions = w.exceptions.slice(16, list.size() - skip);
    const F11KBinding binding{16, v.rows, v.k, v.exception_base, v.exception_length};
    checked(d.bind_f11_k_block(w.block, binding, F11KBlockCheck::kFullScan, err), err);
    for (uint32_t i = 0; i < needed.size(); ++i) {
        if (!needed[i]) continue;
        w.reference[i].resize(v.rows);
        gemv_bf16_ref(dense.data(), v.rows, v.k, inputs.data() + i * v.k, nullptr, w.reference[i].data());
    }
}

uint32_t run_size(const Job *jobs, uint32_t left) {
    uint32_t n = 1;
    while (n < left && jobs[n].id == jobs[0].id) ++n;
    return n;
}

struct Projection {
    Dispatcher &d;
    const PoolTrace &trace;
    bool down;
    ExceptionBindingMode mode;
    std::vector<Weights> weights;
    std::vector<uint16_t> inputs;
    DeviceBuffer work;
    std::vector<uint8_t> expected;
    std::array<ProjectionView, kWideF11Jobs> views;
    std::array<uint32_t, kWideF11Jobs + 1> frequency{};
    uint64_t ranks;
    static constexpr uint64_t markers = kWideF11Jobs * 4;
    static constexpr uint64_t x = 4096, gate = 2048, mid = 1024, stride = gate + mid + x;

    uint32_t code(const Submission &b, uint32_t i) const {
        // One gate input per position across ranks. Down consumes one
        // synthetic intermediate per job, even at the same position.
        return (b.start + b.layer + (down ? i : trace.jobs[b.first + i].column)) % kWideF11Jobs;
    }

    Projection(Dispatcher &dispatcher, const PoolTrace &t, bool lower, ExceptionBindingMode binding)
        : d(dispatcher), trace(t), down(lower), mode(binding), weights(t.pool), inputs(kWideF11Jobs * (down ? 512 : 2048)) {
        const uint64_t workspace = t.packed ? kWideF11Jobs * (gate + mid) : 0;
        ranks = markers + t.span * x + workspace;
        const auto bytes = ranks + t.span * t.top_k * (t.packed ? x : stride);
        // Charge the largest synthetic list (one byte per weight) before
        // allocating any fixture. One projection and binding live at a time.
        const auto rows = down ? 2048 : 1024, k = down ? 512 : 2048;
        const uint64_t per_slot = f11::expert_block_bytes(rows, k) + rows * k + 32 +
                                  13 + 4 * t.pool + f11::kSlack + kWideF11Jobs * rows * 2;
        check(per_slot * t.pool + bytes * 2 + inputs.size() * 2 <= (1536ull << 20), "pool exceeds buffer budget");
        ComputeError err;
        checked(d.alloc_shared(bytes, work, err), err);
        expected.resize(bytes);
        for (size_t i = 0; i < inputs.size(); ++i)
            inputs[i] = fixtures::routed_weight(fixtures::mix64(73 + i), .05);
        std::vector<Mask> needed(t.pool);
        std::vector<uint32_t> recent, distances(t.pool);
        std::vector<bool> seen(1024 * t.pool);
        uint32_t logical = 0;
        uint32_t longest = 0;
        const Submission *probe = nullptr;
        uint32_t probe_first = 0;
        for (const auto &b : t.batches) {
            for (uint32_t first = 0; first < b.count;) {
                const auto *jobs = &t.jobs[b.first + first];
                const auto n = run_size(jobs, b.count - first);
                const auto slot = t.slot(b.layer, jobs->id);
                const auto key = b.layer * t.pool + jobs->id;
                if (!seen[key]) ++logical;
                seen[key] = true;
                ++frequency[n];
                if (n > longest) longest = n, probe = &b, probe_first = first;
                const auto found = std::find(recent.begin(), recent.end(), slot);
                if (found != recent.end()) {
                    ++distances[found - recent.begin()];
                    recent.erase(found);
                }
                recent.insert(recent.begin(), slot);
                for (uint32_t j = 0; j < n; ++j) needed[slot].set(code(b, first + j));
                first += n;
            }
        }
        std::cout << "projection=" << (down ? "down" : "gate_up") << " binding=" << exception_binding_mode_name(mode)
                  << " workload_crc32c=" << t.workload.crc << " logical_keys=" << logical
                  << " cold_slots=" << recent.size() << " reuse_distance=";
        for (size_t i = 0; i < distances.size(); ++i) std::cout << (i ? "," : "") << distances[i];
        std::cout << " exceptions_by_slot=";
        uint64_t packed_bytes = 0, reference_bytes = 0;
        for (uint32_t i = 0; i < t.pool; ++i) {
            if (i) std::cout << ',';
            if (needed[i].none()) {
                std::cout << '-';
                continue;
            }
            auto &w = weights[i];
            pack(d, w, i, t.seed, down, mode, needed[i], inputs);
            std::cout << w.view.exception_length;
            packed_bytes += w.block.bytes() + w.exceptions.bytes();
            reference_bytes += needed[i].count() * w.view.rows * 2;
        }
        std::cout << " packed_bytes=" << packed_bytes << " work_bytes=" << bytes
                  << " reference_bytes=" << reference_bytes << '\n';
        prepare(*probe);
        probe_offset = probe_first;
        largest = longest;
    }

    uint32_t probe_offset = 0, largest = 0;

    void prepare(const Submission &b) {
        const auto workspace = markers + trace.span * x;
        for (uint32_t i = 0; i < b.count; ++i) {
            const auto &job = trace.jobs[b.first + i];
            auto &v = views[i];
            v = weights[trace.slot(b.layer, job.id)].view;
            v.expert_id = job.id;
            v.route_rank = job.rank;
            const auto index = job.column * trace.top_k + job.rank;
            const auto base = ranks + index * (trace.packed ? x : stride);
            const auto up = trace.packed ? workspace + i * gate : base;
            const auto activation = trace.packed ? workspace + b.count * gate + i * mid : base + gate;
            v.input = work.slice(down ? activation : markers + job.column * x, v.k * 2);
            v.output_bf16 = work.slice(down ? base + (trace.packed ? 0 : gate + mid) : up, v.rows * 2);
        }
    }

    ProjectionBuffers buffers(uint32_t first) {
        const auto &w = weights[views[first].physical_slot];
        return {&w.block, &w.exceptions, &work, &work, nullptr};
    }

    KernelBuffer marker(uint32_t first) { return {&work, work.slice(first * 4, 4), true}; }

    Plans plans(bool loaded) {
        auto costs = trace.prices[2 * down + (mode == ExceptionBindingMode::kBoundedWindow)];
        std::cout << "costs_1_to_8_16_32_64=";
        for (size_t i = 0; i < costs.size(); ++i) std::cout << (i ? "," : "") << costs[i];
        for (uint32_t i = 8, width = 16; i < costs.size(); ++i, width *= 2) {
            if (!costs[i] || largest <= width / 2) continue;
            if (loaded) {
                CommandBatch probe;
                ComputeError err;
                checked(d.begin_batch(probe, err), err);
                if (d.encode_wide_f11_group(probe, &views[probe_offset], std::min(width, largest),
                                             buffers(probe_offset), true, marker(probe_offset), err)) continue;
                if (err.field != "device" && err.field != "kernel_function") throw std::runtime_error(err.format());
            }
            costs[i] = 0;
            std::cout << " unsupported=" << width;
        }
        std::cout << '\n';
        const auto result = replay::select(costs);
        for (uint32_t n = 1; n <= kWideF11Jobs; ++n) {
            if (!frequency[n]) continue;
            std::cout << "jobs=" << n << " runs=" << frequency[n] << " plan=";
            for (uint32_t i = 0; i < result[n].size; ++i) {
                const auto &p = result[n].pieces[i];
                std::cout << (i ? "+" : "") << p.jobs << "/" << (p.width ? std::to_string(p.width) : "control");
            }
            std::cout << '\n';
        }
        return result;
    }

    // Recover the coordinates from the bound byte ranges independently
    // of prepare(). A consistently wrong scatter must fail even on A.
    void verify(const Submission &b, Record &observed) {
        observed.add(b.start, b.rows, b.layer, b.count);
        for (uint32_t i = 0; i < b.count; ++i) {
            const auto &v = views[i];
            const auto &job = trace.jobs[b.first + i];
            const auto slot = trace.slot(b.layer, job.id);
            const auto &w = weights[slot];
            const auto index = job.column * trace.top_k + job.rank;
            const auto input = v.input.offset_bytes, output = v.output_bf16.offset_bytes;
            const auto scratch = markers + trace.span * x;
            if (down) {
                check(input == (trace.packed ? scratch + (2 * b.count + i) * mid : ranks + index * stride + gate) &&
                      output == ranks + index * (trace.packed ? x : stride) + (trace.packed ? 0 : gate + mid),
                      "wrong down rank binding");
            } else {
                check(input == markers + x * job.column &&
                      output == (trace.packed ? scratch + i * gate : ranks + index * stride), "wrong gate binding");
            }
            check(v.route_rank == job.rank && v.expert_id == job.id && v.physical_slot == slot &&
                  v.weights.buffer_id == w.block.id() && v.exceptions.buffer_id == w.exceptions.id() &&
                  v.weights.offset_bytes == w.view.weights.offset_bytes &&
                  v.weights.length_bytes == w.view.weights.length_bytes &&
                  v.exceptions.offset_bytes == w.view.exceptions.offset_bytes &&
                  v.exceptions.length_bytes == w.view.exceptions.length_bytes && v.exception_base == w.view.exception_base &&
                  v.exception_length == w.view.exception_length && v.exception_mode == mode, "wrong pool weight binding");
            const auto &ref = w.reference[code(b, i)];
            check(ref.size() == size_t(v.rows), "missing pool reference");
            std::memcpy(expected.data() + output, ref.data(), ref.size() * 2);
            observed.add(b.start + job.column, v.route_rank, v.expert_id, v.physical_slot);
        }
        auto *actual = static_cast<uint8_t *>(work.contents());
        check(!std::memcmp(actual, expected.data(), markers), "wrong pool kernel selection");
        check(!std::memcmp(actual + markers, expected.data() + markers, expected.size() - markers),
              "pool BF16, input or inactive rank mismatch");
    }

    void pass(const Plans &plans, bool candidate, bool report) {
        Record observed;
        uint32_t dispatches = 0, tiles = 0;
#ifndef STBL_WIDE_F11_SIM
        double encode = 0, gpu = 0, wall = 0;
#endif
        for (const auto &b : trace.batches) {
            prepare(b);
            std::fill(expected.begin(), expected.end(), 0xa5);
            for (uint32_t i = 0; i < b.count; ++i) {
                const auto &v = views[i];
                std::memcpy(expected.data() + v.input.offset_bytes, inputs.data() + code(b, i) * v.k, v.k * 2);
            }
            std::memcpy(work.contents(), expected.data(), expected.size());
            std::array<Piece, kWideF11Jobs> pieces{};
            uint32_t used = 0, expected_dispatches = 0;
            for (uint32_t first = 0; first < b.count;) {
                const auto n = run_size(&trace.jobs[b.first + first], b.count - first);
                const auto &plan = plans[n];
                expected_dispatches += plan.dispatches();
                const auto end = first + n;
                for (uint32_t i = 0; i < plan.size; ++i) {
                    const auto piece = plan.pieces[i];
                    check(piece.jobs && piece.jobs <= end - first, "invalid pool piece");
                    pieces[used++] = piece;
                    if (piece.width) {
                        ++tiles;
                        std::memcpy(expected.data() + 4 * first, &piece.width, 4);
                    }
                    first += piece.jobs;
                }
                check(first == end, "missing pool tail");
            }
            CommandBatch batch;
            ComputeError err;
            GemvTiming timing;
#ifndef STBL_WIDE_F11_SIM
            const auto start = std::chrono::steady_clock::now();
#endif
            checked(d.begin_batch(batch, err), err);
            uint32_t first = 0;
            for (uint32_t j = 0; j < used; ++j) {
                const auto p = pieces[j];
                checked(d.encode_wide_f11_group(batch, &views[first], p.jobs, buffers(first), p.width != 0,
                                                 marker(first), err), err);
                first += p.jobs;
            }
#ifndef STBL_WIDE_F11_SIM
            const auto encoded = std::chrono::steady_clock::now();
#endif
            checked(d.commit(batch, err), err);
            checked(d.wait(batch, timing, err), err);
#ifndef STBL_WIDE_F11_SIM
            const auto done = std::chrono::steady_clock::now();
            check(std::isfinite(timing.gpu_seconds) && timing.gpu_seconds > 0 && start < encoded && encoded < done,
                  "no native device timing");
            encode += std::chrono::duration<double>(encoded - start).count();
            gpu += timing.gpu_seconds;
            wall += std::chrono::duration<double>(done - start).count();
#endif
            check(timing.dispatches == expected_dispatches, "wrong pool dispatch count");
            dispatches += timing.dispatches;
            verify(b, observed);
        }
        check(observed.crc == trace.workload.crc, "pool workload changed");
        if (report) {
            std::cout << "verified=" << (candidate ? 'B' : 'A') << " dispatches=" << dispatches
                      << " verified_tiles=" << tiles << " observed_crc32c=" << observed.crc;
#ifndef STBL_WIDE_F11_SIM
            std::cout << " encode_us=" << encode * 1e6 << " gpu_us=" << gpu * 1e6 << " wall_us=" << wall * 1e6;
#endif
            std::cout << std::endl;
        }
    }
};

}  // namespace

int main(int argc, char **argv) try {
    check(argc == 6 || argc == 7, "expected three shaders, mode, workload and optional routes");
#ifdef STBL_WIDE_F11_SIM
    const bool schedule_only = std::string(argv[4]) == "--schedule-only";
    check(schedule_only || std::string(argv[4]) == "--verify", "pool timing requires native Metal");
    std::cout << (schedule_only ? "host schedule only, no dispatch or timing\n"
                                : "host simulation, synthetic buffers, no device timing\n");
#else
    check(std::string(argv[4]) == "--bench", "use --bench for native Metal");
    stbl::metal::BenchmarkLock lock;
    if (!lock.acquire()) return 75;
#endif
    const PoolTrace trace(argv[5], argc == 7 ? argv[6] : nullptr);
    std::cout << "source=" << trace.source << " pool=" << trace.pool << " seed=" << trace.seed
              << " top_k=" << trace.top_k << " packed=" << trace.packed << " max_span=" << trace.span
              << " submissions=" << trace.batches.size() << " runs=" << trace.runs << " jobs=" << trace.jobs.size()
              << ' ' << trace.provenance << '\n';
    const auto &s = trace.leases;
    if (s.capacity) {
        std::cout << "order=production route_crc32c=" << trace.route_crc << " version=" << trace.version
                  << " layers=" << trace.layers << " experts=" << trace.experts << " prefill_records=" << trace.prefill
                  << " skipped_decode=" << trace.decode << " spans=" << (trace.prefill + trace.span - 1) / trace.span
                  << " capacity=" << s.capacity
                  << " lease_pool=" << s.pool << " pinned_routes=" << s.pinned_routes << " acquire_limit=" << s.limit
                  << " pipeline_requested=" << s.requested << " pipeline=" << s.pipeline << " lease_width=" << s.width
                  << " leases=" << s.leases << " ahead_leases=" << s.ahead << " peak_pinned=" << s.peak_pinned
                  << " peak_union=" << s.peak_union << " lookups=" << s.lookups << " hits=" << s.lookups - s.misses
                  << " misses=" << s.misses << " evictions=" << s.evictions << " victims_crc32c=" << s.victims_crc
                  << " resident_crc32c=" << s.resident_crc << " leases_crc32c=" << s.order.crc
                  << " schedule_crc32c=" << trace.workload.crc << '\n';
    }
#ifdef STBL_WIDE_F11_SIM
    if (schedule_only) {
        check(s.capacity, "schedule only requires production order");
        for (const auto &prices : trace.prices) check(prices == Costs{}, "schedule only takes no prices");
        std::cout << "complete pool schedule\n";
        return 0;
    }
#endif
    std::unique_ptr<Dispatcher> dispatcher;
    ComputeError err;
    checked(Dispatcher::create(argv[1], "", dispatcher, err), err);
    auto &d = *dispatcher;
    checked(d.load_library(Dispatcher::kF11ColumnsLibrary, argv[2], err), err);
    const bool loaded = d.load_library(kWideF11Library, argv[3], err);
    if (!loaded) std::cout << "wide unavailable: " << err.format() << '\n';
#ifndef STBL_WIDE_F11_SIM
    const auto &settings = d.compiler_settings();
    check(!settings.fast_math_enabled, "pool requires safe math");
    std::cout << "native Metal projection replay, synthetic buffers, summed submission times\n"
              << "device=" << d.device_caps().name << " math=" << settings.math_mode
              << " kernels=" << settings.kernel_sha256 << " grouped=" << d.library_sha256(Dispatcher::kF11ColumnsLibrary)
              << " wide=" << d.library_sha256(kWideF11Library) << " revision=" << STBL_WIDE_F11_POOL_REVISION << '\n';
#endif
    const auto control = replay::select({});
    for (bool down : {false, true}) {
        for (auto mode : {ExceptionBindingMode::kGlobalList, ExceptionBindingMode::kBoundedWindow}) {
            Projection p(d, trace, down, mode);
            const auto candidate = p.plans(loaded);
#ifdef STBL_WIDE_F11_SIM
            p.pass(control, false, true);
            p.pass(candidate, true, true);
#else
            p.pass(control, false, false);
            p.pass(candidate, true, false);
            for (bool b : {false, true, true, false}) p.pass(b ? candidate : control, b, true);
#endif
        }
    }
    std::cout << "complete pool replay\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL wide F11 pool: " << e.what() << '\n';
    return 1;
}
