// Bit checks and the native microbenchmark use the same deterministic jobs.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "metal/compute/benchmark_lock.h"
#include "models/qwen4_moe/metal/wide_f11/wide_f11_projection.h"
#include "models/qwen4_moe/metal/wide_f11/wide_f11_replay.h"
#include "routed_fixtures.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

void checked(bool ok, const ComputeError &err) {
    if (!ok) throw std::runtime_error(err.format());
}

constexpr uint32_t both = kOutputBf16 | kOutputF32;
const std::vector<uint32_t> skew{33, 16, 9, 3, 2, 1};

struct Expert {
    Dispatcher &d;
    DeviceBuffer weights, exceptions, work;
    F11KBinding binding;
    std::vector<ProjectionView> jobs;
    std::vector<uint8_t> initial, reference;
    ComputeError err;
    uint32_t count;

    Expert(Dispatcher &dispatcher, bool down, ExceptionBindingMode mode, uint32_t n, uint32_t id = 0,
           bool replayed = false)
        : d(dispatcher), jobs(n), count(n) {
        const int rows = down ? 2048 : 1024, k = down ? 512 : 2048;
        const uint64_t offset = 16, base = 13 + 4 * id;
        std::vector<uint16_t> dense(rows * k);
        // The second expert in the skew mix exercises an empty exception list.
        // A replay gives every expert the 2.6% average of real checkpoints
        // (docs/metal/phase0-m5pro-baseline.md). The control decodes the
        // exceptions once per eight jobs, so a denser list favors wide tiles.
        const bool empty = id == 1 && !replayed;
        const double outliers = empty ? 0.0 : replayed ? 0.026 : 0.19;
        for (size_t i = 0; i < dense.size(); ++i)
            dense[i] = fixtures::routed_weight(fixtures::mix64((uint64_t{id} << 32) + i), outliers);
        // Row 5 adds 2^128 to a sum of -2^127, which only a fused multiply-add
        // keeps finite. The -0 products of row 6 leave a +0 chain at +0. The
        // extreme exponents of row 5 would add exceptions to an empty list.
        std::fill_n(dense.begin() + 5 * k, 2 * k, 0);
        if (!empty) dense[5 * k + 96] = 0xff00, dense[5 * k + 128] = 0x7f00;
        std::fill_n(dense.begin() + 6 * k, k, 0x8000);
        std::vector<uint8_t> packed(f11::expert_block_bytes(rows, k)), list(base, 0xab);
        require(f11::encode_k(dense.data(), rows, k, packed.data(), list, 0) && (list.size() == base) == empty,
                "F11 fixture");
        binding = {offset, rows, k, base, list.size() - base};
        const uint64_t skip = mode == ExceptionBindingMode::kGlobalList ? 0 : base;
        list.resize(list.size() + (id ? f11::kSlack : f11_k_records_overrun_bytes(k)));
        checked(d.alloc_shared(offset + packed.size(), weights, err), err);
        checked(d.alloc_shared(offset + list.size() - skip, exceptions, err), err);
        std::memcpy(static_cast<uint8_t *>(weights.contents()) + offset, packed.data(), packed.size());
        std::memcpy(static_cast<uint8_t *>(exceptions.contents()) + offset, list.data() + skip, list.size() - skip);
        bind(F11KBlockCheck::kFullScan);

        // Independent source and destination permutations, with holes between
        // vectors. Put a non-word-aligned BF16 destination beside the FP32 trace.
        const uint64_t in_stride = 2 * k + 16, out_stride = 6 * rows + 16;
        // Replaying many sparse runs would reset and check 64 columns for
        // each one. Both odd strides permute any power-of-two capacity.
        uint32_t capacity = replayed ? 1 : kWideF11Jobs;
        while (capacity < n) capacity *= 2;
        const uint64_t outputs = 32 + capacity * in_stride;
        initial.assign(outputs + capacity * out_stride, 0xa5);
        checked(d.alloc_shared(initial.size(), work, err), err);
        for (uint32_t i = 0; i < n; ++i) {
            auto &v = jobs[i];
            v.layout = WeightLayout::kF11K;
            v.rows = rows;
            v.k = k;
            v.expert_id = id;
            v.physical_slot = id + 2;
            v.weights = weights.slice(offset, packed.size());
            v.exceptions = exceptions.slice(offset, exceptions.bytes() - offset);
            v.exception_mode = mode;
            v.exception_base = base;
            v.exception_length = binding.exception_length;
            v.input = work.slice(32 + ((37 * i + 5) % capacity) * in_stride, k * 2);
            const auto rank_index = (11 * i + 7) % capacity;
            v.route_rank = rank_index % 8;
            const auto dst = outputs + rank_index * out_stride;
            v.output_bf16 = work.slice(dst + 2, rows * 2);
            v.output_f32 = work.slice(dst + 4 + rows * 2, rows * 4);
            v.output_flags = both;
            auto *x = reinterpret_cast<uint16_t *>(initial.data() + v.input.offset_bytes);
            for (int j = 0; j < k; ++j) x[j] = fixtures::routed_weight(fixtures::mix64(73 + i * k + j), 0.05);
            // Nonnegative inputs in every SIMD group make all products of row 6 -0.
            if (i % 4 == 1) for (int j = 0; j < k; ++j) x[j] &= 0x7fff;
            x[96] = 0x3f80;
            x[128] = 0x4000;
        }
        reference = initial;
        for (const auto &v : jobs) {
            gemv_bf16_ref(dense.data(), rows, k, reinterpret_cast<uint16_t *>(initial.data() + v.input.offset_bytes),
                          reinterpret_cast<float *>(reference.data() + v.output_f32.offset_bytes),
                          reinterpret_cast<uint16_t *>(reference.data() + v.output_bf16.offset_bytes));
            const auto *y = reinterpret_cast<uint16_t *>(reference.data() + v.output_bf16.offset_bytes);
            require(empty || y[5] == 0x7f00, "fused fixture");
        }
    }

    void bind(F11KBlockCheck check = F11KBlockCheck::kRecords) {
        checked(d.bind_f11_k_block(weights, binding, check, err), err);
    }
    KernelBuffer marker(uint32_t piece = 0) { return {&work, work.slice(4 + 4 * piece, 4), true}; }
    ProjectionBuffers buffers() {
        const auto flags = jobs[0].output_flags;
        return {&weights, &exceptions, &work, flags & kOutputBf16 ? &work : nullptr, flags & kOutputF32 ? &work : nullptr};
    }
    void reset() { std::memcpy(work.contents(), initial.data(), initial.size()); }
    void encode(CommandBatch &batch, bool wide) {
        checked(d.encode_wide_f11_group(batch, jobs.data(), count, buffers(), wide, marker(), err), err);
    }
    void encode(CommandBatch &batch, const replay::Plan &plan) {
        uint32_t first = 0;
        for (uint32_t i = 0; i < plan.size; ++i) {
            const auto piece = plan.pieces[i];
            require(piece.jobs && piece.jobs <= count - first, "invalid replay piece");
            checked(d.encode_wide_f11_group(batch, jobs.data() + first, piece.jobs, buffers(), piece.width != 0,
                                             marker(i), err), err);
            first += piece.jobs;
        }
        require(first == count, "missing replay tail");
    }
    uint32_t tile(bool wide) const {
        return !wide || count <= 8 ? 0 : count <= 16 ? 16 : count <= 32 ? 32 : 64;
    }
    void verify(bool wide, const replay::Plan *plan = nullptr) {
        const auto *actual = static_cast<uint8_t *>(work.contents());
        auto expected = initial;
        // Give every wide piece a separate GPU witness. A later tail must
        // not hide an earlier dispatch that ran at the wrong width.
        for (uint32_t i = 0; i < (plan ? plan->size : 1); ++i) {
            const auto selected = plan ? plan->pieces[i].width : tile(wide);
            if (selected) std::memcpy(expected.data() + marker(i).slice.offset_bytes, &selected, 4);
        }
        require(!std::memcmp(expected.data(), actual, 32), "wrong kernel selection");
        for (uint32_t i = 0; i < count; ++i) {
            const auto &v = jobs[i];
            const auto check = [&](BufferSlice s, const char *what) {
                auto off = s.offset_bytes;
                std::memcpy(expected.data() + off, reference.data() + off, s.length_bytes);
                if (std::memcmp(expected.data() + off, actual + off, s.length_bytes))
                    throw std::runtime_error(std::string(what) + " mismatch at job " + std::to_string(i) +
                                             " of " + std::to_string(count) + " rank " + std::to_string(v.route_rank));
            };
            if (v.output_flags & kOutputBf16) check(v.output_bf16, "BF16");
            if (v.output_flags & kOutputF32) check(v.output_f32, "FP32");
        }
        require(!std::memcmp(actual, expected.data(), expected.size()), "input, padding or inactive output changed");
    }
};

// One submission per workload. Allocation, reset and verification stay
// outside the interval. The skew workload uses distinct packed experts.
struct Workload {
    Dispatcher &d;
    std::vector<std::unique_ptr<Expert>> experts;
    explicit Workload(Dispatcher &dispatcher) : d(dispatcher) {}

    GemvTiming run(bool wide, const replay::Plans *plans = nullptr) {
        ComputeError err;
        CommandBatch batch;
        GemvTiming timing;
        uint32_t dispatches = 0;
        for (auto &e : experts) {
            if (!e->count) continue;
            e->reset();
            dispatches += plans ? (*plans)[e->count].dispatches() : (e->tile(wide) ? 1 : (e->count + 7) / 8);
        }
#ifndef STBL_WIDE_F11_SIM
        const auto start = std::chrono::steady_clock::now();
#endif
        checked(d.begin_batch(batch, err), err);
        for (auto &e : experts) {
            if (!e->count) continue;
            if (plans && (*plans)[e->count].pieces[0].width) e->encode(batch, (*plans)[e->count]);
            else e->encode(batch, wide);
        }
#ifndef STBL_WIDE_F11_SIM
        const auto encoded = std::chrono::steady_clock::now();
#endif
        checked(d.commit(batch, err), err);
        checked(d.wait(batch, timing, err), err);
#ifndef STBL_WIDE_F11_SIM
        const auto done = std::chrono::steady_clock::now();
        timing.encode_seconds = std::chrono::duration<double>(encoded - start).count();
        timing.wall_seconds = std::chrono::duration<double>(done - start).count();
#endif
        require(timing.dispatches == dispatches, "wrong dispatch count");
        for (auto &e : experts)
            if (e->count) e->verify(wide, plans ? &(*plans)[e->count] : nullptr);
        return timing;
    }
};

// The Python reader spools one validated prompt. Keep only the largest
// fixture needed at each run index, even for a trace with many layers.
struct ReplayInput {
    using Counts = std::array<uint32_t, kWideF11Jobs>;
    std::ifstream in;
    std::streampos start;
    replay::Costs costs[4];
    Counts capacity{};
    std::array<uint64_t, kWideF11Jobs + 1> frequency{};

    uint64_t read(uint64_t limit) {
        uint64_t n;
        require(bool(in >> n) && n <= limit, "invalid replay workload");
        return n;
    }

    explicit ReplayInput(const char *path) : in(path) {
        for (auto &row : costs) for (auto &v : row) v = read(INT32_MAX);
        start = in.tellg();
        visit([&](const Counts &counts) {
            for (size_t i = 0; i < counts.size() && counts[i]; ++i) {
                capacity[i] = std::max(capacity[i], counts[i]);
                ++frequency[counts[i]];
            }
        });
    }

    template<class F>
    void visit(F submit) {
        in.clear();
        in.seekg(start);
        uint64_t batches = 0, runs = 0, jobs = 0;
        while (const auto count = read(kWideF11Jobs)) {
            Counts counts{};
            const auto size = read(count);
            uint32_t sum = 0;
            for (size_t i = 0; i < size; ++i) {
                counts[i] = read(count);
                require(counts[i] > 0, "empty replay run");
                sum += counts[i];
            }
            require(sum == count, "wrong replay job count");
            ++batches;
            runs += size;
            jobs += count;
            submit(counts);
        }
        require(batches && read(batches) == batches && read(runs) == runs && read(jobs) == jobs &&
                (in >> std::ws).eof(), "wrong replay totals");
    }
};

// Probe on a fresh, uncommitted batch. The native pipeline's thread limit
// may be lower than the device limit. Never retry a partially encoded replay.
bool supports(Expert &expert, uint32_t width) {
    CommandBatch probe;
    ComputeError err;
    checked(expert.d.begin_batch(probe, err), err);
    const uint32_t n = std::min<uint32_t>(width, expert.jobs.size());
    if (expert.d.encode_wide_f11_group(probe, expert.jobs.data(), n, expert.buffers(), true, expert.marker(), err))
        return true;
    if (err.field == "device" || err.field == "kernel_function") return false;
    throw std::runtime_error(err.format());
}

replay::Costs available_costs(Expert &largest, replay::Costs costs, bool loaded) {
    for (uint32_t i = 8, width = 16; i < costs.size(); ++i, width *= 2)
        if (costs[i] && largest.count > width / 2 && (!loaded || !supports(largest, width))) costs[i] = 0;
    return costs;
}

void replay_trace(Dispatcher &d, ReplayInput &trace, bool down, ExceptionBindingMode mode, bool loaded) {
    Workload workload(d);
    Expert *largest = nullptr;
    for (uint32_t n : trace.capacity) {
        if (!n) break;
        auto &e = workload.experts.emplace_back(std::make_unique<Expert>(d, down, mode, n, workload.experts.size(), true));
        for (auto &job : e->jobs) job.output_flags = kOutputBf16;
        if (!largest || e->count > largest->count) largest = e.get();
    }
    const auto &costs = trace.costs[2 * down + (mode == ExceptionBindingMode::kBoundedWindow)];
    const auto available = available_costs(*largest, costs, loaded);
    std::cout << "projection=" << (down ? "down" : "gate_up") << " binding=" << exception_binding_mode_name(mode)
              << " costs_1_to_8_16_32_64=";
    for (size_t i = 0; i < costs.size(); ++i) std::cout << (i ? "," : "") << costs[i];
    double low = 100, high = 0;
    for (const auto &e : workload.experts) {
        const auto elements = static_cast<uint64_t>(e->binding.rows) * e->binding.k;
        const double share = 100.0 * e->binding.exception_length / elements;
        low = std::min(low, share);
        high = std::max(high, share);
    }
    std::cout << " exceptions_pct_min_max=" << low << ',' << high;
    for (uint32_t i = 8, width = 16; i < costs.size(); ++i, width *= 2)
        if (costs[i] != available[i]) std::cout << " unsupported=" << width;
    std::cout << '\n';
    const auto plans = replay::select(available);
    for (size_t n = 1; n < trace.frequency.size(); ++n) {
        if (!trace.frequency[n]) continue;
        const auto &plan = plans[n];
        std::cout << "jobs=" << n << " runs=" << trace.frequency[n] << " plan=";
        for (uint32_t j = 0; j < plan.size; ++j) {
            const auto p = plan.pieces[j];
            std::cout << (j ? "+" : "") << p.jobs << "/" << (p.width ? std::to_string(p.width) : "control");
        }
        std::cout << " cost=" << (plan.cost ? std::to_string(plan.cost) : "unpriced") << '\n';
    }

    const auto pass = [&](bool candidate, bool report) {
        uint64_t dispatches = 0;
#ifndef STBL_WIDE_F11_SIM
        double encode = 0, gpu = 0, wall = 0;
#endif
        trace.visit([&](const ReplayInput::Counts &counts) {
            require(workload.experts.size() == counts.size() || !counts[workload.experts.size()], "extra replay run");
            for (size_t i = 0; i < workload.experts.size(); ++i) {
                auto &e = *workload.experts[i];
                require(counts[i] <= e.jobs.size(), "replay input changed");
                e.count = counts[i];
            }
            const auto t = workload.run(false, candidate ? &plans : nullptr);
            dispatches += t.dispatches;
#ifndef STBL_WIDE_F11_SIM
            require(std::isfinite(t.gpu_seconds) && t.gpu_seconds > 0 && t.wall_seconds > 0, "no device timing");
            encode += t.encode_seconds;
            gpu += t.gpu_seconds;
            wall += t.wall_seconds;
#endif
        });
        if (report) {
            std::cout << "verified=" << (candidate ? 'B' : 'A') << " dispatches=" << dispatches;
#ifndef STBL_WIDE_F11_SIM
            std::cout << " encode_us=" << encode * 1e6 << " gpu_us=" << gpu * 1e6 << " wall_us=" << wall * 1e6;
#endif
            std::cout << std::endl;
        }
    };
#ifdef STBL_WIDE_F11_SIM
    pass(false, true);
    pass(true, true);
#else
    for (bool mode_b : {false, true}) pass(mode_b, false);
    for (bool mode_b : {false, true, true, false}) pass(mode_b, true);
#endif
}

void guards(Expert &e, Expert &rival) {
    auto &d = e.d;
    auto &v = e.jobs;
    auto &err = e.err;
    CommandBatch batch;
    auto reject = [&](const char *field, uint32_t n = 64, bool wide = true, bool missing = false) {
        checked(d.begin_batch(batch, err), err);
        // A failed encode must invalidate even a nonempty submission.
        rival.encode(batch, false);
        const bool accepted = d.encode_wide_f11_group(batch, missing ? nullptr : v.data(), n, e.buffers(),
                                                      wide, e.marker(), err);
        require(!accepted && err.field == field,
                std::string("expected refusal in ") + field + ", got " + err.format());
        require(!d.commit(batch, err) && err.field == "batch", "submitted partial batch");
    };
    for (bool wide : {false, true}) {
        reject("jobs", 0, wide);
        reject("jobs", 65, wide);
        reject("jobs", 1, wide, true);
    }
    const auto good = v.back();
    // Each changed view stays valid on its own. Only the comparison with the
    // first job can refuse it before the shader reads one expert for all.
    using Change = void (*)(ProjectionView &);
    for (Change change : std::vector<Change>{
             [](ProjectionView &c) { ++c.physical_slot; },
             [](ProjectionView &c) { ++c.expert_id; },
             [](ProjectionView &c) { c.route_rank = 8; },
             [](ProjectionView &c) { c.output_flags = kOutputBf16; },
             [](ProjectionView &c) { c.rows -= 4; },
             [](ProjectionView &c) { c.weights.offset_bytes = 0; },
             [](ProjectionView &c) {
                 c.exception_mode = c.exception_mode == ExceptionBindingMode::kGlobalList
                                        ? ExceptionBindingMode::kBoundedWindow : ExceptionBindingMode::kGlobalList;
             },
             [](ProjectionView &c) { ++c.exception_base; },
             [](ProjectionView &c) { --c.exception_length; },
             [](ProjectionView &c) { --c.exceptions.length_bytes; }}) {
        change(v.back());
        reject("jobs");
        v.back() = good;
    }
    for (auto &job : v) job.exceptions.length_bytes -= 4;
    v.back().exceptions.offset_bytes += 4;
    reject("jobs");
    for (auto &job : v) job.exceptions = good.exceptions;
    const auto first = v.front();
    for (Change change : std::vector<Change>{
             [](ProjectionView &c) { c.layout = WeightLayout::kBf16RowMajor; },
             [](ProjectionView &c) { c.rows -= 4; },
             [](ProjectionView &c) { c.expert_id = kQwen4RoutedShape.num_experts; }}) {
        change(v.front());
        reject("shape");
        v.front() = first;
    }
    v.back().input.buffer_id = e.weights.id();
    reject("input");
    v.back() = good;
    v.back().input.offset_bytes = UINT64_MAX - 15;
    reject("input");
    v.back() = good;
    v.back().output_bf16.length_bytes--;
    reject("output_bf16");
    v.back() = good;
    v.back().output_f32 = v.front().output_f32;
    reject("overlap");
    // Control A stays what production encodes. A barrier orders two dispatches
    // that write one rank, so no check of the whole group adds to its time.
    checked(d.begin_batch(batch, err), err);
    checked(d.encode_wide_f11_group(batch, v.data(), 64, e.buffers(), false, e.marker(), err), err);
    require(batch.dispatches() == 8, "control did not run in groups of eight");
    v.back() = good;
    v.back().output_bf16.offset_bytes = v.front().input.offset_bytes;
    reject("overlap");
    v.back() = good;
    auto reject_marker = [&](KernelBuffer marker, const char *field) {
        checked(d.begin_batch(batch, err), err);
        require(!d.encode_wide_f11_group(batch, v.data(), e.count, e.buffers(), true, marker, err) &&
                err.field == field, "invalid marker accepted");
    };
    reject_marker({&e.work, e.work.slice(good.input.offset_bytes, 4), true}, "overlap");
    reject_marker({&e.work, e.work.slice(2, 4), true}, "selected");
    reject_marker({&e.work, e.work.slice(4, 4), false}, "selected");
    reject_marker({&rival.work, e.marker().slice, true}, "selected");
    for (auto &job : v) --job.exceptions.length_bytes;
    reject("exceptions");
    for (auto &job : v) ++job.exceptions.length_bytes;
    for (auto &job : v) --job.exception_length;
    reject("f11_binding");
    for (auto &job : v) ++job.exception_length;
#ifdef STBL_WIDE_F11_SIM
    auto &caps = const_cast<DeviceCapabilities &>(d.device_caps());
    caps.thread_execution_width = 16;
    reject("device");
    caps.thread_execution_width = 32;
    caps.max_threadgroup_memory_bytes = 16383;
    reject("device");
    caps.max_threadgroup_memory_bytes = 32768;
    caps.max_total_threads_per_threadgroup = 255;
    reject("device");
    const replay::Costs prices{1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 1};
    const auto limited = replay::select(available_costs(e, prices, true))[64];
    require(limited.size == 2 && limited.pieces[0].width == 32, "wrong replay width capability");
    require(!replay::select(available_costs(e, prices, false))[64].pieces[0].width, "missing library fallback");
    caps.max_total_threads_per_threadgroup = 1024;
    auto &settings = const_cast<CompilerSettings &>(d.compiler_settings());
    settings.fast_math_enabled = true;
    reject("device");
    settings.fast_math_enabled = false;
#endif
    e.reset();
    // A reader still in flight must hold off each kind of output. A write
    // declared as a read would also lose the barrier before SwiGLU.
    for (auto flag : {kOutputBf16, kOutputF32}) {
        for (auto &job : v) job.output_flags = flag;
        const auto held = flag == kOutputBf16 ? good.output_bf16 : good.output_f32;
        auto job = rival.jobs[0];
        job.input = e.work.slice((held.offset_bytes + 15) & ~15ull, job.k * 2);
        CommandBatch reader;
        checked(d.begin_batch(reader, err), err);
        checked(d.encode_wide_f11_group(reader, &job, 1, {&rival.weights, &rival.exceptions, &e.work, &rival.work, &rival.work},
                                        false, e.marker(), err), err);
        checked(d.commit(reader, err), err);
        checked(d.begin_batch(batch, err), err);
        e.encode(batch, true);
        require(!d.commit(batch, err) && err.field == "in_flight", "output not reserved as a write");
        GemvTiming timing;
        checked(d.wait(reader, timing, err), err);
    }
    for (auto &job : v) job.output_flags = both;
    for (int attempt = 0; attempt < 2; ++attempt) {
        checked(d.begin_batch(batch, err), err);
        e.encode(batch, true);
        e.bind();
        require(!d.commit(batch, err) && err.field == "f11_binding", "stale generation committed");
        require(!std::memcmp(e.work.contents(), e.initial.data(), e.initial.size()), "stale job wrote output");
    }
    checked(d.begin_batch(batch, err), err);
    e.encode(batch, true);
    checked(d.commit(batch, err), err);
    require(!d.bind_f11_k_block(e.weights, e.binding, F11KBlockCheck::kRecords, err) && err.field == "in_flight",
            "rebound a live slot");
    // A four-byte marker isolates each conflict, even for a short input
    // between two unrelated ranks in one allocation.
    auto conflict = [&](const DeviceBuffer &buf, BufferSlice held) {
        CommandBatch other;
        checked(d.begin_batch(other, err), err);
        const KernelBuffer writer{&buf, buf.slice((held.offset_bytes + 3) & ~3ull, 4), true};
        checked(d.encode_wide_f11_group(other, rival.jobs.data(), rival.count, rival.buffers(), true, writer, err), err);
        require(!d.commit(other, err) && err.field == "in_flight", "missing in-flight reservation");
    };
    conflict(e.weights, good.weights);
    conflict(e.exceptions, good.exceptions);
    conflict(e.work, e.marker().slice);
    for (const auto &job : v)
        for (auto s : {job.input, job.output_bf16, job.output_f32}) conflict(e.work, s);
    GemvTiming timing;
    checked(d.wait(batch, timing, err), err);
    e.verify(true);
    e.bind();

    // A caller unwinding past a submitted batch still owns all its buffers.
    // The batch destructor must settle the work before rebinding is possible.
    rival.reset();
    {
        CommandBatch submitted;
        checked(d.begin_batch(submitted, err), err);
        rival.encode(submitted, true);
        checked(d.commit(submitted, err), err);
    }
    rival.verify(true);
    rival.bind(F11KBlockCheck::kFullScan);
}

void parity(Dispatcher &d, bool down, ExceptionBindingMode mode) {
    Workload group(d);
    group.experts.push_back(std::make_unique<Expert>(d, down, mode, 64));
    auto &e = *group.experts[0];
    e.bind();
    Expert rival(d, down, mode, 9, 1);
    guards(e, rival);
    for (uint32_t n : {9, 16, 32, 64, 1, 2, 3, 4, 5, 6, 7, 8, 15, 17, 31, 33, 63}) {
        e.count = n;
        for (auto &v : e.jobs) v.output_flags = n == 15 ? kOutputBf16 : n == 31 ? kOutputF32 : both;
        group.run(false);
        group.run(true);
    }
    CommandBatch batch;
    checked(d.begin_batch(batch, e.err), e.err);
    e.encode(batch, true);
    e.weights = DeviceBuffer{};
    require(!d.commit(batch, e.err) && e.err.field == "f11_binding", "destroyed weights committed");

    Workload mixed(d);
    for (uint32_t n : skew) {
        auto &expert = mixed.experts.emplace_back(std::make_unique<Expert>(d, down, mode, n, mixed.experts.size()));
        for (auto &job : expert->jobs) job.output_flags = kOutputBf16;
    }
    mixed.run(false);
    mixed.run(true);
    std::cout << "PASS " << (down ? "down " : "gate/up ") << exception_binding_mode_name(mode)
              << " widths 1..9,15,16,17,31,32,33,63,64, skew and binding guards\n" << std::flush;
}

#ifdef STBL_WIDE_F11_CALIBRATION_REVISION
long long nanoseconds(double seconds) {
    require(std::isfinite(seconds) && seconds > 0 && seconds <= INT32_MAX * 1e-9, "invalid calibration timing");
    const auto ns = std::llround(seconds * 1e9);
    require(ns > 0 && ns <= INT32_MAX, "calibration timing out of range");
    return ns;
}
#endif

#if defined(STBL_WIDE_F11_CALIBRATION_REVISION) || defined(STBL_WIDE_F11_SIM)
void calibration(Dispatcher &d, const std::string &session) {
#ifdef STBL_WIDE_F11_SIM
    std::cout << "wide-f11-v1\tsimulation\tno-timing\n";
    constexpr int rounds = 1, slots = 2, repeats = 1;
#else
    const auto &s = d.compiler_settings();
    require(!s.fast_math_enabled, "calibration requires safe math");
    std::cout << "wide-f11-v1\tmetal\t" << session << '\t' << STBL_WIDE_F11_CALIBRATION_REVISION
              << '\t' << d.device_caps().name << '\t' << s.language_version << '\t' << s.math_mode
              << '\t' << s.math_floating_point_functions << '\t' << s.kernel_sha256
              << '\t' << d.library_sha256(Dispatcher::kF11ColumnsLibrary) << '\t' << d.library_sha256(kWideF11Library)
              << '\t' << __VERSION__ << std::endl;
    constexpr int rounds = 3, slots = 4, repeats = 8;
#endif
    for (bool down : {false, true}) {
        for (auto mode : {ExceptionBindingMode::kGlobalList, ExceptionBindingMode::kBoundedWindow}) {
            Workload workload(d);
            // Use replay's packed fixture and hold the input and rank permutation fixed across sizes.
            auto &e = *workload.experts.emplace_back(std::make_unique<Expert>(d, down, mode, 64, 0, true));
            for (auto &job : e.jobs) job.output_flags = kOutputBf16;
            for (uint32_t n = 1; n <= kWideF11Jobs; ++n) {
                e.count = n;
#ifndef STBL_WIDE_F11_SIM
                workload.run(false);
                workload.run(n > 8);
#endif
                for (int round = 0; round < rounds; ++round) {
                    for (int slot = 0; slot < slots; ++slot) {
                        // Both arms measure the original dispatch at 1..8. Above eight,
                        // A splits the same jobs that B evaluates with one masked tile.
                        const bool candidate = slot == 1 || slot == 2;
                        for (int rep = 0; rep < repeats; ++rep) {
                            const auto t = workload.run(candidate && n > 8);
                            uint32_t witness;
                            std::memcpy(&witness, static_cast<uint8_t *>(e.work.contents()) + e.marker().slice.offset_bytes, 4);
                            const auto &v = e.jobs.front();
                            std::cout << session << '\t' << (down ? "down" : "gate_up") << '\t'
                                      << exception_binding_mode_name(v.exception_mode) << '\t' << v.rows << '\t' << v.k
                                      << '\t' << v.exception_length << '\t' << n << '\t' << round << '\t' << slot
                                      << '\t' << (candidate ? 'B' : 'A') << '\t' << rep << '\t' << t.dispatches
                                      << '\t' << (witness == 0xa5a5a5a5u ? 0 : witness);
#ifndef STBL_WIDE_F11_SIM
                            std::cout << '\t' << nanoseconds(t.encode_seconds) << '\t' << nanoseconds(t.gpu_seconds)
                                      << '\t' << nanoseconds(t.wall_seconds);
#endif
                            std::cout << '\n';
                        }
                    }
                }
                std::cout.flush();
            }
        }
    }
    std::cout << "complete\t" << session << std::endl;
}
#endif

#ifndef STBL_WIDE_F11_SIM
void benchmark(Dispatcher &d, bool down, const std::vector<uint32_t> &counts) {
    Workload workload(d);
    std::cout << "shape=" << (down ? "down" : "gate/up") << " groups=";
    for (uint32_t n : counts) {
        std::cout << (workload.experts.empty() ? "" : ",") << n;
        auto &e = workload.experts.emplace_back(std::make_unique<Expert>(
            d, down, ExceptionBindingMode::kGlobalList, n, workload.experts.size()));
        for (auto &job : e->jobs) job.output_flags = kOutputBf16;
    }
    std::cout << '\n';
    workload.run(false);
    workload.run(true);
    std::vector<double> samples[2];
    for (int round = 0; round < 3; ++round) {
        double seconds[4];
        for (int i = 0; i < 4; ++i) {
            const bool wide = i == 1 || i == 2;
            const auto t = workload.run(wide);
            require(std::isfinite(t.gpu_seconds) && t.gpu_seconds > 0 && t.wall_seconds > 0, "no device timing");
            seconds[i] = t.wall_seconds;
            samples[wide].push_back(t.wall_seconds * 1e6);
            std::cout << "round=" << round << " mode=" << (wide ? 'B' : 'A') << " dispatches=" << t.dispatches
                      << " encode_us=" << t.encode_seconds * 1e6 << " gpu_us=" << t.gpu_seconds * 1e6
                      << " wall_us=" << t.wall_seconds * 1e6 << " verified_tiles=";
            for (size_t j = 0; j < workload.experts.size(); ++j)
                std::cout << (j ? "," : "") << workload.experts[j]->tile(wide);
            std::cout << '\n';
        }
        std::cout << "gain_ab=" << 1 - seconds[1] / seconds[0] << " gain_ba=" << 1 - seconds[2] / seconds[3] << '\n';
    }
    for (bool wide : {false, true}) {
        auto &times = samples[wide];
        std::sort(times.begin(), times.end());
        std::cout << "mode=" << (wide ? 'B' : 'A') << " median_us=" << (times[2] + times[3]) / 2
                  << " min_us=" << times.front() << " max_us=" << times.back() << '\n';
    }
}
#endif

}  // namespace

int main(int argc, char **argv) try {
    const bool bench = argc == 5 && std::string(argv[4]) == "--bench";
    const bool replaying = argc == 6 && std::string(argv[4]) == "--replay";
#if defined(STBL_WIDE_F11_CALIBRATION_REVISION) || defined(STBL_WIDE_F11_SIM)
    const bool calibrating = argc == 6 && std::string(argv[4]) == "--calibrate";
#else
    constexpr bool calibrating = false;
#endif
    require(argc == 4 || bench || replaying || calibrating,
            "usage: test_wide_f11 kernels.metal grouped.metal wide.metal [--bench | --replay WORKLOAD]");
    std::unique_ptr<ReplayInput> trace;
    if (replaying) trace = std::make_unique<ReplayInput>(argv[5]);
#ifdef STBL_WIDE_F11_SIM
    require(!bench, "benchmark requires native Metal");
    require(!calibrating || std::string(argv[5]) == "simulation", "calibration timing requires native Metal");
#else
    stbl::metal::BenchmarkLock lock;
    using Use = stbl::metal::BenchmarkLock::Use;
    if (!lock.acquire(bench || replaying || calibrating ? Use::Measurement : Use::Checkpoint)) return 75;
#endif
    std::unique_ptr<Dispatcher> d;
    ComputeError err;
    checked(Dispatcher::create(argv[1], "", d, err), err);
    checked(d->load_library(Dispatcher::kF11ColumnsLibrary, argv[2], err), err);
    if (!bench && !replaying && !calibrating) {
        Expert probe(*d, false, ExceptionBindingMode::kGlobalList, 9);
        require(!supports(probe, 16), "replay accepted a missing pipeline");
        CommandBatch batch;
        checked(d->begin_batch(batch, err), err);
        checked(d->encode_wide_f11_group(batch, probe.jobs.data(), 8, probe.buffers(), true, probe.marker(), err), err);
        require(!d->encode_wide_f11_group(batch, probe.jobs.data(), 9, probe.buffers(), true, probe.marker(), err) &&
                err.field == "kernel_function", "silent fallback without wide kernel");
        require(!d->commit(batch, err) && err.field == "batch", "submitted without wide kernel");
    }
    const bool loaded = d->load_library(kWideF11Library, argv[3], err);
    if (!loaded && replaying) std::cout << "wide unavailable: " << err.format() << '\n';
    else checked(loaded, err);
#if defined(STBL_WIDE_F11_CALIBRATION_REVISION) || defined(STBL_WIDE_F11_SIM)
    if (calibrating) {
        calibration(*d, argv[5]);
        return 0;
    }
#endif
#ifndef STBL_WIDE_F11_SIM
    const auto &settings = d->compiler_settings();
    std::cout << "device=" << d->device_caps().name << " math=" << settings.math_mode
              << " kernels=" << settings.kernel_sha256 << " grouped=" << d->library_sha256(Dispatcher::kF11ColumnsLibrary)
              << " wide=" << d->library_sha256(kWideF11Library) << '\n';
    if (bench) {
        for (bool down : {false, true}) {
            for (uint32_t n : {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64}) benchmark(*d, down, {n});
            benchmark(*d, down, skew);
        }
        return 0;
    }
#endif
    if (trace) {
#ifdef STBL_WIDE_F11_SIM
        std::cout << "host simulation, synthetic buffers, no device timing\n";
#else
        std::cout << "native Metal projection replay, synthetic buffers, summed submission times\n";
#endif
        for (bool down : {false, true})
            for (auto mode : {ExceptionBindingMode::kGlobalList, ExceptionBindingMode::kBoundedWindow})
                replay_trace(*d, *trace, down, mode, loaded);
        return 0;
    }
    for (bool down : {false, true})
        for (auto mode : {ExceptionBindingMode::kGlobalList, ExceptionBindingMode::kBoundedWindow})
            parity(*d, down, mode);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL wide F11: " << e.what() << '\n';
    return 1;
}
