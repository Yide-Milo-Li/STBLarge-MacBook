// Identical stage encoders and comparisons on the host and on Metal.
// Only the Metal build can emit timings.
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>

#include "metal/compute/benchmark_lock.h"
#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/reference/dense_ref.h"
#include "models/qwen4_moe/metal/wide_gdn_schedule.h"
#ifdef STBL_GDN_STAGE_SIM
#include "wide_gdn_schedule_sim.h"
#endif

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

#define REQUIRE(call) do { if (!(call)) throw std::runtime_error(std::string(#call) + " " + err.format()); } while (0)
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<uint8_t>;
constexpr uint64_t kSeed = 351, kStart = 2051;
constexpr uint8_t kGuard = 0xa5;
constexpr uint32_t kSequence = 65;

uint8_t *data(DeviceSpan span) { return static_cast<uint8_t *>(span.buffer->contents()) + span.offset_bytes; }

void poison(DeviceSpan span) { std::memset(span.buffer->contents(), kGuard, span.buffer->bytes()); }

void guard(DeviceSpan span, uint64_t used) {
    auto *base = static_cast<uint8_t *>(span.buffer->contents());
    const auto changed = [](uint8_t x) { return x != kGuard; };
    if (std::any_of(base, data(span), changed) ||
        std::any_of(data(span) + used, base + span.buffer->bytes(), changed))
        throw std::runtime_error("write outside active range");
}

void exact(const char *field, const uint8_t *a, const uint8_t *b, size_t bytes) {
    if (std::memcmp(a, b, bytes) == 0) return;
    throw std::runtime_error(std::string(field) + " mismatch at byte " +
                             std::to_string(std::mismatch(a, a + bytes, b).first - a));
}

struct Result {
    Bytes state, combined, normalized;
    Bytes banks, sums[3];
};

void compare(const Result &actual, const Result &expected, bool trace) {
    auto check = [](const char *field, const Bytes &a, const Bytes &b) {
        if (a.size() != b.size() || a.empty()) throw std::runtime_error(std::string(field) + " size mismatch");
        exact(field, a.data(), b.data(), a.size());
    };
    if (trace) {
        for (size_t i = 0; i < 3; ++i) check("FP32 projection", actual.sums[i], expected.sums[i]);
        check("bank", actual.banks, expected.banks);
    }
    check("state", actual.state, expected.state);
    check("combined", actual.combined, expected.combined);
    check("normalized", actual.normalized, expected.normalized);
}

struct Fixture {
    Dispatcher &d;
    const ModelShape &s;
    ComputeError err;
    WideGdnStage v;
    WideGdnCursor cursor;
    GdnStateLayout state;
    GdnLayout g;
    const uint32_t stride, ch, values;
    std::vector<std::unique_ptr<DeviceBuffer>> buffers;
    Bytes initial, input;
    uint64_t seed = kSeed;

    DeviceSpan allocate(uint64_t bytes) {
        auto &b = buffers.emplace_back(std::make_unique<DeviceBuffer>());
        REQUIRE(d.alloc_shared(16 + bytes + 16, *b, err));
        DeviceSpan span{b.get(), 16};
        poison(span);
        return span;
    }

    DeviceSpan words(size_t count, float scale) {
        auto span = allocate(count * 2);
        auto x = make_dense_bf16_vec(count, seed++, scale);
        std::memcpy(data(span), x.data(), count * 2);
        return span;
    }

    Fixture(Dispatcher &d, const ModelShape &s)
        : d(d), s(s), stride(s.streams * s.hidden * 2), ch(reference::gdn_channels(s)),
          values(s.value_heads * s.linear_dim) {
        REQUIRE(gdn_state_layout(s, state, err) && gdn_columns_layout(s, g, err));
        const uint32_t all = s.streams * s.hidden;
        v.entry_norm = words(all, 0.125f);
        v.exit_norm = words(all, 0.125f);
        v.mix = {words(s.lowrank * all, 0.03f), words(all * s.lowrank, 0.05f), words(s.streams * all, 0.025f)};
        v.gdn = {words(ch * s.hidden, 0.0625f), words(values * s.hidden, 0.05f),
                 words(s.value_heads * s.hidden, 0.2f), words(s.value_heads * s.hidden, 0.2f),
                 words(s.hidden * values, 0.04f), words(ch * 4, 0.8f), words(s.value_heads, 1.0f),
                 words(s.value_heads, 2.0f), words(s.linear_dim, 0.5f)};
        // Isolate the extreme inputs to the gates. The recurrent matrix
        // stays finite even when softplus takes the large-x shortcut.
        const uint16_t bias[] = {0x7f7f, 0xff7f, 0x8000, 0, 0x0001, 0x8001};
        std::memcpy(data(v.gdn.dt_bias), bias, sizeof bias);
        std::memset(data(v.gdn.a_log), 0, sizeof bias);
        v.residual = words(kSequence * all, 1.0f);
        const uint16_t edge[] = {0x8000, 0, 0x0001, 0x8001};
        std::memcpy(data(v.residual), edge, sizeof edge);
        input.assign(data(v.residual), data(v.residual) + kSequence * stride);
        v.combined = allocate(kSequence * stride);
        v.normalized = allocate(kSequence * stride);
        v.state = allocate(state.total_bytes);
        auto history = make_dense_bf16_vec(3 * ch, seed++, 0.25f);
        std::memcpy(data(v.state) + state.history, history.data(), 6 * ch);
        auto matrix = make_dense_bf16_vec(values * s.linear_dim, seed++, 0.03125f);
        auto *fp = reinterpret_cast<float *>(data(v.state) + state.recurrent);
        for (size_t i = 0; i < matrix.size(); ++i) fp[i] = bf16_to_f32(matrix[i]);
        initial.assign(data(v.state), data(v.state) + state.total_bytes);
        reset(kSequence);
    }

    void reset(uint32_t n, uint64_t start = kStart) {
        poison(v.combined);
        poison(v.normalized);
        if (start) std::memcpy(data(v.state), initial.data(), state.total_bytes);
        else std::memset(data(v.state), 0, state.total_bytes);
        cursor = {start, start + n};
    }

    void outputs(uint32_t n, Result &r) const {
        r.state.assign(data(v.state), data(v.state) + state.total_bytes);
        r.combined.assign(data(v.combined), data(v.combined) + n * stride);
        r.normalized.assign(data(v.normalized), data(v.normalized) + n * stride);
    }

    // Dispatches check only their own arguments. A write that reaches the
    // last words of any other range must be refused before the first one.
    void overlaps(const WideGdnStage &valid) {
        auto bad = valid;
        const uint64_t all = stride, heads = s.value_heads * 2;
        const struct {
            const char *name;
            DeviceSpan *span;
            uint64_t bytes;
        } ranges[] = {
            {"residual", &bad.residual, all}, {"entry_norm", &bad.entry_norm, all}, {"exit_norm", &bad.exit_norm, all},
            {"down", &bad.mix.down, s.lowrank * all}, {"up", &bad.mix.up, s.lowrank * all},
            {"inject", &bad.mix.inject, s.streams * all},
            {"qkv", &bad.gdn.qkv, ch * s.hidden * 2}, {"z", &bad.gdn.z, values * s.hidden * 2},
            {"a", &bad.gdn.a, heads * s.hidden}, {"b", &bad.gdn.b, heads * s.hidden},
            {"out", &bad.gdn.out, s.hidden * values * 2}, {"conv", &bad.gdn.conv, ch * 8},
            {"a_log", &bad.gdn.a_log, heads}, {"dt_bias", &bad.gdn.dt_bias, heads},
            {"norm", &bad.gdn.norm, s.linear_dim * 2},
            {"state", &bad.state, state.total_bytes}, {"combined", &bad.combined, all},
            {"normalized", &bad.normalized, all}, {"scratch", &bad.scratch, 0},
        };
        constexpr size_t kReadOnly = 15;
        // Room for the largest range followed by the largest writable one.
        const auto arena = allocate(ch * s.hidden * 2 + valid.budget);
        for (size_t j = kReadOnly; j < std::size(ranges); ++j) {
            for (size_t i = 0; i < j; ++i) {
                bad = valid;
                *ranges[i].span = arena;
                *ranges[j].span = {arena.buffer, arena.offset_bytes + ranges[i].bytes - 16};
                WideGdnStageReport r;
                if (run_wide_gdn_stage(d, s, bad, cursor, 1, 16, true, r, err) || err.field != "overlap")
                    throw std::runtime_error(std::string("missed overlap of ") + ranges[i].name + " and " +
                                             ranges[j].name + " " + err.format());
            }
        }
        guard(arena, 0);
    }

    void refusals(const char *wide_path) {
        WideGdnStagePlan p;
        REQUIRE(plan_wide_gdn_stage(s, 32, 32, true, p, err));
        auto test = v;
        test.budget = p.scratch_bytes;
        test.scratch = allocate(test.budget);
        auto reject = [&](WideGdnStage bad, const char *field, uint32_t n = 32, uint32_t tile = 32) {
            WideGdnStageReport r;
            r.layout.banks = 7;
            r.timing.dispatches = 1;
            const auto before = cursor.position;
            REQUIRE(!run_wide_gdn_stage(d, s, bad, cursor, n, tile, true, r, err));
            REQUIRE(err.field == field && !r.layout.banks && !r.timing.dispatches);
            REQUIRE(!cursor.failed && cursor.position == before);
            exact("refused state", data(v.state), initial.data(), initial.size());
            guard(test.scratch, 0);
            guard(v.combined, 0);
            guard(v.normalized, 0);
        };
        // The valid entry dispatches have already been encoded when the
        // first gather discovers the missing auxiliary library.
        reject(test, "library");
        REQUIRE(d.load_library(kWideGdnLibrary, wide_path, err));
#ifdef STBL_GDN_STAGE_SIM
        const auto starts = stage_sim::starts, commits = stage_sim::submissions;
#endif
        reject(test, "positions", 0);
        reject(test, "positions", 17, 16);
        reject(test, "positions", 33);
        reject(test, "positions", 8, 8);
        cursor = {UINT64_MAX - 30, UINT64_MAX};
        reject(test, "position");
        cursor = {10, 9};
        reject(test, "position");
        reset(kSequence);
        auto bad = test;
        --bad.budget;
        reject(bad, "budget");
        bad = test;
        bad.scratch.offset_bytes += 32;
        reject(bad, "scratch");
        bad = test;
        bad.scratch.offset_bytes += 8;
        reject(bad, "scratch");
        bad = test;
        bad.state.offset_bytes += 8;
        reject(bad, "state");
        bad = test;
        bad.gdn.out.offset_bytes = UINT64_MAX - 15;
        reject(bad, "out");
        bad = test;
        bad.mix.inject = {};
        reject(bad, "inject");
        bad = test;
        bad.normalized.offset_bytes += 34 * stride;
        reject(bad, "normalized");
        bad = test;
        bad.combined = v.residual;
        bad.combined.offset_bytes += 31 * stride;
        reject(bad, "overlap");
        bad = test;
        bad.normalized = v.combined;
        reject(bad, "overlap");
        bad = test;
        bad.gdn.norm = test.scratch;
        reject(bad, "overlap");
        bad = test;
        bad.state = test.scratch;
        reject(bad, "overlap");
        overlaps(test);
        ModelShape wrong = s;
        wrong.value_heads = UINT32_MAX;
        REQUIRE(!plan_wide_gdn_stage(wrong, 16, 16, true, p, err) && err.field == "shape" && !p.scratch_bytes);
#ifdef STBL_GDN_STAGE_SIM
        // Metal's dispatcher never reports these settings. The projection has
        // its own check, but only after the stage has encoded every entry.
        auto &lanes = const_cast<DeviceCapabilities &>(d.device_caps()).thread_execution_width;
        auto &fast_math = const_cast<CompilerSettings &>(d.compiler_settings()).fast_math_enabled;
        for (uint32_t tile : {0u, 32u}) {
            lanes = 16;
            reject(test, "device", 32, tile);
            lanes = 32;
            fast_math = true;
            reject(test, "device", 32, tile);
            fast_math = false;
        }
        REQUIRE(stage_sim::starts == starts);
        using stage_sim::Fault;
        stage_sim::fault = Fault::Allocation;
        DeviceBuffer missing;
        REQUIRE(!d.alloc_shared(test.budget, missing, err) && err.field == "allocation");
        bad = test;
        bad.scratch = {&missing, 0};
        reject(bad, "scratch");
        stage_sim::fault = Fault::EncodeExit;
        reject(test, "exit");
        stage_sim::fault = Fault::Commit;
        reject(test, "commit");
        REQUIRE(stage_sim::submissions == commits);
        // Two banks, so a failed group has already folded twice.
        constexpr uint32_t n = 9;
        stage_sim::fault = Fault::None;
        const auto clean = run({n}, 16, false);
        reset(kSequence);
        for (auto fault : {Fault::Wait, Fault::ShortCount}) {
            stage_sim::fault = fault;
            WideGdnStageReport r;
            REQUIRE(!run_wide_gdn_stage(d, s, test, cursor, n, 16, false, r, err));
            REQUIRE(cursor.failed && cursor.position == kStart && !r.timing.dispatches && !r.layout.scratch_bytes);
            REQUIRE(err.field == (fault == Fault::Wait ? "wait" : "dispatches"));
            REQUIRE(std::memcmp(data(v.state), initial.data(), initial.size()));
            const auto count = stage_sim::starts;
            stage_sim::fault = Fault::None;
            REQUIRE(!run_wide_gdn_stage(d, s, test, cursor, n, 16, false, r, err));
            REQUIRE(err.field == "state" && stage_sim::starts == count);
            // Restore the state and position, but resume in the scratch that
            // still holds the failed group's vectors and pending deltas.
            reset(kSequence);
            REQUIRE(run_wide_gdn_stage(d, s, test, cursor, n, 16, false, r, err));
            REQUIRE(!cursor.failed && cursor.position == kStart + n);
            Result resumed;
            outputs(n, resumed);
            compare(resumed, clean, false);
            reset(kSequence);
        }
#endif
    }

    void check_trace(DeviceSpan scratch, const WideGdnStagePlan &p, uint32_t n, uint32_t tile, Result &r) {
        auto *base = data(scratch);
        // This includes pending deltas, all FP32 intermediates, BF16 fields,
        // padding, inactive lanes, entry/exit traces and every committed fold.
        r.banks.assign(base, base + p.banks * p.bank_bytes);
        const uint32_t rows[] = {ch, values, s.hidden};
        const uint64_t offsets[] = {p.body + g.qkv, p.body + g.z, p.out};
        for (size_t j = 0; j < 3; ++j) {
            const auto &l = p.projection[j];
            r.sums[j].assign(base + l.sums, base + l.sums + n * rows[j] * 4);
            for (uint32_t c = 0; c < n; ++c) {
                const auto off = (c / kForwardWidth) * p.bank_bytes + offsets[j] + (c % kForwardWidth) * rows[j] * 2;
                if (!tile)
                    exact("split BF16", base + l.split_bf16 + c * rows[j] * 2, base + off, rows[j] * 2);
                const auto *sums = reinterpret_cast<const float *>(base + l.sums) + c * rows[j];
                const auto *bf16 = reinterpret_cast<const uint16_t *>(base + off);
                for (uint32_t i = 0; i < rows[j]; ++i)
                    REQUIRE(std::isfinite(sums[i]) && f32_to_bf16_rne(sums[i]) == bf16[i]);
            }
        }
        // Reconstruct the ring independently from absolute positions. A
        // shared off-by-one in both the control and candidate must fail too.
        Bytes ring(initial.begin() + state.history, initial.begin() + state.history + 6 * ch);
#ifdef STBL_GDN_STAGE_SIM
        std::vector<float> matrix(values * s.linear_dim), decay(s.value_heads);
        std::vector<uint16_t> out(values);
        std::memcpy(matrix.data(), initial.data() + state.recurrent, matrix.size() * 4);
#endif
        for (uint32_t b = 0; b < p.banks; ++b) {
            const auto *bank = base + b * p.bank_bytes;
            const auto first = b * kForwardWidth, count = std::min(kForwardWidth, n - first);
            for (uint32_t i = 0; i < count; ++i) {
                const auto row = (kStart + first + i) % 3;
                std::memcpy(ring.data() + row * ch * 2, bank + p.body + g.qkv + i * ch * 2, ch * 2);
#ifdef STBL_GDN_STAGE_SIM
                // Replay each step directly on the reference matrix. This
                // path never sees the simulator's pending deltas or fold.
                const auto *body = bank + p.body;
                const auto *q = reinterpret_cast<const float *>(body + g.q) + i * s.key_heads * s.linear_dim;
                const auto *k = reinterpret_cast<const float *>(body + g.k) + i * s.key_heads * s.linear_dim;
                const auto *beta = reinterpret_cast<const uint16_t *>(body + g.beta) + i * s.value_heads;
                const auto *value = reinterpret_cast<const uint16_t *>(body + g.conv) + (i + 1) * ch - values;
                reference::GdnInputs in;
                in.q.assign(q, q + s.key_heads * s.linear_dim);
                in.k.assign(k, k + s.key_heads * s.linear_dim);
                in.beta.assign(beta, beta + s.value_heads);
                in.v.assign(value, value + values);
                for (uint32_t h = 0; h < s.value_heads; ++h)
                    decay[h] = reinterpret_cast<const float *>(body + g.funcs)[(i * s.value_heads + h) * kGdnFunctions + 5];
                reference::gdn_recurrence_from(s, in, decay.data(), matrix.data(), out.data());
                exact("recurrence", body + g.o + i * values * 2, reinterpret_cast<uint8_t *>(out.data()), values * 2);
#endif
            }
            exact("history", bank + p.folded_state + state.history, ring.data(), ring.size());
#ifdef STBL_GDN_STAGE_SIM
            exact("matrix", bank + p.folded_state + state.recurrent, reinterpret_cast<uint8_t *>(matrix.data()),
                  matrix.size() * 4);
#endif
            if (b + 1 == p.banks) exact("last fold", data(v.state), bank + p.folded_state, state.total_bytes);
        }
    }

    Result run(const std::vector<uint32_t> &groups, uint32_t tile, bool trace, int sample = -1) {
        uint32_t total = 0;
        for (auto n : groups) total += n;
        REQUIRE(total <= kSequence && (!trace || groups.size() == 1));
        const uint64_t origin = groups.size() == 1 ? kStart : 0;
        reset(total, origin);
        Result result;
        uint32_t done = 0;
        for (auto n : groups) {
            auto view = v;
            for (auto *span : {&view.residual, &view.combined, &view.normalized}) span->offset_bytes += done * stride;
            WideGdnStagePlan plan;
            DeviceBuffer scratch;
            const auto setup = Clock::now();
            REQUIRE(plan_wide_gdn_stage(s, n, tile, trace, plan, err));
            REQUIRE(d.alloc_shared(16 + plan.scratch_bytes + 16, scratch, err));
            view.scratch = {&scratch, 16};
            view.budget = plan.scratch_bytes;
            const auto allocated = Clock::now();
            // Report the guard fill separately so first-touch costs are visible.
            poison(view.scratch);
            WideGdnStageReport report;
            const auto start = Clock::now();
            REQUIRE(run_wide_gdn_stage(d, s, view, cursor, n, tile, trace, report, err));
            const auto end = Clock::now();
            const auto &t = report.timing;
            const auto &p = report.layout;
            REQUIRE(cursor.position == origin + done + n && !cursor.failed && p.scratch_bytes == view.budget);
            REQUIRE(p.banks == (n + kForwardWidth - 1) / kForwardWidth);
            const auto columns = splits_projection_columns(d, s.hidden) ? n : p.banks;
            const auto extra = tile ? 3 * (2 * p.banks + 1) : 3 * columns + (trace ? 3 * n : 0);
            REQUIRE(t.dispatches == (10 + trace) * p.banks + 5 * columns + extra);
            guard(view.scratch, view.budget);
            guard(v.state, state.total_bytes);
            guard(v.combined, (done + n) * stride);
            guard(v.normalized, (done + n) * stride);
            if (tile) {
                for (const auto &l : p.projection) {
                    uint32_t width;
                    std::memcpy(&width, data(view.scratch) + l.work + l.plan.scratch_bytes - 4, 4);
                    REQUIRE(width == tile && l.plan.dispatches == 2 * p.banks + 1);
                }
            }
            if (trace) check_trace(view.scratch, p, n, tile, result);
            if (sample >= 0) {
                const double setup_s = std::chrono::duration<double>(allocated - setup).count();
                const double elapsed = std::chrono::duration<double>(end - start).count();
                REQUIRE(!trace && t.gpu_seconds > 0 && t.wall_seconds > 0 && elapsed > 0);
                std::cout << "sample index=" << sample << " positions=" << n << " tile=" << tile
                          << " dispatches=" << t.dispatches << " scratch_bytes=" << view.budget
                          << " setup_s=" << setup_s << " encode_s=" << t.encode_seconds
                          << " commit_s=" << t.wall_seconds << " gpu_s=" << t.gpu_seconds
                          << " elapsed_s=" << elapsed << " with_setup_s=" << setup_s + elapsed
                          << " guard_s=" << std::chrono::duration<double>(start - allocated).count()
                          << " total_s=" << std::chrono::duration<double>(end - setup).count() << std::endl;
            }
            done += n;
        }
        REQUIRE(cursor.position == cursor.context);
        exact("retained residual", data(v.residual), input.data(), input.size());
        outputs(total, result);
        return result;
    }

    void exercise(bool bench) {
#ifdef STBL_GDN_STAGE_SIM
        const uint32_t lengths[] = {9, 16, 1, 32};
#else
        const uint32_t lengths[] = {9, 1, 7, 8, 15, 16, 17, 31, 32};
#endif
        for (uint32_t n : lengths) {
            const auto control = run({n}, 0, true);
            compare(run({n}, 0, false), control, false);
            for (uint32_t tile : {16u, 32u}) {
                if (n > tile) continue;
#ifdef STBL_GDN_STAGE_SIM
                if (n > 1 && n <= 16 && tile == 32) continue;
#endif
                compare(run({n}, tile, true), control, true);
                compare(run({n}, tile, false), control, false);
                std::cout << "parity positions=" << n << " tile=" << tile << " start=" << kStart << std::endl;
                if (!bench) continue;
                compare(run({n}, 0, false), control, false);
                for (int i = 0; i < 4; ++i)
                    compare(run({n}, i == 1 || i == 2 ? tile : 0, false, i), control, false);
            }
        }
        // Different group boundaries change which histories are materialized
        // between calls, including one wrap with a one-position tail.
        const auto control = run({32, 32, 1}, 0, false);
        compare(run({32, 32, 1}, 32, false), control, false);
        compare(run({16, 16, 16, 16, 1}, 16, false), control, false);
        compare(run({7, 8, 9, 17, 24}, 32, false), control, false);
        std::cout << "parity repeated positions=65 start=0" << std::endl;
    }
};

}  // namespace

int main(int argc, char **argv) try {
    const bool bench = argc == 10 && std::string(argv[9]) == "--bench";
    if (argc != 9 && !bench)
        throw std::runtime_error("expected KERNELS DENSE QWEN4 COLUMNS QWEN4_COLUMNS GDN_COLUMNS WIDE FIXTURE [--bench]");
#ifdef STBL_GDN_STAGE_SIM
    if (bench) throw std::runtime_error("measurements require native Metal");
    std::cout << "CPU stage simulation" << std::endl;
#else
    stbl::metal::BenchmarkLock lock;
    if (!lock.acquire()) return 1;
#endif
    ComputeError err;
    CkptMeta meta;
    ModelShape s;
    std::string why;
    if (!meta.open(argv[8], why)) throw std::runtime_error(why);
    REQUIRE(model_shape(meta, s, err));
    std::unique_ptr<Dispatcher> d;
    REQUIRE(Dispatcher::create(argv[1], "", d, err));
    REQUIRE(load_decode_libraries(*d, argv[2], argv[3], err));
    REQUIRE(load_column_libraries(*d, argv[4], argv[5], err));
    REQUIRE(d->load_library(kQwen4GdnColumnsLibrary, argv[6], err));
    Fixture fixture(*d, s);
    fixture.refusals(argv[7]);
#ifndef STBL_GDN_STAGE_SIM
    const auto &c = d->compiler_settings();
    std::cout << std::setprecision(12) << "device=" << std::quoted(d->device_caps().name)
              << " compiler=" << std::quoted(__VERSION__) << " language=" << c.language_version
              << " math=" << c.math_mode << " functions=" << c.math_floating_point_functions
              << " fast_math=" << c.fast_math_enabled << " control_sha256=" << c.kernel_sha256
              << " split_columns=" << splits_projection_columns(*d, s.hidden) << " seed=" << kSeed;
    for (const auto *name : {kDenseLibrary, kQwen4Library, kColumnsLibrary, kQwen4ColumnsLibrary,
                             kQwen4GdnColumnsLibrary, kWideGdnLibrary})
        std::cout << " " << name << "_sha256=" << d->library_sha256(name);
    std::cout << std::endl;
#endif
    fixture.exercise(bench);
    std::cout << "PASS wide GDN stage" << std::endl;
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL wide GDN stage: " << e.what() << std::endl;
    return 1;
}
