#include "models/qwen4_moe/metal/wide_gdn_schedule.h"

#include <chrono>
#include <cstring>
#include <iterator>

#include "metal/compute/validate.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

static_assert(kForwardWidth == 8 && kWideGdnPositions == 32);
using Clock = std::chrono::steady_clock;

DeviceSpan at(DeviceSpan span, uint64_t bytes) { return {span.buffer, span.offset_bytes + bytes}; }

bool refuse(ComputeError &err, const char *field, const char *why) {
    err = {field, why};
    return false;
}

struct Dimensions {
    uint32_t stream_words, values, channels;
    explicit Dimensions(const ModelShape &s)
        : stream_words(s.streams * s.hidden), values(s.value_heads * s.linear_dim),
          channels(2 * s.key_heads * s.linear_dim + values) {}
};

// A later exit or fold can still need an earlier dispatch's input. Check
// all external ranges together before passing any of them to an encoder.
bool check_ranges(const ModelShape &s, const WideGdnStage &v, uint32_t n, uint64_t state_bytes,
                  uint64_t scratch_bytes, ComputeError &err) {
    if (scratch_bytes > v.budget) return refuse(err, "budget", "insufficient wide GDN scratch budget");
    const Dimensions a(s);
    const uint64_t stream_bytes = a.stream_words * 2;
    const auto &w = v.gdn;
    struct Range {
        const char *name;
        DeviceSpan span;
        uint64_t bytes;
        bool write = false;
    };
    const Range ranges[] = {
        {"residual", v.residual, n * stream_bytes},
        {"entry_norm", v.entry_norm, stream_bytes}, {"exit_norm", v.exit_norm, stream_bytes},
        {"down", v.mix.down, s.lowrank * stream_bytes}, {"up", v.mix.up, s.lowrank * stream_bytes},
        {"inject", v.mix.inject, s.streams * stream_bytes},
        {"qkv", w.qkv, a.channels * s.hidden * 2}, {"z", w.z, a.values * s.hidden * 2},
        {"a", w.a, s.value_heads * s.hidden * 2}, {"b", w.b, s.value_heads * s.hidden * 2},
        {"out", w.out, s.hidden * a.values * 2}, {"conv", w.conv, a.channels * 8},
        {"a_log", w.a_log, s.value_heads * 2}, {"dt_bias", w.dt_bias, s.value_heads * 2},
        {"norm", w.norm, s.linear_dim * 2},
        {"state", v.state, state_bytes, true}, {"combined", v.combined, n * stream_bytes, true},
        {"normalized", v.normalized, n * stream_bytes, true}, {"scratch", v.scratch, scratch_bytes, true},
    };
    BufferSlice slices[std::size(ranges)];
    for (size_t i = 0; i < std::size(ranges); ++i) {
        const auto &r = ranges[i];
        slices[i] = kernel_arg(r.span, r.bytes, r.write).slice;
        if (!validate_buffer_slice(slices[i], r.bytes, 16, r.name, err)) return false;
        for (size_t j = 0; j < i; ++j)
            if ((r.write || ranges[j].write) && slices_overlap(slices[i], slices[j]))
                return refuse(err, "overlap", "wide GDN writable range overlaps another live range");
    }
    return true;
}

bool encode_group(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const WideGdnStage &v,
                  uint64_t position, uint32_t n, uint32_t tile, bool trace, const WideGdnStagePlan &p,
                  uint64_t state_bytes, ComputeError &err) {
    GdnLayout g;
    if (!gdn_columns_layout(s, g, err)) return false;
    const Dimensions a(s);
    const auto first = [](uint32_t b) { return b * kForwardWidth; };
    const auto count = [&](uint32_t b) { return std::min(kForwardWidth, n - first(b)); };
    const auto bank = [&](uint32_t b, uint64_t offset) {
        // The untraced control consumes a bank completely before reuse.
        return at(v.scratch, (tile || trace ? b * p.bank_bytes : 0) + offset);
    };
    const auto streams = [&](DeviceSpan base, uint32_t b) { return at(base, first(b) * a.stream_words * 2); };
    const auto entry = [&](uint32_t b) {
        HcNormView norm{HcSumOrder::kColumns, streams(v.residual, b), v.entry_norm, bank(b, p.norm), bank(b, p.norm_trace)};
        HcMixView mix{v.mix, norm.n, bank(b, p.mix), bank(b, p.x), bank(b, p.inj)};
        return encode_hc_norm_columns(d, batch, s, norm, count(b), err) &&
               encode_hc_mix_columns(d, batch, s, mix, count(b), err);
    };
    const auto body = [&](uint32_t b) {
        GdnView view{v.gdn, bank(b, p.x), v.state, bank(b, p.body), bank(b, p.out), position + first(b)};
        const auto encode = tile ? detail::encode_projected_gdn_columns : encode_gdn_columns;
        if (!encode(d, batch, s, view, count(b), err) || !encode_gdn_fold(d, batch, s, view, count(b), err))
            return false;
        if (!trace) return true;
        // The copy reads the committed ranges before the next fold writes
        // them. Copy FP32 words as two halves without changing their bits.
        const KernelBuffer args[] = {kernel_arg(v.state, state_bytes, false),
                                     kernel_arg(bank(b, p.folded_state), state_bytes, true)};
        return d.encode_kernel(batch, kWideGdnLibrary, "qw_wide_gdn_copy", args, 2, nullptr, 0,
                               {static_cast<uint32_t>(state_bytes / 256), 128}, err);
    };
    const auto exit = [&](uint32_t b) {
        HcCombineView combine{streams(v.residual, b), bank(b, p.out), bank(b, p.inj), streams(v.combined, b)};
        HcCombineNormView norm{combine, v.exit_norm, streams(v.normalized, b), bank(b, p.exit_trace)};
        return encode_hc_combine_norm_columns(d, batch, s, norm, count(b), err);
    };
    const auto project = [&](size_t index, DeviceSpan weights, uint32_t rows, uint32_t k,
                             uint64_t input, uint64_t output) {
        const auto &l = p.projection[index];
        WideGdnView w;
        w.rows = rows;
        w.k = k;
        w.weights = weights;
        if (tile) w.scratch = at(v.scratch, l.work);
        if (trace) w.trace = at(v.scratch, l.sums);
        for (uint32_t b = 0; b < p.banks; ++b) {
            w.input[b] = bank(b, input);
            w.output[b] = tile ? bank(b, output) : at(v.scratch, l.split_bf16 + first(b) * rows * 2);
        }
        WideGdnPlan actual;
        if (!encode_wide_gdn(d, batch, w, n, tile, actual, err)) return false;
        if (actual.dispatches != l.plan.dispatches || actual.scratch_bytes != l.plan.scratch_bytes ||
            std::strcmp(actual.function, l.plan.function))
            return refuse(err, "projection", "unexpected wide GDN projection plan");
        return true;
    };

    if (!tile) {
        for (uint32_t b = 0; b < p.banks; ++b)
            if (!entry(b) || !body(b) || !exit(b)) return false;
        if (!trace) return true;
        // Capture independent split GEMV sums without replacing any control
        // output. The device may have used the shared column kernel.
    } else {
        for (uint32_t b = 0; b < p.banks; ++b)
            if (!entry(b)) return false;
    }
    if (!project(0, v.gdn.qkv, a.channels, s.hidden, p.x, p.body + g.qkv) ||
        !project(1, v.gdn.z, a.values, s.hidden, p.x, p.body + g.z)) return false;
    // Every body sees its predecessor's committed history and matrix. Its
    // gated result remains live in that bank until the final gather.
    if (tile) {
        for (uint32_t b = 0; b < p.banks; ++b)
            if (!body(b)) return false;
    }
    if (!project(2, v.gdn.out, s.hidden, a.values, p.body + g.gated, p.out)) return false;
    if (tile) {
        for (uint32_t b = 0; b < p.banks; ++b)
            if (!exit(b)) return false;
    }
    return true;
}

}  // namespace

bool plan_wide_gdn_stage(const ModelShape &s, uint32_t n, uint32_t tile, bool trace,
                         WideGdnStagePlan &plan, ComputeError &err) {
    plan = {};
    if (s.hidden != 2048 || s.key_heads != 16 || s.value_heads != 32 || s.linear_dim != 128 ||
        s.streams != 4 || s.lowrank != 256)
        return refuse(err, "shape", "expected Qwen4 BF16 GDN and residual dimensions");
    if ((tile != 0 && tile != 16 && tile != 32) || !n || n > (tile ? tile : kWideGdnPositions))
        return refuse(err, "positions", "expected an active prefix of a control, 16 or 32 position group");

    GdnLayout g;
    GdnStateLayout state;
    HcMixLayout mix;
    if (!gdn_columns_layout(s, g, err) || !gdn_state_layout(s, state, err) ||
        !hc_mix_columns_layout(s, kForwardWidth, mix, err)) return false;
    const Dimensions a(s);
    WideGdnStagePlan p;
    p.banks = (n + kForwardWidth - 1) / kForwardWidth;
    // All dimensions are pinned above. Only a group's active banks need
    // storage. Within a short bank the column encoder still uses full strides.
    auto take = [&](uint64_t bytes) {
        const uint64_t start = p.scratch_bytes;
        p.scratch_bytes += (bytes + 15) & ~uint64_t{15};
        return start;
    };
    p.norm = take(kForwardWidth * a.stream_words * 2);
    p.norm_trace = take(kForwardWidth * kHcTraceBytes);
    p.mix = take(mix.total_bytes);
    p.x = take(kForwardWidth * s.hidden * 2);
    p.inj = take(kForwardWidth * s.streams * 2);
    p.body = take(g.total_bytes);
    p.out = take(kForwardWidth * s.hidden * 2);
    p.exit_trace = take(kForwardWidth * kHcTraceBytes);
    if (trace) p.folded_state = take(state.total_bytes);
    p.bank_bytes = p.scratch_bytes;
    if (tile || trace) p.scratch_bytes *= p.banks;
    const uint32_t rows[] = {a.channels, a.values, s.hidden}, k[] = {s.hidden, s.hidden, a.values};
    for (size_t i = 0; i < p.projection.size(); ++i) {
        auto &l = p.projection[i];
        if (!plan_wide_gdn(rows[i], k[i], n, tile, l.plan, err)) return false;
        // Keep all three device-written width words available for readback.
        if (tile) l.work = take(l.plan.scratch_bytes);
        if (trace) {
            l.sums = take(n * rows[i] * 4);
            if (!tile) l.split_bf16 = take(n * rows[i] * 2);
        }
    }
    plan = p;
    return true;
}

bool run_wide_gdn_stage(const Dispatcher &d, const ModelShape &s, const WideGdnStage &v, WideGdnCursor &cursor,
                        uint32_t n, uint32_t tile, bool trace, WideGdnStageReport &report, ComputeError &err) {
    report = {};
    const auto start = Clock::now();
    if (cursor.failed) return refuse(err, "state", "restore wide GDN state after a failed submission");
    if (cursor.position > cursor.context || n > cursor.context - cursor.position)
        return refuse(err, "position", "wide GDN group exceeds context");
    WideGdnStagePlan p;
    GdnStateLayout state;
    if (!plan_wide_gdn_stage(s, n, tile, trace, p, err) || !gdn_state_layout(s, state, err) ||
        !check_ranges(s, v, n, state.total_bytes, p.scratch_bytes, err)) return false;
    if (d.device_caps().thread_execution_width != 32 || d.compiler_settings().fast_math_enabled)
        return refuse(err, "device", "wide GDN requires 32 SIMD lanes and fast math disabled");

    CommandBatch batch;
    if (!d.begin_batch(batch, err) ||
        !encode_group(d, batch, s, v, cursor.position, n, tile, trace, p, state.total_bytes, err)) return false;
    const auto encoded = Clock::now();
    GemvTiming timing;
    // A thrown submit/wait may leave device writes visible. The batch
    // destructor drains in-flight work while the caller still owns all spans.
    cursor.failed = true;
    if (!d.commit(batch, err)) {
        cursor.failed = batch.in_flight();
        return false;
    }
    if (!d.wait(batch, timing, err)) return false;
    if (timing.dispatches != batch.dispatches())
        return refuse(err, "dispatches", "incomplete wide GDN submission");
    timing.encode_seconds = std::chrono::duration<double>(encoded - start).count();
    report = {p, timing};
    cursor.position += n;
    cursor.failed = false;
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
