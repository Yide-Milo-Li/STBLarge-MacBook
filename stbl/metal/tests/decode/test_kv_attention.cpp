// Feed the resident and tiered shaders the same queries, scores and cache
// words. This also compares the FP32 traces before final BF16 rounding.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/kv_attention.h"
#include "models/qwen4_moe/metal/qsa_columns.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

#define REQUIRE(call) do { if (!(call)) throw std::runtime_error(std::string(#call) + " " + err.format()); } while (0)

uint8_t *bytes(DeviceSpan span) { return static_cast<uint8_t *>(span.buffer->contents()) + span.offset_bytes; }

// A view the ring cannot serve must fail through `err`, before any cold read.
// Each case changes one field of a view that encodes, so it isolates one check.
void refusals(Dispatcher &d, const ModelShape &s, const QsaView &good, const QsaLayout &a, uint64_t blocks,
              KvCache &cache, uint32_t columns) {
    ComputeError err;
    const auto width = columns ? columns : 1;
    KvAttention stage;
    uint32_t counts[kForwardWidth]{};
    if (columns) REQUIRE(qsa_write_column_blocks(s, good, width, counts, err));
    else REQUIRE(qsa_write_blocks(s, good, counts[0], err));
    const auto encodes = [&](const QsaView &v, DeviceSpan parallel = {}) {
        CommandBatch batch;
        REQUIRE(d.begin_batch(batch, err));
        err = {};
        const bool ok = stage.encode(d, batch, s, v, cache, columns, counts, err, parallel);
        if (!ok && err.message.empty()) throw std::runtime_error("refusal without a reason");
        return ok;
    };
    REQUIRE(!encodes(good));
    ModelShape oversized = s;
    oversized.index_budget = 1u << 24;
    REQUIRE(!stage.prepare(d, oversized, cache.cold(), err));
    REQUIRE(!stage.bytes() && err.field == "tiered KV");
    REQUIRE(stage.prepare(d, s, cache.cold(), err));
    REQUIRE(encodes(good));
    // This workspace is valid, so only an unmeasured device or shape refuses it.
    const bool by_block = supports_parallel_qsa(d, s);
    const auto needed = kv_parallel_bytes(s, a.max_entries);
    DeviceBuffer region;
    REQUIRE(d.alloc_shared(needed + 16, region, err));
    REQUIRE(encodes(good, {&region, 0}) == by_block);
    const auto reads = cache.reads();
    // A small ring can end before the requested workspace. Only a full
    // slice reaches the overlap check.
    const auto rejected = [&](const QsaView &v, DeviceSpan parallel) {
        const bool fits = needed <= parallel.buffer->bytes() - parallel.offset_bytes;
        return !encodes(v, parallel) && (!by_block || err.field == (fits ? "overlap" : "parallel KV attention"));
    };
    REQUIRE(rejected(good, good.weights.o));
    REQUIRE(rejected(good, good.state));
    QsaView inside = good;
    inside.out = {&region, 0};
    REQUIRE(rejected(inside, {&region, 0}));
    REQUIRE(rejected(good, good.scratch));
    REQUIRE(rejected(good, {good.out.buffer, good.out.buffer->bytes() - 16}));
    REQUIRE(!encodes(good, {&region, 4}));
    REQUIRE(cache.reads() == reads);
    const auto refused = [&](const char *what, auto change) {
        QsaView v = good;
        change(v);
        if (encodes(v) || cache.reads() != reads) throw std::runtime_error(std::string("accepted ") + what);
    };
    refused("no scratch", [](QsaView &v) { v.scratch.buffer = nullptr; });
    refused("no state", [](QsaView &v) { v.state.buffer = nullptr; });
    refused("no output", [](QsaView &v) { v.out.buffer = nullptr; });
    refused("short scratch", [&](QsaView &v) { v.scratch.offset_bytes = v.scratch.buffer->bytes() - 16; });
    refused("scratch past its buffer", [&](QsaView &v) { v.scratch.offset_bytes = v.scratch.buffer->bytes() + 16; });
    refused("unaligned scratch", [](QsaView &v) { v.scratch.offset_bytes += 4; });
    refused("short state", [](QsaView &v) { v.state.offset_bytes += 32; });
    refused("in-bounds state outside the bound ring", [](QsaView &v) { v.state.offset_bytes = 0; });
    refused("output over scratch", [&](QsaView &v) { v.out = {v.scratch.buffer, v.scratch.offset_bytes + a.trace}; });
    refused("output over state", [](QsaView &v) { v.out = v.state; });
    refused("scratch over state", [](QsaView &v) { v.state = v.scratch; });
    refused("another ring size", [](QsaView &v) { v.kv_rows -= 4; });
    refused("another write row", [](QsaView &v) { v.kv_position ^= 1; });
    refused("a dense view", [](QsaView &v) { v.kv_rows = 0; });
    // Rewinding would replace committed rows. Skipping ahead would lose hot ones.
    refused("a committed position", [&](QsaView &v) { v.kv_position = cache.offset(--v.position); });

    // The list comes from shared memory. A bad mask is an error, not an exception.
    auto *list = reinterpret_cast<uint32_t *>(bytes(good.scratch) + blocks);
    const auto first = list[0];
    list[0] = 0xffffffffu;
    refused("a block past the query", [](QsaView &) {});
    list[0] = first;
    REQUIRE(encodes(good));

    // Without gathering, a wrapped row stands for a different position.
    if (good.position == good.kv_position) return;
    CommandBatch batch;
    REQUIRE(d.begin_batch(batch, err));
    if (columns) REQUIRE(!encode_qsa_attention_columns(d, batch, s, good, width, counts, err));
    else REQUIRE(!encode_qsa_attention(d, batch, s, good, counts[0], err));
    REQUIRE(err.field == "kv");
}

// Without a cold group there is nothing to reserve. The limit of 64 MiB includes the row maps.
void reservation(const Dispatcher &d) {
    ComputeError err;
    ModelShape s;
    s.kv_heads = 1;
    s.head_dim = 32;
    s.index_budget = 4 * 16382;  // 16 MiB of maps leave 48 MiB for groups of 512 bytes
    KvAttention none, full, over;
    REQUIRE(none.prepare(d, s, 0, err) && !none.bytes());
    REQUIRE(full.prepare(d, s, 98304, err) && full.bytes() == 64u << 20);
    REQUIRE(!over.prepare(d, s, 98305, err) && !over.bytes());
}

ModelShape shape_of(bool large) {
    ModelShape s;
    s.hidden = large ? 2048 : 256;
    s.heads = large ? 16 : 2;
    s.kv_heads = large ? 2 : 1;
    s.head_dim = large ? 256 : 32;
    s.rotary_dim = large ? 64 : 16;
    s.index_heads = large ? 4 : 2;
    s.index_dim = large ? 128 : 32;
    s.index_ratio = 4;
    s.index_budget = large ? 2048 : 8;
    s.eps = 1e-6f;
    s.rope_theta = 1e7f;
    return s;
}

// With `extended`, `first` opens a block and attends as a draft extension: over
// the list of the position before it plus an entry of its own (MtpDecoder).
void compare(Dispatcher &d, uint32_t first, uint32_t columns, uint32_t hot, bool large, bool extended = false) {
    ComputeError err;
    ModelShape s = shape_of(large);
    const bool sparse = first >= 65536;
    if (sparse) s.index_budget = 2048;
    if (extended && (columns || !sparse || first % kQsaKeyBlock)) throw std::runtime_error("invalid extension case");
    const auto width = columns ? columns : 1;
    const auto context = first + width;
    const auto row = s.kv_heads * s.head_dim * 2;
    const auto qrow = s.heads * s.head_dim * 2;
    QsaLayout a, step, compact, one;
    QsaStateLayout dense, ring;
    REQUIRE(qsa_layout(s, context, step, err));
    if (columns) REQUIRE(qsa_columns_layout(s, context, a, err));
    else a = step;
    REQUIRE(qsa_state_layout(s, context, dense, err));
    const auto trial_context = sparse ? 1u << 20 : context;
    REQUIRE(qsa_layout(s, trial_context, one, err, true));
    if (columns) REQUIRE(qsa_columns_layout(s, trial_context, compact, err, true));
    else compact = one;
    if (sparse) REQUIRE(one.max_entries == 514 && a.max_entries > one.max_entries);
    REQUIRE(qsa_state_layout(s, trial_context, ring, err, KvCache::rows(hot)));
    DeviceBuffer buffers[6];
    size_t id = 0;
    const auto allocate = [&](size_t size) {
        auto &b = buffers[id++];
        REQUIRE(d.alloc_shared(size + 32, b, err));
        memset(b.contents(), 0x5a, size + 32);
        return DeviceSpan{&b, 16};
    };
    QsaView v;
    v.context = context;
    v.position = first;
    v.state = allocate(dense.total_bytes);
    v.scratch = allocate(a.total_bytes);
    v.out = allocate(width * s.hidden * 2);
    v.weights.o = allocate(qrow * s.hidden);
    const auto fill = [](uint8_t *dst, size_t n, uint64_t seed) {
        memcpy(dst, make_dense_bf16_vec(n / 2, seed, 0.25f).data(), n);
    };
    fill(bytes(v.weights.o), qrow * s.hidden, 441);
    fill(bytes(v.state), context * row * 2, 442);
    fill(bytes(v.scratch) + a.q, width * qrow, 443);
    fill(bytes(v.scratch) + a.qraw, width * 2 * qrow, 444);
    QsaView trial = v;
    trial.context = trial_context;
    trial.scratch = allocate(compact.total_bytes);
    memcpy(bytes(trial.scratch) + compact.q, bytes(v.scratch) + a.q, width * qrow);
    memcpy(bytes(trial.scratch) + compact.qraw, bytes(v.scratch) + a.qraw, width * 2 * qrow);
    trial.state = allocate(ring.total_bytes);
    trial.kv_rows = KvCache::rows(hot);
    const char *tmp = std::getenv("TMPDIR");
    KvCache cache({hot, tmp && *tmp ? tmp : "/tmp"}, trial_context, row, bytes(trial.state) + ring.keys,
                  bytes(trial.state) + ring.values);
    for (uint32_t p = 0; p < context;) {
        const auto n = p == first ? width : std::min(kForwardWidth, first - p);
        memcpy(bytes(trial.state) + ring.keys + cache.offset(p) * row, bytes(v.state) + dense.keys + p * row, n * row);
        memcpy(bytes(trial.state) + ring.values + cache.offset(p) * row, bytes(v.state) + dense.values + p * row, n * row);
        if (p != first) cache.commit(p, n);
        p += n;
    }
    trial.kv_position = cache.offset(first);
    KvAttention stage;
    const uint64_t max_cold = (trial_context - 1 - hot) / 4;
    const uint64_t groups = std::min<uint64_t>(max_cold, kForwardWidth * s.index_budget / 4);
    REQUIRE(stage.prepare(d, s, max_cold, err));
    REQUIRE(stage.bytes() == groups * 8 * row + kForwardWidth * (s.index_budget / 4 + 2) * 128);
    REQUIRE(!stage.prepare(d, s, max_cold, err));
    const bool by_block = large && supports_parallel_qsa(d, s);
    DeviceBuffer partials;
    if (by_block) {
        REQUIRE(d.alloc_shared(kv_parallel_bytes(s, one.max_entries) + 32, partials, err));
        memset(partials.contents(), 0x5a, partials.bytes());
    }
    for (unsigned mode = sparse ? 3u : 0u; mode < (sparse ? 4u : 3u); ++mode) {
        // Ties leave an empty closing block, increasing scores omit block
        // zero, and scattered winners share only some groups across columns.
        for (uint32_t i = 0; i < width; ++i) {
            auto *scores = reinterpret_cast<float *>(bytes(v.scratch) + a.scores + i * (step.o - step.scores));
            for (uint32_t j = 0; j < (first + i + 1) / 4; ++j)
                scores[j] = sparse ? float(j % 32 == i) : mode == 0 ? 0.0f : mode == 1 ? float(j) :
                            float((j * 7933u + i * 17u) % 8563u);
            // Force 256, 257, then 17 entries in a single submission. A shared
            // CPU-written count would make all eight dispatches read the last one.
            if (first == 32767 && columns == 8 && mode == 2) {
                for (uint32_t j = 0; j < (first + i + 1) / 4; ++j) scores[j] = i < 2 ? float(j % 32 == 0) : 0.0f;
            }
            memcpy(bytes(trial.scratch) + compact.scores + i * (one.o - one.scores), scores, (first + i + 1) / 4 * 4);
        }
        const auto select = [&](QsaView view, const QsaLayout &lay, uint32_t *entries) {
            if (extended) --view.position;
            if (columns) REQUIRE(qsa_write_column_blocks(s, view, width, entries, err));
            else REQUIRE(qsa_write_blocks(s, view, entries[0], err));
            if (!extended) return;
            const uint32_t entry[kQsaBlockWords] = {first / kQsaKeyBlock, 1, 0, 0, 0};
            memcpy(bytes(view.scratch) + lay.blocks + entries[0]++ * sizeof entry, entry, sizeof entry);
        };
        uint32_t counts[kForwardWidth]{}, selected[kForwardWidth]{};
        select(v, step, counts);
        select(trial, one, selected);
        // 512 winning blocks, the anchor's empty closing block and the extension's fill the list.
        if (extended) REQUIRE(selected[0] == one.max_entries && one.blocks + selected[0] * kQsaBlockWords * 4 <= one.o);
        REQUIRE(!memcmp(counts, selected, sizeof counts));
        for (uint32_t i = 0; i < width; ++i) {
            REQUIRE(!memcmp(bytes(v.scratch) + qsa_blocks_offset(step, columns != 0, i),
                            bytes(trial.scratch) + qsa_blocks_offset(one, columns != 0, i),
                            counts[i] * kQsaBlockWords * 4));
        }
        const auto run = [&](bool tiered, DeviceBuffer *parallel = nullptr) {
            memset(bytes(v.out), 0x99, width * s.hidden * 2);
            const auto &layout = tiered ? compact : a;
            memset(bytes(tiered ? trial.scratch : v.scratch) + layout.o, 0x33, layout.total_bytes - layout.o);
            CommandBatch batch;
            GemvTiming timing;
            REQUIRE(d.begin_batch(batch, err));
            if (tiered) REQUIRE(stage.encode(d, batch, s, trial, cache, columns, counts, err,
                                             parallel ? DeviceSpan{parallel, 16} : DeviceSpan{}));
            else if (parallel && first + width > 32768)
                REQUIRE(encode_resident_qsa(d, batch, s, v, columns, counts, {parallel, 16}, err));
            else if (parallel) REQUIRE(encode_parallel_qsa(d, batch, s, v, {parallel, 0}, err));
            else if (columns) REQUIRE(encode_qsa_attention_columns(d, batch, s, v, width, counts, err));
            else REQUIRE(encode_qsa_attention(d, batch, s, v, counts[0], err));
            REQUIRE(d.commit(batch, err));
            REQUIRE(d.wait(batch, timing, err));
        };
        run(false);
        const std::vector<uint8_t> out(bytes(v.out), bytes(v.out) + width * s.hidden * 2);
        REQUIRE(!resident_qsa_bytes(s, trial, columns, counts));
        const auto required = resident_qsa_bytes(s, v, columns, counts);
        REQUIRE(bool(required) == (first + width > 32768));
        if (required && by_block) {
            if (first == 32767 && columns == 8 && mode == 2)
                REQUIRE(counts[0] == 256 && counts[1] == 257 && counts[7] == 17);
            if (sparse) {
                REQUIRE(counts[0] == (extended ? 514 : 513));
                REQUIRE(required > parallel_qsa_column_bytes(s, step.max_entries));
            }
            const auto peak = *std::max_element(counts, counts + width);
            REQUIRE(required == width * 16 + uint64_t{s.heads} * peak * (s.head_dim + 9) * 4);
            const std::vector<uint8_t> expected(bytes(v.scratch) + a.o, bytes(v.scratch) + a.total_bytes);
            DeviceBuffer workspace;
            REQUIRE(d.alloc_shared(required + 32, workspace, err));
            memset(workspace.contents(), 0x5a, workspace.bytes());
            const auto rejects = [&](DeviceSpan region, const uint32_t *n) {
                CommandBatch batch;
                REQUIRE(d.begin_batch(batch, err));
                REQUIRE(!encode_resident_qsa(d, batch, s, v, columns, n, region, err) && !err.message.empty());
            };
            rejects({&workspace, 48}, counts);
            rejects({&workspace, 4}, counts);
            rejects(v.scratch, counts);
            rejects(v.state, counts);
            rejects(v.weights.o, counts);
            uint32_t invalid[kForwardWidth];
            std::copy_n(counts, width, invalid);
            invalid[width - 1] = 0;
            rejects({&workspace, 16}, invalid);
            invalid[width - 1] = std::min(515u, (first + width - 1) / kQsaKeyBlock + 2);
            rejects({&workspace, 16}, invalid);
            run(false, &workspace);
            REQUIRE(!memcmp(bytes(v.out), out.data(), out.size()));
            REQUIRE(!memcmp(bytes(v.scratch) + a.o, expected.data(), expected.size()));
            const auto *p = static_cast<const uint8_t *>(workspace.contents());
            for (uint32_t i = 0; i < width; ++i) {
                REQUIRE(!memcmp(p + 16 + 16 * i, counts + i, sizeof(uint32_t)));
                REQUIRE(!memcmp(bytes(v.scratch) + qsa_blocks_offset(step, columns != 0, i),
                                bytes(trial.scratch) + qsa_blocks_offset(one, columns != 0, i), counts[i] * kQsaBlockWords * 4));
            }
            for (size_t i = 0; i < 16; ++i) REQUIRE(p[i] == 0x5a && p[workspace.bytes() - i - 1] == 0x5a);
            std::cout << "PASS resident block QSA, first " << first << ", columns " << columns << ", peak " << peak << std::endl;
        }
        // With a small window the resident path can still select on the device
        // after the tiered path has switched to gathering on the host.
        if (large && !columns && parallel_qsa_position(first) && supports_parallel_qsa(d, s)) {
            DeviceBuffer workspace;
            REQUIRE(d.alloc_shared(parallel_qsa_bytes(step.max_entries), workspace, err));
            memset(bytes(v.scratch) + step.blocks, 0x99, step.o - step.blocks);
            run(false, &workspace);
            uint32_t entries;
            memcpy(&entries, workspace.contents(), sizeof entries);
            REQUIRE(entries == selected[0]);
            REQUIRE(!memcmp(bytes(v.scratch) + step.blocks, bytes(trial.scratch) + one.blocks, entries * kQsaBlockWords * 4));
            REQUIRE(!memcmp(bytes(v.out), out.data(), out.size()));
        }
        const auto verify = [&] {
            REQUIRE(!memcmp(bytes(v.scratch) + a.o, bytes(trial.scratch) + compact.o, width * qrow));
            REQUIRE(!memcmp(bytes(v.scratch) + a.trace, bytes(trial.scratch) + compact.trace,
                            uint64_t{s.heads} * counts[width - 1] * kQsaTraceValues * 4));
            REQUIRE(!memcmp(bytes(v.scratch) + a.sig, bytes(trial.scratch) + compact.sig, compact.total_bytes - compact.sig));
            REQUIRE(!memcmp(bytes(v.out), out.data(), out.size()));
        };
        const auto before = cache.reads();
        run(true);
        verify();
        if (by_block) {
            const auto after = cache.reads();
            run(true, &partials);
            verify();
            REQUIRE(cache.reads() - after == after - before);
            const auto *p = static_cast<const uint8_t *>(partials.contents());
            uint32_t used;
            memcpy(&used, p + 16, sizeof used);
            REQUIRE(used == counts[width - 1]);
            for (size_t i = 0; i < 16; ++i) REQUIRE(p[i] == 0x5a && p[partials.bytes() - i - 1] == 0x5a);
        }
        for (auto &b : buffers) {
            const auto *p = static_cast<const uint8_t *>(b.contents());
            for (size_t i = 0; i < 16; ++i) REQUIRE(p[i] == 0x5a && p[b.bytes() - i - 1] == 0x5a);
        }
    }
    REQUIRE(cache.reads() && stage.bytes() <= (64u << 20));
    if (sparse) REQUIRE(cache.reads() == width * 512 * (by_block ? 2 : 1));
    if (by_block) std::cout << "PASS parallel QSA after eviction, first " << first << ", columns " << columns << std::endl;
    refusals(d, s, trial, compact, qsa_blocks_offset(one, columns != 0, 0), cache, columns);
    std::cout << "PASS tiered QSA, first " << first << (extended ? " extended" : "") << ", columns " << columns << ", hot " << hot
              << ", reads " << cache.reads() << ", stage " << stage.bytes() << std::endl;
}

void hot_ring_guards(Dispatcher &d, const ModelShape &s, const QsaView &v, uint32_t hot, uint32_t columns,
                     const uint32_t *counts, DeviceSpan workspace) {
    ComputeError err;
    const auto refused = [&](QsaView bad, bool ineligible) {
        if (ineligible) REQUIRE(!resident_qsa_bytes(s, bad, columns, counts));
        CommandBatch batch;
        REQUIRE(d.begin_batch(batch, err));
        REQUIRE(!encode_resident_qsa(d, batch, s, bad, columns, counts, workspace, err) && !err.message.empty());
    };
    QsaView bad = v;
    bad.kv_position ^= 1;
    refused(bad, true);
    bad = v;
    bad.position = bad.kv_position = hot + 4;  // already spilled, no physical wrap yet
    refused(bad, true);
    bad.position = hot + 12;
    bad.kv_position = 0;
    refused(bad, true);
    bad.kv_position = bad.position;  // a forged identity offset in the write padding
    refused(bad, true);
    bad = v;
    bad.kv_rows = KvCache::rows(0);
    refused(bad, true);
    bad = v;
    bad.scratch.offset_bytes += 16;
    refused(bad, false);
    bad = v;
    bad.state.offset_bytes += 16;
    refused(bad, false);
}

// Until its first eviction a tiered decoder on the measured device keeps the parallel
// path. The ring's size and the shorter block list must leave that path's bytes alone.
void compare_parallel(Dispatcher &d, uint32_t first, uint32_t columns, uint32_t hot = 32768) {
    ComputeError err;
    const auto s = shape_of(true);
    const uint32_t width = columns ? columns : 1;
    const uint64_t qrow = uint64_t{s.heads} * s.head_dim * 2, row = uint64_t{s.kv_heads} * s.head_dim * 2;
    DeviceBuffer weights;
    REQUIRE(d.alloc_shared(qrow * s.hidden, weights, err));
    memcpy(weights.contents(), make_dense_bf16_vec(qrow * s.hidden / 2, 451, 0.25f).data(), qrow * s.hidden);
    const auto rows = make_dense_bf16_vec((first + width) * row, 452, 0.25f);  // both planes
    const auto raw = make_dense_bf16_vec(width * qrow * 3 / 2, 453, 0.25f);   // the queries, then their gates
    std::vector<uint8_t> expected;
    for (const bool tiered : {false, true}) {
        QsaView v;
        v.position = first;
        v.context = tiered ? 1u << 20 : std::max(hot, first + width);
        v.weights.o = {&weights, 0};
        if (tiered) v.kv_rows = KvCache::rows(hot), v.kv_position = first;
        QsaLayout step, a;
        QsaStateLayout state;
        REQUIRE(qsa_layout(s, v.context, step, err, tiered) && qsa_state_layout(s, v.context, state, err, v.kv_rows));
        if (columns) REQUIRE(qsa_columns_layout(s, v.context, a, err, tiered));
        else a = step;
        const uint64_t part = parallel_qsa_column_bytes(s, step.max_entries);
        DeviceBuffer buffers[4];
        const uint64_t sizes[] = {state.total_bytes, a.total_bytes, width * uint64_t{s.hidden} * 2, width * part};
        for (size_t i = 0; i < 4; ++i) {
            REQUIRE(d.alloc_shared(sizes[i], buffers[i], err));
            memset(buffers[i].contents(), 0x5a, sizes[i]);
        }
        v.state = {&buffers[0], 0}, v.scratch = {&buffers[1], 0}, v.out = {&buffers[2], 0};
        const uint64_t plane = (first + width) * row;
        memcpy(bytes(v.state) + state.keys, rows.data(), plane);
        memcpy(bytes(v.state) + state.values, reinterpret_cast<const uint8_t *>(rows.data()) + plane, plane);
        memcpy(bytes(v.scratch) + a.q, raw.data(), width * qrow);
        memcpy(bytes(v.scratch) + a.qraw, reinterpret_cast<const uint8_t *>(raw.data()) + width * qrow, 2 * width * qrow);
        for (uint32_t i = 0; i < width; ++i) {
            auto *scores = reinterpret_cast<float *>(bytes(v.scratch) + a.scores + i * (step.o - step.scores));
            for (uint32_t j = 0; j < (first + i + 1) / 4; ++j) scores[j] = float((j * 7933u + i * 17u) % 8563u);
        }
        const DeviceSpan workspace{&buffers[3], 0};
        uint32_t counts[kForwardWidth]{};
        CommandBatch batch;
        GemvTiming timing;
        const bool host = first + width > kParallelQsaBlocks * kQsaKeyBlock;
        if (host) {
            if (columns) REQUIRE(qsa_write_column_blocks(s, v, width, counts, err));
            else REQUIRE(qsa_write_blocks(s, v, counts[0], err));
            if (tiered) {
                KvCache cache({hot, ""}, v.context, row, bytes(v.state) + state.keys, bytes(v.state) + state.values);
                for (uint32_t p = 0; p < first; p += kForwardWidth) cache.commit(p, std::min(kForwardWidth, first - p));
                REQUIRE(!cache.cold() && cache.offset(first) == first && cache.fits(first, width));
                REQUIRE(a.max_entries == 514 && resident_qsa_bytes(s, v, columns, counts));
                hot_ring_guards(d, s, v, hot, columns, counts, workspace);
            }
        }
        REQUIRE(d.begin_batch(batch, err));
        if (host) {
            if (tiered) REQUIRE(encode_resident_qsa(d, batch, s, v, columns, counts, workspace, err));
            else if (columns) REQUIRE(encode_qsa_attention_columns(d, batch, s, v, width, counts, err));
            else REQUIRE(encode_qsa_attention(d, batch, s, v, counts[0], err));
        } else
        if (columns) REQUIRE(encode_parallel_qsa_columns(d, batch, s, v, width, workspace, err));
        else REQUIRE(encode_parallel_qsa(d, batch, s, v, workspace, err));
        REQUIRE(d.commit(batch, err));
        REQUIRE(d.wait(batch, timing, err));
        std::vector<uint8_t> result(bytes(v.out), bytes(v.out) + sizes[2]);
        const auto keep = [&](const uint8_t *from, uint64_t size) { result.insert(result.end(), from, from + size); };
        keep(bytes(v.scratch) + a.o, width * qrow);
        for (uint32_t i = 0; i < width; ++i) {
            auto &entries = counts[i];
            if (!entries) memcpy(&entries, bytes(workspace) + i * part, sizeof entries);
            REQUIRE(entries && entries <= first / kQsaKeyBlock + 2);
            keep(bytes(v.scratch) + qsa_blocks_offset(step, columns != 0, i), entries * kQsaBlockWords * 4);
        }
        if (host) {
            keep(bytes(v.scratch) + a.trace, uint64_t{s.heads} * counts[width - 1] * kQsaTraceValues * 4);
            keep(bytes(v.scratch) + a.sig, a.total_bytes - a.sig);
        }
        if (!tiered) expected = std::move(result);
        else REQUIRE(result == expected);
    }
    std::cout << "PASS parallel QSA before the first eviction, first " << first << ", columns " << columns << std::endl;
}

}  // namespace

int main(int argc, char **argv) try {
    if (argc != 6 && !(argc == 7 && !std::strcmp(argv[6], "--full-length"))) return 2;
    ComputeError err;
    std::unique_ptr<Dispatcher> d;
    REQUIRE(Dispatcher::create(argv[1], "", d, err));
    REQUIRE(load_decode_libraries(*d, argv[2], argv[3], err));
    REQUIRE(d->load_library(kColumnsLibrary, argv[4], err));
    REQUIRE(d->load_library(kTieredLibrary, argv[5], err));
    reservation(*d);
    for (uint32_t n = 0; n <= kForwardWidth; ++n) compare(*d, 255, n, 4, false);
    // Positions 8 to 10 attend to every group, including the cold one. The ring
    // wraps at 16, and row 17 would still lie inside its allocation.
    for (uint32_t first : {8, 16, 17}) for (uint32_t n = 0; n <= kForwardWidth; ++n) compare(*d, first, n, 4, false);
    // A query that keeps all 512 groups takes the whole staging share of its column.
    compare(*d, 2047, 0, 128, true);
    compare(*d, 2051, 0, 128, true);
    compare(*d, 32767, 0, 128, true);
    compare(*d, 32775, 0, 32768, true);
    compare(*d, 32772, 2, 32768, true);
    // Eight disjoint sets of 512 cold groups in 512 different blocks, plus
    // the closing block. Use a 1M layout with a filled prefix of 128K.
    compare(*d, 131072, 8, 8, false);
    compare(*d, 131072, 0, 8, false, true);
    if (supports_parallel_qsa(*d, shape_of(true))) {
        compare(*d, 32767, 8, 128, true);
        compare(*d, 32768, 0, 128, true);
        compare_parallel(*d, 32765, 8);
        compare_parallel(*d, 40960, 0, 40960);
        compare_parallel(*d, 40963, 8, 40960);
        for (uint32_t columns : {0u, 8u}) for (uint32_t first : {2047u, 4093u, 32760u}) compare_parallel(*d, first, columns);
        // The compact list can exceed 256 entries even though selection
        // on the GPU stops at 32K. Include both a tile and the extra closing entry.
        compare(*d, 4093, 8, 2048, true);
        compare(*d, 66048, 8, 8, true);
        compare(*d, 66048, 0, 8, true, true);
    } else std::cout << "skipped parallel QSA: not the measured device" << std::endl;
    // Optional because the small synthetic layer still writes over 260,000
    // groups. This exercises the final absolute row of a full 1M cache.
    if (argc == 7) compare(*d, (1u << 20) - 8, 8, 8, false);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
