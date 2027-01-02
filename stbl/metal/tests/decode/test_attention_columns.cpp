// Compare columns and every possible fold with independent single-step batches.
// Usage: test_attention_columns KERNELS DENSE QWEN4 COLUMNS [COMPACT]
//   COMPACT: also the index scores of kernels_qwen4_compact.metal, which must not change the output.
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/ple_columns.h"
#include "models/qwen4_moe/metal/qsa_columns.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

#define REQUIRE(call) do { if (!(call)) throw std::runtime_error(std::string(#call) + " " + err.format()); } while (0)

DeviceSpan at(DeviceSpan span, uint64_t bytes) { return {span.buffer, span.offset_bytes + bytes}; }

uint8_t *data(DeviceSpan span) { return static_cast<uint8_t *>(span.buffer->contents()) + span.offset_bytes; }

void same(DeviceSpan a, DeviceSpan b, uint64_t bytes, const char *name, uint32_t column) {
    if (memcmp(data(a), data(b), bytes)) {
        throw std::runtime_error(std::string(name) + " differs at column or fold " + std::to_string(column));
    }
}

void submit(Dispatcher &d, CommandBatch &batch) {
    ComputeError err;
    GemvTiming timing;
    REQUIRE(d.commit(batch, err));
    REQUIRE(d.wait(batch, timing, err));
}

struct Buffers {
    Dispatcher &d;
    std::deque<DeviceBuffer> storage;
    uint64_t seed = 800;

    // Leave a nonzero offset before every view, including the ring and state.
    DeviceSpan make(uint64_t bytes, float scale = 0) {
        ComputeError err;
        auto &buffer = storage.emplace_back();
        REQUIRE(d.alloc_shared(bytes + 16, buffer, err));
        const DeviceSpan span{&buffer, 16};
        if (scale) memcpy(data(span), make_dense_bf16_vec(bytes / 2, ++seed, scale).data(), bytes);
        else memset(data(span), 0, bytes);
        return span;
    }
};

void refusals(Dispatcher &d, const ModelShape &s, QsaView q, PleView p, const QsaStateLayout &state) {
    CommandBatch batch;
    ComputeError err;
    REQUIRE(d.begin_batch(batch, err));
    for (uint32_t invalid : {0u, kForwardWidth + 1}) {
        REQUIRE(!encode_qsa_front_columns(d, batch, s, q, invalid, err) && err.field == "columns");
        REQUIRE(!encode_ple_columns(d, batch, s, p, invalid, err) && err.field == "columns");
    }
    QsaView bad = q;
    ++bad.position;
    REQUIRE(!encode_qsa_front_columns(d, batch, s, bad, kForwardWidth, err) && err.field == "context");
    bad = q;
    bad.scratch.offset_bytes += 16;
    REQUIRE(!encode_qsa_front_columns(d, batch, s, bad, kForwardWidth, err) && err.field == "scratch");
    PleView short_ring = p;
    short_ring.ring.offset_bytes += 16;
    REQUIRE(!encode_ple_columns(d, batch, s, short_ring, kForwardWidth, err) && err.field == "ring");
    const uint32_t entries = 1;
    for (auto dest : {at(q.state, state.ring), q.scratch}) {
        q.out = dest;
        REQUIRE(!encode_qsa_attention_columns(d, batch, s, q, 1, &entries, err) && err.field == "overlap");
    }
    for (auto dest : {p.ring, p.scratch, at(p.x, s.streams * s.hidden * 2)}) {
        p.out = dest;
        REQUIRE(!encode_ple_columns(d, batch, s, p, 2, err) && err.field == "overlap");
    }
    REQUIRE(!batch.dispatches());
}

std::vector<uint8_t> run(Dispatcher &d, uint32_t start, uint32_t n) {
    ComputeError err;
    ModelShape s;
    s.hidden = 256, s.streams = 4, s.lowrank = 32, s.eps = 1e-6f;
    s.heads = 2, s.kv_heads = 1, s.head_dim = 32, s.rotary_dim = 16, s.rope_theta = 1e7f;
    s.index_heads = 2, s.index_dim = 32, s.index_ratio = 4, s.index_budget = 8;
    const uint64_t hidden = s.hidden * 2, all = s.streams * hidden;
    const uint64_t qrow = s.heads * s.head_dim, kvrow = s.kv_heads * s.head_dim;
    const uint64_t slot = (s.index_heads + 1) * s.index_dim;
    const uint64_t context = start + n;
    const bool wide = n > kForwardWidth;  // a tile of the layer-wise prefill, which the n-gram update does not take
    QsaLayout qscratch, qstep;
    QsaStateLayout state;
    PleLayout pscratch, pstep;
    REQUIRE(qsa_columns_layout(s, context, qscratch, err, false, wide));
    REQUIRE(qsa_layout(s, context, qstep, err));
    REQUIRE(qsa_state_layout(s, context, state, err));
    REQUIRE(ple_columns_layout(s, pscratch, err));
    REQUIRE(ple_layout(s, pstep, err));

    Buffers b{d, {}};
    QsaView q;
    q.position = start, q.context = context, q.wide = wide;
    q.weights = {b.make(2 * qrow * hidden, 0.05f), b.make(kvrow * hidden, 0.05f), b.make(kvrow * hidden, 0.05f),
                 b.make(qrow * hidden, 0.05f), b.make(slot * hidden, 0.05f), b.make(s.head_dim * 2, 0.5f),
                 b.make(s.head_dim * 2, 0.5f), b.make(s.index_dim * 2, 0.5f), b.make(s.index_dim * 2, 0.5f)};
    q.x = b.make(n * hidden, 1), q.out = b.make(n * hidden);
    q.scratch = b.make(qscratch.total_bytes), q.state = b.make(state.total_bytes, 1);
    PleView p;
    p.position = start;
    p.weights = {b.make(all * s.hidden, 0.05f), b.make(hidden * s.hidden, 0.05f), b.make(all, 0.5f),
                 b.make(all, 0.5f), b.make(all, 0.5f), b.make(4 * all, 0.5f)};
    p.x = b.make(n * all, 1), p.rows = b.make(n * hidden, 1), p.out = b.make(n * all);
    p.scratch = b.make(pscratch.total_bytes), p.ring = b.make(ple_ring_bytes(s), 1);
    if (start < kPleRingRows) memset(data(p.ring) + start * all, 0, (kPleRingRows - start) * all);
    if (!start && n == kForwardWidth) refusals(d, s, q, p, state);

    QsaView single_q = q;
    single_q.wide = false;
    PleView single_p = p;
    single_q.scratch = b.make(qstep.total_bytes), single_q.out = b.make(hidden);
    single_p.scratch = b.make(pstep.total_bytes), single_p.out = b.make(all);
    single_q.state = b.make(state.total_bytes), single_p.ring = b.make(ple_ring_bytes(s));
    memcpy(data(single_q.state), data(q.state), state.total_bytes);
    memcpy(data(single_p.ring), data(p.ring), ple_ring_bytes(s));

    CommandBatch batch;
    REQUIRE(d.begin_batch(batch, err));
    if (!wide) REQUIRE(encode_ple_columns(d, batch, s, p, n, err));
    REQUIRE(encode_qsa_front_columns(d, batch, s, q, n, err));
    if (qsa_selects(s, start + n - 1)) {
        submit(d, batch);
        REQUIRE(d.begin_batch(batch, err));
    }
    uint32_t counts[kWideWidth] = {};
    REQUIRE(qsa_write_column_blocks(s, q, n, counts, err));
    REQUIRE(encode_qsa_attention_columns(d, batch, s, q, n, counts, err));
    submit(d, batch);

    const uint64_t ring_bytes = s.index_ratio * slot * 2;
    const auto ring = at(q.state, state.ring);
    const auto single_ring = at(single_q.state, state.ring);
    same(ring, single_ring, ring_bytes, "QSA before fold", 0);
    same(p.ring, single_p.ring, ple_ring_bytes(s), "PLE before fold", 0);
    const auto initial_q = b.make(ring_bytes), initial_p = b.make(ple_ring_bytes(s));
    memcpy(data(initial_q), data(ring), ring_bytes);
    memcpy(data(initial_p), data(p.ring), ple_ring_bytes(s));

    for (uint32_t keep = 0; keep <= n; ++keep) {
        // Restore the original committed history for each independent rollback.
        memcpy(data(ring), data(initial_q), ring_bytes);
        memcpy(data(p.ring), data(initial_p), ple_ring_bytes(s));
        fold_qsa_columns(s, q, keep);
        if (!wide) fold_ple_columns(s, p, keep);
        same(ring, single_ring, ring_bytes, "QSA ring", keep);
        if (!wide) same(p.ring, single_p.ring, ple_ring_bytes(s), "PLE ring", keep);
        const uint64_t length = start + keep;
        for (const auto offset : {state.keys, state.values}) {
            same(at(q.state, offset), at(single_q.state, offset), length * kvrow * 2, "K/V", keep);
        }
        same(at(q.state, state.pooled), at(single_q.state, state.pooled),
             length / s.index_ratio * s.index_dim * 2, "pooled keys", keep);
        if (keep == n) break;

        single_p.position = single_q.position = length;
        single_p.x = at(p.x, keep * all), single_p.rows = at(p.rows, keep * hidden);
        single_q.x = at(q.x, keep * hidden);
        REQUIRE(d.begin_batch(batch, err));
        if (!wide) REQUIRE(encode_ple(d, batch, s, single_p, err));
        REQUIRE(encode_qsa_front(d, batch, s, single_q, err));
        if (qsa_selects(s, length)) {
            submit(d, batch);
            REQUIRE(d.begin_batch(batch, err));
        }
        uint32_t entries;
        REQUIRE(qsa_write_blocks(s, single_q, entries, err));
        REQUIRE(counts[keep] == entries);
        REQUIRE(encode_qsa_attention(d, batch, s, single_q, entries, err));
        submit(d, batch);
        same(at(q.out, keep * hidden), single_q.out, hidden, "QSA output", keep);
        if (!wide) same(at(p.out, keep * all), single_p.out, all, "PLE output", keep);
    }
    std::cout << "PASS start " << start << " columns " << n << " folds " << n + 1 << std::endl;
    return {data(q.out), data(q.out) + n * hidden};
}

// Compare block-parallel columns with the serial ones on the same K/V, queries and
// scores. Only the measured device and shape may take this path.
void parallel(Dispatcher &d) {
    ModelShape s;
    s.hidden = 2048, s.eps = 1e-6f, s.heads = 16, s.kv_heads = 2, s.head_dim = 256, s.rotary_dim = 64, s.rope_theta = 1e7f;
    s.index_heads = 4, s.index_dim = 128, s.index_ratio = 4, s.index_budget = 2048;
    if (!supports_parallel_qsa(d, s)) {
        std::cout << "skipped parallel columns: not the measured device" << std::endl;
        return;
    }
    ComputeError err;
    constexpr uint64_t context = 32768;
    const uint64_t hidden = s.hidden * 2, qrow = s.heads * s.head_dim;
    QsaLayout lay, step;
    QsaStateLayout state;
    REQUIRE(qsa_columns_layout(s, context, lay, err));
    REQUIRE(qsa_layout(s, context, step, err));
    REQUIRE(qsa_state_layout(s, context, state, err));
    const uint64_t part = parallel_qsa_column_bytes(s, step.max_entries), bytes = kForwardWidth * part;
    Buffers b{d, {}};
    QsaView v;
    v.context = context;
    v.weights.o = b.make(hidden * qrow, 0.05f);
    v.state = b.make(state.total_bytes, 1), v.scratch = b.make(lay.total_bytes), v.out = b.make(kForwardWidth * hidden);
    const DeviceSpan workspace = b.make(bytes + 16);
    const auto queries = make_dense_bf16_vec(kForwardWidth * qrow, 61, 1), raw = make_dense_bf16_vec(2 * kForwardWidth * qrow, 62, 1);
    const auto scores = [&](uint32_t c) {
        return reinterpret_cast<float *>(data(v.scratch) + lay.scores + c * (step.o - step.scores));
    };
    const auto fill = [&](uint32_t n, int pattern) {
        memset(data(v.scratch), 0x55, lay.total_bytes);
        memset(data(v.out), 0x33, kForwardWidth * hidden);
        memset(data(workspace), 0x55, bytes + 16);  // neither path writes the trace of an empty block
        memcpy(data(v.scratch) + lay.q, queries.data(), queries.size() * 2);
        memcpy(data(v.scratch) + lay.qraw, raw.data(), raw.size() * 2);
        for (uint32_t c = 0; c < n; ++c) {
            // Distinct selections per column, ties, or gaps that leave empty blocks.
            for (uint32_t j = 0; j < (v.position + c + 1) / 4; ++j)
                scores(c)[j] = pattern == 0 ? float((j * 7933u + 977u * c) % 8563u) : pattern == 1 ? 0.0f : float((j / 32 + c) % 7);
        }
    };
    const auto refused = [&](uint32_t n, DeviceSpan ws, const char *field) {
        CommandBatch batch;
        REQUIRE(d.begin_batch(batch, err));
        REQUIRE(!encode_parallel_qsa_columns(d, batch, s, v, n, ws, err) && err.field == field && !batch.dispatches());
    };
    v.position = kFirstParallelQsaPosition - 1;
    refused(2, workspace, "parallel_qsa");
    v.position = 4096;
    refused(0, workspace, "columns");
    refused(kForwardWidth, {}, "workspace");
    refused(kForwardWidth, at(workspace, 8), "workspace");
    refused(kForwardWidth, at(workspace, 32), "workspace");
    refused(kForwardWidth, v.scratch, "workspace");
    refused(kForwardWidth, v.state, "workspace");

    // The list becomes sparse at 2,051. Blocks close at multiples of 128.
    const struct { uint32_t start, n; } blocks[] = {{256, 8}, {380, 8}, {2047, 8}, {2051, 1}, {2173, 5}, {4093, 7}, {32760, 8}};
    for (const auto &block : blocks) {
        const uint32_t start = block.start, n = block.n;
        v.position = start;
        for (int pattern = 0; pattern < (qsa_selects(s, start + n - 1) ? 3 : 1); ++pattern) {
            CommandBatch batch;
            uint32_t counts[kForwardWidth];
            fill(n, pattern);
            REQUIRE(qsa_write_column_blocks(s, v, n, counts, err));
            REQUIRE(d.begin_batch(batch, err));
            REQUIRE(encode_qsa_attention_columns(d, batch, s, v, n, counts, err));
            submit(d, batch);
            const std::vector<uint8_t> expected(data(v.scratch), data(v.scratch) + lay.total_bytes);
            const std::vector<uint8_t> output(data(v.out), data(v.out) + kForwardWidth * hidden);

            fill(n, pattern);
            uint32_t selecting = 0;
            for (uint32_t c = 0; c < n; ++c) selecting += qsa_selects(s, start + c);
            REQUIRE(d.begin_batch(batch, err));
            REQUIRE(encode_parallel_qsa_columns(d, batch, s, v, n, workspace, err));
            REQUIRE(batch.dispatches() == 3 * n + selecting + (splits_projection_columns(d, s.hidden) ? n : 1));
            submit(d, batch);
            const auto matches = [&](const uint8_t *got, uint64_t offset, uint64_t size, const char *name, uint32_t c) {
                if (memcmp(got, expected.data() + offset, size))
                    throw std::runtime_error("parallel " + std::string(name) + " differs at " + std::to_string(start) + " column " +
                                             std::to_string(c) + " pattern " + std::to_string(pattern));
            };
            for (uint32_t c = 0; c < n; ++c) {
                uint32_t entries;
                memcpy(&entries, data(workspace) + c * part, sizeof entries);
                REQUIRE(entries == counts[c]);
                const uint64_t list = lay.blocks + c * (step.o - step.scores);
                matches(data(v.scratch) + list, list, uint64_t{entries} * kQsaBlockWords * 4, "block list", c);
                const uint64_t o = lay.o + c * qrow * 2;
                matches(data(v.scratch) + o, o, qrow * 2, "gated output", c);
            }
            // The serial columns keep the FP32 values of the last one only. An empty
            // block writes no trace, so an earlier column's values remain there.
            const uint32_t last = n - 1;
            const auto *own = data(workspace) + last * part;
            const uint64_t trace = parallel_qsa_bytes(step.max_entries);
            const uint64_t closed = part - (((qrow + s.heads) * 4 + 15) & ~uint64_t{15});
            const auto *list = reinterpret_cast<const uint32_t *>(expected.data() + lay.blocks + last * (step.o - step.scores));
            for (uint32_t pair = 0; pair < s.heads * counts[last]; ++pair) {
                const uint32_t *entry = list + pair % counts[last] * kQsaBlockWords;
                if (!(entry[1] | entry[2] | entry[3] | entry[4])) continue;
                const uint64_t offset = uint64_t{pair} * kQsaTraceValues * 4;
                matches(own + trace + offset, lay.trace + offset, kQsaTraceValues * 4, "trace", last);
            }
            matches(own + closed - qrow * 4, lay.sig, qrow * 4, "gate", last);
            matches(own + closed, lay.closed, (qrow + s.heads) * 4, "sum", last);
            if (memcmp(data(v.out), output.data(), output.size())) throw std::runtime_error("parallel output differs at " + std::to_string(start));
            for (uint64_t i = n * part; i < bytes + 16; ++i) REQUIRE(data(workspace)[i] == 0x55);
        }
        std::cout << "PASS parallel start " << start << " columns " << n << std::endl;
    }
    // A bad score zeroes its own column's count and no other.
    v.position = 4096;
    for (uint32_t bad = 0; bad < 3; ++bad) {
        fill(3, 0);
        scores(bad)[bad * 511] = std::numeric_limits<float>::quiet_NaN();
        CommandBatch batch;
        REQUIRE(d.begin_batch(batch, err));
        REQUIRE(encode_parallel_qsa_columns(d, batch, s, v, 3, workspace, err));
        submit(d, batch);
        for (uint32_t c = 0; c < 3; ++c) {
            uint32_t entries;
            memcpy(&entries, data(workspace) + c * part, sizeof entries);
            REQUIRE(!entries == (c == bad));
        }
    }
}

}  // namespace

int main(int argc, char **argv) try {
    if (argc != 5 && argc != 6) return 2;
    ComputeError err;
    std::unique_ptr<Dispatcher> d;
    REQUIRE(Dispatcher::create(argv[1], "", d, err));
    REQUIRE(load_decode_libraries(*d, argv[2], argv[3], err));
    REQUIRE(d->load_library(kColumnsLibrary, argv[4], err));
    // The first selecting position is 11. Position 128 starts a new attention block.
    const auto outputs = [&] {
        std::vector<std::vector<uint8_t>> out;
        for (uint32_t n = 1; n <= kForwardWidth; ++n) out.push_back(run(*d, 7 + n % 4, n));
        out.push_back(run(*d, 0, kForwardWidth));
        out.push_back(run(*d, 127, kForwardWidth));
        // A tile of sixteen, before and across the first selection, inside a group and across a block.
        for (uint32_t start : {0u, 9u, 120u}) out.push_back(run(*d, start, kWideWidth));
        return out;
    };
    const auto expected = outputs();
    parallel(*d);
    if (argc == 6) {
        REQUIRE(d->load_library(kCompactLibrary, argv[5], err));
        if (outputs() != expected) throw std::runtime_error("the compact index scores change the attention output");
        std::cout << "PASS compact index scores\n";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
