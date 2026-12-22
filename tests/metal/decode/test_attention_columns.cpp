// Compare columns and every possible fold with independent single-step batches.
// Usage: test_attention_columns KERNELS DENSE QWEN4 COLUMNS
#include <cstring>
#include <deque>
#include <iostream>
#include <stdexcept>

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

void run(Dispatcher &d, uint32_t start, uint32_t n) {
    ComputeError err;
    ModelShape s;
    s.hidden = 256, s.streams = 4, s.lowrank = 32, s.eps = 1e-6f;
    s.heads = 2, s.kv_heads = 1, s.head_dim = 32, s.rotary_dim = 16, s.rope_theta = 1e7f;
    s.index_heads = 2, s.index_dim = 32, s.index_ratio = 4, s.index_budget = 8;
    const uint64_t hidden = s.hidden * 2, all = s.streams * hidden;
    const uint64_t qrow = s.heads * s.head_dim, kvrow = s.kv_heads * s.head_dim;
    const uint64_t slot = (s.index_heads + 1) * s.index_dim;
    const uint64_t context = start + n;
    QsaLayout qscratch, qstep;
    QsaStateLayout state;
    PleLayout pscratch, pstep;
    REQUIRE(qsa_columns_layout(s, context, qscratch, err));
    REQUIRE(qsa_layout(s, context, qstep, err));
    REQUIRE(qsa_state_layout(s, context, state, err));
    REQUIRE(ple_columns_layout(s, pscratch, err));
    REQUIRE(ple_layout(s, pstep, err));

    Buffers b{d, {}};
    QsaView q;
    q.position = start, q.context = context;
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
    PleView single_p = p;
    single_q.scratch = b.make(qstep.total_bytes), single_q.out = b.make(hidden);
    single_p.scratch = b.make(pstep.total_bytes), single_p.out = b.make(all);
    single_q.state = b.make(state.total_bytes), single_p.ring = b.make(ple_ring_bytes(s));
    memcpy(data(single_q.state), data(q.state), state.total_bytes);
    memcpy(data(single_p.ring), data(p.ring), ple_ring_bytes(s));

    CommandBatch batch;
    REQUIRE(d.begin_batch(batch, err));
    REQUIRE(encode_ple_columns(d, batch, s, p, n, err));
    REQUIRE(encode_qsa_front_columns(d, batch, s, q, n, err));
    if (qsa_selects(s, start + n - 1)) {
        submit(d, batch);
        REQUIRE(d.begin_batch(batch, err));
    }
    uint32_t counts[kForwardWidth] = {};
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
        fold_ple_columns(s, p, keep);
        same(ring, single_ring, ring_bytes, "QSA ring", keep);
        same(p.ring, single_p.ring, ple_ring_bytes(s), "PLE ring", keep);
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
        REQUIRE(encode_ple(d, batch, s, single_p, err));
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
        same(at(p.out, keep * all), single_p.out, all, "PLE output", keep);
    }
    std::cout << "PASS start " << start << " columns " << n << " folds " << n + 1 << std::endl;
}

}  // namespace

int main(int argc, char **argv) try {
    if (argc != 5) return 2;
    ComputeError err;
    std::unique_ptr<Dispatcher> d;
    REQUIRE(Dispatcher::create(argv[1], "", d, err));
    REQUIRE(load_decode_libraries(*d, argv[2], argv[3], err));
    REQUIRE(d->load_library(kColumnsLibrary, argv[4], err));
    // The first selecting position is 11. Position 128 starts a new attention block.
    for (uint32_t n = 1; n <= kForwardWidth; ++n) run(*d, 7 + n % 4, n);
    run(*d, 0, kForwardWidth);
    run(*d, 127, kForwardWidth);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
