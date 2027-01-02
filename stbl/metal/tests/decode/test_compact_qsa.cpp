// The attention over selected groups (qsa_compact.h) against the kernels it replaces, bit for bit.
//
// Usage: test_compact_qsa KERNELS DENSE QWEN4 COLUMNS COMPACT [--reference | --bench [ROUNDS]]
//   The default compares with qw_qsa_attention. --reference compares with the host reference
//   instead, for a simulator whose exp2 and exp are the host's: that is much faster there.
//   --bench times the kernels of today and the compact ones at 4K, 32K and 64K, and compares
//   their output. It takes the measurement lock.
//   STBL_TEST_PART=I/N runs every Nth case from I on, so that N processes can share a slow run.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "metal/compute/benchmark_lock.h"
#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/kv_attention.h"
#include "models/qwen4_moe/metal/qsa_columns.h"
#include "models/qwen4_moe/metal/qsa_compact.h"
#include "models/qwen4_moe/metal/reference/dense_ref.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

#define REQUIRE(call) do { if (!(call)) throw std::runtime_error(std::string(#call) + " " + err.format()); } while (0)

constexpr uint64_t kGuard = 64;

DeviceSpan at(DeviceSpan span, uint64_t offset) { return {span.buffer, span.offset_bytes + offset}; }
uint8_t *bytes(DeviceSpan span) { return static_cast<uint8_t *>(span.buffer->contents()) + span.offset_bytes; }
template <class T> T *as(DeviceSpan span) { return reinterpret_cast<T *>(bytes(span)); }

float widen(uint16_t w) {
    const uint32_t bits = uint32_t{w} << 16;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

ModelShape production() {
    ModelShape s;
    s.hidden = 2048, s.heads = 16, s.kv_heads = 2, s.head_dim = 256, s.rotary_dim = 64;
    s.index_heads = 4, s.index_dim = 128, s.index_ratio = 4, s.index_budget = 2048;
    s.eps = 1e-6f, s.rope_theta = 1e7f;
    return s;
}

// The shape of the decoder's fixtures. Two groups of four fill its budget.
ModelShape small() {
    ModelShape s = production();
    s.heads = 4, s.head_dim = 32, s.rotary_dim = 16, s.index_heads = 2, s.index_dim = 32, s.index_budget = 8;
    return s;
}

enum class Scores { kRandom, kFirst, kLast, kOnePerBlock, kTied, kZeros, kRepeated };
constexpr Scores kPatterns[] = {Scores::kRandom,      Scores::kFirst, Scores::kLast,    Scores::kOnePerBlock,
                                Scores::kTied,        Scores::kZeros, Scores::kRepeated};

float score_of(Scores pattern, uint32_t group, uint32_t groups, uint32_t column) {
    switch (pattern) {
    case Scores::kRandom: return std::sin(float((group * 7933u + column * 977u) % 65521u)) * 100.0f;
    case Scores::kFirst: return -float(group);                             // few full blocks, and an empty last one
    case Scores::kLast: return float(group);                               // block 0 is not selected
    case Scores::kOnePerBlock: return group % 32 == (group / 32 + column) % 32 ? 1.0f : 0.0f;
    case Scores::kTied: return 1.5f;                                       // the lower groups win
    case Scores::kZeros: return group % 3 ? 0.0f : -0.0f;                  // both zeros rank the same
    case Scores::kRepeated: return float((group / 5 + column) % 31) - float(groups % 2);
    }
    return 0;
}

// What one way to attend left behind.
struct Result {
    std::vector<uint8_t> out, o;
    std::vector<uint32_t> counts;
    std::vector<std::vector<uint32_t>> blocks;
    std::vector<float> sums, closed;  // FP32 of the last column alone for the serial kernel
};

class Layer {
public:
    Layer(Dispatcher &dispatcher, const ModelShape &shape, uint64_t context, bool wide = false)
        : d(dispatcher), s(shape), qrow(uint64_t{s.heads} * s.head_dim), room(column_room(wide)) {
        view.context = context, view.wide = wide;
        REQUIRE(qsa_layout(s, context, step, err) && qsa_columns_layout(s, context, columns_, err, false, wide));
        REQUIRE(qsa_state_layout(s, context, state, err));
        view.state = make(state.total_bytes);
        view.scratch = make(columns_.total_bytes);
        view.out = make(uint64_t{room} * s.hidden * 2);
        view.weights.o = make(s.hidden * qrow * 2);
        workspace = make(compact_qsa_layout(s, room).total_bytes);
        blocks_workspace = make(std::max(kForwardWidth * parallel_qsa_column_bytes(s, step.max_entries),
                                         kForwardWidth * 16 + kv_parallel_bytes(s, std::max(step.max_entries, 514u))));
        fill(view.weights.o, s.hidden * qrow, 11, 0.05f);
        const uint64_t cached = context * s.kv_heads * s.head_dim;
        fill(at(view.state, state.keys), cached, 12, 1.0f);
        fill(at(view.state, state.values), cached, 13, 1.0f);
        queries(1.0f);
    }

    DeviceSpan make(uint64_t size) {
        auto &b = storage.emplace_back();
        REQUIRE(d.alloc_shared(size + 2 * kGuard, b, err));
        memset(b.contents(), 0x5a, size + 2 * kGuard);
        return {&b, kGuard};
    }

    static void fill(DeviceSpan span, uint64_t words, uint64_t seed, float scale) {
        // Repeat a pattern of a prime length: generating every word of a 64K cache takes too long.
        constexpr uint64_t kPeriod = 1048573;
        const auto src = make_dense_bf16_vec(std::min(words, kPeriod), seed, scale);
        for (uint64_t i = 0; i < words; i += kPeriod)
            memcpy(as<uint16_t>(span) + i, src.data(), std::min(words - i, kPeriod) * 2);
    }

    // Queries of this magnitude, and their gates, for a step and for columns.
    void queries(float scale) {
        q_ = make_dense_bf16_vec(room * qrow, 21, scale);
        raw_ = make_dense_bf16_vec(2 * room * qrow, 22, 1.0f);
    }

    const QsaLayout &scratch(bool columns) const { return columns ? columns_ : step; }
    uint64_t stride() const { return step.o - step.scores; }
    float *scores(bool columns, uint32_t column) { return as<float>(at(view.scratch, scratch(columns).scores + column * stride())); }

    void prepare(uint64_t first, uint32_t columns, const std::function<float(uint32_t, uint32_t, uint32_t)> &score) {
        view.position = first;
        memset(bytes(view.scratch), 0x5a, columns_.total_bytes);
        memset(bytes(view.out), 0x5a, uint64_t{room} * s.hidden * 2);
        memset(bytes(workspace), 0x5a, compact_qsa_layout(s, room).total_bytes);
        const auto &a = scratch(columns != 0);
        const uint32_t width = std::max(columns, 1u);
        memcpy(bytes(at(view.scratch, a.q)), q_.data(), width * qrow * 2);
        memcpy(bytes(at(view.scratch, a.qraw)), raw_.data(), 2 * width * qrow * 2);
        for (uint32_t c = 0; c < width; ++c) {
            const uint32_t groups = static_cast<uint32_t>((first + c + 1) / 4);
            if (qsa_selects(s, first + c))
                for (uint32_t g = 0; g < groups; ++g) scores(columns != 0, c)[g] = score(g, groups, c);
        }
    }

    GemvTiming run(const std::function<bool(CommandBatch &)> &encode) {
        CommandBatch batch;
        GemvTiming timing;
        REQUIRE(d.begin_batch(batch, err));
        REQUIRE(encode(batch));
        REQUIRE(d.commit(batch, err));
        REQUIRE(d.wait(batch, timing, err));
        return timing;
    }

    uint32_t *blocks(uint32_t columns, uint32_t c) {
        return as<uint32_t>(at(view.scratch, qsa_blocks_offset(step, columns != 0, c, view.wide)));
    }

    void collect(uint32_t columns, const uint32_t *counts, Result &r) {
        const uint32_t width = std::max(columns, 1u);
        r.out.assign(bytes(view.out), bytes(view.out) + uint64_t{width} * s.hidden * 2);
        const auto *o = bytes(at(view.scratch, scratch(columns != 0).o));
        r.o.assign(o, o + width * qrow * 2);
        r.counts.assign(counts, counts + width);
        r.blocks.clear();
        for (uint32_t c = 0; c < width; ++c) {
            const uint32_t *list = blocks(columns, c);
            r.blocks.emplace_back(list, list + counts[c] * kQsaBlockWords);
        }
    }

    void select(uint32_t columns, uint32_t *counts) {
        if (columns) REQUIRE(qsa_write_column_blocks(s, view, columns, counts, err));
        else REQUIRE(qsa_write_blocks(s, view, counts[0], err));
    }

    // qw_qsa_attention, which the other paths must match.
    Result serial(uint32_t columns, const uint32_t *counts) {
        run([&](CommandBatch &b) {
            return columns ? encode_qsa_attention_columns(d, b, s, view, columns, counts, err)
                           : encode_qsa_attention(d, b, s, view, counts[0], err);
        });
        Result r;
        collect(columns, counts, r);
        const auto *closed = as<float>(at(view.scratch, scratch(columns != 0).closed));
        for (uint32_t h = 0; h < s.heads; ++h) {
            const float *row = closed + uint64_t{h} * (s.head_dim + 1);
            r.sums.push_back(row[0]);
            r.closed.insert(r.closed.end(), row + 1, row + 1 + s.head_dim);
        }
        return r;
    }

    // The ordered host reference, with the gate and the output projection left out.
    Result reference(uint32_t columns, const uint32_t *counts) {
        Result r;
        collect(columns, counts, r);
        r.out.clear();
        r.o.clear();
        for (uint32_t c = 0; c < std::max(columns, 1u); ++c) {
            std::vector<int32_t> tokens;
            for (uint32_t e = 0; e < counts[c]; ++e) {
                const uint32_t *entry = r.blocks[c].data() + e * kQsaBlockWords;
                for (uint32_t i = 0; i < kQsaKeyBlock; ++i)
                    if (entry[1 + i / 32] >> (i % 32) & 1) tokens.push_back(static_cast<int32_t>(entry[0] * kQsaKeyBlock + i));
            }
            reference::AttentionTrace trace;
            std::vector<uint16_t> gate(qrow), o(qrow);
            for (uint32_t h = 0; h < s.heads; ++h)
                memcpy(gate.data() + uint64_t{h} * s.head_dim, raw_.data() + 2 * (c * qrow) + (2ull * h + 1) * s.head_dim, s.head_dim * 2);
            reference::qsa_attention(s, q_.data() + c * qrow, gate.data(), as<uint16_t>(at(view.state, state.keys)),
                                     as<uint16_t>(at(view.state, state.values)), tokens.data(), tokens.size(),
                                     static_cast<int64_t>(view.position + c), o.data(), &trace);
            r.sums.insert(r.sums.end(), trace.sum.begin(), trace.sum.end());
            r.closed.insert(r.closed.end(), trace.out.begin(), trace.out.end());
        }
        return r;
    }

    // counts: the host's selection, null for the device's.
    Result compact(uint32_t columns, const uint32_t *counts) {
        const uint32_t width = std::max(columns, 1u);
        run([&](CommandBatch &b) { return encode_compact_qsa(d, b, s, view, columns, counts, workspace, err); });
        uint32_t own[kWideWidth]{};
        if (!counts) {
            for (uint32_t c = 0; c < width; ++c) memset(blocks(columns, c), 0x33, size_t{step.max_entries} * kQsaBlockWords * 4);
            REQUIRE(read_compact_blocks(s, view, columns, workspace, own, err));
        }
        Result r;
        collect(columns, counts ? counts : own, r);
        const auto lay = compact_qsa_layout(s, width);
        const auto *sums = as<float>(at(workspace, lay.sums)), *closed = as<float>(at(workspace, lay.closed));
        r.sums.assign(sums, sums + width * s.heads);
        r.closed.assign(closed, closed + width * qrow);
        // Beyond the columns in use the workspace stays as it was.
        for (uint64_t i = lay.total_bytes; i < compact_qsa_layout(s, room).total_bytes; ++i)
            if (bytes(workspace)[i] != 0x5a) throw std::runtime_error("the workspace of an idle column changed");
        return r;
    }

    void guards() const {
        for (const auto &b : storage) {
            const auto *p = static_cast<const uint8_t *>(b.contents());
            for (uint64_t i = 0; i < kGuard; ++i)
                if (p[i] != 0x5a || p[b.bytes() - 1 - i] != 0x5a) throw std::runtime_error("a dispatch wrote outside its buffer");
        }
    }

    Dispatcher &d;
    const ModelShape s;
    const uint64_t qrow;
    const uint32_t room;  // columns of the scratch
    ComputeError err;
    std::deque<DeviceBuffer> storage;
    QsaLayout step, columns_;
    QsaStateLayout state;
    QsaView view;
    DeviceSpan workspace, blocks_workspace;
    std::vector<uint16_t> q_, raw_;
};

template <class T>
void same(const std::vector<T> &got, const T *want, size_t count, const std::string &what) {
    if (got.size() < count) throw std::runtime_error(what + ": too few values");
    for (size_t i = 0; i < count; ++i) {
        if (!memcmp(&got[i], want + i, sizeof(T))) continue;
        char text[160];
        snprintf(text, sizeof text, " differs first at %zu of %zu: %.9g, expected %.9g", i, count, double(got[i]), double(want[i]));
        throw std::runtime_error(what + text);
    }
}

// The gate of the host for a D of the device, where the host's exp is the device's.
std::vector<uint8_t> gated(const Layer &l, const std::vector<float> &closed) {
    std::vector<uint8_t> o(closed.size() * 2);
    for (size_t i = 0; i < closed.size(); ++i) {
        const size_t head = i / l.s.head_dim;
        const float gate = widen(l.raw_[(2 * head + 1) * l.s.head_dim + i % l.s.head_dim]);
        const float sig = 1.0f / (1.0f + std::exp(-gate));
        const uint16_t word = f32_to_bf16_rne(widen(f32_to_bf16_rne(closed[i])) * widen(f32_to_bf16_rne(sig)));
        memcpy(o.data() + 2 * i, &word, 2);
    }
    return o;
}

void compare(const Layer &l, const Result &got, const Result &want, const std::string &name) {
    if (got.counts != want.counts) throw std::runtime_error(name + ": the block counts differ");
    for (size_t c = 0; c < want.blocks.size(); ++c)
        same(got.blocks[c], want.blocks[c].data(), want.blocks[c].size(), name + ": block list of column " + std::to_string(c));
    // The serial kernel keeps these of its last column.
    const size_t sums = got.sums.size() - want.sums.size(), closed = got.closed.size() - want.closed.size();
    same(std::vector<float>(got.sums.begin() + sums, got.sums.end()), want.sums.data(), want.sums.size(), name + ": softmax sum");
    same(std::vector<float>(got.closed.begin() + closed, got.closed.end()), want.closed.data(), want.closed.size(), name + ": FP32 output");
    const auto o = want.o.empty() ? gated(l, want.closed) : want.o;
    same(got.o, o.data(), o.size(), name + ": gated output");
    if (!want.out.empty()) same(got.out, want.out.data(), want.out.size(), name + ": output");
}

struct Options {
    bool reference = false;
    unsigned part = 0, parts = 1;
    mutable unsigned cases = 0;

    bool skip() const { return cases++ % parts != part; }
};

// One forward: the selection of the host and that of the device must give the expected bits.
void check(Layer &l, const Options &opt, uint64_t first, uint32_t columns, const std::string &what,
           const std::function<float(uint32_t, uint32_t, uint32_t)> &score) {
    if (opt.skip()) return;
    const std::string name = what + ", first " + std::to_string(first) + ", columns " + std::to_string(columns);
    uint32_t counts[kWideWidth]{};
    l.prepare(first, columns, score);
    l.select(columns, counts);
    const Result want = opt.reference ? l.reference(columns, counts) : l.serial(columns, counts);
    l.prepare(first, columns, score);
    l.select(columns, counts);
    compare(l, l.compact(columns, counts), want, name + ", host selection");
    l.prepare(first, columns, score);
    compare(l, l.compact(columns, nullptr), want, name + ", device selection");
    l.guards();
}

void check(Layer &l, const Options &opt, uint64_t first, uint32_t columns, Scores pattern) {
    check(l, opt, first, columns, "pattern " + std::to_string(static_cast<int>(pattern)),
          [=](uint32_t g, uint32_t groups, uint32_t c) { return score_of(pattern, g, groups, c); });
}

// A draft's extensions attend to the anchor's selection and every position after it.
void extensions(Layer &l, const Options &opt, uint64_t anchor, Scores pattern) {
    for (uint32_t k = 1; k < kForwardWidth && anchor + k < l.view.context; ++k) {
        if (opt.skip()) continue;
        const auto prepare = [&](uint32_t &count) {
            l.prepare(anchor, 0, [=](uint32_t g, uint32_t groups, uint32_t c) { return score_of(pattern, g, groups, c); });
            l.select(0, &count);
            auto *list = l.blocks(0, 0);
            for (uint32_t i = 1; i <= k; ++i) {
                const uint32_t p = static_cast<uint32_t>(anchor) + i, bit = p % kQsaKeyBlock;
                if (!bit) {
                    const uint32_t entry[kQsaBlockWords] = {p / kQsaKeyBlock, 0, 0, 0, 0};
                    memcpy(list + count++ * kQsaBlockWords, entry, sizeof entry);
                }
                list[(count - 1) * kQsaBlockWords + 1 + bit / 32] |= 1u << (bit % 32);
            }
            l.view.position = anchor + k;
        };
        uint32_t count;
        prepare(count);
        const Result want = opt.reference ? l.reference(0, &count) : l.serial(0, &count);
        prepare(count);
        compare(l, l.compact(0, &count), want, "extension " + std::to_string(k) + " of " + std::to_string(anchor));
    }
    l.guards();
}

// A bad score empties its own column and no other.
void bad_scores(Layer &l, uint64_t first) {
    ComputeError err;
    const float bad[] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity()};
    for (uint32_t c = 0; c < 3; ++c) {
        const uint32_t groups = static_cast<uint32_t>((first + c + 1) / 4);
        l.prepare(first, 3, [&](uint32_t g, uint32_t, uint32_t column) {
            return column == c && g == (c == 0 ? 0 : c == 1 ? groups / 2 : groups - 1) ? bad[c] : float(g % 97);
        });
        l.run([&](CommandBatch &b) { return encode_compact_qsa(l.d, b, l.s, l.view, 3, nullptr, l.workspace, l.err); });
        const auto *n = as<uint32_t>(l.workspace);
        for (uint32_t i = 0; i < 3; ++i) REQUIRE(!n[i] == (i == c));
        const auto *o = as<uint16_t>(at(l.view.scratch, l.scratch(true).o + c * l.qrow * 2));
        REQUIRE(std::all_of(o, o + l.qrow, [](uint16_t w) { return !w; }));
        uint32_t counts[kForwardWidth];
        REQUIRE(!read_compact_blocks(l.s, l.view, 3, l.workspace, counts, err) && err.field == "scores");
    }
}

void refusals(Layer &l) {
    ComputeError err;
    uint32_t counts[kForwardWidth]{};
    l.prepare(300, 2, [](uint32_t g, uint32_t, uint32_t) { return float(g); });
    l.select(2, counts);
    const auto refused = [&](const QsaView &v, uint32_t columns, const uint32_t *n, DeviceSpan workspace, const char *field) {
        CommandBatch batch;
        REQUIRE(l.d.begin_batch(batch, err));
        if (encode_compact_qsa(l.d, batch, l.s, v, columns, n, workspace, err) || err.field != field || batch.dispatches())
            throw std::runtime_error("expected a refusal with field " + std::string(field) + ", got " + err.format());
    };
    refused(l.view, kForwardWidth + 1, nullptr, l.workspace, "columns");
    refused(l.view, 2, nullptr, at(l.workspace, 8), "workspace");
    refused(l.view, 2, nullptr, {}, "workspace");
    refused(l.view, 2, nullptr, l.view.scratch, "overlap");
    refused(l.view, 2, nullptr, l.view.state, "overlap");
    QsaView v = l.view;
    v.position = v.context;
    refused(v, 2, nullptr, l.workspace, "columns");
    v = l.view;
    v.out = l.view.scratch;
    refused(v, 2, nullptr, l.workspace, "overlap");
    uint32_t none[kForwardWidth]{};
    refused(l.view, 2, none, l.workspace, "entries");
    l.blocks(2, 1)[(counts[1] - 1) * kQsaBlockWords] = 400;
    refused(l.view, 2, counts, l.workspace, "entries");
}

// qw_compact_scores against one dispatch of qw_idx_scores a column.
void index_scores(Layer &l, uint64_t first, uint32_t columns, float scale) {
    ComputeError err;
    const ModelShape &s = l.s;
    const uint64_t groups = (first + columns) / 4, stride = ((first + columns) / 4 + 4) / 4 * 16;
    const DeviceSpan iq = l.make(uint64_t{columns} * s.index_heads * s.index_dim * 2), pooled = l.make(groups * s.index_dim * 2);
    const DeviceSpan want = l.make(columns * stride), got = l.make(columns * stride);
    Layer::fill(iq, uint64_t{columns} * s.index_heads * s.index_dim, 31, scale);
    Layer::fill(pooled, groups * s.index_dim, 32, scale);
    const struct {
        uint32_t heads, dim;
        float scale;
    } params{s.index_heads, s.index_dim, 1.0f / std::sqrt(static_cast<float>(s.index_dim))};
    l.run([&](CommandBatch &b) {
        for (uint32_t c = 0; c < columns; ++c) {
            if (!qsa_selects(s, first + c)) continue;
            const uint32_t n = static_cast<uint32_t>((first + c + 1) / 4);
            const uint64_t row = uint64_t{s.index_heads} * s.index_dim * 2;
            const KernelBuffer args[] = {kernel_arg(at(iq, c * row), row, false), kernel_arg(pooled, uint64_t{n} * s.index_dim * 2, false),
                                         kernel_arg(at(want, c * stride), uint64_t{n} * 4, true)};
            if (!l.d.encode_kernel(b, kQwen4Library, "qw_idx_scores", args, 3, &params, sizeof params, {n, 32}, l.err)) return false;
        }
        return encode_compact_scores(l.d, b, s, first, columns, iq, pooled, got, stride, l.err);
    });
    const std::vector<float> values(as<float>(got), as<float>(got) + columns * stride / 4);
    same(values, as<float>(want), values.size(), "index scores, first " + std::to_string(first) + ", columns " + std::to_string(columns));
    l.guards();
    for (int i = 0; i < 4; ++i) l.storage.pop_back();
}

void correctness(Dispatcher &d, const Options &opt) {
    {
        Layer l(d, small(), 300);
        for (uint64_t first : {0, 1, 5, 7, 10, 11, 12, 120, 126, 127, 250, 255})
            for (uint32_t columns = 0; columns <= kForwardWidth; ++columns)
                for (Scores pattern : kPatterns) check(l, opt, first, columns, pattern);
        for (uint64_t anchor : {0, 3, 9, 10, 11, 12, 124, 127, 255}) extensions(l, opt, anchor, Scores::kRandom);
        for (uint32_t columns = 1; columns <= kForwardWidth; ++columns) index_scores(l, 9, columns, 1.0f);
        // Products that underflow leave sums of either zero, and the steps between the blocks must keep the sign.
        l.queries(30.0f);
        const DeviceSpan values = at(l.view.state, l.state.values);
        const uint64_t words = l.view.context * l.s.kv_heads * l.s.head_dim;
        for (bool zeros : {false, true}) {
            Layer::fill(values, words, 14, 1e-38f);
            // Negative zeros and the smallest negative BF16 word.
            for (uint64_t i = 0; zeros && i < words; ++i) as<uint16_t>(values)[i] = 0x8000u | (as<uint16_t>(values)[i] & 1u);
            for (uint64_t first : {2, 9, 126, 127, 128, 131, 254})
                for (Scores pattern : kPatterns) check(l, opt, first, kForwardWidth, pattern);
        }
        Layer wide(d, small(), 300, true);
        for (uint64_t first : {0, 7, 10, 12, 120, 127, 250})
            for (uint32_t columns : {9u, kWideWidth})
                for (Scores pattern : kPatterns) check(wide, opt, first, columns, pattern);
        for (uint32_t columns : {9u, kWideWidth}) index_scores(wide, 9, columns, 1.0f);
        std::cout << "PASS compact QSA, small shape" << std::endl;
    }
    {
        // The tiles of a layer-wise prefill around the index budget, and where the selection is scattered.
        Layer wide(d, production(), 8192, true);
        for (uint64_t first : {2040, 4096, 8176}) check(wide, opt, first, kWideWidth, Scores::kRandom);
        std::cout << "PASS sixteen positions at once" << std::endl;
    }
    Layer l(d, production(), 65552);
    refusals(l);
    bad_scores(l, 4096);
    bad_scores(l, 65000);
    std::cout << "PASS refusals and scores that are not finite" << std::endl;

    // Lists without a selection, then the first positions that select, each tail of a group and
    // both sides of the ends of a block, of the old device selector and of a 64K context.
    for (uint64_t first : {0, 1, 2, 130, 2040, 2047}) check(l, opt, first, kForwardWidth, Scores::kRandom);
    for (uint32_t columns = 0; columns <= kForwardWidth; ++columns) check(l, opt, 2050, columns, Scores::kRandom);
    std::cout << "PASS lengths around the index budget" << std::endl;
    for (uint64_t first : {4093, 32764, 65528}) {
        for (Scores pattern : kPatterns) check(l, opt, first, kForwardWidth, pattern);
        std::cout << "PASS every pattern of scores, first " << first << std::endl;
    }
    for (uint32_t columns = 0; columns < kForwardWidth; ++columns) check(l, opt, 32767, columns, Scores::kRandom);
    for (uint64_t first : {4095, 8191, 32767, 32768, 65535}) check(l, opt, first, 0, Scores::kFirst);
    for (uint64_t anchor : {2050, 4094, 32764, 65535}) extensions(l, opt, anchor, anchor == 32764 ? Scores::kFirst : Scores::kOnePerBlock);
    std::cout << "PASS widths and draft extensions" << std::endl;

    // Zero queries tie every logit. Large ones leave one probability, and the running maximum
    // then drives the sums of earlier blocks to zero. Tiny ones give subnormal products.
    for (float scale : {0.0f, 1e-20f, 30.0f, 3e4f, 1e18f}) {
        l.queries(scale);
        check(l, opt, 32765, 3, Scores::kOnePerBlock);
        check(l, opt, 2046, 3, Scores::kRandom);
    }
    l.queries(1.0f);
    std::cout << "PASS equal, large and tiny logits" << std::endl;
    for (const auto &[first, columns] : {std::pair<uint64_t, uint32_t>{2046, 8}, {2051, 1}, {4093, 3}, {32765, 6}, {65535, 8}})
        index_scores(l, first, columns, first == 4093 ? 1e-19f : 1.0f);
    std::cout << "PASS index scores" << std::endl;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Times of whole batches after the front: the selection, the attention and the output projection.
void benchmark(Dispatcher &d, uint32_t rounds) {
    ComputeError err;
    Layer l(d, production(), 65552);
    const bool by_block = supports_parallel_qsa(d, l.s);
    std::printf("device %s, %u rounds, medians in ms\n", d.device_caps().name.c_str(), rounds);
    if (!by_block) std::printf("the kernels by block do not run here, so the serial kernel stands for today's path\n");
    std::printf("%-8s %-10s %7s | %9s %9s %9s | %9s %9s | %7s\n", "first", "selection", "columns", "old gpu", "old host", "old wall",
                "new gpu", "new wall", "gpu x");
    const auto clock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (uint64_t first : {4096, 32000, 65400}) {
        for (Scores pattern : {Scores::kRandom, Scores::kLast}) {
            for (uint32_t columns : {0u, 1u, 2u, 4u, 6u, 8u}) {
                const uint32_t width = std::max(columns, 1u);
                const bool device = by_block && parallel_qsa_position(first + width - 1);
                std::vector<double> old_gpu, old_host, old_wall, new_gpu, new_wall;
                std::vector<uint8_t> expected;
                l.prepare(first, columns, [=](uint32_t g, uint32_t groups, uint32_t c) { return score_of(pattern, g, groups, c); });
                for (uint32_t r = 0; r < rounds + 2; ++r) {
                    const bool keep = r >= 2;  // the first rounds fault pages in
                    uint32_t counts[kForwardWidth]{};
                    const double t0 = clock();
                    if (!device) l.select(columns, counts);
                    const double t1 = clock();
                    const auto old = l.run([&](CommandBatch &b) {
                        if (device)
                            return columns ? encode_parallel_qsa_columns(d, b, l.s, l.view, columns, l.blocks_workspace, l.err)
                                           : encode_parallel_qsa(d, b, l.s, l.view, l.blocks_workspace, l.err);
                        if (by_block) return encode_resident_qsa(d, b, l.s, l.view, columns, counts, l.blocks_workspace, l.err);
                        return columns ? encode_qsa_attention_columns(d, b, l.s, l.view, columns, counts, l.err)
                                       : encode_qsa_attention(d, b, l.s, l.view, counts[0], l.err);
                    });
                    const double t2 = clock();
                    const auto *out = bytes(l.view.out);
                    expected.assign(out, out + uint64_t{width} * l.s.hidden * 2);
                    memset(bytes(l.view.out), 0x5a, expected.size());
                    const double t3 = clock();
                    const auto now = l.run([&](CommandBatch &b) {
                        return encode_compact_qsa(d, b, l.s, l.view, columns, nullptr, l.workspace, l.err);
                    });
                    const double t4 = clock();
                    if (memcmp(out, expected.data(), expected.size()))
                        throw std::runtime_error("the output differs: first " + std::to_string(first) + ", columns " +
                                                 std::to_string(columns) + ", pattern " + std::to_string(static_cast<int>(pattern)));
                    if (!keep) continue;
                    old_gpu.push_back(old.gpu_seconds * 1e3), old_host.push_back(t1 - t0), old_wall.push_back(t2 - t0);
                    new_gpu.push_back(now.gpu_seconds * 1e3), new_wall.push_back(t4 - t3);
                }
                std::printf("%-8llu %-10s %7u | %9.3f %9.3f %9.3f | %9.3f %9.3f | %7.2f\n", static_cast<unsigned long long>(first),
                            pattern == Scores::kRandom ? "scattered" : "recent", columns, median(old_gpu), median(old_host),
                            median(old_wall), median(new_gpu), median(new_wall), median(old_gpu) / median(new_gpu));
                std::fflush(stdout);
            }
        }
    }
    // A draft extension takes the anchor's list. The draft layer runs the serial kernel today.
    std::printf("\ndraft extension (serial kernel against compact, both with the host's list)\n");
    for (uint64_t first : {4097, 65401}) {
        uint32_t count;
        l.prepare(first, 0, [](uint32_t g, uint32_t groups, uint32_t c) { return score_of(Scores::kRandom, g, groups, c); });
        l.select(0, &count);
        std::vector<double> old_gpu, new_gpu;
        for (uint32_t r = 0; r < rounds + 2; ++r) {
            const auto old = l.run([&](CommandBatch &b) { return encode_qsa_attention(d, b, l.s, l.view, count, l.err); });
            const std::vector<uint8_t> expected(bytes(l.view.out), bytes(l.view.out) + l.s.hidden * 2);
            memset(bytes(l.view.out), 0x5a, expected.size());
            const auto now = l.run([&](CommandBatch &b) { return encode_compact_qsa(d, b, l.s, l.view, 0, &count, l.workspace, l.err); });
            if (memcmp(bytes(l.view.out), expected.data(), expected.size())) throw std::runtime_error("the draft extension's output differs");
            if (r >= 2) old_gpu.push_back(old.gpu_seconds * 1e3), new_gpu.push_back(now.gpu_seconds * 1e3);
        }
        std::printf("%-8llu %9.3f %9.3f  x %.2f\n", static_cast<unsigned long long>(first), median(old_gpu), median(new_gpu),
                    median(old_gpu) / median(new_gpu));
    }
    std::printf("\nindex scores\n%-8s %7s %9s %9s\n", "first", "columns", "old gpu", "new gpu");
    const ModelShape &s = l.s;
    const uint64_t row = uint64_t{s.index_heads} * s.index_dim * 2, stride = 65552;
    const DeviceSpan iq = l.make(kForwardWidth * row), pooled = l.make(65552 / 4 * uint64_t{s.index_dim} * 2), scores = l.make(kForwardWidth * stride);
    Layer::fill(iq, kForwardWidth * row / 2, 31, 1.0f);
    Layer::fill(pooled, 65552 / 4 * uint64_t{s.index_dim}, 32, 1.0f);
    for (uint64_t first : {4096, 32000, 65400}) {
        for (uint32_t columns : {1u, 2u, 4u, 6u, 8u}) {
            std::vector<double> old_gpu, new_gpu;
            const struct {
                uint32_t heads, dim;
                float scale;
            } params{s.index_heads, s.index_dim, 1.0f / std::sqrt(static_cast<float>(s.index_dim))};
            for (uint32_t r = 0; r < rounds + 2; ++r) {
                const auto old = l.run([&](CommandBatch &b) {
                    for (uint32_t c = 0; c < columns; ++c) {
                        const uint32_t n = static_cast<uint32_t>((first + c + 1) / 4);
                        const KernelBuffer args[] = {kernel_arg(at(iq, c * row), row, false),
                                                     kernel_arg(pooled, uint64_t{n} * s.index_dim * 2, false),
                                                     kernel_arg(at(scores, c * stride), uint64_t{n} * 4, true)};
                        if (!d.encode_kernel(b, kQwen4Library, "qw_idx_scores", args, 3, &params, sizeof params, {n, 32}, l.err)) return false;
                    }
                    return true;
                });
                const auto now = l.run([&](CommandBatch &b) {
                    return encode_compact_scores(d, b, s, first, columns, iq, pooled, scores, stride, l.err);
                });
                if (r >= 2) old_gpu.push_back(old.gpu_seconds * 1e3), new_gpu.push_back(now.gpu_seconds * 1e3);
            }
            std::printf("%-8llu %7u %9.3f %9.3f\n", static_cast<unsigned long long>(first), columns, median(old_gpu), median(new_gpu));
        }
    }
    l.guards();
}

}  // namespace

int main(int argc, char **argv) try {
    const std::string mode = argc > 6 ? argv[6] : "";
    if (argc < 6 || argc > 8 || (!mode.empty() && mode != "--reference" && mode != "--bench") || (argc == 8 && mode != "--bench")) {
        std::cerr << "usage: test_compact_qsa KERNELS DENSE QWEN4 COLUMNS COMPACT [--reference | --bench [ROUNDS]]\n";
        return 2;
    }
    const int rounds = argc == 8 ? std::atoi(argv[7]) : 15;
    if (rounds < 1) throw std::runtime_error("ROUNDS must be at least 1");
    ComputeError err;
    std::unique_ptr<Dispatcher> d;
    REQUIRE(Dispatcher::create(argv[1], "", d, err));
    REQUIRE(load_decode_libraries(*d, argv[2], argv[3], err));
    REQUIRE(d->load_library(kColumnsLibrary, argv[4], err));
    REQUIRE(!supports_compact_qsa(*d, production()));
    REQUIRE(d->load_library(kCompactLibrary, argv[5], err));
    if (!supports_compact_qsa(*d, production()) || !supports_compact_qsa(*d, small()))
        throw std::runtime_error("the compact kernels do not support this device: " + d->device_caps().name);
    ModelShape wide = production();
    wide.index_budget = 4096;
    REQUIRE(!supports_compact_qsa(*d, wide));
    if (mode == "--bench") {
        stbl::metal::BenchmarkLock lock;
        if (!lock.acquire()) return 1;
        benchmark(*d, static_cast<uint32_t>(rounds));
        std::cout << "PASS the output of every timed case has the same bits\n";
        return 0;
    }
    Options opt;
    opt.reference = mode == "--reference";
    if (const char *part = std::getenv("STBL_TEST_PART"); part && *part)
        if (std::sscanf(part, "%u/%u", &opt.part, &opt.parts) != 2 || opt.part >= opt.parts) throw std::runtime_error("STBL_TEST_PART must be I/N");
    correctness(*d, opt);
    std::cout << "PASS compact QSA, " << opt.cases << " cases\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << "\n";
    return 1;
}
