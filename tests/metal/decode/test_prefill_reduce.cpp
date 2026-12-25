// The CPU build runs the shader against the ordered reference. The device
// build compares to the two original kernels so both use the same Metal exp.
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/prefill_reduce.h"

#ifndef STBL_PREFILL_REDUCE_DEVICE
namespace shader {
#include "models/qwen4_moe/metal/kernels_qwen4_prefill_reduce.metal"
}  // namespace shader
#undef device
#undef kernel
#undef constant
#endif

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

using Words = std::vector<uint16_t>;
struct Case {
    ModelShape s;
    PrefillStorage storage;
    struct { uint64_t bytes, ranks, gate, shared, out; } span{};
    std::vector<RouteSelection> routes;
    Words data;
    uint32_t first, end;

    Case(uint32_t dim, uint32_t top_k, uint32_t start, uint32_t n, bool packed)
        : first(start), end(start + n) {
        s.hidden = dim;
        s.inter = 512;
        s.top_k = top_k;
        storage.capacity = end + 1;
        storage.down_offset = packed ? 0 : 6 * s.inter;
        storage.rank_stride = storage.down_offset + 2 * dim;
        span.gate = 16;
        span.shared = span.gate + storage.capacity * kSharedGateRows * 2;
        span.out = span.shared + storage.capacity * dim * 2;
        span.ranks = span.out + storage.capacity * dim * 2;
        span.bytes = span.ranks + storage.capacity * s.top_k * storage.rank_stride;
        data.assign(span.bytes / 2, 0xa5a5);
        routes.resize(end);
        for (uint32_t i = 0; i < end; ++i) {
            auto &route = routes[i];
            route.top_k = top_k;
            data[gate(i)] = f32_to_bf16_rne((int(i % 23) - 11) * 0.375f);
            for (uint32_t j = 0; j < dim; ++j)
                data[shared(i) + j] = f32_to_bf16_rne((int((17 * i + 3 * j) % 37) - 18) * 0.125f);
            for (uint32_t t = 0; t < top_k; ++t) {
                route.weights[t] = (int((47 * i + 13 * t) % 71) - 29) / 23.0f;
                for (uint32_t j = 0; j < dim; ++j) {
                    const int value = int((i * 11 + j * 31 + t * 73) % 241) - 120;
                    data[down(i, t) + j] = f32_to_bf16_rne(value / 17.0f);
                }
            }
        }
        if (top_k == 8) {
            // Rank four loses its unit in lane zero. A linear sum would keep it.
            const float values[] = {16777216.f, -16777216.f, 1, 0, 1, 0, 0, 0};
            for (uint32_t t = 0; t < top_k; ++t) {
                routes[first].weights[t] = 1;
                data[down(first, t)] = f32_to_bf16_rne(values[t]);
            }
            data[shared(first)] = 0;
        }
        if (n > 1) {
            // Halfway between BF16 values with an even and an odd low bit.
            routes[first + 1].weights[0] = 1.00390625f;
            if (top_k > 1) routes[first + 1].weights[1] = -1.01171875f;
            data[shared(first + 1)] = 0x8000;
        }
    }

    size_t gate(uint32_t i) const { return span.gate / 2 + i * kSharedGateRows; }
    size_t shared(uint32_t i) const { return span.shared / 2 + i * s.hidden; }
    size_t out(uint32_t i) const { return span.out / 2 + i * s.hidden; }
    size_t down(uint32_t i, uint32_t t) const {
        return (span.ranks + storage.down_offset + (i * s.top_k + t) * storage.rank_stride) / 2;
    }

    PrefillReduceView view() const { return {s, storage, routes, first, end, span.ranks, span.gate, span.shared, span.out}; }

    PrefillReducePlan plan() const {
        ComputeError err;
        PrefillReducePlan p;
        if (!plan_prefill_reduce(view(), 1, span.bytes, p, err)) throw std::runtime_error(err.format());
        require(p.down.offset_bytes == 2 * down(first, 0) &&
                p.down.offset_bytes + p.down.length_bytes == 2 * (down(end - 1, s.top_k - 1) + s.hidden) &&
                p.gate.length_bytes == 2 * (gate(end) - gate(first)) &&
                p.shared.length_bytes == 2 * (shared(end) - shared(first)) &&
                p.out.length_bytes == 2 * (out(end) - out(first)), "wrong bound range");
        return p;
    }
};

void guards() {
    const Case base(512, 8, 64, 64, false);
    auto high = base;
    for (auto *field : {&high.span.bytes, &high.span.ranks, &high.span.gate, &high.span.shared, &high.span.out})
        *field += 1ull << 32;
    require(high.plan().out.offset_bytes == (1ull << 32) + base.plan().out.offset_bytes, "truncated a span offset");
    const auto reject = [&](const char *field, const auto &change) {
        auto c = base;
        change(c);
        ComputeError err;
        PrefillReducePlan p;
        require(!plan_prefill_reduce(c.view(), 1, c.span.bytes, p, err) && err.field == field,
                std::string("expected refusal for ") + field + ", got " + err.format());
    };
    reject("rows", [](auto &c) { c.first = c.end; });
    reject("rows", [](auto &c) { --c.first; });
    reject("rows", [](auto &c) { c.routes.pop_back(); });
    reject("rows", [](auto &c) { c.storage.capacity = c.end - 1; });
    reject("shape", [](auto &c) { c.s.top_k = 9; });
    reject("shape", [](auto &c) { c.s.hidden = 0; });
    reject("grid", [](auto &c) { c.s.hidden = 1u << 26; });
    reject("top_k", [](auto &c) { --c.routes.back().top_k; });
    reject("weights", [](auto &c) { c.routes.back().weights[7] = std::numeric_limits<float>::infinity(); });
    reject("weights", [](auto &c) { c.routes.back().weights[7] = std::numeric_limits<float>::quiet_NaN(); });
    reject("stride", [](auto &c) { ++c.storage.down_offset; });
    reject("stride", [](auto &c) {
        c.storage.rank_stride = 1ull << 61;
        c.storage.down_offset = c.storage.rank_stride - 2 * c.s.hidden;
    });
    reject("ranks", [](auto &c) { --c.span.bytes; });
    reject("gate", [](auto &c) { c.span.gate = UINT64_MAX - 3; });
    reject("shared", [](auto &c) { c.span.shared += 2; });
    reject("out", [](auto &c) { c.span.out = c.span.bytes; });
    reject("overlap", [](auto &c) { c.span.out = c.span.ranks - (c.storage.capacity - 1) * c.s.hidden * 2; });
    reject("overlap", [](auto &c) { c.span.shared = c.span.gate; });
    reject("overlap", [](auto &c) { c.span.out = c.span.gate; });
    reject("overlap", [](auto &c) { c.span.out = c.span.shared; });
}

#ifndef STBL_PREFILL_REDUCE_DEVICE
Words simulate(const Case &c, const PrefillReducePlan &p) {
    // Give each argument its own allocation so ASan can detect a read beyond
    // the declared range even if the next field is still inside the span.
    const auto copy = [&](BufferSlice slice) {
        auto first = c.data.begin() + slice.offset_bytes / 2;
        return Words(first, first + slice.length_bytes / 2);
    };
    const Words down = copy(p.down), gate = copy(p.gate), shared = copy(p.shared);
    Words out = copy(p.out);
    shader::PrefillReduceParams params;
    static_assert(sizeof params == sizeof p.params);
    std::memcpy(&params, &p.params, sizeof params);
    for (uint32_t tid = 0; tid < p.grid.groups * p.grid.threads_per_group; ++tid)
        shader::qw_prefill_reduce(down.data(), gate.data(), shared.data(), out.data(), params, tid);
    Words data = c.data;
    std::copy(out.begin(), out.end(), data.begin() + p.out.offset_bytes / 2);
    return data;
}

void compare(const Case &c) {
    auto p = c.plan();
    Words expected = c.data, sum(c.s.hidden);
    for (auto i = c.first; i < c.end; ++i) {
        weighted_sum_bf16_ref(c.data.data() + c.down(i, 0), c.storage.rank_stride / 2, c.s.top_k, c.s.hidden,
                              c.routes[i].weights, sum.data(), nullptr, nullptr, 0);
        moe_combine_ref(c.data[c.gate(i)], c.data.data() + c.shared(i), sum.data(), c.s.hidden,
                        expected.data() + c.out(i), nullptr, nullptr);
    }
    require(simulate(c, p) == expected, "shader differs from ordered reference or clobbered a guard");
    if (c.s.top_k == 8 && c.end - c.first == 64) {
        p.params.weights[7] = -4;
        require(simulate(c, p) != expected, "missed a changed rank");
        p.params.weights[7] = 1;
        --p.params.rows;
        require(simulate(c, p) != expected, "missed a dropped tail");
    }
}
#else
std::unique_ptr<Dispatcher> dispatcher;

bool encode_rows(CommandBatch &batch, const DeviceBuffer &span, const Case &c, ComputeError &err) {
    auto v = c.view();
    for (; v.first < c.end; v.first += kPrefillReduceRows) {
        v.end = std::min(c.end, v.first + kPrefillReduceRows);
        if (!encode_prefill_reduce(*dispatcher, batch, span, v, err)) return false;
    }
    return true;
}

void refuse_batch() {
    Case c(66, 8, 3, 65, false);
    DeviceBuffer span;
    ComputeError err;
    auto &d = *dispatcher;
    if (!d.alloc_shared(c.span.bytes, span, err)) throw std::runtime_error(err.format());
    std::memcpy(span.contents(), c.data.data(), c.span.bytes);
    {
        CommandBatch batch;
        if (!d.begin_batch(batch, err)) throw std::runtime_error(err.format());
        c.routes.back().top_k = 0;
        require(!encode_rows(batch, span, c, err) && err.field == "top_k" && batch.dispatches() == 1,
                "expected the tail to fail after one valid dispatch");
        c.routes.back().top_k = c.s.top_k;
    }
    require(!std::memcmp(span.contents(), c.data.data(), c.span.bytes), "abandoned batch wrote its first rows");

    // Hold only the tail in flight. The second dispatch must participate in
    // the commit ledger, and refusal must leave the first 64 rows untouched.
    auto tail = c.view();
    tail.first = tail.end - 1;
    CommandBatch busy, batch;
    if (!d.begin_batch(busy, err) || !encode_prefill_reduce(d, busy, span, tail, err) || !d.commit(busy, err) ||
        !d.begin_batch(batch, err) || !encode_rows(batch, span, c, err)) throw std::runtime_error(err.format());
    require(batch.dispatches() == 2 && !d.commit(batch, err) && err.field == "in_flight" && !batch.in_flight(),
            "expected overlapping tail to refuse the whole submission");
    GemvTiming timing;
    if (!d.wait(busy, timing, err)) throw std::runtime_error(err.format());
    require(!std::memcmp(span.contents(), c.data.data(), 2 * c.out(tail.first)), "refused batch wrote its first rows");
}

void compare(const Case &c) {
    auto &d = *dispatcher;
    ComputeError err;
    DeviceBuffer span, sums;
    const uint64_t vec = c.s.hidden * 2;
    if (!d.alloc_shared(c.span.bytes, span, err) || !d.alloc_shared(c.end * vec, sums, err))
        throw std::runtime_error(err.format());
    const auto run = [&](bool fused) {
        std::memcpy(span.contents(), c.data.data(), c.span.bytes);
        CommandBatch batch;
        if (!d.begin_batch(batch, err)) throw std::runtime_error(err.format());
        if (fused) {
            if (!encode_rows(batch, span, c, err)) throw std::runtime_error(err.format());
        } else {
            for (auto i = c.first; i < c.end; ++i) {
                WeightedSumView sum;
                sum.dim = c.s.hidden;
                sum.count = c.s.top_k;
                std::copy_n(c.routes[i].weights, sum.count, sum.weights);
                sum.input_stride_elems = c.storage.rank_stride / 2;
                sum.inputs_bf16 = span.slice(2 * c.down(i, 0), (sum.count - 1) * c.storage.rank_stride + vec);
                sum.sum_bf16 = sums.slice(i * vec, vec);
                if (!d.encode_weighted_sum(batch, sum, {&span, &sums, nullptr, nullptr}, err))
                    throw std::runtime_error(err.format());
            }
            for (auto i = c.first; i < c.end; ++i) {
                CombineView mix;
                mix.dim = c.s.hidden;
                mix.gate_bf16 = span.slice(2 * c.gate(i), 2);
                mix.shared_bf16 = span.slice(2 * c.shared(i), vec);
                mix.routed_bf16 = sums.slice(i * vec, vec);
                mix.out_bf16 = span.slice(2 * c.out(i), vec);
                if (!d.encode_combine(batch, mix, {&span, &span, &sums, &span, nullptr, nullptr}, err))
                    throw std::runtime_error(err.format());
            }
        }
        GemvTiming timing;
        if (!d.commit(batch, err) || !d.wait(batch, timing, err)) throw std::runtime_error(err.format());
        const uint32_t rows = c.end - c.first;
        require(timing.dispatches == (fused ? (rows + 63) / 64 : 2 * rows), "wrong dispatch count");
        const auto *words = static_cast<uint16_t *>(span.contents());
        return Words(words, words + c.data.size());
    };
    const Words expected = run(false);
    require(run(true) == expected, "fused dispatch differs from split kernels or clobbered a guard");
}
#endif

}  // namespace

int main(int argc, char **argv) try {
#ifdef STBL_PREFILL_REDUCE_DEVICE
    require(argc == 3, "expected kernels.metal and kernels_qwen4_prefill_reduce.metal");
    ComputeError err;
    if (!Dispatcher::create(argv[1], "", dispatcher, err) ||
        !dispatcher->load_library(kPrefillReduceLibrary, argv[2], err)) throw std::runtime_error(err.format());
    refuse_batch();
#else
    (void)argc;
    (void)argv;
#endif
    guards();
    for (bool packed : {false, true}) {
        // Even dimensions preserve four-byte offsets. A partial grid group
        // must leave the following output row and every other field alone.
        for (uint32_t n = 1; n <= 64; ++n) compare(Case(66, (n - 1) % 8 + 1, 3, n, packed));
        for (uint32_t n : {1u, 63u, 64u}) compare(Case(2048, 8, 64, n, packed));
#ifdef STBL_PREFILL_REDUCE_DEVICE
        // Each dispatch needs its own weights and offsets even when the last
        // argument block declares a single row.
        for (uint32_t n : {65u, 129u, 512u}) compare(Case(66, 8, 3, n, packed));
#endif
    }
    std::cout << "PASS prefill reduction, both layouts, 1..64 rows, 1..8 ranks and range checks\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
