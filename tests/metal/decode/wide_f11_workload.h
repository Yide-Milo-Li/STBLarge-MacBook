#pragma once

// Freeze all jobs before allocating weights. No new input is read between A and B.
#include <sys/stat.h>

#include <array>
#include <bitset>
#include <fstream>
#include <optional>

#include "metal/cache/route_trace.h"
#include "models/qwen4_moe/metal/wide_f11/wide_f11_replay.h"
#include "wide_f11_leases.h"

namespace stbl::models::qwen4_moe::metal::replay {

struct Job {
    uint16_t column, id;
    uint8_t rank;
};

struct Submission {
    uint32_t start, rows, layer, first, count;
};

struct PoolTrace {
    static constexpr uint32_t max_jobs = 1 << 23, max_batches = 1 << 19, max_span = 1024;
    static constexpr uint32_t max_production_span = 2048;  // batch SwiGLU fits 1,080 rows in 64 MiB
    static constexpr uint32_t max_pool = kQwen4RoutedShape.num_experts;
    uint32_t pool, seed, top_k, span = 0;
    bool packed = true;
    Costs prices[4];
    std::vector<Job> jobs;
    std::vector<Submission> batches;
    uint32_t runs = 0;
    Record workload;
    LeaseStats leases;
    uint32_t route_crc = 0, version = 0, layers = 0, experts = 0;
    uint64_t prefill = 0, decode = 0;
    const char *source = nullptr, *provenance = "batches=modeled";

    // All IDs of a layer have distinct weights. Different layers may wrap
    // onto the same synthetic pool. The logical ID stays in the view.
    uint32_t slot(uint32_t layer, uint32_t id) const {
        return (uint64_t{seed} + layer + id) % pool;
    }

    explicit PoolTrace(const char *path, const char *routes) {
        std::ifstream in(path);
        if ((in >> std::ws).peek() == 'p') {
            std::string tag;
            in.width(14);
            check(routes && (in >> tag) && tag == "production-v1", "expected production routes");
            leases.capacity = read(in, 1024 * max_pool);
            leases.pool = read(in, max_pool, 0);
            leases.pinned_routes = read(in, 1024 * max_pool);
            leases.requested = read(in, 1, 0);
            packed = read(in, 1, 0);
            route_crc = read(in, UINT32_MAX, 0);
        }
        pool = read(in, max_pool);
        seed = read(in, UINT32_MAX, 0);
        const auto width = read(in, leases.capacity ? max_production_span : max_span, 0);
        for (auto &row : prices) {
            for (auto &price : row) price = read(in, INT32_MAX, 0);
            const bool empty = std::all_of(row.begin(), row.end(), [](auto n) { return !n; });
            check(empty || std::all_of(row.begin(), row.begin() + 8, [](auto n) { return n; }), "partial pool costs");
        }
        check(bool(routes) == bool(width), "wrong pool source");
        if (routes) from_routes(routes, width);
        else from_counts(in);
        check((in >> std::ws).eof() && !batches.empty(), "trailing or empty pool workload");
    }

private:
    static uint32_t read(std::istream &in, uint32_t upper, uint32_t lower = 1) {
        uint64_t v;
        const int c = (in >> std::ws).peek();
        check(c >= '0' && c <= '9' && (in >> v) && v >= lower && v <= upper, "invalid pool workload");
        return static_cast<uint32_t>(v);
    }

    void submit(uint32_t base, uint32_t rows, uint32_t layer) {
        const uint32_t first = batches.empty() ? 0 : batches.back().first + batches.back().count;
        const uint32_t count = static_cast<uint32_t>(jobs.size()) - first;
        check(count && count <= kForwardWidth * top_k && batches.size() < max_batches, "invalid pool batch");
        batches.push_back({base, rows, layer, first, count});
        workload.add(base, rows, layer, count);
        span = std::max(span, rows);
        std::bitset<max_pool> seen;
        for (uint32_t i = first; i < jobs.size(); ++i) {
            const auto &j = jobs[i];
            check(j.column < rows && j.rank < top_k && j.id < pool, "job outside pool span");
            workload.add(base + j.column, j.rank, j.id, slot(layer, j.id));
            if (i == first || j.id != jobs[i - 1].id) {
                check(!seen.test(j.id), "repeated expert in submission");
                seen.set(j.id);
                ++runs;
            } else {
                check(j.column > jobs[i - 1].column, "unordered pool run");
            }
        }
    }

    void from_routes(const char *path, uint32_t width) {
        struct stat info{};
        check(!stat(path, &info) && S_ISREG(info.st_mode) && info.st_size <= (64 << 20), "invalid route file size");
        stbl::metal::cache::RouteTrace trace;
        std::string error;
        if (!stbl::metal::cache::read_route_trace(path, trace, error)) throw std::runtime_error(error);
        const auto &h = trace.header;
        top_k = h.top_k;
        check(trace.prefill_records && top_k <= kMaxRoutedExperts && h.experts <= pool &&
              trace.prefill_records <= max_jobs / h.layers / top_k, "invalid prefill shape or pool smaller than experts");
        source = h.synthetic() ? "synthetic_routes" : "capture_flagged_routes";
        ModelShape shape;
        shape.experts = h.experts;
        shape.top_k = h.top_k;
        shape.qsa.resize(h.layers);
        std::optional<LeaseCache> cache;
        std::optional<PrefillFastPlan> plan;
        if (leases.capacity) {
            std::ifstream file(path, std::ios::binary);
            uint32_t crc;
            file.seekg(-4, std::ios::end);
            check(file.read(reinterpret_cast<char *>(&crc), sizeof crc) && crc == route_crc, "changed route identity");
            check(!h.first_position && trace.prefill_records > kForwardWidth && width > kForwardWidth &&
                  (width >= trace.prefill_records || !(width % kForwardWidth)),
                  "need one layer prompt from zero and whole tiles before the tail");
            check(!h.has_lookahead(1) && !h.has_lookahead(2), "lookahead histories unsupported");
            for (size_t i = trace.prefill_records; i < trace.token_fed.size(); ++i)
                check(trace.token_chosen[i - 1] == trace.token_fed[i], "ambiguous decode token chain");
            version = trace.version();
            layers = h.layers;
            experts = h.experts;
            prefill = trace.prefill_records;
            decode = trace.decode_records;
            cache.emplace(leases, shape);
            plan.emplace(shape, width);
            provenance = "batches=modeled routes=file leases=modeled residency=modeled_lru history=cold_single_call "
                         "mtp=unsupported prefetch=unsupported capture_settings=unverified";
        }
        jobs.reserve(trace.prefill_records * h.layers * top_k);
        for (uint32_t first = 0; first < trace.prefill_records; first += width) {
            const auto rows = std::min(width, uint32_t(trace.prefill_records - first));
            for (uint32_t layer = 0; layer < h.layers; ++layer) {
                std::vector<RouteSelection> routes(rows);
                for (uint32_t col = 0; col < rows; ++col) {
                    routes[col].top_k = top_k;
                    std::copy_n(trace.route(first + col, layer), top_k, routes[col].expert_ids);
                }
                std::vector<reference::PrefillSlot> slots(h.experts);
                std::vector<uint8_t> served(rows);
                // A lease can span many submissions. Never carry its partial
                // batch into the next lease, even on a one-position tail.
                const auto emit = [&](const auto *groups, size_t n, const auto *pairs) {
                    uint32_t pending = 0;
                    for (size_t i = 0; i < n; ++i) {
                        const auto &group = groups[i];
                        for (size_t j = 0; j < group.count; ++j) {
                            const auto [col, rank] = pairs[group.begin + j];
                            check(col < rows && rank < top_k && !(served[col] & (1u << rank)) &&
                                  trace.route(first + col, layer)[rank] == group.id, "route or rank changed");
                            served[col] |= 1u << rank;
                            jobs.push_back({uint16_t(col), uint16_t(group.id), uint8_t(rank)});
                            if (++pending == kForwardWidth * top_k) {
                                submit(h.first_position + first, rows, layer);
                                pending = 0;
                            }
                        }
                    }
                    if (pending) submit(h.first_position + first, rows, layer);
                };
                if (cache) cache->layer(*plan, shape, first, layer, routes, slots, emit);
                else reference::prefill::schedule(shape, layer, 0, routes, slots, top_k, emit);
                check(std::all_of(served.begin(), served.end(), [&](auto mask) { return mask == (1u << top_k) - 1; }),
                      "incomplete span ranks");
            }
        }
        if (cache) cache->finish();
        check(jobs.size() == trace.prefill_records * h.layers * top_k, "missing prefill routes");
    }

    void from_counts(std::istream &in) {
        const auto positions = read(in, max_jobs), layers = read(in, 1024);
        top_k = read(in, kMaxRoutedExperts);
        packed = read(in, 1, 0);
        const auto origin = read(in, UINT32_MAX, 0), capacity = read(in, max_span, 0);
        check(positions >= 9 && positions <= max_jobs / layers / top_k && top_k <= pool &&
              (!capacity ? !origin : capacity <= positions && positions - 1 <= UINT32_MAX - origin),
              "invalid layer workload shape");
        source = capacity ? "trace_positions" : "trace_counts";
        provenance = capacity ? "batches=trace ids_and_ranks=synthetic"
                              : "batches=trace ids_and_ranks=synthetic positions=synthetic";
        const auto total = positions * layers * top_k;
        std::vector<std::bitset<max_pool>> used;
        uint32_t completed = 0, layer = 0, pending = 0, next = seed % pool;
        while (const auto count = read(in, 8 * top_k, 0)) {
            const auto size = read(in, count);
            check(size <= pool, "increase pool for distinct synthetic routes");
            std::array<uint32_t, kWideF11Jobs> lengths{};
            uint32_t sum = 0, rows = (count + top_k - 1) / top_k, base = 0;
            for (uint32_t i = 0; i < size; ++i) {
                lengths[i] = read(in, count);
                rows = std::max(rows, lengths[i]);
                sum += lengths[i];
            }
            check(sum == count && jobs.size() + count <= total, "wrong pool job count");
            std::array<uint16_t, kWideF11Jobs> columns{};
            if (capacity) {
                rows = std::min(capacity, positions - completed);
                base = origin + completed;
                check(rows && read(in, layers - 1, 0) == layer && read(in, UINT32_MAX, 0) == base &&
                      read(in, capacity) == rows && pending + count <= rows * top_k, "wrong pool span or layer");
                for (uint32_t j = 0; j < count; ++j) columns[j] = read(in, base + rows - 1, base) - base;
            } else {
                // Counts alone do not identify layers or positions. Give each
                // batch a local span with shared inputs and distinct ranks.
                for (uint32_t j = 0; j < count; ++j) columns[j] = (seed + jobs.size() + j) % rows;
            }
            if (!pending) used.assign(rows, {});
            std::bitset<max_pool> leased;
            uint32_t offset = 0;
            for (uint32_t i = 0; i < size; ++i) {
                const auto begin = columns.begin() + offset;
                const auto end = begin + lengths[i];
                if (!capacity) std::sort(begin, end);
                // Carry the rotation into the next submission. Starting again near
                // the last one would keep its weights in use at any pool size.
                // Exclude earlier ranks of every position in this run. A small
                // pool can make this impossible.
                auto forbidden = leased;
                for (auto p = begin; p != end; ++p) forbidden |= used[*p];
                uint32_t id = next, attempt = 0;
                while (forbidden[id] && ++attempt < pool) id = (id + 1) % pool;
                check(!forbidden[id], "increase pool for distinct synthetic routes");
                next = (id + 1) % pool;
                leased.set(id);
                for (auto p = begin; p != end; ++p) {
                    auto &seen = used[*p];
                    check(seen.count() < top_k && !seen[id], "duplicate or excess position");
                    const auto rank = (seen.count() + *p + seed) % top_k;
                    seen.set(id);
                    jobs.push_back({*p, uint16_t(id), uint8_t(rank)});
                }
                offset += lengths[i];
            }
            submit(base, rows, layer);
            if (capacity && (pending += count) == rows * top_k) {
                pending = 0;
                if (++layer == layers) {
                    layer = 0;
                    completed += rows;
                }
            }
        }
        check(jobs.size() == total && (!capacity || completed == positions) &&
              read(in, max_batches) == batches.size() && read(in, max_jobs) == runs && read(in, max_jobs) == total,
              "wrong pool replay totals");
    }
};

}  // namespace stbl::models::qwen4_moe::metal::replay
