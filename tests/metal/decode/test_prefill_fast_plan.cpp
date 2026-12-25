#include <iostream>
#include <numeric>
#include <random>
#include <tuple>

#include "fail_allocation.h"
#include "models/qwen4_moe/metal/prefill_fast_plan.h"

using namespace stbl::models::qwen4_moe::metal;
namespace pf = reference::prefill;

namespace {

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (0)

using Residents = std::vector<reference::PrefillSlot>;
using Routes = std::vector<RouteSelection>;

ModelShape shape(uint32_t experts = 256, uint32_t ranks = 8) {
    ModelShape s;
    s.experts = experts;
    s.top_k = ranks;
    s.qsa.resize(40);
    return s;
}

void switches() {
    const char *name = "STBL_METAL_PREFILL_FAST_PLAN";
    CHECK(!unsetenv(name) && !prefill_fast_plan_requested());
    for (const char *value : {"", "0", "01", "true", " 1", "1 ", "1", "2"}) {
        CHECK(!setenv(name, value, 1));
        CHECK(prefill_fast_plan_requested() == (std::string(value) == "1"));
    }
    CHECK(!unsetenv(name));
}

// Record only what the decoder consumes. The reference's private slot
// assignments never reach a lease. A pipeline callback spans multiple leases.
struct Trace {
    std::vector<size_t> callbacks, leases;
    std::vector<std::tuple<uint32_t, bool, size_t, size_t>> groups;
    std::vector<std::tuple<size_t, uint32_t, uint32_t>> jobs;
    std::string error;

    auto fields() const { return std::tie(callbacks, leases, groups, jobs, error); }
};

void compare(PrefillFastPlan &plan, const ModelShape &s, uint32_t layer, const Routes &routes,
             const Residents &residents, size_t width, bool pipeline = false, const char *error = "") {
    const size_t pool = pipeline ? s.experts : width;
    const auto collect = [&](bool fast) {
        Trace trace;
        const auto run = [&](const pf::Group *groups, size_t n, const pf::Pair *pairs) {
            CHECK(width && n && n <= pool);
            trace.callbacks.push_back(n);
            for (size_t i = 0; i < n; ++i) {
                if (!(i % width)) trace.leases.push_back(std::min(width, n - i));
                const auto &g = groups[i];
                trace.groups.emplace_back(g.id, g.hit, g.begin, g.count);
                CHECK(g.count && g.begin + g.count <= routes.size() * s.top_k);
                for (size_t j = 0; j < g.count; ++j) {
                    const auto &p = pairs[g.begin + j];
                    CHECK(p.column < routes.size() && p.rank < s.top_k);
                    CHECK(routes[p.column].expert_ids[p.rank] == g.id);
                    trace.jobs.emplace_back(i % width, p.column, p.rank);
                }
            }
        };
        try {
            if (fast) plan.schedule(s, layer, routes, residents, pool, run);
            else {
                auto slots = residents;
                pf::schedule(s, layer, 1, routes, slots, pool, run);
            }
        } catch (const std::invalid_argument &e) {
            trace.error = e.what();
        }
        CHECK(trace.error == error);
        if (*error) CHECK(trace.callbacks.empty());
        else CHECK(trace.jobs.size() == routes.size() * s.top_k);
        return trace;
    };
    const auto expected = collect(false);
    const auto actual = collect(true);
    CHECK(expected.fields() == actual.fields());
}

void boundaries() {
    const auto s = shape();
    PrefillFastPlan plan(s, 4096);
    Residents residents(s.experts);
    for (uint32_t n : {4096u, 1u, 7u, 8u, 9u, 63u, 64u, 65u, 255u, 256u, 257u, 776u, 1080u, 1u}) {
        Routes routes(n);
        // All experts tie on full rounds. Reverse rank order, then move one
        // hot group across many submissions and the final partial tile.
        for (uint32_t j = 0; j < n; ++j) {
            routes[j].top_k = s.top_k;
            for (uint32_t r = 0; r < s.top_k; ++r)
                routes[j].expert_ids[r] = s.experts - 1 - (j * s.top_k + r) % s.experts;
        }
        for (uint32_t layer : {0u, 1u, 39u}) {
            for (uint32_t id = 0; id < s.experts; ++id)
                residents[id] = {{0, layer, id}, layer == 1 || (layer == 39 && id % 3 == 0), false};
            compare(plan, s, layer, routes, residents, 1);
            compare(plan, s, layer, routes, residents, 64);
            compare(plan, s, layer, routes, residents, 3, true);
        }
        for (auto &row : routes) row.expert_ids[0] = s.experts - 1;
        compare(plan, s, 39, routes, residents, 64, true);
    }
}

void randomized() {
    std::mt19937 rng(42613);
    for (uint32_t e : {1u, 4u, 8u, 32u, 63u, 64u, 65u, 256u, 512u, 1024u}) {
        for (uint32_t k = 1; k <= std::min(e, kMaxRoutedExperts); ++k) {
            const auto s = shape(e, k);
            PrefillFastPlan plan(s, 129);
            Residents residents(e);
            std::vector<uint32_t> ids(e);
            std::iota(ids.begin(), ids.end(), 0);
            for (unsigned trial = 0; trial < 32; ++trial) {
                const uint32_t layer = rng() % s.qsa.size();
                const uint32_t pool = 1 + rng() % e;
                const bool pipeline = pool >= 2 && rng() % 2;
                const uint32_t width = std::min(k * kForwardWidth, pipeline ? pool / 2 : pool);
                // Only a live main-expert slot of this layer is a hit. Mix in empty
                // slots, other layers and the MTP group under the same expert IDs.
                for (uint32_t id = 0; id < e; ++id) {
                    const uint32_t row = rng() % 3 ? layer : rng() % s.qsa.size();
                    residents[id] = {{rng() % 4 ? 0u : 1u, row, id}, rng() % 2, false};
                }
                Routes routes(1 + rng() % 129);
                for (auto &row : routes) {
                    row.top_k = k;
                    if (trial % 4 || &row == routes.data()) {
                        for (uint32_t r = 0; r < k; ++r) std::swap(ids[r], ids[r + rng() % (e - r)]);
                    }
                    std::copy_n(ids.begin(), k, row.expert_ids);
                }
                compare(plan, s, layer, routes, residents, width, pipeline);
            }
        }
    }
}

template <class Error, class F>
void throws(F run) {
    try { run(); }
    catch (const Error &) { return; }
    throw std::runtime_error("missing expected exception");
}

void failures() {
    auto s = shape(32, 4);
    for (size_t capacity : {size_t{0}, size_t{INT32_MAX} + 1, SIZE_MAX})
        throws<std::invalid_argument>([&] { PrefillFastPlan plan(s, capacity); });
    for (int i : {0, 1}) {
        allocations_left = i;
        throws<std::bad_alloc>([&] { PrefillFastPlan plan(s, 17); });
        allocations_left = -1;
    }

    PrefillFastPlan plan(s, 17);
    Residents residents(s.experts);
    Routes routes(17, RouteSelection{4, {3, 2, 1, 0}});
    const char *bad = "invalid prefill schedule";
    compare(plan, s, 0, {}, residents, 1, false, bad);
    compare(plan, s, 0, routes, residents, 0, false, bad);
    compare(plan, s, 40, routes, residents, 1, false, bad);
    for (uint32_t k : {0u, kMaxRoutedExperts + 1}) {
        auto invalid = shape(32, k);
        throws<std::invalid_argument>([&] { PrefillFastPlan other(invalid, 17); });
        compare(plan, invalid, 0, routes, residents, 1, false, bad);
        // One row fits the reserved pairs, so only the rank check can refuse it.
        compare(plan, invalid, 0, {routes.front()}, residents, 1, false, bad);
    }
    auto empty = shape(0, 4);
    throws<std::invalid_argument>([&] { PrefillFastPlan other(empty, 17); });
    empty = shape(32, 4);
    empty.qsa.clear();
    throws<std::invalid_argument>([&] { PrefillFastPlan other(empty, 17); });
    const auto unexpected = [](auto, auto, auto) { throw std::runtime_error("unreserved schedule"); };
    throws<std::invalid_argument>([&] { plan.schedule(s, 0, Routes(18, routes.front()), residents, 1, unexpected); });
    throws<std::invalid_argument>([&] { plan.schedule(shape(64, 4), 0, routes, residents, 1, unexpected); });
    for (auto j : {0, 8, 16}) {
        const auto valid = routes[j];
        routes[j].top_k = 3;
        compare(plan, s, 0, routes, residents, 1, false, "invalid prefill top_k");
        routes[j] = valid;
        for (auto id : {3u, 1u, s.experts, UINT32_MAX}) {
            routes[j].expert_ids[3] = id;
            compare(plan, s, 0, routes, residents, 1, true, "bad or repeated prefill expert");
        }
        routes[j] = valid;
    }
    // Both planners bound a resident key of this layer before any callback.
    auto outside = residents;
    outside[5] = {{0, 0, s.experts}, 1, false};
    throws<std::out_of_range>([&] { plan.schedule(s, 0, routes, outside, 1, unexpected); });
    throws<std::out_of_range>([&] { pf::schedule(s, 0, 1, routes, outside, 1, unexpected); });
    outside[5].key.layer = 1;
    compare(plan, s, 0, routes, outside, 1);

    struct Abort {};
    unsigned calls = 0;
    throws<Abort>([&] {
        plan.schedule(s, 0, routes, residents, 1, [&](auto, auto, auto) { if (++calls == 2) throw Abort{}; });
    });
    CHECK(calls == 2);
    compare(plan, s, 0, routes, residents, 1);

    // Sort the full union, then reuse the tables down to a one-row tail.
    // Any planner allocation would throw before returning.
    for (uint32_t j = 0; j < routes.size(); ++j)
        for (uint32_t r = 0; r < s.top_k; ++r)
            routes[j].expert_ids[r] = (j * s.top_k + r) % s.experts;
    size_t jobs = 0;
    allocations_left = 0;
    for (uint32_t n : {17u, 9u, 1u}) {
        routes.resize(n);
        plan.schedule(s, n, routes, residents, 1, [&](const pf::Group *group, auto, auto) { jobs += group->count; });
    }
    allocations_left = -1;
    CHECK(jobs == (17 + 9 + 1) * s.top_k);
}

}  // namespace

int main() try {
    switches();
    boundaries();
    randomized();
    failures();
    std::cout << "PASS fast prefill plan switches, reference parity, failure handling and storage reuse\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
