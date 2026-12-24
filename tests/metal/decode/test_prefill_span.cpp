#include <iostream>
#include <stdexcept>

#include "models/qwen4_moe/metal/prefill_storage.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

// Enumerate legal schedules independently of the planner's division formula.
uint32_t enumerate(uint32_t n, uint32_t limit, uint32_t target) {
    uint32_t best = 0;
    for (uint32_t c = kForwardWidth + 1; c <= std::min(n, limit); ++c)
        if (c == n || c % kForwardWidth == 0) best = c;
    if (!best || !target) return best;
    const auto passes = (n + best - 1) / best;
    for (uint32_t c = best; c > kForwardWidth; --c) {
        if (c < n && c % kForwardWidth) continue;
        const auto p = (n + c - 1) / c;
        if (p > passes + 1) break;
        if (n - (p - 1) * c <= target) return c;
    }
    return best;
}

void schedules() {
    for (uint32_t n = 0; n <= 257; ++n) {
        for (uint32_t limit = 0; limit <= 258; ++limit) {
            for (uint32_t target : {0u, 1u, 3u, 7u, 8u, 15u, 16u, 32u, 64u, UINT32_MAX}) {
                const auto expected = enumerate(n, limit, target);
                require(prefill_span_capacity(n, limit, {0, target}) == expected, "budget schedule mismatch");
                if (limit)
                    require(prefill_span_capacity(n, n, {limit, target}) == expected, "cap schedule mismatch");
            }
        }
    }
    for (uint32_t n : {2051u, 2052u, 2053u, 4096u, 8192u, 32768u})
        for (uint32_t c : {16u, 776u, 1080u, 32768u})
            for (uint32_t t : {1u, 8u, 64u, 128u})
                require(prefill_span_capacity(n, n, {c, t}) == enumerate(n, c, t), "long schedule mismatch");
    require(prefill_span_capacity(UINT32_MAX, UINT32_MAX, {0, 7}) == UINT32_MAX - 7 &&
            prefill_span_capacity(UINT32_MAX, 16, {0, 1}) == 16, "overflow at position limit");
}

constexpr auto shape = kQwen4RoutedShape;
constexpr uint64_t jobs = kForwardWidth * shape.top_k;

// Add the actual seven allocations in field order, then the live host tables.
uint64_t charge(uint64_t n, bool packed) {
    constexpr uint64_t vec = 2 * shape.hidden, temp = 6 * shape.inter;
    const auto align = [](uint64_t size) { return (size + 15) & ~15ull; };
    const auto shared = align(4 * vec * n) + align(8 * n) + 2 * align(vec * n) +
                        align(2 * kSharedGateRows * n) + align(vec * n) +
                        align(n * shape.top_k * (packed ? vec : vec + temp)) + (packed ? temp * jobs : 0);
    return shared + shape.num_experts * (sizeof(reference::prefill::Group) + sizeof(reference::PrefillSlot)) +
           jobs * sizeof(PrefillJob) + n * (sizeof(RouteSelection) + shape.top_k * sizeof(ForwardExpert::Pair));
}

void storage() {
    ModelShape s;
    s.hidden = shape.hidden;
    s.inter = shape.inter;
    s.top_k = shape.top_k;
    s.experts = shape.num_experts;
    s.streams = 4;
    auto single = shape;
    single.top_k = 1;
    RoutedScratchLayout rank;
    ComputeError err;
    if (!routed_scratch_layout(single, kRoutedTraceNone, rank, err)) throw std::runtime_error(err.format());
    constexpr uint64_t budget = 64ull << 20;
    for (bool packed : {false, true}) {
        const auto plan = [&](uint32_t n, uint64_t bytes, PrefillSpanLimits limits) {
            return prefill_storage(s, rank, n, bytes, packed, limits).capacity;
        };
        for (uint32_t n : {4096u, 8192u}) {
            const auto original = packed ? 1080u : 776u;
            require(plan(n, budget, {}) == original && plan(n, budget, {UINT32_MAX, 0}) == original &&
                    plan(n, budget, {776, 0}) == 776 && plan(n, budget, {783, 0}) == 776, "matched span failed");
            const auto shorter = packed ? 1016u : (n == 4096 ? 680u : 744u);
            require(plan(n, budget, {0, 64}) == shorter && charge(shorter, packed) <= budget, "short tail failed");
            require(plan(n, budget, {776, 64}) == (n == 4096 ? 680u : 744u), "tail ignored cap");
        }
        for (uint32_t n : {9u, 15u, 16u, 17u, 63u, 64u, 65u, 775u, 776u, 777u, 1080u, 1081u}) {
            const auto exact = charge(n, packed);
            const auto previous = enumerate(n, n - 1, 0);
            // Either setting alone charges the job table. This tail target never shortens a span.
            for (PrefillSpanLimits limits : {PrefillSpanLimits{n, 0}, PrefillSpanLimits{0, UINT32_MAX}})
                require(plan(n, exact, limits) == n && plan(n, exact - 1, limits) == previous,
                        "incorrect allocation at a byte boundary");
            // Without a limit, a split span keeps the documented cost and leaves the job table out.
            const uint64_t control = packed ? exact : 18537 + 86200ull * n;
            require(plan(n, control, {}) == n && plan(n, control - 1, {}) == previous, "default span boundary moved");
            require(plan(n + 1, exact, {n, 0}) == enumerate(n + 1, n, 0), "partial tile in a nonfinal span");
        }
        require(plan(33, 1, {24, 1}) == 0 && plan(33, budget, {15, 1}) == 0, "single-tile fallback lost");
        require(plan(33, UINT64_MAX, {24, 1}) == 16 && plan(33, UINT64_MAX, {24, 9}) == 24,
                "incorrect exact tail bound");
    }
}

}  // namespace

int main() try {
    schedules();
    storage();
    std::cout << "PASS prefill span caps, short tails and split/packed byte limits\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
