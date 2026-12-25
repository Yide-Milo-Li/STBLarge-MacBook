// Host scheduling only. Generate the routes and membership before timing.
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>

#include "models/qwen4_moe/metal/prefill_fast_plan.h"

using namespace stbl::models::qwen4_moe::metal;
namespace pf = reference::prefill;

namespace {

struct Layer {
    std::vector<RouteSelection> routes;
    std::vector<reference::PrefillSlot> residents;
};

void measure(uint32_t positions, unsigned resident_percent, bool pipeline, bool skew) {
    ModelShape s;
    s.experts = kQwen4RoutedShape.num_experts;
    s.top_k = kQwen4RoutedShape.top_k;
    s.qsa.resize(40);
    const size_t pool = pipeline ? s.experts : kForwardWidth * s.top_k;
    std::vector<Layer> layers(s.qsa.size());
    std::mt19937 rng(127);
    for (uint32_t i = 0; i < layers.size(); ++i) {
        auto &layer = layers[i];
        layer.residents.resize(s.experts);
        for (uint32_t e = 0; e < s.experts; ++e)
            layer.residents[e] = {{0, i, e}, rng() % 100 < resident_percent, false};
        layer.routes.resize(positions);
        for (auto &row : layer.routes) {
            // In the skewed case three rows in four draw from 32 hot experts.
            const uint32_t limit = skew && rng() % 4 ? 32 : s.experts;
            std::array<uint32_t, kQwen4RoutedShape.num_experts> ids;
            std::iota(ids.begin(), ids.end(), 0);
            row.top_k = s.top_k;
            for (uint32_t r = 0; r < s.top_k; ++r) {
                std::swap(ids[r], ids[r + rng() % (limit - r)]);
                row.expert_ids[r] = ids[r];
            }
        }
    }

    using Clock = std::chrono::steady_clock;
    std::vector<reference::PrefillSlot> residents(s.experts);
    uint64_t expected = 0;
    const auto pass = [&](bool fast, bool warmup = false) {
        uint64_t digest = 0;
        const auto run = [&](const pf::Group *groups, size_t n, const pf::Pair *pairs) {
            digest += n;
            for (size_t i = 0; i < n; ++i) {
                const auto &g = groups[i];
                const auto &last = pairs[g.begin + g.count - 1];
                digest = 31 * digest + g.id + g.hit + g.count + last.column + last.rank;
            }
        };
        const auto start = Clock::now();
        {
            // Charge the candidate for reserving both tables once per pass.
            std::optional<PrefillFastPlan> plan;
            if (fast) plan.emplace(s, positions);
            for (uint32_t i = 0; i < layers.size(); ++i) {
                const auto &layer = layers[i];
                residents = layer.residents;
                if (fast) plan->schedule(s, i, layer.routes, residents, pool, run);
                else pf::schedule(s, i, 1, layer.routes, residents, pool, run);
            }
        }
        const auto us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        if (warmup) expected = digest;
        if (digest != expected) throw std::runtime_error("planner output mismatch");
        return us / layers.size();
    };
    pass(false, true);
    pass(true);
    std::vector<double> control, fast;
    for (int repeat = 0; repeat < 5; ++repeat) {
        control.push_back(pass(false));
        fast.push_back(pass(true));
        fast.push_back(pass(true));
        control.push_back(pass(false));
    }
    const auto report = [](std::vector<double> &samples) {
        std::sort(samples.begin(), samples.end());
        const size_t mid = samples.size() / 2;
        std::cout << ' ' << (samples[mid - 1] + samples[mid]) / 2 << ' ' << samples.front() << ' ' << samples.back();
    };
    std::cout << positions << ' ' << resident_percent << ' ' << pipeline << ' ' << skew;
    report(control);
    report(fast);
    std::cout << '\n';
}

}  // namespace

int main() try {
    std::cout << std::fixed << std::setprecision(2)
              << "Host planner us/layer, 40 layers, 256 experts, top-8, 5 ABBA rounds\n"
              << "rows resident_pct pipeline skew reference_median min max fast_median min max\n";
    for (uint32_t n : {1u, 9u, 128u, 776u, 1080u, 4096u}) measure(n, 50, false, true);
    measure(776, 0, false, false);
    measure(776, 100, false, false);
    measure(776, 50, true, true);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
