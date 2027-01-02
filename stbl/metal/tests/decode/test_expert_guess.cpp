// The guess of the next layer's experts (expert_guess.h): what the distance and the age of an expert are, when a
// guess is worth a read, and that the table follows what the layers route.

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "models/qwen4_moe/metal/expert_guess.h"

using stbl::models::qwen4_moe::metal::ExpertGuess;
using stbl::models::qwen4_moe::metal::near_routes;

namespace {

constexpr uint32_t kLayers = 3, kExperts = 32, kTop = 4;

void check(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

uint16_t bf16(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof bits);
    return static_cast<uint16_t>(bits >> 16);
}

// Expert e has logit -e, except that `front` comes first, in its order.
std::vector<uint16_t> row(std::vector<uint32_t> front) {
    std::vector<uint16_t> r(kExperts);
    for (uint32_t e = 0; e < kExperts; ++e) r[e] = bf16(-float(e) - 1);
    for (size_t i = 0; i < front.size(); ++i) r[front[i]] = bf16(float(front.size() - i));
    return r;
}

ExpertGuess guess(uint32_t reads, double least = 0.25) { return ExpertGuess({kLayers, kExperts, kTop, reads, least}); }

void refusals() {
    const auto refused = [](ExpertGuess::Config c) {
        try {
            ExpertGuess g(c);
        } catch (const std::invalid_argument &) { return true; }
        return false;
    };
    check(refused({0, kExperts, kTop, 1, 0.1}) && refused({kLayers, 4 * kTop - 1, kTop, 1, 0.1}) &&
          refused({kLayers, kExperts, 0, 1, 0.1}) && refused({kLayers, kExperts, kTop, 0, 0.1}) &&
          refused({kLayers, kExperts, kTop, 1, 0}) && refused({kLayers, kExperts, kTop, 1, std::numeric_limits<double>::quiet_NaN()}),
          "an unusable configuration was taken");
}

// near_routes() against its definition: each column's experts sorted, the first 4 x top_k of them in a line between the
// last of these and the top_k-th.
void near_misses() {
    std::mt19937 rng(20270102);
    std::normal_distribution<float> noise;
    for (int round = 0; round < 4000; ++round) {
        const uint32_t experts = round % 3 ? 64 : 12, columns = 1 + rng() % 8, wide = std::min(4 * kTop, experts);
        const float spread = round % 7 ? 2.0f : 1e-4f;  // also rows that hardly differ
        std::vector<uint16_t> logits;
        std::vector<float> expected(experts, 0.0f), weights(experts, -1.0f);
        for (uint32_t j = 0; j < columns; ++j) {
            std::vector<std::pair<float, uint32_t>> sorted;
            for (uint32_t e = 0; e < experts; ++e) {
                const uint16_t w = round % 5 ? bf16(noise(rng) * spread) : bf16(float(int(rng() % 9) - 4));  // with ties and both zeros
                const uint32_t bits = uint32_t{w} << 16;
                float v;
                memcpy(&v, &bits, sizeof v);
                logits.push_back(w), sorted.push_back({v, e});
            }
            std::sort(sorted.begin(), sorted.end(), std::greater<>());
            const float cut = sorted[kTop - 1].first, low = sorted[wide - 1].first, scale = 0.3f / std::max(1e-3f, cut - low);
            for (uint32_t i = 0; i < wide; ++i) {
                float &x = expected[sorted[i].second];
                x = std::max(x, std::min(0.3f, (sorted[i].first - low) * scale));
            }
        }
        near_routes(logits.data(), columns, experts, kTop, weights.data());
        check(weights == expected, "another weight of a near route");
    }
    const auto refused = [](uint32_t experts, uint32_t top_k) {
        uint16_t logits[1] = {};
        float weights[1];
        try {
            near_routes(logits, 1, experts, top_k, weights);
        } catch (const std::invalid_argument &) { return true; }
        return false;
    };
    check(refused(1, 0) && refused(1, 2) && refused(1025, 8), "an unusable router row was taken");
}

void learns_and_forgets() {
    ExpertGuess g = guess(2);
    const std::vector<uint8_t> all(kExperts, 1);
    const std::vector<uint32_t> front = {20, 21, 22, 23}, other = {8, 9, 10, 11};
    const auto logits = row(front);
    g.begin();
    check(g.pick(1, logits.data(), 1, all).empty(), "a guess before anything was seen");
    g.learn(1, front.data(), kTop);
    for (int i = 0; i < 8; ++i) {
        g.begin();
        g.pick(1, logits.data(), 1, all);
        g.learn(1, front.data(), kTop);
    }
    check(g.pick(1, logits.data(), 1, all) == std::vector<uint32_t>({20, 21}), "not the two likeliest experts");
    // The same scores for another layer: the table is shared, only the age differs.
    std::vector<uint8_t> some(kExperts, 0);
    some[22] = some[5] = 1;
    check(g.pick(1, logits.data(), 1, some) == std::vector<uint32_t>({22}), "a cached or an unlikely expert was guessed");
    check(g.pick(1, logits.data(), 1, std::vector<uint8_t>(kExperts, 0)).empty(), "a guess with everything cached");
    // Once the scores stop saying anything, the guesses stop.
    for (int i = 0; i < 200; ++i) {
        g.begin();
        g.pick(1, logits.data(), 1, all);
        g.learn(1, other.data(), kTop);
    }
    check(g.pick(1, logits.data(), 1, some).empty(), "the table did not follow the text");
}

void columns_and_bad_rows() {
    ExpertGuess g = guess(8);
    const std::vector<uint8_t> all(kExperts, 1);
    const std::vector<uint32_t> a = {20, 21, 22, 23}, b = {28, 29, 30, 31};
    auto both = row(a);
    const auto second = row(b);
    both.insert(both.end(), second.begin(), second.end());
    std::vector<uint32_t> routed = a;
    routed.insert(routed.end(), b.begin(), b.end());
    for (int i = 0; i < 8; ++i) {
        g.begin();
        g.pick(2, both.data(), 2, all);
        g.learn(2, routed.data(), static_cast<uint32_t>(routed.size()));
    }
    auto picked = g.pick(2, both.data(), 2, all);
    std::sort(picked.begin(), picked.end());
    check(picked == routed, "an expert of one column was lost");
    both[kExperts + 3] = 0x7fc0;
    check(g.pick(2, both.data(), 2, all).empty(), "a guess from a logit that is not finite");
    g.learn(2, routed.data(), 8);
    both[kExperts + 3] = second[3];
    check(g.pick(2, both.data(), 2, all).size() == 8, "a bad row spoiled the table");
}

// Facts belong to the layer they were picked for. A layer that learns without a pick only sets ages.
void layers_apart() {
    ExpertGuess g = guess(4), h = guess(4);
    const std::vector<uint8_t> all(kExperts, 1);
    const std::vector<uint32_t> front = {20, 21, 22, 23}, none = {0, 1, 2, 3};
    const auto logits = row(front);
    for (int i = 0; i < 8; ++i) {
        g.begin(), h.begin();
        g.pick(1, logits.data(), 1, all), h.pick(1, logits.data(), 1, all);
        h.learn(0, none.data(), kTop);
        g.learn(1, front.data(), kTop), h.learn(1, front.data(), kTop);
    }
    check(g.pick(1, logits.data(), 1, all).size() == 4 && h.pick(1, logits.data(), 1, all).empty(), "facts of another layer were scored");
}

void random_streams() {
    std::mt19937 rng(20261231);
    std::normal_distribution<float> noise;
    ExpertGuess g = guess(3, 0.3);
    uint32_t guessed = 0, right = 0;
    for (int round = 0; round < 3000; ++round) {
        g.begin();
        for (uint32_t layer = 1; layer < kLayers; ++layer) {
            const uint32_t columns = 1 + rng() % 8;
            std::vector<uint16_t> logits;
            std::vector<uint32_t> routed;
            for (uint32_t j = 0; j < columns; ++j) {
                std::vector<std::pair<float, uint32_t>> truth;
                for (uint32_t e = 0; e < kExperts; ++e) {
                    const float v = noise(rng);
                    truth.push_back({v, e}), logits.push_back(bf16(v + 0.3f * noise(rng)));
                }
                std::partial_sort(truth.begin(), truth.begin() + kTop, truth.end(), std::greater<>());
                for (uint32_t r = 0; r < kTop; ++r)
                    if (std::find(routed.begin(), routed.end(), truth[r].second) == routed.end()) routed.push_back(truth[r].second);
            }
            std::vector<uint8_t> missing(kExperts);
            for (auto &m : missing) m = rng() % 4 == 0;
            const auto &picked = g.pick(layer, logits.data(), columns, missing);
            check(picked.size() <= 3, "more guesses than reads");
            for (uint32_t e : picked) {
                check(missing[e], "a cached expert was guessed");
                if (round >= 500) ++guessed, right += std::find(routed.begin(), routed.end(), e) != routed.end();
            }
            g.learn(layer, routed.data(), static_cast<uint32_t>(routed.size()));
        }
    }
    check(guessed > 5000 && right > guessed * 6 / 10, "the guesses are no better than chance");
}

}  // namespace

int main() try {
    refusals();
    near_misses();
    learns_and_forgets();
    columns_and_bad_rows();
    layers_apart();
    random_streams();
    std::cout << "PASS expert guess\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << "\n";
    return 1;
}
