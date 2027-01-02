// The guess of the next layer's experts (expert_guess.h): what the distance and the age of an expert are, when a
// guess is worth a read, and that the table and the offsets follow what the layers route.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <functional>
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

// The rule with offsets once more, as plainly as it can be said.
class Plain {
public:
    Plain(uint32_t experts, double least, uint32_t reads) : n_(experts), least_(least), reads_(reads) {
        for (auto *v : {&shift_, &seen_}) v->assign(size_t{kLayers} * n_, 0.0f);
        last_.assign(size_t{kLayers} * n_, 0);
    }
    void begin() { ++round_; }
    std::vector<std::pair<uint32_t, float>> pick(uint32_t layer, const std::vector<uint16_t> &logits, const std::vector<uint8_t> &missing) {
        guessed_ = distances(logits);
        cells_.assign(n_, -1);
        std::vector<std::pair<uint32_t, float>> found;
        std::vector<float> best(n_, -100.0f);
        for (const auto &row : guessed_)
            for (uint32_t e = 0; e < n_; ++e)
                if (row[e] > -100) best[e] = std::max(best[e], row[e] + shift_[layer * n_ + e]);
        for (uint32_t e = 0; e < n_; ++e) {
            if (!missing[e]) continue;
            const uint32_t last = last_[layer * n_ + e], rounds = round_ - last;
            const int age = !last ? 5 : rounds < 16 ? 0 : rounds < 64 ? 1 : rounds < 256 ? 2 : rounds < 1024 ? 3 : 4;
            cells_[e] = std::min(13, std::max(0, int(std::floor((best[e] + 2) * 4)))) * 6 + age;
            const float chance = (routed_[cells_[e]] + 0.05f) / (counted_[cells_[e]] + 1);
            if (chance >= least_) found.push_back({e, chance});
        }
        std::stable_sort(found.begin(), found.end(), [&](const auto &a, const auto &b) {
            return a.second != b.second ? a.second > b.second : best[a.first] > best[b.first];
        });
        if (found.size() > reads_) found.resize(reads_);
        return found;
    }
    void learn(uint32_t layer, const std::vector<uint16_t> &logits, const std::vector<uint32_t> &routed) {
        for (uint32_t e = 0; e < n_; ++e) {
            const bool hit = std::find(routed.begin(), routed.end(), e) != routed.end();
            if (cells_[e] >= 0) ++counted_[cells_[e]], routed_[cells_[e]] += hit;
            if (hit) last_[layer * n_ + e] = round_;
        }
        const auto own = distances(logits);
        for (size_t j = 0; j < own.size(); ++j)
            for (uint32_t e = 0; e < n_; ++e) {
                if (own[j][e] == -100 || guessed_[j][e] == -100) continue;
                float &seen = seen_[layer * n_ + e], &shift = shift_[layer * n_ + e];
                ++seen;
                shift += (std::clamp(own[j][e] - guessed_[j][e], -3.0f, 3.0f) - shift) * std::max(1.0f / 32, 1 / (seen + 4));
            }
    }

private:
    // -100 below the 8 x kTop-th logit.
    std::vector<std::vector<float>> distances(const std::vector<uint16_t> &logits) const {
        std::vector<std::vector<float>> rows(logits.size() / n_);
        for (size_t j = 0; j < rows.size(); ++j) {
            for (uint32_t e = 0; e < n_; ++e) {
                const uint32_t bits = uint32_t{logits[j * n_ + e]} << 16;
                rows[j].emplace_back();
                memcpy(&rows[j].back(), &bits, 4);
            }
            auto order = rows[j];
            std::sort(order.begin(), order.end(), std::greater<>());
            const float cut = order[kTop - 1], gap = std::max(1e-3f, cut - order[4 * kTop - 1]);
            const float near = order[std::min(8 * kTop, n_) - 1];
            for (float &v : rows[j]) v = v >= near ? (v - cut) / gap : -100.0f;
        }
        return rows;
    }
    uint32_t n_, round_ = 0;
    double least_;
    uint32_t reads_;
    std::vector<float> shift_, seen_;
    std::vector<uint32_t> last_;
    std::vector<std::vector<float>> guessed_;
    std::vector<int> cells_;
    float routed_[84] = {}, counted_[84] = {};
};

// Logits whose guess misses a lasting part by expert and noise. Returns the share of guesses that were right at the end.
// Coarse logits tie often, also at the marks of a row.
double follow_shifts(bool offset, bool coarse, uint32_t experts) {
    std::mt19937 rng(20270102);
    std::normal_distribution<float> noise;
    std::vector<float> lasting(size_t{kLayers} * experts);
    for (float &v : lasting) v = noise(rng);
    ExpertGuess g({kLayers, experts, kTop, 3, 0.1, offset});
    Plain plain(experts, 0.1, 3);
    uint32_t guessed = 0, right = 0;
    const auto word = [&](float v) { return bf16(coarse ? std::round(v * 4) / 4 : v); };
    for (int round = 0; round < 1200; ++round) {
        const uint32_t columns = 1 + rng() % 8;
        std::vector<uint16_t> ahead[kLayers], own[kLayers];
        std::vector<uint32_t> routed[kLayers];
        for (uint32_t layer = 1; layer < kLayers; ++layer) {
            for (uint32_t j = 0; j < columns; ++j) {
                std::vector<std::pair<float, uint32_t>> truth;
                for (uint32_t e = 0; e < experts; ++e) {
                    const float v = noise(rng);
                    truth.push_back({v + lasting[layer * experts + e], e}), ahead[layer].push_back(word(v + 0.2f * noise(rng)));
                    own[layer].push_back(word(truth.back().first));
                }
                std::partial_sort(truth.begin(), truth.begin() + kTop, truth.end(), std::greater<>());
                for (uint32_t r = 0; r < kTop; ++r)
                    if (std::find(routed[layer].begin(), routed[layer].end(), truth[r].second) == routed[layer].end()) routed[layer].push_back(truth[r].second);
            }
        }
        g.begin(), plain.begin();
        for (uint32_t layer = 1; layer < kLayers; ++layer) {
            std::vector<uint8_t> missing(experts);
            for (auto &m : missing) m = rng() % 3 == 0;
            const auto picked = g.pick(layer, ahead[layer].data(), columns, missing);
            const auto chances = g.chances();
            // The engine learns a layer's offsets only now, after the pick of the next layer.
            if (layer > 1) g.learn_offset(layer - 1, own[layer - 1].data(), columns);
            if (offset) {
                const auto want = plain.pick(layer, ahead[layer], missing);
                bool same = picked.size() == want.size() && chances.size() == want.size();
                for (size_t i = 0; same && i < want.size(); ++i) same = picked[i] == want[i].first && chances[i] == want[i].second;
                check(same, "a pick is not what the rule says");
                plain.learn(layer, own[layer], routed[layer]);
            }
            if (round >= 400)
                for (uint32_t e : picked) ++guessed, right += std::find(routed[layer].begin(), routed[layer].end(), e) != routed[layer].end();
            g.learn(layer, routed[layer].data(), static_cast<uint32_t>(routed[layer].size()));
        }
        g.learn_offset(kLayers - 1, own[kLayers - 1].data(), columns);
    }
    check(guessed > 2000, "hardly a guess");
    return double(right) / guessed;
}

void offsets() {
    for (const uint32_t experts : {16u, 32u, 64u, 256u})
        for (const bool coarse : {false, true}) {
            const double with = follow_shifts(true, coarse, experts), without = follow_shifts(false, coarse, experts);
            check(with > without + 0.05, "the offsets do not help where the guess lacks a lasting part");
        }
    // Rows that do not belong to the last pick of the layer, and rows after a pick that failed, teach nothing.
    ExpertGuess g({kLayers, kExperts, kTop, 4, 0.1, true}), h({kLayers, kExperts, kTop, 4, 0.1, true});
    const std::vector<uint8_t> all(kExperts, 1);
    const std::vector<uint32_t> front = {20, 21, 22, 23};
    const auto ahead = row({8, 9, 10, 11}), own = row(front);
    auto bad = ahead;
    bad[3] = 0x7fc0;
    for (int i = 0; i < 64; ++i) {
        for (auto *x : {&g, &h}) {
            x->begin();
            x->pick(1, ahead.data(), 1, all);
            x->learn(1, front.data(), kTop);
        }
        g.learn_offset(1, own.data(), 2), g.learn_offset(2, own.data(), 1), g.learn_offset(0, own.data(), 1);
        g.pick(1, bad.data(), 1, all);
        g.learn_offset(1, own.data(), 1);
        g.pick(1, ahead.data(), 1, all);  // the facts of a second pick count once
        g.learn(2, front.data(), kTop);
    }
    check(g.pick(1, ahead.data(), 1, all) == h.pick(1, ahead.data(), 1, all) && g.chances() == h.chances(), "rows of another pick moved an offset");
}

}  // namespace

int main() try {
    refusals();
    near_misses();
    learns_and_forgets();
    columns_and_bad_rows();
    layers_apart();
    random_streams();
    offsets();
    std::cout << "PASS expert guess\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << "\n";
    return 1;
}
