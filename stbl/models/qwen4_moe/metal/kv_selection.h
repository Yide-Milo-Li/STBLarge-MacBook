#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace stbl::models::qwen4_moe::metal {

// One entry per winning group in the worst case, plus the query's closing
// block and at most one more block for seven speculative successors.
inline uint32_t kv_block_bound(uint32_t budget) { return budget / 4 + 2; }

// Equivalent to sorting by descending score with lower group IDs first on
// ties. Keep only the winners, then emit in absolute position order so the
// shader sees the same masks and reduction sequence as the resident selector.
inline uint32_t kv_select_blocks(const void *source, uint32_t positions, uint32_t budget, void *destination,
                                 uint32_t capacity, uint32_t &bad_group) {
    struct Candidate {
        float score;
        uint32_t group;
    };
    const auto better = [](Candidate a, Candidate b) {
        return a.score > b.score || (a.score == b.score && a.group < b.group);
    };
    const uint32_t groups = positions / 4, top = budget / 4;
    if (!top || budget % 4 || !positions || groups <= top || !source || !destination || !capacity)
        throw std::invalid_argument("invalid sparse KV selection");
    std::vector<Candidate> winners;
    winners.reserve(top);
    const auto *scores = static_cast<const uint8_t *>(source);
    for (uint32_t id = 0; id < groups; ++id) {
        float score;
        std::memcpy(&score, scores + sizeof(float) * id, sizeof score);
        if (!std::isfinite(score)) {
            bad_group = id;
            return 0;
        }
        const Candidate current{score, id};
        if (id < top) {
            winners.push_back(current);
            if (id + 1 == top) std::make_heap(winners.begin(), winners.end(), better);
        } else if (better(current, winners.front())) {
            std::pop_heap(winners.begin(), winners.end(), better);
            winners.back() = current;
            std::push_heap(winners.begin(), winners.end(), better);
        }
    }
    std::sort(winners.begin(), winners.end(), [](Candidate a, Candidate b) { return a.group < b.group; });
    auto *out = static_cast<uint8_t *>(destination);
    uint32_t count = 0;
    uint32_t entry[5] = {winners.front().group / 32};
    const auto publish = [&] {
        if (count >= capacity) throw std::logic_error("sparse KV block overflow");
        std::memcpy(out + sizeof entry * count++, entry, sizeof entry);
    };
    const auto select = [&](uint32_t group, uint32_t mask) {
        const uint32_t block = group / 32;
        if (entry[0] != block) {
            publish();
            entry[0] = block;
            std::fill_n(entry + 1, 4, 0u);
        }
        entry[1 + group / 8 % 4] |= mask << (4 * (group % 8));
    };
    for (const auto &winner : winners) select(winner.group, 15u);
    // An empty final mask still closes normalization on a four-row boundary.
    select((positions - 1) / 4, (1u << (positions % 4)) - 1u);
    publish();
    return count;
}

}  // namespace stbl::models::qwen4_moe::metal
