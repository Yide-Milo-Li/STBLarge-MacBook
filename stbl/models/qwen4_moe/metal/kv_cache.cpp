#include "models/qwen4_moe/metal/kv_cache.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace stbl::models::qwen4_moe::metal {

// Trace runs time successful store operations including CRC and append verification.
// Normal decoding takes no clock samples per group.
template<class F>
static uint64_t io_time(bool enabled, F work) {
    if (!enabled) {
        work();
        return 0;
    }
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    work();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

KvCache::KvCache(const KvSettings &settings, uint64_t context, size_t row_bytes, void *keys, void *values, bool time_io)
    : settings_(settings), context_(context), capacity_(rows(settings.hot) - 8), row_(row_bytes),
      keys_(static_cast<uint8_t *>(keys)), values_(static_cast<uint8_t *>(values)), time_io_(time_io) {
    if (!settings.hot || settings.hot % 4 || !row_ || !keys_ || !values_ || context > (1ull << 30) ||
        settings.hot > context || rows(settings.hot) > SIZE_MAX / row_ || context > SIZE_MAX / row_ / 2)
        throw std::invalid_argument("invalid tiered KV dimensions");
}

uint64_t KvCache::spilled(uint64_t prefix) const {
    return prefix > settings_.hot ? (prefix - settings_.hot) / 4 : 0;
}

std::shared_ptr<KvStore> KvCache::new_file() const {
    return std::make_shared<KvStore>(settings_.directory, spilled(context_), row_);
}

void KvCache::reset() {
    file_.reset();
    committed_ = 0;
}

void KvCache::commit(uint64_t first, uint32_t keep) {
    if (first != committed_ || keep > 8 || keep > context_ - first)
        throw std::logic_error("tiered KV commit outside the next forward");
    const auto end = first + keep;
    const auto written = offset(first) + keep;
    if (written > capacity_) {
        // A rejected suffix must never reappear at the front of the ring.
        for (auto *plane : {keys_, values_})
            std::memcpy(plane, plane + capacity_ * row_, (written - capacity_) * row_);
    }
    const auto target = spilled(end);
    if (target && !file_) file_ = new_file();
    while (cold() < target) {
        const auto at = offset(4 * cold()) * row_;
        write_ns_ += io_time(time_io_, [&] { file_->append(keys_ + at, values_ + at); });
        ++writes_;
    }
    committed_ = end;
}

void KvCache::read(uint64_t group, void *keys, void *values) {
    if (group >= cold()) throw std::logic_error("unwritten tiered KV group");
    read_ns_ += io_time(time_io_, [&] { file_->read(group, keys, values); });
    ++reads_;
}

void KvCache::session(stbl::metal::engine::SessionState &image, size_t positions) {
    if (positions > context_) throw std::invalid_argument("tiered KV state exceeds the context");
    image.add_pair(positions * row_, [this, positions](uint8_t *dst) { save(dst, positions); },
                   [this, positions](const uint8_t *src) { return prepare(src, positions); });
}

void KvCache::save(uint8_t *dst, size_t positions) const {
    if (positions != committed_ || cold() != spilled(positions)) throw std::logic_error("incomplete tiered KV state");
    auto *v = dst + positions * row_;
    for (uint64_t g = 0; g < cold(); ++g) file_->read(g, dst + g * 4 * row_, v + g * 4 * row_);
    for (uint64_t p = cold() * 4; p < positions;) {
        const auto count = std::min<uint64_t>(positions - p, capacity_ - offset(p));
        std::memcpy(dst + p * row_, keys_ + offset(p) * row_, count * row_);
        std::memcpy(v + p * row_, values_ + offset(p) * row_, count * row_);
        p += count;
    }
}

stbl::metal::engine::SessionState::Publish KvCache::prepare(const uint8_t *src, size_t positions) {
    const auto groups = spilled(positions);
    auto fresh = groups ? new_file() : nullptr;
    const auto *v = src + positions * row_;
    const auto elapsed = io_time(time_io_ && groups, [&] {
        for (uint64_t g = 0; g < groups; ++g) fresh->append(src + g * 4 * row_, v + g * 4 * row_);
    });
    return [this, src, v, positions, groups, elapsed, fresh = std::move(fresh)]() mutable noexcept {
        for (uint64_t p = groups * 4; p < positions;) {
            const auto count = std::min<uint64_t>(positions - p, capacity_ - offset(p));
            std::memcpy(keys_ + offset(p) * row_, src + p * row_, count * row_);
            std::memcpy(values_ + offset(p) * row_, v + p * row_, count * row_);
            p += count;
        }
        file_ = std::move(fresh);
        writes_ += groups;
        write_ns_ += elapsed;
        committed_ = positions;
    };
}

void KvGather::begin(const KvCache &cache, uint64_t first, uint32_t max_groups, void *keys, void *values,
                     bool next_prefill_tile) {
    const auto cold = cache.cold();
    const auto row_bytes = cache.row_bytes();
    if (!keys || !values || !row_bytes || !max_groups || cold > first / 4 || first >= (1ull << 30) ||
        max_groups >= kCold / 4 || row_bytes > SIZE_MAX / 4 / max_groups)
        throw std::invalid_argument("invalid tiered KV staging area");
    // Only a draft extension starts beyond the committed frontier. Its
    // anchor's immutable cold rows are still in the same staging buffer.
    // Rebuild all hot addresses: the next projection may have wrapped.
    const bool same = generation_ && generation_ == cache.generation() && keys == keys_ && values == values_ &&
                      groups_.size() == max_groups && group_bytes_ == row_bytes * 4;
    const bool extension = same && first > cache.committed() && first == first_ + 1 && committed_ == cache.committed();
    if (!extension) {
        used_ = 0;
        if (next_prefill_tile && same && first == cache.committed() && first > committed_) {
            // The previous submission finished. Its cold groups are immutable,
            // but every slot is eligible for replacement until requested again.
            for (size_t i = 0; i < valid_; ++i) groups_[i] &= ~kPinned;
        } else {
            valid_ = victim_ = 0;
        }
    }
    generation_ = cache.generation();
    committed_ = cache.committed();
    first_ = first;
    group_bytes_ = row_bytes * 4;
    keys_ = static_cast<uint8_t *>(keys);
    values_ = static_cast<uint8_t *>(values);
    if (slots_.size() < cold) slots_.resize(cold);
    groups_.resize(max_groups);
}

void KvGather::map(KvCache &cache, uint64_t position, const uint32_t *blocks, uint32_t entries, uint32_t *rows) {
    if (!entries || !blocks || !rows || position < first_ || position - first_ >= 8 || cache.cold() > slots_.size() ||
        cache.generation() != generation_ || cache.committed() != committed_)
        throw std::logic_error("invalid tiered KV query");
    const auto last = position / 128;
    for (uint32_t e = 0; e < entries; ++e, blocks += 5, rows += 32) {
        const auto block = blocks[0];
        if (block > last || (e && block <= blocks[-5]) || (e + 1 == entries && block != last))
            throw std::logic_error("invalid tiered KV block order");
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t mask = (blocks[1 + j / 8] >> (4 * (j % 8))) & 15u;
            if (!mask) continue;
            const uint32_t group = 32 * block + j, p = group * 4;
            if (p > position || (position - p < 3 && mask >> (position - p + 1)))
                throw std::logic_error("tiered KV mask reads a future row");
            if (group >= cache.cold()) {
                // The current tile is contiguous even across a wrap. Earlier
                // committed groups have already been folded into the ring.
                rows[j] = static_cast<uint32_t>(p >= first_ ? cache.offset(first_) + p - first_ : cache.offset(p));
                continue;
            }
            auto &slot = slots_[group];
            // Stale reverse entries cost no clearing pass over the context.
            if (slot >= valid_ || (groups_[slot] & ~kPinned) != group) {
                if (used_ == groups_.size()) throw std::logic_error("tiered KV selection exceeds its staging bound");
                size_t at = valid_;
                if (at == groups_.size()) {
                    while (groups_[victim_] & kPinned)
                        if (++victim_ == valid_) victim_ = 0;
                    at = victim_;
                    // Even a short or failed read can overwrite the previous bytes.
                    groups_[at] = kInvalid;
                }
                cache.read(group, keys_ + at * group_bytes_, values_ + at * group_bytes_);
                if (at == valid_) ++valid_;
                else if (++victim_ == valid_) victim_ = 0;
                slot = static_cast<uint32_t>(at);
                groups_[at] = group;
            }
            if (!(groups_[slot] & kPinned)) {
                groups_[slot] |= kPinned;
                ++used_;
            }
            rows[j] = kCold | (slot * 4);
        }
    }
}

}  // namespace stbl::models::qwen4_moe::metal
