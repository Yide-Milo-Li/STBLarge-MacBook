#include "slot_table.h"

#include <algorithm>

namespace stbl::metal::cache {

namespace {

constexpr uint32_t kAllBound = (1u << kSlotBlocks) - 1;

std::string describe(uint32_t slot, const SlotInfo &s) {
    return "slot " + std::to_string(slot) + " (" + slot_state_name(s.state) + ", generation " + std::to_string(s.generation) +
           ", " + std::to_string(s.pins) + " pins, " + std::to_string(s.waiters) + " waiters, " + std::to_string(s.holds) +
           " holds)";
}

}  // namespace

const char *slot_state_name(SlotState s) {
    switch (s) {
    case SlotState::kFree: return "free";
    case SlotState::kReading: return "reading";
    case SlotState::kBinding: return "binding";
    case SlotState::kReady: return "ready";
    case SlotState::kQuarantined: return "quarantined";
    case SlotState::kAbsent: return "absent";
    }
    return "?";
}

bool SlotTable::init(uint32_t capacity, uint64_t keys, std::string &error, uint32_t most) {
    most = std::max(most, capacity);
    if (capacity == 0 || most >= kNoSlot) {
        error = "a slot table needs 1.." + std::to_string(kNoSlot - 1) + " slots, not " + std::to_string(capacity ? most : 0);
        return false;
    }
    if (keys == 0) {
        error = "a slot table needs at least one key";
        return false;
    }
    slots_.assign(most, SlotInfo{});
    slot_of_.assign(keys, kNoSlot);
    free_.reserve(most);
    free_.resize(capacity);
    for (uint32_t i = 0; i < capacity; ++i) free_[i] = capacity - 1 - i;
    for (uint32_t s = capacity; s < most; ++s) slots_[s].state = SlotState::kAbsent;
    absent_ = most - capacity;
    quarantined_ = pinned_ = 0;
    return true;
}

bool SlotTable::evictable(uint32_t slot) const {
    if (slot >= slots_.size()) return false;
    const SlotInfo &s = slots_[slot];
    return s.state == SlotState::kReady && s.pins == 0 && s.waiters == 0 && s.holds == 0;
}

bool SlotTable::current(uint32_t slot, uint64_t generation, const char *what, std::string &error) const {
    if (slot >= slots_.size()) {
        error = std::string(what) + ": slot " + std::to_string(slot) + " is out of range";
        return false;
    }
    if (slots_[slot].generation != generation) {
        error = std::string(what) + ": generation " + std::to_string(generation) + " is stale for " + describe(slot, slots_[slot]);
        return false;
    }
    return true;
}

bool SlotTable::give(uint32_t slot, uint64_t key, uint64_t &generation) {
    SlotInfo &s = slots_[slot];
    s.state = SlotState::kReading;
    s.key = key;
    s.pins = s.waiters = s.holds = s.bound = 0;
    generation = ++s.generation;
    slot_of_[key] = slot;
    return true;
}

bool SlotTable::place_free(uint64_t key, uint32_t &slot, uint64_t &generation, std::string &error) {
    if (key >= slot_of_.size() || slot_of_[key] != kNoSlot) {
        error = "key " + std::to_string(key) + (key >= slot_of_.size() ? " is out of range" : " already holds a slot");
        return false;
    }
    if (free_.empty()) {
        error = "no free slot";
        return false;
    }
    slot = free_.back();
    free_.pop_back();
    return give(slot, key, generation);
}

bool SlotTable::replace(uint32_t slot, uint64_t key, uint64_t &generation, std::string &error) {
    if (key >= slot_of_.size() || slot_of_[key] != kNoSlot) {
        error = "key " + std::to_string(key) + (key >= slot_of_.size() ? " is out of range" : " already holds a slot");
        return false;
    }
    if (!evictable(slot)) {
        error = slot < slots_.size() ? "cannot replace " + describe(slot, slots_[slot])
                                     : "slot " + std::to_string(slot) + " is out of range";
        return false;
    }
    slot_of_[slots_[slot].key] = kNoSlot;
    return give(slot, key, generation);
}

bool SlotTable::begin_write(uint32_t slot, uint64_t generation, std::string &error) const {
    if (!current(slot, generation, "write", error)) return false;
    const SlotInfo &s = slots_[slot];
    if (s.state != SlotState::kReading || s.pins != 0) {
        error = "refused to write " + describe(slot, s);
        return false;
    }
    return true;
}

bool SlotTable::landed(uint32_t slot, uint64_t generation, std::string &error) {
    if (!current(slot, generation, "landed", error)) return false;
    SlotInfo &s = slots_[slot];
    if (s.state != SlotState::kReading) {
        error = "no read was landing in " + describe(slot, s);
        return false;
    }
    s.state = SlotState::kBinding;
    return true;
}

bool SlotTable::bound(uint32_t slot, uint64_t generation, uint32_t block, std::string &error) {
    if (!current(slot, generation, "bound", error)) return false;
    SlotInfo &s = slots_[slot];
    if (s.state != SlotState::kBinding || block >= kSlotBlocks) {
        error = "cannot record block " + std::to_string(block) + " as bound for " + describe(slot, s);
        return false;
    }
    s.bound |= 1u << block;
    return true;
}

bool SlotTable::publish(uint32_t slot, uint64_t generation, std::string &error) {
    if (!current(slot, generation, "publish", error)) return false;
    SlotInfo &s = slots_[slot];
    if (s.state != SlotState::kBinding || s.bound != kAllBound) {
        error = "cannot publish " + describe(slot, s) + ": bound blocks mask " + std::to_string(s.bound);
        return false;
    }
    s.state = SlotState::kReady;
    s.pins = s.waiters;
    s.waiters = 0;
    if (s.pins) ++pinned_;
    return true;
}

bool SlotTable::abandon(uint32_t slot, uint64_t generation, std::string &error) {
    if (!current(slot, generation, "abandon", error)) return false;
    SlotInfo &s = slots_[slot];
    if (s.state != SlotState::kReading && s.state != SlotState::kBinding) {
        error = "cannot abandon " + describe(slot, s);
        return false;
    }
    slot_of_[s.key] = kNoSlot;
    s.state = SlotState::kFree;
    s.pins = s.waiters = s.holds = s.bound = 0;
    free_.push_back(slot);
    return true;
}

bool SlotTable::pin(uint32_t slot, uint64_t generation, std::string &error) {
    if (!current(slot, generation, "pin", error)) return false;
    SlotInfo &s = slots_[slot];
    if (s.state != SlotState::kReady) {
        error = "cannot pin " + describe(slot, s);
        return false;
    }
    if (s.pins++ == 0) ++pinned_;
    return true;
}

bool SlotTable::unpin(uint32_t slot, uint64_t generation, std::string &error) {
    if (!current(slot, generation, "unpin", error)) return false;
    SlotInfo &s = slots_[slot];
    if (s.state == SlotState::kQuarantined) return true;
    if (s.state != SlotState::kReady || s.pins == 0) {
        error = "no pin to end on " + describe(slot, s);
        return false;
    }
    if (--s.pins == 0) --pinned_;
    return true;
}

bool SlotTable::add_waiter(uint32_t slot, uint64_t generation, std::string &error) {
    if (!current(slot, generation, "wait", error)) return false;
    SlotInfo &s = slots_[slot];
    if (s.state != SlotState::kReading && s.state != SlotState::kBinding) {
        error = "nothing to wait for on " + describe(slot, s);
        return false;
    }
    ++s.waiters;
    return true;
}

bool SlotTable::drop_waiter(uint32_t slot, uint64_t generation, std::string &error) {
    if (!current(slot, generation, "stop waiting", error)) return false;
    SlotInfo &s = slots_[slot];
    if ((s.state != SlotState::kReading && s.state != SlotState::kBinding) || s.waiters == 0) {
        error = "no waiter to drop on " + describe(slot, s);
        return false;
    }
    --s.waiters;
    return true;
}

bool SlotTable::hold(uint32_t slot, uint64_t generation, std::string &error) {
    if (!current(slot, generation, "hold", error)) return false;
    SlotInfo &s = slots_[slot];
    if (s.state != SlotState::kReading && s.state != SlotState::kBinding && s.state != SlotState::kReady) {
        error = "cannot hold " + describe(slot, s);
        return false;
    }
    ++s.holds;
    return true;
}

bool SlotTable::unhold(uint32_t slot, uint64_t generation) {
    if (slot >= slots_.size()) return false;
    SlotInfo &s = slots_[slot];
    if (s.generation != generation || s.holds == 0) return false;
    --s.holds;
    return true;
}

bool SlotTable::quarantine(uint32_t slot, uint64_t generation, std::string &error) {
    if (!current(slot, generation, "quarantine", error)) return false;
    SlotInfo &s = slots_[slot];
    if (s.state == SlotState::kQuarantined) return true;
    if (s.state != SlotState::kReady) {
        error = "cannot quarantine " + describe(slot, s);
        return false;
    }
    slot_of_[s.key] = kNoSlot;
    if (s.pins) --pinned_;
    s.state = SlotState::kQuarantined;
    s.pins = s.waiters = s.holds = 0;
    ++quarantined_;
    return true;
}

void SlotTable::add(uint32_t first, uint32_t count) {
    for (uint32_t s = first + count; s-- > first;) {
        if (s >= slots_.size() || slots_[s].state != SlotState::kAbsent) continue;
        slots_[s].state = SlotState::kFree;
        free_.push_back(s);  // within what init() reserved
        --absent_;
    }
}

bool SlotTable::removable(uint32_t first, uint32_t count) const {
    if (first > slots_.size() || count > slots_.size() - first) return false;
    for (uint32_t s = first; s < first + count; ++s)
        if (slots_[s].state != SlotState::kFree && !evictable(s)) return false;
    return true;
}

bool SlotTable::remove(uint32_t first, uint32_t count) {
    if (!removable(first, count)) return false;
    for (uint32_t s = first; s < first + count; ++s) {
        if (slots_[s].state == SlotState::kReady) slot_of_[slots_[s].key] = kNoSlot;
        slots_[s].state = SlotState::kAbsent;
        slots_[s].bound = 0;
    }
    free_.erase(std::remove_if(free_.begin(), free_.end(), [&](uint32_t s) { return s - first < count; }), free_.end());
    absent_ += count;
    return true;
}

}  // namespace stbl::metal::cache
