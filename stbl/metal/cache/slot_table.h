#pragma once

// The slot states of the expert cache (expert_cache.h): which key each slot of the cache buffer
// holds, under which generation, and who still depends on it. It keeps the rules that
// the Metal dispatcher cannot enforce, because the dispatcher does not see host writes into a slot:
//   - A slot is ready only after every block of its current generation was bound.
//   - A pin names a generation. A slot with a pin is never written, evicted or reused.
//   - A slot given to another key gets a new generation, so a stale pin is refused.
//   - A quarantined slot (a batch whose completion is uncertain read it) is never used again.
//
// States:
//   free         holds nothing
//   reading      given to a key; a reader is filling it, or will
//   binding      the bytes landed; they are being checked and bound
//   ready        every block is bound; lookups may pin it
//   quarantined  withdrawn for good
//   absent       a number without memory, in a table whose slots come and go
//
// Three counts keep a slot from being taken: pins (consumers of a ready slot), waiters (lookups
// waiting for a load, which become pins when the slot is published) and holds (a prefetch round
// that wants the slot kept until its layer routes).
//
// Keys are plain indexes below keys(). Not thread-safe: the cache calls it under its own lock.

#include <stdint.h>

#include <string>
#include <vector>

namespace stbl::metal::cache {

constexpr uint32_t kNoSlot = UINT32_MAX;
// The blocks of a slot that are bound apart: an expert's gate/up projection and its down projection.
constexpr uint32_t kSlotBlocks = 2;

enum class SlotState : uint8_t {
    kFree = 0,
    kReading = 1,
    kBinding = 2,
    kReady = 3,
    kQuarantined = 4,
    kAbsent = 5,
};

const char *slot_state_name(SlotState s);

struct SlotInfo {
    SlotState state = SlotState::kFree;
    uint64_t generation = 0;  // grows each time the slot is given to a key
    uint64_t key = 0;         // meaningful while reading, binding or ready
    uint32_t pins = 0;
    uint32_t waiters = 0;
    uint32_t holds = 0;
    uint32_t bound = 0;       // bit b: block b is bound for this generation
};

class SlotTable {
public:
    // Refuses a capacity of 0, or of kNoSlot and above, and a key space of 0. With `most` above
    // capacity the numbers from capacity to most - 1 exist as well, absent until add().
    bool init(uint32_t capacity, uint64_t keys, std::string &error, uint32_t most = 0);

    // The slots that have memory, the quarantined ones included, and all numbers.
    uint32_t capacity() const { return static_cast<uint32_t>(slots_.size()) - absent_; }
    uint32_t numbers() const { return static_cast<uint32_t>(slots_.size()); }
    uint64_t keys() const { return slot_of_.size(); }
    const SlotInfo &at(uint32_t slot) const { return slots_[slot]; }
    // The slot reading, binding or ready for key, or kNoSlot.
    uint32_t find(uint64_t key) const { return key < slot_of_.size() ? slot_of_[key] : kNoSlot; }
    uint32_t free_slots() const { return static_cast<uint32_t>(free_.size()); }
    uint32_t quarantined_slots() const { return quarantined_; }
    uint32_t pinned_slots() const { return pinned_; }
    // Ready, with no pin, waiter or hold.
    bool evictable(uint32_t slot) const;

    // Gives a free slot to key, in state reading under a new generation. Slots never used go
    // first, lowest number first. Refuses a key out of range or already held, and an empty free list.
    bool place_free(uint64_t key, uint32_t &slot, uint64_t &generation, std::string &error);
    // Gives an evictable slot to key instead of the key it holds, as place_free does.
    bool replace(uint32_t slot, uint64_t key, uint64_t &generation, std::string &error);

    // Whether a reader may write the slot: reading, this generation, no pin.
    bool begin_write(uint32_t slot, uint64_t generation, std::string &error) const;
    // reading -> binding.
    bool landed(uint32_t slot, uint64_t generation, std::string &error);
    // Records that one block of a binding slot was bound.
    bool bound(uint32_t slot, uint64_t generation, uint32_t block, std::string &error);
    // binding -> ready, once every block is bound. The waiters become pins.
    bool publish(uint32_t slot, uint64_t generation, std::string &error);
    // reading or binding -> free. The key, the waiters and the holds are dropped.
    bool abandon(uint32_t slot, uint64_t generation, std::string &error);

    // A consumer of a ready slot. Refuses any other state and a generation that is not current.
    bool pin(uint32_t slot, uint64_t generation, std::string &error);
    // Ends a pin. On a slot quarantined since the pin it does nothing and succeeds.
    bool unpin(uint32_t slot, uint64_t generation, std::string &error);
    // A lookup waiting for a reading or binding slot.
    bool add_waiter(uint32_t slot, uint64_t generation, std::string &error);
    bool drop_waiter(uint32_t slot, uint64_t generation, std::string &error);
    // Keeps a reading, binding or ready slot from eviction until unhold.
    bool hold(uint32_t slot, uint64_t generation, std::string &error);
    // False, changing nothing, when the slot no longer holds this generation or has no hold.
    bool unhold(uint32_t slot, uint64_t generation);

    // ready -> quarantined. The key and every count are dropped; the slot is never free again.
    bool quarantine(uint32_t slot, uint64_t generation, std::string &error);

    // Slots that come and go, `count` from `first`. Neither call allocates. add: absent -> free.
    void add(uint32_t first, uint32_t count);
    // Whether nobody depends on any of them: each is free or evictable.
    bool removable(uint32_t first, uint32_t count) const;
    // free or ready -> absent, if removable. The keys are dropped. Generations go on, so a stale pin
    // stays refused after the slot has returned.
    bool remove(uint32_t first, uint32_t count);

private:
    bool current(uint32_t slot, uint64_t generation, const char *what, std::string &error) const;
    bool give(uint32_t slot, uint64_t key, uint64_t &generation);

    std::vector<SlotInfo> slots_;
    std::vector<uint32_t> slot_of_;  // by key
    std::vector<uint32_t> free_;     // a stack; the top is taken first
    uint32_t quarantined_ = 0;
    uint32_t absent_ = 0;
    uint32_t pinned_ = 0;            // slots with at least one pin
};

}  // namespace stbl::metal::cache
