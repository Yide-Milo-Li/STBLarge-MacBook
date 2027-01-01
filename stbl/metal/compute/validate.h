#pragma once

#include <stddef.h>
#include <stdint.h>

#include <map>
#include <vector>

#include "metal/compute/types.h"
#include "metal/weights/store.h"

namespace stbl::metal::compute {

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t &out) {
    if (a > UINT64_MAX - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

bool validate_buffer_slice(const BufferSlice &s,
                           uint64_t min_bytes,
                           uint64_t required_align,
                           const char *field,
                           ComputeError &err);

bool slices_overlap(const BufferSlice &a, const BufferSlice &b);

bool validate_projection_view(const ProjectionView &view, ComputeError &err);

bool validate_projection_batch(const ProjectionView *views, size_t count, ComputeError &err);

bool validate_decode_view(const DecodeView &view, ComputeError &err);

bool validate_swiglu_view(const SwiGluView &view, ComputeError &err);

bool validate_weighted_sum_view(const WeightedSumView &view, ComputeError &err);

bool validate_combine_view(const CombineView &view, ComputeError &err);

// A buffer range one dispatch reads or writes.
struct SliceUse {
    BufferSlice slice;
    bool write = false;
};

// The buffer ranges of the submissions that were committed and have not completed. Two
// submissions in flight run in no defined order, so neither may write a range the other reads
// or writes; admit() refuses the second one, unless its caller knows that the device runs them in
// order and names the first as `after`. Reads of the same range (weights, a shared input) are free. Not synchronized: callers serialize access (Dispatcher guards its ledger with an
// internal mutex).
class InFlightLedger {
public:
    // False with field "in_flight" when `uses` conflicts with an admitted submission. Leaves the
    // ledger unchanged.
    bool check_available(const std::vector<SliceUse> &uses, ComputeError &err, uint64_t after = 0) const;
    // False with field "in_flight" when `uses` conflicts with an admitted submission. Nothing
    // is recorded then, so the caller can wait for the other submission and commit again.
    // `after` is at most one submission, 0 for none.
    bool admit(uint64_t submission, const std::vector<SliceUse> &uses, ComputeError &err, uint64_t after = 0);
    void release(uint64_t submission);
    size_t in_flight() const { return entries_.size(); }

private:
    struct Entry {
        uint64_t submission = 0;
        std::vector<SliceUse> uses;
    };
    std::vector<Entry> entries_;
};

// Checks the packed block at binding.offset_bytes of `buffer` in full: shape, bounds, row
// records chained over exactly [exception_base, exception_base + exception_length), and the
// exception codes of every row matching its record. This is the check that keeps a kernel's
// exception cursor inside the declared range, so it reads the block's bytes (O(rows * k)).
bool validate_f11_k_block(const uint8_t *buffer,
                          uint64_t buffer_bytes,
                          const F11KBinding &binding,
                          ComputeError &err);

// validate_f11_k_block without the count of the exception codes: shape, bounds and the row
// records chained over exactly the exception range, O(rows). It does not show that a row holds
// as many exception codes as its record says (F11KBlockCheck::kRecords, types.h).
bool validate_f11_k_block_records(const uint8_t *buffer,
                                  uint64_t buffer_bytes,
                                  const F11KBinding &binding,
                                  ComputeError &err);

// What a view of a block bound with `check` needs of its exception slice beyond
// validate_projection_view: after kRecords, f11_k_records_overrun_bytes(k) bytes past the end of
// the block's exception range, so that a kernel's cursor stays inside the slice even when the
// block holds more exception codes than its records count. Field "exceptions".
bool validate_f11_k_exception_guard(F11KBlockCheck check,
                                    ExceptionBindingMode mode,
                                    const BufferSlice &exceptions,
                                    uint64_t exception_base,
                                    uint64_t exception_length,
                                    int32_t k,
                                    ComputeError &err);

using F11KBindingToken = uint64_t;
constexpr F11KBindingToken kInvalidF11KBindingToken = 0;

// Byte span of `binding` inside its weight buffer when its shape is valid, or 1 otherwise.
uint64_t f11_k_binding_span_bytes(const F11KBinding &binding);

// The validated F11 K blocks of one weight buffer. bind() runs validate_f11_k_block once, at
// load time; match() is the per-dispatch lookup and never reads the packed bytes. Rewriting
// packed bytes after bind() leaves a stale binding: bind the block again.
class F11KBindingTable {
public:
    // Drops any binding overlapping the block first, so a failed bind leaves none behind.
    bool bind(const uint8_t *buffer, uint64_t buffer_bytes, const F11KBinding &binding, ComputeError &err);

    // Drops any binding overlapping `binding`.
    void erase_overlapping(const F11KBinding &binding);

    // Records a binding already checked with validate_f11_k_block on the same buffer bytes,
    // dropping any overlapping entries first.
    bool insert_validated(const F11KBinding &binding, ComputeError &err);
    // The same for a binding checked as `check` says: validate_f11_k_block for kFullScan,
    // validate_f11_k_block_records for kRecords. Refuses any other value (field "check").
    bool insert_validated(const F11KBinding &binding, F11KBlockCheck check, ComputeError &err);

    // `out_check`, if given, receives how the matched block was checked; the caller owes the
    // view validate_f11_k_exception_guard for it.
    bool match(const BufferSlice &weights,
               int32_t rows,
               int32_t k,
               uint64_t exception_base,
               uint64_t exception_length,
               ComputeError &err,
               F11KBindingToken *out_token = nullptr,
               F11KBlockCheck *out_check = nullptr) const;

    bool has_token(uint64_t offset_bytes, F11KBindingToken token, ComputeError &err) const;

    size_t size() const { return bindings_.size(); }

private:
    struct Entry {
        F11KBinding binding;
        F11KBindingToken token = kInvalidF11KBindingToken;
        F11KBlockCheck check = F11KBlockCheck::kFullScan;
    };
    std::map<uint64_t, Entry> bindings_;  // keyed by block start, blocks never overlap
    F11KBindingToken next_token_ = 1;
};

// What a kernel subtracts from RecK::start before indexing the bound exception bytes.
inline uint64_t exception_base_sub(ExceptionBindingMode mode, uint64_t exception_base) {
    return mode == ExceptionBindingMode::kBoundedWindow ? exception_base : 0ull;
}

// The exception words each 4-row SIMD-group of a K block spans, computed from the row records
// the way the kernels do: floor((end of row 3 - align_down(start of row 0, 4)) / 4) + 2, with
// exc_base_sub taken off every start first. The alignment is taken after the subtraction, so a
// block can need one word more or less under a bounded window than under the global list.
// `records` is the block's rows * 16 record bytes. False when a record starts below
// exc_base_sub or the rows of a group are out of order.
bool f11_k_group_stage_words(const uint8_t *records,
                             int32_t rows,
                             uint64_t exc_base_sub,
                             std::vector<uint32_t> &group_words,
                             ComputeError &err);

// The words a kernel wrote under kOutputPathStats against what the records predict for a
// kernel with stage_words. A kernel that took another path than predicted, or computed another
// word count, shows up in `mismatches`.
struct F11PathCheck {
    uint32_t groups = 0;
    uint32_t max_words = 0;
    uint32_t predicted_direct = 0;  // groups predicted to read the bound buffer directly
    uint32_t gpu_direct = 0;        // groups whose kernel reported a direct read
    uint32_t mismatches = 0;
    uint32_t first_mismatch_group = 0;
    uint32_t expected_word = 0;
    uint32_t actual_word = 0;
};

F11PathCheck check_f11_k_path_words(const std::vector<uint32_t> &group_words,
                                    uint32_t stage_words,
                                    const uint32_t *gpu_words);

// A kOutputPathStats target for an F11 view: rows / 4 words, 4-byte aligned, clear of every
// buffer the dispatch reads or writes.
bool validate_path_stats_slice(const ProjectionView &view, const BufferSlice &stats, ComputeError &err);

bool validate_expert_slot_partition(const stbl::metal::weights::ExpertDescriptor &desc,
                                    uint64_t expected_slot_bytes_or_zero,
                                    ComputeError &err);

}  // namespace stbl::metal::compute
