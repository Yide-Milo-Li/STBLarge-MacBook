#pragma once

#include <stddef.h>
#include <stdint.h>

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

// Checks the packed block at binding.offset_bytes of `buffer` in full: shape, bounds, row
// records chained over exactly [exception_base, exception_base + exception_length), and the
// exception codes of every row matching its record. This is the check that keeps a kernel's
// exception cursor inside the declared range, so it reads the block's bytes (O(rows * k)).
bool validate_f11_k_block(const uint8_t *buffer,
                          uint64_t buffer_bytes,
                          const F11KBinding &binding,
                          ComputeError &err);

// The validated F11 K blocks of one weight buffer. bind() runs validate_f11_k_block once, at
// load time; match() is the per-dispatch lookup and never reads the packed bytes. Rewriting
// packed bytes after bind() leaves a stale binding: bind the block again.
class F11KBindingTable {
public:
    // Drops any binding overlapping the block first, so a failed bind leaves none behind.
    bool bind(const uint8_t *buffer, uint64_t buffer_bytes, const F11KBinding &binding, ComputeError &err);

    bool match(const BufferSlice &weights,
               int32_t rows,
               int32_t k,
               uint64_t exception_base,
               uint64_t exception_length,
               ComputeError &err) const;

    size_t size() const { return bindings_.size(); }

private:
    std::vector<F11KBinding> bindings_;  // sorted by offset_bytes, blocks never overlap
};

bool validate_expert_slot_partition(const stbl::metal::weights::ExpertDescriptor &desc,
                                    uint64_t expected_slot_bytes_or_zero,
                                    ComputeError &err);

}  // namespace stbl::metal::compute
