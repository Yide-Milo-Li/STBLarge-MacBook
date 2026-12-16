#pragma once

#include <stddef.h>
#include <stdint.h>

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

bool validate_expert_slot_partition(const stbl::metal::weights::ExpertDescriptor &desc,
                                    uint64_t expected_slot_bytes_or_zero,
                                    ComputeError &err);

}  // namespace stbl::metal::compute
