#pragma once

// Synthetic experts placed on a device for the composition tests: the BF16 weights of a fixture
// in one buffer, or its packed F11 slots at chosen offsets with their exceptions bound as the
// whole list or as one window per block.

#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <deque>
#include <string>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/routed_experts.h"
#include "routed_fixtures.h"

namespace stbl::metal::compute::fixtures {

using stbl::models::qwen4_moe::metal::ReadyExpertSlot;
using stbl::models::qwen4_moe::metal::ReadyProjection;
using stbl::models::qwen4_moe::metal::RoutedShape;

inline uint8_t *bytes_of(const DeviceBuffer &b) {
    return static_cast<uint8_t *>(b.contents());
}

inline uint64_t exception_buffer_bytes(uint64_t logical_end) {
    return std::max(logical_end + f11::kSlack, (logical_end & ~3ull) + 8ull);
}

// One arrangement of a fixture on the device. Slots point into `buffers`, so an instance stays
// where it was built.
struct DeviceExperts {
    std::deque<DeviceBuffer> buffers;
    std::vector<ReadyExpertSlot> slots;  // in physical order

    DeviceExperts() = default;
    DeviceExperts(const DeviceExperts &) = delete;
    DeviceExperts &operator=(const DeviceExperts &) = delete;
};

// `order` places every one of `count` experts exactly once: a permutation of 0 .. count - 1.
// An index out of range would be read out of bounds, and a repeated one would load an expert
// twice and leave another out while the load still reported success. False with field "order".
inline bool check_expert_order(const std::vector<uint32_t> &order, size_t count, ComputeError &err) {
    const auto refuse = [&](const std::string &msg) {
        err.field = "order";
        err.message = msg;
        return false;
    };
    if (order.size() != count) {
        return refuse("the order places " + std::to_string(order.size()) + " experts of " + std::to_string(count));
    }
    std::vector<bool> placed(count, false);
    for (size_t pos = 0; pos < order.size(); ++pos) {
        const uint32_t idx = order[pos];
        if (idx >= count) {
            return refuse("position " + std::to_string(pos) + " names expert index " + std::to_string(idx) + " of " +
                          std::to_string(count));
        }
        if (placed[idx]) {
            return refuse("expert index " + std::to_string(idx) + " is placed twice, again at position " +
                          std::to_string(pos));
        }
        placed[idx] = true;
    }
    return true;
}

// BF16 weights of all experts in one buffer; physical position i holds experts[order[i]].
// `order` must be a permutation of the experts ("order").
inline bool load_bf16(const Dispatcher &disp,
               const std::vector<RoutedExpertWeights> &experts,
               const std::vector<uint32_t> &order,
               DeviceExperts &out,
               ComputeError &err) {
    if (!check_expert_order(order, experts.size(), err)) return false;
    uint64_t total = 0;
    for (uint32_t idx : order) total += (experts[idx].gate_up.size() + experts[idx].down.size()) * 2ull;
    out.buffers.emplace_back();
    DeviceBuffer &buf = out.buffers.back();
    if (!disp.alloc_shared(total, buf, err)) return false;
    uint64_t at = 0;
    for (uint32_t pos = 0; pos < order.size(); ++pos) {
        const auto &e = experts[order[pos]];
        ReadyExpertSlot s;
        s.expert_id = e.expert_id;
        s.physical_slot = pos;
        const auto put = [&](const std::vector<uint16_t> &w, ReadyProjection &p) {
            memcpy(bytes_of(buf) + at, w.data(), w.size() * 2ull);
            p.layout = WeightLayout::kBf16RowMajor;
            p.weights = &buf;
            p.weights_slice = buf.slice(at, w.size() * 2ull);
            at += w.size() * 2ull;
        };
        put(e.gate_up, s.gate_up);
        put(e.down, s.down);
        out.slots.push_back(s);
    }
    return true;
}

struct F11Placement {
    ExceptionBindingMode mode = ExceptionBindingMode::kGlobalList;
    bool buffer_per_slot = false;
    uint64_t gap_bytes = 0;  // before every slot; a multiple of 16
    bool bind = true;        // false leaves the blocks unvalidated, for the rejection test
};

// Packed slots, unchanged, at the offsets `place` asks for; physical position i holds
// packed.experts[order[i]]. Exceptions are bound as the whole list or as one window per block.
// Nothing is allocated or copied unless `order` is a permutation of the experts ("order"), every
// block has the size its projection has in `shape` and an exception range inside the list
// ("packed"), and the sizes to allocate fit in 64 bits ("place").
inline bool load_f11(const Dispatcher &disp,
              const PackedRoutedExperts &packed,
              const RoutedShape &shape,
              const std::vector<uint32_t> &order,
              const F11Placement &place,
              DeviceExperts &out,
              ComputeError &err) {
    const size_t n = packed.experts.size();
    const auto refuse = [&](const char *field, const std::string &msg) {
        err.field = field;
        err.message = msg;
        return false;
    };
    if (!check_expert_order(order, n, err)) return false;
    if (n == 0) return refuse("packed", "no packed experts to load");
    if (shape.hidden <= 0 || shape.inter <= 0 || shape.inter > INT32_MAX / 2) {
        return refuse("packed", "the shape has no projection sizes");
    }
    // Every slot has the capacity of the shape's two blocks, not of whatever expert 0 holds: a
    // larger block of a later expert would be copied past its slot.
    const uint64_t block_bytes[2] = {f11::expert_block_bytes(shape.inter * 2, shape.hidden),
                                     f11::expert_block_bytes(shape.hidden, shape.inter)};
    const uint64_t list_bytes = packed.exception_list.size();
    for (size_t e = 0; e < n; ++e) {
        const PackedRoutedExperts::Block *blocks[2] = {&packed.experts[e].gate_up, &packed.experts[e].down};
        for (int b = 0; b < 2; ++b) {
            const std::string name = "expert index " + std::to_string(e) + (b == 0 ? " gate/up" : " down");
            if (blocks[b]->bytes.size() != block_bytes[b]) {
                return refuse("packed", name + " has " + std::to_string(blocks[b]->bytes.size()) + " packed bytes, not " +
                                            std::to_string(block_bytes[b]));
            }
            // In this order no sum is formed that could wrap.
            if (blocks[b]->exception_base > list_bytes || blocks[b]->exception_length > list_bytes - blocks[b]->exception_base) {
                return refuse("packed", name + " has exceptions [" + std::to_string(blocks[b]->exception_base) + ", +" +
                                            std::to_string(blocks[b]->exception_length) + ") outside a list of " +
                                            std::to_string(list_bytes) + " bytes");
            }
        }
    }
    const uint64_t slot_bytes = block_bytes[0] + block_bytes[1];
    uint64_t slot_span = 0, weight_bytes = 0;
    if ((place.gap_bytes % 16ull) != 0 || !checked_add_u64(slot_bytes, place.gap_bytes, slot_span) ||
        !checked_mul_u64(order.size(), slot_span, weight_bytes)) {
        return refuse("place", "a gap of " + std::to_string(place.gap_bytes) +
                                   " bytes is not a multiple of 16 or overflows the slots' buffer");
    }
    out.buffers.emplace_back();
    DeviceBuffer &exc = out.buffers.back();
    // Offset and length of each block's exception slice, gate/up then down per expert.
    std::vector<uint64_t> win_off(2 * n, 0), win_len(2 * n, 0);
    if (place.mode == ExceptionBindingMode::kGlobalList) {
        const uint64_t bytes = exception_buffer_bytes(packed.exception_list.size());
        if (!disp.alloc_shared(bytes, exc, err)) return false;
        memset(exc.contents(), 0, bytes);
        memcpy(exc.contents(), packed.exception_list.data(), packed.exception_list.size());
        for (size_t i = 0; i < 2 * n; ++i) win_len[i] = bytes;
    } else {
        uint64_t total = 0;
        for (size_t e = 0; e < n; ++e) {
            const uint64_t lens[2] = {packed.experts[e].gate_up.exception_length, packed.experts[e].down.exception_length};
            for (int b = 0; b < 2; ++b) {
                win_off[2 * e + b] = total;
                win_len[2 * e + b] = (exception_buffer_bytes(lens[b]) + 15ull) & ~15ull;
                total += win_len[2 * e + b];
            }
        }
        if (!disp.alloc_shared(total, exc, err)) return false;
        memset(exc.contents(), 0, total);
        for (size_t e = 0; e < n; ++e) {
            const PackedRoutedExperts::Block *blocks[2] = {&packed.experts[e].gate_up, &packed.experts[e].down};
            for (int b = 0; b < 2; ++b) {
                memcpy(bytes_of(exc) + win_off[2 * e + b], packed.exception_list.data() + blocks[b]->exception_base,
                       blocks[b]->exception_length);
            }
        }
    }

    DeviceBuffer *wbuf = nullptr;
    if (!place.buffer_per_slot) {
        out.buffers.emplace_back();
        wbuf = &out.buffers.back();
        const uint64_t bytes = weight_bytes;
        if (!disp.alloc_shared(bytes, *wbuf, err)) return false;
        memset(wbuf->contents(), 0xC3, bytes);
    }
    for (uint32_t pos = 0; pos < order.size(); ++pos) {
        const size_t e = order[pos];
        const auto &pe = packed.experts[e];
        uint64_t off = pos * slot_span + place.gap_bytes;
        if (place.buffer_per_slot) {
            out.buffers.emplace_back();
            wbuf = &out.buffers.back();
            if (!disp.alloc_shared(slot_span, *wbuf, err)) return false;
            memset(wbuf->contents(), 0xC3, slot_span);
            off = place.gap_bytes;
        }
        ReadyExpertSlot s;
        s.expert_id = pe.expert_id;
        s.physical_slot = pos;
        const auto put = [&](const PackedRoutedExperts::Block &blk, int which, int32_t rows, int32_t k,
                             ReadyProjection &p) -> bool {
            memcpy(bytes_of(*wbuf) + off, blk.bytes.data(), blk.bytes.size());
            p.layout = WeightLayout::kF11K;
            p.weights = wbuf;
            p.weights_slice = wbuf->slice(off, blk.bytes.size());
            p.exception_mode = place.mode;
            p.exceptions = &exc;
            p.exceptions_slice = exc.slice(win_off[2 * e + which], win_len[2 * e + which]);
            p.exception_base = blk.exception_base;
            p.exception_length = blk.exception_length;
            const F11KBinding binding{off, rows, k, blk.exception_base, blk.exception_length};
            off += blk.bytes.size();
            return !place.bind || disp.bind_f11_k_block(*wbuf, binding, err);
        };
        if (!put(pe.gate_up, 0, shape.inter * 2, shape.hidden, s.gate_up) ||
            !put(pe.down, 1, shape.hidden, shape.inter, s.down)) {
            return false;
        }
        out.slots.push_back(s);
    }
    return true;
}

}  // namespace stbl::metal::compute::fixtures
