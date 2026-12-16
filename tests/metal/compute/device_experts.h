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

// exception_buffer_bytes without a sum that can wrap: false when one would.
inline bool checked_exception_buffer_bytes(uint64_t logical_end, uint64_t &bytes) {
    uint64_t slack_end = 0, words_end = 0;
    if (!checked_add_u64(logical_end, f11::kSlack, slack_end) || !checked_add_u64(logical_end & ~3ull, 8ull, words_end)) {
        return false;
    }
    bytes = std::max(slack_end, words_end);
    return true;
}

// The bounded windows of blocks whose exception ranges are `lengths` bytes long, end to end in
// one buffer: each window the exception bytes of its block, the slack after them, up to a
// multiple of 16. Several blocks may name the same range of the list, so the windows are not
// bounded by the list's size: every sum is checked, and false is returned when one would wrap.
inline bool bounded_exception_windows(const std::vector<uint64_t> &lengths,
                                      std::vector<uint64_t> &offsets,
                                      std::vector<uint64_t> &bytes,
                                      uint64_t &total) {
    offsets.assign(lengths.size(), 0);
    bytes.assign(lengths.size(), 0);
    total = 0;
    for (size_t i = 0; i < lengths.size(); ++i) {
        uint64_t need = 0, padded = 0;
        if (!checked_exception_buffer_bytes(lengths[i], need) || !checked_add_u64(need, 15ull, padded)) return false;
        offsets[i] = total;
        bytes[i] = padded & ~15ull;
        if (!checked_add_u64(total, bytes[i], total)) return false;
    }
    return true;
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
    // false records no binding with the dispatcher, for the rejection test. The blocks are
    // validated on the host all the same.
    bool bind = true;
};

// Packed slots, unchanged, at the offsets `place` asks for; physical position i holds
// packed.experts[order[i]]. Exceptions are bound as the whole list or as one window per block.
// Nothing is allocated or copied unless `order` is a permutation of the experts ("order"); every
// block has the size its projection has in `shape`, an exception range inside the list, and row
// records that chain over exactly that range (validate_f11_k_block) ("packed"); and the binding
// mode is one of the two, the gap a multiple of 16, and every buffer to allocate sized without
// a wrap and within the device's maxBufferLength ("place"). `out` must be empty ("out"), and is
// left so on any failure: the slots point into buffers that are kept only when all of them load.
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
    if (!out.buffers.empty() || !out.slots.empty()) return refuse("out", "the experts are loaded into a DeviceExperts in use");
    if (!check_expert_order(order, n, err)) return false;
    if (n == 0) return refuse("packed", "no packed experts to load");
    if (shape.hidden <= 0 || shape.inter <= 0 || shape.inter > INT32_MAX / 2) {
        return refuse("packed", "the shape has no projection sizes");
    }
    // Every slot has the capacity of the shape's two blocks, not of whatever expert 0 holds: a
    // larger block of a later expert would be copied past its slot.
    const uint64_t block_bytes[2] = {f11::expert_block_bytes(shape.inter * 2, shape.hidden),
                                     f11::expert_block_bytes(shape.hidden, shape.inter)};
    const int32_t rows[2] = {shape.inter * 2, shape.hidden}, ks[2] = {shape.hidden, shape.inter};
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
            // The row records of the block against its range, as binding checks them, but before
            // anything is copied: a range inside the list that the records do not chain over
            // would otherwise be refused only at binding, after earlier slots were loaded.
            ComputeError verr;
            const F11KBinding host_block{0, rows[b], ks[b], blocks[b]->exception_base, blocks[b]->exception_length};
            if (!validate_f11_k_block(blocks[b]->bytes.data(), blocks[b]->bytes.size(), host_block, verr)) {
                return refuse("packed", name + ": " + verr.format());
            }
        }
    }
    if (place.mode != ExceptionBindingMode::kGlobalList && place.mode != ExceptionBindingMode::kBoundedWindow) {
        return refuse("place", "exceptions are bound as the global list or as bounded windows, not as " +
                                   std::to_string(static_cast<int>(place.mode)));
    }
    const uint64_t slot_bytes = block_bytes[0] + block_bytes[1];
    uint64_t slot_span = 0, weight_bytes = 0;
    if ((place.gap_bytes % 16ull) != 0 || !checked_add_u64(slot_bytes, place.gap_bytes, slot_span) ||
        !checked_mul_u64(order.size(), slot_span, weight_bytes)) {
        return refuse("place", "a gap of " + std::to_string(place.gap_bytes) +
                                   " bytes is not a multiple of 16 or overflows the slots' buffer");
    }
    // Offset and length of each block's exception slice, gate/up then down per expert, and the
    // size of the exception buffer.
    std::vector<uint64_t> win_off(2 * n, 0), win_len(2 * n, 0);
    uint64_t exc_bytes = 0;
    if (place.mode == ExceptionBindingMode::kGlobalList) {
        if (!checked_exception_buffer_bytes(list_bytes, exc_bytes)) {
            return refuse("place", "an exception list of " + std::to_string(list_bytes) + " bytes overflows its buffer");
        }
        for (size_t i = 0; i < 2 * n; ++i) win_len[i] = exc_bytes;
    } else {
        std::vector<uint64_t> lengths(2 * n);
        for (size_t e = 0; e < n; ++e) {
            lengths[2 * e] = packed.experts[e].gate_up.exception_length;
            lengths[2 * e + 1] = packed.experts[e].down.exception_length;
        }
        if (!bounded_exception_windows(lengths, win_off, win_len, exc_bytes)) {
            return refuse("place", "the bounded exception windows of " + std::to_string(2 * n) + " blocks overflow their buffer");
        }
    }
    // Every buffer within the device's limit before the first is allocated.
    const uint64_t max_bytes = disp.device_caps().max_buffer_length_bytes;
    const uint64_t weight_buffer = place.buffer_per_slot ? slot_span : weight_bytes;
    if (exc_bytes > max_bytes || weight_buffer > max_bytes) {
        return refuse("place", "an exception buffer of " + std::to_string(exc_bytes) + " bytes or a weight buffer of " +
                                   std::to_string(weight_buffer) + " bytes exceeds maxBufferLength " +
                                   std::to_string(max_bytes));
    }

    DeviceExperts built;
    built.buffers.emplace_back();
    DeviceBuffer &exc = built.buffers.back();
    if (!disp.alloc_shared(exc_bytes, exc, err)) return false;
    memset(exc.contents(), 0, exc_bytes);
    if (place.mode == ExceptionBindingMode::kGlobalList) {
        memcpy(exc.contents(), packed.exception_list.data(), packed.exception_list.size());
    } else {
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
        built.buffers.emplace_back();
        wbuf = &built.buffers.back();
        if (!disp.alloc_shared(weight_bytes, *wbuf, err)) return false;
        memset(wbuf->contents(), 0xC3, weight_bytes);
    }
    for (uint32_t pos = 0; pos < order.size(); ++pos) {
        const size_t e = order[pos];
        const auto &pe = packed.experts[e];
        uint64_t off = pos * slot_span + place.gap_bytes;
        if (place.buffer_per_slot) {
            built.buffers.emplace_back();
            wbuf = &built.buffers.back();
            if (!disp.alloc_shared(slot_span, *wbuf, err)) return false;
            memset(wbuf->contents(), 0xC3, slot_span);
            off = place.gap_bytes;
        }
        ReadyExpertSlot s;
        s.expert_id = pe.expert_id;
        s.physical_slot = pos;
        const auto put = [&](const PackedRoutedExperts::Block &blk, int which, ReadyProjection &p) -> bool {
            memcpy(bytes_of(*wbuf) + off, blk.bytes.data(), blk.bytes.size());
            p.layout = WeightLayout::kF11K;
            p.weights = wbuf;
            p.weights_slice = wbuf->slice(off, blk.bytes.size());
            p.exception_mode = place.mode;
            p.exceptions = &exc;
            p.exceptions_slice = exc.slice(win_off[2 * e + which], win_len[2 * e + which]);
            p.exception_base = blk.exception_base;
            p.exception_length = blk.exception_length;
            const F11KBinding binding{off, rows[which], ks[which], blk.exception_base, blk.exception_length};
            off += blk.bytes.size();
            return !place.bind || disp.bind_f11_k_block(*wbuf, binding, err);
        };
        if (!put(pe.gate_up, 0, s.gate_up) || !put(pe.down, 1, s.down)) {
            return false;
        }
        built.slots.push_back(s);
    }
    // A deque keeps its elements where they are when it is swapped: the slots still point into
    // the buffers.
    out.buffers.swap(built.buffers);
    out.slots.swap(built.slots);
    return true;
}

}  // namespace stbl::metal::compute::fixtures
