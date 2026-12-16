#pragma once

// Synthetic experts placed on a device for the composition tests: the BF16 weights of a fixture
// in one buffer, or its packed F11 slots at chosen offsets with their exceptions bound as the
// whole list or as one window per block.

#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <deque>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/types.h"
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

// BF16 weights of all experts in one buffer; physical position i holds experts[order[i]].
inline bool load_bf16(const Dispatcher &disp,
               const std::vector<RoutedExpertWeights> &experts,
               const std::vector<uint32_t> &order,
               DeviceExperts &out,
               ComputeError &err) {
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
inline bool load_f11(const Dispatcher &disp,
              const PackedRoutedExperts &packed,
              const RoutedShape &shape,
              const std::vector<uint32_t> &order,
              const F11Placement &place,
              DeviceExperts &out,
              ComputeError &err) {
    const size_t n = packed.experts.size();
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

    const uint64_t slot_bytes = packed.experts[0].gate_up.bytes.size() + packed.experts[0].down.bytes.size();
    DeviceBuffer *wbuf = nullptr;
    if (!place.buffer_per_slot) {
        out.buffers.emplace_back();
        wbuf = &out.buffers.back();
        const uint64_t bytes = order.size() * (slot_bytes + place.gap_bytes);
        if (!disp.alloc_shared(bytes, *wbuf, err)) return false;
        memset(wbuf->contents(), 0xC3, bytes);
    }
    for (uint32_t pos = 0; pos < order.size(); ++pos) {
        const size_t e = order[pos];
        const auto &pe = packed.experts[e];
        uint64_t off = pos * (slot_bytes + place.gap_bytes) + place.gap_bytes;
        if (place.buffer_per_slot) {
            out.buffers.emplace_back();
            wbuf = &out.buffers.back();
            if (!disp.alloc_shared(place.gap_bytes + slot_bytes, *wbuf, err)) return false;
            memset(wbuf->contents(), 0xC3, place.gap_bytes + slot_bytes);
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
