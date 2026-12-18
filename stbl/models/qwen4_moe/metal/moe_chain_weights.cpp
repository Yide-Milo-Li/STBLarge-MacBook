#include "models/qwen4_moe/metal/moe_chain_weights.h"

#include <cstring>
#include <utility>

#include "core/f11_format.h"
#include "models/qwen4_moe/metal/expert_single.h"
#include "models/qwen4_moe/metal/resident_stage.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;
using namespace stbl::metal::weights;

bool ResidentMoeLayer::load(const Dispatcher &dispatcher, const WeightStore &store, uint32_t layer,
                            bool include_control, std::unique_ptr<ResidentMoeLayer> &out, ComputeError &err) {
    out.reset();
    const auto fail = [&](const std::string &reason) {
        err = {"resident_layer", reason};
        return false;
    };
    constexpr auto shape = kQwen4MoeSublayerShape;
    constexpr uint64_t n = shape.routed.num_experts;
    constexpr int32_t rows[] = {shape.routed.inter * 2, shape.routed.hidden};
    constexpr int32_t cols[] = {shape.routed.hidden, shape.routed.inter};
    const uint64_t gu = f11::expert_block_bytes(rows[0], cols[0]);
    const uint64_t dn = f11::expert_block_bytes(rows[1], cols[1]);
    constexpr uint64_t raw_gu = 2ull * rows[0] * cols[0], raw_dn = 2ull * rows[1] * cols[1];
    LayerResidentOffsets offsets;
    LayerResidents residents;
    if (!layer_resident_offsets(shape, offsets, err) ||
        !load_layer_residents(store, layer, shape, residents, err)) return false;

    uint64_t exception_bytes = 0;
    for (uint32_t e = 0; e < n; ++e) {
        ExpertDescriptor d;
        Error we;
        if (!store.locate_expert(ExpertGroup::kMain, layer, e, d, we)) return fail(we.format());
        if (d.combined_exception_range.length > UINT32_MAX - exception_bytes)
            return fail("exception list exceeds row cursor range");
        exception_bytes += d.combined_exception_range.length;
    }
    // [router/shared] [all gate/up] [all down] [per-layer exceptions + guard]
    const uint64_t base = offsets.total_bytes;
    const uint64_t esc = base + n * (gu + dn);
    std::unique_ptr<ResidentMoeLayer> owner(new ResidentMoeLayer);
    auto &slab = owner->slab_;
    auto &raw = owner->raw_;
    auto &packed = owner->packed_;
    auto &control = owner->control_;
    if (!dispatcher.alloc_shared(esc + exception_bytes + f11::kSlack, slab, err) ||
        !copy_layer_residents(residents, shape, static_cast<uint8_t *>(slab.contents()), base, err) ||
        !describe_layer_residents(slab, 0, shape, packed.router, packed.shared, err)) return false;
    packed.slots.resize(n);
    owner->shared_bytes_ = base;
    if (include_control) {
        if (!dispatcher.alloc_shared(n * (raw_gu + raw_dn), raw, err)) return false;
        control.router = packed.router;
        control.shared = packed.shared;
        control.slots.resize(n);
    }

    auto *bytes = static_cast<uint8_t *>(slab.contents());
    uint64_t cursor = 0;
    for (uint32_t e = 0; e < n; ++e) {
        ValidatedExpertSlot slot;
        if (!load_and_validate_expert_slot(store, ExpertGroup::kMain, layer, e, gu + dn, true, slot, err))
            return false;
        auto &s = packed.slots[e];
        s.expert_id = s.physical_slot = e;
        const auto &window = slot.desc.combined_exception_range;
        if (window.length > exception_bytes - cursor || slot.combined_exceptions.size() < window.length)
            return fail("inconsistent exception list length");
        memcpy(bytes + esc + cursor, slot.combined_exceptions.data(), window.length);
        for (unsigned p = 0; p < 2; ++p) {
            const auto &d = slot.desc.projections[p];
            if (d.rows != rows[p] || d.k != cols[p] || d.packed_bytes != (p ? dn : gu) ||
                d.raw_bf16_bytes != (p ? raw_dn : raw_gu)) return fail("unexpected projection shape");
            const uint64_t pos = base + (p ? n * gu + e * dn : e * gu);
            memcpy(bytes + pos, slot.slot_packed.data() + d.relative_offset, d.packed_bytes);
            // Translate only the absolute start in each row record. The
            // original bytes passed CRC and source parity above. Bind the
            // relocated copy with a full record and code scan below.
            auto *records = bytes + pos + f11::dense_bytes_k(d.rows, d.k);
            for (int32_t r = 0; r < d.rows; ++r) {
                f11::RecK rec;
                auto *addr = records + r * f11::kRecK;
                memcpy(&rec, addr, sizeof(rec));
                if (rec.start < window.offset || rec.start - window.offset > window.length)
                    return fail("row cursor outside expert");
                rec.start = static_cast<uint32_t>(cursor + (rec.start - window.offset));
                memcpy(addr, &rec, sizeof(rec));
            }
            auto &b = p ? s.down : s.gate_up;
            b.weights = b.exceptions = &slab;
            b.weights_slice = slab.slice(pos, d.packed_bytes);
            b.exceptions_slice = slab.slice(esc, exception_bytes + f11::kSlack);
            b.exception_mode = ExceptionBindingMode::kGlobalList;
            b.exception_base = cursor + (d.exception_range.offset - window.offset);
            b.exception_length = d.exception_range.length;
            if (!dispatcher.bind_f11_k_block(slab, {pos, d.rows, d.k, b.exception_base, b.exception_length}, err))
                return false;
            if (include_control) {
                // The record starts changed, so the original CRC no longer
                // applies. Check the relocated image against every source word.
                auto local = d;
                local.exception_range.offset = b.exception_base;
                auto &decoded = slot.cpu_decoded_bf16[p];
                Error we;
                if (!WeightStore::decode_expert_projection_into(
                        local, bytes + pos, d.packed_bytes, bytes + esc + b.exception_base, b.exception_length,
                        decoded.data(), decoded.size(), false, we)) return fail(we.format());
                if (decoded != slot.source_bf16[p]) return fail("relocated BF16 mismatch");
                auto &c = control.slots[e];
                c.expert_id = c.physical_slot = e;
                auto &a = p ? c.down : c.gate_up;
                const uint64_t off = p ? n * raw_gu + e * raw_dn : e * raw_gu;
                a.layout = WeightLayout::kBf16RowMajor;
                a.weights = &raw;
                a.weights_slice = raw.slice(off, d.raw_bf16_bytes);
                memcpy(static_cast<uint8_t *>(raw.contents()) + off, slot.source_bf16[p].data(), d.raw_bf16_bytes);
            }
        }
        cursor += window.length;
    }
    if (cursor != exception_bytes) return fail("exception list incomplete");
    memset(bytes + esc + cursor, 0, f11::kSlack);
    out = std::move(owner);
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
