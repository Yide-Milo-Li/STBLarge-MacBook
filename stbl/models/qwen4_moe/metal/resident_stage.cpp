#include "models/qwen4_moe/metal/resident_stage.h"

#include <cstring>
#include <string>

#include "metal/compute/validate.h"
#include "safetensors.h"

namespace stbl::models::qwen4_moe::metal {

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::weights;

bool set_err(ComputeError &err, const char *field, const std::string &msg) {
    err.field = field ? field : "";
    err.message = msg;
    return false;
}

bool is_finite_bf16(uint16_t bits) {
    return (bits & 0x7f80u) != 0x7f80u;
}

bool all_finite(const uint16_t *words, size_t n, const char *what, ComputeError &err) {
    for (size_t i = 0; i < n; ++i) {
        if (!is_finite_bf16(words[i])) {
            return set_err(err, "nonfinite",
                           std::string(what) + " holds a nonfinite weight at word " + std::to_string(i));
        }
    }
    return true;
}

struct Sizes {
    size_t experts, hidden, inter;
    size_t router_words() const { return experts * hidden; }
    size_t proj_words() const { return inter * hidden; }  // of each shared projection
    size_t gate_row_words() const { return static_cast<size_t>(kSharedGateRows) * hidden; }
};

bool sizes_of(const MoeSublayerShape &shape, Sizes &out, ComputeError &err) {
    MoeSublayerLayout unused;
    if (!moe_sublayer_layout(shape, kMoeTraceNone, unused, err)) {
        return false;
    }
    out.experts = shape.routed.num_experts;
    out.hidden = static_cast<size_t>(shape.routed.hidden);
    out.inter = static_cast<size_t>(shape.shared_inter);
    return true;
}

// One staged matrix's bytes in a layer's run of device memory.
struct Region {
    uint64_t offset = 0;
    uint64_t bytes = 0;  // without the padding to the next 16-byte boundary
};

struct Regions {
    Region router, shared_gate_up, shared_down, gate_row;
    uint64_t total_bytes = 0;
};

// The layout behind layer_resident_offsets. sizes_of bounds every dimension, so no size of a
// shape it accepts overflows; the arithmetic is checked all the same, and nothing is written to
// `out` before all of it has passed.
bool regions_of(const MoeSublayerShape &shape, Regions &out, ComputeError &err) {
    // The weight store has helpers of the same names.
    using stbl::metal::compute::checked_add_u64;
    using stbl::metal::compute::checked_mul_u64;
    out = Regions{};
    Sizes n{};
    if (!sizes_of(shape, n, err)) {
        return false;
    }
    Regions at;
    uint64_t next = 0;
    const auto take = [&](Region &r, uint64_t rows, uint64_t k) {
        uint64_t words = 0, bytes = 0, padded = 0, end = 0;
        if (!checked_mul_u64(rows, k, words) || !checked_mul_u64(words, 2ull, bytes) ||
            !checked_add_u64(bytes, 15ull, padded) || !checked_add_u64(next, padded & ~15ull, end)) {
            return false;
        }
        r.offset = next;
        r.bytes = bytes;
        next = end;
        return true;
    };
    const uint64_t hidden = n.hidden, inter = n.inter;
    uint64_t gate_up_rows = 0;
    if (!checked_mul_u64(inter, 2ull, gate_up_rows) || !take(at.router, n.experts, hidden) ||
        !take(at.shared_gate_up, gate_up_rows, hidden) || !take(at.shared_down, hidden, inter) ||
        !take(at.gate_row, static_cast<uint64_t>(kSharedGateRows), hidden)) {
        return set_err(err, "shape", "the size of a layer's staged matrices overflows uint64");
    }
    at.total_bytes = next;
    out = at;
    return true;
}

// One 2-D BF16 source tensor of the checkpoint, read whole.
bool read_source(const WeightStore &store,
                 const std::string &name,
                 size_t rows,
                 size_t k,
                 std::vector<uint16_t> &words,
                 uint64_t &bytes_read,
                 ComputeError &err) {
    SourceTensorDescriptor desc;
    Error werr;
    if (!store.locate_source(name, desc, werr)) {
        return set_err(err, "locate_source", werr.format());
    }
    const uint64_t need = static_cast<uint64_t>(rows) * k * 2ull;
    if (desc.dtype != DT_BF16 || desc.rank != 2 || static_cast<size_t>(desc.rows) != rows ||
        static_cast<size_t>(desc.k) != k || desc.source_range.length != need) {
        return set_err(err, "source_shape",
                       name + " is not a BF16 matrix of " + std::to_string(rows) + " x " + std::to_string(k));
    }
    words.resize(rows * k);
    if (!store.read_into(desc.source_range, reinterpret_cast<uint8_t *>(words.data()), need, werr)) {
        return set_err(err, "read_source", werr.format());
    }
    bytes_read += need;
    return true;
}

// One resident tensor, decoded from the resident store and compared with the checkpoint.
bool read_resident(const WeightStore &store,
                   const std::string &name,
                   size_t rows,
                   size_t k,
                   std::vector<uint16_t> &words,
                   uint64_t &bytes_read,
                   ComputeError &err) {
    ResidentDescriptor desc;
    Error werr;
    if (!store.locate_resident(name, desc, werr)) {
        return set_err(err, "locate_resident", werr.format());
    }
    const uint64_t raw_bytes = static_cast<uint64_t>(rows) * k * 2ull;
    if (static_cast<size_t>(desc.rows) != rows || static_cast<size_t>(desc.k) != k ||
        desc.raw_bf16_bytes != raw_bytes || desc.source_range.length != raw_bytes) {
        return set_err(err, "resident_shape",
                       name + " is not a resident matrix of " + std::to_string(rows) + " x " + std::to_string(k));
    }
    std::vector<uint16_t> source(rows * k);
    if (!store.read_into(desc.source_range, reinterpret_cast<uint8_t *>(source.data()), raw_bytes, werr)) {
        return set_err(err, "read_source", werr.format());
    }
    bytes_read += raw_bytes;
    words.assign(rows * k, 0);
    if (desc.storage == ResidentStorageKind::kSkippedBf16) {
        // The converter left this tensor in the checkpoint: the source is all there is.
        if (!WeightStore::decode_resident_into(desc, reinterpret_cast<const uint8_t *>(source.data()), raw_bytes,
                                               words.data(), words.size(), true, werr)) {
            return set_err(err, "decode_resident", werr.format());
        }
    } else {
        std::vector<uint8_t> packed(desc.packed_range.length);
        if (!store.read_into(desc.packed_range, packed.data(), packed.size(), werr)) {
            return set_err(err, "read_resident", werr.format());
        }
        bytes_read += packed.size();
        if (!WeightStore::decode_resident_into(desc, packed.data(), packed.size(), words.data(), words.size(), true,
                                               werr)) {
            return set_err(err, "decode_resident", werr.format());
        }
    }
    for (size_t i = 0; i < words.size(); ++i) {
        if (words[i] != source[i]) {
            return set_err(err, "resident_mismatch",
                           name + " differs from the checkpoint at word " + std::to_string(i));
        }
    }
    return true;
}

}  // namespace

bool assemble_layer_residents(const MoeSublayerShape &shape,
                              const LayerResidentSources &src,
                              uint32_t layer,
                              LayerResidents &out,
                              ComputeError &err) {
    out = LayerResidents{};
    err = ComputeError{};
    Sizes n{};
    if (!sizes_of(shape, n, err)) {
        return false;
    }
    if (!src.router || !src.shared_gate || !src.shared_up || !src.shared_down || !src.gate_row) {
        return set_err(err, "sources", "a source matrix of the layer is missing");
    }
    if (!all_finite(src.router, n.router_words(), "the router", err) ||
        !all_finite(src.shared_gate, n.proj_words(), "the shared gate projection", err) ||
        !all_finite(src.shared_up, n.proj_words(), "the shared up projection", err) ||
        !all_finite(src.shared_down, n.proj_words(), "the shared down projection", err) ||
        !all_finite(src.gate_row, n.hidden, "the shared expert's gate", err)) {
        return false;
    }
    out.layer = layer;
    out.router.assign(src.router, src.router + n.router_words());
    out.shared_gate_up.resize(2 * n.proj_words());
    memcpy(out.shared_gate_up.data(), src.shared_gate, n.proj_words() * 2);
    memcpy(out.shared_gate_up.data() + n.proj_words(), src.shared_up, n.proj_words() * 2);
    out.shared_down.assign(src.shared_down, src.shared_down + n.proj_words());
    out.gate_row.assign(n.gate_row_words(), 0);  // +0.0 in every row after the first
    memcpy(out.gate_row.data(), src.gate_row, n.hidden * 2);
    return true;
}

bool load_layer_residents(const WeightStore &store,
                          uint32_t layer,
                          const MoeSublayerShape &shape,
                          LayerResidents &out,
                          ComputeError &err) {
    out = LayerResidents{};
    err = ComputeError{};
    Sizes n{};
    if (!sizes_of(shape, n, err)) {
        return false;
    }
    const std::string mlp = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
    std::vector<uint16_t> router, gate, up, down, gate_row;
    uint64_t bytes_read = 0;
    if (!read_source(store, mlp + "gate.weight", n.experts, n.hidden, router, bytes_read, err) ||
        !read_source(store, mlp + "shared_expert_gate.weight", 1, n.hidden, gate_row, bytes_read, err) ||
        !read_resident(store, mlp + "shared_expert.gate_proj.weight", n.inter, n.hidden, gate, bytes_read, err) ||
        !read_resident(store, mlp + "shared_expert.up_proj.weight", n.inter, n.hidden, up, bytes_read, err) ||
        !read_resident(store, mlp + "shared_expert.down_proj.weight", n.hidden, n.inter, down, bytes_read, err)) {
        return false;
    }
    const LayerResidentSources src{router.data(), gate.data(), up.data(), down.data(), gate_row.data()};
    if (!assemble_layer_residents(shape, src, layer, out, err)) {
        return false;
    }
    out.store_bytes_read = bytes_read;
    return true;
}

bool layer_resident_offsets(const MoeSublayerShape &shape, LayerResidentOffsets &out, ComputeError &err) {
    out = LayerResidentOffsets{};
    Regions at;
    if (!regions_of(shape, at, err)) {
        return false;
    }
    out.router = at.router.offset;
    out.shared_gate_up = at.shared_gate_up.offset;
    out.shared_down = at.shared_down.offset;
    out.gate_row = at.gate_row.offset;
    out.total_bytes = at.total_bytes;
    return true;
}

bool describe_layer_resident_ranges(BufferId buffer_id,
                                    uint64_t buffer_bytes,
                                    uint64_t base_offset,
                                    const MoeSublayerShape &shape,
                                    ReadyRouter &router,
                                    ReadySharedExpert &shared,
                                    ComputeError &err) {
    router = ReadyRouter{};
    shared = ReadySharedExpert{};
    Regions at;
    if (!regions_of(shape, at, err)) {
        return false;
    }
    if (buffer_id == kInvalidBufferId) {
        return set_err(err, "residents", "the staged matrices' buffer is not valid");
    }
    if ((base_offset % 16ull) != 0) {
        return set_err(err, "residents",
                       "base offset " + std::to_string(base_offset) + " is not aligned to 16 bytes");
    }
    // In this order no sum is formed that could wrap: a base past the end is refused before the
    // room after it is measured.
    if (base_offset > buffer_bytes || at.total_bytes > buffer_bytes - base_offset) {
        return set_err(err, "residents",
                       "a layer's staged matrices need " + std::to_string(at.total_bytes) + " bytes at offset " +
                           std::to_string(base_offset) + " of a buffer of " + std::to_string(buffer_bytes));
    }
    const auto bf16 = [&](const Region &r) {
        ReadyProjection p;
        p.layout = WeightLayout::kBf16RowMajor;
        p.weights_slice = BufferSlice{buffer_id, buffer_bytes, base_offset + r.offset, r.bytes};
        return p;
    };
    router.weights = bf16(at.router);
    shared.gate_up = bf16(at.shared_gate_up);
    shared.down = bf16(at.shared_down);
    shared.gate_row = bf16(at.gate_row);
    return true;
}

bool copy_layer_residents(const LayerResidents &res,
                          const MoeSublayerShape &shape,
                          uint8_t *dst,
                          uint64_t dst_bytes,
                          ComputeError &err) {
    err = ComputeError{};
    Sizes n{};
    if (!sizes_of(shape, n, err)) {
        return false;
    }
    if (res.router.size() != n.router_words() || res.shared_gate_up.size() != 2 * n.proj_words() ||
        res.shared_down.size() != n.proj_words() || res.gate_row.size() != n.gate_row_words()) {
        return set_err(err, "residents", "the staged matrices do not have the sizes of the shape");
    }
    // Rows 1 to kSharedGateRows - 1 of the gate are padding, +0.0 in every word as
    // assemble_layer_residents makes them. Any other word, -0.0 included, means the gate is not
    // one the stage made, and nothing is copied.
    for (size_t i = n.hidden; i < res.gate_row.size(); ++i) {
        if (res.gate_row[i] != 0x0000u) {
            return set_err(err, "gate_row_padding",
                           "a pad row of the shared expert's gate is not +0.0 at word " + std::to_string(i));
        }
    }
    LayerResidentOffsets at;
    if (!layer_resident_offsets(shape, at, err)) {
        return false;
    }
    if (!dst || dst_bytes < at.total_bytes) {
        return set_err(err, "dst",
                       "a layer's staged matrices need " + std::to_string(at.total_bytes) + " bytes, got " +
                           std::to_string(dst_bytes));
    }
    memcpy(dst + at.router, res.router.data(), res.router.size() * 2);
    memcpy(dst + at.shared_gate_up, res.shared_gate_up.data(), res.shared_gate_up.size() * 2);
    memcpy(dst + at.shared_down, res.shared_down.data(), res.shared_down.size() * 2);
    memcpy(dst + at.gate_row, res.gate_row.data(), res.gate_row.size() * 2);
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
