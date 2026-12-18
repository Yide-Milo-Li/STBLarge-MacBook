#pragma once

#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/moe_chain.h"

namespace stbl::models::qwen4_moe::metal {

// One stable allocation per layer, in projection order, with a local
// exception list. Keep the owner alive while using its descriptors.
// The optional BF16 control is a second allocation for comparisons only.
class ResidentMoeLayer {
public:
    static bool load(const stbl::metal::compute::Dispatcher &dispatcher,
                     const stbl::metal::weights::WeightStore &store, uint32_t layer, bool include_control,
                     std::unique_ptr<ResidentMoeLayer> &out, stbl::metal::compute::ComputeError &err);
    const MoeChainLayer &packed() const { return packed_; }
    const MoeChainLayer &control() const { return control_; }
    uint64_t packed_bytes() const { return slab_.bytes(); }
    uint64_t control_bytes() const { return raw_.valid() ? raw_.bytes() + shared_bytes_ : 0; }

    ResidentMoeLayer(const ResidentMoeLayer &) = delete;
    ResidentMoeLayer &operator=(const ResidentMoeLayer &) = delete;

private:
    ResidentMoeLayer() = default;
    stbl::metal::compute::DeviceBuffer slab_, raw_;
    uint64_t shared_bytes_ = 0;
    MoeChainLayer packed_, control_;
};

}  // namespace stbl::models::qwen4_moe::metal
