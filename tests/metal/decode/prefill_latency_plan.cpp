// Use the engine's Qwen4 layout and planner without opening a model or a device.
#include <iostream>

#include "models/qwen4_moe/metal/prefill_storage.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

int main() {
    auto shape = kQwen4RoutedShape;
    ModelShape model;
    model.hidden = shape.hidden;
    model.inter = shape.inter;
    model.top_k = shape.top_k;
    model.experts = shape.num_experts;
    model.streams = 4;
    shape.top_k = 1;  // the planner charges one rank's scratch for every selected expert
    ComputeError error;
    RoutedScratchLayout rank;
    if (!routed_scratch_layout(shape, kRoutedTraceNone, rank, error)) return 1;

    uint64_t budget;
    bool packed;
    PrefillSpanLimits limits;
    if (!(std::cin >> budget >> packed >> limits.cap >> limits.short_tail)) return 1;
    uint32_t length;
    while (std::cin >> length)
        std::cout << prefill_storage(model, rank, length, budget, packed, limits).capacity << '\n';
    return std::cin.eof() ? 0 : 1;
}
