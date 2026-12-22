#include "models/qwen4_moe/metal/gpu_routing.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

bool encode_gpu_routing(const Dispatcher &dispatcher, CommandBatch &batch, GpuRoutingShape shape,
                        const DeviceBuffer &logits, const DeviceBuffer &rows,
                        const DeviceBuffer &packet, ComputeError &err) {
    if (!shape.valid()) {
        err = {"shape", "expected 1..8 columns, 32..1024 experts in multiples of 32 and K in 1..8"};
        return false;
    }
    if (&logits == &packet || &logits == &rows || &rows == &packet) {
        err = {"buffers", "GPU routing needs distinct logits, scratch and packet buffers"};
        return false;
    }
    const auto scratch = rows.slice(0, shape.rows_bytes());
    const KernelBuffer select[] = {{&logits, logits.slice(0, shape.logits_bytes()), false},
                                   {&rows, scratch, true}};
    const KernelBuffer collect[] = {{&rows, scratch, false},
                                    {&packet, packet.slice(0, shape.packet_words() * sizeof(uint32_t)), true}};
    return dispatcher.encode_kernel(batch, kGpuRoutingLibrary, "qw_route_rows", select, 2,
                                    &shape, sizeof(shape), {shape.columns, 32}, err) &&
           dispatcher.encode_kernel(batch, kGpuRoutingLibrary, "qw_route_union", collect, 2,
                                    &shape, sizeof(shape), {1, 1}, err);
}

}  // namespace stbl::models::qwen4_moe::metal
