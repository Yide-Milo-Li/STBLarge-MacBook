// Test-only dispatcher. Compile the candidate source as C++ and use the
// independent ordered GEMV reference for the split control.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "metal/compute/reference.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/wide_gdn_projection.h"

namespace sim {
#include "models/qwen4_moe/metal/kernels_qwen4_wide_gdn.metal"
#undef kernel
#undef constant
#undef device
}  // namespace sim

namespace stbl::metal::compute {

struct DeviceBuffer::Impl {
    BufferId id;
    std::vector<uint8_t> data;
};
DeviceBuffer::DeviceBuffer() = default;
DeviceBuffer::~DeviceBuffer() = default;
BufferId DeviceBuffer::id() const { return impl_ ? impl_->id : kInvalidBufferId; }
uint64_t DeviceBuffer::bytes() const { return impl_ ? impl_->data.size() : 0; }
void *DeviceBuffer::contents() const { return impl_->data.data(); }
BufferSlice DeviceBuffer::slice(uint64_t offset, uint64_t length) const { return {id(), bytes(), offset, length}; }

struct CommandBatch::Impl {
    std::vector<std::function<void()>> ops;
};
CommandBatch::CommandBatch() = default;
CommandBatch::~CommandBatch() = default;
uint32_t CommandBatch::dispatches() const { return impl_ ? impl_->ops.size() : 0; }

struct Dispatcher::Impl {
    DeviceCapabilities caps;
    CompilerSettings settings;
    BufferId last_id = 0;
    std::string library;
};
Dispatcher::Dispatcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dispatcher::~Dispatcher() = default;
bool Dispatcher::create(const std::string &, const std::string &, std::unique_ptr<Dispatcher> &out, ComputeError &) {
    auto impl = std::make_unique<Impl>();
    impl->caps.thread_execution_width = 32;
    out.reset(new Dispatcher(std::move(impl)));
    return true;
}
const DeviceCapabilities &Dispatcher::device_caps() const { return impl_->caps; }
const CompilerSettings &Dispatcher::compiler_settings() const { return impl_->settings; }
std::string Dispatcher::library_sha256(const std::string &) const { return {}; }
bool Dispatcher::load_library(const std::string &name, const std::string &, ComputeError &) {
    impl_->library = name;
    return name == models::qwen4_moe::metal::kWideGdnLibrary;
}
bool Dispatcher::alloc_shared(uint64_t bytes, DeviceBuffer &out, ComputeError &) const {
    out.impl_ = std::make_unique<DeviceBuffer::Impl>();
    out.impl_->id = ++impl_->last_id;
    out.impl_->data.resize(bytes);
    return true;
}
bool Dispatcher::begin_batch(CommandBatch &batch, ComputeError &) const {
    batch.impl_ = std::make_unique<CommandBatch::Impl>();
    return true;
}
bool Dispatcher::commit(CommandBatch &batch, ComputeError &) const {
    for (auto &op : batch.impl_->ops) op();
    return true;
}
bool Dispatcher::wait(CommandBatch &batch, GemvTiming &timing, ComputeError &) const {
    timing.dispatches = batch.dispatches();
    return true;
}

static uint16_t *words(const DeviceBuffer *b, BufferSlice s) {
    if (!b || b->id() != s.buffer_id || b->bytes() != s.buffer_bytes) throw std::runtime_error("bad binding");
    return reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(b->contents()) + s.offset_bytes);
}

struct DeclaredRange {
    uint16_t *words;
    uint64_t bytes;
    bool write;
};

// Metal's dispatcher derives barriers and conflict checks from the declared
// ranges alone. Run each shader on allocations of exactly those sizes, so the
// sanitizer build reports an access outside a range even when it stays inside
// the device buffer. Writes return to the buffers afterwards.
template <size_t N, typename Run>
static void on_declared_ranges(const DeclaredRange (&args)[N], Run run) {
    std::vector<uint8_t> copies[N];
    for (size_t i = 0; i < N; ++i) {
        const auto *bytes = reinterpret_cast<const uint8_t *>(args[i].words);
        copies[i].assign(bytes, bytes + args[i].bytes);
    }
    run(copies);
    for (size_t i = 0; i < N; ++i)
        if (args[i].write) std::copy(copies[i].begin(), copies[i].end(), reinterpret_cast<uint8_t *>(args[i].words));
}

bool Dispatcher::encode_gemv(CommandBatch &batch, const ProjectionView &v, const ProjectionBuffers &b,
                             const F11GemvVariant &, ComputeError &err) const {
    if (!validate_projection_view(v, err) || v.layout != WeightLayout::kBf16RowMajor) return false;
    batch.impl_->ops.emplace_back([=] {
        auto *f = b.output_f32 ? reinterpret_cast<float *>(words(b.output_f32, v.output_f32)) : nullptr;
        gemv_bf16_ref(words(b.weights, v.weights), v.rows, v.k, words(b.input, v.input), f,
                      words(b.output_bf16, v.output_bf16));
    });
    return true;
}

bool Dispatcher::encode_kernel(CommandBatch &batch, const std::string &library, const std::string &function,
                               const KernelBuffer *args, size_t count, const void *params, size_t bytes,
                               KernelGrid grid, ComputeError &err) const {
    if (library != impl_->library) {
        err = {"library", "unknown library"};
        return false;
    }
    auto arg = [&](size_t index, uint64_t size, bool write) {
        if (index >= count || args[index].write != write || args[index].slice.length_bytes != size ||
            !validate_buffer_slice(args[index].slice, size, 4, "buffer", err))
            throw std::runtime_error("bad kernel argument " + std::to_string(index));
        return DeclaredRange{words(args[index].buffer, args[index].slice), size, write};
    };
    if (function == "qw_wide_gdn_copy") {
        const auto n = grid.groups * grid.threads_per_group;
        if (count != 2 || params || bytes) throw std::runtime_error("bad copy ABI");
        const DeclaredRange ranges[] = {arg(0, 2 * n, false), arg(1, 2 * n, true)};
        batch.impl_->ops.emplace_back([=] {
            on_declared_ranges(ranges, [&](std::vector<uint8_t> *data) {
                const auto *src = reinterpret_cast<const uint16_t *>(data[0].data());
                auto *dst = reinterpret_cast<uint16_t *>(data[1].data());
                for (uint32_t i = 0; i < n; ++i) sim::qw_wide_gdn_copy(src, dst, i);
            });
        });
        return true;
    }
    sim::WideGdnParams p;
    if (count != 5 || bytes != sizeof p || !params) throw std::runtime_error("bad projection ABI");
    std::memcpy(&p, params, sizeof p);
    const auto tile = function == "qw_wide_gdn_8" ? 8u : function == "qw_wide_gdn_16" ? 16u :
                      function == "qw_wide_gdn_32" ? 32u : 0u;
    if (!p.positions || p.positions > tile || p.trace > 1 || grid.groups * 8 != p.rows ||
        grid.threads_per_group != 128) throw std::runtime_error("bad projection grid or function");
    const DeclaredRange ranges[] = {
        arg(0, 2 * p.rows * p.k, false),      arg(1, 2 * p.k * p.positions, false),
        arg(2, 2 * p.rows * p.positions, true), arg(3, p.trace ? 4 * p.rows * p.positions : 4, true),
        arg(4, 4, true),
    };
    const auto run = tile == 8 ? sim::qw_wide_gdn_8 : tile == 16 ? sim::qw_wide_gdn_16 : sim::qw_wide_gdn_32;
    batch.impl_->ops.emplace_back([=] {
        on_declared_ranges(ranges, [&](std::vector<uint8_t> *data) {
            const auto *w = reinterpret_cast<const uint16_t *>(data[0].data());
            const auto *x = reinterpret_cast<const uint16_t *>(data[1].data());
            auto *y = reinterpret_cast<uint16_t *>(data[2].data());
            auto *sums = reinterpret_cast<float *>(data[3].data());
            auto *width = reinterpret_cast<uint32_t *>(data[4].data());
            for (uint32_t g = 0; g < grid.groups; ++g) {
                for (uint32_t sg = 0; sg < grid.threads_per_group / 32; ++sg) {
                    for (int lane = 31; lane >= 0; --lane) {
                        sim::current_lane = lane;
                        sim::shuffle_index = 0;
                        run(w, x, y, sums, width, p, g, sg, lane);
                        if (sim::shuffle_index != 10 * p.positions)
                            throw std::runtime_error("missing shader reduction");
                    }
                }
            }
        });
    });
    return true;
}

}  // namespace stbl::metal::compute
