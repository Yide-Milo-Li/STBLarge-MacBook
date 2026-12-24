// CPU stand-in for the stage driver. Run the wide shader, convolution,
// gates and fold as C++. Use ordered host math for the group reductions.
#include <cmath>
#include <cstring>
#include <functional>
#include <set>
#include <stdexcept>

#include "metal/compute/reference.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/reference/dense_ref.h"
#include "models/qwen4_moe/metal/wide_gdn_schedule.h"
#include "wide_gdn_schedule_sim.h"

namespace wide {
#include "models/qwen4_moe/metal/kernels_qwen4_wide_gdn.metal"
#undef kernel
#undef constant
#undef device
}  // namespace wide

namespace columns {
namespace precise {
using std::exp;
using std::log;
float divide(float x, float y) { return x / y; }
}  // namespace precise
float rsqrt(float x) { return 1.0f / std::sqrt(x); }
using ulong = uint64_t;
#include "models/qwen4_moe/metal/kernels_qwen4_gdn_columns.metal"
#undef kernel
#undef constant
#undef device
}  // namespace columns

namespace stbl::metal::compute {

namespace ref = models::qwen4_moe::metal::reference;
using models::qwen4_moe::metal::ModelShape;
using stage_sim::Fault;

struct DeviceBuffer::Impl {
    BufferId id;
    std::vector<uint8_t> data;
};
DeviceBuffer::DeviceBuffer() = default;
DeviceBuffer::~DeviceBuffer() = default;
BufferId DeviceBuffer::id() const { return impl_ ? impl_->id : kInvalidBufferId; }
uint64_t DeviceBuffer::bytes() const { return impl_ ? impl_->data.size() : 0; }
void *DeviceBuffer::contents() const { return impl_->data.data(); }
BufferSlice DeviceBuffer::slice(uint64_t off, uint64_t size) const { return {id(), bytes(), off, size}; }

struct CommandBatch::Impl {
    std::vector<std::function<void()>> ops;
    bool submitted = false;
};
CommandBatch::CommandBatch() = default;
CommandBatch::~CommandBatch() = default;
uint32_t CommandBatch::dispatches() const { return impl_ ? impl_->ops.size() : 0; }
bool CommandBatch::in_flight() const { return impl_ && impl_->submitted; }

struct Dispatcher::Impl {
    DeviceCapabilities caps;
    CompilerSettings settings;
    BufferId last_id = 0;
    std::set<std::string> libraries;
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
    return impl_->libraries.insert(name).second;
}

static bool fail(ComputeError &err, const char *field) {
    err = {field, "stage simulator refusal"};
    return false;
}
bool Dispatcher::alloc_shared(uint64_t size, DeviceBuffer &out, ComputeError &err) const {
    if (stage_sim::fault == Fault::Allocation) return fail(err, "allocation");
    out.impl_ = std::make_unique<DeviceBuffer::Impl>();
    out.impl_->id = ++impl_->last_id;
    out.impl_->data.resize(size);
    return true;
}
bool Dispatcher::begin_batch(CommandBatch &batch, ComputeError &) const {
    ++stage_sim::starts;
    batch.impl_ = std::make_unique<CommandBatch::Impl>();
    return true;
}
bool Dispatcher::commit(CommandBatch &batch, ComputeError &err) const {
    if (stage_sim::fault == Fault::Commit) return fail(err, "commit");
    ++stage_sim::submissions;
    batch.impl_->submitted = true;
    return true;
}
bool Dispatcher::wait(CommandBatch &batch, GemvTiming &timing, ComputeError &err) const {
    for (auto &op : batch.impl_->ops) op();
    batch.impl_->submitted = false;
    if (stage_sim::fault == Fault::Wait) return fail(err, "wait");
    timing.dispatches = batch.dispatches() - (stage_sim::fault == Fault::ShortCount);
    return true;
}

static uint8_t *data(const DeviceBuffer *b, BufferSlice s) {
    if (!b || b->id() != s.buffer_id || b->bytes() != s.buffer_bytes) throw std::runtime_error("bad binding");
    return static_cast<uint8_t *>(b->contents()) + s.offset_bytes;
}

bool Dispatcher::encode_gemv(CommandBatch &batch, const ProjectionView &v, const ProjectionBuffers &b,
                             const F11GemvVariant &, ComputeError &err) const {
    if (!validate_projection_view(v, err) || v.layout != WeightLayout::kBf16RowMajor) return false;
    batch.impl_->ops.emplace_back([=] {
        gemv_bf16_ref(reinterpret_cast<uint16_t *>(data(b.weights, v.weights)), v.rows, v.k,
                      reinterpret_cast<uint16_t *>(data(b.input, v.input)),
                      b.output_f32 ? reinterpret_cast<float *>(data(b.output_f32, v.output_f32)) : nullptr,
                      reinterpret_cast<uint16_t *>(data(b.output_bf16, v.output_bf16)));
    });
    return true;
}

namespace {

struct Args {
    std::vector<std::vector<uint8_t>> slices;
    uint16_t *u(size_t i) { return reinterpret_cast<uint16_t *>(slices.at(i).data()); }
    float *f(size_t i) { return reinterpret_cast<float *>(slices.at(i).data()); }
};

// Retain each pending delta for the real fold kernel. The single-step
// reference updates the matrix in place and does not expose that vector.
void recurrence(Args &a, columns::RecParams p) {
    const auto dim = p.dim, keys = p.key_heads * dim, values = p.value_heads * dim;
    const auto dot = [&](const float *x, const float *y) {
        float lanes[8] = {};
        for (uint32_t i = 0; i < dim; ++i) lanes[i % 8] += x[i] * y[i];
        return ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    };
    // a.f(5) is a private snapshot, never written back.
    for (uint32_t c = 0; c < p.columns; ++c) {
        for (uint32_t r = 0; r < values; ++r) {
            const auto h = r / dim, head = c * p.value_heads + h;
            const auto key = c * keys + (h / (p.value_heads / p.key_heads)) * dim;
            float *row = a.f(5) + r * dim;
            const auto *k = a.f(1) + key;
            const float decay = a.f(3)[6 * head + 5];
            for (uint32_t i = 0; i < dim; ++i) row[i] *= decay;
            const float v = bf16_to_f32(a.u(2)[c * (2 * keys + values) + 2 * keys + r]);
            const float delta = (v - dot(row, k)) * bf16_to_f32(a.u(4)[head]);
            a.f(7)[c * values + r] = delta;
            for (uint32_t i = 0; i < dim; ++i) row[i] += delta * k[i];
            a.u(6)[c * values + r] = f32_to_bf16_rne(dot(row, a.f(0) + key));
        }
    }
}

template <typename T>
T block(const std::vector<uint32_t> &p) {
    if (sizeof(T) != p.size() * 4) throw std::runtime_error("bad parameter size");
    T result;
    std::memcpy(&result, p.data(), sizeof result);
    return result;
}

void run(const std::string &fn, Args &a, const std::vector<uint32_t> &p, KernelGrid grid) {
    const auto threads = grid.groups * grid.threads_per_group;
    ModelShape s;
    if (fn == "qw_contract_probe") {
        a.f(1)[0] = a.f(0)[0] * a.f(0)[1] + a.f(0)[2];
        a.f(1)[1] = std::fma(a.f(0)[0], a.f(0)[1], a.f(0)[2]);
    } else if (fn == "gemv_bf16_columns") {
        for (uint32_t i = 0; i < p[2]; ++i)
            gemv_bf16_ref(a.u(0), p[0], p[1], a.u(1) + i * p[1], nullptr, a.u(2) + i * p[0]);
    } else if (fn == "qw_wide_gdn_copy") {
        for (uint32_t i = 0; i < threads; ++i) wide::qw_wide_gdn_copy(a.u(0), a.u(1), i);
    } else if (fn == "qw_wide_gdn_16" || fn == "qw_wide_gdn_32") {
        const auto project = fn == "qw_wide_gdn_16" ? wide::qw_wide_gdn_16 : wide::qw_wide_gdn_32;
        const auto params = block<wide::WideGdnParams>(p);
        for (uint32_t g = 0; g < grid.groups; ++g)
            for (uint32_t sg = 0; sg < grid.threads_per_group / 32; ++sg)
                for (int lane = 31; lane >= 0; --lane) {
                    wide::current_lane = lane;
                    wide::shuffle_index = 0;
                    project(a.u(0), a.u(1), a.u(2), a.f(3), reinterpret_cast<uint32_t *>(a.u(4)), params, g, sg, lane);
                }
    } else if (fn == "qw_hc_norm_columns" || fn == "qw_hc_combine_norm_columns") {
        const bool exit = fn == "qw_hc_combine_norm_columns";
        s.hidden = p[0];
        s.streams = 4;
        s.eps = f32_from_bits(p[3]);
        const auto stride = s.streams * s.hidden;
        for (uint32_t i = 0; i < grid.groups / s.streams; ++i) {
            if (exit) ref::hc_combine(s, a.u(0) + i * stride, a.u(1) + i * s.hidden, a.u(2) + i * s.streams,
                                      a.u(4) + i * stride);
            const auto *x = a.u(exit ? 4 : 0) + i * stride;
            const auto order = exit || p[1] ? ref::NormOrder::kPacks : ref::NormOrder::kColumns;
            float sums[4], inv[4];
            ref::hc_square_sums(s, x, order, sums);
            ref::hc_norm(s, x, a.u(exit ? 3 : 1), order, a.u(exit ? 5 : 2) + i * stride, inv);
            for (uint32_t j = 0; j < s.streams; ++j) {
                auto *pair = a.f(exit ? 6 : 3) + (i * s.streams + j) * 2;
                pair[0] = sums[j];
                pair[1] = inv[j];
            }
        }
    } else if (fn == "qw_lowrank_act") {
        ref::lowrank_silu(a.u(0), p[0], a.f(2));
        ref::lowrank_act(a.u(0), p[0], a.u(1));
    } else if (fn == "qw_hc_mix_columns") {
        s.hidden = p[0];
        s.streams = 4;
        const auto stride = s.streams * s.hidden;
        for (uint32_t i = 0; i < threads / s.hidden; ++i) {
            auto *sig = a.f(5) + i * (stride + s.streams);
            ref::hc_mix_sigmoids(s, a.u(1) + i * stride, a.u(2) + i * s.streams, sig, sig + stride);
            ref::hc_mix_from(s, a.u(0) + i * stride, sig, sig + stride, a.u(3) + i * s.hidden, a.u(4) + i * s.streams);
        }
    } else if (fn == "qw_gdn_conv_columns") {
        const auto args = block<columns::ConvParams>(p);
        for (uint32_t i = 0; i < threads; ++i)
            columns::qw_gdn_conv_columns(a.u(0), a.u(1), a.u(2), a.u(3), a.f(4), args, i);
    } else if (fn == "qw_gdn_l2norm_columns") {
        const auto args = block<columns::NormParams>(p);
        for (uint32_t g = 0; g < grid.groups; ++g) {
            const auto c = g / (2 * args.key_heads), h = g % (2 * args.key_heads);
            auto *x = a.u(0) + c * args.channels + h * args.dim;
            auto *out = a.f(h < args.key_heads ? 1 : 2) + (c * args.key_heads + h % args.key_heads) * args.dim;
            float lanes[32] = {};
            for (uint32_t i = 0; i < args.dim; ++i) lanes[i % 32] += bf16_to_f32(x[i]) * bf16_to_f32(x[i]);
            const float inv = ref::rsqrt_ref(ref::tree_sum32(lanes) + ref::kL2Eps);
            a.f(3)[g] = inv;
            for (uint32_t i = 0; i < args.dim; ++i)
                out[i] = bf16_to_f32(x[i]) * inv * (h < args.key_heads ? args.q_scale : 1.0f);
        }
    } else if (fn == "qw_gdn_gates_columns") {
        const auto args = block<columns::GateParams>(p);
        for (uint32_t i = 0; i < threads; ++i)
            columns::qw_gdn_gates_columns(a.u(0), a.u(1), a.u(2), a.u(3), a.f(4), a.u(5), args, i);
    } else if (fn == "qw_gdn_recurrence_columns") {
        recurrence(a, block<columns::RecParams>(p));
    } else if (fn == "qw_gdn_output") {
        s.value_heads = grid.groups;
        s.linear_dim = p[0];
        s.eps = f32_from_bits(p[2]);
        ref::gdn_output(s, a.u(0), a.u(1), a.u(2), a.u(3), a.f(4));
        ref::gdn_output_sigmoids(s, a.u(1), a.f(5));
    } else if (fn == "qw_gdn_fold") {
        const auto args = block<columns::RecParams>(p);
        for (uint32_t i = 0; i < threads; ++i)
            columns::qw_gdn_fold(a.u(0), a.f(1), a.f(2), a.f(3), a.u(4), a.f(5), args, i);
    } else throw std::runtime_error("unsupported kernel " + fn);
}

}  // namespace

bool Dispatcher::encode_kernel(CommandBatch &batch, const std::string &lib, const std::string &fn, const KernelBuffer *args,
                               size_t count, const void *params, size_t bytes, KernelGrid grid, ComputeError &err) const {
    if (!impl_->libraries.count(lib)) return fail(err, "library");
    if (fn == "qw_hc_combine_norm_columns" && stage_sim::fault == Fault::EncodeExit) return fail(err, "exit");
    if (bytes % 4 || bool(bytes) != bool(params)) return fail(err, "params");
    std::vector<KernelBuffer> bound(args, args + count);
    for (size_t i = 0; i < count; ++i) {
        if (!validate_buffer_slice(args[i].slice, 1, 4, "binding", err)) return false;
        for (size_t j = 0; j < i; ++j)
            if ((args[i].write || args[j].write) && slices_overlap(args[i].slice, args[j].slice))
                return fail(err, "overlap");
    }
    std::vector<uint32_t> p(bytes / 4);
    if (bytes) std::memcpy(p.data(), params, bytes);
    // Delay every read until wait. Bound each argument by its declared
    // range so ASan can detect missing dependencies caused by short slices.
    batch.impl_->ops.emplace_back([=] {
        Args a;
        for (const auto &arg : bound) {
            auto *base = data(arg.buffer, arg.slice);
            a.slices.emplace_back(base, base + arg.slice.length_bytes);
        }
        run(fn, a, p, grid);
        for (size_t i = 0; i < count; ++i)
            if (bound[i].write)
                std::memcpy(data(bound[i].buffer, bound[i].slice), a.slices[i].data(), a.slices[i].size());
    });
    return true;
}

}  // namespace stbl::metal::compute
