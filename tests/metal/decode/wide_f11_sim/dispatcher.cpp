// The standalone simulator reuses the real planner, block validators and
// ledger. The control's dispatches decode to dense BF16 and run an independent
// oracle. Their grouping comes from the real encoder.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

#include <sanitizer/asan_interface.h>

#include "core/f11_format.h"
#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/wide_f11/wide_f11_projection.h"

namespace sim {
#include "models/qwen4_moe/metal/wide_f11/kernels_qwen4_wide_f11.metal"
#undef device
#undef constant
#undef kernel
#undef thread
#undef threadgroup
}  // namespace sim

namespace stbl::metal::compute {

using namespace stbl::models::qwen4_moe::metal;

static void check_unpack() {
    // Mixed exception masks, all four byte alignments and every BF16 bit
    // pattern, including those a floating-point operation would quiet.
    for (uint32_t x = 0; x < 65536; ++x) {
        const uint32_t raw = ((x & 127u) | ((x >> 8) & 128u)) * 0x01010101u;
        const uint32_t exponent = (x >> 7) & 255u;
        uint32_t esc[2] = {};
        uint64_t cursor = (x >> 4) & 3u;
        uint32_t codes = 0, used = 0;
        uint16_t expected[4];
        for (uint32_t m = 0; m < 4; ++m) {
            const bool exceptional = (x >> m) & 1u;
            const uint32_t e = exceptional ? (exponent + m) & 255u : 120u + m;
            if (exceptional) reinterpret_cast<uint8_t *>(esc)[cursor + used++] = e;
            codes |= (exceptional ? 7u : m) << (3 * m);
            expected[m] = (x & 0x807fu) | (e << 7);
        }
        const auto end = cursor + used;
        auto result = sim::unpack4(raw, codes, 120, esc, cursor);
        if (cursor != end || std::memcmp(&result, expected, sizeof expected)) throw std::runtime_error("F11 unpack bits");
        cursor = (x >> 4) & 3u;
        esc[0] = esc[1] = 0x01010101u * exponent;
        if (sim::unpack4(raw, 4095, 120, esc, cursor)[0] != x) throw std::runtime_error("BF16 payload");
        for (uint32_t low : {0x7fffu, 0x8000u, 0x8001u}) {
            const float value = f32_from_bits((x << 16) | low);
            if (sim::round_bf16(value) != f32_to_bf16_rne(value)) throw std::runtime_error("BF16 rounding boundary");
        }
    }
}

struct DeviceBuffer::Impl {
    const void *owner;
    std::vector<uint8_t> bytes;
    std::shared_ptr<F11KBindingTable> table = std::make_shared<F11KBindingTable>();
};
DeviceBuffer::DeviceBuffer() = default;
DeviceBuffer::~DeviceBuffer() = default;
DeviceBuffer::DeviceBuffer(DeviceBuffer &&) noexcept = default;
DeviceBuffer &DeviceBuffer::operator=(DeviceBuffer &&) noexcept = default;
bool DeviceBuffer::valid() const { return bool(impl_); }
BufferId DeviceBuffer::id() const { return reinterpret_cast<uintptr_t>(impl_.get()); }
uint64_t DeviceBuffer::bytes() const { return impl_ ? impl_->bytes.size() : 0; }
void *DeviceBuffer::contents() const { return impl_->bytes.data(); }
BufferSlice DeviceBuffer::slice(uint64_t off, uint64_t len) const { return {id(), bytes(), off, len}; }

struct CommandBatch::Impl {
    struct Binding {
        std::weak_ptr<F11KBindingTable> table;
        uint64_t offset;
        F11KBindingToken token;
    };
    std::vector<Binding> bindings;
    std::vector<SliceUse> uses;
    std::vector<std::function<void()>> operations;
    uint32_t dispatches = 0;
    bool open = true;
    InFlightLedger *ledger = nullptr;
    uint64_t submission = 0;
    ~Impl() { if (submission) ledger->release(submission); }
};
CommandBatch::CommandBatch() = default;
CommandBatch::~CommandBatch() = default;
uint32_t CommandBatch::dispatches() const { return impl_ ? impl_->dispatches : 0; }
bool CommandBatch::in_flight() const { return impl_ && impl_->submission; }

struct Dispatcher::Impl {
    DeviceCapabilities caps;
    CompilerSettings settings;
    bool wide = false;
    uint64_t next = 1;
    InFlightLedger ledger;
    static void restrict_access(const WideF11Plan &plan, bool on);
    bool matches(const DeviceBuffer *buf, BufferSlice s, const char *field, ComputeError &err) const;
    bool check(CommandBatch::Impl &b, const ProjectionView *const *views, uint32_t count, const ProjectionBuffers &bufs,
               ComputeError &err) const;
    bool control(CommandBatch::Impl &b, const ProjectionView *const *columns, uint32_t count, const ProjectionBuffers &bufs,
                 ComputeError &err) const;
};
Dispatcher::Dispatcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dispatcher::~Dispatcher() = default;
bool Dispatcher::create(const std::string &, const std::string &, std::unique_ptr<Dispatcher> &out, ComputeError &) {
    check_unpack();
    auto impl = std::make_unique<Impl>();
    impl->caps.thread_execution_width = 32;
    impl->caps.max_threadgroup_memory_bytes = 32768;
    impl->caps.max_total_threads_per_threadgroup = 1024;
    out.reset(new Dispatcher(std::move(impl)));
    return true;
}
const DeviceCapabilities &Dispatcher::device_caps() const { return impl_->caps; }
const CompilerSettings &Dispatcher::compiler_settings() const { return impl_->settings; }
bool Dispatcher::load_library(const std::string &name, const std::string &, ComputeError &) {
    if (name == kWideF11Library) impl_->wide = true;
    return name == kWideF11Library || name == kF11ColumnsLibrary;
}
bool Dispatcher::alloc_shared(uint64_t bytes, DeviceBuffer &out, ComputeError &) const {
    out.impl_ = std::make_unique<DeviceBuffer::Impl>();
    out.impl_->owner = impl_.get();
    out.impl_->bytes.resize(bytes);
    return true;
}
bool Dispatcher::bind_f11_k_block(DeviceBuffer &w, const F11KBinding &b, F11KBlockCheck check, ComputeError &err) const {
    if (!impl_->ledger.check_available({{w.slice(b.offset_bytes, f11_k_binding_span_bytes(b)), true}}, err)) return false;
    auto &table = *w.impl_->table;
    table.erase_overlapping(b);
    const auto validate = check == F11KBlockCheck::kRecords ? validate_f11_k_block_records : validate_f11_k_block;
    return validate(w.impl_->bytes.data(), w.bytes(), b, err) && table.insert_validated(b, check, err);
}
bool Dispatcher::begin_batch(CommandBatch &batch, ComputeError &) const {
    if (batch.in_flight()) return false;
    batch.impl_ = std::make_unique<CommandBatch::Impl>();
    batch.impl_->ledger = &impl_->ledger;
    return true;
}
bool Dispatcher::commit(CommandBatch &batch, ComputeError &err) const {
    auto &b = *batch.impl_;
    if (!b.open || !b.dispatches) {
        err = {"batch", "incomplete encoding"};
        return false;
    }
    b.open = false;
    for (auto &ref : b.bindings) {
        const auto table = ref.table.lock();
        if (!table) {
            err = {"f11_binding", "expired allocation"};
            return false;
        }
        if (!table->has_token(ref.offset, ref.token, err)) return false;
    }
    if (!impl_->ledger.admit(impl_->next, b.uses, err)) return false;
    b.submission = impl_->next++;
    for (auto &op : b.operations) op();
    return true;
}
bool Dispatcher::wait(CommandBatch &batch, GemvTiming &timing, ComputeError &) const {
    if (!batch.in_flight()) return false;
    impl_->ledger.release(batch.impl_->submission);
    batch.impl_->submission = 0;
    timing = {};
    timing.dispatches = batch.dispatches();
    return true;
}

static uint8_t *data(const DeviceBuffer *buf, uint64_t offset = 0) {
    return buf ? static_cast<uint8_t *>(buf->contents()) + offset : nullptr;
}

static void project(const WideF11Plan &plan, ProjectionBuffers bufs, KernelBuffer selected) {
    sim::WideF11Params p;
    static_assert(sizeof p == sizeof plan.params);
    std::memcpy(&p, &plan.params, sizeof p);
    auto *w = data(bufs.weights, plan.uses[0].slice.offset_bytes);
    auto *exc = data(bufs.exceptions, plan.uses[1].slice.offset_bytes);
    auto *x = data(bufs.input), *y = data(bufs.output_bf16), *trace = data(bufs.output_f32);
    const auto groups = plan.grid.threads_per_group / 32;
    auto *word = reinterpret_cast<uint32_t *>(data(selected.buffer, selected.slice.offset_bytes));
    for (uint32_t g = 0; g < plan.grid.groups; ++g) {
        // Each producer lane reads only its own entries. Finish all producers
        // before running consumers. Check even completely masked SIMD groups.
        for (uint32_t sg = 0; sg < groups; ++sg) {
            const uint32_t active = std::min(8u, p.count - std::min(p.count, sg * 8));
            for (int lane = 31; lane >= 0; --lane) {
                sim::current_lane = lane;
                sim::step = sim::barriers = sim::products = sim::decoded = 0;
                sim::qw_wide_f11(w, reinterpret_cast<uint32_t *>(exc), x, y, trace, word, p, g, sg, groups, lane);
                if (sim::decoded != (sg ? 0u : p.k / 32)) throw std::runtime_error("wrong weight decode count");
                if (sim::barriers != 1 || sim::step != 3 * active || sim::products != active * (p.k / 32))
                    throw std::runtime_error("wrong barrier, tail or FMA count");
            }
        }
    }
}

// Metal's dispatcher places barriers and refuses conflicts from the declared
// ranges alone. A sanitizer build stops the shader outside them, even where
// the buffer continues. Other builds compile the macros away.
void Dispatcher::Impl::restrict_access(const WideF11Plan &plan, bool on) {
    const auto bytes = [&](size_t i) -> std::vector<uint8_t> & {
        return reinterpret_cast<DeviceBuffer::Impl *>(plan.uses[i].slice.buffer_id)->bytes;
    };
    for (size_t i = 0; i < plan.used; ++i) {
        if (on) ASAN_POISON_MEMORY_REGION(bytes(i).data(), bytes(i).size());
        else ASAN_UNPOISON_MEMORY_REGION(bytes(i).data(), bytes(i).size());
    }
    for (size_t i = 0; i < plan.used; ++i)
        ASAN_UNPOISON_MEMORY_REGION(bytes(i).data() + plan.uses[i].slice.offset_bytes, plan.uses[i].slice.length_bytes);
}

bool Dispatcher::Impl::matches(const DeviceBuffer *buf, BufferSlice s, const char *field, ComputeError &err) const {
    if (buf && buf->valid() && buf->impl_->owner == this && buf->id() == s.buffer_id && buf->bytes() == s.buffer_bytes)
        return true;
    err = {field, "buffer mismatch"};
    return false;
}

// Dispatcher::Impl::check_gemv for each view of one dispatch.
bool Dispatcher::Impl::check(CommandBatch::Impl &b, const ProjectionView *const *views, uint32_t count,
                             const ProjectionBuffers &bufs, ComputeError &err) const {
    for (uint32_t i = 0; i < count; ++i) {
        const auto &v = *views[i];
        if (!validate_projection_view(v, err) || !matches(bufs.weights, v.weights, "weights", err) ||
            !matches(bufs.exceptions, v.exceptions, "exceptions", err) || !matches(bufs.input, v.input, "input", err) ||
            ((v.output_flags & kOutputBf16) && !matches(bufs.output_bf16, v.output_bf16, "output_bf16", err)) ||
            ((v.output_flags & kOutputF32) && !matches(bufs.output_f32, v.output_f32, "output_f32", err))) return false;
        F11KBindingToken token;
        F11KBlockCheck checked;
        auto &table = bufs.weights->impl_->table;
        if (!table->match(v.weights, v.rows, v.k, v.exception_base, v.exception_length, err, &token, &checked) ||
            !validate_f11_k_exception_guard(checked, v.exception_mode, v.exceptions, v.exception_base,
                                            v.exception_length, v.k, err)) return false;
        if (!i) b.bindings.push_back({table, v.weights.offset_bytes, token});
    }
    return true;
}

bool Dispatcher::encode_gemv_f11_columns(CommandBatch &batch, const ProjectionView *const *columns, uint32_t count,
                                         const ProjectionBuffers &bufs, ComputeError &err) const {
    if (count < 2 || count > 8) throw std::runtime_error("wrong control group");
    return impl_->control(*batch.impl_, columns, count, bufs, err);
}
bool Dispatcher::encode_gemv(CommandBatch &batch, const ProjectionView &view, const ProjectionBuffers &bufs,
                             const F11GemvVariant &variant, ComputeError &err) const {
    if (variant.stage_words || variant.decode != (view.k == 512 ? F11DecodeKind::kDec4Bytes : F11DecodeKind::kDec4Words))
        throw std::runtime_error("wrong control decoder");
    const ProjectionView *column = &view;
    return impl_->control(*batch.impl_, &column, 1, bufs, err);
}

// One existing dispatch. Later ones may write the same rank, in encode order.
bool Dispatcher::Impl::control(CommandBatch::Impl &b, const ProjectionView *const *columns, uint32_t count,
                               const ProjectionBuffers &bufs, ComputeError &err) const {
    if (!b.open) {
        err = {"batch", "an earlier encode failed"};
        return false;
    }
    b.open = false;
    std::vector<ProjectionView> views;
    for (uint32_t i = 0; i < count; ++i) views.push_back(*columns[i]);
    if (!check(b, columns, count, bufs, err) || !validate_projection_batch(views.data(), count, err)) return false;
    for (const auto &v : views) {
        b.uses.push_back({v.weights, false});
        b.uses.push_back({v.exceptions, false});
        b.uses.push_back({v.input, false});
        if (v.output_flags & kOutputBf16) b.uses.push_back({v.output_bf16, true});
        if (v.output_flags & kOutputF32) b.uses.push_back({v.output_f32, true});
    }
    b.operations.emplace_back([=] {
        const auto &p = views[0];
        std::vector<uint16_t> dense(p.rows * p.k);
        if (!f11::decode_k(data(bufs.weights, p.weights.offset_bytes), p.rows, p.k,
                           data(bufs.exceptions, p.exceptions.offset_bytes),
                           exception_base_sub(p.exception_mode, p.exception_base), p.exceptions.length_bytes, dense.data()))
            throw std::runtime_error("invalid control weights");
        for (const auto &v : views) {
            gemv_bf16_ref(dense.data(), v.rows, v.k, reinterpret_cast<uint16_t *>(data(bufs.input, v.input.offset_bytes)),
                          v.output_flags & kOutputF32 ? reinterpret_cast<float *>(data(bufs.output_f32, v.output_f32.offset_bytes)) : nullptr,
                          v.output_flags & kOutputBf16 ? reinterpret_cast<uint16_t *>(data(bufs.output_bf16, v.output_bf16.offset_bytes)) : nullptr);
        }
    });
    ++b.dispatches;
    b.open = true;
    return true;
}

// The branches and their order follow wide_f11_dispatch.mm.
bool Dispatcher::encode_wide_f11_group(CommandBatch &batch, const ProjectionView *jobs, uint32_t count,
                                       const ProjectionBuffers &bufs, bool wide, KernelBuffer selected,
                                       ComputeError &err) const {
    auto &b = *batch.impl_;
    if (!b.open) return false;
    if (!wide) {
        const bool encoded = encode_split_f11(*this, batch, jobs, count, bufs, err);
        if (!encoded) b.open = false;
        return encoded;
    }
    b.open = false;
    WideF11Plan plan;
    if (!plan_wide_f11(*this, jobs, count, selected, plan, err)) return false;
    if (!plan.grid.groups) {
        b.open = true;
        return encode_split_f11(*this, batch, jobs, count, bufs, err);
    }
    if (!impl_->wide) {
        err = {"kernel_function", "missing wide F11"};
        return false;
    }
    if (!impl_->matches(selected.buffer, selected.slice, "selected", err)) return false;
    const ProjectionView *views[kWideF11Jobs];
    for (uint32_t i = 0; i < count; ++i) views[i] = jobs + i;
    if (!impl_->check(b, views, count, bufs, err)) return false;
    b.uses.insert(b.uses.end(), plan.uses, plan.uses + plan.used);
    b.operations.emplace_back([=] {
        Impl::restrict_access(plan, true);
        project(plan, bufs, selected);
        Impl::restrict_access(plan, false);
    });
    ++b.dispatches;
    b.open = true;
    return true;
}

}  // namespace stbl::metal::compute
