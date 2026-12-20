#include "models/qwen4_moe/metal/gated_residual.h"

#include <cmath>
#include <cstring>

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

constexpr uint32_t kGroup = 256;  // threads of a threadgroup in kernels_qwen4.metal

bool refuse(ComputeError &err, const char *field, const std::string &why) {
    err.field = field;
    err.message = why;
    return false;
}

// HcNormParams and HcMixParams of kernels_qwen4.metal.
struct HcNormParams {
    uint32_t hidden;
    uint32_t order;
    float inv_count;
    float eps;
};

struct HcMixParams {
    uint32_t hidden;
    uint32_t flags;
};

HcNormParams norm_params(const ModelShape &s, HcSumOrder order) {
    return {s.hidden, static_cast<uint32_t>(order), 1.0f / static_cast<float>(s.hidden), s.eps};
}

uint64_t stream_bytes(const ModelShape &s) { return uint64_t{s.streams} * s.hidden * 2; }

KernelGrid one_thread_each(uint32_t count) { return {(count + kGroup - 1) / kGroup, kGroup}; }

// The pinned BF16 GEMV, for the shapes it takes.
bool encode_projection(const Dispatcher &d, CommandBatch &batch, uint32_t rows, uint32_t k, const DeviceSpan &w,
                       const DeviceSpan &x, const DeviceSpan &y, ComputeError &err) {
    if (!w.buffer || !x.buffer || !y.buffer) return refuse(err, "buffers", "projection without a buffer");
    ProjectionView v;
    v.rows = static_cast<int32_t>(rows);
    v.k = static_cast<int32_t>(k);
    v.layout = WeightLayout::kBf16RowMajor;
    v.weights = w.buffer->slice(w.offset_bytes, uint64_t{rows} * k * 2);
    v.input = x.buffer->slice(x.offset_bytes, uint64_t{k} * 2);
    v.output_bf16 = y.buffer->slice(y.offset_bytes, uint64_t{rows} * 2);
    v.output_flags = kOutputBf16;
    return d.encode_gemv(batch, v, {w.buffer, nullptr, x.buffer, y.buffer, nullptr}, kF11ControlVariant, err);
}

DeviceSpan at(const DeviceSpan &base, uint64_t offset) { return {base.buffer, base.offset_bytes + offset}; }

}  // namespace

bool check_gated_residual_shape(const ModelShape &s, ComputeError &err) {
    err = {};
    if (s.streams != 4) return refuse(err, "shape", "the gated residual runs four streams");
    if (s.hidden == 0 || s.hidden % kGroup != 0 || s.hidden > (1u << 20)) {
        return refuse(err, "shape", "hidden must be a multiple of 256");
    }
    if (s.lowrank == 0 || s.lowrank % 32 != 0 || s.lowrank > (1u << 16)) {
        return refuse(err, "shape", "the low rank must be a multiple of 32");
    }
    if (!(s.eps > 0.0f) || !std::isfinite(s.eps)) return refuse(err, "shape", "normalization epsilon");
    return true;
}

bool load_decode_libraries(Dispatcher &d, const std::string &dense_path, const std::string &qwen4_path, ComputeError &err) {
    return d.load_library(kDenseLibrary, dense_path, err) && d.load_library(kQwen4Library, qwen4_path, err) &&
           check_contraction(d, err);
}

bool check_contraction(const Dispatcher &d, ComputeError &err) {
    // (1 + 2^-12)^2 - 1 is 2^-11 + 2^-24. The product alone rounds to 1 + 2^-11.
    const float in[3] = {1.0f + 0x1p-12f, 1.0f + 0x1p-12f, -1.0f};
    const float separate = 0x1p-11f, fused = 0x1p-11f + 0x1p-24f;
    DeviceBuffer a, b;
    CommandBatch batch;
    GemvTiming timing;
    if (!d.alloc_shared(16, a, err) || !d.alloc_shared(16, b, err)) return false;
    memcpy(a.contents(), in, sizeof in);
    memset(b.contents(), 0, 16);
    const KernelBuffer args[2] = {{&a, a.slice(0, 16), false}, {&b, b.slice(0, 16), true}};
    if (!d.begin_batch(batch, err) ||
        !d.encode_kernel(batch, kQwen4Library, "qw_contract_probe", args, 2, nullptr, 0, {1, 32}, err) ||
        !d.commit(batch, err) || !d.wait(batch, timing, err)) {
        return false;
    }
    float out[2];
    memcpy(out, b.contents(), sizeof out);
    if (out[0] != separate) return refuse(err, "contraction", "the compiler fused a separate multiply and add");
    if (out[1] != fused) return refuse(err, "contraction", "fma() did not fuse");
    return true;
}

bool encode_hc_norm(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const HcNormView &view, ComputeError &err) {
    if (!check_gated_residual_shape(s, err)) return false;
    const uint64_t bytes = stream_bytes(s);
    const KernelBuffer args[4] = {
        kernel_arg(view.x, bytes, false),
        kernel_arg(view.weight, bytes, false),
        kernel_arg(view.n, bytes, true),
        kernel_arg(view.trace, kHcTraceBytes, true),
    };
    const HcNormParams params = norm_params(s, view.order);
    return d.encode_kernel(batch, kQwen4Library, "qw_hc_norm", args, 4, &params, sizeof params, {s.streams, kGroup}, err);
}

bool encode_hc_combine(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const HcCombineView &view,
                       ComputeError &err) {
    if (!check_gated_residual_shape(s, err)) return false;
    const uint64_t bytes = stream_bytes(s);
    const KernelBuffer args[4] = {
        kernel_arg(view.x, bytes, false),
        kernel_arg(view.o, uint64_t{s.hidden} * 2, false),
        kernel_arg(view.inj, uint64_t{s.streams} * 2, false),
        kernel_arg(view.out, bytes, true),
    };
    const uint32_t hidden = s.hidden;
    return d.encode_kernel(batch, kQwen4Library, "qw_hc_combine", args, 4, &hidden, sizeof hidden,
                           one_thread_each(s.streams * s.hidden), err);
}

bool encode_hc_combine_norm(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const HcCombineNormView &view,
                            ComputeError &err) {
    if (!check_gated_residual_shape(s, err)) return false;
    const uint64_t bytes = stream_bytes(s);
    const KernelBuffer args[7] = {
        kernel_arg(view.combine.x, bytes, false),
        kernel_arg(view.combine.o, uint64_t{s.hidden} * 2, false),
        kernel_arg(view.combine.inj, uint64_t{s.streams} * 2, false),
        kernel_arg(view.weight, bytes, false),
        kernel_arg(view.combine.out, bytes, true),
        kernel_arg(view.n, bytes, true),
        kernel_arg(view.trace, kHcTraceBytes, true),
    };
    const HcNormParams params = norm_params(s, HcSumOrder::kPacks);
    return d.encode_kernel(batch, kQwen4Library, "qw_hc_combine_norm", args, 7, &params, sizeof params,
                           {s.streams, kGroup}, err);
}

bool hc_mix_layout(const ModelShape &s, HcMixLayout &out, ComputeError &err) {
    out = {};
    if (!check_gated_residual_shape(s, err)) return false;
    HcMixLayout lay;
    uint64_t next = 0;
    const auto take = [&](uint64_t bytes) {
        const uint64_t offset = next;
        next += (bytes + 15) & ~uint64_t{15};
        return offset;
    };
    const uint64_t all = uint64_t{s.streams} * s.hidden;
    lay.down = take(uint64_t{s.lowrank} * 2);
    lay.inject = take(uint64_t{s.streams} * 2);
    lay.act = take(uint64_t{s.lowrank} * 2);
    lay.silu = take(uint64_t{s.lowrank} * 4);
    lay.gate = take(all * 2);
    lay.sig = take((all + s.streams) * 4);
    lay.inj = take(uint64_t{s.streams} * 2);
    lay.total_bytes = next;
    out = lay;
    return true;
}

bool encode_hc_mix(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const HcMixView &view, ComputeError &err) {
    HcMixLayout lay;
    if (!hc_mix_layout(s, lay, err)) return false;
    const bool inject = view.weights.inject.buffer != nullptr;
    if (inject != (view.inj.buffer != nullptr)) {
        return refuse(err, "inj", "the inject output goes with the inject projection");
    }
    if (!view.scratch.buffer || view.scratch.offset_bytes % 16 != 0) {
        return refuse(err, "scratch", "missing, or not at a multiple of 16 bytes");
    }
    const uint32_t all = s.streams * s.hidden;
    const DeviceSpan down = at(view.scratch, lay.down), inject_out = at(view.scratch, lay.inject);
    const DeviceSpan act = at(view.scratch, lay.act), gate = at(view.scratch, lay.gate);

    if (!encode_projection(d, batch, s.lowrank, all, view.weights.down, view.n, down, err)) return false;
    if (inject && !encode_projection(d, batch, s.streams, all, view.weights.inject, view.n, inject_out, err)) return false;

    const KernelBuffer act_args[3] = {
        kernel_arg(down, uint64_t{s.lowrank} * 2, false),
        kernel_arg(act, uint64_t{s.lowrank} * 2, true),
        kernel_arg(at(view.scratch, lay.silu), uint64_t{s.lowrank} * 4, true),
    };
    const uint32_t count = s.lowrank;
    if (!d.encode_kernel(batch, kQwen4Library, "qw_lowrank_act", act_args, 3, &count, sizeof count,
                         one_thread_each(count), err)) {
        return false;
    }

    GemvRowsView up;
    up.rows = all;
    up.k = s.lowrank;
    up.weights = view.weights.up;
    up.input = act;
    up.output_bf16 = gate;
    if (!encode_gemv_rows(d, batch, up, err)) return false;

    const KernelBuffer mix_args[6] = {
        kernel_arg(view.n, uint64_t{all} * 2, false),
        kernel_arg(gate, uint64_t{all} * 2, false),
        kernel_arg(inject_out, uint64_t{s.streams} * 2, false),
        kernel_arg(view.x, uint64_t{s.hidden} * 2, true),
        kernel_arg(inject ? view.inj : at(view.scratch, lay.inj), uint64_t{s.streams} * 2, true),
        kernel_arg(at(view.scratch, lay.sig), (uint64_t{all} + s.streams) * 4, true),
    };
    const HcMixParams params{s.hidden, inject ? 1u : 0u};
    return d.encode_kernel(batch, kQwen4Library, "qw_hc_mix", mix_args, 6, &params, sizeof params,
                           one_thread_each(s.hidden), err);
}

}  // namespace stbl::models::qwen4_moe::metal
