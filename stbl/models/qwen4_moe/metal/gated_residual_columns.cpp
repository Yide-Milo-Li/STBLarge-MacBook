#include "models/qwen4_moe/metal/gated_residual_columns.h"

#include "models/qwen4_moe/metal/forward_routes.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

constexpr uint32_t kGroup = 256;

bool check_columns(uint32_t columns, ComputeError &err) {
    if (columns >= 1 && columns <= kForwardWidth) return true;
    err = {"columns", "expected 1.." + std::to_string(kForwardWidth) + " positions"};
    return false;
}

struct NormParams {
    uint32_t hidden, order;
    float inv_count, eps;
};

NormParams norm_params(const ModelShape &s, HcSumOrder order) {
    return {s.hidden, static_cast<uint32_t>(order), 1.0f / static_cast<float>(s.hidden), s.eps};
}

KernelGrid elements(uint32_t count) { return {(count + kGroup - 1) / kGroup, kGroup}; }

}  // namespace

bool load_column_libraries(Dispatcher &d, const std::string &columns_path, const std::string &qwen4_columns_path,
                           ComputeError &err) {
    return d.load_library(kColumnsLibrary, columns_path, err) &&
           d.load_library(kQwen4ColumnsLibrary, qwen4_columns_path, err);
}

bool hc_mix_columns_layout(const ModelShape &s, uint32_t columns, HcMixLayout &out, ComputeError &err) {
    out = {};
    if (!check_columns(columns, err) || !hc_mix_layout(s, out, err)) return false;
    // Expand the aligned regions, not the stride of each vector within a region.
    out.down *= columns;
    out.inject *= columns;
    out.act *= columns;
    out.silu *= columns;
    out.gate *= columns;
    out.sig *= columns;
    out.inj *= columns;
    out.total_bytes *= columns;
    return true;
}

bool encode_hc_norm_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const HcNormView &v,
                            uint32_t columns, ComputeError &err) {
    if (!check_columns(columns, err) || !check_gated_residual_shape(s, err)) return false;
    if (v.order != HcSumOrder::kColumns && v.order != HcSumOrder::kPacks) {
        err = {"order", "unknown norm sum order"};
        return false;
    }
    const uint64_t bytes = uint64_t{s.streams} * s.hidden * 2;
    const KernelBuffer args[] = {
        kernel_arg(v.x, columns * bytes, false),
        kernel_arg(v.weight, bytes, false),
        kernel_arg(v.n, columns * bytes, true),
        kernel_arg(v.trace, columns * kHcTraceBytes, true),
    };
    const auto p = norm_params(s, v.order);
    return d.encode_kernel(batch, kQwen4ColumnsLibrary, "qw_hc_norm_columns", args, 4, &p, sizeof p,
                           {columns * s.streams, kGroup}, err);
}

bool encode_hc_mix_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const HcMixView &v,
                           uint32_t columns, ComputeError &err) {
    HcMixLayout lay;
    if (!hc_mix_columns_layout(s, columns, lay, err)) return false;
    const bool inject = v.weights.inject.buffer != nullptr;
    if (inject != (v.inj.buffer != nullptr)) {
        err = {"inj", "the inject output goes with the inject projection"};
        return false;
    }
    if (!v.scratch.buffer || v.scratch.offset_bytes % 16 || v.scratch.offset_bytes > v.scratch.buffer->bytes() ||
        lay.total_bytes > v.scratch.buffer->bytes() - v.scratch.offset_bytes) {
        err = {"scratch", "expected aligned scratch space for every position"};
        return false;
    }
    const auto at = [&](uint64_t offset) { return DeviceSpan{v.scratch.buffer, v.scratch.offset_bytes + offset}; };
    const uint32_t all = s.streams * s.hidden;
    // On the M5 Pro the mixer's paired projections run faster one position at a
    // time than as a shared weight read (161 against 423 us for seven positions).
    // They write disjoint vectors, so the concurrent encoder still overlaps them.
    const auto project = [&](uint32_t rows, uint32_t k, DeviceSpan weights, DeviceSpan input, DeviceSpan output) {
        if (!projection_uses_pairs(d, rows, k))
            return encode_gemv_columns(d, batch, {rows, k, weights, input, output, {}}, columns, err);
        for (uint32_t c = 0; c < columns; ++c) {
            const DeviceSpan x{input.buffer, input.offset_bytes + uint64_t{c} * k * 2};
            const DeviceSpan y{output.buffer, output.offset_bytes + uint64_t{c} * rows * 2};
            if (!encode_projection(d, batch, rows, k, weights, x, y, err)) return false;
        }
        return true;
    };
    if (!project(s.lowrank, all, v.weights.down, v.n, at(lay.down))) return false;
    if (inject && !project(s.streams, all, v.weights.inject, v.n, at(lay.inject))) return false;

    const uint32_t count = columns * s.lowrank;
    const KernelBuffer act[] = {
        kernel_arg(at(lay.down), count * 2, false),
        kernel_arg(at(lay.act), count * 2, true),
        kernel_arg(at(lay.silu), count * 4, true),
    };
    if (!d.encode_kernel(batch, kQwen4Library, "qw_lowrank_act", act, 3, &count, sizeof count, elements(count), err) ||
        !project(all, s.lowrank, v.weights.up, at(lay.act), at(lay.gate))) return false;

    const KernelBuffer args[] = {
        kernel_arg(v.n, columns * all * 2, false),
        kernel_arg(at(lay.gate), columns * all * 2, false),
        kernel_arg(at(lay.inject), columns * s.streams * 2, false),
        kernel_arg(v.x, columns * s.hidden * 2, true),
        kernel_arg(inject ? v.inj : at(lay.inj), columns * s.streams * 2, true),
        kernel_arg(at(lay.sig), columns * (all + s.streams) * 4, true),
    };
    const uint32_t params[] = {s.hidden, inject ? 1u : 0u};
    return d.encode_kernel(batch, kQwen4ColumnsLibrary, "qw_hc_mix_columns", args, 6, params, sizeof params,
                           elements(columns * s.hidden), err);
}

bool encode_hc_combine_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const HcCombineView &v,
                               uint32_t columns, ComputeError &err) {
    if (!check_columns(columns, err) || !check_gated_residual_shape(s, err)) return false;
    const uint32_t count = columns * s.streams * s.hidden;
    const KernelBuffer args[] = {
        kernel_arg(v.x, count * 2, false),
        kernel_arg(v.o, columns * s.hidden * 2, false),
        kernel_arg(v.inj, columns * s.streams * 2, false),
        kernel_arg(v.out, count * 2, true),
    };
    return d.encode_kernel(batch, kQwen4ColumnsLibrary, "qw_hc_combine_columns", args, 4, &s.hidden, sizeof s.hidden,
                           elements(count), err);
}

bool encode_hc_combine_norm_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s,
                                    const HcCombineNormView &v, uint32_t columns, ComputeError &err) {
    if (!check_columns(columns, err) || !check_gated_residual_shape(s, err)) return false;
    const uint64_t bytes = uint64_t{s.streams} * s.hidden * 2;
    const KernelBuffer args[] = {
        kernel_arg(v.combine.x, columns * bytes, false),
        kernel_arg(v.combine.o, columns * s.hidden * 2, false),
        kernel_arg(v.combine.inj, columns * s.streams * 2, false),
        kernel_arg(v.weight, bytes, false),
        kernel_arg(v.combine.out, columns * bytes, true),
        kernel_arg(v.n, columns * bytes, true),
        kernel_arg(v.trace, columns * kHcTraceBytes, true),
    };
    const auto p = norm_params(s, HcSumOrder::kPacks);
    return d.encode_kernel(batch, kQwen4ColumnsLibrary, "qw_hc_combine_norm_columns", args, 7, &p, sizeof p,
                           {columns * s.streams, kGroup}, err);
}

}  // namespace stbl::models::qwen4_moe::metal
