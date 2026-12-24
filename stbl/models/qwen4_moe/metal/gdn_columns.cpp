#include "models/qwen4_moe/metal/gdn_columns.h"

#include <cmath>

#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#ifdef STBL_WIDE_GDN_SCHEDULE
#include "models/qwen4_moe/metal/wide_gdn_schedule.h"
#endif

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

bool refuse(ComputeError &err, const char *field, const char *why) {
    err.field = field;
    err.message = why;
    return false;
}

DeviceSpan at(const DeviceSpan &base, uint64_t offset) { return {base.buffer, base.offset_bytes + offset}; }

KernelGrid one_thread_each(uint32_t count) { return {(count + 255) / 256, 256}; }

struct Layout {
    GdnStateLayout state;
    GdnLayout vectors;
    uint64_t delta = 0;
};

bool layout(const ModelShape &s, Layout &l, ComputeError &err) {
    if (!gdn_state_layout(s, l.state, err)) return false;
    const uint64_t keys = uint64_t{s.key_heads} * s.linear_dim, values = uint64_t{s.value_heads} * s.linear_dim;
    const uint64_t ch = 2 * keys + values, vh = s.value_heads;
    GdnLayout &v = l.vectors;
    // Eight vectors of even a single BF16 word preserve 16-byte alignment.
    auto take = [&](uint64_t bytes) {
        const uint64_t offset = v.total_bytes;
        v.total_bytes += kForwardWidth * bytes;
        return offset;
    };
    // The fold needs only these four runs, regardless of how many positions survive.
    v.qkv = take(ch * 2);
    v.k = take(keys * 4);
    v.funcs = take(vh * kGdnFunctions * 4);
    l.delta = take(values * 4);

    v.z = take(values * 2);
    v.a = take(vh * 2);
    v.b = take(vh * 2);
    v.conv = take(ch * 2);
    v.silu = take(ch * 4);
    v.q = take(keys * 4);
    v.inv_norm = take(2 * s.key_heads * 4);
    v.beta = take(vh * 2);
    v.o = take(values * 2);
    v.gated = take(values * 2);
    v.inv_rms = take(vh * 4);
    v.sig = take(values * 4);
    return true;
}

bool check_view(const ModelShape &s, const GdnView &view, Layout &l, ComputeError &err) {
    if (!layout(s, l, err)) return false;
    const auto scratch = kernel_arg(view.scratch, l.vectors.total_bytes, true).slice;
    const auto state = kernel_arg(view.state, l.state.total_bytes, true).slice;
    if (!validate_buffer_slice(scratch, l.vectors.total_bytes, 16, "scratch", err) ||
        !validate_buffer_slice(state, l.state.total_bytes, 16, "state", err)) return false;
    if (slices_overlap(scratch, state)) return refuse(err, "overlap", "GDN scratch overlaps committed state");
    return true;
}

// Parameter blocks for kernels_qwen4_gdn_columns.metal.
struct ConvParams {
    uint32_t channels, row, columns;
};

struct NormParams {
    uint32_t key_heads, dim, channels;
    float q_scale;
};

struct RecParams {
    uint32_t key_heads, value_heads, dim, columns, row;
};

RecParams recurrence(const ModelShape &s, const GdnView &view, uint32_t columns) {
    return {s.key_heads, s.value_heads, s.linear_dim, columns, static_cast<uint32_t>(view.position % 3)};
}

}  // namespace

bool gdn_columns_layout(const ModelShape &s, GdnLayout &out, ComputeError &err) {
    Layout l;
    const bool ok = layout(s, l, err);
    out = l.vectors;
    return ok;
}

#ifdef STBL_WIDE_GDN_SCHEDULE
static bool encode_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const GdnView &view,
                           uint32_t columns, bool projected, ComputeError &err) {
#else
bool encode_gdn_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const GdnView &view,
                        uint32_t columns, ComputeError &err) {
    constexpr bool projected = false;
#endif
    if (!columns || columns > kForwardWidth) return refuse(err, "columns", "GDN takes 1..8 positions");
    Layout l;
    if (!check_view(s, view, l, err)) return false;
    const auto out = kernel_arg(view.out, uint64_t{columns} * s.hidden * 2, true).slice;
    if (slices_overlap(out, kernel_arg(view.state, l.state.total_bytes, false).slice) ||
        slices_overlap(out, kernel_arg(view.scratch, l.vectors.total_bytes, false).slice))
        return refuse(err, "overlap", "GDN output overlaps state or scratch");

    const uint32_t dim = s.linear_dim, vh = s.value_heads, kh = s.key_heads, v = vh * dim, ch = 2 * kh * dim + v;
    const uint64_t heads = uint64_t{columns} * vh, keys = uint64_t{columns} * kh * dim;
    const uint64_t values = heads * dim, channels = uint64_t{columns} * ch;
    const GdnLayout &a = l.vectors;
    const GdnWeights &w = view.weights;
    auto scratch = [&](uint64_t offset) { return at(view.scratch, offset); };
    auto project = [&](uint32_t rows, DeviceSpan weights, uint64_t offset) {
        return encode_projection_columns(d, batch, {rows, s.hidden, weights, view.x, scratch(offset), {}}, columns, err);
    };
    if (!projected && (!project(ch, w.qkv, a.qkv) || !project(v, w.z, a.z))) return false;
    if (!project(vh, w.a, a.a) || !project(vh, w.b, a.b)) return false;

    const RecParams rec = recurrence(s, view, columns);
    const ConvParams conv{ch, rec.row, columns};
    const KernelBuffer conv_args[] = {
        kernel_arg(scratch(a.qkv), channels * 2, false),
        kernel_arg(w.conv, uint64_t{ch} * 4 * 2, false),
        kernel_arg(at(view.state, l.state.history), uint64_t{3} * ch * 2, false),
        kernel_arg(scratch(a.conv), channels * 2, true),
        kernel_arg(scratch(a.silu), channels * 4, true),
    };
    if (!d.encode_kernel(batch, kQwen4GdnColumnsLibrary, "qw_gdn_conv_columns", conv_args, 5, &conv, sizeof conv,
                         one_thread_each(columns * ch), err)) return false;

    const NormParams norm{kh, dim, ch, 1.0f / std::sqrt(static_cast<float>(dim))};
    const KernelBuffer norm_args[] = {
        kernel_arg(scratch(a.conv), channels * 2, false),
        kernel_arg(scratch(a.q), keys * 4, true),
        kernel_arg(scratch(a.k), keys * 4, true),
        kernel_arg(scratch(a.inv_norm), uint64_t{columns} * 2 * kh * 4, true),
    };
    if (!d.encode_kernel(batch, kQwen4GdnColumnsLibrary, "qw_gdn_l2norm_columns", norm_args, 4, &norm, sizeof norm,
                         {columns * 2 * kh, 32}, err)) return false;

    const uint32_t gates[] = {vh, columns};
    const KernelBuffer gate_args[] = {
        kernel_arg(scratch(a.a), heads * 2, false),
        kernel_arg(scratch(a.b), heads * 2, false),
        kernel_arg(w.a_log, uint64_t{vh} * 2, false),
        kernel_arg(w.dt_bias, uint64_t{vh} * 2, false),
        kernel_arg(scratch(a.funcs), heads * kGdnFunctions * 4, true),
        kernel_arg(scratch(a.beta), heads * 2, true),
    };
    if (!d.encode_kernel(batch, kQwen4GdnColumnsLibrary, "qw_gdn_gates_columns", gate_args, 6, gates, sizeof gates,
                         one_thread_each(columns * vh), err)) return false;

    const KernelBuffer rec_args[] = {
        kernel_arg(scratch(a.q), keys * 4, false),
        kernel_arg(scratch(a.k), keys * 4, false),
        kernel_arg(scratch(a.conv), channels * 2, false),
        kernel_arg(scratch(a.funcs), heads * kGdnFunctions * 4, false),
        kernel_arg(scratch(a.beta), heads * 2, false),
        kernel_arg(at(view.state, l.state.recurrent), uint64_t{v} * dim * 4, false),
        kernel_arg(scratch(a.o), values * 2, true),
        kernel_arg(scratch(l.delta), values * 4, true),
    };
    if (!d.encode_kernel(batch, kQwen4GdnColumnsLibrary, "qw_gdn_recurrence_columns", rec_args, 8, &rec, sizeof rec,
                         one_thread_each(v * 8), err)) return false;

    // Output normalization has no per-head weights, so flatten position and head.
    const struct { uint32_t dim; float inv_count, eps; } output{dim, 1.0f / static_cast<float>(dim), s.eps};
    const KernelBuffer out_args[] = {
        kernel_arg(scratch(a.o), values * 2, false),
        kernel_arg(scratch(a.z), values * 2, false),
        kernel_arg(w.norm, uint64_t{dim} * 2, false),
        kernel_arg(scratch(a.gated), values * 2, true),
        kernel_arg(scratch(a.inv_rms), heads * 4, true),
        kernel_arg(scratch(a.sig), values * 4, true),
    };
    if (!d.encode_kernel(batch, kQwen4Library, "qw_gdn_output", out_args, 6, &output, sizeof output,
                         {columns * vh, dim}, err)) return false;
    return projected || encode_projection_columns(d, batch, {s.hidden, v, w.out, scratch(a.gated), view.out, {}}, columns, err);
}

#ifdef STBL_WIDE_GDN_SCHEDULE
bool encode_gdn_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const GdnView &view,
                        uint32_t columns, ComputeError &err) {
    return encode_columns(d, batch, s, view, columns, false, err);
}

bool detail::encode_projected_gdn_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s,
                                          const GdnView &view, uint32_t columns, ComputeError &err) {
    return encode_columns(d, batch, s, view, columns, true, err);
}
#endif

bool encode_gdn_fold(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const GdnView &view,
                     uint32_t keep, ComputeError &err) {
    if (!keep || keep > kForwardWidth) return refuse(err, "keep", "GDN fold takes 1..8 kept positions");
    Layout l;
    if (!check_view(s, view, l, err)) return false;
    const uint32_t dim = s.linear_dim, v = s.value_heads * dim, keys = s.key_heads * dim, ch = 2 * keys + v;
    const RecParams rec = recurrence(s, view, keep);
    const KernelBuffer args[] = {
        kernel_arg(at(view.scratch, l.vectors.qkv), uint64_t{keep} * ch * 2, false),
        kernel_arg(at(view.scratch, l.vectors.k), uint64_t{keep} * keys * 4, false),
        kernel_arg(at(view.scratch, l.vectors.funcs), uint64_t{keep} * s.value_heads * kGdnFunctions * 4, false),
        kernel_arg(at(view.scratch, l.delta), uint64_t{keep} * v * 4, false),
        kernel_arg(at(view.state, l.state.history), uint64_t{3} * ch * 2, true),
        kernel_arg(at(view.state, l.state.recurrent), uint64_t{v} * dim * 4, true),
    };
    return d.encode_kernel(batch, kQwen4GdnColumnsLibrary, "qw_gdn_fold", args, 6, &rec, sizeof rec,
                           one_thread_each(v * 8), err);
}

}  // namespace stbl::models::qwen4_moe::metal
