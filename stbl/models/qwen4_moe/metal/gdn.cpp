#include "models/qwen4_moe/metal/gdn.h"

#include <cmath>

#include "models/qwen4_moe/metal/gated_residual.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

bool refuse(ComputeError &err, const char *field, const char *why) {
    err.field = field;
    err.message = why;
    return false;
}

// The parameter blocks of kernels_qwen4.metal.
struct GdnConvParams {
    uint32_t channels;
    uint32_t row;
};

struct GdnNormParams {
    uint32_t key_heads;
    uint32_t dim;
    float q_scale;
    float l2_eps;
};

struct GdnRecParams {
    uint32_t value_heads;
    uint32_t per_key;
    uint32_t dim;
};

struct GdnOutParams {
    uint32_t dim;
    float inv_count;
    float eps;
};

constexpr uint32_t kGroup = 256;

KernelGrid one_thread_each(uint32_t count) { return {(count + kGroup - 1) / kGroup, kGroup}; }

DeviceSpan at(const DeviceSpan &base, uint64_t offset) { return {base.buffer, base.offset_bytes + offset}; }

uint32_t channels(const ModelShape &s) { return (2 * s.key_heads + s.value_heads) * s.linear_dim; }

// Offsets of consecutive runs, each starting at a multiple of 16 bytes.
struct Cursor {
    uint64_t next = 0;
    uint64_t take(uint64_t bytes) {
        const uint64_t offset = next;
        next += (bytes + 15) & ~uint64_t{15};
        return offset;
    }
};

}  // namespace

bool check_gdn_shape(const ModelShape &s, ComputeError &err) {
    err = {};
    if (s.linear_dim == 0 || s.linear_dim % 32 != 0 || s.linear_dim > 1024) {
        return refuse(err, "shape", "the GDN head size must be a multiple of 32 up to 1024");
    }
    if (s.key_heads == 0 || s.value_heads == 0 || s.value_heads % s.key_heads != 0 || s.value_heads > 4096) {
        return refuse(err, "shape", "value heads must be a multiple of the key heads");
    }
    if (s.hidden == 0 || s.hidden % 32 != 0 || s.hidden > (1u << 20)) return refuse(err, "shape", "hidden must be a multiple of 32");
    if (!(s.eps > 0.0f) || !std::isfinite(s.eps)) return refuse(err, "shape", "normalization epsilon");
    return true;
}

bool gdn_state_layout(const ModelShape &s, GdnStateLayout &out, ComputeError &err) {
    out = {};
    if (!check_gdn_shape(s, err)) return false;
    Cursor c;
    GdnStateLayout lay;
    lay.history = c.take(uint64_t{3} * channels(s) * 2);
    lay.recurrent = c.take(uint64_t{s.value_heads} * s.linear_dim * s.linear_dim * 4);
    lay.total_bytes = c.next;
    out = lay;
    return true;
}

bool gdn_layout(const ModelShape &s, GdnLayout &out, ComputeError &err) {
    out = {};
    if (!check_gdn_shape(s, err)) return false;
    const uint64_t ch = channels(s), v = uint64_t{s.value_heads} * s.linear_dim, keys = uint64_t{s.key_heads} * s.linear_dim;
    Cursor c;
    GdnLayout lay;
    lay.qkv = c.take(ch * 2);
    lay.z = c.take(v * 2);
    lay.a = c.take(uint64_t{s.value_heads} * 2);
    lay.b = c.take(uint64_t{s.value_heads} * 2);
    lay.conv = c.take(ch * 2);
    lay.silu = c.take(ch * 4);
    lay.q = c.take(keys * 4);
    lay.k = c.take(keys * 4);
    lay.inv_norm = c.take(uint64_t{2} * s.key_heads * 4);
    lay.funcs = c.take(uint64_t{s.value_heads} * kGdnFunctions * 4);
    lay.beta = c.take(uint64_t{s.value_heads} * 2);
    lay.o = c.take(v * 2);
    lay.gated = c.take(v * 2);
    lay.inv_rms = c.take(uint64_t{s.value_heads} * 4);
    lay.sig = c.take(v * 4);
    lay.total_bytes = c.next;
    out = lay;
    return true;
}

bool encode_gdn(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const GdnView &view, ComputeError &err) {
    GdnLayout lay;
    GdnStateLayout keep;
    if (!gdn_layout(s, lay, err) || !gdn_state_layout(s, keep, err)) return false;
    if (!view.scratch.buffer || view.scratch.offset_bytes % 16 != 0) {
        return refuse(err, "scratch", "missing, or not at a multiple of 16 bytes");
    }
    if (!view.state.buffer || view.state.offset_bytes % 16 != 0) {
        return refuse(err, "state", "missing, or not at a multiple of 16 bytes");
    }
    const uint32_t dim = s.linear_dim, vh = s.value_heads, kh = s.key_heads, ch = channels(s), v = vh * dim;
    const DeviceSpan qkv = at(view.scratch, lay.qkv), z = at(view.scratch, lay.z), a = at(view.scratch, lay.a);
    const DeviceSpan b = at(view.scratch, lay.b), conv = at(view.scratch, lay.conv), q = at(view.scratch, lay.q);
    const DeviceSpan k = at(view.scratch, lay.k), funcs = at(view.scratch, lay.funcs), beta = at(view.scratch, lay.beta);
    const DeviceSpan o = at(view.scratch, lay.o), gated = at(view.scratch, lay.gated);
    const GdnWeights &w = view.weights;

    if (!encode_projection(d, batch, ch, s.hidden, w.qkv, view.x, qkv, err) ||
        !encode_projection(d, batch, v, s.hidden, w.z, view.x, z, err) ||
        !encode_projection(d, batch, vh, s.hidden, w.a, view.x, a, err) ||
        !encode_projection(d, batch, vh, s.hidden, w.b, view.x, b, err)) {
        return false;
    }

    const KernelBuffer conv_args[5] = {
        kernel_arg(qkv, uint64_t{ch} * 2, false),
        kernel_arg(w.conv, uint64_t{ch} * 4 * 2, false),
        kernel_arg(at(view.state, keep.history), uint64_t{3} * ch * 2, true),
        kernel_arg(conv, uint64_t{ch} * 2, true),
        kernel_arg(at(view.scratch, lay.silu), uint64_t{ch} * 4, true),
    };
    const GdnConvParams conv_params{ch, static_cast<uint32_t>(view.position % 3)};
    if (!d.encode_kernel(batch, kQwen4Library, "qw_gdn_conv", conv_args, 5, &conv_params, sizeof conv_params,
                         one_thread_each(ch), err)) {
        return false;
    }

    const uint64_t key_bytes = uint64_t{kh} * dim * 4;
    const KernelBuffer norm_args[4] = {
        kernel_arg(conv, uint64_t{2} * kh * dim * 2, false),
        kernel_arg(q, key_bytes, true),
        kernel_arg(k, key_bytes, true),
        kernel_arg(at(view.scratch, lay.inv_norm), uint64_t{2} * kh * 4, true),
    };
    const GdnNormParams norm_params{kh, dim, 1.0f / std::sqrt(static_cast<float>(dim)), 1e-6f};
    if (!d.encode_kernel(batch, kQwen4Library, "qw_gdn_l2norm", norm_args, 4, &norm_params, sizeof norm_params,
                         {2 * kh, 32}, err)) {
        return false;
    }

    const KernelBuffer gate_args[6] = {
        kernel_arg(a, uint64_t{vh} * 2, false),
        kernel_arg(b, uint64_t{vh} * 2, false),
        kernel_arg(w.a_log, uint64_t{vh} * 2, false),
        kernel_arg(w.dt_bias, uint64_t{vh} * 2, false),
        kernel_arg(funcs, uint64_t{vh} * kGdnFunctions * 4, true),
        kernel_arg(beta, uint64_t{vh} * 2, true),
    };
    if (!d.encode_kernel(batch, kQwen4Library, "qw_gdn_gates", gate_args, 6, &vh, sizeof vh, one_thread_each(vh), err)) {
        return false;
    }

    const KernelBuffer rec_args[7] = {
        kernel_arg(q, key_bytes, false),
        kernel_arg(k, key_bytes, false),
        kernel_arg(at(conv, uint64_t{2} * kh * dim * 2), uint64_t{v} * 2, false),
        kernel_arg(funcs, uint64_t{vh} * kGdnFunctions * 4, false),
        kernel_arg(beta, uint64_t{vh} * 2, false),
        kernel_arg(at(view.state, keep.recurrent), uint64_t{v} * dim * 4, true),
        kernel_arg(o, uint64_t{v} * 2, true),
    };
    const GdnRecParams rec_params{vh, vh / kh, dim};
    if (!d.encode_kernel(batch, kQwen4Library, "qw_gdn_recurrence", rec_args, 7, &rec_params, sizeof rec_params,
                         one_thread_each(v), err)) {
        return false;
    }

    const KernelBuffer out_args[6] = {
        kernel_arg(o, uint64_t{v} * 2, false),
        kernel_arg(z, uint64_t{v} * 2, false),
        kernel_arg(w.norm, uint64_t{dim} * 2, false),
        kernel_arg(gated, uint64_t{v} * 2, true),
        kernel_arg(at(view.scratch, lay.inv_rms), uint64_t{vh} * 4, true),
        kernel_arg(at(view.scratch, lay.sig), uint64_t{v} * 4, true),
    };
    const GdnOutParams out_params{dim, 1.0f / static_cast<float>(dim), s.eps};
    if (!d.encode_kernel(batch, kQwen4Library, "qw_gdn_output", out_args, 6, &out_params, sizeof out_params, {vh, dim}, err)) {
        return false;
    }
    return encode_projection(d, batch, s.hidden, v, w.out, gated, view.out, err);
}

}  // namespace stbl::models::qwen4_moe::metal
