#include "models/qwen4_moe/metal/kv_attention.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/qsa_columns.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

uint64_t qsa_blocks_offset(const QsaLayout &step, bool columns, uint32_t column, bool wide) {
    return step.blocks + (columns ? (column_room(wide) - 1) * step.scores + column * (step.o - step.scores) : 0);
}

bool kv_staging_layout(const ModelShape &s, uint64_t max_cold, KvStagingLayout &out, ComputeError &err) {
    out = {};
    if (!max_cold) return true;
    // The tile can request at most eight selections and never more groups
    // than fit in the cold prefix. Both BF16 planes hold four rows per group.
    constexpr uint64_t limit = 64ull << 20;
    const uint64_t top = s.index_budget / 4;
    const uint64_t groups = std::min(max_cold, top * kForwardWidth);
    const uint64_t maps = kForwardWidth * (top + 2) * 32 * sizeof(uint32_t);
    const uint64_t words = uint64_t{s.kv_heads} * s.head_dim;
    if (!groups || !words || max_cold > (1u << 28) || maps >= limit || words > (limit - maps) / 16 / groups) {
        err = {"tiered KV", "invalid shape or staging exceeds 64 MiB"};
        return false;
    }
    out.groups = static_cast<uint32_t>(groups);
    out.device_bytes = groups * 16 * words + maps;
    out.host_bytes = (max_cold + groups) * sizeof(uint32_t);
    return true;
}

bool KvAttention::prepare(const Dispatcher &d, const ModelShape &s, uint64_t max_cold, ComputeError &err, bool lazy) {
    if (max_cold_) {
        err = {"tiered KV", "staging already prepared"};
        return false;
    }
    KvStagingLayout layout;
    if (!kv_staging_layout(s, max_cold, layout, err)) return false;
    if (!max_cold) return true;
    if (layout.device_bytes > d.device_caps().max_buffer_length_bytes) {
        err = {"tiered KV", "staging exceeds maxBufferLength"};
        return false;
    }
    if (!lazy && !allocate(d, max_cold, layout, err)) return false;
    max_cold_ = max_cold;
    layout_ = layout;
    return true;
}

bool KvAttention::ensure(const Dispatcher &d, ComputeError &err) {
    return !max_cold_ || storage_.valid() || allocate(d, max_cold_, layout_, err);
}

bool KvAttention::allocate(const Dispatcher &d, uint64_t max_cold, const KvStagingLayout &layout, ComputeError &err) {
    try {
        // A failed first gather must leave no partial maps or buffer behind on retry.
        KvGather gather;
        DeviceBuffer storage;
        gather.reserve(max_cold, layout.groups);
        if (!d.alloc_shared(layout.device_bytes, storage, err)) return false;
        if (storage.bytes() != layout.device_bytes) {
            err = {"tiered KV", "unexpected staging allocation size"};
            return false;
        }
        gather_ = std::move(gather);
        storage_ = std::move(storage);
    } catch (const std::exception &e) {
        err = {"tiered KV", e.what()};
        return false;
    }
    return true;
}

bool KvAttention::encode(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const QsaView &v,
                         KvCache &cache, uint32_t columns, const uint32_t *counts, ComputeError &err,
                         const DeviceSpan &parallel, bool next_prefill_tile) {
    QsaLayout step, a;
    QsaStateLayout state;
    if (!qsa_layout(s, v.context, step, err, true) || !qsa_state_layout(s, v.context, state, err, v.kv_rows)) return false;
    if (columns) {
        if (!qsa_columns_layout(s, v.context, a, err, true)) return false;
    } else a = step;

    const auto at = [](DeviceSpan span, uint64_t off) { return DeviceSpan{span.buffer, span.offset_bytes + off}; };
    const uint32_t width = columns ? columns : 1;
    const uint32_t hd = s.head_dim, qrow = s.heads * hd;
    const uint64_t row_bytes = uint64_t{s.kv_heads} * hd * 2;
    // Each query selects at most budget/4 complete groups. Its partial tail,
    // the closing block and MTP's extensions are always in the hot allocation.
    const uint64_t top = s.index_budget / 4;
    const uint64_t map_stride = (top + 2) * 32 * sizeof(uint32_t);
    const uint64_t plane = layout_.groups * 4 * row_bytes;
    const uint64_t bytes = 2 * plane + kForwardWidth * map_stride;
    if (!counts || width > kForwardWidth || v.position >= v.context ||
        width > v.context - v.position || !max_cold_ || cache.cold() > max_cold_ || bytes != layout_.device_bytes) {
        err = {"tiered KV", "query exceeds its reserved staging area"};
        return false;
    }
    // A wrong row would still lie inside the ring and read another position.
    if (v.kv_rows != cache.rows() || row_bytes != cache.row_bytes() || v.kv_position != cache.offset(v.position) ||
        !cache.fits(v.position, width)) {
        err = {"tiered KV", "the view does not match the hot cache"};
        return false;
    }
    // The host reads the block lists below, before any dispatch checks a slice.
    const auto work = kernel_arg(v.scratch, a.total_bytes, true).slice;
    const auto kept = kernel_arg(v.state, state.total_bytes, true).slice;
    const auto out = kernel_arg(v.out, uint64_t{width} * s.hidden * 2, true).slice;
    if (!validate_buffer_slice(work, a.total_bytes, 16, "scratch", err) ||
        !validate_buffer_slice(kept, state.total_bytes, 16, "state", err) ||
        !validate_buffer_slice(out, uint64_t{width} * s.hidden * 2, 2, "output", err)) return false;
    if (slices_overlap(work, kept) || slices_overlap(out, work) || slices_overlap(out, kept)) {
        err = {"overlap", "tiered QSA output, scratch and state must be disjoint"};
        return false;
    }
    if (parallel.buffer) {
        if (!supports_parallel_qsa(d, s)) {
            err = {"tiered KV", "parallel attention needs the measured device, shader and shape"};
            return false;
        }
        const uint64_t size = kv_parallel_bytes(s, step.max_entries);
        const auto region = kernel_arg(parallel, size, true).slice;
        if (!validate_buffer_slice(region, size, 16, "parallel KV attention", err)) return false;
        if (slices_overlap(region, work) || slices_overlap(region, kept) || slices_overlap(region, out) ||
            slices_overlap(region, kernel_arg(v.weights.o, uint64_t{s.hidden} * qrow * 2, false).slice)) {
            err = {"overlap", "parallel KV attention needs separate block storage"};
            return false;
        }
    }
    // Adjacent layers can have identical shapes and cursors. Their hot
    // planes must still belong to the cache that supplies the cold rows.
    const auto *base = static_cast<const uint8_t *>(v.state.buffer->contents());
    if (!base || !cache.bound_to(base + v.state.offset_bytes + state.keys, base + v.state.offset_bytes + state.values)) {
        err = {"tiered KV", "the state does not address this layer's hot ring"};
        return false;
    }
    if (!ensure(d, err)) return false;
    auto *storage = static_cast<uint8_t *>(storage_.contents());
    const auto *scratch = static_cast<const uint8_t *>(v.scratch.buffer->contents()) + v.scratch.offset_bytes;
    try {
        gather_.begin(cache, v.position, layout_.groups, storage, storage + plane, next_prefill_tile);
        for (uint32_t i = 0; i < width; ++i) {
            const auto n = counts[i];
            if (!n || n > (v.position + i) / kQsaKeyBlock + 1 || n > top + 2) {
                err = {"tiered KV", "invalid block count"};
                return false;
            }
            const auto *list = reinterpret_cast<const uint32_t *>(scratch + qsa_blocks_offset(step, columns != 0, i));
            auto *map = reinterpret_cast<uint32_t *>(storage + 2 * plane + i * map_stride);
            gather_.map(cache, v.position + i, list, n, map);
        }
    } catch (const std::exception &e) {
        err = {"tiered KV", e.what()};
        return false;
    }
    const auto o = at(v.scratch, a.o);
    for (uint32_t i = 0; i < width; ++i) {
        const uint32_t n = counts[i];
        const auto q = kernel_arg(at(v.scratch, a.q + i * qrow * 2), qrow * 2, false);
        const auto raw = kernel_arg(at(v.scratch, a.qraw + i * qrow * 4), qrow * 4, false);
        const auto keys = kernel_arg(at(v.state, state.keys), v.kv_rows * row_bytes, false);
        const auto values = kernel_arg(at(v.state, state.values), v.kv_rows * row_bytes, false);
        const auto blocks = kernel_arg(at(v.scratch, qsa_blocks_offset(step, columns != 0, i)), n * kQsaBlockWords * 4, false);
        const auto attention = kernel_arg(at(o, i * qrow * 2), qrow * 2, true);
        const auto sig = kernel_arg(at(v.scratch, a.sig), qrow * 4, true);
        const auto closed = kernel_arg(at(v.scratch, a.closed), (qrow + s.heads) * 4, true);
        const auto cold_k = kernel_arg({&storage_, 0}, plane, false);
        const auto cold_v = kernel_arg({&storage_, plane}, plane, false);
        const auto rows = kernel_arg({&storage_, 2 * plane + i * map_stride}, n * 32 * sizeof(uint32_t), false);
        const uint32_t pairs = s.heads * n;
        const auto trace = at(v.scratch, a.trace);
        const uint64_t traces = uint64_t{pairs} * kQsaTraceValues * 4;
        const struct {
            uint32_t head_dim, kv_heads, per_kv, entries, last;
            float scale;
        } params{hd, s.kv_heads, s.heads / s.kv_heads, n, static_cast<uint32_t>((v.position + i) / kQsaKeyBlock),
                 1.0f / std::sqrt(static_cast<float>(hd))};
        if (!parallel.buffer) {
            const KernelBuffer args[] = {q, raw, keys, values, blocks, attention, kernel_arg(trace, traces, true),
                                         sig, closed, cold_k, cold_v, rows};
            if (!d.encode_kernel(batch, kTieredLibrary, "qw_tiered_attention", args, 12, &params, sizeof params,
                                 {s.heads, std::max(hd, kQsaKeyBlock)}, err)) return false;
            continue;
        }
        // Dispatches are ordered. Reuse the existing parallel workspace
        // and the trace only after the preceding column's reduction.
        const uint64_t maxima_bytes = uint64_t{pairs} * 4, products_bytes = maxima_bytes * (hd + 8);
        const auto maxima = at(parallel, 16), products = at(maxima, maxima_bytes);
        const KernelBuffer logits[] = {q, keys, cold_k, rows, blocks, kernel_arg(trace, traces, true),
                                       kernel_arg(maxima, maxima_bytes, true), kernel_arg(parallel, 4, true)};
        const KernelBuffer partials[] = {values, cold_v, rows, blocks, kernel_arg(maxima, maxima_bytes, false),
                                         kernel_arg(trace, traces, true), kernel_arg(products, products_bytes, true)};
        const KernelBuffer reduce[] = {raw, blocks, kernel_arg(trace, traces, false), kernel_arg(products, products_bytes, false),
                                       attention, sig, closed, kernel_arg(parallel, 4, false)};
        if (!d.encode_kernel(batch, kTieredLibrary, "qw_tiered_block_logits", logits, 8, &params, sizeof params,
                             {pairs, kQsaKeyBlock}, err) ||
            !d.encode_kernel(batch, kTieredLibrary, "qw_tiered_block_products", partials, 7, &params, sizeof params,
                             {pairs, hd}, err) ||
            !d.encode_kernel(batch, kQwen4Library, "qw_block_reduce", reduce, 8, &params, sizeof params,
                             {s.heads, hd}, err)) return false;
    }
    if (!columns) return encode_projection(d, batch, s.hidden, qrow, v.weights.o, o, v.out, err);
    return encode_projection_columns(d, batch, {s.hidden, qrow, v.weights.o, o, v.out, {}}, columns, err);
}

}  // namespace stbl::models::qwen4_moe::metal
