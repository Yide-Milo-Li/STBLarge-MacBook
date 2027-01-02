#include "models/qwen4_moe/metal/qsa_columns.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/kv_attention.h"
#include "models/qwen4_moe/metal/kv_selection.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

DeviceSpan at(DeviceSpan base, uint64_t offset) { return {base.buffer, base.offset_bytes + offset}; }

uint8_t *data(DeviceSpan span) { return static_cast<uint8_t *>(span.buffer->contents()) + span.offset_bytes; }

uint64_t align16(uint64_t bytes) { return (bytes + 15) & ~uint64_t{15}; }

uint32_t slot_words(const ModelShape &s) { return (s.index_heads + 1) * s.index_dim; }

struct Layouts {
    QsaStateLayout state;
    QsaLayout step, columns;

    uint64_t selection_stride() const { return step.o - step.scores; }
};

bool scratch_layout(const ModelShape &s, uint64_t context, Layouts &l, ComputeError &err, bool tiered, bool wide) {
    const uint32_t room = column_room(wide);
    if (!qsa_layout(s, context, l.step, err, tiered)) return false;
    const auto &one = l.step;
    auto &a = l.columns;
    a = one;
    a.qraw *= room;
    a.kraw *= room;
    a.q *= room;
    a.iq *= room;
    a.mean *= room;
    a.rope *= room;
    a.inv_rms *= room;
    // Leave each score vector adjacent to its block list, exactly as qsa_write_blocks expects.
    a.scores *= room;
    a.blocks = a.scores + (one.blocks - one.scores);
    a.o *= room;
    // Only the last attention trace survives. Keeping a copy for each column would multiply the
    // largest context-dependent allocation in every layer.
    a.trace *= room;
    a.sig = a.trace + (one.sig - one.trace);
    a.closed = a.trace + (one.closed - one.trace);
    a.total_bytes = a.trace + (one.total_bytes - one.trace) +
                    uint64_t{s.index_ratio - 1 + room} * slot_words(s) * 2;
    return true;
}

bool layouts(const ModelShape &s, const QsaView &v, uint32_t columns, Layouts &l, ComputeError &err) {
    if (!scratch_layout(s, v.context, l, err, v.kv_rows != 0, v.wide) ||
        !qsa_state_layout(s, v.context, l.state, err, v.kv_rows)) return false;
    if (!columns || columns > column_room(v.wide)) {
        err = {"columns", "QSA needs 1..8 positions, 1..16 with a wide scratch"};
        return false;
    }
    if (v.position >= v.context || columns > v.context - v.position) {
        err = {"context", "QSA columns extend beyond the context"};
        return false;
    }
    if (v.kv_rows && (v.kv_position >= v.kv_rows || columns > v.kv_rows - v.kv_position)) {
        err = {"kv", "QSA columns extend beyond the hot cache"};
        return false;
    }
    const BufferSlice scratch = kernel_arg(v.scratch, l.columns.total_bytes, true).slice;
    const BufferSlice state = kernel_arg(v.state, l.state.total_bytes, true).slice;
    if (!validate_buffer_slice(scratch, l.columns.total_bytes, 16, "scratch", err) ||
        !validate_buffer_slice(state, l.state.total_bytes, 16, "state", err)) return false;
    if (slices_overlap(scratch, state)) {
        err = {"scratch", "QSA scratch overlaps the committed state"};
        return false;
    }
    return true;
}

// One position's part of the parallel workspace. The block partials come first.
struct ParallelPart {
    uint64_t trace, sig, closed, total;

    ParallelPart(const ModelShape &s, uint32_t max_entries) {
        const uint64_t qrow = uint64_t{s.heads} * s.head_dim;
        trace = align16(parallel_qsa_bytes(max_entries));
        sig = trace + align16(uint64_t{s.heads} * std::min(max_entries, kParallelQsaBlocks) * kQsaTraceValues * 4);
        closed = sig + align16(qrow * 4);
        total = closed + align16((qrow + s.heads) * 4);
    }
};

// Column i for the single-position selector. Its scores and block list are at the
// step layout's offsets. No other field of that layout is valid in this view.
QsaView column_view(const QsaView &v, const Layouts &l, uint32_t i) {
    QsaView row = v;
    row.position += i;
    row.kv_position += i;
    row.scratch = at(v.scratch, l.columns.scores - l.step.scores + i * l.selection_stride());
    return row;
}

// Bind the single-position kernel to one column of the projections.
bool norm_rope(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, uint32_t heads, uint32_t dim,
               DeviceSpan input, uint32_t stride, DeviceSpan weight, DeviceSpan rope, DeviceSpan out,
               DeviceSpan inv, ComputeError &err) {
    const KernelBuffer args[] = {
        kernel_arg(input, (uint64_t{heads - 1} * stride + dim) * 2, false),
        kernel_arg(weight, uint64_t{dim} * 2, false),
        kernel_arg(rope, uint64_t{s.rotary_dim} * 2, false),
        kernel_arg(out, uint64_t{heads} * dim * 2, true),
        kernel_arg(inv, uint64_t{heads} * 4, true),
    };
    const struct {
        uint32_t dim, rotary, x_stride, out_stride;
        float inv_count, eps;
    } params{dim, s.rotary_dim, stride, dim, 1.0f / static_cast<float>(dim), s.eps};
    return d.encode_kernel(batch, kQwen4Library, "qw_norm_rope", args, 5, &params, sizeof params, {heads, dim}, err);
}

}  // namespace

bool qsa_columns_layout(const ModelShape &s, uint64_t context, QsaLayout &out, ComputeError &err, bool tiered, bool wide) {
    Layouts l;
    const bool ok = scratch_layout(s, context, l, err, tiered, wide);
    out = l.columns;
    return ok;
}

bool encode_qsa_front_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const QsaView &v,
                              uint32_t columns, ComputeError &err, QsaFront mode) {
    Layouts l;
    if (!layouts(s, v, columns, l, err)) return false;
    if (mode == QsaFront::kExtendAnchor) {
        err = {"mode", "QSA columns cannot extend an anchor"};
        return false;
    }
    const bool query = mode == QsaFront::kFull;
    const bool compact = supports_compact_qsa(d, s);
    const QsaLayout &a = l.columns;
    const QsaWeights &w = v.weights;
    const uint32_t hd = s.head_dim, id = s.index_dim, qrow = s.heads * hd, kvrow = s.kv_heads * hd;
    const uint64_t slot = uint64_t{slot_words(s)} * 2;
    const uint32_t room = column_room(v.wide);
    const DeviceSpan pending = at(v.scratch, a.total_bytes - room * slot);
    const DeviceSpan values = at(v.state, l.state.values + v.write_row() * kvrow * 2);
    const auto project = [&](uint32_t rows, DeviceSpan weights, DeviceSpan out) {
        return encode_projection_columns(d, batch, {rows, s.hidden, weights, v.x, out, {}}, columns, err);
    };
    if ((query && !project(2 * qrow, w.q, at(v.scratch, a.qraw))) || !project(kvrow, w.k, at(v.scratch, a.kraw)) ||
        !project(kvrow, w.v, values) || !project(slot_words(s), w.index_qk, pending)) return false;

    // Prefix the contiguous projections with the incomplete group. Every group that
    // closes in this forward now has four consecutive slots, including across rollback.
    const uint64_t prefix = v.position % s.index_ratio * slot;
    if (prefix) memcpy(data(pending) - prefix, data(v.state) + l.state.ring, prefix);
    for (uint32_t i = 0; i < columns; ++i) {
        const uint64_t pos = v.position + i;
        const DeviceSpan rope = at(v.scratch, a.rope + i * 2 * a.rope_stride);
        const DeviceSpan inv = at(v.scratch, a.inv_rms + i * (l.step.scores - l.step.inv_rms));
        const DeviceSpan iq = at(v.scratch, a.iq + i * s.index_heads * id * 2);
        const DeviceSpan key = at(v.state, l.state.keys + (v.write_row() + i) * kvrow * 2);
        qsa_rope_row(s, pos, reinterpret_cast<uint16_t *>(data(rope)));
        if ((query && !norm_rope(d, batch, s, s.heads, hd, at(v.scratch, a.qraw + i * qrow * 4), 2 * hd, w.q_norm, rope,
                                 at(v.scratch, a.q + i * qrow * 2), inv, err)) ||
            !norm_rope(d, batch, s, s.kv_heads, hd, at(v.scratch, a.kraw + i * kvrow * 2), hd, w.k_norm, rope,
                       key, at(inv, s.heads * 4), err) ||
            (query && !norm_rope(d, batch, s, s.index_heads, id, at(pending, i * slot), id, w.index_q_norm, rope,
                                 iq, at(inv, (s.heads + s.kv_heads) * 4), err))) return false;

        const uint32_t groups = static_cast<uint32_t>((pos + 1) / s.index_ratio);
        if ((pos + 1) % s.index_ratio == 0) {
            const DeviceSpan group_rope = at(rope, a.rope_stride);
            qsa_rope_row(s, pos + 1 - s.index_ratio, reinterpret_cast<uint16_t *>(data(group_rope)));
            const DeviceSpan mean = at(v.scratch, a.mean + i * id * 2);
            const uint64_t raw_bytes = (s.index_ratio - 1) * slot + id * 2;
            const DeviceSpan raw = at(v.scratch, a.total_bytes - (room - i - 1) * slot - raw_bytes);
            const KernelBuffer args[] = {kernel_arg(raw, raw_bytes, false), kernel_arg(mean, id * 2, true)};
            const uint32_t params[] = {id, slot_words(s)};
            if (!d.encode_kernel(batch, kQwen4Library, "qw_idx_mean", args, 2, params, sizeof params,
                                 {(id + 255) / 256, 256}, err) ||
                !norm_rope(d, batch, s, 1, id, mean, id, w.index_k_norm, group_rope,
                           at(v.state, l.state.pooled + uint64_t{groups - 1} * id * 2),
                           at(inv, (s.heads + s.kv_heads + s.index_heads) * 4), err)) return false;
        }
        if (query && !compact && qsa_selects(s, pos)) {
            const KernelBuffer args[] = {
                kernel_arg(iq, s.index_heads * id * 2, false),
                kernel_arg(at(v.state, l.state.pooled), uint64_t{groups} * id * 2, false),
                kernel_arg(at(v.scratch, a.scores + i * l.selection_stride()), uint64_t{groups} * 4, true),
            };
            const struct {
                uint32_t heads, dim;
                float scale;
            } params{s.index_heads, id, 1.0f / std::sqrt(static_cast<float>(id))};
            if (!d.encode_kernel(batch, kQwen4Library, "qw_idx_scores", args, 3, &params, sizeof params, {groups, 32}, err))
                return false;
        }
    }
    // One dispatch for every column, once the last of them has closed its group.
    if (!query || !compact || !qsa_selects(s, v.position + columns - 1)) return true;
    return encode_compact_scores(d, batch, s, v.position, columns, at(v.scratch, a.iq), at(v.state, l.state.pooled),
                                 at(v.scratch, a.scores), l.selection_stride(), err);
}

bool qsa_write_column_blocks(const ModelShape &s, const QsaView &v, uint32_t columns,
                             uint32_t *entries, ComputeError &err) {
    Layouts l;
    if (!layouts(s, v, columns, l, err)) return false;
    for (uint32_t i = 0; i < columns; ++i) {
        if (!qsa_write_blocks(s, column_view(v, l, i), entries[i], err)) return false;
    }
    return true;
}

bool encode_qsa_attention_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const QsaView &v,
                                  uint32_t columns, const uint32_t *counts, ComputeError &err) {
    Layouts l;
    if (!layouts(s, v, columns, l, err)) return false;
    const QsaLayout &a = l.columns;
    // The output projection does not bind the committed ring or pending rows.
    // They must both survive until the caller decides which positions to keep.
    const auto out = kernel_arg(v.out, uint64_t{columns} * s.hidden * 2, true).slice;
    if (slices_overlap(out, v.state.buffer->slice(v.state.offset_bytes, l.state.total_bytes)) ||
        slices_overlap(out, v.scratch.buffer->slice(v.scratch.offset_bytes, a.total_bytes))) {
        err = {"overlap", "QSA output overlaps state or scratch"};
        return false;
    }
    if (v.kv_rows && v.kv_position != v.position) {
        err = {"kv", "QSA columns need gathered rows"};
        return false;
    }
    const uint32_t hd = s.head_dim, qrow = s.heads * hd, kvrow = s.kv_heads * hd;
    const DeviceSpan o = at(v.scratch, a.o);
    for (uint32_t i = 0; i < columns; ++i) {
        QsaView row = v;
        row.position = v.position + i;
        row.scratch = at(v.scratch, a.scores - l.step.scores + i * l.selection_stride());
        const uint32_t entries = counts[i];
        if (!entries || entries > row.position / kQsaKeyBlock + 1 || entries > l.step.max_entries) {
            err = {"entries", "invalid QSA column block count"};
            return false;
        }

        // Later keys and values already exist. Both the mask and the bound prefix end here.
        const uint64_t cached = (row.position + 1) * kvrow * 2;
        const KernelBuffer args[] = {
            kernel_arg(at(v.scratch, a.q + i * qrow * 2), qrow * 2, false),
            kernel_arg(at(v.scratch, a.qraw + i * qrow * 4), qrow * 4, false),
            kernel_arg(at(v.state, l.state.keys), cached, false),
            kernel_arg(at(v.state, l.state.values), cached, false),
            kernel_arg(at(row.scratch, l.step.blocks), entries * kQsaBlockWords * 4, false),
            kernel_arg(at(o, i * qrow * 2), qrow * 2, true),
            kernel_arg(at(v.scratch, a.trace), uint64_t{s.heads} * entries * kQsaTraceValues * 4, true),
            kernel_arg(at(v.scratch, a.sig), qrow * 4, true),
            kernel_arg(at(v.scratch, a.closed), (qrow + s.heads) * 4, true),
        };
        const struct {
            uint32_t head_dim, kv_heads, per_kv, entries, last;
            float scale;
        } params{hd, s.kv_heads, s.heads / s.kv_heads, entries, static_cast<uint32_t>(row.position / kQsaKeyBlock),
                 1.0f / std::sqrt(static_cast<float>(hd))};
        if (!d.encode_kernel(batch, kQwen4Library, "qw_qsa_attention", args, 9, &params, sizeof params,
                             {s.heads, std::max(hd, kQsaKeyBlock)}, err)) return false;
    }
    return encode_projection_columns(d, batch, {s.hidden, qrow, v.weights.o, o, v.out, {}}, columns, err);
}

uint64_t resident_qsa_bytes(const ModelShape &s, const QsaView &v, uint32_t columns, const uint32_t *counts) {
    const uint32_t width = columns ? columns : 1;
    if (!counts || v.wide || width > kForwardWidth || v.position >= v.context || width > v.context - v.position ||
        v.position + width - 1 < uint64_t{kParallelQsaBlocks} * kQsaKeyBlock) return 0;
    if (v.kv_rows) {
        // The first group spills at hot + 4, before the first physical wrap.
        // Pending columns can cross that boundary until the caller commits.
        if (v.kv_rows <= KvCache::rows(0) || v.kv_position != v.position) return 0;
        const uint64_t hot = v.kv_rows - KvCache::rows(0);
        if (hot % 4 || hot > v.context || v.position >= hot + 4 || v.position + width > v.kv_rows - kForwardWidth) return 0;
    }
    uint32_t peak = 0;
    for (uint32_t i = 0; i < width; ++i) {
        if (!counts[i] || counts[i] > (v.position + i) / kQsaKeyBlock + 1 || counts[i] > kv_block_bound(s.index_budget)) return 0;
        peak = std::max(peak, counts[i]);
    }
    return (width - 1) * 16 + kv_parallel_bytes(s, peak);
}

bool encode_resident_qsa(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const QsaView &v,
                         uint32_t columns, const uint32_t *counts, DeviceSpan workspace, ComputeError &err) {
    const auto bytes = resident_qsa_bytes(s, v, columns, counts);
    if (!bytes || !supports_parallel_qsa(d, s)) {
        err = {"parallel_qsa", "unsupported resident selection, device, shape or shader"};
        return false;
    }
    Layouts l;
    if (!scratch_layout(s, v.context, l, err, v.kv_rows != 0, false) ||
        !qsa_state_layout(s, v.context, l.state, err, v.kv_rows)) return false;
    const auto &a = columns ? l.columns : l.step;
    const uint32_t width = columns ? columns : 1, qrow = s.heads * s.head_dim;
    const auto scratch = kernel_arg(v.scratch, a.total_bytes, true).slice;
    const auto state = kernel_arg(v.state, l.state.total_bytes, false).slice;
    const auto out = kernel_arg(v.out, uint64_t{width} * s.hidden * 2, true).slice;
    const auto region = kernel_arg(workspace, bytes, true).slice;
    if (!validate_buffer_slice(scratch, a.total_bytes, 16, "scratch", err) ||
        !validate_buffer_slice(state, l.state.total_bytes, 16, "state", err) ||
        !validate_buffer_slice(out, uint64_t{width} * s.hidden * 2, 2, "output", err) ||
        !validate_buffer_slice(region, bytes, 16, "workspace", err)) return false;
    if (slices_overlap(scratch, state) || slices_overlap(out, scratch) || slices_overlap(out, state) ||
        slices_overlap(region, out) || slices_overlap(region, state) || slices_overlap(region, scratch) ||
        slices_overlap(region, kernel_arg(v.weights.o, uint64_t{s.hidden} * qrow * 2, false).slice)) {
        err = {"overlap", "resident QSA requires disjoint workspace, scratch, state and output"};
        return false;
    }
    if (!workspace.buffer->contents()) {
        err = {"workspace", "resident QSA needs host-visible counts"};
        return false;
    }

    // The CPU publishes every count before submission. Only the ordered GPU
    // stages can share the partials and trace after each column's reduction.
    const DeviceSpan maxima = at(workspace, width * 16), o = at(v.scratch, a.o);
    for (uint32_t i = 0; i < width; ++i) {
        const auto row = columns ? column_view(v, l, i) : v;
        const DeviceSpan count = at(workspace, i * 16);
        memcpy(data(count), counts + i, sizeof(uint32_t));
        const ParallelQsaSpans spans{at(v.scratch, a.q + i * qrow * 2), at(v.scratch, a.qraw + i * qrow * 4), {},
                                     at(row.scratch, l.step.blocks), at(v.scratch, a.trace), at(o, i * qrow * 2),
                                     at(v.scratch, a.sig), at(v.scratch, a.closed), count, counts[i], maxima};
        for (const auto stage : {ParallelQsaStage::kLogits, ParallelQsaStage::kProducts, ParallelQsaStage::kReduce}) {
            if (!encode_parallel_qsa_stage(d, batch, s, row, spans, stage, err)) return false;
        }
    }
    if (!columns) return encode_projection(d, batch, s.hidden, qrow, v.weights.o, o, v.out, err);
    return encode_projection_columns(d, batch, {s.hidden, qrow, v.weights.o, o, v.out, {}}, columns, err);
}

uint64_t parallel_qsa_column_bytes(const ModelShape &s, uint32_t max_entries) { return ParallelPart(s, max_entries).total; }

bool encode_parallel_qsa_columns(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const QsaView &v,
                                 uint32_t columns, const DeviceSpan &workspace, ComputeError &err) {
    Layouts l;
    if (!layouts(s, v, columns, l, err)) return false;
    if (v.wide || !parallel_qsa_position(v.position) || !parallel_qsa_position(v.position + columns - 1) || !supports_parallel_qsa(d, s)) {
        err = {"parallel_qsa", "unsupported position, shape, device or shader"};
        return false;
    }
    const ParallelPart part(s, l.step.max_entries);
    const uint64_t bytes = columns * part.total;
    if (!workspace.buffer || workspace.offset_bytes % 16 || workspace.offset_bytes > workspace.buffer->bytes() ||
        bytes > workspace.buffer->bytes() - workspace.offset_bytes) {
        err = {"workspace", "parallel QSA needs aligned block storage for every position"};
        return false;
    }
    const uint64_t qrow = uint64_t{s.heads} * s.head_dim;
    const BufferSlice region = workspace.buffer->slice(workspace.offset_bytes, bytes);
    const auto overlaps = [&](const DeviceSpan &span, uint64_t n) { return slices_overlap(region, kernel_arg(span, n, false).slice); };
    if (overlaps(v.scratch, l.columns.total_bytes) || overlaps(v.state, l.state.total_bytes) ||
        overlaps(v.out, uint64_t{columns} * s.hidden * 2) || overlaps(v.weights.o, s.hidden * qrow * 2)) {
        err = {"workspace", "parallel QSA workspace overlaps another argument"};
        return false;
    }
    const auto out = kernel_arg(v.out, uint64_t{columns} * s.hidden * 2, true).slice;
    if (slices_overlap(out, v.state.buffer->slice(v.state.offset_bytes, l.state.total_bytes)) ||
        slices_overlap(out, v.scratch.buffer->slice(v.scratch.offset_bytes, l.columns.total_bytes))) {
        err = {"overlap", "QSA output overlaps state or scratch"};
        return false;
    }

    const QsaLayout &a = l.columns;
    QsaView rows[kForwardWidth];
    ParallelQsaSpans spans[kForwardWidth];
    for (uint32_t i = 0; i < columns; ++i) {
        rows[i] = column_view(v, l, i);
        const DeviceSpan own = at(workspace, i * part.total);
        spans[i] = {at(v.scratch, a.q + i * qrow * 2), at(v.scratch, a.qraw + i * qrow * 4),
                    at(rows[i].scratch, l.step.scores), at(rows[i].scratch, l.step.blocks),
                    at(own, part.trace), at(v.scratch, a.o + i * qrow * 2), at(own, part.sig), at(own, part.closed), own};
        if (!qsa_selects(s, rows[i].position)) {
            uint32_t entries;
            if (!qsa_write_blocks(s, rows[i], entries, err)) return false;
            memcpy(data(own), &entries, sizeof entries);
        }
    }
    for (const auto stage : kParallelQsaStages) {
        for (uint32_t i = 0; i < columns; ++i) {
            if (!encode_parallel_qsa_stage(d, batch, s, rows[i], spans[i], stage, err)) return false;
        }
    }
    return encode_projection_columns(d, batch, {s.hidden, static_cast<uint32_t>(qrow), v.weights.o, at(v.scratch, a.o), v.out, {}},
                               columns, err);
}

void fold_qsa_columns(const ModelShape &s, const QsaView &v, uint32_t keep) {
    Layouts l;
    ComputeError err;
    if (!keep || !layouts(s, v, keep, l, err)) return;
    const uint64_t slot = uint64_t{slot_words(s)} * 2;
    const auto *pending = data(v.scratch) + l.columns.total_bytes - column_room(v.wide) * slot;
    auto *ring = data(v.state) + l.state.ring;
    for (uint32_t i = 0; i < keep; ++i) {
        memcpy(ring + (v.position + i) % s.index_ratio * slot, pending + i * slot, slot);
    }
}

}  // namespace stbl::models::qwen4_moe::metal
