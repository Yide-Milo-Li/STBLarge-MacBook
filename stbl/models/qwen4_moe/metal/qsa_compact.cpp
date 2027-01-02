#include "models/qwen4_moe/metal/qsa_compact.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/kv_attention.h"
#include "models/qwen4_moe/metal/qsa_columns.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

constexpr uint32_t kBlockGroups = kQsaKeyBlock / 4;

DeviceSpan at(DeviceSpan base, uint64_t offset) { return {base.buffer, base.offset_bytes + offset}; }

uint8_t *data(DeviceSpan span) { return static_cast<uint8_t *>(span.buffer->contents()) + span.offset_bytes; }

// Threads in a row, in threadgroups of `group`. The kernels return for a thread past the last.
KernelGrid one_thread_each(uint64_t count, uint32_t group) { return {static_cast<uint32_t>((count + group - 1) / group), group}; }

// The parameter blocks of kernels_qwen4_compact.metal.
struct CompactParams {
    uint32_t columns, heads, kv_heads, head_dim, stride, longest, first;
    float scale;
};

struct CompactSelectParams {
    uint32_t first, keep, scores, stride;
};

struct Areas {
    QsaLayout step, scratch;  // one position's, and that of this view
    QsaStateLayout state;
    CompactQsaLayout work;
};

bool areas(const ModelShape &s, const QsaView &v, uint32_t columns, const DeviceSpan &workspace, Areas &a, ComputeError &err) {
    const uint32_t width = columns ? columns : 1;
    const bool tiered = v.kv_rows != 0;
    if (!qsa_layout(s, v.context, a.step, err, tiered) || !qsa_state_layout(s, v.context, a.state, err, v.kv_rows)) return false;
    a.scratch = a.step;
    if (columns && !qsa_columns_layout(s, v.context, a.scratch, err, tiered, v.wide)) return false;
    if (width > column_room(v.wide) || v.position >= v.context || width > v.context - v.position) {
        err = {"columns", "compact QSA needs 1 to 8 positions within the context, or 1 to 16 with a wide scratch"};
        return false;
    }
    if (tiered && (v.kv_position != v.position || v.position + width > v.kv_rows)) {
        err = {"kv", "compact QSA needs resident rows"};
        return false;
    }
    a.work = compact_qsa_layout(s, width);
    return validate_buffer_slice(kernel_arg(workspace, a.work.total_bytes, true).slice, a.work.total_bytes, 16, "workspace", err) &&
           validate_buffer_slice(kernel_arg(v.scratch, a.scratch.total_bytes, true).slice, a.scratch.total_bytes, 16, "scratch", err) &&
           validate_buffer_slice(kernel_arg(v.state, a.state.total_bytes, false).slice, a.state.total_bytes, 16, "state", err);
}

// The groups of a block list, which both keep ascending. Zero for a list this path cannot hold.
uint32_t groups_of_blocks(const uint32_t *blocks, uint32_t entries, uint32_t *list) {
    uint32_t n = 0;
    for (uint32_t e = 0; e < entries; ++e, blocks += kQsaBlockWords) {
        for (uint32_t g = 0; g < kBlockGroups; ++g) {
            const uint32_t mask = blocks[1 + g / 8] >> (4 * (g % 8)) & 15u;
            if (!mask) continue;
            if (n == kCompactGroups) return 0;
            list[n++] = (blocks[0] * kBlockGroups + g) << 4 | mask;
        }
    }
    return n;
}

}  // namespace

CompactQsaLayout compact_qsa_layout(const ModelShape &s, uint32_t columns) {
    CompactQsaLayout l;
    uint64_t next = 0;
    const auto take = [&](uint64_t bytes) {
        const uint64_t offset = next;
        next += (bytes + 15) & ~uint64_t{15};
        return offset;
    };
    const uint64_t heads = uint64_t{columns} * s.heads;
    l.counts = take(std::max(columns, kForwardWidth) * 4);
    l.lists = take(uint64_t{columns} * kCompactGroups * 4);
    l.logits = take(heads * kCompactGroups * 16);
    l.probs = take(heads * kCompactGroups * 8);
    l.rescale = take(heads * kCompactGroups * 4);
    l.sums = take(heads * 4);
    l.closed = take(heads * s.head_dim * 4);
    l.total_bytes = next;
    return l;
}

bool encode_compact_qsa(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const QsaView &v, uint32_t columns,
                        const uint32_t *counts, const DeviceSpan &workspace, ComputeError &err) {
    if (!supports_compact_qsa(d, s)) {
        err = {"compact_qsa", "unsupported shape or device, or its library is not loaded"};
        return false;
    }
    Areas a;
    if (!areas(s, v, columns, workspace, a, err)) return false;
    const uint32_t width = columns ? columns : 1, hd = s.head_dim, qrow = s.heads * hd, top = s.index_budget / 4;
    const BufferSlice region = kernel_arg(workspace, a.work.total_bytes, true).slice;
    const BufferSlice out = kernel_arg(v.out, uint64_t{width} * s.hidden * 2, true).slice;
    const BufferSlice scratch = kernel_arg(v.scratch, a.scratch.total_bytes, true).slice;
    const BufferSlice state = kernel_arg(v.state, a.state.total_bytes, false).slice;
    if (slices_overlap(region, scratch) || slices_overlap(region, state) || slices_overlap(region, out) ||
        slices_overlap(region, kernel_arg(v.weights.o, uint64_t{s.hidden} * qrow * 2, false).slice) ||
        slices_overlap(out, scratch) || slices_overlap(out, state)) {
        err = {"overlap", "compact QSA needs a separate workspace, scratch, state and output"};
        return false;
    }

    // A column that attends to every group needs no scores, so the host writes its list as well.
    auto *n = reinterpret_cast<uint32_t *>(data(at(workspace, a.work.counts)));
    auto *lists = reinterpret_cast<uint32_t *>(data(at(workspace, a.work.lists)));
    const uint64_t selection = a.step.o - a.step.scores;
    uint32_t longest = 0, selecting = 0;
    for (uint32_t i = 0; i < width; ++i) {
        const uint64_t positions = v.position + i + 1;
        uint32_t *list = lists + i * kCompactGroups;
        if (counts) {
            const auto *blocks = reinterpret_cast<const uint32_t *>(data(at(v.scratch, qsa_blocks_offset(a.step, columns != 0, i, v.wide))));
            const bool fits = counts[i] && counts[i] <= a.step.max_entries;
            n[i] = fits ? groups_of_blocks(blocks, counts[i], list) : 0;
            if (!n[i] || list[n[i] - 1] >> 4 > (positions - 1) / 4) {
                err = {"entries", "invalid QSA block list"};
                return false;
            }
            longest = std::max(longest, n[i]);
        } else if (qsa_selects(s, positions - 1)) {
            n[i] = 0;
            ++selecting;
            longest = std::max(longest, top + (positions % 4 != 0));
        } else {
            n[i] = static_cast<uint32_t>((positions + 3) / 4);
            for (uint32_t g = 0; g < n[i]; ++g) list[g] = g << 4 | 15u;
            if (positions % 4) list[n[i] - 1] = (n[i] - 1) << 4 | ((1u << positions % 4) - 1);
            longest = std::max(longest, n[i]);
        }
    }

    const auto work = [&](uint64_t offset, uint64_t bytes, bool write) { return kernel_arg(at(workspace, offset), bytes, write); };
    const auto field = [&](uint64_t offset, uint64_t bytes, bool write) { return kernel_arg(at(v.scratch, offset), bytes, write); };
    const auto &w = a.work;
    const uint64_t heads = uint64_t{width} * s.heads, entries = heads * kCompactGroups;
    const uint64_t cached = (v.position + width) * s.kv_heads * hd * 2;
    const KernelBuffer n_in = work(w.counts, w.lists - w.counts, false), lists_in = work(w.lists, w.logits - w.lists, false);
    const auto encode = [&](const char *name, const KernelBuffer *args, size_t count, const void *params, size_t bytes, KernelGrid grid) {
        return d.encode_kernel(batch, kCompactLibrary, name, args, count, params, bytes, grid, err);
    };
    if (selecting) {
        const uint64_t last = (v.position + width) / 4 * 4;
        const KernelBuffer args[] = {field(a.scratch.scores, (width - 1) * selection + last, false),
                                     work(w.counts, w.lists - w.counts, true), work(w.lists, w.logits - w.lists, true)};
        const CompactSelectParams params{static_cast<uint32_t>(v.position), top, static_cast<uint32_t>(selection / 4), kCompactGroups};
        if (!encode("qw_compact_select", args, 3, &params, sizeof params, {width, 256})) return false;
    }
    const CompactParams params{width, s.heads, s.kv_heads, hd, kCompactGroups, longest, static_cast<uint32_t>(v.position),
                               1.0f / std::sqrt(static_cast<float>(hd))};
    const KernelBuffer logits[] = {field(a.scratch.q, heads * hd * 2, false), kernel_arg(at(v.state, a.state.keys), cached, false),
                                   n_in, lists_in, work(w.logits, entries * 16, true)};
    const KernelBuffer weights[] = {work(w.logits, entries * 16, false), n_in, lists_in, work(w.probs, entries * 8, true),
                                    work(w.rescale, entries * 4, true), work(w.sums, heads * 4, true)};
    const KernelBuffer values[] = {field(a.scratch.qraw, heads * hd * 4, false), kernel_arg(at(v.state, a.state.values), cached, false),
                                   n_in, lists_in, work(w.probs, entries * 8, false), work(w.rescale, entries * 4, false),
                                   work(w.sums, heads * 4, false), field(a.scratch.o, heads * hd * 2, true),
                                   work(w.closed, heads * hd * 4, true)};
    if (!encode("qw_compact_logits", logits, 5, &params, sizeof params, one_thread_each(heads * longest * 4, 256)) ||
        !encode("qw_compact_weights", weights, 6, &params, sizeof params, {static_cast<uint32_t>(heads), 256}) ||
        !encode("qw_compact_values", values, 9, &params, sizeof params, one_thread_each(heads * hd / 4, 32))) return false;
    const DeviceSpan o = at(v.scratch, a.scratch.o);
    if (!columns) return encode_projection(d, batch, s.hidden, qrow, v.weights.o, o, v.out, err);
    return encode_projection_columns(d, batch, {s.hidden, qrow, v.weights.o, o, v.out, {}}, columns, err);
}

bool read_compact_blocks(const ModelShape &s, const QsaView &v, uint32_t columns, const DeviceSpan &workspace, uint32_t *counts,
                         ComputeError &err) {
    Areas a;
    if (!areas(s, v, columns, workspace, a, err)) return false;
    const auto *n = reinterpret_cast<const uint32_t *>(data(at(workspace, a.work.counts)));
    const auto *lists = reinterpret_cast<const uint32_t *>(data(at(workspace, a.work.lists)));
    for (uint32_t i = 0; i < (columns ? columns : 1); ++i) {
        const uint32_t *list = lists + i * kCompactGroups;
        const uint32_t last = static_cast<uint32_t>((v.position + i) / kQsaKeyBlock);
        counts[i] = 0;
        if (!n[i] || n[i] > kCompactGroups) {
            err = {"scores", n[i] ? "invalid device group count" : "indexer score is not finite"};
            return false;
        }
        auto *blocks = reinterpret_cast<uint32_t *>(data(at(v.scratch, qsa_blocks_offset(a.step, columns != 0, i, v.wide))));
        uint32_t *entry = nullptr;
        const auto open = [&](uint32_t block) {
            entry = blocks + counts[i]++ * kQsaBlockWords;
            entry[0] = block;
            std::fill_n(entry + 1, kQsaBlockWords - 1, 0u);
        };
        for (uint32_t j = 0; j < n[i]; ++j) {
            const uint32_t group = list[j] >> 4, block = group / kBlockGroups;
            if (block > last || (entry && block < entry[0]) || ((!entry || block != entry[0]) && counts[i] == a.step.max_entries)) {
                err = {"scores", "invalid device group list"};
                return false;
            }
            if (!entry || block != entry[0]) open(block);
            entry[1 + group % kBlockGroups / 8] |= (list[j] & 15u) << (4 * (group % 8));
        }
        // The block of the position always has an entry, if need be an empty one.
        if (entry[0] != last) open(last);
    }
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
