#include "models/qwen4_moe/metal/qsa.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "metal/compute/reference.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/kv_selection.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

bool refuse(ComputeError &err, const char *field, const char *why) {
    err.field = field;
    err.message = why;
    return false;
}

// The parameter blocks of kernels_qwen4.metal.
struct NormRopeParams {
    uint32_t dim;
    uint32_t rotary;
    uint32_t x_stride;
    uint32_t out_stride;
    float inv_count;
    float eps;
};

struct IdxMeanParams {
    uint32_t dim;
    uint32_t stride;
};

struct IdxScoreParams {
    uint32_t heads;
    uint32_t dim;
    float scale;
};

struct AttentionParams {
    uint32_t head_dim;
    uint32_t kv_heads;
    uint32_t per_kv;
    uint32_t entries;
    uint32_t last;
    float scale;
};

constexpr uint32_t kGroup = 256;

KernelGrid one_thread_each(uint32_t count) { return {(count + kGroup - 1) / kGroup, kGroup}; }

DeviceSpan at(const DeviceSpan &base, uint64_t offset) { return {base.buffer, base.offset_bytes + offset}; }

struct Cursor {
    uint64_t next = 0;
    uint64_t take(uint64_t bytes) {
        const uint64_t offset = next;
        next += (bytes + 15) & ~uint64_t{15};
        return offset;
    }
};

bool check_context(uint64_t context, ComputeError &err) {
    if (context == 0 || context > (uint64_t{1} << 30)) return refuse(err, "context", "the context must be 1 to 2^30 positions");
    return true;
}

uint64_t ring_slot_words(const ModelShape &s) { return uint64_t{s.index_heads + 1} * s.index_dim; }

// One (1 + w) RMSNorm with rotation over `heads` heads of `dim` values.
bool encode_norm_rope(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, uint32_t heads, uint32_t dim,
                      const DeviceSpan &x, uint32_t x_stride, const DeviceSpan &w, const DeviceSpan &cos_sin,
                      const DeviceSpan &out, const DeviceSpan &inv_rms, ComputeError &err) {
    const KernelBuffer args[5] = {
        kernel_arg(x, (uint64_t{heads - 1} * x_stride + dim) * 2, false),
        kernel_arg(w, uint64_t{dim} * 2, false),
        kernel_arg(cos_sin, uint64_t{s.rotary_dim} * 2, false),
        kernel_arg(out, uint64_t{heads} * dim * 2, true),
        kernel_arg(inv_rms, uint64_t{heads} * 4, true),
    };
    const NormRopeParams params{dim, s.rotary_dim, x_stride, dim, 1.0f / static_cast<float>(dim), s.eps};
    return d.encode_kernel(batch, kQwen4Library, "qw_norm_rope", args, 5, &params, sizeof params, {heads, dim}, err);
}

struct Spans {
    QsaLayout lay;
    QsaStateLayout keep;
};

bool layouts(const ModelShape &s, const QsaView &view, Spans &out, ComputeError &err) {
    if (!qsa_layout(s, view.context, out.lay, err, view.kv_rows != 0) ||
        !qsa_state_layout(s, view.context, out.keep, err, view.kv_rows)) return false;
    if (view.kv_rows && view.kv_position >= view.kv_rows) return refuse(err, "kv", "invalid QSA write row");
    if (view.position >= view.context) return refuse(err, "context", "the position is past the context the layer was laid out for");
    if (!view.scratch.buffer || view.scratch.offset_bytes % 16 != 0) return refuse(err, "scratch", "missing, or not at a multiple of 16 bytes");
    if (!view.state.buffer || view.state.offset_bytes % 16 != 0) return refuse(err, "state", "missing, or not at a multiple of 16 bytes");
    if (view.scratch.offset_bytes > view.scratch.buffer->bytes() ||
        out.lay.total_bytes > view.scratch.buffer->bytes() - view.scratch.offset_bytes) {
        return refuse(err, "scratch", "shorter than the layout");
    }
    return true;
}

}  // namespace

bool check_qsa_shape(const ModelShape &s, ComputeError &err) {
    err = {};
    const auto head = [](uint32_t n) { return n >= 32 && n <= 1024 && n % 32 == 0; };
    if (!head(s.head_dim) || !head(s.index_dim)) return refuse(err, "shape", "QSA head sizes must be multiples of 32 up to 1024");
    if (s.heads == 0 || s.kv_heads == 0 || s.heads % s.kv_heads != 0 || s.heads > 1024) {
        return refuse(err, "shape", "query heads must be a multiple of the key heads");
    }
    if (s.index_heads == 0 || s.index_heads > 64 || s.index_ratio != 4 || s.index_budget == 0 || s.index_budget % 4 != 0) {
        return refuse(err, "shape", "the indexer pools groups of four positions");
    }
    if (s.rotary_dim < 2 || s.rotary_dim % 2 != 0 || s.rotary_dim > s.head_dim || s.rotary_dim > s.index_dim) {
        return refuse(err, "shape", "the rotary size must be even and within both head sizes");
    }
    if (s.hidden == 0 || s.hidden % 32 != 0 || s.hidden > (1u << 20)) return refuse(err, "shape", "hidden must be a multiple of 32");
    if (!(s.eps > 0.0f) || !std::isfinite(s.eps) || !(s.rope_theta > 0.0f)) return refuse(err, "shape", "epsilon or rotary base");
    return true;
}

void qsa_rope_row(const ModelShape &s, uint64_t position, uint16_t *cos_sin) {
    const uint32_t rot = s.rotary_dim, half = rot / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(rot);
        const float inv_freq = 1.0f / static_cast<float>(std::pow(static_cast<double>(s.rope_theta), static_cast<double>(exponent)));
        const float angle = static_cast<float>(position) * inv_freq;
        cos_sin[i] = f32_to_bf16_rne(static_cast<float>(std::cos(static_cast<double>(angle))));
        cos_sin[half + i] = f32_to_bf16_rne(static_cast<float>(std::sin(static_cast<double>(angle))));
    }
}

bool qsa_selects(const ModelShape &s, uint64_t position) { return (position + 1) / 4 > s.index_budget / 4; }

void qsa_select(const ModelShape &s, uint64_t position, const float *scores, std::vector<uint8_t> &selected) {
    const uint64_t groups = (position + 1) / 4, top = s.index_budget / 4;
    if (groups <= top) {
        selected.assign(position + 1, 1);
        return;
    }
    selected.assign(position + 1, 0);
    std::vector<uint32_t> order(groups);
    std::iota(order.begin(), order.end(), 0u);
    // A stable sort keeps the lower group first among equal scores; non-NaN precedes NaN so the
    // comparator stays a strict weak ordering even if a caller passes NaN directly.
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const bool na = std::isnan(scores[a]), nb = std::isnan(scores[b]);
        if (na != nb) return !na;
        return !na && scores[a] > scores[b];
    });
    for (uint64_t i = 0; i < top; ++i) std::fill_n(selected.begin() + uint64_t{order[i]} * 4, 4, uint8_t{1});
    std::fill(selected.begin() + groups * 4, selected.end(), uint8_t{1});
}

bool qsa_state_layout(const ModelShape &s, uint64_t context, QsaStateLayout &out, ComputeError &err, uint64_t kv_rows) {
    out = {};
    if (!check_qsa_shape(s, err) || !check_context(context, err)) return false;
    Cursor c;
    QsaStateLayout lay;
    const uint64_t row = uint64_t{s.kv_heads} * s.head_dim * 2;
    if (!kv_rows) kv_rows = context;
    if (kv_rows > (uint64_t{1} << 30) + 20) return refuse(err, "kv", "invalid QSA cache size");
    lay.keys = c.take(kv_rows * row);
    lay.values = c.take(kv_rows * row);
    lay.ring = c.take(4 * ring_slot_words(s) * 2);
    lay.pooled = c.take((context / 4 + 1) * s.index_dim * 2);
    lay.total_bytes = c.next;
    out = lay;
    return true;
}

bool qsa_layout(const ModelShape &s, uint64_t context, QsaLayout &out, ComputeError &err, bool tiered) {
    out = {};
    if (!check_qsa_shape(s, err) || !check_context(context, err)) return false;
    Cursor c;
    QsaLayout lay;
    const uint64_t q = uint64_t{s.heads} * s.head_dim;
    lay.max_entries = static_cast<uint32_t>((context + kQsaKeyBlock - 1) / kQsaKeyBlock);
    // The parallel selector uses a dense range through block 255. Later
    // queries keep only the selected blocks and a possible empty closing block.
    if (tiered) lay.max_entries = std::min(lay.max_entries, std::max(kParallelQsaBlocks, kv_block_bound(s.index_budget)));
    lay.qraw = c.take(2 * q * 2);
    lay.kraw = c.take(uint64_t{s.kv_heads} * s.head_dim * 2);
    lay.q = c.take(q * 2);
    lay.iq = c.take(uint64_t{s.index_heads} * s.index_dim * 2);
    lay.mean = c.take(uint64_t{s.index_dim} * 2);
    lay.rope_stride = (uint64_t{s.rotary_dim} * 2 + 15) & ~uint64_t{15};
    lay.rope = c.take(2 * lay.rope_stride);
    lay.inv_rms = c.take(uint64_t{s.heads + s.kv_heads + s.index_heads + 1} * 4);
    lay.scores = c.take((context / 4 + 1) * 4);
    lay.blocks = c.take(uint64_t{lay.max_entries} * kQsaBlockWords * 4);
    lay.o = c.take(q * 2);
    lay.trace = c.take(uint64_t{s.heads} * lay.max_entries * kQsaTraceValues * 4);
    lay.sig = c.take(q * 4);
    lay.closed = c.take((q + s.heads) * 4);
    lay.total_bytes = c.next;
    out = lay;
    return true;
}

bool encode_qsa_front(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const QsaView &view, ComputeError &err,
                      QsaFront mode) {
    Spans sp;
    if (!layouts(s, view, sp, err)) return false;
    const QsaLayout &lay = sp.lay;
    const QsaStateLayout &keep = sp.keep;
    const QsaWeights &w = view.weights;
    const uint32_t hd = s.head_dim, id = s.index_dim, qrow = s.heads * hd, kvrow = s.kv_heads * hd;
    const uint64_t pos = view.position, slot_words = ring_slot_words(s);
    const bool pools = (pos + 1) % 4 == 0;

    // The rotary rows of this position and of the first position of its group.
    auto *scratch = static_cast<uint8_t *>(view.scratch.buffer->contents()) + view.scratch.offset_bytes;
    std::vector<uint16_t> row(s.rotary_dim);
    qsa_rope_row(s, pos, row.data());
    memcpy(scratch + lay.rope, row.data(), row.size() * 2);
    qsa_rope_row(s, pos - pos % 4, row.data());
    memcpy(scratch + lay.rope + lay.rope_stride, row.data(), row.size() * 2);

    const DeviceSpan qraw = at(view.scratch, lay.qraw), kraw = at(view.scratch, lay.kraw);
    const DeviceSpan rope = at(view.scratch, lay.rope), inv_rms = at(view.scratch, lay.inv_rms);
    const DeviceSpan slot = at(view.state, keep.ring + (pos % 4) * slot_words * 2);
    const DeviceSpan key_row = at(view.state, keep.keys + view.write_row() * kvrow * 2);
    const DeviceSpan value_row = at(view.state, keep.values + view.write_row() * kvrow * 2);

    const bool query = mode != QsaFront::kCacheOnly, index = mode != QsaFront::kExtendAnchor;
    if ((query && !encode_projection(d, batch, 2 * qrow, s.hidden, w.q, view.x, qraw, err)) ||
        !encode_projection(d, batch, kvrow, s.hidden, w.k, view.x, kraw, err) ||
        !encode_projection(d, batch, kvrow, s.hidden, w.v, view.x, value_row, err) ||
        (index && !encode_projection(d, batch, static_cast<uint32_t>(slot_words), s.hidden, w.index_qk, view.x, slot, err))) {
        return false;
    }
    if ((query && !encode_norm_rope(d, batch, s, s.heads, hd, qraw, 2 * hd, w.q_norm, rope, at(view.scratch, lay.q), inv_rms, err)) ||
        !encode_norm_rope(d, batch, s, s.kv_heads, hd, kraw, hd, w.k_norm, rope, key_row, at(inv_rms, uint64_t{s.heads} * 4), err)) {
        return false;
    }
    if (!index) return true;
    if (query && !encode_norm_rope(d, batch, s, s.index_heads, id, slot, id, w.index_q_norm, rope, at(view.scratch, lay.iq),
                                   at(inv_rms, uint64_t{s.heads + s.kv_heads} * 4), err)) return false;
    if (pools) {
        const uint64_t group = pos / 4;
        const DeviceSpan mean = at(view.scratch, lay.mean);
        // The raw key follows the index queries in every slot; the slots hold the group in order.
        const KernelBuffer mean_args[2] = {
            kernel_arg(at(view.state, keep.ring + uint64_t{s.index_heads} * id * 2), (3 * slot_words + id) * 2, false),
            kernel_arg(mean, uint64_t{id} * 2, true),
        };
        const IdxMeanParams mean_params{id, static_cast<uint32_t>(slot_words)};
        if (!d.encode_kernel(batch, kQwen4Library, "qw_idx_mean", mean_args, 2, &mean_params, sizeof mean_params,
                             one_thread_each(id), err) ||
            !encode_norm_rope(d, batch, s, 1, id, mean, id, w.index_k_norm, at(rope, lay.rope_stride),
                              at(view.state, keep.pooled + group * id * 2),
                              at(inv_rms, uint64_t{s.heads + s.kv_heads + s.index_heads} * 4), err)) {
            return false;
        }
    }
    if (query && qsa_selects(s, pos)) {
        if (supports_compact_qsa(d, s))
            return encode_compact_scores(d, batch, s, pos, 1, at(view.scratch, lay.iq), at(view.state, keep.pooled),
                                         at(view.scratch, lay.scores), 0, err);
        const uint32_t groups = static_cast<uint32_t>((pos + 1) / 4);
        const KernelBuffer score_args[3] = {
            kernel_arg(at(view.scratch, lay.iq), uint64_t{s.index_heads} * id * 2, false),
            kernel_arg(at(view.state, keep.pooled), uint64_t{groups} * id * 2, false),
            kernel_arg(at(view.scratch, lay.scores), uint64_t{groups} * 4, true),
        };
        const IdxScoreParams score_params{s.index_heads, id, 1.0f / std::sqrt(static_cast<float>(id))};
        if (!d.encode_kernel(batch, kQwen4Library, "qw_idx_scores", score_args, 3, &score_params, sizeof score_params,
                             {groups, 32}, err)) {
            return false;
        }
    }
    return true;
}

bool qsa_write_blocks(const ModelShape &s, const QsaView &view, uint32_t &entries, ComputeError &err) {
    entries = 0;
    Spans sp;
    if (!layouts(s, view, sp, err)) return false;
    auto *scratch = static_cast<uint8_t *>(view.scratch.buffer->contents()) + view.scratch.offset_bytes;
    const uint64_t pos = view.position;
    if (view.kv_rows && qsa_selects(s, pos)) {
        uint32_t bad = 0;
        entries = kv_select_blocks(scratch + sp.lay.scores, static_cast<uint32_t>(pos + 1), s.index_budget,
                                   scratch + sp.lay.blocks, sp.lay.max_entries, bad);
        if (entries) return true;
        const auto why = "indexer score " + std::to_string(bad) + " is not finite";
        return refuse(err, "scores", why.c_str());
    }
    std::vector<float> scores;
    if (qsa_selects(s, pos)) {
        scores.resize((pos + 1) / 4);
        memcpy(scores.data(), scratch + sp.lay.scores, scores.size() * 4);
        for (size_t g = 0; g < scores.size(); ++g) {
            if (!std::isfinite(scores[g])) {
                const std::string why = "indexer score " + std::to_string(g) + " is not finite";
                return refuse(err, "scores", why.c_str());
            }
        }
    }
    const uint32_t last = static_cast<uint32_t>(pos / kQsaKeyBlock);
    if (!view.kv_rows && s.index_budget == 2048 && pos >= uint64_t{kParallelQsaBlocks} * kQsaKeyBlock) {
        // Finite scores and the lower group ID define the same total order as
        // the stable sort. Only membership matters before emitting masks in order.
        const uint32_t top = s.index_budget / 4;
        std::vector<uint32_t> order(scores.size());
        std::iota(order.begin(), order.end(), 0u);
        std::nth_element(order.begin(), order.begin() + top, order.end(), [&](uint32_t a, uint32_t b) {
            return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
        });
        std::vector<uint32_t> masks((last + 1) * 4);
        const auto mark = [&](uint32_t group, uint32_t bits) { masks[group / 8] |= bits << (4 * (group % 8)); };
        for (uint32_t i = 0; i < top; ++i) mark(order[i], 15u);
        const uint32_t tail = (pos + 1) % 4;
        if (tail) mark(static_cast<uint32_t>(scores.size()), (1u << tail) - 1);
        for (uint32_t b = 0; b <= last; ++b) {
            const auto *mask = masks.data() + 4 * b;
            if (!(mask[0] | mask[1] | mask[2] | mask[3]) && b != last) continue;
            const uint32_t entry[kQsaBlockWords] = {b, mask[0], mask[1], mask[2], mask[3]};
            memcpy(scratch + sp.lay.blocks + entries * sizeof entry, entry, sizeof entry);
            ++entries;
        }
        return true;
    }
    std::vector<uint8_t> selected;
    qsa_select(s, pos, scores.data(), selected);
    std::vector<uint32_t> list;
    for (uint32_t block = 0; block <= last; ++block) {
        uint32_t mask[4] = {};
        for (uint32_t c = 0; c < kQsaKeyBlock; ++c) {
            const uint64_t p = uint64_t{block} * kQsaKeyBlock + c;
            if (p <= pos && selected[p]) mask[c >> 5] |= 1u << (c & 31);
        }
        // The block of this position always gets an entry: it carries the normalization.
        if ((mask[0] | mask[1] | mask[2] | mask[3]) == 0 && block != last) continue;
        list.push_back(block);
        list.insert(list.end(), mask, mask + 4);
    }
    entries = static_cast<uint32_t>(list.size() / kQsaBlockWords);
    memcpy(scratch + sp.lay.blocks, list.data(), list.size() * 4);
    return true;
}

bool encode_qsa_attention(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const QsaView &view, uint32_t entries,
                          ComputeError &err) {
    Spans sp;
    if (!layouts(s, view, sp, err)) return false;
    const QsaLayout &lay = sp.lay;
    if (entries == 0 || entries > lay.max_entries) return refuse(err, "blocks", "the block list is empty or longer than the context allows");
    const uint32_t hd = s.head_dim, qrow = s.heads * hd, kvrow = s.kv_heads * hd;
    const uint64_t cached = (view.position + 1) * kvrow * 2;
    if (view.kv_rows && view.kv_position != view.position) return refuse(err, "kv", "QSA needs gathered rows");
    const DeviceSpan o = at(view.scratch, lay.o);
    const KernelBuffer args[9] = {
        kernel_arg(at(view.scratch, lay.q), uint64_t{qrow} * 2, false),
        kernel_arg(at(view.scratch, lay.qraw), uint64_t{2} * qrow * 2, false),
        kernel_arg(at(view.state, sp.keep.keys), cached, false),
        kernel_arg(at(view.state, sp.keep.values), cached, false),
        kernel_arg(at(view.scratch, lay.blocks), uint64_t{entries} * kQsaBlockWords * 4, false),
        kernel_arg(o, uint64_t{qrow} * 2, true),
        kernel_arg(at(view.scratch, lay.trace), uint64_t{s.heads} * entries * kQsaTraceValues * 4, true),
        kernel_arg(at(view.scratch, lay.sig), uint64_t{qrow} * 4, true),
        kernel_arg(at(view.scratch, lay.closed), (uint64_t{qrow} + s.heads) * 4, true),
    };
    const AttentionParams params{hd, s.kv_heads, s.heads / s.kv_heads, entries, static_cast<uint32_t>(view.position / kQsaKeyBlock),
                                 1.0f / std::sqrt(static_cast<float>(hd))};
    const uint32_t threads = hd > kQsaKeyBlock ? hd : kQsaKeyBlock;
    if (!d.encode_kernel(batch, kQwen4Library, "qw_qsa_attention", args, 9, &params, sizeof params, {s.heads, threads}, err)) {
        return false;
    }
    return encode_projection(d, batch, s.hidden, qrow, view.weights.o, o, view.out, err);
}

bool supports_parallel_qsa(const Dispatcher &d, const ModelShape &s) {
    constexpr char measured[] = "dca41ebc202d9a38b0e18d7a2ff34f2e382feaa871aa53cd7554a1b525b0725f";
    const auto &caps = d.device_caps();
    const auto &settings = d.compiler_settings();
    return s.hidden == 2048 && s.heads == 16 && s.kv_heads == 2 && s.head_dim == 256 && s.rotary_dim == 64 &&
           s.index_budget == 2048 && s.index_ratio == 4 && s.index_heads == 4 && s.index_dim == 128 &&
           caps.name == "Apple M5 Pro" && caps.has_unified_memory && caps.thread_execution_width == 32 &&
           caps.max_total_threads_per_threadgroup >= 256 &&
           settings.language_version == "MTLLanguageVersion3_2" && settings.math_mode == "MTLMathModeSafe" &&
           settings.math_floating_point_functions == "MTLMathFloatingPointFunctionsPrecise" &&
           !settings.fast_math_enabled && d.library_sha256(kQwen4Library) == measured;
}

bool supports_compact_qsa(const Dispatcher &d, const ModelShape &s) {
    const auto &caps = d.device_caps();
    ComputeError ignored;
    return check_qsa_shape(s, ignored) && s.index_budget / 4 + 3 <= kCompactGroups && caps.has_unified_memory &&
           caps.thread_execution_width == 32 && caps.max_total_threads_per_threadgroup >= 256 &&
           !d.library_sha256(kCompactLibrary).empty();
}

bool encode_compact_scores(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, uint64_t first, uint32_t columns,
                           const DeviceSpan &iq, const DeviceSpan &pooled, const DeviceSpan &scores, uint64_t stride, ComputeError &err) {
    const uint64_t groups = (first + columns) / 4, id = s.index_dim;
    const KernelBuffer args[3] = {
        kernel_arg(iq, uint64_t{columns} * s.index_heads * id * 2, false),
        kernel_arg(pooled, groups * id * 2, false),
        kernel_arg(scores, (columns - 1) * stride + groups * 4, true),
    };
    const struct {
        uint32_t columns, heads, dim, first, keep, stride;
        float scale;
    } params{columns, s.index_heads, s.index_dim, static_cast<uint32_t>(first), s.index_budget / 4, static_cast<uint32_t>(stride / 4),
             1.0f / std::sqrt(static_cast<float>(id))};
    return d.encode_kernel(batch, kCompactLibrary, "qw_compact_scores", args, 3, &params, sizeof params,
                           one_thread_each(static_cast<uint32_t>(groups)), err);
}

uint64_t parallel_qsa_bytes(uint32_t max_entries) {
    // Aligned count, one maximum and one row of partials per head and block.
    return 16 + uint64_t{16} * std::min(max_entries, kParallelQsaBlocks) * (1 + 8 + 256) * 4;
}

bool encode_parallel_qsa(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const QsaView &view,
                         const DeviceSpan &workspace, ComputeError &err) {
    Spans sp;
    if (!layouts(s, view, sp, err)) return false;
    if (!parallel_qsa_position(view.position) || !supports_parallel_qsa(d, s)) {
        return refuse(err, "parallel_qsa", "unsupported position, shape, device or shader");
    }
    const QsaLayout &lay = sp.lay;
    const uint32_t cap = static_cast<uint32_t>(view.position / kQsaKeyBlock + 1);
    if (view.state.offset_bytes > view.state.buffer->bytes() ||
        sp.keep.total_bytes > view.state.buffer->bytes() - view.state.offset_bytes) {
        return refuse(err, "state", "shorter than the QSA state layout");
    }
    const uint64_t bytes = parallel_qsa_bytes(cap);
    if (!workspace.buffer || workspace.offset_bytes % 16 || workspace.offset_bytes > workspace.buffer->bytes() ||
        bytes > workspace.buffer->bytes() - workspace.offset_bytes) {
        return refuse(err, "workspace", "parallel QSA needs aligned block storage");
    }
    const BufferSlice region = workspace.buffer->slice(workspace.offset_bytes, bytes);
    const auto overlaps = [&](const DeviceSpan &v, uint64_t n) {
        return slices_overlap(region, kernel_arg(v, n, false).slice);
    };
    if (overlaps(view.scratch, lay.total_bytes) || overlaps(view.state, sp.keep.total_bytes) ||
        overlaps(view.out, uint64_t{s.hidden} * 2) || overlaps(view.weights.o, uint64_t{s.hidden} * s.heads * s.head_dim * 2)) {
        return refuse(err, "workspace", "parallel QSA workspace overlaps another argument");
    }
    if (!qsa_selects(s, view.position)) {
        uint32_t entries;
        if (!qsa_write_blocks(s, view, entries, err)) return false;
        memcpy(static_cast<uint8_t *>(workspace.buffer->contents()) + workspace.offset_bytes, &entries, sizeof entries);
    }
    const auto scratch = [&](uint64_t offset) { return at(view.scratch, offset); };
    const ParallelQsaSpans spans{scratch(lay.q),     scratch(lay.qraw), scratch(lay.scores), scratch(lay.blocks), scratch(lay.trace),
                                 scratch(lay.o),     scratch(lay.sig),  scratch(lay.closed), workspace};
    for (const auto stage : kParallelQsaStages) {
        if (!encode_parallel_qsa_stage(d, batch, s, view, spans, stage, err)) return false;
    }
    return encode_projection(d, batch, s.hidden, s.heads * s.head_dim, view.weights.o, spans.o, view.out, err);
}

bool encode_parallel_qsa_stage(const Dispatcher &d, CommandBatch &batch, const ModelShape &s, const QsaView &view,
                               const ParallelQsaSpans &v, ParallelQsaStage stage, ComputeError &err) {
    QsaStateLayout keep;
    if (!qsa_state_layout(s, view.context, keep, err, view.kv_rows)) return false;
    if (view.kv_rows && (view.kv_position != view.position || view.position >= view.kv_rows))
        return refuse(err, "kv", "parallel QSA needs resident rows");
    const uint32_t last = static_cast<uint32_t>(view.position / kQsaKeyBlock);
    // Gaps in the selected list shrink the grid, never the absolute closing block.
    const uint32_t cap = v.host_entries ? v.host_entries : last + 1;
    const DeviceSpan maxima = v.host_entries ? v.host_maxima : at(v.workspace, 16);
    const uint32_t hd = s.head_dim, qrow = s.heads * hd, pairs = s.heads * cap;
    const uint64_t cached = (view.position + 1) * s.kv_heads * hd * 2;
    const DeviceSpan terms = at(maxima, uint64_t{pairs} * 4);
    const uint64_t masks = uint64_t{cap} * kQsaBlockWords * 4, traces = uint64_t{pairs} * kQsaTraceValues * 4;
    const uint64_t products = uint64_t{pairs} * (hd + 8) * 4;
    const AttentionParams params{hd, s.kv_heads, s.heads / s.kv_heads, cap, last, 1.0f / std::sqrt(static_cast<float>(hd))};
    switch (stage) {
    case ParallelQsaStage::kSelect: {
        if (v.host_entries) return refuse(err, "parallel_qsa", "host-selected blocks cannot use the GPU selector");
        if (!qsa_selects(s, view.position)) return true;
        const KernelBuffer args[] = {
            kernel_arg(v.scores, (view.position + 1) / 4 * 4, false),
            kernel_arg(v.blocks, masks, true), kernel_arg(v.workspace, 4, true),
        };
        const uint32_t shape[] = {static_cast<uint32_t>(view.position + 1), s.index_budget / s.index_ratio};
        return d.encode_kernel(batch, kQwen4Library, "qw_select_blocks", args, 3, shape, sizeof shape, {1, 256}, err);
    }
    case ParallelQsaStage::kLogits: {
        const KernelBuffer args[] = {
            kernel_arg(v.q, uint64_t{qrow} * 2, false), kernel_arg(at(view.state, keep.keys), cached, false),
            kernel_arg(v.blocks, masks, false), kernel_arg(v.trace, traces, true), kernel_arg(maxima, uint64_t{pairs} * 4, true),
            kernel_arg(v.workspace, 4, false),
        };
        return d.encode_kernel(batch, kQwen4Library, "qw_block_logits", args, 6, &params, sizeof params, {pairs, kQsaKeyBlock}, err);
    }
    case ParallelQsaStage::kProducts: {
        const KernelBuffer args[] = {
            kernel_arg(at(view.state, keep.values), cached, false), kernel_arg(v.blocks, masks, false),
            kernel_arg(maxima, uint64_t{pairs} * 4, false), kernel_arg(v.trace, traces, true), kernel_arg(terms, products, true),
            kernel_arg(v.workspace, 4, false),
        };
        return d.encode_kernel(batch, kQwen4Library, "qw_block_products", args, 6, &params, sizeof params, {pairs, hd}, err);
    }
    case ParallelQsaStage::kReduce: {
        const KernelBuffer args[] = {
            kernel_arg(v.qraw, uint64_t{qrow} * 4, false), kernel_arg(v.blocks, masks, false),
            kernel_arg(v.trace, traces, false), kernel_arg(terms, products, false), kernel_arg(v.o, uint64_t{qrow} * 2, true),
            kernel_arg(v.sig, uint64_t{qrow} * 4, true), kernel_arg(v.closed, (uint64_t{qrow} + s.heads) * 4, true),
            kernel_arg(v.workspace, 4, false),
        };
        return d.encode_kernel(batch, kQwen4Library, "qw_block_reduce", args, 8, &params, sizeof params, {s.heads, hd}, err);
    }
    }
    return refuse(err, "stage", "unknown parallel QSA stage");
}

}  // namespace stbl::models::qwen4_moe::metal
