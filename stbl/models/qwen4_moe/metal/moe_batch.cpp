#include "models/qwen4_moe/metal/moe_batch.h"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include "metal/compute/validate.h"

namespace stbl::models::qwen4_moe::metal {
namespace {
using namespace stbl::metal::compute;
constexpr auto shape = kQwen4MoeSublayerShape;
constexpr auto model = shape.routed;
constexpr uint32_t tile = 32;
constexpr uint64_t hidden = model.hidden * 2u;
constexpr uint64_t mid = model.inter * 2u;
constexpr uint64_t shared_mid = shape.shared_inter * 2u;
constexpr uint64_t gate = kSharedGateRows * 2u;
constexpr uint64_t logits = model.num_experts * 2u;

struct Tile {
    uint32_t start, width, slot, input_start;
};

bool fail(ComputeError &err, const char *message) {
    err = {"moe_batch", message};
    return false;
}

BufferSlice rows(const BufferSlice &slab, uint32_t first, uint32_t count, uint64_t stride) {
    return {slab.buffer_id, slab.buffer_bytes, slab.offset_bytes + first * stride, count * stride};
}

bool swiglu(const Dispatcher &disp, CommandBatch &batch, const DeviceBuffer &buf, uint32_t n,
            int32_t inter, BufferSlice gu, BufferSlice out, ComputeError &err) {
    SwiGluView v{};
    v.inter = inter;
    v.count = n;
    v.gate_up_bf16 = gu;
    v.mid_bf16 = out;
    v.output_flags = kOutputBf16;
    return disp.encode_swiglu(batch, v, {&buf, &buf, nullptr, nullptr}, err);
}

// Pack the last partial tile to the next available width. At most 15 dummy
// columns per expert, even for highly skewed routing. Dummy rows are discarded.
uint32_t width_for(uint32_t remaining) {
    uint32_t w = 2;
    while (w < remaining && w < tile) w *= 2;
    return w;
}

bool project(const Dispatcher &disp, CommandBatch &batch, const std::vector<Tile> &tiles,
             const ReadyExpertSlot *experts, const ReadyProjection *shared, bool down,
             int32_t nrows, int32_t k, const DeviceBuffer &src, BufferSlice input,
             const DeviceBuffer &dst, BufferSlice output, ComputeError &err) {
    for (size_t start = 0; start < tiles.size();) {
        const uint32_t width = tiles[start].width;
        ProjectionView views[8]{};
        ProjectionBuffers buffers[8]{};
        uint32_t count = 0;
        while (count < 8 && start < tiles.size() && tiles[start].width == width) {
            const Tile t = tiles[start++];
            const auto &a = shared ? *shared : (down ? experts[t.slot].down : experts[t.slot].gate_up);
            auto &v = views[count];
            v.rows = nrows;
            v.k = k;
            v.layout = a.layout;
            v.weights = a.weights_slice;
            v.exceptions = a.exceptions_slice;
            v.exception_mode = a.exception_mode;
            v.exception_base = a.exception_base;
            v.exception_length = a.exception_length;
            v.input = rows(input, down ? t.start : t.input_start, width, uint64_t(k) * 2u);
            v.output_bf16 = rows(output, t.start, width, uint64_t(nrows) * 2u);
            buffers[count++] = {a.weights, a.exceptions, &src, &dst, nullptr};
        }
        GemvBatchMcView v{width, count, nrows, k, kOutputBf16, views[0].layout, views[0].exceptions, views};
        if (!disp.encode_gemv_batch_mc(batch, v, buffers, err)) return false;
    }
    return true;
}

// Each iteration owns disjoint output rows. Wait for all work before encoding
// a GPU reader or returning an error to the caller.
template <class Work>
void apply_parts(size_t parts, Work work) {
#ifdef __APPLE__
    if (parts == 1) return work(0);
    dispatch_apply_f(parts, DISPATCH_APPLY_AUTO, &work, [](void *context, size_t part) {
        (*static_cast<Work *>(context))(part);
    });
#else
    for (size_t i = 0; i < parts; ++i) work(i);
#endif
}

// Every row owns its selection, so parallel work cannot change the reduction
// order within a row or the order in which the caller groups the selected IDs.
bool select_batch(const uint8_t *scores, uint32_t n, RouteResultDevice *map, ComputeError &err) {
    constexpr uint32_t chunk = 64;
    const uint32_t chunks = (n + chunk - 1) / chunk;
    std::vector<ComputeError> errors(chunks);
    auto select = [&](size_t part) {
        const uint32_t first = part * chunk;
        for (uint32_t c = first; c < std::min(n, first + chunk); ++c) {
            RouteSelection selected;
            const auto *row = reinterpret_cast<const uint16_t *>(scores + c * logits);
            if (!select_routes(row, model, selected, nullptr, errors[part])) return;
            map[c].top_k = model.top_k;
            std::copy_n(selected.expert_ids, model.top_k, map[c].expert_ids);
            std::copy_n(selected.weights, model.top_k, map[c].weights);
        }
    };
    apply_parts(chunks, select);
    for (const auto &error : errors) {
        if (!error.ok()) {
            err = error;
            return false;
        }
    }
    return true;
}
}  // namespace

bool run_moe_batch(const Dispatcher &disp, const MoeBatchRequest &req, MoeBatchWorkspace &ws, ComputeError &err) {
    err = {};
    ws.routes = ws.outputs = {};
    ws.logits = ws.shared_gate = ws.shared_gu = ws.shared_mid = ws.shared_down = {};
    ws.routed_gu = ws.routed_mid = ws.routed_down = ws.routed_sum = {};
    ws.active_experts = ws.expert_tiles = ws.grouped_rows = ws.dispatches = ws.submissions = 0;
    ws.gpu_seconds = 0;
    if (!disp.has_resident_kernels()) return fail(err, "batch execution requires throughput.metal");
    const uint32_t n = req.columns;
    const uint32_t limit = req.expert_tile_limit;
    if (!limit || limit > tile || (limit & (limit - 1))) return fail(err, "invalid expert tile limit");
    const uint64_t capacity = uint64_t(n) * model.top_k + uint64_t(req.slot_count) * (tile / 2);
    if (!n || capacity * model.inter > UINT32_MAX || !req.router || !req.shared || !req.input ||
        !req.slots || req.slot_count < model.top_k || req.slot_count > model.num_experts ||
        (req.trace_routes && req.trace_routes->size() != n) ||
        !validate_buffer_slice(req.inputs, n * hidden, 16, "inputs", err) ||
        req.inputs.buffer_id != req.input->id() || req.inputs.buffer_bytes != req.input->bytes())
        return fail(err, "invalid input or resident set");
    const auto aliases = [&](const DeviceBuffer *b) {
        return b == &ws.storage || (b && ws.storage.valid() && b->id() == ws.storage.id());
    };
    if (aliases(req.input) || aliases(req.router->weights.weights) || aliases(req.shared->gate_up.weights) ||
        aliases(req.shared->gate_row.weights) || aliases(req.shared->down.weights))
        return fail(err, "workspace aliases input or shared weights");
    std::array<uint32_t, model.num_experts> lookup;
    lookup.fill(UINT32_MAX);
    for (uint32_t i = 0; i < req.slot_count; ++i) {
        const auto &slot = req.slots[i];
        if (slot.expert_id >= lookup.size() || lookup[slot.expert_id] != UINT32_MAX ||
            aliases(slot.gate_up.weights) || aliases(slot.down.weights) ||
            aliases(slot.gate_up.exceptions) || aliases(slot.down.exceptions))
            return fail(err, "invalid, duplicate or aliased expert slot");
        lookup[slot.expert_id] = i;
    }
    const uint32_t padded = (n + tile - 1) / tile * tile;
    // With one submission the shared inputs must survive until the GPU reads
    // them. Packing the routed rows must not overwrite a padded input tail.
    const uint64_t staging = req.trace_routes && n != padded ? padded * hidden : 0;
    const uint64_t traced = req.trace_routes ? n * hidden : 0;
    const uint64_t bytes = staging + traced + padded * (logits + gate + 3 * shared_mid + hidden) +
                           n * (hidden + sizeof(RouteResultDevice)) + capacity * (2 * hidden + 3 * mid);
    auto &buf = ws.storage;
    if ((!buf.valid() || buf.bytes() < bytes) && !disp.alloc_shared(bytes, buf, err)) return false;
    uint64_t offset = 0;
    auto take = [&](uint64_t length) {
        const auto slice = buf.slice(offset, length);
        offset += length;
        return slice;
    };
    const auto logit = take(padded * logits), sh_gate = take(padded * gate);
    const auto sh_gu = take(padded * shared_mid * 2), sh_mid = take(padded * shared_mid);
    const auto sh_dn = take(padded * hidden), output = take(n * hidden);
    const auto routes = take(n * sizeof(RouteResultDevice));
    const auto routed_sum = traced ? take(traced) : BufferSlice{};
    const auto packed = take(capacity * hidden);
    const auto gu = take(capacity * mid * 2), activation = take(capacity * mid), down = take(capacity * hidden);

    // Reuse the first rows of the grouped input slab only when the last input tile needs padding.
    const DeviceBuffer *src = req.input;
    BufferSlice input = req.inputs;
    if (n != padded) {
        src = &buf;
        input = staging ? take(staging) : rows(packed, 0, padded, hidden);
        auto *dst = static_cast<uint8_t *>(buf.contents()) + input.offset_bytes;
        memcpy(dst, static_cast<const uint8_t *>(req.input->contents()) + req.inputs.offset_bytes, n * hidden);
        memset(dst + n * hidden, 0, (padded - n) * hidden);
    }
    std::vector<Tile> tiles;
    for (uint32_t i = 0; i < padded; i += tile) tiles.push_back({i, tile, 0, i});
    CommandBatch batch;
    GemvTiming t;
    auto submit = [&]() {
        if (!disp.commit(batch, err) || !disp.wait(batch, t, err)) return false;
        ++ws.submissions;
        ws.gpu_seconds += t.gpu_seconds;
        ws.dispatches += t.dispatches;
        return true;
    };
    if (!disp.begin_batch(batch, err) ||
        !project(disp, batch, tiles, nullptr, &req.router->weights, false, model.num_experts, model.hidden,
                 *src, input, buf, logit, err) ||
        !project(disp, batch, tiles, nullptr, &req.shared->gate_row, false, kSharedGateRows, model.hidden,
                 *src, input, buf, sh_gate, err) ||
        !project(disp, batch, tiles, nullptr, &req.shared->gate_up, false, 2 * shape.shared_inter, model.hidden,
                 *src, input, buf, sh_gu, err) ||
        !swiglu(disp, batch, buf, padded, shape.shared_inter, sh_gu, sh_mid, err) ||
        !project(disp, batch, tiles, nullptr, &req.shared->down, true, model.hidden, shape.shared_inter,
                 buf, sh_mid, buf, sh_dn, err) || (!req.trace_routes && !submit())) return false;

    auto *base = static_cast<uint8_t *>(buf.contents());
    auto *map = reinterpret_cast<RouteResultDevice *>(base + routes.offset_bytes);
    if (!req.trace_routes && !select_batch(base + logit.offset_bytes, n, map, err)) return false;
    std::array<std::vector<uint32_t>, model.num_experts> by_slot;
    for (uint32_t c = 0; c < n; ++c) {
        if (req.trace_routes) {
            const auto &selected = (*req.trace_routes)[c];
            if (selected.top_k != model.top_k) return fail(err, "invalid trace rank count");
            map[c].top_k = model.top_k;
            std::copy_n(selected.expert_ids, model.top_k, map[c].expert_ids);
            std::copy_n(selected.weights, model.top_k, map[c].weights);
        }
        const auto &row = map[c];
        for (uint32_t r = 0; r < model.top_k; ++r) {
            const auto id = row.expert_ids[r];
            if (id >= lookup.size() || lookup[id] == UINT32_MAX) return fail(err, "selected expert is not resident");
            if (req.trace_routes && (!std::isfinite(row.weights[r]) ||
                std::find(row.expert_ids, row.expert_ids + r, id) != row.expert_ids + r))
                return fail(err, "duplicate expert or nonfinite trace weight");
            by_slot[lookup[id]].push_back(c * model.top_k + r);
        }
    }

    tiles.clear();
    // With exactly top_k active experts every expert sees every column,
    // including when ranks differ. Reuse the shared input tile directly.
    // A padded tail is safe because every possible width divides tile.
    const bool direct = std::count_if(by_slot.begin(), by_slot.end(),
                                      [](const auto &v) { return !v.empty(); }) == model.top_k;
    std::vector<uint32_t> source_rows;
    if (!direct) source_rows.reserve(capacity);
    for (uint32_t i = 0; i < req.slot_count; ++i) {
        const auto &indices = by_slot[i];
        if (indices.empty()) continue;
        ++ws.active_experts;
        for (uint32_t j = 0; j < indices.size(); j += limit) {
            const uint32_t remaining = indices.size() - j;
            const uint32_t width = req.trace_routes && remaining == 1 ? 1 : std::min(limit, width_for(remaining));
            const uint32_t start = ws.grouped_rows;
            tiles.push_back({start, width, i, direct ? j : start});
            ws.grouped_rows += width;
            for (uint32_t k = 0; k < width; ++k) {
                if (j + k >= indices.size()) {
                    if (!direct) source_rows.push_back(UINT32_MAX);
                    continue;
                }
                const uint32_t index = indices[j + k];
                const uint32_t c = index / model.top_k;
                map[c].slot_indices[index % model.top_k] = start + k;
                if (!direct) source_rows.push_back(c);
            }
        }
    }
    if (!direct) {
        // Resolve the gather map once and copy contiguous chunks in parallel.
        constexpr uint32_t chunk = 256;
        const auto *x = static_cast<const uint8_t *>(req.input->contents()) + req.inputs.offset_bytes;
        apply_parts((source_rows.size() + chunk - 1) / chunk, [&](size_t part) {
            const size_t end = std::min(source_rows.size(), (part + 1) * chunk);
            for (size_t i = part * chunk; i < end; ++i) {
                const uint32_t c = source_rows[i];
                auto *dst = base + packed.offset_bytes + i * hidden;
                if (c == UINT32_MAX) memset(dst, 0, hidden);
                else memcpy(dst, x + c * hidden, hidden);
            }
        });
    }
    std::sort(tiles.begin(), tiles.end(), [](Tile a, Tile b) { return a.width == b.width ? a.start < b.start : a.width > b.width; });
    const uint32_t count = ws.grouped_rows;
    if ((!req.trace_routes && !disp.begin_batch(batch, err)) ||
        !project(disp, batch, tiles, req.slots, nullptr, false, 2 * model.inter, model.hidden,
                 direct ? *src : buf, direct ? input : packed, buf, gu, err) ||
        !swiglu(disp, batch, buf, count, model.inter, rows(gu, 0, count, mid * 2),
                rows(activation, 0, count, mid), err) ||
        !project(disp, batch, tiles, req.slots, nullptr, true, model.hidden, model.inter,
                 buf, activation, buf, down, err)) return false;

    WeightedSumCombineMcView sum{};
    sum.dim = model.hidden;
    sum.count = model.top_k;
    sum.nc = n;
    sum.use_device_routes = true;
    sum.gather_rows = count;
    sum.inputs_bf16 = rows(down, 0, count, hidden);
    sum.gate_bf16 = sh_gate;
    sum.gate_col_stride_bytes = gate;
    sum.shared_bf16 = sh_dn;
    sum.out_bf16 = output;
    sum.routes = routes;
    if (traced) {
        sum.output_flags |= 64u;  // Also write the BF16 routed sum before adding the gated shared result.
        sum.routed_bf16 = routed_sum;
    }
    const WeightedSumCombineBuffers buffers{&buf, &buf, &buf, &buf, traced ? &buf : nullptr, &buf};
    if (!disp.encode_weighted_sum_combine_mc(batch, sum, buffers, err) ||
        !submit()) return false;
    if (req.trace_routes) {
        for (uint32_t c = 0; c < n; ++c) {
            RouteSelection discarded;
            const auto *scores = reinterpret_cast<const uint16_t *>(base + logit.offset_bytes + c * logits);
            if (!select_routes(scores, model, discarded, nullptr, err)) return false;
        }
    }
    ws.expert_tiles = tiles.size();
    ws.logits = logit;
    ws.shared_gate = sh_gate;
    ws.shared_gu = sh_gu;
    ws.shared_mid = sh_mid;
    ws.shared_down = sh_dn;
    ws.routed_gu = rows(gu, 0, count, 2 * mid);
    ws.routed_mid = rows(activation, 0, count, mid);
    ws.routed_down = rows(down, 0, count, hidden);
    ws.routed_sum = routed_sum;
    ws.outputs = output;
    ws.routes = routes;
    return true;
}
}  // namespace stbl::models::qwen4_moe::metal
