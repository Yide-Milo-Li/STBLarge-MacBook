#include "models/qwen4_moe/metal/moe_batch.h"

#include <algorithm>
#include <array>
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
    uint32_t start, width, slot;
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
            v.input = rows(input, t.start, width, uint64_t(k) * 2u);
            v.output_bf16 = rows(output, t.start, width, uint64_t(nrows) * 2u);
            buffers[count++] = {a.weights, a.exceptions, &src, &dst, nullptr};
        }
        GemvBatchMcView v{width, count, nrows, k, kOutputBf16, views[0].layout, views[0].exceptions, views};
        if (!disp.encode_gemv_batch_mc(batch, v, buffers, err)) return false;
    }
    return true;
}
}  // namespace

bool run_moe_batch(const Dispatcher &disp, const MoeBatchRequest &req, MoeBatchWorkspace &ws, ComputeError &err) {
    err = {};
    ws.routes = ws.outputs = {};
    ws.active_experts = ws.grouped_rows = ws.dispatches = 0;
    ws.gpu_seconds = 0;
    if (!disp.has_resident_kernels()) return fail(err, "batch execution requires throughput.metal");
    const uint32_t n = req.columns;
    const uint64_t capacity = uint64_t(n) * model.top_k + model.num_experts * (tile / 2);
    if (!n || capacity * model.inter > UINT32_MAX || !req.router || !req.shared || !req.input ||
        !req.slots || req.slot_count < model.top_k || req.slot_count > model.num_experts ||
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
    const uint64_t bytes = padded * (logits + gate + 3 * shared_mid + hidden) +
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
    const auto packed = take(capacity * hidden);
    const auto gu = take(capacity * mid * 2), activation = take(capacity * mid), down = take(capacity * hidden);

    // Reuse the first rows of the grouped input slab only when the last input tile needs padding.
    const DeviceBuffer *src = req.input;
    BufferSlice input = req.inputs;
    if (n != padded) {
        src = &buf;
        input = rows(packed, 0, padded, hidden);
        auto *dst = static_cast<uint8_t *>(buf.contents()) + input.offset_bytes;
        memcpy(dst, static_cast<const uint8_t *>(req.input->contents()) + req.inputs.offset_bytes, n * hidden);
        memset(dst + n * hidden, 0, (padded - n) * hidden);
    }
    std::vector<Tile> tiles;
    for (uint32_t i = 0; i < padded; i += tile) tiles.push_back({i, tile, 0});
    CommandBatch batch;
    GemvTiming t;
    auto submit = [&]() {
        if (!disp.commit(batch, err) || !disp.wait(batch, t, err)) return false;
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
                 buf, sh_mid, buf, sh_dn, err) || !submit()) return false;

    auto *base = static_cast<uint8_t *>(buf.contents());
    auto *map = reinterpret_cast<RouteResultDevice *>(base + routes.offset_bytes);
    std::array<std::vector<uint32_t>, model.num_experts> by_slot;
    for (uint32_t c = 0; c < n; ++c) {
        RouteSelection selected;
        const auto *scores = reinterpret_cast<const uint16_t *>(base + logit.offset_bytes + c * logits);
        if (!select_routes(scores, model, selected, nullptr, err)) return false;
        map[c].top_k = model.top_k;
        for (uint32_t r = 0; r < model.top_k; ++r) {
            const auto id = selected.expert_ids[r];
            if (lookup[id] == UINT32_MAX) return fail(err, "selected expert is not resident");
            by_slot[lookup[id]].push_back(c * model.top_k + r);
            map[c].expert_ids[r] = id;
            map[c].weights[r] = selected.weights[r];
        }
    }

    tiles.clear();
    const auto *x = static_cast<const uint8_t *>(req.input->contents()) + req.inputs.offset_bytes;
    for (uint32_t i = 0; i < req.slot_count; ++i) {
        const auto &indices = by_slot[i];
        if (indices.empty()) continue;
        ++ws.active_experts;
        for (uint32_t j = 0; j < indices.size(); j += tile) {
            const uint32_t width = width_for(indices.size() - j);
            const uint32_t start = ws.grouped_rows;
            tiles.push_back({start, width, i});
            ws.grouped_rows += width;
            for (uint32_t k = 0; k < width; ++k) {
                auto *dst = base + packed.offset_bytes + (start + k) * hidden;
                if (j + k >= indices.size()) {
                    memset(dst, 0, hidden);
                    continue;
                }
                const uint32_t index = indices[j + k];
                const uint32_t c = index / model.top_k;
                map[c].slot_indices[index % model.top_k] = start + k;
                memcpy(dst, x + c * hidden, hidden);
            }
        }
    }
    std::sort(tiles.begin(), tiles.end(), [](Tile a, Tile b) { return a.width == b.width ? a.start < b.start : a.width > b.width; });
    const uint32_t count = ws.grouped_rows;
    if (!disp.begin_batch(batch, err) ||
        !project(disp, batch, tiles, req.slots, nullptr, false, 2 * model.inter, model.hidden,
                 buf, packed, buf, gu, err) ||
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
    if (!disp.encode_weighted_sum_combine_mc(batch, sum, {&buf, &buf, &buf, &buf, nullptr, &buf}, err) ||
        !submit()) return false;
    ws.outputs = output;
    ws.routes = routes;
    return true;
}
}  // namespace stbl::models::qwen4_moe::metal
