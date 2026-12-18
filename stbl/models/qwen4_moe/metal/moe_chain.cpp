#include "models/qwen4_moe/metal/moe_chain.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "metal/compute/reference.h"
#include "metal/compute/validate.h"

namespace stbl::models::qwen4_moe::metal {

namespace {
using namespace stbl::metal::compute;
constexpr auto shape = kQwen4MoeSublayerShape;
constexpr uint64_t vec = shape.routed.hidden * sizeof(uint16_t);
constexpr uint32_t experts = shape.routed.num_experts;
constexpr uint32_t ranks = shape.routed.top_k;
constexpr uint64_t route_bytes = sizeof(RouteResultDevice);
static_assert(route_bytes % 16 == 0);

bool fail(ComputeError &err, const char *reason) {
    err = {"moe_chain", reason};
    return false;
}
}  // namespace

bool MoeChain::create(const Dispatcher &dispatcher, std::vector<MoeChainLayer> layers,
                      std::unique_ptr<MoeChain> &out, ComputeError &err) {
    out.reset();
    if (layers.empty() || layers.size() > 40) return fail(err, "expected 1 to 40 main layers");
    for (const auto &layer : layers) {
        if (layer.slots.size() != experts) return fail(err, "incomplete resident layer");
        for (uint32_t e = 0; e < experts; ++e) {
            if (layer.slots[e].expert_id != e) return fail(err, "slots must be in expert-ID order");
        }
    }
    std::unique_ptr<MoeChain> chain(new MoeChain(dispatcher));
    if (!moe_sublayer_layout(shape, kMoeTraceNone, chain->layout_, err)) return false;
    const uint64_t bytes = vec + layers.size() * (2 * vec + chain->layout_.total_bytes + route_bytes);
    if (!dispatcher.alloc_shared(bytes, chain->storage_, err)) return false;
    chain->caches_.resize(layers.size());
    chain->selections_.resize(layers.size());
    chain->layers_ = std::move(layers);
    out = std::move(chain);
    return true;
}

// [x0, moe0, x1, moe1, ..., xn] [scratch0, routes0, scratch1, routes1, ...]
BufferSlice MoeChain::state(size_t i) const { return storage_.slice(i * 2 * vec, vec); }
BufferSlice MoeChain::scratch(size_t i) const {
    return storage_.slice((2 * layers_.size() + 1) * vec + i * (layout_.total_bytes + route_bytes),
                          layout_.total_bytes);
}
BufferSlice MoeChain::device_routes(size_t i) const {
    return storage_.slice(scratch(i).offset_bytes + layout_.total_bytes, route_bytes);
}
uint16_t *MoeChain::words_at(BufferSlice s) const {
    return static_cast<uint16_t *>(storage_.contents()) + s.offset_bytes / 2;
}
const uint16_t *MoeChain::logits(size_t i) const {
    return valid_ && i < layers_.size() ? words_at(scratch(i)) + layout_.logits_bf16 / 2 : nullptr;
}
const uint16_t *MoeChain::moe(size_t i) const {
    return valid_ && i < layers_.size() ? words_at(state(i)) + vec / 2 : nullptr;
}
const uint16_t *MoeChain::output(size_t i) const {
    return valid_ && i < layers_.size() ? words_at(state(i + 1)) : nullptr;
}
const RouteSelection *MoeChain::routes(size_t i) const {
    return valid_ && i < layers_.size() ? &selections_[i] : nullptr;
}

bool MoeChain::bridge(size_t i, Batch &batch, Error &err) {
    WeightedSumView add{};
    add.dim = shape.routed.hidden;
    add.count = 2;
    add.weights[0] = add.weights[1] = 1.f;
    add.inputs_bf16 = storage_.slice(state(i).offset_bytes, 2 * vec);
    add.sum_bf16 = state(i + 1);
    return dispatcher_.encode_weighted_sum(batch, add, {&storage_, &storage_, nullptr, nullptr}, err);
}

bool MoeChain::submit(Batch &batch, ChainTiming &timing, Error &err) {
    GemvTiming t;
    if (!dispatcher_.commit(batch, err) || !dispatcher_.wait(batch, t, err)) return false;
    ++timing.submissions;
    timing.dispatches += t.dispatches;
    timing.gpu_seconds += t.gpu_seconds;
    return true;
}

bool MoeChain::serial(size_t i, bool host, ChainTiming &timing, Error &err) {
    const auto &layer = layers_[i];
    auto *row = words_at(scratch(i)) + layout_.logits_bf16 / 2;
    if (host) {
        const auto &w = layer.router.weights;
        const auto &s = w.weights_slice;
        if (!w.weights || !w.weights->valid() || w.layout != WeightLayout::kBf16RowMajor ||
            s.buffer_id != w.weights->id() || s.buffer_bytes != w.weights->bytes() ||
            !validate_buffer_slice(s, experts * vec, 16, "weights", err))
            return fail(err, "invalid host router weights");
        const auto *matrix = static_cast<const uint16_t *>(w.weights->contents()) + s.offset_bytes / 2;
        uint16_t logits[experts];
        if (!qwen4_router_logits_host(matrix, s.length_bytes / 2, words_at(state(i)), vec / 2, logits, err))
            return false;
        memcpy(row, logits, sizeof(logits));
    } else {
        Batch router;
        RouterPlan plan;
        RouterRequest req{shape, &layer.router, &storage_, state(i), &storage_, scratch(i), kMoeTraceNone};
        if (!dispatcher_.begin_batch(router, err) || !encode_router(dispatcher_, router, req, plan, err) ||
            !submit(router, timing, err)) return false;
    }
    auto &selection = selections_[i];
    MoeSublayerRequest req{};
    req.shape = shape;
    if (!select_routes(row, shape.routed, selection, nullptr, err) || !set_routes(req, selection, err))
        return false;
    ReadyExpertSlot selected[ranks];
    for (uint32_t r = 0; r < ranks; ++r) selected[r] = layer.slots[selection.expert_ids[r]];
    req.slots = selected;
    req.slot_count = ranks;
    req.router = &layer.router;
    req.shared = &layer.shared;
    req.gate_up_variant = {F11DecodeKind::kDec4Words, 0};
    req.down_variant = {F11DecodeKind::kDec4Bytes, 0};
    req.input = req.scratch = req.output = &storage_;
    req.input_slice = state(i);
    req.scratch_slice = scratch(i);
    req.output_slice = storage_.slice(state(i).offset_bytes + vec, vec);
    Batch batch;
    MoeSublayerPlan plan;
    return dispatcher_.begin_batch(batch, err) && encode_moe_sublayer(dispatcher_, batch, req, plan, err) &&
           bridge(i, batch, err) && submit(batch, timing, err);
}

bool MoeChain::encode(size_t i, Batch &batch, bool cache, ChainTiming &timing, Error &err) {
    const auto &layer = layers_[i];
    MoeSublayerFusedRequest req{};
    req.shape = shape;
    req.router = &layer.router;
    req.shared = &layer.shared;
    req.slots = layer.slots.data();
    req.slot_count = experts;
    req.input = req.scratch = req.output = req.routes_buf = &storage_;
    req.input_slice = state(i);
    req.scratch_slice = scratch(i);
    req.output_slice = storage_.slice(state(i).offset_bytes + vec, vec);
    req.routes_slice = device_routes(i);
    req.weight_cache = cache ? &caches_[i] : nullptr;
    const auto hits = [&] { return caches_[i].gate_up.hits() + caches_[i].down.hits(); };
    const auto before = hits();
    if (!encode_moe_sublayer_fused(dispatcher_, batch, req, err) || !bridge(i, batch, err)) return false;
    timing.table_hits += hits() - before;
    return true;
}

bool MoeChain::check(size_t i, bool &matches, Error &err) {
    auto &host = selections_[i];
    const auto *row = words_at(scratch(i)) + layout_.logits_bf16 / 2;
    if (!select_routes(row, shape.routed, host, nullptr, err)) return false;
    RouteResultDevice gpu{};
    memcpy(&gpu, words_at(device_routes(i)), sizeof(gpu));
    matches = gpu.top_k == ranks;
    for (uint32_t r = 0; r < ranks; ++r) {
        // The weighted sum consumes BF16 weights. FP32 exp is not identical
        // on CPU and GPU. Never expose the device weights as host scores.
        matches = matches && gpu.expert_ids[r] == host.expert_ids[r] && gpu.slot_indices[r] == host.expert_ids[r] &&
                  f32_to_bf16_rne(gpu.weights[r]) == f32_to_bf16_rne(host.weights[r]);
    }
    return true;
}

bool MoeChain::run(const uint16_t *input, size_t words, ChainOptions opt, ChainTiming &timing, Error &err) {
    valid_ = false;
    timing = {};
    err = {};
    const bool device = opt.routing == ChainRouting::kCheckedDevice;
    const bool host = opt.routing == ChainRouting::kHostProjection;
    const size_t step = opt.layers_per_submission;
    if (!input || words != vec / 2 || !step || step > layers_.size() ||
        (!device && (opt.cache_tables || step != 1 || (!host && opt.routing != ChainRouting::kSerial))))
        return fail(err, "invalid input or execution options");
    memcpy(storage_.contents(), input, vec);
    for (size_t first = 0; first < layers_.size(); first += step) {
        if (!device) {
            if (!serial(first, host, timing, err)) return false;
            continue;
        }
        const size_t end = std::min(first + step, layers_.size());
        Batch batch;
        if (!dispatcher_.begin_batch(batch, err)) return false;
        for (size_t i = first; i < end; ++i) {
            if (!encode(i, batch, opt.cache_tables, timing, err)) return false;
        }
        if (!submit(batch, timing, err)) return false;
        for (size_t i = first; i < end; ++i) {
            bool matches = false;
            if (!check(i, matches, err)) return false;
            if (matches) continue;
            // The prefix was checked in dependency order. Discard every
            // speculative result from the first disagreement through the end.
            for (; i < end; ++i) {
                if (!serial(i, false, timing, err)) return false;
                ++timing.replayed_layers;
            }
            break;
        }
    }
    valid_ = true;
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
