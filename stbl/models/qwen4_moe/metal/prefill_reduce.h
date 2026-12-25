#pragma once

#include <cstdlib>
#include <cstring>

#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/prefill_storage.h"

namespace stbl::models::qwen4_moe::metal {

constexpr char kPrefillReduceLibrary[] = "qwen4_prefill_reduce";
constexpr uint32_t kPrefillReduceRows = kForwardWidth * kMaxRoutedExperts;

inline bool fused_reduce_requested() {
    const char *flag = std::getenv("STBL_METAL_PREFILL_FUSED_REDUCE");
    return flag && !std::strcmp(flag, "1");
}

struct PrefillReduceView {
    const ModelShape &shape;
    const PrefillStorage &storage;
    const std::vector<RouteSelection> &routes;
    uint32_t first, end;
    uint64_t ranks, gate, shared, out;
};

// The inline argument is copied by encode_kernel. Its weights have the same
// position-major, then rank-major order as the down projections in the span.
struct PrefillReduceParams {
    uint64_t rank_stride_elems;
    uint32_t dim, rows, top_k, gate_stride_elems;
    float weights[kPrefillReduceRows * kMaxRoutedExperts];
};
static_assert(kPrefillReduceRows == 64 && kMaxRoutedExperts == 8);
static_assert(offsetof(PrefillReduceParams, weights) == 24 && sizeof(PrefillReduceParams) == 2072);
static_assert(sizeof(PrefillReduceParams) < 4096);

struct PrefillReducePlan {
    stbl::metal::compute::BufferSlice down, gate, shared, out;
    stbl::metal::compute::KernelGrid grid;
    PrefillReduceParams params;
};

inline bool plan_prefill_reduce(const PrefillReduceView &view, stbl::metal::compute::BufferId id, uint64_t bytes,
                                PrefillReducePlan &plan, stbl::metal::compute::ComputeError &err) {
    using namespace stbl::metal::compute;
    const auto &s = view.shape;
    const auto &storage = view.storage;
    const auto first = view.first, end = view.end;
    err = {};
    const auto refuse = [&](const char *field, const char *why) {
        err = {field, why};
        return false;
    };
    if (first >= end || end > view.routes.size() || view.routes.size() > storage.capacity || end - first > kPrefillReduceRows)
        return refuse("rows", "expected 1..64 rows within the active prefill span");
    const uint32_t rows = end - first;
    constexpr uint32_t threads = 256;
    if (!s.hidden || s.hidden > INT32_MAX || s.hidden % 2 || !s.top_k || s.top_k > kMaxRoutedExperts)
        return refuse("shape", "expected even hidden width and 1..8 ranks");
    const uint64_t groups = (uint64_t{rows} * s.hidden + threads - 1) / threads;
    if (groups > UINT32_MAX / threads) return refuse("grid", "prefill reduction grid exceeds uint32");

    const uint64_t vec = 2ull * s.hidden, gate = 2 * kSharedGateRows;
    const uint64_t stride = storage.rank_stride, down = storage.down_offset;
    uint64_t ranks;
    if (stride < vec || down != stride - vec || down % 4 || !checked_mul_u64(stride, s.top_k, ranks))
        return refuse("stride", "expected a complete aligned down vector at the end of each rank");

    // Check whole fields before narrowing. An output aliasing a later batch's
    // input could pass the dispatcher's per-dispatch overlap check.
    const auto field = [&](BufferSlice &slice, uint64_t base, uint64_t width, const char *name) {
        uint64_t size;
        if (!checked_mul_u64(width, storage.capacity, size)) return refuse(name, "span size overflow");
        slice = {id, bytes, base, size};
        return validate_buffer_slice(slice, size, 4, name, err);
    };
    if (!field(plan.down, view.ranks, ranks, "ranks") || !field(plan.gate, view.gate, gate, "gate") ||
        !field(plan.shared, view.shared, vec, "shared") || !field(plan.out, view.out, vec, "out")) return false;
    if (slices_overlap(plan.out, plan.down) || slices_overlap(plan.out, plan.gate) || slices_overlap(plan.out, plan.shared) ||
        slices_overlap(plan.down, plan.gate) || slices_overlap(plan.down, plan.shared) || slices_overlap(plan.gate, plan.shared))
        return refuse("overlap", "prefill reduction fields must be disjoint");
    const auto narrow = [&](BufferSlice &slice, uint64_t width, uint64_t skip = 0) {
        slice.offset_bytes += first * width + skip;
        slice.length_bytes = rows * width - skip;
    };
    narrow(plan.down, ranks, down);
    narrow(plan.gate, gate);
    narrow(plan.shared, vec);
    narrow(plan.out, vec);
    plan.grid = {static_cast<uint32_t>(groups), threads};
    auto &p = plan.params;
    p = {stride / 2, s.hidden, rows, s.top_k, kSharedGateRows, {}};
    for (uint32_t i = 0; i < rows; ++i) {
        const auto &route = view.routes[first + i];
        if (route.top_k != s.top_k) return refuse("top_k", "prefill route has the wrong rank count");
        for (uint32_t t = 0; t < s.top_k; ++t) {
            uint32_t bits;
            std::memcpy(&bits, &route.weights[t], sizeof bits);
            if ((bits & 0x7f800000u) == 0x7f800000u) return refuse("weights", "nonfinite prefill route weight");
            p.weights[i * s.top_k + t] = route.weights[t];
        }
    }
    return true;
}

// Only the span must survive until completion. The dispatcher copies the
// parameters and binds each checked range at its own byte offset.
inline bool encode_prefill_reduce(const stbl::metal::compute::Dispatcher &dispatcher,
                                  stbl::metal::compute::CommandBatch &batch,
                                  const stbl::metal::compute::DeviceBuffer &span, const PrefillReduceView &view,
                                  stbl::metal::compute::ComputeError &err) {
    PrefillReducePlan plan;
    if (!plan_prefill_reduce(view, span.id(), span.bytes(), plan, err)) return false;
    const stbl::metal::compute::KernelBuffer args[] = {
        {&span, plan.down, false}, {&span, plan.gate, false}, {&span, plan.shared, false}, {&span, plan.out, true}};
    return dispatcher.encode_kernel(batch, kPrefillReduceLibrary, "qw_prefill_reduce", args, 4,
                                    &plan.params, sizeof plan.params, plan.grid, err);
}

}  // namespace stbl::models::qwen4_moe::metal
