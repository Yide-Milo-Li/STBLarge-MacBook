#include "models/qwen4_moe/metal/wide_f11/wide_f11_projection.h"

#include <algorithm>

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

static bool check_job_range(const ProjectionView *jobs, uint32_t count, ComputeError &err) {
    if (!jobs || !count || count > kWideF11Jobs) {
        err = {"jobs", "expected 1..64 jobs of one expert"};
        return false;
    }
    return true;
}

bool plan_wide_f11(const Dispatcher &d, const ProjectionView *jobs, uint32_t count,
                   KernelBuffer selected, WideF11Plan &plan, ComputeError &err) {
    plan = WideF11Plan{};
    if (!check_job_range(jobs, count, err)) return false;
    const auto &v = jobs[0];
    constexpr auto shape = kQwen4RoutedShape;
    if (v.layout != WeightLayout::kF11K || v.expert_id >= shape.num_experts ||
        !((v.rows == 2 * shape.inter && v.k == shape.hidden) || (v.rows == shape.hidden && v.k == shape.inter))) {
        err = {"shape", "expected a Qwen4 F11 K gate/up or down projection"};
        return false;
    }
    if (!validate_projection_batch(jobs, count, err)) return false;
    auto &p = plan.params;
    p.exception_base_sub = exception_base_sub(v.exception_mode, v.exception_base);
    p.rows = v.rows;
    p.k = v.k;
    p.count = count;
    p.flags = v.output_flags;
    plan.uses[plan.used++] = {v.weights, false};
    plan.uses[plan.used++] = {v.exceptions, false};
    for (uint32_t i = 0; i < count; ++i) {
        const auto &c = jobs[i];
        if (c.layout != v.layout || c.rows != v.rows || c.k != v.k || c.route_rank >= shape.top_k ||
            c.expert_id != v.expert_id || c.physical_slot != v.physical_slot || c.output_flags != v.output_flags ||
            c.weights.offset_bytes != v.weights.offset_bytes || c.weights.length_bytes != v.weights.length_bytes ||
            c.exception_mode != v.exception_mode || c.exception_base != v.exception_base ||
            c.exception_length != v.exception_length || c.exceptions.offset_bytes != v.exceptions.offset_bytes ||
            c.exceptions.length_bytes != v.exceptions.length_bytes) {
            err = {"jobs", "inconsistent expert, slot, rank or projection"};
            return false;
        }
        p.offsets[i] = {c.input.offset_bytes, c.output_bf16.offset_bytes, c.output_f32.offset_bytes};
        plan.uses[plan.used++] = {c.input, false};
        if (p.flags & kOutputBf16) plan.uses[plan.used++] = {c.output_bf16, true};
        if (p.flags & kOutputF32) plan.uses[plan.used++] = {c.output_f32, true};
    }
    if (count <= 8) return true;
    const auto &caps = d.device_caps();
    const uint32_t tile = count <= 16 ? 16 : count <= 32 ? 32 : 64;
    if (caps.thread_execution_width != 32 || caps.max_threadgroup_memory_bytes < 16384 ||
        caps.max_total_threads_per_threadgroup < tile * 4 || d.compiler_settings().fast_math_enabled) {
        err = {"device", "wide F11 needs 32 SIMD lanes, safe math and room for the selected tile"};
        return false;
    }
    if (!selected.write || selected.slice.length_bytes != 4) {
        err = {"selected", "expected one writable selection word"};
        return false;
    }
    if (!validate_buffer_slice(selected.slice, 4, 4, "selected", err)) return false;
    for (size_t i = 0; i < plan.used; ++i) {
        if (slices_overlap(selected.slice, plan.uses[i].slice)) {
            err = {"overlap", "selection word overlaps a projection argument"};
            return false;
        }
    }
    plan.uses[plan.used++] = {selected.slice, true};
    plan.grid = {p.rows / 4, tile / 8 * 32};
    return true;
}

bool encode_split_f11(const Dispatcher &d, CommandBatch &batch, const ProjectionView *jobs, uint32_t count,
                      const ProjectionBuffers &bufs, ComputeError &err) {
    if (!check_job_range(jobs, count, err)) return false;
    for (uint32_t start = 0; start < count; start += 8) {
        const uint32_t n = std::min<uint32_t>(8, count - start);
        const ProjectionView *columns[8];
        for (uint32_t i = 0; i < n; ++i) columns[i] = jobs + start + i;
        const F11GemvVariant single{columns[0]->k == 512 ? F11DecodeKind::kDec4Bytes : F11DecodeKind::kDec4Words, 0};
        if (!(n == 1 ? d.encode_gemv(batch, *columns[0], bufs, single, err)
                     : d.encode_gemv_f11_columns(batch, columns, n, bufs, err))) return false;
    }
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
