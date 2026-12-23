#include "models/qwen4_moe/metal/wide_gdn_projection.h"

#include <algorithm>

#include "metal/compute/validate.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

static_assert(kForwardWidth == 8);
constexpr uint32_t kThreads = 128;

DeviceSpan at(DeviceSpan base, uint64_t bytes) { return {base.buffer, base.offset_bytes + bytes}; }

// A scatter into a later input bank or a trace aliasing scratch could pass
// every individual dispatch check. Validate all live ranges as one operation.
bool check(const WideGdnView &v, uint32_t n, const WideGdnPlan &plan, ComputeError &err) {
    SliceUse uses[3 + 2 * kWideGdnPositions / kForwardWidth];
    size_t count = 0;
    auto add = [&](DeviceSpan span, uint64_t bytes, uint32_t alignment, const char *field, bool write) {
        const auto s = kernel_arg(span, bytes, write).slice;
        if (!validate_buffer_slice(s, bytes, alignment, field, err)) return false;
        for (size_t i = 0; i < count; ++i) {
            if ((write || uses[i].write) && slices_overlap(s, uses[i].slice)) {
                err = {field, "wide GDN projection overlaps a writable range"};
                return false;
            }
        }
        uses[count++] = {s, write};
        return true;
    };
    if (!add(v.weights, uint64_t{v.rows} * v.k * 2, 16, "weights", false)) return false;
    if (plan.scratch_bytes && !add(v.scratch, plan.scratch_bytes, 16, "scratch", true)) return false;
    if (v.trace.buffer && !add(v.trace, uint64_t{n} * v.rows * 4, 4, "trace", true)) return false;
    for (uint32_t first = 0; first < n; first += kForwardWidth) {
        const auto bank = first / kForwardWidth;
        const auto size = std::min(kForwardWidth, n - first);
        if (!add(v.input[bank], size * v.k * 2, 16, "input", false) ||
            !add(v.output[bank], size * v.rows * 2, 4, "output", true)) return false;
    }
    return true;
}

bool split(const Dispatcher &d, CommandBatch &batch, const WideGdnView &v, uint32_t n, ComputeError &err) {
    for (uint32_t c = 0; c < n; ++c) {
        const auto bank = c / kForwardWidth, local = c % kForwardWidth;
        const auto x = at(v.input[bank], local * v.k * 2);
        const auto y = at(v.output[bank], local * v.rows * 2);
        if (!v.trace.buffer) {
            if (!encode_projection(d, batch, v.rows, v.k, v.weights, x, y, err)) return false;
            continue;
        }
        ProjectionView p;
        p.rows = v.rows;
        p.k = v.k;
        p.weights = kernel_arg(v.weights, uint64_t{v.rows} * v.k * 2, false).slice;
        p.input = kernel_arg(x, v.k * 2, false).slice;
        p.output_bf16 = kernel_arg(y, v.rows * 2, true).slice;
        p.output_f32 = kernel_arg(at(v.trace, c * v.rows * 4), v.rows * 4, true).slice;
        p.output_flags = kOutputBf16 | kOutputF32;
        if (!d.encode_gemv(batch, p, {v.weights.buffer, nullptr, x.buffer, y.buffer, v.trace.buffer},
                           kF11ControlVariant, err)) return false;
    }
    return true;
}

bool tiled(const Dispatcher &d, CommandBatch &batch, const WideGdnView &v, uint32_t n, const WideGdnPlan &plan,
           ComputeError &err) {
    const auto x = v.scratch, y = at(x, n * v.k * 2);
    // All three shapes have a whole number of 128-word copy groups per
    // vector. The dispatcher's slice dependencies fence both sides of GEMM.
    auto copy = [&](DeviceSpan src, DeviceSpan dst, uint32_t words) {
        const KernelBuffer args[] = {kernel_arg(src, words * 2, false), kernel_arg(dst, words * 2, true)};
        return d.encode_kernel(batch, kWideGdnLibrary, "qw_wide_gdn_copy", args, 2, nullptr, 0,
                               {words / kThreads, kThreads}, err);
    };
    for (uint32_t first = 0; first < n; first += kForwardWidth) {
        if (!copy(v.input[first / kForwardWidth], at(x, first * v.k * 2),
                  std::min(kForwardWidth, n - first) * v.k)) return false;
    }
    // Bind a disjoint dummy word when tracing is off, keeping one kernel ABI.
    const bool trace = v.trace.buffer != nullptr;
    const KernelBuffer args[] = {
        kernel_arg(v.weights, uint64_t{v.rows} * v.k * 2, false),
        kernel_arg(x, n * v.k * 2, false),
        kernel_arg(y, n * v.rows * 2, true),
        kernel_arg(trace ? v.trace : at(y, n * v.rows * 2), trace ? n * v.rows * 4 : 4, true),
        kernel_arg(at(v.scratch, plan.scratch_bytes - 4), 4, true),
    };
    const uint32_t params[] = {v.rows, v.k, n, trace};
    if (!d.encode_kernel(batch, kWideGdnLibrary, plan.function, args, 5, params, sizeof params,
                         {v.rows / 8, kThreads}, err)) return false;
    for (uint32_t first = 0; first < n; first += kForwardWidth) {
        if (!copy(at(y, first * v.rows * 2), v.output[first / kForwardWidth],
                  std::min(kForwardWidth, n - first) * v.rows)) return false;
    }
    return true;
}

}  // namespace

bool plan_wide_gdn(uint32_t rows, uint32_t k, uint32_t n, uint32_t tile, WideGdnPlan &plan, ComputeError &err) {
    plan = {};
    err = {};
    // Only QKV, Z and output of the BF16 model accepted by model_shape().
    // This also bounds every shader index and byte count below UINT32_MAX.
    if (!((k == 2048 && (rows == 8192 || rows == 4096)) || (k == 4096 && rows == 2048))) {
        err = {"shape", "expected a production GDN QKV, Z or output projection"};
        return false;
    }
    if ((tile && tile != 8 && tile != 16 && tile != 32) || !n || n > (tile ? tile : kWideGdnPositions)) {
        err = {"positions", "expected 1..32 positions fitting a split (0), 8, 16 or 32 position tile"};
        return false;
    }
    if (!tile) {
        plan = {"gemv_bf16_k_view", n, 0};
    } else {
        const auto banks = (n + kForwardWidth - 1) / kForwardWidth;
        plan.function = tile == 8 ? "qw_wide_gdn_8" : tile == 16 ? "qw_wide_gdn_16" : "qw_wide_gdn_32";
        plan.dispatches = 2 * banks + 1;
        plan.scratch_bytes = uint64_t{n} * (k + rows) * 2 + 8;
    }
    return true;
}

bool encode_wide_gdn(const Dispatcher &d, CommandBatch &batch, const WideGdnView &v, uint32_t n, uint32_t tile,
                     WideGdnPlan &encoded, ComputeError &err) {
    encoded = {};
    WideGdnPlan plan;
    if (!plan_wide_gdn(v.rows, v.k, n, tile, plan, err) || !check(v, n, plan, err)) return false;
    if (tile && (d.device_caps().thread_execution_width != 32 || d.compiler_settings().fast_math_enabled)) {
        err = {"device", "wide GDN requires 32 SIMD lanes and fast math disabled"};
        return false;
    }
    if (!(tile ? tiled(d, batch, v, n, plan, err) : split(d, batch, v, n, err))) return false;
    encoded = plan;
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
