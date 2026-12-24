// Build this translation unit instead of dispatcher.mm in the standalone
// binary. The generic auxiliary encoder cannot hold an F11 generation token.
#include "metal/compute/dispatcher.mm"
#include "models/qwen4_moe/metal/wide_f11/wide_f11_projection.h"

namespace stbl::metal::compute {

bool Dispatcher::encode_wide_f11_group(CommandBatch &batch, const ProjectionView *jobs, uint32_t count,
                                       const ProjectionBuffers &bufs, bool wide, KernelBuffer selected,
                                       ComputeError &err) const {
    using namespace stbl::models::qwen4_moe::metal;
    auto *b = impl_->open_batch(batch, err);
    if (!b) return false;
    const auto fail = [&] {
        b->fail_encoding();
        return false;
    };
    WideF11Plan plan;
    if (!plan_wide_f11(*this, jobs, count, wide, selected, plan, err)) return fail();
    const auto &v = jobs[0];
    if (!plan.grid.groups) {
        const F11GemvVariant single{v.k == 512 ? F11DecodeKind::kDec4Bytes : F11DecodeKind::kDec4Words, 0};
        for (uint32_t start = 0; start < count; start += 8) {
            const uint32_t n = std::min(8u, count - start);
            const ProjectionView *columns[8];
            for (uint32_t i = 0; i < n; ++i) columns[i] = jobs + start + i;
            if (!(n == 1 ? encode_gemv(batch, *columns[0], bufs, single, err)
                         : encode_gemv_f11_columns(batch, columns, n, bufs, err))) return false;
        }
        return true;
    }
    if (!impl_->check_buf_matches(selected.buffer, selected.slice, "selected", err)) return fail();
    F11KBindingToken generation = kInvalidF11KBindingToken;
    for (uint32_t i = 0; i < count; ++i) {
        F11KBindingToken token;
        if (!impl_->check_gemv(jobs[i], bufs, {F11DecodeKind::kDec4Words, 0}, nullptr, err, &token)) return fail();
        if (i && generation != token) {
            err = {"f11_binding", "expert changed during wide F11 encode"};
            return fail();
        }
        generation = token;
    }
    id<MTLComputePipelineState> pso = nil;
    {
        std::lock_guard<std::mutex> lock(impl_->library_mu);
        auto lib = impl_->libraries.find(kWideF11Library);
        if (lib != impl_->libraries.end()) {
            auto fn = lib->second.pipelines.find(kWideF11Function);
            if (fn != lib->second.pipelines.end()) pso = fn->second;
        }
    }
    if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < plan.grid.threads_per_group) {
        err = {"kernel_function", "missing or incompatible qw_wide_f11 pipeline"};
        return fail();
    }
    // Reserve before encoding, so a failed allocation cannot leave a GPU
    // operation without its binding token or any of the per-rank ranges.
    b->f11_bindings.push_back({bufs.weights->impl_->f11_k_bindings, v.weights.offset_bytes, generation});
    append_recent_uses(b->uses, plan.uses, plan.used);
    auto &state = b->enc_state;
    state.prepare_wave(b->enc, plan.uses, plan.used);
    state.set_pso(b->enc, pso);
    state.set_buf(b->enc, 0, bufs.weights->impl_->mtl_buf, v.weights.offset_bytes);
    state.set_buf(b->enc, 1, bufs.exceptions->impl_->mtl_buf, v.exceptions.offset_bytes);
    state.set_buf(b->enc, 2, bufs.input->impl_->mtl_buf);
    state.set_buf(b->enc, 3, v.output_flags & kOutputBf16 ? bufs.output_bf16->impl_->mtl_buf : impl_->dummy_buf);
    state.set_buf(b->enc, 4, v.output_flags & kOutputF32 ? bufs.output_f32->impl_->mtl_buf : impl_->dummy_buf);
    state.set_buf(b->enc, 5, selected.buffer->impl_->mtl_buf, selected.slice.offset_bytes);
    state.set_bytes(b->enc, 6, &plan.params, sizeof plan.params);
    [b->enc dispatchThreadgroups:MTLSizeMake(plan.grid.groups, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(plan.grid.threads_per_group, 1, 1)];
    ++b->dispatches;
    return true;
}

}  // namespace stbl::metal::compute
