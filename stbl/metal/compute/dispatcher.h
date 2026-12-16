#pragma once

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>

#include "metal/compute/types.h"

namespace stbl::metal::compute {

class Dispatcher;

class DeviceBuffer {
public:
    DeviceBuffer();
    ~DeviceBuffer();

    DeviceBuffer(DeviceBuffer &&other) noexcept;
    DeviceBuffer &operator=(DeviceBuffer &&other) noexcept;

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    bool valid() const;
    BufferId id() const;
    uint64_t bytes() const;
    void *contents() const;
    BufferSlice slice(uint64_t offset_bytes, uint64_t length_bytes) const;

private:
    friend class Dispatcher;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct ProjectionBuffers {
    const DeviceBuffer *weights = nullptr;
    const DeviceBuffer *exceptions = nullptr;
    const DeviceBuffer *input = nullptr;
    const DeviceBuffer *output_bf16 = nullptr;
    const DeviceBuffer *output_f32 = nullptr;
};

struct DecodeBuffers {
    const DeviceBuffer *weights = nullptr;
    const DeviceBuffer *exceptions = nullptr;
    const DeviceBuffer *output_bf16 = nullptr;
};

struct SwiGluBuffers {
    const DeviceBuffer *gate_up_bf16 = nullptr;
    const DeviceBuffer *mid_bf16 = nullptr;
    const DeviceBuffer *mid_f32 = nullptr;
    const DeviceBuffer *silu_f32 = nullptr;
};

// Where an F11 GEMV dispatch writes its path words: one uint32 per 4-row SIMD-group, the
// exception words the group needs, with kF11PathDirectBit set when the group read the bound
// exception buffer directly instead of a staged copy.
struct PathStatsTarget {
    const DeviceBuffer *buffer = nullptr;
    BufferSlice slice;
};

class Dispatcher {
public:
    ~Dispatcher();

    Dispatcher(const Dispatcher &) = delete;
    Dispatcher &operator=(const Dispatcher &) = delete;

    static bool create(const std::string &kernels_path,
                       const std::string &phase0_kernels_path,
                       std::unique_ptr<Dispatcher> &out,
                       ComputeError &err);

    const DeviceCapabilities &device_caps() const;
    const CompilerSettings &compiler_settings() const;
    bool has_phase0_controls() const;

    bool alloc_shared(uint64_t bytes, DeviceBuffer &out, ComputeError &err) const;

    // Validates a packed F11 K block already copied into `weights` against its exception range
    // and records the binding on the buffer. Call once per block at load time. run_f11_decode
    // and F11 run_gemv reject any view whose offset, shape or exception range has no matching
    // binding, so a kernel never follows row records the view's range was not checked against.
    // Bind again after rewriting the block's bytes.
    bool bind_f11_k_block(DeviceBuffer &weights, const F11KBinding &binding, ComputeError &err) const;

    bool run_f11_decode(const DecodeView &view, const DecodeBuffers &bufs, ComputeError &err) const;

    // The same decode through the branchless four-value path of the dec4 GEMV variants.
    // `kind` is kDec4Bytes or kDec4Words.
    bool run_f11_decode_dec4(const DecodeView &view,
                             const DecodeBuffers &bufs,
                             F11DecodeKind kind,
                             ComputeError &err) const;

    // BF16 views, and F11 views on kF11ControlVariant.
    bool run_gemv(const ProjectionView &view, const ProjectionBuffers &bufs, ComputeError &err) const;

    // An F11 view on a named variant. With `stats` the kernel also reports, per SIMD-group,
    // the exception path it took; compare the words with check_f11_k_path_words.
    bool run_gemv_f11(const ProjectionView &view,
                      const ProjectionBuffers &bufs,
                      const F11GemvVariant &variant,
                      const PathStatsTarget *stats,
                      ComputeError &err) const;

    // Encodes `count` GEMV dispatches into one command buffer and times it from commit to
    // completion. F11 views run on f11_variant; BF16 views ignore it. Views are validated as a
    // batch before the clock starts, and no path words are written.
    bool time_gemv_batch(const ProjectionView *views,
                         const ProjectionBuffers *bufs,
                         size_t count,
                         const F11GemvVariant &f11_variant,
                         GemvTiming &timing,
                         ComputeError &err) const;
    bool run_swiglu(const SwiGluView &view, const SwiGluBuffers &bufs, ComputeError &err) const;

    // Unchanged Phase 0 kernel controls.
    bool run_phase0_f11_decode(const DeviceBuffer &rebased_w,
                               const DeviceBuffer &exc,
                               const DeviceBuffer &out_bf16,
                               int32_t rows,
                               int32_t k,
                               uint64_t exc_bytes,
                               ComputeError &err) const;

    bool run_phase0_gemv_bf16(const DeviceBuffer &w_bf16,
                              const DeviceBuffer &x_f32,
                              const DeviceBuffer &y_f32,
                              int32_t rows,
                              int32_t k,
                              ComputeError &err) const;

    bool run_phase0_gemv_f11(const DeviceBuffer &w_f11,
                             const DeviceBuffer &exc,
                             const DeviceBuffer &x_f32,
                             const DeviceBuffer &y_f32,
                             int32_t rows,
                             int32_t k,
                             uint64_t exc_bytes,
                             ComputeError &err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit Dispatcher(std::unique_ptr<Impl> impl);

    bool run_gemv_f11_or_bf16(const ProjectionView &view,
                              const ProjectionBuffers &bufs,
                              const F11GemvVariant &f11_variant,
                              const PathStatsTarget *stats,
                              ComputeError &err) const;
};

}  // namespace stbl::metal::compute
