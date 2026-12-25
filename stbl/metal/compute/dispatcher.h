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

// Arguments occupy consecutive Metal buffer slots. A writable slice covers both
// reads and writes for an in-place kernel. Separate arguments may only alias for reads.
struct KernelBuffer {
    const DeviceBuffer *buffer;
    BufferSlice slice;
    bool write;
};

struct KernelGrid {
    uint32_t groups;
    uint32_t threads_per_group;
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

struct WeightedSumBuffers {
    const DeviceBuffer *inputs_bf16 = nullptr;
    const DeviceBuffer *sum_bf16 = nullptr;
    const DeviceBuffer *sum_f32 = nullptr;
    const DeviceBuffer *terms_bf16 = nullptr;
};

struct CombineBuffers {
    const DeviceBuffer *gate_bf16 = nullptr;
    const DeviceBuffer *shared_bf16 = nullptr;
    const DeviceBuffer *routed_bf16 = nullptr;
    const DeviceBuffer *out_bf16 = nullptr;
    const DeviceBuffer *gated_bf16 = nullptr;
    const DeviceBuffer *sig_f32 = nullptr;
};

struct RouteSelectBuffers {
    const DeviceBuffer *logits_bf16 = nullptr;
    const DeviceBuffer *routes_out = nullptr;
};

// Optional, caller-owned cache for one stable resident projection. Serialize
// access to a cache. The read reservation covers the whole span of the slots,
// including gaps. Do not use it for an evicting pool.
class RoutedWeightCache {
public:
    uint64_t hits() const { return hits_; }

private:
    friend class Dispatcher;
    struct Entry;
    std::shared_ptr<const Entry> entry_;
    uint64_t hits_ = 0;
};

struct RoutedGemvBuffers {
    const DeviceBuffer *weights = nullptr;
    const DeviceBuffer *exceptions = nullptr;
    const DeviceBuffer *input = nullptr;
    const DeviceBuffer *output_bf16 = nullptr;
    const DeviceBuffer *output_f32 = nullptr;
    const DeviceBuffer *routes = nullptr;
    RoutedWeightCache *cache = nullptr;
};

struct WeightedSumCombineBuffers {
    const DeviceBuffer *inputs_bf16 = nullptr;
    const DeviceBuffer *gate_bf16 = nullptr;
    const DeviceBuffer *shared_bf16 = nullptr;
    const DeviceBuffer *out_bf16 = nullptr;
    const DeviceBuffer *routed_bf16 = nullptr;
    const DeviceBuffer *routes = nullptr;
};

struct F11WBuffers {
    const DeviceBuffer *block = nullptr;
    const DeviceBuffer *input = nullptr;
    const DeviceBuffer *output_bf16 = nullptr;
    const DeviceBuffer *output_f32 = nullptr;
};

// One command buffer that the caller owns: Dispatcher::begin_batch opens it, the encode_* calls
// preserve dependency order and may overlap disjoint dispatches. commit() submits without waiting
// and wait() blocks until it has completed. Between commit() and wait() the submission is in
// flight: every DeviceBuffer it uses must stay alive, and nothing else may write a range it
// reads or read or write a range it writes. commit(), synchronous run_* / time_gemv_batch calls,
// and bind_f11_k_block() enforce that rule against submissions in flight; host code touching
// those bytes is the caller's to avoid.
// A batch belongs to the Dispatcher that opened it and must not outlive it; another Dispatcher
// refuses encode, commit and wait calls on it. Destroying a committed batch waits for it.
// A single CommandBatch instance is not thread-safe: callers must not invoke begin_batch,
// encode_*, commit, wait, dispatches, in_flight, move, or destroy on the same CommandBatch
// concurrently.
class CommandBatch {
public:
    CommandBatch();
    ~CommandBatch();

    CommandBatch(CommandBatch &&other) noexcept;
    CommandBatch &operator=(CommandBatch &&other) noexcept;

    CommandBatch(const CommandBatch &) = delete;
    CommandBatch &operator=(const CommandBatch &) = delete;

    uint32_t dispatches() const;
    bool in_flight() const;

private:
    friend class Dispatcher;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Thread safety: Dispatcher serializes submission numbering, its in-flight ledger, and F11
// binding table mutations internally (the lock is never held across GPU waits or full F11 block
// scans), so concurrent calls on one Dispatcher using distinct CommandBatch instances and
// non-conflicting buffer ranges are synchronized. Caller responsibilities:
//   - Serialize DeviceBuffer moves, destruction, and reallocation (alloc_shared into the same
//     object) against every concurrent Dispatcher call referencing that DeviceBuffer.
//   - Synchronize host CPU reads/writes on DeviceBuffer::contents() against in-flight GPU work
//     and bind_f11_k_block().
//   - When rewriting a packed F11 weight block in place, do not submit commands relying on the
//     old binding until bind_f11_k_block() succeeds for the new bytes.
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
    bool has_resident_kernels() const;
    bool has_intermediate_mc_widths() const;  // 6, 12 and 24 columns
    bool has_fine_mc_widths() const;          // 10, 14, 20 and 28 columns
    bool has_f11_panels() const;
    // The BF16 panel shader also widens the multi-column descriptor table.
    bool has_bf16_panels() const;
    static constexpr uint32_t kMaxMcBatch = 32;
    bool has_phase0_controls() const;

    // Names are immutable once loaded. Auxiliary sources have independent hashes.
    bool load_library(const std::string &name, const std::string &path, ComputeError &err);
    std::string library_sha256(const std::string &name) const;

    // The caller checks the function ABI and declares the entire accessed range at
    // each slot. Optional inline parameters follow the last buffer and are copied.
    bool encode_kernel(CommandBatch &batch, const std::string &library, const std::string &function,
                       const KernelBuffer *buffers, size_t count, const void *params, size_t param_bytes,
                       KernelGrid grid, ComputeError &err) const;

    // Allocates a shared buffer owned by this Dispatcher; another Dispatcher refuses operations on it.
    bool alloc_shared(uint64_t bytes, DeviceBuffer &out, ComputeError &err) const;

    // Validates a packed F11 K block already copied into `weights` against its exception range
    // and records the binding on the buffer. Call once per block at load time. run_f11_decode
    // and F11 run_gemv reject any view whose offset, shape or exception range has no matching
    // binding, so a kernel never follows row records the view's range was not checked against.
    // Fails with field "in_flight" without dropping the existing binding if the block range is
    // currently in flight. Replacing or invalidating a binding invalidates any batch already
    // encoded against it. Bind again after rewriting the block's bytes.
    bool bind_f11_k_block(DeviceBuffer &weights, const F11KBinding &binding, ComputeError &err) const;

    // The same with the check named (F11KBlockCheck, types.h); the call above is kFullScan.
    // kRecords reads the row records only and is for a streamed block whose bytes the caller has
    // matched against the store's CRC32C. A view of a block bound that way is refused with field
    // "exceptions" unless its exception slice extends f11_k_records_overrun_bytes(k) past the
    // block's exception range, so a kernel that reads the bound exceptions directly stays inside
    // the slice whatever the block's codes say. A variant with stage_words > 0 would read past
    // its staged copy in that case; nothing here can bound that read.
    bool bind_f11_k_block(DeviceBuffer &weights,
                          const F11KBinding &binding,
                          F11KBlockCheck check,
                          ComputeError &err) const;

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
    bool run_weighted_sum(const WeightedSumView &view, const WeightedSumBuffers &bufs, ComputeError &err) const;
    bool run_combine(const CombineView &view, const CombineBuffers &bufs, ComputeError &err) const;

    // Caller-owned submissions (see CommandBatch). An encode_* call validates its view exactly
    // as the matching run_* call does and adds one dispatch; when it fails, the batch refuses
    // every later call, so a chain is never submitted with a link missing. A dispatch may read
    // what an earlier dispatch of the same batch wrote.
    bool begin_batch(CommandBatch &batch, ComputeError &err) const;
    bool encode_gemv(CommandBatch &batch,
                     const ProjectionView &view,
                     const ProjectionBuffers &bufs,
                     const F11GemvVariant &f11_variant,
                     ComputeError &err) const;
    // One bound F11 K projection, 2..8 independent input and output slices.
    // Unlike uniform tiles, each column may occupy a different route rank.
    // load_library refuses this name for a source without a usable gemv_f11_columns.
    static constexpr const char *kF11ColumnsLibrary = "f11_columns";
    bool encode_gemv_f11_columns(CommandBatch &batch, const ProjectionView *const *columns, uint32_t count,
                                 const ProjectionBuffers &bufs, ComputeError &err) const;
#ifdef STBL_WIDE_F11_EXPERIMENT
    // Standalone target only. Keep the binding token in the normal commit ledger.
    bool encode_wide_f11_group(CommandBatch &batch, const ProjectionView *jobs, uint32_t count,
                               const ProjectionBuffers &bufs, bool wide, KernelBuffer selected, ComputeError &err) const;
#endif
    bool encode_swiglu(CommandBatch &batch, const SwiGluView &view, const SwiGluBuffers &bufs, ComputeError &err) const;
    bool encode_weighted_sum(CommandBatch &batch,
                             const WeightedSumView &view,
                             const WeightedSumBuffers &bufs,
                             ComputeError &err) const;
    bool encode_combine(CommandBatch &batch, const CombineView &view, const CombineBuffers &bufs, ComputeError &err) const;

    // Fused and multi-column F11 projections use a fixed four-word decoder.
    // GPU-routed dispatch helpers. Missing or mismatched experts fail wait().
    // Packed W inputs must be validated resident blocks with f11::kSlack padding.
    bool encode_gemv_batch_fused(CommandBatch &batch,
                                 const ProjectionView *views,
                                 const ProjectionBuffers *bufs,
                                 size_t count,
                                 ComputeError &err) const;
    bool encode_route_select(CommandBatch &batch,
                             const RouteSelectView &view,
                             const RouteSelectBuffers &bufs,
                             ComputeError &err) const;
    bool encode_gemv_routed(CommandBatch &batch,
                            const RoutedGemvView &view,
                            const RoutedGemvBuffers &bufs,
                            ComputeError &err) const;
    bool encode_weighted_sum_combine(CommandBatch &batch,
                                     const WeightedSumCombineView &view,
                                     const WeightedSumCombineBuffers &bufs,
                                     ComputeError &err) const;
    bool encode_gemv_f11_w(CommandBatch &batch,
                           const F11WView &view,
                           const F11WBuffers &bufs,
                           ComputeError &err) const;

    // Multi-column GEMV reuses each decoded weight across columns of the same projection.
    bool encode_gemv_mc(CommandBatch &batch,
                        const GemvMcView &view,
                        const ProjectionBuffers &bufs,
                        ComputeError &err) const;
    // Multi-column tiles share up to kMaxMcBatch descriptors (8 on older shaders).
    // Width one keeps the fused 8-slot limit. With panels, pack one F11 or
    // BF16 matrix and 3..16 consecutive 32-column tiles.
    // Scratch holds (rows + nc) * k BF16 words and is overwritten on every call.
    static constexpr uint32_t kMaxPanelColumns = 512;
    bool encode_gemv_batch_mc(CommandBatch &batch,
                              const GemvBatchMcView &view,
                              const ProjectionBuffers *bufs,
                              ComputeError &err,
                              const DeviceBuffer *panels = nullptr) const;
    bool encode_weighted_sum_combine_mc(CommandBatch &batch,
                                        const WeightedSumCombineMcView &view,
                                        const WeightedSumCombineBuffers &bufs,
                                        ComputeError &err) const;

    // Submits the batch and returns at once. Fails with field "f11_binding" and invalidates the
    // batch if an encoded F11 block was replaced, invalidated or destroyed after encode. Fails
    // with field "in_flight", leaving the batch open for another commit, when it would write a
    // range a submission in flight uses or read one it writes.
    bool commit(CommandBatch &batch, ComputeError &err) const;
    // Blocks until the committed batch has completed. Wall time runs from commit(). Refuses
    // batches opened by another Dispatcher.
    bool wait(CommandBatch &batch, GemvTiming &timing, ComputeError &err) const;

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
