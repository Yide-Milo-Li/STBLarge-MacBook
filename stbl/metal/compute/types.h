#pragma once

#include <stdint.h>

#include <string>

namespace stbl::metal::compute {

struct ComputeError {
    std::string field;
    std::string message;

    bool ok() const { return message.empty(); }

    std::string format() const {
        if (message.empty()) return "";
        if (field.empty()) return message;
        return "[" + field + "]: " + message;
    }
};

using BufferId = uint64_t;
constexpr BufferId kInvalidBufferId = 0;

struct BufferSlice {
    BufferId buffer_id = kInvalidBufferId;
    uint64_t buffer_bytes = 0;
    uint64_t offset_bytes = 0;
    uint64_t length_bytes = 0;
};

enum class WeightLayout : uint8_t {
    kBf16RowMajor = 0,
    kF11K = 1,
    kF11W = 2,
    kF11KTail = 3,
};

inline const char *weight_layout_name(WeightLayout layout) {
    switch (layout) {
        case WeightLayout::kBf16RowMajor: return "bf16_row_major";
        case WeightLayout::kF11K: return "f11_k";
        case WeightLayout::kF11W: return "f11_w";
        case WeightLayout::kF11KTail: return "f11_k_tail";
    }
    return "unknown";
}

enum class ExceptionBindingMode : uint8_t {
    kNone = 0,
    kGlobalList = 1,
    kBoundedWindow = 2,
};

inline const char *exception_binding_mode_name(ExceptionBindingMode mode) {
    switch (mode) {
        case ExceptionBindingMode::kNone: return "none";
        case ExceptionBindingMode::kGlobalList: return "global_list";
        case ExceptionBindingMode::kBoundedWindow: return "bounded_window";
    }
    return "unknown";
}

enum OutputFlags : uint32_t {
    kOutputBf16 = 1u << 0,
    kOutputF32 = 1u << 1,
    kOutputAuxF32 = 1u << 2,
    // F11 GEMV only: write one word per 4-row SIMD-group saying which exception path ran.
    kOutputPathStats = 1u << 3,
    // Weighted sum only: write each term as it is added, after its rounding to BF16.
    kOutputTerms = 1u << 4,
    // Combine only: write the shared expert's output after its gate, before the routed sum is
    // added.
    kOutputGated = 1u << 5,
};

// How an F11 GEMV kernel turns one thread's four packed values of a block into BF16 words.
enum class F11DecodeKind : uint8_t {
    kScalar = 0,     // one value at a time, a branch per exception, one exception byte per read
    kDec4Bytes = 1,  // four values at once without branches, exception bytes read one by one
    kDec4Words = 2,  // four values at once without branches, exception bytes from two aligned words
};

inline const char *f11_decode_kind_name(F11DecodeKind kind) {
    switch (kind) {
        case F11DecodeKind::kScalar: return "scalar";
        case F11DecodeKind::kDec4Bytes: return "dec4b";
        case F11DecodeKind::kDec4Words: return "dec4w";
    }
    return "unknown";
}

// One F11 GEMV kernel. stage_words is the number of 32-bit exception words a SIMD-group may
// copy into threadgroup memory before its rows start; a group that needs more reads the bound
// exception buffer directly instead. 0 means no staging: every group reads the buffer directly.
struct F11GemvVariant {
    F11DecodeKind decode = F11DecodeKind::kScalar;
    uint32_t stage_words = 256;
};

// The Phase 0 kernel's choices, kept as the control every other variant is compared with.
constexpr F11GemvVariant kF11ControlVariant{F11DecodeKind::kScalar, 256u};

constexpr uint32_t kF11StageWordChoices[] = {0u, 32u, 64u, 96u, 128u, 256u};
constexpr F11DecodeKind kF11DecodeKinds[] = {
    F11DecodeKind::kScalar, F11DecodeKind::kDec4Bytes, F11DecodeKind::kDec4Words};

inline bool f11_gemv_variant_supported(const F11GemvVariant &v) {
    bool decode_ok = false;
    for (F11DecodeKind d : kF11DecodeKinds) decode_ok = decode_ok || (d == v.decode);
    bool stage_ok = false;
    for (uint32_t s : kF11StageWordChoices) stage_ok = stage_ok || (s == v.stage_words);
    return decode_ok && stage_ok;
}

// Also the suffix of the variant's kernel name: gemv_f11_k_<name>_view.
inline std::string f11_gemv_variant_name(const F11GemvVariant &v) {
    return std::string(f11_decode_kind_name(v.decode)) + "_s" + std::to_string(v.stage_words);
}

// The word a kernel writes per 4-row SIMD-group under kOutputPathStats: the exception words the
// group needs (see f11_k_group_stage_words) in the low 31 bits, and this bit when the group
// read the bound exception buffer directly instead of its staged copy.
constexpr uint32_t kF11PathDirectBit = 0x80000000u;

inline uint32_t f11_k_path_word(uint32_t group_words, uint32_t stage_words) {
    const bool staged = stage_words != 0u && group_words <= stage_words;
    return group_words | (staged ? 0u : kF11PathDirectBit);
}

// docs/metal/numerical-contract.md applies to all compute views. Metal arithmetic may
// treat FP32 subnormal operands (DAZ) or results (FTZ) as signed zero. Decode preserves
// every BF16 bit, and same-device F11 vs. BF16 comparisons remain bitwise exact.
struct ProjectionView {
    uint32_t route_rank = 0;
    uint32_t expert_id = 0;
    uint32_t physical_slot = 0;
    int32_t rows = 0;
    int32_t k = 0;
    WeightLayout layout = WeightLayout::kBf16RowMajor;
    BufferSlice weights;
    ExceptionBindingMode exception_mode = ExceptionBindingMode::kNone;
    BufferSlice exceptions;
    uint64_t exception_base = 0;
    uint64_t exception_length = 0;
    BufferSlice input;
    uint64_t input_stride_elems = 0;
    BufferSlice output_bf16;
    BufferSlice output_f32;
    uint64_t output_stride_elems = 0;
    uint32_t output_flags = kOutputBf16;
};

// A packed F11 K block inside one weight buffer, tied to the range of the exception list its
// row records were checked against. Dispatch accepts an F11 view only when it names the same
// offset, shape and exception range as a binding recorded for its weight buffer.
struct F11KBinding {
    uint64_t offset_bytes = 0;
    int32_t rows = 0;
    int32_t k = 0;
    uint64_t exception_base = 0;
    uint64_t exception_length = 0;
};

// How much of a packed F11 K block is read before its binding is recorded.
enum class F11KBlockCheck : uint8_t {
    // Shape, bounds, the row records chained over exactly the exception range, and the exception
    // codes of every row counted against its record: O(rows * k) over the block's bytes.
    kFullScan = 0,
    // The same without the count of the codes: O(rows). For a block whose bytes the caller has
    // matched (CRC32C) against a store that was verified when it was converted and sampled when
    // it was opened, which is how the CUDA engine streams experts. Such a block can only disagree
    // with its records if the store itself is wrong; a kernel then reads exception bytes past the
    // block's range, at most f11_k_records_overrun_bytes(k) of them, and its output is wrong.
    kRecords = 1,
};

inline const char *f11_k_block_check_name(F11KBlockCheck check) {
    switch (check) {
        case F11KBlockCheck::kFullScan: return "full_scan";
        case F11KBlockCheck::kRecords: return "records";
    }
    return "unknown";
}

// The bytes past the end of its exception range that a kernel can read from a block bound with
// kRecords: one thread decodes k / 8 values of a row, each of which may claim an exception byte,
// and the dec4 kernels read two aligned words from the cursor's word. A view of such a block must
// keep that many bytes of its exception slice readable after the range.
constexpr uint64_t f11_k_records_overrun_bytes(int32_t k) {
    return (k > 0 ? static_cast<uint64_t>(k) / 8ull : 0ull) + 8ull;
}

struct DecodeView {
    int32_t rows = 0;
    int32_t k = 0;
    BufferSlice weights;
    ExceptionBindingMode exception_mode = ExceptionBindingMode::kGlobalList;
    BufferSlice exceptions;
    uint64_t exception_base = 0;
    uint64_t exception_length = 0;
    BufferSlice output_bf16;
};

struct SwiGluView {
    int32_t inter = 0;
    BufferSlice gate_up_bf16;
    BufferSlice mid_bf16;
    BufferSlice mid_f32;
    BufferSlice silu_f32;
    uint32_t output_flags = kOutputBf16;
    // `count` gate/up vectors in one dispatch. Vector i starts gate_up_stride_elems BF16 words
    // after vector i - 1 and its outputs mid_stride_elems elements after the previous ones, in
    // each output slice. A stride of 0 packs them back to back (2 * inter and inter).
    uint32_t count = 1;
    uint64_t gate_up_stride_elems = 0;
    uint64_t mid_stride_elems = 0;
};

constexpr uint32_t kMaxWeightedSumTerms = 8;
// FP32 accumulators of the weighted sum: term t is added to accumulator t % kWeightedSumLanes.
constexpr uint32_t kWeightedSumLanes = 4;

// The routed experts' sum of Qwen4 (stbl/ops/moe_sum_w.cu with BF16 terms). With B rounding to
// BF16, for every element d:
//   term[t][d] = B(input[t][d] * B(weights[t]))        t = 0 .. count - 1, in this order
//   a[t % 4]  += term[t][d]                            four FP32 accumulators, each from +0.0
//   sum[d]     = B(((a[0] + a[1]) + a[2]) + a[3])
// The ordered host reference agrees bit for bit when inputs, rounded weights, products
// and all sums are normal FP32 values or exact zeros. See weighted_sum_bf16_ref.
struct WeightedSumView {
    int32_t dim = 0;
    uint32_t count = 0;
    float weights[kMaxWeightedSumTerms] = {};
    // Input t starts input_stride_elems BF16 words after input t - 1 (0: dim).
    BufferSlice inputs_bf16;
    uint64_t input_stride_elems = 0;
    BufferSlice sum_bf16;    // kOutputBf16
    BufferSlice sum_f32;     // kOutputF32: the sum before its rounding
    BufferSlice terms_bf16;  // kOutputTerms: term t at terms_stride_elems * t (0: dim)
    uint64_t terms_stride_elems = 0;
    uint32_t output_flags = kOutputBf16;
};

// The end of a Qwen4 MoE sublayer: the shared expert's output times its gate, then the routed
// sum (shared_gate_val in stbl/models/qwen4_exp/kq_dense_dev.cuh, and the shared add of
// stbl/ops/moe_sum_w.cu). With B rounding to BF16 and s one BF16 value, for every element d:
//   sig      = 1 / (1 + exp(-s))                       FP32, the same for every d
//   gated[d] = B(B(sig) * shared[d])
//   out[d]   = B(routed[d] + gated[d])
// B(+0.0 + x) is not x for x = -0.0, so gated is an output of its own and not out with a zero
// routed input.
struct CombineView {
    int32_t dim = 0;
    BufferSlice gate_bf16;    // s: one BF16 word
    BufferSlice shared_bf16;  // dim words
    BufferSlice routed_bf16;  // dim words; read only under kOutputBf16
    BufferSlice out_bf16;     // kOutputBf16
    BufferSlice gated_bf16;   // kOutputGated
    BufferSlice sig_f32;      // kOutputAuxF32: sig before its rounding, one value
    uint32_t output_flags = kOutputBf16;
};

// Wall and GPU time of one command buffer holding `dispatches` dispatches.
struct GemvTiming {
    uint32_t dispatches = 0;
    double gpu_seconds = 0.0;   // GPUEndTime - GPUStartTime of the command buffer
    double wall_seconds = 0.0;  // commit to completion, as the caller waits for it
    double encode_seconds = 0.0;  // time_gemv_batch only, from validation through endEncoding
};

struct CompilerSettings {
    std::string language_version;
    std::string math_mode;
    std::string math_floating_point_functions;
    bool fast_math_enabled = false;
    std::string kernel_sha256;
    std::string phase0_kernel_sha256;
};

struct DeviceCapabilities {
    std::string name;
    uint32_t thread_execution_width = 0;
    uint32_t max_total_threads_per_threadgroup = 0;
    uint64_t max_threadgroup_memory_bytes = 0;
    uint64_t max_buffer_length_bytes = 0;
    bool has_unified_memory = false;
};

struct FailureDetail {
    std::string group;
    uint32_t layer = 0;
    uint32_t expert = 0;
    uint32_t rank = 0;
    uint32_t projection = 0;
    std::string stage;
    uint64_t index = 0;
    uint32_t expected_bits = 0;
    uint32_t actual_bits = 0;
    std::string message;
};

// Fused and GPU-routed execution.
struct RouteResultDevice {
    uint32_t expert_ids[8] = {};
    uint32_t slot_indices[8] = {};
    float weights[8] = {};
    uint32_t top_k = 0;
    uint32_t pad[3] = {};
};
static_assert(sizeof(RouteResultDevice) == 112, "RouteResultDevice layout");

struct RouteSelectView {
    uint32_t num_experts = 0;
    uint32_t top_k = 0;
    uint32_t cols = 1;
    BufferSlice logits_bf16;
    uint64_t logits_col_stride_bytes = 0;
    const uint32_t *slot_table = nullptr;  // num_experts entries copied at encode time
    BufferSlice routes_out;   // cols * sizeof(RouteResultDevice)
    uint64_t out_col_stride_bytes = sizeof(RouteResultDevice);
};

struct RoutedGemvView {
    int32_t rows = 0;
    int32_t k = 0;
    uint32_t top_k = 0;
    uint32_t output_flags = kOutputBf16;
    WeightLayout layout = WeightLayout::kF11K;
    const ProjectionView *slots = nullptr;  // per-slot expert ID, weight slice and exception binding
    uint32_t slot_count = 0;
    BufferSlice exceptions;       // bounded/global F11 exceptions (when layout == kF11K)
    BufferSlice input;
    uint64_t x_rank_stride_bytes = 0;
    BufferSlice output_bf16;
    uint64_t y16_rank_stride_bytes = 0;
    BufferSlice output_f32;
    uint64_t y32_rank_stride_bytes = 0;
    BufferSlice routes;           // RouteResultDevice written earlier in batch
};

struct WeightedSumCombineView {
    int32_t dim = 0;
    uint32_t count = 0;
    uint32_t output_flags = kOutputBf16;  // kOutputBf16; bit 6 (64) writes routed_bf16
    bool use_device_routes = false;
    BufferSlice inputs_bf16;
    uint64_t input_stride_elems = 0;
    BufferSlice gate_bf16;
    BufferSlice shared_bf16;
    BufferSlice out_bf16;
    BufferSlice routed_bf16;
    BufferSlice routes;  // when use_device_routes == true
    float weights[kMaxWeightedSumTerms] = {};
};

struct F11WView {
    int32_t rows = 0;
    int32_t k = 0;
    uint32_t output_flags = kOutputBf16;
    BufferSlice block;  // dense + rec_w + esc + slack
    BufferSlice input;
    BufferSlice output_bf16;
    BufferSlice output_f32;
};

// Width one uses the single-column path. Older throughput shaders expose
// the powers of two, optionally with 6, 12 and 24.
inline constexpr uint32_t kGemvMcWidths[] = {2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32};

inline constexpr bool is_fine_mc_width(uint32_t nc) {
    return nc == 10 || nc == 14 || nc == 20 || nc == 28;
}

struct GemvMcView {
    ProjectionView base;  // single-column descriptor; input/output slices must span all nc columns
    uint32_t nc = 1;
    uint64_t x_col_stride_bytes = 0;
    uint64_t y16_col_stride_bytes = 0;
    uint64_t y32_col_stride_bytes = 0;
};

struct GemvBatchMcView {
    uint32_t nc = 1;
    uint32_t count = 0;
    int32_t rows = 0;
    int32_t k = 0;
    uint32_t output_flags = kOutputBf16;
    WeightLayout layout = WeightLayout::kF11K;
    BufferSlice exceptions;  // shared across slots when kF11K
    const ProjectionView *slots = nullptr;  // count entries
    uint64_t x_col_stride_bytes = 0;
    uint64_t y16_col_stride_bytes = 0;
    uint64_t y32_col_stride_bytes = 0;
};

struct WeightedSumCombineMcView {
    int32_t dim = 0;
    uint32_t count = 0;
    uint32_t nc = 1;
    uint32_t output_flags = kOutputBf16;
    bool use_device_routes = false;
    BufferSlice inputs_bf16;
    uint64_t in_rank_stride_bytes = 0;
    uint64_t in_col_stride_bytes = 0;
    BufferSlice gate_bf16;
    uint64_t gate_col_stride_bytes = 0;
    BufferSlice shared_bf16;
    uint64_t shared_col_stride_bytes = 0;
    BufferSlice out_bf16;
    uint64_t out_col_stride_bytes = 0;
    BufferSlice routed_bf16;
    uint64_t routed_col_stride_bytes = 0;
    BufferSlice routes;
    uint64_t routes_col_stride_bytes = 0;
    // Nonzero for expert-major storage. Each slot_indices[t] then names a row
    // in this many packed rows, with in_col_stride_bytes between rows.
    uint32_t gather_rows = 0;
    float weights[kMaxWeightedSumTerms] = {};
};

}  // namespace stbl::metal::compute
