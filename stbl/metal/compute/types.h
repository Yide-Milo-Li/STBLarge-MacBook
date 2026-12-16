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
};

// How an F11 GEMV kernel turns one thread's four packed values of a block into BF16 words.
enum class F11DecodeKind : uint8_t {
    kScalar = 0,     // one value at a time, a branch per exception, one exception byte per read
    kDec4Bytes = 1,  // four values at once without branches, exception bytes read one by one
    kDec4Words = 2,  // four values at once without branches, exception bytes from two aligned words
    // As kDec4Words, with fewer loads of those two words:
    kDec4Cached = 3,  // kept in registers, loaded again only when the cursor enters another word
    kDec4Lazy = 4,    // loaded only for a block of four values that holds an exception
};

inline const char *f11_decode_kind_name(F11DecodeKind kind) {
    switch (kind) {
        case F11DecodeKind::kScalar: return "scalar";
        case F11DecodeKind::kDec4Bytes: return "dec4b";
        case F11DecodeKind::kDec4Words: return "dec4w";
        case F11DecodeKind::kDec4Cached: return "dec4c";
        case F11DecodeKind::kDec4Lazy: return "dec4l";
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
    F11DecodeKind::kScalar, F11DecodeKind::kDec4Bytes, F11DecodeKind::kDec4Words,
    F11DecodeKind::kDec4Cached, F11DecodeKind::kDec4Lazy};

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
};

// Wall and GPU time of one command buffer holding `dispatches` GEMV dispatches.
struct GemvTiming {
    uint32_t dispatches = 0;
    double gpu_seconds = 0.0;   // GPUEndTime - GPUStartTime of the command buffer
    double wall_seconds = 0.0;  // commit to completion, as the caller waits for it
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

}  // namespace stbl::metal::compute
