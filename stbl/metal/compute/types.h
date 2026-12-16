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
};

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
