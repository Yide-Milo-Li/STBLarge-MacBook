#pragma once

#include <stdint.h>

#include <string>
#include <vector>

#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "metal/weights/store.h"

namespace stbl::models::qwen4_moe::metal {

constexpr int32_t kQwen4HiddenSize = 2048;
constexpr int32_t kQwen4MoeInter = 512;
constexpr int32_t kQwen4GateUpRows = 1024;
constexpr int32_t kQwen4DownRows = 2048;
constexpr uint64_t kQwen4SlotBytes = 4374528ull;

struct ValidatedExpertSlot {
    stbl::metal::weights::ExpertDescriptor desc;
    std::vector<uint8_t> slot_packed;          // Unmodified packed slot bytes
    std::vector<uint8_t> combined_exceptions;  // Contiguous exception window for the slot
    std::vector<std::vector<uint16_t>> source_bf16;
    std::vector<std::vector<uint16_t>> cpu_decoded_bf16;
    uint32_t nonfinite_weight_count = 0;
};

struct SourceGateCheckResult {
    std::string router_tensor;
    std::string router_shard;
    int32_t router_rows = 0;
    int32_t router_k = 0;
    uint64_t router_bytes = 0;
    uint32_t router_nonfinite = 0;

    std::string shared_gate_tensor;
    std::string shared_gate_shard;
    int32_t shared_gate_rows = 0;
    int32_t shared_gate_k = 0;
    uint64_t shared_gate_bytes = 0;
    uint32_t shared_gate_nonfinite = 0;
};

// One F11 GEMV kernel variant on one projection: its outputs against the Metal BF16 GEMV, and
// the exception path each SIMD-group reported against the path its row records predict.
struct F11VariantParity {
    stbl::metal::compute::F11GemvVariant variant;
    uint64_t bounded_f32_diffs = 0;
    uint64_t bounded_bf16_diffs = 0;
    stbl::metal::compute::F11PathCheck bounded_path;
    // The global_* members are meaningful only when ran_global_exc is set.
    bool ran_global_exc = false;
    uint64_t global_f32_diffs = 0;
    uint64_t global_bf16_diffs = 0;
    stbl::metal::compute::F11PathCheck global_path;
};

struct ProjectionParityTrace {
    std::string tensor_name;
    uint32_t projection_index = 0;
    int32_t rows = 0;
    int32_t k = 0;
    uint64_t packed_bytes = 0;
    uint64_t exception_base = 0;
    uint64_t exception_length = 0;
    // Bounded window, control kernel: SIMD-groups the row records predict to read the bound
    // exception buffer directly. control_bounded_path holds what the kernel reported.
    uint32_t fallback_groups = 0;
    uint32_t total_groups = 0;
    stbl::metal::compute::F11PathCheck control_bounded_path;
    stbl::metal::compute::F11PathCheck control_global_path;  // needs ran_global_exc
    // Every variant other than the control, in kF11DecodeKinds x kF11StageWordChoices order.
    std::vector<F11VariantParity> variants;

    // Which optional comparisons ran. A counter below is meaningful only when its comparison
    // ran: decode_* need ran_decode_checks, *_global_* need ran_global_exc, phase0_* and
    // decode_phase0_* need ran_phase0_controls.
    bool ran_decode_checks = false;
    bool ran_global_exc = false;
    bool ran_phase0_controls = false;

    uint64_t decode_bounded_word_diffs = 0;
    uint64_t decode_global_word_diffs = 0;
    uint64_t decode_phase0_word_diffs = 0;

    uint64_t bf16_vs_ref_f32_diffs = 0;
    uint64_t bf16_vs_ref_bf16_diffs = 0;
    uint64_t f11_bounded_vs_bf16_f32_diffs = 0;
    uint64_t f11_bounded_vs_bf16_bf16_diffs = 0;
    uint64_t f11_global_vs_bf16_f32_diffs = 0;
    uint64_t f11_global_vs_bf16_bf16_diffs = 0;
    uint64_t phase0_bf16_vs_view_f32_diffs = 0;
    uint64_t phase0_f11_vs_bf16_f32_diffs = 0;

    uint32_t nonfinite_count = 0;
    bool slot_bytes_unchanged = false;
    stbl::metal::compute::Fp64Diagnostic fp64_diag;
    std::vector<uint32_t> sample_f32_bits;
    std::vector<uint16_t> sample_bf16_words;
};

struct SwiGluParityTrace {
    int32_t inter = 0;
    uint32_t silu_max_ulp_vs_host = 0;
    double silu_max_abs_err_vs_fp64 = 0.0;
    uint64_t mid_f32_diffs_vs_host = 0;
    uint64_t mid_bf16_diffs_vs_host = 0;
    uint64_t mid_f32_diffs_f11_vs_bf16 = 0;
    uint64_t mid_bf16_diffs_f11_vs_bf16 = 0;
    uint64_t silu_f32_diffs_f11_vs_bf16 = 0;
    // The *_global_* counters are meaningful only when ran_global_exc is set.
    bool ran_global_exc = false;
    uint64_t mid_f32_diffs_f11_global_vs_bf16 = 0;
    uint64_t mid_bf16_diffs_f11_global_vs_bf16 = 0;
    uint64_t silu_f32_diffs_f11_global_vs_bf16 = 0;
    uint32_t nonfinite_count = 0;

    std::vector<uint16_t> sample_gate_bf16_words;
    std::vector<uint16_t> sample_up_bf16_words;
    std::vector<uint32_t> sample_silu_f32_bits;
    std::vector<uint32_t> sample_mid_f32_bits;
    std::vector<uint16_t> sample_mid_bf16_words;
};

// Test hook for run_single_expert_parity: XORs one FP32 word of a GPU output after its dispatch
// and before the comparisons, to show that the stage's comparison catches a one-bit difference.
enum class ParityFaultStage : uint8_t {
    kNone = 0,
    kSwiGluMidF32F11Bounded,
    kSwiGluSiluF32F11Bounded,
    kSwiGluMidF32F11Global,
    kSwiGluSiluF32F11Global,
    // The BF16 path's SiLU, which is also compared with the host by distance (kExpMaxUlp).
    kSwiGluSiluF32Bf16,
};

struct ParityFault {
    ParityFaultStage stage = ParityFaultStage::kNone;
    uint64_t index = 0;
    uint32_t xor_bits = 1u;
};

struct SingleExpertRunResult {
    std::string group;
    uint32_t layer = 0;
    uint32_t expert = 0;
    bool has_global_exc = false;
    bool ran_phase0_controls = false;
    bool passed = false;

    ProjectionParityTrace standalone_gate_up;
    ProjectionParityTrace standalone_down;
    ProjectionParityTrace chained_gate_up;
    SwiGluParityTrace chained_swiglu;
    ProjectionParityTrace chained_down;

    std::vector<uint32_t> chained_gate_sample_f32_bits;
    std::vector<uint16_t> chained_gate_sample_bf16;
    std::vector<uint32_t> chained_up_sample_f32_bits;
    std::vector<uint16_t> chained_up_sample_bf16;

    std::vector<stbl::metal::compute::FailureDetail> failures;
};

bool load_and_validate_expert_slot(const stbl::metal::weights::WeightStore &store,
                                   stbl::metal::weights::ExpertGroup group,
                                   uint32_t group_layer,
                                   uint32_t expert,
                                   uint64_t expected_slot_bytes,
                                   bool require_finite_weights,
                                   ValidatedExpertSlot &out,
                                   stbl::metal::compute::ComputeError &err);

bool validate_qwen4_source_gates(const stbl::metal::weights::WeightStore &store,
                                uint32_t layer,
                                SourceGateCheckResult &out,
                                stbl::metal::compute::ComputeError &err);

// Fails with an error, rather than skipping, when run_phase0_controls is set and the dispatcher
// has no Phase 0 kernels.
bool run_single_expert_parity(const stbl::metal::compute::Dispatcher &dispatcher,
                              const ValidatedExpertSlot &slot,
                              const stbl::metal::compute::DeviceBuffer *global_exc_buf,
                              const std::vector<uint16_t> &x_ffn_bf16,
                              const std::vector<uint16_t> &x_down_indep_bf16,
                              bool run_phase0_controls,
                              bool require_finite_outputs,
                              SingleExpertRunResult &out,
                              stbl::metal::compute::ComputeError &err,
                              const ParityFault *fault = nullptr);

}  // namespace stbl::models::qwen4_moe::metal
