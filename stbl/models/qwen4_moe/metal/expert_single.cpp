#include "models/qwen4_moe/metal/expert_single.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "core/f11_format.h"
#include "metal/compute/validate.h"
#include "safetensors.h"

namespace stbl::models::qwen4_moe::metal {

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::weights;

constexpr size_t kSampleCount = 4;
constexpr size_t kMaxFailures = 64;

bool set_err(ComputeError &err, const char *field, const std::string &msg) {
    err.field = field ? field : "";
    err.message = msg;
    return false;
}

void push_failure(SingleExpertRunResult &out,
                  const std::string &group,
                  uint32_t layer,
                  uint32_t expert,
                  uint32_t projection,
                  const std::string &stage,
                  uint64_t index,
                  uint32_t expected_bits,
                  uint32_t actual_bits,
                  const std::string &msg) {
    if (out.failures.size() >= kMaxFailures) return;
    stbl::metal::compute::FailureDetail f;
    f.group = group;
    f.layer = layer;
    f.expert = expert;
    f.rank = 0;
    f.projection = projection;
    f.stage = stage;
    f.index = index;
    f.expected_bits = expected_bits;
    f.actual_bits = actual_bits;
    f.message = msg;
    out.failures.push_back(std::move(f));
}

uint64_t count_u16_diffs(const uint16_t *expected,
                         const uint16_t *actual,
                         size_t n,
                         uint64_t &first_idx,
                         uint16_t &exp_bits,
                         uint16_t &act_bits) {
    uint64_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (expected[i] != actual[i]) {
            if (diffs == 0) {
                first_idx = static_cast<uint64_t>(i);
                exp_bits = expected[i];
                act_bits = actual[i];
            }
            ++diffs;
        }
    }
    return diffs;
}

uint64_t count_u32_diffs(const uint32_t *expected,
                         const uint32_t *actual,
                         size_t n,
                         uint64_t &first_idx,
                         uint32_t &exp_bits,
                         uint32_t &act_bits) {
    uint64_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (expected[i] != actual[i]) {
            if (diffs == 0) {
                first_idx = static_cast<uint64_t>(i);
                exp_bits = expected[i];
                act_bits = actual[i];
            }
            ++diffs;
        }
    }
    return diffs;
}

uint32_t count_nonfinite_bf16(const uint16_t *words, size_t n) {
    uint32_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!bf16_is_finite(words[i])) ++cnt;
    }
    return cnt;
}

uint32_t count_nonfinite_f32(const float *vals, size_t n) {
    uint32_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(vals[i])) ++cnt;
    }
    return cnt;
}

// First nonfinite FP32 value, so a failure record carries a location and raw bits.
bool first_nonfinite_f32(const float *vals, size_t n, uint64_t &idx, uint32_t &bits) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(vals[i])) {
            idx = static_cast<uint64_t>(i);
            bits = f32_bits(vals[i]);
            return true;
        }
    }
    return false;
}

bool build_rebased_scratch(const Dispatcher &dispatcher,
                           const ExpertProjectionDescriptor &proj,
                           const uint8_t *packed,
                           DeviceBuffer &out_buf,
                           ComputeError &err) {
    if (!dispatcher.alloc_shared(proj.packed_bytes, out_buf, err)) {
        return false;
    }
    auto *dst = static_cast<uint8_t *>(out_buf.contents());
    memcpy(dst, packed, proj.packed_bytes);
    uint8_t *rec = dst + f11::dense_bytes_k(proj.rows, proj.k);
    for (int r = 0; r < proj.rows; ++r, rec += f11::kRecK) {
        f11::RecK row{};
        memcpy(&row, rec, sizeof(row));
        if (row.start < proj.exception_range.offset) {
            return set_err(err, "rebase", "RecK::start underflows projection exception offset");
        }
        row.start = static_cast<uint32_t>(row.start - proj.exception_range.offset);
        memcpy(rec, &row, sizeof(row));
    }
    if (!f11::records_ok_k(dst, proj.rows, proj.k, 0, proj.exception_range.length)) {
        return set_err(err, "rebase", "rebased scratch K records failed validation");
    }
    return true;
}

bool run_projection_parity(const Dispatcher &dispatcher,
                           const ValidatedExpertSlot &slot,
                           uint32_t proj_idx,
                           const DeviceBuffer &slot_buf,
                           const DeviceBuffer &bounded_exc_buf,
                           const DeviceBuffer *global_exc_buf,
                           const std::vector<uint16_t> &x_bf16,
                           const std::vector<uint16_t> *x_f11b_override,
                           const std::vector<uint16_t> *x_f11g_override,
                           bool run_decode_checks,
                           bool run_phase0_controls,
                           bool require_finite_outputs,
                           ProjectionParityTrace &trace,
                           SingleExpertRunResult &run_out,
                           std::vector<uint16_t> *out_bf16_bf16,
                           std::vector<uint16_t> *out_f11b_bf16,
                           std::vector<uint16_t> *out_f11g_bf16,
                           std::vector<uint32_t> *out_bf16_f32_bits,
                           ComputeError &err) {
    const ExpertProjectionDescriptor &proj = slot.desc.projections[proj_idx];
    const auto &src_w = slot.source_bf16[proj_idx];
    const size_t n_weights = static_cast<size_t>(proj.rows) * static_cast<size_t>(proj.k);
    const size_t n_rows = static_cast<size_t>(proj.rows);
    const size_t n_k = static_cast<size_t>(proj.k);
    if (x_bf16.size() != n_k) {
        return set_err(err, "input", "input vector length mismatch for projection");
    }

    trace = ProjectionParityTrace{};
    trace.tensor_name = proj.tensor_name;
    trace.projection_index = proj_idx;
    trace.rows = proj.rows;
    trace.k = proj.k;
    trace.packed_bytes = proj.packed_bytes;
    trace.exception_base = proj.exception_range.offset;
    trace.exception_length = proj.exception_range.length;

    const std::string group_str = expert_group_name(slot.desc.group);

    // The exception words each SIMD-group spans under each binding, from the row records. The
    // kernels report the same quantity and the path they took; the two must agree group by
    // group, so a kernel that takes another path than its capacity implies is a failure.
    const uint8_t *records =
        slot.slot_packed.data() + proj.relative_offset + f11::dense_bytes_k(proj.rows, proj.k);
    std::vector<uint32_t> words_bounded, words_global;
    if (!f11_k_group_stage_words(records, proj.rows, proj.exception_range.offset, words_bounded, err) ||
        !f11_k_group_stage_words(records, proj.rows, 0ull, words_global, err)) {
        return false;
    }
    trace.total_groups = static_cast<uint32_t>(words_bounded.size());
    const uint64_t path_bytes = static_cast<uint64_t>(words_bounded.size()) * 4ull;
    DeviceBuffer path_buf;
    if (!dispatcher.alloc_shared(path_bytes, path_buf, err)) {
        return false;
    }
    auto run_f11_checked = [&](const ProjectionView &pv,
                               const ProjectionBuffers &bufs,
                               const F11GemvVariant &variant,
                               const std::vector<uint32_t> &group_words,
                               F11PathCheck &path) -> bool {
        memset(path_buf.contents(), 0xFF, path_bytes);  // a group the kernel skips cannot match
        const PathStatsTarget stats{&path_buf, path_buf.slice(0, path_bytes)};
        if (!dispatcher.run_gemv_f11(pv, bufs, variant, &stats, err)) {
            return false;
        }
        path = check_f11_k_path_words(group_words, variant.stage_words,
                                      static_cast<const uint32_t *>(path_buf.contents()));
        return true;
    };
    auto report_path = [&](const F11PathCheck &path, const std::string &stage) {
        if (path.mismatches == 0) return;
        push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                     stage, path.first_mismatch_group, path.expected_word, path.actual_word,
                     "GPU exception path words differ from the row records' prediction in " +
                         std::to_string(path.mismatches) + " of " + std::to_string(path.groups) +
                         " SIMD-groups");
    };

    // Upload raw BF16 weights and BF16 input vector(s).
    DeviceBuffer bf16_w_buf;
    DeviceBuffer x_buf;
    DeviceBuffer x_f11b_buf;
    DeviceBuffer x_f11g_buf;
    DeviceBuffer y_bf16_from_bf16;
    DeviceBuffer y_f32_from_bf16;
    DeviceBuffer y_bf16_from_f11b;
    DeviceBuffer y_f32_from_f11b;
    if (!dispatcher.alloc_shared(proj.raw_bf16_bytes, bf16_w_buf, err) ||
        !dispatcher.alloc_shared(n_k * 2ull, x_buf, err) ||
        !dispatcher.alloc_shared(n_k * 2ull, x_f11b_buf, err) ||
        !dispatcher.alloc_shared(n_k * 2ull, x_f11g_buf, err) ||
        !dispatcher.alloc_shared(n_rows * 2ull, y_bf16_from_bf16, err) ||
        !dispatcher.alloc_shared(n_rows * 4ull, y_f32_from_bf16, err) ||
        !dispatcher.alloc_shared(n_rows * 2ull, y_bf16_from_f11b, err) ||
        !dispatcher.alloc_shared(n_rows * 4ull, y_f32_from_f11b, err)) {
        return false;
    }
    memcpy(bf16_w_buf.contents(), src_w.data(), proj.raw_bf16_bytes);
    memcpy(x_buf.contents(), x_bf16.data(), n_k * 2ull);
    const std::vector<uint16_t> &x_f11b_vec = x_f11b_override ? *x_f11b_override : x_bf16;
    const std::vector<uint16_t> &x_f11g_vec = x_f11g_override ? *x_f11g_override : x_bf16;
    if (x_f11b_vec.size() != n_k || x_f11g_vec.size() != n_k) {
        return set_err(err, "input", "override input vector length mismatch");
    }
    memcpy(x_f11b_buf.contents(), x_f11b_vec.data(), n_k * 2ull);
    memcpy(x_f11g_buf.contents(), x_f11g_vec.data(), n_k * 2ull);

    const BufferSlice w_f11_slice = slot_buf.slice(proj.relative_offset, proj.packed_bytes);
    const BufferSlice exc_bounded_slice = bounded_exc_buf.slice(0, bounded_exc_buf.bytes());

    DeviceBuffer rebased_w_buf;
    // run_single_expert_parity has already refused a request the dispatcher cannot serve.
    const bool use_phase0 = run_phase0_controls;
    trace.ran_decode_checks = run_decode_checks;
    trace.ran_global_exc = (global_exc_buf != nullptr);
    trace.ran_phase0_controls = use_phase0;
    if (use_phase0) {
        if (!build_rebased_scratch(dispatcher, proj, slot.slot_packed.data() + proj.relative_offset, rebased_w_buf, err)) {
            return false;
        }
    }

    // 1. Optional GPU F11 decode checks (bounded, global, and Phase 0 rebased control).
    if (run_decode_checks) {
        DeviceBuffer dec_out_buf;
        if (!dispatcher.alloc_shared(proj.raw_bf16_bytes, dec_out_buf, err)) return false;

        DecodeView dv_b;
        dv_b.rows = proj.rows;
        dv_b.k = proj.k;
        dv_b.weights = w_f11_slice;
        dv_b.exception_mode = ExceptionBindingMode::kBoundedWindow;
        dv_b.exceptions = exc_bounded_slice;
        dv_b.exception_base = proj.exception_range.offset;
        dv_b.exception_length = proj.exception_range.length;
        dv_b.output_bf16 = dec_out_buf.slice(0, proj.raw_bf16_bytes);
        if (!dispatcher.run_f11_decode(dv_b, {&slot_buf, &bounded_exc_buf, &dec_out_buf}, err)) return false;

        uint64_t diff_idx = 0;
        uint16_t exp16 = 0, act16 = 0;
        trace.decode_bounded_word_diffs = count_u16_diffs(
            src_w.data(), static_cast<const uint16_t *>(dec_out_buf.contents()), n_weights,
            diff_idx, exp16, act16);
        if (trace.decode_bounded_word_diffs != 0) {
            push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                         "decode_bounded", diff_idx, exp16, act16,
                         "bounded GPU F11 decode disagrees with source BF16");
        }

        if (global_exc_buf) {
            memset(dec_out_buf.contents(), 0, proj.raw_bf16_bytes);
            DecodeView dv_g = dv_b;
            dv_g.exception_mode = ExceptionBindingMode::kGlobalList;
            dv_g.exceptions = global_exc_buf->slice(0, global_exc_buf->bytes());
            if (!dispatcher.run_f11_decode(dv_g, {&slot_buf, global_exc_buf, &dec_out_buf}, err)) return false;

            trace.decode_global_word_diffs = count_u16_diffs(
                src_w.data(), static_cast<const uint16_t *>(dec_out_buf.contents()), n_weights,
                diff_idx, exp16, act16);
            if (trace.decode_global_word_diffs != 0) {
                push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                             "decode_global", diff_idx, exp16, act16,
                             "global GPU F11 decode disagrees with source BF16");
            }
        }

        if (use_phase0) {
            memset(dec_out_buf.contents(), 0, proj.raw_bf16_bytes);
            if (!dispatcher.run_phase0_f11_decode(rebased_w_buf, bounded_exc_buf, dec_out_buf,
                                                  proj.rows, proj.k, proj.exception_range.length, err)) {
                return false;
            }
            trace.decode_phase0_word_diffs = count_u16_diffs(
                src_w.data(), static_cast<const uint16_t *>(dec_out_buf.contents()), n_weights,
                diff_idx, exp16, act16);
            if (trace.decode_phase0_word_diffs != 0) {
                push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                             "decode_phase0", diff_idx, exp16, act16,
                             "Phase 0 GPU F11 decode disagrees with source BF16");
            }
        }
    }

    // 2. Host ordered C++17 reference.
    std::vector<float> ref_f32(n_rows, 0.0f);
    std::vector<uint16_t> ref_bf16(n_rows, 0);
    gemv_bf16_ref(src_w.data(), proj.rows, proj.k, x_bf16.data(), ref_f32.data(), ref_bf16.data());
    std::vector<uint32_t> ref_f32_bits(n_rows);
    for (size_t r = 0; r < n_rows; ++r) ref_f32_bits[r] = f32_bits(ref_f32[r]);

    // 3. Metal BF16 view GEMV.
    ProjectionView pv_bf16;
    pv_bf16.route_rank = 0;
    pv_bf16.expert_id = slot.desc.expert;
    pv_bf16.physical_slot = slot.desc.expert;
    pv_bf16.rows = proj.rows;
    pv_bf16.k = proj.k;
    pv_bf16.layout = WeightLayout::kBf16RowMajor;
    pv_bf16.weights = bf16_w_buf.slice(0, proj.raw_bf16_bytes);
    pv_bf16.exception_mode = ExceptionBindingMode::kNone;
    pv_bf16.input = x_buf.slice(0, n_k * 2ull);
    pv_bf16.output_bf16 = y_bf16_from_bf16.slice(0, n_rows * 2ull);
    pv_bf16.output_f32 = y_f32_from_bf16.slice(0, n_rows * 4ull);
    pv_bf16.output_flags = kOutputBf16 | kOutputF32;

    if (!dispatcher.run_gemv(pv_bf16, {&bf16_w_buf, nullptr, &x_buf, &y_bf16_from_bf16, &y_f32_from_bf16}, err)) {
        return false;
    }

    const auto *bf16_y16 = static_cast<const uint16_t *>(y_bf16_from_bf16.contents());
    const auto *bf16_y32_f = static_cast<const float *>(y_f32_from_bf16.contents());
    const auto *bf16_y32_u = static_cast<const uint32_t *>(y_f32_from_bf16.contents());

    uint64_t diff_idx = 0;
    uint32_t exp32 = 0, act32 = 0;
    uint16_t exp16 = 0, act16 = 0;
    trace.bf16_vs_ref_f32_diffs = count_u32_diffs(ref_f32_bits.data(), bf16_y32_u, n_rows, diff_idx, exp32, act32);
    if (trace.bf16_vs_ref_f32_diffs != 0) {
        push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                     "bf16_vs_ref_f32", diff_idx, exp32, act32,
                     "Metal BF16 GEMV FP32 differs from ordered host reference");
    }
    trace.bf16_vs_ref_bf16_diffs = count_u16_diffs(ref_bf16.data(), bf16_y16, n_rows, diff_idx, exp16, act16);
    if (trace.bf16_vs_ref_bf16_diffs != 0) {
        push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                     "bf16_vs_ref_bf16", diff_idx, exp16, act16,
                     "Metal BF16 GEMV BF16 differs from ordered host reference");
    }
    trace.fp64_diag = gemv_bf16_fp64_diag(src_w.data(), proj.rows, proj.k, x_bf16.data(), bf16_y32_f);

    // 4. Metal scalar F11 GEMV (bounded window).
    ProjectionView pv_f11b;
    pv_f11b.route_rank = 0;
    pv_f11b.expert_id = slot.desc.expert;
    pv_f11b.physical_slot = slot.desc.expert;
    pv_f11b.rows = proj.rows;
    pv_f11b.k = proj.k;
    pv_f11b.layout = WeightLayout::kF11K;
    pv_f11b.weights = w_f11_slice;
    pv_f11b.exception_mode = ExceptionBindingMode::kBoundedWindow;
    pv_f11b.exceptions = exc_bounded_slice;
    pv_f11b.exception_base = proj.exception_range.offset;
    pv_f11b.exception_length = proj.exception_range.length;
    pv_f11b.input = x_f11b_buf.slice(0, n_k * 2ull);
    pv_f11b.output_bf16 = y_bf16_from_f11b.slice(0, n_rows * 2ull);
    pv_f11b.output_f32 = y_f32_from_f11b.slice(0, n_rows * 4ull);
    pv_f11b.output_flags = kOutputBf16 | kOutputF32;

    if (!run_f11_checked(pv_f11b, {&slot_buf, &bounded_exc_buf, &x_f11b_buf, &y_bf16_from_f11b, &y_f32_from_f11b},
                         kF11ControlVariant, words_bounded, trace.control_bounded_path)) {
        return false;
    }
    trace.fallback_groups = trace.control_bounded_path.predicted_direct;
    report_path(trace.control_bounded_path, "f11_path_bounded");

    const auto *f11b_y16 = static_cast<const uint16_t *>(y_bf16_from_f11b.contents());
    const auto *f11b_y32_f = static_cast<const float *>(y_f32_from_f11b.contents());
    const auto *f11b_y32_u = static_cast<const uint32_t *>(y_f32_from_f11b.contents());

    trace.f11_bounded_vs_bf16_f32_diffs = count_u32_diffs(bf16_y32_u, f11b_y32_u, n_rows, diff_idx, exp32, act32);
    if (trace.f11_bounded_vs_bf16_f32_diffs != 0) {
        push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                     "f11_bounded_vs_bf16_f32", diff_idx, exp32, act32,
                     "F11 bounded GEMV FP32 differs from Metal BF16 GEMV");
    }
    trace.f11_bounded_vs_bf16_bf16_diffs = count_u16_diffs(bf16_y16, f11b_y16, n_rows, diff_idx, exp16, act16);
    if (trace.f11_bounded_vs_bf16_bf16_diffs != 0) {
        push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                     "f11_bounded_vs_bf16_bf16", diff_idx, exp16, act16,
                     "F11 bounded GEMV BF16 differs from Metal BF16 GEMV");
    }

    // 5. Metal scalar F11 GEMV (global list binding).
    std::vector<uint16_t> f11g_y16_copy;
    if (global_exc_buf) {
        DeviceBuffer y_bf16_from_f11g;
        DeviceBuffer y_f32_from_f11g;
        if (!dispatcher.alloc_shared(n_rows * 2ull, y_bf16_from_f11g, err) ||
            !dispatcher.alloc_shared(n_rows * 4ull, y_f32_from_f11g, err)) {
            return false;
        }
        ProjectionView pv_f11g = pv_f11b;
        pv_f11g.exception_mode = ExceptionBindingMode::kGlobalList;
        pv_f11g.exceptions = global_exc_buf->slice(0, global_exc_buf->bytes());
        pv_f11g.input = x_f11g_buf.slice(0, n_k * 2ull);
        pv_f11g.output_bf16 = y_bf16_from_f11g.slice(0, n_rows * 2ull);
        pv_f11g.output_f32 = y_f32_from_f11g.slice(0, n_rows * 4ull);

        if (!run_f11_checked(pv_f11g, {&slot_buf, global_exc_buf, &x_f11g_buf, &y_bf16_from_f11g, &y_f32_from_f11g},
                             kF11ControlVariant, words_global, trace.control_global_path)) {
            return false;
        }
        report_path(trace.control_global_path, "f11_path_global");
        const auto *f11g_y16 = static_cast<const uint16_t *>(y_bf16_from_f11g.contents());
        const auto *f11g_y32_u = static_cast<const uint32_t *>(y_f32_from_f11g.contents());
        const auto *f11g_y32_f = static_cast<const float *>(y_f32_from_f11g.contents());

        trace.f11_global_vs_bf16_f32_diffs = count_u32_diffs(bf16_y32_u, f11g_y32_u, n_rows, diff_idx, exp32, act32);
        if (trace.f11_global_vs_bf16_f32_diffs != 0) {
            push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                         "f11_global_vs_bf16_f32", diff_idx, exp32, act32,
                         "F11 global GEMV FP32 differs from Metal BF16 GEMV");
        }
        trace.f11_global_vs_bf16_bf16_diffs = count_u16_diffs(bf16_y16, f11g_y16, n_rows, diff_idx, exp16, act16);
        if (trace.f11_global_vs_bf16_bf16_diffs != 0) {
            push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                         "f11_global_vs_bf16_bf16", diff_idx, exp16, act16,
                         "F11 global GEMV BF16 differs from Metal BF16 GEMV");
        }
        trace.nonfinite_count += count_nonfinite_f32(f11g_y32_f, n_rows);
        trace.nonfinite_count += count_nonfinite_bf16(f11g_y16, n_rows);
        if (out_f11g_bf16) {
            f11g_y16_copy.assign(f11g_y16, f11g_y16 + n_rows);
            *out_f11g_bf16 = std::move(f11g_y16_copy);
        }
    }

    // 5b. Every other F11 kernel variant on both bindings, against the same BF16 outputs.
    {
        DeviceBuffer y_bf16_var, y_f32_var;
        if (!dispatcher.alloc_shared(n_rows * 2ull, y_bf16_var, err) ||
            !dispatcher.alloc_shared(n_rows * 4ull, y_f32_var, err)) {
            return false;
        }
        const auto *var_y16 = static_cast<const uint16_t *>(y_bf16_var.contents());
        const auto *var_y32_u = static_cast<const uint32_t *>(y_f32_var.contents());
        auto compare_variant = [&](const std::string &stage_prefix, uint64_t &f32_diffs, uint64_t &bf16_diffs) {
            f32_diffs = count_u32_diffs(bf16_y32_u, var_y32_u, n_rows, diff_idx, exp32, act32);
            if (f32_diffs != 0) {
                push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                             stage_prefix + "_f32", diff_idx, exp32, act32,
                             "F11 variant GEMV FP32 differs from Metal BF16 GEMV");
            }
            bf16_diffs = count_u16_diffs(bf16_y16, var_y16, n_rows, diff_idx, exp16, act16);
            if (bf16_diffs != 0) {
                push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                             stage_prefix + "_bf16", diff_idx, exp16, act16,
                             "F11 variant GEMV BF16 differs from Metal BF16 GEMV");
            }
        };
        for (F11DecodeKind decode : kF11DecodeKinds) {
            for (uint32_t stage_words : kF11StageWordChoices) {
                F11VariantParity vp;
                vp.variant = F11GemvVariant{decode, stage_words};
                if (decode == kF11ControlVariant.decode && stage_words == kF11ControlVariant.stage_words) {
                    continue;
                }
                const std::string name = f11_gemv_variant_name(vp.variant);

                ProjectionView pv_var = pv_f11b;
                pv_var.output_bf16 = y_bf16_var.slice(0, n_rows * 2ull);
                pv_var.output_f32 = y_f32_var.slice(0, n_rows * 4ull);
                memset(y_bf16_var.contents(), 0xFF, n_rows * 2ull);
                memset(y_f32_var.contents(), 0xFF, n_rows * 4ull);
                if (!run_f11_checked(pv_var, {&slot_buf, &bounded_exc_buf, &x_f11b_buf, &y_bf16_var, &y_f32_var},
                                     vp.variant, words_bounded, vp.bounded_path)) {
                    return false;
                }
                compare_variant("f11_" + name + "_bounded", vp.bounded_f32_diffs, vp.bounded_bf16_diffs);
                report_path(vp.bounded_path, "f11_" + name + "_path_bounded");

                vp.ran_global_exc = (global_exc_buf != nullptr);
                if (global_exc_buf) {
                    pv_var.exception_mode = ExceptionBindingMode::kGlobalList;
                    pv_var.exceptions = global_exc_buf->slice(0, global_exc_buf->bytes());
                    pv_var.input = x_f11g_buf.slice(0, n_k * 2ull);
                    memset(y_bf16_var.contents(), 0xFF, n_rows * 2ull);
                    memset(y_f32_var.contents(), 0xFF, n_rows * 4ull);
                    if (!run_f11_checked(pv_var, {&slot_buf, global_exc_buf, &x_f11g_buf, &y_bf16_var, &y_f32_var},
                                         vp.variant, words_global, vp.global_path)) {
                        return false;
                    }
                    compare_variant("f11_" + name + "_global", vp.global_f32_diffs, vp.global_bf16_diffs);
                    report_path(vp.global_path, "f11_" + name + "_path_global");
                }
                trace.variants.push_back(vp);
            }
        }
    }

    // 6. Phase 0 control kernels (replay unchanged phase0_kernels.metal).
    if (use_phase0) {
        DeviceBuffer x_f32_buf;
        DeviceBuffer x_f32_f11_buf;
        DeviceBuffer y_p0_bf16;
        DeviceBuffer y_p0_f11;
        if (!dispatcher.alloc_shared(n_k * 4ull, x_f32_buf, err) ||
            !dispatcher.alloc_shared(n_k * 4ull, x_f32_f11_buf, err) ||
            !dispatcher.alloc_shared(n_rows * 4ull, y_p0_bf16, err) ||
            !dispatcher.alloc_shared(n_rows * 4ull, y_p0_f11, err)) {
            return false;
        }
        auto *x_f32_ptr = static_cast<float *>(x_f32_buf.contents());
        auto *x_f32_f11_ptr = static_cast<float *>(x_f32_f11_buf.contents());
        for (size_t c = 0; c < n_k; ++c) {
            x_f32_ptr[c] = bf16_to_f32(x_bf16[c]);
            x_f32_f11_ptr[c] = bf16_to_f32(x_f11b_vec[c]);
        }

        if (!dispatcher.run_phase0_gemv_bf16(bf16_w_buf, x_f32_buf, y_p0_bf16, proj.rows, proj.k, err) ||
            !dispatcher.run_phase0_gemv_f11(rebased_w_buf, bounded_exc_buf, x_f32_f11_buf, y_p0_f11,
                                            proj.rows, proj.k, proj.exception_range.length, err)) {
            return false;
        }
        const auto *p0_bf16_u = static_cast<const uint32_t *>(y_p0_bf16.contents());
        const auto *p0_f11_u = static_cast<const uint32_t *>(y_p0_f11.contents());

        trace.phase0_bf16_vs_view_f32_diffs = count_u32_diffs(bf16_y32_u, p0_bf16_u, n_rows, diff_idx, exp32, act32);
        if (trace.phase0_bf16_vs_view_f32_diffs != 0) {
            push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                         "phase0_bf16_vs_view_f32", diff_idx, exp32, act32,
                         "Phase 0 BF16 GEMV differs from view BF16 GEMV");
        }
        trace.phase0_f11_vs_bf16_f32_diffs = count_u32_diffs(bf16_y32_u, p0_f11_u, n_rows, diff_idx, exp32, act32);
        if (trace.phase0_f11_vs_bf16_f32_diffs != 0) {
            push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                         "phase0_f11_vs_bf16_f32", diff_idx, exp32, act32,
                         "Phase 0 F11 GEMV differs from view BF16 GEMV");
        }
    }

    trace.nonfinite_count += count_nonfinite_f32(bf16_y32_f, n_rows);
    trace.nonfinite_count += count_nonfinite_bf16(bf16_y16, n_rows);
    trace.nonfinite_count += count_nonfinite_f32(f11b_y32_f, n_rows);
    trace.nonfinite_count += count_nonfinite_bf16(f11b_y16, n_rows);
    if (require_finite_outputs && trace.nonfinite_count != 0) {
        uint64_t nf_idx = 0;
        uint32_t nf_bits = 0;
        // A BF16 word can round to Inf from a finite FP32 value; then no FP32 location exists.
        if (!first_nonfinite_f32(bf16_y32_f, n_rows, nf_idx, nf_bits)) {
            first_nonfinite_f32(f11b_y32_f, n_rows, nf_idx, nf_bits);
        }
        push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                     "nonfinite_output", nf_idx, 0, nf_bits,
                     "unexpected nonfinite values in projection output: count=" +
                         std::to_string(trace.nonfinite_count));
    }

    trace.slot_bytes_unchanged =
        (memcmp(slot_buf.contents(), slot.slot_packed.data(), slot.slot_packed.size()) == 0);
    if (!trace.slot_bytes_unchanged) {
        push_failure(run_out, group_str, slot.desc.group_layer, slot.desc.expert, proj_idx,
                     "packed_immutability", 0, 0, 1,
                     "packed slot bytes were modified during dispatch");
    }

    const size_t n_samp = std::min(kSampleCount, n_rows);
    trace.sample_f32_bits.assign(bf16_y32_u, bf16_y32_u + n_samp);
    trace.sample_bf16_words.assign(bf16_y16, bf16_y16 + n_samp);

    if (out_bf16_bf16) out_bf16_bf16->assign(bf16_y16, bf16_y16 + n_rows);
    if (out_f11b_bf16) out_f11b_bf16->assign(f11b_y16, f11b_y16 + n_rows);
    if (out_bf16_f32_bits) out_bf16_f32_bits->assign(bf16_y32_u, bf16_y32_u + n_rows);
    return true;
}

}  // namespace

bool load_and_validate_expert_slot(const WeightStore &store,
                                   ExpertGroup group,
                                   uint32_t group_layer,
                                   uint32_t expert,
                                   uint64_t expected_slot_bytes,
                                   bool require_finite_weights,
                                   ValidatedExpertSlot &out,
                                   ComputeError &err) {
    out = ValidatedExpertSlot{};
    err = ComputeError{};
    Error werr;
    if (!store.locate_expert(group, group_layer, expert, out.desc, werr)) {
        return set_err(err, "locate_expert", werr.format());
    }
    if (!validate_expert_slot_partition(out.desc, expected_slot_bytes, err)) {
        return false;
    }

    out.slot_packed.resize(out.desc.slot_range.length);
    if (!store.read_into(out.desc.slot_range, out.slot_packed.data(), out.slot_packed.size(), werr)) {
        return set_err(err, "read_slot", werr.format());
    }
    out.combined_exceptions.resize(std::max<uint64_t>(out.desc.combined_exception_range.length, 1ull), 0);
    if (out.desc.combined_exception_range.length > 0) {
        if (!store.read_into(out.desc.combined_exception_range, out.combined_exceptions.data(),
                             out.desc.combined_exception_range.length, werr)) {
            return set_err(err, "read_exceptions", werr.format());
        }
    }

    out.source_bf16.resize(2);
    out.cpu_decoded_bf16.resize(2);

    for (size_t b = 0; b < 2; ++b) {
        const auto &p = out.desc.projections[b];
        uint64_t words = 0;
        uint64_t raw_bytes = 0;
        if (p.rows <= 0 || p.k <= 0 ||
            !stbl::metal::compute::checked_mul_u64(static_cast<uint64_t>(p.rows), static_cast<uint64_t>(p.k), words) ||
            !stbl::metal::compute::checked_mul_u64(words, 2ull, raw_bytes) ||
            raw_bytes != p.raw_bf16_bytes ||
            p.source_range.length != raw_bytes) {
            return set_err(err, "projection_shape", "projection source size mismatch");
        }
        out.source_bf16[b].resize(words);
        out.cpu_decoded_bf16[b].resize(words);
        if (!store.read_into(p.source_range, reinterpret_cast<uint8_t *>(out.source_bf16[b].data()),
                             raw_bytes, werr)) {
            return set_err(err, "read_source", werr.format());
        }
        const uint8_t *blk_ptr = out.slot_packed.data() + p.relative_offset;
        const uint64_t exc_rel = p.exception_range.offset - out.desc.combined_exception_range.offset;
        const uint8_t *exc_ptr =
            (p.exception_range.length > 0) ? (out.combined_exceptions.data() + exc_rel) : nullptr;
        if (!WeightStore::decode_expert_projection_into(
                p, blk_ptr, p.packed_bytes, exc_ptr, p.exception_range.length,
                out.cpu_decoded_bf16[b].data(), out.cpu_decoded_bf16[b].size(), /*verify_crc=*/true, werr)) {
            return set_err(err, "cpu_decode", werr.format());
        }
        if (out.cpu_decoded_bf16[b] != out.source_bf16[b]) {
            return set_err(err, "cpu_source_parity", "CPU decoded BF16 disagrees with source BF16");
        }
        out.nonfinite_weight_count += count_nonfinite_bf16(out.source_bf16[b].data(), words);
    }

    if (require_finite_weights && out.nonfinite_weight_count != 0) {
        return set_err(err, "nonfinite_weights",
                       "unexpected nonfinite weights in expert slot: count=" +
                           std::to_string(out.nonfinite_weight_count));
    }
    return true;
}

bool validate_qwen4_source_gates(const WeightStore &store,
                                uint32_t layer,
                                SourceGateCheckResult &out,
                                ComputeError &err) {
    out = SourceGateCheckResult{};
    err = ComputeError{};
    const std::string prefix = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
    out.router_tensor = prefix + "gate.weight";
    out.shared_gate_tensor = prefix + "shared_expert_gate.weight";

    auto check_2d_bf16 = [&](const std::string &name,
                             int32_t exp_rows,
                             int32_t exp_k,
                             std::string &shard_out,
                             int32_t &rows_out,
                             int32_t &k_out,
                             uint64_t &bytes_out,
                             uint32_t &nonfinite_out) -> bool {
        SourceTensorDescriptor desc;
        Error werr;
        if (!store.locate_source(name, desc, werr)) {
            return set_err(err, "locate_source", werr.format());
        }
        if (desc.dtype != DT_BF16 || desc.rank != 2 || desc.rows != exp_rows || desc.k != exp_k) {
            return set_err(err, "source_shape",
                           "unexpected shape or dtype for " + name + " (" + std::to_string(desc.rows) +
                               "x" + std::to_string(desc.k) + ")");
        }
        const uint64_t need_bytes = static_cast<uint64_t>(exp_rows) * static_cast<uint64_t>(exp_k) * 2ull;
        if (desc.source_range.length != need_bytes) {
            return set_err(err, "source_bytes", "unexpected byte length for " + name);
        }
        std::vector<uint16_t> words(static_cast<size_t>(exp_rows) * static_cast<size_t>(exp_k));
        if (!store.read_into(desc.source_range, reinterpret_cast<uint8_t *>(words.data()), need_bytes, werr)) {
            return set_err(err, "read_source", werr.format());
        }
        shard_out = desc.shard_name;
        rows_out = desc.rows;
        k_out = desc.k;
        bytes_out = desc.source_range.length;
        nonfinite_out = count_nonfinite_bf16(words.data(), words.size());
        if (nonfinite_out != 0) {
            return set_err(err, "nonfinite_source_gate", "nonfinite weights in " + name);
        }
        return true;
    };

    if (!check_2d_bf16(out.router_tensor, 256, kQwen4HiddenSize,
                       out.router_shard, out.router_rows, out.router_k, out.router_bytes, out.router_nonfinite)) {
        return false;
    }
    if (!check_2d_bf16(out.shared_gate_tensor, 1, kQwen4HiddenSize,
                       out.shared_gate_shard, out.shared_gate_rows, out.shared_gate_k,
                       out.shared_gate_bytes, out.shared_gate_nonfinite)) {
        return false;
    }
    return true;
}

bool run_single_expert_parity(const Dispatcher &dispatcher,
                              const ValidatedExpertSlot &slot,
                              const DeviceBuffer *global_exc_buf,
                              const std::vector<uint16_t> &x_ffn_bf16,
                              const std::vector<uint16_t> &x_down_indep_bf16,
                              bool run_phase0_controls,
                              bool require_finite_outputs,
                              SingleExpertRunResult &out,
                              ComputeError &err,
                              const ParityFault *fault) {
    out = SingleExpertRunResult{};
    err = ComputeError{};
    out.group = expert_group_name(slot.desc.group);
    out.layer = slot.desc.group_layer;
    out.expert = slot.desc.expert;
    out.has_global_exc = (global_exc_buf != nullptr);
    // Requested controls that cannot run are an error: skipping them would report their
    // comparisons as zero differences.
    if (run_phase0_controls && !dispatcher.has_phase0_controls()) {
        return set_err(err, "phase0", "Phase 0 controls requested but the dispatcher has no Phase 0 kernels");
    }
    out.ran_phase0_controls = run_phase0_controls;

    if (slot.desc.projections.size() != 2 || slot.source_bf16.size() != 2) {
        return set_err(err, "slot", "invalid ValidatedExpertSlot");
    }
    const auto &p0 = slot.desc.projections[0];
    const auto &p1 = slot.desc.projections[1];
    if ((p0.rows % 2) != 0 || (p0.rows / 2) != p1.k) {
        return set_err(err, "shape", "gate_up rows / 2 does not match down k");
    }
    const int32_t inter = p0.rows / 2;
    if (x_ffn_bf16.size() != static_cast<size_t>(p0.k) ||
        x_down_indep_bf16.size() != static_cast<size_t>(p1.k)) {
        return set_err(err, "input", "input vector dimensions do not match projection k");
    }
    if (require_finite_outputs &&
        (count_nonfinite_bf16(x_ffn_bf16.data(), x_ffn_bf16.size()) != 0 ||
         count_nonfinite_bf16(x_down_indep_bf16.data(), x_down_indep_bf16.size()) != 0)) {
        return set_err(err, "nonfinite_input", "input vectors must be finite");
    }

    // Upload unmodified slot bytes and bounded exception windows (with f11::kSlack zero padding).
    DeviceBuffer slot_buf;
    DeviceBuffer exc_buf[2];
    if (!dispatcher.alloc_shared(slot.slot_packed.size(), slot_buf, err)) {
        return false;
    }
    memcpy(slot_buf.contents(), slot.slot_packed.data(), slot.slot_packed.size());

    // Tie each projection's block to its exception range before any F11 dispatch can read it.
    for (const auto &p : slot.desc.projections) {
        const F11KBinding binding{p.relative_offset, p.rows, p.k,
                                  p.exception_range.offset, p.exception_range.length};
        if (!dispatcher.bind_f11_k_block(slot_buf, binding, err)) {
            return false;
        }
    }

    for (size_t b = 0; b < 2; ++b) {
        const auto &p = slot.desc.projections[b];
        const uint64_t len = p.exception_range.length;
        const uint64_t alloc_len = std::max(len + f11::kSlack, (len & ~3ull) + 8ull);
        if (!dispatcher.alloc_shared(alloc_len, exc_buf[b], err)) {
            return false;
        }
        memset(exc_buf[b].contents(), 0, alloc_len);
        if (len > 0) {
            const uint64_t rel = p.exception_range.offset - slot.desc.combined_exception_range.offset;
            memcpy(exc_buf[b].contents(), slot.combined_exceptions.data() + rel, len);
        }
    }

    // Standalone projection 0 (gate_up on x_ffn_bf16) -> also captures gate_up outputs for SwiGLU chain.
    std::vector<uint16_t> gu_bf16_y16, gu_f11b_y16, gu_f11g_y16;
    std::vector<uint32_t> gu_bf16_y32_bits;
    if (!run_projection_parity(dispatcher, slot, 0, slot_buf, exc_buf[0], global_exc_buf,
                               x_ffn_bf16, nullptr, nullptr, /*run_decode_checks=*/true, run_phase0_controls,
                               require_finite_outputs, out.standalone_gate_up, out,
                               &gu_bf16_y16, &gu_f11b_y16, &gu_f11g_y16, &gu_bf16_y32_bits, err)) {
        return false;
    }
    out.chained_gate_up = out.standalone_gate_up;

    const size_t n_inter = static_cast<size_t>(inter);
    const size_t gu_samp = std::min(kSampleCount, n_inter);
    out.chained_gate_sample_bf16.assign(gu_bf16_y16.begin(), gu_bf16_y16.begin() + gu_samp);
    out.chained_gate_sample_f32_bits.assign(gu_bf16_y32_bits.begin(), gu_bf16_y32_bits.begin() + gu_samp);
    out.chained_up_sample_bf16.assign(gu_bf16_y16.begin() + n_inter, gu_bf16_y16.begin() + n_inter + gu_samp);
    out.chained_up_sample_f32_bits.assign(gu_bf16_y32_bits.begin() + n_inter, gu_bf16_y32_bits.begin() + n_inter + gu_samp);

    // Standalone projection 1 (down on independent vector).
    if (!run_projection_parity(dispatcher, slot, 1, slot_buf, exc_buf[1], global_exc_buf,
                               x_down_indep_bf16, nullptr, nullptr, /*run_decode_checks=*/true, run_phase0_controls,
                               require_finite_outputs, out.standalone_down, out,
                               nullptr, nullptr, nullptr, nullptr, err)) {
        return false;
    }

    // SwiGLU stage: split merged gate_up at inter, compute silu(gate) rounded to BF16 * up rounded to BF16.
    std::vector<uint16_t> host_mid_bf16(n_inter, 0);
    std::vector<float> host_mid_f32(n_inter, 0.0f);
    std::vector<float> host_silu_f32(n_inter, 0.0f);
    swiglu_bf16_ref(gu_bf16_y16.data(), inter, host_mid_bf16.data(), host_mid_f32.data(), host_silu_f32.data());

    // Every path owns its three outputs. A SiLU buffer shared between paths would be
    // overwritten by the later run and leave nothing to compare.
    DeviceBuffer gu_buf, mid16_bf16_buf, mid32_bf16_buf, silu32_bf16_buf;
    DeviceBuffer mid16_f11b_buf, mid32_f11b_buf, silu32_f11b_buf;
    if (!dispatcher.alloc_shared(n_inter * 4ull, gu_buf, err) ||
        !dispatcher.alloc_shared(n_inter * 2ull, mid16_bf16_buf, err) ||
        !dispatcher.alloc_shared(n_inter * 4ull, mid32_bf16_buf, err) ||
        !dispatcher.alloc_shared(n_inter * 4ull, silu32_bf16_buf, err) ||
        !dispatcher.alloc_shared(n_inter * 2ull, mid16_f11b_buf, err) ||
        !dispatcher.alloc_shared(n_inter * 4ull, mid32_f11b_buf, err) ||
        !dispatcher.alloc_shared(n_inter * 4ull, silu32_f11b_buf, err)) {
        return false;
    }

    auto inject_fault = [&](ParityFaultStage stage, const DeviceBuffer &f32_buf) -> bool {
        if (!fault || fault->stage != stage) return true;
        if (fault->index >= n_inter) {
            return set_err(err, "fault", "fault index is outside the SwiGLU output");
        }
        static_cast<uint32_t *>(f32_buf.contents())[fault->index] ^= fault->xor_bits;
        return true;
    };

    auto run_swiglu_on = [&](const std::vector<uint16_t> &gu_vec,
                             DeviceBuffer &m16,
                             DeviceBuffer &m32,
                             DeviceBuffer &s32) -> bool {
        memcpy(gu_buf.contents(), gu_vec.data(), n_inter * 4ull);
        SwiGluView sv;
        sv.inter = inter;
        sv.gate_up_bf16 = gu_buf.slice(0, n_inter * 4ull);
        sv.mid_bf16 = m16.slice(0, n_inter * 2ull);
        sv.mid_f32 = m32.slice(0, n_inter * 4ull);
        sv.silu_f32 = s32.slice(0, n_inter * 4ull);
        sv.output_flags = kOutputBf16 | kOutputF32 | kOutputAuxF32;
        return dispatcher.run_swiglu(sv, {&gu_buf, &m16, &m32, &s32}, err);
    };

    if (!run_swiglu_on(gu_f11b_y16, mid16_f11b_buf, mid32_f11b_buf, silu32_f11b_buf) ||
        !run_swiglu_on(gu_bf16_y16, mid16_bf16_buf, mid32_bf16_buf, silu32_bf16_buf) ||
        !inject_fault(ParityFaultStage::kSwiGluMidF32F11Bounded, mid32_f11b_buf) ||
        !inject_fault(ParityFaultStage::kSwiGluSiluF32F11Bounded, silu32_f11b_buf) ||
        !inject_fault(ParityFaultStage::kSwiGluSiluF32Bf16, silu32_bf16_buf)) {
        return false;
    }

    const auto *gpu_mid16_bf16 = static_cast<const uint16_t *>(mid16_bf16_buf.contents());
    const auto *gpu_mid32_bf16 = static_cast<const float *>(mid32_bf16_buf.contents());
    const auto *gpu_mid32_bf16_u = static_cast<const uint32_t *>(mid32_bf16_buf.contents());
    const auto *gpu_silu32 = static_cast<const float *>(silu32_bf16_buf.contents());
    const auto *gpu_silu32_u = static_cast<const uint32_t *>(silu32_bf16_buf.contents());

    const auto *gpu_mid16_f11b = static_cast<const uint16_t *>(mid16_f11b_buf.contents());
    const auto *gpu_mid32_f11b_u = static_cast<const uint32_t *>(mid32_f11b_buf.contents());
    const auto *gpu_silu32_f11b_u = static_cast<const uint32_t *>(silu32_f11b_buf.contents());

    std::vector<uint32_t> host_mid_f32_bits(n_inter);
    for (size_t i = 0; i < n_inter; ++i) host_mid_f32_bits[i] = f32_bits(host_mid_f32[i]);

    SwiGluParityTrace &st = out.chained_swiglu;
    st.inter = inter;
    // Before its rounding SiLU is compared with the host by distance: the device's exp is a few
    // ULP from the host's. The stages after the rounding are compared bit for bit below.
    size_t silu_far_idx = n_inter;
    for (size_t i = 0; i < n_inter; ++i) {
        const uint32_t ulp = ulp_diff_f32_flushed(gpu_silu32[i], host_silu_f32[i]);
        st.silu_max_ulp_vs_host = std::max(st.silu_max_ulp_vs_host, ulp);
        if (ulp > kExpMaxUlp && silu_far_idx == n_inter) silu_far_idx = i;
        const double fp64_silu = silu_fp64(gu_bf16_y16[i]);
        const double abs_err = std::abs(static_cast<double>(gpu_silu32[i]) - fp64_silu);
        st.silu_max_abs_err_vs_fp64 = std::max(st.silu_max_abs_err_vs_fp64, abs_err);
    }
    if (silu_far_idx != n_inter) {
        push_failure(out, out.group, out.layer, out.expert, 0,
                     "swiglu_silu_f32_vs_host", silu_far_idx, f32_bits(host_silu_f32[silu_far_idx]),
                     f32_bits(gpu_silu32[silu_far_idx]),
                     "GPU SiLU FP32 is more than " + std::to_string(kExpMaxUlp) + " ULP from the host reference");
    }

    uint64_t diff_idx = 0;
    uint32_t exp32 = 0, act32 = 0;
    uint16_t exp16 = 0, act16 = 0;
    st.mid_f32_diffs_vs_host = count_u32_diffs(host_mid_f32_bits.data(), gpu_mid32_bf16_u, n_inter, diff_idx, exp32, act32);
    if (st.mid_f32_diffs_vs_host != 0) {
        push_failure(out, out.group, out.layer, out.expert, 0,
                     "swiglu_mid_f32_vs_host", diff_idx, exp32, act32,
                     "GPU SwiGLU mid FP32 differs from host reference");
    }
    st.mid_bf16_diffs_vs_host = count_u16_diffs(host_mid_bf16.data(), gpu_mid16_bf16, n_inter, diff_idx, exp16, act16);
    if (st.mid_bf16_diffs_vs_host != 0) {
        push_failure(out, out.group, out.layer, out.expert, 0,
                     "swiglu_mid_bf16_vs_host", diff_idx, exp16, act16,
                     "GPU SwiGLU mid BF16 differs from host reference");
    }
    st.mid_f32_diffs_f11_vs_bf16 = count_u32_diffs(gpu_mid32_bf16_u, gpu_mid32_f11b_u, n_inter, diff_idx, exp32, act32);
    if (st.mid_f32_diffs_f11_vs_bf16 != 0) {
        push_failure(out, out.group, out.layer, out.expert, 0,
                     "swiglu_mid_f32_f11_vs_bf16", diff_idx, exp32, act32,
                     "F11 SwiGLU mid FP32 differs from BF16 path");
    }
    st.mid_bf16_diffs_f11_vs_bf16 = count_u16_diffs(gpu_mid16_bf16, gpu_mid16_f11b, n_inter, diff_idx, exp16, act16);
    if (st.mid_bf16_diffs_f11_vs_bf16 != 0) {
        push_failure(out, out.group, out.layer, out.expert, 0,
                     "swiglu_mid_bf16_f11_vs_bf16", diff_idx, exp16, act16,
                     "F11 SwiGLU mid BF16 differs from BF16 path");
    }
    // Same device, same kernel, same rounded inputs: SiLU must match bit for bit between paths
    // (against the host it is only close, see silu_max_ulp_vs_host).
    st.silu_f32_diffs_f11_vs_bf16 = count_u32_diffs(gpu_silu32_u, gpu_silu32_f11b_u, n_inter, diff_idx, exp32, act32);
    if (st.silu_f32_diffs_f11_vs_bf16 != 0) {
        push_failure(out, out.group, out.layer, out.expert, 0,
                     "swiglu_silu_f32_f11_vs_bf16", diff_idx, exp32, act32,
                     "F11 SwiGLU SiLU FP32 differs from BF16 path");
    }

    std::vector<uint16_t> mid_vec_bf16(gpu_mid16_bf16, gpu_mid16_bf16 + n_inter);
    std::vector<uint16_t> mid_vec_f11b(gpu_mid16_f11b, gpu_mid16_f11b + n_inter);
    std::vector<uint16_t> mid_vec_f11g;

    st.ran_global_exc = (global_exc_buf != nullptr);
    if (global_exc_buf) {
        DeviceBuffer mid16_f11g_buf, mid32_f11g_buf, silu32_f11g_buf;
        if (!dispatcher.alloc_shared(n_inter * 2ull, mid16_f11g_buf, err) ||
            !dispatcher.alloc_shared(n_inter * 4ull, mid32_f11g_buf, err) ||
            !dispatcher.alloc_shared(n_inter * 4ull, silu32_f11g_buf, err)) {
            return false;
        }
        if (!run_swiglu_on(gu_f11g_y16, mid16_f11g_buf, mid32_f11g_buf, silu32_f11g_buf) ||
            !inject_fault(ParityFaultStage::kSwiGluMidF32F11Global, mid32_f11g_buf) ||
            !inject_fault(ParityFaultStage::kSwiGluSiluF32F11Global, silu32_f11g_buf)) {
            return false;
        }
        const auto *gpu_mid16_f11g = static_cast<const uint16_t *>(mid16_f11g_buf.contents());
        const auto *gpu_mid32_f11g_u = static_cast<const uint32_t *>(mid32_f11g_buf.contents());
        const auto *gpu_silu32_f11g_u = static_cast<const uint32_t *>(silu32_f11g_buf.contents());
        st.mid_f32_diffs_f11_global_vs_bf16 =
            count_u32_diffs(gpu_mid32_bf16_u, gpu_mid32_f11g_u, n_inter, diff_idx, exp32, act32);
        if (st.mid_f32_diffs_f11_global_vs_bf16 != 0) {
            push_failure(out, out.group, out.layer, out.expert, 0,
                         "swiglu_mid_f32_f11_global_vs_bf16", diff_idx, exp32, act32,
                         "F11 global SwiGLU mid FP32 differs from BF16 path");
        }
        st.silu_f32_diffs_f11_global_vs_bf16 =
            count_u32_diffs(gpu_silu32_u, gpu_silu32_f11g_u, n_inter, diff_idx, exp32, act32);
        if (st.silu_f32_diffs_f11_global_vs_bf16 != 0) {
            push_failure(out, out.group, out.layer, out.expert, 0,
                         "swiglu_silu_f32_f11_global_vs_bf16", diff_idx, exp32, act32,
                         "F11 global SwiGLU SiLU FP32 differs from BF16 path");
        }
        st.mid_bf16_diffs_f11_global_vs_bf16 =
            count_u16_diffs(gpu_mid16_bf16, gpu_mid16_f11g, n_inter, diff_idx, exp16, act16);
        if (st.mid_bf16_diffs_f11_global_vs_bf16 != 0) {
            push_failure(out, out.group, out.layer, out.expert, 0,
                         "swiglu_mid_bf16_f11_global_vs_bf16", diff_idx, exp16, act16,
                         "F11 global SwiGLU mid BF16 differs from BF16 path");
        }
        mid_vec_f11g.assign(gpu_mid16_f11g, gpu_mid16_f11g + n_inter);
    }

    st.nonfinite_count += count_nonfinite_f32(gpu_silu32, n_inter);
    st.nonfinite_count += count_nonfinite_f32(gpu_mid32_bf16, n_inter);
    st.nonfinite_count += count_nonfinite_bf16(gpu_mid16_bf16, n_inter);
    if (require_finite_outputs && st.nonfinite_count != 0) {
        uint64_t nf_idx = 0;
        uint32_t nf_bits = 0;
        if (!first_nonfinite_f32(gpu_silu32, n_inter, nf_idx, nf_bits)) {
            first_nonfinite_f32(gpu_mid32_bf16, n_inter, nf_idx, nf_bits);
        }
        push_failure(out, out.group, out.layer, out.expert, 0,
                     "swiglu_nonfinite", nf_idx, 0, nf_bits,
                     "nonfinite value in SwiGLU outputs: count=" + std::to_string(st.nonfinite_count));
    }

    st.sample_gate_bf16_words = out.chained_gate_sample_bf16;
    st.sample_up_bf16_words = out.chained_up_sample_bf16;
    st.sample_silu_f32_bits.assign(gpu_silu32_u, gpu_silu32_u + gu_samp);
    st.sample_mid_f32_bits.assign(gpu_mid32_bf16_u, gpu_mid32_bf16_u + gu_samp);
    st.sample_mid_bf16_words.assign(gpu_mid16_bf16, gpu_mid16_bf16 + gu_samp);

    // Chained down projection: feed each path's own middle vector to down.
    if (!run_projection_parity(dispatcher, slot, 1, slot_buf, exc_buf[1], global_exc_buf,
                               mid_vec_bf16, &mid_vec_f11b,
                               global_exc_buf ? &mid_vec_f11g : nullptr,
                               /*run_decode_checks=*/false, run_phase0_controls,
                               require_finite_outputs, out.chained_down, out,
                               nullptr, nullptr, nullptr, nullptr, err)) {
        return false;
    }

    out.passed = out.failures.empty();
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
