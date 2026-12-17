#include "metal/compute/validate.h"

#include <algorithm>
#include <cstring>
#include <string>

#include "core/f11_format.h"

namespace stbl::metal::compute {

namespace {

bool set_err(ComputeError &err, const char *field, const std::string &msg) {
    err.field = field ? field : "";
    err.message = msg;
    return false;
}

bool validate_f11_k_exceptions(ExceptionBindingMode mode,
                               const BufferSlice &exceptions,
                               uint64_t exception_base,
                               uint64_t exception_length,
                               ComputeError &err) {
    if (mode != ExceptionBindingMode::kGlobalList && mode != ExceptionBindingMode::kBoundedWindow) {
        return set_err(err, "exception_mode", "F11 K layout requires global_list or bounded_window exception binding");
    }
    uint64_t exc_end = 0;
    if (!checked_add_u64(exception_base, exception_length, exc_end) || exc_end > 0x100000000ull) {
        return set_err(err, "exception_range", "exception_base + exception_length overflows or exceeds 4 GiB RecK range");
    }
    const uint64_t logical_end = (mode == ExceptionBindingMode::kGlobalList) ? exc_end : exception_length;
    uint64_t slack_end = 0;
    if (!checked_add_u64(logical_end, f11::kSlack, slack_end)) {
        return set_err(err, "exceptions", "exception slack bound overflows uint64");
    }
    uint64_t aligned_two_word_end = 0;
    if (!checked_add_u64(logical_end & ~3ull, 8ull, aligned_two_word_end)) {
        return set_err(err, "exceptions", "aligned two-word exception bound overflows uint64");
    }
    const uint64_t need_exc = std::max(slack_end, aligned_two_word_end);
    return validate_buffer_slice(exceptions, need_exc, 4ull, "exceptions", err);
}

bool validate_k512_shape(int32_t rows, int32_t k, ComputeError &err) {
    if (rows < 4 || (rows % 4) != 0 || k < 512 || (k % 512) != 0) {
        return set_err(err, "shape",
                       "unsupported shape " + std::to_string(rows) + "x" + std::to_string(k) +
                           " (require rows >= 4, rows % 4 == 0, k >= 512, k % 512 == 0)");
    }
    const uint64_t threads = static_cast<uint64_t>(rows) * 8ull;
    const uint64_t tgs = (static_cast<uint64_t>(rows) + 15ull) / 16ull;
    if (threads > UINT32_MAX || tgs > UINT32_MAX) {
        return set_err(err, "shape", "grid dimensions exceed uint32 limit");
    }
    return true;
}

}  // namespace

bool validate_buffer_slice(const BufferSlice &s,
                           uint64_t min_bytes,
                           uint64_t required_align,
                           const char *field,
                           ComputeError &err) {
    if (s.buffer_id == kInvalidBufferId) {
        return set_err(err, field, "invalid buffer_id");
    }
    if (s.length_bytes < min_bytes) {
        return set_err(err, field,
                       "slice length " + std::to_string(s.length_bytes) +
                           " smaller than required " + std::to_string(min_bytes) + " bytes");
    }
    if (required_align > 1 && (s.offset_bytes % required_align) != 0) {
        return set_err(err, field,
                       "offset " + std::to_string(s.offset_bytes) +
                           " is not aligned to " + std::to_string(required_align) + " bytes");
    }
    uint64_t end = 0;
    if (!checked_add_u64(s.offset_bytes, s.length_bytes, end)) {
        return set_err(err, field, "offset_bytes + length_bytes overflows uint64");
    }
    if (end > s.buffer_bytes) {
        return set_err(err, field,
                       "slice [" + std::to_string(s.offset_bytes) + ", " + std::to_string(end) +
                           ") exceeds buffer size " + std::to_string(s.buffer_bytes));
    }
    return true;
}

bool slices_overlap(const BufferSlice &a, const BufferSlice &b) {
    if (a.buffer_id == kInvalidBufferId || b.buffer_id == kInvalidBufferId) return false;
    if (a.buffer_id != b.buffer_id) return false;
    if (a.length_bytes == 0 || b.length_bytes == 0) return false;
    uint64_t a_end = 0;
    uint64_t b_end = 0;
    if (!checked_add_u64(a.offset_bytes, a.length_bytes, a_end) ||
        !checked_add_u64(b.offset_bytes, b.length_bytes, b_end)) {
        return true;
    }
    return a.offset_bytes < b_end && b.offset_bytes < a_end;
}

bool validate_projection_view(const ProjectionView &view, ComputeError &err) {
    err = ComputeError{};
    if (!validate_k512_shape(view.rows, view.k, err)) {
        return false;
    }
    if (view.output_flags == 0 || (view.output_flags & ~(kOutputBf16 | kOutputF32)) != 0) {
        return set_err(err, "output_flags", "output_flags must enable kOutputBf16 and/or kOutputF32 only");
    }

    const uint64_t rows_u = static_cast<uint64_t>(view.rows);
    const uint64_t k_u = static_cast<uint64_t>(view.k);

    if (view.layout == WeightLayout::kBf16RowMajor) {
        if (view.exception_mode != ExceptionBindingMode::kNone) {
            return set_err(err, "exception_mode", "BF16 layout requires exception_mode == none");
        }
        if (view.exception_base != 0 || view.exception_length != 0) {
            return set_err(err, "exception_range", "BF16 layout requires zero exception_base and exception_length");
        }
        uint64_t w_elems = 0;
        uint64_t w_bytes = 0;
        if (!checked_mul_u64(rows_u, k_u, w_elems) || !checked_mul_u64(w_elems, 2ull, w_bytes)) {
            return set_err(err, "weights", "BF16 weight byte size overflows uint64");
        }
        if (!validate_buffer_slice(view.weights, w_bytes, 16ull, "weights", err)) {
            return false;
        }
    } else if (view.layout == WeightLayout::kF11K) {
        const uint64_t w_bytes = f11::expert_block_bytes(view.rows, view.k);
        if (!validate_buffer_slice(view.weights, w_bytes, 16ull, "weights", err)) {
            return false;
        }
        if (!validate_f11_k_exceptions(view.exception_mode, view.exceptions, view.exception_base,
                                       view.exception_length, err)) {
            return false;
        }
    } else {
        return set_err(err, "layout",
                       std::string("unsupported projection weight layout: ") + weight_layout_name(view.layout));
    }

    if (view.input_stride_elems != 0) {
        uint64_t stride_bytes = 0;
        if (view.input_stride_elems < k_u || (view.input_stride_elems % 8ull) != 0 ||
            !checked_mul_u64(view.input_stride_elems, 2ull, stride_bytes)) {
            return set_err(err, "input_stride",
                           "input_stride_elems must be >= k and a multiple of 8 (16-byte aligned)");
        }
    }
    if (view.output_stride_elems != 0) {
        uint64_t stride_bytes = 0;
        if (view.output_stride_elems < rows_u || !checked_mul_u64(view.output_stride_elems, 4ull, stride_bytes)) {
            return set_err(err, "output_stride", "output_stride_elems must be >= rows without uint64 overflow");
        }
    }

    uint64_t in_bytes = 0;
    if (!checked_mul_u64(k_u, 2ull, in_bytes)) {
        return set_err(err, "input", "input byte size overflows uint64");
    }
    if (!validate_buffer_slice(view.input, in_bytes, 16ull, "input", err)) {
        return false;
    }

    const bool has_bf16 = (view.output_flags & kOutputBf16) != 0;
    const bool has_f32 = (view.output_flags & kOutputF32) != 0;
    if (has_bf16) {
        uint64_t out_bytes = 0;
        if (!checked_mul_u64(rows_u, 2ull, out_bytes)) {
            return set_err(err, "output_bf16", "output_bf16 byte size overflows uint64");
        }
        if (!validate_buffer_slice(view.output_bf16, out_bytes, 2ull, "output_bf16", err)) {
            return false;
        }
    }
    if (has_f32) {
        uint64_t out_bytes = 0;
        if (!checked_mul_u64(rows_u, 4ull, out_bytes)) {
            return set_err(err, "output_f32", "output_f32 byte size overflows uint64");
        }
        if (!validate_buffer_slice(view.output_f32, out_bytes, 4ull, "output_f32", err)) {
            return false;
        }
    }

    auto check_out_no_overlap = [&](const BufferSlice &out_slice, const char *out_name) -> bool {
        if (slices_overlap(out_slice, view.weights)) {
            return set_err(err, "overlap", std::string(out_name) + " overlaps weights");
        }
        if (slices_overlap(out_slice, view.input)) {
            return set_err(err, "overlap", std::string(out_name) + " overlaps input");
        }
        if (view.layout == WeightLayout::kF11K && slices_overlap(out_slice, view.exceptions)) {
            return set_err(err, "overlap", std::string(out_name) + " overlaps exceptions");
        }
        return true;
    };

    if (has_bf16 && !check_out_no_overlap(view.output_bf16, "output_bf16")) return false;
    if (has_f32 && !check_out_no_overlap(view.output_f32, "output_f32")) return false;
    if (has_bf16 && has_f32 && slices_overlap(view.output_bf16, view.output_f32)) {
        return set_err(err, "overlap", "output_bf16 overlaps output_f32");
    }

    return true;
}

bool validate_projection_batch(const ProjectionView *views, size_t count, ComputeError &err) {
    err = ComputeError{};
    if (!views || count == 0) {
        return set_err(err, "batch", "projection batch must be non-empty");
    }
    for (size_t i = 0; i < count; ++i) {
        if (!validate_projection_view(views[i], err)) {
            return false;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        for (size_t j = i + 1; j < count; ++j) {
            auto check_pair = [&](const ProjectionView &a, const ProjectionView &b) -> bool {
                auto check_out = [&](const BufferSlice &out_s) -> bool {
                    if ((b.output_flags & kOutputBf16) != 0 && slices_overlap(out_s, b.output_bf16)) {
                        return set_err(err, "overlap", "batch outputs overlap");
                    }
                    if ((b.output_flags & kOutputF32) != 0 && slices_overlap(out_s, b.output_f32)) {
                        return set_err(err, "overlap", "batch outputs overlap");
                    }
                    if (slices_overlap(out_s, b.input) || slices_overlap(out_s, b.weights)) {
                        return set_err(err, "overlap", "batch output overlaps another view input or weights");
                    }
                    if (b.layout == WeightLayout::kF11K && slices_overlap(out_s, b.exceptions)) {
                        return set_err(err, "overlap", "batch output overlaps another view exceptions");
                    }
                    return true;
                };
                if ((a.output_flags & kOutputBf16) != 0 && !check_out(a.output_bf16)) return false;
                if ((a.output_flags & kOutputF32) != 0 && !check_out(a.output_f32)) return false;
                return true;
            };
            if (!check_pair(views[i], views[j]) || !check_pair(views[j], views[i])) {
                return false;
            }
        }
    }
    return true;
}

bool validate_decode_view(const DecodeView &view, ComputeError &err) {
    err = ComputeError{};
    if (!validate_k512_shape(view.rows, view.k, err)) {
        return false;
    }
    const uint64_t w_bytes = f11::expert_block_bytes(view.rows, view.k);
    if (!validate_buffer_slice(view.weights, w_bytes, 16ull, "weights", err)) {
        return false;
    }
    if (!validate_f11_k_exceptions(view.exception_mode, view.exceptions, view.exception_base,
                                   view.exception_length, err)) {
        return false;
    }
    uint64_t out_elems = 0;
    uint64_t out_bytes = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(view.rows), static_cast<uint64_t>(view.k), out_elems) ||
        !checked_mul_u64(out_elems, 2ull, out_bytes)) {
        return set_err(err, "output_bf16", "decoded output byte size overflows uint64");
    }
    if (!validate_buffer_slice(view.output_bf16, out_bytes, 8ull, "output_bf16", err)) {
        return false;
    }
    if (slices_overlap(view.output_bf16, view.weights) || slices_overlap(view.output_bf16, view.exceptions)) {
        return set_err(err, "overlap", "decode output overlaps weights or exceptions");
    }
    return true;
}

bool validate_swiglu_view(const SwiGluView &view, ComputeError &err) {
    err = ComputeError{};
    if (view.inter <= 0) {
        return set_err(err, "inter", "SwiGLU inter dimension must be positive");
    }
    if (view.count == 0) {
        return set_err(err, "count", "SwiGLU needs at least one gate/up vector");
    }
    if (view.output_flags == 0 || (view.output_flags & ~(kOutputBf16 | kOutputF32 | kOutputAuxF32)) != 0) {
        return set_err(err, "output_flags", "unsupported output_flags in SwiGluView");
    }
    const uint64_t inter_u = static_cast<uint64_t>(view.inter);
    const uint64_t count_u = static_cast<uint64_t>(view.count);
    uint64_t threads = 0;
    if (!checked_mul_u64(inter_u, count_u, threads) || threads > UINT32_MAX) {
        return set_err(err, "count", "SwiGLU grid inter * count exceeds uint32 limit");
    }
    const uint64_t gu_stride = view.gate_up_stride_elems != 0 ? view.gate_up_stride_elems : inter_u * 2ull;
    const uint64_t mid_stride = view.mid_stride_elems != 0 ? view.mid_stride_elems : inter_u;
    if (gu_stride < inter_u * 2ull) {
        return set_err(err, "gate_up_stride", "gate_up_stride_elems must be >= 2 * inter");
    }
    if (mid_stride < inter_u) {
        return set_err(err, "mid_stride", "mid_stride_elems must be >= inter");
    }
    const bool has_bf16 = (view.output_flags & kOutputBf16) != 0;
    const bool has_mid_f32 = (view.output_flags & kOutputF32) != 0;
    const bool has_silu_f32 = (view.output_flags & kOutputAuxF32) != 0;
    // Elements from the first vector's start to the last vector's end.
    uint64_t gu_elems = 0;
    uint64_t mid_elems = 0;
    uint64_t gu_bytes = 0;
    uint64_t mid16_bytes = 0;
    uint64_t f32_bytes = 0;
    if (!checked_mul_u64(count_u - 1ull, gu_stride, gu_elems) ||
        !checked_add_u64(gu_elems, inter_u * 2ull, gu_elems) ||
        !checked_mul_u64(count_u - 1ull, mid_stride, mid_elems) ||
        !checked_add_u64(mid_elems, inter_u, mid_elems) ||
        !checked_mul_u64(gu_elems, 2ull, gu_bytes) ||
        (has_bf16 && !checked_mul_u64(mid_elems, 2ull, mid16_bytes)) ||
        ((has_mid_f32 || has_silu_f32) && !checked_mul_u64(mid_elems, 4ull, f32_bytes))) {
        return set_err(err, "inter", "SwiGLU buffer sizes overflow uint64");
    }
    if (!validate_buffer_slice(view.gate_up_bf16, gu_bytes, 2ull, "gate_up_bf16", err)) {
        return false;
    }

    if (has_bf16 && !validate_buffer_slice(view.mid_bf16, mid16_bytes, 2ull, "mid_bf16", err)) return false;
    if (has_mid_f32 && !validate_buffer_slice(view.mid_f32, f32_bytes, 4ull, "mid_f32", err)) return false;
    if (has_silu_f32 && !validate_buffer_slice(view.silu_f32, f32_bytes, 4ull, "silu_f32", err)) return false;

    if (has_bf16 && slices_overlap(view.mid_bf16, view.gate_up_bf16)) {
        return set_err(err, "overlap", "mid_bf16 overlaps gate_up_bf16");
    }
    if (has_mid_f32 && slices_overlap(view.mid_f32, view.gate_up_bf16)) {
        return set_err(err, "overlap", "mid_f32 overlaps gate_up_bf16");
    }
    if (has_silu_f32 && slices_overlap(view.silu_f32, view.gate_up_bf16)) {
        return set_err(err, "overlap", "silu_f32 overlaps gate_up_bf16");
    }
    if (has_bf16 && has_mid_f32 && slices_overlap(view.mid_bf16, view.mid_f32)) {
        return set_err(err, "overlap", "mid_bf16 overlaps mid_f32");
    }
    if (has_bf16 && has_silu_f32 && slices_overlap(view.mid_bf16, view.silu_f32)) {
        return set_err(err, "overlap", "mid_bf16 overlaps silu_f32");
    }
    if (has_mid_f32 && has_silu_f32 && slices_overlap(view.mid_f32, view.silu_f32)) {
        return set_err(err, "overlap", "mid_f32 overlaps silu_f32");
    }
    return true;
}

bool validate_weighted_sum_view(const WeightedSumView &view, ComputeError &err) {
    err = ComputeError{};
    if (view.dim <= 0) {
        return set_err(err, "dim", "weighted sum dimension must be positive");
    }
    if (view.count == 0 || view.count > kMaxWeightedSumTerms) {
        return set_err(err, "count",
                       "weighted sum takes 1 to " + std::to_string(kMaxWeightedSumTerms) + " terms, got " +
                           std::to_string(view.count));
    }
    const uint32_t known = kOutputBf16 | kOutputF32 | kOutputTerms;
    if ((view.output_flags & (kOutputBf16 | kOutputF32)) == 0 || (view.output_flags & ~known) != 0) {
        return set_err(err, "output_flags",
                       "weighted sum needs kOutputBf16 and/or kOutputF32, optionally with kOutputTerms");
    }
    for (uint32_t t = 0; t < view.count; ++t) {
        uint32_t bits = 0;
        memcpy(&bits, &view.weights[t], sizeof(bits));
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            return set_err(err, "weights", "weight " + std::to_string(t) + " is not finite");
        }
    }
    const bool has_bf16 = (view.output_flags & kOutputBf16) != 0;
    const bool has_f32 = (view.output_flags & kOutputF32) != 0;
    const bool has_terms = (view.output_flags & kOutputTerms) != 0;
    const uint64_t dim_u = static_cast<uint64_t>(view.dim);
    const uint64_t count_u = static_cast<uint64_t>(view.count);
    const uint64_t in_stride = view.input_stride_elems != 0 ? view.input_stride_elems : dim_u;
    if (in_stride < dim_u) {
        return set_err(err, "input_stride", "input_stride_elems must be >= dim");
    }
    uint64_t in_bytes = 0;
    if (!checked_mul_u64(count_u - 1ull, in_stride, in_bytes) || !checked_add_u64(in_bytes, dim_u, in_bytes) ||
        !checked_mul_u64(in_bytes, 2ull, in_bytes)) {
        return set_err(err, "dim", "weighted sum buffer sizes overflow uint64");
    }
    uint64_t terms_bytes = 0;
    if (has_terms) {
        const uint64_t terms_stride = view.terms_stride_elems != 0 ? view.terms_stride_elems : dim_u;
        if (terms_stride < dim_u) {
            return set_err(err, "terms_stride", "terms_stride_elems must be >= dim");
        }
        if (!checked_mul_u64(count_u - 1ull, terms_stride, terms_bytes) ||
            !checked_add_u64(terms_bytes, dim_u, terms_bytes) ||
            !checked_mul_u64(terms_bytes, 2ull, terms_bytes)) {
            return set_err(err, "dim", "weighted sum buffer sizes overflow uint64");
        }
    }
    if (!validate_buffer_slice(view.inputs_bf16, in_bytes, 2ull, "inputs_bf16", err)) {
        return false;
    }
    if (has_bf16 && !validate_buffer_slice(view.sum_bf16, dim_u * 2ull, 2ull, "sum_bf16", err)) return false;
    if (has_f32 && !validate_buffer_slice(view.sum_f32, dim_u * 4ull, 4ull, "sum_f32", err)) return false;
    if (has_terms && !validate_buffer_slice(view.terms_bf16, terms_bytes, 2ull, "terms_bf16", err)) return false;

    if ((has_bf16 && slices_overlap(view.sum_bf16, view.inputs_bf16)) ||
        (has_f32 && slices_overlap(view.sum_f32, view.inputs_bf16)) ||
        (has_terms && slices_overlap(view.terms_bf16, view.inputs_bf16))) {
        return set_err(err, "overlap", "a weighted sum output overlaps inputs_bf16");
    }
    if ((has_bf16 && has_f32 && slices_overlap(view.sum_bf16, view.sum_f32)) ||
        (has_bf16 && has_terms && slices_overlap(view.sum_bf16, view.terms_bf16)) ||
        (has_f32 && has_terms && slices_overlap(view.sum_f32, view.terms_bf16))) {
        return set_err(err, "overlap", "weighted sum outputs overlap each other");
    }
    return true;
}

bool validate_combine_view(const CombineView &view, ComputeError &err) {
    err = ComputeError{};
    if (view.dim <= 0) {
        return set_err(err, "dim", "combine dimension must be positive");
    }
    const uint32_t known = kOutputBf16 | kOutputGated | kOutputAuxF32;
    if ((view.output_flags & (kOutputBf16 | kOutputGated)) == 0 || (view.output_flags & ~known) != 0) {
        return set_err(err, "output_flags",
                       "combine needs kOutputBf16 and/or kOutputGated, optionally with kOutputAuxF32");
    }
    const uint64_t vec_bytes = static_cast<uint64_t>(view.dim) * 2ull;
    const bool has_out = (view.output_flags & kOutputBf16) != 0;
    const bool has_gated = (view.output_flags & kOutputGated) != 0;
    const bool has_sig = (view.output_flags & kOutputAuxF32) != 0;
    if (!validate_buffer_slice(view.gate_bf16, 2ull, 2ull, "gate_bf16", err) ||
        !validate_buffer_slice(view.shared_bf16, vec_bytes, 2ull, "shared_bf16", err)) {
        return false;
    }
    if (has_out && (!validate_buffer_slice(view.routed_bf16, vec_bytes, 2ull, "routed_bf16", err) ||
                    !validate_buffer_slice(view.out_bf16, vec_bytes, 2ull, "out_bf16", err))) {
        return false;
    }
    if (has_gated && !validate_buffer_slice(view.gated_bf16, vec_bytes, 2ull, "gated_bf16", err)) return false;
    if (has_sig && !validate_buffer_slice(view.sig_f32, 4ull, 4ull, "sig_f32", err)) return false;

    // Threads of one dispatch run in no order: an output that overlaps an input, or another
    // output, would be read or written while another thread writes it.
    const BufferSlice *inputs[3] = {&view.gate_bf16, &view.shared_bf16, has_out ? &view.routed_bf16 : nullptr};
    const BufferSlice *outputs[3] = {has_out ? &view.out_bf16 : nullptr, has_gated ? &view.gated_bf16 : nullptr,
                                     has_sig ? &view.sig_f32 : nullptr};
    for (int o = 0; o < 3; ++o) {
        if (!outputs[o]) continue;
        for (const BufferSlice *in : inputs) {
            if (in && slices_overlap(*outputs[o], *in)) {
                return set_err(err, "overlap", "a combine output overlaps an input");
            }
        }
        for (int p = 0; p < o; ++p) {
            if (outputs[p] && slices_overlap(*outputs[o], *outputs[p])) {
                return set_err(err, "overlap", "combine outputs overlap each other");
            }
        }
    }
    return true;
}

bool InFlightLedger::check_available(const std::vector<SliceUse> &uses, ComputeError &err) const {
    err = ComputeError{};
    for (const Entry &other : entries_) {
        for (const SliceUse &mine : uses) {
            for (const SliceUse &theirs : other.uses) {
                if ((mine.write || theirs.write) && slices_overlap(mine.slice, theirs.slice)) {
                    return set_err(err, "in_flight",
                                   std::string(mine.write ? "written" : "read") + " range [" +
                                       std::to_string(mine.slice.offset_bytes) + ", +" +
                                       std::to_string(mine.slice.length_bytes) + ") is " +
                                       (theirs.write ? "written" : "read") + " by submission " +
                                       std::to_string(other.submission) + ", which has not completed");
                }
            }
        }
    }
    return true;
}

bool InFlightLedger::admit(uint64_t submission, const std::vector<SliceUse> &uses, ComputeError &err) {
    err = ComputeError{};
    for (const Entry &other : entries_) {
        if (other.submission == submission) {
            return set_err(err, "in_flight", "submission " + std::to_string(submission) + " is already in flight");
        }
    }
    if (!check_available(uses, err)) {
        return false;
    }
    entries_.push_back(Entry{submission, uses});
    return true;
}

void InFlightLedger::release(uint64_t submission) {
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                  [&](const Entry &e) { return e.submission == submission; }),
                   entries_.end());
}

namespace {

// What both checks of a block share: its shape, its place in the buffer and its exception range.
// `blk_bytes` receives the block's size.
bool validate_f11_k_block_place(const uint8_t *buffer,
                                uint64_t buffer_bytes,
                                const F11KBinding &binding,
                                uint64_t &blk_bytes,
                                ComputeError &err) {
    err = ComputeError{};
    if (!validate_k512_shape(binding.rows, binding.k, err)) {
        return false;
    }
    if (!buffer) {
        return set_err(err, "weights", "null weight buffer");
    }
    if ((binding.offset_bytes % 16ull) != 0) {
        return set_err(err, "weights",
                       "block offset " + std::to_string(binding.offset_bytes) + " is not aligned to 16 bytes");
    }
    blk_bytes = f11::expert_block_bytes(binding.rows, binding.k);
    uint64_t blk_end = 0;
    if (!checked_add_u64(binding.offset_bytes, blk_bytes, blk_end) || blk_end > buffer_bytes) {
        return set_err(err, "weights",
                       "block [" + std::to_string(binding.offset_bytes) + ", +" + std::to_string(blk_bytes) +
                           ") exceeds buffer size " + std::to_string(buffer_bytes));
    }
    uint64_t exc_end = 0;
    if (!checked_add_u64(binding.exception_base, binding.exception_length, exc_end) || exc_end > 0x100000000ull) {
        return set_err(err, "exception_range", "exception_base + exception_length overflows or exceeds 4 GiB RecK range");
    }
    return true;
}

}  // namespace

bool validate_f11_k_block_records(const uint8_t *buffer,
                                  uint64_t buffer_bytes,
                                  const F11KBinding &binding,
                                  ComputeError &err) {
    uint64_t blk_bytes = 0;
    if (!validate_f11_k_block_place(buffer, buffer_bytes, binding, blk_bytes, err)) {
        return false;
    }
    // The records sit after the dense bytes, inside the block whose bounds were just checked.
    if (!f11::records_ok_k(buffer + binding.offset_bytes, binding.rows, binding.k, binding.exception_base,
                           binding.exception_length)) {
        return set_err(err, "f11_records",
                       "row records do not chain over exception range [" + std::to_string(binding.exception_base) +
                           ", +" + std::to_string(binding.exception_length) + ")");
    }
    return true;
}

bool validate_f11_k_exception_guard(F11KBlockCheck check,
                                    ExceptionBindingMode mode,
                                    const BufferSlice &exceptions,
                                    uint64_t exception_base,
                                    uint64_t exception_length,
                                    int32_t k,
                                    ComputeError &err) {
    err = ComputeError{};
    if (check == F11KBlockCheck::kFullScan) {
        return true;
    }
    if (check != F11KBlockCheck::kRecords) {
        return set_err(err, "check", "unknown F11 K block check " + std::to_string(static_cast<int>(check)));
    }
    // Where the block's exceptions end inside the slice: a global list is indexed from its start,
    // a bounded window from the block's base.
    uint64_t logical_end = exception_length;
    if (mode == ExceptionBindingMode::kGlobalList && !checked_add_u64(exception_base, exception_length, logical_end)) {
        return set_err(err, "exception_range", "exception_base + exception_length overflows uint64");
    }
    const uint64_t guard = f11_k_records_overrun_bytes(k);
    uint64_t need = 0;
    if (!checked_add_u64(logical_end, guard, need)) {
        return set_err(err, "exceptions", "exception guard bound overflows uint64");
    }
    if (exceptions.length_bytes < need) {
        return set_err(err, "exceptions",
                       "a block bound by its records needs " + std::to_string(guard) +
                           " readable bytes after its exception range: the range ends at " +
                           std::to_string(logical_end) + " of a slice of " + std::to_string(exceptions.length_bytes) +
                           " bytes");
    }
    return true;
}

bool validate_f11_k_block(const uint8_t *buffer,
                          uint64_t buffer_bytes,
                          const F11KBinding &binding,
                          ComputeError &err) {
    uint64_t blk_bytes = 0;
    if (!validate_f11_k_block_place(buffer, buffer_bytes, binding, blk_bytes, err)) {
        return false;
    }
    stbl::metal::weights::Error werr;
    if (!stbl::metal::weights::WeightStore::validate_k_codes(
            buffer + binding.offset_bytes, blk_bytes, binding.rows, binding.k,
            binding.exception_base, binding.exception_length, werr)) {
        return set_err(err, "f11_records",
                       "packed block does not fit exception range [" + std::to_string(binding.exception_base) +
                           ", +" + std::to_string(binding.exception_length) + "): " + werr.format());
    }
    return true;
}

uint64_t f11_k_binding_span_bytes(const F11KBinding &binding) {
    ComputeError shape_err;
    if (validate_k512_shape(binding.rows, binding.k, shape_err)) {
        return f11::expert_block_bytes(binding.rows, binding.k);
    }
    return 1ull;
}

void F11KBindingTable::erase_overlapping(const F11KBinding &binding) {
    // An unsupported shape has no block size; it still drops a binding covering its offset.
    const uint64_t span = f11_k_binding_span_bytes(binding);
    uint64_t end = 0;
    if (!checked_add_u64(binding.offset_bytes, span, end)) {
        end = UINT64_MAX;
    }
    bindings_.erase(std::remove_if(bindings_.begin(), bindings_.end(),
                                   [&](const Entry &e) {
                                       // Bounds were checked when e was bound, so this cannot overflow.
                                       const uint64_t b_end =
                                           e.binding.offset_bytes + f11::expert_block_bytes(e.binding.rows, e.binding.k);
                                       return e.binding.offset_bytes < end && binding.offset_bytes < b_end;
                                   }),
                    bindings_.end());
}

bool F11KBindingTable::insert_validated(const F11KBinding &binding, ComputeError &err) {
    return insert_validated(binding, F11KBlockCheck::kFullScan, err);
}

bool F11KBindingTable::insert_validated(const F11KBinding &binding, F11KBlockCheck check, ComputeError &err) {
    err = ComputeError{};
    if (check != F11KBlockCheck::kFullScan && check != F11KBlockCheck::kRecords) {
        return set_err(err, "check", "unknown F11 K block check " + std::to_string(static_cast<int>(check)));
    }
    if (!validate_k512_shape(binding.rows, binding.k, err)) {
        return false;
    }
    uint64_t end = 0;
    if (!checked_add_u64(binding.offset_bytes, f11::expert_block_bytes(binding.rows, binding.k), end)) {
        return set_err(err, "weights", "block offset + size overflows uint64");
    }
    erase_overlapping(binding);
    if (next_token_ == UINT64_MAX) {
        return set_err(err, "f11_binding", "F11 K binding token counter exhausted");
    }
    const auto pos = std::upper_bound(bindings_.begin(), bindings_.end(), binding.offset_bytes,
                                      [](uint64_t off, const Entry &e) { return off < e.binding.offset_bytes; });
    bindings_.insert(pos, Entry{binding, next_token_++, check});
    return true;
}

bool F11KBindingTable::bind(const uint8_t *buffer,
                            uint64_t buffer_bytes,
                            const F11KBinding &binding,
                            ComputeError &err) {
    erase_overlapping(binding);
    if (!validate_f11_k_block(buffer, buffer_bytes, binding, err)) {
        return false;
    }
    return insert_validated(binding, err);
}

bool F11KBindingTable::match(const BufferSlice &weights,
                             int32_t rows,
                             int32_t k,
                             uint64_t exception_base,
                             uint64_t exception_length,
                             ComputeError &err,
                             F11KBindingToken *out_token,
                             F11KBlockCheck *out_check) const {
    err = ComputeError{};
    if (out_token) *out_token = kInvalidF11KBindingToken;
    if (out_check) *out_check = F11KBlockCheck::kFullScan;
    const auto it = std::lower_bound(bindings_.begin(), bindings_.end(), weights.offset_bytes,
                                     [](const Entry &e, uint64_t off) { return e.binding.offset_bytes < off; });
    if (it == bindings_.end() || it->binding.offset_bytes != weights.offset_bytes) {
        return set_err(err, "f11_binding",
                       "weights offset " + std::to_string(weights.offset_bytes) +
                           " has no validated F11 K binding (bind the block at load time)");
    }
    if (it->binding.rows != rows || it->binding.k != k) {
        return set_err(err, "f11_binding",
                       "view shape " + std::to_string(rows) + "x" + std::to_string(k) +
                           " differs from the validated block " + std::to_string(it->binding.rows) + "x" +
                           std::to_string(it->binding.k));
    }
    if (it->binding.exception_base != exception_base || it->binding.exception_length != exception_length) {
        return set_err(err, "f11_binding",
                       "view exception range [" + std::to_string(exception_base) + ", +" +
                           std::to_string(exception_length) + ") differs from the validated range [" +
                           std::to_string(it->binding.exception_base) + ", +" +
                           std::to_string(it->binding.exception_length) + ")");
    }
    if (out_token) *out_token = it->token;
    if (out_check) *out_check = it->check;
    return true;
}

bool F11KBindingTable::has_token(uint64_t offset_bytes, F11KBindingToken token, ComputeError &err) const {
    err = ComputeError{};
    if (token == kInvalidF11KBindingToken) {
        return set_err(err, "f11_binding",
                       "weights offset " + std::to_string(offset_bytes) +
                           " has no validated F11 K binding token");
    }
    const auto it = std::lower_bound(bindings_.begin(), bindings_.end(), offset_bytes,
                                     [](const Entry &e, uint64_t off) { return e.binding.offset_bytes < off; });
    if (it == bindings_.end() || it->binding.offset_bytes != offset_bytes || it->token != token) {
        return set_err(err, "f11_binding",
                       "F11 K binding at offset " + std::to_string(offset_bytes) +
                           " was replaced or invalidated after encode");
    }
    return true;
}

bool f11_k_group_stage_words(const uint8_t *records,
                             int32_t rows,
                             uint64_t exc_base_sub,
                             std::vector<uint32_t> &group_words,
                             ComputeError &err) {
    err = ComputeError{};
    group_words.clear();
    if (!records || rows < 4 || (rows % 4) != 0) {
        return set_err(err, "f11_records", "group stage words need the records of a block with rows % 4 == 0");
    }
    group_words.reserve(static_cast<size_t>(rows / 4));
    for (int32_t g = 0; g < rows / 4; ++g) {
        f11::RecK first{}, last{};
        memcpy(&first, records + static_cast<size_t>(g) * 4u * f11::kRecK, sizeof(first));
        memcpy(&last, records + (static_cast<size_t>(g) * 4u + 3u) * f11::kRecK, sizeof(last));
        if (first.start < exc_base_sub || last.start < first.start) {
            return set_err(err, "f11_records",
                           "row records of SIMD-group " + std::to_string(g) + " do not fit exception base " +
                               std::to_string(exc_base_sub));
        }
        const uint64_t s0a = (static_cast<uint64_t>(first.start) - exc_base_sub) & ~3ull;
        const uint64_t s1 = (static_cast<uint64_t>(last.start) - exc_base_sub) + last.n;
        group_words.push_back(static_cast<uint32_t>(((s1 - s0a) >> 2) + 2ull));
    }
    return true;
}

F11PathCheck check_f11_k_path_words(const std::vector<uint32_t> &group_words,
                                    uint32_t stage_words,
                                    const uint32_t *gpu_words) {
    F11PathCheck c;
    c.groups = static_cast<uint32_t>(group_words.size());
    for (uint32_t g = 0; g < c.groups; ++g) {
        const uint32_t expected = f11_k_path_word(group_words[g], stage_words);
        const uint32_t actual = gpu_words[g];
        c.max_words = std::max(c.max_words, group_words[g]);
        if ((expected & kF11PathDirectBit) != 0u) ++c.predicted_direct;
        if ((actual & kF11PathDirectBit) != 0u) ++c.gpu_direct;
        if (expected != actual) {
            if (c.mismatches == 0) {
                c.first_mismatch_group = g;
                c.expected_word = expected;
                c.actual_word = actual;
            }
            ++c.mismatches;
        }
    }
    return c;
}

bool validate_path_stats_slice(const ProjectionView &view, const BufferSlice &stats, ComputeError &err) {
    err = ComputeError{};
    if (view.layout != WeightLayout::kF11K) {
        return set_err(err, "path_stats", "path stats are written by F11 K kernels only");
    }
    if (view.rows < 4) {
        return set_err(err, "path_stats", "path stats need a validated view");
    }
    const uint64_t need = static_cast<uint64_t>(view.rows / 4) * 4ull;
    if (!validate_buffer_slice(stats, need, 4ull, "path_stats", err)) {
        return false;
    }
    const bool has_bf16 = (view.output_flags & kOutputBf16) != 0;
    const bool has_f32 = (view.output_flags & kOutputF32) != 0;
    if (slices_overlap(stats, view.weights) || slices_overlap(stats, view.exceptions) ||
        slices_overlap(stats, view.input) ||
        (has_bf16 && slices_overlap(stats, view.output_bf16)) ||
        (has_f32 && slices_overlap(stats, view.output_f32))) {
        return set_err(err, "overlap", "path_stats overlaps a buffer of the dispatch");
    }
    return true;
}

bool validate_expert_slot_partition(const stbl::metal::weights::ExpertDescriptor &desc,
                                    uint64_t expected_slot_bytes_or_zero,
                                    ComputeError &err) {
    err = ComputeError{};
    if (desc.projections.size() != 2) {
        return set_err(err, "projections", "expected exactly 2 projections in expert slot");
    }
    if (desc.slot_range.file_id == stbl::metal::weights::kInvalidFileId ||
        desc.slot_range.file_id != desc.layer_file_id ||
        desc.slot_range.length == 0) {
        return set_err(err, "slot_range", "invalid expert slot file range");
    }
    if (expected_slot_bytes_or_zero != 0 && desc.slot_range.length != expected_slot_bytes_or_zero) {
        return set_err(err, "slot_range",
                       "slot_range length " + std::to_string(desc.slot_range.length) +
                           " != expected " + std::to_string(expected_slot_bytes_or_zero));
    }

    const auto &p0 = desc.projections[0];
    const auto &p1 = desc.projections[1];
    if (p0.relative_offset != 0 || p0.packed_bytes == 0 || p1.packed_bytes == 0) {
        return set_err(err, "partition", "projection packed offsets or sizes are invalid");
    }
    if (p1.relative_offset != p0.packed_bytes) {
        return set_err(err, "partition", "projection 1 does not immediately follow projection 0");
    }
    uint64_t sum_packed = 0;
    if (!checked_add_u64(p0.packed_bytes, p1.packed_bytes, sum_packed) || sum_packed != desc.slot_range.length) {
        return set_err(err, "partition", "projection packed sizes do not sum to slot length");
    }

    for (size_t i = 0; i < 2; ++i) {
        const auto &p = desc.projections[i];
        uint64_t expected_off = 0;
        if (p.packed_range.file_id != desc.slot_range.file_id ||
            !checked_add_u64(desc.slot_range.offset, p.relative_offset, expected_off) ||
            p.packed_range.offset != expected_off ||
            p.packed_range.length != p.packed_bytes) {
            return set_err(err, "partition", "projection packed_range disagrees with slot partition");
        }
        if (p.exception_range.file_id != desc.combined_exception_range.file_id) {
            return set_err(err, "exception_partition", "projection exception file_id disagrees with slot");
        }
    }

    if (p0.exception_range.offset != desc.combined_exception_range.offset) {
        return set_err(err, "exception_partition", "projection 0 exception offset disagrees with slot start");
    }
    uint64_t p0_exc_end = 0;
    uint64_t sum_exc = 0;
    if (!checked_add_u64(p0.exception_range.offset, p0.exception_range.length, p0_exc_end) ||
        p1.exception_range.offset != p0_exc_end ||
        !checked_add_u64(p0.exception_range.length, p1.exception_range.length, sum_exc) ||
        sum_exc != desc.combined_exception_range.length) {
        return set_err(err, "exception_partition", "projection exception ranges do not partition combined slot exceptions");
    }

    return true;
}

}  // namespace stbl::metal::compute
