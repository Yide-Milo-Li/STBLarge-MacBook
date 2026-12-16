#pragma STDC FP_CONTRACT OFF

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "metal/weights/store.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::weights;

int g_failures = 0;

void fail(const char *name, const std::string &msg) {
    fprintf(stderr, "FAIL [%s]: %s\n", name, msg.c_str());
    ++g_failures;
}

#define CHECK(cond, name, msg)            \
    do {                                  \
        if (!(cond)) fail((name), (msg)); \
    } while (0)

void test_bf16_rne() {
    struct Case {
        uint32_t in_bits;
        uint16_t want;
        const char *label;
    };
    const Case cases[] = {
        {0x3f800000u, 0x3f80u, "+1.0 exact"},
        {0x3f808000u, 0x3f80u, "halfway even +"},
        {0x3f818000u, 0x3f82u, "halfway odd +"},
        {0xbf808000u, 0xbf80u, "halfway even -"},
        {0xbf818000u, 0xbf82u, "halfway odd -"},
        {0x3f807fffu, 0x3f80u, "below halfway even"},
        {0x3f808001u, 0x3f81u, "above halfway even"},
        {0x3f817fffu, 0x3f81u, "below halfway odd"},
        {0x3f818001u, 0x3f82u, "above halfway odd"},
        {0x00000000u, 0x0000u, "+0.0"},
        {0x80000000u, 0x8000u, "-0.0"},
        {0x80000001u, 0x8000u, "tiny negative -> -0.0"},
        {0x00000001u, 0x0000u, "tiny positive -> +0.0"},
        {0x00008000u, 0x0000u, "subnormal halfway even"},
        {0x00018000u, 0x0002u, "subnormal halfway odd"},
        {0x007f8000u, 0x0080u, "subnormal carry to normal"},
        {0x7f7f7fffu, 0x7f7fu, "max finite below halfway"},
        {0x7f7f8000u, 0x7f80u, "max finite overflow -> +Inf"},
        {0xff7f8000u, 0xff80u, "min finite overflow -> -Inf"},
        {0x7f800000u, 0x7f80u, "+Inf"},
        {0xff800000u, 0xff80u, "-Inf"},
        {0x7fc00000u, 0x7fc0u, "qNaN"},
        {0x7f800001u, 0x7fc0u, "sNaN quietened"},
        {0x7fffffffu, 0x7fffu, "max positive NaN"},
        {0xffffffffu, 0xffffu, "max negative NaN"},
    };
    for (const auto &c : cases) {
        const uint16_t got = f32_to_bf16_rne(f32_from_bits(c.in_bits));
        char msg[64];
        snprintf(msg, sizeof msg, "got 0x%04x, want 0x%04x", got, c.want);
        CHECK(got == c.want, c.label, msg);
    }
}

void test_gemv_bf16_ref() {
    // 1. Hand-computed basis vectors, cancellation, signed zero, and order sensitivity.
    const int32_t rows = 8;
    const int32_t k = 64;
    std::vector<uint16_t> w(static_cast<size_t>(rows) * k, 0x0000u);
    std::vector<uint16_t> x(k, 0x3f80u);  // all 1.0f

    // Row 0: basis vector e_0 = 2.5 (0x4020) -> 2.5
    w[0 * k + 0] = 0x4020u;
    // Row 1: basis vector e_31 = -3.25 (0xc050) -> -3.25
    w[1 * k + 31] = 0xc050u;
    // Row 2: basis vector e_63 = 0.125 (0x3e00) -> 0.125
    w[2 * k + 63] = 0x3e00u;
    // Row 3: exact cancellation in residue 0: +1.5 (0x3fc0) at c=0, -1.5 (0xbfc0) at c=32 -> +0.0
    w[3 * k + 0] = 0x3fc0u;
    w[3 * k + 32] = 0xbfc0u;
    // Row 4: signed zero weights (-0.0) with +1.0 inputs -> +0.0 (since acc starts +0.0 and +0 + (-0) = +0)
    for (int c = 0; c < k; ++c) w[4 * k + c] = 0x8000u;
    // Row 5: order-sensitivity test (residue 0 has 1.0; residues 8, 16, 24 each have 2^-24).
    // Naive left-to-right gives 1.0f (0x3f800000); residue-mod-32 + XOR butterfly (16,8,4,2,1) gives 0x3f800001.
    w[5 * k + 0] = 0x3f80u;
    w[5 * k + 8] = 0x3380u;
    w[5 * k + 16] = 0x3380u;
    w[5 * k + 24] = 0x3380u;
    // Row 6: halfway rounding sum: 1.0 + 2^-8 (0x3f80 + 0x3b80) -> F32 0x3f808000 -> BF16 0x3f80
    w[6 * k + 0] = 0x3f80u;
    w[6 * k + 1] = 0x3b80u;
    // Row 7: halfway rounding odd: (1.0 + 2^-7) + 2^-8 -> F32 0x3f818000 -> BF16 0x3f82
    w[7 * k + 0] = 0x3f81u;
    w[7 * k + 1] = 0x3b80u;

    std::vector<float> out_f32(rows, 0.0f);
    std::vector<uint16_t> out_bf16(rows, 0);
    gemv_bf16_ref(w.data(), rows, k, x.data(), out_f32.data(), out_bf16.data());

    CHECK(f32_bits(out_f32[0]) == 0x40200000u && out_bf16[0] == 0x4020u, "ref_basis_0", "row 0 mismatch");
    CHECK(f32_bits(out_f32[1]) == 0xc0500000u && out_bf16[1] == 0xc050u, "ref_basis_31", "row 1 mismatch");
    CHECK(f32_bits(out_f32[2]) == 0x3e000000u && out_bf16[2] == 0x3e00u, "ref_basis_63", "row 2 mismatch");
    CHECK(f32_bits(out_f32[3]) == 0x00000000u && out_bf16[3] == 0x0000u, "ref_cancel", "row 3 mismatch");
    CHECK(f32_bits(out_f32[4]) == 0x00000000u && out_bf16[4] == 0x0000u, "ref_signed_zero", "row 4 mismatch");
    CHECK(f32_bits(out_f32[5]) == 0x3f800001u && out_bf16[5] == 0x3f80u, "ref_order_butterfly", "row 5 mismatch");
    CHECK(f32_bits(out_f32[6]) == 0x3f808000u && out_bf16[6] == 0x3f80u, "ref_halfway_even", "row 6 mismatch");
    CHECK(f32_bits(out_f32[7]) == 0x3f818000u && out_bf16[7] == 0x3f82u, "ref_halfway_odd", "row 7 mismatch");

    // 2. Deterministic dense vectors + FP64 diagnostic.
    const int32_t d_rows = 16;
    const int32_t d_k = 512;
    auto dw = make_dense_bf16_vec(static_cast<size_t>(d_rows) * d_k, 12345ULL, 1.5f);
    auto dx = make_dense_bf16_vec(d_k, 67890ULL, 1.0f);
    std::vector<float> df32(d_rows);
    std::vector<uint16_t> dbf16(d_rows);
    gemv_bf16_ref(dw.data(), d_rows, d_k, dx.data(), df32.data(), dbf16.data());
    const Fp64Diagnostic diag = gemv_bf16_fp64_diag(dw.data(), d_rows, d_k, dx.data(), df32.data());
    CHECK(diag.nonfinite_count == 0, "ref_dense_finite", "unexpected nonfinite in dense GEMV");
    CHECK(diag.l2_rel_err < 1e-5, "ref_dense_fp64", "FP64 diagnostic L2 error unexpectedly large");
}

void test_swiglu_bf16_ref() {
    // Elements: +0.0, -0.0, 1.5 * 1.0078125 (checks two-step BF16 rounding), large +8.0, large -8.0.
    const int32_t inter = 5;
    std::vector<uint16_t> gu = {
        0x0000u, 0x8000u, 0x3fc0u, 0x4100u, 0xc100u,  // gate
        0x3f80u, 0x3f80u, 0x3f81u, 0x4000u, 0xc000u,  // up
    };
    std::vector<uint16_t> mid_bf16(inter, 0);
    std::vector<float> mid_f32(inter, 0.0f);
    std::vector<float> silu_f32(inter, 0.0f);
    swiglu_bf16_ref(gu.data(), inter, mid_bf16.data(), mid_f32.data(), silu_f32.data());

    CHECK(f32_bits(silu_f32[0]) == 0x00000000u && mid_bf16[0] == 0x0000u, "swiglu_pos_zero", "+0.0 mismatch");
    CHECK(f32_bits(silu_f32[1]) == 0x80000000u && mid_bf16[1] == 0x8000u, "swiglu_neg_zero", "-0.0 mismatch");
    // Verify intermediate SiLU rounding step: silu(1.5) = 1.226362... -> BF16 0x3f9d (1.2265625),
    // multiplied by 0x3f81 (1.0078125) = 1.2361450... -> BF16 0x3f9e.
    const float g2 = bf16_to_f32(0x3fc0u);
    const float silu2 = g2 / (1.0f + std::exp(-g2));
    const uint16_t silu2_b = f32_to_bf16_rne(silu2);
    const uint16_t want2 = f32_to_bf16_rne(bf16_to_f32(silu2_b) * bf16_to_f32(0x3f81u));
    CHECK(mid_bf16[2] == want2, "swiglu_two_round", "two-stage rounding mismatch");
    CHECK(bf16_is_finite(mid_bf16[3]) && bf16_is_finite(mid_bf16[4]), "swiglu_finite", "expected finite");
}

void test_views_and_validators() {
    ComputeError err;
    const uint64_t f11_gu_bytes = f11::expert_block_bytes(1024, 2048);
    const uint64_t bf16_gu_bytes = 1024ull * 2048ull * 2ull;
    const uint64_t in_bytes = 2048ull * 2ull;
    const uint64_t out16_bytes = 1024ull * 2ull;
    const uint64_t out32_bytes = 1024ull * 4ull;

    const BufferId kBufW = 101;
    const BufferId kBufE = 102;
    const BufferId kBufX = 103;
    const BufferId kBufY16 = 104;
    const BufferId kBufY32 = 105;

    // 1. Valid F11 K view with offset above 4 GiB and non-contiguous physical slot.
    const uint64_t kAbove4GiB = (5ull << 30);
    const uint64_t kBigBuf = (8ull << 30);
    ProjectionView valid_f11;
    valid_f11.route_rank = 3;
    valid_f11.expert_id = 209;
    valid_f11.physical_slot = 7;
    valid_f11.rows = 1024;
    valid_f11.k = 2048;
    valid_f11.layout = WeightLayout::kF11K;
    valid_f11.weights = BufferSlice{kBufW, kBigBuf, kAbove4GiB + 4096ull, f11_gu_bytes};
    valid_f11.exception_mode = ExceptionBindingMode::kGlobalList;
    valid_f11.exceptions = BufferSlice{kBufE, 1000000000ull, 0ull, 1000000000ull};
    valid_f11.exception_base = 63075ull;
    valid_f11.exception_length = 27459ull;
    valid_f11.input = BufferSlice{kBufX, in_bytes, 0ull, in_bytes};
    valid_f11.output_bf16 = BufferSlice{kBufY16, out16_bytes, 0ull, out16_bytes};
    valid_f11.output_f32 = BufferSlice{kBufY32, out32_bytes, 0ull, out32_bytes};
    valid_f11.output_flags = kOutputBf16 | kOutputF32;
    CHECK(validate_projection_view(valid_f11, err), "val_f11_above_4g", err.format());

    // Valid bounded window with exc_len == 0 and exact slack = 8 bytes.
    ProjectionView valid_empty_b = valid_f11;
    valid_empty_b.exception_mode = ExceptionBindingMode::kBoundedWindow;
    valid_empty_b.exception_base = 12345ull;
    valid_empty_b.exception_length = 0ull;
    valid_empty_b.exceptions = BufferSlice{kBufE, 8ull, 0ull, 8ull};
    CHECK(validate_projection_view(valid_empty_b, err), "val_f11_empty_bounded", err.format());

    // Valid bounded window with logical_end % 4 == 0 and exact 8 bytes of slack.
    ProjectionView valid_exact_b = valid_f11;
    valid_exact_b.exception_mode = ExceptionBindingMode::kBoundedWindow;
    valid_exact_b.exception_base = 777ull;
    valid_exact_b.exception_length = 64ull;
    valid_exact_b.exceptions = BufferSlice{kBufE, 72ull, 0ull, 72ull};
    CHECK(validate_projection_view(valid_exact_b, err), "val_f11_exact_slack", err.format());

    // Valid BF16 view.
    ProjectionView valid_bf16;
    valid_bf16.rows = 1024;
    valid_bf16.k = 2048;
    valid_bf16.layout = WeightLayout::kBf16RowMajor;
    valid_bf16.weights = BufferSlice{kBufW, kBigBuf, kAbove4GiB, bf16_gu_bytes};
    valid_bf16.exception_mode = ExceptionBindingMode::kNone;
    valid_bf16.input = BufferSlice{kBufX, in_bytes, 0ull, in_bytes};
    valid_bf16.output_bf16 = BufferSlice{kBufY16, out16_bytes, 0ull, out16_bytes};
    valid_bf16.output_flags = kOutputBf16;
    CHECK(validate_projection_view(valid_bf16, err), "val_bf16_ok", err.format());

    // 2. Rejections (check expected err.field).
    {
        auto v = valid_f11;
        v.weights.buffer_id = kInvalidBufferId;
        CHECK(!validate_projection_view(v, err) && err.field == "weights", "rej_bad_buf_id", err.format());
    }
    {
        auto v = valid_f11;
        v.weights.offset_bytes = kAbove4GiB + 8ull;  // not 16-byte aligned
        CHECK(!validate_projection_view(v, err) && err.field == "weights", "rej_w_align", err.format());
    }
    {
        auto v = valid_f11;
        v.exceptions.offset_bytes = 2ull;  // not 4-byte aligned
        CHECK(!validate_projection_view(v, err) && err.field == "exceptions", "rej_exc_align", err.format());
    }
    {
        auto v = valid_f11;
        v.input.offset_bytes = 8ull;  // not 16-byte aligned
        v.input.buffer_bytes = in_bytes + 16ull;
        CHECK(!validate_projection_view(v, err) && err.field == "input", "rej_in_align", err.format());
    }
    {
        auto v = valid_f11;
        v.output_f32.offset_bytes = 2ull;  // not 4-byte aligned
        v.output_f32.buffer_bytes = out32_bytes + 8ull;
        CHECK(!validate_projection_view(v, err) && err.field == "output_f32", "rej_out32_align", err.format());
    }
    {
        auto v = valid_f11;
        v.output_bf16.offset_bytes = 1ull;  // not 2-byte aligned
        v.output_bf16.buffer_bytes = out16_bytes + 8ull;
        CHECK(!validate_projection_view(v, err) && err.field == "output_bf16", "rej_out16_align", err.format());
    }
    {
        auto v = valid_f11;
        v.weights.offset_bytes = UINT64_MAX - 15ull;  // overflow
        CHECK(!validate_projection_view(v, err) && err.field == "weights", "rej_u64_ov", err.format());
    }
    {
        auto v = valid_f11;
        v.exception_base = 0xfffffff0ull;
        v.exception_length = 32ull;  // > 2^32
        CHECK(!validate_projection_view(v, err) && err.field == "exception_range", "rej_exc_4g", err.format());
    }
    {
        auto v = valid_exact_b;
        v.exceptions = BufferSlice{kBufE, 71ull, 0ull, 71ull};  // 1 byte short of kSlack!
        CHECK(!validate_projection_view(v, err) && err.field == "exceptions", "rej_exc_short_slack", err.format());
    }
    {
        auto v = valid_f11;
        v.weights.length_bytes -= 16ull;
        CHECK(!validate_projection_view(v, err) && err.field == "weights", "rej_w_short", err.format());
    }
    {
        auto v = valid_f11;
        v.input_stride_elems = 2052ull;  // not multiple of 8
        CHECK(!validate_projection_view(v, err) && err.field == "input_stride", "rej_in_stride_align", err.format());
    }
    {
        auto v = valid_f11;
        v.output_stride_elems = 512ull;  // < rows
        CHECK(!validate_projection_view(v, err) && err.field == "output_stride", "rej_out_stride_small", err.format());
    }
    {
        auto v = valid_f11;
        v.rows = 1;  // unsupported 1-row shape (shared gate)
        CHECK(!validate_projection_view(v, err) && err.field == "shape", "rej_1row", err.format());
    }
    {
        auto v = valid_f11;
        v.k = 544;  // K tail unsupported in P2.2
        CHECK(!validate_projection_view(v, err) && err.field == "shape", "rej_ktail", err.format());
    }
    {
        auto v = valid_f11;
        v.layout = WeightLayout::kF11W;
        CHECK(!validate_projection_view(v, err) && err.field == "layout", "rej_f11w", err.format());
    }
    {
        auto v = valid_bf16;
        v.exception_mode = ExceptionBindingMode::kGlobalList;
        CHECK(!validate_projection_view(v, err) && err.field == "exception_mode", "rej_bf16_exc_mode", err.format());
    }
    {
        auto v = valid_f11;
        v.output_flags = kOutputAuxF32;
        CHECK(!validate_projection_view(v, err) && err.field == "output_flags", "rej_flags", err.format());
    }
    {
        // Output overlaps weights above 4 GiB.
        auto v = valid_f11;
        v.output_bf16 = BufferSlice{kBufW, kBigBuf, kAbove4GiB + 8192ull, out16_bytes};
        CHECK(!validate_projection_view(v, err) && err.field == "overlap", "rej_out_ov_w_4g", err.format());
    }
    {
        // output_bf16 overlaps output_f32.
        auto v = valid_f11;
        v.output_f32 = BufferSlice{kBufY16, out16_bytes + out32_bytes + 64ull, 512ull, out32_bytes};
        v.output_bf16.buffer_bytes = v.output_f32.buffer_bytes;
        CHECK(!validate_projection_view(v, err) && err.field == "overlap", "rej_out16_ov_out32", err.format());
    }

    // 3. Batch validation: 8 non-contiguous slots sharing input & global exceptions must PASS;
    // any overlapping outputs between ranks must FAIL.
    {
        std::vector<ProjectionView> batch(8, valid_f11);
        for (uint32_t r = 0; r < 8; ++r) {
            batch[r].route_rank = r;
            batch[r].expert_id = 255u - r * 17u;
            batch[r].physical_slot = (7u - r);
            batch[r].weights.offset_bytes = kAbove4GiB + static_cast<uint64_t>(7u - r) * 8388608ull;
            batch[r].output_bf16 = BufferSlice{kBufY16, 8ull * out16_bytes, r * out16_bytes, out16_bytes};
            batch[r].output_f32 = BufferSlice{kBufY32, 8ull * out32_bytes, r * out32_bytes, out32_bytes};
        }
        CHECK(validate_projection_batch(batch.data(), batch.size(), err), "val_batch_8", err.format());

        // Overlap rank 2 output_bf16 with rank 5 output_bf16.
        batch[5].output_bf16.offset_bytes = batch[2].output_bf16.offset_bytes + 128ull;
        CHECK(!validate_projection_batch(batch.data(), batch.size(), err) && err.field == "overlap",
              "rej_batch_ov", err.format());
    }

    // 4. DecodeView & SwiGluView validation.
    {
        DecodeView dv;
        dv.rows = 1024;
        dv.k = 2048;
        dv.weights = valid_f11.weights;
        dv.exception_mode = ExceptionBindingMode::kGlobalList;
        dv.exceptions = valid_f11.exceptions;
        dv.exception_base = valid_f11.exception_base;
        dv.exception_length = valid_f11.exception_length;
        dv.output_bf16 = BufferSlice{kBufY16, bf16_gu_bytes, 0ull, bf16_gu_bytes};
        CHECK(validate_decode_view(dv, err), "val_decode_ok", err.format());

        dv.output_bf16.offset_bytes = 4ull;  // needs 8-byte alignment
        dv.output_bf16.buffer_bytes = bf16_gu_bytes + 8ull;
        CHECK(!validate_decode_view(dv, err) && err.field == "output_bf16", "rej_decode_align", err.format());
    }
    {
        SwiGluView sv;
        sv.inter = 512;
        sv.gate_up_bf16 = BufferSlice{kBufX, 2048ull, 0ull, 2048ull};
        sv.mid_bf16 = BufferSlice{kBufY16, 1024ull, 0ull, 1024ull};
        sv.output_flags = kOutputBf16;
        CHECK(validate_swiglu_view(sv, err), "val_swiglu_ok", err.format());

        sv.mid_bf16 = sv.gate_up_bf16;
        CHECK(!validate_swiglu_view(sv, err) && err.field == "overlap", "rej_swiglu_ov", err.format());
    }

    // 5. Expert slot partition check (Qwen4 4,374,528-byte slot).
    {
        const uint64_t b0 = f11::expert_block_bytes(1024, 2048);
        const uint64_t b1 = f11::expert_block_bytes(2048, 512);
        CHECK(b0 == 2899968ull && b1 == 1474560ull && b0 + b1 == 4374528ull,
              "qwen4_slot_math", "unexpected Qwen4 slot math");

        ExpertDescriptor ed;
        ed.layer_file_id = 3;
        ed.slot_range = ByteRange{3, 4374528ull * 5ull, 4374528ull};
        ed.combined_exception_range = ByteRange{10, 63075ull, 27459ull + 12345ull};
        ExpertProjectionDescriptor p0, p1;
        p0.relative_offset = 0;
        p0.packed_bytes = b0;
        p0.packed_range = ByteRange{3, ed.slot_range.offset, b0};
        p0.exception_range = ByteRange{10, 63075ull, 27459ull};
        p1.relative_offset = b0;
        p1.packed_bytes = b1;
        p1.packed_range = ByteRange{3, ed.slot_range.offset + b0, b1};
        p1.exception_range = ByteRange{10, 63075ull + 27459ull, 12345ull};
        ed.projections = {p0, p1};
        CHECK(validate_expert_slot_partition(ed, 4374528ull, err), "val_slot_part_ok", err.format());

        // Inject gap/wrong length.
        ed.projections[1].relative_offset += 16ull;
        CHECK(!validate_expert_slot_partition(ed, 4374528ull, err) && err.field == "partition",
              "rej_slot_gap", err.format());
    }
}

}  // namespace

int main() {
    test_bf16_rne();
    test_gemv_bf16_ref();
    test_swiglu_bf16_ref();
    test_views_and_validators();

    if (g_failures == 0) {
        printf("test_host: PASS (all host compute reference and validator tests passed)\n");
        return 0;
    }
    fprintf(stderr, "test_host: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
