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
#include "f11_fixtures.h"
#include "report.h"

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

// A packed block is tied to one exception range by a full check at load time; every other
// range, shape or offset must be refused both when binding and when a view is matched.
void test_f11_k_bindings() {
    const int32_t rows = 16, k = 512;
    const size_t nw = static_cast<size_t>(rows) * k;
    const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);

    // Two slots, A then B, in one weight buffer; their exceptions are consecutive in one list.
    const auto w_a = make_dense_bf16_vec(nw, 4101ULL, 1.0f);
    const auto w_b = make_dense_bf16_vec(nw, 4102ULL, 8.0f);
    std::vector<uint8_t> buf(2 * blk_bytes, 0), esc_a, esc_b;
    const uint64_t base_a = 400ull;
    CHECK(f11::encode_k(w_a.data(), rows, k, buf.data(), esc_a, base_a) && !esc_a.empty(),
          "bind_enc_a", "encode_k failed or produced no exceptions");
    const uint64_t base_b = base_a + esc_a.size();
    CHECK(f11::encode_k(w_b.data(), rows, k, buf.data() + blk_bytes, esc_b, base_b) && !esc_b.empty(),
          "bind_enc_b", "encode_k failed or produced no exceptions");
    const uint64_t len_a = esc_a.size();
    const uint64_t len_b = esc_b.size();
    const F11KBinding bind_a{0ull, rows, k, base_a, len_a};
    const F11KBinding bind_b{blk_bytes, rows, k, base_b, len_b};

    ComputeError err;
    CHECK(validate_f11_k_block(buf.data(), buf.size(), bind_a, err), "blk_a_ok", err.format());
    CHECK(validate_f11_k_block(buf.data(), buf.size(), bind_b, err), "blk_b_ok", err.format());

    const auto rejects = [&](F11KBinding b, const char *field) {
        return !validate_f11_k_block(buf.data(), buf.size(), b, err) && err.field == field;
    };
    {
        auto b = bind_a;
        b.exception_length = 0;  // exceptions present in the block, none declared
        CHECK(rejects(b, "f11_records"), "blk_rej_len_zero", err.format());
        b.exception_length = len_a - 1;
        CHECK(rejects(b, "f11_records"), "blk_rej_len_short", err.format());
        b.exception_length = len_a + 1;
        CHECK(rejects(b, "f11_records"), "blk_rej_len_long", err.format());
    }
    {
        auto b = bind_a;
        b.exception_base = base_a + 4;
        CHECK(rejects(b, "f11_records"), "blk_rej_base", err.format());
    }
    {
        auto b = bind_a;  // slot A's block with slot B's exception range
        b.exception_base = base_b;
        b.exception_length = len_b;
        CHECK(rejects(b, "f11_records"), "blk_rej_cross_slot", err.format());
    }
    {
        auto b = bind_a;
        b.offset_bytes = 8;
        CHECK(rejects(b, "weights"), "blk_rej_align", err.format());
        b.offset_bytes = 2 * blk_bytes;  // starts at the end of the buffer
        CHECK(rejects(b, "weights"), "blk_rej_bounds", err.format());
        b.offset_bytes = UINT64_MAX - 15ull;
        CHECK(rejects(b, "weights"), "blk_rej_u64_ov", err.format());
    }
    {
        auto b = bind_a;
        b.rows = 1;
        CHECK(rejects(b, "shape"), "blk_rej_shape", err.format());
    }
    {
        auto b = bind_a;
        b.exception_base = 0xfffffff0ull;
        b.exception_length = 32;
        CHECK(rejects(b, "exception_range"), "blk_rej_exc_4g", err.format());
    }
    CHECK(!validate_f11_k_block(nullptr, buf.size(), bind_a, err) && err.field == "weights",
          "blk_rej_null", err.format());
    {
        // One more exception code in the dense bytes than the records account for: the records
        // still chain over the range, but a kernel would read one byte past the row's exceptions.
        std::vector<uint8_t> tampered = buf;
        bool flipped = false;
        for (int c = 0; c < k && !flipped; ++c) {
            uint64_t ra = 0, ca = 0;
            int bit = 0;
            f11::place_k(c, k, ra, ca, bit);
            if (f11::get3(tampered.data() + ca, bit) != 7u) {
                f11::put3(tampered.data() + ca, bit, 7u);
                flipped = true;
            }
        }
        CHECK(flipped, "blk_tamper_setup", "no non-exception code found in row 0");
        CHECK(!validate_f11_k_block(tampered.data(), tampered.size(), bind_a, err) && err.field == "f11_records",
              "blk_rej_code_count", err.format());
    }

    // The table: nothing matches before a successful bind, and only the bound range matches after.
    const BufferId kBufW = 301;
    const BufferSlice ws_a{kBufW, buf.size(), 0ull, blk_bytes};
    const BufferSlice ws_b{kBufW, buf.size(), blk_bytes, blk_bytes};
    F11KBindingTable table;
    const auto no_match = [&](const BufferSlice &ws, int32_t r, int32_t kk, uint64_t base, uint64_t len) {
        return !table.match(ws, r, kk, base, len, err) && err.field == "f11_binding";
    };
    CHECK(no_match(ws_a, rows, k, base_a, len_a), "tbl_unbound", err.format());
    {
        auto b = bind_a;
        b.exception_length = 0;
        CHECK(!table.bind(buf.data(), buf.size(), b, err) && err.field == "f11_records" && table.size() == 0,
              "tbl_bind_rej", err.format());
        CHECK(no_match(ws_a, rows, k, base_a, 0ull), "tbl_rej_not_recorded", err.format());
    }
    CHECK(table.bind(buf.data(), buf.size(), bind_b, err) && table.bind(buf.data(), buf.size(), bind_a, err) &&
              table.size() == 2,
          "tbl_bind_ok", err.format());
    CHECK(table.match(ws_a, rows, k, base_a, len_a, err), "tbl_match_a", err.format());
    CHECK(table.match(ws_b, rows, k, base_b, len_b, err), "tbl_match_b", err.format());
    CHECK(no_match(ws_a, rows, k, base_a, 0ull), "tbl_rej_len_zero", err.format());
    CHECK(no_match(ws_a, rows, k, base_a, len_a - 1), "tbl_rej_len_short", err.format());
    CHECK(no_match(ws_a, rows, k, base_a + 4, len_a), "tbl_rej_base", err.format());
    CHECK(no_match(ws_a, rows, k, base_b, len_b), "tbl_rej_cross_slot_a", err.format());
    CHECK(no_match(ws_b, rows, k, base_a, len_a), "tbl_rej_cross_slot_b", err.format());
    CHECK(no_match(ws_a, 32, k, base_a, len_a), "tbl_rej_shape", err.format());
    {
        BufferSlice inside = ws_a;
        inside.offset_bytes = 16;  // inside a bound block, but not the start of one
        CHECK(no_match(inside, rows, k, base_a, len_a), "tbl_rej_offset", err.format());
    }

    // Binding again replaces: the same block is rebound, a failed rebind removes the old
    // binding, and a block that overlaps others evicts them even when it fails.
    CHECK(table.bind(buf.data(), buf.size(), bind_a, err) && table.size() == 2, "tbl_rebind", err.format());
    {
        auto b = bind_a;
        b.exception_base = base_a + 4;
        CHECK(!table.bind(buf.data(), buf.size(), b, err) && table.size() == 1, "tbl_rebind_rej", err.format());
        CHECK(no_match(ws_a, rows, k, base_a, len_a), "tbl_rebind_rej_drops_old", err.format());
        CHECK(table.match(ws_b, rows, k, base_b, len_b, err), "tbl_rebind_keeps_b", err.format());
    }
    {
        CHECK(table.bind(buf.data(), buf.size(), bind_a, err) && table.size() == 2, "tbl_rebind_a", err.format());
        const F11KBinding wide{0ull, 32, k, base_a, len_a + len_b};  // spans both slots
        CHECK(f11::expert_block_bytes(32, k) == 2 * blk_bytes, "tbl_wide_span", "unexpected block size");
        CHECK(!table.bind(buf.data(), buf.size(), wide, err) && table.size() == 0, "tbl_overlap_evicts", err.format());
    }
}

// Reports must stay valid JSON on failure, mark skipped comparisons, and name no local path.
// f11::dec4 is the reference the Metal four-value decode is ported from. Check it against
// the one-value-at-a-time decode for all 4,096 code combinations at every cursor alignment.
void test_dec4_reference() {
    uint64_t rnd = 0x1234abcdULL;
    for (uint32_t c12 = 0; c12 < 4096u; ++c12) {
        for (uint32_t align = 0; align < 4u; ++align) {
            for (int rep = 0; rep < 3; ++rep) {
                rnd = fixtures::mix64(rnd);
                const uint32_t raw = static_cast<uint32_t>(rnd);
                const uint32_t base = static_cast<uint32_t>((rnd >> 32) % 250u);
                uint8_t list[16];
                for (int i = 0; i < 16; ++i) list[i] = static_cast<uint8_t>(fixtures::mix64(rnd + i) >> 17);
                const uint32_t start = 4u + align;  // cursor inside the list, at this alignment
                uint32_t ew0 = 0, ew1 = 0;
                memcpy(&ew0, list + 4, 4);
                memcpy(&ew1, list + 8, 4);

                uint16_t want[4];
                uint32_t want_cur = start;
                for (uint32_t m = 0; m < 4u; ++m) {
                    const uint32_t code = (c12 >> (3u * m)) & 7u;
                    const uint32_t rb = (raw >> (8u * m)) & 0xffu;
                    const uint32_t e = code == 7u ? list[want_cur++] : base + code;
                    want[m] = static_cast<uint16_t>(((rb & 0x80u) << 8) | (e << 7) | (rb & 0x7fu));
                }

                uint32_t cur = start, ab = 0, cd = 0;
                f11::dec4(raw, c12, base * 0x01010101u, ew0, ew1, cur, ab, cd);
                const bool same = cur == want_cur &&
                                  (ab & 0xffffu) == want[0] && (ab >> 16) == want[1] &&
                                  (cd & 0xffffu) == want[2] && (cd >> 16) == want[3];
                if (!same) {
                    fail("dec4_reference", "c12=" + std::to_string(c12) + " align=" + std::to_string(align));
                    return;
                }
            }
        }
    }
}

void test_f11_fixtures_and_stage_words() {
    // Every code combination at every cursor alignment, once the list start takes all four
    // residues. One residue alone must not be enough, or the alignment axis tests nothing.
    {
        const auto w = fixtures::make_code_combo_matrix(77ULL);
        const int32_t rows = fixtures::kComboRows, k = fixtures::kComboK;
        std::vector<uint8_t> seen(4u * 4096u, 0);
        size_t covered_by_first = 0;
        for (uint64_t pad = 0; pad < 4; ++pad) {
            std::vector<uint8_t> blk(f11::expert_block_bytes(rows, k), 0), esc;
            const uint64_t base = 2000ull + pad;
            CHECK(f11::encode_k(w.data(), rows, k, blk.data(), esc, base), "combo_encode", "encode_k failed");
            std::vector<uint16_t> back(w.size());
            CHECK(f11::decode_k(blk.data(), rows, k, esc.data(), base, esc.size(), back.data()) && back == w,
                  "combo_roundtrip", "combo matrix does not round-trip");
            fixtures::mark_code_coverage(blk.data(), rows, k, 0ull, seen);
            if (pad == 0) {
                for (uint8_t f : seen) covered_by_first += f;
            }
        }
        size_t covered = 0;
        for (uint8_t f : seen) covered += f;
        CHECK(covered == 4u * 4096u, "combo_coverage",
              "covered " + std::to_string(covered) + " of 16384 (alignment, combination) pairs");
        CHECK(covered_by_first < 4u * 4096u, "combo_needs_all_residues", "one list start already covers every pair");
    }

    // Capacity fixtures: the row records give exactly the intended words per SIMD-group, and
    // the path words derived from them separate "at capacity" from "one over".
    for (uint32_t capacity : {32u, 64u, 96u, 128u, 256u}) {
        const std::string tag = "stage_" + std::to_string(capacity);
        const int32_t rows = fixtures::kStageRows, k = fixtures::kStageK;
        const auto w = fixtures::make_stage_capacity_matrix(capacity, 900ULL + capacity);
        const auto targets = fixtures::stage_capacity_targets(capacity);
        std::vector<uint8_t> blk(f11::expert_block_bytes(rows, k), 0), esc;
        const uint64_t base = 4000ull;
        CHECK(f11::encode_k(w.data(), rows, k, blk.data(), esc, base), tag.c_str(), "encode_k failed");
        const uint8_t *records = blk.data() + f11::dense_bytes_k(rows, k);

        ComputeError err;
        std::vector<uint32_t> bounded, global, shifted;
        CHECK(f11_k_group_stage_words(records, rows, base, bounded, err) && bounded == targets,
              tag.c_str(), "bounded-window words differ from the fixture's targets");
        CHECK(f11_k_group_stage_words(records, rows, 0ull, global, err) && global == targets,
              tag.c_str(), "global-list words differ from the fixture's targets (base is a multiple of 4)");
        CHECK(!f11_k_group_stage_words(records, rows, base + 1ull, shifted, err) && err.field == "f11_records",
              tag.c_str(), "a base above the first record was accepted");

        std::vector<uint32_t> gpu(targets.size());
        for (size_t g = 0; g < targets.size(); ++g) gpu[g] = f11_k_path_word(targets[g], capacity);
        F11PathCheck pc = check_f11_k_path_words(bounded, capacity, gpu.data());
        CHECK(pc.groups == 8u && pc.mismatches == 0u && pc.predicted_direct == 3u && pc.gpu_direct == 3u &&
                  pc.max_words == 2u * capacity + 3u,
              tag.c_str(), "path words of a matching kernel were not accepted");
        CHECK((gpu[0] & kF11PathDirectBit) == 0u && (gpu[1] & kF11PathDirectBit) != 0u,
              tag.c_str(), "at-capacity group is not staged or one-over group is not direct");

        // A kernel that sent the at-capacity group to the direct path must be reported.
        gpu[0] |= kF11PathDirectBit;
        pc = check_f11_k_path_words(bounded, capacity, gpu.data());
        CHECK(pc.mismatches == 1u && pc.first_mismatch_group == 0u && pc.gpu_direct == 4u &&
                  pc.expected_word == capacity && pc.actual_word == (capacity | kF11PathDirectBit),
              tag.c_str(), "a forced direct read was not reported as a path mismatch");

        // No staging at all: every group is direct, whatever it needs.
        for (size_t g = 0; g < targets.size(); ++g) gpu[g] = f11_k_path_word(targets[g], 0u);
        pc = check_f11_k_path_words(bounded, 0u, gpu.data());
        CHECK(pc.mismatches == 0u && pc.predicted_direct == 8u, tag.c_str(), "stage_words 0 must predict direct reads");
    }

    // The alignment is taken after the base is subtracted: the same records can need another
    // number of words under the global list than under a bounded window.
    {
        f11::RecK recs[4] = {};
        recs[0].start = 1003u;
        recs[1].start = 1003u;
        recs[2].start = 1003u;
        recs[3].start = 1003u;
        recs[3].n = 2;
        ComputeError err;
        std::vector<uint32_t> bounded, global;
        CHECK(f11_k_group_stage_words(reinterpret_cast<const uint8_t *>(recs), 4, 1003ull, bounded, err) &&
                  f11_k_group_stage_words(reinterpret_cast<const uint8_t *>(recs), 4, 0ull, global, err) &&
                  bounded.size() == 1 && bounded[0] == 2u && global[0] == 3u,
              "stage_words_alignment", "expected 2 words bounded and 3 words global");
    }

    CHECK(f11_gemv_variant_supported(kF11ControlVariant) &&
              f11_gemv_variant_supported(F11GemvVariant{F11DecodeKind::kDec4Words, 0u}) &&
              !f11_gemv_variant_supported(F11GemvVariant{F11DecodeKind::kScalar, 100u}),
          "variant_supported", "variant table mismatch");
    CHECK(f11_gemv_variant_name(kF11ControlVariant) == "scalar_s256" &&
              f11_gemv_variant_name(F11GemvVariant{F11DecodeKind::kDec4Words, 0u}) == "dec4w_s0" &&
              f11_gemv_variant_name(F11GemvVariant{F11DecodeKind::kDec4Bytes, 96u}) == "dec4b_s96",
          "variant_name", "variant names must match the kernel names");
}

void test_path_stats_slice() {
    ProjectionView v;
    v.rows = 16;
    v.k = 512;
    v.layout = WeightLayout::kF11K;
    v.weights = BufferSlice{1, 1 << 20, 0, 1 << 16};
    v.exceptions = BufferSlice{2, 4096, 0, 4096};
    v.input = BufferSlice{3, 4096, 0, 1024};
    v.output_bf16 = BufferSlice{4, 4096, 0, 32};
    v.output_f32 = BufferSlice{4, 4096, 64, 64};
    v.output_flags = kOutputBf16 | kOutputF32;

    ComputeError err;
    CHECK(validate_path_stats_slice(v, BufferSlice{5, 64, 0, 16}, err), "path_stats_ok", err.format());
    CHECK(!validate_path_stats_slice(v, BufferSlice{5, 64, 0, 12}, err) && err.field == "path_stats",
          "path_stats_short", "a slice shorter than rows / 4 words was accepted");
    CHECK(!validate_path_stats_slice(v, BufferSlice{5, 64, 2, 16}, err) && err.field == "path_stats",
          "path_stats_align", "a misaligned slice was accepted");
    CHECK(!validate_path_stats_slice(v, BufferSlice{4, 4096, 96, 16}, err) && err.field == "overlap",
          "path_stats_overlap_f32", "a slice inside output_f32 was accepted");
    CHECK(!validate_path_stats_slice(v, BufferSlice{2, 4096, 128, 16}, err) && err.field == "overlap",
          "path_stats_overlap_exc", "a slice inside the exceptions was accepted");
    ProjectionView bf16 = v;
    bf16.layout = WeightLayout::kBf16RowMajor;
    CHECK(!validate_path_stats_slice(bf16, BufferSlice{5, 64, 0, 16}, err) && err.field == "path_stats",
          "path_stats_bf16", "path stats were accepted for a BF16 view");
}

void test_report_helpers() {
    using namespace stbl::metal::compute::report;

    CHECK(json_f32(f32_from_bits(0x7fc00000u)) == "null", "json_f32_nan", json_f32(f32_from_bits(0x7fc00000u)));
    CHECK(json_f32(f32_from_bits(0x7f800000u)) == "null", "json_f32_inf", json_f32(f32_from_bits(0x7f800000u)));
    CHECK(json_f32(f32_from_bits(0xff800000u)) == "null", "json_f32_ninf", json_f32(f32_from_bits(0xff800000u)));
    CHECK(json_f32(1.5f) == "1.5", "json_f32_finite", json_f32(1.5f));
    CHECK(json_f32(f32_from_bits(0xbe443c90u)) == "-0.19163728", "json_f32_digits",
          json_f32(f32_from_bits(0xbe443c90u)));
    CHECK(json_f64_sci(std::nan("")) == "null", "json_f64_nan", json_f64_sci(std::nan("")));
    CHECK(json_f64_sci(HUGE_VAL) == "null", "json_f64_inf", json_f64_sci(HUGE_VAL));
    CHECK(json_f64_sci(7.471496e-08) == "7.471496e-08", "json_f64_finite", json_f64_sci(7.471496e-08));

    CHECK(json_count(false, 0) == "null" && json_count(false, 5) == "null", "json_count_skipped", "want null");
    CHECK(json_count(true, 0) == "0" && json_count(true, 5) == "5", "json_count_ran", "want the count");

    CHECK(json_escape("a\"b\\c\n\x01") == "\"a\\\"b\\\\c\\n\\u0001\"", "json_escape", json_escape("a\"b\\c\n\x01"));

    PathRedactor redact;
    redact.add("/data/models/ckpt", "<ckpt>");
    redact.add("/data/models/ckpt.f11", "<f11>");  // extends the checkpoint path: must win over it
    redact.add("/data", "<root>");
    redact.add("", "<empty>");
    redact.add("/", "<slash>");
    const std::string redacted =
        redact.apply("cannot open /data/models/ckpt.f11/L00.f11, /data/models/ckpt/a and /data/b; see /data/models/ckpt");
    CHECK(redacted == "cannot open <f11>/L00.f11, <ckpt>/a and <root>/b; see <ckpt>", "redact_paths", redacted);

    RunHeader h;
    h.kind = "real_checkpoint_sample";
    h.run_id = "20260101T000000Z-1";
    h.started_utc = "2026-01-01T00:00:00Z";
    h.mode = "sample";
    h.seed = 7;
    h.repo_revision = "abc";
    const std::string fail_js =
        failure_report_json(h, "dispatcher_create", "kernels_path", redact.apply("cannot open file: /data/k.metal"));
    const auto has = [&](const char *needle) { return fail_js.find(needle) != std::string::npos; };
    CHECK(has("\"schema_version\": 2") && has("\"status\": \"failed\"") && has("\"passed\": false") &&
              has("\"mode\": \"sample\"") && has("\"seed\": 7") &&
              has("\"error\": {\"stage\": \"dispatcher_create\", \"field\": \"kernels_path\", "
                  "\"message\": \"cannot open file: <root>/k.metal\"}") &&
              !has("/data"),
          "failure_report", fail_js);
    h.mode.clear();
    CHECK(header_json(h, true).find("\"mode\"") == std::string::npos &&
              header_json(h, true).find("\"status\": \"passed\"") != std::string::npos,
          "header_no_mode", header_json(h, true));
}

}  // namespace

int main() {
    test_bf16_rne();
    test_gemv_bf16_ref();
    test_swiglu_bf16_ref();
    test_views_and_validators();
    test_f11_k_bindings();
    test_dec4_reference();
    test_f11_fixtures_and_stage_words();
    test_path_stats_slice();
    test_report_helpers();

    if (g_failures == 0) {
        printf("test_host: PASS (all host compute reference and validator tests passed)\n");
        return 0;
    }
    fprintf(stderr, "test_host: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
