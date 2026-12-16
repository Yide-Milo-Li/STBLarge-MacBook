#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/resident_stage.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "models/qwen4_moe/metal/routed_experts.h"
#include "f11_fixtures.h"
#include "real_coverage.h"
#include "report.h"
#include "routed_fixtures.h"
#include "sublayer_compare.h"
#include "sublayer_fixtures.h"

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
    CHECK(f11_k_binding_span_bytes(bind_a) == blk_bytes &&
              f11_k_binding_span_bytes(F11KBinding{0ull, 3, k, base_a, len_a}) == 1ull,
          "tbl_span_bytes", "unexpected F11KBinding span");
    {
        CHECK(table.bind(buf.data(), buf.size(), bind_a, err) &&
                  table.bind(buf.data(), buf.size(), bind_b, err),
              "tbl_tok_setup", err.format());
        F11KBindingToken tok_a = kInvalidF11KBindingToken;
        F11KBindingToken tok_b = kInvalidF11KBindingToken;
        CHECK(table.match(ws_a, rows, k, base_a, len_a, err, &tok_a) &&
                  table.match(ws_b, rows, k, base_b, len_b, err, &tok_b) &&
                  tok_a != kInvalidF11KBindingToken && tok_b != kInvalidF11KBindingToken && tok_a != tok_b,
              "tbl_tok_match", err.format());
        CHECK(table.has_token(0ull, tok_a, err) && table.has_token(blk_bytes, tok_b, err),
              "tbl_tok_valid", err.format());
        CHECK(!table.has_token(0ull, kInvalidF11KBindingToken, err) && err.field == "f11_binding" &&
                  !table.has_token(0ull, tok_b, err) && err.field == "f11_binding" &&
                  !table.has_token(16ull, tok_a, err) && err.field == "f11_binding",
              "tbl_tok_reject", "invalid token or offset matched");

        // Disjoint rebind rotates only slot B's token.
        F11KBindingToken tok_b2 = kInvalidF11KBindingToken;
        CHECK(table.bind(buf.data(), buf.size(), bind_b, err) &&
                  table.match(ws_b, rows, k, base_b, len_b, err, &tok_b2) &&
                  tok_b2 != kInvalidF11KBindingToken && tok_b2 != tok_b &&
                  !table.has_token(blk_bytes, tok_b, err) && err.field == "f11_binding" &&
                  table.has_token(blk_bytes, tok_b2, err) && table.has_token(0ull, tok_a, err),
              "tbl_tok_disjoint_rebind", err.format());

        // Identical-metadata rebind rotates slot A's token while preserving slot B.
        F11KBindingToken tok_a2 = kInvalidF11KBindingToken;
        CHECK(table.bind(buf.data(), buf.size(), bind_a, err) &&
                  table.match(ws_a, rows, k, base_a, len_a, err, &tok_a2) &&
                  tok_a2 != kInvalidF11KBindingToken && tok_a2 != tok_a &&
                  !table.has_token(0ull, tok_a, err) && err.field == "f11_binding" &&
                  table.has_token(0ull, tok_a2, err) && table.has_token(blk_bytes, tok_b2, err),
              "tbl_tok_same_rebind", err.format());

        // Failed rebind drops slot A's token while preserving slot B's token.
        auto bad_a = bind_a;
        bad_a.exception_base = base_a + 4;
        CHECK(!table.bind(buf.data(), buf.size(), bad_a, err) &&
                  !table.has_token(0ull, tok_a2, err) && err.field == "f11_binding" &&
                  table.has_token(blk_bytes, tok_b2, err),
              "tbl_tok_failed_rebind", err.format());

        // Overlapping wide bind evicts both tokens.
        F11KBindingToken tok_a3 = kInvalidF11KBindingToken;
        const F11KBinding wide{0ull, 32, k, base_a, len_a + len_b};
        CHECK(table.bind(buf.data(), buf.size(), bind_a, err) &&
                  table.match(ws_a, rows, k, base_a, len_a, err, &tok_a3) &&
                  !table.bind(buf.data(), buf.size(), wide, err) &&
                  !table.has_token(0ull, tok_a3, err) && err.field == "f11_binding" &&
                  !table.has_token(blk_bytes, tok_b2, err) && err.field == "f11_binding",
              "tbl_tok_wide_evict", err.format());
    }
    {
        // Staged unlocked-validation helpers preserve disjoint bindings and assign fresh tokens.
        CHECK(table.bind(buf.data(), buf.size(), bind_a, err) &&
                  table.bind(buf.data(), buf.size(), bind_b, err),
              "tbl_staged_setup", err.format());
        F11KBindingToken tok_a0 = kInvalidF11KBindingToken;
        F11KBindingToken tok_b0 = kInvalidF11KBindingToken;
        CHECK(table.match(ws_a, rows, k, base_a, len_a, err, &tok_a0) &&
                  table.match(ws_b, rows, k, base_b, len_b, err, &tok_b0),
              "tbl_staged_tokens", err.format());

        table.erase_overlapping(bind_a);
        CHECK(!table.has_token(0ull, tok_a0, err) && err.field == "f11_binding" &&
                  table.has_token(blk_bytes, tok_b0, err) && table.size() == 1,
              "tbl_erase_overlapping", err.format());

        F11KBinding bad_shape = bind_a;
        bad_shape.rows = 3;
        CHECK(!table.insert_validated(bad_shape, err) && err.field == "shape" && table.size() == 1 &&
                  table.has_token(blk_bytes, tok_b0, err),
              "tbl_insert_bad_shape", err.format());

        F11KBindingToken tok_a1 = kInvalidF11KBindingToken;
        CHECK(table.insert_validated(bind_a, err) &&
                  table.match(ws_a, rows, k, base_a, len_a, err, &tok_a1) &&
                  tok_a1 != kInvalidF11KBindingToken && tok_a1 != tok_a0 &&
                  table.has_token(0ull, tok_a1, err) && table.has_token(blk_bytes, tok_b0, err) &&
                  table.size() == 2,
              "tbl_insert_validated", err.format());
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

void test_weighted_sum_ref() {
    const auto cases = fixtures::weighted_sum_hand_cases();
    for (const auto &c : cases) {
        float w[8];
        for (uint32_t t = 0; t < 8; ++t) w[t] = f32_from_bits(c.w_bits[t]);
        uint16_t sum16 = 0xffffu;
        float sum32 = -1.0f;
        weighted_sum_bf16_ref(c.in, 1, c.count, 1, w, &sum16, &sum32, nullptr, 0);
        char msg[96];
        snprintf(msg, sizeof msg, "got f32 0x%08x bf16 0x%04x, want 0x%08x 0x%04x", f32_bits(sum32), sum16,
                 c.want_f32, c.want_bf16);
        CHECK(f32_bits(sum32) == c.want_f32 && sum16 == c.want_bf16, c.label, msg);
    }

    // Strides and the per-term output: two elements, inputs 3 apart, terms 5 apart.
    const uint16_t in[] = {0x3f80u, 0x4000u, 0xdeadu, 0x4040u, 0xbf80u, 0xdeadu, 0x3f00u, 0x3f00u};
    const float w3[] = {1.0f, 0.5f, 2.0f};
    uint16_t terms[12];
    for (auto &v : terms) v = 0xeeeeu;
    uint16_t sum16[2] = {0, 0};
    float sum32[2] = {0.0f, 0.0f};
    weighted_sum_bf16_ref(in, 3, 3, 2, w3, sum16, sum32, terms, 5);
    // d = 0: 1*1 + 3*0.5 + 0.5*2 = 3.5; d = 1: 2*1 + -1*0.5 + 0.5*2 = 2.5.
    CHECK(sum16[0] == 0x4060u && sum16[1] == 0x4020u && f32_bits(sum32[0]) == 0x40600000u, "wsum_strides",
          "strided weighted sum mismatch");
    CHECK(terms[0] == 0x3f80u && terms[1] == 0x4000u && terms[5] == 0x3fc0u && terms[6] == 0xbf00u &&
              terms[10] == 0x3f80u && terms[11] == 0x3f80u && terms[2] == 0xeeeeu && terms[7] == 0xeeeeu,
          "wsum_terms", "strided terms mismatch or a write between the strides");

    // Zero strides pack inputs and terms back to back (stride = dim), matching WeightedSumView.
    const uint16_t in_packed[] = {0x3f80u, 0x4000u, 0x4040u, 0xbf80u, 0x3f00u, 0x3f00u};
    uint16_t terms_packed[6] = {};
    uint16_t sum16_packed[2] = {};
    float sum32_packed[2] = {};
    weighted_sum_bf16_ref(in_packed, 0, 3, 2, w3, sum16_packed, sum32_packed, terms_packed, 0);
    CHECK(memcmp(sum16_packed, sum16, sizeof(sum16)) == 0 && memcmp(sum32_packed, sum32, sizeof(sum32)) == 0 &&
              terms_packed[0] == 0x3f80u && terms_packed[1] == 0x4000u && terms_packed[2] == 0x3fc0u &&
              terms_packed[3] == 0xbf00u && terms_packed[4] == 0x3f80u && terms_packed[5] == 0x3f80u,
          "wsum_zero_strides", "zero stride did not pack vectors with stride = dim");

    // dim <= 0 or count == 0 is a safe no-op that leaves outputs untouched; negative zero terms keep
    // -0.0 while +0.0 accumulators sum to +0.0; IEEE FP32 subnormal products stay exact on the host.
    uint16_t noop_sum16[2] = {0xbeefu, 0xcafeu};
    float noop_sum32[2] = {1.25f, -3.5f};
    uint16_t noop_terms[4] = {0x1111u, 0x2222u, 0x3333u, 0x4444u};
    weighted_sum_bf16_ref(nullptr, 0, 3, 0, w3, noop_sum16, noop_sum32, noop_terms, 0);
    weighted_sum_bf16_ref(nullptr, 0, 3, -4, w3, noop_sum16, noop_sum32, noop_terms, 0);
    weighted_sum_bf16_ref(nullptr, 0, 0, 2, w3, noop_sum16, noop_sum32, noop_terms, 0);
    CHECK(noop_sum16[0] == 0xbeefu && noop_sum16[1] == 0xcafeu &&
              noop_sum32[0] == 1.25f && noop_sum32[1] == -3.5f &&
              noop_terms[0] == 0x1111u && noop_terms[1] == 0x2222u &&
              noop_terms[2] == 0x3333u && noop_terms[3] == 0x4444u,
          "wsum_ref_noop", "dim <= 0 or count == 0 wrote sentinel outputs");
    const uint16_t neg0_in[] = {0x8000u, 0x3f80u, 0xbf80u};
    const float neg0_w[] = {1.0f, -0.0f, 0.0f};
    uint16_t neg0_terms[3] = {};
    uint16_t neg0_sum16 = 0xffffu;
    float neg0_sum32 = -1.0f;
    weighted_sum_bf16_ref(neg0_in, 0, 3, 1, neg0_w, &neg0_sum16, &neg0_sum32, neg0_terms, 0);
    CHECK(neg0_terms[0] == 0x8000u && neg0_terms[1] == 0x8000u && neg0_terms[2] == 0x8000u &&
              f32_bits(neg0_sum32) == 0x00000000u && neg0_sum16 == 0x0000u,
          "wsum_ref_neg_zero", "negative zero term or sum mismatch");
    const uint16_t sub_in[] = {0x1c80u};
    const float sub_w[] = {bf16_to_f32(0x2180u)};
    uint16_t sub_term = 0, sub_sum16 = 0;
    float sub_sum32 = 0.0f;
    weighted_sum_bf16_ref(sub_in, 0, 1, 1, sub_w, &sub_sum16, &sub_sum32, &sub_term, 0);
    CHECK(sub_term == 0x0008u && f32_bits(sub_sum32) == 0x00080000u && sub_sum16 == 0x0008u,
          "wsum_ref_subnormal", "host reference did not preserve IEEE subnormal product");
}

void test_batch_views_and_ledger() {
    ComputeError err;

    // SwiGLU over several gate/up vectors.
    SwiGluView sv;
    sv.inter = 512;
    sv.count = 8;
    sv.gate_up_bf16 = BufferSlice{1, 65536, 0, 8 * 2048};
    sv.mid_bf16 = BufferSlice{1, 65536, 16384, 8 * 1024};
    CHECK(validate_swiglu_view(sv, err), "swiglu_batch_ok", err.format());
    SwiGluView bad = sv;
    bad.count = 0;
    CHECK(!validate_swiglu_view(bad, err) && err.field == "count", "swiglu_batch_count0", err.format());
    bad = sv;
    bad.gate_up_bf16.length_bytes = 8 * 2048 - 2;
    CHECK(!validate_swiglu_view(bad, err) && err.field == "gate_up_bf16", "swiglu_batch_short_in", err.format());
    bad = sv;
    bad.mid_bf16.length_bytes = 7 * 1024;
    CHECK(!validate_swiglu_view(bad, err) && err.field == "mid_bf16", "swiglu_batch_short_out", err.format());
    bad = sv;
    bad.gate_up_stride_elems = 1023;
    CHECK(!validate_swiglu_view(bad, err) && err.field == "gate_up_stride", "swiglu_batch_stride", err.format());
    bad = sv;
    bad.mid_stride_elems = 511;
    CHECK(!validate_swiglu_view(bad, err) && err.field == "mid_stride", "swiglu_batch_mid_stride", err.format());
    // A wider stride needs the room of the gaps too, but not a gap after the last vector.
    SwiGluView wide = sv;
    wide.gate_up_stride_elems = 1100;
    wide.mid_stride_elems = 600;
    wide.gate_up_bf16 = BufferSlice{2, 65536, 0, (7 * 1100 + 1024) * 2};
    wide.mid_bf16 = BufferSlice{3, 65536, 0, (7 * 600 + 512) * 2};
    CHECK(validate_swiglu_view(wide, err), "swiglu_batch_wide_ok", err.format());
    wide.mid_bf16.length_bytes -= 2;
    CHECK(!validate_swiglu_view(wide, err) && err.field == "mid_bf16", "swiglu_batch_wide_short", err.format());
    bad = sv;
    bad.mid_bf16 = BufferSlice{1, 65536, 16382, 8 * 1024};
    CHECK(!validate_swiglu_view(bad, err) && err.field == "overlap", "swiglu_batch_overlap", err.format());
    SwiGluView bf16_large;
    bf16_large.inter = 1;
    bf16_large.count = 2;
    bf16_large.mid_stride_elems = (UINT64_MAX / 4ull) + 1ull;
    bf16_large.gate_up_bf16 = BufferSlice{2, 64, 0, 8};
    bf16_large.mid_bf16 = BufferSlice{3, UINT64_MAX, 0, (bf16_large.mid_stride_elems + 1ull) * 2ull};
    bf16_large.output_flags = kOutputBf16;
    CHECK(validate_swiglu_view(bf16_large, err), "swiglu_unused_f32_overflow", err.format());
    bf16_large.output_flags = kOutputF32;
    bf16_large.mid_f32 = BufferSlice{3, UINT64_MAX, 0, UINT64_MAX};
    CHECK(!validate_swiglu_view(bf16_large, err) && err.field == "inter", "swiglu_enabled_f32_overflow", err.format());
    bf16_large.output_flags = kOutputAuxF32;
    bf16_large.silu_f32 = BufferSlice{3, UINT64_MAX, 0, UINT64_MAX};
    CHECK(!validate_swiglu_view(bf16_large, err) && err.field == "inter", "swiglu_enabled_silu_overflow",
          err.format());

    WeightedSumView wv;
    wv.dim = 2048;
    wv.count = 8;
    for (auto &w : wv.weights) w = 0.125f;
    wv.inputs_bf16 = BufferSlice{1, 65536, 0, 8 * 4096};
    wv.sum_bf16 = BufferSlice{2, 4096, 0, 4096};
    CHECK(validate_weighted_sum_view(wv, err), "wsum_view_ok", err.format());
    WeightedSumView wb = wv;
    wb.count = 0;
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "count", "wsum_view_count0", err.format());
    wb = wv;
    wb.count = 9;
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "count", "wsum_view_count9", err.format());
    wb = wv;
    wb.dim = 0;
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "dim", "wsum_view_dim0", err.format());
    wb = wv;
    wb.weights[7] = f32_from_bits(0x7fc00000u);
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "weights", "wsum_view_nan", err.format());
    wb = wv;
    wb.weights[0] = f32_from_bits(0xff800000u);
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "weights", "wsum_view_inf", err.format());
    wb = wv;
    wb.count = 3;
    wb.weights[7] = f32_from_bits(0x7fc00000u);  // beyond count: not a term
    CHECK(validate_weighted_sum_view(wb, err), "wsum_view_unused_weight", err.format());
    wb = wv;
    wb.output_flags = kOutputTerms;
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "output_flags", "wsum_view_terms_only", err.format());
    wb = wv;
    wb.output_flags = kOutputBf16 | kOutputAuxF32;
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "output_flags", "wsum_view_flag", err.format());
    wb = wv;
    wb.inputs_bf16.length_bytes -= 2;
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "inputs_bf16", "wsum_view_short_in", err.format());
    wb = wv;
    wb.input_stride_elems = 2047;
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "input_stride", "wsum_view_stride", err.format());
    wb = wv;
    wb.sum_bf16 = BufferSlice{1, 65536, 4094, 4096};
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "overlap", "wsum_view_overlap_in", err.format());
    wb = wv;
    wb.output_flags = kOutputBf16 | kOutputF32 | kOutputTerms;
    wb.sum_f32 = BufferSlice{3, 65536, 0, 8192};
    wb.terms_bf16 = BufferSlice{3, 65536, 8192, 8 * 4096};
    CHECK(validate_weighted_sum_view(wb, err), "wsum_view_all_outputs", err.format());
    wb.terms_bf16.offset_bytes = 8190;
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "overlap", "wsum_view_overlap_out", err.format());
    wb.terms_bf16 = BufferSlice{3, 65536, 8192, 8 * 4096 - 2};
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "terms_bf16", "wsum_view_short_terms", err.format());
    wb = wv;
    wb.output_flags = kOutputF32;
    wb.sum_f32 = BufferSlice{3, 65536, 2, 8192};
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "sum_f32", "wsum_view_f32_align", err.format());
    wb = wv;
    wb.output_flags = kOutputBf16;
    wb.terms_stride_elems = 1;
    CHECK(validate_weighted_sum_view(wb, err), "wsum_unused_terms_stride_small", err.format());
    wb.terms_stride_elems = UINT64_MAX;
    CHECK(validate_weighted_sum_view(wb, err), "wsum_unused_terms_stride_ov", err.format());
    wb.output_flags = kOutputBf16 | kOutputTerms;
    wb.terms_bf16 = BufferSlice{3, 65536, 0, 65536};
    wb.terms_stride_elems = 1;
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "terms_stride", "wsum_enabled_terms_stride_small",
          err.format());
    wb.terms_stride_elems = UINT64_MAX;
    CHECK(!validate_weighted_sum_view(wb, err) && err.field == "dim", "wsum_enabled_terms_stride_ov", err.format());

    // Submissions in flight: writers exclude everyone on their range, readers share.
    InFlightLedger ledger;
    const std::vector<SliceUse> a = {{BufferSlice{1, 1000, 0, 100}, true}, {BufferSlice{2, 1000, 0, 50}, false}};
    CHECK(ledger.admit(1, a, err) && ledger.in_flight() == 1, "ledger_first", err.format());
    const std::vector<SliceUse> b = {{BufferSlice{1, 1000, 100, 100}, true}, {BufferSlice{2, 1000, 0, 50}, false}};
    CHECK(ledger.admit(2, b, err) && ledger.in_flight() == 2, "ledger_disjoint_writes_shared_read", err.format());
    const std::vector<SliceUse> reads_written = {{BufferSlice{1, 1000, 50, 10}, false}};
    CHECK(!ledger.admit(3, reads_written, err) && err.field == "in_flight" && ledger.in_flight() == 2,
          "ledger_read_of_written", "a read of a range in flight for writing was admitted");
    const std::vector<SliceUse> writes_read = {{BufferSlice{2, 1000, 10, 4}, true}};
    CHECK(!ledger.admit(3, writes_read, err) && err.field == "in_flight", "ledger_write_of_read",
          "a write to a range in flight for reading was admitted");
    CHECK(!ledger.check_available(reads_written, err) && err.field == "in_flight" && ledger.in_flight() == 2,
          "ledger_check_reads_written", "check_available accepted read of written range");
    CHECK(!ledger.check_available(writes_read, err) && err.field == "in_flight" && ledger.in_flight() == 2,
          "ledger_check_writes_read", "check_available accepted write to read range");
    CHECK(ledger.check_available({{BufferSlice{2, 1000, 0, 50}, false}, {BufferSlice{1, 1000, 200, 100}, true}}, err) &&
              ledger.in_flight() == 2,
          "ledger_check_available_ok", err.format());
    const std::vector<SliceUse> writes_written = {{BufferSlice{9, 10, 0, 10}, true}, {BufferSlice{1, 1000, 199, 1}, true}};
    CHECK(!ledger.admit(3, writes_written, err) && err.field == "in_flight" && ledger.in_flight() == 2,
          "ledger_write_of_written", "overlapping writes were admitted");
    CHECK(!ledger.admit(1, {}, err) && err.field == "in_flight", "ledger_same_id", "a submission was admitted twice");
    ledger.release(1);
    CHECK(ledger.in_flight() == 1 && ledger.admit(3, reads_written, err), "ledger_after_release", err.format());
    ledger.release(77);  // unknown: nothing to release
    ledger.release(2);
    ledger.release(3);
    CHECK(ledger.in_flight() == 0, "ledger_empty", "submissions left in the ledger");
}

void test_routed_plan() {
    using namespace stbl::models::qwen4_moe::metal;
    ComputeError err;
    const RoutedShape shape = kQwen4RoutedShape;

    RoutedScratchLayout lay;
    CHECK(routed_scratch_layout(shape, kRoutedTraceNone, lay, err), "routed_layout", err.format());
    CHECK(lay.total_bytes == 57344ull && lay.gate_up_bf16 == 0 && lay.gate_up_bf16_stride == 2048 &&
              lay.mid_bf16 == 16384 && lay.mid_bf16_stride == 1024 && lay.down_bf16 == 24576 &&
              lay.down_bf16_stride == 4096 && lay.gate_up_f32 == kNoScratchRegion &&
              lay.terms_bf16 == kNoScratchRegion,
          "routed_layout_formula", "Qwen4 scratch layout without trace is not 8 * (2048 + 1024 + 4096) bytes");
    CHECK(routed_scratch_layout(shape, kRoutedTraceF32 | kRoutedTraceTerms, lay, err) && lay.total_bytes == 229376ull &&
              lay.gate_up_f32 == 57344 && lay.silu_f32 == 90112 && lay.mid_f32 == 106496 && lay.down_f32 == 122880 &&
              lay.sum_f32 == 188416 && lay.terms_bf16 == 196608,
          "routed_layout_trace", "Qwen4 scratch layout with trace");
    CHECK(!routed_scratch_layout(shape, 4u, lay, err) && err.field == "trace_flags", "routed_layout_flag", err.format());

    // Ten slots in one weight buffer above 4 GiB, in an order unrelated to the expert IDs.
    const uint64_t gu_bytes = f11::expert_block_bytes(1024, 2048);
    const uint64_t dn_bytes = f11::expert_block_bytes(2048, 512);
    CHECK(gu_bytes + dn_bytes == 4374528ull, "routed_slot_bytes", "projection blocks do not add up to the slot size");
    const uint64_t w_buf_bytes = 8ull << 30;
    const uint64_t w_first = (5ull << 30) + 4096ull;
    const uint32_t slot_ids[10] = {200, 3, 255, 17, 0, 64, 99, 128, 42, 254};
    std::vector<ReadyExpertSlot> slots(10);
    for (uint32_t i = 0; i < 10; ++i) {
        ReadyExpertSlot &s = slots[i];
        s.expert_id = slot_ids[i];
        s.physical_slot = 1000 + i;
        const uint64_t off = w_first + i * (gu_bytes + dn_bytes + 8192ull);  // gaps between slots
        s.gate_up.layout = WeightLayout::kF11K;
        s.gate_up.weights_slice = BufferSlice{100, w_buf_bytes, off, gu_bytes};
        s.gate_up.exception_mode = ExceptionBindingMode::kGlobalList;
        s.gate_up.exceptions_slice = BufferSlice{200, 1ull << 20, 0, 1ull << 20};
        s.gate_up.exception_base = 1000ull * i;
        s.gate_up.exception_length = 600;
        s.down = s.gate_up;
        s.down.weights_slice = BufferSlice{100, w_buf_bytes, off + gu_bytes, dn_bytes};
        s.down.exception_base = 1000ull * i + 600;
        s.down.exception_length = 400;
    }
    RoutedExpertsRequest req;
    req.shape = shape;
    const uint32_t routes[8] = {255, 17, 200, 0, 128, 3, 254, 64};
    for (uint32_t t = 0; t < 8; ++t) {
        req.expert_ids[t] = routes[t];
        req.weights[t] = 0.125f;
    }
    req.slots = slots.data();
    req.slot_count = slots.size();
    req.input_slice = BufferSlice{300, 8192, 4096, 4096};
    req.scratch_slice = BufferSlice{400, 1 << 20, 65536, 57344};
    req.output_slice = BufferSlice{400, 1 << 20, 0, 4096};

    RoutedExpertsPlan plan;
    static_assert(std::is_same_v<std::remove_extent_t<decltype(plan.slot_index)>, size_t>,
                  "slot_index element type must be size_t");
    CHECK(plan_routed_experts(req, plan, err), "routed_plan_ok", err.format());
    CHECK(plan.dispatches == 18, "routed_plan_dispatches", "expected 8 + 1 + 8 + 1 dispatches");
    const uint32_t want_slot[8] = {2, 3, 0, 4, 7, 1, 9, 5};
    bool ranks_ok = true;
    for (uint32_t t = 0; t < 8; ++t) {
        const ProjectionView &gu = plan.gate_up[t];
        const ProjectionView &dn = plan.down[t];
        const ReadyExpertSlot &s = slots[want_slot[t]];
        ranks_ok = ranks_ok && plan.slot_index[t] == want_slot[t] && gu.route_rank == t && dn.route_rank == t &&
                   gu.expert_id == routes[t] && dn.expert_id == routes[t] &&
                   gu.physical_slot == 1000 + want_slot[t] && gu.rows == 1024 && gu.k == 2048 &&
                   dn.rows == 2048 && dn.k == 512 &&
                   gu.weights.offset_bytes == s.gate_up.weights_slice.offset_bytes &&
                   dn.weights.offset_bytes == s.down.weights_slice.offset_bytes &&
                   gu.weights.offset_bytes > 0xffffffffull && gu.exception_base == s.gate_up.exception_base &&
                   dn.exception_length == 400 && gu.input.offset_bytes == 4096 &&
                   gu.output_bf16.offset_bytes == 65536ull + t * 2048ull && gu.output_bf16.length_bytes == 2048 &&
                   dn.input.offset_bytes == 65536ull + 16384ull + t * 1024ull && dn.input.length_bytes == 1024 &&
                   dn.output_bf16.offset_bytes == 65536ull + 24576ull + t * 4096ull &&
                   gu.output_flags == kOutputBf16 && dn.output_flags == kOutputBf16;
    }
    CHECK(ranks_ok, "routed_plan_ranks", "a rank's views do not name its expert, its slot or its own slices");
    CHECK(plan.swiglu.count == 8 && plan.swiglu.inter == 512 && plan.swiglu.gate_up_bf16.offset_bytes == 65536 &&
              plan.swiglu.gate_up_stride_elems == 1024 && plan.swiglu.mid_bf16.offset_bytes == 65536 + 16384 &&
              plan.swiglu.mid_stride_elems == 512 && plan.swiglu.output_flags == kOutputBf16,
          "routed_plan_swiglu", "SwiGLU view");
    CHECK(plan.sum.count == 8 && plan.sum.dim == 2048 && plan.sum.inputs_bf16.offset_bytes == 65536 + 24576 &&
              plan.sum.input_stride_elems == 2048 && plan.sum.sum_bf16.offset_bytes == 0 &&
              plan.sum.output_flags == kOutputBf16 && plan.sum.weights[7] == 0.125f,
          "routed_plan_sum", "weighted sum view");

    // The same routes over the slots in another order resolve to the same experts.
    std::vector<ReadyExpertSlot> shuffled(slots.rbegin(), slots.rend());
    RoutedExpertsRequest req2 = req;
    req2.slots = shuffled.data();
    RoutedExpertsPlan plan2;
    CHECK(plan_routed_experts(req2, plan2, err), "routed_plan_shuffled", err.format());
    bool same = true;
    for (uint32_t t = 0; t < 8; ++t) {
        same = same && plan2.slot_index[t] == 9 - want_slot[t] &&
               plan2.gate_up[t].weights.offset_bytes == plan.gate_up[t].weights.offset_bytes &&
               plan2.down[t].weights.offset_bytes == plan.down[t].weights.offset_bytes &&
               plan2.gate_up[t].output_bf16.offset_bytes == plan.gate_up[t].output_bf16.offset_bytes;
    }
    CHECK(same, "routed_plan_shuffled_same", "slot order changed which weights a rank reads or where it writes");

    RoutedExpertsRequest traced = req;
    traced.trace_flags = kRoutedTraceF32 | kRoutedTraceTerms;
    traced.scratch_slice = BufferSlice{400, 1 << 20, 65536, 229376};
    CHECK(plan_routed_experts(traced, plan2, err) &&
              plan2.gate_up[3].output_flags == (kOutputBf16 | kOutputF32) &&
              plan2.gate_up[3].output_f32.offset_bytes == 65536ull + 57344ull + 3ull * 4096ull &&
              plan2.swiglu.output_flags == (kOutputBf16 | kOutputF32 | kOutputAuxF32) &&
              plan2.sum.output_flags == (kOutputBf16 | kOutputF32 | kOutputTerms) &&
              plan2.sum.terms_bf16.offset_bytes == 65536ull + 196608ull,
          "routed_plan_traced", err.format());
    traced.scratch_slice.length_bytes = 229376 - 16;
    CHECK(!plan_routed_experts(traced, plan2, err) && err.field == "scratch", "routed_plan_traced_small", err.format());

    const auto refused = [&](const char *name, const RoutedExpertsRequest &r, const char *field) {
        RoutedExpertsPlan p;
        ComputeError e;
        const bool ok = plan_routed_experts(r, p, e);
        CHECK(!ok && e.field == field, name, ok ? std::string("request was accepted") : e.format());
    };
    RoutedExpertsRequest r = req;
    r.expert_ids[5] = r.expert_ids[1];
    refused("routed_reject_duplicate_id", r, "expert_ids");
    r = req;
    r.expert_ids[7] = 256;
    refused("routed_reject_id_out_of_range", r, "expert_ids");
    r = req;
    r.expert_ids[0] = 5;  // a valid expert that is not loaded
    refused("routed_reject_missing_slot", r, "slots");
    r = req;
    std::vector<ReadyExpertSlot> twice = slots;
    twice[6].expert_id = 255;
    r.slots = twice.data();
    refused("routed_reject_two_slots", r, "slots");
    r = req;
    r.slots = nullptr;
    refused("routed_reject_no_slots", r, "slots");
    r = req;
    r.slot_count = 0;
    refused("routed_reject_zero_slots", r, "slots");
    r = req;
    r.weights[2] = f32_from_bits(0x7fc00000u);
    refused("routed_reject_nan_weight", r, "weights");
    r = req;
    r.weights[7] = f32_from_bits(0x7f800000u);
    refused("routed_reject_inf_weight", r, "weights");
    r = req;
    r.shape.top_k = 0;
    refused("routed_reject_top_k_0", r, "top_k");
    r = req;
    r.shape.top_k = 9;
    refused("routed_reject_top_k_9", r, "top_k");
    r = req;
    r.shape.num_experts = 7;
    refused("routed_reject_top_k_over_experts", r, "top_k");
    r = req;
    r.shape.hidden = 1000;
    refused("routed_reject_shape", r, "shape");
    for (int32_t bad_inter : {1073741824, 2147483136, 268435456}) {
        RoutedShape s = shape;
        s.inter = bad_inter;
        CHECK(!routed_scratch_layout(s, kRoutedTraceNone, lay, err) && err.field == "shape",
              "routed_layout_inter_overflow", err.format());
        r = req;
        r.shape = s;
        refused("routed_reject_inter_overflow", r, "shape");
    }
    {
        RoutedShape s = shape;
        s.hidden = 536870912;
        CHECK(!routed_scratch_layout(s, kRoutedTraceNone, lay, err) && err.field == "shape",
              "routed_layout_hidden_overflow", err.format());
        r = req;
        r.shape = s;
        refused("routed_reject_hidden_overflow", r, "shape");
    }
    r = req;
    r.scratch_slice.length_bytes = 57344 - 2;
    refused("routed_reject_small_scratch", r, "scratch");
    r = req;
    r.scratch_slice.offset_bytes = 65544;
    refused("routed_reject_scratch_align", r, "scratch");
    r = req;
    r.input_slice.offset_bytes = 4098;
    refused("routed_reject_input_align", r, "input");
    r = req;
    r.output_slice.length_bytes = 4094;
    refused("routed_reject_small_output", r, "output");
    r = req;
    r.input_slice = BufferSlice{400, 1 << 20, 65536 + 57344 - 16, 4096};
    refused("routed_reject_scratch_over_input", r, "overlap");
    r = req;
    r.output_slice = BufferSlice{400, 1 << 20, 65536 + 24576, 4096};
    refused("routed_reject_output_in_scratch", r, "overlap");
    r = req;
    r.output_slice = BufferSlice{100, w_buf_bytes, w_first + 16, 4096};  // inside the first slot, expert 200
    refused("routed_reject_output_in_weights", r, "overlap");
    r = req;
    r.scratch_slice = BufferSlice{200, 1ull << 20, 4096, 57344};
    refused("routed_reject_scratch_in_exceptions", r, "overlap");
    r = req;
    std::vector<ReadyExpertSlot> short_block = slots;
    short_block[4].down.weights_slice.length_bytes = dn_bytes - 4096;  // expert 0, rank 3
    r.slots = short_block.data();
    refused("routed_reject_short_block", r, "weights");
    {
        RoutedExpertsPlan p;
        ComputeError e;
        plan_routed_experts(r, p, e);
        CHECK(e.message.find("rank 3 (expert 0) down") != std::string::npos, "routed_reject_names_dispatch", e.format());
    }
    // A slot nobody routes is not looked at for projection metadata, but its slice bounds must
    // still be valid and its weight and exception ranges are protected against scratch/output overlap.
    r = req;
    std::vector<ReadyExpertSlot> unused_bad = slots;
    unused_bad[8].gate_up.weights_slice.length_bytes = 16;  // expert 42, valid in-bounds slice
    r.slots = unused_bad.data();
    CHECK(plan_routed_experts(r, plan2, err), "routed_unused_slot_ignored", err.format());
    unused_bad = slots;
    unused_bad[8].gate_up.weights_slice.buffer_id = kInvalidBufferId;
    r.slots = unused_bad.data();
    refused("routed_reject_unselected_bad_buf", r, "slots");
    unused_bad = slots;
    unused_bad[8].down.weights_slice.length_bytes = 0;
    r.slots = unused_bad.data();
    refused("routed_reject_unselected_zero_len", r, "slots");
    unused_bad = slots;
    unused_bad[8].gate_up.weights_slice.offset_bytes = w_buf_bytes - 8ull;
    unused_bad[8].gate_up.weights_slice.length_bytes = 16ull;
    r.slots = unused_bad.data();
    refused("routed_reject_unselected_oob", r, "slots");
    unused_bad = slots;
    unused_bad[8].down.exceptions_slice.length_bytes = 0;
    r.slots = unused_bad.data();
    refused("routed_reject_unselected_zero_exc", r, "slots");
    r = req;
    r.output_slice = slots[8].gate_up.weights_slice;  // expert 42, unselected
    r.output_slice.length_bytes = 4096;
    refused("routed_reject_output_in_unselected_slot", r, "overlap");
    r = req;
    r.scratch_slice = slots[6].down.weights_slice;  // expert 99, unselected
    r.scratch_slice.length_bytes = 57344;
    refused("routed_reject_scratch_in_unselected_slot", r, "overlap");
    {
        std::vector<ReadyExpertSlot> indep_exc = slots;
        indep_exc[8].gate_up.exceptions_slice = BufferSlice{250, 1ull << 20, 4096, 65536};
        r = req;
        r.slots = indep_exc.data();
        CHECK(plan_routed_experts(r, plan2, err), "routed_unselected_indep_exc_ok", err.format());
        r.scratch_slice = BufferSlice{250, 1ull << 20, 4096, 57344};
        refused("routed_reject_scratch_in_unselected_exc", r, "overlap");
        r = req;
        r.slots = indep_exc.data();
        r.output_slice = BufferSlice{250, 1ull << 20, 8192, 4096};
        refused("routed_reject_output_in_unselected_exc", r, "overlap");
    }

    // Fewer routes than eight, and BF16 slots.
    r = req;
    r.shape.top_k = 3;
    r.scratch_slice.length_bytes = 3 * (2048 + 1024 + 4096);
    CHECK(plan_routed_experts(r, plan2, err) && plan2.dispatches == 8 && plan2.sum.count == 3 &&
              plan2.swiglu.count == 3 && plan2.layout.total_bytes == 21504,
          "routed_plan_top3", err.format());
    std::vector<ReadyExpertSlot> bf16_slots = slots;
    for (auto &s : bf16_slots) {
        s.gate_up = ReadyProjection{};
        s.gate_up.layout = WeightLayout::kBf16RowMajor;
        s.gate_up.weights_slice = BufferSlice{600, 1ull << 30, 0, 1024ull * 2048ull * 2ull};
        s.down = ReadyProjection{};
        s.down.layout = WeightLayout::kBf16RowMajor;
        s.down.weights_slice = BufferSlice{600, 1ull << 30, 1024ull * 2048ull * 2ull, 2048ull * 512ull * 2ull};
    }
    r = req;
    r.slots = bf16_slots.data();
    CHECK(plan_routed_experts(r, plan2, err) && plan2.gate_up[0].layout == WeightLayout::kBf16RowMajor &&
              plan2.gate_up[0].exception_mode == ExceptionBindingMode::kNone,
          "routed_plan_bf16", err.format());
}

void test_routed_fixture_and_reference() {
    const int32_t hidden = 512, inter = 512;
    const std::vector<uint32_t> ids = {0, 255, 7, 19, 64, 100, 128, 131};
    auto experts = fixtures::make_routed_experts(hidden, inter, ids, 4242ull, 0.03);
    bool finite = true;
    for (const auto &e : experts) {
        for (uint16_t v : e.gate_up) finite = finite && bf16_is_finite(v);
        for (uint16_t v : e.down) finite = finite && bf16_is_finite(v);
    }
    CHECK(finite, "routed_fixture_finite", "fixture weights must be finite");

    fixtures::PackedRoutedExperts packed;
    CHECK(fixtures::pack_routed_experts(experts, hidden, inter, 37ull, packed), "routed_fixture_pack", "encode_k failed");
    bool round_trip = packed.experts.size() == experts.size();
    uint64_t next_base = 37ull;
    uint64_t exceptions = 0;
    for (size_t e = 0; e < packed.experts.size() && round_trip; ++e) {
        const auto &pe = packed.experts[e];
        std::vector<uint16_t> gu(experts[e].gate_up.size()), dn(experts[e].down.size());
        // Blocks follow each other in the list without a gap, gate/up first.
        round_trip = pe.gate_up.exception_base == next_base &&
                     pe.down.exception_base == next_base + pe.gate_up.exception_length &&
                     f11::decode_k(pe.gate_up.bytes.data(), inter * 2, hidden,
                                   packed.exception_list.data() + pe.gate_up.exception_base,
                                   pe.gate_up.exception_base, pe.gate_up.exception_length, gu.data()) &&
                     f11::decode_k(pe.down.bytes.data(), hidden, inter,
                                   packed.exception_list.data() + pe.down.exception_base, pe.down.exception_base,
                                   pe.down.exception_length, dn.data()) &&
                     gu == experts[e].gate_up && dn == experts[e].down;
        next_base = pe.down.exception_base + pe.down.exception_length;
        exceptions += pe.gate_up.exception_length + pe.down.exception_length;
    }
    CHECK(round_trip && next_base == packed.exception_list.size(), "routed_fixture_round_trip",
          "packed fixture does not decode to its source or its exception ranges do not chain");
    const double rate = static_cast<double>(exceptions) / (8.0 * 3.0 * 512.0 * 512.0);
    CHECK(rate > 0.02 && rate < 0.04, "routed_fixture_exception_rate", "exception rate " + std::to_string(rate));

    const auto x = make_dense_bf16_vec(static_cast<size_t>(hidden), 99ull, 1.0f);
    uint32_t route[8];
    float w[8];
    for (uint32_t t = 0; t < 8; ++t) {
        route[t] = ids[7 - t];
        w[t] = 0.02f + 0.03f * static_cast<float>(t);
    }
    fixtures::RoutedReference ref;
    CHECK(fixtures::routed_experts_ref(experts, hidden, inter, route, w, 8, x.data(), ref), "routed_ref", "missing ID");
    uint32_t nonfinite = 0, nonzero = 0;
    for (uint16_t v : ref.routed_bf16) {
        nonfinite += bf16_is_finite(v) ? 0u : 1u;
        nonzero += (v & 0x7fffu) != 0 ? 1u : 0u;
    }
    CHECK(nonfinite == 0 && nonzero > 500, "routed_ref_finite", "routed reference output is not a dense finite vector");
    uint32_t missing[8] = {0, 255, 7, 19, 64, 100, 128, 5};
    CHECK(!fixtures::routed_experts_ref(experts, hidden, inter, missing, w, 8, x.data(), ref), "routed_ref_missing",
          "an ID outside the fixture was accepted");

    // Four experts and their negations, each pair with one weight: every pair cancels exactly,
    // whether its two terms share an accumulator (ranks t and t + 4) or sit in neighbouring ones.
    std::vector<fixtures::RoutedExpertWeights> pairs(experts.begin(), experts.begin() + 4);
    for (uint32_t i = 0; i < 4; ++i) pairs.push_back(fixtures::negated_expert(experts[i], 200 + i));
    const float pw[4] = {0.4f, 0.3f, 0.2f, 0.1f};
    for (int arrangement = 0; arrangement < 2; ++arrangement) {
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t pos = arrangement == 0 ? i : 2 * i;
            const uint32_t neg = arrangement == 0 ? i + 4 : 2 * i + 1;
            route[pos] = experts[i].expert_id;
            route[neg] = 200 + i;
            w[pos] = w[neg] = pw[i];
        }
        CHECK(fixtures::routed_experts_ref(pairs, hidden, inter, route, w, 8, x.data(), ref), "routed_ref_cancel", "ref");
        bool negated = true, zero = true;
        for (uint32_t i = 0; i < 4 && negated; ++i) {
            const uint32_t pos = arrangement == 0 ? i : 2 * i;
            const uint32_t neg = arrangement == 0 ? i + 4 : 2 * i + 1;
            for (size_t d = 0; d < ref.down_bf16[pos].size(); ++d) {
                negated = negated && ref.down_bf16[neg][d] == (ref.down_bf16[pos][d] ^ 0x8000u) &&
                          ref.terms_bf16[neg][d] == (ref.terms_bf16[pos][d] ^ 0x8000u);
            }
        }
        for (size_t d = 0; d < ref.routed_bf16.size(); ++d) {
            zero = zero && ref.routed_bf16[d] == 0x0000u && f32_bits(ref.sum_f32[d]) == 0u;
        }
        CHECK(negated && zero, arrangement == 0 ? "routed_ref_cancel_same_lane" : "routed_ref_cancel_across_lanes",
              "negated experts did not cancel to +0.0 in every element");
    }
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

// ---- Phase 2.5: route selection, the combine, the sublayer's plan and its staging ----

// The 32 lane sums combined as the XOR butterfly combines them, written as a recursion: the
// value of lane t after the steps 16 down to o is the sum of lanes t and t ^ o after the steps
// down to 2 * o.
float butterfly_sum(const float *lane, uint32_t t, uint32_t o) {
    return o == 32u ? lane[t] : butterfly_sum(lane, t, o * 2u) + butterfly_sum(lane, t ^ o, o * 2u);
}

// The router's softmax lane by lane, with the sum a flat left-to-right addition would give.
void softmax_by_lanes(const uint16_t *logits, uint32_t n, std::vector<float> &p, float &flat_sum) {
    float m = bf16_to_f32(logits[0]);
    for (uint32_t i = 1; i < n; ++i) m = std::max(m, bf16_to_f32(logits[i]));
    std::vector<float> e(n);
    float lane[32];
    for (uint32_t t = 0; t < 32u; ++t) {
        float s = 0.0f;
        for (uint32_t i = t; i < n; i += 32u) {
            e[i] = std::exp(bf16_to_f32(logits[i]) - m);
            s = s + e[i];
        }
        lane[t] = s;
    }
    const float sum = butterfly_sum(lane, 0u, 1u);
    p.resize(n);
    for (uint32_t i = 0; i < n; ++i) p[i] = e[i] / sum;
    flat_sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) flat_sum = flat_sum + e[i];
}

// torch.topk(sorted=True) on CUDA, written apart from stbl/core/router.h: the members in
// gatherTopK's order (those above the K-th key by expert, then those equal to it by expert),
// then the 32-slot bitonic network as a recursion.
struct TopkSlot {
    float key = 0.0f;
    int id = -1;
    bool ok = false;
};

void topk_cas(TopkSlot *v, int a, int b, bool dir) {
    const bool sw = (v[a].key > v[b].key && v[a].ok) || !v[b].ok;
    if (sw == dir) std::swap(v[a], v[b]);
}

void topk_merge(TopkSlot *v, int lo, int n, bool dir) {
    if (n < 2) return;
    for (int i = lo; i < lo + n / 2; ++i) topk_cas(v, i, i + n / 2, dir);
    topk_merge(v, lo, n / 2, dir);
    topk_merge(v, lo + n / 2, n / 2, dir);
}

void topk_sort(TopkSlot *v, int lo, int n, bool dir) {
    if (n < 2) return;
    topk_sort(v, lo, n / 2, false);
    topk_sort(v, lo + n / 2, n / 2, true);
    topk_merge(v, lo, n, dir);
}

std::vector<uint32_t> torch_topk_by_recursion(const float *scores, uint32_t n, uint32_t top_k) {
    // Membership by a full sort: the larger score first, equal scores to the lower expert.
    std::vector<uint32_t> all(n);
    for (uint32_t i = 0; i < n; ++i) all[i] = i;
    std::stable_sort(all.begin(), all.end(), [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
    std::vector<uint32_t> members(all.begin(), all.begin() + top_k);
    const float kth = scores[members[top_k - 1]];
    std::sort(members.begin(), members.end(), [&](uint32_t a, uint32_t b) {
        const bool ea = scores[a] == kth, eb = scores[b] == kth;
        return ea != eb ? !ea : a < b;
    });
    TopkSlot v[32];
    for (uint32_t t = 0; t < top_k; ++t) v[t] = TopkSlot{scores[members[t]], static_cast<int>(members[t]), true};
    topk_sort(v, 0, 32, false);
    std::vector<uint32_t> out(top_k);
    for (uint32_t t = 0; t < top_k; ++t) out[t] = static_cast<uint32_t>(v[t].id);
    return out;
}

std::string ids_text(const uint32_t *ids, uint32_t n) {
    std::string s;
    for (uint32_t t = 0; t < n; ++t) s += (t ? " " : "") + std::to_string(ids[t]);
    return s;
}

void test_route_selection() {
    using namespace stbl::models::qwen4_moe::metal;
    const RoutedShape shape = kQwen4RoutedShape;
    const uint32_t E = shape.num_experts;
    ComputeError err;
    RouteSelection sel;
    std::vector<float> scores(E), by_lanes;
    float flat = 0.0f;

    // Equal logits: every exp is 1, every lane sum 8, the sum 256, every score 2^-8.
    std::vector<uint16_t> logits(E, 0x4110u);
    CHECK(select_routes(logits.data(), shape, sel, scores.data(), err), "route_all_equal", err.format());
    bool exact = true;
    for (float p : scores) exact = exact && f32_bits(p) == 0x3b800000u;
    CHECK(exact, "route_all_equal_scores", "equal logits must give 1/256 exactly");
    {
        std::vector<uint32_t> members(sel.expert_ids, sel.expert_ids + 8);
        std::sort(members.begin(), members.end());
        bool lowest = true;
        for (uint32_t t = 0; t < 8; ++t) lowest = lowest && members[t] == t;
        CHECK(lowest, "route_all_equal_members", "a full tie must route experts 0 to 7: " + ids_text(sel.expert_ids, 8));
        const auto want = torch_topk_by_recursion(scores.data(), E, 8);
        CHECK(std::equal(want.begin(), want.end(), sel.expert_ids), "route_all_equal_order",
              "got " + ids_text(sel.expert_ids, 8) + ", want " + ids_text(want.data(), 8));
        // 8 * 2^-8 = 2^-5 exactly, and 2^-8 / 2^-5 = 0.125: BF16 0x3e00.
        bool eighth = f32_bits(sel.score_sum) == 0x3d000000u;
        for (uint32_t t = 0; t < 8; ++t) eighth = eighth && f32_to_bf16_rne(sel.weights[t]) == 0x3e00u;
        CHECK(eighth, "route_all_equal_weights", "eight equal scores must weigh 0.125 each");
    }

    // Seven clear winners, then experts 200 and 40 with one logit: 40 is routed, 200 is not.
    // A third tied expert below both changes nothing.
    std::fill(logits.begin(), logits.end(), f32_to_bf16_rne(-4.0f));
    const uint32_t winners[7] = {255, 3, 128, 77, 0, 190, 64};
    for (uint32_t i = 0; i < 7; ++i) logits[winners[i]] = f32_to_bf16_rne(6.0f - 0.5f * static_cast<float>(i));
    logits[200] = logits[40] = logits[41] = f32_to_bf16_rne(1.0f);
    CHECK(select_routes(logits.data(), shape, sel, scores.data(), err), "route_tie_at_cut", err.format());
    {
        bool has40 = false, has200 = false, has41 = false;
        for (uint32_t t = 0; t < 8; ++t) {
            has40 = has40 || sel.expert_ids[t] == 40;
            has200 = has200 || sel.expert_ids[t] == 200;
            has41 = has41 || sel.expert_ids[t] == 41;
        }
        CHECK(has40 && !has200 && !has41, "route_tie_at_cut_lower_id",
              "a tie for the last place goes to the lowest expert: " + ids_text(sel.expert_ids, 8));
        bool ordered = true;
        for (uint32_t i = 0; i < 7; ++i) ordered = ordered && sel.expert_ids[i] == winners[i];
        CHECK(ordered && sel.expert_ids[7] == 40, "route_tie_at_cut_order", ids_text(sel.expert_ids, 8));
    }

    // Adjacent BF16 logits are distinct scores in strict order.
    std::fill(logits.begin(), logits.end(), f32_to_bf16_rne(-9.0f));
    for (uint32_t i = 0; i < 8; ++i) logits[100 + 7 * i] = static_cast<uint16_t>(0x4000u + 8u - i);  // 2.0 and up
    CHECK(select_routes(logits.data(), shape, sel, scores.data(), err), "route_adjacent", err.format());
    {
        bool strict = true;
        for (uint32_t t = 0; t < 8; ++t) {
            strict = strict && sel.expert_ids[t] == 100 + 7 * t && (t == 0 || sel.scores[t] < sel.scores[t - 1]) &&
                     (t == 0 || sel.weights[t] < sel.weights[t - 1]);
        }
        CHECK(strict, "route_adjacent_order", "adjacent logits must stay in order: " + ids_text(sel.expert_ids, 8));
    }

    // One logit 200 above the rest: every other exp underflows to +0.0. The winner weighs 1,
    // and the seven zero scores that fill the routes are the lowest experts.
    std::fill(logits.begin(), logits.end(), 0x0000u);
    logits[130] = f32_to_bf16_rne(200.0f);
    CHECK(select_routes(logits.data(), shape, sel, scores.data(), err), "route_dominant", err.format());
    {
        bool ok = sel.expert_ids[0] == 130 && f32_bits(sel.weights[0]) == 0x3f800000u && f32_bits(sel.score_sum) == 0x3f800000u;
        std::vector<uint32_t> rest(sel.expert_ids + 1, sel.expert_ids + 8);
        std::sort(rest.begin(), rest.end());
        for (uint32_t t = 0; t < 7; ++t) ok = ok && rest[t] == t && f32_bits(sel.weights[t + 1]) == 0u;
        CHECK(ok, "route_dominant_underflow", "ids " + ids_text(sel.expert_ids, 8));
    }

    // The order of the sum. Expert 0 has exp 1; experts 1 to 31, one per lane, have an exp
    // just under 2^-24. Added one by one each is lost to 1.0. By lanes the small ones meet
    // each other first and survive.
    std::fill(logits.begin(), logits.end(), f32_to_bf16_rne(-300.0f));
    logits[0] = 0x0000u;
    for (uint32_t i = 1; i < 32; ++i) logits[i] = f32_to_bf16_rne(-16.75f);  // exp = 5.3e-8 < 2^-24
    CHECK(router_softmax(logits.data(), E, scores.data(), err), "route_lane_order", err.format());
    softmax_by_lanes(logits.data(), E, by_lanes, flat);
    CHECK(f32_bits(flat) == 0x3f800000u, "route_lane_order_flat", "the flat sum of this row should be exactly 1.0");
    CHECK(f32_bits(scores[0]) != 0x3f800000u && scores[0] < 1.0f, "route_lane_order_differs",
          "the lane sum must exceed 1.0, so the top score must be below 1.0");
    CHECK(memcmp(scores.data(), by_lanes.data(), E * 4u) == 0, "route_lane_order_bits",
          "router_softmax differs from the lane-by-lane formulation");

    // The order of the routed scores' sum: v0 = 1 and seven scores of 2^-24. In rank order
    // each small score is lost. By torch's halving tree, (v0 + v4) loses one and the other
    // six arrive as 2^-23 and 2^-22: the sum is 1 + 3 * 2^-23.
    {
        std::vector<float> s(E, 0.0f);
        s[17] = 1.0f;
        for (uint32_t i = 0; i < 7; ++i) s[40 + 9 * i] = f32_from_bits(0x33800000u);
        CHECK(select_routes_from_scores(s.data(), shape, sel, err), "route_sum_tree", err.format());
        float rank_order = 0.0f;
        for (uint32_t t = 0; t < 8; ++t) rank_order = rank_order + sel.scores[t];
        CHECK(f32_bits(rank_order) == 0x3f800000u, "route_sum_tree_rank_order", "premise: rank order gives 1.0");
        CHECK(sel.expert_ids[0] == 17 && f32_bits(sel.score_sum) == 0x3f800003u, "route_sum_tree_bits",
              "score sum is not 1 + 3 * 2^-23");
        const float want_w0 = static_cast<float>(1.0 / (1.0 + 3.0 / 8388608.0));
        CHECK(f32_bits(sel.weights[0]) == f32_bits(want_w0), "route_sum_tree_weight", "weight of rank 0");
    }

    // Random rows with many equal logits: the routes against the independent formulations.
    {
        uint64_t state = 20261216ull;
        uint32_t rows_with_ties = 0, max_ulp = 0;
        double max_weight_sum_err = 0.0;
        std::vector<double> p64(E);
        for (uint32_t row = 0; row < 10000u; ++row) {
            const uint32_t levels = 3u + (row % 40u);  // few levels: many ties
            for (uint32_t i = 0; i < E; ++i) {
                state = fixtures::mix64(state);
                const uint32_t pick = static_cast<uint32_t>(state >> 20) % levels;
                float v = -6.0f + 12.0f * static_cast<float>(pick) / static_cast<float>(levels);
                if ((state & 0xffu) < 6u) v += static_cast<float>((state >> 32) & 0xffu) / 64.0f;  // a few off-level values
                logits[i] = f32_to_bf16_rne(v);
            }
            const std::string tag = "route_random_row" + std::to_string(row);
            if (!select_routes(logits.data(), shape, sel, scores.data(), err)) {
                fail(tag.c_str(), err.format());
                break;
            }
            softmax_by_lanes(logits.data(), E, by_lanes, flat);
            if (memcmp(scores.data(), by_lanes.data(), E * 4u) != 0) {
                fail(tag.c_str(), "scores differ from the lane-by-lane formulation");
                break;
            }
            const auto want = torch_topk_by_recursion(scores.data(), E, 8);
            bool ok = std::equal(want.begin(), want.end(), sel.expert_ids);
            double wsum = 0.0;
            bool tie = false;
            for (uint32_t t = 0; t < 8; ++t) {
                ok = ok && f32_bits(sel.scores[t]) == f32_bits(scores[sel.expert_ids[t]]) &&
                     (t == 0 || sel.scores[t] <= sel.scores[t - 1]);
                for (uint32_t u = 0; u < t; ++u) ok = ok && sel.expert_ids[u] != sel.expert_ids[t];
                tie = tie || (t > 0 && sel.scores[t] == sel.scores[t - 1]);
                wsum += static_cast<double>(sel.weights[t]);
            }
            const float *v = sel.scores;
            const float tree = ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
            ok = ok && f32_bits(tree) == f32_bits(sel.score_sum);
            if (!ok) {
                fail(tag.c_str(), "got " + ids_text(sel.expert_ids, 8) + ", want " + ids_text(want.data(), 8));
                break;
            }
            rows_with_ties += tie ? 1u : 0u;
            max_weight_sum_err = std::max(max_weight_sum_err, std::fabs(wsum - 1.0));
            // Against FP64: the largest logit first, then exp and one division.
            double m = -1e300, sum64 = 0.0;
            for (uint32_t i = 0; i < E; ++i) m = std::max(m, static_cast<double>(bf16_to_f32(logits[i])));
            for (uint32_t i = 0; i < E; ++i) sum64 += (p64[i] = std::exp(static_cast<double>(bf16_to_f32(logits[i])) - m));
            for (uint32_t i = 0; i < E; ++i) {
                const float want_p = static_cast<float>(p64[i] / sum64);
                if ((f32_bits(want_p) & 0x7f800000u) == 0u) continue;  // subnormal or zero
                max_ulp = std::max(max_ulp, ulp_diff_f32(scores[i], want_p));
            }
        }
        CHECK(rows_with_ties > 5000u, "route_random_ties", "only " + std::to_string(rows_with_ties) + " rows had a tie in the routes");
        CHECK(max_weight_sum_err < 1e-6, "route_random_weight_sum", "weights do not add up to 1: " + std::to_string(max_weight_sum_err));
        CHECK(max_ulp <= 8u, "route_random_scores_fp64", "scores are " + std::to_string(max_ulp) + " ULP from FP64");
        printf("route selection: 10000 random rows, %u with tied routes, scores within %u ULP of FP64\n", rows_with_ties, max_ulp);
    }

    // Refusals.
    std::fill(logits.begin(), logits.end(), 0x3f80u);
    logits[9] = 0x7f80u;
    CHECK(!select_routes(logits.data(), shape, sel, nullptr, err) && err.field == "logits", "route_reject_inf", err.format());
    logits[9] = 0xffc0u;
    CHECK(!select_routes(logits.data(), shape, sel, nullptr, err) && err.field == "logits", "route_reject_nan", err.format());
    logits[9] = 0x3f80u;
    CHECK(!router_softmax(logits.data(), 100, scores.data(), err) && err.field == "num_experts", "route_reject_100", err.format());
    CHECK(!router_softmax(logits.data(), 2048, scores.data(), err) && err.field == "num_experts", "route_reject_2048", err.format());
    CHECK(!router_softmax(nullptr, E, scores.data(), err) && err.field == "logits", "route_reject_null", err.format());
    RoutedShape bad = shape;
    bad.top_k = 0;
    CHECK(!select_routes(logits.data(), bad, sel, nullptr, err) && err.field == "top_k", "route_reject_top_k_0", err.format());
    bad.top_k = 9;
    CHECK(!select_routes(logits.data(), bad, sel, nullptr, err) && err.field == "top_k", "route_reject_top_k_9", err.format());
    std::vector<float> nan_scores(E, 0.25f);
    nan_scores[3] = f32_from_bits(0x7fc00000u);
    CHECK(!select_routes_from_scores(nan_scores.data(), shape, sel, err) && err.field == "scores", "route_reject_nan_score", err.format());
    // Other sizes of the same rule.
    RoutedShape small = shape;
    small.num_experts = 32;
    small.top_k = 3;
    std::vector<uint16_t> l32(32, 0xc000u);
    l32[31] = 0x4000u;
    l32[5] = 0x3f80u;
    l32[6] = 0x3f80u;
    CHECK(select_routes(l32.data(), small, sel, nullptr, err) && sel.top_k == 3 && sel.expert_ids[0] == 31 &&
              ((sel.expert_ids[1] == 5 && sel.expert_ids[2] == 6) || (sel.expert_ids[1] == 6 && sel.expert_ids[2] == 5)),
          "route_small_shape", err.format());
}

void test_combine_ref_and_view() {
    for (const auto &c : fixtures::combine_hand_cases()) {
        uint16_t out = 0xeeeeu, gated = 0xeeeeu;
        float sig = -7.0f;
        moe_combine_ref(c.gate, &c.shared, &c.routed, 1, &out, &gated, &sig);
        char msg[160];
        snprintf(msg, sizeof msg, "sig 0x%04x gated 0x%04x out 0x%04x, want 0x%04x 0x%04x 0x%04x", f32_to_bf16_rne(sig),
                 gated, out, c.want_sig_bf16, c.want_gated, c.want_out);
        CHECK(f32_to_bf16_rne(sig) == c.want_sig_bf16 && gated == c.want_gated && out == c.want_out, c.label, msg);
        // The gated value alone, without a routed input.
        uint16_t gated_only = 0xeeeeu;
        moe_combine_ref(c.gate, &c.shared, nullptr, 1, nullptr, &gated_only, nullptr);
        CHECK(gated_only == c.want_gated, c.label, "gated without a routed input differs");
    }
    // The sigmoid over every finite BF16 gate against FP64.
    uint32_t max_ulp = 0;
    uint32_t outside = 0;
    for (uint32_t b = 0; b < 65536u; ++b) {
        const uint16_t s = static_cast<uint16_t>(b);
        if (!bf16_is_finite(s)) continue;
        const uint16_t one = 0x3f80u;
        float sig = -7.0f;
        moe_combine_ref(s, &one, nullptr, 1, nullptr, nullptr, &sig);
        if (!(sig >= 0.0f && sig <= 1.0f)) ++outside;
        const float want = static_cast<float>(sigmoid_fp64(s));
        if ((f32_bits(want) & 0x7f800000u) == 0u || (f32_bits(sig) & 0x7f800000u) == 0u) continue;
        max_ulp = std::max(max_ulp, ulp_diff_f32(sig, want));
    }
    CHECK(outside == 0, "combine_sigmoid_range", std::to_string(outside) + " sigmoids outside [0, 1]");
    CHECK(max_ulp <= 2u, "combine_sigmoid_fp64", "host sigmoid is " + std::to_string(max_ulp) + " ULP from FP64");

    // The view.
    CombineView v;
    v.dim = 2048;
    v.gate_bf16 = BufferSlice{10, 1 << 20, 4096, 2};
    v.shared_bf16 = BufferSlice{10, 1 << 20, 8192, 4096};
    v.routed_bf16 = BufferSlice{10, 1 << 20, 16384, 4096};
    v.out_bf16 = BufferSlice{11, 8192, 0, 4096};
    v.gated_bf16 = BufferSlice{10, 1 << 20, 32768, 4096};
    v.sig_f32 = BufferSlice{10, 1 << 20, 65536, 4};
    v.output_flags = kOutputBf16 | kOutputGated | kOutputAuxF32;
    ComputeError err;
    CHECK(validate_combine_view(v, err), "combine_view_ok", err.format());
    const auto refused = [&](const char *name, const CombineView &view, const char *field) {
        ComputeError e;
        const bool ok = validate_combine_view(view, e);
        CHECK(!ok && e.field == field, name, ok ? std::string("view was accepted") : e.format());
    };
    CombineView w = v;
    w.dim = 0;
    refused("combine_reject_dim", w, "dim");
    w = v;
    w.output_flags = kOutputAuxF32;
    refused("combine_reject_no_output", w, "output_flags");
    w = v;
    w.output_flags = kOutputBf16 | kOutputTerms;
    refused("combine_reject_unknown_flag", w, "output_flags");
    w = v;
    w.gate_bf16.length_bytes = 1;
    refused("combine_reject_gate_small", w, "gate_bf16");
    w = v;
    w.gate_bf16.offset_bytes = 4097;
    refused("combine_reject_gate_align", w, "gate_bf16");
    w = v;
    w.shared_bf16.length_bytes = 4094;
    refused("combine_reject_shared_small", w, "shared_bf16");
    w = v;
    w.routed_bf16.length_bytes = 4094;
    refused("combine_reject_routed_small", w, "routed_bf16");
    w = v;
    w.out_bf16.length_bytes = 4094;
    refused("combine_reject_out_small", w, "out_bf16");
    w = v;
    w.gated_bf16 = BufferSlice{};
    refused("combine_reject_gated_missing", w, "gated_bf16");
    w = v;
    w.sig_f32.offset_bytes = 65538;
    refused("combine_reject_sig_align", w, "sig_f32");
    w = v;
    w.out_bf16 = BufferSlice{10, 1 << 20, 16384 + 4094, 4096};  // the last routed word
    refused("combine_reject_out_over_routed", w, "overlap");
    w = v;
    w.out_bf16 = BufferSlice{10, 1 << 20, 8192, 4096};
    refused("combine_reject_out_over_shared", w, "overlap");
    w = v;
    w.gated_bf16 = BufferSlice{10, 1 << 20, 4096, 4096};  // covers the gate
    refused("combine_reject_gated_over_gate", w, "overlap");
    w = v;
    w.gated_bf16 = BufferSlice{11, 8192, 2048, 4096};
    refused("combine_reject_outputs_overlap", w, "overlap");
    w = v;
    w.sig_f32 = BufferSlice{10, 1 << 20, 32768 + 8, 4};
    refused("combine_reject_sig_in_gated", w, "overlap");
    // Without the final output, the routed input and the output slice are not looked at.
    w = v;
    w.output_flags = kOutputGated;
    w.routed_bf16 = BufferSlice{};
    w.out_bf16 = BufferSlice{};
    CHECK(validate_combine_view(w, err), "combine_view_gated_only", err.format());
}

void test_sublayer_plan() {
    using namespace stbl::models::qwen4_moe::metal;
    ComputeError err;
    const MoeSublayerShape shape = kQwen4MoeSublayerShape;

    MoeSublayerLayout lay;
    CHECK(moe_sublayer_layout(shape, kMoeTraceNone, lay, err), "sublayer_layout", err.format());
    CHECK(lay.total_bytes == 69136ull && lay.logits_bf16 == 0 && lay.shared_gate_up_bf16 == 512 &&
              lay.shared_mid_bf16 == 2560 && lay.shared_down_bf16 == 3584 && lay.shared_gate_bf16 == 7680 &&
              lay.routed == 7696 && lay.routed_layout.total_bytes == 57344 && lay.routed_sum_bf16 == 65040 &&
              lay.logits_f32 == kNoScratchRegion && lay.gated_bf16 == kNoScratchRegion && lay.sig_f32 == kNoScratchRegion,
          "sublayer_layout_formula", "Qwen4 sublayer scratch without trace is not 69,136 bytes in the documented order");
    CHECK(moe_sublayer_layout(shape, kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated, lay, err), "sublayer_layout_trace",
          err.format());
    {
        // The regions tile the scratch and start on 16-byte boundaries.
        const uint64_t starts[] = {lay.logits_bf16, lay.shared_gate_up_bf16, lay.shared_mid_bf16, lay.shared_down_bf16,
                                   lay.shared_gate_bf16, lay.routed, lay.routed_sum_bf16, lay.logits_f32,
                                   lay.shared_gate_up_f32, lay.shared_silu_f32, lay.shared_mid_f32, lay.shared_down_f32,
                                   lay.shared_gate_f32, lay.sig_f32, lay.gated_bf16, lay.total_bytes};
        const uint64_t sizes[] = {512, 2048, 1024, 4096, 16, 229376, 4096, 1024, 4096, 2048, 2048, 8192, 16, 16, 4096};
        bool tiles = lay.routed_layout.total_bytes == 229376ull;
        for (int i = 0; i < 15; ++i) tiles = tiles && (starts[i] % 16ull) == 0 && starts[i] + sizes[i] == starts[i + 1];
        CHECK(tiles, "sublayer_layout_trace_tiles", "traced regions do not tile the scratch");
    }
    CHECK(!moe_sublayer_layout(shape, 8u, lay, err) && err.field == "trace_flags", "sublayer_layout_flag", err.format());
    MoeSublayerShape bad_shape = shape;
    bad_shape.shared_inter = 500;
    CHECK(!moe_sublayer_layout(bad_shape, 0, lay, err) && err.field == "shape", "sublayer_layout_shared_inter", err.format());
    for (int32_t bad_shared : {1073741824, 268435456}) {
        bad_shape = shape;
        bad_shape.shared_inter = bad_shared;
        CHECK(!moe_sublayer_layout(bad_shape, 0, lay, err) && err.field == "shape",
              "sublayer_layout_shared_overflow", err.format());
    }
    bad_shape = shape;
    bad_shape.routed.num_experts = 250;
    CHECK(!moe_sublayer_layout(bad_shape, 0, lay, err) && err.field == "num_experts", "sublayer_layout_experts", err.format());
    bad_shape = shape;
    bad_shape.routed.hidden = 1000;
    CHECK(!moe_sublayer_layout(bad_shape, 0, lay, err) && err.field == "shape", "sublayer_layout_hidden", err.format());

    // A layer's residents in one buffer, ten BF16 expert slots in another, one scratch.
    const uint64_t res_bytes = 1ull << 24;
    ReadyRouter router;
    router.weights.layout = WeightLayout::kBf16RowMajor;
    router.weights.weights_slice = BufferSlice{700, res_bytes, 0, 256ull * 2048ull * 2ull};
    ReadySharedExpert shared;
    shared.gate_up.layout = shared.down.layout = shared.gate_row.layout = WeightLayout::kBf16RowMajor;
    shared.gate_up.weights_slice = BufferSlice{700, res_bytes, 1048576, 1024ull * 2048ull * 2ull};
    shared.down.weights_slice = BufferSlice{700, res_bytes, 5242880, 2048ull * 512ull * 2ull};
    shared.gate_row.weights_slice = BufferSlice{700, res_bytes, 7340032, 4ull * 2048ull * 2ull};
    const uint64_t slot_bytes = (1024ull * 2048ull + 2048ull * 512ull) * 2ull;
    const uint32_t slot_ids[10] = {200, 3, 255, 17, 0, 64, 99, 128, 42, 254};
    std::vector<ReadyExpertSlot> slots(10);
    for (uint32_t i = 0; i < 10; ++i) {
        slots[i].expert_id = slot_ids[i];
        slots[i].physical_slot = i;
        slots[i].gate_up.layout = slots[i].down.layout = WeightLayout::kBf16RowMajor;
        slots[i].gate_up.weights_slice = BufferSlice{600, 1ull << 30, i * slot_bytes, 1024ull * 2048ull * 2ull};
        slots[i].down.weights_slice = BufferSlice{600, 1ull << 30, i * slot_bytes + 1024ull * 2048ull * 2ull, 2048ull * 512ull * 2ull};
    }
    const BufferSlice input{300, 8192, 4096, 4096};
    const BufferSlice scratch{400, 1 << 20, 65536, 69136};
    const BufferSlice output{500, 8192, 64, 4096};

    RouterRequest rreq;
    rreq.shape = shape;
    rreq.router = &router;
    rreq.input_slice = input;
    rreq.scratch_slice = scratch;
    RouterPlan rplan;
    CHECK(plan_router(rreq, rplan, err), "router_plan_ok", err.format());
    CHECK(rplan.view.rows == 256 && rplan.view.k == 2048 && rplan.view.layout == WeightLayout::kBf16RowMajor &&
              rplan.view.weights.offset_bytes == 0 && rplan.view.input.offset_bytes == 4096 &&
              rplan.view.output_bf16.offset_bytes == 65536 && rplan.view.output_bf16.length_bytes == 512 &&
              rplan.view.output_flags == kOutputBf16,
          "router_plan_view", "router view");
    const auto router_refused = [&](const char *name, const RouterRequest &r, const char *field) {
        RouterPlan p;
        ComputeError e;
        const bool ok = plan_router(r, p, e);
        CHECK(!ok && e.field == field, name, ok ? std::string("request was accepted") : e.format());
    };
    RouterRequest rr = rreq;
    rr.router = nullptr;
    router_refused("router_reject_null", rr, "router");
    ReadyRouter f11_router = router;
    f11_router.weights.layout = WeightLayout::kF11W;
    rr = rreq;
    rr.router = &f11_router;
    router_refused("router_reject_layout", rr, "router");
    ReadyRouter short_router = router;
    short_router.weights.weights_slice.length_bytes -= 4096;
    rr = rreq;
    rr.router = &short_router;
    router_refused("router_reject_short_weights", rr, "weights");
    rr = rreq;
    rr.scratch_slice.length_bytes = 69136 - 16;
    router_refused("router_reject_small_scratch", rr, "scratch");
    rr = rreq;
    rr.input_slice.offset_bytes = 4104;
    router_refused("router_reject_input_align", rr, "input");
    rr = rreq;
    rr.scratch_slice = BufferSlice{700, res_bytes, 4096, 69136};
    router_refused("router_reject_scratch_in_weights", rr, "overlap");
    rr = rreq;
    rr.trace_flags = kMoeTraceF32;
    router_refused("router_reject_trace_small_scratch", rr, "scratch");

    MoeSublayerRequest req;
    req.shape = shape;
    const uint32_t routes[8] = {255, 17, 200, 0, 128, 3, 254, 64};
    for (uint32_t t = 0; t < 8; ++t) {
        req.expert_ids[t] = routes[t];
        req.weights[t] = 0.125f;
    }
    req.slots = slots.data();
    req.slot_count = slots.size();
    req.shared = &shared;
    req.input_slice = input;
    req.scratch_slice = scratch;
    req.output_slice = output;

    MoeSublayerPlan plan;
    CHECK(plan_moe_sublayer(req, plan, err), "sublayer_plan_ok", err.format());
    CHECK(plan.dispatches == 23, "sublayer_plan_dispatches", "expected 4 + 18 + 1 dispatches");
    const SharedExpertPlan &sp = plan.shared;
    CHECK(sp.gate_up.rows == 1024 && sp.gate_up.k == 2048 && sp.gate_up.weights.offset_bytes == 1048576 &&
              sp.gate_up.input.offset_bytes == 4096 && sp.gate_up.output_bf16.offset_bytes == 65536 + 512 &&
              sp.gate_up.output_bf16.length_bytes == 2048 && sp.swiglu.inter == 512 && sp.swiglu.count == 1 &&
              sp.swiglu.gate_up_bf16.offset_bytes == 65536 + 512 && sp.swiglu.mid_bf16.offset_bytes == 65536 + 2560 &&
              sp.down.rows == 2048 && sp.down.k == 512 && sp.down.weights.offset_bytes == 5242880 &&
              sp.down.input.offset_bytes == 65536 + 2560 && sp.down.output_bf16.offset_bytes == 65536 + 3584 &&
              sp.gate_row.rows == 4 && sp.gate_row.k == 2048 && sp.gate_row.weights.offset_bytes == 7340032 &&
              sp.gate_row.input.offset_bytes == 4096 && sp.gate_row.output_bf16.offset_bytes == 65536 + 7680 &&
              sp.gate_row.output_bf16.length_bytes == 8,
          "sublayer_plan_shared", "shared expert views");
    CHECK(plan.routed_request.scratch_slice.offset_bytes == 65536 + 7696 &&
              plan.routed_request.scratch_slice.length_bytes == 57344 &&
              plan.routed_request.output_slice.offset_bytes == 65536 + 65040 && plan.routed.dispatches == 18 &&
              plan.routed.gate_up[0].expert_id == 255 && plan.routed.sum.sum_bf16.offset_bytes == 65536 + 65040 &&
              plan.routed.down[7].output_bf16.offset_bytes == 65536ull + 7696ull + 24576ull + 7ull * 4096ull,
          "sublayer_plan_routed", "the routed half does not sit on its regions of the scratch");
    CHECK(plan.combine.dim == 2048 && plan.combine.gate_bf16.offset_bytes == 65536 + 7680 &&
              plan.combine.gate_bf16.length_bytes == 2 && plan.combine.shared_bf16.offset_bytes == 65536 + 3584 &&
              plan.combine.routed_bf16.offset_bytes == 65536 + 65040 && plan.combine.out_bf16.buffer_id == 500 &&
              plan.combine.out_bf16.offset_bytes == 64 && plan.combine.output_flags == kOutputBf16,
          "sublayer_plan_combine", "combine view");

    // The parts on their own.
    MoeSublayerRequest part = req;
    part.parts = kMoePartShared;
    part.output_slice = BufferSlice{};
    CHECK(plan_moe_sublayer(part, plan, err) && plan.dispatches == 4 && plan.routed.dispatches == 0 &&
              plan.combine.dim == 0,
          "sublayer_plan_shared_only", err.format());
    part.parts = kMoePartRouted;
    part.shared = nullptr;
    CHECK(plan_moe_sublayer(part, plan, err) && plan.dispatches == 18 && plan.shared.gate_up.rows == 0,
          "sublayer_plan_routed_only", err.format());
    part = req;
    part.parts = kMoePartRouted | kMoePartCombine;
    part.shared = nullptr;
    CHECK(plan_moe_sublayer(part, plan, err) && plan.dispatches == 19, "sublayer_plan_routed_combine", err.format());
    part = req;
    part.parts = kMoePartShared | kMoePartGated;
    part.trace_flags = kMoeTraceGated;
    part.scratch_slice.length_bytes = 69136 + 4096;
    part.output_slice = BufferSlice{};
    CHECK(plan_moe_sublayer(part, plan, err) && plan.dispatches == 5 && plan.combine.output_flags == kOutputGated &&
              plan.combine.gated_bf16.offset_bytes == 65536 + 69136,
          "sublayer_plan_gated", err.format());
    // Trace: every dispatch gets its FP32 outputs.
    part = req;
    part.trace_flags = kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated;
    part.scratch_slice.length_bytes = 1 << 19;
    CHECK(plan_moe_sublayer(part, plan, err) && plan.shared.gate_up.output_flags == (kOutputBf16 | kOutputF32) &&
              plan.shared.swiglu.output_flags == (kOutputBf16 | kOutputF32 | kOutputAuxF32) &&
              plan.shared.gate_row.output_f32.length_bytes == 16 &&
              plan.routed.sum.output_flags == (kOutputBf16 | kOutputF32 | kOutputTerms) &&
              plan.combine.output_flags == (kOutputBf16 | kOutputGated | kOutputAuxF32),
          "sublayer_plan_traced", err.format());

    const auto refused = [&](const char *name, const MoeSublayerRequest &r, const char *field) {
        MoeSublayerPlan p;
        ComputeError e;
        const bool ok = plan_moe_sublayer(r, p, e);
        CHECK(!ok && e.field == field, name, ok ? std::string("request was accepted") : e.format());
    };
    MoeSublayerRequest r = req;
    r.parts = 0;
    refused("sublayer_reject_no_parts", r, "parts");
    r = req;
    r.parts = 16u;
    refused("sublayer_reject_unknown_part", r, "parts");
    // Beside the combine, the gated part is the combine's own gated output: one dispatch.
    r = req;
    r.parts = kMoePartsAll | kMoePartGated;
    r.trace_flags = kMoeTraceGated;
    r.scratch_slice.length_bytes = 69136 + 4096;
    CHECK(plan_moe_sublayer(r, plan, err) && plan.dispatches == 23 &&
              plan.combine.output_flags == (kOutputBf16 | kOutputGated),
          "sublayer_plan_gated_with_combine", err.format());
    r = req;
    r.parts = kMoePartShared | kMoePartGated;
    refused("sublayer_reject_gated_without_region", r, "parts");
    r = req;
    r.shared = nullptr;
    refused("sublayer_reject_no_shared", r, "shared");
    ReadySharedExpert f11_shared = shared;
    f11_shared.down.layout = WeightLayout::kF11K;
    r = req;
    r.shared = &f11_shared;
    refused("sublayer_reject_shared_layout", r, "shared");
    ReadySharedExpert short_shared = shared;
    short_shared.gate_row.weights_slice.length_bytes = 4096;  // one row, not four
    r = req;
    r.shared = &short_shared;
    refused("sublayer_reject_one_row_gate", r, "weights");
    {
        MoeSublayerPlan p;
        ComputeError e;
        plan_moe_sublayer(r, p, e);
        CHECK(e.message.find("shared gate row") != std::string::npos, "sublayer_reject_names_dispatch", e.format());
    }
    r = req;
    r.expert_ids[0] = 5;  // a valid expert that is not loaded
    refused("sublayer_reject_missing_slot", r, "slots");
    r = req;
    r.expert_ids[5] = r.expert_ids[1];
    refused("sublayer_reject_duplicate_id", r, "expert_ids");
    r = req;
    r.scratch_slice.length_bytes = 69136 - 16;
    refused("sublayer_reject_small_scratch", r, "scratch");
    r = req;
    r.scratch_slice.offset_bytes = 65544;
    refused("sublayer_reject_scratch_align", r, "scratch");
    r = req;
    r.output_slice.length_bytes = 4094;
    refused("sublayer_reject_small_output", r, "output");
    r = req;
    r.output_slice = BufferSlice{400, 1 << 20, 65536 + 512, 4096};
    refused("sublayer_reject_output_in_scratch", r, "overlap");
    r = req;
    r.output_slice = BufferSlice{300, 8192, 4096, 4096};
    refused("sublayer_reject_output_over_input", r, "overlap");
    r = req;
    r.output_slice = BufferSlice{700, res_bytes, 5242880 + 64, 4096};
    refused("sublayer_reject_output_in_shared", r, "overlap");
    r = req;
    r.output_slice = BufferSlice{600, 1ull << 30, 2 * slot_bytes + 128, 4096};  // expert 255, rank 0
    refused("sublayer_reject_output_in_slot", r, "overlap");
    r = req;
    r.scratch_slice = BufferSlice{600, 1ull << 30, 9 * slot_bytes + 4096, 69136};  // expert 254's slot, routed
    refused("sublayer_reject_scratch_in_slot", r, "overlap");
    r = req;
    r.output_slice = BufferSlice{600, 1ull << 30, 8 * slot_bytes + 128, 4096};  // expert 42's slot, unselected
    refused("sublayer_reject_output_in_unselected_slot", r, "overlap");
    // Staged non-routed requests omit slots cleanly or check/protect any passed resident slots.
    r = req;
    r.parts = kMoePartShared;
    r.output_slice = BufferSlice{};
    r.slots = nullptr;
    r.slot_count = 0;
    CHECK(plan_moe_sublayer(r, plan, err), "sublayer_shared_only_no_slots", err.format());
    r.slot_count = 1;
    refused("sublayer_shared_only_null_slots", r, "slots");
    {
        std::vector<ReadyExpertSlot> bad_unselected = slots;
        bad_unselected[8].down.weights_slice.length_bytes = 0;
        r = req;
        r.parts = kMoePartShared;
        r.output_slice = BufferSlice{};
        r.slots = bad_unselected.data();
        r.slot_count = bad_unselected.size();
        refused("sublayer_shared_only_bad_slot_slice", r, "slots");
    }
    r = req;
    r.parts = kMoePartShared;
    r.output_slice = BufferSlice{};
    r.scratch_slice = BufferSlice{600, 1ull << 30, 8 * slot_bytes + 4096, 69136};  // overlaps unselected expert 42
    refused("sublayer_shared_only_scratch_in_unselected_slot", r, "overlap");
    {
        std::vector<ReadyExpertSlot> f11_exc_slots = slots;
        f11_exc_slots[8].gate_up.layout = WeightLayout::kF11K;
        f11_exc_slots[8].gate_up.exceptions_slice = BufferSlice{650, 1ull << 20, 4096, 65536};
        r = req;
        r.slots = f11_exc_slots.data();
        r.slot_count = f11_exc_slots.size();
        r.output_slice = BufferSlice{650, 1ull << 20, 8192, 4096};
        refused("sublayer_reject_output_in_unselected_exc", r, "overlap");
    }
    r = req;
    r.input_slice = BufferSlice{400, 1 << 20, 65536 + 65040, 4096};
    refused("sublayer_reject_scratch_over_input", r, "overlap");
    r = req;
    r.shape.routed.top_k = 9;
    refused("sublayer_reject_top_k", r, "top_k");

    // set_routes copies a selection.
    RouteSelection sel;
    sel.top_k = 8;
    for (uint32_t t = 0; t < 8; ++t) {
        sel.expert_ids[t] = slot_ids[t];
        sel.weights[t] = 0.0625f * static_cast<float>(t + 1);
    }
    r = req;
    CHECK(set_routes(r, sel, err) && plan_moe_sublayer(r, plan, err) && plan.routed.gate_up[4].expert_id == 0 &&
              plan.routed.sum.weights[7] == 0.5f,
          "sublayer_set_routes", err.format());
    {
        // A selection made for another top_k is refused whole. Taking it would drop its last
        // route with the weights still normalized over all of them, or, the other way round,
        // route expert 0 with weight 0 from the selection's unused entry.
        const auto unchanged = [&](const MoeSublayerRequest &a) {
            return memcmp(a.expert_ids, req.expert_ids, sizeof(req.expert_ids)) == 0 &&
                   memcmp(a.weights, req.weights, sizeof(req.weights)) == 0;
        };
        r = req;
        r.shape.routed.top_k = 7;
        CHECK(!set_routes(r, sel, err) && err.field == "top_k" && unchanged(r), "sublayer_set_routes_8_into_7",
              err.format());
        RouteSelection seven = sel;
        seven.top_k = 7;
        seven.expert_ids[7] = 0;
        seven.weights[7] = 0.0f;
        r = req;
        CHECK(!set_routes(r, seven, err) && err.field == "top_k" && unchanged(r), "sublayer_set_routes_7_into_8",
              err.format());
        r.shape.routed.top_k = 7;
        CHECK(set_routes(r, seven, err) && plan_moe_sublayer(r, plan, err) && plan.routed.sum.count == 7,
              "sublayer_set_routes_7_into_7", err.format());
    }
}

void test_resident_stage_and_fixture() {
    using namespace stbl::models::qwen4_moe::metal;
    ComputeError err;
    MoeSublayerShape shape;
    shape.routed.hidden = 512;
    shape.routed.inter = 512;
    shape.shared_inter = 512;
    const int32_t hidden = shape.routed.hidden;
    const size_t h = 512, n = 512;

    const std::vector<uint32_t> loaded = {0, 3, 17, 31, 42, 64, 77, 99, 128, 129, 150, 200, 201, 230, 254, 255};
    const auto scenarios = fixtures::sublayer_scenarios(loaded, 5, 777ull);
    const auto experts = fixtures::make_routed_experts(hidden, shape.routed.inter, loaded, 778ull, 0.03);
    const auto x = fixtures::make_sublayer_input(hidden, 779ull);
    CHECK(x[fixtures::kBoostColumn] == 0x3f80u, "fixture_input_boost_column", "the boost column must hold 1.0");

    const fixtures::SharedExpertWeights shared = fixtures::make_shared_expert(hidden, shape.shared_inter, -3.0f, 780ull);
    const auto router = fixtures::make_router(hidden, 256, scenarios[0].rows, fixtures::kUnloadedBoost, 781ull);

    // Staging: the merge and the padding.
    LayerResidents res;
    const LayerResidentSources src{router.data(), shared.gate.data(), shared.up.data(), shared.down.data(),
                                   shared.gate_row.data()};
    CHECK(assemble_layer_residents(shape, src, 7, res, err), "stage_assemble", err.format());
    bool merged = res.layer == 7 && res.router == router && res.shared_down == shared.down &&
                  res.shared_gate_up.size() == 2 * n * h && res.gate_row.size() == 4 * h &&
                  memcmp(res.shared_gate_up.data(), shared.gate.data(), n * h * 2) == 0 &&
                  memcmp(res.shared_gate_up.data() + n * h, shared.up.data(), n * h * 2) == 0 &&
                  memcmp(res.gate_row.data(), shared.gate_row.data(), h * 2) == 0;
    for (size_t i = h; i < 4 * h; ++i) merged = merged && res.gate_row[i] == 0x0000u;
    CHECK(merged, "stage_assemble_layout", "gate rows then up rows, and three zero rows after the gate row");

    // What the staging relies on: rows of a GEMV do not depend on each other.
    {
        float one_f32 = 0.0f, four_f32[4];
        uint16_t one_bf16 = 0, four_bf16[4];
        gemv_bf16_ref(shared.gate_row.data(), 1, hidden, x.data(), &one_f32, &one_bf16);
        gemv_bf16_ref(res.gate_row.data(), 4, hidden, x.data(), four_f32, four_bf16);
        bool ok = f32_bits(four_f32[0]) == f32_bits(one_f32) && four_bf16[0] == one_bf16;
        for (int r = 1; r < 4; ++r) ok = ok && f32_bits(four_f32[r]) == 0u && four_bf16[r] == 0x0000u;
        CHECK(ok, "stage_gate_row_padding", "row 0 of the padded gate is not the one-row GEMV, or a pad row is not +0.0");
        std::vector<float> merged_f32(2 * n), split_f32(2 * n);
        std::vector<uint16_t> merged_bf16(2 * n), split_bf16(2 * n);
        gemv_bf16_ref(res.shared_gate_up.data(), 1024, hidden, x.data(), merged_f32.data(), merged_bf16.data());
        gemv_bf16_ref(shared.gate.data(), 512, hidden, x.data(), split_f32.data(), split_bf16.data());
        gemv_bf16_ref(shared.up.data(), 512, hidden, x.data(), split_f32.data() + n, split_bf16.data() + n);
        CHECK(merged_bf16 == split_bf16 && memcmp(merged_f32.data(), split_f32.data(), 2 * n * 4) == 0,
              "stage_merged_gate_up", "the merged gate/up GEMV differs from the two separate ones");
    }

    const auto stage_refused = [&](const char *name, const LayerResidentSources &s, const char *field) {
        LayerResidents out;
        ComputeError e;
        const bool ok = assemble_layer_residents(shape, s, 0, out, e);
        CHECK(!ok && e.field == field && out.router.empty(), name, ok ? std::string("sources were accepted") : e.format());
    };
    LayerResidentSources bad = src;
    bad.shared_up = nullptr;
    stage_refused("stage_reject_missing", bad, "sources");
    std::vector<uint16_t> inf_router = router;
    inf_router[123456] = 0x7f80u;
    bad = src;
    bad.router = inf_router.data();
    stage_refused("stage_reject_inf_router", bad, "nonfinite");
    std::vector<uint16_t> nan_gate_row = shared.gate_row;
    nan_gate_row[511] = 0x7fc1u;
    bad = src;
    bad.gate_row = nan_gate_row.data();
    stage_refused("stage_reject_nan_gate_row", bad, "nonfinite");
    std::vector<uint16_t> inf_down = shared.down;
    inf_down[n * h - 1] = 0xff80u;
    bad = src;
    bad.shared_down = inf_down.data();
    stage_refused("stage_reject_inf_down", bad, "nonfinite");

    const LayerResidentOffsets at = layer_resident_offsets(shape);
    CHECK(at.router == 0 && at.shared_gate_up == 256ull * 512 * 2 && at.shared_down == at.shared_gate_up + 1024ull * 512 * 2 &&
              at.gate_row == at.shared_down + 512ull * 512 * 2 && at.total_bytes == at.gate_row + 4096,
          "stage_offsets", "offsets of a 512-wide layer");
    CHECK(layer_resident_offsets(kQwen4MoeSublayerShape).total_bytes == 7356416ull, "stage_offsets_qwen4",
          "a Qwen4 layer's staged matrices are not 7,356,416 bytes");
    std::vector<uint8_t> dst(at.total_bytes + 32, 0xEE);
    CHECK(copy_layer_residents(res, shape, dst.data() + 16, at.total_bytes, err), "stage_copy", err.format());
    CHECK(dst[15] == 0xEE && dst[16 + at.total_bytes] == 0xEE &&
              memcmp(dst.data() + 16 + at.shared_gate_up, res.shared_gate_up.data(), res.shared_gate_up.size() * 2) == 0 &&
              memcmp(dst.data() + 16 + at.gate_row, res.gate_row.data(), res.gate_row.size() * 2) == 0,
          "stage_copy_bytes", "staged bytes are not at their offsets, or a byte outside them was written");
    CHECK(!copy_layer_residents(res, shape, dst.data(), at.total_bytes - 1, err) && err.field == "dst", "stage_copy_small",
          err.format());
    LayerResidents wrong = res;
    wrong.gate_row.resize(h);
    CHECK(!copy_layer_residents(wrong, shape, dst.data(), at.total_bytes, err) && err.field == "residents",
          "stage_copy_one_row", err.format());

    // The scenarios route what they are built to route.
    for (const auto &sc : scenarios) {
        const std::string tag = std::string("fixture_scenario_") + sc.name;
        const auto rt = fixtures::make_router(hidden, 256, sc.rows, fixtures::kUnloadedBoost, 781ull);
        const auto sh = fixtures::make_shared_expert(hidden, shape.shared_inter, sc.gate_boost, 780ull);
        fixtures::SublayerReference ref;
        const bool ok = fixtures::moe_sublayer_ref(shape, rt, sh, experts, x.data(), nullptr, ref);
        if (std::string(sc.name) == "missing_slot") {
            CHECK(!ok, tag.c_str(), "the reference routed an expert that is not loaded");
            continue;
        }
        CHECK(ok, tag.c_str(), "reference failed");
        if (!ok) continue;
        bool all_loaded = true;
        uint32_t nonfinite = 0;
        for (uint32_t t = 0; t < 8; ++t) {
            all_loaded = all_loaded && std::find(loaded.begin(), loaded.end(), ref.routes.expert_ids[t]) != loaded.end();
        }
        for (uint16_t v : ref.out_bf16) nonfinite += bf16_is_finite(v) ? 0u : 1u;
        CHECK(all_loaded && nonfinite == 0, tag.c_str(), "routes " + ids_text(ref.routes.expert_ids, 8));
        const uint32_t *ids = ref.routes.expert_ids;
        const float *sc_scores = ref.routes.scores;
        if (std::string(sc.name) == "tie_at_cut") {
            bool lo = false, hi = false;
            for (uint32_t t = 0; t < 8; ++t) {
                lo = lo || ids[t] == loaded[2];
                hi = hi || ids[t] == loaded[6];
            }
            CHECK(lo && !hi && ref.logits_bf16[loaded[2]] == ref.logits_bf16[loaded[6]], tag.c_str(),
                  "experts " + std::to_string(loaded[2]) + " and " + std::to_string(loaded[6]) +
                      " must tie, and only the lower one be routed: " + ids_text(ids, 8));
        } else if (std::string(sc.name) == "tie_inside") {
            uint32_t equal_pairs = 0;
            for (uint32_t t = 1; t < 8; ++t) equal_pairs += f32_bits(sc_scores[t]) == f32_bits(sc_scores[t - 1]) ? 1u : 0u;
            CHECK(equal_pairs == 3, tag.c_str(), "expected a pair and a triple of equal scores in the routes");
        } else if (std::string(sc.name) == "all_tied") {
            std::vector<uint32_t> members(ids, ids + 8);
            std::sort(members.begin(), members.end());
            bool lowest = true;
            for (uint32_t t = 0; t < 8; ++t) {
                lowest = lowest && members[t] == loaded[t] && f32_to_bf16_rne(ref.routes.weights[t]) == 0x3e00u;
            }
            CHECK(lowest, tag.c_str(), "a sixteen-way tie must route the eight lowest loaded experts: " + ids_text(ids, 8));
        } else if (std::string(sc.name) == "skewed") {
            CHECK(ref.routes.weights[0] > 4.0f * ref.routes.weights[7], tag.c_str(), "weights are not skewed");
            CHECK(ref.gate_bf16 != 0 && f32_to_bf16_rne(ref.sig_f32) == 0x3f80u, tag.c_str(), "the gate is not fully open");
        } else if (std::string(sc.name) == "flat") {
            CHECK(ref.routes.weights[0] < 4.0f * ref.routes.weights[7], tag.c_str(), "weights are not close");
            CHECK(ref.sig_f32 < 1e-6f, tag.c_str(), "the gate is not closed");
        }
        // Replayed routes leave the router's own values alone and change the routed half.
        RouteSelection replay = ref.routes;
        std::swap(replay.expert_ids[0], replay.expert_ids[7]);
        fixtures::SublayerReference ref2;
        CHECK(fixtures::moe_sublayer_ref(shape, rt, sh, experts, x.data(), &replay, ref2) &&
                  ref2.logits_bf16 == ref.logits_bf16 && ref2.gated_bf16 == ref.gated_bf16 &&
                  ref2.routes.expert_ids[0] == ref.routes.expert_ids[7] &&
                  (std::string(sc.name) == "all_tied" || ref2.out_bf16 != ref.out_bf16),
              tag.c_str(), "replayed routes");
    }
}

// How a device's sublayer is compared with the host: the reference anchored at the sigmoid the
// device traced, SiLU and the sigmoid by distance, every other stage bit for bit.
void test_host_comparison_of_exp_stages() {
    using namespace stbl::models::qwen4_moe::metal;
    using fixtures::ExpStageDistance;
    using fixtures::first_image_difference;
    using fixtures::reference_image;
    ComputeError err;

    // Zero and subnormal values on both sides are what a flush leaves. A normal value is not.
    CHECK(ulp_diff_f32_flushed(0.0f, f32_from_bits(0x00000123u)) == 0u &&
              ulp_diff_f32_flushed(f32_from_bits(0x80000000u), f32_from_bits(0x00400000u)) == 0u &&
              ulp_diff_f32_flushed(f32_from_bits(0x007fffffu), 0.0f) == 0u,
          "ulp_flushed_subnormal", "zero against a subnormal must not count");
    CHECK(ulp_diff_f32_flushed(0.0f, f32_from_bits(0x00800000u)) == 0x00800000u &&
              ulp_diff_f32_flushed(f32_from_bits(0x00800000u), f32_from_bits(0x007fffffu)) == 1u &&
              ulp_diff_f32_flushed(f32_from_bits(0x3f800003u), 1.0f) == 3u &&
              ulp_diff_f32_flushed(f32_from_bits(0xbf800000u), 1.0f) == 0xffffffffu,
          "ulp_flushed_normal", "a normal value must be measured as ulp_diff_f32 measures it");
    // The device results of Phase 2.5 were accepted against this bound, with 2 measured. A wider
    // one needs a new measurement over every finite BF16 input.
    CHECK(kExpMaxUlp == 3u, "exp_bound", "the exp bound is not the one the device tests were measured against");

    // A gate near a rounding boundary of the sigmoid, and the value on the other side of it.
    const fixtures::BoundaryGate near = fixtures::find_boundary_gate(kExpMaxUlp);
    CHECK(near.found && ulp_diff_f32(near.across, near.sig) <= kExpMaxUlp &&
              f32_to_bf16_rne(near.across) != f32_to_bf16_rne(near.sig),
          "boundary_gate", "no gate has a sigmoid within the exp bound of a rounding boundary");
    if (!near.found) return;
    CHECK(!fixtures::find_boundary_gate(0).found, "boundary_gate_zero_steps", "a gate was found without a step to take");

    // The combine reference: the anchor replaces the host's sigmoid before the rounding, and
    // everything after it follows.
    {
        const int32_t dim = 64;
        const auto shared = make_dense_bf16_vec(static_cast<size_t>(dim), 9101ull, 4.0f);
        const auto routed = make_dense_bf16_vec(static_cast<size_t>(dim), 9102ull, 4.0f);
        std::vector<uint16_t> out0(dim), gated0(dim), out1(dim), gated1(dim), out2(dim), gated2(dim);
        float sig0 = -7.0f, sig1 = -7.0f, sig2 = -7.0f;
        moe_combine_ref(near.gate, shared.data(), routed.data(), dim, out0.data(), gated0.data(), &sig0);
        moe_combine_ref(near.gate, shared.data(), routed.data(), dim, out1.data(), gated1.data(), &sig1, &near.across);
        moe_combine_ref(near.gate, shared.data(), routed.data(), dim, out2.data(), gated2.data(), &sig2, &near.sig);
        const float across_bf16 = bf16_to_f32(f32_to_bf16_rne(near.across));
        bool follows = true;
        for (int32_t d = 0; d < dim; ++d) {
            const uint16_t want_gated = f32_to_bf16_rne(across_bf16 * bf16_to_f32(shared[d]));
            follows = follows && gated1[d] == want_gated &&
                      out1[d] == f32_to_bf16_rne(bf16_to_f32(routed[d]) + bf16_to_f32(want_gated));
        }
        CHECK(follows && gated1 != gated0 && out1 != out0, "combine_anchor_followed",
              "the gated vector and the output must be computed from the anchor's BF16 word");
        CHECK(f32_bits(sig0) == f32_bits(near.sig) && f32_bits(sig1) == f32_bits(near.sig), "combine_anchor_host_sig",
              "the sigmoid reported is the host's own, anchored or not");
        CHECK(gated2 == gated0 && out2 == out0 && f32_bits(sig2) == f32_bits(sig0), "combine_anchor_at_host",
              "an anchor at the host's own sigmoid must change nothing");
    }

    // A sublayer whose gate is that gate.
    MoeSublayerShape shape;
    shape.routed.hidden = 512;
    shape.routed.inter = 512;
    shape.shared_inter = 512;
    const int32_t hidden = shape.routed.hidden;
    const size_t h = 512;
    const std::vector<uint32_t> loaded = {0, 3, 17, 31, 42, 64, 77, 99, 128, 129, 150, 200, 201, 230, 254, 255};
    const auto scenarios = fixtures::sublayer_scenarios(loaded, 5, 9201ull);
    const auto experts = fixtures::make_routed_experts(hidden, shape.routed.inter, loaded, 9202ull, 0.03);
    const auto x = fixtures::make_sublayer_input(hidden, 9203ull);
    const auto router = fixtures::make_router(hidden, 256, scenarios[0].rows, fixtures::kUnloadedBoost, 9204ull);
    fixtures::SharedExpertWeights shared = fixtures::make_shared_expert(hidden, shape.shared_inter, 0.0f, 9205ull);
    shared.gate_row = fixtures::exact_gate_row(hidden, near.gate);

    fixtures::SublayerReference host, anchored, at_host;
    const bool refs = fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, host) &&
                      fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, anchored, &near.across) &&
                      fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, at_host, &near.sig);
    CHECK(refs, "sublayer_anchor_refs", "reference failed");
    if (!refs) return;
    CHECK(host.gate_bf16 == near.gate && f32_bits(host.sig_f32) == f32_bits(near.sig), "sublayer_anchor_gate",
          "the exact gate row does not give the gate");
    CHECK(anchored.gated_bf16 != host.gated_bf16 && anchored.out_bf16 != host.out_bf16 &&
              anchored.shared_down_bf16 == host.shared_down_bf16 && anchored.routed.routed_bf16 == host.routed.routed_bf16 &&
              f32_bits(anchored.sig_f32) == f32_bits(host.sig_f32),
          "sublayer_anchor_followed", "the anchor must move the gated vector and the output, and nothing before them");
    CHECK(at_host.gated_bf16 == host.gated_bf16 && at_host.out_bf16 == host.out_bf16, "sublayer_anchor_at_host",
          "an anchor at the host's own sigmoid must change nothing");

    // A device run made on the host: every value as the anchored reference has it, canaries in
    // the padding, and the sigmoid the device traced.
    fixtures::SublayerImage like;
    like.shape = shape;
    CHECK(moe_sublayer_layout(shape, kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated, like.layout, err), "sublayer_anchor_layout",
          err.format());
    like.scratch.assign(like.layout.total_bytes, 0xEE);
    like.out.assign(h, 0xEEEEu);
    const auto device_run = [&](const fixtures::SublayerReference &ref, float traced_sig) {
        fixtures::SublayerImage img = reference_image(like, ref);
        memcpy(img.scratch.data() + img.layout.sig_f32, &traced_sig, 4);
        return img;
    };
    const auto starts_with = [](const std::string &s, const char *prefix) { return s.rfind(prefix, 0) == 0; };
    const fixtures::SublayerImage device = device_run(anchored, near.across);
    CHECK(f32_bits(fixtures::traced_sig_f32(device)) == f32_bits(near.across), "traced_sig", "the traced sigmoid was not read back");
    {
        ExpStageDistance dist;
        std::string where;
        CHECK(!first_image_difference(reference_image(device, anchored), device, {}, {}, where, &dist) &&
                  dist.sig_ulp == ulp_diff_f32(near.across, near.sig) && dist.sig_rounds_apart && dist.silu_max_ulp == 0u,
              "host_compare_anchored", "a sigmoid across the boundary, within the bound: " + where);
        // What the anchor is for: against the host's own sigmoid the same run differs at the
        // gated vector, though nothing in it is wrong.
        ExpStageDistance unanchored;
        CHECK(first_image_difference(reference_image(device, host), device, {}, {}, where, &unanchored) &&
                  starts_with(where, "gated_bf16"),
              "host_compare_unanchored", "the unanchored reference must differ at the gated vector: " + where);
        // Bit for bit, as two runs on one device are compared, the sigmoid itself differs.
        CHECK(first_image_difference(reference_image(device, anchored), device, {}, {}, where) && starts_with(where, "sig_f32"),
              "host_compare_exact", "without a distance rule the sigmoid must be the first difference: " + where);
        // A run whose sigmoid is the host's rounds as the host does.
        ExpStageDistance same;
        CHECK(!first_image_difference(reference_image(device_run(host, near.sig), host), device_run(host, near.sig), {}, {},
                                      where, &same) &&
                  same.sig_ulp == 0u && !same.sig_rounds_apart,
              "host_compare_same_sig", where);
    }

    // The bound on the sigmoid: at it and one step past it, each run with its own anchor.
    for (const uint32_t ulps : {kExpMaxUlp, kExpMaxUlp + 1u}) {
        const float far = f32_from_bits(f32_bits(near.sig) + ulps);
        fixtures::SublayerReference ref;
        CHECK(fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, ref, &far), "host_compare_sig_bound",
              "reference failed");
        const fixtures::SublayerImage img = device_run(ref, far);
        ExpStageDistance dist;
        std::string where;
        const bool differs = first_image_difference(reference_image(img, ref), img, {}, {}, where, &dist);
        CHECK(differs == (ulps > kExpMaxUlp) && dist.sig_ulp == ulps && (!differs || starts_with(where, "sig_f32 element 0:")),
              "host_compare_sig_bound", std::to_string(ulps) + " ULP: " + (differs ? where : std::string("no difference")));
    }

    // The bound on SiLU, per rank and in the shared expert. The traced value is moved alone: the
    // stages after it are the device's own and stay as the reference has them.
    struct SiluWord {
        const char *where;
        uint64_t offset;
    };
    const RoutedScratchLayout &r = like.layout.routed_layout;
    const SiluWord words[] = {
        {"routed_silu_f32 rank 5 element 17:", like.layout.routed + r.silu_f32 + 5 * r.inter_f32_stride + 17 * 4},
        {"shared_silu_f32 element 300:", like.layout.shared_silu_f32 + 300 * 4},
    };
    for (const SiluWord &w : words) {
        for (const uint32_t ulps : {kExpMaxUlp, kExpMaxUlp + 1u}) {
            fixtures::SublayerImage img = device;
            uint32_t bits = 0;
            memcpy(&bits, img.scratch.data() + w.offset, 4);
            CHECK((bits & 0x7f800000u) != 0u, "host_compare_silu_bound", "the fixture's SiLU value is not a normal number");
            bits += ulps;
            memcpy(img.scratch.data() + w.offset, &bits, 4);
            ExpStageDistance dist;
            std::string where;
            const bool differs = first_image_difference(reference_image(img, anchored), img, {}, {}, where, &dist);
            CHECK(differs == (ulps > kExpMaxUlp) && dist.silu_max_ulp == ulps && (!differs || starts_with(where, w.where)),
                  "host_compare_silu_bound",
                  std::string(w.where) + " " + std::to_string(ulps) + " ULP: " + (differs ? where : std::string("no difference")));
        }
    }

    // A stage after the rounding is exact: one bit of a mid value is a difference there, before
    // the sigmoid is looked at.
    {
        fixtures::SublayerImage img = device;
        img.scratch[like.layout.routed + r.mid_bf16 + 2 * r.mid_bf16_stride + 9 * 2] ^= 0x01u;
        ExpStageDistance dist;
        std::string where;
        CHECK(first_image_difference(reference_image(img, anchored), img, {}, {}, where, &dist) &&
                  starts_with(where, "routed_mid_bf16 rank 2 element 9:"),
              "host_compare_exact_after_rounding", where);
    }
}

// An expert store catalog as open_catalog builds it, with no files behind it. Every exception
// count starts at zero: set them in index_entries, then call layout_exceptions.
ExpertStoreCatalog build_expert_catalog(uint32_t main_layers, uint32_t mtp_layers, uint32_t experts,
                                        const std::vector<std::pair<int32_t, int32_t>> &shapes) {
    ExpertStoreCatalog es;
    es.experts = experts;
    es.blocks = static_cast<uint32_t>(shapes.size());
    std::vector<ExpertProjectionCatalog> projections;
    for (size_t b = 0; b < shapes.size(); ++b) {
        ExpertProjectionCatalog pc;
        pc.projection_index = static_cast<uint32_t>(b);
        pc.rows = shapes[b].first;
        pc.k = shapes[b].second;
        pc.slot_offset = es.expert_bytes;
        pc.packed_bytes = f11::expert_block_bytes(pc.rows, pc.k);
        pc.raw_bf16_bytes = 2ull * static_cast<uint64_t>(pc.rows) * static_cast<uint64_t>(pc.k);
        es.expert_bytes += pc.packed_bytes;
        projections.push_back(pc);
    }
    const uint32_t layer_counts[2] = {main_layers, mtp_layers};
    uint32_t manifest_layer = 0;
    for (uint32_t g = 0; g < 2; ++g) {
        if (layer_counts[g] == 0) continue;
        ExpertGroupCatalog gc;
        gc.group = static_cast<ExpertGroup>(g);
        gc.first_manifest_layer = manifest_layer;
        gc.layer_count = layer_counts[g];
        es.groups.push_back(gc);
        for (uint32_t layer = 0; layer < layer_counts[g]; ++layer) {
            ExpertLayerCatalog lc;
            lc.group = gc.group;
            lc.group_layer = layer;
            lc.manifest_layer = manifest_layer++;
            lc.manifest_ordinal = static_cast<uint32_t>(es.layers.size());
            lc.projections = projections;
            es.layers.push_back(lc);
        }
    }
    es.index_entries.resize(es.layers.size() * experts * shapes.size());
    return es;
}

// Lays the exception ranges end to end in store order, as the converter writes exc.bin.
void layout_exceptions(ExpertStoreCatalog &es) {
    const size_t per_layer = static_cast<size_t>(es.experts) * es.blocks;
    es.esc_total = 0;
    for (size_t li = 0; li < es.layers.size(); ++li) {
        es.layers[li].esc_first = es.esc_total;
        for (size_t i = 0; i < per_layer; ++i) {
            ExpertIndexEntry &ix = es.index_entries[li * per_layer + i];
            ix.first = static_cast<uint32_t>(es.esc_total);
            es.esc_total += ix.esc;
        }
        es.layers[li].esc_n = es.esc_total - es.layers[li].esc_first;
    }
}

ExpertIndexEntry &index_entry(ExpertStoreCatalog &es, ExpertGroup group, uint32_t layer, uint32_t expert,
                              uint32_t projection) {
    size_t li = 0;
    while (es.layers[li].group != group || es.layers[li].group_layer != layer) ++li;
    return es.index_entries[(li * es.experts + expert) * es.blocks + projection];
}

struct LedgerVisit {
    fixtures::SweepPath path;
    fixtures::SweepTarget target;
    uint32_t projection;
    uint64_t packed_bytes;
    ByteRange exceptions;
};

constexpr FileId kBuiltExcFile = 7;

// What a sweep reports to the ledger: both paths for each projection of each target, the slot
// located as WeightStore::locate_expert locates it.
std::vector<LedgerVisit> walk_catalog(const ExpertStoreCatalog &es) {
    std::vector<LedgerVisit> out;
    for (const auto &t : fixtures::enumerate_sweep_targets(es)) {
        size_t li = 0;
        while (es.layers[li].group != t.group || es.layers[li].group_layer != t.layer) ++li;
        for (uint32_t b = 0; b < es.blocks; ++b) {
            const ExpertIndexEntry &ix = es.index_entries[(li * es.experts + t.expert) * es.blocks + b];
            for (auto path : {fixtures::SweepPath::kControl, fixtures::SweepPath::kCandidate}) {
                out.push_back({path, t, b, es.layers[li].projections[b].packed_bytes,
                               ByteRange{kBuiltExcFile, ix.first, ix.esc}});
            }
        }
    }
    return out;
}

bool close_visits(const std::vector<LedgerVisit> &visits, const fixtures::CoverageExpectation &want,
                  fixtures::CoverageSummary &sum, std::string &err) {
    fixtures::CoverageLedger ledger;
    for (const auto &v : visits) ledger.record(v.path, v.target, v.projection, v.packed_bytes, v.exceptions);
    return ledger.close(want, sum, err);
}

void test_sweep_targets_and_coverage() {
    using namespace fixtures;
    const ExpertGroup kMain = ExpertGroup::kMain, kMtp = ExpertGroup::kMtp;
    const SweepPath kControl = SweepPath::kControl, kCandidate = SweepPath::kCandidate;
    const auto u64 = [](uint64_t v) { return std::to_string(v); };
    // A target built by a call: braces inside CHECK would split its arguments.
    const auto slot = [](ExpertGroup group, uint32_t layer, uint32_t expert) {
        return SweepTarget{group, layer, expert};
    };

    // A small store: 3 main layers and 1 MTP layer of 4 experts, 2 projections each.
    ExpertStoreCatalog es = build_expert_catalog(3, 1, 4, {{8, 1024}, {16, 512}});
    for (size_t i = 0; i < es.index_entries.size(); ++i) {
        es.index_entries[i].esc = static_cast<uint32_t>(1 + mix64(i) % 40);
    }
    // Two empty ranges at one offset, and known lengths where a case below moves a range.
    index_entry(es, kMain, 0, 2, 1).esc = 0;
    index_entry(es, kMain, 0, 3, 0).esc = 0;
    index_entry(es, kMain, 1, 1, 0).esc = 7;
    index_entry(es, kMain, 1, 1, 1).esc = 5;
    index_entry(es, kMain, 1, 2, 0).esc = 3;
    index_entry(es, kMtp, 0, 3, 1).esc = 9;
    layout_exceptions(es);

    // ---- targets in store order
    {
        const std::vector<SweepTarget> targets = enumerate_sweep_targets(es);
        CHECK(targets.size() == 16, "sweep_targets_count", u64(targets.size()));
        const size_t at[] = {0, 3, 4, 11, 12, 15};
        const SweepTarget want_at[] = {{kMain, 0, 0}, {kMain, 0, 3}, {kMain, 1, 0},
                                       {kMain, 2, 3}, {kMtp, 0, 0},  {kMtp, 0, 3}};
        for (size_t i = 0; i < 6 && targets.size() == 16; ++i) {
            CHECK(targets[at[i]] == want_at[i], "sweep_targets_store_order",
                  "target " + u64(at[i]) + " is " + target_name(targets[at[i]]));
        }
        CHECK(target_name(slot(kMain, 1, 2)) == "main L1 E2" && target_name(slot(kMtp, 0, 3)) == "mtp L0 E3",
              "sweep_target_name", target_name(slot(kMain, 1, 2)));
    }

    // ---- the expectation a catalog gives
    const CoverageExpectation want = coverage_of_catalog(es);
    CHECK(want.groups.size() == 2 && want.groups[0].group == kMain && want.groups[0].layers == 3 &&
              want.groups[1].group == kMtp && want.groups[1].layers == 1 && want.experts == 4 && want.projections == 2,
          "coverage_of_catalog_shape", "groups, experts or projections differ from the catalog");
    CHECK(want.packed_bytes == 16 * es.expert_bytes && want.exception_bytes == es.esc_total && es.esc_total > 0,
          "coverage_of_catalog_bytes", u64(want.packed_bytes) + " packed, " + u64(want.exception_bytes) + " exception");
    CHECK(want.comparisons(kMain) == 24 && want.comparisons(kMtp) == 8, "coverage_comparisons",
          u64(want.comparisons(kMain)) + " main, " + u64(want.comparisons(kMtp)) + " mtp");

    // ---- a complete walk closes
    const std::vector<LedgerVisit> complete = walk_catalog(es);
    CoverageSummary sum;
    std::string err;
    {
        const bool ok = close_visits(complete, want, sum, err);
        CHECK(ok && sum.closed && err.empty() && complete.size() == 64, "coverage_complete_closes", err);
        for (const auto &p : sum.paths) {
            CHECK(p.main_comparisons == 24 && p.mtp_comparisons == 8 && p.repeated == 0 && p.unexpected == 0 &&
                      p.packed_bytes == want.packed_bytes && p.exception_bytes == want.exception_bytes,
                  "coverage_complete_summary", u64(p.main_comparisons) + " main, " + u64(p.mtp_comparisons) + " mtp");
        }
        // The ledger does not depend on the order of the reports.
        const std::vector<LedgerVisit> reversed(complete.rbegin(), complete.rend());
        CHECK(close_visits(reversed, want, sum, err) && sum.closed, "coverage_any_order_closes", err);
    }

    const auto at = [&](SweepPath path, ExpertGroup group, uint32_t layer, uint32_t expert, uint32_t projection) {
        size_t i = 0;
        while (complete[i].path != path || !(complete[i].target == SweepTarget{group, layer, expert}) ||
               complete[i].projection != projection) {
            ++i;
        }
        return i;
    };
    // An altered walk must stay open and say exactly what is wrong with it.
    const auto expect_open = [&](const char *name, const std::vector<LedgerVisit> &visits,
                                 const CoverageExpectation &expectation, const std::string &message) {
        const bool ok = close_visits(visits, expectation, sum, err);
        CHECK(!ok && !sum.closed && err == message, name, std::string(ok ? "closed" : "open") + ": " + err);
    };

    // ---- a walk that leaves something out or takes something twice
    {
        std::vector<LedgerVisit> v;
        for (const auto &x : complete) {
            if (!(x.target == slot(kMain, 1, 2))) v.push_back(x);
        }
        expect_open("coverage_slot_missing", v, want, "control path: main L1 E2 projection 0 was not visited");
        CHECK(sum.paths[0].main_comparisons == 22 && sum.paths[1].main_comparisons == 22 &&
                  sum.paths[0].mtp_comparisons == 8,
              "coverage_slot_missing_counts", u64(sum.paths[0].main_comparisons));

        v = complete;
        for (const auto &x : complete) {
            if (x.target == slot(kMain, 2, 0)) v.push_back(x);
        }
        expect_open("coverage_slot_repeated", v, want, "control path: main L2 E0 projection 0 was visited 2 times");
        // The second visit is counted apart: it adds no comparison and no bytes.
        CHECK(sum.paths[0].repeated == 2 && sum.paths[1].repeated == 2 && sum.paths[0].main_comparisons == 24 &&
                  sum.paths[0].packed_bytes == want.packed_bytes && sum.paths[0].exception_bytes == want.exception_bytes,
              "coverage_slot_repeated_counts", u64(sum.paths[0].repeated));

        v.clear();
        for (const auto &x : complete) {
            if (x.target.group != kMtp) v.push_back(x);
        }
        expect_open("coverage_mtp_left_out", v, want, "control path: mtp L0 E0 projection 0 was not visited");
        CHECK(sum.paths[0].mtp_comparisons == 0 && sum.paths[0].main_comparisons == 24, "coverage_mtp_left_out_counts",
              u64(sum.paths[0].mtp_comparisons));

        v = complete;
        v.erase(v.begin() + static_cast<std::ptrdiff_t>(at(kCandidate, kMain, 2, 3, 1)));
        expect_open("coverage_path_short", v, want, "candidate path: main L2 E3 projection 1 was not visited");
        CHECK(sum.paths[0].main_comparisons == 24 && sum.paths[1].main_comparisons == 23, "coverage_path_short_counts",
              u64(sum.paths[1].main_comparisons));

        expect_open("coverage_nothing_recorded", {}, want, "control path: main L0 E0 projection 0 was not visited");
    }

    // ---- a walk that reports something the expectation does not hold
    {
        const ByteRange nothing{kBuiltExcFile, 0, 0};
        std::vector<LedgerVisit> v = complete;
        v.push_back({kControl, {kMain, 0, 4}, 0, 1, nothing});
        expect_open("coverage_unexpected_expert", v, want, "control path: main L0 E4 projection 0 is not in the expectation");
        CHECK(sum.paths[0].unexpected == 1 && sum.paths[1].unexpected == 0 &&
                  sum.paths[0].packed_bytes == want.packed_bytes,
              "coverage_unexpected_counts", u64(sum.paths[0].unexpected));
        v = complete;
        v.push_back({kCandidate, {kMain, 3, 0}, 1, 1, nothing});
        expect_open("coverage_unexpected_layer", v, want, "candidate path: main L3 E0 projection 1 is not in the expectation");
        v = complete;
        v.push_back({kControl, {kMtp, 0, 0}, 2, 1, nothing});
        expect_open("coverage_unexpected_projection", v, want, "control path: mtp L0 E0 projection 2 is not in the expectation");

        CoverageExpectation main_only = want;
        main_only.groups.pop_back();
        expect_open("coverage_unexpected_group", complete, main_only,
                    "control path: mtp L0 E0 projection 0 is not in the expectation");
        CHECK(sum.paths[0].unexpected == 8 && sum.paths[1].unexpected == 8, "coverage_unexpected_group_counts",
              u64(sum.paths[0].unexpected));
    }

    // ---- byte totals
    {
        std::vector<LedgerVisit> v = complete;
        v[at(kControl, kMain, 0, 1, 0)].packed_bytes += 1;
        expect_open("coverage_packed_bytes_over", v, want,
                    "control path: " + u64(want.packed_bytes + 1) + " packed bytes recorded, " + u64(want.packed_bytes) +
                        " expected");
        v = complete;
        v[at(kCandidate, kMtp, 0, 3, 1)].packed_bytes -= 1;
        expect_open("coverage_packed_bytes_under", v, want,
                    "candidate path: " + u64(want.packed_bytes - 1) + " packed bytes recorded, " +
                        u64(want.packed_bytes) + " expected");
    }

    // ---- exception ranges: main L1 E1 projection 0 holds [o - 7, o), projection 1 [o, o + 5), and
    // main L1 E2 projection 0 [o + 5, o + 8)
    {
        const size_t x = at(kCandidate, kMain, 1, 1, 1);
        const uint64_t o = complete[x].exceptions.offset;
        std::vector<LedgerVisit> v = complete;
        v[x].exceptions.offset = o - 1;
        expect_open("coverage_exception_overlap", v, want,
                    "candidate path: the exception range [" + u64(o - 1) + ", " + u64(o + 4) +
                        ") of main L1 E1 projection 1 overlaps that of main L1 E1 projection 0, which ends at " + u64(o));
        v = complete;
        v[x].exceptions.offset = o + 1;
        expect_open("coverage_exception_gap", v, want,
                    "candidate path: exception bytes [" + u64(o) + ", " + u64(o + 1) +
                        ") belong to no projection; the next range is that of main L1 E1 projection 1");
        v = complete;
        v[x].exceptions.length = 4;
        expect_open("coverage_exception_range_short", v, want,
                    "candidate path: exception bytes [" + u64(o + 4) + ", " + u64(o + 5) +
                        ") belong to no projection; the next range is that of main L1 E2 projection 0");
        v = complete;
        v[x].exceptions.length = 6;
        expect_open("coverage_exception_range_long", v, want,
                    "candidate path: the exception range [" + u64(o + 5) + ", " + u64(o + 8) +
                        ") of main L1 E2 projection 0 overlaps that of main L1 E1 projection 1, which ends at " +
                        u64(o + 6));

        // The last range of the store one byte short: every range follows the one before it, and
        // the total is still wrong.
        v = complete;
        v[at(kControl, kMtp, 0, 3, 1)].exceptions.length -= 1;
        expect_open("coverage_exception_total_short", v, want,
                    "control path: the exception ranges end at " + u64(es.esc_total - 1) + ", expected " +
                        u64(es.esc_total));

        // Two projections with each other's range: the same bytes as a set, in the wrong order.
        v = complete;
        std::swap(v[x].exceptions, v[at(kCandidate, kMain, 1, 1, 0)].exceptions);
        expect_open("coverage_exception_ranges_swapped", v, want,
                    "candidate path: exception bytes [" + u64(o - 7) + ", " + u64(o) +
                        ") belong to no projection; the next range is that of main L1 E1 projection 0");
        CHECK(sum.paths[1].exception_bytes == want.exception_bytes, "coverage_exception_ranges_swapped_total",
              u64(sum.paths[1].exception_bytes));

        v = complete;
        v[at(kControl, kMain, 2, 2, 0)].exceptions.file_id = kBuiltExcFile + 1;
        expect_open("coverage_exception_other_file", v, want,
                    "control path: the exception range of main L2 E2 projection 0 is in file 8, that of main L0 E0 "
                    "projection 0 in file 7");
    }

    // ---- a catalog with the pinned store's layers, experts, shapes and exception total
    ExpertStoreCatalog pinned = build_expert_catalog(40, 1, 256, {{1024, 2048}, {2048, 512}});
    {
        const uint64_t n = pinned.index_entries.size();
        const uint64_t total = 935252630ull;
        for (uint64_t i = 0; i < n; ++i) {
            // The two projections of a slot move the same count in opposite directions, so the
            // counts differ from slot to slot and still add up to the total.
            const uint64_t swing = mix64(i / 2) % 10000;
            pinned.index_entries[i].esc =
                static_cast<uint32_t>(total / n + (i < total % n ? 1 : 0) + (i % 2 ? 0 : 2 * swing) - swing);
        }
    }
    // Moves exceptions from one projection of a slot to the other, which keeps the total.
    const auto favour = [](ExpertStoreCatalog &cat, ExpertGroup group, uint32_t layer, uint32_t expert,
                           uint32_t projection, uint32_t count) {
        index_entry(cat, group, layer, expert, projection).esc += count;
        index_entry(cat, group, layer, expert, 1 - projection).esc -= count;
    };
    // The highest-rate slots of the planning scan. No swing reaches 20,000.
    favour(pinned, kMain, 2, 19, 0, 20000);
    favour(pinned, kMain, 26, 209, 1, 20000);
    layout_exceptions(pinned);

    const CoverageExpectation pinned_want = qwen4_pinned_coverage();
    {
        CHECK(pinned.expert_bytes == 4374528ull && pinned.esc_total == 935252630ull, "pinned_catalog_built",
              u64(pinned.expert_bytes) + " slot bytes, " + u64(pinned.esc_total) + " exception bytes");
        const std::string diff = coverage_difference(pinned_want, coverage_of_catalog(pinned));
        CHECK(diff.empty(), "pinned_coverage_is_the_catalogs", diff);
        CHECK(pinned_want.comparisons(kMain) == 20480 && pinned_want.comparisons(kMtp) == 512,
              "pinned_coverage_comparisons", u64(pinned_want.comparisons(kMain)));
        CHECK(enumerate_sweep_targets(pinned).size() == 10496, "pinned_sweep_targets",
              u64(enumerate_sweep_targets(pinned).size()));

        const bool ok = close_visits(walk_catalog(pinned), pinned_want, sum, err);
        CHECK(ok && sum.closed, "pinned_walk_closes", err);
        for (const auto &p : sum.paths) {
            CHECK(p.main_comparisons == 20480 && p.mtp_comparisons == 512 && p.repeated == 0 &&
                      p.packed_bytes == 45915045888ull && p.exception_bytes == 935252630ull,
                  "pinned_walk_summary", u64(p.main_comparisons) + " main, " + u64(p.packed_bytes) + " packed bytes");
        }
    }

    // ---- a store that is not the pinned one is told apart before any walk
    {
        const auto differs = [&](const char *name, const CoverageExpectation &got, const std::string &message) {
            const std::string diff = coverage_difference(pinned_want, got);
            CHECK(diff == message, name, diff);
        };
        differs("coverage_difference_layers", want, "main layers: 3, expected 40");
        CoverageExpectation got = pinned_want;
        got.groups.pop_back();
        differs("coverage_difference_groups", got, "expert groups: 1, expected 2");
        got = pinned_want;
        got.groups[1].group = kMain;
        differs("coverage_difference_group", got, "expert group 1: main, expected mtp");
        got = pinned_want;
        got.groups[1].layers = 2;
        differs("coverage_difference_mtp_layers", got, "mtp layers: 2, expected 1");
        got = pinned_want;
        got.experts = 255;
        differs("coverage_difference_experts", got, "experts: 255, expected 256");
        got = pinned_want;
        got.projections = 3;
        differs("coverage_difference_projections", got, "projections per slot: 3, expected 2");
        got = pinned_want;
        got.packed_bytes += 1;
        differs("coverage_difference_packed", got, "packed bytes: 45915045889, expected 45915045888");
        got = pinned_want;
        got.exception_bytes -= 1;
        differs("coverage_difference_exceptions", got, "exception bytes: 935252629, expected 935252630");
    }

    // ---- the smoke set
    SmokeSelection sel;
    {
        const bool ok = select_smoke_targets(pinned, sel, err);
        const SweepTarget want_targets[] = {
            {kMain, 0, 0},  {kMain, 0, 255},  {kMain, 2, 0}, {kMain, 2, 255}, {kMain, 26, 0}, {kMain, 26, 255},
            {kMain, 39, 0}, {kMain, 39, 255}, {kMtp, 0, 0},  {kMtp, 0, 255},  {kMain, 2, 19}, {kMain, 26, 209},
        };
        bool same = ok && sel.targets.size() == 12;
        for (size_t i = 0; i < 12 && same; ++i) same = sel.targets[i] == want_targets[i];
        CHECK(same, "smoke_targets", err.empty() ? u64(sel.targets.size()) + " targets, or not the planned ones" : err);
        const bool highest =
            ok && sel.highest_rate.size() == 2 && sel.highest_rate[0].projection == 0 && sel.highest_rate[0].rows == 1024 &&
            sel.highest_rate[0].k == 2048 && sel.highest_rate[0].target == slot(kMain, 2, 19) &&
            sel.highest_rate[0].exceptions == index_entry(pinned, kMain, 2, 19, 0).esc &&
            sel.highest_rate[1].projection == 1 && sel.highest_rate[1].rows == 2048 && sel.highest_rate[1].k == 512 &&
            sel.highest_rate[1].target == slot(kMain, 26, 209) &&
            sel.highest_rate[1].exceptions == index_entry(pinned, kMain, 26, 209, 1).esc;
        CHECK(highest, "smoke_highest_rate", "not main L2 E19 for projection 0 and main L26 E209 for projection 1");
        CHECK(ok && check_qwen4_smoke_selection(sel, err), "smoke_selection_is_the_planned_one", err);

        SmokeSelection fewer = sel;
        fewer.targets.pop_back();
        CHECK(!check_qwen4_smoke_selection(fewer, err) && err == "11 smoke slots, expected 12", "smoke_slot_count", err);
        fewer = sel;
        fewer.highest_rate.pop_back();
        CHECK(!check_qwen4_smoke_selection(fewer, err) &&
                  err == "1 projection shapes in the main group, the planning scan has 2",
              "smoke_shape_count", err);
    }
    {
        // Another slot has the highest rate: selected, and not the store the plan was written for.
        ExpertStoreCatalog other = pinned;
        index_entry(other, kMain, 5, 7, 0).esc = index_entry(other, kMain, 2, 19, 0).esc + 1;
        layout_exceptions(other);
        const bool ok = select_smoke_targets(other, sel, err);
        CHECK(ok && sel.targets.size() == 12 && sel.targets[10] == slot(kMain, 5, 7), "smoke_follows_the_rate", err);
        CHECK(ok && !check_qwen4_smoke_selection(sel, err) &&
                  err == "highest exception rate of projection 0 at main L5 E7, the planning scan has projection 0 at "
                         "main L2 E19",
              "smoke_other_store_refused", err);

        // Equal counts: the first slot in store order.
        other = pinned;
        index_entry(other, kMain, 30, 1, 1).esc = index_entry(other, kMain, 26, 209, 1).esc;
        CHECK(select_smoke_targets(other, sel, err) && sel.highest_rate[1].target == slot(kMain, 26, 209),
              "smoke_tie_keeps_the_first", target_name(sel.highest_rate[1].target));
        index_entry(other, kMain, 1, 250, 1).esc = index_entry(other, kMain, 26, 209, 1).esc;
        CHECK(select_smoke_targets(other, sel, err) && sel.highest_rate[1].target == slot(kMain, 1, 250),
              "smoke_tie_takes_the_earlier", target_name(sel.highest_rate[1].target));

        // The highest rate is looked for among main slots only.
        other = pinned;
        index_entry(other, kMtp, 0, 100, 0).esc = 900000;
        CHECK(select_smoke_targets(other, sel, err) && check_qwen4_smoke_selection(sel, err), "smoke_ignores_mtp_rate", err);

        // A slot chosen for two reasons is listed once.
        other = pinned;
        index_entry(other, kMain, 0, 0, 0).esc = index_entry(other, kMain, 2, 19, 0).esc + 1;
        CHECK(select_smoke_targets(other, sel, err) && sel.targets.size() == 11 &&
                  sel.highest_rate[0].target == slot(kMain, 0, 0),
              "smoke_slot_listed_once", u64(sel.targets.size()));

        other = pinned;
        other.index_entries.pop_back();
        CHECK(!select_smoke_targets(other, sel, err) &&
                  err == "the expert store's index does not hold one entry per projection",
              "smoke_index_short", err);
    }
    {
        const std::vector<std::pair<int32_t, int32_t>> shapes = {{8, 1024}, {16, 512}};
        ExpertStoreCatalog few = build_expert_catalog(30, 1, 4, shapes);
        CHECK(!select_smoke_targets(few, sel, err) && err == "the store has no main layer 39", "smoke_main_layer_missing", err);
        few = build_expert_catalog(40, 0, 4, shapes);
        CHECK(!select_smoke_targets(few, sel, err) && err == "the store has no mtp layer 0", "smoke_mtp_missing", err);

        // Both projections of one shape share one highest-rate slot, and a store of one expert
        // per layer has the first expert as its last.
        ExpertStoreCatalog square = build_expert_catalog(40, 1, 1, {{8, 512}, {8, 512}});
        index_entry(square, kMain, 3, 0, 1).esc = 5;
        layout_exceptions(square);
        CHECK(select_smoke_targets(square, sel, err) && sel.highest_rate.size() == 1 &&
                  sel.highest_rate[0].target == slot(kMain, 3, 0) && sel.highest_rate[0].projection == 1 &&
                  sel.highest_rate[0].exceptions == 5 && sel.targets.size() == 6,
              "smoke_one_shape", err.empty() ? u64(sel.targets.size()) + " targets" : err);

        // A shape is its rows and its k: equal rows alone do not join two projections.
        ExpertStoreCatalog wide = build_expert_catalog(40, 1, 2, {{8, 1024}, {8, 512}});
        index_entry(wide, kMain, 3, 1, 0).esc = 5;
        index_entry(wide, kMain, 7, 0, 1).esc = 4;
        layout_exceptions(wide);
        CHECK(select_smoke_targets(wide, sel, err) && sel.highest_rate.size() == 2 &&
                  sel.highest_rate[0].target == slot(kMain, 3, 1) && sel.highest_rate[1].target == slot(kMain, 7, 0),
              "smoke_shape_is_rows_and_k", err.empty() ? u64(sel.highest_rate.size()) + " shapes" : err);
    }

    // ---- input seeds
    {
        std::vector<uint64_t> seeds;
        for (const auto &t : enumerate_sweep_targets(pinned)) {
            for (uint32_t b = 0; b < 2; ++b) seeds.push_back(projection_input_seed(1, t, b));
        }
        for (uint32_t layer = 0; layer < 40; ++layer) {
            for (uint32_t n = 0; n < 2; ++n) seeds.push_back(sublayer_input_seed(1, layer, n));
        }
        std::sort(seeds.begin(), seeds.end());
        CHECK(seeds.size() == 21072 && std::adjacent_find(seeds.begin(), seeds.end()) == seeds.end(),
              "input_seeds_distinct", "two inputs of one run share a seed");
        CHECK(projection_input_seed(1, slot(kMain, 5, 9), 1) != projection_input_seed(2, slot(kMain, 5, 9), 1) &&
                  sublayer_input_seed(1, 5, 1) != sublayer_input_seed(2, 5, 1),
              "input_seeds_follow_the_run_seed", "SEED does not change an input");
        // A report names its SEED and nothing else about its inputs, so the rule must not drift.
        CHECK(projection_input_seed(1, slot(kMain, 0, 0), 0) == 0xfccd77c0d6f9a3daull &&
                  projection_input_seed(42, slot(kMtp, 0, 255), 1) == 0xc65a27ef611652d7ull &&
                  sublayer_input_seed(1, 0, 0) == 0xf2f68ff2fbdd6ee6ull &&
                  sublayer_input_seed(2, 39, 1) == 0xe9858a610ce6fdbcull,
              "input_seeds_pinned", "the seed rule changed");
    }
}

// The sublayer's fixtures (sublayer_fixtures.h) and the comparison of two runs
// (sublayer_compare.h), which the device tests rely on without being able to check them.
void test_sublayer_fixtures_and_compare() {
    using namespace stbl::models::qwen4_moe::metal;
    using fixtures::first_image_difference;
    ComputeError err;
    const auto starts_with = [](const std::string &s, const char *prefix) { return s.rfind(prefix, 0) == 0; };
    const auto contains = [](const std::string &s, const char *part) { return s.find(part) != std::string::npos; };
    const auto same_selection = [](const RouteSelection &a, const RouteSelection &b) {
        bool same = a.top_k == b.top_k && f32_bits(a.score_sum) == f32_bits(b.score_sum);
        for (uint32_t t = 0; t < kMaxRoutedExperts; ++t) {
            same = same && a.expert_ids[t] == b.expert_ids[t] && f32_bits(a.weights[t]) == f32_bits(b.weights[t]) &&
                   f32_bits(a.scores[t]) == f32_bits(b.scores[t]);
        }
        return same;
    };

    // The reference's routes are computed apart from select_routes. On rows of a few distinct
    // logits, where most routes tie, and on rows of logits of their own, the two agree on every
    // score, route, weight and sum.
    {
        uint64_t state = fixtures::mix64(0x3434ull);
        uint32_t rows = 0, tied = 0, differing = 0;
        for (const uint32_t experts : {32u, 256u, 512u, 1024u}) {
            for (const uint32_t top_k : {1u, 3u, 7u, 8u}) {
                for (uint32_t rep = 0; rep < 120u; ++rep) {
                    RoutedShape rs;
                    rs.num_experts = experts;
                    rs.top_k = top_k;
                    std::vector<uint16_t> logits(experts);
                    const uint32_t levels = 2u + rep % 37u;
                    const float step = 0.03125f * static_cast<float>(1u + rep % 9u);
                    for (auto &l : logits) {
                        state = fixtures::mix64(state);
                        l = rep % 6u == 5u ? fixtures::bf16_with_exponent(state, 120u + static_cast<uint32_t>((state >> 8) % 10u))
                                           : f32_to_bf16_rne(4.0f - step * static_cast<float>((state >> 20) % levels));
                    }
                    RouteSelection prod, ref;
                    std::vector<float> prod_scores(experts, -1.0f), ref_scores(experts, -2.0f);
                    const bool ok = select_routes(logits.data(), rs, prod, prod_scores.data(), err) &&
                                    fixtures::routes_ref(logits.data(), rs, ref, ref_scores.data());
                    ++rows;
                    if (!ok || !same_selection(prod, ref) ||
                        memcmp(prod_scores.data(), ref_scores.data(), experts * sizeof(float)) != 0) {
                        if (differing++ == 0) {
                            fail("routes_ref_vs_select_routes",
                                 std::to_string(experts) + " experts, top " + std::to_string(top_k) + ", row " +
                                     std::to_string(rep) + ": select_routes gives " + ids_text(prod.expert_ids, top_k) +
                                     ", the reference " + ids_text(ref.expert_ids, top_k));
                        }
                        continue;
                    }
                    bool row_tied = false;
                    for (uint32_t t = 1; t < top_k; ++t) row_tied = row_tied || f32_bits(ref.scores[t]) == f32_bits(ref.scores[t - 1]);
                    tied += row_tied ? 1u : 0u;
                }
            }
        }
        CHECK(differing == 0, "routes_ref_vs_select_routes", std::to_string(differing) + " of " + std::to_string(rows) + " rows differ");
        CHECK(tied > rows / 2u && tied < rows, "routes_ref_rows", std::to_string(tied) + " of " + std::to_string(rows) +
                                                                      " rows have tied routes: the rows must cover both kinds");

        // What select_routes refuses, the reference refuses.
        struct Refused {
            const char *name;
            uint32_t experts, top_k;
            uint16_t logit0;
        };
        for (const Refused &c : {Refused{"inf", 256, 8, 0x7f80u}, Refused{"nan", 256, 8, 0xffc1u}, Refused{"not_32s", 48, 8, 0},
                                 Refused{"no_experts", 0, 8, 0}, Refused{"too_many", 1056, 8, 0}, Refused{"top_0", 256, 0, 0},
                                 Refused{"top_9", 256, 9, 0}}) {
            RoutedShape rs;
            rs.num_experts = c.experts;
            rs.top_k = c.top_k;
            std::vector<uint16_t> logits(2048, 0x3f80u);
            logits[0] = c.logit0;
            std::vector<float> scores(2048);
            RouteSelection prod, ref;
            prod.top_k = ref.top_k = 99;
            CHECK(!select_routes(logits.data(), rs, prod, scores.data(), err) &&
                      !fixtures::routes_ref(logits.data(), rs, ref, scores.data()) && ref.top_k == 0,
                  "routes_ref_refusals", c.name);
        }
        RouteSelection ref;
        std::vector<float> scores(256);
        CHECK(!fixtures::routes_ref(nullptr, kQwen4RoutedShape, ref, scores.data()), "routes_ref_refusals", "null logits");
    }

    // The scenarios route what their boosts say, for every seed and width: the experts a
    // scenario ranks share their noise, so no seed can turn two of them round.
    const std::vector<uint32_t> loaded = {0, 3, 17, 31, 42, 64, 77, 99, 128, 129, 150, 200, 201, 230, 254, 255};
    const uint32_t unloaded = 5;
    {
        const uint64_t seeds[] = {777ull, 9201ull, 1ull, 2ull, 3ull, 4ull, 5ull, 6ull, 7ull, 8ull, 9ull, 10ull, 4101ull, 8101ull};
        uint32_t checked = 0;
        for (const int32_t hidden : {512, 2048}) {
            for (const uint64_t seed : seeds) {
                if (hidden == 2048 && seed > 3ull && seed != 8101ull) continue;
                const auto scenarios = fixtures::sublayer_scenarios(loaded, unloaded, seed);
                CHECK(scenarios.size() == 6 && std::string(scenarios.back().name) == "missing_slot", "scenario_list",
                      "six scenarios, the one with a missing slot last");
                const auto x = fixtures::make_sublayer_input(hidden, seed + 2ull);
                for (const auto &sc : scenarios) {
                    const std::string name = sc.name;
                    const std::string tag = "scenario_order_" + name;
                    const std::string at = "seed " + std::to_string(seed) + ", hidden " + std::to_string(hidden);
                    const auto router = fixtures::make_router(hidden, 256, sc.rows, fixtures::kUnloadedBoost, seed + 4ull);
                    std::vector<float> logits_f32(256), scores(256), prod_scores(256);
                    std::vector<uint16_t> logits(256);
                    gemv_bf16_ref(router.data(), 256, hidden, x.data(), logits_f32.data(), logits.data());
                    RouteSelection sel, prod;
                    const bool ok = fixtures::routes_ref(logits.data(), kQwen4RoutedShape, sel, scores.data()) &&
                                    select_routes(logits.data(), kQwen4RoutedShape, prod, prod_scores.data(), err);
                    CHECK(ok && same_selection(sel, prod), tag.c_str(), at + ": the reference and select_routes differ");
                    if (!ok) continue;
                    ++checked;
                    const uint32_t *ids = sel.expert_ids;
                    const auto logit = [&](uint32_t expert) { return bf16_to_f32(logits[expert]); };
                    const auto score_bits = [&](uint32_t rank) { return f32_bits(sel.scores[rank]); };
                    const auto ranks_hold = [&](uint32_t first, std::vector<uint32_t> members) {
                        std::vector<uint32_t> got(ids + first, ids + first + members.size());
                        std::sort(got.begin(), got.end());
                        std::sort(members.begin(), members.end());
                        return got == members;
                    };
                    bool as_built = true;
                    if (name == "skewed" || name == "missing_slot") {
                        // Sixteen logits in the order of the rows, strictly: the routes are the
                        // first eight rows in that order, after the unloaded expert if it is there.
                        for (uint32_t i = 0; i + 1 < 16; ++i) as_built = as_built && logit(sc.rows[i].expert_id) > logit(sc.rows[i + 1].expert_id);
                        const uint32_t shift = name == "missing_slot" ? 1u : 0u;
                        if (shift) as_built = as_built && ids[0] == unloaded && logit(unloaded) > logit(sc.rows[0].expert_id);
                        for (uint32_t t = shift; t < 8; ++t) as_built = as_built && ids[t] == loaded[((t - shift) * 5u) % 16u];
                        for (uint32_t t = 1; t < 8; ++t) as_built = as_built && sel.scores[t] < sel.scores[t - 1];
                    } else if (name == "tie_at_cut") {
                        for (uint32_t t = 0; t < 7; ++t) as_built = as_built && ids[t] == loaded[15u - t];
                        for (uint32_t t = 1; t < 8; ++t) as_built = as_built && sel.scores[t] < sel.scores[t - 1];
                        as_built = as_built && ids[7] == loaded[2] && logits[loaded[2]] == logits[loaded[6]] &&
                                   f32_bits(scores[loaded[6]]) == score_bits(7);
                    } else if (name == "tie_inside") {
                        as_built = ids[0] == loaded[0] && ranks_hold(1, {loaded[9], loaded[1]}) && ids[3] == loaded[15] &&
                                   ranks_hold(4, {loaded[14], loaded[4], loaded[11]}) && ids[7] == loaded[7] &&
                                   score_bits(1) == score_bits(2) && score_bits(4) == score_bits(5) && score_bits(5) == score_bits(6) &&
                                   sel.scores[0] > sel.scores[1] && sel.scores[2] > sel.scores[3] && sel.scores[3] > sel.scores[4] &&
                                   sel.scores[6] > sel.scores[7];
                    } else if (name == "all_tied") {
                        as_built = ranks_hold(0, std::vector<uint32_t>(loaded.begin(), loaded.begin() + 8));
                        for (uint32_t i = 1; i < 16; ++i) as_built = as_built && logits[loaded[i]] == logits[loaded[0]];
                        for (uint32_t t = 1; t < 8; ++t) as_built = as_built && score_bits(t) == score_bits(0);
                    } else {
                        // "flat": the noise alone orders the sixteen, and nothing else is near them.
                        as_built = name == "flat";
                        for (uint32_t t = 0; t < 8; ++t) as_built = as_built && std::find(loaded.begin(), loaded.end(), ids[t]) != loaded.end();
                    }
                    CHECK(as_built, tag.c_str(), at + ": routes " + ids_text(ids, 8));

                    if (name == "skewed" && seed == 777ull) {
                        // The weights against a softmax in FP64 over the same logits.
                        double total = 0.0, routed = 0.0;
                        for (uint32_t e = 0; e < 256; ++e) total += std::exp(static_cast<double>(logit(e)) - static_cast<double>(logit(ids[0])));
                        for (uint32_t t = 0; t < 8; ++t) routed += std::exp(static_cast<double>(logit(ids[t])) - static_cast<double>(logit(ids[0])));
                        bool close = std::fabs(static_cast<double>(sel.score_sum) - routed / total) < 1e-6;
                        for (uint32_t t = 0; t < 8; ++t) {
                            const double want = std::exp(static_cast<double>(logit(ids[t])) - static_cast<double>(logit(ids[0])));
                            close = close && std::fabs(static_cast<double>(sel.scores[t]) - want / total) < 1e-6 * want / total &&
                                    std::fabs(static_cast<double>(sel.weights[t]) - want / routed) < 1e-6 * want / routed;
                        }
                        CHECK(close, "scenario_skewed_fp64", "scores or weights are not the softmax of the logits");
                    }
                }
            }
        }
        CHECK(checked == (14u + 4u) * 6u, "scenario_order_count", std::to_string(checked) + " scenarios were checked");
    }

    // A small sublayer for what follows.
    MoeSublayerShape shape;
    shape.routed.hidden = 512;
    shape.routed.inter = 512;
    shape.shared_inter = 512;
    const int32_t hidden = shape.routed.hidden;
    const size_t h = 512;
    const auto scenarios = fixtures::sublayer_scenarios(loaded, unloaded, 3401ull);
    const auto experts = fixtures::make_routed_experts(hidden, shape.routed.inter, loaded, 3402ull, 0.03);
    const auto x = fixtures::make_sublayer_input(hidden, 3403ull);
    const auto router = fixtures::make_router(hidden, 256, scenarios[2].rows, fixtures::kUnloadedBoost, 3404ull);
    const fixtures::SharedExpertWeights shared = fixtures::make_shared_expert(hidden, shape.shared_inter, scenarios[2].gate_boost, 3405ull);
    MoeSublayerShape shape7 = shape;
    shape7.routed.top_k = 7;
    fixtures::SublayerReference ref, ref7;
    const bool refs = fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, ref) &&
                      fixtures::moe_sublayer_ref(shape7, router, shared, experts, x.data(), nullptr, ref7);
    CHECK(refs, "fixture_refs", "reference failed");
    if (!refs) return;

    // The whole reference routes as select_routes does on the reference's logits.
    {
        RouteSelection prod, prod7;
        std::vector<float> prod_scores(256);
        CHECK(select_routes(ref.logits_bf16.data(), shape.routed, prod, prod_scores.data(), err) && same_selection(ref.routes, prod) &&
                  prod_scores == ref.scores && select_routes(ref7.logits_bf16.data(), shape7.routed, prod7, nullptr, err) &&
                  same_selection(ref7.routes, prod7) && ref7.routes.top_k == 7,
              "sublayer_ref_routes", "the reference's routes are not select_routes' on its logits");
    }

    // Replayed routes of another count than the shape's are refused in both directions, before
    // anything is computed, as set_routes refuses them.
    {
        const auto refused = [&](const char *name, const MoeSublayerShape &s, const RouteSelection &replay) {
            fixtures::SublayerReference out = ref;
            const bool ok = fixtures::moe_sublayer_ref(s, router, shared, experts, x.data(), &replay, out);
            CHECK(!ok && out.logits_bf16.empty() && out.out_bf16.empty() && out.routes.top_k == 0, name,
                  ok ? "a replay of another count was accepted" : "a refused replay left values behind");
        };
        refused("replay_eight_into_seven", shape7, ref.routes);
        refused("replay_seven_into_eight", shape, ref7.routes);
        RouteSelection none = ref.routes;
        none.top_k = 0;
        refused("replay_without_count", shape, none);
        MoeSublayerRequest req;
        req.shape = shape7;
        CHECK(!set_routes(req, ref.routes, err) && err.field == "top_k", "replay_as_set_routes", err.format());

        RouteSelection seven = ref7.routes;
        std::swap(seven.expert_ids[0], seven.expert_ids[6]);
        fixtures::SublayerReference out;
        CHECK(fixtures::moe_sublayer_ref(shape7, router, shared, experts, x.data(), &seven, out) && same_selection(out.routes, seven) &&
                  out.logits_bf16 == ref7.logits_bf16 && out.routed.terms_bf16.size() == 7 && out.out_bf16 != ref7.out_bf16,
              "replay_seven_into_seven", "a replay of the shape's own count must be used as given");
    }

    // The hand case whose output depends on the product being rounded before the add.
    {
        const fixtures::CombineHandCase *c = nullptr;
        const auto cases = fixtures::combine_hand_cases();
        for (const auto &cand : cases) {
            if (std::string(cand.label) == "product_rounded_before_add") c = &cand;
        }
        CHECK(c != nullptr, "hand_product_rounding", "the case is missing");
        if (c) {
            const float sig = bf16_to_f32(f32_to_bf16_rne(static_cast<float>(sigmoid_fp64(c->gate))));
            const float product = sig * bf16_to_f32(c->shared);
            const float delayed = bf16_to_f32(c->routed) + product;
            CHECK(c->gate == 0x3f80u && c->shared == 0x3f83u && c->routed == 0xbf3fu && f32_to_bf16_rne(sig) == c->want_sig_bf16 &&
                      c->want_sig_bf16 == 0x3f3bu && f32_to_bf16_rne(product) == c->want_gated && c->want_gated == 0x3f3fu &&
                      c->want_out == 0x0000u && f32_bits(bf16_to_f32(c->routed) + bf16_to_f32(c->want_gated)) == 0u &&
                      f32_to_bf16_rne(delayed) != c->want_out && delayed > 0.001f,
                  "hand_product_rounding", "the rounded product must cancel the routed value, the unrounded one must not");
        }
    }

    // Two runs made on the host: one with every trace, one without.
    const uint32_t trace_all = kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated;
    const auto blank = [&](const MoeSublayerShape &s, uint32_t trace) {
        fixtures::SublayerImage img;
        img.shape = s;
        CHECK(moe_sublayer_layout(s, trace, img.layout, err), "compare_layout", err.format());
        img.scratch.assign(img.layout.total_bytes, 0xEE);
        img.out.assign(static_cast<size_t>(s.routed.hidden), 0xEEEEu);
        return img;
    };
    const fixtures::SublayerImage run = fixtures::reference_image(blank(shape, trace_all), ref);
    fixtures::SublayerImage plain = blank(shape, kMoeTraceNone);
    for (const fixtures::Region &rg : fixtures::sublayer_regions(plain.layout, plain.shape)) {
        for (const fixtures::Region &from : fixtures::sublayer_regions(run.layout, run.shape)) {
            if (from.name == rg.name) memcpy(plain.scratch.data() + rg.offset, run.scratch.data() + from.offset, rg.stride * rg.vectors);
        }
    }
    plain.out = run.out;
    const RoutedScratchLayout &r = run.layout.routed_layout;
    std::string where;
    const auto differs = [&](const fixtures::SublayerImage &want, const fixtures::SublayerImage &got,
                             const std::vector<std::string> &skip, const std::vector<std::string> &only) {
        where = "no difference";
        return first_image_difference(want, got, skip, only, where);
    };
    CHECK(!differs(run, run, {}, {}) && !differs(plain, plain, {}, {}) && !differs(run, plain, {}, fixtures::kBf16Stages) &&
              !differs(plain, run, {}, fixtures::kBf16Stages),
          "compare_same", where);

    // Names. A name no region has is refused in `only`, where it would select nothing, and in
    // `skip`. A region `only` names must be in both layouts.
    CHECK(differs(run, run, {}, {"gated_b16"}) && contains(where, "\"gated_b16\" is not a region"), "compare_unknown_only", where);
    CHECK(differs(run, run, {"outt"}, {}) && contains(where, "\"outt\" is not a region"), "compare_unknown_skip", where);
    CHECK(differs(run, plain, {}, {"logits_bf16", "gated_bf16"}) && contains(where, "gated_bf16") && contains(where, "of the actual run"),
          "compare_only_missing_actual", where);
    CHECK(differs(plain, run, {}, {"gated_bf16"}) && contains(where, "gated_bf16") && contains(where, "of the expected run"),
          "compare_only_missing_expected", where);
    CHECK(differs(plain, plain, {}, {"sig_f32"}) && contains(where, "of the expected or the actual run"), "compare_only_missing_both",
          where);
    CHECK(differs(run, plain, {}, {}) && contains(where, "different layouts") && contains(where, "logits_f32") &&
              contains(where, "expected run only"),
          "compare_traced_against_plain", where);
    CHECK(differs(plain, run, {}, {}) && contains(where, "different layouts") && contains(where, "actual run only"),
          "compare_plain_against_traced", where);
    {
        // `only` compares what it names and nothing else.
        fixtures::SublayerImage bad = plain;
        bad.scratch[bad.layout.shared_mid_bf16 + 7 * 2] ^= 0x04u;
        CHECK(!differs(run, bad, {}, {"logits_bf16", "out"}) && differs(run, bad, {}, fixtures::kBf16Stages) &&
                  starts_with(where, "shared_mid_bf16 element 7:"),
              "compare_only_selects", where);
        CHECK(!differs(run, bad, {"shared_mid_bf16"}, fixtures::kBf16Stages), "compare_skip_and_only", where);
        bad = plain;
        bad.out[h - 1] ^= 0x0100u;
        CHECK(differs(run, bad, {}, {"out"}) && starts_with(where, "out element 511:") && !differs(run, bad, {"out"}, fixtures::kBf16Stages),
              "compare_only_out", where);
    }

    // Images that are not whole. Each is refused before a value is read: the sanitizer build
    // would report a read past a short output or a short scratch.
    {
        fixtures::SublayerImage bad = run;
        bad.out.pop_back();
        CHECK(differs(run, bad, {}, {}) && contains(where, "the actual run has an output of 511 words"), "compare_short_output", where);
        CHECK(differs(bad, run, {}, {"out"}) && contains(where, "the expected run has an output of 511 words"), "compare_short_expected_output",
              where);
        bad = run;
        bad.out.push_back(0);
        CHECK(differs(run, bad, {}, {"logits_bf16"}) && contains(where, "513 words"), "compare_long_output", where);
        bad = run;
        bad.scratch.resize(bad.scratch.size() - 16);
        CHECK(differs(run, bad, {}, {}) && contains(where, "the actual run holds"), "compare_short_scratch", where);
        bad.layout.total_bytes -= 16;
        CHECK(differs(run, bad, {}, {"logits_bf16"}) && contains(where, "runs past"), "compare_region_past_end", where);

        // A region moved back into its neighbour: the sizes still add up to the scratch, and
        // with the same layout on both sides every value agrees.
        fixtures::SublayerImage moved = run;
        moved.layout.shared_mid_bf16 -= 16;
        CHECK(differs(moved, moved, {}, {}) && contains(where, "region shared_mid_bf16 of the expected run") &&
                  contains(where, "inside region shared_gate_up_bf16"),
              "compare_overlapping_regions", where);
        CHECK(differs(run, moved, {}, {"logits_bf16"}) && contains(where, "of the actual run"), "compare_overlap_actual", where);
        moved = run;
        moved.layout.shared_down_bf16 += 16;
        CHECK(differs(moved, moved, {}, {}) && contains(where, "are in no region, before shared_down_bf16"), "compare_gap", where);
        // A shape that is not the layout's.
        moved = run;
        moved.shape.routed.top_k = 7;
        CHECK(differs(moved, moved, {}, {}) && contains(where, "of the expected run"), "compare_shape_not_layout", where);
    }

    // Images of two shapes, each whole. Without `only` they are refused. With it, a region that
    // holds other vectors in the two is refused as that, not as missing.
    {
        MoeSublayerShape wide = shape;
        wide.shared_inter = 1024;
        const fixtures::SublayerImage other = blank(wide, trace_all);
        CHECK(differs(run, other, {}, {}) && where == "runs have different shapes", "compare_shapes", where);
        CHECK(differs(run, other, {}, {"shared_mid_bf16"}) &&
                  contains(where, "region shared_mid_bf16 is 1 vectors of 1024 bytes in 2-byte values in the expected run and 1 vectors of 2048"),
              "compare_stride", where);
        CHECK(differs(run, other, {}, {"logits_bf16"}) && starts_with(where, "logits_bf16 element 0:"), "compare_shapes_by_name", where);
        const fixtures::SublayerImage seven = blank(shape7, trace_all);
        CHECK(differs(run, seven, {}, {"routed_mid_bf16"}) && contains(where, "8 vectors") && contains(where, "7 vectors"),
              "compare_vector_count", where);
    }

    // The order of the report is the regions', not the dispatches': a stage's FP32 trace of the
    // last rank comes before its BF16 words of the first, and the routed stages before the
    // shared expert's.
    {
        fixtures::SublayerImage bad = run;
        bad.scratch[run.layout.routed + r.gate_up_bf16 + 5 * 2] ^= 0x01u;
        bad.scratch[run.layout.routed + r.gate_up_f32 + 7 * r.gate_up_f32_stride + 3 * 4] ^= 0x01u;
        CHECK(differs(run, bad, {}, {}) && starts_with(where, "routed_gate_up_f32 rank 7 element 3:"), "compare_order_ranks", where);
        CHECK(differs(run, bad, {"routed_gate_up_f32"}, {}) && starts_with(where, "routed_gate_up_bf16 rank 0 element 5:"),
              "compare_order_ranks_skipped", where);
        bad = run;
        bad.scratch[run.layout.shared_gate_up_bf16] ^= 0x01u;
        bad.scratch[run.layout.routed_sum_bf16 + 9 * 2] ^= 0x01u;
        CHECK(differs(run, bad, {}, {}) && starts_with(where, "routed_sum_bf16 element 9:"), "compare_order_stages", where);
    }

    // ---- Phase 2.6.1: the exp stages and the sigmoid anchor ----

    // Gates at a rounding boundary of the sigmoid that do not come out of moe_combine_ref: the
    // table says where the boundary is, FP64 says the exact sigmoid is there, and the host's own
    // then has a value on the other side within the exp bound.
    {
        const auto fixed = fixtures::fixed_boundary_gates();
        CHECK(fixed.size() == 4, "fixed_boundary_gates", "four gates");
        for (const fixtures::FixedBoundaryGate &f : fixed) {
            char gate_text[32];
            snprintf(gate_text, sizeof gate_text, "gate 0x%04x", f.gate);
            const double step = std::ldexp(1.0, static_cast<int>((f.boundary_bits >> 23) & 0xffu) - 127 - 23);
            const double exact = sigmoid_fp64(f.gate);
            const double off = (exact - static_cast<double>(f32_from_bits(f.boundary_bits))) / step;
            CHECK(bf16_is_finite(f.gate) && (f.boundary_bits & 0xffffu) == 0x8000u && std::fabs(off) < 1.25, "fixed_boundary_fp64",
                  std::string(gate_text) + ": the exact sigmoid is " + std::to_string(off) + " FP32 steps from the boundary");
            const fixtures::BoundaryGate near = fixtures::boundary_gate_at(f.gate, kExpMaxUlp);
            const uint16_t below = static_cast<uint16_t>(f.boundary_bits >> 16), above = static_cast<uint16_t>(below + 1u);
            const uint16_t sig_word = f32_to_bf16_rne(near.sig), across_word = f32_to_bf16_rne(near.across);
            CHECK(near.found && near.gate == f.gate && ulp_diff_f32(near.across, near.sig) <= kExpMaxUlp &&
                      ((sig_word == below && across_word == above) || (sig_word == above && across_word == below)) &&
                      std::fabs(static_cast<double>(near.sig) - exact) < static_cast<double>(kExpMaxUlp) * step,
                  "fixed_boundary_host", std::string(gate_text) + ": the host's sigmoid has no value across the boundary within the bound");
            if (!near.found) continue;
            // The anchor at that value moves the gated value to the other word. With a shared
            // value of 1.0 and a routed one of +0.0, both outputs are the rounded sigmoid.
            const uint16_t one = 0x3f80u, zero = 0x0000u;
            uint16_t out_host = 0xffffu, gated_host = 0xffffu, out_across = 0xffffu, gated_across = 0xffffu;
            moe_combine_ref(f.gate, &one, &zero, 1, &out_host, &gated_host, nullptr);
            moe_combine_ref(f.gate, &one, &zero, 1, &out_across, &gated_across, nullptr, &near.across);
            CHECK(gated_host == sig_word && out_host == sig_word && gated_across == across_word && out_across == across_word,
                  "fixed_boundary_anchor", std::string(gate_text) + ": the anchor does not carry the other word through the combine");
        }
        // The gate the search finds is at a boundary by the same measure, and no later than the
        // first fixed gate that the host puts within the bound.
        const fixtures::BoundaryGate found = fixtures::find_boundary_gate(kExpMaxUlp);
        CHECK(found.found, "found_boundary_fp64", "no gate found");
        if (found.found) {
            const uint32_t bits = f32_bits(found.sig);
            const double step = std::ldexp(1.0, static_cast<int>((bits >> 23) & 0xffu) - 127 - 23);
            double nearest = 1e30;
            for (const uint32_t word : {(bits >> 16) - 1u, bits >> 16, (bits >> 16) + 1u}) {
                const double boundary = static_cast<double>(f32_from_bits((word << 16) | 0x8000u));
                nearest = std::min(nearest, std::fabs(sigmoid_fp64(found.gate) - boundary) / step);
            }
            const fixtures::BoundaryGate again = fixtures::boundary_gate_at(found.gate, kExpMaxUlp);
            CHECK(nearest < static_cast<double>(kExpMaxUlp) + 1.5 && found.gate <= 0x3c00u && again.found &&
                      f32_bits(again.sig) == bits && f32_bits(again.across) == f32_bits(found.across),
                  "found_boundary_fp64", "the gate found is " + std::to_string(nearest) + " FP32 steps from a boundary in FP64");
        }
        CHECK(!fixtures::boundary_gate_at(0x7f80u, kExpMaxUlp).found && !fixtures::boundary_gate_at(0x3c00u, 0).found,
              "boundary_gate_at_none", "a nonfinite gate or no step to take");
    }

    // The gates whose sigmoid a device may flush: exactly the three the fixture names have a
    // subnormal sigmoid on the host. Anchored at the zero a flush leaves, the combine gives signed
    // zeros and the routed value; the host's own subnormal rounds to a nonzero BF16 word.
    const uint16_t flush_gate = 0xc2b0u;
    {
        const std::vector<uint16_t> flush = fixtures::flush_sensitive_gates();
        CHECK(flush == std::vector<uint16_t>({0xc2afu, 0xc2b0u, 0xc2b1u}) && bf16_to_f32(flush[0]) == -87.5f &&
                  bf16_to_f32(flush[1]) == -88.0f && bf16_to_f32(flush[2]) == -88.5f,
              "flush_gates", "the gates are -87.5, -88 and -88.5");
        const uint16_t one = 0x3f80u, big = 0x7e80u, big_negative = 0xfe80u, routed = 0x4040u;
        std::vector<uint16_t> subnormal;
        for (uint32_t b = 0; b < 65536u; ++b) {
            if (!bf16_is_finite(static_cast<uint16_t>(b))) continue;
            float sig = -1.0f;
            moe_combine_ref(static_cast<uint16_t>(b), &one, nullptr, 1, nullptr, nullptr, &sig);
            if ((f32_bits(sig) & 0x7f800000u) == 0u && f32_bits(sig) != 0u) subnormal.push_back(static_cast<uint16_t>(b));
        }
        CHECK(subnormal == flush, "flush_gates_are_all", std::to_string(subnormal.size()) + " gates have a subnormal sigmoid on the host");
        for (const uint16_t gate : flush) {
            char gate_text[32];
            snprintf(gate_text, sizeof gate_text, "gate 0x%04x", gate);
            float sig = -1.0f;
            const float flushed = 0.0f;
            uint16_t out_host = 0xffffu, gated_host = 0xffffu, out_dev = 0xffffu, gated_dev = 0xffffu, gated_dev_negative = 0xffffu;
            moe_combine_ref(gate, &big, &routed, 1, &out_host, &gated_host, &sig);
            moe_combine_ref(gate, &big, &routed, 1, &out_dev, &gated_dev, nullptr, &flushed);
            moe_combine_ref(gate, &big_negative, nullptr, 1, nullptr, &gated_dev_negative, nullptr, &flushed);
            const double exact = sigmoid_fp64(gate);
            CHECK(exact > 0.0 && exact < std::ldexp(1.0, -126) && std::fabs(static_cast<double>(sig) - exact) < std::ldexp(1.0, -148),
                  "flush_gate_fp64", std::string(gate_text) + ": the sigmoid is not an FP32 subnormal in FP64");
            CHECK(ulp_diff_f32_flushed(flushed, sig) == 0u && ulp_diff_f32(flushed, sig) != 0u && f32_to_bf16_rne(sig) != 0x0000u &&
                      (f32_to_bf16_rne(sig) & 0x7f80u) == 0u,
                  "flush_gate_distance", std::string(gate_text) + ": a flushed sigmoid is no distance, and the host's rounds to a nonzero word");
            CHECK(gated_dev == 0x0000u && gated_dev_negative == 0x8000u && out_dev == routed && gated_host != 0x0000u &&
                      bf16_to_f32(gated_host) > 0.25f && out_host != out_dev,
                  "flush_gate_combine", std::string(gate_text) + ": the flush must reach the gated value and the output");
            CHECK(!fixtures::boundary_gate_at(gate, kExpMaxUlp).found, "flush_gate_no_boundary",
                  std::string(gate_text) + " was taken for a rounding boundary");
        }
        float before = -1.0f, after = -1.0f;
        moe_combine_ref(0xc2aeu, &one, nullptr, 1, nullptr, nullptr, &before);
        moe_combine_ref(0xc2b2u, &one, nullptr, 1, nullptr, nullptr, &after);
        CHECK((f32_bits(before) & 0x7f800000u) != 0u && before < 2e-38f && f32_bits(after) == 0u, "flush_gate_neighbours",
              "-87 must give a normal sigmoid and -89 exactly zero");
    }

    // A sublayer at a flush-sensitive gate: the host's own reference, the one anchored at the
    // zero a device leaves, and that device's run.
    fixtures::SharedExpertWeights flush_shared = shared;
    flush_shared.gate_row = fixtures::exact_gate_row(hidden, flush_gate);
    const float flushed = 0.0f;
    fixtures::SublayerReference flush_host, flush_anchored;
    const bool flush_refs = fixtures::moe_sublayer_ref(shape, router, flush_shared, experts, x.data(), nullptr, flush_host) &&
                            fixtures::moe_sublayer_ref(shape, router, flush_shared, experts, x.data(), nullptr, flush_anchored, &flushed);
    CHECK(flush_refs && flush_host.gate_bf16 == flush_gate && flush_anchored.gate_bf16 == flush_gate, "flush_refs", "reference failed");
    if (!flush_refs) return;
    const auto device_run = [&](const fixtures::SublayerReference &from, float traced_sig) {
        fixtures::SublayerImage img = fixtures::reference_image(blank(shape, trace_all), from);
        memcpy(img.scratch.data() + img.layout.sig_f32, &traced_sig, 4);
        img.sig_anchored = false;  // a run, not a reference
        return img;
    };
    const auto put_word = [](fixtures::SublayerImage &img, uint64_t offset, uint32_t bits) { memcpy(img.scratch.data() + offset, &bits, 4); };
    const fixtures::SublayerImage flush_device = device_run(flush_anchored, flushed);
    const fixtures::SublayerImage flush_want = fixtures::reference_image(flush_device, flush_anchored);
    const uint64_t sig_at = run.layout.sig_f32;
    const uint64_t silu_at = run.layout.routed + r.silu_f32 + 3 * r.inter_f32_stride + 5 * 4;
    const uint64_t shared_silu_at = run.layout.shared_silu_f32 + 100 * 4;

    // The anchor is recorded, and a comparison that would take the anchored values without the
    // sigmoid is refused: a device that carries a wrong sigmoid through its combine matches them.
    {
        CHECK(flush_anchored.sig_anchored && !flush_host.sig_anchored && !ref.sig_anchored && flush_want.sig_anchored &&
                  !fixtures::reference_image(flush_device, flush_host).sig_anchored && !run.sig_anchored,
              "anchor_recorded", "the reference and its image must say that they are anchored");
        fixtures::ExpStageDistance dist;
        CHECK(!first_image_difference(flush_want, flush_device, {}, {}, where = "", &dist) && dist.sig_ulp == 0u && dist.sig_rounds_apart &&
                  dist.silu_max_ulp == 0u,
              "anchor_flush_compared", "a flushed sigmoid against its anchored reference: " + where);
        // Against the host's own sigmoid the same run differs at the gated vector: the anchored
        // comparison does not hide that the two round apart (sig_rounds_apart above).
        CHECK(first_image_difference(fixtures::reference_image(flush_device, flush_host), flush_device, {}, {}, where = "", &dist) &&
                  starts_with(where, "gated_bf16") && dist.sig_rounds_apart,
              "anchor_flush_unanchored", where);

        const std::vector<std::string> after_sig = {"gated_bf16", "out"};
        for (const bool by_distance : {true, false}) {
            fixtures::ExpStageDistance d;
            fixtures::ExpStageDistance *exp = by_distance ? &d : nullptr;
            const auto refused = [&](const std::vector<std::string> &skip, const std::vector<std::string> &only) {
                where = "no difference";
                return first_image_difference(flush_want, flush_device, skip, only, where, exp) && contains(where, "anchored") &&
                       contains(where, "sig_f32");
            };
            CHECK(refused({"sig_f32"}, {}) && refused({}, after_sig) && refused({}, {"gated_bf16"}) && refused({}, {"out"}) &&
                      refused({"sig_f32"}, {"sig_f32", "out"}),
                  "anchor_needs_sig", by_distance ? "by distance: " + where : "bit for bit: " + where);
        }
        // What does not follow the anchor can be compared without the sigmoid, and so can
        // everything when the sigmoid is among it.
        fixtures::ExpStageDistance d;
        CHECK(!first_image_difference(flush_want, flush_device, {}, {"logits_bf16", "shared_down_bf16", "routed_sum_bf16"}, where = "", &d) &&
                  !first_image_difference(flush_want, flush_device, {"sig_f32", "gated_bf16", "out"}, {}, where = "", &d) &&
                  !first_image_difference(flush_want, flush_device, {}, {"sig_f32", "gated_bf16", "out"}, where = "", &d),
              "anchor_other_regions", where);
        // An unanchored reference is the host's alone and may be compared region by region.
        CHECK(!first_image_difference(run, run, {"sig_f32"}, {}, where = "") && !first_image_difference(run, run, {}, after_sig, where = ""),
              "anchor_not_needed_unanchored", where);

        // A device with a wrong sigmoid, 0.25, that its combine follows: its gated vector and
        // output are the anchored reference's, and the sigmoid is the difference.
        const float wrong = 0.25f;
        fixtures::SublayerReference wrong_ref;
        CHECK(fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, wrong_ref, &wrong), "anchor_wrong_sigmoid",
              "reference failed");
        const fixtures::SublayerImage wrong_device = device_run(wrong_ref, wrong);
        const fixtures::SublayerImage wrong_want = fixtures::reference_image(wrong_device, wrong_ref);
        CHECK(wrong_ref.gated_bf16 != ref.gated_bf16 && first_image_difference(wrong_want, wrong_device, {}, {}, where = "", &d) &&
                  starts_with(where, "sig_f32 element 0:") && d.sig_ulp > kExpMaxUlp,
              "anchor_wrong_sigmoid", where);
        CHECK(first_image_difference(wrong_want, wrong_device, {"sig_f32"}, {}, where = "", &d) && contains(where, "anchored"),
              "anchor_wrong_sigmoid_skipped", where);

        // A run without the FP32 trace has no sigmoid to anchor at.
        CHECK(std::isnan(fixtures::traced_sig_f32(plain)) && f32_bits(fixtures::traced_sig_f32(flush_device)) == 0u &&
                  f32_bits(fixtures::traced_sig_f32(run)) == f32_bits(ref.sig_f32),
              "traced_sig_untraced", "the traced sigmoid of a traced run, NaN without the trace");
        fixtures::SublayerImage cut = run;
        cut.scratch.resize(sig_at + 3);
        CHECK(std::isnan(fixtures::traced_sig_f32(cut)), "traced_sig_short", "a scratch that ends inside the sigmoid");
    }

    // The exp stages by distance, between the host's image and a device's. `both` sets a word in
    // the two, `device` in the device's alone.
    {
        const auto compare = [&](const fixtures::SublayerImage &want, const fixtures::SublayerImage &got, fixtures::ExpStageDistance &d) {
            where = "no difference";
            return first_image_difference(want, got, {}, {}, where, &d);
        };
        struct Words {
            const char *name;
            uint64_t offset;
            uint32_t host, device;
            bool differs;
            const char *where;
        };
        const char *not_sig = "is not a sigmoid, a finite value in [0, 1]";
        const char *not_silu = "is not a finite SiLU value";
        const Words cases[] = {
            // A sigmoid's range holds whatever the distance: one ULP above 1.0, -0.0 beside a
            // flushed +0.0, and nonfinite words, also where the host's word is the same.
            {"sig_one", sig_at, 0x3f800000u, 0x3f800000u, false, ""},
            {"sig_zero", sig_at, 0x00000000u, 0x00000000u, false, ""},
            {"sig_one_ulp_below_one", sig_at, 0x3f800000u, 0x3f7fffffu, false, ""},
            {"sig_above_one", sig_at, 0x3f800000u, 0x3f800001u, true, not_sig},
            {"sig_negative_zero", sig_at, 0x00000000u, 0x80000000u, true, not_sig},
            {"sig_negative_subnormal", sig_at, 0x00000001u, 0x80000001u, true, not_sig},
            {"sig_infinity", sig_at, 0x7f7fffffu, 0x7f800000u, true, not_sig},
            {"sig_nan_both", sig_at, 0x7fc00000u, 0x7fc00000u, true, not_sig},
            {"sig_two_both", sig_at, 0x40000000u, 0x40000000u, true, not_sig},
            // A SiLU value is finite.
            {"silu_largest", silu_at, 0x7f7fffffu, 0x7f7ffffeu, false, ""},
            {"silu_negative", silu_at, 0xbe8e9a00u, 0xbe8e9a01u, false, ""},
            {"silu_infinity", silu_at, 0x7f7fffffu, 0x7f800000u, true, not_silu},
            {"silu_infinity_both", silu_at, 0x7f800000u, 0x7f800000u, true, not_silu},
            {"silu_negative_infinity_both", silu_at, 0xff800000u, 0xff800000u, true, not_silu},
            {"silu_nan", silu_at, 0x3f000000u, 0x7fc00001u, true, not_silu},
            {"shared_silu_infinity", shared_silu_at, 0x7f7fffffu, 0x7f800000u, true, not_silu},
            {"shared_silu_nan_both", shared_silu_at, 0xffc00000u, 0xffc00000u, true, not_silu},
        };
        for (const Words &c : cases) {
            fixtures::SublayerImage want = run, got = run;
            put_word(want, c.offset, c.host);
            put_word(got, c.offset, c.device);
            fixtures::ExpStageDistance d;
            const bool differs = compare(want, got, d);
            CHECK(differs == c.differs && (!differs || contains(where, c.where)) && d.sig_ulp <= 1u && d.silu_max_ulp <= 1u,
                  (std::string("exp_value_") + c.name).c_str(), where);
        }
        // Bit for bit, as two runs of one device are compared, equal words stay equal.
        fixtures::SublayerImage same = run;
        put_word(same, silu_at, 0x7f800000u);
        CHECK(!first_image_difference(same, same, {}, {}, where = ""), "exp_value_exact_mode", where);

        // The sigmoid is one value in a region of four words: the distance rule is for it alone,
        // and the three words after it are compared bit for bit.
        for (uint32_t pad = 1; pad < 4; ++pad) {
            fixtures::SublayerImage got = run;
            uint32_t before = 0;
            memcpy(&before, got.scratch.data() + sig_at + pad * 4, 4);
            put_word(got, sig_at + pad * 4, before + 1u);
            fixtures::ExpStageDistance d;
            char want_where[96];
            snprintf(want_where, sizeof want_where, "sig_f32 element %u: expected 0x%08x, actual 0x%08x", pad, before, before + 1u);
            CHECK(compare(run, got, d) && where == want_where && d.sig_ulp == 0u && !d.sig_rounds_apart, "exp_sig_padding", where);
        }
        {
            // Padding is not a sigmoid: a word no sigmoid has is fine there when both hold it.
            fixtures::SublayerImage want = run, got = run;
            put_word(want, sig_at + 8, 0xffffffffu);
            put_word(got, sig_at + 8, 0xffffffffu);
            fixtures::ExpStageDistance d;
            CHECK(!compare(want, got, d), "exp_sig_padding_same", where);
        }

        // What a comparison observed is that comparison's: an object used again starts clean,
        // and keeps the bound it was given.
        fixtures::ExpStageDistance d;
        CHECK(!compare(flush_want, flush_device, d) && d.sig_rounds_apart && d.sig_ulp == 0u, "exp_distance_first_use", where);
        fixtures::SublayerImage moved = run;
        uint32_t sig_bits = 0, silu_bits = 0;
        memcpy(&sig_bits, run.scratch.data() + sig_at, 4);
        memcpy(&silu_bits, run.scratch.data() + silu_at, 4);
        put_word(moved, sig_at, sig_bits + 2u);
        put_word(moved, silu_at, silu_bits + 1u);
        const bool same_word = f32_to_bf16_rne(f32_from_bits(sig_bits + 2u)) == f32_to_bf16_rne(f32_from_bits(sig_bits));
        CHECK((silu_bits & 0x7f800000u) != 0u && (silu_bits & 0x7f800000u) != 0x7f800000u && same_word, "exp_distance_fixture",
              "the fixture's SiLU value must be normal and its sigmoid away from a boundary");
        CHECK(!compare(run, moved, d) && d.sig_ulp == 2u && d.silu_max_ulp == 1u && !d.sig_rounds_apart, "exp_distance_second_use",
              where + ", sig " + std::to_string(d.sig_ulp) + " ULP, SiLU " + std::to_string(d.silu_max_ulp));
        CHECK(!compare(run, run, d) && d.sig_ulp == 0u && d.silu_max_ulp == 0u && !d.sig_rounds_apart && d.max_ulp == kExpMaxUlp,
              "exp_distance_third_use", "an identical run after one that differed");
        d.max_ulp = 1;
        CHECK(compare(run, moved, d) && starts_with(where, "sig_f32 element 0:") && d.sig_ulp == 2u && d.max_ulp == 1u,
              "exp_distance_own_bound", where);
        where = "no difference";
        CHECK(first_image_difference(run, moved, {}, {"no_such_region"}, where, &d) && d.sig_ulp == 0u && d.silu_max_ulp == 0u &&
                  !d.sig_rounds_apart && d.max_ulp == 1u,
              "exp_distance_cleared_on_refusal", where);
    }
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
    test_weighted_sum_ref();
    test_batch_views_and_ledger();
    test_routed_plan();
    test_routed_fixture_and_reference();
    test_report_helpers();
    test_route_selection();
    test_combine_ref_and_view();
    test_sublayer_plan();
    test_resident_stage_and_fixture();
    test_host_comparison_of_exp_stages();
    test_sweep_targets_and_coverage();
    test_sublayer_fixtures_and_compare();

    if (g_failures == 0) {
        printf("test_host: PASS (all host compute reference and validator tests passed)\n");
        return 0;
    }
    fprintf(stderr, "test_host: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
