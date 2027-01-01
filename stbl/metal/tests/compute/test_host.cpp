#pragma STDC FP_CONTRACT OFF

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "core/crc32c.h"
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
#include "real_full.h"
#include "real_smoke.h"
#include "report.h"
#include "routed_fixtures.h"
#include "sublayer_compare.h"
#include "sublayer_fixtures.h"

namespace {

// The engine's routing rules, to name the values qwen4_router_spec_fields reports. The header is
// written to be included on its own: it includes nothing and calls no kernel.
namespace engine_router {
#include "core/router.h"
}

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

        // A partial overwrite starts inside A and ends inside B. The abutting
        // third block survives, even when the invalidation has no valid shape.
        auto third = bind_a;
        third.offset_bytes = 2 * blk_bytes;
        CHECK(table.insert_validated(third, err), "tbl_third", err.format());
        auto partial = bind_a;
        partial.offset_bytes = blk_bytes - 16;
        table.erase_overlapping(partial);
        CHECK(table.size() == 1 && !table.has_token(0, tok_a1, err) && !table.has_token(blk_bytes, tok_b0, err),
              "tbl_partial_overlap", err.format());
        bad_shape.offset_bytes = third.offset_bytes - 1;
        table.erase_overlapping(bad_shape);
        CHECK(table.size() == 1, "tbl_abutting", err.format());
        bad_shape.offset_bytes = third.offset_bytes + 1;
        table.erase_overlapping(bad_shape);
        CHECK(table.size() == 0, "tbl_interior_invalid", err.format());

        third.offset_bytes = UINT64_MAX - blk_bytes;
        CHECK(table.insert_validated(third, err), "tbl_end", err.format());
        partial.offset_bytes = UINT64_MAX - 1;
        table.erase_overlapping(partial);
        CHECK(table.size() == 0, "tbl_overflow_end", err.format());
    }
}

// A streamed block is bound by its row records alone (F11KBlockCheck::kRecords). What the records
// show is refused as the full scan refuses it; what only the codes show is accepted, and the table
// then makes every view of the block keep a guard after its exception range.
void test_f11_k_record_bindings() {
    const int32_t rows = 16, k = 512;
    const size_t nw = static_cast<size_t>(rows) * k;
    const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);
    const auto w = make_dense_bf16_vec(nw, 4201ULL, 1.0f);
    std::vector<uint8_t> buf(blk_bytes, 0), esc;
    const uint64_t base = 400ull;
    CHECK(f11::encode_k(w.data(), rows, k, buf.data(), esc, base) && !esc.empty(), "rec_enc",
          "encode_k failed or produced no exceptions");
    const uint64_t len = esc.size();
    const F11KBinding bind{0ull, rows, k, base, len};

    ComputeError err;
    CHECK(validate_f11_k_block_records(buf.data(), buf.size(), bind, err), "rec_ok", err.format());
    const auto rejects = [&](const std::vector<uint8_t> &bytes, F11KBinding b, const char *field) {
        return !validate_f11_k_block_records(bytes.data(), bytes.size(), b, err) && err.field == field;
    };
    {
        auto b = bind;
        b.exception_length = 0;
        CHECK(rejects(buf, b, "f11_records"), "rec_rej_len_zero", err.format());
        b.exception_length = len - 1;
        CHECK(rejects(buf, b, "f11_records"), "rec_rej_len_short", err.format());
        b.exception_length = len + 1;
        CHECK(rejects(buf, b, "f11_records"), "rec_rej_len_long", err.format());
        b = bind;
        b.exception_base = base + 4;
        CHECK(rejects(buf, b, "f11_records"), "rec_rej_base", err.format());
        b = bind;
        b.offset_bytes = 8;
        CHECK(rejects(buf, b, "weights"), "rec_rej_align", err.format());
        b.offset_bytes = blk_bytes;  // starts at the end of the buffer
        CHECK(rejects(buf, b, "weights"), "rec_rej_bounds", err.format());
        b.offset_bytes = UINT64_MAX - 15ull;
        CHECK(rejects(buf, b, "weights"), "rec_rej_u64_ov", err.format());
        b = bind;
        b.rows = 1;
        CHECK(rejects(buf, b, "shape"), "rec_rej_shape", err.format());
        b = bind;
        b.exception_base = 0xfffffff0ull;
        b.exception_length = 32;
        CHECK(rejects(buf, b, "exception_range"), "rec_rej_exc_4g", err.format());
        CHECK(!validate_f11_k_block_records(nullptr, buf.size(), bind, err) && err.field == "weights", "rec_rej_null",
              err.format());
    }
    const uint64_t rec_at = f11::dense_bytes_k(rows, k);
    {
        // Each field of a row record that a kernel follows.
        f11::RecK rec;
        const auto with_record = [&](int row, const f11::RecK &r) {
            std::vector<uint8_t> bytes = buf;
            memcpy(bytes.data() + rec_at + static_cast<uint64_t>(row) * f11::kRecK, &r, f11::kRecK);
            return bytes;
        };
        memcpy(&rec, buf.data() + rec_at + 3ull * f11::kRecK, f11::kRecK);
        auto r = rec;
        r.start += 1;
        CHECK(rejects(with_record(3, r), bind, "f11_records"), "rec_rej_start", err.format());
        r = rec;
        r.base = 250;
        CHECK(rejects(with_record(3, r), bind, "f11_records"), "rec_rej_exp_base", err.format());
        r = rec;
        r.n += 1;
        CHECK(rejects(with_record(3, r), bind, "f11_records"), "rec_rej_row_count", err.format());
        r = rec;
        r.cnt[0] = 255;
        r.cnt[1] = 255;
        r.n = 16;  // the threads claim more than the row holds
        CHECK(rejects(with_record(3, r), bind, "f11_records"), "rec_rej_thread_counts", err.format());
    }

    // One more exception code than the records count. The full scan refuses the block; the records
    // still chain, so the check by records accepts it. This is the case the guard is for.
    std::vector<uint8_t> more_codes = buf;
    {
        bool flipped = false;
        for (int c = 0; c < k && !flipped; ++c) {
            uint64_t ra = 0, ca = 0;
            int bit = 0;
            f11::place_k(c, k, ra, ca, bit);
            if (f11::get3(more_codes.data() + ca, bit) != 7u) {
                f11::put3(more_codes.data() + ca, bit, 7u);
                flipped = true;
            }
        }
        CHECK(flipped, "rec_codes_setup", "no non-exception code found in row 0");
        CHECK(!validate_f11_k_block(more_codes.data(), more_codes.size(), bind, err) && err.field == "f11_records",
              "rec_codes_full_scan_rejects", err.format());
        CHECK(validate_f11_k_block_records(more_codes.data(), more_codes.size(), bind, err), "rec_codes_accepted",
              err.format());
    }

    // The table remembers the check of each block, and a rebind replaces it.
    const BufferId kBufW = 311;
    const BufferSlice ws{kBufW, buf.size(), 0ull, blk_bytes};
    F11KBindingTable table;
    F11KBlockCheck check = F11KBlockCheck::kRecords;
    CHECK(table.insert_validated(bind, err) && table.match(ws, rows, k, base, len, err, nullptr, &check) &&
              check == F11KBlockCheck::kFullScan,
          "rec_tbl_default_full_scan", err.format());
    F11KBindingToken tok_full = kInvalidF11KBindingToken, tok_rec = kInvalidF11KBindingToken;
    CHECK(table.match(ws, rows, k, base, len, err, &tok_full) &&
              table.insert_validated(bind, F11KBlockCheck::kRecords, err) && table.size() == 1 &&
              table.match(ws, rows, k, base, len, err, &tok_rec, &check) && check == F11KBlockCheck::kRecords &&
              tok_rec != tok_full && !table.has_token(0ull, tok_full, err),
          "rec_tbl_records", err.format());
    CHECK(table.insert_validated(bind, F11KBlockCheck::kFullScan, err) &&
              table.match(ws, rows, k, base, len, err, nullptr, &check) && check == F11KBlockCheck::kFullScan,
          "rec_tbl_back_to_full_scan", err.format());
    check = F11KBlockCheck::kRecords;
    CHECK(!table.match(ws, rows, k, base, len + 1, err, nullptr, &check) && check == F11KBlockCheck::kFullScan,
          "rec_tbl_no_match_resets_check", "a failed match left the check of another block");
    CHECK(!table.insert_validated(bind, static_cast<F11KBlockCheck>(7), err) && err.field == "check" && table.size() == 1,
          "rec_tbl_rej_unknown_check", err.format());

    // The guard: k / 8 + 8 bytes after the block's exception range, measured from the start of a
    // global list and from the block's base in a bounded window.
    const uint64_t guard = f11_k_records_overrun_bytes(k);
    CHECK(guard == 72ull && f11_k_records_overrun_bytes(2048) == 264ull && f11_k_records_overrun_bytes(0) == 8ull,
          "rec_guard_bytes", "unexpected overrun bound");
    const BufferId kBufE = 312;
    const auto slice = [&](uint64_t bytes) { return BufferSlice{kBufE, bytes, 0ull, bytes}; };
    const auto guard_ok = [&](F11KBlockCheck c, ExceptionBindingMode mode, uint64_t bytes) {
        return validate_f11_k_exception_guard(c, mode, slice(bytes), base, len, k, err);
    };
    const uint64_t list_end = base + len;
    CHECK(guard_ok(F11KBlockCheck::kFullScan, ExceptionBindingMode::kGlobalList, list_end + f11::kSlack),
          "rec_guard_full_scan_needs_none", err.format());
    CHECK(!guard_ok(F11KBlockCheck::kRecords, ExceptionBindingMode::kGlobalList, list_end + f11::kSlack) &&
              err.field == "exceptions",
          "rec_guard_rej_slack_only", err.format());
    CHECK(!guard_ok(F11KBlockCheck::kRecords, ExceptionBindingMode::kGlobalList, list_end + guard - 1) &&
              err.field == "exceptions",
          "rec_guard_rej_one_short", err.format());
    CHECK(guard_ok(F11KBlockCheck::kRecords, ExceptionBindingMode::kGlobalList, list_end + guard), "rec_guard_global_ok",
          err.format());
    CHECK(!guard_ok(F11KBlockCheck::kRecords, ExceptionBindingMode::kBoundedWindow, len + guard - 1) &&
              err.field == "exceptions",
          "rec_guard_window_rej", err.format());
    CHECK(guard_ok(F11KBlockCheck::kRecords, ExceptionBindingMode::kBoundedWindow, len + guard), "rec_guard_window_ok",
          err.format());
    CHECK(!validate_f11_k_exception_guard(F11KBlockCheck::kRecords, ExceptionBindingMode::kGlobalList, slice(UINT64_MAX),
                                          UINT64_MAX - 4ull, 8ull, k, err) &&
              err.field == "exception_range",
          "rec_guard_rej_range_ov", err.format());
    CHECK(!validate_f11_k_exception_guard(F11KBlockCheck::kRecords, ExceptionBindingMode::kGlobalList, slice(UINT64_MAX),
                                          UINT64_MAX - 40ull, 8ull, k, err) &&
              err.field == "exceptions",
          "rec_guard_rej_guard_ov", err.format());
    CHECK(!validate_f11_k_exception_guard(static_cast<F11KBlockCheck>(7), ExceptionBindingMode::kGlobalList,
                                          slice(list_end + guard), base, len, k, err) &&
              err.field == "check",
          "rec_guard_rej_unknown_check", err.format());

    // The bound itself, on the worst block the records allow: every value of the last thread of
    // the last row claims an exception. Walk each thread's cursor the way the kernels do and find
    // the furthest exception byte any of them reads.
    {
        std::vector<uint8_t> worst = buf;
        const uint64_t rowb = f11::row_bytes_k(k);
        uint8_t *last_row = worst.data() + static_cast<uint64_t>(rows - 1) * rowb;
        for (int c = 0; c < k; ++c) {
            if ((c % 32) / 4 != 7) continue;
            uint64_t ra = 0, ca = 0;
            int bit = 0;
            f11::place_k(c, k, ra, ca, bit);
            f11::put3(last_row + ca, bit, 7u);
        }
        CHECK(validate_f11_k_block_records(worst.data(), worst.size(), bind, err), "rec_guard_worst_accepted",
              err.format());
        uint64_t furthest = 0;
        for (int32_t r = 0; r < rows; ++r) {
            f11::RecK rec;
            memcpy(&rec, worst.data() + rec_at + static_cast<uint64_t>(r) * f11::kRecK, f11::kRecK);
            uint32_t seen[8] = {0};
            const uint8_t *row = worst.data() + static_cast<uint64_t>(r) * rowb;
            for (int c = 0; c < k; ++c) {
                uint64_t ra = 0, ca = 0;
                int bit = 0;
                f11::place_k(c, k, ra, ca, bit);
                if (f11::get3(row + ca, bit) == 7u) ++seen[(c % 32) / 4];
            }
            uint64_t cursor = rec.start;
            for (int j = 0; j < 8; ++j) {
                // Where the thread's cursor ends, then the two aligned words a dec4 kernel reads
                // from the word of its cursor before the last four values.
                const uint64_t end = cursor + seen[j];
                furthest = std::max<uint64_t>(furthest, (end & ~3ull) + 8ull);
                if (j < 7) cursor += rec.cnt[j];
            }
        }
        CHECK(furthest > list_end + f11::kSlack && furthest <= list_end + guard, "rec_guard_covers_overrun",
              "furthest read " + std::to_string(furthest) + " against range end " + std::to_string(list_end) +
                  " and guard " + std::to_string(guard));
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
    // Behind a named submission only that one's conflicts are allowed. Here it is the second.
    CHECK(!ledger.admit(3, writes_written, err, 1) && err.field == "in_flight" && ledger.in_flight() == 2,
          "ledger_after_other", "naming one submission allowed a conflict with another");
    CHECK(ledger.admit(3, writes_written, err, 2) && ledger.in_flight() == 3, "ledger_after", err.format());
    CHECK(!ledger.admit(4, writes_written, err, 2) && err.field == "in_flight", "ledger_after_hides_nothing",
          "a submission behind another left the ledger");
    ledger.release(3);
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

    // Two submissions share the ranks: one projects some of them, the other the rest and the sum. The first
    // needs no slot for the experts it leaves out. Together they make the views of the whole request.
    {
        constexpr uint32_t some = 0xb6;  // ranks 1, 2, 4, 5 and 7: three runs
        std::vector<ReadyExpertSlot> ready;
        for (uint32_t t = 0; t < 8; ++t)
            if (some >> t & 1u) ready.push_back(slots[want_slot[t]]);
        RoutedExpertsRequest first = req, rest = req;
        first.ranks = some, first.sum = false;
        first.slots = ready.data(), first.slot_count = ready.size();
        rest.ranks = ~some;
        RoutedExpertsPlan a, b;
        CHECK(plan_routed_experts(first, a, err) && a.ranks == some && a.dispatches == 2 * 5 + 3, "routed_plan_some", err.format());
        CHECK(plan_routed_experts(rest, b, err) && b.ranks == 0x49 && b.dispatches == 2 * 3 + 3 + 1, "routed_plan_rest", err.format());
        bool split_ok = true;
        for (uint32_t t = 0; t < 8; ++t) {
            const RoutedExpertsPlan &has = a.projects(t) ? a : b, &lacks = a.projects(t) ? b : a;
            split_ok = split_ok && lacks.gate_up[t].rows == 0 && lacks.down[t].rows == 0 &&
                       has.gate_up[t].weights.offset_bytes == plan.gate_up[t].weights.offset_bytes &&
                       has.gate_up[t].output_bf16.offset_bytes == plan.gate_up[t].output_bf16.offset_bytes &&
                       has.down[t].input.offset_bytes == plan.down[t].input.offset_bytes &&
                       has.down[t].output_bf16.offset_bytes == plan.down[t].output_bf16.offset_bytes;
        }
        CHECK(split_ok, "routed_plan_split", "the parts are not the views of the whole request");
        first.slot_count = ready.size() - 1;
        CHECK(!plan_routed_experts(first, a, err) && err.field == "slots", "routed_plan_some_missing", err.format());
        first.ranks = 0;
        CHECK(!plan_routed_experts(first, a, err) && err.field == "ranks", "routed_plan_no_work", err.format());
        rest.ranks = 0;
        CHECK(plan_routed_experts(rest, b, err) && b.dispatches == 1, "routed_plan_sum_only", err.format());

        RoutedExpertsRequest trace = req;
        trace.trace_flags = kRoutedTraceF32;
        trace.scratch_slice = BufferSlice{400, 1 << 20, 65536, 229376};
        CHECK(plan_routed_experts(trace, b, err), "routed_plan_trace", err.format());
        const SwiGluView part = swiglu_ranks(b.swiglu, 4, 2);
        CHECK(validate_swiglu_view(part, err) && part.count == 2 && part.gate_up_bf16.offset_bytes == 65536 + 4 * 2048 &&
                  part.gate_up_bf16.length_bytes == 2 * 2048 && part.mid_bf16.offset_bytes == 65536 + 16384 + 4 * 1024 &&
                  part.mid_f32.offset_bytes == 65536 + 106496 + 4 * 2048 && part.silu_f32.offset_bytes == 65536 + 90112 + 4 * 2048 &&
                  part.silu_f32.length_bytes == 2 * 2048,
              "swiglu_ranks", err.format());
    }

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

// The reports persist_run_report and write_failure_report leave, written into a directory of
// their own: whichever copy cannot be written, the copy that is says what the exit status says.
void test_persisted_reports(const stbl::metal::compute::report::RunHeader &h,
                            const stbl::metal::compute::report::PathRedactor &redact) {
    using namespace stbl::metal::compute::report;

    const char *tmp_env = getenv("TMPDIR");
    std::string tmpl = std::string(tmp_env && *tmp_env ? tmp_env : "/tmp") + "/test_host_report.XXXXXX";
    if (!mkdtemp(tmpl.data())) {
        CHECK(false, "report_tmpdir", "mkdtemp failed for " + tmpl);
        return;
    }
    const std::string dir = tmpl;
    const std::string runs = dir + "/runs", runs_file = dir + "/runs-file";
    const std::string copy_dir = runs + "/" + h.run_id;
    const auto read_text = [](const std::string &path) {
        std::string text;
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) return std::string("<missing>");
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
        fclose(f);
        return text;
    };
    const auto has = [](const std::string &text, const char *needle) { return text.find(needle) != std::string::npos; };
    // A body that shows what the report says of the run, as a full report's gate_closed does.
    const ReportBody body = [](bool passed) {
        return std::string("  \"gate_closed\": ") + (passed ? "true" : "false") + "\n";
    };
    const std::string own_error = error_json("comparison", "candidate", "one difference");
    FILE *in_the_way = fopen(runs_file.c_str(), "wb");
    CHECK(in_the_way && fclose(in_the_way) == 0, "report_runs_file", runs_file);

    // A failure report, both copies written.
    CHECK(write_failure_report(h, dir + "/fail.json", runs, "fail.json", "dispatcher_create", "kernels_path",
                               redact.apply("cannot open file: /data/k.metal")),
          "failure_report_written", "write_failure_report returned false");
    const std::string fail_js = read_text(dir + "/fail.json");
    CHECK(has(fail_js, "\"schema_version\": 3") && has(fail_js, "\"status\": \"failed\"") &&
              has(fail_js, "\"passed\": false") && has(fail_js, "\"mode\": \"sample\"") && has(fail_js, "\"seed\": 7") &&
              has(fail_js, "\"error\": {\"stage\": \"dispatcher_create\", \"field\": \"kernels_path\", "
                           "\"message\": \"cannot open file: <root>/k.metal\"},\n"
                           "  \"report_write\": {\"json\": true, \"runs_copy\": true}\n}\n") &&
              !has(fail_js, "/data") && read_text(copy_dir + "/fail.json") == fail_js,
          "failure_report", fail_js);

    // A run that passed, both copies written.
    CHECK(persist_run_report(h, dir + "/ok.json", runs, "ok.json", true, "null", body), "persist_ok_returns",
          "persist_run_report returned false");
    const std::string ok_js = read_text(dir + "/ok.json");
    CHECK(has(ok_js, "\"status\": \"passed\"") && has(ok_js, "\"passed\": true") &&
              has(ok_js, "  \"error\": null,\n  \"report_write\": {\"json\": true, \"runs_copy\": true},\n"
                         "  \"gate_closed\": true\n}\n") &&
              read_text(copy_dir + "/ok.json") == ok_js,
          "persist_ok", ok_js);

    fprintf(stderr, "test_host: the three report write failures below are forced by test_persisted_reports\n");
    // A run that passed, whose runs copy cannot be written: --json says it failed, and why.
    CHECK(!persist_run_report(h, dir + "/no-runs-copy.json", runs_file, "no-runs-copy.json", true, "null", body),
          "persist_no_runs_copy_returns", "persist_run_report returned true");
    const std::string no_runs_js = read_text(dir + "/no-runs-copy.json");
    CHECK(has(no_runs_js, "\"status\": \"failed\"") && has(no_runs_js, "\"passed\": false") &&
              has(no_runs_js, "  \"error\": {\"stage\": \"report\", \"field\": \"runs_dir\", \"message\": "
                              "\"every comparison passed, but the copy of this report under --runs-dir could not "
                              "be written\"},\n  \"report_write\": {\"json\": true, \"runs_copy\": false},\n"
                              "  \"gate_closed\": false\n}\n"),
          "persist_no_runs_copy", no_runs_js);

    // A run that passed, whose --json cannot be written: the runs copy says it failed, and why.
    CHECK(!persist_run_report(h, dir + "/no-such-dir/no-json.json", runs, "no-json.json", true, "null", body),
          "persist_no_json_returns", "persist_run_report returned true");
    const std::string no_json_js = read_text(copy_dir + "/no-json.json");
    CHECK(has(no_json_js, "\"status\": \"failed\"") && has(no_json_js, "\"passed\": false") &&
              has(no_json_js, "  \"error\": {\"stage\": \"report\", \"field\": \"json\", \"message\": "
                              "\"every comparison passed, but the copy of this report at --json could not be "
                              "written\"},\n  \"report_write\": {\"json\": false, \"runs_copy\": true},\n"
                              "  \"gate_closed\": false\n}\n") &&
              read_text(dir + "/no-such-dir/no-json.json") == "<missing>",
          "persist_no_json", no_json_js);

    // A run that failed keeps its own error when a copy cannot be written either.
    CHECK(!persist_run_report(h, dir + "/failed.json", runs_file, "failed.json", false, own_error, body),
          "persist_failed_returns", "persist_run_report returned true");
    const std::string failed_js = read_text(dir + "/failed.json");
    CHECK(has(failed_js, "\"passed\": false") &&
              has(failed_js, ("  \"error\": " + own_error +
                              ",\n  \"report_write\": {\"json\": true, \"runs_copy\": false},\n").c_str()),
          "persist_failed", failed_js);

    // Neither copy asked for: nothing to write, and nothing failed.
    CHECK(persist_run_report(h, "", "", "none.json", true, "null", body), "persist_none",
          "persist_run_report returned false");

    for (const char *name : {"fail.json", "ok.json", "no-json.json"}) unlink((copy_dir + "/" + name).c_str());
    for (const char *name : {"fail.json", "ok.json", "no-runs-copy.json", "failed.json", "runs-file"}) {
        unlink((dir + "/" + name).c_str());
    }
    rmdir(copy_dir.c_str());
    rmdir(runs.c_str());
    CHECK(rmdir(dir.c_str()) == 0, "report_tmpdir_removed", "files left in " + dir);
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
    test_persisted_reports(h, redact);
    h.mode.clear();
    CHECK(header_json(h, true).find("\"mode\"") == std::string::npos &&
              header_json(h, true).find("\"status\": \"passed\"") != std::string::npos,
          "header_no_mode", header_json(h, true));
    h.mode = "full";
    h.part = "all";
    h.checkpoint = {"expected", "observed", "shard_metadata"};
    // A refused revision's failure report, written by write_failure_report into a directory of
    // its own and read back.
    std::string refused;
    {
        const char *tmp_env = getenv("TMPDIR");
        std::string tmpl = std::string(tmp_env && *tmp_env ? tmp_env : "/tmp") + "/test_host_revision.XXXXXX";
        CHECK(mkdtemp(tmpl.data()) != nullptr, "header_rejected_revision_tmpdir", "mkdtemp failed for " + tmpl);
        const std::string path = tmpl + "/refused.json";
        CHECK(write_failure_report(h, path, "", "refused.json", "weight_store_open", "source_revision",
                                   "revision mismatch"),
              "header_rejected_revision_written", "write_failure_report returned false");
        if (FILE *f = fopen(path.c_str(), "rb")) {
            char buf[4096];
            size_t n;
            while ((n = fread(buf, 1, sizeof buf, f)) > 0) refused.append(buf, n);
            fclose(f);
        }
        unlink(path.c_str());
        rmdir(tmpl.c_str());
    }
    CHECK(refused.find("\"expected_revision\": \"expected\"") != std::string::npos &&
              refused.find("\"source_revision\": \"observed\"") != std::string::npos &&
              refused.find("\"source_revision_evidence\": \"shard_metadata\"") != std::string::npos &&
              refused.find("\"gate_closed\": false") != std::string::npos,
          "header_rejected_revision", refused);
}

// ---- Route selection, the combine, the sublayer's plan and its staging ----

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

// torch's sum of the routed scores, written apart from stbl/core/router.h: the scores in rank
// order, zeros after them up to a power of two P, halved until one is left. Slot i of a row
// `width` wide is the sum of slots i and i + width of the row twice as wide.
float rank_tree_sum(const float *v, uint32_t top_k, uint32_t i = 0, uint32_t width = 1) {
    uint32_t p = 1;
    while (p < top_k) p *= 2u;
    if (width == p) return i < top_k ? v[i] : 0.0f;
    return rank_tree_sum(v, top_k, i, width * 2u) + rank_tree_sum(v, top_k, i + width, width * 2u);
}

// What a selection's scores, sum and weights must be, from the row's `n` scores `raw` alone,
// never from the selection's own: the scores of the experts torch_topk_by_recursion ranks,
// the tree sum of those, then one IEEE division per route, score / (sum + 1e-20f). Empty when
// every bit agrees. A weight that is not finite, or negative, is named before it is compared:
// a NaN compares as nothing.
std::string route_weights_diff(const stbl::models::qwen4_moe::metal::RouteSelection &sel,
                               const float *raw,
                               uint32_t n,
                               uint32_t top_k) {
    if (sel.top_k != top_k) return "the selection has " + std::to_string(sel.top_k) + " routes";
    char msg[128];
    const auto ids = torch_topk_by_recursion(raw, n, top_k);
    float want_scores[32] = {};
    for (uint32_t t = 0; t < top_k; ++t) {
        want_scores[t] = raw[ids[t]];
        if (f32_bits(sel.scores[t]) != f32_bits(want_scores[t])) {
            snprintf(msg, sizeof msg, "score of rank %u is 0x%08x, want 0x%08x", t, f32_bits(sel.scores[t]),
                     f32_bits(want_scores[t]));
            return msg;
        }
    }
    const float sum = rank_tree_sum(want_scores, top_k);
    if (f32_bits(sum) != f32_bits(sel.score_sum)) {
        snprintf(msg, sizeof msg, "score sum 0x%08x, want 0x%08x", f32_bits(sel.score_sum), f32_bits(sum));
        return msg;
    }
    for (uint32_t t = 0; t < top_k; ++t) {
        const uint32_t got = f32_bits(sel.weights[t]);
        const uint32_t want = f32_bits(want_scores[t] / (sum + 1e-20f));
        if ((got & 0x7f800000u) == 0x7f800000u || (got >> 31) != 0u) {
            snprintf(msg, sizeof msg, "weight of rank %u is not finite and non-negative: 0x%08x", t, got);
            return msg;
        }
        if (got != want) {
            snprintf(msg, sizeof msg, "weight of rank %u is 0x%08x, want 0x%08x", t, got, want);
            return msg;
        }
    }
    return "";
}

void test_route_selection() {
    using namespace stbl::models::qwen4_moe::metal;
    const RoutedShape shape = kQwen4RoutedShape;
    const uint32_t E = shape.num_experts;
    ComputeError err;
    {
        constexpr size_t k = kQwen4RoutedShape.hidden;
        constexpr size_t n = kQwen4RoutedShape.num_experts;
        uint16_t got[n] = {}, ref[n] = {};
        auto w = make_dense_bf16_vec(n * k, 0x8221);
        auto x = make_dense_bf16_vec(k, 0x9827);
        CHECK(!qwen4_router_logits_host(nullptr, w.size(), x.data(), k, got, err) && err.field == "weights",
              "router_host_null", err.format());
        CHECK(!qwen4_router_logits_host(w.data(), w.size() - 1, x.data(), k, got, err) && err.field == "weights",
              "router_host_short_matrix", err.format());
        CHECK(!qwen4_router_logits_host(w.data(), w.size(), x.data(), k - 1, got, err) && err.field == "input",
              "router_host_short_input", err.format());
        for (unsigned i = 0; i < 2; ++i) {
            if (i) {
                // Exact cancellation, BF16 subnormal input and signed zero.
                std::fill(x.begin(), x.end(), 0x8000);
                x[0] = x[32] = 0x3f80;
                x[64] = 1;
                for (size_t r = 0; r < n; ++r) {
                    w[r * k + 32] = w[r * k] ^ 0x8000;
                    w[r * k + 64] = 0x3f80;
                }
            }
            gemv_bf16_ref(w.data(), n, k, x.data(), nullptr, ref);
            CHECK(qwen4_router_logits_host(w.data(), w.size(), x.data(), k, got, err) &&
                  !memcmp(got, ref, sizeof(ref)), "router_host_order", "ordered router logits mismatch");
            uint16_t serial[n] = {};
            CHECK(qwen4_router_logits_host(w.data(), w.size(), x.data(), k, serial, err,
                                           HostRouterExecution::kSerial) && !memcmp(serial, got, sizeof(got)),
                  "router_host_serial", "parallel and serial logits differ");
        }
    }
    RouteSelection sel;
    std::vector<float> scores(E), by_lanes;
    float flat = 0.0f;
    // The selection has `top_k` routes, and the scores, sum and every weight the row's `n`
    // independent scores `raw` give.
    const auto expect_weights = [&](const char *name, const float *raw, uint32_t n, uint32_t top_k) {
        const std::string diff = route_weights_diff(sel, raw, n, top_k);
        CHECK(diff.empty(), name, diff);
    };

    {
        // The engine's spec the selection routes by, field by field. The engine has no softmax
        // score function: fn is kSigmoid, as the CUDA recipe declares Qwen's softmax router
        // (models/qwen4_exp/recipe.cu), never the default kSqrtSoftplus. The weights go on the
        // experts' outputs, unscaled, with torch's sum and rank order and no grouping.
        namespace er = engine_router;
        const RouterSpecFields f = qwen4_router_spec_fields();
        char got[160];
        snprintf(got, sizeof got, "fn %u norm %u at %u groups %d/%d scale %a sum_rule %u rank_rule %u", f.fn, f.norm,
                 f.at, f.n_group, f.topk_group, static_cast<double>(f.scale), f.sum_rule, f.rank_rule);
        CHECK(f.fn == static_cast<uint8_t>(er::ScoreFn::kSigmoid) &&
                  f.norm == static_cast<uint8_t>(er::NormRule::kSum) &&
                  f.at == static_cast<uint8_t>(er::WeightAt::kOnOutput) && f.n_group == 1 && f.topk_group == 1 &&
                  f32_bits(f.scale) == 0x3f800000u && f.sum_rule == static_cast<uint8_t>(er::SumRule::kRankTree) &&
                  f.rank_rule == static_cast<uint8_t>(er::RankRule::kTorchSorted),
              "route_spec_fields", got);
    }

    // Equal logits: every exp is 1, every lane sum 8, the sum 256, every score 2^-8.
    std::vector<uint16_t> logits(E, 0x4110u);
    CHECK(select_routes(logits.data(), shape, sel, scores.data(), err), "route_all_equal", err.format());
    // The expected routes come from these lane-by-lane scores, never from the returned ones:
    // a NaN among those would break the sort below.
    softmax_by_lanes(logits.data(), E, by_lanes, flat);
    bool exact = true;
    for (float p : scores) exact = exact && f32_bits(p) == 0x3b800000u;
    CHECK(exact, "route_all_equal_scores", "equal logits must give 1/256 exactly");
    {
        std::vector<uint32_t> members(sel.expert_ids, sel.expert_ids + 8);
        std::sort(members.begin(), members.end());
        bool lowest = true;
        for (uint32_t t = 0; t < 8; ++t) lowest = lowest && members[t] == t;
        CHECK(lowest, "route_all_equal_members", "a full tie must route experts 0 to 7: " + ids_text(sel.expert_ids, 8));
        const auto want = torch_topk_by_recursion(by_lanes.data(), E, 8);
        CHECK(std::equal(want.begin(), want.end(), sel.expert_ids), "route_all_equal_order",
              "got " + ids_text(sel.expert_ids, 8) + ", want " + ids_text(want.data(), 8));
        // 8 * 2^-8 = 2^-5 exactly. Adding 1e-20 leaves 2^-5, and 2^-8 / 2^-5 = 0.125.
        bool eighth = sel.top_k == 8 && f32_bits(sel.score_sum) == 0x3d000000u;
        for (uint32_t t = 0; t < 8; ++t) eighth = eighth && f32_bits(sel.weights[t]) == 0x3e000000u;
        CHECK(eighth, "route_all_equal_weights", "eight equal scores must weigh 0.125 each, in FP32");
        expect_weights("route_all_equal_weights_from_scores", by_lanes.data(), E, 8);
    }

    // Seven clear winners, then experts 200 and 40 with one logit: 40 is routed, 200 is not.
    // A third tied expert below both changes nothing.
    std::fill(logits.begin(), logits.end(), f32_to_bf16_rne(-4.0f));
    const uint32_t winners[7] = {255, 3, 128, 77, 0, 190, 64};
    for (uint32_t i = 0; i < 7; ++i) logits[winners[i]] = f32_to_bf16_rne(6.0f - 0.5f * static_cast<float>(i));
    logits[200] = logits[40] = logits[41] = f32_to_bf16_rne(1.0f);
    CHECK(select_routes(logits.data(), shape, sel, scores.data(), err), "route_tie_at_cut", err.format());
    softmax_by_lanes(logits.data(), E, by_lanes, flat);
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
        expect_weights("route_tie_at_cut_weights", by_lanes.data(), E, 8);
    }

    // Adjacent BF16 logits are distinct scores in strict order.
    std::fill(logits.begin(), logits.end(), f32_to_bf16_rne(-9.0f));
    for (uint32_t i = 0; i < 8; ++i) logits[100 + 7 * i] = static_cast<uint16_t>(0x4000u + 8u - i);  // 2.0 and up
    CHECK(select_routes(logits.data(), shape, sel, scores.data(), err), "route_adjacent", err.format());
    softmax_by_lanes(logits.data(), E, by_lanes, flat);
    {
        bool strict = true;
        for (uint32_t t = 0; t < 8; ++t) {
            strict = strict && sel.expert_ids[t] == 100 + 7 * t && (t == 0 || sel.scores[t] < sel.scores[t - 1]) &&
                     (t == 0 || sel.weights[t] < sel.weights[t - 1]);
        }
        CHECK(strict, "route_adjacent_order", "adjacent logits must stay in order: " + ids_text(sel.expert_ids, 8));
        expect_weights("route_adjacent_weights", by_lanes.data(), E, 8);
    }

    // One logit 200 above the rest: every other exp underflows to +0.0. The winner weighs 1,
    // and the seven zero scores that fill the routes are the lowest experts.
    std::fill(logits.begin(), logits.end(), 0x0000u);
    logits[130] = f32_to_bf16_rne(200.0f);
    CHECK(select_routes(logits.data(), shape, sel, scores.data(), err), "route_dominant", err.format());
    softmax_by_lanes(logits.data(), E, by_lanes, flat);
    {
        bool ok = sel.expert_ids[0] == 130 && f32_bits(sel.weights[0]) == 0x3f800000u && f32_bits(sel.score_sum) == 0x3f800000u;
        std::vector<uint32_t> rest(sel.expert_ids + 1, sel.expert_ids + 8);
        std::sort(rest.begin(), rest.end());
        for (uint32_t t = 0; t < 7; ++t) ok = ok && rest[t] == t && f32_bits(sel.weights[t + 1]) == 0u;
        CHECK(ok, "route_dominant_underflow", "ids " + ids_text(sel.expert_ids, 8));
        expect_weights("route_dominant_weights", by_lanes.data(), E, 8);
    }

    // The same row with expert 255 one above the rest. Its exp, e^-199, underflows to +0.0 like
    // the others', so its score ties with theirs and the lowest experts fill the routes. Taking
    // the largest logits in place of the largest scores would route 255.
    logits[255] = 0x3f80u;
    CHECK(select_routes(logits.data(), shape, sel, scores.data(), err), "route_underflow_tie", err.format());
    softmax_by_lanes(logits.data(), E, by_lanes, flat);
    {
        bool zeros = f32_bits(scores[130]) == 0x3f800000u;
        for (uint32_t i = 0; i < E; ++i) zeros = zeros && (i == 130 || f32_bits(scores[i]) == 0u);
        CHECK(zeros, "route_underflow_tie_scores", "every score but the winner's must be +0.0, expert 255's too");
        const auto want = torch_topk_by_recursion(by_lanes.data(), E, 8);
        std::vector<uint32_t> rest(sel.expert_ids + 1, sel.expert_ids + 8);
        std::sort(rest.begin(), rest.end());
        bool ok = sel.expert_ids[0] == 130 && std::equal(want.begin(), want.end(), sel.expert_ids);
        for (uint32_t t = 0; t < 7; ++t) ok = ok && rest[t] == t;
        CHECK(ok, "route_underflow_tie_members",
              "got " + ids_text(sel.expert_ids, 8) + ", want " + ids_text(want.data(), 8) + ": 130, then experts 0 to 6");
        bool weights = f32_bits(sel.score_sum) == 0x3f800000u && f32_bits(sel.weights[0]) == 0x3f800000u;
        for (uint32_t t = 1; t < 8; ++t) weights = weights && f32_bits(sel.scores[t]) == 0u && f32_bits(sel.weights[t]) == 0u;
        CHECK(weights, "route_underflow_tie_weights", "the winner weighs 1.0 and the tied routes +0.0");
        expect_weights("route_underflow_tie_weights_from_scores", by_lanes.data(), E, 8);
    }

    // One logit 0 and the rest -90. e^-90 = 8.19e-40 is an FP32 subnormal, 584,744 steps of
    // 2^-149, and 255 of them are far too small to move a sum of 1.0. So the sum is 1.0 exactly
    // and each loser keeps its exp as its score: a subnormal, not zero. They all tie.
    std::fill(logits.begin(), logits.end(), f32_to_bf16_rne(-90.0f));
    logits[77] = 0x0000u;
    CHECK(select_routes(logits.data(), shape, sel, scores.data(), err), "route_subnormal", err.format());
    softmax_by_lanes(logits.data(), E, by_lanes, flat);
    {
        const uint32_t sub = f32_bits(by_lanes[0]);
        const float exp64 = static_cast<float>(std::exp(-90.0));
        CHECK(sub != 0u && (sub & 0xff800000u) == 0u && ulp_diff_f32(by_lanes[0], exp64) <= 2u, "route_subnormal_premise",
              "exp(-90) must be a positive FP32 subnormal, two steps from FP64's at most");
        bool bits = f32_bits(scores[77]) == 0x3f800000u;
        for (uint32_t i = 0; i < E; ++i) bits = bits && (i == 77 || f32_bits(scores[i]) == sub);
        CHECK(bits && memcmp(scores.data(), by_lanes.data(), E * 4u) == 0, "route_subnormal_scores",
              "the winner's score must be 1.0 and every other one the subnormal exp(-90), bit for bit");
        const auto want = torch_topk_by_recursion(by_lanes.data(), E, 8);
        std::vector<uint32_t> rest(sel.expert_ids + 1, sel.expert_ids + 8);
        std::sort(rest.begin(), rest.end());
        bool ok = sel.expert_ids[0] == 77 && std::equal(want.begin(), want.end(), sel.expert_ids);
        for (uint32_t t = 0; t < 7; ++t) ok = ok && rest[t] == t;
        CHECK(ok, "route_subnormal_members", "got " + ids_text(sel.expert_ids, 8) + ", want " + ids_text(want.data(), 8));
        // 1.0 + 1e-20 is 1.0, and a subnormal divided by 1.0 is itself.
        bool weights = f32_bits(sel.score_sum) == 0x3f800000u && f32_bits(sel.weights[0]) == 0x3f800000u;
        for (uint32_t t = 1; t < 8; ++t) weights = weights && f32_bits(sel.scores[t]) == sub && f32_bits(sel.weights[t]) == sub;
        CHECK(weights, "route_subnormal_weights", "the tied routes must carry the subnormal score as their weight");
        expect_weights("route_subnormal_weights_from_scores", by_lanes.data(), E, 8);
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
        const auto ranked = torch_topk_by_recursion(s.data(), E, 8);
        float rank_order = 0.0f;
        for (uint32_t t = 0; t < 8; ++t) rank_order = rank_order + s[ranked[t]];
        CHECK(f32_bits(rank_order) == 0x3f800000u, "route_sum_tree_rank_order", "premise: rank order gives 1.0");
        CHECK(sel.expert_ids[0] == 17 && f32_bits(sel.score_sum) == 0x3f800003u, "route_sum_tree_bits",
              "score sum is not 1 + 3 * 2^-23");
        const float want_w0 = static_cast<float>(1.0 / (1.0 + 3.0 / 8388608.0));
        CHECK(f32_bits(sel.weights[0]) == f32_bits(want_w0), "route_sum_tree_weight", "weight of rank 0");
        expect_weights("route_sum_tree_weights", s.data(), E, 8);
    }

    // The weight is a division. Scores 6, 2 and six times 1, in sixteenths, add up to 0.875
    // exactly. 0.375 / 0.875 = 3/7 rounds to 0x3edb6db7. The reciprocal 8/7 rounds up, and
    // 0.375 times it lands halfway between two values and rounds to the even 0x3edb6db8.
    {
        std::vector<float> s(E, 0.0f);
        const uint32_t at[8] = {9, 201, 33, 34, 70, 100, 150, 255};
        const float sixteenths[8] = {6.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        for (uint32_t i = 0; i < 8; ++i) s[at[i]] = sixteenths[i] / 16.0f;
        CHECK(select_routes_from_scores(s.data(), shape, sel, err), "route_division", err.format());
        const float reciprocal = 1.0f / 0.875f;
        CHECK(f32_bits(0.375f * reciprocal) == 0x3edb6db8u, "route_division_premise",
              "multiplying by the rounded reciprocal must give another value than dividing");
        bool ok = sel.top_k == 8 && sel.expert_ids[0] == 9 && sel.expert_ids[1] == 201 &&
                  f32_bits(sel.score_sum) == 0x3f600000u && f32_bits(sel.weights[0]) == 0x3edb6db7u &&
                  f32_bits(sel.weights[1]) == 0x3e124925u;
        for (uint32_t t = 2; t < 8; ++t) ok = ok && f32_bits(sel.weights[t]) == 0x3d924925u;
        CHECK(ok, "route_division_bits", "weights are not 3/7, 1/7 and six times 1/14 as IEEE division rounds them");
        expect_weights("route_division_weights", s.data(), E, 8);
    }

    // The 1e-20 in the divisor. Scores 1 to 8 times 2^-70 add up to 36 * 2^-70 = 3.05e-20
    // exactly, the size of the constant: every weight is about 0.75 of score / sum.
    {
        std::vector<float> s(E, 0.0f);
        const float unit = f32_from_bits(0x1c800000u);  // 2^-70
        for (uint32_t i = 0; i < 8; ++i) s[20 + 11 * i] = unit * static_cast<float>(i + 1);
        CHECK(select_routes_from_scores(s.data(), shape, sel, err), "route_epsilon", err.format());
        const uint32_t want_bits[8] = {0x3e2b5c0bu, 0x3e15f08au, 0x3e008508u, 0x3dd6330eu,
                                       0x3dab5c0bu, 0x3d808508u, 0x3d2b5c0bu, 0x3cab5c0bu};
        bool ok = sel.top_k == 8 && f32_bits(sel.score_sum) == 0x1f100000u;
        double wsum = 0.0;
        for (uint32_t t = 0; t < 8; ++t) {
            ok = ok && sel.expert_ids[t] == 20 + 11 * (7 - t) && f32_bits(sel.weights[t]) == want_bits[t] &&
                 f32_bits(sel.weights[t]) != f32_bits(sel.scores[t] / sel.score_sum);
            wsum += static_cast<double>(sel.weights[t]);
        }
        CHECK(ok, "route_epsilon_bits", "weights of tiny scores are not score / (sum + 1e-20f): " + ids_text(sel.expert_ids, 8));
        CHECK(wsum > 0.75 && wsum < 0.76, "route_epsilon_sum", "the weights must add up to 0.753, not 1: " + std::to_string(wsum));
        expect_weights("route_epsilon_weights", s.data(), E, 8);
        // Without it, scores that are all zero would weigh 0 / 0.
        std::fill(s.begin(), s.end(), 0.0f);
        CHECK(select_routes_from_scores(s.data(), shape, sel, err), "route_zero_scores", err.format());
        const auto want = torch_topk_by_recursion(s.data(), E, 8);
        bool zero = sel.top_k == 8 && f32_bits(sel.score_sum) == 0u && std::equal(want.begin(), want.end(), sel.expert_ids);
        for (uint32_t t = 0; t < 8; ++t) zero = zero && f32_bits(sel.weights[t]) == 0u;
        CHECK(zero, "route_zero_scores_weights", "zero scores must weigh +0.0 each: " + ids_text(sel.expert_ids, 8));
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
            // A NaN would pass every maximum below unseen, so each score and each weight is
            // looked at on its own first.
            bool in_range = true;
            for (uint32_t i = 0; i < E; ++i) in_range = in_range && scores[i] >= 0.0f && scores[i] <= 1.0f;
            if (!in_range) {
                fail(tag.c_str(), "a score is outside [0, 1]");
                break;
            }
            const std::string weights_diff = route_weights_diff(sel, by_lanes.data(), E, 8);
            if (!weights_diff.empty()) {
                fail(tag.c_str(), weights_diff);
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

    // Refusals. Each one held to an empty selection starts from a full one, so an output the
    // refusal did not reset shows.
    const auto fill_selection = [&]() {
        sel.top_k = 8;
        for (uint32_t t = 0; t < 8; ++t) {
            sel.expert_ids[t] = 200 + t;
            sel.weights[t] = sel.scores[t] = 0.125f;
        }
        sel.score_sum = 1.0f;
    };
    std::fill(logits.begin(), logits.end(), 0x3f80u);
    logits[9] = 0x7f80u;
    CHECK(!select_routes(logits.data(), shape, sel, nullptr, err) && err.field == "logits", "route_reject_inf", err.format());
    logits[9] = 0xffc0u;
    CHECK(!select_routes(logits.data(), shape, sel, nullptr, err) && err.field == "logits", "route_reject_nan", err.format());
    logits[9] = 0xff80u;
    fill_selection();
    CHECK(!select_routes(logits.data(), shape, sel, nullptr, err) && err.field == "logits" && sel.top_k == 0,
          "route_reject_negative_inf", err.format());
    logits[9] = 0x3f80u;
    CHECK(!router_softmax(logits.data(), 100, scores.data(), err) && err.field == "num_experts", "route_reject_100", err.format());
    CHECK(!router_softmax(logits.data(), 2048, scores.data(), err) && err.field == "num_experts", "route_reject_2048", err.format());
    CHECK(!router_softmax(nullptr, E, scores.data(), err) && err.field == "logits", "route_reject_null", err.format());
    CHECK(!router_softmax(logits.data(), E, nullptr, err) && err.field == "logits", "route_reject_null_scores", err.format());
    fill_selection();
    CHECK(!select_routes(nullptr, shape, sel, scores.data(), err) && err.field == "logits" && sel.top_k == 0,
          "route_reject_null_logits", err.format());
    RoutedShape bad = shape;
    bad.top_k = 0;
    CHECK(!select_routes(logits.data(), bad, sel, nullptr, err) && err.field == "top_k", "route_reject_top_k_0", err.format());
    bad.top_k = 9;
    CHECK(!select_routes(logits.data(), bad, sel, nullptr, err) && err.field == "top_k", "route_reject_top_k_9", err.format());
    std::vector<float> nan_scores(E, 0.25f);
    nan_scores[3] = f32_from_bits(0x7fc00000u);
    CHECK(!select_routes_from_scores(nan_scores.data(), shape, sel, err) && err.field == "scores", "route_reject_nan_score", err.format());
    for (uint32_t inf_bits : {0x7f800000u, 0xff800000u}) {
        std::vector<float> inf_scores(E, 0.25f);
        inf_scores[E - 1] = f32_from_bits(inf_bits);
        fill_selection();
        CHECK(!select_routes_from_scores(inf_scores.data(), shape, sel, err) && err.field == "scores" && sel.top_k == 0,
              "route_reject_inf_score", err.format());
    }
    fill_selection();
    CHECK(!select_routes_from_scores(nullptr, shape, sel, err) && err.field == "scores" && sel.top_k == 0,
          "route_reject_null_direct_scores", err.format());
    {
        // Finite scores whose sum is not: eight of 3e38.
        std::vector<float> huge(E, 0.0f);
        for (uint32_t i = 0; i < 8; ++i) huge[3 * i] = 3.0e38f;
        fill_selection();
        CHECK(!select_routes_from_scores(huge.data(), shape, sel, err) && err.field == "scores" && sel.top_k == 0,
              "route_reject_sum_overflow", err.format());
    }
    bad = shape;
    bad.num_experts = 0;
    CHECK(!select_routes_from_scores(nan_scores.data(), bad, sel, err) && err.field == "num_experts",
          "route_reject_no_experts", err.format());
    bad.num_experts = 1025;
    CHECK(!select_routes_from_scores(nan_scores.data(), bad, sel, err) && err.field == "num_experts",
          "route_reject_1025_experts", err.format());
    bad.num_experts = 4;
    CHECK(!select_routes_from_scores(nan_scores.data(), bad, sel, err) && err.field == "top_k",
          "route_reject_top_k_above_experts", err.format());
    // Other sizes of the same rule: 32 experts, three routes. Expert 31 wins and experts 5 and 6
    // tie behind it; the 32-slot network hands 6 over before 5. The three scores are added as
    // (s0 + s2) + (s1 + 0).
    RoutedShape small = shape;
    small.num_experts = 32;
    small.top_k = 3;
    std::vector<uint16_t> l32(32, 0xc000u);
    l32[31] = 0x4000u;
    l32[5] = 0x3f80u;
    l32[6] = 0x3f80u;
    std::vector<float> p32(32);
    CHECK(select_routes(l32.data(), small, sel, p32.data(), err), "route_small_shape", err.format());
    softmax_by_lanes(l32.data(), 32, by_lanes, flat);
    CHECK(memcmp(p32.data(), by_lanes.data(), 32 * 4u) == 0, "route_small_shape_scores",
          "scores of a 32-expert row differ from the lane-by-lane formulation");
    {
        // The expected scores are the lane-by-lane ones at the expected experts, so neither an
        // expert id out of range nor a NaN among the returned scores is read or sorted.
        const uint32_t want_ids[3] = {31, 6, 5};
        const auto want = torch_topk_by_recursion(by_lanes.data(), 32, 3);
        CHECK(sel.top_k == 3 && sel.expert_ids[0] == 31 && sel.expert_ids[1] == 6 && sel.expert_ids[2] == 5 &&
                  std::equal(want.begin(), want.end(), sel.expert_ids),
              "route_small_shape_order", "got " + ids_text(sel.expert_ids, 3) + ", want 31 6 5");
        // Against FP64: 1, e^-1 twice and e^-4 twenty-nine times.
        const double sum64 = 1.0 + 2.0 * std::exp(-1.0) + 29.0 * std::exp(-4.0);
        const float want_scores[3] = {static_cast<float>(1.0 / sum64), static_cast<float>(std::exp(-1.0) / sum64),
                                      static_cast<float>(std::exp(-1.0) / sum64)};
        bool ok = f32_bits(sel.scores[1]) == f32_bits(sel.scores[2]);
        for (uint32_t t = 0; t < 3; ++t) {
            ok = ok && f32_bits(sel.scores[t]) == f32_bits(by_lanes[want_ids[t]]) &&
                 ulp_diff_f32(sel.scores[t], want_scores[t]) <= 8u;
        }
        CHECK(ok, "route_small_shape_route_scores", "the routes' scores are not their experts', or are far from FP64");
        const float *r = by_lanes.data();
        const float sum3 = (r[want_ids[0]] + r[want_ids[2]]) + (r[want_ids[1]] + 0.0f);
        bool weights = f32_bits(sel.score_sum) == f32_bits(sum3);
        for (uint32_t t = 0; t < 3; ++t) {
            weights = weights && f32_bits(sel.weights[t]) == f32_bits(r[want_ids[t]] / (sum3 + 1e-20f));
        }
        // The entries past top_k stay empty.
        for (uint32_t t = 3; t < 8; ++t) {
            weights = weights && sel.expert_ids[t] == 0 && f32_bits(sel.scores[t]) == 0u && f32_bits(sel.weights[t]) == 0u;
        }
        CHECK(weights, "route_small_shape_weights", "sum or weights of three routes");
        expect_weights("route_small_shape_weights_from_scores", by_lanes.data(), 32, 3);
    }
    {
        // The tie above adds the same either way. Scores 1, 1.5 * 2^-24 and 2^-24 do not: in
        // rank order 1 + 1.5 * 2^-24 rounds up and the last score carries it to 1 + 2^-22. In the
        // tree 1 + 2^-24 is halfway and stays 1.0, and the sum is 1 + 2^-23.
        std::vector<float> s(32, 0.0f);
        s[4] = 1.0f;
        s[20] = f32_from_bits(0x33c00000u);
        s[9] = f32_from_bits(0x33800000u);
        CHECK(select_routes_from_scores(s.data(), small, sel, err), "route_three_tree", err.format());
        const float rank_order = (s[4] + s[20]) + s[9];
        CHECK(f32_bits(rank_order) == 0x3f800002u, "route_three_tree_premise", "premise: rank order gives 1 + 2^-22");
        CHECK(sel.top_k == 3 && sel.expert_ids[0] == 4 && sel.expert_ids[1] == 20 && sel.expert_ids[2] == 9 &&
                  f32_bits(sel.score_sum) == 0x3f800001u,
              "route_three_tree_bits", "three routes are not added as (s0 + s2) + (s1 + 0): " + ids_text(sel.expert_ids, 3));
        expect_weights("route_three_tree_weights", s.data(), 32, 3);
    }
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

    // Several elements in one call. Each has a rounding of its own to get right, so a product
    // rounded late, an add rounded the wrong way or an element computed from another's values
    // shows. Each row: shared, routed, the gated value and the output wanted.
    {
        struct Element {
            uint16_t shared, routed, want_gated, want_out;
        };
        // `want_sig_bf16` is the host's own sigmoid of `gate`, which an anchor does not change.
        const auto expect_elements = [&](const char *name, uint16_t gate, const float *anchor, uint16_t want_sig_bf16,
                                         const std::vector<Element> &want) {
            const size_t n = want.size();
            const int32_t dim = static_cast<int32_t>(n);
            // One word past dim in the inputs too, so a loop that ran one element long would read
            // a defined value and leave its mark in the outputs' guard words below.
            std::vector<uint16_t> shared(n + 1, 0x3f80u), routed(n + 1, 0x3f80u);
            for (size_t d = 0; d < n; ++d) {
                shared[d] = want[d].shared;
                routed[d] = want[d].routed;
            }
            std::vector<uint16_t> out(n + 1, 0xeeeeu), gated(n + 1, 0xeeeeu), gated_only(n + 1, 0xeeeeu), no_out(n + 1, 0xeeeeu);
            float sig = -7.0f;
            moe_combine_ref(gate, shared.data(), routed.data(), dim, out.data(), gated.data(), &sig, anchor);
            // Without a routed input there is no output, even with a place for one.
            moe_combine_ref(gate, shared.data(), nullptr, dim, no_out.data(), gated_only.data(), nullptr, anchor);
            // And every output may be left out.
            moe_combine_ref(gate, shared.data(), routed.data(), dim, nullptr, nullptr, nullptr, anchor);
            CHECK(f32_to_bf16_rne(sig) == want_sig_bf16, name, "the sigmoid reported is not the host's own");
            for (size_t d = 0; d < n; ++d) {
                char msg[160];
                snprintf(msg, sizeof msg, "element %u (shared 0x%04x, routed 0x%04x): gated 0x%04x out 0x%04x, want 0x%04x 0x%04x",
                         static_cast<unsigned>(d), want[d].shared, want[d].routed, gated[d], out[d], want[d].want_gated,
                         want[d].want_out);
                CHECK(gated[d] == want[d].want_gated && out[d] == want[d].want_out, name, msg);
                CHECK(gated_only[d] == want[d].want_gated, name, "gated without a routed input differs");
            }
            bool kept = out[n] == 0xeeeeu && gated[n] == 0xeeeeu && gated_only[n] == 0xeeeeu;
            for (uint16_t word : no_out) kept = kept && word == 0xeeeeu;
            CHECK(kept, name, "a word past dim was written, or an output without a routed input");
        };
        // s = 0: the sigmoid is 0.5, every product in the normal range is exact, and the
        // roundings are the add's and the subnormal products'.
        expect_elements("combine_elements_half", 0x0000u, nullptr, 0x3f00u,
                        {
                            {0x3f83u, 0xbf3fu, 0x3f03u, 0xbe70u},  // 0.51171875 - 0.74609375, exact
                            {0x3c00u, 0x3f80u, 0x3b80u, 0x3f80u},  // 1 + 2^-8 is halfway: to the even 0x3f80
                            {0x3c00u, 0x3f81u, 0x3b80u, 0x3f82u},  // halfway above an odd word: up to 0x3f82
                            {0xbc00u, 0xbf80u, 0xbb80u, 0xbf80u},  // the same two below zero
                            {0xbc00u, 0xbf81u, 0xbb80u, 0xbf82u},
                            {0x0080u, 0x0000u, 0x0040u, 0x0040u},  // 2^-127: a subnormal product, exact
                            {0x0001u, 0x0000u, 0x0000u, 0x0000u},  // half a step of 2^-133: to the even zero
                            {0x0003u, 0x0000u, 0x0002u, 0x0002u},  // 1.5 steps: to the even 2
                            {0x8003u, 0x8000u, 0x8002u, 0x8002u},  // and below zero
                        });
        // s = 1: the sigmoid 0.7310586 rounds to 0x3f3b = 0.73046875 before anything is
        // multiplied. In the first row the gated value 0.74758911 rounds to 0x3f3f, the routed
        // value is its negative, and the output is +0.0. Adding the product before its rounding
        // would leave 0.00149536.
        CHECK(f32_to_bf16_rne(bf16_to_f32(0xbf3fu) + bf16_to_f32(0x3f3bu) * bf16_to_f32(0x3f83u)) == 0x3ac4u,
              "combine_elements_one_premise", "premise: the unrounded product must leave a residual of 0x3ac4");
        expect_elements("combine_elements_one", 0x3f80u, nullptr, 0x3f3bu,
                        {
                            {0x3f83u, 0xbf3fu, 0x3f3fu, 0x0000u},
                            {0x3f83u, 0x4040u, 0x3f3fu, 0x4070u},
                            {0x3c00u, 0x3f80u, 0x3bbbu, 0x3f81u},  // 1.0057068: above halfway, up
                            {0xbc00u, 0xbf80u, 0xbbbbu, 0xbf81u},
                            {0x0080u, 0x0000u, 0x005eu, 0x005eu},  // 93.5 steps of 2^-133: to the even 94
                            {0x3f81u, 0x0000u, 0x3f3cu, 0x3f3cu},  // 0.73617554: below halfway, down
                        });
        // Halfway products in the normal range need a sigmoid with more than one bit. The anchor
        // gives 0.75: times 1.0078125 it is 387/512, halfway and up to the even 0x3f42; times
        // 1.0234375 it is 393/512, halfway and down to the even 0x3f44.
        const float three_quarters = 0.75f;
        expect_elements("combine_elements_anchor", 0x0000u, &three_quarters, 0x3f00u,
                        {
                            {0x3f81u, 0x0000u, 0x3f42u, 0x3f42u},
                            {0x3f83u, 0xbf3fu, 0x3f44u, 0x3ca0u},  // 0.765625 - 0.74609375
                            {0x0080u, 0x0000u, 0x0060u, 0x0060u},  // 96 steps
                            {0x0001u, 0x0000u, 0x0001u, 0x0001u},  // 0.75 of a step: up
                            {0x0003u, 0x0000u, 0x0002u, 0x0002u},  // 2.25 steps: down
                        });
        // An anchor that is not a BF16 word is rounded before it is multiplied: 0.75 - 2^-24
        // rounds to 0.75, and times 1.0078125 that is halfway and up to 0x3f42. Multiplied as it
        // is, the product falls just below halfway, to 0x3f41.
        const float below_three_quarters = 0.75f - 0x1p-24f;
        expect_elements("combine_elements_anchor_rounded", 0x0000u, &below_three_quarters, 0x3f00u,
                        {
                            {0x3f81u, 0x0000u, 0x3f42u, 0x3f42u},
                        });
    }

    // The sigmoid over every finite BF16 gate against FP64, with the product and the add that
    // follow it. Where FP64's sigmoid is a normal FP32 value the reference's must be one too: a
    // reference that returned zero everywhere would otherwise never be compared.
    {
        const uint32_t exponent = 0x7f800000u;
        const uint16_t shared[3] = {0x3f83u, 0xc0a0u, 0x3c00u};
        const uint16_t routed[3] = {0xbf3fu, 0x4040u, 0x3f81u};
        uint32_t max_ulp = 0, outside = 0, normal = 0, not_normal = 0, subnormal = 0, zero = 0, underflow_wrong = 0;
        uint32_t chain_wrong = 0, sig_wrong = 0;
        for (uint32_t b = 0; b < 65536u; ++b) {
            const uint16_t s = static_cast<uint16_t>(b);
            if (!bf16_is_finite(s)) continue;
            uint16_t out[3] = {0xeeeeu, 0xeeeeu, 0xeeeeu}, gated[3] = {0xeeeeu, 0xeeeeu, 0xeeeeu};
            float sig = -7.0f;
            moe_combine_ref(s, shared, routed, 3, out, gated, &sig);
            if (!(sig >= 0.0f && sig <= 1.0f)) ++outside;
            // The FP32 sigmoid the reference documents, computed here. Two sigmoids within the
            // FP64 tolerance below can round to different BF16 words, so the reported one must
            // be this one bit for bit, and each value after it is rounded from this one: the
            // sigmoid, the product, the add.
            const float sig32 = 1.0f / (1.0f + std::exp(-bf16_to_f32(s)));
            if (f32_bits(sig) != f32_bits(sig32)) ++sig_wrong;
            const float sig_b = bf16_to_f32(f32_to_bf16_rne(sig32));
            for (int d = 0; d < 3; ++d) {
                const uint16_t want_gated = f32_to_bf16_rne(sig_b * bf16_to_f32(shared[d]));
                const uint16_t want_out = f32_to_bf16_rne(bf16_to_f32(routed[d]) + bf16_to_f32(want_gated));
                if (gated[d] != want_gated || out[d] != want_out) ++chain_wrong;
            }
            const float want = static_cast<float>(sigmoid_fp64(s));
            if ((f32_bits(want) & exponent) != 0u) {
                ++normal;
                if ((f32_bits(sig) & exponent) == 0u) ++not_normal;
                max_ulp = std::max(max_ulp, ulp_diff_f32(sig, want));
                continue;
            }
            // FP64's sigmoid is below FP32's normal range: every gate from -87.5 down. For -87.5,
            // -88.0 and -88.5 the reference's 1 + exp(-s) is still finite and its sigmoid an FP32
            // subnormal. From -89.0 down exp(-s) overflows, and 1 / inf is +0.0.
            if (s == 0xc2afu || s == 0xc2b0u || s == 0xc2b1u) {
                const bool is_subnormal = f32_bits(sig) != 0u && (f32_bits(sig) & 0xff800000u) == 0u;
                if (is_subnormal && ulp_diff_f32(sig, want) <= 2u) {
                    ++subnormal;
                } else {
                    ++underflow_wrong;
                }
            } else if (f32_bits(sig) == 0u) {
                ++zero;
            } else {
                ++underflow_wrong;
            }
        }
        CHECK(outside == 0, "combine_sigmoid_range", std::to_string(outside) + " sigmoids outside [0, 1]");
        CHECK(not_normal == 0 && max_ulp <= 2u, "combine_sigmoid_fp64",
              "host sigmoid is " + std::to_string(max_ulp) + " ULP from FP64, and zero or subnormal for " +
                  std::to_string(not_normal) + " gates where FP64's is normal");
        CHECK(normal == 49711u, "combine_sigmoid_compared",
              std::to_string(normal) + " gates were compared with FP64, not the 49,711 above -87.5");
        CHECK(subnormal == 3u && zero == 15566u && underflow_wrong == 0, "combine_sigmoid_underflow",
              std::to_string(subnormal) + " subnormal and " + std::to_string(zero) + " zero sigmoids, " +
                  std::to_string(underflow_wrong) + " wrong, of the 3 + 15,566 gates from -87.5 down");
        CHECK(sig_wrong == 0, "combine_sigmoid_fp32",
              std::to_string(sig_wrong) + " gates report another sigmoid than 1 / (1 + exp(-s)) in FP32");
        CHECK(chain_wrong == 0, "combine_sigmoid_chain",
              std::to_string(chain_wrong) + " elements are not the rounded sigmoid times shared, rounded, plus routed");
    }
    // The three gates of the subnormal sigmoid are the ones a device that flushes subnormals
    // rounds apart from the host. The host's word is a nonzero BF16 subnormal and the device's
    // sigmoid is zero, which the comparison counts as equal. Anchored at that zero the reference
    // gives the signed zeros the device gives; on its own it keeps the subnormal. The routed
    // values are +0.0 and -0.0, so each output is its gated value: a subnormal added in place of
    // a zero, or a zero's sign lost, shows in the output too.
    for (uint32_t bits : {0xc2afu, 0xc2b0u, 0xc2b1u}) {
        const uint16_t s = static_cast<uint16_t>(bits);
        const uint16_t shared[2] = {0x3f80u, 0xbf80u}, routed[2] = {0x0000u, 0x8000u};
        uint16_t out[2] = {0xeeeeu, 0xeeeeu}, gated[2] = {0xeeeeu, 0xeeeeu};
        uint16_t out_flushed[2] = {0xeeeeu, 0xeeeeu}, gated_flushed[2] = {0xeeeeu, 0xeeeeu};
        float sig = -7.0f, sig_flushed = -7.0f;
        const float device_zero = 0.0f;
        moe_combine_ref(s, shared, routed, 2, out, gated, &sig);
        moe_combine_ref(s, shared, routed, 2, out_flushed, gated_flushed, &sig_flushed, &device_zero);
        // The word comes from the sigmoid computed here, not from the one reported.
        const float sig32 = 1.0f / (1.0f + std::exp(-bf16_to_f32(s)));
        const uint16_t word = f32_to_bf16_rne(sig32);
        char msg[192];
        snprintf(msg, sizeof msg, "gate 0x%04x: sig 0x%08x, gated 0x%04x 0x%04x out 0x%04x 0x%04x, anchored 0x%04x 0x%04x",
                 s, f32_bits(sig), gated[0], gated[1], out[0], out[1], gated_flushed[0], gated_flushed[1]);
        CHECK(word != 0u && word < 0x0080u && f32_bits(sig) == f32_bits(sig32) && gated[0] == word &&
                  gated[1] == (word | 0x8000u) && out[0] == word && out[1] == (word | 0x8000u) &&
                  ulp_diff_f32_flushed(device_zero, sig) == 0u,
              "combine_subnormal_gate_host", msg);
        snprintf(msg, sizeof msg, "gate 0x%04x: anchored gated 0x%04x 0x%04x out 0x%04x 0x%04x", s, gated_flushed[0],
                 gated_flushed[1], out_flushed[0], out_flushed[1]);
        CHECK(gated_flushed[0] == 0x0000u && gated_flushed[1] == 0x8000u && out_flushed[0] == 0x0000u &&
                  out_flushed[1] == 0x8000u && f32_bits(sig_flushed) == f32_bits(sig32),
              "combine_subnormal_gate_anchored", msg);
    }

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

    // Every pair of ranges a dispatch must keep apart: each of the three outputs against each of
    // the three inputs, and the outputs against each other. One range of the pair stays where it
    // is. The other overlaps its last word, then its first, and is then placed right after it
    // and right before it, which is no overlap.
    {
        CombineView one = v;
        one.out_bf16 = BufferSlice{10, 1 << 20, 24576, 4096};  // all six ranges in one buffer
        CHECK(validate_combine_view(one, err), "combine_view_one_buffer", err.format());
        struct Range {
            const char *name;
            BufferSlice CombineView::*slice;
        };
        const Range outputs[3] = {{"out", &CombineView::out_bf16}, {"gated", &CombineView::gated_bf16},
                                  {"sig", &CombineView::sig_f32}};
        const Range others[5] = {{"gate", &CombineView::gate_bf16}, {"shared", &CombineView::shared_bf16},
                                 {"routed", &CombineView::routed_bf16}, {"out", &CombineView::out_bf16},
                                 {"gated", &CombineView::gated_bf16}};
        uint32_t pairs = 0;
        for (int o = 0; o < 3; ++o) {
            for (int m = 0; m < 5; ++m) {
                if (m >= 3 && m - 3 >= o) continue;  // two outputs once, the later one staying
                ++pairs;
                const BufferSlice stays = one.*(outputs[o].slice);
                const uint64_t end = stays.offset_bytes + stays.length_bytes;
                const uint64_t length = (one.*(others[m].slice)).length_bytes;
                const std::string tag = std::string("combine_") + others[m].name + "_and_" + outputs[o].name;
                const auto moved_to = [&](uint64_t offset) {
                    CombineView moved = one;
                    (moved.*(others[m].slice)).offset_bytes = offset;
                    return moved;
                };
                refused((tag + "_overlap_last_word").c_str(), moved_to(end - 2), "overlap");
                refused((tag + "_overlap_first_word").c_str(), moved_to(stays.offset_bytes - length + 2), "overlap");
                ComputeError e;
                CHECK(validate_combine_view(moved_to(end), e), (tag + "_adjacent_after").c_str(), e.format());
                CHECK(validate_combine_view(moved_to(stays.offset_bytes - length), e), (tag + "_adjacent_before").c_str(),
                      e.format());
            }
        }
        CHECK(pairs == 12, "combine_overlap_pairs", std::to_string(pairs) + " pairs were tried, not 9 + 3");
    }

    // Every output mask. The output and the gated vector may be asked for alone or together,
    // each with or without the traced sigmoid, and nothing else is a combine. A range the mask
    // leaves out is not looked at, whatever it holds; one it asks for must be there.
    {
        const uint32_t supported[6] = {kOutputBf16,
                                       kOutputGated,
                                       kOutputBf16 | kOutputGated,
                                       kOutputBf16 | kOutputAuxF32,
                                       kOutputGated | kOutputAuxF32,
                                       kOutputBf16 | kOutputGated | kOutputAuxF32};
        const BufferSlice junk[8] = {
            BufferSlice{},                                   // no buffer
            BufferSlice{10, 1 << 20, 8193, 3},               // odd offset, too short, inside the shared input
            BufferSlice{10, 1 << 20, (1 << 20) - 2, 4096},   // runs past the end of its buffer
            BufferSlice{10, 1 << 20, UINT64_MAX - 1, 4096},  // offset + length wraps
            v.gate_bf16,                                     // an input
            v.out_bf16,                                      // and each output, which a range that
            v.gated_bf16,                                    // was looked at would overlap
            v.sig_f32,
        };
        uint32_t accepted = 0;
        for (uint32_t mask = 0; mask < 64u; ++mask) {
            bool want = false;
            for (uint32_t ok_mask : supported) want = want || ok_mask == mask;
            const std::string tag = "combine_mask_" + std::to_string(mask);
            w = v;
            w.output_flags = mask;
            ComputeError e;
            const bool ok = validate_combine_view(w, e);
            CHECK(ok == want && (ok || e.field == "output_flags"), tag.c_str(),
                  ok ? std::string("the mask was accepted") : e.format());
            if (!ok) continue;
            ++accepted;
            const bool has_out = (mask & kOutputBf16) != 0, has_gated = (mask & kOutputGated) != 0;
            const bool has_sig = (mask & kOutputAuxF32) != 0;
            for (const BufferSlice &j : junk) {
                w = v;
                w.output_flags = mask;
                if (!has_out) w.routed_bf16 = w.out_bf16 = j;
                if (!has_gated) w.gated_bf16 = j;
                if (!has_sig) w.sig_f32 = j;
                CHECK(validate_combine_view(w, e), (tag + "_ignores_disabled").c_str(), e.format());
            }
            const auto missing = [&](BufferSlice CombineView::*slice, const char *field) {
                w = v;
                w.output_flags = mask;
                w.*slice = BufferSlice{};
                refused((tag + "_missing_" + field).c_str(), w, field);
            };
            // The two inputs every combine reads, whichever outputs it writes.
            missing(&CombineView::gate_bf16, "gate_bf16");
            missing(&CombineView::shared_bf16, "shared_bf16");
            if (has_out) missing(&CombineView::routed_bf16, "routed_bf16");
            if (has_out) missing(&CombineView::out_bf16, "out_bf16");
            if (has_gated) missing(&CombineView::gated_bf16, "gated_bf16");
            if (has_sig) missing(&CombineView::sig_f32, "sig_f32");
        }
        CHECK(accepted == 6, "combine_masks", std::to_string(accepted) + " of the 64 low masks were accepted, not 6");
        for (uint32_t high : {1u << 6, 1u << 16, 1u << 31}) {
            w = v;
            w.output_flags = kOutputBf16 | high;
            refused("combine_mask_high_bit", w, "output_flags");
        }
    }

    // The bounds of each range: at the last bytes of its buffer, one aligned step past them, at
    // an offset whose end wraps around 2^64, and a byte short.
    {
        struct Bound {
            const char *field;
            BufferSlice CombineView::*slice;
            uint64_t align;
        };
        const Bound bounds[6] = {{"gate_bf16", &CombineView::gate_bf16, 2},     {"shared_bf16", &CombineView::shared_bf16, 2},
                                 {"routed_bf16", &CombineView::routed_bf16, 2}, {"out_bf16", &CombineView::out_bf16, 2},
                                 {"gated_bf16", &CombineView::gated_bf16, 2},   {"sig_f32", &CombineView::sig_f32, 4}};
        for (const Bound &b : bounds) {
            const std::string tag = std::string("combine_") + b.field;
            w = v;
            BufferSlice &s = w.*(b.slice);
            s.offset_bytes = s.buffer_bytes - s.length_bytes;
            ComputeError e;
            CHECK(validate_combine_view(w, e), (tag + "_at_end").c_str(), e.format());
            s.offset_bytes += b.align;
            refused((tag + "_past_end").c_str(), w, b.field);
            s.offset_bytes = 0ull - s.length_bytes;
            refused((tag + "_wraps").c_str(), w, b.field);
            w = v;
            (w.*(b.slice)).length_bytes -= 1;
            refused((tag + "_short").c_str(), w, b.field);
        }
    }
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
        // Tiling is relative: a layout shifted as a whole would pass it. Pin both ends.
        CHECK(lay.logits_bf16 == 0 && lay.total_bytes == 262704ull, "sublayer_layout_trace_absolute",
              "the fully traced scratch does not start at 0 or is not 262,704 bytes");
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
    {
        // The shapes next to those refusals that must still be taken: the next size up from
        // Qwen4's, and the largest multiple of 512 whose GEMV grid fits 32 bits (16 threads per
        // unit of an intermediate size, 8 per unit of hidden). One step of 512 further is refused.
        // Sizes without trace, from the formula in moe_sublayer.h:
        //   (experts + 3 * shared_inter + 2 * hidden) * 2 + 16 + top_k * (3 * inter + hidden) * 2
        struct Edge {
            const char *name;
            int32_t MoeSublayerShape::*own;  // or a member of shape.routed
            int32_t RoutedShape::*routed;
            int32_t value;
            uint64_t total_bytes;
            const char *refused_field;  // of value + 512, null when that is a supported shape too
        };
        const Edge edges[] = {
            {"shared_inter_1024", &MoeSublayerShape::shared_inter, nullptr, 1024, 72208ull, nullptr},
            {"shared_inter_max", &MoeSublayerShape::shared_inter, nullptr, 268434944, 1610675728ull, "shape"},
            {"hidden_1024", nullptr, &RoutedShape::hidden, 1024, 48656ull, nullptr},
            {"hidden_max", nullptr, &RoutedShape::hidden, 536870400, 10737436176ull, "shape"},
            {"inter_1024", nullptr, &RoutedShape::inter, 1024, 93712ull, nullptr},
            {"inter_max", nullptr, &RoutedShape::inter, 268434944, 12884921872ull, "shape"},
        };
        for (const Edge &e : edges) {
            MoeSublayerShape edge = shape;
            int32_t &dim = e.own ? edge.*e.own : edge.routed.*e.routed;
            dim = e.value;
            const bool ok = moe_sublayer_layout(edge, 0, lay, err);
            CHECK(ok && lay.logits_bf16 == 0 && lay.total_bytes == e.total_bytes && (lay.total_bytes % 16ull) == 0,
                  (std::string("sublayer_layout_accepts_") + e.name).c_str(),
                  ok ? "scratch size " + std::to_string(lay.total_bytes) : err.format());
            dim = e.value + 512;
            const bool next_ok = moe_sublayer_layout(edge, 0, lay, err);
            CHECK(e.refused_field ? (!next_ok && err.field == e.refused_field) : next_ok,
                  (std::string("sublayer_layout_next_after_") + e.name).c_str(),
                  next_ok ? std::string("the next size up was accepted") : err.format());
        }
        // The router's rows: 32 to kMaxRouterExperts in steps of 32.
        const struct {
            uint32_t experts;
            bool ok;
            uint64_t total_bytes;
        } rows[] = {{0u, false, 0}, {32u, true, 68688ull}, {224u, true, 69072ull}, {288u, true, 69200ull},
                    {kMaxRouterExperts, true, 70672ull}, {kMaxRouterExperts + 32u, false, 0}};
        for (const auto &c : rows) {
            MoeSublayerShape edge = shape;
            edge.routed.num_experts = c.experts;
            const bool ok = moe_sublayer_layout(edge, 0, lay, err);
            // Without experts the routed half refuses first: top_k is more than there are.
            const char *field = c.experts == 0u ? "top_k" : "num_experts";
            CHECK(c.ok ? (ok && lay.total_bytes == c.total_bytes && lay.shared_gate_up_bf16 == c.experts * 2ull)
                       : (!ok && err.field == field),
                  ("sublayer_layout_experts_" + std::to_string(c.experts)).c_str(),
                  ok ? "scratch size " + std::to_string(lay.total_bytes) : err.format());
        }
    }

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
        // Not the slot's index in `slots`, so a view that reports the index instead shows.
        slots[i].physical_slot = 40u + i;
        slots[i].gate_up.layout = slots[i].down.layout = WeightLayout::kBf16RowMajor;
        slots[i].gate_up.weights_slice = BufferSlice{600, 1ull << 30, i * slot_bytes, 1024ull * 2048ull * 2ull};
        slots[i].down.weights_slice = BufferSlice{600, 1ull << 30, i * slot_bytes + 1024ull * 2048ull * 2ull, 2048ull * 512ull * 2ull};
    }
    const BufferSlice input{300, 8192, 4096, 4096};
    const BufferSlice scratch{400, 1 << 20, 65536, 69136};
    const BufferSlice output{500, 8192, 64, 4096};

    // A view names its bytes by buffer, offset and length: all of them, with the buffer's size.
    const auto same = [](const BufferSlice &a, const BufferSlice &b) {
        return a.buffer_id == b.buffer_id && a.buffer_bytes == b.buffer_bytes && a.offset_bytes == b.offset_bytes &&
               a.length_bytes == b.length_bytes;
    };
    const BufferSlice no_slice{};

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
    CHECK(same(rplan.view.weights, BufferSlice{700, res_bytes, 0, 1048576}) &&
              same(rplan.view.input, BufferSlice{300, 8192, 4096, 4096}) &&
              same(rplan.view.output_bf16, BufferSlice{400, 1 << 20, 65536, 512}) &&
              same(rplan.view.output_f32, no_slice) && same(rplan.view.exceptions, no_slice) &&
              rplan.view.exception_mode == ExceptionBindingMode::kNone && rplan.layout.total_bytes == 69136ull,
          "router_plan_view_slices", "the router's view does not name the weights, the input and the logits region");
    {
        // With the FP32 trace the logits before rounding go to their own region of a larger
        // scratch: 225,840 bytes, one unit of alignment less is refused.
        RouterRequest traced = rreq;
        traced.trace_flags = kMoeTraceF32;
        traced.scratch_slice.length_bytes = 225840;
        RouterPlan tplan;
        CHECK(plan_router(traced, tplan, err) && same(tplan.view.weights, BufferSlice{700, res_bytes, 0, 1048576}) &&
                  same(tplan.view.input, BufferSlice{300, 8192, 4096, 4096}) &&
                  same(tplan.view.output_bf16, BufferSlice{400, 1 << 20, 65536, 512}) &&
                  same(tplan.view.output_f32, BufferSlice{400, 1 << 20, 65536 + 208400, 1024}) &&
                  tplan.view.output_flags == (kOutputBf16 | kOutputF32) && tplan.layout.total_bytes == 225840ull,
              "router_plan_view_traced", err.format());
        traced.scratch_slice.length_bytes = 225840 - 16;
        CHECK(!plan_router(traced, tplan, err) && err.field == "scratch", "router_reject_trace_scratch_one_short",
              err.format());
    }
    // `says` is a part of the message, for refusals that share a field.
    const auto router_refused = [&](const char *name, const RouterRequest &r, const char *field,
                                    const char *says = "") {
        RouterPlan p;
        ComputeError e;
        const bool ok = plan_router(r, p, e);
        CHECK(!ok && e.field == field && e.message.find(says) != std::string::npos, name,
              ok ? std::string("request was accepted") : e.format());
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
    // One fault at a time. An offset off the 16-byte boundary that still fits the 8192-byte
    // buffer, then an aligned one that does not (the request's own 4096 ends on the last byte).
    rr = rreq;
    rr.input_slice.offset_bytes = 4088;
    router_refused("router_reject_input_align", rr, "input", "not aligned");
    rr = rreq;
    rr.input_slice.offset_bytes = 4112;
    router_refused("router_reject_input_bounds", rr, "input", "exceeds buffer size");
    rr = rreq;
    rr.scratch_slice = BufferSlice{700, res_bytes, 4096, 69136};
    router_refused("router_reject_scratch_in_weights", rr, "overlap");
    {
        // That scratch also puts the logits on the weights, which the projection's own check
        // refuses. Here only the scratch's last 16 bytes reach the weights, or the input, and
        // the logits at its start are clear of both: only the request's guard on the whole
        // scratch sees them.
        RouterPlan p;
        ReadyRouter later_router = router;
        later_router.weights.weights_slice.offset_bytes = 2097152;
        rr = rreq;
        rr.router = &later_router;
        rr.scratch_slice = BufferSlice{700, res_bytes, 2097152 - 69136, 69136};
        CHECK(plan_router(rr, p, err), "router_accept_scratch_before_weights", err.format());
        rr.scratch_slice.offset_bytes += 16;
        router_refused("router_reject_scratch_tail_on_weights", rr, "overlap", "router's weights");
        rr = rreq;
        rr.input_slice = BufferSlice{400, 1 << 20, 65536 + 69136, 4096};
        CHECK(plan_router(rr, p, err), "router_accept_input_after_scratch", err.format());
        rr.input_slice.offset_bytes -= 16;
        router_refused("router_reject_scratch_tail_on_input", rr, "overlap", "scratch overlaps the input");
    }
    rr = rreq;
    rr.trace_flags = kMoeTraceF32;
    router_refused("router_reject_trace_small_scratch", rr, "scratch");

    MoeSublayerRequest req;
    req.shape = shape;
    const uint32_t routes[8] = {255, 17, 200, 0, 128, 3, 254, 64};
    // All different and in no order, so a plan that gives a rank another rank's weight, or
    // sorts them, shows. Each has bits below BF16's precision, so a weight rounded to BF16 on
    // the way shows too. They add up to about 1.
    const float route_weights[8] = {0.1876543f, 0.0312345f, 0.2498765f, 0.0624321f,
                                    0.2187654f, 0.0156789f, 0.1405678f, 0.0937654f};
    for (uint32_t t = 0; t < 8; ++t) {
        CHECK(bf16_to_f32(f32_to_bf16_rne(route_weights[t])) != route_weights[t], "sublayer_route_weights_premise",
              "weight " + std::to_string(t) + " is a BF16 value");
        req.expert_ids[t] = routes[t];
        req.weights[t] = route_weights[t];
    }
    req.slots = slots.data();
    req.slot_count = slots.size();
    // Two kernel variants other than the control, and other than each other, so a plan that
    // drops them or hands one projection the other's shows.
    req.gate_up_variant = F11GemvVariant{F11DecodeKind::kDec4Bytes, 64u};
    req.down_variant = F11GemvVariant{F11DecodeKind::kDec4Words, 128u};
    req.shared = &shared;
    req.input_slice = input;
    req.scratch_slice = scratch;
    req.output_slice = output;

    // The scratch of the standard shape with `top_k` routes for a trace mask, region by region
    // in the documented order with literal sizes: a second statement of moe_sublayer_layout,
    // strides and absent regions included.
    static_assert(std::has_unique_object_representations<MoeSublayerLayout>::value,
                  "the layouts are compared as bytes below");
    const auto expected_layout = [](uint32_t trace, uint64_t top_k) {
        const bool f32 = (trace & kMoeTraceF32) != 0;
        const bool terms = (trace & kMoeTraceTerms) != 0;
        const bool gated = (trace & kMoeTraceGated) != 0;
        uint64_t at = 0;
        const auto place = [&at](uint64_t &offset, uint64_t bytes, bool present = true) {
            offset = present ? at : kNoScratchRegion;
            if (present) at += bytes;
        };
        MoeSublayerLayout e;
        RoutedScratchLayout &r = e.routed_layout;
        place(r.gate_up_bf16, top_k * 2048);
        place(r.mid_bf16, top_k * 1024);
        place(r.down_bf16, top_k * 4096);
        place(r.gate_up_f32, top_k * 4096, f32);
        place(r.silu_f32, top_k * 2048, f32);
        place(r.mid_f32, top_k * 2048, f32);
        place(r.down_f32, top_k * 8192, f32);
        place(r.sum_f32, 8192, f32);
        place(r.terms_bf16, top_k * 4096, terms);
        r.gate_up_bf16_stride = 2048;
        r.mid_bf16_stride = 1024;
        r.down_bf16_stride = 4096;
        r.gate_up_f32_stride = f32 ? 4096 : 0;
        r.inter_f32_stride = f32 ? 2048 : 0;
        r.down_f32_stride = f32 ? 8192 : 0;
        r.terms_bf16_stride = terms ? 4096 : 0;
        r.total_bytes = at;
        at = 0;
        place(e.logits_bf16, 512);
        place(e.shared_gate_up_bf16, 2048);
        place(e.shared_mid_bf16, 1024);
        place(e.shared_down_bf16, 4096);
        place(e.shared_gate_bf16, 16);
        place(e.routed, r.total_bytes);
        place(e.routed_sum_bf16, 4096);
        place(e.logits_f32, 1024, f32);
        place(e.shared_gate_up_f32, 4096, f32);
        place(e.shared_silu_f32, 2048, f32);
        place(e.shared_mid_f32, 2048, f32);
        place(e.shared_down_f32, 8192, f32);
        place(e.shared_gate_f32, 16, f32);
        place(e.sig_f32, 16, f32);
        place(e.gated_bf16, 4096, gated);
        e.total_bytes = at;
        return e;
    };
    // The router under every trace mask: the whole layout it plans, its view on the request's
    // weights and input, and its logits where that layout puts them. A router that read only
    // part of the mask would put the FP32 logits on another region.
    for (uint32_t trace = 0; trace < 8u; ++trace) {
        const MoeSublayerLayout e = expected_layout(trace, 8);
        const bool f32 = (trace & kMoeTraceF32) != 0;
        const std::string name = "router_plan_trace_" + std::to_string(trace);
        RouterRequest traced = rreq;
        traced.trace_flags = trace;
        traced.scratch_slice.length_bytes = e.total_bytes;
        RouterPlan tplan;
        const bool ok = plan_router(traced, tplan, err);
        const ProjectionView &v = tplan.view;
        CHECK(ok && memcmp(&tplan.layout, &e, sizeof(e)) == 0 && v.rows == 256 && v.k == 2048 &&
                  v.layout == WeightLayout::kBf16RowMajor && same(v.weights, BufferSlice{700, res_bytes, 0, 1048576}) &&
                  same(v.input, input) && same(v.output_bf16, BufferSlice{400, 1 << 20, 65536 + e.logits_bf16, 512}) &&
                  same(v.output_f32, f32 ? BufferSlice{400, 1 << 20, 65536 + e.logits_f32, 1024} : no_slice) &&
                  v.output_flags == (kOutputBf16 | (f32 ? static_cast<uint32_t>(kOutputF32) : 0u)) &&
                  v.exception_mode == ExceptionBindingMode::kNone && same(v.exceptions, no_slice),
              name.c_str(), ok ? std::string("the router's layout or view") : err.format());
        traced.scratch_slice.length_bytes = e.total_bytes - 16;
        CHECK(!plan_router(traced, tplan, err) && err.field == "scratch", (name + "_one_short").c_str(),
              "a scratch 16 bytes short was accepted");
    }
    // Every view of a plan of the standard shape against its request and expected_layout: the
    // buffer, offset and length of each slice, the flags, each rank's expert, slot and weight,
    // and what one dispatch hands to the next. A part or an output the request leaves out must
    // stay empty. Returns the names of what differs, empty when nothing does.
    const auto plan_faults = [&](const MoeSublayerRequest &q, const MoeSublayerPlan &p) {
        std::string faults;
        const auto want = [&faults](bool ok, const std::string &what) {
            if (!ok) faults += (faults.empty() ? "" : ", ") + what;
        };
        const bool f32 = (q.trace_flags & kMoeTraceF32) != 0;
        const bool terms = (q.trace_flags & kMoeTraceTerms) != 0;
        const bool gated = (q.trace_flags & kMoeTraceGated) != 0;
        const bool do_shared = (q.parts & kMoePartShared) != 0;
        const bool do_routed = (q.parts & kMoePartRouted) != 0;
        const bool do_combine = (q.parts & kMoePartCombine) != 0;
        const bool do_gated = (q.parts & kMoePartGated) != 0;
        const uint32_t top_k = q.shape.routed.top_k;
        const MoeSublayerLayout e = expected_layout(q.trace_flags, top_k);
        const RoutedScratchLayout &rl = e.routed_layout;
        // `length` bytes of the request's scratch, `rel` bytes into it, when the region exists.
        const auto in = [&](uint64_t rel, uint64_t length, bool present = true) {
            return present ? BufferSlice{q.scratch_slice.buffer_id, q.scratch_slice.buffer_bytes,
                                         q.scratch_slice.offset_bytes + rel, length}
                           : BufferSlice{};
        };
        // A view of a part, or a rank, the plan leaves out: every member as a fresh view has it.
        const auto unused = [&](const ProjectionView &v) {
            return v.route_rank == 0 && v.expert_id == 0 && v.physical_slot == 0 && v.rows == 0 && v.k == 0 &&
                   v.layout == WeightLayout::kBf16RowMajor && same(v.weights, no_slice) &&
                   v.exception_mode == ExceptionBindingMode::kNone && same(v.exceptions, no_slice) &&
                   v.exception_base == 0 && v.exception_length == 0 && same(v.input, no_slice) &&
                   v.input_stride_elems == 0 && same(v.output_bf16, no_slice) && same(v.output_f32, no_slice) &&
                   v.output_stride_elems == 0 && v.output_flags == kOutputBf16;
        };
        const auto unused_swiglu = [&](const SwiGluView &v) {
            return v.inter == 0 && same(v.gate_up_bf16, no_slice) && same(v.mid_bf16, no_slice) &&
                   same(v.mid_f32, no_slice) && same(v.silu_f32, no_slice) && v.output_flags == kOutputBf16 &&
                   v.count == 1 && v.gate_up_stride_elems == 0 && v.mid_stride_elems == 0;
        };
        // A rank's view takes its slot's exception binding when the slot is F11, and none when
        // it is BF16.
        const auto exceptions_of = [&](const ProjectionView &v, const ReadyProjection &src) {
            const bool f11 = src.layout == WeightLayout::kF11K;
            return v.exception_mode == (f11 ? src.exception_mode : ExceptionBindingMode::kNone) &&
                   same(v.exceptions, f11 ? src.exceptions_slice : no_slice) &&
                   v.exception_base == (f11 ? src.exception_base : 0u) &&
                   v.exception_length == (f11 ? src.exception_length : 0u);
        };
        const uint32_t proj_flags = kOutputBf16 | (f32 ? static_cast<uint32_t>(kOutputF32) : 0u);
        const uint32_t swiglu_flags = kOutputBf16 | (f32 ? kOutputF32 | kOutputAuxF32 : 0u);
        uint32_t dispatches = 0;
        std::vector<BufferSlice> writes;

        want(memcmp(&p.layout, &e, sizeof(e)) == 0, "layout");

        const SharedExpertPlan &sp = p.shared;
        if (do_shared) {
            dispatches += 4u;
            want(sp.gate_up.rows == 1024 && sp.gate_up.k == 2048 && sp.gate_up.layout == WeightLayout::kBf16RowMajor &&
                     same(sp.gate_up.weights, q.shared->gate_up.weights_slice) &&
                     same(sp.gate_up.input, q.input_slice) &&
                     same(sp.gate_up.output_bf16, in(e.shared_gate_up_bf16, 2048)) &&
                     same(sp.gate_up.output_f32, in(e.shared_gate_up_f32, 4096, f32)) &&
                     sp.gate_up.output_flags == proj_flags,
                 "shared gate_up");
            want(sp.swiglu.inter == 512 && sp.swiglu.count == 1 &&
                     same(sp.swiglu.gate_up_bf16, in(e.shared_gate_up_bf16, 2048)) &&
                     same(sp.swiglu.mid_bf16, in(e.shared_mid_bf16, 1024)) &&
                     same(sp.swiglu.mid_f32, in(e.shared_mid_f32, 2048, f32)) &&
                     same(sp.swiglu.silu_f32, in(e.shared_silu_f32, 2048, f32)) &&
                     sp.swiglu.output_flags == swiglu_flags,
                 "shared SwiGLU");
            want(sp.down.rows == 2048 && sp.down.k == 512 && sp.down.layout == WeightLayout::kBf16RowMajor &&
                     same(sp.down.weights, q.shared->down.weights_slice) &&
                     same(sp.down.input, in(e.shared_mid_bf16, 1024)) &&
                     same(sp.down.output_bf16, in(e.shared_down_bf16, 4096)) &&
                     same(sp.down.output_f32, in(e.shared_down_f32, 8192, f32)) && sp.down.output_flags == proj_flags,
                 "shared down");
            want(sp.gate_row.rows == 4 && sp.gate_row.k == 2048 && sp.gate_row.layout == WeightLayout::kBf16RowMajor &&
                     same(sp.gate_row.weights, q.shared->gate_row.weights_slice) &&
                     same(sp.gate_row.input, q.input_slice) &&
                     same(sp.gate_row.output_bf16, in(e.shared_gate_bf16, 8)) &&
                     same(sp.gate_row.output_f32, in(e.shared_gate_f32, 16, f32)) &&
                     sp.gate_row.output_flags == proj_flags,
                 "shared gate row");
            // The SwiGLU reads what gate/up wrote, down reads what the SwiGLU wrote.
            want(same(sp.swiglu.gate_up_bf16, sp.gate_up.output_bf16) && same(sp.down.input, sp.swiglu.mid_bf16),
                 "shared chain");
            for (const BufferSlice *s : {&sp.gate_up.output_bf16, &sp.gate_up.output_f32, &sp.swiglu.mid_bf16,
                                         &sp.swiglu.mid_f32, &sp.swiglu.silu_f32, &sp.down.output_bf16,
                                         &sp.down.output_f32, &sp.gate_row.output_bf16, &sp.gate_row.output_f32}) {
                writes.push_back(*s);
            }
        } else {
            want(unused(sp.gate_up) && unused(sp.down) && unused(sp.gate_row) && unused_swiglu(sp.swiglu),
                 "shared expert left out");
        }

        const RoutedExpertsPlan &rp = p.routed;
        const RoutedExpertsRequest &rq = p.routed_request;
        if (do_routed) {
            dispatches += 2u * top_k + 2u;
            const uint64_t at = e.routed;
            want(rq.shape.hidden == 2048 && rq.shape.inter == 512 && rq.shape.num_experts == 256u &&
                     rq.shape.top_k == top_k && rq.slots == q.slots && rq.slot_count == q.slot_count &&
                     same(rq.input_slice, q.input_slice) && same(rq.scratch_slice, in(at, rl.total_bytes)) &&
                     same(rq.output_slice, in(e.routed_sum_bf16, 4096)) &&
                     rq.trace_flags == (q.trace_flags & (kMoeTraceF32 | kMoeTraceTerms)) &&
                     rq.gate_up_variant.decode == q.gate_up_variant.decode &&
                     rq.gate_up_variant.stage_words == q.gate_up_variant.stage_words &&
                     rq.down_variant.decode == q.down_variant.decode &&
                     rq.down_variant.stage_words == q.down_variant.stage_words &&
                     rp.dispatches == 2u * top_k + 2u && memcmp(&rp.layout, &rl, sizeof(rl)) == 0,
                 "routed request");
            for (uint32_t t = 0; t < kMaxRoutedExperts; ++t) {
                const ProjectionView &gu = rp.gate_up[t];
                const ProjectionView &dn = rp.down[t];
                bool ok = rq.expert_ids[t] == q.expert_ids[t] && f32_bits(rq.weights[t]) == f32_bits(q.weights[t]);
                if (t >= top_k) {
                    ok = ok && unused(gu) && unused(dn) && f32_bits(rp.sum.weights[t]) == 0u;
                    want(ok, "unused rank " + std::to_string(t));
                    continue;
                }
                size_t index = q.slot_count;
                for (size_t i = 0; i < q.slot_count; ++i) {
                    if (q.slots[i].expert_id == q.expert_ids[t]) index = i;
                }
                if (index == q.slot_count) {
                    want(false, "rank " + std::to_string(t) + " has no slot");
                    continue;
                }
                const ReadyExpertSlot &slot = q.slots[index];
                ok = ok && rp.slot_index[t] == index && f32_bits(rp.sum.weights[t]) == f32_bits(q.weights[t]);
                ok = ok && gu.route_rank == t && gu.expert_id == q.expert_ids[t] &&
                     gu.physical_slot == slot.physical_slot && gu.rows == 1024 && gu.k == 2048 &&
                     gu.layout == slot.gate_up.layout && same(gu.weights, slot.gate_up.weights_slice) &&
                     exceptions_of(gu, slot.gate_up) && same(gu.input, q.input_slice) &&
                     same(gu.output_bf16, in(at + rl.gate_up_bf16 + t * 2048ull, 2048)) &&
                     same(gu.output_f32, in(at + rl.gate_up_f32 + t * 4096ull, 4096, f32)) &&
                     gu.output_flags == proj_flags;
                ok = ok && dn.route_rank == t && dn.expert_id == q.expert_ids[t] &&
                     dn.physical_slot == slot.physical_slot && dn.rows == 2048 && dn.k == 512 &&
                     dn.layout == slot.down.layout && same(dn.weights, slot.down.weights_slice) &&
                     exceptions_of(dn, slot.down) && same(dn.input, in(at + rl.mid_bf16 + t * 1024ull, 1024)) &&
                     same(dn.output_bf16, in(at + rl.down_bf16 + t * 4096ull, 4096)) &&
                     same(dn.output_f32, in(at + rl.down_f32 + t * 8192ull, 8192, f32)) &&
                     dn.output_flags == proj_flags;
                want(ok, "rank " + std::to_string(t));
                for (const BufferSlice *s : {&gu.output_bf16, &gu.output_f32, &dn.output_bf16, &dn.output_f32}) {
                    writes.push_back(*s);
                }
            }
            // One SwiGLU over all ranks: rank t's gate/up and mid are where its projections
            // write and read, a stride apart.
            want(rp.swiglu.inter == 512 && rp.swiglu.count == top_k &&
                     same(rp.swiglu.gate_up_bf16, in(at + rl.gate_up_bf16, top_k * 2048ull)) &&
                     rp.swiglu.gate_up_stride_elems == 1024 &&
                     same(rp.swiglu.mid_bf16, in(at + rl.mid_bf16, top_k * 1024ull)) &&
                     rp.swiglu.mid_stride_elems == 512 &&
                     same(rp.swiglu.mid_f32, in(at + rl.mid_f32, top_k * 2048ull, f32)) &&
                     same(rp.swiglu.silu_f32, in(at + rl.silu_f32, top_k * 2048ull, f32)) &&
                     rp.swiglu.output_flags == swiglu_flags,
                 "routed SwiGLU");
            want(rp.sum.dim == 2048 && rp.sum.count == top_k &&
                     same(rp.sum.inputs_bf16, in(at + rl.down_bf16, top_k * 4096ull)) &&
                     rp.sum.input_stride_elems == 2048 && same(rp.sum.sum_bf16, in(e.routed_sum_bf16, 4096)) &&
                     same(rp.sum.sum_f32, in(at + rl.sum_f32, 8192, f32)) &&
                     same(rp.sum.terms_bf16, in(at + rl.terms_bf16, top_k * 4096ull, terms)) &&
                     rp.sum.terms_stride_elems == (terms ? 2048u : 0u) &&
                     rp.sum.output_flags == (kOutputBf16 | (f32 ? static_cast<uint32_t>(kOutputF32) : 0u) |
                                             (terms ? static_cast<uint32_t>(kOutputTerms) : 0u)),
                 "weighted sum");
            for (const BufferSlice *s : {&rp.swiglu.mid_bf16, &rp.swiglu.mid_f32, &rp.swiglu.silu_f32,
                                         &rp.sum.sum_bf16, &rp.sum.sum_f32, &rp.sum.terms_bf16}) {
                writes.push_back(*s);
            }
        } else {
            // Every rank, every view and every trace slice of the routed half, and its whole
            // request, as fresh ones have them.
            const RoutedScratchLayout no_layout{};
            const RoutedExpertsRequest no_request{};
            bool left_out = rp.dispatches == 0 && memcmp(&rp.layout, &no_layout, sizeof(no_layout)) == 0 &&
                            unused_swiglu(rp.swiglu) && rp.sum.dim == 0 && rp.sum.count == 0 &&
                            same(rp.sum.inputs_bf16, no_slice) && rp.sum.input_stride_elems == 0 &&
                            same(rp.sum.sum_bf16, no_slice) && same(rp.sum.sum_f32, no_slice) &&
                            same(rp.sum.terms_bf16, no_slice) && rp.sum.terms_stride_elems == 0 &&
                            rp.sum.output_flags == kOutputBf16;
            for (uint32_t t = 0; t < kMaxRoutedExperts; ++t) {
                left_out = left_out && unused(rp.gate_up[t]) && unused(rp.down[t]) && rp.slot_index[t] == 0 &&
                           f32_bits(rp.sum.weights[t]) == 0u && rq.expert_ids[t] == 0 && f32_bits(rq.weights[t]) == 0u;
            }
            left_out = left_out && rq.shape.hidden == no_request.shape.hidden &&
                       rq.shape.inter == no_request.shape.inter && rq.shape.num_experts == no_request.shape.num_experts &&
                       rq.shape.top_k == no_request.shape.top_k && rq.slots == nullptr && rq.slot_count == 0 &&
                       rq.input == nullptr && same(rq.input_slice, no_slice) && rq.scratch == nullptr &&
                       same(rq.scratch_slice, no_slice) && rq.output == nullptr && same(rq.output_slice, no_slice) &&
                       rq.gate_up_variant.decode == no_request.gate_up_variant.decode &&
                       rq.gate_up_variant.stage_words == no_request.gate_up_variant.stage_words &&
                       rq.down_variant.decode == no_request.down_variant.decode &&
                       rq.down_variant.stage_words == no_request.down_variant.stage_words && rq.trace_flags == 0;
            want(left_out, "routed half left out");
        }

        const CombineView &cv = p.combine;
        if (do_combine || do_gated) {
            dispatches += 1u;
            want(cv.dim == 2048 && same(cv.gate_bf16, in(e.shared_gate_bf16, 2)) &&
                     same(cv.shared_bf16, in(e.shared_down_bf16, 4096)) &&
                     same(cv.routed_bf16, in(e.routed_sum_bf16, 4096, do_combine)) &&
                     same(cv.out_bf16, do_combine ? q.output_slice : no_slice) &&
                     same(cv.gated_bf16, in(e.gated_bf16, 4096, gated)) && same(cv.sig_f32, in(e.sig_f32, 4, f32)) &&
                     cv.output_flags == ((do_combine ? static_cast<uint32_t>(kOutputBf16) : 0u) |
                                         (gated ? static_cast<uint32_t>(kOutputGated) : 0u) |
                                         (f32 ? static_cast<uint32_t>(kOutputAuxF32) : 0u)),
                 "combine");
            // It reads s from the start of the gate row's output, the shared expert's down
            // output and the routed sum.
            if (do_shared) {
                want(cv.gate_bf16.buffer_id == sp.gate_row.output_bf16.buffer_id &&
                         cv.gate_bf16.offset_bytes == sp.gate_row.output_bf16.offset_bytes &&
                         same(cv.shared_bf16, sp.down.output_bf16),
                     "shared expert to combine");
            }
            if (do_routed && do_combine) want(same(cv.routed_bf16, rp.sum.sum_bf16), "routed sum to combine");
            for (const BufferSlice *s : {&cv.out_bf16, &cv.gated_bf16, &cv.sig_f32}) writes.push_back(*s);
        } else {
            want(cv.dim == 0 && same(cv.gate_bf16, no_slice) && same(cv.shared_bf16, no_slice) &&
                     same(cv.routed_bf16, no_slice) && same(cv.out_bf16, no_slice) &&
                     same(cv.gated_bf16, no_slice) && same(cv.sig_f32, no_slice),
                 "combine left out");
        }
        want(p.dispatches == dispatches, "dispatch count");

        // No two outputs of the request share a byte, and each is in the scratch or is the output.
        const auto end = [](const BufferSlice &s) { return s.offset_bytes + s.length_bytes; };
        for (size_t i = 0; i < writes.size(); ++i) {
            const BufferSlice &a = writes[i];
            if (a.buffer_id == kInvalidBufferId) continue;
            const bool placed = (do_combine && same(a, q.output_slice)) ||
                                (a.buffer_id == q.scratch_slice.buffer_id &&
                                 a.offset_bytes >= q.scratch_slice.offset_bytes && end(a) <= end(q.scratch_slice) &&
                                 end(a) - q.scratch_slice.offset_bytes <= e.total_bytes);
            want(placed && a.length_bytes != 0, "write " + std::to_string(i) + " is outside the scratch");
            for (size_t j = 0; j < i; ++j) {
                const BufferSlice &b = writes[j];
                want(!(a.buffer_id == b.buffer_id && a.offset_bytes < end(b) && b.offset_bytes < end(a)),
                     "writes " + std::to_string(j) + " and " + std::to_string(i) + " overlap");
            }
        }
        return faults;
    };

    MoeSublayerPlan plan;
    CHECK(plan_moe_sublayer(req, plan, err), "sublayer_plan_ok", err.format());
    CHECK(plan.dispatches == 23, "sublayer_plan_dispatches", "expected 4 + 18 + 1 dispatches");
    CHECK(plan_faults(req, plan).empty(), "sublayer_plan_views", plan_faults(req, plan));
    {
        // Rank by rank in literal numbers: the expert, its index in `slots` and where the caller
        // keeps it, its two matrices in buffer 600, its weight, and where its vectors go.
        const size_t route_slot[8] = {2, 3, 0, 4, 7, 1, 9, 5};
        const uint64_t routed_at = 65536ull + 7696ull;
        for (uint32_t t = 0; t < 8; ++t) {
            const ProjectionView &gu = plan.routed.gate_up[t];
            const ProjectionView &dn = plan.routed.down[t];
            const uint64_t slot_at = route_slot[t] * slot_bytes;
            const bool ok =
                plan.routed.slot_index[t] == route_slot[t] && gu.route_rank == t && dn.route_rank == t &&
                gu.expert_id == routes[t] && dn.expert_id == routes[t] && gu.physical_slot == 40u + route_slot[t] &&
                dn.physical_slot == 40u + route_slot[t] &&
                same(gu.weights, BufferSlice{600, 1ull << 30, slot_at, 4194304}) &&
                same(dn.weights, BufferSlice{600, 1ull << 30, slot_at + 4194304, 2097152}) &&
                same(gu.input, BufferSlice{300, 8192, 4096, 4096}) &&
                same(gu.output_bf16, BufferSlice{400, 1 << 20, routed_at + t * 2048ull, 2048}) &&
                same(dn.input, BufferSlice{400, 1 << 20, routed_at + 16384ull + t * 1024ull, 1024}) &&
                same(dn.output_bf16, BufferSlice{400, 1 << 20, routed_at + 24576ull + t * 4096ull, 4096}) &&
                f32_bits(plan.routed.sum.weights[t]) == f32_bits(route_weights[t]);
            CHECK(ok, "sublayer_plan_rank",
                  "rank " + std::to_string(t) + ": expert " + std::to_string(gu.expert_id) + " in slot " +
                      std::to_string(gu.physical_slot) + ", weight bits " +
                      std::to_string(f32_bits(plan.routed.sum.weights[t])) + ", gate/up output at " +
                      std::to_string(gu.output_bf16.offset_bytes));
        }
        CHECK(same(plan.routed.swiglu.gate_up_bf16, BufferSlice{400, 1 << 20, routed_at, 16384}) &&
                  same(plan.routed.swiglu.mid_bf16, BufferSlice{400, 1 << 20, routed_at + 16384, 8192}) &&
                  same(plan.routed.sum.inputs_bf16, BufferSlice{400, 1 << 20, routed_at + 24576, 32768}) &&
                  same(plan.routed.sum.sum_bf16, BufferSlice{400, 1 << 20, 65536 + 65040, 4096}) &&
                  plan.routed.sum.count == 8 && plan.routed.swiglu.count == 8,
              "sublayer_plan_routed_spans", "the SwiGLU and the sum do not span the eight ranks' vectors");
        // The shared expert's chain and the combine the same way: each consumer names the
        // buffer, offset and length its producer wrote.
        const SharedExpertPlan &sh = plan.shared;
        const BufferSlice gate_up_out{400, 1 << 20, 65536 + 512, 2048};
        const BufferSlice mid{400, 1 << 20, 65536 + 2560, 1024};
        const BufferSlice down_out{400, 1 << 20, 65536 + 3584, 4096};
        CHECK(same(sh.gate_up.weights, BufferSlice{700, res_bytes, 1048576, 4194304}) &&
                  same(sh.gate_up.input, BufferSlice{300, 8192, 4096, 4096}) &&
                  same(sh.gate_up.output_bf16, gate_up_out) && same(sh.swiglu.gate_up_bf16, gate_up_out) &&
                  same(sh.swiglu.mid_bf16, mid) && same(sh.down.input, mid) &&
                  same(sh.down.weights, BufferSlice{700, res_bytes, 5242880, 2097152}) &&
                  same(sh.down.output_bf16, down_out) &&
                  same(sh.gate_row.weights, BufferSlice{700, res_bytes, 7340032, 16384}) &&
                  same(sh.gate_row.input, BufferSlice{300, 8192, 4096, 4096}) &&
                  same(sh.gate_row.output_bf16, BufferSlice{400, 1 << 20, 65536 + 7680, 8}),
              "sublayer_plan_shared_slices", "the shared expert's dispatches are not chained through the scratch");
        CHECK(same(plan.combine.gate_bf16, BufferSlice{400, 1 << 20, 65536 + 7680, 2}) &&
                  same(plan.combine.shared_bf16, down_out) &&
                  same(plan.combine.routed_bf16, BufferSlice{400, 1 << 20, 65536 + 65040, 4096}) &&
                  same(plan.combine.out_bf16, BufferSlice{500, 8192, 64, 4096}) &&
                  same(plan.combine.gated_bf16, no_slice) && same(plan.combine.sig_f32, no_slice),
              "sublayer_plan_combine_slices", "the combine does not read the gate, the shared output and the sum");
    }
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
    {
        // A selected slot in the F11 layout, expert 255 at rank 0. Each of its projections has an
        // exception binding of its own, in another mode, and each view must take its own as it
        // is; the request's two kernel variants go to the routed request unchanged.
        std::vector<ReadyExpertSlot> f11_slots = slots;
        ReadyExpertSlot &f = f11_slots[2];
        f.gate_up.layout = f.down.layout = WeightLayout::kF11K;
        f.gate_up.weights_slice.length_bytes = f11::expert_block_bytes(1024, 2048);
        f.down.weights_slice.length_bytes = f11::expert_block_bytes(2048, 512);
        f.gate_up.exception_mode = ExceptionBindingMode::kGlobalList;
        f.gate_up.exceptions_slice = BufferSlice{650, 1ull << 20, 0, 8192};
        f.gate_up.exception_base = 1024;
        f.gate_up.exception_length = 4096;
        f.down.exception_mode = ExceptionBindingMode::kBoundedWindow;
        f.down.exceptions_slice = BufferSlice{650, 1ull << 20, 16384, 4096};
        f.down.exception_base = 8192;
        f.down.exception_length = 2048;
        MoeSublayerRequest fr = req;
        fr.slots = f11_slots.data();
        MoeSublayerPlan fplan;
        const bool ok = plan_moe_sublayer(fr, fplan, err);
        CHECK(ok, "sublayer_plan_f11_slot", err.format());
        if (ok) CHECK(plan_faults(fr, fplan).empty(), "sublayer_plan_f11_slot_views", plan_faults(fr, fplan));
        const ProjectionView &gu = fplan.routed.gate_up[0];
        const ProjectionView &dn = fplan.routed.down[0];
        CHECK(ok && gu.expert_id == 255 && gu.layout == WeightLayout::kF11K && dn.layout == WeightLayout::kF11K &&
                  gu.exception_mode == ExceptionBindingMode::kGlobalList &&
                  same(gu.exceptions, BufferSlice{650, 1ull << 20, 0, 8192}) && gu.exception_base == 1024 &&
                  gu.exception_length == 4096 && dn.exception_mode == ExceptionBindingMode::kBoundedWindow &&
                  same(dn.exceptions, BufferSlice{650, 1ull << 20, 16384, 4096}) && dn.exception_base == 8192 &&
                  dn.exception_length == 2048 && fplan.routed.gate_up[1].layout == WeightLayout::kBf16RowMajor &&
                  fplan.routed.gate_up[1].exception_mode == ExceptionBindingMode::kNone &&
                  fplan.routed_request.gate_up_variant.decode == F11DecodeKind::kDec4Bytes &&
                  fplan.routed_request.gate_up_variant.stage_words == 64u &&
                  fplan.routed_request.down_variant.decode == F11DecodeKind::kDec4Words &&
                  fplan.routed_request.down_variant.stage_words == 128u,
              "sublayer_plan_f11_slot_bindings", "the F11 slot's exception bindings or the kernel variants");
    }
    {
        // The check real_sublayer.h makes of every run's plan (routed_plan_fault): the kernels the
        // run asked for, and each rank's projections from its expert's slot, in the run's layout,
        // with that slot's exception binding. Every slot in F11 with a range of the list of its
        // own, as the real run binds them, and one plan made by the planner.
        using fixtures::routed_plan_fault;
        std::vector<ReadyExpertSlot> f11_slots = slots;
        for (uint32_t i = 0; i < f11_slots.size(); ++i) {
            ReadyExpertSlot &f = f11_slots[i];
            f.gate_up.layout = f.down.layout = WeightLayout::kF11K;
            f.gate_up.weights_slice.length_bytes = f11::expert_block_bytes(1024, 2048);
            f.down.weights_slice.length_bytes = f11::expert_block_bytes(2048, 512);
            f.gate_up.exception_mode = f.down.exception_mode = ExceptionBindingMode::kGlobalList;
            f.gate_up.exceptions_slice = f.down.exceptions_slice = BufferSlice{650, 1ull << 20, 0, 1ull << 20};
            f.gate_up.exception_base = 8192ull * i;
            f.gate_up.exception_length = 4096;
            f.down.exception_base = 8192ull * i + 4096;
            f.down.exception_length = 2048;
        }
        MoeSublayerRequest fr = req;
        fr.slots = f11_slots.data();
        MoeSublayerPlan fplan, bplan;
        const bool planned = plan_moe_sublayer(fr, fplan, err);
        CHECK(planned, "real_plan_check_f11_plan", err.format());
        CHECK(plan_moe_sublayer(req, bplan, err), "real_plan_check_bf16_plan", err.format());
        RouteSelection sel;
        sel.top_k = 8;
        for (uint32_t t = 0; t < 8; ++t) {
            sel.expert_ids[t] = req.expert_ids[t];
            sel.weights[t] = req.weights[t];
        }
        const F11GemvVariant gu = req.gate_up_variant, dn = req.down_variant;
        std::string fault = routed_plan_fault(fplan, sel, f11_slots, WeightLayout::kF11K, gu, dn);
        CHECK(planned && fault.empty(), "real_plan_check_f11_holds", fault);
        fault = routed_plan_fault(bplan, sel, slots, WeightLayout::kBf16RowMajor, gu, dn);
        CHECK(fault.empty(), "real_plan_check_bf16_holds", fault);
        // A BF16 run takes no F11 kernel: the variants it was given say nothing.
        fault = routed_plan_fault(bplan, sel, slots, WeightLayout::kBf16RowMajor, kF11ControlVariant, kF11ControlVariant);
        CHECK(fault.empty(), "real_plan_check_bf16_variants_unused", fault);
        // One fault at a time, each in a copy of the planner's own plan.
        struct Fault {
            const char *name;
            void (*apply)(MoeSublayerPlan &);
            const char *says;
        };
        const Fault faults[] = {
            {"real_plan_check_gate_up_control", [](MoeSublayerPlan &p) { p.routed_request.gate_up_variant = kF11ControlVariant; },
             "the run asked for"},
            {"real_plan_check_down_control", [](MoeSublayerPlan &p) { p.routed_request.down_variant = kF11ControlVariant; },
             "the run asked for"},
            {"real_plan_check_down_stage_words", [](MoeSublayerPlan &p) { p.routed_request.down_variant.stage_words = 0u; },
             "the run asked for"},
            {"real_plan_check_exception_base", [](MoeSublayerPlan &p) { p.routed.gate_up[3].exception_base += 16u; },
             "rank 3 (expert 0) gate/up binds exceptions"},
            {"real_plan_check_exception_length", [](MoeSublayerPlan &p) { p.routed.down[6].exception_length = 0u; },
             "rank 6 (expert 254) down binds exceptions"},
            {"real_plan_check_exception_list", [](MoeSublayerPlan &p) { p.routed.down[5].exceptions.length_bytes -= 16u; },
             "rank 5 (expert 3) down binds exceptions"},
            {"real_plan_check_exception_mode",
             [](MoeSublayerPlan &p) { p.routed.down[2].exception_mode = ExceptionBindingMode::kBoundedWindow; },
             "rank 2 (expert 200) down binds its exceptions as bounded_window"},
            {"real_plan_check_expert", [](MoeSublayerPlan &p) { p.routed.gate_up[1].expert_id = 42u; },
             "rank 1 (expert 17) gate/up reads expert 42"},
            {"real_plan_check_physical_slot", [](MoeSublayerPlan &p) { p.routed.down[4].physical_slot += 1u; },
             "rank 4 (expert 128) down reads physical slot 48, its slot is 47"},
            {"real_plan_check_weights_offset", [](MoeSublayerPlan &p) { p.routed.gate_up[0].weights.offset_bytes += 64u; },
             "rank 0 (expert 255) gate/up reads weights"},
            {"real_plan_check_weights_other_slot",
             [](MoeSublayerPlan &p) { p.routed.down[1].weights = p.routed.down[2].weights; },
             "rank 1 (expert 17) down reads weights"},
            {"real_plan_check_layout", [](MoeSublayerPlan &p) { p.routed.down[7].layout = WeightLayout::kBf16RowMajor; },
             "rank 7 (expert 64) down is not in the layout"},
            {"real_plan_check_top_k", [](MoeSublayerPlan &p) { p.routed_request.shape.top_k = 7u; }, "the plan routes 7"},
        };
        for (const Fault &f : faults) {
            MoeSublayerPlan broken = fplan;
            f.apply(broken);
            fault = routed_plan_fault(broken, sel, f11_slots, WeightLayout::kF11K, gu, dn);
            CHECK(fault.find(f.says) != std::string::npos, f.name, fault.empty() ? std::string("no fault") : fault);
        }
        MoeSublayerPlan bound = bplan;
        bound.routed.gate_up[0].exception_mode = ExceptionBindingMode::kGlobalList;
        fault = routed_plan_fault(bound, sel, slots, WeightLayout::kBf16RowMajor, gu, dn);
        CHECK(fault.find("binds its exceptions as global_list, not none") != std::string::npos,
              "real_plan_check_bf16_exceptions", fault.empty() ? std::string("no fault") : fault);
        // The run's slots in another layout than the plan's, and a route without a slot.
        fault = routed_plan_fault(bplan, sel, slots, WeightLayout::kF11K, gu, dn);
        CHECK(fault.find("not in the layout") != std::string::npos, "real_plan_check_run_layout",
              fault.empty() ? std::string("no fault") : fault);
        std::vector<ReadyExpertSlot> fewer(f11_slots.begin(), f11_slots.begin() + 2);
        fault = routed_plan_fault(fplan, sel, fewer, WeightLayout::kF11K, gu, dn);
        CHECK(fault.find("has no slot") != std::string::npos, "real_plan_check_no_slot",
              fault.empty() ? std::string("no fault") : fault);
    }

    // The parts on their own. The shared expert's request carries nothing of the routed half:
    // no routes (all eight ids are 0, which a routed request refuses), no slots, no output.
    MoeSublayerRequest part;
    part.shape = shape;
    part.parts = kMoePartShared;
    part.shared = &shared;
    part.input_slice = input;
    part.scratch_slice = scratch;
    CHECK(plan_moe_sublayer(part, plan, err) && plan.dispatches == 4 && plan.routed.dispatches == 0 &&
              plan.combine.dim == 0,
          "sublayer_plan_shared_only", err.format());
    CHECK(plan_faults(part, plan).empty(), "sublayer_plan_shared_only_views", plan_faults(part, plan));
    part = req;
    part.output_slice = BufferSlice{};
    part.parts = kMoePartRouted;
    part.shared = nullptr;
    CHECK(plan_moe_sublayer(part, plan, err) && plan.dispatches == 18 && plan.shared.gate_up.rows == 0,
          "sublayer_plan_routed_only", err.format());
    CHECK(plan_faults(part, plan).empty(), "sublayer_plan_routed_only_views", plan_faults(part, plan));
    part = req;
    part.parts = kMoePartRouted | kMoePartCombine;
    part.shared = nullptr;
    CHECK(plan_moe_sublayer(part, plan, err) && plan.dispatches == 19, "sublayer_plan_routed_combine", err.format());
    CHECK(plan_faults(part, plan).empty(), "sublayer_plan_routed_combine_views", plan_faults(part, plan));
    // The combine reads the gate value and the shared expert's output an earlier submission
    // left in the scratch, and the routed sum this one writes.
    CHECK(plan.combine.dim == 2048 && same(plan.combine.gate_bf16, BufferSlice{400, 1 << 20, 65536 + 7680, 2}) &&
              same(plan.combine.shared_bf16, BufferSlice{400, 1 << 20, 65536 + 3584, 4096}) &&
              same(plan.combine.routed_bf16, BufferSlice{400, 1 << 20, 65536 + 65040, 4096}) &&
              same(plan.combine.routed_bf16, plan.routed.sum.sum_bf16) &&
              same(plan.combine.out_bf16, BufferSlice{500, 8192, 64, 4096}) &&
              plan.combine.output_flags == kOutputBf16 && plan.shared.gate_row.rows == 0,
          "sublayer_plan_routed_combine_inputs", "the combine of a routed-plus-combine request reads other slices");
    part = req;
    part.parts = kMoePartShared | kMoePartGated;
    part.trace_flags = kMoeTraceGated;
    part.scratch_slice.length_bytes = 69136 + 4096;
    part.output_slice = BufferSlice{};
    CHECK(plan_moe_sublayer(part, plan, err) && plan.dispatches == 5 && plan.combine.output_flags == kOutputGated &&
              plan.combine.gated_bf16.offset_bytes == 65536 + 69136,
          "sublayer_plan_gated", err.format());
    CHECK(plan_faults(part, plan).empty(), "sublayer_plan_gated_views", plan_faults(part, plan));
    CHECK(same(plan.combine.gate_bf16, BufferSlice{400, 1 << 20, 65536 + 7680, 2}) &&
              same(plan.combine.shared_bf16, BufferSlice{400, 1 << 20, 65536 + 3584, 4096}) &&
              same(plan.combine.gated_bf16, BufferSlice{400, 1 << 20, 65536 + 69136, 4096}) &&
              same(plan.combine.routed_bf16, no_slice) && same(plan.combine.out_bf16, no_slice),
          "sublayer_plan_gated_slices", "the gated part names a routed input or an output it does not have");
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
    {
        // Where each trace output of the full trace goes, in literal offsets of the 262,704-byte
        // scratch (the routed experts' 229,376 bytes start at 7696).
        const auto at = [](uint64_t rel, uint64_t length) { return BufferSlice{400, 1 << 20, 65536 + rel, length}; };
        const SharedExpertPlan &sh = plan.shared;
        const RoutedExpertsPlan &rp = plan.routed;
        CHECK(same(sh.gate_up.output_f32, at(242192, 4096)) && same(sh.swiglu.silu_f32, at(246288, 2048)) &&
                  same(sh.swiglu.mid_f32, at(248336, 2048)) && same(sh.down.output_f32, at(250384, 8192)) &&
                  same(sh.gate_row.output_f32, at(258576, 16)) && sh.down.output_flags == (kOutputBf16 | kOutputF32) &&
                  sh.gate_row.output_flags == (kOutputBf16 | kOutputF32),
              "sublayer_plan_traced_shared", "the shared expert's FP32 outputs");
        bool ranks = true;
        for (uint32_t t = 0; t < 8; ++t) {
            ranks = ranks && same(rp.gate_up[t].output_f32, at(7696 + 57344 + t * 4096ull, 4096)) &&
                    same(rp.down[t].output_f32, at(7696 + 122880 + t * 8192ull, 8192)) &&
                    rp.gate_up[t].output_flags == (kOutputBf16 | kOutputF32) &&
                    rp.down[t].output_flags == (kOutputBf16 | kOutputF32);
        }
        CHECK(ranks && same(rp.swiglu.silu_f32, at(7696 + 90112, 16384)) &&
                  same(rp.swiglu.mid_f32, at(7696 + 106496, 16384)) &&
                  rp.swiglu.output_flags == (kOutputBf16 | kOutputF32 | kOutputAuxF32) &&
                  same(rp.sum.sum_f32, at(7696 + 188416, 8192)) && same(rp.sum.terms_bf16, at(7696 + 196608, 32768)) &&
                  rp.sum.terms_stride_elems == 2048 && same(rp.sum.sum_bf16, at(237072, 4096)),
              "sublayer_plan_traced_routed", "the routed experts' trace outputs");
        CHECK(same(plan.combine.routed_bf16, at(237072, 4096)) && same(plan.combine.sig_f32, at(258592, 4)) &&
                  same(plan.combine.gated_bf16, at(258608, 4096)) &&
                  same(plan.combine.out_bf16, BufferSlice{500, 8192, 64, 4096}),
              "sublayer_plan_traced_combine", "the combine's trace outputs");
    }
    {
        // Each trace mask on its own and with the others, for every combination of the four
        // parts: the scratch size of the mask to the byte, every view of the plan, and a scratch
        // one unit of alignment short refused. The gated part writes the gated trace's region,
        // so without that trace every combination with it is refused.
        const uint64_t scratch_bytes[8] = {69136, 225840, 101904, 258608, 73232, 229936, 106000, 262704};
        for (uint32_t trace = 0; trace < 8u; ++trace) {
            for (uint32_t parts = 1; parts < 16u; ++parts) {
                const std::string name =
                    "sublayer_plan_trace_" + std::to_string(trace) + "_parts_" + std::to_string(parts);
                part = req;
                part.parts = parts;
                part.trace_flags = trace;
                part.scratch_slice.length_bytes = scratch_bytes[trace];
                const bool ok = plan_moe_sublayer(part, plan, err);
                if ((parts & kMoePartGated) != 0 && (trace & kMoeTraceGated) == 0) {
                    CHECK(!ok && err.field == "parts", name.c_str(),
                          ok ? std::string("the gated part was planned without its region") : err.format());
                    continue;
                }
                CHECK(ok && plan.layout.total_bytes == scratch_bytes[trace], name.c_str(),
                      ok ? "scratch size " + std::to_string(plan.layout.total_bytes) : err.format());
                if (ok) CHECK(plan_faults(part, plan).empty(), name.c_str(), plan_faults(part, plan));
                part.scratch_slice.length_bytes = scratch_bytes[trace] - 16;
                CHECK(!plan_moe_sublayer(part, plan, err) && err.field == "scratch", name.c_str(),
                      "a scratch 16 bytes short was accepted");
            }
        }
    }

    // `says` is a part of the message, for refusals that share a field.
    const auto refused = [&](const char *name, const MoeSublayerRequest &r, const char *field,
                             const char *says = "") {
        MoeSublayerPlan p;
        ComputeError e;
        const bool ok = plan_moe_sublayer(r, p, e);
        CHECK(!ok && e.field == field && e.message.find(says) != std::string::npos, name,
              ok ? std::string("request was accepted") : e.format());
    };
    const auto accepted = [&](const char *name, const MoeSublayerRequest &r) {
        MoeSublayerPlan p;
        ComputeError e;
        CHECK(plan_moe_sublayer(r, p, e), name, e.format());
    };
    MoeSublayerRequest r = req;
    r.parts = 0;
    refused("sublayer_reject_no_parts", r, "parts");
    r = req;
    r.parts = 16u;
    refused("sublayer_reject_unknown_part", r, "parts");
    // An unknown bit beside every known part: dropping it would leave a request that plans, so
    // only an explicit refusal of the bit gets here.
    for (const uint32_t unknown : {16u, 1u << 31}) {
        r = req;
        r.parts = kMoePartsAll | unknown;
        refused("sublayer_reject_unknown_part_beside_known", r, "parts");
        r.parts = kMoePartsAll | kMoePartGated | unknown;
        r.trace_flags = kMoeTraceGated;
        r.scratch_slice.length_bytes = 69136 + 4096;
        refused("sublayer_reject_unknown_part_beside_all", r, "parts");
    }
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
    {
        // Each of the three matrices on its own, in the full request and in the shared expert's
        // staged one: every other layout, then a slice one word short, then one that ends a word
        // past its buffer. The refusal names the matrix.
        const struct {
            ReadyProjection ReadySharedExpert::*matrix;
            const char *layout_says;
            const char *view_says;
        } matrices[] = {{&ReadySharedExpert::gate_up, "gate/up weights", "shared gate_up: "},
                        {&ReadySharedExpert::down, "down weights", "shared down: "},
                        {&ReadySharedExpert::gate_row, "gate row", "shared gate row: "}};
        for (const auto &m : matrices) {
            for (const uint32_t parts : {static_cast<uint32_t>(kMoePartsAll), static_cast<uint32_t>(kMoePartShared)}) {
                ReadySharedExpert bad;
                r = req;
                r.parts = parts;
                r.shared = &bad;
                for (const WeightLayout layout : {WeightLayout::kF11K, WeightLayout::kF11W, WeightLayout::kF11KTail}) {
                    bad = shared;
                    (bad.*m.matrix).layout = layout;
                    refused("sublayer_reject_shared_matrix_layout", r, "shared", m.layout_says);
                }
                bad = shared;
                (bad.*m.matrix).weights_slice.length_bytes -= 2;
                refused("sublayer_reject_shared_matrix_short", r, "weights", m.view_says);
                bad = shared;
                (bad.*m.matrix).weights_slice.buffer_bytes =
                    (bad.*m.matrix).weights_slice.offset_bytes + (bad.*m.matrix).weights_slice.length_bytes - 2;
                refused("sublayer_reject_shared_matrix_bounds", r, "weights", m.view_says);
                bad = shared;
                accepted("sublayer_accept_shared_matrices", r);
            }
        }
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
    {
        // A request without the shared part still keeps a shared expert it is given clear of
        // what it writes, and every request keeps a router it is given clear: the routed and
        // combine submission of the three-submission layout writes the output, and a lone gated
        // part the scratch, after the shared expert ran and before the next token's router.
        // Without them in the request, the same ranges plan: keeping them apart is the caller's.
        const struct {
            const char *name;
            uint32_t parts;
            bool writes_output;
        } partial[] = {{"routed_combine", kMoePartRouted | kMoePartCombine, true},
                       {"combine", kMoePartCombine, true},
                       {"routed", kMoePartRouted, false},
                       {"gated", kMoePartGated, false},
                       {"all", kMoePartsAll, true}};
        const BufferSlice in_shared{700, res_bytes, 5242880 + 64, 4096};
        const BufferSlice in_router{700, res_bytes, 64, 4096};
        for (const auto &p : partial) {
            const std::string tag = std::string("sublayer_partial_") + p.name;
            MoeSublayerRequest base = req;
            base.parts = p.parts;
            base.trace_flags = kMoeTraceGated;
            base.scratch_slice.length_bytes = 69136 + 4096;
            if (!p.writes_output) base.output_slice = BufferSlice{};
            r = base;
            r.router = &router;
            accepted((tag + "_with_router_and_shared").c_str(), r);
            // What the request writes, moved onto one of them.
            for (const bool onto_router : {false, true}) {
                const std::string onto = tag + (onto_router ? "_onto_router" : "_onto_shared");
                const BufferSlice &target = onto_router ? in_router : in_shared;
                r = base;
                r.router = &router;
                if (p.writes_output) {
                    r.output_slice = target;
                } else {
                    r.scratch_slice = BufferSlice{700, res_bytes, target.offset_bytes, 69136 + 4096};
                }
                refused((onto + "_refused").c_str(), r, "overlap", onto_router ? "router" : "shared expert");
                if (onto_router) {
                    r.router = nullptr;
                } else if ((p.parts & kMoePartShared) == 0) {
                    r.shared = nullptr;
                } else {
                    continue;  // the shared part needs its expert
                }
                accepted((onto + "_not_given").c_str(), r);
            }
            // A router or a shared expert whose slice is not valid would protect nothing.
            ReadyRouter bad_router = router;
            bad_router.weights.weights_slice.buffer_id = kInvalidBufferId;
            r = base;
            r.router = &bad_router;
            refused((tag + "_bad_router_slice").c_str(), r, "router");
            if ((p.parts & kMoePartShared) == 0) {
                ReadySharedExpert bad_shared = shared;
                bad_shared.down.weights_slice.length_bytes = 0;
                r = base;
                r.shared = &bad_shared;
                refused((tag + "_bad_shared_slice").c_str(), r, "shared");
            }
        }
        // The router ends where the shared gate/up weights start, at 1,048,576: an output may end
        // where the router does not reach and start where it ends, and a word into it is refused.
        r = req;
        r.parts = kMoePartRouted | kMoePartCombine;
        r.router = &router;
        r.shared = nullptr;
        r.output_slice = BufferSlice{700, res_bytes, 1048576, 4096};
        accepted("sublayer_partial_output_after_router", r);
        r.output_slice.offset_bytes -= 2;
        refused("sublayer_partial_output_on_last_router_word", r, "overlap", "router");
        r.output_slice.offset_bytes = 0;
        refused("sublayer_partial_output_on_first_router_word", r, "overlap", "router");
    }
    r = req;
    r.output_slice = BufferSlice{600, 1ull << 30, 2 * slot_bytes + 128, 4096};  // expert 255, rank 0
    refused("sublayer_reject_output_in_slot", r, "overlap");
    r = req;
    r.scratch_slice = BufferSlice{600, 1ull << 30, 9 * slot_bytes + 4096, 69136};  // expert 254's slot, routed
    refused("sublayer_reject_scratch_in_slot", r, "overlap");
    r = req;
    r.output_slice = BufferSlice{600, 1ull << 30, 8 * slot_bytes + 128, 4096};  // expert 42's slot, unselected
    refused("sublayer_reject_output_in_unselected_slot", r, "overlap");
    {
        // Those refusals are about bytes, not about buffers: in the same buffer, a range that only
        // touches the protected one is taken, and one that reaches a single word (for the
        // scratch, one unit of alignment) into it is not.
        const uint64_t slots_end = 10 * slot_bytes;  // the end of expert 254's slot, the tenth
        r = req;
        r.output_slice = BufferSlice{600, 1ull << 30, slots_end, 4096};
        accepted("sublayer_accept_output_after_slots", r);
        r.output_slice.offset_bytes = slots_end - 2;
        refused("sublayer_reject_output_on_last_slot_word", r, "overlap", "expert 254");
        r = req;
        r.scratch_slice = BufferSlice{600, 1ull << 30, slots_end, 69136};
        accepted("sublayer_accept_scratch_after_slots", r);
        r.scratch_slice.offset_bytes = slots_end - 16;
        refused("sublayer_reject_scratch_on_last_slot_bytes", r, "overlap", "expert 254");
        r = req;
        r.parts = kMoePartShared;
        r.output_slice = BufferSlice{};
        r.scratch_slice = BufferSlice{600, 1ull << 30, slots_end, 69136};
        accepted("sublayer_shared_only_scratch_after_slots", r);
        r.scratch_slice.offset_bytes = slots_end - 16;
        refused("sublayer_shared_only_scratch_on_last_slot_bytes", r, "overlap", "expert 254");

        // The input, in buffer 300 from 4096 to its end.
        r = req;
        r.output_slice = BufferSlice{300, 8192, 0, 4096};
        accepted("sublayer_accept_output_before_input", r);
        r.output_slice.offset_bytes = 2;
        refused("sublayer_reject_output_on_first_input_word", r, "overlap");
        // The scratch, 69,136 bytes of buffer 400 from 65536.
        r = req;
        r.output_slice = BufferSlice{400, 1 << 20, 65536 - 4096, 4096};
        accepted("sublayer_accept_output_before_scratch", r);
        r.output_slice.offset_bytes += 2;
        refused("sublayer_reject_output_on_first_scratch_word", r, "overlap");
        r.output_slice.offset_bytes = 65536 + 69136;
        accepted("sublayer_accept_output_after_scratch", r);
        r.output_slice.offset_bytes -= 2;
        refused("sublayer_reject_output_on_last_scratch_word", r, "overlap");
        r = req;
        r.input_slice = BufferSlice{400, 1 << 20, 65536 + 69136, 4096};
        accepted("sublayer_accept_input_after_scratch", r);
        r.input_slice.offset_bytes -= 16;
        refused("sublayer_reject_input_on_last_scratch_bytes", r, "overlap");
        r.input_slice.offset_bytes = 65536 - 4096;
        accepted("sublayer_accept_input_before_scratch", r);
        // The shared expert's weights end with the gate row, 16,384 bytes of buffer 700 from 7340032.
        r = req;
        r.output_slice = BufferSlice{700, res_bytes, 7340032 + 16384, 4096};
        accepted("sublayer_accept_output_after_shared", r);
        r.output_slice.offset_bytes -= 2;
        refused("sublayer_reject_output_on_last_shared_word", r, "overlap", "shared expert");
        // Each of the three matrices on its own, moved apart so that a range reaching one reaches
        // no other: the scratch and the output may end where it starts or start where it ends,
        // and one word into it (for the scratch, one unit of alignment) is refused. The
        // scratch's first and last bytes hold the router's logits and the routed sum, which no
        // shared dispatch writes, so only the request's own guard sees them.
        ReadySharedExpert apart = shared;
        apart.down.weights_slice.offset_bytes = 8388608;
        apart.gate_row.weights_slice.offset_bytes = 12582912;
        const struct {
            const char *name;
            ReadyProjection ReadySharedExpert::*matrix;
        } apart_matrices[] = {{"gate_up", &ReadySharedExpert::gate_up},
                              {"down", &ReadySharedExpert::down},
                              {"gate_row", &ReadySharedExpert::gate_row}};
        for (const auto &m : apart_matrices) {
            const BufferSlice &ws = (apart.*m.matrix).weights_slice;
            const uint64_t first = ws.offset_bytes, last = ws.offset_bytes + ws.length_bytes;
            const std::string tag = std::string("sublayer_shared_") + m.name;
            r = req;
            r.shared = &apart;
            accepted((tag + "_apart").c_str(), r);
            r.scratch_slice = BufferSlice{700, res_bytes, first - 69136, 69136};
            accepted((tag + "_scratch_before").c_str(), r);
            r.scratch_slice.offset_bytes += 16;
            refused((tag + "_scratch_on_first_bytes").c_str(), r, "overlap", "shared expert");
            r.scratch_slice.offset_bytes = last;
            accepted((tag + "_scratch_after").c_str(), r);
            r.scratch_slice.offset_bytes -= 16;
            refused((tag + "_scratch_on_last_bytes").c_str(), r, "overlap", "shared expert");
            r = req;
            r.shared = &apart;
            r.output_slice = BufferSlice{700, res_bytes, first - 4096, 4096};
            accepted((tag + "_output_before").c_str(), r);
            r.output_slice.offset_bytes += 2;
            refused((tag + "_output_on_first_word").c_str(), r, "overlap", "shared expert");
            r.output_slice.offset_bytes = last;
            accepted((tag + "_output_after").c_str(), r);
            r.output_slice.offset_bytes -= 2;
            refused((tag + "_output_on_last_word").c_str(), r, "overlap", "shared expert");
        }

        // A slot that is not routed, moved away from the others: the range it left is free, the
        // one it has now is protected to its first and last word.
        std::vector<ReadyExpertSlot> moved = slots;
        moved[8].gate_up.weights_slice.offset_bytes = 20 * slot_bytes;
        moved[8].down.weights_slice.offset_bytes = 20 * slot_bytes + 1024ull * 2048ull * 2ull;
        r = req;
        r.slots = moved.data();
        r.slot_count = moved.size();
        r.output_slice = BufferSlice{600, 1ull << 30, 8 * slot_bytes + 128, 4096};
        accepted("sublayer_accept_output_where_slot_was", r);
        r.output_slice.offset_bytes = 20 * slot_bytes - 4096;
        accepted("sublayer_accept_output_before_unselected_slot", r);
        r.output_slice.offset_bytes += 2;
        refused("sublayer_reject_output_on_first_unselected_word", r, "overlap", "expert 42");
        r.output_slice.offset_bytes = 21 * slot_bytes;
        accepted("sublayer_accept_output_after_unselected_slot", r);
        r.output_slice.offset_bytes -= 2;
        refused("sublayer_reject_output_on_last_unselected_word", r, "overlap", "expert 42");
        r.parts = kMoePartShared;
        r.output_slice = BufferSlice{};
        r.scratch_slice = BufferSlice{600, 1ull << 30, 8 * slot_bytes + 4096, 69136};
        accepted("sublayer_shared_only_scratch_where_slot_was", r);
        r.scratch_slice.offset_bytes = 21 * slot_bytes;
        accepted("sublayer_shared_only_scratch_after_unselected_slot", r);
        r.scratch_slice.offset_bytes -= 16;
        refused("sublayer_shared_only_scratch_on_last_unselected_bytes", r, "overlap", "expert 42");
        r = req;
    }
    // The input's two faults one at a time, as for the router.
    r = req;
    r.input_slice.offset_bytes = 4088;
    refused("sublayer_reject_input_align", r, "input", "not aligned");
    r = req;
    r.input_slice.offset_bytes = 4112;
    refused("sublayer_reject_input_bounds", r, "input", "exceeds buffer size");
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
        // Expert 42's slot, not routed, with one projection in the F11 layout and its exceptions
        // 65,536 bytes of buffer 650 from 4096. For each projection, in the full request and in
        // staged ones that route nothing, with and without the output: the output may touch the
        // exceptions on either side and the scratch may start where they end, and a word (for
        // the scratch, one unit of alignment) into them is refused. Without its exception slice
        // the slot is refused.
        const struct {
            const char *name;
            ReadyProjection ReadyExpertSlot::*projection;
        } projections[] = {{"gate_up", &ReadyExpertSlot::gate_up}, {"down", &ReadyExpertSlot::down}};
        const uint32_t exc_parts[] = {static_cast<uint32_t>(kMoePartsAll), static_cast<uint32_t>(kMoePartShared),
                                      static_cast<uint32_t>(kMoePartShared | kMoePartCombine)};
        const uint64_t exc_end = 4096 + 65536;
        for (const auto &pr : projections) {
            std::vector<ReadyExpertSlot> f11_exc_slots = slots;
            ReadyProjection &f11_proj = f11_exc_slots[8].*pr.projection;
            f11_proj.layout = WeightLayout::kF11K;
            f11_proj.exceptions_slice = BufferSlice{650, 1ull << 20, 4096, 65536};
            for (const uint32_t parts : exc_parts) {
                const std::string tag =
                    std::string("sublayer_unselected_exc_") + pr.name + "_parts_" + std::to_string(parts);
                r = req;
                r.parts = parts;
                r.slots = f11_exc_slots.data();
                r.slot_count = f11_exc_slots.size();
                if ((parts & kMoePartCombine) != 0) {
                    r.output_slice = BufferSlice{650, 1ull << 20, 8192, 4096};
                    refused((tag + "_output_inside").c_str(), r, "overlap", "expert 42");
                    r.output_slice.offset_bytes = 0;
                    accepted((tag + "_output_before").c_str(), r);
                    r.output_slice.offset_bytes = 2;
                    refused((tag + "_output_on_first_word").c_str(), r, "overlap", "expert 42");
                    r.output_slice.offset_bytes = exc_end;
                    accepted((tag + "_output_after").c_str(), r);
                    r.output_slice.offset_bytes -= 2;
                    refused((tag + "_output_on_last_word").c_str(), r, "overlap", "expert 42");
                    r.output_slice = output;
                } else {
                    r.output_slice = BufferSlice{};
                }
                r.scratch_slice = BufferSlice{650, 1ull << 20, exc_end, 69136};
                accepted((tag + "_scratch_after").c_str(), r);
                r.scratch_slice.offset_bytes -= 16;
                refused((tag + "_scratch_on_last_bytes").c_str(), r, "overlap", "expert 42");
                r.scratch_slice = scratch;
                f11_proj.exceptions_slice = BufferSlice{};
                refused((tag + "_no_exceptions").c_str(), r, "slots");
                f11_proj.exceptions_slice = BufferSlice{650, 1ull << 20, 4096, 65536};
            }
        }
        r = req;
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
        // At every rank another expert and another weight than the request has, the weights in
        // no order.
        sel.expert_ids[t] = slot_ids[t];
        sel.weights[t] = route_weights[7 - t];
    }
    // All eight entries of two sets of routes, the weights bit for bit.
    const auto routes_equal = [](const uint32_t *ids, const float *weights, const uint32_t *want_ids,
                                 const float *want_weights) {
        for (uint32_t t = 0; t < kMaxRoutedExperts; ++t) {
            if (ids[t] != want_ids[t] || f32_bits(weights[t]) != f32_bits(want_weights[t])) return false;
        }
        return true;
    };
    // Everything of a request but its routes.
    const auto same_request = [&](const MoeSublayerRequest &a, const MoeSublayerRequest &b) {
        return a.shape.routed.hidden == b.shape.routed.hidden && a.shape.routed.inter == b.shape.routed.inter &&
               a.shape.routed.num_experts == b.shape.routed.num_experts &&
               a.shape.routed.top_k == b.shape.routed.top_k && a.shape.shared_inter == b.shape.shared_inter &&
               a.parts == b.parts && a.slots == b.slots && a.slot_count == b.slot_count &&
               a.gate_up_variant.decode == b.gate_up_variant.decode &&
               a.gate_up_variant.stage_words == b.gate_up_variant.stage_words &&
               a.down_variant.decode == b.down_variant.decode &&
               a.down_variant.stage_words == b.down_variant.stage_words && a.shared == b.shared &&
               a.input == b.input && same(a.input_slice, b.input_slice) && a.scratch == b.scratch &&
               same(a.scratch_slice, b.scratch_slice) && a.output == b.output &&
               same(a.output_slice, b.output_slice) && a.trace_flags == b.trace_flags;
    };
    // The routes a plan encodes against the selection its request was given: every rank the
    // selection has, and nothing in the ranks it does not have.
    const auto plan_routes = [&](const MoeSublayerPlan &p, const RouteSelection &s) {
        bool ok = p.routed.sum.count == s.top_k && p.routed.swiglu.count == s.top_k &&
                  p.routed.dispatches == 2u * s.top_k + 2u;
        for (uint32_t t = 0; t < kMaxRoutedExperts; ++t) {
            const ProjectionView &gu = p.routed.gate_up[t];
            const ProjectionView &dn = p.routed.down[t];
            if (t < s.top_k) {
                ok = ok && gu.route_rank == t && dn.route_rank == t && gu.expert_id == s.expert_ids[t] &&
                     dn.expert_id == s.expert_ids[t] &&
                     f32_bits(p.routed.sum.weights[t]) == f32_bits(s.weights[t]) &&
                     p.routed_request.expert_ids[t] == s.expert_ids[t] &&
                     f32_bits(p.routed_request.weights[t]) == f32_bits(s.weights[t]);
            } else {
                ok = ok && gu.rows == 0 && dn.rows == 0 && f32_bits(p.routed.sum.weights[t]) == 0u;
            }
        }
        return ok;
    };
    r = req;
    CHECK(set_routes(r, sel, err) && plan_moe_sublayer(r, plan, err) && plan.routed.gate_up[4].expert_id == 0 &&
              f32_bits(plan.routed.sum.weights[7]) == f32_bits(route_weights[0]),
          "sublayer_set_routes", err.format());
    // plan_faults reads the request's slots, so a request set_routes changed in anything but its
    // routes ends the case here.
    if (!(routes_equal(r.expert_ids, r.weights, sel.expert_ids, sel.weights) && same_request(r, req))) {
        fail("sublayer_set_routes_request", "the request does not hold the selection's eight routes and nothing else new");
        return;
    }
    CHECK(plan_routes(plan, sel) && plan.dispatches == 23 && plan_faults(r, plan).empty(),
          "sublayer_set_routes_planned", "the plan does not route the selection: " + plan_faults(r, plan));
    {
        // A selection made for another top_k is refused whole. Taking it would drop its last
        // route with the weights still normalized over all of them, or, the other way round,
        // route expert 0 with weight 0 from the selection's unused entry. The request stays as
        // it was: its routes, its shape with the top_k it had, and everything else.
        const auto unchanged = [&](const MoeSublayerRequest &a, const MoeSublayerRequest &before) {
            return routes_equal(a.expert_ids, a.weights, before.expert_ids, before.weights) &&
                   same_request(a, before);
        };
        r = req;
        r.shape.routed.top_k = 7;
        const MoeSublayerRequest before_seven = r;
        CHECK(!set_routes(r, sel, err) && err.field == "top_k" && unchanged(r, before_seven) &&
                  r.shape.routed.top_k == 7 && err.message.find("has 8 routes") != std::string::npos &&
                  err.message.find("takes 7") != std::string::npos,
              "sublayer_set_routes_8_into_7", err.format());
        RouteSelection seven = sel;
        seven.top_k = 7;
        seven.expert_ids[7] = 0;
        seven.weights[7] = 0.0f;
        r = req;
        CHECK(!set_routes(r, seven, err) && err.field == "top_k" && unchanged(r, req) && r.shape.routed.top_k == 8 &&
                  err.message.find("has 7 routes") != std::string::npos &&
                  err.message.find("takes 8") != std::string::npos,
              "sublayer_set_routes_7_into_8", err.format());
        r.shape.routed.top_k = 7;
        CHECK(set_routes(r, seven, err) && plan_moe_sublayer(r, plan, err) && plan.routed.sum.count == 7,
              "sublayer_set_routes_7_into_7", err.format());
        // Seven routes: the eighth entry of the request is the selection's unused one (expert 0
        // again, which eight routes would refuse as a duplicate), and the plan has seven ranks
        // on a scratch one rank smaller.
        if (!(routes_equal(r.expert_ids, r.weights, seven.expert_ids, seven.weights) && same_request(r, before_seven))) {
            fail("sublayer_set_routes_7_request", "the request does not hold the seven routes and nothing else new");
            return;
        }
        CHECK(plan_routes(plan, seven) && plan.dispatches == 21 && plan.layout.total_bytes == 61968ull &&
                  plan_faults(r, plan).empty(),
              "sublayer_set_routes_7_planned", "the plan does not route the selection: " + plan_faults(r, plan));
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
    const uint32_t unloaded = 5;
    const auto scenarios = fixtures::sublayer_scenarios(loaded, unloaded, 777ull);
    const auto experts = fixtures::make_routed_experts(hidden, shape.routed.inter, loaded, 778ull, 0.03);
    const auto x = fixtures::make_sublayer_input(hidden, 779ull);
    CHECK(x[fixtures::kBoostColumn] == 0x3f80u, "fixture_input_boost_column", "the boost column must hold 1.0");

    const fixtures::SharedExpertWeights shared = fixtures::make_shared_expert(hidden, shape.shared_inter, -3.0f, 780ull);
    const auto router = fixtures::make_router(hidden, 256, scenarios[0].rows, fixtures::kUnloadedBoost, 781ull);

    // Staging: the merge and the padding.
    LayerResidents res;
    const LayerResidentSources src{router.data(), shared.gate.data(), shared.up.data(), shared.down.data(),
                                   shared.gate_row.data()};
    // The GEMVs below read whole matrices from the staged ones, so a refusal, or staged matrices
    // of other sizes than the shape's, end the case here.
    if (!assemble_layer_residents(shape, src, 7, res, err)) {
        fail("stage_assemble", err.format());
        return;
    }
    if (res.router.size() != 256 * h || res.shared_gate_up.size() != 2 * n * h || res.shared_down.size() != h * n ||
        res.gate_row.size() != 4 * h) {
        fail("stage_assemble_sizes", "the staged matrices do not have the sizes of the shape");
        return;
    }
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

    // A refusal starts from residents a good call staged, and must leave none of them behind.
    // `said` is the end of the message: for a nonfinite weight, the matrix and the word.
    const auto stage_refused = [&](const std::string &name, const LayerResidentSources &s, const char *field,
                                   const std::string &said) {
        LayerResidents out = res;
        out.store_bytes_read = 99;
        ComputeError e;
        const bool ok = assemble_layer_residents(shape, s, 9, out, e);
        const bool says = e.message.size() >= said.size() &&
                          e.message.compare(e.message.size() - said.size(), said.size(), said) == 0;
        CHECK(!ok && e.field == field && says, name.c_str(), ok ? std::string("sources were accepted") : e.format());
        CHECK(out.layer == 0 && out.router.empty() && out.shared_gate_up.empty() && out.shared_down.empty() &&
                  out.gate_row.empty() && out.store_bytes_read == 0,
              name.c_str(), "a refusal left staged values behind");
    };
    {
        struct Source {
            const char *name;
            const uint16_t *LayerResidentSources::*words;
            std::vector<uint16_t> copy;
            const char *said;  // how a refusal names the matrix
        };
        Source sources[] = {
            {"router", &LayerResidentSources::router, router, "the router"},
            {"shared_gate", &LayerResidentSources::shared_gate, shared.gate, "the shared gate projection"},
            {"shared_up", &LayerResidentSources::shared_up, shared.up, "the shared up projection"},
            {"shared_down", &LayerResidentSources::shared_down, shared.down, "the shared down projection"},
            {"gate_row", &LayerResidentSources::gate_row, shared.gate_row, "the shared expert's gate"},
        };
        // Both infinities, and a NaN of each sign.
        const uint16_t nonfinite[] = {0x7f80u, 0xff80u, 0x7fc1u, 0xffffu};
        for (Source &s : sources) {
            LayerResidentSources bad = src;
            bad.*s.words = nullptr;
            stage_refused(std::string("stage_reject_missing_") + s.name, bad, "sources", "");
            bad.*s.words = s.copy.data();
            // The first word, one inside, and the last one the matrix has.
            const size_t last = s.copy.size() - 1;
            for (const size_t at : {size_t{0}, last / 3, last}) {
                for (const uint16_t word : nonfinite) {
                    const uint16_t kept = s.copy[at];
                    s.copy[at] = word;
                    stage_refused(std::string("stage_reject_nonfinite_") + s.name, bad, "nonfinite",
                                  std::string(s.said) + " holds a nonfinite weight at word " + std::to_string(at));
                    s.copy[at] = kept;
                }
            }
            // The copy is the source again, and is taken.
            LayerResidents again;
            CHECK(assemble_layer_residents(shape, bad, 7, again, err) && again.router == res.router &&
                      again.shared_gate_up == res.shared_gate_up && again.shared_down == res.shared_down &&
                      again.gate_row == res.gate_row,
                  (std::string("stage_accept_restored_") + s.name).c_str(), err.format());
        }
    }

    LayerResidentOffsets at;
    // The copy checks below size dst and read it at these offsets, so without them, or with
    // any other layout, the case ends here.
    if (!layer_resident_offsets(shape, at, err)) {
        fail("stage_offsets_ok", err.format());
        return;
    }
    if (!(at.router == 0 && at.shared_gate_up == 256ull * 512 * 2 && at.shared_down == at.shared_gate_up + 1024ull * 512 * 2 &&
          at.gate_row == at.shared_down + 512ull * 512 * 2 && at.total_bytes == at.gate_row + 4096)) {
        fail("stage_offsets", "offsets of a 512-wide layer");
        return;
    }
    {
        LayerResidentOffsets q;
        CHECK(layer_resident_offsets(kQwen4MoeSublayerShape, q, err) && q.router == 0 && q.shared_gate_up == 1048576ull &&
                  q.shared_down == 5242880ull && q.gate_row == 7340032ull && q.total_bytes == 7356416ull,
              "stage_offsets_qwen4", "a Qwen4 layer's staged matrices are not 7,356,416 bytes in the documented order");
        // The largest dimensions the planner takes. Every size is a multiple of 16, so the
        // regions follow each other without padding, and the total is far below 2^64.
        MoeSublayerShape big = kQwen4MoeSublayerShape;
        big.routed.num_experts = 1024;
        big.routed.hidden = 536870400;  // 2^29 - 512
        big.shared_inter = 268434944;   // 2^28 - 512
        const uint64_t H = 536870400ull, S = 268434944ull;
        CHECK(layer_resident_offsets(big, q, err) && q.router == 0 && q.shared_gate_up == 2048ull * H &&
                  q.shared_down == 2048ull * H + 4ull * S * H && q.gate_row == 2048ull * H + 6ull * S * H &&
                  q.total_bytes == 2056ull * H + 6ull * S * H,
              "stage_offsets_largest", err.format());
        // A refused shape leaves no offsets behind.
        const auto offsets_refused = [&](const char *name, const MoeSublayerShape &s, const char *field) {
            LayerResidentOffsets o;
            o.router = o.shared_gate_up = o.shared_down = o.gate_row = o.total_bytes = 77;
            ComputeError e;
            const bool ok = layer_resident_offsets(s, o, e);
            CHECK(!ok && e.field == field && o.router == 0 && o.shared_gate_up == 0 && o.shared_down == 0 &&
                      o.gate_row == 0 && o.total_bytes == 0,
                  name, ok ? std::string("shape was accepted") : e.format());
        };
        MoeSublayerShape bad = kQwen4MoeSublayerShape;
        bad.routed.hidden = bad.shared_inter = 1879048192;  // 7 * 2^28: these sizes add up past 2^64
        offsets_refused("stage_offsets_reject_wrap", bad, "shape");
        bad = big;
        bad.routed.hidden += 512;
        offsets_refused("stage_offsets_reject_hidden", bad, "shape");
        bad = big;
        bad.shared_inter += 512;
        offsets_refused("stage_offsets_reject_shared_inter", bad, "shape");
        bad = kQwen4MoeSublayerShape;
        bad.shared_inter = 0;
        offsets_refused("stage_offsets_reject_zero", bad, "shape");
        bad = kQwen4MoeSublayerShape;
        bad.routed.num_experts = 250;
        offsets_refused("stage_offsets_reject_experts", bad, "num_experts");
    }
    std::vector<uint8_t> dst(at.total_bytes + 32, 0xEE);
    CHECK(copy_layer_residents(res, shape, dst.data() + 16, at.total_bytes, err), "stage_copy", err.format());
    {
        // Each of the four matrices at its offset, compared with its source. Their sizes are
        // multiples of 16, so they follow each other without padding and cover the copy: with
        // the two guards every byte of dst is accounted for.
        const auto copied = [&](uint64_t offset, const uint16_t *words, size_t count) {
            return memcmp(dst.data() + 16 + offset, words, count * 2) == 0;
        };
        CHECK(copied(at.router, router.data(), 256 * h), "stage_copy_router", "the router is not at its offset");
        CHECK(copied(at.shared_gate_up, shared.gate.data(), n * h) &&
                  copied(at.shared_gate_up + n * h * 2, shared.up.data(), n * h),
              "stage_copy_gate_up", "the gate rows, then the up rows, are not at their offset");
        CHECK(copied(at.shared_down, shared.down.data(), h * n), "stage_copy_down",
              "the down projection is not at its offset");
        // The padded gate as the source gate row and three rows of zeros, not as the stage made it.
        std::vector<uint16_t> padded_gate(4 * h, 0x0000u);
        std::copy(shared.gate_row.begin(), shared.gate_row.begin() + static_cast<ptrdiff_t>(h), padded_gate.begin());
        CHECK(copied(at.gate_row, padded_gate.data(), 4 * h), "stage_copy_gate_row", "the padded gate is not at its offset");
        CHECK((256 * h + 2 * n * h + h * n + 4 * h) * 2 == at.total_bytes, "stage_copy_covered",
              "the four matrices do not cover the copy");
        bool guards = true;
        for (size_t i = 0; i < 16; ++i) guards = guards && dst[i] == 0xEE && dst[16 + at.total_bytes + i] == 0xEE;
        CHECK(guards, "stage_copy_guards", "a byte before or after the copy was written");
    }
    {
        // A refused copy writes nothing.
        const std::vector<uint8_t> before = dst;
        CHECK(!copy_layer_residents(res, shape, dst.data(), at.total_bytes - 1, err) && err.field == "dst",
              "stage_copy_small", err.format());
        LayerResidents wrong = res;
        wrong.gate_row.resize(h);
        CHECK(!copy_layer_residents(wrong, shape, dst.data(), at.total_bytes, err) && err.field == "residents",
              "stage_copy_one_row", err.format());
        CHECK(dst == before, "stage_copy_refused_untouched", "a refused copy wrote to its destination");
        // Each staged matrix one word short in turn, into a destination of sentinel bytes.
        const struct {
            const char *name;
            std::vector<uint16_t> LayerResidents::*words;
        } regions[] = {{"router", &LayerResidents::router},
                       {"shared_gate_up", &LayerResidents::shared_gate_up},
                       {"shared_down", &LayerResidents::shared_down},
                       {"gate_row", &LayerResidents::gate_row}};
        for (const auto &region : regions) {
            LayerResidents short_one = res;
            (short_one.*region.words).pop_back();
            std::vector<uint8_t> sink(at.total_bytes, 0xA5);
            const bool copied_short = copy_layer_residents(short_one, shape, sink.data(), at.total_bytes, err);
            const bool untouched = std::all_of(sink.begin(), sink.end(), [](uint8_t b) { return b == 0xA5; });
            CHECK(!copied_short && err.field == "residents" && untouched,
                  (std::string("stage_copy_short_") + region.name).c_str(),
                  copied_short ? std::string("a short matrix was copied") : err.format() + (untouched ? "" : ", and written"));
        }
        // The gate's three pad rows are +0.0 words and nothing else: one other word, -0.0
        // included, at the first, an inner and the last word of the padding is refused.
        for (const size_t pad_word : {h, 2 * h + h / 3, 4 * h - 1}) {
            for (const uint16_t word : {uint16_t{0x8000u}, uint16_t{0x0001u}, uint16_t{0x3f80u}}) {
                LayerResidents padded = res;
                padded.gate_row[pad_word] = word;
                std::vector<uint8_t> sink(at.total_bytes, 0xA5);
                const bool copied_pad = copy_layer_residents(padded, shape, sink.data(), at.total_bytes, err);
                const bool untouched = std::all_of(sink.begin(), sink.end(), [](uint8_t b) { return b == 0xA5; });
                CHECK(!copied_pad && err.field == "gate_row_padding" && untouched &&
                          err.message.find("at word " + std::to_string(pad_word)) != std::string::npos,
                      "stage_copy_reject_gate_padding",
                      copied_pad ? std::string("a nonzero pad row was copied")
                                 : err.format() + (untouched ? "" : ", and written"));
            }
        }
    }

    // Where a layer's staged matrices sit in a device buffer. Nothing is described unless the
    // whole layer fits at the base, so no range can wrap around 2^64 into the buffer.
    {
        const MoeSublayerShape q4 = kQwen4MoeSublayerShape;
        const uint64_t total = 7356416ull;
        const BufferId id = 900;
        const auto is = [](const ReadyProjection &p, BufferId buffer, uint64_t bytes, uint64_t offset, uint64_t length) {
            return p.layout == WeightLayout::kBf16RowMajor && p.weights == nullptr && p.weights_slice.buffer_id == buffer &&
                   p.weights_slice.buffer_bytes == bytes && p.weights_slice.offset_bytes == offset &&
                   p.weights_slice.length_bytes == length;
        };
        const auto empty = [](const ReadyProjection &p) {
            return p.weights == nullptr && p.weights_slice.buffer_id == kInvalidBufferId &&
                   p.weights_slice.buffer_bytes == 0 && p.weights_slice.offset_bytes == 0 && p.weights_slice.length_bytes == 0;
        };
        ReadyRouter rt;
        ReadySharedExpert sh;
        // A buffer of exactly the layer's size, at its start.
        CHECK(describe_layer_resident_ranges(id, total, 0, q4, rt, sh, err), "stage_describe_exact_fit", err.format());
        CHECK(is(rt.weights, id, total, 0, 1048576) && is(sh.gate_up, id, total, 1048576, 4194304) &&
                  is(sh.down, id, total, 5242880, 2097152) && is(sh.gate_row, id, total, 7340032, 16384),
              "stage_describe_exact_fit_ranges", "the four matrices are not at their offsets with their own lengths");
        // A base that is not zero: the last place a layer fits in a larger buffer.
        const uint64_t room = total + 4096;
        CHECK(describe_layer_resident_ranges(id, room, 4096, q4, rt, sh, err), "stage_describe_last_base", err.format());
        CHECK(is(rt.weights, id, room, 4096, 1048576) && is(sh.gate_up, id, room, 4096 + 1048576, 4194304) &&
                  is(sh.down, id, room, 4096 + 5242880, 2097152) && is(sh.gate_row, id, room, 4096 + 7340032, 16384) &&
                  sh.gate_row.weights_slice.offset_bytes + sh.gate_row.weights_slice.length_bytes == room,
              "stage_describe_last_base_ranges", "the four matrices are not at the base plus their offsets");

        // The requests take what was described. The shared expert alone does not look at the
        // router's range.
        MoeSublayerRequest shared_only;
        shared_only.shape = q4;
        shared_only.parts = kMoePartShared;
        shared_only.shared = &sh;
        shared_only.input_slice = BufferSlice{300, 8192, 4096, 4096};
        shared_only.scratch_slice = BufferSlice{400, 1 << 20, 65536, 69136};
        {
            RouterRequest rreq;
            rreq.shape = q4;
            rreq.router = &rt;
            rreq.input_slice = shared_only.input_slice;
            rreq.scratch_slice = shared_only.scratch_slice;
            RouterPlan rplan;
            CHECK(plan_router(rreq, rplan, err) && rplan.view.weights.offset_bytes == 4096 &&
                      rplan.view.weights.length_bytes == 1048576,
                  "stage_describe_router_plans", err.format());
            const ReadyRouter no_router;
            rt = no_router;
            MoeSublayerPlan plan;
            CHECK(plan_moe_sublayer(shared_only, plan, err) && plan.dispatches == 4 &&
                      plan.shared.gate_up.weights.offset_bytes == 4096 + 1048576 &&
                      plan.shared.down.weights.offset_bytes == 4096 + 5242880 &&
                      plan.shared.gate_row.weights.offset_bytes == 4096 + 7340032,
                  "stage_describe_shared_only_plans", err.format());
        }

        // Each refusal starts from descriptors a good call filled, and must leave all four empty.
        const auto describe_refused = [&](const char *name, BufferId buffer, uint64_t bytes, uint64_t base,
                                          const MoeSublayerShape &s, const char *field) {
            ComputeError e;
            const bool filled = describe_layer_resident_ranges(id, room, 4096, q4, rt, sh, e);
            const bool ok = describe_layer_resident_ranges(buffer, bytes, base, s, rt, sh, e);
            CHECK(filled && !ok && e.field == field, name, ok ? std::string("placement was accepted") : e.format());
            CHECK(empty(rt.weights) && empty(sh.gate_up) && empty(sh.down) && empty(sh.gate_row), name,
                  "a refused placement left a range described");
        };
        // base + 1048576 is 2^64: the router's range would be invalid, but the three shared
        // ranges would wrap to offsets 0, 4194304 and 6291456, all inside the buffer.
        const uint64_t wrapped = UINT64_MAX - 1048575ull;
        describe_refused("stage_describe_reject_wrapped_base", id, total, wrapped, q4, "residents");
        {
            // What a wrapped base used to give: a shared expert the planner took, because a
            // request without the router never looked at the one range that was out of bounds.
            MoeSublayerPlan plan;
            ComputeError e;
            const bool planned = plan_moe_sublayer(shared_only, plan, e);
            CHECK(!planned && e.field == "shared", "stage_describe_wrapped_base_not_planned",
                  planned ? "a shared expert described at a wrapped base was planned with " +
                                std::to_string(plan.dispatches) + " dispatches"
                          : e.format());
        }
        describe_refused("stage_describe_reject_top_base", id, total, UINT64_MAX - 15ull, q4, "residents");
        describe_refused("stage_describe_reject_unaligned_base", id, room, 4088, q4, "residents");
        describe_refused("stage_describe_reject_base_past_last", id, room, 4096 + 16, q4, "residents");
        describe_refused("stage_describe_reject_base_at_end", id, room, room, q4, "residents");
        describe_refused("stage_describe_reject_base_past_end", id, room, room + 16, q4, "residents");
        describe_refused("stage_describe_reject_short_buffer", id, total - 1, 0, q4, "residents");
        describe_refused("stage_describe_reject_empty_buffer", id, 0, 0, q4, "residents");
        describe_refused("stage_describe_reject_invalid_buffer", kInvalidBufferId, total, 0, q4, "residents");
        MoeSublayerShape bad = q4;
        bad.routed.hidden = bad.shared_inter = 1879048192;
        describe_refused("stage_describe_reject_shape", id, total, 0, bad, "shape");
    }

    // The scenarios route what they are built to route.
    for (const auto &sc : scenarios) {
        const std::string tag = std::string("fixture_scenario_") + sc.name;
        const auto rt = fixtures::make_router(hidden, 256, sc.rows, fixtures::kUnloadedBoost, 781ull);
        const auto sh = fixtures::make_shared_expert(hidden, shape.shared_inter, sc.gate_boost, 780ull);
        fixtures::SublayerReference ref;
        const bool ok = fixtures::moe_sublayer_ref(shape, rt, sh, experts, x.data(), nullptr, ref);
        const auto is_loaded = [&](uint32_t id) { return std::find(loaded.begin(), loaded.end(), id) != loaded.end(); };
        if (std::string(sc.name) == "missing_slot") {
            // The router ran and the routes were selected: the best of them is the one expert
            // without a slot, and that alone is why there is no reference.
            const uint32_t *ids = ref.routes.expert_ids;
            RouteSelection again;
            ComputeError sel_err;
            const bool selected = ref.logits_bf16.size() == 256 &&
                                  select_routes(ref.logits_bf16.data(), shape.routed, again, nullptr, sel_err);
            bool rest_loaded = true, same_ids = selected;
            for (uint32_t t = 0; t < 8; ++t) {
                rest_loaded = rest_loaded && (t == 0 || is_loaded(ids[t]));
                same_ids = same_ids && again.expert_ids[t] == ids[t];
            }
            CHECK(!ok, tag.c_str(), "the reference routed an expert that is not loaded");
            CHECK(selected && same_ids && ref.routes.top_k == 8 && ids[0] == unloaded && !is_loaded(unloaded) && rest_loaded,
                  tag.c_str(), "only the first route must be the unloaded expert: " + ids_text(ids, 8));
            CHECK(ref.routed.gate_up_bf16.empty() && ref.routed.routed_bf16.empty() && ref.gated_bf16.empty() &&
                      ref.out_bf16.empty(),
                  tag.c_str(), "a reference without a slot for a route must stop before the routed experts");
            // With that expert loaded the same routes have a reference, and rank 0 runs it.
            auto with_it = experts;
            with_it.push_back(fixtures::make_routed_experts(hidden, shape.routed.inter, {unloaded}, 782ull, 0.03)[0]);
            fixtures::SublayerReference full;
            const bool ok_full = fixtures::moe_sublayer_ref(shape, rt, sh, with_it, x.data(), nullptr, full);
            CHECK(ok_full, tag.c_str(), "the reference failed with every routed expert loaded");
            if (!ok_full) continue;
            std::vector<float> rank0_f32(2 * n);
            std::vector<uint16_t> rank0_bf16(2 * n);
            gemv_bf16_ref(with_it.back().gate_up.data(), 1024, hidden, x.data(), rank0_f32.data(), rank0_bf16.data());
            bool same_routes = full.logits_bf16 == ref.logits_bf16 && full.routes.top_k == 8;
            uint32_t nonfinite = 0;
            for (uint32_t t = 0; t < 8; ++t) {
                same_routes = same_routes && full.routes.expert_ids[t] == ids[t] &&
                              f32_bits(full.routes.weights[t]) == f32_bits(ref.routes.weights[t]);
            }
            for (uint16_t v : full.out_bf16) nonfinite += bf16_is_finite(v) ? 0u : 1u;
            CHECK(same_routes && full.routed.gate_up_bf16.size() == 8 && full.routed.gate_up_bf16[0] == rank0_bf16 &&
                      full.out_bf16.size() == h && nonfinite == 0,
                  tag.c_str(), "the loaded expert must be run at rank 0 of the same routes");
            continue;
        }
        CHECK(ok, tag.c_str(), "reference failed");
        if (!ok) continue;
        // The checks below read all 256 logits and scores and sort the scores, which takes
        // every one finite: a reference that has fewer, or a NaN, ends the scenario here.
        {
            bool finite = ref.scores.size() == 256 && ref.logits_bf16.size() == 256;
            for (size_t i = 0; finite && i < ref.scores.size(); ++i) finite = std::isfinite(ref.scores[i]);
            if (!finite) {
                fail(tag.c_str(), "the reference has " + std::to_string(ref.scores.size()) + " scores and " +
                                      std::to_string(ref.logits_bf16.size()) + " logits, not 256 finite ones");
                continue;
            }
        }
        // The ranked experts, by a top-k that shares no code with the route selection.
        {
            const auto want = torch_topk_by_recursion(ref.scores.data(), 256, 8);
            CHECK(ref.routes.top_k == 8 && std::equal(want.begin(), want.end(), ref.routes.expert_ids), tag.c_str(),
                  "routes " + ids_text(ref.routes.expert_ids, 8) + ", want " + ids_text(want.data(), 8));
        }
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
            // Exactly those two of the 256 have the eighth score: a third with a higher id
            // would pass the checks above.
            uint32_t tied = 0;
            for (uint32_t i = 0; i < 256; ++i) tied += f32_bits(ref.scores[i]) == f32_bits(sc_scores[7]) ? 1u : 0u;
            CHECK(tied == 2 && f32_bits(ref.scores[loaded[2]]) == f32_bits(sc_scores[7]), tag.c_str(),
                  std::to_string(tied) + " experts have the eighth score, not the two built to tie");
        } else if (std::string(sc.name) == "tie_inside") {
            // By rank: one score, a pair, one, a triple, one. Equal bit for bit inside a group and
            // strictly lower from one group to the next, so no group is larger than it is built.
            const uint32_t group_of_rank[8] = {0, 1, 1, 2, 3, 3, 3, 4};
            bool groups = true;
            for (uint32_t t = 1; t < 8; ++t) {
                groups = groups && (group_of_rank[t] == group_of_rank[t - 1]
                                        ? f32_bits(sc_scores[t]) == f32_bits(sc_scores[t - 1])
                                        : sc_scores[t] < sc_scores[t - 1]);
            }
            CHECK(groups, tag.c_str(), "expected one score, a pair, one, a triple and one in the routes");
            CHECK(ref.logits_bf16[loaded[1]] == ref.logits_bf16[loaded[9]] &&
                      ref.logits_bf16[loaded[4]] == ref.logits_bf16[loaded[11]] &&
                      ref.logits_bf16[loaded[11]] == ref.logits_bf16[loaded[14]],
                  tag.c_str(), "experts with one router row must have one logit");
            // The members of each group, in the order the sorting network leaves the ties in:
            // the pair with the higher expert first, the triple neither ascending nor descending.
            // The order is the one torch_topk_by_recursion gives, checked above for every
            // scenario. It is written out so that a change of it shows as one.
            const uint32_t want[8] = {loaded[0],  loaded[9], loaded[1],  loaded[15],
                                      loaded[11], loaded[4], loaded[14], loaded[7]};
            CHECK(std::equal(want, want + 8, ids), tag.c_str(),
                  "routes " + ids_text(ids, 8) + ", want " + ids_text(want, 8));
        } else if (std::string(sc.name) == "all_tied") {
            std::vector<uint32_t> members(ids, ids + 8);
            std::sort(members.begin(), members.end());
            bool lowest = true, one_score = true;
            for (uint32_t t = 0; t < 8; ++t) {
                lowest = lowest && members[t] == loaded[t] && f32_to_bf16_rne(ref.routes.weights[t]) == 0x3e00u;
                one_score = one_score && f32_bits(sc_scores[t]) == f32_bits(sc_scores[0]) &&
                            f32_bits(ref.routes.weights[t]) == f32_bits(ref.routes.weights[0]);
            }
            CHECK(lowest, tag.c_str(), "a sixteen-way tie must route the eight lowest loaded experts: " + ids_text(ids, 8));
            // The other eight loaded experts have the same score and are left out by their IDs.
            for (uint32_t i = 8; i < 16; ++i) one_score = one_score && f32_bits(ref.scores[loaded[i]]) == f32_bits(sc_scores[0]);
            CHECK(one_score, tag.c_str(), "sixteen experts with one router row must have one score, and the routes one weight");
            // And no seventeenth expert of the 256 has it.
            uint32_t tied = 0;
            for (uint32_t i = 0; i < 256; ++i) tied += f32_bits(ref.scores[i]) == f32_bits(sc_scores[0]) ? 1u : 0u;
            CHECK(tied == 16, tag.c_str(), std::to_string(tied) + " experts share the routed score, not sixteen");
            // The rank order of eight equal scores is the sorting network's, not the order of the
            // IDs: written out as for tie_inside.
            const uint32_t want[8] = {loaded[7], loaded[6], loaded[4], loaded[5], loaded[1], loaded[0], loaded[2], loaded[3]};
            CHECK(std::equal(want, want + 8, ids), tag.c_str(),
                  "routes " + ids_text(ids, 8) + ", want " + ids_text(want, 8));
        } else if (std::string(sc.name) == "skewed") {
            CHECK(ref.routes.weights[0] > 4.0f * ref.routes.weights[7], tag.c_str(), "weights are not skewed");
            CHECK(ref.gate_bf16 != 0 && f32_to_bf16_rne(ref.sig_f32) == 0x3f80u, tag.c_str(), "the gate is not fully open");
        } else if (std::string(sc.name) == "flat") {
            CHECK(ref.routes.weights[0] < 4.0f * ref.routes.weights[7], tag.c_str(), "weights are not close");
            CHECK(ref.sig_f32 < 1e-6f, tag.c_str(), "the gate is not closed");
        }
        // Replayed routes leave the router's own values alone and change the routed half. Two
        // experts change ranks and two other ranks change weights, so the replayed weights are
        // not in descending order and neither the IDs nor the weights are the selection's.
        RouteSelection replay = ref.routes;
        std::swap(replay.expert_ids[0], replay.expert_ids[7]);
        std::swap(replay.weights[2], replay.weights[5]);
        fixtures::SublayerReference ref2;
        const bool replayed = fixtures::moe_sublayer_ref(shape, rt, sh, experts, x.data(), &replay, ref2);
        CHECK(replayed && ref2.logits_bf16 == ref.logits_bf16 && ref2.gated_bf16 == ref.gated_bf16 &&
                  ref2.routes.expert_ids[0] == ref.routes.expert_ids[7] &&
                  (std::string(sc.name) == "all_tied" || ref2.out_bf16 != ref.out_bf16),
              tag.c_str(), "replayed routes");
        if (!replayed) continue;
        // The routes used are the replayed ones, every one of them: the two experts in each
        // other's rank, and the two weights.
        bool as_replayed = ref2.routes.top_k == replay.top_k && ref2.scores == ref.scores &&
                           f32_bits(ref2.routes.score_sum) == f32_bits(replay.score_sum);
        for (uint32_t t = 0; t < 8; ++t) {
            as_replayed = as_replayed && ref2.routes.expert_ids[t] == ids[t == 0 ? 7 : (t == 7 ? 0 : t)] &&
                          f32_bits(ref2.routes.weights[t]) ==
                              f32_bits(ref.routes.weights[t == 2 ? 5 : (t == 5 ? 2 : t)]) &&
                          f32_bits(ref2.routes.scores[t]) == f32_bits(replay.scores[t]);
        }
        CHECK(as_replayed, tag.c_str(), "the reference did not use the replayed routes as they were given: " +
                                            ids_text(ref2.routes.expert_ids, 8));
        // Every vector the replay checks read, on both sides, has its full length first.
        bool selected_sized = ref.routed.down_bf16.size() == 8 && ref.gated_bf16.size() == h;
        for (size_t t = 0; selected_sized && t < 8; ++t) selected_sized = ref.routed.down_bf16[t].size() == h;
        if (!selected_sized) {
            fail(tag.c_str(), "the selected run does not have 8 expert outputs and a gated vector of 512 words");
            continue;
        }
        // The routed sum of a replay from the expert outputs it should have, written out here:
        // an expert's output does not depend on its rank, its term and its accumulator do. Each
        // term, the sum and the output are compared.
        const auto expect_replay = [&](const std::string &what, const RouteSelection &rs,
                                       const fixtures::SublayerReference &r2,
                                       const std::vector<std::vector<uint16_t>> &want_down) {
            const std::string name = tag + "_" + what;
            bool sized = r2.routed.down_bf16.size() == 8 && r2.routed.terms_bf16.size() == 8 &&
                         r2.routed.routed_bf16.size() == h && r2.routed.sum_f32.size() == h && r2.out_bf16.size() == h;
            for (size_t t = 0; sized && t < 8; ++t) {
                sized = r2.routed.down_bf16[t].size() == h && r2.routed.terms_bf16[t].size() == h;
            }
            if (!sized) {
                fail(name.c_str(), "the replay does not have 8 ranks of 512 words, a routed sum and an output");
                return;
            }
            bool moved = true;
            for (size_t t = 0; t < 8; ++t) moved = moved && r2.routed.down_bf16[t] == want_down[t];
            CHECK(moved, name.c_str(), "a replayed rank must hold the output of the expert replayed into it");
            if (!moved) return;
            size_t bad_term = 0, bad_sum = 0, bad_out = 0;
            for (size_t d = 0; d < h; ++d) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t t = 0; t < 8; ++t) {
                    const float y = bf16_to_f32(want_down[t][d]);
                    const float w = bf16_to_f32(f32_to_bf16_rne(rs.weights[t]));
                    const uint16_t term = f32_to_bf16_rne(y * w);
                    bad_term += r2.routed.terms_bf16[t][d] != term ? 1u : 0u;
                    acc[t % 4] = acc[t % 4] + bf16_to_f32(term);
                }
                const float sum = ((acc[0] + acc[1]) + acc[2]) + acc[3];
                const uint16_t routed = f32_to_bf16_rne(sum);
                bad_sum += f32_bits(r2.routed.sum_f32[d]) != f32_bits(sum) || r2.routed.routed_bf16[d] != routed ? 1u : 0u;
                bad_out += r2.out_bf16[d] != f32_to_bf16_rne(bf16_to_f32(routed) + bf16_to_f32(ref.gated_bf16[d])) ? 1u : 0u;
            }
            CHECK(bad_term == 0 && bad_sum == 0 && bad_out == 0, name.c_str(),
                  std::to_string(bad_term) + " terms, " + std::to_string(bad_sum) + " routed sums and " +
                      std::to_string(bad_out) + " outputs differ from the ones recomputed here");
        };
        {
            std::vector<std::vector<uint16_t>> want_down(8);
            for (uint32_t t = 0; t < 8; ++t) want_down[t] = ref.routed.down_bf16[t == 0 ? 7 : (t == 7 ? 0 : t)];
            expect_replay("replay_swapped", replay, ref2, want_down);
        }

        // A replay of the eight loaded experts the selection left out, at every rank another
        // expert, with every weight half again as large: one BF16 word apart at least, so a
        // reference that kept a rank's expert or weight from the selected run shows.
        RouteSelection others = ref.routes;
        uint32_t count = 0;
        for (const uint32_t e : loaded) {
            if (std::find(ids, ids + 8, e) == ids + 8 && count < 8) others.expert_ids[count++] = e;
        }
        bool visible = count == 8;
        for (uint32_t t = 0; t < 8; ++t) {
            others.weights[t] = 1.5f * ref.routes.weights[t];
            visible = visible && f32_to_bf16_rne(others.weights[t]) != f32_to_bf16_rne(ref.routes.weights[t]);
        }
        if (!visible) {
            fail(tag.c_str(), "premise: eight loaded experts outside the routes, each weight visibly changed in BF16");
            continue;
        }
        fixtures::SublayerReference ref3;
        const bool replayed_others = fixtures::moe_sublayer_ref(shape, rt, sh, experts, x.data(), &others, ref3);
        bool as_given = replayed_others && ref3.logits_bf16 == ref.logits_bf16 && ref3.scores == ref.scores &&
                        ref3.gated_bf16 == ref.gated_bf16 && ref3.routes.top_k == 8;
        for (uint32_t t = 0; t < 8; ++t) {
            as_given = as_given && ref3.routes.expert_ids[t] == others.expert_ids[t] &&
                       f32_bits(ref3.routes.weights[t]) == f32_bits(others.weights[t]);
        }
        CHECK(as_given, tag.c_str(), "the reference did not use the other experts' routes as they were given");
        if (!replayed_others) continue;
        {
            // Each of those experts' outputs, from its own weights.
            std::vector<std::vector<uint16_t>> want_down(8);
            bool found = true;
            for (uint32_t t = 0; t < 8; ++t) {
                const auto e = std::find_if(experts.begin(), experts.end(),
                                            [&](const fixtures::RoutedExpertWeights &c) { return c.expert_id == others.expert_ids[t]; });
                if (e == experts.end()) {
                    found = false;
                    break;
                }
                std::vector<float> gu_f32(2 * n), mid_f32(n), silu_f32(n), down_f32(h);
                std::vector<uint16_t> gu_bf16(2 * n), mid_bf16(n);
                want_down[t].resize(h);
                gemv_bf16_ref(e->gate_up.data(), 1024, hidden, x.data(), gu_f32.data(), gu_bf16.data());
                swiglu_bf16_ref(gu_bf16.data(), 512, mid_bf16.data(), mid_f32.data(), silu_f32.data());
                gemv_bf16_ref(e->down.data(), hidden, 512, mid_bf16.data(), down_f32.data(), want_down[t].data());
            }
            CHECK(found, tag.c_str(), "an expert replayed is not among the loaded ones");
            if (found) expect_replay("replay_other_experts", others, ref3, want_down);
        }
    }
}

// A directory under /tmp for a synthetic store. What it holds is removed with it.
class ScratchDir {
public:
    ScratchDir() {
        char tmpl[] = "/tmp/stbl_stage_XXXXXX";
        if (const char *p = mkdtemp(tmpl)) path_ = p;
    }
    ~ScratchDir() {
        for (auto it = made_.rbegin(); it != made_.rend(); ++it) std::remove(it->c_str());
        if (!path_.empty()) rmdir(path_.c_str());
    }
    ScratchDir(const ScratchDir &) = delete;
    ScratchDir &operator=(const ScratchDir &) = delete;

    bool ok() const { return !path_.empty(); }
    std::string at(const std::string &rel) const { return path_ + "/" + rel; }
    bool dir(const std::string &rel) {
        if (mkdir(at(rel).c_str(), 0755) != 0) return false;
        made_.push_back(at(rel));
        return true;
    }
    bool file(const std::string &rel, const void *data, size_t n) {
        FILE *f = fopen(at(rel).c_str(), "wb");
        if (!f) return false;
        made_.push_back(at(rel));
        const bool written = n == 0 || fwrite(data, 1, n, f) == n;
        return fclose(f) == 0 && written;
    }

private:
    std::string path_;
    std::vector<std::string> made_;
};

std::string hex8(uint32_t v) {
    char buf[16];
    snprintf(buf, sizeof buf, "%08x", v);
    return buf;
}

// load_layer_residents on a store written here: a checkpoint of one shard and a resident store
// that converts some of its tensors. Layer 0 loads; each other layer holds one fault the load
// must refuse with its own field, before anything is staged.
void test_resident_store_loading() {
    using namespace stbl::models::qwen4_moe::metal;
    MoeSublayerShape shape;
    shape.routed.hidden = 512;
    shape.routed.inter = 512;
    shape.shared_inter = 1024;  // the down projection is [512, 1024], the scope's skipped shape
    const int32_t hidden = 512, inter = 1024;
    const size_t h = 512, n = 1024;

    ScratchDir tmp;
    if (!tmp.ok() || !tmp.dir("ckpt") || !tmp.dir("ckpt.f11res")) {
        fail("store_load_scratch", "could not make the store's directories under /tmp");
        return;
    }
    const auto router = fixtures::make_router(hidden, 256, {}, fixtures::kUnloadedBoost, 901ull);
    const fixtures::SharedExpertWeights shared = fixtures::make_shared_expert(hidden, inter, -3.0f, 902ull);
    const std::vector<uint16_t> half_router(router.begin(), router.begin() + static_cast<ptrdiff_t>(128 * h));
    const std::vector<uint16_t> wide_gate_row(2 * h, 0x3c00u);
    const std::vector<uint16_t> square(shared.gate.begin(), shared.gate.begin() + static_cast<ptrdiff_t>(h * h));
    // The block of layer 6's gate projection holds these words, one off its checkpoint tensor's.
    const size_t odd_word = 1000;
    std::vector<uint16_t> one_off = shared.gate;
    one_off[odd_word] ^= 0x0001u;

    // Each tensor of the checkpoint, and how the resident store holds it.
    enum class Kept { kSource, kMat, kSkip, kMatBadCrc, kMatOtherWords };
    struct Tensor {
        std::string name;
        int32_t rows, k;
        const std::vector<uint16_t> *words;
        Kept kept;
        uint64_t data_offset = 0;  // in the shard file
    };
    const auto mlp = [](int layer, const char *rest) {
        return "model.language_model.layers." + std::to_string(layer) + ".mlp." + rest;
    };
    std::vector<Tensor> tensors = {
        // Layer 0 loads: two converted matrices and a skipped one.
        {mlp(0, "gate.weight"), 256, hidden, &router, Kept::kSource},
        {mlp(0, "shared_expert_gate.weight"), 1, hidden, &shared.gate_row, Kept::kSource},
        {mlp(0, "shared_expert.gate_proj.weight"), inter, hidden, &shared.gate, Kept::kMat},
        {mlp(0, "shared_expert.up_proj.weight"), inter, hidden, &shared.up, Kept::kMat},
        {mlp(0, "shared_expert.down_proj.weight"), hidden, inter, &shared.down, Kept::kSkip},
        // Layer 1 has no tensor at all. Layer 2's router has 128 rows.
        {mlp(2, "gate.weight"), 128, hidden, &half_router, Kept::kSource},
        // Layer 3's gate projection was never converted.
        {mlp(3, "gate.weight"), 256, hidden, &router, Kept::kSource},
        {mlp(3, "shared_expert_gate.weight"), 1, hidden, &shared.gate_row, Kept::kSource},
        {mlp(3, "shared_expert.gate_proj.weight"), inter, hidden, &shared.gate, Kept::kSource},
        // Layer 4's gate projection is a converted [512, 512] matrix.
        {mlp(4, "gate.weight"), 256, hidden, &router, Kept::kSource},
        {mlp(4, "shared_expert_gate.weight"), 1, hidden, &shared.gate_row, Kept::kSource},
        {mlp(4, "shared_expert.gate_proj.weight"), hidden, hidden, &square, Kept::kMat},
        // Layer 5's gate projection has an intact block under a CRC that is not its own.
        {mlp(5, "gate.weight"), 256, hidden, &router, Kept::kSource},
        {mlp(5, "shared_expert_gate.weight"), 1, hidden, &shared.gate_row, Kept::kSource},
        {mlp(5, "shared_expert.gate_proj.weight"), inter, hidden, &shared.gate, Kept::kMatBadCrc},
        // Layer 6's gate projection has a block, under its own CRC, of other words than the
        // checkpoint's.
        {mlp(6, "gate.weight"), 256, hidden, &router, Kept::kSource},
        {mlp(6, "shared_expert_gate.weight"), 1, hidden, &shared.gate_row, Kept::kSource},
        {mlp(6, "shared_expert.gate_proj.weight"), inter, hidden, &shared.gate, Kept::kMatOtherWords},
        // Layer 7's shared expert gate is a row of 1024 words.
        {mlp(7, "gate.weight"), 256, hidden, &router, Kept::kSource},
        {mlp(7, "shared_expert_gate.weight"), 1, 2 * hidden, &wide_gate_row, Kept::kSource},
    };

    // The shard: an 8-byte header length, the JSON header padded to 8 bytes, then the data.
    const std::string shard = "model-00001-of-00001.safetensors";
    std::string header = "{";
    uint64_t data_bytes = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const Tensor &t = tensors[i];
        const uint64_t bytes = static_cast<uint64_t>(t.words->size()) * 2ull;
        header += (i ? ",\"" : "\"") + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(t.rows) + "," +
                  std::to_string(t.k) + "],\"data_offsets\":[" + std::to_string(data_bytes) + "," +
                  std::to_string(data_bytes + bytes) + "]}";
        data_bytes += bytes;
    }
    header += "}";
    while (header.size() % 8 != 0) header += " ";
    const uint64_t header_len = header.size();
    std::vector<uint8_t> shard_bytes(8 + header_len);
    memcpy(shard_bytes.data(), &header_len, 8);
    memcpy(shard_bytes.data() + 8, header.data(), header_len);
    for (Tensor &t : tensors) {
        t.data_offset = shard_bytes.size();
        const uint8_t *p = reinterpret_cast<const uint8_t *>(t.words->data());
        shard_bytes.insert(shard_bytes.end(), p, p + t.words->size() * 2);
    }
    std::string index = "{\"weight_map\":{";
    for (size_t i = 0; i < tensors.size(); ++i) index += (i ? ",\"" : "\"") + tensors[i].name + "\":\"" + shard + "\"";
    index += "}}";
    const std::string config =
        "{\"model_type\":\"qwen4_moe\",\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],"
        "\"text_config\":{\"num_hidden_layers\":8,\"num_experts\":256}}";
    const uint32_t config_crc = stblcrc::crc32c(0, config.data(), config.size());
    const uint32_t header_crc = stblcrc::crc32c(0, shard_bytes.data(), 8 + header_len);

    // The resident store: every converted block one after the other in res.bin.
    std::vector<uint8_t> res_bin;
    std::string entries;
    uint64_t mats = 0, raw_total = 0, esc_total = 0;
    uint64_t packed_of_layer0 = 0;
    for (const Tensor &t : tensors) {
        const std::string where = t.name + " " + shard + " " + std::to_string(t.data_offset) + " " +
                                  std::to_string(t.rows) + " " + std::to_string(t.k);
        if (t.kept == Kept::kSkip) {
            entries += "skip " + where + "\n";
            continue;
        }
        if (t.kept == Kept::kSource) continue;
        std::vector<uint8_t> blk;
        uint64_t esc_n = 0;
        const std::vector<uint16_t> &packed_words = t.kept == Kept::kMatOtherWords ? one_off : *t.words;
        if (!f11::encode_block(packed_words.data(), t.rows, t.k, blk, esc_n)) {
            fail("store_load_encode", "the F11 encoder refused " + t.name);
            return;
        }
        uint32_t crc = stblcrc::crc32c(0, blk.data(), blk.size());
        if (t.kept == Kept::kMatBadCrc) crc ^= 1u;
        entries += "mat " + where + " " + std::to_string(res_bin.size()) + " " + std::to_string(blk.size()) + " " +
                   std::to_string(esc_n) + " " + hex8(crc) + "\n";
        if (t.name.find(".layers.0.") != std::string::npos) packed_of_layer0 += blk.size();
        res_bin.insert(res_bin.end(), blk.begin(), blk.end());
        ++mats;
        raw_total += static_cast<uint64_t>(t.words->size()) * 2ull;
        esc_total += esc_n;
    }
    const std::string identity = "model_type qwen4_moe\nconfig_crc32c " + hex8(config_crc) + "\nshard " + shard + " " +
                                 std::to_string(shard_bytes.size()) + " " + hex8(header_crc) + "\n";
    const std::string manifest = "stbl-f11res " + std::to_string(f11::kVersion) + "\ntag stage\n" + identity +
                                 "scope skip-shape " + std::to_string(hidden) + "x" + std::to_string(inter) + "\n" +
                                 entries + "total " + std::to_string(mats) + " " + std::to_string(raw_total) + " " +
                                 std::to_string(res_bin.size()) + " " + std::to_string(esc_total) + " 0.700000\nend\n";
    if (!tmp.file("ckpt/" + shard, shard_bytes.data(), shard_bytes.size()) ||
        !tmp.file("ckpt/model.safetensors.index.json", index.data(), index.size()) ||
        !tmp.file("ckpt/config.json", config.data(), config.size()) ||
        !tmp.file("ckpt.f11res/res.bin", res_bin.data(), res_bin.size()) ||
        !tmp.file("ckpt.f11res/res.manifest", manifest.data(), manifest.size())) {
        fail("store_load_write", "could not write the synthetic store");
        return;
    }
    ExpectedSpec spec;
    spec.model_type = "qwen4_moe";
    spec.expected_architecture = "Qwen4MoeForConditionalGeneration";
    spec.require_exact_expert_coverage = false;
    spec.require_exact_resident_coverage = false;
    std::unique_ptr<WeightStore> store;
    Error werr;
    if (!WeightStore::open(tmp.at("ckpt"), StorePaths{"", tmp.at("ckpt.f11res")}, spec, store, werr) || !store) {
        fail("store_load_open", werr.format());
        return;
    }
    // The cases below lean on how the store holds layer 0's projections.
    {
        ResidentDescriptor d;
        const bool skipped = store->locate_resident(mlp(0, "shared_expert.down_proj.weight"), d, werr) &&
                             d.storage == ResidentStorageKind::kSkippedBf16;
        const bool packed = store->locate_resident(mlp(0, "shared_expert.gate_proj.weight"), d, werr) &&
                            d.storage == ResidentStorageKind::kF11Packed;
        if (!skipped || !packed) {
            fail("store_load_storage", "the down projection is not skipped, or the gate projection is not packed");
            return;
        }
    }

    // Layer 0, from both stores: the checkpoint's words, staged, and every byte read counted.
    ComputeError err;
    LayerResidents res;
    if (!load_layer_residents(*store, 0, shape, res, err)) {
        fail("store_load_layer0", err.format());
        return;
    }
    std::vector<uint16_t> gate_up(shared.gate);
    gate_up.insert(gate_up.end(), shared.up.begin(), shared.up.end());
    std::vector<uint16_t> padded_gate(4 * h, 0x0000u);
    std::copy(shared.gate_row.begin(), shared.gate_row.end(), padded_gate.begin());
    CHECK(res.layer == 0 && res.router == router && res.shared_gate_up == gate_up && res.shared_down == shared.down &&
              res.gate_row == padded_gate,
          "store_load_layer0_words", "the staged matrices are not the checkpoint's");
    // The router and the gate row from the checkpoint, each projection's source once more, and
    // the packed blocks of the two converted ones: the skipped projection has none.
    const uint64_t want_read = (256 * h + h + 3 * n * h) * 2 + packed_of_layer0;
    CHECK(res.store_bytes_read == want_read, "store_load_layer0_bytes",
          "read " + std::to_string(res.store_bytes_read) + " bytes, want " + std::to_string(want_read));

    // A refusal stages nothing. `says` is a part of the message.
    const auto load_refused = [&](const char *name, uint32_t layer, const char *field, const std::string &says) {
        LayerResidents out = res;
        ComputeError e;
        const bool ok = load_layer_residents(*store, layer, shape, out, e);
        CHECK(!ok && e.field == field && e.message.find(says) != std::string::npos, name,
              ok ? std::string("the layer was loaded") : e.format());
        CHECK(out.layer == 0 && out.router.empty() && out.shared_gate_up.empty() && out.shared_down.empty() &&
                  out.gate_row.empty() && out.store_bytes_read == 0,
              name, "a refusal left staged values behind");
    };
    load_refused("store_load_reject_missing_source", 1, "locate_source", mlp(1, "gate.weight"));
    load_refused("store_load_reject_router_shape", 2, "source_shape", mlp(2, "gate.weight") + " is not a BF16 matrix");
    load_refused("store_load_reject_unconverted", 3, "locate_resident", mlp(3, "shared_expert.gate_proj.weight"));
    load_refused("store_load_reject_resident_shape", 4, "resident_shape",
                 mlp(4, "shared_expert.gate_proj.weight") + " is not a resident matrix of 1024 x 512");
    load_refused("store_load_reject_crc", 5, "decode_resident", "CRC32C mismatch");
    load_refused("store_load_reject_mismatch", 6, "resident_mismatch",
                 mlp(6, "shared_expert.gate_proj.weight") + " differs from the checkpoint at word " +
                     std::to_string(odd_word));
    load_refused("store_load_reject_gate_row_shape", 7, "source_shape",
                 mlp(7, "shared_expert_gate.weight") + " is not a BF16 matrix of 1 x 512");
    // Layer 0 again after the refusals: they changed nothing in the store.
    LayerResidents again;
    CHECK(load_layer_residents(*store, 0, shape, again, err) && again.router == res.router &&
              again.shared_gate_up == res.shared_gate_up && again.shared_down == res.shared_down &&
              again.gate_row == res.gate_row && again.store_bytes_read == res.store_bytes_read,
          "store_load_layer0_again", err.format());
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
    // The device results were accepted against this bound, with 2 measured. A wider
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

    // A sigmoid the device flushed. For these gates the host's sigmoid is an FP32 subnormal whose
    // BF16 word is not zero, and a shared value of 2^126 brings it back to about one half. A
    // device that flushes the subnormal traces +0.0, and everything after it is a zero.
    {
        const uint16_t shared[4] = {0x7e80u, 0xfe80u, 0x3f80u, 0x0000u};  // 2^126, -2^126, 1.0, +0.0
        const uint16_t routed[4] = {0x0000u, 0x0000u, 0x4040u, 0x8000u};  // +0.0, +0.0, 3.0, -0.0
        const float flushed = 0.0f;
        for (const uint16_t gate : {uint16_t{0xc2afu}, uint16_t{0xc2b0u}, uint16_t{0xc2b1u}}) {  // -87.5, -88, -88.5
            const std::string tag = "combine_flushed_sig_" + std::to_string(bf16_to_f32(gate));
            // A sentinel in every element, so one the combine skipped is a wrong value, not an
            // uninitialised read.
            uint16_t out_host[4] = {0xeeeeu, 0xeeeeu, 0xeeeeu, 0xeeeeu}, gated_host[4] = {0xeeeeu, 0xeeeeu, 0xeeeeu, 0xeeeeu};
            uint16_t out_dev[4] = {0xeeeeu, 0xeeeeu, 0xeeeeu, 0xeeeeu}, gated_dev[4] = {0xeeeeu, 0xeeeeu, 0xeeeeu, 0xeeeeu};
            float sig_host = -7.0f, sig_dev = -7.0f;
            moe_combine_ref(gate, shared, routed, 4, out_host, gated_host, &sig_host);
            moe_combine_ref(gate, shared, routed, 4, out_dev, gated_dev, &sig_dev, &flushed);
            const uint32_t host_bits = f32_bits(sig_host);
            const uint16_t host_word = f32_to_bf16_rne(sig_host);
            CHECK(host_bits != 0u && (host_bits & 0xff800000u) == 0u && host_word != 0u && f32_bits(sig_dev) == host_bits,
                  tag.c_str(), "the host's sigmoid must be a positive subnormal with a BF16 word of its own");
            // The distance rule takes the flush, and the plain distance would not.
            CHECK(ulp_diff_f32_flushed(flushed, sig_host) == 0u && ulp_diff_f32(flushed, sig_host) == host_bits &&
                      host_bits > kExpMaxUlp,
                  tag.c_str(), "a flushed subnormal sigmoid must be at distance 0 by the flush rule alone");
            // Anchored at the flushed sigmoid: zeros with the shared value's sign, and routed + 0.
            CHECK(gated_dev[0] == 0x0000u && gated_dev[1] == 0x8000u && gated_dev[2] == 0x0000u && gated_dev[3] == 0x0000u &&
                      out_dev[0] == 0x0000u && out_dev[1] == 0x0000u && out_dev[2] == 0x4040u && out_dev[3] == 0x0000u,
                  tag.c_str(), "anchored at a flushed sigmoid the gated values must be zeros and the output the routed value");
            // The host's own: a BF16 subnormal word m is m * 2^-133, times 2^126 is m / 128.
            const uint16_t want = f32_to_bf16_rne(static_cast<float>(host_word) / 128.0f);
            CHECK((want & 0x7f80u) != 0u && gated_host[0] == want && gated_host[1] == (want | 0x8000u) &&
                      gated_host[2] == host_word && gated_host[3] == 0x0000u && out_host[0] == want &&
                      out_host[1] == (want | 0x8000u) && out_host[2] == 0x4040u && out_host[3] == 0x0000u,
                  tag.c_str(), "the host's subnormal sigmoid must reach the gated values and the output");
            // exp(-88) is 0.515 * 2^-126: FP32 0x0041ed.., which rounds up to BF16 0x0042, and
            // 0x42 / 128 = 0.515625.
            if (gate == 0xc2b0u) {
                CHECK(host_word == 0x0042u && gated_host[0] == 0x3f04u && out_host[0] == 0x3f04u && out_dev[0] == 0x0000u,
                      tag.c_str(), "gate -88 with shared 2^126: the host gives 0.515625, the anchored reference zero");
            }
        }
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
    {
        // Every gated value and every output from the anchor's BF16 word, written out here.
        const float across_bf16 = bf16_to_f32(f32_to_bf16_rne(near.across));
        const bool sized = anchored.gated_bf16.size() == h && anchored.out_bf16.size() == h &&
                           host.shared_down_bf16.size() == h && host.routed.routed_bf16.size() == h &&
                           host.gated_bf16.size() == h;
        size_t bad_gated = 0, bad_out = 0, moved = 0;
        for (size_t d = 0; sized && d < h; ++d) {
            const uint16_t want_gated = f32_to_bf16_rne(across_bf16 * bf16_to_f32(host.shared_down_bf16[d]));
            const uint16_t want_out = f32_to_bf16_rne(bf16_to_f32(host.routed.routed_bf16[d]) + bf16_to_f32(want_gated));
            bad_gated += anchored.gated_bf16[d] != want_gated ? 1u : 0u;
            bad_out += anchored.out_bf16[d] != want_out ? 1u : 0u;
            moved += want_gated != host.gated_bf16[d] ? 1u : 0u;
        }
        CHECK(sized && bad_gated == 0 && bad_out == 0 && moved > 0, "sublayer_anchor_recomputed",
              std::to_string(bad_gated) + " gated values and " + std::to_string(bad_out) +
                  " outputs are not the ones the anchor's BF16 word gives, " + std::to_string(moved) + " moved");
    }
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
        img.sig_anchored = false;  // a run, not a reference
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
        // One step from the host's sigmoid on the side away from the boundary: a distance, and
        // the host's BF16 word. The flag is for the rounding, not for the distance, and a run
        // that rounds as the host does needs no anchor.
        const float beside =
            f32_from_bits(f32_bits(near.across) > f32_bits(near.sig) ? f32_bits(near.sig) - 1u : f32_bits(near.sig) + 1u);
        fixtures::SublayerReference beside_ref;
        const bool beside_ok = fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, beside_ref, &beside);
        CHECK(beside_ok && f32_to_bf16_rne(beside) == f32_to_bf16_rne(near.sig) && beside_ref.gated_bf16 == host.gated_bf16 &&
                  beside_ref.out_bf16 == host.out_bf16,
              "host_compare_adjacent_sig", "a sigmoid one step from the host's, on its side of the boundary, rounds as it does");
        if (beside_ok) {
            const fixtures::SublayerImage beside_run = device_run(beside_ref, beside);
            ExpStageDistance adjacent, adjacent_unanchored;
            CHECK(!first_image_difference(reference_image(beside_run, beside_ref), beside_run, {}, {}, where, &adjacent) &&
                      adjacent.sig_ulp == 1u && !adjacent.sig_rounds_apart && adjacent.silu_max_ulp == 0u,
                  "host_compare_adjacent_sig", "one ULP inside a BF16 word is a distance and not a rounding apart: " + where);
            CHECK(!first_image_difference(reference_image(beside_run, host), beside_run, {}, {}, where, &adjacent_unanchored) &&
                      adjacent_unanchored.sig_ulp == 1u && !adjacent_unanchored.sig_rounds_apart,
                  "host_compare_adjacent_sig_unanchored", where);
        }
    }

    // A flushed sigmoid, end to end. The gate is -88: the host's sigmoid is a subnormal with a
    // BF16 word of its own, and the device's run is written out here as a device that flushes
    // leaves it, with +0.0 traced, zeros of the shared values' signs, and the routed sum as the
    // output. The comparison then goes the way a device test takes it: the traced sigmoid
    // anchors the reference, and the sigmoid is compared by the distance rule.
    {
        fixtures::SharedExpertWeights flush_shared = shared;
        flush_shared.gate_row = fixtures::exact_gate_row(hidden, 0xc2b0u);
        fixtures::SublayerReference flush_host;
        const bool host_ok = fixtures::moe_sublayer_ref(shape, router, flush_shared, experts, x.data(), nullptr, flush_host);
        CHECK(host_ok && flush_host.gate_bf16 == 0xc2b0u && f32_bits(flush_host.sig_f32) != 0u &&
                  (f32_bits(flush_host.sig_f32) & 0xff800000u) == 0u && f32_to_bf16_rne(flush_host.sig_f32) != 0u,
              "host_compare_flushed_gate", "gate -88 must give the host a positive subnormal sigmoid");
        if (host_ok) {
            // The run below is written from these vectors element by element.
            if (flush_host.shared_down_bf16.size() != h || flush_host.routed.routed_bf16.size() != h ||
                flush_host.gated_bf16.size() != h) {
                fail("host_compare_flushed_gate", "the host's reference does not have 512 words in each vector");
                return;
            }
            fixtures::SublayerImage flushed_run = reference_image(like, flush_host);
            const float zero = 0.0f;
            memcpy(flushed_run.scratch.data() + like.layout.sig_f32, &zero, 4);
            size_t host_nonzero = 0;
            for (size_t d = 0; d < h; ++d) {
                const uint16_t gated = static_cast<uint16_t>(flush_host.shared_down_bf16[d] & 0x8000u);
                memcpy(flushed_run.scratch.data() + like.layout.gated_bf16 + d * 2, &gated, 2);
                flushed_run.out[d] = f32_to_bf16_rne(bf16_to_f32(flush_host.routed.routed_bf16[d]) + bf16_to_f32(gated));
                host_nonzero += (flush_host.gated_bf16[d] & 0x7fffu) != 0u ? 1u : 0u;
            }
            CHECK(host_nonzero > 0, "host_compare_flushed_gate", "the host's subnormal sigmoid must reach its gated vector");
            const float traced = fixtures::traced_sig_f32(flushed_run);
            fixtures::SublayerReference flush_anchored;
            // Every comparison below builds an image from the reference: without one the case ends.
            if (!fixtures::moe_sublayer_ref(shape, router, flush_shared, experts, x.data(), nullptr, flush_anchored, &traced)) {
                fail("host_compare_flushed_sig", "reference failed");
                return;
            }
            ExpStageDistance dist, unanchored;
            std::string where;
            CHECK(!first_image_difference(reference_image(flushed_run, flush_anchored), flushed_run, {}, {}, where, &dist) &&
                      dist.sig_ulp == 0u && dist.sig_rounds_apart && dist.silu_max_ulp == 0u,
                  "host_compare_flushed_sig",
                  "a flushed sigmoid is at distance 0, rounds apart from the host's, and anchors zeros: " + where);
            CHECK(first_image_difference(reference_image(flushed_run, flush_host), flushed_run, {}, {}, where, &unanchored) &&
                      starts_with(where, "gated_bf16") && unanchored.sig_ulp == 0u && unanchored.sig_rounds_apart,
                  "host_compare_flushed_unanchored", "anchored at the host's subnormal the run must differ at the gated vector: " + where);
            CHECK(first_image_difference(reference_image(flushed_run, flush_anchored), flushed_run, {}, {}, where) &&
                      starts_with(where, "sig_f32 element 0:"),
                  "host_compare_flushed_exact", "without a distance rule the flushed sigmoid is a difference: " + where);
            // The flush rule takes a zero for the host's subnormal, not any value: the smallest
            // normal number traced for it is as far as its bits are, and refused at the sigmoid.
            const float smallest_normal = f32_from_bits(0x00800000u);
            fixtures::SublayerReference normal_anchored;
            if (!fixtures::moe_sublayer_ref(shape, router, flush_shared, experts, x.data(), nullptr, normal_anchored,
                                            &smallest_normal)) {
                fail("host_compare_flushed_gate_normal", "reference failed");
                return;
            }
            const fixtures::SublayerImage normal_run = device_run(normal_anchored, smallest_normal);
            ExpStageDistance normal_dist;
            const uint32_t far = ulp_diff_f32(smallest_normal, flush_host.sig_f32);
            CHECK(first_image_difference(reference_image(normal_run, normal_anchored), normal_run, {}, {}, where, &normal_dist) &&
                      starts_with(where, "sig_f32 element 0:") && far > kExpMaxUlp && normal_dist.sig_ulp == far,
                  "host_compare_flushed_gate_normal",
                  "a normal sigmoid for the host's subnormal must be refused at its distance of " + std::to_string(far) +
                      ": " + where);
        }
        // The flush rule covers a subnormal on the host's side and nothing else: a device that
        // traces zero where the host's sigmoid is a normal number is as far off as it can be.
        const float zero = 0.0f;
        fixtures::SublayerReference at_zero;
        if (!fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, at_zero, &zero)) {
            fail("host_compare_zero_for_normal", "reference failed");
            return;
        }
        const fixtures::SublayerImage zero_run = device_run(at_zero, zero);
        ExpStageDistance dist;
        std::string where;
        CHECK(first_image_difference(reference_image(zero_run, at_zero), zero_run, {}, {}, where, &dist) &&
                  starts_with(where, "sig_f32 element 0:") && dist.sig_ulp == f32_bits(near.sig),
              "host_compare_zero_for_normal", where);
    }

    // The bound on the sigmoid: at it and one step past it on either side, each run with its
    // own anchor.
    for (const uint32_t ulps : {kExpMaxUlp, kExpMaxUlp + 1u}) {
        for (const bool up : {true, false}) {
            const float far = f32_from_bits(up ? f32_bits(near.sig) + ulps : f32_bits(near.sig) - ulps);
            const std::string step = std::string(up ? "+" : "-") + std::to_string(ulps) + " ULP: ";
            fixtures::SublayerReference ref;
            if (!fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, ref, &far)) {
                fail("host_compare_sig_bound", step + "reference failed");
                continue;
            }
            const fixtures::SublayerImage img = device_run(ref, far);
            ExpStageDistance dist;
            std::string where;
            const bool differs = first_image_difference(reference_image(img, ref), img, {}, {}, where, &dist);
            CHECK(differs == (ulps > kExpMaxUlp) && dist.sig_ulp == ulps && (!differs || starts_with(where, "sig_f32 element 0:")),
                  "host_compare_sig_bound", step + (differs ? where : std::string("no difference")));
        }
    }

    // The bound on SiLU, per rank and in the shared expert. The traced value is moved alone: the
    // stages after it are the device's own and stay as the reference has them.
    struct SiluWord {
        std::string where;
        uint64_t offset;
    };
    const MoeSublayerLayout &l = like.layout;
    const RoutedScratchLayout &r = l.routed_layout;
    // One word of every routed rank, then three of the shared expert.
    std::vector<SiluWord> words;
    for (uint32_t t = 0; t < 8; ++t) {
        const uint32_t i = 17 + 61 * t;
        words.push_back({"routed_silu_f32 rank " + std::to_string(t) + " element " + std::to_string(i) + ":",
                         l.routed + r.silu_f32 + t * r.inter_f32_stride + i * 4});
    }
    for (const uint32_t i : {0u, 300u, 511u}) {
        words.push_back({"shared_silu_f32 element " + std::to_string(i) + ":", l.shared_silu_f32 + i * 4});
    }
    // The expected image of the device's run, made once from the run as it was.
    const fixtures::SublayerImage want = reference_image(device, anchored);
    const auto word_at = [](const fixtures::SublayerImage &img, uint64_t offset) {
        uint32_t bits = 0;
        memcpy(&bits, img.scratch.data() + offset, 4);
        return bits;
    };
    // A copy of `from` with SiLU word `w` moved by `steps` FP32 steps, up or down in its bits.
    const auto moved = [&](fixtures::SublayerImage from, size_t w, int32_t steps) {
        const uint32_t bits = word_at(from, words[w].offset) + static_cast<uint32_t>(steps);
        memcpy(from.scratch.data() + words[w].offset, &bits, 4);
        return from;
    };
    for (size_t w = 0; w < words.size(); ++w) {
        // A normal number, and still one after the largest step either way: no flush rule and
        // no infinity takes part in the distances below.
        const uint32_t bits = word_at(device, words[w].offset);
        bool normal = true;
        for (const uint32_t b : {bits - (kExpMaxUlp + 1u), bits, bits + (kExpMaxUlp + 1u)}) {
            const uint32_t exponent = (b >> 23) & 0xffu;
            normal = normal && exponent != 0u && exponent != 0xffu;
        }
        CHECK(normal, "host_compare_silu_bound", words[w].where + " the fixture's SiLU value is not a normal number");
        for (const uint32_t ulps : {kExpMaxUlp, kExpMaxUlp + 1u}) {
            for (const bool up : {true, false}) {
                const fixtures::SublayerImage img = moved(device, w, up ? static_cast<int32_t>(ulps) : -static_cast<int32_t>(ulps));
                ExpStageDistance dist;
                std::string where;
                const bool differs = first_image_difference(want, img, {}, {}, where, &dist);
                // SiLU comes before the sigmoid: past the bound, the sigmoid is not reached.
                CHECK(differs == (ulps > kExpMaxUlp) && dist.silu_max_ulp == ulps &&
                          dist.sig_ulp == (differs ? 0u : ulp_diff_f32(near.across, near.sig)) &&
                          (!differs || starts_with(where, words[w].where.c_str())),
                      "host_compare_silu_bound",
                      words[w].where + " " + (up ? "+" : "-") + std::to_string(ulps) +
                          " ULP: " + (differs ? where : std::string("no difference")));
            }
        }
    }

    // Several SiLU values off at once: the distance reported is the largest of them wherever it
    // comes in the order of the regions, and the difference named is the first past the bound.
    {
        struct Step {
            size_t word;
            int32_t steps;
        };
        struct Together {
            const char *label;
            std::vector<Step> steps;
            uint32_t want_max;
            int first_past;  // index into `words` of the difference to name, -1 for none
        };
        const Together cases[] = {
            {"largest_first", {{0, 3}, {7, 1}, {9, -2}}, 3, -1},
            {"largest_last", {{0, 1}, {4, -2}, {9, 3}}, 3, -1},
            {"largest_between", {{1, -1}, {5, -3}, {6, 2}, {10, 1}}, 3, -1},
            {"past_in_a_rank", {{1, -1}, {2, 4}, {6, 2}}, 4, 2},
            {"past_in_the_shared", {{3, 2}, {8, -3}, {9, -4}}, 4, 9},
            {"two_past", {{2, -4}, {5, 4}, {10, 4}}, 4, 2},
        };
        for (const Together &c : cases) {
            fixtures::SublayerImage img = device;
            for (const Step &s : c.steps) img = moved(img, s.word, s.steps);
            ExpStageDistance dist;
            std::string where;
            const bool differs = first_image_difference(want, img, {}, {}, where, &dist);
            CHECK(differs == (c.first_past >= 0) && dist.silu_max_ulp == c.want_max &&
                      (!differs || starts_with(where, words[static_cast<size_t>(c.first_past)].where.c_str())),
                  "host_compare_silu_together",
                  std::string(c.label) + ": largest distance " + std::to_string(dist.silu_max_ulp) + ", " +
                      (differs ? where : std::string("no difference")));
        }
        // The sigmoid's distance and the SiLU's are kept apart: the sigmoid is the further off
        // here, and comes last.
        const float three_off = f32_from_bits(f32_bits(near.sig) + 3u);
        fixtures::SublayerReference ref;
        if (!fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, ref, &three_off)) {
            fail("host_compare_sig_and_silu", "reference failed");
            return;
        }
        const fixtures::SublayerImage run = device_run(ref, three_off);
        ExpStageDistance dist;
        std::string where;
        CHECK(!first_image_difference(reference_image(run, ref), moved(moved(run, 5, -2), 9, 1), {}, {}, where, &dist) &&
                  dist.sig_ulp == 3u && dist.silu_max_ulp == 2u,
              "host_compare_sig_and_silu",
              "sigmoid " + std::to_string(dist.sig_ulp) + " and SiLU " + std::to_string(dist.silu_max_ulp) + " ULP: " + where);
    }

    // A nonfinite value in an exp stage is not within any distance of a finite one.
    {
        for (const size_t w : {size_t{3}, size_t{9}}) {
            for (const uint32_t bits : {0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00001u}) {
                fixtures::SublayerImage img = device;
                memcpy(img.scratch.data() + words[w].offset, &bits, 4);
                ExpStageDistance dist;
                std::string where;
                CHECK(first_image_difference(want, img, {}, {}, where, &dist) && starts_with(where, words[w].where.c_str()) &&
                          dist.silu_max_ulp > kExpMaxUlp,
                      "host_compare_nonfinite_silu", words[w].where + " " + where);
            }
        }
        // A device that traced a nonfinite sigmoid, compared as a device test compares it: with
        // the reference anchored at what it traced.
        for (const uint32_t bits : {0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00001u}) {
            const float traced = f32_from_bits(bits);
            fixtures::SublayerReference traced_ref;
            if (!fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, traced_ref, &traced)) {
                fail("host_compare_nonfinite_sig", "reference failed");
                continue;
            }
            const fixtures::SublayerImage img = device_run(traced_ref, traced);
            ExpStageDistance dist;
            std::string where;
            CHECK(first_image_difference(reference_image(img, traced_ref), img, {}, {}, where, &dist) &&
                      starts_with(where, "sig_f32 element 0:") && dist.sig_ulp > kExpMaxUlp,
                  "host_compare_nonfinite_sig", where);
        }
        // A reference is for the run that traced its anchor. The one anchored at the value across
        // the boundary, against a run that traced the host's own sigmoid, would pass on that run's
        // gated vector and output if it were taken: it is refused, by distance and bit for bit.
        const fixtures::SublayerImage host_sig_run = device_run(at_host, near.sig);
        for (const bool by_distance : {true, false}) {
            ExpStageDistance dist;
            std::string where;
            CHECK(first_image_difference(want, host_sig_run, {}, {}, where, by_distance ? &dist : nullptr) &&
                      where.find("anchored at the sigmoid") != std::string::npos &&
                      where.find("the actual run traced") != std::string::npos,
                  "host_compare_anchor_of_another_run", where);
        }
    }

    // Every other stage is exact: one bit of one value is a difference, named where it is. The
    // stages that come before the sigmoid are reported before it is looked at, and the gated
    // vector and the output after it has passed by its distance.
    {
        struct ExactWord {
            const char *where;
            uint64_t offset;  // of the value's first byte in the scratch
        };
        const ExactWord exact[] = {
            {"logits_f32 element 200:", l.logits_f32 + 200 * 4},
            {"logits_bf16 element 31:", l.logits_bf16 + 31 * 2},
            {"routed_gate_up_f32 rank 7 element 1000:", l.routed + r.gate_up_f32 + 7 * r.gate_up_f32_stride + 1000 * 4},
            {"routed_gate_up_bf16 rank 0 element 511:", l.routed + r.gate_up_bf16 + 0 * r.gate_up_bf16_stride + 511 * 2},
            {"routed_mid_f32 rank 4 element 3:", l.routed + r.mid_f32 + 4 * r.inter_f32_stride + 3 * 4},
            {"routed_mid_bf16 rank 2 element 9:", l.routed + r.mid_bf16 + 2 * r.mid_bf16_stride + 9 * 2},
            {"routed_down_f32 rank 6 element 100:", l.routed + r.down_f32 + 6 * r.down_f32_stride + 100 * 4},
            {"routed_down_bf16 rank 1 element 0:", l.routed + r.down_bf16 + 1 * r.down_bf16_stride + 0 * 2},
            {"routed_terms_bf16 rank 0 element 77:", l.routed + r.terms_bf16 + 0 * r.terms_bf16_stride + 77 * 2},
            {"routed_terms_bf16 rank 3 element 255:", l.routed + r.terms_bf16 + 3 * r.terms_bf16_stride + 255 * 2},
            {"routed_terms_bf16 rank 7 element 511:", l.routed + r.terms_bf16 + 7 * r.terms_bf16_stride + 511 * 2},
            {"routed_sum_f32 element 64:", l.routed + r.sum_f32 + 64 * 4},
            {"routed_sum_bf16 element 5:", l.routed_sum_bf16 + 5 * 2},
            {"shared_gate_up_f32 element 700:", l.shared_gate_up_f32 + 700 * 4},
            {"shared_gate_up_bf16 element 1023:", l.shared_gate_up_bf16 + 1023 * 2},
            {"shared_mid_f32 element 12:", l.shared_mid_f32 + 12 * 4},
            {"shared_mid_bf16 element 400:", l.shared_mid_bf16 + 400 * 2},
            {"shared_down_f32 element 1:", l.shared_down_f32 + 1 * 4},
            {"shared_down_bf16 element 510:", l.shared_down_bf16 + 510 * 2},
            {"shared_gate_f32 element 0:", l.shared_gate_f32},
            {"shared_gate_bf16 element 0:", l.shared_gate_bf16},
            {"gated_bf16 element 333:", l.gated_bf16 + 333 * 2},
        };
        for (const ExactWord &e : exact) {
            // The lowest bit of the value, then the highest.
            for (const bool low : {true, false}) {
                fixtures::SublayerImage img = device;
                const bool f32 = std::string(e.where).find("_f32") != std::string::npos;
                img.scratch[e.offset + (low ? 0u : (f32 ? 3u : 1u))] ^= low ? 0x01u : 0x80u;
                ExpStageDistance dist;
                std::string where;
                CHECK(first_image_difference(want, img, {}, {}, where, &dist) && starts_with(where, e.where),
                      "host_compare_exact_stage", std::string(e.where) + " " + where);
            }
        }
        // +0.0 and -0.0 are different words: the gate's three pad rows hold +0.0 in both
        // precisions, and each turned to -0.0 is a difference.
        for (uint32_t row = 1; row < 4; ++row) {
            for (const bool f32 : {false, true}) {
                const uint64_t offset = f32 ? l.shared_gate_f32 + row * 4 : l.shared_gate_bf16 + row * 2;
                const std::string at = std::string(f32 ? "shared_gate_f32" : "shared_gate_bf16") + " element " +
                                       std::to_string(row) + ":";
                fixtures::SublayerImage img = device;
                const size_t sign_byte = offset + (f32 ? 3u : 1u);
                bool zero = true;
                for (size_t b = offset; b <= sign_byte; ++b) zero = zero && img.scratch[b] == 0u;
                img.scratch[sign_byte] ^= 0x80u;
                ExpStageDistance dist;
                std::string where;
                CHECK(zero && first_image_difference(want, img, {}, {}, where, &dist) && starts_with(where, at.c_str()),
                      "host_compare_exact_signed_zero", at + (zero ? " " + where : std::string(" is not +0.0")));
            }
        }
        // The output is compared last, its lowest bit and its sign each.
        for (const uint16_t flip : {uint16_t{0x0001u}, uint16_t{0x8000u}}) {
            fixtures::SublayerImage flipped = device;
            flipped.out[77] ^= flip;
            ExpStageDistance flipped_dist;
            std::string flipped_where;
            CHECK(first_image_difference(want, flipped, {}, {}, flipped_where, &flipped_dist) &&
                      starts_with(flipped_where, "out element 77:") &&
                      flipped_dist.sig_ulp == ulp_diff_f32(near.across, near.sig),
                  "host_compare_exact_out", flipped_where);
        }
        fixtures::SublayerImage img = device;
        img.out[77] ^= 0x0001u;
        ExpStageDistance dist;
        std::string where;
        img.scratch[l.gated_bf16 + 333 * 2] ^= 0x01u;
        CHECK(first_image_difference(want, img, {}, {}, where, &dist) && starts_with(where, "gated_bf16 element 333:"),
              "host_compare_exact_out", "the gated vector comes before the output: " + where);
    }

    // The same differences as fields: the stage, the rank where the stage has ranks, the
    // element and both values. A report is built from these, not from the line.
    using fixtures::ImageDifference;
    const uint32_t routes[8] = {40, 41, 42, 43, 44, 45, 46, 47};
    {
        fixtures::SublayerImage img = device;
        const uint64_t at = like.layout.routed + r.mid_bf16 + 2 * r.mid_bf16_stride + 9 * 2;
        img.scratch[at] ^= 0x01u;
        uint16_t want_word = 0, got_word = 0;
        memcpy(&want_word, device.scratch.data() + at, 2);
        memcpy(&got_word, img.scratch.data() + at, 2);
        ImageDifference diff;
        std::string where;
        ExpStageDistance dist;
        const bool differs = first_image_difference(reference_image(img, anchored), img, {}, {}, diff, &dist);
        const bool line_differs = first_image_difference(reference_image(img, anchored), img, {}, {}, where, &dist);
        CHECK(differs && diff.found && diff.located && diff.stage == "routed_mid_bf16" && diff.ranked && diff.rank == 2u &&
                  diff.element == 9u && diff.expected_bits == want_word && diff.actual_bits == got_word && line_differs &&
                  !where.empty() && diff.text == where,
              "difference_fields_ranked", diff.text);
        CHECK(diff.expert == 0u, "difference_fields_expert_unset", "the comparison does not know the routes");
        fixtures::name_expert(diff, routes, 8);
        CHECK(diff.expert == 42u, "difference_fields_expert", "rank 2 of the routes is expert 42");
        // A rank the routes do not have names no expert.
        ImageDifference beyond = diff;
        beyond.expert = 0;
        beyond.rank = 8;
        fixtures::name_expert(beyond, routes, 8);
        CHECK(beyond.expert == 0u, "difference_fields_expert_rank", "a rank past the routes must name no expert");

        // On a match the string overload preserves the last diagnostic, while the structured result resets.
        CHECK(!first_image_difference(device, device, {}, {}, where) && where == diff.text,
              "difference_line_preserved", "a match must leave the previous diagnostic intact");
        CHECK(!first_image_difference(device, device, {}, {}, diff) && !diff.found && diff.stage.empty() && !diff.located &&
                  !diff.ranked && diff.rank == 0u && diff.expert == 0u && diff.element == 0u && diff.expected_bits == 0u &&
                  diff.actual_bits == 0u && diff.text.empty(),
              "difference_fields_none", "a match must clear every field of the previous difference");
    }
    {
        fixtures::SublayerImage img = device;
        img.out[7] ^= 0x0100u;
        ImageDifference diff;
        CHECK(first_image_difference(device, img, {}, {}, diff) && diff.located && diff.stage == "out" && !diff.ranked &&
                  diff.rank == 0u && diff.element == 7u && diff.expected_bits == device.out[7] && diff.actual_bits == img.out[7],
              "difference_fields_out", diff.text);
        fixtures::name_expert(diff, routes, 8);
        CHECK(diff.expert == 0u, "difference_fields_out_expert", "the output has no rank and so no expert");
    }
    {
        // An exp stage past its bound: the host's value is the expected one.
        const float far = f32_from_bits(f32_bits(near.sig) + kExpMaxUlp + 1u);
        fixtures::SublayerReference ref;
        if (!fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, ref, &far)) {
            fail("difference_fields_exp", "reference failed");
            return;
        }
        const fixtures::SublayerImage img = device_run(ref, far);
        ImageDifference diff;
        ExpStageDistance dist;
        CHECK(first_image_difference(reference_image(img, ref), img, {}, {}, diff, &dist) && diff.located &&
                  diff.stage == "sig_f32" && !diff.ranked && diff.element == 0u && diff.expected_bits == f32_bits(near.sig) &&
                  diff.actual_bits == f32_bits(far),
              "difference_fields_exp", diff.text);
    }
    {
        // Images that cannot be compared value by value give a stage of their own and no value.
        fixtures::SublayerImage img = device;
        img.scratch.pop_back();
        ImageDifference diff;
        CHECK(first_image_difference(device, img, {}, {}, diff) && diff.found && diff.stage == "layout" && !diff.located &&
                  !diff.ranked && !diff.text.empty(),
              "difference_fields_layout", diff.text);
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

    // The kernels of the two paths: the control kernel on both projections, and
    // the measured candidates, which differ by projection.
    CHECK(f11_gemv_variant_name(sweep_path_variant(kControl, 0)) == "scalar_s256" &&
              f11_gemv_variant_name(sweep_path_variant(kControl, 1)) == "scalar_s256",
          "sweep_variant_control", "the control path must run the control kernel");
    CHECK(f11_gemv_variant_name(sweep_path_variant(kCandidate, 0)) == "dec4w_s0" &&
              f11_gemv_variant_name(sweep_path_variant(kCandidate, 1)) == "dec4b_s0",
          "sweep_variant_candidate", "the candidate path must run dec4w_s0 on gate/up and dec4b_s0 on down");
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
        // The cases below look up specific visits to alter. A broken enumeration may omit them.
        if (!ok || !sum.closed || complete.size() != 64) return;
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

// The counts and cost figures of the smoke run of the pinned checkpoint.
void test_smoke_accounting() {
    using namespace fixtures;
    using stbl::models::qwen4_moe::metal::F11VariantParity;

    // A single-expert run as run_single_expert_parity leaves it with both exception bindings and
    // the control kernels: decode checks on the standalone projections only.
    const auto full_trace = [](bool decode_checks) {
        ProjectionParityTrace t;
        t.ran_decode_checks = decode_checks;
        t.ran_global_exc = true;
        t.ran_controls = true;
        for (F11DecodeKind decode : kF11DecodeKinds) {
            for (uint32_t stage_words : kF11StageWordChoices) {
                if (decode == kF11ControlVariant.decode && stage_words == kF11ControlVariant.stage_words) continue;
                F11VariantParity v;
                v.variant = F11GemvVariant{decode, stage_words};
                v.ran_global_exc = true;
                t.variants.push_back(v);
            }
        }
        return t;
    };
    SingleExpertRunResult full;
    full.standalone_gate_up = full_trace(true);
    full.chained_gate_up = full.standalone_gate_up;
    full.standalone_down = full_trace(true);
    full.chained_down = full_trace(false);
    full.chained_swiglu.ran_global_exc = true;

    const ParityTally complete = complete_parity_tally();
    CHECK(complete.comparisons == 243u && complete.path_checks == 108u && complete.differing == 0u &&
              complete.path_mismatches == 0u,
          "smoke_tally_complete",
          std::to_string(complete.comparisons) + " comparisons and " + std::to_string(complete.path_checks) + " path checks");
    CHECK(tally_parity(full) == complete, "smoke_tally_full_run", "a run with everything on must count as the complete tally");

    // Whatever did not run is not counted, so a run that left something out is short.
    {
        SingleExpertRunResult r = full;
        r.standalone_down.variants.pop_back();
        const ParityTally t = tally_parity(r);
        CHECK(t.comparisons == complete.comparisons - 4u && t.path_checks == complete.path_checks - 2u,
              "smoke_tally_variant_missing", "a missing variant is four comparisons and two path checks");
    }
    {
        SingleExpertRunResult r = full;
        r.chained_down.variants[3].ran_global_exc = false;
        const ParityTally t = tally_parity(r);
        CHECK(t.comparisons == complete.comparisons - 2u && t.path_checks == complete.path_checks - 1u,
              "smoke_tally_variant_global_missing", "a variant without the global binding is two comparisons and a path check");
    }
    {
        SingleExpertRunResult r = full;
        r.standalone_gate_up.ran_global_exc = false;
        const ParityTally t = tally_parity(r);
        // The global decode, the control's two outputs and its path. The variants carry their own flag.
        CHECK(t.comparisons == complete.comparisons - 3u && t.path_checks == complete.path_checks - 1u,
              "smoke_tally_global_missing", "a projection without the global binding");
    }
    {
        SingleExpertRunResult r = full;
        r.standalone_down.ran_controls = false;
        CHECK(tally_parity(r).comparisons == complete.comparisons - 3u, "smoke_tally_control_missing",
              "the control kernels are a decode and two outputs");
        r = full;
        r.chained_down.ran_decode_checks = true;
        CHECK(tally_parity(r).comparisons == complete.comparisons + 3u, "smoke_tally_decode_counted",
              "decode checks count where they ran");
        r = full;
        r.chained_swiglu.ran_global_exc = false;
        CHECK(tally_parity(r).comparisons == complete.comparisons - 3u, "smoke_tally_swiglu_global_missing",
              "SwiGLU on the global binding is three comparisons");
    }

    // Differences: one per comparison that found any, and the path mismatches summed.
    {
        SingleExpertRunResult r = full;
        r.standalone_gate_up.bf16_vs_ref_f32_diffs = 5;
        r.standalone_down.variants[0].global_bf16_diffs = 1;
        r.chained_down.control_f11_vs_bf16_f32_diffs = 2;
        r.chained_swiglu.mid_bf16_diffs_f11_global_vs_bf16 = 7;
        r.standalone_down.control_global_path.mismatches = 3;
        r.chained_down.variants[5].bounded_path.mismatches = 4;
        const ParityTally t = tally_parity(r);
        CHECK(t.differing == 4u && t.path_mismatches == 7u && t.comparisons == complete.comparisons &&
                  t.path_checks == complete.path_checks,
              "smoke_tally_differences", std::to_string(t.differing) + " differing, " + std::to_string(t.path_mismatches) + " mismatches");
    }
    {
        // A counter of a comparison that did not run says nothing, and the copy of the gate/up
        // trace is not a second run.
        SingleExpertRunResult r = full;
        r.chained_down.decode_bounded_word_diffs = 9;
        r.chained_gate_up.bf16_vs_ref_bf16_diffs = 9;
        r.standalone_gate_up.ran_global_exc = false;
        r.standalone_gate_up.f11_global_vs_bf16_f32_diffs = 9;
        r.standalone_gate_up.control_global_path.mismatches = 9;
        const ParityTally t = tally_parity(r);
        CHECK(t.differing == 0u && t.path_mismatches == 0u, "smoke_tally_not_run", "a comparison that did not run cannot differ");
    }
    {
        SingleExpertRunResult r = full;
        r.chained_swiglu.silu_max_ulp_vs_host = kExpMaxUlp;
        CHECK(tally_parity(r).differing == 0u, "smoke_tally_silu_bound", "SiLU at the bound is not a difference");
        r.chained_swiglu.silu_max_ulp_vs_host = kExpMaxUlp + 1u;
        CHECK(tally_parity(r).differing == 1u, "smoke_tally_silu_past_bound", "SiLU past the bound is a difference");
    }

    // The exception rate of the highest-rate gate/up projection of the pinned checkpoint.
    CHECK(std::fabs(exception_rate(87570, 1024, 2048) - 87570.0 / 2097152.0) < 1e-15 && exception_rate(0, 2048, 512) == 0.0 &&
              exception_rate(5, 0, 512) == 0.0,
          "smoke_exception_rate", "exceptions over rows times k");

    // The cost figures, and what they decide for the full sweep.
    CostStat cost;
    CHECK(cost.mean() == 0.0 && sweep_host_reference_stride(cost) == kSweepHostReferenceSparseStride, "smoke_cost_empty",
          "no measurement must not put the host reference on every slot");
    cost.add(0.002);
    cost.add(0.004);
    cost.add(0.003);
    CHECK(cost.n == 3u && std::fabs(cost.mean() - 0.003) < 1e-12 && cost.max == 0.004, "smoke_cost_stat", "mean and max of three");
    CHECK(kSweepHostReferenceBudgetMs == 5.0 && kSweepHostReferenceSparseStride == 16u, "smoke_host_reference_rule",
          "the rule: under 5 ms on every slot, else on every 16th");
    const auto stride_at = [](double seconds) {
        CostStat c;
        c.add(seconds);
        return sweep_host_reference_stride(c);
    };
    CHECK(stride_at(0.0) == 1u && stride_at(0.0049) == 1u && stride_at(0.005) == 16u && stride_at(0.2) == 16u,
          "smoke_host_reference_stride", "the budget is exclusive");
    CHECK(stride_at(-0.001) == 16u && stride_at(std::nan("")) == 16u && stride_at(INFINITY) == 16u,
          "smoke_host_reference_stride_invalid", "a mean that is not a time must give the sparse stride");
    // The mean decides, not the slowest slot.
    CostStat mixed;
    mixed.add(0.001);
    mixed.add(0.008);
    CHECK(sweep_host_reference_stride(mixed) == 1u, "smoke_host_reference_stride_mean", "a mean of 4.5 ms is under the budget");
}

void test_full_walk() {
    using namespace fixtures;
    stbl::models::qwen4_moe::metal::RouteSelection host, device;
    host.top_k = device.top_k = 8;
    host.expert_ids[3] = device.expert_ids[3] = 77;
    CHECK(!route_difference(host, device).found, "full_routes_match", "identical routes");
    device.weights[3] = -0.0f;
    auto route = route_difference(host, device);
    CHECK(route.ranked && route.rank == 3 && route.expert == 77 && route.stage == "route_weight_f32" &&
              route.actual_bits == 0x80000000u, "full_route_weight", "signed zero in a route weight");
    device.expert_ids[3] = 21;
    route = route_difference(host, device);
    CHECK(route.ranked && route.rank == 3 && route.expert == 21 && route.stage == "routes" &&
              route.expected_bits == 77 && route.actual_bits == 21, "full_route_id", "the expert differs before its weight");
    CoverageLedger ledger;
    SweepTotals totals;
    FullFailures failures;
    SweepChecks checks{ledger, totals, failures};
    const SweepTarget target{ExpertGroup::kMtp, 0, 19};
    const uint16_t a[] = {0, 1, 0x7f80};
    const uint16_t b[] = {0, 0, 0x7f80};
    const float x[] = {0.0f, 1.0f, INFINITY};
    const float y[] = {-0.0f, 1.0f, INFINITY};
    checks.outputs(target, 1, "candidate", 3, x, a, y, b);
    CHECK(totals.f32_diffs == 1 && totals.bf16_diffs == 1 && totals.nonfinite == 2 && failures.count == 4 &&
              failures.first.size() == 4 && failures.first[0].target == target && failures.first[0].projection == 1 &&
              failures.first[0].difference.actual_bits == 0x80000000u && failures.first[1].difference.element == 1,
          "full_exact", "signed zero, a BF16 bit and matching infinities");
    const uint32_t paths[] = {2, 9 | kF11PathDirectBit, 3};
    checks.path_words(target, 0, SweepPath::kControl, {}, {2, 9, 4}, paths);
    const auto &t = totals.paths[0][0];
    CHECK(t.groups == 3 && t.mismatches == 2 && t.predicted_direct == 0 && t.gpu_direct == 1 && t.max_words == 9 &&
              t.exception_words == 14 &&
              failures.count == 5 && failures.first.back().difference.element == 1 &&
              failures.first.back().difference.expected_bits == 9 && failures.first.back().difference.actual_bits == paths[1],
          "full_path_words", "both mismatches count and the first names its SIMD-group");
    for (int i = 0; i < 5; ++i) checks.outputs(target, 0, "control", 3, x, a, y, b);
    CHECK(failures.count == 25 && failures.first.size() == 16 && failures.first.front().projection == 1,
          "full_failure_limit", "only the first 16 failures are retained");

    const auto pinned = qwen4_pinned_coverage();
    std::vector<FullLayer> layers;
    CoverageSummary coverage;
    FullFailures bad;
    for (const auto &g : pinned.groups) {
        for (uint32_t l = 0; l < g.layers; ++l) {
            layers.emplace_back(g.group, l);
            auto &row = layers.back();
            row.projections.slots = 256;
            row.projections.host_comparisons = 512;
            row.projections.output_comparisons = 1536;
            for (auto &path : row.projections.paths) {
                path[0].checks = path[1].checks = 256;
                path[0].groups = 256 * 256;
                path[1].groups = 256 * 512;
            }
        }
    }
    const auto pass = [&](const char *part) { return full_passed(part, pinned, coverage, layers, bad); };
    coverage.closed = true;
    CHECK(pass("projections") && !pass("all") && !pass("sublayers"), "full_projections_only", "missing sublayers");
    RealSublayerResult sub;
    sub.passed = sub.ran_host_reference = sub.host_compared = sub.routes_match_host = true;
    sub.dispatches_as_planned = sub.slot_layouts_as_planned = sub.routes_same_in_every_run = true;
    sub.f11_control_compared = sub.f11_candidate_compared = sub.untraced_compared = true;
    for (auto &row : layers) {
        if (row.group != ExpertGroup::kMain) continue;
        sub.layer = row.layer;
        for (uint32_t n = 0; n < 2; ++n) {
            for (uint32_t i = 0; i < 8; ++i) sub.expert_ids[i] = n + i;
            row.record(n, sub, bad);
        }
    }
    coverage.closed = false;
    CHECK(!pass("all") && pass("sublayers") && !pass("projections"), "full_open_ledger", "no projection coverage");
    coverage.closed = true;
    CHECK(pass("all") && layers[0].experts.size() == 9 && !pass("unknown"), "full_complete", "40 layers, two inputs each");
    --layers.back().projections.paths[1][1].groups;
    CHECK(!pass("all"), "full_short_path", "MTP candidate missed a group");
    ++layers.back().projections.paths[1][1].groups;
    --layers[0].projections.host_comparisons;
    CHECK(!pass("all"), "full_short_host", "a slot without its host check");
    ++layers[0].projections.host_comparisons;
    --layers[0].projections.output_comparisons;
    CHECK(!pass("all"), "full_short_output", "path words cannot stand in for an output comparison");
    ++layers[0].projections.output_comparisons;
    layers[1].layer = 0;
    CHECK(!pass("all"), "full_duplicate_layer", "80 inputs alone do not prove 40 distinct layers");
    layers[1].layer = 1;
    sub.layer = 0;
    layers[0].record(1, sub, bad);
    CHECK(!pass("all") && bad.count == 1, "full_duplicate_input", "repeated input");
    FullLayer row(ExpertGroup::kMain, 0);
    sub.ran_host_reference = false;
    row.record(0, sub, bad);
    CHECK(row.failed == 1 && bad.count == 2, "full_missing_anchor", "a sublayer without the host comparison");
    {
        // A host reference that was attempted but not compared (the host's routes differ, or it
        // could not be computed) is not a pass either, and neither is a run that did not hold
        // its dispatch, layout or route checks; each is reported under its own stage.
        FullFailures more;
        RealSublayerResult attempted = sub;
        attempted.ran_host_reference = true;
        attempted.host_compared = false;
        FullLayer one(ExpertGroup::kMain, 0);
        one.record(0, attempted, more);
        CHECK(one.failed == 1 && more.count == 1 && more.first.back().difference.stage == "host_reference",
              "full_uncompared_host_reference", "attempted but not compared");
        RealSublayerResult planned = sub;
        planned.ran_host_reference = planned.host_compared = true;
        planned.dispatches_as_planned = false;
        one.record(1, planned, more);
        CHECK(one.failed == 2 && more.count == 2 && more.first.back().difference.stage == "dispatches",
              "full_dispatches_not_as_planned", "a sublayer whose dispatches differ from its plan");
        RealSublayerResult untraced = sub;
        untraced.ran_host_reference = untraced.host_compared = true;
        untraced.untraced_vs_traced.found = true;
        untraced.untraced_vs_traced.stage = "out";
        FullLayer two(ExpertGroup::kMain, 0);
        two.record(0, untraced, more);
        CHECK(two.failed == 1 && more.count == 3 && more.first.back().comparison == "untraced",
              "full_untraced_difference", "the run without trace against the traced run");
        // A comparison of the device's runs that did not run leaves a difference that found
        // nothing: each of the three missing is a failure of its own, though nothing differs.
        CHECK(device_runs_held(untraced) == false && device_runs_held(planned) == false, "full_runs_held_premise",
              "a difference or a broken plan must not hold");
        const char *const names[3] = {"full_missing_control_comparison", "full_missing_candidate_comparison",
                                      "full_missing_untraced_comparison"};
        for (int missing = 0; missing < 3; ++missing) {
            RealSublayerResult skipped = sub;
            skipped.ran_host_reference = skipped.host_compared = true;
            CHECK(device_runs_held(skipped), names[missing], "the fixture must hold with every comparison run");
            bool *const flag[3] = {&skipped.f11_control_compared, &skipped.f11_candidate_compared, &skipped.untraced_compared};
            *flag[missing] = false;
            FullLayer three(ExpertGroup::kMain, 0);
            const auto before = more.count;
            three.record(0, skipped, more);
            CHECK(!device_runs_held(skipped) && three.failed == 1 && more.count == before + 1 &&
                      more.first.back().difference.stage == "comparisons",
                  names[missing], "a comparison that did not run passed as one that found nothing");
        }
    }
    auto &diff = sub.f11_candidate_vs_bf16;
    diff.stage = "routed_down_f32";
    diff.found = diff.ranked = diff.located = true;
    diff.rank = 3;
    diff.expert = 107;
    diff.element = 35;
    row.record(1, sub, bad);
    CHECK(bad.count == 3 && bad.first.back().target.expert == 107 && bad.first.back().projection == 1 &&
              bad.first.back().difference.rank == 3 && bad.first.back().difference.element == 35,
          "full_ranked_failure", "rank, expert, projection and element");
}

// What real_sublayer.h checks around a sublayer of the checkpoint that a host can run: the
// tensors it reads for the host reference, the slots the store gives it, the comparison of the
// BF16 run with the host reference, and the figures a full report gathers from many.
void test_real_sublayer_checks() {
    using namespace stbl::models::qwen4_moe::metal;
    using fixtures::compare_with_host;
    using fixtures::RealSublayerResult;
    ComputeError err;
    const auto has = [](const std::string &s, const char *part) { return s.find(part) != std::string::npos; };

    // The host reference's tensors: every word finite, whatever the shape says.
    {
        using fixtures::nonfinite_source_fault;
        // The largest finite values, the smallest subnormals and both zeros.
        const std::vector<uint16_t> finite = {0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x7f7fu, 0xff7fu, 0x3f80u};
        CHECK(nonfinite_source_fault("t", finite).empty(), "host_source_finite", nonfinite_source_fault("t", finite));
        for (const uint16_t bad : {uint16_t{0x7f80u}, uint16_t{0xff80u}, uint16_t{0x7fc0u}, uint16_t{0xffc1u}, uint16_t{0x7f81u}}) {
            std::vector<uint16_t> words = finite;
            words.push_back(0x3f80u);
            words.push_back(bad);
            words.push_back(0x3f80u);
            char want[64];
            snprintf(want, sizeof want, "0x%04x at word 8", bad);
            const std::string fault = nonfinite_source_fault("mlp.gate.weight", words);
            CHECK(has(fault, "mlp.gate.weight") && has(fault, want), "host_source_nonfinite",
                  fault.empty() ? "word " + std::to_string(bad) + " was taken as a finite value" : fault);
        }
    }

    // The slot the store gives for an expert must be that expert's, of that layer and group.
    {
        using fixtures::expert_slot_fault;
        using stbl::metal::weights::ExpertGroup;
        stbl::metal::weights::ExpertDescriptor desc;
        desc.group = ExpertGroup::kMain;
        desc.group_layer = 12;
        desc.expert = 77;
        CHECK(expert_slot_fault(desc, ExpertGroup::kMain, 12, 77).empty(), "slot_identity_same",
              expert_slot_fault(desc, ExpertGroup::kMain, 12, 77));
        CHECK(has(expert_slot_fault(desc, ExpertGroup::kMain, 12, 78), "expert 77 of main layer 12 for expert 78"),
              "slot_identity_expert", "another expert was taken");
        CHECK(has(expert_slot_fault(desc, ExpertGroup::kMain, 13, 77), "for expert 77 of main layer 13"),
              "slot_identity_layer", "another layer was taken");
        CHECK(has(expert_slot_fault(desc, ExpertGroup::kMtp, 12, 77), "for expert 77 of mtp layer 12"),
              "slot_identity_group", "another group was taken");
    }

    // A sublayer, its host reference, and a BF16 run that is that reference laid out like a
    // fully traced run.
    MoeSublayerShape shape;
    shape.routed.hidden = 512;
    shape.routed.inter = 512;
    shape.shared_inter = 512;
    const int32_t hidden = shape.routed.hidden;
    const size_t h = 512;
    const std::vector<uint32_t> loaded = {0, 3, 17, 31, 42, 64, 77, 99, 128, 129, 150, 200, 201, 230, 254, 255};
    const auto scenarios = fixtures::sublayer_scenarios(loaded, 5, 9301ull);
    const auto experts = fixtures::make_routed_experts(hidden, shape.routed.inter, loaded, 9302ull, 0.03);
    const auto x = fixtures::make_sublayer_input(hidden, 9303ull);
    const auto router = fixtures::make_router(hidden, 256, scenarios[0].rows, fixtures::kUnloadedBoost, 9304ull);
    const fixtures::SharedExpertWeights shared = fixtures::make_shared_expert(hidden, shape.shared_inter, 0.0f, 9305ull);
    fixtures::SublayerReference ref;
    const bool ref_ok = fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, ref);
    CHECK(ref_ok && ref.routes.top_k == 8u, "real_host_ref", "the reference failed");
    if (!ref_ok) return;
    const RouteSelection routes = ref.routes;
    fixtures::SublayerImage like;
    like.shape = shape;
    CHECK(moe_sublayer_layout(shape, kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated, like.layout, err), "real_host_layout",
          err.format());
    like.scratch.assign(like.layout.total_bytes, fixtures::kRunScratchCanary);
    like.out.assign(h, 0xEEEEu);
    fixtures::SublayerImage run = reference_image(like, ref);
    run.sig_anchored = false;
    run.sig_anchor_bits = 0;
    const auto fresh = [&]() {
        RealSublayerResult r;
        for (uint32_t t = 0; t < 8; ++t) r.expert_ids[t] = routes.expert_ids[t];
        return r;
    };

    RealSublayerResult good = fresh();
    compare_with_host(run, routes, ref, true, good);
    CHECK(good.host_compared && good.routes_match_host && !good.bf16_vs_host.found && good.host_reference_error.empty() &&
              good.unanchored_class == "none" && good.silu_values == 8u * 512u + 512u &&
              good.exp_vs_host.silu_max_ulp == 0u && !good.exp_vs_host.sig_rounds_apart,
          "real_host_compare_holds", good.bf16_vs_host.text + good.host_reference_error);

    // The host cannot select routes: no routes were built, so there is no count of experts to
    // compare, and the failure is the reference's.
    {
        const std::vector<uint16_t> nan_router(router.size(), 0x7fc0u);
        fixtures::SublayerReference none;
        const bool none_ok = fixtures::moe_sublayer_ref(shape, nan_router, shared, experts, x.data(), nullptr, none);
        CHECK(!none_ok && none.routes.top_k == 0u, "real_host_no_routes_premise",
              "a router of NaNs must leave the host without routes");
        RealSublayerResult r = fresh();
        compare_with_host(run, routes, none, none_ok, r);
        CHECK(!r.host_compared && !r.routes_match_host && r.bf16_vs_host.found && r.bf16_vs_host.stage == "host_reference" &&
                  has(r.host_reference_error, "could not select routes") && !has(r.bf16_vs_host.text, "numbers of experts"),
              "real_host_no_routes", r.bf16_vs_host.stage + ": " + r.bf16_vs_host.text);
        // Routes the host did select and the device did not are still a route difference.
        RouteSelection other = routes;
        other.expert_ids[2] = 99u;
        r = fresh();
        compare_with_host(run, other, ref, true, r);
        CHECK(!r.host_compared && r.bf16_vs_host.stage == "routes" && r.bf16_vs_host.rank == 2u &&
                  has(r.host_reference_error, "the host selects routes"),
              "real_host_other_routes", r.bf16_vs_host.text);
    }

    // A traced layout that lost a region it must have, its scratch shrunk to match: image_fault
    // takes it, and the reference must not be written into it.
    {
        fixtures::SublayerImage lost = run;
        lost.layout.gated_bf16 = kNoScratchRegion;
        lost.layout.total_bytes -= h * 2u;
        lost.scratch.resize(lost.layout.total_bytes);
        const std::string tiled = fixtures::image_fault(lost, fixtures::sublayer_regions(lost.layout, shape), "actual");
        CHECK(tiled.empty(), "real_host_lost_region_premise", "image_fault refuses the layout: " + tiled);
        RealSublayerResult r = fresh();
        compare_with_host(lost, routes, ref, true, r);
        CHECK(!r.host_compared && r.bf16_vs_host.found && r.bf16_vs_host.stage == "layout" &&
                  has(r.host_reference_error, "region gated_bf16 is not in the layout") && !r.unanchored_compared,
              "real_host_lost_gated", r.bf16_vs_host.text);
        lost = run;
        lost.layout.routed_layout.silu_f32 = kNoScratchRegion;
        r = fresh();
        compare_with_host(lost, routes, ref, true, r);
        CHECK(!r.host_compared && r.bf16_vs_host.stage == "layout" && has(r.host_reference_error, "routed_silu_f32") &&
                  r.silu_values == 0u,
              "real_host_lost_silu", r.bf16_vs_host.text);
        lost = run;
        lost.layout.sig_f32 = lost.layout.total_bytes - 2u;
        r = fresh();
        compare_with_host(lost, routes, ref, true, r);
        CHECK(!r.host_compared && r.bf16_vs_host.stage == "layout" && has(r.host_reference_error, "sig_f32 runs past"),
              "real_host_region_past_end", r.bf16_vs_host.text);
        lost = run;
        lost.layout.routed_layout.down_bf16_stride = lost.layout.total_bytes / 4u;
        r = fresh();
        compare_with_host(lost, routes, ref, true, r);
        CHECK(!r.host_compared && has(r.host_reference_error, "routed_down_bf16 runs past"), "real_host_ranked_past_end",
              r.bf16_vs_host.text);
        lost = run;
        lost.scratch.pop_back();
        r = fresh();
        compare_with_host(lost, routes, ref, true, r);
        CHECK(!r.host_compared && r.bf16_vs_host.stage == "layout", "real_host_short_scratch", r.bf16_vs_host.text);
        // A reference shorter than the shape is the reference's fault.
        fixtures::SublayerReference short_ref = ref;
        short_ref.routed.silu_f32[5].pop_back();
        r = fresh();
        compare_with_host(run, routes, short_ref, true, r);
        CHECK(!r.host_compared && r.bf16_vs_host.stage == "host_reference" &&
                  has(r.host_reference_error, "routed_silu_f32 is short at rank 5"),
              "real_host_short_reference", r.bf16_vs_host.text);
    }

    // The figures of a full report: a comparison that failed on a SiLU value no exp gives has
    // measured it at the largest distance there is, and it must not reach the maxima of the
    // comparisons that held.
    {
        fixtures::SublayerImage nan_run = run;
        const uint64_t at = run.layout.routed + run.layout.routed_layout.silu_f32;
        const uint32_t nan_bits = 0x7fc00000u;
        memcpy(nan_run.scratch.data() + at, &nan_bits, 4);
        RealSublayerResult bad = fresh();
        compare_with_host(nan_run, routes, ref, true, bad);
        CHECK(bad.host_compared && bad.bf16_vs_host.found && bad.bf16_vs_host.stage == "routed_silu_f32" &&
                  bad.exp_vs_host.silu_max_ulp > kExpMaxUlp,
              "real_host_nan_silu", bad.bf16_vs_host.text + ", SiLU " + std::to_string(bad.exp_vs_host.silu_max_ulp) + " ULP");
        RealSublayerResult apart = good;
        apart.bf16_vs_host.found = true;
        apart.exp_vs_host.sig_ulp = 9u;
        apart.exp_vs_host.sig_rounds_apart = true;
        RealSublayerResult held = good;
        held.exp_vs_host.silu_max_ulp = 2u;
        held.exp_vs_host.sig_ulp = 1u;
        RealSublayerResult uncompared = fresh();
        uncompared.exp_vs_host.silu_max_ulp = 77u;
        fixtures::HostExpTally tally;
        for (const RealSublayerResult *r : {&bad, &held, &apart, &good, &uncompared}) tally.add(*r);
        CHECK(tally.compared == 4u && tally.matched == 2u && tally.silu_max_ulp == 2u && tally.sig_max_ulp == 1u &&
                  tally.sig_rounds_apart == 0u && tally.differing == 2u &&
                  tally.differing_silu_max_ulp == bad.exp_vs_host.silu_max_ulp && tally.differing_sig_max_ulp == 9u &&
                  tally.differing_sig_rounds_apart == 1u,
              "real_host_tally_apart",
              "matched " + std::to_string(tally.matched) + " with SiLU " + std::to_string(tally.silu_max_ulp) + ", sigmoid " +
                  std::to_string(tally.sig_max_ulp) + ", " + std::to_string(tally.sig_rounds_apart) + " rounded apart");
    }

    // The underflow rule (docs/metal/numerical-contract.md): where the weighted sum, the gate or
    // the final add reads or produces an FP32 subnormal, a device may give the zero of its sign.
    // Each device run below is the host reference with the device's values written in by hand
    // from that rule, not taken from the executions the comparison builds (flushed_tails).
    {
        const auto is_subnormal = [](float v) { return (f32_bits(v) & 0x7f800000u) == 0u && (f32_bits(v) & 0x007fffffu) != 0u; };
        const auto signed_zero = [](float v) { return static_cast<uint16_t>((f32_bits(v) >> 16) & 0x8000u); };
        const auto put16 = [](fixtures::SublayerImage &img, uint64_t at, uint16_t w) { memcpy(img.scratch.data() + at, &w, 2); };
        // The host reference of the fixture with the gate `gate`, on the fixture's routes.
        const auto reference_at = [&](uint16_t gate, fixtures::SublayerReference &out) {
            fixtures::SharedExpertWeights gated_shared = shared;
            gated_shared.gate_row = fixtures::exact_gate_row(hidden, gate);
            return fixtures::moe_sublayer_ref(shape, router, gated_shared, experts, x.data(), nullptr, out) &&
                   out.gate_bf16 == gate && !fixtures::route_difference(out.routes, routes).found;
        };
        // The weighted sum and the combine of `rf` computed again on the host, after its routed or
        // shared values were changed.
        const auto recompute = [&](fixtures::SublayerReference &rf) {
            std::vector<uint16_t> down(h * 8), terms(h * 8);
            for (uint32_t t = 0; t < 8; ++t) memcpy(down.data() + h * t, rf.routed.down_bf16[t].data(), h * 2);
            weighted_sum_bf16_ref(down.data(), h, 8, hidden, rf.routes.weights, rf.routed.routed_bf16.data(),
                                  rf.routed.sum_f32.data(), terms.data(), h);
            for (uint32_t t = 0; t < 8; ++t) {
                rf.routed.terms_bf16[t].assign(terms.begin() + static_cast<ptrdiff_t>(h * t),
                                               terms.begin() + static_cast<ptrdiff_t>(h * (t + 1)));
            }
            moe_combine_ref(rf.gate_bf16, rf.shared_down_bf16.data(), rf.routed.routed_bf16.data(), hidden, rf.out_bf16.data(),
                            rf.gated_bf16.data(), &rf.sig_f32);
        };
        const auto as_run = [&](const fixtures::SublayerReference &rf) {
            fixtures::SublayerImage img = reference_image(like, rf);
            img.sig_anchored = false;  // a run, not a reference
            img.sig_anchor_bits = 0;
            return img;
        };
        // Routed sums small enough that a flushed gated value can reach the output.
        const auto tiny_routed = [&](const fixtures::SublayerReference &rf) {
            uint64_t n = 0;
            for (uint16_t w : rf.routed.routed_bf16) n += std::fabs(bf16_to_f32(w)) < std::ldexp(1.0f, -100) ? 1u : 0u;
            return n;
        };
        const MoeSublayerLayout &lay = run.layout;
        const RoutedScratchLayout &rl = lay.routed_layout;

        // FTZ alone. At s = -87 the sigmoid is a normal 1.6e-38, so the gated product of every
        // shared value below about 0.7 is an FP32 subnormal; elements 16 to 47 get such values,
        // of both signs. Element 7: rank 0's routed value is 2^-126, the smallest normal, and its
        // product with a weight below 1 a subnormal. Element 9: every routed value is +0.0, so
        // the routed sum is +0.0, and a shared value of -0.01 makes the gated value a negative
        // subnormal that the output holds alone.
        fixtures::SublayerReference ftz_ref;
        const bool ftz_ok = reference_at(f32_to_bf16_rne(-87.0f), ftz_ref);
        CHECK(ftz_ok, "underflow_ftz_reference", "the reference failed or took other routes");
        if (!ftz_ok) return;
        ftz_ref.routed.down_bf16[0][7] = 0x0080u;
        ftz_ref.routed.down_f32[0][7] = bf16_to_f32(0x0080u);
        for (uint32_t t = 0; t < 8; ++t) {
            ftz_ref.routed.down_bf16[t][9] = 0x0000u;
            ftz_ref.routed.down_f32[t][9] = 0.0f;
        }
        for (size_t d = 16; d < 48; ++d) {
            ftz_ref.shared_down_bf16[d] = f32_to_bf16_rne((d % 2 ? -0.001f : 0.001f) * static_cast<float>(d - 15));
            ftz_ref.shared_down_f32[d] = bf16_to_f32(ftz_ref.shared_down_bf16[d]);
        }
        ftz_ref.shared_down_bf16[9] = f32_to_bf16_rne(-0.01f);
        ftz_ref.shared_down_f32[9] = bf16_to_f32(ftz_ref.shared_down_bf16[9]);
        recompute(ftz_ref);
        const float sig_b = bf16_to_f32(f32_to_bf16_rne(ftz_ref.sig_f32));
        const float w0 = bf16_to_f32(f32_to_bf16_rne(ftz_ref.routes.weights[0]));
        const float p7 = bf16_to_f32(0x0080u) * w0;
        uint64_t subnormal_terms = 0;
        for (uint32_t t = 0; t < 8; ++t) {
            const float w = bf16_to_f32(f32_to_bf16_rne(ftz_ref.routes.weights[t]));
            for (size_t d = 0; d < h; ++d) subnormal_terms += is_subnormal(bf16_to_f32(ftz_ref.routed.down_bf16[t][d]) * w) ? 1u : 0u;
        }
        fixtures::SublayerImage ftz_run = as_run(ftz_ref);
        std::vector<bool> touched(h, false);
        uint64_t gated_flushed = 0;
        size_t first_flushed = h, first_normal = h;
        for (size_t d = 0; d < h; ++d) {
            const float p = sig_b * bf16_to_f32(ftz_ref.shared_down_bf16[d]);
            const bool nonzero = (ftz_ref.gated_bf16[d] & 0x7fffu) != 0u;
            if (is_subnormal(p) && nonzero) {
                put16(ftz_run, lay.gated_bf16 + d * 2, signed_zero(p));
                touched[d] = true;
                ++gated_flushed;
                if (first_flushed == h && d != 9) first_flushed = d;
            } else if (!is_subnormal(p) && nonzero && first_normal == h) {
                first_normal = d;
            }
        }
        put16(ftz_run, lay.routed + rl.terms_bf16 + 7 * 2, signed_zero(p7));
        touched[7] = true;
        // +0.0 + -0.0 is +0.0: the zero of the host's sign would be -0.0.
        ftz_run.out[9] = 0x0000u;
        const uint64_t ftz_elements = static_cast<uint64_t>(std::count(touched.begin(), touched.end(), true));
        const bool ftz_premise =
            (f32_bits(ftz_ref.sig_f32) & 0x7f800000u) != 0u && ftz_ref.sig_f32 < 2e-38f && is_subnormal(p7) &&
                  (ftz_ref.routed.terms_bf16[0][7] & 0x7fffu) != 0u && subnormal_terms == 1u &&
                  is_subnormal(sig_b * bf16_to_f32(ftz_ref.shared_down_bf16[9])) && (ftz_ref.gated_bf16[9] & 0x8000u) != 0u &&
                  (ftz_ref.gated_bf16[9] & 0x7fffu) != 0u && ftz_ref.out_bf16[9] == ftz_ref.gated_bf16[9] &&
                  ftz_ref.routed.routed_bf16[9] == 0x0000u && tiny_routed(ftz_ref) == 1u && gated_flushed > 16u &&
                  first_flushed < h && first_normal < h;
        CHECK(ftz_premise, "underflow_ftz_premise",
              "the fixture must give a normal sigmoid, one subnormal term at element 7, a negative subnormal gated "
              "value alone in the output at element 9, and gated products of both kinds");
        if (!ftz_premise) return;

        // The run is taken, every flush counted where the rule put it.
        RealSublayerResult ftz_r = fresh();
        compare_with_host(ftz_run, routes, ftz_ref, true, ftz_r);
        const fixtures::UnderflowFlushes &f = ftz_r.flushes_vs_host;
        CHECK(ftz_r.host_compared && !ftz_r.bf16_vs_host.found && f.elements_ftz == ftz_elements && f.elements_ftz_daz == 0u &&
                  f.terms_bf16 == 1u && f.sum_f32 == 0u && f.sum_bf16 == 0u && f.gated_bf16 == gated_flushed && f.out == 1u &&
                  ftz_r.unanchored_class == "underflow_flush" && ftz_r.unanchored_gated_diffs == gated_flushed &&
                  ftz_r.unanchored_out_diffs == 1u,
              "underflow_ftz_taken",
              ftz_r.bf16_vs_host.text + "; elements " + std::to_string(f.elements_ftz) + " of " + std::to_string(ftz_elements) +
                  ", gated " + std::to_string(f.gated_bf16) + " of " + std::to_string(gated_flushed) + ", " + ftz_r.unanchored_class);
        // Without the flushed executions the same run differs at its first flush.
        fixtures::ImageDifference bare;
        CHECK(first_image_difference(reference_image(ftz_run, ftz_ref), ftz_run, {}, {}, bare) &&
                  bare.stage == "routed_terms_bf16" && bare.rank == 0u && bare.element == 7u,
              "underflow_ftz_needs_rule", bare.text);
        // Executions that do not hold every value of the shape are refused before any is read.
        fixtures::SublayerImage short_tails = reference_image(ftz_run, ftz_ref);
        short_tails.flushed = fixtures::flushed_tails(shape, ftz_ref);
        short_tails.flushed[1].out.pop_back();
        CHECK(first_image_difference(short_tails, ftz_run, {}, {}, bare) && bare.stage == "layout" && has(bare.text, "ftz_daz"),
              "underflow_short_execution", bare.text);

        // Any other value is still a difference, where it is.
        const auto rejected = [&](const fixtures::SublayerImage &img, const char *stage, uint64_t element, const char *tag,
                                  RealSublayerResult *keep = nullptr) {
            RealSublayerResult r = fresh();
            compare_with_host(img, routes, ftz_ref, true, r);
            CHECK(r.host_compared && r.bf16_vs_host.found && r.bf16_vs_host.stage == stage && r.bf16_vs_host.element == element &&
                      r.unanchored_class == "unexplained",
                  tag, r.bf16_vs_host.found ? r.bf16_vs_host.text : "no difference");
            if (keep) *keep = r;
        };
        const uint64_t g_at = lay.gated_bf16 + first_flushed * 2;
        const float g_p = sig_b * bf16_to_f32(ftz_ref.shared_down_bf16[first_flushed]);
        const uint16_t g_ieee = ftz_ref.gated_bf16[first_flushed];
        fixtures::SublayerImage bad = ftz_run;
        put16(bad, g_at, static_cast<uint16_t>(signed_zero(g_p) ^ 0x8000u));
        RealSublayerResult wrong_sign;
        rejected(bad, "gated_bf16", first_flushed, "underflow_gated_wrong_sign", &wrong_sign);
        bad = ftz_run;
        put16(bad, g_at, static_cast<uint16_t>((g_ieee & 0x8000u) | 0x0080u));
        rejected(bad, "gated_bf16", first_flushed, "underflow_gated_normal");
        bad = ftz_run;
        put16(bad, g_at, static_cast<uint16_t>((g_ieee & 0x8000u) | (((g_ieee & 0x7fu) % 0x7fu) + 1u)));
        rejected(bad, "gated_bf16", first_flushed, "underflow_gated_other_subnormal");
        bad = ftz_run;
        put16(bad, lay.gated_bf16 + first_normal * 2,
              signed_zero(sig_b * bf16_to_f32(ftz_ref.shared_down_bf16[first_normal])));
        rejected(bad, "gated_bf16", first_normal, "underflow_gated_normal_product");
        bad = ftz_run;
        put16(bad, lay.routed + rl.terms_bf16 + 7 * 2, 0x8000u);
        rejected(bad, "routed_terms_bf16", 7, "underflow_term_wrong_sign");
        // An element that follows no execution is compared bit for bit: its first value that is
        // not the reference's is the difference, here the flushed gated value of element 9.
        bad = ftz_run;
        bad.out[9] = 0x8000u;
        rejected(bad, "gated_bf16", 9, "underflow_out_host_sign");
        // The gated value flushed and the output the host's: no one execution gives both.
        bad = ftz_run;
        bad.out[9] = ftz_ref.out_bf16[9];
        rejected(bad, "gated_bf16", 9, "underflow_mixed_executions");
        // With the gated value the host's as well, the element is the reference's but for the
        // output: the difference is there.
        bad = ftz_run;
        put16(bad, lay.gated_bf16 + 9 * 2, ftz_ref.gated_bf16[9]);
        bad.out[9] = 0x8000u;
        rejected(bad, "out", 9, "underflow_out_alone");

        // FTZ with DAZ. At s = -88 the host's sigmoid is an FP32 subnormal and its BF16 word a
        // nonzero subnormal; a device that keeps it may read it as +0.0 in the product. Element
        // 11: a shared value of 8.0 makes that product a normal number, which FTZ alone keeps.
        fixtures::SublayerReference daz_ref;
        const bool daz_ok = reference_at(0xc2b0u, daz_ref);
        CHECK(daz_ok, "underflow_daz_reference", "the reference failed or took other routes");
        if (!daz_ok) return;
        daz_ref.shared_down_bf16[11] = 0x4100u;
        daz_ref.shared_down_f32[11] = 8.0f;
        recompute(daz_ref);
        const float sig_daz = bf16_to_f32(f32_to_bf16_rne(daz_ref.sig_f32));
        fixtures::SublayerImage daz_run = as_run(daz_ref);
        // Every gated value is the zero of its product's sign. Where the product is a normal
        // number only DAZ gives it, elsewhere FTZ alone does too.
        uint64_t daz_gated = 0, daz_only = 0;
        for (size_t d = 0; d < h; ++d) {
            const float p = sig_daz * bf16_to_f32(daz_ref.shared_down_bf16[d]);
            const uint16_t dev = signed_zero(p);
            if (dev == daz_ref.gated_bf16[d]) continue;
            put16(daz_run, lay.gated_bf16 + d * 2, dev);
            ++daz_gated;
            daz_only += is_subnormal(p) ? 0u : 1u;
        }
        CHECK(is_subnormal(daz_ref.sig_f32) && is_subnormal(sig_daz) && !is_subnormal(sig_daz * 8.0f) &&
                  (daz_ref.gated_bf16[11] & 0x7f80u) != 0u && tiny_routed(daz_ref) == 0u && daz_gated > 16u && daz_only >= 1u,
              "underflow_daz_premise", "the fixture must give a subnormal sigmoid and a normal gated product at element 11");
        RealSublayerResult daz_r = fresh();
        compare_with_host(daz_run, routes, daz_ref, true, daz_r);
        const fixtures::UnderflowFlushes &fd = daz_r.flushes_vs_host;
        CHECK(daz_r.host_compared && !daz_r.bf16_vs_host.found && fd.elements_ftz_daz == daz_only &&
                  fd.elements_ftz + fd.elements_ftz_daz == daz_gated && fd.gated_bf16 == daz_gated && fd.terms_bf16 == 0u &&
                  fd.sum_f32 == 0u && fd.sum_bf16 == 0u && fd.out == 0u && daz_r.unanchored_class == "underflow_flush",
              "underflow_daz_taken",
              daz_r.bf16_vs_host.text + "; " + std::to_string(fd.elements_ftz) + " by FTZ, " +
                  std::to_string(fd.elements_ftz_daz) + " by DAZ, of " + std::to_string(daz_gated));
        bad = daz_run;
        put16(bad, lay.gated_bf16 + 11 * 2, 0x8000u);
        RealSublayerResult daz_wrong = fresh();
        compare_with_host(bad, routes, daz_ref, true, daz_wrong);
        CHECK(daz_wrong.bf16_vs_host.found && daz_wrong.bf16_vs_host.stage == "gated_bf16" && daz_wrong.bf16_vs_host.element == 11u,
              "underflow_daz_wrong_sign", daz_wrong.bf16_vs_host.found ? daz_wrong.bf16_vs_host.text : "no difference");

        // A full report counts the flushed elements of the comparisons that held apart from
        // those of the ones that did not.
        fixtures::HostExpTally tally;
        for (const RealSublayerResult *r : {&ftz_r, &daz_r, &wrong_sign}) tally.add(*r);
        CHECK(tally.matched == 2u && tally.flushed_elements == ftz_elements + daz_gated && tally.differing == 1u &&
                  tally.differing_flushed_elements == ftz_elements - 1u,
              "underflow_tally",
              std::to_string(tally.flushed_elements) + " flushed elements held, " +
                  std::to_string(tally.differing_flushed_elements) + " in comparisons that differed");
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
                    // The checks below read the 256 logits at the routed ids and the first
                    // sixteen rows of the ordered scenarios: ids past them, or fewer rows, end
                    // the scenario here.
                    bool readable = (name != "skewed" && name != "missing_slot") || sc.rows.size() >= 16;
                    for (uint32_t t = 0; t < 8; ++t) readable = readable && sel.expert_ids[t] < 256u;
                    for (const auto &row : sc.rows) readable = readable && row.expert_id < 256u;
                    if (!readable) {
                        fail(tag.c_str(), at + ": " + std::to_string(sc.rows.size()) + " rows, routes " +
                                              ids_text(sel.expert_ids, 8) + ": an id past the 256 experts or too few rows");
                        continue;
                    }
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
    // The rows of the third scenario build the router below.
    if (scenarios.size() < 3) {
        fail("fixture_scenarios", std::to_string(scenarios.size()) + " scenarios, not the six there are");
        return;
    }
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
    // The two images below are written region by region into these layouts: a shape without
    // them ends the case.
    {
        MoeSublayerLayout probe;
        if (!moe_sublayer_layout(shape, trace_all, probe, err) || !moe_sublayer_layout(shape, kMoeTraceNone, probe, err)) {
            fail("compare_layout", err.format());
            return;
        }
    }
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

        // Layouts that tile their scratch and are still not their shape's. A routed inter size of
        // 1024 on the layout of 512: the ranked regions take their length from the stride alone.
        bad = run;
        bad.shape.routed.inter = 1024;
        CHECK(differs(run, bad, {}, {"routed_mid_bf16"}) &&
                  contains(where, "the layout of the actual run is not the one its shape gives"),
              "compare_inter_not_layout", where);
        // An untraced layout without its last stage, the routed sum, on both sides, the scratch
        // shortened to match.
        bad = plain;
        bad.layout.routed_sum_bf16 = kNoScratchRegion;
        bad.layout.total_bytes -= h * 2;
        bad.scratch.resize(bad.layout.total_bytes);
        CHECK(differs(bad, bad, {}, {}) && contains(where, "the layout of the expected run is not the one its shape gives"),
              "compare_required_stage_missing", where);
        // 255 experts: their logits fit the padded region of 256, and no layout has that shape.
        bad = plain;
        bad.shape.routed.num_experts = 255;
        CHECK(differs(bad, plain, {}, {"logits_bf16"}) && contains(where, "the shape of the expected run has no layout"),
              "compare_experts_without_layout", where);
        // The FP32 trace without its last stage, the sigmoid, the scratch shortened to match.
        bad = blank(shape, kMoeTraceF32 | kMoeTraceTerms);
        bad.layout.sig_f32 = kNoScratchRegion;
        bad.layout.total_bytes -= 16;
        bad.scratch.resize(bad.layout.total_bytes);
        CHECK(differs(bad, run, {}, {"logits_bf16"}) &&
                  contains(where, "the layout of the expected run is not the one its shape gives"),
              "compare_traced_stage_missing", where);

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
                  contains(where, "region shared_mid_bf16 is 1 vectors of 1024 bytes in 2-byte values (512 of them) in the expected "
                                  "run and 1 vectors of 2048"),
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

    // The reference's image takes the run's layout, not its bytes: a run that wrote between the
    // values, after the one sigmoid or after the gate's four words, differs from it there.
    {
        const struct {
            const char *name;
            uint64_t offset;
            const char *where;
        } pads[] = {{"after_sig", run.layout.sig_f32 + 4, "sig_f32 element 1:"},
                    {"last_after_sig", run.layout.sig_f32 + 15, "sig_f32 element 3:"},
                    {"after_gate", run.layout.shared_gate_bf16 + 8, "shared_gate_bf16 element 4:"}};
        for (const auto &p : pads) {
            fixtures::SublayerImage wrote = run;
            wrote.scratch[p.offset] = 0x00u;
            const fixtures::SublayerImage want = fixtures::reference_image(wrote, ref);
            CHECK(differs(want, wrote, {}, {}) && starts_with(where, p.where), (std::string("compare_padding_") + p.name).c_str(),
                  where);
        }
    }

    // With one route the routed stages still have ranks: a difference there is rank 0's, and
    // names its expert.
    {
        MoeSublayerShape one_route = shape;
        one_route.routed.top_k = 1;
        const fixtures::SublayerImage single = blank(one_route, trace_all);
        fixtures::SublayerImage bad = single;
        bad.scratch[single.layout.routed + single.layout.routed_layout.mid_bf16 + 3 * 2] ^= 0x01u;
        fixtures::ImageDifference diff;
        const uint32_t route[1] = {77};
        const bool found = first_image_difference(single, bad, {}, {}, diff);
        fixtures::name_expert(diff, route, 1);
        CHECK(found && diff.located && diff.stage == "routed_mid_bf16" && diff.ranked && diff.rank == 0u && diff.element == 3u &&
                  diff.expert == 77u && starts_with(diff.text, "routed_mid_bf16 rank 0 element 3:"),
              "compare_one_route_ranked", diff.text);
    }

    // ---- The exp stages and the sigmoid anchor ----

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
        // The images below are built from this reference: without it the case ends.
        if (!fixtures::moe_sublayer_ref(shape, router, shared, experts, x.data(), nullptr, wrong_ref, &wrong)) {
            fail("anchor_wrong_sigmoid", "reference failed");
            return;
        }
        const fixtures::SublayerImage wrong_device = device_run(wrong_ref, wrong);
        const fixtures::SublayerImage wrong_want = fixtures::reference_image(wrong_device, wrong_ref);
        CHECK(wrong_ref.gated_bf16 != ref.gated_bf16 && first_image_difference(wrong_want, wrong_device, {}, {}, where = "", &d) &&
                  starts_with(where, "sig_f32 element 0:") && d.sig_ulp > kExpMaxUlp,
              "anchor_wrong_sigmoid", where);
        CHECK(first_image_difference(wrong_want, wrong_device, {"sig_f32"}, {}, where = "", &d) && contains(where, "anchored"),
              "anchor_wrong_sigmoid_skipped", where);
        // The rule holds whichever side the anchored image is on: swapped, and with only the
        // output compared bit for bit, the pair is refused the same way.
        CHECK(first_image_difference(wrong_device, wrong_want, {}, {"out"}, where = "") &&
                  contains(where, "the actual run is anchored") && contains(where, "sig_f32"),
              "anchor_on_the_actual_side", where);
        CHECK(first_image_difference(wrong_device, wrong_want, {}, {"sig_f32", "out"}, where = "") &&
                  starts_with(where, "sig_f32 element 0:"),
              "anchor_on_the_actual_side_with_sig", where);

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
        // `distance` is the one each case must record, written out here rather than measured
        // with the rule under test.
        struct Words {
            const char *name;
            uint64_t offset;
            uint32_t host, device;
            bool differs;
            const char *where;
            uint32_t distance;
        };
        const uint32_t kFar = UINT32_MAX;
        const Words cases[] = {
            // A sigmoid's range holds whatever the distance: one ULP above 1.0, -0.0 beside a
            // flushed +0.0, and nonfinite words, also where the host's word is the same. A word
            // out of range on the host's side is the reference's fault, and named as that.
            {"sig_one", sig_at, 0x3f800000u, 0x3f800000u, false, "", 0},
            {"sig_zero", sig_at, 0x00000000u, 0x00000000u, false, "", 0},
            {"sig_one_ulp_below_one", sig_at, 0x3f800000u, 0x3f7fffffu, false, "", 1},
            {"sig_above_one", sig_at, 0x3f800000u, 0x3f800001u, true, "actual 0x3f800001 is not a sigmoid", 1},
            {"sig_negative_zero", sig_at, 0x00000000u, 0x80000000u, true, "actual 0x80000000 is not a sigmoid", 0},
            {"sig_negative_subnormal", sig_at, 0x00000001u, 0x80000001u, true, "actual 0x80000001 is not a sigmoid", 0},
            {"sig_infinity", sig_at, 0x3f800000u, 0x7f800000u, true, "actual 0x7f800000 is not a sigmoid", 0x40000000u},
            {"sig_host_above_one", sig_at, 0x3f800001u, 0x3f800000u, true, "the reference's 0x3f800001 is not a sigmoid", 1},
            {"sig_host_largest", sig_at, 0x7f7fffffu, 0x7f800000u, true, "the reference's 0x7f7fffff is not a sigmoid", 1},
            {"sig_nan_both", sig_at, 0x7fc00000u, 0x7fc00000u, true, "the reference's 0x7fc00000 is not a sigmoid", 0},
            {"sig_two_both", sig_at, 0x40000000u, 0x40000000u, true, "the reference's 0x40000000 is not a sigmoid", 0},
            // A SiLU value is finite.
            {"silu_largest", silu_at, 0x7f7fffffu, 0x7f7ffffeu, false, "", 1},
            {"silu_negative", silu_at, 0xbe8e9a00u, 0xbe8e9a01u, false, "", 1},
            {"silu_infinity", silu_at, 0x7f7fffffu, 0x7f800000u, true, "actual 0x7f800000 is not a finite SiLU value", 1},
            {"silu_host_infinity", silu_at, 0x7f800000u, 0x7f7fffffu, true,
             "the reference's 0x7f800000 is not a finite SiLU value", 1},
            {"silu_infinity_both", silu_at, 0x7f800000u, 0x7f800000u, true,
             "the reference's 0x7f800000 is not a finite SiLU value", 0},
            {"silu_negative_infinity_both", silu_at, 0xff800000u, 0xff800000u, true,
             "the reference's 0xff800000 is not a finite SiLU value", 0},
            {"silu_nan", silu_at, 0x3f000000u, 0x7fc00001u, true, "actual 0x7fc00001 is not a finite SiLU value", kFar},
            {"shared_silu_infinity", shared_silu_at, 0x7f7fffffu, 0x7f800000u, true,
             "actual 0x7f800000 is not a finite SiLU value", 1},
            {"shared_silu_nan_both", shared_silu_at, 0xffc00000u, 0xffc00000u, true,
             "the reference's 0xffc00000 is not a finite SiLU value", 0},
        };
        for (const Words &c : cases) {
            fixtures::SublayerImage want = run, got = run;
            put_word(want, c.offset, c.host);
            put_word(got, c.offset, c.device);
            fixtures::ExpStageDistance d;
            const bool differs = compare(want, got, d);
            // The distance is recorded for a refused value too, so a NaN beside a finite host
            // word is as far as a distance goes.
            const bool is_sig = c.offset == sig_at;
            CHECK(differs == c.differs && (!differs || contains(where, c.where)) &&
                      (is_sig ? d.sig_ulp : d.silu_max_ulp) == c.distance && (is_sig ? d.silu_max_ulp : d.sig_ulp) == 0u,
                  (std::string("exp_value_") + c.name).c_str(),
                  where + ", distance " + std::to_string(is_sig ? d.sig_ulp : d.silu_max_ulp));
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
    test_f11_k_record_bindings();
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
    test_resident_store_loading();
    test_host_comparison_of_exp_stages();
    test_sweep_targets_and_coverage();
    test_smoke_accounting();
    test_full_walk();
    test_real_sublayer_checks();
    test_sublayer_fixtures_and_compare();

    if (g_failures == 0) {
        printf("test_host: PASS (all host compute reference and validator tests passed)\n");
        return 0;
    }
    fprintf(stderr, "test_host: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
