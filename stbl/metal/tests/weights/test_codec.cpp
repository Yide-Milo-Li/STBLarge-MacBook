#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <random>
#include <string>
#include <vector>

#include "core/f11_format.h"

namespace {

int g_failures = 0;

void fail(const char *test_name, const std::string &msg) {
    fprintf(stderr, "FAIL [%s]: %s\n", test_name, msg.c_str());
    g_failures++;
}

#define CHECK(cond, name, msg)            \
    do {                                  \
        if (!(cond)) fail((name), (msg)); \
    } while (0)

uint16_t make_bf16(uint32_t sign, uint32_t exp, uint32_t mant) {
    return (uint16_t)(((sign & 1u) << 15) | ((exp & 0xffu) << 7) | (mant & 0x7fu));
}

std::vector<uint16_t> make_mixed_matrix(int rows, int k, uint64_t seed, int base_shift = 0, bool force_last_exc = false) {
    std::mt19937_64 rng(seed);
    std::vector<uint16_t> w((size_t)rows * k);
    const uint16_t edges[] = {
        0x0000, 0x8000, 0x0001, 0x007f, 0x8001, 0x807f, 0x0080, 0x7c80,
        0x7f00, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc1, 0xffff, 0x7f81,
    };
    const size_t n_edges = sizeof(edges) / sizeof(edges[0]);
    for (int r = 0; r < rows; r++) {
        const uint32_t row_base = (uint32_t)((120 + base_shift + r * 3) % 240);
        for (int c = 0; c < k; c++) {
            const uint32_t sign = (uint32_t)(rng() & 1u);
            const uint32_t exp = row_base + (uint32_t)(rng() % 7u);
            const uint32_t mant = (uint32_t)(rng() & 0x7fu);
            w[(size_t)r * k + c] = make_bf16(sign, exp, mant);
        }
        for (int c = (r * 7) % 37; c < k; c += 64) {
            w[(size_t)r * k + c] = edges[(r + c + seed) % n_edges];
        }
    }
    if (force_last_exc && rows > 0 && k > 0) {
        const int r = rows - 1;
        const uint8_t b = f11::row_base(w.data() + (size_t)r * k, k);
        w[(size_t)rows * k - 1] = (b < 240) ? 0xffffu : 0x0001u;
    }
    return w;
}

bool roundtrip_expert_k(const char *name, const std::vector<uint16_t> &w, int rows, int k, uint64_t esc_first, bool check_last_exc = false) {
    const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);
    std::vector<uint8_t> blk(blk_bytes, 0xAA);
    memset(blk.data(), 0, blk_bytes);
    std::vector<uint8_t> esc;
    if (!f11::encode_k(w.data(), rows, k, blk.data(), esc, 0)) {
        fail(name, "encode_k failed");
        return false;
    }
    if (esc_first != 0) {
        if (!f11::rebase_k(blk.data(), rows, k, esc_first)) {
            fail(name, "rebase_k failed");
            return false;
        }
    }
    if (!f11::records_ok_k(blk.data(), rows, k, esc_first, esc.size())) {
        fail(name, "records_ok_k failed");
        return false;
    }
    if (check_last_exc) {
        if (esc.empty()) {
            fail(name, "expected non-empty exceptions for last-byte exception test");
            return false;
        }
        const uint8_t want_last_exp = (uint8_t)((w.back() >> 7) & 0xffu);
        if (esc.back() != want_last_exp) {
            fail(name, "last exception byte does not match last matrix element");
            return false;
        }
    }
    uint8_t dummy = 0;
    const uint8_t *esc_ptr = esc.empty() ? &dummy : esc.data();
    std::vector<uint16_t> dec((size_t)rows * k, 0);
    if (!f11::decode_k(blk.data(), rows, k, esc_ptr, esc_first, esc.size(), dec.data())) {
        fail(name, "decode_k failed");
        return false;
    }
    for (size_t i = 0; i < w.size(); i++) {
        if (dec[i] != w[i]) {
            fail(name, "bitwise mismatch at word " + std::to_string(i));
            return false;
        }
    }
    return true;
}

bool roundtrip_resident(const char *name, const std::vector<uint16_t> &w, int rows, int k, bool expect_w) {
    if (f11::is_w(k) != expect_w) {
        fail(name, "is_w mismatch");
        return false;
    }
    std::vector<uint8_t> blk;
    uint64_t esc_n = 0;
    if (!f11::encode_block(w.data(), rows, k, blk, esc_n)) {
        fail(name, "encode_block failed");
        return false;
    }
    if (blk.size() % f11::kAlign != 0) {
        fail(name, "resident block size not 4 KiB aligned");
        return false;
    }
    if (blk.size() != f11::block_bytes(rows, k, esc_n)) {
        fail(name, "resident block size formula mismatch");
        return false;
    }
    const uint64_t slack_off = f11::dense_bytes(rows, k) + (uint64_t)rows * f11::rec_bytes(k) + esc_n;
    for (uint64_t i = 0; i < f11::kSlack; i++) {
        if (blk[slack_off + i] != 0) {
            fail(name, "non-zero slack byte");
            return false;
        }
    }
    for (size_t i = slack_off + f11::kSlack; i < blk.size(); i++) {
        if (blk[i] != 0) {
            fail(name, "non-zero alignment padding");
            return false;
        }
    }
    if (!f11::records_ok(blk.data(), rows, k, esc_n)) {
        fail(name, "records_ok failed");
        return false;
    }
    std::vector<uint16_t> dec((size_t)rows * k, 0);
    if (!f11::decode_block(blk.data(), rows, k, esc_n, dec.data())) {
        fail(name, "decode_block failed");
        return false;
    }
    for (size_t i = 0; i < w.size(); i++) {
        if (dec[i] != w[i]) {
            fail(name, "bitwise mismatch at word " + std::to_string(i));
            return false;
        }
    }
    return true;
}

void test_all_65536_patterns() {
    // 128 x 512 = 65,536 words: covers every single 16-bit BF16 pattern.
    const int rows = 128, k = 512;
    std::vector<uint16_t> seq(65536);
    std::vector<uint16_t> perm(65536);
    for (uint32_t i = 0; i < 65536; i++) {
        seq[i] = (uint16_t)i;
        // 257 is odd -> coprime with 65536 -> full bijection spreading all 256 exponents across rows.
        perm[i] = (uint16_t)((i * 257u + 13u) & 0xffffu);
    }
    roundtrip_expert_k("all65536_seq_expert_k", seq, rows, k, 0);
    roundtrip_expert_k("all65536_perm_expert_k", perm, rows, k, 77);
    roundtrip_resident("all65536_seq_res_w", seq, rows, k, true);
    roundtrip_resident("all65536_perm_res_w", perm, rows, k, true);

    // Resident K with tail (128 x 544): first 512 cols carry all 65,536 permuted patterns; tail carries mixed extremes.
    const int kt = 544;
    std::vector<uint16_t> res_kt((size_t)rows * kt);
    auto tail_src = make_mixed_matrix(rows, 32, 999);
    for (int r = 0; r < rows; r++) {
        memcpy(res_kt.data() + (size_t)r * kt, perm.data() + (size_t)r * 512, 512 * sizeof(uint16_t));
        memcpy(res_kt.data() + (size_t)r * kt + 512, tail_src.data() + (size_t)r * 32, 32 * sizeof(uint16_t));
    }
    roundtrip_resident("all65536_perm_res_k_tail", res_kt, rows, kt, false);
}

void test_width_sweep_and_edges() {
    const int widths[] = {32, 480, 512, 544, 2048};
    for (int k : widths) {
        const auto m = make_mixed_matrix(16, k, 1000u + (uint64_t)k, k % 17, true);
        roundtrip_expert_k(("sweep_expert_k_" + std::to_string(k)).c_str(), m, 16, k, 100 + (uint64_t)k, true);
        roundtrip_resident(("sweep_resident_" + std::to_string(k)).c_str(), m, 16, k, (k % 512) == 0);
    }

    // Zero exceptions with esc_first == 0 and nonzero global start.
    std::vector<uint16_t> no_exc(16 * 544);
    for (size_t i = 0; i < no_exc.size(); i++) {
        no_exc[i] = make_bf16((uint32_t)(i & 1u), (uint32_t)(120 + (i % 7)), (uint32_t)((i * 5) & 0x7fu));
    }
    roundtrip_expert_k("zero_exc_start0", no_exc, 16, 544, 0);
    roundtrip_expert_k("zero_exc_nonzero_start", no_exc, 16, 544, 12345);
    roundtrip_resident("zero_exc_res_k_tail", no_exc, 16, 544, false);

    // Nonzero global starts including near uint32 max.
    auto small_m = make_mixed_matrix(4, 32, 42);
    roundtrip_expert_k("global_start_1", small_m, 4, 32, 1);
    roundtrip_expert_k("global_start_17", small_m, 4, 32, 17);
    roundtrip_expert_k("global_start_high", small_m, 4, 32, 0xffffff00ull);

    // Last-byte exception specifically on thread 7 / last column.
    auto last_m = make_mixed_matrix(8, 512, 88, 0, true);
    roundtrip_expert_k("last_byte_exception", last_m, 8, 512, 5, true);

    // Homogeneous extreme patterns and mixed exponent extremes.
    const uint16_t specials[] = {0x0000, 0x8000, 0x0001, 0x007f, 0x7f80, 0xff80, 0x7fc1, 0xffff};
    for (uint16_t val : specials) {
        std::vector<uint16_t> homog(4 * 512, val);
        roundtrip_expert_k("homog_expert_k", homog, 4, 512, 3);
        roundtrip_resident("homog_res_w", homog, 4, 512, true);
    }

    // Verify mixed exponent extremes 0, 1, 6, 7, 248, 249, 250, 254, 255 in one row.
    const uint8_t exps[] = {0, 1, 6, 7, 248, 249, 250, 254, 255};
    std::vector<uint16_t> ext(4 * 512, make_bf16(0, 125, 1));
    for (int r = 0; r < 4; r++) {
        for (size_t i = 0; i < sizeof(exps); i++) {
            ext[(size_t)r * 512 + i * 33] = make_bf16((uint32_t)(i & 1), exps[i], (uint32_t)(i * 11 + r));
        }
    }
    roundtrip_expert_k("mixed_exp_extremes_k", ext, 4, 512, 19);
    roundtrip_resident("mixed_exp_extremes_w", ext, 4, 512, true);
}

void test_dec4_agreement() {
    // Verify dec4 produces identical BF16 words to decode_k across cur & 3 == 0..3.
    const int rows = 8, k = 544;
    const auto w = make_mixed_matrix(rows, k, 777, 0, true);
    const uint64_t blk_bytes = f11::expert_block_bytes(rows, k);
    std::vector<uint8_t> blk(blk_bytes, 0);
    std::vector<uint8_t> esc;
    CHECK(f11::encode_k(w.data(), rows, k, blk.data(), esc, 0), "dec4", "encode_k failed");

    for (uint32_t start_align = 0; start_align < 4; start_align++) {
        std::vector<uint8_t> padded(start_align + esc.size() + 16, 0);
        if (!esc.empty()) memcpy(padded.data() + start_align, esc.data(), esc.size());

        std::vector<uint8_t> b2 = blk;
        if (start_align) CHECK(f11::rebase_k(b2.data(), rows, k, start_align), "dec4", "rebase_k failed");

        const uint8_t *rec_ptr = b2.data() + f11::dense_bytes_k(rows, k);
        const uint64_t rowb = f11::row_bytes_k(k);
        for (int r = 0; r < rows; r++) {
            f11::RecK R;
            memcpy(&R, rec_ptr + (uint64_t)r * f11::kRecK, f11::kRecK);
            const uint8_t *row = b2.data() + (uint64_t)r * rowb;
            const uint32_t base4 = (uint32_t)R.base * 0x01010101u;
            uint32_t cur[8], c0 = R.start;
            for (int j = 0; j < 8; j++) cur[j] = c0, c0 += j < 7 ? R.cnt[j] : 0;

            const int full_segs = k / f11::kSegVals;
            for (int s = 0; s < full_segs; s++) {
                const uint8_t *seg = row + (uint64_t)s * f11::kSegBytesK;
                for (int b = 0; b < 16; b++) {
                    for (int j = 0; j < 8; j++) {
                        uint32_t raw4 = 0;
                        memcpy(&raw4, seg + ((b / 4) * 8 + j) * 16 + (b % 4) * 4, 4);
                        const uint8_t *cp = seg + 512 + 24 * j;
                        uint32_t c12 = 0;
                        for (int m = 0; m < 4; m++) {
                            c12 |= f11::get3(cp, 3 * (4 * b + m)) << (3 * m);
                        }
                        const uint32_t word_idx = cur[j] / 4;
                        uint32_t ew0 = 0, ew1 = 0;
                        memcpy(&ew0, padded.data() + (size_t)word_idx * 4, 4);
                        memcpy(&ew1, padded.data() + (size_t)word_idx * 4 + 4, 4);
                        uint32_t ab = 0, cd = 0;
                        f11::dec4(raw4, c12, base4, ew0, ew1, cur[j], ab, cd);
                        const uint16_t got[4] = {
                            (uint16_t)(ab & 0xffffu),
                            (uint16_t)(ab >> 16),
                            (uint16_t)(cd & 0xffffu),
                            (uint16_t)(cd >> 16),
                        };
                        for (int m = 0; m < 4; m++) {
                            const int c = s * 512 + b * 32 + j * 4 + m;
                            CHECK(got[m] == w[(size_t)r * k + c], "dec4_match",
                                  "mismatch at row " + std::to_string(r) + " col " + std::to_string(c));
                        }
                    }
                }
            }
        }
    }
}

void test_255_vs_256_exception_boundary() {
    // K layout: rows = 4, k = 2048 -> each thread has 2048 / 8 = 256 values in a row.
    // Put all other values at exponent 100 (window [100, 106]), and target thread j at exponent 200.
    for (int target_j : {0, 7}) {
        for (int exc_cnt : {255, 256}) {
            const int rows = 4, k = 2048;
            std::vector<uint16_t> w((size_t)rows * k, make_bf16(0, 100, 5));
            int placed = 0;
            for (int c = 0; c < k && placed < exc_cnt; c++) {
                if ((c % 32) / 4 == target_j) {
                    w[c] = make_bf16(1, 200, (uint32_t)(placed & 0x7f));
                    placed++;
                }
            }
            CHECK(placed == exc_cnt, "k_255_256", "internal count setup error");
            std::vector<uint8_t> blk(f11::expert_block_bytes(rows, k), 0);
            std::vector<uint8_t> esc;
            const bool ok = f11::encode_k(w.data(), rows, k, blk.data(), esc, 0);
            if (exc_cnt == 255) {
                CHECK(ok, "k_255_pass", "255 exceptions in thread should succeed");
                CHECK(f11::records_ok_k(blk.data(), rows, k, 0, esc.size()), "k_255_rec", "records_ok_k should pass");
                std::vector<uint16_t> dec(w.size());
                CHECK(f11::decode_k(blk.data(), rows, k, esc.data(), 0, esc.size(), dec.data()), "k_255_dec", "decode_k should pass");
                CHECK(dec == w, "k_255_eq", "roundtrip mismatch at 255");
            } else {
                CHECK(!ok, "k_256_fail", "256 exceptions in thread must fail encode_k");
            }
        }
    }

    // W layout: rows = 4, k = 8192 -> 16 stages * 16 values/lane/stage = 256 values per lane in a row.
    for (int target_lane : {0, 31}) {
        for (int exc_cnt : {255, 256}) {
            const int rows = 4, k = 8192;
            const int ns = k / f11::kSegVals;
            std::vector<uint16_t> w((size_t)rows * k, make_bf16(0, 100, 7));
            int placed = 0;
            for (int s = 0; s < ns && placed < exc_cnt; s++) {
                for (int t = 0; t < 16 && placed < exc_cnt; t++) {
                    const int c = s * f11::kSegVals + f11::value_w(target_lane, t);
                    w[c] = make_bf16(1, 210, (uint32_t)(placed & 0x7f));
                    placed++;
                }
            }
            CHECK(placed == exc_cnt, "w_255_256", "internal setup error");
            std::vector<uint8_t> blk;
            uint64_t esc_n = 0;
            const bool ok = f11::encode_block(w.data(), rows, k, blk, esc_n);
            if (exc_cnt == 255) {
                CHECK(ok, "w_255_pass", "255 exceptions in lane should succeed");
                CHECK(f11::records_ok(blk.data(), rows, k, esc_n), "w_255_rec", "records_ok should pass");
                std::vector<uint16_t> dec(w.size());
                CHECK(f11::decode_block(blk.data(), rows, k, esc_n, dec.data()), "w_255_dec", "decode_block should pass");
                CHECK(dec == w, "w_255_eq", "roundtrip mismatch at 255");
            } else {
                CHECK(!ok, "w_256_fail", "256 exceptions in lane must fail encode_block");
            }
        }
    }
}

void test_invalid_shapes_and_overflow() {
    std::vector<uint16_t> dummy(64 * 64, 0x3c00);
    std::vector<uint8_t> blk(4096, 0);
    std::vector<uint8_t> esc;
    uint64_t esc_n = 0;

    const std::pair<int, int> bad_k_shapes[] = {
        {0, 32}, {-4, 32}, {1, 32}, {2, 32}, {3, 32}, {5, 32},
        {4, 0}, {4, -32}, {4, 16}, {4, 31}, {4, 33}, {4, 48},
    };
    for (auto [r, k] : bad_k_shapes) {
        CHECK(!f11::shape_k(r, k), "bad_shape_k", "shape_k accepted invalid shape");
        CHECK(!f11::encode_k(dummy.data(), r, k, blk.data(), esc, 0), "bad_encode_k", "encode_k accepted invalid shape");
        CHECK(!f11::decode_k(blk.data(), r, k, esc.data(), 0, 0, dummy.data()), "bad_decode_k", "decode_k accepted invalid shape");
        CHECK(!f11::encode_block(dummy.data(), r, k, blk, esc_n), "bad_encode_block", "encode_block accepted invalid shape");
        CHECK(!f11::decode_block(blk.data(), r, k, 0, dummy.data()), "bad_decode_block", "decode_block accepted invalid shape");
    }

    for (int kw : {32, 480, 544}) {
        CHECK(!f11::shape_w(4, kw), "bad_shape_w", "shape_w accepted non-512-multiple k");
        CHECK(!f11::is_w(kw), "bad_is_w", "is_w true for non-512-multiple k");
    }

    // Small-buffer rebasing overflow tests ([4, 32]).
    std::vector<uint16_t> w4(4 * 32, make_bf16(0, 120, 1));
    w4[0] = make_bf16(0, 200, 1);  // row 0 has 1 exception -> rows 1..3 have start == 1
    std::vector<uint8_t> b4(f11::expert_block_bytes(4, 32), 0);
    esc.clear();
    CHECK(f11::encode_k(w4.data(), 4, 32, b4.data(), esc, 0), "ov_enc", "small encode_k failed");
    {
        auto b4_fail = b4;
        CHECK(!f11::rebase_k(b4_fail.data(), 4, 32, 0xffffffffull), "ov_rebase", "rebase_k overflow must fail");
    }
    {
        auto b4_ok = b4;
        CHECK(f11::rebase_k(b4_ok.data(), 4, 32, 0xfffffffeull), "ov_rebase_max", "rebase_k to 0xffffffff must succeed");
    }

    // encode_k esc_first overflow:
    // - 1 exception in row 0 at esc_first=0xffffffff pushes row 1 start to 2^32 -> must fail;
    // - 1 exception in last row at esc_first=0xffffffff leaves all starts <= 0xffffffff and total==2^32 -> must succeed;
    // - 2 exceptions in last row at esc_first=0xffffffff -> total==2^32+1 -> must fail.
    std::vector<uint8_t> b4_ov(f11::expert_block_bytes(4, 32), 0);
    esc.clear();
    CHECK(!f11::encode_k(w4.data(), 4, 32, b4_ov.data(), esc, 0xffffffffull), "ov_esc_row_start_fail", "row 1 start == 2^32 must fail");

    std::vector<uint16_t> w4_last(4 * 32, make_bf16(0, 120, 1));
    w4_last[3 * 32] = make_bf16(0, 200, 1);
    esc.clear();
    CHECK(f11::encode_k(w4_last.data(), 4, 32, b4_ov.data(), esc, 0xffffffffull), "ov_esc_first_exact", "single exception at 0xffffffff in last row should fit");
    w4_last[3 * 32 + 1] = make_bf16(0, 201, 2);
    esc.clear();
    CHECK(!f11::encode_k(w4_last.data(), 4, 32, b4_ov.data(), esc, 0xffffffffull), "ov_esc_first_fail", "encode_k must fail past 2^32");
}

void test_malformed_records() {
    const int rows = 4, k = 32;
    auto w = make_mixed_matrix(rows, k, 555);
    const uint64_t db = f11::dense_bytes_k(rows, k);
    std::vector<uint8_t> blk(f11::expert_block_bytes(rows, k), 0);
    std::vector<uint8_t> esc;
    CHECK(f11::encode_k(w.data(), rows, k, blk.data(), esc, 10), "mal_k_enc", "encode failed");
    CHECK(f11::records_ok_k(blk.data(), rows, k, 10, esc.size()), "mal_k_ok", "records_ok_k failed");

    auto check_bad_k = [&](const char *tag, auto mutator) {
        std::vector<uint8_t> b = blk;
        f11::RecK R;
        memcpy(&R, b.data() + db, sizeof R);
        mutator(R, b);
        memcpy(b.data() + db, &R, sizeof R);
        CHECK(!f11::records_ok_k(b.data(), rows, k, 10, esc.size()), tag, "records_ok_k accepted malformed record");
    };

    check_bad_k("mal_k_base_250", [](f11::RecK &R, std::vector<uint8_t> &) { R.base = 250; });
    check_bad_k("mal_k_bad_start", [](f11::RecK &R, std::vector<uint8_t> &) { R.start += 1; });
    check_bad_k("mal_k_sum_gt_n", [](f11::RecK &R, std::vector<uint8_t> &) { R.cnt[0] = (uint8_t)(R.n + 1); });
    check_bad_k("mal_k_t7_gt_255", [](f11::RecK &R, std::vector<uint8_t> &) { R.n = (uint16_t)(R.n + 256); });
    CHECK(!f11::records_ok_k(blk.data(), rows, k, 10, esc.size() + 1), "mal_k_wrong_esc_n", "records_ok_k accepted wrong esc_n");

    // Corrupt a dense code in K to 7 (more code==7 than recorded) -> decode_k must fail.
    {
        std::vector<uint16_t> w0(rows * k, make_bf16(0, 120, 1));
        std::vector<uint8_t> b0(f11::expert_block_bytes(rows, k), 0);
        std::vector<uint8_t> e0;
        CHECK(f11::encode_k(w0.data(), rows, k, b0.data(), e0, 0), "mal_k_dense_enc", "encode failed");
        uint64_t ra, ca;
        int bit;
        f11::place_k(0, k, ra, ca, bit);
        f11::put3(b0.data() + ca, bit, 7u);
        uint8_t dummy = 0;
        std::vector<uint16_t> dec(rows * k);
        CHECK(!f11::decode_k(b0.data(), rows, k, &dummy, 0, 0, dec.data()), "mal_k_dense_extra_code7", "decode_k must reject extra code==7");
    }

    // Corrupt W records.
    const int rw = 4, kw = 512;
    auto ww = make_mixed_matrix(rw, kw, 666);
    std::vector<uint8_t> bw;
    uint64_t ew = 0;
    CHECK(f11::encode_block(ww.data(), rw, kw, bw, ew), "mal_w_enc", "encode_block failed");
    const uint64_t dbw = f11::dense_bytes_w(rw, kw);
    auto check_bad_w = [&](const char *tag, auto mutator) {
        std::vector<uint8_t> b = bw;
        f11::RecW R;
        memcpy(&R, b.data() + dbw, sizeof R);
        mutator(R);
        memcpy(b.data() + dbw, &R, sizeof R);
        CHECK(!f11::records_ok_w(b.data(), rw, kw, ew), tag, "records_ok_w accepted malformed record");
    };
    check_bad_w("mal_w_base_250", [](f11::RecW &R) { R.base = 250; });
    check_bad_w("mal_w_bad_start", [](f11::RecW &R) { R.start += 1; });
    check_bad_w("mal_w_bad_cnt", [](f11::RecW &R) { R.cnt[0] = (uint8_t)(R.cnt[0] + 1); });
    CHECK(!f11::records_ok_w(bw.data(), rw, kw, ew + 1), "mal_w_wrong_esc_n", "records_ok_w accepted wrong esc_n");
}

void test_section2_production_shapes() {
    const uint64_t gate_up = f11::expert_block_bytes(1024, 2048);
    const uint64_t down = f11::expert_block_bytes(2048, 512);
    const uint64_t slot = gate_up + down;
    const uint64_t layer = slot * 256ull;
    const uint64_t total_41 = layer * 41ull;
    const uint64_t index_bytes = 41ull * 256ull * 2ull * 16ull;

    CHECK(gate_up == 2899968ull, "sec2_gate_up", "gate_up_proj bytes mismatch");
    CHECK(down == 1474560ull, "sec2_down", "down_proj bytes mismatch");
    CHECK(slot == 4374528ull, "sec2_slot", "combined slot bytes mismatch");
    CHECK(layer == 1119879168ull, "sec2_layer", "layer bytes mismatch");
    CHECK(total_41 == 45915045888ull, "sec2_total41", "41-layer bytes mismatch");
    CHECK(index_bytes == 335872ull, "sec2_index", "index bytes mismatch");
    CHECK((gate_up % f11::kAlign) == 0 && (down % f11::kAlign) == 0, "sec2_align", "block not 4 KiB aligned");
}

}  // namespace

int main() {
    test_all_65536_patterns();
    test_width_sweep_and_edges();
    test_dec4_agreement();
    test_255_vs_256_exception_boundary();
    test_invalid_shapes_and_overflow();
    test_malformed_records();
    test_section2_production_shapes();

    if (g_failures == 0) {
        printf("test_codec: PASS (all F11 codec and layout tests passed)\n");
        return 0;
    }
    fprintf(stderr, "test_codec: FAILED (%d check(s) failed)\n", g_failures);
    return 1;
}
