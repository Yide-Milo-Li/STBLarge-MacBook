// STBL_PF_FAST=4 (core/pf_fast.cu pff_tc_items): the inputs of a batch of grouped BF16 GEMMs (a recipe's routed experts) gathered
// into one packed BF16 array, and their matrices decoded from f12 blocks into BF16 rows. A compile unit of its own, linked last.
#include "ops/common.cuh"

namespace {

// d [q][k]: row r = x's row xi[r] (xi null: row r; rows ldx floats apart), each value rounded to BF16 (to nearest even).
__global__ void k_pf_gather16(__nv_bfloat16 *d, const float *x, const int *xi, int ldx, int k, size_t n) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t r = i / k;
    const int c = (int)(i % k);
    d[i] = __float2bfloat16_rn(x[(size_t)(xi ? xi[r] : (int)r) * ldx + c]);
}

// ne f12 blocks (core/f12_format.h, format 1: k % 512 == 0; esc: the escape list all the blocks index) into d [ne][rows][k], the
// matrices' BF16 bits. Thread i of matrix blockIdx.y: row i / 8, the row's thread j = i % 8 -- the values c with (c % 32) / 4 = j in
// column order, the order of its escapes.
constexpr int kF12Blocks = 64, kF12Vals = 512, kF12Bytes = 768, kF12Rec = 16;  // blocks a launch; a segment's values and bytes, a row record's (f12::RowRec)
struct F12Blocks {
    const uint8_t *w[kF12Blocks];
};
__global__ void k_pf_f12_bf16(uint16_t *d, const __grid_constant__ F12Blocks b, const uint16_t *esc, int rows, int k) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * 8) return;
    const int r = i / 8, j = i % 8;
    const uint8_t *blk = b.w[blockIdx.y];
    const uint8_t *seg = blk + (size_t)r * (k / 2 * 3);
    const uint4 rec = *reinterpret_cast<const uint4 *>(blk + (size_t)rows * (k / 2 * 3) + (size_t)r * kF12Rec);
    const uint8_t *cnt = reinterpret_cast<const uint8_t *>(&rec) + 5;
    uint32_t cur = rec.x;
    for (int t = 0; t < j; t++) cur += cnt[t];
    const uint32_t base = rec.y & 0xffu;
    uint16_t *o = d + ((size_t)blockIdx.y * rows + r) * k + 4 * j;
    for (int s = 0; s < k; s += kF12Vals, seg += kF12Bytes) {
        uint4 raw, ix;
        for (int t = 0; t < 16; t++) {  // the segment's blocks of 32 values
            if (t % 4 == 0) raw = *reinterpret_cast<const uint4 *>(seg + ((t / 4) * 8 + j) * 16);
            if (t % 8 == 0) ix = *reinterpret_cast<const uint4 *>(seg + 512 + ((t / 8) * 8 + j) * 16);
            const uint32_t rw = t % 4 == 0 ? raw.x : t % 4 == 1 ? raw.y : t % 4 == 2 ? raw.z : raw.w;  // 4 raw bytes
            const uint32_t iw = (t % 8 < 2 ? ix.x : t % 8 < 4 ? ix.y : t % 8 < 6 ? ix.z : ix.w) >> (16 * (t % 2));  // 4 indexes
            uint16_t v[4];
            for (int m = 0; m < 4; m++) {
                const uint32_t x = (rw >> (8 * m)) & 0xffu, id = (iw >> (4 * m)) & 15u;
                v[m] = id == 15u ? esc[cur++] : (uint16_t)((x & 0x80u) << 8 | (base + id) << 7 | (x & 0x7fu));
            }
            *reinterpret_cast<uint2 *>(o + s + 32 * t) = make_uint2(v[0] | (uint32_t)v[1] << 16, v[2] | (uint32_t)v[3] << 16);
        }
    }
}

}  // namespace

extern "C" {

int stbl_pf_f12_bf16(uint16_t *d, const uint8_t *const *w, int ne, const uint16_t *esc, int rows, int k, cudaStream_t st) {
    if (ne < 1 || ne > kF12Blocks || !esc || rows < 4 || rows % 4 || k < kF12Vals || k % kF12Vals || k / 8 > 255 || ((uintptr_t)d & 7)) return 0;
    F12Blocks b = {};
    for (int g = 0; g < ne; g++) {
        if ((uintptr_t)w[g] & 15) return 0;
        b.w[g] = w[g];
    }
    launch(k_pf_f12_bf16, dim3(GRID(rows * 8, 256), ne), 256, 0, st, d, b, esc, rows, k);
    return 1;
}

void stbl_pf_gather16(uint16_t *d, const float *x, const int *xi, int ldx, int k, int q, cudaStream_t st) {
    const size_t n = (size_t)q * k;
    if (q > 0 && k > 0) launch(k_pf_gather16, (unsigned)GRID(n, 256), 256, 0, st, (__nv_bfloat16 *)d, x, xi, ldx, k, n);
}

}  // extern "C"
