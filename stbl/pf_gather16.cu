// STBL_PF_FAST=4 (core/pf_fast.cu pff_tc_items): the inputs of a batch of grouped BF16 GEMMs (a recipe's routed experts) gathered
// into one packed BF16 array. A compile unit of its own, linked last.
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

}  // namespace

extern "C" {

void stbl_pf_gather16(uint16_t *d, const float *x, const int *xi, int ldx, int k, int q, cudaStream_t st) {
    const size_t n = (size_t)q * k;
    if (q > 0 && k > 0) launch(k_pf_gather16, (unsigned)GRID(n, 256), 256, 0, st, (__nv_bfloat16 *)d, x, xi, ldx, k, n);
}

}  // extern "C"
