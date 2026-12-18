// STBL_PF_PARTS 1 (core/prefill_pass.cu pf_route_less, core/pf_fast.cu pff_zero_pairs): the routed experts' BF16 output rows of the
// pairs the part leaves out, zeroed before the sum adds them.
// A compile unit of its own, linked last: nothing else calls this kernel, and the decode path never does.
#include "ops/common.cuh"

namespace {

// grid (blocks over a row, cnt), 256 threads: row rows[blockIdx.y] of eo [.][width] to zeros.
__global__ void k_pf_zero_rows(uint16_t *eo, const int *rows, int width) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < width) eo[(size_t)rows[blockIdx.y] * width + c] = 0;
}

}  // namespace

extern "C" {

void stbl_pf_zero_rows(uint16_t *eo, const int *rows, int cnt, int width, cudaStream_t st) {
    for (int r0 = 0; r0 < cnt; r0 += 65535) {  // (a grid's y is at most 65535)
        const int rn = cnt - r0 < 65535 ? cnt - r0 : 65535;
        k_pf_zero_rows<<<dim3((width + 255) / 256, rn), 256, 0, st>>>(eo, rows + r0, width);
    }
}

}  // extern "C"
