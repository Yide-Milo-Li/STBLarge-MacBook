#include <metal_stdlib>
using namespace metal;

// Reads a whole expert slot, one equal part a thread, and leaves the sum of each part.
kernel void slot_sum(device const uint *slot [[buffer(0)]],
                     device uint *sums [[buffer(1)]],
                     constant uint &words [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    uint sum = 0;
    for (uint w = i * words, end = w + words; w < end; ++w) sum += slot[w];
    sums[i] = sum;
}
