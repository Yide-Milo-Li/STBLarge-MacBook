#include <metal_stdlib>
using namespace metal;

kernel void probe_xor(device const ushort *src [[buffer(0)]],
                      device ushort *dst [[buffer(1)]],
                      constant uint &mask [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    dst[i] = src[i] ^ ushort(mask);
}
