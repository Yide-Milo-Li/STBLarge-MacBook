#include <metal_stdlib>
using namespace metal;

// Both projections have already rounded to BF16. Broadcast the embedding
// across streams and round the sum once before the attention site's norm.
kernel void qw_mtp_feedback(device const ushort *hidden [[buffer(0)]],
                            device const ushort *embedding [[buffer(1)]],
                            device ushort *out [[buffer(2)]],
                            constant uint &width [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    const float h = as_type<float>(uint(hidden[i]) << 16);
    const float e = as_type<float>(uint(embedding[i % width]) << 16);
    const uint bits = as_type<uint>(h + e);
    out[i] = (bits & 0x7fffffffu) > 0x7f800000u
        ? ushort((bits >> 16) | 0x0040u)
        : ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
