#include <metal_stdlib>
using namespace metal;

#pragma STDC FP_CONTRACT OFF

struct RoutingParams {
    uint columns, experts, k;
};

// Mirrors kGpuRoutingMinExpArg in gpu_routing.h, where the bound is derived.
constant float kMinExpArg = -80.0f;

// routing_exp.h packs every reachable tail of a BF16 difference. The
// table is device-resident and independent of the input window.
inline float route_exp(device const uint *table, float distance) {
    uint bits = as_type<uint>(distance) & 0x7fffffffu;
    if (bits < 0x32800000u) return 1.0f;
    uint tail = table[bits & 32767u];
    if (tail >= 2048u || bits >= 0x43000000u) return -1.0f;
    uint page = (bits - 0x32800000u) >> 15;
    return as_type<float>(table[32768u + page * 2048u + tail]);
}

// Both operands and the result are positive normal floats within the span
// limit. Form the 24-bit quotient and round the remainder once, ties to even.
inline float route_divide(float numerator, float denominator) {
    uint x = as_type<uint>(numerator), y = as_type<uint>(denominator);
    uint exponent = 127u + (x >> 23) - (y >> 23);
    uint a = 0x800000u | (x & 0x7fffffu);
    uint b = 0x800000u | (y & 0x7fffffu);
    if (a < b) { a <<= 1; --exponent; }
    uint q = 0;
    for (uint bit = 0; bit < 24; ++bit) {
        bool take = a >= b;
        q = (q << 1) | uint(take);
        a = (a - (take ? b : 0u)) << 1;
    }
    q += uint(a > b || (a == b && (q & 1u)));
    return as_type<float>(((exponent - 1u) << 23) + q);
}

// One 32-lane group per position. Rows contain (expert, FP32 weight bits)
// pairs. An out-of-range first expert rejects the entire window: p.experts
// for nonfinite values, p.experts + 1 for a possible underflow.
kernel void qw_route_rows(device const ushort *logits [[buffer(0)]],
                          device uint *rows [[buffer(1)]],
                          device const uint *table [[buffer(2)]],
                          constant RoutingParams &p [[buffer(3)]],
                          uint col [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[1024];
    threadgroup uint members[8], gathered[8];
    device const ushort *input = logits + col * p.experts;
    device uint *row = rows + col * p.k * 2u;

    uint bad = 0;
    float largest = -INFINITY, smallest = INFINITY;
    for (uint e = lane; e < p.experts; e += 32u) {
        uint bits = uint(input[e]) << 16;
        bad |= uint((bits & 0x7f800000u) == 0x7f800000u);
        float x = as_type<float>(bits);
        if (x > largest) largest = x;
        if (x < smallest) smallest = x;
    }
    for (uint h = 16; h; h >>= 1) {
        bad |= simd_shuffle_xor(bad, h);
        float other = simd_shuffle_xor(largest, h);
        if (other > largest) largest = other;
        other = simd_shuffle_xor(smallest, h);
        if (other < smallest) smallest = other;
    }
    if (bad) {
        if (!lane) row[0] = p.experts;
        return;
    }
    // The device flushes FP32 subnormals and the CPU keeps them. Refuse the
    // row before one can change a tie, a rank or the sum.
    if (smallest - largest < kMinExpArg) {
        if (!lane) row[0] = p.experts + 1u;
        return;
    }

    // Rank the rounded probabilities. Distinct logits can tie after exp or division.
    float sum = 0.0f;
    for (uint e = lane; e < p.experts; e += 32u) {
        float x = as_type<float>(uint(input[e]) << 16);
        scores[e] = route_exp(table, largest - x);
        bad |= uint(scores[e] <= 0.0f);
        sum += scores[e];
    }
    for (uint h = 16; h; h >>= 1) {
        bad |= simd_shuffle_xor(bad, h);
        sum += simd_shuffle_xor(sum, h);
    }
    if (bad) {
        if (!lane) row[0] = p.experts;
        return;
    }
    for (uint e = lane; e < p.experts; e += 32u)
        scores[e] = route_divide(scores[e], sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each lane owns up to 32 candidates. Pick the lowest ID on ties.
    uint taken = 0;
    for (uint r = 0; r < p.k; ++r) {
        uint id = p.experts;
        float best = -1.0f;
        for (uint e = lane; e < p.experts; e += 32u) {
            if (!(taken & (1u << (e >> 5))) && scores[e] > best) {
                best = scores[e];
                id = e;
            }
        }
        for (uint h = 16; h; h >>= 1) {
            float value = simd_shuffle_xor(best, h);
            uint other = simd_shuffle_xor(id, h);
            if (value > best || (value == best && other < id)) {
                best = value;
                id = other;
            }
        }
        if (id >= p.experts) {
            if (!lane) row[0] = p.experts;
            return;
        }
        if (lane == r) members[r] = id;
        if ((id & 31u) == lane) taken |= 1u << (id >> 5);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // gatherTopK visits IDs above the cutoff first, then IDs at the
    // cutoff. Within each set the order is ascending expert ID.
    if (lane < p.k) {
        float cutoff = scores[members[p.k - 1u]];
        uint id = members[lane];
        bool tied = scores[id] == cutoff;
        uint pos = 0;
        for (uint r = 0; r < p.k; ++r) {
            uint other = members[r];
            bool at_cut = scores[other] == cutoff;
            if ((!at_cut && tied) || (at_cut == tied && other < id)) ++pos;
        }
        gathered[pos] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // core/router.h torch_topk_order swaps equal keys on descending
    // passes. Use its full network, including the invalid slots.
    uint id = lane < p.k ? gathered[lane] : p.experts;
    for (uint width = 2; width <= 32; width <<= 1) {
        bool ascending = (lane & width) != 0;
        for (uint h = width >> 1; h; h >>= 1) {
            uint other = simd_shuffle_xor(id, h);
            uint a = (lane & h) ? other : id;
            uint b = (lane & h) ? id : other;
            bool greater = b == p.experts || (a != p.experts && scores[a] > scores[b]);
            if (greater == ascending) id = other;
        }
    }

    // XOR produces the same halving tree at each of the first P lanes.
    uint padded = 1;
    while (padded < p.k) padded <<= 1;
    float score = id < p.experts ? scores[id] : 0.0f;
    float selected = score;
    for (uint h = padded >> 1; h; h >>= 1) selected += simd_shuffle_xor(selected, h);
    if (lane < p.k) {
        row[2u * lane] = id;
        row[2u * lane + 1u] = as_type<uint>(route_divide(score, selected + 1e-20f));
    }
}

// A second dispatch gives a global boundary between positions. One thread
// visits at most 64 pairs in forward_routes order, independent of scheduling.
kernel void qw_route_union(device const uint *rows [[buffer(0)]],
                           device uint *packet [[buffer(1)]],
                           constant RoutingParams &p [[buffer(2)]]) {
    uint pairs = p.columns * p.k;
    for (uint i = 0; i < pairs; ++i) {
        uint id = rows[2u * i];
        if (id >= p.experts) {
            packet[0] = 0x80000000u | (id > p.experts ? 0x40000000u : 0u) | (i / p.k);
            return;
        }
    }
    device uint *ids = packet + 1;
    device uint *routes = ids + pairs;
    uint count = 0;
    for (uint i = 0; i < pairs; ++i) {
        uint id = rows[2u * i];
        uint slot = 0;
        while (slot < count && ids[slot] != id) ++slot;
        if (slot == count) ids[count++] = id;
        routes[2u * i] = slot;
        routes[2u * i + 1u] = rows[2u * i + 1u];
    }
    for (uint i = count; i < pairs; ++i) ids[i] = 0;
    packet[0] = count;
}
