// Kernels of bench_chain.mm.
#include <metal_stdlib>
using namespace metal;

// GemvF11ViewParams of kernels.metal, padded to a stride that every Mac takes as the offset of a constant buffer.
struct GemvParams {
    ulong w, exc, x, y16, y32, exc_base, path;
    uint rows, k, flags, reserved;
    uint pad[6];
};

// What the CPU knows about a slot: where the exceptions of its two blocks are, and what their records count from.
struct SlotEntry {
    ulong exc[2], exc_base[2];
};

struct NextParams {
    ulong slot_bytes, gate_up_bytes, out;  // out: where the outputs of the batch start
    uint experts, groups[4];               // threadgroups of gate/up, down, a dense matrix and this kernel
    uint pad;
};

// The end of a batch that lets the next one run without the CPU: turns the slots of the next experts into the arguments of their
// projections, and the grids of all dispatches of the next batch from nothing into the real ones. A missing expert leaves them
// at nothing, so the next batch does nothing, and as it does not get here either, nor does any batch behind it.
kernel void chain_next(device const uint *routes [[buffer(0)]],
                       device const SlotEntry *slots [[buffer(1)]],
                       device GemvParams *params [[buffer(2)]],
                       device uint *grids [[buffer(3)]],
                       constant NextParams &p [[buffer(4)]]) {
    for (uint i = 0; i < p.experts; ++i)
        if (routes[i] == 0xffffffffu) return;
    for (uint i = 0; i < p.experts; ++i) {
        const ulong slot = routes[i];
        const ulong gate_out = p.out + i * 2048ul, down_out = p.out + p.experts * 2048ul + i * 4096ul;
        for (uint down = 0; down < 2; ++down) {
            device GemvParams &to = params[down * p.experts + i];
            to.w = slot * p.slot_bytes + (down ? p.gate_up_bytes : 0ul);
            to.exc = slots[slot].exc[down];
            to.x = down ? gate_out : 0ul;
            to.y16 = down ? down_out : gate_out;
            to.y32 = 0, to.exc_base = slots[slot].exc_base[down], to.path = 0;
            to.rows = down ? 2048u : 1024u, to.k = down ? 512u : 2048u, to.flags = 1, to.reserved = 0;
        }
    }
    for (uint i = 0; i < 4; ++i) grids[3 * i] = p.groups[i], grids[3 * i + 1] = 1, grids[3 * i + 2] = 1;
}

// The other way to skip a batch: every kernel starts on its full grid and looks at a flag first.
kernel void chain_exit(device const uint *go [[buffer(0)]],
                       device float4 *out [[buffer(1)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float4 tile[128];
    if (go[0] == 0u) return;
    tile[tid] = float4(float(tid), float(tg), 0.0f, 1.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = tile[(tid + 1u) & 127u];
}
