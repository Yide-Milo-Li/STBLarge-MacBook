#pragma STDC FP_CONTRACT OFF

// Resident MoE sublayers on the real-main selection pool. B=1 includes dynamic routing.
// Fixed-route tests replay one expert set on distinct vectors. Dynamic batches
// independently route every vector against the full resident expert set.
// The 40-layer batches submit independent inputs, not a model forward pass.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "metal/compute/benchmark_lock.h"
#include "core/f11_format.h"
#include "host_env.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "metal/weights/catalog.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/expert_single.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/moe_batch.h"
#include "models/qwen4_moe/metal/resident_stage.h"
#include "models/qwen4_moe/metal/routed_experts.h"
#include "report.h"
#include "selection_contract.h"
#include "selection_eval.h"
#include "selection_manifest.h"
#include "selection_pool.h"
#include "selection_preflight.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::metal::compute::selection;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;

constexpr double kBaselineGdGpuUs = 291.44;
constexpr double kBaselineGdWallUs = 628.94;

inline uint64_t align16(uint64_t n) {
    return (n + 15ull) & ~15ull;
}

inline uint32_t ulp_diff_f32(uint32_t a, uint32_t b) {
    auto to_ord = [](uint32_t u) -> int64_t {
        if (u & 0x80000000u) return -static_cast<int64_t>(u & 0x7fffffffu);
        return static_cast<int64_t>(u);
    };
    const int64_t d = to_ord(a) - to_ord(b);
    return static_cast<uint32_t>(d < 0 ? -d : d);
}

inline uint32_t ulp_diff_bf16(uint16_t a, uint16_t b) {
    auto to_ord = [](uint16_t u) -> int32_t {
        if (u & 0x8000u) return -static_cast<int32_t>(u & 0x7fffu);
        return static_cast<int32_t>(u);
    };
    const int32_t d = to_ord(a) - to_ord(b);
    return static_cast<uint32_t>(d < 0 ? -d : d);
}

struct BenchmarkStat {
    std::string name;
    uint32_t nc = 1;
    uint32_t sublayers_per_sample = 1;
    uint32_t dispatches_per_layer = 0;
    size_t samples = 0;
    double gpu_p50_us = 0.0;
    double gpu_p95_us = 0.0;
    double gpu_min_us = 0.0;
    double wall_p50_us = 0.0;
    double wall_p95_us = 0.0;
    double wall_min_us = 0.0;
    std::vector<double> gpu_samples, wall_samples;
};

BenchmarkStat summarize_samples(const std::string &name,
                                  uint32_t nc,
                                  uint32_t sublayers_per_sample,
                                  uint32_t dispatches_per_layer,
                                  const std::vector<double> &gpu_us_per_tok,
                                  const std::vector<double> &wall_us_per_tok) {
    BenchmarkStat st;
    st.name = name;
    st.nc = nc;
    st.sublayers_per_sample = sublayers_per_sample;
    st.dispatches_per_layer = dispatches_per_layer;
    st.samples = gpu_us_per_tok.size();
    st.gpu_p50_us = compute_quantile(gpu_us_per_tok, 0.50);
    st.gpu_p95_us = compute_quantile(gpu_us_per_tok, 0.95);
    st.gpu_min_us = compute_min(gpu_us_per_tok);
    st.wall_p50_us = compute_quantile(wall_us_per_tok, 0.50);
    st.wall_p95_us = compute_quantile(wall_us_per_tok, 0.95);
    st.wall_min_us = compute_min(wall_us_per_tok);
    st.gpu_samples = gpu_us_per_tok;
    st.wall_samples = wall_us_per_tok;
    return st;
}

struct SharedF11WStore {
    DeviceBuffer buf;
    std::array<BufferSlice, kMainLayers> gate{};
    std::array<BufferSlice, kMainLayers> up{};
    std::array<BufferSlice, kMainLayers> down{};
};

bool load_shared_f11w_store(const Dispatcher &disp,
                            const WeightStore &store,
                            SharedF11WStore &out,
                            std::string &err_out) {
    struct Entry {
        ResidentDescriptor desc;
        uint64_t offset = 0;
        uint64_t alloc_len = 0;
    };
    std::vector<Entry> entries(kMainLayers * 3u);
    uint64_t total_bytes = 0;
    Error we;
    const auto &shape = kQwen4MoeSublayerShape;
    for (uint32_t l = 0; l < kMainLayers; ++l) {
        const std::string mlp = "model.language_model.layers." + std::to_string(l) + ".mlp.";
        const struct {
            const char *suffix;
            int32_t rows;
            int32_t k;
        } specs[3] = {
            {"shared_expert.gate_proj.weight", shape.shared_inter, shape.routed.hidden},
            {"shared_expert.up_proj.weight", shape.shared_inter, shape.routed.hidden},
            {"shared_expert.down_proj.weight", shape.routed.hidden, shape.shared_inter},
        };
        for (uint32_t p = 0; p < 3; ++p) {
            Entry &e = entries[l * 3u + p];
            const std::string name = mlp + specs[p].suffix;
            if (!store.locate_resident(name, e.desc, we)) {
                err_out = "locate_resident(" + name + "): " + we.format();
                return false;
            }
            if (e.desc.storage != ResidentStorageKind::kF11Packed || e.desc.layout != ResidentLayout::kW ||
                e.desc.rows != specs[p].rows || e.desc.k != specs[p].k) {
                err_out = "unexpected F11 W resident descriptor for " + name;
                return false;
            }
            const uint64_t min_blk = f11::dense_bytes_w(e.desc.rows, e.desc.k) +
                                     static_cast<uint64_t>(e.desc.rows) * f11::kRecW;
            if (e.desc.packed_range.length < min_blk) {
                err_out = "undersized packed F11 W resident block for " + name;
                return false;
            }
            e.offset = align16(total_bytes);
            e.alloc_len = e.desc.packed_range.length + f11::kSlack;
            total_bytes = e.offset + align16(e.alloc_len);
        }
    }

    ComputeError ce;
    if (!disp.alloc_shared(total_bytes, out.buf, ce)) {
        err_out = "alloc_shared f11w_residents: " + ce.format();
        return false;
    }
    memset(out.buf.contents(), 0, total_bytes);
    for (uint32_t l = 0; l < kMainLayers; ++l) {
        for (uint32_t p = 0; p < 3; ++p) {
            const Entry &e = entries[l * 3u + p];
            uint8_t *dst = data(out.buf, e.offset);
            if (!store.read_into(e.desc.packed_range, dst, e.desc.packed_range.length, we)) {
                err_out = "read_into f11w_residents: " + we.format();
                return false;
            }
            const BufferSlice sl = out.buf.slice(e.offset, e.alloc_len);
            if (p == 0) out.gate[l] = sl;
            else if (p == 1) out.up[l] = sl;
            else out.down[l] = sl;
        }
    }
    return true;
}

// Compute Metal BF16 reference images (control + down_inputs) across all 48 real_main groups.
bool populate_real_controls(const Dispatcher &disp,
                            const SelectionManifest &groups,
                            SelectionPool &pool,
                            std::string &err_out) {
    PreflightBuffers buf;
    ComputeError ce;
    if (!buf.allocate(disp, ce)) {
        err_out = "PreflightBuffers::allocate: " + ce.format();
        return false;
    }
    PoolReport dummy_report(PoolKind::Real);
    for (unsigned gi = 0; gi < groups.size(); ++gi) {
        const std::string err = run_composition(disp, pool, groups[gi], gi, true, 0, true, buf, dummy_report);
        if (!err.empty()) {
            err_out = "populate_real_controls group " + std::to_string(gi) + ": " + err;
            return false;
        }
        const auto &ref = pool.ready[gi].control;
        const auto &rl = ref.layout.routed_layout;
        for (unsigned r = 0; r < kRanks; ++r) {
            const uint8_t *mid = ref.scratch.data() + ref.layout.routed + rl.mid_bf16 + r * rl.mid_bf16_stride;
            memcpy(data(pool.down_inputs, pool.down_slice(gi, r).offset_bytes), mid, 2 * kDownK);
        }
    }
    return true;
}

// Multi-column scratch workspace holding [NC][dim] activations and intermediates cleanly aligned.
struct McWorkspace {
    static constexpr uint32_t kMaxNc = 32;
    DeviceBuffer buf;
    BufferSlice inputs;      // [NC][2048] bf16
    BufferSlice sh_gu;       // [NC][1024] bf16
    BufferSlice sh_gate;     // [NC][4] bf16
    BufferSlice sh_mid;      // [NC][512] bf16
    BufferSlice sh_dn;       // [NC][2048] bf16
    BufferSlice rt_gu;       // [8][NC][1024] bf16
    BufferSlice rt_mid;      // [8][NC][512] bf16
    BufferSlice rt_dn;       // [8][NC][2048] bf16
    BufferSlice output;      // [NC][2048] bf16

    bool allocate(const Dispatcher &disp, ComputeError &err) {
        uint64_t cur = 0;
        const auto take = [&](uint64_t bytes) {
            const uint64_t off = cur;
            cur += align16(bytes);
            return off;
        };
        const uint64_t off_inputs = take(kMaxNc * 2048ull * 2ull);
        const uint64_t off_sh_gu = take(kMaxNc * 1024ull * 2ull);
        const uint64_t off_sh_gate = take(kMaxNc * 4ull * 2ull);
        const uint64_t off_sh_mid = take(kMaxNc * 512ull * 2ull);
        const uint64_t off_sh_dn = take(kMaxNc * 2048ull * 2ull);
        const uint64_t off_rt_gu = take(8ull * kMaxNc * 1024ull * 2ull);
        const uint64_t off_rt_mid = take(8ull * kMaxNc * 512ull * 2ull);
        const uint64_t off_rt_dn = take(8ull * kMaxNc * 2048ull * 2ull);
        const uint64_t off_output = take(kMaxNc * 2048ull * 2ull);

        if (!disp.alloc_shared(cur, buf, err)) return false;
        memset(buf.contents(), 0, cur);

        inputs = buf.slice(off_inputs, kMaxNc * 2048ull * 2ull);
        sh_gu = buf.slice(off_sh_gu, kMaxNc * 1024ull * 2ull);
        sh_gate = buf.slice(off_sh_gate, kMaxNc * 4ull * 2ull);
        sh_mid = buf.slice(off_sh_mid, kMaxNc * 512ull * 2ull);
        sh_dn = buf.slice(off_sh_dn, kMaxNc * 2048ull * 2ull);
        rt_gu = buf.slice(off_rt_gu, 8ull * kMaxNc * 1024ull * 2ull);
        rt_mid = buf.slice(off_rt_mid, 8ull * kMaxNc * 512ull * 2ull);
        rt_dn = buf.slice(off_rt_dn, 8ull * kMaxNc * 2048ull * 2ull);
        output = buf.slice(off_output, kMaxNc * 2048ull * 2ull);
        return true;
    }

    BufferSlice subslice(const BufferSlice &base, uint64_t rel_off, uint64_t len) const {
        return buf.slice(base.offset_bytes + rel_off, len);
    }
};

// Eight dispatches per fixed-route sublayer, with optional FP32 projection traces.
bool encode_fixed_mc(const Dispatcher &disp,
                              CommandBatch &batch,
                              const SelectionPool &pool,
                              const McWorkspace &ws,
                              uint32_t layer_group_idx,
                              uint32_t layer,
                              uint32_t nc,
                              const BufferSlice &inputs_slice,
                              const DeviceBuffer *inputs_buf,
                              const float *fixed_weights,
                              ComputeError &err,
                              const DeviceBuffer *gu_trace = nullptr,
                              const DeviceBuffer *dn_trace = nullptr) {
    const auto &shape = kQwen4MoeSublayerShape;
    const uint64_t x_st = static_cast<uint64_t>(shape.routed.hidden) * 2ull;
    const uint64_t sh_gu_st = static_cast<uint64_t>(shape.shared_inter) * 4ull;
    const uint64_t sh_gate_st = static_cast<uint64_t>(kSharedGateRows) * 2ull;
    const uint64_t sh_mid_st = static_cast<uint64_t>(shape.shared_inter) * 2ull;
    const uint64_t sh_dn_st = static_cast<uint64_t>(shape.routed.hidden) * 2ull;
    const uint64_t rt_gu_st = static_cast<uint64_t>(shape.routed.inter) * 4ull;
    const uint64_t rt_mid_st = static_cast<uint64_t>(shape.routed.inter) * 2ull;
    const uint64_t rt_dn_st = static_cast<uint64_t>(shape.routed.hidden) * 2ull;

    const BufferSlice in_sl = inputs_slice;
    const BufferSlice sh_gu_sl = ws.subslice(ws.sh_gu, 0, nc * sh_gu_st);
    const BufferSlice sh_gate_sl = ws.subslice(ws.sh_gate, 0, nc * sh_gate_st);
    const BufferSlice sh_mid_sl = ws.subslice(ws.sh_mid, 0, nc * sh_mid_st);
    const BufferSlice sh_dn_sl = ws.subslice(ws.sh_dn, 0, nc * sh_dn_st);
    const BufferSlice rt_gu_sl = ws.subslice(ws.rt_gu, 0, 8ull * nc * rt_gu_st);
    const BufferSlice rt_mid_sl = ws.subslice(ws.rt_mid, 0, 8ull * nc * rt_mid_st);
    const BufferSlice rt_dn_sl = ws.subslice(ws.rt_dn, 0, 8ull * nc * rt_dn_st);
    const BufferSlice out_sl = ws.subslice(ws.output, 0, nc * sh_dn_st);

    {
        GemvMcView v{};
        v.base.rows = shape.shared_inter * 2;
        v.base.k = shape.routed.hidden;
        v.base.layout = pool.shared[layer].gate_up.layout;
        v.base.weights = pool.shared[layer].gate_up.weights_slice;
        v.base.input = in_sl;
        v.base.output_bf16 = sh_gu_sl;
        v.base.output_flags = kOutputBf16;
        v.nc = nc;
        v.x_col_stride_bytes = x_st;
        v.y16_col_stride_bytes = sh_gu_st;
        if (!disp.encode_gemv_mc(batch, v, {pool.shared[layer].gate_up.weights, nullptr, inputs_buf, &ws.buf, nullptr}, err)) {
            return false;
        }
    }
    {
        GemvMcView v{};
        v.base.rows = kSharedGateRows;
        v.base.k = shape.routed.hidden;
        v.base.layout = pool.shared[layer].gate_row.layout;
        v.base.weights = pool.shared[layer].gate_row.weights_slice;
        v.base.input = in_sl;
        v.base.output_bf16 = sh_gate_sl;
        v.base.output_flags = kOutputBf16;
        v.nc = nc;
        v.x_col_stride_bytes = x_st;
        v.y16_col_stride_bytes = sh_gate_st;
        if (!disp.encode_gemv_mc(batch, v, {pool.shared[layer].gate_row.weights, nullptr, inputs_buf, &ws.buf, nullptr}, err)) {
            return false;
        }
    }

    {
        SwiGluView v{};
        v.inter = shape.shared_inter;
        v.count = nc;
        v.gate_up_bf16 = sh_gu_sl;
        v.gate_up_stride_elems = static_cast<uint64_t>(shape.shared_inter) * 2ull;
        v.mid_bf16 = sh_mid_sl;
        v.mid_stride_elems = static_cast<uint64_t>(shape.shared_inter);
        v.output_flags = kOutputBf16;
        if (!disp.encode_swiglu(batch, v, {&ws.buf, &ws.buf, nullptr, nullptr}, err)) return false;
    }

    // Wave 3: Routed GateUp MC (8 slots) + Shared Down MC
    const auto &slots = pool.ready[layer_group_idx].packed;
    {
        ProjectionView pvs[kRanks];
        ProjectionBuffers pbufs[kRanks];
        for (uint32_t r = 0; r < kRanks; ++r) {
            const auto &a = slots[r].gate_up;
            pvs[r].route_rank = r;
            pvs[r].expert_id = slots[r].expert_id;
            pvs[r].physical_slot = slots[r].physical_slot;
            pvs[r].rows = kGateUpRows;
            pvs[r].k = kGateUpK;
            pvs[r].layout = a.layout;
            pvs[r].weights = a.weights_slice;
            pvs[r].exception_mode = a.exception_mode;
            pvs[r].exceptions = a.exceptions_slice;
            pvs[r].exception_base = a.exception_base;
            pvs[r].exception_length = a.exception_length;
            pvs[r].input = in_sl;
            pvs[r].output_bf16 = ws.subslice(ws.rt_gu, static_cast<uint64_t>(r) * nc * rt_gu_st, nc * rt_gu_st);
            pvs[r].output_flags = kOutputBf16;
            if (gu_trace) {
                pvs[r].output_f32 = gu_trace->slice(r * nc * rt_gu_st * 2u, nc * rt_gu_st * 2u);
                pvs[r].output_flags |= kOutputF32;
            }
            pbufs[r] = {a.weights, a.exceptions, inputs_buf, &ws.buf, gu_trace};
        }
        GemvBatchMcView bv{};
        bv.nc = nc;
        bv.count = kRanks;
        bv.rows = kGateUpRows;
        bv.k = kGateUpK;
        bv.output_flags = pvs[0].output_flags;
        bv.y32_col_stride_bytes = rt_gu_st * 2u;
        bv.layout = WeightLayout::kF11K;
        bv.exceptions = slots[0].gate_up.exceptions_slice;
        bv.slots = pvs;
        bv.x_col_stride_bytes = x_st;
        bv.y16_col_stride_bytes = rt_gu_st;
        if (!disp.encode_gemv_batch_mc(batch, bv, pbufs, err)) return false;
    }
    {
        GemvMcView v{};
        v.base.rows = shape.routed.hidden;
        v.base.k = shape.shared_inter;
        v.base.layout = pool.shared[layer].down.layout;
        v.base.weights = pool.shared[layer].down.weights_slice;
        v.base.input = sh_mid_sl;
        v.base.output_bf16 = sh_dn_sl;
        v.base.output_flags = kOutputBf16;
        v.nc = nc;
        v.x_col_stride_bytes = sh_mid_st;
        v.y16_col_stride_bytes = sh_dn_st;
        if (!disp.encode_gemv_mc(batch, v, {pool.shared[layer].down.weights, nullptr, &ws.buf, &ws.buf, nullptr}, err)) {
            return false;
        }
    }

    // Wave 4: Routed SwiGLU (count = 8 * nc)
    {
        SwiGluView v{};
        v.inter = shape.routed.inter;
        v.count = kRanks * nc;
        v.gate_up_bf16 = rt_gu_sl;
        v.gate_up_stride_elems = static_cast<uint64_t>(shape.routed.inter) * 2ull;
        v.mid_bf16 = rt_mid_sl;
        v.mid_stride_elems = static_cast<uint64_t>(shape.routed.inter);
        v.output_flags = kOutputBf16;
        if (!disp.encode_swiglu(batch, v, {&ws.buf, &ws.buf, nullptr, nullptr}, err)) return false;
    }

    // Wave 5: Routed Down MC (8 slots)
    {
        ProjectionView pvs[kRanks];
        ProjectionBuffers pbufs[kRanks];
        for (uint32_t r = 0; r < kRanks; ++r) {
            const auto &a = slots[r].down;
            pvs[r].route_rank = r;
            pvs[r].expert_id = slots[r].expert_id;
            pvs[r].physical_slot = slots[r].physical_slot;
            pvs[r].rows = kDownRows;
            pvs[r].k = kDownK;
            pvs[r].layout = a.layout;
            pvs[r].weights = a.weights_slice;
            pvs[r].exception_mode = a.exception_mode;
            pvs[r].exceptions = a.exceptions_slice;
            pvs[r].exception_base = a.exception_base;
            pvs[r].exception_length = a.exception_length;
            pvs[r].input = ws.subslice(ws.rt_mid, static_cast<uint64_t>(r) * nc * rt_mid_st, nc * rt_mid_st);
            pvs[r].output_bf16 = ws.subslice(ws.rt_dn, static_cast<uint64_t>(r) * nc * rt_dn_st, nc * rt_dn_st);
            pvs[r].output_flags = kOutputBf16;
            if (dn_trace) {
                pvs[r].output_f32 = dn_trace->slice(r * nc * rt_dn_st * 2u, nc * rt_dn_st * 2u);
                pvs[r].output_flags |= kOutputF32;
            }
            pbufs[r] = {a.weights, a.exceptions, &ws.buf, &ws.buf, dn_trace};
        }
        GemvBatchMcView bv{};
        bv.nc = nc;
        bv.count = kRanks;
        bv.rows = kDownRows;
        bv.k = kDownK;
        bv.output_flags = pvs[0].output_flags;
        bv.y32_col_stride_bytes = rt_dn_st * 2u;
        bv.layout = WeightLayout::kF11K;
        bv.exceptions = slots[0].down.exceptions_slice;
        bv.slots = pvs;
        bv.x_col_stride_bytes = rt_mid_st;
        bv.y16_col_stride_bytes = rt_dn_st;
        if (!disp.encode_gemv_batch_mc(batch, bv, pbufs, err)) return false;
    }

    // Wave 6: WeightedSumCombine MC
    {
        WeightedSumCombineMcView v{};
        v.dim = shape.routed.hidden;
        v.count = kRanks;
        v.nc = nc;
        v.output_flags = kOutputBf16;
        v.inputs_bf16 = rt_dn_sl;
        v.in_col_stride_bytes = rt_dn_st;
        v.in_rank_stride_bytes = static_cast<uint64_t>(nc) * rt_dn_st;
        v.gate_bf16 = sh_gate_sl;
        v.gate_col_stride_bytes = sh_gate_st;
        v.shared_bf16 = sh_dn_sl;
        v.shared_col_stride_bytes = sh_dn_st;
        v.out_bf16 = out_sl;
        v.out_col_stride_bytes = sh_dn_st;
        for (uint32_t r = 0; r < kRanks; ++r) v.weights[r] = fixed_weights[r];
        const WeightedSumCombineBuffers wbufs{&ws.buf, &ws.buf, &ws.buf, &ws.buf, nullptr, nullptr};
        if (!disp.encode_weighted_sum_combine_mc(batch, v, wbufs, err)) return false;
    }
    return true;
}

// ================================================================================================
// Parity Gate 1: F11 W-layout across all 40 main layers x 3 shared projections = 120 matrices
// ================================================================================================
bool verify_gate1_f11w(const Dispatcher &disp,
                       const SelectionPool &pool,
                       const SharedF11WStore &f11w,
                       uint64_t &matrices_checked,
                       std::string &err_out) {
    matrices_checked = 0;
    const auto &shape = kQwen4MoeSublayerShape;
    DeviceBuffer scratch, out_ref16, out_ref32, out_w16, out_w32;
    ComputeError ce;
    if (!disp.alloc_shared(4096ull, scratch, ce) ||
        !disp.alloc_shared(4096ull, out_ref16, ce) ||
        !disp.alloc_shared(8192ull, out_ref32, ce) ||
        !disp.alloc_shared(4096ull, out_w16, ce) ||
        !disp.alloc_shared(8192ull, out_w32, ce)) {
        err_out = "alloc_shared gate1: " + ce.format();
        return false;
    }

    for (uint32_t l = 0; l < kMainLayers; ++l) {
        const BufferSlice x_hid = pool.input_slice(l);
        // First compute shared_mid (after BF16 shared gate_up + SwiGLU) for down_proj input.
        {
            CommandBatch b;
            GemvTiming t;
            ProjectionView gu{};
            gu.rows = shape.shared_inter * 2;
            gu.k = shape.routed.hidden;
            gu.layout = WeightLayout::kBf16RowMajor;
            gu.weights = pool.shared[l].gate_up.weights_slice;
            gu.input = x_hid;
            gu.output_bf16 = scratch.slice(0, 2048ull);
            gu.output_flags = kOutputBf16;
            SwiGluView sw{};
            sw.inter = shape.shared_inter;
            sw.count = 1u;
            sw.gate_up_bf16 = scratch.slice(0, 2048ull);
            sw.mid_bf16 = scratch.slice(2048ull, 1024ull);
            sw.output_flags = kOutputBf16;
            if (!disp.begin_batch(b, ce) ||
                !disp.encode_gemv(b, gu, {pool.shared[l].gate_up.weights, nullptr, &pool.inputs, &scratch, nullptr},
                                  kF11ControlVariant, ce) ||
                !disp.encode_swiglu(b, sw, {&scratch, &scratch, nullptr, nullptr}, ce) ||
                !disp.commit(b, ce) || !disp.wait(b, t, ce)) {
                err_out = "gate1 prep layer " + std::to_string(l) + ": " + ce.format();
                return false;
            }
        }

        const struct {
            const char *name;
            int32_t rows;
            int32_t k;
            uint64_t bf16_w_off;
            BufferSlice w_block;
            const DeviceBuffer *in_buf;
            BufferSlice in_sl;
        } cases[3] = {
            {"shared_gate", shape.shared_inter, shape.routed.hidden,
             pool.shared[l].gate_up.weights_slice.offset_bytes,
             f11w.gate[l], &pool.inputs, x_hid},
            {"shared_up", shape.shared_inter, shape.routed.hidden,
             pool.shared[l].gate_up.weights_slice.offset_bytes +
                 static_cast<uint64_t>(shape.shared_inter) * shape.routed.hidden * 2ull,
             f11w.up[l], &pool.inputs, x_hid},
            {"shared_down", shape.routed.hidden, shape.shared_inter,
             pool.shared[l].down.weights_slice.offset_bytes,
             f11w.down[l], &scratch, scratch.slice(2048ull, 1024ull)},
        };

        for (const auto &c : cases) {
            memset(out_ref16.contents(), 0xee, static_cast<size_t>(c.rows) * 2u);
            memset(out_ref32.contents(), 0xee, static_cast<size_t>(c.rows) * 4u);
            memset(out_w16.contents(), 0xff, static_cast<size_t>(c.rows) * 2u);
            memset(out_w32.contents(), 0xff, static_cast<size_t>(c.rows) * 4u);

            ProjectionView ref_v{};
            ref_v.rows = c.rows;
            ref_v.k = c.k;
            ref_v.layout = WeightLayout::kBf16RowMajor;
            ref_v.weights = pool.residents.slice(c.bf16_w_off, static_cast<uint64_t>(c.rows) * c.k * 2ull);
            ref_v.input = c.in_sl;
            ref_v.output_bf16 = out_ref16.slice(0, static_cast<uint64_t>(c.rows) * 2ull);
            ref_v.output_f32 = out_ref32.slice(0, static_cast<uint64_t>(c.rows) * 4ull);
            ref_v.output_flags = kOutputBf16 | kOutputF32;

            F11WView w_v{};
            w_v.rows = c.rows;
            w_v.k = c.k;
            w_v.output_flags = kOutputBf16 | kOutputF32;
            w_v.block = c.w_block;
            w_v.input = c.in_sl;
            w_v.output_bf16 = out_w16.slice(0, static_cast<uint64_t>(c.rows) * 2ull);
            w_v.output_f32 = out_w32.slice(0, static_cast<uint64_t>(c.rows) * 4ull);

            CommandBatch b;
            GemvTiming t;
            if (!disp.begin_batch(b, ce) ||
                !disp.encode_gemv(b, ref_v, {&pool.residents, nullptr, c.in_buf, &out_ref16, &out_ref32},
                                  kF11ControlVariant, ce) ||
                !disp.encode_gemv_f11_w(b, w_v, {&f11w.buf, c.in_buf, &out_w16, &out_w32}, ce) ||
                !disp.commit(b, ce) || !disp.wait(b, t, ce)) {
                err_out = "gate1 exec L" + std::to_string(l) + " " + c.name + ": " + ce.format();
                return false;
            }
            const auto *r32 = static_cast<const uint32_t *>(out_ref32.contents());
            const auto *w32 = static_cast<const uint32_t *>(out_w32.contents());
            const auto *r16 = static_cast<const uint16_t *>(out_ref16.contents());
            const auto *w16 = static_cast<const uint16_t *>(out_w16.contents());
            for (int32_t i = 0; i < c.rows; ++i) {
                if (r32[i] != w32[i]) {
                    err_out = "Gate1 F11W FP32 mismatch L" + std::to_string(l) + " " + c.name +
                              " row=" + std::to_string(i) + " exp=" + hex_word(r32[i], 8) +
                              " got=" + hex_word(w32[i], 8);
                    return false;
                }
                if (r16[i] != w16[i]) {
                    err_out = "Gate1 F11W BF16 mismatch L" + std::to_string(l) + " " + c.name +
                              " row=" + std::to_string(i) + " exp=" + hex_word(r16[i], 4) +
                              " got=" + hex_word(w16[i], 4);
                    return false;
                }
            }
            ++matrices_checked;
        }
    }
    return true;
}

// ================================================================================================
// Parity Gate 2: GPU route_select & fused sublayer parity across all 48 real_main groups
// ================================================================================================
struct Gate2Summary {
    uint64_t route_id_diffs = 0;
    uint32_t max_route_weight_ulp = 0;
    uint64_t batch_fused_bf16_diffs = 0;
    uint64_t fused_bf16sh_vs_f11wsh_diffs = 0;
    uint64_t fused_vs_ctrl_diffs = 0;
    uint32_t fused_vs_ctrl_max_bf16_ulp = 0;
};

bool verify_gate2_fused(const Dispatcher &disp,
                        const SelectionManifest &groups,
                        const SelectionPool &pool,
                        const SharedF11WStore &f11w,
                        Gate2Summary &sum,
                        std::string &err_out) {
    sum = Gate2Summary{};
    const auto &shape = kQwen4MoeSublayerShape;
    MoeSublayerLayout lay;
    ComputeError ce;
    if (!moe_sublayer_layout(shape, kMoeTraceNone, lay, ce)) {
        err_out = ce.format();
        return false;
    }
    DeviceBuffer scratch_a, scratch_b, out_batch_fused, out_bf16sh, out_f11wsh, routes_dev;
    if (!disp.alloc_shared(lay.total_bytes, scratch_a, ce) ||
        !disp.alloc_shared(lay.total_bytes, scratch_b, ce) ||
        !disp.alloc_shared(kVectorBytes, out_batch_fused, ce) ||
        !disp.alloc_shared(kVectorBytes, out_bf16sh, ce) ||
        !disp.alloc_shared(kVectorBytes, out_f11wsh, ce) ||
        !disp.alloc_shared(sizeof(RouteResultDevice), routes_dev, ce)) {
        err_out = "alloc_shared gate2: " + ce.format();
        return false;
    }

    const auto cut = [&](const DeviceBuffer &b, uint64_t off, uint64_t len) { return b.slice(off, len); };
    for (uint32_t gi = 0; gi < groups.size(); ++gi) {
        const auto &g = groups[gi];
        const auto &ref = pool.ready[gi].control;
        const uint16_t *ctrl_out = ref.out.data();

        // 2a: encode_gemv_batch_fused (F11 GD) + SwiGLU + encode_weighted_sum_combine with CPU weights.
        {
            const BufferSlice in_sl = pool.input_slice(gi);
            const BufferSlice sh_gu_sl = cut(scratch_a, lay.shared_gate_up_bf16, shape.shared_inter * 4ull);
            const BufferSlice sh_gate_sl = cut(scratch_a, lay.shared_gate_bf16, kSharedGateRows * 2ull);
            const BufferSlice sh_mid_sl = cut(scratch_a, lay.shared_mid_bf16, shape.shared_inter * 2ull);
            const BufferSlice sh_dn_sl = cut(scratch_a, lay.shared_down_bf16, shape.routed.hidden * 2ull);
            const BufferSlice rt_gu_sl = cut(scratch_a, lay.routed + lay.routed_layout.gate_up_bf16,
                                             kRanks * lay.routed_layout.gate_up_bf16_stride);
            const BufferSlice rt_mid_sl = cut(scratch_a, lay.routed + lay.routed_layout.mid_bf16,
                                              kRanks * lay.routed_layout.mid_bf16_stride);
            const BufferSlice rt_dn_sl = cut(scratch_a, lay.routed + lay.routed_layout.down_bf16,
                                             kRanks * lay.routed_layout.down_bf16_stride);

            ProjectionView gu_pvs[kRanks], dn_pvs[kRanks];
            ProjectionBuffers gu_bufs[kRanks], dn_bufs[kRanks];
            for (uint32_t r = 0; r < kRanks; ++r) {
                const auto &sl = pool.ready[gi].packed[r];
                gu_pvs[r].rows = kGateUpRows;
                gu_pvs[r].k = kGateUpK;
                gu_pvs[r].layout = sl.gate_up.layout;
                gu_pvs[r].weights = sl.gate_up.weights_slice;
                gu_pvs[r].exception_mode = sl.gate_up.exception_mode;
                gu_pvs[r].exceptions = sl.gate_up.exceptions_slice;
                gu_pvs[r].exception_base = sl.gate_up.exception_base;
                gu_pvs[r].exception_length = sl.gate_up.exception_length;
                gu_pvs[r].input = in_sl;
                gu_pvs[r].output_bf16 = cut(scratch_a, lay.routed + lay.routed_layout.gate_up_bf16 +
                                                           r * lay.routed_layout.gate_up_bf16_stride,
                                            kGateUpRows * 2ull);
                gu_pvs[r].output_flags = kOutputBf16;
                gu_bufs[r] = {sl.gate_up.weights, sl.gate_up.exceptions, &pool.inputs, &scratch_a, nullptr};

                dn_pvs[r].rows = kDownRows;
                dn_pvs[r].k = kDownK;
                dn_pvs[r].layout = sl.down.layout;
                dn_pvs[r].weights = sl.down.weights_slice;
                dn_pvs[r].exception_mode = sl.down.exception_mode;
                dn_pvs[r].exceptions = sl.down.exceptions_slice;
                dn_pvs[r].exception_base = sl.down.exception_base;
                dn_pvs[r].exception_length = sl.down.exception_length;
                dn_pvs[r].input = cut(scratch_a, lay.routed + lay.routed_layout.mid_bf16 +
                                                     r * lay.routed_layout.mid_bf16_stride,
                                      kDownK * 2ull);
                dn_pvs[r].output_bf16 = cut(scratch_a, lay.routed + lay.routed_layout.down_bf16 +
                                                           r * lay.routed_layout.down_bf16_stride,
                                            kDownRows * 2ull);
                dn_pvs[r].output_flags = kOutputBf16;
                dn_bufs[r] = {sl.down.weights, sl.down.exceptions, &scratch_a, &scratch_a, nullptr};
            }

            ProjectionView sh_gu_v{};
            sh_gu_v.rows = shape.shared_inter * 2;
            sh_gu_v.k = shape.routed.hidden;
            sh_gu_v.layout = WeightLayout::kBf16RowMajor;
            sh_gu_v.weights = pool.shared[g.layer].gate_up.weights_slice;
            sh_gu_v.input = in_sl;
            sh_gu_v.output_bf16 = sh_gu_sl;
            sh_gu_v.output_flags = kOutputBf16;

            ProjectionView sh_gr_v{};
            sh_gr_v.rows = kSharedGateRows;
            sh_gr_v.k = shape.routed.hidden;
            sh_gr_v.layout = WeightLayout::kBf16RowMajor;
            sh_gr_v.weights = pool.shared[g.layer].gate_row.weights_slice;
            sh_gr_v.input = in_sl;
            sh_gr_v.output_bf16 = sh_gate_sl;
            sh_gr_v.output_flags = kOutputBf16;

            SwiGluView sh_sw_v{};
            sh_sw_v.inter = shape.shared_inter;
            sh_sw_v.count = 1u;
            sh_sw_v.gate_up_bf16 = sh_gu_sl;
            sh_sw_v.gate_up_stride_elems = static_cast<uint64_t>(shape.shared_inter) * 2ull;
            sh_sw_v.mid_bf16 = sh_mid_sl;
            sh_sw_v.mid_stride_elems = static_cast<uint64_t>(shape.shared_inter);
            sh_sw_v.output_flags = kOutputBf16;

            SwiGluView rt_sw_v{};
            rt_sw_v.inter = shape.routed.inter;
            rt_sw_v.count = kRanks;
            rt_sw_v.gate_up_bf16 = rt_gu_sl;
            rt_sw_v.gate_up_stride_elems = lay.routed_layout.gate_up_bf16_stride / 2ull;
            rt_sw_v.mid_bf16 = rt_mid_sl;
            rt_sw_v.mid_stride_elems = lay.routed_layout.mid_bf16_stride / 2ull;
            rt_sw_v.output_flags = kOutputBf16;

            ProjectionView sh_dn_v{};
            sh_dn_v.rows = shape.routed.hidden;
            sh_dn_v.k = shape.shared_inter;
            sh_dn_v.layout = WeightLayout::kBf16RowMajor;
            sh_dn_v.weights = pool.shared[g.layer].down.weights_slice;
            sh_dn_v.input = sh_mid_sl;
            sh_dn_v.output_bf16 = sh_dn_sl;
            sh_dn_v.output_flags = kOutputBf16;
            WeightedSumCombineView wsc_v{};
            wsc_v.dim = shape.routed.hidden;
            wsc_v.count = kRanks;
            wsc_v.output_flags = kOutputBf16;
            wsc_v.use_device_routes = false;
            wsc_v.inputs_bf16 = rt_dn_sl;
            wsc_v.input_stride_elems = lay.routed_layout.down_bf16_stride / 2ull;
            wsc_v.gate_bf16 = sh_gate_sl;
            wsc_v.shared_bf16 = sh_dn_sl;
            wsc_v.out_bf16 = out_batch_fused.slice(0, kVectorBytes);
            for (uint32_t r = 0; r < kRanks; ++r) wsc_v.weights[r] = g.routes.weights[r];

            memset(out_batch_fused.contents(), 0xff, kVectorBytes);
            CommandBatch b;
            GemvTiming t;
            if (!disp.begin_batch(b, ce) ||
                !disp.encode_gemv(b, sh_gu_v, {pool.shared[g.layer].gate_up.weights, nullptr, &pool.inputs, &scratch_a, nullptr},
                                  kF11ControlVariant, ce) ||
                !disp.encode_gemv(b, sh_gr_v, {pool.shared[g.layer].gate_row.weights, nullptr, &pool.inputs, &scratch_a, nullptr},
                                  kF11ControlVariant, ce) ||
                !disp.encode_gemv_batch_fused(b, gu_pvs, gu_bufs, kRanks, ce) ||
                !disp.encode_swiglu(b, sh_sw_v, {&scratch_a, &scratch_a, nullptr, nullptr}, ce) ||
                !disp.encode_swiglu(b, rt_sw_v, {&scratch_a, &scratch_a, nullptr, nullptr}, ce) ||
                !disp.encode_gemv(b, sh_dn_v, {pool.shared[g.layer].down.weights, nullptr, &scratch_a, &scratch_a, nullptr},
                                  kF11ControlVariant, ce) ||
                !disp.encode_gemv_batch_fused(b, dn_pvs, dn_bufs, kRanks, ce) ||
                !disp.encode_weighted_sum_combine(b, wsc_v, {&scratch_a, &scratch_a, &scratch_a, &out_batch_fused, nullptr, nullptr}, ce) ||
                !disp.commit(b, ce) || !disp.wait(b, t, ce)) {
                err_out = "gate2 batch_fused group " + std::to_string(gi) + ": " + ce.format();
                return false;
            }
            const auto *got = static_cast<const uint16_t *>(out_batch_fused.contents());
            for (int32_t j = 0; j < shape.routed.hidden; ++j) {
                if (got[j] != ctrl_out[j]) ++sum.batch_fused_bf16_diffs;
            }
        }

        // 2b: encode_moe_sublayer_fused (BF16 shared) & route_select comparison
        MoeSublayerFusedRequest freq{};
        freq.shape = shape;
        freq.router = &pool.router[g.layer];
        freq.shared = &pool.shared[g.layer];
        freq.slots = pool.ready[gi].packed.data();
        freq.slot_count = kRanks;
        freq.routes_buf = &routes_dev;
        freq.routes_slice = routes_dev.slice(0, sizeof(RouteResultDevice));
        freq.input = &pool.inputs;
        freq.input_slice = pool.input_slice(gi);
        freq.scratch = &scratch_a;
        freq.scratch_slice = scratch_a.slice(0, lay.total_bytes);
        freq.output = &out_bf16sh;
        freq.output_slice = out_bf16sh.slice(0, kVectorBytes);

        memset(out_bf16sh.contents(), 0xff, kVectorBytes);
        memset(routes_dev.contents(), 0xff, sizeof(RouteResultDevice));
        {
            CommandBatch b;
            GemvTiming t;
            if (!disp.begin_batch(b, ce) || !encode_moe_sublayer_fused(disp, b, freq, ce) ||
                !disp.commit(b, ce) || !disp.wait(b, t, ce)) {
                err_out = "gate2 fused bf16sh group " + std::to_string(gi) + ": " + ce.format();
                return false;
            }
            if (t.dispatches != 10u) {
                err_out = "expected 10 dispatches for fused BF16 shared, got " + std::to_string(t.dispatches);
                return false;
            }
        }
        uint16_t host_logits[kQwen4RoutedShape.num_experts];
        const auto &router = freq.router->weights;
        const auto &w = router.weights_slice;
        const auto *base = static_cast<const uint8_t *>(router.weights->contents());
        RouteSelection host_routes{};
        if (!qwen4_router_logits_host(reinterpret_cast<const uint16_t *>(base + w.offset_bytes),
                                      w.length_bytes / 2, g.x.data(), g.x.size(), host_logits, ce) ||
            memcmp(host_logits, data(scratch_a, lay.logits_bf16), sizeof(host_logits)) ||
            !select_routes(host_logits, shape.routed, host_routes, nullptr, ce) ||
            memcmp(host_routes.expert_ids, g.routes.expert_ids, sizeof(host_routes.expert_ids)) ||
            memcmp(host_routes.weights, g.routes.weights, sizeof(host_routes.weights))) {
            err_out = "gate2 host router mismatch at group " + std::to_string(gi) + " " + ce.format();
            return false;
        }
        const auto *rt = static_cast<const RouteResultDevice *>(routes_dev.contents());
        if (rt->top_k != kRanks) {
            err_out = "gate2 route_select top_k mismatch at group " + std::to_string(gi);
            return false;
        }
        for (uint32_t r = 0; r < kRanks; ++r) {
            if (rt->expert_ids[r] != g.routes.expert_ids[r] || rt->slot_indices[r] != r) {
                ++sum.route_id_diffs;
            }
            if (f32_to_bf16_rne(rt->weights[r]) != f32_to_bf16_rne(g.routes.weights[r])) {
                err_out = "Gate2 rounded route weight mismatch at group " + std::to_string(gi);
                return false;
            }
            const uint32_t u = ulp_diff_f32(f32_bits(rt->weights[r]), f32_bits(g.routes.weights[r]));
            if (u > sum.max_route_weight_ulp) sum.max_route_weight_ulp = u;
        }

        // 2c: encode_moe_sublayer_fused (F11 W shared)
        freq.shared_f11_w_buf = &f11w.buf;
        freq.shared_gate_w_block = f11w.gate[g.layer];
        freq.shared_up_w_block = f11w.up[g.layer];
        freq.shared_down_w_block = f11w.down[g.layer];
        freq.scratch = &scratch_b;
        freq.scratch_slice = scratch_b.slice(0, lay.total_bytes);
        freq.output = &out_f11wsh;
        freq.output_slice = out_f11wsh.slice(0, kVectorBytes);
        memset(out_f11wsh.contents(), 0xee, kVectorBytes);
        {
            CommandBatch b;
            GemvTiming t;
            if (!disp.begin_batch(b, ce) || !encode_moe_sublayer_fused(disp, b, freq, ce) ||
                !disp.commit(b, ce) || !disp.wait(b, t, ce)) {
                err_out = "gate2 fused f11wsh group " + std::to_string(gi) + ": " + ce.format();
                return false;
            }
            if (t.dispatches != 11u) {
                err_out = "expected 11 dispatches for fused F11W shared, got " + std::to_string(t.dispatches);
                return false;
            }
        }

        const auto *o1 = static_cast<const uint16_t *>(out_bf16sh.contents());
        const auto *o2 = static_cast<const uint16_t *>(out_f11wsh.contents());
        for (int32_t j = 0; j < shape.routed.hidden; ++j) {
            if (o1[j] != o2[j]) ++sum.fused_bf16sh_vs_f11wsh_diffs;
            if (o1[j] != ctrl_out[j]) {
                ++sum.fused_vs_ctrl_diffs;
                sum.fused_vs_ctrl_max_bf16_ulp = std::max(sum.fused_vs_ctrl_max_bf16_ulp, ulp_diff_bf16(o1[j], ctrl_out[j]));
            }
        }
    }

    if (sum.route_id_diffs > 0) {
        err_out = "Gate2 GPU route_select disagreed on " + std::to_string(sum.route_id_diffs) + " expert_ids";
        return false;
    }
    if (sum.batch_fused_bf16_diffs > 0) {
        err_out = "Gate2 encode_gemv_batch_fused + wsum_combine had " +
                  std::to_string(sum.batch_fused_bf16_diffs) + " BF16 diffs";
        return false;
    }
    if (sum.fused_bf16sh_vs_f11wsh_diffs > 0) {
        err_out = "Gate2 fused BF16-shared vs F11W-shared had " +
                  std::to_string(sum.fused_bf16sh_vs_f11wsh_diffs) + " BF16 diffs";
        return false;
    }
    if (sum.max_route_weight_ulp > kExpMaxUlp || sum.fused_vs_ctrl_diffs != 0) {
        err_out = "Gate2 GPU route weight ULP (" + std::to_string(sum.max_route_weight_ulp) +
                  ") or fused vs control BF16 ULP (" + std::to_string(sum.fused_vs_ctrl_max_bf16_ulp) + ") exceeded experimental gate";
        return false;
    }
    return true;
}

// ================================================================================================
// Compare the exact timed path and its FP32 trace with a traced, independent BF16 sublayer.
constexpr uint32_t kWidths[] = {2, 4, 8, 16, 32};

bool verify_gate3_multicolumn(const Dispatcher &disp, const SelectionManifest &groups,
                              const SelectionPool &pool, uint64_t &columns_verified, std::string &err_out) {
    columns_verified = 0;
    McWorkspace ws;
    ComputeError ce;
    DeviceBuffer ref_out, scratch, gu32, dn32;
    MoeSublayerLayout lay;
    const auto &shape = kQwen4MoeSublayerShape;
    if (!ws.allocate(disp, ce) || !moe_sublayer_layout(shape, kMoeTraceF32, lay, ce) ||
        !disp.alloc_shared(kVectorBytes, ref_out, ce) || !disp.alloc_shared(lay.total_bytes, scratch, ce) ||
        !disp.alloc_shared(kRanks * McWorkspace::kMaxNc * kGateUpRows * 4ull, gu32, ce) ||
        !disp.alloc_shared(kRanks * McWorkspace::kMaxNc * kDownRows * 4ull, dn32, ce)) {
        err_out = ce.format();
        return false;
    }
    for (uint32_t nc : kWidths) {
        for (uint32_t gi = 0; gi < groups.size(); ++gi) {
            const auto &g = groups[gi];
            for (uint32_t c = 0; c < nc; ++c) {
                memcpy(data(ws.buf, ws.inputs.offset_bytes + c * kVectorBytes),
                       groups[(gi + c) % groups.size()].x.data(), kVectorBytes);
            }
            const std::string label = "NC=" + std::to_string(nc) + " group=" + std::to_string(gi);
            std::vector<uint8_t> output(nc * kVectorBytes);
            for (bool trace : {false, true}) {
                CommandBatch b;
                GemvTiming t;
                memset(data(ws.buf, ws.output.offset_bytes), 0xff, output.size());
                if (!disp.begin_batch(b, ce) ||
                    !encode_fixed_mc(disp, b, pool, ws, gi, g.layer, nc, ws.subslice(ws.inputs, 0, output.size()),
                                     &ws.buf, g.routes.weights, ce, trace ? &gu32 : nullptr, trace ? &dn32 : nullptr) ||
                    !disp.commit(b, ce) || !disp.wait(b, t, ce) || t.dispatches != 8) {
                    err_out = label + " multi-column dispatch failed " + ce.format();
                    return false;
                }
                const auto *result = data(ws.buf, ws.output.offset_bytes);
                if (!trace) memcpy(output.data(), result, output.size());
                else if (memcmp(output.data(), result, output.size())) {
                    err_out = label + " trace changed the result";
                    return false;
                }
            }
            for (uint32_t c = 0; c < nc; ++c) {
                MoeSublayerRequest req{};
                MoeSublayerPlan plan;
                req.shape = shape;
                req.trace_flags = kMoeTraceF32;
                req.slots = pool.ready[gi].bf16.data();
                req.slot_count = kRanks;
                req.router = &pool.router[g.layer];
                req.shared = &pool.shared[g.layer];
                req.input = &ws.buf;
                req.input_slice = ws.subslice(ws.inputs, c * kVectorBytes, kVectorBytes);
                req.scratch = &scratch;
                req.scratch_slice = scratch.slice(0, lay.total_bytes);
                req.output = &ref_out;
                req.output_slice = ref_out.slice(0, kVectorBytes);
                CommandBatch b;
                GemvTiming t;
                if (!set_routes(req, g.routes, ce) || !disp.begin_batch(b, ce) ||
                    !encode_moe_sublayer(disp, b, req, plan, ce) || !disp.commit(b, ce) || !disp.wait(b, t, ce)) {
                    err_out = label + " reference failed " + ce.format();
                    return false;
                }
                const auto &rt = lay.routed_layout;
                auto matches = [&](const BufferSlice &region, uint64_t offset, uint64_t width, uint32_t rank = 0) {
                    return !memcmp(data(ws.buf, region.offset_bytes + (rank * nc + c) * width),
                                   data(scratch, offset + rank * width), width);
                };
                if (memcmp(output.data() + c * kVectorBytes, ref_out.contents(), kVectorBytes) ||
                    !matches(ws.sh_gu, lay.shared_gate_up_bf16, 2048) ||
                    !matches(ws.sh_dn, lay.shared_down_bf16, kVectorBytes) ||
                    !matches(ws.sh_gate, lay.shared_gate_bf16, kSharedGateRows * 2u)) {
                    err_out = label + " shared or output mismatch at column " + std::to_string(c);
                    return false;
                }
                for (uint32_t r = 0; r < kRanks; ++r) {
                    auto trace_ok = [&](DeviceBuffer &trace, uint64_t off, uint64_t stride) {
                        return !memcmp(data(trace, (r * nc + c) * stride),
                                       data(scratch, lay.routed + off + r * stride), stride);
                    };
                    if (!matches(ws.rt_gu, lay.routed + rt.gate_up_bf16, rt.gate_up_bf16_stride, r) ||
                        !matches(ws.rt_dn, lay.routed + rt.down_bf16, rt.down_bf16_stride, r) ||
                        !trace_ok(gu32, rt.gate_up_f32, rt.gate_up_f32_stride) ||
                        !trace_ok(dn32, rt.down_f32, rt.down_f32_stride)) {
                        err_out = label + " projection mismatch at column " + std::to_string(c) +
                                  " rank " + std::to_string(r);
                        return false;
                    }
                }
                ++columns_verified;
            }
        }
    }
    return true;
}

// Replay independent vectors through a full 256-expert layer. No archived
// ranks, prebuilt groups or prepared activations enter the timed interval.
struct GroupResult {
    uint32_t layer = 0;
    uint32_t active = 0;
    uint32_t padded = 0;
    uint32_t columns = 0;
    uint64_t scratch = 0;
    double serial_gpu_us = 0;
    double serial_wall_us = 0;
    double grouped_gpu_us = 0;
    double grouped_wall_us = 0;
    uint32_t fused_max_weight_ulp = 0;
    double fused_wall_us = 0;
};

// Use adjacent boundaries so setup, allocation and teardown cannot hide VM
// activity between timed workloads. No counter query runs inside a sample.
class ThroughputMemory {
    using Clock = std::chrono::steady_clock;
    Clock::time_point last_;
    std::vector<MemorySample> samples_;
    std::ostringstream phases_;
    bool valid_ = true;

public:
    bool capture(const std::string &phase) {
        MemorySample s{};
        if (!sample_memory(s)) {
            fprintf(stderr, "Cannot sample memory after %s\n", phase.c_str());
            return false;
        }
        const auto now = Clock::now();
        const bool first = samples_.empty();
        const auto &prev = first ? s : samples_.back();
        const auto ms = first ? 0 : std::chrono::duration<double, std::milli>(now - last_).count();
        last_ = now;
        const auto in = s.swapins - prev.swapins, out = s.swapouts - prev.swapouts;
        valid_ &= !memory_pressure(prev, s);
        fprintf(stderr, "memory %-22s %8.1f ms  swap +%llu/+%llu  pressure %d  Metal %llu  footprint %llu  peak RSS %llu\n",
                phase.c_str(), ms, in, out, s.pressure, s.device_bytes, s.footprint_bytes, s.peak_rss_bytes);
        phases_ << (first ? "" : ",") << "\n      {\"phase\":" << json_escape(phase)
                << ",\"elapsed_ms\":" << ms << ",\"swapins\":" << s.swapins << ",\"swapouts\":" << s.swapouts
                << ",\"swapins_delta\":" << in << ",\"swapouts_delta\":" << out
                << ",\"pageins\":" << s.pageins << ",\"pageouts\":" << s.pageouts
                << ",\"pressure\":" << s.pressure << ",\"device_bytes\":" << s.device_bytes
                << ",\"recommended_bytes\":" << s.recommended_bytes << ",\"footprint_bytes\":" << s.footprint_bytes
                << ",\"peak_rss_bytes\":" << s.peak_rss_bytes << "}";
        samples_.push_back(s);
        return true;
    }

    bool valid() const { return valid_ && !memory_pressure(samples_.front(), samples_.back()); }

    std::string json() const {
        const auto &start = samples_.front(), &end = samples_.back();
        std::ostringstream out;
        out << "{\"swapins_delta\":" << end.swapins - start.swapins
            << ",\"swapouts_delta\":" << end.swapouts - start.swapouts
            << ",\"pressure_end\":" << end.pressure << ",\"phases\":[" << phases_.str() << "\n    ]}";
        return out.str();
    }
};

bool measure_grouped(ThroughputMemory &memory, const Dispatcher &disp, const WeightStore &store, const SelectionPool &pool,
                     uint32_t layer, uint32_t columns, std::vector<BenchmarkStat> &stats,
                     GroupResult &result, std::string &error) {
    using Clock = std::chrono::steady_clock;
    const auto &shape = kQwen4MoeSublayerShape;
    const uint32_t experts = shape.routed.num_experts;
    DeviceBuffer bf16, packed, inputs, scratch, output;
    MoeSublayerLayout lay;
    ComputeError ce;
    auto fail = [&](const std::string &what) {
        error = "layer " + std::to_string(layer) + " " + what + " " + ce.format();
        return false;
    };
    if (!moe_sublayer_layout(shape, kMoeTraceNone, lay, ce) ||
        !disp.alloc_shared(experts * kRawStride, bf16, ce) ||
        !disp.alloc_shared(experts * kPackedStride, packed, ce) ||
        !disp.alloc_shared(columns * kVectorBytes, inputs, ce) ||
        !disp.alloc_shared(lay.total_bytes, scratch, ce) ||
        !disp.alloc_shared(kVectorBytes, output, ce)) return fail("allocation");

    std::vector<ReadyExpertSlot> raw(experts), compressed(experts);
    for (uint32_t e = 0; e < experts; ++e) {
        ValidatedExpertSlot block;
        if (!load_and_validate_expert_slot(store, ExpertGroup::kMain, layer, e, kPackedStride, true, block, ce))
            return fail("expert load");
        const auto &esc = block.desc.combined_exception_range;
        if (esc.offset > pool.exceptions.bytes() || esc.length > pool.exceptions.bytes() - esc.offset ||
            block.combined_exceptions.size() < esc.length ||
            memcmp(data(pool.exceptions, esc.offset), block.combined_exceptions.data(), esc.length))
            return fail("exception range");
        memcpy(data(packed, e * kPackedStride), block.slot_packed.data(), kPackedStride);
        raw[e].expert_id = compressed[e].expert_id = e;
        raw[e].physical_slot = compressed[e].physical_slot = e;
        for (unsigned i = 0; i < 2; ++i) {
            const auto &d = block.desc.projections[i];
            auto &a = i ? raw[e].down : raw[e].gate_up;
            auto &b = i ? compressed[e].down : compressed[e].gate_up;
            const uint64_t off = e * kRawStride + (i ? kGateUpRawBytes : 0);
            memcpy(data(bf16, off), block.source_bf16[i].data(), d.raw_bf16_bytes);
            a.layout = WeightLayout::kBf16RowMajor;
            a.weights = &bf16;
            a.weights_slice = bf16.slice(off, d.raw_bf16_bytes);
            b.weights = &packed;
            b.weights_slice = packed.slice(e * kPackedStride + d.relative_offset, d.packed_bytes);
            b.exceptions = &pool.exceptions;
            b.exceptions_slice = pool.exceptions.slice(0, pool.exceptions.bytes());
            b.exception_mode = ExceptionBindingMode::kGlobalList;
            b.exception_base = d.exception_range.offset;
            b.exception_length = d.exception_range.length;
            if (!disp.bind_f11_k_block(packed, {b.weights_slice.offset_bytes, d.rows, d.k,
                                              b.exception_base, b.exception_length}, ce)) return fail("binding");
        }
    }
    for (uint32_t c = 0; c < columns; ++c) {
        const auto x = make_dense_bf16_vec(kGateUpK, 0x82130000ull + layer * 65536ull + c);
        memcpy(data(inputs, c * kVectorBytes), x.data(), kVectorBytes);
    }
    MoeBatchRequest request{&pool.router[layer], &pool.shared[layer], compressed.data(), experts,
                            &inputs, inputs.slice(0, columns * kVectorBytes), columns};
    MoeBatchWorkspace ws;
    std::vector<uint8_t> expected(columns * kVectorBytes);
    std::vector<uint16_t> expected_logits(columns * experts);
    std::vector<RouteSelection> routes(columns);
    std::vector<double> serial_gpu, serial_wall, grouped_gpu, grouped_wall, bf16_gpu, bf16_wall;
    std::vector<double> host_gpu, host_wall, host_serial_gpu, host_serial_wall;
    const std::string suffix = "_L" + std::to_string(layer);
    enum class Single { Bf16, Gd, HostSerial, HostLogits };
    const auto &router_w = request.router->weights;
    auto measure_single = [&](Single path, uint32_t begin, uint32_t end) {
        const bool f11 = path != Single::Bf16;
        const bool serial_host = path == Single::HostSerial;
        const bool host = serial_host || path == Single::HostLogits;
        const auto execution = serial_host ? HostRouterExecution::kSerial : HostRouterExecution::kParallel;
        auto &gpu = serial_host ? host_serial_gpu : (host ? host_gpu : serial_gpu);
        auto &wall_times = serial_host ? host_serial_wall : (host ? host_wall : serial_wall);
        for (uint32_t c = begin; c < end; ++c) {
            const auto in = inputs.slice(c * kVectorBytes, kVectorBytes);
            const auto scratch_slice = scratch.slice(0, lay.total_bytes);
            RouterRequest router{shape, request.router, &inputs, in, &scratch, scratch_slice, kMoeTraceNone};
            RouterPlan router_plan;
            MoeSublayerRequest single{};
            single.shape = shape;
            single.router = request.router;
            single.shared = request.shared;
            single.input = &inputs;
            single.input_slice = in;
            single.scratch = &scratch;
            single.scratch_slice = scratch_slice;
            single.output = &output;
            single.output_slice = output.slice(0, kVectorBytes);
            single.gate_up_variant = gate_up_candidate_variant();
            single.down_variant = down_candidate_variant();
            ReadyExpertSlot selected[kRanks];
            single.slots = selected;
            single.slot_count = kRanks;
            MoeSublayerPlan plan;
            CommandBatch first, second;
            GemvTiming t0{}, t1{};
            RouteSelection sel;
            uint16_t cpu_logits[kQwen4RoutedShape.num_experts];
            const uint16_t *logits;
            const auto start = Clock::now();
            if (host) {
                const auto &w = router_w.weights_slice;
                const auto *base = static_cast<const uint8_t *>(router_w.weights->contents());
                if (!qwen4_router_logits_host(reinterpret_cast<const uint16_t *>(base + w.offset_bytes),
                                              w.length_bytes / 2,
                                              reinterpret_cast<const uint16_t *>(data(inputs, in.offset_bytes)),
                                              in.length_bytes / 2, cpu_logits, ce, execution)) return fail("host projection");
                logits = cpu_logits;
            } else {
                if (!disp.begin_batch(first, ce) || !encode_router(disp, first, router, router_plan, ce) ||
                    !disp.commit(first, ce) || !disp.wait(first, t0, ce)) return fail("router projection");
                logits = reinterpret_cast<const uint16_t *>(data(scratch, lay.logits_bf16));
            }
            if (!select_routes(logits, shape.routed, sel, nullptr, ce) || !set_routes(single, sel, ce))
                return fail("route selection");
            for (uint32_t r = 0; r < kRanks; ++r) selected[r] = (f11 ? compressed : raw)[sel.expert_ids[r]];
            if (!disp.begin_batch(second, ce) || !encode_moe_sublayer(disp, second, single, plan, ce) ||
                !disp.commit(second, ce) || !disp.wait(second, t1, ce)) return fail("single sublayer");
            const double wall = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            auto *ref = expected.data() + c * kVectorBytes;
            auto *ref_logits = expected_logits.data() + c * experts;
            if (t0.dispatches != (host ? 0u : 1u) || t1.dispatches != 23u) return fail("dispatch count");
            if (!f11) {
                memcpy(ref, output.contents(), kVectorBytes);
                memcpy(ref_logits, logits, experts * sizeof(uint16_t));
                routes[c] = sel;
                bf16_gpu.push_back((t0.gpu_seconds + t1.gpu_seconds) * 1e6);
                bf16_wall.push_back(wall);
            } else {
                if (memcmp(ref_logits, logits, experts * sizeof(uint16_t)) ||
                    memcmp(ref, output.contents(), kVectorBytes) ||
                    memcmp(sel.expert_ids, routes[c].expert_ids, kRanks * sizeof(uint32_t)) ||
                    memcmp(sel.weights, routes[c].weights, kRanks * sizeof(float)))
                    return fail(std::string(host ? "host logits" : "serial GD") + " vs BF16 at input " +
                                std::to_string(c));
                gpu.push_back((t0.gpu_seconds + t1.gpu_seconds) * 1e6);
                wall_times.push_back(wall);
            }
        }
        return true;
    };
    if (!memory.capture("preload" + suffix)) return fail("memory sample");
    if (!measure_single(Single::Bf16, 0, columns)) return false;
    if (!memory.capture("bf16_timing" + suffix)) return fail("memory sample");
    // Rotate entire input blocks to balance drift without back-to-back
    // execution of the same experts on the same input.
    constexpr Single paths[] = {Single::Gd, Single::HostSerial, Single::HostLogits};
    constexpr uint32_t block = 128;
    for (uint32_t start = 0; start < columns; start += block) {
        for (uint32_t i = 0; i < 3; ++i) {
            const auto path = paths[(start / block + i) % 3];
            if (!measure_single(path, start, std::min(columns, start + block))) return false;
        }
    }
    if (!memory.capture("paired_timing" + suffix)) return fail("memory sample");
    // Include all resident slots in the fused baseline. Route comparisons use
    // the BF16 weights consumed by the sum. Report unrounded FP32 drift separately.
    DeviceBuffer route_buffer;
    if (!disp.alloc_shared(sizeof(RouteResultDevice), route_buffer, ce)) return fail("routes");
    MoeSublayerFusedRequest f{};
    f.shape = shape;
    f.router = request.router;
    f.shared = request.shared;
    f.slots = compressed.data();
    f.slot_count = experts;
    f.input = &inputs;
    f.scratch = &scratch;
    f.scratch_slice = scratch.slice(0, lay.total_bytes);
    f.routes_buf = &route_buffer;
    f.routes_slice = route_buffer.slice(0, route_buffer.bytes());
    f.output = &output;
    f.output_slice = output.slice(0, kVectorBytes);
    uint32_t max_weight_ulp = 0;
    std::vector<double> fused_gpu, fused_wall;
    for (uint32_t c = 0; c < columns; ++c) {
        f.input_slice = inputs.slice(c * kVectorBytes, kVectorBytes);
        CommandBatch cb;
        GemvTiming timing;
        const auto start = Clock::now();
        if (!disp.begin_batch(cb, ce) || !encode_moe_sublayer_fused(disp, cb, f, ce) ||
            !disp.commit(cb, ce) || !disp.wait(cb, timing, ce)) return fail("fused all slots");
        fused_wall.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
        fused_gpu.push_back(timing.gpu_seconds * 1e6);
        const auto &actual = *static_cast<const RouteResultDevice *>(route_buffer.contents());
        if (timing.dispatches != 10 || actual.top_k != kRanks ||
            memcmp(output.contents(), expected.data() + c * kVectorBytes, kVectorBytes))
            return fail("fused BF16 mismatch at column " + std::to_string(c));
        for (unsigned r = 0; r < kRanks; ++r) {
            if (actual.expert_ids[r] != routes[c].expert_ids[r] || actual.slot_indices[r] != actual.expert_ids[r] ||
                f32_to_bf16_rne(actual.weights[r]) != f32_to_bf16_rne(routes[c].weights[r]))
                return fail("fused route mismatch at column " + std::to_string(c));
            max_weight_ulp = std::max(max_weight_ulp,
                ulp_diff_f32(f32_bits(actual.weights[r]), f32_bits(routes[c].weights[r])));
        }
    }
    stats.push_back(summarize_samples("B1_dynamic_fused" + suffix, 1, 1, 10, fused_gpu, fused_wall));

    if (!memory.capture("fused_timing" + suffix)) return fail("memory sample");
    auto compare = [&](uint32_t n) {
        if (memcmp(expected.data(), data(ws.storage, ws.outputs.offset_bytes), n * kVectorBytes))
            return fail("grouped BF16 mismatch");
        const auto *map = reinterpret_cast<const RouteResultDevice *>(data(ws.storage, ws.routes.offset_bytes));
        for (uint32_t c = 0; c < n; ++c) {
            if (map[c].top_k != kRanks ||
                memcmp(map[c].expert_ids, routes[c].expert_ids, kRanks * sizeof(uint32_t)) ||
                memcmp(map[c].weights, routes[c].weights, kRanks * sizeof(float))) return fail("route mismatch");
        }
        return true;
    };
    for (uint32_t n : {1u, 37u, columns}) {
        request.columns = n;
        request.inputs = inputs.slice(0, n * kVectorBytes);
        if (!run_moe_batch(disp, request, ws, ce)) return fail("grouped warmup");
        if (!compare(n)) return false;
    }
    if (!memory.capture("grouped_warmup" + suffix)) return fail("memory sample");
    // Alternate order to avoid consistently giving one format the hotter device.
    std::vector<double> raw_grouped_gpu, raw_grouped_wall;
    uint32_t raw_dispatches = 0, f11_dispatches = 0;
    for (unsigned sample = 0; sample < 16; ++sample) {
        for (bool f11 : {bool(sample % 2), !bool(sample % 2)}) {
            request.slots = f11 ? compressed.data() : raw.data();
            const auto start = Clock::now();
            if (!run_moe_batch(disp, request, ws, ce)) return fail("grouped timing");
            const double wall = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            if (!compare(columns)) return false;
            (f11 ? f11_dispatches : raw_dispatches) = ws.dispatches;
            (f11 ? grouped_gpu : raw_grouped_gpu).push_back(ws.gpu_seconds * 1e6 / columns);
            (f11 ? grouped_wall : raw_grouped_wall).push_back(wall / columns);
        }
    }
    if (!memory.capture("grouped_timing" + suffix)) return fail("memory sample");
    result = {layer, ws.active_experts, ws.grouped_rows, columns, ws.storage.bytes() + ws.panels.bytes(),
              compute_mean(serial_gpu), compute_mean(serial_wall), compute_mean(grouped_gpu), compute_mean(grouped_wall),
              max_weight_ulp, compute_mean(fused_wall)};
    stats.push_back(summarize_samples("B1_dynamic_bf16" + suffix, 1, 1, 24, bf16_gpu, bf16_wall));
    stats.push_back(summarize_samples("grouped_dynamic_bf16" + suffix, columns, 1, raw_dispatches,
                                      raw_grouped_gpu, raw_grouped_wall));
    stats.push_back(summarize_samples("B1_dynamic_gd" + suffix, 1, 1, 24, serial_gpu, serial_wall));
    stats.push_back(summarize_samples("B1_dynamic_host_serial" + suffix, 1, 1, 23, host_serial_gpu, host_serial_wall));
    stats.push_back(summarize_samples("B1_dynamic_host" + suffix, 1, 1, 23, host_gpu, host_wall));
    stats.push_back(summarize_samples("grouped_dynamic" + suffix, columns, 1, f11_dispatches, grouped_gpu, grouped_wall));
    printf("PASS L%u: %u columns, %u experts, %u grouped rows, %.2fx wall throughput, %.2fx GPU throughput\n",
           layer, columns, ws.active_experts, ws.grouped_rows, result.serial_wall_us / result.grouped_wall_us,
           result.serial_gpu_us / result.grouped_gpu_us);
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    stbl::metal::BenchmarkLock benchmark_lock;
    if (!benchmark_lock.acquire()) return 75;
    std::string ckpt, f11, f11res, kernels_path = "kernels.metal";
    std::string archive_path = "../../../docs/metal/phase2.6-m5pro-full.json";
    std::string json_path = "../../build/metal/compute/opt-throughput.json";
    std::string samples_str = "96", chain_samples_str = "24";
    std::string mode = "benchmark";

    const std::vector<std::pair<const char *, std::string *>> options = {
        {"--mode", &mode},
        {"--ckpt", &ckpt},
        {"--f11", &f11},
        {"--f11res", &f11res},
        {"--kernels", &kernels_path},
        {"--route-archive", &archive_path},
        {"--json", &json_path},
        {"--samples", &samples_str},
        {"--chain-samples", &chain_samples_str},
    };
    const StrictArgResult arg_res = StrictArgParser::parse(argc, argv, options);
    if (!arg_res.ok) {
        fprintf(stderr, "Argument error [%s]: %s\n", arg_res.error_field.c_str(), arg_res.error_message.c_str());
        return 2;
    }
    if (ckpt.empty() || (mode != "benchmark" && mode != "verify")) {
        fprintf(stderr, "usage: phase2_bench_throughput --ckpt DIR [--mode benchmark|verify] [--f11 DIR] [--f11res DIR] [--kernels FILE] "
                        "[--route-archive FILE] [--json FILE] [--samples N] [--chain-samples N]\n");
        return 2;
    }
    while (ckpt.size() > 1 && ckpt.back() == '/') ckpt.pop_back();
    if (f11.empty()) f11 = ckpt + ".f11";
    if (f11res.empty()) f11res = ckpt + ".f11res";

    uint64_t single_samples = 96, chain_samples = 24;
    if (!parse_u64_strict(samples_str, single_samples) || single_samples == 0 ||
        !parse_u64_strict(chain_samples_str, chain_samples) || chain_samples == 0) {
        fprintf(stderr, "Invalid --samples or --chain-samples value\n");
        return 2;
    }

    const std::string started = utc_now_iso();
    HostEnvironment host_env = capture_host_environment_start();
    ThroughputMemory memory;
    if (!memory.capture("start")) return 1;

    std::unique_ptr<WeightStore> store;
    Error we;
    if (!WeightStore::open(ckpt, {f11, f11res}, qwen4_moe_production_spec(), store, we) || !store) {
        fprintf(stderr, "WeightStore::open failed: %s\n", we.format().c_str());
        return 1;
    }
    std::unique_ptr<Dispatcher> disp;
    ComputeError ce;
    if (!Dispatcher::create(kernels_path, "", disp, ce) || !disp) {
        fprintf(stderr, "Dispatcher::create failed: %s\n", ce.format().c_str());
        return 1;
    }

    std::string archive, read_err;
    if (!read_file_bytes(archive_path, archive, read_err)) {
        fprintf(stderr, "Cannot read route archive: %s\n", read_err.c_str());
        return 1;
    }

    SelectionManifest groups;
    std::string err = choose_groups([&](SelectionGroup &g) { return checkpoint_routes(*store, g); }, groups);
    if (err.empty()) err = check_archived_routes(groups, archive);
    if (err.empty()) {
        for (auto &g : groups) {
            for (uint32_t r = 0; r < kRanks; ++r) {
                if (!store->locate_expert(ExpertGroup::kMain, g.layer, g.routes.expert_ids[r], g.slots[r].expert, we)) {
                    err = we.format();
                    break;
                }
            }
            if (!err.empty()) break;
        }
    }
    if (!err.empty()) {
        fprintf(stderr, "Manifest setup failed: %s\n", err.c_str());
        return 1;
    }

    if (!memory.capture("setup")) return 1;
    SelectionPool pool;
    PoolReport pool_report(PoolKind::Real);
    err = preload_pool(*disp, *store, groups, pool, pool_report);
    if (err.empty()) err = populate_real_controls(*disp, groups, pool, err) ? "" : err;
    SharedF11WStore f11w;
    const bool loaded = err.empty() && load_shared_f11w_store(*disp, *store, f11w, err);
    if (!memory.capture("preload")) return 1;
    if (!loaded) {
        fprintf(stderr, "Setup failed: %s\n", err.c_str());
        return 1;
    }

    printf("Device: %s | Kernel SHA256: %s\n", disp->device_caps().name.c_str(),
           disp->compiler_settings().kernel_sha256.c_str());

    // Exactness Gate 1: F11 W-layout
    uint64_t gate1_mats = 0;
    if (!verify_gate1_f11w(*disp, pool, f11w, gate1_mats, err)) {
        fprintf(stderr, "FAIL Gate 1: %s\n", err.c_str());
        return 1;
    }
    printf("PASS Gate 1 (F11 W-layout): %llu real matrices verified (0 FP32 diffs, 0 BF16 diffs)\n",
           static_cast<unsigned long long>(gate1_mats));

    // Exactness Gate 2: GPU route_select & fused sublayer
    Gate2Summary g2{};
    if (!verify_gate2_fused(*disp, groups, pool, f11w, g2, err)) {
        fprintf(stderr, "FAIL Gate 2: %s\n", err.c_str());
        return 1;
    }
    printf("PASS Gate 2 (host logits and experimental GPU routing, 48 groups): route_id_diffs=%llu, "
           "max_route_w_ulp=%u, batch_fused_diffs=%llu, bf16sh_vs_f11wsh_diffs=%llu, "
           "fused_vs_ctrl_diffs=%llu (max %u BF16 ULP)\n",
           static_cast<unsigned long long>(g2.route_id_diffs), g2.max_route_weight_ulp,
           static_cast<unsigned long long>(g2.batch_fused_bf16_diffs),
           static_cast<unsigned long long>(g2.fused_bf16sh_vs_f11wsh_diffs),
           static_cast<unsigned long long>(g2.fused_vs_ctrl_diffs), g2.fused_vs_ctrl_max_bf16_ulp);

    // Exactness Gate 3: Fixed-route multi-column NC in {2, 4, 8, 16, 32}
    uint64_t gate3_cols = 0;
    if (!verify_gate3_multicolumn(*disp, groups, pool, gate3_cols, err)) {
        fprintf(stderr, "FAIL Gate 3: %s\n", err.c_str());
        return 1;
    }
    printf("PASS Gate 3 (fixed routes, NC=2,4,8,16,32): %llu multi-column slices verified (0 FP32 diffs, 0 BF16 diffs)\n",
           static_cast<unsigned long long>(gate3_cols));
    if (!memory.capture("verification")) return 1;
    if (mode == "verify") {
        if (gate1_mats != 120 || gate3_cols != 2976) {
            fprintf(stderr, "Incomplete resident matrix or column coverage\n");
            return 1;
        }
        return 0;
    }

    // Prepare reusable benchmark buffers + prebuilt distinct multi-group NC input slab (48 * 32 * 4096 B).
    const auto &shape = kQwen4MoeSublayerShape;
    MoeSublayerLayout lay{};
    if (!moe_sublayer_layout(shape, kMoeTraceNone, lay, ce)) return 1;
    DeviceBuffer bench_scratch, bench_out, bench_routes, mc_input_slab;
    McWorkspace ws;
    if (!disp->alloc_shared(lay.total_bytes, bench_scratch, ce) ||
        !disp->alloc_shared(kRanks * kVectorBytes, bench_out, ce) ||
        !disp->alloc_shared(sizeof(RouteResultDevice), bench_routes, ce) ||
        !disp->alloc_shared(kSelectionGroups * McWorkspace::kMaxNc * 4096ull, mc_input_slab, ce) ||
        !ws.allocate(*disp, ce)) {
        fprintf(stderr, "Benchmark buffer allocation failed: %s\n", ce.format().c_str());
        return 1;
    }
    for (uint32_t gi = 0; gi < kSelectionGroups; ++gi) {
        for (uint32_t c = 0; c < McWorkspace::kMaxNc; ++c) {
            const uint32_t src_g = (gi + c) % kSelectionGroups;
            memcpy(data(mc_input_slab, (gi * McWorkspace::kMaxNc + c) * 4096ull), groups[src_g].x.data(), 4096ull);
        }
    }

    if (!memory.capture("buffers")) return 1;
    // Warm up each preloaded expert group once before collecting samples.
    for (uint32_t gi = 0; gi < kSelectionGroups; ++gi) {
        CommandBatch b;
        GemvTiming t;
        MoeSublayerFusedRequest req{};
        req.shape = shape;
        req.router = &pool.router[groups[gi].layer];
        req.shared = &pool.shared[groups[gi].layer];
        req.slots = pool.ready[gi].packed.data();
        req.slot_count = kRanks;
        req.routes_buf = &bench_routes;
        req.routes_slice = bench_routes.slice(0, sizeof(RouteResultDevice));
        req.input = &pool.inputs;
        req.input_slice = pool.input_slice(gi);
        req.scratch = &bench_scratch;
        req.scratch_slice = bench_scratch.slice(0, lay.total_bytes);
        req.output = &bench_out;
        req.output_slice = bench_out.slice(0, kVectorBytes);
        if (!disp->begin_batch(b, ce) || !encode_moe_sublayer_fused(*disp, b, req, ce) ||
            !disp->commit(b, ce) || !disp->wait(b, t, ce)) {
            fprintf(stderr, "Warmup failed: %s\n", ce.format().c_str());
            return 1;
        }
    }

    if (!memory.capture("warmup")) return 1;
    std::vector<BenchmarkStat> stats;
    using Clock = std::chrono::steady_clock;

    auto bench_loop = [&](const std::string &name,
                          uint32_t nc,
                          uint32_t sublayers_per_sample,
                          uint32_t dispatches_per_layer,
                          size_t count,
                          auto &&fn) -> bool {
        std::vector<double> gpu_v, wall_v;
        gpu_v.reserve(count);
        wall_v.reserve(count);
        const double denom = static_cast<double>(nc) * static_cast<double>(sublayers_per_sample);
        for (size_t s = 0; s < count; ++s) {
            double g_us = 0.0, w_us = 0.0;
            if (!fn(s, g_us, w_us) || !std::isfinite(g_us) || !std::isfinite(w_us) ||
                g_us <= 0 || w_us <= 0) {
                fprintf(stderr, "%s sample %zu failed %s\n", name.c_str(), s, ce.format().c_str());
                return false;
            }
            gpu_v.push_back(g_us / denom);
            wall_v.push_back(w_us / denom);
        }
        stats.push_back(summarize_samples(name, nc, sublayers_per_sample, dispatches_per_layer, gpu_v, wall_v));
        return true;
    };

    // 1. Refactored B=1 Baseline APIs: eight_gate_up (bf16/F11), eight_down (bf16/F11), fixed_routes, complete_sublayer
    for (bool f11 : {false, true}) {
        for (bool down : {false, true}) {
            const std::string label = std::string("refactored_B1_eight_") + (down ? "down_" : "gate_up_") +
                                      (f11 ? "f11" : "bf16");
            if (!bench_loop(label, 1u, 1u, 8u, single_samples, [&](size_t s, double &g_us, double &w_us) -> bool {
                const uint32_t gi = static_cast<uint32_t>(s % kSelectionGroups);
                ProjectionView views[kRanks];
                ProjectionBuffers bufs[kRanks];
                const auto &slots = f11 ? pool.ready[gi].packed : pool.ready[gi].bf16;
                const auto *in_buf = down ? &pool.down_inputs : &pool.inputs;
                for (uint32_t r = 0; r < kRanks; ++r) {
                    const auto &a = down ? slots[r].down : slots[r].gate_up;
                    views[r] = projection_view(pool, slots[r], gi, r, down);
                    views[r].output_bf16 = bench_out.slice(r * 2ull * views[r].rows, 2ull * views[r].rows);
                    bufs[r] = {a.weights, a.exceptions, in_buf, &bench_out, nullptr};
                }
                const auto variant = down ? down_candidate_variant() : gate_up_candidate_variant();
                GemvTiming t;
                const auto t0 = Clock::now();
                if (!disp->time_gemv_batch(views, bufs, kRanks, variant, t, ce)) {
                    fprintf(stderr, "%s failed: %s\n", label.c_str(), ce.format().c_str());
                    return false;
                }
                w_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                g_us = t.gpu_seconds * 1e6;
                return true;
            })) return 1;
        }
    }

    if (!bench_loop("refactored_B1_fixed_routes_gd", 1u, 1u, 18u, single_samples,
                    [&](size_t s, double &g_us, double &w_us) -> bool {
        const uint32_t gi = static_cast<uint32_t>(s % kSelectionGroups);
        RoutedExpertsRequest req{};
        req.shape = shape.routed;
        for (uint32_t r = 0; r < kRanks; ++r) {
            req.expert_ids[r] = groups[gi].routes.expert_ids[r];
            req.weights[r] = groups[gi].routes.weights[r];
        }
        req.slots = pool.ready[gi].packed.data();
        req.slot_count = kRanks;
        req.input = &pool.inputs;
        req.input_slice = pool.input_slice(gi);
        req.scratch = &bench_scratch;
        req.scratch_slice = bench_scratch.slice(0, lay.routed_layout.total_bytes);
        req.output = &bench_out;
        req.output_slice = bench_out.slice(0, kVectorBytes);
        req.gate_up_variant = gate_up_candidate_variant();
        req.down_variant = down_candidate_variant();
        RoutedExpertsPlan plan;
        CommandBatch b;
        GemvTiming t;
        const auto t0 = Clock::now();
        if (!disp->begin_batch(b, ce) || !encode_routed_experts(*disp, b, req, plan, ce) ||
            !disp->commit(b, ce) || !disp->wait(b, t, ce)) {
            return false;
        }
        w_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        g_us = t.gpu_seconds * 1e6;
        return true;
    })) return 1;

    if (!bench_loop("refactored_B1_complete_sublayer_gd", 1u, 1u, 24u, single_samples,
                    [&](size_t s, double &g_us, double &w_us) -> bool {
        const uint32_t gi = static_cast<uint32_t>(s % kSelectionGroups);
        const auto &g = groups[gi];
        RouterRequest rreq{shape, &pool.router[g.layer], &pool.inputs, pool.input_slice(gi),
                           &bench_scratch, bench_scratch.slice(0, lay.total_bytes), kMoeTraceNone};
        RouterPlan rplan;
        CommandBatch first, last;
        GemvTiming t0_gpu, t1_gpu;
        RouteSelection sel;
        MoeSublayerRequest sreq{};
        MoeSublayerPlan splan;
        const auto t0 = Clock::now();
        if (!disp->begin_batch(first, ce) || !encode_router(*disp, first, rreq, rplan, ce) ||
            !disp->commit(first, ce) || !disp->wait(first, t0_gpu, ce)) return false;
        const auto *logits = reinterpret_cast<const uint16_t *>(data(bench_scratch, lay.logits_bf16));
        if (!select_routes(logits, shape.routed, sel, nullptr, ce)) return false;
        sreq.shape = shape;
        if (!set_routes(sreq, sel, ce)) return false;
        sreq.slots = pool.ready[gi].packed.data();
        sreq.slot_count = kRanks;
        sreq.router = &pool.router[g.layer];
        sreq.shared = &pool.shared[g.layer];
        sreq.input = &pool.inputs;
        sreq.input_slice = pool.input_slice(gi);
        sreq.scratch = &bench_scratch;
        sreq.scratch_slice = bench_scratch.slice(0, lay.total_bytes);
        sreq.output = &bench_out;
        sreq.output_slice = bench_out.slice(0, kVectorBytes);
        sreq.gate_up_variant = gate_up_candidate_variant();
        sreq.down_variant = down_candidate_variant();
        if (!disp->begin_batch(last, ce) || !encode_moe_sublayer(*disp, last, sreq, splan, ce) ||
            !disp->commit(last, ce) || !disp->wait(last, t1_gpu, ce)) return false;
        w_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        g_us = (t0_gpu.gpu_seconds + t1_gpu.gpu_seconds) * 1e6;
        return true;
    })) return 1;

    // 2. B=1 GPU-routed Single-CB & Chain40 (both BF16 shared and F11W shared)
    for (bool use_w : {false, true}) {
        const uint32_t d_cnt = use_w ? 11u : 10u;
        const std::string single_name = use_w ? "B1_fused_single_cb_f11wsh" : "B1_fused_single_cb_bf16sh";
        if (!bench_loop(single_name, 1u, 1u, d_cnt, single_samples,
                        [&](size_t s, double &g_us, double &w_us) -> bool {
            const uint32_t gi = static_cast<uint32_t>(s % kSelectionGroups);
            const uint32_t layer = groups[gi].layer;
            MoeSublayerFusedRequest req{};
            req.shape = shape;
            req.router = &pool.router[layer];
            req.shared = &pool.shared[layer];
            if (use_w) {
                req.shared_f11_w_buf = &f11w.buf;
                req.shared_gate_w_block = f11w.gate[layer];
                req.shared_up_w_block = f11w.up[layer];
                req.shared_down_w_block = f11w.down[layer];
            }
            req.slots = pool.ready[gi].packed.data();
            req.slot_count = kRanks;
            req.routes_buf = &bench_routes;
            req.routes_slice = bench_routes.slice(0, sizeof(RouteResultDevice));
            req.input = &pool.inputs;
            req.input_slice = pool.input_slice(gi);
            req.scratch = &bench_scratch;
            req.scratch_slice = bench_scratch.slice(0, lay.total_bytes);
            req.output = &bench_out;
            req.output_slice = bench_out.slice(0, kVectorBytes);
            CommandBatch b;
            GemvTiming t;
            const auto t0 = Clock::now();
            if (!disp->begin_batch(b, ce) || !encode_moe_sublayer_fused(*disp, b, req, ce) ||
                !disp->commit(b, ce) || !disp->wait(b, t, ce)) return false;
            w_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            g_us = t.gpu_seconds * 1e6;
            return true;
        })) return 1;

        const std::string chain_name = use_w ? "B1_fused_independent40_f11wsh" : "B1_fused_independent40_bf16sh";
        if (!bench_loop(chain_name, 1u, kMainLayers, d_cnt, chain_samples,
                        [&](size_t, double &g_us, double &w_us) -> bool {
            CommandBatch b;
            GemvTiming t;
            const auto t0 = Clock::now();
            if (!disp->begin_batch(b, ce)) return false;
            for (uint32_t l = 0; l < kMainLayers; ++l) {
                MoeSublayerFusedRequest req{};
                req.shape = shape;
                req.router = &pool.router[l];
                req.shared = &pool.shared[l];
                if (use_w) {
                    req.shared_f11_w_buf = &f11w.buf;
                    req.shared_gate_w_block = f11w.gate[l];
                    req.shared_up_w_block = f11w.up[l];
                    req.shared_down_w_block = f11w.down[l];
                }
                req.slots = pool.ready[l].packed.data();
                req.slot_count = kRanks;
                req.routes_buf = &bench_routes;
                req.routes_slice = bench_routes.slice(0, sizeof(RouteResultDevice));
                req.input = &pool.inputs;
                req.input_slice = pool.input_slice(l);
                req.scratch = &bench_scratch;
                req.scratch_slice = bench_scratch.slice(0, lay.total_bytes);
                req.output = &bench_out;
                req.output_slice = bench_out.slice(0, kVectorBytes);
                if (!encode_moe_sublayer_fused(*disp, b, req, ce)) return false;
            }
            if (!disp->commit(b, ce) || !disp->wait(b, t, ce)) return false;
            w_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            g_us = t.gpu_seconds * 1e6;
            return true;
        })) return 1;
    }

    // One B=1 submission per input. Rotate groups between columns, keeping
    // exactly the same inputs, ranks and weights as the widest fixed-route test.
    if (!bench_loop("B1_fixed_sublayer", 1u, 1u, 23u, kSelectionGroups * McWorkspace::kMaxNc,
                    [&](size_t s, double &g_us, double &w_us) -> bool {
        const uint32_t gi = s % kSelectionGroups;
        const uint32_t col = s / kSelectionGroups;
        const auto &g = groups[gi];
        MoeSublayerRequest req{};
        req.shape = shape;
        req.router = &pool.router[g.layer];
        req.shared = &pool.shared[g.layer];
        req.slots = pool.ready[gi].packed.data();
        req.slot_count = kRanks;
        req.gate_up_variant = gate_up_candidate_variant();
        req.down_variant = down_candidate_variant();
        req.input = &mc_input_slab;
        req.input_slice = mc_input_slab.slice((gi * McWorkspace::kMaxNc + col) * kVectorBytes, kVectorBytes);
        req.scratch = &bench_scratch;
        req.scratch_slice = bench_scratch.slice(0, lay.total_bytes);
        req.output = &bench_out;
        req.output_slice = bench_out.slice(0, kVectorBytes);
        CommandBatch b;
        MoeSublayerPlan plan;
        GemvTiming t;
        const auto start = Clock::now();
        if (!set_routes(req, g.routes, ce) || !disp->begin_batch(b, ce) ||
            !encode_moe_sublayer(*disp, b, req, plan, ce) || !disp->commit(b, ce) || !disp->wait(b, t, ce)) return false;
        w_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        g_us = t.gpu_seconds * 1e6;
        return true;
    })) return 1;

    for (uint32_t nc : kWidths) {
        for (uint32_t layers : {1u, uint32_t(kMainLayers)}) {
            const std::string name = "MC" + std::to_string(nc) + "_fixed_sublayer" +
                                     (layers == 1 ? "" : "_independent40");
            if (!bench_loop(name, nc, layers, 8u, layers == 1 ? single_samples : chain_samples,
                            [&](size_t s, double &g_us, double &w_us) -> bool {
                CommandBatch batch;
                GemvTiming t;
                const auto start = Clock::now();
                if (!disp->begin_batch(batch, ce)) return false;
                for (uint32_t l = 0; l < layers; ++l) {
                    const uint32_t gi = layers == 1 ? s % kSelectionGroups : l;
                    const auto &g = groups[gi];
                    const auto in = mc_input_slab.slice(gi * McWorkspace::kMaxNc * kVectorBytes, nc * kVectorBytes);
                    if (!encode_fixed_mc(*disp, batch, pool, ws, gi, g.layer, nc, in, &mc_input_slab,
                                         g.routes.weights, ce)) return false;
                }
                if (!disp->commit(batch, ce) || !disp->wait(batch, t, ce) || t.dispatches != layers * 8) return false;
                w_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                g_us = t.gpu_seconds * 1e6;
                return true;
            })) return 1;
        }
    }

    if (!memory.capture("fixed_timing")) return 1;
    // All prior submissions have completed. Drop the 384-slot comparison pool
    // before a full layer of BF16 and packed experts is made resident. The
    // router and shared projections still point into pool.residents.
    pool.ready = {};
    pool.bf16 = {};
    pool.packed = {};
    pool.inputs = {};
    pool.down_inputs = {};
    f11w = {};
    if (!memory.capture("release_pool")) return 1;
    std::vector<GroupResult> grouped;
    for (uint32_t layer : {0u, 19u, 39u}) {
        GroupResult result;
        if (!measure_grouped(memory, *disp, *store, pool, layer, 2048, stats, result, err)) {
            fprintf(stderr, "Grouped test failed: %s\n", err.c_str());
            return 1;
        }
        if (!memory.capture("release_L" + std::to_string(layer))) return 1;
        grouped.push_back(result);
    }
    capture_host_environment_end(host_env);
    if (!memory.capture("finalize")) return 1;

    printf("\n%-40s %4s %6s %7s %9s %9s %9s %9s\n", "Microseconds per column per sublayer",
           "NC", "Layers", "Samples", "GPU p50", "GPU p95", "Wall p50", "Wall p95");
    const BenchmarkStat *fused = nullptr;
    for (const auto &st : stats) {
        if (st.name == "B1_fused_single_cb_bf16sh") fused = &st;
        printf("%-40s %4u %6u %7zu %9.2f %9.2f %9.2f %9.2f\n", st.name.c_str(), st.nc, st.sublayers_per_sample,
               st.samples, st.gpu_p50_us, st.gpu_p95_us, st.wall_p50_us, st.wall_p95_us);
    }
    if (!fused) return 1;
    const bool mem_ok = memory.valid();
    const bool valid = mem_ok && host_env.power_source == "ac_power" && host_env.has_low_power_mode &&
                       !host_env.low_power_mode && host_env.thermal_state_start == "nominal" &&
                       host_env.thermal_state_end == "nominal";
    const bool grouped_wall_target = valid && std::all_of(grouped.begin(), grouped.end(), [](const auto &g) {
        return g.serial_wall_us >= 10 * g.grouped_wall_us;
    });
    const bool pass_10x = valid && fused->gpu_p50_us * 10 <= kBaselineGdGpuUs &&
                          fused->wall_p50_us * 10 <= kBaselineGdWallUs;

    // Write JSON report
    std::ostringstream js;
    js << std::setprecision(17);
    js << "{\n";
    js << "  \"kind\": \"resident_moe_throughput\",\n";
    js << "  \"measurement_valid\": " << (valid ? "true" : "false") << ",\n";
    js << "  \"started_utc\": " << json_escape(started) << ",\n";
    js << "  \"finished_utc\": " << json_escape(utc_now_iso()) << ",\n";
    js << "  \"grouped_dynamic_wall_10x_met\": " << (grouped_wall_target ? "true" : "false") << ",\n";
    js << "  \"repo_revision\": " << json_escape(STBL_REPO_REVISION) << ",\n";
    js << "  \"units\": \"microseconds per input column per independent sublayer or listed operation\",\n";
    js << "  \"fixed_routes\": \"same 8 experts and weights for all columns, router excluded\",\n";
    js << "  \"b1_dynamic_10x_met\": " << (pass_10x ? "true" : "false") << ",\n";
    js << "  \"b1_dynamic_gpu_speedup\": " << kBaselineGdGpuUs / fused->gpu_p50_us << ",\n";
    js << "  \"b1_dynamic_wall_speedup\": " << kBaselineGdWallUs / fused->wall_p50_us << ",\n";
    js << "  \"baseline_p276_gd\": {\"gpu_p50_us\": " << kBaselineGdGpuUs
       << ", \"wall_p50_us\": " << kBaselineGdWallUs << "},\n";
    js << "  \"device\": {\"name\": " << json_escape(disp->device_caps().name) << "},\n";
    js << "  \"kernel_sha256\": " << json_escape(disp->compiler_settings().kernel_sha256) << ",\n";
    js << "  \"host\": " << host_environment_json(host_env) << ",\n";
    js << "  \"memory\": " << memory.json() << ",\n";
    js << "  \"exactness_gates\": {\n";
    js << "    \"gate1_f11w_matrices\": " << gate1_mats << ",\n";
    js << "    \"gate1_f32_diffs\": 0, \"gate1_bf16_diffs\": 0,\n";
    js << "    \"gate2_route_id_diffs\": " << g2.route_id_diffs << ",\n";
    js << "    \"gate2_max_route_weight_ulp\": " << g2.max_route_weight_ulp << ",\n";
    js << "    \"gate2_batch_fused_bf16_diffs\": " << g2.batch_fused_bf16_diffs << ",\n";
    js << "    \"gate2_bf16sh_vs_f11wsh_diffs\": " << g2.fused_bf16sh_vs_f11wsh_diffs << ",\n";
    js << "    \"gate2_fused_vs_ctrl_bf16_diffs\": " << g2.fused_vs_ctrl_diffs << ",\n";
    js << "    \"gate2_fused_vs_ctrl_max_bf16_ulp\": " << g2.fused_vs_ctrl_max_bf16_ulp << ",\n";
    js << "    \"gate3_mc_columns_verified\": " << gate3_cols << ",\n";
    js << "    \"gate3_f32_diffs\": 0, \"gate3_bf16_diffs\": 0\n";
    js << "  },\n";
    js << "  \"dynamic_batches\": [\n";
    for (const auto &g : grouped) {
        js << "    {\"layer\":" << g.layer << ",\"input_columns\":" << g.columns
           << ",\"host_partitions\":4,\"host_serial_logits_checked\":" << g.columns * kQwen4RoutedShape.num_experts
           << ",\"host_logits_checked\":" << g.columns * kQwen4RoutedShape.num_experts
           << ",\"host_logit_diffs\":0,\"host_route_id_diffs\":0,\"host_weight_bit_diffs\":0,\"host_bf16_diffs\":0"
           << ",\"active_experts\":" << g.active << ",\"grouped_rows_with_padding\":" << g.padded
           << ",\"workspace_bytes\":" << g.scratch << ",\"route_id_diffs\":0,\"weight_bit_diffs\":0,\"bf16_diffs\":0"
           << ",\"serial_gpu_mean_us\":" << g.serial_gpu_us << ",\"serial_wall_mean_us\":" << g.serial_wall_us
           << ",\"grouped_gpu_mean_us\":" << g.grouped_gpu_us << ",\"grouped_wall_mean_us\":" << g.grouped_wall_us
           << ",\"fused_route_id_diffs\":0,\"fused_bf16_weight_diffs\":0,\"fused_bf16_diffs\":0"
           << ",\"fused_max_weight_ulp\":" << g.fused_max_weight_ulp
           << ",\"fused_wall_mean_us\":" << g.fused_wall_us
           << ",\"wall_throughput_vs_fused\":" << g.fused_wall_us / g.grouped_wall_us
           << ",\"gpu_throughput_ratio\":" << g.serial_gpu_us / g.grouped_gpu_us
           << ",\"wall_throughput_ratio\":" << g.serial_wall_us / g.grouped_wall_us
           << "}" << (&g == &grouped.back() ? "" : ",") << "\n";
    }
    js << "  ],\n";
    js << "  \"workloads\": [\n";
    for (size_t i = 0; i < stats.size(); ++i) {
        const auto &st = stats[i];
        js << "    {\"name\": " << json_escape(st.name)
           << ", \"nc\": " << st.nc
           << ", \"sublayers_per_sample\": " << st.sublayers_per_sample
           << ", \"dispatches_per_layer\": " << st.dispatches_per_layer
           << ", \"samples\": " << st.samples
           << ", \"gpu_p50_us\": " << st.gpu_p50_us
           << ", \"gpu_p95_us\": " << st.gpu_p95_us
           << ", \"gpu_min_us\": " << st.gpu_min_us
           << ", \"wall_p50_us\": " << st.wall_p50_us
           << ", \"wall_p95_us\": " << st.wall_p95_us
           << ", \"wall_min_us\": " << st.wall_min_us
           << ", \"gpu_us\": [";
        for (size_t j = 0; j < st.samples; ++j) js << (j ? "," : "") << st.gpu_samples[j];
        js << "], \"wall_us\": [";
        for (size_t j = 0; j < st.samples; ++j) js << (j ? "," : "") << st.wall_samples[j];
        js << "]}" << (i + 1 < stats.size() ? "," : "") << "\n";
    }
    js << "  ]\n";
    js << "}\n";

    if (!atomic_write_text(json_path, js.str())) {
        fprintf(stderr, "Failed writing throughput JSON report to %s\n", json_path.c_str());
        return 1;
    }
    printf("Report written to %s\n", json_path.c_str());

    if (!mem_ok) {
        fprintf(stderr, "FAIL: swap, memory pressure or Metal budget exceeded. See memory.phases.\n");
        return 1;
    }
    if (!valid) {
        fprintf(stderr, "FAIL: measurement requires AC power, no low power mode, and nominal thermal state\n");
        return 1;
    }
    printf("Dynamic B=1 versus P2.7.6 GD forward p50: GPU %.2fx, wall %.2fx. 10x target %s.\n",
           kBaselineGdGpuUs / fused->gpu_p50_us, kBaselineGdWallUs / fused->wall_p50_us,
           pass_10x ? "met" : "not met");
    return 0;
}
