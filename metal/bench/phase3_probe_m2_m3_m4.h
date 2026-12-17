#pragma once

// Measurements 2 (one batch per layer vs two-batch),
// 3 (host round trip for one router GEMV via 5 mechanisms x idle/queued),
// and 4 (40-layer order check: independent vs chained).

#include "phase3_probe_common.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/moe_sublayer.h"
#include "models/qwen4_moe/metal/resident_stage.h"
#include "models/qwen4_moe/metal/route_select.h"
#include "report.h"

namespace stbl::metal::phase3 {

constexpr uint32_t kNumMainLayers = 40;
constexpr uint32_t kTopK = 8;
constexpr uint64_t kVecBytes = 2048ull * 2ull;  // 4,096 B

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline bool bf16_is_finite(uint16_t b) {
    return (b & 0x7f80u) != 0x7f80u;
}

struct AllLayerFixture {
    static constexpr uint64_t kSlotBytesLocal = 4374528ull;
    static constexpr uint64_t kGateUpPacked = 2899968ull;
    static constexpr uint64_t kDownPacked = 1474560ull;

    stbl::metal::compute::DeviceBuffer residents_buf;
    stbl::metal::compute::DeviceBuffer routed_buf;
    stbl::metal::compute::DeviceBuffer exc_buf;
    stbl::metal::compute::DeviceBuffer input_buf;
    stbl::metal::compute::DeviceBuffer scratch_buf;
    stbl::metal::compute::DeviceBuffer output_buf;
    stbl::metal::compute::DeviceBuffer output_ref_buf;

    stbl::models::qwen4_moe::metal::MoeSublayerLayout sub_layout;
    uint64_t resident_stride = 0;
    std::vector<stbl::models::qwen4_moe::metal::ReadyRouter> routers;
    std::vector<stbl::models::qwen4_moe::metal::ReadySharedExpert> shareds;
    std::vector<std::vector<stbl::models::qwen4_moe::metal::ReadyExpertSlot>> layer_slots;
    std::vector<stbl::models::qwen4_moe::metal::RouteSelection> fixed_routes;

    bool init(const stbl::metal::compute::Dispatcher &disp,
              const stbl::metal::weights::WeightStore &store,
              const LayerFds &lfds,
              std::string &err_out) {
        using namespace stbl::metal::compute;
        using namespace stbl::metal::weights;
        using namespace stbl::models::qwen4_moe::metal;

        ComputeError cerr;
        const auto &shape = kQwen4MoeSublayerShape;
        if (!moe_sublayer_layout(shape, kMoeTraceNone, sub_layout, cerr)) {
            err_out = cerr.format();
            return false;
        }
        LayerResidentOffsets res_off;
        if (!layer_resident_offsets(shape, res_off, cerr)) {
            err_out = cerr.format();
            return false;
        }
        resident_stride = res_off.total_bytes;

        const uint64_t exc_total = store.catalog().expert_store.esc_total;
        if (!disp.alloc_shared(kNumMainLayers * resident_stride, residents_buf, cerr) ||
            !disp.alloc_shared(kNumMainLayers * kTopK * kSlotBytesLocal, routed_buf, cerr) ||
            !disp.alloc_shared(exc_total + f11::kSlack, exc_buf, cerr) ||
            !disp.alloc_shared(kNumMainLayers * kVecBytes, input_buf, cerr) ||
            !disp.alloc_shared(kNumMainLayers * sub_layout.total_bytes, scratch_buf, cerr) ||
            !disp.alloc_shared(kNumMainLayers * kVecBytes, output_buf, cerr) ||
            !disp.alloc_shared(kNumMainLayers * kVecBytes, output_ref_buf, cerr)) {
            err_out = "AllLayerFixture alloc_shared failed: " + cerr.format();
            return false;
        }

        // Load exc.bin + slack.
        {
            ExpertDescriptor d0;
            Error werr;
            if (!store.locate_expert(ExpertGroup::kMain, 0, 0, d0, werr) ||
                !store.read_into({d0.combined_exception_range.file_id, 0, exc_total},
                                 static_cast<uint8_t *>(exc_buf.contents()), exc_total, werr)) {
                err_out = "AllLayerFixture exc.bin read failed: " + werr.format();
                return false;
            }
            memset(static_cast<uint8_t *>(exc_buf.contents()) + exc_total, 0, f11::kSlack);
        }

        // Stage all 40 layers' residents and load 8 fixed routed slots per layer.
        routers.resize(kNumMainLayers);
        shareds.resize(kNumMainLayers);
        layer_slots.assign(kNumMainLayers, std::vector<ReadyExpertSlot>(kTopK));
        fixed_routes.resize(kNumMainLayers);
        static constexpr float kRankWeights[kTopK] = {0.25f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.06f, 0.04f};

        uint8_t *res_ptr = static_cast<uint8_t *>(residents_buf.contents());
        uint8_t *rt_ptr = static_cast<uint8_t *>(routed_buf.contents());
        const BufferSlice exc_slice = exc_buf.slice(0, exc_buf.bytes());

        for (uint32_t L = 0; L < kNumMainLayers; ++L) {
            LayerResidents res;
            if (!load_layer_residents(store, L, shape, res, cerr) ||
                !copy_layer_residents(res, shape, res_ptr + static_cast<uint64_t>(L) * resident_stride,
                                      resident_stride, cerr) ||
                !describe_layer_residents(residents_buf, static_cast<uint64_t>(L) * resident_stride, shape,
                                          routers[L], shareds[L], cerr)) {
                err_out = "AllLayerFixture stage layer " + std::to_string(L) + " failed: " + cerr.format();
                return false;
            }

            fixed_routes[L].top_k = kTopK;
            for (uint32_t r = 0; r < kTopK; ++r) {
                const uint32_t eid = (L * 8u + r) % 256u;
                fixed_routes[L].expert_ids[r] = eid;
                fixed_routes[L].weights[r] = kRankWeights[r];

                ExpertDescriptor desc;
                Error werr;
                if (!store.locate_expert(ExpertGroup::kMain, L, eid, desc, werr) ||
                    !validate_expert_slot_partition(desc, kSlotBytesLocal, cerr)) {
                    err_out = "AllLayerFixture locate expert failed";
                    return false;
                }
                const uint64_t buf_off = (static_cast<uint64_t>(L) * kTopK + r) * kSlotBytesLocal;
                if (!pread_full(lfds.fds[L], rt_ptr + buf_off, kSlotBytesLocal,
                                static_cast<off_t>(static_cast<uint64_t>(eid) * kSlotBytesLocal))) {
                    err_out = "AllLayerFixture pread routed slot failed";
                    return false;
                }
                ReadyExpertSlot &slot = layer_slots[L][r];
                slot.expert_id = eid;
                slot.physical_slot = L * kTopK + r;
                for (int p = 0; p < 2; ++p) {
                    const auto &d = desc.projections[p];
                    ReadyProjection &rp = (p == 0) ? slot.gate_up : slot.down;
                    rp.layout = WeightLayout::kF11K;
                    rp.weights = &routed_buf;
                    rp.weights_slice = routed_buf.slice(buf_off + d.relative_offset, d.packed_bytes);
                    rp.exception_mode = ExceptionBindingMode::kGlobalList;
                    rp.exceptions = &exc_buf;
                    rp.exceptions_slice = exc_slice;
                    rp.exception_base = d.exception_range.offset;
                    rp.exception_length = d.exception_range.length;
                    F11KBinding b{rp.weights_slice.offset_bytes, d.rows, d.k, rp.exception_base, rp.exception_length};
                    if (!disp.bind_f11_k_block(routed_buf, b, cerr)) {
                        err_out = "AllLayerFixture bind_f11_k_block failed: " + cerr.format();
                        return false;
                    }
                }
            }
        }

        // Deterministic host-prepared BF16 inputs per layer (moderate scale so all logits/outputs are finite).
        SplitMix64 rng(0x4040404020202020ULL);
        uint16_t *in_ptr = static_cast<uint16_t *>(input_buf.contents());
        for (uint32_t L = 0; L < kNumMainLayers; ++L) {
            for (size_t i = 0; i < 2048; ++i) {
                const float v = static_cast<float>(rng.uniform01() * 0.25 - 0.125);
                in_ptr[static_cast<size_t>(L) * 2048u + i] = f32_to_bf16_rne(v);
            }
        }
        return true;
    }

    // Run one token via Phase 2 two-batch path (80 batches: 40 x [router wait, sublayer wait]).
    bool run_two_batch_token(const stbl::metal::compute::Dispatcher &disp,
                             const stbl::models::qwen4_moe::metal::F11Policy &policy,
                             const stbl::metal::compute::DeviceBuffer &out_target,
                             double &out_wall_us,
                             double &out_gpu_us,
                             double &out_select_us,
                             double &out_encode_us,
                             double &out_wait_wall_us,
                             std::string &err_out) const {
        using namespace stbl::metal::compute;
        using namespace stbl::models::qwen4_moe::metal;
        const auto &shape = kQwen4MoeSublayerShape;
        ComputeError cerr;

        out_gpu_us = 0.0;
        out_select_us = 0.0;
        out_encode_us = 0.0;
        out_wait_wall_us = 0.0;
        const auto tok_t0 = Clock::now();

        for (uint32_t L = 0; L < kNumMainLayers; ++L) {
            const BufferSlice in_slice = input_buf.slice(static_cast<uint64_t>(L) * kVecBytes, kVecBytes);
            const BufferSlice sc_slice = scratch_buf.slice(static_cast<uint64_t>(L) * sub_layout.total_bytes,
                                                           sub_layout.total_bytes);
            const BufferSlice out_slice = out_target.slice(static_cast<uint64_t>(L) * kVecBytes, kVecBytes);

            RouterRequest rreq;
            rreq.shape = shape;
            rreq.router = &routers[L];
            rreq.input = &input_buf;
            rreq.input_slice = in_slice;
            rreq.scratch = &scratch_buf;
            rreq.scratch_slice = sc_slice;

            CommandBatch b_router;
            RouterPlan rplan;
            GemvTiming t_router;
            const auto te0 = Clock::now();
            if (!disp.begin_batch(b_router, cerr) || !encode_router(disp, b_router, rreq, rplan, cerr)) {
                err_out = "M2 two-batch router encode failed: " + cerr.format();
                return false;
            }
            out_encode_us += us_since(te0);
            if (!disp.commit(b_router, cerr) || !disp.wait(b_router, t_router, cerr)) {
                err_out = "M2 two-batch router wait failed: " + cerr.format();
                return false;
            }
            out_gpu_us += t_router.gpu_seconds * 1e6;
            out_wait_wall_us += t_router.wall_seconds * 1e6;

            const auto ts0 = Clock::now();
            RouteSelection ignored;
            const auto *logits = reinterpret_cast<const uint16_t *>(
                static_cast<const uint8_t *>(scratch_buf.contents()) + sc_slice.offset_bytes +
                sub_layout.logits_bf16);
            if (!select_routes(logits, shape.routed, ignored, nullptr, cerr)) {
                err_out = "M2 two-batch select_routes failed: " + cerr.format();
                return false;
            }
            out_select_us += us_since(ts0);

            MoeSublayerRequest sreq;
            sreq.shape = shape;
            sreq.parts = kMoePartsAll;
            sreq.slots = layer_slots[L].data();
            sreq.slot_count = layer_slots[L].size();
            sreq.router = &routers[L];
            sreq.shared = &shareds[L];
            sreq.input = &input_buf;
            sreq.input_slice = in_slice;
            sreq.scratch = &scratch_buf;
            sreq.scratch_slice = sc_slice;
            sreq.output = &out_target;
            sreq.output_slice = out_slice;
            policy.bind(sreq);
            if (!set_routes(sreq, fixed_routes[L], cerr)) {
                err_out = cerr.format();
                return false;
            }

            CommandBatch b_sub;
            MoeSublayerPlan splan;
            GemvTiming t_sub;
            const auto te1 = Clock::now();
            if (!disp.begin_batch(b_sub, cerr) || !encode_moe_sublayer(disp, b_sub, sreq, splan, cerr)) {
                err_out = "M2 two-batch sublayer encode failed: " + cerr.format();
                return false;
            }
            out_encode_us += us_since(te1);
            if (!disp.commit(b_sub, cerr) || !disp.wait(b_sub, t_sub, cerr)) {
                err_out = "M2 two-batch sublayer wait failed: " + cerr.format();
                return false;
            }
            out_gpu_us += t_sub.gpu_seconds * 1e6;
            out_wait_wall_us += t_sub.wall_seconds * 1e6;
        }
        out_wall_us = us_since(tok_t0);
        return true;
    }

    // Run one token via one-batch-per-layer path (41 batches, 41 waits).
    // When `chained` is true, layer L >= 1 reads output[L - 1] as its input (tolerating nonfinite logits).
    bool run_one_batch_token(const stbl::metal::compute::Dispatcher &disp,
                             const stbl::models::qwen4_moe::metal::F11Policy &policy,
                             const stbl::metal::compute::DeviceBuffer &out_target,
                             bool chained,
                             double &out_wall_us,
                             double &out_gpu_us,
                             double &out_select_us,
                             double &out_encode_us,
                             double &out_wait_wall_us,
                             std::string &err_out) const {
        using namespace stbl::metal::compute;
        using namespace stbl::models::qwen4_moe::metal;
        const auto &shape = kQwen4MoeSublayerShape;
        ComputeError cerr;

        out_gpu_us = 0.0;
        out_select_us = 0.0;
        out_encode_us = 0.0;
        out_wait_wall_us = 0.0;
        const auto tok_t0 = Clock::now();

        auto input_for = [&](uint32_t L) -> std::pair<const DeviceBuffer *, BufferSlice> {
            if (!chained || L == 0) {
                return {&input_buf, input_buf.slice(static_cast<uint64_t>(L) * kVecBytes, kVecBytes)};
            }
            return {&out_target, out_target.slice(static_cast<uint64_t>(L - 1u) * kVecBytes, kVecBytes)};
        };

        for (uint32_t batch_idx = 0; batch_idx <= kNumMainLayers; ++batch_idx) {
            CommandBatch batch;
            const auto te0 = Clock::now();
            if (!disp.begin_batch(batch, cerr)) {
                err_out = "M2/M4 begin_batch failed: " + cerr.format();
                return false;
            }

            if (batch_idx > 0) {
                const uint32_t prev = batch_idx - 1u;
                const auto [in_b, in_s] = input_for(prev);
                const BufferSlice sc_s = scratch_buf.slice(static_cast<uint64_t>(prev) * sub_layout.total_bytes,
                                                           sub_layout.total_bytes);
                const BufferSlice out_s = out_target.slice(static_cast<uint64_t>(prev) * kVecBytes, kVecBytes);
                MoeSublayerRequest req;
                req.shape = shape;
                req.parts = kMoePartRouted | kMoePartCombine;
                req.slots = layer_slots[prev].data();
                req.slot_count = layer_slots[prev].size();
                req.router = &routers[prev];
                req.shared = &shareds[prev];
                req.input = in_b;
                req.input_slice = in_s;
                req.scratch = &scratch_buf;
                req.scratch_slice = sc_s;
                req.output = &out_target;
                req.output_slice = out_s;
                policy.bind(req);
                if (!set_routes(req, fixed_routes[prev], cerr)) {
                    err_out = cerr.format();
                    return false;
                }
                MoeSublayerPlan plan;
                if (!encode_moe_sublayer(disp, batch, req, plan, cerr)) {
                    err_out = "M2/M4 routed+combine encode failed: " + cerr.format();
                    return false;
                }
            }

            if (batch_idx < kNumMainLayers) {
                const uint32_t cur = batch_idx;
                const auto [in_b, in_s] = input_for(cur);
                const BufferSlice sc_s = scratch_buf.slice(static_cast<uint64_t>(cur) * sub_layout.total_bytes,
                                                           sub_layout.total_bytes);

                RouterRequest rreq;
                rreq.shape = shape;
                rreq.router = &routers[cur];
                rreq.input = in_b;
                rreq.input_slice = in_s;
                rreq.scratch = &scratch_buf;
                rreq.scratch_slice = sc_s;
                RouterPlan rplan;
                if (!encode_router(disp, batch, rreq, rplan, cerr)) {
                    err_out = "M2/M4 router encode failed: " + cerr.format();
                    return false;
                }

                MoeSublayerRequest sh_req;
                sh_req.shape = shape;
                sh_req.parts = kMoePartShared;
                sh_req.slots = layer_slots[cur].data();
                sh_req.slot_count = layer_slots[cur].size();
                sh_req.router = &routers[cur];
                sh_req.shared = &shareds[cur];
                sh_req.input = in_b;
                sh_req.input_slice = in_s;
                sh_req.scratch = &scratch_buf;
                sh_req.scratch_slice = sc_s;
                MoeSublayerPlan sh_plan;
                if (!encode_moe_sublayer(disp, batch, sh_req, sh_plan, cerr)) {
                    err_out = "M2/M4 shared encode failed: " + cerr.format();
                    return false;
                }
            }
            out_encode_us += us_since(te0);

            GemvTiming timing;
            if (!disp.commit(batch, cerr) || !disp.wait(batch, timing, cerr)) {
                err_out = "M2/M4 commit/wait failed: " + cerr.format();
                return false;
            }
            out_gpu_us += timing.gpu_seconds * 1e6;
            out_wait_wall_us += timing.wall_seconds * 1e6;

            if (batch_idx < kNumMainLayers) {
                const auto ts0 = Clock::now();
                const BufferSlice sc_s = scratch_buf.slice(static_cast<uint64_t>(batch_idx) * sub_layout.total_bytes,
                                                           sub_layout.total_bytes);
                const auto *logits = reinterpret_cast<const uint16_t *>(
                    static_cast<const uint8_t *>(scratch_buf.contents()) + sc_s.offset_bytes +
                    sub_layout.logits_bf16);
                RouteSelection ignored;
                ComputeError sel_err;
                const bool sel_ok = select_routes(logits, shape.routed, ignored, nullptr, sel_err);
                if (!sel_ok && !chained) {
                    err_out = "M2 select_routes failed: " + sel_err.format();
                    return false;
                }
                out_select_us += us_since(ts0);
            }
        }

        out_wall_us = us_since(tok_t0);
        return true;
    }
};

// -----------------------------------------------------------------------------
// Measurement 2: One batch per layer vs Two-batch path
// -----------------------------------------------------------------------------

struct SublayerTimingCell {
    std::string name;
    uint32_t batches_per_token = 0;
    uint32_t dispatches_per_token = 0;
    size_t warmup_tokens = 0;
    double warmup_wall_ms = 0.0;
    size_t measured_tokens = 0;
    Stats token_wall_us;
    Stats token_gpu_us;
    Stats layer_wall_us;
    Stats layer_gpu_us;
    Stats token_select_us;
    Stats token_encode_us;
    Stats token_wait_wall_us;

    std::string json() const {
        std::ostringstream os;
        os << "{\"name\":" << json_escape(name)
           << ",\"batches_per_token\":" << batches_per_token
           << ",\"dispatches_per_token\":" << dispatches_per_token
           << ",\"warmup_tokens\":" << warmup_tokens
           << ",\"warmup_wall_ms\":" << json_num(warmup_wall_ms, 2)
           << ",\"sample_count\":" << measured_tokens
           << ",\"token_wall_us\":" << stats_json(token_wall_us, 2)
           << ",\"token_gpu_us\":" << stats_json(token_gpu_us, 2)
           << ",\"layer_wall_us\":" << stats_json(layer_wall_us, 3)
           << ",\"layer_gpu_us\":" << stats_json(layer_gpu_us, 3)
           << ",\"token_select_us\":" << stats_json(token_select_us, 2)
           << ",\"token_encode_us\":" << stats_json(token_encode_us, 2)
           << ",\"token_wait_wall_us\":" << stats_json(token_wait_wall_us, 2)
           << "}";
        return os.str();
    }
};

struct M2Result {
    bool passed = false;
    std::string order;
    bool correctness_passed = false;
    uint32_t layers_checked = 0;
    uint64_t bit_mismatches = 0;
    uint64_t nonfinite_words = 0;
    std::string output_sha256;
    std::vector<SublayerTimingCell> cells;

    std::string json() const {
        std::ostringstream os;
        os << "{\"passed\":" << (passed ? "true" : "false")
           << ",\"order\":" << json_escape(order)
           << ",\"correctness_passed\":" << (correctness_passed ? "true" : "false")
           << ",\"layers_checked\":" << layers_checked
           << ",\"bit_mismatches\":" << bit_mismatches
           << ",\"nonfinite_words\":" << nonfinite_words
           << ",\"output_sha256\":" << json_escape(output_sha256)
           << ",\"p27_reference_layer_wall_p50_us\":[628.9,650.8]"
           << ",\"p27_reference_layer_gpu_p50_us\":[291.4,290.6]"
           << ",\"cells\":[";
        for (size_t i = 0; i < cells.size(); ++i) os << (i ? "," : "") << cells[i].json();
        os << "]}";
        return os.str();
    }
};

inline bool run_measurement_2(const stbl::metal::compute::Dispatcher &disp,
                              const AllLayerFixture &fix,
                              bool reverse,
                              M2Result &out,
                              std::string &err_out) {
    using namespace stbl::models::qwen4_moe::metal;
    out = M2Result{};
    out.order = reverse ? "reverse" : "forward";
    const F11Policy policy = F11Policy::selected(disp);
    fprintf(stderr, "=== Measurement 2: One batch per layer (%s) ===\n", out.order.c_str());

    // 1. Correctness proof: bit-for-bit equality across all 40 layers between two-batch and one-batch-per-layer.
    {
        memset(fix.scratch_buf.contents(), 0xee, fix.scratch_buf.bytes());
        memset(fix.output_ref_buf.contents(), 0xee, fix.output_ref_buf.bytes());
        double w0 = 0, g0 = 0, s0 = 0, e0 = 0, ww0 = 0;
        if (!fix.run_two_batch_token(disp, policy, fix.output_ref_buf, w0, g0, s0, e0, ww0, err_out)) {
            return false;
        }
        memset(fix.scratch_buf.contents(), 0xee, fix.scratch_buf.bytes());
        memset(fix.output_buf.contents(), 0xee, fix.output_buf.bytes());
        double w1 = 0, g1 = 0, s1 = 0, e1 = 0, ww1 = 0;
        if (!fix.run_one_batch_token(disp, policy, fix.output_buf, false, w1, g1, s1, e1, ww1, err_out)) {
            return false;
        }
        const uint16_t *ref_w = static_cast<const uint16_t *>(fix.output_ref_buf.contents());
        const uint16_t *got_w = static_cast<const uint16_t *>(fix.output_buf.contents());
        const size_t total_words = kNumMainLayers * 2048u;
        uint64_t mismatches = 0;
        uint64_t nonfinite = 0;
        for (size_t i = 0; i < total_words; ++i) {
            if (!bf16_is_finite(ref_w[i]) || !bf16_is_finite(got_w[i])) ++nonfinite;
            if (ref_w[i] != got_w[i]) ++mismatches;
        }
        out.layers_checked = kNumMainLayers;
        out.bit_mismatches = mismatches;
        out.nonfinite_words = nonfinite;
        out.output_sha256 = stbl::metal::compute::report::sha256_hex(
            static_cast<const uint8_t *>(fix.output_buf.contents()), kNumMainLayers * kVecBytes);
        if (mismatches != 0 || nonfinite != 0) {
            err_out = "M2 bit-for-bit proof failed: mismatches=" + std::to_string(mismatches) +
                      " nonfinite=" + std::to_string(nonfinite);
            return false;
        }
        out.correctness_passed = true;
        fprintf(stderr, "  Correctness: 40/40 layers bit-for-bit equal (0 mismatches, sha256=%.16s...)\n",
                out.output_sha256.c_str());
    }

    constexpr size_t kTokensPerCell = 320;
    const bool shapes[2] = {reverse, !reverse};  // false=two_batch, true=one_batch_per_layer
    for (bool one_batch : shapes) {
        SublayerTimingCell cell;
        cell.name = one_batch ? "one_batch_per_layer" : "two_batch";
        cell.batches_per_token = one_batch ? 41u : 80u;
        cell.dispatches_per_token = 960u;

        // Warmup >= 50 ms and >= 4 tokens.
        const auto tw0 = Clock::now();
        while (cell.warmup_tokens < 4 || us_since(tw0) < 60000.0) {
            double w = 0, g = 0, s = 0, e = 0, ww = 0;
            const bool ok = one_batch
                                ? fix.run_one_batch_token(disp, policy, fix.output_buf, false, w, g, s, e, ww, err_out)
                                : fix.run_two_batch_token(disp, policy, fix.output_buf, w, g, s, e, ww, err_out);
            if (!ok) return false;
            ++cell.warmup_tokens;
        }
        cell.warmup_wall_ms = us_since(tw0) * 1e-3;

        std::vector<double> tok_wall, tok_gpu, lay_wall, lay_gpu, tok_sel, tok_enc, tok_ww;
        tok_wall.reserve(kTokensPerCell);
        tok_gpu.reserve(kTokensPerCell);
        lay_wall.reserve(kTokensPerCell);
        lay_gpu.reserve(kTokensPerCell);
        tok_sel.reserve(kTokensPerCell);
        tok_enc.reserve(kTokensPerCell);
        tok_ww.reserve(kTokensPerCell);

        for (size_t i = 0; i < kTokensPerCell; ++i) {
            double w = 0, g = 0, s = 0, e = 0, ww = 0;
            const bool ok = one_batch
                                ? fix.run_one_batch_token(disp, policy, fix.output_buf, false, w, g, s, e, ww, err_out)
                                : fix.run_two_batch_token(disp, policy, fix.output_buf, w, g, s, e, ww, err_out);
            if (!ok) return false;
            tok_wall.push_back(w);
            tok_gpu.push_back(g);
            lay_wall.push_back(w / static_cast<double>(kNumMainLayers));
            lay_gpu.push_back(g / static_cast<double>(kNumMainLayers));
            tok_sel.push_back(s);
            tok_enc.push_back(e);
            tok_ww.push_back(ww);
        }
        cell.measured_tokens = kTokensPerCell;
        cell.token_wall_us = compute_stats(tok_wall);
        cell.token_gpu_us = compute_stats(tok_gpu);
        cell.layer_wall_us = compute_stats(lay_wall);
        cell.layer_gpu_us = compute_stats(lay_gpu);
        cell.token_select_us = compute_stats(tok_sel);
        cell.token_encode_us = compute_stats(tok_enc);
        cell.token_wait_wall_us = compute_stats(tok_ww);
        fprintf(stderr,
                "  %-20s: token wall p50/p95 = %.1f / %.1f us (layer %.1f / %.1f us) | "
                "token gpu p50/p95 = %.1f / %.1f us (layer %.1f / %.1f us)\n",
                cell.name.c_str(), cell.token_wall_us.p50, cell.token_wall_us.p95,
                cell.layer_wall_us.p50, cell.layer_wall_us.p95, cell.token_gpu_us.p50, cell.token_gpu_us.p95,
                cell.layer_gpu_us.p50, cell.layer_gpu_us.p95);
        out.cells.push_back(std::move(cell));
    }

    out.passed = true;
    return true;
}

// -----------------------------------------------------------------------------
// Measurement 4: Order check (independent vs chained over 40 layers)
// -----------------------------------------------------------------------------

struct M4Result {
    bool passed = false;
    std::string order;
    double gpu_p50_ratio_chained_over_independent = 0.0;
    double gpu_p95_ratio_chained_over_independent = 0.0;
    std::vector<SublayerTimingCell> cells;

    std::string json() const {
        std::ostringstream os;
        os << "{\"passed\":" << (passed ? "true" : "false")
           << ",\"order\":" << json_escape(order)
           << ",\"gpu_p50_ratio_chained_over_independent\":" << json_num(gpu_p50_ratio_chained_over_independent, 5)
           << ",\"gpu_p95_ratio_chained_over_independent\":" << json_num(gpu_p95_ratio_chained_over_independent, 5)
           << ",\"cells\":[";
        for (size_t i = 0; i < cells.size(); ++i) os << (i ? "," : "") << cells[i].json();
        os << "]}";
        return os.str();
    }
};

inline bool run_measurement_4(const stbl::metal::compute::Dispatcher &disp,
                              const AllLayerFixture &fix,
                              bool reverse,
                              M4Result &out,
                              std::string &err_out) {
    using namespace stbl::models::qwen4_moe::metal;
    out = M4Result{};
    out.order = reverse ? "reverse" : "forward";
    const F11Policy policy = F11Policy::selected(disp);
    fprintf(stderr, "=== Measurement 4: Order check (%s) ===\n", out.order.c_str());

    constexpr size_t kTokensPerCell = 320;
    const bool modes[2] = {reverse, !reverse};  // false=independent, true=chained
    for (bool chained : modes) {
        SublayerTimingCell cell;
        cell.name = chained ? "chained" : "independent";
        cell.batches_per_token = 41u;
        cell.dispatches_per_token = 960u;

        const auto tw0 = Clock::now();
        while (cell.warmup_tokens < 4 || us_since(tw0) < 60000.0) {
            double w = 0, g = 0, s = 0, e = 0, ww = 0;
            if (!fix.run_one_batch_token(disp, policy, fix.output_buf, chained, w, g, s, e, ww, err_out)) return false;
            ++cell.warmup_tokens;
        }
        cell.warmup_wall_ms = us_since(tw0) * 1e-3;

        std::vector<double> tok_wall, tok_gpu, lay_wall, lay_gpu, tok_sel, tok_enc, tok_ww;
        tok_wall.reserve(kTokensPerCell);
        tok_gpu.reserve(kTokensPerCell);
        lay_wall.reserve(kTokensPerCell);
        lay_gpu.reserve(kTokensPerCell);
        tok_sel.reserve(kTokensPerCell);
        tok_enc.reserve(kTokensPerCell);
        tok_ww.reserve(kTokensPerCell);

        for (size_t i = 0; i < kTokensPerCell; ++i) {
            double w = 0, g = 0, s = 0, e = 0, ww = 0;
            if (!fix.run_one_batch_token(disp, policy, fix.output_buf, chained, w, g, s, e, ww, err_out)) return false;
            tok_wall.push_back(w);
            tok_gpu.push_back(g);
            lay_wall.push_back(w / static_cast<double>(kNumMainLayers));
            lay_gpu.push_back(g / static_cast<double>(kNumMainLayers));
            tok_sel.push_back(s);
            tok_enc.push_back(e);
            tok_ww.push_back(ww);
        }
        cell.measured_tokens = kTokensPerCell;
        cell.token_wall_us = compute_stats(tok_wall);
        cell.token_gpu_us = compute_stats(tok_gpu);
        cell.layer_wall_us = compute_stats(lay_wall);
        cell.layer_gpu_us = compute_stats(lay_gpu);
        cell.token_select_us = compute_stats(tok_sel);
        cell.token_encode_us = compute_stats(tok_enc);
        cell.token_wait_wall_us = compute_stats(tok_ww);
        fprintf(stderr, "  %-12s: gpu p50/p95 = %.1f / %.1f us | wall p50/p95 = %.1f / %.1f us\n",
                cell.name.c_str(), cell.token_gpu_us.p50, cell.token_gpu_us.p95,
                cell.token_wall_us.p50, cell.token_wall_us.p95);
        out.cells.push_back(std::move(cell));
    }

    const SublayerTimingCell *ind = nullptr;
    const SublayerTimingCell *chn = nullptr;
    for (const auto &c : out.cells) {
        if (c.name == "independent") ind = &c;
        else chn = &c;
    }
    if (ind && chn && ind->token_gpu_us.p50 > 0.0) {
        out.gpu_p50_ratio_chained_over_independent = chn->token_gpu_us.p50 / ind->token_gpu_us.p50;
        out.gpu_p95_ratio_chained_over_independent = chn->token_gpu_us.p95 / ind->token_gpu_us.p95;
    }
    out.passed = true;
    return true;
}

// -----------------------------------------------------------------------------
// Measurement 3: Host round trip for one router GEMV outside Dispatcher
// -----------------------------------------------------------------------------

struct M3Result {
    bool passed = false;
    std::string order;
    bool shared_event_sync_available = false;
    std::string kernel_desc;
    struct Cell {
        std::string mechanism;
        std::string condition;  // "idle" or "queued"
        bool available = true;
        size_t warmup_runs = 0;
        double warmup_wall_ms = 0.0;
        size_t sample_count = 0;
        Stats round_trip_us;
        uint64_t poll_mismatch_count = 0;
    };
    std::vector<Cell> cells;

    std::string json() const {
        std::ostringstream os;
        os << "{\"passed\":" << (passed ? "true" : "false")
           << ",\"order\":" << json_escape(order)
           << ",\"kernel\":" << json_escape(kernel_desc)
           << ",\"shared_event_sync_available\":" << (shared_event_sync_available ? "true" : "false")
           << ",\"cells\":[";
        for (size_t i = 0; i < cells.size(); ++i) {
            const auto &c = cells[i];
            os << (i ? "," : "") << "{\"mechanism\":" << json_escape(c.mechanism)
               << ",\"condition\":" << json_escape(c.condition)
               << ",\"available\":" << (c.available ? "true" : "false")
               << ",\"warmup_runs\":" << c.warmup_runs
               << ",\"warmup_wall_ms\":" << json_num(c.warmup_wall_ms, 2)
               << ",\"sample_count\":" << c.sample_count
               << ",\"round_trip_us\":" << stats_json(c.round_trip_us, 2)
               << ",\"poll_mismatch_count\":" << c.poll_mismatch_count << "}";
        }
        os << "]}";
        return os.str();
    }
};

namespace detail_m3 {
struct GemvBf16ViewParams {
    uint64_t w_offset_bytes;
    uint64_t x_offset_bytes;
    uint64_t y_bf16_offset_bytes;
    uint64_t y_f32_offset_bytes;
    uint32_t rows;
    uint32_t k;
    uint32_t output_flags;
    uint32_t reserved;
};
struct SwiGluViewParams {
    uint64_t gu_offset_bytes;
    uint64_t mid_bf16_offset_bytes;
    uint64_t mid_f32_offset_bytes;
    uint64_t silu_f32_offset_bytes;
    uint64_t gu_stride_elems;
    uint64_t mid_stride_elems;
    uint32_t inter;
    uint32_t output_flags;
    uint32_t count;
    uint32_t reserved;
};
}  // namespace detail_m3

inline bool run_measurement_3(const std::string &kernels_path,
                              const stbl::metal::weights::WeightStore &store,
                              bool reverse,
                              M3Result &out,
                              std::string &err_out) {
    using namespace stbl::models::qwen4_moe::metal;
    out = M3Result{};
    out.order = reverse ? "reverse" : "forward";
    out.kernel_desc = "kernels.metal gemv_bf16_k_view (256 x 2048 BF16) + swiglu_bf16_view";
    fprintf(stderr, "=== Measurement 3: Host round trip for one router GEMV (%s) ===\n", out.order.c_str());

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            err_out = "M3 MTLCreateSystemDefaultDevice failed";
            return false;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            err_out = "M3 newCommandQueue failed";
            return false;
        }

        std::ifstream ifs(kernels_path, std::ios::binary);
        if (!ifs) {
            err_out = "M3 cannot open kernels.metal";
            return false;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        std::string src = ss.str();

        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_2;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }

        NSError *ns_err = nil;
        NSString *ns_src = [[NSString alloc] initWithBytes:src.data() length:src.size() encoding:NSUTF8StringEncoding];
        id<MTLLibrary> lib = [device newLibraryWithSource:ns_src options:opts error:&ns_err];
        if (!lib) {
            err_out = std::string("M3 Metal compile failed: ") +
                      (ns_err ? ns_err.localizedDescription.UTF8String : "unknown");
            return false;
        }

        id<MTLFunction> fn_gemv = [lib newFunctionWithName:@"gemv_bf16_k_view"];
        id<MTLFunction> fn_swiglu = [lib newFunctionWithName:@"swiglu_bf16_view"];
        if (!fn_gemv || !fn_swiglu) {
            err_out = "M3 missing Metal functions";
            return false;
        }
        id<MTLComputePipelineState> pso_gemv = [device newComputePipelineStateWithFunction:fn_gemv error:&ns_err];
        id<MTLComputePipelineState> pso_swiglu = [device newComputePipelineStateWithFunction:fn_swiglu error:&ns_err];
        if (!pso_gemv || !pso_swiglu) {
            err_out = "M3 failed creating PSO";
            return false;
        }

        // Load real layer 0 router and shared expert weights.
        LayerResidents res;
        stbl::metal::compute::ComputeError cerr;
        if (!load_layer_residents(store, 0, kQwen4MoeSublayerShape, res, cerr)) {
            err_out = "M3 load_layer_residents failed: " + cerr.format();
            return false;
        }
        const uint64_t router_bytes = res.router.size() * 2ull;
        const uint64_t sh_gu_bytes = res.shared_gate_up.size() * 2ull;
        const uint64_t sh_dn_bytes = res.shared_down.size() * 2ull;
        const uint64_t sh_gr_bytes = res.gate_row.size() * 2ull;

        id<MTLBuffer> w_router = [device newBufferWithBytes:res.router.data() length:router_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> w_sh_gu = [device newBufferWithBytes:res.shared_gate_up.data() length:sh_gu_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> w_sh_dn = [device newBufferWithBytes:res.shared_down.data() length:sh_dn_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> w_sh_gr = [device newBufferWithBytes:res.gate_row.data() length:sh_gr_bytes options:MTLResourceStorageModeShared];

        std::vector<uint16_t> x_words(2048);
        SplitMix64 rng(0x33333333ULL);
        for (size_t i = 0; i < 2048; ++i) {
            x_words[i] = f32_to_bf16_rne(static_cast<float>(rng.uniform01() * 0.25 - 0.125));
        }
        id<MTLBuffer> x_buf = [device newBufferWithBytes:x_words.data() length:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> logits_buf = [device newBufferWithLength:512 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dummy_buf = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sh_gu_out = [device newBufferWithLength:2048 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sh_mid_out = [device newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sh_dn_out = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sh_gr_out = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        memset(dummy_buf.contents, 0, 64);

        id<MTLSharedEvent> shared_ev = [device newSharedEvent];
        dispatch_queue_t listener_q = dispatch_queue_create("stbl.m3.listener", DISPATCH_QUEUE_SERIAL);
        MTLSharedEventListener *listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:listener_q];
        const bool sync_ev_avail = [shared_ev respondsToSelector:@selector(waitUntilSignaledValue:timeoutMS:)];
        out.shared_event_sync_available = sync_ev_avail;

        uint64_t ev_seq = 1;
        // 0x7f81 is a signaling NaN that kernels.metal f32_to_bf16_rne can never write.
        constexpr uint16_t kPollSentinel = 0x7f81u;

        auto encode_router_cb = [&]() -> id<MTLCommandBuffer> {
            detail_m3::GemvBf16ViewParams p{0, 0, 0, 0, 256u, 2048u, 1u, 0u};
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_gemv];
            [enc setBuffer:w_router offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:0 atIndex:1];
            [enc setBuffer:logits_buf offset:0 atIndex:2];
            [enc setBuffer:dummy_buf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(256u / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            return cb;
        };

        auto encode_shared_chain_cb = [&]() -> id<MTLCommandBuffer> {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            detail_m3::GemvBf16ViewParams p_gu{0, 0, 0, 0, 1024u, 2048u, 1u, 0u};
            [enc setComputePipelineState:pso_gemv];
            [enc setBuffer:w_sh_gu offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:0 atIndex:1];
            [enc setBuffer:sh_gu_out offset:0 atIndex:2];
            [enc setBuffer:dummy_buf offset:0 atIndex:3];
            [enc setBytes:&p_gu length:sizeof(p_gu) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1024u / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            detail_m3::SwiGluViewParams p_sw{0, 0, 0, 0, 1024u, 512u, 512u, 1u, 1u, 0u};
            [enc setComputePipelineState:pso_swiglu];
            [enc setBuffer:sh_gu_out offset:0 atIndex:0];
            [enc setBuffer:sh_mid_out offset:0 atIndex:1];
            [enc setBuffer:dummy_buf offset:0 atIndex:2];
            [enc setBuffer:dummy_buf offset:0 atIndex:3];
            [enc setBytes:&p_sw length:sizeof(p_sw) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(512u / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            detail_m3::GemvBf16ViewParams p_dn{0, 0, 0, 0, 2048u, 512u, 1u, 0u};
            [enc setComputePipelineState:pso_gemv];
            [enc setBuffer:w_sh_dn offset:0 atIndex:0];
            [enc setBuffer:sh_mid_out offset:0 atIndex:1];
            [enc setBuffer:sh_dn_out offset:0 atIndex:2];
            [enc setBuffer:dummy_buf offset:0 atIndex:3];
            [enc setBytes:&p_dn length:sizeof(p_dn) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(2048u / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            detail_m3::GemvBf16ViewParams p_gr{0, 0, 0, 0, 4u, 2048u, 1u, 0u};
            [enc setComputePipelineState:pso_gemv];
            [enc setBuffer:w_sh_gr offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:0 atIndex:1];
            [enc setBuffer:sh_gr_out offset:0 atIndex:2];
            [enc setBuffer:dummy_buf offset:0 atIndex:3];
            [enc setBytes:&p_gr length:sizeof(p_gr) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc endEncoding];
            return cb;
        };

        enum class Mech { kWait = 0, kSemaphore = 1, kEventListener = 2, kEventSync = 3, kSpinPoll = 4 };
        struct CellSpec {
            Mech mech;
            const char *mech_name;
            bool queued;
        };
        const std::vector<CellSpec> specs = {
            {Mech::kWait, "wait_until_completed", false},
            {Mech::kSemaphore, "completion_handler_semaphore", false},
            {Mech::kEventListener, "shared_event_listener", false},
            {Mech::kEventSync, "shared_event_sync", false},
            {Mech::kSpinPoll, "cpu_spin_poll", false},
            {Mech::kWait, "wait_until_completed", true},
            {Mech::kSemaphore, "completion_handler_semaphore", true},
            {Mech::kEventListener, "shared_event_listener", true},
            {Mech::kEventSync, "shared_event_sync", true},
            {Mech::kSpinPoll, "cpu_spin_poll", true},
        };

        constexpr size_t kMeasuredRuns = 1024;
        uint16_t poll_snap[256] = {};
        uint16_t *logits_ptr = static_cast<uint16_t *>(logits_buf.contents);

        for (size_t si = 0; si < specs.size(); ++si) {
            const CellSpec &sp = specs[reverse ? (specs.size() - 1u - si) : si];
            M3Result::Cell cell;
            cell.mechanism = sp.mech_name;
            cell.condition = sp.queued ? "queued" : "idle";
            if (sp.mech == Mech::kEventSync && !sync_ev_avail) {
                cell.available = false;
                out.cells.push_back(std::move(cell));
                continue;
            }

            auto run_one = [&](double &out_us, bool count_mismatch) {
                @autoreleasepool {
                    if (sp.mech == Mech::kSpinPoll) {
                        for (int w = 0; w < 256; ++w) logits_ptr[w] = kPollSentinel;
                        std::atomic_thread_fence(std::memory_order_release);
                    }
                    id<MTLCommandBuffer> cb = encode_router_cb();
                    id<MTLCommandBuffer> cb_chain = sp.queued ? encode_shared_chain_cb() : nil;

                    dispatch_semaphore_t sem = nil;
                    uint64_t val = 0;
                    if (sp.mech == Mech::kSemaphore) {
                        sem = dispatch_semaphore_create(0);
                        [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
                            dispatch_semaphore_signal(sem);
                        }];
                    } else if (sp.mech == Mech::kEventListener) {
                        sem = dispatch_semaphore_create(0);
                        val = ev_seq++;
                        [cb encodeSignalEvent:shared_ev value:val];
                        [shared_ev notifyListener:listener atValue:val block:^(id<MTLSharedEvent>, uint64_t) {
                            dispatch_semaphore_signal(sem);
                        }];
                    } else if (sp.mech == Mech::kEventSync) {
                        val = ev_seq++;
                        [cb encodeSignalEvent:shared_ev value:val];
                    }

                    const auto t0 = Clock::now();
                    [cb commit];
                    if (cb_chain) [cb_chain commit];

                    switch (sp.mech) {
                        case Mech::kWait:
                            [cb waitUntilCompleted];
                            break;
                        case Mech::kSemaphore:
                        case Mech::kEventListener:
                            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                            break;
                        case Mech::kEventSync:
                            [shared_ev waitUntilSignaledValue:val timeoutMS:5000];
                            break;
                        case Mech::kSpinPoll: {
                            for (;;) {
                                bool all_changed = true;
                                for (int w = 0; w < 256; ++w) {
                                    const uint16_t v = __atomic_load_n(&logits_ptr[w], __ATOMIC_ACQUIRE);
                                    if (v == kPollSentinel) {
                                        all_changed = false;
                                        break;
                                    }
                                }
                                if (all_changed) break;
                            }
                            break;
                        }
                    }
                    // Ensure host reads the logits words after synchronization.
                    volatile uint16_t sink = __atomic_load_n(&logits_ptr[0], __ATOMIC_ACQUIRE);
                    (void)sink;
                    out_us = us_since(t0);

                    if (sp.mech == Mech::kSpinPoll) {
                        memcpy(poll_snap, logits_ptr, 512);
                        [cb waitUntilCompleted];
                        if (count_mismatch && memcmp(poll_snap, logits_ptr, 512) != 0) {
                            ++cell.poll_mismatch_count;
                        }
                    } else if (sp.mech != Mech::kWait) {
                        // Drain router CB cleanly before next run.
                        [cb waitUntilCompleted];
                    }
                    if (cb_chain) [cb_chain waitUntilCompleted];
                }
            };

            // Warmup >= 50 ms.
            const auto tw0 = Clock::now();
            while (cell.warmup_runs < 16 || us_since(tw0) < 55000.0) {
                double dummy_us = 0.0;
                run_one(dummy_us, false);
                ++cell.warmup_runs;
            }
            cell.warmup_wall_ms = us_since(tw0) * 1e-3;

            std::vector<double> us;
            us.reserve(kMeasuredRuns);
            for (size_t i = 0; i < kMeasuredRuns; ++i) {
                double dt = 0.0;
                run_one(dt, true);
                us.push_back(dt);
            }
            cell.sample_count = us.size();
            cell.round_trip_us = compute_stats(us);
            fprintf(stderr, "  %-28s [%-6s]: p50 %6.2f | p95 %6.2f | p99 %6.2f us%s\n",
                    cell.mechanism.c_str(), cell.condition.c_str(),
                    cell.round_trip_us.p50, cell.round_trip_us.p95, cell.round_trip_us.p99,
                    sp.mech == Mech::kSpinPoll
                        ? (" (mismatches=" + std::to_string(cell.poll_mismatch_count) + ")").c_str()
                        : "");
            out.cells.push_back(std::move(cell));
        }
    }

    out.passed = true;
    return true;
}

}  // namespace stbl::metal::phase3
