#include "models/qwen4_moe/metal/decoder.h"

#include "models/qwen4_moe/metal/forward_profile.h"
#include "models/qwen4_moe/metal/gdn_columns.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "models/qwen4_moe/metal/ple_columns.h"
#include "models/qwen4_moe/metal/qsa_columns.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

bool Qwen4Decoder::rollback(uint32_t keep, std::string &error) {
    if (failed_ || !reversible_ || keep > pending_) {
        error = "cannot drop positions outside the last forward";
        return false;
    }
    if (config_.kv_trace) config_.kv_trace->event("rollback", position_ - pending_ + keep, pending_ - keep);
    position_ -= pending_ - keep;
    history_.resize(position_);
    pending_ = keep;
    return true;
}

// The ring windows live in idle shared memory. The much larger recurrent
// matrices stay on the device and are updated from the retained deltas.
bool Qwen4Decoder::prepare_fold(std::string &error) {
    if (failed_) {
        error = "the decoder failed on an earlier token and takes no more";
        return false;
    }
    // A failed draft may leave nothing pending, so no later flush would report it.
    if (mtp_ && mtp_->failed()) {
        error = "MTP failed on an earlier draft and the decoder takes no more";
        return false;
    }
    reversible_ = false;
    if (!pending_) return true;
    const auto &s = shape();
    if (mtp_) {
        const auto *base = static_cast<const uint8_t *>(work_.contents());
        try {
            mtp_->flush(history_, reinterpret_cast<const uint16_t *>(base + layout_.final_h), pending_);
        } catch (const std::exception &e) {
            return fail(layers_, "draft flush", e.what(), error);
        }
    }
    const uint64_t start = position_ - pending_;
    try {
        if (!kv_.empty()) {
            for (uint32_t i = 0; i < layers_; ++i) commit_kv(i, start, pending_);
        }
        if (config_.kv_trace) config_.kv_trace->event("commit", position_, pending_);
    } catch (const std::exception &e) {
        return fail(layers_, "KV commit", e.what(), error);
    }
    if (!columns_) return true;
    for (uint32_t i = 0; i < layers_; ++i) {
        if (!s.qsa[i]) continue;
        fold_qsa_columns(s, qsa_view(i, start), pending_);
    }
    PleView p;
    p.position = start;
    p.ring = {&state_, layout_.ple_ring};
    p.scratch = at(layout_.layers[s.ple_layer].ple);
    fold_ple_columns(s, p, pending_);
    return true;
}

bool Qwen4Decoder::encode_fold(uint32_t keep, CommandBatch &batch, ComputeError &err) const {
    if (!keep) return true;
    ForwardProfile::Scope timer(batch, forward_profile_ ? &forward_profile_->fold : nullptr);
    for (uint32_t i = 0; i < layers_; ++i) {
        if (shape().qsa[i]) continue;
        GdnView v;
        v.position = position_ - keep;
        v.state = {&state_, layout_.state[i]};
        v.scratch = at(layout_.layers[i].body);
        if (!encode_gdn_fold(disp_, batch, shape(), v, keep, err)) return false;
    }
    return true;
}

bool Qwen4Decoder::commit(std::string &error) {
    if (!prepare_fold(error)) return false;
    if (columns_ && pending_ && layout_.gdn.total_bytes) {
        DecodeTokenReport report;
        token_start_ = std::chrono::steady_clock::now();
        const Encode fold = [&](CommandBatch &b, ComputeError &err) { return encode_fold(pending_, b, err); };
        if (!submit(0, 0, false, fold, report, error)) return false;
    }
    pending_ = 0;
    return true;
}

bool Qwen4Decoder::encode_shared_columns(uint32_t layer, bool ahead, CommandBatch &batch, ComputeError &err) const {
    const auto &s = shape();
    const auto &sh = shareds_[layer];
    const auto &a = layout_.layers[layer];
    const auto &m = layout_.moe;
    const auto field = [&](uint64_t offset) { return at(a.shared + columns_ * offset); };
    const auto project = [&](const ReadyProjection &w, uint32_t rows, uint32_t k, DeviceSpan x, DeviceSpan out) {
        return encode_projection_columns(disp_, batch, {rows, k, {w.weights, w.weights_slice.offset_bytes}, x, out, {}},
                                   columns_, err);
    };
    const auto x = tile_ ? tile_->x : at(a.mlp.x);
    const auto gu = field(m.shared_gate_up_bf16), mid = field(m.shared_mid_bf16);
    if (!project(routers_[layer].weights, s.experts, s.hidden, x, tile_ ? tile_->logits : field(m.logits_bf16)) ||
        !project(sh.gate_up, 2 * s.shared_inter, s.hidden, x, gu) ||
        !project(sh.gate_row, kSharedGateRows, s.hidden, x, tile_ ? tile_->gate : field(m.shared_gate_bf16))) return false;
    SwiGluView sw;
    sw.inter = static_cast<int32_t>(s.shared_inter);
    sw.count = columns_;
    sw.gate_up_bf16 = work_.slice(gu.offset_bytes, uint64_t{columns_} * s.shared_inter * 4);
    sw.mid_bf16 = work_.slice(mid.offset_bytes, uint64_t{columns_} * s.shared_inter * 2);
    return disp_.encode_swiglu(batch, sw, {&work_, &work_, nullptr, nullptr}, err) &&
           project(sh.down, s.hidden, s.shared_inter, mid, tile_ ? tile_->shared : field(m.shared_down_bf16)) &&
           (!ahead || project(routers_[layer + 1].weights, s.experts, s.hidden, x, at(a.ahead)));
}

bool Qwen4Decoder::encode_union(uint32_t layer, CommandBatch &batch, ComputeError &err, bool early) {
    const auto &a = layout_.layers[layer];
    const auto &m = layout_.moe;
    const uint64_t vec = uint64_t{shape().hidden} * 2;
    std::vector<MoeSublayerPlan> plans(columns_);
    for (uint32_t j = 0; j < columns_; ++j) {
        if (early && !early_ranks_[j]) continue;
        MoeSublayerRequest req;
        req.shape = moe_shape();
        req.parts = early ? kMoePartRouted : kMoePartRouted | kMoePartCombine;
        if (!set_routes(req, routes(layer, j), err)) return false;
        req.slots = slots_.data();
        req.slot_count = slots_.size();
        req.ranks = early ? early_ranks_[j] : ~early_ranks_[j];
        req.sum = !early;
        req.gate_up_variant = config_.gate_up_variant;
        req.down_variant = config_.down_variant;
        req.shared = &shareds_[layer];
        req.router = &routers_[layer];
        req.input = req.scratch = req.output = &work_;
        req.input_slice = work_.slice(a.mlp.x + j * vec, vec);
        req.scratch_slice = work_.slice(a.moe + j * m.total_bytes, m.total_bytes);
        req.output_slice = work_.slice(a.moe_out + j * vec, vec);
        req.trace_flags = config_.moe_trace;
        if (!plan_moe_sublayer(req, plans[j], err)) return false;
        auto &cv = plans[j].combine;
        cv.gate_bf16 = work_.slice(a.shared + columns_ * m.shared_gate_bf16 + j * kSharedGateRows * 2, 2);
        cv.shared_bf16 = work_.slice(a.shared + columns_ * m.shared_down_bf16 + j * vec, vec);
    }
    // Dispatch by expert, but preserve the rank's destination slice in every
    // column. The final reduction must see the router's order, including ties.
    const auto *fp = config_.moe_trace & kMoeTraceF32 ? &work_ : nullptr;
    const auto wave = [&](bool down) {
        for (const auto &group : union_) {
            // An expert is in the early batch for all of its columns or for none.
            if (!plans[group.pairs.front().column].routed.projects(group.pairs.front().rank)) continue;
            if (f11_columns_ && group.pairs.size() > 1) {
                const auto first = group.pairs.front();
                const auto &slot = slots_[plans[first.column].routed.slot_index[first.rank]];
                const auto &w = down ? slot.down : slot.gate_up;
                if (w.layout == WeightLayout::kF11K) {
                    // A group has at most one rank per column. Use the plans from this
                    // encode attempt so a binding retry never reuses a stale descriptor.
                    const ProjectionView *views[kForwardWidth];
                    uint32_t n = 0;
                    for (const auto &pair : group.pairs) {
                        const auto &p = plans[pair.column].routed;
                        views[n++] = down ? &p.down[pair.rank] : &p.gate_up[pair.rank];
                    }
                    if (!disp_.encode_gemv_f11_columns(batch, views, n, {w.weights, w.exceptions, &work_, &work_, fp}, err))
                        return false;
                    continue;
                }
            }
            for (const auto &pair : group.pairs) {
                const auto &p = plans[pair.column].routed;
                const auto &slot = slots_[p.slot_index[pair.rank]];
                const auto &w = down ? slot.down : slot.gate_up;
                const auto &view = down ? p.down[pair.rank] : p.gate_up[pair.rank];
                const auto variant = down ? config_.down_variant : config_.gate_up_variant;
                if (!disp_.encode_gemv(batch, view, {w.weights, w.exceptions, &work_, &work_, fp}, variant, err)) return false;
            }
        }
        return true;
    };
    if (!wave(false)) return false;
    for (const auto &p : plans)
        if (!encode_routed_swiglu(disp_, batch, p.routed, &work_, fp, err)) return false;
    if (!wave(true)) return false;
    if (early) return true;
    for (const auto &p : plans) {
        const auto *terms = config_.moe_trace & kMoeTraceTerms ? &work_ : nullptr;
        if (!disp_.encode_weighted_sum(batch, p.routed.sum, {&work_, &work_, fp, terms}, err)) return false;
        CombineBuffers c;
        c.gate_bf16 = c.shared_bf16 = c.routed_bf16 = c.out_bf16 = &work_;
        c.gated_bf16 = config_.moe_trace & kMoeTraceGated ? &work_ : nullptr;
        c.sig_f32 = fp;
        if (!disp_.encode_combine(batch, p.combine, c, err)) return false;
    }
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
