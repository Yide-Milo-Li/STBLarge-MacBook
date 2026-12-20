#include "models/qwen4_moe/metal/mtp.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"
#include "models/qwen4_moe/metal/speculative.h"

namespace stbl::models::qwen4_moe::metal {
using namespace stbl::metal::compute;

bool MtpDraft::open(Qwen4Decoder &target, const std::string &checkpoint, std::string &error) {
    const auto &s = target.shape();
    if (layer || !source.paths.empty() || s.hidden != 2048 || s.streams != 4 || s.inter != 512 ||
        s.experts != 256 || s.top_k != 8 || s.shared_inter != 512 || s.vocab != 248320) {
        error = "MTP requires a fresh drafter and the production Qwen4 shape";
        return false;
    }
    if (!source.open(checkpoint, error)) return false;
    const auto &disp = target.disp_;
    ComputeError err;
    std::unique_ptr<Qwen4Decoder> m(new Qwen4Decoder(disp, target.stream_));
    m->layers_ = 1;
    m->weights_.shape = s;
    m->weights_.shape.qsa = {true};
    m->weights_.shape.ple_layer = 1;  // No n-gram update in the MTP layer.
    m->config_.context = target.config().context;
    m->head_ = target.head_;
    m->layer_weights_.resize(1);
    m->routes_.resize(1);
    m->qsa_entries_.resize(1);
    m->shareds_.resize(1);
    m->routers_.resize(1);
    const auto &moe = m->moe_shape();
    if (!moe_sublayer_layout(moe, 0, m->layout_.moe, err)) {
        error = err.format();
        return false;
    }
    if (!m->lay_out(error)) return false;
    const uint64_t d = s.hidden, all = d * s.streams, v = d * 2, inter = s.inter;
    try {
        // StTensor stores the contiguous dimension first. Keep the checkpoint
        // mapped for embedding rows, but copy the MTP weights into shared buffers.
        const auto read = [&](const std::string &name, const std::vector<uint64_t> &dims) {
            const auto *t = source.tensor(name);
            uint64_t bytes = 2;
            for (auto n : dims) bytes *= n;
            if (!t || t->dims != dims || t->type != DT_BF16 || t->nbytes != bytes || t->offset % 2)
                throw std::runtime_error("missing or invalid BF16 tensor " + name);
            return reinterpret_cast<const uint16_t *>(source.data(*t));
        };
        const auto allocate = [&](DeviceBuffer &dst, uint64_t bytes) {
            if (!disp.alloc_shared(bytes, dst, err)) throw std::runtime_error(err.format());
        };
        const auto stage = [&](const std::string &name, std::vector<uint64_t> dims) {
            const auto *words = read(name, dims);
            auto &buf = m->weights_.resident[name];
            allocate(buf, source.tensor(name)->nbytes);
            std::memcpy(buf.contents(), words, buf.bytes());
            return DeviceSpan{&buf, 0};
        };
        const std::string base = "mtp.layers.0.", a = base + "self_attn.", mlp = base + "mlp.";
        embedding = read("model.language_model.embed_tokens.weight", {d, s.vocab});
        norm_e = read("mtp.pre_fc_norm_embedding.weight", {d});
        norm_h = read("mtp.pre_fc_norm_hidden.weight", {all});
        fc_e = stage("mtp.fc_embedding.weight", {d, d});
        fc_h = stage("mtp.fc_hidden.weight", {d, d});
        const auto site = [&](const std::string &name, bool inject) {
            Qwen4Decoder::SiteWeights w;
            w.norm = stage(name + "hc_norm.weight", {all});
            w.mix.down = stage(name + "input_mix_weight_down.weight", {all, s.lowrank});
            w.mix.up = stage(name + "input_mix_weight_up.weight", {s.lowrank, all});
            if (inject) w.mix.inject = stage(name + "block_inject_weight.weight", {all, s.streams});
            return w;
        };
        auto &w = m->layer_weights_[0];
        w.attn = site(base + "attn_hyper_connection.", true);
        w.mlp = site(base + "mlp_hyper_connection.", true);
        m->mixer_ = site("mtp.hyper_connection_mixer.", false);
        const uint64_t hd = s.head_dim, id = s.index_dim;
        w.qsa.q = stage(a + "q_proj.weight", {d, 2 * s.heads * hd});
        w.qsa.k = stage(a + "k_proj.weight", {d, s.kv_heads * hd});
        w.qsa.v = stage(a + "v_proj.weight", {d, s.kv_heads * hd});
        w.qsa.o = stage(a + "o_proj.weight", {s.heads * hd, d});
        w.qsa.q_norm = stage(a + "q_norm.weight", {hd});
        w.qsa.k_norm = stage(a + "k_norm.weight", {hd});
        w.qsa.index_qk = stage(a + "indexer.index_qk_proj.weight", {d, (s.index_heads + 1) * id});
        w.qsa.index_q_norm = stage(a + "indexer.q_layernorm.weight", {id});
        w.qsa.index_k_norm = stage(a + "indexer.k_layernorm.weight", {id});

        LayerResidentSources src;
        src.router = read(mlp + "gate.weight", {d, s.experts});
        src.shared_gate = read(mlp + "shared_expert.gate_proj.weight", {d, inter});
        src.shared_up = read(mlp + "shared_expert.up_proj.weight", {d, inter});
        src.shared_down = read(mlp + "shared_expert.down_proj.weight", {inter, d});
        src.gate_row = read(mlp + "shared_expert_gate.weight", {d, 1});
        LayerResidents resident;
        LayerResidentOffsets offsets;
        if (!assemble_layer_residents(moe, src, 0, resident, err) || !layer_resident_offsets(moe, offsets, err))
            throw std::runtime_error(err.format());
        allocate(m->residents_, offsets.total_bytes);
        if (!copy_layer_residents(resident, moe, static_cast<uint8_t *>(m->residents_.contents()), offsets.total_bytes, err) ||
            !describe_layer_residents(m->residents_, 0, moe, m->routers_[0], m->shareds_[0], err))
            throw std::runtime_error(err.format());

        const auto gu = stage(mlp + "experts.gate_up_proj", {d, 2 * inter, s.experts});
        const auto down = stage(mlp + "experts.down_proj", {inter, d, s.experts});
        experts.resize(s.experts);
        for (uint32_t i = 0; i < s.experts; ++i) {
            auto &slot = experts[i];
            slot.physical_slot = slot.expert_id = i;
            for (auto *view : {&slot.gate_up, &slot.down}) {
                view->weights = (view == &slot.gate_up ? gu : down).buffer;
                view->layout = WeightLayout::kBf16RowMajor;
                const auto stride = view->weights->bytes() / s.experts;
                view->weights_slice = view->weights->slice(stride * i, stride);
            }
        }
        allocate(m->work_, m->layout_.work_bytes);
        allocate(m->state_, m->layout_.state_bytes);
        allocate(m->logits_, s.vocab * 2);
        allocate(feedback, 2 * (s.streams + 1) * v);
    } catch (const std::runtime_error &e) {
        error = e.what();
        return false;
    }
    target_ = &target;
    layer = std::move(m);
    restart();
    return true;
}

void MtpDraft::restart() {
    if (layer) layer->restart();
}

bool MtpDraft::append(uint64_t p, const uint16_t *streams, int32_t token, int32_t *prediction, std::string &error) {
    if (!layer || layer->failed_ || !streams || p != layer->position() || p >= layer->config_.context ||
        uint32_t(token) >= layer->shape().vocab || qsa_selects(layer->shape(), p)) {
        error = "invalid MTP token, position or decoder";
        return false;
    }
    auto &m = *layer;
    const auto &s = m.shape();
    const uint64_t d = s.hidden, vec = d * 2, count = s.streams + 1;
    // The BF16 recipe uses a single RMS across the four target streams.
    // Draft rounding never determines which token is committed.
    const auto normalize = [&](const uint16_t *x, const uint16_t *w, size_t n, uint16_t *dst) {
        float sum = 0;
        for (size_t i = 0; i < n; ++i) {
            const float f = bf16_to_f32(x[i]);
            sum = std::fma(f, f, sum);
        }
        const float scale = 1.0f / std::sqrt(sum / n + s.eps);
        for (size_t i = 0; i < n; ++i)
            dst[i] = f32_to_bf16_rne(bf16_to_f32(x[i]) * scale * (1.0f + bf16_to_f32(w[i])));
    };
    auto *buf = static_cast<uint16_t *>(feedback.contents());
    normalize(embedding + d * token, norm_e, d, buf);
    normalize(streams, norm_h, d * s.streams, buf + d);
    DecodeTokenReport report;
    const auto &a = m.layout_.layers[0];
    const auto front = [&](CommandBatch &batch, ComputeError &err) {
        for (uint64_t i = 0; i < count; ++i) {
            if (!encode_projection(m.disp_, batch, d, d, i ? fc_h : fc_e, {&feedback, i * vec},
                                   {&feedback, (count + i) * vec}, err)) return false;
        }
        const KernelBuffer args[] = {kernel_arg({&feedback, (count + 1) * vec}, vec * s.streams, false),
                                     kernel_arg({&feedback, count * vec}, vec, false),
                                     kernel_arg(m.at(a.h), vec * s.streams, true)};
        return m.disp_.encode_kernel(batch, kSpecLibrary, "mtp_add", args, 3, nullptr, 0, {64, 128}, err) &&
               m.encode_entry(0, batch, err) && m.encode_attention(0, true, prediction != nullptr, batch, err) &&
               (!prediction || m.encode_exit(0, batch, err));
    };
    if (!m.submit(0, false, front, report, error)) return false;
    if (prediction) {
        ComputeError err;
        const auto *logits = static_cast<const uint16_t *>(m.work_.contents()) + (a.moe + m.layout_.moe.logits_bf16) / 2;
        if (!select_routes(logits, m.moe_shape().routed, m.routes_[0], nullptr, err))
            return m.fail(0, "MTP select", err.format(), error);
        m.slots_.clear();
        for (uint32_t i = 0; i < s.top_k; ++i) m.slots_.push_back(experts[m.routes_[0].expert_ids[i]]);
        const auto back = [&](CommandBatch &batch, ComputeError &why) {
            return m.encode_routed(0, batch, why) && m.encode_head(batch, why);
        };
        if (!m.submit(1, false, back, report, error)) return false;
        *prediction = reference::greedy_token(m.logits(), s.vocab);
        if (*prediction < 0) return m.fail(1, "MTP head", "non-finite logits", error);
    }
    ++m.position_;
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
