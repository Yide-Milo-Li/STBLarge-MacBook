#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "models/qwen4_moe/metal/prefill_trace.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "models/qwen4_moe/metal/gated_residual_columns.h"
#include "models/qwen4_moe/metal/qsa_columns.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;
namespace engine = stbl::metal::engine;
namespace cache = stbl::metal::cache;

namespace {

uint8_t *data(DeviceSpan span) {
    return static_cast<uint8_t *>(span.buffer->contents()) + span.offset_bytes;
}

// qw_hc_norm also runs a single group, for the embedding and for the
// checkpoint's default hidden norm over all four streams together.
bool feedback_norm(const Dispatcher &d, CommandBatch &batch, DeviceSpan x, DeviceSpan weight, DeviceSpan out,
                   DeviceSpan trace, uint32_t width, uint32_t groups, float eps, ComputeError &err) {
    const uint64_t bytes = uint64_t{width} * groups * 2;
    const KernelBuffer args[] = {
        kernel_arg(x, bytes, false), kernel_arg(weight, bytes, false),
        kernel_arg(out, bytes, true), kernel_arg(trace, groups * 8, true),
    };
    const struct {
        uint32_t hidden, order;
        float inv_count, eps;
    } params{width, static_cast<uint32_t>(HcSumOrder::kColumns), 1.0f / static_cast<float>(width), eps};
    return d.encode_kernel(batch, kQwen4Library, "qw_hc_norm", args, 4, &params, sizeof params, {groups, 256}, err);
}

// qsa_write_blocks always emits the anchor's last block, even for an empty
// mask. Keep all its decisions and append just the new speculative position.
void extend_selection(const QsaView &view, const QsaLayout &layout, uint32_t &entries) {
    auto *list = reinterpret_cast<uint32_t *>(data(view.scratch) + layout.blocks);
    const uint32_t pos = static_cast<uint32_t>(view.position), bit = pos % kQsaKeyBlock;
    if (!bit) {
        auto *entry = list + entries * kQsaBlockWords;
        entry[0] = pos / kQsaKeyBlock;
        std::fill_n(entry + 1, kQsaBlockWords - 1, 0u);
        ++entries;
    }
    list[(entries - 1) * kQsaBlockWords + 1 + bit / 32] |= 1u << (bit % 32);
}

}  // namespace

MtpDecoder::MtpDecoder(Qwen4Decoder &parent, const stbl::metal::weights::WeightStore &store,
                       const reference::MtpConfig &config)
    : parent_(parent), layer_(parent.disp_, parent.stream_), config_(config), rule_(config.rule) {
    if (!config.drafts || config.drafts >= kForwardWidth) throw std::invalid_argument("MTP needs 1 to 7 drafts");
    if (layer_.stream_.catalog().mtp_layers() != 1) throw std::invalid_argument("MTP needs expert group 1");
    if (!config_.now) config_.now = [] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto &m = layer_;
    m.config_ = parent.config_;
    // Extra speculative positions cannot push a fully resident prefix to disk.
    if (m.config_.kv.hot >= parent.config_.context) m.config_.kv.hot = 0;
    // A fixed round still returns the full block near the context limit.
    // Only the main decoder decides how many predictions it can verify.
    m.config_.context += config.drafts - 1;
    auto &s = m.weights_.shape;
    s = parent.shape();
    s.qsa = {true};
    s.ple_layer = m.layers_ = 1;
    m.head_ = parent.head_;
    m.routes_.resize(1);
    m.qsa_entries_.resize(1);
    m.routers_.resize(1);
    m.shareds_.resize(1);
    carry_.resize(size_t{s.hidden} * s.streams);

    ComputeError err;
    MtpWeights staged;
    if (!stage_mtp_weights(m.disp_, store, s, staged, err)) throw std::runtime_error("MTP weights: " + err.format());
    m.weights_.resident = std::move(staged.resident);
    const auto moe = m.moe_shape();
    const std::string prefix = "mtp.layers.0.mlp.";
    const auto words = [&](const char *name) {
        return static_cast<const uint16_t *>(m.tensor(prefix + name)->contents());
    };
    LayerResidentSources src{words("gate.weight"), words("shared_expert.gate_proj.weight"),
                             words("shared_expert.up_proj.weight"), words("shared_expert.down_proj.weight"),
                             words("shared_expert_gate.weight")};
    LayerResidents residents;
    LayerResidentOffsets offsets;
    if (!assemble_layer_residents(moe, src, 0, residents, err) || !layer_resident_offsets(moe, offsets, err) ||
        !m.disp_.alloc_shared(offsets.total_bytes, m.residents_, err) ||
        !copy_layer_residents(residents, moe, static_cast<uint8_t *>(m.residents_.contents()), offsets.total_bytes, err) ||
        !describe_layer_residents(m.residents_, 0, moe, m.routers_[0], m.shareds_[0], err) ||
        !moe_sublayer_layout(moe, m.config_.moe_trace, m.layout_.moe, err)) {
        throw std::runtime_error("MTP residents: " + err.format());
    }
    for (auto name : {"gate.weight", "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight",
                      "shared_expert.down_proj.weight", "shared_expert_gate.weight"})
        m.weights_.resident.erase(prefix + name);
    std::string why;
    if (!m.bind_weights(why, true) || !m.lay_out(why, true)) throw std::runtime_error("MTP layer: " + why);
    if (!m.disp_.alloc_shared(m.layout_.work_bytes, m.work_, err) ||
        !m.disp_.alloc_shared(m.layout_.state_bytes, m.state_, err) ||
        !m.disp_.alloc_shared(uint64_t{s.vocab} * 2, m.logits_, err)) {
        throw std::runtime_error("MTP buffers: " + err.format());
    }

    m.bind_kv(parent.kv_attention_);
    // The reader must join before its destination buffer dies on a timeout.
    cache::ByteSource *source = &parent.row_files_;
    if (m.config_.row_fault_source) source = m.config_.row_fault_source;
    m.rows_ = std::make_unique<engine::RowReader>(*source, m.config_.row_threads);
    // The MTP router follows the last main layer in fault reports. Its
    // routed submission is one past the main head's completion callback.
    m.hook_ = [this](uint64_t pos, uint32_t, uint32_t attempt, const std::vector<ReadyExpertSlot> &slots) {
        if (parent_.hook_) parent_.hook_(pos, parent_.layers_, attempt, slots);
    };
    m.wait_fault_ = [this](uint64_t pos, uint32_t layer) {
        return !layer || !parent_.wait_fault_ || parent_.wait_fault_(pos, parent_.layers_ + 1);
    };
    m.device_fault_ = [this](uint64_t pos, uint32_t layer) {
        return layer && parent_.device_fault_ && parent_.device_fault_(pos, parent_.layers_ + 1);
    };
    // Loading every expert before the first token acquires group 1 as well. That is no draft's miss.
    const auto stats = m.stream_.cache().stats();
    opened_hits_ = stats.draft_hits, opened_misses_ = stats.draft_misses;
}

bool MtpDecoder::encode_mtp_step(CommandBatch &batch, QsaFront mode, ComputeError &err) {
    auto &m = layer_;
    const auto &s = m.shape();
    const auto &a = m.layout_.layers[0];
    const uint32_t d = s.hidden, all = s.streams * d, groups = config_.norm_per_stream ? s.streams : 1;
    const auto weight = [&](const char *name) { return DeviceSpan{m.tensor(name), 0}; };
    // Before attention these later sites are idle. final_h holds either
    // the committed carry or the preceding prediction's output streams.
    const auto embedding = m.at(a.mlp.x), norm_e = m.at(a.attn.x), norm_h = m.at(a.res);
    const auto fc_e = m.at(a.att), fc_h = m.at(a.mlp.n);
    const uint32_t columns = std::max(m.columns_, 1u);
    const auto part = [](DeviceSpan span, uint64_t bytes) { return DeviceSpan{span.buffer, span.offset_bytes + bytes}; };
    for (uint32_t i = 0; i < columns; ++i) {
        const uint64_t vec = uint64_t{i} * d * 2, streams = uint64_t{i} * all * 2, trace = i * kHcTraceBytes;
        if (!feedback_norm(m.disp_, batch, part(embedding, vec), weight("mtp.pre_fc_norm_embedding.weight"),
                           part(norm_e, vec), m.at(a.attn.trace + trace), d, 1, s.eps, err) ||
            !feedback_norm(m.disp_, batch, m.at(m.layout_.final_h + streams), weight("mtp.pre_fc_norm_hidden.weight"),
                           part(norm_h, streams), m.at(a.mlp.trace + trace), all / groups, groups, s.eps, err)) return false;
    }
    // `count` contiguous vectors through one square matrix. A single
    // position keeps the single-vector kernel of a draft step.
    const auto project = [&](const char *name, DeviceSpan x, DeviceSpan y, uint32_t count) {
        const uint32_t width = m.columns_ ? kForwardWidth : 1;
        for (uint32_t i = 0; i < count; i += width) {
            const auto in = part(x, uint64_t{i} * d * 2), out = part(y, uint64_t{i} * d * 2);
            if (m.columns_ ? !encode_projection_columns(m.disp_, batch, {d, d, weight(name), in, out, {}},
                                                        std::min(width, count - i), err)
                           : !encode_projection(m.disp_, batch, d, d, weight(name), in, out, err)) return false;
        }
        return true;
    };
    if (!project("mtp.fc_embedding.weight", norm_e, fc_e, columns) ||
        !project("mtp.fc_hidden.weight", norm_h, fc_h, columns * s.streams)) return false;
    for (uint32_t i = 0; i < columns; ++i) {
        const uint64_t streams = uint64_t{i} * all * 2;
        const KernelBuffer args[] = {
            kernel_arg(part(fc_h, streams), all * 2, false), kernel_arg(part(fc_e, uint64_t{i} * d * 2), d * 2, false),
            kernel_arg(m.at(a.h + streams), all * 2, true),
        };
        if (!m.disp_.encode_kernel(batch, kQwen4MtpLibrary, "qw_mtp_feedback", args, 3, &d, sizeof d, {all / 256, 256}, err))
            return false;
    }
    if (!m.encode_entry(0, batch, err)) return false;
    return m.columns_ ? encode_qsa_front_columns(m.disp_, batch, s, m.qsa_view(0), m.columns_, err, mode)
                      : encode_qsa_front(m.disp_, batch, s, m.qsa_view(0), err, mode);
}

void MtpDecoder::read_embeddings(const int64_t *tokens, uint32_t count) {
    auto &m = layer_;
    const auto &table = parent_.sources_.embedding;
    const uint32_t bytes = m.shape().hidden * 2;
    auto *dst = data(m.at(m.layout_.layers[0].mlp.x));
    engine::RowRead reads[kForwardWidth];
    for (uint32_t i = 0; i < count; ++i)
        reads[i] = {table.file_id, table.offset + static_cast<uint64_t>(tokens[i]) * bytes, bytes, dst + size_t{i} * bytes};
    m.late_rows_.reserve(1);  // abandon_rows() must not throw after a missed deadline
    const auto ticket = m.rows_->submit(reads, count);
    std::string why;
    const auto row = m.rows_->wait(ticket, m.config_.row_wait_ms, why);
    if (row == engine::RowWait::kReady) return;
    m.failed_ = true;
    if (row == engine::RowWait::kTimedOut) {
        m.abandon_rows(ticket);
        why = "timed out after " + std::to_string(m.config_.row_wait_ms) + " ms";
    }
    throw std::runtime_error("MTP embedding: " + why);
}

void MtpDecoder::project(size_t position, int token, bool extension, bool predict) {
    auto &m = layer_;
    const auto &s = m.shape();
    const auto &a = m.layout_.layers[0];
    m.position_ = position;
    m.token_start_ = std::chrono::steady_clock::now();
    if (!extension) std::memcpy(data(m.at(m.layout_.final_h)), carry_.data(), carry_.size() * 2);
    const int64_t id = token;
    read_embeddings(&id, 1);
    std::string why;
    const bool route = predict || config_.hint;
    const QsaFront mode = extension ? QsaFront::kExtendAnchor : route ? QsaFront::kFull : QsaFront::kCacheOnly;
    const bool split = mode == QsaFront::kFull && qsa_selects(s, position);
    const auto view = m.qsa_view(0);
    auto &entries = m.qsa_entries_[0][0];
    const auto finish = [&](CommandBatch &b, ComputeError &err) {
        if (extension) extend_selection(view, m.layout_.qsa, entries);
        else if (!qsa_write_blocks(s, view, entries, err)) return false;
        return m.encode_selected(0, view, b, err) && m.encode_exit(0, false, b, err);
    };
    const auto front = [&](CommandBatch &b, ComputeError &err) {
        return encode_mtp_step(b, mode, err) && (!route || split || finish(b, err));
    };
    DecodeTokenReport report;
    if (!m.submit(0, split ? 1 : 0, false, front, report, why) ||
        (split && !m.submit(0, 2, false, finish, report, why))) throw std::runtime_error("MTP projection: " + why);
    if (!route) return;
    if (m.config_.kv_trace) m.trace_selection(extension ? "mtp_extend" : predict ? "mtp" : "mtp_hint", 0);
    ComputeError err;
    auto &routes = m.routes_[0];
    const auto *logits = reinterpret_cast<const uint16_t *>(data(m.at(a.moe + m.layout_.moe.logits_bf16)));
    if (!select_routes(logits, m.moe_shape().routed, routes, nullptr, err))
        throw std::runtime_error("MTP router: " + err.format());
    if (!predict) config_.hint(position, std::vector<uint32_t>(routes.expert_ids, routes.expert_ids + routes.top_k));
}

void MtpDecoder::project_columns(size_t position, const int64_t *tokens, const uint16_t *streams, uint32_t count) {
    auto &m = layer_;
    m.position_ = position;
    m.token_start_ = std::chrono::steady_clock::now();
    auto *h = reinterpret_cast<uint16_t *>(data(m.at(m.layout_.final_h)));
    std::copy(carry_.begin(), carry_.end(), h);
    std::copy_n(streams, (count - 1) * carry_.size(), h + carry_.size());
    read_embeddings(tokens, count);
    // Every other path of this layer takes one position and needs zero here.
    struct Width {
        uint32_t &columns;
        ~Width() { columns = 0; }
    } width{m.columns_ = count};
    const auto front = [&](CommandBatch &b, ComputeError &err) { return encode_mtp_step(b, QsaFront::kCacheOnly, err); };
    DecodeTokenReport report;
    std::string why;
    if (!m.submit(0, 0, false, front, report, why)) throw std::runtime_error("MTP projection: " + why);
    fold_qsa_columns(m.shape(), m.qsa_view(0), count);
}

reference::DraftPrediction MtpDecoder::score(uint32_t rows) {
    auto &m = layer_;
    auto &slots = m.stream_.cache();
    const auto read_before = m.config_.kv_trace ? slots.stats().read_bytes : 0;
    const auto &routes = m.routes_[0];
    cache::ExpertKey keys[kMaxRoutedExperts];
    for (uint32_t i = 0; i < routes.top_k; ++i) keys[i] = {1, 0, routes.expert_ids[i]};
    std::string why;
    if (!slots.acquire(keys, routes.top_k, m.lease_, why)) throw std::runtime_error("MTP acquire: " + why);
    m.lease_position_ = m.position_;
    m.lease_layer_ = 0;
    m.lease_read_ = false;
    // submit releases on a pre-commit failure and quarantines on uncertain
    // completion. Also release on a missed deadline or an exception before submission.
    struct Release {
        cache::ExpertCache &cache;
        cache::RouteLease &lease;
        ~Release() { if (!lease.empty()) cache.release(lease); }
    } release{slots, m.lease_};
    const auto waited = slots.wait(m.lease_, m.config_.slot_wait_ms, why);
    if (waited != cache::WaitResult::kReady) {
        if (waited == cache::WaitResult::kTimedOut) why = "timed out after " + std::to_string(m.config_.slot_wait_ms) + " ms";
        throw std::runtime_error("MTP slots: " + why);
    }
    const auto encode = [&](CommandBatch &b, ComputeError &err) {
        return m.encode_routed(0, b, err) && m.encode_head(b, err, false) &&
               encode_projection(m.disp_, b, rows, m.shape().hidden, m.head_,
                                 m.at(m.layout_.final_site.x), {&m.logits_, 0}, err);
    };
    DecodeTokenReport report;
    if (!m.submit(1, 0, true, encode, report, why) || !m.release_routes(why))
        throw std::runtime_error("MTP routed head: " + why);
    if (m.config_.kv_trace)
        m.config_.kv_trace->experts("mtp_experts", m.position_, read_before, slots.stats().read_bytes);
    auto result = reference::draft_top_two(static_cast<const uint16_t *>(m.logits_.contents()), rows);
    if (result.token < 0) throw std::runtime_error("invalid MTP logits");
    return result;
}

void MtpDecoder::check_idle() const {
    if (layer_.failed_ || !layer_.lease_.empty()) throw std::runtime_error("MTP failed or is not idle");
}

void MtpDecoder::restart() {
    std::string why;
    if (!layer_.recover(why)) throw std::runtime_error("cannot restart MTP: " + why);
    check_idle();
    layer_.reset_kv();
    committed_ = 0;
    awaiting_verdict_ = false;
    flush_seconds_ = 0;
    rule_.reset();
}

void MtpDecoder::flush(const std::vector<int64_t> &history, const uint16_t *streams, uint32_t count) {
    check_idle();
    if (history.size() > parent_.config_.context || history.size() != committed_ + count || (count && !streams))
        throw std::invalid_argument("MTP flush requires the next committed prefix");
    awaiting_verdict_ = false;
    const double start = config_.now();
    STBL_PREFILL_OBSERVE(trace->mtp = true; trace->flushed += count);
    for (size_t p = committed_; p < history.size(); ++p)
        if (history[p] < 0 || history[p] >= layer_.shape().vocab) throw std::invalid_argument("invalid MTP flush token");
    const uint32_t width = layer_.stream_.config().forward_width;
    for (size_t p = committed_; p < history.size();) {
        // H[p-1] now has its true successor. Even accepted drafts must
        // recompute this row with the main streams instead of the draft's.
        // The first token has no H before it. A hint needs the routes of the
        // newest successor alone, which the cache rows of a block leave out.
        const size_t left = history.size() - p;
        const size_t block = !p ? 1 : config_.hint && left > 1 ? left - 1 : left;
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(width, block));
        if (n > 1) project_columns(p - 1, history.data() + p, streams, n);
        else if (p) project(p - 1, static_cast<int>(history[p]), false, false);
        if (p) {
            layer_.commit_kv(0, p - 1, n);
            if (layer_.config_.kv_trace) layer_.config_.kv_trace->event("mtp_commit", p - 1 + n, n);
        }
        std::copy_n(streams + (n - 1) * carry_.size(), carry_.size(), carry_.begin());
        STBL_PREFILL_OBSERVE(trace->copies += (1 + (p ? n : 0)) * carry_.size() * 2);
        streams += n * carry_.size();
        p += n;
    }
    committed_ = history.size();
    flush_seconds_ = config_.now() - start;
    STBL_PREFILL_OBSERVE(trace->mtp = false; trace->flush += flush_seconds_ * 1e6);
}

std::vector<reference::DraftPrediction> MtpDecoder::draft(const std::vector<int64_t> &history, int token,
                                                          const engine::VerifyPrice *price) {
    check_idle();
    const auto &s = layer_.shape();
    if (!committed_ || history.size() != committed_ || token < 0 || static_cast<uint32_t>(token) >= s.vocab)
        throw std::invalid_argument("MTP draft requires a flushed prefix and a valid token");
    awaiting_verdict_ = false;
    margins_.clear();
    std::vector<reference::DraftPrediction> out;
    const double flush = std::exchange(flush_seconds_, 0.0);
    engine::DraftRule::Round round{};
    unsigned limit = config_.drafts;
    if (price) {
        round_start_ = config_.now() - flush;
        round = rule_.start(*price, flush);
        if (!rule_.try_first(round)) limit = 0;
    }
    const uint32_t rows = config_.limit_rows ? reference::draft_rows(s, history) : s.vocab;
    // The anchor writes the next free ring slot and possibly a new pool.
    // Extensions write only K/V beyond the same frontier. Neither advances
    // committed_, so a save excludes them and a flush overwrites them.
    for (unsigned k = 0; k < limit; ++k) {
        if (price && !config_.rule.margin && !rule_.worth(round, 0, 0)) break;
        const double start = config_.now();
        project(committed_ - 1 + k, token, k != 0, true);
        const auto p = score(rows);
        if (price) {
            const double elapsed = config_.now() - start;
            if (!config_.rule.margin) rule_.observe(k, elapsed);
            else if (!rule_.worth(round, p.margin, elapsed)) break;
        }
        out.push_back(p);
        margins_.push_back(p.margin);
        token = p.token;
        if (round.last) break;
    }
    awaiting_verdict_ = price != nullptr;
    return out;
}

void MtpDecoder::verdict(size_t keep, std::optional<size_t> matched) {
    if (!awaiting_verdict_) return;
    rule_.finish(margins_, keep, config_.now() - round_start_, matched);
    awaiting_verdict_ = false;
}

uint64_t MtpDecoder::hits() const { return layer_.stream_.cache().stats().draft_hits - opened_hits_; }
uint64_t MtpDecoder::misses() const { return layer_.stream_.cache().stats().draft_misses - opened_misses_; }

void MtpDecoder::session(engine::SessionState &file, size_t positions) {
    check_idle();
    if (positions > parent_.config_.context) throw std::invalid_argument("MTP state exceeds the context");
    const size_t live = positions ? positions - 1 : 0;
    layer_.session_kv(file, 0, live);
    file.add(carry_.data(), positions ? carry_.size() * 2 : 0);
    saved_ = rule_.save();
    file.add(saved_.data(), sizeof saved_);
}

void MtpDecoder::validate_session(const void *src, size_t length) const {
    engine::DraftRule::Saved words;
    if (!src || length < sizeof words + sizeof(uint32_t)) throw std::runtime_error("missing MTP rule state");
    std::memcpy(words.data(), static_cast<const uint8_t *>(src) + length - sizeof(uint32_t) - sizeof words, sizeof words);
    auto candidate = rule_;
    candidate.load(words);
}

void MtpDecoder::loaded(size_t positions) {
    rule_.load(saved_);
    committed_ = positions;
    awaiting_verdict_ = false;
    flush_seconds_ = 0;
}

}  // namespace stbl::models::qwen4_moe::metal
