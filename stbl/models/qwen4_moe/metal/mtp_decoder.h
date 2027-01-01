#pragma once

#include "models/qwen4_moe/metal/decoder.h"
#include "models/qwen4_moe/metal/draft_weights.h"
#include "models/qwen4_moe/metal/reference/mtp.h"

namespace stbl::models::qwen4_moe::metal {

inline constexpr char kQwen4MtpLibrary[] = "qwen4_mtp";

// A fixed draft round can run past the parent's last position. The draft has one QSA layer and no PLE.
inline void configure_mtp_layer(const ModelShape &parent, uint32_t drafts, ModelShape &shape, Qwen4DecoderConfig &config) {
    shape = parent;
    shape.qsa = {true};
    shape.ple_layer = 1;
    // Speculative positions alone cannot push a fully resident prefix to disk.
    if (!config.tiered_kv()) config.kv.hot = 0;
    config.context += drafts - 1;
}

// Shares the parent's embedding source, BF16 head and expert cache. The
// single QSA layer has its own streams, attention rows and routed lease.
// With 4-bit draft weights every expert is resident, the cache is not used and the
// GPU chooses the experts of a draft.
class MtpDecoder {
public:
    MtpDecoder(Qwen4Decoder &parent, const stbl::metal::weights::WeightStore &store,
               const reference::MtpConfig &config);
    ~MtpDecoder();  // prints what the drafts cost with STBL_METAL_WAIT_STATS=1
    // Throws where Qwen4Decoder::restart() would.
    void restart();
    bool failed() const { return layer_.failed_; }
    bool hints_enabled() const { return static_cast<bool>(config_.hint); }

    // Only the kept prefix of the last main forward may enter the cache.
    // streams contains the final four streams for each of history's last count inputs.
    void flush(const std::vector<int64_t> &history, const uint16_t *streams, uint32_t count);
    // The next draft is charged for the last flush. A forward, save or prompt pass
    // that ran the flush itself must drop that time before it returns.
    void discard_flush_time() { flush_seconds_ = 0; }
    std::vector<reference::DraftPrediction> draft(const std::vector<int64_t> &history, int token,
                                                  const stbl::metal::engine::VerifyPrice *price);
    // Call once on rollback of the matching verification block (anchor included).
    // matched: the leading drafts that were right, keep - 1 when not given.
    void verdict(size_t keep, std::optional<size_t> matched = {});
    uint64_t hits() const;
    uint64_t misses() const;

    // Rule words are always the last block, immediately before the file CRC.
    void session(stbl::metal::engine::SessionState &file, size_t positions);
    void validate_session(const void *src, size_t length) const;
    void loaded(size_t positions);

private:
    friend struct DecoderFaultTest;
    friend class Qwen4Decoder;
    bool encode_mtp_step(stbl::metal::compute::CommandBatch &batch, QsaFront mode,
                         stbl::metal::compute::ComputeError &err);
    void read_embeddings(const int64_t *tokens, uint32_t count);
    // rows: the tokens of the head that a draft scores, 0 for the cache rows or a hint alone. With draft_
    // the last batch of a draft also holds its routes, experts and head. Otherwise score() runs them.
    void project(size_t position, int token, bool extension, uint32_t rows);
    // Writes the cache rows of 2..8 committed positions in one submission. The first row's
    // main output is carry_, the later ones' are streams.
    void project_columns(size_t position, const int64_t *tokens, const uint16_t *streams, uint32_t count);
    // All that follows the router of a draft, with the weights of draft_.
    bool encode_draft(stbl::metal::compute::CommandBatch &batch, uint32_t rows, stbl::metal::compute::ComputeError &err) const;
    reference::DraftPrediction score(uint32_t rows);
    // The first two tokens by the logits of the last head.
    reference::DraftPrediction pick(uint32_t rows) const;
    void head_row(uint32_t row, uint16_t *words) const;
    void check_idle() const;

    Qwen4Decoder &parent_;
    Qwen4Decoder layer_;
    reference::MtpConfig config_;
    std::unique_ptr<DraftWeights> draft_;  // with Qwen4DecoderConfig::draft_q4
    stbl::metal::engine::DraftRule rule_;
    stbl::metal::engine::DraftRule::Saved saved_{};
    std::vector<uint16_t> carry_;
    size_t committed_ = 0;
    std::vector<float> margins_;
    bool awaiting_verdict_ = false;
    double flush_seconds_ = 0, round_start_ = 0;
    uint64_t opened_hits_ = 0, opened_misses_ = 0;  // the cache's group 1 counts before the first draft
    DecodeTokenReport step_;  // the batches of the last projected position and its score

    // Offered and accepted count the rounds that the draft rule priced. A computed draft that the
    // rule refused has cost its time without being offered.
    struct Stats {
        uint64_t rounds = 0, computed = 0, offered = 0, accepted = 0, batches = 0;
        double wall_us = 0, gpu_us = 0, batch_us = 0;
    } stats_;
    const bool print_stats_;
};

}  // namespace stbl::models::qwen4_moe::metal
