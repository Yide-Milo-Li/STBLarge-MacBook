#pragma once

// 4-bit copies of weights for drafts only (STBL_METAL_DRAFT_Q4). The main model verifies every draft with
// the exact weights, so a copy can change how many drafts are right, but never the output.
//
// A row of k values is k / 2 bytes of codes, then one BF16 scale for every 32 values:
//   value = scale * (code - 8)        code 0 .. 15
// The value of largest magnitude in a group has code 0, so its scale is that value / -8, which BF16 holds
// exactly. A value is off by at most half a scale, or by one where it is as large with the other sign.
// Eight bytes of codes hold 16 neighbouring values: the low nibbles the first eight, the high ones the rest.

#include <stddef.h>
#include <stdint.h>

#include <functional>
#include <string>
#include <vector>

#include "metal/compute/dense.h"
#include "metal/compute/dispatcher.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/model_shape.h"
#include "models/qwen4_moe/metal/routed_experts.h"

namespace stbl::models::qwen4_moe::metal {

inline constexpr char kDraftLibrary[] = "qwen4_draft";

constexpr uint32_t kDraftGroup = 32;      // values of one scale
constexpr uint32_t kDraftRows = 8;        // rows of one SIMD group, which a matrix has to fill
constexpr uint32_t kDraftCandidates = 8;  // tokens of the 4-bit head that the exact rows score again

constexpr uint64_t draft_row_bytes(uint32_t k) { return uint64_t{k} / 2 + uint64_t{k} / kDraftGroup * 2; }

// k BF16 words, a multiple of 512, into draft_row_bytes(k) bytes. False for a word that is not finite.
bool pack_draft_row(const uint16_t *words, uint32_t k, uint8_t *out);

// The rows of the kDraftCandidates largest logits, in ascending order, the lower of two equal ones first to
// enter. Returns how many, or 0 if a logit is not finite.
uint32_t draft_candidates(const uint16_t *logits, uint32_t rows, uint32_t (&out)[kDraftCandidates]);

// An expert's exact matrices as BF16 words: [2 * inter, hidden] and [hidden, inter].
struct ExpertWords {
    std::vector<uint16_t> gate_up, down;
};
// Reads one expert of the draft layer from the store and checks the CRCs of its packed and its exact words.
bool read_draft_expert(const stbl::metal::weights::WeightStore &store, uint32_t expert, ExpertWords &out, std::string &error);

// The routes of a draft as the kernels read them.
struct DraftRoutes {
    uint32_t ids[kMaxRoutedExperts];
    float weights[kMaxRoutedExperts];
};

class DraftWeights {
public:
    // What the copies of a model of this shape take.
    static uint64_t head_bytes(const ModelShape &shape) { return shape.vocab * draft_row_bytes(shape.hidden); }
    static uint64_t expert_bytes(const ModelShape &shape) {
        return 2 * shape.inter * draft_row_bytes(shape.hidden) + shape.hidden * draft_row_bytes(shape.inter);
    }
    static uint64_t bytes(const ModelShape &shape) {
        return head_bytes(shape) + shape.experts * expert_bytes(shape) + sizeof(DraftRoutes);
    }

    // Writes one row of the exact matrix as BF16 words. Called from several threads.
    using ExactRow = std::function<void(uint32_t row, uint16_t *words)>;
    // Needs the kernels of kDraftLibrary.
    bool pack_head(const stbl::metal::compute::Dispatcher &dispatcher, const ModelShape &shape, const ExactRow &row,
                   stbl::metal::compute::ComputeError &err);

    // Every expert of the draft layer. `read` is called from several threads, at most eight at once, and only
    // they hold exact words. A failure leaves no experts and names the one that failed.
    using ReadExpert = std::function<bool(uint32_t expert, ExpertWords &words, std::string &error)>;
    bool pack_experts(const stbl::metal::compute::Dispatcher &dispatcher, const ModelShape &shape, const ReadExpert &read,
                      stbl::metal::compute::ComputeError &err);

    // Chooses the routes from the router's BF16 logits for the experts encoded after it. The caller checks that
    // the logits were finite once the batch has completed.
    bool encode_routes(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                       const stbl::metal::compute::DeviceSpan &logits, stbl::metal::compute::ComputeError &err) const;
    // The routed experts on `input` and their weighted sum, `hidden` BF16 words each. `scratch` holds the steps
    // between, where `layout` has them for the exact experts.
    bool encode_experts(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                        const stbl::metal::compute::DeviceSpan &input, const stbl::metal::compute::DeviceSpan &scratch,
                        const RoutedScratchLayout &layout, const stbl::metal::compute::DeviceSpan &output,
                        stbl::metal::compute::ComputeError &err) const;

    // The logits of the first `rows` tokens for an input of `hidden` words, all BF16.
    bool encode_head(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch,
                     uint32_t rows, const stbl::metal::compute::DeviceSpan &input,
                     const stbl::metal::compute::DeviceSpan &output, stbl::metal::compute::ComputeError &err) const;

    // DraftRoutes of the last batch.
    const stbl::metal::compute::DeviceBuffer &routes() const { return routes_; }
    uint64_t bytes() const { return head_.bytes() + experts_.bytes() + routes_.bytes(); }

private:
    uint32_t vocab_ = 0, hidden_ = 0;
    ModelShape shape_;  // of the experts
    stbl::metal::compute::DeviceBuffer head_;
    stbl::metal::compute::DeviceBuffer experts_;  // each the gate and up rows, then the down rows
    stbl::metal::compute::DeviceBuffer routes_;   // DraftRoutes
};

}  // namespace stbl::models::qwen4_moe::metal
