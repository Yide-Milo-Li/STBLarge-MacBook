#pragma once

// A whole-token host decode of Qwen4 built from the ordered references: dense_ref.h for the
// gated residual, GDN, QSA and the n-gram update, metal/compute/reference.h for the GEMV and
// the MoE sublayer, route_select.h for the routes. It keeps the state a sequence needs and can
// hand every intermediate vector to a sink. It is slow (every weight is read once a token) and
// exists to be compared with: the Metal decode stage by stage, and an outside implementation
// by streams, routes and logits.
//
// One step, with N the grouped norm, mix the gated-residual mix and wb the write-back:
//
//   h = the token's embedding row in each of the four streams
//   per layer:
//     the n-gram layer first adds its update to h
//     N = norm(h)            layer 0 and the n-gram layer; the others take the N the layer
//                            before left behind
//     x, inj = mix(N); att = GDN(x) or QSA(x)
//     res = wb(h, att, inj); N = norm(res); xn, inj = mix(N)
//     h = wb(res, MoE(xn), inj); N = norm(h) with the next layer's weights (not before the
//                            n-gram layer; the final mixer's after the last layer)
//   logits = B(lm_head mix(N))
//
// The norm on its own sums in NormOrder::kColumns, the norm after a write-back in kPacks.

#include <stddef.h>
#include <stdint.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "models/qwen4_moe/metal/model_shape.h"
#include "metal/engine/draft_rule.h"

namespace stbl::models::qwen4_moe::metal::reference {

// Where the decode reads the checkpoint's tensors, by their safetensors names
// (decode_tensors of model_shape.h). The pointers stay valid while the source lives.
class WeightSource {
public:
    virtual ~WeightSource() = default;
    // `count` BF16 words, or null with a reason when the tensor is missing or has another size.
    virtual const uint16_t *words(const std::string &name, size_t count, std::string &err) = 0;
    virtual const int64_t *integers(const std::string &name, size_t count, std::string &err) = 0;
};

// The tensors of a checkpoint directory, memory mapped. Reads no converted store.
std::unique_ptr<WeightSource> open_checkpoint(const std::string &dir, std::string &err);

// Which form two operations take. The engine's are those the CUDA engine decodes with, which
// follow Transformers' defaults on a GPU. The eager ones are what a Transformers CPU capture
// runs: they round at other points, so a comparison with such a capture uses them.
struct DecodeForms {
    // Routed experts: false sums the weighted outputs in FP32 and rounds once
    // (weighted_sum_bf16_ref). true adds them by ascending expert, rounding every sum to BF16.
    bool eager_experts = false;
    // QSA attention: false is qsa_attention, true qsa_attention_eager.
    bool eager_attention = false;
};

enum class StageType : uint32_t { kBf16 = 0, kF32 = 1, kI32 = 2 };

// Receives every vector a step computes. `layer` is the main layer, -1 for the embedding and
// the number of layers for the final mixer and the head. The data is valid during the call.
class StageSink {
public:
    virtual ~StageSink() = default;
    virtual void stage(int64_t pos, int layer, const char *name, StageType type, const void *data, size_t count) = 0;
};

// Replaces what a layer reads, to measure one layer at a time against another implementation.
class StepForcing {
public:
    virtual ~StepForcing() = default;
    // The four streams layer `layer` starts from at this position (before the n-gram update),
    // or null to keep the decode's own. `layer` equal to the number of layers is the final
    // mixer. A replaced input gets its norm in the kPacks order, as a write-back leaves it.
    virtual const uint16_t *layer_input(int64_t pos, int layer) = 0;
};

struct StepResult {
    std::vector<uint16_t> logits;  // vocab BF16 words
    int32_t next = -1;             // the first largest logit
};

struct MtpConfig {
    bool norm_per_stream = false, limit_rows = true;
    unsigned drafts = 7;
    stbl::metal::engine::RuleConfig rule;
    // Monotonic seconds. Tests can supply a deterministic clock.
    std::function<double()> now;
    // Optional prefetch hints for true successors. Never counted as acquisitions.
    std::function<void(int64_t, const std::vector<uint32_t> &)> hint;
};

struct DraftPrediction {
    int32_t token = -1, alternate = -1;
    float margin = 0;
};

uint32_t draft_rows(const ModelShape &s, const std::vector<int64_t> &history);
DraftPrediction draft_top_two(const std::vector<uint16_t> &logits);

// The first largest of `vocab` BF16 logits, -1 when one is not finite.
int32_t greedy_token(const uint16_t *logits, size_t vocab);

class HostDecoder {
public:
    static constexpr size_t kMaxPositions = 8;
    HostDecoder();
    ~HostDecoder();
    HostDecoder(const HostDecoder &) = delete;
    HostDecoder &operator=(const HostDecoder &) = delete;

    // Looks every tensor up once and starts a sequence at position 0. threads 0 uses the
    // machine's count; the result does not depend on it.
    bool open(const ModelShape &shape, WeightSource &weights, unsigned threads, std::string &err,
              const DecodeForms &forms = DecodeForms{}, const MtpConfig *mtp = nullptr);
    // A new sequence: position 0, empty caches, zeroed recurrent states and rings.
    void restart();
    int64_t position() const;

    // Feeds one token at the next position.
    bool step(int64_t token, StepResult &out, StageSink *sink, std::string &err, StepForcing *forcing = nullptr);

    // Stage callbacks arrive in layer order, each tagged with its absolute position.
    // Only the last forward's suffix can be dropped. A step commits that prefix.
    bool forward(const int64_t *tokens, size_t count, std::vector<StepResult> &out, StageSink *sink, std::string &err);
    bool rollback(size_t keep, std::string &err);
    void commit();  // end a prefill without leaving a reversible suffix

    // Draft after the newest predicted token. A null price requests a full block.
    // A new round commits the previous forward's kept prefix.
    bool draft(int64_t token, size_t limit, std::vector<DraftPrediction> &out, std::string &err,
               const stbl::metal::engine::VerifyPrice *price = nullptr, StageSink *sink = nullptr);

    // One callback per acquisition in order, including each draft step.
    using RouteSink = std::function<void(uint32_t group, uint32_t layer, const std::vector<uint32_t> &experts)>;
    void set_route_sink(RouteSink sink);
    // The rule's prices, rate and fit as a save stores them, for checks against a rule fed the
    // same times. Throws without a draft head.
    stbl::metal::engine::DraftRule::Saved rule_state() const;

    // A canonical image for comparisons with the same weights. Saving commits
    // pending GDN inputs. The reference keeps different rings from the device.
    size_t state_size() const;
    std::vector<uint8_t> save_state(uint64_t model);
    void load_state(uint64_t model, const std::vector<uint8_t> &bytes, size_t context = SIZE_MAX);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// rows x k BF16 matrix times a BF16 vector in the order of gemv_bf16_ref
// (metal/compute/reference.h), rounded to BF16, on `threads` threads.
void gemv_rounded(const uint16_t *w, size_t rows, size_t k, const uint16_t *x, uint16_t *out, unsigned threads);

// A sink that writes every stage to a file, for the comparison tools:
//   "STBLSTG1", then per stage: int64 pos, int32 layer, uint32 type, uint64 count,
//   uint32 name length, the name, zero bytes up to a multiple of 8, the data (2 or 4 bytes a
//   value), zero bytes up to a multiple of 8. Little endian.
// `only`, when not empty, keeps the stages with these names.
class StageFile : public StageSink {
public:
    StageFile();
    ~StageFile() override;
    bool open(const std::string &path, std::vector<std::string> only, std::string &err);
    void stage(int64_t pos, int layer, const char *name, StageType type, const void *data, size_t count) override;
    // False after a write failed.
    bool close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace stbl::models::qwen4_moe::metal::reference
