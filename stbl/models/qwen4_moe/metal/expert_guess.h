#pragma once

// Which experts will the next layer route? A guess from the next router's logits on a vector that is ready
// before that layer's own input, so that the drive can read during the work of the GPU. Host code only.
//
// A guess costs a read and a slot, so it has to be worth both. Every expert without a slot gets a chance from a
// table over two facts:
//   distance  its best logit in any column, relative to that column's eighth, in units of the gap between the
//             column's eighth and thirty-second logit
//   age       the forwards since the layer last routed it
// The table counts how often such an expert was routed after all. It starts from counts of recorded texts and
// follows the text at hand.
//
// With `offset` the guess also learns what its vector lacks. The missing parts move the logit of an expert by about the
// same amount every time. So for each layer and expert it keeps a running mean of the difference between the two
// distances, by the layer's own router and by the guess, and adds it to the guessed one. Only the experts near the top of
// both rows count, kNear times top_k of them.

#include <stdint.h>

#include <vector>

namespace stbl::models::qwen4_moe::metal {

class ExpertGuess {
public:
    static constexpr uint32_t kDistances = 14, kAges = 6, kNear = 8;

    struct Config {
        uint32_t layers = 0, experts = 0, top_k = 0;
        uint32_t reads = 0;     // the most guesses for one layer
        double least = 0.25;    // the lowest chance worth a read
        bool offset = false;
    };

    explicit ExpertGuess(const Config &config);

    // A new forward. Ages count forwards.
    void begin() { ++round_; }
    // The experts of `layer` to read, most likely first. `logits` holds one row of the layer's router for each
    // column. missing[e] is 1 for an expert without a slot. A row with a logit that is not finite gives no guess.
    const std::vector<uint32_t> &pick(uint32_t layer, const uint16_t *logits, uint32_t columns,
                                      const std::vector<uint8_t> &missing);
    // How likely each expert of the last pick is, in its order.
    const std::vector<float> &chances() const { return chances_; }
    // The distinct experts `layer` routed in this forward. Scores the facts of the last pick if it was for this layer.
    void learn(uint32_t layer, const uint32_t *experts, uint32_t count);
    // With `offset`: the rows of the layer's own router in this forward, for the columns of its pick. It need not come before
    // the pick of the next layer, but before that of the layer after it.
    void learn_offset(uint32_t layer, const uint16_t *logits, uint32_t columns) noexcept;

private:
    struct Cell { float seen = 0, routed = 0; };
    struct Fact { uint32_t expert; uint16_t cell; };

    // The distances by the guess for one layer, -infinity for an expert that is not near the top.
    struct Guessed {
        uint32_t layer = UINT32_MAX, columns = 0;
        std::vector<float> rows;
    };
    // Writes a row of logits to row_ and order_. False if one is not finite.
    bool read(const uint16_t *logits);
    // Of that row: the top_k-th logit, the gap from there to the 4 * top_k-th, and the last logit that is near the top.
    struct Scale { float cut, gap, near; };
    Scale scale(bool near) const;

    uint32_t age(uint32_t layer, uint32_t expert) const;

    Config config_;
    uint32_t round_ = 0;
    std::vector<uint32_t> last_;  // layers x experts: the forward that last routed it, 0 for none
    std::vector<Cell> table_;     // kDistances x kAges
    std::vector<Fact> facts_, likely_;  // of the last pick
    uint32_t facts_layer_ = UINT32_MAX;
    std::vector<float> best_, row_;
    std::vector<int16_t> order_;
    std::vector<uint32_t> picked_;
    std::vector<float> chances_;
    std::vector<float> shift_, seen_;  // with offset, layers x experts: the mean and the columns it has seen
    Guessed guessed_[2];               // of the last two picks, for even and odd layers
};

// How near each expert came to a route in one lookup of its layer, for an eviction policy that counts uses. An expert
// that just missed is likely to come soon. From the layer's own router: 0 up to the (4 top_k)-th logit of a column, then
// in a line up to kNearRoute at the top_k-th, in the expert's best column. `logits` holds one finite row for each column.
constexpr float kNearRoute = 0.3f;
void near_routes(const uint16_t *logits, uint32_t columns, uint32_t experts, uint32_t top_k, float *weights);

}  // namespace stbl::models::qwen4_moe::metal
