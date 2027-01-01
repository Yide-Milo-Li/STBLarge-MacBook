#pragma once

// lm_head in F11 (core/f11_format.h, K layout): every BF16 bit of the matrix in 30% less memory, which
// the expert cache can use. The kernels are those of the routed experts, so the logits do not change.
//
// Drafts score a prefix of the rows. The matrix is therefore a row of blocks that end where a prefix may
// (reference::draft_rows), and a projection runs the blocks of its prefix.

#include <stdint.h>

#include <memory>
#include <vector>

#include "metal/compute/dense.h"
#include "metal/compute/dispatcher.h"
#include "models/qwen4_moe/metal/decode_weights.h"

namespace stbl::models::qwen4_moe::metal {

class PackedHead {
public:
    // Encodes rows x k BF16 words into blocks of `step` rows, the last one shorter. Needs the grouped F11
    // kernels (Dispatcher::kF11ColumnsLibrary), rows and step a multiple of 4 and k of 512.
    static bool pack(const stbl::metal::compute::Dispatcher &dispatcher, const uint16_t *words, uint32_t rows, uint32_t k,
                     uint32_t step, std::shared_ptr<const PackedHead> &out, stbl::metal::compute::ComputeError &err);

    // `columns` (1 to 8) contiguous inputs of k words through the first `rows` rows into contiguous outputs
    // of `rows` words. Refuses a prefix that ends inside a block.
    bool encode(const stbl::metal::compute::Dispatcher &dispatcher, stbl::metal::compute::CommandBatch &batch, uint32_t rows,
                uint32_t columns, const stbl::metal::compute::DeviceSpan &input, const stbl::metal::compute::DeviceSpan &output,
                stbl::metal::compute::ComputeError &err) const;

    // The k BF16 words of row r.
    void row(uint32_t r, uint16_t *words) const;

    uint64_t bytes() const { return buffer_.bytes(); }
    // The largest word without its sign.
    uint16_t maximum() const { return maximum_; }

private:
    struct Block {
        uint32_t first = 0, rows = 0;
        uint64_t weights = 0, exceptions = 0, exception_bytes = 0;  // offsets into buffer_, and the length
    };
    uint32_t rows_ = 0, k_ = 0;
    uint16_t maximum_ = 0;
    std::vector<Block> blocks_;
    stbl::metal::compute::DeviceBuffer buffer_;
};

// Exchanges the staged lm_head for its F11 form.
bool pack_head(const stbl::metal::compute::Dispatcher &device, DecodeWeights &weights, stbl::metal::compute::ComputeError &err);

}  // namespace stbl::models::qwen4_moe::metal
