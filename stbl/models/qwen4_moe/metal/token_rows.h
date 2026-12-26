#pragma once

// Where a position's rows are in the checkpoint's files: the token's embedding row and the
// sixteen n-gram rows the hash of ngram_hash.h names from the token and the two before it.

#include <stdint.h>

#include <string>
#include <vector>

#include "metal/engine/row_reader.h"
#include "metal/weights/store.h"
#include "models/qwen4_exp/ngram_hash.h"
#include "models/qwen4_moe/metal/model_shape.h"

namespace stbl::models::qwen4_moe::metal {

constexpr uint32_t kTokenRows = 17;  // the embedding row, then the n-gram rows
constexpr uint32_t kNgramRows = 16;

// The tensors the rows come from. A range's file_id is the file's index in the byte source the
// reader reads from. The n-gram shards are in numeric order.
struct TokenRowSources {
    stbl::metal::weights::ByteRange embedding;            // embed_tokens [vocab][hidden]
    std::vector<stbl::metal::weights::ByteRange> ngrams;  // ngram_parts shards of [ngram_rows][hidden / 16]
    QwNgramHash hash;
};

// The reads of position `position` of the token history (history[i] the token at position i):
// reads[0] the embedding row into `embedding` (hidden words), reads[1 + i] n-gram row i into
// `ngram` at word i * hidden / 16. `rows` takes the sixteen table rows. False with a message
// for a token outside the vocabulary, a hash row outside the table, and a range that does not
// have its tensor's size.
bool plan_token_rows(const ModelShape &shape, const TokenRowSources &sources, const int64_t *history, int64_t position,
                     uint16_t *embedding, uint16_t *ngram, stbl::metal::engine::RowRead reads[kTokenRows],
                     int64_t rows[kNgramRows], std::string &error);

}  // namespace stbl::models::qwen4_moe::metal
