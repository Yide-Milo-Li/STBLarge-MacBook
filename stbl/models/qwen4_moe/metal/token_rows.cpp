#include "models/qwen4_moe/metal/token_rows.h"

namespace stbl::models::qwen4_moe::metal {

bool plan_token_rows(const ModelShape &s, const TokenRowSources &src, const int64_t *history, int64_t position, uint16_t *embedding,
                     uint16_t *ngram, stbl::metal::engine::RowRead reads[kTokenRows], int64_t rows[kNgramRows], std::string &error) {
    const uint64_t row_bytes = uint64_t{s.hidden} * 2, part_bytes = uint64_t{s.hidden} / kNgramRows * 2;
    if (s.hidden == 0 || s.hidden % kNgramRows != 0 || s.ngram_rows == 0 || s.ngram_parts == 0) {
        error = "the shape has no n-gram table";
        return false;
    }
    if (src.embedding.length != uint64_t{s.vocab} * row_bytes || src.ngrams.size() != s.ngram_parts ||
        src.hash.ngram != 3 || src.hash.heads * (src.hash.ngram - 1) != static_cast<int>(kNgramRows) || !src.hash.mult ||
        !src.hash.vsz || !src.hash.off) {
        error = "the row sources do not match the shape";
        return false;
    }
    if (position < 0 || history[position] < 0 || history[position] >= static_cast<int64_t>(s.vocab)) {
        error = "token outside the vocabulary at position " + std::to_string(position);
        return false;
    }
    reads[0] = {src.embedding.file_id, src.embedding.offset + static_cast<uint64_t>(history[position]) * row_bytes,
                static_cast<uint32_t>(row_bytes), reinterpret_cast<uint8_t *>(embedding)};
    src.hash.rows(history, position, rows);
    for (uint32_t i = 0; i < kNgramRows; ++i) {
        if (rows[i] < 0 || rows[i] >= static_cast<int64_t>(s.ngram_rows) * s.ngram_parts) {
            error = "n-gram row " + std::to_string(rows[i]) + " of head " + std::to_string(i) + " is outside the table";
            return false;
        }
        const auto &shard = src.ngrams[static_cast<size_t>(rows[i] / s.ngram_rows)];
        if (shard.length != uint64_t{s.ngram_rows} * part_bytes) {
            error = "an n-gram shard does not have the table's row count";
            return false;
        }
        reads[1 + i] = {shard.file_id, shard.offset + static_cast<uint64_t>(rows[i] % s.ngram_rows) * part_bytes,
                        static_cast<uint32_t>(part_bytes), reinterpret_cast<uint8_t *>(ngram) + i * part_bytes};
    }
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
