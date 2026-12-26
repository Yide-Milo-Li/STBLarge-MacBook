#pragma once

// Metal sessions on little-endian hosts. The model owns the order and live
// lengths of its blocks. Never trust offsets or allocation sizes from a file.
#include <stdint.h>
#include <string.h>

#include <stdexcept>
#include <vector>

#include "core/crc32c.h"

namespace stbl::metal::engine {

class SessionState {
public:
    SessionState(uint32_t layout, uint64_t model) : layout_(layout), model_(model) {}

    void add(void *data, size_t bytes) {
        layout_crc_ = stblcrc::crc32c(layout_crc_, &bytes, sizeof bytes);
        if (!bytes) return;
        if (!data || bytes > SIZE_MAX - size_) throw std::runtime_error("invalid state block");
        blocks_.push_back({data, bytes});
        size_ += bytes;
    }

    size_t bytes(size_t positions) const {
        if (positions > (SIZE_MAX - size_) / sizeof(int64_t)) throw std::runtime_error("state too large");
        return size_ + positions * sizeof(int64_t);
    }

    size_t save(const std::vector<int64_t> &history, void *dst, size_t capacity) const {
        const size_t n = bytes(history.size());
        if (!dst || capacity < n) throw std::runtime_error("state buffer too small");
        auto *p = static_cast<uint8_t *>(dst);
        const uint64_t header[] = {magic, layout_ | (uint64_t{layout_crc_} << 32), model_, history.size()};
        memcpy(p, header, sizeof header);
        p += sizeof header;
        if (!history.empty()) memcpy(p, history.data(), history.size() * sizeof(int64_t));
        p += history.size() * sizeof(int64_t);
        for (const auto &block : blocks_) {
            memcpy(p, block.data, block.bytes);
            p += block.bytes;
        }
        const uint32_t crc = stblcrc::crc32c(0, dst, n - sizeof(uint32_t));
        memcpy(p, &crc, sizeof crc);
        return n;
    }

    // Bound the position before deriving any block length. A saved sequence
    // also loads into a different context as long as the live rows fit.
    size_t position(const void *src, size_t len, size_t context) const {
        uint64_t h[4];
        if (!src || len < sizeof h + sizeof(uint32_t)) throw std::runtime_error("state too short");
        memcpy(h, src, sizeof h);
        if (memcmp(h, "STBLSES", 7) == 0) throw std::runtime_error("CUDA session cannot load on Metal");
        if (h[0] != magic || uint32_t(h[1]) != layout_) throw std::runtime_error("unknown Metal state format or layout");
        if (h[2] != model_) throw std::runtime_error("state of another model");
        if (h[3] > context) throw std::runtime_error("state longer than the context");
        if (h[3] > (len - sizeof h - sizeof(uint32_t)) / sizeof(int64_t)) throw std::runtime_error("state too short");
        return h[3];
    }

    void load(const void *src, size_t len, size_t positions, uint32_t vocab, std::vector<int64_t> &history) const {
        if (position(src, len, positions) != positions || bytes(positions) != len)
            throw std::runtime_error("state size mismatch");
        const auto *p = static_cast<const uint8_t *>(src);
        uint32_t layout_crc;
        memcpy(&layout_crc, p + 12, sizeof layout_crc);
        if (layout_crc != layout_crc_) throw std::runtime_error("state layout mismatch");
        uint32_t crc;
        memcpy(&crc, p + len - sizeof crc, sizeof crc);
        if (stblcrc::crc32c(0, src, len - sizeof crc) != crc) throw std::runtime_error("state CRC32C mismatch");
        p += 4 * sizeof(uint64_t);
        std::vector<int64_t> tokens(positions);
        if (positions) memcpy(tokens.data(), p, positions * sizeof(int64_t));
        p += positions * sizeof(int64_t);
        for (int64_t token : tokens)
            if (token < 0 || token >= vocab) throw std::runtime_error("state token outside the vocabulary");

        // No fallible operation follows the first write to the live sequence.
        for (const auto &block : blocks_) {
            memcpy(block.data, p, block.bytes);
            p += block.bytes;
        }
        history.swap(tokens);
    }

private:
    static constexpr uint64_t magic = 0x314c544d4c425453ull;  // STBLMTL1
    struct Block {
        void *data;
        size_t bytes;
    };
    uint64_t layout_, model_;
    uint32_t layout_crc_ = 0;
    size_t size_ = 4 * sizeof(uint64_t) + sizeof(uint32_t);
    std::vector<Block> blocks_;
};

}  // namespace stbl::metal::engine
