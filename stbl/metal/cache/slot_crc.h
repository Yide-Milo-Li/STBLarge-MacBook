#pragma once

#include "core/crc32c.h"

namespace stbl::metal::cache {

// Check a complete block. Three independent chains let the reader issue the next
// CRC instruction without waiting for the previous instruction's result.
inline uint32_t slot_crc32c(const uint8_t *p, uint64_t bytes) {
#if defined(__ARM_FEATURE_CRC32) && defined(__aarch64__) && !defined(__AARCH64EB__)
    constexpr unsigned stride = 4096;
    if (bytes < 3 * stride) return stblcrc::crc32c(0, p, bytes);

    // Advance a raw CRC by one stride of zeros. This operation is linear, so
    // each byte's contribution can be tabulated once for all reader threads.
    static const struct Advance {
        uint32_t table[4][256];
        Advance() {
            for (unsigned b = 0; b < 4; ++b) {
                for (uint32_t x = 0; x < 256; ++x) {
                    uint32_t c = x << (8 * b);
                    for (unsigned i = 0; i < stride; i += 8) c = __crc32cd(c, 0);
                    table[b][x] = c;
                }
            }
        }
        uint32_t operator()(uint32_t c) const {
            return table[0][c & 255] ^ table[1][(c >> 8) & 255] ^ table[2][(c >> 16) & 255] ^ table[3][c >> 24];
        }
    } advance;

    uint32_t a = ~0u;
    for (; bytes >= 3 * stride; bytes -= 3 * stride, p += 3 * stride) {
        uint32_t b = 0, c = 0;
        for (unsigned i = 0; i < stride; i += 8) {
            uint64_t x, y, z;
            memcpy(&x, p + i, 8);
            memcpy(&y, p + stride + i, 8);
            memcpy(&z, p + 2 * stride + i, 8);
            a = __crc32cd(a, x);
            b = __crc32cd(b, y);
            c = __crc32cd(c, z);
        }
        // Only the first chain carries the incoming state. Append the two
        // zero-seeded chains in byte order, then let the scalar path finish.
        a = advance(advance(a) ^ b) ^ c;
    }
    return stblcrc::crc32c(~a, p, bytes);
#else
    return stblcrc::crc32c(0, p, bytes);
#endif
}

}  // namespace stbl::metal::cache
