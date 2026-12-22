#pragma once

// The strings of the cache tools' JSON reports.

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <string>

namespace stbl::metal::cache {

// The length of the well-formed UTF-8 sequence that starts at s[i] (RFC 3629: no overlong form,
// no surrogate, nothing past U+10FFFF), or 0 if none does.
inline size_t utf8_length(const std::string &s, size_t i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) return 1;
    size_t n = 0;
    uint32_t cp = 0, least = 0;
    if (c >= 0xc2 && c <= 0xdf) n = 2, cp = c & 0x1f, least = 0x80;
    else if (c >= 0xe0 && c <= 0xef) n = 3, cp = c & 0x0f, least = 0x800;
    else if (c >= 0xf0 && c <= 0xf4) n = 4, cp = c & 0x07, least = 0x10000;
    else return 0;
    if (s.size() - i < n) return 0;
    for (size_t k = 1; k < n; ++k) {
        const unsigned char d = static_cast<unsigned char>(s[i + k]);
        if ((d & 0xc0) != 0x80) return 0;
        cp = cp << 6 | (d & 0x3f);
    }
    if (cp < least || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) return 0;
    return n;
}

// A JSON string. A trace's strings are bytes, and JSON text is UTF-8: a byte that does not start a
// well-formed UTF-8 sequence is written as U+FFFD.
inline std::string quote(const std::string &s) {
    std::string out = "\"";
    for (size_t i = 0; i < s.size();) {
        const char c = s[i];
        const unsigned char u = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
            ++i;
        } else if (u < 0x20) {
            char buf[8];
            snprintf(buf, sizeof buf, "\\u%04x", u);
            out += buf;
            ++i;
        } else if (const size_t n = utf8_length(s, i)) {
            out.append(s, i, n);
            i += n;
        } else {
            out += "\\ufffd";
            ++i;
        }
    }
    return out + "\"";
}

}  // namespace stbl::metal::cache
