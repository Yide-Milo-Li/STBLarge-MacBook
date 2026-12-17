#pragma once

// Strict RFC 8259 JSON parser in pure C++17 for selection reports and manifests.
// Rejects non-JSON constants (NaN/Infinity), duplicate object keys, malformed numbers,
// unescaped control characters, invalid surrogates, excessive nesting, and trailing data.

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace stbl::metal::compute::json_strict {

struct JsonValue {
    enum class Type : uint8_t {
        kNull = 0,
        kBool = 1,
        kNumber = 2,
        kString = 3,
        kArray = 4,
        kObject = 5,
    };

    Type type = Type::kNull;
    bool bool_val = false;
    bool is_int = false;
    bool is_u64 = false;
    int64_t i64_val = 0;
    uint64_t u64_val = 0;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    bool is_null() const { return type == Type::kNull; }
    bool is_bool() const { return type == Type::kBool; }
    bool is_number() const { return type == Type::kNumber; }
    bool is_string() const { return type == Type::kString; }
    bool is_array() const { return type == Type::kArray; }
    bool is_object() const { return type == Type::kObject; }

    const JsonValue *find(const std::string &key) const {
        if (type != Type::kObject) return nullptr;
        auto it = obj_val.find(key);
        return it == obj_val.end() ? nullptr : &it->second;
    }

    bool get_string(std::string &out) const {
        if (type != Type::kString) return false;
        out = str_val;
        return true;
    }

    bool get_bool(bool &out) const {
        if (type != Type::kBool) return false;
        out = bool_val;
        return true;
    }

    bool get_u64(uint64_t &out) const {
        if (type != Type::kNumber || !is_u64) return false;
        out = u64_val;
        return true;
    }

    bool get_i64(int64_t &out) const {
        if (type != Type::kNumber || !is_int) return false;
        out = i64_val;
        return true;
    }

    bool get_f64(double &out) const {
        if (type != Type::kNumber || !std::isfinite(num_val)) return false;
        out = num_val;
        return true;
    }
};

namespace detail {

// Validate literal bytes as well as escaped code points. UTF-8 excludes
// surrogate code points, overlong sequences and values above U+10FFFF.
inline bool valid_utf8(const std::string &text) {
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = text[i++];
        if (c < 0x80) continue;
        if (c < 0xc2 || c > 0xf4) return false;
        const unsigned count = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        if (text.size() - i < count) return false;
        const unsigned char next = text[i];
        if ((c == 0xe0 && next < 0xa0) || (c == 0xed && next > 0x9f) ||
            (c == 0xf0 && next < 0x90) || (c == 0xf4 && next > 0x8f)) return false;
        for (unsigned k = 0; k < count; ++k) {
            if ((text[i++] & 0xc0) != 0x80) return false;
        }
    }
    return true;
}

class StrictJsonParser {
public:
    StrictJsonParser(const char *data, size_t len) : p_(data), end_(data + len) {}

    bool parse_root(JsonValue &out, std::string &err) {
        if (!parse_value(0, out, err)) return false;
        skip_ws();
        if (p_ != end_) {
            err = "unexpected trailing data after JSON root";
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 64;
    const char *p_;
    const char *end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) {
            ++p_;
        }
    }

    bool consume(char want, std::string &err) {
        skip_ws();
        if (p_ >= end_ || *p_ != want) {
            err = std::string("expected '") + want + "'";
            return false;
        }
        ++p_;
        return true;
    }

    bool consume_literal(const char *lit, size_t n, std::string &err) {
        if (static_cast<size_t>(end_ - p_) < n || memcmp(p_, lit, n) != 0) {
            err = std::string("expected literal ") + lit;
            return false;
        }
        p_ += n;
        return true;
    }

    bool parse_hex4(uint32_t &out, std::string &err) {
        if (static_cast<size_t>(end_ - p_) < 4) {
            err = "truncated unicode escape in JSON string";
            return false;
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = p_[i];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = 10u + static_cast<uint32_t>(c - 'a');
            else if (c >= 'A' && c <= 'F') d = 10u + static_cast<uint32_t>(c - 'A');
            else {
                err = "invalid hex digit in JSON unicode escape";
                return false;
            }
            v = (v << 4) | d;
        }
        p_ += 4;
        out = v;
        return true;
    }

    static void append_utf8(uint32_t cp, std::string &out) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_string(std::string &out, std::string &err) {
        skip_ws();
        if (!consume('"', err)) return false;
        out.clear();
        while (p_ < end_ && *p_ != '"') {
            const unsigned char ch = static_cast<unsigned char>(*p_);
            if (ch < 0x20u) {
                err = "unescaped control character in JSON string";
                return false;
            }
            if (ch != '\\') {
                out.push_back(static_cast<char>(ch));
                ++p_;
                continue;
            }
            ++p_;
            if (p_ >= end_) {
                err = "unterminated escape in JSON string";
                return false;
            }
            const char esc = *p_++;
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp, err)) return false;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (static_cast<size_t>(end_ - p_) < 2 || p_[0] != '\\' || p_[1] != 'u') {
                            err = "unpaired high surrogate in JSON string";
                            return false;
                        }
                        p_ += 2;
                        uint32_t low = 0;
                        if (!parse_hex4(low, err)) return false;
                        if (low < 0xDC00u || low > 0xDFFFu) {
                            err = "invalid low surrogate in JSON string";
                            return false;
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        err = "unpaired low surrogate in JSON string";
                        return false;
                    }
                    append_utf8(cp, out);
                    break;
                }
                default:
                    err = "invalid JSON escape sequence";
                    return false;
            }
        }
        return consume('"', err);
    }

    bool parse_number(JsonValue &out, std::string &err) {
        const char *start = p_;
        bool neg = false;
        if (p_ < end_ && *p_ == '-') {
            neg = true;
            ++p_;
        }
        if (p_ >= end_) {
            err = "invalid JSON number";
            return false;
        }
        const char *digits_start = p_;
        if (*p_ == '0') {
            ++p_;
            if (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
                err = "leading zero in JSON number";
                return false;
            }
        } else if (*p_ >= '1' && *p_ <= '9') {
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        } else {
            err = "invalid JSON number";
            return false;
        }
        const char *digits_end = p_;
        bool has_frac = false;
        bool has_exp = false;
        if (p_ < end_ && *p_ == '.') {
            has_frac = true;
            ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                err = "expected digits after decimal point in JSON number";
                return false;
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            has_exp = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                err = "expected exponent digits in JSON number";
                return false;
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }

        const std::string token(start, static_cast<size_t>(p_ - start));
        errno = 0;
        char *end_ptr = nullptr;
        const double dv = std::strtod(token.c_str(), &end_ptr);
        if (end_ptr != token.c_str() + token.size() || !std::isfinite(dv)) {
            err = "JSON number overflows IEEE-754 double";
            return false;
        }

        out = JsonValue{};
        out.type = JsonValue::Type::kNumber;
        out.num_val = dv;

        if (!has_frac && !has_exp) {
            uint64_t mag = 0;
            bool u64_ok = true;
            for (const char *d = digits_start; d < digits_end; ++d) {
                const uint64_t digit = static_cast<uint64_t>(*d - '0');
                if (mag > (UINT64_MAX - digit) / 10ull) {
                    u64_ok = false;
                    break;
                }
                mag = mag * 10ull + digit;
            }
            if (u64_ok) {
                if (!neg) {
                    out.is_u64 = true;
                    out.u64_val = mag;
                    if (mag <= static_cast<uint64_t>(INT64_MAX)) {
                        out.is_int = true;
                        out.i64_val = static_cast<int64_t>(mag);
                    }
                } else {
                    const uint64_t min_abs = static_cast<uint64_t>(INT64_MAX) + 1ull;
                    if (mag == 0) {
                        out.is_int = true;
                        out.i64_val = 0;
                    } else if (mag < min_abs) {
                        out.is_int = true;
                        out.i64_val = -static_cast<int64_t>(mag);
                    } else if (mag == min_abs) {
                        out.is_int = true;
                        out.i64_val = INT64_MIN;
                    }
                }
            }
        }
        return true;
    }

    bool parse_value(int depth, JsonValue &out, std::string &err) {
        if (depth > kMaxDepth) {
            err = "JSON nesting exceeds maximum depth";
            return false;
        }
        skip_ws();
        if (p_ >= end_) {
            err = "unexpected end of JSON";
            return false;
        }
        const char ch = *p_;
        if (ch == '"') {
            out = JsonValue{};
            out.type = JsonValue::Type::kString;
            return parse_string(out.str_val, err);
        }
        if (ch == '{') {
            out = JsonValue{};
            out.type = JsonValue::Type::kObject;
            ++p_;
            skip_ws();
            if (p_ < end_ && *p_ == '}') {
                ++p_;
                return true;
            }
            for (;;) {
                std::string key;
                if (!parse_string(key, err)) return false;
                if (out.obj_val.find(key) != out.obj_val.end()) {
                    err = "duplicate JSON object key";
                    return false;
                }
                if (!consume(':', err)) return false;
                JsonValue val;
                if (!parse_value(depth + 1, val, err)) return false;
                out.obj_val.emplace(std::move(key), std::move(val));
                skip_ws();
                if (p_ < end_ && *p_ == ',') {
                    ++p_;
                    continue;
                }
                return consume('}', err);
            }
        }
        if (ch == '[') {
            out = JsonValue{};
            out.type = JsonValue::Type::kArray;
            ++p_;
            skip_ws();
            if (p_ < end_ && *p_ == ']') {
                ++p_;
                return true;
            }
            for (;;) {
                JsonValue elem;
                if (!parse_value(depth + 1, elem, err)) return false;
                out.arr_val.push_back(std::move(elem));
                skip_ws();
                if (p_ < end_ && *p_ == ',') {
                    ++p_;
                    continue;
                }
                return consume(']', err);
            }
        }
        if (ch == 't') {
            if (!consume_literal("true", 4, err)) return false;
            out = JsonValue{};
            out.type = JsonValue::Type::kBool;
            out.bool_val = true;
            return true;
        }
        if (ch == 'f') {
            if (!consume_literal("false", 5, err)) return false;
            out = JsonValue{};
            out.type = JsonValue::Type::kBool;
            out.bool_val = false;
            return true;
        }
        if (ch == 'n') {
            if (!consume_literal("null", 4, err)) return false;
            out = JsonValue{};
            out.type = JsonValue::Type::kNull;
            return true;
        }
        return parse_number(out, err);
    }
};

}  // namespace detail

inline bool parse(const std::string &text, JsonValue &out, std::string &err) {
    out = JsonValue{};
    err.clear();
    if (!detail::valid_utf8(text)) {
        err = "invalid UTF-8 in JSON";
        return false;
    }
    detail::StrictJsonParser parser(text.data(), text.size());
    return parser.parse_root(out, err);
}

}  // namespace stbl::metal::compute::json_strict
