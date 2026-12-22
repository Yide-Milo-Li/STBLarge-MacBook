// The verify cost table's host side (core/verify_table.cu measures it for stbl_verify_table): its shape from the measured
// forwards, its entry in <state dir>/verify.json and the entry's key. Host code only (no CUDA, no engine types): the engine and
// the CPU test (stbl/test_verify_table.py) include it.
#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

namespace stblvt {

constexpr int kWidths = 8;    // a verify forward's positions, 1 .. kMaxPos (core/engine_types.h)
constexpr int kReps = 5;      // counted passes over the widths, after one that is not counted (the first reads cold)
constexpr int kPrompt = 512;  // tokens prefilled before the passes (fewer when the context is short)
constexpr int kVersion = 2;   // the measuring method's version: an entry of another one is measured again (2: shape's fit)

// Tokens the passes take after the prompt: every forward feeds new text.
constexpr int pass_tokens() { return (kReps + 1) * kWidths * (kWidths + 1) / 2; }

// The table (ms[w - 1]: w positions) from the counted forwards (sec[w - 1]: their seconds at w positions): per width the
// median, the mean of the middle two of an even count, then the closest non-decreasing sequence to those medians in least
// squares (pool adjacent violators: a width measured below a narrower one is averaged with it, each width weighing the same), so
// that verifying more positions never costs less and a width measured low does not lift the wider ones to the narrower one's.
inline std::vector<double> shape(const std::vector<std::vector<double>> &sec) {
    std::vector<double> ms;
    for (std::vector<double> v : sec) {
        std::sort(v.begin(), v.end());
        const size_t h = v.size() / 2;
        ms.push_back(v.empty() ? 0.0 : (v.size() % 2 ? v[h] : (v[h - 1] + v[h]) / 2) * 1e3);
    }
    std::vector<std::pair<double, int>> pool;  // (mean, widths) of the blocks so far
    for (double x : ms) {
        pool.push_back({x, 1});
        while (pool.size() > 1 && pool[pool.size() - 2].first > pool.back().first) {
            const auto b = pool.back();
            pool.pop_back();
            auto &a = pool.back();
            a.first = (a.first * a.second + b.first * b.second) / (a.second + b.second), a.second += b.second;
        }
    }
    size_t i = 0;
    for (const auto &[mean, n] : pool)
        for (int j = 0; j < n; j++) ms[i++] = mean;
    return ms;
}

// The least-squares straight line through the table ms (kWidths values): from the measured values alone, for any model. A width's
// milliseconds carry what the few texts it was measured on read (other experts, the drive), which moves single steps; the line
// averages that out. ms never falls (shape, parse), so neither does the line; ms itself when the line is not > 0 at 1 position.
inline std::vector<double> straight(const std::vector<double> &ms) {
    const int n = kWidths;
    const double mid = (n - 1) / 2.0;
    double mean = 0, sxy = 0, sxx = 0;
    for (int i = 0; i < n; i++) mean += ms[i] / n, sxy += (i - mid) * ms[i], sxx += (i - mid) * (i - mid);
    std::vector<double> v;
    for (int i = 0; i < n; i++) v.push_back(mean + sxy / sxx * (i - mid));
    return v[0] > 0 ? v : ms;
}

// The key: the machine (core/calib.cu calib_key: host | drive | GPU), the model (its recipe, its checkpoint directory) and the
// engine library (its file's crc32c and bytes); quotes, backslashes and line ends left out (it is a JSON key).
inline std::string key(const std::string &machine, const std::string &recipe, const std::string &ckpt, uint32_t lib_crc, uint64_t lib_bytes) {
    char lib[64];
    snprintf(lib, sizeof lib, "lib %08x %llu", lib_crc, (unsigned long long)lib_bytes);
    std::string k = machine + " | " + recipe + " " + ckpt + " | " + lib;
    k.erase(std::remove_if(k.begin(), k.end(), [](char ch) { return ch == '"' || ch == '\\' || ch == '\n' || ch == '\r'; }), k.end());
    return k;
}

// verify.json's entry of key, one line: "key": {"verify_ms": [8 values], "measured_s": .., "prompt": .., "verify_version": ..}.
inline std::string line(const std::string &key, const std::vector<double> &ms, double measured_s, int prompt) {
    std::string v;
    char x[32];
    for (size_t i = 0; i < ms.size(); i++) {
        snprintf(x, sizeof x, "%s%.3f", i ? ", " : "", ms[i]);
        v += x;
    }
    char tail[128];
    snprintf(tail, sizeof tail, "], \"measured_s\": %.1f, \"prompt\": %d, \"verify_version\": %d}", measured_s, prompt, kVersion);
    return "\"" + key + "\": {\"verify_ms\": [" + v + tail;
}

// A line's key ("" when the line holds no entry).
inline std::string key_of(const std::string &ln) {
    const size_t a = ln.find('"'), b = a == std::string::npos ? a : ln.find('"', a + 1);
    if (b == std::string::npos || ln.find('{', b) == std::string::npos) return "";
    return ln.substr(a + 1, b - a - 1);
}

// A line's table: true when it is an entry of this kVersion with kWidths values, each > 0 and none below the one before.
inline bool parse(const std::string &ln, std::string &key, std::vector<double> &ms) {
    key = key_of(ln);
    const size_t at = ln.find("\"verify_ms\": ["), ver = ln.find("\"verify_version\": ");
    if (key.empty() || at == std::string::npos || ver == std::string::npos || atoi(ln.c_str() + ver + 18) != kVersion) return false;
    ms.clear();
    const char *p = ln.c_str() + at + 14;
    for (int i = 0; i < kWidths; i++) {
        char *end = nullptr;
        const double v = strtod(p, &end);
        if (end == p || !(v > 0) || (i && v < ms.back())) return false;
        ms.push_back(v);
        p = end;
        while (*p == ',' || *p == ' ') p++;
    }
    return *p == ']';
}

// verify.json's text with the entry of key set to `entry` (a line()), every other entry kept as it was.
inline std::string merged(const std::string &text, const std::string &key, const std::string &entry) {
    std::vector<std::string> keep;
    std::istringstream in(text);
    for (std::string ln; std::getline(in, ln);) {
        const std::string k = key_of(ln);
        if (k.empty() || k == key) continue;
        while (!ln.empty() && (ln.back() == ',' || ln.back() == ' ' || ln.back() == '\r')) ln.pop_back();
        keep.push_back(ln);
    }
    keep.push_back(entry);
    std::string out = "{\n";
    for (size_t i = 0; i < keep.size(); i++) out += keep[i] + (i + 1 < keep.size() ? ",\n" : "\n");
    return out + "}\n";
}

}  // namespace stblvt
