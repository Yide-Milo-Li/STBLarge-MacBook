#include "safetensors.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <functional>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {

// Just enough JSON for the index and the shard headers: objects, arrays, strings, unsigned integers.
struct Json {
    const char *p, *end;
    void ws() {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    }
    void expect(char ch) {
        ws();
        if (p >= end || *p != ch) throw std::runtime_error(std::string("JSON: expected ") + ch);
        p++;
    }
    bool peek(char ch) {
        ws();
        return p < end && *p == ch;
    }
    std::string str() {
        expect('"');
        std::string s;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) p++;
            s += *p++;
        }
        expect('"');
        return s;
    }
    uint64_t num() {
        ws();
        uint64_t v = 0;
        if (p >= end || *p < '0' || *p > '9') throw std::runtime_error("JSON: expected a number");
        while (p < end && *p >= '0' && *p <= '9') v = v * 10 + (uint64_t)(*p++ - '0');
        return v;
    }
    std::vector<uint64_t> nums() {
        std::vector<uint64_t> v;
        expect('[');
        while (!peek(']')) {
            v.push_back(num());
            if (peek(',')) p++;
        }
        p++;
        return v;
    }
    void skip() {  // any value
        ws();
        if (peek('"')) { str(); return; }
        if (peek('{') || peek('[')) {
            const char close = *p == '{' ? '}' : ']';
            p++;
            while (!peek(close)) {
                if (close == '}') { str(); expect(':'); }
                skip();
                if (peek(',')) p++;
            }
            p++;
            return;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']') p++;  // number, true, false, null
    }
    bool number(std::string &s) {  // a number's text as written, or false (not a number: nothing read)
        ws();
        if (p >= end || (*p != '-' && (*p < '0' || *p > '9'))) return false;
        const char *b = p;
        while (p < end && (strchr("+-.eE", *p) || (*p >= '0' && *p <= '9'))) p++;
        s.assign(b, p);
        return true;
    }
    // a number (0: its text as written), a string (1) or a boolean (2: "1" / "0") in s; -1: anything else, nothing read
    int scalar(std::string &s) {
        ws();
        if (number(s)) return 0;
        if (peek('"')) return s = str(), 1;
        if (end - p >= 4 && !strncmp(p, "true", 4)) return p += 4, s = "1", 2;
        if (end - p >= 5 && !strncmp(p, "false", 5)) return p += 5, s = "0", 2;
        return -1;
    }
    // a config value CkptMeta keeps: a scalar, or a list of scalars of one kind (their texts in v) -> true; anything else
    // (null, objects, nested or mixed lists) -> false, read past
    bool scalars(std::vector<std::string> &v) {
        v.clear();
        std::string s;
        if (scalar(s) >= 0) {
            v.push_back(s);
            return true;
        }
        if (!peek('[')) {
            skip();
            return false;
        }
        p++;
        bool all = true;
        int kind = -1;
        while (!peek(']')) {
            const int k = scalar(s);
            if (k < 0) skip(), all = false;
            else v.push_back(s), all &= kind < 0 || k == kind, kind = k;
            if (peek(',')) p++;
        }
        p++;
        return all;
    }
    template <class F> void object(F &&f) {  // f(key) reads the value
        expect('{');
        while (!peek('}')) {
            const std::string k = str();
            expect(':');
            f(k);
            if (peek(',')) p++;
        }
        p++;
    }
};

uint32_t dtype_id(const std::string &d) {
    if (d == "F32") return DT_F32;
    if (d == "BF16") return DT_BF16;
    if (d == "I8") return DT_I8;
    if (d == "F8_E4M3") return DT_F8_E4M3;
    if (d == "F8_E8M0") return DT_F8_E8M0;
    return ~0u;  // other dtypes (not used by the engine)
}

uint64_t elem_bytes(uint32_t t) { return t == DT_F32 ? 4 : t == DT_BF16 ? 2 : 1; }

uint64_t whole(const std::string &key, const std::string &v) {
    char *e;
    const unsigned long long x = strtoull(v.c_str(), &e, 10);
    if (v.empty() || v[0] == '-' || *e) throw std::runtime_error("config: " + key + " = " + v + " is not a whole number");
    return x;
}

}  // namespace

std::vector<uint8_t> slurp(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint8_t> v;
    uint8_t buf[1 << 16];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) v.insert(v.end(), buf, buf + n);
    fclose(f);
    return v;
}

// NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
#include "ckpt_native.h"  // Mistral native checkpoints (params.json, no config.json)

// SHA-256 (FIPS 180-4) as lowercase hex: names the tokenizer.json an Engram layout file was made from (as sha256sum prints it).
std::string sha256_hex(const std::vector<uint8_t> &data) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
        0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
        0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
        0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    const auto block = [&](const uint8_t *in) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t)in[4 * i] << 24 | (uint32_t)in[4 * i + 1] << 16 | (uint32_t)in[4 * i + 2] << 8 | in[4 * i + 3];
        for (int i = 16; i < 64; i++)
            w[i] = w[i - 16] + (rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] +
                   (rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10));
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
        for (int i = 0; i < 64; i++) {
            const uint32_t t1 = k + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            k = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += k;
    };
    const size_t n = data.size(), full = n / 64 * 64;
    for (size_t i = 0; i < full; i += 64) block(data.data() + i);
    uint8_t tail[128] = {};
    memcpy(tail, data.data() + full, n - full);
    tail[n - full] = 0x80;
    const size_t len = n - full + 9 <= 64 ? 64 : 128;
    for (int i = 0; i < 8; i++) tail[len - 1 - i] = (uint8_t)((uint64_t)n * 8 >> (8 * i));
    for (size_t i = 0; i < len; i += 64) block(tail + i);
    char hex[65];
    for (int i = 0; i < 8; i++) snprintf(hex + 8 * i, 9, "%08x", h[i]);
    return hex;
}

std::string lib_dir() {
    Dl_info info;
    if (!dladdr((void *)&lib_dir, &info) || !info.dli_fname) throw std::runtime_error("cannot locate libstbl.so");
    const std::string lib = info.dli_fname;
    return lib.find('/') == std::string::npos ? "." : lib.substr(0, lib.rfind('/'));
}

bool StDir::open(const std::string &dir, std::string &err) {
    try {
        std::vector<char> idx;
        {
            // NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
            FILE *f = fopen(native_index(dir).c_str(), "rb");
            if (!f) throw std::runtime_error("cannot open " + dir + "/model.safetensors.index.json");
            char buf[1 << 16];
            for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) idx.insert(idx.end(), buf, buf + n);
            fclose(f);
        }
        std::set<std::string> shards;
        Json j{idx.data(), idx.data() + idx.size()};
        j.object([&](const std::string &k) {
            if (k != "weight_map") return j.skip();
            j.object([&](const std::string &) { shards.insert(j.str()); });
        });
        if (shards.empty()) throw std::runtime_error("empty weight_map in " + dir);
        for (const std::string &s : shards) {
            const int sh = (int)paths.size();
            paths.push_back(dir + "/" + s);
            const int d = ::open(paths.back().c_str(), O_RDONLY);
            if (d < 0) throw std::runtime_error("cannot open " + paths.back());
            fd.push_back(d);
            struct stat st;
            fstat(d, &st);
            size.push_back((uint64_t)st.st_size);
            void *m = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, d, 0);
            if (m == MAP_FAILED) throw std::runtime_error("mmap failed: " + paths.back());
            map.push_back((const uint8_t *)m);
            uint64_t hlen;
            if (size[sh] < 8) throw std::runtime_error("short shard " + paths.back());
            memcpy(&hlen, map[sh], 8);
            if (8 + hlen > size[sh]) throw std::runtime_error("bad header length in " + paths.back());
            Json h{(const char *)map[sh] + 8, (const char *)map[sh] + 8 + hlen};
            h.object([&](const std::string &name) {
                if (name == "__metadata__") return h.skip();
                std::string dtype;
                std::vector<uint64_t> shape, offs;
                h.object([&](const std::string &k) {
                    if (k == "dtype") dtype = h.str();
                    else if (k == "shape") shape = h.nums();
                    else if (k == "data_offsets") offs = h.nums();
                    else h.skip();
                });
                StTensor t;
                t.type = dtype_id(dtype);
                t.is_i64 = dtype == "I64";
                t.dims.assign(shape.rbegin(), shape.rend());
                t.shard = sh;
                if (offs.size() != 2 || offs[1] < offs[0]) throw std::runtime_error("bad data_offsets for " + name);
                t.offset = 8 + hlen + offs[0];
                t.nbytes = offs[1] - offs[0];
                if (t.offset + t.nbytes > size[sh]) throw std::runtime_error("tensor " + name + " past end of file");
                uint64_t n = 1;
                for (uint64_t x : shape) n *= x;
                if (t.type != ~0u && n * elem_bytes(t.type) != t.nbytes) throw std::runtime_error("size mismatch for " + name);
                tensors[name] = t;
            });
        }
        return true;
    } catch (const std::exception &e) {
        err = e.what();
        return false;
    }
}

void StDir::add_file(const std::string &path) {
    const int sh = (int)paths.size();
    const int d = ::open(path.c_str(), O_RDONLY);
    if (d < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (fstat(d, &st) != 0 || st.st_size < 8) {
        close(d);
        throw std::runtime_error("short safetensors file " + path);
    }
    void *mp = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, d, 0);
    if (mp == MAP_FAILED) {
        close(d);
        throw std::runtime_error("mmap failed: " + path);
    }
    paths.push_back(path), fd.push_back(d), size.push_back((uint64_t)st.st_size), map.push_back((const uint8_t *)mp);
    uint64_t hlen;
    memcpy(&hlen, map[sh], 8);
    if (8 + hlen > size[sh]) throw std::runtime_error("bad header length in " + path);
    std::map<std::string, StTensor> add;
    Json h{(const char *)map[sh] + 8, (const char *)map[sh] + 8 + hlen};
    h.object([&](const std::string &name) {
        if (name == "__metadata__") return h.skip();
        std::string dtype;
        std::vector<uint64_t> shape, offs;
        h.object([&](const std::string &k) {
            if (k == "dtype") dtype = h.str();
            else if (k == "shape") shape = h.nums();
            else if (k == "data_offsets") offs = h.nums();
            else h.skip();
        });
        StTensor t;
        t.type = dtype_id(dtype);
        t.is_i64 = dtype == "I64";
        t.dims.assign(shape.rbegin(), shape.rend());
        t.shard = sh;
        if (offs.size() != 2 || offs[1] < offs[0]) throw std::runtime_error("bad data_offsets for " + name);
        t.offset = 8 + hlen + offs[0];
        t.nbytes = offs[1] - offs[0];
        if (t.offset + t.nbytes > size[sh]) throw std::runtime_error("tensor " + name + " past end of file");
        uint64_t n = 1;
        for (uint64_t x : shape) n *= x;
        if (t.type != ~0u && n * elem_bytes(t.type) != t.nbytes) throw std::runtime_error("size mismatch for " + name);
        if (tensors.count(name)) throw std::runtime_error(path + ": tensor " + name + " already in the checkpoint");
        add[name] = t;
    });
    tensors.insert(add.begin(), add.end());
}

StDir::~StDir() {
    for (size_t i = 0; i < map.size(); i++) munmap((void *)map[i], size[i]);
    for (int d : fd) close(d);
}

const StTensor *StDir::tensor(const std::string &name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

bool CkptMeta::open(const std::string &dir, std::string &err) {
    try {
        // config.json's text_config, flattened: an object's members as key.member (DeepSeek-V4.1: rope_scaling.*), the values
        // Json::scalars keeps; the recipe adds its own records after (Recipe::meta). A config without text_config (a text-only
        // checkpoint) is read the same way from its top level.
        // NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
        if (native_ckpt(dir)) {  // params.json in place of config.json: its top level, flattened the same way
            add_json(dir + "/params.json", "", "");
            return true;
        }
        const std::vector<uint8_t> cfg = slurp(dir + "/config.json");
        Json j{(const char *)cfg.data(), (const char *)cfg.data() + cfg.size()};
        std::vector<std::string> v;
        std::function<void(const std::string &)> value = [&](const std::string &key) {
            if (j.peek('{')) return j.object([&](const std::string &sub) { value(key + "." + sub); });
            if (j.scalars(v)) kv[key] = v;
            else kv.erase(key);
        };
        bool text = false;
        j.object([&](const std::string &top) {
            if (top != "text_config") return j.skip();
            text = true;
            j.object(value);
        });
        if (!text) {
            j.p = (const char *)cfg.data();
            j.object(value);
        }
        return true;
    } catch (const std::exception &e) {
        err = e.what();
        return false;
    }
}

void CkptMeta::add_json(const std::string &path, const std::string &member, const std::string &prefix) {
    const std::vector<uint8_t> text = slurp(path);
    Json j{(const char *)text.data(), (const char *)text.data() + text.size()};
    std::function<void(const std::string &)> value = [&](const std::string &key) {
        if (j.peek('{')) return j.object([&](const std::string &sub) { value(key.empty() ? sub : key + "." + sub); });
        std::vector<std::string> v;
        bool ok = true;
        std::function<void()> item = [&] {
            if (!j.peek('[')) {
                std::string s;
                if (j.scalar(s) >= 0) v.push_back(s);
                else j.skip(), ok = false;
                return;
            }
            j.p++;
            while (!j.peek(']')) {
                item();
                if (j.peek(',')) j.p++;
            }
            j.p++;
        };
        item();
        if (ok) kv[prefix + key] = v;
    };
    if (member.empty()) return value("");
    j.object([&](const std::string &top) {
        if (top != member) return j.skip();
        value("");
    });
}

void CkptMeta::dump() const {
    const char *d = getenv("STBL_META_DUMP");
    if (!d || !d[0]) return;
    FILE *f = fopen(d, "w");
    if (!f) throw std::runtime_error(std::string("cannot write ") + d);
    for (const auto &[key, vals] : kv) {
        fputs(key.c_str(), f);
        for (const std::string &t : vals) fprintf(f, " %s", t.c_str());
        fputc('\n', f);
    }
    fclose(f);
}

uint32_t CkptMeta::u32(const std::string &key) const {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.size() != 1) throw std::runtime_error("config: missing " + key);
    const uint64_t x = whole(key, it->second[0]);
    if (x > UINT32_MAX) throw std::runtime_error("config: " + key + " does not fit 32 bits");
    return (uint32_t)x;
}

float CkptMeta::f32(const std::string &key) const {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.size() != 1) throw std::runtime_error("config: missing " + key);
    char *e;
    const double x = strtod(it->second[0].c_str(), &e);
    if (*e) throw std::runtime_error("config: " + key + " = " + it->second[0] + " is not a number");
    return (float)x;
}

std::vector<uint64_t> CkptMeta::uints(const std::string &key) const {
    auto it = kv.find(key);
    if (it == kv.end()) throw std::runtime_error("config: missing " + key);
    std::vector<uint64_t> v;
    for (const std::string &x : it->second) v.push_back(whole(key, x));
    return v;
}

const std::vector<std::string> &CkptMeta::strs(const std::string &key) const {
    auto it = kv.find(key);
    if (it == kv.end()) throw std::runtime_error("config: missing " + key);
    return it->second;
}

bool ckpt_arch(const std::string &dir, std::string &model_type, std::vector<std::string> &architectures, std::string &err) {
    // NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    if (native_ckpt(dir)) return native_arch(dir, model_type, architectures, err);
    try {
        std::vector<char> text;
        FILE *f = fopen((dir + "/config.json").c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open");
        char buf[1 << 16];
        for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) text.insert(text.end(), buf, buf + n);
        fclose(f);
        model_type.clear(), architectures.clear();
        Json j{text.data(), text.data() + text.size()};
        j.object([&](const std::string &k) {
            if (k == "model_type") {
                model_type = j.str();
            } else if (k == "architectures") {
                j.expect('[');
                while (!j.peek(']')) {
                    architectures.push_back(j.str());
                    if (j.peek(',')) j.p++;
                }
                j.p++;
            } else {
                j.skip();
            }
        });
        return true;
    } catch (const std::exception &e) {
        err = dir + "/config.json: " + e.what();
        return false;
    }
}
