// The verify cost table (stbl.h stbl_verify_table; core/verify_table.h): the seconds of a verify forward of 1 .. kMaxPos
// positions, measured at a model's first run on a machine with an engine library and kept in <state dir>/verify.json (beside
// calib.json). What is used of it is its slope, the milliseconds a further position adds: put in the environment as
// STBL_VERIFY_SLOPE (seconds), where run.py's VerifyCost reads it, as it reads a recipe's STBL_VPRIOR_AS. stbl_open reads a kept
// table (verify_table_open) and measures nothing; another machine, checkpoint directory or library measures again, and so does
// STBL_CALIB=redo (the old table printed beside the new). The measurement feeds the caller's text, a new piece at every
// forward, as decoding does (an input repeated, or one placeholder token, routes the positions to the same experts and prices a
// further position at a third of what decoding pays): kPrompt tokens prefilled, then kReps + 1 passes over the widths
// 1 .. kMaxPos (one up, one down), each forward rolled back to its first position; the first pass is not counted; per width the
// median of the rest, made non-decreasing. Then stbl_reset.
// Last in stbl/model.cu (file scope), so that the code before keeps its place.

#include <dlfcn.h>

#include "core/verify_table.h"

namespace {
static_assert(stblvt::kWidths == kMaxPos, "the verify table has a value per position a forward takes");

// The engine library's file: its crc32c and bytes ({0, 0} when it cannot be read).
std::pair<uint32_t, uint64_t> vt_lib() {
    Dl_info info{};
    if (!dladdr((void *)&stbl_verify_table, &info) || !info.dli_fname) return {0, 0};
    FILE *f = fopen(info.dli_fname, "rb");
    if (!f) return {0, 0};
    std::vector<uint8_t> buf(1 << 20);
    uint32_t crc = 0;
    uint64_t bytes = 0;
    for (size_t k; (k = fread(buf.data(), 1, buf.size(), f)) > 0; bytes += k) crc = stblcrc::crc32c(crc, buf.data(), k);
    const bool whole = !ferror(f);
    fclose(f);
    if (!whole) return {0, 0};
    return {crc, bytes};
}

// verify.json's key of this load (core/verify_table.h key): the checkpoint is the directory its first file really is in (links
// followed: a directory of links to the files, as a Hugging Face snapshot, keys as the files' own directory does). Throws when the
// library's file cannot be read: no table is read or kept then.
std::string vt_key(const stbl_model *m) {
    std::string dir = m->f.paths.empty() ? "?" : m->f.paths[0];
    if (char *r = realpath(dir.c_str(), nullptr)) dir = r, free(r);
    dir = dir.substr(0, dir.find_last_of('/') == std::string::npos ? dir.size() : dir.find_last_of('/'));
    const auto [crc, bytes] = vt_lib();
    if (!bytes) throw std::runtime_error("the engine library's file cannot be read, and the table is kept for one library");
    return stblvt::key(calib_key(m), m->recipe->name(), dir, crc, bytes);
}

bool vt_read(const std::string &path, const std::string &key, std::vector<double> &ms) {
    std::ifstream in(path);
    for (std::string ln; std::getline(in, ln);) {
        std::string k;
        std::vector<double> v;
        if (stblvt::parse(ln, k, v) && k == key) {
            ms = v;
            return true;
        }
    }
    return false;
}

// key's entry into verify.json (the others kept), through a temporary file renamed over it; false when it cannot be written.
bool vt_write(const std::string &path, const std::string &key, const std::string &entry) {
    std::string text;
    {
        std::ifstream in(path);
        std::stringstream ss;
        ss << in.rdbuf();
        text = ss.str();
    }
    for (size_t at = 1; (at = path.find('/', at)) != std::string::npos; at++) mkdir(path.substr(0, at).c_str(), 0777);  // as calib_write
    const std::string tmp = path + ".tmp." + std::to_string(getpid()), out = stblvt::merged(text, key, entry);
    FILE *f = fopen(tmp.c_str(), "w");
    if (!f) return false;
    const bool whole = fwrite(out.data(), 1, out.size(), f) == out.size(), closed = fclose(f) == 0;  // (closed whatever was written)
    const bool ok = whole && closed && rename(tmp.c_str(), path.c_str()) == 0;
    if (!ok) unlink(tmp.c_str());
    return ok;
}

std::string vt_text(const std::vector<double> &ms) {
    std::string s;
    char x[32];
    for (size_t i = 0; i < ms.size(); i++) snprintf(x, sizeof x, "%s%.1f", i ? " " : "", ms[i]), s += x;
    return s;
}

// The table (ms) measured on ids[0 .. n): see the top of this file. Returns the tokens prefilled.
int vt_measure(stbl_model *m, const int *ids, int n, std::vector<double> &ms) {
    constexpr int W = stblvt::kWidths;
    const int prompt = std::min(stblvt::kPrompt, m->ctx - (stblvt::kReps + 1) * W - W);  // each forward keeps one position
    if (prompt < 1)
        throw std::runtime_error("stbl_verify_table: a context of " + std::to_string(m->ctx) + " positions is too short to measure the verify table (" +
                                 std::to_string((stblvt::kReps + 1) * W + W + 1) + " at least)");
    const int need = prompt + stblvt::pass_tokens();
    if (!ids || n < need) throw std::runtime_error("stbl_verify_table: " + std::to_string(need) + " tokens of text needed, " + std::to_string(n) + " given");
    auto ck = [&](int r) {
        if (r < 0) throw std::runtime_error("stbl_verify_table: " + m->err);
    };
    stbl_reset(m);
    ck(stbl_prefill(m, ids, prompt, nullptr));
    std::vector<std::vector<double>> sec(W);
    int at = prompt, next[W];
    for (int rep = 0; rep <= stblvt::kReps; rep++)
        for (int i = 0; i < W; i++) {
            const int w = rep % 2 ? W - i : i + 1;
            const auto t0 = std::chrono::steady_clock::now();
            ck(stbl_step_n(m, ids + at, w, nullptr, next));
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ck(stbl_rollback(m, 1));
            at += w;
            if (rep) sec[w - 1].push_back(s);
        }
    stbl_reset(m);
    ms = stblvt::shape(sec);
    return prompt;
}

// The table in effect: its slope into the environment.
void vt_use(const std::vector<double> &ms, const std::string &from) {
    const double s = stblvt::slope(ms);
    char x[40];
    snprintf(x, sizeof x, "%.17g", s / 1e3);
    setenv("STBL_VERIFY_SLOPE", x, 1);
    fprintf(stderr, "stbl: verify table (%s): %s ms over 1 .. %d positions; a further position is priced at %.3f ms or more\n", from.c_str(),
            vt_text(ms).c_str(), kMaxPos, s);
}

// stbl_open's last step: the table kept for this load, if any, in effect; else STBL_VERIFY_SLOPE unset (it may be another load's).
void verify_table_open(const stbl_model *m) {
    unsetenv("STBL_VERIFY_SLOPE");
    try {
        const std::string path = state_dir() + "/verify.json";
        std::vector<double> ms;
        if (access(path.c_str(), R_OK) == 0 && vt_read(path, vt_key(m), ms)) vt_use(ms, path);
    } catch (const std::exception &e) {
        fprintf(stderr, "stbl: no verify table read (%s)\n", e.what());
    }
}
}  // namespace

extern "C" int stbl_verify_table(stbl_model *m, const int *ids, int n) {
    unsetenv("STBL_VERIFY_SLOPE");
    try {
        const std::string path = state_dir() + "/verify.json", key = vt_key(m);
        std::vector<double> ms, old;
        const bool had = vt_read(path, key, old);
        for (int t = 0; t < 2; t++) {  // measured again, once, when no further position costs more
            const auto t0 = std::chrono::steady_clock::now();
            const int at = t && n / 2 >= stblvt::kPrompt + stblvt::pass_tokens() ? n / 2 : 0;  // on other text when there is enough
            const int prompt = vt_measure(m, ids + at, n - at, ms);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const std::string entry = stblvt::line(key, ms, s, prompt);
            fprintf(stderr, "stbl: verify table measured in %.1f s (%d tokens prefilled, %d passes over 1 .. %d positions after one not counted): %s ms%s%s\n",
                    s, prompt, stblvt::kReps, kMaxPos, vt_text(ms).c_str(), had ? "; was " : "", had ? vt_text(old).c_str() : "");
            std::string k;
            if (!stblvt::parse(entry, k, ms)) continue;  // (from here on the values as kept: a later load has the same slope)
            const bool kept = vt_write(path, key, entry);
            if (!kept) fprintf(stderr, "stbl: cannot write %s (the next load measures the verify table again)\n", path.c_str());
            vt_use(ms, kept ? path : "not kept");
            return 1;
        }
        return 0;
    } catch (const std::exception &e) {
        stbl_reset(m);
        m->err = e.what();
        return -1;
    }
}
