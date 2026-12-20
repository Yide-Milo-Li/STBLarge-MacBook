// The C entry points of the Metal engine library (stbl/metal/engine/stbl_api.cpp), as stbl/run.py
// calls them.
//
//   test_api CKPT IDS [--host] [--any-shape]
//
// IDS holds at least 16 token IDs, one a line. The test feeds them three ways (stbl_prefill and
// stbl_step, stbl_step_n, and one stbl_step a token in a second model) and requires the same
// logits and predictions from each. It checks the refusals (a token out of range, a full
// context, a rollback that drops positions, the draft calls), the counters, and the STBL_DUMP
// and STBL_DUMP_ROUTES files against the logits' run. --host also compares every position with
// the whole-token host decode bit for bit, which holds on a CPU stand-in of the dispatcher and
// not on a device. --any-shape takes the shape from the checkpoint's config.json, for the
// stand-in's small model.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/qwen4_moe/metal/model_shape.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"

extern "C" {
struct stbl_model;
stbl_model *stbl_open(const char *path, int ctx, int expert_slots, char *err, int errlen);
void stbl_close(stbl_model *m);
int stbl_step(stbl_model *m, int token, float *logits);
int stbl_step_n(stbl_model *m, const int *tokens, int n, float *logits, int *next);
int stbl_prefill(stbl_model *m, const int *tokens, int n, float *logits);
int stbl_rollback(stbl_model *m, int keep);
int stbl_rollback_path(stbl_model *m, int keep, int leaf, int k, int miss);
int stbl_draft(stbl_model *m, int token, int *ids, float *conf);
int stbl_draft_auto(stbl_model *m, int token, int *ids, float *conf, double a, double s, double draft_s);
int stbl_draft_lazy(const stbl_model *m);
int stbl_draft_leaf(const stbl_model *m, int *depth, int *token);
void stbl_draft_alt(const stbl_model *m, int *alt);
void stbl_draft_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses);
int stbl_vocab(const stbl_model *m);
const char *stbl_error(const stbl_model *m);
void stbl_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses);
int stbl_timing(const stbl_model *m, double *sec, int n);
void stbl_prefetch(const stbl_model *m, uint64_t *out);
void stbl_lookahead(const stbl_model *m, uint64_t *out);
}

using namespace stbl::models::qwen4_moe::metal;
namespace ref = stbl::models::qwen4_moe::metal::reference;

namespace {

void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

bool has(const std::string &text, const std::string &part) { return text.find(part) != std::string::npos; }

float widen(uint16_t word) {
    const uint32_t bits = static_cast<uint32_t>(word) << 16;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

std::vector<uint8_t> file_bytes(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// The streams after every layer and the routes of a host step, as the dumps hold them.
struct HostDump : ref::StageSink {
    std::vector<float> streams;
    std::vector<int32_t> routes;
    void stage(int64_t, int, const char *name, ref::StageType, const void *data, size_t count) override {
        if (!strcmp(name, "stream")) {
            for (size_t i = 0; i < count; ++i) streams.push_back(widen(static_cast<const uint16_t *>(data)[i]));
        } else if (!strcmp(name, "routes")) {
            routes.insert(routes.end(), static_cast<const int32_t *>(data), static_cast<const int32_t *>(data) + count);
        }
    }
};

struct Opened {
    stbl_model *m = nullptr;
    Opened(const std::string &ckpt, int ctx, int slots) {
        char err[512] = "";
        m = stbl_open(ckpt.c_str(), ctx, slots, err, sizeof err);
        check(m != nullptr, std::string("stbl_open: ") + err);
    }
    ~Opened() { stbl_close(m); }
};

}  // namespace

int main(int argc, char **argv) try {
    check(argc >= 3, "expected a checkpoint directory and a file of token IDs");
    const std::string ckpt = argv[1];
    bool with_host = false, any_shape = false;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--host")) with_host = true;
        else if (!strcmp(argv[i], "--any-shape")) any_shape = true;
        else throw std::runtime_error(std::string("unknown argument ") + argv[i]);
    }
    std::vector<int> ids;
    {
        std::ifstream in(argv[2]);
        for (int id; in >> id;) ids.push_back(id);
    }
    const int ctx = 16;
    check(ids.size() >= static_cast<size_t>(ctx), "the test takes 16 token IDs");
    if (any_shape) setenv("STBL_METAL_ANY_SHAPE", "1", 1);

    // What cannot open says why and leaves nothing behind.
    char err[512] = "";
    check(stbl_open((ckpt + ".missing").c_str(), ctx, 0, err, sizeof err) == nullptr && err[0], "a missing checkpoint opened");
    err[0] = 0;
    check(stbl_open(ckpt.c_str(), 0, 0, err, sizeof err) == nullptr && has(err, "context"), "a context of no positions opened");

    setenv("STBL_METAL_PREFETCH_FILL", "bad", 1);
    check(stbl_open(ckpt.c_str(), ctx, 64, err, sizeof err) == nullptr && has(err, "STBL_METAL_PREFETCH_FILL"),
          "invalid prefetch mode accepted");
    unsetenv("STBL_METAL_PREFETCH_FILL");

    char pattern[] = "/tmp/stbl_api.XXXXXX";
    check(mkdtemp(pattern) != nullptr, "mkdtemp");
    const std::string dir = pattern, dump_path = dir + "/streams", routes_path = dir + "/routes";

    // Model A: a prompt of five through stbl_prefill, six single steps, three positions in one
    // stbl_step_n, then steps to the end of the context. Its dumps are kept.
    setenv("STBL_DUMP", dump_path.c_str(), 1);
    setenv("STBL_DUMP_ROUTES", routes_path.c_str(), 1);
    std::vector<std::vector<float>> logits(ctx);
    std::vector<int> next(ctx, -1);
    int vocab = 0;
    uint64_t lookups = 0;
    {
        Opened a(ckpt, ctx, 64);
        stbl_model *m = a.m;
        vocab = stbl_vocab(m);
        check(vocab > 0, "no vocabulary");
        for (auto &row : logits) row.assign(static_cast<size_t>(vocab), -1.0f);

        // A refused token leaves the sequence where it was.
        check(stbl_step(m, vocab, logits[0].data()) == -1 && has(stbl_error(m), "token out of range"), "a token outside the vocabulary was taken");
        check(stbl_step(m, -1, logits[0].data()) == -1, "a negative token was taken");
        check(stbl_step_n(m, ids.data(), 0, nullptr, nullptr) == -1 && has(stbl_error(m), "bad position count"), "no positions were taken");
        check(stbl_step_n(m, ids.data(), ctx + 1, nullptr, nullptr) == -1 && has(stbl_error(m), "context full"), "more positions than the context were taken");

        next[4] = stbl_prefill(m, ids.data(), 5, logits[4].data());
        check(next[4] >= 0, std::string("stbl_prefill: ") + stbl_error(m));
        check(stbl_rollback(m, 5) == 0 && stbl_rollback(m, 4) == -1 && has(stbl_error(m), "cannot drop"), "rollback after a prefill");
        for (int pos = 5; pos < 11; ++pos) {
            next[pos] = stbl_step(m, ids[pos], logits[pos].data());
            check(next[pos] >= 0, std::string("stbl_step: ") + stbl_error(m));
        }
        check(stbl_rollback(m, 1) == 0 && stbl_rollback_path(m, 1, 0, 0, -1) == 0, "a rollback that keeps the step was refused");
        check(stbl_rollback_path(m, 1, 1, 0, -1) == -1, "a kept leaf was taken");
        std::vector<float> three(static_cast<size_t>(3) * vocab);
        check(stbl_step_n(m, ids.data() + 11, 3, three.data(), next.data() + 11) == 0, std::string("stbl_step_n: ") + stbl_error(m));
        for (int j = 0; j < 3; ++j) logits[11 + j].assign(three.begin() + j * vocab, three.begin() + (j + 1) * vocab);
        check(stbl_rollback(m, 3) == 0 && stbl_rollback(m, 2) == -1, "rollback after three positions");
        for (int pos = 14; pos < ctx; ++pos) next[pos] = stbl_step(m, ids[pos], nullptr);  // no logits asked for
        check(next[ctx - 1] >= 0, std::string("stbl_step without logits: ") + stbl_error(m));
        check(stbl_step(m, ids[0], logits[0].data()) == -1 && has(stbl_error(m), "context full"), "a position past the context was taken");

        // No draft head: the calls say so and change nothing.
        int d[8] = {}, depth = 0, leaf = 0;
        float conf[8] = {};
        uint64_t dh = 1, dm = 1;
        check(stbl_draft(m, ids[0], d, conf) == -1 && has(stbl_error(m), "no draft head"), "stbl_draft");
        check(stbl_draft_auto(m, ids[0], d, conf, 0.0, 0.0, 0.0) == -1, "stbl_draft_auto");
        check(stbl_draft_lazy(m) == 0 && stbl_draft_leaf(m, &depth, &leaf) == 0, "stbl_draft_lazy or stbl_draft_leaf");
        stbl_draft_alt(m, d);
        stbl_draft_stats(m, &dh, &dm);
        check(dh == 0 && dm == 0, "stbl_draft_stats");

        uint64_t hits = 0, misses = 0, pf[4] = {9, 9, 9, 9}, la[4] = {9, 9, 9, 9};
        double sec[16] = {};
        stbl_stats(m, &hits, &misses);
        lookups = hits + misses;
        check(misses > 0 && lookups > 0 && lookups % static_cast<uint64_t>(ctx) == 0, "the lookups are not a whole number a position");
        check(stbl_timing(m, sec, 16) == 9 && sec[5] > 0.0 && sec[9] == 0.0, "stbl_timing");
        double two[2] = {-1.0, -1.0};
        check(stbl_timing(m, two, 1) == 9 && two[0] >= 0.0 && two[1] == -1.0, "stbl_timing wrote past its count");
        stbl_prefetch(m, pf);
        stbl_lookahead(m, la);
        for (int i = 0; i < 4; ++i) check(pf[i] == 0 && la[i] == 0, "prefetch counters without prefetch");
    }
    unsetenv("STBL_DUMP");
    unsetenv("STBL_DUMP_ROUTES");

    // Model B: the same tokens in one stbl_step_n give the same logits and predictions.
    std::vector<float> all(static_cast<size_t>(ctx) * vocab);
    std::vector<int> nx(ctx, -1);
    {
        setenv("STBL_METAL_PREFETCH_FILL", "0", 1);
        Opened b(ckpt, ctx, 64);
        check(stbl_step_n(b.m, ids.data(), ctx, all.data(), nx.data()) == 0, std::string("stbl_step_n: ") + stbl_error(b.m));
        for (int pos = 4; pos < ctx; ++pos) {
            check(nx[pos] == next[pos], "the prediction at position " + std::to_string(pos) + " depends on how the tokens were fed");
            if (pos >= 14) continue;
            check(!memcmp(all.data() + static_cast<size_t>(pos) * vocab, logits[pos].data(), static_cast<size_t>(vocab) * 4),
                  "the logits at position " + std::to_string(pos) + " depend on how the tokens were fed");
        }
        uint64_t hits = 0, misses = 0;
        stbl_stats(b.m, &hits, &misses);
        check(hits + misses == lookups, "the two models looked up another number of experts");
    }

    // Enable hints on a fresh model. The setting is captured at open.
    {
        setenv("STBL_METAL_PREFETCH_FILL", "1", 1);
        Opened c(ckpt, ctx, 64);
        unsetenv("STBL_METAL_PREFETCH_FILL");
        std::vector<float> hinted(all.size());
        std::vector<int> tokens(ctx, -1);
        check(stbl_step_n(c.m, ids.data(), ctx, hinted.data(), tokens.data()) == 0, "fill decode");
        check(tokens == nx && !memcmp(hinted.data(), all.data(), all.size() * sizeof(float)),
              "cache fill changed logits or predictions");
        uint64_t hits = 0, misses = 0, pf[4] = {}, la[4] = {};
        stbl_stats(c.m, &hits, &misses);
        stbl_prefetch(c.m, pf);
        stbl_lookahead(c.m, la);
        check(hits + misses == lookups && (any_shape || pf[0] > 0), "missing lookups or fill reads");
        check(pf[1] + pf[2] + pf[3] <= pf[0] && la[0] == pf[0] && la[1] == pf[1] + pf[2] &&
              la[2] >= la[3] && la[3] == la[1], "inconsistent prefetch counters");
    }

    // At the first length eligible to skip unobserved projections, compare
    // against a call that must produce all rows. Include the next decode
    // step to catch changes to the state, history or pending routes.
    {
        constexpr int n = 64;
        const size_t row = static_cast<size_t>(vocab);
        std::vector<int> prompt(n), choices(n, -1);
        for (int i = 0; i < n; ++i) prompt[i] = ids[i % ctx];
        std::vector<float> rows(n * row), reference(row), actual(row);
        int continuation = -1;
        uint64_t hits = 0, misses = 0;
        {
            Opened full(ckpt, n + 1, 512);
            check(stbl_step_n(full.m, prompt.data(), n, rows.data(), choices.data()) == 0, "long stbl_step_n");
            check(!memcmp(rows.data(), all.data(), all.size() * sizeof(float)), "stbl_step_n lost early rows");
            for (int i = 0; i < ctx; ++i) check(choices[i] == nx[i], "stbl_step_n lost early choices");
            continuation = stbl_step(full.m, choices.back(), reference.data());
            check(continuation >= 0, "step after long stbl_step_n");
            stbl_stats(full.m, &hits, &misses);
        }
        Opened prefix(ckpt, n + 1, 512);
        const int last = stbl_prefill(prefix.m, prompt.data(), n, actual.data());
        check(last >= 0 && last == choices.back() && !memcmp(rows.data() + (n - 1) * row, actual.data(), row * sizeof(float)),
              "long prefill changed the final prediction or logits");
        check(stbl_step(prefix.m, last, actual.data()) == continuation && !memcmp(reference.data(), actual.data(), row * sizeof(float)),
              "long prefill changed the next prediction or logits");
        uint64_t found = 0, loaded = 0;
        stbl_stats(prefix.m, &found, &loaded);
        check(hits == found && misses == loaded && found + loaded == (lookups / ctx) * (n + 1),
              "long prefill changed expert lookups");
        std::cout << "PASS 64-token prefill and continuation match all-row decode\n";
    }

    // The dumps: every layer of every position, in order.
    const std::vector<uint8_t> streams = file_bytes(dump_path), routes = file_bytes(routes_path);
    const uint64_t layer_rows = lookups / static_cast<uint64_t>(ctx);  // layers x top_k
    check(routes.size() == lookups * 4, "STBL_DUMP_ROUTES holds " + std::to_string(routes.size()) + " bytes");
    check(!streams.empty() && streams.size() % (static_cast<size_t>(ctx) * 16) == 0, "STBL_DUMP holds " + std::to_string(streams.size()) + " bytes");

    if (with_host) {
        std::string why;
        stbl::metal::compute::ComputeError cerr;
        CkptMeta meta;
        check(meta.open(ckpt, why), why);
        ModelShape s;
        check(any_shape ? config_shape(meta, s, cerr) : model_shape(meta, s, cerr), cerr.format());
        if (any_shape) {
            StDir files;
            check(files.open(ckpt, why), why);
            const StTensor *shard = files.tensor("model.language_model.layers." + std::to_string(s.ple_layer) +
                                                 ".ple.ple_embedding.ngram_embedding.shard_0.weight");
            check(shard && shard->dims.size() == 2, "unexpected n-gram shard");
            s.ngram_rows = static_cast<uint32_t>(shard->dims[1]);
        }
        check(layer_rows == s.qsa.size() * s.top_k, "the lookups a position are not layers x top_k");
        auto source = ref::open_checkpoint(ckpt, why);
        check(source != nullptr, why);
        ref::HostDecoder host;
        check(host.open(s, *source, 0, why), why);
        HostDump want;
        for (int pos = 0; pos < ctx; ++pos) {
            ref::StepResult step;
            check(host.step(ids[pos], step, &want, why), why);
            if (pos < 4) continue;
            check(step.next == next[pos], "position " + std::to_string(pos) + " predicts another token than the host decode");
            if (pos >= 14) continue;
            for (int i = 0; i < vocab; ++i) {
                check(logits[pos][i] == widen(step.logits[i]), "position " + std::to_string(pos) + " has other logits than the host decode");
            }
        }
        check(streams.size() == want.streams.size() * 4 && !memcmp(streams.data(), want.streams.data(), streams.size()),
              "STBL_DUMP is not the host decode's streams");
        check(routes.size() == want.routes.size() * 4 && !memcmp(routes.data(), want.routes.data(), routes.size()),
              "STBL_DUMP_ROUTES is not the host decode's routes");
    }
    unlink(dump_path.c_str());
    unlink(routes_path.c_str());
    rmdir(dir.c_str());
    std::cout << "PASS engine entry points: " << ctx << " positions fed three ways" << (with_host ? ", equal to the host decode" : "") << "\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << "\n";
    return 1;
}
