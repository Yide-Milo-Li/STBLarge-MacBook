// Runs the whole-token host decode over a checkpoint directory and writes its stages to a file,
// for compare_reference.py. The tokens come from a file, one a position from position 0.
//
//   host_decode --ckpt DIR --ids FILE --out FILE [--stages a,b,...] [--from POS] [--at POS,...] [--threads N]
//               [--force FILE --force-from POS [--force-layers N --force-layers-from POS]]
//               [--any-shape] [--eager] [--forward N]
//               [--draft ROUNDS [--routes FILE] [--stream-norm]]
// --draft verifies seven proposals per round after the input, printing
// the positions its first step attends to and the verdict. The stage file
// still covers only the input positions. --stream-norm norms each hidden
// stream on its own before the feedback, as Transformers does.
//
// --force replaces every layer's input by another implementation's stream at the positions the
// file covers: BF16 words [position][layer][streams * hidden], the stream after each layer, for
// positions --force-from onwards. Layer 0 keeps the embedding. Positions outside the file run
// on the decode's own streams.
// --force-layers N replaces, from position --force-layers-from on (default --force-from), only
// the inputs of layers 1 to N: the layers from N on compute from what layer N - 1 of the file
// left. N equal to the number of layers includes the final mixer. It narrows down where a
// changed prediction comes from (compare_reference.py --trace).
// Stages are written from position --from on and at the positions --at lists.
// --any-shape takes the sizes from config.json without requiring those of Qwen4-35B-A3B.
// --eager computes the routed experts' sum and the attention as Transformers' eager
// implementations do (DecodeForms), for a capture made with them.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "metal/compute/benchmark_lock.h"
#include "models/qwen4_moe/metal/model_shape.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"
#include "safetensors.h"

using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::models::qwen4_moe::metal::reference;

namespace {

struct Forced : StepForcing {
    std::vector<uint16_t> words;
    int64_t from = 0, positions = 0;
    int64_t partial_from = 0;  // from here on only the inputs of layers 1 to partial_layers
    int partial_layers = -1;   // -1: all layers
    size_t layers = 0, row = 0;

    const uint16_t *layer_input(int64_t pos, int layer) override {
        if (layer == 0 || pos < from || pos >= from + positions) return nullptr;
        if (partial_layers >= 0 && pos >= partial_from && layer > partial_layers) return nullptr;
        return words.data() + (static_cast<size_t>(pos - from) * layers + static_cast<size_t>(layer - 1)) * row;
    }
};

[[noreturn]] void fail(const std::string &message) {
    std::cerr << "host_decode: " << message << '\n';
    exit(1);
}

std::vector<std::string> split(const std::string &list) {
    std::vector<std::string> out;
    std::stringstream in(list);
    for (std::string item; std::getline(in, item, ',');) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    stbl::metal::BenchmarkLock benchmark_lock;
    if (!benchmark_lock.acquire(stbl::metal::BenchmarkLock::Use::Checkpoint)) return 75;
    std::string ckpt, ids_path, out_path, force_path, routes;
    MtpConfig mtp;
    int rounds = 0;
    std::vector<std::string> stages = {"stream", "router_logits", "routes", "route_weights", "qsa_tokens", "qsa_scores", "logits"};
    std::set<int64_t> at;
    int64_t from = 0, force_from = 0, partial_from = -1;
    int partial_layers = -1;
    unsigned threads = 0, width = 0;
    bool any_shape = false;
    DecodeForms forms;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) fail("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--ckpt") ckpt = value();
        else if (arg == "--ids") ids_path = value();
        else if (arg == "--out") out_path = value();
        else if (arg == "--routes") routes = value();
        else if (arg == "--stream-norm") mtp.norm_per_stream = true;
        else if (arg == "--draft") {
            std::istringstream n(value());
            if (!(n >> rounds) || rounds < 1 || !n.eof()) fail("--draft needs a positive round count");
        }
        else if (arg == "--stages") stages = split(value());
        else if (arg == "--from") from = atoll(value().c_str());
        else if (arg == "--at") {
            for (const auto &item : split(value())) at.insert(atoll(item.c_str()));
        }
        else if (arg == "--threads") threads = static_cast<unsigned>(atoi(value().c_str()));
        else if (arg == "--forward") {
            const auto n = value();
            if (n.size() != 1 || n[0] < '1' || n[0] > '8') fail("--forward takes 1..8");
            width = n[0] - '0';
        }
        else if (arg == "--force") force_path = value();
        else if (arg == "--force-from") force_from = atoll(value().c_str());
        else if (arg == "--force-layers") partial_layers = atoi(value().c_str());
        else if (arg == "--force-layers-from") partial_from = atoll(value().c_str());
        else if (arg == "--any-shape") any_shape = true;
        else if (arg == "--eager") forms.eager_experts = forms.eager_attention = true;
        else fail("unknown argument " + arg);
    }
    if (ckpt.empty() || ids_path.empty() || out_path.empty()) fail("--ckpt, --ids and --out are required");
    if (width && !force_path.empty()) fail("--forward does not take forced layer inputs");
    if (rounds && !force_path.empty()) fail("--draft does not take forced layer inputs");
    if (!rounds && !routes.empty()) fail("--routes needs --draft");
    if (!rounds && mtp.norm_per_stream) fail("--stream-norm needs --draft");
    if ((partial_layers >= 0 || partial_from >= 0) && force_path.empty()) fail("--force-layers needs --force");
    if (partial_from >= 0 && partial_layers < 0) fail("--force-layers-from needs --force-layers");

    CkptMeta meta;
    std::string err;
    if (!meta.open(ckpt, err)) fail(err);
    ModelShape shape;
    stbl::metal::compute::ComputeError shape_err;
    if (!(any_shape ? config_shape(meta, shape, shape_err) : model_shape(meta, shape, shape_err))) fail(shape_err.message);
    if (any_shape) {
        // A small model's table has its own row count: every shard holds as many rows as the first.
        StDir dir;
        if (!dir.open(ckpt, err)) fail(err);
        const std::string name = "model.language_model.layers." + std::to_string(shape.ple_layer) + ".ple.ple_embedding.ngram_embedding.shard_0.weight";
        const StTensor *t = dir.tensor(name);
        if (!t || t->dims.size() != 2 || t->dims[0] != shape.hidden / 16) fail("unexpected n-gram shard " + name);
        shape.ngram_rows = static_cast<uint32_t>(t->dims[1]);
    }

    std::vector<int64_t> ids;
    {
        std::ifstream in(ids_path);
        for (int64_t id; in >> id;) ids.push_back(id);
        if (!in.eof() || ids.empty()) fail("cannot read token ids from " + ids_path);
    }

    Forced forced;
    if (!force_path.empty()) {
        forced.from = force_from;
        forced.layers = shape.qsa.size();
        if (partial_layers > static_cast<int>(forced.layers)) fail("--force-layers is larger than the number of layers");
        forced.partial_layers = partial_layers;
        forced.partial_from = partial_from >= 0 ? partial_from : force_from;
        forced.row = static_cast<size_t>(shape.streams) * shape.hidden;
        std::ifstream in(force_path, std::ios::binary | std::ios::ate);
        const auto bytes = static_cast<size_t>(in.tellg());
        const size_t per_position = forced.layers * forced.row * 2;
        if (!in || bytes == 0 || bytes % per_position != 0) fail("the forced streams are not whole positions: " + force_path);
        forced.positions = static_cast<int64_t>(bytes / per_position);
        forced.words.resize(bytes / 2);
        in.seekg(0);
        in.read(reinterpret_cast<char *>(forced.words.data()), static_cast<std::streamsize>(bytes));
        if (!in) fail("cannot read " + force_path);
    }

    auto weights = open_checkpoint(ckpt, err);
    if (!weights) fail(err);
    HostDecoder decoder;
    if (!decoder.open(shape, *weights, threads, err, forms, rounds ? &mtp : nullptr)) fail(err);
    StageFile file;
    if (!file.open(out_path, stages, err)) fail(err);
    std::ofstream trace;
    uint64_t trace_rows = 0;
    if (!routes.empty()) {
        if (std::ifstream(routes)) fail("route file already exists");
        trace.open(routes);
        if (!trace) fail("cannot open " + routes);
        trace << "STBLDRAFT1 " << shape.qsa.size() << ' ' << shape.experts << '\n';
        decoder.set_route_sink([&](uint32_t group, uint32_t layer, const std::vector<uint32_t> &experts) {
            trace << (group ? "mtp " : "main ") << layer;
            for (auto id : experts) trace << ' ' << id;
            trace << '\n';
            ++trace_rows;
        });
    }
    StepResult result;
    for (size_t pos = 0; pos < ids.size();) {
        StageSink *sink = static_cast<int64_t>(pos) >= from || at.count(static_cast<int64_t>(pos)) ? &file : nullptr;
        if (width) {
            size_t n = 1;
            while (n < width && pos + n < ids.size() &&
                   (static_cast<int64_t>(pos + n) >= from || at.count(pos + n)) == bool(sink)) ++n;
            std::vector<StepResult> rows;
            if (!decoder.forward(ids.data() + pos, n, rows, sink, err)) fail(err);
            result.next = rows.back().next;
            for (size_t j = 0; j < n; ++j)
                printf("position %zu token %lld next %d\n", pos + j, static_cast<long long>(ids[pos + j]), rows[j].next);
            pos += n;
            continue;
        }
        if (!decoder.step(ids[pos], result, sink, err, force_path.empty() ? nullptr : &forced)) fail(err);
        printf("position %zu token %lld next %d\n", pos, static_cast<long long>(ids[pos]), result.next);
        fflush(stdout);
        ++pos;
    }
    if (!file.close()) fail("cannot write " + out_path);
    for (int i = 0; i < rounds; ++i) {
        // Only the first step selects. The later ones append their own position to its choice.
        struct Anchor : StageSink {
            int64_t first = -1;
            void stage(int64_t pos, int, const char *name, StageType, const void *data, size_t count) override {
                if (strcmp(name, "qsa_tokens") || (first >= 0 && pos != first)) return;
                first = pos;
                printf("anchor %lld attends", static_cast<long long>(pos));
                for (size_t j = 0; j < count; ++j) printf(" %d", static_cast<const int32_t *>(data)[j]);
                printf("\n");
            }
        } anchor;
        std::vector<DraftPrediction> drafts;
        if (!decoder.draft(result.next, 7, drafts, err, nullptr, &anchor)) fail(err);
        std::vector<int64_t> block{result.next};
        printf("round %d token %d", i, result.next);
        for (auto p : drafts) {
            block.push_back(p.token);
            printf(" draft %d margin %.9g", p.token, p.margin);
        }
        std::vector<StepResult> rows;
        if (!decoder.forward(block.data(), block.size(), rows, nullptr, err)) fail(err);
        size_t keep = 1;
        while (keep < block.size() && rows[keep - 1].next == block[keep]) ++keep;
        if (!decoder.rollback(keep, err)) fail(err);
        result.next = rows[keep - 1].next;
        printf(" accepted %zu next %d\n", keep - 1, result.next);
    }
    if (trace.is_open()) {
        trace << "end " << trace_rows << '\n';
        trace.close();
        if (!trace) fail("cannot write " + routes);
    }
    // Say which positions were forced: a file shorter than the token IDs leaves the rest free.
    std::string forcing;
    if (!force_path.empty()) {
        const int64_t first = std::max<int64_t>(forced.from, 0);
        const int64_t last = std::min<int64_t>(forced.from + forced.positions, static_cast<int64_t>(ids.size())) - 1;
        if (last < first) {
            forcing = ", no position in the forced file's range";
        } else {
            forcing = ", layer inputs forced at positions " + std::to_string(first) + " to " + std::to_string(last);
            if (partial_layers >= 0 && forced.partial_from <= last) {
                forcing += " (from position " + std::to_string(std::max(forced.partial_from, first)) + " only layers 1 to " +
                           std::to_string(partial_layers) + ")";
            }
            if (first > 0 || last + 1 < static_cast<int64_t>(ids.size())) forcing += ", the other positions free";
        }
    }
    printf("PASS %zu positions, %zu layers%s%s\n", ids.size(), shape.qsa.size(), forcing.c_str(), forms.eager_experts ? ", eager forms" : "");
    return 0;
}
