// Runs the whole-token host decode over a checkpoint directory and writes its stages to a file,
// for compare_reference.py. The tokens come from a file, one a position from position 0.
//
//   host_decode --ckpt DIR --ids FILE --out FILE [--stages a,b,...] [--from POS] [--threads N]
//               [--force FILE --force-from POS] [--any-shape] [--eager]
//
// --force replaces every layer's input by another implementation's stream at the positions the
// file covers: BF16 words [position][layer][streams * hidden], the stream after each layer, for
// positions --force-from onwards. Layer 0 keeps the embedding.
// --any-shape takes the sizes from config.json without requiring those of Qwen4-35B-A3B.
// --eager computes the routed experts' sum and the attention as Transformers' eager
// implementations do (DecodeForms), for a capture made with them.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "models/qwen4_moe/metal/model_shape.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"
#include "safetensors.h"

using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::models::qwen4_moe::metal::reference;

namespace {

struct Forced : StepForcing {
    std::vector<uint16_t> words;
    int64_t from = 0, positions = 0;
    size_t layers = 0, row = 0;

    const uint16_t *layer_input(int64_t pos, int layer) override {
        if (layer == 0 || pos < from || pos >= from + positions) return nullptr;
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
    std::string ckpt, ids_path, out_path, force_path;
    std::vector<std::string> stages = {"stream", "router_logits", "routes", "route_weights", "qsa_tokens", "qsa_scores", "logits"};
    int64_t from = 0, force_from = 0;
    unsigned threads = 0;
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
        else if (arg == "--stages") stages = split(value());
        else if (arg == "--from") from = atoll(value().c_str());
        else if (arg == "--threads") threads = static_cast<unsigned>(atoi(value().c_str()));
        else if (arg == "--force") force_path = value();
        else if (arg == "--force-from") force_from = atoll(value().c_str());
        else if (arg == "--any-shape") any_shape = true;
        else if (arg == "--eager") forms.eager_experts = forms.eager_attention = true;
        else fail("unknown argument " + arg);
    }
    if (ckpt.empty() || ids_path.empty() || out_path.empty()) fail("--ckpt, --ids and --out are required");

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
    if (!decoder.open(shape, *weights, threads, err, forms)) fail(err);
    StageFile file;
    if (!file.open(out_path, stages, err)) fail(err);
    StepResult result;
    for (size_t pos = 0; pos < ids.size(); ++pos) {
        StageSink *sink = static_cast<int64_t>(pos) >= from ? &file : nullptr;
        if (!decoder.step(ids[pos], result, sink, err, force_path.empty() ? nullptr : &forced)) fail(err);
        printf("position %zu token %lld next %d\n", pos, static_cast<long long>(ids[pos]), result.next);
        fflush(stdout);
    }
    if (!file.close()) fail("cannot write " + out_path);
    printf("PASS %zu positions, %zu layers%s%s\n", ids.size(), shape.qsa.size(), force_path.empty() ? "" : ", layer inputs forced",
           forms.eager_experts ? ", eager forms" : "");
    return 0;
}
