// The candidate kernels of kernels_bf16_tiles.metal against one projection a column.
//
//   test_bf16_tiles KERNELS DENSE QWEN4 COLUMNS TILES [--ckpt DIR [--any-shape]] [--mock]
//                   [--time [--rounds N] [--json FILE]]
//
// The arguments are kernels.metal, kernels_dense.metal, kernels_qwen4.metal, kernels_columns.metal
// and kernels_bf16_tiles.metal. Every kernel must give the bits of the single projections at every
// width it takes. --ckpt adds one matrix of each shape from the checkpoint.
//
// --time compares GPU times instead and takes the measurement lock. It needs no checkpoint: the
// time does not depend on the words. Each matrix of a batch is one the GPU has not read for about
// 1 GiB, as in a decode, where every matrix is read once a forward. Successive operations are
// dependent, and the arms of a round follow each other so that the clock stays up.

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/compute/benchmark_lock.h"
#include "metal/compute/bf16_tiles.h"
#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/model_shape.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

using Words = std::vector<uint16_t>;
constexpr uint32_t kWidth = 8;

void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}
#define REQUIRE(call) check(call, std::string(#call) + " " + err.format())

std::string shape_name(uint32_t rows, uint32_t k) { return std::to_string(rows) + "x" + std::to_string(k); }

// Weights and inputs whose products cancel exactly: the second half of K repeats the first in
// another order with the opposite sign. What a row gives is its rounding error alone, which
// changes with almost any change of the order of the additions. The products have 16 bits, so
// the weights span 2^20 to make the FP32 sums round at all.
void cancel(Words &w, Words &x, uint32_t rows, uint32_t k, uint64_t seed) {
    const uint32_t half = k / 2;
    std::mt19937_64 random(seed);
    std::vector<uint32_t> to(half);
    std::iota(to.begin(), to.end(), half);
    std::shuffle(to.begin(), to.end(), random);
    for (uint16_t &word : w) word = static_cast<uint16_t>((word & 0x807fu) | (110u + random() % 21) << 7);
    for (uint32_t i = 0; i < half; ++i) {
        for (size_t r = 0; r < rows; ++r) w[r * k + to[i]] = w[r * k + i] ^ 0x8000u;
        for (size_t c = 0; c < x.size() / k; ++c) x[c * k + to[i]] = x[c * k + i];
    }
}

// Zeros of both signs, subnormal words and words whose products leave the normal range.
void plant_edges(Words &v) {
    static const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080, 0x8080, 0x1c80, 0x9c80, 0x2000, 0x0100};
    for (size_t i = 3; i < v.size(); i += 13) v[i] = edge[i / 13 % std::size(edge)];
}

void compare(Dispatcher &d, const std::string &name, const uint16_t *w, const Words &x, uint32_t rows, uint32_t k,
             bool cancelled = false) {
    constexpr size_t guard = 8;  // bytes before the output, which only has to be a multiple of 4
    ComputeError err;
    DeviceBuffer wb, xb, yb, one;
    REQUIRE(d.alloc_shared(uint64_t{rows} * k * 2, wb, err));
    REQUIRE(d.alloc_shared(x.size() * 2, xb, err));
    REQUIRE(d.alloc_shared(uint64_t{rows} * kWidth * 2 + 2 * guard, yb, err));
    REQUIRE(d.alloc_shared(uint64_t{rows} * 2, one, err));
    memcpy(wb.contents(), w, size_t{rows} * k * 2);
    memcpy(xb.contents(), x.data(), x.size() * 2);
    const GemvRowsView v{rows, k, {&wb, 0}, {&xb, 0}, {&yb, guard}, {}};
    GemvTiming timing;
    Words want(size_t{rows} * kWidth);
    for (uint32_t c = 0; c < kWidth; ++c) {
        CommandBatch batch;
        REQUIRE(d.begin_batch(batch, err));
        REQUIRE(encode_projection(d, batch, rows, k, v.weights, {&xb, uint64_t{c} * k * 2}, {&one, 0}, err));
        REQUIRE(d.commit(batch, err));
        REQUIRE(d.wait(batch, timing, err));
        memcpy(want.data() + size_t{c} * rows, one.contents(), size_t{rows} * 2);
    }
    if (cancelled) {
        const size_t zero = std::count_if(want.begin(), want.end(), [](uint16_t y) { return !(y & 0x7fffu); });
        check(zero * 2 < want.size(), name + " " + shape_name(rows, k) + " has no rounding error in " + std::to_string(zero) +
                                           " of " + std::to_string(want.size()) + " outputs");
    }
    for (const auto kind : kBf16TileKinds) {
        for (uint32_t n = 2; n <= kWidth; ++n) {
            if (!bf16_tiles_take(kind, k, n)) continue;
            const std::string label = std::string(bf16_tile_name(kind)) + " " + name + " " + shape_name(rows, k) +
                                      " at width " + std::to_string(n);
            CommandBatch batch;
            memset(yb.contents(), 0xee, yb.bytes());
            REQUIRE(d.begin_batch(batch, err));
            REQUIRE(encode_bf16_tiles(d, batch, kind, v, n, err));
            check(batch.dispatches() == 1, label + " dispatches");
            REQUIRE(d.commit(batch, err));
            REQUIRE(d.wait(batch, timing, err));
            const auto *p = static_cast<const uint8_t *>(yb.contents());
            const size_t end = guard + size_t{n} * rows * 2;
            const auto intact = [](uint8_t b) { return b == 0xee; };
            check(std::all_of(p, p + guard, intact) && std::all_of(p + end, p + yb.bytes(), intact), label + " output bounds");
            for (uint32_t c = 0; c < n; ++c)
                check(!memcmp(p + guard + size_t{c} * rows * 2, want.data() + size_t{c} * rows, size_t{rows} * 2),
                      label + " differs in column " + std::to_string(c));
        }
    }
}

void refusals(const Dispatcher &d) {
    ComputeError err;
    DeviceBuffer w, x, y;
    REQUIRE(d.alloc_shared(1 << 16, w, err));
    REQUIRE(d.alloc_shared(1 << 12, x, err));
    REQUIRE(d.alloc_shared(1 << 12, y, err));
    const GemvRowsView good{16, 256, {&w, 0}, {&x, 0}, {&y, 0}, {}};
    const auto refused = [&](const std::string &what, Bf16TileKind kind, const GemvRowsView &v, uint32_t n, const char *field) {
        CommandBatch batch;
        REQUIRE(d.begin_batch(batch, err));
        check(!encode_bf16_tiles(d, batch, kind, v, n, err) && err.field == field, what + " gave [" + err.field + "]");
    };
    for (const auto kind : kBf16TileKinds) {
        for (const uint32_t n : {0u, 1u, 9u}) refused("width " + std::to_string(n), kind, good, n, "columns");
        auto v = good;
        v.output_f32 = {&y, 0};
        refused("FP32 output", kind, v, 2, "output");
        v = good, v.weights.offset_bytes = 4;
        refused("misaligned weights", kind, v, 2, "weights");
        v = good, v.input.offset_bytes = x.bytes() - 256 * 2;
        refused("short input", kind, v, 2, "buffer");
        v = good, v.output_bf16 = {&x, 256 * 2};
        refused("output over the second input", kind, v, 2, "overlap");
        v = good, v.k = 48;
        refused("k 48", kind, v, 2, "shape");
    }
    refused("five columns without a tile", Bf16TileKind::kLanes, good, 5, "columns");
    auto v = good;
    v.k = 192;
    refused("a partial tile", Bf16TileKind::kTile8, v, 2, "columns");
}

void correctness(Dispatcher &d, const std::string &ckpt, bool any_shape, bool mock) {
    refusals(d);
    uint64_t seed = 400;
    size_t matrices = 0;
    const auto random = [&](size_t n, float scale) { return make_dense_bf16_vec(n, ++seed, scale); };
    // Every k the model has, rows that end inside a group of four, a tile of 8 and one of 16.
    const std::pair<uint32_t, uint32_t> shapes[] = {{1, 2048}, {4, 8192}, {5, 256}, {8, 128}, {13, 512},
                                                    {16, 4096}, {37, 256}, {640, 256}, {40, 2048}, {7, 96}};
    for (const auto &[rows, k] : shapes) {
        auto w = random(size_t{rows} * k, 0.15f), x = random(size_t{kWidth} * k, 1.0f);
        compare(d, "random", w.data(), x, rows, k);
        auto edges = w, inputs = x;
        plant_edges(edges), plant_edges(inputs);
        compare(d, "edges", edges.data(), inputs, rows, k);
        cancel(w, x, rows, k, ++seed);
        compare(d, "cancelling", w.data(), x, rows, k, true);
        matrices += 3;
    }
    // Sums halfway between two BF16 words, with even and odd words below them.
    Words ties(8 * 128), ones(size_t{kWidth} * 128, 0x3f80);
    for (uint32_t r = 0; r < 8; ++r) ties[r * 128] = static_cast<uint16_t>(0x3f80 + r), ties[r * 128 + 1] = 0x3b80;
    compare(d, "ties", ties.data(), ones, 8, 128);
    ++matrices;
    std::cout << "PASS " << matrices << " synthetic matrices against single projections\n";
    if (ckpt.empty()) return;
    ComputeError err;
    CkptMeta meta;
    ModelShape shape;
    std::string why;
    check(meta.open(ckpt, why), why);
    REQUIRE(any_shape ? config_shape(meta, shape, err) : model_shape(meta, shape, err));
    const auto weights = reference::open_checkpoint(ckpt, why);
    check(weights != nullptr, why);
    std::map<std::pair<uint32_t, uint32_t>, std::string> tensors;
    for (const auto &t : decode_tensors(shape))
        if (t.shape.size() == 2 && (t.kind == WeightKind::kResident || t.kind == WeightKind::kRaw))
            tensors.emplace(std::pair{t.shape[0], t.shape[1]}, t.name);
    for (const auto &[dims, name] : tensors) {
        const auto [rows, k] = dims;
        const auto *w = weights->words(name, size_t{rows} * k, why);
        check(w != nullptr, why);
        compare(d, name, w, random(size_t{kWidth} * k, 1.0f), rows, k);
    }
    std::cout << "PASS " << tensors.size() << (mock ? " fixture" : " checkpoint") << " matrices, one of each shape\n";
}

// The sizes model_shape accepts. Which layers have attention does not change the counts.
ModelShape production_shape() {
    ModelShape s;
    s.hidden = 2048, s.vocab = 248320, s.experts = 256, s.top_k = 8, s.inter = s.shared_inter = 512;
    s.streams = 4, s.lowrank = 256, s.key_heads = 16, s.value_heads = 32, s.linear_dim = 128;
    s.heads = 16, s.kv_heads = 2, s.head_dim = 256, s.index_heads = 4, s.index_dim = 128;
    for (int i = 0; i < 40; ++i) s.qsa.push_back(i % 4 == 3);
    return s;
}

struct Shape {
    uint32_t rows, k, uses;  // projections of this shape in one forward
    bool head;
};

std::vector<Shape> forward_shapes(const ModelShape &s) {
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> uses;
    std::vector<Shape> out;
    for (const auto &t : decode_tensors(s)) {
        if (t.shape.size() != 2 || (t.kind != WeightKind::kResident && t.kind != WeightKind::kRaw)) continue;
        if (t.name == "lm_head.weight") {
            out.push_back({t.shape[0], t.shape[1], 1, true});
            continue;
        }
        // The decoder stages the shared expert's gate and up projections as one matrix.
        if (t.name.find("shared_expert.up_proj") != std::string::npos) continue;
        const bool gate = t.name.find("shared_expert.gate_proj") != std::string::npos;
        ++uses[{t.shape[0] * (gate ? 2 : 1), t.shape[1]}];
    }
    for (const auto &[dims, n] : uses) out.insert(out.end() - 1, {dims.first, dims.second, n, false});
    return out;
}

struct Arm {
    std::string name;
    bool (*takes)(uint32_t k, uint32_t columns);
    bool (*encode)(const Dispatcher &, CommandBatch &, const GemvRowsView &, uint32_t, ComputeError &);
};

template <Bf16TileKind Kind>
Arm tile_arm() {
    return {bf16_tile_name(Kind), [](uint32_t k, uint32_t n) { return bf16_tiles_take(Kind, k, n); },
            [](const Dispatcher &d, CommandBatch &b, const GemvRowsView &v, uint32_t n, ComputeError &e) {
                return encode_bf16_tiles(d, b, Kind, v, n, e);
            }};
}

double quantile(const std::vector<double> &sorted, double q) {
    const double at = q * (sorted.size() - 1);
    const size_t i = static_cast<size_t>(at);
    return sorted[i] + (at - i) * (sorted[std::min(i + 1, sorted.size() - 1)] - sorted[i]);
}

void timings(Dispatcher &d, const std::string &ckpt, bool any_shape, bool mock, int rounds, const std::string &json) {
    ComputeError err;
    ModelShape shape = production_shape();
    if (!ckpt.empty()) {
        CkptMeta meta;
        std::string why;
        check(meta.open(ckpt, why), why);
        REQUIRE(any_shape ? config_shape(meta, shape, err) : model_shape(meta, shape, err));
    }
    const auto shapes = forward_shapes(shape);
    // The first two are what the decoder can run today: a dispatch a column on the M5 Pro, the
    // shared read elsewhere.
    const auto always = [](uint32_t, uint32_t) { return true; };
    const std::vector<Arm> arms = {{"separate", always, encode_projection_columns},
                                   {"shared", always, encode_gemv_columns},
                                   tile_arm<Bf16TileKind::kLanes>(),
                                   tile_arm<Bf16TileKind::kTile8>(),
                                   tile_arm<Bf16TileKind::kTile8x2>(),
                                   tile_arm<Bf16TileKind::kTile16>(),
                                   tile_arm<Bf16TileKind::kTile16x2>()};
    uint64_t pool = mock ? 1 << 20 : 1 << 30, inputs = 0, outputs = 0, read = 0;
    for (const auto &s : shapes) {
        read += uint64_t{s.rows} * s.k * 2 * s.uses;
        pool = std::max(pool, uint64_t{s.rows} * s.k * 2);
        inputs = std::max(inputs, uint64_t{kWidth} * s.k * 2);
        outputs = std::max(outputs, uint64_t{kWidth} * s.rows * 2);
    }
    std::cout << "forward shapes " << shapes.size() << ", BF16 weight bytes a position " << read << std::endl;
    DeviceBuffer w, x, y;
    REQUIRE(d.alloc_shared(pool, w, err));
    REQUIRE(d.alloc_shared(inputs, x, err));
    REQUIRE(d.alloc_shared(outputs, y, err));
    // Finite words of both signs between 2^-7 and 2.
    std::mt19937_64 random(7);
    for (const DeviceBuffer *b : {&w, &x}) {
        auto *p = static_cast<uint8_t *>(b->contents());
        for (uint64_t i = 0; i + 8 <= b->bytes(); i += 8) {
            const uint64_t v = (random() & 0x83ff83ff83ff83ffull) | 0x3c003c003c003c00ull;
            memcpy(p + i, &v, 8);
        }
    }

    // One batch of dependent operations over matrices not read recently. Returns its GPU time in
    // microseconds an operation.
    uint64_t next = 0;
    const auto run = [&](const Arm &arm, const Shape &s, uint32_t n) {
        const uint64_t bytes = uint64_t{s.rows} * s.k * 2;
        const uint32_t chain = static_cast<uint32_t>(std::clamp<uint64_t>((32u << 20) / bytes, 1, mock ? 1 : 64));
        CommandBatch batch;
        GemvTiming timing;
        REQUIRE(d.begin_batch(batch, err));
        for (uint32_t i = 0; i < chain; ++i) {
            if (next + bytes > pool) next = 0;
            // All write the same output, so the dispatcher puts a barrier between two of them.
            REQUIRE(arm.encode(d, batch, {s.rows, s.k, {&w, next}, {&x, 0}, {&y, 0}, {}}, n, err));
            next += (bytes + 15) & ~uint64_t{15};
        }
        REQUIRE(d.commit(batch, err));
        REQUIRE(d.wait(batch, timing, err));
        return timing.gpu_seconds * 1e6 / chain;
    };
    for (int i = 0; i < (mock ? 1 : 100); ++i) run(arms[0], shapes[0], kWidth);

    std::ostringstream cells;
    cells << std::fixed << std::setprecision(3);
    std::cout << std::fixed << std::setprecision(2);
    for (uint32_t n = 2; n <= kWidth; ++n) {
        // Milliseconds a forward by arm, then with the fastest arm of every shape. An arm without a
        // kernel for a shape leaves it to separate dispatches.
        std::vector<double> body(arms.size() + 1), head(arms.size() + 1);
        for (const auto &s : shapes) {
            const int count = uint64_t{s.rows} * s.k * 2 > (256u << 20) ? std::max(1, rounds / 4) : rounds;
            std::vector<size_t> active;
            for (size_t a = 0; a < arms.size(); ++a)
                if (arms[a].takes(s.k, n)) active.push_back(a);
            std::vector<std::vector<double>> us(arms.size());
            for (int r = mock ? 0 : -4; r < count; ++r) {
                for (size_t i = 0; i < active.size(); ++i) {
                    const size_t turn = (i + static_cast<size_t>(r + 4)) % active.size();
                    const size_t a = active[r % 2 ? active.size() - 1 - turn : turn];
                    const double t = run(arms[a], s, n);
                    if (r >= 0) us[a].push_back(t);
                }
            }
            std::cout << "timing " << n << " " << shape_name(s.rows, s.k) << " uses " << s.uses;
            size_t best = 0;
            for (const size_t a : active) {
                std::sort(us[a].begin(), us[a].end());
                std::cout << " " << arms[a].name << " " << quantile(us[a], 0.5);
                if (quantile(us[a], 0.5) < quantile(us[best], 0.5)) best = a;
                cells << (cells.tellp() > 0 ? ",\n" : "") << "  [" << n << ", " << s.rows << ", " << s.k << ", " << s.uses << ", "
                      << (s.head ? "true" : "false") << ", \"" << arms[a].name << "\", " << quantile(us[a], 0.1) << ", "
                      << quantile(us[a], 0.5) << ", " << quantile(us[a], 0.9) << "]";
            }
            std::cout << " best " << arms[best].name << "\n";
            for (size_t a = 0; a <= arms.size(); ++a) {
                const size_t from = a == arms.size() ? best : us[a].empty() ? 0 : a;
                (s.head ? head : body)[a] += quantile(us[from], 0.5) * s.uses / 1e3;
            }
        }
        for (const bool with_head : {false, true}) {
            std::cout << "forward " << n << (with_head ? " with head" : " without head");
            for (size_t a = 0; a <= arms.size(); ++a)
                std::cout << " " << (a == arms.size() ? "best" : arms[a].name) << " " << body[a] + (with_head ? head[a] : 0);
            std::cout << "\n";
        }
        std::cout << std::flush;
    }
    if (json.empty()) return;
    std::ofstream out(json);
    out << "{\n\"format\": \"bf16-tiles-v1\",\n\"device\": \"" << d.device_caps().name << "\",\n\"simulated\": "
        << (mock ? "true" : "false") << ",\n\"tiles_sha256\": \"" << d.library_sha256(kBf16TilesLibrary)
        << "\",\n\"columns_sha256\": \"" << d.library_sha256(kColumnsLibrary) << "\",\n\"rounds\": " << rounds
        << ",\n\"columns\": [\"width\", \"rows\", \"k\", \"uses\", \"head\", \"arm\", \"gpu_us_p10\", \"gpu_us_p50\", \"gpu_us_p90\"],"
        << "\n\"cells\": [\n" << cells.str() << "\n]\n}\n";
    out.close();
    check(static_cast<bool>(out), "could not write " + json);
}

}  // namespace

int main(int argc, char **argv) try {
    check(argc >= 6, "expected kernels.metal, kernels_dense.metal, kernels_qwen4.metal, kernels_columns.metal and "
                     "kernels_bf16_tiles.metal");
    bool mock = false, any_shape = false, timed = false;
    int rounds = 48;
    std::string ckpt, json;
    for (int i = 6; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&] {
            check(i + 1 < argc, arg + " needs a value");
            return std::string(argv[++i]);
        };
        if (arg == "--mock") mock = true;
        else if (arg == "--any-shape") any_shape = true;
        else if (arg == "--ckpt") ckpt = value();
        else if (arg == "--time") timed = true;
        else if (arg == "--rounds") rounds = std::stoi(value());
        else if (arg == "--json") json = value();
        else throw std::runtime_error("unknown argument " + arg);
    }
    check(rounds > 0 && (timed || json.empty()), "--rounds takes a positive number and --json goes with --time");
    using Lock = stbl::metal::BenchmarkLock;
    Lock lock;
    if (!lock.acquire(timed ? Lock::Use::Measurement : Lock::Use::Checkpoint)) return 75;
    ComputeError err;
    std::unique_ptr<Dispatcher> d;
    REQUIRE(Dispatcher::create(argv[1], "", d, err));
    REQUIRE(load_decode_libraries(*d, argv[2], argv[3], err));
    REQUIRE(d->load_library(kColumnsLibrary, argv[4], err));
    REQUIRE(d->load_library(kBf16TilesLibrary, argv[5], err));
    std::cout << "device " << d->device_caps().name << " columns " << d->library_sha256(kColumnsLibrary) << " tiles "
              << d->library_sha256(kBf16TilesLibrary) << "\n";
    if (timed) timings(*d, ckpt, any_shape, mock, rounds, json);
    else correctness(*d, ckpt, any_shape, mock);
    std::cout << (mock ? "PASS CPU mock\n" : "PASS Metal tiles\n");
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << "\n";
    return 1;
}
