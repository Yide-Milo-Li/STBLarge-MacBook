// Compare real Forward submissions with the optional library absent and present.
// Each pass owns its dispatcher, slot cache and decoder. Only one model is live.
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "metal/compute/benchmark_lock.h"
#include "models/qwen4_moe/metal/decoder.h"
#include "models/qwen4_moe/metal/f11_policy.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace weights = stbl::metal::weights;

namespace {

void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

struct Block {
    uint32_t dispatches, batches, repeats = 0;
    std::vector<uint8_t> bits;

    void append(const void *data, size_t bytes) {
        const auto *p = static_cast<const uint8_t *>(data);
        bits.insert(bits.end(), p, p + bytes);
    }
};

Block capture(const Qwen4Decoder &d, uint32_t width, const int32_t *next, const DecodeTokenReport &report) {
    Block block{report.dispatches, report.batches, 0, {}};
    const auto &s = d.shape();
    const auto &layout = d.layout();
    const auto &m = layout.moe;
    const auto *work = static_cast<const uint8_t *>(d.work().contents());
    block.append(next, width * sizeof(*next));
    block.append(d.logits(), size_t{width} * s.vocab * 2);
    for (uint32_t layer = 0; layer < layout.layers.size(); ++layer) {
        const auto &a = layout.layers[layer];
        std::vector<unsigned> uses(s.experts);
        for (uint32_t j = 0; j < width; ++j) {
            const auto &row = d.routes(layer, j);
            for (uint32_t rank = 0; rank < s.top_k; ++rank)
                if (uses.at(row.expert_ids[rank])++) ++block.repeats;
            block.append(row.expert_ids, s.top_k * sizeof(uint32_t));
            block.append(row.weights, s.top_k * sizeof(float));
            // Every byte in routed scratch is live, including the FP32 traces
            // and ranked BF16 weighted terms when tracing is enabled.
            const auto *moe = work + a.moe + j * m.total_bytes;
            block.append(moe + m.routed, m.routed_layout.total_bytes);
            block.append(moe + m.routed_sum_bf16, s.hidden * 2);
            block.append(work + a.moe_out + size_t{j} * s.hidden * 2, s.hidden * 2);
        }
    }
    return block;
}

struct Pass {
    std::vector<Block> blocks;
    std::vector<uint8_t> state;
};

void compare(const Pass &control, const Pass &candidate) {
    require(control.blocks.size() == candidate.blocks.size(), "block count changed");
    uint32_t saved = 0;
    for (size_t i = 0; i < control.blocks.size(); ++i) {
        const auto &a = control.blocks[i], &b = candidate.blocks[i];
        const auto at = " at block " + std::to_string(i);
        require(a.bits == b.bits, "routed intermediates, routes, outputs or logits differ" + at);
        require(a.batches == b.batches, "submission count changed" + at);
        // Every repeated use must remove one gate/up and one down dispatch.
        require(a.dispatches == b.dispatches + 2 * a.repeats, "missing or extra grouped dispatch" + at);
        saved += a.dispatches - b.dispatches;
    }
    require(saved > 0, "no expert repeated in these IDs, cannot verify grouped execution");
    require(control.state == candidate.state, "folded state differs");
    std::cout << "PASS identical bits, " << saved << " fewer projection dispatches\n";
}

Pass run(char **argv, const int64_t *ids, bool candidate, uint32_t bench_width, uint32_t capacity, bool fixture) {
    const char *option = "STBL_METAL_F11_COLUMNS";
    require(setenv(option, candidate ? "1" : "0", 1) == 0, "cannot set A/B mode");
    ComputeError err;
    std::unique_ptr<Dispatcher> disp;
    if (!Dispatcher::create(argv[1], "", disp, err) || !load_decode_libraries(*disp, argv[2], argv[3], err) ||
        !load_forward_libraries(*disp, argv[2], argv[3], false, err)) throw std::runtime_error(err.format());
    require(!disp->library_sha256(Dispatcher::kF11ColumnsLibrary).empty() == candidate, "wrong library set");

    const std::string dir = argv[4];
    std::string why;
    weights::Error we;
    std::unique_ptr<weights::WeightStore> store;
    const auto spec = fixture ? weights::qwen4_moe_registry_spec() : weights::qwen4_moe_production_spec();
    if (!weights::WeightStore::open(dir, {dir + ".f11", dir + ".f11res"}, spec, store, we))
        throw std::runtime_error(we.format());
    DecodeWeights staged;
    if (fixture) {
        CkptMeta meta;
        ModelShape shape;
        StDir files;
        require(meta.open(dir, why) && files.open(dir, why), why);
        if (!config_shape(meta, shape, err)) throw std::runtime_error(err.format());
        const auto *shard = files.tensor("model.language_model.layers." + std::to_string(shape.ple_layer) +
                                         ".ple.ple_embedding.ngram_embedding.shard_0.weight");
        require(shard && shard->dims.size() == 2, "unexpected fixture n-gram shard");
        shape.ngram_rows = static_cast<uint32_t>(shard->dims[1]);
        if (!stage_decode_fixture(*disp, *store, shape, staged, err)) throw std::runtime_error(err.format());
    } else if (!stage_decode_weights(*disp, *store, staged, err)) throw std::runtime_error(err.format());

    const auto &s = staged.shape;
    MoeSublayerRequest probe;
    probe.shape.routed = {static_cast<int32_t>(s.hidden), static_cast<int32_t>(s.inter), s.experts, s.top_k};
    probe.shape.shared_inter = static_cast<int32_t>(s.shared_inter);
    F11Policy::selected(*disp).bind(probe);
    ExpertStreamConfig sc;
    sc.shape = probe.shape.routed;
    sc.capacity = capacity;
    sc.forward_width = kForwardWidth;
    sc.sample_store = false;
    std::unique_ptr<ExpertStream> stream;
    require(ExpertStream::open(*disp, *store, sc, stream, why), why);
    Qwen4DecoderConfig config;
    config.context = 64;
    config.gate_up_variant = probe.gate_up_variant;
    config.down_variant = probe.down_variant;
    if (!bench_width) config.moe_trace = kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated;
    std::unique_ptr<Qwen4Decoder> d;
    require(Qwen4Decoder::open(*disp, *store, *stream, std::move(staged), config, d, why), why);
    require(setenv(option, candidate ? "0" : "1", 1) == 0, "cannot change environment after open");

    Pass pass;
    int32_t next[kForwardWidth];
    DecodeTokenReport report;
    if (bench_width) {
        // B always decodes four values at once. An unqualified device or shape leaves
        // A on the scalar pair, and the times then differ by more than the grouping.
        std::cout << (candidate ? "B" : "A") << " single gate_up " << f11_gemv_variant_name(probe.gate_up_variant)
                  << " down " << f11_gemv_variant_name(probe.down_variant) << '\n';
        for (unsigned round = 0; round <= 3; ++round) {
            d->restart();
            require(d->forward(ids, bench_width, next, report, why), why);
            if (!round) continue;
            // A read from the drive would swamp the dispatches this compares.
            require(!report.demand_misses, std::to_string(report.demand_misses) +
                    " experts missed after the warm-up, raise F11_SLOTS");
            pass.blocks.push_back(capture(*d, bench_width, next, report));
            std::cout << (candidate ? "B" : "A") << " round " << round << " width " << bench_width
                      << " dispatches " << report.dispatches << " misses " << report.demand_misses
                      << " repeated_uses " << pass.blocks.back().repeats;
#ifdef __APPLE__
            std::cout << " wall_us " << report.wall_us << " gpu_us " << report.gpu_us
                      << " encode_us " << report.encode_us << " read_wait_us " << report.read_wait_us;
#endif
            std::cout << '\n';
        }
    } else {
        bool injected = false;
        uint32_t rebuilt = 0;
        for (uint32_t width = 1; width <= kForwardWidth; ++width) {
            if (candidate && width == kForwardWidth) {
                // Rebind a repeated projection before commit. Testing the
                // first slot alone could exercise a singleton by accident.
                d->set_commit_hook([&](uint64_t, uint32_t layer, uint32_t, const std::vector<ReadyExpertSlot> &slots) {
                    std::string failure;
                    require(!d->release_routes(failure), "released a group before completion");
                    if (injected) return;
                    for (const auto &slot : slots) {
                        unsigned uses = 0;
                        for (uint32_t j = 0; j < kForwardWidth; ++j) {
                            const auto &r = d->routes(layer, j);
                            uses += std::count(r.expert_ids, r.expert_ids + r.top_k, slot.expert_id);
                        }
                        if (uses < 2) continue;
                        const auto &w = slot.down;
                        F11KBinding binding{w.weights_slice.offset_bytes, sc.shape.hidden, sc.shape.inter,
                                            w.exception_base, w.exception_length};
                        if (!disp->bind_f11_k_block(const_cast<DeviceBuffer &>(stream->slots()), binding, sc.block_check, err))
                            throw std::runtime_error(err.format());
                        injected = true;
                        return;
                    }
                });
            }
            require(d->forward(ids, width, next, report, why), why);
            rebuilt += report.rebuilt_batches;
            pass.blocks.push_back(capture(*d, width, next, report));
            const auto keep = width == 3 ? 0u : width == 6 ? 2u : width;
            require(d->rollback(keep, why), why);
        }
        require(!candidate || (injected && rebuilt == 1), "expected one retry for a repeated expert");
        d->set_commit_hook({});
    }
    pass.state.resize(d->state_size());
    require(d->save_state(pass.state.data(), pass.state.size()) == pass.state.size(), "incomplete state");
    return pass;
}

// A scalar control stays ungrouped on the device that groups by default, and says so when the
// option asks for the opposite.
void check_scalar_control(char **argv) {
    const char *option = "STBL_METAL_F11_COLUMNS";
    ComputeError err;
    std::unique_ptr<Dispatcher> disp;
    if (!Dispatcher::create(argv[1], "", disp, err) || !load_decode_libraries(*disp, argv[2], argv[3], err))
        throw std::runtime_error(err.format());
    const auto load = [&] { return load_forward_libraries(*disp, argv[2], argv[3], false, err, F11Grouping::kNever); };
    require(setenv(option, "1", 1) == 0, "cannot set the option");
    require(!load() && err.field == "f11_columns" && err.message.find(option) != std::string::npos,
            "the option was not refused for a scalar control");
    require(unsetenv(option) == 0, "cannot clear the option");
    if (!load()) throw std::runtime_error(err.format());
    require(disp->library_sha256(Dispatcher::kF11ColumnsLibrary).empty(), "a scalar control loaded the grouped kernels");
    std::cout << "PASS a scalar control stays ungrouped on " << disp->device_caps().name << '\n';
}

// Without the option, the grouped kernels load exactly where F11Policy qualifies their decoder.
void check_default(char **argv) {
    require(unsetenv("STBL_METAL_F11_COLUMNS") == 0, "cannot clear the option");
    ComputeError err;
    std::unique_ptr<Dispatcher> disp;
    if (!Dispatcher::create(argv[1], "", disp, err) || !load_decode_libraries(*disp, argv[2], argv[3], err) ||
        !load_forward_libraries(*disp, argv[2], argv[3], false, err)) throw std::runtime_error(err.format());
    const bool loaded = !disp->library_sha256(Dispatcher::kF11ColumnsLibrary).empty();
    require(loaded == F11Policy::selected(*disp).qualified(), "wrong default for this device");
    std::cout << "PASS grouped F11 columns are " << (loaded ? "on" : "off") << " by default on " << disp->device_caps().name << '\n';
}

uint32_t number(const char *text) {
    size_t end = 0;
    const auto n = std::stoul(text, &end);
    require(!text[end] && n <= UINT32_MAX, "invalid numeric argument");
    return static_cast<uint32_t>(n);
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc == 8 || (argc == 9 && std::string(argv[8]) == "--fixture"),
            "usage: test_forward_f11_columns kernels dense qwen4 CKPT IDS CAPACITY BENCH_WIDTH [--fixture]");
    const auto capacity = number(argv[6]), width = number(argv[7]);
    require(capacity && (width == 0 || (width >= 2 && width <= kForwardWidth)), "need slots and width 0 or 2..8");
    int64_t ids[kForwardWidth];
    std::ifstream in(argv[5]);
    for (auto &id : ids) require(bool(in >> id), "expected at least eight token IDs");
    using Lock = stbl::metal::BenchmarkLock;
    Lock lock;
    if (!lock.acquire(width ? Lock::Use::Measurement : Lock::Use::Checkpoint)) return 75;
    check_scalar_control(argv);
    check_default(argv);
    const auto pass = [&](bool enabled) { return run(argv, ids, enabled, width, capacity, argc == 9); };
    {
        const auto control = pass(false);
        compare(control, pass(true));
    }
    if (width) {
        const auto candidate = pass(true);
        compare(pass(false), candidate);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
