// Run both reducers on the same decoder. Hold the lease width fixed at one
// so that changing the order of warm and cold experts cannot change counts.
#include <iostream>
#include <stdexcept>
#include <tuple>

#include "models/qwen4_moe/metal/layer_prefill.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "models/qwen4_moe/metal/prefill_reduce.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace weights = stbl::metal::weights;

namespace stbl::models::qwen4_moe::metal {
struct DecoderFaultTest {
    static bool retained(const Qwen4Decoder &d) { return d.uncertain_prefill_.valid(); }
};
}  // namespace stbl::models::qwen4_moe::metal

namespace {

constexpr char flag[] = "STBL_METAL_PREFILL_FUSED_REDUCE";
constexpr char coalesce[] = "STBL_METAL_PREFILL_COALESCE_REDUCE";
constexpr uint64_t budget = 64ull << 20;
using Image = std::vector<uint8_t>;

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

template <class F>
void refused(F call, const std::string &why) {
    try {
        call();
    } catch (const std::exception &e) {
        require(std::string(e.what()).find(why) != std::string::npos, e.what());
        return;
    }
    throw std::runtime_error("missing refusal for " + why);
}

Image save(Qwen4Decoder &d) {
    Image image(d.state_size());
    require(d.save_state(image.data(), image.size()) == image.size(), "short session image");
    return image;
}

void check(Qwen4Decoder &d, ExpertStream &stream, bool mtp) {
    const auto &s = d.shape();
    std::vector<int> tokens(513);
    for (size_t j = 0; j < tokens.size(); ++j) tokens[j] = (13 * j + 7) % s.vocab;
    const auto initial = save(d);
    std::string why;
    for (bool packed : {false, true}) {
        for (bool pipeline : {false, true}) {
            require(!setenv("STBL_METAL_PREFILL_BATCH_SWIGLU", packed ? "1" : "0", 1) &&
                    !setenv("STBL_METAL_PREFILL_PIPELINE", pipeline ? "1" : "0", 1), "setting prefill options");
            const bool multi = !packed && !pipeline && !mtp;
            const uint32_t n = multi ? 145 : packed && pipeline ? (mtp ? 65 : 64) : 9;
            // The four-rank fixture fits 72 unpacked positions in 4 MiB.
            // Each full span ends in eight rows. The last span has just one.
            const uint64_t limit = multi ? (s.top_k == 8 ? 6ull : 4ull) << 20 : budget;
            const uint32_t spans = multi ? 3 : 1, chunks = multi ? 5 : (n + 63) / 64;
            require(!setenv("STBL_METAL_PREFILL_DIRECT_SPAN", pipeline ? "1" : "0", 1), "setting span option");
            const auto run = [&](bool fused, const char *group, DecodeTokenReport &report, uint32_t submissions) {
                require(!setenv(flag, fused ? "1" : "01", 1) &&
                        !(group ? setenv(coalesce, group, 1) : unsetenv(coalesce)), "setting reduction options");
                d.load_state(initial.data(), initial.size());
                // Expert waits name the next layer. After the first lease,
                // only reduction waits still name the current layer.
                uint32_t routed = UINT32_MAX, reductions = 0;
                d.set_commit_hook([&](auto, uint32_t layer, auto, const auto &) { routed = layer; });
                d.set_wait_fault([&](auto, uint32_t layer) {
                    if (layer == routed) ++reductions;
                    return true;
                });
                int next = -1;
                require(layer_prefill(d, tokens.data(), n, limit, next, report, pipeline ? 2 : 1), "unexpected fallback");
                d.set_wait_fault({});
                d.set_commit_hook({});
                require(d.position() == n && report.span_capacity == (multi ? 72 : n) &&
                        report.prefill_spans == spans, "wrong span");
                require(reductions == submissions * s.qsa.size(), "wrong reduction wait count");
                const auto logits = [&] { return std::vector<uint16_t>(d.logits(), d.logits() + s.vocab); };
                const auto last = logits();
                const auto image = save(d);
                const auto advance = [&] {
                    DecodeTokenReport step;
                    int32_t prediction;
                    require(d.step(next, prediction, step, why), why);
                    return std::make_tuple(prediction, logits(), save(d));
                };
                const auto continuation = advance();
                d.load_state(image.data(), image.size());
                require(save(d) == image && advance() == continuation, "restore changed the continuation");
                return std::make_tuple(next, last, image, continuation);
            };
            DecodeTokenReport a, b, c;
            const auto control = run(false, "1", a, chunks);
            require(run(true, multi ? nullptr : "01", b, chunks) == control, "fused reduction changed logits, state or continuation");
            require(run(true, "1", c, spans) == control, "coalescing changed logits, state or continuation");
            if (n == 65) {
                auto broken = std::get<2>(control);
                broken[broken.size() / 2] ^= 1;
                const auto before = save(d);
                refused([&] { d.load_state(broken.data(), broken.size()); }, "CRC32C mismatch");
                require(save(d) == before, "corrupt prompt state changed the continuation");
            }
            require(a.batches == b.batches && a.span_bytes == b.span_bytes &&
                    a.dispatches == b.dispatches + s.qsa.size() * (2 * n - chunks),
                    "expected one reduction dispatch per 64 rows or tail, unchanged submissions and span");
            require(b.batches == c.batches + s.qsa.size() * (chunks - spans) &&
                    b.dispatches == c.dispatches && b.span_bytes == c.span_bytes, "wrong coalesced submission or span");
            std::cout << "PASS rows=" << n << " packed=" << packed << " pipeline=" << pipeline << " mtp=" << mtp
                      << " fused dispatches=" << chunks * s.qsa.size() << " submissions=" << chunks * s.qsa.size()
                      << " -> " << spans * s.qsa.size() << std::endl;
        }
    }

    // After layer zero's first leased projection all further expert waits
    // name layer one. The next layer-zero waits are the reductions. Lose the
    // second, which holds only the row beyond a full group of eight dispatches.
    d.restart();
    bool routed = false;
    uint32_t reductions = 0, batches = 0, dispatches = 0;
    int next = -1;
    DecodeTokenReport report;
    d.set_commit_hook([&](auto, auto, auto, const auto &) { routed = true; });
    d.set_wait_fault([&](auto, uint32_t layer) {
        if (!routed || layer != 0) return true;
        // The report does not include the submission being waited for yet.
        batches = report.batches - batches;
        dispatches = report.dispatches - dispatches;
        return ++reductions < 2;
    });
    require(!layer_prefill(d, tokens.data(), 513, 1, next, report, 2) && !routed && save(d) == initial,
            "insufficient budget consumed a prompt");
    refused([&] { layer_prefill(d, tokens.data(), 513, budget, next, report, 2); }, "completion was not reported");
    require(report.span_capacity == 513 && reductions == 2 && batches == 1 && dispatches == 8,
            "expected 512 rows in one submission of eight dispatches before the tail");
    require(routed && !d.position() && d.history().empty() && DecoderFaultTest::retained(d) &&
            !stream.cache().stats().quarantined_slots, "lost reduction completion released the span or held a lease");
    refused([&] { d.restart(); }, "not reported");
    refused([&] { d.load_state(initial.data(), initial.size()); }, "not reported");
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc == 5, "expected kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT");
    std::string dir = argv[4], why;
    ComputeError err;
    std::unique_ptr<Dispatcher> device;
    const auto open = [&] {
        if (!Dispatcher::create(argv[1], "", device, err) || !load_decode_libraries(*device, argv[2], argv[3], err) ||
            !load_forward_libraries(*device, argv[2], argv[3], true, err)) throw std::runtime_error(err.format());
    };
    require(!unsetenv(flag) && !setenv(coalesce, "1", 1), "requesting coalescing without fusion");
    open();
    require(device->library_sha256(kPrefillReduceLibrary).empty(), "default loaded the optional library");
    require(!setenv(flag, "1", 1), "setting reduction flag");
    open();
    require(!device->library_sha256(kPrefillReduceLibrary).empty(), "missing requested reduction library");
    std::unique_ptr<weights::WeightStore> store;
    weights::Error we;
    if (!weights::WeightStore::open(dir, {dir + ".f11", dir + ".f11res"}, weights::qwen4_moe_registry_spec(), store, we))
        throw std::runtime_error(we.format());
    CkptMeta meta;
    ModelShape s;
    require(meta.open(dir, why), why);
    if (!config_shape(meta, s, err)) throw std::runtime_error(err.format());
    s.ngram_rows = 64;
    for (bool mtp : {false, true}) {
        ExpertStreamConfig cfg;
        cfg.shape = {int32_t(s.hidden), int32_t(s.inter), s.experts, s.top_k};
        cfg.forward_width = kForwardWidth;
        cfg.capacity = (2 * kForwardWidth + 1) * s.top_k;
        cfg.include_mtp = mtp;
        cfg.sample_store = false;
        std::unique_ptr<ExpertStream> stream;
        require(ExpertStream::open(*device, *store, cfg, stream, why), why);
        DecodeWeights staged;
        if (!stage_decode_fixture(*device, *store, s, staged, err)) throw std::runtime_error(err.format());
        Qwen4DecoderConfig options;
        options.context = 520;
        std::unique_ptr<Qwen4Decoder> decoder;
        require(Qwen4Decoder::open(*device, *store, *stream, std::move(staged), options, decoder, why), why);
        if (mtp) decoder->attach_mtp(std::make_unique<MtpDecoder>(*decoder, *store, reference::MtpConfig{}), false);
        check(*decoder, *stream, mtp);
    }
    std::cout << "PASS fused reduction parity, dispatches and lost completions\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
