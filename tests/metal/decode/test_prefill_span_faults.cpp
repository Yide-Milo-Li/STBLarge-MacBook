// Fail the last span after a complete layer pass has advanced the decoder.
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <tuple>

#include "models/qwen4_moe/metal/layer_prefill.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace weights = stbl::metal::weights;

namespace stbl::models::qwen4_moe::metal {
struct DecoderFaultTest {
    static bool retained(const Qwen4Decoder &d) { return d.uncertain_prefill_.valid(); }
};
}  // namespace stbl::models::qwen4_moe::metal

namespace {

void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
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

void check(Qwen4Decoder &d, ExpertStream &stream) {
    constexpr uint32_t n = 17;
    int tokens[n];
    for (uint32_t i = 0; i < n; ++i) tokens[i] = (7 * i + 1) % d.shape().vocab;
    const auto save = [&] {
        std::vector<uint8_t> image(d.state_size());
        require(d.save_state(image.data(), image.size()) == image.size(), "short save");
        return image;
    };
    const auto initial = save();
    DecodeTokenReport report;
    int next = -1;
    const auto run = [&] {
        require(layer_prefill(d, tokens, n, 4ull << 20, next, report, 2), "unexpected fallback");
        require(report.prefill_spans == 2 && report.span_capacity == 16 && d.position() == n, "wrong schedule");
        // Step before saving. A save could otherwise hide a missing MTP flush.
        const std::vector<uint16_t> logits(d.logits(), d.logits() + d.shape().vocab);
        std::string why;
        int32_t prediction;
        DecodeTokenReport step;
        require(d.step(next, prediction, step, why), why);
        return std::make_tuple(next, logits, prediction, std::vector<uint16_t>(d.logits(), d.logits() + d.shape().vocab), save());
    };
    const auto expected = run();
    d.restart();
    d.set_commit_hook([](uint64_t position, auto, auto, const auto &) {
        if (position == n - 1) throw std::runtime_error("tail commit");
    });
    refused(run, "tail commit");
    require(report.prefill_spans == 1 && !d.position() && d.history().empty(), "partial pass was replayed");
    refused(run, "earlier token");
    d.set_commit_hook({});
    stream.cache().drain();
    for (uint32_t i = 0; i < stream.config().capacity; ++i) {
        const auto slot = stream.cache().slot(i);
        require(!slot.pins && !slot.waiters && !slot.holds, "tail failure leaked a lease");
    }
    d.load_state(initial.data(), initial.size());
    require(run() == expected, "tail failure changed continuation after restore");

    d.restart();
    bool reading = false;
    d.set_commit_hook([&](uint64_t position, auto, auto, const auto &) { reading = position == n - 1; });
    d.set_wait_fault([&](auto, auto) { return !reading; });
    refused(run, "completion was not reported");
    require(report.prefill_spans == 1 && !d.position() && d.history().empty() && DecoderFaultTest::retained(d) &&
            stream.cache().stats().quarantined_slots == 1, "wrong span retention or lease quarantine");
    refused([&] { d.restart(); }, "not reported");
    refused([&] { d.load_state(initial.data(), initial.size()); }, "not reported");
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc == 5, "expected kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT");
    require(!setenv("STBL_METAL_PREFILL_SPAN_CAP", "24", 1) && !setenv("STBL_METAL_PREFILL_SHORT_TAIL", "1", 1) &&
            !setenv("STBL_METAL_PREFILL_PIPELINE", "1", 1) && !setenv("STBL_METAL_PREFILL_BATCH_SWIGLU", "1", 1),
            "setting span options");
    std::string dir = argv[4], why;
    ComputeError err;
    std::unique_ptr<Dispatcher> device;
    if (!Dispatcher::create(argv[1], "", device, err) || !load_decode_libraries(*device, argv[2], argv[3], err) ||
        !load_forward_libraries(*device, argv[2], argv[3], true, err)) throw std::runtime_error(err.format());
    std::unique_ptr<weights::WeightStore> store;
    weights::Error we;
    if (!weights::WeightStore::open(dir, {dir + ".f11", dir + ".f11res"}, weights::qwen4_moe_registry_spec(), store, we))
        throw std::runtime_error(we.format());
    CkptMeta meta;
    ModelShape s;
    require(meta.open(dir, why), why);
    if (!config_shape(meta, s, err)) throw std::runtime_error(err.format());
    s.ngram_rows = 64;  // --write-fixture
    ExpertStreamConfig cfg;
    cfg.shape = {int32_t(s.hidden), int32_t(s.inter), s.experts, s.top_k};
    cfg.forward_width = kForwardWidth;
    cfg.pinned_routes = 2;
    cfg.include_mtp = true;
    cfg.capacity = (2 * kForwardWidth + 1) * s.top_k;
    cfg.sample_store = false;
    std::unique_ptr<ExpertStream> stream;
    require(ExpertStream::open(*device, *store, cfg, stream, why), why);
    DecodeWeights staged;
    if (!stage_decode_fixture(*device, *store, s, staged, err)) throw std::runtime_error(err.format());
    Qwen4DecoderConfig options;
    options.context = 18;
    std::unique_ptr<Qwen4Decoder> d;
    require(Qwen4Decoder::open(*device, *store, *stream, std::move(staged), options, d, why), why);
    d->attach_mtp(std::make_unique<MtpDecoder>(*d, *store, reference::MtpConfig{}), false);
    check(*d, *stream);
    std::cout << "PASS short tail recovery, continuation and lost completion\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
