// Run the layer control and direct views on the same converted Qwen4 fixture.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <tuple>

#include "models/qwen4_moe/metal/layer_prefill.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "models/qwen4_moe/metal/prefill_trace.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace weights = stbl::metal::weights;

namespace stbl::models::qwen4_moe::metal {
struct DecoderFaultTest {
    static bool retained(const Qwen4Decoder &d) { return d.uncertain_prefill_.valid(); }
};
}  // namespace stbl::models::qwen4_moe::metal

namespace {

constexpr char kDirect[] = "STBL_METAL_PREFILL_DIRECT_SPAN";
constexpr uint32_t n = 3 * kForwardWidth + 1;
constexpr int prompt[n] = {1, 7, 3, 11, 12, 1, 20, 14, 9, 25, 19, 0, 4, 6, 8, 11, 22, 27, 31, 2, 0, 9, 1, 5, 17};

void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

// Poison the old tile destinations with BF16 NaNs. Short tiles pack their
// shared scratch at lower offsets, so guard the full-width shared fields.
void guards(Qwen4Decoder &d, bool fill) {
    const auto field = [&](uint64_t start, uint64_t stride) {
        auto *p = static_cast<uint8_t *>(d.work().contents()) + start;
        const auto bytes = kForwardWidth * stride;
        if (fill) std::memset(p, 0xff, bytes);
        else require(std::all_of(p, p + bytes, [](uint8_t b) { return b == 0xff; }), "old tile field overwritten");
    };
    const auto &s = d.shape();
    const auto &m = d.layout().moe;
    const uint64_t vec = 2ull * s.hidden;
    for (const auto &a : d.layout().layers) {
        field(a.res, s.streams * vec);
        field(a.mlp.inj, 2 * s.streams);
        field(a.mlp.x, vec);
        field(a.shared + kForwardWidth * m.shared_down_bf16, vec);
        field(a.shared + kForwardWidth * m.shared_gate_bf16, 2 * kSharedGateRows);
        field(a.moe_out, vec);
    }
}

void check(Qwen4Decoder &d, bool combined) {
    const auto &s = d.shape();
    const auto layers = s.qsa.size();
    const uint64_t vec = 2ull * s.hidden, streams = vec * s.streams, inj = 2 * s.streams;
    const uint64_t saved = n * layers * (2 * (streams + inj) + 3 * vec + 2 * kSharedGateRows);
    require(!setenv("STBL_METAL_PREFILL_BATCH_SWIGLU", combined ? "1" : "0", 1) &&
            !setenv("STBL_METAL_PREFILL_PIPELINE", combined ? "1" : "0", 1), "setting combined options");
    DecodeTokenReport report;
    std::string why;
    uint64_t copies = 0;
    const auto run = [&](const char *flag, uint64_t budget, bool direct) {
        require(!(flag ? setenv(kDirect, flag, 1) : unsetenv(kDirect)), "setting direct span option");
        d.restart();
        const int64_t prefix[] = {2, 17, 1, 22, 11};
        int32_t choices[5];
        require(d.forward(prefix, 5, choices, report, why) && d.rollback(3, why), why);
        guards(d, true);
        PrefillTrace trace(n);
        int next = -1;
        require(layer_prefill(d, prompt, n, budget, next, report), "unexpected fallback");
        require(d.position() == n + 3 && !d.rollback(0, why), "uncommitted prefill");
        require(trace.tiles == 4 && trace.direct_span_tiles == (direct ? 4 * layers : 0), "wrong direct tile count");
        require(bool(trace.ahead_leases) == combined && bool(trace.totals.count("batch_swiglu")) == combined &&
                trace.flushed == (combined ? n + 3 : 0), "missing pipeline, packed activation or MTP flush");
        if (direct) {
            guards(d, false);
            require(trace.copies + saved == copies, "incorrect span transfer count");
        } else {
            copies = trace.copies;
            if (!combined) require(copies == saved + n * (s.streams - 1) * vec + 2 * s.vocab, "control copy count");
        }
        std::vector<uint16_t> logits(d.logits(), d.logits() + s.vocab);
        std::vector<uint8_t> state(d.state_size());
        require(d.save_state(state.data(), state.size()) == state.size(), "short save");
        return std::make_tuple(next, logits, state);
    };
    constexpr uint64_t budget = 4ull << 20;
    const auto control = run(combined ? "01" : nullptr, budget, false);
    const auto bytes = report.span_bytes;
    require(run("1", budget, true) == control && report.span_bytes == bytes && report.span_capacity == n,
            "direct views changed the allocation, prediction, logits or session");
    // On the fixture this budget holds two full tiles. Span two starts
    // with a full tile and ends with one column at a nonzero span offset.
    require(run("1", bytes * 4 / 5, true) == control && report.span_capacity == 2 * kForwardWidth &&
            report.prefill_spans == 2, "split span or tail mismatch");
    std::cout << "PASS direct spans, MTP + packed + pipeline " << combined << ", copy bytes "
              << copies << " -> " << copies - saved << '\n';
}

void lose_completion(Qwen4Decoder &d, ExpertStream &stream, uint32_t layer) {
    d.restart();
    // Leased batches start at the span base. Only the dense and head
    // submissions visit the second tile at this position.
    d.set_wait_fault([&](uint64_t position, uint32_t current) { return position != kForwardWidth || current != layer; });
    DecodeTokenReport report;
    int next = -1;
    try {
        layer_prefill(d, prompt, n, 4ull << 20, next, report);
        throw std::runtime_error("missed wait fault");
    } catch (const std::exception &e) {
        require(std::string(e.what()).find("completion was not reported") != std::string::npos, e.what());
    }
    require(DecoderFaultTest::retained(d) && !d.position() && d.history().empty() &&
            !stream.cache().stats().quarantined_slots, "lost span or quarantined an idle lease");
    try {
        d.restart();
        throw std::runtime_error("restart after lost completion");
    } catch (const std::exception &e) {
        require(std::string(e.what()).find("not reported") != std::string::npos, e.what());
    }
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc == 5, "usage: test_prefill_direct_span kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT");
    require(!setenv("STBL_METAL_PREFILL_TRACE_FILE", "/dev/null", 1), "setting trace sink");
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
    s.ngram_rows = 64;  // decode --write-fixture
    ExpertStreamConfig cfg;
    cfg.shape = {int32_t(s.hidden), int32_t(s.inter), s.experts, s.top_k};
    cfg.forward_width = kForwardWidth;
    cfg.pinned_routes = 2;
    cfg.include_mtp = true;
    cfg.capacity = (2 * kForwardWidth + 1) * s.top_k;
    cfg.sample_store = false;
    std::unique_ptr<ExpertStream> stream;
    require(ExpertStream::open(*device, *store, cfg, stream, why), why);
    for (bool combined : {false, true}) {
        DecodeWeights staged;
        if (!stage_decode_fixture(*device, *store, s, staged, err)) throw std::runtime_error(err.format());
        Qwen4DecoderConfig options;
        options.context = n + 3;
        std::unique_ptr<Qwen4Decoder> d;
        require(Qwen4Decoder::open(*device, *store, *stream, std::move(staged), options, d, why), why);
        if (combined) d->attach_mtp(std::make_unique<MtpDecoder>(*d, *store, reference::MtpConfig{}), false);
        check(*d, combined);
        lose_completion(*d, *stream, combined ? s.qsa.size() : 0);
    }
    std::cout << "PASS lost dense and head completions\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
